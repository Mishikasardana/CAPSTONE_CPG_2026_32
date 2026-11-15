import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    PreTrainedTokenizerFast,
    Trainer,
    TrainingArguments,
)
from transformers.trainer_utils import get_last_checkpoint

class PackedTokenDataset(Dataset):
    def __init__(self, path, seq_len):
        self.path = Path(path)
        self.seq_len = int(seq_len)
        n_tokens = self.path.stat().st_size // np.dtype(np.uint16).itemsize
        if n_tokens % self.seq_len != 0:
            raise ValueError(f"{self.path}: token count is not divisible by seq_len.")
        self.mm = np.memmap(self.path, dtype=np.uint16, mode="r")
        self.n = n_tokens // self.seq_len

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        s = idx * self.seq_len
        x = np.array(self.mm[s:s+self.seq_len], dtype=np.int64, copy=True)
        ids = torch.from_numpy(x)
        return {"input_ids": ids, "labels": ids.clone(), "attention_mask": torch.ones_like(ids)}

def collate(rows):
    return {k: torch.stack([r[k] for r in rows]) for k in rows[0]}

def latest_complete_checkpoint(output_dir):
    output_dir = Path(output_dir)
    if not output_dir.exists():
        return None
    candidates = []
    for p in output_dir.glob("checkpoint-*"):
        if not p.is_dir():
            continue
        if (p/"checkpoint-is-incomplete.txt").exists():
            continue
        if not (p/"trainer_state.json").exists():
            continue
        try:
            step = int(p.name.rsplit("-", 1)[1])
        except Exception:
            continue
        candidates.append((step,p))
    return str(max(candidates)[1]) if candidates else None

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
args = ap.parse_args()

cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
run_dir = Path("runs")/cfg["run_name"]
run_dir.mkdir(parents=True, exist_ok=True)
(run_dir/"config.yaml").write_text(Path(args.config).read_text(encoding="utf-8"), encoding="utf-8")

if not torch.cuda.is_available():
    raise SystemExit("CUDA is required.")
if not torch.cuda.is_bf16_supported():
    raise SystemExit("BF16 support is required.")
gpu = torch.cuda.get_device_name(0)
if "A100" not in gpu:
    raise SystemExit(f"Expected A100, found {gpu}")

train_ds = PackedTokenDataset(cfg["train_bin"], cfg["seq_len"])
val_ds = PackedTokenDataset(cfg["validation_bin"], cfg["seq_len"])
test_ds = PackedTokenDataset(cfg["test_bin"], cfg["seq_len"])

world_size = int(os.environ.get("WORLD_SIZE", "1"))
tokens_per_update = (
    cfg["seq_len"]
    * cfg["per_device_train_batch_size"]
    * cfg["gradient_accumulation_steps"]
    * world_size
)

if int(cfg["target_tokens"]) > 0:
    max_steps = math.ceil(int(cfg["target_tokens"]) / tokens_per_update)
else:
    micro_batches = math.ceil(len(train_ds) / (cfg["per_device_train_batch_size"] * world_size))
    max_steps = math.ceil(micro_batches / cfg["gradient_accumulation_steps"])

target_tokens_effective = max_steps * tokens_per_update

manifest = {
    "gpu": gpu,
    "world_size": world_size,
    "train_sequences": len(train_ds),
    "validation_sequences": len(val_ds),
    "test_sequences": len(test_ds),
    "seq_len": cfg["seq_len"],
    "tokens_per_optimizer_update": tokens_per_update,
    "max_steps": max_steps,
    "target_tokens_effective": target_tokens_effective,
    "torch": torch.__version__,
}
(run_dir/"run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=(run_dir/"pip_freeze.txt").open("w"), check=False)

tokenizer = PreTrainedTokenizerFast.from_pretrained(cfg["tokenizer_dir"])
model = AutoModelForCausalLM.from_pretrained(
    cfg["prepared_model"],
    torch_dtype=torch.bfloat16,
)
model.config.use_cache = False

training_args = TrainingArguments(
    output_dir=str(run_dir/"checkpoints"),
    run_name=cfg["run_name"],
    max_steps=max_steps,
    per_device_train_batch_size=cfg["per_device_train_batch_size"],
    per_device_eval_batch_size=cfg["per_device_eval_batch_size"],
    gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
    learning_rate=float(cfg["learning_rate"]),
    weight_decay=float(cfg["weight_decay"]),
    warmup_steps=int(cfg["warmup_steps"]),
    lr_scheduler_type=cfg["lr_scheduler_type"],
    max_grad_norm=float(cfg["max_grad_norm"]),
    bf16=bool(cfg["bf16"]),
    tf32=bool(cfg["tf32"]),
    gradient_checkpointing=bool(cfg["gradient_checkpointing"]),
    logging_strategy="steps",
    logging_steps=int(cfg["logging_steps"]),
    logging_first_step=True,
    eval_strategy="steps",
    eval_steps=int(cfg["eval_steps"]),
    save_strategy="steps",
    save_steps=int(cfg["save_steps"]),
    save_total_limit=int(cfg["save_total_limit"]),
    save_only_model=False,
    seed=int(cfg["seed"]),
    data_seed=int(cfg["data_seed"]),
    dataloader_num_workers=int(cfg["dataloader_num_workers"]),
    dataloader_pin_memory=True,
    remove_unused_columns=False,
    optim="adamw_torch_fused",
    report_to=["tensorboard"],
    prediction_loss_only=True,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    data_collator=collate,
)

resume = latest_complete_checkpoint(training_args.output_dir)
print(f"Resume checkpoint: {resume or '<none>'}")
train_result = trainer.train(resume_from_checkpoint=resume)

trainer.save_model(str(run_dir/"final_model"))
tokenizer.save_pretrained(str(run_dir/"final_model"/"tokenizer"))

val_metrics = trainer.evaluate(eval_dataset=val_ds, metric_key_prefix="validation")
test_metrics = trainer.evaluate(eval_dataset=test_ds, metric_key_prefix="test")
for d, prefix in [(val_metrics,"validation"), (test_metrics,"test")]:
    loss_key = f"{prefix}_loss"
    if loss_key in d:
        d[f"{prefix}_ppl_token"] = math.exp(min(20.0, float(d[loss_key])))

metrics = {
    "train": train_result.metrics,
    "validation": val_metrics,
    "test": test_metrics,
}
(run_dir/"final_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
print(json.dumps(metrics, indent=2))
print("[OK] Training/evaluation complete.")
