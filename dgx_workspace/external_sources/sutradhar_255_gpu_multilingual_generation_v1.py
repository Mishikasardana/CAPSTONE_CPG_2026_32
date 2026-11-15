#!/usr/bin/env python3
"""SUTRADHAR 255: paired V6/V4 GPU generation audit using authored generic prompts.

Read-only checkpoints. BF16 GPU inference. Greedy decoding with identical prompts.
Exploratory qualitative data only: language quality must be assessed by human readers.
No training, no approved-data claim, no causal architectural conclusions.
"""
from __future__ import annotations

import datetime as dt
import gc
import hashlib
import importlib.util
import json
import os
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path('/workspace/SUTRADHAR_1B_A100_PHASE1')
OUT = ROOT / 'runs/sutradhar_255_paired_multilingual_generation_gpu_v1'
CKPTS = {
    'v6_step_77420': (ROOT / 'runs/sutradhar_148_deadline_inference_export_v1/checkpoint_step_77420_inference_only.pt', 77420),
    'v4_step_72420': (ROOT / 'runs/sutradhar_119_v4_experimental_100step_v1/checkpoint_step_72420.pt', 72420),
}
LOADER = ROOT / 'external_sources/167_sutradhar_clean_exact_matched_gpu_reevaluation_v1.py'
REF = ROOT / 'runs/sutradhar_170_strict_passage_matched_gpu_v1/report.json'
REFWIN = ROOT / 'runs/sutradhar_169_strict_passage_filtered_v1/evaluation_tokens_PRIVATE.pt'
TOKENIZER = ROOT / 'tokenizer/sutradhar_hf'
SCHEDULE = dict(threshold_mix=1.0, scale_strength=0.10, soft_fraction=0.0, temperature=0.05)
MAX_NEW = 48
PROMPTS = {
    'hi': [
        'भारत में शिक्षा का महत्व',
        'एक किसान सुबह खेत में गया और',
    ],
    'pa': [
        'ਪੰਜਾਬ ਵਿੱਚ ਸਿੱਖਿਆ ਦੀ ਮਹੱਤਤਾ',
        'ਇੱਕ ਕਿਸਾਨ ਸਵੇਰੇ ਖੇਤ ਵਿੱਚ ਗਿਆ ਅਤੇ',
    ],
    'en': [
        'The importance of education in rural communities',
        'A farmer went to the field early in the morning and',
    ],
    'hinglish': [
        'Kal college mein humne ek interesting project',
        'Aaj market mein mujhe ek nayi kitab mili aur',
    ],
    'roman_hi': [
        'Bharat mein shiksha ka mahatva',
        'Ek kisaan subah apne khet mein gaya aur',
    ],
    'roman_pa': [
        'Punjab vich sikhiya di ahmiyat',
        'Ajj main apne dost naal bazaar gaya te',
    ],
}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def import_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def atomic_json(path, obj):
    tmp = path.with_suffix('.json.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def diagnostics(ids, text):
    triplets = [tuple(ids[i:i+3]) for i in range(max(0, len(ids)-2))]
    repeats = len(triplets) - len(set(triplets))
    n = len(ids)
    return {
        'generated_tokens': n,
        'unique_token_fraction': round(len(set(ids))/n, 5) if n else 0.0,
        'repeated_trigram_fraction': round(repeats/len(triplets), 5) if triplets else 0.0,
        'generated_characters': len(text),
        'devanagari_characters': sum('\u0900' <= x <= '\u097f' for x in text),
        'gurmukhi_characters': sum('\u0a00' <= x <= '\u0a7f' for x in text),
        'latin_letters': sum(x.isascii() and x.isalpha() for x in text),
    }


def main():
    os.umask(0o077)
    assert Path.cwd().resolve() == ROOT, 'Run from project root'
    assert not OUT.exists(), 'Output already exists; never overwrite earlier results'
    for path in [LOADER, REF, REFWIN, TOKENIZER/'tokenizer.json', *(v[0] for v in CKPTS.values())]:
        assert path.is_file(), f'Missing input: {path}'

    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer
    assert torch.cuda.is_available(), 'GPU required'
    torch.manual_seed(2026)
    torch.set_num_threads(8)
    torch.set_grad_enabled(False)
    torch.backends.cudnn.benchmark = False
    sys.path.insert(0, str(ROOT/'scripts'))
    from sutradhar_bitnet_model_v2 import Config, SutradharBitNet
    from sutradhar_labs_pqh_v1 import configure_labs_pqh

    reader = import_module(LOADER, 'sutradhar_167_for_255')
    tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZER), local_files_only=True, use_fast=True)
    assert (len(tokenizer), tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id) == (32000, 0, 1, 2)
    old = json.loads(REF.read_text(encoding='utf-8'))
    windows = torch.load(REFWIN, map_location='cpu', weights_only=True)
    assert windows['hi'].shape[1] == 257

    OUT.mkdir(parents=True, exist_ok=False)
    record = {
        'experiment': '255_paired_multilingual_generation_gpu_v1',
        'date_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'mode': 'GPU BF16 autocast, greedy argmax, fixed prompts and 48-token cap',
        'gpu': torch.cuda.get_device_name(0),
        'tokenizer_vocab_size': len(tokenizer),
        'max_new_tokens': MAX_NEW,
        'training_performed': False,
        'training_data_approval_conferred': False,
        'human_quality_scores_present': False,
        'causal_training_ablation': False,
        'checkpoint_files': {name: str(path) for name,(path,_) in CKPTS.items()},
        'loader_sha256': digest(LOADER),
        'reference170_sha256': digest(REF),
        'runs': [],
        'limitations': [
            'Prompts are generic authored probes, not an independent held-out corpus.',
            'Generated samples and repetition metrics do not establish human-rated fluency or factuality.',
            'Greedy decoding only; outcomes may change under sampling.',
            'V4 and V6 checkpoints have different training histories; no causal architecture claim.',
            'No KV cache; each autoregressive decode reruns the complete context.',
        ],
    }
    start = time.perf_counter()

    for arm,(ckpt,step) in CKPTS.items():
        print('LOADING_CHECKPOINT', arm, str(ckpt), flush=True)
        model,_ = reader.load_checkpoint(ckpt, step, torch, Config, SutradharBitNet, configure_labs_pqh)
        model.eval()
        assert configure_labs_pqh(model, **SCHEDULE) == 64
        device = next(model.parameters()).device
        assert device.type == 'cuda'

        # Reproduce the trusted 256-target Script170 scorer before the generation run.
        row = windows['hi'][0].to(device=device, dtype=torch.long)
        with torch.inference_mode():
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits = model(row[:-1].unsqueeze(0))
            observed = float(F.cross_entropy(logits.float().reshape(-1,32000),row[1:]).item())
        reference = float(old['results'][('v6_77420' if step == 77420 else 'v4_72420')+'__labs_full_checkpoint']['validation']['hi']['per_window_ce'][0])
        diff = abs(reference-observed)
        print('REFERENCE_CHECK',arm,'EXPECTED',reference,'OBSERVED',observed,'DIFFERENCE',diff,flush=True)
        assert diff < .002, 'Trusted reference scorer failed; no new samples should be reported'
        del logits, row

        for lang, prompts in PROMPTS.items():
            for idx,prompt in enumerate(prompts,1):
                encoded = tokenizer.encode(prompt, add_special_tokens=False)
                assert 1 <= len(encoded) <= 128, (lang,idx,len(encoded))
                sequence = torch.tensor([encoded], device=device, dtype=torch.long)
                generated=[]
                begin=time.perf_counter()
                ended_eos=False
                with torch.inference_mode():
                    for _ in range(MAX_NEW):
                        with torch.autocast('cuda',dtype=torch.bfloat16):
                            logits = model(sequence)
                        token = int(logits[0,-1].float().argmax().item())
                        if token == tokenizer.eos_token_id:
                            ended_eos=True
                            break
                        generated.append(token)
                        sequence=torch.cat((sequence,torch.tensor([[token]],device=device,dtype=torch.long)),dim=1)
                torch.cuda.synchronize()
                output=tokenizer.decode(generated,skip_special_tokens=False,clean_up_tokenization_spaces=False)
                item={
                    'checkpoint':arm, 'language':lang, 'prompt_index':idx,
                    'prompt':prompt, 'prompt_tokens':len(encoded),
                    'generated_text':output, 'eos_reached':ended_eos,
                    'seconds':round(time.perf_counter()-begin,3),
                    'diagnostics':diagnostics(generated,output),
                }
                record['runs'].append(item)
                atomic_json(OUT/'progress.json',record)
                print('GENERATION_DONE',arm,lang,idx,'TOKENS',len(generated),'EOS',ended_eos,
                      'SECONDS',item['seconds'], 'TEXT',json.dumps(output,ensure_ascii=False)[:350],flush=True)
                del sequence, logits
        del model
        gc.collect()
        torch.cuda.empty_cache()

    record['elapsed_seconds']=round(time.perf_counter()-start,2)
    record['complete']=True
    atomic_json(OUT/'report.json',record)
    print('REPORT',OUT/'report.json',flush=True)
    print('SUTRADHAR_255_MULTILINGUAL_GPU_GENERATION_COMPLETE',flush=True)


if __name__=='__main__':
    main()
