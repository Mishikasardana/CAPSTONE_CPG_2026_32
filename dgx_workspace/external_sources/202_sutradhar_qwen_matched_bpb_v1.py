from pathlib import Path
from collections import defaultdict
import datetime as dt
import gc, hashlib, importlib.util, json, math
import os, shutil, sys, time

os.umask(0o077)
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/sutradhar_202_qwen_matched_bpb_v1"

CAND = ROOT / (
    "runs/sutradhar_196_matched_benchmark_candidates_v1/"
    "matched_eval_candidates_PRIVATE.jsonl"
)
IDS = ROOT / (
    "runs/sutradhar_197_hindi_punjabi_v6_benchmark_v1/"
    "scored_sample_ids_PRIVATE.json"
)
REF200 = ROOT / (
    "runs/sutradhar_200_v6_bf16_matched_gpu_v1/report.json"
)
V6 = ROOT / (
    "runs/sutradhar_148_deadline_inference_export_v1/"
    "checkpoint_step_77420_inference_only.pt"
)
LOADER = ROOT / (
    "external_sources/"
    "167_sutradhar_clean_exact_matched_gpu_reevaluation_v1.py"
)

for p in (CAND, IDS, REF200, V6, LOADER):
    assert p.is_file(), f"MISSING {p}"
assert not OUT.exists(), f"OUTPUT_EXISTS {OUT}"

free = shutil.disk_usage(ROOT).free
print("FREE_DISK_GIB", round(free/2**30, 2), flush=True)
if free < 6 * 2**30:
    raise RuntimeError("Insufficient free disk for external model")

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from huggingface_hub import HfApi

assert torch.cuda.is_available()
torch.manual_seed(2026)
torch.set_grad_enabled(False)
torch.backends.cudnn.benchmark = False

sys.path.insert(0, str(ROOT/"scripts"))
from sutradhar_bitnet_model_v2 import Config, SutradharBitNet
from sutradhar_labs_pqh_v1 import configure_labs_pqh

def sha256(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(8*1024*1024),b""):
            h.update(b)
    return h.hexdigest()

def import_py(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    assert spec and spec.loader
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module

reference=json.loads(REF200.read_text())
assert reference["checkpoint_step"]==77420
assert reference["source_candidates_sha256"]==sha256(CAND)

selected=json.loads(IDS.read_text())
assert len(selected["hi"])==35
assert len(selected["pa"])==44

all_rows={}
with CAND.open(encoding="utf-8") as f:
    for line in f:
        r=json.loads(line)
        all_rows[r["sample_id"]]=r

docs=[]
for lang in ("hi","pa"):
    for sid in selected[lang]:
        r=all_rows[sid]
        assert r["language"]==lang
        text=r["text"]
        digest=hashlib.sha256(
            " ".join(text.casefold().split()).encode()
        ).hexdigest()
        assert digest==sid
        docs.append(r)

print("INPUT_DOCUMENTS",len(docs),flush=True)

print("CHECKING_EXTERNAL_MODEL_ACCESS",flush=True)
repo="Qwen/Qwen2.5-1.5B"
info=HfApi().model_info(repo)
revision=info.sha
license_name=(info.cardData or {}).get("license") if isinstance(info.cardData,dict) else getattr(info.cardData,"license",None)

print("EXTERNAL_MODEL",repo,flush=True)
print("EXTERNAL_REVISION",revision,flush=True)
print("EXTERNAL_LICENSE_METADATA",license_name,flush=True)

if license_name not in ("apache-2.0",None):
    raise RuntimeError("External license metadata unexpected")

print("LOADING_TOKENIZERS",flush=True)
st=AutoTokenizer.from_pretrained(
    str(ROOT/"tokenizer/sutradhar_hf"),
    local_files_only=True,use_fast=True
)
qt=AutoTokenizer.from_pretrained(
    repo,revision=revision,use_fast=True
)

assert len(st)==32000 and st.bos_token_id==0
assert st.bos_token_id is not None

# Qwen's published base-model format may not define BOS.
# Record the actual chosen start token instead of assuming.
qstart=qt.bos_token_id
qstart_kind="BOS"
if qstart is None:
    qstart=qt.eos_token_id
    qstart_kind="EOS_DOCUMENT_BOUNDARY"
assert qstart is not None

eligible=[]
excluded=[]

for r in docs:
    text=r["text"]
    si=st.encode(text,add_special_tokens=False)
    qi=qt.encode(text,add_special_tokens=False)

    sback=st.decode(
        si,skip_special_tokens=False,
        clean_up_tokenization_spaces=False
    )
    qback=qt.decode(
        qi,skip_special_tokens=False,
        clean_up_tokenization_spaces=False
    )

    if not si or not qi or sback!=text or qback!=text:
        excluded.append({
            "sample_id":r["sample_id"],
            "language":r["language"],
            "reason":"TOKENIZER_ROUNDTRIP_NOT_EXACT"
        })
        continue

    eligible.append({
        "sample_id":r["sample_id"],
        "language":r["language"],
        "utf8_bytes":len(text.encode("utf-8")),
        "sutradhar_ids":si,
        "qwen_ids":qi
    })

counts={lang:sum(x["language"]==lang for x in eligible)
        for lang in ("hi","pa")}
print("EXACT_ROUNDTRIP_ELIGIBLE",counts,flush=True)
print("ROUNDTRIP_EXCLUDED",len(excluded),flush=True)
print("QWEN_START_TOKEN_KIND",qstart_kind,flush=True)

if min(counts.values())<20:
    raise RuntimeError("Insufficient matched exact-text samples")

def score(model,ids,start_token,kind):
    device=next(model.parameters()).device
    x=torch.tensor(
        [[start_token]+ids[:-1]],
        dtype=torch.long,device=device
    )
    y=torch.tensor(ids,dtype=torch.long,device=device)
    with torch.inference_mode():
        if kind=="sutradhar":
            with torch.autocast("cuda",dtype=torch.bfloat16):
                logits=model(x)
        else:
            logits=model(
                input_ids=x,use_cache=False
            ).logits
        assert logits.shape[1]==len(ids)
        nll=F.cross_entropy(
            logits.float().reshape(-1,logits.shape[-1]),
            y.reshape(-1),
            reduction="sum"
        )
    value=float(nll.item())
    assert math.isfinite(value) and value>=0
    return value

def evaluate(model,name,key,start_token):
    scored=[]
    for i,r in enumerate(eligible,1):
        nll=score(model,r[key],start_token,name)
        scored.append({
            "sample_id":r["sample_id"],
            "language":r["language"],
            "utf8_bytes":r["utf8_bytes"],
            "model_tokens":len(r[key]),
            "nll_nats":nll
        })
        if i%20==0 or i==len(eligible):
            print("SCORING",name,i,"/",len(eligible),flush=True)
    return scored

begin=time.perf_counter()

print("LOADING_SUTRADHAR",flush=True)
reader=import_py(LOADER,"sutradhar167_for202")
model,_=reader.load_checkpoint(
    V6,77420,torch,Config,SutradharBitNet,
    configure_labs_pqh
)
assert configure_labs_pqh(
    model,threshold_mix=1.0,scale_strength=0.10,
    soft_fraction=0.0,temperature=0.05
)==64
model.eval()
s_scores=evaluate(model,"sutradhar","sutradhar_ids",0)

del model
gc.collect()
torch.cuda.empty_cache()

print("DOWNLOADING_OR_LOADING_QWEN",flush=True)
qmodel=AutoModelForCausalLM.from_pretrained(
    repo,revision=revision,
    torch_dtype=torch.bfloat16,
    use_safetensors=True,
    trust_remote_code=False
).to("cuda").eval()

q_scores=evaluate(
    qmodel,"qwen","qwen_ids",int(qstart)
)

del qmodel
gc.collect()
torch.cuda.empty_cache()

def aggregate(rows,lang):
    chosen=[r for r in rows if r["language"]==lang]
    nats=sum(x["nll_nats"] for x in chosen)
    size=sum(x["utf8_bytes"] for x in chosen)
    return {
        "documents":len(chosen),
        "utf8_bytes":size,
        "model_tokens":sum(x["model_tokens"] for x in chosen),
        "total_nll_nats":nats,
        "bits_per_utf8_byte":nats/(size*math.log(2))
    }

summary={
    name:{
        lang:aggregate(rows,lang)
        for lang in ("hi","pa")
    }
    for name,rows in [
        ("sutradhar_v6",s_scores),
        ("qwen2_5_1_5b",q_scores)
    ]
}

OUT.mkdir(parents=True,exist_ok=False)

with (OUT/"paired_scores_PRIVATE.json").open(
    "x",encoding="utf-8"
) as f:
    json.dump({
        "sutradhar":s_scores,
        "qwen":q_scores,
        "roundtrip_excluded":excluded
    },f,indent=2)

report={
    "experiment":"SUTRADHAR_202",
    "created_utc":dt.datetime.now(
        dt.timezone.utc
    ).isoformat(),
    "dataset_source":str(CAND),
    "dataset_sha256":sha256(CAND),
    "sutradhar_checkpoint_sha256":sha256(V6),
    "external_repo":repo,
    "external_revision":revision,
    "external_license_metadata":license_name,
    "qwen_start_token_kind":qstart_kind,
    "sutradhar_start_token_kind":"BOS",
    "same_exact_texts_for_both_models":True,
    "exact_roundtrip_document_counts":counts,
    "excluded_roundtrip_documents":len(excluded),
    "metric":"Total negative log likelihood / total UTF-8 bytes / ln(2)",
    "results":summary,
    "seconds":round(time.perf_counter()-begin,2),
    "limitations":[
        "Research-only exploratory evaluation",
        "Source test split not independently provenance-cleared",
        "Whole-document exact-overlap screening only",
        "Models use their own document-start token conventions",
        "Base models differ in parameter counts and pretraining",
        "BOS-conditioned full-text likelihood differs from Script200 32-token prefix CE",
        "No causal LABS/PQH training ablation",
        "No claim of general benchmark superiority"
    ]
}

(OUT/"report.json").write_text(
    json.dumps(report,indent=2)+"\n",
    encoding="utf-8"
)

for name in summary:
    for lang in ("hi","pa"):
        row=summary[name][lang]
        print(
            "MATCHED_BPB_RESULT",name,lang,
            "DOCS",row["documents"],
            "BPB",round(row["bits_per_utf8_byte"],6),
            flush=True
        )

print("REPORT",OUT/"report.json")
print("SUTRADHAR_202_EXTERNAL_MATCHED_BPB_COMPLETE")
