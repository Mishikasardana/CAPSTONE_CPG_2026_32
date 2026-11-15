#!/usr/bin/env python3
"""SUTRADHAR 268 — fresh, manually composed multilingual passage BPB evaluation.

Read-only. Three frozen models, identical original UTF-8 text, tokenizer-specific
document boundary tokens and per-byte NLL. Not an independently sourced,
provenance-cleared public benchmark. Never used as training input here.
"""
from __future__ import annotations
from collections import defaultdict
import datetime as dt
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
import unicodedata

ROOT=Path("/workspace/SUTRADHAR_1B_A100_PHASE1")
OUT=ROOT/"runs/sutradhar_268_newpassage_matched_bpb_gpu_v1"
SOURCE=ROOT/"external_sources/167_sutradhar_clean_exact_matched_gpu_reevaluation_v1.py"
REF=ROOT/"runs/sutradhar_170_strict_passage_matched_gpu_v1/report.json"
REFWIN=ROOT/"runs/sutradhar_169_strict_passage_filtered_v1/evaluation_tokens_PRIVATE.pt"
TOK=ROOT/"tokenizer/sutradhar_hf"
QWEN=Path("/root/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B/snapshots/8faed761d45a263340a0528343f099c05c9a4323")
MODEL_PATHS=[
    ("sutradhar_v6",ROOT/"runs/sutradhar_148_deadline_inference_export_v1/checkpoint_step_77420_inference_only.pt",77420),
    ("sutradhar_v4",ROOT/"runs/sutradhar_119_v4_experimental_100step_v1/checkpoint_step_72420.pt",72420),
]
SCHEDULE=dict(threshold_mix=1.0,scale_strength=0.10,soft_fraction=0.0,temperature=0.05)

# Original, diverse, hand-composed evaluation snippets, NOT quoted from corpora.
# Ten passages each, six script/language categories; not a public test dataset.
PASSAGES={
"hi":[
"रात की बारिश के बाद छोटी गली में पानी भर गया। दुकानदार ने सुबह सबसे पहले रास्ते से पत्ते हटाए और फिर दुकान खोली।",
"नए पुस्तकालय में हर छात्र को एक कार्ड मिलता है। किताब लौटाने की तारीख कार्ड पर लिखी होती है, इसलिए रसीद संभालना उपयोगी है।",
"दादी ने कहा कि चाय बहुत गरम है। बच्चे ने कप मेज़ पर रखा और थोड़ी देर बाद सावधानी से चाय पी।",
"पानी बचाने के लिए घर की टंकी का ढक्कन ठीक से बंद रखें। यदि नल टपकता हो तो उसकी मरम्मत करानी चाहिए।",
"बस अड्डे पर सूचना मिली कि पहाड़ी रास्ते पर धुंध है। चालक ने गति कम की और यात्रियों से सीट पर बैठे रहने को कहा।",
"शहर के खेल मैदान में रविवार को बच्चों की दौड़ आयोजित हुई। बारिश रुकने के बाद स्वयंसेवकों ने मिट्टी समतल की।",
"किसान ने मिट्टी की नमी देखकर सिंचाई का समय बदला। अगले दिन खेत में पानी कम लगा और पौधे सुरक्षित रहे।",
"पुराना रेडियो ठीक करने के लिए तकनीशियन ने पहले बिजली का तार हटाया। फिर उसने खराब बटन की जाँच की।",
"जब समूह की बैठक समाप्त हुई तो सभी ने अपने सुझाव लिखे। अगली बैठक में इन्हीं नोटों पर निर्णय लिया जाएगा।",
"पुल के पास नई रोशनी लगने से शाम को साइकिल चलाना आसान हुआ। स्थानीय लोगों ने प्रशासन को धन्यवाद दिया।",
],
"pa":[
"ਰਾਤ ਦੀ ਬਾਰਿਸ਼ ਤੋਂ ਬਾਅਦ ਗਲੀ ਵਿੱਚ ਪਾਣੀ ਭਰ ਗਿਆ। ਦੁਕਾਨਦਾਰ ਨੇ ਸਵੇਰੇ ਪੱਤੇ ਹਟਾਏ ਅਤੇ ਫਿਰ ਆਪਣੀ ਦੁਕਾਨ ਖੋਲ੍ਹੀ।",
"ਨਵੀਂ ਲਾਇਬ੍ਰੇਰੀ ਵਿੱਚ ਹਰ ਵਿਦਿਆਰਥੀ ਨੂੰ ਇੱਕ ਕਾਰਡ ਮਿਲਦਾ ਹੈ। ਕਿਤਾਬ ਵਾਪਸ ਕਰਨ ਦੀ ਮਿਤੀ ਉਸ ਉੱਤੇ ਲਿਖੀ ਜਾਂਦੀ ਹੈ।",
"ਦਾਦੀ ਨੇ ਕਿਹਾ ਕਿ ਚਾਹ ਬਹੁਤ ਗਰਮ ਹੈ। ਬੱਚੇ ਨੇ ਪਿਆਲਾ ਮੇਜ਼ ਉੱਤੇ ਰੱਖਿਆ ਅਤੇ ਥੋੜ੍ਹੀ ਦੇਰ ਬਾਅਦ ਚਾਹ ਪੀਤੀ।",
"ਪਾਣੀ ਬਚਾਉਣ ਲਈ ਘਰ ਦੀ ਟੈਂਕੀ ਦਾ ਢੱਕਣ ਠੀਕ ਤਰ੍ਹਾਂ ਬੰਦ ਰੱਖੋ। ਜੇ ਨਲ ਟਪਕਦਾ ਹੋਵੇ ਤਾਂ ਮੁਰੰਮਤ ਕਰਵਾਓ।",
"ਬੱਸ ਅੱਡੇ ਉੱਤੇ ਦੱਸਿਆ ਗਿਆ ਕਿ ਪਹਾੜੀ ਰਸਤੇ ਵਿੱਚ ਧੁੰਦ ਹੈ। ਡਰਾਈਵਰ ਨੇ ਰਫ਼ਤਾਰ ਘੱਟ ਕੀਤੀ ਅਤੇ ਸਵਾਰੀਆਂ ਨੂੰ ਬੈਠੇ ਰਹਿਣ ਲਈ ਕਿਹਾ।",
"ਐਤਵਾਰ ਨੂੰ ਸ਼ਹਿਰ ਦੇ ਮੈਦਾਨ ਵਿੱਚ ਬੱਚਿਆਂ ਦੀ ਦੌੜ ਹੋਈ। ਮੀਂਹ ਰੁਕਣ ਮਗਰੋਂ ਸੇਵਾਦਾਰਾਂ ਨੇ ਮੈਦਾਨ ਸਾਫ਼ ਕੀਤਾ।",
"ਕਿਸਾਨ ਨੇ ਮਿੱਟੀ ਦੀ ਨਮੀ ਦੇਖ ਕੇ ਸਿੰਚਾਈ ਦਾ ਸਮਾਂ ਬਦਲਿਆ। ਅਗਲੇ ਦਿਨ ਪਾਣੀ ਘੱਟ ਲੱਗਿਆ ਅਤੇ ਪੌਦੇ ਠੀਕ ਰਹੇ।",
"ਪੁਰਾਣਾ ਰੇਡੀਓ ਠੀਕ ਕਰਨ ਤੋਂ ਪਹਿਲਾਂ ਮਕੈਨਿਕ ਨੇ ਬਿਜਲੀ ਦੀ ਤਾਰ ਕੱਢੀ। ਫਿਰ ਉਸ ਨੇ ਖਰਾਬ ਬਟਨ ਦੀ ਜਾਂਚ ਕੀਤੀ।",
"ਮੀਟਿੰਗ ਖਤਮ ਹੋਣ ਮਗਰੋਂ ਸਾਰਿਆਂ ਨੇ ਆਪਣੇ ਸੁਝਾਅ ਲਿਖੇ। ਅਗਲੀ ਵਾਰ ਇਨ੍ਹਾਂ ਨੋਟਾਂ ਦੇ ਆਧਾਰ ਉੱਤੇ ਫੈਸਲਾ ਹੋਵੇਗਾ।",
"ਪੁਲ ਦੇ ਨੇੜੇ ਨਵੀਆਂ ਬੱਤੀਆਂ ਲੱਗਣ ਨਾਲ ਸ਼ਾਮ ਨੂੰ ਸਾਈਕਲ ਚਲਾਉਣਾ ਆਸਾਨ ਹੋਇਆ। ਲੋਕਾਂ ਨੇ ਇਸ ਤਬਦੀਲੀ ਦਾ ਸਵਾਗਤ ਕੀਤਾ।",
],
"en":[
"Rain pooled along the narrow street overnight. At dawn, the shopkeeper cleared the leaves from the drain before opening the bakery.",
"Every visitor receives a library card with a return date printed on it. Keeping the receipt makes it easier to track borrowed books.",
"Grandmother warned that the tea was still hot. The child set the cup on the table and waited before taking a careful sip.",
"To conserve water, close the storage tank properly and repair dripping taps. A small leak can waste water every single day.",
"The bus driver learned that thick fog covered the mountain road. She reduced her speed and asked the passengers to stay seated.",
"Children gathered at the community field for a Sunday race. Volunteers cleared the track after the rain stopped.",
"The farmer checked how damp the soil was before watering the vegetables. The next day, the plants looked healthy without extra irrigation.",
"The technician unplugged the old radio before inspecting its damaged button. He tested the switch only after checking the wires.",
"At the end of the meeting, everyone wrote down one proposal. The committee agreed to review those notes on Friday.",
"New lamps made the bridge easier to cross by bicycle after sunset. Residents thanked the workers who installed them.",
],
"hinglish":[
"Kal raat heavy baarish hui thi, isliye gali mein paani jama ho gaya. Subah shopkeeper ne drain saaf kiya aur phir dukaan kholi.",
"Library mein entry ke time card milta hai aur due date bhi likhi hoti hai. Receipt save kar lo taaki book time par return ho.",
"Dadi ne bola chai abhi bahut hot hai. Maine cup table par rakha aur thodi der wait karke piya.",
"Paani save karna hai toh tank ka lid band rakho. Agar tap leak kar raha hai toh jaldi repair karwa lo.",
"Bus driver ko pata chala ki mountain road par fog hai. Usne speed slow ki aur passengers ko seat par rehne bola.",
"Sunday ko ground mein bachchon ki race thi. Rain rukte hi volunteers ne track clean kiya.",
"Farmer ne soil ki moisture check karke irrigation ka time change kiya. Is baar water bhi kam use hua.",
"Old radio repair karne se pehle technician ne power unplug ki. Phir usne button aur wiring check ki.",
"Meeting khatam hui toh sabne apne ideas notes mein likhe. Next Friday hum un par discussion karenge.",
"Bridge par new lights lagi hain, toh evening cycling easy ho gayi. Residents ne workers ko thanks bola.",
],
"roman_hi":[
"Kal raat barish hui aur chhoti gali mein paani bhar gaya. Subah dukandaar ne naali se patte hataye aur dukaan kholi.",
"Pustakalay mein har vidyarthi ko ek card diya jata hai. Kitab wapas karne ki tareekh us par likhi hoti hai.",
"Dadi ne kaha chai abhi bahut garam hai. Bacche ne pyala mez par rakha aur kuch der baad chai pi.",
"Paani bachane ke liye tanki ka dhakkan band rakho. Agar nal se paani tapak raha hai to use theek karao.",
"Bus adda par pata chala pahadi sadak par ghana kohra hai. Chalak ne raftaar kam ki aur sabko baithe rehne ko kaha.",
"Ravivar ko maidan mein bachchon ki daud hui. Barish rukne ke baad logon ne raasta saaf kiya.",
"Kisan ne mitti ki nami dekh kar sinchai ka samay badla. Agle din kam paani laga aur paudhe theek rahe.",
"Purana radio kholne se pehle karigar ne bijli ka taar nikala. Usne kharab button ki jaanch ki.",
"Baithak ke baad sabne apne sujhav likh diye. Agli baithak mein inhi par faisla kiya jayega.",
"Pul ke paas nayi roshni lagne se shaam ko cycle chalana aasan hua. Logon ne mazdooron ko dhanyavad diya.",
],
"roman_pa":[
"Kal raat meeh peya te gali vich paani bhar gaya. Savere dukandaar ne naali saaf kiti te fer dukaan kholhi.",
"Library vich har vidyarthi nu card milda hai. Kitaab wapas karan di tareekh os card te likhi hundi hai.",
"Dadi ne keha chaah aje bahut garam hai. Bacche ne piyala mez te rakh ditta te kujh der baad chaah peeti.",
"Paani bachaan layi tanki da dhakkan band rakho. Je nal tapak reha hove taan ohdi murammat karvao.",
"Bus adde te pata lagga ke pahaadi raste vich dhund hai. Driver ne speed ghatt kiti te sab nu baithe rehan nu keha.",
"Etvaar nu maidan vich bachiyan di daud hoi. Meeh rukan ton baad sevadaran ne track saaf kita.",
"Kisaan ne mitti di nami vekh ke sinchai da samah badliya. Agle din paani ghatt lagga te boote theek rahe.",
"Purana radio theek karan ton pehla mechanic ne bijli di taar kaddhi. Fer kharab button check kita.",
"Meeting mukkan te saareyan ne apne sujha likhe. Agli meeting vich inhan te faisla kita jaavega.",
"Pul de kol naviyan battiyan laggan naal shaam nu cycle chalani saukhi ho gayi. Lokan ne kam karan valeyan da dhanvaad kita.",
],
}

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(8<<20),b""):h.update(block)
    return h.hexdigest()

def write_json(path,obj):
    temp=path.with_suffix(".tmp")
    with temp.open("w",encoding="utf-8") as f:
        json.dump(obj,f,indent=2,ensure_ascii=False)
        f.write("\n");f.flush();os.fsync(f.fileno())
    os.replace(temp,path)

def load_module(path):
    s=importlib.util.spec_from_file_location("sutradhar167_for268",path)
    assert s and s.loader
    m=importlib.util.module_from_spec(s)
    sys.modules[s.name]=m
    s.loader.exec_module(m)
    return m

def main():
    os.umask(0o077)
    assert Path.cwd().resolve()==ROOT,"Run from project root"
    assert not OUT.exists(),"Output exists; refuse overwrite"
    for item in [SOURCE,REF,REFWIN,TOK/"tokenizer.json",
                 QWEN/"config.json",QWEN/"model.safetensors",
                 QWEN/"tokenizer.json",*(p for _,p,_ in MODEL_PATHS)]:
        assert item.is_file(),f"Missing input {item}"
    assert sum(map(len,PASSAGES.values()))==60
    assert all(len(docs)==10 for docs in PASSAGES.values())
    docs=[(lang,i,unicodedata.normalize("NFC",x))
          for lang,parts in PASSAGES.items() for i,x in enumerate(parts,1)]
    assert len({x for _,_,x in docs})==60
    assert all(50<=len(x)<=600 for _,_,x in docs)

    os.environ["HF_HUB_OFFLINE"]="1"
    os.environ["TRANSFORMERS_OFFLINE"]="1"
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer,AutoModelForCausalLM
    assert torch.cuda.is_available()
    torch.set_num_threads(8)
    torch.manual_seed(2026)
    torch.set_grad_enabled(False)
    sys.path.insert(0,str(ROOT/"scripts"))
    from sutradhar_bitnet_model_v2 import Config,SutradharBitNet
    from sutradhar_labs_pqh_v1 import configure_labs_pqh
    loader=load_module(SOURCE)
    sutok=AutoTokenizer.from_pretrained(str(TOK),local_files_only=True,use_fast=True)
    assert (len(sutok),sutok.bos_token_id)==(32000,0)

    dataset_hash=hashlib.sha256(
        json.dumps(docs,ensure_ascii=False,separators=(",",":")).encode("utf-8")
    ).hexdigest()
    result={
        "experiment":"268_newpassage_matched_bpb_gpu_v1",
        "created_utc":dt.datetime.now(dt.timezone.utc).isoformat(),
        "passage_source":"Manually composed new passages embedded in source, without external downloads",
        "dataset_sha256":dataset_hash,
        "passages_per_language":10,
        "num_passages":len(docs),
        "checkpoint_modified":False,
        "training_performed":False,
        "external_model_revision":"8faed761d45a263340a0528343f099c05c9a4323",
        "scoring":"Teacher-forced sum negative log2 likelihood per original UTF8 byte; each model uses its own tokenizer and documented start-of-text convention",
        "qwen_start":"EOS as virtual document-start token",
        "sutradhar_start":"BOS as virtual document-start token",
        "results":{},
        "limitations":[
            "Newly written evaluation passages do not prove independence from all training exposure.",
            "Ten passages per language is too few for population claims.",
            "Texts share topical themes across languages and are not independent samples.",
            "Different tokenizers and start-boundary conventions affect losses.",
            "No linguistic expert has independently validated language variety or naturalness.",
            "This evaluates next-token likelihood, not chat instruction following, human-rated fluency, or factual accuracy.",
            "Qualitative text and exact per-passage outputs may be private research artifacts.",
        ],
    }
    OUT.mkdir(parents=True,exist_ok=False)
    write_json(OUT/"progress.json",result)

    def evaluate(label,model,tok,start_token,vocab,forward_logits):
        rows=[]
        start=time.perf_counter()
        for lang,i,body in docs:
            suffix=tok.encode(body,add_special_tokens=False)
            assert 2<=len(suffix)<=512
            ids=torch.tensor([[start_token]+suffix[:-1]],device="cuda",dtype=torch.long)
            target=torch.tensor(suffix,device="cuda",dtype=torch.long)
            with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
                raw=forward_logits(model,ids)
            assert raw.ndim==3 and raw.shape[0]==1 and raw.shape[1]==len(suffix)
            assert raw.shape[2]==vocab
            ce=F.cross_entropy(raw.float().reshape(-1,vocab),target,reduction="sum")
            nll=float(ce.item())
            assert math.isfinite(nll) and nll>0
            nbytes=len(body.encode("utf-8"))
            row={"language":lang,"index":i,"utf8_bytes":nbytes,
                 "model_tokens":len(suffix),
                 "nll_nats":nll,
                 "bpb":nll/math.log(2)/nbytes}
            rows.append(row)
            if i==10:
                print("SCORED",label,lang,10,"PASSAGES",flush=True)
        summary={}
        for lang in PASSAGES:
            subset=[r for r in rows if r["language"]==lang]
            summary[lang]={
                "documents":len(subset),
                "total_bytes":sum(r["utf8_bytes"] for r in subset),
                "total_tokens":sum(r["model_tokens"] for r in subset),
                "micro_bpb":sum(r["nll_nats"] for r in subset)/math.log(2)/sum(r["utf8_bytes"] for r in subset),
                "macro_document_mean_bpb":statistics.mean(r["bpb"] for r in subset),
            }
            print("BPB",label,lang,round(summary[lang]["micro_bpb"],6),flush=True)
        result["results"][label]={"per_passage":rows,"summary":summary,
                                  "seconds":round(time.perf_counter()-start,2)}
        write_json(OUT/"progress.json",result)

    source_stats={str(p):(p.stat().st_size,p.stat().st_mtime_ns)
                  for _,p,_ in MODEL_PATHS}
    ref=json.loads(REF.read_text(encoding="utf-8"))
    windows=torch.load(REFWIN,map_location="cpu",weights_only=True)

    for key,path,step in MODEL_PATHS:
        print("LOADING_FROZEN",key,flush=True)
        model,_=loader.load_checkpoint(path,step,torch,Config,SutradharBitNet,configure_labs_pqh)
        assert configure_labs_pqh(model,**SCHEDULE)==64
        expected=float(ref["results"][f"{'v6_77420' if step==77420 else 'v4_72420'}__labs_full_checkpoint"]["validation"]["hi"]["per_window_ce"][0])
        w=windows["hi"][0].to("cuda")
        with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
            observed=float(F.cross_entropy(model(w[:-1][None,:]).float().reshape(-1,32000),
                                            w[1:]).item())
        print("REFERENCE",key,"DIFF",abs(expected-observed),flush=True)
        assert abs(expected-observed)<0.002
        evaluate(key,model,sutok,sutok.bos_token_id,32000,lambda m,x:m(x))
        del model,w
        gc.collect()
        torch.cuda.empty_cache()

    print("LOADING_LOCAL_QWEN",QWEN,flush=True)
    qtok=AutoTokenizer.from_pretrained(str(QWEN),trust_remote_code=False,
                                       local_files_only=True,use_fast=True)
    assert qtok.eos_token_id is not None
    qmodel=AutoModelForCausalLM.from_pretrained(str(QWEN),
        torch_dtype=torch.bfloat16,low_cpu_mem_usage=True,
        trust_remote_code=False,local_files_only=True)
    qmodel.to("cuda").eval()
    evaluate("qwen_2_5_1_5b",qmodel,qtok,qtok.eos_token_id,
             qmodel.config.vocab_size,lambda m,x:m(x).logits)
    del qmodel
    gc.collect()
    torch.cuda.empty_cache()

    # Paired micro and document-level comparisons, which do not account for
    # language clusters or prove statistical independence.
    comparisons={}
    for a,b in [("sutradhar_v6","qwen_2_5_1_5b"),
                ("sutradhar_v4","qwen_2_5_1_5b"),
                ("sutradhar_v6","sutradhar_v4")]:
        pa=result["results"][a]["per_passage"]
        pb=result["results"][b]["per_passage"]
        assert len(pa)==len(pb)==len(docs)
        item={}
        for lang in PASSAGES:
            rows=[(x,y) for x,y in zip(pa,pb)
                  if x["language"]==y["language"]==lang]
            assert len(rows)==10 and all(x["index"]==y["index"] and
                    x["utf8_bytes"]==y["utf8_bytes"] for x,y in rows)
            item[lang]={
                "first_model_lower_bpb_documents":sum(x["bpb"]<y["bpb"] for x,y in rows),
                "documents":10,
                "first_model_micro_bpb":result["results"][a]["summary"][lang]["micro_bpb"],
                "second_model_micro_bpb":result["results"][b]["summary"][lang]["micro_bpb"]
            }
        comparisons[f"{a}_vs_{b}"]=item
        print("COMPARISON",a,"VERSUS",b,json.dumps(item),flush=True)
    result["comparisons"]=comparisons
    result["complete"]=True
    result["source_model_files_unchanged"]=all(
        source_stats[str(p)]==(p.stat().st_size,p.stat().st_mtime_ns)
        for _,p,_ in MODEL_PATHS)
    assert result["source_model_files_unchanged"]
    write_json(OUT/"report.json",result)
    print("REPORT",OUT/"report.json",flush=True)
    print("SUTRADHAR_268_NEW_PASSAGE_GPU_COMPARISON_COMPLETE",flush=True)

if __name__=="__main__":
    main()
