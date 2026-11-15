#!/usr/bin/env python3
"""SUTRADHAR 168: read-only token passage overlap audit between train and Script167 eval.

Enumerates exact contiguous 16- and 32-token matches. Uses 64-bit polynomial
hashes ONLY as a lookup accelerator; every apparent hit is checked against the
original 16/32 token values to avoid hash-collision false positives.

Does not assert document independence, semantic leakage clearance, privacy or rights.
Does not export raw text, evaluation IDs, passage fingerprints, or matched locations.
"""
from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT=Path('/workspace/SUTRADHAR_1B_A100_PHASE1')
TRAIN=Path('data/balanced_ablation_train.jsonl')
SOURCE=Path('runs/sutradhar_166_eval_provenance_clean_exact_v1')
OUT=Path('runs/sutradhar_168_token_passage_leakage_audit_v1')
KVALUES=(16,32)
LANGS=('hi','pa','hinglish','en')
BASE=1315423911
MASK=(1<<64)-1
SENTINEL=(1<<32)-1


def tensor_sha(t):
    import numpy as np
    return hashlib.sha256(t.contiguous().numpy().astype(np.int64,copy=False).tobytes()).hexdigest()


def hash_all(seq, k, np):
    """Return (hashes, valid_mask). Sentinel, EOS, BOS and PAD invalidate passages."""
    from numpy.lib.stride_tricks import sliding_window_view
    arr=np.asarray(seq,dtype=np.uint64)
    if len(arr)<k:
        return np.empty(0,dtype=np.uint64),np.empty(0,dtype=bool)
    views=sliding_window_view(arr,k)
    powers=np.array([pow(BASE,k-1-j,1<<64) for j in range(k)],dtype=np.uint64)
    # Numpy unsigned wraparound is intentional; every candidate match is verified.
    with np.errstate(over='ignore'):
        result=(views * powers).sum(axis=1,dtype=np.uint64)
    valid=((views>=3)&(views<32000)).all(axis=1)
    return result, valid


def make_eval_index(evaluation, np):
    """Index only passage hashes from actual 256x257 evaluation tensors."""
    # Under 300k target passages per K across all four evaluation languages.
    indexes={k:defaultdict(list) for k in KVALUES}
    arrays={lang:t.detach().cpu().numpy().astype(np.uint64,copy=False)
            for lang,t in evaluation.items()}
    stats={}
    for lang in LANGS:
        a=arrays[lang]
        if a.ndim!=2 or a.shape[1]!=257:raise AssertionError('Invalid evaluation shape: '+lang)
        total={}
        for k in KVALUES:
            count=0
            for wi,row in enumerate(a):
                hashes,valid=hash_all(row,k,np)
                for p in np.flatnonzero(valid):
                    indexes[k][int(hashes[p])].append((lang,wi,int(p)))
                    count+=1
            total[str(k)]=count
        stats[lang]={'windows':int(a.shape[0]),'indexed_passage_occurrences':total}
        print('EVAL_PASSAGES_INDEXED',lang,json.dumps(total,sort_keys=True),flush=True)
    sorted_hashes={k:np.array(sorted(indexes[k]),dtype=np.uint64) for k in KVALUES}
    return indexes,sorted_hashes,arrays,stats


def scan_batch(texts, row_numbers, tok, indexes, sorted_hashes, arrays, marks, counters, np):
    enc=tok(texts,add_special_tokens=False)['input_ids']
    if len(enc)!=len(texts):raise AssertionError('Tokenizer batch count changed')
    # Append a sentinel between train documents; never match across a document boundary.
    chunks=[]; ends=[]; total=0
    for ids in enc:
        if any(not 0<=int(t)<32000 for t in ids):raise AssertionError('Invalid train token ID')
        a=np.empty(len(ids)+1,dtype=np.uint64)
        if ids:a[:-1]=ids
        a[-1]=SENTINEL
        chunks.append(a)
        total+=len(a)
        ends.append(total)
    seq=np.concatenate(chunks)
    ends=np.array(ends,dtype=np.int64)
    for k in KVALUES:
        hs,valid=hash_all(seq,k,np)
        vh=hs[valid]
        if not len(vh):continue
        lookup=sorted_hashes[k]
        slots=np.searchsorted(lookup,vh)
        ok=(slots<len(lookup))
        # np.where prevents out-of-bounds access when searchsorted returns len.
        safe=np.minimum(slots,len(lookup)-1)
        ok&=lookup[safe]==vh
        valid_positions=np.flatnonzero(valid)
        candidate_positions=valid_positions[ok]
        # Hash collisions are never accepted without an exact 16/32-token comparison.
        for pos in candidate_positions:
            key=int(hs[pos])
            token_slice=seq[pos:pos+k]
            row_idx=int(np.searchsorted(ends,pos,side='right'))
            original_row=row_numbers[row_idx]
            verified=False
            for lang,wi,p in indexes[k][key]:
                if np.array_equal(token_slice,arrays[lang][wi,p:p+k]):
                    verified=True
                    marks[k][lang][wi,max(1,p):p+k]=True
                    counters[k]['matched_eval_passage_occurrences']+=1
                    counters[k]['matched_eval_windows'].add((lang,wi))
            if verified:
                counters[k]['matched_train_rows'].add(original_row)
                counters[k]['verified_train_passage_positions']+=1
    return sum(len(x)-1 for x in chunks)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=ROOT)
    ap.add_argument('--batch-size',type=int,default=96)
    ap.add_argument('--progress-rows',type=int,default=250000)
    ap.add_argument('--max-train-rows',type=int,default=0,
                    help='Only for local smoke tests; a partial run is NOT final clearance')
    args=ap.parse_args()
    if args.batch_size<1 or args.batch_size>512:raise ValueError('Batch size out of range')
    root=args.root.resolve(strict=True)
    source=root/SOURCE
    output=root/OUT
    if output.exists():raise FileExistsError('Refusing to overwrite '+str(output))
    os.umask(0o077)
    import torch
    import numpy as np
    from transformers import AutoTokenizer
    inputs=(root/TRAIN,source/'report.json',source/'evaluation_tokens_PRIVATE.pt',
            root/'tokenizer/sutradhar_hf/tokenizer.json')
    for p in inputs:
        if not p.is_file():raise FileNotFoundError(p)
    provenance=json.loads((source/'report.json').read_text(encoding='utf-8'))
    if provenance.get('all_four_languages_ready') is not True:
        raise AssertionError('Script166 clean windows are not ready')
    tensor_file=source/'evaluation_tokens_PRIVATE.pt'
    h=hashlib.sha256()
    with tensor_file.open('rb') as f:
        for buf in iter(lambda:f.read(8*1024*1024),b''):h.update(buf)
    if h.hexdigest()!=provenance['evaluation_tokens_sha256']:
        raise AssertionError('Evaluation input changed since Script166')
    evaluation=torch.load(tensor_file,map_location='cpu',weights_only=True)
    if set(evaluation)!=set(LANGS):raise AssertionError('Unexpected eval language keys')
    for lang,t in evaluation.items():
        if tensor_sha(t)!=provenance['filtered_eval'][lang]['tensor_sha256']:
            raise AssertionError('Eval tensor does not match provenance '+lang)
    tokenizer=AutoTokenizer.from_pretrained(str(root/'tokenizer/sutradhar_hf'),
                                             local_files_only=True,use_fast=True)
    if (len(tokenizer),tokenizer.bos_token_id,tokenizer.eos_token_id,tokenizer.pad_token_id)!=(32000,0,1,2):
        raise AssertionError('Unexpected tokenizer metadata')
    indexes,sorted_hashes,arrays,eval_stats=make_eval_index(evaluation,np)
    marks={k:{lang:np.zeros_like(arrays[lang],dtype=bool) for lang in LANGS} for k in KVALUES}
    counters={k:{'matched_train_rows':set(),'matched_eval_windows':set(),
                 'verified_train_passage_positions':0,'matched_eval_passage_occurrences':0} for k in KVALUES}
    print('TRAIN_STREAM_PASSAGE_AUDIT_START',flush=True)
    t0=time.monotonic()
    train_count=0;train_token_count=0;batch=[];ids=[]
    with (root/TRAIN).open('r',encoding='utf-8') as f:
        for line_no,line in enumerate(f,1):
            if not line.strip():continue
            obj=json.loads(line)
            if not isinstance(obj,dict) or not isinstance(obj.get('text'),str):
                raise ValueError('Malformed training record line '+str(line_no))
            batch.append(obj['text']);ids.append(line_no)
            train_count+=1
            if len(batch)>=args.batch_size:
                train_token_count+=scan_batch(batch,ids,tokenizer,indexes,sorted_hashes,
                                              arrays,marks,counters,np)
                batch.clear();ids.clear()
            if train_count%args.progress_rows==0:
                print('PASSAGE_AUDIT_PROGRESS',train_count,'ELAPSED_SEC',round(time.monotonic()-t0,1),
                      'MATCHED_TRAIN_ROWS_16',len(counters[16]['matched_train_rows']),flush=True)
            if args.max_train_rows and train_count>=args.max_train_rows:break
    if batch:
        train_token_count+=scan_batch(batch,ids,tokenizer,indexes,sorted_hashes,arrays,marks,counters,np)
    full_scan=args.max_train_rows==0
    if full_scan and train_count!=3109124:
        raise AssertionError(f'Training corpus changed: {train_count} vs expected 3109124')
    result={'script':'168_sutradhar_train_eval_token_passage_audit_v1',
            'time_utc':dt.datetime.now(dt.timezone.utc).isoformat(),
            'source_training_dataset':str(TRAIN),'source_evaluation_dataset':str(SOURCE/'report.json'),
            'training_rows_scanned':train_count,'complete_training_corpus_scanned':full_scan,
            'training_tokens_scanned':train_token_count,
            'batch_size':args.batch_size,'eval_index':eval_stats,
            'results':{},'training_performed':False,'training_approved':False,
            'raw_text_exported':False,'token_ids_exported':False,
            'limitations':[
             'Exact contiguous tokenizer 16- and 32-token overlap only; does not detect all near-duplicates or semantic reuse.',
             'Common boilerplate passages may match without train/test contamination; matched passages need private source review.',
             'Train and evaluation EOS/BOS/PAD are excluded, and matches cannot span train records or evaluation windows.',
             'No independent document sampling, statistical confidence, source-rights, or PII clearance is established.',
             'Matched token counts are computed per 257-token input row and mark positions 1..256 as prediction targets.',
             'The private evaluation windows were used locally; no raw text or token IDs are included in public report.',
             'This scan must finish all 3,109,124 training rows to claim complete exact passage screening.'
            ]}
    for k in KVALUES:
        data={}
        for lang in LANGS:
            masked=marks[k][lang][:,1:]
            affected=int(masked.any(axis=1).sum())
            n=int(masked.shape[0]);targets=int(masked.size)
            hits=int(masked.sum())
            data[lang]={'evaluation_windows':n,'windows_with_passage_match':affected,
                        'windows_without_detected_passage_match':n-affected,
                        'target_positions_covered_by_matched_passages':hits,
                        'total_prediction_target_positions':targets,
                        'target_fraction_covered':round(hits/targets,8)}
            print('PASSAGE_AUDIT_RESULT',k,lang,json.dumps(data[lang]),flush=True)
        result['results'][str(k)]={'per_language':data,
            'train_rows_with_any_verified_passage_match':len(counters[k]['matched_train_rows']),
            'verified_train_passage_positions':counters[k]['verified_train_passage_positions'],
            'verified_eval_passage_occurrences':counters[k]['matched_eval_passage_occurrences']}
    output.mkdir(parents=True,exist_ok=False)
    (output/'report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    lines=['# SUTRADHAR 168 — Exact token-passage overlap screening','',
           '**This is a read-only contamination risk screen, not a claim of complete train/test independence.**','',
           f'Training rows scanned: **{train_count:,}**. Full corpus scanned: **{full_scan}**.','',
           '| Passage length | Language | Eval windows flagged | Target-token positions covered |',
           '|---:|---|---:|---:|']
    for k in KVALUES:
        for lang in LANGS:
            x=result['results'][str(k)]['per_language'][lang]
            lines.append(f'| {k} | {lang} | {x["windows_with_passage_match"]}/{x["evaluation_windows"]} | {x["target_positions_covered_by_matched_passages"]}/{x["total_prediction_target_positions"]} |')
    lines.extend(['','## Limitations',*[f'- {x}' for x in result['limitations']]])
    (output/'SUMMARY.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('REPORT',output/'report.json',flush=True)
    print('SOURCE_CHECKPOINTS_UNMODIFIED True',flush=True)
    print('TRAINING_APPROVED False',flush=True)
    if full_scan:print('SUTRADHAR_168_FULL_TRAIN_TOKEN_PASSAGE_AUDIT_COMPLETE',flush=True)
    else:print('SUTRADHAR_168_PARTIAL_SMOKE_ONLY',flush=True)

if __name__=='__main__':main()
