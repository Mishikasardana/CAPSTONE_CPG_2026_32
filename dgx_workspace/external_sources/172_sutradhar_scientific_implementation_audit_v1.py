#!/usr/bin/env python3
"""SUTRADHAR Script 172: read-only implementation/claim and evidence-gap inventory.

Checks source locations and existing reports. A static source hit is NOT proof of runtime
behavior, prior-art novelty, or measured efficacy. Never opens checkpoint tensors.
"""
from __future__ import annotations
import argparse, ast, csv, hashlib, json, os, re, tempfile
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_ROOT = Path('/workspace/SUTRADHAR_1B_A100_PHASE1')
OUT_REL = Path('runs/sutradhar_172_scientific_implementation_audit_v1')

SOURCES = [
    'scripts/sutradhar_bitnet_model_v2.py',
    'scripts/sutradhar_labs_pqh_v1.py',
    'external_sources/155b_sutradhar_exact_packed_ternary_storage_v1.py',
    'external_sources/157_sutradhar_overnight_packed_loader_longform_v1.py',
    'external_sources/163_sutradhar_packed_cli_memory_probe_v1.py',
    'external_sources/170_sutradhar_strict_passage_matched_gpu_v1.py',
]
REPORTS = {
    'strict_gpu':'runs/sutradhar_170_strict_passage_matched_gpu_v1/report.json',
    'strict_passage_filter':'runs/sutradhar_169_strict_passage_filtered_v1/report.json',
    'ai_assisted_quality':'runs/sutradhar_162_ai_assisted_preliminary_quality_v1/report.json',
    'packed_loader':'runs/sutradhar_157_overnight_packed_loader_longform_v1/report.json',
    'packed_storage':'runs/sutradhar_155b_lossless_ternary_storage_v1/report.json',
    'standalone_cpu_cli':'runs/sutradhar_163_unconstrained_cpu_cli_v1.json',
    'original_train_overlap':'runs/sutradhar_165_train_eval_exact_and_phase2_triage_v1/report.json',
    'phase2_privacy':'runs/sutradhar_164_phase2_readonly_audit_v1/report.json',
}
CLAIMS = [
 ('BitNet/ternary forward path',r'\b(BitLinear|weight_quant|quantize_weight|ternary)\b', 'existing BitNet prior art; not novel by itself'),
 ('LABS threshold/scale logic',r'(threshold_mix|scale_strength|threshold|per_channel_scale|scale)', 'code location only; causality untested'),
 ('PQH soft interpolation',r'(soft_fraction|temperature|pqh|softmax)', 'PQH activity/benefit not evidenced by frozen evaluations'),
 ('cyclic multi-precision',r'(cyclic.*precision|precision.*cyclic|precision_cycle|bitwidth_schedule|precision_schedule)', 'end-to-end execution not verified'),
 ('native packed CPU multiplication',r'(t.?mac|lut_gemm|packed_matmul|packed_linear|lookup_table)', '2-bit storage does not prove native kernel'),
 ('teacher-student distillation',r'(distill|teacher_model|student_model|kl_div)', 'separate training artifact required'),
 ('KV-cache inference',r'(past_key_values|kv_cache|use_cache)', 'independent generation latency/quality check required'),
 ('checkpoint resume',r'(load_state_dict|resume|checkpoint)', 'training logs/checkpoint are stronger evidence than source scan'),
]


def filehash(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def run(root, output=None):
    root=Path(root).resolve(strict=True)
    out=(root/OUT_REL) if output is None else Path(output).resolve()
    if out.exists(): raise FileExistsError(f'Refusing to overwrite {out}')
    inventory=[]; lines_by_source={}; missing=[]
    for rel in SOURCES:
        src=root/rel
        if not src.is_file():
            missing.append(rel); continue
        source=src.read_text(encoding='utf-8',errors='replace')
        try:
            mod=ast.parse(source,filename=rel)
            names=[{'name':node.name,'line':node.lineno,'type':type(node).__name__}
                   for node in ast.walk(mod) if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef))]
            syntax='AST_OK'
        except SyntaxError as exc:
            syntax=f'AST_FAIL:{exc.lineno}';names=[]
        inventory.append({'path':rel,'bytes':src.stat().st_size,'sha256':filehash(src),'syntax':syntax,'symbols':names})
        lines_by_source[rel]=source.splitlines()
    if 'scripts/sutradhar_labs_pqh_v1.py' in missing or 'scripts/sutradhar_bitnet_model_v2.py' in missing:
        raise FileNotFoundError('Core model/LABS code missing: '+repr(missing))
    matrix=[]
    for name,pat,limitation in CLAIMS:
        regex=re.compile(pat,re.I)
        hit=[]
        for rel,lines in lines_by_source.items():
            hits=[i+1 for i,line in enumerate(lines) if regex.search(line) and not line.lstrip().startswith('#')]
            if hits: hit.append({'file':rel,'line_numbers':hits[:24],'total_matching_lines':len(hits)})
        matrix.append({'claim':name,'source_code_references':hit,'source_hit':bool(hit),
                       'verified_claim_status':'SOURCE_REFERENCE_ONLY' if hit else 'NOT_LOCATED_IN_SELECTED_FILES',
                       'limit':limitation})
    report_status={}
    for tag,rel in REPORTS.items():
        path=root/rel
        if not path.is_file():
            report_status[tag]={'exists':False,'path':rel};continue
        try:
            obj=json.loads(path.read_text(encoding='utf-8'))
            keys=sorted(obj.keys()) if isinstance(obj,dict) else []
            ok=True
        except (ValueError,UnicodeError): keys=[];ok=False
        report_status[tag]={'exists':True,'json_valid':ok,'bytes':path.stat().st_size,
                            'sha256':filehash(path),'top_level_keys':keys,'path':rel}
    train_approved=False
    phase2=root/'data/sutradhar_phase2_screened_review_only_v1/manifest.json'
    if phase2.exists():
        p=json.loads(phase2.read_text())
        if p.get('training_approved') is True:
            raise AssertionError('Unexpected approved Phase2 manifest: stop and manually verify')
        train_approved=p.get('training_approved') is True
    patent_refs=[]
    # This is only an inventory. No patent content is copied or interpreted.
    for base in (root/'patents',root/'patent',root/'documents',root/'external_sources'):
        if base.is_dir():
            for path in base.glob('*'):
                if path.is_file() and path.suffix.lower() in ('.pdf','.docx') and 'patent' in path.name.casefold():
                    patent_refs.append(str(path.relative_to(root)))
    report={'script':'172','created_utc':datetime.now(timezone.utc).isoformat(),
            'sources':inventory,'missing_optional_sources':missing,'claims':matrix,
            'report_evidence':report_status,'candidate_patent_files':patent_refs,
            'phase2_training_approved':train_approved,
            'human_review_verified':False,'causal_labs_ablation_verified':False,
            'causal_pqh_ablation_verified':False,'source_rights_verified':False,
            'external_benchmark_verified':False,'actual_8gb_device_verified':False,
            'limitations':['Static code search is not proof of actual behavior, novelty, or patent support.',
                           'Patent document content was not read or legally assessed.',
                           'Existing evaluation comparisons use frozen inference configurations, not separate randomized training runs.',
                           'No original data, checkpoint contents, private reviewer mapping or patent pages are included.']}
    out.parent.mkdir(parents=True,exist_ok=True)
    tmp=Path(tempfile.mkdtemp(prefix='.sutradhar172_',dir=out.parent))
    try:
        (tmp/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
        with (tmp/'claim_to_code_map.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f);w.writerow(['claim','source_reference_count','source_paths_and_lines','evidence_status','research_limit'])
            for c in matrix:
                paths=' | '.join(f'{x["file"]}:{",".join(map(str,x["line_numbers"][:8]))}' for x in c['source_code_references'])
                w.writerow([c['claim'],len(c['source_code_references']),paths,c['verified_claim_status'],c['limit']])
        md=['# SUTRADHAR 172 — implementation/evidence gate','',
            'Static audit only. **A code reference is not proof of novelty or measured efficacy.**','',
            '| Area | Static evidence | Next required verification |','|---|---|---|']
        for c in matrix:
            md.append(f'| {c["claim"]} | {"Found" if c["source_hit"] else "Not located"} | {c["limit"]} |')
        md+=['','## Evidence file availability','']
        for key,val in report_status.items():md.append(f'- {key}: {"available" if val["exists"] else "MISSING"}')
        md+=['','**Phase 2 training approved:** NO','**Independent human evaluation complete:** NO',
             '**Causal LABS/PQH trained-model ablations complete:** NO',
             '**Claim-by-claim legal/patent comparison complete:** NO','',
             'Do not publish generic ternary weights or LUT CPU inference as new without a documented claim-level prior-art comparison.']
        (tmp/'SUMMARY.md').write_text('\n'.join(md)+'\n')
        tmp.rename(out)
    finally:
        if tmp.exists():
            import shutil;shutil.rmtree(tmp)
    print('SUTRADHAR_172_STATIC_CLAIM_EVIDENCE_AUDIT_COMPLETE')
    print('CLAIMS_REVIEWED',len(matrix),'CODE_FILES',len(inventory),'REPORTS_FOUND',sum(v['exists'] for v in report_status.values()))
    print('SUMMARY',out/'SUMMARY.md')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=DEFAULT_ROOT)
    p.add_argument('--output',type=Path,default=None)
    a=p.parse_args();run(a.root,a.output)
