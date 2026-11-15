#!/usr/bin/env python3
"""SUTRADHAR 171: freeze strict evidence + integrity inventory (read-only inputs).

Internal archive, not a public dataset release. The script does not include checkpoints,
private evaluation tensors, corpus records, or raw/AI-assisted reviewer packets.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile, ZIP_DEFLATED

RUNS = Path('runs')
OUT = RUNS / 'sutradhar_171_strict_evidence_snapshot_v1'

REQUIRED = {
    '169_summary': RUNS / 'sutradhar_169_strict_passage_filtered_v1/SUMMARY.md',
    '170_summary': RUNS / 'sutradhar_170_strict_passage_matched_gpu_v1/SUMMARY.md',
    '170_report': RUNS / 'sutradhar_170_strict_passage_matched_gpu_v1/report.json',
    '168_summary': RUNS / 'sutradhar_168_token_passage_leakage_audit_v1/SUMMARY.md',
    '166_report': RUNS / 'sutradhar_166_eval_provenance_clean_exact_v1/report.json',
}

MARKERS = {
    '169': ('logs_sutradhar_169_strict_passage.txt', 'SUTRADHAR_169_STRICT_PASSAGE_WINDOWS_COMPLETE'),
    '170': ('logs_sutradhar_170_strict_gpu.txt', 'SUTRADHAR_170_STRICT_PASSAGE_GPU_EVAL_COMPLETE'),
}

CRITICAL_ARTIFACTS = {
    'full_training_checkpoint': RUNS / 'sutradhar_133_v6_provisional_5000step_v1/checkpoint_step_77420.pt',
    'fp32_inference_export': RUNS / 'sutradhar_148_deadline_inference_export_v1/checkpoint_step_77420_inference_only.pt',
    'packed_ternary_artifact': RUNS / 'sutradhar_155b_lossless_ternary_storage_v1/packed_ternary_lossless_storage_v1.pt',
    'original_evidence_bundle': RUNS / 'sutradhar_156_evidence_handoff_v1/sutradhar_code_reports_tokenizer_v1.zip',
    'packing_addendum': RUNS / 'sutradhar_backup_manifest_20261101/packed_storage_addendum.tar.gz',
}

# Research-internal, human-readable evidence. NO PRIVATE datasets or evaluation windows.
EVIDENCE = [
    RUNS / 'sutradhar_147_deadline_matched_gpu_eval_v1/report.json',
    RUNS / 'sutradhar_148_deadline_inference_export_v1/MANIFEST.json',
    RUNS / 'sutradhar_150_cpu_thread_sweep_v1/report.json',
    RUNS / 'sutradhar_151_cached_labs_pqh_cpu_v1/report.json',
    RUNS / 'sutradhar_152_inplace_cached_cpu_generation_v1/report.json',
    RUNS / 'sutradhar_153_cpu_generation_quality_v1/report.json',
    RUNS / 'sutradhar_154_frozen_schedule_sensitivity_v1/SUMMARY.md',
    RUNS / 'sutradhar_154_frozen_schedule_sensitivity_v1/report.json',
    RUNS / 'sutradhar_155b_lossless_ternary_storage_v1/report.json',
    RUNS / 'sutradhar_156_evidence_handoff_v1/FINAL_STATUS.md',
    RUNS / 'sutradhar_157_overnight_packed_loader_longform_v1/report.json',
    RUNS / 'sutradhar_158b_extended_gpu_validation_fixed_v1/SUMMARY.md',
    RUNS / 'sutradhar_159_paired_uncertainty_158b_v1/report.json',
    RUNS / 'sutradhar_160_extended_matched_v4_v6_gpu_v1/report.json',
    RUNS / 'sutradhar_162_ai_assisted_preliminary_quality_v1/SUMMARY.md',
    RUNS / 'sutradhar_163_unconstrained_cpu_cli_v1.json',
    RUNS / 'sutradhar_164_phase2_readonly_audit_v1/SUMMARY.md',
    RUNS / 'sutradhar_165_train_eval_exact_and_phase2_triage_v1/SUMMARY.md',
    RUNS / 'sutradhar_166_eval_provenance_clean_exact_v1/SUMMARY.md',
    RUNS / 'sutradhar_167_clean_exact_gpu_reevaluation_v1/SUMMARY.md',
    RUNS / 'sutradhar_168_token_passage_leakage_audit_v1/SUMMARY.md',
    RUNS / 'sutradhar_169_strict_passage_filtered_v1/SUMMARY.md',
    RUNS / 'sutradhar_170_strict_passage_matched_gpu_v1/SUMMARY.md',
    RUNS / 'sutradhar_170_strict_passage_matched_gpu_v1/report.json',
]
CODE = [
    Path('scripts/sutradhar_bitnet_model_v2.py'),
    Path('scripts/sutradhar_labs_pqh_v1.py'),
    Path('external_sources/155b_sutradhar_exact_packed_ternary_storage_v1.py'),
    Path('external_sources/157_sutradhar_overnight_packed_loader_longform_v1.py'),
    Path('external_sources/159_sutradhar_paired_uncertainty_158b_v1.py'),
    Path('external_sources/160_sutradhar_extended_v4_v6_gpu_comparison_v1.py'),
    Path('external_sources/162_sutradhar_ai_assisted_quality_analysis_v1.py'),
    Path('external_sources/163_sutradhar_packed_cli_memory_probe_v1.py'),
    Path('external_sources/164_sutradhar_phase2_readonly_privacy_exact_overlap_v1.py'),
    Path('external_sources/165_sutradhar_train_eval_decontamination_triage_v1.py'),
    Path('external_sources/166_sutradhar_eval_sample_provenance_and_clean_windows_v1.py'),
    Path('external_sources/167_sutradhar_clean_exact_matched_gpu_reevaluation_v1.py'),
    Path('external_sources/168_sutradhar_train_eval_token_passage_audit_v1.py'),
    Path('external_sources/169_sutradhar_strict_passage_filtered_windows_v1.py'),
    Path('external_sources/170_sutradhar_strict_passage_matched_gpu_v1.py'),
    Path('external_sources/169_170_sutradhar_run_sequential.sh'),
    Path('external_sources/171_sutradhar_strict_evidence_snapshot_v1.py'),
]

EXPECTED = {
    'v6_77420__labs_full_checkpoint': [3.896253, 3.812377, 2.604896, 2.244924],
    'v6_77420__labs_threshold_only': [3.898465, 3.815068, 2.605930, 2.250472],
    'v6_77420__bitnet_reference_no_labs': [3.900517, 3.814781, 2.615107, 2.255316],
    'v4_72420__labs_full_checkpoint': [3.902030, 3.812936, 2.609537, 2.256680],
}

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def parse_results(markdown: str) -> dict[str, list[float]]:
    found = {}
    for ln in markdown.splitlines():
        cells = [x.strip() for x in ln.strip().strip('|').split('|')]
        if len(cells) == 5 and cells[0] in EXPECTED:
            found[cells[0]] = [float(v) for v in cells[1:]]
    for name, values in EXPECTED.items():
        if name not in found:
            raise RuntimeError(f'Missing strict results row {name}')
        if any(abs(a-b) > 2e-6 for a,b in zip(values, found[name])):
            raise RuntimeError(f'Unexpected strict results for {name}: {found[name]}')
    return found

def create(root: Path, verify_hashes: bool=True) -> None:
    import os
    os.chdir(root)
    for name, path in REQUIRED.items():
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f'Missing required {name}: {path}')
    for name, (file, marker) in MARKERS.items():
        p = Path(file)
        if not p.is_file() or marker not in p.read_text(errors='replace'):
            raise RuntimeError(f'Script {name} not verified complete: {file}')
    missing_critical = [str(path) for path in CRITICAL_ARTIFACTS.values() if not path.is_file() or path.stat().st_size == 0]
    if missing_critical:
        raise FileNotFoundError('Critical backup inputs missing: ' + ', '.join(missing_critical))
    prior = RUNS/'sutradhar_169_strict_passage_filtered_v1/report.json'
    if not prior.is_file():
        raise FileNotFoundError(prior)
    strict_rows = parse_results(REQUIRED['170_summary'].read_text())
    assert '224' in REQUIRED['169_summary'].read_text() and '235' in REQUIRED['169_summary'].read_text(), 'Window-count verification failed'

    if OUT.exists():
        raise FileExistsError(f'Refusing overwrite of {OUT}; existing snapshot remains unchanged')
    OUT.mkdir(parents=True)
    manifest = {
        'purpose':'Internal reproducibility snapshot; not a public release or rights clearance',
        'created_utc':dt.datetime.now(dt.timezone.utc).isoformat(),
        'strict_retained_windows':{'hi':224,'pa':235,'hinglish':256,'en':256},
        'strict_results_CE':strict_rows,
        'per_language_prediction_target_positions':{'hi':224*256,'pa':235*256,'hinglish':65536,'en':65536},
        'artifacts':{}, 'included_files':[], 'missing_optional_files':[],
        'external_backup_verified':False,
        'actual_8gb_hardware_test_verified':False,
        'human_quality_review_completed':False,
        'causal_LABS_PQH_training_ablation_completed':False,
        'phase2_training_approved':False,
    }
    all_files = []
    for p in list(dict.fromkeys(EVIDENCE+CODE)):
        if not p.is_file():
            manifest['missing_optional_files'].append(str(p)); continue
        if p.stat().st_size > 25*1024*1024:
            manifest['missing_optional_files'].append(f'too_large_excluded: {p}'); continue
        all_files.append(p)
    # No source data or private human review should be placed in this ZIP.
    forbidden = ('PRIVATE', 'private', 'token_ids', 'eval_windows', '.jsonl', 'reviewer_packet')
    all_files = [p for p in all_files if not any(w in str(p) for w in forbidden)]

    summary = f'''# SUTRADHAR — strict evaluation evidence snapshot\n\nInternal, read-only evidence freeze for the 1.104B checkpoint at step 77,420. **Not a public release.**\n\n## Strict matched cross-entropy (lower is better)\n\n{REQUIRED['170_summary'].read_text().strip()}\n\n## Audit status\n\n- Scripts 169 and 170 completed successfully. 971 windows retained (224 Hindi, 235 Punjabi, 256 Hinglish, 256 English); 53 windows excluded because 16-token passages matched training.\n- Earlier comparisons were measured on different window sets; do not present those loss numbers as directly paired with the strict results.\n- The full trained LABS inference setting is best on the four strict datasets, but this is **not** an independent causal training ablation.\n- Punjabi V6 minus V4 CE is very small; do not claim an established improvement.\n- Human quality remains unverified; 60 preliminary AI-assisted scores must not be represented as human ratings.\n- Source rights for review-only Phase 2 are not cleared; do not train on this corpus.\n- Packed storage and CPU generation have been demonstrated, but the kernel operates on reconstructed FP32 matrices; consumer 8GB deployment unverified.\n- Original checkpoints and evidence need independent backups outside DGX before allocation expiry.\n- Semantic/paraphrase contamination, independent-document intervals, external baselines, novel-kernel performance, and PQH causal effect remain unverified.\n\n**Use this snapshot as a research-internal archive, not a claim of project completion.**\n'''
    (OUT/'SUMMARY.md').write_text(summary)
    with ZipFile(OUT/'strict_evidence_snapshot.zip','w',compression=ZIP_DEFLATED,compresslevel=6) as z:
        z.writestr('RESEARCH_INTERNAL_SUMMARY.md',summary)
        for p in all_files:
            z.write(p, arcname=str(p))
            manifest['included_files'].append({'path':str(p),'bytes':p.stat().st_size,'sha256':sha256(p)})
        z.writestr('INTERNAL_EVIDENCE_WARNING.txt', 'Contains code and research reports only; review before any public redistribution. No dataset rights conferred.\n')
    print('SNAPSHOT_ZIP_FILES',len(all_files))
    print('SNAPSHOT_ZIP_BYTES',(OUT/'strict_evidence_snapshot.zip').stat().st_size)
    for name,p in CRITICAL_ARTIFACTS.items():
        if not p.is_file():
            manifest['artifacts'][name]={'status':'MISSING'}
            print('CRITICAL_ARTIFACT_MISSING',name,str(p))
            continue
        status = {'path':str(p),'bytes':p.stat().st_size}
        if verify_hashes:
            status['sha256']=sha256(p)
            print('CRITICAL_SHA256',name,status['bytes'],status['sha256'])
        else:
            print('CRITICAL_PRESENT_HASH_NOT_VERIFIED',name,status['bytes'])
        manifest['artifacts'][name]=status
    snap_hash=sha256(OUT/'strict_evidence_snapshot.zip')
    manifest['artifacts']['strict_evidence_snapshot']={
        'path':str(OUT/'strict_evidence_snapshot.zip'),
        'bytes':(OUT/'strict_evidence_snapshot.zip').stat().st_size,
        'sha256':snap_hash,
    }
    (OUT/'MANIFEST.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    with (OUT/'DOWNLOAD_SHA256.txt').open('w') as f:
        for a in manifest['artifacts'].values():
            if 'sha256' in a:
                f.write(a['sha256']+'  '+a['path']+'\n')
    print('SNAPSHOT_DIR',OUT.resolve())
    print('TRAINING_APPROVED',False)
    print('OFF_DGX_BACKUP_VERIFIED',False)
    print('SUTRADHAR_171_EVIDENCE_SNAPSHOT_COMPLETE')

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root',type=Path,default=Path.cwd())
    p.add_argument('--skip-checkpoint-hashes',action='store_true',help='Only safe for quick dry run; for real backup use default')
    args=p.parse_args()
    create(args.project_root.resolve(),not args.skip_checkpoint_hashes)

if __name__ == '__main__':
    main()
