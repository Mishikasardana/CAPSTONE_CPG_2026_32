#!/usr/bin/env python3
"""Source-only, review-first DGX supplemental collector (no data, weights, logs).

Run on DGX. The ZIP is not approved for publication until manually reviewed.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import zipfile

GROUPS = {
  "baseline_1b_and_tokenizer": [
    "scripts/01_verify_inputs.py",
    "scripts/02_make_clean_eval_split.py",
    "scripts/03_pack_dataset.py",
    "scripts/04_build_sutradhar_llama.py",
    "scripts/05_train_1b.py",
    "scripts/21_build_native_smoke_cache.py",
    "scripts/22_train_native_100m_smoke.py",
    "scripts/24_build_native_stage1_cache.py",
    "scripts/26_build_sutradhar_1b_cache.py",
    "scripts/27_train_sutradhar_1b.py",
    "scripts/28_build_sutradhar_1b_cache_h100.py",
    "scripts/33_sutradhar_bitnet_arch.py",
    "scripts/34_sutradhar_bitnet_arch_v2.py",
    "scripts/36_train_sutradhar_bitnet_1b.py",
    "scripts/37_export_bitnet_1b.py",
    "scripts/42_teacher_student_ce.py",
    "scripts/43_bitnet_kd_pilot.py",
    "scripts/44_bitnet_ce_control.py"
  ],
  "multilingual_training": [
    "scripts/54_build_multilingual_cache.py",
    "scripts/55_multilingual_bitnet_pilot.py",
    "scripts/57_multilingual_extension.py",
    "scripts/60_multilingual_training_v2.py",
    "scripts/63_multilingual_training_v3.py",
    "scripts/64_train_sutradhar_to_50k.py",
    "scripts/72_train_labs_pqh_100step.py",
    "scripts/74_train_labs_pqh_overnight.py",
    "scripts/85_tokenize_all_sutradhar.py",
    "scripts/89_train_multilingual_tokenizer_v3.py",
    "scripts/95_original_tokenizer_v2_100step.py",
    "scripts/100_finalize_hinglish_v3_candidate.py",
    "scripts/105_build_corpus_v3_pilot.py",
    "scripts/106_resume_sutradhar_v3_20step.py",
    "scripts/111_continue_sutradhar_v3_long_5000step.py",
    "scripts/117_prepare_sutradhar_v4_experimental.py",
    "scripts/118_pack_sutradhar_v4_matched_pilots.py",
    "scripts/119_train_sutradhar_v3_v4_matched_100step.py",
    "scripts/120_compare_sutradhar_v3_v4_100step.py",
    "scripts/122_sutradhar_paired_eos_probe.py",
    "scripts/123_continue_sutradhar_v3_control_200step.py",
    "scripts/124_prepare_sutradhar_v5_length_ablation.py",
    "scripts/125_pack_sutradhar_v5_length_matched.py",
    "scripts/126_train_sutradhar_v5_length_100step.py",
    "scripts/127_pack_sutradhar_v6_gov_matched.py",
    "scripts/128_train_sutradhar_v6_gov_mix_100step.py",
    "scripts/129_pack_sutradhar_v6_privacy_filtered.py",
    "scripts/130_train_sutradhar_v6_privacy_filtered_100step_v2.py",
    "scripts/132_train_sutradhar_v6_provisional_noncommercial_100step_v1.py",
    "scripts/133_continue_sutradhar_v6_provisional_5000step_v1.py"
  ],
  "gpu_baselines_evaluations": [
    "external_sources/147_sutradhar_deadline_matched_gpu_evaluation_v1.py",
    "external_sources/148_sutradhar_inference_export_and_deadline_bundle_v1.py",
    "external_sources/158b_sutradhar_extended_gpu_validation_fixed_v1.py",
    "external_sources/160_sutradhar_extended_v4_v6_gpu_comparison_v1.py",
    "external_sources/167_sutradhar_clean_exact_matched_gpu_reevaluation_v1.py",
    "external_sources/170_sutradhar_strict_passage_matched_gpu_v1.py",
    "external_sources/172_sutradhar_scientific_implementation_audit_v1.py",
    "external_sources/198_sutradhar_v6_variable_length_eval_v1.py",
    "external_sources/200_sutradhar_v6_bf16_matched_eval_v1.py",
    "external_sources/201_sutradhar_matched_internal_baselines_v1.py",
    "external_sources/202_sutradhar_qwen_matched_bpb_v1.py",
    "external_sources/203_sutradhar_paired_bootstrap_v1.py",
    "external_sources/237_sutradhar_bounded_gpu_soak_v1.py",
    "external_sources/253_sutradhar_v6_variable_length_bf16_v1.py",
    "external_sources/sutradhar_255_gpu_multilingual_generation_v1.py",
    "external_sources/sutradhar_258_gpu_qwen_generation_baseline_v1.py",
    "external_sources/sutradhar_263_multilingual_forced_choice_gpu_v1.py",
    "external_sources/sutradhar_264_synthetic_matched_train_ablation_v1.py",
    "external_sources/sutradhar_265_synthetic_teacher_student_distillation_v1.py",
    "external_sources/sutradhar_266_synthetic_cyclic_precision_gpu_v1.py",
    "external_sources/sutradhar_267_fullscale_gradient_integration_gpu_v1.py",
    "external_sources/sutradhar_268_newpassage_matched_bpb_gpu_v1.py",
    "external_sources/sutradhar_269_blind_multilingual_quality_pack_gpu_v1.py",
    "external_sources/sutradhar_270_fullscale_multistep_synthetic_ablation_gpu_v1.py",
    "external_sources/sutradhar_271_v3_v4_v6_checkpoint_selection_gpu_v1.py",
    "external_sources/sutradhar_272_packed_ternary_exception_impact_gpu_v1.py"
  ],
  "provenance_qa_audit": [
    "external_sources/164_sutradhar_phase2_readonly_privacy_exact_overlap_v1.py",
    "external_sources/165_sutradhar_train_eval_decontamination_triage_v1.py",
    "external_sources/168_sutradhar_train_eval_token_passage_audit_v1.py",
    "external_sources/171_sutradhar_strict_evidence_snapshot_v1.py",
    "external_sources/204_sutradhar_provenance_preflight_v1.py",
    "external_sources/208_sutradhar_selected_source_overlap_v1.py",
    "external_sources/212_sutradhar_ancestral_cache_token_screen_v2.py",
    "external_sources/218_sutradhar_original_1b_cache_token_screen_v1.py",
    "external_sources/219_sutradhar_ancestral_overlap_union_sensitivity_v1.py",
    "external_sources/220_sutradhar_original_tokenizer_provenance_preflight_v1.py",
    "external_sources/221_sutradhar_independent_eval_intake_v1.py"
  ]
}
ALLOWLIST = [p for paths in GROUPS.values() for p in paths]
DANGEROUS = [
    re.compile(rb'-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----'),
    re.compile(rb'(?i)github_pat_[A-Za-z0-9_]{30,}'),
    re.compile(rb'(?i)gh[pousr]_[A-Za-z0-9_]{30,}'),
    re.compile(rb'(?i)hf_[A-Za-z0-9]{30,}'),
    re.compile(rb'(?i)sk-[A-Za-z0-9_-]{30,}'),
]

def run():
    p = argparse.ArgumentParser(description='Archive curated source scripts for MANUAL REVIEW, no raw experiment records')
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    root=a.root.expanduser().resolve(strict=True)
    out=a.out.expanduser().resolve()
    out.parent.mkdir(parents=True,exist_ok=True)
    if root in out.parents: raise SystemExit('Refusing output ZIP inside project tree')
    report={'scope':'source-only manual review; NOT publication-approved', 'groups':GROUPS, 'files':[], 'missing':[], 'skipped':[], 'other_candidates_not_archived':[]}
    chosen=[]
    for group, relpaths in GROUPS.items():
        for rel in relpaths:
            path=root/rel
            if not path.is_file():
                report['missing'].append(rel);continue
            if path.is_symlink() or root not in path.resolve().parents:
                report['skipped'].append({'path':rel,'reason':'symlink or outside root'});continue
            if path.suffix.lower() not in ('.py','.cpp'):
                report['skipped'].append({'path':rel,'reason':'extension disallowed'});continue
            if path.stat().st_size>150_000:
                report['skipped'].append({'path':rel,'reason':'source size limit'});continue
            data=path.read_bytes()
            if any(pattern.search(data) for pattern in DANGEROUS):
                report['skipped'].append({'path':rel,'reason':'possible embedded credential marker; review locally'});continue
            sha=hashlib.sha256(data).hexdigest()
            report['files'].append({'path':rel,'sha256':sha,'size_bytes':len(data),'group':group})
            chosen.append((rel,data))
    with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for rel,data in chosen:
            z.writestr('review_sources/'+rel,data)
        z.writestr('SOURCE_REVIEW_MANIFEST.json',json.dumps(report,indent=2)+'\n')
    print('STEP218_SOURCE_COLLECTION',json.dumps({'archive':str(out),'source_files':len(chosen), 'missing':len(report['missing']), 'skipped':len(report['skipped']), 'bytes':out.stat().st_size}))
    print('MANUAL_REVIEW_REQUIRED_NO_GIT_PUSH')

if __name__=='__main__':run()
