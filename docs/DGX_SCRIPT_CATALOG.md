# DGX training, benchmark, and governance source catalog

> **Source inventory only.** Every entry below was copied byte-for-byte from the uploaded `sutradhar_training_bench_review_218.zip` (85 files; 0 missing). File integrity is recorded in `docs/manifests/dgx_training_source_manifest_218.json`. Being present **does not mean a run succeeded**, or that its data and rights were approved.

All paths below are relative to `dgx_workspace/`, retaining the original DGX `scripts/` and `external_sources/` layout. Original scripts often assume `/workspace/SUTRADHAR_1B_A100_PHASE1`, model assets, GPUs and historical output files. They are **not turnkey or safe to run blindly**.

## Original 1B model, baseline training, tokenization and student/teacher pilots

Dataset verification; original LLaMA baseline; native ternary cache, train/export; initial distillation and controls

| Original relative file | Declared description or purpose |
|---|---|
| [`scripts/01_verify_inputs.py`](../dgx_workspace/scripts/01_verify_inputs.py) | 01 verify inputs |
| [`scripts/02_make_clean_eval_split.py`](../dgx_workspace/scripts/02_make_clean_eval_split.py) | 02 make clean eval split |
| [`scripts/03_pack_dataset.py`](../dgx_workspace/scripts/03_pack_dataset.py) | 03 pack dataset |
| [`scripts/04_build_sutradhar_llama.py`](../dgx_workspace/scripts/04_build_sutradhar_llama.py) | 04 build sutradhar llama |
| [`scripts/05_train_1b.py`](../dgx_workspace/scripts/05_train_1b.py) | 05 train 1b |
| [`scripts/21_build_native_smoke_cache.py`](../dgx_workspace/scripts/21_build_native_smoke_cache.py) | 21 build native smoke cache |
| [`scripts/22_train_native_100m_smoke.py`](../dgx_workspace/scripts/22_train_native_100m_smoke.py) | 22 train native 100m smoke |
| [`scripts/24_build_native_stage1_cache.py`](../dgx_workspace/scripts/24_build_native_stage1_cache.py) | 24 build native stage1 cache |
| [`scripts/26_build_sutradhar_1b_cache.py`](../dgx_workspace/scripts/26_build_sutradhar_1b_cache.py) | 26 build sutradhar 1b cache |
| [`scripts/27_train_sutradhar_1b.py`](../dgx_workspace/scripts/27_train_sutradhar_1b.py) | 27 train sutradhar 1b |
| [`scripts/28_build_sutradhar_1b_cache_h100.py`](../dgx_workspace/scripts/28_build_sutradhar_1b_cache_h100.py) | 28 build sutradhar 1b cache h100 |
| [`scripts/33_sutradhar_bitnet_arch.py`](../dgx_workspace/scripts/33_sutradhar_bitnet_arch.py) | 33 sutradhar bitnet arch |
| [`scripts/34_sutradhar_bitnet_arch_v2.py`](../dgx_workspace/scripts/34_sutradhar_bitnet_arch_v2.py) | 34 sutradhar bitnet arch v2 |
| [`scripts/36_train_sutradhar_bitnet_1b.py`](../dgx_workspace/scripts/36_train_sutradhar_bitnet_1b.py) | 36 train sutradhar bitnet 1b |
| [`scripts/37_export_bitnet_1b.py`](../dgx_workspace/scripts/37_export_bitnet_1b.py) | 37 export bitnet 1b |
| [`scripts/42_teacher_student_ce.py`](../dgx_workspace/scripts/42_teacher_student_ce.py) | 42 teacher student ce |
| [`scripts/43_bitnet_kd_pilot.py`](../dgx_workspace/scripts/43_bitnet_kd_pilot.py) | 43 bitnet kd pilot |
| [`scripts/44_bitnet_ce_control.py`](../dgx_workspace/scripts/44_bitnet_ce_control.py) | 44 bitnet ce control |

## Multilingual tokenizer, sampling and V3–V6 experiments

Multilingual/romanized source preparation; fixed-step paired variants; length-matched packing; governance/privacy candidate paths

| Original relative file | Declared description or purpose |
|---|---|
| [`scripts/54_build_multilingual_cache.py`](../dgx_workspace/scripts/54_build_multilingual_cache.py) | 54 build multilingual cache |
| [`scripts/55_multilingual_bitnet_pilot.py`](../dgx_workspace/scripts/55_multilingual_bitnet_pilot.py) | 55 multilingual bitnet pilot |
| [`scripts/57_multilingual_extension.py`](../dgx_workspace/scripts/57_multilingual_extension.py) | 57 multilingual extension |
| [`scripts/60_multilingual_training_v2.py`](../dgx_workspace/scripts/60_multilingual_training_v2.py) | 60 multilingual training v2 |
| [`scripts/63_multilingual_training_v3.py`](../dgx_workspace/scripts/63_multilingual_training_v3.py) | 63 multilingual training v3 |
| [`scripts/64_train_sutradhar_to_50k.py`](../dgx_workspace/scripts/64_train_sutradhar_to_50k.py) | 64 train sutradhar to 50k |
| [`scripts/72_train_labs_pqh_100step.py`](../dgx_workspace/scripts/72_train_labs_pqh_100step.py) | 72 train labs pqh 100step |
| [`scripts/74_train_labs_pqh_overnight.py`](../dgx_workspace/scripts/74_train_labs_pqh_overnight.py) | 74 train labs pqh overnight |
| [`scripts/85_tokenize_all_sutradhar.py`](../dgx_workspace/scripts/85_tokenize_all_sutradhar.py) | Stream all known SUTRADHAR prepared sources, optionally massive raw sources. |
| [`scripts/89_train_multilingual_tokenizer_v3.py`](../dgx_workspace/scripts/89_train_multilingual_tokenizer_v3.py) | SUTRADHAR 32K balanced tokenizer *candidate*. Never modifies the model or baseline tokenizer. |
| [`scripts/95_original_tokenizer_v2_100step.py`](../dgx_workspace/scripts/95_original_tokenizer_v2_100step.py) | 95 original tokenizer v2 100step |
| [`scripts/100_finalize_hinglish_v3_candidate.py`](../dgx_workspace/scripts/100_finalize_hinglish_v3_candidate.py) | Conservative, non-destructive Hinglish v3 cleaning and quarantine. |
| [`scripts/105_build_corpus_v3_pilot.py`](../dgx_workspace/scripts/105_build_corpus_v3_pilot.py) | Create a deterministic, language-balanced Corpus v3 *candidate* pilot. |
| [`scripts/106_resume_sutradhar_v3_20step.py`](../dgx_workspace/scripts/106_resume_sutradhar_v3_20step.py) | SUTRADHAR original-tokenizer Corpus-v3 *provisional* 20-step resume. |
| [`scripts/111_continue_sutradhar_v3_long_5000step.py`](../dgx_workspace/scripts/111_continue_sutradhar_v3_long_5000step.py) | SUTRADHAR original-tokenizer Corpus-v3 *provisional* 5000-step monitored continuation. |
| [`scripts/117_prepare_sutradhar_v4_experimental.py`](../dgx_workspace/scripts/117_prepare_sutradhar_v4_experimental.py) | SUTRADHAR 117 -- conservative, auditable v4 experimental candidate. |
| [`scripts/118_pack_sutradhar_v4_matched_pilots.py`](../dgx_workspace/scripts/118_pack_sutradhar_v4_matched_pilots.py) | SUTRADHAR 118 -- build equal-size v3 CONTROL and v4 EXPERIMENT caches. |
| [`scripts/119_train_sutradhar_v3_v4_matched_100step.py`](../dgx_workspace/scripts/119_train_sutradhar_v3_v4_matched_100step.py) | SUTRADHAR 119: matched 100-step v3 control vs v4 experimental. |
| [`scripts/120_compare_sutradhar_v3_v4_100step.py`](../dgx_workspace/scripts/120_compare_sutradhar_v3_v4_100step.py) | SUTRADHAR 120 -- read-only comparison of matched v3/v4 100-step pilots. |
| [`scripts/122_sutradhar_paired_eos_probe.py`](../dgx_workspace/scripts/122_sutradhar_paired_eos_probe.py) | SUTRADHAR 122: read-only paired generation/EOS probe (baseline, V3, V4). |
| [`scripts/123_continue_sutradhar_v3_control_200step.py`](../dgx_workspace/scripts/123_continue_sutradhar_v3_control_200step.py) | SUTRADHAR 123: checkpoint-safe V3-control bounded 200-step continuation. |
| [`scripts/124_prepare_sutradhar_v5_length_ablation.py`](../dgx_workspace/scripts/124_prepare_sutradhar_v5_length_ablation.py) | SUTRADHAR 124: prepare an immutable, length-enriched *candidate*, no training. |
| [`scripts/125_pack_sutradhar_v5_length_matched.py`](../dgx_workspace/scripts/125_pack_sutradhar_v5_length_matched.py) | SUTRADHAR 125: pack V5 length-ablation candidate against existing V4 control. |
| [`scripts/126_train_sutradhar_v5_length_100step.py`](../dgx_workspace/scripts/126_train_sutradhar_v5_length_100step.py) | SUTRADHAR 126: matched V5 length-ablation 100-step diagnostic pilot. |
| [`scripts/127_pack_sutradhar_v6_gov_matched.py`](../dgx_workspace/scripts/127_pack_sutradhar_v6_gov_matched.py) | 127 pack sutradhar v6 gov matched |
| [`scripts/128_train_sutradhar_v6_gov_mix_100step.py`](../dgx_workspace/scripts/128_train_sutradhar_v6_gov_mix_100step.py) | SUTRADHAR 128: matched V6 length-ablation 100-step diagnostic pilot. |
| [`scripts/129_pack_sutradhar_v6_privacy_filtered.py`](../dgx_workspace/scripts/129_pack_sutradhar_v6_privacy_filtered.py) | 129 pack sutradhar v6 privacy filtered |
| [`scripts/130_train_sutradhar_v6_privacy_filtered_100step_v2.py`](../dgx_workspace/scripts/130_train_sutradhar_v6_privacy_filtered_100step_v2.py) | SUTRADHAR 130: V6 privacy-filtered Hindi, matched 100-step diagnostic pilot. |
| [`scripts/132_train_sutradhar_v6_provisional_noncommercial_100step_v1.py`](../dgx_workspace/scripts/132_train_sutradhar_v6_provisional_noncommercial_100step_v1.py) | SUTRADHAR 130: V6 privacy-filtered Hindi, matched 100-step diagnostic pilot. |
| [`scripts/133_continue_sutradhar_v6_provisional_5000step_v1.py`](../dgx_workspace/scripts/133_continue_sutradhar_v6_provisional_5000step_v1.py) | SUTRADHAR 130: V6 privacy-filtered Hindi, matched 100-step diagnostic pilot. |

## GPU benchmarks, comparisons and later ablations

Matched evaluation, BPB, checkpoint selection, bootstrap and synthetic studies; source only without result files

| Original relative file | Declared description or purpose |
|---|---|
| [`external_sources/147_sutradhar_deadline_matched_gpu_evaluation_v1.py`](../dgx_workspace/external_sources/147_sutradhar_deadline_matched_gpu_evaluation_v1.py) | Deadline-first, inference-only matched V4/V6 comparison for SUTRADHAR. |
| [`external_sources/148_sutradhar_inference_export_and_deadline_bundle_v1.py`](../dgx_workspace/external_sources/148_sutradhar_inference_export_and_deadline_bundle_v1.py) | Export a LOSSLESS, FP32, optimizer-free SUTRADHAR V6 inference checkpoint. |
| [`external_sources/158b_sutradhar_extended_gpu_validation_fixed_v1.py`](../dgx_workspace/external_sources/158b_sutradhar_extended_gpu_validation_fixed_v1.py) | SUTRADHAR 158b: legitimate finite GPU experiment, extended validation. |
| [`external_sources/160_sutradhar_extended_v4_v6_gpu_comparison_v1.py`](../dgx_workspace/external_sources/160_sutradhar_extended_v4_v6_gpu_comparison_v1.py) | SUTRADHAR 160: matched V4/V6 expanded held-out GPU evaluation. |
| [`external_sources/167_sutradhar_clean_exact_matched_gpu_reevaluation_v1.py`](../dgx_workspace/external_sources/167_sutradhar_clean_exact_matched_gpu_reevaluation_v1.py) | SUTRADHAR 167: V4/V6 and frozen LABS comparisons on Script166 train-exact-filtered eval. |
| [`external_sources/170_sutradhar_strict_passage_matched_gpu_v1.py`](../dgx_workspace/external_sources/170_sutradhar_strict_passage_matched_gpu_v1.py) | SUTRADHAR 170: matched V4/V6 and frozen LABS tests on Script169 passage-filtered windows. |
| [`external_sources/172_sutradhar_scientific_implementation_audit_v1.py`](../dgx_workspace/external_sources/172_sutradhar_scientific_implementation_audit_v1.py) | SUTRADHAR Script 172: read-only implementation/claim and evidence-gap inventory. |
| [`external_sources/198_sutradhar_v6_variable_length_eval_v1.py`](../dgx_workspace/external_sources/198_sutradhar_v6_variable_length_eval_v1.py) | 198 sutradhar v6 variable length eval v1 |
| [`external_sources/200_sutradhar_v6_bf16_matched_eval_v1.py`](../dgx_workspace/external_sources/200_sutradhar_v6_bf16_matched_eval_v1.py) | 200 sutradhar v6 bf16 matched eval v1 |
| [`external_sources/201_sutradhar_matched_internal_baselines_v1.py`](../dgx_workspace/external_sources/201_sutradhar_matched_internal_baselines_v1.py) | 201 sutradhar matched internal baselines v1 |
| [`external_sources/202_sutradhar_qwen_matched_bpb_v1.py`](../dgx_workspace/external_sources/202_sutradhar_qwen_matched_bpb_v1.py) | 202 sutradhar qwen matched bpb v1 |
| [`external_sources/203_sutradhar_paired_bootstrap_v1.py`](../dgx_workspace/external_sources/203_sutradhar_paired_bootstrap_v1.py) | Read-only paired evaluation analysis for SUTRADHAR Script 202. |
| [`external_sources/237_sutradhar_bounded_gpu_soak_v1.py`](../dgx_workspace/external_sources/237_sutradhar_bounded_gpu_soak_v1.py) | Bounded, checkpoint-free A100 BF16 GPU readiness characterization. |
| [`external_sources/253_sutradhar_v6_variable_length_bf16_v1.py`](../dgx_workspace/external_sources/253_sutradhar_v6_variable_length_bf16_v1.py) | 253 sutradhar v6 variable length bf16 v1 |
| [`external_sources/sutradhar_255_gpu_multilingual_generation_v1.py`](../dgx_workspace/external_sources/sutradhar_255_gpu_multilingual_generation_v1.py) | SUTRADHAR 255: paired V6/V4 GPU generation audit using authored generic prompts. |
| [`external_sources/sutradhar_258_gpu_qwen_generation_baseline_v1.py`](../dgx_workspace/external_sources/sutradhar_258_gpu_qwen_generation_baseline_v1.py) | Experiment 258: offline, matched-prompt Qwen qualitative GPU baseline. |
| [`external_sources/sutradhar_263_multilingual_forced_choice_gpu_v1.py`](../dgx_workspace/external_sources/sutradhar_263_multilingual_forced_choice_gpu_v1.py) | Experiment 263: multilingual forced-choice ability. Frozen GPU models only. |
| [`external_sources/sutradhar_264_synthetic_matched_train_ablation_v1.py`](../dgx_workspace/external_sources/sutradhar_264_synthetic_matched_train_ablation_v1.py) | SUTRADHAR 264: MATCHED synthetic train-time LABS/PQH feasibility ablation. |
| [`external_sources/sutradhar_265_synthetic_teacher_student_distillation_v1.py`](../dgx_workspace/external_sources/sutradhar_265_synthetic_teacher_student_distillation_v1.py) | SUTRADHAR 265 — matched synthetic teacher→ternary-student distillation pilot. |
| [`external_sources/sutradhar_266_synthetic_cyclic_precision_gpu_v1.py`](../dgx_workspace/external_sources/sutradhar_266_synthetic_cyclic_precision_gpu_v1.py) | SUTRADHAR 266: isolated cyclic weight-precision training feasibility. |
| [`external_sources/sutradhar_267_fullscale_gradient_integration_gpu_v1.py`](../dgx_workspace/external_sources/sutradhar_267_fullscale_gradient_integration_gpu_v1.py) | SUTRADHAR 267 — real 1.104B full-backward/optimizer integration on procedural tokens. |
| [`external_sources/sutradhar_268_newpassage_matched_bpb_gpu_v1.py`](../dgx_workspace/external_sources/sutradhar_268_newpassage_matched_bpb_gpu_v1.py) | SUTRADHAR 268 — fresh, manually composed multilingual passage BPB evaluation. |
| [`external_sources/sutradhar_269_blind_multilingual_quality_pack_gpu_v1.py`](../dgx_workspace/external_sources/sutradhar_269_blind_multilingual_quality_pack_gpu_v1.py) | SUTRADHAR 269: blind human-quality evaluation generation pack (GPU). |
| [`external_sources/sutradhar_270_fullscale_multistep_synthetic_ablation_gpu_v1.py`](../dgx_workspace/external_sources/sutradhar_270_fullscale_multistep_synthetic_ablation_gpu_v1.py) | SUTRADHAR 270: multi-step real 1.104B LABS/PQH training-path diagnostic. |
| [`external_sources/sutradhar_271_v3_v4_v6_checkpoint_selection_gpu_v1.py`](../dgx_workspace/external_sources/sutradhar_271_v3_v4_v6_checkpoint_selection_gpu_v1.py) | SUTRADHAR 271 — score only missing V3 on exact Experiment 268 passages. |
| [`external_sources/sutradhar_272_packed_ternary_exception_impact_gpu_v1.py`](../dgx_workspace/external_sources/sutradhar_272_packed_ternary_exception_impact_gpu_v1.py) | SUTRADHAR 272: quantify packed STE exception necessity on real 1.104B V6. |

## Provenance, rights, privacy and train/eval contamination

Diagnostic screening and decontamination methodologies; source files alone are not rights clearance

| Original relative file | Declared description or purpose |
|---|---|
| [`external_sources/164_sutradhar_phase2_readonly_privacy_exact_overlap_v1.py`](../dgx_workspace/external_sources/164_sutradhar_phase2_readonly_privacy_exact_overlap_v1.py) | SUTRADHAR 164: streamed read-only candidate privacy/exact-overlap/rights audit. |
| [`external_sources/165_sutradhar_train_eval_decontamination_triage_v1.py`](../dgx_workspace/external_sources/165_sutradhar_train_eval_decontamination_triage_v1.py) | SUTRADHAR 165: original-train/eval exact-contamination audit and Phase-2 review triage. |
| [`external_sources/168_sutradhar_train_eval_token_passage_audit_v1.py`](../dgx_workspace/external_sources/168_sutradhar_train_eval_token_passage_audit_v1.py) | SUTRADHAR 168: read-only token passage overlap audit between train and Script167 eval. |
| [`external_sources/171_sutradhar_strict_evidence_snapshot_v1.py`](../dgx_workspace/external_sources/171_sutradhar_strict_evidence_snapshot_v1.py) | SUTRADHAR 171: freeze strict evidence + integrity inventory (read-only inputs). |
| [`external_sources/204_sutradhar_provenance_preflight_v1.py`](../dgx_workspace/external_sources/204_sutradhar_provenance_preflight_v1.py) | SUTRADHAR Script 204: GPU-free, non-destructive provenance preflight. |
| [`external_sources/208_sutradhar_selected_source_overlap_v1.py`](../dgx_workspace/external_sources/208_sutradhar_selected_source_overlap_v1.py) | SUTRADHAR 208 — read-only selected-document vs identified raw-source screen. |
| [`external_sources/212_sutradhar_ancestral_cache_token_screen_v2.py`](../dgx_workspace/external_sources/212_sutradhar_ancestral_cache_token_screen_v2.py) | SUTRADHAR 212 v2 — read-only packed-cache exact token window screen. |
| [`external_sources/218_sutradhar_original_1b_cache_token_screen_v1.py`](../dgx_workspace/external_sources/218_sutradhar_original_1b_cache_token_screen_v1.py) | SUTRADHAR 218 — read-only original 1B packed-cache contamination audit. |
| [`external_sources/219_sutradhar_ancestral_overlap_union_sensitivity_v1.py`](../dgx_workspace/external_sources/219_sutradhar_ancestral_overlap_union_sensitivity_v1.py) | SUTRADHAR 219: conservative score-only sensitivity to historical cache overlaps. |
| [`external_sources/220_sutradhar_original_tokenizer_provenance_preflight_v1.py`](../dgx_workspace/external_sources/220_sutradhar_original_tokenizer_provenance_preflight_v1.py) | SUTRADHAR Script 220: read-only original-tokenizer provenance preflight. |
| [`external_sources/221_sutradhar_independent_eval_intake_v1.py`](../dgx_workspace/external_sources/221_sutradhar_independent_eval_intake_v1.py) | SUTRADHAR 221: independent Hindi/Punjabi evaluation intake, without scoring. |

## Important methodological boundaries

- `scripts/04_build_sutradhar_llama.py` and `scripts/27_train_sutradhar_1b.py` include earlier LLaMA-family baseline work. Do **not** call every checkpoint from this chronology a ternary BitLinear checkpoint.
- Script 119 identifies a paired v3-control/v4-experimental 100-step trial from a shared model/optimizer state; source equality does not imply the reported CE difference generalizes.
- Script 125 generates a **candidate** length-matched pack; candidate status and rights gates remain material.
- Some historical script docstrings are stale; for example, the file named `133_continue_sutradhar_v6_provisional_5000step_v1.py` begins with a copied Step 130 pilot description. Preserve the source intact and rely on the actual constants/implementation when analyzing its role.
- GPU Qwen baselines in the imported DGX scripts are distinct evaluations; the supplied Windows conversational report compares SUTRADHAR generation against Qwen2.5. Do not combine these generation scores with GPU BPB or training metrics.
- The script for a blind human-rating packet creates a scoring template; it does **not** mean human scores were collected.
- Paths may refer to private evaluation data, training materials, model licenses, or inaccessible upstream checkpoints. None are included.
