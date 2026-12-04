# Verified evidence and limitations — 15 November 2026

**Evidence:** user-provided Windows/DGX terminal summaries; no independent end-to-end rerun during repo staging. Some tests are diagnostics and do not establish deployment parity.

| Component | Evidence | Qualification |
|---|---|---|
| Original packed checkpoint | SHA-256 `8cedeff3e84d52c0c6528740c69a621f352001aefc7e9df461490a002cd59b8a` matches DGX/Windows | Checkpoint excluded from Git |
| Packed storage | 947,830,441 vs 4,155,433,884 bytes, 77.19% smaller | Storage reduction, not measured runtime acceleration |
| Direct-packed C++ arithmetic | 64/64 full-matrix tests pass | 0/8 strict autonomous model parity; 7/8 greedy agreement on DGX |
| Compiled tiled-MKL DGX | 8/8 exact reported final logits with transient dense row decoding | Not direct-packed or T-MAC |
| Windows CPU packed-storage smoke | 64 layers, two predicted tokens, 915,582,976-byte peak process working set | No proof of sustained multilingual quality |
| Windows full-row MKL vs Windows dense | 8/8 passes, max reported last-token logit error 0 | Temporary **full-row** decoding; diagnostic implementation |
| Windows dense vs DGX dense | 0/8 strict passes; two greedy mismatches | Cross-platform FP32 numerical reproducibility not achieved |
| Tokenizer ID map | 32,000; BOS 0, EOS 1, PAD 2 on Windows | Behavioral round-trip remains untested |
| Experimental group-4 LUT arithmetic | 3/3 synthetic tests pass | 0/2 full-model strict equivalence; **not validated T-MAC** |
| Live UI health | English/Hindi/Punjabi 3/3 HTTP 200, 94 RAM samples | SUTRADHAR + UI process group; not isolated model memory or a concurrent research-inference measurement |
| Live UI RAM | Peak summed working sets 3,232,878,592 bytes (3.01 GiB) | Summed working sets can double-count shared pages |
| Conversation quality | 12-prompt, 24-output **model-assisted** review prefers SUTRADHAR in 9, Qwen2.5 in 1, 2 ties | No human-blind ratings; truncation at 160 tokens; Roman Punjabi remains weak |

### Unfinished work

- Full-model LUT/T-MAC numerical correctness and performance comparison.
- Cross-platform FP32 parity and broad, multiple-seed validation.
- Original tokenizer encode/decode behavioral round-trip.
- Human-blinded multilingual evaluation if required by capstone assessment.
- Final licenses, patent-disclosure review, source-secret audit, private GitHub repository creation and push.

**Disclosure:** The supplied generation report identifies SUTRADHAR as the conversational backend and Qwen2.5-1.5B-Instruct as the comparator. The model-assisted result applies only to this 12-prompt configuration and is not human-blind evidence.
