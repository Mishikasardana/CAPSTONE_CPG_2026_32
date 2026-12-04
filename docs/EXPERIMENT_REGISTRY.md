# Experiment registry — source-of-truth labels

All measurements below are **reported from the user's DGX/Windows terminal outputs** unless explicitly labeled diagnostic. PASS means the stated acceptance check only, not universal model equivalence. The Step 218 DGX import now supplies **85 selected original training, multilingual, benchmark and governance scripts** in addition to the Step 217 diagnostic import. Raw result records remain absent for many historical training/GPU phases; script inclusion is not evidence of execution or success.

| Step(s) | Track | Outcome | Notes |
|---|---|---|---|
| 117–125 | A100 multilingual pilots and sampling | Reported runs completed; QA gate for experimental datasets unresolved | Historical records; import scripts/manifests selectively |
| 148, 155b | Trained model/checkpoint and lossless ternary packing | Packed artifact 947,830,441 bytes, hash recorded | Weight files excluded |
| 150–163 | CPU thread sweep, cached PQH, quality and packed probes | Experimental scripts referenced in project context | Source files to inventory from DGX |
| 180–183 | Tile/precision numerical diagnostics | TF32-disabled comparisons converged to 64/64 | See original scripts before claiming replication |
| 184b | Compiled C++ full matrix (one selected projection) | PASS, max abs error 2.38e-7 | With correction handling |
| 185 | Compiled 64 complete weight matrices | 64/64 PASS | Verified test size and CPU environment in logs |
| 186b | Full direct-packed CPU execution | PASS, 64 layers, ~1.04 GiB working-set estimate | Numerics not yet equivalent |
| 187–188 | Direct-packed autonomous logits and layer tracing | FAIL strict parity; identical greedy on 2/2 | First divergence within transformer |
| 189 | Quantization-code tracing | First one-code difference per observed case | Nonlinear amplification |
| 190 | Forced-reference quantization test | 2/2 PASS | Imported DGX diagnostic source; forced inputs, not deployable |
| 191 | Direct-packed 8-case autonomous test | 0/8 strict, 7/8 greedy | Preserve negative result |
| 192 | Multi-token direct-packed smoke | 8 forwards PASS | First predicted ID=1 EOS; without stopping initially |
| 193 | EOS-aware generation | PASS, stops after EOS=1 | Tokenizer mapping later confirmed |
| 194 | FP32 accumulation variant | 0/8 strict; 7/8 greedy, larger worst error | Imported DGX source; rejected variant |
| 195 | Single-thread MKL sensitivity | Same 8-case outputs as Step 191 | No benefit |
| 196 | First quantization boundary | Case0 blocks.2.down; Case1 blocks.6.qkv | Concrete half-step crossings |
| 197–198 | Python tiled MKL oracle | 2/2 then 8/8, zero reported logit diff | Temporary row decode, not native packed |
| 199–200 | Compiled C++ MKL tiled | 2/2 then 8/8, zero reported logit diff | Separate shared library, transient dense tiles |
| 201 | Compiled MKL EOS + RAM | PASS, load 0.95s, forward 11.69s, ~1.05 GiB peak on DGX | Short test only |
| 202–203 | Windows setup + smoke | PASS, 2 generated IDs; peak working set 915,582,976 bytes | Laptop i5-12450H, 7.67 GiB RAM |
| 205 | SUTRADHAR/Qwen2.5 generation comparison | 12/12 responses each; 0 execution errors | SUTRADHAR backend; Qwen2.5 comparator; model-assisted scores and slower SUTRADHAR throughput |
| 206–207 | SUTRADHAR conversation demo | Built and run; UI edits | Supplied generation report identifies SUTRADHAR as backend; UI source and launchers were later removed |
| 208c | Original tokenizer serialization | 32k IDs, BOS=0 EOS=1 PAD=2 PASS | Behavioral round-trip not verified |
| 208 | Windows 64-row MKL vs DGX dense | 0/8 strict | Cross-platform numerical issue |
| 209 | Windows local 64-row vs Windows dense | 0/1 strict | Tile-shape difference |
| 210–211 | Windows full-row MKL vs Windows dense | 1/1 then 8/8 PASS, zero reported logit diff | Full-row temporary reconstruction diagnostic |
| 212 | Windows group-4 LUT isolated | 3/3 arithmetic PASS | Compiled DLL |
| 213 | Windows group-4 LUT full model | 0/2 strict | Not validated T-MAC; retain failure |
| 214b | Live demo stability | 3/3 EN/HI/PA PASS, 94 memory samples | 3.01 GiB summed working sets for the SUTRADHAR + UI process group; not model-only memory |
| 215 | Model-assisted multilingual review | SUTRADHAR preferred 9/12, Qwen2.5 1/12, 2 ties | SUTRADHAR is the reported backend; no human-blind scoring |

## Post-import coverage note

The Step 217 ZIP imported numerical/CPU diagnostics; the Step 218 ZIP imported **85/85 selected source scripts** (18 original model/tokenizer, 30 multilingual, 26 GPU evaluation and 11 provenance). See [`DGX_SCRIPT_CATALOG.md`](DGX_SCRIPT_CATALOG.md), [`DGX_INVENTORY_AND_GAPS.md`](DGX_INVENTORY_AND_GAPS.md) and [`RESULT_REPORTS_PENDING.md`](RESULT_REPORTS_PENDING.md). Listed outcomes remain reported history unless actual saved numerical artifacts are linked; importing code does not rerun an experiment.
