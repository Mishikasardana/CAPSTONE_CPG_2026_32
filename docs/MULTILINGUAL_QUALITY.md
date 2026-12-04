# SUTRADHAR vs Qwen2.5 — Conversational generation quality review

**Evidence:** `raw_results.json` and `blind_rating.csv` supplied 15 November 2026. **Evaluation type:** qualitative model-assisted assessment (NOT human/independent blinded ratings).

## Test configuration

- CPU-only llama.cpp GGUF Q4_K_M; both evaluated on the same 12 multilingual prompts with `temperature=0`, `seed=2052026`, `max_tokens=160`, 8 threads, 2048-token context, and thinking disabled.
- The input blind-rating sheet had **all rating fields empty**. A separately maintained scored CSV exists in the private evaluation bundle and is intentionally excluded from this source-only repository; original input files were not modified. Model identities were recovered by exact matching anonymized A/B answers to the raw results.
- Scores below reflect a single assessor (an AI model). They are not validated human ratings, confidence intervals, or statistically generalizable quality estimates.

## Summary

| Metric | Qwen2.5-1.5B-Instruct Q4_K_M | SUTRADHAR Q4_K_M |
|---|---:|---:|
| Correctness (of 48) | 13 | 33 |
| Language adherence (of 48) | 23 | 46 |
| Helpfulness (of 48) | 11 | 32 |
| Total assisted-rubric score (of 144) | 47 | 111 |
| Average response time (s) | 6.58 | 22.46 |
| Mean reported output throughput (tok/s) | 17.74 | 4.17 |
| Responses hitting 160-token limit | 5/12 | 5/12 |

**Assessor preferences across prompts:** SUTRADHAR: **9**; Qwen2.5-1.5B-Instruct: **1**; ties/no clear winner: **2**.

**Finding:** In this 12-prompt model-assisted comparison, SUTRADHAR received the higher aggregate rubric score and was preferred on more prompts, while Qwen2.5 was faster. The small sample and lack of human ratings do not establish general model superiority.

## Rating rubric

Each response rated independently 0–4 per category: **correctness** (factual/task accuracy), **language** (requested language/script and style), **helpfulness** (answers requested task fully and clearly). Zero means absent/incorrect or unusable; 4 means correct, well-matched or complete. Equal weighting, and prompt-specific qualitative preferences break tradeoffs. 160-token truncation was retained as an observed limitation.

## Per-prompt review

| Prompt | Language | Qwen2.5 C/L/H | SUTRADHAR C/L/H | Preference | Key observation |
|---|---|---|---|---|---|
| `en01` | English | 4/4/3 | 2/4/1 | Qwen2.5 | Qwen2.5 correctly computes ₹115; SUTRADHAR answer cuts off at “Rs 11”. |
| `hi01` | Hindi | 3/4/2 | 4/4/4 | SUTRADHAR | SUTRADHAR gives concise 5-mango answer; Qwen2.5 is grammatically muddled. |
| `pa01` | Punjabi_Gurmukhi | 0/3/0 | 4/4/4 | SUTRADHAR | SUTRADHAR answers 7 books in Punjabi; Qwen2.5 produces an incomplete list. |
| `mix01` | Hinglish | 2/0/1 | 3/4/3 | SUTRADHAR | SUTRADHAR uses Hinglish and time segments; both are truncated. |
| `rhi01` | Romanized_Hindi | 0/2/0 | 4/4/4 | SUTRADHAR | SUTRADHAR calculates ₹150; Qwen2.5 answers ₹90 and uses Chinese symbols. |
| `rpa01` | Romanized_Punjabi | 0/0/0 | 0/4/0 | Tie | SUTRADHAR echoes the question; Qwen2.5 produces unrelated Hindi. Neither answers 5. |
| `en02` | English | 1/4/2 | 4/4/4 | SUTRADHAR | SUTRADHAR explains RAM/SSD well; Qwen2.5 incorrectly claims SSD faster than RAM. |
| `hi02` | Hindi | 0/4/0 | 4/4/4 | SUTRADHAR | SUTRADHAR correctly explains UPS in Hindi; Qwen2.5 is repetitive and vague. |
| `pa02` | Punjabi_Gurmukhi | 0/0/0 | 2/3/2 | SUTRADHAR | SUTRADHAR attempts Punjabi rain explanation but is truncated and partly confused; Qwen2.5 refuses. |
| `mix02` | Hinglish | 3/1/3 | 2/4/2 | Tie | Qwen2.5 offers three useful settings but in English; SUTRADHAR uses Hinglish but is truncated after one. |
| `rhi02` | Romanized_Hindi | 0/0/0 | 3/4/3 | SUTRADHAR | SUTRADHAR begins a relevant three-day plan; Qwen2.5 supplies an unrelated English daily routine. |
| `rpa02` | Romanized_Punjabi | 0/1/0 | 1/3/1 | SUTRADHAR | Both weak; SUTRADHAR at least refers to RAM but gives an unclear and partly contradictory explanation. |

## Limitations

1. **Small sample:** 12 prompts (two each in English, Hindi, Punjabi Gurmukhi, Hinglish, Romanized Hindi, Romanized Punjabi); no repeated runs or human adjudication.
2. **Output truncation:** Several answers hit the 160-token cap, so poor completion sometimes reflects inference configuration as well as model ability. This is particularly relevant to SUTRADHAR’s longer answers.
3. **Roman Punjabi unresolved:** Neither model properly answered the 9-minus-4 pencil prompt; the other Roman-Punjabi result was also flawed. Do not advertise robust Roman-Punjabi performance.
4. **Speed:** On this Windows laptop, SUTRADHAR had mean throughput 4.17 tok/s versus 17.74 tok/s for Qwen2.5, and mean response latency 22.46s versus 6.58s.
5. **Model attribution:** This report compares SUTRADHAR generations with Qwen2.5-1.5B-Instruct generations. The original evaluation used anonymized A/B labels; the selected/reference mapping follows the supplied project clarification.
6. **Model-assisted nature:** This is not independent human blind scoring. The original blind rating sheet was blank when received. If human blind assessment is mandatory, recruit raters and have them fill the original CSV without seeing model identities.

## Capstone release status (reported test evidence)

- SUTRADHAR original packed checkpoint SHA-256 matched DGX and Windows; ~77.19% smaller than FP32 checkpoint.
- Windows CPU compressed-storage inference passed (Step 203). The Windows full-row compiled-MKL backend matched a **Windows-local** dense reference on 8/8 cases (Step 211), while cross-platform DGX/Windows strict parity failed.
- Original tokenizer ID mappings verified: BOS 0, EOS 1, PAD 2 (behavioral round-trip remains untested).
- The former browser-demo smoke test is separate from this generation comparison. Its 3/3 English/Hindi/Punjabi requests and 3.01 GiB summed working set do not isolate model memory or add comparative generation evidence.
- Ternary lookup-table isolated arithmetic passed 3/3; autonomous full-model LUT equivalence failed 0/2. Do not claim production T-MAC or complete full-model LUT optimization.
- GitHub repository and final release **not verified as published**. Audit private source files and license restrictions before first commit.

## Suggested private-repo wording

> SUTRADHAR is a separately trained ternary-weight multilingual research model with a packed-weight CPU runtime. In a 12-prompt CPU-only, model-assisted generation comparison, SUTRADHAR scored 111/144 and Qwen2.5-1.5B-Instruct scored 47/144; SUTRADHAR was preferred on 9 prompts, Qwen2.5 on 1, and 2 were ties. Mean throughput was 4.17 tokens/s for SUTRADHAR and 17.74 tokens/s for Qwen2.5. These results have no independent human ratings and should not be generalized beyond the tested prompts and configuration. Full-model LUT/T-MAC optimization remains experimental and is not presented as validated.
