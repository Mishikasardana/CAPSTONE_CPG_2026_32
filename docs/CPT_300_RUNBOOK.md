# SUTRADHAR 300: continued pretraining runbook

Status: finished. The run ended on 2 Dec 2026 at 10:57 UTC at absolute step 101,420 (CPT step 24,000, 6,291,456,000 tokens). Held-out mean cross-entropy went from 3.5284 to 2.2635 with no loss spikes. The text below is the operating guide written for the run.

Run folder: `/workspace/SUTRADHAR_1B_A100_PHASE1/runs/sutradhar_300_cpt_v1`
Trainer: `/workspace/SUTRADHAR_1B_A100_PHASE1/scripts/300_sutradhar_cpt.py`
Started: 29 Nov 2026, 13:53 UTC, from V6 `checkpoint_step_77420.pt` (absolute steps continue from 77,420).

Every command below uses the team venv and must be run from the `scripts` folder:

```bash
cd /workspace/SUTRADHAR_1B_A100_PHASE1/scripts
PY=../.venv_sutradhar/bin/python
```

## What the run does

| Setting | Value | Why |
|---|---|---|
| Tokens per step | 262,144 (16 x 1024 x 16 accumulation) | V3 to V6 used 1,024, which is why they barely moved |
| Learning rate | warmup to 3e-4 over 1,000 steps, flat, then linear decay to 3e-5 over the last 20% | warmup-stable-decay, so the run can be extended before decay starts |
| Planned steps | 24,000 (about 6.3B tokens, about 67 hours at 26-27k tokens/s) | what a 40 GB MIG slice can do in 3 days |
| Data | `packed/sutradhar_all_tokenized_v2`, 13.53B tokens; mix hi 42%, pa 22%, en 18%, hinglish 17%, code-mixed 1% | already tokenized with the original 32k tokenizer |
| Held out | last 2M tokens of each source's last shard + all of `raw_hingcorpus_validation` | never sampled for training |
| Kept identical to V6 | model code, LABS settings (1.0 / 0.10 / 0.0 / 0.05), tokenizer, bf16, recompute, AdamW single group, clip 1.0, checkpoint format | so old tools (148 export, 155b packer, 163 CPU CLI) still read the checkpoints |

`torch.compile` is used for the training forward only (3x faster). Evaluation always runs the plain model.

## Safety built in

- **Compatibility gate** on every start and resume: recomputes the old 24-window validation and must match the number stored at save time to 1e-3. On the first start it matched V6's recorded scores with a difference of exactly 0. If torch, numpy, tokenizers or the model code ever change, training refuses to start.
- **Frozen code**: the model and LABS files are copied into `code/` with SHA-256, and resumes import from there, so later edits in `scripts/` cannot change a resumed run.
- **Environment lock**: refuses to run unless torch 2.6.0+cu124, numpy 1.26.4 and tokenizers 0.23.2 are present.
- **Note**: `transformers` in this venv is currently broken (missing `safetensors`). This trainer does not use it. Do not "fix" the venv while a run is going.
- Non-finite loss or gradient: stops immediately, nothing saved (exit 3). Resume from `latest.pt`.
- Held-out mean CE worse than the best by 0.25 nats for 2 evaluations in a row: saves and halts (exit 4). Roll back to a milestone.
- Loss spikes above 1.5x the running average are logged as `ALERT_LOSS_SPIKE` but do not stop training.
- Stops if free disk falls below 120 GB.
- One trainer at a time (`RUNNING.lock` with the PID).

## Files in the run folder

| File | Contents |
|---|---|
| `status.json` | heartbeat, rewritten every step: state, step, tokens, LR, loss, speed, ETA, last eval |
| `train.log` | human-readable log of everything |
| `metrics.jsonl` | one line per step: loss, loss per language, LR, grad norm, tokens/s, GPU memory |
| `eval.jsonl` | every 250 steps: held-out CE and bits-per-byte per language, legacy CE, ternary zero fraction, ternary flip rate |
| `generations.jsonl` | every 250 steps: greedy continuations of 10 fixed prompts |
| `weight_stats.jsonl` | every 250 steps: per-layer ternary statistics |
| `events.jsonl` | checkpoints, milestones, alerts, resumes, rollbacks, config changes |
| `gate.jsonl` | every compatibility-gate result |
| `config.json` | current settings plus a `history` of every change |
| `data_spec.json` | every training shard and held-out range, with its SHA-256 |
| `latest.pt`, `latest_prev.pt` | rolling full checkpoints (every 500 steps) |
| `checkpoint_step_<abs>.pt` | permanent milestones at CPT steps 100, 1000, 2500, 5000, 7500, 10000, 15000, 20000, the decay start (19,200) and the final step |
| `best_heldout_weights.pt` | weights only, best held-out mean CE so far |

Absolute step = 77,420 + CPT step. For example, CPT step 10,000 is `checkpoint_step_87420.pt`.

## Everyday commands

```bash
$PY 300_sutradhar_cpt.py status            # one-screen summary
tail -f ../runs/sutradhar_300_cpt_v1/train.log
touch ../runs/sutradhar_300_cpt_v1/STOP     # clean stop: saves latest.pt, then exits
```

Resume after any stop, crash or container restart (picks up `latest.pt` automatically):

```bash
setsid nohup $PY -W ignore 300_sutradhar_cpt.py train >> ../runs/sutradhar_300_cpt_v1/train_stdout.log 2>&1 < /dev/null &
```

Roll back to a good milestone (the current `latest.pt` is moved to `abandoned/`, never deleted):

```bash
setsid nohup $PY -W ignore 300_sutradhar_cpt.py train --rollback ../runs/sutradhar_300_cpt_v1/checkpoint_step_87420.pt --set data_seed_offset=1 >> ../runs/sutradhar_300_cpt_v1/train_stdout.log 2>&1 < /dev/null &
```

`data_seed_offset=1` makes the run see different batches after the rollback. Without it, the same data is replayed exactly. Add `--set peak_lr=2e-4` to lower the learning rate as well.

Extend the run (only before CPT step 19,200, when decay begins):

```bash
touch ../runs/sutradhar_300_cpt_v1/STOP     # wait for "STOPPED_BY_STOP_FILE" in train.log
setsid nohup $PY -W ignore 300_sutradhar_cpt.py train --set planned_steps=36000 >> ../runs/sutradhar_300_cpt_v1/train_stdout.log 2>&1 < /dev/null &
```

Settings that can be changed with `--set`: `peak_lr`, `min_lr`, `warmup_steps`, `planned_steps`, `decay_fraction`, `data_seed_offset`, `eval_every`, `save_every`, `spike_factor`, `regression_nats`, `micro_batch`, `grad_accum`, `compile`, `grad_checkpointing`. Never turn `grad_checkpointing` off on this MIG slice, because it crashes the allocator.

## Reading the numbers

- **Held-out CE** (lower is better) is the main health signal. Starting values at CPT step 0: mean 3.528; hi 4.022, pa 4.275, en 2.952, hinglish 2.865.
- **Legacy CE** is the old 24-window set, kept for continuity. Its texts may overlap the new training data, so treat it as a compatibility check, not a quality score.
- **Ternary flip fraction** is the share of {-1, 0, +1} weights that changed since the last eval. Near 0 means the learning rate is too small to move a ternary model (what happened in V3 to V6). Sudden large jumps together with rising CE mean instability.
- **Generations** are greedy and will stay repetitive for a while. Watch for them becoming on-topic and in the right script.
