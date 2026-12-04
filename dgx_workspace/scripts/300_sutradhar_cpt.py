#!/usr/bin/env python3
"""SUTRADHAR 300: continued pretraining (CPT) from the V6 step 77,420 checkpoint.

Kept identical to scripts 119-133:
  model code (sutradhar_bitnet_model_v2), LABS quantization settings
  (threshold_mix 1.0, scale_strength 0.10, soft_fraction 0.0, temperature 0.05),
  tokenizer, bf16 autocast, gradient checkpointing, AdamW (single param group),
  grad clip 1.0, and the checkpoint dictionary format.

Changed on purpose (the reasons V3-V6 barely moved):
  ~262k tokens per optimizer step instead of 1,024, 1024-token windows,
  a warmup-stable-decay learning rate instead of a flat 1e-6, and the
  13.6B-token tokenized corpus in packed/sutradhar_all_tokenized_v2.

Always run with the team venv:
  PY=/workspace/SUTRADHAR_1B_A100_PHASE1/.venv_sutradhar/bin/python
  $PY 300_sutradhar_cpt.py preflight    environment + compatibility gate, saves nothing
  $PY 300_sutradhar_cpt.py benchmark    throughput per micro-batch, saves nothing
  $PY 300_sutradhar_cpt.py train        start, or auto-resume from latest.pt
  $PY 300_sutradhar_cpt.py train --rollback runs/sutradhar_300_cpt_v1/checkpoint_step_NNNNN.pt
  $PY 300_sutradhar_cpt.py train --set peak_lr=2e-4 --set data_seed_offset=1
  $PY 300_sutradhar_cpt.py status       one-screen summary for monitoring

Stop cleanly (saves latest.pt first):  touch runs/sutradhar_300_cpt_v1/STOP
"""
import argparse
import datetime as dt
import hashlib
import json
import math
import os
import platform
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

ROOT = Path('/workspace/SUTRADHAR_1B_A100_PHASE1')
RUN = ROOT / 'runs/sutradhar_300_cpt_v1'
CODE = RUN / 'code'
SOURCE = ROOT / 'runs/sutradhar_133_v6_provisional_5000step_v1/checkpoint_step_77420.pt'
SOURCE_PROGRESS = ROOT / 'runs/sutradhar_133_v6_provisional_5000step_v1/progress.json'
SOURCE_STEP = 77420
TOKENIZER = ROOT / 'tokenizer/sutradhar_hf/tokenizer.json'
DATA = ROOT / 'packed/sutradhar_all_tokenized_v2'
LABS = dict(threshold_mix=1.0, scale_strength=0.10, soft_fraction=0.0, temperature=0.05)
EXPECTED_ENV = {'torch': '2.6.0+cu124', 'numpy': '1.26.4', 'tokenizers': '0.23.2'}
GATE_TOLERANCE = 1e-3

DEFAULTS = {
    'seq_len': 1024,
    'micro_batch': 8,
    'grad_accum': 32,
    'grad_checkpointing': True,
    'compile': False,
    'peak_lr': 3e-4,
    'min_lr': 3e-5,
    'warmup_steps': 1000,
    'planned_steps': 18000,
    'decay_fraction': 0.2,
    'weight_decay': 0.1,
    'beta1': 0.9,
    'beta2': 0.95,
    'grad_clip': 1.0,
    'seed': 2026,
    'data_seed_offset': 0,
    'eval_every': 250,
    'save_every': 500,
    'milestones': [100, 1000, 2500, 5000, 7500, 10000, 15000, 20000,
                   25000, 30000, 40000, 50000, 60000],
    'heldout_reserve_tokens': 2_000_000,
    'heldout_windows': 32,
    'mixture': {'hi': 0.42, 'pa': 0.22, 'en': 0.18, 'hinglish': 0.17, 'cmix': 0.01},
    'spike_factor': 1.5,
    'regression_nats': 0.25,
    'min_free_disk_gb': 120,
}
MUTABLE = {'compile', 'grad_checkpointing', 'peak_lr', 'min_lr', 'planned_steps', 'decay_fraction', 'data_seed_offset',
           'eval_every', 'save_every', 'spike_factor', 'regression_nats', 'micro_batch',
           'grad_accum', 'warmup_steps'}

LEGACY_PROMPTS = {
    'hi': 'भारत में शिक्षा का महत्व',
    'hi_narrative': 'कल सुबह मैं घर से निकला और',
    'pa': 'ਪੰਜਾਬ ਦੀ ਸਿੱਖਿਆ ਅਤੇ',
    'en': 'The purpose of this research is',
    'hinglish': 'Aaj university mein',
    'roman_pa': 'Ajj Punjab vich',
}
EXTRA_PROMPTS = {
    'hi_capital': 'भारत की राजधानी',
    'pa_greeting': 'ਸਤ ਸ੍ਰੀ ਅਕਾਲ ਜੀ, ਅੱਜ ਅਸੀਂ',
    'en_fact': 'The capital of India is',
    'hinglish_chat': 'Kal mera exam hai aur main',
}


# ---------------------------------------------------------------- utilities

def now():
    return dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for buf in iter(lambda: f.read(8 << 20), b''):
            digest.update(buf)
    return digest.hexdigest()


def sha256_text(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def atomic_json(path, obj):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')
    os.replace(tmp, path)


class Log:
    """Human log + structured JSONL streams. Every line is flushed immediately."""

    def __init__(self, run_dir):
        self.dir = run_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.human = open(run_dir / 'train.log', 'a', encoding='utf-8', buffering=1)

    def say(self, *parts):
        line = f'[{now()}] ' + ' '.join(str(p) for p in parts)
        print(line, flush=True)
        self.human.write(line + '\n')

    def jsonl(self, stream, record):
        record = {'utc': now(), **record}
        with open(self.dir / f'{stream}.jsonl', 'a', encoding='utf-8') as f:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')

    def event(self, kind, **fields):
        self.say('EVENT', kind, json.dumps(fields, ensure_ascii=False))
        self.jsonl('events', {'event': kind, **fields})


def environment_report():
    import tokenizers
    report = {
        'python': sys.version.split()[0],
        'executable': sys.executable,
        'torch': torch.__version__,
        'torch_cuda': torch.version.cuda,
        'cudnn': torch.backends.cudnn.version(),
        'numpy': np.__version__,
        'tokenizers': tokenizers.__version__,
        'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        'hostname': platform.node(),
    }
    try:
        report['nvidia_smi'] = subprocess.run(
            ['nvidia-smi', '--query-gpu=driver_version,name', '--format=csv,noheader'],
            capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as exc:
        report['nvidia_smi'] = f'unavailable: {exc}'
    return report


def check_environment(log, accept_change):
    env = environment_report()
    problems = [f'{k}: expected {v}, found {env[k]}' for k, v in EXPECTED_ENV.items() if env[k] != v]
    if not torch.cuda.is_available():
        problems.append('CUDA unavailable')
    if problems and not accept_change:
        log.say('ENVIRONMENT_MISMATCH', problems)
        raise SystemExit('Refusing to run: environment differs from the one V6 was trained in. '
                         'Use --accept-env-change only after the compatibility gate passes.')
    if problems:
        log.event('ENVIRONMENT_CHANGE_ACCEPTED', problems=problems)
    return env


# ---------------------------------------------------------------- code snapshot

def snapshot_code(log):
    """Freeze the exact model + LABS sources inside the run so later edits cannot change resumes."""
    CODE.mkdir(parents=True, exist_ok=True)
    sources = {
        'sutradhar_bitnet_model_v2.py': ROOT / 'scripts/sutradhar_bitnet_model_v2.py',
        'sutradhar_labs_pqh_v1.py': ROOT / 'scripts/sutradhar_labs_pqh_v1.py',
        '300_sutradhar_cpt.py': Path(__file__).resolve(),
    }
    manifest_path = CODE / 'CODE_SHA256.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        for name in ('sutradhar_bitnet_model_v2.py', 'sutradhar_labs_pqh_v1.py'):
            if sha256_file(CODE / name) != manifest[name]:
                raise SystemExit(f'Frozen code {name} was modified inside {CODE}; refusing to resume.')
        current = sha256_file(sources['300_sutradhar_cpt.py'])
        if current != manifest['300_sutradhar_cpt.py']:
            log.event('TRAINER_SCRIPT_CHANGED', frozen=manifest['300_sutradhar_cpt.py'], current=current)
            history = CODE / f'300_sutradhar_cpt.{current[:12]}.py'
            if not history.exists():
                shutil.copy2(sources['300_sutradhar_cpt.py'], history)
    else:
        manifest = {}
        for name, src in sources.items():
            shutil.copy2(src, CODE / name)
            manifest[name] = sha256_file(CODE / name)
        atomic_json(manifest_path, manifest)
        log.event('CODE_FROZEN', **manifest)
    sys.path.insert(0, str(CODE))
    from sutradhar_bitnet_model_v2 import Config, SutradharBitNet
    from sutradhar_labs_pqh_v1 import configure_labs_pqh
    return Config, SutradharBitNet, configure_labs_pqh, manifest


# ---------------------------------------------------------------- tokenizer

class Tok:
    """Direct tokenizers-library wrapper. Matches AutoTokenizer(fast) with add_special_tokens=False."""

    def __init__(self):
        from tokenizers import Tokenizer
        self.t = Tokenizer.from_file(str(TOKENIZER))
        # tokenizer.json carries a padding setting; AutoTokenizer disables it unless asked,
        # so do the same here or encode_batch fills windows with <|pad|> (id 2).
        self.t.no_padding()
        self.t.no_truncation()
        assert self.t.get_vocab_size() == 32000, self.t.get_vocab_size()
        assert self.t.token_to_id('<|begin_of_text|>') == 0
        assert self.t.token_to_id('<|end_of_text|>') == 1
        assert self.t.token_to_id('<|pad|>') == 2

    def encode_batch(self, texts):
        return [e.ids for e in self.t.encode_batch(texts, add_special_tokens=False)]

    def encode(self, text):
        return self.t.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        return self.t.decode(ids, skip_special_tokens=True)


# ---------------------------------------------------------------- legacy gate windows (exact Script 95/119/133 recipe)

def _select_texts(path, lang=None, capacity=1200, seed=2026):
    import random
    chosen, seen = [], 0
    sampler = random.Random(seed)
    with open(path, encoding='utf-8') as fh:
        for line in fh:
            obj = json.loads(line)
            if lang is not None and obj.get('lang') != lang:
                continue
            txt = obj.get('text', '')
            if not isinstance(txt, str) or len(txt.strip()) < 20:
                continue
            seen += 1
            if len(chosen) < capacity:
                chosen.append(txt)
            else:
                j = sampler.randrange(seen)
                if j < capacity:
                    chosen[j] = txt
    sampler.shuffle(chosen)
    assert chosen, f'No validation texts in {path}'
    return chosen


def legacy_windows(tok, windows=24, seq=256):
    heldout = ROOT / 'data/balanced_ablation_heldout.jsonl'
    sources = {
        'hi': _select_texts(heldout, 'hi'),
        'pa': _select_texts(heldout, 'pa'),
        'hinglish': _select_texts(ROOT / 'data/hindenglish_pilot_v1/validation.jsonl'),
        'en': _select_texts(ROOT / 'data/english_pilot_v1/validation.jsonl'),
    }
    result = {}
    needed = windows * (seq + 1)
    for lang, texts in sources.items():
        ids = []
        for start in range(0, len(texts), 128):
            for seq_ids in tok.encode_batch(texts[start:start + 128]):
                ids.extend(seq_ids)
                ids.append(1)
                if len(ids) >= needed:
                    break
            if len(ids) >= needed:
                break
        assert len(ids) >= needed, f'Insufficient legacy validation for {lang}'
        arr = np.asarray(ids[:needed], dtype=np.int64)
        result[lang] = torch.from_numpy(arr.reshape(windows, seq + 1).copy())
    return result


# ---------------------------------------------------------------- data

LANG_GROUP = {
    'raw_indiccorp_hi_1': 'hi', 'raw_indiccorp_hi_2': 'hi', 'raw_indiccorp_hi_3': 'hi',
    'raw_indiccorp_pa': 'pa', 'raw_hingcorpus_train': 'hinglish',
}


def group_of(name):
    if name in LANG_GROUP:
        return LANG_GROUP[name]
    if name.startswith('raw_sangraha_pan'):
        return 'pa'
    if name.startswith('raw_wikipedia_en'):
        return 'en'
    if name.startswith('raw_indiccmix'):
        return 'cmix'
    return None


def build_data_spec(cfg, log):
    """Every training shard with its usable range; the tail of each dataset's last shard is held out."""
    spec_path = RUN / 'data_spec.json'
    if spec_path.exists():
        spec = json.loads(spec_path.read_text())
        log.say('DATA_SPEC_LOADED', spec['sha256'], 'train_tokens', spec['train_tokens'])
        sample = spec['shards'][:: max(1, len(spec['shards']) // 50)]
        for shard in sample:
            assert os.path.getsize(DATA / shard['file']) == 2 * shard['length'], shard['file']
        return spec
    t0 = time.time()
    shards, heldout = [], []
    for ds in sorted(p.name for p in DATA.iterdir() if p.is_dir()):
        group = group_of(ds)
        if ds == 'raw_hingcorpus_validation':
            for meta in sorted((DATA / ds).glob('shard_*.json')):
                m = json.loads(meta.read_text())
                heldout.append({'file': f'{ds}/{m["ids_file"]}', 'group': 'hinglish',
                                'start': 0, 'end': m['token_positions']})
            continue
        if group is None:
            continue
        metas = sorted((DATA / ds).glob('shard_*.json'))
        for i, meta in enumerate(metas):
            m = json.loads(meta.read_text())
            rel = f'{ds}/{m["ids_file"]}'
            length = m['token_positions']
            assert os.path.getsize(DATA / rel) == 2 * length, f'size mismatch {rel}'
            train_end = length
            if i == len(metas) - 1 and group != 'hinglish':
                reserve = min(cfg['heldout_reserve_tokens'], length // 2)
                train_end = length - reserve
                heldout.append({'file': rel, 'group': group, 'start': train_end, 'end': length})
            if train_end > cfg['seq_len'] + 1:
                shards.append({'file': rel, 'group': group, 'length': length, 'train_end': train_end})
    groups = {}
    for s in shards:
        groups[s['group']] = groups.get(s['group'], 0) + s['train_end']
    spec = {'shards': shards, 'heldout': heldout, 'group_train_tokens': groups,
            'train_tokens': sum(groups.values())}
    spec['sha256'] = sha256_text(json.dumps({'shards': shards, 'heldout': heldout}, sort_keys=True))
    atomic_json(spec_path, spec)
    log.event('DATA_SPEC_BUILT', sha256=spec['sha256'], shards=len(shards), heldout_ranges=len(heldout),
              group_train_tokens=groups, seconds=round(time.time() - t0, 1))
    return spec


class Sampler:
    """Deterministic: the rows of (step, micro) depend only on seed, offset and those two numbers.
    A resume or rollback therefore replays exactly the same data unless data_seed_offset changes."""

    def __init__(self, spec, cfg):
        self.seq = cfg['seq_len']
        self.mixture = cfg['mixture']
        self.groups = [g for g in self.mixture if self.mixture[g] > 0]
        weights = np.array([self.mixture[g] for g in self.groups], dtype=np.float64)
        self.weights = weights / weights.sum()
        self.by_group = {}
        for g in self.groups:
            rows = [s for s in spec['shards'] if s['group'] == g]
            assert rows, f'no shards for {g}'
            usable = np.array([s['train_end'] - self.seq - 1 for s in rows], dtype=np.float64)
            self.by_group[g] = (rows, np.cumsum(usable) / usable.sum())

    def rows(self, seed, step, micro, count):
        rng = np.random.default_rng([seed, step, micro])
        out = []
        for _ in range(count):
            g = self.groups[int(rng.choice(len(self.groups), p=self.weights))]
            rows, cdf = self.by_group[g]
            shard = rows[min(int(np.searchsorted(cdf, rng.random(), side='right')), len(rows) - 1)]
            offset = int(rng.integers(0, shard['train_end'] - self.seq - 1))
            out.append((g, shard['file'], offset))
        return out

    def read(self, rows):
        arr = np.empty((len(rows), self.seq + 1), dtype=np.int64)
        for i, (_, rel, offset) in enumerate(rows):
            chunk = np.fromfile(DATA / rel, dtype='<u2', count=self.seq + 1, offset=2 * offset)
            assert chunk.size == self.seq + 1, (rel, offset)
            arr[i] = chunk
        return arr


class Prefetcher:
    def __init__(self, sampler, cfg, start_step, accum, micro_batch):
        self.q = queue.Queue(maxsize=max(8, 2 * accum))
        self.stop = False
        seed = cfg['seed'] + 1000003 * cfg['data_seed_offset']

        def work():
            step = start_step
            try:
                while not self.stop:
                    for m in range(accum):
                        rows = sampler.rows(seed, step, m, micro_batch)
                        data = sampler.read(rows)
                        self._put((step, m, [r[0] for r in rows], data))
                    step += 1
            except Exception as exc:  # surfaced to the training loop instead of a silent hang
                self._put(('error', repr(exc), None, None))

        self.thread = threading.Thread(target=work, daemon=True)
        self.thread.start()

    def _put(self, item):
        while not self.stop:
            try:
                self.q.put(item, timeout=1)
                return
            except queue.Full:
                continue

    def get(self, step, micro):
        got_step, got_micro, groups, data = self.q.get(timeout=600)
        if got_step == 'error':
            raise RuntimeError(f'data loader failed: {got_micro}')
        assert (got_step, got_micro) == (step, micro), ((got_step, got_micro), (step, micro))
        return groups, data

    def close(self):
        self.stop = True


def heldout_windows(spec, cfg, tok, per_group):
    seq = cfg['seq_len']
    rng = np.random.default_rng(20261129)
    result = {}
    for g in ('hi', 'pa', 'en', 'hinglish'):
        ranges = [h for h in spec['heldout'] if h['group'] == g and h['end'] - h['start'] > seq + 1]
        sizes = np.array([h['end'] - h['start'] - seq - 1 for h in ranges], dtype=np.float64)
        cdf = np.cumsum(sizes) / sizes.sum()
        rows, nbytes = [], []
        for _ in range(per_group):
            h = ranges[min(int(np.searchsorted(cdf, rng.random(), side='right')), len(ranges) - 1)]
            off = int(rng.integers(h['start'], h['end'] - seq - 1))
            chunk = np.fromfile(DATA / h['file'], dtype='<u2', count=seq + 1, offset=2 * off).astype(np.int64)
            rows.append(chunk)
            nbytes.append(len(tok.decode(chunk[1:].tolist()).encode('utf-8')))
        result[g] = (torch.from_numpy(np.stack(rows)), int(sum(nbytes)))
    return result


# ---------------------------------------------------------------- model helpers

def build_model(Config, SutradharBitNet, configure_labs_pqh, state):
    cfg = Config(**state['config'])
    assert cfg.vocab_size == 32000 and cfg.num_layers == 16 and cfg.hidden_size == 2048
    model = SutradharBitNet(cfg)
    model.load_state_dict(state['model'], strict=True)
    params = sum(p.numel() for p in model.parameters())
    assert params == 1_038_845_952, params
    model = model.cuda()
    modules = configure_labs_pqh(model, **LABS)
    assert modules == 64, modules
    return model, cfg


def train_blocks(model, use_compile):
    """Blocks used for the training forward. torch.compile only fuses the element-wise
    quantization ops; parameters are shared, and evaluation always runs the eager model."""
    if not use_compile:
        return list(model.blocks)
    return [torch.compile(block) for block in model.blocks]


def forward_train(model, ids, use_gc, blocks=None):
    hidden = model.embed(ids)
    for block in (blocks or model.blocks):
        hidden = checkpoint(block, hidden, use_reentrant=False) if use_gc else block(hidden)
    return model.lm_head(model.final_norm(hidden))


@torch.no_grad()
def eval_legacy(model, windows):
    """Byte-for-byte the Script 133 evaluation (batch 1, 256 tokens, bf16 autocast)."""
    model.eval()
    scores = {}
    for lang, rows in windows.items():
        values = []
        for window in rows:
            x = window[:-1].unsqueeze(0).cuda()
            y = window[1:].unsqueeze(0).cuda()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(x)
            ce = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1))
            values.append(float(ce))
        scores[lang] = sum(values) / len(values)
    return scores


@torch.no_grad()
def eval_heldout(model, held):
    model.eval()
    out = {}
    for g, (rows, nbytes) in held.items():
        total, count = 0.0, 0
        for i in range(0, rows.shape[0], 4):
            batch = rows[i:i + 4].cuda()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(batch[:, :-1])
            ce = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                                 batch[:, 1:].reshape(-1), reduction='sum')
            total += float(ce)
            count += batch[:, 1:].numel()
        out[g] = {'ce': total / count, 'bpb': total / math.log(2) / nbytes}
    return out


@torch.inference_mode()
def generation_probe(model, tok, max_new=48):
    model.eval()
    result = {}
    for name, prompt in {**LEGACY_PROMPTS, **EXTRA_PROMPTS}.items():
        ids = torch.tensor([tok.encode(prompt)], device='cuda', dtype=torch.long)
        cont, eos = [], False
        for _ in range(max_new):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                nxt = int(model(ids)[:, -1, :].float().argmax(-1))
            if nxt == 1:
                eos = True
                break
            cont.append(nxt)
            ids = torch.cat([ids, ids.new_tensor([[nxt]])], dim=1)
        grams = [tuple(cont[i:i + 3]) for i in range(max(0, len(cont) - 2))]
        result[name] = {'prompt': prompt, 'continuation': tok.decode(cont), 'tokens': len(cont),
                        'eos': eos, 'distinct_3gram': round(len(set(grams)) / len(grams), 3) if grams else None}
    return result


@torch.no_grad()
def ternary_codes(model):
    """Effective LABS ternary code of every BitLinear weight, as int8 on CPU."""
    from sutradhar_bitnet_model_v2 import BitLinear
    codes = {}
    for name, layer in model.named_modules():
        if not isinstance(layer, BitLinear):
            continue
        w = layer.weight.detach()
        scale0 = w.abs().mean().clamp_min(1e-5)
        q0 = (w / scale0).round().clamp(-1, 1)
        gp = w.clamp_min(0).sum(1, keepdim=True) / (w > 0).sum(1, keepdim=True).clamp_min(1)
        gn = (-w).clamp_min(0).sum(1, keepdim=True) / (w < 0).sum(1, keepdim=True).clamp_min(1)
        q_labs = torch.where(w >= 0.5 * gp, 1.0, torch.where(w <= -0.5 * gn, -1.0, 0.0))
        q = torch.lerp(q0, q_labs, LABS['threshold_mix'])
        codes[name] = (q.to(torch.int8).cpu(), float(scale0), float(w.float().pow(2).mean().sqrt()))
    return codes


def weight_stats(codes, previous):
    total = zeros = changed = 0
    layers = {}
    for name, (q, scale, rms) in codes.items():
        n = q.numel()
        z = int((q == 0).sum())
        flips = int((q != previous[name][0]).sum()) if previous else None
        total, zeros = total + n, zeros + z
        if flips is not None:
            changed += flips
        layers[name] = {'zero_frac': round(z / n, 5), 'plus_frac': round(int((q == 1).sum()) / n, 5),
                        'scale': scale, 'rms': rms,
                        'flip_frac': None if flips is None else round(flips / n, 7)}
    return {'zero_frac': zeros / total,
            'flip_frac_since_last_eval': (changed / total) if previous else None,
            'layers': layers}


def lr_at(cpt_step, cfg):
    peak, low = cfg['peak_lr'], cfg['min_lr']
    planned = cfg['planned_steps']
    decay_start = int(planned * (1 - cfg['decay_fraction']))
    if cpt_step <= cfg['warmup_steps']:
        return peak * cpt_step / cfg['warmup_steps']
    if cpt_step <= decay_start:
        return peak
    frac = min(1.0, (cpt_step - decay_start) / max(1, planned - decay_start))
    return peak + (low - peak) * frac


# ---------------------------------------------------------------- config

def load_config(log, overrides):
    path = RUN / 'config.json'
    if path.exists():
        cfg = json.loads(path.read_text())
    else:
        cfg = dict(DEFAULTS)
        cfg['history'] = []
    for item in overrides:
        key, _, raw = item.partition('=')
        if key not in MUTABLE:
            raise SystemExit(f'{key} is not changeable mid-run. Allowed: {sorted(MUTABLE)}')
        value = json.loads(raw)
        cfg['history'].append({'utc': now(), 'key': key, 'old': cfg.get(key), 'new': value})
        log.event('CONFIG_OVERRIDE', key=key, old=cfg.get(key), new=value)
        cfg[key] = value
    atomic_json(path, cfg)
    return cfg


# ---------------------------------------------------------------- checkpointing

def save_full(path, model, optimizer, model_cfg, step, cpt_step, tokens_seen, cfg, spec, code_sha, gate_ce, env):
    tmp = path.with_name(path.name + '.tmp')
    torch.save({
        'step': step,
        'config': model_cfg.__dict__,
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'rng_state': np.random.default_rng(cfg['seed']).bit_generator.state,
        'torch_rng_state': torch.get_rng_state(),
        'cuda_rng_state': torch.cuda.get_rng_state(),
        'labs_pqh_schedule': {**LABS, 'base_step': SOURCE_STEP, 'adaptation_steps': cpt_step,
                              'lr': lr_at(cpt_step, cfg)},
        'source_checkpoint': str(SOURCE),
        'cache_sha256': spec['sha256'],
        'data_status': 'CPT_SUTRADHAR_ALL_TOKENIZED_V2_RAW',
        'cpt': {'cpt_step': cpt_step, 'tokens_seen': tokens_seen, 'config': cfg,
                'code_sha256': code_sha, 'gate_ce': gate_ce, 'environment': env, 'saved_utc': now()},
    }, tmp)
    os.replace(tmp, path)


def make_milestone(latest, step, log):
    target = RUN / f'checkpoint_step_{step}.pt'
    if target.exists():
        return
    try:
        os.link(latest, target)
        how = 'hardlink'
    except OSError:
        tmp = target.with_name(target.name + '.tmp')
        shutil.copy2(latest, tmp)
        os.replace(tmp, target)
        how = 'copy'
    log.event('MILESTONE_SAVED', step=step, path=str(target), method=how)


# ---------------------------------------------------------------- commands

def acquire_lock(log):
    lock = RUN / 'RUNNING.lock'
    if lock.exists():
        pid = int(lock.read_text().split()[0])
        if Path(f'/proc/{pid}').exists():
            raise SystemExit(f'Another trainer is running (pid {pid}). Refusing to start a second one.')
        log.event('STALE_LOCK_REMOVED', pid=pid)
    lock.write_text(f'{os.getpid()} {now()}\n')
    return lock


def load_state(path, log):
    t0 = time.time()
    state = torch.load(path, map_location='cpu', mmap=True, weights_only=False)
    log.say('CHECKPOINT_LOADED', path, 'step', state['step'], 'seconds', round(time.time() - t0, 1))
    for key in ('model', 'optimizer', 'config', 'labs_pqh_schedule'):
        assert key in state, f'checkpoint missing {key}'
    sched = state['labs_pqh_schedule']
    for k, v in LABS.items():
        assert sched[k] == v, f'LABS setting {k} differs: {sched[k]} != {v}'
    return state


def gate(model, tok, reference, log, label):
    t0 = time.time()
    scores = eval_legacy(model, legacy_windows(tok))
    diff = {k: abs(scores[k] - reference[k]) for k in reference}
    ok = all(v <= GATE_TOLERANCE for v in diff.values())
    log.say('COMPAT_GATE', label, 'PASS' if ok else 'FAIL', 'ce', json.dumps(scores),
            'max_abs_diff', f'{max(diff.values()):.2e}', 'seconds', round(time.time() - t0, 1))
    log.jsonl('gate', {'label': label, 'pass': ok, 'ce': scores, 'reference': reference, 'abs_diff': diff})
    if not ok:
        raise SystemExit('COMPATIBILITY GATE FAILED: this environment does not reproduce the saved model. '
                         'Do not train. Check torch/numpy/tokenizer versions and the frozen code.')
    return scores


def cmd_preflight(args, log):
    env = check_environment(log, args.accept_env_change)
    log.say('ENVIRONMENT', json.dumps(env))
    Config, SutradharBitNet, configure_labs_pqh, code_sha = snapshot_code(log)
    tok = Tok()
    reference = json.loads(SOURCE_PROGRESS.read_text())
    assert reference['step'] == SOURCE_STEP
    state = load_state(SOURCE, log)
    assert int(state['step']) == SOURCE_STEP
    model, _ = build_model(Config, SutradharBitNet, configure_labs_pqh, state)
    del state
    gate(model, tok, reference['current_ce'], log, 'preflight_v6_77420')
    cfg = load_config(log, [])
    spec = build_data_spec(cfg, log)
    log.say('PREFLIGHT_OK', 'train_tokens', spec['train_tokens'], 'groups', json.dumps(spec['group_train_tokens']))


def cmd_benchmark(args, log):
    check_environment(log, args.accept_env_change)
    Config, SutradharBitNet, configure_labs_pqh, _ = snapshot_code(log)
    cfg = load_config(log, [])
    spec = build_data_spec(cfg, log)
    sampler = Sampler(spec, cfg)
    state = load_state(SOURCE, log)
    model, model_cfg = build_model(Config, SutradharBitNet, configure_labs_pqh, state)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-12, fused=True)
    optimizer.load_state_dict(state['optimizer'])
    del state
    for g in optimizer.param_groups:
        g['lr'] = 0.0  # benchmark must not change weights in a meaningful way; nothing is saved anyway
    results = []
    combos = [tuple(json.loads(c)) for c in (args.combo or [])] or [(16, True, True), (24, True, True), (16, False, True), (8, False, True)]
    for micro, use_gc, use_compile in combos:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        blocks = train_blocks(model, use_compile)
        try:
            model.train()
            times = []
            for step in range(6):
                torch.cuda.synchronize()
                t0 = time.time()
                optimizer.zero_grad(set_to_none=True)
                for m in range(2):
                    data = torch.from_numpy(sampler.read(sampler.rows(7, step, m, micro))).cuda()
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        logits = forward_train(model, data[:, :-1], use_gc, blocks)
                        loss = F.cross_entropy(logits.float().reshape(-1, model_cfg.vocab_size),
                                               data[:, 1:].reshape(-1))
                    (loss / 2).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                torch.cuda.synchronize()
                times.append(time.time() - t0)
            sec = sum(times[3:]) / len(times[3:])
            row = {'micro_batch': micro, 'grad_checkpointing': use_gc, 'compile': use_compile,
                   'first_step_seconds': round(times[0], 1),
                   'tokens_per_sec': round(2 * micro * cfg['seq_len'] / sec),
                   'peak_mem_gib': round(torch.cuda.max_memory_allocated() / 2**30, 2), 'loss': float(loss)}
        except (torch.OutOfMemoryError, RuntimeError) as exc:
            row = {'micro_batch': micro, 'grad_checkpointing': use_gc, 'compile': use_compile,
                   'failed': type(exc).__name__, 'detail': str(exc)[:160]}
            optimizer.zero_grad(set_to_none=True)
            log.say('BENCHMARK', json.dumps(row))
            break  # the MIG allocator can be left unusable after an OOM; stop the sweep here
        results.append(row)
        log.say('BENCHMARK', json.dumps(row))
    log.jsonl('benchmark', {'results': results})


def cmd_status(args, log):
    status = RUN / 'status.json'
    if status.exists():
        print(status.read_text())
    for stream, n in (('eval', 2), ('events', 6)):
        path = RUN / f'{stream}.jsonl'
        if path.exists():
            lines = path.read_text(encoding='utf-8').strip().splitlines()[-n:]
            for line in lines:
                print(stream.upper(), line[:1500])
    lock = RUN / 'RUNNING.lock'
    if lock.exists():
        pid = int(lock.read_text().split()[0])
        print('TRAINER_PROCESS', pid, 'ALIVE' if Path(f'/proc/{pid}').exists() else 'DEAD (stale lock)')
    else:
        print('TRAINER_PROCESS none')


def cmd_train(args, log):
    env = check_environment(log, args.accept_env_change)
    lock = acquire_lock(log)
    try:
        _train(args, log, env)
    finally:
        if lock.exists() and lock.read_text().split()[0] == str(os.getpid()):
            lock.unlink()


def _train(args, log, env):
    Config, SutradharBitNet, configure_labs_pqh, code_sha = snapshot_code(log)
    cfg = load_config(log, args.set or [])
    spec = build_data_spec(cfg, log)
    tok = Tok()
    latest, previous = RUN / 'latest.pt', RUN / 'latest_prev.pt'
    stale_tmp = [p for p in RUN.glob('*.tmp')]
    if stale_tmp:
        log.event('STALE_TEMP_FILES', files=[str(p) for p in stale_tmp])
        for p in stale_tmp:
            p.unlink()

    if args.rollback:
        source = Path(args.rollback)
        assert source.is_file(), source
        parked = RUN / 'abandoned'
        stamp = f'{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%S}'
        for current in (latest, previous):
            if current.exists():
                parked.mkdir(exist_ok=True)
                dest = parked / f'{current.stem}_before_rollback_{stamp}.pt'
                os.replace(current, dest)
                log.event('ROLLBACK_PARKED', file=current.name, parked=str(dest))
        load_path, fresh = source, False
        log.event('ROLLBACK', to=str(source))
    elif latest.exists():
        load_path, fresh = latest, False
    else:
        load_path, fresh = SOURCE, True

    state = load_state(load_path, log)
    step = int(state['step'])
    if fresh:
        assert step == SOURCE_STEP
        cpt_step, tokens_seen = 0, 0
        reference = json.loads(SOURCE_PROGRESS.read_text())['current_ce']
    else:
        meta = state['cpt']
        cpt_step, tokens_seen = meta['cpt_step'], meta['tokens_seen']
        reference = meta['gate_ce']
        if state['cache_sha256'] != spec['sha256']:
            raise SystemExit('Checkpoint was trained on a different data spec; refusing to resume.')
        frozen = json.loads((CODE / 'CODE_SHA256.json').read_text())
        for name in ('sutradhar_bitnet_model_v2.py', 'sutradhar_labs_pqh_v1.py'):
            assert meta['code_sha256'][name] == frozen[name], f'{name} differs from checkpoint'
    model, model_cfg = build_model(Config, SutradharBitNet, configure_labs_pqh, state)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-12, fused=True)
    optimizer.load_state_dict(state['optimizer'])
    del state
    for g in optimizer.param_groups:
        g['betas'] = (cfg['beta1'], cfg['beta2'])
        g['weight_decay'] = cfg['weight_decay']
    gate_ce = gate(model, tok, reference, log, f'resume_step_{step}' if not fresh else 'start_v6_77420')
    log.event('TRAINING_START', fresh=fresh, step=step, cpt_step=cpt_step, tokens_seen=tokens_seen,
              load_path=str(load_path), config={k: v for k, v in cfg.items() if k != 'history'},
              environment=env)
    atomic_json(RUN / 'environment.json', env)

    held = heldout_windows(spec, cfg, tok, cfg['heldout_windows'])
    best = None
    prev_eval_path = RUN / 'eval.jsonl'
    if prev_eval_path.exists():
        for line in prev_eval_path.read_text(encoding='utf-8').splitlines():
            rec = json.loads(line)
            if rec['cpt_step'] <= cpt_step:
                mean = rec['heldout_mean_ce']
                best = mean if best is None else min(best, mean)
    prev_codes = None
    regressions = 0
    ema = None
    spikes = 0

    blocks = train_blocks(model, cfg['compile'])
    sampler = Sampler(spec, cfg)
    accum, micro = cfg['grad_accum'], cfg['micro_batch']
    tokens_per_step = accum * micro * cfg['seq_len']
    prefetch = Prefetcher(sampler, cfg, cpt_step + 1, accum, micro)
    stop_file = RUN / 'STOP'
    import signal
    signal.signal(signal.SIGTERM, lambda *_: stop_file.touch())  # kill = save, then exit
    run_start = time.time()
    steps_this_session = 0

    def do_eval(cpt_step, step):
        nonlocal best, prev_codes, regressions
        t0 = time.time()
        legacy = eval_legacy(model, legacy_windows_cache)
        heldout = eval_heldout(model, held)
        mean = sum(v['ce'] for v in heldout.values()) / len(heldout)
        codes = ternary_codes(model)
        stats = weight_stats(codes, prev_codes)
        prev_codes = codes
        gens = generation_probe(model, tok)
        model.train()
        record = {'step': step, 'cpt_step': cpt_step, 'tokens_seen': tokens_seen, 'lr': lr_at(cpt_step, cfg),
                  'legacy_ce': legacy, 'heldout': heldout, 'heldout_mean_ce': mean,
                  'zero_frac': stats['zero_frac'], 'flip_frac_since_last_eval': stats['flip_frac_since_last_eval'],
                  'seconds': round(time.time() - t0, 1)}
        log.jsonl('eval', record)
        log.jsonl('weight_stats', {'step': step, 'cpt_step': cpt_step, **stats})
        log.jsonl('generations', {'step': step, 'cpt_step': cpt_step, 'generations': gens})
        log.say('EVAL', f'cpt_step={cpt_step}', f'heldout_mean_ce={mean:.4f}',
                'heldout', json.dumps({k: round(v['ce'], 4) for k, v in heldout.items()}),
                'bpb', json.dumps({k: round(v['bpb'], 4) for k, v in heldout.items()}),
                'legacy', json.dumps({k: round(v, 4) for k, v in legacy.items()}),
                f'zero_frac={stats["zero_frac"]:.4f}', f'flips={stats["flip_frac_since_last_eval"]}')
        for name, g in gens.items():
            log.say('GEN', name, repr(g['continuation'][:160]))
        if best is not None and mean > best + cfg['regression_nats']:
            regressions += 1
            log.event('ALERT_HELDOUT_REGRESSION', cpt_step=cpt_step, mean=mean, best=best, consecutive=regressions)
        else:
            regressions = 0
        if best is None or mean < best:
            best = mean
            weights = RUN / 'best_heldout_weights.pt'
            tmp = weights.with_name(weights.name + '.tmp')
            torch.save({'step': step, 'cpt_step': cpt_step, 'config': model_cfg.__dict__,
                        'model': model.state_dict(), 'labs_pqh_schedule': dict(LABS),
                        'heldout_mean_ce': mean}, tmp)
            os.replace(tmp, weights)
            log.event('BEST_HELDOUT_WEIGHTS', cpt_step=cpt_step, mean=mean)
        return legacy, mean

    legacy_windows_cache = legacy_windows(tok)
    last_eval = None
    if fresh:
        last_eval = do_eval(cpt_step, step)

    def save_latest(reason):
        t0 = time.time()
        if shutil.disk_usage(RUN).free < cfg['min_free_disk_gb'] * 2**30:
            log.event('ALERT_LOW_DISK', free_gb=round(shutil.disk_usage(RUN).free / 2**30, 1))
            raise SystemExit('Stopping: disk below safety floor. Free space, then resume.')
        legacy_now = eval_legacy(model, legacy_windows_cache)
        model.train()
        if latest.exists():
            os.replace(latest, previous)
        save_full(latest, model, optimizer, model_cfg, step, cpt_step, tokens_seen, cfg, spec,
                  code_sha, legacy_now, env)
        log.event('CHECKPOINT_SAVED', reason=reason, step=step, cpt_step=cpt_step,
                  tokens_seen=tokens_seen, seconds=round(time.time() - t0, 1),
                  size_gb=round(latest.stat().st_size / 2**30, 2))

    def write_status(state_name, extra=None):
        elapsed = time.time() - run_start
        rate = steps_this_session / elapsed if elapsed > 0 else 0
        remaining = cfg['planned_steps'] - cpt_step
        atomic_json(RUN / 'status.json', {
            'state': state_name, 'updated_utc': now(), 'pid': os.getpid(),
            'step': step, 'cpt_step': cpt_step, 'planned_steps': cfg['planned_steps'],
            'tokens_seen': tokens_seen, 'tokens_seen_billion': round(tokens_seen / 1e9, 4),
            'lr': lr_at(cpt_step, cfg), 'loss_ema': ema, 'spikes': spikes,
            'steps_per_hour_this_session': round(rate * 3600, 1),
            'eta_hours': round(remaining / rate / 3600, 1) if rate > 0 else None,
            'last_eval': {'legacy': last_eval[0], 'heldout_mean_ce': last_eval[1]} if last_eval else None,
            'best_heldout_mean_ce': best, **(extra or {})})

    try:
        while cpt_step < cfg['planned_steps']:
            if stop_file.exists():
                save_latest('stop_file')
                stop_file.unlink()
                log.event('STOPPED_BY_STOP_FILE', cpt_step=cpt_step)
                write_status('stopped')
                return
            next_cpt = cpt_step + 1
            lr = lr_at(next_cpt, cfg)
            for g in optimizer.param_groups:
                g['lr'] = lr
            model.train()
            optimizer.zero_grad(set_to_none=True)
            t0 = time.time()
            total, per_group = 0.0, {}
            for m in range(accum):
                groups, data = prefetch.get(next_cpt, m)
                data = torch.from_numpy(data).cuda(non_blocking=True)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    logits = forward_train(model, data[:, :-1], cfg['grad_checkpointing'], blocks)
                    token_loss = F.cross_entropy(logits.float().reshape(-1, model_cfg.vocab_size),
                                                 data[:, 1:].reshape(-1), reduction='none')
                    loss = token_loss.mean()
                if not math.isfinite(float(loss)):
                    log.event('FATAL_NONFINITE_LOSS', cpt_step=next_cpt, micro=m)
                    write_status('failed_nonfinite_loss')
                    raise SystemExit(3)
                (loss / accum).backward()
                total += float(loss)
                row_loss = token_loss.detach().reshape(len(groups), -1).mean(1).tolist()
                for g_name, value in zip(groups, row_loss):
                    s, c = per_group.get(g_name, (0.0, 0))
                    per_group[g_name] = (s + value, c + 1)
            grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip']))
            if not math.isfinite(grad):
                log.event('FATAL_NONFINITE_GRAD', cpt_step=next_cpt)
                write_status('failed_nonfinite_grad')
                raise SystemExit(3)
            optimizer.step()
            torch.cuda.synchronize()
            seconds = time.time() - t0
            step, cpt_step = step + 1, next_cpt
            tokens_seen += tokens_per_step
            steps_this_session += 1
            mean_loss = total / accum
            if ema is not None and mean_loss > cfg['spike_factor'] * ema:
                spikes += 1
                log.event('ALERT_LOSS_SPIKE', cpt_step=cpt_step, loss=mean_loss, ema=ema, grad_norm=grad)
            ema = mean_loss if ema is None else 0.98 * ema + 0.02 * mean_loss
            log.jsonl('metrics', {
                'step': step, 'cpt_step': cpt_step, 'tokens_seen': tokens_seen, 'loss': round(mean_loss, 5),
                'loss_ema': round(ema, 5), 'lr': lr, 'grad_norm': round(grad, 5),
                'loss_by_group': {k: round(s / c, 4) for k, (s, c) in per_group.items()},
                'step_seconds': round(seconds, 3), 'tokens_per_sec': round(tokens_per_step / seconds),
                'gpu_mem_gib': round(torch.cuda.memory_allocated() / 2**30, 2),
                'gpu_peak_gib': round(torch.cuda.max_memory_allocated() / 2**30, 2)})
            if cpt_step <= 20 or cpt_step % 10 == 0:
                log.say('STEP', f'cpt={cpt_step}', f'abs={step}', f'loss={mean_loss:.4f}', f'ema={ema:.4f}',
                        f'lr={lr:.2e}', f'grad={grad:.3f}', f'tok/s={tokens_per_step / seconds:,.0f}',
                        f'tokens={tokens_seen / 1e9:.3f}B',
                        'by_group', json.dumps({k: round(s / c, 3) for k, (s, c) in per_group.items()}))
            write_status('training')

            if cpt_step % cfg['eval_every'] == 0:
                last_eval = do_eval(cpt_step, step)
                if regressions >= 2:
                    save_latest('regression_halt')
                    log.event('HALTED_REGRESSION', cpt_step=cpt_step,
                              advice='Roll back to the last milestone before the regression began.')
                    write_status('halted_regression')
                    raise SystemExit(4)
            milestone = cpt_step in cfg['milestones'] or (cpt_step > 60000 and cpt_step % 10000 == 0)
            decay_start = int(cfg['planned_steps'] * (1 - cfg['decay_fraction']))
            if cpt_step % cfg['save_every'] == 0 or milestone or cpt_step == decay_start:
                save_latest('milestone' if milestone else ('pre_decay' if cpt_step == decay_start else 'periodic'))
                if milestone or cpt_step == decay_start:
                    make_milestone(latest, step, log)

        save_latest('final')
        make_milestone(latest, step, log)
        last_eval = do_eval(cpt_step, step)
        log.event('TRAINING_COMPLETE', step=step, cpt_step=cpt_step, tokens_seen=tokens_seen)
        write_status('complete')
    except KeyboardInterrupt:
        save_latest('keyboard_interrupt')
        write_status('stopped')
    finally:
        prefetch.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=['preflight', 'benchmark', 'train', 'status'])
    parser.add_argument('--rollback', help='full checkpoint to restart from (latest.pt is parked, not deleted)')
    parser.add_argument('--set', action='append', help='key=json_value for a mutable setting')
    parser.add_argument('--accept-env-change', action='store_true')
    parser.add_argument('--combo', action='append', help='benchmark only: [micro, grad_ckpt, compile] as JSON')
    args = parser.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    log = Log(RUN)
    if args.command != 'status':
        log.say('COMMAND', ' '.join(sys.argv), 'pid', os.getpid())
    {'preflight': cmd_preflight, 'benchmark': cmd_benchmark,
     'train': cmd_train, 'status': cmd_status}[args.command](args, log)


if __name__ == '__main__':
    main()
