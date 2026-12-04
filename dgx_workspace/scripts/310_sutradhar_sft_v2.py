#!/usr/bin/env python3
"""SUTRADHAR 310: round-2 SFT, continuing from the final SFT v1 model (step 106,392) on data/sft_v2
(synthetic Hinglish and romanised Punjabi, Samanantar translation pairs, replay of SFT v1 rows). Copy of 304.

Reuses the CPT trainer (scripts/300_sutradhar_cpt.py) for the tokenizer wrapper, model build with LABS,
compiled training forward, held-out pretraining evaluation and ternary weight statistics, so the model is
handled exactly as in CPT. Data: data/sft_v2 (309_build_sft_v2.py), loss only on assistant tokens.

  PY=/workspace/SUTRADHAR_1B_A100_PHASE1/.venv_sutradhar/bin/python
  $PY 310_sutradhar_sft_v2.py train            start, or auto-resume from latest.pt
  $PY 310_sutradhar_sft_v2.py status
  touch runs/sutradhar_310_sft_v2/STOP      save and stop
"""
import argparse
import importlib.util
import json
import math
import os
import shutil
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path('/workspace/SUTRADHAR_1B_A100_PHASE1')
spec = importlib.util.spec_from_file_location('cpt', ROOT / 'scripts/300_sutradhar_cpt.py')
cpt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cpt)

RUN = ROOT / 'runs/sutradhar_310_sft_v2'
SOURCE = ROOT / 'runs/sutradhar_304_sft_v1/latest.pt'
SOURCE_STEP = 106392
DATA = ROOT / 'data/sft_v2'
SEQ = 1025
CFG = {
    'micro_batch': 16, 'grad_accum': 4, 'epochs': 3,
    'peak_lr': 3e-5, 'min_lr': 3e-6, 'warmup_steps': 20,
    'weight_decay': 0.1, 'beta1': 0.9, 'beta2': 0.95, 'grad_clip': 1.0,
    'seed': 2026, 'eval_every': 50, 'save_every': 100, 'compile': True, 'grad_checkpointing': True,
}
CHAT_PROBES = {
    'hi_fact': 'भारत की राजधानी क्या है?',
    'hi_advice': 'परीक्षा की तैयारी कैसे करें? तीन सुझाव दीजिए।',
    'pa_fact': 'ਪੰਜਾਬ ਦੀ ਰਾਜਧਾਨੀ ਕੀ ਹੈ?',
    'pa_advice': 'ਸਿਹਤਮੰਦ ਰਹਿਣ ਲਈ ਤਿੰਨ ਸੁਝਾਅ ਦਿਓ।',
    'en_fact': 'What is the capital of India?',
    'en_explain': 'Explain photosynthesis in simple words.',
    'hinglish': 'Kal mera exam hai aur mujhe tension ho rahi hai, kya karun?',
    'hinglish_fact': 'Taj Mahal kisne banwaya tha?',
    'roman_pa': 'Ajj mausam kiven da hai Punjab vich? Kheti layi koi salah do.',
    'translate': 'Translate to Hindi: Where is the nearest hospital?',
    'translate_pa': 'Translate the following text from English to Punjabi.\n\nThe school is closed today because of heavy rain.',
    'translate_en': 'Translate the following text from Hindi to English.\n\nमुझे कल सुबह दिल्ली जाना है।',
}


def lr_at(step, total):
    if step <= CFG['warmup_steps']:
        return CFG['peak_lr'] * step / CFG['warmup_steps']
    frac = (step - CFG['warmup_steps']) / max(1, total - CFG['warmup_steps'])
    return CFG['min_lr'] + 0.5 * (CFG['peak_lr'] - CFG['min_lr']) * (1 + math.cos(math.pi * min(1.0, frac)))


def load_split(prefix):
    t = np.memmap(DATA / f'{prefix}.tokens.u16', dtype=np.uint16, mode='r').reshape(-1, SEQ)
    m = np.memmap(DATA / f'{prefix}.mask.u8', dtype=np.uint8, mode='r').reshape(-1, SEQ)
    assert t.shape == m.shape
    return t, m


def batch_rows(order, step, micro):
    per_step = CFG['micro_batch'] * CFG['grad_accum']
    start = ((step - 1) * per_step + micro * CFG['micro_batch']) % len(order)
    idx = order[start:start + CFG['micro_batch']]
    if len(idx) < CFG['micro_batch']:
        idx = np.concatenate([idx, order[:CFG['micro_batch'] - len(idx)]])
    return np.sort(idx)


def epoch_order(n, epoch):
    return np.random.default_rng([CFG['seed'], epoch]).permutation(n)


def masked_loss(logits, targets, mask):
    tl = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction='none')
    m = mask.reshape(-1).float()
    return (tl * m).sum() / m.sum().clamp_min(1.0), m.sum()


@torch.no_grad()
def eval_sft(model, vt, vm, limit=256):
    model.eval()
    total, count = 0.0, 0.0
    for i in range(0, min(limit, vt.shape[0]), 8):
        x = torch.from_numpy(vt[i:i + 8].astype(np.int64)).cuda()
        m = torch.from_numpy(vm[i:i + 8].astype(np.int64)).cuda()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model(x[:, :-1])
        loss, n = masked_loss(logits, x[:, 1:], m[:, 1:])
        total += float(loss) * float(n)
        count += float(n)
    return total / max(count, 1.0)


@torch.inference_mode()
def chat_probe(model, tok, max_new=160, rep_penalty=1.15):
    model.eval()
    out = {}
    for name, q in CHAT_PROBES.items():
        ids = torch.tensor([tok.encode(f'### User:\n{q}\n\n### Assistant:\n')], device='cuda', dtype=torch.long)
        gen = []
        for _ in range(max_new):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(ids)[:, -1, :].float()
            if gen:
                prev = torch.tensor(sorted(set(gen)), device='cuda')
                vals = logits[0, prev]
                logits[0, prev] = torch.where(vals > 0, vals / rep_penalty, vals * rep_penalty)
            nxt = int(logits.argmax(-1))
            if nxt == 1:
                break
            gen.append(nxt)
            ids = torch.cat([ids, ids.new_tensor([[nxt]])], dim=1)
        out[name] = {'prompt': q, 'answer': tok.decode(gen), 'tokens': len(gen), 'ended': len(gen) < max_new}
    return out


def save(path, model, optimizer, model_cfg, step, epoch, sft_step, best):
    tmp = path.with_name(path.name + '.tmp')
    torch.save({'step': step, 'config': model_cfg.__dict__, 'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'labs_pqh_schedule': {**cpt.LABS, 'base_step': SOURCE_STEP, 'adaptation_steps': sft_step},
                'source_checkpoint': str(SOURCE), 'data_status': 'SFT_V2',
                'sft': {'sft_step': sft_step, 'epoch': epoch, 'config': CFG, 'best_val': best,
                        'saved_utc': cpt.now()}}, tmp)
    os.replace(tmp, path)


def cmd_status():
    p = RUN / 'status.json'
    print(p.read_text() if p.exists() else 'no status yet')
    for name in ('events', 'eval'):
        f = RUN / f'{name}.jsonl'
        if f.exists():
            for line in f.read_text(encoding='utf-8').splitlines()[-3:]:
                print(name.upper(), line[:600])


def cmd_train():
    RUN.mkdir(parents=True, exist_ok=True)
    log = cpt.Log(RUN)
    lock = RUN / 'RUNNING.lock'
    if lock.exists() and Path(f'/proc/{lock.read_text().split()[0]}').exists():
        raise SystemExit('another SFT trainer is running')
    lock.write_text(f'{os.getpid()} {cpt.now()}\n')
    try:
        _train(log)
    finally:
        if lock.exists() and lock.read_text().split()[0] == str(os.getpid()):
            lock.unlink()


def _train(log):
    env = cpt.check_environment(log, False)
    sys.path.insert(0, str(ROOT / 'runs/sutradhar_300_cpt_v1/code'))
    from sutradhar_bitnet_model_v2 import Config, SutradharBitNet
    from sutradhar_labs_pqh_v1 import configure_labs_pqh
    tok = cpt.Tok()
    tt, tm = load_split('train')
    vt, vm = load_split('val')
    manifest = json.loads((DATA / 'manifest.json').read_text(encoding='utf-8'))
    per_step = CFG['micro_batch'] * CFG['grad_accum']
    steps_per_epoch = tt.shape[0] // per_step
    total_steps = steps_per_epoch * CFG['epochs']
    latest = RUN / 'latest.pt'
    fresh = not latest.exists()
    state = cpt.load_state(SOURCE if fresh else latest, log)
    model, model_cfg = cpt.build_model(Config, SutradharBitNet, configure_labs_pqh, state)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-12, betas=(CFG['beta1'], CFG['beta2']),
                                  weight_decay=CFG['weight_decay'], fused=True)
    if fresh:
        step, sft_step, best = SOURCE_STEP, 0, None
    else:
        optimizer.load_state_dict(state['optimizer'])
        step, sft_step, best = state['step'], state['sft']['sft_step'], state['sft']['best_val']
    del state
    (RUN / 'config.json').write_text(json.dumps({**CFG, 'steps_per_epoch': steps_per_epoch,
                                                 'total_steps': total_steps, 'source': str(SOURCE),
                                                 'data_manifest': manifest}, indent=2, ensure_ascii=False))
    log.event('SFT_START', fresh=fresh, sft_step=sft_step, total_steps=total_steps, train_rows=int(tt.shape[0]),
              supervised_tokens=manifest.get('train_supervised_tokens'), environment=env)

    data_spec = json.loads((ROOT / 'runs/sutradhar_300_cpt_v1/data_spec.json').read_text())
    held = cpt.heldout_windows(data_spec, {'seq_len': 1024}, tok, 16)
    blocks = cpt.train_blocks(model, CFG['compile'])
    stop_file = RUN / 'STOP'
    signal.signal(signal.SIGTERM, lambda *_: stop_file.touch())
    t_start, done_this_session, ema = time.time(), 0, None

    def evaluate():
        nonlocal best
        t0 = time.time()
        val = eval_sft(model, vt, vm)
        pre = cpt.eval_heldout(model, held)
        pre_mean = sum(v['ce'] for v in pre.values()) / len(pre)
        chats = chat_probe(model, tok)
        model.train()
        rec = {'step': step, 'sft_step': sft_step, 'epoch': sft_step / steps_per_epoch, 'val_sft_loss': val,
               'pretrain_heldout': {k: round(v['ce'], 4) for k, v in pre.items()}, 'pretrain_mean_ce': pre_mean,
               'seconds': round(time.time() - t0, 1)}
        log.jsonl('eval', rec)
        log.jsonl('generations', {'step': step, 'sft_step': sft_step, 'chats': chats})
        log.say('EVAL', f'sft_step={sft_step}', f'val_sft_loss={val:.4f}', f'pretrain_mean_ce={pre_mean:.4f}')
        for k, v in chats.items():
            log.say('CHAT', k, repr(v['answer'][:200]))
        if best is None or val < best:
            best = val
            tmp = RUN / 'best_val_weights.pt.tmp'
            torch.save({'step': step, 'sft_step': sft_step, 'config': model_cfg.__dict__,
                        'model': model.state_dict(), 'labs_pqh_schedule': dict(cpt.LABS), 'val_sft_loss': val}, tmp)
            os.replace(tmp, RUN / 'best_val_weights.pt')
            log.event('BEST_VAL_WEIGHTS', sft_step=sft_step, val=val)

    def status(state_name):
        el = time.time() - t_start
        rate = done_this_session / el if el > 0 else 0
        cpt.atomic_json(RUN / 'status.json', {
            'state': state_name, 'updated_utc': cpt.now(), 'pid': os.getpid(), 'sft_step': sft_step,
            'total_steps': total_steps, 'epoch': round(sft_step / steps_per_epoch, 3), 'loss_ema': ema,
            'lr': lr_at(sft_step, total_steps), 'best_val': best,
            'eta_hours': round((total_steps - sft_step) / rate / 3600, 2) if rate else None})

    if fresh:
        evaluate()
    order_epoch, order = None, None
    while sft_step < total_steps:
        if stop_file.exists():
            save(latest, model, optimizer, model_cfg, step, sft_step // steps_per_epoch, sft_step, best)
            stop_file.unlink()
            log.event('STOPPED', sft_step=sft_step)
            status('stopped')
            return
        nxt = sft_step + 1
        epoch = (nxt - 1) // steps_per_epoch
        if epoch != order_epoch:
            order, order_epoch = epoch_order(tt.shape[0], epoch), epoch
        lr = lr_at(nxt, total_steps)
        for g in optimizer.param_groups:
            g['lr'] = lr
        model.train()
        optimizer.zero_grad(set_to_none=True)
        t0, total, sup = time.time(), 0.0, 0.0
        in_epoch = nxt - epoch * steps_per_epoch
        for m in range(CFG['grad_accum']):
            idx = batch_rows(order, in_epoch, m)
            x = torch.from_numpy(tt[idx].astype(np.int64)).cuda(non_blocking=True)
            mk = torch.from_numpy(tm[idx].astype(np.int64)).cuda(non_blocking=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = cpt.forward_train(model, x[:, :-1], CFG['grad_checkpointing'], blocks)
                loss, n = masked_loss(logits, x[:, 1:], mk[:, 1:])
            if not math.isfinite(float(loss)):
                log.event('FATAL_NONFINITE_LOSS', sft_step=nxt)
                status('failed_nonfinite_loss')
                raise SystemExit(3)
            (loss / CFG['grad_accum']).backward()
            total += float(loss)
            sup += float(n)
        grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), CFG['grad_clip']))
        if not math.isfinite(grad):
            log.event('FATAL_NONFINITE_GRAD', sft_step=nxt)
            status('failed_nonfinite_grad')
            raise SystemExit(3)
        optimizer.step()
        torch.cuda.synchronize()
        sec = time.time() - t0
        step, sft_step = step + 1, nxt
        done_this_session += 1
        mean = total / CFG['grad_accum']
        ema = mean if ema is None else 0.98 * ema + 0.02 * mean
        log.jsonl('metrics', {'step': step, 'sft_step': sft_step, 'epoch': round(sft_step / steps_per_epoch, 4),
                              'loss': round(mean, 5), 'loss_ema': round(ema, 5), 'lr': lr, 'grad_norm': round(grad, 4),
                              'supervised_tokens': int(sup), 'step_seconds': round(sec, 3),
                              'tokens_per_sec': round(per_step * 1024 / sec)})
        if sft_step <= 10 or sft_step % 20 == 0:
            log.say('STEP', f'sft={sft_step}/{total_steps}', f'loss={mean:.4f}', f'ema={ema:.4f}', f'lr={lr:.2e}',
                    f'grad={grad:.3f}', f'tok/s={per_step * 1024 / sec:,.0f}')
        status('training')
        if sft_step % CFG['eval_every'] == 0:
            evaluate()
        if sft_step % CFG['save_every'] == 0 or sft_step % steps_per_epoch == 0:
            save(latest, model, optimizer, model_cfg, step, sft_step // steps_per_epoch, sft_step, best)
            log.event('CHECKPOINT_SAVED', sft_step=sft_step)
            if sft_step % steps_per_epoch == 0:
                target = RUN / f'checkpoint_sft_epoch{sft_step // steps_per_epoch}.pt'
                if not target.exists():
                    os.link(latest, target)
                log.event('EPOCH_CHECKPOINT', path=str(target))
    evaluate()
    save(latest, model, optimizer, model_cfg, step, CFG['epochs'], sft_step, best)
    log.event('SFT_COMPLETE', sft_step=sft_step, best_val=best)
    status('complete')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=['train', 'status'])
    a = ap.parse_args()
    cmd_train() if a.command == 'train' else cmd_status()
