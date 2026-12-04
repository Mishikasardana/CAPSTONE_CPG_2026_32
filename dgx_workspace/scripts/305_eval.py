#!/usr/bin/env python3
"""SUTRADHAR 305: standard benchmark evaluation, identical scoring for SUTRADHAR checkpoints and public models.

  .venv_sutradhar/bin/python 305_eval.py --model sutradhar:runs/sutradhar_300_cpt_v1/checkpoint_step_101420.pt --name sutradhar_cpt
  .venv_eval/bin/python      305_eval.py --model hf:EleutherAI/pythia-1b@step3000 --name pythia1b_step3000
  .venv_eval/bin/python      305_eval.py --score-generations          # chrF++ / BLEU for saved translations

Tasks (all zero-shot, log-likelihood scoring as in lm-evaluation-harness):
  bpb            bits per byte on FLORES passages (via Belebele) hin_Deva, pan_Guru, eng_Latn, hin_Latn
  belebele       reading comprehension, 4 options, cloze scoring, byte-normalised (acc_norm)
  indiccopa      cause/effect choice, hi + pa
  indicxnli      entail/neutral/contradict, hi + pa (1,000 sampled test items each)
  indicsentiment positive/negative, hi + pa
  arc_easy       English science questions, acc_norm
  translation    (chat/instruct models only) en<->hi, en<->pa on 50 FLORES passages, greedy
Results: runs/sutradhar_305_eval/<name>.json
"""
import argparse
import glob
import importlib.util
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path('/workspace/SUTRADHAR_1B_A100_PHASE1')
RAW = ROOT / 'data/eval_raw'
OUT = ROOT / 'runs/sutradhar_305_eval'
LANG_NAMES = {'en': 'English', 'hi': 'Hindi', 'pa': 'Punjabi'}


# ---------------------------------------------------------------- backends

class SutradharLM:
    def __init__(self, ckpt):
        spec = importlib.util.spec_from_file_location('cpt', ROOT / 'scripts/300_sutradhar_cpt.py')
        cpt = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cpt)
        sys.path.insert(0, str(ROOT / 'runs/sutradhar_300_cpt_v1/code'))
        from sutradhar_bitnet_model_v2 import Config, SutradharBitNet
        from sutradhar_labs_pqh_v1 import configure_labs_pqh
        state = torch.load(ROOT / ckpt, map_location='cpu', mmap=True, weights_only=False)
        self.model, _ = cpt.build_model(Config, SutradharBitNet, configure_labs_pqh, state)
        self.model.eval()
        self.tok = cpt.Tok()
        self.prefix, self.maxlen, self.vocab, self.pad = [1], 1024, 32000, 2
        self.chat = 'sft' in ckpt or 'sft' in str(state.get('data_status', '')).lower()
        self.desc = {'type': 'sutradhar', 'checkpoint': ckpt, 'params': 1_038_845_952}

    def encode(self, text):
        return self.tok.encode(text)

    def decode(self, ids):
        return self.tok.decode(ids)

    def logits(self, ids, mask):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return self.model(ids)

    @torch.inference_mode()
    def generate(self, prompt, max_new):
        ids = self.prefix + self.encode(f'### User:\n{prompt}\n\n### Assistant:\n')
        ids = torch.tensor([ids[-self.maxlen:]], device='cuda')
        out = []
        for _ in range(max_new):
            lg = self.logits(ids, None)[:, -1, :].float()
            apply_rep_penalty(lg, out)
            nxt = int(lg.argmax(-1))
            if nxt == 1:
                break
            out.append(nxt)
            ids = torch.cat([ids, ids.new_tensor([[nxt]])], dim=1)[:, -self.maxlen:]
        return self.decode(out).split('\n### User')[0].strip()


class HFLM:
    def __init__(self, ref):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        repo, _, rev = ref.partition('@')
        kw = {'revision': rev} if rev else {}
        self.tok = AutoTokenizer.from_pretrained(repo, **kw)
        self.model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=torch.bfloat16, **kw).cuda().eval()
        bos = self.tok.bos_token_id if self.tok.bos_token_id is not None else self.tok.eos_token_id
        self.prefix = [bos]
        self.maxlen = min(2048, getattr(self.model.config, 'max_position_embeddings', 2048) or 2048)
        self.vocab = self.model.config.vocab_size
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else bos
        self.chat = bool(getattr(self.tok, 'chat_template', None)) and 'instruct' in repo.lower()
        self.desc = {'type': 'hf', 'repo': repo, 'revision': rev or 'main',
                     'params': sum(p.numel() for p in self.model.parameters())}

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=True)

    def logits(self, ids, mask):
        return self.model(input_ids=ids, attention_mask=mask).logits

    @torch.inference_mode()
    def generate(self, prompt, max_new):
        text = self.tok.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False,
                                            add_generation_prompt=True)
        ids = self.tok(text, return_tensors='pt', add_special_tokens=False).input_ids.cuda()
        out = self.model.generate(ids, max_new_tokens=max_new, do_sample=False, repetition_penalty=1.1,
                                  pad_token_id=self.pad)
        return self.decode(out[0, ids.shape[1]:]).strip()


def apply_rep_penalty(logits, prev, p=1.1):
    if prev:
        idx = torch.tensor(sorted(set(prev)), device=logits.device)
        v = logits[0, idx]
        logits[0, idx] = torch.where(v > 0, v / p, v * p)


# ---------------------------------------------------------------- scoring core

@torch.inference_mode()
def loglik(lm, pairs):
    """pairs: list of (context_text, continuation_text) -> list of (sum logprob, continuation bytes)."""
    reqs = []
    for ctx, cont in pairs:
        c_ids = lm.prefix + lm.encode(ctx)
        whole = lm.prefix + lm.encode(ctx + cont)
        if whole[:len(c_ids)] == c_ids and len(whole) > len(c_ids):
            cont_ids = whole[len(c_ids):]
        else:
            cont_ids = lm.encode(cont)
        full = (c_ids + cont_ids)[-(lm.maxlen + 1):]
        reqs.append((full, min(len(cont_ids), len(full) - 1), len(cont.encode('utf-8'))))
    budget = max(256, int(1.2e8 // lm.vocab))
    order = sorted(range(len(reqs)), key=lambda i: -len(reqs[i][0]))
    res = [None] * len(reqs)
    i = 0
    while i < len(order):
        L = len(reqs[order[i]][0]) - 1
        bs = max(1, budget // max(L, 1))
        idxs = order[i:i + bs]
        i += len(idxs)
        ids = torch.full((len(idxs), L), lm.pad, dtype=torch.long)
        tgt = torch.full((len(idxs), L), -100, dtype=torch.long)
        mask = torch.zeros((len(idxs), L), dtype=torch.long)
        for r, k in enumerate(idxs):
            full, n_cont, _ = reqs[k]
            n = len(full) - 1
            ids[r, :n] = torch.tensor(full[:-1])
            mask[r, :n] = 1
            tgt[r, n - n_cont:n] = torch.tensor(full[-n_cont:])
        ids, tgt, mask = ids.cuda(), tgt.cuda(), mask.cuda()
        lg = lm.logits(ids, mask).float()
        lp = -F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt.reshape(-1), reduction='none',
                              ignore_index=-100).reshape(tgt.shape)
        sums = lp.sum(1).tolist()
        for r, k in enumerate(idxs):
            res[k] = (sums[r], reqs[k][2])
    return res


def mc_accuracy(lm, items, chance):
    """items: list of (list of (ctx, cont) per choice, gold index)."""
    flat = [p for choices, _ in items for p in choices]
    scores = loglik(lm, flat)
    acc = acc_norm = 0
    pos = 0
    for choices, gold in items:
        s = scores[pos:pos + len(choices)]
        pos += len(choices)
        acc += int(max(range(len(s)), key=lambda j: s[j][0]) == gold)
        acc_norm += int(max(range(len(s)), key=lambda j: s[j][0] / max(1, s[j][1])) == gold)
    n = len(items)
    return {'n': n, 'acc': acc / n, 'acc_norm': acc_norm / n, 'chance': chance}


# ---------------------------------------------------------------- tasks

def jsonl(path):
    return [json.loads(l) for l in open(path, encoding='utf-8') if l.strip()]


BELE = {'hi': 'hin_Deva', 'pa': 'pan_Guru', 'en': 'eng_Latn', 'hi_latn': 'hin_Latn'}


def belebele_rows(code):
    return jsonl(RAW / f'facebook/belebele/data/{code}.jsonl')


def task_bpb(lm):
    out = {}
    for lang, code in BELE.items():
        passages = list(dict.fromkeys(r['flores_passage'] for r in belebele_rows(code)))
        res = loglik(lm, [('', p) for p in passages])
        nll_bits = -sum(s for s, _ in res) / math.log(2)
        out[lang] = {'n_passages': len(passages), 'bpb': nll_bits / sum(b for _, b in res)}
    return out


def task_belebele(lm):
    out = {}
    for lang, code in BELE.items():
        items = []
        for r in belebele_rows(code):
            ctx = f"{r['flores_passage']}\nQuestion: {r['question']}\nAnswer:"
            items.append(([(ctx, ' ' + str(r[f'mc_answer{k}'])) for k in range(1, 5)], int(r['correct_answer_num']) - 1))
        out[lang] = mc_accuracy(lm, items, 0.25)
    return out


COPA = {'hi': {'cause': 'क्योंकि', 'effect': 'इसलिए'}, 'pa': {'cause': 'ਕਿਉਂਕਿ', 'effect': 'ਇਸ ਲਈ'}}


def task_indiccopa(lm):
    out = {}
    for lang, conn in COPA.items():
        items = []
        for r in jsonl(RAW / f'ai4bharat/IndicCOPA/data/test.{lang}.jsonl'):
            ctx = r['premise'].strip().rstrip('।.') + ' ' + conn[r['question']]
            items.append(([(ctx, ' ' + r['choice1']), (ctx, ' ' + r['choice2'])], int(r['label'])))
        out[lang] = mc_accuracy(lm, items, 0.5)
    return out


XNLI = {'hi': ('सही', ['हाँ', 'तो', 'नहीं']), 'pa': ('ਸਹੀ', ['ਹਾਂ', 'ਤਾਂ', 'ਨਹੀਂ'])}


def find_list(obj):
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        for v in obj.values():
            got = find_list(v)
            if got:
                return got
    return None


def task_indicxnli(lm, n=1000):
    out = {}
    for lang, (q, words) in XNLI.items():
        rows = find_list(json.load(open(RAW / f'Divyanshu/indicxnli/forward/test/xnli_{lang}.json', encoding='utf-8')))
        rows = random.Random(2026).sample(rows, min(n, len(rows)))
        items = [([('', f"{r['premise'].strip().rstrip('।.')}, {q}? {w}, {r['hypothesis']}") for w in words],
                  int(r['label'])) for r in rows]
        out[lang] = mc_accuracy(lm, items, 1 / 3)
    return out


SENT = {'hi': ('भावना:', ['सकारात्मक', 'नकारात्मक']), 'pa': ('ਭਾਵਨਾ:', ['ਸਕਾਰਾਤਮਕ', 'ਨਕਾਰਾਤਮਕ'])}


def task_indicsentiment(lm):
    out = {}
    for lang, (cue, words) in SENT.items():
        raw = open(RAW / f'ai4bharat/IndicSentiment/data/test/{lang}.json', encoding='utf-8').read().strip()
        rows = json.loads(raw) if raw.startswith('[') else [json.loads(l) for l in raw.splitlines() if l.strip()]
        items = []
        for r in rows:
            text, label = (r.get('INDIC REVIEW') or '').strip(), r.get('LABEL')
            if not text or label not in ('Positive', 'Negative'):
                continue
            ctx = f'{text}\n{cue}'
            items.append(([(ctx, ' ' + w) for w in words], 0 if label == 'Positive' else 1))
        out[lang] = mc_accuracy(lm, items, 0.5)
    return out


def task_arc_easy(lm):
    import pyarrow.parquet as pq
    rows = pq.read_table(glob.glob(str(RAW / 'allenai/ai2_arc/ARC-Easy/test-*.parquet'))[0]).to_pylist()
    items = []
    for r in rows:
        labels = list(r['choices']['label'])
        if r['answerKey'] not in labels:
            continue
        ctx = f"Question: {r['question']}\nAnswer:"
        items.append(([(ctx, ' ' + t) for t in r['choices']['text']], labels.index(r['answerKey'])))
    return {'en': mc_accuracy(lm, items, 0.25)}


def task_translation(lm, name, n=50):
    rows = {k: belebele_rows(BELE[k]) for k in ('en', 'hi', 'pa')}
    by_key = {k: {(r['link'], r['question_number']): r['flores_passage'] for r in v} for k, v in rows.items()}
    keys = list(dict.fromkeys(k for k in by_key['en'] if k in by_key['hi'] and k in by_key['pa']))[:n]
    gens = []
    for src, tgt in (('en', 'hi'), ('en', 'pa'), ('hi', 'en'), ('pa', 'en')):
        for key in keys:
            text = by_key[src][key]
            prompt = f'Translate the following text from {LANG_NAMES[src]} to {LANG_NAMES[tgt]}.\n\n{text}'
            hyp = lm.generate(prompt, max_new=min(400, 2 * len(lm.encode(text)) + 20))
            gens.append({'direction': f'{src}-{tgt}', 'source': text, 'reference': by_key[tgt][key], 'hypothesis': hyp})
    path = OUT / f'{name}_translations.jsonl'
    with open(path, 'w', encoding='utf-8') as f:
        for g in gens:
            f.write(json.dumps(g, ensure_ascii=False) + '\n')
    return score_translations(path)


def score_translations(path):
    try:
        import sacrebleu
    except ImportError:
        return {'pending_scoring': str(path)}
    gens = jsonl(path)
    out = {}
    for d in sorted({g['direction'] for g in gens}):
        hyp = [g['hypothesis'] for g in gens if g['direction'] == d]
        ref = [[g['reference'] for g in gens if g['direction'] == d]]
        out[d] = {'n': len(hyp), 'chrf++': sacrebleu.corpus_chrf(hyp, ref, word_order=2).score,
                  'bleu': sacrebleu.corpus_bleu(hyp, ref).score}
    return out


TASKS = {'bpb': task_bpb, 'belebele': task_belebele, 'indiccopa': task_indiccopa, 'indicxnli': task_indicxnli,
         'indicsentiment': task_indicsentiment, 'arc_easy': task_arc_easy}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model')
    ap.add_argument('--name')
    ap.add_argument('--tasks', default=','.join(TASKS) + ',translation')
    ap.add_argument('--score-generations', action='store_true')
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.score_generations:
        for p in sorted(OUT.glob('*_translations.jsonl')):
            name = p.name.replace('_translations.jsonl', '')
            rp = OUT / f'{name}.json'
            res = json.loads(rp.read_text()) if rp.exists() else {}
            res.setdefault('tasks', {})['translation'] = score_translations(p)
            rp.write_text(json.dumps(res, indent=2, ensure_ascii=False))
            print(name, json.dumps(res['tasks']['translation']))
        return
    kind, _, ref = a.model.partition(':')
    t0 = time.time()
    lm = SutradharLM(ref) if kind == 'sutradhar' else HFLM(ref)
    result = {'name': a.name, 'model': lm.desc, 'maxlen': lm.maxlen, 'chat': lm.chat, 'tasks': {}}
    path = OUT / f'{a.name}.json'
    for t in a.tasks.split(','):
        if t == 'translation':
            if not lm.chat:
                continue
            fn = lambda m: task_translation(m, a.name)
        else:
            fn = TASKS[t]
        s = time.time()
        result['tasks'][t] = fn(lm)
        result['tasks'][t]['_seconds'] = round(time.time() - s, 1)
        print(a.name, t, json.dumps(result['tasks'][t], ensure_ascii=False), flush=True)
        path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    result['total_seconds'] = round(time.time() - t0, 1)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print('DONE', a.name, flush=True)


if __name__ == '__main__':
    main()
