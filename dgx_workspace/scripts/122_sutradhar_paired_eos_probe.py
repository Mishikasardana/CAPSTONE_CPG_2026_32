#!/usr/bin/env python3
"""SUTRADHAR 122: read-only paired generation/EOS probe (baseline, V3, V4).

Run from the SUTRADHAR project root with its existing CUDA venv.
No training, no optimizer changes, no overwriting checkpoints or reports.
Loads only trusted local checkpoints. Uses the same tokenizer and LABS/PQH
configuration as Script 119. A generation sample is not a quality benchmark.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

ROOT = Path('/workspace/SUTRADHAR_1B_A100_PHASE1')
sys.path.insert(0, str(ROOT / 'scripts'))
from sutradhar_bitnet_model_v2 import Config, SutradharBitNet
from sutradhar_labs_pqh_v1 import configure_labs_pqh

CHECKPOINTS = {
    'baseline_72320': (
        ROOT / 'runs/sutradhar_original_tok_v3_long_5000step_v1/checkpoint_step_72320.pt', 72320
    ),
    'v3_control_72420': (
        ROOT / 'runs/sutradhar_119_v3_control_100step_v1/checkpoint_step_72420.pt', 72420
    ),
    'v4_experimental_72420': (
        ROOT / 'runs/sutradhar_119_v4_experimental_100step_v1/checkpoint_step_72420.pt', 72420
    ),
}
DEST = ROOT / 'runs/sutradhar_122_paired_eos_probe_v1.json'
TOKDIR = ROOT / 'tokenizer/sutradhar_hf'
MAX_NEW = 32
SEED = 2026
PROMPTS = {
    'hi_short': 'भारत में शिक्षा का महत्व',
    'hi_narrative': 'कल सुबह मैं घर से निकला और',
    'hi_explanation': 'भारत में शिक्षा महत्वपूर्ण है क्योंकि',
    'hi_story': 'एक दिन एक छात्र स्कूल गया और उसने देखा कि',
    'pa_short': 'ਪੰਜਾਬ ਦੀ ਸਿੱਖਿਆ ਅਤੇ',
    'pa_sentence': 'ਪੰਜਾਬ ਵਿੱਚ ਸਿੱਖਿਆ ਮਹੱਤਵਪੂਰਨ ਹੈ ਕਿਉਂਕਿ',
    'en_short': 'The purpose of this research is',
    'en_sentence': 'Education is important because',
    'hinglish_short': 'Aaj university mein',
    'hinglish_sentence': 'Aaj main college gaya aur',
    'roman_pa': 'Ajj Punjab vich',
}


def repeated_3gram_fraction(tokens):
    triples = [tuple(tokens[i:i + 3]) for i in range(len(tokens) - 2)]
    return round(1 - len(set(triples)) / len(triples), 6) if triples else None


@torch.inference_mode()
def generate(model, tokenizer, prompt, mode, random_seed):
    token_ids = tokenizer.encode(prompt, add_special_tokens=False)
    assert token_ids and max(token_ids) < 32000
    tokens = torch.tensor([token_ids], dtype=torch.long, device='cuda')
    generator = torch.Generator(device='cuda')
    generator.manual_seed(random_seed)
    output_ids = []
    first_top5 = None
    first_eos_probability = None
    first_eos_rank = None
    final_eos_probability = None
    ended = False
    maximum_eos_probability = 0.0
    for index in range(MAX_NEW):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model(tokens)[:, -1, :].float()
        probs = torch.softmax(logits, dim=-1)
        eos_prob = float(probs[0, 1].item())
        maximum_eos_probability = max(maximum_eos_probability, eos_prob)
        if index == 0:
            first_eos_probability = eos_prob
            first_eos_rank = int((logits[0] > logits[0, 1]).sum().item()) + 1
            values, best = torch.topk(probs, k=5, dim=-1)
            first_top5 = [
                {
                    'id': int(token_id),
                    'text': tokenizer.decode([int(token_id)]),
                    'probability': round(float(prob), 7),
                }
                for token_id, prob in zip(best[0].tolist(), values[0].tolist())
            ]
        if mode == 'greedy':
            chosen = int(logits.argmax(dim=-1).item())
        elif mode == 'topk40_temp08':
            values, candidates = torch.topk(logits / 0.8, k=40, dim=-1)
            sampled = torch.multinomial(
                torch.softmax(values, dim=-1), num_samples=1,
                generator=generator,
            )
            chosen = int(candidates.gather(1, sampled).item())
        else:
            raise ValueError(f'Unknown mode: {mode}')
        if chosen == 1:
            ended = True
            final_eos_probability = eos_prob
            break
        output_ids.append(chosen)
        tokens = torch.cat((tokens, tokens.new_tensor([[chosen]])), dim=1)
    return {
        'prompt': prompt,
        'prompt_tokens': len(token_ids),
        'mode': mode,
        'continuation': tokenizer.decode(output_ids, skip_special_tokens=True),
        'generated_tokens': len(output_ids),
        'ended_with_eos': ended,
        'stop_reason': 'eos' if ended else 'max_new_tokens',
        'first_step_eos_probability': round(first_eos_probability, 8),
        'first_step_eos_rank': first_eos_rank,
        'eos_probability_on_stop': (
            round(final_eos_probability, 8) if ended else None
        ),
        'maximum_eos_probability': round(maximum_eos_probability, 8),
        'first_step_top5': first_top5,
        'repeated_3gram_fraction': repeated_3gram_fraction(output_ids),
    }


def main():
    assert Path.cwd().resolve() == ROOT, 'Run from the SUTRADHAR project root'
    assert torch.cuda.is_available(), 'CUDA required for model diagnostic'
    assert TOKDIR.joinpath('tokenizer.json').is_file()
    assert not DEST.exists(), f'Refusing to overwrite report: {DEST}'
    assert not DEST.with_suffix('.json.tmp').exists(), 'Inspect stale temporary report'
    assert all(path.is_file() for path, _ in CHECKPOINTS.values())
    tokenizer = AutoTokenizer.from_pretrained(
        str(TOKDIR), use_fast=True, local_files_only=True
    )
    assert len(tokenizer) == 32000
    assert tokenizer.bos_token_id == 0
    assert tokenizer.eos_token_id == 1
    assert tokenizer.pad_token_id == 2
    report = {
        'status': 'DIAGNOSTIC_ONLY_NOT_TRAINING_APPROVAL',
        'description': 'Paired baseline/V3/V4 EOS and sampling comparison',
        'max_new_tokens': MAX_NEW,
        'seed': SEED,
        'tokenizer_sha256': hashlib.sha256(
            TOKDIR.joinpath('tokenizer.json').read_bytes()
        ).hexdigest(),
        'modes': ['greedy', 'topk40_temp08'],
        'checkpoints': {},
    }
    for label, (path, expected_step) in CHECKPOINTS.items():
        print('LOADING', label, path, flush=True)
        state = torch.load(path, map_location='cpu', mmap=True, weights_only=False)
        assert state['step'] == expected_step, (label, state['step'])
        assert state['config']['vocab_size'] == 32000
        schedule = state.get('labs_pqh_schedule')
        assert isinstance(schedule, dict)
        expected = {
            'threshold_mix': 1.0, 'scale_strength': 0.10,
            'soft_fraction': 0.0, 'temperature': 0.05,
        }
        for key, value in expected.items():
            assert schedule.get(key) == value, (label, key, schedule.get(key))
        cfg = Config(**state['config'])
        with torch.device('meta'):
            model = SutradharBitNet(cfg)
        model.load_state_dict(state['model'], strict=True, assign=True)
        model = model.to('cuda').eval()
        modules = configure_labs_pqh(model, **expected)
        assert modules == 64, (label, modules)
        del state
        gc.collect()
        results = {}
        for index, (name, prompt) in enumerate(PROMPTS.items()):
            results[name] = {}
            for mode in ('greedy', 'topk40_temp08'):
                probe = generate(model, tokenizer, prompt, mode, SEED + index)
                results[name][mode] = probe
                print(
                    'GEN', label, name, mode,
                    'tokens', probe['generated_tokens'],
                    'EOS', probe['ended_with_eos'],
                    'first_eos_prob', probe['first_step_eos_probability'],
                    'text', repr(probe['continuation']), flush=True,
                )
        report['checkpoints'][label] = {
            'step': expected_step,
            'path': str(path),
            'prompts': results,
        }
        del model, cfg
        gc.collect()
        torch.cuda.empty_cache()
        print('CHECKPOINT_COMPLETE', label, flush=True)
    DEST.parent.mkdir(parents=True, exist_ok=True)
    tmp = DEST.with_suffix('.json.tmp')
    with tmp.open('x', encoding='utf-8') as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    os.replace(tmp, DEST)
    print('REPORT', DEST, flush=True)
    print('SUTRADHAR_122_EOS_PROBE_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
