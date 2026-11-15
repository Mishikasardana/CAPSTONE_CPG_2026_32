#!/usr/bin/env python3
"""SUTRADHAR 120 -- read-only comparison of matched v3/v4 100-step pilots."""
import argparse
import json
import math
from pathlib import Path

ROOT = Path('/workspace/SUTRADHAR_1B_A100_PHASE1')
ARMS = ('v3_control', 'v4_experimental')
LANGS = ('hi', 'pa', 'en', 'hinglish')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, default=ROOT)
    args = ap.parse_args()
    root = args.root.resolve()
    runs = {}
    for arm in ARMS:
        folder = root / f'runs/sutradhar_119_{arm}_100step_v1'
        progress = folder / 'progress.json'
        generation = folder / 'generation_step_72420.json'
        if not progress.is_file() or not generation.is_file():
            raise FileNotFoundError(f'Incomplete arm {arm}: need {progress} AND {generation}')
        p = json.loads(progress.read_text())
        g = json.loads(generation.read_text())
        if p['step'] != 72420 or not p['accepted'] or g['step'] != 72420:
            raise ValueError(f'Incomplete or regression-rejected arm {arm}')
        if p['tokens_per_update'] != 1024 or p['eval_every_steps'] != 50:
            raise ValueError('Nonmatched training setup')
        runs[arm] = (p, g)
    a, b = runs['v3_control'][0], runs['v4_experimental'][0]
    if any(not math.isclose(a['baseline_ce'][l], b['baseline_ce'][l], abs_tol=1e-7)
           for l in LANGS):
        raise ValueError('Baselines not identical; not a matched comparison')
    values = {}
    for lang in LANGS:
        values[lang] = {
            'baseline_ce': a['baseline_ce'][lang],
            'v3_control_ce': a['current_ce'][lang],
            'v4_experimental_ce': b['current_ce'][lang],
            'v4_minus_v3': b['current_ce'][lang] - a['current_ce'][lang],
        }
    report = {
        'status': 'EXPLORATORY_100STEP_PILOT_NOT_RELEASE_APPROVAL',
        'source_checkpoint': str(root / 'runs/sutradhar_original_tok_v3_long_5000step_v1/checkpoint_step_72320.pt'),
        'training_steps_per_arm': 100,
        'language_metrics': values,
        'limitations': [
            'Small adaptation and validation windows; CE differences may be noisy',
            'Both arms start from a checkpoint already trained on previous Corpus v3',
            'Greedy generations are illustrative, not blinded quality ratings',
            'Corpus v4 still lacks complete linguistic/privacy/rights QA',
        ],
        'generations': {arm: runs[arm][1]['generations'] for arm in ARMS},
    }
    outdir = root / 'runs/sutradhar_120_compare_v3_v4_100step_v1'
    if outdir.exists():
        raise FileExistsError(f'Comparison report exists; inspect before replacing: {outdir}')
    outdir.mkdir(parents=True)
    outfile = outdir / 'report.json'
    outfile.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print('LANG       BASELINE    V3_CE       V4_CE       V4_MINUS_V3')
    for lang, d in values.items():
        print(f"{lang:10s} {d['baseline_ce']:.6f}   {d['v3_control_ce']:.6f}   {d['v4_experimental_ce']:.6f}   {d['v4_minus_v3']:+.6f}")
    for arm in ARMS:
        print('\nGENERATIONS', arm)
        for language, d in runs[arm][1]['generations'].items():
            print(language, repr(d['prompt']), '=>', repr(d['continuation']))
    print('REPORT', outfile)
    print('SUTRADHAR_120_MATCHED_COMPARISON_COMPLETE')

if __name__ == '__main__':
    main()
