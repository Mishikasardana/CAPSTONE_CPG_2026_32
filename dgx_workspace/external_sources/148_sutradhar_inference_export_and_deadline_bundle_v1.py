#!/usr/bin/env python3
"""Export a LOSSLESS, FP32, optimizer-free SUTRADHAR V6 inference checkpoint.

Also produce a compact code/tokenizer/evaluation support bundle and integrity manifest.
Does not train, modify source checkpoints, make rights claims, or imply CPU/8GB readiness.
Run on trusted DGX checkpoint only. Does not need a GPU.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import torch

PROJECT = Path('/workspace/SUTRADHAR_1B_A100_PHASE1')
CKPT_REL = Path('runs/sutradhar_133_v6_provisional_5000step_v1/checkpoint_step_77420.pt')
EVAL_REL = Path('runs/sutradhar_147_deadline_matched_gpu_eval_v1/report.json')
OUT_REL = Path('runs/sutradhar_148_deadline_inference_export_v1')

SOURCES = [
    Path('scripts/sutradhar_bitnet_model_v2.py'),
    Path('scripts/sutradhar_labs_pqh_v1.py'),
    Path('external_sources/147_sutradhar_deadline_matched_gpu_evaluation_v1.py'),
    Path('external_sources/146_sutradhar_ingest_hindi_90_completed_review_v1.py'),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def make_report(report: dict, parameter_count: int, export_size: int) -> str:
    values = report['checkpoints']
    assert set(('v4_72420', 'v6_77420')) <= set(values)
    lines = [
        '# SUTRADHAR 148 — Deadline checkpoint and evaluation handoff',
        '',
        'Generated from the completed Script 147 report, not from invented scores.',
        '',
        '| Language | V4 CE (72,420) | V6 CE (77,420) | Change (lower is better) |',
        '|---|---:|---:|---:|',
    ]
    for lang in ('hi', 'pa', 'hinglish', 'en'):
        a = float(values['v4_72420']['validation'][lang]['mean_ce'])
        b = float(values['v6_77420']['validation'][lang]['mean_ce'])
        lines.append(f'| {lang} | {a:.7f} | {b:.7f} | {b-a:+.7f} |')
    lines += [
        '',
        f'- Inference checkpoint step: **77,420**.',
        f'- Model state tensors contain **{parameter_count:,} elements**, including any buffers.',
        f'- Optimizer-free export size: **{export_size / (1024**3):.3f} GiB**.',
        '- Export preserves original tensor values and dtypes; it does not quantize or alter weights.',
        '- Evaluation contains 24 windows per language and a 12-prompt exploratory generation probe.',
        '- Loss improvements in three languages do not establish conversational coherence.',
        '- Punjabi validation CE worsened slightly; English/Hinglish generation is still weak.',
        '- Existing training-data permissions and privacy limitations remain unresolved.',
        '- A smaller inference-only file does **not** demonstrate sub-8GB runtime memory or optimized CPU generation.',
        '- This file does not contain optimizer states; retain full checkpoint separately to resume training.',
        '- Take an off-DGX backup of the **full** checkpoint, inference checkpoint, tokenizer, model scripts and report.',
        '',
        '## Immediate continuation',
        '',
        '1. Back up the full 77,420 checkpoint and this inference export **off DGX**.',
        '2. Measure CPU RAM, real tokens/s and model correctness before claiming an 8GB deployment.',
        '3. Keep any future training on explicitly authorized, rights/privacy-cleared data.',
        '4. Use measured generation quality and reproducible benchmarks—not CE alone—for final selection.',
        '',
    ]
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, default=PROJECT,
                        help='For local synthetic validation only; default is DGX project root')
    args = parser.parse_args()
    root = args.project.resolve()
    assert Path.cwd().resolve() == root, f'Run from {root}'
    os.umask(0o077)
    ckpt = root / CKPT_REL
    report_path = root / EVAL_REL
    tok = root / 'tokenizer/sutradhar_hf'
    out = root / OUT_REL
    tmp = out.with_name(out.name + f'.incomplete_{os.getpid()}')
    assert ckpt.is_file() and report_path.is_file(), 'Checkpoint or completed Script 147 report missing'
    assert tok.joinpath('tokenizer.json').is_file(), 'Tokenizer snapshot missing'
    assert not out.exists() and not tmp.exists(), 'Output already exists; refusing overwrite'
    report = json.loads(report_path.read_text(encoding='utf-8'))
    assert 'v6_77420' in report['checkpoints']
    assert all(p.is_file() for p in (root / p for p in SOURCES)), 'Required source code missing'
    assert 'v6_minus_v4_validation_ce' in report, 'Incomplete Script 147 report'

    tmp.mkdir(parents=True, exist_ok=False)
    print('READ_ONLY_SOURCES', True, flush=True)
    print('LOADING_FULL_CHECKPOINT_MMAP', ckpt, flush=True)
    source = torch.load(ckpt, map_location='cpu', mmap=True, weights_only=False)
    assert int(source['step']) == 77420
    assert isinstance(source['config'], dict) and source['config']['vocab_size'] == 32000
    assert isinstance(source['labs_pqh_schedule'], dict)
    model = source['model']
    assert isinstance(model, dict) and model
    assert all(isinstance(v, torch.Tensor) and v.device.type == 'cpu' for v in model.values())
    num_tensors = len(model)
    param_count = sum(v.numel() for v in model.values())
    bytes_model = sum(v.numel() * v.element_size() for v in model.values())
    print('MODEL_STATE_TENSORS', len(model), 'ELEMENTS', param_count,
          'RAW_TENSOR_BYTES', bytes_model, flush=True)
    export = {
        'format': 'SUTRADHAR_FP32_INFERENCE_ONLY_V1',
        'step': int(source['step']),
        'model': model,
        'config': source['config'],
        'labs_pqh_schedule': source['labs_pqh_schedule'],
        'source_checkpoint': CKPT_REL.as_posix(),
        'limitations': 'No optimizer state; no CPU speed, RAM, or linguistic quality guarantee',
    }
    saved = tmp / 'checkpoint_step_77420_inference_only.pt'
    print('WRITING_INFERENCE_CHECKPOINT', saved, flush=True)
    torch.save(export, saved)
    assert saved.stat().st_size >= bytes_model, 'Unexpectedly small export'
    print('SAVED_INFERENCE_BYTES', saved.stat().st_size, flush=True)
    del export, source, model

    (tmp / 'SUMMARY.md').write_text(make_report(report, param_count, saved.stat().st_size), encoding='utf-8')
    small = tmp / 'reproducibility_support_bundle.zip'
    with zipfile.ZipFile(small, mode='x', compression=zipfile.ZIP_DEFLATED) as z:
        z.write(report_path, arcname=EVAL_REL.as_posix())
        for rel in SOURCES:
            z.write(root / rel, arcname=rel.as_posix())
        for p in sorted(tok.rglob('*')):
            if p.is_file():
                assert not p.is_symlink(), f'Symlink in tokenizer snapshot: {p}'
                z.write(p, arcname=str(p.relative_to(root)))
    manifest = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'python': platform.python_version(),
        'torch': torch.__version__,
        'checkpoint_step': 77420,
        'source_checkpoint_path': str(ckpt),
        'source_checkpoint_bytes': ckpt.stat().st_size,
        'source_checkpoint_sha256': None,
        'full_checkpoint_sha256_note': 'Not calculated here to avoid an extra 12GB NFS read; hash when creating off-DGX backup',
        'inference_checkpoint_file': saved.name,
        'inference_checkpoint_bytes': saved.stat().st_size,
        'inference_checkpoint_sha256': sha256(saved),
        'model_state_tensors': num_tensors,
        'model_state_elements': param_count,
        'model_state_raw_tensor_bytes': bytes_model,
        'evaluation_report_sha256': sha256(report_path),
        'support_bundle_sha256': sha256(small),
        'training_approved': False,
        'cpu_8gb_verified': False,
    }
    (tmp / 'MANIFEST.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    assert not out.exists()
    tmp.rename(out)
    print('INFERENCE_EXPORT', out / saved.name, flush=True)
    print('REPRODUCIBILITY_BUNDLE', out / small.name, flush=True)
    print('SOURCE_CHECKPOINT_UNCHANGED', True, flush=True)
    print('TRAINING_APPROVED', False, flush=True)
    print('CPU_8GB_VERIFIED', False, flush=True)
    print('SUTRADHAR_148_DEADLINE_INFERENCE_EXPORT_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
