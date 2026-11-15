#!/usr/bin/env python3
"""Stream all known SUTRADHAR prepared sources, optionally massive raw sources.

Produces resumable document-sharded uint16 token IDs, uint64 record indices,
per-source exact whitespace-word fertility, never modifies the source files.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

ROOT = Path('/workspace/SUTRADHAR_1B_A100_PHASE1')
RAW = Path('/workspace/Capstone/teacher_poc/data/raw')
TOK_DIR = ROOT / 'tokenizer/sutradhar_hf'
OUT = ROOT / 'packed/sutradhar_all_tokenized_v2'
SHARD_RECORDS = 25000


def source(name, lang, split, path, fmt='jsonl', field='text', where=None):
    return dict(name=name, lang=lang, split=split, path=Path(path),
                fmt=fmt, field=field, where=where)


def prepared_sources():
    d = ROOT / 'data'
    specs = []
    for split, fname in [('train', 'balanced_ablation_train.jsonl'),
                         ('heldout', 'balanced_ablation_heldout.jsonl')]:
        for lang in ('hi', 'pa'):
            specs.append(source(f'original_{lang}_{split}', lang, split,
                                d / fname, where=lang))
    choices = [
        ('hindi_longform_v2', 'hi', d / 'hindi_longform_v2'),
        ('punjabi_longform_v2', 'pa', d / 'punjabi_longform_v2'),
        ('english_longform_v2', 'en', d / 'english_longform_v2'),
        ('hinglish_v2', 'hinglish', d / 'hinglish_v2'),
        ('english_pilot_v1', 'en', d / 'english_pilot_v1'),
        ('hinglish_pilot_v1', 'hinglish', d / 'hindenglish_pilot_v1'),
    ]
    for name, lang, base in choices:
        for split in ('train', 'validation'):
            specs.append(source(f'{name}_{split}', lang, split,
                                base / f'{split}.jsonl'))
    return specs


def raw_sources():
    specs = []
    ic = RAW / 'ai4bharat__IndicCorpV2/data'
    for name in ('hi-1', 'hi-2', 'hi-3', 'pa'):
        lang = 'pa' if name == 'pa' else 'hi'
        specs.append(source('raw_indiccorp_' + name.replace('-', '_'),
                            lang, 'unsplit', ic / f'{name}.txt', fmt='lines'))

    sg = RAW / 'ai4bharat__sangraha_verified_pan/verified/pan'
    for path in sorted(sg.glob('data-*.parquet')):
        specs.append(source('raw_sangraha_pan_' + path.stem.replace('-', '_'),
                            'pa', 'unsplit', path, fmt='parquet'))

    wp = RAW / 'wikimedia__wikipedia/20231101.en'
    for path in sorted(wp.glob('*.parquet')):
        specs.append(source('raw_wikipedia_en_' + path.stem,
                            'en', 'unsplit', path, fmt='parquet'))

    hc = RAW / 'hingcorpus/extracted'
    for split, filename in [('train', 'concatenated_train_final_shuffled.txt'),
                            ('validation', 'concatenated_validation.txt')]:
        specs.append(source('raw_hingcorpus_' + split, 'hinglish', split,
                            hc / filename, fmt='lines'))

    cm = RAW / 'ai4bharat__IndicCMix'
    for lang in ('hi', 'pa'):
        for variant in ('native_script_codemixed', 'full_native_script',
                        'romanized_casual'):
            specs.append(source(f'raw_indiccmix_{lang}_{variant}', lang,
                                'unsplit', cm / (lang + '.parquet'),
                                fmt='parquet', field=variant))
    return specs


def iter_texts(spec):
    p = spec['path']
    if spec['fmt'] == 'lines':
        with p.open('r', encoding='utf-8', errors='replace') as f:
            for line in f:
                yield line.rstrip('\n')
    elif spec['fmt'] == 'jsonl':
        with p.open('r', encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                if spec['where'] and obj.get('lang') != spec['where']:
                    continue
                yield obj.get(spec['field'])
    elif spec['fmt'] == 'parquet':
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(p)
        assert spec['field'] in pf.schema_arrow.names, (p, spec['field'])
        for batch in pf.iter_batches(batch_size=128, columns=[spec['field']]):
            for text in batch.column(0).to_pylist():
                yield text
    else:
        raise ValueError(spec['fmt'])


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, value):
    tmp = path.with_name(path.name + '.partial')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(value, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def run_source(spec, tokenizer, tokenizer_hash):
    folder = OUT / spec['name']
    folder.mkdir(parents=True, exist_ok=True)
    st = spec['path'].stat()
    signature = {
        'name': spec['name'], 'language': spec['lang'],
        'split': spec['split'], 'source_path': str(spec['path']),
        'source_bytes': st.st_size, 'source_mtime_ns': st.st_mtime_ns,
        'source_format': spec['fmt'], 'field': spec['field'],
        'where_lang': spec['where'], 'tokenizer_sha256': tokenizer_hash,
        'tokenizer_size': len(tokenizer), 'eos_id': tokenizer.eos_token_id,
        'special_tokens_in_fertility': False,
        'word_count_definition': 'Python whitespace split',
        'shard_records': SHARD_RECORDS,
    }
    signature_path = folder / 'source_info.json'
    if signature_path.exists():
        old = json.loads(signature_path.read_text(encoding='utf-8'))
        if old != signature:
            raise RuntimeError(f'SOURCE/TOKENIZER CHANGED: {folder}; refusing to mix data')
    else:
        if any(folder.iterdir()):
            raise RuntimeError(f'Untracked output already exists: {folder}')
        atomic_json(signature_path, signature)

    # Existing committed shards are reused. In-progress .partial files are not.
    summaries = sorted(folder.glob('shard_*.json'))
    for expected, path in enumerate(summaries):
        if path.name != f'shard_{expected:06d}.json':
            raise RuntimeError('Gap in completed shards: ' + str(folder))
    totals = dict(documents=0, words=0, text_tokens=0, token_positions=0)
    for meta_path in summaries:
        meta = json.loads(meta_path.read_text())
        ids_out = folder / meta['ids_file']
        idx_out = folder / meta['index_file']
        if (not ids_out.exists() or not idx_out.exists() or
                ids_out.stat().st_size != meta['token_positions'] * 2 or
                idx_out.stat().st_size != meta['documents'] * 24):
            raise RuntimeError('Incomplete committed shard: ' + str(meta_path))
        for key in totals:
            totals[key] += meta[key]

    if (folder / 'summary.json').exists():
        summary = json.loads((folder / 'summary.json').read_text())
        for key in totals:
            if summary.get(key) != totals[key]:
                raise RuntimeError('Summary and shard totals disagree: ' + str(folder))
        print('SOURCE_ALREADY_COMPLETE', spec['name'], flush=True)
        return summary

    skip_left = totals['documents']
    shard_number = len(summaries)
    shard_docs = words = text_tokens = token_positions = 0
    ids_file = idx_file = None

    def open_shard():
        nonlocal ids_file, idx_file
        base = f'shard_{shard_number:06d}'
        ids_file = (folder / (base + '.tokens.u16.partial')).open('wb')
        idx_file = (folder / (base + '.index.u64.partial')).open('wb')

    def finalize_shard():
        nonlocal ids_file, idx_file
        for f in (ids_file, idx_file):
            f.flush()
            os.fsync(f.fileno())
            f.close()
        base = f'shard_{shard_number:06d}'
        ids_out = folder / (base + '.tokens.u16')
        idx_out = folder / (base + '.index.u64')
        os.replace(folder / (base + '.tokens.u16.partial'), ids_out)
        os.replace(folder / (base + '.index.u64.partial'), idx_out)
        assert ids_out.stat().st_size == token_positions * 2
        assert idx_out.stat().st_size == shard_docs * 24
        meta = {'documents': shard_docs, 'words': words,
                'text_tokens': text_tokens, 'token_positions': token_positions,
                'fertility': text_tokens / words,
                'ids_file': ids_out.name, 'index_file': idx_out.name}
        atomic_json(folder / (base + '.json'), meta)
        for key in totals:
            totals[key] += meta[key]
        ids_file = idx_file = None
        print('SHARD_COMPLETE', spec['name'], shard_number,
              'documents', shard_docs, 'fertility', round(meta['fertility'], 6),
              flush=True)

    for text in iter_texts(spec):
        if not isinstance(text, str) or not text.strip():
            continue
        nwords = len(text.split())
        if not nwords:
            continue
        if skip_left:
            skip_left -= 1
            continue
        if ids_file is None:
            open_shard()
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        if not token_ids:
            raise RuntimeError('Unexpected empty encoding from nonempty text')
        if min(token_ids) < 0 or max(token_ids) >= 32000:
            raise RuntimeError('Tokenizer emitted invalid ID')
        saved = np.asarray(token_ids + [tokenizer.eos_token_id], dtype='<u2')
        saved.tofile(ids_file)
        np.asarray((token_positions, len(saved), nwords), dtype='<u8').tofile(idx_file)
        shard_docs += 1
        words += nwords
        text_tokens += len(token_ids)
        token_positions += len(saved)
        if shard_docs == SHARD_RECORDS:
            finalize_shard()
            shard_number += 1
            shard_docs = words = text_tokens = token_positions = 0

    if skip_left:
        raise RuntimeError('Source ended before previously committed records')
    if shard_docs:
        finalize_shard()
    if not totals['documents']:
        print('EMPTY_SOURCE', spec['name'], flush=True)
        return None
    summary = {**signature, **totals,
               'fertility': totals['text_tokens'] / totals['words'],
               'status': 'tokenized_not_quality_approved'}
    atomic_json(folder / 'summary.json', summary)
    print('FERTILITY_RESULT', spec['name'], round(summary['fertility'], 6),
          'documents', totals['documents'], flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scope', choices=['prepared', 'raw', 'all'],
                    default='prepared')
    ap.add_argument('--only', help='name of one dataset for focused run')
    args = ap.parse_args()
    assert (TOK_DIR / 'tokenizer.json').is_file()
    tok = AutoTokenizer.from_pretrained(str(TOK_DIR), local_files_only=True,
                                        use_fast=True)
    assert len(tok) == 32000 and tok.eos_token_id == 1
    fingerprint = digest(TOK_DIR / 'tokenizer.json')
    specs = ([] if args.scope == 'raw' else prepared_sources())
    if args.scope != 'prepared':
        specs += raw_sources()
    if args.only:
        specs = [s for s in specs if s['name'] == args.only]
        if not specs:
            raise ValueError('Unknown --only dataset name')
    summaries = []
    for spec in specs:
        if not spec['path'].is_file():
            print('SKIP_MISSING', spec['name'], spec['path'], flush=True)
            continue
        print('START', spec['name'], spec['lang'], spec['split'], flush=True)
        value = run_source(spec, tok, fingerprint)
        if value:
            summaries.append(value)
    language_totals = {}
    for item in summaries:
        lang = item['language']
        v = language_totals.setdefault(lang, {'documents': 0, 'words': 0,
                                              'text_tokens': 0})
        for key in ('documents', 'words', 'text_tokens'):
            v[key] += item[key]
    for lang, v in language_totals.items():
        v['fertility'] = round(v['text_tokens'] / v['words'], 6)
    total_words = sum(x['words'] for x in language_totals.values())
    total_tokens = sum(x['text_tokens'] for x in language_totals.values())
    report = {'scope': args.scope, 'dataset_count': len(summaries),
              'language_totals': language_totals,
              'aggregate_fertility': (round(total_tokens / total_words, 6)
                                      if total_words else None),
              'warning': ('Aggregate weights reflect the selected source files, '
                          'which may contain overlapping examples; this is not '
                          'a fixed held-out tokenizer benchmark.'),
              'datasets': [{'name': s['name'], 'language': s['language'],
                            'split': s['split'], 'fertility': round(s['fertility'], 6),
                            'documents': s['documents']} for s in summaries]}
    report_path = OUT / f'fertility_{args.scope}'
    if args.only:
        report_path = OUT / ('fertility_' + args.only)
    report_path = report_path.with_suffix('.json')
    atomic_json(report_path, report)
    print('FERTILITY_REPORT', report_path)
    print(json.dumps(language_totals, indent=2))
    print('COMPLETED_SOURCES', len(summaries))
    print('TOKENIZATION_SCOPE_COMPLETE', args.scope)


if __name__ == '__main__':
    main()
