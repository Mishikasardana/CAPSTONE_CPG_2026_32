#!/usr/bin/env python3
"""Read-only paired evaluation analysis for SUTRADHAR Script 202.

Uses existing per-document scores. Never loads original texts or model weights.
Fail-closed matching: unique document IDs are required for each model.
"""
from collections import Counter
from pathlib import Path
import hashlib
import json
import math
import os
import random
import statistics

os.umask(0o077)
ROOT = Path('/workspace/SUTRADHAR_1B_A100_PHASE1')
SOURCE = ROOT / 'runs/sutradhar_202_qwen_matched_bpb_v1'
PAIRS = SOURCE / 'paired_scores_PRIVATE.json'
REPORT = SOURCE / 'report.json'
OUT = ROOT / 'runs/sutradhar_203_paired_stat_validation_v1'
SEED = 203202
BOOTSTRAPS = 20000
LN2 = math.log(2)


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def normalized_lang(row):
    for key in ('lang', 'language', 'language_code', 'lang_code'):
        if key in row:
            value = str(row[key]).lower().strip()
            if value in ('hi', 'hindi', 'hin'):
                return 'hi'
            if value in ('pa', 'punjabi', 'pan', 'pa-guru', 'pa_in'):
                return 'pa'
    raise ValueError('Missing or unsupported language field')


def stable_id(row):
    # Never report these private identifiers; used only for exact pair alignment.
    for key in (
        'sample_id', 'candidate_id', 'document_id', 'doc_id',
        'row_id', 'source_id', 'source_row_id', 'source_index',
        'candidate_index', 'original_index', 'index', 'id',
        'text_sha256', 'text_hash', 'sha256', 'hash',
    ):
        if key in row and row[key] is not None:
            value = row[key]
            if isinstance(value, (str, int)) and str(value) != '':
                return (key, str(value))
    raise ValueError('Missing stable document ID field')


def looks_like_score_list(node):
    return (isinstance(node, list) and len(node) > 0
            and all(isinstance(r, dict) and
                    'nll_nats' in r and 'utf8_bytes' in r for r in node))


def find_score_lists(node, path=()):
    if looks_like_score_list(node):
        yield (path, node)
    elif isinstance(node, dict):
        for key, value in node.items():
            yield from find_score_lists(value, path + (str(key),))


def label_from_path(path):
    name = '/'.join(path).lower()
    matches = [label for label, names in {
        'sutradhar_v6': ('sutradhar', 'v6'),
        'qwen2_5_1_5b': ('qwen',),
    }.items() if any(n in name for n in names)]
    check(len(matches) == 1, 'Cannot assign score list to exactly one model')
    return matches[0]


def collect(payload):
    discovered = list(find_score_lists(payload))
    check(len(discovered) == 2,
          f'Expected exactly 2 separate model score lists, found {len(discovered)}; '
          f'top-level keys: {list(payload) if isinstance(payload, dict) else "list"}')
    models = {}
    for path, rows in discovered:
        label = label_from_path(path)
        check(label not in models, f'Duplicate model data for {label}')
        models[label] = rows
    check(set(models) == {'sutradhar_v6', 'qwen2_5_1_5b'},
          'Missing one model score list')
    return models


def make_index(rows, label):
    result = {}
    for row in rows:
        doc_id = stable_id(row)
        lang = normalized_lang(row)
        size = row['utf8_bytes']
        nll = row['nll_nats']
        check(type(size) is int and size > 0, f'Invalid byte length in {label}')
        check(isinstance(nll, (int, float)) and not isinstance(nll, bool)
              and math.isfinite(nll) and nll >= 0,
              f'Invalid negative log-likelihood in {label}')
        check(doc_id not in result, f'Duplicate document identifier in {label}')
        result[doc_id] = {'lang': lang, 'bytes': size, 'nll': float(nll)}
    return result


def reconcile(model_rows, reference):
    a = make_index(model_rows['sutradhar_v6'], 'sutradhar_v6')
    b = make_index(model_rows['qwen2_5_1_5b'], 'qwen2_5_1_5b')
    check(len(a) == len(b) == 79, 'Expected 79 rows per model')
    check(set(a) == set(b), 'Model document IDs do not match')
    pairs = {'hi': [], 'pa': []}
    for doc_id in sorted(a):
        left, right = a[doc_id], b[doc_id]
        check(left['lang'] == right['lang'], 'Paired language mismatch')
        check(left['bytes'] == right['bytes'], 'Paired UTF-8 byte mismatch')
        pairs[left['lang']].append((left['bytes'], left['nll'], right['nll']))

    for lang, rows in pairs.items():
        for model, idx in (('sutradhar_v6', 1), ('qwen2_5_1_5b', 2)):
            expected = reference['results'][model][lang]
            nll = math.fsum(r[idx] for r in rows)
            count = sum(r[0] for r in rows)
            check(len(rows) == expected['documents'], 'Document count does not match report')
            check(count == expected['utf8_bytes'], 'Byte count does not match report')
            check(math.isclose(nll, expected['total_nll_nats'], abs_tol=1e-5, rel_tol=1e-10),
                  'NLL does not match Script 202 report')
            actual_bpb = nll / (count * LN2)
            check(math.isclose(actual_bpb, expected['bits_per_utf8_byte'], abs_tol=1e-9),
                  'BPB does not match Script 202 report')
    return pairs


def bpb(rows, idx):
    return math.fsum(r[idx] for r in rows) / (sum(r[0] for r in rows) * LN2)


def percentile(sorted_values, quantile):
    k = (len(sorted_values) - 1) * quantile
    lo = int(math.floor(k))
    hi = int(math.ceil(k))
    return sorted_values[lo] + (k - lo) * (sorted_values[hi] - sorted_values[lo])


def summarize(rows, samples):
    s = bpb(rows, 1)
    q = bpb(rows, 2)
    diffs = []
    relative = []
    for sample in samples:
        sb = bpb(sample, 1)
        qb = bpb(sample, 2)
        diffs.append(sb - qb)
        relative.append(100 * (1 - sb / qb))
    diffs.sort()
    relative.sort()
    wins = sum(s_nll < q_nll for _, s_nll, q_nll in rows)
    losses = sum(s_nll > q_nll for _, s_nll, q_nll in rows)
    ties = len(rows) - wins - losses
    return {
        'documents': len(rows),
        'utf8_bytes': sum(r[0] for r in rows),
        'sutradhar_bpb': s,
        'qwen_bpb': q,
        'delta_bpb_sutradhar_minus_qwen': s - q,
        'delta_bpb_95pct_paired_bootstrap_ci': [percentile(diffs, 0.025), percentile(diffs, 0.975)],
        'relative_bpb_reduction_percent': 100 * (1 - s / q),
        'relative_bpb_reduction_95pct_paired_bootstrap_ci': [percentile(relative, 0.025), percentile(relative, 0.975)],
        'sutradhar_lower_bpb_documents': wins,
        'qwen_lower_bpb_documents': losses,
        'equal_bpb_documents': ties,
    }


def main():
    check(PAIRS.is_file() and REPORT.is_file(), 'Missing Script 202 input files')
    check(not OUT.exists(), 'Script 203 output already exists; refusing overwrite')
    report = json.loads(REPORT.read_text())
    check(report.get('same_exact_texts_for_both_models') is True,
          'Report does not confirm identical original documents')
    check(report.get('excluded_roundtrip_documents') == 0,
          'Report contains round-trip exclusions')
    data = json.loads(PAIRS.read_text())
    try:
        paired = reconcile(collect(data), report)
    except (ValueError, RuntimeError) as exc:
        print('VALIDATION_STOPPED:', str(exc))
        print('SCORE_FILE_TOP_LEVEL_KEYS:', list(data) if isinstance(data, dict) else 'list')
        for path, rows in find_score_lists(data):
            print('FOUND_SCORE_LIST:', '/'.join(path),
                  'ROWS:', len(rows), 'ROW_FIELD_NAMES:', sorted(rows[0]))
        print('No outputs created or existing files changed.')
        raise SystemExit(2)

    rng = random.Random(SEED)
    draws = {'hi': [], 'pa': [], 'combined_stratified': []}
    for _ in range(BOOTSTRAPS):
        group_draws = {}
        for lang in ('hi', 'pa'):
            rows = paired[lang]
            group_draws[lang] = [rows[rng.randrange(len(rows))] for _ in range(len(rows))]
            draws[lang].append(group_draws[lang])
        draws['combined_stratified'].append(group_draws['hi'] + group_draws['pa'])

    summaries = {
        lang: summarize(paired[lang], draws[lang])
        for lang in ('hi', 'pa')
    }
    summaries['combined_stratified'] = summarize(
        paired['hi'] + paired['pa'], draws['combined_stratified'])
    output = {
        'experiment': 'SUTRADHAR_203',
        'source_experiment': report.get('experiment'),
        'paired_score_sha256': sha256(PAIRS),
        'script202_report_sha256': sha256(REPORT),
        'method': 'Document-paired, within-language bootstrap, percentile 95% interval; combined is stratified over languages',
        'bootstrap_replicates': BOOTSTRAPS,
        'random_seed': SEED,
        'metric': 'NLL nats / (UTF-8 bytes * ln 2)',
        'results': summaries,
        'limitations': [
            'These CIs reflect sampling variability over the selected documents, not uncertainty due to model training.',
            'Document-level bootstrap assumes documents are suitable independent resampling units; correlated sources can violate this.',
            'Dataset provenance, train overlap beyond whole-document exact match, and representativeness remain unresolved.',
            'Model size, pretraining, and start-token conventions differ; this is not an architecture-controlled comparison.',
            'Percentile bootstrap is an exploratory uncertainty estimate, not a claim of general model superiority.',
        ],
    }
    OUT.mkdir(mode=0o700, parents=True, exist_ok=False)
    target = OUT / 'report.json'
    target.write_text(json.dumps(output, indent=2, ensure_ascii=False) + '\n')
    os.chmod(target, 0o600)
    print('PAIRED_ALIGNMENT_AND_AGGREGATE_CHECKS PASSED')
    for lang, r in summaries.items():
        print(lang, 'DOCS', r['documents'],
              'SUTRADHAR_BPB', round(r['sutradhar_bpb'], 6),
              'QWEN_BPB', round(r['qwen_bpb'], 6),
              'REDUCTION_PERCENT', round(r['relative_bpb_reduction_percent'], 2),
              'REDUCTION_CI95', [round(x, 2) for x in r['relative_bpb_reduction_95pct_paired_bootstrap_ci']],
              'DOCUMENT_WINS', r['sutradhar_lower_bpb_documents'],
              'LOSSES', r['qwen_lower_bpb_documents'],
              'TIES', r['equal_bpb_documents'])
    print('REPORT', target)
    print('SUTRADHAR_203_PAIRED_STAT_VALIDATION_COMPLETE')


if __name__ == '__main__':
    main()
