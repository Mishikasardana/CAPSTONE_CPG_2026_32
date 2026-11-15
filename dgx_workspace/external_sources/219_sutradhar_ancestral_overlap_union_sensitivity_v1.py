#!/usr/bin/env python3
"""SUTRADHAR 219: conservative score-only sensitivity to historical cache overlaps.

Uses Scripts 202, 208, 209, 212, 215, and 218. Removes the UNION of documents
flagged by any exact 16/32-token or full-document match in the original 1B
cache, plus the one Script208 raw-text 96-character excerpt flag.

This is an exploratory, post-hoc sensitivity analysis, NOT a proof of data
independence. All existing reports, caches, checkpoint weights remain untouched.
No training, raw text extraction, GPU, or third-party packages required.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import random

os.umask(0o077)
ROOT = Path(__file__).resolve().parents[1]
P202 = ROOT / 'runs/sutradhar_202_qwen_matched_bpb_v1/paired_scores_PRIVATE.json'
R202 = ROOT / 'runs/sutradhar_202_qwen_matched_bpb_v1/report.json'
R203 = ROOT / 'runs/sutradhar_203_paired_stat_validation_v1/report.json'
R208 = ROOT / 'runs/sutradhar_208_selected_source_overlap_v1/report_PRIVATE.json'
R209 = ROOT / 'runs/sutradhar_209_flagged_passage_sensitivity_v1/report_PRIVATE.json'
R212 = ROOT / 'runs/sutradhar_212_ancestral_cache_token_screen_v2/report_PRIVATE.json'
R215 = ROOT / 'runs/sutradhar_215_v2_ancestral_cache_token_screen_v1/report_PRIVATE.json'
R218 = ROOT / 'runs/sutradhar_218_original_1b_cache_token_screen_v1/report_PRIVATE.json'
OUT = ROOT / 'runs/sutradhar_219_ancestral_overlap_union_sensitivity_v1'
B = 20000
SEED = 2192026
LN2 = math.log(2)


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def load(path):
    require(path.is_file(), f'MISSING_REQUIRED_INPUT {path}')
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def scores_index(rows, label):
    require(isinstance(rows, list) and len(rows) == 79, f'WRONG_SCORE_COUNT {label}')
    out = {}
    for r in rows:
        require(isinstance(r, dict), f'BAD_SCORE_RECORD {label}')
        sid = r.get('sample_id')
        require(isinstance(sid, str) and len(sid) == 64 and all(c in '0123456789abcdef' for c in sid),
                f'INVALID_SCORE_ID {label}')
        require(sid not in out, f'DUPLICATE_SCORE_ID {label}')
        lang, byt, nll = r.get('language'), r.get('utf8_bytes'), r.get('nll_nats')
        require(lang in ('hi', 'pa'), f'WRONG_SCORE_LANGUAGE {label}')
        require(type(byt) is int and byt > 0, f'WRONG_SCORE_BYTES {label}')
        require(type(nll) in (int, float) and math.isfinite(nll) and nll >= 0,
                f'INVALID_SCORE_NLL {label}')
        require(type(r.get('model_tokens')) is int and r['model_tokens'] > 0,
                f'INVALID_SCORE_TOKEN_COUNT {label}')
        out[sid] = (lang, byt, float(nll))
    return out


def paired_rows(scores, ref):
    require(isinstance(scores, dict) and set(scores) == {'sutradhar', 'qwen', 'roundtrip_excluded'},
            'SCRIPT202_SCORE_LAYOUT_CHANGED')
    require(scores['roundtrip_excluded'] == [], 'ROUNDTRIP_EXCLUSIONS_PRESENT')
    a = scores_index(scores['sutradhar'], 'sutradhar')
    b = scores_index(scores['qwen'], 'qwen')
    require(set(a) == set(b), 'MISMATCHED_SCORE_IDS')
    out = []
    for sid in sorted(a):
        lang, byt, snll = a[sid]
        qlang, qbyt, qnll = b[sid]
        require(lang == qlang and byt == qbyt, 'MISMATCHED_SCORE_LANGUAGE_OR_BYTES')
        out.append((lang, sid, byt, snll, qnll))
    require(len(out) == 79 and sum(r[0] == 'hi' for r in out) == 35 and
            sum(r[0] == 'pa' for r in out) == 44, 'WRONG_SCORE_LANGUAGE_COUNTS')
    require(ref.get('same_exact_texts_for_both_models') is True and
            ref.get('excluded_roundtrip_documents') == 0, 'SCRIPT202_TEXT_ALIGNMENT_INVALID')
    for lang in ('hi', 'pa'):
        group = [r for r in out if r[0] == lang]
        for model, nllidx in [('sutradhar_v6', 3), ('qwen2_5_1_5b', 4)]:
            expected = ref['results'][model][lang]
            total = math.fsum(r[nllidx] for r in group)
            nbytes = sum(r[2] for r in group)
            require(len(group) == expected['documents'], 'SOURCE_DOCUMENT_COUNT_CHANGED')
            require(nbytes == expected['utf8_bytes'], 'SOURCE_BYTE_COUNT_CHANGED')
            require(math.isclose(total, expected['total_nll_nats'], rel_tol=1e-10, abs_tol=1e-5),
                    'SOURCE_NLL_CHANGED')
            require(math.isclose(total / (nbytes * LN2), expected['bits_per_utf8_byte'],
                                 abs_tol=1e-9), 'SOURCE_BPB_CHANGED')
    return out


def bpb(rows, idx):
    require(len(rows) > 0, 'EMPTY_METRIC_SUBSET')
    return math.fsum(r[idx] for r in rows) / (sum(r[2] for r in rows) * LN2)


def percentile(values, q):
    z = (len(values) - 1) * q
    lo, hi = math.floor(z), math.ceil(z)
    return values[lo] + (z-lo) * (values[hi] - values[lo])


def summary(group, rng, replicates=B):
    require(len(group) > 0, 'EMPTY_ANALYSIS_GROUP')
    s, q = bpb(group, 3), bpb(group, 4)
    require(q > 0, 'QWEN_BPB_NONPOSITIVE')
    bylang = [[r for r in group if r[0] == l] for l in ('hi', 'pa')]
    reduction_samples = []
    delta_samples = []
    for _ in range(replicates):
        draw = []
        for rows in bylang:
            if rows:
                draw.extend(rows[rng.randrange(len(rows))] for _ in range(len(rows)))
        ss, qq = bpb(draw, 3), bpb(draw, 4)
        require(qq > 0, 'BOOTSTRAP_QWEN_BPB_NONPOSITIVE')
        reduction_samples.append(100 * (1 - ss / qq))
        delta_samples.append(ss - qq)
    reduction_samples.sort()
    delta_samples.sort()
    wins = sum(r[3] < r[4] for r in group)
    losses = sum(r[3] > r[4] for r in group)
    return {
        'documents': len(group),
        'language_counts': {l: sum(r[0] == l for r in group) for l in ('hi', 'pa')},
        'utf8_bytes': sum(r[2] for r in group),
        'sutradhar_bpb': s,
        'qwen_bpb': q,
        'relative_reduction_percent': 100 * (1 - s / q),
        'relative_reduction_95pct_paired_bootstrap_ci':
            [percentile(reduction_samples, .025), percentile(reduction_samples, .975)],
        'delta_bpb_sutradhar_minus_qwen': s - q,
        'delta_bpb_95pct_paired_bootstrap_ci':
            [percentile(delta_samples, .025), percentile(delta_samples, .975)],
        'sutradhar_document_wins': wins,
        'qwen_document_wins': losses,
        'ties': len(group) - wins - losses,
    }


def find_flags(report, all_ids):
    require(report.get('experiment') == 'SUTRADHAR_218_ORIGINAL_1B_PACKED',
            'WRONG_SCRIPT218_REPORT')
    require(report.get('same_eval_documents_as_script202') is True,
            'SCRIPT218_ALIGNMENT_NOT_CONFIRMED')
    require(report.get('evidence_of_lineage', {}).get('cache_bytes_at_historical_training_time_proven') is False,
            'SCRIPT218_HISTORICAL_ATTESTATION_STATUS_CHANGED')
    entries = report.get('per_document_PRIVATE')
    require(isinstance(entries, list) and len(entries) == 79, 'SCRIPT218_DOCUMENT_LIST_CHANGED')
    by_sid = {}
    flag16, flag32, fullflag = set(), set(), set()
    for row in entries:
        require(isinstance(row, dict), 'BAD_SCRIPT218_PER_DOCUMENT_ROW')
        sid = row.get('sample_id')
        require(sid in all_ids and sid not in by_sid, 'SCRIPT218_DOCUMENT_ID_MISMATCH')
        require(row.get('language') in ('hi', 'pa') and row['language'] == all_ids[sid][0],
                'SCRIPT218_DOCUMENT_LANGUAGE_MISMATCH')
        require(type(row.get('hit_16')) is bool and type(row.get('hit_32')) is bool,
                'SCRIPT218_TOKEN_FLAG_INVALID')
        fd = row.get('full_doc')
        require(isinstance(fd, dict) and type(fd.get('found')) is bool,
                'SCRIPT218_FULL_DOC_FLAG_INVALID')
        if row['hit_16']:
            flag16.add(sid)
        if row['hit_32']:
            flag32.add(sid)
        if fd['found']:
            fullflag.add(sid)
        by_sid[sid] = row
    require(set(by_sid) == set(all_ids), 'SCRIPT218_NOT_SAME_79_SCORED_DOCUMENTS')
    counts = report.get('by_language', {})
    for lang, expected in [('hi', 35), ('pa', 44)]:
        d = [by_sid[sid] for sid in by_sid if by_sid[sid]['language'] == lang]
        require(len(d) == expected and counts[lang]['documents'] == expected,
                'SCRIPT218_LANGUAGE_COUNT_MISMATCH')
        require(sum(r['hit_16'] for r in d) == counts[lang]['hit_16_docs'], 'SCRIPT218_16_COUNT_MISMATCH')
        require(sum(r['hit_32'] for r in d) == counts[lang]['hit_32_docs'], 'SCRIPT218_32_COUNT_MISMATCH')
        require(sum(r['full_doc']['found'] for r in d) == counts[lang]['full_doc_hits'],
                'SCRIPT218_FULL_COUNT_MISMATCH')
    require(len(flag16 & {sid for sid in all_ids if all_ids[sid][0] == 'hi'}) == 1 and
            len(flag16 & {sid for sid in all_ids if all_ids[sid][0] == 'pa'}) == 2 and
            len(flag32 & {sid for sid in all_ids if all_ids[sid][0] == 'pa'}) == 1 and
            len(fullflag & {sid for sid in all_ids if all_ids[sid][0] == 'pa'}) == 1,
            'SCRIPT218_COUNTS_DIFFER_FROM_OBSERVED_LOG')
    require(not (flag32 - flag16), '32_TOKEN_MATCH_WITHOUT_16_TOKEN_MATCH')
    return flag16, flag32, fullflag


def main():
    require(not OUT.exists(), f'REFUSE_OVERWRITE {OUT}')
    paths = [P202, R202, R203, R208, R209, R212, R215, R218]
    for p in paths:
        require(p.is_file(), f'MISSING_INPUT {p}')
    r202, r203, r208, r209, r212, r215, r218, scores = (
        load(p) for p in [R202, R203, R208, R209, R212, R215, R218, P202]
    )
    require(r203.get('paired_score_sha256') == sha(P202) and
            r203.get('script202_report_sha256') == sha(R202),
            'SCRIPT203_HASH_LINEAGE_CHANGED')
    require(r209.get('experiment') == 'SUTRADHAR_209', 'WRONG_SCRIPT209_REPORT')
    require(r209.get('input_sha256', {}).get('script202_scores') == sha(P202) and
            r209.get('input_sha256', {}).get('script208_private_report') == sha(R208),
            'SCRIPT209_INPUT_LINEAGE_CHANGED')
    require(r208.get('experiment') == 'SUTRADHAR_208' and
            r208.get('selected_documents') == {'all':79,'hi':35,'pa':44},
            'SCRIPT208_INPUT_LAYOUT_CHANGED')
    require(r212.get('experiment') == 'SUTRADHAR_212_V2' and
            r215.get('experiment') == 'SUTRADHAR_215',
            'PRIOR_CACHE_AUDIT_REPORT_MISMATCH')
    require(r218.get('prior_verified', {}).get('prior_212_report_sha256') == sha(R212) and
            r218.get('prior_verified', {}).get('prior_215_report_sha256') == sha(R215),
            'SCRIPT218_PRIOR_AUDIT_BINDING_CHANGED')
    require(r218.get('candidate_sha256') == r212.get('input_candidate_sha256'),
            'EVAL_CANDIDATE_HASH_CHANGED')
    rows = paired_rows(scores, r202)
    all_ids = {r[1]: (r[0], r[2]) for r in rows}
    flag16, flag32, fullflag = find_flags(r218, all_ids)
    raw_flag = r208.get('raw_train_reference_union_excerpt_selected_ids')
    require(isinstance(raw_flag, list) and len(raw_flag) == 1 and set(raw_flag) <= set(all_ids),
            'SCRIPT208_RAW_FLAG_UNEXPECTED')
    raw_flag = set(raw_flag)
    require(r209['results']['exclude_one_excerpt_flag_78']['combined_stratified']['documents'] == 78,
            'SCRIPT209_PRIOR_78_DOC_SENSITIVITY_MISSING')
    def filtered(excluded):
        return [r for r in rows if r[1] not in excluded]
    prior78 = filtered(raw_flag)
    require(math.isclose(bpb(prior78,3),r209['results']['exclude_one_excerpt_flag_78']['combined_stratified']['sutradhar_bpb'],abs_tol=1e-10) and
            math.isclose(bpb(prior78,4),r209['results']['exclude_one_excerpt_flag_78']['combined_stratified']['qwen_bpb'],abs_tol=1e-10),
            'SCRIPT209_PRIOR_78_DOC_BPB_RECONCILIATION_FAILED')
    historical = flag16 | flag32 | fullflag
    all_flags = historical | raw_flag
    subsets = {
        'all_79': rows,
        'exclude_original_cache_full_doc': filtered(fullflag),
        'exclude_original_cache_any_16_32_or_full': filtered(historical),
        'exclude_original_cache_plus_raw_excerpt_union': filtered(all_flags),
    }
    require(all(subsets.values()), 'NO_DOCUMENTS_LEFT_IN_SENSITIVITY_SUBSET')
    rng = random.Random(SEED)
    stats = {}
    for label, subset in subsets.items():
        stats[label] = {}
        for lang in ('hi', 'pa'):
            group = [r for r in subset if r[0] == lang]
            require(group, f'EMPTY_LANGUAGE_SUBSET {label}/{lang}')
            stats[label][lang] = summary(group, rng)
        stats[label]['combined_stratified'] = summary(subset, rng)
    flag_summary = {
        'original_cache_hit16': len(flag16),
        'original_cache_hit32': len(flag32),
        'original_cache_full_doc': len(fullflag),
        'any_original_cache_token_or_full': len(historical),
        'raw_96char_excerpt': len(raw_flag),
        'intersection_cache_and_raw': len(historical & raw_flag),
        'total_union_excluded': len(all_flags),
        'union_by_language': {lang: sum(all_ids[sid][0] == lang for sid in all_flags)
                              for lang in ('hi','pa')},
        'full_doc_overlap_with_raw_excerpt': len(fullflag & raw_flag),
        'cache_16_overlap_with_raw_excerpt': len(flag16 & raw_flag),
    }
    private = [
        {'sample_id': sid, 'language': all_ids[sid][0],
         'cache_hit16': sid in flag16, 'cache_hit32': sid in flag32,
         'cache_full_doc': sid in fullflag, 'raw_96char_excerpt': sid in raw_flag}
        for sid in sorted(all_flags)
    ]
    report = {
        'experiment': 'SUTRADHAR_219',
        'created_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'purpose':'Post-hoc, conservative sensitivity analysis of matched BPB using historical cache and raw-text overlap flags',
        'input_sha256': {str(p.relative_to(ROOT)): sha(p) for p in paths},
        'bootstrap_replicates':B,
        'bootstrap_seed':SEED,
        'bootstrap_method':'Document-paired percentile bootstrap; stratified-by-language combined resampling',
        'flag_counts':flag_summary,
        'flagged_documents_PRIVATE':private,
        'results': stats,
        'limitations': [
            'Exploratory, post-hoc exclusions; not an independently established clean test set.',
            'Original packed cache has no contemporaneous training-time cache fingerprint; cache contents are current observed bytes.',
            'Cache match does not establish optimizer actually saw matched span; false-positive boilerplate may exist.',
            'Exact within-row 16/32-token and full-document screening omits shorter, cross-row, different-tokenization and semantic overlaps.',
            'Raw-text screening used only two 96-character anchors per selected document.',
            'Source rights, privacy and original tokenizer-training lineage remain unresolved.',
            'Comparing two different model sizes, training regimes, tokenizers and document-start conventions is an exploratory external baseline, not causal evidence.',
            'Removing flags after viewing results is sensitivity analysis, not preregistered independent evaluation.',
        ],
        'no_raw_document_text_loaded': True,
        'no_model_inference_or_training': True,
    }
    OUT.mkdir(mode=0o700, parents=True, exist_ok=False)
    report_path = OUT/'report_PRIVATE.json'
    with report_path.open('x', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write('\n')
    os.chmod(report_path, 0o600)
    print('SCRIPT219_SOURCE_ALIGNMENT_AND_209_RECONCILIATION PASS', flush=True)
    print('SCRIPT219_218_AUDIT_MATCHES_RECONCILED PASS', flush=True)
    print('FLAG_COUNTS', json.dumps(flag_summary, sort_keys=True), flush=True)
    for label, result in stats.items():
        for lang in ('hi', 'pa', 'combined_stratified'):
            m = result[lang]
            print('SENSITIVITY', label, lang, 'DOCS',m['documents'],
                  'SUTRADHAR_BPB',round(m['sutradhar_bpb'],6),
                  'QWEN_BPB',round(m['qwen_bpb'],6),
                  'REDUCTION_PERCENT', round(m['relative_reduction_percent'],2),
                  'CI95', [round(v,2) for v in m['relative_reduction_95pct_paired_bootstrap_ci']],
                  'WINS',m['sutradhar_document_wins'],
                  'LOSSES',m['qwen_document_wins'],flush=True)
    print('REPORT', report_path, flush=True)
    print('SUTRADHAR_219_ANCESTRAL_OVERLAP_UNION_SENSITIVITY_COMPLETE', flush=True)


def self_test():
    docs = [('hi','a',100,20.,30.),('hi','b',50,5.,10.),
            ('pa','c',100,18.,28.),('pa','d',75,15.,20.)]
    rng = random.Random(31)
    a = summary(docs, rng, replicates=50)
    require(a['documents'] == 4 and a['sutradhar_document_wins'] == 4,
            'SELF_TEST_METRICS_FAILED')
    fl16={'a','c'}
    fl32={'c'}
    full={'c'}
    raw={'d'}
    union = fl16|fl32|full|raw
    require(union=={'a','c','d'}, 'SELF_TEST_UNION_FAILED')
    remaining = [r for r in docs if r[1] not in union]
    require(len(remaining)==1 and remaining[0][1]=='b', 'SELF_TEST_FILTER_FAILED')
    print('SUTRADHAR_219_SYNTHETIC_SELF_TEST_PASS')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    self_test() if args.self_test else main()
