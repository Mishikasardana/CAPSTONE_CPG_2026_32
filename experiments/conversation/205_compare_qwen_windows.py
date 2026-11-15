#!/usr/bin/env python3
"""Sequential Windows CPU A/B of Qwen2.5-1.5B-Instruct and Qwen3.5-4B.
Runs locally using current llama.cpp server, no API or GPU required.
No automatic quality judge: outputs a blind human-rating CSV.
"""
import argparse
import csv
import datetime
import json
import os
import random
import subprocess
import sys
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = [
    ("Qwen2.5-1.5B-Instruct-Q4_K_M", "Qwen/Qwen2.5-1.5B-Instruct-GGUF:Q4_K_M"),
    ("Qwen3.5-4B-Q4_K_M", "ggml-org/Qwen3.5-4B-GGUF:Q4_K_M"),
]


def get_json(url, payload=None, timeout=25):
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode('utf-8')
    req = urllib.request.Request(url, data=data,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST" if payload is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as f:
        return json.loads(f.read().decode('utf-8'))


def server_ready(port):
    try:
        result = get_json(f'http://127.0.0.1:{port}/health', timeout=3)
        return result.get('status', '') in ('ok', 'ready', 'no slot available')
    except (OSError, ValueError, KeyError):
        return False


def last_log_lines(p, count=28):
    try:
        return '\n'.join(p.read_text(encoding='utf-8', errors='replace').splitlines()[-count:])
    except OSError:
        return '<log unavailable>'


def start_server(exe, prefix, repo, label, port, threads, logs_dir, root, startup_timeout):
    args = [str(exe)]
    if prefix:
        args += prefix
    args += ['-hf', repo, '--no-mmproj', '--host', '127.0.0.1', '--port', str(port),
             '-c', '2048', '-t', str(threads), '-ngl', '0', '-np', '1',
             '--reasoning', 'off', '--jinja']
    log_path = logs_dir / (label.replace('/', '_') + '.log')
    env = os.environ.copy()
    cache = root / 'qwen_model_cache'
    temp = root / 'qwen_temp'
    for p in (cache, temp):
        p.mkdir(parents=True, exist_ok=True)
    env['LLAMA_CACHE'] = str(cache)
    env['HF_HOME'] = str(cache)
    env['TMP'] = str(temp)
    env['TEMP'] = str(temp)
    with log_path.open('w', encoding='utf-8', errors='replace') as log_file:
        p = subprocess.Popen(args, stdout=log_file, stderr=subprocess.STDOUT,
                             cwd=str(HERE), env=env)
    print(f'SERVER_LAUNCHED {label} PID={p.pid} CACHE={cache}', flush=True)
    t0 = time.monotonic()
    last_progress = -1
    while time.monotonic() - t0 < startup_timeout:
        if p.poll() is not None:
            raise RuntimeError(f'{label} server exited with code {p.returncode}.\n'
                               + last_log_lines(log_path))
        if server_ready(port):
            print(f'SERVER_READY {label} elapsed={time.monotonic()-t0:.1f}s', flush=True)
            return p, log_path
        minute = int((time.monotonic() - t0) // 30)
        if minute != last_progress:
            last_progress = minute
            print(f'MODEL_LOADING {label} seconds={int(time.monotonic()-t0)} log={log_path}', flush=True)
        time.sleep(3)
    stop_server(p)
    raise TimeoutError(f'Model startup exceeded {startup_timeout}s. {last_log_lines(log_path)}')


def stop_server(p):
    if p is None or p.poll() is not None:
        return
    p.terminate()
    try:
        p.wait(timeout=18)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait(timeout=5)


def get_response(port, prompt, tokens, seed):
    payload = {
        'messages': [{'role': 'user', 'content': prompt}],
        'temperature': 0.0, 'top_p': 1.0, 'seed': seed,
        'max_tokens': tokens, 'stream': False,
    }
    t = time.perf_counter()
    resp = get_json(f'http://127.0.0.1:{port}/v1/chat/completions', payload, timeout=900)
    elapsed = time.perf_counter() - t
    choice = resp['choices'][0]
    message = choice.get('message') or {}
    content = message.get('content') or ''
    usage = resp.get('usage') or {}
    generated = usage.get('completion_tokens')
    if not isinstance(generated, int):
        generated = None
    return {
        'content': content,
        'reasoning_content': message.get('reasoning_content') or '',
        'seconds': round(elapsed, 3),
        'tokens': generated,
        'tokens_per_second': round(generated / elapsed, 3) if generated is not None and elapsed else None,
        'finish_reason': choice.get('finish_reason'),
        'nonempty_content': bool(content.strip()),
        'has_think_tag': '<think>' in content.lower(),
    }


def atomic_json(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)


def export_ratings(out, prompts, observations):
    rng = random.Random(20520261115)
    labels = [m[0] for m in MODELS]
    assignments = {}
    rows = []
    for prompt in prompts:
        ident = prompt['id']
        left, right = labels if rng.randrange(2) else list(reversed(labels))
        assignments[ident] = {'A': left, 'B': right}
        left_reply = observations.get(left, {}).get(ident, {})
        right_reply = observations.get(right, {}).get(ident, {})
        rows.append({
            'prompt_id': ident,
            'language_group': prompt['group'],
            'prompt': prompt['prompt'],
            'expected_or_criteria': prompt['expected'],
            'response_A': left_reply.get('content', ''),
            'response_B': right_reply.get('content', ''),
            'A_correct_0_to_4': '',
            'B_correct_0_to_4': '',
            'A_language_0_to_4': '',
            'B_language_0_to_4': '',
            'A_helpfulness_0_to_4': '',
            'B_helpfulness_0_to_4': '',
            'preferred_A_B_tie': '',
            'notes': '',
        })
    with (out / 'blind_rating.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    atomic_json(out / 'PRIVATE_model_key.json', assignments)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--server', required=True, help='Full path to current llama-server.exe or llama.exe')
    ap.add_argument('--llama-app', action='store_true', help='Use llama.exe serve instead of llama-server.exe')
    ap.add_argument('--port', type=int, default=18155)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--per-group', type=int, default=2, choices=(1, 2, 3))
    ap.add_argument('--max-tokens', type=int, default=160)
    ap.add_argument('--startup-seconds', type=int, default=2400)
    ap.add_argument('--out', default=str(HERE / 'results'))
    a = ap.parse_args()
    exe = Path(a.server).resolve()
    if not exe.is_file():
        ap.error('Server executable not found: '+str(exe))
    prompts_all = json.loads((HERE / 'prompts.json').read_text(encoding='utf-8'))
    seen = {}
    prompts = []
    for p in prompts_all:
        n = seen.get(p['group'], 0)
        if n < a.per_group:
            prompts.append(p)
        seen[p['group']] = n + 1
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    log_dir = out / 'server_logs'
    log_dir.mkdir(exist_ok=True)
    observations = {label: {} for label, _ in MODELS}
    meta = {'date_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'backend': 'llama.cpp CPU-only GGUF; Q4_K_M',
            'prompt_count': len(prompts), 'per_group': a.per_group,
            'threads': a.threads, 'ctx': 2048, 'max_tokens': a.max_tokens,
            'seed': 2052026, 'temperature': 0, 'thinking': 'off via server flag',
            'models': MODELS, 'results': observations}
    p = None
    try:
        for label, repo in MODELS:
            p = None
            p, logfile = start_server(exe, ['serve'] if a.llama_app else [], repo,
                                       label, a.port, a.threads, log_dir,
                                       HERE, a.startup_seconds)
            try:
                for i, row in enumerate(prompts, 1):
                    print(f'INFER {label} {i}/{len(prompts)} {row["id"]}', flush=True)
                    try:
                        r = get_response(a.port, row['prompt'], a.max_tokens, 2052026)
                    except Exception as e:
                        r = {'error': str(e), 'content': '', 'seconds': None,
                             'tokens': None, 'nonempty_content': False}
                        print('INFER_ERROR', label, row['id'], str(e), flush=True)
                    observations[label][row['id']] = r
                    print('RESPONSE', label, row['id'], json.dumps({
                        'seconds': r.get('seconds'), 'tokens': r.get('tokens'),
                        'nonempty': r.get('nonempty_content'),
                        'preview': r.get('content', '')[:100]}, ensure_ascii=False), flush=True)
                    atomic_json(out / 'raw_results.json', meta)
            finally:
                stop_server(p)
                p = None
        export_ratings(out, prompts, observations)
        print('BENCHMARK_COMPLETE', out / 'raw_results.json', flush=True)
        print('BLIND_RATINGS', out / 'blind_rating.csv', flush=True)
        print('MODEL_KEY_PRIVATE', out / 'PRIVATE_model_key.json', flush=True)
        for label, _ in MODELS:
            results = [observations[label][row['id']] for row in prompts]
            times = [r['seconds'] for r in results if isinstance(r.get('seconds'), (int, float))]
            rates = [r['tokens_per_second'] for r in results if isinstance(r.get('tokens_per_second'), (int, float))]
            print('SUMMARY', json.dumps({
                'model': label, 'prompts': len(prompts),
                'nonempty': sum(bool(r.get('nonempty_content')) for r in results),
                'errors': sum(bool(r.get('error')) for r in results),
                'average_wall_seconds': round(sum(times)/len(times), 2) if times else None,
                'average_generated_tokens_per_second': round(sum(rates)/len(rates), 2) if rates else None,
                'quality_score': 'PENDING_BLIND_HUMAN_RATING',
            }), flush=True)
    finally:
        stop_server(p)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('INTERRUPTED_PARTIAL_DATA_PRESERVED', file=sys.stderr)
        sys.exit(130)
    except Exception:
        traceback.print_exc()
        sys.exit(1)
