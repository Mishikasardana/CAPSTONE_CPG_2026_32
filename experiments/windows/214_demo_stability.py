#!/usr/bin/env python3
"""Step 214: local-only Qwen/demo health and Windows process memory diagnostic.

Independent of SUTRADHAR research checkpoint. No model weights are modified.
Uses only the Python standard library; never sends prompts outside 127.0.0.1.
"""
import argparse
import ctypes
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

PROMPTS = [
    ('en', 'Explain RAM versus SSD in one sentence.'),
    ('hi', '8 आम थे, 3 दे दिए। कितने बचे? हिंदी में उत्तर दो।'),
    ('pa', 'ਪੰਜ ਕਿਤਾਬਾਂ ਵਿੱਚੋਂ ਦੋ ਦੇ ਦਿੱਤੀਆਂ। ਕਿੰਨੀਆਂ ਬਚੀਆਂ? ਪੰਜਾਬੀ ਵਿੱਚ ਜਵਾਬ ਦਿਓ।'),
]

if os.name == 'nt':
    from ctypes import wintypes
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    PROCESS_VM_READ = 0x0010

    class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
        _fields_ = [
            ('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD),
            ('PeakWorkingSetSize', ctypes.c_size_t), ('WorkingSetSize', ctypes.c_size_t),
            ('QuotaPeakPagedPoolUsage', ctypes.c_size_t),
            ('QuotaPagedPoolUsage', ctypes.c_size_t),
            ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t),
            ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
            ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t),
            ('PrivateUsage', ctypes.c_size_t),
        ]

    _kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
    _psapi = ctypes.WinDLL('psapi', use_last_error=True)
    _OpenProcess = _kernel32.OpenProcess
    _OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _OpenProcess.restype = wintypes.HANDLE
    _CloseHandle = _kernel32.CloseHandle
    _CloseHandle.argtypes = [wintypes.HANDLE]
    _CloseHandle.restype = wintypes.BOOL
    _GetProcessMemoryInfo = _psapi.GetProcessMemoryInfo
    _GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS_EX), wintypes.DWORD]
    _GetProcessMemoryInfo.restype = wintypes.BOOL


def mem_of_process(pid):
    """Current Windows working set/private-usage bytes; None when access denied/exited."""
    if os.name != 'nt':
        return None
    h = _OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ, False, pid)
    if not h:
        return None
    try:
        m = PROCESS_MEMORY_COUNTERS_EX()
        m.cb = ctypes.sizeof(m)
        if not _GetProcessMemoryInfo(h, ctypes.byref(m), m.cb):
            return None
        return {'working_set_bytes': int(m.WorkingSetSize), 'private_bytes': int(m.PrivateUsage)}
    finally:
        _CloseHandle(h)


def api(url, payload=None, timeout=20):
    b = None if payload is None else json.dumps(payload, ensure_ascii=False).encode('utf-8')
    req = urllib.request.Request(url, data=b,
        headers={'Content-Type':'application/json','Accept':'application/json'},
        method='POST' if payload is not None else 'GET')
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body=r.read(16000).decode('utf-8', 'replace')
            try: return r.status,json.loads(body)
            except ValueError: return r.status,{'raw_response':body[:1200]}
    except urllib.error.HTTPError as e:
        body = e.read(16000).decode('utf-8', 'replace')
        try: data=json.loads(body)
        except ValueError: data={'raw_response':body[:1200]}
        return e.code, data
    except (OSError,TimeoutError,urllib.error.URLError) as e:
        return None,{'transport_error':str(e)[:800]}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--pids',default='', help='Comma-separated listen-port owning PIDs')
    ap.add_argument('--scope',choices=['all','pa'],default='all')
    ap.add_argument('--interval-seconds',type=float,default=0.5)
    a=ap.parse_args()
    ids=sorted(set(int(p) for p in a.pids.split(',') if p.strip().isdigit()))
    print('TRACKING_LISTEN_PORT_PROCESS_IDS',ids,flush=True)
    if os.name=='nt' and not ids:
        print('MEMORY_SAMPLER_ERROR no server PIDs supplied; no memory PASS will be claimed',flush=True)
    samples=[]
    sampler_errors=[]
    stop=threading.Event()
    def sample():
        while not stop.is_set():
            snap={str(pid):mem_of_process(pid) for pid in ids}
            found=[v for v in snap.values() if v is not None]
            if found:
                samples.append({'utc_epoch_seconds':round(time.time(),3),
                   'sampled_processes':len(found),
                   'sum_working_set_bytes':sum(v['working_set_bytes'] for v in found),
                   'sum_private_bytes':sum(v['private_bytes'] for v in found),
                   'individual':snap})
            else:
                if len(sampler_errors)<4: sampler_errors.append('No readable processes in sample')
            stop.wait(a.interval_seconds)
    t=threading.Thread(target=sample,daemon=True)
    t.start()
    start=time.time()
    results=[]
    try:
        ui_code,status=api('http://127.0.0.1:18765/api/status',timeout=10)
        backend_code,backend=api('http://127.0.0.1:18157/health',timeout=10)
        meta={'ui_http_status':ui_code,'ui_state':status.get('state'),
              'ui_error':status.get('error'),'backend_http_status':backend_code,
              'backend_health':backend,'server_model':status.get('model')}
        print('DEMO_ENDPOINT_STATUS',json.dumps(meta,ensure_ascii=False),flush=True)
        if ui_code != 200 or status.get('state')!='ready':
            print('DEMO_NOT_READY; no requests sent',flush=True)
        else:
            chosen=PROMPTS if a.scope=='all' else [x for x in PROMPTS if x[0]=='pa']
            for lang,prompt in chosen:
                st=time.perf_counter()
                code,res=api('http://127.0.0.1:18765/api/chat',
                    {'messages':[{'role':'user','content':prompt}]},timeout=900)
                elapsed=round(time.perf_counter()-st,2)
                reply=res.get('reply') if isinstance(res,dict) else None
                ok=code==200 and isinstance(reply,str) and bool(reply.strip())
                row={'language':lang,'status':'PASS' if ok else 'FAIL',
                     'http_status':code,'elapsed_seconds':elapsed,
                     'reply_chars':len(reply) if isinstance(reply,str) else 0,
                     'model_attribution':res.get('model') if isinstance(res,dict) else None}
                if ok: row['preview']=reply[:160]
                else:
                    row['error_response']=res
                    hcode,hbody=api('http://127.0.0.1:18157/health',timeout=10)
                    row['backend_health_after_error']={'http_status':hcode,'body':hbody}
                results.append(row)
                print('DEMO_CASE',json.dumps(row,ensure_ascii=False),flush=True)
        post_code,post_status=api('http://127.0.0.1:18765/api/status',timeout=10)
        print('DEMO_FINAL_STATUS',json.dumps({'http_status':post_code,'state':post_status.get('state'),
            'error':post_status.get('error')},ensure_ascii=False),flush=True)
    finally:
        stop.set();t.join(timeout=5)
    peak_ws=max((s['sum_working_set_bytes'] for s in samples),default=None)
    peak_private=max((s['sum_private_bytes'] for s in samples),default=None)
    mem_status='PASS' if len(samples)>=2 and len(ids)>=2 else 'INCOMPLETE'
    print('MEMORY_SAMPLER_SUMMARY',json.dumps({'status':mem_status,'samples':len(samples),
        'sample_interval_seconds':a.interval_seconds,'tracked_pids':ids,
        'peak_sum_working_set_bytes':peak_ws,'peak_sum_private_bytes':peak_private,
        'sampler_warnings':sampler_errors},ensure_ascii=False),flush=True)
    all_pass=len(results)==(3 if a.scope=='all' else 1) and all(r['status']=='PASS' for r in results)
    status_result='PASS' if all_pass and mem_status=='PASS' else 'FAIL'
    report={'status':status_result,'scope':a.scope,
            'attribution':'Qwen3.5 conversation engine, not original SUTRADHAR model',
            'memory_scope':'UI server plus llama.cpp server listening process IDs only; does not include original SUTRADHAR model',
            'memory_note':'Summed working sets can double-count shared pages and are not total system physical RAM',
            'duration_seconds':round(time.time()-start,2),
            'cases':results,'memory':{'status':mem_status,'samples':len(samples),
                 'peak_sum_working_set_bytes':peak_ws,'peak_sum_private_bytes':peak_private,
                 'process_ids':ids,'errors':sampler_errors},
            'startup':meta if 'meta' in locals() else None}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('STEP214_SUMMARY',json.dumps({'status':status_result,'cases':len(results),
          'passed':sum(r['status']=='PASS' for r in results),
          'memory_status':mem_status,'peak_sum_working_set_bytes':peak_ws,
          'report':str(a.out)},ensure_ascii=False),flush=True)
    if status_result!='PASS': raise SystemExit(2)

if __name__=='__main__':main()
