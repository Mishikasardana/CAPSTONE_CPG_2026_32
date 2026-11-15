#!/usr/bin/env python3
"""Probe existing local demo via loopback; no external network or model changes.
Do not use its Qwen replies as evidence of original SUTRADHAR language quality.
"""
import argparse,json,time,urllib.error,urllib.request
from pathlib import Path

def api(url, data=None, timeout=5):
    payload=None if data is None else json.dumps(data,ensure_ascii=False).encode('utf-8')
    request=urllib.request.Request(url,data=payload,headers={'Content-Type':'application/json'},method='POST' if data is not None else 'GET')
    with urllib.request.urlopen(request,timeout=timeout) as resp:
        return json.loads(resp.read().decode('utf-8'))

def main():
    p=argparse.ArgumentParser();p.add_argument('--base',default='http://127.0.0.1:18765');p.add_argument('--out',required=True,type=Path)
    p.add_argument('--wait-seconds',type=int,default=1200)
    a=p.parse_args();base=a.base.rstrip('/')
    if not base.startswith('http://127.0.0.1:') and not base.startswith('http://localhost:'):
        raise RuntimeError('Only local loopback demo may be tested')
    deadline=time.monotonic()+a.wait_seconds;state=None
    last_print=0
    while time.monotonic()<deadline:
        try:
            state=api(base+'/api/status',timeout=4)
            if state.get('state')=='ready':break
            if state.get('state')=='error':raise RuntimeError('Demo server failed: '+str(state.get('error')))
        except (urllib.error.URLError,TimeoutError,ValueError):pass
        if time.monotonic()-last_print>30:
            print('DEMO_WAITING_FOR_LOCAL_MODEL',str(state.get('state','not started') if state else 'not started'),flush=True)
            last_print=time.monotonic()
        time.sleep(3)
    else:raise TimeoutError('Demo did not reach ready state; inspect launcher output and run_logs')
    prompts=[('en','Explain RAM versus SSD in one sentence.'),('hi','8 आम थे, 3 दे दिए। कितने बचे? हिंदी में उत्तर दो।'),('pa','ਪੰਜ ਕਿਤਾਬਾਂ ਵਿੱਚੋਂ ਦੋ ਦੇ ਦਿੱਤੀਆਂ। ਕਿੰਨੀਆਂ ਬਚੀਆਂ? ਪੰਜਾਬੀ ਵਿੱਚ ਜਵਾਬ ਦਿਓ।')]
    cases=[]
    for lang,prompt in prompts:
        try:
            start=time.perf_counter()
            answer=api(base+'/api/chat',{'messages':[{'role':'user','content':prompt}]},timeout=900)
            text=answer.get('reply','')
            ok=isinstance(text,str) and bool(text.strip())
            result={'language':lang,'status':'PASS' if ok else 'FAIL','reply_chars':len(text),'elapsed_seconds':round(time.perf_counter()-start,2),'model_attribution':answer.get('model'),'preview':text[:160]}
        except (ValueError,TimeoutError,urllib.error.URLError) as ex:
            result={'language':lang,'status':'FAIL','error':str(ex)[:200]}
        cases.append(result);print('DEMO_CASE',json.dumps(result,ensure_ascii=False),flush=True)
    result={'status':'PASS' if all(v['status']=='PASS' for v in cases) else 'FAIL','source_role':'external conversational engine; original SUTRADHAR evidenced separately','model_status':state.get('state'),'model_id':state.get('model'),'cases':cases}
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print('DEMO_LIVE_SUMMARY',result['status'],'REPORT',a.out,flush=True)
    if result['status']!='PASS':raise SystemExit(2)
if __name__=='__main__':main()
