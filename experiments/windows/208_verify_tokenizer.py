#!/usr/bin/env python3
"""Read the original tokenizer files without modifying them; check BOS/EOS/PAD ids.
Never infer a token identity solely from the user-specified --eos-id.
"""
import argparse,json,hashlib,sys
from pathlib import Path

def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--folder',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--eos-id',type=int,default=1)
    a=p.parse_args()
    folder=a.folder
    if not folder.is_dir():raise FileNotFoundError(folder)
    cfg_path=folder/'tokenizer_config.json';tokens_path=folder/'tokenizer.json';special_path=folder/'special_tokens_map.json'
    if not cfg_path.is_file() or not tokens_path.is_file():raise FileNotFoundError('Both tokenizer_config.json and tokenizer.json are required')
    cfg=json.loads(cfg_path.read_text(encoding='utf-8'));raw=json.loads(tokens_path.read_text(encoding='utf-8'))
    specials=json.loads(special_path.read_text(encoding='utf-8')) if special_path.is_file() else {}
    vocab=raw.get('model',{}).get('vocab',{})
    added={str(t.get('content')):int(t['id']) for t in raw.get('added_tokens',[]) if 'content' in t and 'id' in t}
    ids={**{str(k):int(v) for k,v in vocab.items()},**added}
    report={'source_files':{p.name:sha256(p) for p in (tokens_path,cfg_path,special_path) if p.is_file()},'vocab_entries':len(ids),'specials':{}}
    ok=True
    for key,wanted in [('bos_token',0),('eos_token',a.eos_id),('pad_token',2)]:
        x=cfg.get(key,specials.get(key));x=x.get('content') if isinstance(x,dict) else x
        id_from_vocab=ids.get(str(x)) if x is not None else None
        cfgid=cfg.get(key+'_id')
        # Some tokenizer configs have no *_id and store id in the tokenizer.json only.
        good=(id_from_vocab==wanted and (cfgid is None or int(cfgid)==wanted))
        report['specials'][key]={'token':x,'id_from_tokenizer':id_from_vocab,'config_id':cfgid,'expected_id':wanted,'pass':good}
        ok &= good
    report['status']='PASS' if ok else 'FAIL';report['note']='Mapping check only; does not establish natural language generation quality.'
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print('TOKENIZER_EOS_SUMMARY',json.dumps(report['specials'],ensure_ascii=False),'STATUS',report['status'],'REPORT',a.out)
    if not ok:sys.exit(2)
if __name__=='__main__':main()
