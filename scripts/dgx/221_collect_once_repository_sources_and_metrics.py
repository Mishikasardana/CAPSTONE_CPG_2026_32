#!/usr/bin/env python3
"""Optional once-only DGX archive of all *safe review candidates*.

Does not run experiments or copy large/private model assets. All textual source/reports
are for human inspection, NOT automatic Git publication. Uses stdlib only.
"""
import argparse, hashlib, json, os, pathlib, re, zipfile

SOURCE_SUFFIX={'.py','.cpp','.cc','.c','.h','.hpp','.ps1','.sh','.md','.txt','.toml','.yaml','.yml','.ini','.cfg'}
REPORT_SUFFIX={'.json','.csv'}
EXCLUDE_DIR={'data','dataset','datasets','packed','checkpoints','models','tokenizer','tokenizers','private','secrets','cache','.git','venv','.venv','__pycache__','.cache','qwen_model_cache','external_model_cache','transfer_parts','raw_data'}
EXCLUDE_NAME=re.compile(r'(secret|private|credential|api[_-]?key|token[_-]?list|response[_-]?sheet|blind[_-]?key|password|ssh|id_rsa|prompt[_-]?raw|generated[_-]?text|answers|raw[_-]?output)',re.I)
LIMIT=2*1024*1024

def main():
 p=argparse.ArgumentParser()
 p.add_argument('--root',required=True)
 p.add_argument('--out',required=True)
 args=p.parse_args()
 root=pathlib.Path(args.root).resolve();out=pathlib.Path(args.out).resolve()
 if not root.is_dir():p.error('root is not a directory')
 if out.is_relative_to(root):p.error('output archive must be outside DGX project root')
 selected=[];excluded={};total=0
 for dirpath,dirs,files in os.walk(root,followlinks=False):
  dirs[:]=[d for d in sorted(dirs) if d.lower() not in EXCLUDE_DIR and not d.startswith('.')]
  for name in sorted(files):
   f=pathlib.Path(dirpath)/name
   if f.is_symlink():continue
   rel=f.relative_to(root).as_posix()
   rel_parts=[t.lower() for t in f.relative_to(root).parts]
   if EXCLUDE_NAME.search(rel):reason='sensitive_name'
   elif f.suffix.lower() not in SOURCE_SUFFIX|REPORT_SUFFIX:reason='extension'
   elif f.stat().st_size>LIMIT:reason='size'
   elif 'runs' in rel_parts and f.suffix.lower() in {'.json','.csv'} and not re.search(r'(report|summary|final_metrics|baseline_metrics|metrics|manifest)\.(json|csv)$',name,re.I):reason='raw_run_content'
   elif any(t in {'prompts','responses','generations','predictions','outputs','samples'} for t in rel_parts):reason='possibly_raw_text'
   else:reason=None
   if reason:excluded[reason]=excluded.get(reason,0)+1;continue
   selected.append((f,rel));total+=f.stat().st_size
 manifest={'warning':'REVIEW_ONLY; DO NOT COMMIT AUTOMATICALLY','root':'DGX project relative','files':[],'exclusion_counts':excluded}
 with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=7) as z:
  for path,rel in selected:
   blob=path.read_bytes()
   # Only source and report candidates; sensitive free text may still be present.
   z.writestr('dgx_review/'+rel,blob)
   manifest['files'].append({'relative_path':rel,'bytes':len(blob),'sha256':hashlib.sha256(blob).hexdigest()})
  z.writestr('COLLECTOR_MANIFEST.json',json.dumps(manifest,indent=2)+'\n')
 print('ONE_PASS_REVIEW_ARCHIVE',out,'FILES',len(selected),'BYTES',total,'EXCLUDED',excluded)
 print('HUMAN_REVIEW_REQUIRED; NEVER AUTO-PUSH THE COMPLETE ZIP')
if __name__=='__main__':main()
