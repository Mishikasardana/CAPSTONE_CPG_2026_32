#!/usr/bin/env python3
"""Metadata-only inventory of small DGX aggregate-report candidates; never exports report contents."""
from __future__ import annotations
import argparse, hashlib, json, os
from pathlib import Path

EXCLUDE_PARTS={'checkpoints','cache','caches','datasets','data','private','tmp','tokenizer','packed','archive','archives'}
EXCLUDE_NAME=('private','raw','sample','generation','prompt','human','ratings','answers','corpus','passage','source_text','token_ids','trace','exemplar')
ALLOW_NAME=('report','summary','metrics','comparison','aggregate','benchmark','evaluation','results','stats','manifest')
ALLOW_SUFFIX={'.json','.csv','.md'}

def main():
 p=argparse.ArgumentParser()
 p.add_argument('--root',type=Path,required=True)
 p.add_argument('--out',type=Path,required=True)
 p.add_argument('--max-file-kib',type=int,default=256)
 p.add_argument('--max-files',type=int,default=10000)
 a=p.parse_args();root=a.root.resolve();out=a.out.resolve()
 runs=root/'runs'
 if not runs.is_dir():raise SystemExit(f'MISSING runs/ directory: {runs}')
 if root not in out.parents:raise SystemExit('Output must remain within requested workspace root.')
 rows=[];skipped={'too_large':0,'excluded_name_or_folder':0,'suffix':0,'not_aggregate_report':0}
 for dirpath,dirs,files in os.walk(runs):
  dirs[:]=[d for d in dirs if d.lower() not in EXCLUDE_PARTS and not d.startswith('.')]
  for name in files:
   file=Path(dirpath)/name
   if file.suffix.lower() not in ALLOW_SUFFIX:skipped['suffix']+=1;continue
   if any(word in file.name.lower() for word in EXCLUDE_NAME):skipped['excluded_name_or_folder']+=1;continue
   if not any(word in file.name.lower() for word in ALLOW_NAME):skipped['not_aggregate_report']+=1;continue
   if file.stat().st_size>a.max_file_kib*1024:skipped['too_large']+=1;continue
   if len(rows)>=a.max_files:raise SystemExit(f'Refusing huge inventory > {a.max_files} files')
   h=hashlib.sha256()
   with file.open('rb') as fh:
    for chunk in iter(lambda:fh.read(1<<20),b''):h.update(chunk)
   rows.append({'relative_path':str(file.relative_to(root)).replace('\\','/'), 'size_bytes':file.stat().st_size,'sha256':h.hexdigest()})
 rows.sort(key=lambda v:v['relative_path'])
 doc={'purpose':'aggregate report candidate PATHS only; no numerical outputs or private content','root':'DGX project relative','candidate_count':len(rows),'excluded_counts':skipped,'files':rows}
 out.parent.mkdir(parents=True,exist_ok=True)
 if out.exists():raise SystemExit(f'REFUSING_OVERWRITE {out}')
 out.write_text(json.dumps(doc,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 print('DGX_REPORT_INVENTORY_READY',out,'CANDIDATES',len(rows),'NO_REPORT_CONTENT_INCLUDED')
 print('REVIEW_FILENAMES_BEFORE_SHARING')
if __name__=='__main__':main()
