#!/usr/bin/env python3
"""Conservative DGX *source-only* collector. No data/checkpoint/log traversal."""
import argparse, hashlib, json, pathlib, zipfile
FILES = [
'scripts/sutradhar_bitnet_model_v2.py',
'scripts/sutradhar_labs_pqh_v1.py',
'external_sources/150_sutradhar_cpu_thread_sweep_v1.py',
'external_sources/151_sutradhar_cached_labs_pqh_cpu_v1.py',
'external_sources/153_sutradhar_cpu_generation_quality_v1.py',
'external_sources/155b_sutradhar_exact_packed_ternary_storage_v1.py',
'external_sources/157_sutradhar_overnight_packed_loader_longform_v1.py',
'external_sources/163_sutradhar_packed_cli_memory_probe_v1.py',
'external_sources/186b_sutradhar_fullmodel_packed_cpu_smoke_v1.py',
'external_sources/187_sutradhar_fullmodel_logits_equivalence_v1.py',
'external_sources/188_sutradhar_layerwise_trace_v1.py',
'external_sources/189_sutradhar_quantization_trace_v1.py',
'external_sources/190_sutradhar_forced_quantized_inputs_v1.py',
'external_sources/194_sutradhar_fp32_accumulation_ablation_v1.py',
'external_sources/196_sutradhar_first_boundary_precision_v1.py',
'external_sources/197_sutradhar_mkl_tiled_oracle_v1.py',
'external_sources/199_sutradhar_compiled_tiled_mkl_v1.py',
'external_sources/201_sutradhar_compiled_mkl_eos_benchmark_v1.py',
'external_sources/208_export_golden_dgx.py',
'external_sources/208_package_original_tokenizer.py',
'external_sources/packed_ternary_cpu.cpp',
'external_sources/packed_mkl_tiled_cpu.cpp',
]
def main():
 p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--out',required=True);a=p.parse_args(); root=pathlib.Path(a.root).resolve();out=pathlib.Path(a.out).resolve()
 if not root.is_dir():p.error('root does not exist')
 if out.is_relative_to(root):p.error('output ZIP must be OUTSIDE project root, to avoid data contamination')
 found=[];missing=[]
 for name in FILES:
  f=root/name
  if not f.is_file(): missing.append(name);continue
  if f.is_symlink() or f.stat().st_size>2*1024*1024: raise RuntimeError('Review symlink / oversized code file: '+name)
  raw=f.read_bytes();found.append((name,raw,hashlib.sha256(raw).hexdigest()))
 candidates=[]
 for d in ('scripts','external_sources'):
  base=root/d
  if base.is_dir():
   for f in base.iterdir():
    if f.is_file() and not f.is_symlink() and f.suffix in ('.py','.cpp'):
     name=f.relative_to(root).as_posix()
     if name not in FILES:candidates.append({'path':name,'size_bytes':f.stat().st_size})
 manifest={'scope':'source-only user review required','files':[{'path':n,'size_bytes':len(data),'sha256':h} for n,data,h in found],'missing_allowlisted_paths':missing,'other_source_code_candidates_METADATA_ONLY':sorted(candidates,key=lambda x:x['path'])}
 out.parent.mkdir(parents=True,exist_ok=True)
 with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED) as z:
  for n,raw,_ in found:z.writestr('dgx_sources/'+n,raw)
  z.writestr('SOURCE_MANIFEST.json',json.dumps(manifest,indent=2))
 print('SOURCE_ONLY_ARCHIVE',out,'FILES',len(found),'MISSING',len(missing),'BYTES',out.stat().st_size)
 for n in missing:print('MISSING',n)
 print('REVIEW_BEFORE_ANY_GIT_UPLOAD; NO TRAINING DATA OR CHECKPOINTS INCLUDED')
if __name__=='__main__':main()
