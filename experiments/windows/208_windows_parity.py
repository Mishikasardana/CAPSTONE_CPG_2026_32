#!/usr/bin/env python3
"""Windows last-token dense-golden comparison: independent packed-storage MKL or LUT.
Never loads dense 1B reference on 8GB laptop. Golden was generated on DGX from
same SHA-256-verified packed artifact. Uses original 3e-4 absolute/relative rule.
"""
import argparse, ctypes, hashlib, importlib.util, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np
import torch

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,str(path))
    if not spec or not spec.loader:raise RuntimeError('Missing file: '+str(path))
    obj=importlib.util.module_from_spec(spec);sys.modules[name]=obj;spec.loader.exec_module(obj);return obj

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()

def build_lut(src,target,dev_cmd):
    src=src.resolve();target=target.resolve();target.parent.mkdir(parents=True,exist_ok=True)
    cmdfile=target.parent/'208_compile_lut.cmd'
    cmdfile.write_text('\r\n'.join(['@echo off',
      'call "'+str(dev_cmd)+'" -no_logo -arch=x64 -host_arch=x64 >nul',
      'if errorlevel 1 exit /b 90',
      'cd /d "'+str(target.parent)+'"',
      'cl /nologo /O2 /EHsc /std:c++17 /LD "'+str(src)+'" /link /OUT:"'+str(target)+'"',
      'exit /b %errorlevel%'])+'\r\n',encoding='ascii')
    p=subprocess.run(['cmd.exe','/d','/c',str(cmdfile)],capture_output=True,text=True)
    if p.returncode or not target.exists():raise RuntimeError('LUT compile failure\n'+p.stdout[-4000:]+'\n'+p.stderr[-4000:])

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--packed',type=Path,required=True)
    p.add_argument('--golden',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--backend',choices=('mkl','lut'),default='mkl')
    p.add_argument('--threads',type=int,default=8)
    p.add_argument('--tile-rows',type=int,default=64)
    p.add_argument('--cases',type=int,default=8)
    a=p.parse_args()
    if sys.platform!='win32':raise RuntimeError('Run on Windows')
    if a.out.exists():raise FileExistsError(a.out)
    if not(1<=a.threads<=12 and 1<=a.cases<=8 and a.tile_rows in (16,32,64,128,256)):raise ValueError('Invalid parameters')
    if not a.packed.is_file() or not a.golden.is_file():raise FileNotFoundError('Checkpoint or golden file absent')
    with np.load(a.golden,allow_pickle=False) as npz:
        ids=npz['ids'].copy()
        refs=npz['logits'].copy()
        meta=json.loads(str(npz['meta'].item()))
    if ids.ndim!=2 or refs.ndim!=2 or ids.shape[0]!=refs.shape[0] or a.cases>ids.shape[0]:raise ValueError('Golden shapes inconsistent')
    if meta.get('checkpoint_sha256','').lower()!=digest(a.packed):raise RuntimeError('Checkpoint SHA-256 differs from golden reference')
    if meta.get('checkpoint_step')!=77420 or meta.get('seed')!=1872026:raise RuntimeError('Golden metadata mismatch')
    torch.set_num_threads(a.threads)
    if torch.cuda.is_initialized():raise RuntimeError('CPU only')
    root=a.root.resolve();src=root/'external_sources';sys.path.insert(0,str(root/'scripts'))
    from sutradhar_bitnet_model_v2 import Config,BitLinear,SutradharBitNet
    m186=load(src/'186b_sutradhar_fullmodel_packed_cpu_smoke_v1.py','m186_208')
    m199=load(src/'199_sutradhar_compiled_tiled_mkl_v1.py','m199_208')
    m203=load(src/'203_sutradhar_windows_compiled_mkl_smoke_v1.py','m203_208')
    dll=a.out.parent/('208_packed_mkl.dll' if a.backend=='mkl' else '208_packed_lut.dll')
    dll.parent.mkdir(parents=True,exist_ok=True)
    vc=m203.visual_studio_dev_cmd()
    handles=[]
    if a.backend=='mkl':
        lib,handles,dirs=m203.mkl_windows_files()
        m203.build_windows_mkl(src/'packed_mkl_tiled_cpu.cpp',dll,lib,vc)
    else:
        build_lut(Path(__file__).resolve().parent.parent/'lut/208_ternary_group4_lut.cpp',dll,vc)
    class Runtime:
        pf=ctypes.POINTER(ctypes.c_float);pu=ctypes.POINTER(ctypes.c_uint8);pi=ctypes.POINTER(ctypes.c_int32)
        def __init__(self,path,threads):self.lib=ctypes.CDLL(str(path.resolve()));self.threads=threads
    rt=Runtime(dll,a.threads)
    if a.backend=='mkl':m199.bind_mkl(rt)
    else:
        rt.mkl_run=rt.lib.sutradhar_packed_lut
        rt.mkl_run.argtypes=[rt.pf,rt.pu,rt.pf,rt.pi,rt.pf,rt.pf,ctypes.c_int64,ctypes.c_int64,ctypes.c_int64,ctypes.c_int64,ctypes.c_int,ctypes.c_int]
        rt.mkl_run.restype=ctypes.c_int
    start=time.perf_counter()
    pack=torch.load(a.packed,map_location='cpu',mmap=True,weights_only=False)
    if pack.get('format')!=m186.FORMAT or int(pack.get('checkpoint_step',-1))!=77420:raise RuntimeError('Pack invalid')
    if len(pack['packed_bitlinear'])!=64 or len(pack['other_model_tensors_fp32'])!=67:raise RuntimeError('Tensor count invalid')
    if any(pack['schedule'].get(k)!=v for k,v in m186.SCHED.items()):raise RuntimeError('Schedule mismatch')
    m186.PackedBitLinear._diagnostic_tile_rows=a.tile_rows
    m186.PackedBitLinear.forward=m199.compiled_tiled_mkl_forward
    with torch.device('meta'):model=SutradharBitNet(Config(**pack['config']))
    names={name+'.weight' for name,mod in model.named_modules() if isinstance(mod,BitLinear)}
    if set(pack['packed_bitlinear'])!=names:raise RuntimeError('Packed names mismatch')
    for name in sorted(names):
        bits=name.removesuffix('.weight').split('.');parent=model
        for part in bits[:-1]:parent=getattr(parent,part)
        old=getattr(parent,bits[-1])
        setattr(parent,bits[-1],m186.PackedBitLinear(name,old,pack['packed_bitlinear'][name],rt))
    model.load_state_dict(pack['other_model_tensors_fp32'],strict=True,assign=True)
    model.eval().requires_grad_(False)
    m186.install_gqa_sdpa_compat()
    if refs.shape[1]!=int(pack['config']['vocab_size']):raise RuntimeError('Vocab mismatch')
    print('MODEL_LOADED',a.backend,round(time.perf_counter()-start,2),'seconds',flush=True)
    report=[]
    with torch.inference_mode():
        for i in range(a.cases):
            t=time.perf_counter()
            output=model(torch.from_numpy(ids[i:i+1].copy()).to(torch.long))[:,-1,:].contiguous().numpy()[0]
            ref=refs[i]
            if not np.isfinite(output).all() or not np.isfinite(ref).all():raise RuntimeError('Non-finite logits')
            diff=np.abs(output-ref);bound=np.float32(3e-4)+np.float32(3e-4)*np.abs(ref)
            ratio=diff/np.maximum(bound,np.float32(1e-30))
            status='PASS' if np.all(diff<=bound) else 'FAIL'
            rr={'case':i,'status':status,'max_abs_logit_error':float(diff.max()),'max_tolerance_ratio':float(ratio.max()),'argmax_dense':int(ref.argmax()),'argmax_backend':int(output.argmax()),'greedy_match':bool(ref.argmax()==output.argmax()),'top5_match':bool(np.array_equal(np.argsort(ref)[-5:][::-1],np.argsort(output)[-5:][::-1])),'seconds':round(time.perf_counter()-t,3)}
            report.append(rr);print('CASE',json.dumps(rr),flush=True)
    status='PASS' if len(report)==a.cases and all(r['status']=='PASS' and r['greedy_match'] for r in report) else 'FAIL'
    record={'status':status,'backend':a.backend,'cases':report,'checkpoint_sha256':meta['checkpoint_sha256'],
            'golden_meta':meta,'golden_sha256':digest(a.golden),'atol':3e-4,'rtol':3e-4,
            'note':'Independent Windows runtime vs DGX dense-golden last-token logits, not an all-input guarantee. LUT is experimental and not official T-MAC.'}
    a.out.write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    print('WINDOWS_PARITY_SUMMARY',status,'CASES',len(report),'MAX_RATIO',max(r['max_tolerance_ratio'] for r in report),'BACKEND',a.backend,'REPORT',a.out,flush=True)
    if status!='PASS':sys.exit(2)
if __name__=='__main__':main()
