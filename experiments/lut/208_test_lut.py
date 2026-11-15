#!/usr/bin/env python3
"""Independent synthetic arithmetic tests of an experimental group4 ternary LUT C++ kernel.
Use --lib to specify compiled .dll or .so. This is NOT full-model equivalence.
"""
import argparse,ctypes,json,time
from pathlib import Path
import numpy as np

def main():
    p=argparse.ArgumentParser();p.add_argument('--lib',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();lib=ctypes.CDLL(str(a.lib.resolve()))
    cf=ctypes.POINTER(ctypes.c_float);cu=ctypes.POINTER(ctypes.c_uint8);ci=ctypes.POINTER(ctypes.c_int32)
    fn=lib.sutradhar_packed_lut
    fn.argtypes=[cf,cu,cf,ci,cf,cf,ctypes.c_int64,ctypes.c_int64,ctypes.c_int64,ctypes.c_int64,ctypes.c_int,ctypes.c_int]
    fn.restype=ctypes.c_int
    rng=np.random.default_rng(2082026)
    cases=[]
    for tokens,rows,width in ((1,12,64),(4,32,256),(8,64,2048)):
        q=rng.choice(np.array([-1,0,1],dtype=np.int8),size=(rows,width))
        code=np.where(q==-1,2,q).astype(np.uint8).reshape(rows,width//4,4)
        packed=(code[:,:,0] | (code[:,:,1]<<2) | (code[:,:,2]<<4) | (code[:,:,3]<<6)).reshape(-1).copy()
        scales=rng.uniform(0.002,0.1,size=rows).astype(np.float32)
        x=rng.normal(0,0.7,size=(tokens,width)).astype(np.float32)
        indices=np.sort(rng.choice(rows*width,size=min(24,rows*width),replace=False)).astype(np.int32)
        values=rng.normal(0,0.03,size=len(indices)).astype(np.float32)
        dense=q.astype(np.float32)*scales[:,None]
        dense.reshape(-1)[indices]=values
        y=np.zeros((tokens,rows),dtype=np.float32)
        t=time.perf_counter()
        rc=fn(x.ctypes.data_as(cf),packed.ctypes.data_as(cu),scales.ctypes.data_as(cf),
              indices.ctypes.data_as(ci),values.ctypes.data_as(cf),y.ctypes.data_as(cf),
              tokens,rows,width,len(indices),64,1)
        elapsed=time.perf_counter()-t
        if rc:raise RuntimeError(f'LUT kernel error code {rc}')
        ref=np.matmul(x.astype(np.float64),dense.astype(np.float64).T).astype(np.float32)
        err=np.abs(y-ref)
        bound=np.float32(3e-4)+np.float32(3e-4)*np.abs(ref)
        good=bool(np.all(err<=bound))
        record={'tokens':tokens,'rows':rows,'width':width,'status':'PASS' if good else 'FAIL',
                'max_abs_error':float(err.max()),'max_tolerance_ratio':float((err/bound).max()),'seconds':elapsed}
        print('LUT_ISOLATED_CASE',json.dumps(record),flush=True);cases.append(record)
    status='PASS' if all(v['status']=='PASS' for v in cases) else 'FAIL'
    report={'status':status,'cases':cases,'note':'Only small standalone matrix arithmetic. This is NOT full-model/Windows parity or T-MAC official.'}
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(report,indent=2)+'\n')
    print('LUT_ISOLATED_SUMMARY',status,flush=True)
    if status!='PASS':raise SystemExit(2)
if __name__=='__main__':main()
