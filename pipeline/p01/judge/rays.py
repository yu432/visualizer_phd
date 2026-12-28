"""Pixel centres in native COLMAP coordinates, with radial distortion."""
import ctypes as ct, subprocess, numpy as np
from pathlib import Path
from functools import lru_cache
@lru_cache
def library():
    src=Path(__file__).with_suffix('.cpp')
    dest=src.with_name('lib_rays.so')
    if not dest.exists() or dest.stat().st_mtime<max(p.stat().st_mtime for p in (src,src.with_name('visible.cpp'))):
        subprocess.run(['c++','-O3','-std=c++17','-shared','-fPIC',str(src),'-o',str(dest)],check=True)
    fn=ct.CDLL(str(dest.resolve())).silhouette
    p=ct.c_void_p
    fn.argtypes=[p,p,ct.c_int,p,ct.c_int,ct.c_int,p];fn.restype=None
    return fn
def silhouette(V,F,cam):
    f=np.ascontiguousarray(F,dtype='i4')
    v=np.ascontiguousarray(V,dtype='d')
    K=np.ascontiguousarray(cam,dtype='d')
    focal,cx,cy,k,w,h=K
    assert -.12 < k*((max(cx,w-cx)/focal)**2+(max(cy,h-cy)/focal)**2) < .12
    assert v[:,2].max()<100 and f.min()>=0 and f.max()<len(v)
    out=np.zeros((int(h),int(w)),np.uint8)
    library()(v.ctypes.data,f.ctypes.data,len(f),K.ctypes.data,int(w),int(h),out.ctypes.data)
    return out
