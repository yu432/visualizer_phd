"""External visibility, using only each mesh by itself. No registration or GT during this stage."""
import numpy as np, ctypes as ct, subprocess
from pathlib import Path
def external(V,F,X,L):
 src=Path(__file__).with_name('visible.cpp')
 dest=src.with_suffix('.so')
 if not dest.exists() or dest.stat().st_mtime < src.stat().st_mtime:
  subprocess.run(['c++','-O3','-std=c++17','-shared','-fPIC',str(src),'-o',str(dest)],check=True)
 fn=ct.CDLL(str(dest.resolve())).mask
 ptr=ct.c_void_p
 fn.argtypes=[ptr,ptr,ct.c_int,ptr,ct.c_int,ptr];fn.restype=None
 v=np.ascontiguousarray(V/L,dtype='d')
 t=np.ascontiguousarray(F,dtype=np.int32);p=np.ascontiguousarray(X/L,dtype='d')
 out=np.zeros(len(p),dtype='u1')
 fn(v.ctypes.data,t.ctypes.data,len(t),p.ctypes.data,len(p),out.ctypes.data)
 return X[out.astype(bool)]
