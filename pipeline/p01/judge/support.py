"""Independent support clouds for surface scores. Same areal sampling rate on every mesh."""
from pathlib import Path
from reference import box, external
import hashlib, numpy as np

DENSITY=400   # random samples per square metre before the external-visibility test

def city(filename):
    with open(filename,'rb') as f:
        nv,nt=np.fromfile(f,'<u4',2)
        V=np.fromfile(f,'<f4',nv*3).reshape(-1,3)
        t=np.fromfile(f,'u1',nt*16).reshape(-1,16)
    F=t[:,:12].copy().view('<u4').reshape(-1,3)
    origin,R,D=box(V)
    return (V-origin)@R.T,F[t[:,12]!=2],D.max()

def support(V,F,L,seed):
    V=np.ascontiguousarray(V,dtype='d');F=np.ascontiguousarray(F,dtype='i4')
    # No score, pose, reference mapping or query point enters this cache.
    h=hashlib.sha256()
    for x in (V,F,np.array([L,DENSITY,seed],dtype='d')): h.update(x.tobytes())
    for name in ('support.py','surface.py','visible.cpp'):
        h.update(Path(__file__).with_name(name).read_bytes())
    cache=Path('judge/support-cache');cache.mkdir(exist_ok=True)
    path=cache/(h.hexdigest()+'.npy')
    if path.is_file():return np.load(path,mmap_mode='r')
    a,b,c=V[F].transpose(1,0,2)
    area=np.linalg.norm(np.cross(b-a,c-a),axis=1)/2
    N=int(np.ceil(area.sum()*DENSITY))
    prob=area/area.sum()
    rng=np.random.default_rng(seed)
    chunks=[]
    for start in range(0,N,500000):
        n=min(500000,N-start)
        idx=rng.choice(len(F),n,p=prob)
        u,v=rng.random((2,n,1))
        high=u+v>1
        u[high]=1-u[high];v[high]=1-v[high]
        points=(1-u-v)*a[idx]+u*b[idx]+v*c[idx]
        chunks.append(external(V,F,points,L))
        print('support',seed,start+n,N,'visible',len(chunks[-1]),flush=True)
    points=np.vstack(chunks)
    np.save(path,points)
    return points
