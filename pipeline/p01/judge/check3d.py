"""Condition on the one permitted length. Register on a disjoint subset, measure on visible surfaces."""
from scipy.spatial import cKDTree
import numpy as np
from reference import rot, external, sample
from support import support, city, DENSITY
N=50000
K=8500

def rates(forward,reverse,L):
    out={'median':float(np.median(forward)),'reverse':float(np.median(reverse)),'n':len(forward)}
    assert len(reverse)==len(forward)==N
    for suffix,lim in [('',.01*L),('_10cm',.10)]:
        p=float(np.mean(forward<lim));r=float(np.mean(reverse<lim))
        out.update({'p'+suffix:p,'r'+suffix:r,'f1'+suffix:2*p*r/max(1.e-12,p+r)})
    return out

def distances(queries,target):
    return cKDTree(target).query(queries,workers=2)[0]

def reference_targets(key,ref,L):
    if key=='gold':
        v,f,longest=city('judge/gold-city.bin')
        assert abs(longest-L)<1.e-6
        target=support(v,f,longest,812)
    else:target=ref
    # Identical underlying geometry, different points. Ground truth against itself.
    a,b=ref[:N],ref[N:2*N]
    old=rates(distances(a,b),distances(b,a),L)
    q=target if key=='gold' else ref[2*N:]
    selftest=rates(distances(a,q),distances(b,q),L)
    print('self test',key,old['f1_10cm'],selftest['f1_10cm'],len(target),flush=True)
    return target,dict(sparse_self=old,dense_self=selftest,support_count=len(target),
        density_per_m2=DENSITY,threshold_10cm_m=.10,registration_query_count=K)

def compare(W,F,L,ref,target,align,visible=None):
    if visible is None:visible=external(W,F,sample(W,F,300000,22),L)
    assert len(visible)>=N+K and len(ref)>=2*N
    # Use neither set of evaluation queries to estimate the 4 registration parameters.
    t,reg=align(visible[:K],ref[N:],L)
    dst=support(W,F,L,811)
    def check(transform,sub):
        model=visible[K:K+N]@rot(transform[0]).T+transform[1:]
        back=(ref[:N]-transform[1:])@rot(transform[0])
        return rates(distances(model,target[::sub]),distances(back,dst[::sub]),L)
    out=check(t,1)
    old=np.asarray(reg['two_start_rigid'])
    reg['two_start']=dict(out) if np.array_equal(old,t) else check(old,1)
    out.update(rigid=t.tolist(),registration=reg,support_count=len(dst),half_density=check(t,2))
    model=visible[K:K+N]@rot(t[0]).T+t[1:]
    out['sparse_same_fit']=rates(distances(model,ref[:N]),distances(ref[:N],model),L)
    return out
