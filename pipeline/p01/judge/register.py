"""Post-freeze 4-DOF ICP. Select using only the registration sets, never the F1 queries."""
from scipy.spatial import cKDTree
import numpy as np
from reference import rot

def fit(X,tree,L,init,steps):
    t=init.copy()
    for i in range(steps):
        Q=X@rot(t[0]).T+t[1:]
        d,j=tree.query(Q,workers=2)
        weights=1./(1+(d/(L*max(.006,.06*.88**i)))**2)
        weights/=weights.sum()
        P=tree.data[j]
        c=weights@X;g=weights@P;u=X-c;v=P-g
        # The convention here is a clockwise yaw.
        angle=-np.arctan2(weights@(u[:,0]*v[:,1]-u[:,1]*v[:,0]),
                          weights@(u[:,0]*v[:,0]+u[:,1]*v[:,1]))
        new=np.r_[angle,g-rot(angle)@c]
        change=np.max(abs(new-t))
        t=new
        if change<1.e-6:break
    cost=np.minimum(tree.query(X@rot(t[0]).T+t[1:],workers=2)[0],.04*L).mean()
    return float(cost),t

def registration(X,Y,L):
    tree=cKDTree(Y)
    starts=[np.array([a,0.,0.,0.]) for a in (0.,np.pi)]
    old=min((fit(X,tree,L,t,42) for t in starts),key=lambda p:p[0])
    # Additional starts anchor four robust plan corners and an upper height.
    # Same protocol for each building and variant, with a fixed-size coarse phase.
    lo,hi=np.quantile(Y,[.01,.99],axis=0)
    bounds=np.stack([lo,hi])
    coarse=cKDTree(Y[::6])
    proposals=[]
    for start in starts:
        xbounds=np.quantile(X@rot(start[0]).T,[.01,.99],axis=0)
        offsets=bounds-xbounds
        for i,j in [(0,0),(0,1),(1,0),(1,1)]:
            seed=np.array([start[0],offsets[i,0],offsets[j,1],offsets[1,2]])
            proposals.append(fit(X[::4],coarse,L,seed,24))
    seed=min(proposals,key=lambda p:p[0])[1]
    extra=fit(X,tree,L,seed,42)
    best=min([old,extra],key=lambda p:p[0])
    return best[1],dict(two_start_rigid=old[1].tolist(),two_start_cost=old[0],
                        extra_rigid=extra[1].tolist(),extra_cost=extra[0],cost=best[0])
