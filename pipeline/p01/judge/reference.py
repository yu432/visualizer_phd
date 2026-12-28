"""Reference preparation for post-freeze evaluation. Independent of the two predictors."""
import numpy as np,cv2,sys
from surface import external
from pathlib import Path
from plyfile import PlyData
from scipy import ndimage
from scipy.spatial import cKDTree
def rot(a):
 c=np.cos(a);s=np.sin(a)
 return np.array([[c,s,0],[-s,c,0],[0,0,1.]])
def box(P):
 centre,(a,b),degree=cv2.minAreaRect(cv2.convexHull(P[:,:2].astype('f')))
 R=rot(np.deg2rad(degree+(90 if b>a else 0)))
 D=np.array([max(a,b),min(a,b),np.ptp(P[:,2])])
 return np.r_[centre,P[:,2].min()],R,D
def sample(V,F,n,seed):
 rng=np.random.default_rng(seed)
 a,b,c=V[F].transpose(1,0,2)
 w=np.linalg.norm(np.cross(b-a,c-a),axis=1)
 i=rng.choice(len(F),n,p=w/w.sum())
 u,v=rng.uniform(size=(2,n,1))
 k=u+v>1;u[k]=1-u[k];v[k]=1-v[k]
 return a[i]+(b[i]-a[i])*u+(c[i]-a[i])*v
def barn(filename):
 c=PlyData.read(filename)['vertex'].data
 Z=c['z']
 hist,edges=np.histogram(Z[Z<=np.quantile(Z,.33)],bins=np.arange(np.floor(Z.min()),np.ceil(Z.max())+.05,.05))
 base=edges[hist.argmax()]+.025
 # Find the building away from the pavement and freeze its scale.
 z=Z>base+.5
 xy=np.stack([c[name][z] for name in ('x','y')],axis=1).astype('f')
 cell=np.floor(xy*10).astype(np.int32);cell-=cell.min(0);shape=cell.max(0)+1
 ids=cell[:,0]*shape[1]+cell[:,1]
 count=np.bincount(ids,minlength=int(np.prod(shape))).reshape(shape)
 labels,_=ndimage.label(count>=8,structure=np.ones((3,3)))
 winner=1+np.argmax(np.bincount(labels.ravel())[1:])
 use=labels.ravel()[ids]==winner
 xyz=np.c_[xy[use],Z[z][use]]
 O,R,D=box(xyz);O[2]=base
 X=(xyz-O)@R.T;D[2]=X[:,2].max()
 print('side',D[0],'max',D.max(),'ground',base)
 # Keep one point in each 4 cm cube. No model-specific cropping.
 ids=np.floor((X-X.min(0))/.04).astype(int)
 ids=ids@np.array([1000000,1000,1])
 _,pick=np.unique(ids,return_index=True)
 S=X[pick]
 # Drop isolated laser returns when displaying and scoring. L is already fixed.
 ij=np.floor((S-S.min(0))/.2).astype(int)
 bins=np.zeros(ij.max(0)+1,'u1');bins[tuple(ij.T)]=1
 components,n=ndimage.label(bins,np.ones((3,3,3)))
 ids=components[tuple(ij.T)]
 high=S[ids==np.argmax(np.bincount(ids))]
 # Recover the base from actual scan returns, with no prediction, extrapolation
 # or camera trajectory. Use the existing voxel grid to keep the density stable.
 near=~z
 low=(np.column_stack([c['x'][near],c['y'][near],Z[near]])-O)@R.T
 vox=np.floor((low-X.min(0))/.04).astype(np.int64)
 _,pick=np.unique(vox@np.array([1000000,1000,1]),return_index=True)
 low=low[pick]
 def walls(points,support,radius):
  distance=cKDTree(support[:,:2]).query(points[:,:2],distance_upper_bound=radius)[0]
  return points[np.isfinite(distance)]
 lower=walls(low[low[:,2]>.10],high[high[:,2]<1.5],.20)
 foot=walls(low[low[:,2]<=.10],lower[lower[:,2]<.30],.04)
 print('Barn scan, upper / lower / contact',len(high),len(lower),len(foot))
 return D,np.vstack([high,lower,foot])
def gold(filename):
 with open(filename,'rb') as f:
  n,m=np.fromfile(f,'<u4',2)
  V=np.fromfile(f,'<f4',n*3).reshape(-1,3);t=np.fromfile(f,'u1',m*16).reshape(-1,16)
 F=t[:,:12].copy().view('<u4').reshape(-1,3)
 O,R,D=box(V);v=(V-O)@R.T
 X=sample(v,F[t[:,12]!=2],350000,73)
 return D,X,external(v,F,X,D.max())
if __name__=='__main__':
 key=sys.argv[1]
 if key=='gold':L,Q,S=gold(sys.argv[2])
 else:L,Q=barn(sys.argv[2]);S=Q
 np.savez(f'judge/{key}-reference.npz',D=L,X=Q,visible=S)
 print(key,L,len(Q),len(S))
