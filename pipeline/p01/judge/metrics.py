from freeze import *
from rays import silhouette
from ablate import build as ablation
from check3d import reference_targets,compare,rates,distances
from reference import box,rot,sample,external
from scipy.spatial import cKDTree
from scipy.optimize import least_squares
import trimesh as tr
palette=['efdfc6','596f84','3c7281','935f43','4a4847','ac633c','a69b8d','96a1a4','faf6e8','be8966','293639']
links={'barn':'barn','rein':'rein','gold':'gold-coast'}
def read(key,mode):
 folder,r,db=material(key,mode)
 d=np.load(folder/'result.npz')
 V,F,M,A=[d[k] for k in ('V','F','M','axes')]
 return V.astype(float),F.astype(int),M.astype(int),A.astype(float),camera(r)
def segment(key,mode,control=None):
 lock(key,mode)
 V,F,M,A,cam=read(key,mode)
 f,cx,cy,k,w,h=cam
 if control is not None:V,F=control['V'],control['F']
 poses=estimate(key,mode)
 # Refuse to silently average a subset when either method fails localization.
 assert all('E' in q for q in poses.values())
 label_file=Path(f'judge/{key}-labels.json')
 manifest=dict(line.split() for line in Path('judge/labels.sha256').read_text().splitlines())
 assert hashlib.sha256(label_file.read_bytes()).hexdigest()==manifest[str(label_file)]
 labels=json.loads(label_file.read_text())
 assert all(poses[f'{int(j):04d}.jpg']['test'] for j in labels)
 rows={}
 for name,value in poses.items():
  if 'E' not in value:continue
  E=np.array(value['E']);x=V@E[:,:3].T+E[:,3]
  z=x[:,2]
  xy=x[:,:2]/np.maximum(z,1.e-4)[:,None]
  xy=np.clip(xy,-5,5)
  pix=xy*(1+k*(xy*xy).sum(1)[:,None])*f+[cx,cy]
  inside=(z>0)
  if not inside.any():continue
  rect=np.stack([pix[inside].min(0),pix[inside].max(0)]).clip(0,[w,h])
  rows[name]={'box':rect.round(1).tolist()}
  j=str(int(name.split('.')[0]))
  if j not in labels:continue
  assert value['test']
  gt=labels[j]
  truth=np.zeros((int(h),int(w)),np.uint8)
  flag=truth.copy();mask=truth.copy()
  cv2.fillPoly(truth,[np.array(gt['polygon'],np.int32)],1)
  for p in gt['ignore']:cv2.fillPoly(flag,[np.array(p,np.int32)],1)
  mask=silhouette(x,F,cam)
  def measure(target):
   I=(mask&target)&(flag==0);U=(mask|target)&(flag==0)
   return float(I.sum()/max(1,U.sum()))
  kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
  rows[name].update(iou=measure(truth),eroded=measure(cv2.erode(truth,kernel)),
                    dilated=measure(cv2.dilate(truth,kernel)))
  if control is not None:continue
  path=Path(f'judge/{key}_{mode}/{name}')
  im=cv2.imread(str(Path('eval')/key/name))
  cv2.polylines(im,[np.array(gt['polygon'],np.int32)],True,(50,210,250),3)
  edges=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0];cv2.drawContours(im,edges,-1,(250,221,5),2)
  cv2.imwrite(str(path),cv2.resize(im,(800,int(800*h/w))))
 assert sum('iou' in row for row in rows.values())==len(labels)
 if control is not None:return rows
 out=Path(f'judge/{key}_{mode}')
 (out/'frames.json').write_text(json.dumps(rows,indent=1))
 print(key,mode,'IoU',[(n,row['iou']) for n,row in rows.items() if 'iou' in row])
 return rows
def paired(a,b):
 keys=sorted(k for k,v in a.items() if 'iou' in v)
 assert keys==sorted(k for k,v in b.items() if 'iou' in v)
 out={'ids':keys}
 for label in ('iou','eroded','dilated'):
  delta=np.array([b[k][label]-a[k][label] for k in keys])*100
  out[label]=dict(median_pp=float(np.median(delta)),positive=int((delta>0).sum()),
    negative=int((delta<0).sum()),ties=int((delta==0).sum()),
    min_pp=float(delta.min()),max_pp=float(delta.max()),
    leave_one_out_pp=[float(np.median(np.delete(delta,i))) for i in range(len(keys))])
 return out

from register import registration
def align(X,Y,L):
 return registration(X,Y,L)[0]
def writebin(path,V,F,M):
 with open(path,'wb') as f:
  np.array([len(V),len(F)],'<u4').tofile(f);V.astype('<f4').tofile(f);F.astype('<u4').tofile(f);M.astype('u1').tofile(f)
def process(key):
 for mode in ('plain','depth'):lock(key,mode)
 out=Path('web')/links[key]/'pair';out.mkdir(exist_ok=True,parents=True)
 gt=key!='rein'
 if gt:
  ref=np.load(f'judge/{key}-reference.npz')
  D,Y=ref['D'],ref['X']
  L=round(float(D.max()),6)
  surface=ref["visible"]
  surface=surface[np.random.default_rng(18).permutation(len(surface))]
  # Show the same full-height reference that is sampled for the score.
 else:L=1.
 summary=dict(key=key,length=L,metric=gt,methods={},frames={},labels=json.load(open(f'judge/{key}-labels.json')))
 if gt:
  summary['evaluation']=dict(scope='full_height_exterior',samples=50000,threshold_m=L*.01,reference_points=len(surface),height_cutoff_m=None)
  target,diag=reference_targets(key,surface,L)
  summary['evaluation'].update(diag)
 summary['protocol']='independent-prospective-01'
 summary['localization']='sift_rgb_without_masks'
 summary['silhouette']='pixel_center_rays_simple_radial'
 control=ablation(key)
 control_rows=segment(key,'depth',control)
 results={}
 train=list((Path('train')/key).glob('*.jpg'))
 test=list((Path('eval')/key).glob('*.jpg'))
 for p in test+train:
  im=cv2.imread(str(p))
  h,w=im.shape[:2]
  size=1440 if p in test else 1152
  cv2.imwrite(str(out/p.with_suffix('.webp').name),cv2.resize(im,(size,round(h*size/w)),interpolation=cv2.INTER_AREA),[cv2.IMWRITE_WEBP_QUALITY,86 if p in test else 76])
  summary['frames'][p.stem]=dict(test=p in test)
 for mode in ['plain','depth']:
  V,F,M,A,cam=read(key,mode)
  poses=estimate(key,mode)
  rows=segment(key,mode)
  results[mode]=rows
  Vloc=V@A.T
  O,R,D=box(Vloc)
  # Display aligned to consistent building headings without access to any reference trajectory
  if abs(np.linalg.det(R)-1)>1e-4:raise ValueError()
  H=R@A
  s=L/(D.max() if gt else D[0])
  W=(Vloc-O)@R.T*s
  C={n:-(np.array(q['E'])[:,:3].T@np.array(q['E'])[:,3]) for n,q in poses.items() if 'E' in q}
  if mode=='plain':
   before={n:(H@c-R@O)*s for n,c in C.items() if not poses[n]['test']}
   sign=1
  else:
   sign=1 if np.median([np.dot(a[:2],((H@C[n]-R@O)*s)[:2]) for n,a in before.items() if n in C])>0 else -1
  J=np.diag([sign,sign,1]);H=J@H;W=W@J
  center=J@R@O
  values=[row['iou'] for row in rows.values() if 'iou' in row]
  data=dict(dims=(D*s).round(6).tolist(),factor=s,vertices=len(V),faces=len(F),iou=float(np.median(values)),tested=len(values),train=sum(not q['test'] for q in poses.values()),registered=sum(q['test'] and 'E' in q for q in poses.values()),cam=cam.tolist(),sha=hashes([Path(f'agents/{key}_{mode}/result.npz')])['result.npz'])
  dense=Path(f'agents/{key}_{mode}/dense.npz')
  if mode=='depth' and dense.exists():
   with np.load(dense) as a:data['points']=len(a['X'])
  for name,q in poses.items():
   if 'E' not in q:continue
   E=np.array(q['E'])
   Q=E[:,:3]@H.T
   P=(H@C[name]-center)*s
   summary['frames'][name[:4]][mode]={'R':Q.round(9).ravel().tolist(),'C':P.round(8).tolist(),**{k:v for k,v in q.items() if k in ('median','inliers')},**rows.get(name,{})}
  writebin(out/(mode+'.bin'),W,F,M)
  mesh=tr.Trimesh(W,F,process=False)
  mesh.visual.face_colors=np.array([list(bytes.fromhex(x))+[255] for x in palette],np.uint8)[M]
  mesh.apply_transform(tr.transformations.rotation_matrix(-np.pi/2,[1,0,0]))
  mesh.export(out/(mode+'.glb'))
  if gt:
   X=sample(W,F,300000,22)
   # Compare full-height building surfaces. Exclude pavement at preparation,
   # not by clipping the registered meshes or the scores at a fixed height.
   visible=external(W,F,X,L)
   data['exterior_fraction']=len(visible)/len(X)
   data['gt']=compare(W,F,L,surface,target,registration,visible)
   if mode=='depth':
    # Same scale and frame as the positive control. Fit rigid alignment separately,
    # with identical settings, so neither mesh receives a privileged alignment.
    W0=(control['V']@A.T-O)@R.T*s@J
    control_gt=compare(W0,control['F'],L,surface,target,registration)
   t=np.array(data['gt']['rigid'])
   # Diagnostic only. Keep the registration fixed to the exterior fit.
   raw=X[:50000]@rot(t[0]).T+t[1:]
   data['all_faces']=rates(distances(raw,surface[:50000]),distances(surface[:50000],raw),L)
   data['all_faces']['diagnostic']='sparse_same_fit_with_hidden_model_faces'
   if mode=='plain':
    # Display reference in the coordinate system of the first prediction. No scores use this display projection.
    display=(surface-t[1:])@rot(t[0])
    display.astype('<f4').tofile(out/'gt.bin')
  meta=json.loads(Path(f'agents/{key}_{mode}/note.json').read_text())
  data['notes']={k:meta[k] for k in ['method','limits']}
  summary['methods'][mode]=data
  print(mode,data)
 assert len(summary['frames'])==len(train)+len(test)
 summary['counts']=[len(train),len(test)]
 summary['paired']=paired(results['plain'],results['depth'])
 check=paired(control_rows,results['depth'])
 check['control_sealed_before_scoring']=True
 check['zero_weight']={k:v for k,v in control_rows.items() if 'iou' in v}
 if gt:check['gt_zero_weight']=control_gt
 summary['direct']=check
 print('paired',key,summary['paired']['iou']['median_pp'],check['iou']['median_pp'])
 (out/'data.json').write_text(json.dumps(summary,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':
 if len(sys.argv)==3:segment(*sys.argv[1:])
 else:process(sys.argv[1])
