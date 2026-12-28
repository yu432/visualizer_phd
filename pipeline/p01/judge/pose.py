from pathlib import Path
import numpy as np,cv2,pycolmap as pc, sys,hashlib,json
from functools import lru_cache
cv2.setNumThreads(1)
def seed():
 pc.set_random_seed(37);cv2.setRNGSeed(37)
files={'barn':('loop6/0','loop6/local.sqlite'),'rein':('ring/0','ring/local.sqlite'),'gold':('best','db.sqlite')}
def hashes(paths):
 return {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(paths)}
def material(key,mode):
 folder=Path(f'agents/{key}_{mode}')
 loc,db=files[key]
 assert hashes(Path(f'train/{key}').glob('*.jpg'))==json.loads((folder/'photos.json').read_text())
 model=pc.Reconstruction(folder/loc)
 return folder,model,folder/db
def extract(key):
 seed()
 token=hashlib.sha256(json.dumps(hashes(Path('eval',key).glob('*.jpg')),sort_keys=True).encode()).hexdigest()[:16]
 dbase=Path(f'judge/{key}_sift_{token}.db')
 if not dbase.exists():
  ex=pc.FeatureExtractionOptions();ex.num_threads=2;ex.sift.max_num_features=5300;ex.max_image_size=2048
  pc.extract_features(dbase,Path('eval')/key,camera_mode=pc.CameraMode.SINGLE,extraction_options=ex,device=pc.Device.cpu)
 return pc.Database.open(dbase)
def camera(r):
 cam=next(iter(r.cameras.values()))
 f,cx,cy,k=cam.params
 return np.r_[f,cx,cy,k,cam.width,cam.height]
def estimate(key,mode):
 seed()
 folder,r,db=material(key,mode)
 out=Path(f'judge/{key}_{mode}');out.mkdir(exist_ok=True)
 file=out/'poses_rgb.json'
 digest=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
 train_hash=hashes(Path('train',key).glob('*.jpg'))
 test_hash=hashes(Path('eval',key).glob('*.jpg'))
 assert not set(train_hash)&set(test_hash) and not set(train_hash.values())&set(test_hash.values())
 assert sorted(i.name for i in r.images.values())==sorted(train_hash)
 identity=dict(protocol='rgb-sift-pnp-v2',train=train_hash,test=test_hash,
               cameras=hashes((folder/files[key][0]).glob('*.bin')),code=digest(Path(__file__)))
 stamp=out/'poses_rgb_manifest.json'
 if file.exists() and stamp.exists():
  assert json.loads(stamp.read_text())==dict(identity,poses=digest(file)),'Stale or modified pose cache'
  rows=json.loads(file.read_text())
  assert sorted(rows)==sorted([*train_hash,*test_hash])
  assert all(rows[name]['test']==(name in test_hash) for name in rows)
  return rows
 test=extract(key);train=pc.Database.open(db); f,cx,cy,k,w,h=camera(r)
 K=np.array([[f,0,cx],[0,f,cy],[0,0,1]]); D=np.r_[k,0.,0.,0.]
 rows={};imgs=sorted(r.images.values(),key=lambda i:i.name)
 assert sorted(im.name for im in test.read_all_images())==sorted(test_hash)
 assert sorted(im.name for im in train.read_all_images())==sorted(train_hash)
 assert train.num_pose_priors()==0
 for im in imgs:
  rows[im.name]=dict(E=im.cam_from_world().matrix().tolist(),test=False)
 # Store one vector per track, its mean across all local views.
 pts={j:i for i,j in enumerate(sorted(q for q,p in r.points3D.items() if p.error<2.0 and p.track.length()>=2))}
 X=np.stack([r.points3D[q].xyz for q in pts])
 reps=np.zeros((len(pts),128),'f')
 for im in imgs:
  des=train.read_descriptors(im.image_id).data.astype('f')
  ij=np.array([(j,pts[p.point3D_id]) for j,p in enumerate(im.points2D) if p.has_point3D() and p.point3D_id in pts])
  np.add.at(reps,ij[:,1],des[ij[:,0]])
 reps*=512/np.maximum(np.linalg.norm(reps,axis=1,keepdims=True),1e-7)
 flann=cv2.FlannBasedMatcher(dict(algorithm=1,trees=6),dict(checks=96));flann.add([reps]);flann.train()
 for im in sorted(test.read_all_images(),key=lambda i:i.name):
  assert im.name not in rows
  xy=test.read_keypoints(im.image_id)[:,:2]
  desc=test.read_descriptors(im.image_id).data.astype('f')
  xy=xy.astype(float)
  a=flann.knnMatch(desc,k=2)
  q={};ok=False
  for ratio in (.78,.88):
   used=set();ids=[];obs=[]
   for first,second in sorted(a,key=lambda x:x[0].distance):
    if first.trainIdx in used or first.distance>=second.distance*ratio:continue
    used.add(first.trainIdx);ids.append(first.trainIdx);obs.append(first.queryIdx)
   if len(ids)<12:continue
   P=X[ids];uv=xy[obs]
   ret,rv,tv,ix=cv2.solvePnPRansac(P,uv,K,D,iterationsCount=5000,reprojectionError=4.,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
   if not ret or len(ix)<12:continue
   keep=ix.ravel()
   rv,tv=cv2.solvePnPRefineLM(P[keep],uv[keep],K,D,rv,tv)
   errors=np.linalg.norm(cv2.projectPoints(P[keep],rv,tv,K,D)[0][:,0]-uv[keep],axis=1)
   med=float(np.median(errors));R=cv2.Rodrigues(rv)[0]
   if med>3 or np.mean(((P[keep]@R.T)+tv.T)[:,2]>0)<.98:continue
   q=dict(E=np.column_stack([R,tv]).tolist(),inliers=len(keep),median=med,ratio=ratio)
   ok=True;break
  rows[im.name]=dict(test=True,**q)
  print(key,mode,im.name,len(used),q.get('inliers'),q.get('median'),flush=True)
 file.write_text(json.dumps(rows,indent=1))
 stamp.write_text(json.dumps(dict(identity,poses=digest(file)),indent=1)+'\n')
 return rows
if __name__=='__main__':
 if len(sys.argv)==1:
  for key in files:extract(key)
 else:estimate(*sys.argv[1:])
