from metrics import *
def points(key):
 out=Path('web')/links[key]/'pair'
 info=json.loads((out/'data.json').read_text())
 L=info['length']
 for mode in ('plain','depth'):
  lock(key,mode)
  folder,r,db=material(key,mode)
  # Reuse only the known map between this model and its own display frame.
  im=sorted(r.images.values(),key=lambda i:i.name)[0]
  q=info['frames'][im.name[:4]][mode]
  a=np.reshape(q['R'],(3,3)).T@im.cam_from_world().matrix()[:,:3]
  s=info['methods'][mode]['factor']
  def world(X):return (X-im.projection_center())@a.T*s+q['C']
  V=world(np.load(folder/'result.npz')['V'])
  if mode=='plain':
   X=np.array([p.xyz for p in r.points3D.values()]);rgb=np.array([p.color for p in r.points3D.values()])
  else:
   data=np.load(folder/'dense.npz');X=data['X'];rgb=data['rgb']
  # Selection only for display, after reconstruction. All mesh scoring is separate.
  P=world(X)
  keep=np.all((P>V.min(0)-.025*L)&(P<V.max(0)+.025*L),axis=1)
  i=np.flatnonzero(keep)
  if len(i)>95000:i=np.random.default_rng(24).choice(i,95000,replace=False)
  print(key,mode,len(X),len(i))
  info['methods'][mode]['cloud']={'all':len(X),'in_box':int(keep.sum()),'display':len(i)}
  B=np.zeros((len(i),10),np.uint8)
  B[:,:6]=np.rint(P[i]/L*24000).astype('<i2').view('u1').reshape(-1,6)
  B[:,6:9]=rgb[i].astype('u1')
  B.tofile(out/(mode+'-points.bin'))
 (out/'data.json').write_text(json.dumps(info,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':
 for key in sys.argv[1:]:points(key)
