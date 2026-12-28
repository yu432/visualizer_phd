from pose import *
def lock(key,mode):
 folder,r,db=material(key,mode)
 file=folder/'result.npz'
 d=np.load(file);V,F,M,A=[d[k] for k in ('V','F','M','axes')]
 assert np.isfinite(V).all() and V.shape[1]==3 and F.shape[1]==3 and len(F)==len(M)
 assert F.min()>=0 and F.max()<len(V) and M.max()<=10 and M.min()>=0
 assert np.allclose(A@A.T,np.eye(3),atol=.002) and np.linalg.det(A)>.99
 path=Path('judge')/(key+'_'+mode);path.mkdir(exist_ok=True)
 frozen={'result':hashes([file])['result.npz'],'photos':hashes(Path('train',key).glob('*.jpg')),'cameras':hashes((folder/files[key][0]).glob('*.bin'))}
 dest=path/'frozen.json'
 if dest.exists():assert json.loads(dest.read_text())==frozen,'frozen inputs changed'
 else:dest.write_text(json.dumps(frozen,indent=2)+'\n')
 print(key,mode,len(V),len(F),np.ptp(V@A.T,0),r.num_reg_images(),frozen['result'][:14])
if __name__=='__main__':lock(*sys.argv[1:])
