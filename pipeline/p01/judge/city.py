from pathlib import Path
from reference import *
import json,hashlib
def matrix(source):
 src=Path(source);folder=Path('web/gold-coast/pair')
 data=json.loads((folder/'data.json').read_text())
 t=np.asarray(data['methods']['plain']['gt']['rigid'])
 with src.open('rb') as f:
  nv,nt=np.fromfile(f,'<u4',2);V=np.fromfile(f,'<f4',nv*3).reshape(-1,3)
 O,R,D=box(V)
 a=R.T@rot(t[0]);b=(-O@R.T-t[1:])@rot(t[0])
 payload=dict(matrix=a.tolist(),shift=b.tolist(),reference_sha256=hashlib.sha256(src.read_bytes()).hexdigest())
 (folder/'city.json').write_text(json.dumps(payload,indent=2)+'\n')
if __name__=='__main__':matrix(sys.argv[1])
