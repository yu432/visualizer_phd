"""Load the simultaneous control sealed before unblinding. No mesh reconstruction here."""
from pathlib import Path
import hashlib,numpy as np,json
def build(key):
 folder=Path('agents',key+'_depth')
 p=folder/'control.npz'
 manifest=json.loads((folder/'SEALED.json').read_text())
 assert hashlib.sha256(p.read_bytes()).hexdigest()==manifest['control.npz']
 with np.load(p) as d:return {k:d[k] for k in ['V','F','M','axes']}
