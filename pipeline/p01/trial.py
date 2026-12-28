"""P01 launcher. Verify the public precommit and all six seals before evaluation."""
import argparse, hashlib, json, subprocess, sys, shutil, os, sqlite3
from pathlib import Path
from PIL import Image
import numpy as np

HERE=Path(__file__).resolve().parent
os.chdir(HERE)
DIGEST='aaf843c1429ad63decb2200e72aecb8f92befb5da01312a9d46ecd408495f700'
SFM={'barn':'loop6/0','gold':'best','rein':'ring/0'}
DB={'barn':'loop6/local.sqlite','gold':'db.sqlite','rein':'ring/local.sqlite'}

def digest(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def launches():
    for i,name in enumerate(Path('order.txt').read_text().splitlines(),1):
        yield name,Path('slots',str(i))

def check_inputs():
    plan=Path('locked/inputs.sha256.json')
    if digest(plan)!=DIGEST:raise ValueError('Changed protocol manifest')
    for p,h in json.loads(plan.read_text()).items():
        if digest(p)!=h:raise ValueError('Changed input '+p)
    for key in SFM:
        split=json.loads(Path(key+'.json').read_text())
        groups=[]
        for folder,role in [('train','train'),('eval','test')]:
            actual={p.name:digest(p) for p in Path(folder,key).glob('*.jpg')}
            assert actual=={k:r['hash'] for k,r in split.items() if r['role']==role}
            groups.extend(actual.values())
            for p in Path(folder,key).glob('*.jpg'):
                with Image.open(p) as im: assert not im.getexif() and not im.info.get('xmp')
        assert len(set(groups))==len(groups)
    for name,slot in launches():
        key,arm=name.split('_')
        expected={f.name:digest(f) for f in Path('train',key).glob('*.jpg')}
        assert expected=={p.name:digest(p) for p in (slot/'train'/key).glob('*.jpg')}
        for p in (slot/'kit').iterdir():
            if p.is_file():assert digest(p)==digest(Path('kit')/p.name)
        assert not (slot/'eval').exists() and not (slot/'judge').exists()
    print('Protocol, splits, work assignments and model inputs checked.',flush=True)

def sealed(root,name,full=True):
    path=root/'SEALED.json'
    if not path.is_file():raise RuntimeError('Not sealed: '+name)
    record=json.loads(path.read_text())
    key,arm=name.split('_')
    assert {'result.npz','model.py','RUN.txt','photos.json','note.json'}<=set(record)
    if arm=='depth':assert {'pred.npz','dense.npz','depth.npz','control.npz'}<=set(record)
    for rel,h in record.items():
        if not full and rel in ('dense.npz','depth.npz'):continue
        if digest(root/rel)!=h:raise ValueError(f'Broken seal: {name}/{rel}')
    expected={p.name for p in Path('train',key).glob('*.jpg')}
    photos=json.loads((root/'photos.json').read_text())
    assert photos=={f:digest(Path('train',key,f)) for f in expected}
    report=dict(seal=digest(path),final=record['result.npz'],n=len(photos))
    if full:
        with sqlite3.connect('file:'+str(root/DB[key])+'?mode=ro',uri=True) as con:
            assert not con.execute('select count(*) from pose_priors').fetchone()[0]
            assert expected=={r[0] for r in con.execute('select name from images')}
        report['prior_rows']=0
    if arm=='depth':
        for f in (['pred.npz','depth.npz'] if full else ['pred.npz']):
            with np.load(root/f) as d: assert sorted(d['names'])==sorted(expected)
        if full:
            with np.load(root/'dense.npz') as cloud:
                assert set(np.unique(cloud['ids'])) <= {int(s[:-4]) for s in expected}
        report['control']=record['control.npz']
    else:
        for f in ['pred.npz','depth.npz','dense.npz','control.npz']:assert not (root/f).exists()
    return report

def close():
    check_inputs()
    inputs={name:slot/'agents'/name for name,slot in launches()}
    missing=[name for name,f in inputs.items() if not (f/'SEALED.json').exists()]
    if missing:raise RuntimeError('Scoring locked. Waiting for '+', '.join(missing))
    reports={name:sealed(f,name) for name,f in inputs.items()}
    for name,f in inputs.items():
        key,arm=name.split('_');dest=Path('agents',name);dest.mkdir(exist_ok=True)
        files=set(json.loads((f/'SEALED.json').read_text())) | {'SEALED.json','assignment.txt',DB[key]}
        for rel in files:
            src=f/rel
            if src.is_symlink() or not src.resolve().is_relative_to(f.resolve()):raise ValueError(rel)
            (dest/rel).parent.mkdir(parents=True,exist_ok=True)
            if not (dest/rel).exists():shutil.copyfile(src,dest/rel)
        assert reports[name]==sealed(dest,name)
    manifest=Path('locked/runs.json')
    if manifest.exists():assert json.loads(manifest.read_text())==reports
    else:manifest.write_text(json.dumps(reports,indent=2)+'\n')
    print('All six sealed. SHA-256:',digest(manifest),flush=True)

def score(key,full=True):
    check_inputs()
    reports=json.loads(Path('locked/runs.json').read_text())
    assert set(reports)=={n for n,_ in launches()}
    for name,entry in reports.items():
        for field,d in sealed(Path('agents',name),name,full).items():assert entry[field]==d
    def run(script,*args):
        subprocess.run([sys.executable,'-B','judge/'+script+'.py',*args],check=True)
    for arm in ('plain','depth'):run('freeze',key,arm)
    run('metrics',key)
    if key=='gold':run('city','judge/gold-city.bin')
    if full:run('evidence',key)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['inputs','seal','score','replay'])
    p.add_argument('scene',nargs='?',choices=list(SFM))
    a=p.parse_args()
    if a.action=='inputs':check_inputs()
    elif a.action=='seal':close()
    else:
        if not a.scene:p.error('Supply scene')
        score(a.scene,full=a.action=='score')
