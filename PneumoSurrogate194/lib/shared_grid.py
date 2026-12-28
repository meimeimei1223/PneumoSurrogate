"""One-process CT segmentation with optional local reuse of verified masks."""
import hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path
from importlib.metadata import version
import nibabel as nib
import numpy as np

def ensure(condition,msg):
    if not condition:
        raise ValueError(msg)

here=Path(__file__).resolve().parent
worker=here/'segment_once.py'
datasets=(291,292,293,294,295,298,299,315,343)
def digest(f):
    h=hashlib.sha256()
    with f.open('rb') as stream:
        for data in iter(lambda:stream.read(1<<20),b''):
            h.update(data)
    return h.hexdigest()

def signature(home,kit,d):
    # Fingerprint the prepared CT and local segmentation environment.
    results=home/'nnunet/results'
    weights={}
    for i in datasets:
        names=list(results.glob(f'Dataset{i}_*/**/fold_0/checkpoint_final.pth'))
        if len(names)!=1:
            raise ValueError(f'Expected one checkpoint for {i}')
        p=names[0]
        for f in [p,p.parents[1]/'dataset.json',p.parents[1]/'plans.json']:
            weights[str(f.relative_to(results))]=digest(f)
    return dict(format=2,driver=digest(kit/'run.py'),ct=digest(d/'ct.nii.gz'),det=digest(kit/'lib/ts_det.py'),
                controller=digest(here/'shared_grid.py'),worker=digest(worker),weights=weights,
                packages={p:version(p) for p in ('TotalSegmentator','nnunetv2','torch','nibabel','numpy','scipy','SimpleITK')})

def load_manifest(source,identity):
    if json.loads((source/'status.json').read_text())['status']!='ok':
        raise ValueError('Previous prediction not successful')
    meta=json.loads((source/'work/segments.json').read_text())
    if meta['identity']!=identity:
        raise ValueError('Source CT, model, or software mismatch')
    return meta['masks']


def shared_segment(d,im,home,env,tasks,reuse,reuse_tasks):
    t0=time.perf_counter()
    ensure(version('nnunetv2')=='2.7.0','Use nnunetv2==2.7.0 for the shared process')
    identity=signature(home,here.parent,d)
    reused=[]
    if reuse:
        source=reuse.resolve(strict=True)
        prev=load_manifest(source,identity)
        for task in tasks:
            if reuse_tasks and task not in reuse_tasks:
                continue
            f=source/'work'/(task+'.nii.gz')
            if task not in prev or not f.is_file():
                continue
            target=d/f.name
            shutil.copyfile(f,target)
            ensure(digest(target)==prev[task],f'Corrupt {task} cache')
            reused.append(task)
    todo=[t for t in tasks if t not in reused]
    print('Reuse',reused,'compute',todo,flush=True)
    if todo:
        subprocess.run([sys.executable,'-B',str(worker),str(here.parent),str(d),*todo],
                       cwd=d,env=env,stdin=subprocess.DEVNULL,check=True)
    masks={}
    for task in tasks:
        dest=d/(task+'.nii.gz')
        seg=nib.load(dest)
        ensure(im.shape==seg.shape and np.allclose(im.affine,seg.affine,atol=1e-4,rtol=0),
               f'Mask shape or affine mismatch: {task}')
        masks[task]=digest(dest)
    with (d/'segments.json').open('x',encoding='utf-8') as out:
        json.dump(dict(identity=identity,masks=masks,computed=todo,reused=reused,
                       seconds=time.perf_counter()-t0),out,indent=2)
