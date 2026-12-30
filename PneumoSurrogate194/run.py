"""Predict point displacements from one preinsufflation CT volume."""
import os
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from importlib.metadata import version
import nibabel as nib
import numpy as np
from lib.abdominal import tasks,features
from lib.predict import infer
from lib.dome import observed_fields

LIB = Path(__file__).resolve().parent/'lib'
SHA = 'cd602900636e357cc699d10c4a20066a31d97868e13f70879e066dd7e18bfba7'

def ensure(ok,why):
    if not ok: raise ValueError(why)

def write_json(path,d):
    with path.open('x',encoding='utf8') as f:
        json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False)

def prepare(path,d,info,assume_mm):
    im=nib.load(path)
    ensure(len(im.shape)==3 and min(im.shape)>2,'Provide a single three-dimensional CT volume')
    unit=im.header.get_xyzt_units()[0]
    ensure(unit=='mm' or (unit=='unknown' and assume_mm),'Expected mm. For unknown units use --assume-mm only after verifying the scale')
    s,sc=im.get_sform(coded=True)
    q,qc=im.get_qform(coded=True)
    ensure(sc or qc,'Missing both sform and qform')
    ensure(not (sc and qc) or np.allclose(s,q,atol=1e-3,rtol=0),'Inconsistent sform and qform')
    im=nib.as_closest_canonical(im,enforce_diag=True)
    vox=np.asanyarray(im.dataobj)
    ensure(np.isfinite(vox).all(),'Nonfinite CT values')
    ensure(np.all(np.diag(im.affine)[:3]>0),'Cannot reorient to RAS+')
    info.update(shape=list(im.shape),spacing_mm=np.diag(im.affine)[:3].tolist(),units_source=unit)

    if vox.dtype.itemsize>4 and vox.dtype.kind in 'iu': vox=vox.astype(np.float64)
    work=nib.Nifti1Image(vox,im.affine)
    work.header.set_xyzt_units('mm')
    nib.save(work,d/'ct.nii.gz')
    ref=nib.load(d/'ct.nii.gz')
    ensure(np.allclose(ref.affine,im.affine,atol=1e-4,rtol=0),'The image affine changed')
    return ref

def segment(d,im,args):
    home=Path(os.environ.get('TOTALSEG_HOME_DIR',Path.home()/'.totalsegmentator')).resolve()
    config=json.loads((home/'config.json').read_text())
    ensure(not config['send_usage_stats'],'Disable TotalSegmentator usage reporting first')
    for i in (291,292,293,294,295,297,298,299,300,315,343):
        ensure(any((home/'nnunet/results').glob(f'Dataset{i}_*')),f'Missing TotalSegmentator weights for dataset {i}')
    env=dict(os.environ,PATH=str(Path(sys.executable).parent)+':'+os.environ['PATH'],
             TOTALSEG_HOME_DIR=str(home),CUBLAS_WORKSPACE_CONFIG=':4096:8',
             PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='4')
    if not args.standard:
        from lib.shared_grid import shared_segment
        return shared_segment(d,im,home,env,tasks,args.reuse,args.reuse_tasks)
    for task in tasks:
        print('TS',task,flush=True)
        dest=d/(task+'.nii.gz')
        with (d/(task+'.log')).open('xb') as log:
            subprocess.run([sys.executable,'-B',str(LIB/'ts_det.py'),'-i',str(d/'ct.nii.gz'),
                        '-o',str(dest),'--ml','-ta',task,'-d','gpu'],env=env,cwd=d,
                        stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,check=True)
        seg=nib.load(dest)
        ensure(im.shape==seg.shape and np.allclose(im.affine,seg.affine,atol=1e-4,rtol=0),task+' has inconsistent image geometry')

def predict_one(d,out,info):
    a,meta=features(d)
    info.update(meta)
    ensure(a is not None,meta['state'])
    with np.load(LIB/'weights.npz',allow_pickle=False) as model:
        ans=infer(model,**a)
    fields=observed_fields(ans)
    g=fields['grid']
    ensure(all(np.isfinite(x).all() for x in fields.values()),'Nonfinite prediction')
    front=(g[:,0]==2)&((g[:,2]<18)|(g[:,2]>54))
    ensure(front.any(),'no_visible_front')
    info.update(observed_fraction=float(ans['observed_fraction']),units='RAS+ mm',
                output_points=len(g),front_candidates=int(front.sum()),
                output_counts=dict(zip(('wall','dome','skin'),np.bincount(g[:,0],minlength=3).tolist())))
    dome_input=int((a['grid'][:,0]==1).sum())
    added=int((fields['source']==2).sum())
    direct=info['output_counts']['dome']-added
    ensure(direct==0 or direct+added==dome_input,'Diaphragm point count mismatch')
    info.update(dome_missing=direct==0, dome_input=dome_input, dome_direct=direct,
                dome_interpolated=added, dome_unresolved=dome_input-direct-added,
                dome_max_distance_mm=float(fields['nearest_distance_mm'].max()),
                output_version='20261230-l5-rigid10-pcr-xyz')
    from lib.preview import preview
    preview(d,out,a['pose'],fields)
    with (out/'prediction.npz').open('xb') as file:
        np.savez(file,**fields,pose=a['pose'])
    return fields

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ct',required=True,type=Path,help='One preinsufflation 3D NIfTI CT in HU')
    parser.add_argument('--out',required=True,type=Path,help='New output directory')
    parser.add_argument('--assume-mm',action='store_true',help='Only for unknown units independently verified as mm')
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--standard',action='store_true',help='Start a separate TotalSegmentator process per task')
    modes.add_argument('--reuse',type=Path,help='Prior successful output for the identical CT from this version')
    parser.add_argument('--reuse-tasks',nargs='+',choices=tasks,help='Limit reuse to these tasks')
    args=parser.parse_args()
    if args.reuse_tasks and not args.reuse:
        parser.error('--reuse-tasks requires --reuse')
    if os.environ.get('TOTALSEG_WEIGHTS_PATH'):
        parser.error('Unset TOTALSEG_WEIGHTS_PATH and set TOTALSEG_HOME_DIR instead')
    os.umask(0o077)
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    d=out/'work'
    d.mkdir()
    info=dict(model_sha256=SHA,status='error',stage='prepare')
    try:
        ensure(__debug__,'Do not run with Python optimization enabled')
        ensure(hashlib.sha256((LIB/'weights.npz').read_bytes()).hexdigest()==SHA,'Unexpected model weights')
        info['ts_version']=version('TotalSegmentator')
        ensure(info['ts_version']=='2.18.0','Use TotalSegmentator 2.18.0')
        im=prepare(args.ct,d,info,args.assume_mm)
        info['stage']='segmentation'
        segment(d,im,args)
        info['stage']='features_and_prediction'
        predict_one(d,out,info)
        info.update(status='ok',stage='review')
    except Exception as exc:
        info.update(status='error',reason=type(exc).__name__+' '+str(exc))
        write_json(out/'status.json',info)
        print(info['reason'],file=sys.stderr)
        return 1
    write_json(out/'status.json',info)
    print(info['output_counts'],'Inspect preview.png and the neighboring CT slices before using the output')
    return 0
if __name__=='__main__':
    sys.exit(main())
