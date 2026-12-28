"""One CT per child process. Reuse the same input only before model-specific normalization."""
from pathlib import Path
from contextlib import redirect_stdout, redirect_stderr
from unittest.mock import patch
import inspect, json, sys, time

def main(kit,d,tasks):
    sys.path.insert(0,str(kit))
    import nibabel as nib
    import numpy as np
    from lib import ts_det
    from totalsegmentator.python_api import totalsegmentator
    from totalsegmentator import nnunet as nn
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor as Predictor
    torch=ts_det.torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required')
    # Only the input lattice and temporary compressed input can be shared.
    # Each model runs its own forward pass. Crops and output transforms are separate.
    raw=nib.load(d/'ct.nii.gz')
    vox=raw.get_fdata()
    vox.flags.writeable=False
    records=[]
    original_spacing=nn.change_spacing
    original_save=nib.save
    original_predict=Predictor.predict_from_files
    cached=None
    packed=None
    def spacing(img,spacing,*args,**kw):
        nonlocal cached
        if (task in ('total','body','trunk_cavities') and not args
            and kw==dict(order=1,dtype=np.int32,nr_cpus=1,use_gpu=True)
            and np.array_equal(np.broadcast_to(spacing,(3,)),[1.5]*3)
            and img.shape==raw.shape and np.array_equal(img.affine,raw.affine)
            and np.array_equal(img.header.get_zooms(),raw.header.get_zooms())
            and np.array_equal(np.asanyarray(img.dataobj),vox)):
            if cached is not None:
                rec['grid_hit']+=1
                return cached
            cached=original_spacing(img,spacing,*args,**kw)
            rec['grid_created']+=1
            return cached
        return original_spacing(img,spacing,*args,**kw)
    def save(img,filename,*args,**kw):
        nonlocal packed
        if img is cached and Path(filename).name=='s01_0000.nii.gz' and not args and not kw:
            if packed is not None:
                Path(filename).write_bytes(packed)
                rec['gzip_hit']+=1
                return
            original_save(img,filename)
            packed=Path(filename).read_bytes()
            return
        return original_save(img,filename,*args,**kw)
    # Use nnU-Net's sequential API for one case instead of spawning workers per network.
    def one_case(self,*args,**kwargs):
        opts=inspect.signature(original_predict).bind(self,*args,**kwargs)
        opts.apply_defaults()
        params=dict(opts.arguments)
        if params.pop('num_parts')!=1 or params.pop('part_id')!=0:
            raise RuntimeError('Unexpected nnU-Net partition')
        params.pop('num_processes_preprocessing')
        params.pop('num_processes_segmentation_export')
        if torch.backends.cudnn.benchmark or not torch.backends.cudnn.deterministic:
            raise RuntimeError('cuDNN policy changed')
        rec['networks']+=1
        return Predictor.predict_from_files_sequential(**params)

    with patch.object(nn,'change_spacing',spacing),patch.object(nib,'save',save),\
         patch.object(Predictor,'predict_from_files',one_case):
        for task in tasks:
            rec=dict(task=task,grid_hit=0,grid_created=0,gzip_hit=0,networks=0)
            print('TS',task,flush=True)
            t0=time.perf_counter()
            with (d/(task+'.log')).open('x',buffering=1) as log,redirect_stdout(log),redirect_stderr(log):
                totalsegmentator(raw,d/(task+'.nii.gz'),ml=True,task=task,device='gpu')
            rec['seconds']=time.perf_counter()-t0
            records.append(rec)
            print(json.dumps(rec),flush=True)
    (d/'worker.json').write_text(json.dumps(records,indent=2))
if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3:])
