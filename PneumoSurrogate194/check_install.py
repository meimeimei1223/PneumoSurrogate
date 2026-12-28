"""Validate the extracted kit on this machine without using a patient's CT."""
from pathlib import Path
import hashlib
import json
import os
import sys
from importlib.metadata import version

root = Path(__file__).resolve().parent

def need(condition, message):
    if not condition:
        raise RuntimeError(message)

def main():
    need(__debug__, "Do not use python -O")
    hashes=json.loads((root/'files.sha256.json').read_text(encoding='utf-8'))
    for name, digest in hashes.items():
        need(hashlib.sha256((root/name).read_bytes()).hexdigest() == digest, f"Different file: {name}")
    need(version('nnunetv2')=='2.7.0','Expected nnunetv2 2.7.0')
    need(not os.environ.get('TOTALSEG_WEIGHTS_PATH'),'Unset TOTALSEG_WEIGHTS_PATH')
    import numpy as np
    from lib.predict import _infer_raw
    from lib.abdominal import tasks
    import torch
    from lib.preview import preview
    import nibabel
    info=json.loads((root/'lib/origin.json').read_text(encoding='utf-8'))
    with np.load(root/'lib/weights.npz', allow_pickle=False) as z:
        need(str(z['alignment']) == info['version'], 'Mixed weights and code')

        rot=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        shift=np.array([13.,-27.,106.])
        xyz=z['xmean'].reshape(-1,3)@rot+shift
        pose=z['template']@rot+shift
        pred=_infer_raw(z,z['input_grid'],xyz,pose)
        for p in ('12','15'):
            err=np.max(np.abs(pred['displacement_'+p+'_mm']-z['coef'+p][0].reshape(-1,3)@rot))
            need(err < 1e-7,'Coordinate transformation mismatch')
    print('Model OK',info['version'],'12 / 15 mmHg')
    print('Python',sys.version.split()[0],'PyTorch',torch.__version__,'TotalSegmentator',version('TotalSegmentator'))
    need(version('TotalSegmentator')=='2.18.0','Expected TotalSegmentator 2.18.0')
    need(torch.cuda.is_available(),'A working CUDA GPU is required for CT segmentation')
    home=Path(os.environ.get('TOTALSEG_HOME_DIR',Path.home()/'.totalsegmentator')).resolve()
    config=json.loads((home/'config.json').read_text(encoding='utf-8'))
    need(config.get('send_usage_stats') is False,'TS usage reporting must be disabled')
    for i in (291,292,293,294,295,297,298,299,300,315,343):
        need(any((home/'nnunet/results').glob(f'Dataset{i}_*')),f'Missing TS dataset {i}')
    from lib.shared_grid import datasets
    for i in datasets:
        chk=list((home/'nnunet/results').glob(f'Dataset{i}_*/**/fold_0/checkpoint_final.pth'))
        need(len(chk)==1,f'Expected one fold 0 checkpoint for TS dataset {i}')
        for name in ('dataset.json','plans.json'):
            need((chk[0].parents[1]/name).is_file(),f'Missing {name} for TS dataset {i}')
    print('Preflight OK',torch.cuda.get_device_name(0),', '.join(tasks))
    print('No CT has been processed. Inspect preview.png after running run.py.')

if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        sys.exit('Check failed: '+str(exc))
