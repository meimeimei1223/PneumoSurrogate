"""Check the model and coordinate convention without a CT or GPU."""
from pathlib import Path
import numpy as np
from lib.predict import infer

with np.load(Path(__file__).parent / 'lib' / 'weights.npz', allow_pickle=False) as model:
    xyz = model['xmean'].reshape(-1, 3)
    pose = model['template']
    answer = infer(model, model['input_grid'], xyz, pose)
    for pressure in (12, 15):
        displacement = answer[f'displacement_{pressure}_mm']
        np.testing.assert_allclose(displacement, model['coef'+str(pressure)][0].reshape(-1, 3), rtol=0, atol=1e-7)
        end = xyz + displacement
        print(f'{pressure} mmHg, {len(end)} points, first displacement (mm):', displacement[0].round(4))
