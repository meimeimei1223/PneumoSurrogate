import numpy as np
PRESSURES=(15,12)

from .alignment10 import VERSION, transform

def rigid(points,template):

    p=points-points.mean(-2,keepdims=True)
    q=template-template.mean(0)
    u,s,vt=np.linalg.svd(p.swapaxes(-2,-1)@q)
    assert np.min(s[...,1]/s[...,0])>=.01
    u[...,:,-1]*=np.sign(np.linalg.det(u@vt))[...,None]
    r=u@vt
    assert np.allclose(np.linalg.det(r),1,atol=1e-10,rtol=0)
    return r,template.mean(0)-(points.mean(-2,keepdims=True)@r)[...,0,:]
def predict(d,pose,x):

    if 'alignment' not in d or str(d['alignment']) != VERSION:
        raise ValueError('Incompatible alignment version. Install weights and code together.')
    r,t=rigid(pose,d['template'])
    z=transform(x[d['xkeep']],r,t)
    score=np.where(np.isnan(z),0.,z-d['xmean'])@d['P'].T
    output={}
    for p in PRESSURES:
        avg=d['mean'+str(p)]
        coeff=d['coef'+str(p)]
        if coeff.shape!=(len(score)+1,avg.size):
            raise ValueError('Expected the direct XYZ displacement model')
        pred=np.r_[1.,score]@coeff
        output[p]=(pred.reshape(-1,3)@r.T,avg.reshape(-1,3)@r.T)
    return output
def match(needed,keys,xyz):
    lookup={tuple(k):i for i,k in enumerate(keys)}
    if len(lookup)!=len(keys):raise ValueError('Duplicate grid key')
    idx=np.array([lookup.get(tuple(k),-1)for k in needed])
    out=np.full((len(needed),3),np.nan)
    out[idx>=0]=xyz[idx[idx>=0]]
    return out,idx>=0

def _infer_raw(model,grid,xyz,pose):
    if grid.shape!=xyz.shape or grid.ndim!=2 or grid.shape[1]!=3:raise ValueError('Grid and coordinate dimensions must agree')
    if pose.shape!=(10,3)or not np.isfinite(pose).all():raise ValueError('All ten landmarks are required')
    if not np.isfinite(xyz).all():raise ValueError('Remove rows with nonfinite coordinates')
    if tuple(model['pressures'])!=PRESSURES:raise ValueError('Incompatible pressure levels')
    X,present=match(model['input_grid'],grid,xyz)
    if not present.any():raise ValueError('No usable input points')
    y=predict(model,pose,X)
    pts,ok=match(model['output_grid'],grid,xyz)
    return dict(grid=model['output_grid'],xyz=pts,has_position=ok,observed_fraction=present.mean(),
                displacement_15_mm=y[15][0],displacement_12_mm=y[12][0])


def infer(model, grid, xyz, pose):

    from .dome import complete_dome
    return complete_dome(grid, xyz, _infer_raw(model, grid, xyz, pose))
