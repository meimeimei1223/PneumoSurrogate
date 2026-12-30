import numpy as np
from types import SimpleNamespace
import nibabel as nib
from . import geometry as G, landmarks as LM, pose as PO, surfaces as LS, sampling as SF
r=SimpleNamespace(G=G,LM=LM,PO=PO,LS=LS,SF=SF,nrow=21)
tasks=('total','body','trunk_cavities','pleural_pericard_effusion')
def interior(img):
    mat=np.linalg.inv(img.affine)
    shape=np.array(img.shape)
    def inside(x):
        v=np.rint(nib.affines.apply_affine(mat,np.array(x))).astype(int)
        return ((v>=1)&(v<shape-1)).all(axis=1)
    return inside

def locate(lm,inside):
    names=('crest_left','crest_right','xiphoid_tip')
    lack=[k for k in names if not lm['visible'].get(k)]
    if lack:return None,'missing_'+'_'.join(lack)
    poly,state=r.G.spine_line(lm)
    if poly is None:return None,state
    arc=r.G.arc(poly);refs=r.G.refs(lm,poly,arc)
    lo,hi=refs['crest'],refs['xiph']
    if hi<=lo:return None,'inverted'
    pose=np.asarray([lm[k]for k in names]+r.PO.line_points(lm,'G2',r.PO.U5),float)
    if pose.shape!=(10,3)or not np.isfinite(pose).all() or not inside(pose).all():return None,'incomplete_pose'
    frame,state=r.G.scale_frame(lm,poly,arc,lo,hi,r.nrow)
    if frame is None:return None,state
    assert r.nrow==21 and np.array_equal(frame[1],np.eye(3))
    return (frame,pose),'ok'

def features(d):
    ct=d/'ct.nii.gz';labels={k:str(d/(k+'.nii.gz'))for k in tasks}
    lm=r.LM.measure(str(ct),labels['total'])
    inside=interior(nib.load(ct))
    info=dict(sacrum_retry=lm.get('sacrum_retry',False),crest_left=bool(lm['visible']['crest_left']),crest_right=bool(lm['visible']['crest_right']),
        xiphoid=bool(lm['visible']['xiphoid_tip']),sternum=(lm.get('xiphoid')or{}).get('state','unknown'))
    setup,state=locate(lm,inside)
    if setup is None:return None,dict(info,state=state)
    frame,pose=setup
    mesh,q=r.LS.lmesh(labels)
    if mesh is None:return None,dict(info,state=q['state'])

    faces=mesh.press[mesh.owner==9]
    dome=bool(len(faces) and inside(mesh.nodes[np.unique(faces)]).all())
    def cast(x,f,idx):
        if not dome:return None,None,np.array([-1]),None,None
        return r.SF.cast_grid(x,f,idx)
    sf=SimpleNamespace(rings=r.SF.rings,ct_section_origin=r.SF.ct_section_origin,cast_grid=cast)
    v,_=r.G.build(sf,mesh,frame)
    keep=inside(v['xyz']) & inside(mesh.nodes[v['verts']].reshape(-1,3)).reshape(-1,3).all(1)
    g=v['grid'][keep];xyz=v['xyz'][keep]
    assert np.isfinite(xyz).all()
    info.update(cut_edge=int((~keep).sum()),dome_points=int((g[:,0]==1).sum()),skin_points=int((g[:,0]==2).sum()),wall_points=int((g[:,0]==0).sum()))
    if not info['skin_points']:return None,dict(info,state='no_skin')
    for j in np.unique(g[g[:,0]!=1,1]):
        assert np.ptp(xyz[(g[:,0]!=1)&(g[:,1]==j),2])<1e-5
    return dict(grid=g,xyz=xyz,pose=pose),dict(info,state='ok')
