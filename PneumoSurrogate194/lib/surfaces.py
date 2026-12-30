import numpy as np
import os,time
import nibabel as nib
from scipy import ndimage
from skimage.measure import marching_cubes
from . import constants as C
CHEST = {"total": ("lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right", "heart", "trachea"),
         "trunk_cavities": ("mediastinum",),
         "pleural_pericard_effusion": ("pleural_effusion", "pericardial_effusion")}

ST26 = np.ones((3, 3, 3), bool)

def restrict_pericardium(heart, pericardium):
    """Keep pericardium only inside the axis-aligned heart box, without padding."""
    mask = np.zeros_like(pericardium, dtype=bool)
    box = ndimage.find_objects(heart.astype(np.uint8), max_label=1)[0]
    if box is not None:
        mask[box] = pericardium[box]
    return mask


def canon(path):
    img = nib.as_closest_canonical(nib.load(path))
    A = img.affine
    sp = np.diag(A)[:3].astype(float)
    assert np.allclose(A[:3, :3], np.diag(sp)) and (sp > 0).all(), ("affine not diagonal RAS", path)
    return img, sp, A[:3, 3].astype(float)

def ids(task, names):
    from totalsegmentator.map_to_binary import class_map
    inv = {v: k for k, v in class_map[task].items()}
    return [int(inv[n]) for n in names]

def ball(dist_mm, sp):

    r = np.floor(dist_mm / sp + 1e-9).astype(int)
    g = np.stack(np.meshgrid(*[np.arange(-k, k + 1) for k in r], indexing="ij"), -1) * sp
    return np.linalg.norm(g, axis=-1) <= dist_mm + 1e-9

def largest(mask):
    lab, n = ndimage.label(mask, structure=ST26)
    if n == 0:
        return mask
    cnt = np.bincount(lab.ravel())
    cnt[0] = 0
    return lab == int(np.argmax(cnt))

def surface(mask, sp, org):

    if not mask.any():
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64), None
    box = ndimage.find_objects(mask.astype(np.uint8))[0]
    sl = tuple(slice(max(b.start - 3, 0), min(b.stop + 3, n)) for b, n in zip(box, mask.shape))
    sub = mask[sl]
    sub = ndimage.binary_fill_holes(sub)
    sub = largest(sub)
    f = ndimage.gaussian_filter(sub.astype(np.float32), sigma=C.SIGMA_MM / sp, mode="nearest")
    if f.max() <= 0.5:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64), None
    v, fc, _, _ = marching_cubes(f, level=0.5, spacing=tuple(sp), allow_degenerate=False)
    off = np.array([s.start for s in sl], float)
    return v + org + off * sp, fc.astype(np.int64), sl

def lookup(mask, pts, sp, org):
    ijk = np.rint((pts - org) / sp).astype(int)
    ijk = np.clip(ijk, 0, np.array(mask.shape) - 1)
    return mask[tuple(ijk.T)]

class LMesh:
    pass

def lmesh(labels, body_path=None):

    t0 = time.time()
    rec = dict(sigma_mm=C.SIGMA_MM, extremities_mm=C.EXTREM_MM, dome_mm=C.DOME_MM)
    for t in ("total", "body", "trunk_cavities"):
        if not (labels.get(t) and os.path.exists(labels[t])):
            rec["state"] = "NA:no_label_%s" % t
            return None, rec
    bimg, sp, org = canon(labels["body"])
    body = np.asanyarray(bimg.dataobj).astype(np.uint8)
    shape = body.shape

    sv, sf_, _ = surface(body == 1, sp, org)
    ext = ndimage.binary_dilation(body == 2, structure=ball(C.EXTREM_MM, sp))
    keep = ~lookup(ext, sv[sf_].mean(axis=1), sp, org) if len(sf_) else np.zeros(0, bool)
    del ext
    rec.update(skin_triangles_all=int(len(sf_)), skin_triangles=int(keep.sum()))

    timg, sp2, org2 = canon(labels["trunk_cavities"])
    assert timg.shape == shape and np.allclose(sp2, sp) and np.allclose(org2, org), "trunk_cavities grid differs from body"
    tc = np.asanyarray(timg.dataobj).astype(np.uint8)
    cv, cf, csl = surface(tc == ids("trunk_cavities", ("abdominal_cavity",))[0], sp, org)
    rec.update(cavity_triangles=int(len(cf)))
    if not len(cf) or not keep.any():
        rec["state"] = "NA:no_skin_surface" if not keep.any() else "NA:no_cavity_surface"
        rec["seconds"] = time.time() - t0
        return None, rec

    lo = np.floor((cv.min(axis=0) - C.DOME_MM - 2 * sp - org) / sp).astype(int)
    hi = np.ceil((cv.max(axis=0) + C.DOME_MM + 2 * sp - org) / sp).astype(int) + 1
    lo, hi = np.maximum(lo, 0), np.minimum(hi, shape)
    bx = tuple(slice(a, b) for a, b in zip(lo, hi))
    S = np.zeros(tuple(hi - lo), bool)
    tot = np.asanyarray(canon(labels["total"])[0].dataobj)
    S |= np.isin(tot[bx], ids("total", CHEST["total"]))
    S |= restrict_pericardium(tot == ids("total", ["heart"])[0],
                              tc == ids("trunk_cavities", ["pericardium"])[0])[bx]
    del tot
    S |= np.isin(tc[bx], ids("trunk_cavities", CHEST["trunk_cavities"]))
    pe = labels.get("pleural_pericard_effusion")
    rec["pleural_pericard_effusion"] = bool(pe and os.path.exists(pe))
    if rec["pleural_pericard_effusion"]:
        S |= np.isin(np.asanyarray(canon(pe)[0].dataobj)[bx], ids("pleural_pericard_effusion", CHEST["pleural_pericard_effusion"]))
    cen = cv[cf].mean(axis=1)
    if S.any():
        dist = ndimage.distance_transform_edt(~S, sampling=sp)
        d = dist[tuple(np.clip(np.rint((cen - org) / sp).astype(int) - lo, 0, np.array(S.shape) - 1).T)]
        del dist
    else:
        d = np.full(len(cf), np.inf)
    dome = d <= C.DOME_MM
    rec.update(dome_triangles=int(dome.sum()), wall_triangles=int((~dome).sum()), chest_voxels_in_box=int(S.sum()))
    tri_area = lambda v, f: float(0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1).sum()) if len(f) else 0.0  # noqa: E731
    rec.update(area_skin_mm2=tri_area(sv, sf_[keep]), area_dome_mm2=tri_area(cv, cf[dome]), area_wall_mm2=tri_area(cv, cf[~dome]))
    M = LMesh()
    M.nodes = np.vstack([cv, sv])
    M.press = cf
    M.owner = np.where(dome, 9, 7)
    M.skin = sf_[keep] + len(cv)
    bp = body_path or labels["body"]
    M.body_path = bp
    M.body, M.spacing, M.voxel0 = body, sp, org
    M.limits = np.array(shape) - 1
    rec.update(state="ok", shape=list(shape), spacing=sp.tolist(), seconds=time.time() - t0, rss_gb=C.rss_gb())
    return M, rec
