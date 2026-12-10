"""Copied from the research code of the study without changing the code (comments and docstrings removed). Sources: ../REUSE_vendor.csv."""
import json
import os
import sys
import time
import numpy as np
from scipy import ndimage as ndi
from . import _qc14 as C

CYL_MM = 12.0


TIE = 1e-6


ST26 = np.ones((3, 3, 3), bool)


def _pm():
    pass
    from . import _qpm as pm
    return pm


def top_centroid(P):
    if not len(P):
        return None, 0
    z = P[:, 2].max()
    S = P[np.abs(P[:, 2] - z) < TIE]
    return [float(S[:, 0].mean()), float(S[:, 1].mean()), float(z)], int(len(S))


def low_centroid(P):
    if not len(P):
        return None, 0
    z = P[:, 2].min()
    S = P[np.abs(P[:, 2] - z) < TIE]
    return [float(S[:, 0].mean()), float(S[:, 1].mean()), float(z)], int(len(S))


def pelvis_points(pm, T, g, x_mid):
    res = {}
    HL, HR = pm.meas_label_points(T, "hip_left", g), pm.meas_label_points(T, "hip_right", g)
    if not (len(HL) and len(HR)):
        return {"error": "NA:no_hip"}, HL, HR
    H = np.concatenate([HL, HR])
    sym = H[np.abs(H[:, 0] - x_mid) <= pm.MEAS_PUB_X_MM]
    if not len(sym):
        return {"error": "NA:no_pubic_symphysis_points"}, HL, HR
    top = sym[sym[:, 1] >= sym[:, 1].max() - pm.MEAS_PUB_Y_MM]
    pt = top[np.lexsort((top[:, 0], np.abs(top[:, 0] - x_mid), -top[:, 1], -top[:, 2]))[0]]
    res["pubis_top"] = [float(v) for v in pt]
    for side, P in (("left", HL), ("right", HR)):
        Q = P[P[:, 2] > pt[2] + pm.MEAS_ASIS_DZ_MM]
        if not len(Q):
            res["asis_" + side] = "NA:no_points_above_pubis_plus_40"
            continue
        Q = Q[Q[:, 1] >= Q[:, 1].max() - pm.MEAS_ASIS_Y_MM]
        res["asis_" + side] = [float(v) for v in Q[np.lexsort((Q[:, 0], -np.abs(Q[:, 0] - x_mid), -Q[:, 1], -Q[:, 2]))[0]]]
    return res, HL, HR


def sad_at(pm, T, Bd, g, zm):
    rec = {"z_mid_mm": float(zm)}
    si, ap = g.si, g.ap
    zc, _ = pm._axis_world(g, si)
    k, nt = pm.meas_mid_slice_v181(zc, zm)
    rec.update({"slice_index": k, "slice_z_mm": float(zc[k]), "n_slices_at_min_distance": nt})
    b, m = Bd.crop(pm.SAD_BODY_LABEL)
    if b is None:
        rec["sad_mm"] = "NA:no_body_trunc"
        return rec
    big, n, ntie = pm.largest_component_v182(m)
    if not (b[si].start <= k < b[si].stop):
        rec["sad_mm"] = "NA:slice_outside_body_trunc"
        return rec
    sl = np.take(big, k - b[si].start, axis=si)
    other = [a for a in range(3) if a != si]
    idx = np.nonzero(sl)
    if not len(idx[0]):
        rec["sad_mm"] = "NA:no_body_trunc_in_slice"
        return rec
    yi = idx[other.index(ap)] + b[ap].start
    yc, _ = pm._axis_world(g, ap)
    yv = yc[yi]
    rec.update({"sad_mm": float(yv.max() - yv.min()), "y_max_mm": float(yv.max()), "y_min_mm": float(yv.min())})
    return rec


def body_shape(Tx, ids, xs, ys, zs, xb, yb, b, vb):
    k0, k1 = b["k0"], b["k1"]
    nz = Tx.shape[2]
    rec = dict(cut=bool(k0 == 0 or k1 == nz - 1), source="vertebrae_body" if vb is not None else "front_half")
    sub = np.isin(Tx[:, :, k0:k1 + 1], ids)
    lab, n = ndi.label(sub, structure=ST26)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    keep = set()
    for kk in range(k1 - k0 + 1):
        k = k0 + kk
        cyl = (X - xb[k]) ** 2 + (Y - yb[k]) ** 2 <= CYL_MM ** 2
        keep |= set(np.unique(lab[:, :, kk][cyl & sub[:, :, kk]]).tolist()) - {0}
    comp = np.isin(lab, sorted(keep)) if keep else np.zeros_like(sub)
    if vb is not None:
        pts = comp & vb[:, :, k0:k1 + 1]
    else:
        jj = np.nonzero(comp)[1]
        if not len(jj):
            pts = comp
        else:
            ymid = 0.5 * (ys[jj].min() + ys[jj].max())
            pts = comp & (ys[None, :, None] >= ymid)
    ii, jj, kk = np.nonzero(pts)
    rec["n_vox"] = int(len(ii))
    if len(ii) < 10:
        rec["state"] = "NA:few_points"
        return rec
    P = np.column_stack([xs[ii], ys[jj], zs[k0 + kk]])
    dx, dy, dz = abs(xs[1] - xs[0]), abs(ys[1] - ys[0]), abs(zs[1] - zs[0])
    lam = np.sort(np.linalg.eigvalsh(np.cov(P.T)))[::-1]
    ax = np.sqrt(12.0 * np.clip(lam, 0, None))
    rec.update(state="ok", volume_mm3=float(len(ii) * dx * dy * dz), height_mm=float(np.ptp(P[:, 2]) + dz), ap_mm=float(np.ptp(P[:, 1]) + dy), lr_mm=float(np.ptp(P[:, 0]) + dx),
               axis1_mm=float(ax[0]), axis2_mm=float(ax[1]), axis3_mm=float(ax[2]), elong=float(ax[1] / ax[0]) if ax[0] > 0 else None,
               flat=float(ax[2] / ax[1]) if ax[1] > 0 else None, centroid=[float(v) for v in P.mean(axis=0)])
    return rec


def measure(ct, total, body=None, vb=None, valid=None, xiph=True):
    import nibabel as nib
    from .._research._ts_class_map import class_map
    pm = _pm()
    t0 = time.time()
    img = nib.load(ct)
    g = pm.Geom(img)
    tmap = pm.load_labelmap(total, g)
    T = pm.Labels(tmap, class_map["total"], g)
    out = dict(ct=ct, total=total, body=body, vb=vb, valid=valid, shape=[int(v) for v in img.shape[:3]])
    vert = [n for n in T.nid if n.startswith("vertebrae_")]
    vp = [pm.meas_label_points(T, n, g) for n in sorted(vert)]
    V = np.concatenate([p for p in vp if len(p)]) if any(len(p) for p in vp) else np.zeros((0, 3))
    x_mid = float(np.median(V[:, 0])) if len(V) else None
    out["x_mid"] = x_mid
    del vp, V
    if x_mid is not None:
        pp, HL, HR = pelvis_points(pm, T, g, x_mid)
        out.update(pp)
    else:
        HL, HR = pm.meas_label_points(T, "hip_left", g), pm.meas_label_points(T, "hip_right", g)
    out["crest_left"], out["crest_left_n"] = top_centroid(HL)
    out["crest_right"], out["crest_right_n"] = top_centroid(HR)
    out["sacrum_top"], out["sacrum_top_n"] = top_centroid(pm.meas_sacrum_points(T, g))
    if x_mid is not None:
        rj = pm.meas_ribjoint_points(T, g, x_mid)
        out["manubrium_top"] = rj.get("manubrium_top") if isinstance(rj, dict) else None
        if "error" in rj:
            out["manubrium_why"] = rj["error"]
    if xiph and x_mid is not None:
        ca = np.asarray(img.dataobj, dtype=np.float32)
        xi = pm.meas_xiphoid_v220(ca, tmap, pm.name_to_id(class_map["total"]), g, x_mid)
        del ca
        out["xiphoid"] = {k: v for k, v in xi.items() if k in ("state", "z", "tip_point", "tip_x", "tip_y", "method")}
        out["xiphoid_tip"] = xi.get("tip_point") if isinstance(xi.get("tip_point"), (list, tuple)) else None
    cid = {v: k for k, v in class_map["total"].items()}
    cc = np.asarray(tmap) == cid["costal_cartilages"]
    if cc.any() and x_mid is not None and out["crest_left"] is not None:
        P = pm._world_points(g, cc)
        sgn = np.sign(out["crest_left"][0] - x_mid)
        for side, s in (("left", sgn), ("right", -sgn)):
            out["costal_low_" + side], _ = low_centroid(P[np.sign(P[:, 0] - x_mid) == s])
    del cc
    for side in ("left", "right"):
        P = pm.meas_label_points(T, "rib_%s_1" % side, g)
        out["rib1_post_" + side] = [float(v) for v in P[np.lexsort((P[:, 0], P[:, 2], P[:, 1]))[0]]] if len(P) else None
    Tx, (xs, ys, zs) = pm._xyz_view_v210(np.asarray(tmap), g.affine)
    inv_t = {v: k for k, v in class_map["total"].items()}
    r = pm.meas_vertebral_bodies_v221(Tx, xs, ys, zs, inv_t)
    if r is None:
        out["bodies_state"] = "NA:few_spine_slices"
        out["bodies"] = []
    else:
        out["bodies_state"] = r["state"]
        ids = [inv_t["vertebrae_%s" % n] for n in ["C%d" % i for i in range(1, 8)] + ["T%d" % i for i in range(1, 13)] + ["L%d" % i for i in range(1, 6)]] + [inv_t["vertebrae_S1"], inv_t["sacrum"]]
        vbx = None
        if vb is not None:
            vbx, _ = pm._xyz_view_v210(np.asarray(pm.load_labelmap(vb, g)) > 0, g.affine)
        xb, yb = np.asarray(r["xb"]), np.asarray(r["yb"])
        bl = []
        for b in r["bodies"]:
            d = {k: b.get(k) for k in ("k0", "k1", "z_lo", "z_hi", "ts", "frac", "n_rib", "mix", "x_b", "y_b", "count")}
            d["center"] = [b["x_b"], b["y_b"], 0.5 * (b["z_lo"] + b["z_hi"])]
            d["shape"] = body_shape(Tx, ids, xs, ys, zs, xb, yb, b, vbx)
            bl.append(d)
        out["bodies"] = bl
        out["lowest_rib_body"] = r.get("lowest_rib_body")
        out["nz"] = int(Tx.shape[2])
    del Tx
    if body is not None and out.get("crest_left") and out.get("crest_right"):
        Bd = pm.Labels(pm.load_labelmap(body, g), class_map["body"], g)
        out["sad_h0"] = {k: v for k, v in pm.meas_sad_v1(T, Bd, g).items() if k in ("sad_mm", "slice_z_mm", "z_mid_mm", "slice_index")}
        out["sad_h1"] = sad_at(pm, T, Bd, g, 0.5 * (out["crest_left"][2] + out["crest_right"][2]))
    vis_mask = None
    if valid is not None:
        vis_mask = np.asarray(pm.load_labelmap(valid, g)) > 0
    inv = np.linalg.inv(img.affine)
    shp = np.array(img.shape[:3])
    vis = {}
    for k in ("crest_left", "crest_right", "sacrum_top", "pubis_top", "asis_left", "asis_right", "manubrium_top", "xiphoid_tip"):
        p = out.get(k)
        if not isinstance(p, (list, tuple)):
            vis[k] = False
            continue
        ijk = np.rint(inv @ np.r_[p, 1.0])[:3].astype(int)
        ok = bool(((ijk - 1) >= 0).all() and ((ijk + 1) < shp).all())
        if ok and vis_mask is not None:
            ok = bool(vis_mask[ijk[0] - 1:ijk[0] + 2, ijk[1] - 1:ijk[1] + 2, ijk[2] - 1:ijk[2] + 2].all())
        vis[k] = ok
    out["visible"] = vis
    out["seconds"] = time.time() - t0
    return out


def dump(out, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=1, default=float)
    os.replace(tmp, path)
