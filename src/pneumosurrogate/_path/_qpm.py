"""Copied from the research code of the study without changing the code (comments and docstrings removed). Sources: ../REUSE_vendor.csv."""
import numpy as np
import nibabel as nib
from scipy import ndimage as ndi

ST26 = np.ones((3, 3, 3), bool)


EDGE_PAIRS = {"R": "L", "L": "R", "A": "P", "P": "A", "S": "I", "I": "S"}


class Geom:

    def __init__(self, img):
        A = np.asarray(img.affine, dtype=float)
        self.affine = A
        self.shape = tuple(int(s) for s in img.shape[:3])
        self.zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
        self.axcodes = tuple(nib.aff2axcodes(A))
        R = A[:3, :3]
        colmax = np.abs(R).max(axis=0)
        sig = np.abs(R) > 1e-3 * colmax
        self.axis_aligned = bool((sig.sum(axis=0) == 1).all() and (sig.sum(axis=1) == 1).all())
        self.oblique_max = float((np.abs(R) * ~sig).max() / colmax.max()) if (~sig).any() else 0.0
        self.lr = next(i for i, c in enumerate(self.axcodes) if c in "LR")
        self.ap = next(i for i, c in enumerate(self.axcodes) if c in "AP")
        self.si = next(i for i, c in enumerate(self.axcodes) if c in "SI")

    def world_z(self, k):
        return self.affine[2, self.si] * np.asarray(k, dtype=float) + self.affine[2, 3]

    def world_x(self, i):
        return self.affine[0, self.lr] * np.asarray(i, dtype=float) + self.affine[0, 3]

    def world_xyz(self, ijk):
        ijk = np.asarray(ijk, dtype=float)
        return ijk @ self.affine[:3, :3].T + self.affine[:3, 3]

    def z_image(self):
        z0, z1 = self.world_z(0), self.world_z(self.shape[self.si] - 1)
        return float(max(z0, z1)), float(min(z0, z1))

    def edge_name(self, axis, at_max):
        c = self.axcodes[axis]
        return c if at_max else EDGE_PAIRS[c]

    def voxel_ml(self):
        return abs(float(np.linalg.det(self.affine[:3, :3]))) / 1000.0


def load_labelmap(path, geom):
    img = nib.load(path)
    if tuple(img.shape[:3]) != geom.shape or not np.allclose(img.affine, geom.affine, atol=1e-3):
        raise ValueError("label shape or affine differs from the CT: %s" % path)
    return np.asarray(img.dataobj).astype(np.uint8)


def name_to_id(cmap):
    return {v: k for k, v in cmap.items()}


class Labels:

    def __init__(self, lmap, cmap, geom):
        self.map, self.geom = lmap, geom
        self.nid = name_to_id(cmap)
        self.objs = ndi.find_objects(lmap)
        self.count = np.bincount(lmap.ravel(), minlength=256)

    def present(self, name):
        i = self.nid.get(name)
        return bool(i is not None and self.count[i] > 0)

    def box(self, names, pad=0):
        boxes = [self.objs[self.nid[n] - 1] for n in names if self.present(n)]
        if not boxes:
            return None
        sl = []
        for ax in range(3):
            a = min(b[ax].start for b in boxes)
            z = max(b[ax].stop for b in boxes)
            sl.append(slice(max(0, a - pad), min(self.map.shape[ax], z + pad)))
        return tuple(sl)

    def crop(self, names, pad=0):
        names = [names] if isinstance(names, str) else list(names)
        b = self.box(names, pad)
        if b is None:
            return None, None
        ids = [self.nid[n] for n in names if self.present(n)]
        sub = self.map[b]
        m = sub == ids[0] if len(ids) == 1 else np.isin(sub, ids)
        return b, m


def comp_stats(mask, geom):
    lab, n = ndi.label(mask, structure=ST26)
    if n == 0:
        return 0, None, 0.0, 0.0
    sizes = np.bincount(lab.ravel())[1:]
    cands = np.flatnonzero(sizes == sizes.max()) + 1
    if cands.size == 1:
        big = int(cands[0])
    else:
        firsts = []
        for c in cands:
            idx = np.argwhere(lab == c)
            o = np.lexsort((idx[:, 0], idx[:, 1], idx[:, 2]))
            firsts.append((tuple(int(x) for x in idx[o[0]][[2, 1, 0]]), int(c)))
        big = min(firsts)[1]
    vml = geom.voxel_ml()
    return int(n), lab == big, float((sizes.sum() - sizes.max()) * vml), float(sizes.max() * vml)


def _extent(mask, box, geom):
    other = tuple(i for i in range(3) if i != geom.si)
    occ = np.flatnonzero(mask.any(axis=other)) + box[geom.si].start
    z = geom.world_z(occ)
    edges = []
    for ax in range(3):
        o = tuple(i for i in range(3) if i != ax)
        idx = np.flatnonzero(mask.any(axis=o)) + box[ax].start
        if idx.min() == 0:
            edges.append(geom.edge_name(ax, False))
        if idx.max() == geom.shape[ax] - 1:
            edges.append(geom.edge_name(ax, True))
    return float(z.max()), float(z.min()), edges


def label_extent(L, names, geom, deface_mask=None):
    b, m = L.crop(names)
    if b is None:
        return None
    n, big, extra, largest = comp_stats(m, geom)
    top, bot, edges = _extent(big, b, geom)
    atop, abot, _ = _extent(m, b, geom)
    rec = {"top": top, "bottom": bot, "edges": edges, "n_comp": n, "extra_mL": extra,
           "all_top": atop, "all_bottom": abot}
    if deface_mask is not None:
        bb = tuple(slice(max(0, s.start - 1), min(N, s.stop + 1)) for s, N in zip(b, geom.shape))
        mm = np.zeros([s.stop - s.start for s in bb], bool)
        inner = tuple(slice(s.start - t.start, s.start - t.start + (s.stop - s.start)) for s, t in zip(b, bb))
        mm[inner] = big
        rec["touches_deface"] = bool((ndi.binary_dilation(mm, structure=ST26) & deface_mask[bb]).any())
    else:
        rec["touches_deface"] = False
    rec["_box"], rec["_mask"] = b, big
    return rec


def _axis_world(geom, axis):
    A = geom.affine
    w = int(np.argmax(np.abs(A[:3, axis])))
    return A[w, axis] * np.arange(geom.shape[axis], dtype=np.float64) + A[w, 3], w


def _world_points(geom, mask):
    idx = np.nonzero(mask)
    out = np.empty((idx[0].size, 3), np.float64)
    for ax in range(3):
        c, w = _axis_world(geom, ax)
        out[:, w] = c[idx[ax]]
    return out


MEAS_SACRUM_LABELS = ("sacrum", "vertebrae_S1")


MEAS_PUB_X_MM = 25.0


MEAS_PUB_Y_MM = 5.0


MEAS_ASIS_DZ_MM = 40.0


MEAS_ASIS_Y_MM = 5.0


def meas_label_points(L, name, geom):
    i = L.nid.get(name)
    if i is None or L.count[i] == 0:
        return np.zeros((0, 3), np.float64)
    b = L.objs[i - 1]
    m = L.map[b] == i
    lab, n = ndi.label(m, structure=ST26)
    if n > 1:
        sz = np.bincount(lab.ravel())
        sz[0] = 0
        m = lab == int(np.argmax(sz))
    full = np.zeros(geom.shape, bool)
    full[b] = m
    return _world_points(geom, full)


def meas_sacrum_points(T, geom):
    ps = [meas_label_points(T, n, geom) for n in MEAS_SACRUM_LABELS]
    ps = [p for p in ps if len(p)]
    return np.concatenate(ps) if ps else np.zeros((0, 3), np.float64)


MEAS_XIPHOID_CART_X_MM = 15.0


RIBJOINT_TRIAL_VERSION = "methods_ribjoint_trial_v4"


RIBJOINT_CHEST_VERTEBRA = "vertebrae_T12"


RIBJOINT_RIB_FRONT = (7, 8, 9, 10)


def _rj_box_points(total_map, T, name):
    if not T.present(name):
        return None
    i = T.nid[name]
    bx = T.objs[i - 1]
    off = np.array([s.start for s in bx], np.int64)
    return np.argwhere(np.asarray(total_map[bx]) == i) + off


def _rj_order_first(keys):
    return int(np.lexsort(keys)[0])


def meas_ribjoint_points(T, geom, x_mid):
    out = {}
    b, m = T.crop("sternum")
    if b is None:
        return {"error": "NA:no_sternum"}
    _, big, _, _ = comp_stats(m, geom)
    full = np.zeros(geom.shape, bool)
    full[b] = big
    P = _world_points(geom, full)
    i = _rj_order_first((np.arange(len(P)), np.abs(P[:, 0] - x_mid), -P[:, 2]))
    top = P[i]
    out["manubrium_top"] = [float(v) for v in top]
    i_cc = T.nid.get("costal_cartilages")
    cart = np.zeros(geom.shape, bool)
    if i_cc is not None and T.count[i_cc] > 0:
        cart = T.map == i_cc
        for ax in range(3):
            c, w = _axis_world(geom, ax)
            if w == 0:
                sl = [slice(None)] * 3
                sl[ax] = np.abs(c - x_mid) > MEAS_XIPHOID_CART_X_MM
                cart[tuple(sl)] = False
    lab, n = ndi.label(full | cart, structure=ST26)
    keep = np.unique(lab[full])
    comp = np.isin(lab, keep[keep > 0])
    Q = _world_points(geom, comp)
    j = _rj_order_first((np.arange(len(Q)), np.abs(Q[:, 0] - x_mid), Q[:, 2]))
    out["xiphoid_tip"] = [float(v) for v in Q[j]]
    zm = 0.5 * (top[2] + Q[j, 2])
    zs = geom.world_z(np.arange(geom.shape[geom.si]))
    k = int(np.argmin(np.abs(zs - zm)))
    sl = [slice(None)] * 3
    sl[geom.si] = slice(k, k + 1)
    one = np.zeros(geom.shape, bool)
    one[tuple(sl)] = full[tuple(sl)]
    R = _world_points(geom, one)
    out["sternum_mid"] = [float(v) for v in R.mean(axis=0)] if len(R) else "NA:no_sternum_points_in_slice"
    out["sternum_mid_slice"] = {"index": k, "z": float(zs[k]), "z_target": float(zm), "n_points": int(len(R))}
    for side in ("left", "right"):
        for nrib in RIBJOINT_RIB_FRONT:
            name = "rib_%s_%d" % (side, nrib)
            p = _rj_box_points(T.map, T, name)
            if p is None:
                out[name + "_front"] = "NA:no_label"
                continue
            W = np.empty((len(p), 3))
            for ax in range(3):
                c, w = _axis_world(geom, ax)
                W[:, w] = c[p[:, ax]]
            q = _rj_order_first((np.arange(len(W)), -W[:, 2], -W[:, 1]))
            out[name + "_front"] = [float(v) for v in W[q]]
    p = _rj_box_points(T.map, T, RIBJOINT_CHEST_VERTEBRA)
    if p is None:
        out["z_chest_mm"] = "NA:no_T12"
    else:
        zz = geom.world_z(p[:, geom.si])
        out["z_chest_mm"] = float(zz.min())
        e = label_extent(T, [RIBJOINT_CHEST_VERTEBRA], geom)
        out["z_T12_largest_component_bottom_mm"] = float(e["bottom"]) if e else "NA"
    out["method"] = RIBJOINT_TRIAL_VERSION
    return out


MEAS_TIE_TOL_MM = 1e-9


def meas_mid_slice_v181(zs, zm):
    zs = np.asarray(zs, float)
    d = np.abs(zs - float(zm))
    cand = np.flatnonzero(d <= d.min() + MEAS_TIE_TOL_MM)
    return int(cand[np.argmin(zs[cand])]), int(len(cand))


PRESTRESS_METHOD_VERSION_V1 = "methods_prestress_trial_v1"


MEAS_METHOD_VERSION_V182 = "methods_measure_v1_8_2"


SAD_BODY_LABEL = "body_trunc"


def largest_component_v182(mask):
    lab, n = ndi.label(mask, structure=ST26)
    if n == 0:
        return None, 0, 0
    sizes = np.bincount(lab.ravel())[1:]
    cands = np.flatnonzero(sizes == sizes.max()) + 1
    if cands.size == 1:
        big = int(cands[0])
    else:
        flat = lab.ravel()
        big = min((int(np.flatnonzero(flat == c)[0]), int(c)) for c in cands)[1]
    return lab == big, int(n), int(cands.size)


def _label_largest_axis_range(Lb, name, geom, axis):
    b, m = Lb.crop(name)
    if b is None:
        return None, {"present": False}
    big, n, nt = largest_component_v182(m)
    other = tuple(a for a in range(3) if a != axis)
    ii = np.flatnonzero(big.any(axis=other)) + b[axis].start
    c, _ = _axis_world(geom, axis)
    v = c[ii]
    return (float(v.min()), float(v.max())), {"present": True, "n_components": n, "n_largest_ties": nt, "n_points_largest": int(big.sum())}


def meas_sad_v1(T, Bd, geom):
    rec = {"method": PRESTRESS_METHOD_VERSION_V1, "measure_method": MEAS_METHOD_VERSION_V182}
    if not geom.axis_aligned:
        rec["sad_mm"] = "NA:not_axis_aligned"
        return rec
    si, ap = geom.si, geom.ap
    r4, rec["L4"] = _label_largest_axis_range(T, "vertebrae_L4", geom, si)
    r5, rec["L5"] = _label_largest_axis_range(T, "vertebrae_L5", geom, si)
    if r4 is None or r5 is None:
        rec["sad_mm"] = "NA:no_L4_or_L5"
        return rec
    rec["L4_z_range_mm"], rec["L5_z_range_mm"] = list(r4), list(r5)
    zm = 0.5 * (r4[0] + r5[1])
    zc, _ = _axis_world(geom, si)
    k, nt = meas_mid_slice_v181(zc, zm)
    rec.update({"z_mid_mm": zm, "slice_index": k, "slice_z_mm": float(zc[k]), "n_slices_at_min_distance": nt})
    b, m = Bd.crop(SAD_BODY_LABEL)
    if b is None:
        rec["sad_mm"] = "NA:no_body_trunc"
        return rec
    big, n, ntie = largest_component_v182(m)
    rec["body_trunc"] = {"n_components": n, "n_largest_ties": ntie, "n_points_largest": int(big.sum())}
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
    yc, _ = _axis_world(geom, ap)
    yv = yc[yi]
    rec.update({"sad_mm": float(yv.max() - yv.min()), "y_max_mm": float(yv.max()), "y_min_mm": float(yv.min()), "n_points_in_slice": int(len(yv))})
    return rec


def _xyz_view_v210(arr, affine):
    aff = np.asarray(affine, dtype=float)
    A = aff[:3, :3]
    wax = [int(np.argmax(np.abs(A[:, i]))) for i in range(3)]
    assert sorted(wax) == [0, 1, 2], "not axis aligned"
    shp = arr.shape
    perm = [wax.index(w) for w in range(3)]
    arr = arr.transpose(perm)
    co = []
    for w in range(3):
        i = perm[w]
        c = aff[w, 3] + A[w, i] * np.arange(shp[i])
        if c[0] > c[-1]:
            arr, c = np.flip(arr, axis=w), c[::-1]
        co.append(c)
    return arr, co


MEAS_METHOD_VERSION_V220 = "methods_measure_v2_2_0"


XIPH_HU_V220 = 150.0


XIPH_TOP_MM_V220 = 20.0


XIPH_BOX_X_MM_V220 = 8.0


XIPH_BOX_Y_MM_V220 = 25.0


XIPH_BOX_ZLO_MM_V220 = 80.0


XIPH_BOX_ZHI_MM_V220 = 5.0


XIPH_LINK_DZ_MM_V220 = 15.0


XIPH_LINK_X_MM_V220 = 10.0


XIPH_LINK_Y_MM_V220 = 15.0


XIPH_LINK_MIN_V220 = 20


def meas_xiphoid_v220(ct, total_map, total_nid, geom, x_mid=None):
    T, co = _xyz_view_v210(total_map, geom.affine)
    xs, ys, zs = co
    sid = total_nid["sternum"]
    S = T == sid
    if not S.any():
        return {"state": "NA:no_sternum", "method": MEAS_METHOD_VERSION_V220}
    ii, jj, kk = np.nonzero(S)
    lab, n = ndi.label(S, structure=np.ones((3, 3, 3)))
    big = np.argmax(np.bincount(lab[ii, jj, kk])) if n > 1 else 1
    Sb = lab == big
    del lab
    ii, jj, kk = np.nonzero(Sb)
    z_st = float(zs[kk].min())
    sel = zs[kk] <= z_st + XIPH_TOP_MM_V220
    x_s, y_s = float(xs[ii[sel]].mean()), float(ys[jj[sel]].mean())
    bx = np.nonzero(np.abs(xs - x_s) <= XIPH_BOX_X_MM_V220)[0]
    by = np.nonzero(np.abs(ys - y_s) <= XIPH_BOX_Y_MM_V220)[0]
    bz = np.nonzero((zs >= z_st - XIPH_BOX_ZLO_MM_V220) & (zs <= z_st + XIPH_BOX_ZHI_MM_V220))[0]
    sl = (slice(bx.min(), bx.max() + 1), slice(by.min(), by.max() + 1), slice(bz.min(), bz.max() + 1))
    Cx, _ = _xyz_view_v210(ct, geom.affine)
    Cb = Cx[sl].astype(np.int16).astype(float)
    Tb = T[sl]
    Sbb = Sb[sl]
    M = ((Cb >= XIPH_HU_V220) & ((Tb == 0) | (Tb == sid))) | Sbb
    lab2, n2 = ndi.label(M, structure=np.ones((3, 3, 3)))
    ids = np.unique(lab2[Sbb])
    ids = ids[ids > 0]
    comp = np.isin(lab2, ids)
    zsub, xsub, ysub = zs[bz.min():bz.max() + 1], xs[bx.min():bx.max() + 1], ys[by.min():by.max() + 1]
    sizes = np.bincount(lab2.ravel())
    linked = []
    while True:
        _, _, k2 = np.nonzero(comp)
        kt = k2.min()
        i3, j3 = np.nonzero(comp[:, :, kt])
        tx, ty, tz = xsub[i3].mean(), ysub[j3].mean(), zsub[kt]
        add = None
        for L in range(1, n2 + 1):
            if L in ids or L in linked or sizes[L] < XIPH_LINK_MIN_V220:
                continue
            iL, jL, kL = np.nonzero(lab2 == L)
            top = zsub[kL.max()]
            if not (tz - XIPH_LINK_DZ_MM_V220 <= top < tz):
                continue
            kk_top = kL == kL.max()
            if abs(xsub[iL[kk_top]].mean() - tx) <= XIPH_LINK_X_MM_V220 and abs(ysub[jL[kk_top]].mean() - ty) <= XIPH_LINK_Y_MM_V220:
                add = L
                break
        if add is None:
            break
        linked.append(add)
        comp = comp | (lab2 == add)
    _, _, k2 = np.nonzero(comp)
    kb = k2.min()
    z_bone = float(zsub[kb])
    i3, j3 = np.nonzero(comp[:, :, kb])
    res = {"state": "ok", "z": z_bone, "z_st": z_st, "x_s": x_s, "y_s": y_s, "ext_mm": z_st - z_bone, "n_unlabeled_bone": int((comp & ~Sbb).sum()),
           "n_linked": len(linked), "tip_x": float(xsub[i3].mean()), "tip_y": float(ysub[j3].mean()), "hu": XIPH_HU_V220, "method": MEAS_METHOD_VERSION_V220}
    if x_mid is not None:
        px, py = xsub[i3], ysub[j3]
        j = int(np.argmin(np.abs(px - float(x_mid))))
        res["tip_point"] = [float(px[j]), float(py[j]), z_bone]
    return res


VERT_COUNT_V221 = ["L5", "L4", "L3", "L2", "L1"] + ["T%d" % i for i in range(12, 0, -1)] + ["C%d" % i for i in range(7, 0, -1)]


VERT_MIN_POINTS_V221 = 20


VERT_FRONT_MM_V221 = 30.0


VERT_SMOOTH_MM_V221 = 15.0


VERT_CYL_MM_V221 = 8.0


VERT_ON_FRAC_V221 = 0.6


VERT_MIN_LEN_MM_V221 = 8.0


VERT_RIB_MM_V221 = 45.0


VERT_SACRAL_FRAC_V221 = 0.9


def meas_vertebral_bodies_v221(T, xs, ys, zs, inv_t):
    from scipy.ndimage import median_filter
    vids = [inv_t["vertebrae_%s" % n] for n in ["C%d" % i for i in range(1, 8)] + ["T%d" % i for i in range(1, 13)] + ["L%d" % i for i in range(1, 6)]]
    sac = [inv_t["vertebrae_S1"], inv_t["sacrum"]]
    V = np.isin(T, vids + sac)
    nz = T.shape[2]
    dz = float(zs[1] - zs[0])
    xb, yb = np.full(nz, np.nan), np.full(nz, np.nan)
    for k in range(nz):
        ii, jj = np.nonzero(V[:, :, k])
        if len(ii) < VERT_MIN_POINTS_V221:
            continue
        yv = ys[jj]
        m = yv >= yv.max() - VERT_FRONT_MM_V221
        xb[k], yb[k] = xs[ii[m]].mean(), yv[m].mean()
    ok = np.isfinite(xb)
    if ok.sum() < 10:
        return None
    kk = np.arange(nz)
    xb = np.interp(kk, kk[ok], xb[ok])
    yb = np.interp(kk, kk[ok], yb[ok])
    w = max(3, int(round(VERT_SMOOTH_MM_V221 / dz)) | 1)
    xb, yb = median_filter(xb, w, mode="nearest"), median_filter(yb, w, mode="nearest")
    n = np.zeros(nz)
    lab_of = []
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    for k in range(nz):
        if not ok[k]:
            lab_of.append({})
            continue
        cyl = (X - xb[k]) ** 2 + (Y - yb[k]) ** 2 <= VERT_CYL_MM_V221 ** 2
        sl = T[:, :, k][cyl]
        sl = sl[np.isin(sl, vids + sac)]
        n[k] = len(sl)
        u, cnt = np.unique(sl, return_counts=True)
        lab_of.append({int(a): int(b) for a, b in zip(u, cnt)})
    thr = VERT_ON_FRAC_V221 * np.percentile(n[n > 0], 90)
    on = n >= thr

    def runs(b):
        r, s = [], None
        for i, v in enumerate(b):
            if v and s is None:
                s = i
            if not v and s is not None:
                r.append((s, i - 1))
                s = None
        if s is not None:
            r.append((s, len(b) - 1))
        return r
    mn = max(1, int(round(VERT_MIN_LEN_MM_V221 / dz)))
    for s, e in runs(on):
        if e - s + 1 < mn:
            on[s:e + 1] = False
    inv = {v: k for k, v in inv_t.items()}
    rib_ids = [v for k2, v in inv_t.items() if k2.startswith("rib_left_") or k2.startswith("rib_right_")]
    out = []
    for s, e in runs(on):
        tot = {}
        for k in range(s, e + 1):
            for a, b in lab_of[k].items():
                tot[a] = tot.get(a, 0) + b
        if not tot:
            continue
        top = max(tot, key=tot.get)
        ssum = sum(tot.values())
        nrib = 0
        for k in range(s, e + 1):
            near = (X - xb[k]) ** 2 + (Y - yb[k]) ** 2 <= VERT_RIB_MM_V221 ** 2
            nrib += int(np.isin(T[:, :, k][near], rib_ids).sum())
        out.append(dict(k0=int(s), k1=int(e), z_lo=float(zs[s]), z_hi=float(zs[e]), ts=inv[top].replace("vertebrae_", ""), frac=round(tot[top] / ssum, 3), n_rib=nrib,
                        mix={inv[a].replace("vertebrae_", ""): round(b / ssum, 3) for a, b in sorted(tot.items(), key=lambda t: -t[1]) if b / ssum >= 0.05},
                        x_b=float(xb[(s + e) // 2]), y_b=float(yb[(s + e) // 2])))
    isac = [i for i, b in enumerate(out) if b["mix"].get("S1", 0) + b["mix"].get("sacrum", 0) >= VERT_SACRAL_FRAC_V221]
    if not isac:
        return dict(bodies=out, xb=xb.tolist(), yb=yb.tolist(), state="no_sacrum")
    i0 = max(isac)
    for j, b in enumerate(out[i0 + 1:]):
        b["count"] = VERT_COUNT_V221[j] if j < len(VERT_COUNT_V221) else "?"
    for b in out[:i0 + 1]:
        b["count"] = "sacral"
    diff = [b for b in out if b.get("count") in VERT_COUNT_V221 and b["count"] != b["ts"]]
    ribbed = [b for b in out[i0 + 1:] if b["n_rib"] >= 50]
    low_rib = ribbed[0]["count"] if ribbed else None
    return dict(bodies=out, xb=xb.tolist(), yb=yb.tolist(), state="same" if not diff else "differ", n_differ=len(diff),
                lowest_rib_body=low_rib, rib_agrees=(low_rib == "T12"))
