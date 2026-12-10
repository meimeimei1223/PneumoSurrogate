"""Copied from the research code of the study without changing the code (comments and docstrings removed). Sources: ../REUSE_vendor.csv."""
import numpy as np
import nibabel as nib
from scipy import ndimage as ndi
import itertools as _rr_it
from collections import deque as _rr_deque

FILL_VALUE = -1024


RIB_ATTACH_MM = 15.0


ST26 = np.ones((3, 3, 3), bool)


LUNG_LEFT = ["lung_upper_lobe_left", "lung_lower_lobe_left"]


LUNG_RIGHT = ["lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right"]


VERT = (["vertebrae_C%d" % i for i in range(1, 8)] + ["vertebrae_T%d" % i for i in range(1, 13)]
        + ["vertebrae_L%d" % i for i in range(1, 6)] + ["vertebrae_S1"])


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
        raise ValueError("ラベルの形か affine が CT と違う: %s" % path)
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


DEFACE_V3_DELTA = 0.01


DEFACE_DELTA = 0.02


def fill_fraction_per_slice(ct, geom, fill=FILL_VALUE):
    v = np.moveaxis(np.asarray(ct), (geom.lr, geom.ap, geom.si), (0, 1, 2))
    return (v == fill).mean(axis=(0, 1))


def deface_region(ct, geom, T, delta=DEFACE_DELTA, fill=FILL_VALUE, frac=None):
    nk = geom.shape[geom.si]
    zk = geom.world_z(np.arange(nk))
    f = np.asarray(frac) if frac is not None else fill_fraction_per_slice(ct, geom, fill)
    l1 = label_extent(T, ["vertebrae_L1"], geom)
    l5 = label_extent(T, ["vertebrae_L5"], geom)
    rule = {DEFACE_V3_DELTA: "criteria.md v3 1.1", DEFACE_DELTA: "criteria.md v4 1.1"}.get(float(delta), "criteria.md 1.1 (差の線だけを変えた確かめ)")
    res = {"rule": rule, "fill_value": fill, "delta": float(delta), "frac_per_slice": f, "n_slices": 0}
    if l1 is None or l5 is None:
        res.update({"error": "NA:no_L1_or_L5", "mask": np.zeros(geom.shape, bool)})
        return res
    lum = (zk >= l5["bottom"]) & (zk <= l1["top"])
    b = float(np.median(f[lum]))
    res.update({"baseline_b": b, "l1_top_mm": float(l1["top"]), "l5_bottom_mm": float(l5["bottom"]), "n_lumbar_slices": int(lum.sum())})
    above = zk >= l1["top"]
    hit = above & (f - b >= delta)
    ks = np.flatnonzero(hit)
    if ks.size == 0:
        res.update({"n_region_slices": 0, "mask": np.zeros(geom.shape, bool),
                    "max_excess_below_region": float((f[above] - b).max()) if above.any() else "NA:no_slice_above_L1"})
        return res
    zb = float(zk[ks].min())
    region = zk >= zb
    below = above & ~region
    shp = [1, 1, 1]
    shp[geom.si] = -1
    mask = (np.asarray(ct) == fill) & region.reshape(shp)
    res.update({"n_slices": int(ks.size), "z_top": float(zk[ks].max()), "z_bottom": zb, "n_region_slices": int(region.sum()),
                "max_excess_below_region": float((f[below] - b).max()) if below.any() else "NA:no_slice_between",
                "mask": mask})
    return res


def vertebra_check(T, geom, attach_mm=RIB_ATTACH_MM):
    res = {"present": {v: T.present(v) for v in VERT},
           "n_cervical_present": sum(T.present("vertebrae_C%d" % i) for i in range(1, 8)),
           "n_thoracic_present": sum(T.present("vertebrae_T%d" % i) for i in range(1, 13)),
           "n_lumbar_present": sum(T.present("vertebrae_L%d" % i) for i in range(1, 6)),
           "sacrum_present": T.present("sacrum"), "S1_present": T.present("vertebrae_S1")}
    vid = {T.nid[v]: v for v in VERT if T.present(v)}
    pad = int(np.ceil(attach_mm / min(geom.zooms))) + 1
    attach, dist = {}, {}
    for s in ["left", "right"]:
        for k in range(1, 13):
            r = "rib_%s_%d" % (s, k)
            b, m = T.crop([r], pad=pad)
            if b is None:
                continue
            d = ndi.distance_transform_edt(~m, sampling=geom.zooms)
            sub = T.map[b]
            best, bd = None, np.inf
            for i, name in vid.items():
                sel = sub == i
                if sel.any():
                    md = float(d[sel].min())
                    if md < bd:
                        best, bd = name, md
            attach[r] = best if bd <= attach_mm else None
            dist[r] = bd if np.isfinite(bd) else None
    res["rib_attach"] = attach
    res["rib_attach_dist_mm"] = dist
    tw = sorted({v for v in attach.values() if v and v.startswith("vertebrae_T")}, key=lambda x: int(x.split("T")[1]))
    res["n_thoracic_with_rib"] = len(tw)
    res["thoracic_with_rib"] = tw
    res["non_thoracic_with_rib"] = sorted({v for v in attach.values() if v and not v.startswith("vertebrae_T")})
    match, mism = 0, []
    for r, v in attach.items():
        if v is None:
            continue
        k = int(r.split("_")[-1])
        ok = v in ("vertebrae_T%d" % k, "vertebrae_T%d" % (k - 1))
        match += ok
        if not ok:
            mism.append("%s->%s" % (r, v.replace("vertebrae_", "")))
    res["n_rib_present"] = len(attach)
    res["n_rib_with_vertebra"] = sum(1 for v in attach.values() if v)
    res["n_rib_number_match"] = match
    res["rib_number_mismatch"] = mism
    cz = []
    for v in VERT:
        if T.present(v):
            b, m = T.crop([v])
            ks = np.flatnonzero(m.any(axis=tuple(i for i in range(3) if i != geom.si)))
            prof = m.sum(axis=tuple(i for i in range(3) if i != geom.si))[ks]
            cz.append((v, float(geom.world_z(b[geom.si].start + (prof * ks).sum() / prof.sum()))))
    res["n_order_violations"] = sum(1 for a, c in zip(cz, cz[1:]) if not a[1] > c[1])
    return res


def body_edge_slices(body_trunc, geom, z_lo=None, z_hi=None):
    lr, ap, si = geom.lr, geom.ap, geom.si
    v = np.moveaxis(body_trunc, (lr, ap, si), (0, 1, 2))
    zk = geom.world_z(np.arange(v.shape[2]))
    sel = np.ones(v.shape[2], bool)
    if z_lo is not None:
        sel &= zk >= z_lo
    if z_hi is not None:
        sel &= zk <= z_hi
    out = {}
    anyt = np.zeros(v.shape[2], bool)
    for ax in (0, 1):
        lo = np.take(v, 0, axis=ax).any(axis=0)
        hi = np.take(v, v.shape[ax] - 1, axis=ax).any(axis=0)
        out["n_slices_touch_" + geom.edge_name((lr, ap)[ax], False)] = int((lo & sel).sum())
        out["n_slices_touch_" + geom.edge_name((lr, ap)[ax], True)] = int((hi & sel).sum())
        anyt |= lo | hi
    out["n_slices_touch_any"] = int((anyt & sel).sum())
    out["n_slices_in_range"] = int(sel.sum())
    top_k = v.shape[2] - 1 if geom.axcodes[si] == "S" else 0
    bot_k = 0 if geom.axcodes[si] == "S" else v.shape[2] - 1
    area = geom.zooms[lr] * geom.zooms[ap]
    out["top_slice_area_mm2"] = float(v[:, :, top_k].sum() * area)
    out["bottom_slice_area_mm2"] = float(v[:, :, bot_k].sum() * area)
    return out


def arms_vs_trunk(body, geom, z_ref):
    lr, ap, si = geom.lr, geom.ap, geom.si
    v = np.moveaxis(body, (lr, ap, si), (0, 1, 2))
    above = geom.world_z(np.arange(v.shape[2])) > z_ref
    kk = [k for k in np.flatnonzero(above) if (v[:, :, k] == 2).any()]
    res = {"z_ref": float(z_ref), "n_slices_with_arm": len(kk)}
    if not kk:
        res.update({"n_slices_arm_touch_trunk": 0, "min_dist_arm_trunk_mm": "NA:no_arm_above_z_ref"})
        return res
    touch, dmin = 0, np.inf
    sp = (geom.zooms[lr], geom.zooms[ap])
    for k in kk:
        t = v[:, :, k] == 1
        a = v[:, :, k] == 2
        if t.any():
            touch += bool((ndi.binary_dilation(t, structure=np.ones((3, 3), bool)) & a).any())
            d = ndi.distance_transform_edt(~t, sampling=sp)
            dmin = min(dmin, float(d[a].min()))
    res["n_slices_arm_touch_trunk"] = int(touch)
    res["min_dist_arm_trunk_mm"] = dmin if np.isfinite(dmin) else "NA:no_trunk_in_arm_slices"
    return res


CRITERIA_VERSION = "criteria.md v7 (2026-11-17。v1 から：黒く消された断面の判定 D-038、その差の線 0.02 D-039、モデルの下の切り口 D-036、腹部だけの CT の体の外形の項目 1.3、上の切り口を解剖の目印で決める D-040、1.2 の胸水 20 mL 未満・心嚢水 50 mL 以下・腸の径を外す D-046)"


CRIT_LOWER_MIN_MM = 75.0


CRIT_N_THORACIC = 12


CRIT_N_LUMBAR = 5


CRIT_BODY_EDGE_MAX = 0


CRIT_ARM_TOUCH_MAX = 60


CRIT_PLEURAL_LT_ML = 20.0


CRIT_PERICARDIAL_MAX_ML = 50.0


MODEL_BELOW_ISCHIAL_MM = 75.0


MARGIN_DECIMALS = 3


def model_range_z(cut_z, ischial_low_z, image_z_top, image_z_bottom, whole_body=True):
    if not whole_body:
        return float(image_z_bottom), float(image_z_top)
    return max(float(image_z_bottom), float(ischial_low_z) - MODEL_BELOW_ISCHIAL_MM), float(cut_z)


def _num(x):
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, (bool, np.bool_)) and np.isfinite(x)


def criteria_1_2(v, apply_body_edge=True):
    lim = [("body_edge_slices_model", CRIT_BODY_EDGE_MAX, "le"), ("arm_touch_slices", CRIT_ARM_TOUCH_MAX, "le"),
           ("pleural_mL", CRIT_PLEURAL_LT_ML, "lt"), ("pericardial_mL", CRIT_PERICARDIAL_MAX_ML, "le")]
    r = {}
    for k, lim_v, op in lim:
        x = v.get(k)
        if k == "body_edge_slices_model" and not apply_body_edge:
            r[k] = {"value": "NA:not_applied_abd", "pass": True}
            continue
        ok = _num(x) and (float(x) < lim_v if op == "lt" else float(x) <= lim_v)
        r[k] = {"value": x, "pass": bool(ok)}
    r["pass_1_2"] = all(x["pass"] for x in r.values())
    return r


UPPER_CUT_ABOVE_MM = 10.0


CUT_TOP_LABELS = ("vertebrae_T1", "rib_left_1", "rib_right_1", "lung_upper_lobe_left", "lung_lower_lobe_left",
                  "lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right")


ISCHIAL_LABELS = ("hip_left", "hip_right")


def cut_planes(T, geom, above_mm=UPPER_CUT_ABOVE_MM):
    tops, alltops, hb, hball, ncomp = {}, {}, {}, {}, {}
    for n in CUT_TOP_LABELS + ISCHIAL_LABELS:
        e = label_extent(T, [n], geom)
        if e is None:
            continue
        ncomp[n] = e["n_comp"]
        if n in CUT_TOP_LABELS:
            tops[n], alltops[n] = float(e["top"]), float(e["all_top"])
        else:
            hb[n], hball[n] = float(e["bottom"]), float(e["all_bottom"])
    res = {"tops": tops, "missing_top": [n for n in CUT_TOP_LABELS if n not in tops], "above_mm": float(above_mm),
           "hip_bottoms": hb, "tops_all_points": alltops, "hip_bottoms_all_points": hball, "n_comp": ncomp}
    if tops:
        mx = max(tops.values())
        by_all = [n for n in CUT_TOP_LABELS if n in tops and tops[n] == mx]
        res.update({"cut_z": mx + float(above_mm), "max_top_z": mx, "by": by_all[0], "by_all": by_all})
    else:
        res["error"] = "NA:no_structure"
    if len(hb) == 2:
        res["ischial_low_z"] = min(hb.values())
        res["z_75"] = res["ischial_low_z"] - MODEL_BELOW_ISCHIAL_MM
    else:
        res["ischial_error"] = "NA:hip_missing"
    return res


def cut_structure(name):
    return {"vertebrae_T1": "T1", "rib_left_1": "rib1", "rib_right_1": "rib1"}.get(name, "lung" if str(name).startswith("lung_") else str(name))


def deface_hits_between(d, geom, z_lo, z_hi, delta=DEFACE_DELTA):
    if "baseline_b" not in d:
        return {"error": d.get("error", "NA:no_baseline")}
    zk = geom.world_z(np.arange(geom.shape[geom.si]))
    ex = np.asarray(d["frac_per_slice"], dtype=float) - float(d["baseline_b"])
    m = (zk >= z_lo) & (zk <= z_hi)
    hit = m & (ex >= delta)
    return {"z_lo": float(z_lo), "z_hi": float(z_hi), "delta": float(delta), "n_slices_in_range": int(m.sum()), "n_hit": int(hit.sum()),
            "z_hit_top": float(zk[hit].max()) if hit.any() else None, "z_hit_bottom": float(zk[hit].min()) if hit.any() else None,
            "max_excess_in_range": float(ex[m].max()) if m.any() else None,
            "n_excess_002_01": int((m & (ex >= 0.02) & (ex < 0.1)).sum())}


def _crit_lower_vertebrae(v, r):
    hb = [v.get("hip_left_bottom"), v.get("hip_right_bottom")]
    if all(_num(x) for x in hb) and _num(v.get("image_z_bottom")):
        m = round(min(float(x) for x in hb) - float(v["image_z_bottom"]), MARGIN_DECIMALS)
        r["lower_margin_mm"] = {"value": m, "pass": m >= CRIT_LOWER_MIN_MM}
    else:
        r["lower_margin_mm"] = {"value": "NA:hip_missing", "pass": False}
    r["n_thoracic"] = {"value": v.get("n_thoracic"), "pass": v.get("n_thoracic") == CRIT_N_THORACIC}
    r["n_lumbar"] = {"value": v.get("n_lumbar"), "pass": v.get("n_lumbar") == CRIT_N_LUMBAR}
    r["sacrum"] = {"value": bool(v.get("sacrum")), "pass": bool(v.get("sacrum"))}


def criteria_1_1_v5(v):
    r = {}
    if _num(v.get("cut_z")) and _num(v.get("image_z_top")):
        m = round(float(v["image_z_top"]) - float(v["cut_z"]), MARGIN_DECIMALS)
        r["cut_inside_image_mm"] = {"value": m, "pass": m >= 0}
    else:
        r["cut_inside_image_mm"] = {"value": v.get("cut_z") if isinstance(v.get("cut_z"), str) else "NA:no_cut", "pass": False}
    n = v.get("n_deface_hit")
    if isinstance(n, (int, np.integer)) and not isinstance(n, (bool, np.bool_)):
        r["no_deface_cut_to_l1"] = {"value": int(n), "pass": int(n) == 0}
    else:
        r["no_deface_cut_to_l1"] = {"value": n if isinstance(n, str) and n.startswith("NA:") else "NA:no_value", "pass": False}
    _crit_lower_vertebrae(v, r)
    r["pass_1_1"] = all(x["pass"] for x in r.values())
    return r


CRIT_LOWER_MIN_MM_V816 = 25.0


def model_lower_cut_z_v3312(ischial_low_z, image_z_bottom):
    if not (_num(ischial_low_z) and _num(image_z_bottom)):
        return None
    return max(float(ischial_low_z) - MODEL_BELOW_ISCHIAL_MM, float(image_z_bottom))


def lower_margin_v816(r):
    out = {k: dict(x) for k, x in r.items() if k != "pass_1_1"}
    lm = out["lower_margin_mm"]
    lm["pass"] = bool(_num(lm["value"]) and lm["value"] >= CRIT_LOWER_MIN_MM_V816)
    out["pass_1_1"] = all(x["pass"] for x in out.values())
    return out


def upper_cut_v3314(cp, d, geom, delta=DEFACE_DELTA):
    if "max_top_z" not in cp:
        return {"error": cp.get("error", "NA:no_structure")}
    if "baseline_b" not in d:
        return {"error": d.get("error", "NA:no_baseline")}
    zk = geom.world_z(np.arange(geom.shape[geom.si]))
    ex = np.asarray(d["frac_per_slice"], dtype=float) - float(d["baseline_b"])
    top, plane = float(cp["max_top_z"]), float(cp["cut_z"])
    hit = (zk > top) & (zk <= plane) & (ex >= delta)
    out = {"max_top_z": top, "cut_z_v3313": plane, "delta": float(delta), "n_deface_above_top": int(hit.sum())}
    if not hit.any():
        out.update({"cut_z": plane, "rule": "top_plus_10", "z_deface_above_lowest": None, "lowered_mm": 0.0, "cut_below_top_mm": top - plane})
        return out
    zlow = float(zk[hit].min())
    below = zk[zk < zlow]
    if not below.size:
        out.update({"error": "NA:no_slice_below_deface", "z_deface_above_lowest": zlow})
        return out
    cz = float(below.max())
    out.update({"cut_z": cz, "rule": "below_deface", "z_deface_above_lowest": zlow, "lowered_mm": plane - cz, "cut_below_top_mm": top - cz})
    return out


ITEMS_V817 = ("cut_inside_image_mm", "no_deface_top_to_l1", "lower_margin_mm", "n_thoracic", "n_lumbar", "sacrum")


def criteria_1_1_v817(v):
    w = dict(v)
    w["n_deface_hit"] = v.get("n_deface_hit_top")
    r5 = lower_margin_v816(criteria_1_1_v5(w))
    out = {}
    for k in ITEMS_V817:
        out[k] = dict(r5["no_deface_cut_to_l1" if k == "no_deface_top_to_l1" else k])
    out["pass_1_1"] = all(x["pass"] for x in out.values())
    return out


def effusion_volumes(eff, T, geom):
    vml = geom.voxel_ml()
    vx = ["vertebrae_T%d" % i for i in range(1, 13)] + ["vertebrae_L%d" % i for i in range(1, 6)]
    bsp, spine = T.crop(vx)
    if bsp is not None:
        lr_prof = spine.sum(axis=tuple(i for i in range(3) if i != geom.lr))
        mid_i = bsp[geom.lr].start + float((lr_prof * np.arange(lr_prof.size)).sum() / lr_prof.sum())
        mid_from = "vertebrae_T1_L5"
    else:
        mid_i = geom.shape[geom.lr] / 2
        mid_from = "image_center_no_vertebra"
    pe = eff.map == eff.nid["pleural_effusion"]
    idx = np.arange(geom.shape[geom.lr])
    left_side = (idx > mid_i) if geom.axcodes[geom.lr] == "L" else (idx < mid_i)
    shp = [1, 1, 1]
    shp[geom.lr] = -1
    left_side = left_side.reshape(shp)
    return {"pleural_mL": float(pe.sum() * vml), "pleural_left_mL": float((pe & left_side).sum() * vml),
            "pleural_right_mL": float((pe & ~left_side).sum() * vml),
            "pericardial_mL": float((eff.map == eff.nid["pericardial_effusion"]).sum() * vml),
            "midline_x_mm": float(geom.world_x(mid_i)), "midline_from": mid_from}


def bowel_max_diameter(T, geom, names=("small_bowel", "colon", "duodenum")):
    out = {}
    for n in names:
        b, m = T.crop([n], pad=2)
        if b is None:
            out[n] = "NA:no_label"
            continue
        d = ndi.distance_transform_edt(m, sampling=geom.zooms)
        i = np.unravel_index(int(np.argmax(d)), d.shape)
        out[n] = {"max_diameter_mm": float(2 * d[i]), "z_mm": float(geom.world_z(i[geom.si] + b[geom.si].start))}
    return out


MESH_OUT, MESH_BONE, MESH_CART, MESH_MUSCLE, MESH_HEART, MESH_MEDIA, MESH_THOR_R, MESH_ABD, MESH_SOFT, MESH_DIA, MESH_THOR_L = range(11)


MESH_TUBE = 11


MESH_NLAB = 12


MESH_NAMES = ("outside", "bone", "costal_cartilage", "muscle", "heart", "mediastinum", "thoracic_right", "abdominal", "soft",
              "diaphragm", "thoracic_left", "tube")


MESH_PART_ORDER = (1, 2, 3, 4, 5, 6, 10, 7)


MESH_IMAGE_ORDER_V26 = (1, 2, 3, 4, 5, 6, 10, "vessels", 7)


MESH_VESSEL_NAMES = ("aorta", "inferior_vena_cava", "iliac_artery_left", "iliac_artery_right", "iliac_vena_left", "iliac_vena_right")


MESH_TUBE_NAMES = MESH_VESSEL_NAMES + ("esophagus",)


MESH_IMAGE_ORDER = (1, 2, 3, 4, 5, 6, 10, MESH_TUBE, 7)


MESH_TISSUE_VERSION = "v2.8"


MESH_RULES_VERSION = "v2.8"


MESH_TIE_ORDER = (1, 2, 3, 4, 5, 6, 10, 11, 7, 8, 0)


MESH_IMAGE_ORDER_V29 = (1, 2, 3, 4, MESH_TUBE, 5, 6, 10, 7)


MESH_TIE_ORDER_V29 = (1, 2, 3, 4, 11, 5, 6, 10, 7, 8, 0)


MESH_METHOD_VERSION_V29 = "methods_mesh_v2_9"


MESH_IMAGE_ORDER_V30 = (1, 2, 3, MESH_TUBE, 4, 5, 6, 10, 7)


MESH_TIE_ORDER_V30 = (1, 2, 3, 11, 4, 5, 6, 10, 7, 8, 0)


MESH_METHOD_VERSION_V30 = "methods_mesh_v3_0"


MESH_METHODS = {"v2.8": {"image": "v2.8", "tie_order": MESH_TIE_ORDER, "rules": "v2.8", "name": "methods_mesh_v2_8", "ids": "v2.8"},
                "v2.9": {"image": "v2.9", "tie_order": MESH_TIE_ORDER_V29, "rules": "v2.8", "name": MESH_METHOD_VERSION_V29, "ids": "v2.8"},
                "v3.0": {"image": "v3.0", "tie_order": MESH_TIE_ORDER_V30, "rules": "v2.8", "name": MESH_METHOD_VERSION_V30, "ids": "v3.0"}}


MESH_SOLID = (1, 2, 3, 4, 5, 8, 9, 11)


MESH_CAVITY_TIE = (6, 10, 7)


MESH_CHEST_SIDE = (4, 5, 6, 10)


MESH_MESHED = (1, 2, 3, 4, 5, 6, 8, 9, 10, 11)


MESH_EPS = 1e-6


MESH_TASKS = ("total", "abdominal_muscles", "trunk_cavities", "pleural_pericard_effusion")


ST6 = ndi.generate_binary_structure(3, 1)


KUHN_PATHS = (("x", "y", "z"), ("x", "z", "y"), ("y", "x", "z"), ("y", "z", "x"), ("z", "x", "y"), ("z", "y", "x"))


_AX = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}


def mesh_affine_ok(A):
    R = np.asarray(A, dtype=np.float64)[:3, :3]
    S = np.abs(R) > np.abs(R).max() * MESH_EPS
    return bool((S.sum(axis=0) == 1).all() and (S.sum(axis=1) == 1).all())


def mesh_label_ids(cmaps, version="v2.8"):
    def pick(task, pred):
        return [(task, int(i)) for i, n in sorted(cmaps[task].items()) if pred(n)]
    bone = pick("total", lambda n: n.startswith(("vertebrae_", "rib_", "hip_", "femur_", "clavicula_", "scapula_", "humerus_"))
                or n in ("sacrum", "sternum", "skull"))
    if version == "v3.0":
        heart = (pick("total", lambda n: n == "heart") + pick("trunk_cavities", lambda n: n == "pericardium")
                 + pick("pleural_pericard_effusion", lambda n: n == "pericardial_effusion"))
        media = pick("trunk_cavities", lambda n: n == "mediastinum") + pick("total", lambda n: n == "trachea")
    elif version == "v2.8":
        heart = pick("total", lambda n: n == "heart")
        media = (pick("trunk_cavities", lambda n: n in ("pericardium", "mediastinum")) + pick("total", lambda n: n == "trachea")
                 + pick("pleural_pericard_effusion", lambda n: n == "pericardial_effusion"))
    else:
        raise ValueError("mesh_label_ids: version %r" % version)
    return {MESH_BONE: bone,
            MESH_CART: pick("total", lambda n: n == "costal_cartilages"),
            MESH_MUSCLE: pick("abdominal_muscles", lambda n: True)
            + pick("total", lambda n: n.startswith(("autochthon_", "iliopsoas_", "gluteus_"))),
            MESH_HEART: heart,
            MESH_MEDIA: media,
            MESH_THOR_R: pick("total", lambda n: n in LUNG_RIGHT),
            MESH_THOR_L: pick("total", lambda n: n in LUNG_LEFT),
            MESH_ABD: pick("trunk_cavities", lambda n: n == "abdominal_cavity"),
            "vessels": pick("total", lambda n: n in MESH_VESSEL_NAMES),
            MESH_TUBE: pick("total", lambda n: n in MESH_TUBE_NAMES),
            "pleural_effusion": pick("pleural_pericard_effusion", lambda n: n == "pleural_effusion"),
            "body": pick("body", lambda n: n == "body_trunc")}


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


def nearest_lobe_side(geom, query, right_lobes, left_lobes):
    from scipy.spatial import cKDTree
    right = query & right_lobes
    left = query & left_lobes & ~right_lobes
    rest = query & ~right_lobes & ~left_lobes
    info = {"n_points": int(query.sum()), "n_right": 0, "n_left": 0, "n_equal_distance": 0}
    n_eq = 0
    if rest.any():
        pe = _world_points(geom, rest)
        d = {}
        for side, lm in (("right", right_lobes), ("left", left_lobes)):
            if lm.any():
                pts = _world_points(geom, lm)
                idx = cKDTree(pts).query(pe)[1]
                d[side] = ((pe - pts[idx]) ** 2).sum(axis=1)
            else:
                d[side] = np.full(len(pe), np.inf)
        to_right = d["right"] <= d["left"]
        idx = np.nonzero(rest)
        right[tuple(a[to_right] for a in idx)] = True
        left[tuple(a[~to_right] for a in idx)] = True
        n_eq = int((d["right"] == d["left"]).sum())
    info.update(n_right=int(right.sum()), n_left=int(left.sum()), n_equal_distance=n_eq)
    return right, left, info


def mesh_pleural_side(maps, ids, geom):
    def mask_of(items):
        m = np.zeros(geom.shape, bool)
        for t, i in items:
            m |= maps[t] == i
        return m
    eff = mask_of(ids["pleural_effusion"])
    if not eff.any():
        return nearest_lobe_side(geom, eff, eff, eff)
    return nearest_lobe_side(geom, eff, mask_of(ids[MESH_THOR_R]), mask_of(ids[MESH_THOR_L]))


def mesh_tissue_image(maps, ids, geom, version=MESH_TISSUE_VERSION):
    body = np.zeros(maps["body"].shape, bool)
    for t, i in ids["body"]:
        body |= maps[t] == i
    order = {"v3.0": MESH_IMAGE_ORDER_V30, "v2.9": MESH_IMAGE_ORDER_V29, "v2.8": MESH_IMAGE_ORDER, "v2.7": MESH_IMAGE_ORDER, "v2.6": MESH_IMAGE_ORDER_V26,
             "v2.5": MESH_PART_ORDER}[version]
    rank = {lab: r for r, lab in enumerate(order)}
    best = np.full(body.shape, 255, np.uint8)
    for t in MESH_TASKS:
        lut = np.full(256, 255, np.uint8)
        for lab in order:
            for tt, i in ids[lab]:
                if tt == t:
                    lut[i] = min(lut[i], rank[lab])
        np.minimum(best, lut[maps[t]], out=best)
    eR, eL, info = mesh_pleural_side(maps, ids, geom)
    best[eR] = np.minimum(best[eR], rank[MESH_THOR_R])
    best[eL] = np.minimum(best[eL], rank[MESH_THOR_L])
    lab_of_rank = np.full(256, MESH_SOFT, np.uint8)
    for r, lab in enumerate(order):
        lab_of_rank[r] = MESH_SOFT if lab == "vessels" else lab
    out = lab_of_rank[best]
    out[~body] = MESH_OUT
    return out, info


def mesh_grid(tissue, geom, z_top, z_75, h, tie_order=None):
    h = float(h)
    n = int(np.floor((z_top - z_75) / h + MESH_EPS))
    z0 = z_top - n * h
    cw = {}
    for ax in range(3):
        c, w = _axis_world(geom, ax)
        cw[w] = (ax, c)
    (axz, cz) = cw[2]
    kz = np.floor((cz - z0) / h + MESH_EPS).astype(np.int64)
    zsel = (kz >= 0) & (kz < n)
    body = tissue > 0
    lo, hi = {}, {}
    for w in (0, 1):
        ax, c = cw[w]
        sub = np.compress(zsel, body, axis=axz)
        has = sub.any(axis=tuple(a for a in range(3) if a != ax))
        if not has.any():
            raise ValueError("範囲の中に体の点が無い")
        lo[w] = h * np.floor(c[has].min() / h + MESH_EPS)
        hi[w] = h * (np.floor(c[has].max() / h + MESH_EPS) + 1)
    nx = int(round((hi[0] - lo[0]) / h))
    ny = int(round((hi[1] - lo[1]) / h))
    ix = np.floor((cw[0][1] - lo[0]) / h + MESH_EPS).astype(np.int64)
    iy = np.floor((cw[1][1] - lo[1]) / h + MESH_EPS).astype(np.int64)
    NL = MESH_NLAB
    counts = np.zeros((n, ny, nx, NL), np.int32)
    axx = cw[0][0]
    okx, oky = (ix >= 0) & (ix < nx), (iy >= 0) & (iy < ny)
    rest = [a for a in range(3) if a != axz]
    for s in np.flatnonzero(zsel):
        sl = [slice(None)] * 3
        sl[axz] = s
        t2 = tissue[tuple(sl)]
        if rest.index(axx) != 0:
            t2 = t2.T
        sel = okx[:, None] & oky[None, :]
        cell = (iy[None, :] * nx + ix[:, None])
        idx = cell[sel] * NL + t2[sel].astype(np.int64)
        counts[kz[s]] += np.bincount(idx, minlength=ny * nx * NL).reshape(ny, nx, NL).astype(np.int32)
    order = np.asarray(MESH_TIE_ORDER if tie_order is None else tie_order)
    lab = order[np.argmax(counts[..., order], axis=-1)].astype(np.int8)
    lab[counts.sum(axis=-1) == 0] = MESH_OUT
    return {"labels": lab, "origin": (float(lo[0]), float(lo[1]), float(z0)), "h": h, "shape": (n, ny, nx), "counts": counts,
            "n_points_in_range": counts.sum(axis=(0, 1, 2))}


def _dilate26_padded_outside(lab_mask, outside_value=True):
    p = np.pad(lab_mask, 1, constant_values=outside_value)
    return ndi.binary_dilation(p, structure=ST26)[1:-1, 1:-1, 1:-1]


def mesh_rules(lab, version=MESH_RULES_VERSION):
    L = lab.copy()
    ch = {}
    R6 = L == MESH_THOR_R
    L10 = L == MESH_THOR_L
    mR = R6 & _dilate26_padded_outside(L10, False)
    mL = L10 & _dilate26_padded_outside(R6, False)
    ch["split_right_to_mediastinum"] = int(mR.sum())
    ch["split_left_to_mediastinum"] = int(mL.sum())
    L[mR | mL] = MESH_MEDIA
    near_out = _dilate26_padded_outside(L == MESH_OUT, True)
    m = np.isin(L, (MESH_ABD, MESH_THOR_R, MESH_THOR_L)) & near_out
    ch["closing_abdominal"] = int((m & (L == MESH_ABD)).sum())
    ch["closing_thoracic_right"] = int((m & (L == MESH_THOR_R)).sum())
    ch["closing_thoracic_left"] = int((m & (L == MESH_THOR_L)).sum())
    L[m] = MESH_SOFT
    A = L == MESH_ABD
    S = np.isin(L, MESH_CHEST_SIDE)
    dA = _dilate26_padded_outside(A, False)
    dS = _dilate26_padded_outside(S, False)
    m1 = A & dS
    m2 = (L == MESH_SOFT) & dA & dS
    ch["diaphragm_from_abdominal"] = int(m1.sum())
    ch["diaphragm_from_soft"] = int(m2.sum())
    L[m1 | m2] = MESH_DIA
    for lab_c, key in ((MESH_ABD, "fragments_abdominal"), (MESH_THOR_R, "fragments_thoracic_right"), (MESH_THOR_L, "fragments_thoracic_left")):
        M = L == lab_c
        tot = int(M.sum())
        cl, nc = ndi.label(M, structure=ST6)
        sizes = np.bincount(cl.ravel(), minlength=nc + 1)
        small = np.flatnonzero((sizes[1:] * 10) < tot) + 1
        mm = np.isin(cl, small) & M
        ch[key] = int(mm.sum())
        ch[key + "_n_components"] = int(small.size)
        L[mm] = MESH_SOFT
    Sd = np.isin(L, MESH_SOLID)
    cl, nc = ndi.label(Sd, structure=ST6)
    ch["solid_islands_cells"] = 0
    for k in ("abdominal", "thoracic_right", "thoracic_left", "outside"):
        ch["solid_islands_to_" + k] = 0
    ch["solid_islands_n_components"] = 0
    ch["solid_islands_tube_cells_kept"] = 0
    ch["solid_islands_tube_cells_changed"] = 0
    if nc > 1:
        sizes = np.bincount(cl.ravel(), minlength=nc + 1)
        u, first = np.unique(cl.ravel(), return_index=True)
        firstpos = dict(zip(u.tolist(), first.tolist()))
        mx = sizes[1:].max()
        cands = [c for c in range(1, nc + 1) if sizes[c] == mx]
        big = min(cands, key=lambda c: firstpos[c])
        isl = [c for c in range(1, nc + 1) if c != big]
        Lp = np.pad(L, 1, constant_values=MESH_OUT)
        clp = np.pad(cl, 1, constant_values=0)
        cav = (MESH_ABD, MESH_THOR_R, MESH_THOR_L)
        pairs = set()
        for d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            sh = np.roll(np.roll(np.roll(np.arange(Lp.size).reshape(Lp.shape), -d[0], 0), -d[1], 1), -d[2], 2)
            nb_lab = np.roll(np.roll(np.roll(Lp, -d[0], 0), -d[1], 1), -d[2], 2)
            sel = (clp > 0) & (clp != big) & np.isin(nb_lab, cav)
            for c, cell, lb in zip(clp[sel].tolist(), sh[sel].tolist(), nb_lab[sel].tolist()):
                pairs.add((c, cell, lb))
        cnt = {lb: np.zeros(nc + 1, np.int64) for lb in cav}
        for c, _, lb in pairs:
            cnt[lb][c] += 1
        name = {MESH_ABD: "abdominal", MESH_THOR_R: "thoracic_right", MESH_THOR_L: "thoracic_left", MESH_OUT: "outside"}
        ch["solid_islands_tube_cells_kept"] = 0
        ch["solid_islands_tube_cells_changed"] = 0
        for c in isl:
            m = cl == c
            tube_in = m & (L == MESH_TUBE)
            if version == "v2.7":
                ch["solid_islands_tube_cells_kept"] += int(tube_in.sum())
                m = m & ~tube_in
            else:
                ch["solid_islands_tube_cells_changed"] += int(tube_in.sum())
            best_n, dest = 0, MESH_OUT
            for lb in MESH_CAVITY_TIE:
                if cnt[lb][c] > best_n:
                    best_n, dest = int(cnt[lb][c]), lb
            ch["solid_islands_to_" + name[dest]] += int(m.sum())
            L[m] = dest
            ch["solid_islands_cells"] += int(m.sum())
        ch["solid_islands_n_components"] = len(isl)
    return L, ch


def _kuhn_offsets():
    out = []
    for p in KUHN_PATHS:
        v = [(0, 0, 0)]
        for a in p:
            last = v[-1]
            e = _AX[a]
            v.append((last[0] + e[0], last[1] + e[1], last[2] + e[2]))
        M = np.array([np.subtract(v[1], v[0]), np.subtract(v[2], v[0]), np.subtract(v[3], v[0])], float)
        if np.linalg.det(M) < 0:
            v = [v[0], v[2], v[1], v[3]]
        out.append(v)
    return out


KUHN_OFFSETS = _kuhn_offsets()


def mesh_tets(L, origin, h):
    n, ny, nx = L.shape
    meshed = np.isin(L, MESH_MESHED)
    used = np.zeros((n + 1, ny + 1, nx + 1), bool)
    for dk in (0, 1):
        for dj in (0, 1):
            for di in (0, 1):
                used[dk:dk + n, dj:dj + ny, di:di + nx] |= meshed
    vid = np.full(used.size, -1, np.int64)
    uflat = np.flatnonzero(used.ravel())
    vid[uflat] = np.arange(uflat.size)
    kk, jj, ii = np.unravel_index(uflat, used.shape)
    nodes = np.stack([origin[0] + ii * h, origin[1] + jj * h, origin[2] + kk * h], axis=1).astype(np.float64)
    ck, cj, ci = np.nonzero(meshed)
    VS = (ny + 1) * (nx + 1)
    VR = nx + 1

    def vflat(k, j, i):
        return (k * VS + j * VR + i)
    tets = np.empty((ck.size, 6, 4), np.int64)
    for t, offs in enumerate(KUHN_OFFSETS):
        for q, (di, dj, dk) in enumerate(offs):
            tets[:, t, q] = vid[vflat(ck + dk, cj + dj, ci + di)]
    tets = tets.reshape(-1, 4)
    tet_label = np.repeat(L[ck, cj, ci], 6).astype(np.int8)
    Lp = np.pad(L, 1, constant_values=MESH_OUT)
    ak, aj, ai = np.nonzero(L == MESH_ABD)
    tris = []
    n_abd_out = 0
    faces = (("x", -1, "y", "z", True), ("x", 1, "y", "z", False), ("y", -1, "x", "z", False), ("y", 1, "x", "z", True),
             ("z", -1, "x", "y", True), ("z", 1, "x", "y", False))
    nb_lab = []
    for ax, sg, u, v, swap in faces:
        d = {"x": (0, 0, 1), "y": (0, 1, 0), "z": (1, 0, 0)}[ax]
        nb_lab.append(Lp[ak + 1 + sg * d[0], aj + 1 + sg * d[1], ai + 1 + sg * d[2]])
    nb_lab = np.stack(nb_lab, axis=1)
    for c in range(ak.size):
        k, j, i = int(ak[c]), int(aj[c]), int(ai[c])
        for f, (ax, sg, u, v, swap) in enumerate(faces):
            lb = int(nb_lab[c, f])
            if lb == MESH_ABD:
                continue
            if lb == MESH_OUT:
                n_abd_out += 1
                continue
            base = [i, j, k]
            a_idx = {"x": 0, "y": 1, "z": 2}[ax]
            if sg > 0:
                base[a_idx] += 1
            A_ = tuple(base)
            B_ = list(A_)
            B_[{"x": 0, "y": 1, "z": 2}[u]] += 1
            C_ = list(A_)
            C_[{"x": 0, "y": 1, "z": 2}[v]] += 1
            D_ = list(B_)
            D_[{"x": 0, "y": 1, "z": 2}[v]] += 1
            ids_ = [int(vid[vflat(p[2], p[1], p[0])]) for p in (A_, B_, C_, D_)]
            a_, b_, c_, d_ = ids_
            t1, t2 = (a_, b_, d_), (a_, d_, c_)
            if swap:
                t1, t2 = (a_, d_, b_), (a_, c_, d_)
            tris.append(t1)
            tris.append(t2)
    press = np.asarray(tris, np.int64).reshape(-1, 3)
    return {"nodes": nodes, "tets": tets, "tet_label": tet_label, "press_tri": press, "n_abdominal_face_outside": int(n_abd_out),
            "node_grid_index": np.stack([ii, jj, kk], axis=1).astype(np.int64)}


COMP_AIR_MAX_HU = -500.0


COMP_FLUID_HU = (-10.0, 30.0)


COMP_TUMOR_HU = (20.0, 80.0)


COMP_FAT_HU = (-190.0, -30.0)


COMP_GI = ("esophagus", "stomach", "duodenum", "small_bowel", "colon")


COMP_LOBES = ("lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right", "lung_upper_lobe_left", "lung_lower_lobe_left")


COMP_TASKS = ("total", "body", "pleural_pericard_effusion", "trunk_cavities", "abdominal_muscles")


def comp_muscle_names(cmaps):
    return ([("abdominal_muscles", n) for _, n in sorted(cmaps["abdominal_muscles"].items())]
            + [("total", n) for _, n in sorted(cmaps["total"].items()) if n.startswith(("autochthon_", "iliopsoas_", "gluteus_"))])


def _largest_mL(mask, geom):
    if not mask.any():
        return 0.0, 0
    sl = ndi.find_objects(mask.astype(np.uint8))[0]
    n, _, _, big = comp_stats(mask[sl], geom)
    return float(big), int(n)


def trunk_composition(ct, maps, cmaps, geom, whole_body, nodules=None, nodules_note="NA:not_run", cut=None):
    vml = geom.voxel_ml()
    nid = {t: name_to_id(cmaps[t]) for t in cmaps}

    def lab(t, n):
        return maps[t] == nid[t][n]

    def labs(t, names):
        lut = np.zeros(256, bool)
        lut[[nid[t][n] for n in names if n in nid[t]]] = True
        return lut[maps[t]]

    def mL(m):
        return float(np.count_nonzero(m) * vml)

    res = {"voxel_mL": vml, "whole_body": bool(whole_body)}
    zc, _ = _axis_world(geom, geom.si)
    if whole_body:
        if cut is None:
            res["error"] = "NA:no_cut_given"
            return res
        res["cut"] = dict(cut)
        if not (_num(cut.get("cut_z")) and _num(cut.get("z_75"))):
            res["error"] = cut.get("error") or "NA:no_cut_value"
            return res
        z_lo, z_hi = float(cut["z_75"]), float(cut["cut_z"])
        sel = (zc >= z_lo) & (zc <= z_hi)
        res["range"] = {"kind": "model_range", "z_lo_mm": z_lo, "z_hi_mm": z_hi}
    else:
        sel = np.ones(zc.shape, bool)
        res["range"] = {"kind": "whole_image", "z_lo_mm": float(zc.min()), "z_hi_mm": float(zc.max())}
    shp = [1, 1, 1]
    shp[geom.si] = -1
    R = labs("body", ["body_trunc"]) & sel.reshape(shp)
    res["range"]["n_slices"] = int(sel.sum())
    hu = ct
    air = hu <= COMP_AIR_MAX_HU
    total_any = maps["total"] > 0
    ppe_any = maps["pleural_pericard_effusion"] > 0
    muscle = np.zeros(geom.shape, bool)
    for t in ("abdominal_muscles", "total"):
        muscle |= labs(t, [n for tt, n in comp_muscle_names(cmaps) if tt == t])
    res["body"] = {"body_trunc_mL": mL(R), "fat_mL": mL(R & (hu >= COMP_FAT_HU[0]) & (hu <= COMP_FAT_HU[1])), "muscle_mL": mL(R & muscle)}
    abd = R & lab("trunk_cavities", "abdominal_cavity")
    gi = labs("total", COMP_GI)
    gas = abd & air
    fluid = abd & ~total_any & (hu >= COMP_FLUID_HU[0]) & (hu <= COMP_FLUID_HU[1])
    fb, fn = _largest_mL(fluid, geom)
    res["abdomen"] = {"abdominal_cavity_mL": mL(abd), "gas_mL": mL(gas), "gas_in_gi_mL": mL(gas & gi), "gas_outside_gi_mL": mL(gas & ~gi),
                      "fluid_mL": mL(fluid), "fluid_largest_component_mL": fb, "fluid_n_components": fn}
    free = ~total_any & ~ppe_any & (hu >= COMP_TUMOR_HU[0]) & (hu <= COMP_TUMOR_HU[1])
    res["tumor"] = {}
    for key, name in (("thoracic", "thoracic_cavity"), ("abdominal", "abdominal_cavity")):
        cav = R & lab("trunk_cavities", name)
        m = cav & free
        b, n = _largest_mL(m, geom)
        res["tumor"][key] = {"cavity_mL": mL(cav), "mL": mL(m), "largest_component_mL": b, "n_components": n}
    if not whole_body:
        res["chest"] = "NA:not_measured_abd"
        return res
    thor = R & lab("trunk_cavities", "thoracic_cavity") & ~lab("trunk_cavities", "mediastinum") & ~lab("trunk_cavities", "pericardium")
    rl, ll = labs("total", LUNG_RIGHT), labs("total", LUNG_LEFT)
    sR, sL, info = nearest_lobe_side(geom, thor, rl, ll)
    eff = lab("pleural_pericard_effusion", "pleural_effusion")
    lobes = rl | ll
    ch = {"side_info": info}
    for side, m in (("right", sR), ("left", sL)):
        a = m & air
        ch[side] = {"pleural_space_mL": mL(m), "air_mL": mL(a), "air_frac": (mL(a) / mL(m)) if m.any() else "NA:no_pleural_space",
                    "unexplained_mL": mL(m & ~lobes & ~eff)}
    ar, al = ch["right"]["air_mL"], ch["left"]["air_mL"]
    ch["air_ratio_right_over_left"] = ar / al if al > 0 else "NA:left_air_zero"
    lv = {n: mL(R & lab("total", n)) for n in COMP_LOBES}
    tot = sum(lv.values())
    ch["lobes_mL"] = lv
    ch["lobes_frac"] = {n: (v / tot if tot > 0 else "NA:no_lobes") for n, v in lv.items()}
    ch["n_lobes_absent"] = int(sum(v == 0 for v in lv.values()))
    if nodules is not None:
        nm = R & (nodules == name_to_id(cmaps["lung_nodules"])["lung_nodules"])
        b, n = _largest_mL(nm, geom)
        ch["nodules"] = {"mL": mL(nm), "largest_component_mL": b, "n_components": n}
    else:
        ch["nodules"] = {"mL": nodules_note, "largest_component_mL": nodules_note, "n_components": nodules_note}
    res["chest"] = ch
    return res


def mesh_cavity_surface(L, origin, h, cavity_label, wall_labels):
    n, ny, nx = L.shape
    meshed = np.isin(L, MESH_MESHED)
    used = np.zeros((n + 1, ny + 1, nx + 1), bool)
    for dk in (0, 1):
        for dj in (0, 1):
            for di in (0, 1):
                used[dk:dk + n, dj:dj + ny, di:di + nx] |= meshed
    vid = np.full(used.size, -1, np.int64)
    uflat = np.flatnonzero(used.ravel())
    vid[uflat] = np.arange(uflat.size)
    VS = (ny + 1) * (nx + 1)
    VR = nx + 1
    wall = set(int(x) for x in wall_labels)
    Lp = np.pad(L, 1, constant_values=MESH_OUT)
    ak, aj, ai = np.nonzero(L == cavity_label)
    faces = (("x", -1, "y", "z", True), ("x", 1, "y", "z", False), ("y", -1, "x", "z", False), ("y", 1, "x", "z", True),
             ("z", -1, "x", "y", True), ("z", 1, "x", "y", False))
    ax_i = {"x": 0, "y": 1, "z": 2}
    nb_lab = []
    for ax, sg, u, v, swap in faces:
        d = {"x": (0, 0, 1), "y": (0, 1, 0), "z": (1, 0, 0)}[ax]
        nb_lab.append(Lp[ak + 1 + sg * d[0], aj + 1 + sg * d[1], ai + 1 + sg * d[2]])
    nb_lab = np.stack(nb_lab, axis=1) if ak.size else np.zeros((0, 6), L.dtype)
    tris = []
    n_wall = n_other = 0
    for c in range(ak.size):
        k, j, i = int(ak[c]), int(aj[c]), int(ai[c])
        for f, (ax, sg, u, v, swap) in enumerate(faces):
            lb = int(nb_lab[c, f])
            if lb == cavity_label:
                continue
            if lb not in wall:
                n_other += 1
                continue
            n_wall += 1
            base = [i, j, k]
            if sg > 0:
                base[ax_i[ax]] += 1
            A_ = tuple(base)
            B_ = list(A_)
            B_[ax_i[u]] += 1
            C_ = list(A_)
            C_[ax_i[v]] += 1
            D_ = list(B_)
            D_[ax_i[v]] += 1
            a_, b_, c_, d_ = [int(vid[p[2] * VS + p[1] * VR + p[0]]) for p in (A_, B_, C_, D_)]
            t1, t2 = (a_, b_, d_), (a_, d_, c_)
            if swap:
                t1, t2 = (a_, d_, b_), (a_, c_, d_)
            tris.append(t1)
            tris.append(t2)
    return {"tri": np.asarray(tris, np.int64).reshape(-1, 3), "n_faces_wall": int(n_wall), "n_faces_other": int(n_other)}


MEAS_METHOD_VERSION = "methods_measure_v1_1"


MEAS_SACRUM_LABELS = ("sacrum", "vertebrae_S1")


MEAS_PUB_X_MM = 25.0


MEAS_PUB_Y_MM = 5.0


MEAS_ASIS_DZ_MM = 40.0


MEAS_ASIS_Y_MM = 5.0


MEAS_UMB_X_MM = 6.0


MEAS_UMB_HALF_MM = 20.0


MEAS_UMB_MIN_DEPTH_MM = 3.0


MEAS_UMB_Z_LO_MM = 20.0


MEAS_UMB_Z_HI_MM = 20.0


MEAS_EDGE_SIGMA_MM = 6.0


MEAS_EDGE_MIN_MM = 60.0


MEAS_EDGE_ANGLE_DEG = 45.0


MEAS_EDGE_FALLBACK_DEG = 60.0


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


def meas_landmarks(T, body_map, body_nid, geom, grid):
    vert = [n for n in T.nid if n.startswith("vertebrae_")]
    vp = [meas_label_points(T, n, geom) for n in sorted(vert)]
    V = np.concatenate([p for p in vp if len(p)]) if any(len(p) for p in vp) else np.zeros((0, 3))
    res = {"method": MEAS_METHOD_VERSION}
    if not len(V):
        return {"error": "NA:no_vertebrae"}
    x_mid = float(np.median(V[:, 0]))
    res["x_mid"] = x_mid
    S = meas_label_points(T, "sacrum", geom)
    VS = np.concatenate([V, S]) if len(S) else V
    n, ny, nx = grid["shape"]
    h = float(grid["h"])
    z0 = float(grid["origin"][2])
    k = np.floor((VS[:, 2] - z0) / h + MESH_EPS).astype(np.int64)
    yl = np.full(n, np.nan)
    for kk in range(n):
        s = k == kk
        if s.any():
            yl[kk] = VS[s, 1].max()
    have = np.flatnonzero(np.isfinite(yl))
    if not len(have):
        return {"error": "NA:no_vertebrae_in_grid_layers"}
    filled = yl.copy()
    for kk in range(n):
        if not np.isfinite(filled[kk]):
            filled[kk] = yl[have[np.argmin(np.abs(have - kk))]]
    res["y_ant_layer"] = filled.tolist()
    res["n_layers_filled_from_nearest"] = int(n - len(have))
    SS = meas_sacrum_points(T, geom)
    res["y_sacrum_ant"] = float(SS[:, 1].max()) if len(SS) else "NA:no_sacrum_or_S1"
    HL, HR = meas_label_points(T, "hip_left", geom), meas_label_points(T, "hip_right", geom)
    if not (len(HL) and len(HR)):
        res["error"] = "NA:no_hip"
        return res
    res["z_iliac_top"] = float(min(HL[:, 2].max(), HR[:, 2].max()))
    H = np.concatenate([HL, HR])
    sym = H[np.abs(H[:, 0] - x_mid) <= MEAS_PUB_X_MM]
    if not len(sym):
        res["error"] = "NA:no_pubic_symphysis_points"
        return res
    top = sym[sym[:, 1] >= sym[:, 1].max() - MEAS_PUB_Y_MM]
    pt = top[np.lexsort((top[:, 0], np.abs(top[:, 0] - x_mid), -top[:, 1], -top[:, 2]))[0]]
    res["pubis_top"] = [float(v) for v in pt]
    res["z_pubis_low"] = float(sym[:, 2].min())
    for side, P in (("left", HL), ("right", HR)):
        Q = P[P[:, 2] > pt[2] + MEAS_ASIS_DZ_MM]
        if not len(Q):
            res["asis_" + side] = "NA:no_points_above_pubis_plus_40"
            continue
        Q = Q[Q[:, 1] >= Q[:, 1].max() - MEAS_ASIS_Y_MM]
        res["asis_" + side] = [float(v) for v in Q[np.lexsort((Q[:, 0], -np.abs(Q[:, 0] - x_mid), -Q[:, 1], -Q[:, 2]))[0]]]
    if isinstance(res.get("asis_left"), list) and isinstance(res.get("asis_right"), list):
        res["z_asis_low"] = float(min(res["asis_left"][2], res["asis_right"][2]))
    else:
        res["z_asis_low"] = "NA:no_asis"
    St = meas_label_points(T, "sternum", geom)
    res["z_xiphoid"] = float(St[:, 2].min()) if len(St) else "NA:no_sternum"
    L2, L3, L4 = (meas_label_points(T, "vertebrae_" + v, geom) for v in ("L2", "L3", "L4"))
    res["z_L2_top"] = float(L2[:, 2].max()) if len(L2) else "NA:no_L2"
    res["z_L3L4"] = float(0.5 * (np.median(L3[:, 2]) + np.median(L4[:, 2]))) if (len(L3) and len(L4)) else "NA:no_L3_or_L4"
    res["umbilicus"] = meas_umbilicus(body_map, body_nid, geom, x_mid, res)
    return res


def meas_umbilicus(body_map, body_nid, geom, x_mid, lm):
    if not (isinstance(lm.get("z_asis_low"), float) and isinstance(lm.get("z_L2_top"), float)):
        return {"z": lm.get("z_L3L4", "NA:no_L3_or_L4"), "method": "L3L4", "reason": "NA:no_asis_or_L2"}
    B = np.isin(body_map, [body_nid["body_trunc"], body_nid["body_extremities"]])
    cw = {}
    for ax in range(3):
        c, w = _axis_world(geom, ax)
        cw[w] = (ax, c)
    axx, cx = cw[0]
    axy, cy = cw[1]
    axz, cz = cw[2]
    selx = np.flatnonzero(np.abs(cx - x_mid) <= MEAS_UMB_X_MM)
    if not len(selx):
        return {"z": lm.get("z_L3L4", "NA:no_L3_or_L4"), "method": "L3L4", "reason": "NA:no_midline_columns"}
    sub = np.take(B, selx, axis=axx)
    other = [a for a in range(3) if a != axz]
    ya = np.full(len(cz), np.nan)
    for s in range(len(cz)):
        sl = [slice(None)] * 3
        sl[axz] = s
        m2 = sub[tuple(sl)]
        ax_y_in2 = other.index(axy)
        has = m2.any(axis=1 - ax_y_in2)
        if has.any():
            ya[s] = cy[np.flatnonzero(has)].max()
    ok = np.isfinite(ya)
    if ok.sum() < 3:
        return {"z": lm.get("z_L3L4", "NA:no_L3_or_L4"), "method": "L3L4", "reason": "NA:no_anterior_skin_profile"}
    zs, ys = cz[ok], ya[ok]
    o = np.argsort(zs)
    zs, ys = zs[o], ys[o]
    zg = np.arange(np.ceil(zs.min()), np.floor(zs.max()) + 1.0, 1.0)
    yg = np.interp(zg, zs, ys)
    lo, hi = lm["z_asis_low"] + MEAS_UMB_Z_LO_MM, lm["z_L2_top"] + MEAS_UMB_Z_HI_MM
    best, bz = -np.inf, None
    for i, z in enumerate(zg):
        if z < lo or z > hi or z - MEAS_UMB_HALF_MM < zg[0] or z + MEAS_UMB_HALF_MM > zg[-1]:
            continue
        d = 0.5 * (np.interp(z - MEAS_UMB_HALF_MM, zg, yg) + np.interp(z + MEAS_UMB_HALF_MM, zg, yg)) - yg[i]
        if d > best:
            best, bz = d, float(z)
    if bz is not None and best >= MEAS_UMB_MIN_DEPTH_MM:
        return {"z": bz, "method": "dimple", "depth_mm": float(best)}
    return {"z": lm.get("z_L3L4", "NA:no_L3_or_L4"), "method": "L3L4", "depth_mm": float(best) if bz is not None else "NA:no_range",
            "reason": "depth < %.0f mm" % MEAS_UMB_MIN_DEPTH_MM}


def _gauss_smooth(x, y, sigma):
    d = x[:, None] - x[None, :]
    w = np.exp(-0.5 * (d / sigma) ** 2)
    return (w @ y) / w.sum(axis=1)


MEAS_METHOD_VERSION_V13 = "methods_measure_v1_3"


def meas_umbilicus_v13(body_map, body_nid, geom, x_mid, lm):
    if not (isinstance(lm.get("z_asis_low"), float) and isinstance(lm.get("z_L3_top"), float)):
        return {"z": lm.get("z_L3L4", "NA:no_L3_or_L4"), "method": "L3L4", "reason": "NA:no_asis_or_L3"}
    B = np.isin(body_map, [body_nid["body_trunc"], body_nid["body_extremities"]])
    cw = {}
    for ax in range(3):
        c, w = _axis_world(geom, ax)
        cw[w] = (ax, c)
    axx, cx = cw[0]
    axy, cy = cw[1]
    axz, cz = cw[2]
    selx = np.flatnonzero(np.abs(cx - x_mid) <= MEAS_UMB_X_MM)
    if not len(selx):
        return {"z": lm.get("z_L3L4", "NA:no_L3_or_L4"), "method": "L3L4", "reason": "NA:no_midline_columns"}
    sub = np.take(B, selx, axis=axx)
    other = [a for a in range(3) if a != axz]
    ya = np.full(len(cz), np.nan)
    for s in range(len(cz)):
        sl = [slice(None)] * 3
        sl[axz] = s
        m2 = sub[tuple(sl)]
        ax_y_in2 = other.index(axy)
        has = m2.any(axis=1 - ax_y_in2)
        if has.any():
            ya[s] = cy[np.flatnonzero(has)].max()
    ok = np.isfinite(ya)
    if ok.sum() < 3:
        return {"z": lm.get("z_L3L4", "NA:no_L3_or_L4"), "method": "L3L4", "reason": "NA:no_anterior_skin_profile"}
    zs, ys = cz[ok], ya[ok]
    o = np.argsort(zs)
    zs, ys = zs[o], ys[o]
    zg = np.arange(np.ceil(zs.min()), np.floor(zs.max()) + 1.0, 1.0)
    yg = np.interp(zg, zs, ys)
    lo, hi = lm["z_asis_low"] + MEAS_UMB_Z_LO_MM, lm["z_L3_top"]
    best, bz = -np.inf, None
    for i, z in enumerate(zg):
        if z < lo or z > hi or z - MEAS_UMB_HALF_MM < zg[0] or z + MEAS_UMB_HALF_MM > zg[-1]:
            continue
        d = 0.5 * (np.interp(z - MEAS_UMB_HALF_MM, zg, yg) + np.interp(z + MEAS_UMB_HALF_MM, zg, yg)) - yg[i]
        if d > best:
            best, bz = d, float(z)
    if bz is not None and best >= MEAS_UMB_MIN_DEPTH_MM:
        return {"z": bz, "method": "dimple", "depth_mm": float(best), "range_mm": [float(lo), float(hi)]}
    return {"z": lm.get("z_L3L4", "NA:no_L3_or_L4"), "method": "L3L4", "depth_mm": float(best) if bz is not None else "NA:no_range",
            "reason": ("depth < %.0f mm" % MEAS_UMB_MIN_DEPTH_MM) if bz is not None else "NA:no_integer_z_in_range", "range_mm": [float(lo), float(hi)]}


def meas_landmarks_v13(T, body_map, body_nid, geom, grid):
    lm = meas_landmarks(T, body_map, body_nid, geom, grid)
    lm["method"] = MEAS_METHOD_VERSION_V13
    if "x_mid" not in lm or "umbilicus" not in lm:
        return lm
    L3 = meas_label_points(T, "vertebrae_L3", geom)
    lm["z_L3_top"] = float(L3[:, 2].max()) if len(L3) else "NA:no_L3"
    lm["umbilicus_v11"] = lm["umbilicus"]
    lm["umbilicus"] = meas_umbilicus_v13(body_map, body_nid, geom, lm["x_mid"], lm)
    return lm


def meas_edge_width_v13(body_map, body_nid, geom, x_mid, z_u):
    trunk = body_map == body_nid["body_trunc"]
    lab, n = ndi.label(trunk, structure=ST26)
    if n == 0:
        return {"error": "NA:no_body_trunc"}
    sz = np.bincount(lab.ravel())
    sz[0] = 0
    big = lab == int(np.argmax(sz))
    del lab
    cw = {}
    for ax in range(3):
        c, w = _axis_world(geom, ax)
        cw[w] = (ax, c)
    axx, cx = cw[0]
    axy, cy = cw[1]
    axz, cz = cw[2]
    d = np.abs(cz - float(z_u))
    cand = np.flatnonzero(d == d.min())
    k = int(cand[np.argmin(cz[cand])])
    sl = [slice(None)] * 3
    sl[axz] = k
    m2 = big[tuple(sl)]
    other = [a for a in range(3) if a != axz]
    if other.index(axx) == 1:
        m2 = m2.T
    ix, iy = np.nonzero(m2)
    if not len(ix):
        return {"error": "NA:no_body_points_in_slice", "slice_z": float(cz[k])}
    X, Y = cx[ix], cy[iy]
    ux = np.unique(X)
    ymax = np.array([Y[X == x].max() for x in ux])
    o = np.argsort(ux)
    xs, ys = ux[o], ymax[o]
    yc = 0.5 * float(Y.min() + Y.max())
    sm = _gauss_smooth(xs, ys, MEAS_EDGE_SIGMA_MM) if len(xs) > 1 else ys
    dy = np.gradient(sm, xs) if len(xs) > 1 else np.zeros_like(xs)
    tanv = round(float(np.tan(np.radians(MEAS_EDGE_ANGLE_DEG))), 12)
    res = {"slice_index": k, "slice_z": float(cz[k]), "z_u": float(z_u), "n_columns": int(len(xs)), "y_center": yc, "method": MEAS_METHOD_VERSION_V13}
    for side, sg in (("left", -1.0), ("right", 1.0)):
        sel = (xs - x_mid) * sg > MEAS_EDGE_MIN_MM
        xs_, d_ = xs[sel], dy[sel] * sg
        ordr = np.argsort(np.abs(xs_ - x_mid))
        xs_, d_ = xs_[ordr], d_[ordr]
        hit = np.flatnonzero(d_ <= -tanv)
        if len(hit):
            res["W_" + side[0].upper()] = float(abs(xs_[hit[0]] - x_mid))
            res[side + "_method"] = "tangent45"
        else:
            ang = np.degrees(np.arctan2(np.abs(xs - x_mid), ys - yc))
            fr = (ang <= MEAS_EDGE_FALLBACK_DEG) & ((xs - x_mid) * sg > 0)
            res["W_" + side[0].upper()] = float(np.abs(xs[fr] - x_mid).max()) if fr.any() else 0.0
            res[side + "_method"] = "angle60"
    res["W"] = 0.5 * (res["W_L"] + res["W_R"])
    return res


MEAS_METHOD_VERSION_V14 = "methods_measure_v1_4"


MEAS_XIPHOID_CART_X_MM = 15.0


def meas_xiphoid_v14(T, geom, x_mid):
    i_st, i_cc = T.nid.get("sternum"), T.nid.get("costal_cartilages")
    if i_st is None or T.count[i_st] == 0:
        return {"z": "NA:no_sternum"}
    St = meas_label_points(T, "sternum", geom)
    full_st = np.zeros(geom.shape, bool)
    b = T.objs[i_st - 1]
    m = T.map[b] == i_st
    lab, n = ndi.label(m, structure=ST26)
    if n > 1:
        sz = np.bincount(lab.ravel())
        sz[0] = 0
        m = lab == int(np.argmax(sz))
    full_st[b] = m
    cart = np.zeros(geom.shape, bool)
    n_cart = 0
    if i_cc is not None and T.count[i_cc] > 0:
        cart = T.map == i_cc
        for ax in range(3):
            c, w = _axis_world(geom, ax)
            if w == 0:
                far = np.abs(c - x_mid) > MEAS_XIPHOID_CART_X_MM
                sl = [slice(None)] * 3
                sl[ax] = far
                cart[tuple(sl)] = False
        n_cart = int(cart.sum())
    U = full_st | cart
    lab, n = ndi.label(U, structure=ST26)
    keep = np.unique(lab[full_st])
    keep = keep[keep > 0]
    comp = np.isin(lab, keep)
    P = _world_points(geom, comp)
    z = float(P[:, 2].min())
    return {"z": z, "z_sternum_low": float(St[:, 2].min()), "n_cartilage_points_within_15mm": n_cart,
            "n_points_component": int(len(P)), "n_cartilage_points_in_component": int((comp & cart).sum()), "method": MEAS_METHOD_VERSION_V14}


def meas_landmarks_v14(T, body_map, body_nid, geom, grid):
    lm = meas_landmarks_v13(T, body_map, body_nid, geom, grid)
    lm["method"] = MEAS_METHOD_VERSION_V14
    if "x_mid" not in lm:
        return lm
    lm["z_xiphoid_v11"] = lm.get("z_xiphoid", "NA:missing")
    xi = meas_xiphoid_v14(T, geom, lm["x_mid"])
    lm["xiphoid_v14"] = xi
    lm["z_xiphoid"] = xi["z"]
    return lm


MESH_METHOD_VERSION_V31 = "methods_mesh_v3_1"


RIB_RING_CONVERTIBLE = (MESH_MUSCLE, MESH_SOFT)


RIB_RING_BRIDGE_MAX = 3


RIB_RING_ITER_MAX = 40


RIB_RING_FACE_ORDER = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))


def rib_ring_structures(cmap_total):
    nid = name_to_id(cmap_total)
    names = ["rib_left_%d" % i for i in range(1, 13)] + ["rib_right_%d" % i for i in range(1, 13)] + ["sternum", "costal_cartilages"]
    return [(n, nid[n], "cart" if n == "costal_cartilages" else "bone") for n in names if n in nid]


def rib_ring_point_cells(idx, geom, G):
    idx = np.asarray(idx, np.int64).reshape(-1, 3)
    o, h = np.asarray(G["origin"], float), float(G["h"])
    shp = np.asarray(G["shape"], np.int64)
    cells = np.zeros((len(idx), 3), np.int64)
    for ax in range(3):
        c, w = _axis_world(geom, ax)
        cells[:, 2 - w] = np.floor((c[idx[:, ax]] - o[w]) / h + MESH_EPS).astype(np.int64)
    inside = (cells >= 0).all(axis=1) & (cells < shp).all(axis=1)
    return cells, inside


def mesh_rib_ring_core_v31(L, structs, vert_cells):
    Lw = np.asarray(L).copy()
    shp = Lw.shape
    skel_any = np.zeros(shp, bool)
    skel_cart = np.zeros(shp, bool)
    rec_s = []
    n_far = 0
    for name, kind, pts, cells, cnt in structs:
        target = MESH_BONE if kind == "bone" else MESH_CART
        pts = np.asarray(pts, np.int64).reshape(-1, 3)
        cells = np.asarray(cells, np.int64).reshape(-1, 3)
        sk = set(tuple(int(v) for v in c) for c in cells)
        added = set()
        pos = {tuple(int(v) for v in p): n for n, p in enumerate(pts)}
        for n, p in enumerate(pts):
            for d in _rr_it.product((-1, 0, 1), repeat=3):
                if d == (0, 0, 0):
                    continue
                q = pos.get((int(p[0]) + d[0], int(p[1]) + d[1], int(p[2]) + d[2]))
                if q is None or q <= n:
                    continue
                a, b = cells[n], cells[q]
                diff = b - a
                if int(np.abs(diff).sum()) < 2:
                    continue
                if int(np.abs(diff).max()) > 1:
                    n_far += 1
                    continue
                axes = [ax for ax in range(3) if diff[ax] != 0]
                best, bw = None, -1
                for order in _rr_it.permutations(axes):
                    cur = [int(v) for v in a]
                    path = []
                    for ax in order:
                        cur = list(cur)
                        cur[ax] += int(np.sign(diff[ax]))
                        path.append(tuple(cur))
                    path = path[:-1]
                    wsum = int(sum(int(cnt[c]) for c in path))
                    if wsum > bw:
                        best, bw = path, wsum
                added.update(best)
        cellset = sk | added
        n_conv = n_keep = n_other = 0
        other_labels = {}
        for c in sorted(cellset):
            v = int(Lw[c])
            if v in RIB_RING_CONVERTIBLE:
                Lw[c] = target
                n_conv += 1
            elif v in (MESH_BONE, MESH_CART):
                n_keep += 1
            else:
                n_other += 1
                other_labels[MESH_NAMES[v]] = other_labels.get(MESH_NAMES[v], 0) + 1
        for c in sk:
            skel_any[c] = True
            if kind == "cart":
                skel_cart[c] = True
        rec_s.append({"structure": name, "kind": kind, "n_skeleton_points": int(len(pts)), "n_skeleton_cells": int(len(sk)), "n_added_path_cells": int(len(added - sk)),
                      "n_changed_to_" + ("bone" if kind == "bone" else "cartilage"): int(n_conv), "n_already_bone_or_cartilage": int(n_keep),
                      "n_other_label_cells": int(n_other), "other_labels": other_labels})
    bc0 = np.isin(L, (MESH_BONE, MESH_CART))
    n_comp_before = int(ndi.label(bc0, structure=ST6)[1])
    n_core_bone = int(sum(r.get("n_changed_to_bone", 0) for r in rec_s))
    n_core_cart = int(sum(r.get("n_changed_to_cartilage", 0) for r in rec_s))
    bridge = {"bone": 0, "cart": 0}
    n_iter, n_found, n_not_found = 0, 0, 0
    for it in range(RIB_RING_ITER_MAX):
        n_iter = it + 1
        n_found = n_not_found = 0
        bc = np.isin(Lw, (MESH_BONE, MESH_CART))
        comp, _ = ndi.label(bc, structure=ST6)
        sid = set(int(v) for v in np.unique(comp[vert_cells & bc]) if v > 0)
        spine = np.isin(comp, sorted(sid)) if sid else np.zeros(shp, bool)
        targets = sorted(int(v) for v in np.unique(comp[skel_any & bc]) if v > 0 and int(v) not in sid)
        changed = False
        for cid in targets:
            start = [tuple(int(v) for v in s) for s in np.argwhere(comp == cid)]
            prev = {s: None for s in start}
            dq = _rr_deque((s, 0) for s in start)
            found = None
            while dq and found is None:
                c, dpt = dq.popleft()
                for dd in RIB_RING_FACE_ORDER:
                    nb = (c[0] + dd[0], c[1] + dd[1], c[2] + dd[2])
                    if nb[0] < 0 or nb[1] < 0 or nb[2] < 0 or nb[0] >= shp[0] or nb[1] >= shp[1] or nb[2] >= shp[2] or nb in prev:
                        continue
                    if spine[nb]:
                        found = c
                        break
                    if int(Lw[nb]) in RIB_RING_CONVERTIBLE and dpt < RIB_RING_BRIDGE_MAX:
                        prev[nb] = c
                        dq.append((nb, dpt + 1))
            if found is None:
                n_not_found += 1
                continue
            n_found += 1
            lab = MESH_CART if bool((skel_cart & (comp == cid)).any()) else MESH_BONE
            c = found
            while prev.get(c) is not None:
                Lw[c] = lab
                bridge["cart" if lab == MESH_CART else "bone"] += 1
                changed = True
                c = prev[c]
        if not changed:
            break
    n_comp_after = int(ndi.label(np.isin(Lw, (MESH_BONE, MESH_CART)), structure=ST6)[1])
    rec = {"method": MESH_METHOD_VERSION_V31, "structures": rec_s, "n_pairs_index_step_gt1": int(n_far),
           "n_changed_to_bone_core": n_core_bone, "n_changed_to_cartilage_core": n_core_cart, "n_bridge_cells_bone": int(bridge["bone"]),
           "n_bridge_cells_cartilage": int(bridge["cart"]), "n_other_label_cells": int(sum(r["n_other_label_cells"] for r in rec_s)),
           "n_bone_cartilage_components_before": n_comp_before, "n_bone_cartilage_components_after": n_comp_after,
           "bridge_iterations": int(n_iter), "bridge_components_found_last_iteration": int(n_found), "bridge_components_not_found_last_iteration": int(n_not_found),
           "n_cells_changed": int((Lw != np.asarray(L)).sum())}
    return Lw, rec, skel_any, skel_cart


def mesh_rib_ring_v31(L, G, total_map, cmap_total, geom):
    from skimage.morphology import skeletonize
    import skimage
    T = Labels(total_map, cmap_total, geom)
    shp = tuple(int(v) for v in G["shape"])
    structs, missing = [], []
    for name, lid, kind in rib_ring_structures(cmap_total):
        if not T.present(name):
            missing.append(name)
            continue
        bx = T.objs[lid - 1]
        off = np.array([s.start for s in bx], np.int64)
        sub = np.asarray(total_map[bx]) == lid
        allp = np.argwhere(sub) + off
        ca, ia = rib_ring_point_cells(allp, geom, G)
        cnt = np.zeros(shp, np.int64)
        np.add.at(cnt, tuple(ca[ia].T), 1)
        sp = np.argwhere(skeletonize(sub)) + off
        cs, isk = rib_ring_point_cells(sp, geom, G)
        structs.append((name, kind, sp[isk], cs[isk], cnt))
    nid = name_to_id(cmap_total)
    vert_cells = np.zeros(shp, bool)
    for n, i in sorted(nid.items(), key=lambda t: t[1]):
        if not n.startswith("vertebrae_") or not T.present(n):
            continue
        bx = T.objs[i - 1]
        off = np.array([s.start for s in bx], np.int64)
        vp = np.argwhere(np.asarray(total_map[bx]) == i) + off
        vc, iv = rib_ring_point_cells(vp, geom, G)
        vert_cells[tuple(vc[iv].T)] = True
    Lnew, rec, skel_any, skel_cart = mesh_rib_ring_core_v31(L, structs, vert_cells)
    rec["structures_missing"] = missing
    rec["skimage_version"] = skimage.__version__
    rec["n_vertebra_cells"] = int(vert_cells.sum())
    return Lnew, rec, vert_cells


def mesh_build_v31(maps, cmaps, geom, h, cut=None, tissue=None, method="v3.0"):
    if not mesh_affine_ok(geom.affine):
        return {"error": "NA:not_axis_aligned"}
    if cut is None:
        return {"error": "NA:no_cut_given"}
    if "cut_z" not in cut or "z_75" not in cut:
        return {"error": cut.get("error") or cut.get("ischial_error"), "cut": cut}
    mm = MESH_METHODS[method]
    if tissue is None:
        tissue = mesh_tissue_image(maps, mesh_label_ids(cmaps, version=mm["ids"]), geom, version=mm["image"])
    t_img, pinfo = tissue
    G = mesh_grid(t_img, geom, cut["cut_z"], cut["z_75"], h, tie_order=mm["tie_order"])
    L0, ch = mesh_rules(G["labels"], version=mm["rules"])
    L, rr, vert_cells = mesh_rib_ring_v31(L0, G, maps["total"], cmaps["total"], geom)
    M = mesh_tets(L, G["origin"], G["h"])
    return {"cut": cut, "grid": G, "labels_initial": G["labels"], "labels_before_rib_ring": L0, "labels": L, "changes": ch, "mesh": M, "tissue": t_img,
            "pleural_side": pinfo, "rib_ring": rr, "vert_cells": vert_cells}


MESH_RIBJOINT = 12


RIBJOINT_TRIAL_VERSION = "methods_ribjoint_trial_v4"


RIBJOINT_RIB_NAMES = tuple("rib_left_%d" % i for i in range(1, 13)) + tuple("rib_right_%d" % i for i in range(1, 13))


def ribjoint_rib_number(idx):
    return int(idx) % 12 + 1


def _rj_box_points(total_map, T, name):
    if not T.present(name):
        return None
    i = T.nid[name]
    bx = T.objs[i - 1]
    off = np.array([s.start for s in bx], np.int64)
    return np.argwhere(np.asarray(total_map[bx]) == i) + off


def ribjoint_struct_counts(total_map, cmap_total, geom, G):
    T = Labels(total_map, cmap_total, geom)
    shp = tuple(int(v) for v in G["shape"])
    cnt = np.zeros((len(RIBJOINT_RIB_NAMES),) + shp, np.int32)
    for r, name in enumerate(RIBJOINT_RIB_NAMES):
        p = _rj_box_points(total_map, T, name)
        if p is None:
            continue
        c, ins = rib_ring_point_cells(p, geom, G)
        np.add.at(cnt[r], tuple(c[ins].T), 1)
    vert = np.zeros(shp, bool)
    for n, i in sorted(T.nid.items(), key=lambda t: t[1]):
        if not n.startswith("vertebrae_"):
            continue
        p = _rj_box_points(total_map, T, n)
        if p is None:
            continue
        c, ins = rib_ring_point_cells(p, geom, G)
        vert[tuple(c[ins].T)] = True
    return cnt, vert


def mesh_rib_ring_owner_v31(L, structs, vert_cells):
    Lw = np.asarray(L).copy()
    shp = Lw.shape
    owner = np.full(shp, -1, np.int32)
    bstart = np.full(shp, -1, np.int64)
    skel_any = np.zeros(shp, bool)
    skel_cart = np.zeros(shp, bool)
    for s_idx, (name, kind, pts, cells, cnt) in enumerate(structs):
        target = MESH_BONE if kind == "bone" else MESH_CART
        pts = np.asarray(pts, np.int64).reshape(-1, 3)
        cells = np.asarray(cells, np.int64).reshape(-1, 3)
        sk = set(tuple(int(v) for v in c) for c in cells)
        added = set()
        pos = {tuple(int(v) for v in p): n for n, p in enumerate(pts)}
        for n, p in enumerate(pts):
            for d in _rr_it.product((-1, 0, 1), repeat=3):
                if d == (0, 0, 0):
                    continue
                q = pos.get((int(p[0]) + d[0], int(p[1]) + d[1], int(p[2]) + d[2]))
                if q is None or q <= n:
                    continue
                a, b = cells[n], cells[q]
                diff = b - a
                if int(np.abs(diff).sum()) < 2 or int(np.abs(diff).max()) > 1:
                    continue
                axes = [ax for ax in range(3) if diff[ax] != 0]
                best, bw = None, -1
                for order in _rr_it.permutations(axes):
                    cur = [int(v) for v in a]
                    path = []
                    for ax in order:
                        cur = list(cur)
                        cur[ax] += int(np.sign(diff[ax]))
                        path.append(tuple(cur))
                    path = path[:-1]
                    wsum = int(sum(int(cnt[c]) for c in path))
                    if wsum > bw:
                        best, bw = path, wsum
                added.update(best)
        for c in sorted(sk | added):
            if int(Lw[c]) in RIB_RING_CONVERTIBLE:
                Lw[c] = target
                owner[c] = s_idx
        for c in sk:
            skel_any[c] = True
            if kind == "cart":
                skel_cart[c] = True
    for it in range(RIB_RING_ITER_MAX):
        bc = np.isin(Lw, (MESH_BONE, MESH_CART))
        comp, _ = ndi.label(bc, structure=ST6)
        sid = set(int(v) for v in np.unique(comp[vert_cells & bc]) if v > 0)
        spine = np.isin(comp, sorted(sid)) if sid else np.zeros(shp, bool)
        targets = sorted(int(v) for v in np.unique(comp[skel_any & bc]) if v > 0 and int(v) not in sid)
        changed = False
        for cid in targets:
            start = [tuple(int(v) for v in s) for s in np.argwhere(comp == cid)]
            prev = {s: None for s in start}
            dq = _rr_deque((s, 0) for s in start)
            found = None
            while dq and found is None:
                c, dpt = dq.popleft()
                for dd in RIB_RING_FACE_ORDER:
                    nb = (c[0] + dd[0], c[1] + dd[1], c[2] + dd[2])
                    if nb[0] < 0 or nb[1] < 0 or nb[2] < 0 or nb[0] >= shp[0] or nb[1] >= shp[1] or nb[2] >= shp[2] or nb in prev:
                        continue
                    if spine[nb]:
                        found = c
                        break
                    if int(Lw[nb]) in RIB_RING_CONVERTIBLE and dpt < RIB_RING_BRIDGE_MAX:
                        prev[nb] = c
                        dq.append((nb, dpt + 1))
            if found is None:
                continue
            lab = MESH_CART if bool((skel_cart & (comp == cid)).any()) else MESH_BONE
            c = found
            path = []
            while prev.get(c) is not None:
                Lw[c] = lab
                path.append(c)
                changed = True
                c = prev[c]
            st = int(np.ravel_multi_index(c, shp))
            for q in path:
                bstart[q] = st
        if not changed:
            break
    return Lw, owner, bstart


def mesh_rib_ring_structs_v31(G, total_map, cmap_total, geom):
    from skimage.morphology import skeletonize
    T = Labels(total_map, cmap_total, geom)
    shp = tuple(int(v) for v in G["shape"])
    structs, names = [], []
    for name, lid, kind in rib_ring_structures(cmap_total):
        if not T.present(name):
            continue
        bx = T.objs[lid - 1]
        off = np.array([s.start for s in bx], np.int64)
        sub = np.asarray(total_map[bx]) == lid
        allp = np.argwhere(sub) + off
        ca, ia = rib_ring_point_cells(allp, geom, G)
        cnt = np.zeros(shp, np.int64)
        np.add.at(cnt, tuple(ca[ia].T), 1)
        sp = np.argwhere(skeletonize(sub)) + off
        cs, isk = rib_ring_point_cells(sp, geom, G)
        structs.append((name, kind, sp[isk], cs[isk], cnt))
        names.append(name)
    return structs, names


def ribjoint_cell_rib(cnt, owner, bstart, struct_names, L, L0):
    shp = cnt.shape[1:]
    tot = cnt.sum(axis=0)
    best = np.argmax(cnt, axis=0).astype(np.int64)
    rib = np.where(tot > 0, best, -1).astype(np.int64)
    s2r = np.full(max(len(struct_names), 1), -1, np.int64)
    for s_idx, n in enumerate(struct_names):
        if n in RIBJOINT_RIB_NAMES:
            s2r[s_idx] = RIBJOINT_RIB_NAMES.index(n)
    conv = np.isin(np.asarray(L0), RIB_RING_CONVERTIBLE) & np.isin(np.asarray(L), (MESH_BONE, MESH_CART))
    core_rib = np.where(owner >= 0, s2r[np.clip(owner, 0, None)], -1)
    core = conv & (owner >= 0)
    bridge = conv & (owner < 0) & (bstart >= 0)
    rib = np.where(core & (tot == 0), core_rib, rib)
    flat = rib.ravel().copy()
    bi = np.flatnonzero((bridge & (tot == 0)).ravel())
    bs = bstart.ravel()[bi]
    n_rounds = 0
    for n_rounds in range(1, 51):
        new = flat[bs]
        if np.array_equal(new, flat[bi]):
            break
        flat[bi] = new
    rib = flat.reshape(shp)
    own = np.full(shp, -1, np.int64)
    own[core] = core_rib[core]
    bidx = np.flatnonzero(bridge.ravel())
    own.ravel()[bidx] = rib.ravel()[bstart.ravel()[bidx]]
    rec = {"n_8b_cells": int(conv.sum()), "n_8b_core_cells": int(core.sum()), "n_8b_bridge_cells": int(bridge.sum()),
           "n_8b_cells_not_traced": int((conv & ~core & ~bridge).sum()), "bridge_resolve_rounds": int(n_rounds),
           "n_8b_cells_rib_owner": int((own >= 0).sum()), "n_8b_cells_non_rib_or_unknown_owner": int((conv & (own < 0)).sum())}
    return rib, own, rec


def mesh_ribjoint_cells(L, L0, vert_cells, cnt, cell_rib):
    L = np.asarray(L)
    bone = L == MESH_BONE
    conv = bone & np.isin(np.asarray(L0), RIB_RING_CONVERTIBLE)
    spine = bone & vert_cells
    near = ndi.binary_dilation(spine, structure=ST26)
    pts = cnt.sum(axis=0) > 0
    joint = bone & ~vert_cells & (pts | conv) & near
    jr = np.where(joint, cell_rib, -1)
    L8 = L.copy()
    L8[joint] = MESH_RIBJOINT
    per = {n: int((jr == r).sum()) for r, n in enumerate(RIBJOINT_RIB_NAMES)}
    rec = {"method": RIBJOINT_TRIAL_VERSION, "n_joint_cells": int(joint.sum()), "n_spine_bone_cells": int(spine.sum()),
           "n_joint_with_rib_points": int((joint & pts).sum()), "n_joint_8b_without_rib_points": int((joint & ~pts & conv).sum()),
           "n_joint_without_rib_number": int((joint & (jr < 0)).sum()), "joint_cells_by_rib": per,
           "joint_cells_by_number": {str(n): int(sum(per[RIBJOINT_RIB_NAMES[r]] for r in range(24) if ribjoint_rib_number(r) == n)) for n in range(1, 13)}}
    return L8, joint, jr, rec


def ribjoint_tet_label(nodes, tets, tet_label, origin, h, joint):
    X = np.asarray(nodes, float)
    T = np.asarray(tets, np.int64)
    cen = X[T].mean(axis=1)
    ijk = np.floor((cen - np.asarray(origin, float)) / float(h) + MESH_EPS).astype(np.int64)
    sel = joint[ijk[:, 2], ijk[:, 1], ijk[:, 0]]
    lab = np.asarray(tet_label).copy()
    if (lab[sel] != MESH_BONE).any():
        raise ValueError("ribjoint tets with label other than bone")
    lab[sel] = MESH_RIBJOINT
    return lab


MESH_METHOD_VERSION_V32 = "methods_mesh_v3_2"


MESH_SOLID_V32 = MESH_SOLID + (MESH_RIBJOINT,)


def mesh_ribjoint_v32(L, L0, G, total_map, cmap_total, geom):
    cnt, vert = ribjoint_struct_counts(total_map, cmap_total, geom, G)
    structs, names = mesh_rib_ring_structs_v31(G, total_map, cmap_total, geom)
    Lr, owner, bstart = mesh_rib_ring_owner_v31(L0, structs, vert)
    nd = int((Lr != np.asarray(L)).sum())
    if nd:
        return {"error": "8b re-derivation differs from the mesh labels in %d cells" % nd}
    cell_rib, own8b, rr = ribjoint_cell_rib(cnt, owner, bstart, names, L, L0)
    L8, joint, jr, rj = mesh_ribjoint_cells(L, L0, vert, cnt, cell_rib)
    rj = dict(rj)
    rj["method"] = MESH_METHOD_VERSION_V32
    return {"labels": L8, "joint": joint, "joint_rib": jr, "cell_rib": cell_rib, "own8b_rib": own8b, "owner_8b_core": owner, "bstart_8b_bridge": bstart,
            "vert_cells": vert, "rib_point_counts": cnt,
            "record": {"rederived_8b_same": True, "n_cells_differ_8b": 0, "structures": names, "cell_rib": rr, "joint": rj}}


def mesh_build_v32(maps, cmaps, geom, h, cut=None, tissue=None, method="v3.0"):
    R = mesh_build_v31(maps, cmaps, geom, h, cut=cut, tissue=tissue, method=method)
    if "error" in R:
        return R
    G = R["grid"]
    L31 = np.asarray(R["labels"])
    rj = mesh_ribjoint_v32(L31, R["labels_before_rib_ring"], G, maps["total"], cmaps["total"], geom)
    if "error" in rj:
        return {"error": rj["error"]}
    M = dict(R["mesh"])
    M["tet_label"] = ribjoint_tet_label(M["nodes"], M["tets"], M["tet_label"], G["origin"], G["h"], rj["joint"])
    R = dict(R)
    R.update({"labels": rj["labels"], "labels_before_ribjoint": L31, "mesh": M, "ribjoint": rj})
    return R


STERNUM_TRIAL_VERSION = "methods_sternum_trial_v1"


MESH_SCJOINT = 13


MESH_RETROSTERNAL = 14


STERNUM_8D_LABELS = (MESH_CART, MESH_MEDIA, MESH_HEART, MESH_DIA, MESH_SOFT, MESH_MUSCLE)


STERNUM_LAYER_LABELS = (MESH_MEDIA, MESH_HEART, MESH_SOFT)


def rib_ring_struct_cells_v31(pts, cells, cnt):
    pts = np.asarray(pts, np.int64).reshape(-1, 3)
    cells = np.asarray(cells, np.int64).reshape(-1, 3)
    sk = set(tuple(int(v) for v in c) for c in cells)
    added = set()
    pos = {tuple(int(v) for v in p): n for n, p in enumerate(pts)}
    for n, p in enumerate(pts):
        for d in _rr_it.product((-1, 0, 1), repeat=3):
            if d == (0, 0, 0):
                continue
            q = pos.get((int(p[0]) + d[0], int(p[1]) + d[1], int(p[2]) + d[2]))
            if q is None or q <= n:
                continue
            a, b = cells[n], cells[q]
            diff = b - a
            if int(np.abs(diff).sum()) < 2 or int(np.abs(diff).max()) > 1:
                continue
            axes = [ax for ax in range(3) if diff[ax] != 0]
            best, bw = None, -1
            for order in _rr_it.permutations(axes):
                cur = [int(v) for v in a]
                path = []
                for ax in order:
                    cur = list(cur)
                    cur[ax] += int(np.sign(diff[ax]))
                    path.append(tuple(cur))
                path = path[:-1]
                wsum = int(sum(int(cnt[c]) for c in path))
                if wsum > bw:
                    best, bw = path, wsum
            added.update(best)
    return sk, added


def label_cell_counts(total_map, T, name, geom, G):
    shp = tuple(int(v) for v in G["shape"])
    out = np.zeros(shp, np.int32)
    p = _rj_box_points(total_map, T, name)
    if p is None:
        return out
    c, ins = rib_ring_point_cells(p, geom, G)
    np.add.at(out, tuple(c[ins].T), 1)
    return out


def _cells_shift_any(S, dj):
    shp = S.shape
    P = np.zeros((shp[0] + 2, shp[1] + 2, shp[2] + 2), bool)
    P[1:-1, 1:-1, 1:-1] = S
    out = np.zeros(shp, bool)
    for dk in (-1, 0, 1):
        for di in (-1, 0, 1):
            out |= P[1 + dk:1 + dk + shp[0], 1 + dj:1 + dj + shp[1], 1 + di:1 + di + shp[2]]
    return out


def sternum_rules_v1(L8, path, st, clv, r1, layer, G):
    L = np.asarray(L8).copy()
    shp = L.shape
    path = np.asarray(path, bool)
    st = np.asarray(st)
    rec = {"method": STERNUM_TRIAL_VERSION, "layer": bool(layer)}
    S0 = (L == MESH_BONE) & (st > 0)
    conv = path & np.isin(L, STERNUM_8D_LABELS)
    rec["8d_changed_by_label"] = {MESH_NAMES[v]: int((conv & (L == v)).sum()) for v in STERNUM_8D_LABELS}
    rec["8d_n_changed"] = int(conv.sum())
    rec["8d_path_cells_by_label"] = {(MESH_NAMES[int(v)] if int(v) < len(MESH_NAMES) else str(int(v))): int((path & (L == v)).sum()) for v in np.unique(L[path])}
    L[conv] = MESH_BONE
    S = S0 | conv
    rec["sternum_bone_cells_before"] = int(S0.sum())
    rec["sternum_bone_cells_after"] = int(S.sum())
    rec["sternum_components_before"] = int(ndi.label(S0, structure=ST6)[1])
    rec["sternum_components_after"] = int(ndi.label(S, structure=ST6)[1])
    clav = (np.asarray(clv["left"]) > 0) | (np.asarray(clv["right"]) > 0)
    bone = L == MESH_BONE
    j13 = bone & clav & (((st == 0) & ndi.binary_dilation(S, structure=ST26)) | (st > 0))

    def clav_in_comp(Lx):
        b = Lx == MESH_BONE
        lab, _ = ndi.label(b, structure=ST6)
        ids = np.unique(lab[S & b])
        comp = np.isin(lab, ids[ids > 0])
        return {s_: int((comp & b & (np.asarray(clv[s_]) > 0)).sum()) for s_ in ("left", "right")}

    rec["clavicle_bone_cells_in_sternum_component_before"] = clav_in_comp(L)
    L[j13] = MESH_SCJOINT
    rec["clavicle_bone_cells_in_sternum_component_after"] = clav_in_comp(L)
    rec["8e_n_cells"] = int(j13.sum())
    rec["8e_cells_by_side"] = {s_: int((j13 & (np.asarray(clv[s_]) > 0)).sum()) for s_ in ("left", "right")}
    rec["8e_cells_with_sternum_points"] = int((j13 & (st > 0)).sum())
    lay = np.zeros(shp, bool)
    if layer:
        lay = _cells_shift_any(S, 1) & np.isin(L, STERNUM_LAYER_LABELS)
        rec["layer_by_label"] = {MESH_NAMES[v]: int((lay & (L == v)).sum()) for v in STERNUM_LAYER_LABELS}
        kk = np.nonzero(lay)[0]
        z0 = float(G["origin"][2])
        rec["layer_z_range_mm"] = [z0 + (int(kk.min()) + 0.5) * float(G["h"]), z0 + (int(kk.max()) + 0.5) * float(G["h"])] if len(kk) else "NA:no_cells"
        L[lay] = MESH_RETROSTERNAL
    rec["layer_n_cells"] = int(lay.sum())
    return {"labels": L, "sternum_cells": S, "sternum_cells_before_8d": S0, "cells_8d": conv, "scjoint": j13, "layer": lay,
            "clavicle_bone_cells": {s_: (L == MESH_BONE) & (np.asarray(clv[s_]) > 0) for s_ in ("left", "right")},
            "clavicle_bone_cells_8c": {s_: (np.asarray(L8) == MESH_BONE) & (np.asarray(clv[s_]) > 0) for s_ in ("left", "right")},
            "rib1_bone_cells": {s_: (L == MESH_BONE) & (np.asarray(r1[s_]) > 0) for s_ in ("left", "right")},
            "rib1_bone_cells_8c": {s_: (np.asarray(L8) == MESH_BONE) & (np.asarray(r1[s_]) > 0) for s_ in ("left", "right")},
            "record": rec}


def mesh_sternum_v1(L8, G, total_map, cmap_total, geom, layer):
    T = Labels(total_map, cmap_total, geom)
    shp = tuple(int(v) for v in G["shape"])
    structs, names = mesh_rib_ring_structs_v31(G, total_map, cmap_total, geom)
    if "sternum" not in names:
        return {"error": "NA:no_sternum_structure"}
    _, _, pts, cells, cnt = structs[names.index("sternum")]
    core, added = rib_ring_struct_cells_v31(pts, cells, cnt)
    path = np.zeros(shp, bool)
    for c in core | added:
        path[c] = True
    st = label_cell_counts(total_map, T, "sternum", geom, G)
    clv = {s_: label_cell_counts(total_map, T, "clavicula_%s" % s_, geom, G) for s_ in ("left", "right")}
    r1 = {s_: label_cell_counts(total_map, T, "rib_%s_1" % s_, geom, G) for s_ in ("left", "right")}
    out = sternum_rules_v1(L8, path, st, clv, r1, layer, G)
    out["record"].update({"n_sternum_core_cells": len(core), "n_sternum_added_cells": len(added - core)})
    out["sternum_point_count"] = st
    return out


def sternum_tet_labels(nodes, tets, tet_label, origin, h, L_old, L_new):
    X = np.asarray(nodes, float)
    Tt = np.asarray(tets, np.int64)
    cen = X[Tt].mean(axis=1)
    ijk = np.floor((cen - np.asarray(origin, float)) / float(h) + MESH_EPS).astype(np.int64)
    old = np.asarray(L_old)[ijk[:, 2], ijk[:, 1], ijk[:, 0]]
    new = np.asarray(L_new)[ijk[:, 2], ijk[:, 1], ijk[:, 0]]
    lab = np.asarray(tet_label).copy()
    ch = new != old
    if (lab[ch] != old[ch]).any():
        raise ValueError("tet labels differ from the old cell labels")
    lab[ch] = new[ch]
    return lab


def mesh_build_sternum_v1(maps, cmaps, geom, h, cut=None, tissue=None, method="v3.0", layer=False):
    R = mesh_build_v32(maps, cmaps, geom, h, cut=cut, tissue=tissue, method=method)
    if "error" in R:
        return R
    G = R["grid"]
    L8 = np.asarray(R["labels"])
    st = mesh_sternum_v1(L8, G, maps["total"], cmaps["total"], geom, layer)
    if "error" in st:
        return {"error": st["error"]}
    M = dict(R["mesh"])
    M["tet_label"] = sternum_tet_labels(M["nodes"], M["tets"], M["tet_label"], G["origin"], G["h"], L8, st["labels"])
    R = dict(R)
    R.update({"labels": st["labels"], "labels_before_sternum": L8, "mesh": M, "sternum": st})
    return R


def label_largest_points(T, name, geom):
    b, m = T.crop(name)
    if b is None:
        return None, None
    _, big, _, _ = comp_stats(m, geom)
    off = np.array([s.start for s in b], np.int64)
    idx = np.argwhere(big) + off
    W = np.empty((len(idx), 3))
    for ax in range(3):
        c, w = _axis_world(geom, ax)
        W[:, w] = c[idx[:, ax]]
    return idx, W


MESH_SOLID_V33 = MESH_SOLID_V32 + (MESH_SCJOINT,)


def mesh_build_v33(maps, cmaps, geom, h, cut=None, tissue=None, method="v3.0"):
    return mesh_build_sternum_v1(maps, cmaps, geom, h, cut=cut, tissue=tissue, method=method, layer=False)


def fem_support_labels_v17(L):
    L = np.asarray(L)
    return np.where(np.isin(L, (MESH_RIBJOINT, MESH_SCJOINT)), MESH_BONE, L)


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


def face_owner_labels_v1(tets, tet_label, tri, n_nodes):
    T = np.asarray(tets, np.int64)
    L = np.asarray(tet_label)
    P = np.asarray(tri, np.int64).reshape(-1, 3)
    B = np.int64(max(100000, int(n_nodes)))
    faces = np.concatenate([T[:, [0, 1, 2]], T[:, [0, 1, 3]], T[:, [0, 2, 3]], T[:, [1, 2, 3]]])
    owner = np.tile(np.arange(len(T)), 4)
    fs = np.sort(faces, axis=1).astype(np.int64)
    key = (fs[:, 0] * B + fs[:, 1]) * B + fs[:, 2]
    ps = np.sort(P, axis=1).astype(np.int64)
    pkey = (ps[:, 0] * B + ps[:, 1]) * B + ps[:, 2]
    order = np.argsort(key)
    ks = key[order]
    idx = np.searchsorted(ks, pkey)
    ok = (idx < len(ks)) & (ks[np.minimum(idx, len(ks) - 1)] == pkey)
    lab = np.full(len(P), -1)
    lab[ok] = L[owner[order[idx[ok]]]]
    return lab


WALLSAD_SLAB_MM_V1 = 10.0


WALLSAD_FRONT_FRAC_V1 = (0.2, 0.8)


WALLSAD_LAT_FRAC_V1 = (0.3, 0.7)


TS_BODY_TRUNC_V1 = 1


TS_ABD_CAVITY_V1 = 1


TS_RECTUS_V1 = (3, 4)


TS_OBLIQUE_V1 = (11, 12, 13, 14)


def wallsad_slab_v1(z_world, slice_z_mm, slab_mm=WALLSAD_SLAB_MM_V1):
    z = np.asarray(z_world, float)
    k0 = int(np.argmin(np.abs(z - float(slice_z_mm))))
    dz = float(abs(z[1] - z[0])) if len(z) > 1 else float("nan")
    n = max(1, int(round(slab_mm / dz)))
    return k0, slice(max(0, k0 - n), min(len(z), k0 + n + 1)), dz


def _last_index_v1(a, ax):
    idx = np.arange(a.shape[ax]).reshape([-1 if i == ax else 1 for i in range(a.ndim)])
    return np.where(a, idx, -1).max(ax)


def wall_sadslice_v1(body, cav, mus, dx, dy):
    body, cav = np.asarray(body, bool), np.asarray(cav, bool)
    mus = np.asarray(mus)
    rect, obl = np.isin(mus, TS_RECTUS_V1), np.isin(mus, TS_OBLIQUE_V1)
    anym = rect | obl
    out = {}
    xs, ys = np.nonzero(cav.any((1, 2)))[0], np.nonzero(cav.any((0, 2)))[0]
    if not len(xs):
        return {k: "NA:no_cavity" for k in ("ant_wall_mm", "ant_rectus_mm", "ant_rectus_cover", "ant_subcut_mm", "lat_wall_mm", "lat_oblique_mm", "lat_subcut_mm",
                                             "cav_width_mm", "cav_ap_mm")}
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    xa, xb = int(x0 + WALLSAD_FRONT_FRAC_V1[0] * (x1 - x0)), int(x0 + WALLSAD_FRONT_FRAC_V1[1] * (x1 - x0))
    ya, yb = int(y0 + WALLSAD_LAT_FRAC_V1[0] * (y1 - y0)), int(y0 + WALLSAD_LAT_FRAC_V1[1] * (y1 - y0))
    med = lambda v: float(np.median(v)) if len(v) else "NA:no_columns"
    B, C, R, A = body[xa:xb + 1], cav[xa:xb + 1], rect[xa:xb + 1], anym[xa:xb + 1]
    sk, cv = _last_index_v1(B, 1), _last_index_v1(C, 1)
    ok = (sk >= 0) & (cv >= 0) & (sk > cv)
    yy = np.arange(B.shape[1]).reshape(1, -1, 1)
    between = (yy > cv[:, None, :]) & (yy <= sk[:, None, :])
    rth = (R & between).sum(1)
    mu = _last_index_v1(A & between, 1)
    okm = ok & (mu >= 0)
    out.update(ant_wall_mm=med((sk - cv)[ok] * dy), ant_rectus_mm=med(rth[ok] * dy), ant_rectus_cover=float((rth[ok] > 0).mean()) if ok.any() else "NA:no_columns",
               ant_subcut_mm=med((sk - mu)[okm] * dy), ant_n_columns=int(ok.sum()), ant_n_columns_muscle=int(okm.sum()))
    lw, lo, ls = {}, {}, {}
    for side, flip in (("xpos", False), ("xneg", True)):
        Bs, Cs, Os = (a[::-1] if flip else a for a in (body[:, ya:yb + 1], cav[:, ya:yb + 1], obl[:, ya:yb + 1]))
        s2, c2 = _last_index_v1(Bs, 0), _last_index_v1(Cs, 0)
        k = (s2 >= 0) & (c2 >= 0) & (s2 > c2)
        xx = np.arange(Bs.shape[0]).reshape(-1, 1, 1)
        btw = (xx > c2[None]) & (xx <= s2[None])
        oth = (Os & btw).sum(0)
        o2 = _last_index_v1(Os & btw, 0)
        k2 = k & (o2 >= 0)
        lw[side], lo[side], ls[side] = (s2 - c2)[k] * dx, oth[k] * dx, (s2 - o2)[k2] * dx
    cat = lambda d: np.concatenate([d["xpos"], d["xneg"]])
    out.update(lat_wall_mm=med(cat(lw)), lat_oblique_mm=med(cat(lo)), lat_subcut_mm=med(cat(ls)),
               lat_wall_xpos_mm=med(lw["xpos"]), lat_wall_xneg_mm=med(lw["xneg"]), lat_oblique_xpos_mm=med(lo["xpos"]), lat_oblique_xneg_mm=med(lo["xneg"]),
               lat_n_rows=int(len(cat(lw))), lat_n_rows_muscle=int(len(cat(ls))))
    out.update(cav_width_mm=float((x1 - x0) * dx), cav_ap_mm=float((y1 - y0) * dy))
    return out


TS_TOTAL_PROSTATE_LABEL_V1 = 22


SEX_PROSTATE_ML_V1 = 7.5


def sex_from_ts_total_v1(path):
    import nibabel as nib
    img = nib.load(path)
    lab = np.asarray(img.dataobj)
    n = int(np.count_nonzero(lab == TS_TOTAL_PROSTATE_LABEL_V1))
    vox = float(np.prod(np.asarray(img.header.get_zooms()[:3], float))) / 1000.0
    vol = n * vox
    m = vol >= SEX_PROSTATE_ML_V1
    return {"n_voxels": n, "voxel_mL": vox, "prostate_mL": vol, "sex": "M" if m else "F", "sex_M": 1.0 if m else 0.0}
