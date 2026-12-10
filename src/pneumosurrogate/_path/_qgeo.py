"""Copied from the research code of the study without changing the code (comments and docstrings removed). Sources: ../REUSE_vendor.csv."""
import numpy as np

def spine_line(lm):
    bl = lm.get("bodies") or []
    isac = [i for i, b in enumerate(bl) if b.get("count") == "sacral"]
    if not isac:
        return None, "NA:no_sacrum"
    up = sorted((b["center"] for b in bl[max(isac) + 1:]), key=lambda v: v[2])
    if len(up) < 2:
        return None, "NA:lt2_bodies_above_sacrum"
    poly = np.array(up, float)
    if not (np.diff(poly[:, 2]) > 0).all():
        return None, "NA:line_z_not_increasing"
    return poly, "ok"


def arc(poly):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(poly, axis=0), axis=1))]


def s_at_z(poly, s, z):
    if z is None:
        return None
    if z < poly[0, 2]:
        return float(s[0] + (z - poly[0, 2]) * (s[1] - s[0]) / (poly[1, 2] - poly[0, 2]))
    if z > poly[-1, 2]:
        return float(s[-1] + (z - poly[-1, 2]) * (s[-1] - s[-2]) / (poly[-1, 2] - poly[-2, 2]))
    return float(np.interp(z, poly[:, 2], s))


def point_at_s(poly, s, v):
    i = int(np.clip(np.searchsorted(s, v) - 1, 0, len(s) - 2))
    t = (v - s[i]) / (s[i + 1] - s[i])
    return poly[i] + t * (poly[i + 1] - poly[i])


def refs(lm, poly, s):
    st = lm.get("sacrum_top")
    out = dict(sac=s_at_z(poly, s, st[2]) if st else None)
    m = lm.get("manubrium_top")
    out["man"] = s_at_z(poly, s, m[2]) if m else None
    cl, cr = lm.get("crest_left"), lm.get("crest_right")
    out["crest"] = s_at_z(poly, s, 0.5 * (cl[2] + cr[2])) if (cl and cr) else None
    x = lm.get("xiphoid_tip")
    out["xiph"] = s_at_z(poly, s, x[2]) if x else None
    return out


def free_basis(lm):
    poly, _ = spine_line(lm)
    z = poly[-1] - poly[0]
    z /= np.linalg.norm(z)
    ant = np.array([0.0, 1.0, 0.0]) - z * z[1]
    ant /= np.linalg.norm(ant)
    return np.column_stack((np.cross(ant, z), ant, z))


def scale_frame(lm, poly, s, s0, s1, n):
    origin = point_at_s(poly, s, s0)
    basis = free_basis(lm)
    inner = sorted(set([0.0, 1.0] + [float((v - s0) / (s1 - s0)) for v in s if s0 < v < s1]))
    h = np.array([(point_at_s(poly, s, s0 + u * (s1 - s0)) - origin) @ basis[:, 2] for u in inner])
    if not (np.diff(h) > 0).all():
        return None, "NA:heights_not_increasing"
    M = 1000.0
    step = (h[-1] - h[0])
    u = np.r_[-M, inner, 1.0 + M]
    heights = np.r_[h[0] - M * step, h, h[-1] + M * step]
    return (origin, basis, u * n / 4.0, heights), "ok"


def build(SF, Mh, frame):
    origin, basis, numbered, heights = frame
    framed = (Mh.nodes - origin) @ basis
    corners = np.stack(np.meshgrid(*[(0, n) for n in Mh.limits], indexing="ij"), -1).reshape(-1, 3)
    corner_frame = (corners * Mh.spacing + Mh.voxel0 - origin) @ basis
    bounds = list(zip(corner_frame[:, :2].min(0), corner_frame[:, :2].max(0)))
    wall, wall_rows, wall_gaps = SF.rings(framed, Mh.press, Mh.owner, 0, numbered, heights, None)
    ct_center = lambda z: SF.ct_section_origin(z, bounds, Mh.body, Mh.spacing, Mh.voxel0, origin, basis)
    body_rays, skin_rows, skin_gaps = SF.rings(framed, Mh.skin, None, 2, numbered, heights, ct_center)
    dome_ids = np.flatnonzero(Mh.owner == 9)
    _, _, matched, dv, dw = SF.cast_grid(framed, Mh.press[dome_ids], dome_ids)
    dome = [((1, i // 40, i % 40), dv[i], dw[i]) for i in np.flatnonzero(matched >= 0)]
    grid, verts, weights = map(np.asarray, zip(*(wall + dome + body_rays)))
    assert len(np.unique(grid, axis=0)) == len(grid)
    xyz = np.einsum("ij,ijk->ik", weights, Mh.nodes[verts])
    return dict(grid=grid.astype("i2"), verts=verts.astype("i4"), weights=weights, xyz=xyz, origin=origin, basis=basis, pressures=np.arange(7, 16)), dict(
        wall=len(wall), dome=len(dome), skin=len(body_rays), wall_rows=wall_rows, skin_rows=skin_rows, wall_no_origin=wall_gaps, skin_no_origin=skin_gaps)
