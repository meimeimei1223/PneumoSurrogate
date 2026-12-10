"""Copied from the research code of the study without changing the code (comments and docstrings removed). Sources: ../REUSE_vendor.csv."""
import os
import numpy as np
from . import _qc14 as C
from . import _qgeo as G

def _p(v):
    return np.asarray(v, float) if isinstance(v, (list, tuple)) and len(v) == 3 else np.full(3, np.nan)


def line_points(lm, scale, us):
    poly, _ = G.spine_line(lm)
    if poly is None:
        return [np.full(3, np.nan)] * len(us)
    s = G.arc(poly)
    if isinstance(scale, tuple):
        a, b = scale
    else:
        rf = G.refs(lm, poly, s)
        a, b = (rf["sac"], rf["man"]) if scale == "G1" else (rf["crest"], rf["xiph"])
    if a is None or b is None:
        return [np.full(3, np.nan)] * len(us)
    return [G.point_at_s(poly, s, a + u * (b - a)) for u in us]


U4 = [i / 10 for i in range(1, 11)]


U5 = [i / 6 for i in range(0, 7)]


def point_sets(R, pose, cases, spine, mirror_pc):
    out, names = {}, None
    for c in cases:
        lm = C.jl(os.path.join(R, "lm", c + ".json")) if pose not in ("P1", "P1orig", "P1N") else None
        if pose in ("P1", "P2", "P1orig"):
            pc = mirror_pc[c]
            pts = [_p(pc.get(n)) for n in spine]
            nm = list(spine)
            if pose == "P2":
                pts += [_p(lm.get(k)) for k in ("asis_left", "asis_right", "pubis_top")]
                nm += ["asis_left", "asis_right", "pubis_top"]
        elif pose == "P1N":
            N = C.jl(os.path.join(R, "num", c + ".json")).get("N_centers") or {}
            pts = [_p((N.get(n) or {}).get("center")) for n in spine]
            nm = list(spine)
        elif pose == "P4":
            nm = ["sacrum_top", "asis_left", "asis_right", "pubis_top", "manubrium_top", "xiphoid_tip"]
            pts = [_p(lm.get(k)) for k in nm] + line_points(lm, "G1", U4)
            nm += ["G1_u%.1f" % u for u in U4]
        else:
            nm = ["crest_left", "crest_right", "xiphoid_tip"]
            pts = [_p(lm.get(k)) for k in nm] + line_points(lm, "G2", U5)
            nm += ["G2_u%d/6" % i for i in range(7)]
            if pose == "P5b":
                pts += [_p(lm.get(k)) for k in ("asis_left", "asis_right", "pubis_top")]
                nm += ["asis_left", "asis_right", "pubis_top"]
            if pose in ("P6", "P7"):
                nj = C.jl(os.path.join(R, "num", c + ".json"))
                import num_0214 as NM
                up = NM.above(lm) or []
                for j in range(5):
                    use = j < len(up) and (nj["V"] if pose == "P6" else (nj["V2"] and nj["V2_rows"][j]["state"] == "ok"))
                    pts.append(_p(up[j]["center"]) if use else np.full(3, np.nan))
                nm += ["body_o%d" % (j + 1) for j in range(5)]
        out[c] = np.array(pts, float)
        names = nm
    ref = names.index("L3") if (pose in ("P1", "P2", "P1N", "P1orig") and "L3" in names) else None
    return out, ref, names


def reg(ff, pts, template):
    f = np.isfinite(pts).all(axis=1) & np.isfinite(template).all(axis=1)
    rot, trans, ratio = ff.register(pts[f], template[f])
    return rot, trans, int(f.sum())


def twist_deg(rot, template):
    from scipy.spatial.transform import Rotation
    f = np.isfinite(template).all(axis=1)
    T = template[f]
    a = T[np.argmax(T[:, 2])] - T[np.argmin(T[:, 2])]
    a /= np.linalg.norm(a)
    q = Rotation.from_matrix(np.asarray(rot).T).as_quat()
    ang = 2.0 * np.degrees(np.arctan2(float(np.dot(q[:3], a)), float(q[3])))
    return float((ang + 180.0) % 360.0 - 180.0)
