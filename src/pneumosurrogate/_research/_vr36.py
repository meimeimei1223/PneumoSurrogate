"""Copied from the research code of the study without changing the code (comments and docstrings removed). Sources: ../REUSE_vendor.csv."""
from . import _vp34 as p34

pm, s11 = p34.pm, p34.s11


ITEMS5 = p34.ITEMS5


RULE = "criteria v8.16 1.1 (lower margin >= %g mm); lower cut mesh v3.3.12" % pm.CRIT_LOWER_MIN_MM_V816


def row_11_v816(c, r, M):
    row = p34.row_11(c, r, M)
    row["pass_1_1_v815"] = row.get("pass_1_1")
    row["model_lower_cut_z_v3311_mm"] = row.get("model_lower_cut_z_mm")
    row["rule_1_1"] = RULE
    if "error" in M:
        return row
    u = M["cut"]
    h = u["deface_hits"]
    hips = u["hip_bottoms"] if "ischial_low_z" in u else {}
    cc = pm.lower_margin_v816(s11.c11(M, u.get("cut_z"), h, hips))
    for k in ITEMS5:
        row["c11_" + k] = cc[k]["value"]
        row["c11_" + k + "_pass"] = cc[k]["pass"]
    row["pass_1_1"] = cc["pass_1_1"]
    row["fail_items_v5"] = "+".join(k for k in ITEMS5 if not cc[k]["pass"]) or "none"
    zb = M["ct"]["z_bottom_mm"]
    lo = pm.model_lower_cut_z_v3312(u.get("ischial_low_z"), zb)
    row["image_z_bottom_mm"] = zb
    row["model_lower_cut_z_mm"] = lo if lo is not None else u.get("ischial_error", "NA:no_value")
    row["lower_cut_is_image_bottom"] = bool(lo is not None and float(zb) > float(u["z_75"]))
    return row
