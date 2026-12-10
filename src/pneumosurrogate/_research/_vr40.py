"""Copied from the research code of the study without changing the code (comments and docstrings removed). Sources: ../REUSE_vendor.csv."""
from . import _vr36 as r36

pm, s11 = r36.pm, r36.s11


RULE = "criteria v8.17 1.1 (no deface from L1 top to the top; upper cut mesh v3.3.14; lower margin >= %g mm; lower cut mesh v3.3.12)" % pm.CRIT_LOWER_MIN_MM_V816


def row_11_v817(c, r, M):
    row = r36.row_11_v816(c, r, M)
    row["pass_1_1_v816"] = row.get("pass_1_1")
    row["fail_items_v816"] = row.get("fail_items_v5")
    row["upper_cut_z_v3313_mm"] = row.get("upper_cut_z_v5_mm")
    row["rule_1_1"] = RULE
    if "error" in M:
        return row
    u, cv, dh = M["cut"], M["cut_v817"], M["deface_hits_top"]
    hips = u["hip_bottoms"] if "ischial_low_z" in u else {}
    V = M["vertebra"]
    cut = cv.get("cut_z", cv.get("error", "NA:no_cut"))
    v = {"cut_z": cut, "image_z_top": M["ct"]["z_top_mm"], "n_deface_hit_top": dh.get("n_hit", dh.get("error", "NA:no_value")),
         "hip_left_bottom": hips.get("hip_left"), "hip_right_bottom": hips.get("hip_right"), "image_z_bottom": M["ct"]["z_bottom_mm"],
         "n_thoracic": V["n_thoracic_present"], "n_lumbar": V["n_lumbar_present"], "sacrum": V["sacrum_present"]}
    cc = pm.criteria_1_1_v817(v)
    for k in pm.ITEMS_V817:
        row["c817_" + k] = cc[k]["value"]
        row["c817_" + k + "_pass"] = cc[k]["pass"]
    row["pass_1_1"] = cc["pass_1_1"]
    row["fail_items_v5"] = "+".join(k for k in pm.ITEMS_V817 if not cc[k]["pass"]) or "none"
    row["upper_cut_z_v5_mm"] = cut
    row["cut_rule_v3314"] = cv.get("rule", cv.get("error"))
    row["cut_lowered_mm"] = cv.get("lowered_mm", cv.get("error"))
    row["cut_below_top_mm"] = cv.get("cut_below_top_mm", cv.get("error"))
    row["n_deface_above_top"] = cv.get("n_deface_above_top", cv.get("error"))
    row["z_deface_above_lowest_mm"] = cv.get("z_deface_above_lowest") if cv.get("z_deface_above_lowest") is not None else "NA:no_deface_above_top"
    row["deface_top_to_l1_n"] = s11.hv(dh, "n_hit", "NA:no_value")
    return row
