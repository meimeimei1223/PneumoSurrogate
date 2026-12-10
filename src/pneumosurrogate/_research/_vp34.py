"""Copied from the research code of the study without changing the code (comments and docstrings removed). Sources: ../REUSE_vendor.csv."""
from . import _vcs7 as cs7
from . import _vct15 as ct15
from . import _vf14 as f14
from . import _vpm as pm
from . import _vs11 as s11

ITEMS5 = s11.ITEMS5


C12 = cs7.C12


def row_11(c, r, M):
    row = {"case_id": c, "collection": r.get("collection"), "patient_sex": r.get("sex"), "subject_id": r.get("subject_id")}
    if "error" in M:
        row.update(pass_1_1=False, fail_items_v5="error:" + M["error"], upper_cut_z_v5_mm=M["error"], model_lower_cut_z_mm=M["error"],
                   cut_by=M["error"], ischial_low_z_mm=M["error"])
        return row
    u = M["cut"]
    h = u["deface_hits"]
    hips = u["hip_bottoms"] if "ischial_low_z" in u else {}
    cc = s11.c11(M, u.get("cut_z"), h, hips)
    t1 = u["tops"].get("vertebrae_T1")
    row.update({"baseline_b": M["deface"].get("baseline_b", M["deface"].get("error", "NA:no_value")),
                "l1_top_mm": M["deface"].get("l1_top_mm", "NA:no_L1"),
                "upper_cut_z_v5_mm": u.get("cut_z", u.get("error")), "cut_max_top_z_mm": u.get("max_top_z", u.get("error")),
                "cut_by": u.get("by", u.get("error")), "cut_group": pm.cut_structure(u["by"]) if "by" in u else u.get("error"),
                "cut_by_all": "+".join(u.get("by_all", [])) or u.get("error"), "cut_missing": "+".join(u["missing_top"]) or "none"})
    for n in pm.CUT_TOP_LABELS:
        row["top_%s_mm" % n] = u["tops"].get(n, "NA:no_label")
    row["t1_to_cut_mm"] = round(u["cut_z"] - t1, pm.MARGIN_DECIMALS) if (t1 is not None and "cut_z" in u) else "NA:no_T1_or_cut"
    row["ischial_low_z_mm"] = u.get("ischial_low_z", u.get("ischial_error"))
    row["model_lower_cut_z_mm"] = u.get("z_75", u.get("ischial_error"))
    row["deface_hit_n"] = s11.hv(h, "n_hit", "NA:no_value")
    row["deface_hit_z_top_mm"] = s11.hv(h, "z_hit_top", "NA:no_hit")
    row["deface_hit_z_bottom_mm"] = s11.hv(h, "z_hit_bottom", "NA:no_hit")
    row["cut_to_l1_n_slices"] = s11.hv(h, "n_slices_in_range", "NA:no_value")
    row["cut_to_l1_max_excess"] = s11.hv(h, "max_excess_in_range", "NA:no_slice")
    row["cut_to_l1_n_excess_002_01"] = s11.hv(h, "n_excess_002_01", "NA:no_value")
    row["deface_v4_rule_n_slices"] = M["deface"].get("n_slices")
    row["deface_v4_rule_z_bottom_mm"] = M["deface"].get("z_bottom", "NA:no_deface")
    for k in ITEMS5:
        row["c11_" + k] = cc[k]["value"]
        row["c11_" + k + "_pass"] = cc[k]["pass"]
    row["pass_1_1"] = cc["pass_1_1"]
    row["fail_items_v5"] = "+".join(k for k in ITEMS5 if not cc[k]["pass"]) or "none"
    return row


def row_12(c, M):
    v = {"body_edge_slices_model": cs7.get(M, "body_edges_model", "n_slices_touch_any"), "arm_touch_slices": cs7.get(M, "arms", "n_slices_arm_touch_trunk"),
         "pleural_mL": cs7.get(M, "effusion", "pleural_mL"), "pericardial_mL": cs7.get(M, "effusion", "pericardial_mL")}
    if M.get("error"):
        v = {k: M["error"] for k in v}
    r12 = pm.criteria_1_2(v, apply_body_edge=True)
    row = {"case_id": c}
    for k in C12:
        row["c12_" + k] = cs7.rnd(r12[k]["value"])
        row["c12_" + k + "_pass"] = r12[k]["pass"]
    row["pass_1_2"] = r12["pass_1_2"]
    row["fail_items_v7"] = "+".join(k for k in C12 if not r12[k]["pass"]) or "none"
    mr = M.get("model_range")
    row["ref_model_range_z_lo_mm"] = cs7.rnd(mr["z_lo"]) if isinstance(mr, dict) else (mr or "NA:no_value")
    row["ref_model_range_z_hi_mm"] = cs7.rnd(mr["z_hi"]) if isinstance(mr, dict) else (mr or "NA:no_value")
    row["ref_pleural_left_mL"] = cs7.rnd(cs7.get(M, "effusion", "pleural_left_mL"))
    row["ref_pleural_right_mL"] = cs7.rnd(cs7.get(M, "effusion", "pleural_right_mL"))
    return row


def row_14(c, J):
    row = dict(case_id=c, **ct15.flat(J))
    why = f14.fail_1_4(row)
    row["fail_1_4"] = "+".join(why) or "none"
    row["pass_1_4"] = not why
    return row
