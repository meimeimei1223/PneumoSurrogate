"""Copied from the research code of the study without changing the code (comments and docstrings removed). Sources: ../REUSE_vendor.csv."""
import os

LOBES = ("lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right", "lung_upper_lobe_left", "lung_lower_lobe_left")


def flat(J):
    r = {}
    if "error" in J:
        r["status"] = J["error"]
        return r
    r["status"] = "measured"
    rg = J["range"]
    r.update({"range_kind": rg["kind"], "range_z_lo_mm": rg["z_lo_mm"], "range_z_hi_mm": rg["z_hi_mm"], "range_n_slices": rg["n_slices"]})
    c = J.get("cut", {})
    r["cut_by"] = c.get("by", "NA:no_value") if J["whole_body"] else "NA:abd_whole_image"
    r["cut_source"] = os.path.basename(c.get("source", "NA:no_value")) if J["whole_body"] else "NA:abd_whole_image"
    for k, v in J["body"].items():
        r["body_" + k] = v
    for k, v in J["abdomen"].items():
        r["abd_" + k] = v
    for cav in ("thoracic", "abdominal"):
        for k, v in J["tumor"][cav].items():
            r["tumor_%s_%s" % (cav, k)] = v
    ch = J["chest"]
    if isinstance(ch, str):
        for k in ("chest_right_pleural_space_mL", "chest_right_air_mL", "chest_right_air_frac", "chest_right_unexplained_mL",
                  "chest_left_pleural_space_mL", "chest_left_air_mL", "chest_left_air_frac", "chest_left_unexplained_mL",
                  "chest_air_ratio_right_over_left", "chest_n_lobes_absent", "chest_nodules_mL", "chest_nodules_largest_component_mL",
                  "chest_nodules_n_components", "chest_side_n_points", "chest_side_n_equal_distance"):
            r[k] = ch
        for n in LOBES:
            r["chest_%s_mL" % n] = ch
            r["chest_%s_frac" % n] = ch
        return r
    for side in ("right", "left"):
        for k, v in ch[side].items():
            r["chest_%s_%s" % (side, k)] = v
    r["chest_air_ratio_right_over_left"] = ch["air_ratio_right_over_left"]
    for n in LOBES:
        r["chest_%s_mL" % n] = ch["lobes_mL"][n]
        r["chest_%s_frac" % n] = ch["lobes_frac"][n]
    r["chest_n_lobes_absent"] = ch["n_lobes_absent"]
    for k, v in ch["nodules"].items():
        r["chest_nodules_" + k] = v
    r["chest_side_n_points"] = ch["side_info"]["n_points"]
    r["chest_side_n_equal_distance"] = ch["side_info"]["n_equal_distance"]
    return r
