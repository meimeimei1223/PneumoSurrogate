"""Copied from the research code of the study without changing the code (comments and docstrings removed). Sources: ../REUSE_vendor.csv."""
import json
import os
import sys
from . import _vp34 as P34

pm, cs7 = P34.pm, P34.cs7


def row_12_abd(c, M):
    v = {"body_edge_slices_model": cs7.get(M, "body_edges_model", "n_slices_touch_any"), "arm_touch_slices": cs7.get(M, "arms", "n_slices_arm_touch_trunk"),
         "pleural_mL": cs7.get(M, "effusion", "pleural_mL"), "pericardial_mL": cs7.get(M, "effusion", "pericardial_mL")}
    if M.get("error"):
        v = {k: M["error"] for k in v}
    r12 = pm.criteria_1_2(v, apply_body_edge=False)
    row = {"case_id": c}
    for k in P34.C12:
        row["c12_" + k] = cs7.rnd(r12[k]["value"])
        row["c12_" + k + "_pass"] = r12[k]["pass"]
    row["pass_1_2"] = r12["pass_1_2"]
    row["fail_items_v7"] = "+".join(k for k in P34.C12 if not r12[k]["pass"]) or "none"
    mr = M.get("model_range")
    row["ref_model_range_z_lo_mm"] = cs7.rnd(mr["z_lo"]) if isinstance(mr, dict) else (mr or "NA:no_value")
    row["ref_model_range_z_hi_mm"] = cs7.rnd(mr["z_hi"]) if isinstance(mr, dict) else (mr or "NA:no_value")
    return row


def main():
    kind, root, c = sys.argv[1:4]
    if kind == "s12":
        M = json.load(open(os.path.join(root, "meas12", c, "meas_1_2.json")))
        row = row_12_abd(c, M)
        out = os.path.join(root, "s12", c + ".json")
    else:
        J = json.load(open(os.path.join(root, "comp", c + ".json")))
        row = P34.row_14(c, J)
        out = os.path.join(root, "s14", c + ".json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(row, open(out, "w"), indent=1, default=str)
    print(kind, c, row.get("pass_1_2", row.get("pass_1_4")), row.get("fail_items_v7", row.get("fail_1_4")))
    return 0
