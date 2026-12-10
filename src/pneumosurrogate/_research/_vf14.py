"""Copied from the research code of the study without changing the code (comments and docstrings removed). Sources: ../REUSE_vendor.csv."""
import json
import math
import os

L = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_composition_lines_v8.json"), encoding="utf-8"))


def eq_diam_mm(ml):
    return (6.0 * float(ml) / math.pi) ** (1.0 / 3.0) * 10.0


def fail_1_4(r):
    why = []
    try:
        if float(r["chest_right_air_frac"]) < L["chest_right_air_frac"]["line_low"]:
            why.append("right_air_frac")
        if float(r["chest_left_air_frac"]) < L["chest_left_air_frac"]["line_low"]:
            why.append("left_air_frac")
        q = float(r["chest_air_ratio_right_over_left"])
        if not (L["chest_air_ratio_right_over_left"]["line_low"] <= q <= L["chest_air_ratio_right_over_left"]["line_high"]):
            why.append("air_ratio")
        if float(r["abd_gas_in_gi_mL"]) > L["abd_gas_in_gi_mL"]["line_high"]:
            why.append("gas_in_gi")
        if eq_diam_mm(r["chest_nodules_largest_component_mL"]) >= L["nodule_mass"]["line_eq_diameter_mm_lt"]:
            why.append("nodule_mass")
    except (ValueError, KeyError):
        why.append("NA")
    return why
