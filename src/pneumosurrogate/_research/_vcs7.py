"""Copied from the research code of the study without changing the code (comments and docstrings removed). Sources: ../REUSE_vendor.csv."""
import math

C12 = ["body_edge_slices_model", "arm_touch_slices", "pleural_mL", "pericardial_mL"]


def rnd(x):
    if isinstance(x, float):
        return round(x, 3) if math.isfinite(x) else "NA:not_finite"
    return x


def get(d, *ks, na="NA:no_value"):
    for k in ks:
        if not isinstance(d, dict) or k not in d:
            return d if isinstance(d, str) and d.startswith("NA:") else na
        d = d[k]
    return d
