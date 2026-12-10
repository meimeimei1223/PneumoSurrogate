"""Copied from the research code of the study without changing the code (comments and docstrings removed). Sources: ../REUSE_vendor.csv."""
from . import _vpm as pm

ITEMS5 = ["cut_inside_image_mm", "no_deface_cut_to_l1", "lower_margin_mm", "n_thoracic", "n_lumbar", "sacrum"]


def c11(M, cut_z, h, hips):
    V = M["vertebra"]
    v = {"cut_z": cut_z if cut_z is not None else "NA:no_cut", "image_z_top": M["ct"]["z_top_mm"],
         "n_deface_hit": h.get("n_hit", h.get("error", "NA:no_value")),
         "hip_left_bottom": hips.get("hip_left"), "hip_right_bottom": hips.get("hip_right"),
         "image_z_bottom": M["ct"]["z_bottom_mm"], "n_thoracic": V["n_thoracic_present"], "n_lumbar": V["n_lumbar_present"],
         "sacrum": V["sacrum_present"]}
    return pm.criteria_1_1_v5(v)


def hv(h, k, none):
    if "error" in h:
        return h["error"]
    x = h.get(k)
    return none if x is None else x
