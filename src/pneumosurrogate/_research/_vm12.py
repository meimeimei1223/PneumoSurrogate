"""Copied from the research code of the study without changing the code (comments and docstrings removed). Sources: ../REUSE_vendor.csv."""
import argparse
import hashlib
import json
import os
import time
import nibabel as nib
from . import _vpm as pm
from ._ts_class_map import class_map

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--kind", required=True, choices=["wb", "abd"])
    ap.add_argument("--ct", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--eff", required=True)
    ap.add_argument("--cut_z", type=float, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    M = {"case": a.case, "kind": a.kind, "ct_path": a.ct, "criteria_version": pm.CRITERIA_VERSION,
         "module_sha256": hashlib.sha256(open(pm.__file__, "rb").read()).hexdigest()}
    img = nib.load(a.ct)
    g = pm.Geom(img)
    z_top, z_bot = g.z_image()
    M["ct"] = {"shape": list(g.shape), "spacing_mm": list(g.zooms), "axcodes": "".join(g.axcodes), "axis_aligned": g.axis_aligned,
               "z_top_mm": z_top, "z_bottom_mm": z_bot}
    if not g.axis_aligned:
        M["error"] = "NA:oblique"
    else:
        total = pm.load_labelmap(os.path.join(a.labels, "total.nii.gz"), g)
        body = pm.load_labelmap(os.path.join(a.labels, "body.nii.gz"), g)
        eff = pm.load_labelmap(os.path.join(a.eff, "pleural_pericard_effusion.nii.gz"), g)
        T = pm.Labels(total, class_map["total"], g)
        E = pm.Labels(eff, class_map["pleural_pericard_effusion"], g)
        hips = {s: pm.label_extent(T, ["hip_" + s], g) for s in ("left", "right")}
        M["hips"] = {s: ({"top": h["top"], "bottom": h["bottom"]} if h else "NA:no_label") for s, h in hips.items()}
        hb = [h["bottom"] for h in hips.values() if h]
        if a.kind == "wb":
            if len(hb) == 2 and a.cut_z is not None:
                z_lo, z_hi = pm.model_range_z(a.cut_z, min(hb), z_top, z_bot, whole_body=True)
                M["model_range"] = {"z_lo": z_lo, "z_hi": z_hi, "from": "cut_z to ischial_low - %.0f mm" % pm.MODEL_BELOW_ISCHIAL_MM}
                M["body_edges_model"] = pm.body_edge_slices(body == 1, g, z_lo, z_hi)
                M["body_edges_cut_to_image_bottom"] = pm.body_edge_slices(body == 1, g, None, a.cut_z)
            else:
                M["model_range"] = "NA:no_hip_or_cut"
        else:
            z_lo, z_hi = pm.model_range_z(None, None, z_top, z_bot, whole_body=False)
            M["model_range"] = {"z_lo": z_lo, "z_hi": z_hi, "from": "whole image (abdomen-only CT, criteria 1.3)"}
            M["body_edges_model"] = pm.body_edge_slices(body == 1, g, z_lo, z_hi)
        hip_tops = [h["top"] for h in hips.values() if h]
        if hip_tops:
            z_ref, src = max(hip_tops), "hip_top"
        else:
            z_ref, src = z_bot - 1.0, "no_hip_label_image_bottom"
        M["arms"] = pm.arms_vs_trunk(body, g, z_ref)
        M["arms"]["arm_z_ref_from"] = src
        M["effusion"] = pm.effusion_volumes(E, T, g)
        M["bowel"] = pm.bowel_max_diameter(T, g, ("small_bowel", "colon"))
    M["seconds"] = time.time() - t0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(M, open(a.out, "w"), indent=1, ensure_ascii=False, default=float)
    print("wrote", a.out, round(M["seconds"], 1), "s")
