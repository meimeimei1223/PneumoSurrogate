"""Copied from the research code of the study without changing the code (comments and docstrings removed). Sources: ../REUSE_vendor.csv."""
import json
import os
import time
import numpy as np
import nibabel as nib
from . import _vpm as pm
from ._ts_class_map import class_map

ALT = [0.0, 5.0, 15.0]


def hits(d, g, cut_z):
    if "l1_top_mm" not in d:
        return {"error": d.get("error", "NA:no_L1_or_L5")}
    if cut_z is None:
        return {"error": "NA:no_cut"}
    return pm.deface_hits_between(d, g, d["l1_top_mm"], cut_z)


def one(args):
    cid, ctp, lab_root, out_dir = args
    t0 = time.time()
    img = nib.load(ctp)
    g = pm.Geom(img)
    zt, zb = g.z_image()
    R = {"case": cid, "ct_path": ctp, "ct": {"shape": list(g.shape), "si_spacing_mm": g.zooms[g.si], "axcodes": "".join(g.axcodes),
                                            "z_top_mm": zt, "z_bottom_mm": zb, "axis_aligned": g.axis_aligned}}
    if not g.axis_aligned:
        R["error"] = "NA:oblique"
    else:
        ct = np.asarray(img.dataobj)
        T = pm.Labels(pm.load_labelmap(os.path.join(lab_root, cid, "total.nii.gz"), g), class_map["total"], g)
        f = pm.fill_fraction_per_slice(ct, g)
        zk = g.world_z(np.arange(g.shape[g.si]))
        d = pm.deface_region(ct, g, T, frac=f)
        R["deface"] = {k: v for k, v in d.items() if k not in ("mask", "frac_per_slice")}
        cp = pm.cut_planes(T, g)
        R["cut"] = dict(cp, deface_hits=hits(d, g, cp.get("cut_z")))
        R["cut_v817"] = pm.upper_cut_v3314(cp, d, g)
        R["deface_hits_top"] = hits(d, g, cp["max_top_z"]) if "max_top_z" in cp else {"error": cp.get("error", "NA:no_cut")}
        R["alt_margin"] = {str(m): ({"cut_z": cp["max_top_z"] + m, "deface_hits": hits(d, g, cp["max_top_z"] + m)} if "max_top_z" in cp
                                    else {"error": cp.get("error", "NA:no_cut")}) for m in ALT}
        ta, ha = cp["tops_all_points"], cp["hip_bottoms_all_points"]
        ca = max(ta.values()) + pm.UPPER_CUT_ABOVE_MM if ta else None
        R["alt_all_points"] = {"cut_z": ca if ca is not None else "NA:no_structure", "deface_hits": hits(d, g, ca),
                               "ischial_low_z": min(ha.values()) if len(ha) == 2 else "NA:hip_missing", "hip_bottoms": ha}
        V = pm.vertebra_check(T, g)
        R["vertebra"] = {k: V[k] for k in ("n_thoracic_present", "n_lumbar_present", "sacrum_present")}
        R["profile"] = {"z": [round(float(z), 3) for z in zk], "f": [round(float(x), 6) for x in f]}
    R["seconds"] = time.time() - t0
    json.dump(R, open(os.path.join(out_dir, cid + ".json"), "w"), indent=1, default=float)
    return cid, R.get("error", "ok"), round(R["seconds"], 1)
