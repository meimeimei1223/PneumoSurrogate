"""Copied from the research code of the study without changing the code (comments and docstrings removed). Sources: ../REUSE_vendor.csv."""
import csv
import hashlib
import json
import os
import sys
import time
import numpy as np
import nibabel as nib
from . import _vpm as pm
from ._ts_class_map import class_map

def nodules_ok(d):
    p = os.path.join(d, "run_info.txt")
    if not os.path.exists(p) or not os.path.exists(os.path.join(d, "lung_nodules.nii.gz")):
        return False
    return any(l.startswith("lung_nodules rc=0 ") for l in open(p).read().splitlines())


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def cut_from_table(table, case):
    rows = [r for r in csv.DictReader(open(table)) if r["case_id"] == case]
    if not rows:
        return {"error": "NA:not_in_cut_table", "source": table}
    r = rows[0]
    u, l = num(r["upper_cut_z_v5_mm"]), num(r["model_lower_cut_z_mm"])
    cut = {"source": table, "upper_cut_z_v5_mm": r["upper_cut_z_v5_mm"], "model_lower_cut_z_mm": r["model_lower_cut_z_mm"], "by": r["cut_by"],
           "ischial_low_z_mm": r["ischial_low_z_mm"]}
    if u is None or l is None:
        cut["error"] = "NA:no_cut_value_in_table"
    else:
        cut["cut_z"], cut["z_75"] = u, l
    return cut


def main():
    case, ct, ts, nod, kind, cut_table, out = sys.argv[1:8]
    t0 = time.time()
    img = nib.load(ct)
    g = pm.Geom(img)
    hu = np.asanyarray(img.dataobj).astype(np.float32)
    maps = {t: pm.load_labelmap(os.path.join(ts, t + ".nii.gz"), g) for t in pm.COMP_TASKS}
    cmaps = {t: class_map[t] for t in pm.COMP_TASKS}
    nmap, note = None, None
    if nod.startswith("NA:"):
        note = nod
    elif kind == "wb" and nodules_ok(nod):
        nmap = pm.load_labelmap(os.path.join(nod, "lung_nodules.nii.gz"), g)
        cmaps["lung_nodules"] = class_map["lung_nodules"]
    else:
        note = "NA:nodules_not_done"
    cut = cut_from_table(cut_table, case) if kind == "wb" else None
    res = {"case": case, "ct": ct, "ts": ts, "nodules": nod, "kind": kind,
           "module_sha256": hashlib.sha256(open(pm.__file__, "rb").read()).hexdigest(), "criteria_version": pm.CRITERIA_VERSION}
    res.update(pm.trunk_composition(hu, maps, cmaps, g, kind == "wb", nodules=nmap, nodules_note=note or "NA:not_run", cut=cut))
    res["seconds"] = time.time() - t0
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print(case, "done %.1f s" % res["seconds"], res.get("error", ""))
