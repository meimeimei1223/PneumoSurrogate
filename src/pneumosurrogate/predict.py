"""Prediction path of PneumoSurrogate (grid L, pose P5, frame G2): CT + TotalSegmentator labels -> displacement of the skin, the abdominal-cavity wall and the
underside of the diaphragm at 7-15 mmHg, as reproduced from the finite-element (FE) model the surrogate was trained on.

This module is the study's research prediction path with only these changes (listed in REUSE.md):
  - the research modules are imported from the package copies (pneumosurrogate._path, code copied without rewriting);
  - the fitted model is read from the package data (pneumosurrogate.model.load_model) instead of a pickle in the research tree;
  - only the combination used by the frozen method (P5_L2) is kept; the vertebra-numbered combination of the research path is not included;
  - the criteria 1.1 / 1.2 / 1.4 cautions are computed by pneumosurrogate._selection (selection_stops=False: recorded, never stopping);
  - no cache dropping, no research-tree paths in the summary.
Stopping conditions, in this order: labels -> reference -> grid -> pose -> visible (fraction of visible used points < VIS_MIN)."""
import json
import os
import resource
import shutil
import time
import traceback
from pathlib import Path

import numpy as np

from ._path import _qgeo as G
from ._path import _qlm as LM
from ._path import _qls as LS
from ._path import _qpo as PO
from ._path import _qsf as SF_MODULE
from ._path import _qsmn as SM
from ._path import _qff as FF
from ._path._qc17 import SEG_TASKS, VIS_MIN
from .model import load_model

COMBO = "P5_L2"


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def ct_z_range(ct):
    """z range of the CT slice centres (world coordinates, mm)."""
    import nibabel as nib
    img = nib.load(ct)
    n = np.array(img.shape[:3]) - 1
    zs = [(img.affine @ np.r_[i, j, k, 1.0])[2] for i in (0, n[0]) for j in (0, n[1]) for k in (0, n[2])]
    return float(min(zs)), float(max(zs))


def stop(res, where, why):
    res.update(state="stopped", stopped_at=where, reason=why)
    return res


def predict_one(model, geo, pts, ff):
    """Frozen fit: prediction for this case's grid L (geo) and pose points (pts). Returns (prediction [9, points, 3] or None, record). Same as path_0217.predict_one."""
    rec = {}
    f = np.isfinite(pts).all(axis=1)
    rec["pose_points"] = int(f.sum())
    if f.sum() < 3:
        return None, dict(rec, stopped_at="pose", reason="NA:lt3_pose_points")
    rot, trans, n_used = PO.reg(ff, pts, model["pose_template"])
    xa = pts @ rot + trans
    ff_ = np.isfinite(xa).all(axis=1) & np.isfinite(model["pose_template"]).all(axis=1)
    rec["pose_rms_mm"] = float(np.sqrt(np.mean(np.sum((xa[ff_] - model["pose_template"][ff_]) ** 2, axis=1))))
    rec["twist_deg"] = PO.twist_deg(rot, model["pose_template"])
    km = {tuple(int(v) for v in k): i for i, k in enumerate(model["grid"])}
    gi = np.array([km.get(tuple(int(v) for v in k), -1) for k in np.asarray(geo["grid"])], np.int64)
    xu = np.full((len(model["grid"]), 3), np.nan)
    inu = gi >= 0
    xu[gi[inu]] = np.asarray(geo["xyz"], float)[inu] @ rot + trans
    keep = np.asarray(model["keep"], bool)
    xk = xu[keep]
    vis = np.isfinite(xk).all(axis=1)
    rec.update(n_points=int(len(gi)), n_in_union=int(inu.sum()), n_used=int(keep.sum()), n_visible=int(vis.sum()), visible_frac=float(vis.sum() / keep.sum()))
    if rec["visible_frac"] < VIS_MIN:
        return None, dict(rec, stopped_at="visible", reason="NA:visible_frac_lt_%g" % VIS_MIN)
    P, kx = model["P"], int(model["kx"])
    if vis.all():
        z = P.score((xk - xk.mean(axis=0)).reshape(1, -1))[0]
        rec["score_method"] = "full"
    else:
        z, t2 = SM.partial_scores(P, kx, np.asarray(model["xtr_keep"], float), xk, vis, "post")
        rec.update(score_method="post", tau2=float(t2))
    rec["score_sq"] = float((np.asarray(z[:kx]) ** 2).sum())
    ncol = int(np.prod(model["y_shape"]))
    flat = np.full(ncol, np.nan)
    flat[model["y_sup"]] = model["y_mean"] + (np.asarray(z[:kx]) @ model["coef"]) @ model["y_vec"]
    Pm = flat.reshape(model["y_shape"]) @ rot.T
    pred = np.full((Pm.shape[0], len(gi), 3), np.nan)
    pred[:, inu] = Pm[:, gi[inu]]
    rec["n_predicted"] = int(np.isfinite(pred[8]).all(axis=1).sum())
    return pred, rec


def cautions(ct, labels, R, kind):
    """Criteria 1.1 / 1.2 / 1.4 of the study's CT selection, recorded as cautions (never stopping). Criterion 2 (FE mesh) is not part of this path."""
    from . import _selection as PCT
    t0 = time.time()
    R = Path(R)
    ts = R / "ts" / PCT.CASE
    ts.mkdir(parents=True, exist_ok=True)
    for t in list(SEG_TASKS) + [PCT.NODULE_TASK]:
        s = labels.get(t) or os.path.join(os.path.dirname(labels["total"]), t + ".nii.gz")
        if os.path.exists(s) and not (ts / (t + ".nii.gz")).exists():
            shutil.copyfile(s, ts / (t + ".nii.gz"))
    (R / "logs").mkdir(parents=True, exist_ok=True)
    summ = dict(selection=[])
    out = dict(kind=kind, applied_rule="abdomen_only: 1.2 (no body-edge items), 1.1 not applied, 1.4 measured only" if kind == "abdomen_only" else "whole_body: 1.1, 1.2, 1.4")
    try:
        passed = PCT._selection(R, Path(ct).resolve(), "abdomen_only" if kind == "abdomen_only" else "whole_body", summ, R / "logs" / "steps.out", selection_stops=False)
        out.update(state="ok", passed_applied=bool(passed))
    except Exception as e:  # noqa: BLE001
        out.update(state="NA:error", error=("%s: %s" % (type(e).__name__, e))[:400])
    out["rows"] = summ["selection"] + [dict(criterion="2", applied=False, passed=None, failed_items="NA:no_mesh_in_this_path", record="")]
    na = lambda r: str(r.get("failed_items")).startswith("NA")  # noqa: E731
    out["flags"] = [r["criterion"] for r in summ["selection"] if r.get("applied") and r.get("passed") is False and not na(r)]
    out["not_measured"] = [r["criterion"] for r in summ["selection"] if r.get("applied") and r.get("passed") is False and na(r)]
    out["not_applied"] = [r["criterion"] for r in summ["selection"] if not r.get("applied")]
    out["seconds"] = time.time() - t0
    return out


def predict(ct, labels_dir, out, kind="whole_body", case="", with_cautions=True, model=None):
    """CT (NIfTI) + TotalSegmentator 2.18 labels -> <out>/P5_L2/prediction.npz and <out>/summary.json. Returns the summary (dict)."""
    t_all = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    case = case or Path(ct).name.split(".")[0]
    labels = {t: os.path.join(labels_dir, t + ".nii.gz") for t in SEG_TASKS}
    summ = dict(case=case, kind=kind, combos={}, vis_min=VIS_MIN)
    sec = {}
    miss = [t for t in ("total", "body", "trunk_cavities") if not os.path.exists(labels[t])]
    res = summ["combos"].setdefault(COMBO, {})
    if miss:
        stop(res, "labels", "NA:no_" + "_".join(miss))
    else:
        t0 = time.time()
        lm = LM.measure(ct, labels["total"], labels["body"], None, None)
        lm.update(case=case, kind="pneumosurrogate")
        os.makedirs(out / "lm", exist_ok=True)
        LM.dump(lm, str(out / "lm" / (case + ".json")))
        summ["sad_h1_mm"] = (lm.get("sad_h1") or {}).get("sad_mm") if isinstance(lm.get("sad_h1"), dict) else lm.get("sad_h1")
        sec["landmarks"] = time.time() - t0
        t0 = time.time()
        Mh, srec = LS.lmesh(labels)
        summ["surfaces"] = srec
        sec["surfaces"] = time.time() - t0
        t1 = time.time()
        try:
            model = model or load_model()
            poly, why = G.spine_line(lm)
            if poly is None:
                stop(res, "reference", why)
            else:
                s = G.arc(poly)
                rf = G.refs(lm, poly, s)
                vis = lm.get("visible") or {}
                use = dict(crest=rf.get("crest") is not None and bool(vis.get("crest_left")) and bool(vis.get("crest_right")),
                           xiph=rf.get("xiph") is not None and bool(vis.get("xiphoid_tip")))
                res["references"] = dict(found={k: rf.get(k) is not None for k in ("crest", "xiph")}, usable=use)
                Lm = float(model["L_G2_median_mm"])
                s0_ = s1_ = None
                if use["crest"] and use["xiph"]:
                    res["scale"], s0_, s1_ = "G2", rf["crest"], rf["xiph"]
                elif use["crest"]:
                    res["scale"], s0_, s1_ = "G2c", rf["crest"], rf["crest"] + Lm
                elif use["xiph"]:
                    res["scale"], s0_, s1_ = "G2x", rf["xiph"] - Lm, rf["xiph"]
                else:
                    stop(res, "reference", "NA:no_crest_and_no_xiphoid")
                if s0_ is not None:
                    res["caution_one_reference"] = res["scale"] != "G2"
                    frame, why = G.scale_frame(lm, poly, s, s0_, s1_, model["rows_G2"])
                    if frame is None:
                        stop(res, "reference", why)
                    else:
                        POSE, _, names = PO.point_sets(str(out), "P5", [case], model["spine"], {})
                        pts = POSE[case]
                        pts[3:] = np.array(PO.line_points(lm, (s0_, s1_), PO.U5), float)
                        if not use["crest"]:
                            pts[0:2] = np.nan
                        if not use["xiph"]:
                            pts[2] = np.nan
                        zr = ct_z_range(ct)
                        out_z = np.isfinite(pts).all(axis=1) & ((pts[:, 2] < zr[0]) | (pts[:, 2] > zr[1]))
                        pts[out_z] = np.nan
                        res["pose_points_outside_ct"] = int(out_z.sum())
                        assert names == model["pose_names"], ("pose names differ", names, model["pose_names"])
                        if Mh is None:
                            stop(res, "grid", srec.get("state"))
                        else:
                            geo, info = G.build(SF_MODULE, Mh, frame)
                            res["grid"] = dict(info, n_points=int(len(geo["grid"])))
                            if not (np.asarray(geo["grid"])[:, 0] == 2).any():
                                stop(res, "grid", "NA:no_skin_points")
                            else:
                                pred, prec = predict_one(model, geo, POSE[case], FF)
                                res.update(prec)
                                if pred is None:
                                    stop(res, prec["stopped_at"], prec["reason"])
                                else:
                                    od = out / COMBO
                                    od.mkdir(parents=True, exist_ok=True)
                                    np.savez(str(od / "prediction.tmp.npz"), grid=np.asarray(geo["grid"]).astype("i2"), xyz=np.asarray(geo["xyz"], float), pred=pred.astype("f4"),
                                             pressures=np.arange(7, 16))
                                    os.replace(od / "prediction.tmp.npz", od / "prediction.npz")
                                    res.update(state="predicted")
        except Exception:  # noqa: BLE001
            stop(res, "error", traceback.format_exc()[-600:])
        finally:
            res["seconds"] = time.time() - t1
    if with_cautions and not miss:
        summ["cautions"] = cautions(ct, labels, out / "work", kind)
        sec["cautions"] = summ["cautions"]["seconds"]
    else:
        summ["cautions"] = dict(state="NA:not_run" if not with_cautions else "NA:no_labels")
    sec["combo"] = res.get("seconds")
    sec["total"] = time.time() - t_all
    summ.update(seconds=sec, rss_gb=rss_gb())
    with open(out / "summary.json.tmp", "w") as f:
        json.dump(summ, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    os.replace(out / "summary.json.tmp", out / "summary.json")
    return summ
