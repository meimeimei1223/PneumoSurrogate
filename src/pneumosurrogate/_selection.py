"""Criteria 1.1 / 1.2 / 1.4 of the study's CT selection, recorded as cautions by pneumosurrogate.predict. Copied without changing the code (comments and docstrings removed). Sources: REUSE_vendor.csv."""
import contextlib
import csv
import json
import os
import sys


CASE = "ct"


NODULE_TASK = "lung_nodules"


@contextlib.contextmanager
def _call(args, log_path):
    old = sys.argv
    sys.argv = ["pneumosurrogate"] + [str(a) for a in args]
    try:
        with open(log_path, "a", encoding="utf-8") as lf, contextlib.redirect_stdout(lf):
            yield
    finally:
        sys.argv = old


def _selection(R, ct, kind, summ, log, selection_stops=True):
    from ._research import _vm12 as m12, _vmcp as mcp, _vp34 as p34
    ts = R / "ts" / CASE
    rows = summ["selection"]
    for d in ("s11", "s12", "s14", "select", "dv5", "comp", "meas12/" + CASE):
        os.makedirs(R / d, exist_ok=True)
    if kind == "whole_body":
        from ._research import _vm40 as m40, _vr40 as r40
        with _call([], log):
            m40.one((CASE, str(ct), str(R / "ts"), str(R / "dv5")))
        row = r40.row_11_v817(CASE, {"collection": "NA", "sex": "NA", "subject_id": "NA"}, json.load(open(R / "dv5" / (CASE + ".json"))))
        json.dump(row, open(R / "s11" / (CASE + ".json"), "w"), indent=1, default=str)
        with open(R / "select" / "criteria_1_1_v5_all.csv", "w", newline="") as f:
            w = csv.DictWriter(f, list(row), lineterminator="\n", restval="NA:not_measured")
            w.writeheader()
            w.writerow(row)
        rows.append(dict(criterion="1.1", applied=True, passed=row["pass_1_1"] is True, failed_items=row["fail_items_v5"], record="work/s11/%s.json" % CASE))
        if row["pass_1_1"] is not True:
            return False
        out12 = R / "meas12" / CASE / "meas_1_2.json"
        with _call(["--case", CASE, "--kind", "wb", "--ct", ct, "--labels", ts, "--eff", ts, "--cut_z", str(float(row["upper_cut_z_v5_mm"])), "--out", out12], log):
            m12.main()
        r12 = p34.row_12(CASE, json.load(open(out12)))
    else:
        from ._research import _vs62 as s62
        rows.append(dict(criterion="1.1", applied=False, passed=None, failed_items="not applied to abdomen-only CTs (criteria v8.17)", record=""))
        out12 = R / "meas12" / CASE / "meas_1_2.json"
        with _call(["--case", CASE, "--kind", "abd", "--ct", ct, "--labels", ts, "--eff", ts, "--out", out12], log):
            m12.main()
        r12 = s62.row_12_abd(CASE, json.load(open(out12)))
    json.dump(r12, open(R / "s12" / (CASE + ".json"), "w"), indent=1, default=str)
    rows.append(dict(criterion="1.2", applied=True, passed=r12["pass_1_2"] is True, failed_items=r12["fail_items_v7"], record="work/s12/%s.json" % CASE))
    if r12["pass_1_2"] is not True and selection_stops:
        return False
    with _call([CASE, ct, ts, ts, "wb" if kind == "whole_body" else "abd", R / "select" / "criteria_1_1_v5_all.csv" if kind == "whole_body" else "NA",
                R / "comp" / (CASE + ".json")], log):
        mcp.main()
    r14 = p34.row_14(CASE, json.load(open(R / "comp" / (CASE + ".json"))))
    json.dump(r14, open(R / "s14" / (CASE + ".json"), "w"), indent=1, default=str)
    applied = kind == "whole_body"
    rows.append(dict(criterion="1.4", applied=applied, passed=r14["pass_1_4"] is True, failed_items=r14["fail_1_4"] or "none",
                     record="work/s14/%s.json" % CASE + ("" if applied else " (measured and recorded only: not applied to abdomen-only CTs)")))
    return r12["pass_1_2"] is True and ((r14["pass_1_4"] is True) or not applied)
