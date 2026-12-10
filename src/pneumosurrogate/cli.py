"""pneumo-predict: command line of PneumoSurrogate.

  pneumo-predict --ct CT.nii.gz --labels DIR -o OUT [--abdomen-only] [--no-cautions] [--case NAME]

DIR holds the TotalSegmentator 2.18 multilabel outputs <task>.nii.gz: total, body and trunk_cavities are required; pleural_pericard_effusion,
abdominal_muscles and lung_nodules are read by the cautions when present. Writes OUT/P5_L2/prediction.npz (grid, xyz, pred, pressures) and OUT/summary.json.
"""
import argparse
import json

from . import __version__
from .predict import predict


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pneumo-predict", description="PneumoSurrogate %s: reproduce the finite-element pneumoperitoneum displacement from a CT." % __version__)
    ap.add_argument("--ct", required=True, help="CT (NIfTI)")
    ap.add_argument("--labels", required=True, help="folder with the TotalSegmentator 2.18 outputs (total, body, trunk_cavities, ...)")
    ap.add_argument("-o", "--out", required=True, help="output folder")
    ap.add_argument("--abdomen-only", action="store_true", help="the CT covers the abdomen only (criteria 1.2 without body-edge items)")
    ap.add_argument("--no-cautions", dest="cautions", action="store_false", help="skip the criteria 1.1 / 1.2 / 1.4 cautions")
    ap.add_argument("--case", default="", help="name used in the outputs (default: CT file name)")
    a = ap.parse_args(argv)
    s = predict(a.ct, a.labels, a.out, kind="abdomen_only" if a.abdomen_only else "whole_body", case=a.case, with_cautions=a.cautions)
    r = s["combos"]["P5_L2"]
    print(json.dumps(dict(state=r.get("state"), stopped_at=r.get("stopped_at"), reason=r.get("reason"), scale=r.get("scale"),
                          caution_one_reference=r.get("caution_one_reference"), visible_frac=r.get("visible_frac"),
                          caution_flags=(s.get("cautions") or {}).get("flags")), default=str))
    return 0 if r.get("state") == "predicted" else 3


if __name__ == "__main__":
    raise SystemExit(main())
