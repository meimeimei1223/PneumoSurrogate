"""Small checks of the installed package (no CT needed): the model loads, a prediction can be made from a training-shaped geometry in the template frame,
and the visible-point stop works."""
import numpy as np

import pneumosurrogate
from pneumosurrogate import predict as PR
from pneumosurrogate.model import load_model


def test_version():
    assert pneumosurrogate.__version__ == "1.0.0"


def test_model_shapes():
    m = load_model()
    k = int(m["keep"].sum())
    assert m["xtr_keep"].shape[1:] == (k, 3)
    assert m["P"].V.shape[1] == int(m["P"].keep.sum())
    assert m["coef"].shape == (m["kx"], m["y_vec"].shape[0])
    assert int(np.prod(m["y_shape"])) == len(m["y_sup"])


def _geo(m, frac=1.0):
    keep = np.flatnonzero(m["keep"])
    n = max(1, int(len(keep) * frac))
    return dict(grid=m["grid"][keep][:n], xyz=np.asarray(m["xtr_keep"][0], float)[:n])


def test_predict_template_case():
    m = load_model()
    pred, rec = PR.predict_one(m, _geo(m), np.asarray(m["pose_template"], float), PR.FF)
    assert pred is not None and pred.shape[0] == 9 and pred.shape[2] == 3
    assert rec["visible_frac"] > 0.99 and rec["n_predicted"] > 0
    assert np.isfinite(pred[8]).all(axis=1).sum() == rec["n_predicted"]


def test_visible_stop():
    m = load_model()
    pred, rec = PR.predict_one(m, _geo(m, 0.05), np.asarray(m["pose_template"], float), PR.FF)
    assert pred is None and rec["stopped_at"] == "visible"
