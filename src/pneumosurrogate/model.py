"""Frozen fit of PneumoSurrogate (grid L, pose P5, frame G2; fitted on all training cases of the study).
The arrays are stored in data/model_L2_01.npz, data/model_L2_02.npz, ... (small files only to keep each file under 9 MB). data/model_L2_parts.json lists, for every array,
its dtype, its shape and its parts (file, member) in order; an array with several parts is the concatenation of the parts along the first axis.
data/model_L2.json holds the scalars and names. The shape principal components are an instance of the
research class XPCA (pneumosurrogate._path._qsh, copied without rewriting); it is rebuilt here from its stored attributes (keep, mu, eig, total, V, sd, tr)
instead of being refitted."""
import json
import os

import numpy as np

from ._path._qsh import XPCA

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
PARTS_FILE = "model_L2_parts.json"
META_FILE = "model_L2.json"
ARRAYS = ("pose_template", "grid", "keep", "coef", "y_sup", "y_mean", "y_vec", "xtr_keep")
P_ARRAYS = ("keep", "mu", "eig", "V", "sd", "tr")


def model_parts(data_dir=None):
    return json.load(open(os.path.join(data_dir or DATA, PARTS_FILE), encoding="utf-8"))


def default_model_paths(data_dir=None):
    d = data_dir or DATA
    return [os.path.join(d, f) for f in model_parts(d)["files"]]


def load_arrays(data_dir=None):
    d = data_dir or DATA
    man = model_parts(d)
    opened = {}
    try:
        for f in man["files"]:
            opened[f] = np.load(os.path.join(d, f), allow_pickle=False)
        z = {}
        for k, spec in man["arrays"].items():
            parts = [opened[f][m] for f, m in spec["parts"]]
            a = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)
            if str(a.dtype) != spec["dtype"] or list(a.shape) != list(spec["shape"]):
                raise ValueError("array %s does not match the parts list" % k)
            z[k] = a
    finally:
        for f in opened.values():
            f.close()
    return z


def load_model(data_dir=None):
    d = data_dir or DATA
    meta = json.load(open(os.path.join(d, META_FILE), encoding="utf-8"))
    z = load_arrays(d)
    m = {k: z[k] for k in ARRAYS}
    P = XPCA.__new__(XPCA)
    for k in P_ARRAYS:
        setattr(P, k, z["P_" + k])
    P.total = float(meta["P_total"])
    m["P"] = P
    m.update(kx=int(meta["kx"]), alpha=float(meta["alpha"]), y_shape=tuple(meta["y_shape"]), rows_G2=int(meta["rows_G2"]), L_G2_median_mm=float(meta["L_G2_median_mm"]),
             pose_names=list(meta["pose_names"]), spine=list(meta["spine"]), L=meta["L"], frame=meta["frame"], pose=meta["pose"], n_training_cases=int(meta["n_training_cases"]))
    return m
