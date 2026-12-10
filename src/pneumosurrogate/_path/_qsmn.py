"""Copied from the research code of the study without changing the code (comments and docstrings removed). Sources: ../REUSE_vendor.csv."""
import numpy as np

def tau2(P, kx):
    n = len(P.tr)
    rest = (P.total - float(P.eig[:kx].sum())) / (n - 1)
    return max(rest, 0.0) / int(P.keep.sum())


def train_centered_on(xtr_keep, vis_pts):
    sub = xtr_keep[:, vis_pts].astype(np.float64)
    out = np.full_like(sub, np.nan)
    for i in range(len(sub)):
        f = np.isfinite(sub[i]).all(axis=1)
        if f.any():
            out[i] = sub[i] - sub[i][f].mean(axis=0)
    return np.nanmean(out.reshape(len(sub), -1), axis=0)


def partial_scores(P, kx, xtr_keep, xte_keep, vis_pts, method):
    cols = np.repeat(vis_pts, 3)
    xo = xte_keep[vis_pts].astype(np.float64)
    xo = (xo - xo.mean(axis=0)).ravel()
    mu = train_centered_on(xtr_keep, vis_pts)
    B = P.V[:kx][:, cols].T * P.sd[:kx][None, :]
    r = xo - mu
    t2 = tau2(P, kx) if method == "post" else 0.0
    A = B.T @ B + t2 * np.eye(kx)
    return np.linalg.solve(A, B.T @ r), t2
