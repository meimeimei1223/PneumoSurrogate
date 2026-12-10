"""Copied from the research code of the study without changing the code (comments and docstrings removed). Sources: ../REUSE_vendor.csv."""
import numpy as np

def cross2(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def cast_grid(nodes, tri, face_ids):
    triangles = nodes[tri]
    uv = triangles[:, :, :2]
    e1, e2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    det = cross2(e1, e2)
    area = abs(det)
    center = np.average(uv.mean(1), axis=0, weights=area)
    lower = center - uv.min(axis=(0, 1))
    upper = uv.max(axis=(0, 1)) - center
    q = (np.arange(40) + 0.5) / 20 - 1
    xy = np.stack(np.meshgrid(q, q, indexing="ij"), axis=-1).reshape(-1, 2)
    xy = center + xy * np.where(xy < 0, lower, upper)
    surface_id = np.full(len(xy), -1)
    weights = np.full((len(xy), 3), np.nan)
    vertex = np.full((len(xy), 3), -1)
    xyz = np.full((len(xy), 3), np.nan)
    keys = np.sort(tri, axis=1)
    prefer = np.lexsort(keys.T[::-1])
    priority = np.argsort(prefer)
    lo, hi = uv.min(1), uv.max(1)
    for i, point in enumerate(xy):
        candidate = np.flatnonzero((area > 1e-9) & (lo <= point + 1e-8).all(1)
                                   & (hi >= point - 1e-8).all(1))
        delta = point - uv[candidate, 0]
        b = cross2(delta, e2[candidate]) / det[candidate]
        c = cross2(e1[candidate], delta) / det[candidate]
        w = np.column_stack((1 - b - c, b, c))
        inside = (w >= -1e-9).all(1)
        candidate, w = candidate[inside], w[inside]
        if not len(candidate):
            continue
        z = (w * triangles[candidate, :, 2]).sum(1)
        top = np.flatnonzero(z >= z.max() - 1e-8)
        j = top[np.argmin(priority[candidate[top]])]
        k = candidate[j]
        surface_id[i], weights[i], vertex[i] = face_ids[k], w[j], tri[k]
        xyz[i] = w[j] @ triangles[k]
        np.testing.assert_allclose(xyz[i, :2], point, atol=1e-7, rtol=0)
    return xy, xyz, surface_id, vertex, weights
