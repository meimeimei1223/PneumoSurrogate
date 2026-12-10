"""Copied from the research code of the study without changing the code (comments and docstrings removed). Sources: ../REUSE_vendor.csv."""
import numpy as np

def anatomical_frame(points):
    z = points[0] - points[-1]
    z /= np.linalg.norm(z)
    anterior = np.array([0., 1., 0.])
    y = anterior - anterior.dot(z) * z
    if np.linalg.norm(y) < 1e-8:
        y = np.array([1., 0., 0.]) - z[0] * z
    y /= np.linalg.norm(y)
    return np.column_stack([np.cross(y, z), y, z])


def register(points, template):
    p, q = points - points.mean(0), template - template.mean(0)
    u, s, vt = np.linalg.svd(p.T @ q)
    ratio = s[1] / s[0]
    if ratio >= .01:
        u[:, -1] *= np.linalg.det(u @ vt)
        rotation = u @ vt
    else:
        rotation = anatomical_frame(p) @ anatomical_frame(q).T
    translation = template.mean(0) - points.mean(0) @ rotation
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-8)
    return rotation, translation, ratio
