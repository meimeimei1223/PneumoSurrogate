import numpy as np
from . import geometry as G
def line_points(lm, scale, us):

    poly, _ = G.spine_line(lm)
    if poly is None:
        return [np.full(3, np.nan)] * len(us)
    s = G.arc(poly)
    if isinstance(scale, tuple):
        a, b = scale
    else:
        rf = G.refs(lm, poly, s)
        a, b = (rf["sac"], rf["man"]) if scale == "G1" else (rf["crest"], rf["xiph"])
    if a is None or b is None:
        return [np.full(3, np.nan)] * len(us)
    return [G.point_at_s(poly, s, a + u * (b - a)) for u in us]

U5 = [i / 6 for i in range(0, 7)]
