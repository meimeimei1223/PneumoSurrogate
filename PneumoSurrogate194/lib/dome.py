"""Extend displacement only to observed inferior diaphragm points with a direct donor on the same surface."""
import numpy as np
from scipy.spatial import cKDTree

POINT_FIELDS = ('grid', 'xyz', 'displacement_12_mm', 'displacement_15_mm')
OUTPUT_FIELDS = POINT_FIELDS + ('source', 'nearest_distance_mm')


def complete_dome(grid, xyz, prediction):

    out = dict(prediction)
    keep = out['has_position']
    out['source'] = keep.astype(np.uint8)
    out['nearest_distance_mm'] = np.where(keep, 0., np.nan)
    observed = np.flatnonzero(grid[:, 0] == 1)
    direct = np.flatnonzero(keep & (out['grid'][:, 0] == 1))
    if not len(observed) or not len(direct):
        return out


    lookup = {tuple(out['grid'][i]): i for i in direct}
    rows = np.array([lookup.get(tuple(grid[i]), -1) for i in observed])
    missing = observed[rows < 0]
    if not len(missing):
        return out
    donors = rows[rows >= 0]
    if len(donors) != len(direct):
        raise ValueError('Diaphragm grid keys are inconsistent')
    distances, loc = cKDTree(out['xyz'][donors]).query(xyz[missing], k=1)
    donor = donors[loc]

    for name, add in [('grid', grid[missing]), ('xyz', xyz[missing]),
                      ('has_position', np.ones(len(missing), bool)),
                      ('source', np.full(len(missing), 2, np.uint8)),
                      ('nearest_distance_mm', distances)]:
        out[name] = np.concatenate((out[name], add))
    for name in POINT_FIELDS[2:]:
        out[name] = np.concatenate((out[name], prediction[name][donor]))
    return out


def observed_fields(answer):
    return {key: answer[key][answer['has_position']] for key in OUTPUT_FIELDS}
