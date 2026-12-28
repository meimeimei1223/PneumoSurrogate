import numpy as np
from scipy.interpolate import interp1d
from skimage.measure import find_contours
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
ANGLES = np.arange(72) * (np.pi / 36)

RAYS = np.column_stack((np.sin(ANGLES), np.cos(ANGLES)))

def polygon_center(polygon):
    xy = polygon - polygon.mean(0)
    following = np.roll(xy, -1, axis=0)
    weights = cross2(xy, following)
    total = weights.sum()
    if abs(total) < 1.e-7:
        return 0., None
    return abs(total) / 2, polygon.mean(0) + ((xy + following) * weights[:, None]).sum(0) / (3 * total)

def largest_loop(segments):
    adjacency = {}
    for p, q in np.round(segments, 6):
        p, q = tuple(p), tuple(q)
        if p == q:
            continue
        adjacency.setdefault(p, set()).add(q)
        adjacency.setdefault(q, set()).add(p)
    remaining = set(adjacency)
    best_area, best_center = 0., None
    while remaining:
        start = min(remaining)
        stack, component = [start], set()
        while stack:
            p = stack.pop()
            if p in component:
                continue
            component.add(p)
            stack.extend(adjacency[p] - component)
        remaining -= component
        if any(len(adjacency[p]) != 2 for p in component):
            continue
        points, previous, current = [start], start, min(adjacency[start])
        while current != start:
            points.append(current)
            previous, current = current, next(iter(adjacency[current] - {previous}))
        area, center = polygon_center(np.asarray(points))
        if area > best_area:
            best_area, best_center = area, center
    return best_center

def section(triangles, z):
    ids = np.flatnonzero((triangles[:,:,2].min(1) <= z) & (triangles[:,:,2].max(1) > z))
    local = triangles[ids]
    below = local[:,:,2] <= z

    alone = np.where(below.sum(1) == 1, np.argmax(below, 1), np.argmin(below, 1))
    row = np.arange(len(ids))
    w = np.zeros((len(ids),2,3))
    for j in range(2):
        other = (alone+j+1)%3
        a, b = local[row,alone,2], local[row,other,2]
        t = (z-a)/(b-a)
        w[row,j,alone] = 1-t
        w[row,j,other] = t
    return ids, np.einsum("nij,njk->nik",w,local[:,:,:2]), w

def ct_section_origin(z, bounds, body, spacing, voxel0, origin, basis):
    step = 2.
    x, y = [np.arange(lo-8., hi+8.+step, step) for lo, hi in bounds]
    xx, yy = np.meshgrid(x,y,indexing="ij")
    world = np.stack([xx,yy,np.full_like(xx,z)],axis=-1) @ basis.T + origin
    ij = np.floor((world-voxel0)/spacing+.5).astype(int)
    valid = ((ij>=0)&(ij<np.array(body.shape))).all(-1)
    value = np.zeros_like(xx)
    value[valid] = body[tuple(ij[valid].T)] == 1
    best_area, best_center = 0., None
    for contour in find_contours(value, .5):
        if np.linalg.norm(contour[0]-contour[-1]) > 1.e-7:
            continue
        nearest = np.rint(contour).astype(int)
        if not valid[tuple(nearest.T)].all():
            continue
        area, center = polygon_center(contour[:-1]*step+[x[0],y[0]])
        if area > best_area:
            best_area, best_center = area, center
    return best_center

def rings(frame_nodes, faces, owners, group, numbered, heights, skin_center, observable=None):
    tri = frame_nodes[faces]
    low, high = np.min(tri[:,:,2]), np.max(tri[:,:,2])
    to_id = interp1d(heights, numbered, fill_value="extrapolate")
    to_z = interp1d(numbered, heights, fill_value="extrapolate")
    rows = range(int(np.ceil(4*to_id(low))), int(np.floor(4*to_id(high)))+1)
    sort_keys = np.sort(faces,axis=1)
    rank = np.argsort(np.lexsort(sort_keys.T[::-1]))
    collected = []
    missing_origin = 0
    for j in rows:
        z = float(to_z(j/4))
        ids, line, endpoint_weights = section(tri,z)
        if observable is not None and not np.all(observable[ids]):
            missing_origin += 1
            continue
        center = skin_center(z) if group == 2 else largest_loop(line)
        if center is None:
            missing_origin += 1
            continue
        delta = line[:,1]-line[:,0]
        base = line[:,0]-center
        den = cross2(RAYS[:,None,:],delta)
        with np.errstate(divide="ignore",invalid="ignore"):
            t = cross2(base,delta) / den
            u = cross2(base, RAYS[:,None,:])/den
        hit = (abs(den)>1.e-9)&(t>0)&(u>=-1.e-8)&(u<=1+1.e-8)
        for k in np.flatnonzero(hit.any(1)):
            candidates = np.flatnonzero(hit[k])
            top = candidates[t[k,candidates] >= t[k,candidates].max()-1.e-7]
            i = top[np.argmin(rank[ids[top]])]
            f = ids[i]
            if group == 0 and owners[f] == 9:
                continue
            w = (1-u[k,i])*endpoint_weights[i,0]+u[k,i]*endpoint_weights[i,1]
            collected.append(((group,j,k),faces[f],w))
    return collected, len(rows), missing_origin
