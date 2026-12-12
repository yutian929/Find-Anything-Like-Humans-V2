"""Project a human-confirmed source point into a nearby aligned frame for review."""


def hint(directory, frames, source, dest, box):
    import numpy as np

    if not all("geometry" in frames[i] for i in (source, dest)):
        return None
    x0, y0, x1, y1 = box
    u, v = (x0+x1-1)//2, (y0+y1-1)//2
    dx, dy = max(1, (x1-x0)//8), max(1, (y1-y0)//8)
    with np.load(directory / frames[source]["geometry"], allow_pickle=False) as src:
        patch = src["depth_mm"][max(0,v-dy):v+dy+1, max(0,u-dx):u+dx+1].astype(float) / 1000
        valid = patch[np.isfinite(patch) & (patch > 0)]
        if valid.size < max(3, patch.size/2):
            return None
        z = np.median(valid)
        if np.ptp(np.percentile(valid, [10, 90])) > max(.15, z*.15):
            return None
        xyz = np.linalg.solve(src["intrinsics"], [u, v, 1.]) * z
        world = src["T_map_camera"] @ np.r_[xyz, 1.]
    with np.load(directory / frames[dest]["geometry"], allow_pickle=False) as dst:
        point = np.linalg.solve(dst["T_map_camera"], world)[:3]
        if point[2] <= 0:
            return None
        x, y, _ = dst["intrinsics"] @ point / point[2]
        x, y = round(float(x)), round(float(y))
        depth = dst["depth_mm"]
        if not (0 <= y < depth.shape[0] and 0 <= x < depth.shape[1]):
            return None
        measured = depth[y, x] / 1000
        if not np.isfinite(measured) or measured <= 0 or abs(measured - point[2]) > max(.10, .1*point[2]):
            return None
    return [x, y]
