"""Dense depth-neighbour support on the existing inference device."""
import torch
import torch.nn.functional as F


@torch.inference_mode()
def tensor_support(depth, ids, limits, settings, device):
    labels = torch.as_tensor(ids.astype('int32'), device=device)
    z = torch.as_tensor(depth, device=device)
    lo, hi = limits
    ok = torch.isfinite(z) & (z >= lo) & (z <= hi)
    z = z.masked_fill(~ok, 0.)
    tolerance = settings.neighbor_tolerance_m + .005 * z
    count = torch.zeros_like(labels, dtype=torch.uint8)
    h, w = z.shape
    for dy, dx in ((1, 0), (0, 1), (1, 1), (1, -1)):
        a = slice(0, h-dy), slice(max(0, -dx), w-max(0, dx))
        b = slice(dy, h), slice(max(0, dx), w-max(0, -dx))
        close = ((labels[a] == labels[b]) & ok[a] & ok[b]
                 & ((z[a] - z[b]).abs() <= torch.minimum(tolerance[a], tolerance[b])))
        count[a].add_(close)
        count[b].add_(close)
    keep = (labels > 0) & (count >= 2)
    r = settings.edge_radius_px
    if r:
        # Labels are uint16 so both extrema are exact in float32.
        lab = labels.float()
        planes = torch.stack((lab, -lab, z, -z.masked_fill(~ok, torch.finfo(z.dtype).max)))
        high, neg_low, far, neg_near = F.max_pool2d(planes, 2*r+1, 1, r)
        keep &= ~((high != -neg_low) & (far + neg_near > settings.depth_jump_m + .015*z) & (count < 3))
    return keep
