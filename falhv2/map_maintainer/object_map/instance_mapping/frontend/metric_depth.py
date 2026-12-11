"""Validate depth completion against spatially distributed metric sensor returns."""

import cv2
import numpy as np


def verified_depth(repaired, raw, limits):
    """Keep a coherent completion or reconstruct from locally witnessed measurements.

    A few reflective objects or depth-edge disagreements cannot reject a frame.
    Require disagreement in independent parts of the image before switching to
    the sensor. In that mode unsupported holes remain unknown.
    """
    measured = raw[::8, ::8]
    inferred = repaired[::8, ::8]
    low, high = limits
    valid = np.isfinite(measured) & (measured >= low) & (measured <= high)
    tolerance = .06 + .04 * measured
    agrees = valid & np.isfinite(inferred) & (np.abs(inferred - measured) <= tolerance)
    # Dividing into tiles avoids letting a dense isolated surface dominate the vote.
    tiles = (min(8, measured.shape[1]), min(6, measured.shape[0]))
    available = cv2.resize(valid.astype(np.float32), tiles, interpolation=cv2.INTER_AREA)
    agreement = cv2.resize(agrees.astype(np.float32), tiles, interpolation=cv2.INTER_AREA)
    known = available >= .35
    count = np.count_nonzero(known)
    if count < max(4, .25 * known.size) or np.count_nonzero(known & (agreement < .5 * available)) < count / 3:
        return repaired, False

    valid = np.isfinite(raw) & (raw >= low) & (raw <= high)
    sensor = np.where(valid, raw, np.float32(0))
    median = cv2.medianBlur(sensor, 3)
    witnessed = valid & (np.abs(sensor - median) <= .025 + .015 * sensor)
    # A hole is filled only where neighboring *measured* pixels independently
    # validate the model at this range. This also protects real depth edges.
    agrees = witnessed & np.isfinite(repaired) & (np.abs(sensor - repaired) <= .06 + .04 * sensor)
    neighbors = cv2.boxFilter(agrees.astype(np.float32), -1, (7, 7), normalize=False,
                              borderType=cv2.BORDER_CONSTANT)
    sums = cv2.boxFilter(np.where(agrees, sensor, np.float32(0)), -1, (7, 7), normalize=False,
                         borderType=cv2.BORDER_CONSTANT)
    mean = sums / np.maximum(neighbors, 1)
    fill = (neighbors >= 5) & (np.abs(repaired - mean) <= .06 + .04 * mean)
    return np.where(witnessed, sensor, np.where(fill, repaired, np.float32(0))), True
