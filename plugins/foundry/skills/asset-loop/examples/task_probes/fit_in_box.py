"""Axis-aligned fit in the generated pose, with no rotation or padding."""
import numpy as np

SPACE_M = np.array([.22, .16, .12])


def check(sample):
    bounds = np.stack([part.bounds for part in sample.parts.values()])
    size = bounds[:, 1].max(0) - bounds[:, 0].min(0)
    return dict(pass_=bool(np.all(size <= SPACE_M)), size_m=size.tolist(),
                space_m=SPACE_M.tolist(), clearance_m=(SPACE_M - size).tolist())
