"""Independent segment-to-box distance for the offline foot contact audit."""

from math import hypot, isfinite

import numpy as np


def _array(value, shape, name):
    a = np.asarray(value, dtype=np.float64)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite with shape {shape}")
    return a


def capsule_box_gap(
    center, axis, half_length, radius, box_center, box_rotation, half_extents
) -> float:
    """Minimum axis-segment distance to the solid box minus radius, in metres.

    The capsule axis is a world-space unit vector. The box rotation maps local
    to world coordinates. Accept float32 pose roundoff but use the supplied
    transforms as-is in float64, without silently renormalizing either backend.
    An axis entering the box returns -radius, not a penetration depth.
    """
    center = _array(center, (3,), "center")
    axis = _array(axis, (3,), "axis")
    half_length = float(_array(half_length, (), "half_length"))
    radius = float(_array(radius, (), "radius"))
    box_center = _array(box_center, (3,), "box_center")
    rotation = _array(box_rotation, (3, 3), "box_rotation")
    extent = _array(half_extents, (3,), "half_extents")
    if half_length < 0 or radius < 0 or np.any(extent < 0):
        raise ValueError("Lengths, radius and half-extents must be nonnegative")
    if abs(hypot(*axis) - 1) > 1e-5:
        raise ValueError("Expected a unit capsule axis")
    if (
        np.max(np.abs(rotation)) > 1.00001
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5, rtol=0)
        or np.linalg.det(rotation) <= 0
    ):
        raise ValueError("Expected a proper orthonormal box rotation")

    with np.errstate(over="ignore", invalid="ignore"):
        p = rotation.T @ (center - box_center)
    if not np.isfinite(p).all():
        raise ValueError("Nonfinite relative position")
    d = rotation.T @ axis
    # The squared point-to-box distance is quadratic between consecutive
    # face crossings. Keep even very close crossings for near-tangent cases.
    cuts = {-half_length, half_length}
    for x, v, h in zip(p, d, extent, strict=True):
        if v != 0:
            for face in (-h, h):
                delta = face - x
                if abs(delta) < half_length * abs(v):
                    cuts.add(float(delta / v))
    knots = sorted(cuts)

    def distance(t):
        return hypot(*np.maximum(np.abs(p + t * d) - extent, 0.0))

    best = min(map(distance, knots))
    for lo, hi in zip(knots, knots[1:]):
        mid = p + (0.5 * lo + 0.5 * hi) * d
        outside = np.abs(mid) > extent
        if not outside.any():
            return -radius
        # Only coordinates outside their slabs contribute to the derivative.
        v = d[outside]
        speed = hypot(*v)
        if speed:
            residual = (p - np.copysign(extent, mid))[outside]
            t = -float((v / speed) @ residual) / speed
            if lo < t < hi:
                best = min(best, distance(t))
    if not isfinite(best):
        raise ValueError("Distance overflow")
    return best - radius
