"""Analytic geometry cases without simulator, trajectory or mesh dependencies."""

import numpy as np
import pytest

from tools.harbor_edge.distance import capsule_box_gap


def gap(**changes):
    args = dict(
        center=[0, 0, 0],
        axis=[1, 0, 0],
        half_length=0.5,
        radius=0.25,
        box_center=[0, 0, 0],
        box_rotation=np.eye(3),
        half_extents=[1, 1, 1],
    )
    return capsule_box_gap(**(args | changes))


@pytest.mark.parametrize(
    "center,expected",
    [
        ([0, 0, 0], -0.25),  # Axis inside the box.
        ([1.5, 0, 0], -0.25),  # Endpoint on the face.
        ([-2, 0, 0], 0.25),  # Closest at the positive endpoint.
        ([0, -1.25, 0], 0.0),  # Parallel, tangent to a face.
        ([0, 1.3, -1.4], 0.25),  # Parallel to a box edge.
        ([2.5, 3, 3], 2.75),  # Endpoint to corner, distance 3.
    ],
)
def test_known_box_features(center, expected):
    assert gap(center=center) == pytest.approx(expected, abs=1e-14)


def test_oblique_edge_interior_minimum_and_axis_reversal():
    # The nearest point is 0.23 m along the segment, in the middle of
    # a quadratic piece, with edge offset (0.3, 0.4, 0).
    d = np.array([0.8, -0.6, 0.0])
    p = np.array([1.3, 1.4, 0.0]) - 0.23 * d
    for axis in (d, -d):
        assert gap(center=p, axis=axis) == pytest.approx(0.25, abs=1e-14)


def test_through_box_and_degenerate_shapes():
    assert gap(half_length=3) == -0.25
    assert gap(center=[1.125, 0, 0], half_length=0) == -0.125
    assert gap(center=[0, 3, 4], radius=0, half_extents=[0, 0, 0]) == 5


def test_world_transform_for_nonuniform_box():
    # The local segment ends 0.5 m from x=2. R and its transpose
    # orient the long box dimension differently.
    r = np.array([[0.6, -0.8, 0], [0.8, 0.6, 0], [0, 0, 1]])
    base = np.array([-2, 5, 2])
    assert gap(
        center=base + 3 * r[:, 0],
        axis=r[:, 0],
        box_center=base,
        box_rotation=r,
        half_extents=[2, 0.25, 1],
    ) == pytest.approx(0.25, abs=1e-14)


def test_reject_overflow_in_relative_position():
    with pytest.raises(ValueError):
        gap(center=[1e308, 0, 0], box_center=[-1e308, 0, 0])


def test_float32_pose_and_one_ulp_either_side_of_tangency():
    c, s = np.cos(0.483), np.sin(0.483)
    r = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
    for toward in (0, 2):
        z = np.nextafter(np.float32(1.25), np.float32(toward))
        value = gap(center=[0, 0, z], axis=r[:, 0], box_rotation=r)
        assert value == float(z) - 1.25


@pytest.mark.parametrize(
    "field,value",
    [
        ("axis", [0, 0, 0]),
        ("axis", [0, 0, 1.01]),
        ("center", [0, 0]),
        ("center", [0, 0, np.nan]),
        ("box_center", [0, np.inf, 0]),
        ("box_rotation", np.eye(2)),
        ("box_rotation", np.diag([1, -1, 1])),
        ("box_rotation", np.diag([1, 1, 1.01])),
        ("half_extents", [1, -1, 1]),
        ("half_length", -1),
        ("radius", [0.25]),
        ("radius", -0.25),
    ],
)
def test_reject_invalid_geometry(field, value):
    with pytest.raises(ValueError):
        gap(**{field: value})
