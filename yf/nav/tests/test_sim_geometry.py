"""Unit tests for nav/sim/sim_geometry.py (no habitat needed). Run: python -m pytest nav/tests -q"""

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(__file__)
sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "..", "sim")]
from navdp_geometry import compose, local_displacement  # noqa: E402
from sim_geometry import (  # noqa: E402
    NAVDP_CAMERA,
    arc_waypoint,
    execute_plan_ideal,
    forward_to_heading,
    heading_to_forward,
    navdp_pose_to_habitat,
    navdp_to_habitat_transforms,
    relative_motion,
    waypoint_plan,
)
from test_geometry import traj  # noqa: E402


def test_heading_roundtrip_and_left_turn():
    for h in np.linspace(-3, 3, 13):
        assert np.isclose(forward_to_heading(heading_to_forward(h)), h)
    # h = 0 looks along -Z; turning left (h > 0) must point towards -X (Habitat's left when facing -Z, Y up)
    assert np.allclose(heading_to_forward(0.0), [0, 0, -1])
    assert heading_to_forward(np.pi / 2)[0] < -0.99


@pytest.mark.parametrize("wp", [(0.29, 0.0, 0.0), (0.3, 0.05, 0.3), (0.25, -0.03, -0.2), (0.0, 0.0, 0.5),
                                tuple(arc_waypoint(0.294, 0.35)), tuple(arc_waypoint(0.294, -0.1))])
@pytest.mark.parametrize("h0", [0.0, 1.0, -2.5])
def test_waypoint_plan_reaches_waypoint(wp, h0):
    p0 = np.array([1.0, 0.2, -3.0])
    p1, h1 = execute_plan_ideal(p0, h0, waypoint_plan(*wp))
    assert np.allclose(relative_motion(p0, h0, p1, h1), wp, atol=1e-9)


def test_arc_waypoint_matches_navdp_statistics():
    # mean |dy| of a smooth arc ~ step * |dtheta| / 2: 0.294 * 0.16 / 2 ~ 0.024 m, the train std of dy at fs8
    dx, dy, dth = arc_waypoint(0.294, 0.16)
    assert np.isclose(dth, 0.16) and 0.02 < dy < 0.03 and dx > 0.29


def test_navdp_trajectory_mapped_to_habitat_keeps_local_motion():
    """For handedness-preserving transforms, local displacements are identical in both worlds."""
    rng = np.random.default_rng(0)
    steps = np.c_[rng.uniform(0.2, 0.35, 20), rng.normal(0, 0.02, 20), rng.normal(0, 0.15, 20)]
    xyyaw = compose(steps) + np.array([2.0, -1.0, 0.7])
    xyyaw[:, 2] = (xyyaw[:, 2] + np.pi) % (2 * np.pi) - np.pi
    poses = traj(xyyaw)
    navdp_local = local_displacement(poses, 1)[:-1]
    n_ok = 0
    for name, M in navdp_to_habitat_transforms():
        hab = [navdp_pose_to_habitat(p, M) for p in xyyaw]
        P = [np.array([xz[0], 0.0, xz[1]]) for xz, _ in hab]
        H = [h for _, h in hab]
        local = np.array([relative_motion(P[i], H[i], P[i + 1], H[i + 1]) for i in range(len(P) - 1)])
        same = np.allclose(local, navdp_local, atol=1e-6)
        # With Y up, the Habitat ground basis (X, Z) is left-handed seen from above: valid maps have det = -1
        assert same == (np.linalg.det(M) < 0), name
        n_ok += same
    assert n_ok == 4


def test_camera_constants():
    assert 67 < NAVDP_CAMERA["hfov_deg"] < 69
    assert NAVDP_CAMERA["pitch_deg"] == -30.0
