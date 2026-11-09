"""Generate nominal unicycle candidates without assuming a dataset frame.

Physical time, velocity limits, collision checking, simulator execution, and
the transform to dataset axes must be provided/verified by the caller.
"""
import numpy as np


def relative_waypoints(controls, dt):
    """Convert (v, omega) controls into per-interval local (x,y,yaw).

    Canonical frame: +x forward, +y left, positive yaw counterclockwise.
    Returns per-step waypoints, not cumulative positions or observed commands.
    """
    controls = np.asarray(controls, dtype=np.float64)
    if controls.ndim < 2 or controls.shape[-1] != 2 or not np.isfinite(controls).all():
        raise ValueError('controls must have shape (..., steps, 2) and be finite')
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError('dt must be finite and positive')
    v, omega = controls[..., 0], controls[..., 1]
    angle = omega * dt
    # np.sinc(z) = sin(pi*z)/(pi*z), so this is stable at zero omega.
    x = v * dt * np.sinc(angle / np.pi)
    y = v * dt * 0.5 * angle * np.sinc(angle / (2 * np.pi)) ** 2
    yaw = (angle + np.pi) % (2 * np.pi) - np.pi
    return np.stack((x, y, yaw), axis=-1)


def constant_candidates(speeds, angular_rates, horizon):
    """Generate a Cartesian grid of constant (v,omega) sequences."""
    speeds = np.asarray(speeds, dtype=np.float64)
    angular_rates = np.asarray(angular_rates, dtype=np.float64)
    if speeds.ndim != 1 or angular_rates.ndim != 1 or not len(speeds) or not len(angular_rates):
        raise ValueError('speed and angular-rate grids must be nonempty vectors')
    if not np.isfinite(speeds).all() or not np.isfinite(angular_rates).all():
        raise ValueError('control grids must be finite')
    if not isinstance(horizon, int) or horizon < 1:
        raise ValueError('horizon must be a positive integer')
    v, w = np.meshgrid(speeds, angular_rates, indexing='ij')
    controls = np.stack((v.ravel(), w.ravel()), axis=-1)
    return np.repeat(controls[:, None, :], horizon, axis=1)


def map_axes(waypoints, linear_map, yaw_sign):
    """Map canonical xy into an explicitly supplied orthogonal data frame.

    The caller must establish the physical axis relation; this function does
    not assert which relation applies to the MP3D/InternData sample.
    """
    points = np.asarray(waypoints, dtype=np.float64)
    transform = np.asarray(linear_map, dtype=np.float64)
    if points.ndim < 1 or points.shape[-1] != 3 or not np.isfinite(points).all():
        raise ValueError('waypoints must have finite (..., 3) values')
    if transform.shape != (2, 2) or not np.isfinite(transform).all() or not np.allclose(transform.T @ transform, np.eye(2)):
        raise ValueError('linear_map must be an orthogonal 2x2 matrix')
    if yaw_sign not in (-1, 1) or not np.isclose(np.linalg.det(transform), yaw_sign):
        raise ValueError('yaw_sign must match the orientation of linear_map')
    xy = points[..., :2] @ transform.T
    return np.concatenate((xy, points[..., 2:3] * yaw_sign), axis=-1)


def canonical_to_mp3d_training_axes(waypoints):
    """Convert forward/left/CCW increments to this project's MP3D HDF5 axes.

    Verified against the teammate's published convention on eight training
    trajectories at strides 4 and 8. This does not calibrate a simulator or
    imply the pose-derived training data contains velocity timestamps.
    """
    return map_axes(waypoints, [[0., -1.], [1., 0.]], 1)
