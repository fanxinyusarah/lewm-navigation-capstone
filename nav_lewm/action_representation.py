"""Fixed action representations for the NavDP-style LeWM ablation.

The collector records the robot pose at every RGB observation.  The action at
index ``t`` is the relative motion from observation ``t`` to ``t + 1``,
expressed in the robot frame at ``t``.  This is a transition/action label, not
the future target pose; at planning time the same representation is a
candidate command supplied to the world model.

Both experimental conditions are derived from exactly the same trajectory:

* continuous: ``[forward_m, left_m, delta_yaw_rad]``;
* discrete: one of nine motion/turn tokens.

Keeping the derivation here avoids accidentally comparing different data
pipelines instead of different action representations.
"""

from __future__ import annotations

from enum import IntEnum

import numpy as np


class DiscreteAction(IntEnum):
    """Token vocabulary used by the first discrete-action condition (A1)."""

    STOP = 0
    FORWARD = 1
    FORWARD_LEFT = 2
    FORWARD_RIGHT = 3
    TURN_LEFT = 4
    TURN_RIGHT = 5
    REVERSE = 6
    REVERSE_LEFT = 7
    REVERSE_RIGHT = 8


ACTION_TOKEN_NAMES = {token.value: token.name.lower() for token in DiscreteAction}
NUM_ACTION_TOKENS = len(DiscreteAction)


def wrap_angle(angle: np.ndarray | float) -> np.ndarray:
    """Wrap radians to the half-open interval [-pi, pi)."""

    return (np.asarray(angle) + np.pi) % (2.0 * np.pi) - np.pi


def derive_relative_actions(
    position_world: np.ndarray,
    yaw_world: np.ndarray,
) -> np.ndarray:
    """Convert world-frame pose samples into causal local transition actions.

    Args:
        position_world: ``(T, >=2)`` world positions in metres.  Only the
            horizontal x/y coordinates are used by this 2-D navigation study.
        yaw_world: ``(T,)`` robot yaw in radians, using the collector's world
            convention.

    Returns:
        A ``float32`` array of shape ``(T, 3)``.  Row ``t`` is the relative
        ``[forward, left, yaw_change]`` motion from t to t+1.  The terminal
        row is exactly zero because there is no following observation.

    Raises:
        ValueError: if the input does not describe a finite, aligned episode.
    """

    positions = np.asarray(position_world, dtype=np.float64)
    yaw = np.asarray(yaw_world, dtype=np.float64).reshape(-1)
    if positions.ndim != 2 or positions.shape[1] < 2:
        raise ValueError("position_world must have shape (T, >=2)")
    if positions.shape[0] != yaw.shape[0]:
        raise ValueError("position_world and yaw_world must have the same T")
    if positions.shape[0] == 0:
        raise ValueError("an episode must contain at least one observation")
    if not np.isfinite(positions).all() or not np.isfinite(yaw).all():
        raise ValueError("position_world and yaw_world must be finite")

    actions = np.zeros((len(yaw), 3), dtype=np.float32)
    if len(yaw) == 1:
        return actions

    delta_world = positions[1:, :2] - positions[:-1, :2]
    cos_yaw, sin_yaw = np.cos(yaw[:-1]), np.sin(yaw[:-1])

    # R(-yaw) maps a world displacement into the current robot frame.
    actions[:-1, 0] = cos_yaw * delta_world[:, 0] + sin_yaw * delta_world[:, 1]
    actions[:-1, 1] = -sin_yaw * delta_world[:, 0] + cos_yaw * delta_world[:, 1]
    actions[:-1, 2] = wrap_angle(yaw[1:] - yaw[:-1])
    return actions


def discretize_relative_actions(
    actions: np.ndarray,
    *,
    translation_threshold_m: float = 0.05,
    turn_threshold_rad: float = np.deg2rad(5.0),
) -> np.ndarray:
    """Map continuous local actions to the locked A1 token vocabulary.

    The action is treated as a differential-drive-like command: translation
    determines forward/reverse versus in-place motion, while the sign of yaw
    selects left/right.  ``left_m`` is retained in A0 but intentionally not
    made a token axis in A1, so A1 is a genuinely lower-bandwidth discrete
    representation rather than a lossy floating-point encoding.

    Thresholds are configuration values, not values to tune per condition.
    They must be fixed from the *training scenes only* before the matched A0/
    A1 full experiment.  The defaults make the smoke data usable; inspect the
    real action histogram before locking the full-data values.
    """

    values = np.asarray(actions, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 3:
        raise ValueError("actions must have shape (T, 3)")
    if not np.isfinite(values).all():
        raise ValueError("actions must be finite")
    if translation_threshold_m < 0 or turn_threshold_rad < 0:
        raise ValueError("thresholds must be non-negative")

    result = np.full((values.shape[0], 1), DiscreteAction.STOP, dtype=np.int64)
    forward, left, delta_yaw = values[:, 0], values[:, 1], values[:, 2]
    translation = np.hypot(forward, left)

    stationary = translation < translation_threshold_m
    result[stationary & (delta_yaw > turn_threshold_rad), 0] = DiscreteAction.TURN_LEFT
    result[stationary & (delta_yaw < -turn_threshold_rad), 0] = DiscreteAction.TURN_RIGHT

    moving = ~stationary
    is_forward = forward >= 0.0
    left_turn = delta_yaw > turn_threshold_rad
    right_turn = delta_yaw < -turn_threshold_rad

    result[moving & is_forward, 0] = DiscreteAction.FORWARD
    result[moving & is_forward & left_turn, 0] = DiscreteAction.FORWARD_LEFT
    result[moving & is_forward & right_turn, 0] = DiscreteAction.FORWARD_RIGHT
    result[moving & ~is_forward, 0] = DiscreteAction.REVERSE
    result[moving & ~is_forward & left_turn, 0] = DiscreteAction.REVERSE_LEFT
    result[moving & ~is_forward & right_turn, 0] = DiscreteAction.REVERSE_RIGHT
    return result
