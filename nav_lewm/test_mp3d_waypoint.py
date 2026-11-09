"""Small geometry checks for stride-5 relative action construction."""
import numpy as np
from build_mp3d_waypoint import waypoint


def poses(yaw, velocity_x=0.0):
    result = np.repeat(np.eye(4)[None], len(yaw), axis=0)
    for i, angle in enumerate(yaw):
        c, s = np.cos(angle), np.sin(angle)
        result[i, :2, :2] = [[c, -s], [s, c]]
        result[i, 0, 3] = i * velocity_x
    return result


straight = waypoint(poses(np.zeros(10), 1.0))
np.testing.assert_allclose(straight[:5], np.tile([5, 0, 0], (5, 1)), atol=1e-6)
np.testing.assert_array_equal(straight[-5:], np.zeros((5, 3)))
rotated = waypoint(poses(np.full(10, np.pi / 2), 1.0))
np.testing.assert_allclose(rotated[:5], np.tile([0, -5, 0], (5, 1)), atol=1e-6)
turn = waypoint(poses(np.arange(10) * 0.1))
np.testing.assert_allclose(turn[:5, 2], np.full(5, 0.5), atol=1e-6)
for stride in (4, 8):
    result = waypoint(poses(np.zeros(20), 1.0), stride=stride)
    np.testing.assert_allclose(result[:-stride], np.tile([stride, 0, 0], (20 - stride, 1)), atol=1e-6)
    np.testing.assert_array_equal(result[-stride:], np.zeros((stride, 3)))
print('stride-5 relative translation, rotation, terminal tests passed', flush=True)
