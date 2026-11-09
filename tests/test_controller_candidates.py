"""Check candidate geometry without requiring a simulator or trained model."""
import unittest
import numpy as np
from planning.controller_candidates import canonical_to_mp3d_training_axes, constant_candidates, map_axes, relative_waypoints


class CandidateTests(unittest.TestCase):
    def test_straight_and_stopped(self):
        out = relative_waypoints(np.array([[[2., 0.], [0., 0.]]]), 0.5)
        np.testing.assert_allclose(out, [[[1., 0., 0.], [0., 0., 0.]]], atol=1e-12)

    def test_quarter_turn(self):
        out = relative_waypoints(np.array([[[1., np.pi / 2]]]), 1.)
        np.testing.assert_allclose(out[0, 0], [2 / np.pi, 2 / np.pi, np.pi / 2], atol=1e-12)

    def test_grid_and_explicit_mapping(self):
        controls = constant_candidates([0.5, 1.], [-1., 0., 1.], 3)
        self.assertEqual(controls.shape, (6, 3, 2))
        mapped = map_axes([1., 0., .1], [[0., -1.], [1., 0.]], 1)
        np.testing.assert_allclose(mapped, [0., 1., .1])
        np.testing.assert_allclose(canonical_to_mp3d_training_axes([1., 0., .1]), [0., 1., .1])
        with self.assertRaises(ValueError):
            map_axes([1., 0., .1], [[0., -1.], [1., 0.]], -1)


if __name__ == '__main__':
    unittest.main()
