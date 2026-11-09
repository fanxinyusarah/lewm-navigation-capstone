import unittest
import numpy as np
from data.teammate_action_reps import canonical, encode, fit_edges


class ActionRepTest(unittest.TestCase):
    def test_frame_and_heading(self):
        raw = np.array([[2., 3., np.pi / 2]], dtype='f4')
        xyh = canonical(raw)
        np.testing.assert_allclose(xyh, [[3., -2., np.pi / 2]], rtol=1e-6)
        np.testing.assert_allclose(encode(xyh, 'xysc'), [[3., -2., 1., 0.]], atol=1e-6)

    def test_discrete_matches_turn_threshold(self):
        a = np.array([[0., 0., 0.], [.2, 0., 0.], [.2, 0., .2], [.2, 0., -.2]], dtype='f4')
        np.testing.assert_array_equal(encode(a, 'disc').argmax(1), [0, 1, 2, 3])

    def test_bins_use_only_valid_training_rows(self):
        x = np.array([[0, 0, 0], [1, 2, 3], [2, 4, 6], [999, 999, 999]], dtype='f4')
        edges = fit_edges(x, [True, True, True, False])
        out = encode(x, 'dbin', edges=edges)
        self.assertEqual(out.shape, (4, 15))
        np.testing.assert_array_equal(out.sum(1), np.full(4, 3.))
        self.assertLess(edges[0][-1], 999)


if __name__ == '__main__':
    unittest.main()
