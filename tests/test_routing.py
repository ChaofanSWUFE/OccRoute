import unittest

import numpy as np

from offbench.algorithms.continual.routing.occupancy_signatures import (
    OccupancyGrid, ReplayFreeRouter, episode_occupancy,
)


class RoutingTest(unittest.TestCase):
    def test_two_mazes_then_return(self):
        grid = OccupancyGrid(lo=np.zeros(2), hi=np.ones(2), bins=2, axes=(0, 2))
        a = episode_occupancy(np.array([[0, 8, 0], [0, 3, 0]]), grid)
        b = episode_occupancy(np.array([[1, 8, 1]]), grid)
        np.testing.assert_array_equal(a, [1, 0, 0, 0])
        np.testing.assert_array_equal(b, [0, 0, 0, 1])
        router = ReplayFreeRouter(threshold=.15)
        decisions = [router.commit_self_normalized(i, sig, .1, gamma=2.)
                     for i, sig in enumerate([a, b, a])]
        self.assertEqual([d.created_new for d in decisions], [True, True, False])
        self.assertEqual([d.reuse_module_id for d in decisions], [0, 1, 0])
        self.assertEqual(router.copy_count, 2)
