import unittest
from unittest.mock import patch

import numpy as np

from analysis.splits import selections
from reporting.runs import scores, stats


class ProtocolTest(unittest.TestCase):
    def test_repeated_occurrences_use_disjoint_episodes(self):
        with patch('analysis.splits.database') as database:
            database.return_value.get_ids.return_value = [str(i) for i in range(100)]
            split = selections(None, 'simpletown_topological_1', 100)
            self.assertEqual(split, selections(None, 'simpletown_topological_1', 100))
        by_maze = {}
        self.assertEqual(len(split['tasks']), 8)
        for occurrence in split['tasks']:
            seen = by_maze.setdefault(occurrence['env'], set())
            ids = set(occurrence['episode_ids'])
            self.assertEqual(len(ids), 25)
            self.assertFalse(seen.intersection(ids))
            seen.update(ids)

    def test_final_row_and_post_learning_forgetting(self):
        matrix = np.array([[.75, .99], [.25, .5]])
        self.assertEqual(scores(matrix), {'final_success': .375, 'forgetting': .25})
        summary = stats([.25, .5, .75])
        self.assertEqual(summary['mean'], .5)
        self.assertEqual(summary['sample_sd'], .25)
