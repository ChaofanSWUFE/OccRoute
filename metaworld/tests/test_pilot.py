from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from occroute_metaworld.evaluate import features, predict
from occroute_metaworld.protocol import (DATA_SEED, METHODS, PROTOCOL, SEEDS, STREAM, TASKS, UPDATES,
                                         collection_seeds, evaluation_seeds, write_json)
from occroute_metaworld.routing import Router, auroc, grid_from_first_occurrence, occupancy
from occroute_metaworld.sparse import (TopKMask, begin_occurrence, build_model, collect_masks, payload,
                                       protected_step, save_policy, union_masks)
from occroute_metaworld.summary import summarize


class ProtocolTest(unittest.TestCase):
    def test_fixed_seeds_are_disjoint(self):
        collection = [s for seed in SEEDS for stage in range(len(STREAM)) for s in collection_seeds(seed, stage)]
        test = [s for task in TASKS for s in evaluation_seeds(task)]
        self.assertEqual(len(set(collection)), 900)
        self.assertEqual(len(set(test)), 60)
        self.assertFalse(set(collection) & set(test))
        self.assertEqual(test[0], 18_000_000)
        self.assertEqual(test[-1], 18_020_019)

    def test_projection_clipping_allocation_and_auc_ties(self):
        grid = grid_from_first_occurrence([np.array([[0, 0, 0], [2, 1, 0], [4, 2, 0]])])
        np.testing.assert_array_equal(grid[0], [0, 1])
        profile = occupancy(np.array([[-1, 0, 0], [7, 7, 0], [8, 9, 0]]), grid)
        self.assertEqual(np.count_nonzero(profile), 2)
        np.testing.assert_allclose(profile[[0, -1]], [1 / 3, 2 / 3])
        router = Router()
        a, b = np.eye(2)
        self.assertEqual([router.commit(c, 0.1) for c in (a, b, a)], [0, 1, 0])
        np.testing.assert_array_equal(router.prototypes[0][0], a)
        self.assertEqual(auroc([False, False, True, True], [0.0, 1.0, 1.0, 2.0]), 0.875)


class SparsePolicyTest(unittest.TestCase):
    def test_free_topk_uses_free_count_and_excludes_occupied(self):
        scores = torch.arange(8, dtype=torch.float32)
        occupied = torch.tensor([False, False, False, False, True, True, True, True])
        torch.testing.assert_close(TopKMask.apply(scores, None), torch.tensor([0., 0., 0., 0., 0., 0., 1., 1.]))
        torch.testing.assert_close(TopKMask.apply(scores, occupied), torch.tensor([0., 0., 0., 1., 0., 0., 0., 0.]))

    def test_protected_parameters_numpy_parity_and_payload(self):
        torch.set_num_threads(1)
        model = build_model("cpu", 100)
        begin_occurrence(model, [], 0)
        first = collect_masks(model)
        features_in = np.random.default_rng(1).standard_normal((8, 39)).astype(np.float32)
        mean, std = np.zeros(42, np.float32), np.ones(42, np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "policy.npz"
            save_policy(model, first, mean, std, features_in, path)
            with np.load(path) as data:
                np.testing.assert_allclose(predict(data, features_in), data["parity_actions"], rtol=1e-4, atol=1e-5)
                expected = data["parity_actions"].copy()
        begin_occurrence(model, first, 1)
        combined = union_masks(first, collect_masks(model))
        self.assertTrue(all(int(j.sum()) > int(i.sum()) for a, b in zip(first, combined)
                            for i, j in zip(a, b) if i.numel() > 4))

        class Perturb:
            @torch.no_grad()
            def step(self):
                for parameter in model.parameters():
                    parameter.add_(1)

        # 模拟优化器的参数变动，无数据拟合或梯度更新。
        protected_step(model, Perturb(), first)
        for block, pair in zip(model, first):
            block[0].active = pair
        with torch.no_grad():
            actual = model(torch.as_tensor(features(features_in))).numpy()
        np.testing.assert_array_equal(actual, expected)
        size = payload({0: model}, [{"masks": first, "mean": mean, "std": std}], Router())
        self.assertEqual(size["copy_weight_bytes"], 315408)
        self.assertEqual(size["task_mask_bool_bytes"], 77828)
        self.assertEqual(size["task_normalizer_bytes"], 42 * 2 * 4)
        self.assertEqual(size["policy_tensor_bytes"], 393572)


class SummaryTest(unittest.TestCase):
    def test_final_row_and_all_stage_minimum_with_complete_matrix(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            test_inits = {task: [[seed] for seed in evaluation_seeds(task)] for task in TASKS}
            for method in METHODS:
                for seed in SEEDS:
                    directory = root / method / f"seed_{seed}"
                    directory.mkdir(parents=True)
                    write_json(directory / "test_initializations.json", test_inits)
                    write_json(directory / "run.json", dict(protocol=PROTOCOL, method=method, training_seed=seed,
                        data_seed=DATA_SEED, updates_per_stage=UPDATES, assignments=[0] * 6,
                        final_capacity=dict(copy_count=1, policy_tensor_bytes=100 if method == "selfnorm" else 200)))
                    for stage in range(6):
                        stage_dir = directory / f"stage_{stage}"
                        stage_dir.mkdir()
                        for occ in range(stage + 1):
                            task = STREAM[occ]
                            final_count = (10 if method == "selfnorm" else 12) + (seed // 100) - 2
                            write_json(stage_dir / f"occurrence_{occ}.json", {"task": task, "episodes": [
                                dict(seed=s, initialization=[s], any_time_success=stage != 0 or i > 0,
                                     final_step_success=stage != 0 and i < final_count)
                                for i, s in enumerate(evaluation_seeds(task))]})
            summary = summarize(root)
            default = summary["methods"]["selfnorm"]
            self.assertEqual(default["runs"][0]["evaluation_cells"], 21)
            self.assertEqual(default["runs"][0]["min_any_time_success_percent_across_cells"], 95)
            self.assertEqual(default["any_time_success_percent"]["mean"], 100)
            self.assertAlmostEqual(default["final_step_success_percent"]["sample_sd"], 5)
            self.assertAlmostEqual(summary["final_step_gap_percentage_points"], 10)
            self.assertAlmostEqual(summary["policy_tensor_reduction_percent"], 50)
            (root / "selfnorm/seed_100/stage_0/occurrence_0.json").unlink()
            with self.assertRaises(FileNotFoundError):
                summarize(root)
