#!/usr/bin/env python3
"""Raw-trajectory sensitivity, permutations, support stress, alternative routers and boundary latency."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import time
from collections import Counter, defaultdict
from typing import Any, Sequence

import numpy as np
import torch

from reporting.partition import pairwise_metrics
from .io import arguments, database, paths
from .streams import STREAMS, stream_envs
from offbench.algorithms.continual.routing import (
    OccupancyGrid,
    episode_occupancy,
    signature_distance,
)
DEFAULTS = {
    "grid_bins": 12,
    "subsamples": 32,
    "episode_budget": None,
    "subset_fraction": 0.5,
    "radius_quantile": 0.95,
    "gamma": 2.0,
}
STRESS_EPISODE_BUDGET = 25


class EpisodeCache:
    """缓存轨迹几何信息，避免重复载入高维观测。"""

    def __init__(self, root) -> None:
        self.root = root
        self._databases = {}
        self._ids: dict[str, list[str]] = {}
        self._positions: dict[tuple[str, str], np.ndarray] = {}
        self._goals: dict[tuple[str, str], np.ndarray] = {}

    def database(self, env: str):
        if env not in self._databases:
            self._databases[env] = database(self.root, env)
        return self._databases[env]

    def ids(self, env: str) -> list[str]:
        if env not in self._ids:
            self._ids[env] = sorted(str(value) for value in self.database(env).get_ids())
        return self._ids[env]

    def _load_episode_geometry(self, env: str, episode_id: str) -> None:
        key = (env, episode_id)
        if key not in self._positions:
            episode = self.database(env)[(episode_id, None)]
            self._positions[key] = (
                np.asarray(episode["observation/pos"], dtype=np.float64).reshape(-1, 3)
            )
            goals = np.asarray(episode["observation/goal"], dtype=np.float64).reshape(-1, 3)
            self._goals[key] = goals[0]

    def positions(self, env: str, episode_id: str) -> np.ndarray:
        self._load_episode_geometry(env, episode_id)
        return self._positions[(env, episode_id)]

    def goal(self, env: str, episode_id: str) -> np.ndarray:
        self._load_episode_geometry(env, episode_id)
        return self._goals[(env, episode_id)]

    def records(self, env: str, ids: Sequence[str]) -> list[dict[str, Any]]:
        return [
            {
                "env": env,
                "episode_id": episode_id,
                "positions": self.positions(env, episode_id),
                "goal": self.goal(env, episode_id),
            }
            for episode_id in ids
        ]

    def all_records(self, env: str) -> list[dict[str, Any]]:
        return self.records(env, self.ids(env))


def normalized_center(matrix: np.ndarray) -> np.ndarray:
    center = np.asarray(matrix, dtype=np.float64).mean(axis=0)
    total = float(center.sum())
    return center / total if total > 0.0 else center


def episode_matrix(records: Sequence[dict[str, Any]], grid: OccupancyGrid) -> np.ndarray:
    return np.stack([episode_occupancy(record["positions"], grid) for record in records])


def task_stats(
    records: Sequence[dict[str, Any]],
    grid: OccupancyGrid,
    *,
    seed: int,
    subsamples: int,
    fraction: float,
    quantile: float,
) -> dict[str, Any]:
    if not records:
        raise ValueError("task records must not be empty")
    if not 0.0 < fraction < 1.0:
        raise ValueError("subset fraction must be in (0, 1)")
    start_ns = time.perf_counter_ns()
    matrix = episode_matrix(records, grid)
    center = normalized_center(matrix)
    sample_size = max(2, min(len(records), int(round(len(records) * fraction))))
    rng = np.random.default_rng(seed)
    distances = []
    for _ in range(subsamples):
        indices = rng.choice(len(records), size=sample_size, replace=False)
        subset_center = normalized_center(matrix[indices])
        distances.append(signature_distance(subset_center, center, "cosine"))
    radius = float(np.quantile(np.asarray(distances), quantile))
    elapsed_ms = (time.perf_counter_ns() - start_ns) / 1e6
    return {
        "center": center,
        "radius": radius,
        "episode_matrix": matrix,
        "subsample_distances": distances,
        "signature_radius_ms": elapsed_ms,
    }


def deterministic_occurrences(
    cache: EpisodeCache,
    env_sequence: Sequence[str],
    *,
    episode_budget: int | None,
    seed: int,
) -> list[list[dict[str, Any]]]:
    counts = Counter(env_sequence)
    split_ids: dict[str, list[list[str]]] = {}
    for env, count in counts.items():
        ids = np.asarray(cache.ids(env), dtype=object)
        if episode_budget is not None and episode_budget * count > len(ids):
            raise ValueError(
                f"{env} needs {episode_budget * count} disjoint episodes but has {len(ids)}"
            )
        rng = np.random.default_rng(seed + sum(ord(char) for char in env))
        rng.shuffle(ids)
        if episode_budget is None:
            split_ids[env] = [
                [str(value) for value in split]
                for split in np.array_split(ids, count)
            ]
        else:
            split_ids[env] = [
                [
                    str(value)
                    for value in ids[
                        index * episode_budget : (index + 1) * episode_budget
                    ]
                ]
                for index in range(count)
            ]
    seen: dict[str, int] = defaultdict(int)
    occurrences = []
    for env in env_sequence:
        occurrence = seen[env]
        seen[env] += 1
        occurrences.append(cache.records(env, split_ids[env][occurrence]))
    return occurrences


def representative(module: dict[str, Any], strategy: str) -> list[tuple[np.ndarray, float]]:
    centers = module["centers"]
    radii = module["radii"]
    if strategy == "multi":
        return list(zip(centers, radii))
    return [(module["center"], module["radius"])]


def update_module(module: dict[str, Any], center: np.ndarray, radius: float, strategy: str) -> None:
    if strategy == "first":
        return
    module["centers"].append(center)
    module["radii"].append(radius)
    if strategy == "running":
        module["center"] = normalized_center(np.stack(module["centers"]))
        module["radius"] = float(np.mean(module["radii"]))
        return
    if strategy == "medoid":
        centers = module["centers"]
        totals = [
            sum(signature_distance(candidate, other, "cosine") for other in centers)
            for candidate in centers
        ]
        index = int(np.argmin(totals))
        module["center"] = centers[index]
        module["radius"] = module["radii"][index]
        return
    if strategy == "multi":
        if len(module["centers"]) > 2:
            pairs = list(itertools.combinations(range(len(module["centers"])), 2))
            left, right = max(
                pairs,
                key=lambda pair: signature_distance(
                    module["centers"][pair[0]], module["centers"][pair[1]], "cosine"
                ),
            )
            module["centers"] = [module["centers"][left], module["centers"][right]]
            module["radii"] = [module["radii"][left], module["radii"][right]]
        return
    raise ValueError(f"unknown prototype strategy: {strategy}")


def route_self_normalized(
    env_sequence: Sequence[str],
    occurrences: Sequence[Sequence[dict[str, Any]]],
    grid: OccupancyGrid,
    *,
    seed: int,
    subsamples: int,
    fraction: float,
    quantile: float,
    gamma: float,
    strategy: str = "first",
) -> dict[str, Any]:
    modules: list[dict[str, Any]] = []
    predicted_labels = []
    decisions = []
    stats = []
    for task_idx, (env, records) in enumerate(zip(env_sequence, occurrences)):
        task = task_stats(
            records,
            grid,
            seed=seed + 1009 * task_idx,
            subsamples=subsamples,
            fraction=fraction,
            quantile=quantile,
        )
        stats.append(task)
        comparison_start = time.perf_counter_ns()
        candidates = []
        for module_idx, module in enumerate(modules):
            best = min(
                (
                    signature_distance(task["center"], center, "cosine")
                    / max(task["radius"] + radius, 1e-12),
                    signature_distance(task["center"], center, "cosine"),
                    radius,
                )
                for center, radius in representative(module, strategy)
            )
            candidates.append((best[0], best[1], module_idx, best[2]))
        comparison_ms = (time.perf_counter_ns() - comparison_start) / 1e6
        best_candidate = None if not candidates else min(candidates)
        if best_candidate is None or best_candidate[0] > gamma:
            selected = len(modules)
            if best_candidate is None:
                score = distance = matched_radius = None
            else:
                score, distance, _, matched_radius = best_candidate
            modules.append(
                {
                    "label": env,
                    "center": task["center"],
                    "radius": task["radius"],
                    "centers": [task["center"]],
                    "radii": [task["radius"]],
                    "created_at": task_idx,
                }
            )
            created = True
        else:
            score, distance, selected, matched_radius = best_candidate
            created = False
            update_module(modules[selected], task["center"], task["radius"], strategy)
        expected_new = env not in env_sequence[:task_idx]
        selected_label = modules[selected]["label"]
        predicted_labels.append(selected)
        decisions.append(
            {
                "task": task_idx + 1,
                "env": env,
                "module": selected,
                "selected_module_label": selected_label,
                "created_new": created,
                "expected_new": expected_new,
                "route_correct": created == expected_new and (created or selected_label == env),
                "normalized_score": score,
                "distance": distance,
                "query_radius": task["radius"],
                "matched_radius": matched_radius,
                "prototype_age": None if created else task_idx - modules[selected]["created_at"],
                "signature_radius_ms": task["signature_radius_ms"],
                "comparison_ms": comparison_ms,
            }
        )
    return {
        **pairwise_metrics(env_sequence, predicted_labels),
        "route": predicted_labels,
        "decisions": decisions,
        "task_stats": stats,
    }


def make_grid(occurrence: Sequence[dict[str, Any]], bins: int) -> OccupancyGrid:
    return OccupancyGrid.from_positions(
        [record["positions"] for record in occurrence], bins=bins
    )


def percentile_summary(values: Sequence[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "p50": None, "p95": None, "p99": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "p50": float(np.quantile(array, 0.50)),
        "p95": float(np.quantile(array, 0.95)),
        "p99": float(np.quantile(array, 0.99)),
    }


def clipping_audit(
    cache: EpisodeCache,
    stream_name: str,
    *,
    episode_budget: int | None,
    seed: int,
    bins: int,
) -> dict[str, Any]:
    envs = stream_envs(stream_name)
    occurrences = deterministic_occurrences(
        cache, envs, episode_budget=episode_budget, seed=seed
    )
    grid = make_grid(occurrences[0], bins)
    rows = []
    for task_idx, (env, records) in enumerate(zip(envs, occurrences)):
        positions = np.concatenate([record["positions"] for record in records], axis=0)
        selected = positions[:, list(grid.axes)]
        below = selected < grid.lo
        above = selected > grid.hi
        clipped = np.asarray(
            np.any(np.logical_or(below, above), axis=1), dtype=np.bool_
        )
        span = np.maximum(grid.hi - grid.lo, 1e-12)
        indices = np.clip(((selected - grid.lo) / span * grid.bins).astype(int), 0, grid.bins - 1)
        boundary = np.asarray(
            np.any(np.logical_or(indices == 0, indices == grid.bins - 1), axis=1),
            dtype=np.bool_,
        )
        rows.append(
            {
                "stream": stream_name,
                "task": task_idx + 1,
                "env": env,
                "position_count": len(positions),
                "clipping_rate": float(clipped.mean()),
                "boundary_cell_mass": float(boundary.mean()),
                "clipped_points_on_boundary": (
                    float(boundary[clipped].mean()) if clipped.any() else None
                ),
                "below_axis_0_rate": float(below[:, 0].mean()),
                "above_axis_0_rate": float(above[:, 0].mean()),
                "below_axis_1_rate": float(below[:, 1].mean()),
                "above_axis_1_rate": float(above[:, 1].mean()),
            }
        )
    return {
        "stream": stream_name,
        "grid": {
            "bins": grid.bins,
            "axes": list(grid.axes),
            "lo": grid.lo.tolist(),
            "hi": grid.hi.tolist(),
        },
        "rows": rows,
        "mean_clipping_rate": float(np.mean([row["clipping_rate"] for row in rows])),
        "max_clipping_rate": float(max(row["clipping_rate"] for row in rows)),
    }


def unique_permutations(values: Sequence[str], count: int, seed: int) -> list[list[str]]:
    rng = np.random.default_rng(seed)
    results: set[tuple[str, ...]] = set()
    maximum = math.factorial(len(values))
    for multiplicity in Counter(values).values():
        maximum //= math.factorial(multiplicity)
    target = min(count, maximum)
    while len(results) < target:
        results.add(tuple(str(value) for value in rng.permutation(values)))
    return [list(result) for result in sorted(results)]


def order_audit(
    cache: EpisodeCache,
    stream_name: str,
    *,
    episode_budget: int | None,
    seed: int,
    permutations: int,
) -> dict[str, Any]:
    original = stream_envs(stream_name)
    rows = []
    for index, envs in enumerate(unique_permutations(original, permutations, seed)):
        occurrences = deterministic_occurrences(
            cache, envs, episode_budget=episode_budget, seed=seed
        )
        grid = make_grid(occurrences[0], DEFAULTS["grid_bins"])
        result = route_self_normalized(
            envs,
            occurrences,
            grid,
            seed=seed,
            subsamples=DEFAULTS["subsamples"],
            fraction=DEFAULTS["subset_fraction"],
            quantile=DEFAULTS["radius_quantile"],
            gamma=DEFAULTS["gamma"],
        )
        rows.append(
            {
                "stream": stream_name,
                "permutation": index,
                "first_env": envs[0],
                "order": envs,
                **{key: result[key] for key in pairwise_metrics(envs, result["route"])},
            }
        )
    return {
        "stream": stream_name,
        "requested_permutations": permutations,
        "evaluated_permutations": len(rows),
        "exact_partition_rate": float(np.mean([row["exact_partition"] for row in rows])),
        "pairwise_f1_mean": float(np.mean([row["pairwise_f1"] for row in rows])),
        "copy_count_distribution": dict(Counter(row["copy_count"] for row in rows)),
        "by_first_env": {
            env: {
                "count": len(group),
                "exact_partition_rate": float(np.mean([row["exact_partition"] for row in group])),
                "pairwise_f1_mean": float(np.mean([row["pairwise_f1"] for row in group])),
            }
            for env in sorted(set(row["first_env"] for row in rows))
            for group in [[row for row in rows if row["first_env"] == env]]
        },
        "rows": rows,
    }


def path_statistics(record: dict[str, Any]) -> dict[str, float]:
    positions = record["positions"]
    segment_lengths = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    path_length = float(segment_lengths.sum())
    displacement = float(np.linalg.norm(record["goal"] - positions[0]))
    return {
        "path_length": path_length,
        "path_efficiency": displacement / max(path_length, 1e-12),
    }


def select_extremes(
    records: Sequence[dict[str, Any]], values: Sequence[float], episode_budget: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float, float]:
    order = np.argsort(np.asarray(values), kind="mergesort")
    if 2 * episode_budget > len(order):
        raise ValueError("not enough episodes for disjoint low/high strata")
    low_indices = order[:episode_budget]
    high_indices = order[-episode_budget:]
    low = [records[int(index)] for index in low_indices]
    high = [records[int(index)] for index in high_indices]
    value_array = np.asarray(values, dtype=np.float64)
    return (
        low,
        high,
        float(value_array[low_indices].mean()),
        float(value_array[high_indices].mean()),
    )


def same_maze_support_audit(
    cache: EpisodeCache, stream_name: str, *, episode_budget: int, seed: int
) -> list[dict[str, Any]]:
    rows = []
    for env_idx, env in enumerate(dict.fromkeys(stream_envs(stream_name))):
        records = cache.all_records(env)
        starts = np.stack([record["positions"][0] for record in records])
        goals = np.stack([record["goal"] for record in records])
        horizontal_axes = np.argsort(np.var(np.concatenate([starts, goals]), axis=0))[::-1][:2]
        start_axis = int(horizontal_axes[np.argmax(np.var(starts[:, horizontal_axes], axis=0))])
        goal_axis = int(horizontal_axes[np.argmax(np.var(goals[:, horizontal_axes], axis=0))])
        statistics = [path_statistics(record) for record in records]
        strata = {
            "start_region": starts[:, start_axis],
            "goal_region": goals[:, goal_axis],
            "path_length": [item["path_length"] for item in statistics],
            "path_efficiency_proxy": [item["path_efficiency"] for item in statistics],
        }
        for stratum_idx, (stratum, values) in enumerate(strata.items()):
            low, high, low_mean, high_mean = select_extremes(
                records, values, episode_budget
            )
            grid = make_grid(low, DEFAULTS["grid_bins"])
            result = route_self_normalized(
                [env, env],
                [low, high],
                grid,
                seed=seed + 1009 * env_idx + 53 * stratum_idx,
                subsamples=DEFAULTS["subsamples"],
                fraction=DEFAULTS["subset_fraction"],
                quantile=DEFAULTS["radius_quantile"],
                gamma=DEFAULTS["gamma"],
            )
            rows.append(
                {
                    "stream": stream_name,
                    "env": env,
                    "stratum": stratum,
                    "episode_budget_per_group": episode_budget,
                    "low_value_mean": low_mean,
                    "high_value_mean": high_mean,
                    "normalized_score": result["decisions"][1]["normalized_score"],
                    "false_split": not result["exact_partition"],
                    "low_episode_ids": [record["episode_id"] for record in low],
                    "high_episode_ids": [record["episode_id"] for record in high],
                    "selection_sha256": selection_sha256([*low, *high]),
                    **{
                        key: result[key]
                        for key in (
                            "pairwise_f1",
                            "adjusted_rand_index",
                            "normalized_mutual_information",
                            "false_merge_count",
                            "false_split_count",
                            "copy_count",
                        )
                    },
                }
            )
    return rows


def selection_sha256(records: Sequence[dict[str, Any]]) -> str:
    values = sorted(f"{record['env']}:{record['episode_id']}" for record in records)
    return hashlib.sha256("\n".join(values).encode("utf-8")).hexdigest()


def matched_occupancy_records(
    records_a: Sequence[dict[str, Any]],
    records_b: Sequence[dict[str, Any]],
    episode_budget: int,
) -> dict[str, Any]:
    combined_records = [*records_a, *records_b]
    shared_grid = OccupancyGrid.from_positions(
        [record["positions"] for record in combined_records], bins=DEFAULTS["grid_bins"]
    )
    occupancy_a = episode_matrix(records_a, shared_grid)
    occupancy_b = episode_matrix(records_b, shared_grid)
    norms_a = np.maximum(np.linalg.norm(occupancy_a, axis=1, keepdims=True), 1e-12)
    norms_b = np.maximum(np.linalg.norm(occupancy_b, axis=1, keepdims=True), 1e-12)
    distances = 1.0 - (occupancy_a / norms_a) @ (occupancy_b / norms_b).T

    selected_a: set[int] = set()
    selected_b: set[int] = set()
    pairs = []
    for flat_index in np.argsort(distances, axis=None, kind="mergesort"):
        raw_left, raw_right = np.unravel_index(int(flat_index), distances.shape)
        left, right = int(raw_left), int(raw_right)
        if left in selected_a or right in selected_b:
            continue
        selected_a.add(left)
        selected_b.add(right)
        pairs.append((left, right, float(distances[left, right])))
        if len(pairs) == episode_budget:
            break
    chosen_a = [records_a[left] for left, _, _ in pairs]
    chosen_b = [records_b[right] for _, right, _ in pairs]
    aggregate_a = normalized_center(episode_matrix(chosen_a, shared_grid))
    aggregate_b = normalized_center(episode_matrix(chosen_b, shared_grid))

    all_positions = np.concatenate(
        [
            np.stack([record["positions"][0] for record in combined_records]),
            np.stack([record["goal"] for record in combined_records]),
        ],
        axis=0,
    )
    axes = np.argsort(np.var(all_positions, axis=0))[::-1][:2]

    def start_goal_feature(record: dict[str, Any]) -> np.ndarray:
        return np.concatenate([record["positions"][0, axes], record["goal"][axes]])

    pooled_features = np.stack([start_goal_feature(record) for record in combined_records])
    feature_mean = pooled_features.mean(axis=0)
    feature_std = np.maximum(pooled_features.std(axis=0), 1e-8)
    start_goal_distances = [
        float(
            np.linalg.norm(
                (start_goal_feature(records_a[left]) - feature_mean) / feature_std
                - (start_goal_feature(records_b[right]) - feature_mean) / feature_std
            )
        )
        for left, right, _ in pairs
    ]
    return {
        "records_a": chosen_a,
        "records_b": chosen_b,
        "pair_episode_ids": [
            {
                "episode_a": records_a[left]["episode_id"],
                "episode_b": records_b[right]["episode_id"],
                "episode_occupancy_cosine_distance": distance,
            }
            for left, right, distance in pairs
        ],
        "mean_episode_occupancy_cosine_distance": float(
            np.mean([item[2] for item in pairs])
        ),
        "aggregate_occupancy_cosine_distance": signature_distance(
            aggregate_a, aggregate_b, "cosine"
        ),
        "aggregate_occupancy_js": signature_distance(aggregate_a, aggregate_b, "js"),
        "aggregate_occupancy_hellinger": hellinger(aggregate_a, aggregate_b),
        "standardized_start_goal_distance": float(np.mean(start_goal_distances)),
        "shared_grid": {
            "axes": list(shared_grid.axes),
            "lo": shared_grid.lo.tolist(),
            "hi": shared_grid.hi.tolist(),
            "bins": shared_grid.bins,
        },
    }


def different_maze_matched_occupancy_audit(
    cache: EpisodeCache, stream_name: str, *, episode_budget: int, seed: int
) -> list[dict[str, Any]]:
    rows = []
    envs = list(dict.fromkeys(stream_envs(stream_name)))
    for pair_idx, (env_a, env_b) in enumerate(itertools.combinations(envs, 2)):
        match = matched_occupancy_records(
            cache.all_records(env_a), cache.all_records(env_b), episode_budget
        )
        selected_a = match["records_a"]
        selected_b = match["records_b"]
        grid = make_grid(selected_a, DEFAULTS["grid_bins"])
        result = route_self_normalized(
            [env_a, env_b],
            [selected_a, selected_b],
            grid,
            seed=seed + 1223 * pair_idx,
            subsamples=DEFAULTS["subsamples"],
            fraction=DEFAULTS["subset_fraction"],
            quantile=DEFAULTS["radius_quantile"],
            gamma=DEFAULTS["gamma"],
        )
        rows.append(
            {
                "stream": stream_name,
                "env_a": env_a,
                "env_b": env_b,
                "mean_episode_occupancy_cosine_distance": match[
                    "mean_episode_occupancy_cosine_distance"
                ],
                "aggregate_occupancy_cosine_distance": match[
                    "aggregate_occupancy_cosine_distance"
                ],
                "aggregate_occupancy_js": match["aggregate_occupancy_js"],
                "aggregate_occupancy_hellinger": match["aggregate_occupancy_hellinger"],
                "standardized_start_goal_distance": match["standardized_start_goal_distance"],
                "shared_matching_grid": match["shared_grid"],
                "matched_episode_pairs": match["pair_episode_ids"],
                "selection_sha256": selection_sha256([*selected_a, *selected_b]),
                "normalized_score": result["decisions"][1]["normalized_score"],
                "false_merge": not result["exact_partition"],
                **{
                    key: result[key]
                    for key in (
                        "pairwise_f1",
                        "adjusted_rand_index",
                        "normalized_mutual_information",
                        "false_merge_count",
                        "false_split_count",
                        "copy_count",
                    )
                },
            }
        )
    return rows


def transform_records(
    records: Sequence[dict[str, Any]],
    grid: OccupancyGrid,
    transform: str,
    *,
    seed: int,
) -> list[dict[str, Any]]:
    center = (grid.lo + grid.hi) / 2.0
    span = np.maximum(grid.hi - grid.lo, 1e-8)
    rng = np.random.default_rng(seed)
    transformed = []
    for record in records:
        positions = record["positions"].copy()
        selected = positions[:, list(grid.axes)]
        if transform.startswith("translate_"):
            fraction = float(transform.split("_")[1])
            selected[:, 0] += fraction * span[0]
        elif transform.startswith("rotate_"):
            degrees = float(transform.split("_")[1])
            angle = np.deg2rad(degrees)
            rotation = np.asarray(
                [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]]
            )
            selected = (selected - center) @ rotation.T + center
        elif transform.startswith("scale_"):
            scale = float(transform.split("_")[1])
            selected = (selected - center) * scale + center
        elif transform.startswith("noise_"):
            fraction = float(transform.split("_")[1])
            selected += rng.normal(size=selected.shape) * span * fraction
        else:
            raise ValueError(f"unknown transform: {transform}")
        positions[:, list(grid.axes)] = selected
        transformed.append({**record, "positions": positions})
    return transformed


def coordinate_stress_audit(
    cache: EpisodeCache, stream_name: str, *, episode_budget: int, seed: int
) -> list[dict[str, Any]]:
    transforms = (
        "translate_0.10",
        "translate_0.25",
        "rotate_15",
        "rotate_45",
        "scale_0.80",
        "scale_1.20",
        "noise_0.02",
        "noise_0.05",
    )
    rows = []
    for env_idx, env in enumerate(dict.fromkeys(stream_envs(stream_name))):
        ids = np.asarray(cache.ids(env), dtype=object)
        rng = np.random.default_rng(seed + env_idx)
        rng.shuffle(ids)
        base = cache.records(env, [str(value) for value in ids[:episode_budget]])
        query = cache.records(
            env, [str(value) for value in ids[episode_budget : 2 * episode_budget]]
        )
        grid = make_grid(base, DEFAULTS["grid_bins"])
        for transform_idx, transform in enumerate(transforms):
            transformed = transform_records(
                query, grid, transform, seed=seed + 7919 * env_idx + transform_idx
            )
            transformed_positions = np.concatenate(
                [record["positions"] for record in transformed], axis=0
            )[:, list(grid.axes)]
            transformed_clipping = np.any(
                np.logical_or(
                    transformed_positions < grid.lo,
                    transformed_positions > grid.hi,
                ),
                axis=1,
            )
            result = route_self_normalized(
                [env, env],
                [base, transformed],
                grid,
                seed=seed + 3571 * env_idx + transform_idx,
                subsamples=DEFAULTS["subsamples"],
                fraction=DEFAULTS["subset_fraction"],
                quantile=DEFAULTS["radius_quantile"],
                gamma=DEFAULTS["gamma"],
            )
            rows.append(
                {
                    "stream": stream_name,
                    "env": env,
                    "transform": transform,
                    "normalized_score": result["decisions"][1]["normalized_score"],
                    "transformed_clipping_rate": float(transformed_clipping.mean()),
                    "false_split": not result["exact_partition"],
                    "base_episode_ids": [record["episode_id"] for record in base],
                    "query_episode_ids": [record["episode_id"] for record in query],
                    "selection_sha256": selection_sha256([*base, *query]),
                    **{
                        key: result[key]
                        for key in (
                            "pairwise_f1",
                            "adjusted_rand_index",
                            "normalized_mutual_information",
                            "false_merge_count",
                            "false_split_count",
                            "copy_count",
                        )
                    },
                }
            )
    return rows


def sensitivity_audit(cache: EpisodeCache, *, seed: int) -> list[dict[str, Any]]:
    sweeps = {
        "grid_bins": (6, 8, 12, 16, 24),
        "subsamples": (8, 16, 32, 64),
        "episode_budget": (10, 25, None),
        "subset_fraction": (0.25, 0.5, 0.75),
        "radius_quantile": (0.50, 0.75, 0.90, 0.95, 0.99),
        "gamma": (0.5, 1.0, 1.5, 2.0, 2.5, 3.0),
    }
    rows = []
    for parameter, values in sweeps.items():
        for value in values:
            settings = dict(DEFAULTS)
            settings[parameter] = value
            for stream_name in STREAMS:
                envs = stream_envs(stream_name)
                occurrences = deterministic_occurrences(
                    cache,
                    envs,
                    episode_budget=(
                        None
                        if settings["episode_budget"] is None
                        else int(settings["episode_budget"])
                    ),
                    seed=seed,
                )
                grid = make_grid(occurrences[0], int(settings["grid_bins"]))
                result = route_self_normalized(
                    envs,
                    occurrences,
                    grid,
                    seed=seed,
                    subsamples=int(settings["subsamples"]),
                    fraction=float(settings["subset_fraction"]),
                    quantile=float(settings["radius_quantile"]),
                    gamma=float(settings["gamma"]),
                )
                rows.append(
                    {
                        "parameter": parameter,
                        "value": "all_occurrence_split" if value is None else value,
                        "stream": stream_name,
                        **{key: result[key] for key in (
                            "exact_partition",
                            "pairwise_f1",
                            "adjusted_rand_index",
                            "normalized_mutual_information",
                            "false_merge_count",
                            "false_split_count",
                            "copy_count",
                        )},
                    }
                )
    interactions = [
        ("episode_budget_x_gamma", {"episode_budget": budget, "gamma": gamma})
        for budget in (STRESS_EPISODE_BUDGET, None)
        for gamma in (1.0, 2.0)
    ]
    interactions.extend(
        ("subset_fraction_x_gamma", {"subset_fraction": fraction, "gamma": gamma})
        for fraction in (0.25, 0.50, 0.75)
        for gamma in (1.0, 2.0)
    )
    for parameter, overrides in interactions:
        settings = {**DEFAULTS, **overrides}
        value = ",".join(
            f"{key}={'all_occurrence_split' if item is None else item}"
            for key, item in overrides.items()
        )
        for stream_name in STREAMS:
            envs = stream_envs(stream_name)
            occurrences = deterministic_occurrences(
                cache,
                envs,
                episode_budget=(
                    None
                    if settings["episode_budget"] is None
                    else int(settings["episode_budget"])
                ),
                seed=seed,
            )
            grid = make_grid(occurrences[0], int(settings["grid_bins"]))
            result = route_self_normalized(
                envs,
                occurrences,
                grid,
                seed=seed,
                subsamples=int(settings["subsamples"]),
                fraction=float(settings["subset_fraction"]),
                quantile=float(settings["radius_quantile"]),
                gamma=float(settings["gamma"]),
            )
            rows.append(
                {
                    "parameter": parameter,
                    "value": value,
                    "stream": stream_name,
                    **{
                        key: result[key]
                        for key in (
                            "exact_partition",
                            "pairwise_f1",
                            "adjusted_rand_index",
                            "normalized_mutual_information",
                            "false_merge_count",
                            "false_split_count",
                            "copy_count",
                        )
                    },
                }
            )
    return rows


def default_stream_stats(
    cache: EpisodeCache,
    stream_name: str,
    *,
    seed: int,
    episode_budget: int | None = None,
) -> tuple[list[str], list[list[dict[str, Any]]], OccupancyGrid, dict[str, Any]]:
    envs = stream_envs(stream_name)
    occurrences = deterministic_occurrences(
        cache, envs, episode_budget=episode_budget, seed=seed
    )
    grid = make_grid(occurrences[0], DEFAULTS["grid_bins"])
    result = route_self_normalized(
        envs,
        occurrences,
        grid,
        seed=seed,
        subsamples=DEFAULTS["subsamples"],
        fraction=DEFAULTS["subset_fraction"],
        quantile=DEFAULTS["radius_quantile"],
        gamma=DEFAULTS["gamma"],
    )
    return envs, occurrences, grid, result


def radius_calibration(default_results: dict[str, tuple[Any, ...]]) -> dict[str, Any]:
    pairs = []
    for stream_name, (envs, _, _, result) in default_results.items():
        stats = result["task_stats"]
        for left, right in itertools.combinations(range(len(envs)), 2):
            distance = signature_distance(stats[left]["center"], stats[right]["center"], "cosine")
            score = distance / max(stats[left]["radius"] + stats[right]["radius"], 1e-12)
            pairs.append(
                {
                    "stream": stream_name,
                    "left_task": left + 1,
                    "right_task": right + 1,
                    "same_maze": envs[left] == envs[right],
                    "distance": distance,
                    "normalized_score": score,
                    "accepted_as_recurrence": score <= DEFAULTS["gamma"],
                }
            )
    same = [row["normalized_score"] for row in pairs if row["same_maze"]]
    different = [row["normalized_score"] for row in pairs if not row["same_maze"]]
    false_negative = sum(score > DEFAULTS["gamma"] for score in same) / max(1, len(same))
    false_positive = sum(score <= DEFAULTS["gamma"] for score in different) / max(1, len(different))
    return {
        "scope": "all occurrence pairs; score-separation diagnostic, not sequential online error rates",
        "gamma": DEFAULTS["gamma"],
        "same_maze_scores": percentile_summary(same),
        "different_maze_scores": percentile_summary(different),
        "false_negative_rate": float(false_negative),
        "false_positive_rate": float(false_positive),
        "same_maze_coverage": float(1.0 - false_negative),
        "accepted_pair_fraction": float(
            np.mean([row["accepted_as_recurrence"] for row in pairs])
        ),
        "pairs": pairs,
    }


def prototype_audit(
    default_results: dict[str, tuple[Any, ...]], *, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = []
    age_rows = []
    for stream_name, (envs, occurrences, grid, _) in default_results.items():
        for strategy in ("first", "running", "medoid", "multi"):
            result = route_self_normalized(
                envs,
                occurrences,
                grid,
                seed=seed,
                subsamples=DEFAULTS["subsamples"],
                fraction=DEFAULTS["subset_fraction"],
                quantile=DEFAULTS["radius_quantile"],
                gamma=DEFAULTS["gamma"],
                strategy=strategy,
            )
            reused = [
                decision for decision in result["decisions"] if not decision["created_new"]
            ]
            age_rows.extend(
                {
                    "stream": stream_name,
                    "strategy": strategy,
                    "task": decision["task"],
                    "env": decision["env"],
                    "prototype_age": decision["prototype_age"],
                    "normalized_score": decision["normalized_score"],
                    "created_new": decision["created_new"],
                    "expected_new": decision["expected_new"],
                    "route_correct": decision["route_correct"],
                    "routing_error": not decision["route_correct"],
                }
                for decision in result["decisions"]
            )
            rows.append(
                {
                    "stream": stream_name,
                    "strategy": strategy,
                    **{key: result[key] for key in (
                        "exact_partition",
                        "pairwise_f1",
                        "adjusted_rand_index",
                        "normalized_mutual_information",
                        "false_merge_count",
                        "false_split_count",
                        "copy_count",
                    )},
                    "mean_reuse_prototype_age": (
                        float(np.mean([item["prototype_age"] for item in reused]))
                        if reused
                        else None
                    ),
                }
            )
    return rows, age_rows


def hellinger(left: np.ndarray, right: np.ndarray) -> float:
    left = left / max(float(left.sum()), 1e-12)
    right = right / max(float(right.sum()), 1e-12)
    return float(np.linalg.norm(np.sqrt(left) - np.sqrt(right)) / math.sqrt(2.0))


def mmd_distance(left: np.ndarray, right: np.ndarray) -> float:
    pooled = np.concatenate([left, right], axis=0)
    pairwise = np.linalg.norm(pooled[:, None, :] - pooled[None, :, :], axis=-1)
    positive = pairwise[pairwise > 0.0]
    bandwidth = float(np.median(positive)) if positive.size else 1.0
    bandwidth = max(bandwidth, 1e-8)

    def kernel(first: np.ndarray, second: np.ndarray) -> np.ndarray:
        squared = np.sum((first[:, None, :] - second[None, :, :]) ** 2, axis=-1)
        return np.exp(-squared / (2.0 * bandwidth**2))

    value = kernel(left, left).mean() + kernel(right, right).mean() - 2.0 * kernel(left, right).mean()
    return float(max(value, 0.0))


def comparator_distance(left: dict[str, Any], right: dict[str, Any], metric: str) -> float:
    if metric == "cosine":
        return signature_distance(left["center"], right["center"], "cosine")
    if metric == "js":
        return signature_distance(left["center"], right["center"], "js")
    if metric == "hellinger":
        return hellinger(left["center"], right["center"])
    if metric == "mmd":
        return mmd_distance(left["episode_matrix"], right["episode_matrix"])
    raise ValueError(metric)


def best_same_threshold(rows: Sequence[tuple[bool, float]]) -> float:
    distances = np.unique([distance for _, distance in rows])
    candidates = np.concatenate(
        [[distances[0] - 1e-12], (distances[:-1] + distances[1:]) / 2.0, [distances[-1] + 1e-12]]
    )
    best_threshold = float(candidates[0])
    best_score = -1.0
    for threshold in candidates:
        tp = fp = fn = 0
        for same, distance in rows:
            predicted = distance <= threshold
            tp += int(same and predicted)
            fp += int(not same and predicted)
            fn += int(same and not predicted)
        denominator = 2 * tp + fp + fn
        score = 0.0 if denominator == 0 else 2 * tp / denominator
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold


def raw_route(
    envs: Sequence[str], task_values: Sequence[dict[str, Any]], metric: str, threshold: float
) -> dict[str, Any]:
    modules: list[dict[str, Any]] = []
    route = []
    runtimes = []
    for env, task in zip(envs, task_values):
        start = time.perf_counter_ns()
        distances = [comparator_distance(task, module, metric) for module in modules]
        runtimes.append((time.perf_counter_ns() - start) / 1e6)
        if not distances or min(distances) > threshold:
            route.append(len(modules))
            modules.append(task)
        else:
            route.append(int(np.argmin(distances)))
    return {
        **pairwise_metrics(envs, route),
        "route": route,
        "comparison_latency_ms": percentile_summary(runtimes[1:]),
    }


def comparator_audit(default_results: dict[str, tuple[Any, ...]]) -> list[dict[str, Any]]:
    task_values = {
        stream_name: result[3]["task_stats"]
        for stream_name, result in default_results.items()
    }
    rows = []
    for metric in ("cosine", "js", "hellinger", "mmd"):
        pair_rows: dict[str, list[tuple[bool, float]]] = {}
        for stream_name, (envs, _, _, _) in default_results.items():
            pair_rows[stream_name] = [
                (
                    envs[left] == envs[right],
                    comparator_distance(
                        task_values[stream_name][left], task_values[stream_name][right], metric
                    ),
                )
                for left, right in itertools.combinations(range(len(envs)), 2)
            ]
        for target_stream, (envs, _, _, _) in default_results.items():
            calibration = [
                row
                for stream_name, stream_rows in pair_rows.items()
                if stream_name != target_stream
                for row in stream_rows
            ]
            threshold = best_same_threshold(calibration)
            result = raw_route(envs, task_values[target_stream], metric, threshold)
            rows.append(
                {
                    "target_stream": target_stream,
                    "metric": metric,
                    "selection_protocol": "leave-one-stream-out pairwise same-maze F1",
                    "threshold": threshold,
                    **{key: result[key] for key in (
                        "exact_partition",
                        "pairwise_f1",
                        "adjusted_rand_index",
                        "normalized_mutual_information",
                        "false_merge_count",
                        "false_split_count",
                        "copy_count",
                    )},
                    "comparison_latency_ms": result["comparison_latency_ms"],
                }
            )
    return rows


def boundary_latency(default_results: dict[str, tuple[Any, ...]]) -> dict[str, Any]:
    signature_times = []
    comparison_times = []
    for _, (_, _, _, result) in default_results.items():
        signature_times.extend(
            decision["signature_radius_ms"] for decision in result["decisions"]
        )
        comparison_times.extend(
            decision["comparison_ms"] for decision in result["decisions"]
        )
    return {
        "scope": "in-memory episode positions; excludes episode file I/O",
        "signature_and_radius_ms": percentile_summary(signature_times),
        "prototype_comparison_ms": percentile_summary(comparison_times),
        "total_boundary_ms": percentile_summary(
            [left + right for left, right in zip(signature_times, comparison_times)]
        ),
    }


def main():
    parser = arguments(__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--order-permutations", type=int, default=100)
    args = parser.parse_args()
    root, output_dir = paths(args)
    cache = EpisodeCache(root)
    torch.set_num_threads(1)
    print("clipping audit")
    clipping = {
        stream_name: clipping_audit(
            cache,
            stream_name,
            episode_budget=DEFAULTS["episode_budget"],
            seed=args.seed,
            bins=DEFAULTS["grid_bins"],
        )
        for stream_name in STREAMS
    }

    print("order audit")
    order = {
        stream_name: order_audit(
            cache,
            stream_name,
            episode_budget=DEFAULTS["episode_budget"],
            seed=args.seed,
            permutations=args.order_permutations,
        )
        for stream_name in STREAMS
    }

    print("crossed support")
    same_support = [
        row
        for stream_idx, stream_name in enumerate(STREAMS)
        for row in same_maze_support_audit(
            cache,
            stream_name,
            episode_budget=STRESS_EPISODE_BUDGET,
            seed=args.seed + 1009 * stream_idx,
        )
    ]
    matched_support = [
        row
        for stream_idx, stream_name in enumerate(STREAMS)
        for row in different_maze_matched_occupancy_audit(
            cache,
            stream_name,
            episode_budget=STRESS_EPISODE_BUDGET,
            seed=args.seed + 2003 * stream_idx,
        )
    ]
    coordinate = [
        row
        for stream_idx, stream_name in enumerate(STREAMS)
        for row in coordinate_stress_audit(
            cache,
            stream_name,
            episode_budget=STRESS_EPISODE_BUDGET,
            seed=args.seed + 3001 * stream_idx,
        )
    ]

    print("self-normalized sensitivity")
    sensitivity = sensitivity_audit(cache, seed=args.seed)

    print("default routing, radius, prototypes, comparators")
    default_results = {
        stream_name: default_stream_stats(
            cache, stream_name, seed=args.seed, episode_budget=None
        )
        for stream_name in STREAMS
    }
    comparator_results = {
        stream_name: default_stream_stats(
            cache,
            stream_name,
            seed=args.seed,
            episode_budget=STRESS_EPISODE_BUDGET,
        )
        for stream_name in STREAMS
    }
    radius = radius_calibration(default_results)
    prototypes, prototype_age = prototype_audit(default_results, seed=args.seed)
    comparators = comparator_audit(comparator_results)

    print("latency")
    latency = boundary_latency(default_results)
    import platform
    latency.update(machine=platform.machine(), processor=platform.processor(), numpy_version=np.__version__, warmup=0,
                   torch_threads=torch.get_num_threads())
    results = {
        "protocol": {
            "seed": args.seed,
            "streams": list(STREAMS),
            "defaults": DEFAULTS,
            "stress_episode_budget": STRESS_EPISODE_BUDGET,
            "order_permutations": args.order_permutations,
            "episode_split": {
                "formal_audits": "all episodes deterministically shuffled and split by maze occurrence count",
                "support_and_coordinate_stress": "deterministic disjoint chunks with equal K=25",
            },
            "distance": "cosine for Self-Normalized OccRoute",
            "radius_interpretation": "repeated-subsampling heuristic within-task scale",
            "label_usage": "maze labels are used only for offline metrics and LOSO comparator calibration",
            "method_changes": "none; prototype variants are routing-only diagnostics",
        },
        "clipping_audit": clipping,
        "order_audit": order,
        "same_maze_support": same_support,
        "different_maze_matched_occupancy_support": matched_support,
        "coordinate_stress": coordinate,
        "sensitivity": sensitivity,
        "radius_calibration": radius,
        "prototype_audit": prototypes,
        "prototype_age": prototype_age,
        "comparator_audit": comparators,
        "comparator_protocol": {
            "episode_budget": STRESS_EPISODE_BUDGET,
            "occurrence_overlap": "none within each stream",
            "selection": "leave-one-stream-out pairwise same-maze F1",
            "grid": "each target/calibration stream uses its own first-task grid; thresholds transfer across streams",
        },
        "default_routes": {
            stream_name: {
                key: value
                for key, value in result[3].items()
                if key != "task_stats"
            }
            for stream_name, result in default_results.items()
        },
        "latency": latency,
    }
    (output_dir / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
