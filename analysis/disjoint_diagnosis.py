#!/usr/bin/env python3
"""用任务内 bootstrap 半径评估无标签、自归一化的复现路由。"""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Any

import numpy as np

from . import heldout
from .io import arguments, database, paths
from reporting.partition import pairwise_metrics
from offbench.algorithms.continual.routing import OccupancyGrid, signature_distance


SIGNALS = ("occupancy", "action", "latent")
def signature_with_radius(
    episodes: list[dict[str, Any]],
    signal: str,
    grid: OccupancyGrid,
    rng: np.random.Generator,
    bootstraps: int,
    fraction: float,
    quantile: float,
) -> tuple[np.ndarray, float, list[float]]:
    if not 0.0 < fraction < 1.0:
        raise ValueError("bootstrap_fraction must be in (0, 1)")
    if not 0.0 < quantile <= 1.0:
        raise ValueError("radius_quantile must be in (0, 1]")
    if bootstraps <= 0:
        raise ValueError("bootstraps must be positive")

    center = heldout.signature(episodes, signal, grid)
    sample_size = max(2, min(len(episodes), int(round(len(episodes) * fraction))))
    distances = []
    for _ in range(bootstraps):
        indices = rng.choice(len(episodes), size=sample_size, replace=False)
        sample = [episodes[int(index)] for index in indices]
        sample_signature = heldout.signature(sample, signal, grid)
        distances.append(signature_distance(sample_signature, center, "cosine"))
    radius = float(np.quantile(np.asarray(distances), quantile))
    return center, radius, distances


def load_occurrence_splits(root, env: str, count: int, seed: int) -> list[list[dict[str, Any]]]:
    db = database(root, env)
    episode_ids = np.asarray(sorted(db.get_ids()), dtype=object)
    if len(episode_ids) < 2 * count:
        raise ValueError(f"{env} has too few episodes for {count} disjoint occurrences")
    rng = np.random.default_rng(seed)
    rng.shuffle(episode_ids)
    id_splits = np.array_split(episode_ids, count)
    return [
        [db[(str(episode_id), None)] for episode_id in ids]
        for ids in id_splits
    ]


def evaluate_signal(
    task_envs: list[str],
    occurrence_splits: dict[str, list[list[dict[str, Any]]]],
    signal: str,
    grid: OccupancyGrid,
    seed: int,
    bootstraps: int,
    fraction: float,
    quantile: float,
    gamma: float,
) -> dict[str, Any]:
    modules: list[dict[str, Any]] = []
    occurrence_idx: dict[str, int] = defaultdict(int)
    decisions = []
    correct = []

    for task_idx, env in enumerate(task_envs):
        split_idx = occurrence_idx[env]
        occurrence_idx[env] += 1
        episodes = occurrence_splits[env][split_idx]
        rng = np.random.default_rng(seed + 1009 * task_idx + 7919 * SIGNALS.index(signal))
        center, radius, bootstrap_distances = signature_with_radius(
            episodes,
            signal,
            grid,
            rng,
            bootstraps,
            fraction,
            quantile,
        )

        expected_new = not any(module["env"] == env for module in modules)
        if not modules:
            best_idx = None
            best_distance = None
            best_score = None
            predicted_new = True
        else:
            distances = np.asarray(
                [signature_distance(center, module["center"], "cosine") for module in modules]
            )
            denominators = np.asarray([max(radius + module["radius"], 1e-12) for module in modules])
            scores = distances / denominators
            best_idx = int(np.argmin(scores))
            best_distance = float(distances[best_idx])
            best_score = float(scores[best_idx])
            predicted_new = best_score > gamma

        if predicted_new:
            selected_idx = len(modules)
            modules.append({"env": env, "center": center, "radius": radius})
        else:
            assert best_idx is not None
            selected_idx = int(best_idx)

        selected_env = modules[selected_idx]["env"]
        route_correct = predicted_new == expected_new and (predicted_new or selected_env == env)
        correct.append(int(route_correct))
        decisions.append(
            {
                "task": task_idx + 1,
                "env": env,
                "split": f"occurrence_{split_idx + 1}",
                "expected_new": expected_new,
                "predicted_new": predicted_new,
                "selected_module": selected_idx,
                "selected_env": selected_env,
                "distance": best_distance,
                "normalized_score": best_score,
                "query_radius": radius,
                "bootstrap_distance_mean": float(np.mean(bootstrap_distances)),
            }
        )

    return {
        "copy_count": len(modules),
        "route_accuracy": float(np.mean(correct)),
        "route": [decision["selected_module"] for decision in decisions],
        "decisions": decisions,
    }


def evaluate_stream(
    root,
    stream_name: str,
    seed: int,
    grid_bins: int,
    bootstraps: int,
    fraction: float,
    quantile: float,
    gamma: float,
) -> dict[str, Any]:
    task_envs = [str(task_cfg.episodes_db_cfg.env) for task_cfg in heldout.STREAMS[stream_name]]
    unique_envs = list(dict.fromkeys(task_envs))
    occurrence_splits = {
        env: load_occurrence_splits(root, env, task_envs.count(env), seed)
        for env in unique_envs
    }
    first_occurrence = occurrence_splits[task_envs[0]][0]
    grid = OccupancyGrid.from_positions(heldout._positions(first_occurrence), bins=grid_bins)

    return {
        "stream": stream_name,
        "task_envs": task_envs,
        "split_usage": {
            env: [f"occurrence_{index + 1}" for index in range(task_envs.count(env))]
            for env in unique_envs
        },
        "signals": {
            signal: evaluate_signal(
                task_envs,
                occurrence_splits,
                signal,
                grid,
                seed,
                bootstraps,
                fraction,
                quantile,
                gamma,
            )
            for signal in SIGNALS
        },
    }


def main():
    parser = arguments(__doc__)
    args = parser.parse_args()
    root, out = paths(args)
    rows = []
    for stream in heldout.STREAMS:
        for seed in range(5):
            for gamma in (1.5, 2.0):
                result = evaluate_stream(root, stream, seed, 12, 32, 0.5, 0.95, gamma)
                for signal, row in result['signals'].items():
                    rows.append(dict(stream=stream, seed=seed, gamma=gamma, signal=signal, **row,
                                     partition=pairwise_metrics(result['task_envs'], row['route'])))
    (out/'results.json').write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
