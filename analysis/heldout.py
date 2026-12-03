#!/usr/bin/env python3
"""在独立轨迹上评估导航路由签名的 maze-recurrence 识别能力。"""

from __future__ import annotations

from typing import Any

import numpy as np

from offbench.algorithms.continual.routing import OccupancyGrid, signature_distance, task_signature
from .io import database
from .streams import STREAMS

SIGNALS = ("occupancy", "action", "latent", "goal")


def _episode_array(episode: dict[str, Any], key: str) -> np.ndarray:
    array = np.asarray(episode[key])
    return array.reshape(-1, array.shape[-1]) if array.ndim >= 2 else array.reshape(-1)


def _positions(episodes: list[dict[str, Any]]) -> list[np.ndarray]:
    return [_episode_array(episode, "observation/pos").reshape(-1, 3) for episode in episodes]


def _moments(episodes: list[dict[str, Any]], key: str) -> np.ndarray:
    values = np.concatenate([_episode_array(episode, key) for episode in episodes], axis=0)
    values = values.reshape(values.shape[0], -1).astype(np.float64)
    return np.concatenate([values.mean(axis=0), values.std(axis=0)])


def signature(episodes: list[dict[str, Any]], signal: str, grid: OccupancyGrid) -> np.ndarray:
    if signal == "occupancy":
        return task_signature(_positions(episodes), grid, kind="occupancy")
    if signal == "latent":
        return _moments(episodes, "observation/obs")
    if signal == "goal":
        return _moments(episodes, "observation/goal")
    if signal != "action":
        raise ValueError(f"Unsupported signal: {signal}")

    stats = []
    action_keys = sorted(key for key in episodes[0] if key.startswith("action/"))
    for key in action_keys:
        values = np.concatenate([_episode_array(episode, key).reshape(-1) for episode in episodes])
        if key.endswith("rotation"):
            rotation = np.stack([np.sin(values), np.cos(values)], axis=-1)
            stats.extend([rotation.mean(axis=0), rotation.std(axis=0)])
        else:
            stats.extend([np.asarray([values.mean()]), np.asarray([values.std()])])
    return np.concatenate(stats).astype(np.float64)


def _load_splits(root, env: str, seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    db = database(root, env)
    episode_ids = np.asarray(sorted(db.get_ids()), dtype=object)
    if len(episode_ids) < 4:
        raise ValueError(f"{env} has too few episodes for a held-out split")
    rng = np.random.default_rng(seed)
    rng.shuffle(episode_ids)
    support_end = len(episode_ids) // 2
    calibration_end = support_end + len(episode_ids) // 4

    def load(ids: np.ndarray) -> list[dict[str, Any]]:
        return [db[(str(episode_id), None)] for episode_id in ids]

    return load(episode_ids[:support_end]), load(episode_ids[support_end:calibration_end]), load(episode_ids[calibration_end:])


def _auc(labels: np.ndarray, scores: np.ndarray) -> float:
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    sorted_scores = scores[order]
    start = 0
    while start < len(scores):
        end = start + 1
        while end < len(scores) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = (start + end + 1) / 2.0
        start = end
    return float((ranks[labels == 1].sum() - positives * (positives + 1) / 2.0) / (positives * negatives))


def _average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    positives = int(labels.sum())
    if positives == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    sorted_labels = labels[order]
    precision = np.cumsum(sorted_labels) / np.arange(1, len(sorted_labels) + 1)
    return float(precision[sorted_labels == 1].sum() / positives)


def _f1(labels: np.ndarray, predictions: np.ndarray) -> float:
    true_positive = int(np.logical_and(labels == 1, predictions == 1).sum())
    false_positive = int(np.logical_and(labels == 0, predictions == 1).sum())
    false_negative = int(np.logical_and(labels == 1, predictions == 0).sum())
    denominator = 2 * true_positive + false_positive + false_negative
    return 0.0 if denominator == 0 else float(2 * true_positive / denominator)


def _best_threshold(distances: np.ndarray, different_labels: np.ndarray) -> tuple[float, float]:
    unique = np.unique(distances)
    candidates = np.concatenate(
        [[unique[0] - 1e-12], (unique[:-1] + unique[1:]) / 2.0, [unique[-1] + 1e-12]]
    )
    scores = [_f1(different_labels, distances >= threshold) for threshold in candidates]
    best_idx = int(np.argmax(scores))
    return float(candidates[best_idx]), float(scores[best_idx])


def _pair_metrics(
    prototypes: dict[str, np.ndarray],
    queries: dict[str, list[np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[float]]:
    labels, distances, retrieval, margins = [], [], [], []
    prototype_envs = list(prototypes)
    for env, signatures in queries.items():
        for query in signatures:
            per_env = np.asarray([signature_distance(query, prototypes[candidate], "cosine") for candidate in prototype_envs])
            same_idx = prototype_envs.index(env)
            same_distance = float(per_env[same_idx])
            wrong_distance = float(np.min(np.delete(per_env, same_idx)))
            retrieval.append(int(prototype_envs[int(np.argmin(per_env))] == env))
            margins.append(wrong_distance - same_distance)
            for candidate, distance in zip(prototype_envs, per_env):
                labels.append(int(candidate == env))
                distances.append(float(distance))
    return np.asarray(labels), np.asarray(distances), np.asarray(retrieval), margins


def _stream_route_metrics(
    task_envs: list[str],
    prototypes: dict[str, np.ndarray],
    test_episodes: dict[str, list[dict[str, Any]]],
    signal: str,
    grid: OccupancyGrid,
    threshold: float,
) -> dict[str, Any]:
    seen: dict[str, np.ndarray] = {}
    novelty_labels, novelty_predictions, route_correct = [], [], []
    decisions = []
    for task_idx, env in enumerate(task_envs):
        query = signature(test_episodes[env], signal, grid)
        expected_new = env not in seen
        if not seen:
            predicted_new, predicted_env, best_distance = True, None, None
        else:
            candidates = {candidate: signature_distance(query, proto, "cosine") for candidate, proto in seen.items()}
            predicted_env = min(candidates, key=lambda candidate: candidates[candidate])
            best_distance = float(candidates[predicted_env])
            predicted_new = best_distance >= threshold
        if expected_new:
            seen[env] = prototypes[env]
        novelty_labels.append(int(expected_new))
        novelty_predictions.append(int(predicted_new))
        route_correct.append(int(predicted_new == expected_new and (predicted_new or predicted_env == env)))
        decisions.append({
            "task": task_idx + 1,
            "env": env,
            "expected_new": expected_new,
            "predicted_new": predicted_new,
            "predicted_env": predicted_env,
            "best_distance": best_distance,
        })
    labels = np.asarray(novelty_labels)
    predictions = np.asarray(novelty_predictions)
    return {
        "novelty_f1": _f1(labels, predictions),
        "route_accuracy": float(np.mean(route_correct)),
        "decisions": decisions,
    }


def evaluate_stream(root, stream_name: str, seed: int, grid_bins: int) -> dict[str, Any]:
    task_envs = [str(task_cfg.episodes_db_cfg.env) for task_cfg in STREAMS[stream_name]]
    unique_envs = list(dict.fromkeys(task_envs))
    splits = {env: _load_splits(root, env, seed) for env in unique_envs}
    support = {env: values[0] for env, values in splits.items()}
    calibration = {env: values[1] for env, values in splits.items()}
    test = {env: values[2] for env, values in splits.items()}
    grid = OccupancyGrid.from_positions(_positions(support[task_envs[0]]), bins=grid_bins)

    signal_results = {}
    for signal_name in SIGNALS:
        prototypes = {env: signature(episodes, signal_name, grid) for env, episodes in support.items()}
        test_episode_queries = {
            env: [signature([episode], signal_name, grid) for episode in episodes]
            for env, episodes in test.items()
        }
        episode_labels, episode_distances, episode_retrieval, episode_margins = _pair_metrics(
            prototypes, test_episode_queries
        )
        calibration_batch_queries = {
            env: [signature(episodes, signal_name, grid)] for env, episodes in calibration.items()
        }
        test_batch_queries = {
            env: [signature(episodes, signal_name, grid)] for env, episodes in test.items()
        }
        calibration_labels, calibration_distances, _, _ = _pair_metrics(prototypes, calibration_batch_queries)
        threshold, calibration_f1 = _best_threshold(calibration_distances, 1 - calibration_labels)
        batch_labels, batch_distances, batch_retrieval, batch_margins = _pair_metrics(prototypes, test_batch_queries)
        stream_metrics = _stream_route_metrics(task_envs, prototypes, test, signal_name, grid, threshold)
        signal_results[signal_name] = {
            "signature_dim": int(prototypes[unique_envs[0]].size),
            "episode_level": {
                "pair_same_maze_auroc": _auc(episode_labels, -episode_distances),
                "pair_same_maze_auprc": _average_precision(episode_labels, -episode_distances),
                "nearest_prototype_accuracy": float(episode_retrieval.mean()),
                "mean_retrieval_margin": float(np.mean(episode_margins)),
            },
            "task_batch": {
                "pair_same_maze_auroc": _auc(batch_labels, -batch_distances),
                "pair_same_maze_auprc": _average_precision(batch_labels, -batch_distances),
                "nearest_prototype_accuracy": float(batch_retrieval.mean()),
                "mean_retrieval_margin": float(np.mean(batch_margins)),
                "calibrated_distance_threshold": threshold,
                "calibration_different_maze_f1": calibration_f1,
                **stream_metrics,
            },
        }
    return {
        "stream": stream_name,
        "task_envs": task_envs,
        "unique_envs": unique_envs,
        "episodes_per_unique_env": {
            env: {"support": len(support[env]), "calibration": len(calibration[env]), "test": len(test[env])}
            for env in unique_envs
        },
        "grid": {"bins": grid.bins, "axes": list(grid.axes), "lo": grid.lo.tolist(), "hi": grid.hi.tolist()},
        "signals": signal_results,
    }


