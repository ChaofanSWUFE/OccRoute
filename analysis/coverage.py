#!/usr/bin/env python3
"""AV2 解耦诊断：多划分签名判别力，以及步数与空间覆盖敏感性。"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from .heldout import (
    SIGNALS,
    STREAMS,
    _load_splits,
    _pair_metrics,
    _positions,
    evaluate_stream,
    signature,
)
from offbench.algorithms.continual.routing import OccupancyGrid

from .io import arguments, paths

SPLIT_SEEDS = (0, 1, 2, 3, 4)
STEP_BUDGETS = (16, 32, 64, 128, 256, None)
SAMPLERS = ("prefix", "uniform")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _mean_sd(values: list[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    return float(array.mean()), float(array.std(ddof=1)) if len(array) > 1 else 0.0


def identity_diagnostics(root) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    raw = []
    summary = []
    for stream_name in ("amazeville_topological_2", "amazeville_topological_1", "simpletown_topological_1"):
        for split_seed in SPLIT_SEEDS:
            result = evaluate_stream(root, stream_name, split_seed, grid_bins=12)
            raw.append(result)
            for signal_name in SIGNALS:
                for level in ("episode_level", "task_batch"):
                    metrics = result["signals"][signal_name][level]
                    summary.append({
                        "stream": stream_name,
                        "split_seed": split_seed,
                        "signal": signal_name,
                        "level": level,
                        "auroc": metrics["pair_same_maze_auroc"],
                        "auprc": metrics["pair_same_maze_auprc"],
                        "margin": metrics["mean_retrieval_margin"],
                        "nearest_accuracy": metrics["nearest_prototype_accuracy"],
                    })
            print(f"完成签名判别力：{stream_name} split={split_seed}", flush=True)
    aggregates = []
    keys = sorted({(r["stream"], r["signal"], r["level"]) for r in summary})
    for stream_name, signal_name, level in keys:
        selected = [r for r in summary if (r["stream"], r["signal"], r["level"]) == (stream_name, signal_name, level)]
        row: dict[str, Any] = {"stream": stream_name, "signal": signal_name, "level": level, "n_splits": len(selected)}
        for metric in ("auroc", "auprc", "margin", "nearest_accuracy"):
            mean, sd = _mean_sd([float(r[metric]) for r in selected])
            row[f"{metric}_mean"] = mean
            row[f"{metric}_sd"] = sd
        aggregates.append(row)
    payload = {
        "protocol": {
            "split_seeds": list(SPLIT_SEEDS),
            "split": "per-maze 50% support / 25% calibration / 25% test",
            "primary_metrics": ["task_batch pair_same_maze_auroc", "task_batch mean_retrieval_margin"],
            "interpretation": "descriptor identity content only; not a self-normalized gate or policy-success comparison",
        },
        "per_split": raw,
        "aggregate": aggregates,
    }
    return payload, summary


def _truncate_episode(episode: dict[str, Any], steps: int | None, sampler: str) -> dict[str, Any]:
    if steps is None:
        return episode
    length = len(np.asarray(episode["observation/pos"]).reshape(-1, 3))
    if sampler == "prefix":
        indices = np.arange(min(steps, length))
    elif sampler == "uniform":
        indices = np.linspace(0, length - 1, num=min(steps, length), dtype=np.int64)
    else:
        raise ValueError(sampler)
    truncated = {}
    for key, value in episode.items():
        array = np.asarray(value)
        time_axes = [axis for axis, size in enumerate(array.shape) if size == length]
        truncated[key] = np.take(array, indices, axis=time_axes[0]) if time_axes else value
    return truncated


def _coverage(episodes: list[dict[str, Any]], full_episodes: list[dict[str, Any]], grid: OccupancyGrid) -> dict[str, float | int]:
    def cells(items: list[dict[str, Any]]) -> set[int]:
        values = set()
        for item in items:
            positions = np.asarray(item["observation/pos"]).reshape(-1, 3)
            values.update(int(v) for v in np.unique(grid._cell_index(positions)))
        return values

    observed = cells(episodes)
    reference = cells(full_episodes)
    return {
        "occupied_cells": len(observed),
        "reference_cells": len(reference),
        "full_support_recall": len(observed & reference) / max(len(reference), 1),
        "grid_fraction": len(observed) / grid.dim,
    }


def sensitivity_diagnostics(root) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    stream_name = "amazeville_topological_2"
    task_envs = [str(task.episodes_db_cfg.env) for task in STREAMS[stream_name]]
    unique_envs = list(dict.fromkeys(task_envs))
    rows = []
    for split_seed in SPLIT_SEEDS:
        splits = {env: _load_splits(root, env, split_seed) for env in unique_envs}
        support = {env: values[0] for env, values in splits.items()}
        test = {env: values[2] for env, values in splits.items()}
        grid = OccupancyGrid.from_positions(_positions(support[task_envs[0]]), bins=12)
        for sampler in SAMPLERS:
            for steps in STEP_BUDGETS:
                sampled_support = {env: [_truncate_episode(ep, steps, sampler) for ep in episodes] for env, episodes in support.items()}
                sampled_test = {env: [_truncate_episode(ep, steps, sampler) for ep in episodes] for env, episodes in test.items()}
                support_coverage = _coverage(
                    [ep for episodes in sampled_support.values() for ep in episodes],
                    [ep for episodes in support.values() for ep in episodes], grid,
                )
                test_coverage = _coverage(
                    [ep for episodes in sampled_test.values() for ep in episodes],
                    [ep for episodes in test.values() for ep in episodes], grid,
                )
                actual_steps = [len(_positions([ep])[0]) for episodes in sampled_test.values() for ep in episodes]
                for signal_name in ("occupancy", "action", "latent"):
                    prototypes = {env: signature(episodes, signal_name, grid) for env, episodes in sampled_support.items()}
                    queries = {env: [signature(episodes, signal_name, grid)] for env, episodes in sampled_test.items()}
                    labels, distances, retrieval, margins = _pair_metrics(prototypes, queries)
                    from .heldout import _auc, _average_precision
                    rows.append({
                        "stream": stream_name,
                        "split_seed": split_seed,
                        "sampler": sampler,
                        "step_budget": "full" if steps is None else steps,
                        "signal": signal_name,
                        "actual_steps_mean": float(np.mean(actual_steps)),
                        "actual_steps_min": int(np.min(actual_steps)),
                        "actual_steps_max": int(np.max(actual_steps)),
                        "support_full_support_recall": support_coverage["full_support_recall"],
                        "support_grid_fraction": support_coverage["grid_fraction"],
                        "test_full_support_recall": test_coverage["full_support_recall"],
                        "test_grid_fraction": test_coverage["grid_fraction"],
                        "auroc": _auc(labels, -distances),
                        "auprc": _average_precision(labels, -distances),
                        "margin": float(np.mean(margins)),
                        "nearest_accuracy": float(retrieval.mean()),
                    })
                print(f"完成覆盖敏感性：split={split_seed} sampler={sampler} steps={steps or 'full'}", flush=True)
    aggregates = []
    keys = sorted({(r["sampler"], str(r["step_budget"]), r["signal"]) for r in rows})
    for sampler, steps, signal_name in keys:
        selected = [r for r in rows if (r["sampler"], str(r["step_budget"]), r["signal"]) == (sampler, steps, signal_name)]
        row: dict[str, Any] = {"sampler": sampler, "step_budget": selected[0]["step_budget"], "signal": signal_name, "n_splits": len(selected)}
        for metric in ("actual_steps_mean", "support_full_support_recall", "support_grid_fraction", "test_full_support_recall", "test_grid_fraction", "auroc", "auprc", "margin", "nearest_accuracy"):
            mean, sd = _mean_sd([float(r[metric]) for r in selected])
            row[f"{metric}_mean"] = mean
            row[f"{metric}_sd"] = sd
        aggregates.append(row)
    return {
        "protocol": {
            "stream": stream_name,
            "split_seeds": list(SPLIT_SEEDS),
            "step_budgets": ["full" if value is None else value for value in STEP_BUDGETS],
            "samplers": list(SAMPLERS),
            "grid": "12x12, fitted once from full support episodes of the first task per split",
            "coverage": "union of occupied cells relative to the same untruncated episodes",
        },
        "aggregate": aggregates,
    }, rows


def main() -> None:
    parser = arguments(__doc__)
    parser.add_argument("--block", choices=("all", "identity", "sensitivity"), default="all")
    args = parser.parse_args()
    root, OUT = paths(args)
    if args.block in ("all", "identity"):
        payload, rows = identity_diagnostics(root)
        (OUT / "identity_multisplit.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        _write_csv(OUT / "identity_per_split.csv", rows)
        _write_csv(OUT / "identity_aggregate.csv", payload["aggregate"])
    if args.block in ("all", "sensitivity"):
        payload, rows = sensitivity_diagnostics(root)
        (OUT / "trajectory_coverage.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        _write_csv(OUT / "trajectory_coverage_per_split.csv", rows)
        _write_csv(OUT / "trajectory_coverage_aggregate.csv", payload["aggregate"])
    print(f"结果目录：{OUT}", flush=True)


if __name__ == "__main__":
    main()
