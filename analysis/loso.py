#!/usr/bin/env python3
"""目标流隔离的 OccRoute 阈值迁移、equal-K scaling 与自然全量互斥诊断。"""

from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from .descriptor import json_safe, sampler_for, signature_policy
from reporting.partition import pairwise_metrics
from .io import arguments, database, paths
from .splits import selections
from .streams import STREAMS, stream_envs
from offbench.algorithms.continual.hbc.policies.tsn_core_mlp import MLP
from offbench.algorithms.continual.routing import ReplayFreeRouter
SEEDS = (100, 200, 300)
FIT_SEEDS = (100, 200)
VALIDATION_SEED = 300
BUDGETS = (4, 8, 16, 25, 33)
GAMMAS = np.geomspace(0.1, 10.0, 16).tolist()
TAUS = np.geomspace(1e-4, 1.0, 16).tolist()
RULES = {"selfnorm": GAMMAS, "fixed": TAUS}
DEFAULTS = (("selfnorm", 2.0), ("fixed", 0.15))


def _protocols() -> list[str]:
    return [f"equal_k{budget}" for budget in BUDGETS] + ["natural_all"]


def _natural_ids(stream: str, seed: int, envs: list[str], available: dict[str, list[str]]) -> list[list[str]]:
    counts = Counter(envs)
    splits = {}
    for env, count in counts.items():
        ids = np.asarray(available[env], dtype=object)
        rng_seed = MLP._stable_seed((seed, stream, env, "aaai-natural-disjoint-v2"))
        np.random.default_rng(rng_seed).shuffle(ids)
        splits[env] = [part.tolist() for part in np.array_split(ids, count)]
    seen = Counter()
    result = []
    for env in envs:
        result.append(splits[env][seen[env]])
        seen[env] += 1
    return result


def prepare(root, protocols):
    rows = []
    for stream in STREAMS:
        envs = stream_envs(stream)
        available = {e: sorted(database(root, e).get_ids()) for e in set(envs)}
        for seed in SEEDS:
            extended = selections(root, stream, seed, nested=True)
            for protocol in protocols:
                common = dict(stream=stream, seed=seed, protocol=protocol, envs=envs)
                if protocol == "natural_all":
                    rows.append(dict(**common, episode_ids=_natural_ids(stream, seed, envs, available)))
                else:
                    maximum = extended["episode_budget"]
                    budget = maximum if protocol == "equal_max" else int(protocol.removeprefix("equal_k"))
                    k = min(maximum, budget)
                    rows.append(dict(**common, requested_budget=budget, actual_budget=k,
                                     episode_ids=[t["episode_ids"][:k] for t in extended["tasks"]]))
    return dict(selections=rows, protocols=protocols)


def _novelty_balanced_accuracy(envs: list[str], decisions: list[Any]) -> float:
    truth = np.asarray([env not in envs[:index] for index, env in enumerate(envs)], dtype=bool)
    predictions = np.asarray([decision.created_new for decision in decisions], dtype=bool)
    true_positive = np.logical_and(truth, predictions).sum()
    false_negative = np.logical_and(truth, ~predictions).sum()
    true_negative = np.logical_and(~truth, ~predictions).sum()
    false_positive = np.logical_and(~truth, predictions).sum()
    recall_new = true_positive / max(true_positive + false_negative, 1)
    recall_reuse = true_negative / max(true_negative + false_positive, 1)
    return float((recall_new + recall_reuse) / 2)


def _route(envs: list[str], centers: list[np.ndarray], radii: list[float], rule: str, threshold: float) -> dict[str, Any]:
    router = ReplayFreeRouter(threshold=threshold, metric="cosine")
    for task_idx, (center, radius) in enumerate(zip(centers, radii)):
        if rule == "selfnorm":
            router.commit_self_normalized(task_idx, center, radius, gamma=threshold)
        else:
            router.commit(task_idx, center)
    route = [decision.reuse_module_id for decision in router.decisions]
    return {
        "route": route,
        "novelty_balanced_accuracy": _novelty_balanced_accuracy(envs, router.decisions),
        **pairwise_metrics(envs, route),
        "decisions": [asdict(decision) for decision in router.decisions],
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    flat = []
    for row in rows:
        item = {key: value for key, value in row.items() if key not in ("route", "decisions")}
        if "route" in row:
            item["route"] = "-".join(map(str, row["route"]))
        flat.append(item)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)


def run(root, OUT, protocols, targets) -> None:
    destination = OUT / "results.json"
    if destination.exists():
        raise FileExistsError(destination)
    plan = prepare(root, protocols)
    (OUT / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    computed = {}
    signatures = []
    for stream in STREAMS:
        rows = [row for row in plan["selections"] if row["stream"] == stream]
        positions = {}
        for env in dict.fromkeys(rows[0]["envs"]):
            db = database(root, env)
            positions[env] = {
                episode_id: np.asarray(db[(episode_id, None)]["observation/pos"]).reshape(-1, 3)
                for episode_id in sorted(db.get_ids())
            }
        for row in rows:
            policy = signature_policy(row["seed"], "episode")
            centers, radii = [], []
            for task_idx, (env, ids) in enumerate(zip(row["envs"], row["episode_ids"])):
                center, radius = policy._signal_signature_with_radius(sampler_for(positions[env], ids), task_idx, env)
                centers.append(center)
                radii.append(radius)
            key = (stream, row["seed"], row["protocol"])
            computed[key] = (row["envs"], centers, radii)
            signatures.append({
                "stream": stream, "seed": row["seed"], "protocol": row["protocol"],
                "requested_budget": row.get("requested_budget"), "actual_budget": row.get("actual_budget"),
                "radii": radii, "centers": [center.tolist() for center in centers],
                "grid": {"axes": policy._occ_grid.axes, "lo": policy._occ_grid.lo.tolist(), "hi": policy._occ_grid.hi.tolist()},
            })
        print(f"完成签名计算：{stream}", flush=True)

    thresholds = []
    dev_candidate_rows = []
    target_rows = []
    dev_selected_rows = []
    for target in targets:
        development = [stream for stream in STREAMS if stream != target]
        for protocol in plan["protocols"]:
            for rule, candidates in RULES.items():
                candidate_scores = []
                for threshold in candidates:
                    fit_scores = []
                    for stream in development:
                        for seed in FIT_SEEDS:
                            envs, centers, radii = computed[(stream, seed, protocol)]
                            score = _route(envs, centers, radii, rule, threshold)["novelty_balanced_accuracy"]
                            fit_scores.append(score)
                            dev_candidate_rows.append({"target": target, "protocol": protocol, "rule": rule, "threshold": threshold, "development_stream": stream, "fit_seed": seed, "novelty_balanced_accuracy": score})
                    candidate_scores.append(float(np.mean(fit_scores)))
                best_index = int(np.argmax(candidate_scores))
                best_threshold = float(candidates[best_index])
                validation_scores = []
                for stream in development:
                    envs, centers, radii = computed[(stream, VALIDATION_SEED, protocol)]
                    result = _route(envs, centers, radii, rule, best_threshold)
                    validation_scores.append(result["novelty_balanced_accuracy"])
                    dev_selected_rows.append({"target": target, "development_stream": stream, "seed": VALIDATION_SEED, "protocol": protocol, "rule": rule, "working_point": "tuned", "threshold": best_threshold, **result})
                thresholds.append({
                    "target": target, "development_streams": development, "protocol": protocol, "rule": rule,
                    "threshold": best_threshold, "candidate_index": best_index, "candidate_count": len(candidates),
                    "at_candidate_boundary": best_index in (0, len(candidates) - 1),
                    "fit_macro_balanced_accuracy": candidate_scores[best_index],
                    "validation_macro_balanced_accuracy": float(np.mean(validation_scores)),
                })
                for seed in SEEDS:
                    envs, centers, radii = computed[(target, seed, protocol)]
                    target_rows.append({"target": target, "seed": seed, "protocol": protocol, "rule": rule, "working_point": "tuned", "threshold": best_threshold, **_route(envs, centers, radii, rule, best_threshold)})
            for rule, threshold in DEFAULTS:
                for seed in SEEDS:
                    envs, centers, radii = computed[(target, seed, protocol)]
                    target_rows.append({"target": target, "seed": seed, "protocol": protocol, "rule": rule, "working_point": "default", "threshold": threshold, **_route(envs, centers, radii, rule, threshold)})
        print(f"完成目标隔离调参与评价：{target}", flush=True)

    def aggregate(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> list[dict[str, Any]]:
        output = []
        groups = sorted({tuple(row[key] for key in keys) for row in rows})
        for group in groups:
            selected = [row for row in rows if tuple(row[key] for key in keys) == group]
            item = dict(zip(keys, group))
            item["n"] = len(selected)
            for metric in ("pairwise_f1", "false_merge_rate", "false_split_rate", "novelty_balanced_accuracy", "copy_count"):
                values = np.asarray([row[metric] for row in selected], dtype=np.float64)
                item[f"{metric}_mean"] = float(values.mean())
                item[f"{metric}_sd"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            item["exact_count"] = sum(bool(row["exact_partition"]) for row in selected)
            output.append(item)
        return output

    payload = {
        "plan": "plan.json",
        "target_per_seed": target_rows,
        "thresholds": thresholds,
        "target_aggregate": aggregate(target_rows, ("target", "protocol", "rule", "working_point")),
        "development_validation_aggregate": aggregate(dev_selected_rows, ("target", "protocol", "rule")),
    }
    destination.write_text(json.dumps(json_safe(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (OUT / "signatures.json").write_text(json.dumps(json_safe(signatures), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _write_csv(OUT / "thresholds.csv", thresholds)
    _write_csv(OUT / "target_per_seed.csv", target_rows)
    _write_csv(OUT / "development_validation_per_stream.csv", dev_selected_rows)
    _write_csv(OUT / "development_fit_candidates.csv", dev_candidate_rows)
    _write_csv(OUT / "target_aggregate.csv", payload["target_aggregate"])
    print(f"结果：{destination}", flush=True)


def main():
    parser = arguments(__doc__)
    parser.add_argument("--protocol", choices=_protocols()+["equal_max"], nargs="+", default=_protocols())
    parser.add_argument("--target", choices=list(STREAMS), nargs="+", default=list(STREAMS))
    args = parser.parse_args()
    root, out = paths(args)
    run(root, out, args.protocol, args.target)


if __name__ == "__main__":
    main()
