"""从本次训练的评测矩阵和阶段检查点提取逐种子记录。"""

import json
import re
from statistics import mean, stdev
import numpy as np
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from .capacity import capacity, STREAMS
from offbench.data.streams import STREAM_NAMES
from .partition import pairwise_metrics


def checkpoint(run, manifest, stage=None):
    cfg = manifest["cfg"]
    stage = stage or manifest["extra"]["num_tasks"]
    path = (
        run
        / f"agents_db_@_T{stage}"
        / f"{cfg['agent_cfg']['agent_id']}___{cfg['algo_cfg']['train_gradient_steps']}.pt"
    )
    return torch.load(path, map_location="cpu", weights_only=False), path


def success_matrix(run, n):
    cells = {}
    for event in sorted((run / "logs").glob("events.out.tfevents.*")):
        reader = EventAccumulator(str(event), size_guidance={"scalars": 0})
        reader.Reload()
        for tag in reader.Tags()["scalars"]:
            m = re.fullmatch(r"EVALUATIONS_T(\d+)/T(\d+)_mean_success", tag)
            if m:
                key = tuple(map(int, m.groups()))
                cells[key] = max(
                    cells.get(key, (-1, 0)),
                    *((e.step, e.value) for e in reader.Scalars(tag)),
                )
    required = {(i, j) for i in range(1, n + 1) for j in range(1, n + 1)}
    if set(cells) != required:
        raise ValueError(
            f"{run}: incomplete/unexpected success matrix ({len(cells)} cells; expected {n} × {n})"
        )
    matrix = np.array(
        [[cells[i, j][1] for j in range(1, n + 1)] for i in range(1, n + 1)]
    )
    if not ((matrix >= 0) & (matrix <= 1)).all():
        raise ValueError(f"{run}: invalid success rate")
    return matrix


def scores(matrix):
    final = matrix[-1]
    return dict(
        final_success=float(final.mean()),
        forgetting=mean(float(matrix[j:, j].max() - v) for j, v in enumerate(final)),
    )


def route_metrics(policy, envs, method):
    # 部分层路由的总映射保存高层编号；低层单独分配时需读取低层映射。
    attr = {"high-only": "_task_to_high_copy", "low-only": "_task_to_low_copy"}.get(
        method, "_task_to_copy"
    )
    mapping = getattr(policy, attr, {})
    if not mapping:
        return {}
    route = [int(mapping[i]) for i in range(len(envs))]
    return dict(route=route, **pairwise_metrics(envs, route))


def record(run, protocol, stream, method, seed):
    manifest = json.loads((run / "run_manifest.json").read_text())
    cfg = manifest["cfg"]
    if cfg["stream_name"] != STREAM_NAMES[stream] or cfg["seed"] != seed:
        raise ValueError(f"{run}: seed or stream differs from requested run")
    envs = [str(t.episodes_db_cfg.env) for t in STREAMS[cfg["stream_name"]]]
    n = len(envs)
    matrix = success_matrix(run, n)
    row = dict(
        protocol=protocol,
        stream=stream,
        method=method,
        seed=seed,
        matrix=matrix.tolist(),
        **scores(matrix),
    )
    stages = []
    for stage in range(1 if stream == "st25" else n, n + 1):
        agent, _ = checkpoint(run, manifest, stage)
        cap = capacity(agent._policy, manifest, method)
        routed = route_metrics(agent._policy, envs[:stage], method)
        if routed and routed["copy_count"] != cap["copy_count"]:
            raise ValueError(f"{run}: route and stored copies disagree")
        stages.append(dict(stage=stage, **(cap | routed)))
    row.update(stages[-1])
    row["stages"] = stages
    return row


def stats(values):
    return dict(mean=mean(values), sample_sd=stdev(values) if len(values) > 1 else None)


def fwt(left, right):
    a, b = np.asarray(left), np.asarray(right)
    if a.shape != b.shape or a.shape != (8, 8):
        raise ValueError("FWT requires paired full eight-task matrices")
    diff = a - b
    return dict(
        diagonal_fwt=float(diff.diagonal().mean()),
        strict_next_gain=float(diff.diagonal(1).mean()),
        strict_next_success=float(a.diagonal(1).mean()),
    )


def protocol(cfg):
    keys = (
        "algorithm",
        "train_gradient_steps",
        "train_seed",
        "eval_seed",
        "eval_every",
        "eval_first",
        "eval_n_episodes",
        "eval_max_episode_steps",
        "eval_gamma",
        "eval_mode_args",
        "eval_reset_args",
        "episode_selection_manifest",
        "episode_selection_stream",
        "train_reset_args",
        "train_mode_args",
    )
    value = {k: cfg["algo_cfg"].get(k) for k in keys}
    value.update(
        seed=cfg["seed"], stream_name=cfg["stream_name"], waysteps=cfg["waysteps"]
    )
    value["sampler_cfg"] = {
        k: v for k, v in cfg["algo_cfg"]["sampler_cfg"].items() if k != "device"
    }
    policy = cfg["agent_cfg"]["policy_cfg"]
    value["architecture_and_optimizer"] = {
        k: v
        for k, v in policy.items()
        if k.startswith(("high_", "low_")) or k in ("grow", "waysteps")
    }
    value["normalized_features"] = policy.get("normalized_features", [])
    return value
