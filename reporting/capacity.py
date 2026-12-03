"""按唯一底层存储核算模型、掩码、路由器和历史回放槽位。"""

from __future__ import annotations
from dataclasses import asdict, is_dataclass
import json
import math
import random
from pathlib import Path
from typing import Any, Iterable
import numpy as np
import torch
from offbench.data.episodes_db.godot_goal import GodotGoalEpisodesDB
from offbench.data.streams.simpletown import SIMPLETOWN_STREAMS
from offbench.data.streams.amazeville import AMAZEVILLE_STREAMS

STREAMS = {**SIMPLETOWN_STREAMS, **AMAZEVILLE_STREAMS}


def tensor_storage_key(tensor: torch.Tensor) -> tuple[str, int, int]:
    storage = tensor.untyped_storage()
    return str(tensor.device), int(storage.data_ptr()), int(storage.nbytes())


def tensor_payload(
    tensors: Iterable[torch.Tensor],
) -> tuple[int, int, set[tuple[str, int, int]]]:
    storages: dict[tuple[str, int, int], int] = {}
    elements = 0
    for tensor in tensors:
        if not isinstance(tensor, torch.Tensor):
            continue
        key = tensor_storage_key(tensor)
        storages.setdefault(key, key[2])
        elements += tensor.numel()
    return sum(storages.values()), elements, set(storages)


def iter_objects(root: Any) -> Iterable[Any]:
    visited: set[int] = set()
    stack = [root]
    while stack:
        current = stack.pop()
        current_id = id(current)
        if current_id in visited:
            continue
        visited.add(current_id)
        yield current
        if isinstance(
            current,
            (torch.Tensor, np.ndarray, str, bytes, int, float, bool, type(None)),
        ):
            continue
        if isinstance(current, dict):
            stack.extend(current.keys())
            stack.extend(current.values())
        elif isinstance(current, (list, tuple, set)):
            stack.extend(current)
        elif is_dataclass(current) and not isinstance(current, type):
            stack.extend(vars(current).values())
        elif hasattr(current, "__dict__"):
            stack.extend(vars(current).values())


def collect_tensors(root: Any) -> list[torch.Tensor]:
    return [obj for obj in iter_objects(root) if isinstance(obj, torch.Tensor)]


def collect_arrays(root: Any) -> list[np.ndarray]:
    return [obj for obj in iter_objects(root) if isinstance(obj, np.ndarray)]


def array_payload(arrays: Iterable[np.ndarray]) -> tuple[int, set[int]]:
    seen: set[int] = set()
    total = 0
    for array in arrays:
        root = array
        while isinstance(root.base, np.ndarray):
            root = root.base
        root_id = id(root)
        if root_id in seen:
            continue
        seen.add(root_id)
        total += int(root.nbytes)
    return total, seen


def jsonable(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(key): jsonable(child) for key, child in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(child) for child in value]
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def json_payload_bytes(value: Any) -> int:
    encoded = json.dumps(
        jsonable(value), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return len(encoded)


def routing_state(policy: Any) -> tuple[list[np.ndarray], dict[str, Any]]:
    arrays = []
    routers = {}
    for name in ("_router", "_high_router", "_low_router"):
        router = getattr(policy, name, None)
        if router is None:
            continue
        arrays.extend(router._module_protos.values())
        routers[name] = {
            "threshold": router.threshold,
            "metric": router.metric,
            "module_radii": getattr(router, "_module_radii", {}),
            "task_to_module": router._task_to_module,
            "next_module_id": router._next_module_id,
            "decisions": router.decisions,
        }
    grid = getattr(policy, "_occ_grid", None)
    if grid is not None:
        arrays.extend([grid.lo, grid.hi])
    metadata_names = (
        "_task_idx",
        "_task_idxs",
        "_current_copy_id",
        "_current_high_copy_id",
        "_current_low_copy_id",
        "_task_to_copy",
        "_prepared_task_to_copy",
        "_task_to_high_copy",
        "_task_to_low_copy",
        "_prepared_task_to_high_copy",
        "_prepared_task_to_low_copy",
        "_oracle_env_to_copy",
        "_oracle_env_to_task",
        "_route_decisions",
    )
    metadata = {
        name: getattr(policy, name) for name in metadata_names if hasattr(policy, name)
    }
    metadata["routers"] = routers
    if grid is not None:
        metadata["grid"] = {"bins": grid.bins, "axes": grid.axes}
    return arrays, metadata


def episode_tensor_payload(episode: dict[str, torch.Tensor]) -> tuple[int, int]:
    byte_count, _, _ = tensor_payload(episode.values())
    frame_count = max(
        (int(tensor.shape[1]) for tensor in episode.values() if tensor.ndim >= 2),
        default=0,
    )
    return byte_count, frame_count


def replay_selection(
    manifest: dict[str, Any],
) -> tuple[list[GodotGoalEpisodesDB], list[list[str]], dict[str, Any]]:
    cfg = manifest["cfg"]
    stream_name = str(cfg["stream_name"])
    task_cfgs = STREAMS[stream_name]
    databases = [
        GodotGoalEpisodesDB(env=str(task_cfg.episodes_db_cfg.env))
        for task_cfg in task_cfgs
    ]
    sampler_cfg = cfg["algo_cfg"]["sampler_cfg"]
    seed = int(sampler_cfg["seed"])
    percentage = float(sampler_cfg.get("percentage_episodes", 1.0))
    n_episodes = int(min(len(database) for database in databases) * percentage)

    random.seed(seed)
    base_selection = [
        random.sample(database.get_ids(), n_episodes) for database in databases
    ]
    classname = str(sampler_cfg["classname"])
    if not classname.endswith("HBC_HER_FixedReplay_Sampler"):
        return (
            databases,
            base_selection,
            {
                "replay_configured_limit": None,
                "dataset_min_episode_count": min(
                    len(database) for database in databases
                ),
            },
        )

    replay_limit = int(sampler_cfg["replay_episodes_per_task"])
    fixed_selection = []
    current_idx = len(databases) - 1
    for task_idx, database in enumerate(databases):
        episode_ids = list(database.get_ids())
        if task_idx == current_idx:
            selected_count = int(len(episode_ids) * percentage)
            selected_count = max(1, min(len(episode_ids), selected_count))
        else:
            selected_count = min(len(episode_ids), replay_limit)
        selected = (
            episode_ids
            if selected_count == len(episode_ids)
            else random.sample(episode_ids, selected_count)
        )
        fixed_selection.append(selected)
    return (
        databases,
        fixed_selection,
        {
            "replay_configured_limit": replay_limit,
            "dataset_min_episode_count": min(len(database) for database in databases),
        },
    )


def account_replay(manifest: dict[str, Any]) -> dict[str, Any]:
    databases, selections, selection_metadata = replay_selection(manifest)
    cache: dict[tuple[str, str], tuple[int, int, int, str]] = {}
    logical_bytes = 0
    logical_file_bytes = 0
    logical_frames = 0
    logical_episodes = 0
    unique_sources: set[str] = set()
    unique_bytes = 0
    unique_file_bytes = 0
    current_bytes = 0
    current_file_bytes = 0
    current_frames = 0
    current_episodes = 0

    for task_idx, (database, episode_ids) in enumerate(zip(databases, selections)):
        is_current = task_idx == len(databases) - 1
        for episode_id in episode_ids:
            cache_key = (database._directory, episode_id)
            if cache_key not in cache:
                episode = database[(episode_id, 0)]
                tensor_bytes, frames = episode_tensor_payload(episode)
                path = Path(database._directory) / f"{episode_id}.pt"
                cache[cache_key] = (
                    tensor_bytes,
                    frames,
                    path.stat().st_size,
                    str(path),
                )
            tensor_bytes, frames, file_bytes, source_path = cache[cache_key]
            if is_current:
                current_bytes += tensor_bytes
                current_file_bytes += file_bytes
                current_frames += frames
                current_episodes += 1
                continue
            logical_bytes += tensor_bytes
            logical_file_bytes += file_bytes
            logical_frames += frames
            logical_episodes += 1
            if source_path not in unique_sources:
                unique_sources.add(source_path)
                unique_bytes += tensor_bytes
                unique_file_bytes += file_bytes

    historical_counts = [len(episode_ids) for episode_ids in selections[:-1]]
    return {
        **selection_metadata,
        "replay_historical_min_episode_count": min(historical_counts),
        "replay_historical_max_episode_count": max(historical_counts),
        "replay_logical_episodes": logical_episodes,
        "replay_logical_frames": logical_frames,
        "replay_logical_tensor_bytes": logical_bytes,
        "replay_logical_file_bytes": logical_file_bytes,
        "replay_unique_source_episodes": len(unique_sources),
        "replay_unique_source_tensor_bytes": unique_bytes,
        "replay_unique_source_file_bytes": unique_file_bytes,
        "current_task_episodes": current_episodes,
        "current_task_frames": current_frames,
        "current_task_tensor_bytes": current_bytes,
        "current_task_file_bytes": current_file_bytes,
    }


def capacity(policy, manifest, method, *, replay=True):
    model, _, model_keys = tensor_payload(
        list(policy.parameters()) + list(policy.buffers())
    )
    copies = getattr(policy, "_copies", [])
    per = (
        tensor_payload(collect_tensors([c.per_task_masks for c in copies]))[2]
        - model_keys
    )
    consol = (
        tensor_payload(collect_tensors([c.consolidated_masks for c in copies]))[2]
        - model_keys
    )
    masks = sum(k[2] for k in per | consol)
    norm = tensor_payload(collect_tensors(getattr(policy, "_normalizers", {})))[0]
    arrays, meta = routing_state(policy)
    arr_bytes, _ = array_payload([*arrays, *collect_arrays(policy)])
    affinity = (
        int(policy.current_mask_stats().get("affinity_routing_bytes", 0))
        if hasattr(policy, "_affinity_decisions")
        else 0
    )
    stored = (
        account_replay(manifest)["replay_logical_tensor_bytes"]
        if replay and method in ("replay", "replay-128")
        else 0
    )
    count = len(copies) or (
        len(policy._task_idxs) if method in ("scratch-n", "pnn") else 1
    )
    return dict(
        copy_count=count,
        policy_copy_bytes=model,
        per_task_mask_bytes=sum(k[2] for k in per),
        consolidated_mask_bytes=sum(k[2] for k in consol),
        canonical_mask_bytes=masks,
        normalizer_bytes=norm,
        array_bytes=arr_bytes,
        router_metadata_bytes=json_payload_bytes(meta),
        prototype_bytes=[
            int(v.nbytes)
            for v in getattr(
                getattr(policy, "_router", None), "_module_protos", {}
            ).values()
        ],
        replay_slot_bytes=stored,
        affinity_bytes=affinity,
        retained_bytes=model
        + masks
        + norm
        + arr_bytes
        + json_payload_bytes(meta)
        + affinity
        + stored,
    )
