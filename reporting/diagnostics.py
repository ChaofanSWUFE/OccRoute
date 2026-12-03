"""从训练阶段模型计算模块级误差以及无损打包诊断。"""

from pathlib import Path
import json
import time
import platform
import numpy as np
import torch
from offbench.core.data import Frame
from offbench.utils.imports import instantiate_class
from offbench.algorithms.continual.hbc.samplers.her_sampler import HBC_HER_Sampler
from offbench.algorithms.continual.hbc.policies.utils import (
    godot_goal_simpletown as ENV,
)
from .capacity import STREAMS, GodotGoalEpisodesDB, tensor_payload
from .runs import checkpoint

BATCH_SIZE = 256
SAMPLER_SEED = 12345


def build_eval_batches(stream_cfg):
    """对每个 stream 位置构造一个固定 eval batch（跨 stage 复用）。"""
    batches = []
    task_names = []
    for i, task_cfg in enumerate(stream_cfg):
        task_names.append(str(task_cfg.task_name))
        episodes_db = instantiate_class(task_cfg.episodes_db_cfg)
        sampler = HBC_HER_Sampler(
            episodes_db=episodes_db,
            waysteps=5,
            her_strategy="uniform",
            batch_size=BATCH_SIZE,
            context_size=0,
            padding_size_begin=0,
            padding_size_end=0,
            reward_scale_w=0.0,
            reward_scale_b=-1.0,
            seed=SAMPLER_SEED,
            device="cpu",
        )
        sampler.initialize(verbose=False)
        np.random.seed(SAMPLER_SEED + i)  # 固定 → 该任务 batch 确定，跨 stage 复用
        batch = sampler.sample_batch()
        mask = (~batch["is_padding"]).float()
        mask = (mask / mask.sum(-1, keepdim=True)).unsqueeze(-1)
        batches.append((batch, mask))
    return batches, task_names


@torch.no_grad()
def eval_losses(agent, batch, mask, eval_task_idx):
    """确定性、显式形状、可解释单位的高/低层误差（避免 NLL 无界与采样/广播歧义）：
    高层: waypoint_l1（位置单位 L1）, selection_err（选择错误率 [0,1]）
    低层: move_err（4 个移动标志错误计数 [0,4]）, rot_err（朝向角误差，弧度 [0,π]）
    """
    agent.set_eval_mode(task_idx=eval_task_idx, stochastic=False)
    pol = agent._policy
    outs = pol._forward(batch, agent._generator)

    pos = batch["observation/pos"].reshape(-1, ENV.GOAL_SIZE)
    low_goal = batch["low_goal"].reshape(-1, ENV.GOAL_SIZE)
    high_goal = batch["high_goal"].reshape(-1, ENV.GOAL_SIZE)

    # 高层 waypoint 回归（target = low_goal - pos，与 compute_loss 一致）
    wp_pred = outs["waypoint_mean"].reshape(-1, ENV.GOAL_SIZE)
    wp_l1 = (wp_pred - (low_goal - pos)).abs().sum(-1).mean().item()

    # 高层 selection（target = 距离 high_goal 是否 > MIN_DISTANCE）
    sel_prob = outs["waypoint_selection_probs"].reshape(-1)
    sel_tgt = (torch.norm(pos - high_goal, dim=-1) > ENV.MIN_DISTANCE).float()
    sel_err = ((sel_prob > 0.5).float() - sel_tgt).abs().mean().item()

    # 低层动作
    low_mean = outs["low_mean"].reshape(-1, ENV.ACTION_SIZE)
    move_pred = (low_mean[:, :4].sigmoid() > 0.5).float()
    move_tgt = torch.stack(
        [
            batch["action/move_right"].reshape(-1),
            batch["action/move_left"].reshape(-1),
            batch["action/move_forwards"].reshape(-1),
            batch["action/move_backwards"].reshape(-1),
        ],
        dim=-1,
    ).float()
    move_err = (move_pred - move_tgt).abs().sum(-1).mean().item()  # [0,4]

    cos = low_mean[:, 6:7].tanh().reshape(-1)
    sin = low_mean[:, 7:8].tanh().reshape(-1)
    ang_pred = torch.atan2(sin, cos)
    ang_tgt = batch["action/rotation"].reshape(-1)
    d = ang_pred - ang_tgt
    ang_err = torch.atan2(d.sin(), d.cos()).abs().mean().item()  # 环绕角差 [0,π]

    return {
        "waypoint_l1": wp_l1,
        "selection_err": sel_err,
        "move_err": move_err,
        "rot_err": ang_err,
    }


def mask_tensors(value, path):
    if isinstance(value, torch.Tensor):
        yield path, value
    elif isinstance(value, dict):
        for key, child in value.items():
            yield from mask_tensors(child, f"{path}/{key}")
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            yield from mask_tensors(child, f"{path}/{index}")


def selected_masks(policy):
    for copy_id, copy_state in enumerate(policy._copies):
        for group, value in (
            ("per_task", copy_state.per_task_masks),
            ("consolidated", copy_state.consolidated_masks),
        ):
            for path, tensor in mask_tensors(value, f"copy{copy_id}/{group}"):
                yield group, path, tensor
        for level, model in (
            ("high", copy_state.high_mlp),
            ("low", copy_state.low_mlp),
        ):
            for module_name, module in model.named_modules():
                for name in (
                    "active_weight_mask",
                    "active_bias_mask",
                    "occupied_weight_mask",
                    "occupied_bias_mask",
                    "weight_mask",
                    "bias_mask",
                ):
                    tensor = getattr(module, name, None)
                    if isinstance(tensor, torch.Tensor):
                        yield (
                            "runtime",
                            f"copy{copy_id}/{level}/{module_name}/{name}",
                            tensor,
                        )


def measure(run, destination):
    manifest = json.loads((run / "run_manifest.json").read_text())
    agent, checkpoint_path = checkpoint(run, manifest)
    leaves = list(selected_masks(agent._policy))
    assert leaves
    packed, metadata = {}, []
    for index, (group, path, tensor) in enumerate(leaves):
        array = tensor.detach().cpu().numpy()
        assert np.all((array == 0) | (array == 1)), path
        key = f"mask_{index}"
        packed[key] = np.packbits(array.reshape(-1).astype(np.uint8), bitorder="little")
        metadata.append(
            dict(
                key=key,
                group=group,
                path=path,
                shape=list(array.shape),
                dtype=str(array.dtype),
                elements=array.size,
                original_array_bytes=array.nbytes,
                packed_bytes=packed[key].nbytes,
            )
        )
    packed["metadata_utf8"] = np.frombuffer(
        json.dumps(metadata, ensure_ascii=False).encode("utf-8"), dtype=np.uint8
    )
    with destination.open("xb") as handle:
        np.savez(handle, **packed)
    with np.load(destination, allow_pickle=False) as archive:
        recovered_metadata = json.loads(archive["metadata_utf8"].tobytes())
        assert recovered_metadata == metadata
        for record, (_, path, tensor) in zip(recovered_metadata, leaves):
            flat = np.unpackbits(
                archive[record["key"]], count=record["elements"], bitorder="little"
            )
            restored = flat.reshape(record["shape"]).astype(record["dtype"])
            assert torch.equal(torch.from_numpy(restored), tensor.detach().cpu()), path
    groups = {}
    for group in ("per_task", "consolidated", "runtime"):
        records = [r for r in metadata if r["group"] == group]
        tensors = [t for g, _, t in leaves if g == group]
        unique_bytes, _, _ = tensor_payload(tensors)
        original = sum(r["original_array_bytes"] for r in records)
        encoded = sum(r["packed_bytes"] for r in records)
        groups[group] = dict(
            arrays=len(records),
            elements=sum(r["elements"] for r in records),
            original_array_bytes=original,
            original_unique_storage_bytes=unique_bytes,
            packed_payload_bytes=encoded,
            array_payload_reduction=original / encoded if encoded else None,
        )
    result = dict(
        run=str(run),
        checkpoint=str(checkpoint_path),
        tasks=int(manifest["extra"]["num_tasks"]),
        seed=manifest["cfg"]["seed"],
        copies=len(agent._policy._copies),
        groups=groups,
        packed_archive=str(destination),
        actual_archive_bytes=destination.stat().st_size,
        metadata_utf8_bytes=packed["metadata_utf8"].nbytes,
        verified_binary_tensors=len(leaves),
        restored_all_values_shapes_dtypes=True,
        unique_all_mask_storage_bytes=tensor_payload([t for _, _, t in leaves])[0],
    )
    print(f"完成 {destination.name}：{len(leaves)}个二值张量逐项恢复一致", flush=True)
    return result


def interference(runs):
    tasks = STREAMS["simpletown_topological_1"]
    batches, _ = build_eval_batches(tasks)
    methods = {}
    for method, run in runs.items():
        manifest = json.loads((run / "run_manifest.json").read_text())
        if (
            manifest["cfg"]["stream_name"] != "simpletown_topological_1"
            or manifest["cfg"]["seed"] != 100
        ):
            raise ValueError("Interference uses ST1, training seed 100")
        diag, final = [], []
        for i in range(len(tasks)):
            agent = checkpoint(run, manifest, i + 1)[0].to("cpu")
            # 按原分析的阶段和任务顺序调用，保留模型内部随机生成器消耗顺序。
            stage = [eval_losses(agent, *batches[j], j) for j in range(i + 1)]
            diag.append(stage[-1])
            final = stage
        methods[method] = {}
        for k in diag[0]:
            d = np.array([round(x[k], 4) for x in diag])
            f = np.array([round(x[k], 4) for x in final])
            methods[method][k] = dict(
                diagonal=d.tolist(),
                final=f.tolist(),
                **{
                    "mean_change_" + str(length): float(np.mean((f - d)[:length]))
                    for length in (6, 7, 8)
                },
            )
    return methods


def inference_time(run, warmup=50, repeats=500):
    manifest = json.loads((run / "run_manifest.json").read_text())
    cfg = manifest["cfg"]
    agent, _ = checkpoint(run, manifest)
    agent.to("cpu")
    i = manifest["extra"]["num_tasks"] - 1
    agent.set_eval_mode(task_idx=i, stochastic=False)
    db = GodotGoalEpisodesDB(
        env=str(STREAMS[cfg["stream_name"]][i].episodes_db_cfg.env)
    )
    ep = db[(sorted(db.get_ids())[0], None)]
    frame = Frame.from_dict({k: v[:, 0] for k, v in ep.items()})
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for _ in range(warmup):
            agent.act(frame)
        ms = []
        for _ in range(repeats):
            start = time.perf_counter_ns()
            agent.act(frame)
            ms.append((time.perf_counter_ns() - start) / 1e6)
    finally:
        torch.set_num_threads(threads)
    cpuinfo = Path("/proc/cpuinfo")
    model = (
        next(
            (
                x.split(":", 1)[1].strip()
                for x in cpuinfo.read_text().splitlines()
                if x.startswith("model name")
            ),
            platform.processor(),
        )
        if cpuinfo.exists()
        else platform.processor()
    )
    return dict(
        cpu=model,
        torch=str(torch.__version__),
        torch_threads=1,
        batch_size=1,
        warmup=warmup,
        repeats=repeats,
        median_ms=float(np.median(ms)),
        p95_ms=float(np.percentile(ms, 95)),
        samples_ms=ms,
    )
