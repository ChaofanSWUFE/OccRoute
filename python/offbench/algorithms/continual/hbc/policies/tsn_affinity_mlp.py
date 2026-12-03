import math

import numpy as np
import torch

from offbench.algorithms.continual.routing import RouteDecision
from offbench.core.data import Frame
from .tsn_core_mlp import MLP as TSNCore


def sample_routing_memory(sampler, seed, n_samples=256):
    state = np.random.get_state()
    batch_size = sampler._batch_size
    try:
        np.random.seed(seed % (2 ** 32))
        sampler._batch_size = n_samples
        batch = sampler.sample_batch()
    finally:
        sampler._batch_size = batch_size
        np.random.set_state(state)
    keys = ("observation/obs", "observation/pos", "high_goal", "low_goal", "is_padding")
    return {k: v.detach().cpu().clone() for k, v in batch.items()
            if k in keys or k.startswith("action/")}


def source_policy_outputs(policy, batch):
    """复用部署推理分支，避免把示范 waypoint 交给源 low 策略。"""
    batch_size, time_size = batch["is_padding"].shape
    frame = Frame(
        observation={"obs": batch["observation/obs"].flatten(0, 1),
                     "pos": batch["observation/pos"].flatten(0, 1),
                     "goal": batch["high_goal"].flatten(0, 1)},
        action={}, reward=None, done=None, truncated=None, timestep=None,
    )
    return {key: value.reshape(batch_size, time_size, -1)
            for key, value in policy._forward(frame, generator=None).items()}


@torch.no_grad()
def source_statistics(policy, source_task, memory, variance_floor=1e-6,
                      action_conditioning="teacher_forced"):
    if source_task not in policy._task_to_copy:
        raise ValueError("source task must already be trained, never use unseen-task fallback")
    if policy._normalized_features:
        raise ValueError("本适配只支持当前未做输入归一化的 HBC 配置")
    if action_conditioning not in ("teacher_forced", "source_policy"):
        raise ValueError("未知的动作亲和力条件化方式")
    policy.set_eval_mode(task_idx=source_task, stochastic=False)
    batch = {k: v.to(policy._device) for k, v in memory.items()}
    mask = (~batch["is_padding"]).float()
    if torch.any(mask.sum(-1) == 0):
        raise ValueError("routing memory contains an all-padding sample")
    mask = (mask / mask.sum(-1, keepdim=True)).unsqueeze(-1)
    hidden = []
    handle = policy._high_mlp.layers[0].register_forward_hook(
        lambda _module, _inputs, output: hidden.append(output.detach())
    )
    try:
        outs = (source_policy_outputs(policy, batch) if action_conditioning == "source_policy"
                else policy._forward(batch, generator=None))
    finally:
        handle.remove()
    losses = policy._env_module().compute_loss(outs, batch, mask)
    latents = hidden[0].reshape(*batch["is_padding"].shape, -1)[~batch["is_padding"].bool()].double()
    stats = {"mean": latents.mean(0).cpu(),
             "var": latents.var(0, unbiased=False).clamp_min(variance_floor).cpu()}
    return float(losses["A1(Main)_low_policy_loss"].item()), stats


def symmetric_gaussian_kl(lhs, rhs):
    left = torch.distributions.Normal(lhs["mean"], lhs["var"].sqrt())
    right = torch.distributions.Normal(rhs["mean"], rhs["var"].sqrt())
    return float((.5 * (torch.distributions.kl_divergence(left, right)
                        + torch.distributions.kl_divergence(right, left))).sum().item())


class MLP(TSNCore):
    """原动作损失与高斯 KL 判据的 HBC 适配，不是原 DT 模型复现。"""

    def __init__(self, *args, affinity_mode, affinity_threshold, affinity_samples=256,
                 affinity_variance_floor=1e-6, affinity_copy_budget=None,
                 affinity_action_conditioning="teacher_forced", **kwargs):
        kwargs["use_occ_routing"] = False
        super().__init__(*args, **kwargs)
        if affinity_mode not in ("action", "latent"):
            raise ValueError("affinity_mode must be action or latent")
        if affinity_action_conditioning not in ("teacher_forced", "source_policy"):
            raise ValueError("未知的动作亲和力条件化方式")
        if not math.isfinite(affinity_threshold):
            raise ValueError("affinity_threshold must be finite and calibrated separately per criterion")
        if affinity_samples < 2 or affinity_variance_floor <= 0:
            raise ValueError("invalid routing sample count or variance floor")
        if affinity_copy_budget is not None and int(affinity_copy_budget) <= 0:
            raise ValueError("affinity_copy_budget must be positive when provided")
        if self._tsn_mode != "high" or not self._freeze_non_mask_params_after_first:
            raise ValueError("本适配固定使用受保护 high mask 和冻结的 high 非掩码参数")
        if self._normalized_features:
            raise ValueError("本适配固定使用当前无输入归一化的配置")
        self._affinity_mode = affinity_mode
        self._affinity_action_conditioning = affinity_action_conditioning
        self._affinity_threshold = float(affinity_threshold)
        self._affinity_samples = int(affinity_samples)
        self._affinity_variance_floor = float(affinity_variance_floor)
        self._affinity_copy_budget = None if affinity_copy_budget is None else int(affinity_copy_budget)
        self._affinity_memories = {}
        self._affinity_stats = {}
        self._affinity_decisions = []

    @torch.no_grad()
    def prepare_for_task(self, sampler):
        task_idx = int(self._task_idx)
        if task_idx in self._affinity_memories:
            self._activate_copies(*self._task_copy_ids(task_idx, prepared=True))
            self._prepare_training_state()
            return
        env = self._task_env_name(sampler)
        routing_seed = self._stable_seed((self._seed, task_idx, env, "tsn-affinity-memory"))
        memory = sample_routing_memory(sampler, routing_seed, self._affinity_samples)
        scores = {}
        for source in sorted(self._task_to_copy):
            action_loss, stats = source_statistics(
                self, source, memory, self._affinity_variance_floor,
                action_conditioning=(self._affinity_action_conditioning
                                     if self._affinity_mode == "action" else "teacher_forced"),
            )
            scores[source] = (action_loss if self._affinity_mode == "action"
                              else symmetric_gaussian_kl(stats, self._affinity_stats[source]))
        self._task_idx = task_idx
        if not all(math.isfinite(score) for score in scores.values()):
            raise ValueError("non-finite affinity score")
        best_source = min(scores, key=scores.get) if scores else None
        best_score = scores[best_source] if best_source is not None else None
        created = best_source is None or best_score > self._affinity_threshold
        requested_new = created
        capacity_fallback = False
        if created and self._affinity_copy_budget is not None and len(self._copies) >= self._affinity_copy_budget:
            if best_source is None:
                raise RuntimeError("affinity capacity reached before a source policy exists")
            created = False
            capacity_fallback = True
        copy_id = (0 if not self._task_to_copy else len(self._copies)) if created else self._task_to_copy[best_source]
        self._ensure_copy_exists(copy_id)
        self._prepared_task_to_copy[task_idx] = copy_id
        self._prepared_task_to_high_copy[task_idx] = copy_id
        self._prepared_task_to_low_copy[task_idx] = copy_id
        self._affinity_memories[task_idx] = memory
        self._activate_copies(copy_id, copy_id)
        self._prepare_training_state()
        self._route_decision = RouteDecision(
            task_idx=task_idx, reuse_module_id=copy_id, created_new=created,
            best_match_task=best_source, best_distance=float("inf") if best_score is None else best_score,
            all_distances=scores,
        )
        record = dict(task_idx=task_idx, task_env=env, criterion=self._affinity_mode,
                      action_conditioning=self._affinity_action_conditioning,
                      threshold=self._affinity_threshold, source_scores=scores,
                      best_source=best_source, best_score=best_score,
                      created_new=created, copy_id=copy_id, routing_samples=self._affinity_samples,
                      affinity_copy_budget=self._affinity_copy_budget,
                      requested_new=requested_new, capacity_fallback=capacity_fallback)
        self._affinity_decisions.append(record)
        self._route_decisions.append(dict(record, routing_signal=f"affinity_{self._affinity_mode}",
                                          reuse_module_id=copy_id, high_copy_id=copy_id, low_copy_id=copy_id,
                                          best_distance=best_score, best_match_task=best_source, occ_route_level="both"))

    @torch.no_grad()
    def complete_task(self):
        super().complete_task()
        task_idx = int(self._task_idx)
        if task_idx not in self._affinity_stats:
            _, stats = source_statistics(self, task_idx, self._affinity_memories[task_idx],
                                         self._affinity_variance_floor)
            self._affinity_stats[task_idx] = stats

    def current_mask_stats(self):
        stats = super().current_mask_stats()
        stats["affinity_routing_bytes"] = float(sum(
            value.numel() * value.element_size()
            for memory in self._affinity_memories.values() for value in memory.values()
        ) + sum(value.numel() * value.element_size()
                for stat in self._affinity_stats.values() for value in stat.values()))
        return stats
