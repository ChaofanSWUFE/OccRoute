import hashlib
import numpy as np
import torch

from dataclasses import dataclass
from .utils import godot_goal_amazeville
from .utils import godot_goal_simpletown
from itertools import chain
from offbench.algorithms.continual.dt.tsn_layers import (
    TSNConversionConfig,
    convert_module_inplace,
    iter_tsn_modules,
)
from offbench.algorithms.continual.routing import (
    OccupancyGrid,
    RouteDecision,
    ReplayFreeRouter,
    task_signature,
)
from offbench.core.data import Frame
from offbench.core.policy import Policy
from offbench.utils.imports import get_arguments, get_class, instantiate_class
from offbench.utils.pytorch.models.mlp import ResidualMLP as MLP_CLASS
from offbench.utils.pytorch.utils.normalizer import AVAILABLE_NORMALIZERS, MinMax_Normalizer, Z_Normalizer
from omegaconf import DictConfig
from torch.nn.parameter import Parameter
from torch.optim.lr_scheduler import LRScheduler
from torch.optim.optimizer import Optimizer
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union


@dataclass
class _CopyState:
    high_mlp: MLP_CLASS
    low_mlp: MLP_CLASS
    high_optimizer_mlp: Optional[Optimizer]
    high_scheduler_mlp: Optional[LRScheduler]
    low_optimizer_mlp: Optional[Optimizer]
    low_scheduler_mlp: Optional[LRScheduler]
    per_task_masks: Dict[int, Dict[str, Optional[torch.Tensor]]]
    consolidated_masks: Dict[str, Optional[torch.Tensor]]


class MLP(Policy):

    def __init__(
        self,
        env: str,
        seed: int = None,
        grow: bool = False,
        waysteps: int = 10,
        device: Union[torch.device, str] = "cpu",
        normalizer: str = "z",
        normalized_features: List[str] = [],
        high_dropout: float = 0.1,
        high_init_scaling: float = 0.1,
        high_hidden_sizes: List[int] = [256, 256],
        high_optimizer_cfg: Union[DictConfig, Dict[str, Any]] = {"classname": "torch.optim.Adam", "lr": 3e-4},
        high_scheduler_cfg: Union[DictConfig, Dict[str, Any]] = None,
        low_dropout: float = 0.1,
        low_init_scaling: float = 0.1,
        low_hidden_sizes: List[int] = [256, 256],
        low_optimizer_cfg: Union[DictConfig, Dict[str, Any]] = {"classname": "torch.optim.Adam", "lr": 3e-4},
        low_scheduler_cfg: Union[DictConfig, Dict[str, Any]] = None,
        keep_ratio: float = 0.5,
        keep_ratio_schedule: str = "constant",
        min_keep_ratio: float = 1e-3,
        freeze_non_mask_params_after_first: bool = True,
        tsn_mode: str = "high",
        use_occ_routing: bool = False,
        occ_routing_signal: str = "occupancy",
        occ_route_level: str = "both",
        occ_threshold: float = 0.15,
        use_occ_self_normalized: bool = False,
        occ_aggregation: str = "auto",
        occ_radius_seed_scope: str = "signal",
        occ_self_normalized_gamma: float = 2.0,
        occ_bootstrap_count: int = 32,
        occ_bootstrap_fraction: float = 0.5,
        occ_radius_quantile: float = 0.95,
        occ_grid_bins: int = 12,
        occ_metric: str = "cosine",
        occ_random_dim: int = 144,
        occ_copy_budget: Optional[int] = None,
        occ_random_assignment_seed: int = 0,
        occ_random_total_tasks: int = 8,
    ) -> None:
        super().__init__(seed=seed, device=device)

        self._grow: bool = grow
        self._task_idx: Optional[int] = None
        self._task_idxs: List[int] = []
        self._stochastic: bool = False

        self._normalizer: str = normalizer
        self._normalizers: Dict[str, Union[MinMax_Normalizer, Z_Normalizer]] = {}
        self._normalized_features: List[str] = normalized_features
        assert normalizer in AVAILABLE_NORMALIZERS, f"normalizer must be in {AVAILABLE_NORMALIZERS}"

        self._waysteps: int = waysteps
        self._env_name = env.split("-")[0]

        self._tsn_mode = str(tsn_mode)
        assert self._tsn_mode in ("high", "low", "both"), f"tsn_mode must be 'high', 'low', or 'both', got {self._tsn_mode}"
        self._tsn_prefixes: set[str] = set()
        if self._tsn_mode in ("high", "both"):
            self._tsn_prefixes.add("high")
        if self._tsn_mode in ("low", "both"):
            self._tsn_prefixes.add("low")

        self._mlp_cfg: Dict[str, Any] = {
            "high_dropout": high_dropout,
            "high_init_scaling": high_init_scaling,
            "high_hidden_sizes": high_hidden_sizes,
            "low_dropout": low_dropout,
            "low_init_scaling": low_init_scaling,
            "low_hidden_sizes": low_hidden_sizes,
        }
        self._high_optimizer_cfg = high_optimizer_cfg
        self._high_scheduler_cfg = high_scheduler_cfg
        self._low_optimizer_cfg = low_optimizer_cfg
        self._low_scheduler_cfg = low_scheduler_cfg

        self._base_keep_ratio = float(keep_ratio)
        self._current_keep_ratio = float(keep_ratio)
        self._keep_ratio_schedule = str(keep_ratio_schedule)
        self._min_keep_ratio = float(min_keep_ratio)
        self._freeze_non_mask_params_after_first = bool(freeze_non_mask_params_after_first)

        self._high_mlp: Optional[MLP_CLASS] = None
        self._low_mlp: Optional[MLP_CLASS] = None
        self._high_optimizer_mlp: Optional[Optimizer] = None
        self._high_scheduler_mlp: Optional[LRScheduler] = None
        self._low_optimizer_mlp: Optional[Optimizer] = None
        self._low_scheduler_mlp: Optional[LRScheduler] = None

        self._copies: List[_CopyState] = []
        self._current_copy_id: int = 0
        self._task_to_copy: Dict[int, int] = {}
        self._prepared_task_to_copy: Dict[int, int] = {}
        self._maskable_param_names: set[str] = set()
        self._score_param_names: set[str] = set()

        self._use_occ_routing = bool(use_occ_routing)
        self._occ_routing_signal = str(occ_routing_signal)
        assert self._occ_routing_signal in (
            "occupancy",
            "action",
            "latent",
            "random",
            "random_budget",
            "oracle",
        ), (
            "occ_routing_signal must be one of 'occupancy', "
            "'action', 'latent', 'random', 'random_budget', or 'oracle', got "
            f"{self._occ_routing_signal}"
        )
        self._occ_route_level = str(occ_route_level)
        assert self._occ_route_level in ("both", "high", "low"), (
            f"occ_route_level must be 'both', 'high', or 'low', got {self._occ_route_level}"
        )
        self._occ_threshold = float(occ_threshold)
        self._use_occ_self_normalized = bool(use_occ_self_normalized)
        # auto 在固定阈值下按转移加权，在归一化阈值下按轨迹等权。
        if occ_aggregation not in ("auto", "episode", "transition"):
            raise ValueError("occ_aggregation must be auto, episode, or transition")
        self._occ_aggregation = occ_aggregation
        if occ_radius_seed_scope not in ("signal", "occupancy"):
            raise ValueError("Unknown radius sampling seed scope")
        self._occ_radius_seed_scope = occ_radius_seed_scope
        self._occ_self_normalized_gamma = float(occ_self_normalized_gamma)
        self._occ_bootstrap_count = int(occ_bootstrap_count)
        self._occ_bootstrap_fraction = float(occ_bootstrap_fraction)
        self._occ_radius_quantile = float(occ_radius_quantile)
        if self._occ_self_normalized_gamma <= 0.0:
            raise ValueError("occ_self_normalized_gamma must be positive")
        if self._occ_bootstrap_count <= 0:
            raise ValueError("occ_bootstrap_count must be positive")
        if not 0.0 < self._occ_bootstrap_fraction < 1.0:
            raise ValueError("occ_bootstrap_fraction must be in (0, 1)")
        if not 0.0 < self._occ_radius_quantile <= 1.0:
            raise ValueError("occ_radius_quantile must be in (0, 1]")
        if self._use_occ_self_normalized:
            if self._occ_routing_signal not in ("occupancy", "action", "latent"):
                raise ValueError(
                    "self-normalized routing requires occ_routing_signal to be occupancy, action, or latent"
                )
        self._occ_grid_bins = int(occ_grid_bins)
        self._occ_metric = str(occ_metric)
        self._occ_random_dim = int(occ_random_dim)
        self._occ_copy_budget = None if occ_copy_budget is None else int(occ_copy_budget)
        if self._occ_copy_budget is not None and self._occ_copy_budget <= 0:
            raise ValueError("occ_copy_budget must be positive when provided")
        self._occ_random_assignment_seed = int(occ_random_assignment_seed)
        self._occ_random_total_tasks = int(occ_random_total_tasks)
        if self._occ_random_total_tasks <= 0:
            raise ValueError("occ_random_total_tasks must be positive")
        if self._occ_routing_signal == "random_budget":
            if self._occ_copy_budget is None:
                raise ValueError("random_budget routing requires occ_copy_budget")
            if self._occ_copy_budget > self._occ_random_total_tasks:
                raise ValueError("occ_copy_budget cannot exceed occ_random_total_tasks for random_budget")
        self._occ_grid: Optional[OccupancyGrid] = None
        self._router: Optional[ReplayFreeRouter] = None
        self._route_decision = None
        self._route_decisions: List[Dict[str, Any]] = []
        self._occ_signature_radius: float = 0.0
        self._current_high_copy_id: int = 0
        self._current_low_copy_id: int = 0
        self._task_to_high_copy: Dict[int, int] = {}
        self._task_to_low_copy: Dict[int, int] = {}
        self._prepared_task_to_high_copy: Dict[int, int] = {}
        self._prepared_task_to_low_copy: Dict[int, int] = {}
        self._oracle_env_to_copy: Dict[str, int] = {}
        self._oracle_env_to_task: Dict[str, int] = {}
        self._random_budget_assignment: Optional[List[int]] = None
        self._random_budget_label_to_copy: Dict[int, int] = {}

    def set_normalizers(self, normalize_values, **kwargs) -> "Policy":
        for k in self._normalized_features:
            if self._normalizer == "minmax":
                self._normalizers[k] = MinMax_Normalizer(normalize_values[k]["min"], normalize_values[k]["max"])
            elif self._normalizer == "z":
                self._normalizers[k] = Z_Normalizer(normalize_values[k]["mean"], normalize_values[k]["std"])
        return self

    def _env_module(self):
        if self._env_name == "amazeville":
            return godot_goal_amazeville
        if self._env_name == "simpletown":
            return godot_goal_simpletown
        raise ValueError(f"Unsupported environment : {self._env_name}")

    def _build_mlps(self) -> Tuple[MLP_CLASS, MLP_CLASS]:
        module = self._env_module()
        high_mlp_sizes = [module.OBS_SIZE] + self._mlp_cfg["high_hidden_sizes"] + [2 * module.GOAL_SIZE + 1]
        high_mlp = MLP_CLASS(
            sizes=high_mlp_sizes,
            use_biases=True,
            use_layer_norm=module.USE_LAYER_NORM,
            layer_activation_cfg=module.HIGH_LAYER_ACT_CFG,
            output_activation_cfg=module.HIGH_OUTPUT_ACT_CFG,
            dropout=self._mlp_cfg["high_dropout"],
            init_scaling=self._mlp_cfg["high_init_scaling"],
        )

        low_mlp_sizes = [module.OBS_SIZE] + self._mlp_cfg["low_hidden_sizes"] + [2 * module.ACTION_SIZE]
        low_mlp = MLP_CLASS(
            sizes=low_mlp_sizes,
            use_biases=True,
            use_layer_norm=module.USE_LAYER_NORM,
            layer_activation_cfg=module.LOW_LAYER_ACT_CFG,
            output_activation_cfg=module.LOW_OUTPUT_ACT_CFG,
            dropout=self._mlp_cfg["low_dropout"],
            init_scaling=self._mlp_cfg["low_init_scaling"],
        )

        cfg = TSNConversionConfig(
            keep_ratio=self._base_keep_ratio,
            include_embeddings=False,
            allow_weight_reuse=False,
            skip_module_names=(),
        )
        if "high" in self._tsn_prefixes:
            convert_module_inplace(high_mlp, cfg)
        if "low" in self._tsn_prefixes:
            convert_module_inplace(low_mlp, cfg)
        high_mlp = high_mlp.to(self._device)
        low_mlp = low_mlp.to(self._device)
        self._refresh_name_sets(high_mlp, low_mlp)
        return high_mlp, low_mlp

    def _refresh_name_sets(self, high_mlp: MLP_CLASS, low_mlp: MLP_CLASS) -> None:
        self._maskable_param_names = set()
        self._score_param_names = set()
        for prefix, model in (("high", high_mlp), ("low", low_mlp)):
            for module_name, module in iter_tsn_modules(model):
                full = f"{prefix}.{module_name}"
                self._maskable_param_names.add(f"{full}.weight")
                self._score_param_names.add(f"{full}.score")
                if getattr(module, "bias", None) is not None:
                    self._maskable_param_names.add(f"{full}.bias")
                if getattr(module, "bias_score", None) is not None:
                    self._score_param_names.add(f"{full}.bias_score")

    def _iter_named_models(self):
        if self._high_mlp is not None:
            yield "high", self._high_mlp
        if self._low_mlp is not None:
            yield "low", self._low_mlp

    def _iter_all_tsn_modules(self):
        for prefix, model in self._iter_named_models():
            for module_name, module in iter_tsn_modules(model):
                yield f"{prefix}.{module_name}", module

    def _named_parameters_dict(self) -> Dict[str, Parameter]:
        named: Dict[str, Parameter] = {}
        for prefix, model in self._iter_named_models():
            for name, param in model.named_parameters():
                named[f"{prefix}.{name}"] = param
        return named

    def _named_modules_dict(self) -> Dict[str, torch.nn.Module]:
        named: Dict[str, torch.nn.Module] = {}
        for prefix, model in self._iter_named_models():
            for name, module in model.named_modules():
                key = prefix if name == "" else f"{prefix}.{name}"
                named[key] = module
        return named

    def reset(self, seed: Optional[int] = None, **kwargs) -> "Policy":
        super().reset(seed, **kwargs)
        return self

    def _configure_optimizers(self) -> None:
        assert self._high_mlp is not None and self._low_mlp is not None
        (
            self._high_optimizer_mlp,
            self._high_scheduler_mlp,
            self._low_optimizer_mlp,
            self._low_scheduler_mlp,
        ) = self._configure_optimizers_for_mlps(self._high_mlp, self._low_mlp)

    def _configure_optimizers_for_mlps(
        self,
        high_mlp: MLP_CLASS,
        low_mlp: MLP_CLASS,
    ) -> Tuple[Optimizer, Optional[LRScheduler], Optimizer, Optional[LRScheduler]]:
        high_optimizer_class, high_optimizer_args = get_class(self._high_optimizer_cfg), get_arguments(self._high_optimizer_cfg)
        high_optimizer_mlp = high_optimizer_class(high_mlp.parameters(), **high_optimizer_args)
        high_scheduler_mlp = None
        if self._high_scheduler_cfg is not None:
            high_scheduler_class, high_scheduler_args = get_class(self._high_scheduler_cfg), get_arguments(self._high_scheduler_cfg)
            high_scheduler_mlp = high_scheduler_class(high_optimizer_mlp, **high_scheduler_args)

        low_optimizer_class, low_optimizer_args = get_class(self._low_optimizer_cfg), get_arguments(self._low_optimizer_cfg)
        low_optimizer_mlp = low_optimizer_class(low_mlp.parameters(), **low_optimizer_args)
        low_scheduler_mlp = None
        if self._low_scheduler_cfg is not None:
            low_scheduler_class, low_scheduler_args = get_class(self._low_scheduler_cfg), get_arguments(self._low_scheduler_cfg)
            low_scheduler_mlp = low_scheduler_class(low_optimizer_mlp, **low_scheduler_args)
        return high_optimizer_mlp, high_scheduler_mlp, low_optimizer_mlp, low_scheduler_mlp

    def _make_copy_state(self) -> _CopyState:
        high_mlp, low_mlp = self._build_mlps()
        return _CopyState(
            high_mlp=high_mlp,
            low_mlp=low_mlp,
            high_optimizer_mlp=None,
            high_scheduler_mlp=None,
            low_optimizer_mlp=None,
            low_scheduler_mlp=None,
            per_task_masks={},
            consolidated_masks={},
        )

    def _activate_copy(self, copy_id: int) -> None:
        self._activate_copies(copy_id, copy_id)

    def _activate_copies(self, high_copy_id: int, low_copy_id: int) -> None:
        self._current_high_copy_id = int(high_copy_id)
        self._current_low_copy_id = int(low_copy_id)
        # 高层副本编号用作当前分配的标识。
        self._current_copy_id = self._current_high_copy_id
        high_state = self._copies[self._current_high_copy_id]
        low_state = self._copies[self._current_low_copy_id]
        self._high_mlp = high_state.high_mlp
        self._low_mlp = low_state.low_mlp
        self._high_optimizer_mlp = high_state.high_optimizer_mlp
        self._high_scheduler_mlp = high_state.high_scheduler_mlp
        self._low_optimizer_mlp = low_state.low_optimizer_mlp
        self._low_scheduler_mlp = low_state.low_scheduler_mlp
        self._refresh_name_sets(self._high_mlp, self._low_mlp)

    def _active_state(self) -> _CopyState:
        return self._copies[self._current_copy_id]

    def _state_for_prefix(self, prefix: str) -> _CopyState:
        if prefix == "high":
            return self._copies[self._current_high_copy_id]
        if prefix == "low":
            return self._copies[self._current_low_copy_id]
        raise ValueError(f"Unsupported prefix: {prefix}")

    def _resolve_route_copy_ids(self, routed_copy_id: int) -> Tuple[int, int]:
        routed_copy_id = int(routed_copy_id)
        shared_copy_id = 0
        if self._occ_route_level == "high":
            return routed_copy_id, shared_copy_id
        if self._occ_route_level == "low":
            return shared_copy_id, routed_copy_id
        return routed_copy_id, routed_copy_id

    def _ensure_copy_exists(self, copy_id: int) -> None:
        while len(self._copies) <= int(copy_id):
            self._copies.append(self._make_copy_state())

    @staticmethod
    def _latest_context(array: np.ndarray) -> np.ndarray:
        arr = np.asarray(array)
        if arr.ndim >= 3:
            arr = arr[:, -1, ...]
        if arr.ndim == 1:
            arr = arr[:, np.newaxis]
        return arr.reshape(arr.shape[0], -1).astype(np.float64)

    @staticmethod
    def _stable_seed(parts: Tuple[Any, ...]) -> int:
        raw = "||".join(str(part) for part in parts).encode("utf-8")
        return int.from_bytes(hashlib.sha256(raw).digest()[:8], "little", signed=False)

    def _task_env_name(self, sampler) -> str:
        episodes_db = getattr(sampler, "_episodes_db", None)
        env_name = getattr(episodes_db, "_env", None)
        if env_name is not None:
            return str(env_name)
        return f"task_{int(self._task_idx or 0)}"

    def _action_signature_from_dataset(self, dataset: Dict[str, np.ndarray]) -> np.ndarray:
        stats: List[np.ndarray] = []
        action_keys = sorted(key for key in dataset.keys() if key.startswith("action/"))
        for key in action_keys:
            values = self._latest_context(dataset[key])
            if key.endswith("rotation"):
                angles = values.reshape(-1)
                rot = np.stack([np.sin(angles), np.cos(angles)], axis=-1)
                stats.append(rot.mean(axis=0))
                stats.append(rot.std(axis=0))
                continue
            stats.append(values.mean(axis=0))
            stats.append(values.std(axis=0))
        if not stats:
            raise ValueError("Action routing requested, but sampler dataset has no action/* keys")
        return np.concatenate([stat.reshape(-1) for stat in stats], axis=0)

    def _action_signature(self, sampler) -> np.ndarray:
        return self._action_signature_from_dataset(sampler._dataset)

    def _latent_signature_from_dataset(self, dataset: Dict[str, np.ndarray]) -> np.ndarray:
        if "observation/obs" not in dataset:
            raise ValueError("Latent routing requested, but sampler dataset has no observation/obs key")
        obs = self._latest_context(dataset["observation/obs"])
        return np.concatenate([obs.mean(axis=0), obs.std(axis=0)], axis=0)

    def _latent_signature(self, sampler) -> np.ndarray:
        return self._latent_signature_from_dataset(sampler._dataset)

    def _random_signature(self, task_idx: int, task_env: str) -> np.ndarray:
        rng = np.random.default_rng(self._stable_seed((self._seed, task_idx, task_env, "random-routing")))
        signature = rng.standard_normal(self._occ_random_dim).astype(np.float64)
        norm = np.linalg.norm(signature)
        if norm > 0:
            signature = signature / norm
        return signature

    def _random_budget_route_decision(self, task_idx: int) -> RouteDecision:
        """生成固定预算且不依赖任务内容的随机 copy 划分。"""
        assert self._occ_copy_budget is not None
        if self._random_budget_assignment is None:
            rng = np.random.default_rng(
                self._stable_seed((self._seed, self._occ_random_assignment_seed, "random-budget-routing"))
            )
            for _ in range(10000):
                assignment = rng.integers(
                    0,
                    self._occ_copy_budget,
                    size=self._occ_random_total_tasks,
                    endpoint=False,
                )
                if len(set(int(copy_id) for copy_id in assignment)) == self._occ_copy_budget:
                    self._random_budget_assignment = [int(copy_id) for copy_id in assignment]
                    break
            if self._random_budget_assignment is None:
                raise RuntimeError("could not sample a surjective random budget assignment")
        if task_idx < 0 or task_idx >= len(self._random_budget_assignment):
            raise ValueError("task_idx is outside occ_random_total_tasks")
        label = int(self._random_budget_assignment[task_idx])
        created_new = label not in self._random_budget_label_to_copy
        if created_new:
            self._random_budget_label_to_copy[label] = len(self._random_budget_label_to_copy)
        copy_id = int(self._random_budget_label_to_copy[label])
        prior_tasks = [
            int(task)
            for task, assigned_copy in self._prepared_task_to_copy.items()
            if int(assigned_copy) == copy_id and int(task) != task_idx
        ]
        return RouteDecision(
            task_idx=task_idx,
            reuse_module_id=copy_id,
            created_new=created_new,
            best_match_task=None if not prior_tasks else min(prior_tasks),
            best_distance=0.0,
            all_distances={},
        )

    def _routing_signature(self, sampler, task_idx: int, task_env: str) -> np.ndarray:
        if self._occ_routing_signal == "occupancy" and self._occ_aggregation == "episode":
            # 与自归一化路径共享中心计算，局部 NumPy RNG 不改变训练随机状态。
            return self._signal_signature_with_radius(sampler, task_idx, task_env)[0]
        pos = np.asarray(sampler._dataset["observation/pos"]).reshape(-1, 3)
        if self._occ_routing_signal == "occupancy":
            if self._occ_grid is None:
                self._occ_grid = OccupancyGrid.from_positions([pos], bins=self._occ_grid_bins)
            return task_signature(
                [pos],
                self._occ_grid,
            )
        if self._occ_routing_signal == "action":
            return self._action_signature(sampler)
        if self._occ_routing_signal == "latent":
            return self._latent_signature(sampler)
        if self._occ_routing_signal == "random":
            return self._random_signature(task_idx, task_env)
        raise ValueError(f"Unsupported routing signal for signature-based router: {self._occ_routing_signal}")

    def _signal_signature_with_radius(
        self,
        sampler,
        task_idx: int,
        task_env: str,
    ) -> Tuple[np.ndarray, float]:
        positions = self._latest_context(sampler._dataset["observation/pos"]).reshape(-1, 3)
        episode_positions: List[np.ndarray] = []
        episode_slices: List[slice] = []
        offset = 0
        for episode_id in sampler._episode_ids:
            length = int(sampler._episodes_lengths[episode_id])
            episode_positions.append(positions[offset:offset + length])
            episode_slices.append(slice(offset, offset + length))
            offset += length
        if offset != len(positions):
            raise ValueError("sampler episode lengths do not match the flattened position dataset")
        if not episode_positions:
            raise ValueError("self-normalized routing requires at least one episode")
        if self._occ_routing_signal == "occupancy":
            if self._occ_grid is None:
                self._occ_grid = OccupancyGrid.from_positions(
                    episode_positions, bins=self._occ_grid_bins
                )

            def signature(indices: np.ndarray) -> np.ndarray:
                assert self._occ_grid is not None
                selected_positions = [episode_positions[int(index)] for index in indices]
                if self._occ_aggregation == "transition":
                    selected_positions = [np.concatenate(selected_positions, axis=0)]
                return task_signature(
                    selected_positions,
                    self._occ_grid,
                    kind="occupancy",
                )
        else:
            def signature(indices: np.ndarray) -> np.ndarray:
                dataset = {
                    key: np.concatenate(
                        [value[episode_slices[int(index)]] for index in indices], axis=0
                    )
                    for key, value in sampler._dataset.items()
                }
                if self._occ_routing_signal == "action":
                    return self._action_signature_from_dataset(dataset)
                return self._latent_signature_from_dataset(dataset)

        all_indices = np.arange(len(episode_positions))
        center = signature(all_indices)
        if len(episode_positions) == 1:
            return center, 0.0
        sample_size = max(
            2,
            min(len(episode_positions), int(round(len(episode_positions) * self._occ_bootstrap_fraction))),
        )
        rng = np.random.default_rng(
            self._stable_seed(
                (self._seed, task_idx, task_env, "occupancy-bootstrap-radius")
                if getattr(self, "_occ_radius_seed_scope", "signal") == "occupancy"
                else (self._seed, task_idx, task_env, self._occ_routing_signal, "subsampling-radius")
            )
        )
        distances = []
        for _ in range(self._occ_bootstrap_count):
            indices = rng.choice(len(episode_positions), size=sample_size, replace=False)
            sample_center = signature(indices)
            distances.append(1.0 - float(
                np.dot(sample_center, center)
                / (np.linalg.norm(sample_center) * np.linalg.norm(center) + 1e-12)
            ))
        return center, float(np.quantile(np.asarray(distances), self._occ_radius_quantile))

    def _oracle_route_decision(self, task_idx: int, task_env: str) -> RouteDecision:
        if task_env in self._oracle_env_to_copy:
            copy_id = int(self._oracle_env_to_copy[task_env])
            best_match_task = int(self._oracle_env_to_task[task_env])
            created_new = False
            best_distance = 0.0
        else:
            copy_id = len(self._oracle_env_to_copy)
            self._oracle_env_to_copy[task_env] = copy_id
            self._oracle_env_to_task[task_env] = int(task_idx)
            best_match_task = None
            created_new = True
            best_distance = float("inf")
        return RouteDecision(
            task_idx=int(task_idx),
            reuse_module_id=copy_id,
            created_new=created_new,
            best_match_task=best_match_task,
            best_distance=best_distance,
            all_distances={},
        )

    def _task_copy_ids(self, task_id: int, prepared: bool = False) -> Tuple[int, int]:
        task_id = int(task_id)
        if prepared:
            high_map = self._prepared_task_to_high_copy
            low_map = self._prepared_task_to_low_copy
        else:
            high_map = self._task_to_high_copy
            low_map = self._task_to_low_copy
        high_copy_id = int(high_map.get(task_id, 0))
        low_copy_id = int(low_map.get(task_id, 0))
        return high_copy_id, low_copy_id

    def _apply_task_masks(self, copy_id: int, task_id: Optional[int]) -> None:
        for prefix, model in (("high", self._high_mlp), ("low", self._low_mlp)):
            if model is None:
                continue
            state = self._state_for_prefix(prefix)
            task_masks = state.per_task_masks.get(task_id, None) if task_id is not None else None
            for module_name, module in iter_tsn_modules(model):
                if task_masks is None:
                    module.clear_active_masks()
                    continue
                module.active_weight_mask = task_masks.get(f"{prefix}.{module_name}.weight", None)
                module.active_bias_mask = task_masks.get(f"{prefix}.{module_name}.bias", None)

    def _prepare_training_state(self) -> None:
        # 可能会在 task routing 时切换到一个来自已保存 checkpoint 的旧 copy。
        # 这些旧 copy 可能仍处于 eval 状态，内部参数被标记为不需要梯度，
        # 因此这里必须在训练准备阶段再次显式切回 train。
        assert self._high_mlp is not None and self._low_mlp is not None
        self._high_mlp.train()
        self._low_mlp.train()
        self._apply_task_masks(self._current_copy_id, None)
        self._apply_keep_ratio_to_modules()
        self._sync_occupied_masks_into_modules()
        if (self._task_idx is not None) and self._task_idx > 0:
            self._reset_all_scores()
        self._configure_optimizers()
        high_state = self._state_for_prefix("high")
        low_state = self._state_for_prefix("low")
        high_state.high_optimizer_mlp = self._high_optimizer_mlp
        high_state.high_scheduler_mlp = self._high_scheduler_mlp
        low_state.low_optimizer_mlp = self._low_optimizer_mlp
        low_state.low_scheduler_mlp = self._low_scheduler_mlp

    def _compute_task_keep_ratio(self) -> float:
        if self._keep_ratio_schedule == "constant":
            return float(max(self._min_keep_ratio, min(1.0, self._base_keep_ratio)))
        if self._keep_ratio_schedule == "equal_remaining":
            remaining = max(1, 8 - len(self._task_idxs))
            return float(max(self._min_keep_ratio, min(1.0, 1.0 / float(remaining))))
        raise ValueError(f"Unsupported keep_ratio_schedule: {self._keep_ratio_schedule}")

    def _apply_keep_ratio_to_modules(self) -> None:
        for _, module in self._iter_all_tsn_modules():
            module.keep_ratio = float(self._current_keep_ratio)

    def _sync_occupied_masks_into_modules(self) -> None:
        for module_name, module in self._iter_all_tsn_modules():
            prefix = module_name.split(".", 1)[0]
            state = self._state_for_prefix(prefix)
            module.clear_occupied_masks()
            weight_key = f"{module_name}.weight"
            bias_key = f"{module_name}.bias"
            if weight_key in state.consolidated_masks and state.consolidated_masks[weight_key] is not None:
                module.occupied_weight_mask = state.consolidated_masks[weight_key].detach().clone()
            if bias_key in state.consolidated_masks and state.consolidated_masks[bias_key] is not None:
                module.occupied_bias_mask = state.consolidated_masks[bias_key].detach().clone()

    def _reset_all_scores(self) -> None:
        for _, module in self._iter_all_tsn_modules():
            module.reset_scores()
            module.clear_active_masks()

    @staticmethod
    def _recompute_module_task_masks(module) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        with torch.no_grad():
            if hasattr(module, "weight_mask"):
                module.weight_mask = None
            if hasattr(module, "bias_mask"):
                module.bias_mask = None
            weight_mask = module._current_weight_mask()
            bias_mask = module._current_bias_mask() if getattr(module, "bias", None) is not None else None
        return weight_mask, bias_mask

    def _collect_current_task_masks(self) -> Dict[str, Optional[torch.Tensor]]:
        masks: Dict[str, Optional[torch.Tensor]] = {}
        for module_name, module in self._iter_all_tsn_modules():
            weight_mask, bias_mask = self._recompute_module_task_masks(module)
            masks[f"{module_name}.weight"] = None if weight_mask is None else weight_mask.detach().cpu().clone()
            masks[f"{module_name}.bias"] = None if bias_mask is None else bias_mask.detach().cpu().clone()
        return masks

    def _update_consolidated_masks(self, task_masks: Dict[str, Optional[torch.Tensor]]) -> None:
        for key, mask in task_masks.items():
            prefix = key.split(".", 1)[0]
            state = self._state_for_prefix(prefix)
            if mask is None:
                state.consolidated_masks.setdefault(key, None)
                continue
            if state.consolidated_masks.get(key) is None:
                state.consolidated_masks[key] = mask.clone()
            else:
                state.consolidated_masks[key] = torch.logical_or(state.consolidated_masks[key].bool(), mask.bool()).to(torch.uint8)

    def _apply_eval_masks(self, task_id: Optional[int]) -> None:
        if task_id is None:
            self._apply_task_masks(self._current_copy_id, None)
            return
        task_id = int(task_id)
        if task_id not in self._task_to_high_copy and task_id not in self._task_to_low_copy:
            self._apply_task_masks(self._current_copy_id, None)
            return
        high_copy_id, low_copy_id = self._task_copy_ids(task_id, prepared=False)
        self._activate_copies(high_copy_id, low_copy_id)
        self._apply_task_masks(self._current_copy_id, task_id)

    def complete_task(self) -> None:
        if self._task_idx is None:
            return
        task_masks = self._collect_current_task_masks()
        task_id = int(self._task_idx)
        grouped_task_masks: Dict[str, Dict[str, Optional[torch.Tensor]]] = {"high": {}, "low": {}}
        for key, mask in task_masks.items():
            prefix = key.split(".", 1)[0]
            grouped_task_masks[prefix][key] = mask
        for prefix, grouped_masks in grouped_task_masks.items():
            if not grouped_masks:
                continue
            state = self._state_for_prefix(prefix)
            state.per_task_masks[task_id] = grouped_masks
        self._update_consolidated_masks(task_masks)
        self._task_to_copy[task_id] = int(self._current_copy_id)
        self._prepared_task_to_copy[task_id] = int(self._current_copy_id)
        self._task_to_high_copy[task_id] = int(self._current_high_copy_id)
        self._task_to_low_copy[task_id] = int(self._current_low_copy_id)
        self._prepared_task_to_high_copy[task_id] = int(self._current_high_copy_id)
        self._prepared_task_to_low_copy[task_id] = int(self._current_low_copy_id)
        self._apply_eval_masks(task_id)

    def current_mask_stats(self) -> Dict[str, float]:
        if not self._copies:
            return {
                "occupied_ratio": 0.0,
                "keep_ratio": float(self._current_keep_ratio),
                "copy_count": 0.0,
                "copy_id": 0.0,
                "high_is_shared_unmasked": 0.0 if "high" in self._tsn_prefixes else 1.0,
                "low_is_shared_unmasked": 0.0 if "low" in self._tsn_prefixes else 1.0,
            }
        used = 0
        total = 0
        seen_keys = set()
        for prefix in ("high", "low"):
            state = self._state_for_prefix(prefix)
            for key, mask in state.consolidated_masks.items():
                unique_key = (prefix, key)
                if unique_key in seen_keys:
                    continue
                seen_keys.add(unique_key)
                if mask is None or not key.endswith(".weight"):
                    continue
                used += int(mask.sum().item())
                total += int(mask.numel())
        occupied_ratio = float(used / max(1, total))
        stats = {
            "occupied_ratio": occupied_ratio,
            "keep_ratio": float(self._current_keep_ratio),
            "copy_count": float(max(1, len(self._copies))),
            "copy_id": float(self._current_copy_id),
            "high_copy_id": float(self._current_high_copy_id),
            "low_copy_id": float(self._current_low_copy_id),
        }
        if self._use_occ_routing and self._route_decision is not None:
            stats["occ_copy_count"] = float(len(self._copies))
            if self._route_decision is not None:
                stats["occ_reuse"] = float(not self._route_decision.created_new)
                stats["occ_best_distance"] = float(self._route_decision.best_distance)
                stats["occ_reuse_module_id"] = float(self._route_decision.reuse_module_id or -1)
                normalized_score = getattr(self._route_decision, "normalized_score", None)
                if normalized_score is not None:
                    stats["occ_normalized_score"] = float(normalized_score)
                    stats["occ_signature_radius"] = float(
                        getattr(self._route_decision, "query_radius", 0.0) or 0.0
                    )
        for prefix in ("high", "low"):
            stats[f"{prefix}_is_shared_unmasked"] = 0.0 if prefix in self._tsn_prefixes else 1.0
        return stats

    def prepare_for_task(self, sampler) -> None:
        """占用签名路由：从 sampler 中抽取位置，计算占用签名，做复用/新建决策。"""
        if not self._use_occ_routing:
            return
        if self._task_idx is None:
            return
        if self._task_idx in self._prepared_task_to_high_copy or self._task_idx in self._prepared_task_to_low_copy:
            high_copy_id, low_copy_id = self._task_copy_ids(self._task_idx, prepared=True)
            self._activate_copies(high_copy_id, low_copy_id)
            self._prepare_training_state()
            return
        if not self._copies:
            self._copies = [self._make_copy_state()]
            self._activate_copy(0)
        task_env = self._task_env_name(sampler)
        task_idx = int(self._task_idx) if self._task_idx is not None else 0
        if self._occ_routing_signal == "oracle":
            self._route_decision = self._oracle_route_decision(task_idx, task_env)
            copy_id = int(self._route_decision.reuse_module_id or 0)
            if self._route_decision.created_new:
                self._ensure_copy_exists(copy_id)
            high_copy_id, low_copy_id = self._resolve_route_copy_ids(copy_id)
            self._prepared_task_to_copy[task_idx] = copy_id
            self._prepared_task_to_high_copy[task_idx] = high_copy_id
            self._prepared_task_to_low_copy[task_idx] = low_copy_id
            self._activate_copies(high_copy_id, low_copy_id)
            self._prepare_training_state()
            self._route_decisions.append({
                "task_idx": task_idx,
                "task_env": task_env,
                "routing_signal": self._occ_routing_signal,
                "reuse_module_id": self._route_decision.reuse_module_id,
                "created_new": self._route_decision.created_new,
                "best_distance": self._route_decision.best_distance,
                "best_match_task": self._route_decision.best_match_task,
                "high_copy_id": high_copy_id,
                "low_copy_id": low_copy_id,
                "occ_route_level": self._occ_route_level,
            })
            return
        if self._occ_routing_signal == "random_budget":
            self._route_decision = self._random_budget_route_decision(task_idx)
            copy_id = int(self._route_decision.reuse_module_id or 0)
            if self._route_decision.created_new:
                self._ensure_copy_exists(copy_id)
            high_copy_id, low_copy_id = self._resolve_route_copy_ids(copy_id)
            self._prepared_task_to_copy[task_idx] = copy_id
            self._prepared_task_to_high_copy[task_idx] = high_copy_id
            self._prepared_task_to_low_copy[task_idx] = low_copy_id
            self._activate_copies(high_copy_id, low_copy_id)
            self._prepare_training_state()
            self._route_decisions.append({
                "task_idx": task_idx,
                "task_env": task_env,
                "routing_signal": self._occ_routing_signal,
                "reuse_module_id": self._route_decision.reuse_module_id,
                "created_new": self._route_decision.created_new,
                "best_distance": self._route_decision.best_distance,
                "best_match_task": self._route_decision.best_match_task,
                "high_copy_id": high_copy_id,
                "low_copy_id": low_copy_id,
                "occ_route_level": self._occ_route_level,
                "occ_copy_budget": self._occ_copy_budget,
                "occ_random_assignment_seed": self._occ_random_assignment_seed,
            })
            return
        if self._router is None:
            self._router = ReplayFreeRouter(threshold=self._occ_threshold, metric=self._occ_metric)
        if getattr(self, "_use_occ_self_normalized", False):
            sig, self._occ_signature_radius = self._signal_signature_with_radius(sampler, task_idx, task_env)
        else:
            sig = self._routing_signature(sampler, task_idx, task_env)
            self._occ_signature_radius = 0.0
        assert self._router is not None
        if getattr(self, "_use_occ_self_normalized", False):
            self._route_decision = self._router.commit_self_normalized(
                task_idx,
                sig,
                self._occ_signature_radius,
                gamma=self._occ_self_normalized_gamma,
                max_modules=self._occ_copy_budget,
            )
        else:
            self._route_decision = self._router.commit_with_decision(
                task_idx,
                sig,
                max_modules=self._occ_copy_budget,
            )
        copy_id = int(self._route_decision.reuse_module_id or 0)
        if self._route_decision.created_new:
            self._ensure_copy_exists(copy_id)
        high_copy_id, low_copy_id = self._resolve_route_copy_ids(copy_id)
        self._prepared_task_to_copy[task_idx] = copy_id
        self._prepared_task_to_high_copy[task_idx] = high_copy_id
        self._prepared_task_to_low_copy[task_idx] = low_copy_id
        self._activate_copies(high_copy_id, low_copy_id)
        self._prepare_training_state()
        self._route_decisions.append({
            "task_idx": task_idx,
            "task_env": task_env,
            "routing_signal": self._occ_routing_signal,
            "reuse_module_id": self._route_decision.reuse_module_id,
            "created_new": self._route_decision.created_new,
            "best_distance": self._route_decision.best_distance,
            "best_match_task": self._route_decision.best_match_task,
            "high_copy_id": high_copy_id,
            "low_copy_id": low_copy_id,
            "occ_route_level": self._occ_route_level,
            "occ_copy_budget": self._occ_copy_budget,
            "occ_random_assignment_seed": self._occ_random_assignment_seed,
            "use_occ_self_normalized": getattr(self, "_use_occ_self_normalized", False),
            "occ_self_normalized_gamma": getattr(self, "_occ_self_normalized_gamma", None),
            "occ_signature_radius": getattr(self, "_occ_signature_radius", None),
            "occ_normalized_score": getattr(self._route_decision, "normalized_score", None),
        })

    def set_train_mode(self, task_idx: int, **kwargs) -> "Policy":
        self._task_idx = int(task_idx)
        if self._task_idx not in self._task_idxs:
            self._task_idxs.append(self._task_idx)
        if not self._copies:
            self._copies = [self._make_copy_state()]
        if self._task_idx in self._prepared_task_to_high_copy or self._task_idx in self._prepared_task_to_low_copy:
            high_copy_id, low_copy_id = self._task_copy_ids(self._task_idx, prepared=True)
        else:
            high_copy_id, low_copy_id = self._task_copy_ids(self._task_idx, prepared=False)
        self._activate_copies(high_copy_id, low_copy_id)
        assert self._high_mlp is not None and self._low_mlp is not None
        self._high_mlp.train()
        self._low_mlp.train()
        self._current_keep_ratio = self._compute_task_keep_ratio()
        self._apply_keep_ratio_to_modules()
        self._prepare_training_state()
        return self

    @torch.no_grad()
    def set_eval_mode(self, task_idx: int, stochastic: bool = False, **kwargs) -> "Policy":
        if not self._copies:
            self._copies = [self._make_copy_state()]
            self._activate_copy(0)
        if task_idx in self._task_to_copy:
            self._task_idx = int(task_idx)
            high_copy_id, low_copy_id = self._task_copy_ids(self._task_idx, prepared=False)
            apply_task_mask = True
        elif task_idx in self._prepared_task_to_copy:
            self._task_idx = int(task_idx)
            high_copy_id, low_copy_id = self._task_copy_ids(self._task_idx, prepared=True)
            apply_task_mask = False
        else:
            self._task_idx = max(self._task_to_copy.keys()) if self._task_to_copy else self._task_idxs[-1]
            high_copy_id, low_copy_id = self._task_copy_ids(self._task_idx, prepared=False)
            apply_task_mask = True
        self._activate_copies(high_copy_id, low_copy_id)
        assert self._high_mlp is not None and self._low_mlp is not None
        self._high_mlp.eval()
        self._low_mlp.eval()
        self._stochastic = stochastic
        self._apply_task_masks(self._current_copy_id, int(self._task_idx) if apply_task_mask else None)
        return self

    def _forward(self, inputs: Union[Frame, Dict[str, torch.Tensor]], generator: torch.Generator, **kwargs) -> Dict[str, torch.Tensor]:
        assert self._high_mlp is not None and self._low_mlp is not None
        module = self._env_module()

        if isinstance(inputs, Frame):
            obs, pos, goal = inputs["observation"]["obs"], inputs["observation"]["pos"], inputs["observation"]["goal"]
        else:
            obs, pos, high_goal, low_goal = inputs["observation/obs"], inputs["observation/pos"], inputs["high_goal"], inputs["low_goal"]

        if "obs" in self._normalized_features:
            obs = self._normalizers["obs"](obs)
        if "pos" in self._normalized_features:
            pos = self._normalizers["pos"](pos)

        if isinstance(inputs, Frame):
            if "goal" in self._normalized_features:
                goal = self._normalizers["goal"](goal)

            high_additional_features = module.additional_features(pos, goal)
            high_additional_features["obs"] = obs
            high_additional_features["pos"] = pos
            high_additional_features["goal"] = goal
            high_inputs = torch.cat([v for _, v in high_additional_features.items()], dim=-1)
            high_outputs = self._high_mlp(high_inputs)

            waypoint_mean = high_outputs[:, : module.GOAL_SIZE]
            waypoint_log_std = high_outputs[:, module.GOAL_SIZE : 2 * module.GOAL_SIZE]
            waypoint_selection_probs = high_outputs[:, 2 * module.GOAL_SIZE :].sigmoid()
            waypoint_log_std = torch.clamp(module.LOW_STD_FACTOR * waypoint_log_std, module.LOW_LOG_STD_MIN, module.LOW_LOG_STD_MAX).exp()

            if self._stochastic:
                waypoint = torch.normal(waypoint_mean, waypoint_log_std, generator=generator)
                waypoint_selection = torch.bernoulli(waypoint_selection_probs, generator=generator)
            else:
                waypoint = waypoint_mean
                waypoint_selection = waypoint_selection_probs.round()

            waypoint = waypoint_selection * waypoint + (1 - waypoint_selection) * (goal - pos)
            low_goal = waypoint + pos
        else:
            if "goal" in self._normalized_features:
                high_goal = self._normalizers["goal"](high_goal)

            high_additional_features = module.additional_features(pos, high_goal)
            high_additional_features["obs"] = obs
            high_additional_features["pos"] = pos
            high_additional_features["goal"] = high_goal
            high_inputs = torch.cat([v for _, v in high_additional_features.items()], dim=-1)
            high_outputs = self._high_mlp(high_inputs)

            waypoint_mean = high_outputs[:, :, : module.GOAL_SIZE]
            waypoint_log_std = high_outputs[:, :, module.GOAL_SIZE : 2 * module.GOAL_SIZE]
            waypoint_selection_probs = high_outputs[:, :, 2 * module.GOAL_SIZE :].sigmoid()
            waypoint_log_std = torch.clamp(module.LOW_STD_FACTOR * waypoint_log_std, module.LOW_LOG_STD_MIN, module.LOW_LOG_STD_MAX).exp()
            waypoint = low_goal - pos

        low_pos = pos * 0
        low_additional_features = module.additional_features(low_pos, waypoint)
        low_additional_features["obs"] = obs
        low_additional_features["pos"] = low_pos
        low_additional_features["waypoint"] = waypoint
        low_inputs = torch.cat([v for _, v in low_additional_features.items()], dim=-1)
        low_outputs = self._low_mlp(low_inputs).chunk(2, dim=-1)

        return {
            "waypoint_mean": waypoint_mean,
            "waypoint_log_std": waypoint_log_std,
            "waypoint_selection_probs": waypoint_selection_probs,
            "low_mean": low_outputs[0],
            "low_log_std": low_outputs[1],
            "low_goal": low_goal,
        }

    @torch.no_grad()
    def forward(self, inputs: Union[Frame, Dict[str, torch.Tensor]], generator: torch.Generator, **kwargs) -> Dict[str, torch.Tensor]:
        module = self._env_module()
        outs = self._forward(inputs, generator, **kwargs)
        return module.forward(outs, self._stochastic, generator, **kwargs)

    def _zero_prev_task_param_grads(self) -> None:
        name_to_module = self._named_modules_dict()
        for prefix in ("high", "low"):
            state = self._state_for_prefix(prefix)
            if not state.consolidated_masks:
                continue
            for key, old_mask in state.consolidated_masks.items():
                if old_mask is None or not key.startswith(prefix + "."):
                    continue
                module_name, attr = key.rsplit(".", 1)
                module = name_to_module.get(module_name, None)
                if module is None:
                    continue
                param = getattr(module, attr, None)
                if param is None or param.grad is None:
                    continue
                mask = old_mask.to(device=param.grad.device, dtype=torch.bool)
                param.grad.masked_fill_(mask, 0.0)

    def _tsn_param_name(self, name: str) -> bool:
        return any(name.startswith(p + ".") for p in self._tsn_prefixes)

    def _zero_non_maskable_grads(self) -> None:
        if not self._freeze_non_mask_params_after_first or self._task_idx == 0:
            return
        for name, param in self._named_parameters_dict().items():
            if param.grad is None:
                continue
            if name in self._maskable_param_names or name in self._score_param_names:
                continue
            if not self._tsn_param_name(name):
                continue
            param.grad.zero_()

    def _snapshot_frozen_params(self) -> Dict[str, Tuple[torch.Tensor, Optional[torch.Tensor]]]:
        state = self._active_state()
        snapshot: Dict[str, Tuple[torch.Tensor, Optional[torch.Tensor]]] = {}
        if self._task_idx == 0:
            return snapshot
        for name, param in self._named_parameters_dict().items():
            if not param.requires_grad:
                continue
            prefix = name.split(".", 1)[0]
            state = self._state_for_prefix(prefix)
            old_mask = state.consolidated_masks.get(name, None)
            if old_mask is not None:
                snapshot[name] = (param.detach().clone(), old_mask.to(device=param.device, dtype=torch.bool))
                continue
            if not self._tsn_param_name(name):
                continue
            if self._freeze_non_mask_params_after_first and name not in self._maskable_param_names and name not in self._score_param_names:
                snapshot[name] = (param.detach().clone(), None)
        return snapshot

    def _restore_frozen_params_(self, snapshot: Dict[str, Tuple[torch.Tensor, Optional[torch.Tensor]]]) -> None:
        if not snapshot:
            return
        name_to_param = self._named_parameters_dict()
        with torch.no_grad():
            for name, (old_value, restore_mask) in snapshot.items():
                param = name_to_param.get(name, None)
                if param is None:
                    continue
                if restore_mask is None:
                    param.copy_(old_value)
                else:
                    param.copy_(torch.where(restore_mask, old_value, param))

    @torch.no_grad()
    def parameters(self) -> Iterator[Parameter]:
        return chain(self.high_parameters(), self.low_parameters())

    @torch.no_grad()
    def high_parameters(self) -> Iterator[Parameter]:
        for state in self._copies:
            yield from state.high_mlp.parameters()

    @torch.no_grad()
    def low_parameters(self) -> Iterator[Parameter]:
        for state in self._copies:
            yield from state.low_mlp.parameters()

    @torch.no_grad()
    def inference_parameters(self) -> Iterator[Parameter]:
        return chain(self.high_inference_parameters(), self.low_inference_parameters())

    @torch.no_grad()
    def high_inference_parameters(self) -> Iterator[Parameter]:
        if self._high_mlp is None:
            return iter(())
        return self._high_mlp.parameters()

    @torch.no_grad()
    def low_inference_parameters(self) -> Iterator[Parameter]:
        if self._low_mlp is None:
            return iter(())
        return self._low_mlp.parameters()

    @torch.no_grad()
    def buffers(self) -> Iterator[torch.Tensor]:
        return chain(self.high_buffers(), self.low_buffers())

    @torch.no_grad()
    def high_buffers(self) -> Iterator[torch.Tensor]:
        for state in self._copies:
            yield from state.high_mlp.buffers()

    @torch.no_grad()
    def low_buffers(self) -> Iterator[torch.Tensor]:
        for state in self._copies:
            yield from state.low_mlp.buffers()

    @torch.no_grad()
    def inference_buffers(self) -> Iterator[torch.Tensor]:
        return chain(self.high_inference_buffers(), self.low_inference_buffers())

    @torch.no_grad()
    def high_inference_buffers(self) -> Iterator[torch.Tensor]:
        if self._high_mlp is None:
            return iter(())
        return self._high_mlp.buffers()

    @torch.no_grad()
    def low_inference_buffers(self) -> Iterator[torch.Tensor]:
        if self._low_mlp is None:
            return iter(())
        return self._low_mlp.buffers()

    def size(self) -> float:
        param_size = sum(param.nelement() * param.element_size() for param in self.parameters())
        buffer_size = sum(buffer.nelement() * buffer.element_size() for buffer in self.buffers())
        return (param_size + buffer_size) / (1024 ** 2)

    def high_size(self) -> float:
        param_size = sum(param.nelement() * param.element_size() for param in self.high_parameters())
        buffer_size = sum(buffer.nelement() * buffer.element_size() for buffer in self.high_buffers())
        return (param_size + buffer_size) / (1024 ** 2)

    def low_size(self) -> float:
        param_size = sum(param.nelement() * param.element_size() for param in self.low_parameters())
        buffer_size = sum(buffer.nelement() * buffer.element_size() for buffer in self.low_buffers())
        return (param_size + buffer_size) / (1024 ** 2)

    def inference_size(self) -> float:
        param_size = sum(param.nelement() * param.element_size() for param in self.inference_parameters())
        buffer_size = sum(buffer.nelement() * buffer.element_size() for buffer in self.inference_buffers())
        return (param_size + buffer_size) / (1024 ** 2)

    def high_inference_size(self) -> float:
        param_size = sum(param.nelement() * param.element_size() for param in self.high_inference_parameters())
        buffer_size = sum(buffer.nelement() * buffer.element_size() for buffer in self.high_inference_buffers())
        return (param_size + buffer_size) / (1024 ** 2)

    def low_inference_size(self) -> float:
        param_size = sum(param.nelement() * param.element_size() for param in self.low_inference_parameters())
        buffer_size = sum(buffer.nelement() * buffer.element_size() for buffer in self.low_inference_buffers())
        return (param_size + buffer_size) / (1024 ** 2)

    @torch.no_grad()
    def to(self, device: Union[torch.device, str]) -> "Policy":
        super().to(device)
        self._normalizers = {k: v.to(device) for k, v in self._normalizers.items()}
        for state in self._copies:
            state.high_mlp = state.high_mlp.to(self._device)
            state.low_mlp = state.low_mlp.to(self._device)
        if self._copies:
            self._activate_copy(self._current_copy_id)
        return self

    def update(
        self,
        batch: Dict[str, torch.Tensor],
        generator: torch.Generator,
        mask: torch.Tensor,
        gradient_step: int,
        log_infos: bool = False,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        module = self._env_module()
        outs = self._forward(batch, generator, **kwargs)
        losses = module.compute_loss(outs, batch, mask, log_infos=log_infos, **kwargs)

        assert self._high_optimizer_mlp is not None and self._low_optimizer_mlp is not None
        self._high_optimizer_mlp.zero_grad()
        self._low_optimizer_mlp.zero_grad()

        total_loss = losses["A1(Main)_high_policy_loss"] + losses["A1(Main)_low_policy_loss"]
        total_loss.backward()
        self._zero_prev_task_param_grads()
        self._zero_non_maskable_grads()
        frozen_snapshot = self._snapshot_frozen_params()
        torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
        self._high_optimizer_mlp.step()
        self._low_optimizer_mlp.step()
        self._restore_frozen_params_(frozen_snapshot)

        if self._high_scheduler_mlp is not None:
            try:
                self._high_scheduler_mlp.step()
            except Exception:
                self._high_scheduler_mlp.step(gradient_step)
            if log_infos:
                losses["Z2(Infos)_high_learning_rate"] = torch.tensor(self._high_scheduler_mlp.get_last_lr())[0]

        if self._low_scheduler_mlp is not None:
            try:
                self._low_scheduler_mlp.step()
            except Exception:
                self._low_scheduler_mlp.step(gradient_step)
            if log_infos:
                losses["Z2(Infos)_low_learning_rate"] = torch.tensor(self._low_scheduler_mlp.get_last_lr())[0]

        stats = self.current_mask_stats()
        device = losses["A1(Main)_high_policy_loss"].device
        losses["A2(Infos)_occupied_ratio"] = torch.tensor(stats["occupied_ratio"], device=device)
        losses["A2(Infos)_keep_ratio"] = torch.tensor(stats["keep_ratio"], device=device)
        losses["A2(Infos)_copy_count"] = torch.tensor(stats["copy_count"], device=device)
        losses["A2(Infos)_copy_id"] = torch.tensor(stats["copy_id"], device=device)
        losses["A2(Infos)_high_copy_id"] = torch.tensor(stats["high_copy_id"], device=device)
        losses["A2(Infos)_low_copy_id"] = torch.tensor(stats["low_copy_id"], device=device)
        losses["A2(Infos)_high_is_shared_unmasked"] = torch.tensor(stats["high_is_shared_unmasked"], device=device)
        losses["A2(Infos)_low_is_shared_unmasked"] = torch.tensor(stats["low_is_shared_unmasked"], device=device)
        if self._use_occ_routing:
            losses["A2(Infos)_occ_copy_count"] = torch.tensor(stats.get("occ_copy_count", 0.0), device=device)
            losses["A2(Infos)_occ_reuse"] = torch.tensor(stats.get("occ_reuse", 0.0), device=device)
            losses["A2(Infos)_occ_best_distance"] = torch.tensor(stats.get("occ_best_distance", -1.0), device=device)
        return losses
