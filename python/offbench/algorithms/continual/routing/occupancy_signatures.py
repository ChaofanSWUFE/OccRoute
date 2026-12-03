"""由轨迹位置计算占用签名与路由决策；路由器仅保存原型和半径。"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple


# ----------------------------------------------------------------------------
# 占用网格
# ----------------------------------------------------------------------------

@dataclass
class OccupancyGrid:
    """在全局位置范围上定义的共享 2D 占用网格。

    Args:
        lo: 长度 2 的下界（沿选定的两个坐标轴）。
        hi: 长度 2 的上界。
        bins: 每轴 bin 数。
        axes: 使用的两个坐标轴索引（默认按方差自动选）。
    """
    lo: np.ndarray
    hi: np.ndarray
    bins: int
    axes: Tuple[int, int]

    @classmethod
    def from_positions(cls, positions: Sequence[np.ndarray], bins: int = 12,
                       axes: Optional[Tuple[int, int]] = None) -> "OccupancyGrid":
        """从给定轨迹的位置（list of (T,3) 或 (N,3)）构造共享网格。

        若未指定 axes，则自动选方差最大的两个坐标轴（通常是水平 x,z 平面）。
        """
        allp = np.concatenate([np.asarray(p).reshape(-1, np.asarray(p).shape[-1]) for p in positions], axis=0)
        if axes is None:
            var = allp.var(axis=0)
            axes = tuple(int(i) for i in np.argsort(var)[::-1][:2])
        sel = allp[:, list(axes)]
        lo = sel.min(axis=0)
        hi = sel.max(axis=0)
        return cls(lo=lo, hi=hi, bins=int(bins), axes=tuple(axes))

    @property
    def dim(self) -> int:
        return self.bins * self.bins

    def _cell_index(self, pos: np.ndarray) -> np.ndarray:
        """把位置 (M,3) 映射到扁平 cell 索引 (M,)。"""
        xy = np.asarray(pos)[:, list(self.axes)].astype(np.float64)
        span = np.maximum(self.hi - self.lo, 1e-8)
        frac = (xy - self.lo) / span
        idx = np.clip((frac * self.bins).astype(int), 0, self.bins - 1)
        return idx[:, 0] * self.bins + idx[:, 1]


# ----------------------------------------------------------------------------
# 签名
# ----------------------------------------------------------------------------

def episode_occupancy(pos: np.ndarray, grid: OccupancyGrid) -> np.ndarray:
    """单条轨迹的（无折扣）占用分布签名，长度 = grid.dim，sum=1。"""
    cells = grid._cell_index(np.asarray(pos))
    h = np.bincount(cells, minlength=grid.dim).astype(np.float64)
    s = h.sum()
    return h / s if s > 0 else h


def task_signature(episodes_pos: Sequence[np.ndarray], grid: OccupancyGrid,
                   kind: str = "occupancy") -> np.ndarray:
    """对每条输入轨迹的占用分布等权求均值，然后归一化。"""
    if kind != "occupancy":
        raise ValueError(f"Unknown signature: {kind}")
    sigs = np.stack([episode_occupancy(p, grid) for p in episodes_pos])
    proto = sigs.mean(axis=0)
    s = proto.sum()
    return proto / s if s > 0 else proto


# ----------------------------------------------------------------------------
# 距离
# ----------------------------------------------------------------------------

def signature_distance(a: np.ndarray, b: np.ndarray, metric: str = "cosine") -> float:
    """两个签名之间的距离。occupancy 为分布，jensen-shannon 最自然。"""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if metric == "cosine":
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        return float(1.0 - (a @ b) / (na * nb + 1e-12))
    if metric == "l2":
        return float(np.linalg.norm(a - b))
    if metric in ("js", "jensen-shannon"):
        pa = a / (a.sum() + 1e-12)
        pb = b / (b.sum() + 1e-12)
        m = 0.5 * (pa + pb)

        def _kl(p, q):
            mask = p > 0
            return float(np.sum(p[mask] * np.log(p[mask] / (q[mask] + 1e-12))))

        return float(0.5 * _kl(pa, m) + 0.5 * _kl(pb, m))
    raise ValueError(f"未知 metric: {metric}")


# ----------------------------------------------------------------------------
# Replay-free 占用亲和路由器
# ----------------------------------------------------------------------------

@dataclass
class RouteDecision:
    task_idx: int
    reuse_module_id: Optional[int]   # 复用的模块 id；None 表示新建
    created_new: bool
    best_match_task: Optional[int]   # 最相似的历史任务
    best_distance: float
    all_distances: Dict[int, float] = field(default_factory=dict)
    normalized_score: Optional[float] = None
    query_radius: Optional[float] = None
    matched_radius: Optional[float] = None


class ReplayFreeRouter:
    """保存每个副本的首个原型，比较新任务的绝对距离或半径归一化距离。"""

    def __init__(self, threshold: float, metric: str = "cosine") -> None:
        self.threshold = float(threshold)
        self.metric = metric
        self._module_protos: Dict[int, np.ndarray] = {}
        self._module_radii: Dict[int, float] = {}
        self._task_to_module: Dict[int, int] = {}
        self._next_module_id: int = 0
        self.decisions: List[RouteDecision] = []

    @property
    def copy_count(self) -> int:
        return len(self._module_protos)

    def route(self, signature: np.ndarray) -> Tuple[Optional[int], float, Dict[int, float]]:
        """只读：返回 (最近模块 id, 距离, 所有模块距离)。不改状态。"""
        if not self._module_protos:
            return None, float("inf"), {}
        dists = {mid: signature_distance(signature, proto, self.metric)
                 for mid, proto in self._module_protos.items()}
        best_mid = min(dists, key=lambda module_id: dists[module_id])
        return best_mid, dists[best_mid], dists

    def route_self_normalized(
        self,
        signature: np.ndarray,
        radius: float,
    ) -> Tuple[Optional[int], float, float, Dict[int, float], Dict[int, float]]:
        """按任务内波动归一化距离，返回最近模块及其原始/归一化距离。"""
        if not self._module_protos:
            return None, float("inf"), float("inf"), {}, {}
        distances = {
            module_id: signature_distance(signature, prototype, self.metric)
            for module_id, prototype in self._module_protos.items()
        }
        scores = {
            module_id: distance / max(float(radius) + self._module_radii[module_id], 1e-12)
            for module_id, distance in distances.items()
        }
        best_mid = min(scores, key=lambda module_id: scores[module_id])
        return best_mid, distances[best_mid], scores[best_mid], distances, scores

    def commit_self_normalized(
        self,
        task_idx: int,
        signature: np.ndarray,
        radius: float,
        *,
        gamma: float,
        max_modules: Optional[int] = None,
    ) -> RouteDecision:
        """用无标签的相对覆盖分数决定复用或新建模块。"""
        if radius < 0.0:
            raise ValueError("radius must be non-negative")
        if gamma <= 0.0:
            raise ValueError("gamma must be positive")
        best_mid, best_dist, best_score, distances, _ = self.route_self_normalized(signature, radius)
        should_create = best_mid is None or best_score > gamma
        if max_modules is not None:
            if max_modules <= 0:
                raise ValueError("max_modules must be positive when provided")
            if should_create and self.copy_count >= max_modules:
                if best_mid is None:
                    raise RuntimeError("capacity budget reached before a module exists")
                should_create = False

        prior_task_to_module = dict(self._task_to_module)
        if should_create:
            module_id = self._next_module_id
            self._next_module_id += 1
            self._module_protos[module_id] = np.asarray(signature, dtype=np.float64)
            self._module_radii[module_id] = float(radius)
        else:
            assert best_mid is not None
            module_id = best_mid
        self._task_to_module[task_idx] = module_id

        matching_tasks = [
            task
            for task, assigned_module in prior_task_to_module.items()
            if assigned_module == best_mid
        ]
        decision = RouteDecision(
            task_idx=task_idx,
            reuse_module_id=module_id,
            created_new=should_create,
            best_match_task=None if not matching_tasks else min(matching_tasks),
            best_distance=best_dist,
            all_distances=distances,
            normalized_score=best_score,
            query_radius=float(radius),
            matched_radius=None if best_mid is None else self._module_radii[best_mid],
        )
        self.decisions.append(decision)
        return decision

    def commit_with_decision(
        self,
        task_idx: int,
        signature: np.ndarray,
        *,
        max_modules: Optional[int] = None,
    ) -> RouteDecision:
        """达到副本上限时，将新任务分配给距离最近的已有副本。"""
        best_mid, best_dist, dists = self.route(signature)
        should_create = best_mid is None or best_dist >= self.threshold
        if max_modules is not None:
            if max_modules <= 0:
                raise ValueError("max_modules must be positive when provided")
            if should_create and self.copy_count >= max_modules:
                if best_mid is None:
                    raise RuntimeError("capacity budget reached before a module exists")
                prior_task_to_module = dict(self._task_to_module)
                self._task_to_module[task_idx] = best_mid
                inv = {module_id: task for task, module_id in prior_task_to_module.items() if module_id in dists}
                dec = RouteDecision(
                    task_idx=task_idx,
                    reuse_module_id=best_mid,
                    created_new=False,
                    best_match_task=inv.get(best_mid, None),
                    best_distance=best_dist,
                    all_distances=dists,
                )
                self.decisions.append(dec)
                return dec
        return self.commit(task_idx, signature)

    def commit(self, task_idx: int, signature: np.ndarray) -> RouteDecision:
        """做出并记录复用/新建决策，更新路由状态。"""
        best_mid, best_dist, dists = self.route(signature)
        if best_mid is not None and best_dist < self.threshold:
            module_id = best_mid
            created = False
            # 复用：可选地用滑动平均融合原型（这里保守地保留旧原型不覆盖）
        else:
            module_id = self._next_module_id
            self._next_module_id += 1
            self._module_protos[module_id] = np.asarray(signature, dtype=np.float64)
            self._module_radii[module_id] = 0.0
            created = True
        self._task_to_module[task_idx] = module_id
        # 找最相似历史任务（用于解释）
        best_task = None
        if dists:
            inv = {v: k for k, v in self._task_to_module.items() if v in dists}
            best_task = inv.get(best_mid, None)
        dec = RouteDecision(task_idx=task_idx, reuse_module_id=module_id, created_new=created,
                            best_match_task=best_task, best_distance=best_dist, all_distances=dists)
        self.decisions.append(dec)
        return dec
