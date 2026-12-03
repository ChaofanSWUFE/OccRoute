import hashlib
from itertools import combinations

import numpy as np

from .data import collection_initializations, load_stage
from .protocol import SEEDS, STREAM, mean_sd

BINS = 12
SUBSAMPLES = 32
GAMMA = 2.0


def cosine_distance(a, b):
    return float(1.0 - (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def grid_from_first_occurrence(positions):
    allp = np.concatenate(positions, axis=0)
    axes = np.argsort(allp.var(axis=0))[::-1][:2]
    xy = allp[:, axes]
    return axes, xy.min(axis=0), xy.max(axis=0)


def occupancy(positions, grid):
    axes, lo, hi = grid
    xy = np.asarray(positions)[:, axes].astype(np.float64)
    frac = (xy - lo) / np.maximum(hi - lo, 1e-8)
    idx = np.clip((frac * BINS).astype(int), 0, BINS - 1)
    cells = idx[:, 0] * BINS + idx[:, 1]
    counts = np.bincount(cells, minlength=BINS**2).astype(np.float64)
    return counts / counts.sum()


def normalized_center(matrix):
    center = np.asarray(matrix, dtype=np.float64).mean(axis=0)
    return center / float(center.sum())


def describe(positions, grid, seed, stage):
    matrix = np.stack([occupancy(episode, grid) for episode in positions])
    center = normalized_center(matrix)
    # 保留原始子采样顺序。任务名只用于复现随机数种子，不参与副本匹配。
    key = f"{seed}||{stage}||{STREAM[stage]}||occupancy||subsampling-radius"
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little"))
    sample_size = max(2, min(len(matrix), int(round(len(matrix) * 0.5))))
    distances = [cosine_distance(normalized_center(matrix[rng.choice(
        len(matrix), size=sample_size, replace=False)]), center) for _ in range(SUBSAMPLES)]
    return center, float(np.quantile(distances, 0.95))


class Router:
    def __init__(self):
        self.prototypes = []

    def commit(self, center, radius):
        scores = [cosine_distance(center, prototype) / max(radius + other_radius, 1e-12)
                  for prototype, other_radius in self.prototypes]
        best = min(range(len(scores)), key=scores.__getitem__) if scores else None
        if best is not None and scores[best] <= GAMMA:
            return best
        # 复用时不更新已有原型。
        self.prototypes.append((center, radius))
        return len(self.prototypes) - 1

    def payload_bytes(self):
        return sum(center.nbytes + np.dtype(np.float64).itemsize for center, _ in self.prototypes)


def describe_stream(data, seed):
    positions = load_stage(data, seed, 0)
    grid = grid_from_first_occurrence(positions)
    return [describe(positions if stage == 0 else load_stage(data, seed, stage), grid, seed, stage)
            for stage in range(len(STREAM))]


def auroc(labels, scores):
    positives = [score for label, score in zip(labels, scores) if label]
    negatives = [score for label, score in zip(labels, scores) if not label]
    if not positives or not negatives:
        raise ValueError("AUROC requires positive and negative pairs")
    # 不同任务为正类；相同距离各计半分，等价于平均秩 AUROC。
    return sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in positives for n in negatives) / (
        len(positives) * len(negatives))


def route_report(data):
    collection_initializations(data)
    results = {}
    for seed in SEEDS:
        stats = describe_stream(data, seed)
        router = Router()
        assignments = [router.commit(*stat) for stat in stats]
        pairs = list(combinations(range(len(STREAM)), 2))
        labels = [STREAM[i] != STREAM[j] for i, j in pairs]
        scores = [cosine_distance(stats[i][0], stats[j][0]) for i, j in pairs]
        results[seed] = {"assignments": assignments, "copy_count": len(router.prototypes),
                         "reach_pick_place_merged": bool({assignments[i] for i in (0, 3)} &
                                                         {assignments[i] for i in (2, 5)}),
                         "descriptor_auroc": auroc(labels, scores)}
    return {"per_collection_seed": results,
            "descriptor_auroc": mean_sd(r["descriptor_auroc"] for r in results.values())}
