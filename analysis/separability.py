"""Transductive pooled nearest-prototype maze identification on SimpleTown."""

from .io import arguments, paths
import json
import numpy as np
import torch

MAZES = ["maze_0", "maze_2", "maze_3", "maze_4", "maze_7"]  # topo1 的 5 个唯一任务
ROT_BINS = 8
OCC_BINS = 12
MAX_EP = 250


def load_episode(path):
    d = torch.load(path, map_location="cpu", weights_only=False)
    out = {}
    for k, v in d.items():
        out[k] = v.squeeze(0).numpy() if hasattr(v, "numpy") else np.asarray(v)
    return out


def collect(root):
    """返回 {maze: [episode_dict, ...]} 以及全局位置范围（用于统一 occupancy 网格）。"""
    data = {}
    all_pos = []
    for m in MAZES:
        files = sorted((root / "simpletown" / m).glob("*.pt"))[:MAX_EP]
        if len(files) != MAX_EP:
            raise ValueError(f"{m}: expected {MAX_EP} demonstrations, found {len(files)}")
        eps = []
        for f in files:
            e = load_episode(f)
            eps.append(e)
            all_pos.append(e["observation/pos"])
        data[m] = eps
    all_pos = np.concatenate(all_pos, axis=0)  # (sum_T, 3)
    # 选方差最大的 2 个坐标轴作为占用平面（通常是水平 x,z）
    var = all_pos.var(axis=0)
    axes = np.argsort(var)[::-1][:2]
    lo = all_pos[:, axes].min(axis=0)
    hi = all_pos[:, axes].max(axis=0)
    return data, axes, lo, hi, var


def action_sig(e):
    """动作签名：6 个运动分量均值 + rotation 的 8-bin 直方图 = 14 维。"""
    comps = []
    for key in ["action/move_forwards", "action/move_backwards", "action/move_left",
                "action/move_right", "action/run", "action/jump"]:
        comps.append(float(np.asarray(e[key], dtype=np.float32).mean()))
    rot = np.asarray(e["action/rotation"], dtype=np.float32).ravel()
    # rotation 可能是角度或弧度；按其经验范围归一到 [-pi,pi] 做直方图
    rot = np.clip(rot, -np.pi, np.pi) if np.abs(rot).max() <= np.pi + 1e-3 else \
        (np.angle(np.exp(1j * rot)))
    h, _ = np.histogram(rot, bins=ROT_BINS, range=(-np.pi, np.pi), density=False)
    h = h / max(h.sum(), 1)
    return np.concatenate([np.array(comps, dtype=np.float32), h.astype(np.float32)])


def occupancy_sig(e, axes, lo, hi):
    """占用签名：在统一全局网格上的 (a0,a1) 位置 2D 直方图，归一化为访问分布。OCC_BINS^2 维。"""
    pos = e["observation/pos"][:, axes].astype(np.float32)
    rng = [[lo[0], hi[0]], [lo[1], hi[1]]]
    H, _, _ = np.histogram2d(pos[:, 0], pos[:, 1], bins=OCC_BINS, range=rng)
    H = H / max(H.sum(), 1)
    return H.ravel().astype(np.float32)


def obs_latent_sig(e):
    """观测潜变量签名：127 维 obs 的均值 + 标准差 = 254 维。"""
    obs = e["observation/obs"].astype(np.float32)
    return np.concatenate([obs.mean(0), obs.std(0)]).astype(np.float32)


def goal_sig(e):
    """目标签名：goal 的均值 + 标准差 = 6 维。"""
    g = e["observation/goal"].astype(np.float32)
    return np.concatenate([g.mean(0), g.std(0)]).astype(np.float32)


def task_distance_matrix(sigs_by_maze):
    """任务级签名（每个 maze 的 episode 签名均值）之间的余弦距离矩阵。"""
    protos = np.stack([sigs_by_maze[m].mean(0) for m in MAZES])
    protos = protos / (np.linalg.norm(protos, axis=1, keepdims=True) + 1e-8)
    cos = protos @ protos.T
    return (1 - cos).tolist()


def pooled_eval(by_maze, ks=(1, 5, 10, 25, 50), n_query=60, seed=0):
    """路由相关设定：用 K 条 episode 聚合成一个"路由批"签名，按最近原型分类任务。

    模拟真实路由器：新任务到来时用一小批数据估计签名，再匹配到历史任务原型。
    返回 {K: accuracy}。原型集与查询集按 episode 不相交划分，避免信息泄露。
    """
    rng = np.random.default_rng(seed)
    # 标准化器（基于全部 episode 级签名）
    allX = np.concatenate([by_maze[m] for m in MAZES], 0)
    mu, sd = allX.mean(0), allX.std(0) + 1e-8
    proto, query = {}, {}
    for m in MAZES:
        v = (by_maze[m] - mu) / sd
        idx = rng.permutation(len(v))
        half = len(v) // 2
        proto[m] = v[idx[:half]].mean(0)          # 任务原型
        query[m] = v[idx[half:]]                   # 查询 episode 池
    P = np.stack([proto[m] for m in MAZES])
    out = {}
    for K in ks:
        correct = 0
        total = 0
        for li, m in enumerate(MAZES):
            pool = query[m]
            for _ in range(n_query):
                pick = rng.choice(len(pool), size=min(K, len(pool)), replace=False)
                q = pool[pick].mean(0)
                pred = int(((P - q) ** 2).sum(1).argmin())
                correct += int(pred == li)
                total += 1
        out[K] = round(correct / total, 4)
    return out


def main():
    print("加载数据 ...")
    args = arguments(__doc__).parse_args()
    root, output = paths(args)
    data, axes, lo, hi, var = collect(root)
    print(f"占用平面坐标轴索引={axes.tolist()} (方差={var.tolist()}), 范围 lo={lo.tolist()} hi={hi.tolist()}")

    sig_fns = {
        "action": lambda e: action_sig(e),
        "occupancy": lambda e: occupancy_sig(e, axes, lo, hi),
        "obs_latent": lambda e: obs_latent_sig(e),
        "goal": lambda e: goal_sig(e),
    }

    results = {"setup": {"mazes": MAZES, "n_per_maze": {m: len(data[m]) for m in MAZES},
                         "occ_bins": OCC_BINS, "rot_bins": ROT_BINS,
                         "occ_axes": axes.tolist(), "chance_acc": 1.0 / len(MAZES)},
               "signatures": {}}

    for name, fn in sig_fns.items():
        by_maze = {}
        for m in MAZES:
            vecs = np.stack([fn(e) for e in data[m]])
            by_maze[m] = vecs
        dmat = task_distance_matrix(by_maze)
        pooled = pooled_eval(by_maze)
        results["signatures"][name] = {
            "dim": int(vecs.shape[1]),
            "pooled_acc_by_k": pooled,
            "task_distance_matrix": [[round(v, 4) for v in row] for row in dmat],
        }
    results["setup"].update(grid_lo=lo.tolist(), grid_hi=hi.tolist(), query_batches=60, seed=0)
    (output / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
