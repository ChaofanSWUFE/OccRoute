from importlib.metadata import version

import numpy as np

from .protocol import DEMONSTRATIONS, HORIZON, SEEDS, STREAM, TASKS, collection_seeds


def make_env(task, seed):
    from metaworld.envs import ALL_V2_ENVIRONMENTS_GOAL_OBSERVABLE

    return ALL_V2_ENVIRONMENTS_GOAL_OBSERVABLE[f"{task}-goal-observable"](seed=seed)


def check_simulator():
    for package, expected in {"metaworld": "2.0.0", "gymnasium": "1.0.0",
                              "mujoco": "3.2.3", "numpy": "1.24.4"}.items():
        if version(package) != expected:
            raise ValueError(f"Simulator requires {package}=={expected}; see README.md")


def step_env(env, action):
    obs, reward, terminated, truncated, info = env.step(action)
    if env._did_see_sim_exception or not np.isfinite(reward):
        raise RuntimeError("Meta-World reported a simulator error")
    return obs, bool(info["success"]), terminated or truncated


def check_observation(obs):
    if obs.shape != (39,) or not np.isfinite(obs).all():
        raise ValueError("Expected a finite 39-dimensional goal-observable state")


def initial_vector(env):
    vector = np.asarray(env._last_rand_vec).copy()
    if vector.ndim != 1 or not np.isfinite(vector).all():
        raise ValueError("Invalid Meta-World reset vector")
    return vector


def stage_path(root, seed, stage):
    return root / f"seed_{seed}" / f"stage_{stage}.npz"


def collect(root, seed):
    check_simulator()
    from metaworld.policies import SawyerPickPlaceV2Policy, SawyerPushV2Policy, SawyerReachV2Policy

    experts = dict(zip(TASKS, (SawyerReachV2Policy, SawyerPushV2Policy, SawyerPickPlaceV2Policy)))
    (root / f"seed_{seed}").mkdir(parents=True, exist_ok=False)
    for stage, task in enumerate(STREAM):
        observations = np.empty((DEMONSTRATIONS, HORIZON, 39), dtype=np.float64)
        actions = np.empty((DEMONSTRATIONS, HORIZON, 4), dtype=np.float32)
        initializations = []
        seeds = list(collection_seeds(seed, stage))
        for episode, episode_seed in enumerate(seeds):
            env = make_env(task, episode_seed)
            try:
                expert = experts[task]()
                obs, _ = env.reset()
                initializations.append(initial_vector(env))
                for step in range(HORIZON):
                    check_observation(obs)
                    action = np.clip(expert.get_action(obs), -1.0, 1.0).astype(np.float32)
                    if action.shape != (4,) or not np.isfinite(action).all():
                        raise ValueError("Invalid expert action")
                    observations[episode, step] = obs
                    actions[episode, step] = action
                    obs, _, done = step_env(env, action)
                    if done and step != HORIZON - 1:
                        raise ValueError(f"Early termination for {task}, seed {episode_seed}")
            finally:
                env.close()
        # 每次出现保留全部轨迹，包括未成功的专家轨迹。
        np.savez_compressed(stage_path(root, seed, stage), observations=observations,
                            actions=actions, seeds=seeds, initializations=initializations)
        print(f"Collected seed {seed}, stage {stage} ({task})", flush=True)


def load_stage(root, seed, stage, *, actions=False):
    path = stage_path(root, seed, stage)
    with np.load(path, allow_pickle=False) as data:
        obs = data["observations"]
        if obs.shape != (DEMONSTRATIONS, HORIZON, 39) or obs.dtype != np.float64 or not np.isfinite(obs).all():
            raise ValueError(f"Invalid expert observations: {path}")
        if not actions:
            return obs[:, :, :3]
        act = data["actions"]
        if (act.shape != (DEMONSTRATIONS, HORIZON, 4) or act.dtype != np.float32
                or not np.isfinite(act).all() or np.abs(act).max() > 1):
            raise ValueError(f"Invalid expert actions: {path}")
        return obs.reshape(-1, 39).astype(np.float32), act.reshape(-1, 4)


def collection_initializations(root):
    inits = {task: set() for task in TASKS}
    for seed in SEEDS:
        for stage, task in enumerate(STREAM):
            path = stage_path(root, seed, stage)
            with np.load(path, allow_pickle=False) as data:
                if data["seeds"].tolist() != list(collection_seeds(seed, stage)):
                    raise ValueError(f"Unexpected collection seeds: {path}")
                vectors = data["initializations"]
            if vectors.ndim != 2 or len(vectors) != DEMONSTRATIONS or not np.isfinite(vectors).all():
                raise ValueError(f"Invalid reset vectors: {path}")
            for row in vectors:
                key = tuple(row)
                if key in inits[task]:
                    raise ValueError(f"Duplicate {task} collection initialization: {path}")
                inits[task].add(key)
    return inits
