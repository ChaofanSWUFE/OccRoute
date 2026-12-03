import numpy as np

from .data import (check_observation, check_simulator, collection_initializations,
                   initial_vector, make_env, step_env)
from .protocol import HORIZON, TASKS, evaluation_seeds, write_json


def features(observations):
    observations = np.asarray(observations, dtype=np.float32)
    return np.concatenate((observations, observations[..., -3:] - observations[..., :3]), axis=-1)


def predict(parameters, observations):
    x = (features(observations) - parameters["obs_mean"]) / parameters["obs_std"]
    for i in range(3):
        x = x @ parameters[f"weight_{i}"].T + parameters[f"bias_{i}"]
        if i < 2:
            x = (x - x.mean(axis=-1, keepdims=True)) / np.sqrt(
                x.var(axis=-1, keepdims=True) + float(parameters[f"ln_eps_{i}"]))
            x = np.maximum(x * parameters[f"ln_weight_{i}"] + parameters[f"ln_bias_{i}"], 0)
    return np.tanh(x)


def check_test_initializations(data, output):
    check_simulator()
    seen = collection_initializations(data)
    test = {}
    for task in TASKS:
        test[task] = []
        for seed in evaluation_seeds(task):
            env = make_env(task, seed)
            try:
                env.reset()
                initial = tuple(initial_vector(env))
                if initial in seen[task]:
                    raise ValueError(f"Repeated initialization in {task}, seed {seed}")
                seen[task].add(initial)
                test[task].append(list(initial))
            finally:
                env.close()
    write_json(output, test)


def evaluate(model_path, task, output):
    check_simulator()
    with np.load(model_path, allow_pickle=False) as data:
        parameters = {key: data[key] for key in data.files}
    np.testing.assert_allclose(predict(parameters, parameters["parity_observations"]),
                               parameters["parity_actions"], rtol=1e-4, atol=1e-5)
    episodes = []
    for seed in evaluation_seeds(task):
        env = make_env(task, seed)
        try:
            obs, _ = env.reset()
            initial = initial_vector(env).tolist()
            any_time = False
            for step in range(HORIZON):
                check_observation(obs)
                action = predict(parameters, obs).astype(np.float32)
                if not np.isfinite(action).all():
                    raise ValueError(f"Non-finite policy action, {task}, seed {seed}")
                obs, last, done = step_env(env, action)
                any_time |= last
                if done and step != HORIZON - 1:
                    raise ValueError(f"Early termination for {task}, seed {seed}")
            episodes.append({"seed": seed, "initialization": initial,
                             "any_time_success": any_time, "final_step_success": last})
        finally:
            env.close()
    write_json(output, {"task": task, "episodes": episodes})
