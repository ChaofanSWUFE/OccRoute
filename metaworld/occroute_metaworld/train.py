import os
import subprocess

import numpy as np
import torch
from torch.nn.functional import mse_loss

from .data import load_stage
from .evaluate import features
from .protocol import (BATCH_SIZE, DATA_SEED, LEARNING_RATE, PROTOCOL, STREAM, UPDATES, read_json,
                       write_json)
from .routing import Router, describe, grid_from_first_occurrence
from .sparse import (begin_occurrence, build_model, collect_masks, payload, protected_step, save_policy,
                     union_masks)


def simulator(python, *args):
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    # 不解析虚拟环境中的 Python 符号链接，否则可能绕过独立模拟器环境。
    subprocess.run([str(python.absolute()), "-E", "-B", "-m", "occroute_metaworld", *map(str, args)],
                   env=env, check=True)


def train(data, run, method, seed, device, sim_python):
    output = run / method / f"seed_{seed}"
    output.mkdir(parents=True, exist_ok=False)
    preflight = output / "test_initializations.json"
    simulator(sim_python, "check-test", "--data", data, "--output", preflight)
    initializations = read_json(preflight)
    torch.set_num_threads(1)
    router = Router()
    grid = None
    if method == "selfnorm":
        grid = grid_from_first_occurrence(load_stage(data, DATA_SEED, 0))
    copies, occupied, contexts, assignments = {}, {}, [], []
    for stage, task in enumerate(STREAM):
        if method == "selfnorm":
            positions = load_stage(data, DATA_SEED, stage)
            copy = router.commit(*describe(positions, grid, DATA_SEED, stage))
        else:
            copy = stage
        assignments.append(copy)
        if copy not in copies:
            copies[copy], occupied[copy] = build_model(device, seed), []
        model = copies[copy]
        torch.manual_seed(seed + stage)
        begin_occurrence(model, occupied[copy], stage)
        raw, actions = load_stage(data, DATA_SEED, stage, actions=True)
        feat = features(raw)
        delta = feat[:, -3:]
        mean = np.concatenate((raw.mean(0), delta.mean(0)))
        std = np.concatenate((np.maximum(raw.std(0), 1e-3), np.maximum(delta.std(0), 1e-3)))
        x = torch.as_tensor((feat - mean) / std, device=device)
        y = torch.as_tensor(actions, device=device)
        optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
        generator = torch.Generator(device=device).manual_seed(seed + stage)
        for _ in range(UPDATES):
            indices = torch.randint(len(x), (BATCH_SIZE,), generator=generator, device=device)
            loss = mse_loss(model(x[indices]), y[indices])
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite training loss: {method}, seed {seed}, stage {stage}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            protected_step(model, optimizer, occupied[copy])
        masks = collect_masks(model)
        occupied[copy] = union_masks(occupied[copy], masks)
        contexts.append({"copy": copy, "masks": masks, "mean": mean, "std": std, "probe": raw[:192].copy()})
        folder = output / f"stage_{stage}"
        folder.mkdir()
        print(f"{method}, seed {seed}, stage {stage} ({task}), copy {copy}: evaluating {stage + 1} contexts",
              flush=True)
        for occurrence, context in enumerate(contexts):
            policy = folder / f"occurrence_{occurrence}_policy.npz"
            save_policy(copies[context["copy"]], context["masks"], context["mean"], context["std"],
                        context["probe"], policy)
            result = folder / f"occurrence_{occurrence}.json"
            eval_task = STREAM[occurrence]
            simulator(sim_python, "evaluate", "--model", policy, "--task", eval_task, "--output", result)
            episodes = read_json(result)["episodes"]
            if [e["initialization"] for e in episodes] != initializations[eval_task]:
                raise ValueError(f"Test initializations changed: {result}")
    write_json(output / "run.json", dict(protocol=PROTOCOL, method=method, training_seed=seed,
                                         data_seed=DATA_SEED, updates_per_stage=UPDATES,
                                         device=str(device), torch_version=torch.__version__,
                                         numpy_version=np.__version__, assignments=assignments,
                                         final_capacity=payload(copies, contexts, router)))
