from statistics import mean

from .protocol import (DATA_SEED, METHODS, PROTOCOL, SEEDS, STREAM, UPDATES,
                       evaluation_seeds, mean_sd, read_json)


def read_cell(path, task, initializations):
    result = read_json(path)
    episodes = result["episodes"]
    if (result["task"] != task or [e["seed"] for e in episodes] != list(evaluation_seeds(task))
            or [e["initialization"] for e in episodes] != initializations[task]):
        raise ValueError(f"Unexpected task or test episode identities: {path}")
    anytime, final = [], []
    for e in episodes:
        any_success, final_success = e["any_time_success"], e["final_step_success"]
        if type(any_success) is not bool or type(final_success) is not bool or final_success > any_success:
            raise ValueError(f"Invalid rollout success flags: {path}")
        anytime.append(any_success)
        final.append(final_success)
    return {"any_time": mean(anytime), "final_step": mean(final)}


def summarize(root):
    methods = {}
    common_test = None
    for method in METHODS:
        runs = []
        for seed in SEEDS:
            directory = root / method / f"seed_{seed}"
            run = read_json(directory / "run.json")
            actual = tuple(run[k] for k in ("protocol", "method", "training_seed", "data_seed", "updates_per_stage"))
            if actual != (PROTOCOL, method, seed, DATA_SEED, UPDATES):
                raise ValueError(f"Incompatible or incomplete experiment run: {directory}")
            test = read_json(directory / "test_initializations.json")
            if common_test is not None and test != common_test:
                raise ValueError(f"Test initializations differ between runs: {directory}")
            common_test = test
            cells = [[read_cell(directory / f"stage_{stage}" / f"occurrence_{occ}.json", STREAM[occ], test)
                      for occ in range(stage + 1)] for stage in range(len(STREAM))]
            assignments = run["assignments"]
            size = run["final_capacity"]
            runs.append({"training_seed": seed, "assignments": assignments, "copy_count": size["copy_count"],
                         "policy_tensor_bytes": size["policy_tensor_bytes"], "evaluation_cells": sum(map(len, cells)),
                         "min_any_time_success_percent_across_cells": 100 * min(c["any_time"] for row in cells for c in row),
                         "any_time_success_percent": 100 * mean(c["any_time"] for c in cells[-1]),
                         "final_step_success_percent": 100 * mean(c["final_step"] for c in cells[-1])})
        methods[method] = {"runs": runs, **{
            key: mean_sd(run[key] for run in runs) for key in (
                "copy_count", "policy_tensor_bytes", "any_time_success_percent", "final_step_success_percent")}}
        methods[method]["policy_tensor_mb"] = methods[method]["policy_tensor_bytes"]["mean"] / 1_000_000
    default, baseline = methods["selfnorm"], methods["always_new"]
    return {"methods": methods, "policy_tensor_reduction_percent": 100 * (
                1 - default["policy_tensor_mb"] / baseline["policy_tensor_mb"]),
            "final_step_gap_percentage_points": (baseline["final_step_success_percent"]["mean"]
                                                  - default["final_step_success_percent"]["mean"])}
