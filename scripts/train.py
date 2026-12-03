"""Train a single paper configuration from scratch, including stage-by-task evaluation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from omegaconf import OmegaConf
from offbench.data.streams import STREAM_NAMES, STREAMS

CONFIGS = ROOT / "configs"


def recipes():
    return {(p.parent.name, p.stem): p for p in CONFIGS.glob("*/*.yaml")}


def compose(protocol, stream, method, seed, *, budget=None):
    path = recipes().get((protocol, method))
    if path is None:
        raise ValueError("Unknown protocol/method combination; see --list")
    recipe = OmegaConf.load(path)
    variant = recipe.streams.get(stream)
    if variant is None or seed not in variant.seeds:
        raise ValueError("Unknown stream/seed for this recipe; see --list")
    cfg = OmegaConf.merge(OmegaConf.load(CONFIGS / "training.yaml"), recipe.defaults,
                          variant.overrides, variant.get("seed_overrides", {}).get(str(seed), {}),
                          {"method": method, "training_seed": seed, "stream": STREAM_NAMES[stream],
                           "environment": STREAM_NAMES[stream].split("_")[0], "copy_budget": budget})
    OmegaConf.resolve(cfg)
    for key in ("method", "training_seed", "stream", "environment", "copy_budget"):
        del cfg[key]
    return cfg


def matched_budget(path, stream, seed, split):
    # 从本次相同划分和种子的参照运行读出实际路由，不预置副本数。
    manifest = json.loads((path / "run_manifest.json").read_text())
    cfg = manifest["cfg"]
    if (cfg["stream_name"], cfg["seed"], cfg["agent_cfg"]["agent_id"], cfg["study_type"]) != (
            STREAM_NAMES[stream], seed, "occroute-tuned", "disjoint-k25"):
        raise ValueError("Expected the corresponding tuned self-normalized reference run")
    audit = json.loads((path / "episode_selection.json").read_text())
    expected = json.loads(split.read_text())["streams"][STREAM_NAMES[stream]]["seeds"][str(seed)]["tasks"]
    if any(audit[str(i)]["episode_ids"] != task["episode_ids"] for i, task in enumerate(expected)):
        raise ValueError("Reference run used different episodes")
    route = json.loads((path / "route.json").read_text())["route"]
    if len(route) != len(STREAMS[stream]) or json.loads((path / "run_status.json").read_text())["status"] != "completed":
        raise ValueError("Reference run is incomplete")
    return len(set(route))


def validate_split(path, stream, seed, budget, data_root):
    tasks = json.loads(path.read_text())["streams"][STREAM_NAMES[stream]]["seeds"][str(seed)]["tasks"]
    if len(tasks) != len(STREAMS[stream]):
        raise ValueError("Incorrect number of task occurrences in split")
    seen = {}
    for i, (row, task) in enumerate(zip(tasks, STREAMS[stream])):
        ids = row["episode_ids"]
        env = task.episodes_db_cfg.env
        used = seen.setdefault(env, set())
        if (row["task_idx"] != i or row["env"] != env or len(ids) != budget or len(set(ids)) != budget
                or used.intersection(ids) or hashlib.sha256(",".join(ids).encode()).hexdigest() != row["episode_ids_sha256"]):
            raise ValueError(f"Incorrect or overlapping selection at task {i + 1}")
        files = {p.stem for p in data_root.joinpath(*env.split("-")).glob("*.pt")}
        if not files.issuperset(ids):
            raise ValueError(f"Unknown episode IDs for {env}")
        used.update(ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="List registered protocol/stream/method/seed combinations")
    parser.add_argument("--protocol", default="standard")
    parser.add_argument("--stream", choices=STREAMS, default="st1")
    parser.add_argument("--method", default="occroute")
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--data-root", type=Path, default=ROOT / "datasets/godot")
    parser.add_argument("--godot-root", type=Path, default=ROOT / "resources/godot")
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs")
    parser.add_argument("--port-start", type=int, default=18000)
    parser.add_argument("--split", type=Path, help="Explicit episode selection for disjoint protocols")
    parser.add_argument("--reference-run", type=Path, help="New same-seed occroute-tuned run, required by matched controls")
    parser.add_argument("--threshold", type=float, help="Working point computed by a development calibration")
    parser.add_argument("--resolve-only", action="store_true", help="Print the recipe without training or loading data")
    args = parser.parse_args()
    if args.list:
        for (proto, method), path in sorted(recipes().items()):
            for stream, variant in OmegaConf.load(path).streams.items():
                print(proto, stream, method, *variant.seeds)
        return
    disjoint = args.protocol in ("disjoint-k25", "balanced-25")
    matched = args.method in ("action-matched", "random-matched")
    if disjoint and args.split is None and not args.resolve_only:
        parser.error("This protocol requires --split")
    if args.split and not disjoint:
        parser.error("This protocol uses the standard data; do not supply --split")
    if args.reference_run and (not matched or not args.split):
        parser.error("--reference-run requires a matched control and --split")
    if matched and not args.reference_run and not args.resolve_only:
        parser.error("Matched controls require --reference-run")
    budget = matched_budget(args.reference_run, args.stream, args.seed, args.split) if args.reference_run else None
    cfg = compose(args.protocol, args.stream, args.method, args.seed, budget=budget)
    cfg.study_type = args.protocol
    cfg.algo_cfg.eval_reset_args.port_start = args.port_start
    if args.threshold is not None:
        p = cfg.agent_cfg.policy_cfg
        if "affinity_threshold" in p:
            p.affinity_threshold = args.threshold
        elif p.get("use_occ_routing") and p.get("occ_routing_signal", "occupancy") not in ("oracle", "random_budget"):
            p["occ_self_normalized_gamma" if p.get("use_occ_self_normalized") else "occ_threshold"] = args.threshold
        else:
            parser.error("No calibrated threshold for this method")
    if args.split:
        cfg.algo_cfg.episode_selection_manifest = str(args.split.resolve())
        cfg.algo_cfg.episode_selection_stream = cfg.stream_name
    if args.resolve_only:
        print(OmegaConf.to_yaml(cfg, resolve=True), end="")
        return
    data, godot, output = [p.expanduser().resolve() for p in (args.data_root, args.godot_root, args.output_root)]
    run = (output / args.protocol / args.stream / args.method / f"seed_{args.seed}").resolve()
    if not run.is_relative_to(output) or any(output.is_relative_to(p) or run.is_relative_to(p) for p in (data, godot)):
        parser.error("Outputs must be separate from the input assets")
    from check_resources import check_assets
    issues = check_assets(data, ["st1" if args.stream == "st25" else args.stream], godot)
    if issues:
        parser.error("\n".join(issues))
    if args.split:
        validate_split(args.split, args.stream, args.seed, 25 if args.protocol == "disjoint-k25" else 50, data)
    cfg.algo_cfg.run_directory = str(run)
    runtime = output / "runtime"
    if runtime.resolve() != runtime or any(runtime.is_relative_to(p) for p in (data, godot)):
        parser.error("Runtime files must stay inside the output root")
    os.environ.update(OFFBENCH_DATA_ROOT=str(data), OFFBENCH_GODOT_ROOT=str(godot),
                      OFFBENCH_RUN_ROOT=str(output), OFFBENCH_GODOT_RUNTIME_ROOT=str(runtime),
                      PYTHONPATH=str(ROOT / "python"))
    from offbench.data.agents_db.pytorch import PytorchAgentsDB
    from offbench.data.loggers import TensorBoardLogger
    from offbench.utils.imports import get_class
    from offbench.utils.run_state import initialize_run, mark_run_failed, mark_run_completed
    tasks = STREAMS[args.stream]
    run.mkdir(parents=True, exist_ok=False)
    runtime.mkdir(parents=True, exist_ok=True)
    initialize_run(run, cfg, setting="continual", script_path="scripts/train.py", extra={"num_tasks": len(tasks)})
    logger = TensorBoardLogger(directory=str(run / "logs"), prefix=None, max_cache_size=1000)
    try:
        logger.log_params(cfg)
        algorithm = get_class(cfg.algo_cfg.algorithm)
        previous = None
        for idx in range(len(tasks)):
            current = PytorchAgentsDB(str(run / f"agents_db_@_T{idx + 1}"))
            agent = algorithm.run(algo_cfg=cfg.algo_cfg, task_idx=idx, tasks_cfg=tasks,
                                  agent_cfg=cfg.agent_cfg, previous_agents_db=previous,
                                  current_agents_db=current, logger=logger, verbose=cfg.verbose)
            assignments = getattr(agent._policy, "_task_to_copy", {})
            if set(assignments) == set(range(idx + 1)):
                (run / "route.json").write_text(json.dumps({"route": [int(assignments[i]) for i in range(idx + 1)]}) + "\n")
            previous = current
    except BaseException as error:
        mark_run_failed(run, error)
        raise
    finally:
        logger.close()
    mark_run_completed(run)


if __name__ == "__main__":
    main()
