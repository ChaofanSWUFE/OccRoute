"""Generate a selected paper product from local training outputs."""

import argparse
import json
from pathlib import Path
from .runs import record, success_matrix, fwt, protocol, stats
from .products import (
    combinations,
    assemble,
    stream_table,
    interference_plot,
    write_json,
    SEEDS,
)
from .diagnostics import interference, inference_time, measure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "target",
        choices=[
            "single",
            "stream-table",
            "capacity-figure",
            "standard",
            "signal-ablation",
            "disjoint-k25",
            "balanced-25",
            "hierarchical",
            "oracle-budget",
            "fwt",
            "packing",
            "interference",
            "latency",
        ],
    )
    parser.add_argument("--runs", type=Path, required=True, help="Training output root")
    parser.add_argument(
        "--out", type=Path, required=True, help="Separate report directory"
    )
    parser.add_argument("--protocol", default="standard")
    parser.add_argument("--stream", default="st1")
    parser.add_argument("--method", default="occroute")
    parser.add_argument("--seed", type=int, default=100)
    a = parser.parse_args()
    out = a.out.resolve()
    root = a.runs.resolve()
    if out == root or out.is_relative_to(root):
        parser.error("Use a report directory outside the training output root")
    out.mkdir(parents=True, exist_ok=True)
    target = a.target

    def run(p, s, m, seed):
        return root / p / s / m / f"seed_{seed}"

    def checked(p, s, m, seed):
        path = run(p, s, m, seed)
        cfg = json.loads((path / "run_manifest.json").read_text())["cfg"]
        from .runs import STREAM_NAMES

        if (
            cfg["study_type"],
            cfg["stream_name"],
            cfg["agent_cfg"]["agent_id"],
            cfg["seed"],
        ) != (p, STREAM_NAMES[s], m, seed):
            raise ValueError(
                f"{path}: requested combination differs from the run manifest"
            )
        if json.loads((path / "run_status.json").read_text())["status"] != "completed":
            raise ValueError(f"{path}: training not complete")
        return path

    if target == "stream-table":
        stream_table(out)
        return
    if target == "single":
        key = (a.protocol, a.stream, a.method, a.seed)
        write_json(out / "run.json", record(checked(*key), *key))
        return
    if target == "interference":
        d = interference(
            {m: checked("standard", "st1", m, 100) for m in ("finetune", "replay")}
        )
        write_json(out / "interference.json", d)
        interference_plot(d, out)
        return
    if target == "packing":
        rows = [
            measure(checked(p, s, "occroute", seed), out / f"{s}_seed{seed}.npz")
            for p, s in [("standard", "av2"), ("balanced-25", "st25")]
            for seed in SEEDS
        ]
        write_json(out / "packing.json", rows)
        summary = {}
        for n in (8, 25):
            selected = [r for r in rows if r["tasks"] == n]
            per = [r["groups"]["per_task"] for r in selected]
            summary[n] = {
                k: stats([g[k] / 2**20 for g in per])
                for k in ("original_array_bytes", "packed_payload_bytes")
            }
            summary[n]["reduction_factor"] = stats(
                [g["array_payload_reduction"] for g in per]
            )
            summary[n]["verified_tensors"] = sum(
                r["verified_binary_tensors"] for r in selected
            )
        write_json(out / "packing_summary.json", summary)
        return
    if target == "latency":
        write_json(
            out / "inference.json",
            inference_time(checked("standard", "st1", "occroute-fixed", 100)),
        )
        return
    if target == "fwt":
        rows = []
        summary = {}
        for st in ("st1", "av1"):
            values = []
            for seed in SEEDS:
                paths = [
                    checked("standard", st, m, seed) for m in ("occroute", "scratch-1")
                ]
                cfg = [
                    json.loads((p / "run_manifest.json").read_text())["cfg"]
                    for p in paths
                ]
                if protocol(cfg[0]) != protocol(cfg[1]):
                    raise ValueError(f"FWT protocol mismatch: {st} seed {seed}")
                row = fwt(*(success_matrix(p, 8) for p in paths))
                values.append(row)
                rows.append(dict(stream=st, seed=seed, **row))
            summary[st] = {k: stats([r[k] for r in values]) for k in values[0]}
        write_json(out / "fwt.json", dict(pairs=rows, summary=summary))
        return
    keys = combinations(target)
    missing = [
        str(run(*k)) for k in keys if not (run(*k) / "run_manifest.json").is_file()
    ]
    if missing:
        parser.error("Missing training manifests:\n" + "\n".join(missing))
    rows = [record(checked(*k), *k) for k in keys]
    write_json(out / "runs.json", rows)
    assemble(target, rows, out)


if __name__ == "__main__":
    main()
