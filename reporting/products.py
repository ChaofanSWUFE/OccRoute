"""把同一协议的独立训练种子汇总为论文对应的表格和图。"""

import csv
import json
from itertools import product
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .runs import STREAM_NAMES, STREAMS, stats

SEEDS = (100, 200, 300)
STANDARD = (
    "occroute",
    "occroute-fixed",
    "pnn",
    "hispo",
    "replay",
    "replay-128",
    "affinity-action",
    "affinity-latent",
    "tsn-core",
    "finetune",
    "scratch-n",
)
SIGNALS = ("occroute", "action-moments", "latent-moments", "random", "oracle")
AV2 = (
    "occroute-tuned",
    "occroute",
    "occroute-fixed-tuned",
    "occroute-fixed",
    "random-matched",
    "action-matched",
)


def combinations(target):
    if target == "capacity-figure":
        return list(
            product(
                ("standard",),
                ("av2",),
                [m for m in STANDARD if not m.startswith("affinity-")],
                SEEDS,
            )
        )
    if target == "standard":
        return list(product(("standard",), ("st1", "av1", "av2"), STANDARD, SEEDS))
    if target == "signal-ablation":
        return list(product((target,), ("av1", "st1"), SIGNALS, SEEDS))
    if target == "disjoint-k25":
        return list(product((target,), ("st1", "av1"), SIGNALS[:3], SEEDS)) + list(
            product((target,), ("av2",), AV2, SEEDS)
        )
    if target == "balanced-25":
        return list(product((target,), ("st25",), ("occroute",), SEEDS))
    if target == "hierarchical":
        return list(
            product((target,), ("av1",), ("both", "high-only", "low-only"), SEEDS)
        )
    if target == "oracle-budget":
        return list(product((target,), ("st1", "av1"), SIGNALS[:3], (100,)))
    raise ValueError(target)


def csv_file(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def stream_table(out):
    rows = []
    for stream in ("st1", "av1", "av2"):
        envs = [str(t.episodes_db_cfg.env) for t in STREAMS[STREAM_NAMES[stream]]]
        ids = list(dict.fromkeys(envs))
        rows.append(
            dict(
                stream=stream,
                unique=len(ids),
                recurrence=[i + 1 for i, e in enumerate(envs) if e in envs[:i]],
                maze_sequence=envs,
                oracle_partition=[ids.index(e) for e in envs],
            )
        )
    csv_file(out / "tab_stream_definitions.csv", rows)


def assemble(target, records, out):
    keyed = {(r["protocol"], r["stream"], r["method"], r["seed"]): r for r in records}
    expected = combinations(target)
    missing = [k for k in expected if k not in keyed]
    if missing:
        raise ValueError(f"Missing combinations: {missing}")
    groups = {}
    summary = []
    for p, st, m in dict.fromkeys(k[:3] for k in expected):
        rows = [keyed[k] for k in expected if k[:3] == (p, st, m)]
        g = {}
        for k in (
            "final_success",
            "forgetting",
            "copy_count",
            "retained_bytes",
            "policy_copy_bytes",
            "pairwise_f1",
        ):
            if k in rows[0]:
                g[k] = stats([r[k] for r in rows])
        if "exact_partition" in rows[0]:
            g["exact_count"] = sum(r["exact_partition"] for r in rows)
        groups[st, m] = g
        summary.append(dict(stream=st, method=m, **g))
    write_json(out / "summary.json", summary)

    def ms(st, m, k="final_success", dec=3):
        d = groups[st, m][k]
        return f"{d['mean']:.{dec}f} ± {d['sample_sd']:.{dec}f}"

    if target == "standard":
        rows = []
        streams = ("st1", "av1", "av2")
        for m in STANDARD:
            g = groups["st1", m]
            rows.append(
                dict(
                    method=m,
                    **{st: ms(st, m) for st in streams},
                    copies="/".join(
                        f"{groups[st, m]['copy_count']['mean']:.1f}".removesuffix(".0")
                        for st in streams
                    ),
                    exact=";".join(
                        f"{groups[st, m]['exact_count']}/3" for st in streams
                    )
                    if m in ("occroute", "affinity-action", "affinity-latent")
                    else "--",
                    st1_MiB=f"{g['retained_bytes']['mean'] / 2**20:.1f}",
                )
            )
        csv_file(out / "tab_main_results.csv", rows)
    if target in ("standard", "capacity-figure"):
        fig, ax = plt.subplots(figsize=(6, 4))
        points = []
        for m in STANDARD:
            if m.startswith("affinity-"):
                continue
            g = groups["av2", m]
            x = g["retained_bytes"]["mean"] / 2**20
            y = g["final_success"]["mean"]
            points.append(dict(method=m, MiB=x, success=y))
            ax.scatter(x, y, color="black", marker="*" if m == "occroute" else "o")
            ax.annotate(
                m,
                (x, y),
                xytext=(3, -10 if m in ("scratch-n", "replay") else 4),
                textcoords="offset points",
                fontsize=8,
            )
        ax.margins(0.15)
        ax.set(xlabel="Retained payload (MiB)", ylabel="Final-average success")
        save(fig, out, "fig_capacity_pareto")
        csv_file(out / "fig_capacity_pareto.csv", points)
    elif target == "signal-ablation":
        csv_file(
            out / "tab_signal_ablation.csv",
            [
                dict(
                    signal=m,
                    av1=ms("av1", m),
                    av1_copies=groups["av1", m]["copy_count"]["mean"],
                    st1=ms("st1", m),
                    st1_copies=groups["st1", m]["copy_count"]["mean"],
                )
                for m in SIGNALS
            ],
        )
    elif target == "disjoint-k25":
        csv_file(
            out / "tab_equal_budget_signal.csv",
            [
                dict(
                    stream=st,
                    method=m,
                    success=ms(st, m),
                    F1=ms(st, m, "pairwise_f1"),
                    exact=f"{g['exact_count']}/3",
                    copies=ms(st, m, "copy_count", 1),
                )
                for (st, m), g in groups.items()
            ],
        )
        paired = []
        for m in ("random-matched", "action-matched"):
            for seed in SEEDS:
                a, b = (
                    keyed[target, "av2", method, seed]
                    for method in ("occroute-tuned", m)
                )
                paired.append(
                    dict(
                        method=m,
                        seed=seed,
                        delta_percentage_points=100
                        * (a["final_success"] - b["final_success"]),
                        equal_copies=a["copy_count"] == b["copy_count"],
                        equal_model_bytes=a["policy_copy_bytes"]
                        == b["policy_copy_bytes"],
                    )
                )
        csv_file(out / "matched_seed_differences.csv", paired)
        write_json(
            out / "matched_means.json",
            {
                m: stats(
                    [r["delta_percentage_points"] for r in paired if r["method"] == m]
                )
                for m in ("random-matched", "action-matched")
            },
        )
    elif target == "balanced-25":
        curves = [keyed[target, "st25", "occroute", s]["stages"] for s in SEEDS]
        fields = [
            "policy_copy_bytes",
            "per_task_mask_bytes",
            "retained_bytes",
            "pairwise_f1",
            "copy_count",
        ]
        curve = []
        for j in range(25):
            row = dict(stage=j + 1)
            for k in fields:
                d = stats([c[j][k] for c in curves])
                row.update({k + "_" + key: v for key, v in d.items()})
            curve.append(row)
        csv_file(out / "stage_curves.csv", curve)
        fig, ax = plt.subplots(figsize=(5, 3))

        def line(ax, k, label, style, unit=1):
            y = np.asarray([r[k + "_mean"] for r in curve]) / unit
            sd = np.asarray([r[k + "_sample_sd"] for r in curve]) / unit
            x = np.arange(1, 26)
            ax.plot(x, y, style, color="black", label=label)
            ax.fill_between(x, y - sd, y + sd, color="gray", alpha=0.15)
            ax.set(xlim=(1, 25))
            ax.legend(frameon=False)

        for k, label, style in zip(
            fields[:3],
            ["Policy copies", "Per-task masks", "Total retained"],
            ["--", ":", "-"],
        ):
            line(ax, k, label, style, 2**20)
        ax.set(xlabel="Task occurrences", ylabel="Retained payload (MiB)")
        save(fig, out, "fig_longstream_capacity")
        fig, axes = plt.subplots(2, 1, sharex=True, figsize=(5, 4))
        line(axes[0], fields[3], "Pairwise F1", "-")
        line(axes[1], fields[4], "Copies", "--")
        axes[1].set_xlabel("Task occurrences")
        save(fig, out, "fig_longstream_routing")


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / (name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


def interference_plot(data, out):
    names = ("waypoint_l1", "selection_err", "move_err", "rot_err")
    rows = []
    fig, ax = plt.subplots(figsize=(5, 3))
    for i, m in enumerate(("finetune", "replay")):
        vals = [data[m][k]["mean_change_7"] for k in names]
        rows.extend(dict(method=m, metric=k, change=v) for k, v in zip(names, vals))
        ax.bar(
            np.arange(4) + (i - 0.5) * 0.36,
            vals,
            0.34,
            edgecolor="black",
            color=["gray", "white"][i],
            label=m,
        )
    ax.set_xticks(range(4), ["Waypoint", "Selection", "Move", "Rotation"])
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_ylabel("Mean change in error")
    ax.legend(frameon=False)
    save(fig, out, "fig_interference_localization")
    csv_file(out / "fig_interference_localization.csv", rows)
