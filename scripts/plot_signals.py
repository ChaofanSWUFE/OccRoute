"""Render the main paper's trajectory illustration and signal diagnostics."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import numpy as np
import torch

COLORS = ("#0072B2", "#AD7000", "#009E73", "#AC4682")
MARKERS = ("o", "s", "^", "D")


def plot_diagnostics(record, output):
    signatures = record["signatures"]
    fig, ax = plt.subplots(figsize=(4.7, 3.1), layout="constrained")
    for key, label, color, marker in zip(("occupancy", "obs_latent", "action", "goal"),
            ("Occupancy", "Latent", "Action", "Goal"), COLORS, MARKERS):
        acc = signatures[key]["pooled_acc_by_k"]
        ks = sorted(map(int, acc))
        ax.plot(ks, [acc[str(k)] for k in ks], label=label, color=color, marker=marker)
    ax.axhline(record["setup"]["chance_acc"], ls=":", color="black", label="Chance")
    ax.set(xlabel="Episodes per signature (K)", ylabel="Task-ID accuracy", xscale="log", ylim=(0, 1.03))
    ax.set_xticks(ks)
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.legend(frameon=False, ncol=2)
    fig.savefig(output / "fig_signal_separability.pdf")
    plt.close(fig)

    labels = [m.replace("maze_", "m") for m in record["setup"]["mazes"]]
    fig, axes = plt.subplots(1, 2, figsize=(8.1, 3.5), layout="constrained")
    for ax, key in zip(axes, ("occupancy", "action")):
        matrix = np.maximum(signatures[key]["task_distance_matrix"], 0.)
        image = ax.imshow(matrix, cmap="Blues", vmin=0.)
        ax.set(xticks=range(len(labels)), yticks=range(len(labels)), xticklabels=labels,
               yticklabels=labels, xlabel=key.capitalize() + " cosine distance")
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                    color="white" if value > .55 * matrix.max() else "black")
        fig.colorbar(image, ax=ax, shrink=.75)
    fig.savefig(output / "fig_signal_distance_heatmap.pdf")
    plt.close(fig)


def hero_episode(path):
    episode = torch.load(path, map_location="cpu", weights_only=False)
    motion = [np.asarray(episode["action/" + k], dtype=np.float32).mean()
              for k in ("move_forwards", "move_backwards", "move_left", "move_right", "run", "jump")]
    rotation = np.angle(np.exp(1j * np.asarray(episode["action/rotation"], dtype=np.float64).ravel()))
    hist, _ = np.histogram(rotation, bins=8, range=(-np.pi, np.pi))
    return np.r_[motion, hist / hist.sum()], np.asarray(episode["observation/pos"].squeeze(0))


def plot_hero(data_root, output):
    mazes = (0, 2, 7)
    groups = []
    for maze in mazes:
        files = sorted((data_root / "simpletown" / f"maze_{maze}").glob("*.pt"))
        if len(files) != 250:
            raise ValueError(f"Expected 250 episodes for SimpleTown maze {maze}; found {len(files)}")
        groups.append([hero_episode(f) for f in files])
    positions = np.concatenate([p for group in groups for _, p in group])
    axes = np.argsort(positions.var(axis=0))[::-1][:2]
    lo, hi = positions[:, axes].min(axis=0), positions[:, axes].max(axis=0)
    pad = .03 * np.maximum(hi - lo, 1e-6)
    bounds = np.column_stack((lo-pad, hi+pad))
    rng = np.random.default_rng(0)
    fig = plt.figure(figsize=(5.6, 4.4), layout="constrained")
    grid = fig.add_gridspec(2, 3)
    action_ax = fig.add_subplot(grid[0, :])
    prototypes = {"action": [], "occupancy": []}
    for i, (maze, group) in enumerate(zip(mazes, groups)):
        action = np.mean([a for a, _ in group], axis=0)
        prototypes["action"].append(action)
        action_ax.plot(action, marker=MARKERS[i], ms=4, color=COLORS[i], label=f"Maze {maze}")
        tracks = [p[:, axes] for _, p in group]
        x, y = np.concatenate(tracks).T
        counts = np.histogram2d(x, y, bins=12, range=bounds)[0]
        prototypes["occupancy"].append((counts / counts.sum()).ravel())
        display = np.histogram2d(x, y, bins=40, range=bounds)[0]
        peak = max(np.percentile(display[display > 0], 99), .5 * display.max())
        ax = fig.add_subplot(grid[1, i])
        ax.imshow((np.clip(display / peak, 0, 1) ** .42).T, origin="lower", extent=bounds.ravel(), cmap="Blues")
        for j in rng.choice(len(tracks), size=16, replace=False):
            ax.plot(*tracks[j].T, lw=.55, alpha=.4, color=COLORS[i])
        ax.set(xlim=bounds[0], ylim=bounds[1], xticks=[], yticks=[], title=f"Maze {maze}")
    action_ax.set(xlabel="Action component", ylabel="Action signature")
    action_ax.set_xticks([0, 5, 6, 13], ["fwd", "jump", "rot₀", "rot₇"])
    action_ax.legend(frameon=False, ncol=3)
    fig.savefig(output / "fig_hero_panel_a.pdf")
    plt.close(fig)
    distances = {k: float(np.mean([1 - a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
                                     for a, b in combinations(values, 2)])) for k, values in prototypes.items()}
    (output / "hero_distances.json").write_text(json.dumps(distances, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signals", type=Path, help="results.json generated by analysis.separability")
    parser.add_argument("--data-root", type=Path, help="Raw episode root; renders the introductory panel")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not args.signals and not args.data_root:
        parser.error("Supply --signals, --data-root, or both")
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams["pdf.fonttype"] = 42
    if args.signals:
        plot_diagnostics(json.loads(args.signals.read_text()), args.output)
    if args.data_root:
        plot_hero(args.data_root, args.output)


if __name__ == "__main__":
    main()
