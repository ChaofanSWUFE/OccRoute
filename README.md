# OccRoute

**English** | [简体中文](README.zh-CN.md)

Research code for **Similarity Is Not Recurrence: Self-Normalized Occupancy Routing for Continual Offline Navigation** (AAAI-27). At a task boundary, OccRoute compares the spatial occupancy of the new demonstrations with stored prototypes to decide whether to reuse a policy copy. The main experiments distinguish recurrence recognition from the effects of allocating additional copies.

## Getting started

Use Linux with the Ubuntu 22.04 simulator build. The navigation experiments use Python 3.10 and PyTorch. Full policy training and evaluation use CUDA. Run the following from this repository's root in a new environment:

```bash
uv venv --python 3.10.18 .venv
uv pip sync --python .venv/bin/python requirements.txt
uv pip install --python .venv/bin/python --no-deps -e .
source .venv/bin/activate
python -m unittest discover -s tests -v
```

Download the [demonstrations and simulator](docs/resources.md) manually. No datasets, pretrained policies, reference result files, or game binaries are distributed with this code.

```bash
python scripts/check_resources.py --data-root datasets/godot --godot-dir resources/godot
```

Start with a [trajectory-only diagnostic](docs/diagnostics.md) if you do not have a GPU or do not want to run the simulator:

```bash
python -m analysis.separability --data-root datasets/godot --output outputs/signals
python scripts/plot_signals.py --signals outputs/signals/results.json --data-root datasets/godot --output outputs/figures
```

To train one full eight-stage policy and evaluate all eight tasks at each boundary:

```bash
python scripts/train.py --protocol standard --stream st1 --method occroute --seed 100 \
  --data-root datasets/godot --godot-root resources/godot --output-root runs
```

This run is a full-budget experiment (roughly 5½ hours in one reference run), not a quick installation check. Use `--resolve-only` to inspect its configuration without training, and `--list` to see the available combinations. Use a separate output directory for a new attempt. The costs of other methods, longer streams and simulator evaluations differ.

## Reproducing individual results

- [Paper-to-experiment guide](docs/reproduction.md): streams, protocols, seeds, data and metrics.
- [Data selection, calibration and routing diagnostics](docs/diagnostics.md).
- [Computing statistics and figures from your runs](docs/reproduction.md#reporting).
- [Six-stage Meta-World experiment](metaworld/README.md): optional, with its own simulator environment; not required for navigation.

## Attribution

The navigation backend, hierarchical policies and demonstration format build on [Continual NavBench](https://github.com/anosubcog9438/continual-nav-bench). See [LICENSE](LICENSE) for the upstream MIT notice. Obtain third-party resources under their respective distribution terms. The action-loss and latent-KL comparisons here adapt TSN-Affinity's criteria to the hierarchical navigation policy. They are not reproductions of the original Decision Transformer implementation.
