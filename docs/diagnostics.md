# Navigation diagnostics

**English** | [简体中文](diagnostics.zh-CN.md)

All commands below run from the release root. They read `.pt` demonstrations from a directory containing `simpletown/` and `amazeville/` and write to a new output directory. Outputs are never written beside the input demonstrations. Use one CPU thread for comparable timings.

```bash
export DATA=/path/to/godot-data
export OUT=/path/to/release-diagnostics
export PYTHONPATH="$PWD/python:$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
```

## A. Signal separability

This is a CPU-only, no-policy diagnostic. It loads the first 250 files in each of the five SimpleTown mazes used by ST1, computes action, occupancy, observation-moment, and goal signatures, and reports pooled leave-one-half-out nearest-prototype accuracy and five-by-five distance matrices.

```bash
python -m analysis.separability --data-root "$DATA" --output "$OUT/A"
```

`A/results.json` contains `setup` and `signatures.{action,occupancy,obs_latent,goal}`. Each signature records `dim`, `pooled_acc_by_k` for K in 1, 5, 10, 25, and 50, and `task_distance_matrix`. The calculation is independent of any stored result JSON.

## B. LOSO routing and calibration

The split generator first creates the same occurrence-disjoint episode IDs used by the routing study. Leave-one-stream-out candidate thresholds are selected on ST1 and AV1 using seeds 100 and 200, then evaluated on seed 300 and applied to AV2. AV2 is not used to choose a threshold.

```bash
python -m analysis.loso --data-root "$DATA" --output "$OUT/B" \
  --protocol equal_k25 --target amazeville_topological_2
```

Useful checks are the generated `plan.json`, `thresholds.csv`, `target_per_seed.csv`, and `results.json`. The route rows retain centers, bootstrap radii, decisions, copy counts, pairwise F1, false merges and false splits. The protocol supports `equal_k4`, `equal_k8`, `equal_k16`, `equal_k25`, `equal_k33`, `equal_max`, and `natural_all`; `equal_k33` is capped by the available episodes on AV1.

## Additional offline diagnostics

Create a protocol-specific, mutually exclusive episode plan before training:

```bash
python -m analysis.splits --data-root "$DATA" --output "$OUT/splits-k25" --protocol disjoint-k25
python -m analysis.splits --data-root "$DATA" --output "$OUT/splits-long" --protocol balanced-25
```

The plan is passed to the training entry point with `scripts/train.py --protocol disjoint-k25 --stream av2 --method occroute --seed 100 --split "$OUT/splits-k25/episode_selection_plan.json"`. The `balanced-25` plan uses 50 episodes per occurrence and exhausts the five 250-episode mazes.

The following diagnostics do not train a policy or start Godot:

```bash
python -m analysis.standard --data-root "$DATA" --output "$OUT/standard"
python -m analysis.nested --data-root "$DATA" --output "$OUT/nested"
python -m analysis.disjoint_diagnosis --data-root "$DATA" --output "$OUT/disjoint"
python -m analysis.coverage --data-root "$DATA" --output "$OUT/coverage"
python -m analysis.robustness --data-root "$DATA" --output "$OUT/robustness"
```

`standard` checks duplicate-set routes and episode- versus transition-weighted occupancy on repeated full datasets. `nested` reports K-dependent radii and routes. `disjoint_diagnosis` reports the five-partition gamma 1.5/2.0 controls. `coverage` reports five held-out support/calibration/test splits and prefix versus uniform step coverage. `robustness` reports order permutations, clipping, matched support, coordinate stress, parameter sensitivity, prototype alternatives, comparator routing, radius distributions, and in-memory boundary timing. Timing excludes file I/O, records CPU thread count, and should be compared only on the same hardware.

`analysis.affinity` is optional because it needs stage checkpoints. It uses the actual source-stage checkpoint and episode selection for each development stream and does not load a target-stream checkpoint:

```bash
python -m analysis.affinity --data-root "$DATA" --output "$OUT/affinity" \
  --protocol disjoint-k25 --runs /path/to/training-output
```

For the standard HBC-adapted affinity calibration, use `--protocol standard` after training standard `tsn-core` source policies on ST1 and AV1. For `disjoint-k25`, first train the K25 `occroute` source policies on those two streams. Both calibrations use training seeds 100 and 200 to fit the threshold and seed 300 for validation. The output records the action conditioning, selected IDs, source checkpoint paths relative to the supplied run root, fit thresholds, and validation scores. Use the thresholds in `results.json` to check the working points in the public training recipes.

## Recomputing inline claims

The JSON and CSV files are intentionally calculation products, not paper snapshots. The separability claims come from `A/results.json`; LOSO values and per-seed copies come from `B/results.json`; the disjoint-coverage table comes from `disjoint/results.json`; held-out AUROC and step-coverage claims come from `coverage/identity_aggregate.csv` and `coverage/trajectory_coverage_aggregate.csv`; radius and boundary-time claims come from `robustness/results.json`; mask and policy-payload claims come from `reporting` after a user-supplied training run. No diagnostic command supplies a success rate or model byte count as a constant.

These diagnostics produce routing and descriptor metrics. They do not train or evaluate a navigation policy. For success, forgetting and retained payload, use the [training and reporting commands](reproduction.md#reporting).
