# OccRoute: Meta-World experiment

**English** | [简体中文](README.zh-CN.md)

This optional directory reproduces the Meta-World results reported in the paper's *Analysis* section. It is independent of the navigation package, datasets, models and environment. It generates its own demonstrations, learns policies from scratch and computes all reported metrics from the new outputs.

## Install on Linux x86-64

Run the commands below **from this directory**. They use two fresh Python 3.10.18 environments: the simulator uses the original MuJoCo/NumPy versions; policy training uses PyTorch and a separate NumPy version. No rendering or display server is needed. The simulator runs on CPU; the original training used CUDA. `uv` and `curl` are required.

```bash
mkdir -p .work
uv venv --python 3.10.18 .sim-venv
uv venv --python 3.10.18 .train-venv
curl -fL --retry 2 \
  https://codeload.github.com/Farama-Foundation/Metaworld/tar.gz/cca35cff0ec62f1a18b11440de6b09e2d10a1380 \
  -o .work/metaworld-source.tar.gz
uv pip install --python .sim-venv/bin/python .work/metaworld-source.tar.gz -r requirements-simulator.txt
uv pip install --python .train-venv/bin/python --index https://download.pytorch.org/whl/cu130 \
  -r requirements-train.txt
```

The source archive is the public [Meta-World 2.0.0 commit](https://github.com/Farama-Foundation/Metaworld/tree/cca35cff0ec62f1a18b11440de6b09e2d10a1380) used for this experiment. Do not substitute Meta-World V3. For unit tests without a CUDA-capable GPU, use `https://download.pytorch.org/whl/cpu` instead of the CUDA index. `--device cpu` also runs the same policy protocol without CUDA, but need not reproduce the same learned weights or closed-loop success rates.

## Generate demonstrations and reproduce the routing results

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
SIM=.sim-venv/bin/python
TRAIN=.train-venv/bin/python
for seed in 100 200 300; do
  "$SIM" -E -B -m occroute_metaworld collect --data .work/data --seed "$seed" || break
done
"$SIM" -E -B -m occroute_metaworld route --data .work/data --output .work/routing.json
"$SIM" -E -B -m occroute_metaworld check-test --data .work/data --output .work/test-initializations.json
```

The six stages are `[Reach, Push, Pick-Place, Reach, Push, Pick-Place]`. Each stage uses 50 independent scripted-expert runs of 500 steps, with no success filter. Each collection seed gets its own grid: project the observed hand positions onto the two highest-variance axes of the first occurrence and use a 12×12 grid. Average per-episode histograms and estimate the radius from 32 half-samples at the 95th percentile. `routing.json` reports the cosine-distance AUROC (different tasks are positive pairs) and the computed γ=2 copy allocation for each collection seed. There are only 15 correlated pairs per stream. The corresponding paper values are AUROC 0.843 (sample SD 0.080) and `[0,1,0,0,1,0]` under default gating, which merges Reach and Pick-Place.

`check-test` resets the fixed test episodes without training. The original test seeds start at 18,000,000, 18,010,000 and 18,020,000 respectively, with 20 consecutive seeds per task. Each test initial state is checked against all newly generated demonstration initializations for its physical task and the other test cases for that task. Training automatically runs this initialization check and uses the same test cases for all methods, seeds and stage evaluations.

## Train, evaluate and summarize

```bash
for method in selfnorm always_new; do
  for seed in 100 200 300; do
    "$TRAIN" -E -B -m occroute_metaworld train --data .work/data --runs .work/runs \
      --method "$method" --seed "$seed" --sim-python "$SIM" --device cuda || exit 1
  done
done
"$TRAIN" -E -B -m occroute_metaworld summarize --runs .work/runs --output .work/policy-results.json
```

Each run uses the same collection seed **100**; only the training seed changes. Policies use 39 Meta-World state features plus three goal-minus-hand coordinates, two 256-unit hidden layers, uniform batches of 256, and 10,000 Adam updates per stage. Each stage gets a new mask over free connections (keep ratio 0.25). Older occurrence masks and normalizers are supplied at evaluation; this is not unknown-task deployment. Every run generates 21 closed-loop evaluation cells (all seen occurrences after each stage), plus the exported masked policies. Six runs perform 360,000 updates and up to 1,260,000 evaluation steps. Use a new output root for any rerun; an existing run directory or report is not overwritten.

The summary uses all six final-row occurrences to calculate the final any-time and final-step rates, and checks the all-stage claim via the minimum any-time rate across the 21 cells per run. It reports means and sample SDs over training seeds, final masked-policy tensor sizes in decimal MB (non-score parameters, boolean occurrence masks, normalizers and routing prototypes/radii), the relative payload reduction, and the final-step gap in percentage points. Check for the published pattern: all default cells attain 100% any-time success; about 1.10 MB vs. 2.36 MB (53.3% reduction); 76.11% vs. 81.11% final-step success (5.0 points lower). Missing runs or evaluation cells cause an error. MuJoCo and PyTorch builds and hardware can affect numerical results.

## Tests without training or simulator assets

```bash
TMPDIR="$PWD/.work" .train-venv/bin/python -E -B -m unittest discover -s tests -v
```

These tests cover the fixed split, routing and AUC ties, free-mask selection and preservation of older-policy outputs, NumPy inference parity, tensor byte counts, and aggregation of complete runs. The two environments can be removed without affecting the navigation environment.
