import json
from pathlib import Path

import numpy as np
import torch

from offbench.algorithms.continual.hbc.policies.tsn_core_mlp import MLP as TSNCore
from offbench.algorithms.continual.hbc.policies.tsn_affinity_mlp import (
    sample_routing_memory, source_statistics, symmetric_gaussian_kl,
)
from offbench.algorithms.singletask.hbc.samplers.her_sampler import HBC_HER_Sampler
from .io import arguments, database, paths
from .splits import selections
from .streams import STREAMS
from reporting.runs import checkpoint

DEV_STREAMS = ("simpletown_topological_1", "amazeville_topological_1")


def memory_for(root, env, ids, seed, task_idx):
    sampler = HBC_HER_Sampler(
        episodes_db=database(root, env), episode_ids=ids,
        waysteps=5 if env.startswith("simpletown") else 10,
        her_strategy="exponential", her_strategy_params={"temperature": 20.0 if env.startswith("simpletown") else 150.0},
        batch_size=64, seed=seed, device="cpu", reward_scale_w=0, reward_scale_b=-1,
    )
    sampler.initialize(verbose=False)
    routing_seed = TSNCore._stable_seed((seed, task_idx, env, "tsn-affinity-memory"))
    memory = sample_routing_memory(sampler, routing_seed)
    return memory, list(sampler._episode_ids)


def balanced_accuracy(rows, criterion, threshold):
    positive = [r for r in rows if r["same_env"]]
    negative = [r for r in rows if not r["same_env"]]
    if not positive or not negative:
        raise ValueError("calibration requires both same and different environment pairs")
    return .5 * (np.mean([r[criterion] <= threshold for r in positive])
                 + np.mean([r[criterion] > threshold for r in negative]))


def choose_threshold(rows, criterion):
    values = sorted(set(r[criterion] for r in rows))
    candidates = [float(np.nextafter(values[0], -np.inf))]
    candidates += [(a + b) / 2 for a, b in zip(values, values[1:])]
    candidates.append(values[-1])
    scores = [float(np.mean([balanced_accuracy([r for r in rows if r["stream"] == stream],
                                              criterion, threshold) for stream in DEV_STREAMS]))
              for threshold in candidates]
    best = max(scores)
    index = next(i for i, score in enumerate(scores) if score >= best - 1e-12)
    return dict(threshold=candidates[index], macro_balanced_accuracy=best,
                candidate_count=len(candidates), tie_break="smallest threshold within 1e-12")


def main():
    parser = arguments("Fit HBC affinity thresholds on fresh development-stream stage models.")
    parser.add_argument("--protocol", required=True, choices=("disjoint-k25", "standard"))
    parser.add_argument("--runs", type=Path, required=True, help="Output root used by scripts/train.py")
    args = parser.parse_args()
    root, out = paths(args)
    standard = args.protocol == "standard"
    method = "tsn-core" if standard else "occroute"
    torch.set_num_threads(1)
    rows, selected_ids = [], {}
    for stream, short in zip(DEV_STREAMS, ("st1", "av1")):
        for seed in (100, 200, 300):
            tasks = ([dict(env=str(t.task_name), episode_ids=None) for t in STREAMS[stream]] if standard
                     else selections(root, stream, seed)["tasks"])
            run = args.runs / args.protocol / short / method / f"seed_{seed}"
            manifest = json.loads((run / "run_manifest.json").read_text())
            cfg = manifest["cfg"]
            if (cfg['stream_name'], cfg['seed'], cfg['agent_cfg']['agent_id'], cfg['study_type']) != (stream,seed,method,args.protocol):
                raise ValueError(f"Source bank protocol mismatch: {run}")
            if cfg['algo_cfg']['train_gradient_steps'] != 100000:
                raise ValueError(f"Source stage training budget differs: {run}")
            if not standard:
                used = json.loads((run / 'episode_selection.json').read_text())
                if any(used[str(i)]['episode_ids'] != task['episode_ids'] for i,task in enumerate(tasks)):
                    raise ValueError(f"Source bank used different episodes: {run}")
            selected = [memory_for(root, t["env"], t["episode_ids"], seed, i) for i, t in enumerate(tasks)]
            memories = [m for m, _ in selected]
            selected_ids[f"{stream}/seed_{seed}"] = [ids for _, ids in selected]
            for source in range(len(tasks)-1):
                agent, source_path = checkpoint(run, manifest, stage=source+1)
                policy = agent._policy.to("cpu")
                _, reference = source_statistics(policy, source, memories[source])
                for target in range(source + 1, len(tasks)):
                    loss, stats = source_statistics(policy, source, memories[target],
                                                   action_conditioning="source_policy" if standard else "teacher_forced")
                    row = dict(stream=stream, seed=seed, source=source, target=target,
                               same_env=tasks[source]["env"] == tasks[target]["env"],
                               action=loss, latent=symmetric_gaussian_kl(stats, reference),
                               source_checkpoint=str(source_path.relative_to(args.runs)),
                                samples=256, source_bank=method)
                    rows.append(row)
                del agent, policy
            print(stream, seed, "pairs", len(rows), flush=True)
    payload = dict(scope="HBC adapted original-criterion threshold development probe, not an end-to-end TSN baseline",
                   protocol=args.protocol, action_conditioning="source_policy" if standard else "teacher_forced",
                   episode_selections=selected_ids,
                   development_streams=list(DEV_STREAMS), threshold_fit_seeds=[100, 200], validation_seed=300,
                   target_stream="amazeville_topological_2 not read by this script",
                   action=("deterministic source high waypoint and selection -> source low NLL; not waypoint-marginal likelihood"
                           if standard else "teacher-forced low-level NLL only; no waypoint high loss added"),
                   latent="post-activation first high hidden layer, source mask, diagonal Gaussian symmetric KL",
                   selection="maximize macro stream balanced accuracy on same/different pairs; smallest threshold tie",
                   source_bank=method,
                   rows=rows)
    if not all(np.isfinite(r[c]) for r in rows for c in ("action", "latent")):
        raise ValueError("non-finite calibration criterion")
    fit = [r for r in rows if r["seed"] in (100, 200)]
    validation = [r for r in rows if r["seed"] == 300]
    payload["calibration"] = {}
    for criterion in ("action", "latent"):
        chosen = choose_threshold(fit, criterion)
        chosen["validation_by_stream"] = {
            stream: balanced_accuracy([r for r in validation if r["stream"] == stream],
                                      criterion, chosen["threshold"])
            for stream in DEV_STREAMS
        }
        payload["calibration"][criterion] = chosen
    (out / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(out / "results.json", flush=True)


if __name__ == "__main__":
    main()
