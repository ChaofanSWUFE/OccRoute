"""Nested episode budgets, coverage-dependent radii and routes."""

import json

import numpy as np

from .descriptor import signature_policy, sampler_for, json_safe
from .loso import _route
from .streams import STREAMS
from .splits import selections, SEEDS
from .io import arguments, database, paths
from offbench.algorithms.continual.routing.occupancy_signatures import (
    OccupancyGrid, signature_distance,
)


def main():
    args = arguments(__doc__).parse_args()
    root, out = paths(args)
    rows, pairs, signatures, ids_used = [], [], [], []
    for stream in STREAMS:
        pool = []
        for seed in SEEDS:
            split = selections(root, stream, seed, nested=True)
            maximum = split['episode_budget']
            pool.append(dict(envs=split['task_envs'], seed=seed, budgets=sorted({10,25,maximum}),
                             episode_ids_in_nested_order=[t['episode_ids'] for t in split['tasks']]))
        ids_used.extend(dict(stream=stream, **s) for s in pool)
        positions = {}
        for env in dict.fromkeys(pool[0]["envs"]):
            db = database(root, env)
            positions[env] = {episode_id: np.asarray(db[(episode_id, None)]["observation/pos"]).reshape(-1, 3)
                              for episode_id in sorted(db.get_ids())}
        for selection in pool:
            envs, seed = selection["envs"], selection["seed"]
            nested = selection["episode_ids_in_nested_order"]
            common_grid = OccupancyGrid.from_positions([positions[envs[0]][i] for i in nested[0][:10]], bins=12)
            for grid_mode in ("first_task_each_k", "first_task_common_k10"):
                for aggregation in ("episode", "transition"):
                    for budget in selection["budgets"]:
                        policy = signature_policy(seed, aggregation)
                        if grid_mode == "first_task_common_k10":
                            policy._occ_grid = common_grid
                        centers, radii = [], []
                        for task_idx, env in enumerate(envs):
                            ids = nested[task_idx][:budget]
                            center, radius = policy._signal_signature_with_radius(sampler_for(positions[env], ids), task_idx, env)
                            centers.append(center)
                            radii.append(radius)
                        key = dict(stream=stream, seed=seed, budget=budget, grid_mode=grid_mode, aggregation=aggregation)
                        signatures.append(dict(**key, radii=radii, centers=[c.tolist() for c in centers],
                                               grid=dict(axes=policy._occ_grid.axes, lo=policy._occ_grid.lo.tolist(), hi=policy._occ_grid.hi.tolist())))
                        for t in range(1, len(envs)):
                            for previous in range(t):
                                distance = float(signature_distance(centers[t], centers[previous], metric="cosine"))
                                denominator = max(radii[t] + radii[previous], 1e-12)
                                pairs.append(dict(**key, task=t, previous_task=previous,
                                                  same_env=envs[t] == envs[previous], distance=distance,
                                                  radius_sum=denominator, normalized_score=distance / denominator))
                        for rule, threshold in (("selfnorm", 2.), ("fixed", .05), ("fixed", .10), ("fixed", .15)):
                            rows.append(dict(**key, rule=rule, threshold=threshold,
                                             **_route(envs, centers, radii, rule, threshold)))
    (out/'results.json').write_text(json.dumps(json_safe(dict(selections=ids_used, rows=rows, pairs=pairs,
                                                              signatures=signatures)), indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
