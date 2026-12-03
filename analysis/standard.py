"""Audit repeated demonstration inputs and compare two occupancy aggregations."""
import json
import numpy as np

from offbench.algorithms.singletask.hbc.samplers.her_sampler import HBC_HER_Sampler
from reporting.partition import pairwise_metrics
from .descriptor import signature_policy, sampler_for, json_safe
from .loso import _route
from .io import arguments, paths, database
from .streams import STREAMS, stream_envs
from .splits import SEEDS


def main():
    args = arguments(__doc__).parse_args()
    root, out = paths(args)
    rows = []
    for stream in STREAMS:
        envs = stream_envs(stream)
        for seed in SEEDS:
            ids, positions = {}, {}
            for env in dict.fromkeys(envs):
                db = database(root, env)
                # 保留完整训练采样器的文件枚举顺序和随机调用顺序。
                sampler = HBC_HER_Sampler(episodes_db=db, waysteps=5 if env.startswith('simpletown') else 10,
                                          seed=seed, device='cpu')
                ids[env] = list(sampler._episode_ids)
                positions[env] = {i:np.asarray(db[i,None]['observation/pos']).reshape(-1,3) for i in ids[env]}
            by_task = [ids[e] for e in envs]
            fingerprints = [frozenset(s) for s in by_task]
            unique = list(dict.fromkeys(fingerprints))
            route = [unique.index(f) for f in fingerprints]
            result = dict(stream=stream, seed=seed, episode_ids=by_task,
                          duplicate=dict(route=route, **pairwise_metrics(envs, route)), aggregations={})
            for aggregation in ('episode','transition'):
                policy = signature_policy(seed, aggregation)
                policy._occ_radius_seed_scope = 'occupancy'
                stats = [policy._signal_signature_with_radius(sampler_for(positions[e], ids[e]), t, e)
                         for t,e in enumerate(envs)]
                centers, radii = zip(*stats)
                result['aggregations'][aggregation] = dict(radii=radii, centers=[c.tolist() for c in centers],
                    selfnorm=_route(envs, centers, radii,'selfnorm',2.0),
                    fixed={str(t):_route(envs, centers, radii,'fixed',t) for t in (.05,.15)})
            rows.append(result)
    (out/'results.json').write_text(json.dumps(json_safe(rows), indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
