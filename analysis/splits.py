"""Prepare occurrence-disjoint episode selections for navigation training and diagnostics."""
import hashlib
import json
from collections import Counter

import numpy as np

from .io import arguments, database, paths
from .streams import STREAMS, LONG_STREAM, stream_envs

SEEDS = (100, 200, 300)


def selections(root, stream, seed, *, nested=False):
    from offbench.algorithms.continual.hbc.policies.tsn_core_mlp import MLP
    envs = stream_envs(stream)
    counts = Counter(envs)
    long = stream == LONG_STREAM
    k = 50 if long else 25
    phase = 2 if long else 1
    available = {env: sorted(database(root, env).get_ids()) for env in counts}
    maximum = min(len(available[e]) // count for e, count in counts.items())
    tasks = [dict(task_idx=i, env=env) for i, env in enumerate(envs)]
    for env, count in counts.items():
        ids = np.array(available[env])
        if len(ids) < count*k or long and len(ids) != count*k:
            raise ValueError(f'{env}: incompatible episode count {len(ids)} for {count} occurrences at K={k}')
        # 固定种子标签和原始分组顺序，以复现各次出现的轨迹顺序。
        salt = f'occroute-round1-phase{phase}|{stream}|{seed}|{env}'.encode()
        rng_seed = int.from_bytes(hashlib.sha256(salt).digest()[:8], 'little')
        np.random.default_rng(rng_seed).shuffle(ids)
        extra = maximum-k if nested else 0
        if extra:
            spare = np.array(sorted(ids[count*k:]), dtype=object)
            np.random.default_rng(MLP._stable_seed((seed, stream, env, 'aaai-nested-budget-v1'))).shuffle(spare)
        for j, task in enumerate(t for t in tasks if t['env'] == env):
            selected = ids[j*k:(j+1)*k].tolist()
            if extra:
                selected += spare[j*extra:(j+1)*extra].tolist()
            task.update(occurrence_idx=j, episode_ids=selected,
                        episode_ids_sha256=hashlib.sha256(','.join(selected).encode()).hexdigest())
    return dict(episode_budget=maximum if nested else k, task_envs=envs, tasks=tasks)


def main():
    parser = arguments(__doc__)
    parser.add_argument('--protocol', required=True, choices=['disjoint-k25', 'balanced-25'])
    args = parser.parse_args()
    root, output = paths(args)
    streams = [LONG_STREAM] if args.protocol == 'balanced-25' else STREAMS
    payload = dict(schema_version=1, protocol=dict(name=args.protocol, episode_budget=50 if args.protocol=='balanced-25' else 25),
                   streams={s:dict(seeds={str(n):selections(root,s,n) for n in SEEDS}) for s in streams})
    (output/'episode_selection_plan.json').write_text(json.dumps(payload, indent=2)+'\n')


if __name__ == '__main__':
    main()
