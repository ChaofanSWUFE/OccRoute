from types import SimpleNamespace
import numpy as np
from offbench.algorithms.continual.hbc.policies.tsn_core_mlp import MLP


def signature_policy(seed, aggregation):
    policy = MLP.__new__(MLP)
    policy._occ_routing_signal = "occupancy"
    policy._occ_aggregation = aggregation
    policy._occ_grid = None
    policy._occ_grid_bins = 12
    policy._seed = seed
    policy._occ_bootstrap_fraction = 0.5
    policy._occ_bootstrap_count = 32
    policy._occ_radius_quantile = 0.95
    return policy


def sampler_for(positions, ids):
    arrays = [positions[i] for i in ids]
    return SimpleNamespace(_dataset={"observation/pos": np.concatenate(arrays)[:, None, :]},
                           _episode_ids=ids, _episodes_lengths={i: len(positions[i]) for i in ids})


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


