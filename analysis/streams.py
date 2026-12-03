from offbench.data.streams.simpletown import SIMPLETOWN_STREAMS
from offbench.data.streams.amazeville import AMAZEVILLE_STREAMS

LONG_STREAM = "simpletown_balanced_25"
ALL = {**SIMPLETOWN_STREAMS, **AMAZEVILLE_STREAMS}
STREAMS = {s: ALL[s] for s in ("simpletown_topological_1", "amazeville_topological_1", "amazeville_topological_2")}


def stream_envs(name):
    return [str(task.episodes_db_cfg.env) for task in ALL[name]]
