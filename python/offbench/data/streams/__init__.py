from .amazeville import AMAZEVILLE_STREAMS
from .simpletown import SIMPLETOWN_STREAMS

STREAM_NAMES = {
    "st1": "simpletown_topological_1",
    "av1": "amazeville_topological_1",
    "av2": "amazeville_topological_2",
    "st25": "simpletown_balanced_25",
}
STREAMS = {key: (AMAZEVILLE_STREAMS | SIMPLETOWN_STREAMS)[name] for key, name in STREAM_NAMES.items()}
