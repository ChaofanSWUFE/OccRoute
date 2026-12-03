import json

TASKS = ("reach-v2", "push-v2", "pick-place-v2")
STREAM = TASKS * 2
SEEDS = (100, 200, 300)
DATA_SEED = 100
METHODS = ("selfnorm", "always_new")
HORIZON = 500
DEMONSTRATIONS = 50
TEST_EPISODES = 20
UPDATES = 10_000
BATCH_SIZE = 256
LEARNING_RATE = 3e-4
KEEP_RATIO = 0.25
PROTOCOL = "metaworld_six_stage_sparse_pilot_v1"


def collection_seeds(seed, stage):
    base = 1_000_000 + seed * 10_000 + stage * 1_000
    return range(base, base + DEMONSTRATIONS)


def evaluation_seeds(task):
    base = 18_000_000 + TASKS.index(task) * 10_000
    return range(base, base + TEST_EPISODES)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write("\n")


def mean_sd(values):
    from statistics import mean, stdev

    values = list(values)
    return {"values": values, "mean": mean(values), "sample_sd": stdev(values)}
