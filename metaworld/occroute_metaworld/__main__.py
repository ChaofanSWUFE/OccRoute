import argparse
from pathlib import Path

from .protocol import METHODS, SEEDS, TASKS, write_json


def main():
    parser = argparse.ArgumentParser(description="Reproduce the six-stage Meta-World experiment in the OccRoute paper")
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name, help_, *, data=False, output=False):
        command = commands.add_parser(name, help=help_)
        if data:
            command.add_argument("--data", required=True, type=Path)
        if output:
            command.add_argument("--output", required=True, type=Path)
        return command

    collect = add("collect", "Generate a six-stage stream with scripted experts", data=True)
    collect.add_argument("--seed", choices=SEEDS, type=int, required=True)
    add("route", "Calculate descriptor AUROC and default copy allocation", data=True, output=True)
    add("check-test", "Reset the simulator and check the fixed test split", data=True, output=True)
    train = add("train", "Train and evaluate one method and seed", data=True)
    train.add_argument("--runs", required=True, type=Path)
    train.add_argument("--method", choices=METHODS, required=True)
    train.add_argument("--seed", choices=SEEDS, type=int, required=True)
    train.add_argument("--sim-python", required=True, type=Path)
    train.add_argument("--device", default="cuda", help="PyTorch device (original protocol: CUDA)")
    evaluate = add("evaluate", "Roll out an exported occurrence policy", output=True)
    evaluate.add_argument("--model", required=True, type=Path)
    evaluate.add_argument("--task", required=True, choices=TASKS)
    summary = add("summarize", "Aggregate this reproduction's six completed runs", output=True)
    summary.add_argument("--runs", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "collect":
        from .data import collect

        collect(args.data, args.seed)
    elif args.command == "route":
        from .routing import route_report

        write_json(args.output, route_report(args.data))
    elif args.command == "check-test":
        from .evaluate import check_test_initializations

        check_test_initializations(args.data, args.output)
    elif args.command == "train":
        from .train import train

        train(args.data, args.runs, args.method, args.seed, args.device, args.sim_python)
    elif args.command == "evaluate":
        from .evaluate import evaluate

        evaluate(args.model, args.task, args.output)
    else:
        from .summary import summarize

        write_json(args.output, summarize(args.runs))


if __name__ == "__main__":
    main()
