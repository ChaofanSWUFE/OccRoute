"""Inputs and outputs shared by the navigation diagnostics."""
import argparse
from pathlib import Path


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--data-root', required=True, type=Path, help='Directory containing simpletown/ and amazeville/.')
    parser.add_argument('--output', required=True, type=Path, help='New or empty output directory.')
    return parser


def paths(args):
    data, out = args.data_root.resolve(), args.output.resolve()
    if not data.is_dir():
        raise FileNotFoundError(data)
    if out == data or data in out.parents:
        raise ValueError('Output must be outside the demonstration directory.')
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Output directory is not empty: {out}')
    out.mkdir(parents=True, exist_ok=True)
    return data, out


def database(root, env):
    from offbench.data.episodes_db.godot_goal import GodotGoalEpisodesDB
    directory = root.joinpath(*env.split('-'))
    if not directory.is_dir() or not any(directory.glob('*.pt')):
        raise FileNotFoundError(f'No demonstration files: {directory}')
    return GodotGoalEpisodesDB(env=env, directory=str(directory))
