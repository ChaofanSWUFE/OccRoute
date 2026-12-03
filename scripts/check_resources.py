"""Check the navigation assets needed by the selected paper streams."""

import argparse
import os
from pathlib import Path


STREAM_DATA = {
    "st1": [(f"simpletown/maze_{i}", 250) for i in (0, 2, 3, 4, 7)],
    "av1": [(f"amazeville/maze_{i}/high", 100) for i in range(1, 5)],
    "av2": [(f"amazeville/maze_{i}/low", 100) for i in range(1, 5)],
}


def check_assets(data_root, streams, godot_dir=None):
    issues = []
    for group, count in dict.fromkeys(pair for s in streams for pair in STREAM_DATA[s]):
        files = sum(p.is_file() for p in (data_root / group).glob("*.pt"))
        if files != count:
            issues.append(f"{group}: expected {count} episode files, found {files}")
    if godot_dir is not None:
        game = godot_dir / "ubuntu2204.x86_64"
        if not (game.is_file() and os.access(game, os.X_OK)):
            issues.append(f"Missing or not executable: {game}")
        pack = godot_dir / "ubuntu2204.pck"
        if not pack.is_file():
            issues.append(f"Missing game resource pack: {pack}")
    return issues


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("datasets/godot"))
    parser.add_argument("--stream", choices=STREAM_DATA, action="append",
                        help="Check one stream (repeatable); by default check all three. ST25 uses ST1 assets.")
    parser.add_argument("--godot-dir", type=Path, help="Also check the Linux simulator and resource pack.")
    args = parser.parse_args()
    issues = check_assets(args.data_root, args.stream or STREAM_DATA, args.godot_dir)
    if issues:
        parser.exit(1, "\n".join(issues) + "\n")
    print("All requested navigation assets are present.")


if __name__ == "__main__":
    main()
