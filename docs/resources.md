# Navigation resources

**English** | [简体中文](resources.zh-CN.md)

The navigation experiments use demonstrations and a simulator distributed by [Continual NavBench](https://github.com/anosubcog9438/continual-nav-bench). Obtain both from the upstream distribution. No trajectories or simulator files are included here.

1. Download the [demonstration archive](https://drive.google.com/drive/folders/1QHzGofKymDIkoN1_4FlPwLlJ0pFwilUo?usp=sharing). Extract it so that `datasets/godot/simpletown/maze_0/*.pt` and `datasets/godot/amazeville/maze_1/high/*.pt` exist. Keep the original filenames. The package includes only integer permutations of sorted filenames, which fix the input order used by the seeded samplers across filesystems. Disjoint selections also depend on the episode identifiers. Use only trusted upstream `.pt` files.
2. For navigation policy evaluation, download `ubuntu2204.x86_64` and `ubuntu2204.pck` from the [game binaries folder](https://drive.google.com/drive/folders/1ixd0XJI--7MsZ-gOxF00POYzYYLmJ-6V?usp=sharing). Put them together in `resources/godot/`; give your downloaded `ubuntu2204.x86_64` execute permission. No game engine installation or demonstration collection is needed for navigation. The trajectory-only analyses do not require the game.
3. From the release root, verify your layout:

```bash
python scripts/check_resources.py --data-root datasets/godot --godot-dir resources/godot
```

To work only on SimpleTown, pass `--stream st1`; for data-only analyses omit `--godot-dir`. ST1 and ST25 use five SimpleTown mazes (0, 2, 3, 4, 7) with 250 episodes per maze. AV1 and AV2 use the four AmazeVille mazes (1–4), high and low respectively, with 100 episodes per maze and mode. This check counts the expected files; it does not certify their contents. Keep outputs and simulator temporary files separate from the downloaded data.
