# 导航实验诊断

[English](diagnostics.md) | **简体中文**

以下命令均从发布代码根目录执行。程序读取同时包含 `simpletown/` 和 `amazeville/` 的目录中的 `.pt` 示范，并将结果写入新的输出目录，不会把输出写到输入示范旁边。若需要比较耗时，请统一使用一个 CPU 线程。

```bash
export DATA=/path/to/godot-data
export OUT=/path/to/release-diagnostics
export PYTHONPATH="$PWD/python:$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
```

## A. 信号可分性

这是一项只使用 CPU、不需要策略模型的诊断。程序加载 ST1 所用五个 SimpleTown 迷宫各自的前 250 个文件，计算动作、空间占用、观测矩和目标特征，报告汇总后的对半留一最近原型准确率，以及五乘五距离矩阵。

```bash
python -m analysis.separability --data-root "$DATA" --output "$OUT/A"
```

`A/results.json` 包含 `setup` 和 `signatures.{action,occupancy,obs_latent,goal}`。每种特征都会记录 `dim`、K 为 1、5、10、25 和 50 时的 `pooled_acc_by_k`，以及 `task_distance_matrix`。整个计算过程独立进行，不会读取已有结果 JSON 作为答案。

## B. 留一任务流路由与校准

划分生成器首先创建与路由实验相同的、各次出现互斥的回合标识。留一任务流候选阈值在 ST1 和 AV1 上使用种子 100 和 200 选择，在种子 300 上评估，然后应用于 AV2。AV2 不参与阈值选择。

```bash
python -m analysis.loso --data-root "$DATA" --output "$OUT/B" \
  --protocol equal_k25 --target amazeville_topological_2
```

建议检查生成的 `plan.json`、`thresholds.csv`、`target_per_seed.csv` 和 `results.json`。路由记录保留中心、bootstrap 半径、决策、副本数、成对 F1、错误合并和错误拆分。协议支持 `equal_k4`、`equal_k8`、`equal_k16`、`equal_k25`、`equal_k33`、`equal_max` 和 `natural_all`；`equal_k33` 会受到 AV1 可用回合数的上限约束。

## 其他离线诊断

在训练之前，为相应协议生成各次出现互斥的回合计划：

```bash
python -m analysis.splits --data-root "$DATA" --output "$OUT/splits-k25" --protocol disjoint-k25
python -m analysis.splits --data-root "$DATA" --output "$OUT/splits-long" --protocol balanced-25
```

训练时通过 `--split` 将计划传给入口，例如：`scripts/train.py --protocol disjoint-k25 --stream av2 --method occroute --seed 100 --split "$OUT/splits-k25/episode_selection_plan.json"`。`balanced-25` 计划每次出现使用 50 个回合，并恰好用尽五个迷宫各自的 250 个回合。

以下诊断不会训练策略，也不会启动 Godot：

```bash
python -m analysis.standard --data-root "$DATA" --output "$OUT/standard"
python -m analysis.nested --data-root "$DATA" --output "$OUT/nested"
python -m analysis.disjoint_diagnosis --data-root "$DATA" --output "$OUT/disjoint"
python -m analysis.coverage --data-root "$DATA" --output "$OUT/coverage"
python -m analysis.robustness --data-root "$DATA" --output "$OUT/robustness"
```

`standard` 检查重复数据集上的路由，以及回合加权和转移加权的空间占用。`nested` 报告不同 K 下的半径和路由。`disjoint_diagnosis` 报告五划分下 gamma 为 1.5 和 2.0 的对照。`coverage` 报告五组保留集的支持/校准/测试划分，以及前缀采样与均匀步长采样的覆盖情况。`robustness` 报告顺序置换、裁剪、匹配支持集、坐标扰动、参数敏感性、不同原型、比较方法路由、半径分布和内存中的边界计时。计时不包含文件读写，会记录 CPU 线程数，只应在同一硬件上比较。

`analysis.affinity` 是可选项，因为它需要各阶段的检查点。它使用每个开发任务流实际的源阶段检查点和回合选择，不加载目标任务流的检查点：

```bash
python -m analysis.affinity --data-root "$DATA" --output "$OUT/affinity" \
  --protocol disjoint-k25 --runs /path/to/training-output
```

对于标准协议下的 HBC 适配亲和力校准，先在 ST1 和 AV1 上训练标准 `tsn-core` 源策略，再使用 `--protocol standard`。对于 `disjoint-k25`，先在这两个任务流上训练 K25 的 `occroute` 源策略。两种校准都使用训练种子 100 和 200 拟合阈值，使用种子 300 验证。输出记录动作条件、所选标识、相对于所给运行根目录的源检查点路径、拟合阈值和验证分数。可以使用 `results.json` 中的阈值核对公开训练配置里的工作点。

## 重新计算正文中的数值

JSON 和 CSV 都是本次计算生成的结果，不是随仓库提供的论文结果快照。可分性数值来自 `A/results.json`；留一任务流数值和逐种子副本数来自 `B/results.json`；互斥覆盖表来自 `disjoint/results.json`；保留集 AUROC 和步长覆盖数值来自 `coverage/identity_aggregate.csv` 与 `coverage/trajectory_coverage_aggregate.csv`；半径和边界耗时来自 `robustness/results.json`；掩码和策略载荷数值由用户提供训练运行后通过 `reporting` 计算。诊断命令不会把成功率或模型字节数作为常量直接给出。

这些诊断只产生路由和特征指标，不会训练或评测导航策略。成功率、遗忘和保留载荷请使用[训练与统计汇总命令](reproduction.zh-CN.md#统计汇总与绘图)。
