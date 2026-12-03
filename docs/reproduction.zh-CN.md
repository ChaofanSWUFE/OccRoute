# 复现论文主要实验

[English](reproduction.md) | **简体中文**

请以发布代码根目录作为工作目录。先获取[上游导航资源](resources.zh-CN.md)，再根据[分析指南](diagnostics.zh-CN.md)、下面的训练入口和[统计汇总说明](#统计汇总与绘图)执行。公开输入包括示范数据和实验规格，派生文件必须由自己的运行生成。只研究某一项结果时，不必执行全部实验。

## 任务流与数据划分

| 任务流 | 任务出现顺序 | 示范数据 |
|---|---|---|
| ST1 | 0, 3, 0, 2, 4, 0, 7, 2 | SimpleTown，五个迷宫 |
| AV1 | 2H, 4H, 4H, 2H, 4H, 3H, 4H, 1H | AmazeVille，高障碍 |
| AV2 | 1L, 1L, 4L, 3L, 1L, 2L, 3L, 2L | AmazeVille，低障碍 |
| ST25 | (0, 3, 2, 4, 7) 重复五次 | SimpleTown，五个迷宫 |

标准运行在迷宫复发时重用该迷宫的完整数据集。在各次出现互斥的运行中，每次出现使用一组不同的回合标识：八阶段端到端比较使用 K=25，ST25 使用 K=50。在同一任务流和种子下，互斥条件中的所有比较方法必须使用完全相同的选择及其顺序。保留集的支持/校准/测试诊断使用另一种划分，不能用它替代训练划分。

## 各项结果需要哪些实验？

| 正文结果 | 所需运行或前置条件 |
|---|---|
| 引言中的轨迹示意图 | 原始 SimpleTown 轨迹。机制图和定性增长图是概念示意，不是额外的性能观测。 |
| 信号可分性与距离热图 | ST1 的五个不同迷宫；根据原始轨迹计算回合特征和批量识别结果。全局诊断网格不是实际路由器的首次出现网格。 |
| 标准任务流的效用、分配与载荷 | 在 ST1、AV1、AV2 上分别运行主表方法，种子为 100、200、300。包括固定阈值和自归一化 OccRoute、PNN、HiSPO、两种回放预算、TSN-Core、Finetune、Scratch-N，以及两种 HBC 适配的亲和力准则。主表的内存列使用 ST1，主要容量—成功率图使用 AV2。 |
| 固定阈值的信号消融 | ST1 和 AV1，三个种子；在公开的固定阈值协议下比较空间占用、动作矩、隐空间矩、随机信号和 oracle。Oracle 标签仅用于 oracle 比较和评分，不作为 OccRoute 推理输入。 |
| 等预算信号比较 | ST1 和 AV1，K=25，三个种子；在完全相同的数据选择上比较空间占用、动作矩和隐空间矩。 |
| AV2 互斥与等副本比较 | K=25；从开发任务流获得固定阈值和自归一化阈值，再运行目标任务流。随机基线和容量受限动作基线要按**每个种子**匹配所选 OccRoute 的副本数，不能匹配跨种子均值。还包括默认固定阈值比较。 |
| 长任务流图与掩码打包 | ST25，K=50，空间占用，三个种子。保留逐阶段数据，仅凭最终成功率无法重建曲线。模型字节和掩码字节分别统计。打包是离线无损测量，不改变训练算法。 |
| 高层与低层误差变化 | ST1 的 Finetune 和完整 Replay，种子 100。保留每个阶段的检查点，在对角线阶段和最终阶段评测同一批 HER 数据。图中对经历过后续训练的七个位置取平均。 |
| 路由稳健性、保留集准确率、轨迹覆盖、敏感性、前向迁移、层次对照和运行耗时 | 参见诊断指南和模型相关计算说明。前向迁移使用对应的 Scratch-1 参照，不能用 Scratch-N 的最终成功率替代。延时应在自己的机器上测量；任务边界路由和批量为 1 的策略推理是不同的工作量。 |
| 导航之外的迁移 | 按照[独立的 Meta-World 指南](../metaworld/README.zh-CN.md)执行，使用其中指定的模拟器，而不是 Godot。 |

## 训练与输出解读

```bash
python scripts/train.py --list
python scripts/train.py --protocol standard --stream st1 --method occroute --seed 100 \
  --data-root datasets/godot --godot-root resources/godot --output-root runs
```

三种子估计需要分别使用种子 `100`、`200` 和 `300` 重复运行同一方法。标准导航性能实验每次出现训练 100,000 次更新，每个评测矩阵格运行 100 个回合。缩短运行可用于检查安装，但不能与论文中的导航成功率直接比较。

`--list` 每行输出一个配方（`protocol stream method seed...`）。请只选择需要的配方，不要直接启动整套实验。互斥训练需要通过 `--split` 传入由 `analysis.splits` 生成的 `episode_selection_plan.json`。例如，先分别将 `DATA`、`GODOT` 和 `RUNS` 设置为输入和输出根目录：

```bash
python -m analysis.splits --data-root "$DATA" --protocol disjoint-k25 --output outputs/splits-k25
python -m analysis.loso --data-root "$DATA" --protocol equal_k25 \
  --target amazeville_topological_2 --output outputs/loso
python scripts/train.py --protocol disjoint-k25 --stream av2 --method occroute-tuned --seed 100 \
  --data-root "$DATA" --godot-root "$GODOT" --output-root "$RUNS" \
  --split outputs/splits-k25/episode_selection_plan.json
python scripts/train.py --protocol disjoint-k25 --stream av2 --method action-matched --seed 100 \
  --data-root "$DATA" --godot-root "$GODOT" --output-root "$RUNS" \
  --split outputs/splits-k25/episode_selection_plan.json \
  --reference-run "$RUNS/disjoint-k25/av2/occroute-tuned/seed_100"
```

`random-matched` 也使用相同的 `--reference-run` 约定，并选择对应种子的参照运行。调参配置中的固定默认值是论文选用的工作点；`--threshold` 可以传入根据 `thresholds.csv` 或亲和力校准 JSON 重新计算的值。`balanced-25` 使用 `--stream st25` 和自己生成的划分。进行 HBC 亲和力校准前，先训练[诊断指南](diagnostics.zh-CN.md)列出的 ST1 和 AV1 源策略；不要把 AV2 目标运行作为校准输入。

标准协议下，固定阈值空间占用基线按转移聚合，自归一化空间占用则对回合直方图取平均。AV2 同描述子比较对两种规则都使用回合加权。标准动作亲和力使用源策略的路径点，AV2 互斥动作基线使用教师强制。这两种准则都不同于动作矩描述子，汇总时不要混淆这些协议名称。

最终平均成功率是最后一行评测结果的均值。遗忘先按任务位置计算“学习该位置后的最佳成功率减去最终成功率”，再对这些位置取平均。先分别计算每个种子的结果，再计算跨种子的均值和样本标准差。路由恢复应比较预测分区和真实复发迷宫身份，而不是成功率。容量比较保留组件的字节数（MiB = 2²⁰ 字节），不能使用检查点文件大小或 GPU 显存占用代替。评测回合和矩阵格不是独立的训练运行。

## 统计汇总与绘图

训练完成后，从仓库根目录运行下列汇总命令。使用示范数据进行模型诊断时，将 `OFFBENCH_DATA_ROOT` 设置为训练时使用的同一目录。只加载自己生成或来源可信的检查点。报告目录必须位于训练输出根目录之外。

```bash
export OFFBENCH_DATA_ROOT="$DATA"
python -m reporting single --protocol standard --stream st1 --method occroute \
  --seed 100 --runs "$RUNS" --out reports/st1-seed100
python -m reporting standard --runs "$RUNS" --out reports/standard
```

将 `standard` 替换为下表中的目标即可生成其他报告。分组报告要求该目标的运行齐全，并会报告缺失输入；只有一次运行时使用 `single`。建议使用新的报告目录；`packing` 要求输出压缩包尚不存在。

| 目标 | 输入与输出 |
|---|---|
| `stream-table` | 不需要训练，生成 `tab_stream_definitions.csv`。 |
| `standard` | 三条任务流的主表运行；生成 `tab_main_results.csv` 和 AV2 容量图。 |
| `capacity-figure` | 只需要九种 AV2 容量比较方法；生成 `fig_capacity_pareto.csv` 和 `.pdf`。 |
| `signal-ablation` | ST1 和 AV1 上五种固定阈值方法；生成 `tab_signal_ablation.csv`。 |
| `disjoint-k25` | 互斥表项和默认固定阈值 AV2 比较；生成 `tab_equal_budget_signal.csv`，以及等副本对照的逐种子和均值差，单位为百分点。 |
| `balanced-25` | 三次 ST25 运行及其全部阶段检查点；生成 `stage_curves.csv` 和两张长任务流 PDF。 |
| `hierarchical`、`oracle-budget` | 层次对照和带容量上限的校准对照；生成逐运行及汇总 JSON。 |
| `fwt` | ST1 和 AV1 上同种子的 OccRoute 与 Scratch-1 矩阵；生成包含对角线和严格下一任务统计的 `fwt.json`。 |
| `packing` | 标准 AV2 和 ST25 的最终 OccRoute 检查点，各三个种子；生成打包掩码，以及包含精确重建检查和组件大小的 JSON。 |
| `interference` | ST1 的 Finetune 和 Replay 在种子 100 下的全部阶段检查点；生成误差汇总和干扰图。 |
| `latency` | 标准 ST1 固定阈值检查点，种子 100；在单 CPU 线程上测量批量为 1 的推理，与 `analysis.robustness` 的任务边界计时分开报告。 |

信号可分性、距离热图和引言轨迹面板请按照 [README](../README.zh-CN.md) 中的命令运行 `analysis.separability` 和 `scripts/plot_signals.py`。
