# OccRoute

[English](README.md) | **简体中文**

本仓库是论文 **Similarity Is Not Recurrence: Self-Normalized Occupancy Routing for Continual Offline Navigation**（AAAI-27）的研究代码。在任务边界处，OccRoute 比较新示范与已保存原型的空间占用特征，据此决定复用已有策略副本还是新建副本。主要实验将“识别任务是否复发”与“分配更多策略副本带来的影响”区分开来。

## 快速开始

请使用 Linux，并准备 Ubuntu 22.04 版本的模拟器。导航实验使用 Python 3.10 和 PyTorch，完整的策略训练与评测使用 CUDA。在仓库根目录下，使用一个全新的 Python 环境执行：

```bash
uv venv --python 3.10.18 .venv
uv pip sync --python .venv/bin/python requirements.txt
uv pip install --python .venv/bin/python --no-deps -e .
source .venv/bin/activate
python -m unittest discover -s tests -v
```

按照[资源准备说明](docs/resources.zh-CN.md)手动下载示范数据和模拟器。本仓库不分发数据集、预训练策略、参考结果文件或游戏程序。

```bash
python scripts/check_resources.py --data-root datasets/godot --godot-dir resources/godot
```

如果没有 GPU，或暂时不想启动模拟器，可以先运行[只读取轨迹的诊断实验](docs/diagnostics.zh-CN.md)：

```bash
python -m analysis.separability --data-root datasets/godot --output outputs/signals
python scripts/plot_signals.py --signals outputs/signals/results.json --data-root datasets/godot --output outputs/figures
```

下面的命令训练一个完整的八阶段策略，并在每个任务边界评测全部八个任务：

```bash
python scripts/train.py --protocol standard --stream st1 --method occroute --seed 100 \
  --data-root datasets/godot --godot-root resources/godot --output-root runs
```

这是一次完整预算的实验，参考运行耗时约为 5 个半小时，并非快速安装检查。使用 `--resolve-only` 可以只查看解析后的配置而不启动训练，使用 `--list` 可以查看所有可用组合。每次新的尝试都应使用独立的输出目录。其他方法、更长任务流和模拟器评测的耗时各不相同。

## 复现单项实验结果

- [论文与实验对应指南](docs/reproduction.zh-CN.md)：任务流、实验协议、种子、数据和指标定义。
- [数据选择、校准与路由诊断](docs/diagnostics.zh-CN.md)。
- [根据自己的运行结果计算统计量并绘图](docs/reproduction.zh-CN.md#统计汇总与绘图)。
- [六阶段 Meta-World 实验](metaworld/README.zh-CN.md)：可选实验，使用独立的模拟器环境，不是导航实验的必要依赖。

## 来源与许可

导航后端、层次策略和示范数据格式基于 [Continual NavBench](https://github.com/anosubcog9438/continual-nav-bench) 构建。上游 MIT 许可声明见 [LICENSE](LICENSE)。第三方资源请按照各自的分发条款获取。本仓库中的动作损失和隐空间 KL 比较，是将 TSN-Affinity 的准则适配到层次导航策略，并非对原始 Decision Transformer 实现的复现。
