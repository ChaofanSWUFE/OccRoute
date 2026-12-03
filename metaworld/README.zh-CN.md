# OccRoute：Meta-World 实验

[English](README.md) | **简体中文**

这个可选目录用于复现论文 *Analysis* 部分的 Meta-World 结果。它独立于导航代码包、数据集、模型和环境，会自行生成示范、从头学习策略，并根据新的输出计算全部报告指标。

## 在 Linux x86-64 上安装

以下命令均**从本目录**执行。这里使用两个全新的 Python 3.10.18 环境：模拟器使用原始 MuJoCo/NumPy 版本，策略训练使用 PyTorch 和另一套 NumPy 版本。不需要渲染或显示服务器。模拟器在 CPU 上运行，原实验的策略训练使用 CUDA。需要预先安装 `uv` 和 `curl`。

```bash
mkdir -p .work
uv venv --python 3.10.18 .sim-venv
uv venv --python 3.10.18 .train-venv
curl -fL --retry 2 \
  https://codeload.github.com/Farama-Foundation/Metaworld/tar.gz/cca35cff0ec62f1a18b11440de6b09e2d10a1380 \
  -o .work/metaworld-source.tar.gz
uv pip install --python .sim-venv/bin/python .work/metaworld-source.tar.gz -r requirements-simulator.txt
uv pip install --python .train-venv/bin/python --index https://download.pytorch.org/whl/cu130 \
  -r requirements-train.txt
```

源码压缩包对应本实验使用的公开 [Meta-World 2.0.0 提交](https://github.com/Farama-Foundation/Metaworld/tree/cca35cff0ec62f1a18b11440de6b09e2d10a1380)，不要替换为 Meta-World V3。如果只想在没有 CUDA GPU 的机器上运行单元测试，可以使用 `https://download.pytorch.org/whl/cpu` 作为 PyTorch 软件源。`--device cpu` 也能执行相同的策略协议，但不保证得到相同的学习权重或闭环成功率。

## 生成示范并复现路由结果

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
SIM=.sim-venv/bin/python
TRAIN=.train-venv/bin/python
for seed in 100 200 300; do
  "$SIM" -E -B -m occroute_metaworld collect --data .work/data --seed "$seed" || break
done
"$SIM" -E -B -m occroute_metaworld route --data .work/data --output .work/routing.json
"$SIM" -E -B -m occroute_metaworld check-test --data .work/data --output .work/test-initializations.json
```

六个阶段依次为 `[Reach, Push, Pick-Place, Reach, Push, Pick-Place]`。每个阶段使用脚本专家独立运行 50 次，每次 500 步，不按成功与否筛选。每个采集种子使用自己的网格：将观测到的手部位置投影到首次出现时方差最大的两个轴，并使用 12×12 网格。对逐回合直方图取平均，通过 32 个半样本的第 95 百分位数估计半径。`routing.json` 报告余弦距离 AUROC（不同任务构成正样本对）和 γ=2 时计算出的副本分配。每条任务流只有 15 个彼此相关的样本对。论文对应数值为 AUROC 0.843（样本标准差 0.080），默认门控下分配为 `[0,1,0,0,1,0]`，其中 Reach 和 Pick-Place 被合并。

`check-test` 在不训练策略的情况下重置固定测试回合。原始测试种子分别从 18,000,000、18,010,000 和 18,020,000 开始，每个任务使用连续 20 个种子。每个测试初始状态都会与本次生成的同一物理任务的全部示范初始化，以及该任务的其他测试用例进行核对。训练会自动执行这项初始化检查，并对所有方法、种子和阶段评测使用相同测试用例。

## 训练、评测与汇总

```bash
for method in selfnorm always_new; do
  for seed in 100 200 300; do
    "$TRAIN" -E -B -m occroute_metaworld train --data .work/data --runs .work/runs \
      --method "$method" --seed "$seed" --sim-python "$SIM" --device cuda || exit 1
  done
done
"$TRAIN" -E -B -m occroute_metaworld summarize --runs .work/runs --output .work/policy-results.json
```

每次运行都使用采集种子 **100**，只改变训练种子。策略使用 39 个 Meta-World 状态特征和 3 个“目标减手部位置”坐标，两个包含 256 个单元的隐藏层，大小为 256 的均匀批次，每个阶段进行 10,000 次 Adam 更新。每个阶段为自由连接生成新的掩码，保留比例为 0.25。评测时提供较早出现的掩码和归一化器，因此这不是未知任务部署场景。每次运行生成 21 个闭环评测格（每个阶段结束后评测全部已出现任务），并导出带掩码的策略。六次运行合计进行 360,000 次更新，最多执行 1,260,000 步评测。重新运行时请使用新的输出根目录，已有运行目录或报告不会被覆盖。

汇总使用最终一行的全部六次出现，计算最终任一步成功率和末步成功率，并通过每次运行 21 个评测格中的最小任一步成功率检查全阶段结论。报告包括训练种子上的均值和样本标准差、最终掩码策略张量的十进制 MB 大小（统计非分数参数、布尔出现掩码、归一化器以及路由原型和半径）、相对载荷降幅，以及末步成功率差值（百分点）。可以核对论文中的模式：默认方法的全部评测格都达到 100% 任一步成功率；载荷约为 1.10 MB 对 2.36 MB（减少 53.3%）；末步成功率为 76.11% 对 81.11%（低 5.0 个百分点）。缺少运行或评测格会导致报错。MuJoCo、PyTorch 构建版本和硬件都可能影响数值结果。

## 不训练也不准备模拟器资源的测试

```bash
TMPDIR="$PWD/.work" .train-venv/bin/python -E -B -m unittest discover -s tests -v
```

这些测试覆盖固定划分、路由和 AUC 并列情况、自由掩码选择与旧策略输出保持、NumPy 推理一致性、张量字节计数和完整运行汇总。两个环境都可以删除，不会影响导航环境。
