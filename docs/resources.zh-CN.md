# 导航实验资源

[English](resources.md) | **简体中文**

导航实验使用 [Continual NavBench](https://github.com/anosubcog9438/continual-nav-bench) 分发的示范数据和模拟器，请从上游公开地址获取。本仓库不包含轨迹或模拟器文件。

1. 下载[示范数据压缩包](https://drive.google.com/drive/folders/1QHzGofKymDIkoN1_4FlPwLlJ0pFwilUo?usp=sharing)，解压后应存在 `datasets/godot/simpletown/maze_0/*.pt` 和 `datasets/godot/amazeville/maze_1/high/*.pt` 等路径。请保留原始文件名。代码包只包含排序后文件名的整数排列，用于固定不同文件系统上种子采样器的输入顺序。互斥划分还取决于回合标识。请只使用可信上游提供的 `.pt` 文件。
2. 如果需要评测导航策略，请从[游戏程序目录](https://drive.google.com/drive/folders/1ixd0XJI--7MsZ-gOxF00POYzYYLmJ-6V?usp=sharing)下载 `ubuntu2204.x86_64` 和 `ubuntu2204.pck`，将二者一起放入 `resources/godot/`，并为下载的 `ubuntu2204.x86_64` 添加执行权限。导航实验不需要安装游戏引擎，也不需要重新采集示范。只分析轨迹时不需要游戏程序。
3. 在发布代码根目录检查目录布局：

```bash
python scripts/check_resources.py --data-root datasets/godot --godot-dir resources/godot
```

如果只研究 SimpleTown，可以加上 `--stream st1`；只做数据分析时可以省略 `--godot-dir`。ST1 和 ST25 使用编号为 0、2、3、4、7 的五个 SimpleTown 迷宫，每个迷宫有 250 个回合。AV1 和 AV2 分别使用编号 1–4 的四个 AmazeVille 迷宫的高障碍和低障碍版本，每种迷宫和障碍模式有 100 个回合。该检查只核对预期文件数量，不验证文件内容。请将运行输出和模拟器临时文件放在下载数据之外。
