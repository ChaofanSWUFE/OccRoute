"""导航资源通过环境变量或启动参数显式指定。"""
import os
from pathlib import Path

PUBLIC_ROOT = Path(__file__).resolve().parents[3]
GODOT_DATA_ROOT = Path(os.environ.get("OFFBENCH_DATA_ROOT", PUBLIC_ROOT / "datasets/godot"))
WORKSPACE_PATH = os.environ.get("OFFBENCH_RUN_ROOT", str(PUBLIC_ROOT / "outputs"))
