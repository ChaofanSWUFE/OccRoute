from __future__ import annotations

import json
import os
import platform
import random

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, cast

import torch

from offbench.utils.data import convert_cfg
from offbench.utils.paths import WORKSPACE_PATH

try:
    import numpy as np
except ImportError:
    np = cast(Any, None)


RUN_MANIFEST_FILENAME = "run_manifest.json"
RUN_STATUS_FILENAME = "run_status.json"
RUN_STATE_SCHEMA_VERSION = 1


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    # 原子写入：先写 .tmp 再 os.replace，杜绝半截文件
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    os.replace(tmp_path, path)


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _ensure_run_directory_within_workspace(run_directory: Path) -> Path:
    resolved_run_directory = run_directory.resolve()
    workspace_root = Path(WORKSPACE_PATH).resolve()
    # 自定义输出根必须显式指定，运行目录只能位于允许的根目录内。
    external_root = os.environ.get("OFFBENCH_RUN_ROOT")
    allowed_external = external_root is not None and resolved_run_directory.is_relative_to(Path(external_root).resolve())
    if not resolved_run_directory.is_relative_to(workspace_root) and not allowed_external:
        raise ValueError(
            f"Run directory must stay within workspace: {resolved_run_directory}"
        )
    return resolved_run_directory


def apply_determinism(seed: int) -> Dict[str, Any]:
    random.seed(seed)
    if np is not None:
        np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    return {
        "seed": int(seed),
        "python_random_seed": int(seed),
        "numpy_random_seed": int(seed) if np is not None else None,
        "torch_manual_seed": int(seed),
        "torch_cuda_manual_seed_all": bool(torch.cuda.is_available()),
        "torch_cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "torch_cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
    }


def build_run_manifest(
    run_directory: Path,
    cfg: Any,
    *,
    setting: str,
    script_path: str,
    determinism: Dict[str, Any],
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    resolved_cfg = cast(Mapping[str, Any], convert_cfg(cfg))
    agent_cfg = cast(Mapping[str, Any], resolved_cfg.get("agent_cfg", {}))
    task_cfg = cast(Mapping[str, Any], resolved_cfg.get("task_cfg", {}))
    agent_id = str(agent_cfg.get("agent_id", ""))
    seed = resolved_cfg.get("seed")
    study_type = str(resolved_cfg.get("study_type") or "standard")
    metadata = {
        "group": str(resolved_cfg.get("stream_name") or task_cfg.get("task_name", "")),
        "agent_id": agent_id,
        "seed": seed,
        "study_type": study_type,
    }
    return {
        "schema_version": RUN_STATE_SCHEMA_VERSION,
        "created_at": _now_iso(),
        "setting": setting,
        "script_path": script_path,
        "run_dir": str(run_directory),
        "study_type": study_type,
        "hostname": platform.node(),
        "pid": os.getpid(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "determinism": determinism,
        "metadata": metadata,
        "cfg": resolved_cfg,
        "extra": extra or {},
    }


def write_run_manifest(
    run_directory: Path,
    cfg: Any,
    *,
    setting: str,
    script_path: str,
    determinism: Dict[str, Any],
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    manifest = build_run_manifest(
        run_directory,
        cfg,
        setting=setting,
        script_path=script_path,
        determinism=determinism,
        extra=extra,
    )
    _write_json(run_directory / RUN_MANIFEST_FILENAME, manifest)
    return manifest


def write_run_status(
    run_directory: Path,
    status: str,
    *,
    error_message: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    status_path = run_directory / RUN_STATUS_FILENAME
    previous = _read_json(status_path) or {}
    payload: Dict[str, Any] = {
        "schema_version": RUN_STATE_SCHEMA_VERSION,
        "status": status,
        "updated_at": _now_iso(),
        "started_at": previous.get("started_at") or _now_iso(),
    }
    if status == "completed":
        payload["completed_at"] = payload["updated_at"]
    if status == "failed":
        payload["failed_at"] = payload["updated_at"]
    if error_message:
        payload["error_message"] = error_message
    if extra:
        payload.update(extra)
    _write_json(status_path, payload)
    return payload


def initialize_run(
    run_directory: Path,
    cfg: Any,
    *,
    setting: str,
    script_path: str,
    extra: Optional[Dict[str, Any]] = None,
    enforce_workspace_boundary: bool = True,
) -> Dict[str, Any]:
    if enforce_workspace_boundary:
        run_directory = _ensure_run_directory_within_workspace(run_directory)
    else:
        run_directory = run_directory.resolve()
    run_directory.mkdir(parents=True, exist_ok=True)
    resolved_cfg = cast(Mapping[str, Any], convert_cfg(cfg))
    seed = int(resolved_cfg.get("seed", 0))
    determinism = apply_determinism(seed)
    manifest = write_run_manifest(
        run_directory,
        resolved_cfg,
        setting=setting,
        script_path=script_path,
        determinism=determinism,
        extra=extra,
    )
    write_run_status(run_directory, "running")
    return manifest


def mark_run_completed(run_directory: Path) -> Dict[str, Any]:
    return write_run_status(
        run_directory,
        "completed",
        extra={"is_full_run": True},
    )


def mark_run_failed(run_directory: Path, error: BaseException) -> Dict[str, Any]:
    return write_run_status(
        run_directory,
        "failed",
        error_message=f"{type(error).__name__}: {error}",
    )


