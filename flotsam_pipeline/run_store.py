"""run_store - 运行产物的目录布局 (staging -> runs/<key> -> 根 latest)

运行目录生命周期的唯一实现: 清理陈旧 staging、归档到 runs/、把一次完整
运行提升为根 latest 布局. 从 run_pipeline 拆出 (E-49): 它们是纯文件操作,
与编排逻辑无关, 但被回放/预览/主流程共用.
"""

from __future__ import annotations

import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

__all__ = ["LATEST_ARTIFACTS", "archive_run", "promote_run_to_root"]


LATEST_ARTIFACTS = (
    "run_manifest.json",
    "mission_plan.json",
    "recovery_plan.json",
    "source_attribution.json",
    "decision_trace.json",
    "distribution_field.nc",
    "evolution.nc",
    "prior.nc",
    "currents.nc",
    "ensemble.nc",
    "pollution_report.md",
    "distribution_map.png",
)


def _cleanup_stale_staging(staging_root: Path, max_age_h: float = 1.0) -> None:
    """清理崩溃运行遗留的 staging 目录 (超过 max_age_h 未更新才删).

    每次运行有独立 staging 子目录 (<region>_<pid>), 并发运行互不影响;
    只有陈旧遗留会被回收.
    """
    if not staging_root.exists():
        return
    now = time.time()
    for d in staging_root.iterdir():
        try:
            stale = d.is_dir() and now - d.stat().st_mtime > max_age_h * 3600
        except OSError:
            continue
        if stale:
            shutil.rmtree(d, ignore_errors=True)


def promote_run_to_root(run_dir: Path, root: Path) -> None:
    """把完整运行的产物提升到根 "latest" 布局 (控制台兼容).

    只在运行全程成功 (已归档) 后调用 — 中断的运行只留下 staging 目录,
    根目录永远是一次完整、自洽的运行.

    根目录被**精确镜像**为本次运行: 先删除根上所有已知产物, 再复制本次
    运行实际产出的文件. 这保证根不会残留上一次运行的产物 (如离线回放无
    evolution.nc/mission_plan.json 时, 不能留着旧运行的同名文件造成区域
    不一致).
    """
    root.mkdir(parents=True, exist_ok=True)
    for name in LATEST_ARTIFACTS:
        stale = root / name
        if stale.exists():
            stale.unlink()
    for name in LATEST_ARTIFACTS:
        src = run_dir / name
        if src.exists():
            shutil.copy2(src, root / name)


def archive_run(out_dir: Path, region_key: str, runs_dir: Path | None = None) -> str:
    """把本次运行的产出复制到 runs/<region>_<UTC时间戳>/.

    任务控制台 (web_console) 按 runs/ 目录列出可回放的历史运行.

    Args:
        out_dir: 产物所在目录 (staging 目录或旧版平铺根目录)
        region_key: 区域键名 (run key 前缀)
        runs_dir: 归档根目录; None = out_dir/runs (旧版平铺布局兼容)
    """
    from datetime import datetime, timezone

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_key = f"{region_key}_{ts}"
    if runs_dir is None:
        runs_dir = out_dir / "runs"
    run_dir = runs_dir / run_key
    run_dir.mkdir(parents=True, exist_ok=True)
    for name in LATEST_ARTIFACTS:
        if name == "distribution_map.png":
            continue  # 归档不含地图 PNG (根 latest 布局保留)
        src = out_dir / name
        if src.exists():
            shutil.copy2(src, run_dir / name)
    return run_key
