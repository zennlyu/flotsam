"""run_index — 两个控制台共用的运行目录扫描.

海洋控制台 (app.py) 与流域控制台 (watershed_routes.py) 各自写了一遍"列运行":
遍历 runs/ 目录 → 读每份 bundle → 跳过损坏 → 组装 {key, generated_at, layout}
→ 按 (generated_at, key) 倒序 → 末尾补一个"最近一次运行"的伪条目. 两份实现
的差别只在 bundle 文件名与摘要字段, 扫描/容错/排序规则应当只有一份.
"""

from __future__ import annotations

import json
from pathlib import Path

__all__ = ["scan_runs"]


def scan_runs(runs_dir: Path, *, filename: str, describe, latest=None) -> list[dict]:
    """列出运行目录, 最新在前; 损坏 bundle 跳过 (不因一条坏数据让列表 500).

    Args:
        runs_dir: 运行目录 (每个子目录一次运行).
        filename: 每次运行内的 bundle 文件名 ("run_manifest.json" / "console_bundle.json").
        describe: describe(payload, run_dir_name) -> dict, 产出该运行的展示字段
            (除 key/layout 外的内容). 抛异常即视为损坏 → 跳过.
        latest: 可选的 () -> dict | None, 生成"最近一次运行"伪条目 (旧布局).

    Returns:
        按 generated_at 倒序的运行列表 (新→旧).
    """
    runs: list[dict] = []
    if runs_dir.is_dir():
        for d in sorted(runs_dir.iterdir(), reverse=True):
            bundle = d / filename
            if not (d.is_dir() and bundle.is_file()):
                continue
            try:
                payload = json.loads(bundle.read_text("utf-8"))
                body = describe(payload, d.name)
            except Exception:  # noqa: BLE001 - 损坏运行跳过, 不拖垮列表
                continue
            runs.append({"key": d.name, "layout": "runs", **body})
    # 目录名以区域/流域键开头, 按名字排会把同一前缀永远排在最前 → 按生成时间排
    runs.sort(key=lambda r: (r.get("generated_at", ""), r["key"]), reverse=True)
    if latest is not None:
        tail = latest()
        if tail:
            runs.append(tail)
    return runs
