"""
Flotsam Mission Console — 任务控制台后端
==========================================

把 agentic 管线的产出 (分布场 NetCDF + 任务计划 JSON + 运行清单) 通过
REST API 提供给前端蓝图风格控制台渲染.

数据布局:
    pipeline_output/runs/<run-key>/
        run_manifest.json      # 运行清单 (区域/热点/架次摘要/风窗口)
        mission_plan.json      # 完整任务计划 (航点级)
        distribution_field.nc  # 后验分布场 (CF NetCDF)
        pollution_report.md    # 人类可读报告
    兼容旧版平铺布局: pipeline_output/ 根目录下的同名文件 → 伪运行 "latest".

启动:
    cd <repo root>
    python -m web_console.app            # http://localhost:8300
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

REPO_ROOT = Path(__file__).resolve().parent.parent
PIPELINE_OUTPUT = REPO_ROOT / "pipeline_output"
RUNS_DIR = PIPELINE_OUTPUT / "runs"
STATIC_DIR = Path(__file__).resolve().parent / "static"

sys.path.insert(0, str(REPO_ROOT))

app = FastAPI(
    title="Flotsam Mission Console",
    description="区域塑料污染分布场 — agentic 管线任务控制台",
    version="0.1.0",
)


# ------------------------------------------------------------
# 运行目录解析
# ------------------------------------------------------------
def _run_dir(key: str) -> Path:
    """运行键 → 目录. 'latest' 兼容旧版平铺布局."""
    if key == "latest":
        if (PIPELINE_OUTPUT / "distribution_field.nc").exists():
            return PIPELINE_OUTPUT
        raise HTTPException(404, "尚无管线运行输出 (pipeline_output/ 为空)")
    d = RUNS_DIR / key
    if not d.is_dir():
        raise HTTPException(404, f"未知运行: {key}")
    return d


def _list_runs() -> list[dict]:
    """所有可用运行 (新布局 runs/ + 旧布局 latest), 按时间倒序."""
    runs: list[dict] = []
    if RUNS_DIR.is_dir():
        for d in sorted(RUNS_DIR.iterdir(), reverse=True):
            if d.is_dir() and (d / "run_manifest.json").exists():
                try:
                    m = json.loads((d / "run_manifest.json").read_text("utf-8"))
                except Exception:  # noqa: BLE001 - 损坏清单跳过
                    continue
                runs.append(
                    {
                        "key": d.name,
                        "region": (m.get("region") or {}).get("name", d.name),
                        "generated_at": m.get("generated_at", ""),
                        "layout": "runs",
                    }
                )
    if (PIPELINE_OUTPUT / "distribution_field.nc").exists():
        runs.append(
            {
                "key": "latest",
                "region": "最近一次运行 (旧布局)",
                "generated_at": "",
                "layout": "flat",
            }
        )
    return runs


# ------------------------------------------------------------
# API
# ------------------------------------------------------------
@app.get("/api/health")
async def health():
    return {"ok": True, "runs_dir": str(RUNS_DIR)}


@app.get("/api/regions")
async def regions():
    """已注册河口区域 (供控制台展示可选目标)."""
    from flotsam_pipeline.regions import REGIONS, list_regions

    out = []
    for key in list_regions():
        r = REGIONS[key]
        out.append(
            {
                "key": key,
                "name": r.name,
                "bbox": list(r.bbox),
                "base": [r.base_lon, r.base_lat],
                "sources": [
                    {"label": s.label, "lon": s.lon, "lat": s.lat}
                    for s in r.sources
                ],
            }
        )
    return {"regions": out}


@app.get("/api/runs")
async def runs():
    return {"runs": _list_runs()}


@app.get("/api/run/{key}/manifest")
async def run_manifest(key: str):
    d = _run_dir(key)
    p = d / "run_manifest.json"
    if not p.exists():
        raise HTTPException(404, f"运行 {key} 缺少 run_manifest.json (旧版运行?)")
    return json.loads(p.read_text("utf-8"))


@app.get("/api/run/{key}/plan")
async def run_plan(key: str):
    d = _run_dir(key)
    p = d / "mission_plan.json"
    if not p.exists():
        raise HTTPException(404, f"运行 {key} 缺少 mission_plan.json")
    return json.loads(p.read_text("utf-8"))


@app.get("/api/run/{key}/recovery")
async def run_recovery(key: str):
    """被动回收规划 (recovery_plan.json); 旧版运行无此文件 → 404."""
    d = _run_dir(key)
    p = d / "recovery_plan.json"
    if not p.exists():
        raise HTTPException(404, f"运行 {key} 缺少 recovery_plan.json (旧版运行?)")
    return json.loads(p.read_text("utf-8"))


@app.get("/api/run/{key}/field")
async def run_field(key: str):
    """后验分布场 NetCDF → JSON (网格 + 密度 + 置信度)."""
    import xarray as xr

    d = _run_dir(key)
    p = d / "distribution_field.nc"
    if not p.exists():
        raise HTTPException(404, f"运行 {key} 缺少 distribution_field.nc")
    ds = xr.open_dataset(p)
    density = np.asarray(ds["plastic_density"].values, dtype=np.float64)
    confidence = np.asarray(ds["confidence"].values, dtype=np.float64)
    payload = {
        "lon": np.round(ds["lon"].values, 6).tolist(),
        "lat": np.round(ds["lat"].values, 6).tolist(),
        "density": np.round(density, 8).tolist(),
        "confidence": np.round(confidence, 4).tolist(),
        "attrs": {k: str(v) for k, v in ds.attrs.items()},
    }
    ds.close()
    return payload


@app.get("/api/run/{key}/report", response_class=PlainTextResponse)
async def run_report(key: str):
    d = _run_dir(key)
    p = d / "pollution_report.md"
    if not p.exists():
        raise HTTPException(404, f"运行 {key} 缺少 pollution_report.md")
    return p.read_text("utf-8")


# ------------------------------------------------------------
# 静态前端
# ------------------------------------------------------------
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8300)
