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
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Request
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

from .watershed_routes import router as watershed_router  # noqa: E402

app.include_router(watershed_router)


# ------------------------------------------------------------
# 后台任务管理 (模式 3 回放 / 管线运行)
# ------------------------------------------------------------
# 单任务槽: 回放与管线运行都会改写根 latest 布局, 并发会互相污染, 故
# 共享同一个任务槽串行执行. 离线回放秒级、全流程运行缓存命中时也是秒级
# (冷启动需拉 HYCOM/ERA5), 串行足够. 任务状态存内存, 进程重启即清空 —
# 运行产物本身已归档到 runs/, 不依赖此状态.
_JOB_LOCK = threading.Lock()
_JOB: dict | None = None


def _snapshot_run_keys() -> set[str]:
    if not RUNS_DIR.is_dir():
        return set()
    return {d.name for d in RUNS_DIR.iterdir() if d.is_dir()}


def _start_job(kind: str, region: str, cmd: list[str], log_name: str) -> dict:
    """后台启动子进程任务 (kind: 'replay' | 'pipeline'); 返回任务状态 dict."""
    global _JOB
    log_path = PIPELINE_OUTPUT / ".staging" / log_name
    log_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        stdout=log_path.open("wb"),
        stderr=subprocess.STDOUT,
        start_new_session=True,  # 脱离控制台进程组
    )
    _JOB = {
        "kind": kind,
        "status": "running",
        "region": region,
        "pid": proc.pid,
        "started_at": time.time(),
        "log": str(log_path),
        "run_key": None,
        "exit_code": None,
        "error": None,
        "_proc": proc,
        "_runs_before": _snapshot_run_keys(),
    }
    return _JOB


def _poll_job(job: dict) -> dict:
    """检查子进程状态; 结束时解析新 run key 与退出码."""
    proc = job.get("_proc")
    if proc is None or job["status"] != "running":
        return job
    rc = proc.poll()
    if rc is None:
        return job
    job["exit_code"] = rc
    if rc == 0:
        job["status"] = "done"
        new_keys = _snapshot_run_keys() - job["_runs_before"]
        # 归档键 = <region>_<UTC ts>; 取唯一新增 (防御性: 多个取最新)
        job["run_key"] = max(new_keys) if new_keys else None
    else:
        job["status"] = "failed"
        job["error"] = f"进程退出码 {rc} (日志: {job['log']})"
    return job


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
    # 目录名以区域键开头, 按名字排会把 yellow_* 永远排在最前. 按生成时间排.
    runs.sort(key=lambda r: (r["generated_at"], r["key"]), reverse=True)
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
                    {"label": s.label, "lon": s.lon, "lat": s.lat} for s in r.sources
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


@app.get("/api/run/{key}/decision-trace")
async def run_decision_trace(key: str):
    """自适应闭环决策轨迹 (decision_trace.json); 旧版运行无此文件 → 404."""
    d = _run_dir(key)
    p = d / "decision_trace.json"
    if not p.exists():
        raise HTTPException(404, f"运行 {key} 缺少 decision_trace.json (旧版运行?)")
    return json.loads(p.read_text("utf-8"))


@app.get("/api/run/{key}/evidence-chain/{zone_id}")
async def run_evidence_chain(key: str, zone_id: int):
    """回收区证据链 (CA5): zone → run → 逐轮决策 + 溯源归因 + 观测源构成.

    "这个回收区是怎么来的" — 调查工作台的逐区穿透查询. 即时构建
    (entity_graph 逻辑, 内存临时库, 不落盘), 复用 CA1-CA4 全部装载行为:
    产物缺位如实返回 None/缺键, 不虚构.

    前提: 该运行归档了 recovery_plan.json + run_manifest.json (在线运行
    自动归档; 旧版运行 → 404).
    """
    d = _run_dir(key)
    rec_path = d / "recovery_plan.json"
    if not rec_path.exists():
        raise HTTPException(404, f"运行 {key} 缺少 recovery_plan.json (旧版运行?)")

    from flotsam_pipeline.entity_graph import EntityGraph

    with tempfile.TemporaryDirectory() as tmp:
        g = EntityGraph(Path(tmp) / "chain.db")
        try:
            report = g.load_run(d, region_key="")
            if report["status"] != "ok":
                raise HTTPException(422, f"运行 {key} 产物无法装载: {report['error']}")
            try:
                chain = g.zone_evidence_chain(zone_id=zone_id, run_key=key)
            except KeyError as e:
                raise HTTPException(404, str(e))
            chain["data_gaps"] = report["data_gaps"]  # 诚实边界透传前端
            return chain
        finally:
            g.close()


@app.get("/api/run/{key}/evolution")
async def run_evolution(key: str):
    """概率场时间演化 (evolution.nc → JSON); 旧版运行无此文件 → 404."""
    import xarray as xr

    d = _run_dir(key)
    p = d / "evolution.nc"
    if not p.exists():
        raise HTTPException(404, f"运行 {key} 缺少 evolution.nc (旧版运行?)")
    ds = xr.open_dataset(p, decode_times=False)
    prob = np.asarray(ds["probability"].values, dtype=np.float64)
    payload = {
        "lon": np.round(ds["lon"].values, 6).tolist(),
        "lat": np.round(ds["lat"].values, 6).tolist(),
        "time_h": np.round(ds["time"].values, 3).tolist(),
        "prob": np.round(prob, 8).tolist(),
        "attrs": {k: str(v) for k, v in ds.attrs.items()},
    }
    ds.close()
    return payload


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


@app.get("/api/run/{key}/ensemble")
async def run_ensemble(key: str):
    """集合预报 NetCDF → JSON (均值 + 离散度; W18 不确定性图层数据源).

    仅当运行以 --ensemble N≥2 归档了 ensemble.nc 时可用; 否则 404
    (前端据此隐藏集合图层开关).
    """
    import xarray as xr

    d = _run_dir(key)
    p = d / "ensemble.nc"
    if not p.exists():
        raise HTTPException(
            404, f"运行 {key} 缺少 ensemble.nc — 该运行未启用集合预报 (--ensemble)"
        )
    ds = xr.open_dataset(p)
    payload = {
        "lon": np.round(ds["lon"].values, 6).tolist(),
        "lat": np.round(ds["lat"].values, 6).tolist(),
        "mean": np.round(
            np.asarray(ds["ensemble_mean"].values, dtype=np.float64), 8
        ).tolist(),
        "spread": np.round(
            np.asarray(ds["ensemble_spread"].values, dtype=np.float64), 8
        ).tolist(),
        "n_members": int(ds.sizes["member"]),
        "attrs": {k: str(v) for k, v in ds.attrs.items()},
    }
    ds.close()
    return payload


def _load_field_arrays(key: str):
    """运行键 → (lon, lat, density, confidence) numpy 数组."""
    import xarray as xr

    d = _run_dir(key)
    p = d / "distribution_field.nc"
    if not p.exists():
        raise HTTPException(404, f"运行 {key} 缺少 distribution_field.nc")
    ds = xr.open_dataset(p)
    out = (
        np.asarray(ds["lon"].values, dtype=np.float64),
        np.asarray(ds["lat"].values, dtype=np.float64),
        np.asarray(ds["plastic_density"].values, dtype=np.float64),
        np.asarray(ds["confidence"].values, dtype=np.float64),
    )
    ds.close()
    return out


@app.post("/api/run/{key}/backtrack")
async def run_backtrack(key: str, request: Request):
    """反向溯源 + 源归因 (W18 反向溯源视图 / 归因面板的数据源).

    对给定观测点, 用该运行归档的流场 (currents.nc) 反向积分 duration_h
    小时, 再把回溯终点归因到运行清单里的释放源 (radius_km 内最近源).

    请求体:
        {"points": [{"lon": 122.1, "lat": 31.0}, ...],   # 必填, 1-200 点
         "t_end": <unix seconds>,      # 可选; 缺省 = 流场最后时刻
         "duration_h": 48,             # 可选, 6-120
         "radius_km": 50}              # 可选, 归因半径

    返回:
        {"back_points": [...], "attribution": {labels, fractions,
         unattributed, dominant_source}, "meta": {...}}

    前提: 运行归档了 currents.nc (在线运行自动归档; 旧版运行 → 404).
    """
    d = _run_dir(key)
    currents_path = d / "currents.nc"
    if not currents_path.exists():
        raise HTTPException(
            404, f"运行 {key} 缺少 currents.nc — 反向溯源需要归档流场 (旧版运行?)"
        )
    try:
        body = await request.json()
    except Exception as e:  # noqa: BLE001 - 非法 JSON
        raise HTTPException(422, f"请求体不是合法 JSON: {e}") from e

    points = body.get("points")
    if not isinstance(points, list) or not (1 <= len(points) <= 200):
        raise HTTPException(422, "points 须为 1-200 个 {lon, lat} 对象的数组")
    try:
        lons = np.array([float(p["lon"]) for p in points], dtype=np.float64)
        lats = np.array([float(p["lat"]) for p in points], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as e:
        raise HTTPException(422, f"points 每项须含数值 lon/lat: {e}") from e
    if np.any(np.abs(lats) > 90):
        raise HTTPException(422, "lat 须在 [-90, 90]")

    duration_h = float(body.get("duration_h", 48.0))
    if not (6.0 <= duration_h <= 120.0):
        raise HTTPException(422, "duration_h 须在 [6, 120]")
    radius_km = float(body.get("radius_km", 50.0))
    if not (1.0 <= radius_km <= 500.0):
        raise HTTPException(422, "radius_km 须在 [1, 500]")

    from flotsam_pipeline.backtrack import backtrack_and_attribute
    from flotsam_pipeline.hycom_currents import load_current_field_nc
    from flotsam_pipeline.models import ReleaseSource

    field = load_current_field_nc(currents_path)
    t_end = body.get("t_end")
    t_end = float(t_end) if t_end is not None else float(field.time[-1])

    # 释放源: 优先运行清单 (该运行实际用的源), 缺清单 → 空源 (只回溯不归因)
    sources: list[ReleaseSource] = []
    manifest_path = d / "run_manifest.json"
    if manifest_path.exists():
        try:
            m = json.loads(manifest_path.read_text("utf-8"))
            for s in m.get("sources", []):
                sources.append(
                    ReleaseSource(
                        lon=float(s["lon"]),
                        lat=float(s["lat"]),
                        strength=float(s.get("strength", 1.0)),
                        label=str(s.get("label", "")),
                    )
                )
        except Exception:  # noqa: BLE001 - 损坏清单退回无源归因
            sources = []

    attr = backtrack_and_attribute(
        field,
        lons,
        lats,
        t_end,
        sources,
        duration_h=duration_h,
        radius_km=radius_km,
    )
    return {
        "back_points": [
            {"lon": round(float(lo), 6), "lat": round(float(la), 6)}
            for lo, la in zip(attr.back_lons, attr.back_lats)
        ],
        "attribution": {
            "source_labels": attr.source_labels,
            "fractions": [round(f, 4) for f in attr.fractions],
            "unattributed": round(attr.unattributed, 4),
            "dominant_source": attr.dominant_source,
            "radius_km": attr.radius_km,
            "n_points": attr.n_points,
        },
        "meta": {
            "t_end": t_end,
            "duration_h": duration_h,
            "currents_file": (
                str(currents_path.relative_to(REPO_ROOT))
                if currents_path.is_relative_to(REPO_ROOT)
                else str(currents_path)
            ),
            "n_sources": len(sources),
        },
    }


@app.post("/api/run/{key}/ais-intersect")
async def run_ais_intersect(key: str, request: Request):
    """溯源锥 × AIS 船迹相交 (CA6): 嫌疑过路船候选清单.

    用户点选观测点 (与 BACKTRACK 面板同款交互), 服务端从归档流场
    (currents.nc) 反向平流出**时序锥** (backtrack_2d_trajectory, CA2),
    与请求携带的 AIS 船迹做时空相交 (intersect_ais_with_cone) —
    返回 flotsam.ais-intersection/v1 载荷 (逐船触点/奉献度/最近距离).

    请求体:
        {"points": [{"lon": 122.1, "lat": 31.0}, ...],  # 必填, 1-200 点
         "duration_h": 24,     # 可选, 6-120 (回溯时长 = 锥时间窗宽)
         "proximity_km": 5,    # 可选, 0.5-50 (接触半径)
         "ais": [              # 必填, AIS 船迹 (调用方提供, 数据源无关)
           {"mmsi": 412556688,
            "track": [{"t": 1420812000, "lon": 122.2, "lat": 31.1}, ...]},
           ...]}

    诚实边界: AIS 由调用方提供 (GFW / MarineCadastre / 商业 API 导出),
    console 不拉真实 AIS; 相交结果 = 排查线索, 非执法证据 (ais_intersect
    模块边界透传前端).
    """
    d = _run_dir(key)
    currents_path = d / "currents.nc"
    if not currents_path.exists():
        raise HTTPException(
            404, f"运行 {key} 缺少 currents.nc — 溯源锥需要归档流场 (旧版运行?)"
        )
    try:
        body = await request.json()
    except Exception as e:  # noqa: BLE001 - 非法 JSON
        raise HTTPException(422, f"请求体不是合法 JSON: {e}") from e

    points = body.get("points")
    if not isinstance(points, list) or not (1 <= len(points) <= 200):
        raise HTTPException(422, "points 须为 1-200 个 {lon, lat} 对象的数组")
    try:
        lons = np.array([float(p["lon"]) for p in points], dtype=np.float64)
        lats = np.array([float(p["lat"]) for p in points], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as e:
        raise HTTPException(422, f"points 每项须含数值 lon/lat: {e}") from e
    if np.any(np.abs(lats) > 90):
        raise HTTPException(422, "lat 须在 [-90, 90]")

    duration_h = float(body.get("duration_h", 24.0))
    if not (6.0 <= duration_h <= 120.0):
        raise HTTPException(422, "duration_h 须在 [6, 120]")
    proximity_km = float(body.get("proximity_km", 5.0))
    if not (0.5 <= proximity_km <= 50.0):
        raise HTTPException(422, "proximity_km 须在 [0.5, 50]")

    ais = body.get("ais")
    if not isinstance(ais, list):
        raise HTTPException(422, "ais 须为船迹数组 [{mmsi, track:[{t,lon,lat}]}]")
    for i, rec in enumerate(ais):
        if (
            not isinstance(rec, dict)
            or "mmsi" not in rec
            or not isinstance(rec.get("track"), list)
        ):
            raise HTTPException(
                422,
                f"ais[{i}] 须为 {{mmsi, track: [{{t, lon, lat}}, ...]}} (track 缺失)",
            )
        for j, p in enumerate(rec["track"]):
            try:
                float(p["t"]), float(p["lon"]), float(p["lat"])
            except (KeyError, TypeError, ValueError) as e:
                raise HTTPException(
                    422, f"ais[{i}].track[{j}] 须含数值 t/lon/lat: {e}"
                ) from e

    from flotsam_pipeline.ais_intersect import (
        intersect_ais_with_cone,
        intersection_to_dict,
    )
    from flotsam_pipeline.backtrack import backtrack_2d_trajectory
    from flotsam_pipeline.hycom_currents import load_current_field_nc

    field = load_current_field_nc(currents_path)
    t_end = float(field.time[-1])
    traj = backtrack_2d_trajectory(
        field, lons, lats, t_end, duration_h=duration_h, dt_s=3600.0
    )
    res = intersect_ais_with_cone(ais, traj, proximity_km=proximity_km)
    return intersection_to_dict(res)


@app.get("/api/run/{key}/seasonal-fate")
async def run_seasonal_fate(
    key: str, months: str = "1,4,7,10", horizon_days: float = 30.0
):
    """季节化长期归趋 (G5: Wave G 季节产品控制台数据源).

    用该运行归档的流场 (currents.nc) + 清单释放源, 按需计算逐月释放的
    季节化长期搁浅归趋 (G1 seasonal_fate): 四季搁浅份额 + 季节性指数 +
    峰值月 + 逐岸段年度搁浅通量 (岸段 = 区域 bbox 按纬度中线自动南北
    划分).

    查询参数:
        months: 逗号分隔月份子集 (默认 "1,4,7,10" 四季代表月)
        horizon_days: 每情景长期积分时长 (7-90, 默认 30)

    前提: 运行归档了 currents.nc 与 run_manifest.json (含 sources);
    缺失 → 404. 计算为按需 (不写文件), 4 情景 × 30 天约 0.5s.

    诚实边界: 季节风为一阶谐波参数化 + 海流稳态 + 搁浅常数假设;
    产品是相对风险排序, 非绝对通量预报 (见 seasonal_fate 模块).
    """
    d = _run_dir(key)
    currents_path = d / "currents.nc"
    if not currents_path.exists():
        raise HTTPException(
            404, f"运行 {key} 缺少 currents.nc — 季节归趋需要归档流场 (旧版运行?)"
        )
    manifest_path = d / "run_manifest.json"
    if not manifest_path.exists():
        raise HTTPException(404, f"运行 {key} 缺少 run_manifest.json")

    # 解析月份子集
    try:
        month_list = sorted({int(x) for x in months.split(",") if x.strip()})
    except ValueError as e:
        raise HTTPException(422, f"months 不是合法整数列表: {e}") from e
    if not month_list or any(m < 1 or m > 12 for m in month_list):
        raise HTTPException(422, "months 每项须在 [1, 12]")
    if not (7.0 <= horizon_days <= 90.0):
        raise HTTPException(422, "horizon_days 须在 [7, 90]")

    try:
        m = json.loads(manifest_path.read_text("utf-8"))
        region_bbox = m["region"]["bbox"]
        raw_sources = m["sources"]
    except (KeyError, json.JSONDecodeError) as e:
        raise HTTPException(
            422, f"run_manifest.json 缺 region.bbox/sources: {e}"
        ) from e
    if not raw_sources:
        raise HTTPException(422, "运行清单无释放源, 无法计算季节归趋")

    from flotsam_pipeline.hycom_currents import load_current_field_nc
    from flotsam_pipeline.models import ReleaseSource
    from flotsam_pipeline.seasonal_fate import (
        aggregate_seasonal_fate,
        coastal_beaching_flux,
        monthly_release_fate_scenarios,
    )

    field = load_current_field_nc(currents_path)
    # 端点限速: 每源粒子上限 150 (按需计算, 保持响应 <1s 量级)
    sources = [
        ReleaseSource(
            lon=float(s["lon"]),
            lat=float(s["lat"]),
            strength=float(s.get("strength", 1.0)),
            n_particles=min(int(s.get("n_particles", 150)), 150),
            label=str(s.get("label", "")),
        )
        for s in raw_sources
    ]

    sc = monthly_release_fate_scenarios(
        field,
        sources,
        year=2000,
        horizon_days=horizon_days,
        months=month_list,
        windage=0.03,
        monsoon_kwargs={"monsoon_u": 6.0, "monsoon_v": 2.5},
        dt_s=6 * 3600,
        save_every=20,
        p_beach=0.8,
        seed=42,
    )
    agg = aggregate_seasonal_fate(sc)

    # 岸段自动划分: 区域 bbox 按纬度中线分南北两段
    lon_min, lon_max, lat_min, lat_max = (float(x) for x in region_bbox)
    lat_mid = (lat_min + lat_max) / 2
    segments = {
        "north": (lon_min, lon_max, lat_mid, lat_max),
        "south": (lon_min, lon_max, lat_min, lat_mid),
    }
    flux = coastal_beaching_flux(sc, segments)

    return {
        "monthly_beached": {
            str(mo): round(v, 4) for mo, v in agg["monthly_beached"].items()
        },
        "season_beached": {s: round(v, 4) for s, v in agg["season_beached"].items()},
        "annual_beached": round(agg["annual_beached"], 4),
        "seasonality_index": round(agg["seasonality_index"], 4),
        "peak_month": agg["peak_month"],
        "beaching_flux": {
            "annual": {k: round(v, 1) for k, v in flux["annual_flux"].items()},
            "peak_season": flux["peak_season"],
            "total_beached": flux["total_beached"],
            "outside_count": flux["outside_count"],
            "conserved": flux["conserved"],
        },
        "meta": {
            "months": month_list,
            "horizon_days": horizon_days,
            "n_sources": len(sources),
            "honest_boundary": (
                "first-harmonic seasonal wind parameterization; steady "
                "currents; constant beaching probability; relative risk "
                "ranking, not absolute flux forecast"
            ),
        },
    }


@app.get("/api/run/{key}/multiyear-fate")
async def run_multiyear_fate(
    key: str,
    n_years: int = 5,
    eps: float = 0.3,
    months: str = "1,4,7,10",
    horizon_days: float = 30.0,
):
    """多年归趋气候态 (K2: Wave J 年际产品控制台数据源).

    用该运行归档的流场 (currents.nc) + 清单释放源, 按需计算多年季节归趋
    (J1 multiyear_seasonal_fate) 并聚合成气候态 (J2 multiyear_fate_
    climatology): 多年平均搁浅份额 ± SEM + 年际分位区间 + 逐年值 +
    年际变异系数 + 极端年.

    查询参数:
        n_years: 模拟年数 (1-50, 默认 5)
        eps: 年际调制强度 ∈ [0, 1) (默认 0.3; 0 = 无年际变率)
        months: 逗号分隔月份子集 (默认 "1,4,7,10" 四季代表月)
        horizon_days: 每情景长期积分时长 (7-90, 默认 30)

    前提: 运行归档了 currents.nc 与 run_manifest.json (含 sources);
    缺失 → 404. 计算为按需 (不写文件), 每源粒子上限 100 防超时.

    诚实边界: 年际变率是确定性伪随机季风振幅调制 (代理 ENSO 类低频
    变率的幅度起伏), 不是真实 ENSO/再分析; 季节风一阶谐波 + 海流稳态 +
    搁浅常数假设; 产品是相对风险排序, 非绝对通量预报.
    """
    d = _run_dir(key)
    currents_path = d / "currents.nc"
    if not currents_path.exists():
        raise HTTPException(
            404, f"运行 {key} 缺少 currents.nc — 多年归趋需要归档流场 (旧版运行?)"
        )
    manifest_path = d / "run_manifest.json"
    if not manifest_path.exists():
        raise HTTPException(404, f"运行 {key} 缺少 run_manifest.json")

    if not (1 <= n_years <= 50):
        raise HTTPException(422, "n_years 须在 [1, 50]")
    if not (0.0 <= eps < 1.0):
        raise HTTPException(422, "eps 须在 [0, 1)")
    try:
        month_list = sorted({int(x) for x in months.split(",") if x.strip()})
    except ValueError as e:
        raise HTTPException(422, f"months 不是合法整数列表: {e}") from e
    if not month_list or any(m < 1 or m > 12 for m in month_list):
        raise HTTPException(422, "months 每项须在 [1, 12]")
    if not (7.0 <= horizon_days <= 90.0):
        raise HTTPException(422, "horizon_days 须在 [7, 90]")

    try:
        m = json.loads(manifest_path.read_text("utf-8"))
        raw_sources = m["sources"]
    except (KeyError, json.JSONDecodeError) as e:
        raise HTTPException(422, f"run_manifest.json 缺 sources: {e}") from e
    if not raw_sources:
        raise HTTPException(422, "运行清单无释放源, 无法计算多年归趋")

    from flotsam_pipeline.hycom_currents import load_current_field_nc
    from flotsam_pipeline.models import ReleaseSource
    from flotsam_pipeline.seasonal_fate import (
        multiyear_fate_climatology,
        multiyear_seasonal_fate,
    )

    field = load_current_field_nc(currents_path)
    # 端点限速: 每源粒子上限 100 (n_years × 月数情景, 保持响应秒级)
    sources = [
        ReleaseSource(
            lon=float(s["lon"]),
            lat=float(s["lat"]),
            strength=float(s.get("strength", 1.0)),
            n_particles=min(int(s.get("n_particles", 100)), 100),
            label=str(s.get("label", "")),
        )
        for s in raw_sources
    ]

    my = multiyear_seasonal_fate(
        field,
        sources,
        start_year=2000,
        n_years=n_years,
        horizon_days=horizon_days,
        months=month_list,
        eps=eps,
        windage=0.03,
        monsoon_kwargs={"monsoon_u": 6.0, "monsoon_v": 2.5},
        dt_s=6 * 3600,
        save_every=20,
        p_beach=0.8,
        seed=42,
    )
    clim = multiyear_fate_climatology(my)

    return {
        "n_years": clim["n_years"],
        "climatology_mean": round(clim["climatology_mean"], 4),
        "sem": round(clim["sem"], 4),
        "std": round(clim["std"], 4),
        "interannual_cv": round(clim["interannual_cv"], 4),
        "quantiles": {f"{q:.2f}": round(v, 4) for q, v in clim["quantiles"].items()},
        "interval": [round(v, 4) for v in clim["interval"]],
        "annual_values": {
            str(y): round(v, 4) for y, v in clim["annual_values"].items()
        },
        "extreme_years": clim["extreme_years"],
        "monthly_climatology": {
            str(mo): {k: round(v, 4) for k, v in mc.items()}
            for mo, mc in clim["monthly_climatology"].items()
        },
        "meta": {
            "months": month_list,
            "horizon_days": horizon_days,
            "eps": eps,
            "n_sources": len(sources),
            "honest_boundary": (
                "interannual variability is a deterministic pseudo-random "
                "monsoon-amplitude modulation (proxy for ENSO-like low-"
                "frequency variability), not real ENSO/reanalysis; "
                "first-harmonic seasonal wind; steady currents; constant "
                "beaching probability; relative risk ranking, not absolute "
                "flux forecast"
            ),
        },
    }


@app.get("/api/run/{key}/multiyear-ensemble")
async def run_multiyear_ensemble(
    key: str,
    n_years: int = 3,
    eps: float = 0.3,
    n_members: int = 3,
    months: str = "1,7",
    horizon_days: float = 30.0,
):
    """多年集合方差分解 (O1: N1 全栈接入).

    用该运行归档的流场 + 清单释放源, 按需计算多年集合预报 (N1
    ensemble_multiyear_fate): 成员 × 年矩阵 → 年际变率 vs 参数不确定性
    方差分解 (variance_ratio), 回答"多年归趋的不确定性主要来自哪一年
    (年际) 还是参数没标定好 (参数)".

    查询参数:
        n_years: 模拟年数 (1-20, 默认 3; 集合 × 年数 × 月数, 限速)
        eps: 年际调制强度 ∈ [0, 1) (默认 0.3)
        n_members: 集合成员数 (1-8, 默认 3)
        months: 逗号分隔月份子集 (默认 "1,7" 冬夏代表月)
        horizon_days: 每情景长期积分时长 (7-90, 默认 30)

    前提: 运行归档了 currents.nc 与 run_manifest.json; 缺失 → 404.
    每源粒子上限 60 防超时 (成员 × 年 × 月情景数多).

    诚实边界: 成员只扰动 windage/扩散 (parameter uncertainty), 不含流场/
    模型结构误差; 年际为伪随机调制; 方差分解是描述性样本方差, 非统计推断.
    """
    d = _run_dir(key)
    currents_path = d / "currents.nc"
    if not currents_path.exists():
        raise HTTPException(
            404, f"运行 {key} 缺少 currents.nc — 多年集合需要归档流场 (旧版运行?)"
        )
    manifest_path = d / "run_manifest.json"
    if not manifest_path.exists():
        raise HTTPException(404, f"运行 {key} 缺少 run_manifest.json")

    if not (1 <= n_years <= 20):
        raise HTTPException(422, "n_years 须在 [1, 20]")
    if not (0.0 <= eps < 1.0):
        raise HTTPException(422, "eps 须在 [0, 1)")
    if not (1 <= n_members <= 8):
        raise HTTPException(422, "n_members 须在 [1, 8]")
    try:
        month_list = sorted({int(x) for x in months.split(",") if x.strip()})
    except ValueError as e:
        raise HTTPException(422, f"months 不是合法整数列表: {e}") from e
    if not month_list or any(m < 1 or m > 12 for m in month_list):
        raise HTTPException(422, "months 每项须在 [1, 12]")
    if not (7.0 <= horizon_days <= 90.0):
        raise HTTPException(422, "horizon_days 须在 [7, 90]")

    try:
        m = json.loads(manifest_path.read_text("utf-8"))
        raw_sources = m["sources"]
    except (KeyError, json.JSONDecodeError) as e:
        raise HTTPException(422, f"run_manifest.json 缺 sources: {e}") from e
    if not raw_sources:
        raise HTTPException(422, "运行清单无释放源, 无法计算多年集合")

    from flotsam_pipeline.ensemble import EnsembleConfig
    from flotsam_pipeline.hycom_currents import load_current_field_nc
    from flotsam_pipeline.models import ReleaseSource
    from flotsam_pipeline.seasonal_fate import ensemble_multiyear_fate

    field = load_current_field_nc(currents_path)
    sources = [
        ReleaseSource(
            lon=float(s["lon"]),
            lat=float(s["lat"]),
            strength=float(s.get("strength", 1.0)),
            n_particles=min(int(s.get("n_particles", 60)), 60),
            label=str(s.get("label", "")),
        )
        for s in raw_sources
    ]

    cfg = EnsembleConfig(n_members=n_members)
    ens = ensemble_multiyear_fate(
        field,
        sources,
        start_year=2000,
        n_years=n_years,
        horizon_days=horizon_days,
        months=month_list,
        eps=eps,
        cfg=cfg,
        windage=0.03,
        monsoon_kwargs={"monsoon_u": 6.0, "monsoon_v": 2.5},
        dt_s=6 * 3600,
        save_every=20,
        p_beach=0.8,
        seed=42,
    )

    ratio = ens["variance_ratio"]
    total = ens["interannual_var"] + ens["param_var"]
    dominant = "none" if total <= 0 else ("interannual" if ratio > 0.5 else "parameter")

    return {
        "n_years": n_years,
        "n_members": n_members,
        "annual_median": {str(y): round(v, 4) for y, v in ens["annual_median"].items()},
        "annual_q": {
            str(y): {f"{q:.2f}": round(v, 4) for q, v in qq.items()}
            for y, qq in ens["annual_q"].items()
        },
        "interannual_var": round(ens["interannual_var"], 6),
        "param_var": round(ens["param_var"], 6),
        "variance_ratio": round(ratio, 4),
        "dominant_source": dominant,
        "meta": {
            "months": month_list,
            "horizon_days": horizon_days,
            "eps": eps,
            "n_sources": len(sources),
            "honest_boundary": ens["meta"]["honest_boundary"],
        },
    }


@app.get("/api/run/{key}/trend-fate")
async def run_trend_fate(
    key: str,
    n_years: int = 5,
    eps: float = 0.3,
    trend: float = 0.0,
    months: str = "1,4,7,10",
    horizon_days: float = 30.0,
):
    """年代际趋势情景 (Q1: P1 全栈接入).

    用该运行归档的流场 + 清单释放源, 按需计算年代际趋势归趋 (P1
    trend_multiyear_fate): 季风振幅逐年线性缩放 (1 + eps·a(y) + trend·y),
    返回逐年搁浅份额 + trend_slope (最小二乘斜率, 份额/年) + 趋势方向
    标签, 回答"若季风长期增强/减弱, 搁浅归趋往哪漂、漂多快".

    查询参数:
        n_years: 模拟年数 (1-50, 默认 5)
        eps: 年际调制强度 ∈ [0, 1) (默认 0.3)
        trend: 年代际线性趋势 ∈ [-1, 1] (默认 0 = 无趋势)
        months: 逗号分隔月份子集 (默认 "1,4,7,10" 四季代表月)
        horizon_days: 每情景长期积分时长 (7-90, 默认 30)

    前提: 运行归档了 currents.nc 与 run_manifest.json; 缺失 → 404.
    每源粒子上限 100 防超时.

    诚实边界: trend 是人为设定的线性趋势参数化 (代理气候变化下季风长期
    变化), 不是真实气候模式投影; 伪随机年际 + 一阶谐波 + 稳态海流 +
    常数搁浅; 相对风险排序, 非绝对通量预报.
    """
    d = _run_dir(key)
    currents_path = d / "currents.nc"
    if not currents_path.exists():
        raise HTTPException(
            404, f"运行 {key} 缺少 currents.nc — 趋势情景需要归档流场 (旧版运行?)"
        )
    manifest_path = d / "run_manifest.json"
    if not manifest_path.exists():
        raise HTTPException(404, f"运行 {key} 缺少 run_manifest.json")

    if not (1 <= n_years <= 50):
        raise HTTPException(422, "n_years 须在 [1, 50]")
    if not (0.0 <= eps < 1.0):
        raise HTTPException(422, "eps 须在 [0, 1)")
    if abs(trend) > 1.0:
        raise HTTPException(422, "|trend| 须在 [0, 1]")
    try:
        month_list = sorted({int(x) for x in months.split(",") if x.strip()})
    except ValueError as e:
        raise HTTPException(422, f"months 不是合法整数列表: {e}") from e
    if not month_list or any(m < 1 or m > 12 for m in month_list):
        raise HTTPException(422, "months 每项须在 [1, 12]")
    if not (7.0 <= horizon_days <= 90.0):
        raise HTTPException(422, "horizon_days 须在 [7, 90]")

    try:
        m = json.loads(manifest_path.read_text("utf-8"))
        raw_sources = m["sources"]
    except (KeyError, json.JSONDecodeError) as e:
        raise HTTPException(422, f"run_manifest.json 缺 sources: {e}") from e
    if not raw_sources:
        raise HTTPException(422, "运行清单无释放源, 无法计算趋势情景")

    from flotsam_pipeline.hycom_currents import load_current_field_nc
    from flotsam_pipeline.models import ReleaseSource
    from flotsam_pipeline.seasonal_fate import trend_multiyear_fate

    field = load_current_field_nc(currents_path)
    sources = [
        ReleaseSource(
            lon=float(s["lon"]),
            lat=float(s["lat"]),
            strength=float(s.get("strength", 1.0)),
            n_particles=min(int(s.get("n_particles", 100)), 100),
            label=str(s.get("label", "")),
        )
        for s in raw_sources
    ]

    tr = trend_multiyear_fate(
        field,
        sources,
        start_year=2000,
        n_years=n_years,
        horizon_days=horizon_days,
        months=month_list,
        eps=eps,
        trend=trend,
        windage=0.03,
        monsoon_kwargs={"monsoon_u": 6.0, "monsoon_v": 2.5},
        dt_s=6 * 3600,
        save_every=20,
        p_beach=0.8,
        seed=42,
    )

    slope = tr["trend_slope"]
    # 趋势方向: 斜率阈值 1e-4 份额/年 (低于此视为无显著趋势)
    direction = (
        "worsening" if slope > 1e-4 else ("improving" if slope < -1e-4 else "flat")
    )

    return {
        "n_years": n_years,
        "annual_beached_by_year": {
            str(y): round(v, 4) for y, v in tr["annual_beached_by_year"].items()
        },
        "trend_slope": round(slope, 6),
        "trend_direction": direction,
        "interannual_cv": round(tr["interannual_cv"], 4),
        "extreme_years": tr["extreme_years"],
        "meta": {
            "months": month_list,
            "horizon_days": horizon_days,
            "eps": eps,
            "trend": trend,
            "n_sources": len(sources),
            "honest_boundary": (
                "trend is a prescribed linear parameterization of long-term "
                "monsoon change, not a climate-model projection; "
                "pseudo-random interannual modulation; first-harmonic "
                "seasonal wind; steady currents; constant beaching "
                "probability; relative risk ranking, not absolute flux"
            ),
        },
    }


@app.get("/api/run/{key}/trend-slope-map")
async def run_trend_slope_map(
    key: str,
    n_years: int = 5,
    eps: float = 0.3,
    trend: float = 0.0,
    months: str = "1,4,7,10",
    horizon_days: float = 30.0,
    grid_res_deg: float = 0.25,
):
    """趋势斜率图 (S1: R1 全栈接入).

    用该运行归档的流场 + 清单释放源, 按需计算趋势情景 (P1
    trend_multiyear_fate) + 逐格搁浅热点趋势斜率图 (R1
    trend_beaching_slope_map): 每格搁浅计数对年份最小二乘回归 → 斜率
    (粒/年²), 回答"趋势情景下哪段岸恶化最快".

    查询参数:
        n_years: 模拟年数 (1-50, 默认 5)
        eps: 年际调制强度 ∈ [0, 1) (默认 0.3)
        trend: 年代际线性趋势 ∈ [-1, 1] (默认 0 = 无趋势)
        months: 逗号分隔月份子集 (默认 "1,4,7,10" 四季代表月)
        horizon_days: 每情景长期积分时长 (7-90, 默认 30)
        grid_res_deg: 网格分辨率 (0.1-2.0 度, 默认 0.25)

    前提: 运行归档了 currents.nc 与 run_manifest.json; 缺失 → 404.
    每源粒子上限 100 防超时.

    诚实边界: bbox 外搁浅不计入; 逐格斜率是描述性最小二乘 (低自由度,
    不做显著性推断); trend 为人为线性参数化; 计数为粒子数非质量.
    """
    d = _run_dir(key)
    currents_path = d / "currents.nc"
    if not currents_path.exists():
        raise HTTPException(
            404, f"运行 {key} 缺少 currents.nc — 趋势斜率图需要归档流场 (旧版运行?)"
        )
    manifest_path = d / "run_manifest.json"
    if not manifest_path.exists():
        raise HTTPException(404, f"运行 {key} 缺少 run_manifest.json")

    if not (1 <= n_years <= 50):
        raise HTTPException(422, "n_years 须在 [1, 50]")
    if not (0.0 <= eps < 1.0):
        raise HTTPException(422, "eps 须在 [0, 1)")
    if abs(trend) > 1.0:
        raise HTTPException(422, "|trend| 须在 [0, 1]")
    if not (0.1 <= grid_res_deg <= 2.0):
        raise HTTPException(422, "grid_res_deg 须在 [0.1, 2.0]")
    try:
        month_list = sorted({int(x) for x in months.split(",") if x.strip()})
    except ValueError as e:
        raise HTTPException(422, f"months 不是合法整数列表: {e}") from e
    if not month_list or any(m < 1 or m > 12 for m in month_list):
        raise HTTPException(422, "months 每项须在 [1, 12]")
    if not (7.0 <= horizon_days <= 90.0):
        raise HTTPException(422, "horizon_days 须在 [7, 90]")

    try:
        m = json.loads(manifest_path.read_text("utf-8"))
        region_bbox = m["region"]["bbox"]
        raw_sources = m["sources"]
    except (KeyError, json.JSONDecodeError) as e:
        raise HTTPException(
            422, f"run_manifest.json 缺 region.bbox/sources: {e}"
        ) from e
    if not raw_sources:
        raise HTTPException(422, "运行清单无释放源, 无法计算趋势斜率图")

    from flotsam_pipeline.hycom_currents import load_current_field_nc
    from flotsam_pipeline.models import ReleaseSource
    from flotsam_pipeline.seasonal_fate import (
        trend_beaching_slope_map,
        trend_multiyear_fate,
    )

    field = load_current_field_nc(currents_path)
    sources = [
        ReleaseSource(
            lon=float(s["lon"]),
            lat=float(s["lat"]),
            strength=float(s.get("strength", 1.0)),
            n_particles=min(int(s.get("n_particles", 100)), 100),
            label=str(s.get("label", "")),
        )
        for s in raw_sources
    ]

    tr = trend_multiyear_fate(
        field,
        sources,
        start_year=2000,
        n_years=n_years,
        horizon_days=horizon_days,
        months=month_list,
        eps=eps,
        trend=trend,
        windage=0.03,
        monsoon_kwargs={"monsoon_u": 6.0, "monsoon_v": 2.5},
        dt_s=6 * 3600,
        save_every=20,
        p_beach=0.8,
        seed=42,
    )
    smap = trend_beaching_slope_map(
        tr,
        tuple(float(x) for x in region_bbox),
        grid_res_deg=grid_res_deg,
    )

    slope = smap["slope_map"]
    nonzero = slope[slope != 0]
    worst = smap["worst_cell"]
    return {
        "n_worsening": smap["n_worsening"],
        "n_improving": smap["n_improving"],
        "worst_cell": (
            {
                "lon": round(worst["lon"], 4),
                "lat": round(worst["lat"], 4),
                # 斜率不抹到 0: 量级可小于 1e-4, round4 会把正斜率显示成 0
                # (2026-08 AJ 波发现: 依赖升级扰动边界 FP 后暴露) — 用 8 位精度
                "slope": round(worst["slope"], 8),
            }
            if worst
            else None
        ),
        "max_slope": round(float(slope.max()), 8),
        "min_slope": round(float(slope.min()), 8),
        "mean_nonzero_slope": round(float(nonzero.mean()), 4) if len(nonzero) else 0.0,
        "conserved": smap["conserved"],
        "lon": [round(float(x), 4) for x in smap["lon"]],
        "lat": [round(float(x), 4) for x in smap["lat"]],
        "meta": {
            "months": month_list,
            "horizon_days": horizon_days,
            "eps": eps,
            "trend": trend,
            "grid_res_deg": grid_res_deg,
            "n_sources": len(sources),
            "honest_boundary": smap["meta"]["honest_boundary"],
        },
    }


@app.get("/api/run/{key}/trend-flux-slope")
async def run_trend_flux_slope(
    key: str,
    n_years: int = 5,
    eps: float = 0.3,
    trend: float = 0.0,
    months: str = "1,4,7,10",
    horizon_days: float = 30.0,
):
    """趋势岸段通量斜率 (U1: T1 全栈接入).

    用该运行归档的流场 + 清单释放源, 按需计算趋势情景 (P1
    trend_multiyear_fate) + 岸段通量趋势斜率 (T1 trend_coastal_flux_slope):
    逐岸段年化通量对年份最小二乘回归 → 斜率 (粒/年²), 回答"趋势情景下
    哪段岸的通量恶化最快". 岸段 = 区域 bbox 按纬度中线自动南北划分.

    查询参数:
        n_years: 模拟年数 (1-50, 默认 5)
        eps: 年际调制强度 ∈ [0, 1) (默认 0.3)
        trend: 年代际线性趋势 ∈ [-1, 1] (默认 0 = 无趋势)
        months: 逗号分隔月份子集 (默认 "1,4,7,10" 四季代表月)
        horizon_days: 每情景长期积分时长 (7-90, 默认 30)

    前提: 运行归档了 currents.nc 与 run_manifest.json; 缺失 → 404.
    每源粒子上限 100 防超时.

    诚实边界: 年化沿用 G3 约定; 几何岸段; 逐段斜率描述性最小二乘 (低
    自由度, 不做显著性推断); trend 为人为线性参数化; 计数为粒子数非质量.
    """
    d = _run_dir(key)
    currents_path = d / "currents.nc"
    if not currents_path.exists():
        raise HTTPException(
            404, f"运行 {key} 缺少 currents.nc — 趋势岸段通量需要归档流场 (旧版运行?)"
        )
    manifest_path = d / "run_manifest.json"
    if not manifest_path.exists():
        raise HTTPException(404, f"运行 {key} 缺少 run_manifest.json")

    if not (1 <= n_years <= 50):
        raise HTTPException(422, "n_years 须在 [1, 50]")
    if not (0.0 <= eps < 1.0):
        raise HTTPException(422, "eps 须在 [0, 1)")
    if abs(trend) > 1.0:
        raise HTTPException(422, "|trend| 须在 [0, 1]")
    try:
        month_list = sorted({int(x) for x in months.split(",") if x.strip()})
    except ValueError as e:
        raise HTTPException(422, f"months 不是合法整数列表: {e}") from e
    if not month_list or any(m < 1 or m > 12 for m in month_list):
        raise HTTPException(422, "months 每项须在 [1, 12]")
    if not (7.0 <= horizon_days <= 90.0):
        raise HTTPException(422, "horizon_days 须在 [7, 90]")

    try:
        m = json.loads(manifest_path.read_text("utf-8"))
        region_bbox = m["region"]["bbox"]
        raw_sources = m["sources"]
    except (KeyError, json.JSONDecodeError) as e:
        raise HTTPException(
            422, f"run_manifest.json 缺 region.bbox/sources: {e}"
        ) from e
    if not raw_sources:
        raise HTTPException(422, "运行清单无释放源, 无法计算趋势岸段通量")

    from flotsam_pipeline.hycom_currents import load_current_field_nc
    from flotsam_pipeline.models import ReleaseSource
    from flotsam_pipeline.seasonal_fate import (
        trend_coastal_flux_slope,
        trend_multiyear_fate,
    )

    field = load_current_field_nc(currents_path)
    sources = [
        ReleaseSource(
            lon=float(s["lon"]),
            lat=float(s["lat"]),
            strength=float(s.get("strength", 1.0)),
            n_particles=min(int(s.get("n_particles", 100)), 100),
            label=str(s.get("label", "")),
        )
        for s in raw_sources
    ]

    tr = trend_multiyear_fate(
        field,
        sources,
        start_year=2000,
        n_years=n_years,
        horizon_days=horizon_days,
        months=month_list,
        eps=eps,
        trend=trend,
        windage=0.03,
        monsoon_kwargs={"monsoon_u": 6.0, "monsoon_v": 2.5},
        dt_s=6 * 3600,
        save_every=20,
        p_beach=0.8,
        seed=42,
    )

    # 岸段自动划分: 区域 bbox 按纬度中线分南北两段 (同 G5 seasonal-fate)
    lon_min, lon_max, lat_min, lat_max = (float(x) for x in region_bbox)
    lat_mid = (lat_min + lat_max) / 2
    segments = {
        "north": (lon_min, lon_max, lat_mid, lat_max),
        "south": (lon_min, lon_max, lat_min, lat_mid),
    }
    out = trend_coastal_flux_slope(tr, segments)

    return {
        "slope": {seg: round(v, 4) for seg, v in out["slope"].items()},
        "worst_segment": out["worst_segment"],
        "annual_flux_by_year": {
            seg: {str(y): round(v, 1) for y, v in years.items()}
            for seg, years in out["annual_flux_by_year"].items()
        },
        "conserved": out["conserved"],
        "meta": {
            "months": month_list,
            "horizon_days": horizon_days,
            "eps": eps,
            "trend": trend,
            "n_sources": len(sources),
            "honest_boundary": out["meta"]["honest_boundary"],
        },
    }


@app.get("/api/run/{key}/trend-basin-slope")
async def run_trend_basin_slope(
    key: str,
    n_years: int = 5,
    eps: float = 0.3,
    trend: float = 0.0,
    months: str = "1,4,7,10",
    horizon_days: float = 30.0,
):
    """趋势跨盆地输运斜率 (V2: V1 全栈接入).

    用该运行归档的流场 + 清单释放源, 按需计算趋势情景 (P1
    trend_multiyear_fate) + 跨盆地输运份额趋势斜率 (V1
    trend_basin_transport_slope): 逐 (origin, dest) 对份额对年份最小二乘
    回归 → 斜率 (份额/年), 回答"趋势情景下哪条跨盆地输运路径增强最快,
    主导去向是否翻转". 盆地 = 区域 bbox 按经纬度中线自动四分 (nw/ne/sw/se).

    查询参数:
        n_years: 模拟年数 (1-50, 默认 5)
        eps: 年际调制强度 ∈ [0, 1) (默认 0.3)
        trend: 年代际线性趋势 ∈ [-1, 1] (默认 0 = 无趋势)
        months: 逗号分隔月份子集 (默认 "1,4,7,10" 四季代表月)
        horizon_days: 每情景长期积分时长 (7-90, 默认 30)

    前提: 运行归档了 currents.nc 与 run_manifest.json; 缺失 → 404.
    每源粒子上限 100 防超时.

    诚实边界: 几何 bbox 盆地 (自动四分); 逐对斜率描述性最小二乘 (低
    自由度, 不做显著性推断); trend 为人为线性参数化; 斜率单位份额/年;
    主导去向翻转只比较首尾年.
    """
    d = _run_dir(key)
    currents_path = d / "currents.nc"
    if not currents_path.exists():
        raise HTTPException(
            404, f"运行 {key} 缺少 currents.nc — 趋势跨盆地输运需要归档流场 (旧版运行?)"
        )
    manifest_path = d / "run_manifest.json"
    if not manifest_path.exists():
        raise HTTPException(404, f"运行 {key} 缺少 run_manifest.json")

    if not (1 <= n_years <= 50):
        raise HTTPException(422, "n_years 须在 [1, 50]")
    if not (0.0 <= eps < 1.0):
        raise HTTPException(422, "eps 须在 [0, 1)")
    if abs(trend) > 1.0:
        raise HTTPException(422, "|trend| 须在 [0, 1]")
    try:
        month_list = sorted({int(x) for x in months.split(",") if x.strip()})
    except ValueError as e:
        raise HTTPException(422, f"months 不是合法整数列表: {e}") from e
    if not month_list or any(m < 1 or m > 12 for m in month_list):
        raise HTTPException(422, "months 每项须在 [1, 12]")
    if not (7.0 <= horizon_days <= 90.0):
        raise HTTPException(422, "horizon_days 须在 [7, 90]")

    try:
        m = json.loads(manifest_path.read_text("utf-8"))
        region_bbox = m["region"]["bbox"]
        raw_sources = m["sources"]
    except (KeyError, json.JSONDecodeError) as e:
        raise HTTPException(
            422, f"run_manifest.json 缺 region.bbox/sources: {e}"
        ) from e
    if not raw_sources:
        raise HTTPException(422, "运行清单无释放源, 无法计算趋势跨盆地输运")

    from flotsam_pipeline.hycom_currents import load_current_field_nc
    from flotsam_pipeline.models import ReleaseSource
    from flotsam_pipeline.seasonal_fate import (
        trend_basin_transport_slope,
        trend_multiyear_fate,
    )

    field = load_current_field_nc(currents_path)
    sources = [
        ReleaseSource(
            lon=float(s["lon"]),
            lat=float(s["lat"]),
            strength=float(s.get("strength", 1.0)),
            n_particles=min(int(s.get("n_particles", 100)), 100),
            label=str(s.get("label", "")),
        )
        for s in raw_sources
    ]

    tr = trend_multiyear_fate(
        field,
        sources,
        start_year=2000,
        n_years=n_years,
        horizon_days=horizon_days,
        months=month_list,
        eps=eps,
        trend=trend,
        windage=0.03,
        monsoon_kwargs={"monsoon_u": 6.0, "monsoon_v": 2.5},
        dt_s=6 * 3600,
        save_every=20,
        p_beach=0.8,
        seed=42,
    )

    # 盆地自动四分: 区域 bbox 按经度/纬度中线切四象限 (nw/ne/sw/se)
    lon_min, lon_max, lat_min, lat_max = (float(x) for x in region_bbox)
    lon_mid = (lon_min + lon_max) / 2
    lat_mid = (lat_min + lat_max) / 2
    basins = {
        "nw": (lon_min, lon_mid, lat_mid, lat_max),
        "ne": (lon_mid, lon_max, lat_mid, lat_max),
        "sw": (lon_min, lon_mid, lat_min, lat_mid),
        "se": (lon_mid, lon_max, lat_min, lat_mid),
    }
    out = trend_basin_transport_slope(tr, basins)

    # (origin, dest) 元组键 → "origin→dest" 字符串 (JSON 安全)
    def _pair_str(pair):
        return f"{pair[0]}→{pair[1]}"

    return {
        "slope": {_pair_str(k): round(v, 6) for k, v in out["slope"].items()},
        "strengthening_pairs": [_pair_str(k) for k in out["strengthening_pairs"]],
        "weakening_pairs": [_pair_str(k) for k in out["weakening_pairs"]],
        "worst_pair": (_pair_str(out["worst_pair"]) if out["worst_pair"] else None),
        "dominant_dest_shift": out["dominant_dest_shift"],
        "annual_fraction_by_year": {
            _pair_str(k): {str(y): round(v, 4) for y, v in by_year.items()}
            for k, by_year in out["annual_fraction_by_year"].items()
        },
        "conserved": out["conserved"],
        "meta": {
            "months": month_list,
            "horizon_days": horizon_days,
            "eps": eps,
            "trend": trend,
            "n_sources": len(sources),
            "basins_quadrants": ["nw", "ne", "sw", "se"],
            "honest_boundary": out["meta"]["honest_boundary"],
        },
    }


@app.get("/api/run/{key}/return-period-risk")
async def run_return_period_risk(
    key: str,
    n_years: int = 10,
    eps: float = 0.3,
    months: str = "1,4,7,10",
    horizon_days: float = 30.0,
    return_periods: str = "2,5,10,20",
):
    """重现期风险水平 (X2: X1 全栈接入).

    用该运行归档的流场 + 清单释放源, 按需计算多年季节归趋 (J1
    multiyear_seasonal_fate) + 重现期风险 (X1 return_period_risk):
    T 年一遇的搁浅份额 = 年样本 (1−1/T) 经验分位, 回答"多少年一遇的
    极端搁浅水平". 用 N 年模拟表达 >N 年时间尺度风险语言.

    查询参数:
        n_years: 模拟年数 (1-50, 默认 10)
        eps: 年际调制强度 ∈ [0, 1) (默认 0.3; 0 = 无年际变率)
        months: 逗号分隔月份子集 (默认 "1,4,7,10" 四季代表月)
        horizon_days: 每情景长期积分时长 (7-90, 默认 30)
        return_periods: 逗号分隔重现期列表 (每项 ≥ 1, 默认 "2,5,10,20")

    前提: 运行归档了 currents.nc 与 run_manifest.json; 缺失 → 404.
    每源粒子上限 100 防超时.

    诚实边界: 重现期水平是确定性伪随机年际样本的经验分位 (非真实海洋
    抽样); T > n_years 为样本外插值, 仅作排序参考; 未拟合极值分布.
    """
    d = _run_dir(key)
    currents_path = d / "currents.nc"
    if not currents_path.exists():
        raise HTTPException(
            404, f"运行 {key} 缺少 currents.nc — 重现期风险需要归档流场 (旧版运行?)"
        )
    manifest_path = d / "run_manifest.json"
    if not manifest_path.exists():
        raise HTTPException(404, f"运行 {key} 缺少 run_manifest.json")

    if not (1 <= n_years <= 50):
        raise HTTPException(422, "n_years 须在 [1, 50]")
    if not (0.0 <= eps < 1.0):
        raise HTTPException(422, "eps 须在 [0, 1)")
    try:
        month_list = sorted({int(x) for x in months.split(",") if x.strip()})
    except ValueError as e:
        raise HTTPException(422, f"months 不是合法整数列表: {e}") from e
    if not month_list or any(m < 1 or m > 12 for m in month_list):
        raise HTTPException(422, "months 每项须在 [1, 12]")
    if not (7.0 <= horizon_days <= 90.0):
        raise HTTPException(422, "horizon_days 须在 [7, 90]")
    try:
        rp_list = sorted({float(x) for x in return_periods.split(",") if x.strip()})
    except ValueError as e:
        raise HTTPException(422, f"return_periods 不是合法数值列表: {e}") from e
    if not rp_list or any(T < 1 for T in rp_list):
        raise HTTPException(422, "return_periods 每项须 ≥ 1")

    try:
        m = json.loads(manifest_path.read_text("utf-8"))
        raw_sources = m["sources"]
    except (KeyError, json.JSONDecodeError) as e:
        raise HTTPException(422, f"run_manifest.json 缺 sources: {e}") from e
    if not raw_sources:
        raise HTTPException(422, "运行清单无释放源, 无法计算重现期风险")

    from flotsam_pipeline.hycom_currents import load_current_field_nc
    from flotsam_pipeline.models import ReleaseSource
    from flotsam_pipeline.seasonal_fate import (
        multiyear_seasonal_fate,
        return_period_risk,
    )

    field = load_current_field_nc(currents_path)
    sources = [
        ReleaseSource(
            lon=float(s["lon"]),
            lat=float(s["lat"]),
            strength=float(s.get("strength", 1.0)),
            n_particles=min(int(s.get("n_particles", 100)), 100),
            label=str(s.get("label", "")),
        )
        for s in raw_sources
    ]

    my = multiyear_seasonal_fate(
        field,
        sources,
        start_year=2000,
        n_years=n_years,
        horizon_days=horizon_days,
        months=month_list,
        eps=eps,
        windage=0.03,
        monsoon_kwargs={"monsoon_u": 6.0, "monsoon_v": 2.5},
        dt_s=6 * 3600,
        save_every=20,
        p_beach=0.8,
        seed=42,
    )
    out = return_period_risk(my, return_periods=tuple(rp_list))

    def _t_str(T):
        return str(int(T)) if float(T).is_integer() else f"{T:g}"

    return {
        "return_levels": {
            _t_str(T): round(v, 4) for T, v in out["return_levels"].items()
        },
        "extrapolated": {_t_str(T): v for T, v in out["extrapolated"].items()},
        "exceedance_prob_by_year": {
            str(y): round(v, 4) for y, v in out["exceedance_prob_by_year"].items()
        },
        "observed_max": round(out["observed_max"], 4),
        "worst_year": out["worst_year"],
        "n_years": out["n_years"],
        "meta": {
            "months": month_list,
            "horizon_days": horizon_days,
            "eps": eps,
            "n_sources": len(sources),
            "honest_boundary": out["meta"]["honest_boundary"],
        },
    }


@app.get("/api/run/{key}/transport-entropy")
async def run_transport_entropy(
    key: str,
    months: str = "1,4,7,10",
    horizon_days: float = 30.0,
):
    """输运路径熵·可预测性 (Y2: Y1 全栈接入).

    用该运行归档的流场 + 清单释放源, 按需计算逐月释放情景 (G1) +
    跨盆地输运矩阵 (G2 seasonal_basin_transport) + 输运路径 Shannon 熵
    (Y1 transport_path_entropy): 逐 origin 的去向分散度 (bit), 回答
    "这个源的塑料去向可预测吗" — 熵低 = 路径集中好布防, 熵高 = 弥散
    难清理. 盆地 = 区域 bbox 按经纬度中线自动四分 (nw/ne/sw/se).

    查询参数:
        months: 逗号分隔月份子集 (默认 "1,4,7,10" 四季代表月)
        horizon_days: 每情景长期积分时长 (7-90, 默认 30)

    前提: 运行归档了 currents.nc 与 run_manifest.json; 缺失 → 404.
    每源粒子上限 150 防超时.

    诚实边界: 熵是份额矩阵分散度 (几何盆地), 非动力学混沌/真实海洋
    不确定性; 归一化用活跃 dest 数; 0·log0 = 0; 份额为粒子数比例.
    """
    d = _run_dir(key)
    currents_path = d / "currents.nc"
    if not currents_path.exists():
        raise HTTPException(
            404, f"运行 {key} 缺少 currents.nc — 输运路径熵需要归档流场 (旧版运行?)"
        )
    manifest_path = d / "run_manifest.json"
    if not manifest_path.exists():
        raise HTTPException(404, f"运行 {key} 缺少 run_manifest.json")

    try:
        month_list = sorted({int(x) for x in months.split(",") if x.strip()})
    except ValueError as e:
        raise HTTPException(422, f"months 不是合法整数列表: {e}") from e
    if not month_list or any(m < 1 or m > 12 for m in month_list):
        raise HTTPException(422, "months 每项须在 [1, 12]")
    if not (7.0 <= horizon_days <= 90.0):
        raise HTTPException(422, "horizon_days 须在 [7, 90]")

    try:
        m = json.loads(manifest_path.read_text("utf-8"))
        region_bbox = m["region"]["bbox"]
        raw_sources = m["sources"]
    except (KeyError, json.JSONDecodeError) as e:
        raise HTTPException(
            422, f"run_manifest.json 缺 region.bbox/sources: {e}"
        ) from e
    if not raw_sources:
        raise HTTPException(422, "运行清单无释放源, 无法计算输运路径熵")

    from flotsam_pipeline.hycom_currents import load_current_field_nc
    from flotsam_pipeline.models import ReleaseSource
    from flotsam_pipeline.seasonal_fate import (
        monthly_release_fate_scenarios,
        seasonal_basin_transport,
        transport_path_entropy,
    )

    field = load_current_field_nc(currents_path)
    sources = [
        ReleaseSource(
            lon=float(s["lon"]),
            lat=float(s["lat"]),
            strength=float(s.get("strength", 1.0)),
            n_particles=min(int(s.get("n_particles", 150)), 150),
            label=str(s.get("label", "")),
        )
        for s in raw_sources
    ]

    sc = monthly_release_fate_scenarios(
        field,
        sources,
        year=2000,
        horizon_days=horizon_days,
        months=month_list,
        windage=0.03,
        monsoon_kwargs={"monsoon_u": 6.0, "monsoon_v": 2.5},
        dt_s=6 * 3600,
        save_every=20,
        p_beach=0.8,
        seed=42,
    )

    # 盆地自动四分: 区域 bbox 按经度/纬度中线切四象限 (同 V2)
    lon_min, lon_max, lat_min, lat_max = (float(x) for x in region_bbox)
    lon_mid = (lon_min + lon_max) / 2
    lat_mid = (lat_min + lat_max) / 2
    basins = {
        "nw": (lon_min, lon_mid, lat_mid, lat_max),
        "ne": (lon_mid, lon_max, lat_mid, lat_max),
        "sw": (lon_min, lon_mid, lat_min, lat_mid),
        "se": (lon_mid, lon_max, lat_min, lat_mid),
    }
    bt = seasonal_basin_transport(sc, basins)
    out = transport_path_entropy(bt)

    return {
        "entropy_by_origin": {
            o: round(h, 4) for o, h in out["entropy_by_origin"].items()
        },
        "normalized_by_origin": {
            o: round(v, 4) for o, v in out["normalized_by_origin"].items()
        },
        "n_active_dests_by_origin": out["n_active_dests_by_origin"],
        "most_predictable_origin": out["most_predictable_origin"],
        "least_predictable_origin": out["least_predictable_origin"],
        "meta": {
            "months": month_list,
            "horizon_days": horizon_days,
            "n_sources": len(sources),
            "base": out["meta"]["base"],
            "honest_boundary": out["meta"]["honest_boundary"],
        },
    }


@app.get("/api/run/{key}/entropy-trend")
async def run_entropy_trend(
    key: str,
    n_years: int = 5,
    eps: float = 0.3,
    trend: float = 0.0,
    months: str = "1,4,7,10",
    horizon_days: float = 30.0,
):
    """年际熵变率·可预测性漂移 (Z2: Z1 全栈接入).

    用该运行归档的流场 + 清单释放源, 按需计算趋势情景 (P1
    trend_multiyear_fate) + 年际熵变率 (Z1 interannual_entropy_trend):
    逐年输运路径 Shannon 熵对年份最小二乘回归 → 熵斜率 (bit/年),
    回答"趋势情景下可预测性是否逐年漂移". 盆地 = 区域 bbox 按经纬度
    中线自动四分 (nw/ne/sw/se).

    查询参数:
        n_years: 模拟年数 (1-50, 默认 5)
        eps: 年际调制强度 ∈ [0, 1) (默认 0.3)
        trend: 年代际线性趋势 ∈ [-1, 1] (默认 0 = 无趋势)
        months: 逗号分隔月份子集 (默认 "1,4,7,10" 四季代表月)
        horizon_days: 每情景长期积分时长 (7-90, 默认 30)

    前提: 运行归档了 currents.nc 与 run_manifest.json; 缺失 → 404.
    每源粒子上限 100 防超时.

    诚实边界: 熵斜率描述性最小二乘 (低自由度不做显著性推断); 几何盆地;
    trend 人为线性参数化; 熵单位 bit.
    """
    d = _run_dir(key)
    currents_path = d / "currents.nc"
    if not currents_path.exists():
        raise HTTPException(
            404, f"运行 {key} 缺少 currents.nc — 年际熵变率需要归档流场 (旧版运行?)"
        )
    manifest_path = d / "run_manifest.json"
    if not manifest_path.exists():
        raise HTTPException(404, f"运行 {key} 缺少 run_manifest.json")

    if not (1 <= n_years <= 50):
        raise HTTPException(422, "n_years 须在 [1, 50]")
    if not (0.0 <= eps < 1.0):
        raise HTTPException(422, "eps 须在 [0, 1)")
    if abs(trend) > 1.0:
        raise HTTPException(422, "|trend| 须在 [0, 1]")
    try:
        month_list = sorted({int(x) for x in months.split(",") if x.strip()})
    except ValueError as e:
        raise HTTPException(422, f"months 不是合法整数列表: {e}") from e
    if not month_list or any(m < 1 or m > 12 for m in month_list):
        raise HTTPException(422, "months 每项须在 [1, 12]")
    if not (7.0 <= horizon_days <= 90.0):
        raise HTTPException(422, "horizon_days 须在 [7, 90]")

    try:
        m = json.loads(manifest_path.read_text("utf-8"))
        region_bbox = m["region"]["bbox"]
        raw_sources = m["sources"]
    except (KeyError, json.JSONDecodeError) as e:
        raise HTTPException(
            422, f"run_manifest.json 缺 region.bbox/sources: {e}"
        ) from e
    if not raw_sources:
        raise HTTPException(422, "运行清单无释放源, 无法计算年际熵变率")

    from flotsam_pipeline.hycom_currents import load_current_field_nc
    from flotsam_pipeline.models import ReleaseSource
    from flotsam_pipeline.seasonal_fate import (
        interannual_entropy_trend,
        trend_multiyear_fate,
    )

    field = load_current_field_nc(currents_path)
    sources = [
        ReleaseSource(
            lon=float(s["lon"]),
            lat=float(s["lat"]),
            strength=float(s.get("strength", 1.0)),
            n_particles=min(int(s.get("n_particles", 100)), 100),
            label=str(s.get("label", "")),
        )
        for s in raw_sources
    ]

    tr = trend_multiyear_fate(
        field,
        sources,
        start_year=2000,
        n_years=n_years,
        horizon_days=horizon_days,
        months=month_list,
        eps=eps,
        trend=trend,
        windage=0.03,
        monsoon_kwargs={"monsoon_u": 6.0, "monsoon_v": 2.5},
        dt_s=6 * 3600,
        save_every=20,
        p_beach=0.8,
        seed=42,
    )

    # 盆地自动四分: 区域 bbox 按经度/纬度中线切四象限 (同 V2/Y2)
    lon_min, lon_max, lat_min, lat_max = (float(x) for x in region_bbox)
    lon_mid = (lon_min + lon_max) / 2
    lat_mid = (lat_min + lat_max) / 2
    basins = {
        "nw": (lon_min, lon_mid, lat_mid, lat_max),
        "ne": (lon_mid, lon_max, lat_mid, lat_max),
        "sw": (lon_min, lon_mid, lat_min, lat_mid),
        "se": (lon_mid, lon_max, lat_min, lat_mid),
    }
    out = interannual_entropy_trend(tr, basins)

    return {
        "entropy_by_year": {
            str(y): {o: round(h, 4) for o, h in origins.items()}
            for y, origins in out["entropy_by_year"].items()
        },
        "entropy_slope": {o: round(s, 6) for o, s in out["entropy_slope"].items()},
        "most_dispersing_origin": out["most_dispersing_origin"],
        "conserved": out["conserved"],
        "meta": {
            "months": month_list,
            "horizon_days": horizon_days,
            "eps": eps,
            "trend": trend,
            "n_sources": len(sources),
            "base": out["meta"]["base"],
            "honest_boundary": out["meta"]["honest_boundary"],
        },
    }


@app.get("/api/compare")
async def compare_runs(a: str, b: str):
    """同区域两次运行的分布场对比: 差值场 + 数值变化统计.

    只支持同网格 (同区域不同时刻) — 跨区域对比无空间意义.
    统计 (诚实数值, 无视觉):
      - correlation: 两密度场 Pearson 相关
      - moved_mass_fraction: Σ|Δρ|/2 (归一化质量中发生再分布的份额)
      - top1_shift_km: 两场各自密度最大格之间的位移
    """
    lon_a, lat_a, dens_a, conf_a = _load_field_arrays(a)
    lon_b, lat_b, dens_b, conf_b = _load_field_arrays(b)

    if lon_a.shape != lon_b.shape or lat_a.shape != lat_b.shape:
        raise HTTPException(
            400,
            f"网格不一致 ({a}: {lon_a.shape}x{lat_a.shape} vs "
            f"{b}: {lon_b.shape}x{lat_b.shape}) — 对比仅支持同区域运行",
        )
    if not (
        np.allclose(lon_a, lon_b, atol=1e-6) and np.allclose(lat_a, lat_b, atol=1e-6)
    ):
        raise HTTPException(400, "网格坐标不一致 — 对比仅支持同区域运行")

    diff = dens_b - dens_a
    moved = float(np.abs(diff).sum() / 2.0)

    # Pearson 相关 (密度场)
    fa, fb = dens_a.ravel(), dens_b.ravel()
    if fa.std() > 0 and fb.std() > 0:
        corr = float(np.corrcoef(fa, fb)[0, 1])
    else:
        corr = 1.0 if np.allclose(fa, fb) else 0.0

    # 峰值格位移
    def _peak(lon, lat, dens):
        idx = int(np.argmax(dens))
        yi, xi = divmod(idx, len(lon))
        return float(lon[xi]), float(lat[yi])

    pa_lon, pa_lat = _peak(lon_a, lat_a, dens_a)
    pb_lon, pb_lat = _peak(lon_b, lat_b, dens_b)
    R = 6371.0
    dlat = np.deg2rad(pb_lat - pa_lat)
    dlon = np.deg2rad(pb_lon - pa_lon)
    hav = (
        np.sin(dlat / 2) ** 2
        + np.cos(np.deg2rad(pa_lat))
        * np.cos(np.deg2rad(pb_lat))
        * np.sin(dlon / 2) ** 2
    )
    top1_shift_km = float(2 * R * np.arcsin(np.sqrt(hav)))

    return {
        "a": a,
        "b": b,
        "lon": np.round(lon_a, 6).tolist(),
        "lat": np.round(lat_a, 6).tolist(),
        "density_a": np.round(dens_a, 8).tolist(),
        "density_b": np.round(dens_b, 8).tolist(),
        "diff": np.round(diff, 8).tolist(),
        "stats": {
            "correlation": round(corr, 4),
            "moved_mass_fraction": round(moved, 4),
            "top1_shift_km": round(top1_shift_km, 2),
            "peak_a": [pa_lon, pa_lat],
            "peak_b": [pb_lon, pb_lat],
        },
    }


@app.get("/api/run/{key}/report", response_class=PlainTextResponse)
async def run_report(key: str):
    d = _run_dir(key)
    p = d / "pollution_report.md"
    if not p.exists():
        raise HTTPException(404, f"运行 {key} 缺少 pollution_report.md")
    return p.read_text("utf-8")


@app.get("/api/run/{key}/briefing")
def run_briefing(key: str):
    """人工机组飞行简报 (mission_plan.json 按需渲染 Markdown, 无缓存).

    模式 3 机组侧文档: 风窗口 + 逐架次航点坐标 + 观测上传步骤.
    若该运行归档了 prior.nc, 简报内的回放命令自动带 --prior (离线回放).
    """
    d = _run_dir(key)
    p = d / "mission_plan.json"
    if not p.exists():
        raise HTTPException(404, f"运行 {key} 缺少 mission_plan.json")
    from flotsam_pipeline.flight_briefing import briefing_from_plan_json

    prior_relpath = ""
    if (d / "prior.nc").exists():
        try:
            prior_relpath = str(d.relative_to(REPO_ROOT) / "prior.nc")
        except ValueError:  # 运行目录不在仓库下 (测试/外部挂载) → 绝对路径
            prior_relpath = str(d / "prior.nc")
    try:
        text = briefing_from_plan_json(p, run_key=key, prior_relpath=prior_relpath)
    except Exception as e:  # noqa: BLE001 - 渲染失败不应 500 裸抛
        raise HTTPException(500, f"飞行简报渲染失败: {e}") from e
    return PlainTextResponse(text, media_type="text/markdown; charset=utf-8")


# ------------------------------------------------------------
# 观测上传 (模式 3 机组侧 Web 入口)
# ------------------------------------------------------------
@app.get("/api/run/{key}/upload-template")
def run_upload_template(key: str):
    """观测上传模板 (flotsam.observations/v1), 预填区域与计划引用."""
    d = _run_dir(key)
    from flotsam_pipeline.observation_io import make_template

    region_name = ""
    manifest = d / "run_manifest.json"
    if manifest.exists():
        try:
            m = json.loads(manifest.read_text("utf-8"))
            region_name = (m.get("region") or {}).get("name", "")
        except Exception:  # noqa: BLE001 - 损坏清单退回空区域名
            pass
    plan_ref = "mission_plan.json" if (d / "mission_plan.json").exists() else ""
    return make_template(region_name=region_name, mission_plan_ref=plan_ref)


@app.post("/api/run/{key}/upload")
async def run_upload(key: str, request: Request):
    """校验并归档机组上传的观测 JSON (不自动回放).

    回放是重计算 (重跑同化/报告/回收), 且会改写根 latest 布局 — 由机组
    在终端显式执行简报里的 replay 命令, 控制台只负责校验 + 落盘.
    成功 → 201 + 摘要 + 回放命令; 校验失败 → 422 + 逐条错误.
    """
    d = _run_dir(key)
    if key == "latest":
        raise HTTPException(409, "latest 是旧布局伪运行, 无法归档上传; 请选择具体运行")
    try:
        body = await request.json()
    except Exception as e:  # noqa: BLE001 - 非法 JSON
        raise HTTPException(422, f"请求体不是合法 JSON: {e}") from e

    from flotsam_pipeline.observation_io import (
        observations_from_dict,
        observations_to_json,
    )

    try:
        obs = observations_from_dict(body)
    except ValueError as e:
        raise HTTPException(422, f"观测校验失败: {e}") from e

    # 归档: runs/<key>/uploaded_obs.json (覆盖旧上传)
    out = d / "uploaded_obs.json"
    observations_to_json(obs, out)

    def _rel(p: Path) -> str:
        try:
            return str(p.relative_to(REPO_ROOT))
        except ValueError:  # 运行目录不在仓库下 (测试/外部挂载) → 绝对路径
            return str(p)

    region_key = key.split("_")[0]
    prior_arg = f"--prior {_rel(d / 'prior.nc')} " if (d / "prior.nc").exists() else ""
    replay_cmd = (
        f"python -m flotsam_pipeline.run_pipeline --region {region_key} "
        f"{prior_arg}--observations {_rel(out)}"
    )
    return {
        "ok": True,
        "n_observations": len(obs),
        "total_count": sum(o.count for o in obs),
        "saved_to": _rel(out),
        "replay_command": replay_cmd,
    }


@app.post("/api/run/{key}/citizen-upload")
async def run_citizen_upload(key: str, request: Request):
    """公民科学目击报告上传 (手机友好轻量入口, W12).

    接收**简化报告格式** (abundance 等级 + 质量自评 + 位置), 经 citizen_io
    适配成 observations/v1 (保守件数映射 + 位置惩罚置信度 + 专用源标识),
    通过 observation_io 统一校验闸门后归档到 citizen_obs.json.
    与无人机 uploaded_obs.json 分开存放, 回放命令指向本文件.
    成功 → 201 + 摘要 + 回放命令; 校验失败 → 422 + 错误.
    """
    d = _run_dir(key)
    if key == "latest":
        raise HTTPException(409, "latest 是旧布局伪运行, 无法归档上传; 请选择具体运行")
    try:
        body = await request.json()
    except Exception as e:  # noqa: BLE001 - 非法 JSON
        raise HTTPException(422, f"请求体不是合法 JSON: {e}") from e

    from flotsam_pipeline.citizen_io import (
        CitizenReport,
        citizen_observations_roundtrip,
        citizen_to_observations,
    )
    from flotsam_pipeline.observation_io import observations_to_json

    reports_raw = body.get("reports", [])
    if not isinstance(reports_raw, list) or not reports_raw:
        raise HTTPException(422, "reports 须为非空列表")

    reports = []
    for i, r in enumerate(reports_raw):
        try:
            reports.append(
                CitizenReport(
                    t=float(r.get("t", 0.0)),
                    lon=float(r["lon"]),
                    lat=float(r["lat"]),
                    abundance=int(r["abundance"]),
                    report_quality=float(r.get("report_quality", 0.5)),
                    location_radius_m=float(r.get("location_radius_m", 0.0)),
                    note=str(r.get("note", "")),
                    reporter_id=str(r.get("reporter_id", "")),
                )
            )
        except (KeyError, TypeError, ValueError) as e:
            raise HTTPException(422, f"报告 #{i} 字段缺失或非法: {e}") from e

    try:
        obs = citizen_to_observations(reports)
        # 经统一契约校验闸门 (与无人机/卫星同一通路)
        obs = citizen_observations_roundtrip(obs, region_name=key.split("_")[0])
    except ValueError as e:
        raise HTTPException(422, f"公民观测校验失败: {e}") from e

    out = d / "citizen_obs.json"
    observations_to_json(obs, out)

    def _rel(p: Path) -> str:
        try:
            return str(p.relative_to(REPO_ROOT))
        except ValueError:
            return str(p)

    region_key = key.split("_")[0]
    prior_arg = f"--prior {_rel(d / 'prior.nc')} " if (d / "prior.nc").exists() else ""
    replay_cmd = (
        f"python -m flotsam_pipeline.run_pipeline --region {region_key} "
        f"{prior_arg}--observations {_rel(out)}"
    )
    return {
        "ok": True,
        "n_reports": len(obs),
        "total_count": sum(o.count for o in obs),
        "saved_to": _rel(out),
        "replay_command": replay_cmd,
    }


@app.get("/api/run/{key}/recovery-template")
def run_recovery_template(key: str):
    """投放实验回收记录上传模板 (flotsam.recovery-records/v1).

    返回空记录列表 + 字段说明, 供执行方按提案 §3.4 口径填写。
    """
    from flotsam_pipeline.recovery_records import SCHEMA

    return {
        "schema": SCHEMA,
        "n_records": 0,
        "records": [],
        "meta": {
            "run_key": key,
            "fields": {
                "object_id": "物体唯一标识",
                "particle_class": "类别 (film/fragment/pellet/macro 或自定义)",
                "release_t": "投放时刻 (unix s)",
                "release_lon": "投放经度 (度)",
                "release_lat": "投放纬度 (度)",
                "recovery_type": "intercepted/beached_collected/lost/other",
                "recovery_t": "回收时刻 (unix s, lost 可空)",
                "recovery_lon": "回收经度 (lost 可空)",
                "recovery_lat": "回收纬度 (lost 可空)",
                "condition": "intact/fragmented/fouled/unknown",
                "mass_g": "回收质量 g (lost 可空)",
                "note": "自由备注",
            },
        },
    }


@app.post("/api/run/{key}/recovery-upload")
async def run_recovery_upload(key: str, request: Request):
    """投放实验回收记录上传 (flotsam.recovery-records/v1).

    校验并归档到 runs/<key>/recovery_records.json; 返回回收率摘要。
    回收记录不参与同化回放 (它是结果数据, 非观测), 故无 replay_command。
    成功 → 200 + 摘要; 校验失败 → 422 + 错误。
    """
    if key == "latest":
        raise HTTPException(
            409, "latest 是旧布局伪运行, 无法归档回收记录; 请选择具体运行"
        )
    d = _run_dir(key)
    try:
        body = await request.json()
    except Exception as e:  # noqa: BLE001 - 非法 JSON
        raise HTTPException(422, f"请求体不是合法 JSON: {e}") from e

    from flotsam_pipeline.recovery_records import (
        SCHEMA,
        RecoveryRecord,
        recovery_rate_by_class,
        records_to_json,
    )

    if not isinstance(body, dict) or body.get("schema") != SCHEMA:
        raise HTTPException(422, f"schema 须为 {SCHEMA}")
    raw = body.get("records", [])
    if not isinstance(raw, list) or not raw:
        raise HTTPException(422, "records 须为非空列表")

    records = []
    for i, r in enumerate(raw):
        try:
            records.append(RecoveryRecord(**r))
        except (TypeError, ValueError) as e:
            raise HTTPException(422, f"回收记录 #{i} 无效: {e}") from e

    out = d / "recovery_records.json"
    records_to_json(records, out, meta=body.get("meta") or {})
    rates = recovery_rate_by_class(records)
    overall = rates["_overall"]

    def _rel(p: Path) -> str:
        try:
            return str(p.relative_to(REPO_ROOT))
        except ValueError:
            return str(p)

    return {
        "ok": True,
        "n_records": len(records),
        "n_recovered": overall["n_recovered"],
        "n_lost": overall["n_lost"],
        "recovery_rate": overall["rate"],
        "by_class": {k: v for k, v in rates.items() if k != "_overall"},
        "saved_to": _rel(out),
    }


@app.post("/api/run/{key}/replay")
def run_replay(key: str):
    """后台离线回放已归档的上传观测 (模式 3 闭环的浏览器入口).

    前提: 该运行已归档 uploaded_obs.json 且 prior.nc 存在 (离线回放对
    产出计划的那个先验做同化). 回放是独立子进程 (不阻塞请求), 状态经
    GET /api/replay-status 轮询. 单任务锁: 同时只允许一个回放.
    """
    d = _run_dir(key)
    if key == "latest":
        raise HTTPException(409, "latest 是旧布局伪运行, 无法回放; 请选择具体运行")
    obs_path = d / "uploaded_obs.json"
    prior_path = d / "prior.nc"
    if not obs_path.exists():
        raise HTTPException(404, f"运行 {key} 尚无归档观测 (先经上传观测)")
    if not prior_path.exists():
        raise HTTPException(
            409, f"运行 {key} 无 prior.nc — 离线回放需要归档先验; 请在终端用在线回放"
        )

    with _JOB_LOCK:
        if _JOB is not None and _poll_job(_JOB)["status"] == "running":
            raise HTTPException(
                409,
                f"已有后台任务进行中 ({_JOB['kind']}: {_JOB['region']}); 请等待完成",
            )
        region_key = key.split("_")[0]
        cmd = [
            sys.executable,
            "-m",
            "flotsam_pipeline.run_pipeline",
            "--region",
            region_key,
            "--prior",
            str(prior_path),
            "--observations",
            str(obs_path),
        ]
        job = _start_job("replay", region_key, cmd, f"replay_{region_key}.log")
    return {
        "ok": True,
        "kind": "replay",
        "status": "running",
        "region": region_key,
        "pid": job["pid"],
        "message": "离线回放已在后台启动 (对归档先验同化上传观测)",
    }


@app.get("/api/replay-status")
def replay_status():
    """回放任务状态 (无任务 → idle). 兼容旧端点; 新代码用 /api/job-status."""
    with _JOB_LOCK:
        if _JOB is None:
            return {"status": "idle"}
        job = _poll_job(_JOB)
        return {
            "status": job["status"],
            "region": job["region"],
            "run_key": job["run_key"],
            "exit_code": job["exit_code"],
            "error": job["error"],
            "elapsed_s": round(time.time() - job["started_at"], 1),
        }


# ------------------------------------------------------------
# 管线运行 (控制台触发完整 predict→survey→locate→recover 闭环)
# ------------------------------------------------------------
@app.post("/api/pipeline-run")
async def pipeline_run(request: Request):
    """后台启动一次完整管线运行 (predict → survey → assimilate → report → recovery).

    请求体 (均可选): {"region": "yangtze", "duration": 48, "drones": 2,
    "rounds": 5}. 区域键必须在注册表内; 数值参数做边界校验. 运行是独立
    子进程 (不阻塞请求), 状态经 GET /api/job-status 轮询. 与回放共享单
    任务槽 (都改写根 latest 布局). 冷启动需拉 HYCOM/ERA5 (网络), 缓存命中
    时秒级完成.
    """
    try:
        body = await request.json()
    except Exception:  # noqa: BLE001 - 空/非法 body → 全默认
        body = {}
    if not isinstance(body, dict):
        raise HTTPException(422, "请求体须为 JSON 对象")

    from flotsam_pipeline.regions import get_region, list_regions

    region_key = body.get("region", "yangtze")
    if region_key not in list_regions():
        raise HTTPException(
            422, f"未知区域 {region_key!r}; 可选: {', '.join(list_regions())}"
        )
    region = get_region(region_key)

    def _num(name: str, lo: float, hi: float, default: float, cast=float):
        v = body.get(name, default)
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise HTTPException(422, f"{name} 须为数字, 实为 {v!r}")
        v = cast(v)
        if not (lo <= v <= hi):
            raise HTTPException(422, f"{name} 超出 [{lo}, {hi}]: {v}")
        return v

    duration = _num("duration", 6.0, 120.0, 48.0)
    drones = _num("drones", 1, 10, 2, int)
    rounds = _num("rounds", 1, 10, 5, int)

    with _JOB_LOCK:
        if _JOB is not None and _poll_job(_JOB)["status"] == "running":
            raise HTTPException(
                409,
                f"已有后台任务进行中 ({_JOB['kind']}: {_JOB['region']}); 请等待完成",
            )
        cmd = [
            sys.executable,
            "-m",
            "flotsam_pipeline.run_pipeline",
            "--region",
            region_key,
            "--duration",
            str(duration),
            "--drones",
            str(drones),
            "--rounds",
            str(rounds),
        ]
        # 离线模式 (一键部署, W19): FLOTSAM_OFFLINE=1 时用合成/气候态强迫,
        # 不拉 HYCOM/ERA5/Open-Meteo. 配合 FLOTSAM_ECCO_NC 指向样例流场.
        if os.environ.get("FLOTSAM_OFFLINE") == "1":
            cmd += [
                "--currents",
                "ecco",
                "--wind",
                "climate",
                "--no-stokes",
                "--no-river-dynamic",
            ]
        job = _start_job("pipeline", region_key, cmd, f"pipeline_{region_key}.log")
    return {
        "ok": True,
        "kind": "pipeline",
        "status": "running",
        "region": region_key,
        "region_name": region.name,
        "pid": job["pid"],
        "params": {"duration": duration, "drones": drones, "rounds": rounds},
        "message": f"管线运行已在后台启动 ({region.name})",
    }


@app.get("/api/job-status")
def job_status():
    """后台任务状态 (回放/管线运行共用; 无任务 → idle)."""
    with _JOB_LOCK:
        if _JOB is None:
            return {"status": "idle"}
        job = _poll_job(_JOB)
        return {
            "kind": job["kind"],
            "status": job["status"],
            "region": job["region"],
            "run_key": job["run_key"],
            "exit_code": job["exit_code"],
            "error": job["error"],
            "elapsed_s": round(time.time() - job["started_at"], 1),
        }


@app.get("/api/run/{key}/report.pdf")
def run_report_pdf(key: str):
    """蓝图风格 PDF 汇报 (按需渲染, 缓存到 run_dir/report.pdf).

    同步函数 → FastAPI 放入线程池执行 (matplotlib 渲染是阻塞的).
    """
    d = _run_dir(key)
    if not (d / "run_manifest.json").exists():
        raise HTTPException(404, f"运行 {key} 缺少 run_manifest.json")
    out = d / "report.pdf"
    if not out.exists():
        from flotsam_pipeline.report_pdf import render_run_pdf

        try:
            render_run_pdf(d, out, run_key=key)
        except Exception as e:  # 渲染失败不应 500 裸抛
            raise HTTPException(500, f"PDF 渲染失败: {e}") from e
    return FileResponse(out, media_type="application/pdf", filename=f"{key}_report.pdf")


# ------------------------------------------------------------
# 静态前端
# ------------------------------------------------------------
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
async def index():
    return FileResponse(
        STATIC_DIR / "index.html",
        headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
    )


@app.get("/citizen")
async def citizen_page():
    """公民科学上报页 (手机友好轻量入口, W12)."""
    return FileResponse(
        STATIC_DIR / "citizen.html",
        headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
    )


if __name__ == "__main__":
    import uvicorn

    # 控制台没有登录, 而且能启动管线子进程、写归档. 默认只听本机;
    # 容器里由 Dockerfile 设 FLOTSAM_HOST=0.0.0.0 (端口映射需要).
    uvicorn.run(app, host=os.environ.get("FLOTSAM_HOST", "127.0.0.1"), port=8300)
