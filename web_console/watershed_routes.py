"""
Flotsam Mission Console — 流域陆—河—湖清扫沙盘路由 (/watershed)
=================================================================

与海洋主控台 (web_console/app.py) 共享 FastAPI 服务与蓝图风格 CSS,
运行产物完全隔离存放在 watershed_output/ (已被 .gitignore 忽略),
对原有海洋控制台与 496 项测试零侵入.
"""

from __future__ import annotations

import json
import re
import shutil
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
WATERSHED_OUTPUT = REPO_ROOT / "watershed_output"

_RUN_LOCK = threading.Lock()
_SAFE_KEY_RE = re.compile(r"^[A-Za-z0-9_.-]+$")

router = APIRouter()


class WatershedRunRequest(BaseModel):
    budget_limit: float = Field(default=6500.0, ge=500.0, le=50000.0)
    peak_precip_mm_h: float = Field(default=34.0, ge=0.0, le=120.0)
    peak_wind_ms: float = Field(default=14.5, ge=1.0, le=30.0)
    seed: int = Field(default=17, ge=0, le=9999)
    inject_contractor_fraud: bool = Field(default=True)
    watershed_source: str = Field(default="taihu_synthetic_36km2")
    use_live_openmeteo: bool = Field(default=False)


class ImportCustomWatershedRequest(BaseModel):
    watershed_id: str = Field(min_length=2, max_length=64)
    name: str = Field(default="自定义导入流域", max_length=120)
    dem_asc: str = Field(min_length=20)
    geojson: dict
    stream_threshold_cells: int = Field(default=18, ge=4, le=500)


class MultiweekRunRequest(BaseModel):
    n_weeks: int = Field(default=4, ge=2, le=8)
    weekly_budget: float = Field(default=4800.0, ge=1000.0, le=30000.0)
    seed: int = Field(default=17, ge=0, le=9999)


class ReplayDetectionsRequest(BaseModel):
    detections: list[dict] = Field(min_length=1)
    budget_limit: float = Field(default=6500.0, ge=500.0, le=50000.0)
    peak_precip_mm_h: float = Field(default=34.0, ge=0.0, le=120.0)
    peak_wind_ms: float = Field(default=14.5, ge=1.0, le=30.0)


def _runs_dir() -> Path:
    return WATERSHED_OUTPUT / "runs"


def _latest_dir() -> Path:
    return WATERSHED_OUTPUT / "sandbox_latest"


def _custom_dir() -> Path:
    return WATERSHED_OUTPUT / "custom_graphs"


def _resolve_run_dir(key: str) -> Path:
    if not _SAFE_KEY_RE.fullmatch(key):
        raise HTTPException(400, f"非法运行键: {key!r}")
    if key == "sandbox_latest":
        d = _latest_dir()
        if (d / "console_bundle.json").is_file():
            return d
        raise HTTPException(404, "尚未生成 sandbox_latest 流域运行")
    d = (_runs_dir() / key).resolve()
    runs_root = _runs_dir().resolve()
    if not d.is_relative_to(runs_root) or not d.is_dir():
        raise HTTPException(404, f"未知流域运行: {key}")
    if not (d / "console_bundle.json").is_file():
        raise HTTPException(404, f"流域运行 {key} 缺少 console_bundle.json")
    return d


def _list_watershed_runs() -> list[dict]:
    runs: list[dict] = []
    rdir = _runs_dir()
    if rdir.is_dir():
        for d in sorted(rdir.iterdir(), reverse=True):
            bundle_path = d / "console_bundle.json"
            if d.is_dir() and bundle_path.is_file():
                try:
                    data = json.loads(bundle_path.read_text("utf-8"))
                    s = data.get("summary") or {}
                    joint = (s.get("strategies") or {}).get("joint_milp_cvrp") or {}
                    runs.append(
                        {
                            "key": d.name,
                            "watershed_id": s.get("watershed_id", d.name),
                            "budget_limit": s.get("budget_limit", 0.0),
                            "river_reduction_pct": joint.get(
                                "river_reduction_pct", 0.0
                            ),
                            "generated_at": (data.get("joint_plan") or {}).get(
                                "generated_at", ""
                            ),
                            "layout": "runs",
                        }
                    )
                except Exception:  # noqa: BLE001 - 损坏运行跳过
                    continue
    runs.sort(key=lambda r: (r["generated_at"], r["key"]), reverse=True)

    latest_bundle = _latest_dir() / "console_bundle.json"
    if latest_bundle.is_file():
        try:
            data = json.loads(latest_bundle.read_text("utf-8"))
            s = data.get("summary") or {}
            joint = (s.get("strategies") or {}).get("joint_milp_cvrp") or {}
            runs.append(
                {
                    "key": "sandbox_latest",
                    "watershed_id": s.get("watershed_id", "sandbox_latest"),
                    "budget_limit": s.get("budget_limit", 0.0),
                    "river_reduction_pct": joint.get("river_reduction_pct", 0.0),
                    "generated_at": (data.get("joint_plan") or {}).get(
                        "generated_at", ""
                    ),
                    "layout": "latest",
                }
            )
        except Exception:  # noqa: BLE001
            pass
    return runs


@router.get("/watershed")
async def watershed_page():
    """流域陆—河—湖清扫沙盘独立控制台."""
    return FileResponse(
        STATIC_DIR / "watershed.html",
        headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
    )


@router.get("/api/watershed/runs")
def watershed_runs():
    from flotsam_watershed.river_calibration import WATERSHED_CATALOG

    return {
        "runs": _list_watershed_runs(),
        "catalog": WATERSHED_CATALOG,
    }


@router.get("/api/watershed/run/{key}")
def watershed_run_detail(key: str):
    d = _resolve_run_dir(key)
    return json.loads((d / "console_bundle.json").read_text("utf-8"))


@router.get("/api/watershed/calibration-check")
def watershed_calibration_check():
    """B 级步-歇示踪等价性校验实时报告 (供控制台科学诚实铭牌消费)."""
    from flotsam_watershed.river_calibration import verify_step_rest_equivalence

    chk = verify_step_rest_equivalence(n_mc_particles=4000, seed=101)
    return {
        "maturity": "B_implementation_verified",
        "method": "16-subreach L2 finite-volume ODE vs independent 4000-particle Bernoulli step-rest MC",
        "reach_length_km": chk.reach_length_km,
        "lambda_per_km": chk.lambda_per_km,
        "eulerian_retained_frac": chk.eulerian_retained_frac,
        "mc_retained_frac": chk.mc_retained_frac,
        "abs_diff": chk.abs_diff,
        "honest_note": "核对的是连续 ODE 与离散步-歇实现等价性 (B级), 真实外场校准需传入实地示踪回收记录",
    }


@router.post("/api/watershed/run")
def watershed_trigger_run(req: WatershedRunRequest):
    """运行新的 48h 暴雨清扫对抗沙盘并原子归档至 watershed_output/runs/<key>/."""
    from flotsam_watershed.contracts import watershed_graph_from_json
    from flotsam_watershed.run_sandbox import run_watershed_sandbox

    custom_wg = None
    ws_source = req.watershed_source
    if ws_source in ("taihu_synthetic_36km2", "linan_township_imported"):
        prefix = (
            "linan_township"
            if ws_source == "linan_township_imported"
            else "taihu_36km2"
        )
    elif ws_source.startswith("custom:"):
        cid = ws_source.split(":", 1)[1]
        if not _SAFE_KEY_RE.fullmatch(cid):
            raise HTTPException(400, f"非法自定义流域标识: {cid!r}")
        croot = _custom_dir().resolve()
        cfile = (croot / f"{cid}.json").resolve()
        if not cfile.is_relative_to(croot) or not cfile.is_file():
            raise HTTPException(404, f"未找到自定义导入流域: {cid}")
        custom_wg = watershed_graph_from_json(cfile)
        prefix = cid
        ws_source = "custom"
    else:
        raise HTTPException(422, f"不支持的 watershed_source: {ws_source!r}")

    with _RUN_LOCK:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_key = f"{prefix}_{ts}_{int(time.time() * 1000) % 1000:03d}"
        staging = WATERSHED_OUTPUT / ".staging" / run_key
        target = _runs_dir() / run_key
        latest = _latest_dir()

        if staging.exists():
            shutil.rmtree(staging)

        res = run_watershed_sandbox(
            budget_limit=req.budget_limit,
            peak_precip_mm_h=req.peak_precip_mm_h,
            peak_wind_ms=req.peak_wind_ms,
            seed=req.seed,
            out_dir=staging,
            inject_contractor_fraud=req.inject_contractor_fraud,
            watershed_source=ws_source,
            use_live_openmeteo=req.use_live_openmeteo,
            custom_watershed=custom_wg,
        )

        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(staging), str(target))

        # 原子替换 sandbox_latest 副本, 防止半成品暴露
        tmp_latest = WATERSHED_OUTPUT / ".staging" / f"latest_{run_key}"
        if tmp_latest.exists():
            shutil.rmtree(tmp_latest)
        shutil.copytree(target, tmp_latest)
        if latest.exists():
            shutil.rmtree(latest)
        shutil.move(str(tmp_latest), str(latest))

    return {
        "ok": True,
        "run_key": run_key,
        "summary": res.to_summary_dict(),
    }


@router.post("/api/watershed/multiweek")
def watershed_multiweek_flywheel(req: MultiweekRunRequest):
    """运行 W 周全自动滚动运营与反弹周期在线学习飞轮."""
    from dataclasses import asdict

    from flotsam_watershed.autonomy_bridge import run_multiweek_autonomy_cycle

    db_file = WATERSHED_OUTPUT / "autonomy_ledger.sqlite"
    db_file.parent.mkdir(parents=True, exist_ok=True)
    if db_file.exists():
        db_file.unlink()

    report = run_multiweek_autonomy_cycle(
        n_weeks=req.n_weeks,
        weekly_budget=req.weekly_budget,
        seed=req.seed,
        db_path=db_file,
    )
    return {"ok": True, **asdict(report)}


@router.get("/api/watershed/run/{key}/report.pdf")
def watershed_run_report_pdf(key: str):
    """生成并返回指定流域运行的蓝图风离线 PDF 汇报."""
    from flotsam_watershed.report_pdf import render_watershed_pdf

    d = _resolve_run_dir(key)
    out = d / "watershed_report.pdf"
    with _RUN_LOCK:
        if not out.is_file():
            render_watershed_pdf(d, out, run_key=key)
    return FileResponse(
        out,
        media_type="application/pdf",
        filename=f"{key}_watershed_report.pdf",
    )


@router.get("/api/watershed/run/{key}/mission-plan.json")
def watershed_run_mission_plan(key: str):
    """导出标准无人机巡检航线契约 (flotsam.mission-plan/v1)."""
    from flotsam_pipeline.plan_io import plan_to_dict
    from flotsam_watershed.autonomy_bridge import export_watershed_mission_plan
    from flotsam_watershed.contracts import watershed_graph_from_json
    from flotsam_watershed.land_prior import (
        build_land_risk_prior,
        rank_survey_cells_eig,
    )

    d = _resolve_run_dir(key)
    wg_path = d / "watershed_graph.json"
    if not wg_path.is_file():
        raise HTTPException(404, f"流域运行 {key} 缺少 watershed_graph.json")
    wg = watershed_graph_from_json(wg_path)
    bundle = json.loads((d / "console_bundle.json").read_text("utf-8"))
    raw_cells = (bundle.get("survey") or {}).get("stage1_cells") or []
    cells = [(int(rc[0]), int(rc[1])) for rc in raw_cells if len(rc) >= 2]
    if not cells:
        pf = build_land_risk_prior(wg)
        cells = [(r, c) for r, c, _ in rank_survey_cells_eig(pf, top_k=60)]

    plan = export_watershed_mission_plan(wg, cells, altitude_mode="high_scan")
    return plan_to_dict(plan, region_name=wg.watershed_id)


@router.post("/api/watershed/run/{key}/replay-detections")
def watershed_replay_detections(key: str, req: ReplayDetectionsRequest):
    """注入外部 3D/视觉识别观测列表并即时运行联合调度求解."""
    from flotsam_watershed.autonomy_bridge import (
        ingest_external_detections,
        run_external_replay_step,
    )
    from flotsam_watershed.contracts import (
        cleanup_plan_to_dict,
        watershed_graph_from_json,
    )
    from flotsam_watershed.synthetic_watershed import build_storm_scenario

    d = _resolve_run_dir(key)
    wg_path = d / "watershed_graph.json"
    if not wg_path.is_file():
        raise HTTPException(404, f"流域运行 {key} 缺少 watershed_graph.json")
    wg = watershed_graph_from_json(wg_path)

    try:
        observations = ingest_external_detections(
            req.detections, watershed_id=wg.watershed_id
        )
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise HTTPException(422, f"外部观测契约校验失败: {exc}") from exc

    storm = build_storm_scenario(
        name=f"replay_{key}",
        peak_precip_mm_h=req.peak_precip_mm_h,
        peak_wind_ms=req.peak_wind_ms,
    )
    _, confirmed, plan = run_external_replay_step(
        wg,
        storm,
        observations,
        budget_limit=req.budget_limit,
    )
    return {
        "ok": True,
        "run_key": key,
        "n_observations": len(observations),
        "n_confirmed": len(confirmed),
        "plan": cleanup_plan_to_dict(plan),
    }


@router.get("/api/watershed/demo-import-fixture")
def watershed_demo_import_fixture():
    """返回标准南方乡镇 ESRI ASCII DEM + GeoJSON 演示样本供交互导入试验."""
    from flotsam_watershed.geo_importer import build_southern_township_geojson_fixture

    asc_text, gj = build_southern_township_geojson_fixture()
    return {
        "watershed_id": "custom_township_demo",
        "name": "自定义乡镇示范小流域",
        "dem_asc": asc_text,
        "geojson": gj,
        "stream_threshold_cells": 22,
    }


@router.get("/api/watershed/custom-graphs")
def watershed_list_custom_graphs():
    """列出已导入持久化缓存的自定义流域拓扑."""
    cdir = _custom_dir()
    items = []
    if cdir.is_dir():
        for fp in sorted(cdir.glob("*.json")):
            try:
                data = json.loads(fp.read_text("utf-8"))
                items.append(
                    {
                        "custom_id": fp.stem,
                        "name": data.get("name", fp.stem),
                        "watershed_source": f"custom:{fp.stem}",
                        "n_reaches": len(data.get("reaches") or []),
                    }
                )
            except Exception:  # noqa: BLE001
                continue
    return {"custom_graphs": items}


@router.post("/api/watershed/import-custom")
def watershed_import_custom(req: ImportCustomWatershedRequest):
    """在线解析用户上传的 ESRI ASCII DEM (.asc) + GeoJSON 并构建可调度流域拓扑."""
    from flotsam_watershed.contracts import watershed_graph_to_json
    from flotsam_watershed.geo_importer import build_watershed_from_geojson

    if not _SAFE_KEY_RE.fullmatch(req.watershed_id):
        raise HTTPException(
            422, f"非法流域标识 (仅允许字母/数字/_/-): {req.watershed_id!r}"
        )

    try:
        wg = build_watershed_from_geojson(
            watershed_id=req.watershed_id,
            name=req.name,
            dem_asc=req.dem_asc,
            geojson=req.geojson,
            stream_threshold_cells=req.stream_threshold_cells,
        )
    except (KeyError, TypeError, ValueError, RuntimeError) as exc:
        raise HTTPException(422, f"DEM/GeoJSON 解析失败: {exc}") from exc

    cdir = _custom_dir()
    cdir.mkdir(parents=True, exist_ok=True)
    out_file = cdir / f"{req.watershed_id}.json"
    watershed_graph_to_json(wg, out_file)

    return {
        "ok": True,
        "custom_id": req.watershed_id,
        "watershed_source": f"custom:{req.watershed_id}",
        "name": wg.name,
        "nlat": wg.nlat,
        "nlon": wg.nlon,
        "n_reaches": len(wg.reaches),
        "n_road_nodes": len(wg.road_nodes),
    }
