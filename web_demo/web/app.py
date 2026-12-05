"""
Ocean Cleanup 风格塑料漂移预测网站 - 后端服务

功能:
- 启动时单例加载 ECCO 海流数据 (一次加载, 持续服务)
- POST /simulate  点击位置入参 → 返回 200 粒子 19 天漂流轨迹 (GeoJSON-like JSON)
- GET  /api/data_info  返回数据集元信息 (时间范围 / 网格分辨率 / 海洋覆盖率)
- GET  /  托管前端静态页面

使用:
    cd web_demo/web
    python -m uvicorn app:app --host 0.0.0.0 --port 8000

依赖见 web_demo/requirements.txt
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import xarray as xr
from pydantic import BaseModel, Field

# 让脚本可以直接 `python app.py` 运行: 把仓库根加入 sys.path, 以便导入
# flotsam_pipeline (内核与风场的唯一权威实现) — 本目录不再持有副本.
import sys

WEB_DIR = Path(__file__).parent
WEB_DEMO_DIR = WEB_DIR.parent
PROJECT_ROOT = WEB_DEMO_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))

from flotsam_pipeline.numpy_advector import CurrentField2D, advect_2d  # noqa: E402
from flotsam_pipeline.wind_climate import climate_wind_u_v  # noqa: E402
from flotsam_pipeline.wind_era5 import make_era5_wind_fn  # noqa: E402

from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

# ============================================================
# 配置
# ============================================================
PROJECT_ROOT = WEB_DIR.parent.parent
CURRENTS_PATH = PROJECT_ROOT / "simulation_output" / "aligned_currents_2d.nc"
STATIC_DIR = WEB_DIR / "static"

# 仿真超参数 (与 web_demo/run_pipeline.py 保持一致)
N_PARTICLES = 500  # 每次释放的粒子数 (实测 200 只花 130ms, 500 够快且热力云平滑)
SPREAD_DEG = 0.4  # 初始散布半径 (度, ~44 km, 视觉上散开 + 概率云效果好)
EDDY_DIFFUSIVITY = 10.0  # m²/s, 涡旋扩散系数
TIMESTEP_SECONDS = 3600.0  # 积分步长: 1 小时
SAVE_EVERY_STEPS = 6  # 每 6 步保存一次 → 6 小时间隔输出
ADVECTION_SCHEME = "taylor2"  # 二阶 Taylor, 修正 Euler 外旋误差
RANDOM_SEED = 42  # 固定 seed, 同一点位结果可复现


# ============================================================
# 全局状态: 启动时加载一次海流场, 持续服务
# ============================================================
class AppState:
    field: Optional[CurrentField2D] = None
    ds_meta: dict = {}
    loaded_at: float = 0.0


STATE = AppState()


def load_currents_once():
    """启动时加载海流场. 只执行一次."""
    if STATE.field is not None:
        return
    t0 = time.time()
    ds = xr.open_dataset(CURRENTS_PATH)
    STATE.field = CurrentField2D(ds)
    elapsed = time.time() - t0

    times = pd.to_datetime(STATE.field.time, unit="s")
    STATE.ds_meta = {
        "time_start": times[0].isoformat(),
        "time_end": times[-1].isoformat(),
        "n_days": round((STATE.field.time[-1] - STATE.field.time[0]) / 86400.0, 1),
        "lat_min": float(STATE.field.lat.min()),
        "lat_max": float(STATE.field.lat.max()),
        "lon_min": float(STATE.field.lon.min()),
        "lon_max": float(STATE.field.lon.max()),
        "grid_res_deg": round(float(STATE.field.lat_spacing), 3),
        "ocean_percent": round(100.0 * float(STATE.field._ocean_mask.mean()), 1),
        "dataset_mb": round(CURRENTS_PATH.stat().st_size / 1024**2, 1),
        "load_seconds": round(elapsed, 2),
        "default_particles": N_PARTICLES,
    }
    STATE.loaded_at = time.time()
    print(f"[init] 海流场加载完成 ({elapsed:.2f}s), 元信息: {STATE.ds_meta}")


# ============================================================
# FastAPI 应用
# ============================================================
app = FastAPI(
    title="Ocean Drift Predictor",
    description="基于 ADVECT (The Ocean Cleanup 开源引擎) 的实时塑料漂移预测",
    version="0.1.0",
)


@app.on_event("startup")
async def startup():
    load_currents_once()


# ------------------------------------------------------------
# 请求 / 响应模型
# ------------------------------------------------------------
class SimulateRequest(BaseModel):
    lat: float = Field(..., ge=-90, le=90, description="释放点纬度")
    lon: float = Field(..., ge=-180, le=180, description="释放点经度")
    n_particles: int = Field(N_PARTICLES, ge=10, le=1000)
    windage: float = Field(
        0.0, ge=0.0, le=0.10, description="风漂系数 (0-10%), 0 = 只受洋流"
    )
    wind_source: str = Field(
        "climate",
        description="风场来源: climate=气候态近似(零依赖) / era5=真实ERA5再分析风(需网络)",
    )
    max_days: Optional[float] = Field(
        None, ge=1, description="最长模拟天数, 默认跑满数据时长"
    )


class SimulateResponse(BaseModel):
    release_point: dict
    sim_config: dict
    times: list[str]
    trajectories: list[dict]  # [{id, lats, lons, beached?}]
    stats: dict
    data_info: dict


# ------------------------------------------------------------
# API 端点
# ------------------------------------------------------------
@app.get("/api/data_info")
async def data_info():
    """返回数据集元信息, 供前端顶栏显示."""
    return STATE.ds_meta


@app.post("/simulate", response_model=SimulateResponse)
async def simulate(req: SimulateRequest):
    """点击位置 → 生成粒子云 → 平流 → 返回轨迹."""
    field = STATE.field
    if field is None:
        raise HTTPException(503, "数据尚未加载完成, 请稍后重试")

    lat, lon = req.lat, req.lon

    # ---- 1. 检查点击点是否在海洋 ----
    if not bool(field.in_ocean_2d(np.array([lon]), np.array([lat]))[0]):
        raise HTTPException(
            status_code=400,
            detail={
                "message": "这里是陆地, 塑料垃圾到不了海里~ 请点击海洋区域",
                "code": "LAND",
            },
        )

    t_start = time.time()

    # ---- 2. 决定仿真时长 ----
    data_span_days = (field.time[-1] - field.time[0]) / 86400.0
    if req.max_days is not None:
        sim_days = min(req.max_days, data_span_days)
    else:
        sim_days = data_span_days
    num_timesteps = int(sim_days * 24)

    # ---- 3. 生成粒子云 source ----
    rng = np.random.default_rng(RANDOM_SEED)
    lats = lat + rng.uniform(-SPREAD_DEG, SPREAD_DEG, req.n_particles)
    lons = lon + rng.uniform(-SPREAD_DEG, SPREAD_DEG, req.n_particles)

    p0 = xr.Dataset(
        {
            "lon": ("p_id", lons.astype(np.float64)),
            "lat": ("p_id", lats.astype(np.float64)),
            "release_date": (
                "p_id",
                np.full(
                    req.n_particles,
                    pd.Timestamp(field.time[0], unit="s").to_datetime64(),
                ),
            ),
        },
        coords={"p_id": np.arange(req.n_particles, dtype=np.int64)},
    )

    # ---- 4. 选择风场 forcing ----
    # climate: 气候态解析近似, 零依赖永不失败
    # era5: Open-Meteo 真实 ERA5 再分析风, 网络失败时降级回 climate
    wind_source = (
        req.wind_source if req.wind_source in ("climate", "era5") else "climate"
    )
    wind_fn = climate_wind_u_v
    wind_fallback = False
    if wind_source == "era5" and req.windage > 0.0:
        sim_end_unix = float(field.time[0]) + num_timesteps * TIMESTEP_SECONDS
        try:
            wind_fn = make_era5_wind_fn(lat, lon, float(field.time[0]), sim_end_unix)
        except Exception as e:  # noqa: BLE001 - 降级回气候态风
            print(f"[warn] ERA5 风场获取失败, 降级为气候态近似: {e}")
            wind_source = "climate"
            wind_fallback = True

    # ---- 5. 跑平流内核 (含风漂) ----
    t_sim = time.time()
    out = advect_2d(
        field=field,
        p0=p0,
        start_time=float(field.time[0]),
        dt=TIMESTEP_SECONDS,
        num_timesteps=num_timesteps,
        save_every=SAVE_EVERY_STEPS,
        advection_scheme=ADVECTION_SCHEME,
        eddy_diffusivity=EDDY_DIFFUSIVITY,
        seed=RANDOM_SEED,
        windage=req.windage,
        wind_uv_fn=wind_fn,
    )
    sim_seconds = time.time() - t_sim

    # ---- 6. 打包输出 ----
    times = [pd.Timestamp(t).isoformat() for t in out.time.values]
    lons_out = out.lon.values  # (n_particles, n_times)
    lats_out = out.lat.values

    trajectories = []
    for i in range(req.n_particles):
        trajectories.append(
            {
                "id": int(out.p_id.values[i]),
                "lats": lats_out[i].tolist(),
                "lons": lons_out[i].tolist(),
            }
        )

    # 终点统计
    final_lats = lats_out[:, -1]
    final_lons = lons_out[:, -1]
    ok_mask = ~np.isnan(final_lats) & ~np.isnan(final_lons)

    def _haversine_km(lat1, lon1, lat2, lon2):
        R = 6371.0
        dlat = np.deg2rad(lat2 - lat1)
        dlon = np.deg2rad(lon2 - lon1)
        a = (
            np.sin(dlat / 2) ** 2
            + np.cos(np.deg2rad(lat1))
            * np.cos(np.deg2rad(lat2))
            * np.sin(dlon / 2) ** 2
        )
        return 2 * R * np.arcsin(np.sqrt(a))

    drift_km = _haversine_km(lat, lon, final_lats[ok_mask], final_lons[ok_mask])
    stats = {
        "n_particles": req.n_particles,
        "n_reached_end": int(ok_mask.sum()),
        "sim_days": float(sim_days),
        "n_output_steps": len(times),
        "avg_drift_km": float(np.mean(drift_km)) if len(drift_km) else 0.0,
        "max_drift_km": float(np.max(drift_km)) if len(drift_km) else 0.0,
        "compute_ms": round(sim_seconds * 1000, 1),
        "total_ms": round((time.time() - t_start) * 1000, 1),
    }

    return SimulateResponse(
        release_point={"lat": lat, "lon": lon},
        sim_config={
            "n_particles": req.n_particles,
            "spread_deg": SPREAD_DEG,
            "eddy_diffusivity": EDDY_DIFFUSIVITY,
            "windage": req.windage,
            "wind_source": wind_source,
            "wind_fallback": wind_fallback,
            "timestep_hours": TIMESTEP_SECONDS / 3600,
            "output_interval_hours": SAVE_EVERY_STEPS * TIMESTEP_SECONDS / 3600,
            "advection_scheme": ADVECTION_SCHEME,
            "seed": RANDOM_SEED,
        },
        times=times,
        trajectories=trajectories,
        stats=stats,
        data_info=STATE.ds_meta,
    )


# ------------------------------------------------------------
# 前端静态托管
# ------------------------------------------------------------
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


# 本地调试: python app.py
if __name__ == "__main__":
    import uvicorn

    load_currents_once()  # uvicorn run 也需要
    uvicorn.run(app, host="0.0.0.0", port=8000)
