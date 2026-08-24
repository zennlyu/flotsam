"""
windage_field_experiment — 真实投放实验 windage 差分拟合 (Wave AE)
==================================================================

闭合 Wave AA 留下的"浮标 ≠ 塑料"缺口 (见 docs/FIELD_EXPERIMENT_PROPOSAL.md
§3.2): 同址同刻布放**参照浮标** (有效 windage≈0, 测 v_current) 与**待标定
物体**, 两者差分即风漂项:

    v_obj − v_drifter ≈ w · v_wind
    ⇒  w ≈ [(v_obj − v_drifter) · v̂_wind] / |v_wind|

差分法**不依赖流场模型的绝对精度** (流场项被参照浮标实时扣除), 是对
"已知风场下物体真实 windage"的直接测量。

本模块提供:
- `fit_windage_differential`: 单物体轨迹 vs 参照浮标轨迹的逐段差分 +
  沿风向投影 + 稳健中位拟合 (逐段 w 的中位, 对离群段稳健)
- `fit_windage_campaign`: 多物体 × 多投放组的批量拟合, 逐类别聚合
  (中位 + 四分位), 输出可直接回填 particle_classes.py 的修正值

输入契约 (实验 GPS 回流, 见提案 §3.3):
- 轨迹为等间隔定位点序列 [(t_unix, lon, lat), ...]; 速度用相邻点
  中心差分 (m/s), 首尾点用单侧差分
- 风场为 fn(lat, lon, t_unix) -> (u_ms, v_ms) (与 advect_2d 的
  wind_uv_fn 同契约), 或逐段常风向量的列表

诚实边界:
- 差分假设参照浮标与物体经历**同一流场** — 要求同址释放且分离距离
  远小于流场相关尺度; 分离过大时差分被流场剪切污染 (模块报告分离距离
  供使用者判断, 不自动剔除)
- 不含 Stokes 漂移项 (与 Wave AA 同口径); 若实验海域 Stokes 显著,
  拟合值会吸收 Stokes 贡献
- GPS 定位噪声进入速度差分; 中位拟合对单点跳变稳健, 但不做轨迹平滑
"""

from __future__ import annotations

import numpy as np

# 地球半径 (m), 与 beaching_validation._haversine_km 同口径
_R_EARTH = 6371.0


def _track_velocities_ms(
    t: np.ndarray, lon: np.ndarray, lat: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """轨迹定位点 → 逐点速度 (m/s, 东向/北向分量).

    相邻点中心差分, 首尾单侧差分; 返回与输入同长的数组。
    位移用等距圆柱近似 (实验尺度 <100km, 误差可忽略)。

    Args:
        t: unix seconds, 严格递增
        lon, lat: 度

    Returns:
        (u_ms, v_ms): 逐点速度分量
    """
    t = np.asarray(t, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    if len(t) < 2:
        raise ValueError(f"轨迹至少需 2 个定位点, 得到 {len(t)}")
    if not np.all(np.diff(t) > 0):
        raise ValueError("t 须严格递增")

    lat_rad = np.deg2rad(lat)
    # 相邻位移 (m)
    dx = (
        np.diff(lon)
        * (np.pi / 180.0)
        * _R_EARTH
        * 1e3
        * np.cos(np.deg2rad((lat[:-1] + lat[1:]) / 2.0))
    )
    dy = np.diff(lat) * (np.pi / 180.0) * _R_EARTH * 1e3
    dt = np.diff(t)

    u_seg = dx / dt
    v_seg = dy / dt
    # 中心差分回填到点: 点 i 的速度取相邻两段均值 (首尾单侧)
    u = np.empty(len(t))
    v = np.empty(len(t))
    if len(u_seg) == 1:
        u[:] = u_seg
        v[:] = v_seg
    else:
        u[0], v[0] = u_seg[0], v_seg[0]
        u[-1], v[-1] = u_seg[-1], v_seg[-1]
        u[1:-1] = 0.5 * (u_seg[:-1] + u_seg[1:])
        v[1:-1] = 0.5 * (v_seg[:-1] + v_seg[1:])
    return u, v


def fit_windage_differential(
    t_obj: np.ndarray,
    lon_obj: np.ndarray,
    lat_obj: np.ndarray,
    t_drifter: np.ndarray,
    lon_drifter: np.ndarray,
    lat_drifter: np.ndarray,
    wind_uv_fn=None,
    wind_uv_segments: np.ndarray | None = None,
) -> dict:
    """单物体 vs 参照浮标的 windage 差分拟合.

    两轨迹须覆盖同一时间窗口; 在**共同时间格点** (物体轨迹时刻, 参照
    轨迹线性插值到该时刻) 上计算速度差分, 投影到风向:

        w_i = [(v_obj − v_drifter) · v̂_wind] / |v_wind|

    返回逐段 w 序列与稳健拟合值 (中位)。

    Args:
        t_obj, lon_obj, lat_obj: 物体轨迹 (unix s, 度)
        t_drifter, lon_drifter, lat_drifter: 参照浮标轨迹 (同)
        wind_uv_fn: fn(lat, lon, t) -> (u_ms, v_ms), 与 advect_2d 同契约;
            在物体轨迹每个时刻调用
        wind_uv_segments: 备选 — (n_seg, 2) 逐段常风向量 (u, v m/s),
            n_seg = len(t_obj) − 1; 与 wind_uv_fn 二选一

    Returns:
        dict:
            windage_fit: float, 逐段 w 的中位 (稳健拟合值)
            windage_segments: np.ndarray, 逐段 w (风弱段已剔除)
            n_segments_used / n_segments_total: 有效段数 (|v_wind|≥0.5 m/s)
            mean_separation_km: 物体-参照浮标平均分离距离 (流场剪切污染指标)
            honest_boundary: str

    Raises:
        ValueError: 轨迹过短 / 时间窗口不重叠 / 风输入缺失或矛盾
    """
    t_obj = np.asarray(t_obj, dtype=np.float64)
    t_dr = np.asarray(t_drifter, dtype=np.float64)
    if len(t_obj) < 2 or len(t_dr) < 2:
        raise ValueError("物体与参照轨迹各至少需 2 个定位点")
    if t_obj[0] < t_dr[0] or t_obj[-1] > t_dr[-1]:
        raise ValueError(
            "物体轨迹时间窗口须落在参照浮标窗口内 "
            f"(obj [{t_obj[0]:.0f},{t_obj[-1]:.0f}] vs "
            f"drifter [{t_dr[0]:.0f},{t_dr[-1]:.0f}])"
        )
    if (wind_uv_fn is None) == (wind_uv_segments is None):
        raise ValueError("wind_uv_fn 与 wind_uv_segments 须且只能提供一个")

    u_obj, v_obj = _track_velocities_ms(t_obj, lon_obj, lat_obj)
    u_dr, v_dr = _track_velocities_ms(t_dr, lon_drifter, lat_drifter)
    # 参照速度插值到物体时刻
    u_dr_i = np.interp(t_obj, t_dr, u_dr)
    v_dr_i = np.interp(t_obj, t_dr, v_dr)

    n_seg = len(t_obj) - 1
    if wind_uv_segments is not None:
        ws = np.asarray(wind_uv_segments, dtype=np.float64)
        if ws.shape != (n_seg, 2):
            raise ValueError(f"wind_uv_segments 形状须为 ({n_seg}, 2), 得到 {ws.shape}")
        wu = ws[:, 0].copy()
        wv = ws[:, 1].copy()
    else:
        wu = np.empty(n_seg)
        wv = np.empty(n_seg)
        for i in range(n_seg):
            tm = 0.5 * (t_obj[i] + t_obj[i + 1])
            lm = 0.5 * (lat_obj[i] + lat_obj[i + 1])
            om = 0.5 * (lon_obj[i] + lon_obj[i + 1])
            wu[i], wv[i] = wind_uv_fn(lm, om, tm)

    # 逐段差分速度 (物体速度取段两端均值, 与风同口径)
    du = 0.5 * (u_obj[:-1] + u_obj[1:]) - (0.5 * (u_dr_i[:-1] + u_dr_i[1:]))
    dv = 0.5 * (v_obj[:-1] + v_obj[1:]) - (0.5 * (v_dr_i[:-1] + v_dr_i[1:]))

    wspd = np.hypot(wu, wv)
    valid = wspd >= 0.5  # 风弱段信噪比过低, 剔除
    w = np.full(n_seg, np.nan)
    if valid.any():
        w[valid] = (du[valid] * wu[valid] + dv[valid] * wv[valid]) / (wspd[valid] ** 2)

    # 平均分离距离 (km) — 流场剪切污染指标
    lon_dr_i = np.interp(t_obj, t_dr, np.asarray(lon_drifter, dtype=np.float64))
    lat_dr_i = np.interp(t_obj, t_dr, np.asarray(lat_drifter, dtype=np.float64))
    sep_km = float(np.mean(_haversine_km(lon_obj, lat_obj, lon_dr_i, lat_dr_i)))

    w_valid = w[valid]
    fit = float(np.median(w_valid)) if len(w_valid) else None
    return {
        "windage_fit": fit,
        "windage_segments": w,
        "n_segments_used": int(valid.sum()),
        "n_segments_total": n_seg,
        "mean_separation_km": sep_km,
        "honest_boundary": (
            "差分假设物体与参照浮标经历同一流场 (同址释放, 分离远小于"
            "流场相关尺度); 不含 Stokes 漂移; 逐段 w 中位拟合对离群段稳健; "
            "风弱段 (|v_wind|<0.5 m/s) 已剔除; GPS 噪声进入速度差分"
        ),
    }


def _haversine_km(lon1, lat1, lon2, lat2) -> np.ndarray:
    """大圆距离 (km), 与 beaching_validation 同口径 (R=6371)."""
    lon1, lat1, lon2, lat2 = map(np.deg2rad, (lon1, lat1, lon2, lat2))
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * _R_EARTH * 1e3 * np.arcsin(np.sqrt(np.clip(a, 0, 1))) / 1e3


def fit_windage_campaign(
    tracks: list[dict],
    wind_uv_fn=None,
) -> dict:
    """多物体 × 多投放组的批量 windage 拟合 + 逐类别聚合.

    Args:
        tracks: 每项一条物体轨迹记录:
            {
              "object_id": str, "class": str (如 "film"/"macro"),
              "group": str|int (投放组),
              "t": [...], "lon": [...], "lat": [...],
              "drifter_t": [...], "drifter_lon": [...], "drifter_lat": [...],
              "wind_uv_segments": 可选 (该组逐段常风, 覆盖 wind_uv_fn)
            }
        wind_uv_fn: 全局风场函数 (无逐段风时使用)

    Returns:
        dict:
            per_object: {object_id: fit_windage_differential 结果}
            by_class: {class: {median, q25, q75, n_objects, fits}}
            global_median: float | None
            honest_boundary: str
    """
    per_object: dict[str, dict] = {}
    for tr in tracks:
        res = fit_windage_differential(
            tr["t"],
            tr["lon"],
            tr["lat"],
            tr["drifter_t"],
            tr["drifter_lon"],
            tr["drifter_lat"],
            wind_uv_fn=wind_uv_fn if "wind_uv_segments" not in tr else None,
            wind_uv_segments=tr.get("wind_uv_segments"),
        )
        per_object[str(tr["object_id"])] = {
            **res,
            "class": tr.get("class", "unknown"),
            "group": tr.get("group", ""),
        }

    by_class: dict[str, dict] = {}
    all_fits = []
    for cls in sorted({r["class"] for r in per_object.values()}):
        fits = [
            r["windage_fit"]
            for r in per_object.values()
            if r["class"] == cls and r["windage_fit"] is not None
        ]
        all_fits.extend(fits)
        if fits:
            arr = np.array(fits)
            by_class[cls] = {
                "median": float(np.median(arr)),
                "q25": float(np.percentile(arr, 25)),
                "q75": float(np.percentile(arr, 75)),
                "n_objects": len(fits),
                "fits": fits,
            }
        else:
            by_class[cls] = {
                "median": None,
                "q25": None,
                "q75": None,
                "n_objects": 0,
                "fits": [],
            }

    return {
        "per_object": per_object,
        "by_class": by_class,
        "global_median": float(np.median(all_fits)) if all_fits else None,
        "honest_boundary": (
            "逐类别统计基于各物体独立差分拟合; 样本量 <5/类时四分位区间"
            "仅供参考 (提案 §3.2 要求每类 ≥5 件 × ≥3 风况窗口); "
            "实测值回填 particle_classes.py 前须先过测试与 Evidence 记录"
        ),
    }
