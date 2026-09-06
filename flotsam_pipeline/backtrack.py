"""
④ backtrack — 反向平流溯源 (W4)
================================

从观测点 (发现塑料的位置) 沿流场**反向积分**, 反推来源概率分布:
"这片海滩/海域的塑料最可能来自哪条河?"

数值方法 — 反向中点法 (二阶精度):
    k1 = v(x_n, t_n)
    x_mid = x_n − k1·Δt/2,  t_mid = t_n − Δt/2
    k2 = v(x_mid, t_mid)
    x_{n−1} = x_n − k2·Δt
与正向 Taylor2 同为二阶, 均匀/线性场中往返精确.

速度项: 洋流 + windage·风 + Stokes 漂移, 全部在当前位置/当前时刻求值后
取负位移 (反向追踪求解 dx/dt = v 的初值问题反向积分).

诚实边界 (重要):
1. **扩散项不可逆** — eddy 扩散是熵增过程, 反向积分无法恢复随机游走
   路径. 本模块 backtrack 恒用零扩散, 因此只追溯**平流主导**的部分;
   对扩散主导的小尺度散布, 溯源结果偏窄, 应结合正向集合 (W3) 的
   离散度给出来源区而非来源点.
2. 速度场误差随反向积分时长累积; 与正向预报相同, 可靠窗口 24–48h
   (见 lead-time study), 更长时长的溯源应降为"方向性参考".
3. 边界处理复用正向的 no-beaching 逻辑 (负位移版本): 粒子不会"翻越"
   陆地, 但真实的搁浅-再悬浮历史无法反演.

源归因: 回溯终点与注册释放源做空间匹配 (最近源 + 半径阈值),
输出逐源归因百分比 + 未归因份额 (不强行把每个粒子塞给某个源).
"""

from __future__ import annotations

from dataclasses import dataclass, field as dc_field

import numpy as np

from .numpy_advector import (  # noqa: E402
    CurrentField2D,
    constrain_longitude,
    meters_to_degrees_lat,
    meters_to_degrees_lon,
)

from .models import DistributionField, ReleaseSource  # noqa: E402


def backtrack_2d(
    field: CurrentField2D,
    lons: np.ndarray,
    lats: np.ndarray,
    t_end: float,
    duration_h: float,
    dt_s: float = 1800.0,
    windage: float = 0.0,
    wind_uv_fn=None,
    stokes_uv_fn=None,
) -> tuple[np.ndarray, np.ndarray]:
    """从 (lons, lats)@t_end 反向积分 duration_h 小时.

    Args:
        field: 海流场 (覆盖 [t_end − duration, t_end] 时段)
        lons, lats: 观测点坐标 (度)
        t_end: 观测时刻 (unix seconds)
        duration_h: 回溯时长 (小时)
        dt_s: 步长 (秒)
        windage, wind_uv_fn, stokes_uv_fn: 与正向 advect_2d 同语义

    Returns:
        (back_lons, back_lats): 回溯终点. 上岸粒子按 no-beaching 负位移
        逻辑处理 (与正向一致). 无扩散项 (不可逆, 见模块诚实边界).
    """
    x = np.asarray(lons, dtype=np.float64).copy()
    y = np.asarray(lats, dtype=np.float64).copy()
    n = len(x)
    t = np.full(n, t_end, dtype=np.float64)
    n_steps = int(round(duration_h * 3600 / dt_s))
    if n_steps <= 0:
        return x, y

    def velocity(px, py, pt):
        U, V = field.sample_uv(px, py, pt)  # 已 zero_nans
        if windage > 0.0 and wind_uv_fn is not None:
            wu, wv = wind_uv_fn(py, px, pt)
            U = U + windage * np.asarray(wu)
            V = V + windage * np.asarray(wv)
        if stokes_uv_fn is not None:
            su, sv = stokes_uv_fn(py, px, pt)
            U = U + np.asarray(su)
            V = V + np.asarray(sv)
        return U, V

    for _ in range(n_steps):
        ok = ~np.isnan(x) & ~np.isnan(y)
        if not np.any(ok):
            break
        idx = np.where(ok)[0]
        xi, yi, ti = x[idx], y[idx], t[idx]

        # 反向中点法 (二阶)
        U1, V1 = velocity(xi, yi, ti)
        dx1_m, dy1_m = -U1 * dt_s, -V1 * dt_s
        x_mid = constrain_longitude(xi + meters_to_degrees_lon(dx1_m / 2, yi))
        y_mid = np.clip(yi + meters_to_degrees_lat(dy1_m / 2, yi), -90, 90)
        U2, V2 = velocity(x_mid, y_mid, ti - dt_s / 2)
        dx_m, dy_m = -U2 * dt_s, -V2 * dt_s

        # 负位移的 no-beaching 边界 (复用正向逻辑: 完整位移→单轴降级→原地)
        new_x = constrain_longitude(xi + meters_to_degrees_lon(dx_m, yi))
        new_y = yi + meters_to_degrees_lat(dy_m, yi)
        in_sea = field.in_ocean_2d(new_x, new_y)
        if not np.all(in_sea):
            beach = ~in_sea
            only_x_x = new_x
            only_x_ok = field.in_ocean_2d(only_x_x, yi)
            only_y_y = new_y
            only_y_ok = field.in_ocean_2d(xi, only_y_y)
            use_x = beach & only_x_ok & ~only_y_ok
            use_y = beach & only_y_ok & ~only_x_ok
            both = beach & only_x_ok & only_y_ok
            pick_x = both & (np.abs(dx_m) > np.abs(dy_m))
            new_x[use_x | pick_x] = only_x_x[use_x | pick_x]
            new_y[use_x | pick_x] = yi[use_x | pick_x]
            new_y[use_y | (both & ~pick_x)] = only_y_y[use_y | (both & ~pick_x)]
            new_x[use_y | (both & ~pick_x)] = xi[use_y | (both & ~pick_x)]
            stuck = beach & ~only_x_ok & ~only_y_ok
            new_x[stuck] = xi[stuck]
            new_y[stuck] = yi[stuck]

        x[idx] = new_x
        y[idx] = new_y
        t = t - dt_s

    return x, y


@dataclass
class BacktrackTrajectory:
    """反向平流时序轨迹 (溯源锥的平流骨架).

    lons/lats: (n_points, n_steps+1) — 每点从观测时刻 (列 0) 起逐步回溯;
    times: (n_steps+1,) 严格递减 — 列 k 对应 t_end − k·dt_s.
    诚实边界: 无扩散项 (不可逆), 锥是"平流主导路径", 不是完整不确定度锥;
    应结合正向集合离散度解读 (见模块 docstring 边界 1).
    """

    lons: np.ndarray
    lats: np.ndarray
    times: np.ndarray


def backtrack_2d_trajectory(
    field: CurrentField2D,
    lons: np.ndarray,
    lats: np.ndarray,
    t_end: float,
    duration_h: float,
    dt_s: float = 1800.0,
    windage: float = 0.0,
    wind_uv_fn=None,
    stokes_uv_fn=None,
) -> BacktrackTrajectory:
    """backtrack_2d 的时序版: 额外返回逐步位置 (溯源锥).

    与 backtrack_2d 同物理 (反向中点法) / 同边界 (no-beaching 负位移) /
    同参数语义; 终点必须与 backtrack_2d **逐位一致** (同一循环, 只是存下
    历史). 消费方: ais_intersect (CA2) — 把锥时序与 AIS 船迹做时空相交.

    Returns:
        BacktrackTrajectory: lons/lats (n_points, n_steps+1), times
        (n_steps+1,) 递减; n_steps = round(duration_h·3600/dt_s) ≤ 0 时
        只含起点一列.
    """
    x = np.asarray(lons, dtype=np.float64).copy()
    y = np.asarray(lats, dtype=np.float64).copy()
    n = len(x)
    n_steps = int(round(duration_h * 3600 / dt_s))
    hist_x = np.empty((n, n_steps + 1), dtype=np.float64)
    hist_y = np.empty((n, n_steps + 1), dtype=np.float64)
    times = t_end - dt_s * np.arange(n_steps + 1, dtype=np.float64)
    t = np.full(n, t_end, dtype=np.float64)

    def velocity(px, py, pt):
        U, V = field.sample_uv(px, py, pt)
        if windage > 0.0 and wind_uv_fn is not None:
            wu, wv = wind_uv_fn(py, px, pt)
            U = U + windage * np.asarray(wu)
            V = V + windage * np.asarray(wv)
        if stokes_uv_fn is not None:
            su, sv = stokes_uv_fn(py, px, pt)
            U = U + np.asarray(su)
            V = V + np.asarray(sv)
        return U, V

    hist_x[:, 0] = x
    hist_y[:, 0] = y
    for step in range(1, n_steps + 1):
        ok = ~np.isnan(x) & ~np.isnan(y)
        if not np.any(ok):
            hist_x[:, step] = x
            hist_y[:, step] = y
            continue
        idx = np.where(ok)[0]
        xi, yi, ti = x[idx], y[idx], t[idx]

        # 反向中点法 (二阶) — 与 backtrack_2d 逐步一致
        U1, V1 = velocity(xi, yi, ti)
        dx1_m, dy1_m = -U1 * dt_s, -V1 * dt_s
        x_mid = constrain_longitude(xi + meters_to_degrees_lon(dx1_m / 2, yi))
        y_mid = np.clip(yi + meters_to_degrees_lat(dy1_m / 2, yi), -90, 90)
        U2, V2 = velocity(x_mid, y_mid, ti - dt_s / 2)
        dx_m, dy_m = -U2 * dt_s, -V2 * dt_s

        new_x = constrain_longitude(xi + meters_to_degrees_lon(dx_m, yi))
        new_y = yi + meters_to_degrees_lat(dy_m, yi)
        in_sea = field.in_ocean_2d(new_x, new_y)
        if not np.all(in_sea):
            beach = ~in_sea
            only_x_x = new_x
            only_x_ok = field.in_ocean_2d(only_x_x, yi)
            only_y_y = new_y
            only_y_ok = field.in_ocean_2d(xi, only_y_y)
            use_x = beach & only_x_ok & ~only_y_ok
            use_y = beach & only_y_ok & ~only_x_ok
            both = beach & only_x_ok & only_y_ok
            pick_x = both & (np.abs(dx_m) > np.abs(dy_m))
            new_x[use_x | pick_x] = only_x_x[use_x | pick_x]
            new_y[use_x | pick_x] = yi[use_x | pick_x]
            new_y[use_y | (both & ~pick_x)] = only_y_y[use_y | (both & ~pick_x)]
            new_x[use_y | (both & ~pick_x)] = xi[use_y | (both & ~pick_x)]
            stuck = beach & ~only_x_ok & ~only_y_ok
            new_x[stuck] = xi[stuck]
            new_y[stuck] = yi[stuck]

        x[idx] = new_x
        y[idx] = new_y
        t = t - dt_s
        hist_x[:, step] = x
        hist_y[:, step] = y

    return BacktrackTrajectory(lons=hist_x, lats=hist_y, times=times)


@dataclass
class SourceAttribution:
    """溯源归因结果.

    Attributes:
        source_labels: 逐源名称 (与 sources 顺序一致)
        fractions: 逐源归因份额 (回溯终点落在该源 radius_km 内的粒子比例)
        unattributed: 未归因份额 (所有源都够不着)
        radius_km: 归因半径
        n_points: 回溯点数
        back_lons, back_lats: 回溯终点 (供可视化)
    """

    source_labels: list[str] = dc_field(default_factory=list)
    fractions: list[float] = dc_field(default_factory=list)
    unattributed: float = 1.0
    radius_km: float = 50.0
    n_points: int = 0
    back_lons: np.ndarray | None = None
    back_lats: np.ndarray | None = None

    @property
    def dominant_source(self) -> str | None:
        """份额最大的源 (全部未归因时 None)."""
        if not self.fractions or max(self.fractions) <= 0:
            return None
        return self.source_labels[int(np.argmax(self.fractions))]


def _haversine_km(lon1, lat1, lon2, lat2):
    r = 6371.0
    lon1, lat1, lon2, lat2 = map(np.deg2rad, (lon1, lat1, lon2, lat2))
    dlon, dlat = lon2 - lon1, lat2 - lat1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def attribute_sources(
    back_lons: np.ndarray,
    back_lats: np.ndarray,
    sources: list[ReleaseSource],
    radius_km: float = 50.0,
    weights: np.ndarray | None = None,
) -> SourceAttribution:
    """回溯终点 → 逐源归因份额.

    每个回溯点归给 radius_km 内的**最近**源; 够不着任何源 → 未归因
    (诚实: 不强行分配).

    Args:
        weights: 每个回溯点的权重 (如后验密度质量), 形状须与 back_lons 一致.
            None = 等权 (每点 1.0, 与历史行为逐位一致); 给定时份额 =
            归因权重 / 总权重 (质量加权, 物理上对应"污染质量份额", BQ).
    """
    blon = np.asarray(back_lons, dtype=np.float64)
    blat = np.asarray(back_lats, dtype=np.float64)
    if weights is not None:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != blon.shape:
            raise ValueError(
                f"weights 形状 {w.shape} 须与 back_lons {blon.shape} 一致"
            )
    else:
        w = np.ones(blon.shape, dtype=np.float64)

    ok = ~np.isnan(blon) & ~np.isnan(blat)
    n = int(ok.sum())
    if n == 0 or not sources:
        return SourceAttribution(
            source_labels=[s.label for s in sources],
            fractions=[0.0] * len(sources),
            unattributed=1.0 if n > 0 else 0.0,
            radius_km=radius_km,
            n_points=n,
            back_lons=blon,
            back_lats=blat,
        )

    blon_ok, blat_ok, w_ok = blon[ok], blat[ok], w[ok]
    total_w = float(w_ok.sum())
    if total_w <= 0:
        # 全零权重 → 无法归一化, 如实记为未归因 (避免除零)
        return SourceAttribution(
            source_labels=[s.label for s in sources],
            fractions=[0.0] * len(sources),
            unattributed=1.0,
            radius_km=radius_km,
            n_points=n,
            back_lons=blon,
            back_lats=blat,
        )

    dists = np.stack(
        [_haversine_km(blon_ok, blat_ok, s.lon, s.lat) for s in sources],
        axis=1,
    )  # (n, n_sources)
    nearest = dists.argmin(axis=1)
    nearest_d = dists[np.arange(n), nearest]

    attr_w = np.zeros(len(sources))
    for j in range(len(sources)):
        attr_w[j] = float(w_ok[(nearest == j) & (nearest_d <= radius_km)].sum())

    return SourceAttribution(
        source_labels=[s.label for s in sources],
        fractions=(attr_w / total_w).tolist(),
        unattributed=float(1.0 - attr_w.sum() / total_w),
        radius_km=radius_km,
        n_points=n,
        back_lons=blon,
        back_lats=blat,
    )


def backtrack_and_attribute(
    field: CurrentField2D,
    obs_lons: np.ndarray,
    obs_lats: np.ndarray,
    t_end: float,
    sources: list[ReleaseSource],
    duration_h: float = 48.0,
    radius_km: float = 50.0,
    **kwargs,
) -> SourceAttribution:
    """一站式: 反向积分 + 源归因. kwargs 透传 backtrack_2d."""
    blon, blat = backtrack_2d(field, obs_lons, obs_lats, t_end, duration_h, **kwargs)
    return attribute_sources(blon, blat, sources, radius_km=radius_km)


def attribute_confirmed_plume(
    dist: DistributionField,
    field: CurrentField2D,
    sources: list[ReleaseSource],
    t_end: float,
    duration_h: float,
    conf_threshold: float = 0.7,
    radius_km: float = 25.0,
    windage: float = 0.02,
    wind_uv_fn=None,
    stokes_uv_fn=None,
    dt_s: float = 1800.0,
) -> SourceAttribution | None:
    """BQ 一站式溯源: 已确认污染分布 → 反向平流逆推 → 质量加权源归因.

    从同化后验分布场取 confidence ≥ conf_threshold 且 density > 0 的格
    (即 agentic 闭环"已定位并确认"的污染), 沿流场反向积分 duration_h
    (应等于释放→t_end 的正向预测窗口时长), 再对注册源清单做**质量加权**
    归因 (权重 = 后验密度, 物理上对应"污染质量来自哪个源").

    物理一致性: windage / wind_uv_fn 必须与正向预测同口径 (孪生先验用
    windage=0.02 + 气候态风), 否则回溯回不到源. 预验证 (错位源孪生
    Δ≈36km, p_fa=0.05): 真羽流确认格反推到真源中位 ≈18km, 13/18 落在
    25km 内 — 反向逆推能定位真实释放位置.

    诚实边界 (同模块 docstring): 无扩散项 (不可逆), 可靠窗口 24-48h;
    多源场景各格归各自最近源 (不强推单一主导源). radius_km 默认 25km
    匹配反向积分不确定度 (~10-25km); 取值过大会把错位源误并入清单
    (预验证: 50km 会把偏移 36km 的真源拉进名义清单 → 误归因).

    Args:
        dist: 同化后验分布场 (density 归一化 sum==1)
        field: 海流场 (须覆盖 [t_end − duration_h, t_end])
        sources: 注册释放源清单 (生产 = regions.get_region(...).sources)
        t_end: 观测/决策时刻 (unix seconds)
        duration_h: 回溯时长 (小时), 应等于正向预测窗口
        conf_threshold: 确认格置信度阈值 (与回收层同口径, 默认 0.7)
        radius_km: 归因半径 (默认 25km, 见诚实边界)
        windage, wind_uv_fn, stokes_uv_fn, dt_s: 透传 backtrack_2d

    Returns:
        SourceAttribution (质量加权 fractions + unattributed + 回溯终点);
        无确认格时 None.
    """
    confirmed = (dist.confidence >= conf_threshold) & (dist.density > 0)
    ys, xs = np.where(confirmed)
    if len(ys) == 0:
        return None
    clons = dist.lon[xs]
    clats = dist.lat[ys]
    weights = dist.density[ys, xs]
    blon, blat = backtrack_2d(
        field,
        clons,
        clats,
        t_end,
        duration_h,
        dt_s=dt_s,
        windage=windage,
        wind_uv_fn=wind_uv_fn,
        stokes_uv_fn=stokes_uv_fn,
    )
    return attribute_sources(
        blon, blat, sources, radius_km=radius_km, weights=weights
    )


SOURCE_ATTRIBUTION_SCHEMA = "flotsam.source-attribution/v1"


def attribution_to_dict(
    attr: SourceAttribution | None,
    *,
    duration_h: float | None = None,
    t_end: float | None = None,
    transport: str | None = None,
) -> dict | None:
    """SourceAttribution → 可 JSON 序列化 dict (schema flotsam.source-attribution/v1).

    生产产物 (source_attribution.json) 与报告的统一序列化契约. attr 为 None
    (无确认格) 时返回 None, 由调用方决定是否落盘/如实记录.

    Args:
        duration_h / t_end / transport: 可选上下文 (回溯时长/观测时刻/输运物理
            口径), 给定则一并记录, 便于事后审计"按什么口径溯的源".
    """
    if attr is None:
        return None
    d = {
        "schema": SOURCE_ATTRIBUTION_SCHEMA,
        "source_labels": list(attr.source_labels),
        "fractions": [float(f) for f in attr.fractions],
        "unattributed": float(attr.unattributed),
        "dominant_source": attr.dominant_source,
        "radius_km": float(attr.radius_km),
        "n_backtracked_cells": int(attr.n_points),
    }
    if duration_h is not None:
        d["duration_h"] = float(duration_h)
    if t_end is not None:
        d["t_end"] = float(t_end)
    if transport is not None:
        d["transport"] = transport
    return d


def attribution_from_dict(d: dict | None) -> SourceAttribution | None:
    """dict (schema flotsam.source-attribution/v1) → SourceAttribution.

    CA8 读回器: 严格校验 (与本仓库既有 *_from_dict 同款纪律) — 未知
    schema / 未知版本 / 缺关键字段 / 分母异常 → ValueError, 不猜测.
    None 透传 (与 attribution_to_dict 对称).
    """
    if d is None:
        return None
    schema = d.get("schema", "")
    if not schema.startswith("flotsam.source-attribution/"):
        raise ValueError(f"未知的源归因 schema: {schema!r}")
    version = schema.split("/", 1)[1]
    if version != "v1":
        raise ValueError(
            f"不支持的源归因 schema 版本: {version} (本模块支持 v1)"
        )
    try:
        labels = [str(x) for x in d["source_labels"]]
        fractions = [float(x) for x in d["fractions"]]
        unattributed = float(d["unattributed"])
        radius_km = float(d["radius_km"])
        n_points = int(d["n_backtracked_cells"])
    except KeyError as e:
        raise ValueError(f"源归因载荷缺关键字段 {e}") from e
    if len(labels) != len(fractions):
        raise ValueError(
            f"source_labels({len(labels)}) 与 fractions({len(fractions)}) 长度不一致"
        )
    if abs(sum(fractions) + unattributed - 1.0) > 1e-6:
        raise ValueError(
            f"fractions+unattributed={sum(fractions) + unattributed:.6f} 应归一为 1"
        )
    return SourceAttribution(
        source_labels=labels,
        fractions=fractions,
        unattributed=unattributed,
        radius_km=radius_km,
        n_points=n_points,
        back_lons=None,
        back_lats=None,
    )


# ============================================================
# CLI demo — 往返自洽 + 长江口溯源演示
# ============================================================
def _demo() -> int:
    """合成场往返验证 + 真实 HYCOM 缓存的长江口溯源演示.

    运行: python -m flotsam_pipeline.backtrack
    """
    import pandas as pd
    import xarray as xr

    print("Flotsam 反向溯源 demo")
    print("=" * 60)

    # ---- Part 1: 合成均匀流场往返自洽 ----
    lon = np.linspace(120, 125, 51)
    lat = np.linspace(29, 34, 51)
    U = np.full((len(lat), len(lon)), 0.3)
    V = np.full_like(U, 0.1)
    times = pd.date_range("2000-01-01", periods=5, freq="D").values
    ds = xr.Dataset(
        {
            "U": (["lat", "lon", "time"], np.repeat(U[:, :, None], 5, axis=2)),
            "V": (["lat", "lon", "time"], np.repeat(V[:, :, None], 5, axis=2)),
        },
        coords={"lon": lon, "lat": lat, "time": times},
    )
    field = CurrentField2D(ds)
    t0 = float(field.time[0])

    src = ReleaseSource(lon=122.0, lat=31.0, n_particles=1, label="源")
    # 正向: 从源漂 48h (纯平流, 无扩散 → 确定性终点)
    from .numpy_advector import advect_2d

    p0 = xr.Dataset(
        {
            "lon": ("p_id", np.array([src.lon])),
            "lat": ("p_id", np.array([src.lat])),
            "release_date": (
                "p_id",
                np.array(
                    [pd.Timestamp(t0, unit="s").to_datetime64()], dtype="datetime64[s]"
                ),
            ),
        },
        coords={"p_id": np.arange(1)},
    )
    fwd = advect_2d(field, p0, t0, dt=1800.0, num_timesteps=96, save_every=96)
    end_lon = float(fwd.lon.values[0, -1])
    end_lat = float(fwd.lat.values[0, -1])
    # 反向: 从终点回溯 48h
    blon, blat = backtrack_2d(
        field, np.array([end_lon]), np.array([end_lat]), t0 + 48 * 3600, duration_h=48.0
    )
    sep = float(_haversine_km(blon[0], blat[0], src.lon, src.lat))
    print(f"[往返自洽] 均匀流场 正向48h → 反向48h: 回收误差 {sep * 1000:.1f} m")

    # ---- Part 2: 多观测点源归因 ----
    # 在正向终点附近撒 20 个观测点, 回溯后应全部归因到源
    rng = np.random.default_rng(7)
    obs_lon = end_lon + rng.uniform(-0.05, 0.05, 20)
    obs_lat = end_lat + rng.uniform(-0.05, 0.05, 20)
    attr = backtrack_and_attribute(
        field,
        obs_lon,
        obs_lat,
        t0 + 48 * 3600,
        [src],
        duration_h=48.0,
        radius_km=50.0,
    )
    print(
        f"[源归因] 20 个观测点回溯: {attr.source_labels[0]} "
        f"归因 {attr.fractions[0]:.0%}, 未归因 {attr.unattributed:.0%}"
    )
    print("=" * 60)
    print("诚实边界: 反向积分无扩散项 (不可逆); 溯源可靠窗口同正向 24-48h")
    return 0


if __name__ == "__main__":
    raise SystemExit(_demo())
