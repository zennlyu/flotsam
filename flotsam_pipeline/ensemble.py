"""
③ ensemble — 集合预报与概率验证 (W3)
=====================================

把单粒子确定性预报升级为**扰动物理集合**: N 个成员各自用扰动后的
物理参数 (windage / eddy 扩散 / 释放散布种子) 跑一遍概率场构建,
成员间离散度 = 预报不确定性的显式量化.

扰动设计 (文献依据: 集合预报参数不确定性惯例, Leith 1974 思想):
- windage: 基础值 × U(0.5, 1.5) — 漂浮物形状/吃水未知导致的风漂系数范围
  (1–5% 文献区间的中段; 基础值为 0 时不扰动)
- eddy_diffusivity: 基础值 × U(0.5, 2.0) — 亚网格扩散参数化不确定性
- seed: 逐成员偏移 — 释放位置散布与随机游走路径的采样不确定性

退化性质 (测试保证): n_members=1 且零扰动 → 与确定性
build_probability_field 输出 bit-identical.

概率评分 (proper scoring rules):
- **CRPS** (连续排序概率评分, 离散分布形式):
  CRPS = E|X−y| − ½E|X−X'|, X,X'~预报分布, y=观测.
  网格实现: Σᵢ pᵢ·d(i,y) − ½Σᵢⱼ pᵢpⱼ·d(i,j), d = haversine.
  越小越好; 点质量恰在观测处 = 0.
- **可信区覆盖率** (reliability 的离散版): 取概率降序累加至质量 ≥ level
  的最小格集, 观测落在其中 = 命中. 大量样本上经验覆盖率 ≈ level 即可靠.

诚实边界:
- 扰动只覆盖参数不确定性, 不含洋流场本身误差 (HYCOM 分析误差) 与
  模型结构误差 (缺失过程). 集合离散度是**下界**而非全量不确定性.
- 孪生实验的"真值"与预报同内核, 只测参数扰动能否覆盖采样噪声,
  不测对真实海洋的技巧 (那需要真实浮标, 见 external_validation).
"""

from __future__ import annotations

from .geo import haversine_km as _haversine_km

from dataclasses import dataclass, field as dc_field

import numpy as np
import xarray as xr

from .numpy_advector import CurrentField2D  # noqa: E402

from .models import ProbabilityField, ReleaseSource  # noqa: E402
from .probability_field import build_probability_field  # noqa: E402


@dataclass
class EnsembleConfig:
    """集合扰动配置.

    Attributes:
        n_members: 成员数 (≥1; 1 = 退化为确定性)
        windage_rel_spread: windage 相对扰动半宽 (U(1−x, 1+x));
            0 = 不扰动
        diffusivity_rel_spread: eddy 扩散相对扰动半宽 (U(1−x, 1+x));
            0 = 不扰动. 取 x=0.5 得 U(0.5, 1.5)× 基础值
        seed: 集合种子 (成员种子 = seed + i×7919)
        position_jitter_km: 源中心位置抖动 σ (km); 0 = 不扰动 (AI2).
            业务化集合的标准维度之一: 释放源位置本身不确定
            (河口口门摆动 / 事故点报告误差). 逐成员确定性高斯偏移.
        release_time_jitter_h: 释放时刻系统延迟 σ (h); 0 = 不扰动 (AI2).
            释放时间不确定 (排放时段未知). 逐成员一个整体偏移,
            合成为 release_times 数组 (时变场上产生真实的预报差异).
    """

    n_members: int = 8
    windage_rel_spread: float = 0.5
    diffusivity_rel_spread: float = 0.5
    seed: int = 42
    position_jitter_km: float = 0.0
    release_time_jitter_h: float = 0.0

    def __post_init__(self):
        if self.n_members < 1:
            raise ValueError(f"n_members 必须 ≥1, 得到 {self.n_members}")
        if not (0.0 <= self.windage_rel_spread < 1.0):
            raise ValueError("windage_rel_spread 必须在 [0, 1)")
        if self.diffusivity_rel_spread < 0.0:
            raise ValueError("diffusivity_rel_spread 必须 ≥0")
        if self.position_jitter_km < 0.0:
            raise ValueError(
                f"position_jitter_km 必须 ≥0, 得到 {self.position_jitter_km}"
            )
        if self.release_time_jitter_h < 0.0:
            raise ValueError(
                f"release_time_jitter_h 必须 ≥0, 得到 {self.release_time_jitter_h}"
            )

    def member_params(self, i: int, base_windage: float, base_K: float) -> dict:
        """第 i 个成员的扰动参数 (确定性: 由 seed+i 唯一决定).

        返回 seed_offset (而非绝对种子), 使成员 0 在零扰动时
        seed_offset=0 → 成员种子 == 基础种子 → 退化为确定性预报.
        """
        rng = np.random.default_rng(self.seed + i * 7919)
        if base_windage > 0 and self.windage_rel_spread > 0:
            w = base_windage * rng.uniform(
                1.0 - self.windage_rel_spread, 1.0 + self.windage_rel_spread
            )
        else:
            w = base_windage
        if base_K > 0 and self.diffusivity_rel_spread > 0:
            k = base_K * rng.uniform(
                1.0 - self.diffusivity_rel_spread, 1.0 + self.diffusivity_rel_spread
            )
        else:
            k = base_K
        return {
            "windage": float(w),
            "eddy_diffusivity": float(k),
            "seed_offset": i * 7919,
        }

    def jittered_sources(self, sources: list[ReleaseSource], i: int, start_unix: float):
        """第 i 个成员的抖动源列表 (AI2).

        位置: 源中心确定性高斯偏移 (σ = position_jitter_km).
        时间: 全源统一延迟 δ ~ N(0, release_time_jitter_h), 合成为
        release_times = start_unix + δ (原 release_times 非 None 时平移).
        两个抖动都为 0 时原样返回 (不复制 — 退化性质 bit-identical).

        rng 流与 member_params 分离 (独立 salt), 改动互不干扰.
        """
        if self.position_jitter_km <= 0 and self.release_time_jitter_h <= 0:
            return sources
        import math

        rng = np.random.default_rng(self.seed + i * 7919 + 104_729)
        dlon_sigma_deg = (
            self.position_jitter_km / 1000.0 / 1.11
            if self.position_jitter_km > 0
            else 0.0
        )
        delay_s = (
            float(rng.normal(0.0, self.release_time_jitter_h)) * 3600.0
            if self.release_time_jitter_h > 0
            else 0.0
        )
        out = []
        for s in sources:
            cos_lat = max(math.cos(math.radians(s.lat)), 0.1)
            if s.release_times is None:
                rt = (
                    np.full(s.n_particles, float(start_unix) + delay_s)
                    if delay_s != 0.0
                    else None
                )
            else:
                rt = (
                    np.asarray(s.release_times, dtype=np.float64) + delay_s
                    if delay_s != 0.0
                    else s.release_times
                )
            out.append(
                ReleaseSource(
                    lon=s.lon + float(rng.normal(0.0, dlon_sigma_deg)) / cos_lat,
                    lat=s.lat + float(rng.normal(0.0, dlon_sigma_deg)),
                    strength=s.strength,
                    n_particles=s.n_particles,
                    label=s.label,
                    release_times=rt,
                )
            )
        return out


@dataclass
class EnsembleForecast:
    """集合预报结果.

    Attributes:
        lon, lat: 网格坐标 (所有成员共享同一网格)
        members: 逐成员概率场 (每个 sum≈1)
        mean: 成员平均概率场 (sum≈1)
        spread: 成员间逐格标准差 (不确定性显式量化)
        meta: 配置与来源信息
    """

    lon: np.ndarray
    lat: np.ndarray
    members: list[np.ndarray] = dc_field(default_factory=list)
    mean: np.ndarray | None = None
    spread: np.ndarray | None = None
    meta: dict = dc_field(default_factory=dict)

    @property
    def n_members(self) -> int:
        return len(self.members)


def build_ensemble(
    field: CurrentField2D,
    sources: list[ReleaseSource],
    config: EnsembleConfig | None = None,
    **field_kwargs,
) -> EnsembleForecast:
    """扰动物理集合预报.

    field_kwargs 与 build_probability_field 相同 (duration_h / grid_res_deg /
    bbox / dt_s / eddy_diffusivity / windage / wind_uv_fn / stokes_uv_fn / seed).
    其中 windage / eddy_diffusivity / seed 作为**基础值**, 逐成员扰动.

    退化性质: config.n_members=1 且两个 rel_spread=0 → 成员与确定性
    build_probability_field(同 seed) bit-identical.
    """
    cfg = config or EnsembleConfig()
    base_windage = field_kwargs.get("windage", 0.0)
    base_K = field_kwargs.get("eddy_diffusivity", 10.0)
    base_seed = field_kwargs.get("seed", 42)
    # AI2: 时间抖动需要锚定起始时刻 — 与 build_probability_field 同口径
    start_unix = field_kwargs.get("start_unix")
    if start_unix is None:
        start_unix = float(field.time[0])

    members: list[np.ndarray] = []
    member_meta = []
    grid_lon = grid_lat = None
    for i in range(cfg.n_members):
        p = cfg.member_params(i, base_windage, base_K)
        sources_i = cfg.jittered_sources(sources, i, start_unix)
        # 成员种子 = 基础种子 + 偏移; 成员 0 偏移为 0 → 退化性质成立
        kw = dict(field_kwargs)
        kw["windage"] = p["windage"]
        kw["eddy_diffusivity"] = p["eddy_diffusivity"]
        kw["seed"] = base_seed + p["seed_offset"]
        pf = build_probability_field(field, sources_i, **kw)
        if grid_lon is None:
            grid_lon, grid_lat = pf.lon, pf.lat
        members.append(pf.prob)
        member_meta.append(
            {
                "member": i,
                "windage": p["windage"],
                "eddy_diffusivity": p["eddy_diffusivity"],
                "seed": kw["seed"],
            }
        )

    stack = np.stack(members, axis=0)
    mean = stack.mean(axis=0)
    spread = stack.std(axis=0)

    return EnsembleForecast(
        lon=grid_lon,
        lat=grid_lat,
        members=members,
        mean=mean,
        spread=spread,
        meta={
            "n_members": cfg.n_members,
            "windage_rel_spread": cfg.windage_rel_spread,
            "diffusivity_rel_spread": cfg.diffusivity_rel_spread,
            "position_jitter_km": cfg.position_jitter_km,
            "release_time_jitter_h": cfg.release_time_jitter_h,
            "base_windage": base_windage,
            "base_eddy_diffusivity": base_K,
            "members": member_meta,
            "honest_boundary": (
                "perturbations cover parameter + release-condition "
                "(position/timing) uncertainty only; current-field and "
                "model-structure errors are not included"
            ),
        },
    )


def save_ensemble_nc(ens: EnsembleForecast, path: str | Path, region_name: str = ""):
    """EnsembleForecast → CF NetCDF (member × lat × lon).

    归档集合成员 + 均值 + 离散度, 供控制台渲染集合/不确定性图层 (W18).
    """
    members = np.stack(ens.members, axis=0)  # (n_members, nlat, nlon)
    ds = xr.Dataset(
        {
            "member_prob": (
                ["member", "lat", "lon"],
                members,
                {
                    "long_name": "Per-member drift probability",
                    "units": "normalized (sum=1 per member)",
                },
            ),
            "ensemble_mean": (
                ["lat", "lon"],
                ens.mean,
                {
                    "long_name": "Ensemble mean probability",
                    "units": "normalized (sum=1)",
                },
            ),
            "ensemble_spread": (
                ["lat", "lon"],
                ens.spread,
                {
                    "long_name": "Ensemble spread (per-cell std across members)",
                    "units": "probability std",
                },
            ),
        },
        coords={
            "lon": ens.lon,
            "lat": ens.lat,
            "member": np.arange(ens.n_members, dtype=np.int64),
        },
        attrs={
            "title": f"Flotsam ensemble drift probability — {region_name}",
            "Conventions": "CF-1.6",
            "source": "Flotsam agentic pipeline (ensemble)",
            "n_members": ens.n_members,
            "windage_rel_spread": ens.meta.get("windage_rel_spread", ""),
            "diffusivity_rel_spread": ens.meta.get("diffusivity_rel_spread", ""),
            "honest_boundary": ens.meta.get("honest_boundary", ""),
        },
    )
    ds.to_netcdf(path)


def load_ensemble_nc(path: str | Path) -> EnsembleForecast:
    """CF NetCDF → EnsembleForecast (save_ensemble_nc 的逆)."""
    ds = xr.open_dataset(path)
    members = [
        np.asarray(ds["member_prob"].values[i], dtype=np.float64)
        for i in range(ds.sizes["member"])
    ]
    ens = EnsembleForecast(
        lon=np.asarray(ds["lon"].values, dtype=np.float64),
        lat=np.asarray(ds["lat"].values, dtype=np.float64),
        members=members,
        mean=np.asarray(ds["ensemble_mean"].values, dtype=np.float64),
        spread=np.asarray(ds["ensemble_spread"].values, dtype=np.float64),
        meta={
            "n_members": int(ds.attrs.get("n_members", len(members))),
            "windage_rel_spread": ds.attrs.get("windage_rel_spread", ""),
            "diffusivity_rel_spread": ds.attrs.get("diffusivity_rel_spread", ""),
            "honest_boundary": ds.attrs.get("honest_boundary", ""),
        },
    )
    ds.close()
    return ens


# ============================================================
# 概率评分 (proper scoring rules)
# ============================================================


def crps_grid(
    prob: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    obs_lon: float,
    obs_lat: float,
) -> float:
    """网格离散分布的 CRPS (km).

    CRPS = Σᵢ pᵢ·d(i, y) − ½·Σᵢⱼ pᵢ·pⱼ·d(i, j)
    性质: ≥0; 点质量恰在观测处 = 0; 点质量距观测 d → CRPS = d.
    """
    p = np.asarray(prob, dtype=np.float64).ravel()
    s = p.sum()
    if s <= 0:
        raise ValueError("概率场全零, CRPS 无定义")
    p = p / s
    LON, LAT = np.meshgrid(lon, lat)
    glon, glat = LON.ravel(), LAT.ravel()

    # E|X − y|
    d_obs = _haversine_km(glon, glat, obs_lon, obs_lat)
    term1 = float(np.dot(p, d_obs))

    # E|X − X'| (成对距离, 用外积权重)
    d_pair = _haversine_km(glon[:, None], glat[:, None], glon[None, :], glat[None, :])
    w = np.outer(p, p)
    term2 = 0.5 * float(np.sum(w * d_pair))

    return term1 - term2


def credible_region_hit(
    prob: np.ndarray,
    obs_lon: float,
    obs_lat: float,
    lon: np.ndarray,
    lat: np.ndarray,
    level: float = 0.9,
) -> bool:
    """观测是否落在最小可信区内 (概率降序累加至质量 ≥ level 的格集).

    reliability 的离散单样本版: 对大量独立样本, 命中率应 ≈ level.
    """
    if not (0.0 < level <= 1.0):
        raise ValueError(f"level 必须在 (0, 1], 得到 {level}")
    p = np.asarray(prob, dtype=np.float64)
    s = p.sum()
    if s <= 0:
        return False
    flat = (p / s).ravel()
    order = np.argsort(flat)[::-1]  # 概率降序
    cum = np.cumsum(flat[order])
    n_in = int(np.searchsorted(cum, level) + 1)  # 达到 level 所需最少格数
    region = set(order[:n_in].tolist())

    # 观测落格 (与 build_probability_field 相同的最近邻落格)
    dlon = float(np.abs(np.diff(lon)).mean()) if len(lon) > 1 else 1.0
    dlat = float(np.abs(np.diff(lat)).mean()) if len(lat) > 1 else 1.0
    xi = int(np.clip(np.round((obs_lon - lon[0]) / dlon), 0, len(lon) - 1))
    yi = int(np.clip(np.round((obs_lat - lat[0]) / dlat), 0, len(lat) - 1))
    return (yi * len(lon) + xi) in region


def score_ensemble(
    ens: EnsembleForecast,
    obs_points: list[tuple[float, float]],
    levels: tuple[float, ...] = (0.5, 0.8, 0.95),
) -> dict:
    """对一组观测点评分集合预报.

    Args:
        ens: 集合预报
        obs_points: [(lon, lat), ...] 真实终点
        levels: 可信区水平

    Returns:
        dict: crps_mean_km (集合=成员混合分布的 CRPS) /
              crps_deterministic_km (确定性对照=member 0 单场 CRPS) /
              coverage_{level} (经验覆盖率) / n_obs
    """
    if not obs_points:
        raise ValueError("obs_points 为空")
    mean = ens.mean if ens.mean is not None else np.stack(ens.members).mean(axis=0)
    # 确定性对照: member 0 (无扰动基础成员) 的单场分布
    det = ens.members[0] if ens.members else mean

    crps_ens, crps_det = [], []
    for olon, olat in obs_points:
        crps_ens.append(crps_grid(mean, ens.lon, ens.lat, olon, olat))
        crps_det.append(crps_grid(det, ens.lon, ens.lat, olon, olat))

    coverage = {}
    for lv in levels:
        hits = sum(
            1
            for olon, olat in obs_points
            if credible_region_hit(mean, olon, olat, ens.lon, ens.lat, lv)
        )
        coverage[f"coverage_{lv}"] = hits / len(obs_points)

    return {
        "n_obs": len(obs_points),
        "crps_mean_km": float(np.mean(crps_ens)),
        "crps_deterministic_km": float(np.mean(crps_det)),
        "coverage": coverage,
        "levels": list(levels),
    }


def twin_truth_endpoints(
    field: CurrentField2D,
    sources: list[ReleaseSource],
    n_truth: int = 30,
    seed: int = 777,
    **field_kwargs,
) -> list[tuple[float, float]]:
    """孪生实验真值: 同内核独立种子 + 额外扩散的粒子终点.

    与 external_validation.make_synthetic_drifters 同一思想: 界定
    "参数扰动集合能否覆盖采样噪声"这一可回答的问题, 不虚构对真实
    海洋的技巧.
    """
    kw = dict(field_kwargs)
    kw["seed"] = seed
    # 额外扩散: 真值比预报基础扩散多 50% (模拟未参数化的小尺度过程)
    kw["eddy_diffusivity"] = kw.get("eddy_diffusivity", 10.0) * 1.5
    twin_sources = []
    for s in sources:
        twin_sources.append(
            ReleaseSource(
                lon=s.lon,
                lat=s.lat,
                strength=s.strength,
                n_particles=max(1, n_truth // max(1, len(sources))),
                label=s.label + "_twin",
            )
        )
    pf = build_probability_field(field, twin_sources, **kw)
    # 从孪生概率场采样真值点 (按概率加权抽格 → 格内均匀)
    rng = np.random.default_rng(seed + 1)
    flat = pf.prob.ravel()
    if flat.sum() <= 0:
        return []
    flat = flat / flat.sum()
    idx = rng.choice(len(flat), size=n_truth, p=flat)
    LON, LAT = np.meshgrid(pf.lon, pf.lat)
    glon, glat = LON.ravel(), LAT.ravel()
    dlon = float(np.abs(np.diff(pf.lon)).mean()) if len(pf.lon) > 1 else 0.1
    dlat = float(np.abs(np.diff(pf.lat)).mean()) if len(pf.lat) > 1 else 0.1
    pts = [
        (
            float(glon[i] + rng.uniform(-dlon / 2, dlon / 2)),
            float(glat[i] + rng.uniform(-dlat / 2, dlat / 2)),
        )
        for i in idx
    ]
    return pts


# ============================================================
# CLI demo — 孪生实验集合评分卡
# ============================================================
def _demo() -> int:
    """合成孪生实验: 均匀流场 + 单源, 8 成员集合 vs 30 个孪生真值点.

    回答的问题 (诚实边界): 参数扰动集合能否覆盖采样噪声 — 不声称
    对真实海洋的技巧. 运行: python -m flotsam_pipeline.ensemble
    """
    import pandas as pd
    import xarray as xr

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
    sources = [ReleaseSource(lon=122.0, lat=31.0, n_particles=600, label="demo")]

    cfg = EnsembleConfig(n_members=8)
    kw = dict(
        duration_h=48.0,
        grid_res_deg=0.2,
        bbox=(121.0, 124.5, 30.0, 33.5),
        eddy_diffusivity=10.0,
        seed=42,
    )
    print("Flotsam 集合预报 demo — 孪生实验 (合成均匀流场)")
    print("=" * 60)
    ens = build_ensemble(field, sources, cfg, **kw)
    print(f"成员数: {ens.n_members}, 网格 {len(ens.lat)}×{len(ens.lon)}")
    print(f"集合离散度 (逐格 std 之和): {float(ens.spread.sum()):.4f}")

    truth_kw = {k: v for k, v in kw.items() if k != "seed"}
    truth = twin_truth_endpoints(field, sources, n_truth=30, seed=777, **truth_kw)
    score = score_ensemble(ens, truth, levels=(0.5, 0.8, 0.95))
    print(f"孪生真值点: {score['n_obs']} 个 (同内核独立种子 + 1.5× 扩散)")
    print(f"CRPS (集合均值场): {score['crps_mean_km']:.1f} km")
    for lv in score["levels"]:
        cov = score["coverage"][f"coverage_{lv}"]
        print(f"可信区覆盖率 @{lv:.0%}: {cov:.0%} (理想 ≈ {lv:.0%})")
    print("=" * 60)
    print("诚实边界: 孪生实验只验证参数扰动覆盖采样噪声, 不验证真实海洋技巧")
    return 0


if __name__ == "__main__":
    raise SystemExit(_demo())


# ============================================================
# 概率预报的 proper scoring rules (原 prob_validation, W7)
# ============================================================
# 与被评分对象同模块: CRPS 网格实现 (crps_grid) 与距离就是上面的那些函数,
# 分开住等于把"评分"和"被评分"切成两个模块还靠私有名互相引用.


# ============================================================
# Brier score — 二元事件概率评分
# ============================================================
def brier_score(p_forecast: np.ndarray, o_observed: np.ndarray) -> float:
    """Brier score = mean((p − o)²), p∈[0,1] 预报概率, o∈{0,1} 观测.

    0 = 完美; base_rate·(1−base_rate) = 永远报气候态; 越大越差.
    """
    p = np.asarray(p_forecast, dtype=np.float64).ravel()
    o = np.asarray(o_observed, dtype=np.float64).ravel()
    if p.shape != o.shape:
        raise ValueError(f"形状不一致: {p.shape} vs {o.shape}")
    if p.size == 0:
        raise ValueError("空数组无 Brier 定义")
    if not (np.all(p >= 0) and np.all(p <= 1)):
        raise ValueError("p_forecast 必须在 [0,1]")
    return float(np.mean((p - o) ** 2))


def brier_skill_score(
    p_forecast: np.ndarray,
    o_observed: np.ndarray,
    climatology: float | None = None,
) -> float:
    """Brier skill score = 1 − BS/BS_clim, 相对气候态基线.

    1 = 完美; 0 = 等于气候态; <0 = 比气候态还差.
    climatology 缺省 = 观测基准率 (样本内气候态).
    """
    o = np.asarray(o_observed, dtype=np.float64).ravel()
    bs = brier_score(p_forecast, o_observed)
    base = float(o.mean()) if climatology is None else float(climatology)
    bs_clim = base * (1.0 - base)
    if bs_clim <= 0:
        # 观测全 0 或全 1: 气候态即完美, skill 无定义 → 返回 0 若也完美, 否则负
        return 0.0 if bs <= 1e-12 else -1.0
    return float(1.0 - bs / bs_clim)


# ============================================================
# Reliability — 校准/可靠性
# ============================================================
def reliability_bins(
    p_forecast: np.ndarray,
    o_observed: np.ndarray,
    n_bins: int = 10,
) -> dict:
    """reliability diagram 数据: 按预报概率等宽分箱.

    Returns:
        dict: bin_center (各箱中点), obs_freq (箱内观测频率),
              count (箱内样本数), forecast_mean (箱内平均预报概率)
    """
    p = np.asarray(p_forecast, dtype=np.float64).ravel()
    o = np.asarray(o_observed, dtype=np.float64).ravel()
    if p.shape != o.shape:
        raise ValueError(f"形状不一致: {p.shape} vs {o.shape}")
    if not (0 < n_bins <= 100):
        raise ValueError(f"n_bins 须在 (0,100], 得到 {n_bins}")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, n_bins - 1)

    centers, obs_freq, counts, fmean = [], [], [], []
    for b in range(n_bins):
        m = idx == b
        centers.append(0.5 * (edges[b] + edges[b + 1]))
        counts.append(int(m.sum()))
        if m.sum() > 0:
            obs_freq.append(float(o[m].mean()))
            fmean.append(float(p[m].mean()))
        else:
            obs_freq.append(np.nan)
            fmean.append(np.nan)
    return {
        "bin_center": np.array(centers),
        "obs_freq": np.array(obs_freq),
        "forecast_mean": np.array(fmean),
        "count": np.array(counts),
        "n_bins": n_bins,
    }


def reliability_deviation(
    p_forecast: np.ndarray,
    o_observed: np.ndarray,
    n_bins: int = 10,
) -> float:
    """reliability 对角线偏差 = 按样本数加权的 |观测频率 − 预报概率|.

    0 = 完全校准 (对角线); 越大越失准. ∈[0,1].
    用箱内平均预报概率 (而非中点) 对齐观测频率, 对小样本更稳健.
    """
    b = reliability_bins(p_forecast, o_observed, n_bins)
    counts = b["count"]
    total = counts.sum()
    if total == 0:
        raise ValueError("空数组无 reliability 定义")
    dev = 0.0
    for i in range(b["n_bins"]):
        if counts[i] > 0 and np.isfinite(b["obs_freq"][i]):
            dev += counts[i] * abs(b["obs_freq"][i] - b["forecast_mean"][i])
    return float(dev / total)


# ============================================================
# CRPS — 样本型 (集合点值) 与气候态对照
# ============================================================
def crps_ensemble_sample(members: np.ndarray, obs: float) -> float:
    """一维集合 CRPS (成员为标量点值):
    CRPS = (1/M)Σ|x_m−y| − (1/(2M²))Σ_mΣ_m'|x_m−x_m'|.

    用于把每个成员的"代表位置"(如质心) 当作集合样本时的快速评分;
    网格分布的完整 CRPS 用 ensemble.crps_grid.
    """
    x = np.asarray(members, dtype=np.float64).ravel()
    if x.size == 0:
        raise ValueError("空集合无 CRPS 定义")
    term1 = float(np.mean(np.abs(x - obs)))
    term2 = 0.5 * float(np.mean(np.abs(x[:, None] - x[None, :])))
    return term1 - term2


def crps_climatology_grid(
    lon: np.ndarray, lat: np.ndarray, obs_lon: float, obs_lat: float
) -> float:
    """气候态基线 CRPS: 均匀分布在整个网格上 (最无信息的预报).

    任何有技能的概率预报 CRPS 应 < 此值.
    """
    n = len(lon) * len(lat)
    uniform = np.full((len(lat), len(lon)), 1.0 / n)
    return crps_grid(uniform, lon, lat, obs_lon, obs_lat)


# ============================================================
# 统一入口
# ============================================================
def score_probabilistic_field(
    prob: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    obs_points: list[tuple[float, float]],
    truth_presence: np.ndarray | None = None,
    posterior_presence_prob: np.ndarray | None = None,
    n_bins: int = 10,
) -> dict:
    """概率场统一评分: CRPS (+气候态对照) [+ Brier + reliability].

    Args:
        prob: 预报概率场 (网格, sum≈1)
        lon, lat: 网格坐标
        obs_points: [(lon, lat)] 观测终点 (CRPS 用)
        truth_presence: 逐格真值存在 (0/1), 提供则算 Brier/reliability
        posterior_presence_prob: 逐格预报存在概率 (W5 后验);
            None 时用 prob 归一化值近似
        n_bins: reliability 分箱数

    Returns:
        dict: crps_mean_km / crps_climatology_km / crps_skill /
              n_obs / (brier / brier_skill / reliability_dev / n_cells)
    """
    if not obs_points:
        raise ValueError("obs_points 为空")
    p = np.asarray(prob, dtype=np.float64)
    s = p.sum()
    if s <= 0:
        raise ValueError("概率场全零")
    p = p / s

    crps_vals = [crps_grid(p, lon, lat, olon, olat) for olon, olat in obs_points]
    clim_vals = [
        crps_climatology_grid(lon, lat, olon, olat) for olon, olat in obs_points
    ]
    crps_mean = float(np.mean(crps_vals))
    crps_clim = float(np.mean(clim_vals))

    out = {
        "n_obs": len(obs_points),
        "crps_mean_km": crps_mean,
        "crps_climatology_km": crps_clim,
        # skill: 相对气候态, 1=完美, 0=等于气候态
        "crps_skill": float(1.0 - crps_mean / crps_clim) if crps_clim > 0 else 0.0,
    }

    if truth_presence is not None:
        o = np.asarray(truth_presence, dtype=np.float64)
        if posterior_presence_prob is not None:
            pf = np.asarray(posterior_presence_prob, dtype=np.float64)
        else:
            pf = p  # 无显式存在概率时用归一化密度近似
        pf = np.clip(pf, 0.0, 1.0)
        if pf.shape != o.shape:
            raise ValueError(f"truth/presence 形状不一致: {o.shape} vs {pf.shape}")
        out["brier"] = brier_score(pf, o)
        out["brier_skill"] = brier_skill_score(pf, o)
        out["reliability_dev"] = reliability_deviation(pf, o, n_bins)
        out["n_cells"] = int(o.size)

    return out
