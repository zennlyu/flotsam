"""
㉑ seasonal_fate — 季节化长期归趋预报 (G1: W16 × W17 耦合)
============================================================

Wave E 分别交付了**季节风** (W16 `seasonal.seasonal_wind_u_v`) 与**长期
搁浅归趋** (W17 `fate_stats.run_long_term_fate`), 但二者从未耦合: W17 的
长期积分只用稳态风, 跨月-年尺度的归趋**从不经历季风反转**; W16 的季节
产品只到 30 天概率场, **没有搁浅/归趋**. 这是一个系统性缺口 — 真实海洋
塑料的跨月归宿强烈依赖释放季节 (冬季风把塑料推向一侧岸, 夏季风推向
另一侧).

本模块把时变季风风函数喂进长期归趋引擎, 产出**季节化长期归趋**产品:

1. `run_seasonal_long_term_fate` — 用 `seasonal_wind_u_v(lat, lon, t)` 作为
   wind_uv_fn 驱动 `run_long_term_fate`. 积分过程中风随 t 演化, 粒子经历
   完整的季节反转.
2. `monthly_release_fate_scenarios` — 对 12 个月 (或子集) 各做一次"月中
   释放"长期归趋情景 (与 W16 `monthly_release_scenarios` 同约定, 锚定 15 日).
3. `aggregate_seasonal_fate` — 把逐月搁浅份额聚合成四季/年度搁浅份额 +
   季节性搁浅指数 (月间变异系数) + 峰值月.
4. `seasonal_beaching_map` — 逐季搁浅热点图 (把终态搁浅粒子位置网格化),
   回答"哪个季节哪段岸冲上的塑料最多".
5. `multiyear_seasonal_fate` (J1) — 多年季节归趋: 逐年 × 逐月情景, 季风
   振幅按确定性年际指数 a(y) ∈ [−1,1] 调制 (1 + eps·a(y)), 产出逐年
   搁浅份额、年际变异系数与极端年, 把时间尺度从"单年季节循环"扩展到
   "多年气候态 + 年际变率".

验证 (见 tests/test_pipeline.py::TestSeasonalFate)
--------------------------------------------------
- **退化性质**: 季风幅度 = 0 时 `seasonal_wind_u_v` 严格退化为
  `climate_wind_u_v`, 故季节化长期归趋与稳态风长期归趋**逐位一致**
  (同 seed 同粒子). 这保证耦合不引入任何额外数值行为.
- **解析方向性**: 构造"东海岸 + 纯风驱 (洋流=0)"场, 夏季风向东 (向岸) →
  搁浅多; 冬季风向西 (离岸) → 搁浅少. 断言 summer > winter.
- **质量账本**: 季节化长期积分每步 W10 恒等式 violation == 0.
- **聚合守恒**: 逐月搁浅份额与情景一致; 搁浅热点图内计数 == 终态搁浅数.
- **年际退化性质 (J1)**: eps=0 时 `multiyear_seasonal_fate` 逐年结果与
  G1 单年情景逐位一致 (1-2 月; 闰年 3 月后 doy 相位差 1 天, 见诚实边界).
- **年际变率 (J1)**: eps>0 多年 → 逐年年度搁浅份额 std > 0, 年际变异
  系数 > 0; 同 seed 两次运行逐位一致; 逐年逐月账本 violation == 0.

诚实边界
--------
- 季节风是 W16 的**一阶谐波参数化** (叠加在解析气候风上), 不是真实再分析
  风场; 本模块度量的是"季风参数对长期归宿的影响", **不是**真实海洋季节
  归趋预报. 真实月尺度风场接入是数据工作 (接口已预留: 任意
  fn(lat, lon, t) -> (u, v) 可替换).
- 海流视为**稳态背景** (内核按时间 clamp), 不含海流季节变化.
- 搁浅/再悬浮沿用 W10 **常数假设** (不分辨海岸地形/波能/粒径).
- 逐月情景是"月中单点释放"代表该月强迫, 不解析月内天气尺度变率.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import xarray as xr

from .beaching import BEACHED
from .dynamic_basins import (
    EXITED,
    FLOATING,
    FateMap,
    basin_labels_at,
    build_fate_map,
    cluster_floating_subbasins,
)
from .ensemble import EnsembleConfig
from .fate_stats import (
    FateStatistics,
    _assign_basin,
    basin_transport_matrix,
    run_long_term_fate,
)
from .seasonal import SEASON_DEF, seasonal_wind_u_v


def run_seasonal_long_term_fate(
    field,
    p0,
    start_time: float,
    horizon_days: float,
    windage: float = 0.03,
    monsoon_kwargs: dict | None = None,
    **fate_kwargs,
) -> FateStatistics:
    """季节风驱动的长期搁浅归趋模拟.

    把 W16 的时变季风风函数 `seasonal_wind_u_v` 作为 wind_uv_fn 喂进 W17 的
    `run_long_term_fate`. 积分中 t 推进, 风随季节演化, 粒子经历完整季风反转.

    Args:
        field: 流场 (稳态背景)
        p0: 初始粒子 (lon/lat/release_date)
        start_time: 起始时刻 (unix seconds); 决定初始季节相位
        horizon_days: 模拟时长 (天)
        windage: 风漂系数 (>0 时季节风才生效)
        monsoon_kwargs: 透传 seasonal_wind_u_v 的季风参数
            (monsoon_u/monsoon_v/monsoon_center_lat/monsoon_width_lat);
            全为 0 时严格退化为稳态气候风.
        **fate_kwargs: 透传 run_long_term_fate (dt_s/save_every/p_beach/
            p_resuspend/eddy_diffusivity/seed/stokes_uv_fn).

    Returns:
        FateStatistics (搁浅累积曲线 + 守恒账本 + 终态)
    """
    monsoon_kwargs = monsoon_kwargs or {}

    def wind_fn(lat, lon, t):
        return seasonal_wind_u_v(lat, lon, t, **monsoon_kwargs)

    return run_long_term_fate(
        field,
        p0,
        start_time,
        horizon_days,
        windage=windage,
        wind_uv_fn=wind_fn,
        **fate_kwargs,
    )


def _particles_from_sources(
    sources, start_unix: float, seed: int, spread_deg: float
) -> xr.Dataset:
    """从 ReleaseSource 列表生成粒子 (源位置周围小幅散布), 全部在
    start_unix 同时释放. 与 probability_field 的散布约定一致
    (hashlib 而非内置 hash, 保证跨进程可复现)."""
    all_lon: list[np.ndarray] = []
    all_lat: list[np.ndarray] = []
    for src in sources:
        label_hash = int.from_bytes(
            hashlib.sha256(src.label.encode("utf-8")).digest()[:4], "big"
        )
        rng = np.random.default_rng(seed + label_hash % 10000)
        lats = src.lat + rng.uniform(-spread_deg, spread_deg, src.n_particles)
        lons = src.lon + rng.uniform(-spread_deg, spread_deg, src.n_particles)
        all_lon.append(lons.astype(np.float64))
        all_lat.append(lats.astype(np.float64))
    lon = np.concatenate(all_lon)
    lat = np.concatenate(all_lat)
    n = len(lon)
    release_dt = np.full(n, pd.Timestamp(start_unix, unit="s").to_datetime64())
    return xr.Dataset(
        {
            "lon": ("p_id", lon),
            "lat": ("p_id", lat),
            "release_date": ("p_id", release_dt),
        },
        coords={"p_id": np.arange(n, dtype=np.int64)},
    )


def monthly_release_fate_scenarios(
    field,
    sources,
    year: int,
    horizon_days: float,
    months: list[int] | None = None,
    windage: float = 0.03,
    monsoon_kwargs: dict | None = None,
    seed: int = 42,
    spread_deg: float = 0.05,
    **fate_kwargs,
) -> dict[int, FateStatistics]:
    """对指定月份各做一次"月中释放"长期归趋情景, 返回 {month: FateStatistics}.

    每个情景把释放锚定到该月 15 日 (代表该月的季节强迫), 用季节风驱动
    长期搁浅积分. 与 W16 `monthly_release_scenarios` 的月份锚定约定一致.

    Args:
        field: 流场 (稳态背景)
        sources: 释放源列表 (ReleaseSource)
        year: 情景参考年 (气候风是年循环, 具体年份仅用于定时刻)
        horizon_days: 每个情景的长期积分时长 (天)
        months: 要模拟的月份 (默认 1-12)
        windage, monsoon_kwargs, seed: 透传 run_seasonal_long_term_fate
        spread_deg: 源周围散布半径 (度)
        **fate_kwargs: 透传 (dt_s/save_every/p_beach/p_resuspend/...)

    Returns:
        {month: FateStatistics}
    """
    if months is None:
        months = list(range(1, 13))
    out: dict[int, FateStatistics] = {}
    for m in months:
        start_unix = float(pd.Timestamp(year=year, month=m, day=15).timestamp())
        p0 = _particles_from_sources(sources, start_unix, seed, spread_deg)
        out[m] = run_seasonal_long_term_fate(
            field,
            p0,
            start_unix,
            horizon_days,
            windage=windage,
            monsoon_kwargs=monsoon_kwargs,
            seed=seed,
            **fate_kwargs,
        )
    return out


def aggregate_seasonal_fate(scenarios: dict[int, FateStatistics]) -> dict:
    """把逐月长期归趋情景聚合成季节性搁浅产品.

    Args:
        scenarios: monthly_release_fate_scenarios 的输出 {month: FateStatistics}

    Returns:
        {"monthly_beached": {month: 终态搁浅份额},
         "season_beached": {季节: 该季各月搁浅份额均值},
         "annual_beached": 全年均值,
         "seasonality_index": 月度搁浅的变异系数 (std/mean, 越大越季节集中),
         "peak_month": 搁浅份额最高的月份,
         "meta": {...}}
    """
    monthly = {m: fs.beached_fraction_final for m, fs in scenarios.items()}
    months = sorted(monthly)
    vals = np.array([monthly[m] for m in months], dtype=np.float64)

    season_beached: dict[str, float] = {}
    for season, season_months in SEASON_DEF.items():
        sel = [monthly[m] for m in months if m in season_months]
        if sel:
            season_beached[season] = float(np.mean(sel))

    annual = float(np.mean(vals)) if len(vals) else 0.0
    std = float(np.std(vals)) if len(vals) else 0.0
    seasonality_index = std / annual if annual > 0 else 0.0
    peak_month = int(months[int(np.argmax(vals))]) if len(vals) else None

    return {
        "monthly_beached": monthly,
        "season_beached": season_beached,
        "annual_beached": annual,
        "seasonality_index": seasonality_index,
        "peak_month": peak_month,
        "meta": {"months": months, "n_scenarios": len(months)},
    }


def interannual_amplitude(year_index: int, seed: int = 0) -> float:
    """确定性年际指数 a(y) ∈ [−1, 1] (J1).

    用 `np.random.default_rng(seed)` 的均匀序列第 `year_index` 项 (0 起).
    性质:

    - **确定性**: 同 seed → 同序列, 跨进程可复现 (不依赖 PYTHONHASHSEED).
    - **前缀一致**: a(y) 只取决于 seed 与 y, 与模拟总年数无关 — 模拟
      2000-2004 与模拟 2000-2019 得到的 2000 年指数相同 (年际强迫不应
      依赖情景集长度).

    诚实边界: 这是**伪随机年际调制指数**, 不代表 ENSO/PDO 等真实气候
    模态; 真实年际强迫需再分析风场异常 (数据工作, 接口已预留).
    """
    if year_index < 0:
        raise ValueError(f"year_index 须 >= 0, 得到 {year_index}")
    rng = np.random.default_rng(seed)
    return float(rng.uniform(-1.0, 1.0, size=year_index + 1)[-1])


def multiyear_seasonal_fate(
    field,
    sources,
    start_year: int,
    n_years: int,
    horizon_days: float,
    months: list[int] | None = None,
    eps: float = 0.3,
    windage: float = 0.03,
    monsoon_kwargs: dict | None = None,
    seed: int = 42,
    spread_deg: float = 0.05,
    interannual_seed: int = 0,
    trend: float = 0.0,
    **fate_kwargs,
) -> dict:
    """多年季节归趋: 逐年 × 逐月长期归趋情景 + 年际变率聚合 (J1).

    在 G1 `monthly_release_fate_scenarios` 之上叠加**年际季风振幅调制**:
    第 y 年的季风振幅缩放为 (1 + eps·a(y)), a(y) 为确定性年际指数
    (`interannual_amplitude`). eps=0 时逐年风场与 G1 完全相同, 结果与
    单年情景**逐位一致** (退化性质, 见测试).

    Args:
        field: 流场 (稳态背景)
        sources: 释放源列表 (ReleaseSource)
        start_year: 起始年 (逐年为 start_year .. start_year+n_years-1)
        n_years: 模拟年数 (>= 1)
        horizon_days, months, windage, seed, spread_deg, **fate_kwargs:
            透传 monthly_release_fate_scenarios (每年共用同一套)
        eps: 年际调制强度 ∈ [0, 1). 0 = 无年际变率 (退化为 G1 逐年重复);
            接近 1 时最弱年季风振幅趋零. 缩放因子 1+eps·a ∈ (0, 2].
        monsoon_kwargs: 季风参数 (同 G1); 其中 monsoon_u/monsoon_v 被逐年
            缩放, 其余键 (中心纬度/宽度) 逐年不变.
        interannual_seed: 年际指数序列的种子 (与粒子 seed 分离, 避免
            年际强迫与粒子散布共用随机流).
        trend: 年代际线性趋势 (P1, 默认 0 = 无趋势, 向后兼容). 缩放因子
            scale(y) = 1 + eps·a(y) + trend·(y − start_year). 代理气候变化
            下季风长期增强/减弱; 须保证所有年 scale > 0 (否则 ValueError).

    Returns:
        {"scenarios": {year: {month: FateStatistics}},
         "annual_beached_by_year": {year: 该年各月终态搁浅份额均值},
         "interannual_cv": 年度搁浅份额的变异系数 (std/mean),
         "extreme_years": {"max": year, "min": year} (搁浅最多/最少年),
         "amplitudes": {year: a(y)},
         "annual_aggregates": {year: aggregate_seasonal_fate 输出},
         "meta": {...}}

    诚实边界
    --------
    - 年际变率仅调制**季风一阶谐波振幅**, 不含海流年际变化 (稳态背景)、
      不含真实气候模态 (ENSO 等); 度量的是"季风振幅年际起伏对多年归趋
      气候态的影响", 不是真实海洋年际预报.
    - `seasonal_factor` 按 dayofyear 计算: 闰年 2/29 之后 doy 比平年多 1
      天, 季节相位差约 1/365 周期 (亚日尺度, 可忽略但非逐位一致);
      1-2 月不受影响.
    """
    if not 0.0 <= eps < 1.0:
        raise ValueError(f"eps 须 ∈ [0, 1), 得到 {eps}")
    if n_years < 1:
        raise ValueError(f"n_years 须 >= 1, 得到 {n_years}")
    if abs(trend) > 1.0:
        raise ValueError(
            f"|trend| 须 ≤ 1.0 (每年季风振幅相对变化不超 100%), 得到 {trend}"
        )

    monsoon_kwargs = dict(monsoon_kwargs or {})
    base_u = float(monsoon_kwargs.get("monsoon_u", 2.0))
    base_v = float(monsoon_kwargs.get("monsoon_v", 2.5))

    # 缩放因子下界检查: 最坏年 (a=−1) 且趋势最不利的一端仍须 > 0,
    # 否则季风振幅反相 (物理上无意义) → 拒绝.
    worst = min(
        1.0 + eps * (-1.0) + trend * 0.0, 1.0 + eps * (-1.0) + trend * (n_years - 1)
    )
    if worst <= 0.0:
        raise ValueError(
            f"eps={eps}/trend={trend}/n_years={n_years} 组合使某年季风缩放"
            f"因子 ≤ 0 (振幅反相), 请减小 trend 或 eps"
        )

    scenarios: dict[int, dict[int, FateStatistics]] = {}
    amplitudes: dict[int, float] = {}
    annual_beached: dict[int, float] = {}
    annual_aggregates: dict[int, dict] = {}

    for y_idx in range(n_years):
        year = start_year + y_idx
        a = interannual_amplitude(y_idx, seed=interannual_seed)
        # ∈ (0, ...]; eps=0 且 trend=0 时恒为 1.0 (逐位退化)
        scale = 1.0 + eps * a + trend * y_idx
        amplitudes[year] = a
        year_monsoon = {
            **monsoon_kwargs,
            "monsoon_u": base_u * scale,
            "monsoon_v": base_v * scale,
        }
        sc = monthly_release_fate_scenarios(
            field,
            sources,
            year=year,
            horizon_days=horizon_days,
            months=months,
            windage=windage,
            monsoon_kwargs=year_monsoon,
            seed=seed,
            spread_deg=spread_deg,
            **fate_kwargs,
        )
        scenarios[year] = sc
        annual_aggregates[year] = aggregate_seasonal_fate(sc)
        annual_beached[year] = annual_aggregates[year]["annual_beached"]

    vals = np.array(list(annual_beached.values()), dtype=np.float64)
    mean = float(np.mean(vals)) if len(vals) else 0.0
    std = float(np.std(vals)) if len(vals) else 0.0
    interannual_cv = std / mean if mean > 0 else 0.0
    if len(vals):
        years = list(annual_beached)
        extreme = {
            "max": years[int(np.argmax(vals))],
            "min": years[int(np.argmin(vals))],
        }
    else:
        extreme = {"max": None, "min": None}

    # 年代际趋势斜率 (P1): 逐年搁浅份额对年份的最小二乘斜率.
    # n_years < 2 时无斜率可言 → 0.0.
    trend_slope = _centered_year_slope(list(annual_beached), vals)

    return {
        "scenarios": scenarios,
        "annual_beached_by_year": annual_beached,
        "interannual_cv": interannual_cv,
        "extreme_years": extreme,
        "amplitudes": amplitudes,
        "annual_aggregates": annual_aggregates,
        "trend_slope": trend_slope,
        "meta": {
            "start_year": start_year,
            "n_years": n_years,
            "eps": eps,
            "trend": trend,
            "interannual_seed": interannual_seed,
            "months": (
                sorted(next(iter(scenarios.values())).keys()) if scenarios else []
            ),
            "honest_boundary": (
                "interannual variability modulates monsoon first-harmonic "
                "amplitude only (pseudo-random index, not ENSO/observed "
                "modes); currents stay steady; leap-year dayofyear shifts "
                "season phase by ~1 day after Feb 29"
                + (
                    "; trend is a prescribed linear parameterization of "
                    "long-term monsoon change, not a climate-model "
                    "projection"
                    if trend != 0.0
                    else ""
                )
            ),
        },
    }


def trend_multiyear_fate(
    field,
    sources,
    start_year: int,
    n_years: int,
    horizon_days: float,
    trend: float,
    **kwargs,
) -> dict:
    """年代际趋势归趋 (P1): J1 多年归趋 × 线性趋势的显式入口.

    薄封装 `multiyear_seasonal_fate(..., trend=trend)`, 语义化命名 +
    强制 trend 为显式参数 (调用方必须声明在用趋势情景). 返回与 J1 同构
    的 dict, 其中 `trend_slope` 为逐年搁浅份额对年份的最小二乘斜率
    (份额/年): > 0 = 归趋随年代恶化 (搁浅增多), < 0 = 缓解.

    诚实边界: trend 是**人为设定的线性趋势参数化** (代理气候变化下季风
    长期增强/减弱), 不是真实气候模式投影; 真实趋势需 CMIP6 降尺度
    (数据工作, 接口已预留). 其余同 J1.
    """
    return multiyear_seasonal_fate(
        field,
        sources,
        start_year=start_year,
        n_years=n_years,
        horizon_days=horizon_days,
        trend=trend,
        **kwargs,
    )


def multiyear_fate_climatology(
    my: dict,
    quantiles: tuple[float, ...] = (0.05, 0.5, 0.95),
) -> dict:
    """把 J1 多年归趋聚合成**气候态产品**: 多年均值 ± 标准误 + 分位区间
    + 逐月气候态 (J2).

    "气候态" = 把年际变率当作采样分布: N 年逐年搁浅份额的均值是多年
    平均归宿估计, 分位数给出年际不确定性区间, SEM 给出均值估计精度.

    Args:
        my: multiyear_seasonal_fate 的输出
        quantiles: 分位数集合 (全部 ∈ [0,1], 非空); 区间取集合的最小/
            最大分位值. 用 (0.0, 1.0, ...) 时区间即全值域.

    Returns:
        {"n_years", "climatology_mean", "sem", "std", "interannual_cv",
         "quantiles": {q: value}, "interval": (lo, hi),
         "annual_values": {year: 份额}, "extreme_years",
         "monthly_climatology": {month: {"mean", "min", "max"}},
         "meta": {...}}

    诚实边界: 分位区间反映的是**伪随机年际调制参数化**的抽样分布, 不是
    真实海洋年际概率分布; N 年 "样本" 由确定性指数生成, 收敛性指均值对
    样本长度的稳定性 (前缀一致保证延长模拟不改变已有年份), 不是对真实
    气候总体的统计收敛.
    """
    quantiles = tuple(quantiles)
    if len(quantiles) == 0:
        raise ValueError("quantiles 不能为空")
    if any(q < 0.0 or q > 1.0 for q in quantiles):
        raise ValueError(f"quantiles 须全部 ∈ [0, 1], 得到 {quantiles}")

    annual = my["annual_beached_by_year"]
    years = sorted(annual)
    vals = np.array([annual[y] for y in years], dtype=np.float64)
    n = len(vals)

    mean = float(np.mean(vals)) if n else 0.0
    std = float(np.std(vals)) if n else 0.0  # ddof=0 (总体口径, 与 J1 CV 一致)
    sem = float(std / np.sqrt(n)) if n else 0.0

    if n:
        qvals = {float(q): float(np.quantile(vals, q)) for q in sorted(quantiles)}
    else:
        qvals = {float(q): 0.0 for q in sorted(quantiles)}
    interval = (min(qvals.values()), max(qvals.values()))

    monthly_climatology: dict[int, dict] = {}
    scenarios = my.get("scenarios", {})
    if scenarios:
        months = sorted(next(iter(scenarios.values())).keys())
        for m in months:
            per_year = np.array(
                [scenarios[y][m].beached_fraction_final for y in years],
                dtype=np.float64,
            )
            monthly_climatology[m] = {
                "mean": float(np.mean(per_year)),
                "min": float(np.min(per_year)),
                "max": float(np.max(per_year)),
            }

    return {
        "n_years": n,
        "climatology_mean": mean,
        "sem": sem,
        "std": std,
        "interannual_cv": my.get("interannual_cv", 0.0),
        "quantiles": qvals,
        "interval": interval,
        "annual_values": dict(annual),
        "extreme_years": my.get("extreme_years", {}),
        "monthly_climatology": monthly_climatology,
        "meta": {
            "quantiles": sorted(float(q) for q in quantiles),
            "eps": my.get("meta", {}).get("eps"),
            "start_year": my.get("meta", {}).get("start_year"),
            "honest_boundary": (
                "quantile interval samples the pseudo-random interannual "
                "modulation parameterization, not the real ocean's "
                "interannual distribution; convergence means stability of "
                "the mean under sample length, not statistical convergence "
                "to a true climate population"
            ),
        },
    }


def return_period_risk(
    my: dict,
    return_periods: tuple[float, ...] = (2, 5, 10, 20),
) -> dict:
    """重现期风险水平: J1 年际样本 → "T 年一遇"风险语言 (X1).

    对 `annual_beached_by_year` 的 N 年样本, T 年重现期水平 = 年样本的
    (1 − 1/T) 经验分位 (np.quantile 线性插值): 平均 T 年一遇被超过的
    搁浅份额. 逐年经验超越概率用 Weibull 绘图位置 (N+1−rank)/(N+1).
    T > N 的重现期标记 extrapolated (超出样本长度的外推, 仅作排序参考).

    Args:
        my: multiyear_seasonal_fate 输出 (需 annual_beached_by_year)
        return_periods: 重现期列表 (年, 每项 ≥ 1, 非空)

    Returns:
        {"return_levels": {T: 水平}, "extrapolated": {T: bool},
         "exceedance_prob_by_year": {year: 超越概率},
         "observed_max": 样本最大搁浅份额, "worst_year": 最大年,
         "n_years", "meta"}

    诚实边界: 样本是确定性伪随机年际调制参数化的 N 年指数 (非真实海洋
    年际抽样); 经验分位在 T > N 时是样本外插值, 无统计保证, 仅作风险
    排序参考; 未拟合 GEV/GPD 极值分布 (样本太短, 拟合不可辨识); 搁浅
    份额为粒子数比例非质量.
    """
    annual = my.get("annual_beached_by_year", {})
    years = sorted(annual)
    if not years:
        raise ValueError("my['annual_beached_by_year'] 为空")
    return_periods = tuple(return_periods)
    if len(return_periods) == 0 or any(T < 1 for T in return_periods):
        raise ValueError(f"return_periods 须非空且每项 ≥ 1, 得到 {return_periods}")

    vals = np.array([annual[y] for y in years], dtype=np.float64)
    n = len(vals)

    return_levels = {T: float(np.quantile(vals, 1.0 - 1.0 / T)) for T in return_periods}
    extrapolated = {T: bool(T > n) for T in return_periods}

    # Weibull 绘图位置: 升序 rank (1 起, 平手按年份先后), 超越概率
    # = (N+1−rank)/(N+1)
    order = np.argsort(vals, kind="stable")
    ranks = np.empty(n, dtype=int)
    ranks[order] = np.arange(1, n + 1)
    exceedance = {y: float((n + 1 - ranks[i]) / (n + 1)) for i, y in enumerate(years)}

    worst_idx = int(np.argmax(vals))
    return {
        "return_levels": return_levels,
        "extrapolated": extrapolated,
        "exceedance_prob_by_year": exceedance,
        "observed_max": float(vals.max()),
        "worst_year": years[worst_idx],
        "n_years": n,
        "meta": {
            "years": years,
            "return_periods": [float(T) for T in return_periods],
            "honest_boundary": (
                "return levels are empirical quantiles of the deterministic "
                "pseudo-random interannual sample (not real-ocean sampling); "
                "T > n_years is out-of-sample extrapolation with no "
                "statistical guarantee (ranking reference only); no GEV/GPD "
                "extreme-value fit (sample too short to identify); beached "
                "fraction is a particle-number ratio, not mass"
            ),
        },
    }


def format_multiyear_climatology_markdown(
    clim: dict,
    title: str = "多年归趋气候态",
) -> str:
    """把 multiyear_fate_climatology 输出渲染为 markdown 报告段 (J2)."""
    lines = [f"## {title} ({clim['n_years']} 年)", ""]
    lines.append(
        f"- 气候态平均搁浅份额: **{clim['climatology_mean']:.2%}** "
        f"± {clim['sem']:.2%} (SEM)"
    )
    lines.append(
        f"- 年际标准差: {clim['std']:.2%}, "
        f"年际变异系数: {clim['interannual_cv']:.3f}"
    )
    qs = clim["quantiles"]
    q_str = ", ".join(f"q{q:.2f}={v:.2%}" for q, v in sorted(qs.items()))
    lines.append(f"- 分位区间: {q_str}")
    ext = clim.get("extreme_years", {})
    if ext.get("max") is not None:
        lines.append(f"- 极端年: 最多 {ext['max']} / 最少 {ext['min']}")
    lines.append("")

    lines.append("| 年份 | 年度搁浅份额 |")
    lines.append("|---|---|")
    for y, v in sorted(clim["annual_values"].items()):
        lines.append(f"| {y} | {v:.2%} |")
    lines.append("")

    if clim.get("monthly_climatology"):
        lines.append("### 逐月气候态 (多年均值 / 最小 / 最大)")
        lines.append("")
        lines.append("| 月份 | 多年均值 | 最小 | 最大 |")
        lines.append("|---|---|---|---|")
        for m, mc in sorted(clim["monthly_climatology"].items()):
            lines.append(
                f"| {m} | {mc['mean']:.2%} | {mc['min']:.2%} " f"| {mc['max']:.2%} |"
            )
        lines.append("")

    lines.append(f"> 诚实边界: {clim['meta']['honest_boundary']}")
    return "\n".join(lines)


def coastal_beaching_flux(
    scenarios: dict[int, FateStatistics],
    segments: dict[str, tuple[float, float, float, float]],
) -> dict:
    """逐岸段年度搁浅通量 (G3: 岸线污染风险产品).

    把岸线划分为命名岸段 (bbox), 统计各情景终态搁浅粒子落入各岸段的
    计数, 并按情景覆盖的月数年化 (particles/year, 假设各月等代表).
    回答"一年里哪段岸冲上的塑料最多, 哪个季节最严重".

    守恒验证: 各岸段计数之和 + 段外计数 == 总搁浅粒子数 (不丢粒子).

    Args:
        scenarios: monthly_release_fate_scenarios 输出 {month: FateStatistics}
        segments: {岸段名: (lon_min, lon_max, lat_min, lat_max)}

    Returns:
        {"season_counts": {季节: {岸段: 计数}},
         "annual_flux": {岸段: particles/year},
         "peak_season": {岸段: 计数最高的季节},
         "total_beached": 总搁浅粒子数,
         "outside_count": 段外搁浅粒子数,
         "conserved": bool (段内 + 段外 == 总数),
         "meta": {...}}
    """
    months = sorted(scenarios)
    n_months = len(months)
    if n_months == 0:
        raise ValueError("scenarios 为空")

    season_counts: dict[str, dict[str, int]] = {
        s: {seg: 0 for seg in segments} for s in SEASON_DEF
    }
    outside_by_season: dict[str, int] = {s: 0 for s in SEASON_DEF}
    total_beached = 0

    for m in months:
        season = next(s for s, ms in SEASON_DEF.items() if m in ms)
        res = scenarios[m].result
        mask = res.state[:, -1] == BEACHED
        blon = res.lon[:, -1][mask]
        blat = res.lat[:, -1][mask]
        total_beached += int(mask.sum())
        if len(blon) == 0:
            continue
        seg_names = _assign_basin(blon, blat, segments)
        for name in seg_names:
            if str(name) in segments:
                season_counts[season][str(name)] += 1
            else:
                outside_by_season[season] += 1

    inside_total = sum(
        cnt for seg_d in season_counts.values() for cnt in seg_d.values()
    )
    outside_total = sum(outside_by_season.values())
    conserved = inside_total + outside_total == total_beached

    # 年化: 各月等代表 → 计数 / 覆盖月数 × 12
    annual_flux = {
        seg: sum(season_counts[s][seg] for s in season_counts) * 12.0 / n_months
        for seg in segments
    }
    peak_season = {
        seg: max(SEASON_DEF, key=lambda s: season_counts[s][seg]) for seg in segments
    }

    return {
        "season_counts": season_counts,
        "annual_flux": annual_flux,
        "peak_season": peak_season,
        "total_beached": total_beached,
        "outside_count": outside_total,
        "conserved": bool(conserved),
        "meta": {
            "months": months,
            "n_months": n_months,
            "segments": {k: list(v) for k, v in segments.items()},
            "honest_boundary": (
                "geometric bbox segments; annualization assumes each "
                "simulated month is equally representative; constant "
                "p_beach/p_resuspend; first-harmonic seasonal wind"
            ),
        },
    }


def format_beaching_flux_markdown(flux: dict, title: str = "季节岸线搁浅通量") -> str:
    """把 coastal_beaching_flux 结果格式化为 markdown 段落 (报告层消费).

    表格: 岸段 × 四季计数 + 年化通量 + 峰值季. 诚实边界一行附在末尾.
    """
    lines = [f"## {title}", ""]
    lines.append("| 岸段 | 冬 | 春 | 夏 | 秋 | 年化通量 (粒/年) | 峰值季 |")
    lines.append("|---|---|---|---|---|---|---|")
    season_order = ["winter", "spring", "summer", "autumn"]
    season_zh = {"winter": "冬", "spring": "春", "summer": "夏", "autumn": "秋"}
    for seg in flux["annual_flux"]:
        row = [seg]
        for s in season_order:
            row.append(str(flux["season_counts"].get(s, {}).get(seg, 0)))
        row.append(f"{flux['annual_flux'][seg]:.0f}")
        row.append(season_zh[flux["peak_season"][seg]])
        lines.append("| " + " | ".join(row) + " |")
    lines += [
        "",
        f"总搁浅粒子 {flux['total_beached']} 粒, 段外 {flux['outside_count']} 粒"
        f" (守恒: {'是' if flux['conserved'] else '否'}).",
        "",
        "> 诚实边界: 几何岸段划分; 年化假设各模拟月等代表; 季节风为一阶"
        "谐波参数化, 搁浅概率为常数假设 — 本产品是相对风险排序, 非绝对通量预报.",
    ]
    return "\n".join(lines)


def multiyear_coastal_flux_climatology(
    my: dict,
    segments: dict[str, tuple[float, float, float, float]],
    quantiles: tuple[float, float] = (0.05, 0.95),
) -> dict:
    """多年岸段搁浅通量气候态: G3 岸段通量 × J1 年际 (L1).

    对 J1 输出逐年调用 `coastal_beaching_flux` 得 annual_flux[year][seg]
    (粒/年, 已按 G3 约定年化), 再逐岸段跨多年统计:

    - `mean_flux[seg]`: 多年平均年化通量 (岸段清漂优先级排序)
    - `q_low/q_high[seg]`: 年际分位区间
    - `peak_year[seg]`: 该段通量最高的年份 (平手取最早年; 全零 None)
    - `cv[seg]`: 年际变异系数 (mean>0 处 std/mean, 否则 0)

    Args:
        my: multiyear_seasonal_fate 输出
        segments: {岸段名: (lon_min, lon_max, lat_min, lat_max)}
        quantiles: (q_low, q_high), 各 ∈ [0, 1]

    Returns:
        {"n_years", "mean_flux", "q_low", "q_high", "peak_year", "cv",
         "annual_flux_by_year": {seg: {year: 通量}}, "conserved", "meta"}

    守恒: 逐年 coastal_beaching_flux 的 conserved 全 True (段内 + 段外 ==
    该年总搁浅); conserved 汇总为所有年份均守恒.

    诚实边界: 年化沿用 G3 约定 (各月等代表 ×12/月数); 段为几何 bbox;
    年际分位采样伪随机调制参数化, 非真实海洋年际分布; 计数为粒子数非质量.
    """
    q_lo, q_hi = quantiles
    if not (0.0 <= q_lo <= 1.0 and 0.0 <= q_hi <= 1.0):
        raise ValueError(f"quantiles 须 ∈ [0, 1], 得到 {quantiles}")

    scenarios = my["scenarios"]
    years = sorted(scenarios)
    if not years:
        raise ValueError("my['scenarios'] 为空")

    per_year_flux: dict[int, dict] = {}
    all_conserved = True
    for y in years:
        f = coastal_beaching_flux(scenarios[y], segments)
        per_year_flux[y] = f
        all_conserved = all_conserved and f["conserved"]

    annual_by_seg: dict[str, dict[int, float]] = {
        seg: {y: float(per_year_flux[y]["annual_flux"][seg]) for y in years}
        for seg in segments
    }

    mean_flux: dict[str, float] = {}
    q_low: dict[str, float] = {}
    q_high: dict[str, float] = {}
    peak_year: dict[str, int | None] = {}
    cv: dict[str, float] = {}
    for seg in segments:
        vals = np.array([annual_by_seg[seg][y] for y in years], dtype=np.float64)
        mean = float(vals.mean())
        mean_flux[seg] = mean
        q_low[seg] = float(np.quantile(vals, q_lo))
        q_high[seg] = float(np.quantile(vals, q_hi))
        cv[seg] = float(vals.std() / mean) if mean > 0 else 0.0
        peak_year[seg] = years[int(np.argmax(vals))] if vals.max() > 0 else None

    return {
        "n_years": len(years),
        "mean_flux": mean_flux,
        "q_low": q_low,
        "q_high": q_high,
        "peak_year": peak_year,
        "cv": cv,
        "annual_flux_by_year": annual_by_seg,
        "conserved": bool(all_conserved),
        "meta": {
            "years": years,
            "segments": {k: list(v) for k, v in segments.items()},
            "quantiles": [float(q_lo), float(q_hi)],
            "honest_boundary": (
                "annualization follows G3 (each simulated month equally "
                "representative, x12/n_months); geometric bbox segments; "
                "interannual quantiles sample the pseudo-random modulation "
                "parameterization; counts are particle numbers, not mass"
            ),
        },
    }


def format_multiyear_flux_climatology_markdown(
    clim: dict,
    title: str = "多年岸段搁浅通量气候态",
) -> str:
    """把 multiyear_coastal_flux_climatology 渲染为 markdown 报告段 (L1)."""
    lines = [f"## {title} ({clim['n_years']} 年)", ""]
    lines.append("| 岸段 | 多年均值 (粒/年) | 分位区间 | 年际 CV | 峰值年 |")
    lines.append("|---|---|---|---|---|")
    for seg in clim["mean_flux"]:
        peak = clim["peak_year"][seg]
        lines.append(
            f"| {seg} | {clim['mean_flux'][seg]:.0f} "
            f"| {clim['q_low'][seg]:.0f}–{clim['q_high'][seg]:.0f} "
            f"| {clim['cv'][seg]:.2f} | {peak if peak is not None else '—'} |"
        )
    lines += [
        "",
        f"逐年守恒: {'是' if clim['conserved'] else '否'}.",
        "",
        f"> 诚实边界: {clim['meta']['honest_boundary']}",
    ]
    return "\n".join(lines)


def trend_coastal_flux_slope(
    tr: dict,
    segments: dict[str, tuple[float, float, float, float]],
) -> dict:
    """岸段搁浅通量趋势斜率: P1 趋势情景 × L1 岸段通量 (T1).

    对 P1 输出逐年调用 `coastal_beaching_flux` 得 annual_flux[year][seg]
    (粒/年, 已按 G3 约定年化), 再逐岸段对年份做最小二乘回归 →
    `slope[seg]` (粒/年²): > 0 = 该段通量随年代增多 (恶化). 回答"趋势
    情景下哪段岸的通量恶化最快".

    Args:
        tr: trend_multiyear_fate (或任意 multiyear_seasonal_fate) 输出
        segments: {岸段名: (lon_min, lon_max, lat_min, lat_max)}

    Returns:
        {"slope": {seg: 最小二乘斜率 (全零段记 0)},
         "annual_flux_by_year": {seg: {year: 通量}},
         "worst_segment": 斜率最大的段 (无正斜率则 None),
         "conserved": 逐年守恒汇总, "meta"}

    诚实边界: 年化沿用 G3 约定 (各月等代表 ×12/月数); 段为几何 bbox;
    逐段斜率是描述性最小二乘 (n_years 通常 <10, 自由度低, 不做显著性
    推断); trend 为人为线性参数化; 计数为粒子数非质量.
    """
    scenarios = tr["scenarios"]
    years = sorted(scenarios)
    if not years:
        raise ValueError("tr['scenarios'] 为空")

    per_year_flux: dict[int, dict] = {}
    all_conserved = True
    for y in years:
        f = coastal_beaching_flux(scenarios[y], segments)
        per_year_flux[y] = f
        all_conserved = all_conserved and f["conserved"]

    annual_by_seg: dict[str, dict[int, float]] = {
        seg: {y: float(per_year_flux[y]["annual_flux"][seg]) for y in years}
        for seg in segments
    }

    slope: dict[str, float] = {}
    for seg in segments:
        vals = np.array([annual_by_seg[seg][y] for y in years], dtype=np.float64)
        if len(years) >= 2 and vals.max() > 0:
            slope[seg] = _centered_year_slope(years, vals)
        else:
            slope[seg] = 0.0

    positive = {s: v for s, v in slope.items() if v > 0}
    worst_segment = max(positive, key=positive.get) if positive else None

    return {
        "slope": slope,
        "annual_flux_by_year": annual_by_seg,
        "worst_segment": worst_segment,
        "conserved": bool(all_conserved),
        "meta": {
            "years": years,
            "segments": {k: list(v) for k, v in segments.items()},
            "trend": tr.get("meta", {}).get("trend"),
            "honest_boundary": (
                "annualization follows G3 (each simulated month equally "
                "representative, x12/n_months); geometric bbox segments; "
                "per-segment slope is descriptive least squares (low df, "
                "no significance testing); trend is a prescribed linear "
                "parameterization; counts are particle numbers, not mass"
            ),
        },
    }


def ensemble_seasonal_fate(
    field,
    sources,
    year: int,
    horizon_days: float,
    months: list[int] | None = None,
    cfg: EnsembleConfig | None = None,
    windage: float = 0.03,
    monsoon_kwargs: dict | None = None,
    seed: int = 42,
    spread_deg: float = 0.05,
    **fate_kwargs,
) -> dict:
    """集合化季节归趋 (G4: G1 × W3 融合) — 搁浅份额的参数不确定性区间.

    对每个释放月, 用 W3 `EnsembleConfig.member_params` 生成 N 个扰动物理
    成员 (windage/扩散相对扰动 + 成员种子偏移), 各跑一次季节化长期归趋,
    得到该月搁浅份额的**成员分布** → 中位数 + 分位区间. 回答"季节搁浅
    份额对物理参数不确定性有多敏感".

    退化性质 (测试保证): n_members=1 且零扰动 → 成员搁浅份额与确定性
    `monthly_release_fate_scenarios` 逐位一致 (成员 0 seed_offset=0).

    Args:
        field, sources, year, horizon_days, months, windage, monsoon_kwargs,
        seed, spread_deg, **fate_kwargs: 同 monthly_release_fate_scenarios
        cfg: W3 集合配置 (默认 EnsembleConfig(n_members=4))

    Returns:
        {"monthly_median": {month: 成员中位搁浅份额},
         "monthly_q": {month: {q: 分位值}},
         "monthly_members": {month: [逐成员份额]},
         "season_median": {季节: 该季各月中位份额均值},
         "annual_median": 全年中位均值,
         "spread_index": 成员离散度指标 (各月 IQR 的均值),
         "meta": {...}}
    """
    if months is None:
        months = list(range(1, 13))
    cfg = cfg or EnsembleConfig(n_members=4)
    base_K = fate_kwargs.get("eddy_diffusivity", 0.0)

    monthly_members: dict[int, list[float]] = {}
    for m in months:
        start_unix = float(pd.Timestamp(year=year, month=m, day=15).timestamp())
        p0 = _particles_from_sources(sources, start_unix, seed, spread_deg)
        member_fracs: list[float] = []
        for i in range(cfg.n_members):
            p = cfg.member_params(i, windage, base_K)
            fs = run_seasonal_long_term_fate(
                field,
                p0,
                start_unix,
                horizon_days,
                windage=p["windage"],
                monsoon_kwargs=monsoon_kwargs,
                seed=seed + p["seed_offset"],
                eddy_diffusivity=p["eddy_diffusivity"],
                **{k: v for k, v in fate_kwargs.items() if k != "eddy_diffusivity"},
            )
            member_fracs.append(fs.beached_fraction_final)
        monthly_members[m] = member_fracs

    monthly_median = {m: float(np.median(v)) for m, v in monthly_members.items()}
    monthly_q = {
        m: {q: float(np.quantile(v, q)) for q in (0.25, 0.75)}
        for m, v in monthly_members.items()
    }

    season_median: dict[str, float] = {}
    for season, season_months in SEASON_DEF.items():
        sel = [monthly_median[m] for m in months if m in season_months]
        if sel:
            season_median[season] = float(np.mean(sel))

    all_med = list(monthly_median.values())
    annual_median = float(np.mean(all_med)) if all_med else 0.0
    iqr = [monthly_q[m][0.75] - monthly_q[m][0.25] for m in months]
    spread_index = float(np.mean(iqr)) if iqr else 0.0

    return {
        "monthly_median": monthly_median,
        "monthly_q": monthly_q,
        "monthly_members": monthly_members,
        "season_median": season_median,
        "annual_median": annual_median,
        "spread_index": spread_index,
        "meta": {
            "months": months,
            "n_members": cfg.n_members,
            "windage_rel_spread": cfg.windage_rel_spread,
            "diffusivity_rel_spread": cfg.diffusivity_rel_spread,
            "honest_boundary": (
                "ensemble perturbs windage/diffusivity only (parameter "
                "uncertainty), not current-field or model-structure error; "
                "seasonal wind is a first-harmonic parameterization"
            ),
        },
    }


def ensemble_multiyear_fate(
    field,
    sources,
    start_year: int,
    n_years: int,
    horizon_days: float,
    months: list[int] | None = None,
    eps: float = 0.3,
    cfg: EnsembleConfig | None = None,
    windage: float = 0.03,
    monsoon_kwargs: dict | None = None,
    seed: int = 42,
    spread_deg: float = 0.05,
    **fate_kwargs,
) -> dict:
    """多年集合预报 + 年际/参数方差分解 (N1: G4 × J1 融合).

    对每个集合成员 i (W3 `EnsembleConfig.member_params` 扰动 windage/扩散
    + 成员种子偏移) 各跑一次完整 J1 `multiyear_seasonal_fate`, 得到
    成员 × 年的年度搁浅份额矩阵, 再把总不确定性分解为两个来源:

    - **年际变率** interannual_var: 成员中位 (逐年) 的跨多年方差 —
      "该担心哪一年"
    - **参数不确定性** param_var: 各年成员方差的均值 —
      "该担心参数没标定好"
    - variance_ratio = interannual / (interannual + param) ∈ [0, 1],
      > 0.5 = 年际主导, < 0.5 = 参数主导.

    退化性质 (测试保证): n_members=1 零扰动 → 成员 0 seed_offset=0,
    annual_median 与确定性 multiyear_seasonal_fate 逐位一致, param_var=0.

    Args:
        field, sources, start_year, n_years, horizon_days, months, eps,
        windage, monsoon_kwargs, seed, spread_deg, **fate_kwargs:
            同 multiyear_seasonal_fate
        cfg: W3 集合配置 (默认 EnsembleConfig(n_members=4))

    Returns:
        {"annual_median": {year: 成员中位年度份额},
         "annual_q": {year: {0.25/0.75: 成员分位}},
         "member_annual": {member_i: {year: 份额}},
         "interannual_var", "param_var", "variance_ratio",
         "meta": {...}}

    诚实边界: 成员只扰动 windage/扩散 (参数不确定性), 不含流场/模型
    结构误差; 年际为伪随机调制参数化; 方差分解是描述性样本方差
    (ddof=0), 不是统计推断.
    """
    cfg = cfg or EnsembleConfig(n_members=4)

    member_annual: dict[int, dict[int, float]] = {}
    for i in range(cfg.n_members):
        p = cfg.member_params(i, windage, fate_kwargs.get("eddy_diffusivity", 0.0))
        my = multiyear_seasonal_fate(
            field,
            sources,
            start_year=start_year,
            n_years=n_years,
            horizon_days=horizon_days,
            months=months,
            eps=eps,
            windage=p["windage"],
            monsoon_kwargs=monsoon_kwargs,
            seed=seed + p["seed_offset"],
            spread_deg=spread_deg,
            **{k: v for k, v in fate_kwargs.items() if k != "eddy_diffusivity"},
            eddy_diffusivity=p["eddy_diffusivity"],
        )
        member_annual[i] = my["annual_beached_by_year"]

    years = sorted(next(iter(member_annual.values())))
    arr = np.array(
        [[member_annual[i][y] for y in years] for i in range(cfg.n_members)],
        dtype=np.float64,
    )  # (n_members, n_years)

    med = arr.mean(axis=0)  # 成员均值逐年 (中位口径见 annual_q)
    annual_median = {y: float(np.median(arr[:, j])) for j, y in enumerate(years)}
    annual_q = {
        y: {
            0.25: float(np.quantile(arr[:, j], 0.25)),
            0.75: float(np.quantile(arr[:, j], 0.75)),
        }
        for j, y in enumerate(years)
    }

    interannual_var = float(np.var(med))  # 成员均值的跨多年方差
    param_var = float(np.mean(np.var(arr, axis=0)))  # 各年成员方差的均值
    total = interannual_var + param_var
    variance_ratio = interannual_var / total if total > 0 else 0.0

    return {
        "annual_median": annual_median,
        "annual_q": annual_q,
        "member_annual": member_annual,
        "interannual_var": interannual_var,
        "param_var": param_var,
        "variance_ratio": variance_ratio,
        "meta": {
            "years": years,
            "n_members": cfg.n_members,
            "eps": eps,
            "windage_rel_spread": cfg.windage_rel_spread,
            "diffusivity_rel_spread": cfg.diffusivity_rel_spread,
            "honest_boundary": (
                "members perturb windage/diffusivity only (parameter "
                "uncertainty), not current-field or model-structure error; "
                "interannual is pseudo-random modulation; variance "
                "decomposition is descriptive sample variance (ddof=0), "
                "not statistical inference"
            ),
        },
    }


def _centered_year_slope(years, vals) -> float:
    """年份轴一阶最小二乘斜率 — 中心化闭式解 (AJ 数值稳定性修复).

    np.polyfit(years, vals, 1) 直接用原始年份 (2000+) 时 Vandermonde
    病态: 精确的零斜率会染上 ~1e-15 浮点噪声 (依赖升级扰动最后一位即
    可让噪声翻正, 凭空产生"恶化格/正趋势"). 中心化后数学等价、数值
    精确: 整数计数的斜率精确量化于 1/Σ(y-ȳ)².

    Returns:
        斜率 (float); len < 2 或分母为 0 时返回 0.0.
    """
    ys = np.asarray(years, dtype=np.float64)
    v = np.asarray(vals, dtype=np.float64)
    if len(ys) < 2:
        return 0.0
    yc = ys - ys.mean()
    den = float(np.dot(yc, yc))
    if den <= 0.0:
        return 0.0
    return float(np.dot(yc, v - v.mean())) / den


def _demo() -> int:
    """季节化长期归趋 demo: 合成东海岸 + 季风, 12 月情景 → 季节输运 + 岸段通量.

    回答的问题 (诚实边界): 季风参数化如何改变长期搁浅归宿与去向的季节
    分布 — 不声称对真实海洋的季节归趋预报. 运行:
        python -m flotsam_pipeline.seasonal_fate
    """
    import pandas as pd
    import xarray as xr

    from .models import ReleaseSource
    from .numpy_advector import CurrentField2D

    # 合成东海岸: lon>123 陆地, 弱东向背景流
    lon = np.linspace(120, 125, 51)
    lat = np.linspace(29, 34, 51)
    U = np.full((len(lat), len(lon)), 0.03)
    V = np.zeros_like(U)
    land = lon > 123.0
    U[:, land] = np.nan
    V[:, land] = np.nan
    times = pd.date_range("2000-01-01", periods=3, freq="D").values
    ds = xr.Dataset(
        {
            "U": (["lat", "lon", "time"], np.repeat(U[:, :, None], 3, axis=2)),
            "V": (["lat", "lon", "time"], np.repeat(V[:, :, None], 3, axis=2)),
        },
        coords={"lon": lon, "lat": lat, "time": times},
    )
    field = CurrentField2D(ds)
    sources = [ReleaseSource(lon=122.0, lat=31.5, n_particles=200, label="demo")]

    print("Flotsam 季节化长期归趋 demo (合成东海岸 + 一阶谐波季风)")
    print("=" * 64)
    sc = monthly_release_fate_scenarios(
        field,
        sources,
        year=2000,
        horizon_days=60,
        windage=0.03,
        monsoon_kwargs={"monsoon_u": 6.0, "monsoon_v": 2.5},
        dt_s=6 * 3600,
        save_every=20,
        p_beach=0.8,
        seed=42,
    )
    agg = aggregate_seasonal_fate(sc)
    print(f"情景数: {len(sc)} (逐月), 年度平均搁浅份额 {agg['annual_beached']:.2%}")
    print(f"季节性搁浅指数 (月间变异系数): {agg['seasonality_index']:.3f}")
    print(f"搁浅峰值月: {agg['peak_month']} 月")
    for s in ("winter", "spring", "summer", "autumn"):
        if s in agg["season_beached"]:
            print(f"  {s:7s} 搁浅份额: {agg['season_beached'][s]:.2%}")

    # 季节跨盆地输运
    basins = {
        "nearshore": (122.0, 123.4, 29.0, 34.0),
        "offshore": (120.0, 122.0, 29.0, 34.0),
    }
    tr = seasonal_basin_transport(sc, basins)
    print("\n季节跨盆地输运 (主导 dest):")
    for s, dom in tr["dominant_dest"].items():
        for o, d in dom.items():
            print(f"  {s:7s} {o} → {d}")

    # 岸段搁浅通量
    segments = {
        "north_shore": (122.0, 123.4, 32.0, 34.5),
        "south_shore": (122.0, 123.4, 28.5, 32.0),
    }
    flux = coastal_beaching_flux(sc, segments)
    print("\n" + format_beaching_flux_markdown(flux))
    print("=" * 64)
    print("诚实边界: 季节风为一阶谐波参数化 + 海流稳态 + 搁浅常数假设;")
    print("本产品度量季风参数对长期归宿的影响, 非真实海洋季节归趋预报.")
    return 0
