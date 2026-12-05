"""
seasonal_validation — 季节漂移信号 vs 真实 NOAA 浮标 (N1)
==========================================================

把 W16 的参数化季风风 (seasonal.seasonal_wind_u_v) 与**真实漂流浮标**
观测到的表层漂移季节循环做客观对比, 回答一个界定清楚的问题:

    "参数化季风能否再现真实浮标观测到的表层漂移**季节反转**?"

方法 (不虚构对真实海洋的绝对技巧, 只测季节形态):
1. 把浮标轨迹切成短时增量 (≤ max_dt_h), 换算成 m/s 等效速度;
   只保留落在指定纬度带内的增量 (季风带聚焦).
2. 按季节 (增量时刻所在月份) 求平均 (u, v) → 观测季节循环.
3. 取观测 u 的**季节异常** (各季均值 − 全年均值), 与模型的**季节风异常**
   形态做 Pearson 相关. 模型风异常 ∝ −s(t)·m(lat) (s=季节谐波, 冬 +1),
   故对比参考取模型在四季中心的归一化 u 风异常.

为什么只比"季节异常形态"而不比绝对速度:
- 浮标速度 = 洋流 + windage×风 + ...; 绝对幅值取决于未知的 windage 与
  洋流贡献, 不是季风模型声称要预测的量.
- 季风模型声称的是**季节反转的相位与相对强弱** — 用归一化异常相关来测,
  幅值自由度 (monsoon_u) 被消去, 结果对 windage 取值不敏感.

诚实边界:
- 浮标以洋流输运为主, 风漂只是其中一项; 相关系数度量的是"参数化季风
  解释观测季节循环的比例", 不是预报技巧的完整上界.
- 需要网络拉 ERDDAP (fetch_gdp_drifters); 无网络时本模块的纯函数部分
  (增量切分/季节平均/相关) 仍可离线对合成或缓存轨迹使用.
"""

from __future__ import annotations

import numpy as np

from .geo import KM_PER_DEG_LAT
from .seasonal import SEASON_DEF, seasonal_factor

# 纬度→米 / 经度→米 (赤道), 与内核 geography 一致的近似
M_PER_DEG_LAT = KM_PER_DEG_LAT * 1000.0


def _month_to_season(season_def: dict[str, list[int]] | None = None) -> dict[int, str]:
    """{月份: 季节名} 反查表."""
    sd = season_def or SEASON_DEF
    out: dict[int, str] = {}
    for season, months in sd.items():
        for m in months:
            out[m] = season
    return out


def drifter_velocity_increments(
    tracks,
    lat_min: float | None = None,
    lat_max: float | None = None,
    max_dt_h: float = 12.0,
) -> dict[str, np.ndarray]:
    """把浮标轨迹切成短时增量, 换算 m/s 等效速度.

    对每条轨迹的相邻点对 (i, i+1): dt = t[i+1]−t[i]; 丢弃 dt≤0 或
    dt>max_dt_h 的段 (定位跳变/大间隙). 位移换算:
        v_ms = Δlat · M_PER_DEG_LAT / dt
        u_ms = Δlon · M_PER_DEG_LAT · cos(lat_i) / dt

    Args:
        tracks: DrifterTrack 列表 (含 .time/.lon/.lat, unix 秒升序)
        lat_min/lat_max: 只保留起点纬度落在该带内的增量 (季风带聚焦);
            None = 不过滤
        max_dt_h: 单段最大时长 (小时), 超过视为间隙丢弃

    Returns:
        {"t": (N,) unix 秒 (段起点时刻), "u_ms": (N,), "v_ms": (N,),
         "lat": (N,) 段起点纬度}
    """
    max_dt_s = max_dt_h * 3600.0
    ts, us, vs, lats = [], [], [], []
    for tr in tracks:
        t = np.asarray(tr.time, dtype=np.float64)
        lon = np.asarray(tr.lon, dtype=np.float64)
        lat = np.asarray(tr.lat, dtype=np.float64)
        if len(t) < 2:
            continue
        for i in range(len(t) - 1):
            dt = t[i + 1] - t[i]
            if dt <= 0 or dt > max_dt_s:
                continue
            if lat_min is not None and lat[i] < lat_min:
                continue
            if lat_max is not None and lat[i] > lat_max:
                continue
            dlat = lat[i + 1] - lat[i]
            dlon = lon[i + 1] - lon[i]
            v_ms = dlat * M_PER_DEG_LAT / dt
            u_ms = dlon * M_PER_DEG_LAT * np.cos(np.deg2rad(lat[i])) / dt
            ts.append(t[i])
            us.append(u_ms)
            vs.append(v_ms)
            lats.append(lat[i])
    return {
        "t": np.asarray(ts, dtype=np.float64),
        "u_ms": np.asarray(us, dtype=np.float64),
        "v_ms": np.asarray(vs, dtype=np.float64),
        "lat": np.asarray(lats, dtype=np.float64),
    }


def seasonal_mean_velocity(
    increments: dict[str, np.ndarray],
    season_def: dict[str, list[int]] | None = None,
) -> dict[str, dict]:
    """按季节求平均 (u, v) 速度 → 观测季节循环.

    Args:
        increments: drifter_velocity_increments 的输出
        season_def: 季节定义 (默认 SEASON_DEF)

    Returns:
        {季节名: {"u_ms": 均值, "v_ms": 均值, "n": 增量数}}
        (无增量的季节不出现在结果里)
    """
    import pandas as pd

    m2s = _month_to_season(season_def)
    t = increments["t"]
    u = increments["u_ms"]
    v = increments["v_ms"]
    out: dict[str, dict] = {}
    if len(t) == 0:
        return out
    months = np.array([pd.Timestamp(float(x), unit="s").month for x in t], dtype=int)
    for season in season_def or SEASON_DEF:
        mask = np.array([m2s.get(m) == season for m in months], dtype=bool)
        n = int(mask.sum())
        if n == 0:
            continue
        out[season] = {
            "u_ms": float(np.mean(u[mask])),
            "v_ms": float(np.mean(v[mask])),
            "n": n,
        }
    return out


def model_seasonal_u_anomaly(
    lat: float,
    lon: float,
    year: int,
    season_def: dict[str, list[int]] | None = None,
    monsoon_u: float = 2.0,
    monsoon_center_lat: float = 25.0,
    monsoon_width_lat: float = 15.0,
) -> dict[str, float]:
    """模型在各季节中心的归一化 u 风异常 (形态参考).

    在每季的"中间月 15 日"取时刻, 计算季节谐波 s 与纬度权重 m,
    返回 −s·m (即 u 风异常的形状, 幅值 monsoon_u 被提出, 便于归一化对比).

    Returns:
        {季节名: −s·m} (冬 s=+1 → 负异常, 与向东为正约定一致)
    """
    import pandas as pd

    sd = season_def or SEASON_DEF
    out: dict[str, float] = {}
    m = float(np.exp(-(((lat - monsoon_center_lat) / monsoon_width_lat) ** 2)))
    for season, months in sd.items():
        mid_month = months[len(months) // 2]
        ts = pd.Timestamp(year=year, month=mid_month, day=15).timestamp()
        s = float(seasonal_factor(np.array([ts]))[0])
        out[season] = -s * m
    return out


def seasonal_reversal_skill(
    observed_seasonal: dict[str, dict],
    model_anomaly: dict[str, float],
) -> dict:
    """观测 u 季节异常 vs 模型 u 风异常形态的 Pearson 相关 + 符号一致率.

    观测异常 = 各季 u_ms − 四季 u_ms 均值 (去掉全年平均流). 与模型
    −s·m 形态对比. 相关 >0 且显著 = 季风模型捕捉到观测的季节反转方向.

    Args:
        observed_seasonal: seasonal_mean_velocity 输出 (须含 ≥3 季)
        model_anomaly: model_seasonal_u_anomaly 输出

    Returns:
        {"correlation": r, "sign_agreement": 符号一致季数/总季数,
         "n_seasons": 参与季数, "observed_anomaly": {季: 异常},
         "model_anomaly": {季: 值}}
    """
    seasons = [s for s in observed_seasonal if s in model_anomaly]
    if len(seasons) < 3:
        raise ValueError(f"季节数不足 (需 ≥3, 实得 {len(seasons)}): {seasons}")
    obs_u = np.array([observed_seasonal[s]["u_ms"] for s in seasons])
    mod = np.array([model_anomaly[s] for s in seasons])
    obs_anom = obs_u - obs_u.mean()

    if obs_anom.std() < 1e-15 or mod.std() < 1e-15:
        r = 0.0
    else:
        r = float(np.corrcoef(obs_anom, mod)[0, 1])
    sign_agree = float(np.mean(np.sign(obs_anom) == np.sign(mod)))
    return {
        "correlation": r,
        "sign_agreement": sign_agree,
        "n_seasons": len(seasons),
        "observed_anomaly": {s: float(a) for s, a in zip(seasons, obs_anom)},
        "model_anomaly": {s: float(model_anomaly[s]) for s in seasons},
    }


def validate_seasonal_against_drifters(
    tracks,
    lat: float,
    lon: float,
    year: int,
    lat_band: tuple[float, float] | None = None,
    max_dt_h: float = 12.0,
    season_def: dict[str, list[int]] | None = None,
    monsoon_u: float = 2.0,
    monsoon_center_lat: float = 25.0,
    monsoon_width_lat: float = 15.0,
) -> dict:
    """一站式: 浮标轨迹 → 季节平均 → 与季风模型对比.

    Args:
        tracks: DrifterTrack 列表
        lat, lon: 模型评估点 (通常取季风带代表点)
        year: 模型参考年 (季节谐波是年循环, 年份仅定时刻)
        lat_band: (lat_min, lat_max) 浮标增量纬度带; None = 不过滤

    Returns:
        {"skill": seasonal_reversal_skill 输出,
         "observed_seasonal": 各季 (u,v,n),
         "n_increments": 用于统计的增量总数,
         "honest_boundary": str}
    """
    lat_min = lat_band[0] if lat_band else None
    lat_max = lat_band[1] if lat_band else None
    inc = drifter_velocity_increments(
        tracks, lat_min=lat_min, lat_max=lat_max, max_dt_h=max_dt_h
    )
    obs = seasonal_mean_velocity(inc, season_def)
    model = model_seasonal_u_anomaly(
        lat,
        lon,
        year,
        season_def,
        monsoon_u=monsoon_u,
        monsoon_center_lat=monsoon_center_lat,
        monsoon_width_lat=monsoon_width_lat,
    )
    skill = seasonal_reversal_skill(obs, model)
    return {
        "skill": skill,
        "observed_seasonal": obs,
        "n_increments": int(len(inc["t"])),
        "honest_boundary": (
            "correlation measures how much of the observed seasonal drift "
            "cycle the parametric monsoon explains; drifters are "
            "current-dominated, so this is a component, not full skill"
        ),
    }
