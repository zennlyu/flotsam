"""
recovery_records — 真实投放实验回收记录口径与命中率统计 (Wave AE)
=================================================================

回收记录的统计口径 (软件侧, 见 docs/TECHNICAL_ROUTE.md).
本模块只汇总已有记录, 不控制打捞装置:
对每件投放物记录回收时刻/位置/方式/状态/质量, 并计算三个核心叙事指标:

1. **回收率** (分类别) = 回收件数 / 投放件数
2. **预测命中率** = 落在模型预测高概率区 (top-Y% 格) 内被回收的件数占比
   — "用系统选址、在预测区回收"的直接证据
3. **实测 windage vs 文献先验** 对照 (拟合本身在
   windage_field_experiment.py, 本模块只做对照表)

诚实边界:
- 命中率的分母是**已回收**件数 (丢失件无法判定落点); 丢失率高时
  命中率有幸存者偏差, 报告同时给出丢失率供判读
- "top-Y% 概率格"用释放时刻概率场的格点分位数定义; 概率场须与实验
  同海域同口径 (同化前/后由使用者选择, 记录在 meta)
- 随机基线 = Y% (若回收位置与概率场无关, 落在 top-Y% 区的期望占比即 Y%);
  显著性用二项检验的精确 p 值 (纯 numpy 实现, 无 scipy)
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

SCHEMA = "flotsam.recovery-records/v1"

# 回收方式 (提案 §3.4)
RECOVERY_TYPES = ("intercepted", "beached_collected", "lost", "other")
# 物体状态
CONDITIONS = ("intact", "fragmented", "fouled", "unknown")


@dataclass
class RecoveryRecord:
    """单件投放物的回收记录 (提案 §3.4 字段表).

    Attributes:
        object_id: 物体唯一标识
        particle_class: 类别键 (对齐 particle_classes.py: film/fragment/
            pellet/macro, 或实验自定义)
        release_t / release_lon / release_lat: 投放时刻 (unix s) 与位置
        recovery_type: intercepted=海上拦截回收 / beached_collected=搁浅
            岸段捡拾 / lost=丢失 / other
        recovery_t / recovery_lon / recovery_lat: 回收时刻与位置
            (lost 时取最后有效定位, 并在 note 说明)
        condition: intact/fragmented/fouled/unknown
        mass_g: 回收质量 (g); lost 时为 None
        note: 自由备注
    """

    object_id: str
    particle_class: str
    release_t: float
    release_lon: float
    release_lat: float
    recovery_type: str
    recovery_t: float | None = None
    recovery_lon: float | None = None
    recovery_lat: float | None = None
    condition: str = "unknown"
    mass_g: float | None = None
    note: str = ""

    def __post_init__(self):
        if self.recovery_type not in RECOVERY_TYPES:
            raise ValueError(
                f"recovery_type {self.recovery_type!r} 不在 {RECOVERY_TYPES}"
            )
        if self.condition not in CONDITIONS:
            raise ValueError(f"condition {self.condition!r} 不在 {CONDITIONS}")
        if self.mass_g is not None and self.mass_g < 0:
            raise ValueError(f"mass_g 须非负, 得到 {self.mass_g}")
        recovered = self.recovery_type in ("intercepted", "beached_collected")
        if recovered and (self.recovery_lon is None or self.recovery_lat is None):
            raise ValueError(
                f"{self.object_id}: 已回收物体须有回收位置 (recovery_lon/lat)"
            )


def records_to_json(
    records: list[RecoveryRecord],
    path: str | Path | None = None,
    meta: dict | None = None,
) -> str:
    """回收记录 → JSON (schema v1); 给定 path 时写文件."""
    d = {
        "schema": SCHEMA,
        "n_records": len(records),
        "records": [asdict(r) for r in records],
        "meta": meta or {},
    }
    text = json.dumps(d, ensure_ascii=False, indent=2)
    if path is not None:
        Path(path).write_text(text, encoding="utf-8")
    return text


def records_from_json(text: str | Path) -> list[RecoveryRecord]:
    """JSON → RecoveryRecord 列表 (校验 schema 与字段)."""
    raw = Path(text).read_text("utf-8") if isinstance(text, Path) else text
    d = json.loads(raw)
    if d.get("schema") != SCHEMA:
        raise ValueError(f"schema 须为 {SCHEMA}, 得到 {d.get('schema')!r}")
    out = []
    for i, r in enumerate(d.get("records", [])):
        try:
            out.append(RecoveryRecord(**r))
        except (TypeError, ValueError) as e:
            raise ValueError(f"回收记录 #{i} 无效: {e}") from e
    return out


def recovery_rate_by_class(records: list[RecoveryRecord]) -> dict:
    """分类别回收率.

    Returns:
        {class: {n_deployed, n_recovered, n_lost, rate}} + "_overall" 键
    """
    out: dict[str, dict] = {}
    classes = sorted({r.particle_class for r in records})
    for cls in classes:
        rs = [r for r in records if r.particle_class == cls]
        n_rec = sum(
            1 for r in rs if r.recovery_type in ("intercepted", "beached_collected")
        )
        n_lost = sum(1 for r in rs if r.recovery_type == "lost")
        out[cls] = {
            "n_deployed": len(rs),
            "n_recovered": n_rec,
            "n_lost": n_lost,
            "rate": n_rec / len(rs) if rs else 0.0,
        }
    n_all = len(records)
    n_rec_all = sum(
        1 for r in records if r.recovery_type in ("intercepted", "beached_collected")
    )
    out["_overall"] = {
        "n_deployed": n_all,
        "n_recovered": n_rec_all,
        "n_lost": sum(1 for r in records if r.recovery_type == "lost"),
        "rate": n_rec_all / n_all if n_all else 0.0,
    }
    return out


def predicted_zone_mask(prob: np.ndarray, top_pct: float) -> np.ndarray:
    """概率场 → top-Y% 高概率区布尔掩码.

    Args:
        prob: (lat, lon) 概率场 (可含 NaN 陆地)
        top_pct: 顶部百分比 ∈(0, 100] (按**非 NaN 格**计数)

    Returns:
        bool 掩码 (NaN 格为 False)
    """
    if not (0.0 < top_pct <= 100.0):
        raise ValueError(f"top_pct 须在 (0, 100], 得到 {top_pct}")
    prob = np.asarray(prob, dtype=np.float64)
    valid = ~np.isnan(prob)
    if not valid.any():
        raise ValueError("概率场全为 NaN")
    threshold = np.nanpercentile(prob, 100.0 - top_pct)
    return valid & (prob >= threshold)


def _point_in_mask(
    lon: float,
    lat: float,
    mask: np.ndarray,
    lon_grid: np.ndarray,
    lat_grid: np.ndarray,
) -> bool:
    """点是否落在掩码内 (最近邻格点分配, 与 beaching_validation 同口径)."""
    i = int(np.argmin(np.abs(lat_grid - lat)))
    j = int(np.argmin(np.abs(lon_grid - lon)))
    return bool(mask[i, j])


def _binom_sf_two_tailed_min(k: int, n: int, p: float) -> float:
    """二项分布精确双尾 p 值 (最小尾法, 纯 numpy).

    P(X ≥ k) 与 P(X ≤ k) 中较小者的 2 倍 (截断到 1)。n 小时精确,
    n 大时用对数空间求和避免下溢。
    """
    if n <= 0:
        return 1.0
    log_terms = np.array(
        [
            (
                math.lgamma(n + 1)
                - math.lgamma(i + 1)
                - math.lgamma(n - i + 1)
                + i * math.log(p)
                + (n - i) * math.log(1 - p)
                if 0.0 < p < 1.0
                else (
                    0.0 if (i == n and p == 1.0) or (i == 0 and p == 0.0) else -np.inf
                )
            )
            for i in range(n + 1)
        ]
    )
    terms = np.exp(log_terms - log_terms.max())
    terms /= terms.sum()
    cdf = np.cumsum(terms)
    p_le = cdf[k]
    p_ge = 1.0 - (cdf[k - 1] if k > 0 else 0.0)
    return float(min(1.0, 2.0 * min(p_le, p_ge)))


def prediction_hit_rate(
    records: list[RecoveryRecord],
    prob: np.ndarray,
    lon_grid: np.ndarray,
    lat_grid: np.ndarray,
    top_pct: float = 20.0,
) -> dict:
    """预测命中率: 已回收件中落在模型 top-Y% 概率区的占比 + 二项显著性.

    Args:
        records: 回收记录 (只用 intercepted/beached_collected 件)
        prob, lon_grid, lat_grid: 释放时刻概率场与格点坐标
        top_pct: 高概率区定义 (默认 top-20%)

    Returns:
        dict: n_recovered, n_hits, hit_rate, top_pct, random_baseline
        (= top_pct/100), binom_p_value (命中率 > 基线的双尾检验),
        honest_boundary
    """
    mask = predicted_zone_mask(prob, top_pct)
    rec = [
        r for r in records if r.recovery_type in ("intercepted", "beached_collected")
    ]
    n = len(rec)
    hits = sum(
        1
        for r in rec
        if _point_in_mask(r.recovery_lon, r.recovery_lat, mask, lon_grid, lat_grid)
    )
    baseline = top_pct / 100.0
    p_val = _binom_sf_two_tailed_min(hits, n, baseline) if n else None
    return {
        "n_recovered": n,
        "n_hits": hits,
        "hit_rate": hits / n if n else None,
        "top_pct": top_pct,
        "random_baseline": baseline,
        "binom_p_value": p_val,
        "honest_boundary": (
            "分母仅含已回收件 (丢失件无法判定落点, 幸存者偏差见丢失率); "
            "随机基线 = top_pct/100; p 值为二项精确双尾检验 (最小尾法); "
            "概率场口径 (同化前/后) 须记录在实验 meta"
        ),
    }


def windage_prior_comparison(
    by_class_fits: dict[str, dict],
    priors: dict[str, float],
) -> dict:
    """实测 windage (fit_windage_campaign 的 by_class) vs 文献先验对照表.

    Args:
        by_class_fits: {class: {median, q25, q75, n_objects, ...}}
        priors: {class: 文献先验 windage} (如 particle_classes.py 代表值)

    Returns:
        {class: {prior, measured_median, q25, q75, n_objects, deviation}}
        deviation = measured_median − prior (None 若实测缺失)
    """
    out = {}
    for cls in sorted(set(priors) | set(by_class_fits)):
        fit = by_class_fits.get(cls, {})
        med = fit.get("median")
        out[cls] = {
            "prior": priors.get(cls),
            "measured_median": med,
            "q25": fit.get("q25"),
            "q75": fit.get("q75"),
            "n_objects": fit.get("n_objects", 0),
            "deviation": (
                (med - priors[cls]) if (med is not None and cls in priors) else None
            ),
        }
    return out
