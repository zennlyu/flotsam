"""
⑬ particle_classes — 粒子分类 / 多类别 windage (W13)
======================================================

真实海洋塑料不是单一粒子: 薄膜、碎片、颗粒、高干舷大件的风漂特性
(windage) 与扩散特性差异显著 — 同一次泄漏, 不同类别会在风场下
**分离漂移**. 单一 windage 的概率场抹掉了这种类别分离.

本模块:
- `ParticleClass`: 类别参数 (windage + eddy_diffusivity + 组成占比)
- `DEFAULT_CLASSES`: 四类代表参数 (薄膜/碎片/颗粒/大件), 数值取
  文献 windage 范围 (0.1%–5% 风速, Breivik 2011; Chavarrado 2017) 的
  **代表值** — 显式声明为工程假设, 不是逐件测量
- `build_class_probability_field`: 逐类平流 (各类用自己的 windage/
  扩散) → 类别化概率场字典 + 按组成占比加权的总概率场

类别分离的物理基础: v_debris = v_current + windage × v_wind.
风场下 windage 大的类别顺风漂移更快 → 各类概率场质心沿风向拉开.
测试用恒定风场验证质心偏移按 windage 排序 (解析可判).

诚实边界:
- windage 真实依赖物体尺寸/形状/干舷高度/生物附着, 同类内部方差很大;
  这里每类取单一代表值, 是"类别平均"近似 (集合扰动 W3 可后续叠加类内方差)
- 组成占比 (fraction) 是输入假设, 不同区域/来源差异大 (河流 vs 渔业
  vs 海漂垃圾), 应由现场数据约束; 本模块只负责把给定占比传播到概率场
- 类别间不相互作用 (不模拟碰撞/聚集); 颗粒类的下沉-再悬浮未建模
  (eddy_diffusivity 只是水平扩散代理)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .models import ProbabilityField
from .probability_field import build_probability_field


@dataclass(frozen=True)
class ParticleClass:
    """一类塑料粒子的漂移参数.

    Attributes:
        key: 类别标识 (如 "film")
        label: 展示名
        windage: 风漂系数 (风速的比例, 典型 0.0005–0.05)
        eddy_diffusivity: 水平涡扩散系数 (m²/s)
        fraction: 释放组成占比 (0-1, 所有类别之和应为 1)
        note: 参数依据说明
        windage_range: 该类别 windage 的文献区间 (lo, hi) (风速比例);
            空元组 () 表示未声明 — AH3 起默认类别必须声明,
            validate_classes 对声明了区间的类别做越界校验.
        provenance: 文献溯源 (作者+年份+口径); AH3 起 DEFAULT_CLASSES
            必须非空. 思想借鉴 OpenLeeway 逐物体类型 leeway 数据库
            分类学 (Allen & Plourde 1999; GPL 项目思想, 仅引用其公开
            文献数值, 无代码复用).
    """

    key: str
    label: str
    windage: float
    eddy_diffusivity: float
    fraction: float
    note: str = ""
    windage_range: tuple[float, float] = ()
    provenance: str = ""


# 四类代表参数 (代表值自 W13 起未变 — 回归保护). 每类带文献区间与溯源:
# 区间取 leeway / 风漂实测文献的公开数值范围, 代表值是"类别平均"工程假设.
# 文献: Allen & Plourde 1999 (USCG leeway 数据库); Breivik et al. 2011
# (leeway 方法论); Novelli et al. 2017 (漂浮塑料风漂实验, 实测 0.6–4%).
DEFAULT_CLASSES: dict[str, ParticleClass] = {
    "film": ParticleClass(
        "film",
        "薄膜",
        windage=0.005,
        eddy_diffusivity=10.0,
        fraction=0.40,
        note="低干舷薄膜, windage ~0.5% (文献范围低端)",
        windage_range=(0.002, 0.02),
        provenance=(
            "Allen & Plourde 1999 (USCG leeway db, low-freeboard classes); "
            "Novelli et al. 2017 (plastic items, measured range)"
        ),
    ),
    "fragment": ParticleClass(
        "fragment",
        "碎片",
        windage=0.01,
        eddy_diffusivity=10.0,
        fraction=0.35,
        note="中等干舷碎片, windage ~1%",
        windage_range=(0.005, 0.03),
        provenance=(
            "Breivik et al. 2011 (leeway method, medium-freeboard); "
            "Novelli et al. 2017 (measured mid-range)"
        ),
    ),
    "pellet": ParticleClass(
        "pellet",
        "颗粒",
        windage=0.001,
        eddy_diffusivity=5.0,
        fraction=0.15,
        note="近水面颗粒, windage ~0.1% (几乎随流)",
        windage_range=(0.0005, 0.003),
        provenance=(
            "Allen & Plourde 1999 (submerged/low-windage classes); "
            "Novelli et al. 2017 (near-neutral buoyancy items)"
        ),
    ),
    "macro": ParticleClass(
        "macro",
        "大件",
        windage=0.03,
        eddy_diffusivity=15.0,
        fraction=0.10,
        note="高干舷大件 (瓶/泡沫), windage ~3% (文献范围高端)",
        windage_range=(0.01, 0.05),
        provenance=(
            "Breivik et al. 2011 (high-freeboard leeway classes); "
            "Novelli et al. 2017 (exposed items up to ~4%)"
        ),
    ),
}

# 全局文献总范围 (README 引用口径): 0.05%–5% 风速
GLOBAL_WINDAGE_BOUNDS = (0.0005, 0.05)


def prior_table(classes=None) -> list[dict]:
    """先验表 → 可 JSON 序列化的逐行字典列表 (报告/控制台展示用).

    每行含 key/label/windage/windage_range/fraction/provenance/note.
    """
    cls = validate_classes(classes or DEFAULT_CLASSES)
    return [
        {
            "key": c.key,
            "label": c.label,
            "windage": c.windage,
            "windage_range": list(c.windage_range),
            "fraction": round(c.fraction, 6),
            "provenance": c.provenance,
            "note": c.note,
        }
        for c in cls.values()
    ]


def validate_classes(classes: dict[str, ParticleClass]) -> dict[str, ParticleClass]:
    """校验类别参数: windage/扩散非负, fraction 非负且总和 >0.

    fraction 总和不为 1 时**归一化** (返回新 dict, 不改输入),
    并在 note 里如实标注. 空表或全零占比抛 ValueError.
    AH3 起: 声明了 windage_range 的类别, 其 windage 越出声明区间
    即抛 ValueError (先验一致性校验).
    """
    if not classes:
        raise ValueError("classes 为空")
    total = sum(c.fraction for c in classes.values())
    if total <= 0:
        raise ValueError("所有类别 fraction 之和须 > 0")
    out = {}
    for key, c in classes.items():
        if c.windage < 0:
            raise ValueError(f"类别 {key!r} windage 须非负: {c.windage}")
        if c.eddy_diffusivity < 0:
            raise ValueError(f"类别 {key!r} eddy_diffusivity 须非负")
        if c.fraction < 0:
            raise ValueError(f"类别 {key!r} fraction 须非负: {c.fraction}")
        if c.windage_range:
            lo, hi = c.windage_range
            if not (lo <= c.windage <= hi):
                raise ValueError(
                    f"类别 {key!r} windage {c.windage} 超出声明区间 " f"[{lo}, {hi}]"
                )
        frac = c.fraction / total
        note = (
            c.note
            if abs(total - 1.0) < 1e-9
            else (f"{c.note}; fraction 已归一化 (原和 {total:.3f})")
        )
        out[key] = ParticleClass(
            key=c.key,
            label=c.label,
            windage=c.windage,
            eddy_diffusivity=c.eddy_diffusivity,
            fraction=frac,
            note=note,
            windage_range=c.windage_range,
            provenance=c.provenance,
        )
    return out


@dataclass
class ClassProbabilityResult:
    """类别化概率场结果.

    Attributes:
        fields: {class_key: ProbabilityField} 逐类概率场
        total: 按组成占比加权的总概率场 (sum≈1)
        meta: 类别参数与构建信息
    """

    fields: dict[str, ProbabilityField] = field(default_factory=dict)
    total: ProbabilityField | None = None
    meta: dict = field(default_factory=dict)


def build_class_probability_field(
    field,
    sources,
    classes: dict[str, ParticleClass] | None = None,
    duration_h: float = 48.0,
    grid_res_deg: float = 0.1,
    bbox=None,
    dt_s: float = 1800.0,
    wind_uv_fn=None,
    stokes_uv_fn=None,
    seed: int = 42,
) -> ClassProbabilityResult:
    """逐类平流 → 类别化概率场 + 加权总场.

    每个类别用自己的 windage / eddy_diffusivity 独立跑
    build_probability_field (同一网格/种子保证可比), 再按 fraction 加权
    叠加为总概率场. 无风函数时各类仅扩散系数不同.

    Args:
        field: 海流场
        sources: 释放源列表
        classes: 类别表; None = DEFAULT_CLASSES
        其余参数同 build_probability_field (windage/eddy_diffusivity
            由类别参数覆盖, 不接受外部传入)
    """
    cls = validate_classes(classes or DEFAULT_CLASSES)

    fields: dict[str, ProbabilityField] = {}
    for key, c in cls.items():
        if c.fraction <= 0:
            continue
        pf = build_probability_field(
            field,
            sources,
            duration_h=duration_h,
            grid_res_deg=grid_res_deg,
            bbox=bbox,
            dt_s=dt_s,
            eddy_diffusivity=c.eddy_diffusivity,
            windage=c.windage,
            wind_uv_fn=wind_uv_fn,
            stokes_uv_fn=stokes_uv_fn,
            seed=seed,
        )
        fields[key] = pf

    if not fields:
        raise ValueError("无有效类别 (所有 fraction<=0)")

    # 加权总场 (所有类别共享同一网格 — 相同 bbox/grid_res 保证)
    ref = next(iter(fields.values()))
    total_prob = np.zeros_like(ref.prob)
    for key, pf in fields.items():
        total_prob += cls[key].fraction * pf.prob
    s = total_prob.sum()
    if s > 0:
        total_prob = total_prob / s

    total = ProbabilityField(
        lon=ref.lon,
        lat=ref.lat,
        prob=total_prob,
        uncertainty=ref.uncertainty,
        meta={
            "class_weighted": True,
            "classes": {
                k: {
                    "windage": c.windage,
                    "eddy_diffusivity": c.eddy_diffusivity,
                    "fraction": c.fraction,
                }
                for k, c in cls.items()
            },
        },
    )

    return ClassProbabilityResult(
        fields=fields,
        total=total,
        meta={
            "n_classes": len(fields),
            "classes": {k: c.note for k, c in cls.items()},
            "honest_boundary": (
                "per-class windage/diffusivity are representative class "
                "averages, not per-item measurements; fractions are inputs"
            ),
        },
    )


def class_centroids(result: ClassProbabilityResult) -> dict[str, tuple[float, float]]:
    """各类概率场的密度加权质心 (lon, lat) — 类别分离诊断."""
    out = {}
    for key, pf in result.fields.items():
        if pf.prob.sum() <= 0:
            continue
        cx = float(np.average(pf.lon, weights=pf.prob.sum(axis=0)))
        cy = float(np.average(pf.lat, weights=pf.prob.sum(axis=1)))
        out[key] = (cx, cy)
    return out
