"""
⑱ class_fate — 逐类搁浅/归趋统计 (N4: W13 × W10 × W17 融合)
=============================================================

同一次泄漏的不同塑料类别 (薄膜/碎片/颗粒/大件) 因 windage 与扩散特性
不同, 在风场下**分离漂移**, 因而**搁浅节奏与最终归趋也不同** — 高干舷
大件顺风更快被推向海岸, 近水面颗粒几乎随流走. 单一 windage 的长期归趋
统计 (W17) 抹掉了这种类别差异.

本模块把三个已验证模块融合成**逐类长期归趋**:

- `particle_classes` (W13): 类别参数表 (windage / eddy_diffusivity / fraction)
- `beaching` (W10): 三态搁浅状态机 + 质量守恒账本
- `fate_stats` (W17): 长时程积分 + 搁浅累积曲线 + 跨盆地输运矩阵

每个类别用自己的 windage / eddy_diffusivity 独立跑 run_long_term_fate
(同一初始粒子/同一种子保证配对可比 — 差异只来自类别参数), 再按 fraction
加权叠加为总体搁浅累积曲线.

物理基础 (解析可判): 向岸速度 v = v_current + windage × v_wind.
恒定向岸风场下, windage 大的类别向岸速度大 → 更早撞岸 → 固定时长内
搁浅机会更多 → 搁浅比例更高. 测试验证该排序.

诚实边界
--------
- p_beach / p_resuspend 默认**各类别相同** (常数假设, 继承 W10); 真实
  搁浅概率依赖物体尺寸/形状/海岸类型, 本模块允许 p_beach_by_class 显式
  覆盖, 但**不内置**任何类别依赖的搁浅物理模型 (不虚构).
- 各类别共用同一初始粒子位置与同一种子 (配对设计, 隔离类别参数效应);
  类别内部的参数方差 (同类不同物体) 未建模.
- 加权总曲线是**期望意义**的 (Σ fraction × 类别曲线), 不是把粒子按
  fraction 拆分后混合平流 — 两者在非线性平流下不严格等价, 前者是
  组成不确定性的正确传播方式.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .fate_stats import FateStatistics, basin_transport_matrix, run_long_term_fate
from .particle_classes import DEFAULT_CLASSES, ParticleClass, validate_classes


@dataclass
class ClassFateResult:
    """逐类长期归趋结果.

    Attributes:
        class_results: {类别键: FateStatistics} 逐类归趋
        classes: 校验/归一化后的类别表
        time_h: 公共时间轴 (小时, 所有类别共享)
        overall_beached_fraction_curve: 按 fraction 加权的总体搁浅累积曲线
        meta: 参数与类别信息
    """

    class_results: dict[str, FateStatistics]
    classes: dict[str, ParticleClass]
    time_h: np.ndarray
    overall_beached_fraction_curve: np.ndarray
    meta: dict = field(default_factory=dict)

    @property
    def overall_beached_fraction_final(self) -> float:
        return (
            float(self.overall_beached_fraction_curve[-1])
            if len(self.overall_beached_fraction_curve)
            else 0.0
        )

    def class_beached_fraction_final(self, key: str) -> float:
        """某类别的终态搁浅比例."""
        return self.class_results[key].beached_fraction_final


def run_class_fate(
    field,
    p0,
    start_time: float,
    horizon_days: float,
    classes: dict[str, ParticleClass] | None = None,
    dt_s: float = 6 * 3600.0,
    save_every: int = 4,
    p_beach: float = 0.5,
    p_beach_by_class: dict[str, float] | None = None,
    p_resuspend: float = 0.0,
    seed: int = 42,
    wind_uv_fn=None,
    stokes_uv_fn=None,
) -> ClassFateResult:
    """逐类长期搁浅归趋模拟 + 加权总体曲线.

    Args:
        field: 流场 (CurrentField2D, 可为 W15 嵌套场)
        p0: 初始粒子 (lon/lat/release_date) — 所有类别共用
        start_time: 起始时刻 (unix seconds)
        horizon_days: 模拟时长 (天)
        classes: 类别表; None = DEFAULT_CLASSES (fraction 自动归一化)
        dt_s, save_every, p_resuspend, seed, wind_uv_fn, stokes_uv_fn:
            透传 run_long_term_fate (所有类别共享, 配对设计)
        p_beach: 默认单次撞岸搁浅概率 (各类别相同)
        p_beach_by_class: 可选逐类 p_beach 覆盖 {类别键: 值}; 含未知键抛错

    Returns:
        ClassFateResult (逐类 FateStatistics + 加权总体搁浅曲线)
    """
    cls = validate_classes(classes or DEFAULT_CLASSES)
    p_beach_by_class = p_beach_by_class or {}
    unknown = set(p_beach_by_class) - set(cls)
    if unknown:
        raise ValueError(f"p_beach_by_class 含未知类别键: {sorted(unknown)}")

    results: dict[str, FateStatistics] = {}
    for key, c in cls.items():
        if c.fraction <= 0:
            continue
        pb = float(p_beach_by_class.get(key, p_beach))
        results[key] = run_long_term_fate(
            field,
            p0,
            start_time,
            horizon_days=horizon_days,
            dt_s=dt_s,
            save_every=save_every,
            p_beach=pb,
            p_resuspend=p_resuspend,
            seed=seed,
            windage=c.windage,
            wind_uv_fn=wind_uv_fn,
            stokes_uv_fn=stokes_uv_fn,
        )

    if not results:
        raise ValueError("无有效类别 (所有 fraction<=0)")

    # 公共时间轴 (所有类别共享 dt_s/save_every/horizon → 长度一致)
    ref = next(iter(results.values()))
    time_h = ref.time_h

    # 加权总体搁浅曲线: Σ fraction × 类别曲线 (fraction 已归一化)
    overall = np.zeros_like(time_h, dtype=np.float64)
    for key, fate in results.items():
        overall += cls[key].fraction * fate.beached_fraction_curve

    return ClassFateResult(
        class_results=results,
        classes=cls,
        time_h=time_h,
        overall_beached_fraction_curve=overall,
        meta={
            "horizon_days": horizon_days,
            "dt_s": dt_s,
            "save_every": save_every,
            "p_beach": p_beach,
            "p_beach_by_class": dict(p_beach_by_class),
            "p_resuspend": p_resuspend,
            "classes": {
                k: {
                    "windage": c.windage,
                    "eddy_diffusivity": c.eddy_diffusivity,
                    "fraction": c.fraction,
                }
                for k, c in cls.items()
            },
            "honest_boundary": (
                "per-class p_beach only via explicit override; no built-in "
                "class-dependent beaching physics; weighted overall curve is "
                "expectation-level, not mixed-particle advection"
            ),
        },
    )


def class_basin_transport(
    class_fate: ClassFateResult,
    basins: dict[str, tuple[float, float, float, float]],
) -> dict[str, dict]:
    """逐类跨盆地输运矩阵 (复用 W17 basin_transport_matrix).

    Returns:
        {类别键: basin_transport_matrix 输出} — 每个矩阵行和 == n_total.
    """
    return {
        key: basin_transport_matrix(fate, basins)
        for key, fate in class_fate.class_results.items()
    }
