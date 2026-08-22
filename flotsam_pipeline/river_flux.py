"""
river_flux — 河流塑料入海通量文献数据
======================================

把 regions.py 的源强度从"手工无量纲权重"升级为**文献可溯源的物理通量**.

数据来源 (两篇全球河流塑料入海通量的权威估计):

1. Lebreton et al. 2017, "River plastic emissions to the world's oceans",
   Nature Communications 8:15611. Table 1 中值估计 (t/年).
   全球总量 1.15–2.41 Mt/年. 模型口径: 河流废弃物管理 × 水文输运.

2. Meijer et al. 2021, "More than 1000 rivers account for 80% of global
   riverine plastic emissions", Science Advances 7(18):eaaz5803.
   Table S5 最佳校准情景 (t/年). 全球总量 1.0 [0.8–2.7] Mt/年.
   模型口径: 废弃物空间分布 × 到达海洋概率, 排放更分散于中小河流.

两篇文献的量级一致但分布显著不同 (如长江: Lebreton 第 1 位 333 kt/年,
Meijer 降至第 64 位). 本模块**同时保留两套口径**, 默认展示 Lebreton
(覆盖本项目 9 个河口中的 5 个), 并如实标注未覆盖的河流.

诚实边界:
- 通量是**区域级** (整条河) 数据; 同一河口区域内的子释放源 (如长江口/
  杭州湾) 之间的分配比例文献未给出, 仍用 regions.py 的手工相对权重,
  在报告中如实标注为假设.
- 概率场归一化 (sum=1) 意味着单区域运行中绝对通量不改变概率场形状;
  通量的用途是: ① 报告中的物理单位上下文 ② 跨区域优先级排序
  ③ 未来多区域质量守恒模拟的输入.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RiverFlux:
    """一条河流的塑料入海通量文献记录.

    Attributes:
        river: 河流名 (英文规范名)
        region_key: 对应 regions.py 的注册键 (None = 无对应注册区域)
        lebreton_2017_t_yr: Lebreton et al. 2017 Table 1 中值 (t/年);
            None = 未进入该文献 Top 20 (门槛 ~11,900 t/年)
        lebreton_2017_rank: 该文献中的排名 (None = 未上榜)
        meijer_2021_t_yr: Meijer et al. 2021 Table S5 最佳校准 (t/年);
            None = 未进入该文献 Top 50
        meijer_2021_rank: 该文献中的排名 (None = 未上榜)
        note: 口径说明 / 诚实边界
    """

    river: str
    region_key: str | None
    lebreton_2017_t_yr: float | None
    lebreton_2017_rank: int | None
    meijer_2021_t_yr: float | None
    meijer_2021_rank: int | None
    note: str = ""


# ============================================================
# 文献数据表 (数值逐项核自原文, 2026-08-22)
# ============================================================
# Lebreton 2017 Table 1 (中值, t/年): 长江 333,000 (第1); 恒河 115,000
# (第2); 西江 73,900 (第3, 珠江三角洲合计 106,000); 亚马逊 38,900 (第7);
# 湄公河 22,800 (第11). Top 20 门槛 ~11,900 t/年 — 黄河/密西西比/尼罗/
# 莱茵均未上榜, 相互次序该文献未给出.
# Meijer 2021 Table S5 (最佳校准, t/年): 恒河 6,200 (第8); 珠江
# (Zhujiang/Canton) 2,500 (第39); 莱茵 ~5.4 (正文对比示例, 观测值 ~3);
# 长江列第 64 位但补充材料未给数值.
RIVER_FLUX: dict[str, RiverFlux] = {
    "yangtze": RiverFlux(
        river="Yangtze (Chang Jiang)",
        region_key="yangtze",
        lebreton_2017_t_yr=333_000.0,
        lebreton_2017_rank=1,
        meijer_2021_t_yr=None,  # 第 64 位, Table S5 未给数值
        meijer_2021_rank=64,
        note="Lebreton 区间 310,000–480,000; Meijer 口径降至第 64 位",
    ),
    "pearl": RiverFlux(
        river="Pearl River (Xi Jiang / Zhujiang)",
        region_key="pearl",
        lebreton_2017_t_yr=73_900.0,
        lebreton_2017_rank=3,
        meijer_2021_t_yr=2_500.0,
        meijer_2021_rank=39,
        note="Lebreton 西江单口径; 其正文给珠江三角洲合计 106,000 "
        "(91,000–169,000). Meijer 区间 250–25,000",
    ),
    "yellow": RiverFlux(
        river="Yellow River (Huang He)",
        region_key="yellow",
        lebreton_2017_t_yr=None,
        lebreton_2017_rank=None,
        meijer_2021_t_yr=None,
        meijer_2021_rank=None,
        note="两篇文献 Top 榜均未收录; 通量未知, 报告中不引用数值",
    ),
    "mekong": RiverFlux(
        river="Mekong",
        region_key="mekong",
        lebreton_2017_t_yr=22_800.0,
        lebreton_2017_rank=11,
        meijer_2021_t_yr=None,
        meijer_2021_rank=None,
        note="Lebreton 区间 18,800–37,600; Meijer 未收录 (Soai Rap 为独立河口)",
    ),
    "ganges": RiverFlux(
        river="Ganges-Brahmaputra",
        region_key="ganges",
        lebreton_2017_t_yr=115_000.0,
        lebreton_2017_rank=2,
        meijer_2021_t_yr=6_200.0,
        meijer_2021_rank=8,
        note="Lebreton 区间 105,000–172,000; Meijer 区间 620–62,000",
    ),
    "mississippi": RiverFlux(
        river="Mississippi",
        region_key="mississippi",
        lebreton_2017_t_yr=None,
        lebreton_2017_rank=None,
        meijer_2021_t_yr=None,
        meijer_2021_rank=None,
        note="两篇文献 Top 榜均未收录; 通量未知, 报告中不引用数值",
    ),
    "nile": RiverFlux(
        river="Nile",
        region_key="nile",
        lebreton_2017_t_yr=None,
        lebreton_2017_rank=None,
        meijer_2021_t_yr=None,
        meijer_2021_rank=None,
        note="两篇文献 Top 榜均未收录; 通量未知, 报告中不引用数值",
    ),
    "amazon": RiverFlux(
        river="Amazon",
        region_key="amazon",
        lebreton_2017_t_yr=38_900.0,
        lebreton_2017_rank=7,
        meijer_2021_t_yr=None,
        meijer_2021_rank=None,
        note="Lebreton 区间 32,200–63,800",
    ),
    "rhine": RiverFlux(
        river="Rhine",
        region_key="rhine",
        lebreton_2017_t_yr=None,
        lebreton_2017_rank=None,
        meijer_2021_t_yr=5.4,
        meijer_2021_rank=None,
        note="Meijer 正文对比示例的模型值 ~5.4 t/年 (观测 ~3); 非 Table S5 条目",
    ),
}

#: 文献引用字符串 (报告/manifest 用)
REFERENCES = (
    "Lebreton et al. 2017, Nat. Commun. 8:15611 (Table 1 median); "
    "Meijer et al. 2021, Sci. Adv. 7:eaaz5803 (Table S5 best calibration)"
)


def get_flux(region_key: str) -> RiverFlux | None:
    """按区域键取通量记录; 未收录返回 None."""
    return RIVER_FLUX.get(region_key)


def primary_flux_t_yr(region_key: str) -> float | None:
    """区域的主口径通量 (t/年): 优先 Lebreton 2017, 缺失时用 Meijer 2021.

    返回 None = 两套口径都没有可引用数值 (报告中应如实说明而非编造).
    """
    f = RIVER_FLUX.get(region_key)
    if f is None:
        return None
    if f.lebreton_2017_t_yr is not None:
        return f.lebreton_2017_t_yr
    return f.meijer_2021_t_yr


def rank_regions_by_flux() -> list[tuple[str, float]]:
    """按主口径通量降序排列有数据的区域: [(region_key, t/年), ...].

    无数据的区域不参与排序 (不编造数值). 用于跨区域清漂优先级建议.
    """
    ranked = [
        (key, flux)
        for key in RIVER_FLUX
        if (flux := primary_flux_t_yr(key)) is not None
    ]
    return sorted(ranked, key=lambda kv: kv[1], reverse=True)
