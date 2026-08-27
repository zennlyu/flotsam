"""
⑥c exploration — 源假设探索目标器 (Wave BC)
==================================================

BB 孪生实验暴露闭环的盲区: 真值源错位到先验支撑之外 (Δ≈36km, 质量盒
重叠 0%) 时, 首轮巡航零检出, 而 EIG/启发式目标器对先验支撑外的格得分
趋零 (p→0 ⇒ EIG→0), 循环在零检出即停, 系统对真值**完全失明**.

根因: EIG 与 density×(1−conf) 都是纯**开发** (exploitation) 判据 —
只瞄准当前后验的高密度区; 后验是模型的产物, 模型本身错误 (源清单
错位) 时, 后验里没有任何机制指向真值位置.

BC 的修复: **源假设探索** — 当某轮巡航飞了但零检出 (观测与先验矛盾),
下一轮不再重复后验高密度区, 而是检验一组"如果源清单系统性错位了 Δ,
漂移物会在哪"的备择假设:

1. 预注册候选错位环: 半径 {0.15, 0.25, 0.35, 0.45}° (≈14–50 km) ×
   12 方向 — 对"系统性源错位"各向同性离散化 (km 空间等距, 按纬度
   修正经度步长), 不针对任何特定真值调参;
2. 每个候选错位整体平移源清单, 用**与预测完全相同的输运物理**平流到
   决策时刻 (同流场/同 windage/同风场), 得备择羽流;
3. 目标选择按**搜索作业口径** (_select_patch_targets): 每架次完整
   扫一个假设的羽流区块 (top-patch_size 连续格), 而不是零散抽格 —
   单条测绘线只覆盖格面积 ~5%, 浅采样检出深度不足; 深扫一个区块
   命中即有检出深度, 空搜则构成对该假设的强证伪;
4. 经 explore_fn 注入 run_adaptive_loop, 与 target_fn 同返回格式
   ([(lat_idx, lon_idx, score)] 降序).

这是 agentic 溯源行为: "先验说这里应有质量, 但没找到 → 主动生成并
检验备择源假设", 而不是停在"没找到".

诚实边界:
- 环参数是"可信源错位空间"的离散化; 真实错位超出环覆盖 (半径 >
  0.45°、逐源独立错位、非系统性误差) 时探索仍可能失败 — 环覆盖与
  有效假设数记入返回值供自证.
- 备择羽流与预测共享输运物理 (同流场/同 windage): 输运模型误差
  (如 AV 式跨源流场差异) 不在本机制覆盖范围.
- 假设平流用 dt=3600s、每源 80 粒子 (目标选择只需羽流足迹, 不需
  精细密度), 成本约为一次完整先验构建的 1/3.
"""

from __future__ import annotations

import numpy as np

# 预注册候选源错位环 (BC): 半径 × 方向. 修改即改变探索覆盖空间,
# 须同步更新报告与 CHANGELOG (环是针对"可信错位量级"的先验, 不是调参).
DEFAULT_RADII_DEG = (0.15, 0.25, 0.35, 0.45)
DEFAULT_N_DIRECTIONS = 12


def source_hypothesis_offsets(
    lat0: float,
    radii_deg: tuple[float, ...] = DEFAULT_RADII_DEG,
    n_directions: int = DEFAULT_N_DIRECTIONS,
) -> list[tuple[float, float]]:
    """预注册候选源错位环 (km 空间各向同性).

    经度步长按 cos(lat0) 修正, 使每个错位向量的物理长度 ≈ 半径 (km):
    (dlon·cos(lat0), dlat) 的模 = r. 方向从正东起逆时针均分.

    Returns:
        [(dlon, dlat)] 长度 len(radii_deg) × n_directions
    """
    coslat = max(float(np.cos(np.deg2rad(lat0))), 1e-3)
    offsets = []
    for r in radii_deg:
        for i in range(n_directions):
            theta = 2.0 * np.pi * i / n_directions
            offsets.append(
                (float(r * np.cos(theta) / coslat), float(r * np.sin(theta)))
            )
    return offsets


def build_hypothesis_mass(
    field,
    sources: list,
    duration_h: float,
    bbox: tuple[float, float, float, float],
    grid_res_deg: float = 0.1,
    radii_deg: tuple[float, ...] = DEFAULT_RADII_DEG,
    n_directions: int = DEFAULT_N_DIRECTIONS,
    n_particles_per_source: int = 80,
    windage: float = 0.0,
    wind_uv_fn=None,
    stokes_uv_fn=None,
    dt_s: float = 3600.0,
    seed: int = 11,
    return_stack: bool = False,
) -> tuple:
    """备择源假设羽流的并集质量场.

    对每个候选错位 Δ: 源清单整体平移 → 与预测同物理平流 duration_h →
    终点落格; 逐假设归一化 (max=1) 后取逐格最大 — 每个假设平等投票,
    "任一可信错位会把漂移物送到这里" 的格得高分.

    Args:
        field: 海流场 (与预测同一场)
        sources: 名义源清单 (与预测同一清单)
        duration_h, bbox, grid_res_deg, windage, wind_uv_fn, stokes_uv_fn:
            与预测先验构建完全一致的物理参数 (决策时刻 = t0+duration)
        n_particles_per_source: 每假设每源粒子数 (足迹质量, 非精细密度)
        dt_s: 假设平流步长 (3600s 足够目标选择)
        return_stack: True 时额外返回逐假设质量层 (n_hyp, nlat, nlon),
            供假设证伪加权 (make_source_hypothesis_explorer 使用)

    Returns:
        (mass, offsets, n_effective[, stack]): 并集质量场 (0-1), 错位向量
        列表, 产生非空羽流的假设数 (自证环覆盖有效性), [逐假设层]
    """
    from .models import ReleaseSource
    from .probability_field import build_probability_field

    lat0 = float(np.mean(bbox[2:]))
    offsets = source_hypothesis_offsets(lat0, radii_deg, n_directions)

    layers: list[np.ndarray] = []
    grid_shape = None
    for hi, (dlon, dlat) in enumerate(offsets):
        hsources = [
            ReleaseSource(
                lon=s.lon + dlon,
                lat=s.lat + dlat,
                strength=s.strength,
                n_particles=n_particles_per_source,
                label=f"{s.label}#h{hi}",
            )
            for s in sources
        ]
        pf_h = build_probability_field(
            field,
            hsources,
            duration_h=duration_h,
            grid_res_deg=grid_res_deg,
            bbox=bbox,
            dt_s=dt_s,
            windage=windage,
            wind_uv_fn=wind_uv_fn,
            stokes_uv_fn=stokes_uv_fn,
            seed=seed,
        )
        if grid_shape is None:
            grid_shape = pf_h.prob.shape
        m = np.asarray(pf_h.prob, dtype=np.float64)
        mmax = float(m.max())
        layers.append(m / mmax if mmax > 0 else m)

    if grid_shape is None:
        raise ValueError("空错位环: 至少需要一个候选错位向量")
    stack = np.stack(layers) if layers else np.zeros((0, *grid_shape))
    n_effective = int((stack.max(axis=(1, 2)) > 0).sum()) if len(layers) else 0
    mass = stack.max(axis=0) if len(layers) else np.zeros(grid_shape)

    if return_stack:
        return mass, offsets, n_effective, stack
    return mass, offsets, n_effective


def select_exploration_targets(
    dist,
    field,
    sources: list,
    duration_h: float,
    bbox: tuple[float, float, float, float],
    top_k: int = 20,
    resolved_conf: float = 0.5,
    hypothesis_mass: np.ndarray | None = None,
    **hyp_kw,
) -> list[tuple[int, int, float]]:
    """探索目标格: 备择羽流质量 × 未定论 × 水域.

    Args:
        dist: 当前后验 (提供网格 + confidence 已定论掩码)
        resolved_conf: confidence ≥ 此值的格视为已定论 (确认/确无),
            不再探索 — 贝叶斯同化中已巡查格 (含零检出负证据) 的
            confidence ≈ 0.9, 未巡查格 ≈ 0.1, 0.5 是干净分界.
        hypothesis_mass: 预计算的并集质量场 (None = 现算; 工厂闭包缓存)
        **hyp_kw: 透传 build_hypothesis_mass (grid_res_deg/windage/...)

    Returns:
        [(lat_idx, lon_idx, score)] 降序, 与 target_fn 同格式
    """
    from .recovery import _water_mask_from_field

    if hypothesis_mass is None:
        hypothesis_mass, _, _ = build_hypothesis_mass(
            field,
            sources,
            duration_h,
            bbox,
            windage=hyp_kw.pop("windage", 0.0),
            wind_uv_fn=hyp_kw.pop("wind_uv_fn", None),
            stokes_uv_fn=hyp_kw.pop("stokes_uv_fn", None),
            **hyp_kw,
        )
    score = np.asarray(hypothesis_mass, dtype=np.float64).copy()
    if score.shape != dist.confidence.shape:
        raise ValueError(
            f"假设质量场形状 {score.shape} != 后验网格 "
            f"{dist.confidence.shape} — bbox/grid_res 必须与预测一致"
        )
    score *= _water_mask_from_field(field, dist.lon, dist.lat)
    score[dist.confidence >= resolved_conf] = 0.0

    flat = score.ravel()
    cand = np.where(flat > 0)[0]
    if len(cand) == 0:
        return []

    # 贪心选择: 得分优先, **同分内空间最大化分散** (maximin 平局裁决).
    # 备择假设归一化后大量格同分 (score=1.0), 按索引序取会把探索目标
    # 堆在同一假设区 — 探索的价值在于空间覆盖, 同分格必须散开.
    lat0 = float(dist.lat.mean())
    kx = 111.32 * np.cos(np.deg2rad(lat0))
    ky = 111.32
    cand_lon = dist.lon[cand % dist.nlon]
    cand_lat = dist.lat[cand // dist.nlon]
    cand_score = flat[cand]

    picked: list[int] = []  # cand 内的局部索引
    picked_xy: list[tuple[float, float]] = []
    while len(picked) < top_k and len(picked) < len(cand):
        # 剩余候选中的最高分
        remaining_mask = np.ones(len(cand), dtype=bool)
        remaining_mask[picked] = False
        rem_idx = np.where(remaining_mask)[0]
        best_score = cand_score[rem_idx].max()
        pool = rem_idx[cand_score[rem_idx] == best_score]
        if len(pool) == 1:
            choice = int(pool[0])
        elif not picked_xy:
            choice = int(pool[0])  # 首格无参照, 确定性取索引序首个
        else:
            px = np.array([p[0] for p in picked_xy])
            py = np.array([p[1] for p in picked_xy])
            dx = (cand_lon[pool][:, None] - px[None, :]) * kx
            dy = (cand_lat[pool][:, None] - py[None, :]) * ky
            dmin = np.sqrt(dx * dx + dy * dy).min(axis=1)
            choice = int(pool[int(np.argmax(dmin))])
        picked.append(choice)
        picked_xy.append((float(cand_lon[choice]), float(cand_lat[choice])))

    targets = []
    for ci in picked:
        cell = int(cand[ci])
        yi, xi = divmod(cell, dist.nlon)
        targets.append((yi, xi, float(flat[cell])))
    # 按得分降序输出 (与 target_fn 契约一致; 分散选择后重排)
    targets.sort(key=lambda t: t[2], reverse=True)
    return targets


def _select_patch_targets(
    dist,
    stack: np.ndarray,
    weights: np.ndarray,
    top_k: int,
    resolved_conf: float,
    water_mask: np.ndarray,
    patch_size: int = 15,
    min_separation_km: float = 20.0,
    cov_cum: np.ndarray | None = None,
) -> list[tuple[int, int, float]]:
    """逐假设连续区块 (patch) 目标选择 — 搜索作业口径.

    检出要求测绘线穿过粒子密集区: 单条穿过格中心的线只覆盖格面积的
    ~5%, 零散抽格 (cell-level maximin) 每架次只碰一个假设的一两个格,
    检出深度不足. 正确做法是**每架次完整扫一个假设的羽流区块**:
    每个假设取其质量 top-patch_size 格 (连续区块), 聚类规划器把每个
    patch 归成一簇, 一架次一条 boustrophedon 多线覆盖 — 假设命中即
    有检出深度.

    选择策略按证据体制分两档 (BE 波):
    - cov_cum is None (legacy, 整格证据): 按假设权重降序贪心, 逐假设
      取满 patch — 证伪信号强 (conf 快速定论), 权重已承载焦点.
    - cov_cum 给定 (BE, 幅宽诚实证据): 单遍测绘只覆盖 ~5% 格面积,
      证伪需要累计覆盖, 早期权重近乎均匀 — 权重序贪心退化为环序
      聚集 (BE 孪生实测: 全部预算堆在最内环, Δ36km 永久失明).
      改用**最远优先 maximin**: 在已扫区 (cov_cum>0) 与本轮已选区块
      的锚点上, 迭代选取距锚点最远的假设区块 — 弱证据体制下并行
      搜索的最优策略是空间铺展而非聚集. 权重仍作门槛 (≤0 剔除) 与
      输出得分标度.

    Returns:
        [(lat_idx, lon_idx, score)] 按 score=权重×格质量 降序
    """
    nlon = dist.nlon
    eligible = np.asarray(water_mask, dtype=bool) & (
        dist.confidence < resolved_conf
    )
    lat0 = float(dist.lat.mean())
    kx = 111.32 * np.cos(np.deg2rad(lat0))
    ky = 111.32

    def _km(a, b):
        return float(
            np.hypot((a[0] - b[0]) * kx, (a[1] - b[1]) * ky)
        )

    # ---- 候选区块: 每个正权重假设的 top-patch_size 质量格 + 质心 ----
    order = [int(h) for h in np.argsort(-weights, kind="stable")
             if weights[h] > 0]
    cands: list[dict] = []
    for h in order:
        layer = stack[h] * eligible
        flat = layer.ravel()
        if flat.max() <= 0:
            continue
        cell_idx = [
            int(i) for i in np.argsort(-flat, kind="stable")[:patch_size]
            if flat[i] > 0
        ]
        if not cell_idx:
            continue
        ys = np.array([i // nlon for i in cell_idx])
        xs = np.array([i % nlon for i in cell_idx])
        ws = np.array([flat[i] for i in cell_idx])
        centroid = (
            float(np.average(dist.lon[xs], weights=ws)),
            float(np.average(dist.lat[ys], weights=ws)),
        )
        cands.append({"h": h, "cells": cell_idx, "centroid": centroid,
                      "flat": flat})

    targets: list[tuple[int, int, float]] = []
    chosen_centroids: list[tuple[float, float]] = []

    if cov_cum is None:
        # legacy 贪心: 权重降序逐假设取满, 区间质心分离
        for cand in cands:
            if len(targets) >= top_k:
                break
            if any(
                _km(cand["centroid"], c) < min_separation_km
                for c in chosen_centroids
            ):
                continue
            chosen_centroids.append(cand["centroid"])
            h, flat = cand["h"], cand["flat"]
            for i in cand["cells"]:
                yi, xi = divmod(int(i), nlon)
                targets.append((yi, xi, float(weights[h] * flat[i])))
    else:
        # BE 最远优先 maximin: 锚点 = 已扫格中心 ∪ 本轮已选区块质心
        cov_arr = np.asarray(cov_cum)
        sy, sx = np.where(cov_arr > 1e-9)
        anchors = [
            (float(dist.lon[int(xi)]), float(dist.lat[int(yi)]))
            for yi, xi in zip(sy, sx)
        ]
        if not anchors and cands:
            # 无任何已扫区 (防御): 首选取权重序首个, 与 legacy 一致
            anchors = [cands[0]["centroid"]]
        remaining = list(range(len(cands)))
        while remaining and len(targets) < top_k:
            best, bestd = -1, -1.0
            for j in remaining:
                c = cands[j]["centroid"]
                dmin = min(_km(c, a) for a in anchors)
                if dmin > bestd:
                    best, bestd = j, dmin
            cand = cands[best]
            remaining.remove(best)
            anchors.append(cand["centroid"])
            h, flat = cand["h"], cand["flat"]
            for i in cand["cells"]:
                if len(targets) >= top_k:
                    break
                yi, xi = divmod(int(i), nlon)
                targets.append((yi, xi, float(weights[h] * flat[i])))

    targets.sort(key=lambda t: t[2], reverse=True)
    return targets[:top_k]


def make_source_hypothesis_explorer(
    field,
    sources: list,
    duration_h: float,
    bbox: tuple[float, float, float, float],
    grid_res_deg: float = 0.1,
    windage: float = 0.0,
    wind_uv_fn=None,
    stokes_uv_fn=None,
    resolved_conf: float = 0.5,
    falsify_presence: float = 0.3,
    falsify_sharpness: float = 4.0,
    cov_falsify_threshold: float = 0.5,
    radii_deg: tuple[float, ...] = DEFAULT_RADII_DEG,
    n_directions: int = DEFAULT_N_DIRECTIONS,
    n_particles_per_source: int = 80,
):
    """工厂: 返回可注入 run_adaptive_loop 的 explore_fn(dist, top_k).

    备择羽流只在首次调用时平流一次并缓存 (假设集不随轮次变化).
    每轮探索按**假设证伪**重加权: 已巡查且无检出的格 (高置信 +
    低存在概率) 是否决证据 — 羽流质量落在否决区的假设被降权,
    权重 = (1 − 被否决质量份额)^falsify_sharpness. 指数取 >1 的锐度:
    一条穿过羽流格的测绘线在位时期望检出 ~10+ 粒子, 零检出是强证据,
    部分重叠的假设应被近似排除而非线性降权. 探索焦点逐轮收敛到与
    全部负证据相容的假设区 — 假设空间搜索: 每一轮空搜都在排除备择源.

    无 posterior_presence_prob 的后验 (启发式同化器) 不做证伪,
    退化为均匀权重并集 (优雅降级).

    BE 波 (幅宽诚实证据): 后验携带 swath_coverage_cumulative 时切换证据
    体制 — 证伪判据从"高置信 + 低存在概率"改为"累计覆盖 ≥
    cov_falsify_threshold + 低存在概率"(conf 按覆盖加权后单遍测绘到
    不了定论档); 选点从权重序贪心改为最远优先 maximin 铺展 (弱证据
    体制下贪心退化为环序聚集 — BE 孪生实测 Δ36km 永久失明). 两档切换
    由后验 meta 自证 (selection_mode), legacy 后验逐位保持旧行为.

    Returns:
        explore_fn: fn(dist, top_k) → [(lat_idx, lon_idx, score)] 降序;
            属性 explore_fn.explorer_meta() 自证探索配置与证伪状态.
    """
    cache: dict = {}

    def _ensure_stack():
        if "stack" not in cache:
            mass, offsets, n_eff, stack = build_hypothesis_mass(
                field,
                sources,
                duration_h,
                bbox,
                grid_res_deg=grid_res_deg,
                radii_deg=radii_deg,
                n_directions=n_directions,
                n_particles_per_source=n_particles_per_source,
                windage=windage,
                wind_uv_fn=wind_uv_fn,
                stokes_uv_fn=stokes_uv_fn,
                return_stack=True,
            )
            cache["stack"] = stack
            cache["offsets"] = offsets
            cache["meta"] = {
                "n_hypotheses": len(offsets),
                "n_effective_hypotheses": n_eff,
                "radii_deg": list(radii_deg),
                "n_directions": n_directions,
                "cov_falsify_threshold": cov_falsify_threshold,
            }

    def explore_fn(dist, top_k):
        _ensure_stack()
        stack = cache["stack"]
        if len(stack) == 0:
            return []

        # ---- 假设证伪: 已巡查且无检出的格是否决证据 ----
        # 证据体制分档 (BE 波):
        # - legacy (无 swath_coverage_cumulative): 证伪 = 高置信 + 低存在
        #   概率 — 依赖整格负证据把 conf 快速推到定论档;
        # - BE (有累计覆盖场): conf 按覆盖加权, 单遍测绘 ~5% 覆盖到不了
        #   定论档 — 证伪改用**累计覆盖份额 ≥ cov_falsify_threshold**
        #   (缺席证据的几何事实) + 低存在概率. 稀疏幅宽下证伪变慢是
        #   物理事实, 搜索焦点改由最远优先铺展承担 (见 _select_patch_targets).
        p = dist.meta.get("posterior_presence_prob")
        cov_cum = dist.meta.get("swath_coverage_cumulative")
        n_falsified = 0
        if p is not None:
            p = np.asarray(p, dtype=np.float64)
            if cov_cum is not None:
                falsified = (
                    np.asarray(cov_cum, dtype=np.float64)
                    >= cov_falsify_threshold
                ) & (p <= falsify_presence)
            else:
                falsified = (dist.confidence >= resolved_conf) & (
                    p <= falsify_presence
                )
            hyp_mass = stack.sum(axis=(1, 2))
            falsified_frac = np.where(
                hyp_mass > 0,
                stack[:, falsified].sum(axis=1) / np.maximum(hyp_mass, 1e-12),
                0.0,
            )
            weights = (1.0 - falsified_frac) ** falsify_sharpness
            n_falsified = int((weights < 0.5).sum())
            if weights.sum() <= 0:
                # 全部假设被否决 = 错位环覆盖不了真实误差 — 诚实退化:
                # 回到均匀并集继续系统搜索 (不假装知道答案)
                weights = np.ones_like(weights)
        else:
            weights = np.ones(len(stack))

        cache["meta"]["n_falsified_hypotheses"] = n_falsified
        cache["meta"]["selection_mode"] = (
            "spread_maximin (BE 幅宽诚实证据)"
            if cov_cum is not None
            else "greedy_weight (legacy 整格证据)"
        )
        from .recovery import _water_mask_from_field

        return _select_patch_targets(
            dist,
            stack,
            weights,
            top_k=top_k,
            resolved_conf=resolved_conf,
            water_mask=_water_mask_from_field(field, dist.lon, dist.lat),
            cov_cum=cov_cum,
        )

    def get_meta() -> dict:
        base = cache.get(
            "meta",
            {
                "n_hypotheses": len(radii_deg) * n_directions,
                "n_effective_hypotheses": None,  # 未触发探索
                "radii_deg": list(radii_deg),
                "n_directions": n_directions,
                "cov_falsify_threshold": cov_falsify_threshold,
            },
        )
        return dict(base)

    explore_fn.explorer_meta = get_meta  # type: ignore[attr-defined]
    return explore_fn
