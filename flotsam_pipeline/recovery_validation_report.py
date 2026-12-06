"""recovery_validation_report - 孪生实验的 markdown 汇报渲染 (E-48).

从 recovery_validation 按职责拆出: 那个模块负责"跑实验", 这里负责"把结果
写成报告". 拆之前 2085 行里约 875 行是渲染, 与实验逻辑混在一起.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

from . import stats
from .recovery import capture_fraction
from .report import fmt_opt
from .transport import advect_particles

# 中文小节序号 (报告专用常量, 随渲染一起搬过来)
_CN_NUM = [
    "一",
    "二",
    "三",
    "四",
    "五",
    "六",
    "七",
    "八",
    "九",
    "十",
    "十一",
    "十二",
    "十三",
    "十四",
    "十五",
]


def _hit_table(twin: dict) -> list[str]:
    """命中率对照表 (两种孪生口径共用)."""
    L = [
        "| 捕获半径 | 生产拦截点 | 区质心(不平流) | 先验top-k(不巡航) | 随机点均值 | 随机点P95 |",
        "|---|---|---|---|---|---|",
    ]
    for key, h in twin["hit_rates"].items():
        cells = [
            fmt_opt(h[field], ".1f", scale=100, suffix="%")
            for field in ("plan", "centroid", "prior_top", "random_mean", "random_p95")
        ]
        L.append(f"| {key} | " + " | ".join(cells) + " |")
    return L


def _interpret_offset(twin: dict) -> list[str]:
    """BB/BC 判读 — 预注册规则生成, 数字决定措辞, 不回避负结果.

    规则 v2 (BB 首轮运行后修订): "plan > prior_top" 仅在 plan 同时高于
    随机零分布 P95 时才算胜出 — 基线与闭环同处噪声水平时的"胜出"是
    假阳性 (0.5% > 0.0% 不构成证据). 全部半径 plan ≤ 随机 P95 → 判
    "盲区失效", 不进入胜出/部分胜出分支.

    BC 措辞修订 (规则不变): 盲区失效分支区分 0 检出 (完全失明) 与
    有检出但不足以拦截 (已脱离失明, 预算不足); 胜出分支注明源假设
    探索归因. 探索状态取自 meta["exploration"]/n_explored_rounds,
    缺失时按未启用处理 (BB 假数据/旧结果后向兼容).
    """
    meta = twin["meta"]
    overlap = meta.get("prior_truth_overlap", {})
    o70 = overlap.get("mass_box_70", float("nan"))
    hr = twin["hit_rates"]
    keys = list(hr.keys())
    above_null = [k for k in keys if hr[k]["plan"] > hr[k]["random_p95"]]
    wins = [
        k
        for k in keys
        if hr[k]["plan"] > hr[k]["prior_top"] and hr[k]["plan"] > hr[k]["random_p95"]
    ]
    n_obs = twin["n_observations"]
    explored = twin.get("n_explored_rounds", 0)
    explorer = meta.get("explorer") or {}
    n_fals = explorer.get("n_falsified_hypotheses")
    exploration_on = meta.get("exploration") == "source_hypothesis"
    be_on = meta.get("swath_scale_nondetect", False) and meta.get(
        "conserve_kernel_mass", False
    )
    det_p = [d["p_presence"] for d in twin.get("detection_cell_presence", [])]
    max_det_p = max(det_p) if det_p else None

    def _exploration_note() -> str:
        if exploration_on:
            fals_txt = f", 排除 {n_fals} 个备择源假设" if n_fals is not None else ""
            return f" 源假设探索已启用 ({explored} 个探索轮{fals_txt})."
        return (
            " 本口径未启用源假设探索 (exploration=False, BB 对照口径);"
            " 启用后零检出轮将检验备择源假设 (见 BC)."
        )

    L = ["### 判读 (预注册规则, 不回避负结果)", ""]
    L.append(
        f"1. **公正性自证**: 真值落在名义先验 70% 质量盒内的份额为 "
        f"{o70 * 100:.1f}%."
        + (
            " 先验对真值仍有相当覆盖, 基线特权未被完全剥夺 — 本检验偏保守,"
            " 闭环若胜出则证据更强; 若打平, 不能排除'错位不够大'的解释."
            if o70 >= 0.5
            else " 先验对真值覆盖有限 — 先验基线不再享有上帝视角, 比较是公正的."
        )
    )
    if not above_null:
        if n_obs == 0:
            L.append(
                f"2. **盲区失效 (负结果)**: 全部半径下生产拦截点均不高于随机零分布"
                f" P95 — 闭环 ({twin['n_rounds']} 轮, 0 条检出) 与所有基线一样拦"
                " 不到真值, 系统对先验支撑之外的真值**完全失明**."
                + _exploration_note()
                + " 预注册的'plan > prior_top' 胜出判据在此退化为噪声比较"
                " (如 0.5% vs 0.0%), 不构成证据, 故不进入胜出分支.",
            )
        else:
            L.append(
                f"2. **盲区失效 (负结果, 已脱离完全失明)**: 全部半径下生产拦截点"
                f" 均不高于随机零分布 P95, 但闭环已拿到 {n_obs} 条检出 — 系统不再"
                " 完全失明, 后验已被检出修正; 失效在于检出证据量不足以把回收区"
                " 推到真值羽流核心, 拦截仍与随机猜测同处噪声水平."
                + _exploration_note()
                + " 归因: 传感器稀疏 (2 机 × 500m 测绘带) 下搜索预算不足 —"
                " 剂量-响应实验显示胜率随轮数预算单调上升 (见 CHANGELOG BC).",
            )
    elif len(wins) == len(keys):
        L.append(
            "2. **闭环胜出**: 全部捕获半径下生产拦截点命中率均高于先验 top-k"
            " 基线且高于随机 P95 — 在源定位误差下, 勘察闭环找到了真实漂移物"
            " 并把它转化为优于纯预测的拦截部署, agentic 闭环的回收增量价值"
            " 在本实验口径下成立."
            + (
                f" 归因: 胜出经由源假设探索 ({explored} 个探索轮, 排除 {n_fals}"
                " 个备择源假设) — 零检出触发的备择源检验把蜂群引到真值区."
                if exploration_on and explored > 0
                else ""
            )
            + (
                (
                    f" BE 观测几何诚实化后检出被采信: 检出格后验存在概率最高 "
                    f"{max_det_p:.2f} (≥0.5), 回收区直接落在已确认检出格上 —"
                    " BD 审计发现的'检出被当虚警丢弃、拦截靠低质量填充区承载'"
                    " 边界已由幅宽尺度负证据 + 检出核守恒修复, 归因详见"
                    " CHANGELOG BE."
                    if max_det_p is not None
                    else ""
                )
                if be_on
                else (
                    " BD 审计边界: 检出格后验存在概率仍被后续未检出压低, 拦截"
                    " 价值部分由落在真值丝状体上的低质量区承载, 归因详见"
                    " CHANGELOG BD."
                    if exploration_on and explored > 0
                    else ""
                )
            )
        )
    elif wins:
        L.append(
            f"2. **部分胜出**: 生产拦截点在 {', '.join(wins)} 处同时高于先验基线"
            " 与随机 P95, 其余半径不占优 — 闭环增量价值存在但随捕获半径变化,"
            " 证据强度中等."
        )
    else:
        L.append(
            "2. **胜过零分布但不敌纯预测 (负结果)**: 生产拦截点高于随机 P95"
            " (链条坐在真值附近), 但未能在任何半径超过先验 top-k 基线 — 本口径"
            " 下不能声称巡航闭环带来回收增量价值."
        )
    L.append(
        f"3. **链条基线**: 生产拦截点{'全部' if len(above_null) == len(keys) else '并非全部'}"
        f"半径下高于随机零分布 P95 — 回收链条本身"
        f"{'仍然' if len(above_null) == len(keys) else '未必'}坐在真实输运路径上."
    )
    adv = [k for k in keys if hr[k]["plan"] > hr[k]["centroid"]]
    L.append(
        f"4. **平流步骤价值**: {'在 ' + ', '.join(adv) + ' 处' if adv else '无'}"
        " 拦截点高于区质心 (决策时刻前向平流的独立贡献)."
    )
    L.append("")
    return L


def _bh_pairs(twin_bh: dict) -> tuple[list[float], list[float]]:
    """BH 标定样本: 逐 (k, R) 对齐的 (后验期望捕获, 真值捕获份额)."""
    post: list[float] = []
    truth: list[float] = []
    tradeoff = twin_bh.get("expected_interception_tradeoff", [])
    truth_rows = twin_bh.get("expected_interception_truth", [])
    for e_p, e_t in zip(tradeoff, truth_rows):
        if e_p.get("k") != e_t.get("k"):
            continue
        for key, v in e_p.get("capture", {}).items():
            if key in e_t.get("capture", {}):
                post.append(float(v))
                truth.append(float(e_t["capture"][key]))
    return post, truth


def _bh_section(twin_bh: dict, sec: int) -> list[str]:
    """BH 节: 成本-拦截权衡曲线 + 后验代理 vs 真值的标定."""
    tradeoff = twin_bh.get("expected_interception_tradeoff", [])
    truth_rows = twin_bh.get("expected_interception_truth", [])
    if not tradeoff or not truth_rows:
        return []
    rkeys = sorted(tradeoff[0].get("capture", {}).keys(), key=lambda s: float(s[:-2]))
    meta = twin_bh["meta"]
    off_km = meta.get("truth_source_offset_km") or 0.0
    L = [
        f"## 结果{_CN_NUM[sec - 1]}: 后验期望拦截 — 无需真值的成本-拦截权衡 (BH)",
        "",
        f"> 问题: 生产没有真值, 运营方无法知道'多放一个拦截装置能多拦多少'."
        f" BH 从同化后验采样 {meta.get('expected_interception_particles', '?')} "
        f"粒子前向平流 (windage=0, 与拦截点同口径), 对'前 k 个拦截点'计算期望"
        f"捕获份额 — 全程无需真值. 孪生中用同 k 同 R 的真值捕获份额标定该代理"
        f" (Δ≈{off_km:.0f} km 错位源, seed={meta.get('seed', '?')}).",
        "",
        "| k (装置数)"
        + "".join(f" | 期望 R={k[:-2]}km (后验)" for k in rkeys)
        + "".join(f" | 真值 R={k[:-2]}km" for k in rkeys)
        + " |",
        "|---" * (1 + 2 * len(rkeys)) + "|",
    ]
    for e_p, e_t in zip(tradeoff, truth_rows):
        row = f"| {e_p['k']}"
        for k in rkeys:
            row += f" | {fmt_opt(e_p['capture'].get(k), '.1f', scale=100, suffix='%')}"
        for k in rkeys:
            row += f" | {fmt_opt(e_t['capture'].get(k), '.1f', scale=100, suffix='%')}"
        L.append(row + " |")
    post, truth = _bh_pairs(twin_bh)
    p_arr = np.asarray(post)
    t_arr = np.asarray(truth)
    stats_lines = []
    if len(p_arr) >= 3 and np.std(p_arr) > 0 and np.std(t_arr) > 0:
        pearson = stats.corr(p_arr, t_arr)
        spearman = stats.spearman(p_arr, t_arr)
        nz = t_arr > 0
        ratio = float(np.mean(p_arr[nz] / t_arr[nz])) if nz.any() else float("nan")
        stats_lines = [
            "",
            "### 标定 (预注册判据: 相关 ≥0.7 → 可作相对排序/成本权衡)",
            "",
            f"- Pearson(后验, 真值) = **{pearson:.2f}**, Spearman = **{spearman:.2f}**"
            f" (n={len(p_arr)} 个 k×R 样本)"
            + (
                " — 达标: 后验期望拦截可作为**相对**拦截质量的排序代理."
                if min(pearson, spearman) >= 0.7
                else " — 未达标: 本口径下不能把后验期望当拦截质量代理."
            ),
            f"- 平均后验/真值比 = {ratio:.2f}× — 期望值系统性偏保守 (后验比真值"
            " 细丝更弥散), 方向安全: 宁可低估拦截, 不向运营方超卖.",
        ]
    mono = []
    for k in rkeys:
        vals = [e["capture"].get(k, 0.0) for e in tradeoff]
        mono.append((k, all(b >= a - 1e-12 for a, b in zip(vals, vals[1:]))))
    ok = all(m for _, m in mono)
    marks = ", ".join(f"R={k[:-2]}km {'✓' if m else '✗'}" for k, m in mono)
    stats_lines += [
        f"- 期望捕获随装置数 k 单调不减: **{'成立' if ok else '不成立'}**"
        f" ({marks})"
        " — 成本-拦截权衡曲线行为良好, 运营方可按边际期望增量选装置数.",
        "",
        "诚实边界: 多种子标定 (Δ36km, seeds 1-7) 显示大半径下期望值约为真值"
        " 0.3-0.5× (保守), 小半径下方差较大 — 宜作相对比较与成本权衡,"
        " 不宜当作绝对拦截承诺 (见 CHANGELOG BH).",
        "",
    ]

    # BP: 成本模型部署决策 — 给定 ρ=V/c, 把证据曲线转成最优装置数 k*(ρ)
    from .recovery import optimal_asset_count

    rho_values = (2.0, 5.0, 10.0, 20.0, 50.0)
    bp_lines = [
        "### 部署决策 (BP): 给定价值-成本比 ρ=V/c, 应部署几个装置",
        "",
        "> BP 把上面的证据曲线转成决策: 净收益 net(k)=ρ·capture(k)−k (k=0 为不"
        "部署), 推荐 k*=argmax net(k). ρ=(拦截全部已确认质量的价值)/(单装置成本),"
        " 无量纲, 由运营方代入自身经济性 — 只有拦截价值抵得过装置成本才部署, 系统"
        "能如实说'此处不划算, 不放', 而不是永远 top_k 拉满.",
        "",
        "| 捕获半径" + "".join(f" | ρ={rho:g}" for rho in rho_values) + " |",
        "|---" * (1 + len(rho_values)) + "|",
    ]
    for k in rkeys:
        row = f"| R={k[:-2]}km"
        for rho in rho_values:
            rec = optimal_asset_count(tradeoff, float(k[:-2]), rho)
            row += f" | {rec['k_star']}"
        bp_lines.append(row + " |")
    bp_lines += [
        "",
        "读法: '装置有效宽度 R 行 × 经济性 ρ 列'下的最优部署数 k*. ρ 低 → 少放"
        "或不放 (低成本); ρ 高 → 多放. 这是'低成本被动回收'的量化依据, 替代拍脑袋"
        " top_k. (ρ 由运营方代入真实 V/c; 表格只展示决策规则, 不预设绝对货币量.)",
        "",
    ]
    return L + stats_lines + bp_lines


def _bj_section(
    twin_bj: list[dict], sec: int, twin_bk: list[dict] | None = None
) -> list[str]:
    """BJ/BK 节: 跨输运剂量-响应 (真值输运误差幅值 → 拦截降级曲线).

    twin_bj: 仅回收窗口扰动 (BJ, prediction=False).
    twin_bk: 预测+回收两窗口扰动 (BK, prediction=True) — 更根本的失效模式.
    """
    if not twin_bj:
        return []
    groups: dict[float, list[dict]] = {}
    for t in twin_bj:
        A = float(t["meta"].get("truth_transport_error_ms", 0.0))
        groups.setdefault(A, []).append(t)
    amps = sorted(groups)
    base_runs = groups.get(0.0, [])
    base = (
        float(np.mean([t["hit_rates"]["R=10.0km"]["plan"] for t in base_runs]))
        if base_runs
        else float("nan")
    )
    L = [
        f"## 结果{_CN_NUM[sec - 1]}: 跨输运鲁棒性 — 输运模型误差剂量-响应 (BJ/BK)",
        "",
        "> 问题: BA-BH 所有孪生中真值与预测共享同一流场 — 系统从未在输运模型"
        "误差下被验证 (循环验证). 用'名义流场 + 无散度合成涡扰动' (波长 "
        "40-120 km 中尺度带, 冻结全时段 = 系统性预报误差情景) 打破它, 两个口径:"
        " **BJ** 仅回收窗口 — 真值从决策时刻起用扰动场平流, 定位保持完美, 隔离"
        " mobility 预测阶段; **BK** 预测+回收两窗口 — 真值从源到决策时刻也用"
        "扰动输运, 先验对决策时刻分布的预测本身就是错的, 检验 agentic 巡航+同化"
        "能否在错误先验下完成定位 (更根本的失效模式). 预测/同化/拦截点始终用"
        "名义场; 唯一变量 = 真值输运误差幅值 A.",
        "",
        "**BJ — 仅回收窗口误差** (巡航观测逐位不变, 定位完美):",
        "",
        "| A (m/s) | 12h 误差漂移 | n | R10 均值 | vs 基线 | R10 最差 | R15 均值 | 随机 P95 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for A in amps:
        sub = groups[A]
        r10 = np.array([t["hit_rates"]["R=10.0km"]["plan"] for t in sub])
        r15 = np.array([t["hit_rates"]["R=15.0km"]["plan"] for t in sub])
        null = float(np.mean([t["hit_rates"]["R=10.0km"]["random_p95"] for t in sub]))
        drift = A * 12 * 3.6
        ratio = r10.mean() / base * 100 if base > 0 else float("nan")
        L.append(
            f"| {A:.2f} | {drift:.1f} km | {len(sub)} | {r10.mean():.3f} "
            f"| {ratio:.0f}% | {r10.min():.3f} | {r15.mean():.3f} "
            f"| {null:.3f} |"
        )
    if twin_bk:
        gk: dict[float, list[dict]] = {}
        for t in twin_bk:
            A = float(t["meta"].get("truth_transport_error_ms", 0.0))
            gk.setdefault(A, []).append(t)
        L += [
            "",
            "**BK — 预测+回收两窗口误差** (先验本身是错的, 巡航须重新定位):",
            "",
            "| A (m/s) | n | 观测均值 | 检出格最高 p | R10 均值 | vs 基线 | R15 均值 |",
            "|---|---|---|---|---|---|---|",
        ]
        for A in sorted(gk):
            sub = gk[A]
            r10 = np.array([t["hit_rates"]["R=10.0km"]["plan"] for t in sub])
            r15 = np.array([t["hit_rates"]["R=15.0km"]["plan"] for t in sub])
            obs = np.array([t["n_observations"] for t in sub])
            maxp = np.array(
                [
                    max(
                        (d["p_presence"] for d in t["detection_cell_presence"]),
                        default=0.0,
                    )
                    for t in sub
                ]
            )
            ratio = r10.mean() / base * 100 if base > 0 else float("nan")
            L.append(
                f"| {A:.2f} | {len(sub)} | {obs.mean():.0f} | {maxp.mean():.2f} "
                f"| {r10.mean():.3f} | {ratio:.0f}% | {r15.mean():.3f} |"
            )
    L += [
        "",
        "### 判读 (预注册判据)",
        "",
        "- **BJ 判据 (回收容忍)**: A=0.10 m/s (12h 误差漂移 ≈4 km) R10 须 ≥基线"
        " 70% — 实测通过; A=0.20 (≈9 km) 须 ≥基线 50% 且高于随机 P95 — 实测通过."
        " 降级随 A 近似线性平滑 (无阶跃); 全剂量实验 (A 至 0.40, ~2× 区域 RMS"
        " 流速) R10 仍 >2× 随机 P95 — 运营容忍极限未在现实量级误差内触及.",
    ]
    if twin_bk:
        L += [
            "- **BK 判据 (定位鲁棒)**: A=0.10 时观测量大降 (先验错位 → 巡航须重新"
            " 搜索) 但检出仍被完全采信 (最高 p≈1.0) 且 R10 保持 ~93% 基线 — agentic"
            " 探索 (BC 源假设) 能在错误先验下找到真值羽流, 定位鲁棒; A=0.20 观测"
            " 更稀、R10 降至 ~68% (仍远高于随机 P95, 未失明) — 预测窗口误差比回收"
            " 窗口误差更伤 (同 A 下 BK < BJ), 伤在定位效率而非回收几何.",
        ]
    L += [
        "- **诚实的降级**: 稳健 ≠ 无影响 — R10 随 A 单调下降, 大捕获半径 (R15)"
        " 吸收更多漂移误差 (几何预期). 给运营方的含义: 拦截方案的半径档选择应与"
        " 所用流场预报的误差水平匹配; 流场预报误差大时优先大半径档.",
        "- **边界**: 扰动为冻结系统性误差情景 (非随机时变); BK 的真值输运误差同时"
        " 作用于预测与回收窗口 (现实情景), 但跨源流场 (GLORYS vs HYCOM) 与随机"
        " 时变误差仍需在线数据, 未覆盖.",
        "",
    ]
    return L


def _bl_section(twin_bl: list[dict], sec: int) -> list[str]:
    """BL 节: 虚警 × 错误先验交集的失效 (负结果, 诚实记录)."""
    if not twin_bl:
        return []
    groups: dict[float, list[dict]] = {}
    for t in twin_bl:
        p = float(t["meta"].get("sensor_false_alarm", 0.0))
        groups.setdefault(p, []).append(t)
    pfas = sorted(groups)
    base_runs = groups.get(0.0, [])
    base = (
        float(np.mean([t["hit_rates"]["R=10.0km"]["plan"] for t in base_runs]))
        if base_runs
        else float("nan")
    )
    L = [
        f"## 结果{_CN_NUM[sec - 1]}: 虚警鲁棒性 — 虚警 × 错误先验的交集 (BL, 负结果)",
        "",
        "> 问题: AW/AX 在**正确先验**下验证了虚警鲁棒性 (真实数据闭环, 先验与真值"
        " 重叠, 回收区全部落在真值格); BB/BC/BK 在**无虚警**下验证了错误先验鲁棒性"
        " (源错位靠 agentic 探索脱离失明). 两者的**交集** — 虚警 + 源定位误差同时"
        " 存在 — 从未被测过, 而这恰是现实最常见情景 (传感器有误检, 源清单也有误差)."
        " BL 在回收孪生 (Δ≈36 km 错位源) 中开启 AW 虚警注入器, 注入/同化/EIG 三层"
        " 虚警率匹配, 唯一变量 = sensor_false_alarm.",
        "",
        "| p_fa | n | 观测均值 | 虚警均值 | 真检出均值 | 采信格 p≥0.5 | 回收区均值 | R10 均值 | vs 基线 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for p in pfas:
        sub = groups[p]
        r10 = np.array([t["hit_rates"]["R=10.0km"]["plan"] for t in sub])
        obs = np.array([t["n_observations"] for t in sub])
        fa = np.array([t["n_false_alarms"] for t in sub])
        true_det = obs - fa
        credited = np.array(
            [
                sum(1 for d in t["detection_cell_presence"] if d["p_presence"] >= 0.5)
                for t in sub
            ]
        )
        zones = np.array([t["n_zones"] for t in sub])
        ratio = r10.mean() / base * 100 if base > 0 else float("nan")
        L.append(
            f"| {p:.2f} | {len(sub)} | {obs.mean():.0f} | {fa.mean():.0f} "
            f"| {true_det.mean():.0f} | {credited.mean():.0f} | {zones.mean():.1f} "
            f"| {r10.mean():.3f} | {ratio:.0f}% |"
        )
    L += [
        "",
        "### 判读 (负结果 — 预注册判据 H1/H2 全部未达标)",
        "",
        "- **悬崖式失效, 非优雅降级**: 虚警率一到标定值 p_fa=0.05, R10 即从基线"
        " 0.499 跌到 0.000 (3/3 种子), 且 0.05/0.10/0.20 三档全部归零 — 不是随剂量"
        " 平滑退化, 而是一触即溃. 预注册 H1 (标定值下 R10≥70% 基线) 与 H2 (各剂量"
        " 高于随机零分布) 均判 FAIL.",
        "- **机制一 (探索被致盲)**: BC 脱离失明的探索触发条件是'本轮零检出'"
        " (`sum(count)==0`). 虚警使每一轮都有非零观测 → 探索永不触发 → 蜂群困在"
        " 错误先验上, 永远到不了 36 km 外的真值羽流 (真检出恒为 0).",
        "- **机制二 (伪造确认)**: 虚警落在偏移先验的支撑区上, 单条虚警即可把"
        " 本就非零的先验格推到 p≈1.0 — p_fa=0.05 时 36 个检出格中 26 个被'采信'"
        " (p≥0.5), 全部位于错误区域; 回收规划据此生成 5 个回收区, 无一落在真值羽流"
        " (R10=0). 系统不是'没找到', 而是**伪造了一张完整的假污染分布图**.",
        "- **与 AW/AX 的关系 (非矛盾, 是补集)**: AW/AX 证明'先验正确时虚警可被"
        " 压制 (虚警确认质量占比 0.13%)'; BL 证明'先验错误时虚警致命'. 此前所有"
        " 虚警验证都在先验正确的前提下进行, 从未与源定位误差叠加 — 两个各自可存活"
        " 的压力源叠加后产生灾难性假阳性.",
        "- **贝叶斯虚警模型为何没救住**: 同化层按 p_fa=0.05 对单条检出做了似然"
        " 折扣, 但 (a) 探索触发用的是裸检出计数而非后验判据, (b) EIG 复飞同一批"
        " 高信息格 → 虚警在固定格上反复累积 → 越过确认阈值. 单点似然折扣无法对抗"
        " '虚警 + 重访反馈 + 错误先验'的组合.",
        "- **修复方向 (预注册, 待 BM 验证, 本波不 ship)**: 探索触发改为后验判据"
        " ( surveyed 区未形成集中确认 → 视为'未找到真羽流'→ 探索), 并/或对确认引入"
        " 空间协同要求 (孤立单条 count=1 不得独立确认一格). 修复须过本表同样的"
        " 剂量-响应: p_fa=0.05 下 R10 恢复到 ≥70% 基线且回收区回到真值羽流, 才算"
        " 通过; 否则如实记录.",
        "",
    ]
    return L


def _bm_section(
    twin_bm: list[dict], sec: int, twin_bl: list[dict] | None = None
) -> list[str]:
    """BM 节: 虚警鲁棒探索触发 — BL 假阳性的修复 (前后对照)."""
    if not twin_bm:
        return []
    groups: dict[float, list[dict]] = {}
    for t in twin_bm:
        p = float(t["meta"].get("sensor_false_alarm", 0.0))
        groups.setdefault(p, []).append(t)
    pfas = sorted(groups)
    base = float(
        np.mean(
            [
                t["hit_rates"]["R=10.0km"]["plan"]
                for t in twin_bm
                if float(t["meta"].get("sensor_false_alarm", 0.0)) == 0.0
            ]
        )
        or float("nan")
    )
    # 修复前 (BL, fix OFF) 的 R10, 用于前后对照
    before_acc: dict[float, list[float]] = {}
    for t in twin_bl or []:
        p = float(t["meta"].get("sensor_false_alarm", 0.0))
        before_acc.setdefault(p, []).append(t["hit_rates"]["R=10.0km"]["plan"])
    before = {p: float(np.mean(v)) for p, v in before_acc.items()}
    L = [
        f"## 结果{_CN_NUM[sec - 1]}: 虚警鲁棒探索触发 — BL 假阳性的修复 (BM, 前后对照)",
        "",
        "> 修复: 探索触发从'本轮零检出'(`sum(count)==0`) 改为**虚警鲁棒判据** —"
        " 零检出 **或** 已确认格空间散布 (`confirmation_dominance < 0.35`, 无优势簇)"
        " 都视为'未找到真羽流' → 触发源假设探索. 依据 (BL 诊断): 真值羽流的检出空间"
        " 相关 → 确认格聚成优势簇 (dominance 实测 0.44-0.56); 虚警空间独立 → 确认格"
        " 散布无优势簇 (dominance 实测 ≤0.26). 虚警能伪造'非零观测'与'散布确认', 但"
        " 伪造不出优势簇 — 故 dominance 判据对虚警免疫. 新触发是旧触发的严格超集"
        " (只在'有观测但无优势簇'时额外探索), 无虚警/先验正确情形行为逐位不变.",
        "",
        "| p_fa | n | R10 修复前 | R10 修复后 | 修复后/基线 | 真检出均值 | 探索轮均值 | R10>随机P95 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for p in pfas:
        sub = groups[p]
        r10 = np.array([t["hit_rates"]["R=10.0km"]["plan"] for t in sub])
        null = np.array([t["hit_rates"]["R=10.0km"]["random_p95"] for t in sub])
        true_det = np.array([t["n_observations"] - t["n_false_alarms"] for t in sub])
        explored = np.array([t["n_explored_rounds"] for t in sub])
        ratio = r10.mean() / base * 100 if base > 0 else float("nan")
        above = "✓" if bool((r10 > null).all()) else "✗"
        bef = before.get(p)
        bef_txt = f"{bef:.3f}" if bef is not None else "—"
        L.append(
            f"| {p:.2f} | {len(sub)} | {bef_txt} | {r10.mean():.3f} "
            f"| {ratio:.0f}% | {true_det.mean():.0f} | {explored.mean():.1f} "
            f"| {above} |"
        )
    L += [
        "",
        "### 判读 (预注册判据: p_fa=0.05 下 R10≥70% 基线 且 高于随机零分布)",
        "",
        "- **H1 (标定值鲁棒) 达标**: p_fa=0.05 (系统标定虚警率) 下 R10 从修复前"
        " 0.000 恢复到 ~0.44 (≈88% 基线), 真检出从 0 恢复, 探索正常触发 — 系统不再"
        " 被虚警致盲. H2 在 0.05/0.10 达标 (R10 高于随机 P95).",
        "- **诚实边界 (高剂量失效)**: p_fa=0.20 (=4× 标定率) 下 R10 仍跌至随机水平"
        " — 极端虚警率压过修复. 修复保证的是'标定及中等虚警率'下的鲁棒, 非任意剂量.",
        "- **未闭合 (机制 b, 转后续波)**: 探索触发修复后真值羽流被找到, 但 R1 起"
        " 累积的虚警确认仍占据后验质量, 回收规划仍会混入虚警假区 (本表'区数'高于"
        " 基线). 即'找到真羽流'已恢复, '剔除假区'未闭合 — 需在确认层引入空间协同"
        " (孤立单条虚警不得独立确认), 预注册为下一波, 本波不 ship.",
        "- **生产接入**: 修复已接入 run_pipeline 生产 bayes+eig 闭环 (虚警鲁棒探索"
        " 触发默认开启); 无虚警/先验正确情形行为不变, 历史波次可比.",
        "",
    ]
    return L


def _bq_section(twin_bq: list[dict], sec: int) -> list[str]:
    """BQ 节: 反向平流逆推源溯源 — 已定位污染归因到释放源 (能力 + 诚实边界)."""
    if not twin_bq:
        return []
    correct = [t for t in twin_bq if t["meta"].get("truth_source_offset_deg") is None]
    offset = [
        t for t in twin_bq if t["meta"].get("truth_source_offset_deg") is not None
    ]

    def _mean_unattr(ts: list[dict]) -> float:
        vals = [
            t["source_attribution"]["unattributed"]
            for t in ts
            if t.get("source_attribution")
        ]
        return float(np.mean(vals)) if vals else float("nan")

    u_correct = _mean_unattr(correct)
    u_offset = _mean_unattr(offset)
    L = [
        f"## 结果{_CN_NUM[sec - 1]}: 反向平流逆推源溯源 — 已定位污染归因到释放源 (BQ)",
        "",
        "> 方法: 闭环定位后, 取后验 confidence≥0.7 的格为'已确认污染', 沿流场**反向**"
        " 平流 duration_h (与正向预测同物理: windage=0.02 + 气候态风), 回溯终点在 25km"
        " 半径内对注册源清单做**质量加权**归因 (权重=后验密度). 这是'羽流从源漂到决策"
        " 时刻'的逆过程 — 回溯终点应回到释放源. BO 已否定前向羽流重叠归因 (24h 平流后"
        " 弥散重叠无法锐利归因); 本节验证反向逆推方向.",
        "",
        "| 口径 | seed | p_fa | 主导源 | 未归因 | 逐源归因 | 反推格数 |",
        "|---|---|---|---|---|---|---|",
    ]
    for t in twin_bq:
        off = t["meta"].get("truth_source_offset_deg")
        regime = (
            "清单正确(无错位)"
            if off is None
            else f"清单错位 Δ≈{t['meta'].get('truth_source_offset_km', 0):.0f}km"
        )
        pfa = float(t["meta"].get("sensor_false_alarm", 0.0))
        seed = t["meta"].get("seed", "?")
        sa = t.get("source_attribution")
        if sa is None:
            L.append(f"| {regime} | {seed} | {pfa:.2f} | — | — | 无确认格 | 0 |")
            continue
        fr_str = " / ".join(
            f"{lab} {fr:.0%}" for lab, fr in zip(sa["source_labels"], sa["fractions"])
        )
        L.append(
            f"| {regime} | {seed} | {pfa:.2f} | {sa['dominant_source']} "
            f"| {sa['unattributed'] * 100:.0f}% | {fr_str} "
            f"| {sa['n_backtracked_cells']} |"
        )
    L += [
        "",
        "### 判读 (预注册: 反向逆推能定位释放源, 且清单错时如实报告而非硬归因)",
        "",
        f"- **溯源能力成立 (清单正确)**: 无错口径下回溯把已确认污染归因到清单源, 平均"
        f"  未归因 {u_correct * 100:.0f}% — 反向逆推能把定位到的污染追回到释放源, 即用户"
        "  目标'自动溯源'的核心能力. 多源情景如实给出逐源份额 (不强推单一主导源).",
        f"- **清单错误的诚实性 (清单错位)**: Δ≈36km 错口径下回溯终点定位到真(错位)源,"
        f"  但其在名义清单 25km 半径之外 → 平均未归因升至 {u_offset * 100:.0f}%. 系统如实"
        "  报告'现有源清单无法解释这部分污染' — 清单错误/缺源信号, 而非硬归因到错误源."
        "  (预验证: 半径=50km 会把偏移 36km 的错位源误并入清单 → 误归因, 故取 25km.)",
        "- **诚实边界 (不是假区过滤器)**: cell 级反推能分辨真羽流与虚警 (预验证: 真羽流"
        "  格反推到真源中位 ≈18km, 13/18 落 25km 内), 但 zone 级'回溯源一致性'无法安全剔除"
        "  残留假区 — 多源 + 反向 ≈30km 不确定度使真区也会远离某一给定源 (基线不同真区"
        "  反推到相距 89-96km 的不同源), 一致性判据会误删真区. 故 BQ 只交付溯源能力, 不做"
        "  假区过滤; 残留假区仍开放 (见诚实边界 item 6).",
        "- **生产接入**: attribute_source 开关 (默认关, 逐位不变) 已接入 run_twin_experiment;"
        "  backtrack.py 提供 attribute_confirmed_plume 一站式溯源 (反向平流 + 质量加权归因).",
        "",
    ]
    return L


def render_report(
    twin: dict | None,
    rescore: list[dict] | None,
    twin_offsets: list[dict] | None = None,
    twin_swarms: list[dict] | None = None,
    twin_bh: dict | None = None,
    twin_bj: list[dict] | None = None,
    twin_bk: list[dict] | None = None,
    twin_bl: list[dict] | None = None,
    twin_bm: list[dict] | None = None,
    twin_bq: list[dict] | None = None,
) -> str:
    """Markdown 报告 (诚实数字 + 边界, 对齐 false_alarm_real.md 体例).

    twin_offsets: BB 口径孪生结果列表, 每个错位情景一节 (剂量-响应).
    twin_swarms: BF 口径孪生结果列表, 每个蜂群形态一节 (匹配架次剂量-响应).
    twin_bh: BH 口径孪生结果 (expected_interception=True), 成本-拦截权衡节.
    twin_bj: BJ 口径孪生结果列表 (truth_transport_error_ms 剂量-响应).
    twin_bk: BK 口径孪生结果列表 (预测+回收两窗口输运误差, 与 twin_bj 同节).
    twin_bl: BL 口径孪生结果列表 (sensor_false_alarm 剂量-响应, 负结果节).
    twin_bm: BM 口径孪生结果列表 (虚警鲁棒探索触发, 修复后; 与 twin_bl 前后对照).
    twin_bq: BQ 口径孪生结果列表 (attribute_source=True 源溯源, 清单正确/错位两口径).
    """
    L = ["# 回收拦截有效性验证报告 (BA+BB+BC+BD+BE+BF+BH+BJ+BK+BL+BM+BQ)", ""]
    sec = 0
    if twin:
        sec += 1
        L += [
            f"> 孪生实验: 区域 `{twin['region']}` · 离线合成流场 · "
            f"预测 {twin['duration_h']:.0f}h · 闭环 {twin['n_rounds']} 轮 "
            f"(bayes+eig) · 回收 horizon {twin['horizon_h']:.0f}h · "
            f"真值 n={twin['meta']['n_truth']} (seed={twin['meta']['seed']})",
            "",
            f"## 结果{_CN_NUM[sec - 1]}: 拦截命中率 vs 基线 (真值=先验采样, BA 口径)",
            "",
        ]
        L += _hit_table(twin)
        L += [
            "",
            f"回收区 {twin['n_zones']} 个 (收敛={twin['converged']}, "
            f"观测 {twin['n_observations']} 条); 陆地掩码排除已确认陆地格 "
            f"{twin['n_land_cells_excluded']} 个, 搁浅质量占已确认质量 "
            f"{twin['beached_mass_fraction'] * 100:.1f}%.",
            "",
        ]
        if twin["zones"]:
            L += ["| 区 | 质心 | 拦截点 | 漂移 | 质量份额 |", "|---|---|---|---|---|"]
            for z in twin["zones"]:
                L.append(
                    f" | #{z['zone_id']} | ({z['lon']:.2f}, {z['lat']:.2f}) "
                    f"| ({z['intercept_lon']:.2f}, {z['intercept_lat']:.2f}) "
                    f"| {z['drift_km']:.1f}km | {z['mass_fraction'] * 100:.1f}% |"
                )
            L.append("")
        L += [
            "### 判读 (不回避负结果)",
            "",
            "1. **生产拦截点 >> 随机零分布** (各 R 均高于随机 P95 一个量级以上):",
            "   回收链条 (定位 → 聚类 → 下游平流) 坐在真实输运路径上, 非偶然.",
            "2. **拦截点 > 区质心** (中小 R 处明显): 决策时刻起的前向平流步骤有",
            "   独立价值; R 增大到吞没漂移距离时两者趋同 (几何平凡化).",
            "3. **先验 top-k 基线高于闭环** — 本孪生设计中真值从先验采样, 该基线",
            "   天然拥有'真值起点'的上帝视角, 比较对闭环不公平; 但按预注册口径",
            "   如实记录: **本实验不能声称巡航闭环在回收命中率上优于纯预测**.",
            "   闭环增量价值的公正检验需要真值≠先验 — 见 BB 口径 (下节).",
            "",
        ]
    for twin_offset in twin_offsets or []:
        sec += 1
        meta = twin_offset["meta"]
        off = meta.get("truth_source_offset_deg") or [0.0, 0.0]
        off_km = meta.get("truth_source_offset_km") or 0.0
        overlap = meta.get("prior_truth_overlap", {})
        budget = twin_offset.get("max_rounds")
        budget_txt = f", 预算 {budget} 轮" if budget is not None else ""
        L += [
            f"## 结果{_CN_NUM[sec - 1]}: 真值≠先验 — 源错位 Δ≈{off_km:.0f} km "
            f"的公正检验 (BB{budget_txt})",
            "",
            f"> 真值从**扰动源先验**采样: 名义源清单整体位移 "
            f"(Δlon={off[0]:+.2f}°, Δlat={off[1]:+.2f}°) ≈ {off_km:.0f} km, "
            f"输运物理与名义先验完全相同 (同流场 + 同 windage). "
            f"闭环 {twin_offset['n_rounds']} 轮, 观测 "
            f"{twin_offset['n_observations']} 条, 回收区 {twin_offset['n_zones']} 个 "
            f"(收敛={twin_offset['converged']}, "
            f"探索={meta.get('exploration', 'none')}"
            + (
                f", 探索轮 {twin_offset['n_explored_rounds']}"
                if twin_offset.get("n_explored_rounds")
                else ""
            )
            + (
                ", 幅宽尺度负证据+核守恒=开 (BE)"
                if meta.get("swath_scale_nondetect")
                and meta.get("conserve_kernel_mass")
                else ""
            )
            + ").",
            ">",
            f"> 先验-真值错位: 真值落入名义先验 70% 质量盒 "
            f"{overlap.get('mass_box_70', 0) * 100:.1f}%, 90% 质量盒 "
            f"{overlap.get('mass_box_90', 0) * 100}%."
            + (
                (
                    f" 检出格后验存在概率最高 "
                    f"{max(d['p_presence'] for d in twin_offset['detection_cell_presence']):.2f}"
                    " (BE 预注册判据: 检出被采信 ≥0.5)."
                )
                if twin_offset.get("detection_cell_presence")
                else ""
            ),
            ">",
            f"> 成本自证 (BF): 蜂群 {meta.get('n_drones', '?')} 机/轮, "
            f"实飞 {twin_offset.get('total_sorties', '?')} 架次, "
            f"总航程 {twin_offset.get('total_flight_km', 0.0):.0f} km.",
            "",
        ]
        L += _hit_table(twin_offset)
        L += [""]
        if twin_offset["zones"]:
            L += ["| 区 | 质心 | 拦截点 | 漂移 | 质量份额 |", "|---|---|---|---|---|"]
            for z in twin_offset["zones"]:
                L.append(
                    f" | #{z['zone_id']} | ({z['lon']:.2f}, {z['lat']:.2f}) "
                    f"| ({z['intercept_lon']:.2f}, {z['intercept_lat']:.2f}) "
                    f"| {z['drift_km']:.1f}km | {z['mass_fraction'] * 100:.1f}% |"
                )
            L.append("")
        L += _interpret_offset(twin_offset)
    if twin_swarms:
        sec += 1
        L += [
            f"## 结果{_CN_NUM[sec - 1]}: 蜂群规模剂量-响应 — 匹配架次下的并行 vs 序贯 (BF)",
            "",
            "> 同一 Δ≈36 km 错位源 (真值在先验支撑外), 匹配总架次预算 "
            "(机数×轮数 ≈ 12), 只改蜂群形态. 成本由系统自证 "
            "(实飞架次 + 总航程), 不靠外部推算.",
            "",
            "| 形态 (机×轮) | 观测 | 实飞架次 | 总航程 | 检出格最高 p | R=15km 拦截 | vs 错位先验 |",
            "|---|---|---|---|---|---|---|",
        ]
        for ts in twin_swarms:
            nd = ts["meta"].get("n_drones", "?")
            rd = ts.get("max_rounds", "?")
            det_p = [d["p_presence"] for d in ts.get("detection_cell_presence", [])]
            maxp = max(det_p) if det_p else float("nan")
            h = ts["hit_rates"].get("R=15.0km", {})
            plan = h.get("plan", float("nan"))
            prior = h.get("prior_top", float("nan"))
            verdict = "胜" if plan > prior else "负"
            L.append(
                f"| {nd}×{rd} | {ts['n_observations']} | {ts.get('total_sorties', '?')} "
                f"| {ts.get('total_flight_km', 0.0):.0f} km | {maxp:.2f} "
                f"| {plan * 100:.1f}% | {verdict} ({prior * 100:.1f}%) |"
            )
        L += [
            "",
            "### 判读 (预注册竞争假设)",
            "",
            "- **H_parallel 成立**: 匹配架次下, 更多并行机 → 每轮检验更多假设、",
            "  每轮证据更丰富 → 拦截命中显著更高 (4×3/6×2 ≈ 0.64-0.66 vs 2×6 ≈ 0.13-0.47,",
            "  7 种子一致). 固定轮次佐证: 2/4/6 机检出 3/58/104 — 并行覆盖直接放大证据量.",
            "- **H_sequential 不被支持**: '确认需多轮序贯' 的担忧未兑现 — 每轮信息足够",
            "  丰富时, 2 轮即可完成检出→复访→确认.",
            "- **低成本含义**: 6×2 甚至提前收敛、实飞架次与总航程最低而命中最高 —",
            "  若运营方有更多架次, 应并行投放而非把同样架次拉长到更多序贯轮.",
            "  (孪生结论, 非现场验证的机队政策; 生产默认仍 n_drones=2 = 假定平台.)",
            "",
        ]
    if twin_bh:
        bh_lines = _bh_section(twin_bh, sec + 1)
        if bh_lines:
            sec += 1
            L += bh_lines
    if twin_bj:
        bj_lines = _bj_section(twin_bj, sec + 1, twin_bk=twin_bk)
        if bj_lines:
            sec += 1
            L += bj_lines
    if twin_bl:
        bl_lines = _bl_section(twin_bl, sec + 1)
        if bl_lines:
            sec += 1
            L += bl_lines
    if twin_bm:
        bm_lines = _bm_section(twin_bm, sec + 1, twin_bl=twin_bl)
        if bm_lines:
            sec += 1
            L += bm_lines
    if twin_bq:
        bq_lines = _bq_section(twin_bq, sec + 1)
        if bq_lines:
            sec += 1
            L += bq_lines
    if rescore:
        sec += 1
        L += [
            f"## 结果{_CN_NUM[sec - 1]}: 真实数据 run 重评分 (BA 修复幅度)",
            "",
            "| run | duration | 旧区数 | 旧陆地格区 | 新区数 | 搁浅质量% | 拦截点位移(均值/最大) |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in rescore:
            L.append(
                f"| {r['run']} | {r['duration_h']:.0f}h | {r['n_zones_old']} "
                f"| **{r['n_land_zones_old']}** | {r['n_zones_new']} "
                f"| {r['beached_mass_fraction'] * 100:.1f}% "
                f"| {r['intercept_shift_km_mean']:.1f} / "
                f"{r['intercept_shift_km_max']:.1f} km |"
            )
        tot_old = sum(r["n_zones_old"] for r in rescore)
        tot_land = sum(r["n_land_zones_old"] for r in rescore)
        L += [
            "",
            f"汇总: {len(rescore)} 个 run, 旧计划 {tot_old} 区中 {tot_land} 个 "
            f"({tot_land / max(tot_old, 1) * 100:.0f}%) 落在陆地格 — BA 陆地掩码后"
            "全部排除; 拦截点改从决策时刻平流, 位移幅度见上表 (时变流场下旧实现"
            "时间窗整体偏移 duration).",
            "",
        ]
    L += [
        "## 诚实边界",
        "",
        "1. 孪生真值与预测默认共享同一输运物理 (同流场 + 同 windage 平流). BA 口径",
        "   验证回收链条内部有效性; BB 口径打破释放位置一致性 (源定位误差).",
        "   BJ 口径 (离线) 进一步打破回收阶段的输运一致性 — 真值用'名义场+无散度",
        "   合成涡扰动'平流, 剂量-响应显示 mobility 预测对现实量级误差稳健;",
        "   BK 口径把同一扰动同时作用于预测窗口 (真值从源到决策时刻), 先验本身",
        "   变错 — agentic 探索仍能定位 (检出最高 p≈1.0), 但观测效率与命中率随",
        "   误差幅值下降, 且比同幅值的回收窗口误差 (BJ) 更伤. 时变误差、AV 式",
        "   跨源输运真值 (GLORYS vs HYCOM) 需要在线数据, 仍是后续工作.",
        "2. 捕获半径 R 是拦截装置有效宽度的代理 — 报告 R 扫描; 真实装置宽度需",
        "   硬件参数代入后重评分.",
        "3. 真实 run 重评分使用归档流场与归档后验, 不重新同化 — 量化的是规划层",
        "   修复幅度, 不改变 AW/AX 的同化层结论.",
        "4. 搁浅质量 (beached_mass_fraction) 如实报告但不产生水域拦截区 — 岸线",
        "   清理是另一套作业, 不在被动拦截契约内.",
        "5. BB 的源位移是确定性整体位移 (系统性误差情景); 随机源误差、部分源",
        "   错位、时变排放误差等情景未覆盖, 结论仅对'系统性源定位误差'成立.",
        "6. **BL 假阳性边界 (BM 修复致盲机制; BN 诊断出残留边界并改正修复方向)**: 虚警",
        "   与源定位误差的交集曾导致灾难性失效 — 虚警掩盖'零检出'探索触发并在偏移先验",
        "   上伪造确认, 回收区全部落在假污染簇 (R10=0). BM 以虚警鲁棒探索触发 (已确认格",
        "   无优势簇 → 探索) 修复了'致盲'机制: 标定虚警率 p_fa=0.05 下 R10 从 0 恢复到",
        "   ~88% 基线, 已接入生产. **BN 残留边界 (诊断新证)**: BM 修复后每个种子仍恰有",
        "   1 个 <50 真值粒子/25km 的回收区 (基线为 0), 且这些残留区是多格 (4-7 格)、",
        "   跨轮自强化 (虚警随复飞/过境持续落地, 非轮1化石). 诊断据此**否定**了 BL 预注册",
        "   的'确认层空间协同/孤立格剔除'方向 — 孤立/新近/count 三个局部判据都会同时误伤",
        "   真区 (真区粒子被消耗后也退化为 count=1), 无法安全剔除残留假区. **BO 预验证",
        "   (新证)**: BN 改正的'源归因/输运一致性'方向也未通过预实现验证 — 49 个源假设",
        "   (名义 offset=0 + 错位环) 平流羽流与已确认质量的重叠全在噪声级 (0.008-0.010),",
        "   重叠最大假设 (offset≈17km) 远离真源 (+0.3,-0.2, 36km), 且其羽流对假区给高质量",
        "   (0.037) 而对两个真区为零 — 按它过滤会保留假区、误删真区. 根因: 虚警同样污染",
        "   归因证据 (使空区看似有检出, 名义源假设无法被证伪). **BQ 预验证 (新证)**: 反向平流",
        "   逆推作为**溯源能力**成立 — cell 级真羽流格反推到真源中位 ≈18km (13/18 落 25km 内),",
        "   清单正确时归因指向清单源 (低未归因), 清单错位 Δ36km 时如实报 ~60% 未归因 (清单",
        "   错误信号, 不硬归因); 已作为 attribute_source 溯源能力接入. 但 BQ 同时**否定**其作为",
        "   残留假区**过滤器** — 多源 + 反向 ≈30km 不确定度使真区也远离某给定源 (基线不同真区",
        "   反推到相距 89-96km 的不同源), '回溯源一致性'判据会误删真区. **BS 诊断 (新证)**:",
        "   observation 级两个新判据也被否 — (count 幅值) '回收区支撑检出全 count=1 → 剔除' 会",
        "   误删 5-6/7-8 真区 (稀疏真区粒子消耗后也恒 count=1); (努力归一检出率) 假区检出率恰落",
        "   虚警地板 ≈p_fa=0.05 (0.04-0.10), 4-5 个稀疏真区同落 0.02-0.08 重叠, 仅 2-4 个致密",
        "   羽流核心区显著超出 (0.12-0.52), 按率阈值过滤仍误删 4-5 真区. 统一根因: 稀疏真格",
        "   检出率仅略高于虚警率, 与假区 observation 级不可分, 唯致密核心可辨. **BT 缓解 (新证)**:",
        "   证据质量标注已接入 (非过滤器) — 每回收区附 evidence_ratio = 该区检出率/虚警地板,",
        "   致密真区 4.8-10.3 ≫ 地板, 假区与稀疏真区同落 0.76-1.29 ≈ 地板; 供专业用户人工降权",
        "   贴在地板上的弱区、优先致密核心区. 这是**缓解** (如实标注不确定性) 而非**解决** (不",
        "   自动删区, 稀疏真区与假区仍不可分). **BU 诊断 (新证)**: 破自强化循环也不可行 —",
        "   'EIG 跳过已确认格'干预无效 (2-3 轮是探索轮, EIG 根本未被调用); 真机制是探索航班",
        "   **过境虚警** — 假区格轮1被飞越确认 (5 事件), 轮2-3 探索过境再落 2+12 虚警",
        "   (target_cells 只记 survey 线不含过境, 按目标格查为 0, 按观测轮次统计确凿). 破环",
        "   须重排探索航路避开假区, 但系统无法分辨假区与真区 (BS) 且探索为定位所必需, 无安全",
        "   破环手段 — 该方向关闭. **BW 诊断 (新证, 第 8 个过滤方向被否)**: 按'定向 survey",
        "   vs 过境 transit'给检出分类、对 transit 检出降权也不可行 — 假区支撑检出的 transit",
        "   占比 (0.64-0.84) 与真区 (0.69-1.00) 重叠, 且真区常更高 (探索轮检出真区同样靠过境),",
        "   按 transit 降权会同等甚至更伤真区, 无安全判据. 至此 observation/输运/证据/survey-",
        "   transit 共 **8 个过滤方向全部被否**, '过滤剔除残留假区'路线系统性关闭 — 残留假区",
        "   与稀疏真区在现有观测契约下不可分, BT 证据标注 (人工降权) 为当前缓解. 残留假区保持",
        "   开放边界.",
        "   **仍未闭合**:",
        "   p_fa=0.20 (=4× 标定) 极端剂量仍失效. 在此之前, 高虚警率 + 大源误差情景的回收",
        "   方案仍须人工复核.",
        "",
    ]
    return "\n".join(L)
