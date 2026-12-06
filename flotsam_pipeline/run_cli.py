"""run_cli - run_pipeline 的命令行定义

从 run_pipeline 拆出 (E-49): 纯 argparse 定义 (271 行), 与编排逻辑无关,
单独存在让"新增一个开关"只需改一个文件.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np


def build_parser():
    """CLI 参数表 (CB3 提取: 测试与编排器可直接检视 choices/帮助, 不跑管线)."""
    parser = argparse.ArgumentParser(description="Flotsam agentic pipeline demo")
    parser.add_argument(
        "--region",
        default="yangtze",
        help="河口区域键名 (regions.py 注册表, 默认 yangtze)",
    )
    parser.add_argument(
        "--list-regions",
        action="store_true",
        help="列出所有可用区域后退出",
    )
    parser.add_argument(
        "--wind",
        choices=["era5", "climate"],
        default="era5",
        help="风场来源: era5=真实再分析风(失败降级气候态), climate=纯气候态 (默认 era5)",
    )
    parser.add_argument(
        "--currents",
        choices=["hycom", "ecco", "glorys"],
        default="hycom",
        help=(
            "流场来源: hycom=1/12°近实时(需网络,有缓存), ecco=1°离线气候态, "
            "glorys=CMEMS GLORYS12 1/12°再分析(需 copernicusmarine 包+凭据, "
            "失败降级 ECCO) (默认 hycom)"
        ),
    )
    parser.add_argument(
        "--stokes",
        action="store_true",
        default=True,
        help="启用波浪 Stokes 漂移 (Open-Meteo Marine, 默认开)",
    )
    parser.add_argument(
        "--no-stokes",
        dest="stokes",
        action="store_false",
        help="关闭 Stokes 漂移",
    )
    parser.add_argument(
        "--stokes-fallback",
        dest="stokes_fallback",
        action="store_true",
        default=True,
        help=(
            "波浪获取失败时降级为风查表 Stokes 近似 (~1.4%% 风速, PM "
            "充分发展海况; 默认开)"
        ),
    )
    parser.add_argument(
        "--no-stokes-fallback",
        dest="stokes_fallback",
        action="store_false",
        help="波浪获取失败时直接关闭 Stokes 项 (旧行为)",
    )
    parser.add_argument(
        "--ensemble-pos-jitter",
        type=float,
        default=0.0,
        help="集合成员的源位置抖动 σ (km, 默认 0 = 关闭; AI2)",
    )
    parser.add_argument(
        "--ensemble-time-jitter",
        type=float,
        default=0.0,
        help="集合成员的释放时刻抖动 σ (小时, 默认 0 = 关闭; AI2)",
    )
    parser.add_argument(
        "--river-dynamic",
        action="store_true",
        default=True,
        help="启用降水驱动的河流动态输入 (分批释放 + 时变源强, 默认开)",
    )
    parser.add_argument(
        "--no-river-dynamic",
        dest="river_dynamic",
        action="store_false",
        help="关闭河流动态输入 (恒定源强, 同时释放)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=48.0,
        help="漂移预测时长 (小时, 默认 48; 实测技巧在 72h 衰减到接近零, 可靠窗口 24-48h)",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=5,
        help="自适应巡航最大轮数 (默认 5)",
    )
    parser.add_argument(
        "--drones",
        type=int,
        default=2,
        help="无人机数量 (默认 2; 增大可单轮覆盖更多目标簇)",
    )
    parser.add_argument(
        "--assimilator",
        choices=["bayes", "heuristic"],
        default="bayes",
        help=(
            "同化器: bayes=显式虚警率 log-odds 贝叶斯同化 (W5, 默认; "
            "未检出负证据 + p_fa 抑制虚警, AW 起接入生产管线), "
            "heuristic=乘性启发式 (无虚警建模, 仅 A/B 对照保留)"
        ),
    )
    parser.add_argument(
        "--targeter",
        choices=["eig", "heuristic"],
        default="eig",
        help=(
            "第 2 轮起的目标选择器: eig=期望信息增益 next-best-view "
            "(W6, 默认; 瞄准证据前沿, 已定论格不重访), "
            "heuristic=density×(1−confidence) (仅 A/B 对照保留)"
        ),
    )
    parser.add_argument(
        "--sim-false-alarm",
        type=float,
        default=0.0,
        metavar="P",
        help=(
            "仿真虚警注入率 p(误报|无塑料) ∈[0,1) (默认 0 = 不注入). "
            ">0 时 DroneSimulator 沿航迹生成与真检出不可区分的虚警观测, "
            "用于闭环假阳性稳健性试验 (AW). 同化器虚警模型自动与之匹配; "
            "未注入时贝叶斯同化采用默认传感器假设 p_fa=0.05"
        ),
    )
    parser.add_argument(
        "--prior-robustness",
        type=float,
        default=0.1,
        metavar="EPS",
        help=(
            "贝叶斯同化 ε-污染系数 ∈[0,1) (BD, 默认 0.1): '先验模型可能错'的"
            "稳健化 — 零先验支撑格的存在 odds 抬到 ε×baseline, 与先验矛盾的"
            "稀疏真实检出不被当虚警丢弃 (源清单错位情景的定位稳健性). "
            "0 = 纯模型先验 (旧行为); 仅 bayes 同化器生效"
        ),
    )
    parser.add_argument(
        "--swath-scale-nondetect",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "幅宽尺度负证据 (BE, 默认开): 未检出似然按航迹实际覆盖份额 f 稀释 "
            "ln((1−p_d·f)/(1−p_fa·f)), 掩码收紧为足迹实际穿过的格, confidence "
            "门控按覆盖加权 — 修复整格负证据超发 ~2 个量级 (检出格被后续无关"
            "航次压低 / 未真看的格被虚假确认). --no-swath-scale-nondetect = "
            "旧行为 (整格负证据); 仅 bayes 同化器生效"
        ),
    )
    parser.add_argument(
        "--conserve-kernel-mass",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "检出核证据守恒 (BE, 默认开): 检出高斯核窗口内归一 (Σ核权=1) — "
            "修复窄核 (σ~1km) 对粗网格 (10km) 的证据蒸发: 检出点偏离格中心时"
            "证据大部分丢失, 检出格后验取决于亚格位置 (离散化伪影). "
            "--no-conserve-kernel-mass = 旧行为; 仅 bayes 同化器生效"
        ),
    )
    parser.add_argument(
        "--ensemble",
        type=int,
        default=4,
        metavar="N",
        help=(
            "集合预报成员数 (默认 4 = 默认开启小集合, N2 A/B 评估结论). N≥2 时在"
            "预测阶段构建扰动物理集合并归档 ensemble.nc (成员均值 + 离散度), 供"
            "控制台渲染集合/不确定性图层 (W18). N=0 显式关闭 (成本敏感/批量场景)."
            "N=1 无效 (集合需 ≥2 成员). 增加约 N× 预测耗时 (实测全离线管线 +0.8s)."
            "A/B 依据: 孪生实验 CRPS 集合 5.10km vs 确定性 5.13km (无技巧损失), "
            "不确定性显式量化开箱即用."
        ),
    )
    parser.add_argument(
        "--observations",
        default=None,
        metavar="JSON",
        help=(
            "人工机组/外部观测 JSON 路径 (flotsam.observations/v1, 见 observation_io). "
            "给定后跳过仿真, 用 ReplayExecutor 回放真实观测进同化层 "
            "(RFC 0002 模式 3: human-in-the-loop)"
        ),
    )
    parser.add_argument(
        "--prior",
        default=None,
        metavar="NC",
        help=(
            "先验概率场 NetCDF 路径 (prior.nc, 由先前运行归档). 与 --observations "
            "联用 = 离线回放: 直接对同一先验同化上传观测, 跳过整个预测阶段 "
            "(不重拉流场/风场). 机组事后上传观测的标准路径."
        ),
    )
    parser.add_argument(
        "--replay-plan",
        dest="replay_plan",
        action="store_true",
        default=True,
        help=(
            "离线回放: 自动加载 --prior 同目录的归档 mission_plan.json, 把其航迹"
            "作为未检出负证据 — 已巡查无检出的格被压低后验, 与在线闭环语义对齐 "
            "(AZ). 默认开; 模式 3 机组按导出计划飞行时成立."
        ),
    )
    parser.add_argument(
        "--no-replay-plan",
        dest="replay_plan",
        action="store_false",
        help=(
            "离线回放不加载归档计划 (机组未按导出计划飞行/计划未知时关闭 — "
            "否则未实飞的规划航迹会被误当作'已巡查无检出', 误压真实聚集格)"
        ),
    )
    parser.add_argument(
        "--replay-false-alarm",
        type=float,
        default=0.0,
        metavar="P",
        help=(
            "离线回放: 机组传感器的单采样虚警率 p(误报|无塑料). >0 时两处生效且"
            "同口径 (BY): (1) 同化按该虚警率建模虚警似然 (替代标定默认 0.05); "
            "(2) 加载到归档计划 (--replay-plan) 时给回收区附 BT 证据质量标注 "
            "(evidence_ratio = 该区检出率/虚警地板), 供专业用户人工降权贴在地板上"
            "的弱区 (残留假区缓解, BX). 默认 0 = 同化退回标定默认 p_fa=0.05 且不"
            "标注 (逐位不变). 应取机组传感器真实虚警率."
        ),
    )
    parser.add_argument(
        "--attribute-source",
        dest="attribute_source",
        action="store_true",
        help=(
            "BQ 源溯源: 闭环定位后把已确认污染格沿流场反向平流逆推 duration "
            "(与正向预测同物理: windage=0.02 + 本次风场 + Stokes), 对区域源清单做"
            "质量加权归因, 落盘 source_attribution.json (schema "
            "flotsam.source-attribution/v1). 默认关 — 生产口径 (ERA5 风/Stokes/"
            "动态河流释放) 与孪生标定口径尚有差异, 先在需要溯源时显式开启; "
            "清单无法解释的部分如实记为 unattributed (清单错误/缺源信号)."
        ),
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="区域预检: 校验区域定义 + 探测数据源可用性后退出 (不跑管线)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "干跑预览: 离线打印本次运行的配置/网格/模式/预期产物后退出. "
            "不拉取流场/风场 (无网络), 不写任何文件. 若给定 --observations/"
            "--prior 会本地校验文件存在与可解析."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help=(
            "运行结束时在 stdout 最后一行打印机器可读的运行摘要 JSON "
            "(run_key/产物路径/关键数值/回收区数), 供 agentic 编排器解析. "
            "人类可读进度行不受影响; 失败时不打印 (非零退出码即信号)."
        ),
    )
    return parser
