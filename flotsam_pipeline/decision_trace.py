"""
自适应循环决策轨迹 — flotsam.decision-trace/v1
================================================

把多轮自适应闭环 (adaptive_loop) 的**决策过程**版本化归档: 每轮的
架次/航程/观测/检出/已确认质量, 以及循环为何停止 (收敛 / 平台期 /
达到轮数上限). 此前这些信息只打印到 stdout, 归档运行无法回答
"这次循环为什么停了" — 本契约补上这一环, 供 agentic 编排器复盘.

诚实边界: 轨迹记录的是**仿真/回放**闭环的决策, 不是真实飞行日志;
mass_covered 为后验密度质量比例 (相对单位).

设计参考: docs/contracts.md §9
"""

from __future__ import annotations

import datetime as dt
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

DECISION_TRACE_SCHEMA = "flotsam.decision-trace/v1"

# 循环停止原因 (termination)
TERMINATION_CONVERGED = "converged"  # 末轮达标收敛 (置信/质量目标)
TERMINATION_PLATEAU = "plateau"  # 连续无实质进展, 提前停止
TERMINATION_MAX_ROUNDS = "max_rounds"  # 达到最大轮数仍未收敛


@dataclass
class RoundTrace:
    """单轮决策记录 (与 adaptive_loop.RoundStats 一一对应)."""

    round: int
    n_sorties: int
    distance_km: float
    n_observations: int
    n_detected: int
    mass_covered: float  # 高置信格承载的后验密度质量比例 (0-1)
    converged: bool
    plateau: bool = False


@dataclass
class DecisionTrace:
    """一次运行的自适应闭环决策轨迹."""

    rounds: list[RoundTrace]
    termination: str  # converged | plateau | max_rounds
    mode: str = "simulation"  # simulation | replay (回放强制单轮)
    meta: dict = field(default_factory=dict)

    @property
    def n_rounds(self) -> int:
        return len(self.rounds)


def termination_from_rounds(rounds: list) -> str:
    """由末轮统计推断停止原因 (与 adaptive_loop 的停止语义一致)."""
    if not rounds:
        return TERMINATION_MAX_ROUNDS
    last = rounds[-1]
    if last.converged:
        return TERMINATION_CONVERGED
    if last.plateau:
        return TERMINATION_PLATEAU
    return TERMINATION_MAX_ROUNDS


def trace_from_result(result, mode: str = "simulation") -> DecisionTrace:
    """从 AdaptiveSurveyResult 构建决策轨迹."""
    rounds = [
        RoundTrace(
            round=r.round,
            n_sorties=r.n_sorties,
            distance_km=float(r.distance_km),
            n_observations=r.n_observations,
            n_detected=r.n_detected,
            mass_covered=float(r.mass_covered),
            converged=bool(r.converged),
            plateau=bool(r.plateau),
        )
        for r in result.rounds
    ]
    return DecisionTrace(
        rounds=rounds,
        termination=termination_from_rounds(result.rounds),
        mode=mode,
    )


# ============================================================
# 序列化 / 反序列化 (双向契约)
# ============================================================
def trace_to_dict(trace: DecisionTrace, region_name: str = "") -> dict:
    return {
        "schema": DECISION_TRACE_SCHEMA,
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "region": region_name,
        "mode": trace.mode,
        "n_rounds": trace.n_rounds,
        "termination": trace.termination,
        "rounds": [asdict(r) for r in trace.rounds],
        "meta": trace.meta,
    }


def trace_to_json(
    trace: DecisionTrace,
    path: str | Path | None = None,
    region_name: str = "",
    **kwargs,
) -> str:
    text = json.dumps(
        trace_to_dict(trace, region_name=region_name),
        ensure_ascii=False,
        indent=2,
        **kwargs,
    )
    if path is not None:
        Path(path).write_text(text, encoding="utf-8")
    return text


def _validate_round_trace(z: dict, idx: int) -> RoundTrace:
    def _num(name: str, lo: float | None = None, hi: float | None = None) -> float:
        if name not in z:
            raise ValueError(f"rounds[{idx}] 缺少字段 {name!r}")
        v = z[name]
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"rounds[{idx}].{name} 须为数值, 得到 {v!r}")
        v = float(v)
        if not math.isfinite(v):
            raise ValueError(f"rounds[{idx}].{name} 须为有限数")
        if lo is not None and v < lo:
            raise ValueError(f"rounds[{idx}].{name} 不能小于 {lo}")
        if hi is not None and v > hi:
            raise ValueError(f"rounds[{idx}].{name} 不能大于 {hi}")
        return v

    def _bool(name: str) -> bool:
        if name not in z:
            raise ValueError(f"rounds[{idx}] 缺少字段 {name!r}")
        v = z[name]
        if not isinstance(v, bool):
            raise ValueError(f"rounds[{idx}].{name} 须为布尔, 得到 {v!r}")
        return v

    return RoundTrace(
        round=int(_num("round", lo=0)),
        n_sorties=int(_num("n_sorties", lo=0)),
        distance_km=_num("distance_km", lo=0.0),
        n_observations=int(_num("n_observations", lo=0)),
        n_detected=int(_num("n_detected", lo=0)),
        mass_covered=_num("mass_covered", lo=0.0, hi=1.0),
        converged=_bool("converged"),
        plateau=_bool("plateau") if "plateau" in z else False,
    )


def trace_from_dict(d: dict) -> DecisionTrace:
    schema = d.get("schema", "")
    if schema != DECISION_TRACE_SCHEMA:
        raise ValueError(
            f"未知决策轨迹契约 schema: {schema!r} (期望 {DECISION_TRACE_SCHEMA})"
        )
    raw_rounds = d.get("rounds")
    if not isinstance(raw_rounds, list):
        raise ValueError("rounds 须为列表")
    rounds = [_validate_round_trace(z, i) for i, z in enumerate(raw_rounds)]

    termination = d.get("termination", "")
    if termination not in (
        TERMINATION_CONVERGED,
        TERMINATION_PLATEAU,
        TERMINATION_MAX_ROUNDS,
    ):
        raise ValueError(f"未知 termination: {termination!r}")

    mode = d.get("mode", "simulation")
    if not isinstance(mode, str) or not mode:
        raise ValueError(f"mode 须为非空字符串, 得到 {mode!r}")

    meta = d.get("meta") or {}
    if not isinstance(meta, dict):
        raise ValueError("meta 须为对象")
    return DecisionTrace(rounds=rounds, termination=termination, mode=mode, meta=meta)


def trace_from_json(text: str | Path) -> DecisionTrace:
    """JSON 字符串或文件路径 → DecisionTrace."""
    if isinstance(text, Path) or (
        isinstance(text, str) and not text.lstrip().startswith("{")
    ):
        text = Path(text).read_text(encoding="utf-8")
    return trace_from_dict(json.loads(text))
