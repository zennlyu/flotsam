"""
observation_io — Observation 上传契约 (JSON 导出 / 回读 + 校验)
================================================================

RFC 0002 模式 3 (human-in-the-loop) 的数据边界: 规划器产出
mission_plan.json, 人工机组 / 外部飞行平台按此飞行, 事后把观测上传为
本模块定义的 JSON 契约. `ReplayExecutor` (drone_simulator.py) 再把这批
观测回放进 run_adaptive_loop, 让同化/报告层无需感知观测来自仿真还是
真实飞行.

约定 (与 plan_io 对齐):
- schema 字段固定为 "flotsam.observations/v1", 破坏性变更升版本号
- 所有时间同时给出 unix seconds (机器权威) 和 ISO 8601 UTC (人类可读)
- observations_from_dict 只依赖 unix 字段, ISO 仅为展示
- 回读时做边界校验 (count≥0 整数, confidence∈[0,1], lat∈[-90,90],
  经纬度/时刻有限), 并按时间升序返回 (executor 保证 1: 时序)

设计参考: docs/rfcs/0002-drone-task-planner-api.md "模式 3"
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

from .models import Observation

SCHEMA = "flotsam.observations/v1"


def _iso(t_unix: float) -> str:
    return pd.Timestamp(t_unix, unit="s").isoformat() + "Z"


def observations_to_dict(
    observations: list[Observation],
    region_name: str = "",
    mission_plan_ref: str = "",
    meta: dict | None = None,
) -> dict:
    """list[Observation] → 可 JSON 序列化的 dict (schema v1).

    Args:
        observations: 观测列表 (导出前按时间升序排序)
        region_name: 区域名称 (展示用)
        mission_plan_ref: 本批观测所履行的 mission_plan.json 标识 (可选,
            展示用; 用于把"计划 ↔ 观测"关联起来)
        meta: 自由元数据 (机型/飞手/上传工具等, 展示用)
    """
    obs = sorted(observations, key=lambda o: o.t)
    return {
        "schema": SCHEMA,
        "uploaded_at": _iso(pd.Timestamp.now(tz="UTC").timestamp()),
        "region": region_name,
        "mission_plan_ref": mission_plan_ref,
        "n_observations": len(obs),
        "observations": [
            {
                "t": o.t,
                "t_iso": _iso(o.t),
                "lon": o.lon,
                "lat": o.lat,
                "count": o.count,
                "confidence": o.confidence,
                "drone_id": o.drone_id,
            }
            for o in obs
        ],
        "meta": meta or {},
    }


def observations_to_json(
    observations: list[Observation], path: str | Path | None = None, **kwargs
) -> str:
    """list[Observation] → JSON 字符串; 给定 path 时同时写文件."""
    text = json.dumps(
        observations_to_dict(observations, **kwargs), ensure_ascii=False, indent=2
    )
    if path is not None:
        Path(path).write_text(text, encoding="utf-8")
    return text


def _validate_observation(o: dict, idx: int) -> Observation:
    """单条观测 dict → Observation, 越界即抛 ValueError (带索引定位)."""

    def _finite_number(key: str) -> float:
        if key not in o:
            raise ValueError(f"观测 #{idx} 缺少字段 {key!r}")
        v = o[key]
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            raise ValueError(f"观测 #{idx} 的 {key!r} 不是数字: {v!r}")
        v = float(v)
        if not math.isfinite(v):
            raise ValueError(f"观测 #{idx} 的 {key!r} 非有限值: {v!r}")
        return v

    t = _finite_number("t")
    lon = _finite_number("lon")
    lat = _finite_number("lat")

    if not (-90.0 <= lat <= 90.0):
        raise ValueError(f"观测 #{idx} 的 lat 超出 [-90, 90]: {lat}")

    # count: 非负整数 (JSON 里允许 3 或 3.0, 但必须是整数值)
    if "count" not in o:
        raise ValueError(f"观测 #{idx} 缺少字段 'count'")
    c = o["count"]
    if isinstance(c, bool) or not isinstance(c, (int, float)):
        raise ValueError(f"观测 #{idx} 的 count 不是数字: {c!r}")
    if c < 0 or float(c) != int(c):
        raise ValueError(f"观测 #{idx} 的 count 须为非负整数: {c!r}")
    count = int(c)

    # confidence: [0, 1]
    if "confidence" not in o:
        raise ValueError(f"观测 #{idx} 缺少字段 'confidence'")
    conf = o["confidence"]
    if isinstance(conf, bool) or not isinstance(conf, (int, float)):
        raise ValueError(f"观测 #{idx} 的 confidence 不是数字: {conf!r}")
    conf = float(conf)
    if not (0.0 <= conf <= 1.0):
        raise ValueError(f"观测 #{idx} 的 confidence 超出 [0, 1]: {conf}")

    drone_id = o.get("drone_id", -1)
    if isinstance(drone_id, bool) or not isinstance(drone_id, (int, float)):
        raise ValueError(f"观测 #{idx} 的 drone_id 不是数字: {drone_id!r}")

    return Observation(
        t=t,
        lon=lon,
        lat=lat,
        count=count,
        confidence=conf,
        drone_id=int(drone_id),
    )


def observations_from_dict(d: dict) -> list[Observation]:
    """dict (schema v1) → list[Observation], 按时间升序.

    校验 schema 版本与每条观测的边界 (见 _validate_observation).
    空观测列表合法 (一次"无发现"的飞行), 返回 [].
    """
    schema = d.get("schema", "")
    if not schema.startswith("flotsam.observations/"):
        raise ValueError(f"未知的观测 schema: {schema!r}")
    version = schema.split("/", 1)[1]
    if version != "v1":
        raise ValueError(f"不支持的观测 schema 版本: {version} (本模块支持 v1)")

    raw = d.get("observations", [])
    if not isinstance(raw, list):
        raise ValueError(f"observations 须为列表, 实为 {type(raw).__name__}")

    obs = [_validate_observation(o, i) for i, o in enumerate(raw)]
    obs.sort(key=lambda o: o.t)  # executor 保证 1: 时序
    return obs


def observations_from_json(text: str | Path) -> list[Observation]:
    """JSON 字符串或文件路径 → list[Observation]."""
    if isinstance(text, Path) or (
        isinstance(text, str) and not text.lstrip().startswith("{")
    ):
        text = Path(text).read_text(encoding="utf-8")
    return observations_from_dict(json.loads(text))


def merge_observation_files(
    paths: list[str | Path], dedupe: bool = False
) -> tuple[list[Observation], dict]:
    """合并多个观测上传文件 (多机组/多架次 → 单批回放).

    每个输入都走 `observations_from_json` 的完整校验; 合并后按时间升序.
    默认**保留全部**观测 (两架机在同一位置各自检出是真实数据, 不能静默
    丢弃); `dedupe=True` 时剔除完全重复记录 (t/lon/lat/count/confidence/
    drone_id 全同 — 通常是同一文件被重复上传).

    Returns:
        (合并后的观测列表, 合并信息 dict: 每文件条数/重复剔除数/region 决议)

    Raises:
        ValueError: 任一输入校验失败 (带文件名定位)
    """
    all_obs: list[Observation] = []
    per_file: list[dict] = []
    regions: list[str] = []
    plan_refs: list[str] = []
    for p in paths:
        p = Path(p)
        if not p.exists():
            raise ValueError(f"观测文件不存在: {p}")
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise ValueError(f"观测文件 {p} 不是合法 JSON: {e}") from e
        try:
            obs = observations_from_dict(d)  # 完整校验, 失败抛 ValueError
        except ValueError as e:
            raise ValueError(f"观测文件 {p} 校验失败: {e}") from e
        all_obs.extend(obs)
        per_file.append({"file": str(p), "n_observations": len(obs)})
        if d.get("region"):
            regions.append(d["region"])
        if d.get("mission_plan_ref"):
            plan_refs.append(d["mission_plan_ref"])

    all_obs.sort(key=lambda o: o.t)  # 跨文件全局时序

    n_dupes = 0
    if dedupe:
        seen: set[tuple] = set()
        kept: list[Observation] = []
        for o in all_obs:
            key = (o.t, o.lon, o.lat, o.count, o.confidence, o.drone_id)
            if key in seen:
                n_dupes += 1
                continue
            seen.add(key)
            kept.append(o)
        all_obs = kept

    # region / plan_ref 决议: 各输入一致才保留, 否则留空 (不猜)
    region = regions[0] if regions and len(set(regions)) == 1 else ""
    plan_ref = plan_refs[0] if plan_refs and len(set(plan_refs)) == 1 else ""

    info = {
        "files": per_file,
        "n_total": len(all_obs),
        "n_duplicates_removed": n_dupes,
        "region": region,
        "region_conflict": len(set(regions)) > 1,
        "mission_plan_ref": plan_ref,
    }
    return all_obs, info


# ============================================================
# CLI: 模板生成 / 上传校验 (RFC 0002 模式 3 的机组侧工具)
# ============================================================
def make_template(region_name: str = "", mission_plan_ref: str = "") -> dict:
    """生成上传模板 (空观测 + 字段说明).

    机组拿到 mission_plan.json 飞行后, 用本模板填写观测; `_readme` 仅为
    说明, 回读时被忽略. 填好后用 `--check` 校验, 再用
    `run_pipeline --observations` 回放.
    """
    return {
        "schema": SCHEMA,
        "uploaded_at": "",  # 展示用; 校验不依赖
        "region": region_name,
        "mission_plan_ref": mission_plan_ref,
        "n_observations": 0,  # 展示用; 以 observations 实际条数为准
        "observations": [],
        "meta": {},
        "_readme": [
            "在 observations 数组中每条记录一个检测事件:",
            "  t          检测时刻 (unix 秒, 机器权威)",
            "  t_iso      同一时刻的 ISO 8601 UTC (人类可读, 可选)",
            "  lon, lat   检测位置 (度; lat 须在 [-90, 90])",
            "  count      检测到的聚集物数量 (非负整数)",
            "  confidence 检测置信度 (0-1, 受风况/光照等影响)",
            "  drone_id   机组/平台编号 (整数, 缺省 -1)",
            '示例: {"t": 1755400000, "lon": 122.5, "lat": 31.2, '
            '"count": 5, "confidence": 0.85, "drone_id": 0}',
            "填好后校验: python -m flotsam_pipeline.observation_io --check <本文件>",
            "回放进管线: python -m flotsam_pipeline.run_pipeline "
            "--region <区域> --observations <本文件>",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="flotsam_pipeline.observation_io",
        description="人工机组观测上传契约工具 (RFC 0002 模式 3): 生成模板 / 校验上传文件",
    )
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument(
        "--template",
        action="store_true",
        help="生成上传模板 (空观测 + 字段说明), 写到 --out 或打印到 stdout",
    )
    g.add_argument(
        "--check",
        metavar="JSON",
        help="校验上传文件 (schema/字段/边界), 合法退出码 0, 否则 1",
    )
    g.add_argument(
        "--merge",
        nargs="+",
        metavar="JSON",
        help=(
            "合并多个观测上传文件为一个 (多机组/多架次 → 单批回放). "
            "逐文件完整校验后按时间升序合并; 写到 --out 或打印到 stdout. "
            "--dedupe 剔除完全重复记录 (默认保留全部, 不静默丢数据)"
        ),
    )
    ap.add_argument(
        "--out",
        type=str,
        default=None,
        help="--template/--merge 的输出路径 (缺省打印到 stdout)",
    )
    ap.add_argument("--region", type=str, default="", help="模板区域名 (展示用)")
    ap.add_argument(
        "--plan-ref", type=str, default="", help="模板关联的 mission_plan 标识 (展示用)"
    )
    ap.add_argument(
        "--dedupe",
        action="store_true",
        help="--merge 时剔除完全重复的观测记录 (t/lon/lat/count/conf/drone_id 全同)",
    )
    args = ap.parse_args(argv)

    if args.template:
        text = json.dumps(
            make_template(region_name=args.region, mission_plan_ref=args.plan_ref),
            ensure_ascii=False,
            indent=2,
        )
        if args.out:
            Path(args.out).write_text(text + "\n", encoding="utf-8")
            print(f"✓ 模板已生成: {args.out}")
            print(
                "  填写 observations 后校验: "
                f"python -m flotsam_pipeline.observation_io --check {args.out}"
            )
        else:
            print(text)
        return 0

    if args.merge:
        try:
            obs, info = merge_observation_files(args.merge, dedupe=args.dedupe)
        except ValueError as e:
            print(f"✗ 合并失败: {e}", file=sys.stderr)
            return 1
        meta = {
            "merged_from": [f["file"] for f in info["files"]],
            "n_duplicates_removed": info["n_duplicates_removed"],
        }
        if info["region_conflict"]:
            meta["region_conflict"] = True  # 各输入区域不一致, 如实标注
        text = observations_to_json(
            obs,
            region_name=info["region"],
            mission_plan_ref=info["mission_plan_ref"],
            meta=meta,
        )
        if args.out:
            Path(args.out).write_text(text + "\n", encoding="utf-8")
            print(f"✓ 已合并 {len(info['files'])} 个文件 → {args.out}")
        else:
            # stdout 只放纯 JSON (可管道); 摘要走 stderr
            print(text)
        # 人类摘要一律 stderr, 保证 stdout 的 JSON 干净可解析
        summary = f"{info['n_total']} 条观测" + (
            f" (剔除重复 {info['n_duplicates_removed']} 条)"
            if info["n_duplicates_removed"]
            else ""
        )
        print(f"  {summary}", file=sys.stderr)
        if info["region_conflict"]:
            print(
                "  ⚠ 各输入文件的 region 不一致, 合并结果 region 留空", file=sys.stderr
            )
        if args.out:
            print(
                "  校验: python -m flotsam_pipeline.observation_io "
                f"--check {args.out}"
            )
        return 0

    # --check
    path = Path(args.check)
    if not path.exists():
        print(f"✗ 文件不存在: {path}")
        return 1
    try:
        obs = observations_from_json(path)
    except (ValueError, json.JSONDecodeError) as e:
        print(f"✗ 校验失败: {e}")
        return 1
    total = sum(o.count for o in obs)
    ids = sorted({o.drone_id for o in obs})
    print(f"✓ 校验通过: {len(obs)} 条观测, 累计检出 {total}, 机组 {ids}")
    if obs:
        t0 = pd.Timestamp(obs[0].t, unit="s").isoformat()
        t1 = pd.Timestamp(obs[-1].t, unit="s").isoformat()
        print(f"  时间范围: {t0} → {t1} (UTC)")
    print(
        "  回放进管线: python -m flotsam_pipeline.run_pipeline "
        f"--region <区域> --observations {path}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
