"""AIS 船迹 × 溯源锥相交 (Wave CA2) — 违法倾废/排污嫌疑船候选清单.

"环保界 Palantir" 的执法级用例: 已定位污染羽流 (conf≥0.7 确认格) 沿流场
反向平流得到**溯源锥** (backtrack_2d_trajectory 的时序轨迹), 再与 AIS
船迹做时空相交 — 回答: **"这片污染可能经过的路径上, 哪艘船在什么时间从
附近经过?"** 与 BQ 的河流源归因互补: 那里归因"哪个排放口", 这里给
"哪个移动平台曾经接触过输运路径".

输出 (flotsam.ais-intersection/v1): 逐船接触记录排序 — proximity_score
= Σ 逐步距离权重 (高斯核, σ = proximity_km) × 航速因子 (过路行为权重),
供人工排查. **不是执法证据** — 排查线索而已 (诚实边界见下).

数据来源 (调用方职责, 本模块零网络依赖): 任何能转成
{"mmsi": int, "track": [{t, lon, lat}, ...]} 的 AIS 源 — 免费公开档如
Global Fishing Watch / NOAA MarineCadastre 历史下载, 或商业 AIS API.
输入是普通 dict 列表, 便于离线测试与源无关接入.

诚实边界:
1. 溯源锥无扩散项 (backtrack 不可逆边界) — 锥是"平流主导路径", 真实
   不确定度更宽; proximity_km (默认 5km) 是宽松接触半径而非精确锥宽.
2. AIS 记录稀疏: 时间线性插值仅限相邻记录间隔 ≤ max_gap_h (默认 3h),
   跨大缺口不虚构船的连续存在 (窗口内只在真实记录时刻附近评估).
3. 排触 ≠ 定责: 船在污染路径附近 ≠ 船排污; 渔船/货船正常过路也会被
   列入. verdict/contact 只是"值得人工看一眼"的排序线索.
4. 航速因子: 静止平台 (锚泊/停泊) 的"接触"降权 — 漂物从他旁边经过不
   构成"过路行为"; 但这不排除锚泊船排放 (人工判断).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .backtrack import BacktrackTrajectory, _haversine_km

AIS_INTERSECTION_SCHEMA = "flotsam.ais-intersection/v1"


@dataclass
class ShipContact:
    """单船接触结果 — 供排序与人工排查."""

    mmsi: int
    n_contacts: int                 # 窗口内落在接触半径的轨迹步数
    proximity_score: float           # Σ 距离权重 × 航速因子
    min_distance_km: float           # 最近接触距离 (无接触 = inf)
    mean_speed_ms: float             # 窗口内对地速度均值 (AIS 差分)
    first_contact_t: float | None    # 首次接触时刻 (无接触 None)
    last_contact_t: float | None     # 末次接触时刻

    def to_dict(self) -> dict:
        return {
            "mmsi": int(self.mmsi),
            "n_contacts": int(self.n_contacts),
            "proximity_score": float(self.proximity_score),
            "min_distance_km": float(self.min_distance_km),
            "mean_speed_ms": float(self.mean_speed_ms),
            "first_contact_t": self.first_contact_t,
            "last_contact_t": self.last_contact_t,
        }


@dataclass
class AisIntersection:
    """溯源锥 × AIS 船迹相交结果.

    verdict: "contact" (≥1 船有接触记录) | "no_contact" (零接触, 空清单
    如实返回 — 不虚构). ships 按奉献度降序.
    """

    verdict: str
    ships: list[ShipContact] = field(default_factory=list)
    n_ships_input: int = 0
    proximity_km: float = 5.0
    t_window: tuple[float, float] = (0.0, 0.0)  # (轨迹末端, 观测时刻)


def intersect_ais_with_cone(
    ais_records: list[dict],
    traj: BacktrackTrajectory,
    *,
    proximity_km: float = 5.0,
    max_gap_h: float = 3.0,
    min_speed_ms: float = 0.5,
) -> AisIntersection:
    """AIS 船迹 × 溯源锥时空相交.

    方法 (对每艘船):
    1. 取轨迹时间窗 [traj.times[-1], traj.times[0]] 内的 AIS 记录,
       按时间排序; 窗外记录丢弃.
    2. 相邻记录间隔 > max_gap_h 的位置视为 AIS 缺口: 缺口两端的记录
       **各自独立评估** (不跨缺口插值, 不虚构船的连续存在).
    3. 每条窗口内记录: 到锥 (n_points, n_steps+1) 各步位置的最近距离
       d_min(t) — 记录时刻与锥步时刻做时间配对 (最近步), 空间用 haversine.
       d_min ≤ proximity_km → 接触; 距离权重 = exp(−(d/σ)²), σ = proximity_km.
    4. 航速因子: 记录时刻的对地速度 (相邻记录差分, 缺口端点用单侧);
       speed < min_speed_ms → 权重 × 0.1 (静止平台降权, 不清零 — 锚泊船
       仍可能排放, 留给人工判断).
    5. 船奉献度 = Σ 接触权重; 排序输出; 零接触船不进清单.

    Args:
        ais_records: [{"mmsi": int, "track": [{"t", "lon", "lat"}, …]}, …]
        traj: backtrack_2d_trajectory 输出 (溯源锥)
        proximity_km: 接触半径 (默认 5km, 见诚实边界 1)
        max_gap_h: AIS 大缺口阈值 (默认 3h, 跨缺口不插值)
        min_speed_ms: "过路行为"航速下限 (默认 0.5 m/s, 低于降权)

    Returns:
        AisIntersection: verdict + 逐船接触 (奉献度降序).
    """
    # 锥时序: 单点集 (n_points, n_steps+1) 展平为 (时刻 → 位置集).
    cone_times = np.asarray(traj.times, dtype=np.float64)
    cone_lon = np.asarray(traj.lons, dtype=np.float64)
    cone_lat = np.asarray(traj.lats, dtype=np.float64)
    t_lo, t_hi = float(cone_times[-1]), float(cone_times[0])
    gap_s = max_gap_h * 3600.0
    sigma = max(proximity_km, 1e-6)

    result = AisIntersection(
        verdict="no_contact",
        n_ships_input=len(ais_records),
        proximity_km=float(proximity_km),
        t_window=(t_lo, t_hi),
    )

    for rec in ais_records:
        mmsi = int(rec["mmsi"])
        track = sorted(rec.get("track", []), key=lambda p: p["t"])
        # 窗口内记录
        in_win = [
            p for p in track if t_lo - gap_s <= p["t"] <= t_hi + gap_s
        ]
        if len(in_win) < 1:
            continue

        # 逐记录评估 (不跨缺口插值 — 每条记录独立与锥比对)
        contacts = 0
        score = 0.0
        d_best = np.inf
        t_first = t_last = None
        speeds = []
        for i, p in enumerate(in_win):
            pt, plon, plat = float(p["t"]), float(p["lon"]), float(p["lat"])
            # 时间配对: 锥上最近时刻步 (|t − cone_t| 最小)
            step = int(np.argmin(np.abs(cone_times - pt)))
            clon = cone_lon[:, step]
            clat = cone_lat[:, step]
            # 该步全部锥点位置 → 最近距离
            d = float(np.min(_haversine_km(plon, plat, clon, clat)))
            d_best = min(d_best, d)
            if d <= proximity_km:
                w_dist = float(np.exp(-((d / sigma) ** 2)))
                # 航速: 相邻 (同段, 不跨缺口) 差分
                seg = None
                for j, q in enumerate(track):
                    if q is p:
                        continue
                    dt = abs(q["t"] - pt)
                    if dt <= gap_s:
                        seg = (q, dt) if seg is None or dt < seg[1] else seg
                spd = 0.0
                if seg is not None:
                    q, dt = seg
                    dkm = float(_haversine_km(plon, plat, q["lon"], q["lat"]))
                    spd = dkm * 1000.0 / max(dt, 1.0)
                speeds.append(spd)
                speed_factor = 1.0 if spd >= min_speed_ms else 0.1
                contacts += 1
                score += w_dist * speed_factor
                if t_first is None or pt < t_first:
                    t_first = pt
                if t_last is None or pt > t_last:
                    t_last = pt

        if contacts == 0:
            continue  # 零接触不进清单 (诚实: 不给"路过远方"的船记分)
        mean_speed = float(np.mean(speeds)) if speeds else 0.0
        result.ships.append(
            ShipContact(
                mmsi=mmsi,
                n_contacts=contacts,
                proximity_score=score,
                min_distance_km=float(d_best),
                mean_speed_ms=mean_speed,
                first_contact_t=t_first,
                last_contact_t=t_last,
            )
        )

    result.ships.sort(key=lambda s: (-s.proximity_score, s.mmsi))
    if result.ships:
        result.verdict = "contact"
    return result


def intersection_to_dict(res: AisIntersection) -> dict:
    """AisIntersection → 可 JSON 序列化 dict (flotsam.ais-intersection/v1)."""
    return {
        "schema": AIS_INTERSECTION_SCHEMA,
        "verdict": res.verdict,
        "n_ships_input": int(res.n_ships_input),
        "n_ships": len(res.ships),
        "proximity_km": float(res.proximity_km),
        "t_window": [float(res.t_window[0]), float(res.t_window[1])],
        "ships": [s.to_dict() for s in res.ships],
    }


def intersection_from_dict(d: dict) -> AisIntersection:
    """dict (schema flotsam.ais-intersection/v1) → AisIntersection.

    CA8 读回器: 严格校验 — 未知 schema / 未知版本 / verdict 非枚举 /
    船记录缺关键字段 → ValueError, 不猜测. (消费方: 历史相交结果
    复盘 / 工作台离线载入.)
    """
    schema = d.get("schema", "")
    if not schema.startswith("flotsam.ais-intersection/"):
        raise ValueError(f"未知的相交结果 schema: {schema!r}")
    version = schema.split("/", 1)[1]
    if version != "v1":
        raise ValueError(f"不支持的相交结果版本: {version} (本模块支持 v1)")
    verdict = d.get("verdict")
    if verdict not in ("contact", "no_contact"):
        raise ValueError(f"verdict 须为 contact|no_contact, 得到 {verdict!r}")
    ships = []
    for i, s in enumerate(d.get("ships", [])):
        try:
            ships.append(
                ShipContact(
                    mmsi=int(s["mmsi"]),
                    n_contacts=int(s["n_contacts"]),
                    proximity_score=float(s["proximity_score"]),
                    min_distance_km=float(s["min_distance_km"]),
                    mean_speed_ms=float(s["mean_speed_ms"]),
                    first_contact_t=s.get("first_contact_t"),
                    last_contact_t=s.get("last_contact_t"),
                )
            )
        except KeyError as e:
            raise ValueError(f"ships[{i}] 缺关键字段 {e} (mmsi 等)") from e
    tw = d.get("t_window", [0.0, 0.0])
    return AisIntersection(
        verdict=verdict,
        ships=ships,
        n_ships_input=int(d.get("n_ships_input", 0)),
        proximity_km=float(d.get("proximity_km", 5.0)),
        t_window=(float(tw[0]), float(tw[1])),
    )


# ============================================================
# CLI — 轨迹锥 JSON + AIS JSON → 相交清单 (离线, 零网络)
# ============================================================

def _traj_from_json(path: Path):
    """从 JSON 读回锥轨迹 (times/lons/lats 列表 → BacktrackTrajectory).

    形状自恢复: n_points × n_times = len(lons), n_times = len(times)
    (锥导出格式 {points: n, times, lons, lats} — points 是计数不是列表).
    """
    d = json.loads(path.read_text())
    lons = np.asarray(d["lons"], dtype=np.float64)
    lats = np.asarray(d["lats"], dtype=np.float64)
    times = np.asarray(d["times"], dtype=np.float64)
    shape = (lons.size // times.size, times.size)
    return BacktrackTrajectory(
        lons=lons.reshape(shape), lats=lats.reshape(shape), times=times
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m flotsam_pipeline.ais_intersect",
        description="AIS 船迹 × 溯源锥相交 → 嫌疑过路船候选清单 (排查线索, 非执法证据)",
    )
    p.add_argument("ais_json", help="AIS 记录 JSON: [{mmsi, track:[{t,lon,lat}]}]")
    p.add_argument("cone_json", help="溯源锥 JSON: {points, times, lons, lats}")
    p.add_argument("--proximity-km", type=float, default=5.0)
    p.add_argument("--max-gap-h", type=float, default=3.0)
    args = p.parse_args(argv)

    traj = _traj_from_json(Path(args.cone_json))
    ais = json.loads(Path(args.ais_json).read_text())
    res = intersect_ais_with_cone(
        ais, traj, proximity_km=args.proximity_km, max_gap_h=args.max_gap_h
    )
    print(json.dumps(intersection_to_dict(res), ensure_ascii=False, indent=1))
    return 0 if res.verdict == "contact" else 1


if __name__ == "__main__":
    sys.exit(main())
