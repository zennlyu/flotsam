"""
flotsam_watershed.autonomy_bridge — 外部 3D/飞控契约桥接与多周全自动运营飞轮
================================================================================

落实两大工程与 AI 闭环能力:

1. **外部 3D 拟真 (UE5/Isaac Sim) / 飞控 (PX4/DJI) 契约双向桥接**:
   严守仓库开源边界 (不引入任何飞控固件代码或视觉权重):
   - 出站: `export_watershed_mission_plan` 把 EIG 排序巡检格打包为标准
     `flotsam.mission-plan/v1` (兼容 `flotsam_pipeline.plan_io`), 并附带高度模式指令
   - 入站: `ingest_external_detections` 把外部检测 JSON 严格校验并转为
     `flotsam.site-observations/v1`
   - 闭环: `run_external_replay_step` 直接用外部观测运行同化 + 暴雨逃逸 + MILP+CVRP

2. **多周全自动滚动运营与反弹学习飞轮 (`WatershedEvidenceLedger` + `run_multiweek_autonomy_cycle`)**:
   - SQLite 时空证据账本持久化记录每周巡检、工单、复飞 3D 核销与偷倒复发事件
   - **在线学习每个点位的真实偷倒反弹周期 τ_i**: 根据复发间隔与未复发右删失观测动态更新
     `tau_est_days`, 惯犯点的估计误差 `tau_mae_days` 随周数显著收敛
   - **外包造假自动拦截与强制返工闭环**: 复飞 3D 差分不达标 (<80%) 自动标记 `fraud_strikes`
     并将残留垃圾转入下周强制重清队列, 防止带着未清堆点进入暴雨周
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from flotsam_pipeline.models import MissionPlan, Sortie, Waypoint, WindWindow

from .cleanup_optimizer import (
    CleanupOptimizerConfig,
    compute_road_distance_matrices,
    plan_multitrip_cvrp,
    solve_joint_cleanup_milp,
)
from .contracts import site_observations_from_dict
from .land_mobilization import compute_d8_routing, simulate_land_mobilization
from .land_prior import build_land_risk_prior, rank_survey_cells_eig
from .models import (
    SITE_OBSERVATIONS_SCHEMA,
    WASTE_BULK_DENSITY_T_PER_M3,
    WASTE_CLASSES,
    CleanupPlan,
    CleanupVerification,
    DumpSite,
    SiteObservation,
    StormScenario,
    WatershedGraph,
)
from .site_assimilation import WatershedBeliefField
from .synthetic_watershed import (
    build_benchmark_dump_sites,
    build_benchmark_watershed,
    build_storm_scenario,
)
from .watershed_simulator import (
    WatershedDroneSimulator,
    WatershedDroneSpec,
    false_alarm_rate_for_cell,
    order_cells_nearest_neighbor,
)


# ============================================================
# 一、外部 3D 仿真 / 飞控标准契约桥接 (Pure Contract Bridge)
# ============================================================
def export_watershed_mission_plan(
    wg: WatershedGraph,
    cells: list[tuple[int, int]],
    *,
    spec: WatershedDroneSpec | None = None,
    altitude_mode: str = "high_scan",
    start_unix: float = 1_760_000_000.0,
    max_cells_per_sortie: int = 35,
    round_idx: int = 1,
) -> MissionPlan:
    """将流域巡检目标格打包为标准 flotsam.mission-plan/v1 (零飞控固件依赖)."""
    dspec = spec or WatershedDroneSpec()
    if altitude_mode not in ("high_scan", "low_3d_verify"):
        raise ValueError(f"invalid altitude_mode: {altitude_mode!r}")

    depot = next(
        (n for n in wg.road_nodes if n.node_id == wg.depot_node_id),
        None,
    )
    if depot is not None:
        depot_r = int(np.argmin(np.abs(wg.lat - depot.lat)))
        depot_c = int(np.argmin(np.abs(wg.lon - depot.lon)))
        base_lon, base_lat = float(depot.lon), float(depot.lat)
    else:
        depot_r, depot_c = wg.nlat // 2, wg.nlon // 2
        base_lon, base_lat = float(wg.lon[depot_c]), float(wg.lat[depot_r])

    ordered = order_cells_nearest_neighbor(cells, start=(depot_r, depot_c))
    agl_m = 25.0 if altitude_mode == "low_3d_verify" else 95.0
    hover_s = dspec.hover_verify_s if altitude_mode == "low_3d_verify" else 6.0

    def _dist_km(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
        coslat = max(float(np.cos(np.deg2rad(0.5 * (lat1 + lat2)))), 1e-3)
        return float(np.hypot((lon2 - lon1) * 111.32 * coslat, (lat2 - lat1) * 111.32))

    sorties: list[Sortie] = []
    cur_t = float(start_unix)
    chunk_size = max(1, int(max_cells_per_sortie))

    for s_idx in range(0, len(ordered), chunk_size):
        chunk = ordered[s_idx : s_idx + chunk_size]
        waypoints: list[Waypoint] = [
            Waypoint(lon=base_lon, lat=base_lat, t_arrive=cur_t)
        ]
        prev_lon, prev_lat = base_lon, base_lat
        dist_km = 0.0
        t_cursor = cur_t

        for r, c in chunk:
            lo, la = float(wg.lon[c]), float(wg.lat[r])
            leg_km = _dist_km(prev_lon, prev_lat, lo, la)
            dist_km += leg_km
            t_cursor += (leg_km * 1000.0) / max(dspec.cruise_speed_ms, 1.0)
            waypoints.append(Waypoint(lon=lo, lat=la, t_arrive=round(t_cursor, 2)))
            t_cursor += hover_s
            prev_lon, prev_lat = lo, la

        ret_km = _dist_km(prev_lon, prev_lat, base_lon, base_lat)
        dist_km += ret_km
        t_cursor += (ret_km * 1000.0) / max(dspec.cruise_speed_ms, 1.0)

        sorties.append(
            Sortie(
                drone_id=dspec.drone_id + (s_idx // chunk_size),
                waypoints=waypoints,
                t_start=cur_t,
                t_end=round(t_cursor, 2),
                target_cells=[(int(r), int(c)) for r, c in chunk],
                distance_km=round(dist_km, 3),
                round=round_idx,
            )
        )
        cur_t = t_cursor + 1800.0  # 换电/充电间隙

    win_end = cur_t if sorties else start_unix + 3600.0
    return MissionPlan(
        sorties=sorties,
        wind_windows=[
            WindWindow(
                t_start=float(start_unix),
                t_end=float(win_end),
                max_wind_ms=dspec.max_wind_ms,
            )
        ],
        meta={
            "watershed_id": wg.watershed_id,
            "altitude_mode": altitude_mode,
            "recommended_agl_m": agl_m,
            "n_target_cells": len(ordered),
            "honest_note": "标准任务航线契约 (flotsam.mission-plan/v1), 不含飞控固件指令",
        },
    )


def ingest_external_detections(
    raw_records: list[dict[str, Any]],
    *,
    watershed_id: str = "external_bridge",
    default_t_unix: float = 1_760_000_000.0,
) -> list[SiteObservation]:
    """把外部 3D 仿真 / 视觉推理输出的原始 JSON 列表规范化并严格校验为 SiteObservation 列表."""
    normalized = []
    for idx, rec in enumerate(raw_records):
        wclass = str(rec.get("waste_class", rec.get("class_label", "bulky_mixed")))
        if wclass not in WASTE_CLASSES:
            wclass = "bulky_mixed"
        vol = float(rec.get("volume_m3", 0.0))
        vol_sigma = float(rec.get("volume_sigma_m3", max(0.0, 0.25 * vol)))
        normalized.append(
            {
                "t": float(rec.get("t", default_t_unix + idx * 15.0)),
                "lon": float(rec["lon"]),
                "lat": float(rec["lat"]),
                "count": int(rec.get("count", 1)),
                "confidence": float(rec.get("confidence", 0.85)),
                "drone_id": int(rec.get("drone_id", 0)),
                "domain": str(rec.get("domain", "land")),
                "area_m2": float(rec.get("area_m2", max(0.0, vol * 2.2))),
                "volume_m3": vol,
                "volume_sigma_m3": vol_sigma,
                "waste_class": wclass,
                "change_type": str(rec.get("change_type", "new")),
                "site_ref": str(rec.get("site_ref", "")),
            }
        )

    payload = {
        "schema": SITE_OBSERVATIONS_SCHEMA,
        "watershed_id": watershed_id,
        "n_observations": len(normalized),
        "observations": normalized,
    }
    return site_observations_from_dict(payload)


def run_external_replay_step(
    wg: WatershedGraph,
    storm: StormScenario,
    observations: list[SiteObservation],
    *,
    surveyed_cells: list[tuple[int, int]] | None = None,
    altitude_mode: str = "low_3d_verify",
    budget_limit: float = 6500.0,
    conf_threshold: float = 0.70,
) -> tuple[WatershedBeliefField, list[DumpSite], CleanupPlan]:
    """外部观测回放决策入口: 完全绕过内建仿真器, 直接驱动大脑产出清理调度方案."""
    pf = build_land_risk_prior(wg)
    belief = WatershedBeliefField.from_prior(wg, pf)

    # 若调用方未单独传 surveyed_cells, 把观测所在像元计入已扫网格
    if surveyed_cells is None:
        cells_seen: list[tuple[int, int]] = []
        seen: set[tuple[int, int]] = set()
        for o in observations:
            r = int(np.argmin(np.abs(wg.lat - o.lat)))
            c = int(np.argmin(np.abs(wg.lon - o.lon)))
            if (r, c) not in seen:
                seen.add((r, c))
                cells_seen.append((r, c))
        surveyed_cells = cells_seen

    belief.update(
        surveyed_cells,
        observations,
        altitude_mode=altitude_mode,
        use_context_p_fa=True,
    )
    confirmed = belief.extract_confirmed_sites(conf_threshold=conf_threshold)
    d8 = compute_d8_routing(wg)
    mob = simulate_land_mobilization(wg, confirmed, storm, routing=d8)
    plan = solve_joint_cleanup_milp(
        wg,
        confirmed,
        storm,
        mob,
        config=CleanupOptimizerConfig(budget_limit=budget_limit),
    )
    return belief, confirmed, plan


# ============================================================
# 二、SQLite 时空证据账本与多周全自动反弹学习飞轮
# ============================================================
class WatershedEvidenceLedger:
    """持久化流域运营账本 (SQLite) — 在线学习各点位真实偷倒反弹周期 τ_i."""

    def __init__(self, db_path: str | Path = ":memory:"):
        self.db_path = str(db_path)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS sites_memory (
                site_id TEXT PRIMARY KEY,
                row_idx INTEGER NOT NULL,
                col_idx INTEGER NOT NULL,
                tau_prior_days REAL NOT NULL,
                tau_est_days REAL NOT NULL,
                obs_weight REAL NOT NULL,
                n_cleanups INTEGER NOT NULL DEFAULT 0,
                n_rebounds INTEGER NOT NULL DEFAULT 0,
                last_cleaned_day REAL,
                fraud_strikes INTEGER NOT NULL DEFAULT 0,
                pending_rework INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS work_orders (
                order_id TEXT PRIMARY KEY,
                week INTEGER NOT NULL,
                site_id TEXT NOT NULL,
                est_mass_t REAL NOT NULL,
                cost REAL NOT NULL,
                verified INTEGER NOT NULL,
                removal_ratio REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS rebound_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                week INTEGER NOT NULL,
                site_id TEXT NOT NULL,
                elapsed_days REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS weekly_cycles (
                week INTEGER PRIMARY KEY,
                precip_peak_mm_h REAL NOT NULL,
                wind_peak_ms REAL NOT NULL,
                cleaned_t REAL NOT NULL,
                cost_yuan REAL NOT NULL,
                river_export_t REAL NOT NULL,
                fraud_caught INTEGER NOT NULL,
                rebounds_detected INTEGER NOT NULL,
                tau_mae_days REAL NOT NULL
            );
            """)
        self.conn.commit()

    def register_site_if_absent(
        self, site_id: str, row: int, col: int, *, tau_prior_days: float = 28.0
    ) -> None:
        self.conn.execute(
            """
            INSERT OR IGNORE INTO sites_memory
            (site_id, row_idx, col_idx, tau_prior_days, tau_est_days, obs_weight)
            VALUES (?, ?, ?, ?, ?, 1.0)
            """,
            (site_id, int(row), int(col), float(tau_prior_days), float(tau_prior_days)),
        )
        self.conn.commit()

    def record_cleanup_verification(
        self,
        week: int,
        order_id: str,
        site_id: str,
        est_mass_t: float,
        cost: float,
        verif: CleanupVerification,
        *,
        day_now: float,
    ) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO work_orders
            (order_id, week, site_id, est_mass_t, cost, verified, removal_ratio)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                order_id,
                int(week),
                site_id,
                float(est_mass_t),
                float(cost),
                1 if verif.verified else 0,
                float(verif.removal_ratio),
            ),
        )
        if verif.verified:
            self.conn.execute(
                """
                UPDATE sites_memory
                SET n_cleanups = n_cleanups + 1,
                    last_cleaned_day = ?,
                    pending_rework = 0
                WHERE site_id = ?
                """,
                (float(day_now), site_id),
            )
        else:
            # 核销不通过: 记入造假违约记录并挂起强制下周重清标志
            self.conn.execute(
                """
                UPDATE sites_memory
                SET fraud_strikes = fraud_strikes + 1,
                    pending_rework = 1
                WHERE site_id = ?
                """,
                (site_id,),
            )
        self.conn.commit()

    def record_rebound_observation(
        self, week: int, site_id: str, elapsed_days: float, *, detected: bool
    ) -> None:
        """用本周真实复发/未复发观测共轭修正站点特征反弹周期 τ_est_days."""
        row = self.conn.execute(
            "SELECT tau_est_days, obs_weight, n_rebounds FROM sites_memory WHERE site_id = ?",
            (site_id,),
        ).fetchone()
        if row is None:
            return
        tau_old = float(row["tau_est_days"])
        w_old = float(row["obs_weight"])
        n_reb = int(row["n_rebounds"])

        if detected:
            # 经验周期估算: 经历 elapsed 天就复发, 说明特征反弹周期约为 elapsed / 0.72
            t_eff = float(np.clip(elapsed_days / 0.72, 4.0, 60.0))
            w_obs = 2.0
            tau_new = (w_old * tau_old + w_obs * t_eff) / (w_old + w_obs)
            self.conn.execute(
                """
                UPDATE sites_memory
                SET tau_est_days = ?, obs_weight = ?, n_rebounds = ?, last_cleaned_day = NULL
                WHERE site_id = ?
                """,
                (round(tau_new, 3), round(w_old + w_obs, 3), n_reb + 1, site_id),
            )
            self.conn.execute(
                "INSERT INTO rebound_events (week, site_id, elapsed_days) VALUES (?, ?, ?)",
                (int(week), site_id, float(elapsed_days)),
            )
        else:
            # 右删失未复发观测: 若已平稳度过 >=12 天且未反弹, 柔和调高预期反弹周期
            if elapsed_days >= 12.0:
                t_censored = float(np.clip(elapsed_days * 1.9, tau_old, 58.0))
                w_obs = 0.75
                tau_new = (w_old * tau_old + w_obs * t_censored) / (w_old + w_obs)
                self.conn.execute(
                    "UPDATE sites_memory SET tau_est_days = ?, obs_weight = ? WHERE site_id = ?",
                    (round(tau_new, 3), round(w_old + w_obs, 3), site_id),
                )
        self.conn.commit()

    def build_rebound_history_map(
        self, day_now: float
    ) -> dict[tuple[int, int], tuple[float, float]]:
        rows = self.conn.execute(
            "SELECT row_idx, col_idx, last_cleaned_day, tau_est_days FROM sites_memory WHERE last_cleaned_day IS NOT NULL"
        ).fetchall()
        out: dict[tuple[int, int], tuple[float, float]] = {}
        for r in rows:
            days_ago = max(0.0, float(day_now) - float(r["last_cleaned_day"]))
            out[(int(r["row_idx"]), int(r["col_idx"]))] = (
                days_ago,
                float(r["tau_est_days"]),
            )
        return out

    def pending_rework_site_ids(self) -> set[str]:
        rows = self.conn.execute(
            "SELECT site_id FROM sites_memory WHERE pending_rework = 1"
        ).fetchall()
        return {str(r["site_id"]) for r in rows}

    def site_tau_estimates(self) -> dict[str, dict[str, float | int]]:
        rows = self.conn.execute(
            "SELECT site_id, tau_prior_days, tau_est_days, n_cleanups, n_rebounds, fraud_strikes FROM sites_memory"
        ).fetchall()
        return {
            str(r["site_id"]): {
                "tau_prior_days": float(r["tau_prior_days"]),
                "tau_est_days": float(r["tau_est_days"]),
                "n_cleanups": int(r["n_cleanups"]),
                "n_rebounds": int(r["n_rebounds"]),
                "fraud_strikes": int(r["fraud_strikes"]),
            }
            for r in rows
        }

    def record_weekly_cycle(
        self,
        *,
        week: int,
        precip_peak_mm_h: float,
        wind_peak_ms: float,
        cleaned_t: float,
        cost_yuan: float,
        river_export_t: float,
        fraud_caught: int,
        rebounds_detected: int,
        tau_mae_days: float,
    ) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO weekly_cycles
            (week, precip_peak_mm_h, wind_peak_ms, cleaned_t, cost_yuan,
             river_export_t, fraud_caught, rebounds_detected, tau_mae_days)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                int(week),
                float(precip_peak_mm_h),
                float(wind_peak_ms),
                float(cleaned_t),
                float(cost_yuan),
                float(river_export_t),
                int(fraud_caught),
                int(rebounds_detected),
                float(tau_mae_days),
            ),
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()


@dataclass
class MultiweekReport:
    """多周全自动滚动运营与数据飞轮结果."""

    watershed_id: str
    n_weeks: int
    weekly_metrics: list[dict]
    tau_mae_initial_days: float
    tau_mae_final_days: float
    total_fraud_caught: int
    total_rework_recovered: int
    total_rebounds_detected: int
    storm_week_river_export_autonomy_t: float
    storm_week_river_export_passive_t: float
    storm_week_river_reduction_vs_passive_pct: float
    site_tau_comparison: list[dict] = field(default_factory=list)


def run_multiweek_autonomy_cycle(
    *,
    n_weeks: int = 4,
    weekly_budget: float = 4800.0,
    seed: int = 17,
    db_path: str | Path = ":memory:",
) -> MultiweekReport:
    """运行 W 周全自动闭环运营推演 (含外包造假拦截、强制返工、在线学习惯犯反弹周期)."""
    wg = build_benchmark_watershed()
    catalog_sites = build_benchmark_dump_sites(wg)
    # 设定真实世界隐蔽反弹周期 (前 4 个临河点为高频偷倒惯犯 τ_true=6..9 天, 其余为常规 28..50 天)
    true_taus: dict[str, float] = {}
    for s in catalog_sites:
        if s.site_id in (
            "S_A1_EAST_BANK",
            "S_A2_EAST_CULVERT",
            "S_A3_MAIN_BRIDGE",
            "S_A4_MAIN_SLOPE",
        ):
            true_taus[s.site_id] = 7.0
        elif s.site_id.startswith("S_B"):
            true_taus[s.site_id] = 42.0
        else:
            true_taus[s.site_id] = 35.0

    ledger = WatershedEvidenceLedger(db_path=db_path)
    for s in catalog_sites:
        ledger.register_site_if_absent(s.site_id, s.row, s.col, tau_prior_days=28.0)

    def _compute_tau_mae() -> float:
        est = ledger.site_tau_estimates()
        errs = [
            abs(float(est[sid]["tau_est_days"]) - tau_t)
            for sid, tau_t in true_taus.items()
        ]
        return round(float(np.mean(errs)), 3)

    tau_mae_init = _compute_tau_mae()
    rng = np.random.default_rng(seed)
    d8 = compute_d8_routing(wg)
    d_trk, d_all = compute_road_distance_matrices(wg)
    opt_cfg = CleanupOptimizerConfig(budget_limit=weekly_budget)

    # 当前真值堆点存量状态: 初始全部活跃 (由第 1 周起逐步清理+复发)
    active_true: dict[str, DumpSite] = {
        s.site_id: DumpSite(**vars(s)) for s in catalog_sites
    }
    cleaned_on_day: dict[str, float] = {}
    total_fraud = 0
    total_rework_recovered = 0
    total_rebounds = 0
    weekly_metrics: list[dict] = []

    storm_autonomy_export = 0.0
    storm_passive_export = 0.0

    # 定义每周气象剧本: W1-W3 常态微雨, 最后一周迎强暴雨大考
    for week in range(1, max(2, int(n_weeks)) + 1):
        day_now = float((week - 1) * 7)
        is_storm_week = week == n_weeks
        precip_peak = 34.0 if is_storm_week else (4.0 if week == 3 else 1.5)
        wind_peak = 14.5 if is_storm_week else 5.8
        storm = build_storm_scenario(
            name=f"week_{week}", peak_precip_mm_h=precip_peak, peak_wind_ms=wind_peak
        )

        # A. 生成自然偷倒反弹 (惯犯 τ_true=7 天在 7 天后极易复发)
        rebounds_this_week = 0
        for s in catalog_sites:
            sid = s.site_id
            if sid not in active_true and sid in cleaned_on_day:
                elapsed = day_now - cleaned_on_day[sid]
                p_reb = 1.0 - float(np.exp(-((elapsed / true_taus[sid]) ** 1.6)))
                if rng.random() < p_reb:
                    rebound_mass = round(s.mass_t * float(rng.uniform(0.65, 1.0)), 2)
                    rho = WASTE_BULK_DENSITY_T_PER_M3[s.waste_class]
                    rebuilt = DumpSite(**vars(s))
                    rebuilt.mass_t = rebound_mass
                    rebuilt.volume_m3 = round(rebound_mass / rho, 2)
                    active_true[sid] = rebuilt
                    cleaned_on_day.pop(sid, None)
                    rebounds_this_week += 1
                    total_rebounds += 1
                    ledger.record_rebound_observation(week, sid, elapsed, detected=True)
                else:
                    ledger.record_rebound_observation(
                        week, sid, elapsed, detected=False
                    )

        # B. 依据账本反弹记忆刷新 L1-A 先验 + EIG 主动选点 + 强迫包含待返工点
        rebound_map = ledger.build_rebound_history_map(day_now)
        pf = build_land_risk_prior(wg, rebound_history=rebound_map)
        p_fa_grid = np.vectorize(
            lambda lu: false_alarm_rate_for_cell(int(lu), "high_scan")
        )(wg.landuse)
        eig_top = rank_survey_cells_eig(
            pf, p_detect=0.82, p_false_alarm=p_fa_grid, top_k=65
        )
        rework_ids = ledger.pending_rework_site_ids()
        rework_cells = [
            (active_true[sid].row, active_true[sid].col)
            for sid in rework_ids
            if sid in active_true
        ]
        # 高优覆盖历史已知高风险点 + 待返工点 + EIG 探索点
        scan_cells: list[tuple[int, int]] = []
        seen: set[tuple[int, int]] = set()
        for r, c in (
            rework_cells
            + [(s.row, s.col) for s in catalog_sites]
            + [(r, c) for r, c, _ in eig_top]
        ):
            if (r, c) not in seen and wg.reach_mask[r, c] < 0:
                seen.add((r, c))
                scan_cells.append((r, c))

        sim = WatershedDroneSimulator(
            wg,
            list(active_true.values()),
            spec=WatershedDroneSpec(drone_id=0, battery_wh=220.0),
            seed=seed + week * 13,
        )
        s1 = sim.survey_cells_multi_sortie(
            scan_cells[:80], wind_ms=3.5, altitude_mode="high_scan", max_sorties=3
        )
        belief = WatershedBeliefField.from_prior(wg, pf)
        belief.update(s1.surveyed_cells, s1.observations, altitude_mode="high_scan")

        vt = belief.select_low_verify_targets(
            prob_lo=0.15, prob_hi=0.95, max_targets=35
        )
        s2 = sim.survey_cells_multi_sortie(
            vt, wind_ms=3.5, altitude_mode="low_3d_verify", max_sorties=2
        )
        belief.update(s2.surveyed_cells, s2.observations, altitude_mode="low_3d_verify")

        true_map = {(s.row, s.col): s for s in active_true.values()}
        confirmed = belief.extract_confirmed_sites(
            conf_threshold=0.70, site_catalog=true_map
        )

        # C. 暴雨周同步记录“若前几周不做主动清扫+不抓造假”的被动基线对比
        if is_storm_week:
            mob_passive = simulate_land_mobilization(
                wg, [DumpSite(**vars(s)) for s in catalog_sites], storm, routing=d8
            )
            passive_plan = solve_joint_cleanup_milp(
                wg,
                [DumpSite(**vars(s)) for s in catalog_sites],
                storm,
                mob_passive,
                config=opt_cfg,
            )
            storm_passive_export = float(passive_plan.post_plan_river_export_t)

        # D. 本周 L1-B + L3 源—汇联合排班 (有待返工点则先强制清完返工点再优化其余预算)
        mob = simulate_land_mobilization(wg, confirmed, storm, routing=d8)
        plan = solve_joint_cleanup_milp(wg, confirmed, storm, mob, config=opt_cfg)

        # 若有上期遗留造假返工点未进入 MILP 自动解, 强制追加优先调度验证闭环
        ordered_sids = {o.site_id for o in plan.land_orders}
        missing_rework = [
            s
            for s in confirmed
            if s.site_id in rework_ids and s.site_id not in ordered_sids
        ]
        if missing_rework:
            rw_orders, _, _ = plan_multitrip_cvrp(
                wg, missing_rework, d_trk, d_all, opt_cfg
            )
            plan.land_orders.extend(rw_orders)

        # E. 执行清扫 + 第 1 周注入 1 起外包偷工减料 (仅清 30%), 检验闭环退单重清
        fraud_map: dict[str, float] = {}
        if week == 1 and plan.land_orders:
            fraud_map[plan.land_orders[0].site_id] = 0.30

        verifs = sim.verify_cleanup(
            plan.land_orders,
            t_unix=1_760_000_000.0 + week * 7 * 86400.0,
            actual_removal_ratios=fraud_map,
        )

        fraud_this_week = 0
        cleaned_t_this_week = 0.0
        for order, v in zip(plan.land_orders, verifs):
            ledger.record_cleanup_verification(
                week,
                order.order_id,
                order.site_id,
                order.est_mass_t,
                order.cleanup_cost,
                v,
                day_now=day_now + 2.0,
            )
            if v.verified:
                if order.site_id in rework_ids:
                    total_rework_recovered += 1
                if order.site_id in active_true:
                    cleaned_t_this_week += active_true[order.site_id].mass_t
                    active_true.pop(order.site_id, None)
                    cleaned_on_day[order.site_id] = day_now + 2.0
            else:
                fraud_this_week += 1
                total_fraud += 1
                if order.site_id in active_true:
                    # 仅被实际清掉 30%, 剩余 70% 留在地面等待下周强制返工!
                    rem_mass = round(
                        active_true[order.site_id].mass_t * (1.0 - v.removal_ratio), 2
                    )
                    active_true[order.site_id].mass_t = max(0.3, rem_mass)

        # 用更新后的剩余活跃点重新核算本周实际河口导出量
        mob_after = simulate_land_mobilization(
            wg, list(active_true.values()), storm, routing=d8
        )
        from .river_network import simulate_river_network

        river_after = simulate_river_network(
            wg,
            storm,
            mob_after.lateral_inflow_t,
            interceptions={it.reach_id: it.efficiency for it in plan.interceptions},
            include_background=True,
        )
        actual_export_t = float(river_after.total_exported_t)
        if is_storm_week:
            storm_autonomy_export = actual_export_t

        tau_mae = _compute_tau_mae()
        ledger.record_weekly_cycle(
            week=week,
            precip_peak_mm_h=precip_peak,
            wind_peak_ms=wind_peak,
            cleaned_t=round(cleaned_t_this_week, 3),
            cost_yuan=round(plan.total_cost, 2),
            river_export_t=round(actual_export_t, 4),
            fraud_caught=fraud_this_week,
            rebounds_detected=rebounds_this_week,
            tau_mae_days=tau_mae,
        )
        weekly_metrics.append(
            {
                "week": week,
                "label": f"W{week}" + (" (暴雨)" if is_storm_week else ""),
                "precip_peak_mm_h": precip_peak,
                "active_sites_start": len(active_true)
                + len([v for v in verifs if v.verified]),
                "cleaned_t": round(cleaned_t_this_week, 2),
                "cost_yuan": round(plan.total_cost, 1),
                "river_export_t": round(actual_export_t, 3),
                "fraud_caught": fraud_this_week,
                "rebounds_detected": rebounds_this_week,
                "tau_mae_days": tau_mae,
            }
        )

    est_final = ledger.site_tau_estimates()
    site_cmp = [
        {
            "site_id": sid,
            "true_tau_days": true_taus[sid],
            "prior_tau_days": est_final[sid]["tau_prior_days"],
            "learned_tau_days": est_final[sid]["tau_est_days"],
            "n_cleanups": est_final[sid]["n_cleanups"],
            "n_rebounds": est_final[sid]["n_rebounds"],
            "fraud_strikes": est_final[sid]["fraud_strikes"],
        }
        for sid in sorted(true_taus)
    ]
    tau_mae_final = _compute_tau_mae()
    ledger.close()

    gain_pct = (
        round(
            100.0
            * (storm_passive_export - storm_autonomy_export)
            / max(storm_passive_export, 1e-6),
            2,
        )
        if storm_passive_export > 0
        else 0.0
    )

    return MultiweekReport(
        watershed_id=wg.watershed_id,
        n_weeks=n_weeks,
        weekly_metrics=weekly_metrics,
        tau_mae_initial_days=tau_mae_init,
        tau_mae_final_days=tau_mae_final,
        total_fraud_caught=total_fraud,
        total_rework_recovered=total_rework_recovered,
        total_rebounds_detected=total_rebounds,
        storm_week_river_export_autonomy_t=round(storm_autonomy_export, 4),
        storm_week_river_export_passive_t=round(storm_passive_export, 4),
        storm_week_river_reduction_vs_passive_pct=gain_pct,
        site_tau_comparison=site_cmp,
    )
