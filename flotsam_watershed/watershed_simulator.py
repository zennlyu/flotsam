"""
flotsam_watershed.watershed_simulator — 高保真纯 Python 流域无人机与验收拟真器
==============================================================================

实现 WatershedSurveyExecutor 协议 — 与未来 UE5/Isaac Sim + PX4 SITL
或真实 DJI/MAVLink 无人机机巢的解耦接口。

相比海洋版 DroneSimulator, 本模块针对农村与河道真实痛点显式建模 5 类物理/传感器退化:
1. 地形与逆风能耗约束: 超过抗风阈值停飞, 逆风增加单位公里电耗, 保留 20% 返航电量余量
2. 地物上下文虚警: 农田塑料大棚/白色地膜区高空巡检虚警率远高于荒地沟壑 (0.26 vs 0.03)
3. 双阶段观测精度: 高空普查 (幅宽大、虚警高、估方量粗) vs 低空 3D 倾斜环绕复核
   (能区分平铺地膜与立体垃圾堆, 虚警降 ~8 倍, 3D 估方量相对误差收敛至 ~16%)
4. 复飞 3D 体积差分验收核销: 检测环卫外包“未清/只清一半”造假行为
5. 多周偷倒反弹模拟: 基于韦布尔反弹曲线生成清扫后随时间复发的点位
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from .land_prior import compute_rebound_risk
from .models import (
    LANDUSE_BARE,
    LANDUSE_FARMLAND,
    LANDUSE_GRASS,
    LANDUSE_GREENHOUSE,
    LANDUSE_PAVED,
    LANDUSE_RIVER,
    LANDUSE_SHRUB,
    WASTE_BULK_DENSITY_T_PER_M3,
    DumpSite,
    LandWorkOrder,
    SiteObservation,
    WatershedGraph,
    CleanupVerification,
)

# 高空普查阶段按土地利用类型的单格视觉虚警率 (农田地膜/大棚为典型误报源)
HIGH_SCAN_FALSE_ALARM_BY_LANDUSE: dict[int, float] = {
    LANDUSE_GREENHOUSE: 0.26,  # 塑料大棚与白色地膜极易高空误判
    LANDUSE_FARMLAND: 0.09,  # 农田秸秆/覆膜
    LANDUSE_PAVED: 0.05,  # 村口建材/农具堆
    LANDUSE_BARE: 0.04,
    LANDUSE_GRASS: 0.03,
    LANDUSE_SHRUB: 0.03,
    LANDUSE_RIVER: 0.02,
}

# 低空 3D 倾斜摄影复核可将平面地膜/大棚误报率压低约 8 倍
LOW_VERIFY_FA_MULTIPLIER = 0.12


@dataclass
class WatershedDroneSpec:
    """流域/县域无人机机巢规格 (含能耗与双高度观测参数)."""

    drone_id: int = 0
    battery_wh: float = 220.0  # 单块电池总能量 (Wh)
    reserve_frac: float = 0.20  # 强制返航安全余量
    base_power_w: float = 280.0  # 无风悬停/巡航基础功率 (W)
    cruise_speed_ms: float = 12.0  # 巡航速度 (m/s)
    max_wind_ms: float = 11.0  # 抗风上限 (m/s)
    p_detect_high: float = 0.80  # 高空普查检出率
    p_detect_low: float = 0.94  # 低空 3D 环绕复核检出率
    rel_vol_sigma_high: float = 0.45  # 高空 2D 估方量相对噪声
    rel_vol_sigma_low: float = 0.16  # 低空 SfM 3D 估方量相对噪声
    hover_verify_s: float = 40.0  # 单点低空环绕拍摄耗时 (s)


@dataclass
class SurveyExecutionSummary:
    """单轮巡检执行遥测摘要 (供报告与能耗统计)."""

    altitude_mode: str
    cells_requested: int
    cells_surveyed: int
    detections: int
    true_positives: int
    false_alarms: int
    distance_km: float
    energy_used_wh: float
    wind_ms: float
    aborted_for_wind: bool
    aborted_for_battery: bool
    surveyed_cells: list[tuple[int, int]]
    observations: list[SiteObservation]


@runtime_checkable
class WatershedSurveyExecutor(Protocol):
    """流域无人机巡检与复飞验收执行协议 (未来接 PX4 SITL / DJI Dock 的唯一接口)."""

    def survey_cells(
        self,
        cells: list[tuple[int, int]],
        *,
        t_unix: float,
        wind_ms: float,
        altitude_mode: str = "high_scan",
    ) -> SurveyExecutionSummary: ...

    def verify_cleanup(
        self,
        orders: list[LandWorkOrder],
        *,
        t_unix: float,
        actual_removal_ratios: dict[str, float] | None = None,
    ) -> list[CleanupVerification]: ...


def false_alarm_rate_for_cell(
    landuse_code: int, altitude_mode: str = "high_scan"
) -> float:
    """按地物上下文与飞行高度模式返回虚警率 p_fa."""
    base = HIGH_SCAN_FALSE_ALARM_BY_LANDUSE.get(int(landuse_code), 0.05)
    if altitude_mode == "low_3d_verify":
        return float(max(0.005, base * LOW_VERIFY_FA_MULTIPLIER))
    return float(base)


class WatershedDroneSimulator:
    """高保真纯 Python 流域无人机巡检与复飞核销拟真器."""

    def __init__(
        self,
        wg: WatershedGraph,
        true_sites: list[DumpSite],
        *,
        spec: WatershedDroneSpec | None = None,
        seed: int = 17,
    ):
        self.wg = wg
        self.true_sites = true_sites
        self.spec = spec or WatershedDroneSpec()
        self.rng = np.random.default_rng(seed)
        self._cell_to_sites: dict[tuple[int, int], list[DumpSite]] = {}
        for s in true_sites:
            self._cell_to_sites.setdefault((s.row, s.col), []).append(s)

    def _dist_km(self, r1: int, c1: int, r2: int, c2: int) -> float:
        cell_km = self.wg.cell_size_m / 1000.0
        return float(np.hypot(r2 - r1, c2 - c1) * cell_km)

    def survey_cells(
        self,
        cells: list[tuple[int, int]],
        *,
        t_unix: float = 1_760_000_000.0,
        wind_ms: float = 5.0,
        altitude_mode: str = "high_scan",
    ) -> SurveyExecutionSummary:
        """沿待检网格序列执行巡检, 建模风耗电、地物虚警与 3D 估方量噪声."""
        if altitude_mode not in ("high_scan", "low_3d_verify"):
            raise ValueError(f"unsupported altitude_mode: {altitude_mode!r}")

        if wind_ms > self.spec.max_wind_ms:
            return SurveyExecutionSummary(
                altitude_mode=altitude_mode,
                cells_requested=len(cells),
                cells_surveyed=0,
                detections=0,
                true_positives=0,
                false_alarms=0,
                distance_km=0.0,
                energy_used_wh=0.0,
                wind_ms=float(wind_ms),
                aborted_for_wind=True,
                aborted_for_battery=False,
                surveyed_cells=[],
                observations=[],
            )

        # 逆风/阵风能耗放大因子: 风速越高功耗和有效航时越吃紧
        wind_power_mult = 1.0 + 0.045 * (float(wind_ms) ** 1.4)
        eff_speed_ms = max(4.0, self.spec.cruise_speed_ms - 0.35 * float(wind_ms))
        usable_wh = self.spec.battery_wh * (1.0 - self.spec.reserve_frac)

        p_det = (
            self.spec.p_detect_low
            if altitude_mode == "low_3d_verify"
            else self.spec.p_detect_high
        )
        rel_sigma = (
            self.spec.rel_vol_sigma_low
            if altitude_mode == "low_3d_verify"
            else self.spec.rel_vol_sigma_high
        )

        # 从中转站/机巢出发
        depot = next(
            n for n in self.wg.road_nodes if n.node_id == self.wg.depot_node_id
        )
        depot_r = int(np.argmin(np.abs(self.wg.lat - depot.lat)))
        depot_c = int(np.argmin(np.abs(self.wg.lon - depot.lon)))

        cur_r, cur_c = depot_r, depot_c
        cur_t = float(t_unix)
        energy_wh = 0.0
        dist_km = 0.0
        aborted_batt = False

        surveyed: list[tuple[int, int]] = []
        observations: list[SiteObservation] = []
        n_tp = 0
        n_fa = 0

        for r, c in cells:
            leg_km = self._dist_km(cur_r, cur_c, r, c)
            ret_km = self._dist_km(r, c, depot_r, depot_c)
            leg_s = (leg_km * 1000.0) / eff_speed_ms
            ret_s = (ret_km * 1000.0) / eff_speed_ms
            hover_s = (
                self.spec.hover_verify_s if altitude_mode == "low_3d_verify" else 6.0
            )

            step_wh = (
                self.spec.base_power_w * wind_power_mult * ((leg_s + hover_s) / 3600.0)
            )
            ret_wh = self.spec.base_power_w * wind_power_mult * (ret_s / 3600.0)
            if energy_wh + step_wh + ret_wh > usable_wh:
                aborted_batt = True
                break

            energy_wh += step_wh
            dist_km += leg_km
            cur_t += leg_s + hover_s
            cur_r, cur_c = r, c
            surveyed.append((r, c))

            lu = int(self.wg.landuse[r, c])
            p_fa = false_alarm_rate_for_cell(lu, altitude_mode)
            sites_here = self._cell_to_sites.get((r, c), [])
            lon_c = float(self.wg.lon[c])
            lat_c = float(self.wg.lat[r])

            if sites_here:
                for site in sites_here:
                    if self.rng.random() < p_det:
                        n_tp += 1
                        # 3D 体积估测噪声 (对数正态, 避免负体积)
                        vol_meas = float(
                            site.volume_m3 * np.exp(self.rng.normal(0.0, rel_sigma))
                        )
                        vol_sigma = max(0.2, vol_meas * rel_sigma)
                        conf = float(np.clip(p_det - 0.015 * wind_ms, 0.35, 0.98))
                        observations.append(
                            SiteObservation(
                                t=cur_t,
                                lon=site.lon,
                                lat=site.lat,
                                count=1,
                                confidence=round(conf, 4),
                                drone_id=self.spec.drone_id,
                                domain="land",
                                area_m2=round(vol_meas * 2.2, 2),
                                volume_m3=round(vol_meas, 2),
                                volume_sigma_m3=round(vol_sigma, 2),
                                waste_class=site.waste_class,
                                change_type="persistent",
                                site_ref=site.site_id,
                            )
                        )
            else:
                if self.rng.random() < p_fa:
                    n_fa += 1
                    # 农田地膜/大棚误报常被误判为轻质农膜或大件反光体
                    fa_class = (
                        "agri_mulch"
                        if lu in (LANDUSE_GREENHOUSE, LANDUSE_FARMLAND)
                        else "bulky_mixed"
                    )
                    fa_vol = float(self.rng.uniform(2.5, 11.0))
                    observations.append(
                        SiteObservation(
                            t=cur_t,
                            lon=lon_c,
                            lat=lat_c,
                            count=1,
                            confidence=round(float(self.rng.uniform(0.42, 0.72)), 4),
                            drone_id=self.spec.drone_id,
                            domain="land",
                            area_m2=round(fa_vol * 3.0, 2),
                            volume_m3=round(fa_vol, 2),
                            volume_sigma_m3=round(fa_vol * rel_sigma, 2),
                            waste_class=fa_class,
                            change_type="new",
                            site_ref="",
                        )
                    )

        # 计入返航耗电与航程
        if surveyed:
            ret_km = self._dist_km(cur_r, cur_c, depot_r, depot_c)
            ret_s = (ret_km * 1000.0) / eff_speed_ms
            dist_km += ret_km
            energy_wh += self.spec.base_power_w * wind_power_mult * (ret_s / 3600.0)

        return SurveyExecutionSummary(
            altitude_mode=altitude_mode,
            cells_requested=len(cells),
            cells_surveyed=len(surveyed),
            detections=len(observations),
            true_positives=n_tp,
            false_alarms=n_fa,
            distance_km=round(dist_km, 3),
            energy_used_wh=round(energy_wh, 2),
            wind_ms=float(wind_ms),
            aborted_for_wind=False,
            aborted_for_battery=aborted_batt,
            surveyed_cells=surveyed,
            observations=observations,
        )

    def survey_cells_multi_sortie(
        self,
        cells: list[tuple[int, int]],
        *,
        t_unix: float = 1_760_000_000.0,
        wind_ms: float = 5.0,
        altitude_mode: str = "high_scan",
        max_sorties: int = 3,
        recharge_s: float = 1800.0,
    ) -> SurveyExecutionSummary:
        """机巢自动换电/充电多架次巡检 (先按最近邻排巡检顺序, 再自动分架次)."""
        depot = next(
            n for n in self.wg.road_nodes if n.node_id == self.wg.depot_node_id
        )
        depot_r = int(np.argmin(np.abs(self.wg.lat - depot.lat)))
        depot_c = int(np.argmin(np.abs(self.wg.lon - depot.lon)))
        ordered = order_cells_nearest_neighbor(cells, start=(depot_r, depot_c))

        remaining = list(ordered)
        cur_t = float(t_unix)
        all_surveyed: list[tuple[int, int]] = []
        all_obs: list[SiteObservation] = []
        tot_tp = 0
        tot_fa = 0
        tot_dist = 0.0
        tot_wh = 0.0
        aborted_wind = False
        aborted_batt = False

        for _ in range(max(1, int(max_sorties))):
            if not remaining:
                break
            sub = self.survey_cells(
                remaining,
                t_unix=cur_t,
                wind_ms=wind_ms,
                altitude_mode=altitude_mode,
            )
            all_surveyed.extend(sub.surveyed_cells)
            all_obs.extend(sub.observations)
            tot_tp += sub.true_positives
            tot_fa += sub.false_alarms
            tot_dist += sub.distance_km
            tot_wh += sub.energy_used_wh
            if sub.aborted_for_wind:
                aborted_wind = True
                break
            if sub.cells_surveyed == 0:
                aborted_batt = True
                break
            remaining = remaining[sub.cells_surveyed :]
            cur_t += recharge_s + (sub.distance_km * 1000.0) / max(
                self.spec.cruise_speed_ms, 1.0
            )
            aborted_batt = bool(remaining)

        return SurveyExecutionSummary(
            altitude_mode=altitude_mode,
            cells_requested=len(cells),
            cells_surveyed=len(all_surveyed),
            detections=len(all_obs),
            true_positives=tot_tp,
            false_alarms=tot_fa,
            distance_km=round(tot_dist, 3),
            energy_used_wh=round(tot_wh, 2),
            wind_ms=float(wind_ms),
            aborted_for_wind=aborted_wind,
            aborted_for_battery=aborted_batt,
            surveyed_cells=all_surveyed,
            observations=all_obs,
        )

    def verify_cleanup(
        self,
        orders: list[LandWorkOrder],
        *,
        t_unix: float = 1_760_120_000.0,
        actual_removal_ratios: dict[str, float] | None = None,
        pass_threshold: float = 0.80,
    ) -> list[CleanupVerification]:
        """无人机复飞 3D 点云体积差分验收核销 (检出未清/虚报清理造假)."""
        site_map = {s.site_id: s for s in self.true_sites}
        results: list[CleanupVerification] = []
        for idx, order in enumerate(orders):
            true_site = site_map.get(order.site_id)
            if true_site is not None:
                before_vol = float(true_site.volume_m3)
                rebound_d = float(true_site.rebound_period_days)
            else:
                rho = WASTE_BULK_DENSITY_T_PER_M3["bulky_mixed"]
                before_vol = max(0.5, float(order.est_mass_t / rho))
                rebound_d = 21.0

            if (
                actual_removal_ratios is not None
                and order.site_id in actual_removal_ratios
            ):
                true_rem = float(
                    np.clip(actual_removal_ratios[order.site_id], 0.0, 1.0)
                )
            else:
                true_rem = float(self.rng.uniform(0.90, 0.99))

            true_after = before_vol * (1.0 - true_rem)
            # 3D 差分低空测量误差 (±0.08*before_vol 截断非负)
            meas_after = max(
                0.0, float(true_after + self.rng.normal(0.0, 0.03 * before_vol))
            )
            meas_ratio = float(
                np.clip(1.0 - meas_after / max(before_vol, 1e-6), 0.0, 1.0)
            )
            passed = meas_ratio >= pass_threshold
            note = (
                "3D体积核销通过"
                if passed
                else f"复飞核验未达标 (仅清除 {meas_ratio*100:.1f}% < {pass_threshold*100:.0f}%, 退回重清)"
            )
            results.append(
                CleanupVerification(
                    order_id=order.order_id,
                    site_id=order.site_id,
                    verified_at=float(t_unix + idx * 180.0),
                    before_volume_m3=round(before_vol, 2),
                    after_volume_m3=round(meas_after, 2),
                    removal_ratio=round(meas_ratio, 4),
                    verified=passed,
                    rebound_forecast_days=rebound_d,
                    note=note,
                )
            )
        return results


def order_cells_nearest_neighbor(
    cells: list[tuple[int, int]],
    *,
    start: tuple[int, int] = (0, 0),
) -> list[tuple[int, int]]:
    """按局部最近邻对巡检网格排序, 减少往返无效转场耗电."""
    pool = list(dict.fromkeys(cells))
    ordered: list[tuple[int, int]] = []
    cur = start
    while pool:
        best_i = min(
            range(len(pool)),
            key=lambda i: (pool[i][0] - cur[0]) ** 2 + (pool[i][1] - cur[1]) ** 2,
        )
        cur = pool.pop(best_i)
        ordered.append(cur)
    return ordered


def simulate_rebound_events(
    cleaned_sites: list[DumpSite],
    days_elapsed: float,
    *,
    seed: int = 23,
) -> list[str]:
    """按韦布尔反弹曲线模拟清扫后经过 days_elapsed 天复发偷倒的堆点 ID 列表."""
    rng = np.random.default_rng(seed)
    rebounded: list[str] = []
    for s in cleaned_sites:
        p = compute_rebound_risk(days_elapsed, s.rebound_period_days)
        if rng.random() < p:
            rebounded.append(s.site_id)
    return rebounded
