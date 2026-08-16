"""
③ drone_simulator — 飞行计划 + ground truth → 观测 detections
==============================================================

沿航段以巡航速度推进, 每个采样间隔检测航迹两侧幅宽内的
ground-truth 塑料粒子, 按检测概率抽样生成 Observation.

真实硬件接入点: 实现 SurveyExecutor 协议即可替换本层
(MavLink / DJI Cloud API / 自研飞控), 上下游接口不变.

设计参考: docs/agentic_pipeline_architecture.md §2.③
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from .models import DroneSpec, MissionPlan, Observation, Sortie


class SurveyExecutor(Protocol):
    """巡航执行器协议 — 真实硬件接入时实现此接口."""

    def execute(self, sortie: Sortie, spec: DroneSpec) -> list[Observation]:
        """执行一次出击, 返回观测列表."""
        ...


class GroundTruthField:
    """仿真用的"真实"塑料分布 (粒子集合).

    用一组带权重的粒子位置模拟海面真实塑料分布.
    """

    def __init__(
        self, lons: np.ndarray, lats: np.ndarray, weights: np.ndarray | None = None
    ):
        self.lons = np.asarray(lons, dtype=np.float64)
        self.lats = np.asarray(lats, dtype=np.float64)
        self.weights = (
            np.asarray(weights, dtype=np.float64)
            if weights is not None
            else np.ones(len(self.lons))
        )

    @classmethod
    def from_probability_field(cls, pf, n_particles: int = 5000, seed: int = 7):
        """从概率场采样生成 ground truth (仿真闭环用)."""
        rng = np.random.default_rng(seed)
        flat = pf.prob.ravel()
        if flat.sum() <= 0:
            raise ValueError("probability field is empty")
        p = flat / flat.sum()
        idx = rng.choice(len(flat), size=n_particles, p=p)
        yi, xi = np.divmod(idx, pf.nlon)
        res = pf.meta.get("grid_res_deg", 0.1)
        lons = pf.lon[xi] + rng.uniform(-res / 2, res / 2, n_particles)
        lats = pf.lat[yi] + rng.uniform(-res / 2, res / 2, n_particles)
        return cls(lons, lats)

    def query_swath(
        self, lon: float, lat: float, heading_deg: float, swath_km: float
    ) -> np.ndarray:
        """返回在 (lon, lat) 沿 heading 方向、幅宽 swath_km 的条带内的粒子索引.

        简化: 用垂直于航向的横向距离判定 (小范围平面近似).
        """
        km_per_deg_lat = 111.32
        km_per_deg_lon = 111.32 * np.cos(np.deg2rad(lat))
        dx = (self.lons - lon) * km_per_deg_lon
        dy = (self.lats - lat) * km_per_deg_lat
        # 航向单位向量 (北为 0°, 顺时针)
        h = np.deg2rad(heading_deg)
        fwd = np.array([np.sin(h), np.cos(h)])  # (east, north)
        # 横向距离 = |cross|
        cross = np.abs(dx * fwd[1] - dy * fwd[0])
        # 纵向在 ±swath 范围内 (条带近似为方形采样窗)
        along = dx * fwd[0] + dy * fwd[1]
        mask = (cross <= swath_km / 2) & (np.abs(along) <= swath_km / 2)
        return np.where(mask)[0]


class DroneSimulator:
    """无人机巡航仿真器 (实现 SurveyExecutor 协议)."""

    def __init__(
        self,
        ground_truth: GroundTruthField,
        spec: DroneSpec,
        sample_interval_s: float = 30.0,
        wind_uv_fn=None,
        seed: int = 11,
    ):
        self.gt = ground_truth
        self.spec = spec
        self.sample_interval_s = sample_interval_s
        self.wind_uv_fn = wind_uv_fn
        self.rng = np.random.default_rng(seed)
        self._consumed: set[int] = set()  # 已"回收确认"的粒子 (避免重复计数)

    def execute(
        self, sortie: Sortie, spec: DroneSpec | None = None
    ) -> list[Observation]:
        spec = spec or self.spec
        obs: list[Observation] = []
        swath_km = spec.swath_width_m / 1000.0
        wps = sortie.waypoints
        if len(wps) < 2:
            return obs

        t = sortie.t_start
        for i in range(len(wps) - 1):
            a, b = wps[i], wps[i + 1]
            leg_km = _haversine_km(a.lat, a.lon, b.lat, b.lon)
            if leg_km < 1e-6:
                continue
            heading = _bearing_deg(a.lat, a.lon, b.lat, b.lon)
            speed_kms = spec.cruise_speed_ms / 1000.0
            leg_s = leg_km / speed_kms
            n_samples = max(1, int(leg_s / self.sample_interval_s))

            for k in range(n_samples):
                frac = k / n_samples
                lon = a.lon + (b.lon - a.lon) * frac
                lat = a.lat + (b.lat - a.lat) * frac
                t_now = t + leg_s * frac
                if t_now > sortie.t_end:
                    break

                # 风况 → 置信度
                confidence = 1.0
                if self.wind_uv_fn is not None:
                    u, v = self.wind_uv_fn(
                        np.array([lat]), np.array([lon]), np.array([t_now])
                    )
                    ws = float(np.sqrt(u[0] ** 2 + v[0] ** 2))
                    if ws > spec.max_wind_ms:
                        confidence = 0.3  # degraded
                    elif ws > spec.max_wind_ms * 0.7:
                        confidence = 0.7

                # 检测
                idxs = self.gt.query_swath(lon, lat, heading, swath_km)
                fresh = [j for j in idxs if j not in self._consumed]
                if fresh:
                    detected = [
                        j
                        for j in fresh
                        if self.rng.random() < spec.p_detect * confidence
                    ]
                    if detected:
                        self._consumed.update(detected)
                        obs.append(
                            Observation(
                                t=t_now,
                                lon=lon,
                                lat=lat,
                                count=len(detected),
                                confidence=confidence,
                                drone_id=sortie.drone_id,
                            )
                        )
            t += leg_s
        return obs

    def execute_plan(self, plan: MissionPlan) -> list[Observation]:
        """执行整个任务计划, 汇总所有观测."""
        all_obs = []
        for sortie in plan.sorties:
            all_obs.extend(self.execute(sortie, self.spec))
        return all_obs


def _haversine_km(lat1, lon1, lat2, lon2) -> float:
    R = 6371.0
    dlat = np.deg2rad(lat2 - lat1)
    dlon = np.deg2rad(lon2 - lon1)
    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(np.deg2rad(lat1)) * np.cos(np.deg2rad(lat2)) * np.sin(dlon / 2) ** 2
    )
    return float(2 * R * np.arcsin(np.sqrt(a)))


def _bearing_deg(lat1, lon1, lat2, lon2) -> float:
    """初始方位角 (度, 北为 0 顺时针)."""
    p1, p2 = np.deg2rad(lat1), np.deg2rad(lat2)
    dl = np.deg2rad(lon2 - lon1)
    x = np.sin(dl) * np.cos(p2)
    y = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    return float((np.deg2rad(np.arctan2(x, y)) + 360) % 360)
