"""Wave BA 测试 — 回收拦截有效性验证 + 陆地掩码 + 决策时刻平流.

真实数据审计暴露两个回收层缺陷:
1. 13 个真实 run 的 43 个回收区中 14 个 (33%) 落在陆地格 — 同化核把近岸
   检出证据抹上陆地, 已确认质量 47.7% 在岸上 (某 run), 拦截点退化为质心
   (drift=0). BA 给 plan_recovery 加水域掩码: 陆地格不入回收区, 搁浅质量
   在 meta 中如实报告.
2. 拦截平流从 t_start=start_unix 起算, 而后验 dist 是 t0+duration 的分布
   (先验为终点分布) — 时间窗整体偏移 duration. BA 把生产调用改为决策时刻.

新增 recovery_validation.py: 孪生实验 (拦截命中率 vs 随机/质心/先验基线)
+ 真实 run 重评分. 本文件全离线.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "web_demo"))
sys.path.insert(0, str(REPO_ROOT))

from flotsam_pipeline.models import DistributionField  # noqa: E402
from flotsam_pipeline.recovery import (  # noqa: E402
    _water_mask_from_field,
    identify_recovery_zones,
    plan_recovery,
)
from flotsam_pipeline.recovery_validation import (  # noqa: E402
    interception_hit_rate,
)


def _make_field(lon, lat, land_mask, n_time=3):
    """合成流场: land_mask (与 lat×lon 同形, True=陆地) 处全时刻 NaN."""
    times = np.arange(n_time, dtype=np.float64) * 3600 + 1.7e9
    shape = (n_time, len(lat), len(lon))
    u = np.full(shape, 0.2)
    v = np.full(shape, 0.1)
    for t in range(n_time):
        u[t][land_mask] = np.nan
        v[t][land_mask] = np.nan
    ds = xr.Dataset(
        {
            "U": (["time", "lat", "lon"], u),
            "V": (["time", "lat", "lon"], v),
        },
        coords={"lon": lon, "lat": lat, "time": times},
    )
    from flotsam_pipeline.numpy_advector import CurrentField2D

    return CurrentField2D(ds)


def _make_dist(lon, lat, confirmed_cells, density_weights=None):
    """构造后验场: confirmed_cells [(yi, xi)] 给 conf=0.9 + 密度."""
    density = np.zeros((len(lat), len(lon)))
    confidence = np.zeros((len(lat), len(lon)))
    for i, (yi, xi) in enumerate(confirmed_cells):
        w = density_weights[i] if density_weights else 1.0
        density[yi, xi] = w
        confidence[yi, xi] = 0.9
    if density.sum() > 0:
        density = density / density.sum()
    return DistributionField(
        lon=lon, lat=lat, density=density, confidence=confidence
    )


# ============================================================
# ① 拦截命中率几何 (解析验证)
# ============================================================
class TestHitRateGeometry:
    def test_passing_trajectory_hits(self):
        """直线轨迹距点最近 3km: R=5 命中, R=2 不中."""
        # 粒子沿 lat=31.0 自西向东, 点在 (122.0, 31.03) ≈ 北侧 3.3km
        traj_lon = np.linspace(121.5, 122.5, 50)[None, :]
        traj_lat = np.full((1, 50), 31.0)
        pts = [(122.0, 31.03)]
        assert interception_hit_rate(traj_lon, traj_lat, pts, 5.0) == 1.0
        assert interception_hit_rate(traj_lon, traj_lat, pts, 2.0) == 0.0

    def test_process_not_endpoint(self):
        """拦截是过程量: 中途经过即算, 不要求终点在半径内."""
        traj_lon = np.array([[121.5, 122.0, 122.5]])
        traj_lat = np.array([[31.0, 31.0, 31.0]])
        pts = [(122.0, 31.0)]  # 中点经过, 终点已远离
        assert interception_hit_rate(traj_lon, traj_lat, pts, 2.0) == 1.0

    def test_empty_points_zero(self):
        traj_lon = np.array([[121.5, 122.0]])
        traj_lat = np.array([[31.0, 31.0]])
        assert interception_hit_rate(traj_lon, traj_lat, [], 10.0) == 0.0

    def test_fraction_over_particles(self):
        """两粒子: 一个经过点旁, 一个远离 → 命中率 0.5."""
        traj_lon = np.array([[122.0, 122.01], [123.0, 123.01]])
        traj_lat = np.array([[31.0, 31.0], [31.0, 31.0]])
        assert interception_hit_rate(traj_lon, traj_lat, [(122.0, 31.0)], 5.0) == 0.5


# ============================================================
# ② 水域掩码
# ============================================================
class TestWaterMask:
    def test_land_cells_masked(self):
        lon = np.array([121.0, 121.1, 121.2])
        lat = np.array([31.0, 31.1])
        land = np.zeros((2, 3), dtype=bool)
        land[0, 0] = True  # (121.0, 31.0) 陆地
        field = _make_field(lon, lat, land)
        mask = _water_mask_from_field(field, lon, lat)
        assert mask.shape == (2, 3)
        assert not mask[0, 0]
        assert mask[0, 1] and mask[0, 2] and mask[1, 0]

    def test_partial_nan_in_time_is_water(self):
        """某时刻 NaN 但其他时刻有效 → 水域 (仅全时刻 NaN 才是陆地)."""
        lon = np.array([121.0, 121.1])
        lat = np.array([31.0])
        land = np.zeros((1, 2), dtype=bool)
        field = _make_field(lon, lat, land, n_time=3)
        field.U[0, 0, 0] = np.nan  # 仅 t0 缺测
        mask = _water_mask_from_field(field, lon, lat)
        assert mask[0, 0]


# ============================================================
# ③ 陆地格不入回收区 + 搁浅质量自证
# ============================================================
class TestLandExclusion:
    def test_identify_zones_excludes_land(self):
        lon = np.array([121.0, 121.1, 121.2])
        lat = np.array([31.0, 31.1])
        dist = _make_dist(lon, lat, [(0, 0), (1, 2)], [1.0, 1.0])
        water = np.ones((2, 3), dtype=bool)
        water[0, 0] = False
        zones = identify_recovery_zones(dist, water_mask=water)
        assert len(zones) == 1
        assert abs(zones[0]["lon"] - 121.2) < 1e-9

    def test_plan_recovery_no_land_zones_and_beached_meta(self):
        lon = np.array([121.0, 121.1, 121.2])
        lat = np.array([31.0, 31.1])
        land = np.zeros((2, 3), dtype=bool)
        land[0, 0] = True
        field = _make_field(lon, lat, land)
        # 两个已确认格: 一个在陆地 (密度占 1/3), 一个在水域
        dist = _make_dist(lon, lat, [(0, 0), (1, 2)], [1.0, 2.0])
        plan = plan_recovery(
            dist,
            current_field=field,
            t_start=1.7e9,
            horizon_h=6.0,
            conf_threshold=0.7,
            top_k=5,
            cluster_radius_km=15.0,
        )
        assert plan.n_zones == 1
        assert abs(plan.zones[0].lon - 121.2) < 1e-9
        # 搁浅质量 = 陆地已确认密度 / 全部已确认密度 = (1/3)/(1) = 1/3
        assert abs(plan.meta["beached_mass_fraction"] - 1.0 / 3.0) < 1e-9
        assert plan.meta["n_land_cells_excluded"] == 1

    def test_all_confirmed_on_land_returns_empty_with_beached_meta(self):
        lon = np.array([121.0, 121.1])
        lat = np.array([31.0])
        land = np.zeros((1, 2), dtype=bool)
        land[0, 0] = True
        field = _make_field(lon, lat, land)
        dist = _make_dist(lon, lat, [(0, 0)], [1.0])  # 唯一已确认格在陆地
        plan = plan_recovery(
            dist,
            current_field=field,
            t_start=1.7e9,
            horizon_h=6.0,
        )
        assert plan.n_zones == 0
        assert plan.meta["beached_mass_fraction"] == 1.0
        assert plan.meta["n_land_cells_excluded"] == 1

    def test_no_field_no_mask_backward_compatible(self):
        """无流场 (回放路径) → 无掩码, meta 不出现 beached 键 (旧契约)."""
        lon = np.array([121.0, 121.1])
        lat = np.array([31.0])
        dist = _make_dist(lon, lat, [(0, 0)], [1.0])
        plan = plan_recovery(dist, current_field=None, horizon_h=0.0)
        assert "beached_mass_fraction" not in plan.meta
        assert plan.n_zones == 1

    def test_json_round_trip_preserves_beached_meta(self, tmp_path):
        from flotsam_pipeline.recovery import recovery_from_json, recovery_to_json

        lon = np.array([121.0, 121.1, 121.2])
        lat = np.array([31.0, 31.1])
        land = np.zeros((2, 3), dtype=bool)
        land[0, 0] = True
        field = _make_field(lon, lat, land)
        dist = _make_dist(lon, lat, [(0, 0), (1, 2)], [1.0, 2.0])
        plan = plan_recovery(dist, current_field=field, t_start=1.7e9, horizon_h=6.0)
        path = tmp_path / "recovery.json"
        recovery_to_json(plan, path, region_name="测试")
        back = recovery_from_json(path)
        assert abs(back.meta["beached_mass_fraction"] - 1.0 / 3.0) < 1e-9


# ============================================================
# ④ 生产接线: 拦截平流从决策时刻起
# ============================================================
class TestDecisionTimeWiring:
    def test_run_pipeline_advects_from_decision_time(
        self, tmp_path, monkeypatch, capsys
    ):
        """run_pipeline 回收调用的 t_start = start_unix + duration×3600."""
        import flotsam_pipeline.run_pipeline as rp
        import flotsam_pipeline.recovery as recovery_mod
        from flotsam_pipeline.sample_data import generate_sample_data

        sample_nc = tmp_path / "sample.nc"
        generate_sample_data(sample_nc, verbose=False)
        monkeypatch.setenv("FLOTSAM_ECCO_NC", str(sample_nc))
        field_t0 = float(xr.open_dataset(sample_nc)["time"].values[0].astype("datetime64[s]").astype("int64"))

        captured = {}
        real_plan_recovery = recovery_mod.plan_recovery

        def spy(dist, current_field=None, t_start=None, **kw):
            captured["t_start"] = t_start
            captured["has_field"] = current_field is not None
            return real_plan_recovery(dist, current_field=current_field, t_start=t_start, **kw)

        monkeypatch.setattr(recovery_mod, "plan_recovery", spy)
        monkeypatch.setattr(rp, "REPO_ROOT", tmp_path)
        monkeypatch.setattr(
            rp.sys,
            "argv",
            [
                "run_pipeline",
                "--region",
                "yangtze",
                "--currents",
                "ecco",
                "--wind",
                "climate",
                "--no-stokes",
                "--no-river-dynamic",
                "--duration",
                "24",
                "--rounds",
                "2",
                "--ensemble",
                "0",
            ],
        )
        rp.main()
        capsys.readouterr()
        assert captured["has_field"], "在线闭环应带流场做回收规划"
        assert captured["t_start"] == field_t0 + 24 * 3600, (
            f"拦截平流应从决策时刻起: 期望 {field_t0 + 24 * 3600}, "
            f"实得 {captured['t_start']}"
        )


# ============================================================
# ⑤ 孪生实验 E2E (离线合成场, 小规模)
# ============================================================
class TestTwinExperiment:
    def test_twin_runs_and_beats_random_null(self, tmp_path, monkeypatch, capsys):
        """结构完整 + 生产拦截点命中率高于随机零分布 (全确定性)."""
        from flotsam_pipeline.recovery_validation import run_twin_experiment
        from flotsam_pipeline.sample_data import generate_sample_data

        sample_nc = tmp_path / "sample.nc"
        generate_sample_data(sample_nc, verbose=False)
        monkeypatch.setenv("FLOTSAM_ECCO_NC", str(sample_nc))

        result = run_twin_experiment(
            region_key="yangtze",
            duration_h=24.0,
            rounds=2,
            horizon_h=12.0,
            radii_km=(5.0, 10.0),
            n_truth=1500,
            n_random=30,
            verbose=False,
        )
        capsys.readouterr()

        assert result["n_zones"] >= 1
        assert 0.0 <= result["beached_mass_fraction"] <= 1.0
        for key in ("R=5.0km", "R=10.0km"):
            h = result["hit_rates"][key]
            for m in ("plan", "centroid", "prior_top", "random_mean", "random_p95"):
                assert 0.0 <= h[m] <= 1.0, f"{key} {m}={h[m]}"
            # 生产拦截点须显著高于随机零分布 (回收链条有效性的最低证据)
            assert h["plan"] >= h["random_mean"], key
        # R=10km 处生产拦截点高于随机 P95 (大安全边际, 确定性复现)
        assert result["hit_rates"]["R=10.0km"]["plan"] > result["hit_rates"][
            "R=10.0km"
        ]["random_p95"]
