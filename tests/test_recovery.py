"""回收规划/选址/记录/核算 + 投放实验分析.

从 test_pipeline.py 按领域拆出 (E-31): 一个文件 = 一个领域,
便于并行修改.
"""

"""Flotsam agentic pipeline 测试.

覆盖五层模块的核心行为 + 端到端冒烟测试 (合成流场, 不依赖 ECCO 数据文件).
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

REPO_ROOT = Path(__file__).parent.parent

from flotsam_pipeline.numpy_advector import CurrentField2D, advect_2d  # noqa: E402

from flotsam_pipeline.assimilation import assimilate  # noqa: E402
from flotsam_pipeline.bayes_assimilation import (  # noqa: E402
    _prior_presence_prob,
    assimilate_bayesian,
    surveyed_mask,
)
from flotsam_pipeline.eig_planner import (  # noqa: E402
    binary_entropy,
    cell_eig,
    select_eig_targets,
)
from flotsam_pipeline.adaptive_loop import (  # noqa: E402
    high_value_cells,
    mass_covered,
    run_adaptive_loop,
)
from flotsam_pipeline.drone_simulator import (  # noqa: E402
    DroneSimulator,
    GroundTruthField,
)
from flotsam_pipeline.mission_planner import (  # noqa: E402
    cluster_targets,
    plan_mission,
    plan_sortie,
    select_target_cells,
)
from flotsam_pipeline.models import (  # noqa: E402
    DroneSpec,
    Observation,
    ProbabilityField,
    ReleaseSource,
)
from flotsam_pipeline.probability_field import build_probability_field  # noqa: E402
from flotsam_pipeline.report import generate_report  # noqa: E402
from flotsam_pipeline.plan_io import (  # noqa: E402
    SCHEMA,
    plan_from_dict,
    plan_from_json,
    plan_to_dict,
    plan_to_json,
)
from flotsam_pipeline.wind import get_wind_uv_fn  # noqa: E402


from tests.pipeline_helpers import (
    START,
    START_S,  # noqa: E402
    make_current_field,
    make_prob_field,
)


class TestRecovery:
    def _make_dist(self):
        """后验分布场: 两个已确认热点 + 一个未确认区."""
        pf = make_prob_field()
        obs = [
            Observation(t=START_S, lon=122.5, lat=31.5, count=10, confidence=1.0),
            Observation(t=START_S, lon=123.5, lat=30.5, count=6, confidence=1.0),
        ]
        return assimilate(pf, obs)

    def test_identify_zones_only_confirmed(self):
        from flotsam_pipeline.recovery import identify_recovery_zones

        dist = self._make_dist()
        zones = identify_recovery_zones(dist, conf_threshold=0.7, top_k=5)
        assert len(zones) >= 1
        # 质量份额归一 (相对已确认质量)
        total = sum(z["mass_fraction"] for z in zones)
        assert total <= 1.0 + 1e-9
        # 每区置信度都 ≥ 阈值
        for z in zones:
            assert z["confidence"] >= 0.7

    def test_identify_zones_empty_when_no_confirmed(self):
        from flotsam_pipeline.recovery import identify_recovery_zones

        dist = self._make_dist()
        # 阈值设到 1.0 以上 → 无已确认格
        zones = identify_recovery_zones(dist, conf_threshold=1.5)
        assert zones == []

    def test_plan_recovery_without_current_field(self):
        from flotsam_pipeline.recovery import plan_recovery

        dist = self._make_dist()
        plan = plan_recovery(dist, current_field=None, horizon_h=24.0)
        assert plan.n_zones >= 1
        # 无流场 → 拦截点 = 质心, 漂移 0
        for z in plan.zones:
            assert z.drift_km < 1e-6
            assert z.intercept_lon == z.lon
        assert 0 <= plan.confirmed_mass_fraction <= 1

    def test_plan_recovery_advects_downstream(self):
        """均匀东向流场 → 拦截点应在质心东侧."""
        from flotsam_pipeline.recovery import plan_recovery

        dist = self._make_dist()
        field = make_current_field(u_const=0.5, v_const=0.0)
        plan = plan_recovery(dist, current_field=field, t_start=START_S, horizon_h=12.0)
        assert plan.n_zones >= 1
        assert plan.meta["advection"] == "forward"
        for z in plan.zones:
            # 0.5 m/s × 12h ≈ 21.6 km 向东 → 拦截点经度更大
            assert z.intercept_lon > z.lon
            assert z.drift_km > 5.0  # 明显位移

    def test_recovery_json_round_trip(self, tmp_path):
        import json

        from flotsam_pipeline.recovery import plan_recovery, recovery_to_json

        dist = self._make_dist()
        plan = plan_recovery(dist, current_field=None)
        p = tmp_path / "recovery_plan.json"
        recovery_to_json(plan, p, region_name="回收测试海域")
        d = json.loads(p.read_text("utf-8"))
        assert d["schema"] == "flotsam.recovery-plan/v1"
        assert d["region"] == "回收测试海域"
        assert d["n_zones"] == plan.n_zones
        for z in d["zones"]:
            assert {
                "zone_id",
                "lon",
                "lat",
                "mass_fraction",
                "intercept_lon",
                "intercept_lat",
                "drift_km",
                "horizon_h",
            } <= set(z)

    def test_empty_field_gives_empty_plan(self):
        from flotsam_pipeline.recovery import plan_recovery

        dist = self._make_dist()
        dist.density[:] = 0.0  # 空场
        plan = plan_recovery(dist)
        assert plan.n_zones == 0
        assert plan.confirmed_mass_fraction == 0.0


class TestRecoveryIO:
    """recovery_plan.json 双向契约 (与 plan_io / observation_io 对称)."""

    def _make_plan(self):
        pf = make_prob_field()
        obs = [
            Observation(t=START_S, lon=122.5, lat=31.5, count=10, confidence=1.0),
            Observation(t=START_S, lon=123.5, lat=30.5, count=6, confidence=1.0),
        ]
        dist = assimilate(pf, obs)
        from flotsam_pipeline.recovery import plan_recovery

        return plan_recovery(dist, current_field=None, t_start=None, horizon_h=0.0)

    def test_round_trip_preserves_plan(self, tmp_path):
        from flotsam_pipeline.recovery import recovery_from_json, recovery_to_json

        plan = self._make_plan()
        assert plan.n_zones >= 1
        path = tmp_path / "recovery_plan.json"
        recovery_to_json(plan, path, region_name="测试海域")
        back = recovery_from_json(path)
        assert back.n_zones == plan.n_zones
        assert abs(back.confirmed_mass_fraction - plan.confirmed_mass_fraction) < 1e-9
        for a, b in zip(plan.zones, back.zones):
            assert a.zone_id == b.zone_id
            assert abs(a.lon - b.lon) < 1e-9
            assert abs(a.lat - b.lat) < 1e-9
            assert abs(a.mass_fraction - b.mass_fraction) < 1e-9
            assert abs(a.intercept_lon - b.intercept_lon) < 1e-9
            assert a.n_cells == b.n_cells

    def test_schema_versioned(self):
        from flotsam_pipeline.recovery import (
            RECOVERY_SCHEMA,
            recovery_from_dict,
            recovery_to_dict,
        )

        plan = self._make_plan()
        d = recovery_to_dict(plan)
        assert d["schema"] == RECOVERY_SCHEMA
        assert d["schema"].startswith("flotsam.recovery-plan/")
        with pytest.raises(ValueError):
            recovery_from_dict({"schema": "other/v9"})
        with pytest.raises(ValueError):
            recovery_from_dict({"schema": "flotsam.recovery-plan/v99"})

    def test_zone_validation_rejects_invalid(self):
        from flotsam_pipeline.recovery import recovery_from_dict, recovery_to_dict

        plan = self._make_plan()
        base = recovery_to_dict(plan)

        def _mutate(**kw):
            d = json.loads(json.dumps(base))
            d["zones"][0].update(kw)
            return d

        with pytest.raises(ValueError):  # 纬度越界
            recovery_from_dict(_mutate(lat=95.0))
        with pytest.raises(ValueError):  # 质量份额越界
            recovery_from_dict(_mutate(mass_fraction=1.5))
        with pytest.raises(ValueError):  # 置信度越界
            recovery_from_dict(_mutate(confidence=-0.1))
        with pytest.raises(ValueError):  # 负格数
            recovery_from_dict(_mutate(n_cells=-1))
        with pytest.raises(ValueError):  # 布尔冒充数字
            recovery_from_dict(_mutate(lon=True))
        # 缺字段
        d = json.loads(json.dumps(base))
        del d["zones"][0]["intercept_lon"]
        with pytest.raises(ValueError):
            recovery_from_dict(d)

    def test_empty_zones_legal(self):
        """无已确认区 → 空 zones 合法 (不回读报错)."""
        from flotsam_pipeline.recovery import recovery_from_dict

        plan = recovery_from_dict(
            {
                "schema": "flotsam.recovery-plan/v1",
                "zones": [],
                "confirmed_mass_fraction": 0.0,
            }
        )
        assert plan.n_zones == 0

    def test_archived_run_recovery_plan_round_trips(self):
        """真实归档的 recovery_plan.json 可回读 (契约自洽)."""
        from flotsam_pipeline.recovery import recovery_from_json

        path = REPO_ROOT / "pipeline_output" / "recovery_plan.json"
        if not path.exists():
            pytest.skip("无归档 recovery_plan.json")
        plan = recovery_from_json(path)
        assert plan.n_zones >= 0
        assert 0.0 <= plan.confirmed_mass_fraction <= 1.0


class TestRecoveryExecutorProtocol:
    """RecoveryExecutor 协议边界预留 (与 SurveyExecutor 对称)."""

    def test_protocol_runtime_checkable(self):
        from flotsam_pipeline.recovery import (
            RecoveryAccounting,
            RecoveryExecutor,
            RecoveryPlan,
        )

        class StubRecovery:
            def execute(self, plan):
                return RecoveryAccounting(zones=[], recovered_mass=0.0)

        stub = StubRecovery()
        assert isinstance(stub, RecoveryExecutor)  # runtime_checkable

        plan = RecoveryPlan(zones=[], confirmed_mass_fraction=0.0)
        result = stub.execute(plan)
        assert result.n_zones_attempted == 0

    def test_non_conforming_object_fails_check(self):
        from flotsam_pipeline.recovery import RecoveryExecutor

        class NotAnExecutor:
            pass

        assert not isinstance(NotAnExecutor(), RecoveryExecutor)


class TestRecoveryAccounting:
    """回收核算契约 flotsam.recovery-accounting/v1 (双向 + 校验)."""

    def _make_accounting(self):
        from flotsam_pipeline.recovery import RecoveryAccounting, ZoneAccounting

        return RecoveryAccounting(
            zones=[
                ZoneAccounting(
                    zone_id=0, deployed=True, recovered_mass=12.5, note="布设成功"
                ),
                ZoneAccounting(
                    zone_id=1, deployed=False, recovered_mass=0.0, note="海况超限"
                ),
            ],
            recovered_mass=12.5,
            meta={"executor": "stub"},
        )

    def test_round_trip_preserves_accounting(self, tmp_path):
        from flotsam_pipeline.recovery import accounting_from_json, accounting_to_json

        acc = self._make_accounting()
        path = tmp_path / "accounting.json"
        accounting_to_json(acc, path, region_name="测试海域")
        back = accounting_from_json(path)
        assert back.n_zones_attempted == 2
        assert back.n_zones_deployed == 1
        assert abs(back.recovered_mass - 12.5) < 1e-9
        assert back.zones[0].deployed is True
        assert back.zones[1].note == "海况超限"
        assert back.meta == {"executor": "stub"}

    def test_schema_versioned(self):
        from flotsam_pipeline.recovery import (
            ACCOUNTING_SCHEMA,
            accounting_from_dict,
            accounting_to_dict,
        )

        d = accounting_to_dict(self._make_accounting())
        assert d["schema"] == ACCOUNTING_SCHEMA
        assert d["n_zones_attempted"] == 2 and d["n_zones_deployed"] == 1
        with pytest.raises(ValueError):
            accounting_from_dict({"schema": "other/v9"})
        with pytest.raises(ValueError):
            accounting_from_dict({"schema": "flotsam.recovery-accounting/v99"})

    def test_zone_validation_rejects_invalid(self):
        from flotsam_pipeline.recovery import accounting_from_dict, accounting_to_dict

        base = accounting_to_dict(self._make_accounting())

        def _mutate(**kw):
            d = json.loads(json.dumps(base))
            d["zones"][0].update(kw)
            return d

        with pytest.raises(ValueError):  # deployed 须为布尔 (拒绝 1)
            accounting_from_dict(_mutate(deployed=1))
        with pytest.raises(ValueError):  # 负回收量
            accounting_from_dict(_mutate(recovered_mass=-1.0))
        with pytest.raises(ValueError):  # 布尔冒充数字
            accounting_from_dict(_mutate(recovered_mass=True))
        with pytest.raises(ValueError):  # note 须为字符串
            accounting_from_dict(_mutate(note=42))
        # 缺字段
        d = json.loads(json.dumps(base))
        del d["zones"][0]["deployed"]
        with pytest.raises(ValueError):
            accounting_from_dict(d)
        d = json.loads(json.dumps(base))
        del d["zones"][1]["zone_id"]
        with pytest.raises(ValueError):
            accounting_from_dict(d)

    def test_total_mass_validation(self):
        from flotsam_pipeline.recovery import accounting_from_dict

        with pytest.raises(ValueError):
            accounting_from_dict(
                {
                    "schema": "flotsam.recovery-accounting/v1",
                    "zones": [],
                    "recovered_mass": -5.0,
                }
            )
        with pytest.raises(ValueError):
            accounting_from_dict(
                {
                    "schema": "flotsam.recovery-accounting/v1",
                    "zones": [],
                    "recovered_mass": "12",
                }
            )

    def test_empty_zones_legal_and_defaults(self):
        """空核算合法; 缺省 recovered_mass=0, note=''."""
        from flotsam_pipeline.recovery import accounting_from_dict

        acc = accounting_from_dict(
            {
                "schema": "flotsam.recovery-accounting/v1",
                "zones": [{"zone_id": 0, "deployed": True}],
            }
        )
        assert acc.zones[0].recovered_mass == 0.0
        assert acc.zones[0].note == ""
        assert acc.n_zones_deployed == 1

    def test_zone_sum_need_not_equal_total(self):
        """逐区归因与总量口径可不同 (不做求和强制) — 契约如实保留两者."""
        from flotsam_pipeline.recovery import accounting_from_dict, accounting_to_dict

        acc = self._make_accounting()
        acc.recovered_mass = 99.0  # 总量 (称重) ≠ 逐区和 (12.5)
        back = accounting_from_dict(accounting_to_dict(acc))
        assert back.recovered_mass == 99.0
        assert sum(z.recovered_mass for z in back.zones) == 12.5


class TestRecoverySiting:
    """W9: 全区粒子平流汇聚选址 + FTLE/LCS + 不确定性椭圆."""

    def _strain_field(self, alpha_h=0.1):
        """解析纯应变流 u=αx, v=−αy (大域, 粒子不出界)."""
        lon0, lat0 = 122.0, 31.0
        coslat = np.cos(np.deg2rad(lat0))
        lon = np.linspace(116, 128, 61)
        lat = np.linspace(25, 37, 61)
        LON, LAT = np.meshgrid(lon, lat)
        x_km = (LON - lon0) * 111.32 * coslat
        y_km = (LAT - lat0) * 111.32
        U = alpha_h * x_km / 3.6
        V = -alpha_h * y_km / 3.6
        times = pd.date_range("2000-01-01", periods=3, freq="D").values
        ds = xr.Dataset(
            {
                "U": (["lat", "lon", "time"], np.repeat(U[:, :, None], 3, axis=2)),
                "V": (["lat", "lon", "time"], np.repeat(V[:, :, None], 3, axis=2)),
            },
            coords={"lon": lon, "lat": lat, "time": times},
        )
        return CurrentField2D(ds)

    def _rotation_field(self, omega_h=0.2):
        """解析刚体旋转流 u=−ωy, v=ωx (等距变换, 无拉伸)."""
        lon0, lat0 = 122.0, 31.0
        coslat = np.cos(np.deg2rad(lat0))
        lon = np.linspace(120, 124, 41)
        lat = np.linspace(29, 33, 41)
        LON, LAT = np.meshgrid(lon, lat)
        x_km = (LON - lon0) * 111.32 * coslat
        y_km = (LAT - lat0) * 111.32
        U = -omega_h * y_km / 3.6
        V = omega_h * x_km / 3.6
        times = pd.date_range("2000-01-01", periods=3, freq="D").values
        ds = xr.Dataset(
            {
                "U": (["lat", "lon", "time"], np.repeat(U[:, :, None], 3, axis=2)),
                "V": (["lat", "lon", "time"], np.repeat(V[:, :, None], 3, axis=2)),
            },
            coords={"lon": lon, "lat": lat, "time": times},
        )
        return CurrentField2D(ds)

    def test_ftle_strain_matches_analytic(self):
        """纯应变流 FTLE 应恒等于应变率 α (解析解)."""
        from flotsam_pipeline.recovery_siting import ftle_field

        alpha_h = 0.1
        field = self._strain_field(alpha_h)
        lon_eval = np.linspace(121.5, 122.5, 11)
        lat_eval = np.linspace(30.5, 31.5, 11)
        r = ftle_field(field, lon_eval, lat_eval, float(field.time[0]), horizon_h=24.0)
        ftle = r["ftle"]
        assert ftle.shape == (11, 11)
        # 均匀应变: FTLE 处处 ≈ α, 方差极小
        assert ftle.mean() == pytest.approx(alpha_h, abs=0.005)
        assert ftle.std() < 0.005

    def test_ftle_rotation_near_zero(self):
        """刚体旋转流 (等距) FTLE 应 ≈ 0 (无拉伸)."""
        from flotsam_pipeline.recovery_siting import ftle_field

        field = self._rotation_field(omega_h=0.2)
        lon = field.lon
        lat = field.lat
        r = ftle_field(field, lon, lat, float(field.time[0]), horizon_h=12.0)
        inner = r["ftle"][5:-5, 5:-5]
        assert (
            np.abs(inner).mean() < 0.01
        ), f"旋转流 FTLE 应≈0, 实际 {np.abs(inner).mean()}"

    def test_ftle_meta_records_params(self):
        """FTLE 返回 meta 记录 δ 与 T (跨参数比较的前提)."""
        from flotsam_pipeline.recovery_siting import ftle_field

        field = self._strain_field()
        lon_eval = np.linspace(121.5, 122.5, 5)
        lat_eval = np.linspace(30.5, 31.5, 5)
        r = ftle_field(field, lon_eval, lat_eval, float(field.time[0]), horizon_h=12.0)
        assert r["delta_deg"] > 0
        assert r["horizon_h"] == 12.0

    def test_convergence_intercept_shear_differs_from_centroid(self):
        """剪切流: 全区粒子汇聚选址 ≠ 质心平流 (质心是一阶矩, 汇聚点是质量集中处)."""
        from flotsam_pipeline.recovery_siting import convergence_intercept

        lon0, lat0 = 122.0, 31.0
        c = 0.3  # m/s per deg-lat
        lon = np.linspace(119, 125, 61)
        lat = np.linspace(28, 34, 61)
        LON, LAT = np.meshgrid(lon, lat)
        U = c * (LAT - 31.0)
        V = np.zeros_like(U)
        times = pd.date_range("2000-01-01", periods=3, freq="D").values
        field = CurrentField2D(
            xr.Dataset(
                {
                    "U": (["lat", "lon", "time"], np.repeat(U[:, :, None], 3, axis=2)),
                    "V": (["lat", "lon", "time"], np.repeat(V[:, :, None], 3, axis=2)),
                },
                coords={"lon": lon, "lat": lat, "time": times},
            )
        )
        cells = [(yi, 30, 1.0) for yi in range(25, 36)]
        r = convergence_intercept(
            field, cells, lon, lat, float(field.time[0]), horizon_h=24.0
        )
        # 拦截点应偏离质心 (剪切把南北端拉开)
        assert (
            abs(r["intercept_lon"] - r["centroid_lon"]) > 0.01
            or abs(r["intercept_lat"] - r["centroid_lat"]) > 0.01
        ), "剪切流下拦截点不应等于质心"
        assert r["n_particles"] == 11
        assert r["drift_km"] > 0

    def test_convergence_intercept_density_normalized(self):
        """汇聚密度场归一化 (sum==1), argmax 拦截点在域内."""
        from flotsam_pipeline.recovery_siting import convergence_intercept

        field = self._strain_field()
        lon = field.lon
        lat = field.lat
        cells = [(yi, xi, 1.0) for yi in range(28, 33) for xi in range(28, 33)]
        r = convergence_intercept(
            field, cells, lon, lat, float(field.time[0]), horizon_h=12.0
        )
        np.testing.assert_allclose(r["convergence_density"].sum(), 1.0, rtol=1e-6)
        assert (
            r["convergence_lon"].min()
            <= r["intercept_lon"]
            <= r["convergence_lon"].max()
        )
        assert (
            r["convergence_lat"].min()
            <= r["intercept_lat"]
            <= r["convergence_lat"].max()
        )

    def test_convergence_intercept_empty_raises(self):
        """空 cells / 全零权重 抛错."""
        from flotsam_pipeline.recovery_siting import convergence_intercept

        field = self._strain_field()
        lon, lat = field.lon, field.lat
        with pytest.raises(ValueError):
            convergence_intercept(field, [], lon, lat, float(field.time[0]))
        with pytest.raises(ValueError):
            convergence_intercept(
                field, [(30, 30, 0.0)], lon, lat, float(field.time[0])
            )

    def test_uncertainty_ellipse_shape(self):
        """椭圆: 半长轴 ≥ 半短轴, 中心 = 样本均值, 朝向有定义."""
        from flotsam_pipeline.recovery_siting import intercept_uncertainty_ellipse

        rng = np.random.default_rng(0)
        n = 30
        lons = 122.0 + rng.normal(0, 0.05, n)
        lats = 31.0 + rng.normal(0, 0.03, n)
        e = intercept_uncertainty_ellipse(lons, lats)
        assert e["semi_major_km"] >= e["semi_minor_km"]
        assert e["semi_major_km"] > 0
        assert e["center_lon"] == pytest.approx(122.0, abs=0.02)
        assert e["center_lat"] == pytest.approx(31.0, abs=0.02)
        assert -180 <= e["orientation_deg"] <= 180
        assert e["n_samples"] == n

    def test_uncertainty_ellipse_anisotropic(self):
        """各向异性样本: 半长轴应显著大于半短轴."""
        from flotsam_pipeline.recovery_siting import intercept_uncertainty_ellipse

        rng = np.random.default_rng(1)
        n = 50
        # 沿经度方向拉伸 (大 σ), 纬度方向窄 (小 σ)
        lons = 122.0 + rng.normal(0, 0.1, n)
        lats = 31.0 + rng.normal(0, 0.01, n)
        e = intercept_uncertainty_ellipse(lons, lats)
        assert (
            e["semi_major_km"] > 3 * e["semi_minor_km"]
        ), f"经向拉伸样本半长轴应远大于半短轴: {e['semi_major_km']:.1f} vs {e['semi_minor_km']:.1f}"

    def test_uncertainty_ellipse_too_few_raises(self):
        """<2 样本 / 长度不一致 抛错."""
        from flotsam_pipeline.recovery_siting import intercept_uncertainty_ellipse

        with pytest.raises(ValueError):
            intercept_uncertainty_ellipse(np.array([122.0]), np.array([31.0]))
        with pytest.raises(ValueError):
            intercept_uncertainty_ellipse(np.array([122.0, 122.1]), np.array([31.0]))


class TestRecoveryRecords:
    """AE2: 回收记录口径 + 预测命中率 + 二项显著性 (提案 §3.4)."""

    _T0 = 1_700_000_000.0

    @staticmethod
    def _grid_prob():
        """高斯热点概率场, 热点在 (123, 31)."""
        lon_g = np.linspace(121, 125, 41)
        lat_g = np.linspace(29.5, 33, 36)
        LON, LAT = np.meshgrid(lon_g, lat_g)
        prob = np.exp(-((LON - 123.0) ** 2 + (LAT - 31.0) ** 2) / 0.5)
        return prob, lon_g, lat_g

    def _rec(self, oid, rtype, lon=None, lat=None, cls="film", mass=5.0):
        from flotsam_pipeline.recovery_records import RecoveryRecord

        recovered = rtype in ("intercepted", "beached_collected")
        return RecoveryRecord(
            oid,
            cls,
            self._T0,
            122.0,
            31.0,
            rtype,
            recovery_t=self._T0 + 3600 if recovered else None,
            recovery_lon=lon if recovered else None,
            recovery_lat=lat if recovered else None,
            mass_g=mass if recovered else None,
        )

    def test_validation_rejects_bad_records(self):
        from flotsam_pipeline.recovery_records import RecoveryRecord

        with pytest.raises(ValueError, match="recovery_type"):
            RecoveryRecord("x", "film", 0, 122, 31, "teleported")
        with pytest.raises(ValueError, match="condition"):
            RecoveryRecord("x", "film", 0, 122, 31, "lost", condition="melted")
        with pytest.raises(ValueError, match="mass_g"):
            RecoveryRecord("x", "film", 0, 122, 31, "lost", mass_g=-1.0)
        # 已回收但缺回收位置
        with pytest.raises(ValueError, match="回收位置"):
            RecoveryRecord("x", "film", 0, 122, 31, "intercepted")

    def test_json_roundtrip(self):
        from flotsam_pipeline.recovery_records import (
            records_from_json,
            records_to_json,
        )

        recs = [
            self._rec("o0", "intercepted", 122.5, 31.0),
            self._rec("o1", "lost"),
            self._rec("m0", "beached_collected", 122.8, 31.2, cls="macro", mass=50.0),
        ]
        back = records_from_json(records_to_json(recs))
        assert len(back) == 3
        assert back[0].object_id == "o0"
        assert back[2].recovery_type == "beached_collected"
        assert back[1].mass_g is None

    def test_schema_mismatch_raises(self):
        from flotsam_pipeline.recovery_records import records_from_json

        with pytest.raises(ValueError, match="schema"):
            records_from_json('{"schema": "bogus/v9", "records": []}')

    def test_recovery_rate_by_class(self):
        from flotsam_pipeline.recovery_records import recovery_rate_by_class

        recs = [
            self._rec(f"o{i}", "intercepted" if i < 3 else "lost", 122.5, 31.0)
            for i in range(4)
        ]
        recs.append(self._rec("m0", "beached_collected", 122.8, 31.2, cls="macro"))
        rates = recovery_rate_by_class(recs)
        assert rates["film"]["rate"] == pytest.approx(0.75)
        assert rates["film"]["n_lost"] == 1
        assert rates["macro"]["rate"] == pytest.approx(1.0)
        assert rates["_overall"]["rate"] == pytest.approx(0.8)
        assert rates["_overall"]["n_deployed"] == 5

    def test_zone_mask_fraction_matches_top_pct(self):
        from flotsam_pipeline.recovery_records import predicted_zone_mask

        prob, _, _ = self._grid_prob()
        mask = predicted_zone_mask(prob, 20.0)
        # top-20% 掩码占比 ≈ 20% (探针预验证 0.2012)
        assert mask.mean() == pytest.approx(0.20, abs=0.01)
        with pytest.raises(ValueError, match="top_pct"):
            predicted_zone_mask(prob, 0.0)
        with pytest.raises(ValueError, match="top_pct"):
            predicted_zone_mask(prob, 150.0)

    def test_hit_rate_clustered_significant(self):
        """6/8 回收件落在热点区 → 命中率 0.75 ≫ 基线 0.2, p<0.01."""
        from flotsam_pipeline.recovery_records import prediction_hit_rate

        prob, lon_g, lat_g = self._grid_prob()
        recs = [
            self._rec(f"h{i}", "intercepted", 123.0 + 0.05 * i - 0.1, 31.0)
            for i in range(6)
        ]
        recs += [self._rec(f"m{i}", "intercepted", 121.3, 32.7) for i in range(2)]
        hr = prediction_hit_rate(recs, prob, lon_g, lat_g, top_pct=20.0)
        assert hr["n_hits"] == 6
        assert hr["n_recovered"] == 8
        assert hr["hit_rate"] == pytest.approx(0.75)
        assert hr["random_baseline"] == pytest.approx(0.2)
        assert hr["binom_p_value"] < 0.01  # 探针预验证 0.00246

    def test_hit_rate_scattered_not_significant(self):
        """回收件全在热点外 → 命中率 0, p 不显著 (诚实负结果形态)."""
        from flotsam_pipeline.recovery_records import prediction_hit_rate

        prob, lon_g, lat_g = self._grid_prob()
        scattered = [
            (121.2, 29.7),
            (124.8, 32.8),
            (121.5, 32.5),
            (124.5, 29.8),
            (122.0, 30.0),
        ]
        recs = [
            self._rec(f"s{i}", "intercepted", lo, la)
            for i, (lo, la) in enumerate(scattered)
        ]
        hr = prediction_hit_rate(recs, prob, lon_g, lat_g, top_pct=20.0)
        assert hr["n_hits"] == 0
        assert hr["hit_rate"] == pytest.approx(0.0)
        assert hr["binom_p_value"] > 0.5  # 探针预验证 0.65536

    def test_lost_records_excluded_from_hit_rate(self):
        """丢失件不进命中率分母 (幸存者偏差已在 honest_boundary 标注)."""
        from flotsam_pipeline.recovery_records import prediction_hit_rate

        prob, lon_g, lat_g = self._grid_prob()
        recs = [
            self._rec("h0", "intercepted", 123.0, 31.0),
            self._rec("l0", "lost"),
            self._rec("l1", "lost"),
        ]
        hr = prediction_hit_rate(recs, prob, lon_g, lat_g, top_pct=20.0)
        assert hr["n_recovered"] == 1
        assert hr["n_hits"] == 1
        assert "幸存者偏差" in hr["honest_boundary"]

    def test_binom_p_exact_values(self):
        """二项精确双尾 p: k=5,n=5,p=0.2 → 2×0.2^5; 期望命中 → ~1."""
        from flotsam_pipeline.recovery_records import (
            _binom_sf_two_tailed_min,
        )

        assert _binom_sf_two_tailed_min(5, 5, 0.2) == pytest.approx(
            2 * 0.2**5, abs=1e-9
        )
        assert _binom_sf_two_tailed_min(1, 5, 0.2) == pytest.approx(1.0)
        assert _binom_sf_two_tailed_min(0, 0, 0.2) == 1.0

    def test_windage_prior_comparison(self):
        """实测 vs 文献先验对照: deviation = measured − prior."""
        from flotsam_pipeline.recovery_records import windage_prior_comparison

        by_class = {
            "film": {"median": 0.0225, "q25": 0.021, "q75": 0.024, "n_objects": 6},
            "macro": {"median": 0.035, "q25": 0.032, "q75": 0.038, "n_objects": 6},
        }
        comp = windage_prior_comparison(
            by_class, {"film": 0.005, "macro": 0.03, "pellet": 0.001}
        )
        assert comp["film"]["deviation"] == pytest.approx(0.0175)
        assert comp["macro"]["deviation"] == pytest.approx(0.005)
        # 无实测的类别: deviation=None (不虚构)
        assert comp["pellet"]["measured_median"] is None
        assert comp["pellet"]["deviation"] is None


class TestExperimentAnalysis:
    """AG: 实验包 → windage/回收/命中率/搁浅对照 一键分析 + 报告."""

    _M = np.pi / 180.0 * 6371e3
    _T0 = 1_700_000_000.0

    def _synthetic_package(self):
        """合成实验包: 4 轨迹 (2 film + 2 macro) + 4 回收记录 + 概率场."""
        from flotsam_pipeline.experiment_analysis import make_package_template

        dt, n = 900.0, 20
        t = self._T0 + np.arange(n) * dt
        lat0 = 31.0
        coslat = np.cos(np.deg2rad(lat0))
        lon_dr = 122.0 + 0.5 * (t - self._T0) / (self._M * coslat)
        lat = np.full(n, lat0)
        wind = np.tile([5.0, 0.0], (n - 1, 1)).tolist()

        pkg = make_package_template("exp-test")
        pkg["meta"]["region"] = "合成测试海域"
        for cls, ws in (("film", [0.02, 0.022]), ("macro", [0.03, 0.034])):
            for i, w in enumerate(ws):
                pkg["tracks"].append(
                    {
                        "object_id": f"{cls}{i}",
                        "class": cls,
                        "group": 0,
                        "t": t.tolist(),
                        "lon": (
                            122.0
                            + (0.5 + w * 5.0) * (t - self._T0) / (self._M * coslat)
                        ).tolist(),
                        "lat": lat.tolist(),
                        "drifter_t": t.tolist(),
                        "drifter_lon": lon_dr.tolist(),
                        "drifter_lat": lat.tolist(),
                        "wind_uv_segments": wind,
                    }
                )
        pkg["recovery_records"]["records"] = [
            {
                "object_id": "film0",
                "particle_class": "film",
                "release_t": self._T0,
                "release_lon": 122.0,
                "release_lat": 31.0,
                "recovery_type": "intercepted",
                "recovery_t": self._T0 + 3600,
                "recovery_lon": 123.0,
                "recovery_lat": 31.0,
                "mass_g": 10.0,
            },
            {
                "object_id": "film1",
                "particle_class": "film",
                "release_t": self._T0,
                "release_lon": 122.0,
                "release_lat": 31.0,
                "recovery_type": "intercepted",
                "recovery_t": self._T0 + 3600,
                "recovery_lon": 121.3,
                "recovery_lat": 32.7,
                "mass_g": 8.0,
            },
            {
                "object_id": "macro0",
                "particle_class": "macro",
                "release_t": self._T0,
                "release_lon": 122.0,
                "release_lat": 31.0,
                "recovery_type": "beached_collected",
                "recovery_t": self._T0 + 7200,
                "recovery_lon": 123.05,
                "recovery_lat": 31.05,
                "mass_g": 50.0,
            },
            {
                "object_id": "macro1",
                "particle_class": "macro",
                "release_t": self._T0,
                "release_lon": 122.0,
                "release_lat": 31.0,
                "recovery_type": "lost",
            },
        ]
        lon_g = np.linspace(121, 125, 41)
        lat_g = np.linspace(29.5, 33, 36)
        LON, LAT = np.meshgrid(lon_g, lat_g)
        prob = np.exp(-((LON - 123.0) ** 2 + (LAT - 31.0) ** 2) / 0.5)
        pkg["probability_field"] = {
            "lon": lon_g.tolist(),
            "lat": lat_g.tolist(),
            "prob": prob.tolist(),
        }
        return pkg

    def test_template_schema_and_keys(self):
        from flotsam_pipeline.experiment_analysis import (
            SCHEMA,
            make_package_template,
        )

        t = make_package_template("exp-x")
        assert t["schema"] == SCHEMA
        assert "tracks" in t and "recovery_records" in t
        assert t["recovery_records"]["schema"] == "flotsam.recovery-records/v1"

    def test_load_package_bad_schema_raises(self, tmp_path):
        from flotsam_pipeline.experiment_analysis import load_experiment_package

        p = tmp_path / "bad.json"
        p.write_text('{"schema": "bogus/v1"}', encoding="utf-8")
        with pytest.raises(ValueError, match="schema"):
            load_experiment_package(p)

    def test_end_to_end_synthetic_package(self, tmp_path):
        """合成包端到端: windage/回收率/命中率数值全锁定 (探针预验证)."""
        import json as _json

        from flotsam_pipeline.experiment_analysis import (
            analyze_experiment,
            load_experiment_package,
        )

        p = tmp_path / "pkg.json"
        p.write_text(_json.dumps(self._synthetic_package()), encoding="utf-8")
        res = analyze_experiment(load_experiment_package(p))

        film = res["windage"]["campaign"]["by_class"]["film"]
        macro = res["windage"]["campaign"]["by_class"]["macro"]
        assert film["median"] == pytest.approx(0.021, abs=1e-9)
        assert macro["median"] == pytest.approx(0.032, abs=1e-9)
        # 实测 vs DEFAULT_CLASSES 先验 (film 0.5% / macro 3%)
        assert res["windage"]["comparison"]["film"]["deviation"] == pytest.approx(
            0.016, abs=1e-9
        )
        assert res["windage"]["comparison"]["macro"]["deviation"] == pytest.approx(
            0.002, abs=1e-9
        )

        ov = res["recovery"]["rates"]["_overall"]
        assert (ov["n_deployed"], ov["n_recovered"], ov["n_lost"]) == (4, 3, 1)
        assert ov["rate"] == pytest.approx(0.75)

        hr = res["hit_rate"]
        assert (hr["n_hits"], hr["n_recovered"]) == (2, 3)
        assert hr["binom_p_value"] == pytest.approx(0.208, abs=1e-3)

        assert res["beaching"] is None
        assert any("beaching" in s for s in res["skipped"])

    def test_missing_prob_field_skips_hit_rate(self, tmp_path):
        """无概率场 → 命中率诚实跳过 (不用其他场冒充)."""
        import json as _json

        from flotsam_pipeline.experiment_analysis import (
            analyze_experiment,
            load_experiment_package,
        )

        pkg = self._synthetic_package()
        pkg["probability_field"] = None
        p = tmp_path / "pkg.json"
        p.write_text(_json.dumps(pkg), encoding="utf-8")
        res = analyze_experiment(load_experiment_package(p))
        assert res["hit_rate"] is None
        assert any("概率场" in s for s in res["skipped"])
        # windage/回收仍正常
        assert res["windage"] is not None
        assert res["recovery"]["rates"] is not None

    def test_render_report_sections(self):
        from flotsam_pipeline.experiment_analysis import (
            analyze_experiment,
            render_experiment_report,
        )

        res = analyze_experiment(self._synthetic_package())
        report = render_experiment_report(res)
        assert "# 真实投放实验分析报告" in report
        assert "windage 实测 vs 文献先验" in report
        assert "回收率（分类别）" in report
        assert "预测命中率" in report
        assert "跳过的分析" in report  # beaching 跳过诚实标注
        assert "诚实边界" in report

    def test_cli_template_and_package_run(self, tmp_path, capsys):
        """CLI: --template 打印模板; --package --out 写报告文件."""
        import json as _json

        from flotsam_pipeline.experiment_analysis import main

        assert main(["--template"]) == 0
        out = capsys.readouterr().out
        assert _json.loads(out)["schema"] == "flotsam.experiment-package/v1"

        p = tmp_path / "pkg.json"
        p.write_text(_json.dumps(self._synthetic_package()), encoding="utf-8")
        report_path = tmp_path / "report.md"
        assert main(["--package", str(p), "--out", str(report_path)]) == 0
        assert report_path.exists()
        assert "真实投放实验分析报告" in report_path.read_text("utf-8")

    def test_cli_bad_package_exit_1(self, tmp_path, capsys):
        from flotsam_pipeline.experiment_analysis import main

        p = tmp_path / "bad.json"
        p.write_text('{"schema": "bogus"}', encoding="utf-8")
        assert main(["--package", str(p)]) == 1
        assert "实验包读取失败" in capsys.readouterr().err

    def test_beaching_branch_with_field_nc(self, tmp_path):
        """beaching_observations + --field-nc → 搁浅对照分支真实执行."""
        import pandas as pd
        import xarray as xr

        from flotsam_pipeline.experiment_analysis import analyze_experiment
        from flotsam_pipeline.hycom_currents import save_current_field_nc
        from flotsam_pipeline.numpy_advector import CurrentField2D

        # 东海岸 + 东向流 (与 AF1 同), 释放点近岸使 96h 可达海岸
        lon = np.linspace(120, 125, 51)
        lat = np.linspace(29, 34, 51)
        LON, LAT = np.meshgrid(lon, lat)
        U = np.full_like(LON, 0.5)
        V = np.zeros_like(LON)
        land = lon > 123.0
        U[:, land] = np.nan
        V[:, land] = np.nan
        times = pd.date_range("2000-01-01", periods=6, freq="D").values
        ds = xr.Dataset(
            {
                "U": (["lat", "lon", "time"], np.repeat(U[:, :, None], 6, axis=2)),
                "V": (["lat", "lon", "time"], np.repeat(V[:, :, None], 6, axis=2)),
            },
            coords={"lon": lon, "lat": lat, "time": times},
        )
        field = CurrentField2D(ds)
        field_nc = tmp_path / "currents.nc"
        save_current_field_nc(field, field_nc, region_name="test")

        t0 = float(pd.Timestamp("2000-01-01").timestamp())
        pkg = self._synthetic_package()
        pkg["beaching_observations"] = [
            {
                "object_id": "b0",
                "release_lon": 122.5,
                "release_lat": 31.5,
                "release_t": t0,
                "duration_h": 96.0,
                "n_particles": 400,
                "p_beach": 1.0,
                "seed": 42,
                "obs_lon": 122.95,
                "obs_lat": 31.5,
            },
        ]
        res = analyze_experiment(pkg, field_nc=field_nc)
        assert res["beaching"] is not None
        b = res["beaching"][0]
        assert b["object_id"] == "b0"
        assert b["n_beached"] > 0  # 探针预验证 400
        assert b["separation_km"] == pytest.approx(8.6, abs=0.5)
        # 报告渲染含搁浅对照表
        from flotsam_pipeline.experiment_analysis import render_experiment_report

        report = render_experiment_report(res)
        assert "搁浅对照" in report
        assert "b0" in report
