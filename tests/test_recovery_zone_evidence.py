"""Wave BT 测试 — 回收区证据质量标注 (evidence_ratio 相对虚警地板).

BS 证明残留假区无法被任何 observation 级过滤器安全剔除 (稀疏真区与假区都贴在
虚警地板上). BT 不删区, 而是**如实标注**每区的证据强度, 供专业用户人工降权:

    evidence_ratio = (该区检出事件 / 巡航采样努力) / p_false_alarm

  ~1   → 贴在虚警地板上 (弱证据: 稀疏真区 或 纯虚警, observation 级不可分);
  >>1  → 显著高于地板 (致密羽流核心, 可靠).

预验证 (孪生 p_fa=0.05 + Δ36km, 种子 1/4/7): 致密真区 ratio 4.8-10.3, 假区与
稀疏真区 0.76-1.29 — 标注能把致密核心区从弱区中挑出, 但不能区分稀疏真区与假区
(继承 BS 诚实边界). 标注是**缓解**(供人工降权)而非**解决**(不自动删区).

本测试钉住:
1. compute_zone_evidence 公式与守卫 (ratio=(事件/努力)/p_fa; 努力=0→0; p_fa=0 抛错).
2. plan_recovery 集成 (给证据参数→meta["zone_evidence"]; 默认不给→无该键逐位不变).
3. 孪生接线 (sensor_false_alarm>0→out["zone_evidence"]; =0→无该键).
4. 能力钉住: 虚警口径下至少一个回收区证据显著超地板 (致密核心可辨).
"""

import pytest

pytestmark = pytest.mark.slow

import numpy as np


def _common():
    return dict(
        region_key="yangtze",
        duration_h=24.0,
        rounds=3,
        n_drones=4,
        horizon_h=12.0,
        radii_km=(10.0,),
        n_truth=8000,
        n_random=20,
        truth_source_offset_deg=(0.3, -0.2),
        exploration=True,
        false_alarm_robust_explore=True,
        verbose=False,
    )


def _mk_plan(lon_a, lat_a, lon_b, lat_b):
    """单架次两航点的最小计划 (供努力计算)."""
    from flotsam_pipeline.models import MissionPlan, Sortie, Waypoint

    return MissionPlan(
        sorties=[
            Sortie(
                drone_id=0,
                waypoints=[
                    Waypoint(lon=lon_a, lat=lat_a, t_arrive=0.0),
                    Waypoint(lon=lon_b, lat=lat_b, t_arrive=60.0),
                ],
                t_start=0.0,
                t_end=120.0,
            )
        ],
        wind_windows=[],
    )


def _mk_obs(lon, lat, count=1, n=1):
    from flotsam_pipeline.models import Observation

    return [
        Observation(t=float(i), lon=lon, lat=lat, count=count, confidence=1.0)
        for i in range(n)
    ]


class TestComputeZoneEvidence:
    def test_ratio_formula(self):
        from flotsam_pipeline.recovery import compute_zone_evidence

        lon = np.array([0.0, 0.1])
        lat = np.array([0.0, 0.1])
        # 短 leg → 1 个采样点落在 (0,0); 3 条检出也在 (0,0)
        plans = [_mk_plan(0.0, 0.0, 0.001, 0.0)]
        obs = _mk_obs(0.0, 0.0, count=1, n=3)
        out = compute_zone_evidence(
            [[(0, 0)]],
            obs,
            plans,
            lon,
            lat,
            p_false_alarm=0.05,
            sample_interval_s=30.0,
            cruise_speed_ms=20.0,
        )
        assert len(out) == 1
        z = out[0]
        assert z["effort"] == 1
        assert z["n_events"] == 3
        assert z["tot_count"] == 3
        # rate = 3/1 = 3; ratio = 3/0.05 = 60
        assert abs(z["detection_rate"] - 3.0) < 1e-9
        assert abs(z["evidence_ratio"] - 60.0) < 1e-9

    def test_zero_effort_gives_zero_ratio(self):
        from flotsam_pipeline.recovery import compute_zone_evidence

        lon = np.array([0.0, 0.1])
        lat = np.array([0.0, 0.1])
        out = compute_zone_evidence(
            [[(0, 0)]],
            _mk_obs(0.0, 0.0, n=2),
            [],
            lon,
            lat,
            p_false_alarm=0.05,
        )
        assert out[0]["effort"] == 0
        assert out[0]["evidence_ratio"] == 0.0

    def test_p_fa_zero_raises(self):
        from flotsam_pipeline.recovery import compute_zone_evidence

        try:
            compute_zone_evidence(
                [[(0, 0)]],
                [],
                [],
                np.array([0.0]),
                np.array([0.0]),
                p_false_alarm=0.0,
            )
            raised = False
        except ValueError:
            raised = True
        assert raised, "p_false_alarm=0 应抛 ValueError (无虚警地板, 标注无意义)"


class TestPlanRecoveryEvidenceIntegration:
    def _field(self):
        from flotsam_pipeline.models import DistributionField

        lon = np.array([0.0, 0.1, 0.2, 0.3, 0.4])
        lat = np.array([0.0, 0.1, 0.2, 0.3, 0.4])
        density = np.zeros((5, 5))
        density[2, 2] = 0.6
        density[2, 3] = 0.4
        confidence = np.full((5, 5), 0.3)
        confidence[2, 2] = 0.9
        confidence[2, 3] = 0.8
        return DistributionField(
            lon=lon, lat=lat, density=density, confidence=confidence
        )

    def test_zone_evidence_present_when_enabled(self):
        from flotsam_pipeline.recovery import plan_recovery

        dist = self._field()
        plans = [_mk_plan(0.2, 0.2, 0.3, 0.2)]
        obs = _mk_obs(0.2, 0.2, n=4) + _mk_obs(0.3, 0.2, n=2)
        rec = plan_recovery(
            dist,
            current_field=None,
            t_start=None,
            horizon_h=0.0,
            conf_threshold=0.7,
            top_k=5,
            cluster_radius_km=15.0,
            evidence_observations=obs,
            evidence_plans=plans,
            evidence_p_fa=0.05,
        )
        assert rec.n_zones >= 1
        ze = rec.meta.get("zone_evidence")
        assert ze is not None, "给定证据参数应产出 zone_evidence"
        assert abs(ze["p_false_alarm_floor"] - 0.05) < 1e-12
        assert len(ze["zones"]) == rec.n_zones
        for z in ze["zones"]:
            assert {
                "zone_id",
                "n_events",
                "tot_count",
                "effort",
                "detection_rate",
                "evidence_ratio",
            } <= set(z)

    def test_zone_evidence_absent_by_default(self):
        from flotsam_pipeline.recovery import plan_recovery

        dist = self._field()
        rec = plan_recovery(
            dist,
            current_field=None,
            t_start=None,
            horizon_h=0.0,
            conf_threshold=0.7,
            top_k=5,
            cluster_radius_km=15.0,
        )
        assert (
            "zone_evidence" not in rec.meta
        ), "默认不给证据参数, meta 不得含 zone_evidence (逐位不变)"


class TestTwinWiring:
    def test_twin_zone_evidence_when_false_alarm(self, tmp_path, monkeypatch, capsys):
        from flotsam_pipeline.recovery_validation import run_twin_experiment
        from flotsam_pipeline.sample_data import generate_sample_data

        sample_nc = tmp_path / "sample.nc"
        generate_sample_data(sample_nc, verbose=False)
        monkeypatch.setenv("FLOTSAM_ECCO_NC", str(sample_nc))

        res = run_twin_experiment(
            sensor_false_alarm=0.05, seed=1, return_artifacts=True, **_common()
        )
        capsys.readouterr()
        ze = res.get("zone_evidence")
        assert ze is not None, "虚警口径下孪生应附 zone_evidence"
        assert ze["zones"], "应至少有一个区的证据"

    def test_twin_no_zone_evidence_baseline(self, tmp_path, monkeypatch, capsys):
        from flotsam_pipeline.recovery_validation import run_twin_experiment
        from flotsam_pipeline.sample_data import generate_sample_data

        sample_nc = tmp_path / "sample.nc"
        generate_sample_data(sample_nc, verbose=False)
        monkeypatch.setenv("FLOTSAM_ECCO_NC", str(sample_nc))

        res = run_twin_experiment(sensor_false_alarm=0.0, seed=1, **_common())
        capsys.readouterr()
        assert (
            "zone_evidence" not in res
        ), "无虚警基线不得附 zone_evidence (无地板, 逐位不变)"


class TestEvidenceSeparatesDenseCore:
    """能力钉住: 虚警口径下致密核心区证据显著超地板 (可辨), 供人工降权弱区."""

    def test_some_zone_exceeds_floor(self, tmp_path, monkeypatch, capsys):
        from flotsam_pipeline.recovery_validation import run_twin_experiment
        from flotsam_pipeline.sample_data import generate_sample_data

        sample_nc = tmp_path / "sample.nc"
        generate_sample_data(sample_nc, verbose=False)
        monkeypatch.setenv("FLOTSAM_ECCO_NC", str(sample_nc))

        exceeded_any = []
        for seed in (1, 4, 7):
            res = run_twin_experiment(sensor_false_alarm=0.05, seed=seed, **_common())
            ze = res.get("zone_evidence")
            assert ze is not None
            ratios = [z["evidence_ratio"] for z in ze["zones"]]
            exceeded_any.append(any(r > 1.0 for r in ratios))
        capsys.readouterr()
        assert all(exceeded_any), (
            "每个种子都应至少有一个回收区证据超出虚警地板 (致密核心可辨); "
            f"各种子是否超出: {exceeded_any}"
        )


class TestProductionWiring:
    """生产 run_pipeline 仿真路径: --sim-false-alarm>0 → recovery_plan.json 带
    zone_evidence; 默认 (无虚警) 不带 (逐位不变)."""

    def _run(self, tmp_path, monkeypatch, capsys, extra_argv):
        import json

        import flotsam_pipeline.run_pipeline as rp
        from flotsam_pipeline.sample_data import generate_sample_data

        sample_nc = tmp_path / "sample.nc"
        generate_sample_data(sample_nc, verbose=False)
        monkeypatch.setenv("FLOTSAM_ECCO_NC", str(sample_nc))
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
            ]
            + extra_argv,
        )
        rp.main()
        capsys.readouterr()
        rec_path = tmp_path / "pipeline_output" / "recovery_plan.json"
        assert rec_path.exists(), "生产仿真路径应写出 recovery_plan.json"
        return json.loads(rec_path.read_text())

    def test_zone_evidence_in_production_when_false_alarm(
        self, tmp_path, monkeypatch, capsys
    ):
        rec = self._run(tmp_path, monkeypatch, capsys, ["--sim-false-alarm", "0.05"])
        ze = rec.get("meta", {}).get("zone_evidence")
        assert (
            ze is not None
        ), "--sim-false-alarm>0 时生产 recovery_plan.json 应带 zone_evidence"
        assert abs(ze["p_false_alarm_floor"] - 0.05) < 1e-12
        assert ze["zones"], "应至少有一个区的证据"

    def test_no_zone_evidence_by_default_production(
        self, tmp_path, monkeypatch, capsys
    ):
        rec = self._run(tmp_path, monkeypatch, capsys, [])
        assert "zone_evidence" not in rec.get(
            "meta", {}
        ), "默认无虚警, 生产 recovery_plan.json 不得带 zone_evidence (逐位不变)"
