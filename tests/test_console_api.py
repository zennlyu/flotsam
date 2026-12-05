"""控制台 REST/PDF 端点 (TestClient, 临时运行目录).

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
    _make_pdf_run_dir,
    _sample_observations,
    make_current_field,
    make_prob_field,
)


class TestRunManifest:
    def _make_report(self, tmp_path):
        """跑一遍迷你管线, 返回 (report, plan, obs)."""
        pf = make_prob_field()
        spec = DroneSpec(n_drones=2, range_km=150.0, base_lon=121.8, base_lat=31.3)
        plan = plan_mission(pf, spec, t_start=START_S, top_k=8)
        gt = GroundTruthField.from_probability_field(pf, n_particles=1500, seed=7)
        sim = DroneSimulator(gt, spec, sample_interval_s=30.0, seed=11)
        obs = sim.execute_plan(plan)
        dist = assimilate(pf, obs)
        sources = [ReleaseSource(lon=122.0, lat=31.0, label="测试源")]
        report = generate_report(
            dist,
            plan,
            obs,
            tmp_path,
            region_name="清单测试海域",
            sources=sources,
            bbox=(121.0, 124.0, 30.0, 33.0),
        )
        return report, plan, obs

    def test_manifest_written_with_schema(self, tmp_path):
        import json

        self._make_report(tmp_path)
        p = tmp_path / "run_manifest.json"
        assert p.exists()
        m = json.loads(p.read_text("utf-8"))
        assert m["schema"] == "flotsam.run-manifest/v1"
        assert m["region"]["name"] == "清单测试海域"
        assert m["region"]["bbox"] == [121.0, 124.0, 30.0, 33.0]

    def test_manifest_summary_consistent(self, tmp_path):
        import json

        _, plan, obs = self._make_report(tmp_path)
        m = json.loads((tmp_path / "run_manifest.json").read_text("utf-8"))
        s = m["summary"]
        assert s["n_sorties"] == plan.n_sorties
        assert s["n_observations"] == len(obs)
        assert s["total_detected"] == sum(o.count for o in obs)
        assert 0 <= s["coverage_percent"] <= 100

    def test_manifest_observations_carry_coordinates(self, tmp_path):
        import json

        _, _, obs = self._make_report(tmp_path)
        m = json.loads((tmp_path / "run_manifest.json").read_text("utf-8"))
        assert len(m["observations"]) == len(obs)
        for o in m["observations"]:
            assert {"t", "lon", "lat", "count", "confidence", "drone_id"} <= set(o)

    def test_manifest_sources_and_hotspots(self, tmp_path):
        import json

        self._make_report(tmp_path)
        m = json.loads((tmp_path / "run_manifest.json").read_text("utf-8"))
        assert m["sources"][0]["label"] == "测试源"
        assert len(m["hotspots"]) >= 1
        assert m["hotspots"][0]["rank"] == 1

    def test_manifest_path_in_report_meta(self, tmp_path):
        report, _, _ = self._make_report(tmp_path)
        assert "manifest_path" in report.meta
        assert Path(report.meta["manifest_path"]).exists()

    def test_manifest_flux_block_with_region_key(self, tmp_path):
        """W2: region_key 传入时 manifest 携带文献通量块."""
        import json

        pf = make_prob_field()
        spec = DroneSpec(n_drones=2, range_km=150.0, base_lon=121.8, base_lat=31.3)
        plan = plan_mission(pf, spec, t_start=START_S, top_k=8)
        gt = GroundTruthField.from_probability_field(pf, n_particles=1500, seed=7)
        sim = DroneSimulator(gt, spec, sample_interval_s=30.0, seed=11)
        obs = sim.execute_plan(plan)
        dist = assimilate(pf, obs)
        generate_report(
            dist,
            plan,
            obs,
            tmp_path,
            region_name="长江口—杭州湾海域",
            sources=[],
            bbox=(121.0, 124.0, 30.0, 33.0),
            region_key="yangtze",
        )
        m = json.loads((tmp_path / "run_manifest.json").read_text("utf-8"))
        flux = m["region"]["flux"]
        assert flux is not None
        assert flux["river"] == "Yangtze (Chang Jiang)"
        assert flux["lebreton_2017_t_yr"] == 333_000.0
        assert flux["lebreton_2017_rank"] == 1
        assert "Lebreton" in flux["references"]

    def test_manifest_flux_null_without_region_key(self, tmp_path):
        """W2: 不传 region_key 时 flux 为 null (不编造)."""
        import json

        self._make_report(tmp_path)
        m = json.loads((tmp_path / "run_manifest.json").read_text("utf-8"))
        assert m["region"]["flux"] is None

    def test_manifest_flux_null_for_unlisted_river(self, tmp_path):
        """W2: 无文献数据的河流 (黄河) flux 块存在但数值为 null."""
        import json

        pf = make_prob_field()
        spec = DroneSpec(n_drones=2, range_km=150.0, base_lon=121.8, base_lat=31.3)
        plan = plan_mission(pf, spec, t_start=START_S, top_k=8)
        gt = GroundTruthField.from_probability_field(pf, n_particles=1500, seed=7)
        sim = DroneSimulator(gt, spec, sample_interval_s=30.0, seed=11)
        obs = sim.execute_plan(plan)
        dist = assimilate(pf, obs)
        generate_report(
            dist,
            plan,
            obs,
            tmp_path,
            region_name="黄河口",
            sources=[],
            bbox=(118.0, 121.5, 36.5, 38.5),
            region_key="yellow",
        )
        m = json.loads((tmp_path / "run_manifest.json").read_text("utf-8"))
        flux = m["region"]["flux"]
        assert flux is not None  # 记录存在
        assert flux["lebreton_2017_t_yr"] is None  # 数值如实为 null
        assert flux["meijer_2021_t_yr"] is None

    def test_markdown_flux_section(self, tmp_path):
        """W2: markdown 报告含文献通量上下文与引用."""
        pf = make_prob_field()
        spec = DroneSpec(n_drones=2, range_km=150.0, base_lon=121.8, base_lat=31.3)
        plan = plan_mission(pf, spec, t_start=START_S, top_k=8)
        gt = GroundTruthField.from_probability_field(pf, n_particles=1500, seed=7)
        sim = DroneSimulator(gt, spec, sample_interval_s=30.0, seed=11)
        obs = sim.execute_plan(plan)
        dist = assimilate(pf, obs)
        report = generate_report(
            dist,
            plan,
            obs,
            tmp_path,
            region_name="长江口—杭州湾海域",
            sources=[],
            bbox=(121.0, 124.0, 30.0, 33.0),
            region_key="yangtze",
        )
        assert "河流塑料输入上下文" in report.markdown
        assert "333,000" in report.markdown
        assert "Lebreton" in report.markdown
        assert "Meijer" in report.markdown

    def test_markdown_no_flux_section_without_key(self, tmp_path):
        """W2: 不传 region_key 时 markdown 不出现通量段落."""
        report, _, _ = self._make_report(tmp_path)
        assert "河流塑料输入上下文" not in report.markdown


class TestConsoleAPI:
    """web_console FastAPI 端点 (TestClient, 临时运行目录)."""

    @pytest.fixture()
    def client(self, tmp_path, monkeypatch):
        import web_console.app as wc

        runs_dir = tmp_path / "runs"
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)

        # 造一个运行: 迷你管线 → runs/test-run/
        run_dir = runs_dir / "test-run"
        run_dir.mkdir(parents=True)
        pf = make_prob_field()
        spec = DroneSpec(n_drones=2, range_km=150.0, base_lon=121.8, base_lat=31.3)
        plan = plan_mission(pf, spec, t_start=START_S, top_k=8)
        gt = GroundTruthField.from_probability_field(pf, n_particles=1500, seed=7)
        sim = DroneSimulator(gt, spec, sample_interval_s=30.0, seed=11)
        obs = sim.execute_plan(plan)
        dist = assimilate(pf, obs)
        generate_report(
            dist,
            plan,
            obs,
            run_dir,
            region_name="控制台测试海域",
            sources=[ReleaseSource(lon=122.0, lat=31.0, label="测试源")],
            bbox=(121.0, 124.0, 30.0, 33.0),
        )
        plan_to_json(plan, run_dir / "mission_plan.json", region_name="控制台测试海域")
        # 归档流场 (W18 反向溯源端点的前提)
        from flotsam_pipeline.hycom_currents import save_current_field_nc

        save_current_field_nc(
            make_current_field(),
            run_dir / "currents.nc",
            region_name="控制台测试海域",
        )
        # 归档集合 (W18 不确定性图层端点的前提)
        from flotsam_pipeline.ensemble import (
            EnsembleConfig,
            build_ensemble,
            save_ensemble_nc,
        )

        ens = build_ensemble(
            make_current_field(),
            [ReleaseSource(lon=122.0, lat=31.0, n_particles=200, label="测试源")],
            EnsembleConfig(n_members=3),
            duration_h=12,
            grid_res_deg=0.25,
            dt_s=3600.0,
            windage=0.02,
            seed=42,
        )
        save_ensemble_nc(ens, run_dir / "ensemble.nc", region_name="控制台测试海域")

        from fastapi.testclient import TestClient

        return TestClient(wc.app)

    def test_health(self, client):
        r = client.get("/api/health")
        assert r.status_code == 200
        assert r.json()["ok"] is True

    def test_runs_lists_test_run(self, client):
        r = client.get("/api/runs")
        assert r.status_code == 200
        keys = [x["key"] for x in r.json()["runs"]]
        assert "test-run" in keys

    def test_manifest_endpoint(self, client):
        r = client.get("/api/run/test-run/manifest")
        assert r.status_code == 200
        m = r.json()
        assert m["schema"] == "flotsam.run-manifest/v1"
        assert m["region"]["name"] == "控制台测试海域"

    def test_plan_endpoint(self, client):
        r = client.get("/api/run/test-run/plan")
        assert r.status_code == 200
        p = r.json()
        assert p["schema"] == SCHEMA
        assert p["n_sorties"] >= 1

    def test_field_endpoint_round_trips_netcdf(self, client):
        r = client.get("/api/run/test-run/field")
        assert r.status_code == 200
        f = r.json()
        assert len(f["lon"]) > 1 and len(f["lat"]) > 1
        assert len(f["density"]) == len(f["lat"])
        assert len(f["density"][0]) == len(f["lon"])
        # 归一化密度场守恒
        total = sum(sum(row) for row in f["density"])
        assert abs(total - 1.0) < 1e-3

    def test_report_endpoint_markdown(self, client):
        r = client.get("/api/run/test-run/report")
        assert r.status_code == 200
        assert "控制台测试海域" in r.text

    def test_unknown_run_404(self, client):
        assert client.get("/api/run/nope/manifest").status_code == 404

    def test_regions_endpoint(self, client):
        r = client.get("/api/regions")
        assert r.status_code == 200
        keys = [x["key"] for x in r.json()["regions"]]
        assert "yangtze" in keys and "pearl" in keys

    def test_index_serves_html(self, client):
        r = client.get("/")
        assert r.status_code == 200
        assert "MISSION CONSOLE" in r.text

    def test_citizen_page_serves_html(self, client):
        """W12: /citizen 手机友好上报页."""
        r = client.get("/citizen")
        assert r.status_code == 200
        assert "公民科学" in r.text

    def test_citizen_upload_endpoint(self, client):
        """W12: 公民报告上传 → 适配 → 校验 → 归档 citizen_obs.json."""
        payload = {
            "reports": [
                {
                    "t": 1000.0,
                    "lon": 122.0,
                    "lat": 31.0,
                    "abundance": 3,
                    "report_quality": 0.8,
                    "location_radius_m": 100.0,
                    "note": "test",
                },
                {
                    "t": 1100.0,
                    "lon": 122.5,
                    "lat": 31.5,
                    "abundance": 1,
                    "report_quality": 0.6,
                },
            ]
        }
        r = client.post("/api/run/test-run/citizen-upload", json=payload)
        assert r.status_code == 200, r.text
        j = r.json()
        assert j["ok"] is True
        assert j["n_reports"] == 2
        # abundance 3 → 20 件, abundance 1 → 1 件 (保守映射)
        assert j["total_count"] == 21
        assert "citizen_obs.json" in j["saved_to"]
        assert "replay_command" in j

    def test_backtrack_endpoint(self, client):
        """W18: 反向溯源 + 源归因 (东向流 → 回溯向西, 归因到清单源)."""
        payload = {"points": [{"lon": 122.5, "lat": 31.5}], "duration_h": 48}
        r = client.post("/api/run/test-run/backtrack", json=payload)
        assert r.status_code == 200, r.text
        j = r.json()
        assert len(j["back_points"]) == 1
        # 均匀东向流: 反向积分终点在观测点西侧
        assert j["back_points"][0]["lon"] < 122.5
        attr = j["attribution"]
        assert attr["n_points"] == 1
        # 清单源 (122.0, 31.0) 在 50km 归因半径内可达
        assert attr["dominant_source"] == "测试源"
        assert attr["fractions"][0] == pytest.approx(1.0)
        assert attr["unattributed"] == pytest.approx(0.0)
        assert j["meta"]["n_sources"] == 1

    def test_backtrack_validation_errors(self, client):
        """W18: 非法请求 → 422 (空点/越界时长/越界半径/坏坐标)."""
        assert (
            client.post("/api/run/test-run/backtrack", json={"points": []}).status_code
            == 422
        )
        assert (
            client.post(
                "/api/run/test-run/backtrack",
                json={"points": [{"lon": 122.5, "lat": 31.5}], "duration_h": 1.0},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/run/test-run/backtrack",
                json={"points": [{"lon": 122.5, "lat": 31.5}], "radius_km": 9999.0},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/run/test-run/backtrack",
                json={"points": [{"lon": 122.5, "lat": 95.0}]},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/run/test-run/backtrack",
                json={"points": [{"lon": "abc", "lat": 31.5}]},
            ).status_code
            == 422
        )

    def test_backtrack_missing_currents_404(self, client):
        """W18: 运行无 currents.nc (旧版运行) → 404."""
        import web_console.app as wc

        (wc.RUNS_DIR / "test-run" / "currents.nc").unlink()
        r = client.post(
            "/api/run/test-run/backtrack",
            json={"points": [{"lon": 122.5, "lat": 31.5}]},
        )
        assert r.status_code == 404

    def test_ensemble_endpoint(self, client):
        """W18: 集合均值 + 离散度端点 (均值归一化, 离散度非负)."""
        r = client.get("/api/run/test-run/ensemble")
        assert r.status_code == 200, r.text
        j = r.json()
        assert j["n_members"] == 3
        assert len(j["lon"]) > 1 and len(j["lat"]) > 1
        mean_sum = sum(sum(row) for row in j["mean"])
        assert mean_sum == pytest.approx(1.0, abs=1e-3)
        assert all(v >= 0 for row in j["spread"] for v in row)
        assert max(v for row in j["spread"] for v in row) > 0

    def test_ensemble_missing_404(self, client):
        """W18: 运行无 ensemble.nc (未启用 --ensemble) → 404."""
        import web_console.app as wc

        (wc.RUNS_DIR / "test-run" / "ensemble.nc").unlink()
        assert client.get("/api/run/test-run/ensemble").status_code == 404

    def test_citizen_upload_rejects_bad_report(self, client):
        """W12: 非法报告 (越界 abundance / 缺字段) → 422."""
        bad_abundance = {
            "reports": [
                {
                    "t": 0,
                    "lon": 122.0,
                    "lat": 31.0,
                    "abundance": 9,
                    "report_quality": 0.5,
                }
            ]
        }
        r = client.post("/api/run/test-run/citizen-upload", json=bad_abundance)
        assert r.status_code == 422
        missing = {"reports": [{"t": 0, "lon": 122.0}]}
        r2 = client.post("/api/run/test-run/citizen-upload", json=missing)
        assert r2.status_code == 422
        empty = {"reports": []}
        assert (
            client.post("/api/run/test-run/citizen-upload", json=empty).status_code
            == 422
        )


class TestArchiveRun:
    def test_archive_copies_artifacts(self, tmp_path):
        from flotsam_pipeline.run_pipeline import archive_run

        out_dir = tmp_path / "pipeline_output"
        out_dir.mkdir()
        for name in (
            "run_manifest.json",
            "mission_plan.json",
            "recovery_plan.json",
            "distribution_field.nc",
            "evolution.nc",
            "pollution_report.md",
        ):
            (out_dir / name).write_text("x", encoding="utf-8")

        key = archive_run(out_dir, "testregion")
        assert key.startswith("testregion_")
        run_dir = out_dir / "runs" / key
        assert run_dir.is_dir()
        for name in (
            "run_manifest.json",
            "mission_plan.json",
            "recovery_plan.json",
            "distribution_field.nc",
            "evolution.nc",
            "pollution_report.md",
        ):
            assert (run_dir / name).exists()
        # 根目录保留 (latest 兼容布局)
        assert (out_dir / "run_manifest.json").exists()

    def test_archive_skips_missing_files(self, tmp_path):
        from flotsam_pipeline.run_pipeline import archive_run

        out_dir = tmp_path / "pipeline_output"
        out_dir.mkdir()
        (out_dir / "mission_plan.json").write_text("{}", encoding="utf-8")
        key = archive_run(out_dir, "r")
        run_dir = out_dir / "runs" / key
        assert (run_dir / "mission_plan.json").exists()
        assert not (run_dir / "distribution_field.nc").exists()


class TestConsoleRecoveryEndpoint:
    @pytest.fixture()
    def client(self, tmp_path, monkeypatch):
        import web_console.app as wc

        runs_dir = tmp_path / "runs"
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)

        run_dir = runs_dir / "rec-run"
        run_dir.mkdir(parents=True)
        # 最小 recovery_plan.json
        import json

        (run_dir / "recovery_plan.json").write_text(
            json.dumps(
                {
                    "schema": "flotsam.recovery-plan/v1",
                    "region": "回收端点测试",
                    "n_zones": 1,
                    "confirmed_mass_fraction": 0.8,
                    "zones": [
                        {
                            "zone_id": 0,
                            "lon": 122.0,
                            "lat": 31.0,
                            "mass_fraction": 0.8,
                            "confidence": 0.8,
                            "n_cells": 3,
                            "intercept_lon": 122.5,
                            "intercept_lat": 31.0,
                            "drift_km": 20.0,
                            "horizon_h": 24.0,
                        }
                    ],
                    "meta": {},
                }
            ),
            encoding="utf-8",
        )

        from fastapi.testclient import TestClient

        return TestClient(wc.app)

    def test_recovery_endpoint(self, client):
        r = client.get("/api/run/rec-run/recovery")
        assert r.status_code == 200
        d = r.json()
        assert d["schema"] == "flotsam.recovery-plan/v1"
        assert d["n_zones"] == 1

    def test_recovery_missing_404(self, tmp_path, monkeypatch):
        import web_console.app as wc

        runs_dir = tmp_path / "runs"
        (runs_dir / "empty-run").mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)
        from fastapi.testclient import TestClient

        client = TestClient(wc.app)
        assert client.get("/api/run/empty-run/recovery").status_code == 404


class TestConsoleCompare:
    """web_console /api/compare — 同区域两次运行的分布场对比."""

    @pytest.fixture()
    def client(self, tmp_path, monkeypatch):
        import web_console.app as wc

        runs_dir = tmp_path / "runs"
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)

        # 造两个同网格运行 (密度场不同)
        import xarray as xr

        lon = np.linspace(121, 124, 31)
        lat = np.linspace(30, 33, 31)
        for key, peak in (("run-a", (15, 15)), ("run-b", (16, 16))):
            d = runs_dir / key
            d.mkdir(parents=True)
            dens = np.zeros((31, 31))
            dens[peak] = 0.6
            dens[peak[0] + 1, peak[1]] = 0.4
            ds = xr.Dataset(
                {
                    "plastic_density": (["lat", "lon"], dens),
                    "confidence": (["lat", "lon"], np.full((31, 31), 0.8)),
                },
                coords={"lon": lon, "lat": lat},
            )
            ds.to_netcdf(d / "distribution_field.nc")

        from fastapi.testclient import TestClient

        return TestClient(wc.app)

    def test_compare_same_grid(self, client):
        r = client.get("/api/compare", params={"a": "run-a", "b": "run-b"})
        assert r.status_code == 200
        d = r.json()
        assert d["a"] == "run-a" and d["b"] == "run-b"
        assert len(d["diff"]) == 31 and len(d["diff"][0]) == 31
        s = d["stats"]
        # 两个稀疏场平移一格: 重叠极小 → 相关接近 0 (数学上正确, 非 bug).
        # 只断言相关在合法范围 [-1, 1] 内.
        assert -1.0 <= s["correlation"] <= 1.0
        # 再分布质量 ∈ (0, 1]; 完全不重叠的两场恰好 = 1.0 (Σ|Δρ|/2 = 1)
        assert 0 < s["moved_mass_fraction"] <= 1.0
        # 峰值位移 > 0 (峰值格不同)
        assert s["top1_shift_km"] > 0
        # 差值守恒: Σdiff = Σb − Σa = 0 (两场都归一化)
        total_diff = sum(sum(row) for row in d["diff"])
        assert abs(total_diff) < 1e-6

    def test_compare_self_is_zero_diff(self, client):
        r = client.get("/api/compare", params={"a": "run-a", "b": "run-a"})
        assert r.status_code == 200
        d = r.json()
        assert d["stats"]["moved_mass_fraction"] == 0.0
        assert d["stats"]["correlation"] == 1.0
        assert d["stats"]["top1_shift_km"] == 0.0

    def test_compare_grid_mismatch_400(self, client, tmp_path, monkeypatch):
        import web_console.app as wc
        import xarray as xr

        # 造一个不同网格的运行
        d = wc.RUNS_DIR / "run-c"
        d.mkdir(parents=True)
        lon = np.linspace(110, 113, 20)  # 不同网格
        lat = np.linspace(20, 23, 20)
        ds = xr.Dataset(
            {
                "plastic_density": (["lat", "lon"], np.zeros((20, 20))),
                "confidence": (["lat", "lon"], np.zeros((20, 20))),
            },
            coords={"lon": lon, "lat": lat},
        )
        ds.to_netcdf(d / "distribution_field.nc")
        r = client.get("/api/compare", params={"a": "run-a", "b": "run-c"})
        assert r.status_code == 400

    def test_compare_missing_run_404(self, client):
        r = client.get("/api/compare", params={"a": "run-a", "b": "nope"})
        assert r.status_code == 404


class TestConsoleEvolutionEndpoint:
    @pytest.fixture()
    def client(self, tmp_path, monkeypatch):
        import web_console.app as wc
        from flotsam_pipeline.evolution import ProbabilityEvolution, save_evolution_nc

        runs_dir = tmp_path / "runs"
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)

        run_dir = runs_dir / "evo-run"
        run_dir.mkdir(parents=True)
        lon = np.linspace(121, 123, 11)
        lat = np.linspace(30, 32, 11)
        prob = np.zeros((2, 11, 11))
        prob[0, 5, 5] = 1.0
        prob[1, 6, 6] = 1.0
        evo = ProbabilityEvolution(
            lon=lon,
            lat=lat,
            time_h=np.array([6.0, 12.0]),
            prob=prob,
            meta={"duration_h": 12.0, "slice_h": 6.0},
        )
        save_evolution_nc(evo, run_dir / "evolution.nc", region_name="演化端点测试")

        from fastapi.testclient import TestClient

        return TestClient(wc.app)

    def test_evolution_endpoint(self, client):
        r = client.get("/api/run/evo-run/evolution")
        assert r.status_code == 200
        d = r.json()
        assert len(d["lon"]) == 11 and len(d["lat"]) == 11
        assert d["time_h"] == [6.0, 12.0]
        assert len(d["prob"]) == 2
        # 每帧归一化
        for frame in d["prob"]:
            assert abs(sum(sum(row) for row in frame) - 1.0) < 1e-6

    def test_evolution_missing_404(self, tmp_path, monkeypatch):
        import web_console.app as wc

        runs_dir = tmp_path / "runs"
        (runs_dir / "old-run").mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)
        from fastapi.testclient import TestClient

        client = TestClient(wc.app)
        assert client.get("/api/run/old-run/evolution").status_code == 404


class TestReportPdf:
    def test_render_full_run_four_pages(self, tmp_path):
        from pypdf import PdfReader

        from flotsam_pipeline.report_pdf import render_run_pdf

        d = _make_pdf_run_dir(tmp_path)
        out = render_run_pdf(d)
        assert out == d / "report.pdf"
        assert out.exists() and out.stat().st_size > 1000
        reader = PdfReader(out)
        # 摘要 + 分布场 + 演化 + 被动回收 = 4 页
        assert len(reader.pages) == 4
        assert "PDF测试海域" in (reader.metadata.title or "")

    def test_render_without_evolution_three_pages(self, tmp_path):
        from pypdf import PdfReader

        from flotsam_pipeline.report_pdf import render_run_pdf

        d = _make_pdf_run_dir(tmp_path, with_evolution=False)
        out = render_run_pdf(d)
        # 摘要 + 分布场 + 被动回收 = 3 页
        assert len(PdfReader(out).pages) == 3

    def test_render_without_field_two_pages(self, tmp_path):
        from pypdf import PdfReader

        from flotsam_pipeline.report_pdf import render_run_pdf

        d = _make_pdf_run_dir(tmp_path, with_evolution=False, with_field=False)
        out = render_run_pdf(d)
        # 摘要 + 被动回收 = 2 页 (回收页不依赖分布场 NetCDF)
        assert len(PdfReader(out).pages) == 2

    def test_render_without_recovery_zones_three_pages(self, tmp_path):
        """无回收区 (置信不足/旧版运行) → 不渲染回收页."""
        from pypdf import PdfReader

        from flotsam_pipeline.report_pdf import render_run_pdf

        d = _make_pdf_run_dir(tmp_path, with_recovery_zones=False)
        out = render_run_pdf(d)
        # 摘要 + 分布场 + 演化 = 3 页
        assert len(PdfReader(out).pages) == 3

    def test_missing_manifest_raises(self, tmp_path):
        from flotsam_pipeline.report_pdf import render_run_pdf

        d = tmp_path / "empty-run"
        d.mkdir()
        with pytest.raises(FileNotFoundError):
            render_run_pdf(d)


class TestConsolePdfEndpoint:
    def test_pdf_endpoint(self, tmp_path, monkeypatch):
        import web_console.app as wc

        runs_dir = tmp_path / "runs"
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)
        _make_pdf_run_dir(runs_dir)  # 目录名 pdf-run

        from fastapi.testclient import TestClient

        client = TestClient(wc.app)
        r = client.get("/api/run/pdf-run/report.pdf")
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("application/pdf")
        assert r.content[:4] == b"%PDF"
        # 缓存: 第二次请求命中已渲染文件
        assert (runs_dir / "pdf-run" / "report.pdf").exists()
        r2 = client.get("/api/run/pdf-run/report.pdf")
        assert r2.status_code == 200 and r2.content[:4] == b"%PDF"

    def test_pdf_missing_manifest_404(self, tmp_path, monkeypatch):
        import web_console.app as wc

        runs_dir = tmp_path / "runs"
        (runs_dir / "bare-run").mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)
        from fastapi.testclient import TestClient

        client = TestClient(wc.app)
        assert client.get("/api/run/bare-run/report.pdf").status_code == 404


class TestBundledCjkFont:
    def test_font_file_valid_and_covers_report_vocab(self):
        """打包字体是合法 OTF, 且覆盖 report_pdf + regions 的全部 CJK 字符."""
        from fontTools.ttLib import TTFont

        from flotsam_pipeline.report_pdf import BUNDLED_CJK_PATH

        assert BUNDLED_CJK_PATH.exists(), "打包字体文件存在"
        assert (BUNDLED_CJK_PATH.parent / "OFL.txt").exists(), "OFL 许可证随附"
        f = TTFont(BUNDLED_CJK_PATH)
        cmap = f.getBestCmap()

        # 报告字汇 = report_pdf.py + regions.py 中的全部 CJK 字符
        repo = Path(__file__).resolve().parent.parent
        vocab = set()
        for rel in ("flotsam_pipeline/report_pdf.py", "flotsam_pipeline/regions.py"):
            src = (repo / rel).read_text("utf-8")
            vocab.update(ch for ch in src if "\u4e00" <= ch <= "\u9fff")
        assert len(vocab) > 100, f"字汇提取有效 ({len(vocab)} 字)"
        missing = [ch for ch in vocab if ord(ch) not in cmap]
        assert not missing, f"打包字体缺字: {missing[:10]}"

    def test_register_bundled_cjk(self):
        from flotsam_pipeline.report_pdf import _register_bundled_cjk

        family = _register_bundled_cjk()
        assert family == "Noto Sans SC"
        # 注册后 matplotlib 能找到该字体
        from matplotlib import font_manager

        match = font_manager.findfont(font_manager.FontProperties(family=[family]))
        assert "NotoSansSC-Subset" in match

    def test_pdf_renders_cjk_with_bundled_font(self, tmp_path):
        """渲染后 PDF 文本层含中文 (打包字体生效的数值证据)."""
        from pypdf import PdfReader

        from flotsam_pipeline.report_pdf import render_run_pdf

        d = _make_pdf_run_dir(tmp_path)
        out = render_run_pdf(d)
        text = "".join(p.extract_text() or "" for p in PdfReader(out).pages)
        for probe in ("任务摘要", "热点", "被动回收", "PDF测试海域"):
            assert probe in text, f"PDF 文本层缺少中文 {probe!r}"


class TestFontSubsetTool:
    def test_collect_vocab(self):
        from flotsam_pipeline.font_subset import collect_vocab

        vocab = collect_vocab()
        cjk = [ch for ch in vocab if "\u4e00" <= ch <= "\u9fff"]
        assert len(cjk) > 300, f"字汇含 {len(cjk)} CJK 字符"
        # ASCII 可打印字符全在
        assert "A" in vocab and "0" in vocab and " " in vocab
        # 报告文案中的代表字
        for ch in "任务摘要热点被动回收预测演化":
            assert ch in vocab

    def test_check_coverage_bundled_subset_full(self):
        """打包子集覆盖全部字汇 — CI 不变式 (新增中文文案忘了重建会失败)."""
        from flotsam_pipeline.font_subset import check_coverage

        assert check_coverage() == []

    def test_check_cli_exit_code(self):
        from flotsam_pipeline.font_subset import main

        assert main(["--check"]) == 0

    def test_rebuild_roundtrip_from_subset(self, tmp_path):
        """用打包子集自身做源重建 (同字汇) → 仍全覆盖 + vocab.txt 更新."""
        from flotsam_pipeline.font_subset import (
            SUBSET_PATH,
            check_coverage,
            rebuild_subset,
        )

        out = tmp_path / "re-subset.otf"
        vocab_out = tmp_path / "vocab.txt"
        result = rebuild_subset(SUBSET_PATH, out, vocab_path=vocab_out)
        assert result == out and out.exists()
        assert check_coverage(out) == []
        # vocab.txt 存在: 头部含字数统计, 正文为单字 (排序, 非词组)
        text = vocab_out.read_text("utf-8")
        assert "CJK vocab" in text.splitlines()[0]
        for ch in "任务报告":
            assert ch in text

    def test_rebuild_missing_source_raises(self, tmp_path):
        from flotsam_pipeline.font_subset import rebuild_subset

        with pytest.raises(FileNotFoundError):
            rebuild_subset(tmp_path / "nope.otf")


class TestConsoleBriefingEndpoint:
    """GET /api/run/{key}/briefing — 控制台按需渲染飞行简报."""

    @pytest.fixture()
    def client(self, tmp_path, monkeypatch):
        import web_console.app as wc

        runs_dir = tmp_path / "runs"
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)

        run_dir = runs_dir / "test-run"
        run_dir.mkdir(parents=True)
        pf = make_prob_field()
        spec = DroneSpec(n_drones=2, range_km=150.0, base_lon=121.8, base_lat=31.3)
        plan = plan_mission(pf, spec, t_start=START_S, top_k=8)
        plan_to_json(plan, run_dir / "mission_plan.json", region_name="简报测试海域")

        from fastapi.testclient import TestClient

        return TestClient(wc.app)

    def test_briefing_renders_markdown(self, client):
        r = client.get("/api/run/test-run/briefing")
        assert r.status_code == 200
        assert "text/markdown" in r.headers["content-type"]
        assert "# 飞行简报 — 简报测试海域" in r.text
        assert "| # | 纬度 | 经度 | 预计到达 (UTC) |" in r.text

    def test_briefing_without_prior_uses_online_replay(self, client):
        r = client.get("/api/run/test-run/briefing")
        assert r.status_code == 200
        assert "--prior" not in r.text

    def test_briefing_with_prior_uses_offline_replay(self, client, tmp_path):
        """运行归档了 prior.nc → 回放命令自动带 --prior."""
        (tmp_path / "runs" / "test-run" / "prior.nc").write_bytes(b"stub")
        r = client.get("/api/run/test-run/briefing")
        assert r.status_code == 200
        assert "--prior" in r.text
        assert "prior.nc" in r.text

    def test_briefing_missing_plan_404(self, client, tmp_path):
        (tmp_path / "runs" / "no-plan").mkdir()
        r = client.get("/api/run/no-plan/briefing")
        assert r.status_code == 404


class TestConsoleUploadEndpoint:
    """POST /api/run/{key}/upload + GET upload-template — 模式 3 Web 上传."""

    @pytest.fixture()
    def client(self, tmp_path, monkeypatch):
        import web_console.app as wc

        runs_dir = tmp_path / "runs"
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)

        run_dir = runs_dir / "test-run"
        run_dir.mkdir(parents=True)
        pf = make_prob_field()
        spec = DroneSpec(n_drones=1, range_km=120.0, base_lon=121.5, base_lat=30.5)
        plan = plan_mission(pf, spec, t_start=START_S, top_k=4)
        plan_to_json(plan, run_dir / "mission_plan.json", region_name="上传测试海域")
        # run_manifest.json (区域名来源)
        (run_dir / "run_manifest.json").write_text(
            json.dumps({"region": {"key": "test", "name": "上传测试海域"}}),
            encoding="utf-8",
        )

        from fastapi.testclient import TestClient

        return TestClient(wc.app)

    def _payload(self, observations):
        return {
            "schema": "flotsam.observations/v1",
            "observations": observations,
        }

    def test_template_prefills_region_and_plan_ref(self, client):
        r = client.get("/api/run/test-run/upload-template")
        assert r.status_code == 200
        t = r.json()
        assert t["schema"] == "flotsam.observations/v1"
        assert t["region"] == "上传测试海域"
        assert t["mission_plan_ref"] == "mission_plan.json"
        assert t["observations"] == []

    def test_upload_valid_archives_and_returns_replay_cmd(self, client, tmp_path):
        obs = _sample_observations()
        r = client.post(
            "/api/run/test-run/upload",
            json=self._payload(
                [
                    {
                        "t": o.t,
                        "lon": o.lon,
                        "lat": o.lat,
                        "count": o.count,
                        "confidence": o.confidence,
                    }
                    for o in obs
                ]
            ),
        )
        assert r.status_code == 201 or r.status_code == 200
        data = r.json()
        assert data["ok"] is True
        assert data["n_observations"] == 3
        assert data["total_count"] == sum(o.count for o in obs)
        # 归档文件存在且可回读
        saved = tmp_path / "runs" / "test-run" / "uploaded_obs.json"
        assert saved.exists()
        from flotsam_pipeline.observation_io import observations_from_json

        back = observations_from_json(saved)
        assert len(back) == 3
        # 回放命令含区域键与归档路径 (无 prior → 不带 --prior)
        assert "--region test" in data["replay_command"]
        assert "uploaded_obs.json" in data["replay_command"]
        assert "--prior" not in data["replay_command"]

    def test_upload_with_prior_includes_prior_flag(self, client, tmp_path):
        (tmp_path / "runs" / "test-run" / "prior.nc").write_bytes(b"stub")
        r = client.post(
            "/api/run/test-run/upload",
            json=self._payload(
                [{"t": 1.0, "lon": 122.0, "lat": 31.0, "count": 1, "confidence": 0.5}]
            ),
        )
        assert r.status_code == 200
        assert "--prior" in r.json()["replay_command"]
        assert "prior.nc" in r.json()["replay_command"]

    def test_upload_invalid_observations_422(self, client):
        r = client.post(
            "/api/run/test-run/upload",
            json=self._payload(
                [{"t": 1.0, "lon": 122.0, "lat": 95.0, "count": 1, "confidence": 0.5}]
            ),
        )
        assert r.status_code == 422
        assert "校验失败" in r.json()["detail"]

    def test_upload_bad_schema_422(self, client):
        r = client.post(
            "/api/run/test-run/upload",
            json={"schema": "other/v9", "observations": []},
        )
        assert r.status_code == 422

    def test_upload_malformed_json_422(self, client):
        r = client.post(
            "/api/run/test-run/upload",
            content=b"{not json",
            headers={"Content-Type": "application/json"},
        )
        assert r.status_code == 422

    def test_upload_empty_batch_legal(self, client, tmp_path):
        """空观测批次 (无发现飞行) 合法归档."""
        r = client.post("/api/run/test-run/upload", json=self._payload([]))
        assert r.status_code == 200
        assert r.json()["n_observations"] == 0
        assert (tmp_path / "runs" / "test-run" / "uploaded_obs.json").exists()

    def test_upload_latest_rejected_409(self, client, tmp_path):
        """latest 伪运行无法归档 (旧布局无 runs 目录)."""
        (tmp_path / "distribution_field.nc").write_bytes(b"stub")
        r = client.post("/api/run/latest/upload", json=self._payload([]))
        assert r.status_code == 409

    def test_upload_unknown_run_404(self, client):
        r = client.post("/api/run/nope/upload", json=self._payload([]))
        assert r.status_code == 404


class TestConsoleReplayEndpoint:
    """POST /api/run/{key}/replay + GET /api/replay-status — 浏览器回放闭环.

    用假 Popen 替代真实子进程 (测试不跑管线); 任务状态走真实轮询逻辑.
    """

    class FakeProc:
        def __init__(self):
            self.pid = 99999
            self.rc = None  # None = 仍在运行

        def poll(self):
            return self.rc

    @pytest.fixture()
    def client(self, tmp_path, monkeypatch):
        import web_console.app as wc

        runs_dir = tmp_path / "runs"
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)
        monkeypatch.setattr(wc, "_JOB", None)

        # 假 Popen: 捕获命令, 不真正启动子进程
        fake = self.FakeProc()
        captured = {}

        class FakeSubprocess:
            STDOUT = -1  # app.py 用 subprocess.STDOUT 合并 stderr

            @staticmethod
            def Popen(cmd, **kwargs):
                captured["cmd"] = cmd
                captured["kwargs"] = kwargs
                return fake

        monkeypatch.setattr(wc, "subprocess", FakeSubprocess)

        run_dir = runs_dir / "yangtze_20260817T000000Z"
        run_dir.mkdir(parents=True)
        (run_dir / "run_manifest.json").write_text(
            json.dumps({"region": {"key": "yangtze", "name": "长江口"}}),
            encoding="utf-8",
        )

        from fastapi.testclient import TestClient

        client = TestClient(wc.app)
        client._fake = fake
        client._captured = captured
        client._run_dir = run_dir
        client._wc = wc
        return client

    def test_replay_requires_uploaded_obs(self, client):
        r = client.post("/api/run/yangtze_20260817T000000Z/replay")
        assert r.status_code == 404
        assert "尚无归档观测" in r.json()["detail"]

    def test_replay_requires_prior(self, client):
        (client._run_dir / "uploaded_obs.json").write_text("{}", encoding="utf-8")
        r = client.post("/api/run/yangtze_20260817T000000Z/replay")
        assert r.status_code == 409
        assert "prior.nc" in r.json()["detail"]

    def test_replay_starts_job_and_polls_running(self, client):
        (client._run_dir / "uploaded_obs.json").write_text("{}", encoding="utf-8")
        (client._run_dir / "prior.nc").write_bytes(b"stub")

        r = client.post("/api/run/yangtze_20260817T000000Z/replay")
        assert r.status_code == 200
        data = r.json()
        assert data["status"] == "running"
        assert data["region"] == "yangtze"
        # 子进程命令: 离线回放 (region + prior + observations)
        cmd = client._captured["cmd"]
        assert "--prior" in cmd and "--observations" in cmd
        assert "yangtze" in cmd

        st = client.get("/api/replay-status").json()
        assert st["status"] == "running"
        assert st["region"] == "yangtze"

    def test_replay_single_task_lock(self, client):
        (client._run_dir / "uploaded_obs.json").write_text("{}", encoding="utf-8")
        (client._run_dir / "prior.nc").write_bytes(b"stub")
        assert (
            client.post("/api/run/yangtze_20260817T000000Z/replay").status_code == 200
        )
        # 进行中再次触发 → 409
        r = client.post("/api/run/yangtze_20260817T000000Z/replay")
        assert r.status_code == 409
        assert "进行中" in r.json()["detail"]

    def test_replay_done_reports_new_run_key(self, client):
        (client._run_dir / "uploaded_obs.json").write_text("{}", encoding="utf-8")
        (client._run_dir / "prior.nc").write_bytes(b"stub")
        assert (
            client.post("/api/run/yangtze_20260817T000000Z/replay").status_code == 200
        )

        # 模拟回放完成: 子进程退出码 0 + 新运行目录出现
        client._fake.rc = 0
        new_run = client._wc.RUNS_DIR / "yangtze_20260817T060000Z"
        new_run.mkdir(parents=True)

        st = client.get("/api/replay-status").json()
        assert st["status"] == "done"
        assert st["run_key"] == "yangtze_20260817T060000Z"
        assert st["exit_code"] == 0

        # 完成后可再次启动新回放
        client._fake.rc = None
        assert (
            client.post("/api/run/yangtze_20260817T000000Z/replay").status_code == 200
        )

    def test_replay_failed_reports_exit_code(self, client):
        (client._run_dir / "uploaded_obs.json").write_text("{}", encoding="utf-8")
        (client._run_dir / "prior.nc").write_bytes(b"stub")
        assert (
            client.post("/api/run/yangtze_20260817T000000Z/replay").status_code == 200
        )
        client._fake.rc = 2
        st = client.get("/api/replay-status").json()
        assert st["status"] == "failed"
        assert "退出码 2" in st["error"]

    def test_replay_status_idle_without_job(self, client):
        st = client.get("/api/replay-status").json()
        assert st["status"] == "idle"

    def test_replay_latest_rejected(self, client, tmp_path):
        (tmp_path / "distribution_field.nc").write_bytes(b"stub")
        r = client.post("/api/run/latest/replay")
        assert r.status_code == 409


class TestConsolePipelineRun:
    """POST /api/pipeline-run + GET /api/job-status — 控制台触发完整管线运行.

    与回放共享单任务槽; 用假 Popen 不真正启动子进程.
    """

    class FakeProc:
        def __init__(self):
            self.pid = 88888
            self.rc = None

        def poll(self):
            return self.rc

    @pytest.fixture()
    def client(self, tmp_path, monkeypatch):
        import web_console.app as wc

        runs_dir = tmp_path / "runs"
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)
        monkeypatch.setattr(wc, "_JOB", None)

        fake = self.FakeProc()
        captured = {}

        class FakeSubprocess:
            STDOUT = -1

            @staticmethod
            def Popen(cmd, **kwargs):
                captured["cmd"] = cmd
                captured["kwargs"] = kwargs
                return fake

        monkeypatch.setattr(wc, "subprocess", FakeSubprocess)

        from fastapi.testclient import TestClient

        client = TestClient(wc.app)
        client._fake = fake
        client._captured = captured
        client._wc = wc
        return client

    def test_pipeline_run_defaults(self, client):
        r = client.post("/api/pipeline-run", json={})
        assert r.status_code == 200
        data = r.json()
        assert data["kind"] == "pipeline"
        assert data["region"] == "yangtze"
        assert data["params"] == {"duration": 48.0, "drones": 2, "rounds": 5}
        cmd = client._captured["cmd"]
        assert "--region" in cmd and "yangtze" in cmd
        assert "--duration" in cmd and "48.0" in cmd

    def test_pipeline_run_custom_params(self, client):
        r = client.post(
            "/api/pipeline-run",
            json={"region": "pearl", "duration": 24, "drones": 3, "rounds": 2},
        )
        assert r.status_code == 200
        assert r.json()["region"] == "pearl"
        cmd = client._captured["cmd"]
        assert "pearl" in cmd and "24.0" in cmd and "3" in cmd and "2" in cmd

    def test_pipeline_run_unknown_region_422(self, client):
        r = client.post("/api/pipeline-run", json={"region": "atlantis"})
        assert r.status_code == 422
        assert "atlantis" in r.json()["detail"]

    def test_pipeline_run_bad_params_422(self, client):
        assert (
            client.post("/api/pipeline-run", json={"duration": 999}).status_code == 422
        )
        assert client.post("/api/pipeline-run", json={"drones": 0}).status_code == 422
        assert client.post("/api/pipeline-run", json={"rounds": "x"}).status_code == 422
        assert (
            client.post("/api/pipeline-run", json={"duration": True}).status_code == 422
        )

    def test_pipeline_run_single_slot_lock_with_replay(self, client, tmp_path):
        """管线运行与回放共享单任务槽: 进行中再触发 → 409."""
        assert client.post("/api/pipeline-run", json={}).status_code == 200
        r = client.post("/api/pipeline-run", json={})
        assert r.status_code == 409
        assert "进行中" in r.json()["detail"]

    def test_job_status_reports_kind_and_run_key(self, client):
        assert client.post("/api/pipeline-run", json={}).status_code == 200
        st = client.get("/api/job-status").json()
        assert st["status"] == "running" and st["kind"] == "pipeline"

        client._fake.rc = 0
        new_run = client._wc.RUNS_DIR / "yangtze_20260817T070000Z"
        new_run.mkdir(parents=True)
        st = client.get("/api/job-status").json()
        assert st["status"] == "done"
        assert st["run_key"] == "yangtze_20260817T070000Z"
        assert st["kind"] == "pipeline"

    def test_job_status_idle_without_job(self, client):
        assert client.get("/api/job-status").json()["status"] == "idle"

    def test_replay_status_compat_still_works(self, client):
        """旧 /api/replay-status 端点兼容 (共用任务槽)."""
        assert client.get("/api/replay-status").json()["status"] == "idle"


class TestConsoleDecisionTraceEndpoint:
    """GET /api/run/{key}/decision-trace — 决策轨迹 REST 出口."""

    def test_decision_trace_endpoint(self, tmp_path, monkeypatch):
        import web_console.app as wc
        from flotsam_pipeline.decision_trace import (
            DecisionTrace,
            RoundTrace,
            trace_to_json,
        )

        runs_dir = tmp_path / "runs"
        run_dir = runs_dir / "trace-run"
        run_dir.mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)

        tr = DecisionTrace(
            rounds=[
                RoundTrace(
                    round=0,
                    n_sorties=1,
                    distance_km=50.0,
                    n_observations=3,
                    n_detected=2,
                    mass_covered=0.5,
                    converged=True,
                )
            ],
            termination="converged",
        )
        trace_to_json(tr, run_dir / "decision_trace.json", region_name="测试")

        from fastapi.testclient import TestClient

        client = TestClient(wc.app)
        r = client.get("/api/run/trace-run/decision-trace")
        assert r.status_code == 200
        body = r.json()
        assert body["schema"] == "flotsam.decision-trace/v1"
        assert body["termination"] == "converged"
        assert body["rounds"][0]["n_sorties"] == 1

    def test_decision_trace_missing_404(self, tmp_path, monkeypatch):
        import web_console.app as wc

        runs_dir = tmp_path / "runs"
        (runs_dir / "old-run").mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)
        from fastapi.testclient import TestClient

        client = TestClient(wc.app)
        assert client.get("/api/run/old-run/decision-trace").status_code == 404


class TestConsoleSeasonalFateEndpoint:
    """G5: GET /api/run/{key}/seasonal-fate — 季节归趋控制台数据源."""

    def _make_run(self, tmp_path, monkeypatch, key="sf-run"):
        """fixture: 归档 currents.nc + run_manifest.json 的运行目录."""
        import web_console.app as wc
        from flotsam_pipeline.hycom_currents import save_current_field_nc

        runs_dir = tmp_path / "runs"
        run_dir = runs_dir / key
        run_dir.mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)

        # 东海岸流场 (lon>123 陆地) → 季节风下有搁浅差异
        lon = np.linspace(120, 125, 51)
        lat = np.linspace(29, 34, 51)
        U = np.full((len(lat), len(lon)), 0.03)
        V = np.zeros_like(U)
        land = lon > 123.0
        U[:, land] = np.nan
        V[:, land] = np.nan
        times = pd.date_range("2000-01-01", periods=3, freq="D").values
        ds = xr.Dataset(
            {
                "U": (["lat", "lon", "time"], np.repeat(U[:, :, None], 3, axis=2)),
                "V": (["lat", "lon", "time"], np.repeat(V[:, :, None], 3, axis=2)),
            },
            coords={"lon": lon, "lat": lat, "time": times},
        )
        save_current_field_nc(
            CurrentField2D(ds), run_dir / "currents.nc", region_name="测试海域"
        )
        manifest = {
            "schema": "flotsam.run-manifest/v1",
            "region": {
                "key": "test",
                "name": "测试海域",
                "bbox": [120.0, 125.0, 29.0, 34.0],
            },
            "sources": [
                {
                    "label": "测试源",
                    "lon": 122.0,
                    "lat": 31.5,
                    "strength": 1.0,
                    "n_particles": 1200,
                }
            ],
        }
        (run_dir / "run_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False), "utf-8"
        )
        return wc

    def test_seasonal_fate_endpoint_200(self, tmp_path, monkeypatch):
        """200: 四季搁浅份额 + 通量守恒 + 诚实边界齐全."""
        from fastapi.testclient import TestClient

        wc = self._make_run(tmp_path, monkeypatch)
        client = TestClient(wc.app)
        r = client.get(
            "/api/run/sf-run/seasonal-fate",
            params={"months": "1,7", "horizon_days": 30},
        )
        assert r.status_code == 200
        body = r.json()
        assert set(body["monthly_beached"]) == {"1", "7"}
        assert "winter" in body["season_beached"]
        assert "summer" in body["season_beached"]
        assert 0.0 <= body["annual_beached"] <= 1.0
        assert body["seasonality_index"] >= 0.0
        assert body["peak_month"] in (1, 7)
        bf = body["beaching_flux"]
        assert bf["conserved"] is True
        assert set(bf["annual"]) == {"north", "south"}
        assert bf["total_beached"] >= 0
        assert "first-harmonic" in body["meta"]["honest_boundary"]
        assert body["meta"]["months"] == [1, 7]

    def test_seasonal_fate_missing_currents_404(self, tmp_path, monkeypatch):
        """无 currents.nc (旧版运行) → 404."""
        import web_console.app as wc
        from fastapi.testclient import TestClient

        runs_dir = tmp_path / "runs"
        (runs_dir / "old-run").mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)
        client = TestClient(wc.app)
        assert client.get("/api/run/old-run/seasonal-fate").status_code == 404

    def test_seasonal_fate_bad_params_422(self, tmp_path, monkeypatch):
        """非法 months / horizon_days → 422."""
        from fastapi.testclient import TestClient

        wc = self._make_run(tmp_path, monkeypatch)
        client = TestClient(wc.app)
        r = client.get("/api/run/sf-run/seasonal-fate", params={"months": "abc"})
        assert r.status_code == 422
        r = client.get("/api/run/sf-run/seasonal-fate", params={"months": "0,13"})
        assert r.status_code == 422
        r = client.get("/api/run/sf-run/seasonal-fate", params={"horizon_days": 3})
        assert r.status_code == 422
        r = client.get("/api/run/sf-run/seasonal-fate", params={"horizon_days": 200})
        assert r.status_code == 422

    def test_seasonal_fate_directional(self, tmp_path, monkeypatch):
        """方向性: 东海岸场, 夏季向岸风 → 夏季搁浅份额 > 冬季."""
        from fastapi.testclient import TestClient

        wc = self._make_run(tmp_path, monkeypatch)
        client = TestClient(wc.app)
        r = client.get(
            "/api/run/sf-run/seasonal-fate",
            params={"months": "1,7", "horizon_days": 30},
        )
        body = r.json()
        assert body["season_beached"]["summer"] > body["season_beached"]["winter"]


class TestConsoleMultiyearFateEndpoint:
    """K2: GET /api/run/{key}/multiyear-fate — 多年归趋气候态控制台数据源."""

    def _make_run(self, tmp_path, monkeypatch, key="my-run"):
        import web_console.app as wc
        from flotsam_pipeline.hycom_currents import save_current_field_nc

        runs_dir = tmp_path / "runs"
        run_dir = runs_dir / key
        run_dir.mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)

        lon = np.linspace(120, 125, 51)
        lat = np.linspace(29, 34, 51)
        U = np.full((len(lat), len(lon)), 0.03)
        V = np.zeros_like(U)
        land = lon > 123.0
        U[:, land] = np.nan
        V[:, land] = np.nan
        times = pd.date_range("2000-01-01", periods=3, freq="D").values
        ds = xr.Dataset(
            {
                "U": (["lat", "lon", "time"], np.repeat(U[:, :, None], 3, axis=2)),
                "V": (["lat", "lon", "time"], np.repeat(V[:, :, None], 3, axis=2)),
            },
            coords={"lon": lon, "lat": lat, "time": times},
        )
        save_current_field_nc(
            CurrentField2D(ds), run_dir / "currents.nc", region_name="测试海域"
        )
        manifest = {
            "schema": "flotsam.run-manifest/v1",
            "region": {
                "key": "test",
                "name": "测试海域",
                "bbox": [120.0, 125.0, 29.0, 34.0],
            },
            "sources": [
                {
                    "label": "测试源",
                    "lon": 122.0,
                    "lat": 31.5,
                    "strength": 1.0,
                    "n_particles": 1200,
                }
            ],
        }
        (run_dir / "run_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False), "utf-8"
        )
        return wc

    def test_multiyear_fate_endpoint_200(self, tmp_path, monkeypatch):
        """200: 气候态均值/SEM/分位/逐年值/诚实边界齐全."""
        from fastapi.testclient import TestClient

        wc = self._make_run(tmp_path, monkeypatch)
        client = TestClient(wc.app)
        r = client.get(
            "/api/run/my-run/multiyear-fate",
            params={"n_years": 3, "eps": 0.5, "months": "1,7", "horizon_days": 30},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["n_years"] == 3
        assert 0.0 <= body["climatology_mean"] <= 1.0
        assert body["sem"] >= 0.0
        assert body["interannual_cv"] >= 0.0
        assert len(body["annual_values"]) == 3
        assert set(body["quantiles"]) == {"0.05", "0.50", "0.95"}
        lo, hi = body["interval"]
        assert lo <= hi
        assert "pseudo-random" in body["meta"]["honest_boundary"]
        assert body["meta"]["eps"] == 0.5

    def test_multiyear_fate_missing_currents_404(self, tmp_path, monkeypatch):
        import web_console.app as wc
        from fastapi.testclient import TestClient

        runs_dir = tmp_path / "runs"
        (runs_dir / "old-run").mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)
        client = TestClient(wc.app)
        assert client.get("/api/run/old-run/multiyear-fate").status_code == 404

    def test_multiyear_fate_bad_params_422(self, tmp_path, monkeypatch):
        """非法 n_years / eps / months / horizon_days → 422."""
        from fastapi.testclient import TestClient

        wc = self._make_run(tmp_path, monkeypatch)
        client = TestClient(wc.app)
        assert (
            client.get(
                "/api/run/my-run/multiyear-fate", params={"n_years": 0}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/my-run/multiyear-fate", params={"n_years": 200}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/my-run/multiyear-fate", params={"eps": 1.5}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/my-run/multiyear-fate", params={"eps": -0.1}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/my-run/multiyear-fate", params={"months": "abc"}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/my-run/multiyear-fate", params={"horizon_days": 3}
            ).status_code
            == 422
        )

    def test_multiyear_fate_zero_eps_matches_seasonal(self, tmp_path, monkeypatch):
        """退化: eps=0 多年 → 逐年搁浅份额彼此一致 (同年循环重复)."""
        from fastapi.testclient import TestClient

        wc = self._make_run(tmp_path, monkeypatch)
        client = TestClient(wc.app)
        r = client.get(
            "/api/run/my-run/multiyear-fate",
            params={"n_years": 2, "eps": 0.0, "months": "1", "horizon_days": 30},
        )
        body = r.json()
        vals = list(body["annual_values"].values())
        assert body["interannual_cv"] == pytest.approx(0.0, abs=1e-9)
        assert vals[0] == pytest.approx(vals[1], abs=1e-9)


class TestConsoleMultiyearEnsembleEndpoint:
    """O1: GET /api/run/{key}/multiyear-ensemble — 多年集合方差分解数据源."""

    def _make_run(self, tmp_path, monkeypatch, key="me-run"):
        import web_console.app as wc
        from flotsam_pipeline.hycom_currents import save_current_field_nc

        runs_dir = tmp_path / "runs"
        run_dir = runs_dir / key
        run_dir.mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)

        lon = np.linspace(120, 125, 51)
        lat = np.linspace(29, 34, 51)
        U = np.full((len(lat), len(lon)), 0.03)
        V = np.zeros_like(U)
        land = lon > 123.0
        U[:, land] = np.nan
        V[:, land] = np.nan
        times = pd.date_range("2000-01-01", periods=3, freq="D").values
        ds = xr.Dataset(
            {
                "U": (["lat", "lon", "time"], np.repeat(U[:, :, None], 3, axis=2)),
                "V": (["lat", "lon", "time"], np.repeat(V[:, :, None], 3, axis=2)),
            },
            coords={"lon": lon, "lat": lat, "time": times},
        )
        save_current_field_nc(
            CurrentField2D(ds), run_dir / "currents.nc", region_name="测试海域"
        )
        manifest = {
            "schema": "flotsam.run-manifest/v1",
            "region": {
                "key": "test",
                "name": "测试海域",
                "bbox": [120.0, 125.0, 29.0, 34.0],
            },
            "sources": [
                {
                    "label": "测试源",
                    "lon": 122.0,
                    "lat": 31.5,
                    "strength": 1.0,
                    "n_particles": 1200,
                }
            ],
        }
        (run_dir / "run_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False), "utf-8"
        )
        return wc

    def test_multiyear_ensemble_endpoint_200(self, tmp_path, monkeypatch):
        """200: 方差分解 + 逐年成员中位/区间 + 诚实边界齐全."""
        from fastapi.testclient import TestClient

        wc = self._make_run(tmp_path, monkeypatch)
        client = TestClient(wc.app)
        r = client.get(
            "/api/run/me-run/multiyear-ensemble",
            params={
                "n_years": 2,
                "eps": 0.4,
                "n_members": 2,
                "months": "1",
                "horizon_days": 20,
            },
        )
        assert r.status_code == 200
        body = r.json()
        assert body["n_years"] == 2
        assert body["n_members"] == 2
        assert 0.0 <= body["variance_ratio"] <= 1.0
        assert body["interannual_var"] >= 0.0
        assert body["param_var"] >= 0.0
        assert len(body["annual_median"]) == 2
        for y, q in body["annual_q"].items():
            assert q["0.25"] <= q["0.75"]
        assert body["dominant_source"] in ("interannual", "parameter", "none")
        assert "parameter uncertainty" in body["meta"]["honest_boundary"]

    def test_multiyear_ensemble_missing_currents_404(self, tmp_path, monkeypatch):
        import web_console.app as wc
        from fastapi.testclient import TestClient

        runs_dir = tmp_path / "runs"
        (runs_dir / "old-run").mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)
        client = TestClient(wc.app)
        assert client.get("/api/run/old-run/multiyear-ensemble").status_code == 404

    def test_multiyear_ensemble_bad_params_422(self, tmp_path, monkeypatch):
        """非法 n_years / eps / n_members / months / horizon → 422."""
        from fastapi.testclient import TestClient

        wc = self._make_run(tmp_path, monkeypatch)
        client = TestClient(wc.app)
        assert (
            client.get(
                "/api/run/me-run/multiyear-ensemble", params={"n_years": 0}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/me-run/multiyear-ensemble", params={"eps": 1.5}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/me-run/multiyear-ensemble", params={"n_members": 0}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/me-run/multiyear-ensemble", params={"n_members": 100}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/me-run/multiyear-ensemble", params={"months": "abc"}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/me-run/multiyear-ensemble", params={"horizon_days": 3}
            ).status_code
            == 422
        )


class TestConsoleTrendFateEndpoint:
    """Q1: GET /api/run/{key}/trend-fate — 年代际趋势情景控制台数据源."""

    def _make_run(self, tmp_path, monkeypatch, key="tf-run"):
        import web_console.app as wc
        from flotsam_pipeline.hycom_currents import save_current_field_nc

        runs_dir = tmp_path / "runs"
        run_dir = runs_dir / key
        run_dir.mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)

        lon = np.linspace(120, 125, 51)
        lat = np.linspace(29, 34, 51)
        U = np.full((len(lat), len(lon)), 0.03)
        V = np.zeros_like(U)
        land = lon > 123.0
        U[:, land] = np.nan
        V[:, land] = np.nan
        times = pd.date_range("2000-01-01", periods=3, freq="D").values
        ds = xr.Dataset(
            {
                "U": (["lat", "lon", "time"], np.repeat(U[:, :, None], 3, axis=2)),
                "V": (["lat", "lon", "time"], np.repeat(V[:, :, None], 3, axis=2)),
            },
            coords={"lon": lon, "lat": lat, "time": times},
        )
        save_current_field_nc(
            CurrentField2D(ds), run_dir / "currents.nc", region_name="测试海域"
        )
        manifest = {
            "schema": "flotsam.run-manifest/v1",
            "region": {
                "key": "test",
                "name": "测试海域",
                "bbox": [120.0, 125.0, 29.0, 34.0],
            },
            "sources": [
                {
                    "label": "测试源",
                    "lon": 122.0,
                    "lat": 31.5,
                    "strength": 1.0,
                    "n_particles": 1200,
                }
            ],
        }
        (run_dir / "run_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False), "utf-8"
        )
        return wc

    def test_trend_fate_endpoint_200(self, tmp_path, monkeypatch):
        """200: trend_slope + 逐年份额 + 趋势方向 + 诚实边界齐全."""
        from fastapi.testclient import TestClient

        wc = self._make_run(tmp_path, monkeypatch)
        client = TestClient(wc.app)
        r = client.get(
            "/api/run/tf-run/trend-fate",
            params={
                "n_years": 3,
                "eps": 0.3,
                "trend": 0.05,
                "months": "1,7",
                "horizon_days": 30,
            },
        )
        assert r.status_code == 200
        body = r.json()
        assert body["n_years"] == 3
        assert isinstance(body["trend_slope"], float)
        assert body["trend_direction"] in ("worsening", "improving", "flat")
        assert len(body["annual_beached_by_year"]) == 3
        assert 0.0 <= body["interannual_cv"]
        assert "linear" in body["meta"]["honest_boundary"]
        assert body["meta"]["trend"] == 0.05

    def test_trend_fate_missing_currents_404(self, tmp_path, monkeypatch):
        import web_console.app as wc
        from fastapi.testclient import TestClient

        runs_dir = tmp_path / "runs"
        (runs_dir / "old-run").mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)
        client = TestClient(wc.app)
        assert client.get("/api/run/old-run/trend-fate").status_code == 404

    def test_trend_fate_bad_params_422(self, tmp_path, monkeypatch):
        """非法 n_years / eps / trend / months / horizon → 422."""
        from fastapi.testclient import TestClient

        wc = self._make_run(tmp_path, monkeypatch)
        client = TestClient(wc.app)
        assert (
            client.get("/api/run/tf-run/trend-fate", params={"n_years": 0}).status_code
            == 422
        )
        assert (
            client.get("/api/run/tf-run/trend-fate", params={"eps": 1.5}).status_code
            == 422
        )
        assert (
            client.get("/api/run/tf-run/trend-fate", params={"trend": 1.5}).status_code
            == 422
        )
        assert (
            client.get("/api/run/tf-run/trend-fate", params={"trend": -1.5}).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/tf-run/trend-fate", params={"months": "abc"}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/tf-run/trend-fate", params={"horizon_days": 3}
            ).status_code
            == 422
        )


class TestConsoleTrendSlopeMapEndpoint:
    """S1: GET /api/run/{key}/trend-slope-map — 趋势斜率图控制台数据源."""

    def _make_run(self, tmp_path, monkeypatch, key="ts-run"):
        import web_console.app as wc
        from flotsam_pipeline.hycom_currents import save_current_field_nc

        runs_dir = tmp_path / "runs"
        run_dir = runs_dir / key
        run_dir.mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)

        lon = np.linspace(120, 125, 51)
        lat = np.linspace(29, 34, 51)
        U = np.full((len(lat), len(lon)), 0.03)
        V = np.zeros_like(U)
        land = lon > 123.0
        U[:, land] = np.nan
        V[:, land] = np.nan
        times = pd.date_range("2000-01-01", periods=3, freq="D").values
        ds = xr.Dataset(
            {
                "U": (["lat", "lon", "time"], np.repeat(U[:, :, None], 3, axis=2)),
                "V": (["lat", "lon", "time"], np.repeat(V[:, :, None], 3, axis=2)),
            },
            coords={"lon": lon, "lat": lat, "time": times},
        )
        save_current_field_nc(
            CurrentField2D(ds), run_dir / "currents.nc", region_name="测试海域"
        )
        manifest = {
            "schema": "flotsam.run-manifest/v1",
            "region": {
                "key": "test",
                "name": "测试海域",
                "bbox": [120.0, 125.0, 29.0, 34.0],
            },
            "sources": [
                {
                    "label": "测试源",
                    "lon": 122.0,
                    "lat": 31.5,
                    "strength": 1.0,
                    "n_particles": 1200,
                }
            ],
        }
        (run_dir / "run_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False), "utf-8"
        )
        return wc

    def test_trend_slope_map_endpoint_200(self, tmp_path, monkeypatch):
        """200: 斜率图摘要 + 最恶化格 + 诚实边界齐全."""
        from fastapi.testclient import TestClient

        wc = self._make_run(tmp_path, monkeypatch)
        client = TestClient(wc.app)
        r = client.get(
            "/api/run/ts-run/trend-slope-map",
            params={
                "n_years": 3,
                "eps": 0.3,
                "trend": 0.05,
                "months": "1,7",
                "horizon_days": 30,
                "grid_res_deg": 0.5,
            },
        )
        assert r.status_code == 200
        body = r.json()
        assert body["n_worsening"] >= 0
        assert body["n_improving"] >= 0
        assert body["conserved"] is True
        assert "lon" in body and "lat" in body
        # worst_cell 可为 None (无恶化格) 或含 lon/lat/slope
        if body["worst_cell"] is not None:
            assert set(body["worst_cell"]) == {"lon", "lat", "slope"}
            assert body["worst_cell"]["slope"] > 0
        assert "least squares" in body["meta"]["honest_boundary"]
        assert body["meta"]["trend"] == 0.05

    def test_trend_slope_map_missing_currents_404(self, tmp_path, monkeypatch):
        import web_console.app as wc
        from fastapi.testclient import TestClient

        runs_dir = tmp_path / "runs"
        (runs_dir / "old-run").mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)
        client = TestClient(wc.app)
        assert client.get("/api/run/old-run/trend-slope-map").status_code == 404

    def test_trend_slope_map_bad_params_422(self, tmp_path, monkeypatch):
        """非法 n_years / trend / grid_res_deg / months / horizon → 422."""
        from fastapi.testclient import TestClient

        wc = self._make_run(tmp_path, monkeypatch)
        client = TestClient(wc.app)
        assert (
            client.get(
                "/api/run/ts-run/trend-slope-map", params={"n_years": 0}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/ts-run/trend-slope-map", params={"trend": 1.5}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/ts-run/trend-slope-map", params={"grid_res_deg": 0.0}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/ts-run/trend-slope-map", params={"grid_res_deg": 5.0}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/ts-run/trend-slope-map", params={"months": "abc"}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/ts-run/trend-slope-map", params={"horizon_days": 3}
            ).status_code
            == 422
        )


class TestConsoleTrendFluxSlopeEndpoint:
    """U1: GET /api/run/{key}/trend-flux-slope — 趋势岸段通量斜率数据源."""

    def _make_run(self, tmp_path, monkeypatch, key="tfs-run"):
        import web_console.app as wc
        from flotsam_pipeline.hycom_currents import save_current_field_nc

        runs_dir = tmp_path / "runs"
        run_dir = runs_dir / key
        run_dir.mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)

        lon = np.linspace(120, 125, 51)
        lat = np.linspace(29, 34, 51)
        U = np.full((len(lat), len(lon)), 0.03)
        V = np.zeros_like(U)
        land = lon > 123.0
        U[:, land] = np.nan
        V[:, land] = np.nan
        times = pd.date_range("2000-01-01", periods=3, freq="D").values
        ds = xr.Dataset(
            {
                "U": (["lat", "lon", "time"], np.repeat(U[:, :, None], 3, axis=2)),
                "V": (["lat", "lon", "time"], np.repeat(V[:, :, None], 3, axis=2)),
            },
            coords={"lon": lon, "lat": lat, "time": times},
        )
        save_current_field_nc(
            CurrentField2D(ds), run_dir / "currents.nc", region_name="测试海域"
        )
        manifest = {
            "schema": "flotsam.run-manifest/v1",
            "region": {
                "key": "test",
                "name": "测试海域",
                "bbox": [120.0, 125.0, 29.0, 34.0],
            },
            "sources": [
                {
                    "label": "测试源",
                    "lon": 122.0,
                    "lat": 31.5,
                    "strength": 1.0,
                    "n_particles": 1200,
                }
            ],
        }
        (run_dir / "run_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False), "utf-8"
        )
        return wc

    def test_trend_flux_slope_endpoint_200(self, tmp_path, monkeypatch):
        """200: 逐段斜率 + worst_segment + 逐年通量 + 诚实边界齐全."""
        from fastapi.testclient import TestClient

        wc = self._make_run(tmp_path, monkeypatch)
        client = TestClient(wc.app)
        r = client.get(
            "/api/run/tfs-run/trend-flux-slope",
            params={
                "n_years": 3,
                "eps": 0.3,
                "trend": 0.05,
                "months": "1,7",
                "horizon_days": 30,
            },
        )
        assert r.status_code == 200
        body = r.json()
        assert set(body["slope"]) == {"north", "south"}
        assert body["conserved"] is True
        assert "annual_flux_by_year" in body
        for seg in ("north", "south"):
            assert len(body["annual_flux_by_year"][seg]) == 3
        # worst_segment 可为 None (无正斜率) 或 ∈ 岸段
        if body["worst_segment"] is not None:
            assert body["worst_segment"] in ("north", "south")
        assert "least squares" in body["meta"]["honest_boundary"]
        assert body["meta"]["trend"] == 0.05

    def test_trend_flux_slope_missing_currents_404(self, tmp_path, monkeypatch):
        import web_console.app as wc
        from fastapi.testclient import TestClient

        runs_dir = tmp_path / "runs"
        (runs_dir / "old-run").mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)
        client = TestClient(wc.app)
        assert client.get("/api/run/old-run/trend-flux-slope").status_code == 404

    def test_trend_flux_slope_bad_params_422(self, tmp_path, monkeypatch):
        """非法 n_years / eps / trend / months / horizon → 422."""
        from fastapi.testclient import TestClient

        wc = self._make_run(tmp_path, monkeypatch)
        client = TestClient(wc.app)
        assert (
            client.get(
                "/api/run/tfs-run/trend-flux-slope", params={"n_years": 0}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/tfs-run/trend-flux-slope", params={"eps": 1.5}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/tfs-run/trend-flux-slope", params={"trend": 1.5}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/tfs-run/trend-flux-slope", params={"months": "abc"}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/tfs-run/trend-flux-slope", params={"horizon_days": 3}
            ).status_code
            == 422
        )


class TestConsoleTrendBasinSlopeEndpoint:
    """V2: GET /api/run/{key}/trend-basin-slope — 趋势跨盆地输运斜率数据源."""

    def _make_run(self, tmp_path, monkeypatch, key="tbs-run"):
        import web_console.app as wc
        from flotsam_pipeline.hycom_currents import save_current_field_nc

        runs_dir = tmp_path / "runs"
        run_dir = runs_dir / key
        run_dir.mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)

        lon = np.linspace(120, 125, 51)
        lat = np.linspace(29, 34, 51)
        U = np.full((len(lat), len(lon)), 0.03)
        V = np.zeros_like(U)
        land = lon > 123.0
        U[:, land] = np.nan
        V[:, land] = np.nan
        times = pd.date_range("2000-01-01", periods=3, freq="D").values
        ds = xr.Dataset(
            {
                "U": (["lat", "lon", "time"], np.repeat(U[:, :, None], 3, axis=2)),
                "V": (["lat", "lon", "time"], np.repeat(V[:, :, None], 3, axis=2)),
            },
            coords={"lon": lon, "lat": lat, "time": times},
        )
        save_current_field_nc(
            CurrentField2D(ds), run_dir / "currents.nc", region_name="测试海域"
        )
        manifest = {
            "schema": "flotsam.run-manifest/v1",
            "region": {
                "key": "test",
                "name": "测试海域",
                "bbox": [120.0, 125.0, 29.0, 34.0],
            },
            "sources": [
                {
                    "label": "测试源",
                    "lon": 122.0,
                    "lat": 31.5,
                    "strength": 1.0,
                    "n_particles": 1200,
                }
            ],
        }
        (run_dir / "run_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False), "utf-8"
        )
        return wc

    def test_trend_basin_slope_endpoint_200(self, tmp_path, monkeypatch):
        """200: 逐对斜率 + 增强/减弱对 + worst_pair + 主导去向翻转 + 诚实边界."""
        from fastapi.testclient import TestClient

        wc = self._make_run(tmp_path, monkeypatch)
        client = TestClient(wc.app)
        r = client.get(
            "/api/run/tbs-run/trend-basin-slope",
            params={
                "n_years": 3,
                "eps": 0.3,
                "trend": 0.05,
                "months": "1,7",
                "horizon_days": 30,
            },
        )
        assert r.status_code == 200
        body = r.json()
        # 斜率键为 "origin→dest" 字符串 (JSON 安全)
        assert len(body["slope"]) > 0
        assert all("→" in k for k in body["slope"])
        assert body["conserved"] is True
        assert isinstance(body["strengthening_pairs"], list)
        assert isinstance(body["weakening_pairs"], list)
        if body["worst_pair"] is not None:
            assert body["worst_pair"] in body["slope"]
        # 主导去向翻转: 每 origin 有 first/last/shifted
        assert len(body["dominant_dest_shift"]) > 0
        for o, shift in body["dominant_dest_shift"].items():
            assert set(shift) == {"first_year_dest", "last_year_dest", "shifted"}
        assert "least squares" in body["meta"]["honest_boundary"]
        assert body["meta"]["trend"] == 0.05
        assert body["meta"]["basins_quadrants"] == ["nw", "ne", "sw", "se"]

    def test_trend_basin_slope_missing_currents_404(self, tmp_path, monkeypatch):
        import web_console.app as wc
        from fastapi.testclient import TestClient

        runs_dir = tmp_path / "runs"
        (runs_dir / "old-run").mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)
        client = TestClient(wc.app)
        assert client.get("/api/run/old-run/trend-basin-slope").status_code == 404

    def test_trend_basin_slope_bad_params_422(self, tmp_path, monkeypatch):
        from fastapi.testclient import TestClient

        wc = self._make_run(tmp_path, monkeypatch)
        client = TestClient(wc.app)
        assert (
            client.get(
                "/api/run/tbs-run/trend-basin-slope", params={"n_years": 0}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/tbs-run/trend-basin-slope", params={"eps": 1.5}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/tbs-run/trend-basin-slope", params={"trend": 1.5}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/tbs-run/trend-basin-slope", params={"months": "abc"}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/tbs-run/trend-basin-slope", params={"horizon_days": 3}
            ).status_code
            == 422
        )


class TestConsoleReturnPeriodRiskEndpoint:
    """X2: GET /api/run/{key}/return-period-risk — 重现期风险数据源."""

    def _make_run(self, tmp_path, monkeypatch, key="rpr-run"):
        import web_console.app as wc
        from flotsam_pipeline.hycom_currents import save_current_field_nc

        runs_dir = tmp_path / "runs"
        run_dir = runs_dir / key
        run_dir.mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)

        lon = np.linspace(120, 125, 51)
        lat = np.linspace(29, 34, 51)
        U = np.zeros((len(lat), len(lon)))
        V = np.zeros_like(U)
        land = lon > 123.0
        U[:, land] = np.nan
        V[:, land] = np.nan
        times = pd.date_range("2000-01-01", periods=3, freq="D").values
        ds = xr.Dataset(
            {
                "U": (["lat", "lon", "time"], np.repeat(U[:, :, None], 3, axis=2)),
                "V": (["lat", "lon", "time"], np.repeat(V[:, :, None], 3, axis=2)),
            },
            coords={"lon": lon, "lat": lat, "time": times},
        )
        save_current_field_nc(
            CurrentField2D(ds), run_dir / "currents.nc", region_name="测试海域"
        )
        manifest = {
            "schema": "flotsam.run-manifest/v1",
            "region": {
                "key": "test",
                "name": "测试海域",
                "bbox": [120.0, 125.0, 29.0, 34.0],
            },
            "sources": [
                {
                    "label": "测试源",
                    "lon": 122.0,
                    "lat": 31.5,
                    "strength": 1.0,
                    "n_particles": 1200,
                }
            ],
        }
        (run_dir / "run_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False), "utf-8"
        )
        return wc

    def test_return_period_risk_endpoint_200(self, tmp_path, monkeypatch):
        """200: 重现期水平 + 外推标记 + 超越概率 + 诚实边界齐全."""
        from fastapi.testclient import TestClient

        wc = self._make_run(tmp_path, monkeypatch)
        client = TestClient(wc.app)
        r = client.get(
            "/api/run/rpr-run/return-period-risk",
            params={
                "n_years": 5,
                "eps": 0.5,
                "months": "1",
                "horizon_days": 10,
                "return_periods": "2,5,10",
            },
        )
        assert r.status_code == 200
        body = r.json()
        assert set(body["return_levels"]) == {"2", "5", "10"}
        assert set(body["extrapolated"]) == {"2", "5", "10"}
        assert body["extrapolated"]["10"] is True  # T=10 > N=5
        assert body["extrapolated"]["2"] is False
        assert len(body["exceedance_prob_by_year"]) == 5
        assert body["n_years"] == 5
        assert body["worst_year"] is not None
        assert "quantile" in body["meta"]["honest_boundary"]
        # 单调性: 水平随 T 非降
        lv = body["return_levels"]
        assert lv["5"] >= lv["2"]
        assert lv["10"] >= lv["5"]

    def test_return_period_risk_missing_currents_404(self, tmp_path, monkeypatch):
        import web_console.app as wc
        from fastapi.testclient import TestClient

        runs_dir = tmp_path / "runs"
        (runs_dir / "old-run").mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)
        client = TestClient(wc.app)
        assert client.get("/api/run/old-run/return-period-risk").status_code == 404

    def test_return_period_risk_bad_params_422(self, tmp_path, monkeypatch):
        from fastapi.testclient import TestClient

        wc = self._make_run(tmp_path, monkeypatch)
        client = TestClient(wc.app)
        assert (
            client.get(
                "/api/run/rpr-run/return-period-risk", params={"n_years": 0}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/rpr-run/return-period-risk", params={"eps": 1.5}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/rpr-run/return-period-risk", params={"return_periods": "0.5"}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/rpr-run/return-period-risk", params={"return_periods": "abc"}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/rpr-run/return-period-risk", params={"months": "abc"}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/rpr-run/return-period-risk", params={"horizon_days": 3}
            ).status_code
            == 422
        )


class TestConsoleTransportEntropyEndpoint:
    """Y2: GET /api/run/{key}/transport-entropy — 输运路径熵数据源."""

    def _make_run(self, tmp_path, monkeypatch, key="te-run"):
        import web_console.app as wc
        from flotsam_pipeline.hycom_currents import save_current_field_nc

        runs_dir = tmp_path / "runs"
        run_dir = runs_dir / key
        run_dir.mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)

        lon = np.linspace(120, 125, 51)
        lat = np.linspace(29, 34, 51)
        U = np.full((len(lat), len(lon)), 0.03)
        V = np.zeros_like(U)
        land = lon > 123.0
        U[:, land] = np.nan
        V[:, land] = np.nan
        times = pd.date_range("2000-01-01", periods=3, freq="D").values
        ds = xr.Dataset(
            {
                "U": (["lat", "lon", "time"], np.repeat(U[:, :, None], 3, axis=2)),
                "V": (["lat", "lon", "time"], np.repeat(V[:, :, None], 3, axis=2)),
            },
            coords={"lon": lon, "lat": lat, "time": times},
        )
        save_current_field_nc(
            CurrentField2D(ds), run_dir / "currents.nc", region_name="测试海域"
        )
        manifest = {
            "schema": "flotsam.run-manifest/v1",
            "region": {
                "key": "test",
                "name": "测试海域",
                "bbox": [120.0, 125.0, 29.0, 34.0],
            },
            "sources": [
                {
                    "label": "测试源",
                    "lon": 122.0,
                    "lat": 31.5,
                    "strength": 1.0,
                    "n_particles": 1200,
                }
            ],
        }
        (run_dir / "run_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False), "utf-8"
        )
        return wc

    def test_transport_entropy_endpoint_200(self, tmp_path, monkeypatch):
        """200: 逐 origin 熵 + 归一化 + 最可预测/最不可预测 + 诚实边界."""
        from fastapi.testclient import TestClient

        wc = self._make_run(tmp_path, monkeypatch)
        client = TestClient(wc.app)
        r = client.get(
            "/api/run/te-run/transport-entropy",
            params={"months": "1,7", "horizon_days": 10},
        )
        assert r.status_code == 200
        body = r.json()
        assert len(body["entropy_by_origin"]) > 0
        assert set(body["entropy_by_origin"]) == set(body["normalized_by_origin"])
        for o, h in body["entropy_by_origin"].items():
            assert h >= 0
            assert 0.0 <= body["normalized_by_origin"][o] <= 1.0
        assert body["most_predictable_origin"] in body["entropy_by_origin"]
        assert body["least_predictable_origin"] in body["entropy_by_origin"]
        assert body["meta"]["base"] == 2
        assert "Shannon" in body["meta"]["honest_boundary"]

    def test_transport_entropy_missing_currents_404(self, tmp_path, monkeypatch):
        import web_console.app as wc
        from fastapi.testclient import TestClient

        runs_dir = tmp_path / "runs"
        (runs_dir / "old-run").mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)
        client = TestClient(wc.app)
        assert client.get("/api/run/old-run/transport-entropy").status_code == 404

    def test_transport_entropy_bad_params_422(self, tmp_path, monkeypatch):
        from fastapi.testclient import TestClient

        wc = self._make_run(tmp_path, monkeypatch)
        client = TestClient(wc.app)
        assert (
            client.get(
                "/api/run/te-run/transport-entropy", params={"months": "abc"}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/te-run/transport-entropy", params={"months": "13"}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/te-run/transport-entropy", params={"horizon_days": 3}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/te-run/transport-entropy", params={"horizon_days": 200}
            ).status_code
            == 422
        )


class TestConsoleEntropyTrendEndpoint:
    """Z2: GET /api/run/{key}/entropy-trend — 年际熵变率数据源."""

    def _make_run(self, tmp_path, monkeypatch, key="et-run"):
        import web_console.app as wc
        from flotsam_pipeline.hycom_currents import save_current_field_nc

        runs_dir = tmp_path / "runs"
        run_dir = runs_dir / key
        run_dir.mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)

        lon = np.linspace(120, 125, 51)
        lat = np.linspace(29, 34, 51)
        U = np.full((len(lat), len(lon)), 0.03)
        V = np.zeros_like(U)
        land = lon > 123.0
        U[:, land] = np.nan
        V[:, land] = np.nan
        times = pd.date_range("2000-01-01", periods=3, freq="D").values
        ds = xr.Dataset(
            {
                "U": (["lat", "lon", "time"], np.repeat(U[:, :, None], 3, axis=2)),
                "V": (["lat", "lon", "time"], np.repeat(V[:, :, None], 3, axis=2)),
            },
            coords={"lon": lon, "lat": lat, "time": times},
        )
        save_current_field_nc(
            CurrentField2D(ds), run_dir / "currents.nc", region_name="测试海域"
        )
        manifest = {
            "schema": "flotsam.run-manifest/v1",
            "region": {
                "key": "test",
                "name": "测试海域",
                "bbox": [120.0, 125.0, 29.0, 34.0],
            },
            "sources": [
                {
                    "label": "测试源",
                    "lon": 122.0,
                    "lat": 31.5,
                    "strength": 1.0,
                    "n_particles": 1200,
                }
            ],
        }
        (run_dir / "run_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False), "utf-8"
        )
        return wc

    def test_entropy_trend_endpoint_200(self, tmp_path, monkeypatch):
        """200: 逐年熵 + 熵斜率 + most_dispersing + 诚实边界齐全."""
        from fastapi.testclient import TestClient

        wc = self._make_run(tmp_path, monkeypatch)
        client = TestClient(wc.app)
        r = client.get(
            "/api/run/et-run/entropy-trend",
            params={
                "n_years": 3,
                "eps": 0.3,
                "trend": 0.05,
                "months": "1,7",
                "horizon_days": 10,
            },
        )
        assert r.status_code == 200
        body = r.json()
        assert len(body["entropy_by_year"]) == 3
        assert len(body["entropy_slope"]) > 0
        for o, s in body["entropy_slope"].items():
            assert isinstance(s, float)
        if body["most_dispersing_origin"] is not None:
            assert body["most_dispersing_origin"] in body["entropy_slope"]
        assert body["conserved"] is True
        assert body["meta"]["base"] == 2
        assert "least squares" in body["meta"]["honest_boundary"]
        assert body["meta"]["trend"] == 0.05

    def test_entropy_trend_missing_currents_404(self, tmp_path, monkeypatch):
        import web_console.app as wc
        from fastapi.testclient import TestClient

        runs_dir = tmp_path / "runs"
        (runs_dir / "old-run").mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)
        client = TestClient(wc.app)
        assert client.get("/api/run/old-run/entropy-trend").status_code == 404

    def test_entropy_trend_bad_params_422(self, tmp_path, monkeypatch):
        from fastapi.testclient import TestClient

        wc = self._make_run(tmp_path, monkeypatch)
        client = TestClient(wc.app)
        assert (
            client.get(
                "/api/run/et-run/entropy-trend", params={"n_years": 0}
            ).status_code
            == 422
        )
        assert (
            client.get("/api/run/et-run/entropy-trend", params={"eps": 1.5}).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/et-run/entropy-trend", params={"trend": 1.5}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/et-run/entropy-trend", params={"months": "abc"}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/et-run/entropy-trend", params={"horizon_days": 3}
            ).status_code
            == 422
        )


class TestConsoleRecoveryUpload:
    """AF2: 投放实验回收记录上传端点."""

    @pytest.fixture()
    def client(self, tmp_path, monkeypatch):
        import web_console.app as wc

        runs_dir = tmp_path / "runs"
        (runs_dir / "rec-run").mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)

        from fastapi.testclient import TestClient

        return TestClient(wc.app)

    @staticmethod
    def _payload():
        from flotsam_pipeline.recovery_records import SCHEMA

        return {
            "schema": SCHEMA,
            "records": [
                {
                    "object_id": "f0",
                    "particle_class": "film",
                    "release_t": 1000.0,
                    "release_lon": 122.0,
                    "release_lat": 31.0,
                    "recovery_type": "intercepted",
                    "recovery_t": 5000.0,
                    "recovery_lon": 122.5,
                    "recovery_lat": 31.1,
                    "condition": "intact",
                    "mass_g": 12.0,
                },
                {
                    "object_id": "f1",
                    "particle_class": "film",
                    "release_t": 1000.0,
                    "release_lon": 122.0,
                    "release_lat": 31.0,
                    "recovery_type": "lost",
                },
                {
                    "object_id": "m0",
                    "particle_class": "macro",
                    "release_t": 1000.0,
                    "release_lon": 122.0,
                    "release_lat": 31.0,
                    "recovery_type": "beached_collected",
                    "recovery_t": 9000.0,
                    "recovery_lon": 122.9,
                    "recovery_lat": 31.4,
                    "condition": "fouled",
                    "mass_g": 80.0,
                },
            ],
        }

    def test_recovery_template(self, client):
        r = client.get("/api/run/rec-run/recovery-template")
        assert r.status_code == 200
        j = r.json()
        assert j["schema"] == "flotsam.recovery-records/v1"
        assert "recovery_type" in j["meta"]["fields"]

    def test_recovery_upload_archives_and_summarizes(self, client):
        r = client.post("/api/run/rec-run/recovery-upload", json=self._payload())
        assert r.status_code == 200, r.text
        j = r.json()
        assert j["ok"] is True
        assert j["n_records"] == 3
        assert j["n_recovered"] == 2
        assert j["n_lost"] == 1
        assert j["recovery_rate"] == pytest.approx(2 / 3)
        assert j["by_class"]["film"]["rate"] == pytest.approx(0.5)
        assert j["by_class"]["macro"]["rate"] == pytest.approx(1.0)
        # 归档文件存在且可往返 (str=JSON 文本, Path=文件 — AE2 契约)
        from pathlib import Path as _Path

        from flotsam_pipeline.recovery_records import records_from_json

        saved = records_from_json(_Path(j["saved_to"]))
        assert len(saved) == 3

    def test_recovery_upload_bad_schema_422(self, client):
        bad = self._payload()
        bad["schema"] = "bogus/v9"
        assert (
            client.post("/api/run/rec-run/recovery-upload", json=bad).status_code == 422
        )

    def test_recovery_upload_bad_record_422(self, client):
        bad = self._payload()
        bad["records"][0]["recovery_type"] = "teleported"
        r = client.post("/api/run/rec-run/recovery-upload", json=bad)
        assert r.status_code == 422
        assert "回收记录 #0" in r.json()["detail"]

    def test_recovery_upload_latest_409(self, client):
        assert (
            client.post(
                "/api/run/latest/recovery-upload", json=self._payload()
            ).status_code
            == 409
        )

    def test_recovery_upload_unknown_run_404(self, client):
        assert (
            client.post(
                "/api/run/nope/recovery-upload", json=self._payload()
            ).status_code
            == 404
        )


class TestReportPdfFieldRecovery:
    """AF3: PDF 报告回收记录页 (recovery_records.json 存在时)."""

    def test_pdf_with_recovery_records_five_pages(self, tmp_path):
        from pypdf import PdfReader

        from flotsam_pipeline.recovery_records import records_to_json
        from flotsam_pipeline.report_pdf import render_run_pdf

        d = _make_pdf_run_dir(tmp_path)
        from flotsam_pipeline.recovery_records import RecoveryRecord

        recs = [
            RecoveryRecord(
                "f0",
                "film",
                1000.0,
                121.5,
                31.5,
                "intercepted",
                recovery_t=5000.0,
                recovery_lon=122.0,
                recovery_lat=31.6,
                mass_g=12.0,
            ),
            RecoveryRecord(
                "m0",
                "macro",
                1000.0,
                121.5,
                31.5,
                "beached_collected",
                recovery_t=9000.0,
                recovery_lon=122.5,
                recovery_lat=32.0,
                condition="fouled",
                mass_g=80.0,
            ),
        ]
        records_to_json(recs, d / "recovery_records.json")
        out = render_run_pdf(d)
        # 摘要 + 分布场 + 演化 + 被动回收 + 投放回收 = 5 页
        assert len(PdfReader(out).pages) == 5

    def test_pdf_corrupt_recovery_records_skipped(self, tmp_path):
        """损坏的 recovery_records.json → 跳过回收页, 不阻塞报告."""
        from pypdf import PdfReader

        from flotsam_pipeline.report_pdf import render_run_pdf

        d = _make_pdf_run_dir(tmp_path)
        (d / "recovery_records.json").write_text("{not json", encoding="utf-8")
        out = render_run_pdf(d)
        assert len(PdfReader(out).pages) == 4  # 退回标准 4 页


class TestRunIndex:
    """run_index.scan_runs — 两个控制台共用的运行列表扫描 (E-27).

    两份实现原先各写一遍: 遍历 → 读 bundle → 跳过损坏 → 组装 → 按生成时间
    倒序 → 补"最近一次运行"伪条目. 这里钉住共用语义.
    """

    @staticmethod
    def _run(tmp_path, name, payload, filename="run_manifest.json"):
        d = tmp_path / "runs" / name
        d.mkdir(parents=True)
        (d / filename).write_text(json.dumps(payload), encoding="utf-8")
        return d

    def test_newest_first_and_key_breaks_ties(self, tmp_path):
        from web_console.run_index import scan_runs

        self._run(tmp_path, "a_old", {"generated_at": "2026-01-01T00:00:00"})
        self._run(tmp_path, "b_new", {"generated_at": "2026-06-01T00:00:00"})
        self._run(tmp_path, "c_tie", {"generated_at": "2026-01-01T00:00:00"})
        out = scan_runs(
            tmp_path / "runs",
            filename="run_manifest.json",
            describe=lambda m, name: {"generated_at": m.get("generated_at", "")},
        )
        assert [r["key"] for r in out] == ["b_new", "c_tie", "a_old"]
        assert all(r["layout"] == "runs" for r in out)

    def test_corrupt_bundle_is_skipped_not_fatal(self, tmp_path):
        from web_console.run_index import scan_runs

        self._run(tmp_path, "good", {"generated_at": "2026-01-01T00:00:00"})
        bad = tmp_path / "runs" / "bad"
        bad.mkdir(parents=True)
        (bad / "run_manifest.json").write_text("{not json", encoding="utf-8")
        out = scan_runs(
            tmp_path / "runs",
            filename="run_manifest.json",
            describe=lambda m, name: {"generated_at": m.get("generated_at", "")},
        )
        assert [r["key"] for r in out] == ["good"]

    def test_dir_without_bundle_is_not_a_run(self, tmp_path):
        from web_console.run_index import scan_runs

        (tmp_path / "runs" / "empty").mkdir(parents=True)
        assert (
            scan_runs(
                tmp_path / "runs",
                filename="run_manifest.json",
                describe=lambda m, name: {},
            )
            == []
        )

    def test_latest_pseudo_entry_is_appended_last(self, tmp_path):
        from web_console.run_index import scan_runs

        self._run(tmp_path, "r1", {"generated_at": "2026-01-01T00:00:00"})
        out = scan_runs(
            tmp_path / "runs",
            filename="run_manifest.json",
            describe=lambda m, name: {"generated_at": m.get("generated_at", "")},
            latest=lambda: {"key": "latest", "generated_at": "", "layout": "flat"},
        )
        assert [r["key"] for r in out] == ["r1", "latest"]
        assert out[-1]["layout"] == "flat"

    def test_latest_none_means_no_pseudo_entry(self, tmp_path):
        from web_console.run_index import scan_runs

        assert (
            scan_runs(
                tmp_path / "missing",
                filename="run_manifest.json",
                describe=lambda m, name: {},
                latest=lambda: None,
            )
            == []
        )


class TestManifestFallbackFromPlan:
    """早期归档缺 run_manifest.json 时, 清单形状由 Python 兜底 (E-26).

    控制台曾自带一份 JS 版清单形状 (synthesizeManifest) 去补洞 — 等于把
    run-manifest 契约维护在两种语言里. 现在 /manifest 在缺清单但有计划时
    自己产出 (report.manifest_from_plan), 前端只消费 JSON.
    """

    @pytest.fixture()
    def client(self, tmp_path, monkeypatch):
        import web_console.app as wc
        from fastapi.testclient import TestClient

        runs_dir = tmp_path / "runs"
        runs_dir.mkdir()
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)
        return TestClient(wc.app)

    @staticmethod
    def _write_plan(run):
        from flotsam_pipeline.models import MissionPlan, Sortie, Waypoint
        from flotsam_pipeline.plan_io import plan_to_json

        plan = MissionPlan(
            sorties=[
                Sortie(
                    drone_id=0,
                    waypoints=[Waypoint(lon=122.0, lat=31.0, t_arrive=1.7e9)],
                    t_start=1.7e9,
                    t_end=1.7e9 + 600,
                    round=2,
                )
            ],
            wind_windows=[],
            meta={"region": "yangtze", "n_rounds": 2},
        )
        plan_to_json(plan, run / "mission_plan.json")

    def test_manifest_synthesized_when_only_plan_exists(self, client, tmp_path):
        import web_console.app as wc

        run = wc.RUNS_DIR / "legacy-run"
        run.mkdir(parents=True)
        self._write_plan(run)

        r = client.get("/api/run/legacy-run/manifest")
        assert r.status_code == 200
        d = r.json()
        assert d["synthesized"] is True
        assert d["schema"] == "flotsam.run-manifest/v1"
        assert d["summary"]["n_sorties"] == 1
        assert d["summary"]["n_drones"] == 1
        assert d["summary"]["n_rounds"] == 2
        # 没有观测/热点 → None 而非 0 (读方不得当真)
        assert d["summary"]["n_observations"] is None
        assert d["summary"]["coverage_percent"] is None
        assert d["hotspots"] == [] and d["observations"] == []
        assert d["sorties"][0]["round"] == 2

    def test_real_manifest_wins_over_fallback(self, client, tmp_path):
        import json

        import web_console.app as wc

        run = wc.RUNS_DIR / "real-run"
        run.mkdir(parents=True)
        self._write_plan(run)
        manifest = {"schema": "flotsam.run-manifest/v1", "region": {"name": "真清单"}}
        (run / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        d = client.get("/api/run/real-run/manifest").json()
        assert "synthesized" not in d
        assert d["region"]["name"] == "真清单"

    def test_missing_both_artifacts_404(self, client, tmp_path):
        import web_console.app as wc

        (wc.RUNS_DIR / "bare-run").mkdir(parents=True)
        assert client.get("/api/run/bare-run/manifest").status_code == 404
