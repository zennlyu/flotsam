"""Wave CA3 测试 — 观测源分类 + 跨源证据链修正 (manifest 已含观测明细).

CA3 的发现: run_manifest.json 的 `observations` 数组**本来就逐条归档**观测
(CA1 误判为缺位, data_gaps["observations"] 是过度保守的误报 — 3 轮真实
归档 run 实际带 191 条观测明细). 本波修正装载器并接入卫星观测源:

1. **修正 CA1**: EntityGraph.load_run 直接装载 manifest["observations"]
   → observation 顶点 (OBSERVED_AT run), data_gaps["observations"] 仅在
   manifest 真无该键/为空时如实记录 (旧 manifest 兼容).
2. **观测源分类** (调查平台的证据溯源必需): 按 drone_id 分流 —
   ≥0 = "drone" (无人机); SATELLITE_SOURCE_ID (-100) = "satellite";
   其他负值 (含默认 −1) = "unattributed". 顶点 data 带 source 字段.
3. **跨源 E2E** (W11 卫星适配器 → 统一观测 → 实体图): 卫星检测
   (satellite_io.SatelliteDetection → detection_to_observation) 与无人机
   观测在同一 manifest 中混合归档 → 装载后图内按源分离, 证据链查询
   (zone_evidence_chain) 顺带返回支撑观测的源构成.

钉住:
- manifest.observations 装载: 真实归档 run → 191 observation 顶点,
  source 全 "drone"; 无 observations 键的旧 manifest → gap 如实.
- 源分类: 卫星 id=-100 → source="satellite"; 未知负值 → "unattributed".
- 跨源: 合成 manifest 混合无人机+卫星观测 → 装载后两者都在, source 各自
  正确; stats 按 source 可数.
- 幂等不破: 重载同 run 观测顶点数不变.
"""

import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).parent.parent
REAL_RUN_DIR = REPO_ROOT / "pipeline_output" / "runs" / "yangtze_20260825T010429Z"


def _write_run_with_observations(
    outdir: Path,
    *,
    drone_obs: int = 2,
    satellite_obs: int = 1,
    n_rounds: int = 1,
):
    """带混合源观测明细的 manifest run 夹具 (复用生产契约字段)."""
    outdir.mkdir(parents=True, exist_ok=True)
    t0 = 1.0e9
    observations = [
        {
            "t": t0 + i * 60.0,
            "lon": 122.0 + 0.01 * i,
            "lat": 31.0 + 0.01 * i,
            "count": 3,
            "confidence": 0.8,
            "drone_id": i % 2,
        }
        for i in range(drone_obs)
    ]
    # 卫星观测: W11 适配器产物 — drone_id = SATELLITE_SOURCE_ID (-100)
    observations += [
        {
            "t": t0 + 3600.0,
            "lon": 122.5,
            "lat": 31.5,
            "count": 12,
            "confidence": 0.72,
            "drone_id": -100,
        }
        for _ in range(satellite_obs)
    ]
    (outdir / "run_manifest.json").write_text(
        json.dumps(
            {
                "schema": "flotsam.run-manifest/v1",
                "generated_at": "2026-09-06T00:00:00+00:00",
                "region": {
                    "key": "yangtze",
                    "name": "长江口—杭州湾海域",
                    "bbox": [121.5, 123.5, 30.5, 32.0],
                },
                "forcing": {
                    "current_source": "hycom",
                    "wind_source": "era5",
                    "stokes_source": "",
                    "river_source": "",
                },
                "sources": [
                    {
                        "label": "长江口",
                        "lon": 121.9,
                        "lat": 31.4,
                        "strength": 0.8,
                        "n_particles": 100,
                    }
                ],
                "summary": {
                    "total_estimated": 100.0,
                    "total_detected": 50,
                    "n_observations": len(observations),
                    "n_sorties": 1,
                    "n_drones": 2,
                    "total_distance_km": 50.0,
                    "coverage_percent": 50.0,
                    "n_rounds": n_rounds,
                },
                "observations": observations,
            },
            ensure_ascii=False,
        )
    )
    (outdir / "decision_trace.json").write_text(
        json.dumps(
            {
                "schema": "flotsam.decision-trace/v1",
                "generated_at": "2026-09-06T00:00:00+00:00",
                "region": "长江口—杭州湾海域",
                "mode": "simulation",
                "n_rounds": n_rounds,
                "termination": "converged",
                "rounds": [
                    {
                        "round": 1,
                        "n_sorties": 1,
                        "distance_km": 50.0,
                        "n_observations": len(observations),
                        "n_detected": 20,
                        "mass_covered": 0.5,
                        "converged": True,
                        "plateau": False,
                    }
                ],
                "meta": {},
            },
            ensure_ascii=False,
        )
    )
    (outdir / "recovery_plan.json").write_text(
        json.dumps(
            {
                "schema": "flotsam.recovery-plan/v1",
                "generated_at": "2026-09-06T00:00:00+00:00",
                "region": "长江口—杭州湾海域",
                "n_zones": 1,
                "confirmed_mass_fraction": 0.9,
                "zones": [
                    {
                        "zone_id": 0,
                        "lon": 122.0,
                        "lat": 31.0,
                        "mass_fraction": 0.6,
                        "confidence": 0.8,
                        "n_cells": 3,
                        "intercept_lon": 122.1,
                        "intercept_lat": 31.1,
                        "drift_km": 5.0,
                        "horizon_h": 12.0,
                    }
                ],
                "meta": {},
            },
            ensure_ascii=False,
        )
    )
    return outdir


class TestManifestObservations:
    def test_real_archived_run_observations_loaded(self, tmp_path):
        """真实归档 run: manifest 的 191 条观测全部入图, source 全 drone."""
        if not REAL_RUN_DIR.exists():
            pytest.skip("real archived run not present in this checkout")
        from flotsam_pipeline.entity_graph import EntityGraph

        g = EntityGraph(tmp_path / "graph.db")
        report = g.load_run(REAL_RUN_DIR, region_key="yangtze")
        assert report["status"] == "ok"
        manifest = json.loads((REAL_RUN_DIR / "run_manifest.json").read_text())
        n_expected = len(manifest.get("observations", []))
        assert n_expected == 191
        assert g.count_vertices("observation") == 191
        # CA1 的 observations gap 不再出现 (观测确实归档了)
        assert "observations" not in report["data_gaps"]
        # 全部来自无人机 (该 run 无卫星观测)
        assert g.count_observations_by_source("drone") == 191
        assert g.count_observations_by_source("satellite") == 0

    def test_legacy_manifest_without_observations_honest_gap(self, tmp_path):
        """旧 manifest 无 observations 键 → gap 如实记录 (不虚构)."""
        from flotsam_pipeline.entity_graph import EntityGraph

        rundir = _write_run_with_observations(tmp_path / "run1")
        m = json.loads((rundir / "run_manifest.json").read_text())
        del m["observations"]
        m["summary"]["n_observations"] = 0
        (rundir / "run_manifest.json").write_text(json.dumps(m, ensure_ascii=False))
        g = EntityGraph(tmp_path / "graph.db")
        report = g.load_run(rundir, region_key="yangtze")
        assert report["status"] == "ok"
        assert g.count_vertices("observation") == 0
        assert "observations" in report["data_gaps"]

    def test_reload_idempotent_with_observations(self, tmp_path):
        from flotsam_pipeline.entity_graph import EntityGraph

        rundir = _write_run_with_observations(tmp_path / "run1")
        g = EntityGraph(tmp_path / "graph.db")
        g.load_run(rundir, region_key="yangtze")
        g.load_run(rundir, region_key="yangtze")
        assert g.count_vertices("observation") == 3  # 2 drone + 1 satellite


class TestObservationSourceClassification:
    def test_mixed_sources_classified(self, tmp_path):
        """混合源: drone (≥0) / satellite (-100) / 未知 (-1) 各自正确."""
        from flotsam_pipeline.entity_graph import EntityGraph

        rundir = _write_run_with_observations(
            tmp_path / "run1", drone_obs=1, satellite_obs=1
        )
        # 加一条未知源观测 (drone_id=-1)
        m = json.loads((rundir / "run_manifest.json").read_text())
        m["observations"].append(
            {
                "t": 1.0e9 + 7200.0,
                "lon": 122.2,
                "lat": 31.2,
                "count": 1,
                "confidence": 0.5,
                "drone_id": -1,
            }
        )
        (rundir / "run_manifest.json").write_text(json.dumps(m, ensure_ascii=False))
        g = EntityGraph(tmp_path / "graph.db")
        g.load_run(rundir, region_key="yangtze")
        assert g.count_observations_by_source("drone") == 1
        assert g.count_observations_by_source("satellite") == 1
        assert g.count_observations_by_source("unattributed") == 1

    def test_satellite_adapter_end_to_end(self, tmp_path):
        """W11 卫星适配器产物 → manifest 观测 → 实体图 source=satellite.

        端到端钉住: SatelliteDetection → detection_to_observation 的
        drone_id 必须在装载后被分类为 satellite (W11 与 CA 图层的接缝).
        """
        from flotsam_pipeline.entity_graph import EntityGraph
        from flotsam_pipeline.satellite_io import (
            SATELLITE_SOURCE_ID,
            SatelliteDetection,
            detection_to_observation,
        )

        det = SatelliteDetection(
            t=1.0e9,
            lon=122.4,
            lat=31.4,
            area_m2=120.0,
            classifier_confidence=0.9,
            cloud_fraction=0.2,
            scene_id="S2A-TEST",
        )
        obs = detection_to_observation(det)
        assert obs.drone_id == SATELLITE_SOURCE_ID  # W11 契约

        rundir = _write_run_with_observations(
            tmp_path / "run1", drone_obs=2, satellite_obs=0
        )
        m = json.loads((rundir / "run_manifest.json").read_text())
        m["observations"].append(
            {
                "t": obs.t,
                "lon": obs.lon,
                "lat": obs.lat,
                "count": obs.count,
                "confidence": obs.confidence,
                "drone_id": obs.drone_id,
            }
        )
        (rundir / "run_manifest.json").write_text(json.dumps(m, ensure_ascii=False))
        g = EntityGraph(tmp_path / "graph.db")
        g.load_run(rundir, region_key="yangtze")
        assert g.count_observations_by_source("satellite") == 1
        assert g.count_observations_by_source("drone") == 2


class TestZoneChainSourceComposition:
    def test_chain_includes_observation_sources(self, tmp_path):
        """证据链返回支撑观测的源构成 — 调查员要知道'证据是谁给的'."""
        from flotsam_pipeline.entity_graph import EntityGraph

        rundir = _write_run_with_observations(
            tmp_path / "run1", drone_obs=2, satellite_obs=1
        )
        g = EntityGraph(tmp_path / "graph.db")
        g.load_run(rundir, region_key="yangtze")
        chain = g.zone_evidence_chain(zone_id=0, run_key="run1")
        comp = chain["observation_sources"]
        assert comp["drone"] == 2
        assert comp["satellite"] == 1
        assert comp["total"] == 3
