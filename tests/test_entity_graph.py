"""Wave CA 测试 — 时空实体图 (污染溯源调查平台的本体层, 最小版).

CA1 交付 `flotsam_pipeline/entity_graph.py`: 把一次运行的现有版本化产物
(mission-plan / decision-trace / recovery-plan / source-attribution /
run-manifest / observations 上传文件) 装载进本地 SQLite, 形成可查询的
"运行 → 轮次 → 出动 → 回收区 / 源归因"证据链图. 这是"环保界 Palantir"
方向的第一层皮: 本体 (Ontology) 统一数据层 — 不改任何现有管线, 产物
缺位时如实留空 (不虚构), 默认关 (不接 run_pipeline, 独立 CLI 使用).

钉住:
- EntityGraph: 建库 → 装载合成 run 夹具 → 顶点/边计数正确, schema 契约
  (flotsam.entity-model/v1) 落盘可读回, 重复装载幂等 (同 run 不重复造顶点).
- 证据链查询: zone → 支撑它的 run/轮次 → 溯源归因 (SOURCE_OF) 的图路径
  逐跳可查 — "这个回收区是怎么来的" 单查询回答.
- 诚实边界: 归档产物缺 observation 明细 / mission-plan 无 round 字段时,
  实体图如实记录 data_gaps, 不虚构观测顶点.
- 真实归档 run 对照: 仓库 pipeline_output/runs/ 的 3 轮收敛运行装载后
  计数与产物一致 (n_rounds/n_sorties/n_zones), 缺位产物 (source_attribution)
  不产生对应顶点.
"""

import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).parent.parent

# 仓库自带的真实归档运行 (3 轮收敛, 6 sortie, 5 回收区) —
# 不依赖网络, 产物随仓库存在; 若未来被清理则跳过该对照.
REAL_RUN_DIR = REPO_ROOT / "pipeline_output" / "runs" / "yangtze_20260825T010429Z"


def _write_min_run(
    outdir: Path,
    *,
    n_rounds: int = 2,
    with_attribution: bool = True,
    with_observations: bool = False,
):
    # with_observations=True 时观测文件写到 run 目录之外 (它模拟的是**上传输入**,
    # 归档布局里观测是 run 的输入而非产物), 由测试显式传路径装载.
    """构造一个最小但契约合法的运行目录 (复用生产 schema)."""
    outdir.mkdir(parents=True, exist_ok=True)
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
                    },
                    {
                        "label": "苏北口",
                        "lon": 121.2,
                        "lat": 32.1,
                        "strength": 0.4,
                        "n_particles": 50,
                    },
                ],
                "summary": {
                    "total_estimated": 100.0,
                    "total_detected": 50,
                    "n_observations": 10,
                    "n_sorties": 2,
                    "n_drones": 2,
                    "total_distance_km": 100.0,
                    "coverage_percent": 50.0,
                    "n_rounds": n_rounds,
                },
            },
            ensure_ascii=False,
        )
    )
    (outdir / "mission_plan.json").write_text(
        json.dumps(
            {
                "schema": "flotsam.mission-plan/v1",
                "generated_at": "2026-09-06T00:00:00+00:00",
                "region": "长江口—杭州湾海域",
                "n_sorties": 2,
                "total_distance_km": 100.0,
                "wind_windows": [],
                "sorties": [
                    {
                        "drone_id": 0,
                        "t_start": 1.0e9,
                        "t_end": 1.0e9 + 3600.0,
                        "start_iso": "2001-09-09T01:46:40Z",
                        "end_iso": "2001-09-09T02:46:40Z",
                        "duration_h": 1.0,
                        "distance_km": 60.0,
                        "target_cells": [{"lon": 122.0, "lat": 31.5}],
                        "waypoints": [
                            {"lon": 121.9, "lat": 31.4},
                            {"lon": 122.0, "lat": 31.5},
                        ],
                    },
                    {
                        "drone_id": 1,
                        "t_start": 1.0e9,
                        "t_end": 1.0e9 + 3600.0,
                        "start_iso": "2001-09-09T01:46:40Z",
                        "end_iso": "2001-09-09T02:46:40Z",
                        "duration_h": 1.0,
                        "distance_km": 40.0,
                        "target_cells": [{"lon": 122.3, "lat": 31.8}],
                        "waypoints": [{"lon": 122.3, "lat": 31.8}],
                    },
                ],
                "meta": {},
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
                        "round": i + 1,
                        "n_sorties": 1,
                        "distance_km": 50.0,
                        "n_observations": 5,
                        "n_detected": 5 * (i + 1),
                        "mass_covered": 0.4 * (i + 1),
                        "converged": i == n_rounds - 1,
                        "plateau": False,
                    }
                    for i in range(n_rounds)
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
                "n_zones": 2,
                "confirmed_mass_fraction": 0.9,
                "zones": [
                    {
                        "zone_id": 0,
                        "lon": 122.0,
                        "lat": 31.5,
                        "mass_fraction": 0.6,
                        "confidence": 0.8,
                        "n_cells": 3,
                        "intercept_lon": 122.1,
                        "intercept_lat": 31.6,
                        "drift_km": 5.0,
                        "horizon_h": 12.0,
                    },
                    {
                        "zone_id": 1,
                        "lon": 122.3,
                        "lat": 31.8,
                        "mass_fraction": 0.3,
                        "confidence": 0.75,
                        "n_cells": 2,
                        "intercept_lon": 122.4,
                        "intercept_lat": 31.9,
                        "drift_km": 6.0,
                        "horizon_h": 12.0,
                    },
                ],
                "meta": {},
            },
            ensure_ascii=False,
        )
    )
    if with_attribution:
        (outdir / "source_attribution.json").write_text(
            json.dumps(
                {
                    "schema": "flotsam.source-attribution/v1",
                    "source_labels": ["长江口", "苏北口"],
                    "fractions": [0.7, 0.2],
                    "unattributed": 0.1,
                    "dominant_source": "长江口",
                    "radius_km": 25.0,
                    "n_backtracked_cells": 5,
                    "duration_h": 24.0,
                },
                ensure_ascii=False,
            )
        )
    if with_observations:
        (outdir.parent / "obs_upload.json").write_text(
            json.dumps(
                {
                    "schema": "flotsam.observations/v1",
                    "uploaded_at": "2026-09-06T00:00:00+00:00",
                    "region": "长江口—杭州湾海域",
                    "mission_plan_ref": "demo",
                    "n_observations": 2,
                    "observations": [
                        {
                            "t": 1.0e9,
                            "t_iso": "2001-09-09T01:46:40Z",
                            "lon": 122.0,
                            "lat": 31.5,
                            "count": 6,
                            "confidence": 0.85,
                            "drone_id": 0,
                        },
                        {
                            "t": 1.0e9 + 60.0,
                            "t_iso": "2001-09-09T01:47:40Z",
                            "lon": 122.3,
                            "lat": 31.8,
                            "count": 3,
                            "confidence": 0.9,
                            "drone_id": 1,
                        },
                    ],
                    "meta": {},
                },
                ensure_ascii=False,
            )
        )
    return outdir


class TestEntityGraphBuild:
    def test_build_loads_synthetic_run(self, tmp_path):
        from flotsam_pipeline.entity_graph import EntityGraph

        rundir = _write_min_run(tmp_path / "run1")
        g = EntityGraph(tmp_path / "graph.db")
        report = g.load_run(rundir, region_key="yangtze")
        assert report["status"] == "ok"
        # 顶点: 1 run + 2 source + 2 round + 2 sortie + 2 zone + 1 attribution
        assert g.count_vertices("run") == 1
        assert g.count_vertices("source") == 2
        assert g.count_vertices("round") == 2
        assert g.count_vertices("sortie") == 2
        assert g.count_vertices("zone") == 2
        assert g.count_vertices("attribution") == 1
        # CA1 夹具的 manifest 无 observations 键 (旧版布局) → 不虚构
        # 观测顶点, 如实记 data_gap. (CA3 修正: manifest 带 observations
        # 的运行 — 如真实归档 run — 观测自动入图, 见 test_observation_source_chain.py)
        assert g.count_vertices("observation") == 0
        assert "observations" in report["data_gaps"]

    def test_reload_same_run_idempotent(self, tmp_path):
        from flotsam_pipeline.entity_graph import EntityGraph

        rundir = _write_min_run(tmp_path / "run1")
        g = EntityGraph(tmp_path / "graph.db")
        g.load_run(rundir, region_key="yangtze")
        g.load_run(rundir, region_key="yangtze")
        assert g.count_vertices("run") == 1
        assert g.count_vertices("zone") == 2

    def test_missing_attribution_no_vertex_no_gap(self, tmp_path):
        from flotsam_pipeline.entity_graph import EntityGraph

        rundir = _write_min_run(tmp_path / "run1", with_attribution=False)
        g = EntityGraph(tmp_path / "graph.db")
        report = g.load_run(rundir, region_key="yangtze")
        assert g.count_vertices("attribution") == 0
        # 溯源产物是可选 flag (--attribute-source) 的产物: 缺位如实记
        # data_gap (该 run 未开溯源), 但不是错误
        assert report["status"] == "ok"
        assert "source_attribution" in report["data_gaps"]

    def test_observations_loaded_when_present(self, tmp_path):
        from flotsam_pipeline.entity_graph import EntityGraph

        rundir = _write_min_run(tmp_path / "run1", with_observations=True)
        g = EntityGraph(tmp_path / "graph.db")
        g.load_run(
            rundir, region_key="yangtze", observations_path=tmp_path / "obs_upload.json"
        )
        assert g.count_vertices("observation") == 2
        # 观测是 run 的输入: OBSERVED_AT 边 → run
        assert g.count_edges("OBSERVED_AT") == 2

    def test_manifest_required_missing_is_error(self, tmp_path):
        from flotsam_pipeline.entity_graph import EntityGraph

        rundir = _write_min_run(tmp_path / "run1")
        (rundir / "run_manifest.json").unlink()
        g = EntityGraph(tmp_path / "graph.db")
        report = g.load_run(rundir, region_key="yangtze")
        assert report["status"] == "error"
        assert g.count_vertices("run") == 0


class TestEntityGraphEdges:
    def _built(self, tmp_path, **kw):
        from flotsam_pipeline.entity_graph import EntityGraph

        rundir = _write_min_run(tmp_path / "run1", **kw)
        g = EntityGraph(tmp_path / "graph.db")
        g.load_run(rundir, region_key="yangtze")
        return g

    def test_edges_exist(self, tmp_path):
        g = self._built(tmp_path)
        # run→source ×2, run→round ×2, round→sortie (无 round 字段 → 挂 run)
        # run→zone ×2, zone→attribution ×1 (溯源证据)
        assert g.count_edges("EMITTED_BY") == 2  # source → run
        assert g.count_edges("ROUND_OF") == 2  # round → run
        assert g.count_edges("SORTIE_OF") == 2  # sortie → run (无 round 归属)
        assert g.count_edges("ZONE_OF") == 2  # zone → run
        assert g.count_edges("ATTRIBUTED_BY") == 1  # attribution → zone 群

    def test_zone_evidence_chain_query(self, tmp_path):
        """回收区 → 哪个 run / 哪些轮次 / 溯源归因 — 单查询回答.

        run_key 不显式给 → 默认取目录名 (与归档布局 <region>_<timestamp>Z 一致).
        """
        g = self._built(tmp_path)
        chain = g.zone_evidence_chain(zone_id=0, run_key="run1")
        assert chain["zone"]["lon"] == pytest.approx(122.0)
        assert chain["run"]["region_name"] == "长江口—杭州湾海域"
        assert [r["round"] for r in chain["rounds"]] == [1, 2]
        assert chain["attribution"]["dominant_source"] == "长江口"
        assert chain["attribution"]["fractions"][0] == pytest.approx(0.7)

    def test_zone_evidence_chain_without_attribution(self, tmp_path):
        g = self._built(tmp_path, with_attribution=False)
        chain = g.zone_evidence_chain(zone_id=0, run_key="run1")
        assert chain["attribution"] is None  # 如实缺位, 不虚构

    def test_zone_evidence_chain_unknown_ids(self, tmp_path):
        g = self._built(tmp_path)
        with pytest.raises(KeyError):
            g.zone_evidence_chain(zone_id=99, run_key="run1")


class TestEntityGraphContract:
    def test_export_and_reload_roundtrip(self, tmp_path):
        from flotsam_pipeline.entity_graph import EntityGraph

        rundir = _write_min_run(tmp_path / "run1")
        g = EntityGraph(tmp_path / "graph.db")
        g.load_run(rundir, region_key="yangtze")
        export = g.export_model()
        assert export["schema"] == "flotsam.entity-model/v1"
        assert export["n_vertices"] >= 9
        assert export["n_edges"] >= 9
        # 契约 JSON 可序列化落盘 + 读回一致
        path = tmp_path / "entity_model.json"
        path.write_text(json.dumps(export, ensure_ascii=False))
        reread = json.loads(path.read_text())
        assert reread["schema"] == "flotsam.entity-model/v1"
        assert reread["n_vertices"] == export["n_vertices"]

    def test_graph_stats(self, tmp_path):
        from flotsam_pipeline.entity_graph import EntityGraph

        rundir = _write_min_run(tmp_path / "run1")
        g = EntityGraph(tmp_path / "graph.db")
        g.load_run(rundir, region_key="yangtze")
        stats = g.stats()
        assert stats["n_runs"] == 1
        assert stats["n_sources"] == 2
        assert stats["n_rounds"] == 2
        assert stats["n_sorties"] == 2
        assert stats["n_zones"] == 2
        assert stats["n_attributions"] == 1


class TestEntityGraphRealRun:
    """真实归档 run 对照 — 产物在仓库内, 无网络依赖."""

    def test_real_archived_run_counts(self, tmp_path):
        if not REAL_RUN_DIR.exists():
            pytest.skip("real archived run not present in this checkout")
        from flotsam_pipeline.entity_graph import EntityGraph

        g = EntityGraph(tmp_path / "graph.db")
        report = g.load_run(REAL_RUN_DIR, region_key="yangtze")
        assert report["status"] == "ok"
        trace = json.loads((REAL_RUN_DIR / "decision_trace.json").read_text())
        plan = json.loads((REAL_RUN_DIR / "mission_plan.json").read_text())
        rec = json.loads((REAL_RUN_DIR / "recovery_plan.json").read_text())
        assert g.count_vertices("round") == trace["n_rounds"] == 3
        assert g.count_vertices("sortie") == plan["n_sorties"] == 6
        assert g.count_vertices("zone") == rec["n_zones"] == 5
        # 该 run 未开 --attribute-source → 无归因顶点, 不虚构
        assert g.count_vertices("attribution") == 0
        assert "source_attribution" in report["data_gaps"]
        # manifest 带 191 条观测明细 → 自动入图 (CA3 修正后的行为)
        manifest = json.loads((REAL_RUN_DIR / "run_manifest.json").read_text())
        assert g.count_vertices("observation") == len(manifest.get("observations", []))

    def test_real_archived_run_chain(self, tmp_path):
        if not REAL_RUN_DIR.exists():
            pytest.skip("real archived run not present in this checkout")
        from flotsam_pipeline.entity_graph import EntityGraph

        g = EntityGraph(tmp_path / "graph.db")
        g.load_run(REAL_RUN_DIR, region_key="yangtze")
        chain = g.zone_evidence_chain(zone_id=0, run_key="yangtze_20260825T010429Z")
        assert chain["attribution"] is None
        assert [r["round"] for r in chain["rounds"]] == [1, 2, 3]
        assert chain["zone"]["mass_fraction"] > 0
