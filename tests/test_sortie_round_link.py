"""Wave CA4 测试 — sortie 轮次归属 (闭合 CA1 的 sortie_round_link gap).

CA1 诚实边界: mission-plan 契约无 round 字段, 出动边只能挂 run 不猜轮次
(data_gaps["sortie_round_link"]). CA4 用**可选字段**闭合:
- `Sortie.round: int | None = None` (models.py) — 后向兼容 (默认 None =
  旧行为逐位不变);
- `adaptive_loop.run_adaptive_loop` 每轮把 round=r 写入该轮各 sortie;
- `plan_io.plan_to_dict/plan_from_dict` 序列化 round (None 不输出键 —
  与 AX loop_config 的"未配置不出现该键"后向兼容策略一致);
- `entity_graph.load_run` 读到 sortie 带 round → sortie 边挂对应 round
  顶点 (不再挂 run); 无 round (旧产物) → 仍挂 run + gap 如实.

钉住:
- 数据模型: Sortie 默认 round=None (旧构造逐位不变); 带轮次往返.
- 自适应循环: 每轮 sorties 的 round 与轮次一致 (round 1 → 1, ...).
- plan_io: round 字段落盘 + 读回; 无 round 的旧 JSON 读回 None.
- 实体图: 带 round 的 mission_plan → SORTIE_OF round 边 + gap 消失;
  旧 plan (无 round) → 边挂 run + gap 仍在 (不虚构).
- 真实归档 run (旧产物): 行为与 CA3 完全一致 (gap 在, 不破).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

REPO_ROOT = Path(__file__).parent.parent
REAL_RUN_DIR = REPO_ROOT / "pipeline_output" / "runs" / "yangtze_20260825T010429Z"


# ---- 复用 CA1 的最小 run 夹具 (本波只动 mission_plan.json) ----
from tests.test_entity_graph import _write_min_run  # noqa: E402


class TestSortieRoundField:
    def test_default_none_backward_compat(self):
        """旧构造 (不传 round) → None, 逐位不变."""
        from flotsam_pipeline.models import Sortie, Waypoint

        s = Sortie(
            drone_id=0,
            waypoints=[Waypoint(122.0, 31.0, 1.0e9)],
            t_start=1.0e9,
            t_end=1.0e9 + 3600,
        )
        assert s.round is None

    def test_round_field_set(self):
        from flotsam_pipeline.models import Sortie, Waypoint

        s = Sortie(
            drone_id=0,
            waypoints=[Waypoint(122.0, 31.0, 1.0e9)],
            t_start=1.0e9,
            t_end=1.0e9 + 3600,
            round=2,
        )
        assert s.round == 2


class TestPlanIoRound:
    def _plan_with_round(self, r):
        from flotsam_pipeline.models import MissionPlan, Sortie, Waypoint

        return MissionPlan(
            sorties=[
                Sortie(
                    drone_id=0,
                    waypoints=[Waypoint(122.0, 31.0, 1.0e9)],
                    t_start=1.0e9,
                    t_end=1.0e9 + 3600,
                    target_cells=[(1, 2)],
                    distance_km=10.0,
                    round=r,
                ),
            ],
            wind_windows=[],
        )

    def test_round_serialized_and_back(self):
        from flotsam_pipeline.plan_io import plan_from_dict, plan_to_dict

        d = plan_to_dict(self._plan_with_round(3))
        assert d["sorties"][0]["round"] == 3
        back = plan_from_dict(d)
        assert back.sorties[0].round == 3

    def test_none_round_omitted_key(self):
        """round=None → 键不出现 (旧产物逐位不变, AX 同款兼容策略)."""
        from flotsam_pipeline.plan_io import plan_from_dict, plan_to_dict

        d = plan_to_dict(self._plan_with_round(None))
        assert "round" not in d["sorties"][0]
        back = plan_from_dict(d)
        assert back.sorties[0].round is None

    def test_old_json_without_round_reads_none(self):
        """CA1 时代的 mission_plan.json (无 round 键) → 读回 None 不报错."""
        from flotsam_pipeline.plan_io import plan_from_dict

        old = {
            "schema": "flotsam.mission-plan/v1",
            "generated_at": "2026-09-06T00:00:00Z",
            "region": "x",
            "n_sorties": 1,
            "total_distance_km": 10.0,
            "wind_windows": [],
            "sorties": [
                {
                    "drone_id": 0,
                    "t_start": 1.0e9,
                    "t_end": 1.0e9 + 3600,
                    "start_iso": "a",
                    "end_iso": "b",
                    "duration_h": 1.0,
                    "distance_km": 10.0,
                    "target_cells": [[1, 2]],
                    "waypoints": [
                        {
                            "lon": 122.0,
                            "lat": 31.0,
                            "t_arrive": 1.0e9,
                            "t_arrive_iso": "c",
                        }
                    ],
                }
            ],
            "meta": {},
        }
        plan = plan_from_dict(old)
        assert plan.sorties[0].round is None


class TestAdaptiveLoopRoundStamping:
    def test_each_round_sorties_stamped(self):
        """自适应循环: 每轮 sortie.round == 该轮轮次 (仓库标准夹具模式)."""
        from flotsam_pipeline.adaptive_loop import run_adaptive_loop
        from flotsam_pipeline.drone_simulator import DroneSimulator, GroundTruthField
        from flotsam_pipeline.models import DroneSpec, ReleaseSource
        from flotsam_pipeline.probability_field import build_probability_field
        from tests.pipeline_helpers import START_S, make_current_field

        field = make_current_field()
        src = ReleaseSource(lon=122.0, lat=31.0, n_particles=800, label="src")
        pf = build_probability_field(
            field,
            [src],
            duration_h=48.0,
            grid_res_deg=0.2,
            bbox=(121.0, 124.5, 30.0, 33.5),
        )
        spec = DroneSpec(n_drones=2, range_km=150.0, base_lon=121.8, base_lat=31.3)
        gt = GroundTruthField.from_probability_field(pf, n_particles=2000, seed=7)
        sim = DroneSimulator(gt, spec, sample_interval_s=30.0, seed=11)
        result = run_adaptive_loop(
            pf,
            spec,
            executor=sim,
            t_start=START_S,
            max_rounds=2,
            mass_target=0.99,  # 高门槛逼出多轮
        )
        assert result.n_rounds >= 1
        # 逐轮检查: 第 r 轮 plan 的所有 sortie round == r
        for r_idx, plan in enumerate(result.plans, start=1):
            assert plan.sorties, f"round {r_idx} 应有 sortie"
            for s in plan.sorties:
                assert (
                    s.round == r_idx
                ), f"round {r_idx} 的 sortie round={s.round} 应等于 {r_idx}"


class TestEntityGraphRoundEdge:
    def test_sortie_links_round_when_present(self, tmp_path):
        """带 round 的 mission_plan → sortie 边挂 round 顶点, gap 消失."""
        from flotsam_pipeline.entity_graph import EntityGraph

        rundir = _write_min_run(tmp_path / "run1")
        # 给两个 sortie 各打 round: drone 0 → round 1, drone 1 → round 2
        mp = json.loads((rundir / "mission_plan.json").read_text())
        mp["sorties"][0]["round"] = 1
        mp["sorties"][1]["round"] = 2
        (rundir / "mission_plan.json").write_text(json.dumps(mp, ensure_ascii=False))
        g = EntityGraph(tmp_path / "graph.db")
        report = g.load_run(rundir, region_key="yangtze")
        assert report["status"] == "ok"
        assert "sortie_round_link" not in report["data_gaps"]
        # 证据链: 轮次带出其 sorties
        chain = g.zone_evidence_chain(zone_id=0, run_key="run1")
        rounds_by_id = {r["round"]: r for r in chain["rounds"]}
        assert rounds_by_id[1]["n_sorties"] == 1
        assert rounds_by_id[2]["n_sorties"] == 1

    def test_sortie_still_links_run_when_absent(self, tmp_path):
        """旧 plan (无 round) → 边挂 run + gap 如实 (CA1 行为不变).

        验证挂点: sortie→round 边数为 0 (全部 sortie 边指向 run);
        trace 原生 n_sorties 字段不受影响 (decision-trace 本有逐轮统计).
        """
        from flotsam_pipeline.entity_graph import EntityGraph

        rundir = _write_min_run(tmp_path / "run1")
        g = EntityGraph(tmp_path / "graph.db")
        report = g.load_run(rundir, region_key="yangtze")
        assert "sortie_round_link" in report["data_gaps"]
        # 所有 SORTIE_OF 边的 dst 都是 run 顶点 (无 round 挂点)
        run_id = g.vertex_id("run", "run1")
        (n_to_run,) = g._conn.execute(
            "SELECT COUNT(*) FROM edge e JOIN vertex v ON e.dst_id=v.id "
            "WHERE e.kind=? AND v.kind=? AND v.key=?",
            ("SORTIE_OF", "run", "run1"),
        ).fetchone()
        assert n_to_run == 2  # 两个 sortie 都挂 run
        # round 顶点上没有任何 sortie 入边
        (n_to_round,) = g._conn.execute(
            "SELECT COUNT(*) FROM edge e JOIN vertex v ON e.dst_id=v.id "
            "WHERE e.kind=? AND v.kind='round'",
            ("SORTIE_OF",),
        ).fetchone()
        assert n_to_round == 0

    def test_real_archived_run_unchanged(self, tmp_path):
        """真实归档 run (旧产物): 与 CA3 行为一致, gap 在, 不虚构."""
        if not REAL_RUN_DIR.exists():
            pytest.skip("real archived run not present in this checkout")
        from flotsam_pipeline.entity_graph import EntityGraph

        g = EntityGraph(tmp_path / "graph.db")
        report = g.load_run(REAL_RUN_DIR, region_key="yangtze")
        assert report["status"] == "ok"
        assert "sortie_round_link" in report["data_gaps"]
        assert g.count_vertices("sortie") == 6
