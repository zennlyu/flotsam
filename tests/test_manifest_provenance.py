"""run_manifest 溯源标注 (E-25 回归守卫).

控制台的观测点按轮次/来源着色. 权威来源是 run_manifest 的逐条标注 —
写方 (report._write_manifest) 从 sortie.round 和 entity_graph.observation_source
取事实. 这些测试钉住"写方给事实、读方不猜"这条契约: 一旦标注丢失, 控制台
就只剩按 drone_id 推算的旧回退路径, 而那正是 E-25 记录的漂移来源.
"""

from __future__ import annotations

import json

import numpy as np

from flotsam_pipeline.models import (
    DistributionField,
    MissionPlan,
    Observation,
    Sortie,
    Waypoint,
)
from flotsam_pipeline.report import _write_manifest


def _field(n=3):
    lon = np.linspace(121.0, 123.0, n)
    lat = np.linspace(30.0, 32.0, n)
    density = np.full((n, n), 1.0 / (n * n))
    return DistributionField(
        lon=lon, lat=lat, density=density, confidence=np.zeros((n, n))
    )


def _sortie(drone_id, round_no):
    return Sortie(
        drone_id=drone_id,
        waypoints=[Waypoint(lon=122.0, lat=31.0, t_arrive=1.7e9)],
        t_start=1.7e9,
        t_end=1.7e9 + 600,
        round=round_no,
    )


def _manifest(tmp_path, observations):
    plan = MissionPlan(
        sorties=[_sortie(0, 1), _sortie(1, 1), _sortie(2, 2)],
        wind_windows=[],
        meta={"region": "yangtze", "n_rounds": 2},
    )
    path = tmp_path / "run_manifest.json"
    _write_manifest(
        _field(),
        plan,
        observations,
        hotspots=[],
        coverage=0.0,
        total_estimated=0.0,
        region_name="测试海域",
        sources=None,
        bbox=(121.0, 123.0, 30.0, 32.0),
        path=path,
    )
    return json.loads(path.read_text("utf-8"))


def test_observations_carry_round_and_source(tmp_path):
    obs = [
        Observation(t=1.7e9, lon=122.0, lat=31.0, count=1, confidence=1.0, drone_id=0),
        Observation(t=1.7e9, lon=122.1, lat=31.1, count=1, confidence=1.0, drone_id=2),
        Observation(
            t=1.7e9, lon=122.2, lat=31.2, count=1, confidence=1.0, drone_id=-100
        ),
        Observation(t=1.7e9, lon=122.3, lat=31.3, count=1, confidence=1.0, drone_id=-1),
    ]
    rows = _manifest(tmp_path, obs)["observations"]
    by_id = {r["drone_id"]: r for r in rows}

    # 轮次来自该架次的 sortie.round
    assert by_id[0]["round"] == 1
    assert by_id[2]["round"] == 2
    # 来源类别来自 entity_graph.observation_source (单一权威)
    assert by_id[0]["source"] == "drone"
    assert by_id[-100]["source"] == "satellite"
    assert by_id[-1]["source"] == "unattributed"
    # 未署名的无人机观测没有轮次可标 — 如实 null, 不编造
    assert by_id[-1]["round"] is None


def test_satellite_observation_round_is_null(tmp_path):
    """卫星观测不属于任何架次 (无 sortie), round 必须为 null."""
    obs = [
        Observation(
            t=1.7e9, lon=122.0, lat=31.0, count=1, confidence=1.0, drone_id=-100
        )
    ]
    row = _manifest(tmp_path, obs)["observations"][0]
    assert row["source"] == "satellite"
    assert row["round"] is None


def test_manifest_ships_scored_horizon(tmp_path):
    """已评分时长上限由 Python 单一下发, 控制台不再自带 48 的硬编码 (E-25)."""
    from flotsam_pipeline.external_validation import SCORED_HORIZON_H

    m = _manifest(tmp_path, [])
    assert m["summary"]["scored_horizon_h"] == SCORED_HORIZON_H
    assert SCORED_HORIZON_H == 48.0
