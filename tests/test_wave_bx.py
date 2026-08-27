"""Wave BX 测试 — BT 证据质量标注接入离线回放 (human-in-the-loop) 路径.

BT 把 evidence_ratio (该区检出率/虚警地板) 接入了孪生与生产**仿真**路径, 但
离线回放 (RFC 0002 模式 3: 真实机组按 mission_plan.json 飞行后上传观测) 路径
当时未接 — 机组上传的观测里同样混有传感器虚警, 残留假区风险对真实机组同样
存在, 却拿不到 BT 的"弱区如实标注"缓解. BX 补上: 离线回放在给定
--replay-false-alarm>0 且加载到归档计划 (--replay-plan, 即机组实飞的航迹) 时,
按归档航迹计算每区巡航努力, 给 recovery_plan.json 附 meta.zone_evidence.

口径说明 (诚实边界): 努力按归档计划航迹 + 默认采样参数 (30s/巡航速度) 计算;
机组传感器真实虚警率由 --replay-false-alarm 提供. 离线同化当前固定按
p_fa=0.05 建模虚警, 与 --replay-false-alarm 的口径对齐预注册为后续.

本测试钉住:
1. --replay-false-alarm>0 且有归档计划 → recovery_plan.json 带 zone_evidence
   (floor=给定值, 至少一区).
2. 默认 (--replay-false-alarm=0) → 无 zone_evidence (逐位不变).
3. --no-replay-plan (无航迹可算努力) → 即使给虚警率也无 zone_evidence.
"""

import json


def _build_fixtures(tmp_path, monkeypatch):
    """造离线回放三件套: prior.nc + 同目录 mission_plan.json + 上传观测 JSON."""
    import numpy as np

    from flotsam_pipeline.hycom_currents import load_current_field
    from flotsam_pipeline.models import MissionPlan, Sortie, Waypoint
    from flotsam_pipeline.observation_io import observations_to_json
    from flotsam_pipeline.models import Observation
    from flotsam_pipeline.plan_io import plan_to_json
    from flotsam_pipeline.probability_field import (
        build_probability_field,
        save_probability_field_nc,
    )
    from flotsam_pipeline.regions import get_region
    from flotsam_pipeline.sample_data import generate_sample_data
    from flotsam_pipeline.wind_climate import climate_wind_u_v

    sample_nc = tmp_path / "sample.nc"
    generate_sample_data(sample_nc, verbose=False)
    monkeypatch.setenv("FLOTSAM_ECCO_NC", str(sample_nc))

    region = get_region("yangtze")
    field, _ = load_current_field(source="ecco", bbox=region.bbox)
    pf = build_probability_field(
        field,
        region.sources,
        duration_h=24.0,
        grid_res_deg=0.1,
        bbox=region.bbox,
        windage=0.02,
        wind_uv_fn=climate_wind_u_v,
    )
    prior_path = tmp_path / "prior.nc"
    save_probability_field_nc(pf, prior_path, region_name=region.name)

    # 先验质量最高格 → 机组"真实"检出落点 (确保同化后能形成确认区)
    amax = np.unravel_index(np.argmax(pf.prob), pf.prob.shape)
    lon0 = float(pf.lon[amax[1]])
    lat0 = float(pf.lat[amax[0]])

    # 归档计划: 单架次一条测绘腿, 横穿检出落点 (供努力计算 + 未检出负证据)
    plan = MissionPlan(
        sorties=[
            Sortie(
                drone_id=0,
                waypoints=[
                    Waypoint(lon=lon0 - 0.3, lat=lat0, t_arrive=0.0),
                    Waypoint(lon=lon0 + 0.3, lat=lat0, t_arrive=3600.0),
                ],
                t_start=0.0,
                t_end=3600.0,
                target_cells=[(int(amax[0]), int(amax[1]))],
                distance_km=55.0,
            )
        ],
        wind_windows=[],
        meta={"round": "fixture"},
    )
    plan_to_json(plan, tmp_path / "mission_plan.json", region_name=region.name)

    # 上传观测: 检出落点处多条检出 (推高后验置信 → 形成回收区)
    obs = [
        Observation(t=float(i * 60), lon=lon0, lat=lat0, count=3, confidence=1.0)
        for i in range(6)
    ]
    obs_path = tmp_path / "obs.json"
    observations_to_json(obs, obs_path, region_name=region.name)
    return prior_path, obs_path


def _run(tmp_path, monkeypatch, capsys, extra_argv):
    import flotsam_pipeline.run_pipeline as rp

    prior_path, obs_path = _build_fixtures(tmp_path, monkeypatch)
    monkeypatch.setattr(rp, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(
        rp.sys,
        "argv",
        [
            "run_pipeline",
            "--region",
            "yangtze",
            "--observations",
            str(obs_path),
            "--prior",
            str(prior_path),
        ]
        + extra_argv,
    )
    rp.main()
    capsys.readouterr()
    rec_path = tmp_path / "pipeline_output" / "recovery_plan.json"
    assert rec_path.exists(), "离线回放应写出 recovery_plan.json"
    return json.loads(rec_path.read_text())


class TestReplayZoneEvidence:
    def test_zone_evidence_when_false_alarm_and_plan(self, tmp_path, monkeypatch, capsys):
        rec = _run(
            tmp_path, monkeypatch, capsys, ["--replay-false-alarm", "0.05"]
        )
        ze = rec.get("meta", {}).get("zone_evidence")
        assert ze is not None, (
            "--replay-false-alarm>0 且有归档计划时, 回放 recovery_plan.json "
            "应带 zone_evidence"
        )
        assert abs(ze["p_false_alarm_floor"] - 0.05) < 1e-12
        assert ze["zones"], "应至少有一个区的证据"

    def test_no_zone_evidence_by_default(self, tmp_path, monkeypatch, capsys):
        rec = _run(tmp_path, monkeypatch, capsys, [])
        assert "zone_evidence" not in rec.get("meta", {}), (
            "默认 --replay-false-alarm=0, 回放 recovery_plan.json 不得带 "
            "zone_evidence (逐位不变)"
        )

    def test_no_zone_evidence_without_plan(self, tmp_path, monkeypatch, capsys):
        rec = _run(
            tmp_path,
            monkeypatch,
            capsys,
            ["--replay-false-alarm", "0.05", "--no-replay-plan"],
        )
        assert "zone_evidence" not in rec.get("meta", {}), (
            "--no-replay-plan 无航迹可算努力, 即使给虚警率也不得带 zone_evidence"
        )
