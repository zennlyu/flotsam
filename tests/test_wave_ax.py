"""Wave AX 测试 — 真实海况虚警稳健性战役的产物可复现性.

真实数据 (HYCOM+ERA5) 虚警注入战役暴露的可复现性缺口: 归档产物
(run_manifest.json / decision_trace.json) 不记录 assimilator / targeter /
sim_false_alarm 配置 — 中断运行的虚警率只能靠"先验固定种子重建真值 +
逐条比对观测流"的指纹法事后还原. AX 把配置记录进产物契约, 并锁定
指纹还原所依赖的仿真确定性.

全离线.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "web_demo"))
sys.path.insert(0, str(REPO_ROOT))

from flotsam_pipeline.drone_simulator import (  # noqa: E402
    DroneSimulator,
    GroundTruthField,
)
from flotsam_pipeline.mission_planner import plan_mission  # noqa: E402
from flotsam_pipeline.models import (  # noqa: E402
    DroneSpec,
    Observation,
    ProbabilityField,
)
from flotsam_pipeline.probability_field import (  # noqa: E402
    build_probability_field,
    save_probability_field_nc,
)

START_S = 1_700_000_000.0  # 任意固定起点 (回放测试用)


def _make_prob_field():
    """手工构造一个小概率场 (不跑粒子)."""
    lon = np.linspace(121, 124, 31)
    lat = np.linspace(30, 33, 31)
    prob = np.zeros((31, 31))
    prob[15, 15] = 0.5
    prob[16, 15] = 0.2
    prob[5, 25] = 0.3
    prob /= prob.sum()
    return ProbabilityField(
        lon=lon, lat=lat, prob=prob, uncertainty=np.zeros_like(prob)
    )


def _run_offline_pipeline(tmp_path, monkeypatch, *extra_args):
    """在 tmp REPO_ROOT 下跑一次全离线闭环 (合成样例流场), 返回产物根."""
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
            "--rounds",
            "1",
            "--drones",
            "1",
            *extra_args,
        ],
    )
    rp.main()
    return tmp_path / "pipeline_output"


# ============================================================
# ① 闭环配置随产物归档 (manifest + decision_trace)
# ============================================================
class TestLoopConfigRecorded:
    """AX-1: 归档运行必须能从产物自证"跑的是什么配置"."""

    def test_full_run_records_default_loop_config(self, tmp_path, monkeypatch):
        """默认生产配置 (bayes+eig, 无注入) 如实记录."""
        root = _run_offline_pipeline(tmp_path, monkeypatch)
        trace = json.loads((root / "decision_trace.json").read_text())
        cfg = trace["meta"]["loop_config"]
        assert cfg == {
            "assimilator": "bayes",
            "targeter": "eig",
            "sim_false_alarm": 0.0,
            "exploration": "source_hypothesis",  # BC: 生产默认启用探索
            "prior_robustness": 0.1,  # BD: ε-污染稳健先验生产默认
            "swath_scale_nondetect": True,  # BE: 幅宽尺度负证据生产默认
            "conserve_kernel_mass": True,  # BE: 检出核证据守恒生产默认
        }
        manifest = json.loads((root / "run_manifest.json").read_text())
        assert manifest["loop_config"] == cfg

    def test_full_run_records_heuristic_false_alarm_config(
        self, tmp_path, monkeypatch
    ):
        """A/B 开关 + 虚警注入率如实记录 (战役复盘的关键三元组)."""
        root = _run_offline_pipeline(
            tmp_path,
            monkeypatch,
            "--assimilator",
            "heuristic",
            "--targeter",
            "heuristic",
            "--sim-false-alarm",
            "0.15",
        )
        trace = json.loads((root / "decision_trace.json").read_text())
        assert trace["meta"]["loop_config"] == {
            "assimilator": "heuristic",
            "targeter": "heuristic",
            "sim_false_alarm": 0.15,
            "exploration": "none",  # BC: 探索仅生产 bayes+eig 臂, A/B 对照保持旧行为
            "prior_robustness": 0.1,  # BD: 键恒在自证; 启发式同化器不消费
            "swath_scale_nondetect": True,  # BE: 键恒在自证; 启发式同化器不消费
            "conserve_kernel_mass": True,  # BE: 键恒在自证; 启发式同化器不消费
        }
        manifest = json.loads((root / "run_manifest.json").read_text())
        assert manifest["loop_config"]["sim_false_alarm"] == 0.15

    def test_offline_replay_records_assimilator_only(
        self, tmp_path, monkeypatch, capsys
    ):
        """回放路径无规划/无仿真: 记录起作用的同化器 (+ AZ 起归档计划开关)."""
        import flotsam_pipeline.run_pipeline as rp
        from flotsam_pipeline.observation_io import observations_to_json

        monkeypatch.setattr(rp, "REPO_ROOT", tmp_path)
        pf = _make_prob_field()
        pf.meta = {"current_source": "ecco", "region": "yangtze", "sources": []}
        prior_path = tmp_path / "prior.nc"
        save_probability_field_nc(pf, prior_path, region_name="长江口")
        obs = [
            Observation(
                t=START_S + 3600,
                lon=122.5,
                lat=31.2,
                count=5,
                confidence=0.9,
                drone_id=0,
            )
        ]
        obs_path = tmp_path / "uploaded.json"
        observations_to_json(obs, obs_path, region_name="长江口")
        monkeypatch.setattr(
            rp.sys,
            "argv",
            [
                "run_pipeline",
                "--region",
                "yangtze",
                "--prior",
                str(prior_path),
                "--observations",
                str(obs_path),
                "--json",
            ],
        )
        rp.main()
        capsys.readouterr()  # 吞掉 stdout
        runs = list((tmp_path / "pipeline_output" / "runs").iterdir())
        assert len(runs) == 1
        manifest = json.loads((runs[0] / "run_manifest.json").read_text())
        # 无同目录归档计划 → replay_plan=False (AZ 契约: 键恒在, 值自证)
        assert manifest["loop_config"] == {
            "assimilator": "bayes",
            "replay_plan": False,
            "prior_robustness": 0.1,  # BD: 同化稳健化系数自证
            "swath_scale_nondetect": True,  # BE: 幅宽尺度负证据自证
            "conserve_kernel_mass": True,  # BE: 检出核证据守恒自证
        }

    def test_manifest_omits_key_when_unset(self, tmp_path):
        """未传 loop_config (旧调用方) → manifest 不出现该键, 契约后向兼容."""
        from flotsam_pipeline.report import generate_report

        pf = _make_prob_field()
        from flotsam_pipeline.models import DistributionField

        dist = DistributionField(
            lon=pf.lon,
            lat=pf.lat,
            density=pf.prob.copy(),
            confidence=np.full_like(pf.prob, 0.5),
        )
        from flotsam_pipeline.models import MissionPlan

        generate_report(
            dist,
            MissionPlan(sorties=[], wind_windows=[]),
            [],
            tmp_path,
            region_name="测试",
        )
        manifest = json.loads((tmp_path / "run_manifest.json").read_text())
        assert "loop_config" not in manifest


# ============================================================
# ② 指纹还原方法论: 仿真确定性锁定
# ============================================================
class TestFalseAlarmFingerprint:
    """AX-2: 给定 prior.nc + 计划 + 固定种子, 观测流可复现且随 p_fa 单调 —
    这是 AX 战役从中断产物里还原 --sim-false-alarm 0.15 的方法论."""

    @staticmethod
    def _stream(tmp_path, monkeypatch, p_false_alarm: float):
        """固定 (先验, 种子) 下的一次观测流."""
        from flotsam_pipeline.hycom_currents import load_current_field
        from flotsam_pipeline.models import ReleaseSource
        from flotsam_pipeline.regions import REGIONS
        from flotsam_pipeline.sample_data import generate_sample_data

        sample_nc = tmp_path / f"sample_{p_false_alarm}.nc"
        if not sample_nc.exists():
            generate_sample_data(sample_nc, verbose=False)
        monkeypatch.setenv("FLOTSAM_ECCO_NC", str(sample_nc))
        field, _ = load_current_field(
            source="ecco", bbox=(121.0, 125.0, 29.5, 33.0)
        )
        src = ReleaseSource(lon=122.3, lat=31.2, n_particles=300, label="长江口")
        pf = build_probability_field(
            field,
            [src],
            duration_h=24,
            grid_res_deg=0.1,
            bbox=(121.0, 125.0, 29.5, 33.0),
        )
        gt = GroundTruthField.from_probability_field(pf, n_particles=2000, seed=7)
        reg = REGIONS["yangtze"]
        spec = DroneSpec(
            n_drones=2,
            range_km=360.0,
            cruise_speed_ms=20.0,
            max_wind_ms=12.0,
            endurance_h=3.0,
            swath_width_m=500.0,
            p_detect=0.75,
            p_false_alarm=p_false_alarm,
            base_lon=reg.base_lon,
            base_lat=reg.base_lat,
        )
        plan = plan_mission(pf, spec, t_start=START_S)
        sim = DroneSimulator(gt, spec, sample_interval_s=30.0, seed=11)
        return sim.execute_plan(plan)

    @staticmethod
    def _key(obs):
        return [
            (round(o.t, 6), round(o.lon, 9), round(o.lat, 9), o.count, o.drone_id)
            for o in obs
        ]

    def test_stream_bit_identical_for_same_config(self, tmp_path, monkeypatch):
        """同配置重放逐位一致 — 指纹还原的前提."""
        a = self._key(self._stream(tmp_path, monkeypatch, 0.15))
        b = self._key(self._stream(tmp_path, monkeypatch, 0.15))
        assert a == b

    def test_stream_identifies_false_alarm_rate(self, tmp_path, monkeypatch):
        """不同 p_fa 产生不同观测流 → 观测流可反推注入率."""
        s0 = self._key(self._stream(tmp_path, monkeypatch, 0.0))
        s15 = self._key(self._stream(tmp_path, monkeypatch, 0.15))
        assert s0 != s15
        assert len(s15) > len(s0), "注入虚警应增加观测条数"
