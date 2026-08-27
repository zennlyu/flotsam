"""Wave AZ 测试 — 离线回放恢复归档计划的未检出负证据.

AX 后的假阳性审计暴露回放路径残留面: 离线回放 (机组上传路径) 的贝叶斯
同化不传 plan, 只有检出正更新 — 已巡查无检出的格不被压低, 与在线闭环
语义背离. AZ 自动加载 prior.nc 同目录的归档 mission_plan.json (模式 3
机组实际飞行的计划) 恢复未检出通道; --no-replay-plan 关闭 (机组未按
导出计划飞行时, 避免未实飞航迹被误当"已巡查无检出"). 回放产物经
loop_config.replay_plan 自证.

诚实边界 (沿用 bayes_assimilation): 上传观测无归属航次, 其检出核心对
所有计划保守屏蔽 — 上传虚警本身不被直接证伪, 本波恢复的是航迹上其余
已巡查格的负证据.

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

from flotsam_pipeline.models import (  # noqa: E402
    MissionPlan,
    Observation,
    ProbabilityField,
    Sortie,
    Waypoint,
)
from flotsam_pipeline.observation_io import observations_to_json  # noqa: E402
from flotsam_pipeline.plan_io import plan_from_json, plan_to_json  # noqa: E402
from flotsam_pipeline.probability_field import (  # noqa: E402
    save_probability_field_nc,
)

START_S = 1_700_000_000.0  # 任意固定起点


def _make_prob_field():
    """手工构造一个小概率场 (与 AX 测试同构): 质量在 [15,15]/[16,15]/[5,25]."""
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


def _make_plan():
    """过检出点 (122.5, 31.5) 的南北向单架次航迹 (3 航点)."""
    wps = [
        Waypoint(lon=122.5, lat=31.3, t_arrive=START_S + 600),
        Waypoint(lon=122.5, lat=31.5, t_arrive=START_S + 1200),
        Waypoint(lon=122.5, lat=31.7, t_arrive=START_S + 1800),
    ]
    return MissionPlan(
        sorties=[
            Sortie(
                drone_id=0,
                waypoints=wps,
                t_start=START_S,
                t_end=START_S + 2400,
                distance_km=44.5,
            )
        ],
        wind_windows=[],
    )


def _make_obs():
    """航迹上的一条检出 (t 在航次窗口外 → 无归属, 核心保守屏蔽)."""
    return [
        Observation(
            t=START_S + 3600,
            lon=122.5,
            lat=31.5,
            count=5,
            confidence=0.9,
            drone_id=0,
        )
    ]


def _run_replay(tmp_path, monkeypatch, *extra_args, with_plan=True):
    """在 tmp REPO_ROOT 下跑一次离线回放, 返回归档 run 目录."""
    import flotsam_pipeline.run_pipeline as rp

    tmp_path.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(rp, "REPO_ROOT", tmp_path)
    pf = _make_prob_field()
    pf.meta = {"current_source": "ecco", "region": "yangtze", "sources": []}
    prior_path = tmp_path / "prior.nc"
    save_probability_field_nc(pf, prior_path, region_name="长江口")
    if with_plan:
        plan_to_json(_make_plan(), tmp_path / "mission_plan.json", region_name="长江口")
    obs_path = tmp_path / "uploaded.json"
    observations_to_json(_make_obs(), obs_path, region_name="长江口")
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
            *extra_args,
        ],
    )
    rp.main()
    runs = list((tmp_path / "pipeline_output" / "runs").iterdir())
    assert len(runs) == 1
    return runs[0]


def _load_field(run_dir):
    import xarray as xr

    ds = xr.open_dataset(run_dir / "distribution_field.nc")
    return ds["plastic_density"].values, ds["confidence"].values


# ============================================================
# ① 归档计划加载 → 未检出负证据
# ============================================================
class TestReplayPlanNegativeEvidence:
    def test_surveyed_empty_cells_pushed_down(self, tmp_path, monkeypatch, capsys):
        """有归档计划: 已巡查无检出格后验下降, 质量向检出处集中."""
        run_dir = _run_replay(tmp_path, monkeypatch)
        capsys.readouterr()
        density_plan, conf_plan = _load_field(run_dir)

        run_dir_b = _run_replay(
            tmp_path / "b", monkeypatch, "--no-replay-plan", with_plan=True
        )
        density_noplan, conf_noplan = _load_field(run_dir_b)

        # [16,15]: 先验有质量 (0.2), 在航迹幅宽内, 非检出核心
        # → 未检出负证据压低其密度, 置信度因获得实质更新而升高
        assert density_plan[16, 15] < density_noplan[16, 15]
        assert conf_plan[16, 15] > conf_noplan[16, 15]
        # 检出格 [15,15]: 负证据把别处的质量压下来 → 检出处相对质量更集中
        assert density_plan[15, 15] > density_noplan[15, 15]
        # 远离航迹的先验质量格 [5,25]: 未巡查 → 后验 odds 不变
        # (相对密度因归一化略升, 不应下降)
        assert density_plan[5, 25] >= density_noplan[5, 25]

    def test_plan_roundtrip_is_what_replay_loads(self, tmp_path):
        """前置: 归档计划 JSON 往返后架次/航点完整 (负证据的输入契约)."""
        path = tmp_path / "mission_plan.json"
        plan_to_json(_make_plan(), path, region_name="长江口")
        back = plan_from_json(path)
        assert back.n_sorties == 1
        assert len(back.sorties[0].waypoints) == 3


# ============================================================
# ② 产物自证 (AX loop_config 契约的 AZ 扩展)
# ============================================================
class TestReplayPlanSelfAttestation:
    def test_manifest_records_replay_plan_true(self, tmp_path, monkeypatch, capsys):
        run_dir = _run_replay(tmp_path, monkeypatch)
        capsys.readouterr()
        manifest = json.loads((run_dir / "run_manifest.json").read_text())
        assert manifest["loop_config"] == {
            "assimilator": "bayes",
            "replay_plan": True,
            "prior_robustness": 0.1,  # BD: 同化稳健化系数自证
            "swath_scale_nondetect": True,  # BE: 幅宽尺度负证据自证
            "conserve_kernel_mass": True,  # BE: 检出核证据守恒自证
        }

    def test_manifest_records_replay_plan_false_when_absent(
        self, tmp_path, monkeypatch, capsys
    ):
        run_dir = _run_replay(tmp_path, monkeypatch, with_plan=False)
        capsys.readouterr()
        manifest = json.loads((run_dir / "run_manifest.json").read_text())
        assert manifest["loop_config"] == {
            "assimilator": "bayes",
            "replay_plan": False,
            "prior_robustness": 0.1,  # BD: 同化稳健化系数自证
            "swath_scale_nondetect": True,  # BE: 幅宽尺度负证据自证
            "conserve_kernel_mass": True,  # BE: 检出核证据守恒自证
        }


# ============================================================
# ③ 降级与关闭路径
# ============================================================
class TestReplayPlanDegradation:
    def test_missing_plan_is_detection_only_bit_parity(
        self, tmp_path, monkeypatch, capsys
    ):
        """无同目录计划 → 与显式 plan=None 的贝叶斯同化逐位一致.

        BD 起生产默认 prior_robustness=0.1, BE 起生产默认
        swath_scale_nondetect/conserve_kernel_mass=True, 期望侧须同参方逐位一致.
        """
        from flotsam_pipeline.bayes_assimilation import assimilate_bayesian

        run_dir = _run_replay(tmp_path, monkeypatch, with_plan=False)
        capsys.readouterr()
        density, _ = _load_field(run_dir)

        expected = assimilate_bayesian(
            _make_prob_field(), _make_obs(), plan=None, swath_width_m=500.0,
            prior_robustness=0.1,
            swath_scale_nondetect=True,
            conserve_kernel_mass=True,
        )
        np.testing.assert_allclose(density, expected.density, atol=1e-12)

    def test_corrupt_plan_falls_back_gracefully(
        self, tmp_path, monkeypatch, capsys
    ):
        """归档计划损坏 → 警告 + 退回仅检出更新, 不崩溃."""
        (tmp_path).mkdir(parents=True, exist_ok=True)
        import flotsam_pipeline.run_pipeline as rp

        monkeypatch.setattr(rp, "REPO_ROOT", tmp_path)
        pf = _make_prob_field()
        pf.meta = {"current_source": "ecco", "region": "yangtze", "sources": []}
        prior_path = tmp_path / "prior.nc"
        save_probability_field_nc(pf, prior_path, region_name="长江口")
        (tmp_path / "mission_plan.json").write_text("not a plan json")
        obs_path = tmp_path / "uploaded.json"
        observations_to_json(_make_obs(), obs_path, region_name="长江口")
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
            ],
        )
        rp.main()
        out = capsys.readouterr().out
        assert "归档计划加载失败" in out
        runs = list((tmp_path / "pipeline_output" / "runs").iterdir())
        manifest = json.loads((runs[0] / "run_manifest.json").read_text())
        assert manifest["loop_config"]["replay_plan"] is False

    def test_zero_sortie_plan_treated_as_absent(
        self, tmp_path, monkeypatch, capsys
    ):
        """0 架次计划 (如上次回放的归档) → 等同无计划."""
        import flotsam_pipeline.run_pipeline as rp

        monkeypatch.setattr(rp, "REPO_ROOT", tmp_path)
        pf = _make_prob_field()
        pf.meta = {"current_source": "ecco", "region": "yangtze", "sources": []}
        prior_path = tmp_path / "prior.nc"
        save_probability_field_nc(pf, prior_path, region_name="长江口")
        plan_to_json(
            MissionPlan(sorties=[], wind_windows=[]),
            tmp_path / "mission_plan.json",
            region_name="长江口",
        )
        obs_path = tmp_path / "uploaded.json"
        observations_to_json(_make_obs(), obs_path, region_name="长江口")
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
            ],
        )
        rp.main()
        capsys.readouterr()
        runs = list((tmp_path / "pipeline_output" / "runs").iterdir())
        manifest = json.loads((runs[0] / "run_manifest.json").read_text())
        assert manifest["loop_config"]["replay_plan"] is False

    def test_heuristic_replay_ignores_plan(self, tmp_path, monkeypatch, capsys):
        """启发式无未检出通道: 归档计划存在与否结果一致 (诚实边界)."""
        from flotsam_pipeline.assimilation import assimilate

        run_dir = _run_replay(tmp_path, monkeypatch, "--assimilator", "heuristic")
        capsys.readouterr()
        density, _ = _load_field(run_dir)

        expected = assimilate(
            _make_prob_field(), _make_obs(), alpha=2.0, swath_width_m=500.0
        )
        np.testing.assert_allclose(density, expected.density, atol=1e-12)
