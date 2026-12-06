"""CLI 契约: --dry-run / --json / 复现性 / 打包自洽 / 离线回放.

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
    _sample_observations,
    make_current_field,
    make_prob_field,
)


class TestReproducibility:
    """跨进程可复现性 — 概率场不得依赖 PYTHONHASHSEED"""

    def test_probability_field_hash_seed_invariant(self):
        """同一输入在不同 PYTHONHASHSEED 下概率场逐字节一致.

        回归: 曾用内置 hash(src.label) 做 RNG 种子, 受 PYTHONHASHSEED
        影响导致跨运行不可复现 (已改用 hashlib).
        """
        import hashlib
        import os
        import subprocess

        code = (
            "import sys\n"
            "import numpy as np, pandas as pd, xarray as xr\n"
            "from flotsam_pipeline.numpy_advector import CurrentField2D\n"
            "from flotsam_pipeline.models import ReleaseSource\n"
            "from flotsam_pipeline.probability_field import build_probability_field\n"
            "lon=np.linspace(120,125,51); lat=np.linspace(29,34,51)\n"
            "U=np.full((51,51),0.3); V=np.full_like(U,0.1)\n"
            "times=pd.date_range('2000-01-01',periods=5,freq='D').values\n"
            "ds=xr.Dataset({'U':(['lat','lon','time'],np.repeat(U[:,:,None],5,axis=2)),"
            "'V':(['lat','lon','time'],np.repeat(V[:,:,None],5,axis=2))},"
            "coords={'lon':lon,'lat':lat,'time':times})\n"
            "field=CurrentField2D(ds)\n"
            "src=ReleaseSource(lon=122.0,lat=31.0,n_particles=400,label='src')\n"
            "pf=build_probability_field(field,[src],duration_h=24.0,"
            "grid_res_deg=0.2,bbox=(121.0,124.5,30.0,33.5))\n"
            "import hashlib\n"
            "print(hashlib.md5(pf.prob.tobytes()).hexdigest())\n"
        )
        repo_root = Path(__file__).parent.parent
        digests = set()
        for seed in ("0", "18", "29"):
            env = dict(os.environ, PYTHONHASHSEED=seed)
            out = subprocess.run(
                [sys.executable, "-c", code],
                cwd=repo_root,
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
            )
            assert out.returncode == 0, out.stderr
            digests.add(out.stdout.strip())
        assert len(digests) == 1, f"概率场随 PYTHONHASHSEED 变化: {digests}"


class TestReplayPipelineCLI:
    def test_observations_flag_replays_not_simulates(self, tmp_path, monkeypatch):
        """--observations 给定 → 用 ReplayExecutor, 跳过仿真 ground truth.

        同时验证 staging 不变式: 产物写入 .staging/<region>_<pid>/, 根目录
        在 promote (step 7b) 前保持干净 — 中断的运行不会污染根 latest 布局.
        """
        import flotsam_pipeline.run_pipeline as rp

        obs_path = tmp_path / "uploaded.json"
        from flotsam_pipeline.observation_io import observations_to_json

        observations_to_json(_sample_observations(), obs_path, region_name="长江口")

        # 把 REPO_ROOT 指到 tmp_path: staging/根产物都落在 tmp, 不碰真实仓库.
        # (ECCO 流场由 hycom_currents 按自身 __file__ 解析, 不受影响.)
        monkeypatch.setattr(rp, "REPO_ROOT", tmp_path)

        captured = {}

        def fake_run_adaptive_loop(pf, spec, executor, t_start, **kw):
            from flotsam_pipeline.drone_simulator import ReplayExecutor

            captured["executor_type"] = type(executor).__name__
            captured["is_replay"] = isinstance(executor, ReplayExecutor)
            captured["max_rounds"] = kw.get("max_rounds")
            # 返回一个最小结果以让 main 继续
            from flotsam_pipeline.adaptive_loop import AdaptiveSurveyResult
            from flotsam_pipeline.models import DistributionField

            dist = DistributionField(
                lon=pf.lon,
                lat=pf.lat,
                density=pf.prob.copy(),
                confidence=np.full_like(pf.prob, 0.5),
            )
            return AdaptiveSurveyResult(
                dist=dist, plans=[], observations=executor.observations, rounds=[]
            )

        monkeypatch.setattr(rp, "run_adaptive_loop", fake_run_adaptive_loop)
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
                "--observations",
                str(obs_path),
            ],
        )

        # 只验证执行器选择逻辑, 在 fake 里截断后续 (raise 提前退出)
        class _Stop(Exception):
            pass

        def stop_after_capture(*a, **k):
            fake_run_adaptive_loop(*a, **k)
            raise _Stop()

        monkeypatch.setattr(rp, "run_adaptive_loop", stop_after_capture)
        with pytest.raises(_Stop):
            rp.main()
        assert captured["is_replay"] is True
        assert captured["executor_type"] == "ReplayExecutor"
        assert captured["max_rounds"] == 1  # 回放模式强制单轮

        # staging 不变式: evolution.nc 落在 .staging/<region>_<pid>/, 根目录干净
        po = tmp_path / "pipeline_output"
        staging_dirs = list((po / ".staging").glob("yangtze_*"))
        assert staging_dirs, "应有 staging 目录"
        assert (staging_dirs[0] / "evolution.nc").exists()
        # promote (step 7b) 未执行 (_Stop 提前退出) → 根目录无 evolution.nc
        assert not (po / "evolution.nc").exists(), "中断运行不应写根 latest 布局"

    def test_full_run_stages_then_promotes(self, tmp_path, monkeypatch):
        """完整运行: 产物先入 staging, 成功后归档 + 提升根 latest + 清理 staging.

        REPO_ROOT 指向 tmp_path, 全程不碰真实仓库; ECCO 流场由 hycom_currents
        按自身 __file__ 解析 (只读), 不受影响.
        """
        import flotsam_pipeline.run_pipeline as rp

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
                "--rounds",
                "1",
                "--drones",
                "1",
            ],
        )
        rp.main()

        po = tmp_path / "pipeline_output"
        # 根 latest 布局已被提升 (自洽: 全部产物同区域)
        for name in (
            "run_manifest.json",
            "mission_plan.json",
            "recovery_plan.json",
            "decision_trace.json",
            "distribution_field.nc",
            "evolution.nc",
            "pollution_report.md",
        ):
            assert (po / name).exists(), f"根 latest 缺 {name}"
        # 归档存在
        runs = list((po / "runs").glob("yangtze_*"))
        assert runs, "应有归档运行"
        assert (runs[0] / "run_manifest.json").exists()
        # staging 已清理
        staging_left = list((po / ".staging").glob("yangtze_*"))
        assert not staging_left, f"staging 应被清理, 残留: {staging_left}"
        # 根与归档同区域 (自洽性)
        import json as _json

        root_region = _json.loads((po / "run_manifest.json").read_text())["region"][
            "name"
        ]
        arch_region = _json.loads((runs[0] / "run_manifest.json").read_text())[
            "region"
        ]["name"]
        assert root_region == arch_region

    def test_river_forcing_does_not_mutate_shared_region_sources(
        self, tmp_path, monkeypatch
    ):
        """回归: 河流动态输入不得就地改写 get_region 共享的 REGIONS 源对象.

        历史缺陷: main() 里 `sources = region.sources` 拿到的是注册表里同一批
        ReleaseSource 引用; 河流动态分支 `src.release_times = ...` 与
        `src.strength *= mult` 直接改写共享对象, 导致同进程后续运行拿到被缩放的
        源强与被污染的释放时刻 — 生产上 (web 控制台同进程多次运行) 源强被反复
        复利缩放, 测试中孪生先验被改变、探索失明 (bc/bd/be/bf E2E 假阴性).
        修复: main() 对 region.sources 做防御性拷贝后再改写. 本测试钉住该不变式.
        """
        import numpy as np

        import flotsam_pipeline.run_pipeline as rp
        import flotsam_pipeline.river_forcing as rf
        from flotsam_pipeline.regions import get_region

        # 记录共享注册表源的原始状态
        region = get_region("yangtze")
        orig_strength = [s.strength for s in region.sources]
        orig_release = [s.release_times for s in region.sources]
        assert all(rt is None for rt in orig_release), "前置: 注册表源应无释放时刻"

        # 确定性触发河流动态分支 (不依赖网络/缓存): mock 降水为恒定 1 mm/h
        def fake_fetch_precip(lat, lon, t0, t1, cache_dir=None):
            t = np.arange(t0, t1, 3600.0)
            return t, np.full_like(t, 1.0)

        monkeypatch.setattr(rf, "fetch_precipitation", fake_fetch_precip)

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
                "--rounds",
                "1",
                "--drones",
                "1",
            ],
        )
        rp.main()

        # 不变式: 共享注册表源强与释放时刻均未被改写
        region_after = get_region("yangtze")
        assert [
            s.strength for s in region_after.sources
        ] == orig_strength, "河流动态不得缩放共享 REGIONS 源强"
        assert all(
            s.release_times is None for s in region_after.sources
        ), "河流动态不得写入共享 REGIONS 源的释放时刻"
        assert [s.release_times for s in region_after.sources] == orig_release


class TestObservationIOCLI:
    """observation_io CLI: --template / --check (机组侧工具)."""

    def test_template_to_file_and_check_passes(self, tmp_path):
        """生成的模板自身必须能通过 --check (自洽性)."""
        from flotsam_pipeline.observation_io import main

        out = tmp_path / "template.json"
        assert main(["--template", "--out", str(out), "--region", "长江口"]) == 0
        assert out.exists()
        # 模板自洽: 空观测合法
        assert main(["--check", str(out)]) == 0

    def test_template_stdout(self, capsys):
        from flotsam_pipeline.observation_io import main

        assert main(["--template"]) == 0
        text = capsys.readouterr().out
        assert "flotsam.observations/v1" in text
        assert '"observations": []' in text

    def test_check_valid_file(self, tmp_path):
        from flotsam_pipeline.observation_io import (
            main,
            observations_to_json,
        )

        p = tmp_path / "obs.json"
        observations_to_json(_sample_observations(), p)
        assert main(["--check", str(p)]) == 0

    def test_check_invalid_file_exit_1(self, tmp_path):
        from flotsam_pipeline.observation_io import main

        p = tmp_path / "bad.json"
        p.write_text(
            json.dumps(
                {
                    "schema": "flotsam.observations/v1",
                    "observations": [
                        {
                            "t": 1.0,
                            "lon": 122.0,
                            "lat": 31.0,
                            "count": -1,
                            "confidence": 0.5,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        assert main(["--check", str(p)]) == 1

    def test_check_missing_file_exit_1(self, tmp_path):
        from flotsam_pipeline.observation_io import main

        assert main(["--check", str(tmp_path / "nope.json")]) == 1

    def test_check_malformed_json_exit_1(self, tmp_path):
        from flotsam_pipeline.observation_io import main

        p = tmp_path / "broken.json"
        p.write_text("{not json", encoding="utf-8")
        assert main(["--check", str(p)]) == 1

    def test_template_check_via_module_invocation(self, tmp_path):
        """python -m flotsam_pipeline.observation_io 可执行 (机组入口)."""
        import subprocess

        out = tmp_path / "t.json"
        r = subprocess.run(
            [
                sys.executable,
                "-m",
                "flotsam_pipeline.observation_io",
                "--template",
                "--out",
                str(out),
            ],
            capture_output=True,
            text=True,
            cwd=str(REPO_ROOT),
        )
        assert r.returncode == 0, r.stderr
        r2 = subprocess.run(
            [
                sys.executable,
                "-m",
                "flotsam_pipeline.observation_io",
                "--check",
                str(out),
            ],
            capture_output=True,
            text=True,
            cwd=str(REPO_ROOT),
        )
        assert r2.returncode == 0, r2.stderr
        assert "校验通过" in r2.stdout


class TestObservationMerge:
    """observation_io --merge: 多机组/多架次观测文件合并 (模式 3 工具)."""

    def _write_batch(self, tmp_path, name, obs, region="长江口", plan_ref=""):
        from flotsam_pipeline.observation_io import observations_to_json

        p = tmp_path / name
        observations_to_json(obs, p, region_name=region, mission_plan_ref=plan_ref)
        return p

    def test_merge_sorts_across_files_and_keeps_all(self, tmp_path):
        from flotsam_pipeline.observation_io import merge_observation_files

        a = self._write_batch(
            tmp_path,
            "a.json",
            [
                Observation(
                    t=START_S + 3000,
                    lon=122.0,
                    lat=31.0,
                    count=1,
                    confidence=0.8,
                    drone_id=0,
                ),
            ],
        )
        b = self._write_batch(
            tmp_path,
            "b.json",
            [
                Observation(
                    t=START_S + 1000,
                    lon=122.2,
                    lat=31.1,
                    count=2,
                    confidence=0.7,
                    drone_id=1,
                ),
                Observation(
                    t=START_S + 2000,
                    lon=122.3,
                    lat=31.2,
                    count=3,
                    confidence=0.6,
                    drone_id=1,
                ),
            ],
        )
        obs, info = merge_observation_files([a, b])
        assert [o.t for o in obs] == [
            START_S + 1000,
            START_S + 2000,
            START_S + 3000,
        ]  # 跨文件全局时序
        assert info["n_total"] == 3
        assert info["n_duplicates_removed"] == 0
        assert info["region"] == "长江口" and not info["region_conflict"]

    def test_merge_dedupe_removes_exact_duplicates_only(self, tmp_path):
        from flotsam_pipeline.observation_io import merge_observation_files

        dup = Observation(
            t=START_S, lon=122.0, lat=31.0, count=5, confidence=0.9, drone_id=0
        )
        a = self._write_batch(tmp_path, "a.json", [dup])
        b = self._write_batch(
            tmp_path,
            "b.json",
            [
                Observation(
                    t=START_S, lon=122.0, lat=31.0, count=5, confidence=0.9, drone_id=0
                ),  # 完全重复
                Observation(
                    t=START_S, lon=122.0, lat=31.0, count=6, confidence=0.9, drone_id=0
                ),  # count 不同 → 保留
            ],
        )
        obs, info = merge_observation_files([a, b], dedupe=True)
        assert info["n_total"] == 2 and info["n_duplicates_removed"] == 1
        # 默认不去重: 保留全部 3 条 (不静默丢数据)
        obs_all, info_all = merge_observation_files([a, b])
        assert info_all["n_total"] == 3

    def test_merge_region_conflict_left_blank(self, tmp_path):
        from flotsam_pipeline.observation_io import merge_observation_files

        a = self._write_batch(
            tmp_path, "a.json", _sample_observations()[:1], region="长江口"
        )
        b = self._write_batch(
            tmp_path, "b.json", _sample_observations()[1:2], region="珠江口"
        )
        obs, info = merge_observation_files([a, b])
        assert info["region"] == "" and info["region_conflict"] is True

    def test_merge_invalid_input_raises_with_filename(self, tmp_path):
        from flotsam_pipeline.observation_io import merge_observation_files

        good = self._write_batch(tmp_path, "good.json", _sample_observations()[:1])
        bad = tmp_path / "bad.json"
        bad.write_text(
            json.dumps(
                {
                    "schema": "flotsam.observations/v1",
                    "observations": [
                        {
                            "t": 1.0,
                            "lon": 122.0,
                            "lat": 999.0,
                            "count": 1,
                            "confidence": 0.5,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="bad.json"):
            merge_observation_files([good, bad])
        with pytest.raises(ValueError, match="不存在"):
            merge_observation_files([tmp_path / "nope.json"])

    def test_cli_merge_to_file_then_check(self, tmp_path):
        """CLI: --merge 写文件 → 产物自洽 (--check 通过) + meta 溯源."""
        from flotsam_pipeline.observation_io import (
            main,
            observations_from_json,
        )

        a = self._write_batch(
            tmp_path, "a.json", _sample_observations()[:2], plan_ref="plan_x"
        )
        b = self._write_batch(
            tmp_path, "b.json", _sample_observations()[2:], plan_ref="plan_x"
        )
        out = tmp_path / "merged.json"
        assert main(["--merge", str(a), str(b), "--out", str(out)]) == 0
        assert out.exists()
        assert main(["--check", str(out)]) == 0  # 产物自洽
        d = json.loads(out.read_text(encoding="utf-8"))
        assert d["n_observations"] == 3
        assert d["meta"]["merged_from"] == [str(a), str(b)]
        assert d["mission_plan_ref"] == "plan_x"  # 一致才保留
        obs = observations_from_json(out)
        assert [o.t for o in obs] == sorted(o.t for o in obs)

    def test_cli_merge_stdout_is_pure_json(self, tmp_path, capsys):
        """stdout 只放纯 JSON (可管道); 摘要走 stderr."""
        from flotsam_pipeline.observation_io import main

        a = self._write_batch(tmp_path, "a.json", _sample_observations())
        assert main(["--merge", str(a)]) == 0
        captured = capsys.readouterr()
        payload = json.loads(captured.out)  # stdout 整体可解析
        assert payload["schema"] == "flotsam.observations/v1"
        assert "3 条观测" in captured.err  # 摘要在 stderr

    def test_cli_merge_invalid_exit_1(self, tmp_path):
        from flotsam_pipeline.observation_io import main

        assert main(["--merge", str(tmp_path / "nope.json")]) == 1


class TestProbabilityFieldNC:
    """先验概率场持久化 (prior.nc) — 离线回放同化的前提."""

    def test_round_trip_preserves_field(self, tmp_path):
        from flotsam_pipeline.probability_field import (
            load_probability_field_nc,
            save_probability_field_nc,
        )

        pf = make_prob_field()
        pf.meta = {
            "duration_h": 48.0,
            "region": "test",
            "sources": [
                {
                    "label": "src",
                    "lon": 122.0,
                    "lat": 31.0,
                    "strength": 1.0,
                    "n_particles": 800,
                }
            ],
        }
        path = tmp_path / "prior.nc"
        save_probability_field_nc(pf, path, region_name="测试海域")
        back = load_probability_field_nc(path)

        np.testing.assert_array_equal(back.lon, pf.lon)
        np.testing.assert_array_equal(back.lat, pf.lat)
        np.testing.assert_allclose(back.prob, pf.prob)
        np.testing.assert_allclose(back.uncertainty, pf.uncertainty)
        assert back.meta["region"] == "test"
        assert back.meta["sources"][0]["label"] == "src"
        assert back.meta["sources"][0]["n_particles"] == 800

    def test_uncertainty_shape_matches_prob(self):
        """回归: _local_spread 曾返回 (H-1, W-1), 与概率场网格错位."""
        field = make_current_field()
        src = ReleaseSource(lon=122.0, lat=31.0, n_particles=400, label="src")
        pf = build_probability_field(
            field,
            [src],
            duration_h=24.0,
            grid_res_deg=0.2,
            bbox=(121.0, 124.5, 30.0, 33.5),
        )
        assert (
            pf.uncertainty.shape == pf.prob.shape
        ), f"uncertainty {pf.uncertainty.shape} != prob {pf.prob.shape}"

    def test_local_spread_shape(self):
        from flotsam_pipeline.probability_field import _local_spread

        p = np.random.rand(36, 41)
        assert _local_spread(p).shape == (36, 41)
        assert _local_spread(np.zeros((4, 4))).shape == (4, 4)


class TestOfflineReplay:
    """--prior + --observations 离线回放: 对归档先验同化, 跳过预测."""

    def test_offline_replay_full(self, tmp_path, monkeypatch):
        """离线回放: 加载 prior.nc → 同化上传观测 → 报告/回收/归档, 不跑预测."""
        import flotsam_pipeline.run_pipeline as rp
        from flotsam_pipeline.observation_io import observations_to_json
        from flotsam_pipeline.probability_field import (
            save_probability_field_nc,
        )

        monkeypatch.setattr(rp, "REPO_ROOT", tmp_path)

        # 造一个归档先验 (模拟先前运行产出的 prior.nc)
        pf = make_prob_field()
        pf.meta = {
            "current_source": "ecco",
            "region": "yangtze",
            "sources": [
                {
                    "label": "长江口",
                    "lon": 122.0,
                    "lat": 31.0,
                    "strength": 1.0,
                    "n_particles": 800,
                }
            ],
        }
        prior_path = tmp_path / "prior.nc"
        save_probability_field_nc(pf, prior_path, region_name="长江口")

        obs_path = tmp_path / "uploaded.json"
        observations_to_json(_sample_observations(), obs_path, region_name="长江口")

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

        po = tmp_path / "pipeline_output"
        # 根 latest 布局: 有报告/分布场/回收/空计划/先验, 无演化 (离线模式)
        for name in (
            "run_manifest.json",
            "mission_plan.json",
            "recovery_plan.json",
            "distribution_field.nc",
            "prior.nc",
            "pollution_report.md",
        ):
            assert (po / name).exists(), f"根 latest 缺 {name}"
        assert not (po / "evolution.nc").exists(), "离线模式不应产演化"
        # 归档存在且含 prior.nc
        runs = list((po / "runs").glob("yangtze_*"))
        assert runs and (runs[0] / "prior.nc").exists()
        # staging 已清理
        assert not list((po / ".staging").glob("yangtze_*"))
        # manifest 标注离线回放
        import json as _json

        m = _json.loads((po / "run_manifest.json").read_text())
        assert m["summary"]["n_observations"] == 3  # 上传观测被同化
        assert m["summary"]["n_sorties"] == 0  # 离线模式无仿真架次

    def test_prior_requires_observations(self, tmp_path, monkeypatch):
        """--prior 单独使用应报错 (必须与 --observations 联用)."""
        import flotsam_pipeline.run_pipeline as rp

        monkeypatch.setattr(rp, "REPO_ROOT", tmp_path)
        monkeypatch.setattr(
            rp.sys,
            "argv",
            ["run_pipeline", "--region", "yangtze", "--prior", "/tmp/x.nc"],
        )
        with pytest.raises(SystemExit):
            rp.main()

    def test_missing_prior_raises(self, tmp_path, monkeypatch):
        import flotsam_pipeline.run_pipeline as rp
        from flotsam_pipeline.observation_io import observations_to_json

        monkeypatch.setattr(rp, "REPO_ROOT", tmp_path)
        obs_path = tmp_path / "o.json"
        observations_to_json(_sample_observations(), obs_path)
        monkeypatch.setattr(
            rp.sys,
            "argv",
            [
                "run_pipeline",
                "--region",
                "yangtze",
                "--prior",
                str(tmp_path / "nope.nc"),
                "--observations",
                str(obs_path),
            ],
        )
        with pytest.raises(FileNotFoundError):
            rp.main()


class TestDryRun:
    """run_pipeline --dry-run: 离线预览配置 (无网络, 不写文件)."""

    def test_dry_run_online_previews_and_writes_nothing(
        self, tmp_path, monkeypatch, capsys
    ):
        import flotsam_pipeline.run_pipeline as rp

        monkeypatch.setattr(rp, "REPO_ROOT", tmp_path)
        # 若 dry-run 误触网络/流场加载, 立即失败
        monkeypatch.setattr(
            rp,
            "load_current_field",
            lambda *a, **k: (_ for _ in ()).throw(
                AssertionError("dry-run 不应拉取流场")
            ),
        )
        monkeypatch.setattr(
            rp.sys, "argv", ["run_pipeline", "--region", "yangtze", "--dry-run"]
        )
        rp.main()
        out = capsys.readouterr().out
        assert "DRY RUN" in out
        assert "长江口" in out
        assert "仿真闭环" in out
        assert "网格" in out and "预期产物" in out
        # 不写任何文件: pipeline_output 不应被创建
        assert not (tmp_path / "pipeline_output").exists()

    def test_dry_run_offline_previews_inputs(self, tmp_path, monkeypatch, capsys):
        import flotsam_pipeline.run_pipeline as rp
        from flotsam_pipeline.observation_io import observations_to_json
        from flotsam_pipeline.probability_field import save_probability_field_nc

        monkeypatch.setattr(rp, "REPO_ROOT", tmp_path)
        pf = make_prob_field()
        pf.meta = {"current_source": "ecco", "region": "yangtze", "sources": []}
        prior_path = tmp_path / "prior.nc"
        save_probability_field_nc(pf, prior_path, region_name="长江口")
        obs_path = tmp_path / "obs.json"
        observations_to_json(_sample_observations(), obs_path)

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
                "--dry-run",
            ],
        )
        rp.main()
        out = capsys.readouterr().out
        assert "离线回放" in out
        assert "观测 3 条" in out
        assert "先验概率场" in out
        assert not (tmp_path / "pipeline_output").exists()

    def test_dry_run_prior_without_observations_exit_2(self, tmp_path, monkeypatch):
        import flotsam_pipeline.run_pipeline as rp

        monkeypatch.setattr(rp, "REPO_ROOT", tmp_path)
        monkeypatch.setattr(
            rp.sys,
            "argv",
            [
                "run_pipeline",
                "--region",
                "yangtze",
                "--prior",
                "/tmp/x.nc",
                "--dry-run",
            ],
        )
        with pytest.raises(SystemExit) as e:
            rp.main()
        assert e.value.code == 2

    def test_dry_run_missing_observations_exit_2(self, tmp_path, monkeypatch):
        import flotsam_pipeline.run_pipeline as rp

        monkeypatch.setattr(rp, "REPO_ROOT", tmp_path)
        monkeypatch.setattr(
            rp.sys,
            "argv",
            [
                "run_pipeline",
                "--region",
                "yangtze",
                "--observations",
                str(tmp_path / "nope.json"),
                "--dry-run",
            ],
        )
        with pytest.raises(SystemExit) as e:
            rp.main()
        assert e.value.code == 2

    def test_dry_run_missing_prior_exit_2(self, tmp_path, monkeypatch):
        import flotsam_pipeline.run_pipeline as rp
        from flotsam_pipeline.observation_io import observations_to_json

        monkeypatch.setattr(rp, "REPO_ROOT", tmp_path)
        obs_path = tmp_path / "obs.json"
        observations_to_json(_sample_observations(), obs_path)
        monkeypatch.setattr(
            rp.sys,
            "argv",
            [
                "run_pipeline",
                "--region",
                "yangtze",
                "--prior",
                str(tmp_path / "nope.nc"),
                "--observations",
                str(obs_path),
                "--dry-run",
            ],
        )
        with pytest.raises(SystemExit) as e:
            rp.main()
        assert e.value.code == 2

    def test_dry_run_invalid_observations_exit_2(self, tmp_path, monkeypatch):
        import flotsam_pipeline.run_pipeline as rp

        monkeypatch.setattr(rp, "REPO_ROOT", tmp_path)
        bad = tmp_path / "bad.json"
        bad.write_text("{not json", encoding="utf-8")
        monkeypatch.setattr(
            rp.sys,
            "argv",
            [
                "run_pipeline",
                "--region",
                "yangtze",
                "--observations",
                str(bad),
                "--dry-run",
            ],
        )
        with pytest.raises(SystemExit) as e:
            rp.main()
        assert e.value.code == 2

    def test_dry_run_grid_matches_real_build(self):
        """预览网格维度 = build_probability_field 实际维度 (同 arange 公式)."""
        import flotsam_pipeline.run_pipeline as rp
        from flotsam_pipeline.regions import get_region

        region = get_region("yangtze")
        lon_min, lon_max, lat_min, lat_max = region.bbox
        nlon = len(np.arange(lon_min, lon_max + 0.05, 0.1))
        nlat = len(np.arange(lat_min, lat_max + 0.05, 0.1))
        # 与真实构建对照: 用合成流场跑一次 build_probability_field
        field = make_current_field()
        pf = build_probability_field(
            field, region.sources, duration_h=6.0, grid_res_deg=0.1, bbox=region.bbox
        )
        assert pf.nlon == nlon and pf.nlat == nlat
        assert rp._dry_run_preview is not None  # 函数存在 (冒烟)


class TestRunJson:
    """run_pipeline --json: stdout 最后一行机器可读运行摘要 (agentic 编排器)."""

    @staticmethod
    def _last_json(capsys):
        """编排器约定: 取 stdout 最后一行 json.loads."""
        lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]
        assert lines, "stdout 不应为空"
        return json.loads(lines[-1])

    def test_json_full_run_last_line_parseable(self, tmp_path, monkeypatch, capsys):
        """完整运行 + --json: 最后一行可解析, 字段齐全, 产物路径真实存在."""
        import flotsam_pipeline.run_pipeline as rp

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
                "--rounds",
                "1",
                "--drones",
                "1",
                "--json",
            ],
        )
        rp.main()

        payload = self._last_json(capsys)
        assert payload["schema"] == "flotsam.run-summary/v1"
        assert payload["status"] == "ok"
        assert payload["mode"] == "simulation"
        assert payload["region"] == "yangtze"
        assert payload["run_key"].startswith("yangtze_")
        assert payload["duration_s"] >= 0
        # 产物路径 (相对仓库根) 在 tmp REPO_ROOT 下真实存在
        arts = payload["artifacts"]
        for key in (
            "manifest",
            "report_md",
            "field_nc",
            "evolution_nc",
            "mission_plan",
            "recovery_plan",
            "decision_trace",
            "prior",
        ):
            assert (tmp_path / arts[key]).exists(), f"产物缺失: {arts[key]}"
        # 决策轨迹: 停止原因合法且与轨迹文件一致
        assert payload["summary"]["termination"] in (
            "converged",
            "plateau",
            "max_rounds",
        )
        tr = json.loads((tmp_path / arts["decision_trace"]).read_text())
        assert tr["schema"] == "flotsam.decision-trace/v1"
        assert tr["termination"] == payload["summary"]["termination"]
        # 关键数值与 manifest 一致 (单一事实源交叉验证)
        m = json.loads((tmp_path / arts["manifest"]).read_text())
        s = payload["summary"]
        assert s["n_observations"] == m["summary"]["n_observations"]
        assert s["n_sorties"] == m["summary"]["n_sorties"]
        assert abs(s["total_estimated"] - m["summary"]["total_estimated"]) < 1e-6
        assert abs(s["coverage_percent"] - m["summary"]["coverage_percent"]) < 1e-6
        # 回收摘要与 recovery_plan.json 一致
        rec = json.loads((tmp_path / arts["recovery_plan"]).read_text())
        assert payload["recovery"]["n_zones"] == len(rec["zones"])

    def test_json_offline_replay_mode(self, tmp_path, monkeypatch, capsys):
        """离线回放 + --json: mode=offline-replay, 观测数如实."""
        import flotsam_pipeline.run_pipeline as rp
        from flotsam_pipeline.observation_io import observations_to_json
        from flotsam_pipeline.probability_field import save_probability_field_nc

        monkeypatch.setattr(rp, "REPO_ROOT", tmp_path)
        pf = make_prob_field()
        pf.meta = {
            "current_source": "ecco",
            "region": "yangtze",
            "sources": [
                {
                    "label": "长江口",
                    "lon": 122.0,
                    "lat": 31.0,
                    "strength": 1.0,
                    "n_particles": 800,
                }
            ],
        }
        prior_path = tmp_path / "prior.nc"
        save_probability_field_nc(pf, prior_path, region_name="长江口")
        obs_path = tmp_path / "uploaded.json"
        observations_to_json(_sample_observations(), obs_path, region_name="长江口")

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

        payload = self._last_json(capsys)
        assert payload["schema"] == "flotsam.run-summary/v1"
        assert payload["status"] == "ok"
        assert payload["mode"] == "offline-replay"
        assert payload["summary"]["n_observations"] == 3
        assert "evolution_nc" not in payload["artifacts"]  # 离线模式无演化
        assert (tmp_path / payload["artifacts"]["recovery_plan"]).exists()

    def test_without_json_flag_no_summary_line(self, tmp_path, monkeypatch, capsys):
        """不加 --json: stdout 最后一行仍是人类可读横幅, 无 JSON 摘要."""
        import flotsam_pipeline.run_pipeline as rp
        from flotsam_pipeline.observation_io import observations_to_json
        from flotsam_pipeline.probability_field import save_probability_field_nc

        monkeypatch.setattr(rp, "REPO_ROOT", tmp_path)
        pf = make_prob_field()
        pf.meta = {"current_source": "ecco", "region": "yangtze", "sources": []}
        prior_path = tmp_path / "prior.nc"
        save_probability_field_nc(pf, prior_path, region_name="长江口")
        obs_path = tmp_path / "uploaded.json"
        observations_to_json(_sample_observations(), obs_path)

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
        last = capsys.readouterr().out.splitlines()[-1]
        assert last == "=" * 60  # 横幅收尾, 非 JSON

    def test_json_with_dry_run_prints_no_summary(self, tmp_path, monkeypatch, capsys):
        """--dry-run --json: 干跑不产生运行, 不打印摘要 (预览文本照常)."""
        import flotsam_pipeline.run_pipeline as rp

        monkeypatch.setattr(rp, "REPO_ROOT", tmp_path)
        monkeypatch.setattr(
            rp.sys,
            "argv",
            ["run_pipeline", "--region", "yangtze", "--dry-run", "--json"],
        )
        rp.main()
        out = capsys.readouterr().out
        assert '"status": "ok"' not in out and '"run_key"' not in out


class TestBatchRegionsJson:
    """batch_regions --json: 聚合子进程 --json 摘要的批量机器可读汇总."""

    class _FakeProc:
        def __init__(self, returncode=0, stdout="", stderr=""):
            self.returncode = returncode
            self.stdout = stdout
            self.stderr = stderr

    @staticmethod
    def _child_stdout(run_key="yangtze_20260817T000000Z"):
        """模拟 run_pipeline --json 子进程: 进度行 + 末行 JSON 摘要."""
        summary = {
            "status": "ok",
            "mode": "simulation",
            "region": "yangtze",
            "run_key": run_key,
            "duration_s": 2.0,
            "summary": {
                "n_rounds": 1,
                "n_sorties": 2,
                "n_observations": 3,
                "total_detected": 5,
                "total_distance_km": 100.0,
                "total_estimated": 240.0,
                "coverage_percent": 100.0,
            },
            "recovery": {"n_zones": 2, "confirmed_mass_fraction": 0.8},
        }
        return "[1] 概率场 ...\n" + json.dumps(summary, ensure_ascii=False)

    def test_parse_child_summary_takes_last_line(self):
        from flotsam_pipeline.batch_regions import _parse_child_summary

        payload = _parse_child_summary(self._child_stdout())
        assert payload is not None and payload["run_key"].startswith("yangtze_")
        # 末行非 JSON / 空输出 / 无 status 键 → None
        assert _parse_child_summary("进度行\n====") is None
        assert _parse_child_summary("") is None
        assert _parse_child_summary('{"foo": 1}') is None

    def test_batch_json_aggregates_and_exits_0(self, monkeypatch, capsys):
        """全成功: 末行批量 JSON, status=ok, 每区域 run_key/摘要聚合."""
        import flotsam_pipeline.batch_regions as br

        calls = []

        def fake_run(cmd, **kw):
            calls.append(cmd)
            region = cmd[cmd.index("--region") + 1]
            return self._FakeProc(
                returncode=0,
                stdout=self._child_stdout(f"{region}_20260817T000000Z"),
            )

        monkeypatch.setattr(br.subprocess, "run", fake_run)
        monkeypatch.setattr(
            br.sys,
            "argv",
            ["batch_regions", "--regions", "yangtze,pearl", "--json"],
        )
        with pytest.raises(SystemExit) as exc:
            br.main()
        assert exc.value.code == 0
        # 子进程都带了 --json
        assert all("--json" in c for c in calls)

        lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]
        payload = json.loads(lines[-1])
        assert payload["schema"] == "flotsam.batch-summary/v1"
        assert payload["status"] == "ok"
        assert payload["n_ok"] == 2 and payload["n_total"] == 2
        assert [r["region"] for r in payload["runs"]] == ["yangtze", "pearl"]
        assert payload["runs"][0]["run_key"] == "yangtze_20260817T000000Z"
        assert payload["runs"][1]["summary"]["n_sorties"] == 2
        assert payload["runs"][0]["recovery"]["n_zones"] == 2

    def test_batch_json_partial_failure_status_and_exit_1(self, monkeypatch, capsys):
        """单区域失败: status=partial, 失败区域带 error, 退出码 1."""
        import flotsam_pipeline.batch_regions as br

        def fake_run(cmd, **kw):
            region = cmd[cmd.index("--region") + 1]
            if region == "pearl":
                return self._FakeProc(returncode=1, stdout="", stderr="boom: 网络失败")
            return self._FakeProc(returncode=0, stdout=self._child_stdout())

        monkeypatch.setattr(br.subprocess, "run", fake_run)
        monkeypatch.setattr(
            br.sys,
            "argv",
            ["batch_regions", "--regions", "yangtze,pearl", "--json"],
        )
        with pytest.raises(SystemExit) as exc:
            br.main()
        assert exc.value.code == 1

        lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]
        payload = json.loads(lines[-1])
        assert payload["schema"] == "flotsam.batch-summary/v1"
        assert payload["status"] == "partial"
        assert payload["n_ok"] == 1 and payload["n_total"] == 2
        pearl = next(r for r in payload["runs"] if r["region"] == "pearl")
        assert pearl["ok"] is False and "boom" in pearl["error"]
        assert "run_key" not in pearl

    def test_batch_without_json_no_summary_line(self, monkeypatch, capsys):
        """不加 --json: 子进程不带 --json, 末行是人类汇总而非 JSON."""
        import flotsam_pipeline.batch_regions as br

        calls = []

        def fake_run(cmd, **kw):
            calls.append(cmd)
            return self._FakeProc(returncode=0, stdout="✅ 完成\n====")

        monkeypatch.setattr(br.subprocess, "run", fake_run)
        monkeypatch.setattr(br.sys, "argv", ["batch_regions", "--regions", "yangtze"])
        with pytest.raises(SystemExit) as exc:
            br.main()
        assert exc.value.code == 0
        assert all("--json" not in c for c in calls)
        last = capsys.readouterr().out.splitlines()[-1]
        assert "成功 1/1" in last


class TestSampleData:
    """sample_data 合成场: 结构合法 + 可驱动离线管线."""

    def test_build_sample_field_structure(self):
        """合成场: 维度正确, 陆地 NaN, 海洋流速物理量级."""
        from flotsam_pipeline.sample_data import build_sample_field

        ds = build_sample_field()
        assert set(ds.data_vars) == {"U", "V"}
        assert ds.sizes["time"] == 3
        assert ds.sizes["lat"] > 10 and ds.sizes["lon"] > 10
        U = ds.U.isel(time=0).values
        # 有陆地 (NaN) 也有海洋 (有限值)
        assert np.isnan(U).sum() > 0
        assert np.isfinite(U).sum() > 0
        # 海洋流速物理量级 (< 1 m/s)
        assert np.nanmax(np.abs(U)) < 1.0

    def test_coastline_west_is_land(self):
        """岸线以西为陆: 长江口源 (122.3E) 在海, 内陆 (120.8E) 在陆."""
        from flotsam_pipeline.sample_data import build_sample_field

        ds = build_sample_field()
        U = ds.U.isel(time=0)
        # 长江口源位置应为海洋 (非 NaN)
        ocean_pt = U.sel(lat=31.2, lon=122.3, method="nearest")
        assert np.isfinite(float(ocean_pt.values))
        # 岸线以西应为陆地 (NaN)
        land_pt = U.sel(lat=31.2, lon=120.8, method="nearest")
        assert np.isnan(float(land_pt.values))

    def test_generate_and_load_via_env_override(self, tmp_path, monkeypatch):
        """generate_sample_data 写盘 → FLOTSAM_ECCO_NC 覆盖 → ecco 加载."""
        from flotsam_pipeline.hycom_currents import load_current_field
        from flotsam_pipeline.sample_data import generate_sample_data

        out = tmp_path / "sample.nc"
        generate_sample_data(out, verbose=False)
        assert out.exists()
        monkeypatch.setenv("FLOTSAM_ECCO_NC", str(out))
        field, src = load_current_field(source="ecco", bbox=(121.0, 125.0, 29.5, 33.0))
        assert src == "ecco"
        assert field.U.shape[0] == 3  # 3 天
        assert field.U.shape[1] > 10 and field.U.shape[2] > 10

    def test_sample_field_drives_offline_pipeline(self, tmp_path, monkeypatch):
        """合成场可驱动 build_probability_field (离线闭环核心)."""
        from flotsam_pipeline.hycom_currents import load_current_field
        from flotsam_pipeline.probability_field import build_probability_field
        from flotsam_pipeline.sample_data import generate_sample_data

        out = tmp_path / "sample.nc"
        generate_sample_data(out, verbose=False)
        monkeypatch.setenv("FLOTSAM_ECCO_NC", str(out))
        field, _ = load_current_field(source="ecco", bbox=(121.0, 125.0, 29.5, 33.0))
        src = ReleaseSource(lon=122.3, lat=31.2, n_particles=300, label="长江口")
        pf = build_probability_field(
            field,
            [src],
            duration_h=24,
            grid_res_deg=0.1,
            bbox=(121.0, 125.0, 29.5, 33.0),
            windage=0.02,
            seed=42,
        )
        assert pf.prob.sum() == pytest.approx(1.0, abs=1e-6)
        assert (pf.prob > 0).sum() > 0


class TestPackaging:
    """N5: flotsam_pipeline 自洽性回归 — 内核/风场全仓库只有包内一份.

    背景: 打包 (pip install) 的包不能靠 sys.path hack 引用仓库内 web_demo/
    的模块. 历史形态是"web_demo 是源, 包内是 vendored 副本", 用"逐字节一致"
    守卫强行对齐 — 那等于承认两份事实源. 现在 web_demo 直接导入包, 守卫改为
    单一事实源检查: 仓库内不得再出现第二份内核/风场实现.
    """

    PKG_DIR = REPO_ROOT / "flotsam_pipeline"

    # 内核/风场的权威定义符号 — 只允许出现在包目录内
    KERNEL_SYMBOLS = (
        "def advect_2d(",
        "class CurrentField2D",
        "def taylor2_displacement_2d(",
        "def climate_wind_u_v(",
        "def make_era5_wind_fn(",
    )

    def test_vendored_kernel_importable_from_package(self):
        """包内 numpy_advector 可直接相对导入, 暴露内核公共 API."""
        from flotsam_pipeline.numpy_advector import (
            CurrentField2D,
            XorshiftRNG,
            advect_2d,
            constrain_longitude,
            degrees_lat_to_meters,
            degrees_lon_to_meters,
            eddy_diffusion_step_2d,
            meters_to_degrees_lat,
            meters_to_degrees_lon,
            taylor2_displacement_2d,
            update_position_no_beaching_2d,
        )

        assert callable(advect_2d)
        assert CurrentField2D is not None

    def test_vendored_wind_modules_importable(self):
        """包内 wind_climate / wind_era5 可直接相对导入."""
        from flotsam_pipeline.wind_climate import climate_wind_u_v
        from flotsam_pipeline.wind_era5 import make_era5_wind_fn

        assert callable(climate_wind_u_v)
        assert callable(make_era5_wind_fn)

    def test_single_kernel_and_wind_implementation(self):
        """单一事实源: 包外不得再出现内核/风场实现的第二份副本.

        防回归 — web_demo/ 曾是内核的原始实现并靠副本同步; 任何人重新
        "复制一份" (而非导入 flotsam_pipeline) 都会让此测试变红.

        两个曾经让本守卫静默失效的细节:
        1. 排除项按**相对检出根**的首段判断. 用绝对路径判断时, 在
           `.worktrees/<name>` 里的检出中每个文件都含 ".worktrees" →
           扫描恒空 → 测试永远绿 (实际发生过: 整个重构期间它没跑过).
        2. 必须排除本文件自身: 它含有被搜索的符号字面量.
        """
        excluded_top = {".git", ".venv", "build", ".worktrees"}
        self_path = Path(__file__).resolve()
        offenders = []
        scanned = 0
        for py in REPO_ROOT.rglob("*.py"):
            rel = py.relative_to(REPO_ROOT)
            if rel.parts and rel.parts[0] in excluded_top:
                continue
            if "__pycache__" in rel.parts or py == self_path:
                continue
            if self.PKG_DIR in py.parents:
                continue
            scanned += 1
            text = py.read_text(encoding="utf-8", errors="ignore")
            hits = [sym for sym in self.KERNEL_SYMBOLS if sym in text]
            if hits:
                offenders.append(f"{rel}: {hits}")
        assert scanned > 50, f"扫描范围异常 (只看 {scanned} 个文件) — 是否从子目录运行?"
        assert (
            not offenders
        ), "内核/风场出现第二份实现 (应导入 flotsam_pipeline): " + str(offenders)

    def test_no_sys_path_hack_into_web_demo(self):
        """包内任何模块不得再向 sys.path 注入 web_demo (打包不兼容)."""
        modules = sorted(self.PKG_DIR.glob("*.py"))
        assert len(modules) > 50, f"只扫到 {len(modules)} 个模块 — 扫描根不对?"
        offenders = []
        for py in modules:
            text = py.read_text(encoding="utf-8")
            if "sys.path.insert" in text and "web_demo" in text:
                offenders.append(py.name)
        assert not offenders, f"发现 sys.path→web_demo hack: {offenders}"

    def test_package_imports_without_repo_on_path(self):
        """子进程从干净 sys.path 导入包 (仅包目录), 不依赖仓库其它部分.

        模拟 pip 安装后的导入环境: sys.path 只含 flotsam_pipeline 的父目录
        (即包本身可被找到的最小路径), 不含 web_demo. 若包仍靠 hack 引用
        web_demo, 此导入会失败.
        """
        import subprocess

        code = (
            "import sys\n"
            f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
            # 显式移除任何 web_demo 路径, 模拟安装环境
            "sys.path[:] = [p for p in sys.path if 'web_demo' not in p]\n"
            "import flotsam_pipeline as fp\n"
            "from flotsam_pipeline.numpy_advector import advect_2d\n"
            "from flotsam_pipeline.wind import get_wind_uv_fn\n"
            "print('IMPORT_OK', fp.__version__)\n"
        )
        r = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert r.returncode == 0, r.stderr
        assert "IMPORT_OK" in r.stdout


class TestVersionSingleSource:
    """发行版版本只有一个权威 (E-33).

    此前三条轨并存: wheel 取 vendored 上游 ADVECTOR._version (0.1.0),
    flotsam_pipeline 是 0.2.0, flotsam_watershed 是 0.1.0 — 同一个 wheel
    三个号. 现在 pyproject 的 dynamic attr 指向 flotsam_pipeline._version,
    两个产品包都从那里取; ADVECTOR 保留上游快照号并注明它不是发行版版本.
    """

    def test_packages_report_one_version(self):
        import flotsam_pipeline
        import flotsam_watershed

        assert flotsam_pipeline.__version__ == flotsam_watershed.__version__

    def test_pyproject_reads_the_version_module(self):
        import tomllib

        d = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        attr = d["tool"]["setuptools"]["dynamic"]["version"]["attr"]
        assert attr == "flotsam_pipeline._version.__version__"

    def test_distribution_name_matches_the_product(self):
        """发行版名 = 产品名 (flotsam-drift); PyPI 上的 "flotsam" 已被占用."""
        import tomllib

        d = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        assert d["project"]["name"] == "flotsam-drift"
        # vendored 上游包名仍在 packages 里 (血统), 但那不是发行版名
        assert "ADVECTOR" in d["tool"]["setuptools"]["packages"]

    def test_installed_metadata_matches_when_available(self):
        from importlib.metadata import PackageNotFoundError, version

        import flotsam_pipeline

        try:
            dist_version = version("flotsam-drift")
        except PackageNotFoundError:
            return  # 未安装 (纯源码树) — 由 pyproject 断言覆盖
        assert dist_version == flotsam_pipeline.__version__

    def test_vendored_snapshot_is_not_the_product_version(self):
        from ADVECTOR._version import __version__ as upstream

        import flotsam_pipeline

        # vendored 快照号允许与产品版本不同, 但不得被当成产品版本使用
        assert upstream == "0.1.0"
        assert flotsam_pipeline.__version__ != upstream
