"""Wave AW 测试 — 假阳性 (虚警) 可证伪性 + 闭环稳健性 + 生产接线.

修复假阳性审查发现的四个漏洞:

1. **贝叶斯同化虚警不可证伪** (bayes_assimilation): 原 `detected_mask =
   update_count > 1e-6` 把检出高斯核整个 3σ 域排除出未检出负证据 —
   一条大 count 虚警把格子钉死在 p≈1, 复飞零检出永远压不回来.
   修复: 按 (drone_id, 时间窗) 把观测归属到产生它的航次, 只有该航次
   回避自己的检出核心 (核权 ≥ core_kernel_weight); 其他航次的复飞零
   检出对核心与邻域照常累积负证据 → 虚警原则上可证伪. 无法归属的
   观测 (回放/卫星) 保守全屏蔽 (旧语义).
2. **单条检出 LLR 无上限**: count 直接乘 LLR, 卫星面积代理件数
   (count~100) 可注入 +270 nats. 修复: 有效 count 封顶
   max_count_evidence (默认 5) — 二元存在模型下同一样本的多余件数
   是强相关冗余证据.
3. **仿真器无虚警注入** (DroneSimulator): 闭环从未见过假阳性.
   修复: DroneSpec.p_false_alarm (默认 0 = 逐位旧行为), >0 时沿航迹
   生成与真检出不可区分的虚警观测.
4. **生产管线用启发式同化** (run_pipeline): 无虚警建模 + 证据格
   conf 硬编码 0.8 → 单条虚警直通回收区. 修复: 默认 bayes + eig,
   --assimilator/--targeter 保留启发式做 A/B, --sim-false-alarm 注入.

全离线.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "web_demo"))
sys.path.insert(0, str(REPO_ROOT))

from numpy_advector import CurrentField2D  # noqa: E402

from flotsam_pipeline.assimilation import assimilate  # noqa: E402
from flotsam_pipeline.bayes_assimilation import (  # noqa: E402
    _prior_presence_prob,
    assimilate_bayesian,
)
from flotsam_pipeline.drone_simulator import (  # noqa: E402
    DroneSimulator,
    GroundTruthField,
)
from flotsam_pipeline.mission_planner import plan_mission  # noqa: E402
from flotsam_pipeline.models import (  # noqa: E402
    DroneSpec,
    MissionPlan,
    Observation,
    ProbabilityField,
    Sortie,
    Waypoint,
)
from flotsam_pipeline.probability_field import build_probability_field  # noqa: E402

START_S = float(pd.Timestamp("2000-01-01", tz="UTC").timestamp())


def _prior():
    """手工先验: 主热点 (15,15) + 次热点 (5,25), 其余零 (同 W5 夹具)."""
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


def _plan_over(lon, lat, drone_id=0, t_start=0.0, t_end=100.0):
    """单航点计划: 覆盖 (lon, lat) 一格, drone_id/时间窗可控."""
    wp = Waypoint(lon=lon, lat=lat, t_arrive=t_start + 10)
    s = Sortie(drone_id=drone_id, waypoints=[wp], t_start=t_start, t_end=t_end)
    return MissionPlan(sorties=[s], wind_windows=[])


def _make_current_field(u_const=0.3, v_const=0.1):
    """合成均匀流场 (同 test_pipeline.make_current_field)."""
    lon = np.linspace(120, 125, 51)
    lat = np.linspace(29, 34, 51)
    U = np.full((len(lat), len(lon)), u_const)
    V = np.full_like(U, v_const)
    times = pd.date_range("2000-01-01", periods=5, freq="D").values
    ds = xr.Dataset(
        {
            "U": (["lat", "lon", "time"], np.repeat(U[:, :, None], 5, axis=2)),
            "V": (["lat", "lon", "time"], np.repeat(V[:, :, None], 5, axis=2)),
        },
        coords={"lon": lon, "lat": lat, "time": times},
    )
    return CurrentField2D(ds)


# ============================================================
# ① 贝叶斯同化: 虚警可证伪性
# ============================================================
class TestBayesFalsifiability:
    """AW-1/2: count 封顶 + 归属屏蔽 — 虚警可被复飞零检出证伪."""

    def test_count_cap_limits_evidence(self):
        """有效 count 封顶: count=100 与 count=5 后验逐位一致, 且不饱和."""
        prior = _prior()
        lon, lat = prior.lon[25], prior.lat[25]  # 零先验格
        d_big = assimilate_bayesian(
            prior, [Observation(t=0.0, lon=lon, lat=lat, count=100, confidence=1.0)]
        )
        d_cap = assimilate_bayesian(
            prior, [Observation(t=0.0, lon=lon, lat=lat, count=5, confidence=1.0)]
        )
        p_big = d_big.meta["posterior_presence_prob"][25, 25]
        p_cap = d_cap.meta["posterior_presence_prob"][25, 25]
        assert p_big == pytest.approx(p_cap, rel=1e-12), "count 超过上限应等效"
        assert p_big < 0.999, f"封顶后不应饱和到 ~1, 实际 {p_big:.4f}"
        assert d_big.meta["max_count_evidence"] == 5.0

    def test_count_cap_param_validation(self):
        prior = _prior()
        with pytest.raises(ValueError):
            assimilate_bayesian(prior, [], max_count_evidence=0.0)
        with pytest.raises(ValueError):
            assimilate_bayesian(prior, [], core_kernel_weight=0.0)
        with pytest.raises(ValueError):
            assimilate_bayesian(prior, [], core_kernel_weight=1.5)

    def test_attributed_false_alarm_refutable_by_resurvey(self):
        """核心修复: 归属航次之外的复飞零检出可逐步证伪虚警.

        虚警 (count=5, 归属 P1/drone0) 注入零先验格 → p≈0.99;
        后续 10 个独立航次 (drone1..10) 复飞同格零检出 → p 跌破 0.5.
        """
        prior = _prior()
        lon, lat = prior.lon[25], prior.lat[25]
        fp = Observation(t=50.0, lon=lon, lat=lat, count=5, confidence=1.0, drone_id=0)
        p1 = _plan_over(lon, lat, drone_id=0, t_start=0.0, t_end=100.0)

        # 仅 P1: 虚警注入, 本航次不对自己的检出核心叠加负证据
        d1 = assimilate_bayesian(prior, [fp], plan=[p1])
        p_inj = d1.meta["posterior_presence_prob"][25, 25]
        assert p_inj > 0.9, f"虚警注入后应显著抬升, 实际 {p_inj:.4f}"

        # + 10 个独立航次复飞 (不同 drone_id, 不重叠时间窗) 零检出
        plans = [p1] + [
            _plan_over(
                lon, lat, drone_id=k, t_start=100.0 * k, t_end=100.0 * k + 100.0
            )
            for k in range(1, 11)
        ]
        d2 = assimilate_bayesian(prior, [fp], plan=plans)
        p_refuted = d2.meta["posterior_presence_prob"][25, 25]
        assert p_refuted < 0.5, (
            f"复飞零检出应证伪虚警, 实际 p={p_refuted:.4f} "
            f"(注入后 {p_inj:.4f})"
        )
        assert p_refuted < p_inj

    def test_same_sortie_no_double_counting(self):
        """归属航次不对自己的检出核心叠加未检出负证据 (避免双重计数).

        检出归属 P1 时, plan=[P1] 的核心格后验应与无 plan 逐位一致.
        """
        prior = _prior()
        lon, lat = prior.lon[15], prior.lat[15]
        det = Observation(t=50.0, lon=lon, lat=lat, count=3, confidence=1.0, drone_id=0)
        p1 = _plan_over(lon, lat, drone_id=0, t_start=0.0, t_end=100.0)
        d_noplan = assimilate_bayesian(prior, [det])
        d_p1 = assimilate_bayesian(prior, [det], plan=[p1])
        np.testing.assert_allclose(
            d_p1.meta["posterior_presence_prob"][15, 15],
            d_noplan.meta["posterior_presence_prob"][15, 15],
            rtol=1e-12,
            err_msg="归属航次不得对自己的检出核心叠加负证据",
        )

    def test_unattributed_observation_conservative_shield(self):
        """无法归属的观测 (回放/卫星, drone_id 不匹配) 保持保守全屏蔽."""
        prior = _prior()
        lon, lat = prior.lon[25], prior.lat[25]
        fp = Observation(t=50.0, lon=lon, lat=lat, count=2, confidence=1.0)  # drone_id 默认 −1
        p1 = _plan_over(lon, lat, drone_id=0, t_start=0.0, t_end=100.0)
        d_noplan = assimilate_bayesian(prior, [fp])
        d_p1 = assimilate_bayesian(prior, [fp], plan=[p1])
        np.testing.assert_allclose(
            d_p1.meta["posterior_presence_prob"][25, 25],
            d_noplan.meta["posterior_presence_prob"][25, 25],
            rtol=1e-12,
            err_msg="未归属观测的核心应对所有计划屏蔽 (旧语义)",
        )

    def test_truth_still_confirmed_with_plans(self):
        """回归保护: 真检出 + 多轮计划下, 真值格后验仍被确认 (不被
        新屏蔽逻辑误伤)."""
        prior = _prior()
        lon, lat = prior.lon[15], prior.lat[15]
        det = Observation(t=50.0, lon=lon, lat=lat, count=4, confidence=1.0, drone_id=0)
        p1 = _plan_over(lon, lat, drone_id=0, t_start=0.0, t_end=100.0)
        d = assimilate_bayesian(prior, [det], plan=[p1])
        p_post = d.meta["posterior_presence_prob"][15, 15]
        p_prior = _prior_presence_prob(prior)[15, 15]
        assert p_post > p_prior
        assert p_post > 0.9


# ============================================================
# ② 仿真器虚警注入
# ============================================================
class TestSimulatorFalseAlarm:
    """AW-3: DroneSpec.p_false_alarm 数据侧注入点."""

    def _spec(self, p_false_alarm):
        return DroneSpec(
            n_drones=1,
            range_km=200.0,
            cruise_speed_ms=20.0,
            endurance_h=3.0,
            swath_width_m=500.0,
            p_detect=0.75,
            p_false_alarm=p_false_alarm,
            base_lon=121.8,
            base_lat=31.3,
        )

    def _sortie(self):
        wps = [
            Waypoint(lon=122.0, lat=31.0, t_arrive=START_S),
            Waypoint(lon=122.5, lat=31.0, t_arrive=START_S + 3600),
        ]
        return Sortie(drone_id=0, waypoints=wps, t_start=START_S, t_end=START_S + 7200)

    def test_no_injection_by_default(self):
        """默认 p_fa=0: 无真值粒子时零观测 (与旧行为逐位一致)."""
        gt = GroundTruthField(np.array([]), np.array([]))
        sim = DroneSimulator(gt, self._spec(0.0), seed=11)
        obs = sim.execute(self._sortie())
        assert obs == []

    def test_injection_without_ground_truth(self):
        """无真值粒子 + p_fa>0: 仍产生观测 (虚警), count=1."""
        gt = GroundTruthField(np.array([]), np.array([]))
        sim = DroneSimulator(gt, self._spec(0.5), seed=11)
        obs = sim.execute(self._sortie())
        assert len(obs) > 0, "p_fa=0.5 沿 ~10km 航段应注入虚警"
        assert all(o.count == 1 for o in obs)
        assert all(o.drone_id == 0 for o in obs)

    def test_injection_monotone_in_rate(self):
        """虚警数随 p_fa 单调不减 (同种子)."""
        gt = GroundTruthField(np.array([]), np.array([]))
        counts = []
        for p_fa in (0.0, 0.1, 0.5):
            sim = DroneSimulator(gt, self._spec(p_fa), seed=11)
            counts.append(len(sim.execute(self._sortie())))
        assert counts[0] == 0
        assert counts[1] <= counts[2]
        assert counts[2] > 0


# ============================================================
# ③ 闭环虚警稳健性 (A/B: 贝叶斯 vs 启发式, 同一条虚警流)
# ============================================================
class TestClosedLoopFalseAlarmRobustness:
    """AW-3/4: 同一含虚警的观测流, 贝叶斯应比启发式更抑制虚警质量."""

    @pytest.fixture(scope="class")
    def scenario(self):
        from flotsam_pipeline.models import ReleaseSource

        field = _make_current_field()
        src = ReleaseSource(lon=122.0, lat=31.0, n_particles=800, label="src")
        pf = build_probability_field(
            field,
            [src],
            duration_h=48.0,
            grid_res_deg=0.2,
            bbox=(121.0, 124.5, 30.0, 33.5),
        )
        spec = DroneSpec(
            n_drones=3,
            range_km=200.0,
            cruise_speed_ms=20.0,
            endurance_h=3.0,
            swath_width_m=500.0,
            p_detect=0.75,
            p_false_alarm=0.3,  # 压力测试: 高虚警率
            base_lon=121.8,
            base_lat=31.3,
        )
        gt = GroundTruthField.from_probability_field(pf, n_particles=2000, seed=7)
        plan = plan_mission(pf, spec, t_start=START_S)
        sim = DroneSimulator(gt, spec, sample_interval_s=30.0, seed=11)
        obs = sim.execute_plan(plan)
        return pf, spec, gt, plan, obs

    @staticmethod
    def _false_alarm_cells(pf, gt, obs):
        """虚警格 (格子级语义): 有观测但无任何真值粒子的格.

        观测级判定 (粒子距离阈值) 在大格里会把真值格的远端采样误判为
        虚警 — 20km 格内粒子间距 ~1km, 与幅宽同量级. 格子级语义才是
        决策相关的: "系统在无塑料处宣称有质量".
        """
        obs_cells = set()
        for o in obs:
            xi = int(np.argmin(np.abs(pf.lon - o.lon)))
            yi = int(np.argmin(np.abs(pf.lat - o.lat)))
            obs_cells.add((yi, xi))
        truth_cells = set()
        for lo_, la_ in zip(gt.lons, gt.lats):
            xi = int(np.argmin(np.abs(pf.lon - lo_)))
            yi = int(np.argmin(np.abs(pf.lat - la_)))
            truth_cells.add((yi, xi))
        return sorted(obs_cells - truth_cells)

    def test_observations_contain_false_alarms(self, scenario):
        """前置: 高 p_fa 下观测流确实含虚警 (否则本组测试无意义)."""
        pf, spec, gt, plan, obs = scenario
        fa = self._false_alarm_cells(pf, gt, obs)
        assert len(fa) > 0, "p_fa=0.3 应产生虚警观测"

    def test_bayes_suppresses_false_alarm_mass(self, scenario):
        """A/B: 同一虚警流, 贝叶斯在虚警格的密度质量 < 启发式."""
        pf, spec, gt, plan, obs = scenario
        fa = self._false_alarm_cells(pf, gt, obs)
        d_bayes = assimilate_bayesian(
            pf,
            obs,
            plan=plan,
            swath_width_m=spec.swath_width_m,
            p_detect=spec.p_detect,
            p_false_alarm=spec.p_false_alarm,
        )
        d_heur = assimilate(pf, obs, swath_width_m=spec.swath_width_m)
        mass_b = sum(d_bayes.density[y, x] for y, x in fa)
        mass_h = sum(d_heur.density[y, x] for y, x in fa)
        assert mass_b < mass_h, (
            f"贝叶斯应抑制虚警质量: {mass_b:.4f} vs 启发式 {mass_h:.4f}"
        )

    def test_bayes_confirmed_mass_not_false_alarm(self, scenario):
        """A/B: 已确认质量 (conf≥0.7, 回收规划的输入) 中虚警格占比.

        回收区由 conf≥0.7 的密度质量聚类而成 — 决策相关的量是"已确认
        质量里有多少坐在无真值粒子的格上". 贝叶斯应 << 启发式
        (启发式证据格硬编码 conf=0.8, 虚警质量全部计入已确认).
        注: 旧版置信度公式 (update_count 全局最大值归一) 在此场景下
        甚至只确认虚警格 (虚警格 update_count=25 为全局最大) 而不确认
        真值 — AW 置信度修复后方向反转, 本测试锁定修复后语义.
        """
        pf, spec, gt, plan, obs = scenario
        fa = self._false_alarm_cells(pf, gt, obs)

        def _confirmed_fa_share(dist):
            confirmed = dist.confidence >= 0.7
            tot = float(dist.density[confirmed].sum())
            if tot <= 0:
                return 0.0, 0.0
            fa_m = sum(
                float(dist.density[y, x]) for y, x in fa if confirmed[y, x]
            )
            return fa_m / tot, tot

        d_bayes = assimilate_bayesian(
            pf,
            obs,
            plan=plan,
            swath_width_m=spec.swath_width_m,
            p_detect=spec.p_detect,
            p_false_alarm=spec.p_false_alarm,
        )
        d_heur = assimilate(pf, obs, swath_width_m=spec.swath_width_m)
        share_b, tot_b = _confirmed_fa_share(d_bayes)
        share_h, tot_h = _confirmed_fa_share(d_heur)
        assert tot_b > 0, "贝叶斯应有已确认质量"
        assert share_b < 0.02, (
            f"贝叶斯已确认质量中虚警占比应 <2%, 实际 {share_b * 100:.1f}%"
        )
        assert share_h > share_b, (
            f"启发式虚警占比应更高: {share_h * 100:.1f}% vs "
            f"贝叶斯 {share_b * 100:.1f}%"
        )


# ============================================================
# ④ 生产管线接线 (run_pipeline 默认 bayes + eig)
# ============================================================
class TestPipelineWiring:
    """AW-4: 生产默认贝叶斯 + EIG; 启发式仅作 A/B 开关保留."""

    def test_dry_run_defaults_bayes_eig(self):
        """dry-run 输出声明默认同化器/目标选择器."""
        r = subprocess.run(
            [
                sys.executable,
                "-m",
                "flotsam_pipeline.run_pipeline",
                "--region",
                "yangtze",
                "--dry-run",
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert r.returncode == 0, r.stderr
        assert "assimilator=bayes" in r.stdout
        assert "targeter=eig" in r.stdout

    def test_dry_run_heuristic_switch(self):
        """--assimilator heuristic --targeter heuristic 开关可用."""
        r = subprocess.run(
            [
                sys.executable,
                "-m",
                "flotsam_pipeline.run_pipeline",
                "--region",
                "yangtze",
                "--dry-run",
                "--assimilator",
                "heuristic",
                "--targeter",
                "heuristic",
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert r.returncode == 0, r.stderr
        assert "assimilator=heuristic" in r.stdout
        assert "targeter=heuristic" in r.stdout

    def test_sim_false_alarm_bounds(self):
        """--sim-false-alarm 越界 → exit 2."""
        r = subprocess.run(
            [
                sys.executable,
                "-m",
                "flotsam_pipeline.run_pipeline",
                "--region",
                "yangtze",
                "--dry-run",
                "--sim-false-alarm",
                "1.5",
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert r.returncode == 2
