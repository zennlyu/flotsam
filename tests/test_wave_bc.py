"""Wave BC 测试 — 源假设探索: 零检出触发的备择源检验, 脱离先验支撑外失明.

BB 孪生实验证明: 真值错位到先验支撑之外 (Δ≈36km, 质量盒重叠 0%) 时,
纯开发闭环 (bayes+eig) 首轮零检出即停, 系统完全失明 — 根因是
EIG(p→0)→0, 开发型判据在数学上到不了先验支撑之外的真值.

BC 的修复是 agentic 溯源行为: "先验说这里应有质量, 但没找到 → 生成并
检验备择源假设". 本文件验证:

1. source_hypothesis_offsets: 预注册候选错位环 (km 空间各向同性)
2. build_hypothesis_mass: 备择源羽流与预测同物理, 并集质量场自洽
3. _select_patch_targets: 逐假设连续区块深扫 (搜索作业口径) —
   权重降序 / 分区间隔 / 已定论格剔除
4. make_source_hypothesis_explorer: 假设证伪重加权 + meta 自证 +
   无 posterior_presence_prob 时优雅降级为均匀并集
5. run_adaptive_loop explore_fn 注入: 零检出触发探索, 有检出回开发,
   空计划才停; explore_fn=None 逐位保持旧行为 (后向兼容)
6. 预注册 E2E: Δ≈36km 脱离失明 (exploration=True → n_obs>0;
   对照 exploration=False 复现失明 n_obs==0)

诚实边界 (预注册, 防自嗨): **脱离失明**是稳健结论 (种子扫描 7/7,
rounds≥4); 拦截命中率是否胜过随机零分布 P95 依赖搜索预算 — 剂量-响应
(rounds=3 → 0/7 全胜, 4 → 3/7, 6 → 6/7) 记入 CHANGELOG 与验证报告,
测试只钉稳健部分, 不钉单种子幸运结果.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT))

from flotsam_pipeline.exploration import (  # noqa: E402
    _select_patch_targets,
    build_hypothesis_mass,
    make_source_hypothesis_explorer,
    select_exploration_targets,
    source_hypothesis_offsets,
)
from flotsam_pipeline.models import (  # noqa: E402
    DistributionField,
    DroneSpec,
    Observation,
    ProbabilityField,
    ReleaseSource,
)


def _make_field(lon, lat, n_time=3, land=()):
    """合成均匀流场 u=0.2, v=0.1; land=[(lat_idx, lon_idx)] 置 NaN (陆地)."""
    times = np.arange(n_time, dtype=np.float64) * 3600 + 1.7e9
    shape = (n_time, len(lat), len(lon))
    u = np.full(shape, 0.2)
    v = np.full(shape, 0.1)
    for yi, xi in land:
        u[:, yi, xi] = np.nan
        v[:, yi, xi] = np.nan
    ds = xr.Dataset(
        {
            "U": (["time", "lat", "lon"], u),
            "V": (["time", "lat", "lon"], v),
        },
        coords={"lon": lon, "lat": lat, "time": times},
    )
    from flotsam_pipeline.numpy_advector import CurrentField2D

    return CurrentField2D(ds)


def _make_dist(lon, lat, confidence=0.1, meta=None):
    nlat, nlon = len(lat), len(lon)
    density = np.zeros((nlat, nlon))
    density[nlat // 2, nlon // 2] = 1.0
    return DistributionField(
        lon=lon,
        lat=lat,
        density=density,
        confidence=np.full((nlat, nlon), confidence),
        meta=meta or {},
    )


# ============================================================
# ① 预注册候选错位环
# ============================================================
class TestSourceHypothesisOffsets:
    def test_count_is_radii_times_directions(self):
        offs = source_hypothesis_offsets(31.0, radii_deg=(0.15, 0.3), n_directions=6)
        assert len(offs) == 12

    def test_each_offset_has_physical_length_of_its_radius(self):
        """km 空间各向同性: (dlon·cos(lat0), dlat) 的模 == 半径 (度)."""
        lat0 = 31.0
        coslat = np.cos(np.deg2rad(lat0))
        for r in (0.15, 0.25, 0.35, 0.45):
            offs = source_hypothesis_offsets(lat0, radii_deg=(r,), n_directions=12)
            for dlon, dlat in offs:
                assert np.hypot(dlon * coslat, dlat) == pytest.approx(r, rel=1e-9)

    def test_directions_evenly_spaced(self):
        r = 0.25
        offs = source_hypothesis_offsets(31.0, radii_deg=(r,), n_directions=4)
        # 4 方向: 东/北/西/南 (theta = 0, 90, 180, 270)
        coslat = np.cos(np.deg2rad(31.0))
        angles = sorted(
            np.degrees(np.arctan2(dlat, dlon * coslat)) % 360 for dlon, dlat in offs
        )
        assert angles == pytest.approx([0.0, 90.0, 180.0, 270.0], abs=1e-6)


# ============================================================
# ② 备择源羽流并集质量场
# ============================================================
class TestBuildHypothesisMass:
    @pytest.fixture(scope="class")
    def setup(self):
        lon = np.round(np.arange(121.0, 123.0 + 0.05, 0.1), 6)
        lat = np.round(np.arange(30.0, 32.0 + 0.05, 0.1), 6)
        field = _make_field(lon, lat)
        src = [ReleaseSource(lon=122.0, lat=31.0, n_particles=400, label="测试源")]
        return field, src, (121.0, 123.0, 30.0, 32.0)

    def test_mass_shape_range_and_effective_count(self, setup):
        field, src, bbox = setup
        mass, offsets, n_eff = build_hypothesis_mass(
            field,
            src,
            duration_h=6.0,
            bbox=bbox,
            radii_deg=(0.15, 0.3),
            n_directions=4,
            seed=42,
        )
        assert mass.shape == (21, 21)
        assert float(mass.min()) >= 0.0
        assert float(mass.max()) <= 1.0
        assert len(offsets) == 8
        assert 1 <= n_eff <= 8

    def test_return_stack_union_is_per_cell_max(self, setup):
        field, src, bbox = setup
        mass, _, n_eff, stack = build_hypothesis_mass(
            field,
            src,
            duration_h=6.0,
            bbox=bbox,
            radii_deg=(0.15, 0.3),
            n_directions=4,
            seed=42,
            return_stack=True,
        )
        assert stack.shape == (8, 21, 21)
        assert np.allclose(stack.max(axis=0), mass)
        # 每层 max 归一化 (非空假设)
        for h in range(stack.shape[0]):
            layer_max = stack[h].max()
            assert layer_max in (0.0, pytest.approx(1.0))
        assert n_eff == int((stack.max(axis=(1, 2)) > 0).sum())

    def test_no_sources_gives_zero_mass(self, setup):
        """空名义源清单 → 无备择羽流, n_effective=0 诚实自证 (无 NaN).

        注: 源被错位环推出流场域时, 平流器边界 clamp 会产生贴边足迹
        (n_effective>0) — 这是环半径应保持在可信错位量级的原因之一,
        见 exploration.py 诚实边界.
        """
        field, _, bbox = setup
        mass, offsets, n_eff = build_hypothesis_mass(
            field,
            [],
            duration_h=6.0,
            bbox=bbox,
            radii_deg=(0.3,),
            n_directions=4,
            seed=42,
        )
        assert len(offsets) == 4
        assert n_eff == 0
        assert float(mass.max()) == 0.0
        assert not np.isnan(mass).any()

    def test_empty_radii_raises(self, setup):
        field, src, bbox = setup
        with pytest.raises(ValueError):
            build_hypothesis_mass(field, src, duration_h=6.0, bbox=bbox, radii_deg=())


# ============================================================
# ③ 探索目标选择 (并集质量场口径)
# ============================================================
class TestSelectExplorationTargets:
    @pytest.fixture()
    def grid(self):
        lon = np.round(np.arange(121.0, 122.0 + 0.05, 0.1), 6)  # 11
        lat = np.round(np.arange(30.0, 31.0 + 0.05, 0.1), 6)  # 11
        return lon, lat

    def test_excludes_resolved_and_land_cells(self, grid):
        lon, lat = grid
        field = _make_field(lon, lat, land=[(5, 5)])
        dist = _make_dist(lon, lat, confidence=0.1)
        dist.confidence[3, 3] = 0.9  # 已定论 (确认或确无)
        mass = np.ones((11, 11))
        targets = select_exploration_targets(
            dist,
            field,
            [],
            6.0,
            (121.0, 122.0, 30.0, 31.0),
            top_k=200,
            hypothesis_mass=mass,
        )
        cells = {(yi, xi) for yi, xi, _ in targets}
        assert (3, 3) not in cells  # 已定论
        assert (5, 5) not in cells  # 陆地
        assert len(targets) == 11 * 11 - 2  # 其余全域可探索

    def test_scores_descending(self, grid):
        lon, lat = grid
        field = _make_field(lon, lat)
        dist = _make_dist(lon, lat)
        rng = np.random.default_rng(3)
        mass = rng.random((11, 11))
        targets = select_exploration_targets(
            dist,
            field,
            [],
            6.0,
            (121.0, 122.0, 30.0, 31.0),
            top_k=20,
            hypothesis_mass=mass,
        )
        scores = [s for _, _, s in targets]
        assert scores == sorted(scores, reverse=True)
        assert len(targets) == 20

    def test_shape_mismatch_raises(self, grid):
        lon, lat = grid
        field = _make_field(lon, lat)
        dist = _make_dist(lon, lat)
        with pytest.raises(ValueError, match="形状"):
            select_exploration_targets(
                dist,
                field,
                [],
                6.0,
                (121.0, 122.0, 30.0, 31.0),
                hypothesis_mass=np.ones((5, 5)),
            )

    def test_all_resolved_gives_empty(self, grid):
        lon, lat = grid
        field = _make_field(lon, lat)
        dist = _make_dist(lon, lat, confidence=0.9)
        targets = select_exploration_targets(
            dist,
            field,
            [],
            6.0,
            (121.0, 122.0, 30.0, 31.0),
            hypothesis_mass=np.ones((11, 11)),
        )
        assert targets == []


# ============================================================
# ④ 逐假设区块 (patch) 深扫目标选择
# ============================================================
class TestSelectPatchTargets:
    @pytest.fixture()
    def setup(self):
        lon = np.round(np.arange(121.0, 122.0, 0.1), 6)  # 10
        lat = np.round(np.arange(30.0, 31.0, 0.1), 6)  # 10
        dist = _make_dist(lon, lat, confidence=0.1)
        stack = np.zeros((2, 10, 10))
        # hyp0: 区块 A (2,2) 附近; hyp1: 区块 B (7,7) 附近 (~55km 外)
        for yi, xi in [(2, 2), (2, 3), (3, 2), (3, 3)]:
            stack[0, yi, xi] = 1.0
        for yi, xi in [(7, 7), (7, 8), (8, 7), (8, 8)]:
            stack[1, yi, xi] = 1.0
        water = np.ones((10, 10), dtype=bool)
        return dist, stack, water

    def test_highest_weight_hypothesis_patch_first(self, setup):
        dist, stack, water = setup
        weights = np.array([1.0, 0.5])
        targets = _select_patch_targets(
            dist, stack, weights, top_k=8, resolved_conf=0.5, water_mask=water
        )
        assert len(targets) == 8
        # 前 4 个目标 = hyp0 区块 (score 1.0 > 0.5)
        top_cells = {(yi, xi) for yi, xi, _ in targets[:4]}
        assert top_cells == {(2, 2), (2, 3), (3, 2), (3, 3)}
        assert targets[0][2] == pytest.approx(1.0)
        assert targets[4][2] == pytest.approx(0.5)

    def test_nearby_hypothesis_skipped_by_separation(self, setup):
        """hyp1 区块与 hyp0 重叠 (质心距 < 20km) → 跳过, 蜂群不挤同一区."""
        dist, stack, water = setup
        stack[1] = stack[0]  # 同位区块
        weights = np.array([1.0, 0.9])
        targets = _select_patch_targets(
            dist, stack, weights, top_k=8, resolved_conf=0.5, water_mask=water
        )
        cells = {(yi, xi) for yi, xi, _ in targets}
        assert cells == {(2, 2), (2, 3), (3, 2), (3, 3)}  # 只有 hyp0 的 4 格

    def test_zero_weight_hypothesis_skipped(self, setup):
        dist, stack, water = setup
        weights = np.array([0.0, 1.0])
        targets = _select_patch_targets(
            dist, stack, weights, top_k=8, resolved_conf=0.5, water_mask=water
        )
        cells = {(yi, xi) for yi, xi, _ in targets}
        assert cells == {(7, 7), (7, 8), (8, 7), (8, 8)}

    def test_resolved_and_land_cells_excluded_from_patch(self, setup):
        dist, stack, water = setup
        dist.confidence[2, 2] = 0.9  # 已定论
        water[3, 3] = False  # 陆地
        weights = np.array([1.0, 0.5])
        targets = _select_patch_targets(
            dist, stack, weights, top_k=8, resolved_conf=0.5, water_mask=water
        )
        cells = {(yi, xi) for yi, xi, _ in targets}
        assert (2, 2) not in cells
        assert (3, 3) not in cells

    def test_top_k_respected(self, setup):
        dist, stack, water = setup
        weights = np.array([1.0, 1.0])
        targets = _select_patch_targets(
            dist, stack, weights, top_k=3, resolved_conf=0.5, water_mask=water
        )
        assert len(targets) == 3


# ============================================================
# ⑤ 探索器工厂: 假设证伪重加权 + meta 自证 + 优雅降级
# ============================================================
class TestExplorerFactory:
    @pytest.fixture(scope="class")
    def setup(self):
        """均匀流场 + 单源; 环 (0.3°, 4 方向) → 东/北/西/南 4 个假设."""
        lon = np.round(np.arange(121.0, 123.0 + 0.05, 0.1), 6)
        lat = np.round(np.arange(30.0, 32.0 + 0.05, 0.1), 6)
        field = _make_field(lon, lat)
        src = [ReleaseSource(lon=122.0, lat=31.0, n_particles=400, label="测试源")]
        bbox = (121.0, 123.0, 30.0, 32.0)
        return field, src, bbox, lon, lat

    @staticmethod
    def _make_explorer(setup, **kw):
        field, src, bbox, _, _ = setup
        return make_source_hypothesis_explorer(
            field,
            src,
            duration_h=6.0,
            bbox=bbox,
            radii_deg=(0.3,),
            n_directions=4,
            **kw,
        )

    def test_meta_self_attestation_before_and_after(self, setup):
        explore = self._make_explorer(setup)
        meta0 = explore.explorer_meta()
        assert meta0["n_hypotheses"] == 4
        assert meta0["n_effective_hypotheses"] is None  # 未触发
        dist = _make_dist(setup[3], setup[4], confidence=0.1)
        explore(dist, top_k=5)
        meta1 = explore.explorer_meta()
        assert meta1["n_effective_hypotheses"] is not None
        assert meta1["n_effective_hypotheses"] >= 1
        assert meta1["radii_deg"] == [0.3]
        assert meta1["n_directions"] == 4
        assert "n_falsified_hypotheses" in meta1

    def test_falsification_downweights_vetoed_hypothesis(self, setup):
        """已巡查无检出的格 (高 conf + 低存在概率) 否决其上的假设.

        东侧假设羽流整体落在否决区 → 权重归零, 探索目标转向其他假设;
        无 posterior_presence_prob 的对照 (均匀权重) 则仍先探东侧.
        """
        field, src, bbox, lon, lat = setup
        # 东侧假设 (源 122.3, 31.0) 羽流足迹: 粗定位其非零格
        mass, _, _, stack = build_hypothesis_mass(
            field,
            src,
            duration_h=6.0,
            bbox=bbox,
            radii_deg=(0.3,),
            n_directions=4,
            seed=11,
            return_stack=True,
        )
        east_cells = np.argwhere(stack[0] > 0)
        assert len(east_cells) > 0

        # 否决 dist: 东侧足迹全部已巡查且无检出
        dist_veto = _make_dist(lon, lat, confidence=0.1)
        p = np.full(dist_veto.confidence.shape, 0.5)
        for yi, xi in east_cells:
            dist_veto.confidence[yi, xi] = 0.9
            p[yi, xi] = 0.05
        dist_veto.meta["posterior_presence_prob"] = p

        explore_veto = self._make_explorer(setup)
        targets_veto = explore_veto(dist_veto, top_k=2)
        assert explore_veto.explorer_meta()["n_falsified_hypotheses"] >= 1
        veto_cells = {(yi, xi) for yi, xi, _ in targets_veto}
        assert not veto_cells & {tuple(c) for c in east_cells}

        # 对照 dist: 同网格无任何巡查证据 → 均匀权重, 按假设序先探东侧
        dist_plain = _make_dist(lon, lat, confidence=0.1)
        explore_plain = self._make_explorer(setup)
        targets_plain = explore_plain(dist_plain, top_k=2)
        plain_cells = {(yi, xi) for yi, xi, _ in targets_plain}
        assert plain_cells & {tuple(c) for c in east_cells}

    def test_missing_posterior_p_degrades_to_uniform(self, setup):
        """启发式同化器无 posterior_presence_prob → 不证伪, 均匀并集."""
        _, _, _, lon, lat = setup
        dist = _make_dist(lon, lat, confidence=0.9)  # 即使全部"已巡查"
        explore = self._make_explorer(setup)
        targets = explore(dist, top_k=5)
        # 无 p → 不做证伪 → 没有假设被否决 (但已定论格仍被剔除,
        # 故目标来自未定论格; 全定论 → 空目标是剔除的结果, 非证伪)
        assert explore.explorer_meta()["n_falsified_hypotheses"] == 0
        assert targets == []


# ============================================================
# ⑥ run_adaptive_loop 探索注入 (合成小场, 假执行器)
# ============================================================
class _NullExecutor:
    """飞了但永远零检出 (盲区情景)."""

    def execute_plan(self, plan):
        return []


class _DetectingExecutor:
    """每次执行都回报一条检出 (后验有支撑的情景)."""

    def __init__(self, lon, lat):
        self.lon, self.lat = lon, lat

    def execute_plan(self, plan):
        if not plan.sorties:
            return []
        return [Observation(t=0.0, lon=self.lon, lat=self.lat, count=5, confidence=1.0)]


class _SpyExplorer:
    def __init__(self, targets):
        self.targets = targets
        self.calls = []

    def __call__(self, dist, top_k):
        self.calls.append(top_k)
        return list(self.targets)


def _loop_setup():
    lon = np.round(np.arange(121.0, 122.2, 0.1), 6)  # 12
    lat = np.round(np.arange(30.0, 31.2, 0.1), 6)  # 12
    nlat, nlon = len(lat), len(lon)
    prob = np.zeros((nlat, nlon))
    prob[6, 6] = 0.7
    prob[6, 7] = 0.3
    pf = ProbabilityField(lon=lon, lat=lat, prob=prob, uncertainty=np.ones_like(prob))
    spec = DroneSpec(
        n_drones=1,
        p_detect=0.75,
        p_false_alarm=0.0,
        range_km=400.0,
        cruise_speed_ms=20.0,
        max_wind_ms=12.0,
        endurance_h=3.0,
        swath_width_m=500.0,
        base_lon=121.0,
        base_lat=30.0,
    )
    return pf, spec, lon, lat


class TestLoopExploration:
    def test_no_explore_fn_breaks_on_empty_backward_compat(self):
        """explore_fn=None: 零观测即停 (旧行为逐位保持)."""
        from flotsam_pipeline.adaptive_loop import run_adaptive_loop

        pf, spec, _, _ = _loop_setup()
        result = run_adaptive_loop(
            pf,
            spec,
            executor=_NullExecutor(),
            t_start=0.0,
            max_rounds=5,
            explore_fn=None,
        )
        assert result.n_rounds == 1
        assert result.rounds[0].explored is False
        assert result.observations == []

    def test_zero_detection_triggers_exploration(self):
        """飞了但零检出 → 下一轮切换探索目标; 探索轮不计平台期."""
        from flotsam_pipeline.adaptive_loop import run_adaptive_loop

        pf, spec, _, _ = _loop_setup()
        spy = _SpyExplorer([(3, 3, 1.0), (3, 4, 0.8), (4, 3, 0.6)])
        result = run_adaptive_loop(
            pf,
            spec,
            executor=_NullExecutor(),
            t_start=0.0,
            max_rounds=3,
            explore_fn=spy,
        )
        assert result.n_rounds == 3  # 零检出不 break, 探索续轮
        assert result.rounds[0].explored is False  # 首轮永远先验规划
        assert result.rounds[1].explored is True
        assert result.rounds[2].explored is True
        assert len(spy.calls) == 2
        assert not any(r.plateau for r in result.rounds)  # 探索轮豁免平台期

    def test_exploration_empty_targets_breaks(self):
        """探索目标耗尽 → 空计划 → 停止 (诚实终止, 不空转)."""
        from flotsam_pipeline.adaptive_loop import run_adaptive_loop

        pf, spec, _, _ = _loop_setup()
        spy = _SpyExplorer([])
        result = run_adaptive_loop(
            pf,
            spec,
            executor=_NullExecutor(),
            t_start=0.0,
            max_rounds=5,
            explore_fn=spy,
        )
        assert result.n_rounds == 2
        assert result.rounds[1].explored is True
        assert result.plans[1].sorties == []

    def test_detection_returns_to_exploitation(self):
        """有检出的轮次之后回到 target_fn 开发, 探索器不被调用."""
        from flotsam_pipeline.adaptive_loop import run_adaptive_loop

        pf, spec, lon, lat = _loop_setup()
        spy = _SpyExplorer([(3, 3, 1.0)])
        result = run_adaptive_loop(
            pf,
            spec,
            executor=_DetectingExecutor(lon[6], lat[6]),
            t_start=0.0,
            max_rounds=2,
            explore_fn=spy,
            mass_target=1.01,  # 不可达 → 不因收敛提前停, 专门检验"有检出回开发"
        )
        assert result.n_rounds == 2
        assert all(not r.explored for r in result.rounds)
        assert spy.calls == []
        assert len(result.observations) >= 1


# ============================================================
# ⑦ 预注册 E2E: Δ≈36km 盲区脱离 (孪生实验, 离线合成场)
# ============================================================
class TestTwinExplorationE2E:
    def test_blind_regime_escapes_with_exploration(self, tmp_path, monkeypatch, capsys):
        """预注册判据: Δ≈36km (先验支撑外) exploration=True → n_obs > 0;
        对照 exploration=False 复现 BB 的完全失明 (n_obs == 0).

        只钉稳健部分 (脱离失明); 拦截命中率的胜出依赖搜索预算
        (剂量-响应见 CHANGELOG BC), 不用单种子幸运结果做测试断言.
        """
        from flotsam_pipeline.recovery_validation import run_twin_experiment
        from flotsam_pipeline.sample_data import generate_sample_data

        sample_nc = tmp_path / "sample.nc"
        generate_sample_data(sample_nc, verbose=False)
        monkeypatch.setenv("FLOTSAM_ECCO_NC", str(sample_nc))

        common = dict(
            region_key="yangtze",
            duration_h=24.0,
            rounds=4,
            horizon_h=12.0,
            radii_km=(10.0,),
            n_truth=8000,
            n_random=20,
            truth_source_offset_deg=(0.3, -0.2),
            verbose=False,
        )
        res_on = run_twin_experiment(exploration=True, **common)
        res_off = run_twin_experiment(exploration=False, **common)
        capsys.readouterr()

        # 对照: 纯开发闭环在支撑外完全失明 (BB 结论复现)
        assert res_off["n_observations"] == 0
        assert res_off["meta"]["exploration"] == "none"

        # 预注册: 源假设探索脱离失明
        assert res_on["n_observations"] > 0
        assert res_on["n_explored_rounds"] >= 1
        assert res_on["max_rounds"] == 4
        meta = res_on["meta"]
        assert meta["exploration"] == "source_hypothesis"
        explorer = meta["explorer"]
        assert explorer["n_hypotheses"] == 48  # 4 环 × 12 方向
        assert explorer["n_effective_hypotheses"] > 0
        assert explorer["radii_deg"] == [0.15, 0.25, 0.35, 0.45]
        assert "n_falsified_hypotheses" in explorer
