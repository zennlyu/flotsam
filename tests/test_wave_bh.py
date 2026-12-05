"""Wave BH 测试 — 后验期望拦截: 无需真值的成本-拦截权衡 (生产代理).

问题: 生产没有真值, 运营方无法知道"多放一个拦截装置能多拦多少" —
此前 plan_recovery 只给固定 top_k 拦截点, 装置数拍脑袋, 属未检验的隐含
假设, 也是低成本被动回收的核心成本决策.

BH 改动 (最小侵入, recovery.py):
1. _sample_posterior: 从同化后验密度采样粒子 (与 GroundTruthField 同口径);
2. _advect_trajectories: 后验粒子从决策时刻前向平流 (全轨迹, 确定性);
3. expected_interception_tradeoff: 对"前 k 个拦截点"×捕获半径计算期望
   捕获份额 — 平流一次, 逐 k 复用, 全程无需真值;
4. plan_recovery 增加 expected_interception 开关 (默认 False = 生产不额外
   付费), 开启后权衡曲线记入 meta["expected_interception_tradeoff"].

预注册判据 (BH 孪生标定, Δ36km 错位源, seeds 1-7, R5/R10/R15, n=21):
- 相关性: Pearson(后验期望, 真值捕获) = 0.86, Spearman = 0.84 (≥0.7 达标
  → 可作相对排序/成本权衡代理);
- 偏差: 大半径 (R15) 系统性保守 (~0.3-0.5×真值) — 方向安全, 不超卖拦截;
  小半径方差大 (0.4×-7×) — 不宜作绝对承诺;
- 单调性: 期望捕获随装置数 k 单调不减 (seeds 2/4/7 全成立) — 权衡曲线
  行为良好, 可按边际期望增量选装置数.

测试只钉稳健结构事实 (不钉单种子幸运值):
- 捕获份额的集合单调性 (加拦截点只会增捕获 — 数学保证, 防实现回归);
- 后验采样限于密度支撑内、确定性、空后验返回 None;
- plan_recovery 默认不产生权衡 (生产成本防护), 开启后结构自洽 + 随 k 单调;
- JSON 往返不丢权衡 (字符串键契约);
- 孪生端到端: 后验期望与真值逐 (k,R) 对齐, 最大半径保守, Spearman 达标.
"""

import numpy as np


def _dist_field(lon, lat, density, confidence, meta=None):
    from flotsam_pipeline.models import DistributionField

    return DistributionField(
        lon=np.asarray(lon, dtype=np.float64),
        lat=np.asarray(lat, dtype=np.float64),
        density=np.asarray(density, dtype=np.float64),
        confidence=np.asarray(confidence, dtype=np.float64),
        meta=meta or {},
    )


class TestCaptureFractionStructure:
    """捕获份额的集合单调性 — 并集论证, 不依赖平流."""

    def test_empty_points_zero(self):
        from flotsam_pipeline.recovery import capture_fraction

        traj_lon = np.array([[122.0, 122.1], [122.5, 122.6]])
        traj_lat = np.array([[31.0, 31.0], [31.5, 31.5]])
        assert capture_fraction(traj_lon, traj_lat, [], 10.0) == 0.0

    def test_monotone_in_point_set(self):
        """拦截点集 A ⊂ B → capture(B) ≥ capture(A) (fmin  over 更多点)."""
        from flotsam_pipeline.recovery import capture_fraction

        rng = np.random.default_rng(0)
        traj_lon = 122.0 + rng.uniform(-0.5, 0.5, (200, 5))
        traj_lat = 31.0 + rng.uniform(-0.5, 0.5, (200, 5))
        a = [(122.0, 31.0)]
        b = a + [(122.3, 31.2), (121.8, 30.9)]
        for r in (2.5, 10.0, 30.0):
            ca = capture_fraction(traj_lon, traj_lat, a, r)
            cb = capture_fraction(traj_lon, traj_lat, b, r)
            assert cb >= ca, f"R={r}: 加点后捕获不得下降 ({cb} < {ca})"

    def test_full_capture_when_intercept_covers_all(self):
        """拦截点覆盖全部轨迹 → 份额 = 1.0 (口径自检)."""
        from flotsam_pipeline.recovery import capture_fraction

        traj_lon = np.full((50, 3), 122.0)
        traj_lat = np.full((50, 3), 31.0)
        got = capture_fraction(traj_lon, traj_lat, [(122.0, 31.0)], 1.0)
        assert got == 1.0


class TestSamplePosterior:
    def test_empty_density_returns_none(self):
        from flotsam_pipeline.recovery import _sample_posterior

        dist = _dist_field(
            np.array([122.0, 122.1]),
            np.array([31.0, 31.1]),
            np.zeros((2, 2)),
            np.zeros((2, 2)),
        )
        assert _sample_posterior(dist, 100, seed=0) is None

    def test_samples_confined_to_support_and_deterministic(self):
        """采样只落在非零密度格的 ±半格内; 同种子逐位复现."""
        from flotsam_pipeline.recovery import _sample_posterior

        lon = np.array([122.0, 122.1, 122.2])
        lat = np.array([31.0, 31.1])
        density = np.zeros((2, 3))
        density[1, 2] = 1.0  # 唯一支撑格: (122.2, 31.1)
        dist = _dist_field(lon, lat, density, np.ones((2, 3)))

        out1 = _sample_posterior(dist, 500, seed=3)
        out2 = _sample_posterior(dist, 500, seed=3)
        assert out1 is not None
        lons, lats = out1
        assert np.array_equal(lons, out2[0]) and np.array_equal(lats, out2[1])
        assert np.all(np.abs(lons - 122.2) <= 0.05 + 1e-12)
        assert np.all(np.abs(lats - 31.1) <= 0.05 + 1e-12)


class TestPlanRecoveryExpectedInterception:
    """plan_recovery 的 BH 开关: 默认关 (成本防护), 开启后结构自洽."""

    def _two_blob_dist(self, field):
        """在流场水域上造两个相距 >20km 的已确认密度团 (2 个回收区)."""
        from flotsam_pipeline.recovery import _water_mask_from_field

        lon = np.round(np.arange(121.2, 124.8, 0.1), 6)
        lat = np.round(np.arange(29.7, 32.8, 0.1), 6)
        water = _water_mask_from_field(field, lon, lat)
        wy, wx = np.where(water)
        assert len(wy) > 0
        # 取水域格中相距最远的一对作为双团中心
        best = None
        for i in range(0, len(wy), max(1, len(wy) // 40)):
            for j in range(i + 1, len(wy), max(1, len(wy) // 40)):
                d = (lon[wx[i]] - lon[wx[j]]) ** 2 + (lat[wy[i]] - lat[wy[j]]) ** 2
                if best is None or d > best[0]:
                    best = (d, (wy[i], wx[i]), (wy[j], wx[j]))
        _, (y1, x1), (y2, x2) = best
        density = np.zeros((len(lat), len(lon)))
        density[y1, x1] = 0.5
        density[y2, x2] = 0.5
        confidence = np.zeros((len(lat), len(lon)))
        confidence[y1, x1] = 0.9
        confidence[y2, x2] = 0.9
        return _dist_field(lon, lat, density, confidence, {"grid_res_deg": 0.1})

    def _sample_field(self, tmp_path, monkeypatch):
        from flotsam_pipeline.hycom_currents import load_current_field
        from flotsam_pipeline.regions import get_region
        from flotsam_pipeline.sample_data import generate_sample_data

        sample_nc = tmp_path / "sample.nc"
        generate_sample_data(sample_nc, verbose=False)
        monkeypatch.setenv("FLOTSAM_ECCO_NC", str(sample_nc))
        region = get_region("yangtze")
        field, _ = load_current_field(source="ecco", bbox=region.bbox)
        return field

    def test_default_off_no_tradeoff_in_meta(self, tmp_path, monkeypatch):
        """默认 expected_interception=False: meta 无权衡键 (生产不额外付费)."""
        from flotsam_pipeline.recovery import plan_recovery

        field = self._sample_field(tmp_path, monkeypatch)
        dist = self._two_blob_dist(field)
        plan = plan_recovery(
            dist,
            current_field=field,
            t_start=float(field.time[0]),
            horizon_h=6.0,
            cluster_radius_km=15.0,
        )
        assert plan.n_zones >= 1
        assert "expected_interception_tradeoff" not in plan.meta

    def test_opt_in_tradeoff_structure_and_monotone(self, tmp_path, monkeypatch):
        """开启后: 权衡行数=区数, 捕获份额 ∈[0,1], 随 k 单调不减."""
        from flotsam_pipeline.recovery import plan_recovery

        field = self._sample_field(tmp_path, monkeypatch)
        dist = self._two_blob_dist(field)
        plan = plan_recovery(
            dist,
            current_field=field,
            t_start=float(field.time[0]),
            horizon_h=6.0,
            cluster_radius_km=15.0,
            expected_interception=True,
            expected_interception_radii_km=(5.0, 15.0),
            expected_interception_particles=300,
        )
        assert plan.n_zones == 2
        tradeoff = plan.meta["expected_interception_tradeoff"]
        assert len(tradeoff) == plan.n_zones
        assert plan.meta["expected_interception_particles"] == 300
        assert plan.meta["expected_interception_radii_km"] == [5.0, 15.0]
        for i, entry in enumerate(tradeoff, start=1):
            assert entry["k"] == i and entry["intercepts"] == i
            assert set(entry["capture"]) == {"5km", "15km"}
            for v in entry["capture"].values():
                assert 0.0 <= v <= 1.0
        for rkey in ("5km", "15km"):
            vals = [e["capture"][rkey] for e in tradeoff]
            assert all(
                b >= a for a, b in zip(vals, vals[1:])
            ), f"{rkey}: 期望捕获随 k 单调不减被破坏 {vals}"

    def test_json_roundtrip_preserves_tradeoff(self, tmp_path, monkeypatch):
        """字符串键契约: 权衡经 JSON 导出/回读不丢失."""
        from flotsam_pipeline.recovery import (
            plan_recovery,
            recovery_from_json,
            recovery_to_json,
        )

        field = self._sample_field(tmp_path, monkeypatch)
        dist = self._two_blob_dist(field)
        plan = plan_recovery(
            dist,
            current_field=field,
            t_start=float(field.time[0]),
            horizon_h=6.0,
            cluster_radius_km=15.0,
            expected_interception=True,
            expected_interception_radii_km=(10.0,),
            expected_interception_particles=200,
        )
        text = recovery_to_json(plan)
        back = recovery_from_json(text)
        assert (
            back.meta["expected_interception_tradeoff"]
            == plan.meta["expected_interception_tradeoff"]
        )


class TestTwinBHCalibration:
    """孪生端到端: 后验期望代理 vs 真值捕获的标定 (Δ36km, 4×3)."""

    def test_posterior_proxy_calibrated(self, tmp_path, monkeypatch, capsys):
        """逐 (k,R) 对齐、最大半径保守、Spearman 达标、报告节可渲染.

        预注册判据 (多种子标定): 相关 ≥0.7 可作排序代理; R15 保守 (安全方向).
        本测试为单种子 (seed7) 端到端钉方向, 不钉多种子 pooled 数值.
        """
        from flotsam_pipeline.recovery_validation import (
            _bh_pairs,
            render_report,
            run_twin_experiment,
        )
        from flotsam_pipeline.stats import rankdata as _rankdata
        from flotsam_pipeline.sample_data import generate_sample_data

        sample_nc = tmp_path / "sample.nc"
        generate_sample_data(sample_nc, verbose=False)
        monkeypatch.setenv("FLOTSAM_ECCO_NC", str(sample_nc))

        res = run_twin_experiment(
            region_key="yangtze",
            duration_h=24.0,
            rounds=3,
            n_drones=4,
            horizon_h=12.0,
            radii_km=(15.0,),
            n_truth=8000,
            n_random=20,
            truth_source_offset_deg=(0.3, -0.2),
            seed=7,
            expected_interception=True,
            verbose=False,
        )
        capsys.readouterr()

        tradeoff = res["expected_interception_tradeoff"]
        truth_rows = res["expected_interception_truth"]
        assert res["meta"]["expected_interception"] is True
        assert tradeoff and len(tradeoff) == len(truth_rows) == res["n_zones"]

        # 逐 (k, R) 对齐 + 值域
        for e_p, e_t in zip(tradeoff, truth_rows):
            assert e_p["k"] == e_t["k"]
            assert set(e_p["capture"]) == set(e_t["capture"])
            for v in list(e_p["capture"].values()) + list(e_t["capture"].values()):
                assert 0.0 <= v <= 1.0

        # 期望捕获随 k 单调不减 (并集论证, 后验与真值两侧都须成立)
        for rows in (tradeoff, truth_rows):
            for rkey in rows[0]["capture"]:
                vals = [e["capture"][rkey] for e in rows]
                assert all(b >= a - 1e-12 for a, b in zip(vals, vals[1:]))

        # 最大半径保守 (安全方向): 后验期望不得系统性超卖真值
        rmax = max(tradeoff[0]["capture"], key=lambda s: float(s[:-2]))
        post_max_r = [e["capture"][rmax] for e in tradeoff]
        truth_max_r = [e["capture"][rmax] for e in truth_rows]
        assert (
            np.mean(post_max_r) <= np.mean(truth_max_r) + 1e-9
        ), f"R={rmax} 后验期望应保守: {post_max_r} vs 真值 {truth_max_r}"

        # 相关性达标 (预注册 ≥0.7; 单种子样本少, 用 Spearman 更稳健)
        post, truth = _bh_pairs(res)
        assert len(post) >= 4, "至少 2 区 × 2 半径才有标定样本"
        p_arr = np.asarray(post)
        t_arr = np.asarray(truth)
        spearman = float(np.corrcoef(_rankdata(p_arr), _rankdata(t_arr))[0, 1])
        assert spearman >= 0.7, f"Spearman 未达标: {spearman:.3f}"

        # 报告节可渲染且含标定自证
        report = render_report(None, None, twin_bh=res)
        assert "后验期望拦截" in report
        assert "Spearman" in report
        assert "成本-拦截权衡" in report
