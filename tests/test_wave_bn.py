"""Wave BN 测试 — BM 修复后残留假区的形态诊断 (负结果固化).

BN 诊断 (先测量后设计) 的结论, 用固定种子钉住:

1. BM 虚警鲁棒探索触发恢复了'找到真羽流' (R10 0→~88% 基线), 但**没有**剔除
   残留假区: 在标定虚警率 p_fa=0.05 + Δ36km 错位源下, 每个种子 (1/4/7) 都恰有
   1 个回收区几乎不在真值上 (<50 真值粒子 / 25km); 无虚警基线 (p_fa=0.0) 为 0.

2. 这些残留假区**无法用局部判据安全剔除** — 三个候选判据都被证据否定:
   - 孤立格剔除: 残留区是多格簇 (n_cells≥2, 实测 4-7), 不是孤立单格;
   - 新近性/轮次: 残留区跨轮持续被检出 (虚警随复飞/过境落地), 非'轮1化石';
   - count 签名: 真区粒子被消耗后也退化为 count=1, 与纯虚警区不可分.
   任何按这些判据的剔除都会同时误伤真区 — 故本波**不 ship 剔除逻辑**, 只钉住
   边界本身 (负结果), 并把修复方向改正为源归因/输运一致性 (预注册, 即'溯源').

3. `return_artifacts` 诊断钩子契约: 默认关闭 (无 `_artifacts` 键, 逐位不影响既有
   返回); 开启时给出 dist / zones_raw (每区 n_cells/mass_fraction/confidence) /
   truth_lon/truth_lat / observations — 本诊断与后续源归因波共用.

与 BL 的关系: BL 钉住'致盲'失效 (BM 已反转); BN 钉住 BM 修复后**仍开放**的残留
假区边界, 防止后续用一个会误伤真区的弱剔除逻辑'自嗨'通过.
"""

import numpy as np


def _common():
    return dict(
        region_key="yangtze",
        duration_h=24.0,
        rounds=3,
        n_drones=4,
        horizon_h=12.0,
        radii_km=(10.0,),
        n_truth=8000,
        n_random=20,
        truth_source_offset_deg=(0.3, -0.2),
        exploration=True,
        false_alarm_robust_explore=True,  # BM 修复开启
        return_artifacts=True,
        verbose=False,
    )


def _zones_off_truth(res, truth_radius_km=25.0, min_truth=50):
    """返回 res 中'几乎不在真值上'的区 (< min_truth 真值粒子 / 半径内)."""
    from flotsam_pipeline.mission_planner import haversine_km

    art = res["_artifacts"]
    tlons, tlats = art["truth_lon"], art["truth_lat"]
    off = []
    for z in art["zones_raw"]:
        n_near = sum(
            1
            for tl, ta in zip(tlons, tlats)
            if haversine_km(z["lon"], z["lat"], float(tl), float(ta)) <= truth_radius_km
        )
        if n_near < min_truth:
            off.append((z, n_near))
    return off


class TestReturnArtifactsContract:
    def test_default_off_has_no_artifacts_key(self, tmp_path, monkeypatch, capsys):
        from flotsam_pipeline.recovery_validation import run_twin_experiment
        from flotsam_pipeline.sample_data import generate_sample_data

        sample_nc = tmp_path / "sample.nc"
        generate_sample_data(sample_nc, verbose=False)
        monkeypatch.setenv("FLOTSAM_ECCO_NC", str(sample_nc))

        kw = _common()
        kw.pop("return_artifacts")
        res = run_twin_experiment(sensor_false_alarm=0.0, seed=1, **kw)
        capsys.readouterr()
        assert "_artifacts" not in res, "默认不得附加 _artifacts (逐位不影响既有返回)"

    def test_artifacts_fields_present(self, tmp_path, monkeypatch, capsys):
        from flotsam_pipeline.recovery_validation import run_twin_experiment
        from flotsam_pipeline.sample_data import generate_sample_data

        sample_nc = tmp_path / "sample.nc"
        generate_sample_data(sample_nc, verbose=False)
        monkeypatch.setenv("FLOTSAM_ECCO_NC", str(sample_nc))

        res = run_twin_experiment(sensor_false_alarm=0.0, seed=1, **_common())
        capsys.readouterr()
        art = res["_artifacts"]
        assert art["dist"] is not None
        assert len(art["truth_lon"]) == len(art["truth_lat"]) == 8000
        assert len(art["observations"]) == res["n_observations"]
        assert len(art["zones_raw"]) == res["n_zones"]
        for z in art["zones_raw"]:
            assert {
                "zone_id",
                "lon",
                "lat",
                "mass_fraction",
                "confidence",
                "n_cells",
            } <= set(z)


class TestResidualFalseZoneBoundary:
    """BM 修复后仍开放的残留假区边界 (负结果钉住, 防弱剔除自嗨)."""

    def test_baseline_has_no_off_truth_zone(self, tmp_path, monkeypatch, capsys):
        from flotsam_pipeline.recovery_validation import run_twin_experiment
        from flotsam_pipeline.sample_data import generate_sample_data

        sample_nc = tmp_path / "sample.nc"
        generate_sample_data(sample_nc, verbose=False)
        monkeypatch.setenv("FLOTSAM_ECCO_NC", str(sample_nc))

        total_off = 0
        for seed in (1, 4, 7):
            res = run_twin_experiment(sensor_false_alarm=0.0, seed=seed, **_common())
            total_off += len(_zones_off_truth(res))
        capsys.readouterr()
        assert total_off == 0, "无虚警基线不应出现偏离真值的回收区"

    def test_calibrated_false_alarm_leaves_residual_zone(
        self, tmp_path, monkeypatch, capsys
    ):
        from flotsam_pipeline.recovery_validation import run_twin_experiment
        from flotsam_pipeline.sample_data import generate_sample_data

        sample_nc = tmp_path / "sample.nc"
        generate_sample_data(sample_nc, verbose=False)
        monkeypatch.setenv("FLOTSAM_ECCO_NC", str(sample_nc))

        residual_cells = []
        for seed in (1, 4, 7):
            res = run_twin_experiment(sensor_false_alarm=0.05, seed=seed, **_common())
            off = _zones_off_truth(res)
            assert len(off) >= 1, (
                f"seed={seed}: BM 修复后标定虚警率下应仍有 ≥1 个残留偏离真值区 "
                f"(BN 开放边界), 实测 {len(off)}"
            )
            residual_cells.extend(z["n_cells"] for z, _ in off)
        capsys.readouterr()
        # 残留区是多格簇 → 孤立格剔除判据对其无效 (否定 BL 预注册的空间协同方向)
        assert all(
            n >= 2 for n in residual_cells
        ), f"残留假区应均为多格簇 (非孤立单格), 实测 n_cells={residual_cells}"
