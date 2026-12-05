"""Wave BS 测试 — 残留假区在 observation 级也无安全过滤器 (负结果固化).

BS 承接 BN/BO/BQ: 输运法 (前向重叠 BO、回溯源一致性 BQ) 已被否; BS 检验最后的
攻击面 —— 检出证据本身 (虚警不是真实污染, 无输运史). 两个预注册判据被证据否定:

1. **count 幅值 (zone 级)**: 虚警注入恒 count=1, 故'回收区支撑检出全 count=1 →
   剔除'看似能挑出纯虚警簇. 但混淆矩阵 (p_fa=0.05, 种子 1/4/7, 确认格 15km 聚类)
   显示: 该判据剔除全部假区的同时**误删多数真区** —— 稀疏真区粒子被消耗后也恒
   count=1. 本测试钉住"存在全 count=1 的真区", 即该过滤器不安全 (防后续自嗨重提).

2. **努力归一检出率**: 虚警按 p_fa 每采样点落地, 假区检出率恰落虚警地板
   ≈p_fa=0.05; 稀疏真区同落 0.02-0.08 重叠, 仅致密羽流核心 (0.12-0.52) 可辨.
   按率阈值过滤仍误删真区. (此判据依赖逐格巡航努力, 由 `_artifacts["plans"]` 提供.)

3. `_artifacts["plans"]` 诊断钩子契约: 默认关闭 (无 `_artifacts` 键, 逐位不影响
   既有返回); 开启时给出逐轮 MissionPlan 列表, 供巡航努力计算.

与 BN 的关系: BN 钉住"残留假区存在 + 三个局部判据被否"; BS 钉住"observation 级
两个新判据 (count 幅值 / 努力归一率) 也被否", 残留假区维持开放边界, 待不同机制
(证据质量标注 / 破自强化循环, 预注册后续, 未验证不 ship).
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


def _cluster_confirmed(dist, cluster_km=15.0):
    """确认格 (conf≥0.7) 贪心聚类, 与 identify_recovery_zones 同半径."""
    from flotsam_pipeline.mission_planner import haversine_km

    confirmed = dist.confidence >= 0.7
    ys, xs = np.where(confirmed)
    cells = [
        (int(y), int(x), float(dist.density[y, x]))
        for y, x in zip(ys, xs)
        if dist.density[y, x] > 0
    ]
    cells.sort(key=lambda c: c[2], reverse=True)
    clusters, remaining = [], list(cells)
    while remaining:
        seed = remaining.pop(0)
        slat, slon = float(dist.lat[seed[0]]), float(dist.lon[seed[1]])
        cl = [seed]
        for c in list(remaining):
            if (
                haversine_km(float(dist.lon[c[1]]), float(dist.lat[c[0]]), slon, slat)
                <= cluster_km
            ):
                cl.append(c)
                remaining.remove(c)
        clusters.append(cl)
    return clusters


class TestPlansArtifactContract:
    """BS 新增 `_artifacts['plans']` 诊断钩子 (默认关逐位不变)."""

    def test_plans_present_when_artifacts_on(self, tmp_path, monkeypatch, capsys):
        from flotsam_pipeline.recovery_validation import run_twin_experiment
        from flotsam_pipeline.sample_data import generate_sample_data
        from flotsam_pipeline.models import MissionPlan

        sample_nc = tmp_path / "sample.nc"
        generate_sample_data(sample_nc, verbose=False)
        monkeypatch.setenv("FLOTSAM_ECCO_NC", str(sample_nc))

        res = run_twin_experiment(sensor_false_alarm=0.05, seed=1, **_common())
        capsys.readouterr()
        art = res["_artifacts"]
        assert "plans" in art, "return_artifacts=True 应附加 plans (供努力计算)"
        plans = art["plans"]
        assert isinstance(plans, list) and len(plans) >= 1
        assert all(
            isinstance(p, MissionPlan) for p in plans
        ), "plans 应为逐轮 MissionPlan 列表"

    def test_default_off_has_no_artifacts_key(self, tmp_path, monkeypatch, capsys):
        from flotsam_pipeline.recovery_validation import run_twin_experiment
        from flotsam_pipeline.sample_data import generate_sample_data

        sample_nc = tmp_path / "sample.nc"
        generate_sample_data(sample_nc, verbose=False)
        monkeypatch.setenv("FLOTSAM_ECCO_NC", str(sample_nc))

        kw = _common()
        kw.pop("return_artifacts")
        res = run_twin_experiment(sensor_false_alarm=0.05, seed=1, **kw)
        capsys.readouterr()
        assert "_artifacts" not in res, "默认不得附加 _artifacts (逐位不影响既有返回)"


class TestCountMagnitudeFilterFalsified:
    """'回收区支撑检出全 count=1 → 剔除' 会误删真区 (负结果钉住, 防自嗨重提)."""

    def test_true_zone_with_only_single_count_exists(
        self, tmp_path, monkeypatch, capsys
    ):
        from flotsam_pipeline.recovery_validation import run_twin_experiment
        from flotsam_pipeline.sample_data import generate_sample_data
        from flotsam_pipeline.mission_planner import haversine_km

        sample_nc = tmp_path / "sample.nc"
        generate_sample_data(sample_nc, verbose=False)
        monkeypatch.setenv("FLOTSAM_ECCO_NC", str(sample_nc))

        R_TRUE = 15.0
        misdeleted_any = []
        for seed in (1, 4, 7):
            res = run_twin_experiment(sensor_false_alarm=0.05, seed=seed, **_common())
            art = res["_artifacts"]
            dist = art["dist"]
            obs = art["observations"]
            tlons, tlats = art["truth_lon"], art["truth_lat"]
            lon1d, lat1d = dist.lon, dist.lat

            # 检出按最近格归档 (count 列表)
            obs_cell = {}
            for o in obs:
                if o.count <= 0:
                    continue
                xi = int(np.clip(np.argmin(np.abs(lon1d - o.lon)), 0, len(lon1d) - 1))
                yi = int(np.clip(np.argmin(np.abs(lat1d - o.lat)), 0, len(lat1d) - 1))
                obs_cell.setdefault((yi, xi), []).append(o.count)

            n_true_misdeleted = 0
            for cl in _cluster_confirmed(dist):
                cellset = {(c[0], c[1]) for c in cl}
                is_true = any(
                    haversine_km(float(lon1d[x]), float(lat1d[y]), float(tl), float(ta))
                    <= R_TRUE
                    for y, x in cellset
                    for tl, ta in zip(tlons, tlats)
                )
                if not is_true:
                    continue
                counts = [c for cell in cellset for c in obs_cell.get(cell, [])]
                has_multi = any(c >= 2 for c in counts)
                if not has_multi:
                    n_true_misdeleted += 1  # 全 count=1 的真区 → 该判据会误删
            misdeleted_any.append(n_true_misdeleted)
        capsys.readouterr()

        assert all(n >= 1 for n in misdeleted_any), (
            "每个种子都应存在'全 count=1'的真区, 证明 count 幅值过滤器会误删真区 "
            f"(各种子被误删真区数: {misdeleted_any}). 若此断言失败, 说明稀疏真区不再"
            "退化 count=1, 可重新评估该过滤方向."
        )
