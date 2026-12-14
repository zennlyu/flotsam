"""Wave BK 测试 — 预测窗口输运误差 (比 BJ 更根本的失效模式).

BJ 只打破回收阶段的输运一致性 (真值在决策时刻冻结, 巡航观测逐位不变),
隔离的是 mobility 预测. 但现实里输运模型误差同样作用于**预测窗口**: 真值
从源到决策时刻的平流也用错了流场 — 先验对决策时刻分布的预测本身就是错的.
这是更根本的失效模式: 它直接攻击定位 (先验错 → 巡航必须重新搜索), 而不只是
回收几何.

BK 改动 (recovery_validation.py, 在 BJ 之上):
  run_twin_experiment 增加 truth_transport_error_prediction (默认 False = BJ
  口径). True 且 truth_transport_error_ms>0 时, 真值生成 (源→决策时刻) 与
  回收平流 (决策时刻→horizon) 都用同一扰动输运场; 预测/同化/拦截点仍用名义场.

预注册剂量-响应 (Δ36km, 4×3, 种子 1/4/7, 单实现 seed 101, 生产 BE 口径):
  臂                 obs   检出最高p   R10    R10/基线
  baseline A=0.00    92    1.00       0.499   100%
  BJ recov A=0.10    92    1.00       0.453    91%
  BJ recov A=0.20    92    1.00       0.390    78%
  BK full  A=0.10    43    1.00       0.463    93%   ← 判据: 脱离失明 且 R10≥50%
  BK full  A=0.20    18    1.00       0.338    68%
→ 判读: 预测窗口误差先验错位 → 观测大降 (92→43→18), 但 agentic 探索 (BC 源
  假设) 仍把蜂群引到真值羽流, 检出被完全采信 (最高 p≈1.0), 定位鲁棒; 同幅值下
  BK < BJ (A=0.20: 68% vs 78%) — 预测窗口误差伤在定位效率, 比回收窗口误差更根本.

测试只钉稳健结构事实 (不钉单种子幸运值):
- 隔离自证: prediction=True 改变真值生成 — 同 A/同种子下巡航观测数与 BJ 口径
  不同 (BJ 观测冻结, BK 观测随先验错位而变); meta 自证 prediction 开关;
- 定位鲁棒下界: A=0.10 (现实量级) 错误先验下, 检出格后验存在概率最高 ≥0.5
  (检出被采信, 脱离失明) 且 R10 高于随机零分布 P95 (方案非偶然).
"""

import pytest

pytestmark = pytest.mark.slow

import numpy as np


class TestBKPredictionWindowIsolation:
    def test_prediction_flag_changes_truth_generation(
        self, tmp_path, monkeypatch, capsys
    ):
        """prediction=True 改变真值生成: 同 A/同种子下观测数不同于 BJ 口径."""
        from flotsam_pipeline.recovery_validation import run_twin_experiment
        from flotsam_pipeline.sample_data import generate_sample_data

        sample_nc = tmp_path / "sample.nc"
        generate_sample_data(sample_nc, verbose=False)
        monkeypatch.setenv("FLOTSAM_ECCO_NC", str(sample_nc))

        common = dict(
            region_key="yangtze",
            duration_h=24.0,
            rounds=2,
            n_drones=4,
            horizon_h=12.0,
            radii_km=(10.0,),
            n_truth=8000,
            n_random=20,
            truth_source_offset_deg=(0.3, -0.2),
            seed=1,
            verbose=False,
            truth_transport_error_ms=0.2,
            truth_transport_error_seed=101,
        )
        # BJ 口径: 只扰回收窗口 (prediction=False), 观测应冻结
        bj = run_twin_experiment(**common)
        # BK 口径: 预测+回收两窗口都扰 (prediction=True), 真值生成改变
        bk = run_twin_experiment(truth_transport_error_prediction=True, **common)
        capsys.readouterr()

        # meta 自证开关 (同 A/同种子, 唯一变量 = prediction 窗口)
        assert bj["meta"]["truth_transport_error_ms"] == 0.2
        assert bj["meta"]["truth_transport_error_prediction"] is False
        assert bk["meta"]["truth_transport_error_ms"] == 0.2
        assert bk["meta"]["truth_transport_error_prediction"] is True
        # 隔离自证: 预测窗口扰动改变决策时刻真值分布 → 巡航观测数不同
        # (BJ 观测冻结于决策时刻; BK 真值从源起就被扰动输运带走)
        assert bk["n_observations"] != bj["n_observations"], (
            f"预测窗口扰动应改变观测: BK {bk['n_observations']} vs "
            f"BJ {bj['n_observations']}"
        )

    def test_prediction_flag_inert_without_amplitude(
        self, tmp_path, monkeypatch, capsys
    ):
        """amplitude=0 时 prediction 开关无效 (meta 强制记 False), 与基线逐位一致."""
        from flotsam_pipeline.recovery_validation import run_twin_experiment
        from flotsam_pipeline.sample_data import generate_sample_data

        sample_nc = tmp_path / "sample.nc"
        generate_sample_data(sample_nc, verbose=False)
        monkeypatch.setenv("FLOTSAM_ECCO_NC", str(sample_nc))

        common = dict(
            region_key="yangtze",
            duration_h=24.0,
            rounds=2,
            n_drones=4,
            horizon_h=12.0,
            radii_km=(10.0,),
            n_truth=8000,
            n_random=20,
            truth_source_offset_deg=(0.3, -0.2),
            seed=1,
            verbose=False,
            truth_transport_error_ms=0.0,
        )
        base = run_twin_experiment(**common)
        flagged = run_twin_experiment(truth_transport_error_prediction=True, **common)
        capsys.readouterr()

        # amplitude=0 → 无扰动场, prediction 开关被强制记 False (自证)
        assert flagged["meta"]["truth_transport_error_prediction"] is False
        # 与基线逐位一致 (开关是空操作)
        assert flagged["n_observations"] == base["n_observations"]
        assert (
            flagged["hit_rates"]["R=10.0km"]["plan"]
            == base["hit_rates"]["R=10.0km"]["plan"]
        )


class TestBKLocalizationRobustness:
    def test_wrong_prior_still_localizes(self, tmp_path, monkeypatch, capsys):
        """定位鲁棒下界: A=0.10 错误先验下仍脱离失明且拦截优于随机."""
        from flotsam_pipeline.recovery_validation import run_twin_experiment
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
            radii_km=(10.0,),
            n_truth=8000,
            n_random=50,
            truth_source_offset_deg=(0.3, -0.2),
            seed=1,
            verbose=False,
            truth_transport_error_ms=0.10,
            truth_transport_error_seed=101,
            truth_transport_error_prediction=True,
        )
        capsys.readouterr()

        # 脱离失明: 错误先验下 agentic 探索仍找到真值羽流, 检出被采信
        # (预注册判据: 检出格后验存在概率最高 ≥0.5)
        det_p = [d["p_presence"] for d in res["detection_cell_presence"]]
        assert det_p, "错误先验下仍应有检出 (agentic 探索脱离失明)"
        assert max(det_p) >= 0.5, (
            f"检出格后验存在概率最高 {max(det_p):.2f} < 0.5 — 检出未被采信, "
            "定位未脱离失明"
        )
        # 方案非偶然: R10 高于随机零分布 P95
        h = res["hit_rates"]["R=10.0km"]
        assert h["plan"] > h["random_p95"], (
            f"错误先验下拦截方案仍应优于随机: "
            f"plan {h['plan']:.3f} vs 随机P95 {h['random_p95']:.3f}"
        )
