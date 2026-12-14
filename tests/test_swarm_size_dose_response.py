"""Wave BF 测试 — 蜂群规模剂量-响应 (匹配总架次预算下的并行 vs 序贯).

问题: 生产口径固定 n_drones=2. 若运营方有更多架次预算, 应"多机少轮"
(并行搜索) 还是"少机多轮" (序贯确认)? 这是低成本被动回收的核心运营
权衡, 但此前无任何证据支撑 2 机默认, 属未检验的隐含假设.

BF 改动 (最小侵入):
1. run_twin_experiment 增加 n_drones 参数 (默认 2 = 生产口径, 后向兼容),
   透传到 DroneSpec.n_drones; n_drones<1 抛 ValueError.
2. 成本自证: 返回 total_sorties (Σ每轮架次) 与 total_flight_km (Σ每轮航程),
   并在 meta 记录 n_drones — 剂量-响应的成本口径, 不再靠外部推算.

预注册竞争假设 (评估先行, 判据固化于此):
- H_parallel: 大蜂群每轮检验更多假设 → 更快初次接触 + 每轮证据更丰富;
- H_sequential: 确认回路需序贯轮次 (检出→复访→确认), 6×2 只有 2 轮应劣势.

孪生实测 (Δ36km 错位源, 匹配 ~12 架次, 种子 1-7, BE 生产口径):
- 2×6 / 4×3 / 6×2 均 7/7 脱离失明、7/7 检出可信、7/7 R15 胜错位先验;
- 但拦截命中分化: 4×3 与 6×2 的 R15 plan ≈0.64-0.66, 2×6 仅 ≈0.13-0.47;
- 6×2 甚至提前收敛 (实飞 10 架次, 均航程 1615km < 2×6 的 ~1859km).
→ H_parallel 成立: 匹配架次预算下, 并行覆盖显著优于序贯深度, 且更省航程.
固定轮次佐证 (Δ36km, seed7, 3 轮): 2/4/6 机检出 3/58/104 — 并行覆盖直接
放大每轮证据量, 是命中分化的机制根因.

测试只钉稳健结构事实 (不钉单种子幸运值):
- n_drones<1 抛错 (参数防护);
- 成本自证字段存在且自洽 (total_sorties ≤ n_drones×rounds, km>0, meta 记录);
- 固定轮次: 更多并行机 → 严格更多检出 (并行覆盖优势, 3 vs 58 量级);
- 匹配架次: 4×3 的 R15 plan 严格高于 2×6, 且两者都脱离失明/检出可信/
  胜错位先验 (H_parallel 的端到端证据).
"""

import pytest

pytestmark = pytest.mark.slow


class TestNDronesParam:
    def test_n_drones_below_one_raises(self):
        """n_drones 须 ≥1: 0/负数在加载洋流前即抛 ValueError."""
        import pytest

        from flotsam_pipeline.recovery_validation import run_twin_experiment

        with pytest.raises(ValueError, match="n_drones"):
            run_twin_experiment(n_drones=0, verbose=False)
        with pytest.raises(ValueError, match="n_drones"):
            run_twin_experiment(n_drones=-3, verbose=False)


class TestCostSelfAttestationAndParallelCoverage:
    def test_fixed_rounds_more_drones_more_detections(
        self, tmp_path, monkeypatch, capsys
    ):
        """固定 3 轮: 并行机数 2→4 严格放大检出量 (并行覆盖优势).

        同时自证成本口径: total_sorties/total_flight_km 存在且自洽,
        meta 如实记录 n_drones. 孪生实测 seed7: 2机=3 检出, 4机=58 检出.
        """
        from flotsam_pipeline.recovery_validation import run_twin_experiment
        from flotsam_pipeline.sample_data import generate_sample_data

        sample_nc = tmp_path / "sample.nc"
        generate_sample_data(sample_nc, verbose=False)
        monkeypatch.setenv("FLOTSAM_ECCO_NC", str(sample_nc))

        common = dict(
            region_key="yangtze",
            duration_h=24.0,
            rounds=3,
            horizon_h=12.0,
            radii_km=(15.0,),
            n_truth=8000,
            n_random=20,
            truth_source_offset_deg=(0.3, -0.2),
            seed=7,
            verbose=False,
        )
        res_2 = run_twin_experiment(n_drones=2, **common)
        res_4 = run_twin_experiment(n_drones=4, **common)
        capsys.readouterr()

        # 成本自证字段存在且自洽
        for res, nd in ((res_2, 2), (res_4, 4)):
            assert res["meta"]["n_drones"] == nd
            assert "total_sorties" in res and "total_flight_km" in res
            assert res["total_sorties"] >= 0
            assert res["total_sorties"] <= nd * 3, "架次不得超过 机数×轮数"
            assert res["total_flight_km"] > 0.0

        # 预注册: 固定轮次下并行覆盖放大证据量 (3 vs 58 量级, 留足裕度)
        assert (
            res_4["n_observations"] > res_2["n_observations"]
        ), f"4 机并行应检出更多: {res_4['n_observations']} vs {res_2['n_observations']}"


class TestMatchedBudgetParallelAdvantage:
    def test_matched_sorties_parallel_beats_sequential(
        self, tmp_path, monkeypatch, capsys
    ):
        """匹配 ~12 架次: 4×3 (并行) R15 拦截命中严格高于 2×6 (序贯).

        H_parallel 的端到端证据. 两者都须脱离失明、检出可信、胜错位先验
        (规则 v2). 孪生实测 seed7: 2×6 plan=0.278, 4×3 plan=0.643 — 量级差.
        只钉稳健方向 (4×3 > 2×6), 不钉具体命中值以免单种子假阳性.
        """
        from flotsam_pipeline.recovery_validation import run_twin_experiment
        from flotsam_pipeline.sample_data import generate_sample_data

        sample_nc = tmp_path / "sample.nc"
        generate_sample_data(sample_nc, verbose=False)
        monkeypatch.setenv("FLOTSAM_ECCO_NC", str(sample_nc))

        common = dict(
            region_key="yangtze",
            duration_h=24.0,
            horizon_h=12.0,
            radii_km=(15.0,),
            n_truth=8000,
            n_random=20,
            truth_source_offset_deg=(0.3, -0.2),
            seed=7,
            verbose=False,
        )
        res_seq = run_twin_experiment(rounds=6, n_drones=2, **common)  # 2×6
        res_par = run_twin_experiment(rounds=3, n_drones=4, **common)  # 4×3
        capsys.readouterr()

        # 预注册: 两者都脱离失明且检出可信 (BE 生产口径保持)
        for res in (res_seq, res_par):
            assert res["n_observations"] > 0, "匹配预算下不应失明"
            det_p = [d["p_presence"] for d in res["detection_cell_presence"]]
            assert det_p and max(det_p) >= 0.5, f"检出应被采信: {det_p}"

        # 预注册: 两者都胜错位先验 (溯源价值保持)
        h_seq = res_seq["hit_rates"]["R=15.0km"]
        h_par = res_par["hit_rates"]["R=15.0km"]
        assert h_seq["plan"] > h_seq["prior_top"]
        assert h_par["plan"] > h_par["prior_top"]

        # 预注册 (H_parallel 核心): 匹配架次下并行覆盖命中更高
        assert (
            h_par["plan"] > h_seq["plan"]
        ), f"4×3 并行应优于 2×6 序贯: plan {h_par['plan']:.3f} vs {h_seq['plan']:.3f}"
