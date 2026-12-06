"""Wave BL 测试 — 虚警 × 错误先验交集的失效 (负结果, 钉住当前失效行为).

发现: BA-BK 所有回收孪生 DroneSpec.p_false_alarm=0.0 — AW 虚警注入器从未在
回收验证中开启, 但同化层假设 p_fa=0.05、EIG 硬编码 0.05. 虚警鲁棒性只在贝叶斯
公式里建模, 从未被真实注入的虚警测试. 更重要的是, 历史虚警验证 (AW/AX) 都在
**先验正确**前提下进行; 错误先验鲁棒性 (BB/BC/BK) 又在**无虚警**下验证. 两者的
交集 — 虚警 + 源定位误差 — 从未被测过.

BL 改动:
1. run_twin_experiment 增加 sensor_false_alarm (默认 0.0 = 与历史波次逐位一致);
   >0 时把虚警率同时设到三层 (DroneSpec 注入 + 同化 p_false_alarm + EIG
   p_false_alarm), 三层匹配 → 干净检验贝叶斯虚警模型.
2. DroneSimulator 增加 n_false_alarms 计数器 (诊断自证, 不进入观测契约).

预注册剂量-响应 (Δ36km 错位源, 4×3, 种子 1/4/7, BE 生产口径):
  p_fa   观测  虚警  真检出  采信格p≥0.5  R10
  0.00    92    0     92       ~9       0.499
  0.05   113  113      0       26       0.000   ← 悬崖
  0.10   294  294      0       ...      0.000
  0.20   600  600      0       ...      0.000
→ 判读 (负结果): 虚警率一到标定值 0.05, R10 即从 0.499 跌到 0.000. 机制:
  (a) 虚警掩盖'零检出'探索触发 (sum(count)==0 永不成立) → 蜂群困在错误先验;
  (b) 虚警落在偏移先验支撑区, 单条即把格子推到 p≈1.0 → 伪造确认 → 回收区全部
  落在假污染簇. 系统不是'没找到', 而是伪造了一张完整假污染图.

测试分两组:
- 基础设施 (稳定事实, BM 修复后仍须成立): 默认关逐位一致; 注入+计数器生效;
  meta 自证三层虚警率.
- 失效机制 (**钉住当前失效行为** — BM 修复后必须反转本组断言, 届时本测试的
  更新即修复生效的显式证据): 错误先验下, 基线 (p_fa=0) 触发探索并找到真值;
  p_fa=0.05 不触发探索且真检出归零.
"""


class TestBLInfrastructure:
    def test_default_off_bit_identical(self, tmp_path, monkeypatch, capsys):
        """sensor_false_alarm=0.0 (默认) 与不传该参数逐位一致, 无虚警注入."""
        from flotsam_pipeline.recovery_validation import run_twin_experiment
        from flotsam_pipeline.sample_data import generate_sample_data

        sample_nc = tmp_path / "sample.nc"
        generate_sample_data(sample_nc, verbose=False)
        monkeypatch.setenv("FLOTSAM_ECCO_NC", str(sample_nc))

        common = dict(
            region_key="yangtze",
            duration_h=24.0,
            rounds=3,
            n_drones=4,
            horizon_h=12.0,
            radii_km=(10.0,),
            n_truth=8000,
            n_random=20,
            truth_source_offset_deg=(0.3, -0.2),
            seed=1,
            verbose=False,
        )
        default = run_twin_experiment(**common)
        explicit_zero = run_twin_experiment(sensor_false_alarm=0.0, **common)
        capsys.readouterr()

        assert default["n_false_alarms"] == 0
        assert explicit_zero["n_false_alarms"] == 0
        assert explicit_zero["n_observations"] == default["n_observations"]
        assert (
            explicit_zero["hit_rates"]["R=10.0km"]["plan"]
            == default["hit_rates"]["R=10.0km"]["plan"]
        )

    def test_injection_and_counter(self, tmp_path, monkeypatch, capsys):
        """sensor_false_alarm>0 注入虚警: 计数器>0, 观测被抬高, 真检出相应减少."""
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
            n_random=20,
            truth_source_offset_deg=(0.3, -0.2),
            seed=1,
            verbose=False,
            sensor_false_alarm=0.2,
        )
        capsys.readouterr()

        assert res["n_false_alarms"] > 0, "p_fa=0.2 应注入虚警"
        # 虚警与真检出同契约, 计数互斥分解
        assert res["n_false_alarms"] <= res["n_observations"]

    def test_meta_self_attestation(self, tmp_path, monkeypatch, capsys):
        """meta 自证三层虚警率 (注入=同化=EIG) 与注入计数."""
        from flotsam_pipeline.recovery_validation import run_twin_experiment
        from flotsam_pipeline.sample_data import generate_sample_data

        sample_nc = tmp_path / "sample.nc"
        generate_sample_data(sample_nc, verbose=False)
        monkeypatch.setenv("FLOTSAM_ECCO_NC", str(sample_nc))

        res = run_twin_experiment(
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
            sensor_false_alarm=0.1,
        )
        capsys.readouterr()

        m = res["meta"]
        assert m["sensor_p_detect"] == 0.75
        assert m["sensor_false_alarm"] == 0.1
        # 同化/EIG 校准到注入率 (三层匹配)
        assert m["sensor_false_alarm_assimilated"] == 0.1
        assert m["n_false_alarms_injected"] == res["n_false_alarms"]


class TestBLVulnerability:
    """钉住当前失效行为 (BL 负结果). BM 修复后必须反转本组断言."""

    def test_false_alarms_blind_exploration(self, tmp_path, monkeypatch, capsys):
        """错误先验下: 基线触发探索并找到真值; p_fa=0.05 不探索且真检出归零.

        本测试钉住 BL 负结果的机制 — 虚警掩盖'零检出'探索触发. 当前断言的是
        **失效行为**; BM 若修复 (探索触发改后验判据), 本测试将失败, 届时须把
        断言反转为'p_fa=0.05 仍探索且真检出>0', 该更新即修复生效的显式证据.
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
            n_drones=4,
            horizon_h=12.0,
            radii_km=(10.0,),
            n_truth=8000,
            n_random=20,
            truth_source_offset_deg=(0.3, -0.2),
            seed=1,
            verbose=False,
        )
        base = run_twin_experiment(sensor_false_alarm=0.0, **common)
        fa = run_twin_experiment(sensor_false_alarm=0.05, **common)
        capsys.readouterr()

        # 基线 (无虚警): 零检出触发探索, 找到真值羽流
        base_true = base["n_observations"] - base["n_false_alarms"]
        assert base["n_explored_rounds"] >= 1, "基线应触发源假设探索"
        assert base_true > 0, "基线应找到真值 (真检出>0)"

        # p_fa=0.05 (当前失效): 虚警掩盖零检出 → 不探索 → 真检出归零
        fa_true = fa["n_observations"] - fa["n_false_alarms"]
        assert fa["n_false_alarms"] > 0, "p_fa=0.05 应注入虚警"
        assert fa["n_explored_rounds"] == 0, (
            "BL 负结果: 虚警使探索永不触发 (若此断言失败, 说明机制已改变 — "
            "检查是否为 BM 修复生效)"
        )
        assert fa_true == 0, (
            "BL 负结果: 虚警下真检出归零, 系统困在错误先验 (若此断言失败, "
            "说明机制已改变 — 检查是否为 BM 修复生效)"
        )
