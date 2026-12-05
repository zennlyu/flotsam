"""Wave BJ 测试 — 跨输运鲁棒性 (打破孪生'同流场'循环验证).

问题: BA-BH 所有孪生中真值与预测共享同一流场 — 系统从未在输运模型误差
下被验证. 这是最大的假阳性风险: 现实海洋中预报流场必然有误差 (涡位置错、
流速偏差), 回收层的 mobility 预测 (决策时刻前向平流) 对这种误差有多敏感,
决定被动拦截方案在现实中的可信度.

BJ 改动 (最小侵入, recovery_validation.py):
1. perturb_transport_field: 名义场 + 无散度合成涡扰动 (流函数法, 3 模态,
   波长 40-120km, 冻结全时段, 归一到目标 RMS 幅值, 保 NaN);
2. run_twin_experiment 增加 truth_transport_error_ms / _seed (默认 0 = 与
   历史波次逐位一致); >0 时真值从决策时刻的前向平流改用扰动场, 预测/同化/
   拦截点仍用名义场 — 只打破回收阶段输运一致性.

预注册剂量-响应 (Δ36km, 4×3, 种子 1/4/7, 2 扰动实现, 生产 BE 口径):
  A(m/s)  R10均值  基线比   (12h 误差漂移 = A×43.2km)
  0.00    0.499    100%
  0.05    0.464     93%    (≈2km)
  0.10    0.426     85%    (≈4km)   ← 判据1: ≥70% 达标
  0.20    0.347     70%    (≈9km)   ← 判据2: ≥50% 且 >null 达标
  0.40    0.249     50%    (≈17km)  仍 >2× 随机 P95, 无崩塌
→ 判读: mobility 预测对现实量级输运误差稳健 (降级平滑近似线性, 无阶跃);
  巡航观测逐位不变 (隔离的是回收阶段). 稳健≠无影响 — 降级如实报告.

测试只钉稳健结构事实 (不钉单种子幸运值):
- 扰动场构造: ≤0 返回原场; 保 NaN; 确定性 (同种子逐位复现); 幅值归一达标;
  无散度 (数值散度 ≪ 涡度量级);
- 端到端隔离: 扰动只改回收平流 — 巡航观测数逐位不变, 但拦截命中率改变;
- 鲁棒下界: A=0.10 (现实量级) R10 仍高于随机零分布 P95 (方案仍有意义).
"""

import numpy as np


def _load_field(tmp_path, monkeypatch):
    from flotsam_pipeline.hycom_currents import load_current_field
    from flotsam_pipeline.regions import get_region
    from flotsam_pipeline.sample_data import generate_sample_data

    sample_nc = tmp_path / "sample.nc"
    generate_sample_data(sample_nc, verbose=False)
    monkeypatch.setenv("FLOTSAM_ECCO_NC", str(sample_nc))
    region = get_region("yangtze")
    field, _ = load_current_field(source="ecco", bbox=region.bbox)
    return field


class TestPerturbTransportField:
    def test_zero_amplitude_returns_original(self, tmp_path, monkeypatch):
        from flotsam_pipeline.recovery_validation import perturb_transport_field

        field = _load_field(tmp_path, monkeypatch)
        assert perturb_transport_field(field, 0.0, 101) is field
        assert perturb_transport_field(field, -1.0, 101) is field

    def test_preserves_nan_mask_and_deterministic(self, tmp_path, monkeypatch):
        from flotsam_pipeline.recovery_validation import perturb_transport_field

        field = _load_field(tmp_path, monkeypatch)
        p1 = perturb_transport_field(field, 0.2, 101)
        p2 = perturb_transport_field(field, 0.2, 101)
        p3 = perturb_transport_field(field, 0.2, 999)
        # 原场不被修改 (U/V 是拷贝)
        assert p1 is not field
        # NaN 位置保持 (陆地掩码不变)
        assert np.array_equal(np.isnan(p1.U), np.isnan(field.U))
        assert np.array_equal(np.isnan(p1.V), np.isnan(field.V))
        # 同种子逐位复现 (含 NaN 位置, equal_nan=True)
        assert np.array_equal(p1.U, p2.U, equal_nan=True)
        assert np.array_equal(p1.V, p2.V, equal_nan=True)
        # 不同种子 → 不同实现
        assert not np.allclose(p1.U, p3.U, equal_nan=True)

    def test_amplitude_normalized_to_target(self, tmp_path, monkeypatch):
        from flotsam_pipeline.recovery_validation import perturb_transport_field

        field = _load_field(tmp_path, monkeypatch)
        for target in (0.1, 0.3):
            p = perturb_transport_field(field, target, 101)
            du = p.U - field.U
            dv = p.V - field.V
            water = ~np.isnan(field.U)
            rms = float(np.sqrt(np.mean(du[water] ** 2 + dv[water] ** 2)))
            # 归一在全格点做, 水域 RMS 允许 ±15% 容差
            assert abs(rms - target) / target < 0.15, f"RMS {rms} vs 目标 {target}"

    def test_divergence_free(self, tmp_path, monkeypatch):
        from flotsam_pipeline.recovery_validation import perturb_transport_field

        field = _load_field(tmp_path, monkeypatch)
        p = perturb_transport_field(field, 0.3, 101)
        du = p.U[0] - field.U[0]
        dv = p.V[0] - field.V[0]
        lat0 = float(np.nanmean(field.lat))
        dx = field.lon_spacing * 111.32 * np.cos(np.deg2rad(lat0)) * 1000
        dy = field.lat_spacing * 111.32 * 1000
        div = np.zeros_like(du)
        div[1:-1, 1:-1] = (du[1:-1, 2:] - du[1:-1, :-2]) / (2 * dx) + (
            dv[2:, 1:-1] - dv[:-2, 1:-1]
        ) / (2 * dy)
        water = ~np.isnan(du)
        interior = water[1:-1, 1:-1] & ~np.isnan(div[1:-1, 1:-1])
        max_div = float(np.abs(div[1:-1, 1:-1][interior]).max())
        # 无散度: 数值散度应 ≪ 特征涡度量级 (A/L ~ 0.3/50000 = 6e-6)
        assert max_div < 2e-6, f"散度 {max_div} 超无散度容差"


class TestTwinTransportRobustness:
    def test_perturbation_isolated_to_recovery(self, tmp_path, monkeypatch, capsys):
        """扰动只改回收平流: 巡航观测数逐位不变, 拦截命中率改变."""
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
        base = run_twin_experiment(truth_transport_error_ms=0.0, **common)
        pert = run_twin_experiment(
            truth_transport_error_ms=0.2, truth_transport_error_seed=101, **common
        )
        capsys.readouterr()

        # 隔离自证: 巡航观测逐位不变 (真值决策时刻冻结, 扰动只在回收平流)
        assert pert["n_observations"] == base["n_observations"], (
            f"扰动不应改变巡航观测: {pert['n_observations']} vs "
            f"{base['n_observations']}"
        )
        # meta 自证扰动口径
        assert pert["meta"]["truth_transport_error_ms"] == 0.2
        assert pert["meta"]["truth_transport_error_seed"] == 101
        assert base["meta"]["truth_transport_error_ms"] == 0.0
        # 拦截命中率确实改变 (扰动生效, 非空操作)
        assert (
            pert["hit_rates"]["R=10.0km"]["plan"]
            != base["hit_rates"]["R=10.0km"]["plan"]
        )

    def test_realistic_error_still_beats_null(self, tmp_path, monkeypatch, capsys):
        """鲁棒下界: A=0.10 m/s (现实量级, ≈4km 漂移) R10 仍高于随机 P95."""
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
        )
        capsys.readouterr()

        h = res["hit_rates"]["R=10.0km"]
        assert h["plan"] > h["random_p95"], (
            f"现实量级输运误差下拦截方案仍应优于随机: "
            f"plan {h['plan']:.3f} vs 随机P95 {h['random_p95']:.3f}"
        )
