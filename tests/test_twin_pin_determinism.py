"""Wave BV 测试 — 验证报告的"孪生流场可复现性"守卫.

BV 查明的可复现性缺口 (负结果自查, 非自嗨): 验证报告 (recovery_validation)
的孪生实验经 run_twin_experiment → load_current_field(source="ecco") 取流场,
该入口在本地存在 aligned_currents_2d.nc (真实 ECCO 气候态, gitignore, 非入库)
时会**静默改读**它, 否则才用合成样例场. 后果: 同一份代码在"有/无真实 ECCO
场"的机器上生成出**数字不同**的报告 — 报告随环境漂移, 不可复现, 也与
test_wave_* 的合成场口径不一致. (本次 BV 重生成报告时就因本地有真实 ECCO 场
而一度产出与提交版不同的数字, 由此暴露该缺口.)

代码本身是**确定性**的 (固定种子; prior/offset 口径跨进程逐位一致, 本测试
钉住). 问题只在"报告用哪张流场"不确定. BV 修复: _pin_validation_field() 把
报告孪生默认固定到确定性合成样例场 (与测试同口径, 落实孪生文档"离线合成场,
同输入逐位复现"的承诺); 显式 FLOTSAM_ECCO_NC 仍优先.

本测试钉住:
1. _pin_validation_field: 未设 FLOTSAM_ECCO_NC → 生成并指向确定性合成样例场;
   已显式设置 → 不覆盖.
2. 孪生确定性 + 数字钉住: offset 口径 (本次受影响的口径) 连跑两次逐位一致,
   且钉住 n_zones/n_obs/overlap/观测指纹 — 未来若有代码改动改变孪生结果, 本
   测试失败, 强制改动者**有意识地**重生成报告并在 CHANGELOG 说明, 而不是让
   报告与代码悄悄脱节.
"""

import pytest

pytestmark = pytest.mark.slow

import hashlib


def _digest(out):
    """孪生结果指纹: 回收区数 / 观测数 / 错位重叠 / 观测集合哈希."""
    art = out["_artifacts"]
    obs = art["observations"]
    key = sorted(
        (round(o.lon, 6), round(o.lat, 6), o.count, round(o.t, 3)) for o in obs
    )
    ov = out["meta"].get("prior_truth_overlap", {})
    return (
        out["n_zones"],
        len(obs),
        round(ov.get("mass_box_70"), 6),
        hashlib.md5(repr(key).encode()).hexdigest(),
    )


def _synthetic_field(tmp_path, monkeypatch):
    """生成确定性合成样例场并设为 ecco 入口 (与 test_wave_* 同口径)."""
    from flotsam_pipeline.sample_data import generate_sample_data

    nc = tmp_path / "sample_field.nc"
    generate_sample_data(nc, verbose=False)
    monkeypatch.setenv("FLOTSAM_ECCO_NC", str(nc))
    return nc


class TestPinValidationField:
    def test_pins_synthetic_field_when_unset(self, tmp_path, monkeypatch):
        import flotsam_pipeline.recovery_validation as rv

        monkeypatch.delenv("FLOTSAM_ECCO_NC", raising=False)
        monkeypatch.setattr(rv, "REPO_ROOT", tmp_path)
        path = rv._pin_validation_field()
        # 指向生成的确定性合成样例场, 且写回环境变量
        assert path.endswith("validation_sample_field.nc")
        assert (tmp_path / "simulation_output" / "validation_sample_field.nc").exists()
        import os

        assert os.environ["FLOTSAM_ECCO_NC"] == path

    def test_respects_explicit_override(self, tmp_path, monkeypatch):
        import flotsam_pipeline.recovery_validation as rv

        custom = tmp_path / "my_field.nc"
        custom.write_bytes(b"x")  # 存在性不重要, 只验证不被覆盖
        monkeypatch.setenv("FLOTSAM_ECCO_NC", str(custom))
        path = rv._pin_validation_field()
        assert path == str(custom)  # 显式优先, 不改写


class TestTwinDeterminismAndPin:
    """offset 口径 (BV 受影响口径) 的确定性 + 数字钉住守卫."""

    def _run(self):
        from flotsam_pipeline.recovery_validation import run_twin_experiment

        return run_twin_experiment(
            region_key="yangtze",
            duration_h=24.0,
            horizon_h=12.0,
            rounds=2,
            n_truth=3000,
            truth_source_offset_deg=(0.1, -0.07),
            exploration=True,
            return_artifacts=True,
            verbose=False,
        )

    def test_offset_twin_bit_reproducible_and_pinned(
        self, tmp_path, monkeypatch, capsys
    ):
        _synthetic_field(tmp_path, monkeypatch)
        d1 = _digest(self._run())
        d2 = _digest(self._run())
        # 确定性: 同输入两次逐位一致
        assert d1 == d2
        # 数字钉住 (合成样例场, offset Δ≈12km, 2 轮): 若未来代码改动使孪生
        # 结果变化, 此处失败 — 改动者须有意识重生成报告并在 CHANGELOG 说明.
        #
        # 2026-12: E-36 修复 (mission_planner.cluster_targets 种子选择里第二点
        # 经纬度对调) 改变种子顺序 → 航次覆盖略有不同. 影响: 回收区 2 (不变),
        # 检出 23 → 22, overlap70 0.209 (不变); 摘要哈希随之更新.
        n_zones, n_obs, overlap70, obs_hash = d1
        assert n_zones > 0 and n_obs > 0, "offset 口径应非退化 (有检出有回收区)"
        # 钉住结构数字 + 两个已知观测集变体 (两者都逐位可复现, d1 == d2 已断言):
        #   * 参考口径 (macOS arm64 / Linux CPython 3.12): 22 检出;
        #   * Linux CPython 3.11 (GitHub Actions): 23 检出.
        # 该口径有一个检出正好落在判据边界上, 跨解释器/平台的末位差异会翻转它
        # (CPython 3.12 起内置 sum() 对浮点改用补偿求和; 不同平台的 libm/scipy
        # 实现也有末位差). 报告里的数字以参考口径 (22) 为准. 出现第三种变体说明
        # 代码或流场真的变了 —— 必须先查明原因, 再有意更新这里的允许集合.
        assert n_zones == 2
        assert n_obs in (22, 23)
        assert round(overlap70, 3) == 0.209
        assert obs_hash in {
            "d11bfe50800577781f956760c110ebd1",  # 参考口径 (22 检出)
            "06f9281541fb44e0624c7ee80a7ca9a0",  # Linux CPython 3.11 (23 检出)
        }, f"孪生观测集漂移 (未登记的第三种变体): {d1}"


def _km(a, b):
    import numpy as np

    dlat = (a[1] - b[1]) * 111.32
    dlon = (a[0] - b[0]) * 111.32 * np.cos(np.deg2rad(a[1]))
    return float(np.hypot(dlat, dlon))


class TestResidualFalseZoneFieldRobust:
    """BV 一致性自查: 报告固定到合成样例场后, 诚实边界 item6 叙述的**残留假区**
    现象须在该场下仍可复现 (否则报告叙述与其场口径脱节). BN 在真实 ECCO 场诊断
    出"每种子恰 1 个 <50 真值粒子/25km 的回收区"; 本测试钉住该现象在合成样例场
    (报告与测试同口径) 下同样出现 — 残留假区是**场鲁棒**的真实现象, 不是真实
    ECCO 场的偶发. 若未来场/代码改动使假区消失, 此处失败, 强制复核 item6 叙述.
    """

    def test_false_zone_reproduces_on_synthetic_field(
        self, tmp_path, monkeypatch, capsys
    ):
        import numpy as np
        from flotsam_pipeline.recovery_validation import run_twin_experiment

        _synthetic_field(tmp_path, monkeypatch)
        out = run_twin_experiment(
            region_key="yangtze",
            duration_h=24.0,
            horizon_h=12.0,
            rounds=3,
            n_drones=4,
            truth_source_offset_deg=(0.3, -0.2),
            exploration=True,
            sensor_false_alarm=0.05,
            false_alarm_robust_explore=True,
            seed=1,
            return_artifacts=True,
            verbose=False,
        )
        art = out["_artifacts"]
        tl = np.asarray(art["truth_lon"])
        ta = np.asarray(art["truth_lat"])
        zones = art["zones_raw"]
        assert zones, "虚警口径应产生回收区"
        n_false = 0
        for z in zones:
            c = (z["lon"], z["lat"])
            near = int(sum(1 for i in range(len(tl)) if _km(c, (tl[i], ta[i])) <= 25.0))
            n_false += near < 50  # BN 判据: <50 真值粒子/25km = 假区
        assert n_false >= 1, (
            "合成样例场下应复现残留假区 (item6 叙述的场口径一致性); "
            f"实际 {len(zones)} 区中假区数 {n_false}"
        )
