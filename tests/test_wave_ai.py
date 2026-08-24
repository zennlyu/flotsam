"""Wave AI 测试 — 真实掩码场 oracle 对照 + 集合扰动维度扩展.

AI1: run_oracle_check_masked — 陆地掩码场下 numpy(冻结语义) vs
     Parcels(NaN→0 爬行语义) 的触岸终点对照; 排除计数诚实呈现.
AI1b: 真实 HYCOM 小域对照 (网络不可达自动 skip, 仿 N1 模式).
AI2: EnsembleConfig 扰动维度扩展 — 初始位置抖动 (position_jitter_km)
     与释放时间抖动 (release_time_jitter_h), 默认 0 向后兼容.

断言数值经探针预验证 (G4):
- AI1 触岸几何 (0.005° 网格, 岸线 2.9 km, u=0.10 m/s, 12h):
  numpy 冻结 x≈122.052 / Parcels 爬行 x≈122.0547,
  中位分离 0.264 km ≈ 半个格距, n_compared=N.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "web_demo"))


# ============================================================
# 共享构造
# ============================================================

T0 = float(pd.Timestamp("2024-06-01").timestamp())


def _masked_grounding_field():
    """触岸几何: 向东流 u=0.10, lon>122.05 为陆地 (0.005° 步长)."""
    from flotsam_pipeline.numpy_advector import CurrentField2D

    lon = np.linspace(122.00, 122.40, 81)
    lat = np.linspace(30.0, 31.0, 41)
    times = pd.date_range("2024-06-01", periods=25, freq="h").values
    LON, LAT = np.meshgrid(lon, lat)
    U = np.full_like(LON, 0.10)
    V = np.zeros_like(LON)
    U[LON > 122.05] = np.nan
    V[LON > 122.05] = np.nan
    ds = xr.Dataset(
        {
            "U": (("lat", "lon", "time"), np.repeat(U[:, :, None], 25, axis=2)),
            "V": (("lat", "lon", "time"), np.repeat(V[:, :, None], 25, axis=2)),
        },
        coords={"lon": lon, "lat": lat, "time": times},
    )
    return CurrentField2D(ds)


# ============================================================
# AI1 — 掩码场 oracle 对照
# ============================================================


class TestMaskedOracleOffline:
    def test_dt_convergence_masked_mode(self):
        """无 parcels 环境: 掩码场 dt 收敛模式可跑且 meta 如实标注."""
        from flotsam_pipeline.oracle_crossval import run_oracle_check_masked

        res = run_oracle_check_masked(
            _masked_grounding_field(),
            release=(122.02, 30.5),
            t0=T0,
            duration_h=12.0,
            dt_s=1800.0,
            n_particles=12,
            backend="dt-convergence",
        )
        assert res["mode"] == "dt-convergence-masked"
        assert res["n_compared"] == 12
        assert res["separation_km_median"] >= 0.0
        assert (
            "NaN" in res["meta"]["backend_note"] or "nan" in res["meta"]["backend_note"]
        )

    def test_pair_filter_counts_honestly(self):
        """配对过滤器: NaN/越界端点被排除且计数准确."""
        from flotsam_pipeline.oracle_crossval import _pairwise_valid_mask

        la = np.array([122.0, 123.0, np.nan, 124.0])
        lb = np.array([30.0, np.nan, 31.0, 32.0])
        lo_a = np.array([50.0, 51.0, 52.0, np.nan])
        lo_b = np.array([50.1, 51.1, 52.1, 53.1])
        mask = _pairwise_valid_mask(la, lb, lo_a, lo_b)
        assert mask.tolist() == [True, False, False, False]


class TestMaskedOracleCrossmodel:
    """真实跨模型触岸对照 — 需 parcels; 断言值来自探针 (0.264 km 中位)."""

    def setup_method(self):
        from flotsam_pipeline.oracle_crossval import parcels_available

        if not parcels_available():
            pytest.skip("parcels 未安装 — pip install parcels 后运行")

    def test_grounding_semantics_agreement(self):
        from flotsam_pipeline.oracle_crossval import run_oracle_check_masked

        res = run_oracle_check_masked(
            _masked_grounding_field(),
            release=(122.02, 30.5),
            t0=T0,
            duration_h=12.0,
            dt_s=600.0,
            n_particles=50,
        )
        assert res["mode"] == "parcels-crossmodel-masked"
        # 全部粒子有效配对 (该几何下无排除)
        assert res["n_compared"] == res["n_total"]
        assert res["n_excluded_numpy"] == 0
        assert res["n_excluded_parcels"] == 0
        # 探针实测: 冻结 vs 爬行语义差 ≈ 半格 (中位 0.264 km, max 0.273)
        assert res["separation_km_median"] < 0.5
        assert res["separation_km_max"] < 1.0
        assert (
            "freeze" in res["meta"]["honest_boundary"].lower()
            or "crawl" in res["meta"]["honest_boundary"].lower()
        )

    def test_nan_fill_zero_is_explicit_in_meta(self):
        from flotsam_pipeline.oracle_crossval import run_oracle_check_masked

        res = run_oracle_check_masked(
            _masked_grounding_field(),
            release=(122.02, 30.5),
            t0=T0,
            duration_h=6.0,
            dt_s=600.0,
            n_particles=8,
        )
        assert res["meta"].get("nan_fill") == 0.0


class TestRealHycomOracle:
    """AI1b: 真实 HYCOM 小域对照 — 网络不可达自动 skip (N1 模式)."""

    def test_live_hycom_small_domain(self):
        from flotsam_pipeline.hycom_currents import load_current_field
        from flotsam_pipeline.oracle_crossval import (
            parcels_available,
            run_oracle_check_masked,
        )

        if not parcels_available():
            pytest.skip("parcels 未安装")
        try:
            # start_unix=None: 用数据集内"最接近现在且向后有覆盖"的窗口
            field, src_used = load_current_field(
                source="hycom",
                bbox=(122.0, 123.0, 30.5, 31.5),
                start_unix=None,
                duration_h=24.0,
                verbose=False,
            )
        except Exception as e:  # noqa: BLE001 - 网络/服务不可达 → skip
            pytest.skip(f"HYCOM 不可达: {e}")
        assert src_used == "hycom"
        # 释放锚定到数据集实际起点 (ESPC-BEST 是滚动窗口, 不能钉历史时刻)
        t0 = float(field.time[0])
        res = run_oracle_check_masked(
            field,
            release=(122.3, 31.0),
            t0=t0,
            duration_h=12.0,
            dt_s=600.0,
            n_particles=30,
        )
        # 诚实口径: 模式/配对统计存在即可, 数值不锁定 (真实场随时间变化)
        assert res["mode"] == "parcels-crossmodel-masked"
        assert res["n_compared"] >= 0
        assert np.isfinite(res["separation_km_median"])
        assert "honest_boundary" in res["meta"]


# ============================================================
# AI2 — 集合扰动维度扩展
# ============================================================


def _time_varying_field():
    """u 随时间步进变化 (±0.05 m/s 方波) — 释放时刻差异产生终点差异."""
    from flotsam_pipeline.numpy_advector import CurrentField2D

    lon = np.linspace(120.0, 126.0, 61)
    lat = np.linspace(29.0, 33.0, 41)
    times = pd.date_range("2024-06-01", periods=25, freq="h").values
    LON, LAT = np.meshgrid(lon, lat)
    ds = xr.Dataset(
        {
            "U": (
                ("lat", "lon", "time"),
                np.stack(
                    [np.full_like(LON, 0.10 if k % 2 else 0.02) for k in range(25)],
                    axis=2,
                ),
            ),
            "V": (
                ("lat", "lon", "time"),
                np.zeros_like(np.repeat(LON[:, :, None], 25, axis=2)),
            ),
        },
        coords={"lon": lon, "lat": lat, "time": times},
    )
    return CurrentField2D(ds)


def _uniform_field():
    from flotsam_pipeline.numpy_advector import CurrentField2D

    lon = np.linspace(120.0, 126.0, 61)
    lat = np.linspace(29.0, 33.0, 41)
    times = pd.date_range("2024-06-01", periods=25, freq="h").values
    LON, LAT = np.meshgrid(lon, lat)
    ds = xr.Dataset(
        {
            "U": (
                ("lat", "lon", "time"),
                np.full_like(np.repeat(LON[:, :, None], 25, axis=2), 0.10),
            ),
            "V": (
                ("lat", "lon", "time"),
                np.zeros_like(np.repeat(LON[:, :, None], 25, axis=2)),
            ),
        },
        coords={"lon": lon, "lat": lat, "time": times},
    )
    return CurrentField2D(ds)


class TestEnsembleJitterDims:
    KW = dict(
        duration_h=12.0,
        grid_res_deg=0.2,
        bbox=(121.0, 125.0, 30.0, 32.0),
        eddy_diffusivity=10.0,
    )

    @staticmethod
    def _source():
        from flotsam_pipeline.models import ReleaseSource

        return [ReleaseSource(lon=122.0, lat=31.0, n_particles=400, label="s")]

    def test_defaults_zero_backward_compatible(self):
        """新字段默认 0 → 输出与旧配置 bit-identical (退化性质保持)."""
        from flotsam_pipeline.ensemble import EnsembleConfig, build_ensemble
        from flotsam_pipeline.probability_field import build_probability_field

        field = _uniform_field()
        kw = {**self.KW, "windage": 0.01}
        ens_old = build_ensemble(
            field, self._source(), EnsembleConfig(n_members=2), **kw
        )
        ens_new = build_ensemble(
            field,
            self._source(),
            EnsembleConfig(
                n_members=2, position_jitter_km=0.0, release_time_jitter_h=0.0
            ),
            **kw,
        )
        for a, b in zip(ens_old.members, ens_new.members):
            assert np.array_equal(a, b)

    def test_position_jitter_spreads_members(self):
        """位置抖动隔离实验 (其余扰动全零): 成员间概率场出现差异."""
        from flotsam_pipeline.ensemble import EnsembleConfig, build_ensemble

        field = _uniform_field()
        cfg = EnsembleConfig(
            n_members=4,
            windage_rel_spread=0.0,
            diffusivity_rel_spread=0.0,
            position_jitter_km=1.5,
        )
        ens = build_ensemble(field, self._source(), cfg, **self.KW)
        stack = np.stack(ens.members)
        # 完全相同参数下成员应全等 → 抖动是唯一差异源
        assert not np.allclose(stack[0], stack[1])
        assert float(ens.spread.sum()) > 0.0
        assert ens.meta["position_jitter_km"] == 1.5

    def test_time_jitter_shifts_release(self):
        """时间抖动隔离实验: 时变场上仅释放时刻不同的成员产生不同预报."""
        from flotsam_pipeline.ensemble import EnsembleConfig, build_ensemble

        field = _time_varying_field()
        cfg = EnsembleConfig(
            n_members=4,
            windage_rel_spread=0.0,
            diffusivity_rel_spread=0.0,
            release_time_jitter_h=3.0,
        )
        ens = build_ensemble(field, self._source(), cfg, **self.KW)
        stack = np.stack(ens.members)
        assert not np.allclose(stack[0], stack[1])
        assert ens.meta["release_time_jitter_h"] == 3.0

    def test_time_jitter_steady_field_shortens_drift(self):
        """稳态均匀流 + 固定预报窗: 延迟释放 = 更短有效漂移 → 成员仍分化.

        语义自检: 时间抖动的作用机制是"窗内漂移时长"而非流场变化 —
        这正是业务含义 (释放时刻未知 → 分析时刻的漂移距离不确定).
        """
        from flotsam_pipeline.ensemble import EnsembleConfig, build_ensemble

        field = _uniform_field()
        cfg = EnsembleConfig(
            n_members=2,
            windage_rel_spread=0.0,
            diffusivity_rel_spread=0.0,
            release_time_jitter_h=5.0,
        )
        ens = build_ensemble(field, self._source(), cfg, **self.KW)
        assert not np.allclose(ens.members[0], ens.members[1])
        # 概率质量守恒 (每成员归一) 不受抖动影响
        for m in ens.members:
            assert m.sum() == pytest.approx(1.0, abs=1e-9)

    def test_reproducibility_same_seed(self):
        from flotsam_pipeline.ensemble import EnsembleConfig, build_ensemble

        field = _uniform_field()
        cfg = EnsembleConfig(
            n_members=2, position_jitter_km=1.0, release_time_jitter_h=2.0
        )
        e1 = build_ensemble(field, self._source(), cfg, **self.KW)
        e2 = build_ensemble(field, self._source(), cfg, **self.KW)
        for a, b in zip(e1.members, e2.members):
            assert np.array_equal(a, b)

    def test_negative_jitter_rejected(self):
        from flotsam_pipeline.ensemble import EnsembleConfig

        with pytest.raises(ValueError, match="position_jitter_km"):
            EnsembleConfig(position_jitter_km=-0.1)
        with pytest.raises(ValueError, match="release_time_jitter_h"):
            EnsembleConfig(release_time_jitter_h=-1.0)
