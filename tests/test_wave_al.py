"""Wave AL 测试 — 拖伞状态天然风滑实验 (AL1) + 向岸输运参数化 (AL2).

AL1: GDP 浮标的 drogue_lost_date 把每条轨迹自然切成"拖伞在位/脱落"
两段 — 同一浮标、同一海况、只差风滑暴露 → 真实海况下的风滑对照,
零成本闭合 AA 波"浮标≠塑料"偏差的方向性约束.

AL2: 近岸向岸输运参数化 (AB 负结果的物理根源之一): 在海岸带内叠加
指向海岸的法向速度 (波浪平均输运的粗参数化), 默认关闭 bit-identical.

触岸几何探针预验证: u=0.15 m/s, 释放 122.85, 冻结线 ~122.978,
约 23 h 触岸 (48 步 × 1800 s 窗口内); 带宽 25 km 覆盖近岸 3 格.
"""

import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "web_demo"))

from numpy_advector import CurrentField2D  # noqa: E402

T0 = float(pd.Timestamp("2024-06-01").timestamp())


def _uniform_field_val(u=0.10):
    lon = np.linspace(120.0, 126.0, 61)
    lat = np.linspace(29.0, 33.0, 41)
    times = pd.date_range("2024-06-01", periods=48, freq="h").values
    LON, LAT = np.meshgrid(lon, lat)
    ds = xr.Dataset(
        {
            "U": (
                ("lat", "lon", "time"),
                np.full_like(np.repeat(LON[:, :, None], 48, axis=2), u),
            ),
            "V": (
                ("lat", "lon", "time"),
                np.zeros_like(np.repeat(LON[:, :, None], 48, axis=2)),
            ),
        },
        coords={"lon": lon, "lat": lat, "time": times},
    )
    return CurrentField2D(ds)


def _coast_field():
    """向东流 u=0.10, lon>123.0 陆地 (NaN); 0.05° 步长 (触岸几何探针预验证).

    基线: 冻结线 ~122.975 (最近格翻转), 6h/步位移 0.00648° — 粒子在
    冻结线停住但不跨线 → 不触发搁浅. 加 0.05 m/s 向岸速度后单步
    位移 0.00864° → 跨过 123.0 触发搁浅. 这正是参数化设计的边际效应.
    """
    lon = np.linspace(121.5, 124.0, 51)
    lat = np.linspace(30.0, 32.0, 41)
    times = pd.date_range("2024-06-01", periods=60, freq="h").values
    LON, LAT = np.meshgrid(lon, lat)
    U = np.full_like(LON, 0.10)
    V = np.zeros_like(LON)
    U[LON >= 123.0] = np.nan  # 注意 >= : 123.0 恰在格点上
    V[LON >= 123.0] = np.nan
    ds = xr.Dataset(
        {
            "U": (("lat", "lon", "time"), np.repeat(U[:, :, None], 60, axis=2)),
            "V": (("lat", "lon", "time"), np.repeat(V[:, :, None], 60, axis=2)),
        },
        coords={"lon": lon, "lat": lat, "time": times},
    )
    return CurrentField2D(ds)


# ============================================================
# AL1 — 拖伞分段与实验编排
# ============================================================


class TestDrogueSplit:
    def _tracks(self):
        from flotsam_pipeline.external_validation import DrifterTrack

        t = T0 + np.arange(20) * 3600.0

        def mk(did):
            return DrifterTrack(
                drifter_id=did,
                time=t.copy(),
                lon=122.0 + np.arange(20) * 0.01,
                lat=np.full(20, 31.0),
            )

        a = mk("a")
        a.drogue = np.array([True] * 8 + [False] * 12)  # 一段切换
        b = mk("b")
        b.drogue = np.array([False] * 20)  # 全程无拖伞
        c = mk("c")
        c.drogue = None  # 无信息
        return [a, b, c]

    def test_contiguous_runs_split_with_suffix(self):
        from flotsam_pipeline.drogue_windage import split_tracks_by_drogue

        groups = split_tracks_by_drogue(self._tracks(), min_points=5)
        ids = {
            g: sorted(t.drifter_id for t in ts)
            for g, ts in groups.items()
            if g != "n_skipped_no_info"
        }
        assert ids["drogued"] == ["a_d0"]
        assert ids["undrogued"] == ["a_u8", "b"]
        assert groups["n_skipped_no_info"] == 1
        a_seg = next(t for t in groups["undrogued"] if t.drifter_id == "a_u8")
        assert len(a_seg.time) == 12
        assert a_seg.t_start == pytest.approx(T0 + 8 * 3600)

    def test_min_points_filter(self):
        from flotsam_pipeline.drogue_windage import split_tracks_by_drogue

        groups = split_tracks_by_drogue(self._tracks(), min_points=15)
        assert len(groups.get("drogued", [])) == 0  # 8 点段被滤
        assert any(t.drifter_id == "b" for t in groups.get("undrogued", []))

    def test_fetch_url_includes_drogue_when_requested(self, monkeypatch):
        """include_drogue=True 时查询串带 drogue_lost_date 并解析出标志."""
        import json as _json

        import flotsam_pipeline.external_validation as ev

        captured = {}

        class R:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                lost = pd.Timestamp("2024-06-01T10:00:00Z").timestamp()
                payload = {
                    "table": {
                        "columnNames": [
                            "ID",
                            "time",
                            "latitude",
                            "longitude",
                            "drogue_lost_date",
                        ],
                        "rows": [
                            ["x", "2024-06-01T00:00:00Z", 31.0, 122.0, lost],
                            ["x", "2024-06-01T06:00:00Z", 31.01, 122.01, lost],
                            ["x", "2024-06-01T18:00:00Z", 31.02, 122.02, lost],
                            ["y", "2024-06-01T00:00:00Z", 31.5, 122.5, None],
                        ],
                    }
                }
                return _json.dumps(payload).encode()

        def fake_urlopen(req, timeout=None):
            captured["url"] = req.full_url
            return R()

        monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
        tracks = ev.fetch_gdp_drifters(
            120,
            123,
            30,
            32,
            T0,
            T0 + 86400 * 3,
            include_drogue=True,
            min_track_points=1,
        )
        assert "drogue_lost_date" in captured["url"]
        by_id = {t.drifter_id: t for t in tracks}
        assert bool(by_id["x"].drogue[0])  # 丢失前
        assert not bool(by_id["x"].drogue[2])  # 丢失后
        assert by_id["y"].meta.get("drogue_unknown") is True


class TestDrogueExperiment:
    def test_structure_and_honest_small_sample(self):
        """结构完整; 单轨迹小样本时 MW-U p 如实为 None."""
        from flotsam_pipeline.drogue_windage import run_drogue_windage_experiment
        from flotsam_pipeline.external_validation import DrifterTrack

        t = T0 + np.arange(36) * 3600.0
        trk = DrifterTrack(
            drifter_id="z",
            time=t,
            lon=122.0 + np.arange(36) * 0.01,
            lat=np.full(36, 31.0),
        )
        trk.drogue = np.array([True] * 18 + [False] * 18)

        def zero_wind(lat, lon, tt):
            return (
                np.zeros_like(np.atleast_1d(lat).astype(float)),
                np.zeros_like(np.atleast_1d(lon).astype(float)),
            )

        res = run_drogue_windage_experiment(
            _uniform_field_val(),
            [trk],
            wind_uv_fn=zero_wind,
            windage_levels=(0.0, 0.005),
            forecast_h=12.0,
        )
        for g in ("drogued", "undrogued"):
            for w in (0.0, 0.005):
                assert isinstance(res[g][w], list)
        ms = res["comparison"]["median_skill"]
        for w in (0.0, 0.005):
            assert set(ms[w]) == {"drogued", "undrogued", "p"}
            assert ms[w]["p"] is None  # 每组仅 1 样本
        assert "honest_boundary" in res
        assert "NOT plastic" in res["honest_boundary"]

    def test_identical_groups_not_significant(self):
        """同分布两组 → MW-U p 不显著 (>0.05); 最优档结构存在."""
        from flotsam_pipeline.drogue_windage import run_drogue_windage_experiment
        from flotsam_pipeline.external_validation import DrifterTrack

        t = T0 + np.arange(36) * 3600.0
        tracks = []
        for k in range(3):
            trk = DrifterTrack(
                drifter_id=f"z{k}",
                time=t.copy(),
                lon=122.0 + np.arange(36) * 0.01 + k * 0.05,
                lat=np.full(36, 31.0),
            )
            trk.drogue = np.array([True] * 18 + [False] * 18)
            tracks.append(trk)

        res = run_drogue_windage_experiment(
            _uniform_field_val(),
            tracks,
            wind_uv_fn=lambda lat, lon, tt: (
                np.zeros_like(np.atleast_1d(lat).astype(float)),
                np.zeros_like(np.atleast_1d(lon).astype(float)),
            ),
            windage_levels=(0.0,),
            forecast_h=12.0,
        )
        p = res["comparison"]["median_skill"][0.0]["p"]
        assert p is not None and p > 0.05
        assert set(res["comparison"]["optimal_windage"]) == {"drogued", "undrogued"}


# ============================================================
# AL2 — 向岸输运参数化
# ============================================================


class TestOnshoreTransport:
    # 边际几何探针预验证: dt=3600s 基线单步 0.00324°, 从 122.85 走 40 步
    # 到 122.979 — 恰停在冻结线 (最近格翻转 ~122.975) 不跨线 → 不搁浅;
    # +0.03 m/s 向岸速度后单步 0.00420°, 第 ~37 步跨过 123.0 触发搁浅.
    KW = dict(
        start_time=T0, dt=3600.0, num_timesteps=40, save_every=40, p_beach=0.9, seed=42
    )

    @staticmethod
    def _p0(lon0=122.80):
        return xr.Dataset(
            {
                "lon": ("p_id", np.full(60, lon0)),
                "lat": ("p_id", np.linspace(30.5, 31.5, 60)),
                "release_date": (
                    "p_id",
                    np.full(60, pd.Timestamp(T0, unit="s").to_datetime64()),
                ),
            },
            coords={"p_id": np.arange(60, dtype=np.int64)},
        )

    def test_default_off_is_bit_identical_legacy(self):
        from flotsam_pipeline.beaching import advect_with_beaching

        f = _coast_field()
        r1 = advect_with_beaching(f, self._p0(), **self.KW)
        r2 = advect_with_beaching(
            f, self._p0(), onshore_speed_ms=0.0, onshore_band_km=0.0, **self.KW
        )
        assert np.array_equal(r1.lon, r2.lon)
        assert np.array_equal(r1.state, r2.state)

    def test_onshore_increases_beached_fraction(self):
        from flotsam_pipeline.beaching import advect_with_beaching

        f = _coast_field()
        # 默认释放点 122.80: 基线停在冻结线前 (frac 0), 向岸推力跨线 (frac>0)
        base = advect_with_beaching(f, self._p0(), **self.KW)
        onsh = advect_with_beaching(
            f,
            self._p0(),
            onshore_speed_ms=0.03,
            onshore_band_km=25.0,
            **self.KW,
        )
        assert onsh.beached_fraction_final > base.beached_fraction_final

    def test_mass_conservation_ledger_passes(self):
        from flotsam_pipeline.beaching import (
            advect_with_beaching,
            check_mass_conservation,
        )

        f = _coast_field()
        r = advect_with_beaching(
            f,
            self._p0(122.85),
            onshore_speed_ms=0.03,
            onshore_band_km=25.0,
            **self.KW,
        )
        assert check_mass_conservation(r)["conserved"] is True

    def test_far_offshore_particles_unaffected(self):
        """带宽外粒子行为与默认完全一致 (参数只作用于海岸带)."""
        from flotsam_pipeline.beaching import advect_with_beaching

        f = _coast_field()
        kw = {**self.KW, "num_timesteps": 12}
        r1 = advect_with_beaching(f, self._p0(121.8), **kw)
        r2 = advect_with_beaching(
            f, self._p0(121.8), onshore_speed_ms=0.05, onshore_band_km=15.0, **kw
        )
        assert np.array_equal(r1.state, r2.state)


# ============================================================
# AL3 — 向岸参数化接入搁浅验证 + OSPAR 扫描编排
# ============================================================


class TestOnshoreValidationWiring:
    """AL2 参数贯穿 beaching_validation 四层 API."""

    def _campaign(self, monkeypatch, **onshore):
        import flotsam_pipeline.beaching_validation as bv

        from flotsam_pipeline.beach_litter_io import BeachLitterSurvey

        surveys = [
            BeachLitterSurvey(
                beach_id="B_south",
                beach_name="s",
                country="X",
                region="R",
                lon=122.98,
                lat=30.3,
                survey_date="2024-06-01",
                period=2,
                plastic_items=50,
                items_per_100m=50.0,
            ),
            BeachLitterSurvey(
                beach_id="B_mid",
                beach_name="m",
                country="X",
                region="R",
                lon=122.98,
                lat=31.0,
                survey_date="2024-06-01",
                period=2,
                plastic_items=300,
                items_per_100m=300.0,
            ),
            BeachLitterSurvey(
                beach_id="B_north",
                beach_name="n",
                country="X",
                region="R",
                lon=122.98,
                lat=31.7,
                survey_date="2024-06-01",
                period=2,
                plastic_items=100,
                items_per_100m=100.0,
            ),
        ]
        monkeypatch.setattr(bv, "_fetch_ospar", lambda **k: surveys)
        monkeypatch.setattr(bv, "_load_field", lambda **k: _coast_field())
        return bv.run_ospar_beaching_campaign(
            region="R",
            release_bbox=(122.78, 122.82, 30.4, 31.6),
            duration_h=40.0,
            n_particles=120,
            seed=42,
            verbose=False,
            **onshore,
        )

    def test_default_off_meta_and_zero_beaching(self, monkeypatch):
        res = self._campaign(monkeypatch)
        assert res["error"] is None
        assert res["meta"]["onshore_speed_ms"] == 0.0
        assert res["meta"]["onshore_band_km"] == 0.0
        assert res["n_beached"] == 0  # 冻结线几何: 默认不搁浅

    def test_onshore_params_flow_and_change_counts(self, monkeypatch):
        res = self._campaign(monkeypatch, onshore_speed_ms=0.03, onshore_band_km=25.0)
        assert res["error"] is None
        assert res["meta"]["onshore_speed_ms"] == 0.03
        assert res["meta"]["onshore_band_km"] == 25.0
        assert res["n_beached"] > 0  # 向岸推力跨过冻结线
        assert res["ledger_ok"] is True


class TestOnshoreSweep:
    """run_onshore_sweep 编排: 对照不变量 + 结构 + 报告."""

    SPEEDS = (0.0, 0.03)
    BANDS = (25.0, 50.0)

    def _observed(self):
        return {"B_south": 50.0, "B_mid": 300.0, "B_north": 100.0}

    def _beaches(self):
        return [
            {"id": "B_south", "lon": 122.98, "lat": 30.3},
            {"id": "B_mid", "lon": 122.98, "lat": 31.0},
            {"id": "B_north", "lon": 122.98, "lat": 31.7},
        ]

    def _run(self):
        from flotsam_pipeline.onshore_sweep import run_onshore_sweep

        return run_onshore_sweep(
            _coast_field(),
            self._beaches(),
            self._observed(),
            release_bbox=(122.78, 122.82, 30.4, 31.6),
            duration_h=40.0,
            n_particles=120,
            seed=42,
            speeds=self.SPEEDS,
            bands=self.BANDS,
            verbose=False,
        )

    def test_structure_complete_and_ledger_ok(self):
        res = self._run()
        assert len(res["cells"]) == len(self.SPEEDS) * len(self.BANDS)
        for c in res["cells"]:
            assert {
                "speed_ms",
                "band_km",
                "counts",
                "n_beached",
                "frac_beached",
                "rho",
                "p_value",
                "n_common",
                "ledger_ok",
            } <= set(c)
            assert c["ledger_ok"] is True
        assert res["baseline"]["speed_ms"] == 0.0
        assert "honest_boundary" in res
        assert "multiple" in res["honest_boundary"].lower()

    def test_speed_zero_band_only_is_noop_control(self):
        """speed=0 的各 band 对照格结果逐位一致 (band 无速度即无效)."""
        res = self._run()
        zeros = [c for c in res["cells"] if c["speed_ms"] == 0.0]
        assert len(zeros) == len(self.BANDS)
        ref = zeros[0]["counts"]
        assert all(c["counts"] == ref for c in zeros[1:])
        assert all(c["n_beached"] == zeros[0]["n_beached"] for c in zeros)

    def test_onshore_cell_crosses_freeze_line(self):
        """正速度格在近岸释放下产生搁浅 (基线冻结线几何为 0)."""
        res = self._run()
        assert res["baseline"]["n_beached"] == 0
        on = [c for c in res["cells"] if c["speed_ms"] > 0.0]
        assert any(c["n_beached"] > 0 for c in on)

    def test_best_prefers_highest_rho_parsimonious_tiebreak(self):
        """best 取有限 rho 最大者; 平手时取更低速度 (简约原则)."""
        from flotsam_pipeline.onshore_sweep import _pick_best

        cells = [
            {"speed_ms": 0.03, "band_km": 25.0, "rho": 0.5},
            {"speed_ms": 0.02, "band_km": 50.0, "rho": 0.5},
            {"speed_ms": 0.0, "band_km": 25.0, "rho": 0.0},
            {"speed_ms": 0.05, "band_km": 10.0, "rho": None},
        ]
        best = _pick_best(cells)
        assert best is not None
        assert best["speed_ms"] == 0.02  # 同 rho 取低速度

    def test_report_renders_with_caveats(self):
        from flotsam_pipeline.onshore_sweep import render_onshore_sweep_report

        md = render_onshore_sweep_report(self._run())
        assert "向岸" in md and "Spearman" in md
        assert "多重比较" in md  # 扫描选优的统计警告
        assert "诚实边界" in md
        assert "0.03" in md  # 速度档出现在表里

    def test_cli_writes_report(self, tmp_path, monkeypatch):
        import flotsam_pipeline.onshore_sweep as osp

        monkeypatch.setattr(osp, "run_ospar_onshore_sweep", lambda **k: self._run())
        out = tmp_path / "sweep.md"
        rc = osp.main(["--out", str(out)])
        assert rc == 0
        assert out.exists()
        assert "Spearman" in out.read_text(encoding="utf-8")
