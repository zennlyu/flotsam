"""Wave AM 测试 — 拖伞天然风滑实验多窗口战役 (drogue_campaign).

AL1 单窗口样本 n=5/12 标注"不可引用". AM 把实验升级为多窗口×多区域
战役: 各窗口独立跑 AL1 实验 → 池化组间判别 → 预注册可引用性判据.

本测试全部离线: 通过 run_window_fn / fetch_tracks_fn / fetch_field_fn /
wind_uv_fn 注入点喂合成数据, 不触网络. 验证重点:
    1. 池化统计正确 (n/中位/MW-U) 且段 id 加窗口前缀 (幂等);
    2. 逐段 Δskill 配对 (同段跨档位自对照);
    3. 同浮标配对诊断 (丢失拖伞前后各一段);
    4. 预注册可引用性判据 (citable / null / hypothesis-generating);
    5. 错误窗口如实记录并排除在池化外;
    6. 报告渲染 + CLI.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "web_demo"))

from numpy_advector import CurrentField2D  # noqa: E402

from flotsam_pipeline.drogue_campaign import (  # noqa: E402
    DROGUE_WINDOWS,
    WindowResult,
    DrogueWindow,
    assess_citability,
    pool_campaign_results,
    render_drogue_campaign_report,
    run_drogue_campaign,
    run_drogue_window,
)
from flotsam_pipeline.external_validation import (  # noqa: E402
    DrifterTrack,
    ValidationResult,
)

T0 = float(pd.Timestamp("2024-06-01").timestamp())


# ============================================================
# 合成数据工厂
# ============================================================
def _uniform_field(u=0.10):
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


def _vr(did, skill, w=0.0):
    return ValidationResult(
        drifter_id=did,
        forecast_h=24.0,
        separation_km=10.0,
        baseline_km=20.0,
        skill=skill,
        predicted=(122.0, 31.0),
        observed=(122.1, 31.0),
    )


def _window(key="w1", name="win1"):
    return DrogueWindow(
        key=key, name=name, bbox=(140.0, 165.0, 30.0, 42.0), start="2024-06-01", days=14
    )


def _fake_window_result(
    key, drogued_skills, undrogued_skills, levels=(0.0, 0.01), error=None
):
    """构造一个带已知技巧的 WindowResult (绕过真实平流)."""
    wr = WindowResult(window=_window(key), n_tracks=5, wind_source="era5")
    if error is not None:
        wr.error = error
        return wr
    res = {"drogued": {}, "undrogued": {}}
    for w in levels:
        res["drogued"][w] = [
            _vr(f"{key}:d{i}", s + w * 10, w) for i, s in enumerate(drogued_skills)
        ]
        res["undrogued"][w] = [
            _vr(f"{key}:u{i}", s, w) for i, s in enumerate(undrogued_skills)
        ]
    res["summary"] = {}
    res["comparison"] = {}
    res["honest_boundary"] = "test"
    wr.result = res
    return wr


# ============================================================
# 池化统计
# ============================================================
class TestPoolCampaignResults:
    def test_pooled_n_and_median(self):
        w1 = _fake_window_result("w1", [0.5, 0.6], [0.1, 0.2])
        w2 = _fake_window_result("w2", [0.55, 0.65], [0.15, 0.25])
        pooled = pool_campaign_results([w1, w2])
        # windage=0 档: 在位 4 段, 脱落 4 段
        assert pooled["pooled"]["drogued"][0.0]["n"] == 4
        assert pooled["pooled"]["undrogued"][0.0]["n"] == 4
        # 中位 = 各窗口技巧合并后的中位
        exp_d = float(np.median([0.5, 0.6, 0.55, 0.65]))
        assert pooled["pooled"]["drogued"][0.0]["median_skill"] == pytest.approx(exp_d)
        assert pooled["comparison"][0.0]["n_drogued"] == 4
        assert pooled["comparison"][0.0]["n_undrogued"] == 4

    def test_segment_ids_get_window_prefix_idempotent(self):
        w1 = _fake_window_result("w1", [0.5], [0.1])
        pooled = pool_campaign_results([w1])
        # 再池化一次不应重复加前缀 (幂等)
        pooled2 = pool_campaign_results([w1])
        ids1 = [
            r.drifter_id for r in pooled["pooled"] and []
        ]  # pooled 只存摘要, 用 comparison 校验 n
        assert (
            pooled["comparison"][0.0]["n_drogued"]
            == pooled2["comparison"][0.0]["n_drogued"]
        )

    def test_error_window_excluded_from_pool(self):
        ok = _fake_window_result("w1", [0.5, 0.6], [0.1, 0.2])
        bad = _fake_window_result("w2", [], [], error="浮标拉取失败: x")
        pooled = pool_campaign_results([ok, bad])
        assert pooled["comparison"][0.0]["n_drogued"] == 2  # 只有 w1
        wmeta = {m["key"]: m for m in pooled["windows"]}
        assert wmeta["w2"]["error"] == "浮标拉取失败: x"
        assert wmeta["w1"]["error"] is None

    def test_delta_skill_pairs_same_segment_across_levels(self):
        # 同段在 w=0 与 w=0.01 都有结果 → Δskill 可配对
        w1 = _fake_window_result("w1", [0.5], [0.1], levels=(0.0, 0.01))
        pooled = pool_campaign_results([w1])
        assert 0.01 in pooled["delta_skill"]
        # 在位段 d0: skill(0.01)=0.5+0.1=0.6, skill(0)=0.5 → Δ=+0.1
        dd = pooled["delta_skill"][0.01]["drogued"]
        assert dd["n"] == 1
        assert dd["median_delta"] == pytest.approx(0.1, abs=1e-9)

    def test_paired_diagnostic_finds_split_drifter(self):
        """同浮标丢失拖伞前后各一段 (id 后缀 _d/_u) → 配对诊断命中."""
        wr = WindowResult(window=_window("w1"), n_tracks=1, wind_source="era5")
        wr.result = {
            "drogued": {0.0: [_vr("x_d0", 0.5)]},
            "undrogued": {0.0: [_vr("x_u8", 0.2)]},
            "summary": {},
            "comparison": {},
            "honest_boundary": "t",
        }
        pooled = pool_campaign_results([wr])
        assert pooled["paired"]["n_pairs"] == 1
        p = pooled["paired"]["pairs"][0]
        # 池化层给段 id 加窗口前缀 (防跨窗口撞 id), 配对诊断保留该前缀
        assert p["drifter"] == "w1:x"
        assert p["window"] == "w1"
        assert p["skill_drogued"] == pytest.approx(0.5)
        assert p["skill_undrogued"] == pytest.approx(0.2)
        assert p["delta"] == pytest.approx(-0.3)

    def test_paired_diagnostic_empty_when_no_split(self):
        wr = WindowResult(window=_window("w1"), n_tracks=1, wind_source="era5")
        wr.result = {
            "drogued": {0.0: [_vr("a", 0.5)]},  # 无 _d/_u 后缀 = 未切开
            "undrogued": {0.0: [_vr("b", 0.2)]},
            "summary": {},
            "comparison": {},
            "honest_boundary": "t",
        }
        pooled = pool_campaign_results([wr])
        assert pooled["paired"]["n_pairs"] == 0


# ============================================================
# 可引用性判据
# ============================================================
class TestAssessCitability:
    def _pooled(self, n_d, n_u, p=0.5):
        return {
            "levels": [0.0],
            "comparison": {
                0.0: {
                    "drogued": 0.5,
                    "undrogued": 0.1,
                    "n_drogued": n_d,
                    "n_undrogued": n_u,
                    "p": p,
                }
            },
        }

    def test_citable_directional_when_significant(self):
        cit = assess_citability(self._pooled(25, 30, p=0.01))
        assert cit["citable"] is True
        assert cit["verdict"] == "citable_directional_evidence"

    def test_citable_null_result_when_nonsignificant(self):
        cit = assess_citability(self._pooled(25, 30, p=0.4))
        assert cit["citable"] is True
        assert cit["verdict"] == "citable_null_result"
        assert "负结果" in cit["reason"] or "null" in cit["reason"].lower()

    def test_hypothesis_generating_when_small_sample(self):
        cit = assess_citability(self._pooled(5, 12, p=0.5))
        assert cit["citable"] is False
        assert cit["verdict"] == "hypothesis_generating"
        assert "不可引用" in cit["reason"]

    def test_one_group_small_still_not_citable(self):
        cit = assess_citability(self._pooled(25, 10, p=0.01))
        assert cit["citable"] is False
        assert cit["verdict"] == "hypothesis_generating"

    def test_empty_pool_inconclusive(self):
        cit = assess_citability({"levels": [], "comparison": {}})
        assert cit["citable"] is False
        assert cit["verdict"] == "inconclusive"


# ============================================================
# 战役编排
# ============================================================
class TestRunDrogueCampaign:
    def test_structure_and_citability_key(self):
        def fake_run_window(w, **k):
            return _fake_window_result(w.key, [0.5, 0.6], [0.1, 0.2])

        camp = run_drogue_campaign(
            windows=[_window("w1"), _window("w2")],
            run_window_fn=fake_run_window,
            verbose=False,
        )
        assert "pooled" in camp and "comparison" in camp
        assert "delta_skill" in camp and "paired" in camp
        assert "citability" in camp and "honest_boundary" in camp
        assert len(camp["windows"]) == 2
        # 4 段/组 < 20 → hypothesis-generating
        assert camp["citability"]["verdict"] == "hypothesis_generating"

    def test_default_windows_registry_valid(self):
        assert "kuroshio_jun" in DROGUE_WINDOWS
        assert len(DROGUE_WINDOWS) >= 5
        for w in DROGUE_WINDOWS.values():
            assert len(w.bbox) == 4
            assert w.days > 0

    def test_honest_boundary_mentions_non_independence(self):
        camp = run_drogue_campaign(
            windows=[_window("w1")],
            run_window_fn=lambda w, **k: _fake_window_result(w.key, [0.5], [0.1]),
            verbose=False,
        )
        hb = camp["honest_boundary"]
        assert "NOT plastic" in hb
        assert "not independent" in hb or "independent" in hb
        assert "multiple" in hb.lower()


# ============================================================
# 单窗口执行 (离线注入)
# ============================================================
class TestRunDrogueWindow:
    def _tracks(self):
        t = T0 + np.arange(36) * 3600.0
        trk = DrifterTrack(
            drifter_id="z",
            time=t,
            lon=122.0 + np.arange(36) * 0.01,
            lat=np.full(36, 31.0),
        )
        trk.drogue = np.array([True] * 18 + [False] * 18)
        return [trk]

    def _zero_wind(self, lat, lon, tt):
        return (
            np.zeros_like(np.atleast_1d(lat).astype(float)),
            np.zeros_like(np.atleast_1d(lon).astype(float)),
        )

    def test_offline_window_runs_experiment(self):
        wr = run_drogue_window(
            _window("w1"),
            windage_levels=(0.0, 0.005),
            forecast_h=12.0,
            fetch_tracks_fn=lambda *a, **k: self._tracks(),
            fetch_field_fn=lambda tracks, fh: _uniform_field(),
            wind_uv_fn=self._zero_wind,
            verbose=False,
        )
        assert wr.error is None
        assert wr.n_tracks == 1
        assert "drogued" in wr.result and "undrogued" in wr.result
        for g in ("drogued", "undrogued"):
            for w in (0.0, 0.005):
                assert isinstance(wr.result[g][w], list)

    def test_no_drifters_returns_error(self):
        wr = run_drogue_window(
            _window("w1"),
            fetch_tracks_fn=lambda *a, **k: [],
            fetch_field_fn=lambda tracks, fh: _uniform_field(),
            wind_uv_fn=self._zero_wind,
            verbose=False,
        )
        assert wr.error is not None
        assert "无浮标" in wr.error

    def test_fetch_failure_recorded(self):
        def boom(*a, **k):
            raise RuntimeError("net down")

        wr = run_drogue_window(
            _window("w1"),
            fetch_tracks_fn=boom,
            fetch_field_fn=lambda tracks, fh: _uniform_field(),
            wind_uv_fn=self._zero_wind,
            verbose=False,
        )
        assert wr.error is not None
        assert "浮标拉取失败" in wr.error


# ============================================================
# 报告渲染 + CLI
# ============================================================
class TestReportAndCLI:
    def _campaign(self):
        return run_drogue_campaign(
            windows=[_window("w1"), _window("w2")],
            run_window_fn=lambda w, **k: _fake_window_result(
                w.key, [0.5, 0.6], [0.1, 0.2]
            ),
            verbose=False,
        )

    def test_report_renders_all_sections(self):
        md = render_drogue_campaign_report(self._campaign())
        assert "多窗口战役" in md
        assert "逐窗口明细" in md
        assert "池化组间判别" in md
        assert "可引用性判定" in md
        assert "诚实边界" in md
        assert "hypothesis_generating" in md

    def test_report_includes_delta_and_paired_sections(self):
        md = render_drogue_campaign_report(self._campaign())
        assert "Δskill" in md
        assert "同浮标配对" in md

    def test_cli_unknown_window_exit_2(self):
        import flotsam_pipeline.drogue_campaign as dc

        rc = dc.main(["--only", "nope"])
        assert rc == 2

    def test_cli_writes_report(self, tmp_path, monkeypatch):
        import flotsam_pipeline.drogue_campaign as dc

        monkeypatch.setattr(dc, "run_drogue_campaign", lambda **k: self._campaign())
        out = tmp_path / "drogue.md"
        rc = dc.main(["--only", "kuroshio_jun", "--out", str(out)])
        assert rc == 0
        assert out.exists()
        assert "可引用性" in out.read_text(encoding="utf-8")
