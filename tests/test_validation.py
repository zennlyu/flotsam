"""漂移预测对外验证 (NOAA 浮标 / 战役统计).

从 test_pipeline.py 按领域拆出 (E-31): 一个文件 = 一个领域,
便于并行修改.
"""

"""Flotsam agentic pipeline 测试.

覆盖五层模块的核心行为 + 端到端冒烟测试 (合成流场, 不依赖 ECCO 数据文件).
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

REPO_ROOT = Path(__file__).parent.parent

from flotsam_pipeline.numpy_advector import CurrentField2D, advect_2d  # noqa: E402

from flotsam_pipeline.assimilation import assimilate  # noqa: E402
from flotsam_pipeline.bayes_assimilation import (  # noqa: E402
    _prior_presence_prob,
    assimilate_bayesian,
    surveyed_mask,
)
from flotsam_pipeline.eig_planner import (  # noqa: E402
    binary_entropy,
    cell_eig,
    select_eig_targets,
)
from flotsam_pipeline.adaptive_loop import (  # noqa: E402
    high_value_cells,
    mass_covered,
    run_adaptive_loop,
)
from flotsam_pipeline.drone_simulator import (  # noqa: E402
    DroneSimulator,
    GroundTruthField,
)
from flotsam_pipeline.mission_planner import (  # noqa: E402
    cluster_targets,
    plan_mission,
    plan_sortie,
    select_target_cells,
)
from flotsam_pipeline.models import (  # noqa: E402
    DroneSpec,
    Observation,
    ProbabilityField,
    ReleaseSource,
)
from flotsam_pipeline.probability_field import build_probability_field  # noqa: E402
from flotsam_pipeline.report import generate_report  # noqa: E402
from flotsam_pipeline.plan_io import (  # noqa: E402
    SCHEMA,
    plan_from_dict,
    plan_from_json,
    plan_to_dict,
    plan_to_json,
)
from flotsam_pipeline.wind import get_wind_uv_fn  # noqa: E402


from tests.pipeline_helpers import (
    START,
    START_S,  # noqa: E402
    make_current_field,
)


class TestBenchmark:
    def test_all_cases_pass(self):
        """6 个解析解标准案例全部通过."""
        from flotsam_pipeline.benchmark import run_benchmark

        results = run_benchmark()
        assert len(results) == 6
        for r in results:
            assert r["pass"], f"{r['name']}: {r['metric']} = {r['value']} {r['unit']}"

    def test_scorecard_renders(self):
        from flotsam_pipeline.benchmark import render_scorecard, run_benchmark

        md = render_scorecard(run_benchmark())
        assert "总分: 6/6 通过" in md
        assert "| uniform_flow |" in md


class TestExternalValidation:
    def test_haversine(self):
        from flotsam_pipeline.external_validation import haversine_km

        # 1 度纬度 ≈ 111.32 km
        d = haversine_km(122.0, 31.0, 122.0, 32.0)
        assert abs(d - 111.32) < 1.0
        # 同点 = 0
        assert haversine_km(122.0, 31.0, 122.0, 31.0) == 0.0

    def test_score_prediction_perfect(self):
        """预测命中观测 → 分离 0, 技巧 1."""
        from flotsam_pipeline.external_validation import (
            DrifterTrack,
            score_prediction,
        )

        track = DrifterTrack(
            drifter_id="t",
            time=np.array([0.0, 3600.0, 7200.0]),
            lon=np.array([122.0, 122.1, 122.2]),
            lat=np.array([31.0, 31.0, 31.0]),
        )
        # 预测 = 2h 后的观测位置
        obs_lon, obs_lat = track.position_at(7200.0)
        res = score_prediction(track, (obs_lon, obs_lat), forecast_h=2.0)
        assert res.separation_km < 1e-6
        assert abs(res.skill - 1.0) < 1e-6

    def test_score_prediction_skill_bounds(self):
        """技巧评分: 原地不动预测 → skill=0; 反向 → 负."""
        from flotsam_pipeline.external_validation import (
            DrifterTrack,
            score_prediction,
        )

        track = DrifterTrack(
            drifter_id="t",
            time=np.array([0.0, 3600.0]),
            lon=np.array([122.0, 122.2]),
            lat=np.array([31.0, 31.0]),
        )
        # 预测原地不动 (起点) → 分离 = 基线 → skill = 0
        res = score_prediction(track, (122.0, 31.0), forecast_h=1.0)
        assert abs(res.skill) < 1e-6
        assert res.separation_km > 0

    def test_synthetic_drifters_generated(self):
        """合成孪生: 生成非空轨迹, 时间升序, 位置有限."""
        from flotsam_pipeline.external_validation import make_synthetic_drifters

        field = make_current_field()
        tracks = make_synthetic_drifters(
            field,
            n_drifters=6,
            duration_h=24.0,
            lon_range=(121.5, 123.5),
            lat_range=(30.5, 32.5),
            seed=5,
        )
        assert len(tracks) > 0
        for tr in tracks:
            assert len(tr.time) >= 3
            assert np.all(np.diff(tr.time) > 0)  # 升序
            assert np.all(np.isfinite(tr.lon)) and np.all(np.isfinite(tr.lat))

    def test_validate_against_drifters(self):
        """端到端: 合成浮标 → 预测 → 评分, 产出有效结果."""
        from flotsam_pipeline.external_validation import (
            make_synthetic_drifters,
            validate_against_drifters,
        )

        field = make_current_field()
        tracks = make_synthetic_drifters(
            field,
            n_drifters=5,
            duration_h=24.0,
            lon_range=(121.5, 123.5),
            lat_range=(30.5, 32.5),
            seed=9,
        )
        results = validate_against_drifters(field, tracks, forecast_h=12.0)
        assert len(results) > 0
        for r in results:
            assert r.separation_km >= 0
            assert np.isfinite(r.skill)

    def test_validation_report_renders(self):
        from flotsam_pipeline.external_validation import (
            ValidationResult,
            render_validation_report,
        )

        results = [
            ValidationResult("a", 24.0, 5.0, 20.0, 0.75, (122.0, 31.0), (122.1, 31.0)),
            ValidationResult("b", 24.0, 10.0, 10.0, 0.0, (122.0, 31.0), (122.2, 31.0)),
        ]
        md = render_validation_report(results, "测试源", "测试区域")
        assert "验证浮标数：**2**" in md
        assert "平均技巧评分" in md
        assert "| a |" in md

    def test_empty_results_report(self):
        from flotsam_pipeline.external_validation import render_validation_report

        md = render_validation_report([], "空源")
        assert "无有效验证样本" in md


class TestGdpDrifterFetch:
    """fetch_gdp_drifters — ERDDAP 查询格式与解析 (离线, monkeypatch 网络)"""

    def _mock_urlopen(self, monkeypatch, payload, captured):
        import urllib.request

        class FakeResp:
            def __init__(self, data):
                self._data = data

            def read(self):
                return self._data

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def fake_urlopen(req, timeout=None):
            captured["url"] = req.full_url
            import json

            return FakeResp(json.dumps(payload).encode("utf-8"))

        monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    def test_query_url_encodes_operators_no_parens(self, monkeypatch):
        """操作符 URL 编码 (%3E%3D), 无括号, time 为秒."""
        from flotsam_pipeline.external_validation import fetch_gdp_drifters

        captured = {}
        self._mock_urlopen(monkeypatch, {"table": {"rows": []}}, captured)
        fetch_gdp_drifters(120.0, 126.0, 29.0, 33.5, 1.7e9, 1.7e9 + 86400)
        url = captured["url"]
        assert "%3E%3D" in url and "%3C%3D" in url  # >= <= 已编码
        assert ">=" not in url and "<=" not in url  # 无原始操作符
        assert "(" not in url.split("?")[1]  # 约束无括号
        assert "time%3E%3D1700000000" in url  # 秒, 非天
        assert "latitude%3C%3D33.5000" in url  # 0.5° 边界不能被收成整数

    def test_parses_iso_time_and_groups_tracks(self, monkeypatch):
        """ISO-8601 时间解析 + 按 ID 分组为轨迹."""
        from flotsam_pipeline.external_validation import fetch_gdp_drifters

        rows = []
        for i in range(25):  # 一条浮标 25 个点 (>= min_track_points=20)
            rows.append(
                ["123", f"2024-06-01T{i % 24:02d}:00:00Z", 30.0 + i * 0.01, 122.0]
            )
        captured = {}
        self._mock_urlopen(monkeypatch, {"table": {"rows": rows}}, captured)
        tracks = fetch_gdp_drifters(120.0, 126.0, 29.0, 33.5, 0.0, 2e9)
        assert len(tracks) == 1
        t = tracks[0]
        assert t.drifter_id == "123"
        assert len(t.time) == 25
        # ISO 2024-06-01T00:00:00Z = 1717200000
        assert abs(t.time.min() - 1717200000.0) < 1.0
        assert np.all(np.diff(t.time) >= 0)  # 按时间排序

    def test_short_tracks_filtered(self, monkeypatch):
        from flotsam_pipeline.external_validation import fetch_gdp_drifters

        rows = [["9", "2024-06-01T00:00:00Z", 30.0, 122.0]] * 5  # 仅 5 点
        captured = {}
        self._mock_urlopen(monkeypatch, {"table": {"rows": rows}}, captured)
        tracks = fetch_gdp_drifters(120.0, 126.0, 29.0, 33.5, 0.0, 2e9)
        assert tracks == []

    def test_http_404_returns_empty(self, monkeypatch):
        """ERDDAP 无匹配返回 404 → 空列表 (非异常)."""
        import urllib.error
        import urllib.request

        from flotsam_pipeline.external_validation import fetch_gdp_drifters

        def fake_urlopen(req, timeout=None):
            raise urllib.error.HTTPError(req.full_url, 404, "no match", {}, None)

        monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
        assert fetch_gdp_drifters(120.0, 126.0, 29.0, 33.5, 0.0, 2e9) == []


class TestValidationCampaign:
    """validation_campaign — 统计与报告渲染 (离线, 不碰网络)"""

    def _results(self):
        from flotsam_pipeline.external_validation import ValidationResult

        return [
            ValidationResult("a", 24.0, 10.0, 50.0, 0.8, (0, 0), (0, 0)),
            ValidationResult("b", 24.0, 20.0, 40.0, 0.5, (0, 0), (0, 0)),
            ValidationResult("c", 24.0, 30.0, 2.0, -14.0, (0, 0), (0, 0)),  # 近静止
        ]

    def _campaign_result(self):
        from flotsam_pipeline.validation_campaign import Campaign, CampaignResult

        camp = Campaign(
            key="test",
            name="测试海域",
            bbox=(120.0, 125.0, 30.0, 33.0),
            start="2024-06-01",
        )
        cr = CampaignResult(campaign=camp, n_drifters=3)
        cr.currents_only = self._results()
        return cr

    def test_median_skill_robust_to_near_stationary(self):
        """近静止浮标 (skill→−∞) 拉低均值但不影响中位."""
        cr = self._campaign_result()
        _, mean_skill, _ = cr.co_stats
        assert mean_skill < 0  # 均值被 -14 拖负
        assert cr.co_median_skill == pytest.approx(0.5)  # 中位稳健

    def test_empty_result_stats_nan(self):
        from flotsam_pipeline.validation_campaign import Campaign, CampaignResult

        camp = Campaign(key="e", name="空", bbox=(0, 1, 0, 1), start="2024-01-01")
        cr = CampaignResult(campaign=camp, n_drifters=0)
        sep, skill, pos = cr.co_stats
        assert np.isnan(sep) and np.isnan(skill) and np.isnan(pos)
        assert np.isnan(cr.co_median_skill)

    def test_report_renders_median_and_detail(self):
        from flotsam_pipeline.validation_campaign import render_campaign_report

        md = render_campaign_report([self._campaign_result()], forecast_h=24.0)
        assert "中位技巧" in md
        assert "逐浮标明细" in md
        assert "| a |" in md
        assert "近静止" in md or "分母" in md  # 方法论注释

    def test_report_handles_error_campaign(self):
        from flotsam_pipeline.validation_campaign import (
            Campaign,
            CampaignResult,
            render_campaign_report,
        )

        camp = Campaign(
            key="bad", name="失败海域", bbox=(0, 1, 0, 1), start="2024-01-01"
        )
        cr = CampaignResult(campaign=camp, n_drifters=0, error="无浮标")
        md = render_campaign_report([cr])
        assert "无浮标" in md

    def test_campaigns_in_glby_window(self):
        """所有预置战役的窗口落在 GLBy0.08 存档 (2018-12 ~ 2024-09) 内."""
        from flotsam_pipeline.validation_campaign import CAMPAIGNS

        for key, c in CAMPAIGNS.items():
            start = pd.Timestamp(c.start)
            end = start + pd.Timedelta(days=c.days)
            assert start >= pd.Timestamp("2018-12-04"), f"{key}: 早于存档起点"
            assert end <= pd.Timestamp("2024-09-05"), f"{key}: 晚于存档终点"


class TestEstuarySelfcheck:
    """run_estuary_selfcheck — 目标河口合成孪生自洽性检查 (离线)"""

    def test_selfcheck_runs_offline(self, monkeypatch):
        """monkeypatch 流场后离线可跑, 返回每区域验证结果."""
        import flotsam_pipeline.validation_campaign as vc

        field = make_current_field()
        monkeypatch.setattr(vc, "CACHE_DIR", None)
        import flotsam_pipeline.hycom_currents as hc

        monkeypatch.setattr(
            hc,
            "load_current_field",
            lambda source="hycom", bbox=None, **kw: (field, "mock"),
        )
        # 也 patch validation_campaign 内部 import 的 load_current_field
        out = vc.run_estuary_selfcheck(
            region_keys=["yangtze"], forecast_h=12.0, n_drifters=6, verbose=False
        )
        assert "yangtze" in out
        # 均匀流场下合成孪生应产生有效验证结果
        assert len(out["yangtze"]) > 0
        for r in out["yangtze"]:
            assert np.isfinite(r.separation_km)

    def test_selfcheck_default_regions(self):
        """默认检查 yangtze + pearl."""
        import flotsam_pipeline.validation_campaign as vc
        import inspect

        src = inspect.getsource(vc.run_estuary_selfcheck)
        assert "yangtze" in src and "pearl" in src


class TestLeadtimeStudy:
    """run_leadtime_study — 预报时长敏感性 (离线, monkeypatch 网络)"""

    def test_leadtime_study_offline(self, monkeypatch):
        """monkeypatch 浮标+流场后离线可跑, 返回各 lead time 结果."""
        import flotsam_pipeline.validation_campaign as vc
        from flotsam_pipeline.external_validation import DrifterTrack

        # 合成一条 96h 轨迹 (足够 72h lead)
        t0 = 1717200000.0
        n = 49  # 每 2h 一个点
        track = DrifterTrack(
            drifter_id="lt1",
            time=t0 + np.arange(n) * 7200.0,
            lon=130.0 + np.arange(n) * 0.02,
            lat=32.0 + np.arange(n) * 0.01,
            meta={"source": "mock"},
        )
        monkeypatch.setattr(vc, "fetch_gdp_drifters", lambda *a, **k: [track])

        field = make_current_field()
        import flotsam_pipeline.hycom_currents as hc

        # 构造覆盖轨迹的 mock 历史流场 Dataset
        import xarray as xr

        lon = np.linspace(128, 134, 31)
        lat = np.linspace(30, 35, 31)
        times = pd.date_range("2024-06-01", periods=49, freq="2h").values
        U = np.full((49, 31, 31), 0.3)
        V = np.full((49, 31, 31), 0.1)
        ds = xr.Dataset(
            {"U": (["time", "lat", "lon"], U), "V": (["time", "lat", "lon"], V)},
            coords={"lon": lon, "lat": lat, "time": times},
        )
        monkeypatch.setattr(vc, "fetch_hycom_historical", lambda *a, **k: ds)

        camp = vc.Campaign(
            key="lt",
            name="leadtime测试",
            bbox=(128.0, 134.0, 30.0, 35.0),
            start="2024-06-01",
            days=7,
        )
        out = vc.run_leadtime_study(camp, lead_times_h=[24.0, 48.0], verbose=False)
        assert set(out.keys()) == {24.0, 48.0}
        # 均匀流场下两个 lead time 都应有有效结果
        assert len(out[24.0]) >= 1
        assert len(out[48.0]) >= 1
        # 更长 lead → 分离距离更大 (均匀流场下近似线性)
        sep24 = out[24.0][0].separation_km
        sep48 = out[48.0][0].separation_km
        assert sep48 > sep24

    def test_leadtime_study_no_drifters_returns_empty(self, monkeypatch):
        import flotsam_pipeline.validation_campaign as vc

        monkeypatch.setattr(vc, "fetch_gdp_drifters", lambda *a, **k: [])
        camp = vc.Campaign(key="e", name="空", bbox=(0, 1, 0, 1), start="2024-01-01")
        assert vc.run_leadtime_study(camp, verbose=False) == {}


class TestCampaignWindowConsistency:
    """两张区域表 (验证战役 / 拖伞窗口) 的共有区域必须口径一致.

    它们曾被当成"同一份数据的两个副本"而静默漂移: us_east_shelf 在战役侧
    是 30 天、拖伞侧是 14 天. 事实核查后确认这是**有意的**: 战役侧 30 天
    才能取到 n=11 条浮标 (docs/VALIDATION.md 的 0.313 技巧就来自它), 而
    拖伞侧 14 天在该区域是 0 条 (报告记"该窗口/区域无浮标").

    所以这里不强行统一数字, 而是要求**差异必须显式登记**: 未登记的 days
    差异会失败, 登记项一旦不再差异也会失败 (防止注释过期).
    """

    # key -> 为什么两侧天数不同 (登记即声明, 不是豁免黑洞)
    DECLARED_DAY_DIVERGENCE = {
        "us_east_shelf": (
            "战役侧 30 天取到 n=11 浮标 (docs/VALIDATION.md 0.313); "
            "拖伞侧 14 天该区域 0 条 (drogue_windage 报告)"
        ),
    }

    def test_shared_regions_agree_on_bbox_and_start(self):
        from flotsam_pipeline.drogue_campaign import DROGUE_WINDOWS
        from flotsam_pipeline.validation_campaign import CAMPAIGNS

        shared = set(CAMPAIGNS) & set(DROGUE_WINDOWS)
        assert len(shared) >= 3, f"两表共同区域太少 ({len(shared)}) - 表结构变了?"
        for key in sorted(shared):
            c, d = CAMPAIGNS[key], DROGUE_WINDOWS[key]
            assert c.bbox == d.bbox, f"{key}: bbox 不一致 {c.bbox} vs {d.bbox}"
            assert c.start == d.start, f"{key}: start 不一致 {c.start} vs {d.start}"

    def test_day_differences_are_declared_and_still_real(self):
        from flotsam_pipeline.drogue_campaign import DROGUE_WINDOWS
        from flotsam_pipeline.validation_campaign import CAMPAIGNS

        for key in set(CAMPAIGNS) & set(DROGUE_WINDOWS):
            differs = CAMPAIGNS[key].days != DROGUE_WINDOWS[key].days
            declared = key in self.DECLARED_DAY_DIVERGENCE
            assert differs == declared, (
                f"{key}: days 差异={differs} 但登记={declared} — "
                "要么补登记理由, 要么删掉过期登记"
            )

    def test_us_east_shelf_window_supports_published_sample(self):
        """回归: us_east_shelf 战役窗口必须仍是 30 天 (11 条浮标来自它)."""
        from flotsam_pipeline.validation_campaign import CAMPAIGNS

        assert CAMPAIGNS["us_east_shelf"].days == 30
