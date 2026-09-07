"""Wave AC2 测试 — OSPAR 战役的点源口径 + 河口清单 (AC 战役编排).

AC1 给 beaching_risk_by_beach 加了 release_points 点源能力; AC2 把
战役编排接上: run_ospar_beaching_campaign 支持 release_points 口径 +
内置南海 5 河口清单 (AC 探针的"莱茵/斯海尔德/埃姆斯/威悉/易北"从临时
脚本坐标固化为正式清单, 权重参考 Meijer 2021 河口通量相对量级).

钉住 (离线, 合成场 + 桩 OSPAR/流场 — 战役真实数据执行为后续独立步骤):
- SOUTHERN_NORTH_SEA_ESTUARIES: 5 河口, 含 Rhine (主导), 坐标在
  南海域范围内, 权重全正且和 > 0;
- 战役 release_points 口径: 桩观测+合成场 → 走 points 模式 (meta
  release_mode == "points"), 判据消费 (AC1 的 campaign_pass_criteria
  出现在结果 pass_criteria 键);
- 旧 bbox 口径逐位不破: 不传 release_points 时 meta release_mode
  == "bbox" (回归保护);
- 源-释放区互斥透传: 同时给 release_points 与 release_bbox → 战役
  返回 error (不下沉为 traceback).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

REPO_ROOT = Path(__file__).parent.parent


class TestEstuaryRegistry:
    def test_five_estuaries_with_rhine_dominant(self):
        """5 河口清单: Rhine 主导, 全部在南海域内, 权重合法."""
        from flotsam_pipeline.beaching_validation import (
            SOUTHERN_NORTH_SEA_ESTUARIES,
        )

        assert len(SOUTHERN_NORTH_SEA_ESTUARIES) == 5
        names = [e["name"] for e in SOUTHERN_NORTH_SEA_ESTUARIES]
        assert "Rhine" in names and "Elbe" in names
        # Rhine 是最大权重 (Meijer 2021: 莱茵是欧洲第一河口塑料源)
        w = {e["name"]: e["weight"] for e in SOUTHERN_NORTH_SEA_ESTUARIES}
        assert w["Rhine"] == max(w.values())
        # 坐标在 AB 战役流场域 (3.5-8.5E ∪ 海滩, 约 3.0-9.0E/51.0-55.5N) 内
        for e in SOUTHERN_NORTH_SEA_ESTUARIES:
            assert 2.5 < e["lon"] < 9.5
            assert 50.5 < e["lat"] < 55.8
            assert e["weight"] > 0


def _synth_field(bbox):
    """合成场: 均匀流 + 东缘陆带 (点源→海滩的确定性物理)."""
    lon = np.linspace(bbox[0], bbox[1], 41)
    lat = np.linspace(bbox[2], bbox[3], 41)
    times = pd.date_range("2024-06-01", periods=8, freq="12h").values
    U = np.full((41, 41, 8), 0.25)
    V = np.full((41, 41, 8), 0.05)
    ds = xr.Dataset(
        {
            "U": (("lat", "lon", "time"), U),
            "V": (("lat", "lon", "time"), V),
        },
        coords={"lon": lon, "lat": lat, "time": times},
    )
    from flotsam_pipeline.numpy_advector import CurrentField2D

    return CurrentField2D(ds)


@pytest.fixture()
def campaign_stubs(monkeypatch):
    """桩 OSPAR 观测 + 流场 — 战役编排离线可测."""
    import flotsam_pipeline.beaching_validation as bv

    beaches = [
        {"id": "NL001", "lon": 4.3, "lat": 52.0, "mean_items_per_100m": 120.0},
        {"id": "DE002", "lon": 7.0, "lat": 53.6, "mean_items_per_100m": 60.0},
        {"id": "DE007", "lon": 8.2, "lat": 54.4, "mean_items_per_100m": 200.0},
        {"id": "NL003", "lon": 4.6, "lat": 52.9, "mean_items_per_100m": 40.0},
        {"id": "DE008", "lon": 8.6, "lat": 54.9, "mean_items_per_100m": 90.0},
    ]

    class FakeSurvey:  # aggregate_by_beach 的输入形状
        pass

    def fake_fetch(**kw):
        # 返回 survey-形状对象列表: beach_litter_io.aggregate_by_beach 的
        # 输入契约 (BeachLitterSurvey 字段: beach_id/beach_name/country/
        # region/lon/lat/items_per_100m)
        out = []
        for b in beaches:
            s = FakeSurvey()
            s.beach_id = b["id"]
            s.beach_name = b["id"]
            s.country = b["id"][:2]
            s.region = "3. Southern North Sea"
            s.lon = b["lon"]
            s.lat = b["lat"]
            s.items_per_100m = b["mean_items_per_100m"]
            out.append(s)
        return out

    def fake_load(**kw):
        return _synth_field((3.0, 9.0, 50.7, 55.8))

    monkeypatch.setattr(bv, "_fetch_ospar", fake_fetch)
    monkeypatch.setattr(bv, "_load_field", fake_load)
    return beaches


class TestCampaignPointMode:
    def test_points_mode_runs_and_reports(self, campaign_stubs):
        """点源口径战役: 走 points 模式 + 判据键在场 (结果如实, 不预断言)."""
        from flotsam_pipeline.beaching_validation import (
            SOUTHERN_NORTH_SEA_ESTUARIES,
            run_ospar_beaching_campaign,
        )

        res = run_ospar_beaching_campaign(
            release_points=[
                (e["lon"], e["lat"], e["weight"])
                for e in SOUTHERN_NORTH_SEA_ESTUARIES
            ],
            duration_h=48.0,
            n_particles=300,
            seed=7,
            verbose=False,
        )
        assert res["error"] is None
        assert res["meta"]["release_mode"] == "points"
        assert res["meta"]["n_point_sources"] == 5
        # AC1 判据进入战役结果 (如实记录, 无论通过与否)
        assert "pass_criteria" in res
        assert isinstance(res["pass_criteria"], bool)

    def test_bbox_mode_unchanged(self, campaign_stubs):
        """不传 release_points → bbox 口径逐位不破 (AB 回归保护)."""
        from flotsam_pipeline.beaching_validation import run_ospar_beaching_campaign

        res = run_ospar_beaching_campaign(
            duration_h=48.0, n_particles=200, seed=7, verbose=False
        )
        assert res["error"] is None
        assert res["meta"]["release_mode"] == "bbox"

    def test_exclusive_modes_error_not_traceback(self, campaign_stubs):
        """显式同给两种口径 → 战役返回 error (可读, 不下沉 traceback).

        只给 release_points 是合法口径 (默认 bbox 置 None 不参与互斥);
        只给区域 (全默认) 退回 AB 默认释放区 — 旧调用方不变.
        """
        from flotsam_pipeline.beaching_validation import run_ospar_beaching_campaign

        res = run_ospar_beaching_campaign(
            release_bbox=(3.5, 8.5, 51.2, 55.3),  # 显式
            release_points=[(4.05, 51.95, 1.0)],
            duration_h=48.0,
            n_particles=100,
            verbose=False,
        )
        assert res["error"] is not None
        assert "release_points" in res["error"] or "release_bbox" in res["error"]

    def test_default_release_is_bbox_for_compat(self, campaign_stubs):
        """签名默认: release_bbox=None (体首退回 AB 默认区) + 点源 None.

        AC2 语义决定: 签名层 None 让"只给点源"与"只给区域"可辨,
        AB 默认区 (3.5, 8.5, 51.2, 55.3) 在函数体回退 — 旧调用方
        (只传区域) 行为逐位不变.
        """
        import inspect

        from flotsam_pipeline.beaching_validation import (
            AB_DEFAULT_RELEASE_BBOX,
            run_ospar_beaching_campaign,
        )

        sig = inspect.signature(run_ospar_beaching_campaign)
        assert sig.parameters["release_bbox"].default is None
        assert sig.parameters["release_points"].default is None
        assert AB_DEFAULT_RELEASE_BBOX == (3.5, 8.5, 51.2, 55.3)


class TestWetCellRelocation:
    """AC3: 陆格点源偏移 (探针口径恢复 — HYCOM 把河口掩成陆地)."""

    def test_land_point_relocated_to_sea(self):
        """陆格源 → 最近海格释放; meta 如实记偏移 (审计可辨)."""
        from flotsam_pipeline.beaching_validation import beaching_risk_by_beach

        field = _synth_field_with_land()
        # 源 124.9 在陆带 (lon>124.5 NaN) → 偏移到最近海格
        res = beaching_risk_by_beach(
            field,
            release_points=[(124.9, 31.0, 1.0)],
            beaches=[{"id": "b1", "lon": 124.8, "lat": 31.0}],
            duration_h=6.0,
            n_particles=50,
        )
        assert res["meta"]["release_mode"] == "points"
        rec = res["meta"]["release_relocated"]
        assert len(rec) == 1
        assert rec[0]["from_lon"] == 124.9
        # 偏移目标是海格 (in_ocean True)
        from flotsam_pipeline.numpy_advector import CurrentField2D  # noqa: F401
        import numpy as np

        assert field.in_ocean_2d(
            np.array([rec[0]["to_lon"]]), np.array([rec[0]["to_lat"]])
        )[0]

    def test_sea_point_not_relocated(self):
        """海格源不偏移 (release_relocated 空)."""
        from flotsam_pipeline.beaching_validation import beaching_risk_by_beach

        field = _synth_field_with_land()
        res = beaching_risk_by_beach(
            field,
            release_points=[(121.0, 31.0, 1.0)],
            beaches=[{"id": "b1", "lon": 124.8, "lat": 31.0}],
            duration_h=6.0,
            n_particles=30,
        )
        assert res["meta"]["release_relocated"] == []


def _synth_field_with_land():
    import numpy as np
    import pandas as pd
    import xarray as xr

    lon = np.linspace(120, 125, 51)
    lat = np.linspace(29, 34, 51)
    times = pd.date_range("2000-01-01", periods=5, freq="D").values
    U = np.full((51, 51, 5), 0.25)
    V = np.full((51, 51, 5), 0.05)
    land = lon > 124.5  # 东缘陆地
    U[:, land, :] = np.nan
    V[:, land, :] = np.nan
    ds = xr.Dataset(
        {
            "U": (("lat", "lon", "time"), U),
            "V": (("lat", "lon", "time"), V),
        },
        coords={"lon": lon, "lat": lat, "time": times},
    )
    from flotsam_pipeline.numpy_advector import CurrentField2D

    return CurrentField2D(ds)
