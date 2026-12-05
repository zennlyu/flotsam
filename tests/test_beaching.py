"""搁浅模型 + OSPAR 真实垃圾对照 + windage 实测定标.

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

from tests.pipeline_helpers import START, START_S  # noqa: E402


class TestBeachLitterIO:
    """parse_ospar_wfs / BeachLitterSurvey / aggregate_by_beach / fetch.

    夹具按 OSPAR ODIMS WFS 实测结构构造 (2026-08-23 探针:
    ospar_marine_litter_2024_02_001 图层, 174 属性, 71 个 Plastic__*
    计数字段, 几何 MultiLineString [lon, lat], 日期 DD/MM/YYYY).
    """

    @staticmethod
    def _feature(
        beach_id="DE001",
        lon=8.283,
        lat=54.791,
        date="18/01/2024",
        period=1,
        plastic=None,
        extra=None,
    ):
        props = {
            "RefNo": 1,
            "Beach_ID": beach_id,
            "Beach_name": "Sylt (island)",
            "Country": "Germany",
            "Region": "3. Southern North Sea",
            "Survey_ID": 100,
            "Survey_dat": date,
            "Period": period,
            # 塑料分类计数 (真实字段名前缀 Plastic__)
            "Plastic__Y": 0,
            "Plastic__6": 29,
            "Plastic_20": 30,
            "Plastic_35": 58,
            # 非塑料类别 — 不得计入 plastic_items
            "Rubber__Ba": 2,
            "Wood__Othe": 15,
            "Metal__Oth": 0,
            "Glass__Bot": 0,
            "Paper__Bag": 0,
        }
        if plastic is not None:
            props.update(plastic)
        if extra is not None:
            props.update(extra)
        return {
            "type": "Feature",
            "geometry": {
                "type": "MultiLineString",
                "coordinates": [[[lon, lat], [lon, lat + 0.001]]],
            },
            "properties": props,
        }

    def _fc(self, features):
        return {"type": "FeatureCollection", "features": features}

    def test_parse_basic_fields(self):
        from flotsam_pipeline.beach_litter_io import parse_ospar_wfs

        surveys = parse_ospar_wfs(self._fc([self._feature()]))
        assert len(surveys) == 1
        s = surveys[0]
        assert s.beach_id == "DE001"
        assert s.country == "Germany"
        assert s.region == "3. Southern North Sea"
        assert s.lon == pytest.approx(8.283)
        assert s.lat == pytest.approx(54.791)
        assert s.survey_date == "2024-01-18"  # DD/MM/YYYY → ISO
        assert s.period == 1

    def test_plastic_items_sums_only_plastic_categories(self):
        """plastic_items = 71 个 Plastic__* 计数求和; 橡胶/木/金属不计入."""
        from flotsam_pipeline.beach_litter_io import parse_ospar_wfs

        s = parse_ospar_wfs(self._fc([self._feature()]))[0]
        # 0 + 29 + 30 + 58 = 117 (Rubber 2 / Wood 15 不计入)
        assert s.plastic_items == 117
        assert s.items_per_100m == pytest.approx(117.0)  # 单元即 100m

    def test_parse_skips_invalid_features(self):
        """无几何 / 无日期 / 经纬度缺失的特征被跳过, 不崩."""
        from flotsam_pipeline.beach_litter_io import parse_ospar_wfs

        no_geom = self._feature(beach_id="X1")
        no_geom["geometry"] = None
        no_date = self._feature(beach_id="X2")
        no_date["properties"]["Survey_dat"] = ""
        bad_coord = self._feature(beach_id="X3")
        bad_coord["geometry"]["coordinates"] = []
        good = self._feature(beach_id="OK")
        surveys = parse_ospar_wfs(self._fc([no_geom, no_date, bad_coord, good]))
        assert [s.beach_id for s in surveys] == ["OK"]

    def test_parse_empty_collection(self):
        from flotsam_pipeline.beach_litter_io import parse_ospar_wfs

        assert parse_ospar_wfs(self._fc([])) == []

    def test_aggregate_by_beach(self):
        """同海滩多单元/多次调查 → 平均 items/100m + 调查次数 + 坐标均值."""
        from flotsam_pipeline.beach_litter_io import (
            aggregate_by_beach,
            parse_ospar_wfs,
        )

        zero = {"Plastic__Y": 0, "Plastic_20": 0, "Plastic_35": 0}
        f1 = self._feature(
            beach_id="DE001", plastic={**zero, "Plastic__6": 100}
        )  # 总 100
        f2 = self._feature(
            beach_id="DE001",
            date="18/04/2024",
            period=2,
            plastic={**zero, "Plastic__6": 200},
        )  # 总 200
        f3 = self._feature(
            beach_id="NL001", lon=4.5, lat=52.0, plastic={**zero, "Plastic__6": 50}
        )  # 总 50
        agg = aggregate_by_beach(parse_ospar_wfs(self._fc([f1, f2, f3])))
        assert set(agg) == {"DE001", "NL001"}
        de = agg["DE001"]
        assert de["n_surveys"] == 2
        assert de["mean_items_per_100m"] == pytest.approx(150.0)
        assert de["max_items_per_100m"] == pytest.approx(200.0)
        assert agg["NL001"]["n_surveys"] == 1
        assert agg["NL001"]["mean_items_per_100m"] == pytest.approx(50.0)

    def test_fetch_ospar_beach_litter_online(self):
        """在线拉 OSPAR ODIMS WFS (免登录); 不可达时 skip — 离线基线不受影响.

        实测锚点 (2026-08-23 探针): ospar_marine_litter_2024_02_001 图层
        Southern North Sea 94 单元 / 25 海滩, DE001 (Sylt) 四季齐全.
        """
        from flotsam_pipeline.beach_litter_io import fetch_ospar_beach_litter

        try:
            surveys = fetch_ospar_beach_litter(
                layer_name="ospar_marine_litter_2024_02_001",
                region="3. Southern North Sea",
                timeout=60,
            )
        except (RuntimeError, OSError) as e:
            pytest.skip(f"OSPAR ODIMS 不可达 (离线): {e}")
        assert len(surveys) >= 50  # 探针实测 94 单元
        assert all(s.region == "3. Southern North Sea" for s in surveys)
        assert all(s.plastic_items >= 0 for s in surveys)
        assert any(s.beach_id == "DE001" for s in surveys)
        de001 = [s for s in surveys if s.beach_id == "DE001"]
        assert len(de001) >= 3  # 探针实测 DE001 四季序列


class TestBeachingValidation:
    """beaching_risk_by_segment / score_beaching_vs_litter.

    方向性场景 (先探针预验证再断言): 东海岸 (lon>123 陆地 NaN) +
    东向流 u=0.5 + 经向收敛流 v=−0.3·(lat−31.5)/1.5 → 粒子向 lat=31.5
    汇聚并搁浅, 含 31.5 的岸段计数严格高于南北段.
    """

    def _converging_coast_field(self):
        """东海岸 + 东向流 + 向 lat=31.5 的经向收敛."""
        lon = np.linspace(120, 125, 51)
        lat = np.linspace(29, 34, 51)
        LON, LAT = np.meshgrid(lon, lat)
        U = np.full_like(LON, 0.8)
        V = -0.3 * (LAT - 31.5) / 1.5
        land = lon > 123.0
        U[:, land] = np.nan
        V[:, land] = np.nan
        times = pd.date_range("2000-01-01", periods=6, freq="D").values
        ds = xr.Dataset(
            {
                "U": (["lat", "lon", "time"], np.repeat(U[:, :, None], 6, axis=2)),
                "V": (["lat", "lon", "time"], np.repeat(V[:, :, None], 6, axis=2)),
            },
            coords={"lon": lon, "lat": lat, "time": times},
        )
        return CurrentField2D(ds)

    @staticmethod
    def _segments():
        """东海岸三段 (北/中/南), 中段含收敛纬度 31.5."""
        return [
            {
                "id": "north",
                "lon_min": 122.5,
                "lon_max": 125.0,
                "lat_min": 32.5,
                "lat_max": 34.0,
            },
            {
                "id": "mid",
                "lon_min": 122.5,
                "lon_max": 125.0,
                "lat_min": 30.5,
                "lat_max": 32.5,
            },
            {
                "id": "south",
                "lon_min": 122.5,
                "lon_max": 125.0,
                "lat_min": 29.0,
                "lat_max": 30.5,
            },
        ]

    def test_directionality_convergence_segment_dominates(self):
        """孪生方向性: 收敛纬度所在岸段搁浅计数严格最高."""
        from flotsam_pipeline.beaching_validation import (
            beaching_risk_by_segment,
        )

        field = self._converging_coast_field()
        res = beaching_risk_by_segment(
            field,
            release_bbox=(120.5, 121.5, 29.5, 33.5),
            segments=self._segments(),
            duration_h=96.0,
            n_particles=300,
            p_beach=1.0,
            seed=42,
        )
        counts = res["counts"]
        assert res["n_beached"] > 0
        assert counts["mid"] > counts["north"]
        assert counts["mid"] > counts["south"]
        # 收敛强: 中段占绝对多数 (探针预验证 80%)
        assert counts["mid"] > 0.6 * res["n_beached"]

    def test_conservation_ledger(self):
        """守恒: 搁浅 + 漂浮 + 出界 == 释放总数 (复用 W10 账本)."""
        from flotsam_pipeline.beaching_validation import (
            beaching_risk_by_segment,
        )

        field = self._converging_coast_field()
        res = beaching_risk_by_segment(
            field,
            release_bbox=(120.5, 121.5, 29.5, 33.5),
            segments=self._segments(),
            duration_h=96.0,
            n_particles=200,
            p_beach=0.5,
            seed=7,
        )
        assert (
            res["n_beached"] + res["n_floating"] + res["n_exited"]
            == res["n_released"]
            == 200
        )
        assert res["ledger_ok"] is True
        # 段内计数 + outside == 总搁浅
        seg_sum = sum(v for k, v in res["counts"].items() if k != "outside")
        assert seg_sum + res["counts"]["outside"] == res["n_beached"]

    def test_no_land_zero_beaching(self):
        """退化: 无陆地掩码场 → 全段计数 0."""
        from flotsam_pipeline.beaching_validation import (
            beaching_risk_by_segment,
        )

        lon = np.linspace(120, 125, 51)
        lat = np.linspace(29, 34, 51)
        times = pd.date_range("2000-01-01", periods=3, freq="D").values
        ds = xr.Dataset(
            {
                "U": (
                    ["lat", "lon", "time"],
                    np.repeat(np.full((51, 51), 0.3)[:, :, None], 3, axis=2),
                ),
                "V": (
                    ["lat", "lon", "time"],
                    np.repeat(np.zeros((51, 51))[:, :, None], 3, axis=2),
                ),
            },
            coords={"lon": lon, "lat": lat, "time": times},
        )
        field = CurrentField2D(ds)
        res = beaching_risk_by_segment(
            field,
            release_bbox=(120.5, 121.5, 29.5, 33.5),
            segments=self._segments(),
            duration_h=48.0,
            n_particles=100,
            p_beach=1.0,
            seed=1,
        )
        assert res["n_beached"] == 0
        assert all(v == 0 for v in res["counts"].values())

    def test_determinism(self):
        """同 seed 两次调用逐位一致."""
        from flotsam_pipeline.beaching_validation import (
            beaching_risk_by_segment,
        )

        field = self._converging_coast_field()
        kw = dict(
            release_bbox=(120.5, 121.5, 29.5, 33.5),
            segments=self._segments(),
            duration_h=96.0,
            n_particles=150,
            p_beach=0.7,
            seed=99,
        )
        r1 = beaching_risk_by_segment(field, **kw)
        r2 = beaching_risk_by_segment(field, **kw)
        assert r1["counts"] == r2["counts"]
        assert r1["n_beached"] == r2["n_beached"]

    def test_score_spearman_perfect_and_reversed(self):
        """评分: 完全一致排序 → rho=1; 反向 → −1; 样本数如实."""
        from flotsam_pipeline.beaching_validation import (
            score_beaching_vs_litter,
        )

        model = {"a": 10, "b": 20, "c": 30, "d": 40}
        obs_same = {"a": 5.0, "b": 15.0, "c": 25.0, "d": 35.0}
        s1 = score_beaching_vs_litter(model, obs_same)
        assert s1["spearman_rho"] == pytest.approx(1.0, abs=1e-12)
        assert s1["n_common"] == 4

        obs_rev = {"a": 40.0, "b": 30.0, "c": 20.0, "d": 10.0}
        s2 = score_beaching_vs_litter(model, obs_rev)
        assert s2["spearman_rho"] == pytest.approx(-1.0, abs=1e-12)

    def test_score_pvalue_present_and_sane(self):
        """p 值: 强相关 p 小, 弱相关 p 大; 样本不足 → p=None."""
        from flotsam_pipeline.beaching_validation import (
            score_beaching_vs_litter,
        )

        # 强单调相关 (n=12) → p 应小
        model = {f"s{i}": i for i in range(12)}
        obs = {f"s{i}": float(i) + 0.1 for i in range(12)}
        s = score_beaching_vs_litter(model, obs)
        assert s["spearman_rho"] == pytest.approx(1.0, abs=1e-9)
        assert s["p_value"] is not None
        assert s["p_value"] < 0.01

        # 弱/无相关 → p 大
        obs_shuffled = {f"s{i}": float((i * 5) % 12) for i in range(12)}
        s2 = score_beaching_vs_litter(model, obs_shuffled)
        assert s2["p_value"] is not None
        assert 0.0 <= s2["p_value"] <= 1.0

        # 样本不足 → p=None
        s3 = score_beaching_vs_litter({"a": 1, "b": 2}, {"a": 1.0, "b": 2.0})
        assert s3["p_value"] is None

    def test_score_common_segments_only(self):
        """只对共同段评分; outside/缺失段不参与; 样本不足 → rho=None."""
        from flotsam_pipeline.beaching_validation import (
            score_beaching_vs_litter,
        )

        model = {"a": 10, "b": 20, "outside": 99}
        obs = {"a": 1.0, "b": 2.0, "zz": 5.0}
        s = score_beaching_vs_litter(model, obs)
        assert s["n_common"] == 2
        assert s["spearman_rho"] is None  # n<3 样本不足, 诚实返回 None

        model3 = {"a": 10, "b": 20, "c": 30, "outside": 99}
        obs3 = {"a": 3.0, "b": 2.0, "c": 1.0}
        s3 = score_beaching_vs_litter(model3, obs3)
        assert s3["n_common"] == 3
        assert s3["spearman_rho"] == pytest.approx(-1.0, abs=1e-12)

    def test_score_honest_boundary_present(self):
        """评分结果携带诚实边界 (存量≠增量 / 相对排序非绝对量)."""
        from flotsam_pipeline.beaching_validation import (
            score_beaching_vs_litter,
        )

        s = score_beaching_vs_litter(
            {"a": 1, "b": 2, "c": 3}, {"a": 1.0, "b": 2.0, "c": 3.0}
        )
        assert "honest_boundary" in s
        assert "存量" in s["honest_boundary"] or "stock" in s["honest_boundary"]

    def test_beaching_risk_by_beach_nearest_assignment(self):
        """点海滩最近邻分配: 收敛纬度处的海滩计数严格最高 (探针 57%)."""
        from flotsam_pipeline.beaching_validation import (
            beaching_risk_by_beach,
        )

        field = self._converging_coast_field()
        # 3 个沿海点海滩 (lon=122.9 恰在陆地掩码 lon>123 的海上侧)
        beaches = [
            {"id": "B_south", "lon": 122.9, "lat": 30.0},
            {"id": "B_mid", "lon": 122.9, "lat": 31.5},
            {"id": "B_north", "lon": 122.9, "lat": 33.0},
        ]
        res = beaching_risk_by_beach(
            field,
            release_bbox=(120.5, 121.5, 29.5, 33.5),
            beaches=beaches,
            duration_h=96.0,
            n_particles=300,
            p_beach=1.0,
            seed=42,
        )
        counts = res["counts"]
        assert res["n_beached"] > 0
        assert counts["B_mid"] > counts["B_south"]
        assert counts["B_mid"] > counts["B_north"]
        # 收敛强: 中海滩占多数 (探针预验证 57%)
        assert counts["B_mid"] > 0.4 * res["n_beached"]
        # 守恒: 逐海滩计数和 == 总搁浅 (最近邻全覆盖, 无 outside)
        assert sum(counts.values()) == res["n_beached"]

    def test_beaching_risk_by_beach_determinism(self):
        from flotsam_pipeline.beaching_validation import (
            beaching_risk_by_beach,
        )

        field = self._converging_coast_field()
        beaches = [{"id": f"B{i}", "lon": 122.9, "lat": 30.0 + i} for i in range(4)]
        kw = dict(
            release_bbox=(120.5, 121.5, 29.5, 33.5),
            beaches=beaches,
            duration_h=96.0,
            n_particles=150,
            p_beach=0.8,
            seed=5,
        )
        r1 = beaching_risk_by_beach(field, **kw)
        r2 = beaching_risk_by_beach(field, **kw)
        assert r1["counts"] == r2["counts"]
        assert r1["n_beached"] == r2["n_beached"]

    def test_run_beaching_validation_end_to_end(self):
        """战役核心: 模型逐海滩计数 vs 观测 items/100m → Spearman.

        构造观测与模型排序一致 → rho≈1; 反向观测 → rho≈−1.
        """
        from flotsam_pipeline.beaching_validation import (
            run_beaching_validation,
        )

        field = self._converging_coast_field()
        beaches = [
            {"id": "B_south", "lon": 122.9, "lat": 30.0},
            {"id": "B_mid", "lon": 122.9, "lat": 31.5},
            {"id": "B_north", "lon": 122.9, "lat": 33.0},
        ]
        # 先跑一次拿模型计数, 再据此构造一致/反向观测
        res = run_beaching_validation(
            field,
            beaches=beaches,
            observed_items={},
            release_bbox=(120.5, 121.5, 29.5, 33.5),
            duration_h=96.0,
            n_particles=300,
            p_beach=1.0,
            seed=42,
        )
        counts = res["counts"]
        assert counts["B_mid"] == max(counts.values())

        # 观测与模型排序一致 (中海滩最多)
        obs_same = {k: float(v) + 1.0 for k, v in counts.items()}
        res_same = run_beaching_validation(
            field,
            beaches=beaches,
            observed_items=obs_same,
            release_bbox=(120.5, 121.5, 29.5, 33.5),
            duration_h=96.0,
            n_particles=300,
            p_beach=1.0,
            seed=42,
        )
        assert res_same["score"]["spearman_rho"] == pytest.approx(1.0, abs=1e-9)
        assert res_same["score"]["n_common"] == 3

        # 反向观测
        obs_rev = {k: float(max(counts.values()) - v) + 1.0 for k, v in counts.items()}
        res_rev = run_beaching_validation(
            field,
            beaches=beaches,
            observed_items=obs_rev,
            release_bbox=(120.5, 121.5, 29.5, 33.5),
            duration_h=96.0,
            n_particles=300,
            p_beach=1.0,
            seed=42,
        )
        assert res_rev["score"]["spearman_rho"] == pytest.approx(-1.0, abs=1e-9)
        # 诚实边界透传
        assert "honest_boundary" in res_same["score"]


class TestOsparBeachingCampaign:
    """run_ospar_beaching_campaign / render_beaching_report / figure.

    离线 monkeypatch OSPAR 拉取 + HYCOM 流场, 验证编排链路; 真实战役
    需网络 (OSPAR + HYCOM), 不可达时 skip.
    """

    def _converging_coast_field(self):
        lon = np.linspace(120, 125, 51)
        lat = np.linspace(29, 34, 51)
        LON, LAT = np.meshgrid(lon, lat)
        U = np.full_like(LON, 0.8)
        V = -0.3 * (LAT - 31.5) / 1.5
        land = lon > 123.0
        U[:, land] = np.nan
        V[:, land] = np.nan
        times = pd.date_range("2000-01-01", periods=6, freq="D").values
        ds = xr.Dataset(
            {
                "U": (["lat", "lon", "time"], np.repeat(U[:, :, None], 6, axis=2)),
                "V": (["lat", "lon", "time"], np.repeat(V[:, :, None], 6, axis=2)),
            },
            coords={"lon": lon, "lat": lat, "time": times},
        )
        return CurrentField2D(ds)

    def _fake_beaches(self):
        return [
            {"id": "B_south", "lon": 122.9, "lat": 30.0},
            {"id": "B_mid", "lon": 122.9, "lat": 31.5},
            {"id": "B_north", "lon": 122.9, "lat": 33.0},
        ]

    def test_campaign_offline_orchestration(self, monkeypatch):
        """monkeypatch OSPAR + HYCOM 后离线可跑; 结构齐全; 守恒."""
        import flotsam_pipeline.beaching_validation as bv

        from flotsam_pipeline.beach_litter_io import BeachLitterSurvey

        surveys = [
            BeachLitterSurvey(
                beach_id="B_south",
                beach_name="s",
                country="X",
                region="R",
                lon=122.9,
                lat=30.0,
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
                lon=122.9,
                lat=31.5,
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
                lon=122.9,
                lat=33.0,
                survey_date="2024-06-01",
                period=2,
                plastic_items=50,
                items_per_100m=50.0,
            ),
        ]
        monkeypatch.setattr(bv, "_fetch_ospar", lambda **k: surveys)
        monkeypatch.setattr(
            bv, "_load_field", lambda **k: self._converging_coast_field()
        )

        res = bv.run_ospar_beaching_campaign(
            region="R",
            release_bbox=(120.5, 121.5, 29.5, 33.5),
            duration_h=96.0,
            n_particles=300,
            p_beach=1.0,
            seed=42,
            verbose=False,
        )
        assert res["error"] is None
        assert res["n_beaches"] == 3
        assert res["n_beached"] > 0
        assert res["ledger_ok"] is True
        # 观测与模型排序一致 (中海滩最多) → rho≈1
        assert res["score"]["spearman_rho"] == pytest.approx(1.0, abs=1e-9)
        assert res["score"]["n_common"] == 3
        assert res["score"]["p_value"] is not None

    def test_campaign_no_beaches_error(self, monkeypatch):
        import flotsam_pipeline.beaching_validation as bv

        monkeypatch.setattr(bv, "_fetch_ospar", lambda **k: [])
        monkeypatch.setattr(
            bv, "_load_field", lambda **k: self._converging_coast_field()
        )
        res = bv.run_ospar_beaching_campaign(
            region="R",
            release_bbox=(120.5, 121.5, 29.5, 33.5),
            verbose=False,
        )
        assert res["error"] is not None

    def test_render_beaching_report(self):
        import flotsam_pipeline.beaching_validation as bv

        res = {
            "error": None,
            "region": "3. Southern North Sea",
            "n_beaches": 3,
            "n_beached": 100,
            "n_released": 300,
            "ledger_ok": True,
            "counts": {"B_mid": 60, "B_south": 20, "B_north": 20},
            "observed": {"B_mid": 300.0, "B_south": 50.0, "B_north": 50.0},
            "score": {
                "spearman_rho": 0.9,
                "p_value": 0.05,
                "n_common": 3,
                "common_segments": ["B_mid", "B_south", "B_north"],
                "honest_boundary": "存量 stock",
            },
            "meta": {
                "release_bbox": (120.5, 121.5, 29.5, 33.5),
                "duration_h": 96.0,
                "n_particles": 300,
                "seed": 42,
            },
        }
        md = bv.render_beaching_report(res)
        assert "搁浅" in md
        assert "B_mid" in md
        assert "Spearman" in md or "spearman" in md
        assert "存量" in md or "stock" in md  # honest boundary

    def test_render_beaching_report_handles_error(self):
        import flotsam_pipeline.beaching_validation as bv

        res = {"error": "OSPAR 不可达", "region": "R", "n_beaches": 0}
        md = bv.render_beaching_report(res)
        assert "OSPAR 不可达" in md

    def test_render_beaching_figure(self, tmp_path):
        import flotsam_pipeline.beaching_validation as bv

        res = {
            "error": None,
            "region": "R",
            "n_beaches": 3,
            "n_beached": 100,
            "n_released": 300,
            "ledger_ok": True,
            "counts": {"B_mid": 60, "B_south": 20, "B_north": 20},
            "observed": {"B_mid": 300.0, "B_south": 50.0, "B_north": 50.0},
            "score": {
                "spearman_rho": 0.9,
                "p_value": 0.05,
                "n_common": 3,
                "common_segments": [],
                "honest_boundary": "x",
            },
            "meta": {
                "release_bbox": (120.5, 121.5, 29.5, 33.5),
                "duration_h": 96.0,
                "n_particles": 300,
                "seed": 42,
            },
        }
        out = tmp_path / "fig.png"
        got = bv.render_beaching_figure(res, out)
        assert got == out
        assert out.exists() and out.stat().st_size > 1000


class TestBeaching:
    """W10: 概率搁浅三态状态机 + 质量守恒账本."""

    def _coast_field(self, u_const=1.5):
        """合成海岸: 东侧 lon>123 为陆地 (NaN), 均匀东向流推向岸."""
        lon = np.linspace(120, 125, 51)
        lat = np.linspace(29, 34, 51)
        U = np.full((len(lat), len(lon)), u_const)
        V = np.zeros_like(U)
        land = lon > 123.0
        U[:, land] = np.nan
        V[:, land] = np.nan
        times = pd.date_range("2000-01-01", periods=3, freq="D").values
        ds = xr.Dataset(
            {
                "U": (["lat", "lon", "time"], np.repeat(U[:, :, None], 3, axis=2)),
                "V": (["lat", "lon", "time"], np.repeat(V[:, :, None], 3, axis=2)),
            },
            coords={"lon": lon, "lat": lat, "time": times},
        )
        return CurrentField2D(ds)

    def _particles(self, field, n=10):
        t0 = float(field.time[0])
        return (
            xr.Dataset(
                {
                    "lon": ("p_id", np.full(n, 121.0)),
                    "lat": ("p_id", np.linspace(30, 33, n)),
                    "release_date": (
                        "p_id",
                        np.full(n, pd.Timestamp(t0, unit="s").to_datetime64()),
                    ),
                },
                coords={"p_id": np.arange(n, dtype=np.int64)},
            ),
            t0,
        )

    def test_param_validation(self):
        """p_beach / p_resuspend 越界抛错."""
        from flotsam_pipeline.beaching import advect_with_beaching

        field = self._coast_field()
        p0, t0 = self._particles(field, n=2)
        with pytest.raises(ValueError):
            advect_with_beaching(
                field, p0, t0, dt=1800.0, num_timesteps=4, save_every=4, p_beach=1.5
            )
        with pytest.raises(ValueError):
            advect_with_beaching(
                field,
                p0,
                t0,
                dt=1800.0,
                num_timesteps=4,
                save_every=4,
                p_resuspend=-0.1,
            )

    def test_certain_beaching_strands_all(self):
        """p_beach=1.0: 撞岸粒子全部搁浅, 停在最后海上位置."""
        from flotsam_pipeline.beaching import advect_with_beaching

        field = self._coast_field(u_const=1.5)
        p0, t0 = self._particles(field, n=40)
        r = advect_with_beaching(
            field,
            p0,
            t0,
            dt=1800.0,
            num_timesteps=96,
            save_every=96,
            p_beach=1.0,
            p_resuspend=0.0,
            seed=42,
        )
        assert r.n_beached_final == 40
        assert r.beached_fraction_final == pytest.approx(1.0)
        # 搁浅位置在海岸线海上侧 (lon <= 123 + 容差)
        beached = r.state[:, -1] == 1
        assert np.all(r.lon[beached, -1] <= 123.05)

    def test_no_beaching_strands_none(self):
        """p_beach=0.0: 纯 no-beaching, 无搁浅 (沿岸滑行)."""
        from flotsam_pipeline.beaching import advect_with_beaching

        field = self._coast_field(u_const=1.5)
        p0, t0 = self._particles(field, n=40)
        r = advect_with_beaching(
            field,
            p0,
            t0,
            dt=1800.0,
            num_timesteps=96,
            save_every=96,
            p_beach=0.0,
            p_resuspend=0.0,
            seed=42,
        )
        assert r.n_beached_final == 0
        assert r.ledger["n_beach_events"] == 0

    def test_mass_conservation_identity(self):
        """质量守恒恒等式: 每步 n_floating + n_beach + n_exited == n_total."""
        from flotsam_pipeline.beaching import (
            advect_with_beaching,
            check_mass_conservation,
        )

        field = self._coast_field(u_const=1.5)
        p0, t0 = self._particles(field, n=20)
        r = advect_with_beaching(
            field,
            p0,
            t0,
            dt=1800.0,
            num_timesteps=96,
            save_every=1,
            p_beach=1.0,
            p_resuspend=0.5,
            seed=42,
        )
        mc = check_mass_conservation(r)
        assert mc["conserved"], f"质量不守恒, 最大违反 {mc['max_violation']}"
        assert mc["max_violation"] == 0
        assert mc["n_total"] == 20

    def test_resuspension_events_occur(self):
        """p_resuspend>0: 再悬浮事件发生; p_resuspend=0: 无再悬浮."""
        from flotsam_pipeline.beaching import advect_with_beaching

        field = self._coast_field(u_const=1.5)
        p0, t0 = self._particles(field, n=10)
        rr = advect_with_beaching(
            field,
            p0,
            t0,
            dt=1800.0,
            num_timesteps=96,
            save_every=1,
            p_beach=1.0,
            p_resuspend=0.5,
            seed=42,
        )
        assert rr.ledger["n_resuspend_events"] > 0, "应有再悬浮事件"
        assert rr.ledger["n_beach_events"] > 0, "应有搁浅事件"

        r_no = advect_with_beaching(
            field,
            p0,
            t0,
            dt=1800.0,
            num_timesteps=96,
            save_every=1,
            p_beach=1.0,
            p_resuspend=0.0,
            seed=42,
        )
        assert r_no.ledger["n_resuspend_events"] == 0

    def test_probabilistic_beaching_intermediate(self):
        """0 < p_beach < 1: 单次撞岸的搁浅比例介于 0 与 1 之间 (概率性).

        用 73 步使粒子约在末步撞岸一次 (96 步会反复撞岸, 每次独立掷骰
        最终必然搁浅 — 那是物理正确, 但测不出单次概率的中间值).
        """
        from flotsam_pipeline.beaching import advect_with_beaching

        field = self._coast_field(u_const=1.5)
        p0, t0 = self._particles(field, n=60)
        r = advect_with_beaching(
            field,
            p0,
            t0,
            dt=1800.0,
            num_timesteps=73,
            save_every=73,
            p_beach=0.5,
            p_resuspend=0.0,
            seed=42,
        )
        frac = r.beached_fraction_final
        assert 0.0 < frac < 1.0, f"概率搁浅比例应在 (0,1), 实际 {frac}"

    def test_state_trajectory_shape(self):
        """输出形状: lon/lat/state 为 (n, n_save), exit_code 为 (n,)."""
        from flotsam_pipeline.beaching import advect_with_beaching

        field = self._coast_field(u_const=1.5)
        p0, t0 = self._particles(field, n=8)
        r = advect_with_beaching(
            field,
            p0,
            t0,
            dt=1800.0,
            num_timesteps=20,
            save_every=5,
            p_beach=1.0,
            seed=42,
        )
        assert r.lon.shape == (8, 4)
        assert r.lat.shape == (8, 4)
        assert r.state.shape == (8, 4)
        assert r.exit_code.shape == (8,)
        assert r.meta["p_beach"] == 1.0


class TestBeachingTrajectoryValidation:
    """AF1: 单物体搁浅落点 vs 模型搁浅足迹评分."""

    @staticmethod
    def _uniform_east_field():
        """均匀东向流 + 东海岸 (无收敛) → 足迹沿释放纬度带展开."""
        lon = np.linspace(120, 125, 51)
        lat = np.linspace(29, 34, 51)
        LON, LAT = np.meshgrid(lon, lat)
        U = np.full_like(LON, 0.5)
        V = np.zeros_like(LON)
        land = lon > 123.0
        U[:, land] = np.nan
        V[:, land] = np.nan
        times = pd.date_range("2000-01-01", periods=6, freq="D").values
        ds = xr.Dataset(
            {
                "U": (["lat", "lon", "time"], np.repeat(U[:, :, None], 6, axis=2)),
                "V": (["lat", "lon", "time"], np.repeat(V[:, :, None], 6, axis=2)),
            },
            coords={"lon": lon, "lat": lat, "time": times},
        )
        return CurrentField2D(ds)

    @staticmethod
    def _offshore_field():
        """均匀西向流 (离岸) → 无搁浅."""
        lon = np.linspace(120, 125, 51)
        lat = np.linspace(29, 34, 51)
        LON, LAT = np.meshgrid(lon, lat)
        U = np.full_like(LON, -0.8)
        V = np.zeros_like(LON)
        land = lon > 123.0
        U[:, land] = np.nan
        V[:, land] = np.nan
        times = pd.date_range("2000-01-01", periods=6, freq="D").values
        ds = xr.Dataset(
            {
                "U": (["lat", "lon", "time"], np.repeat(U[:, :, None], 6, axis=2)),
                "V": (["lat", "lon", "time"], np.repeat(V[:, :, None], 6, axis=2)),
            },
            coords={"lon": lon, "lat": lat, "time": times},
        )
        return CurrentField2D(ds)

    def _t0(self):
        return float(pd.Timestamp("2000-01-01").timestamp())

    def test_footprint_spreads_along_coast(self):
        """大抖动释放带 → 足迹沿海岸展开, 概率归一."""
        from flotsam_pipeline.beaching_trajectory_validation import (
            beaching_footprint,
        )

        fp = beaching_footprint(
            self._uniform_east_field(),
            121.0,
            31.5,
            self._t0(),
            duration_h=96.0,
            n_particles=600,
            p_beach=1.0,
            jitter_deg=0.8,
            grid_res_deg=0.2,
            seed=42,
        )
        assert fp["n_beached"] > 100  # 探针预验证 212/600
        # 足迹沿纬度展开 (非 delta)
        assert fp["beached_lat"].max() - fp["beached_lat"].min() > 1.0
        assert fp["prob"].sum() == pytest.approx(1.0)
        assert (fp["prob"] > 0).sum() >= 5  # 多个非零格

    def test_hit_observation_in_footprint(self):
        """孪生方向性: 观测在释放带中心海岸 → 命中足迹, 高分位."""
        from flotsam_pipeline.beaching_trajectory_validation import (
            beaching_footprint,
            score_observed_beaching,
        )

        fp = beaching_footprint(
            self._uniform_east_field(),
            121.0,
            31.5,
            self._t0(),
            duration_h=96.0,
            n_particles=600,
            p_beach=1.0,
            jitter_deg=0.8,
            grid_res_deg=0.2,
            seed=42,
        )
        s = score_observed_beaching(fp, 122.95, 31.5)
        assert s["in_footprint"] is True
        assert s["prob_at_obs"] > 0.0
        assert s["percentile"] > 50.0  # 探针预验证 62.5
        assert s["separation_km"] < 50.0  # 探针预验证 8.6
        assert "honest_boundary" in s

    def test_miss_observation_outside_footprint(self):
        """观测在释放带外远南 → 未命中, 分离距离大."""
        from flotsam_pipeline.beaching_trajectory_validation import (
            beaching_footprint,
            score_observed_beaching,
        )

        fp = beaching_footprint(
            self._uniform_east_field(),
            121.0,
            31.5,
            self._t0(),
            duration_h=96.0,
            n_particles=600,
            p_beach=1.0,
            jitter_deg=0.8,
            grid_res_deg=0.2,
            seed=42,
        )
        s = score_observed_beaching(fp, 122.95, 29.3)
        assert s["in_footprint"] is False
        assert s["prob_at_obs"] == 0.0
        assert s["separation_km"] > 100.0  # 探针预验证 156.7

    def test_no_beaching_returns_none_stats(self):
        """离岸流无搁浅 → percentile/separation=None (不虚构)."""
        from flotsam_pipeline.beaching_trajectory_validation import (
            beaching_footprint,
            score_observed_beaching,
        )

        fp = beaching_footprint(
            self._offshore_field(),
            121.0,
            31.5,
            self._t0(),
            duration_h=48.0,
            n_particles=100,
            p_beach=1.0,
            seed=42,
        )
        assert fp["n_beached"] == 0
        s = score_observed_beaching(fp, 122.9, 31.5)
        assert s["percentile"] is None
        assert s["separation_km"] is None
        assert s["in_footprint"] is False

    def test_invalid_n_particles_raises(self):
        from flotsam_pipeline.beaching_trajectory_validation import (
            beaching_footprint,
        )

        with pytest.raises(ValueError, match="n_particles"):
            beaching_footprint(
                self._uniform_east_field(), 121.0, 31.5, self._t0(), n_particles=0
            )

    def test_determinism_same_seed(self):
        """同种子 → 足迹逐格一致 (逐源种子纪律的延续)."""
        from flotsam_pipeline.beaching_trajectory_validation import (
            beaching_footprint,
        )

        kw = dict(
            duration_h=96.0,
            n_particles=300,
            p_beach=1.0,
            jitter_deg=0.8,
            grid_res_deg=0.2,
            seed=7,
        )
        fp1 = beaching_footprint(
            self._uniform_east_field(), 121.0, 31.5, self._t0(), **kw
        )
        fp2 = beaching_footprint(
            self._uniform_east_field(), 121.0, 31.5, self._t0(), **kw
        )
        np.testing.assert_array_equal(fp1["prob"], fp2["prob"])
        assert fp1["n_beached"] == fp2["n_beached"]
