"""Wave BQ 测试 — 反向平流逆推源溯源 (自动溯源能力 + 诚实边界).

BQ 把"已定位的污染"沿流场**反向平流逆推**回释放源, 交付用户目标的"自动溯源":
闭环定位后取后验确认格 (conf≥0.7) → backtrack_2d 反向积分 duration_h (与正向预测
同物理 windage=0.02+气候风) → 对注册源清单做**质量加权**归因 (attribute_sources
新增 weights). 预验证 (错位源孪生 Δ≈36km): 真羽流格反推到真源中位 ≈18km; 清单正确
时归因指向清单源 (低未归因), 清单错位时如实报高未归因 (清单错误信号, 不硬归因).

诚实边界 (预验证否定, 不 ship): zone 级"回溯源一致性"**不能**安全剔除残留假区 —
多源 + 反向 ≈30km 不确定度使真区也远离某给定源 (基线不同真区反推到相距 89-96km 的
不同源), 一致性判据会误删真区. 故 BQ 只交付溯源能力, 不做假区过滤.

钉住:
- attribute_sources 质量加权 (weights): None=等权后向兼容; 给定=按权重份额;
  形状不匹配抛错; 全零权重如实记未归因.
- attribute_confirmed_plume: 合成均匀场把确认簇正确归因到上游源 (而非远源);
  无确认格返回 None.
- 真实(合成样例)场往返: 正向 advect_2d(windage=0.02+风) 24h → 反向 backtrack 24h,
  回收误差 <1km (反向中点法 二阶 + additive 风漂形式与正向一致 + 陆地掩码边界).
- run_twin_experiment 接入: attribute_source=True → out/meta 含 source_attribution;
  缺省 → 无该键 (默认逐位不变); 开/关同种子其余输出逐位一致.
"""

import numpy as np
import pandas as pd
import pytest
import xarray as xr


def _uniform_field(u=0.3, v=0.1):
    """合成均匀流场 (u 东 + v 北), 5 个日步 (稳态)."""
    from flotsam_pipeline.numpy_advector import CurrentField2D

    lon = np.linspace(120, 125, 51)
    lat = np.linspace(29, 34, 51)
    U = np.full((len(lat), len(lon)), u)
    V = np.full_like(U, v)
    times = pd.date_range("2000-01-01", periods=5, freq="D").values
    ds = xr.Dataset(
        {
            "U": (["lat", "lon", "time"], np.repeat(U[:, :, None], 5, axis=2)),
            "V": (["lat", "lon", "time"], np.repeat(V[:, :, None], 5, axis=2)),
        },
        coords={"lon": lon, "lat": lat, "time": times},
    )
    return CurrentField2D(ds)


class TestAttributeSourcesMassWeighting:
    def _sources(self):
        from flotsam_pipeline.models import ReleaseSource

        return [
            ReleaseSource(lon=122.0, lat=31.0, label="A"),
            ReleaseSource(lon=123.0, lat=31.0, label="B"),
        ]

    def test_weights_none_equals_equal_weight(self):
        from flotsam_pipeline.backtrack import attribute_sources

        srcs = self._sources()
        blon = np.array([122.0, 123.0])
        blat = np.array([31.0, 31.0])
        a_none = attribute_sources(blon, blat, srcs, radius_km=25.0)
        a_ones = attribute_sources(blon, blat, srcs, radius_km=25.0, weights=np.ones(2))
        assert a_none.fractions == a_ones.fractions == pytest.approx([0.5, 0.5])
        assert a_none.unattributed == pytest.approx(0.0)

    def test_mass_weighted_fractions(self):
        from flotsam_pipeline.backtrack import attribute_sources

        srcs = self._sources()
        # A 处权重 3, B 处权重 1 → 质量加权 A=75% (等权则各 50%)
        blon = np.array([122.0, 123.0])
        blat = np.array([31.0, 31.0])
        attr = attribute_sources(
            blon, blat, srcs, radius_km=25.0, weights=np.array([3.0, 1.0])
        )
        assert attr.fractions == pytest.approx([0.75, 0.25])
        assert attr.unattributed == pytest.approx(0.0)

    def test_weights_shape_mismatch_raises(self):
        from flotsam_pipeline.backtrack import attribute_sources

        with pytest.raises(ValueError):
            attribute_sources(
                np.array([122.0, 123.0]),
                np.array([31.0, 31.0]),
                self._sources(),
                radius_km=25.0,
                weights=np.array([1.0]),  # 长度不匹配
            )

    def test_all_zero_weights_unattributed(self):
        from flotsam_pipeline.backtrack import attribute_sources

        attr = attribute_sources(
            np.array([122.0]),
            np.array([31.0]),
            self._sources(),
            radius_km=25.0,
            weights=np.array([0.0]),
        )
        assert attr.unattributed == pytest.approx(1.0)
        assert attr.fractions == pytest.approx([0.0, 0.0])


class TestAttributeConfirmedPlume:
    def _blob_dist(self, field, src_lon, src_lat, duration_h=24.0):
        """把源正向平流 duration_h, 在终点处放一个已确认密度簇."""
        from flotsam_pipeline.models import DistributionField
        from flotsam_pipeline.numpy_advector import advect_2d

        t0 = float(field.time[0])
        p0 = xr.Dataset(
            {
                "lon": ("p_id", np.array([src_lon])),
                "lat": ("p_id", np.array([src_lat])),
                "release_date": (
                    "p_id",
                    np.array(
                        [pd.Timestamp(t0, unit="s").to_datetime64()],
                        dtype="datetime64[s]",
                    ),
                ),
            },
            coords={"p_id": np.arange(1)},
        )
        n_steps = int(duration_h * 2)  # dt=1800s
        fwd = advect_2d(
            field, p0, t0, dt=1800.0, num_timesteps=n_steps, save_every=n_steps
        )
        elon = float(fwd.lon.values[0, -1])
        elat = float(fwd.lat.values[0, -1])

        lon = np.linspace(120, 125, 51)
        lat = np.linspace(29, 34, 51)
        density = np.zeros((len(lat), len(lon)))
        confidence = np.full((len(lat), len(lon)), 0.1)
        xi = int(np.argmin(np.abs(lon - elon)))
        yi = int(np.argmin(np.abs(lat - elat)))
        density[yi - 1 : yi + 2, xi - 1 : xi + 2] = 1.0
        confidence[yi - 1 : yi + 2, xi - 1 : xi + 2] = 0.9
        density = density / density.sum()
        return (
            DistributionField(
                lon=lon, lat=lat, density=density, confidence=confidence, meta={}
            ),
            t0,
        )

    def test_attributes_to_upstream_source(self):
        from flotsam_pipeline.backtrack import attribute_confirmed_plume
        from flotsam_pipeline.models import ReleaseSource

        field = _uniform_field()
        near = ReleaseSource(lon=122.0, lat=31.0, label="近源")
        far = ReleaseSource(lon=124.0, lat=33.0, label="远源")
        dist, t0 = self._blob_dist(field, near.lon, near.lat, duration_h=24.0)

        attr = attribute_confirmed_plume(
            dist,
            field,
            [near, far],
            t_end=t0 + 24 * 3600,
            duration_h=24.0,
            windage=0.0,  # 纯流, 与 _blob_dist 正向一致
            radius_km=25.0,
        )
        assert attr is not None
        assert attr.dominant_source == "近源"
        assert attr.fractions[0] > 0.9  # 近源
        assert attr.fractions[1] == pytest.approx(0.0)  # 远源
        assert attr.unattributed < 0.1

    def test_no_confirmed_cells_returns_none(self):
        from flotsam_pipeline.backtrack import attribute_confirmed_plume
        from flotsam_pipeline.models import DistributionField, ReleaseSource

        field = _uniform_field()
        lon = np.linspace(120, 125, 51)
        lat = np.linspace(29, 34, 51)
        density = np.zeros((len(lat), len(lon)))
        density[20, 20] = 1.0
        confidence = np.full((len(lat), len(lon)), 0.1)  # 全部低于阈值
        dist = DistributionField(
            lon=lon, lat=lat, density=density, confidence=confidence, meta={}
        )
        attr = attribute_confirmed_plume(
            dist,
            field,
            [ReleaseSource(lon=122.0, lat=31.0, label="A")],
            t_end=float(field.time[0]) + 24 * 3600,
            duration_h=24.0,
            windage=0.0,
        )
        assert attr is None


class TestBacktrackRoundtripRealisticField:
    def test_windage_roundtrip_localizes_source(self, tmp_path, monkeypatch):
        """真实(合成样例)场: 正向 24h(windage=0.02+气候风) → 反向 24h 回到源.

        钉住反向中点法二阶精度 + additive 风漂形式与正向 advect_2d 一致 +
        陆地掩码 no-beaching 边界 — 即溯源的数值自洽 (时变输运误差属 BJ/BK 边界).
        """
        from flotsam_pipeline.backtrack import _haversine_km, backtrack_2d
        from flotsam_pipeline.hycom_currents import load_current_field
        from flotsam_pipeline.numpy_advector import advect_2d
        from flotsam_pipeline.regions import get_region
        from flotsam_pipeline.sample_data import generate_sample_data
        from flotsam_pipeline.wind_climate import climate_wind_u_v

        sample_nc = tmp_path / "sample.nc"
        generate_sample_data(sample_nc, verbose=False)
        monkeypatch.setenv("FLOTSAM_ECCO_NC", str(sample_nc))
        region = get_region("yangtze")
        field, _ = load_current_field(source="ecco", bbox=region.bbox)
        t0 = float(field.time[0])

        errs = []
        for s in region.sources:
            p0 = xr.Dataset(
                {
                    "lon": ("p_id", np.array([s.lon])),
                    "lat": ("p_id", np.array([s.lat])),
                    "release_date": (
                        "p_id",
                        np.array(
                            [pd.Timestamp(t0, unit="s").to_datetime64()],
                            dtype="datetime64[s]",
                        ),
                    ),
                },
                coords={"p_id": np.arange(1)},
            )
            fwd = advect_2d(
                field,
                p0,
                t0,
                dt=1800.0,
                num_timesteps=48,
                save_every=48,
                windage=0.02,
                wind_uv_fn=climate_wind_u_v,
            )
            elon = float(fwd.lon.values[0, -1])
            elat = float(fwd.lat.values[0, -1])
            blon, blat = backtrack_2d(
                field,
                np.array([elon]),
                np.array([elat]),
                t0 + 24 * 3600,
                duration_h=24.0,
                windage=0.02,
                wind_uv_fn=climate_wind_u_v,
            )
            errs.append(float(_haversine_km(blon[0], blat[0], s.lon, s.lat)))
        assert len(errs) == len(region.sources)
        assert len(errs) >= 1
        assert max(errs) < 1.0, f"往返误差应 <1km, 得到 {errs}"


class TestTwinAttributeSource:
    def _twin(self, **kw):
        from flotsam_pipeline.recovery_validation import run_twin_experiment

        base = dict(
            region_key="yangtze",
            duration_h=24.0,
            rounds=2,
            n_drones=2,
            horizon_h=12.0,
            radii_km=(10.0,),
            n_truth=1500,
            n_random=10,
            truth_source_offset_deg=None,
            exploration=True,
            seed=1,
            sensor_false_alarm=0.0,
            verbose=False,
        )
        base.update(kw)
        return run_twin_experiment(**base)

    def test_attribution_present_when_enabled(self):
        out = self._twin(attribute_source=True)
        assert "source_attribution" in out
        assert "source_attribution" in out["meta"]
        sa = out["source_attribution"]
        if sa is not None:  # 有确认格时
            for key in (
                "source_labels",
                "fractions",
                "unattributed",
                "dominant_source",
                "radius_km",
                "n_backtracked_cells",
                "duration_h",
            ):
                assert key in sa
            assert len(sa["source_labels"]) == len(sa["fractions"])
            assert 0.0 <= sa["unattributed"] <= 1.0

    def test_attribution_absent_by_default(self):
        out = self._twin()
        assert (
            "source_attribution" not in out
        ), "attribute_source 缺省时不得产生键 (默认逐位不变)"
        assert "source_attribution" not in out["meta"]

    def test_on_off_otherwise_bit_identical(self):
        on = self._twin(attribute_source=True)
        off = self._twin(attribute_source=False)
        # 溯源在闭环/回收之后计算, 不回灌 — 其余输出应逐位一致
        assert on["hit_rates"] == off["hit_rates"]
        assert on["n_zones"] == off["n_zones"]
        assert on["n_observations"] == off["n_observations"]
        assert on["converged"] == off["converged"]
        assert [
            (z["lon"], z["lat"], z["intercept_lon"], z["intercept_lat"])
            for z in on["zones"]
        ] == [
            (z["lon"], z["lat"], z["intercept_lon"], z["intercept_lat"])
            for z in off["zones"]
        ]
