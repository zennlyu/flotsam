"""Wave BZ 测试 — 陆掩码源移到最近湿格 (BV 预注册的离线 ecco 退化修复).

背景 (BV 次生发现): 粗分辨率流场 (ECCO 1°) 把窄河口掩成陆格 (U/V 全 NaN),
直接在陆格释放粒子会使其原地不动, 该源先验坍缩为**陆上点质量**. 实测真实
ECCO 下长江口 3 源中 2 源 (苏北口/杭州湾) 被掩 → 全源先验 24h 仅 10 格.
BZ 在 build_probability_field 里把干格源移到最近湿格中心 (粗格粒子追踪的
标准亚格修正), 并在 meta.relocated_sources 如实记录迁移.

**关键设计 — 迁移为 opt-in (relocate_dry_sources, 默认 False)**: 仅生产先验
(run_pipeline) 开启. 受控孪生 (offset 真值) 必须保持关闭 — 否则真值源被移动,
破坏"真值 = 先验源 + 已知 Δ"的受控几何 (实测 BD/BE/BF 孪生即因通用迁移而
回归, 故改为 opt-in).

逐位不变保证: 默认 False → 对所有既有 build 调用方逐位不变; 开启后源在湿格
→ 也不移、meta 不加 relocated_sources 键. 细流场 (HYCOM 1/12°) 与 BV pin 的
合成样例场源全湿 → 生产/测试路径零影响.

本测试钉住:
1. 纯函数 _relocate_dry_sources_to_water: 湿源不动; 干源移到唯一最近湿格,
   from/to/dist 记录正确; 全场无湿格 → 原样返回不崩.
2. 行为 (opt-in): 干源 + relocate_dry_sources=True → meta.relocated_sources
   记录, 先验质量离开原陆格 (纯东向流 + 零扩散下原格以西无质量).
3. 默认关闭 (逐位不变): 干源 + 默认 False → 无 relocated_sources 键, 质量留
   原位 (既有调用方/受控真值不受影响).
4. 湿源即使 opt-in 也不产生迁移键.
"""

import numpy as np
import pandas as pd
import xarray as xr


def _field_with_land_column():
    """lon=[0,1,2], lat=[0,1]; lon=0 整列为陆 (NaN), 其余湿, U=0.1 东向.

    源 (0.0,0.0) 落陆格 → 唯一最近湿格 = 同行东邻 (lon=1.0,lat=0.0),
    距离 1° 经度 @lat0 = 111.32 km (无纬度并列, 判据唯一).
    """
    from flotsam_pipeline.numpy_advector import CurrentField2D

    lon = np.array([0.0, 1.0, 2.0])
    lat = np.array([0.0, 1.0])
    times = pd.date_range("2024-01-01", periods=2, freq="h").values
    U = np.full((len(lat), len(lon)), 0.1)
    V = np.zeros((len(lat), len(lon)))
    U[:, 0] = np.nan  # lon=0 整列陆地
    V[:, 0] = np.nan
    ds = xr.Dataset(
        {
            "U": (("lat", "lon", "time"), np.repeat(U[:, :, None], 2, axis=2)),
            "V": (("lat", "lon", "time"), np.repeat(V[:, :, None], 2, axis=2)),
        },
        coords={"lon": lon, "lat": lat, "time": times},
    )
    return CurrentField2D(ds)


def _all_wet_field():
    """同网格但全湿 (对照逐位不变)."""
    from flotsam_pipeline.numpy_advector import CurrentField2D

    lon = np.array([0.0, 1.0, 2.0])
    lat = np.array([0.0, 1.0])
    times = pd.date_range("2024-01-01", periods=2, freq="h").values
    U = np.full((len(lat), len(lon)), 0.1)
    V = np.zeros((len(lat), len(lon)))
    ds = xr.Dataset(
        {
            "U": (("lat", "lon", "time"), np.repeat(U[:, :, None], 2, axis=2)),
            "V": (("lat", "lon", "time"), np.repeat(V[:, :, None], 2, axis=2)),
        },
        coords={"lon": lon, "lat": lat, "time": times},
    )
    return CurrentField2D(ds)


class TestRelocateDrySources:
    def test_wet_source_untouched(self):
        from flotsam_pipeline.models import ReleaseSource
        from flotsam_pipeline.probability_field import _relocate_dry_sources_to_water

        field = _field_with_land_column()
        src = ReleaseSource(lon=1.0, lat=0.0, n_particles=10, label="wet")
        eff, rel = _relocate_dry_sources_to_water(field, [src])
        assert len(eff) == 1
        assert (eff[0].lon, eff[0].lat) == (1.0, 0.0), "湿源不得移动"
        assert rel == [], "湿源不应产生迁移记录"

    def test_dry_source_moves_to_nearest_wet(self):
        from flotsam_pipeline.models import ReleaseSource
        from flotsam_pipeline.probability_field import _relocate_dry_sources_to_water

        field = _field_with_land_column()
        src = ReleaseSource(lon=0.0, lat=0.0, n_particles=10, label="dry")
        eff, rel = _relocate_dry_sources_to_water(field, [src])
        assert len(eff) == 1
        assert (
            abs(eff[0].lon - 1.0) < 1e-9 and abs(eff[0].lat - 0.0) < 1e-9
        ), f"干源应移到唯一最近湿格 (1.0,0.0), 得到 ({eff[0].lon},{eff[0].lat})"
        # 其余字段保留
        assert eff[0].label == "dry" and eff[0].n_particles == 10
        assert len(rel) == 1
        m = rel[0]
        assert m["label"] == "dry"
        assert (m["from_lon"], m["from_lat"]) == (0.0, 0.0)
        assert abs(m["to_lon"] - 1.0) < 1e-9 and abs(m["to_lat"] - 0.0) < 1e-9
        assert abs(m["dist_km"] - 111.32) < 0.5, f"位移应≈111.32km, 得 {m['dist_km']}"

    def test_no_wet_cell_returns_unchanged(self):
        from flotsam_pipeline.models import ReleaseSource
        from flotsam_pipeline.numpy_advector import CurrentField2D
        from flotsam_pipeline.probability_field import _relocate_dry_sources_to_water

        lon = np.array([0.0, 1.0])
        lat = np.array([0.0])
        times = pd.date_range("2024-01-01", periods=1, freq="h").values
        U = np.full((len(lat), len(lon)), np.nan)
        V = np.full((len(lat), len(lon)), np.nan)
        ds = xr.Dataset(
            {
                "U": (("lat", "lon", "time"), U[:, :, None]),
                "V": (("lat", "lon", "time"), V[:, :, None]),
            },
            coords={"lon": lon, "lat": lat, "time": times},
        )
        field = CurrentField2D(ds)
        src = ReleaseSource(lon=0.0, lat=0.0, n_particles=5, label="x")
        eff, rel = _relocate_dry_sources_to_water(field, [src])
        assert len(eff) == 1 and rel == [], "全场无湿格 → 原样返回, 不崩不记"


class TestBuildFieldRelocation:
    def test_opt_in_relocates_dry_source_and_mass_leaves_land(self):
        from flotsam_pipeline.models import ReleaseSource
        from flotsam_pipeline.probability_field import build_probability_field

        field = _field_with_land_column()
        src = ReleaseSource(lon=0.0, lat=0.0, n_particles=400, label="river")
        pf = build_probability_field(
            field,
            [src],
            duration_h=24.0,
            grid_res_deg=0.1,
            bbox=(-0.5, 2.5, -0.5, 1.5),
            eddy_diffusivity=0.0,
            windage=0.0,
            seed=1,
            relocate_dry_sources=True,
        )
        rel = pf.meta.get("relocated_sources")
        assert rel, "开启迁移时干源应记录到 meta.relocated_sources"
        assert abs(rel[0]["to_lon"] - 1.0) < 1e-9
        # 纯东向流 + 零扩散: 质量自 (1,0) 向东, 原陆格以西 (lon<0.5) 无质量
        west = pf.prob[:, pf.lon < 0.5]
        assert float(west.sum()) == 0.0, "迁移后先验质量不得留在原陆格以西"
        assert float(pf.prob.sum()) > 0.99, "迁移后源质量应保留 (归一)"

    def test_default_off_dry_source_untouched_bit_identity(self):
        """默认 relocate_dry_sources=False: 干源不迁移 — 既有调用方逐位不变.

        这是 BZ 的关键安全保证: 受控孪生 (offset 真值) 与所有现有 build 调用
        走默认路径, 真值源绝不被移动 (否则会破坏'真值=先验源+已知Δ'几何,
        实测 BD/BE/BF 孪生即因此回归).
        """
        from flotsam_pipeline.models import ReleaseSource
        from flotsam_pipeline.probability_field import build_probability_field

        field = _field_with_land_column()
        src = ReleaseSource(lon=0.0, lat=0.0, n_particles=400, label="river")
        pf = build_probability_field(
            field,
            [src],
            duration_h=24.0,
            grid_res_deg=0.1,
            bbox=(-0.5, 2.5, -0.5, 1.5),
            eddy_diffusivity=0.0,
            windage=0.0,
            seed=1,
        )
        assert (
            "relocated_sources" not in pf.meta
        ), "默认关闭时 meta 不得含 relocated_sources (逐位不变)"
        # 不迁移 → 粒子在原陆格原地不动 (NaN 流场), 质量留在西侧原位
        west = pf.prob[:, pf.lon < 0.5]
        assert float(west.sum()) > 0.9, "默认关闭时干源质量应留在原位 (不迁移)"

    def test_wet_source_no_relocation_key_even_opted_in(self):
        from flotsam_pipeline.models import ReleaseSource
        from flotsam_pipeline.probability_field import build_probability_field

        field = _all_wet_field()
        src = ReleaseSource(lon=1.0, lat=0.0, n_particles=400, label="river")
        pf = build_probability_field(
            field,
            [src],
            duration_h=24.0,
            grid_res_deg=0.1,
            bbox=(-0.5, 2.5, -0.5, 1.5),
            eddy_diffusivity=0.0,
            windage=0.0,
            seed=1,
            relocate_dry_sources=True,
        )
        assert (
            "relocated_sources" not in pf.meta
        ), "全湿源即使开启迁移也不得产生 relocated_sources (湿源不动)"
