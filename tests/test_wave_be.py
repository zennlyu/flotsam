"""Wave BE 测试 — 观测几何诚实化 (幅宽尺度证据 + 核守恒 + 探索铺展).

BD 诚实边界的根因修复, 三个相互独立的机制:

A. **幅宽尺度负证据 (swath_scale_nondetect)** — 负证据超发:
1. 原未检出似然按"整格被观测"计算 (−1.34 nat/航次), surveyed_mask 把每个
   航点 ±1 格 (9 格) 盖章"已巡查" — 而 500 m 幅宽过 10 km 格实际只看到
   ~5%. 后果: 后续无关航次把检出格核心压低 (ε=0.1 下检出格仍 p≈0.1),
   未真看的格被虚假"确认".
2. 修复: swath_coverage 按航迹几何算每格覆盖份额 f; 未检出似然稀释为
   ln((1−p_d·f)/(1−p_fa·f)) (f=1 退化为整格公式); 掩码收紧为足迹实际
   穿过的格; confidence 门控按覆盖加权 (update_count += f).
3. 语义变化 (诚实): 虚警证伪从"任意复飞 N 次"变为搜索几何问题 —
   单点/单线复飞证据量 ~f×(p_d−p_fa), 需割草机式密扫满覆盖才能快速证伪.

B. **检出核证据守恒 (conserve_kernel_mass)** — 检出证据蒸发:
   窄核 (σ~1km) 对粗网格 (10km), 检出点偏离格中心时各格点核权均 ≪1,
   证据大部分丢失 (孪生实测检出偏 1.9-3.2 km → 检出格 p≈0.015 而非
   应有 ~0.13+). 修复: 核窗口内归一 (Σ核权=1), 证据恒定落到最近格点;
   检出恰在格中心时归一为恒等 (旧结果逐位不变).

C. **探索铺展 (exploration spread maximin + 覆盖式证伪)** — 环序聚集:
   BE 下 conf 按覆盖加权, 单遍测绘到不了定论档, 探索器若沿用"权重序
   贪心"会退化为环序聚集 (全部预算堆最内环, Δ36km 永久失明). 修复:
   后验携带 swath_coverage_cumulative 时, 证伪改用累计覆盖份额, 选点
   改最远优先 maximin (弱证据体制下并行搜索最优 = 空间铺展).

预注册判据 (评估先行, 判据固化于此):
- swath_scale_nondetect=False 与默认调用逐位一致 (后向兼容);
- 检出格经 8 次无关单线穿越后 p>0.9 (legacy 同口径 <0.05);
- count=5 虚警可被 4 次满覆盖密扫证伪到 p<0.5 (证伪性保留, 几何化);
- 10 次单点复飞几乎无证据 (p>0.9) — 诚实边界, 非缺陷;
- 只看过 ~5% 的格 conf 不得到"已确认"档 (<0.3, legacy 虚高 >0.7);
- 偏格中心检出: 核守恒后最近格点 p 显著高于不守恒, 且与格中心检出近似;
- 格中心检出: 核守恒逐位后向兼容;
- 覆盖式证伪 + 最远优先选点: 已扫区的假设被否决, 探索转向远端未扫区;
- 孪生 Δ36km: 脱离失明 (n_obs>0) 且检出格 p≥0.5 (BD 诚实边界修复),
  闭环 plan 优于错位先验 prior_top (真值在先验支撑外的溯源价值).
"""

from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT))

from flotsam_pipeline.bayes_assimilation import (  # noqa: E402
    assimilate_bayesian,
    swath_coverage,
)
from flotsam_pipeline.exploration import (  # noqa: E402
    _select_patch_targets,
    build_hypothesis_mass,
    make_source_hypothesis_explorer,
)
from flotsam_pipeline.models import (  # noqa: E402
    DistributionField,
    MissionPlan,
    Observation,
    ProbabilityField,
    ReleaseSource,
    Sortie,
    Waypoint,
)

# 与 test_wave_aw 相同夹具: 31×31 格, dlon=dlat=0.1°
# (中纬度 dlon_km≈9.43, dlat_km≈11.13, 格面积≈105 km²)


def _prior():
    """手工先验: 主热点 (15,15) + 次热点 (5,25), 其余零 (同 AW 夹具)."""
    lon = np.linspace(121, 124, 31)
    lat = np.linspace(30, 33, 31)
    prob = np.zeros((31, 31))
    prob[15, 15] = 0.5
    prob[16, 15] = 0.2
    prob[5, 25] = 0.3
    prob /= prob.sum()
    return ProbabilityField(
        lon=lon, lat=lat, prob=prob, uncertainty=np.zeros_like(prob)
    )


# 目标格 (25,25): 零先验 — 检出/虚警注入与证伪试验场
TGT = (25, 25)
SWATH_KM = 0.5


def _plan_line(lon_c, lat_c, drone_id, t_start, t_end, half_span_deg=0.05):
    """单线穿越: 沿纬度方向横穿 (lon_c, lat_c) 所在格 (跨度=一格宽)."""
    wps = [
        Waypoint(lon=lon_c - half_span_deg, lat=lat_c, t_arrive=t_start + 10),
        Waypoint(lon=lon_c + half_span_deg, lat=lat_c, t_arrive=t_end - 10),
    ]
    s = Sortie(drone_id=drone_id, waypoints=wps, t_start=t_start, t_end=t_end)
    return MissionPlan(sorties=[s], wind_windows=[])


def _plan_point(lon, lat, drone_id, t_start, t_end):
    """单航点计划 (同 AW _plan_over): 一个传感器像元."""
    wp = Waypoint(lon=lon, lat=lat, t_arrive=t_start + 10)
    s = Sortie(drone_id=drone_id, waypoints=[wp], t_start=t_start, t_end=t_end)
    return MissionPlan(sorties=[s], wind_windows=[])


def _plan_lawnmower(lon_c, lat_c, drone_id, t_start, t_end, dlat_deg=0.1):
    """割草机式密扫: 线间距=幅宽, 满覆盖 (lon_c, lat_c) 所在格.

    23 条纬向线 (间距 0.5km≈0.0045°, 展布 ±0.0495° < 半格 0.05°),
    蛇形连接; 足迹面积 ≥ 格面积 → f=1 (clip).
    """
    dlat_line = SWATH_KM / 111.32
    n_lines = int(np.ceil(dlat_deg / dlat_line))
    wps = []
    n_seg = 2 * n_lines - 1
    for k in range(n_lines):
        lat_k = lat_c + (k - (n_lines - 1) / 2.0) * dlat_line
        a = (lon_c - dlat_deg / 2.0, lat_k)
        b = (lon_c + dlat_deg / 2.0, lat_k)
        first, second = (a, b) if k % 2 == 0 else (b, a)
        wps.append(
            Waypoint(
                lon=first[0],
                lat=first[1],
                t_arrive=t_start + (2 * k) / n_seg * (t_end - t_start),
            )
        )
        if k < n_lines - 1:
            wps.append(
                Waypoint(
                    lon=second[0],
                    lat=second[1],
                    t_arrive=t_start + (2 * k + 1) / n_seg * (t_end - t_start),
                )
            )
        else:
            wps.append(Waypoint(lon=second[0], lat=second[1], t_arrive=t_end - 1))
    s = Sortie(drone_id=drone_id, waypoints=wps, t_start=t_start, t_end=t_end)
    return MissionPlan(sorties=[s], wind_windows=[])


# ============================================================
# ① 覆盖份额几何 (swath_coverage)
# ============================================================
class TestSwathCoverage:
    def test_single_line_cross_fraction(self):
        """单线横穿一格: f ≈ 格宽×幅宽/格面积 ≈ 0.045, 其余格为 0."""
        prior = _prior()
        plan = _plan_line(prior.lon[25], prior.lat[25], 0, 0.0, 100.0)
        f = swath_coverage(prior, plan, SWATH_KM)
        assert 0.03 < f[TGT] < 0.06, f"单线覆盖应 ~5%, 实际 {f[TGT]:.4f}"
        assert f.sum() == pytest.approx(f[TGT], rel=1e-12), "不得溢出邻格"

    def test_lawnmower_full_coverage(self):
        """割草机密扫 (线间距=幅宽): f ≥ 0.95 (满覆盖)."""
        prior = _prior()
        plan = _plan_lawnmower(prior.lon[25], prior.lat[25], 0, 0.0, 1000.0)
        f = swath_coverage(prior, plan, SWATH_KM)
        assert f[TGT] >= 0.95, f"密扫应满覆盖, 实际 {f[TGT]:.4f}"

    def test_lone_waypoint_one_frame(self):
        """孤立航点 = 一个传感器像元: f = swath²/格面积 ≈ 0.0024."""
        prior = _prior()
        plan = _plan_point(prior.lon[25], prior.lat[25], 0, 0.0, 100.0)
        f = swath_coverage(prior, plan, SWATH_KM)
        assert f[TGT] == pytest.approx(0.25 / 105.0, rel=0.05)
        assert f[TGT] < 0.01

    def test_coverage_clipped_at_one(self):
        """重复穿越同一格: f ≤ 1 (覆盖份额有界)."""
        prior = _prior()
        plans_wps = []
        for k in range(30):
            p = _plan_line(prior.lon[25], prior.lat[25], 0, 0.0, 100.0)
            plans_wps.extend(p.sorties)
        plan = MissionPlan(sorties=plans_wps, wind_windows=[])
        f = swath_coverage(prior, plan, SWATH_KM)
        assert f[TGT] <= 1.0
        assert f[TGT] > 0.5, "30 次穿越应累积到显著覆盖"

    def test_empty_plan_zero(self):
        prior = _prior()
        f = swath_coverage(prior, MissionPlan(sorties=[], wind_windows=[]), SWATH_KM)
        assert f.sum() == 0.0


# ============================================================
# ② 稀释未检出似然 (assimilate_bayesian, swath_scale_nondetect)
# ============================================================
class TestSwathScaleNondetect:
    def _det_obs(self, prior, count=5, drone_id=0, t=50.0):
        return Observation(
            t=t,
            lon=prior.lon[25],
            lat=prior.lat[25],
            count=count,
            confidence=1.0,
            drone_id=drone_id,
        )

    def test_flag_off_bit_identical(self):
        """后向兼容: 显式 False 与默认调用逐位一致."""
        prior = _prior()
        obs = [
            Observation(
                t=50.0,
                lon=prior.lon[15],
                lat=prior.lat[15],
                count=3,
                confidence=1.0,
                drone_id=0,
            )
        ]
        plans = [
            _plan_line(prior.lon[15], prior.lat[15], 0, 0.0, 100.0),
            _plan_line(prior.lon[25], prior.lat[25], 1, 200.0, 300.0),
        ]
        d_default = assimilate_bayesian(prior, obs, plan=plans)
        d_off = assimilate_bayesian(prior, obs, plan=plans, swath_scale_nondetect=False)
        np.testing.assert_array_equal(d_default.density, d_off.density)
        np.testing.assert_array_equal(d_default.confidence, d_off.confidence)
        np.testing.assert_array_equal(
            d_default.meta["posterior_presence_prob"],
            d_off.meta["posterior_presence_prob"],
        )

    def test_full_coverage_matches_legacy_llr(self):
        """f≈1 时退化为整格公式: 后验与 legacy 近似一致; 邻格不再被误伤."""
        prior = _prior()
        lm = _plan_lawnmower(prior.lon[25], prior.lat[25], 0, 0.0, 1000.0)
        d_be = assimilate_bayesian(
            prior,
            [],
            plan=[lm],
            swath_width_m=500.0,
            swath_scale_nondetect=True,
        )
        d_leg = assimilate_bayesian(prior, [], plan=[lm], swath_width_m=500.0)
        p_be = d_be.meta["posterior_presence_prob"][TGT]
        p_leg = d_leg.meta["posterior_presence_prob"][TGT]
        assert p_be == pytest.approx(
            p_leg, rel=0.05
        ), f"满覆盖应退化为整格公式: BE {p_be:.3e} vs legacy {p_leg:.3e}"
        # 掩码收紧: 未被足迹穿过的邻格 (上一行) 不得获得负证据
        p_be_nb = d_be.meta["posterior_presence_prob"][24, 25]
        p_leg_nb = d_leg.meta["posterior_presence_prob"][24, 25]
        assert p_be_nb > p_leg_nb, "legacy ±1 盖章误伤邻格, BE 不应"

    def test_detection_core_protected_from_unrelated_passes(self):
        """BD 诚实边界修复: 检出格不再被后续无关航次压低.

        count=5 检出 (归属 P1) → p≈0.99; 8 个无关航次单线穿同格:
        BE 下 p>0.9 (每次仅 ~f×0.7 nat 的稀释负证据);
        legacy 下被整格负证据压到 <0.05 (检出被当虚警丢弃的机制).
        """
        prior = _prior()
        det = self._det_obs(prior)
        p1 = _plan_line(prior.lon[25], prior.lat[25], 0, 0.0, 100.0)
        others = [
            _plan_line(
                prior.lon[25],
                prior.lat[25],
                k,
                100.0 * k + 100.0,
                100.0 * k + 200.0,
            )
            for k in range(1, 9)
        ]
        d_be = assimilate_bayesian(
            prior,
            [det],
            plan=[p1] + others,
            swath_width_m=500.0,
            swath_scale_nondetect=True,
        )
        d_leg = assimilate_bayesian(
            prior,
            [det],
            plan=[p1] + others,
            swath_width_m=500.0,
        )
        p_be = d_be.meta["posterior_presence_prob"][TGT]
        p_leg = d_leg.meta["posterior_presence_prob"][TGT]
        assert p_be > 0.9, f"BE 下检出格应稳固, 实际 p={p_be:.4f}"
        assert (
            p_leg < 0.05
        ), f"legacy 整格负证据应压低检出格 (机制自证), 实际 p={p_leg:.4f}"

    def test_false_alarm_refuted_by_dense_resurvey(self):
        """证伪性保留 (几何化): count=5 虚警被 4 次满覆盖密扫证伪 p<0.5.

        虚警注入 +13.5 nat (封顶), 每次满覆盖密扫 −1.34 nat —
        4 次累计超过注入证据量 → 翻转到 p<0.5. 单调下降.
        """
        prior = _prior()
        fa = self._det_obs(prior)  # 虚警 = 无法区分的检出观测
        p1 = _plan_line(prior.lon[25], prior.lat[25], 0, 0.0, 100.0)
        d_inj = assimilate_bayesian(
            prior,
            [fa],
            plan=[p1],
            swath_width_m=500.0,
            swath_scale_nondetect=True,
        )
        p_inj = d_inj.meta["posterior_presence_prob"][TGT]
        assert p_inj > 0.9, f"虚警注入应抬升, 实际 {p_inj:.4f}"

        resurveys = [
            _plan_lawnmower(
                prior.lon[25],
                prior.lat[25],
                k,
                1000.0 * k,
                1000.0 * k + 900.0,
            )
            for k in range(1, 5)
        ]
        p_prev = p_inj
        for m in (2, 4):  # m = 密扫计划数 (不含注入航次 p1)
            d = assimilate_bayesian(
                prior,
                [fa],
                plan=[p1] + resurveys[:m],
                swath_width_m=500.0,
                swath_scale_nondetect=True,
            )
            p_m = d.meta["posterior_presence_prob"][TGT]
            assert p_m < p_prev, f"密扫负证据应单调压低 ({m} 次密扫)"
            p_prev = p_m
        assert p_prev < 0.5, f"4 次满覆盖密扫应证伪虚警, 实际 p={p_prev:.4f}"

    def test_single_point_passes_weak_evidence(self):
        """诚实边界 (非缺陷): 10 次单点复飞几乎无证据, p 仍 >0.9.

        单航点 = 一个像元 (f≈0.0024) — 对 10 km 格近乎零信息.
        AW 的"10 次单点复飞证伪"建立在整格观测虚构上; BE 如实变弱,
        证伪须走密扫几何 (见上一测试).
        """
        prior = _prior()
        fa = self._det_obs(prior)
        p1 = _plan_point(prior.lon[25], prior.lat[25], 0, 0.0, 100.0)
        others = [
            _plan_point(
                prior.lon[25],
                prior.lat[25],
                k,
                100.0 * k + 100.0,
                100.0 * k + 200.0,
            )
            for k in range(1, 11)
        ]
        d = assimilate_bayesian(
            prior,
            [fa],
            plan=[p1] + others,
            swath_width_m=500.0,
            swath_scale_nondetect=True,
        )
        p = d.meta["posterior_presence_prob"][TGT]
        assert p > 0.9, f"单点复飞证据量应近乎零, 实际 p={p:.4f}"

    def test_confidence_coverage_weighted(self):
        """只看过 ~5% 的格不得记为"已确认": conf 门控按覆盖加权."""
        prior = _prior()
        line = _plan_line(prior.lon[25], prior.lat[25], 0, 0.0, 100.0)
        d_be = assimilate_bayesian(
            prior,
            [],
            plan=[line],
            swath_width_m=500.0,
            swath_scale_nondetect=True,
        )
        d_leg = assimilate_bayesian(prior, [], plan=[line], swath_width_m=500.0)
        assert (
            d_be.confidence[TGT] < 0.3
        ), f"5% 覆盖不是完整确认, conf={d_be.confidence[TGT]:.3f}"
        assert d_leg.confidence[TGT] > 0.7, "legacy 虚高确认 (机制自证)"

    def test_meta_records_flag(self):
        prior = _prior()
        d_on = assimilate_bayesian(prior, [], swath_scale_nondetect=True)
        d_off = assimilate_bayesian(prior, [])
        assert d_on.meta["swath_scale_nondetect"] is True
        assert d_off.meta["swath_scale_nondetect"] is False


# ============================================================
# ③ 检出核证据守恒 (conserve_kernel_mass)
# ============================================================
class TestConserveKernelMass:
    def _det(self, prior, lon, lat, count=1):
        return Observation(
            t=50.0, lon=lon, lat=lat, count=count, confidence=1.0, drone_id=0
        )

    def test_on_center_bit_identical(self):
        """检出恰在格中心: 核窗口和 ≈1, 归一为恒等 → 逐位后向兼容."""
        prior = _prior()
        lon, lat = prior.lon[25], prior.lat[25]
        d_keep = assimilate_bayesian(
            prior,
            [self._det(prior, lon, lat)],
            swath_width_m=500.0,
            conserve_kernel_mass=True,
        )
        d_leg = assimilate_bayesian(
            prior,
            [self._det(prior, lon, lat)],
            swath_width_m=500.0,
        )
        np.testing.assert_array_equal(
            d_keep.meta["posterior_presence_prob"],
            d_leg.meta["posterior_presence_prob"],
        )

    def test_off_center_evidence_conserved(self):
        """检出偏离格中心 2km: 核守恒把证据集中到最近格点, 不再蒸发.

        窄核 σ=1km 下偏 2km 的检出, 最近格点核权仅 exp(−2)≈0.135 —
        不守恒时证据大部分丢失; 守恒后最近格点 p 应与格中心检出近似.
        """
        prior = _prior()
        lon_c, lat_c = prior.lon[25], prior.lat[25]
        off = 2.0 / 111.32  # 2km 纬度偏移
        d_keep = assimilate_bayesian(
            prior,
            [self._det(prior, lon_c, lat_c + off)],
            swath_width_m=500.0,
            prior_robustness=0.1,
            conserve_kernel_mass=True,
        )
        d_leg = assimilate_bayesian(
            prior,
            [self._det(prior, lon_c, lat_c + off)],
            swath_width_m=500.0,
            prior_robustness=0.1,
        )
        p_keep = d_keep.meta["posterior_presence_prob"][25, 25]
        p_leg = d_leg.meta["posterior_presence_prob"][25, 25]
        assert (
            p_keep > p_leg
        ), f"核守恒应抬高偏格中心检出的最近格点 p: {p_keep:.4f} vs {p_leg:.4f}"
        # 守恒后偏 2km 检出 ≈ 格中心检出 (证据不再随亚格位置蒸发)
        d_center = assimilate_bayesian(
            prior,
            [self._det(prior, lon_c, lat_c)],
            swath_width_m=500.0,
            prior_robustness=0.1,
            conserve_kernel_mass=True,
        )
        p_center = d_center.meta["posterior_presence_prob"][25, 25]
        assert p_keep == pytest.approx(
            p_center, rel=0.2
        ), f"守恒后偏移检出应近似格中心检出: {p_keep:.4f} vs {p_center:.4f}"

    def test_meta_records_flag(self):
        prior = _prior()
        d_on = assimilate_bayesian(prior, [], conserve_kernel_mass=True)
        d_off = assimilate_bayesian(prior, [])
        assert d_on.meta["conserve_kernel_mass"] is True
        assert d_off.meta["conserve_kernel_mass"] is False


# ============================================================
# ④ 探索铺展: 覆盖式证伪 + 最远优先 maximin 选点
# ============================================================
def _make_field(lon, lat, n_time=3):
    import xarray as xr

    times = np.arange(n_time, dtype=np.float64) * 3600 + 1.7e9
    shape = (n_time, len(lat), len(lon))
    ds = xr.Dataset(
        {
            "U": (["time", "lat", "lon"], np.full(shape, 0.2)),
            "V": (["time", "lat", "lon"], np.full(shape, 0.1)),
        },
        coords={"lon": lon, "lat": lat, "time": times},
    )
    from flotsam_pipeline.numpy_advector import CurrentField2D

    return CurrentField2D(ds)


def _make_dist(lon, lat, confidence=0.1, meta=None):
    nlat, nlon = len(lat), len(lon)
    density = np.zeros((nlat, nlon))
    density[nlat // 2, nlon // 2] = 1.0
    return DistributionField(
        lon=lon,
        lat=lat,
        density=density,
        confidence=np.full((nlat, nlon), confidence),
        meta=meta or {},
    )


class TestExplorerSpread:
    @pytest.fixture()
    def patch_setup(self):
        lon = np.round(np.arange(121.0, 122.0, 0.1), 6)  # 10
        lat = np.round(np.arange(30.0, 31.0, 0.1), 6)  # 10
        dist = _make_dist(lon, lat, confidence=0.1)
        stack = np.zeros((2, 10, 10))
        for yi, xi in [(2, 2), (2, 3), (3, 2), (3, 3)]:
            stack[0, yi, xi] = 1.0  # 区块 A
        for yi, xi in [(7, 7), (7, 8), (8, 7), (8, 8)]:
            stack[1, yi, xi] = 1.0  # 区块 B (~55km 外)
        water = np.ones((10, 10), dtype=bool)
        return dist, stack, water

    def test_spread_prefers_farthest_from_swept(self, patch_setup):
        """cov_cum 标记区块 A 已扫 → 最远优先选点先探区块 B (铺展)."""
        dist, stack, water = patch_setup
        cov_cum = np.zeros((10, 10))
        cov_cum[2, 2] = cov_cum[2, 3] = cov_cum[3, 2] = cov_cum[3, 3] = 1.0
        weights = np.array([1.0, 1.0])
        targets = _select_patch_targets(
            dist,
            stack,
            weights,
            top_k=4,
            resolved_conf=0.5,
            water_mask=water,
            cov_cum=cov_cum,
        )
        cells = {(yi, xi) for yi, xi, _ in targets}
        assert cells == {
            (7, 7),
            (7, 8),
            (8, 7),
            (8, 8),
        }, f"已扫区 A 应被避开, 先探最远的区块 B, 实际 {cells}"

    def test_no_cov_falls_back_to_weight_greedy(self, patch_setup):
        """cov_cum=None (legacy): 权重序贪心, 等权时先探区块 A (索引序)."""
        dist, stack, water = patch_setup
        weights = np.array([1.0, 1.0])
        targets = _select_patch_targets(
            dist,
            stack,
            weights,
            top_k=4,
            resolved_conf=0.5,
            water_mask=water,
            cov_cum=None,
        )
        cells = {(yi, xi) for yi, xi, _ in targets}
        assert cells == {(2, 2), (2, 3), (3, 2), (3, 3)}

    def test_coverage_veto_downweights_swept_hypothesis(self):
        """覆盖式证伪: 假设羽流落在 cov_cum≥阈值 + 低 p 区 → 被否决."""
        lon = np.round(np.arange(121.0, 123.0 + 0.05, 0.1), 6)
        lat = np.round(np.arange(30.0, 32.0 + 0.05, 0.1), 6)
        field = _make_field(lon, lat)
        src = [ReleaseSource(lon=122.0, lat=31.0, n_particles=400, label="s")]
        bbox = (121.0, 123.0, 30.0, 32.0)
        mass, _, _, stack = build_hypothesis_mass(
            field,
            src,
            duration_h=6.0,
            bbox=bbox,
            radii_deg=(0.3,),
            n_directions=4,
            seed=11,
            return_stack=True,
        )
        east_cells = np.argwhere(stack[0] > 0)
        assert len(east_cells) > 0

        dist = _make_dist(lon, lat, confidence=0.1)
        p = np.full(dist.confidence.shape, 0.5)
        cov_cum = np.zeros(dist.confidence.shape)
        for yi, xi in east_cells:
            cov_cum[yi, xi] = 0.9  # 高累计覆盖
            p[yi, xi] = 0.05  # 低存在概率
        dist.meta["posterior_presence_prob"] = p
        dist.meta["swath_coverage_cumulative"] = cov_cum

        explore = make_source_hypothesis_explorer(
            field,
            src,
            duration_h=6.0,
            bbox=bbox,
            radii_deg=(0.3,),
            n_directions=4,
        )
        targets = explore(dist, top_k=2)
        assert explore.explorer_meta()["n_falsified_hypotheses"] >= 1
        assert explore.explorer_meta()["selection_mode"].startswith("spread_maximin")
        veto_cells = {(yi, xi) for yi, xi, _ in targets}
        assert not veto_cells & {
            tuple(c) for c in east_cells
        }, "被覆盖证伪的假设区不应再作为探索目标"


# ============================================================
# ⑤ 孪生 E2E: Δ36km 盲区 — 脱离失明 + 检出可信 + 溯源优于错位先验
# ============================================================
class TestTwinBE2E2E:
    def test_blind_regime_authentic_localization(self, tmp_path, monkeypatch, capsys):
        """预注册判据 (BE 生产口径 = 默认): Δ36km 错位源, 6 轮.

        断言稳健部分 (不钉单种子幸运的拦截命中):
        - 脱离失明: n_obs > 0 (对照 exploration=False 复现完全失明);
        - 检出可信: 检出格后验存在概率 ≥0.5 (BD 诚实边界修复 — legacy
          下检出格被压到 ~0.015, 检出被当虚警丢弃);
        - 溯源价值: 闭环回收 plan 优于错位先验 prior_top (真值在先验
          支撑外, 先验基线平流到错误位置, plan 须靠检出定位).
        拦截命中率对随机零分布的胜出依赖预算/半径 (剂量-响应见 CHANGELOG
        BE, 实测 R15 6/7 种子), 不作单种子硬断言以免假阳性.
        """
        from flotsam_pipeline.recovery_validation import run_twin_experiment
        from flotsam_pipeline.sample_data import generate_sample_data

        sample_nc = tmp_path / "sample.nc"
        generate_sample_data(sample_nc, verbose=False)
        monkeypatch.setenv("FLOTSAM_ECCO_NC", str(sample_nc))

        common = dict(
            region_key="yangtze",
            duration_h=24.0,
            rounds=6,
            horizon_h=12.0,
            radii_km=(15.0,),
            n_truth=8000,
            n_random=20,
            truth_source_offset_deg=(0.3, -0.2),
            seed=7,
            verbose=False,
        )
        res_on = run_twin_experiment(exploration=True, **common)
        res_off = run_twin_experiment(exploration=False, **common)
        capsys.readouterr()

        # 对照: 无探索的纯开发闭环在支撑外失明
        assert res_off["n_observations"] == 0

        # 预注册: 脱离失明
        assert res_on["n_observations"] > 0
        assert res_on["meta"]["swath_scale_nondetect"] is True
        assert res_on["meta"]["conserve_kernel_mass"] is True

        # 预注册: 检出格可信 (BD 诚实边界修复的核心指标)
        det_p = [d["p_presence"] for d in res_on["detection_cell_presence"]]
        assert det_p, "应有检出格自证"
        assert (
            max(det_p) >= 0.5
        ), f"检出格后验存在概率应 ≥0.5 (检出被采信), 实际 {det_p}"

        # 预注册: 闭环溯源优于错位先验 (先验在盲区平流到错误位置)
        h = res_on["hit_rates"]["R=15.0km"]
        assert (
            h["plan"] > h["prior_top"]
        ), f"闭环应优于错位先验: plan={h['plan']:.3f} vs prior_top={h['prior_top']:.3f}"
