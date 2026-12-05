"""Wave AC1 测试 — 搁浅验证的点源释放 (AB 负结果翻正路径的第一步).

Wave AB 负结果 (均匀离岸源 ρ=−0.113 不显著) 的翻正路径 = 逐河口源解析
释放. 但 `beaching_risk_by_beach` 只支持 **bbox 均匀释放** — AC 探针
(南海 5 河口各 300 粒) 用的正是点源释放, 当时是临时脚本. AC1 把点源
释放固化为战役 API 的正式能力:

    release_points=[(lon, lat, weight), ...]  # 点源清单 (替代/并存 bbox)

- 粒子按权重分配到各源点 (n_i = round(w_i/Σw · n_particles), 余数给
  最大权重源, 总数守恒), 各源同 release_date 释放;
- 与 bbox 模式互斥 (同给 → ValueError); 单源退化 = 全部粒子在同一
  点 (源点应在海中, 落陆由调用方保证 — 与探针一致的诚实边界).

预注册的战役通过判据 (AC2 正式战役用, 本波只固化签名):
以"复现观测排序"为准 — 模型搁浅计数与 OSPAR 观测丰度的 Spearman ρ
的 p<0.05 且 ρ>0 为通过; **诚实接受可能仍为负结果** (探针两季均
显著为负, 模型可能确实无法复现该海域格局 — 负结果同样是产出).

钉住 (合成场, 离线):
- 点源释放粒子分配: 权重比例正确 + 总数守恒 + 余数给最大权重源;
- 单源: 全部粒子在该点释放;
- 与 bbox 互斥: 同给 → ValueError; 都不给 → ValueError;
- 搁浅计数链路通: 合成场 + 近岸点源 → 海滩计数 > 0 且账本守恒;
- 判据函数: pass_criteria(rho, p) 的预注册语义 (p<0.05 且 ρ>0).
"""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from tests.pipeline_helpers import START_S, make_current_field


def _field_with_land():
    """合成流场 + 一块陆地掩码 (NaN 带) — 海滩/搁浅的物理前提."""
    lon = np.linspace(120, 125, 51)
    lat = np.linspace(29, 34, 51)
    times = pd.date_range("2000-01-01", periods=5, freq="D").values
    U = np.full((51, 51, 5), 0.3)
    V = np.full((51, 51, 5), 0.1)
    land = lon > 124.5  # 东缘陆地 (lon 124.5-125), (lat,lon,time) 布尔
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


class TestPointReleaseAllocation:
    def _alloc(self, points, n):
        from flotsam_pipeline.beaching_validation import (
            _allocate_point_release,
        )

        return _allocate_point_release(points, n)

    def test_weight_proportional_allocation(self):
        """权重比例分配 + 总数守恒 + 余数给最大权重源."""
        pts = [(121.0, 31.0, 2.0), (122.0, 31.5, 1.0), (123.0, 32.0, 1.0)]
        n_by_src = self._alloc(pts, 300)
        assert sum(n_by_src) == 300
        assert n_by_src[0] == 150  # 2/4 · 300
        assert n_by_src[1] == 75
        assert n_by_src[2] == 75

    def test_remainder_to_largest(self):
        """舍入余数给最大权重源 (总数守恒的确定性归处)."""
        pts = [(121.0, 31.0, 1.0), (122.0, 31.5, 1.0), (123.0, 32.0, 1.0)]
        n_by_src = self._alloc(pts, 100)
        assert sum(n_by_src) == 100
        assert n_by_src == [34, 33, 33]  # 余数给首个最大权重 (并列取先)

    def test_single_point_all_particles(self):
        pts = [(121.0, 31.0, 1.0)]
        assert self._alloc(pts, 50) == [50]


class TestPointReleaseModeExclusivity:
    def test_both_modes_rejected(self):
        from flotsam_pipeline.beaching_validation import beaching_risk_by_beach

        with pytest.raises(ValueError, match="release_points.*release_bbox"):
            beaching_risk_by_beach(
                _field_with_land(),
                release_bbox=(120, 125, 29, 34),
                release_points=[(121.0, 31.0, 1.0)],
                beaches=[{"id": "b1", "lon": 124.8, "lat": 31.0}],
                duration_h=6.0,
            )

    def test_neither_mode_rejected(self):
        from flotsam_pipeline.beaching_validation import beaching_risk_by_beach

        with pytest.raises(ValueError, match="release_bbox|release_points"):
            beaching_risk_by_beach(
                _field_with_land(),
                release_bbox=None,
                beaches=[{"id": "b1", "lon": 124.8, "lat": 31.0}],
                duration_h=6.0,
            )


class TestPointReleaseBeaching:
    def test_point_release_beaches_and_conserves(self):
        """点源 → 东向流 → 陆地海滩搁浅: 计数>0 且账本守恒.

        物理: 均匀东向流 (u=0.3) 把源点粒子推向东缘陆地带 (lon>124.5
        全 NaN → 粒子触陆即搁浅), 海滩设在 124.8 — 搁浅粒子按最近邻
        分配给该海滩.
        """
        from flotsam_pipeline.beaching_validation import beaching_risk_by_beach

        res = beaching_risk_by_beach(
            _field_with_land(),
            # 源 123.8 紧邻陆地 (124.5+): 72h @ 0.3 m/s ≈ 0.87 度, 能推过
            # 掩码边界触发搁浅 (诊断实测 100/100 beached)
            release_points=[(123.8, 31.0, 1.0)],
            beaches=[{"id": "b1", "lon": 124.8, "lat": 31.0}],
            duration_h=72.0,
            n_particles=100,
            p_beach=1.0,
            seed=7,
        )
        assert res["n_released"] == 100
        assert res["n_beached"] + res["n_floating"] + res["n_exited"] == 100
        assert res["counts"]["b1"] > 0
        assert res["ledger_ok"]

    def test_meta_records_point_release(self):
        """meta 如实记点源模式 (审计可辨源口径 — AB 负结果教训)."""
        from flotsam_pipeline.beaching_validation import beaching_risk_by_beach

        res = beaching_risk_by_beach(
            _field_with_land(),
            release_points=[(121.0, 31.0, 1.0), (122.0, 31.5, 2.0)],
            beaches=[{"id": "b1", "lon": 124.8, "lat": 31.0}],
            duration_h=6.0,
            n_particles=60,
        )
        assert res["meta"]["release_mode"] == "points"
        assert res["meta"]["n_point_sources"] == 2


class TestCampaignPassCriteria:
    """AC2 正式战役的预注册通过判据 (本波固化语义, 战役另立)."""

    def test_criteria_semantics(self):
        from flotsam_pipeline.beaching_validation import campaign_pass_criteria

        # 通过: 正相关且显著
        assert campaign_pass_criteria(rho=0.6, p=0.03) is True
        # 不通过: 正相关但不显著
        assert campaign_pass_criteria(rho=0.6, p=0.2) is False
        # 不通过: 显著负相关 (模型与观测反序 — 诚实负结果)
        assert campaign_pass_criteria(rho=-0.58, p=0.048) is False
        # 不通过: 无相关
        assert campaign_pass_criteria(rho=0.0, p=0.9) is False
