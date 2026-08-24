"""Wave AV 测试 — 跨源闭环 (GLORYS 当真相, HYCOM 当预测).

打破 AL 以来仿真闭环的自循环证明: 原 drone_simulator 的 ground truth
从预测概率场自己采样 → "同化提升"是同义反复. AV 用独立场生成真相,
回答非循环问题: "当真相与预测分歧达到两家业务系统间分歧量级时,
勘察+同化能否收敛?"

全离线合成场测试; 真实数据路径经注入点替换.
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

T0 = float(pd.Timestamp("2024-06-01", tz="UTC").timestamp())
BBOX = (122.0, 126.0, 29.5, 33.0)


def _field(u, v):
    lo = np.linspace(121.0, 127.0, 49)
    la = np.linspace(29.0, 33.5, 37)
    LON, LAT = np.meshgrid(lo, la)
    U = np.full_like(LON, u)
    V = np.full_like(LON, v)
    n = 60
    times = pd.date_range("2024-06-01", periods=n, freq="h").values
    ds = xr.Dataset(
        {
            "U": (("lat", "lon", "time"), np.repeat(U[:, :, None], n, axis=2)),
            "V": (("lat", "lon", "time"), np.repeat(V[:, :, None], n, axis=2)),
        },
        coords={"lon": lo, "lat": la, "time": times},
    )
    return CurrentField2D(ds)


def _fake_loader(shift_v=0.0):
    """A=均匀东向流 (预测); B=A+向南偏移流 (真相).

    shift_v 的量级决定两分布的重叠度: 0 = 同源自洽; ~-0.07 m/s @24h ≈
    1.2 格偏移 = 部分重叠 (可检出、可同化收敛的分歧场景)。
    """

    def loader(bbox, start_unix, duration_h):
        return _field(0.15, 0.0), _field(0.15, shift_v)

    return loader


# ============================================================
# 指标函数 (纯单元)
# ============================================================
class TestMetrics:
    def test_assign_cells_nearest(self):
        from flotsam_pipeline.crosssource_loop import assign_cells

        glon = np.array([122.0, 122.1, 122.2])
        glat = np.array([30.0, 30.1])
        # (122.04, 30.07): 经度最近 122.0 (idx0); 纬度最近 30.1 (idx1)
        idx = assign_cells(glon, glat, np.array([122.04]), np.array([30.07]))
        assert idx[0] == 1 * 3 + 0

    def test_mass_box_covers_requested_mass(self):
        from flotsam_pipeline.crosssource_loop import mass_box_mask

        dens = np.array([[0.6, 0.3], [0.1, 0.0]])
        mask = mass_box_mask(dens, mass_q=0.9)
        assert mask[0] and mask[1]  # 0.6+0.3=0.9 ≥ 0.9 即停
        assert not mask[2] and not mask[3]

    def test_hit_rate_in_mass_box(self):
        from flotsam_pipeline.crosssource_loop import (
            assign_cells,
            hit_rate_in_mass_box,
        )

        dens = np.zeros((2, 2))
        dens[0, 0] = 0.7  # 70% 盒 = 单格 (0,0)
        dens[0, 1] = 0.3
        glon = np.array([0.0, 0.1])
        glat = np.array([0.0, 0.1])
        tl = assign_cells(glon, glat, np.array([0.01, 0.11]), np.array([0.01, 0.01]))
        hr = hit_rate_in_mass_box(dens, tl, mass_q=0.7)
        assert hr == pytest.approx(0.5)  # 一点在盒内, 一点不在

    def test_cells_to_cover(self):
        from flotsam_pipeline.crosssource_loop import cells_to_cover

        dens = np.array([[0.5, 0.3], [0.2, 0.0]])
        truth_cells = np.array([0, 0, 1, 2])  # 格0×2, 格1×1, 格2×1
        assert cells_to_cover(dens, truth_cells, q=0.75) == 2


# ============================================================
# 端到端 (离线合成场, 注入 loader)
# ============================================================
class TestCrossSourceExperiment:
    def test_structure_complete(self):
        from flotsam_pipeline.crosssource_loop import run_crosssource_experiment

        res = run_crosssource_experiment(
            bbox=BBOX,
            start_unix=T0,
            duration_h=12.0,
            n_truth=400,
            load_pair_fn=_fake_loader(0.0),
            verbose=False,
        )
        assert res["error"] is None
        for k in ("metrics", "n_observations", "honest_boundary", "meta"):
            assert k in res
        m = res["metrics"]
        for k in (
            "prior_hit_box70",
            "post_hit_box70",
            "prior_hit_box90",
            "post_hit_box90",
            "prior_cells_to_cover_80",
            "post_cells_to_cover_80",
        ):
            assert k in m
        for k in (
            "prior_hit_box70",
            "post_hit_box70",
            "prior_hit_box90",
            "post_hit_box90",
        ):
            assert 0.0 <= m[k] <= 1.0

    def test_identical_fields_prior_concentrates_on_truth(self):
        """真相同源 → 先验质量盒本身就该罩住大部分真相 (管线自洽)."""
        from flotsam_pipeline.crosssource_loop import run_crosssource_experiment

        res = run_crosssource_experiment(
            bbox=BBOX,
            start_unix=T0,
            duration_h=12.0,
            n_truth=600,
            load_pair_fn=_fake_loader(0.0),
            verbose=False,
        )
        assert res["metrics"]["prior_hit_box90"] > 0.5

    def test_displaced_truth_assimilation_improves(self):
        """核心非循环断言: 真相相对预测有 ~1 格系统性偏移时,
        勘察+同化后的质量盒命中率应高于先验."""
        from flotsam_pipeline.crosssource_loop import run_crosssource_experiment

        res = run_crosssource_experiment(
            bbox=BBOX,
            start_unix=T0,
            duration_h=24.0,
            n_truth=800,
            load_pair_fn=_fake_loader(-0.07),
            verbose=False,
        )
        m = res["metrics"]
        assert m["n_observations"] > 0, "勘察未产生观测 — 场景无重叠"
        assert m["post_hit_box90"] > m["prior_hit_box90"], (
            f"同化后未改善: prior={m['prior_hit_box90']:.3f} "
            f"post={m['post_hit_box90']:.3f}"
        )

    def test_report_renders_with_boundary(self):
        from flotsam_pipeline.crosssource_loop import (
            render_crosssource_report,
            run_crosssource_experiment,
        )

        res = run_crosssource_experiment(
            bbox=BBOX,
            start_unix=T0,
            duration_h=12.0,
            n_truth=300,
            load_pair_fn=_fake_loader(-0.05),
            verbose=False,
        )
        md = render_crosssource_report(res)
        assert "跨源" in md
        assert "INDEPENDENT MODEL" in md  # 诚实边界在场
        assert "先验" in md and "后验" in md

    def test_cli_writes_report(self, tmp_path, monkeypatch):
        import flotsam_pipeline.crosssource_loop as cl

        def fake_run(**kw):
            return {
                "error": None,
                "region": "test",
                "metrics": {
                    "prior_hit_box70": 0.5,
                    "post_hit_box70": 0.7,
                    "prior_hit_box90": 0.6,
                    "post_hit_box90": 0.8,
                    "prior_cells_to_cover_80": 40,
                    "post_cells_to_cover_80": 25,
                    "n_truth": 100,
                    "n_truth_out_of_grid": 0,
                    "n_observations": 3,
                },
                "n_observations": 3,
                "honest_boundary": "x",
                "meta": {"p_detect": 0.85},
            }

        monkeypatch.setattr(cl, "run_crosssource_experiment", fake_run)
        out = tmp_path / "av.md"
        rc = cl.main(["--out", str(out)])
        assert rc == 0
        assert out.exists()
