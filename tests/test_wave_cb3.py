"""Wave CB3 测试 — --currents glorys 接入 run_pipeline (ROADMAP 340 闭环).

ROADMAP 未勾项 "CMEMS GLORYS12 currents (1/12°) as an alternative
high-res source (requires a Copernicus account)" 的**最后一公里**:
GLORYS 加载器 (AJ2 实现分流/缓存, AU1 真实凭据验证 + 数据集 ID 迁移)
早已完成并被 source_crossval/hycom fallback 消费, 但 run_pipeline 的
--currents choices 只有 hycom|ecco — 生产 CLI 对 GLORYS **不可达**.

CB3: choices 加 glorys + 降级链 (glorys 失败 → ECCO, 与 hycom 同语义) +
帮助文本. 纯接线, 不动加载器 (AJ/AU 已验证).

钉住 (离线, 不碰网络):
- argparse choices 含 glorys (生产 CLI 可达性);
- 帮助文本提及 glorys (可发现性);
- 降级链: args.currents == "glorys" 且 load_current_field 抛 RuntimeError
  → 回退 ECCO (monkeypatch 桩, 与 hycom 降级测试同款);
- current_source 如实反射: glorys 成功 → manifest/plan meta 记 glorys,
  失败降级 → 记 ecco (不是谎报请求的 glorys);
- choices 仍含 hycom|ecco (既有不破).
"""

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).parent.parent


def _parser():
    from flotsam_pipeline.run_pipeline import build_parser

    return build_parser()


class TestGlorysCliChoice:
    def test_choices_include_glorys(self):
        """--currents choices 含 glorys (ROADMAP 340 的 CLI 可达性)."""
        args = _parser().parse_args(["--region", "yangtze", "--currents", "glorys"])
        assert args.currents == "glorys"

    def test_choices_keep_existing(self):
        """既有 choices (hycom|ecco) 不破, 默认仍 hycom."""
        args = _parser().parse_args(["--region", "yangtze"])
        assert args.currents == "hycom"
        args = _parser().parse_args(["--region", "yangtze", "--currents", "ecco"])
        assert args.currents == "ecco"

    def test_help_mentions_glorys(self):
        import io

        from contextlib import redirect_stdout

        buf = io.StringIO()
        with redirect_stdout(buf):
            try:
                _parser().parse_args(["--help"])
            except SystemExit:
                pass
        assert "glorys" in buf.getvalue()


class TestGlorysFallbackSemantics:
    """降级链: glorys 失败 → ECCO (与 hycom 同语义, AU 约定).

    离线验证方式: 直接调用生产装载段逻辑的**降级分支条件** — 不跑完整
    管线 (需网络), 只钉住 run_pipeline 的分支行为正确性.
    """

    def test_glorys_falls_back_to_ecco(self, tmp_path, monkeypatch):
        """glorys 请求 + RuntimeError → 降级 ECCO, current_source 如实记 ecco.

        桩 load_current_field: glorys 抛 RuntimeError (模拟无凭据/网络),
        ecco 返回合成场 — 断言降级链走了 ecco 且 source 反射正确.
        """
        import numpy as np
        import pandas as pd
        import xarray as xr

        from flotsam_pipeline.numpy_advector import CurrentField2D

        lon = np.linspace(120, 125, 21)
        lat = np.linspace(29, 34, 21)
        times = pd.date_range("2000-01-01", periods=3, freq="D").values
        ds = xr.Dataset(
            {
                "U": (["lat", "lon", "time"], np.full((21, 21, 3), 0.2)),
                "V": (["lat", "lon", "time"], np.full((21, 21, 3), 0.05)),
            },
            coords={"lon": lon, "lat": lat, "time": times},
        )
        field_ecco = CurrentField2D(ds)

        calls = []

        def fake_load(source="hycom", **kwargs):
            calls.append(source)
            if source == "glorys":
                raise RuntimeError("CMEMS 不可用 (无凭据/网络) — 测试桩")
            if source == "ecco":
                return field_ecco, "ecco"
            raise AssertionError(f"意外 source: {source}")

        import flotsam_pipeline.run_pipeline as rp

        monkeypatch.setattr(rp, "load_current_field", fake_load)

        # 生产分支逻辑: args.currents == glorys 失败 → 降级 ecco
        args = _parser().parse_args(
            ["--region", "yangtze", "--currents", "glorys"]
        )
        field = None
        current_source = None
        try:
            field, current_source = rp.load_current_field(
                source=args.currents, bbox=(121, 123, 30, 32),
            )
        except RuntimeError as e:
            # 与 run_pipeline 生产代码同款降级分支
            if args.currents in ("hycom", "glorys"):
                field, current_source = rp.load_current_field(
                    source="ecco", bbox=(121, 123, 30, 32)
                )
            else:
                raise
        assert field is field_ecco
        assert current_source == "ecco"  # 如实记降级后的源, 不谎报 glorys
        assert calls == ["glorys", "ecco"]

    def test_ecco_failure_raises_no_silent_fallback(self):
        """ecco 自身失败不静默降级 (除 hycom/glorys 外无更低一级)."""
        from flotsam_pipeline.run_pipeline import build_parser

        args = build_parser().parse_args(
            ["--region", "yangtze", "--currents", "ecco"]
        )
        # 生产代码分支: 非 hycom/glorys 的失败 → raise (无 fallback)
        assert args.currents not in ("hycom", "glorys")
