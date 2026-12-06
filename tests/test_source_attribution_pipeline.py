"""Wave BR 测试 — 源溯源 (BQ 能力) 接入生产 run_pipeline.

BQ 验证并交付了溯源能力 (backtrack.attribute_confirmed_plume), 但只接入了孪生
(run_twin_experiment.attribute_source). BR 把它接入**生产管线**: `--attribute-source`
(默认关) 在闭环定位后, 把已确认污染格沿流场反向平流逆推 duration (与正向预测同物理:
windage=0.02 + 本次风场 + Stokes), 对区域源清单做质量加权归因, 落盘
source_attribution.json (schema flotsam.source-attribution/v1), 归档 + 提升到根 latest
布局, 并进 --json 运行摘要 — 使"自动溯源"对政府/专业用户成为真实产物, 而非只在孪生.

默认关的理由 (诚实边界): 生产口径 (ERA5 风 / Stokes / 动态河流释放) 与孪生标定口径
(气候风 / 静源) 尚有差异, 未验证该桥前不默认; 关闭时不产生 source_attribution.json
(逐位不变, 与历史运行一致).

钉住:
- attribution_to_dict 序列化契约 (None→None; 字段齐全; 上下文可选).
- --attribute-source → latest 布局有 source_attribution.json, schema 正确,
  fractions+unattributed = 1; --json 摘要含 source_attribution.
- 默认 (无该 flag) → 无 source_attribution.json (逐位不变).
"""

import json
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).parent.parent


class TestAttributionToDict:
    def _attr(self):
        from flotsam_pipeline.backtrack import SourceAttribution

        return SourceAttribution(
            source_labels=["A", "B"],
            fractions=[0.6, 0.3],
            unattributed=0.1,
            radius_km=25.0,
            n_points=10,
            back_lons=np.array([122.0]),
            back_lats=np.array([31.0]),
        )

    def test_none_returns_none(self):
        from flotsam_pipeline.backtrack import attribution_to_dict

        assert attribution_to_dict(None) is None

    def test_fields_and_context(self):
        from flotsam_pipeline.backtrack import attribution_to_dict

        d = attribution_to_dict(
            self._attr(), duration_h=24.0, t_end=123.0, transport="test-phys"
        )
        assert d["schema"] == "flotsam.source-attribution/v1"
        assert d["source_labels"] == ["A", "B"]
        assert d["fractions"] == pytest.approx([0.6, 0.3])
        assert d["unattributed"] == pytest.approx(0.1)
        assert d["dominant_source"] == "A"
        assert d["radius_km"] == 25.0
        assert d["n_backtracked_cells"] == 10
        assert d["duration_h"] == 24.0
        assert d["t_end"] == 123.0
        assert d["transport"] == "test-phys"

    def test_context_omitted_when_absent(self):
        from flotsam_pipeline.backtrack import attribution_to_dict

        d = attribution_to_dict(self._attr())
        for key in ("duration_h", "t_end", "transport"):
            assert key not in d


class TestPipelineAttributeSource:
    def _run(self, tmp_path, monkeypatch, capsys, extra_args):
        """离线跑一遍生产管线, 返回 (latest 布局根, stdout 文本)."""
        import flotsam_pipeline.run_pipeline as rp
        from flotsam_pipeline.sample_data import generate_sample_data

        sample_nc = tmp_path / "sample.nc"
        generate_sample_data(sample_nc, verbose=False)
        monkeypatch.setenv("FLOTSAM_ECCO_NC", str(sample_nc))
        monkeypatch.setattr(rp, "REPO_ROOT", tmp_path)
        monkeypatch.setattr(
            rp.sys,
            "argv",
            [
                "run_pipeline",
                "--region",
                "yangtze",
                "--currents",
                "ecco",
                "--wind",
                "climate",
                "--no-stokes",
                "--no-river-dynamic",
                "--duration",
                "24",
                "--rounds",
                "2",
                "--drones",
                "2",
                "--ensemble",
                "0",
            ]
            + extra_args,
        )
        rp.main()
        out = capsys.readouterr().out
        return tmp_path / "pipeline_output", out

    def test_attribute_source_artifact_and_json(self, tmp_path, monkeypatch, capsys):
        root, out = self._run(
            tmp_path, monkeypatch, capsys, ["--attribute-source", "--json"]
        )
        sa_path = root / "source_attribution.json"
        assert (
            sa_path.exists()
        ), "--attribute-source 应在 latest 布局落盘 source_attribution.json"
        sa = json.loads(sa_path.read_text(encoding="utf-8"))
        assert sa["schema"] == "flotsam.source-attribution/v1"
        assert len(sa["source_labels"]) == len(sa["fractions"]) >= 1
        assert 0.0 <= sa["unattributed"] <= 1.0
        assert sum(sa["fractions"]) + sa["unattributed"] == pytest.approx(1.0, abs=1e-6)
        # --json 摘要末行含 source_attribution (顶层键 + 产物路径)
        last = json.loads(out.strip().splitlines()[-1])
        assert "source_attribution" in last
        assert (
            last["artifacts"]
            .get("source_attribution", "")
            .endswith("source_attribution.json")
        )

    def test_default_off_no_artifact(self, tmp_path, monkeypatch, capsys):
        root, _ = self._run(tmp_path, monkeypatch, capsys, [])
        assert not (
            root / "source_attribution.json"
        ).exists(), "默认关闭时不得产生 source_attribution.json (逐位不变)"
