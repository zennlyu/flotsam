"""
Sprint 4 验收测试:
- 离线蓝图风 3 页 PDF 汇报 (含 lake=None 降级及 -W error 零警告)
- 5 大边界场景红蓝对抗压力演训 benchmark 与 CLI --json
- Mission Console Sprint 4 新端点: report.pdf / mission-plan.json / replay-detections (含 422 校验)
- 前端 watershed.js Node vm 沙盒逻辑回归验证
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

from flotsam_pipeline.plan_io import plan_from_dict
from flotsam_watershed import render_watershed_pdf
from flotsam_watershed.run_sandbox import run_watershed_sandbox
from flotsam_watershed.stress_benchmark import run_stress_benchmark

REPO_ROOT = Path(__file__).resolve().parent.parent


def _count_pdf_pages(pdf_bytes: bytes) -> int:
    # 统计独立的 /Type /Page 对象 (排除 /Type /Pages)
    return len(re.findall(rb"/Type\s*/Page(?![A-Za-z])", pdf_bytes))


class TestWatershedReportPdf:
    def test_render_watershed_pdf_three_pages_zero_warnings(self, tmp_path):
        run_watershed_sandbox(budget_limit=6500.0, seed=17, out_dir=tmp_path)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = render_watershed_pdf(tmp_path)

        assert out.is_file()
        raw = out.read_bytes()
        assert raw.startswith(b"%PDF-")
        assert len(raw) > 20_000
        assert _count_pdf_pages(raw) == 3

    def test_render_watershed_pdf_omits_lake_page_when_none(self, tmp_path):
        run_watershed_sandbox(budget_limit=6500.0, seed=17, out_dir=tmp_path)
        bundle_path = tmp_path / "console_bundle.json"
        bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
        bundle["lake"] = None
        bundle_path.write_text(json.dumps(bundle, ensure_ascii=False), encoding="utf-8")

        out = tmp_path / "no_lake.pdf"
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            render_watershed_pdf(tmp_path, out)

        assert out.is_file()
        raw = out.read_bytes()
        assert raw.startswith(b"%PDF-")
        assert _count_pdf_pages(raw) == 2


class TestStressBenchmark:
    def test_stress_benchmark_all_five_cases_pass(self):
        rows = run_stress_benchmark(seed=17)
        assert len(rows) == 5
        for row in rows:
            assert row.passed, f"{row.case_id} failed: {row.notes}"
            assert row.l1_err_t < 1e-10
            assert row.l2_err_t < 1e-10
            assert row.joint_cost <= row.budget_limit + 1e-6
            assert row.joint_red_pct >= row.naive_red_pct - 1e-6

    def test_stress_benchmark_cli_json_under_werror(self):
        proc = subprocess.run(
            [
                sys.executable,
                "-W",
                "error",
                "-m",
                "flotsam_watershed.stress_benchmark",
                "--json",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        assert payload["status"] == "ok"
        assert payload["n_passed"] == 5
        assert payload["n_total"] == 5
        assert len(payload["cases"]) == 5


class TestWatershedConsoleSprint4:
    def test_pdf_mission_plan_and_replay_endpoints(self, tmp_path, monkeypatch):
        pytest.importorskip("httpx")
        from fastapi.testclient import TestClient

        import web_console.app as wc
        import web_console.watershed_routes as wr

        monkeypatch.setattr(wr, "WATERSHED_OUTPUT", tmp_path)
        client = TestClient(wc.app)

        # 1. 页面包含 Sprint 4 导出与回放交互控件
        r_html = client.get("/watershed")
        assert r_html.status_code == 200
        for elem_id in (
            "ws-export-plan",
            "ws-export-pdf",
            "ws-open-replay",
            "ws-replay-modal",
        ):
            assert elem_id in r_html.text

        # 2. 创建沙盘运行
        r_run = client.post(
            "/api/watershed/run",
            json={
                "budget_limit": 6500.0,
                "peak_precip_mm_h": 34.0,
                "peak_wind_ms": 14.5,
                "seed": 17,
            },
        )
        assert r_run.status_code == 200
        run_key = r_run.json()["run_key"]

        # 3. 导出离线蓝图 PDF 汇报
        r_pdf = client.get(f"/api/watershed/run/{run_key}/report.pdf")
        assert r_pdf.status_code == 200
        assert r_pdf.headers["content-type"].startswith("application/pdf")
        assert r_pdf.content.startswith(b"%PDF-")
        assert len(r_pdf.content) > 20_000

        # 4. 导出标准航线契约并通过 plan_from_dict 反序列化验证
        r_mp = client.get(f"/api/watershed/run/{run_key}/mission-plan.json")
        assert r_mp.status_code == 200
        mp_dict = r_mp.json()
        mp = plan_from_dict(mp_dict)
        assert mp.n_sorties >= 1
        assert mp.total_distance_km > 0.0
        assert mp.meta.get("watershed_id") == "taihu_synthetic_36km2"

        # 5. 注入外部观测回放并重求解调度方案
        bundle = client.get(f"/api/watershed/run/{run_key}").json()
        confirmed = bundle["survey"]["confirmed_sites"]
        assert len(confirmed) >= 2
        replay_body = {
            "detections": [
                {
                    "lon": confirmed[0]["lon"],
                    "lat": confirmed[0]["lat"],
                    "volume_m3": 14.0,
                    "confidence": 0.94,
                    "waste_class": "bulky_mixed",
                },
                {
                    "lon": confirmed[1]["lon"],
                    "lat": confirmed[1]["lat"],
                    "volume_m3": 9.5,
                    "confidence": 0.90,
                    "waste_class": "film_bag",
                },
            ],
            "budget_limit": 6500.0,
            "peak_precip_mm_h": 34.0,
            "peak_wind_ms": 14.5,
        }
        r_rep = client.post(
            f"/api/watershed/run/{run_key}/replay-detections",
            json=replay_body,
        )
        assert r_rep.status_code == 200
        rep_json = r_rep.json()
        assert rep_json["ok"] is True
        assert rep_json["n_observations"] == 2
        assert rep_json["n_confirmed"] >= 1
        assert rep_json["plan"]["schema"] == "flotsam.cleanup-plan/v1"
        assert rep_json["plan"]["river_reduction_pct"] > 0.0

        # 6. 非法外部观测输入应被严格拒绝 (422)
        r_bad_empty = client.post(
            f"/api/watershed/run/{run_key}/replay-detections",
            json={"detections": []},
        )
        assert r_bad_empty.status_code == 422

        r_bad_missing_coord = client.post(
            f"/api/watershed/run/{run_key}/replay-detections",
            json={"detections": [{"volume_m3": 3.0, "confidence": 0.9}]},
        )
        assert r_bad_missing_coord.status_code == 422

    def test_node_watershed_console_logic(self):
        node_bin = shutil.which("node")
        if node_bin is None:
            pytest.skip("node runtime unavailable")
        proc = subprocess.run(
            [node_bin, "web_console/test_watershed_logic.mjs"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        assert "ALL WATERSHED CONSOLE JS TESTS PASSED" in proc.stdout
