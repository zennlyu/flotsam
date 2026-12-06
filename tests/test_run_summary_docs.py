"""Wave CD2 测试 — run-summary/v1 文档示例与生产嵌套结构对齐 (CD1 续审).

CD1 审计了 CA/CB 触碰的契约节 (§1/§2/§9); 本波续审 §4-§8:
- §4 recovery-plan / §5 recovery-accounting / §6 run-manifest: 无漂移
  (doc 示例与生产产物逐键一致) — 无需改动;
- **§7 run-summary: 重大漂移** — doc 示例是**扁平 28 键**结构 (旧格式),
  生产 `--json` 实为**嵌套三块**: 顶层 9 键 (artifacts/duration_s/mode/
  recovery/region/run_key/schema/status/summary), summary 块 10 键,
  artifacts 块 10 键. 按文档示例写解析器的 agentic 编排器会全部读空
  (n_zones 不在顶层!).
- §8 batch-summary: 基本一致 (runs[] 条目键 doc 与生产相符), 无需改动.

CD2: §7 示例重写为生产嵌套结构 + 守卫. 守卫用**生产端实跑**比对
(离线样例场 --json 1 秒级): 文档示例的每个顶层键必须出现在生产输出,
且文档不得展示生产不存在的顶层键 (防"示意字段"误导).
"""

import json
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).parent.parent
DOC = REPO_ROOT / "docs" / "contracts.md"


def _doc_section(header: str) -> str:
    text = DOC.read_text()
    i = text.find(header)
    assert i >= 0, f"契约章节缺失: {header}"
    j = text.find("\n## ", i + 10)
    return text[i : j if j > 0 else len(text)]


def _doc_json(header: str) -> dict:
    """解析文档示例 JSON (合法对象) — 顶层键集即真实结构第一层."""
    m = re.search(r"```json\n(.*?)```", _doc_section(header), re.S)
    assert m, f"{header} 缺示例 JSON"
    return json.loads(m.group(1))


def _doc_json_keys(header: str) -> set[str]:
    return set(_doc_json(header).keys())


@pytest.fixture(scope="module")
def prod_run_summary():
    """生产 --json 实跑 (离线样例场, 1 秒级) — 生产端真相."""
    import os
    import subprocess
    import sys

    sample = REPO_ROOT / "simulation_output" / "sample_currents.nc"
    if not sample.exists():
        from flotsam_pipeline.sample_data import generate_sample_data

        generate_sample_data(sample, verbose=False)
    env = dict(os.environ, FLOTSAM_ECCO_NC=str(sample))
    r = subprocess.run(
        [
            sys.executable,
            "-m",
            "flotsam_pipeline.run_pipeline",
            "--region",
            "yangtze",
            "--duration",
            "12",
            "--rounds",
            "1",
            "--drones",
            "1",
            "--currents",
            "ecco",
            "--wind",
            "climate",
            "--no-stokes",
            "--no-river-dynamic",
            "--json",
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
        cwd=REPO_ROOT,
    )
    assert r.returncode == 0, f"管线失败: {r.stderr[-300:]}"
    last = r.stdout.strip().splitlines()[-1]
    return json.loads(last)


class TestRunSummaryDocMatchesProduction:
    def test_doc_toplevel_keys_subset_of_production(self, prod_run_summary):
        """文档示例顶层键必须 ⊆ 生产输出顶层键 (防示意字段误导)."""
        doc_keys = _doc_json_keys("## 7. flotsam.run-summary/v1")
        prod_keys = set(prod_run_summary.keys())
        ghost = doc_keys - prod_keys - {"schema"}
        assert not ghost, (
            f"§7 文档展示了生产不存在的顶层键: {sorted(ghost)} — "
            "按文档实现的编排器会读空"
        )

    def test_production_toplevel_keys_in_doc(self, prod_run_summary):
        """生产顶层键必须全部在文档示例中 (完整接口真相)."""
        doc_keys = _doc_json_keys("## 7. flotsam.run-summary/v1")
        prod_keys = set(prod_run_summary.keys()) - {"schema"}
        missing = prod_keys - doc_keys
        assert not missing, f"§7 文档缺生产顶层键: {sorted(missing)}"

    def test_doc_shows_nested_summary_block(self, prod_run_summary):
        """文档示例必须展示嵌套结构 (summary 块的键 ⊆ 生产 summary)."""
        sec = _doc_section("## 7. flotsam.run-summary/v1")
        assert '"summary"' in sec, "§7 必须展示嵌套 summary 块 (生产结构)"
        m = re.search(r'"summary":\s*\{(.*?)\}', sec, re.S)
        assert m, "§7 缺 summary 块示例"
        doc_sum = set(re.findall(r'"(\w+)":', m.group(1)))
        prod_sum = set(prod_run_summary["summary"].keys())
        missing = prod_sum - doc_sum
        assert not missing, f"§7 summary 块缺: {sorted(missing)}"

    def test_doc_shows_nested_artifacts_block(self, prod_run_summary):
        """文档示例必须展示 artifacts 块 (产物路径 — 编排器消费点)."""
        sec = _doc_section("## 7. flotsam.run-summary/v1")
        assert '"artifacts"' in sec, "§7 必须展示 artifacts 块"
        m = re.search(r'"artifacts":\s*\{(.*?)\}', sec, re.S)
        doc_art = set(re.findall(r'"(\w+)":', m.group(1)))
        prod_art = set(prod_run_summary["artifacts"].keys())
        missing = prod_art - doc_art
        assert not missing, f"§7 artifacts 块缺: {sorted(missing)}"


class TestSectionsFourToSixClean:
    """CD1 续审确认无漂移的节 — 钉住防未来漂移 (轻量键集断言)."""

    def test_section5_accounting_fields(self):
        from flotsam_pipeline.recovery import RecoveryAccounting

        doc_keys = _doc_json_keys("## 5. flotsam.recovery-accounting/v1")
        fields = set(RecoveryAccounting.__dataclass_fields__)
        # 文档示例应包含生产核心字段的概念键 (zones/recovered_mass)
        assert "zones" in doc_keys and "recovered_mass" in doc_keys
        assert fields == {"zones", "recovered_mass", "meta"}

    def test_section6_manifest_doc_keys(self):
        prod = json.loads(
            (
                REPO_ROOT
                / "pipeline_output"
                / "runs"
                / "yangtze_20260825T010429Z"
                / "run_manifest.json"
            ).read_text()
        )
        doc_keys = _doc_json_keys("## 6. flotsam.run-manifest/v1")
        missing = set(prod.keys()) - doc_keys - {"schema"}
        assert not missing, f"§6 缺生产顶层键: {sorted(missing)}"
