"""Wave CH1 守卫 — verify extras CI job 存在性与覆盖面.

CH1: 主 test job 不装 parcels, AJ/AN 的 Parcels oracle 交叉验证测试在
CI 全 skip; 新增独立 verify job 让它们真跑, 同时是 CE1 定性的 parcels
ABI 风险的显性监控 (numpy 大版本升级后该 job 可见地红, 而非静默漂移).

守卫钉住:
- ci.yml 有 verify job 且安装命令含 [web,test,verify] (单源, CG1 同款);
- verify job 的测试选择覆盖全部 parcels 消费测试文件
  (test_wave_ah/ai/aj/an/ao — oracle/Parcels/OpenDrift 交叉验证系);
- 不设 continue-on-error (红就是信号 — 诚实边界);
- YAML 可解析 (CI 文件语法有效性).
"""

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).parent.parent
CI = REPO_ROOT / ".github" / "workflows" / "ci.yml"

# parcels/oracle 交叉验证的全部消费测试文件 (CH1 覆盖面清单)
ORACLE_TEST_FILES = (
    "test_forcing_stokes_wind_fallback.py",  # AH4 Parcels oracle
    "test_oracle_masked_crossval.py",  # AI1 masked-field oracle 对照
    "test_kernel_parcels_glorys.py",  # plasticparcels Leeway 内核
    "test_opendrift_crossval.py",  # OpenDrift 独立进程交叉验证
    "test_opendrift_masked_crossval.py",  # OpenDrift masked 对照
)


class TestVerifyCIJob:
    def test_yaml_parses_and_job_exists(self):
        yaml = pytest.importorskip("yaml")
        d = yaml.safe_load(CI.read_text())
        assert "verify" in d["jobs"], "ci.yml 缺 verify job"

    def test_verify_installs_extras_single_source(self):
        s = CI.read_text()
        m = re.search(
            r"verify:.*?runs-on:.*?steps:.*?run: \|\n(.+?)\n\s+- name", s, re.S
        )
        assert m, "verify job 的 install 步骤未找到"
        assert "-e .[web,test,verify]" in m.group(
            1
        ), "verify job 应单源安装 [web,test,verify] (CG1 纪律), 手写包清单即分叉"

    def test_verify_selects_all_oracle_test_files(self):
        s = CI.read_text()
        m = re.search(r"verify:.*?pytest ([^\n]+)", s, re.S)
        assert m, "verify job 的 pytest 命令未找到"
        for f in ORACLE_TEST_FILES:
            assert f in m.group(1), f"verify job 漏选 oracle 测试文件 {f}"

    def test_no_continue_onerror(self):
        r"""红就是信号: verify job 不静默失败 (ABI 风险显性化设计).

        块边界 = 到下一个 job 声明 (行首两空格 + 标识符 + 冒号), 正则
        用 `^  \w+:` 前瞻截断 (首版 `\Z` 分支让 lazy 匹配抓过头到整个
        jobs 节 — 测试开发中自抓).
        """
        text = CI.read_text()
        m = re.search(r"^  verify:\n(?:.*\n)*?(?=^  \w+:|$)", text, re.M)
        assert m, "verify job 块未找到"
        block = m.group(0)
        assert (
            "continue-on-error" not in block
        ), "verify job 设了 continue-on-error — parcels ABI 风险被静默化"

    def test_oracle_files_exist(self):
        """覆盖面清单自反: 所列测试文件真实存在 (防清单自身漂移)."""
        for f in ORACLE_TEST_FILES:
            assert (REPO_ROOT / "tests" / f).exists(), f"清单文件缺失: {f}"
