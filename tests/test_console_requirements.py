"""Wave CC1 测试 — 容器运行依赖完整性 (requirements-console.txt 补 scipy).

审计发现: Docker 一键部署 (README 主推路径) 的 requirements-console.txt
缺 scipy — 而 console 的 SEASONAL FATE / MULTIYEAR FATE 端点 (G5 控制台
面板) 经链路

    app.py run_seasonal_fate → seasonal_fate.py 顶层 `from .beaching
    import BEACHED` → beaching.py 函数内 `from scipy.ndimage import
    distance_transform_edt`

**在容器内触发 ImportError** (beaching 的 scipy 导入是惰性的, 容器能启动
— 所以这是"点了面板才炸"的静默能力债, 不是启动 bug).

setup.cfg 主表 (CB2) 有 scipy>=1.11, requirements-console.txt 漏了 —
两份依赖清单分叉. CC1: 补齐 + 用守卫测试防再分叉.

钉住:
- requirements-console.txt 含 scipy (修复本体);
- 防分叉守卫: setup.cfg 主表的每个核心依赖 (numpy/pandas/scipy/xarray/
  netCDF4/matplotlib) 必须出现在 requirements-console.txt — console 是
  管线的超集 (跑完整闭环), 主表核心一个都不能少; 差异只允许出现在
  console 专属包 (fastapi/uvicorn/pydantic) 与上游 gpu extras;
- 既有 console 专属依赖不破.
"""

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).parent.parent
REQ_CONSOLE = REPO_ROOT / "requirements-console.txt"


def _console_deps() -> set[str]:
    deps = set()
    for line in REQ_CONSOLE.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            # 剥 extras 括号 (uvicorn[standard]) 再取包名
            base = line.split("[")[0]
            deps.add(base.split(">")[0].split("<")[0].split("=")[0].strip().lower())
    return deps


def _setup_cfg_core_deps() -> set[str]:
    from setuptools.config.setupcfg import read_configuration

    cfg = read_configuration(str(REPO_ROOT / "setup.cfg"))
    return {
        d.split(">")[0].split("<")[0].split("=")[0].strip().lower()
        for d in cfg["options"]["install_requires"]
    }


class TestConsoleRequirements:
    def test_scipy_present(self):
        """容器运行依赖含 scipy — SEASONAL FATE 面板在容器内可跑.

        审计链: console seasonal-fate 端点 → seasonal_fate 顶层导入
        beaching → beaching 函数内 scipy.ndimage (惰性, 启动不炸, 点了
        才炸) — requirements-console.txt 曾漏 scipy, Docker 用户点
        SEASONAL FATE 面板会 ImportError.
        """
        assert "scipy" in _console_deps()

    def test_console_superset_of_core_deps(self):
        """防分叉守卫: setup.cfg 主表核心依赖必须在 console 清单里.

        console 跑的是完整闭环 (预测→巡航→同化→报告→回收), 是管线核心
        能力的超集 — 主表任何一个核心依赖缺失都意味着"某面板/命令在
        容器内才炸"的静默能力债 (本波 scipy 即实例).
        """
        core = _setup_cfg_core_deps()
        console = _console_deps()
        missing = core - console
        assert not missing, (
            f"requirements-console.txt 缺主表核心依赖: {sorted(missing)} — "
            "console 是管线超集, 主表核心一个都不能少"
        )

    def test_console_specific_deps_intact(self):
        """console 专属依赖 (fastapi/uvicorn/pydantic) 不破."""
        deps = _console_deps()
        for spec in ("fastapi", "uvicorn", "pydantic"):
            assert spec in deps, f"console 专属依赖 {spec} 丢失"

    def test_seasonal_fate_chain_reaches_scipy(self):
        """钉住审计链 (防未来重构悄悄断链): seasonal_fate 顶层导入
        beaching 符号 (BEACHED), beaching 源含 scipy 导入 — 该链即本波
        修复的存在理由, 断链时本测试提醒重审 requirements.
        """
        src = (REPO_ROOT / "flotsam_pipeline" / "seasonal_fate.py").read_text()
        assert "from .beaching import" in src
        beach_src = (REPO_ROOT / "flotsam_pipeline" / "beaching.py").read_text()
        assert "scipy" in beach_src
