"""Wave CG1 测试 — CI 依赖清单与 setup.cfg 对齐守卫 (CC1 同模式第三处).

审计发现: `.github/workflows/ci.yml` 的 test job 用**手写 pip install
清单** 装依赖 — 这是仓库内**第三份**依赖清单 (第一份 setup.cfg 主表,
第二份 requirements-console.txt). CC1 已证明这类分叉的真实危害
(console 缺 scipy → 容器内面板 ImportError). 当前 CI 清单恰好装齐,
但**任何主表新增依赖都不同步进 CI** → CI 绿而本地红的分叉只是时间
问题.

CG1 方案: CI 改 `pip install -e .[web,test]` (单一来源: 主表 + extras
由 setup.cfg 供给), 手写清单仅保留 CI 专属工具 (black/httpx/fonttools/
pypdf). 守卫钉住这个不变量.

钉住:
- ci.yml 的 test job 安装命令含 `-e .[web,test]` (单源安装);
- CI 专属工具 (black/httpx/fonttools/pypdf) 允许手写 (不在主表/
  extras 内, 属 CI/测试基建);
- 守卫自反: 主表核心包全部出现在 extras [web,test]∪主表可安装集内 —
  即 `-e .[web,test]` 数学上覆盖 CI 所需 (numpy/... + fastapi/uvicorn/
  pydantic + pytest);
- 分叉反转守卫: ci.yml 不再出现裸 `pip install numpy pandas ...`
  (手写主表包列表回归时失败).
"""

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).parent.parent
CI = REPO_ROOT / ".github" / "workflows" / "ci.yml"


def _setup_cfg_deps():
    from setuptools.config.setupcfg import read_configuration

    cfg = read_configuration(str(REPO_ROOT / "setup.cfg"))
    main = {
        d.split(">")[0].split("<")[0].split("=")[0].strip().lower()
        for d in cfg["options"]["install_requires"]
    }
    extras = {
        name: {
            d.split(">")[0].split("<")[0].split("[")[0].split("=")[0].strip().lower()
            for d in reqs
        }
        for name, reqs in cfg["options"]["extras_require"].items()
    }
    return main, extras


class TestCISingleSourceInstall:
    def test_ci_installs_from_package_extras(self):
        """CI test job 必须用 `-e .[web,test]` 安装 (单源: setup.cfg)."""
        text = CI.read_text()
        m = re.search(
            r"- name: Install dependencies\n\s+run: \|\n(.+?)(?=\n\s+- name:)",
            text,
            re.S,
        )
        assert m, "CI Install dependencies 步骤未找到"
        block = m.group(1)
        assert (
            "-e .[web,test]" in block
        ), f"CI 应从包本体安装 (单源), 见到的安装块:\n{block}"

    def test_no_bare_main_table_handlist(self):
        """分叉反转守卫: CI 不再手写主表包列表 (回归时失败)."""
        text = CI.read_text()
        main, _ = _setup_cfg_deps()
        # 手写清单的特征: 主表包名在同一个 pip install 行且无 -e
        for m in re.finditer(r"pip install ([^\n]+)", text):
            if "-e ." in m.group(1) or "[web" in m.group(1):
                continue
            bare = {t.lower() for t in re.split(r"[\s\\]+", m.group(1)) if t.isalpha()}
            overlap = bare & main
            assert (
                not overlap
            ), f"CI 手写了主表包 {sorted(overlap)} — 应由 -e .[web,test] 供给"

    def test_web_test_extras_cover_console_requirements(self):
        """守卫自反: -e .[web,test] 数学上覆盖 CI 所需.

        CI 需要的运行面 = 主表 (numpy/pandas/scipy/xarray/netCDF4/
        matplotlib) + web extras (fastapi/uvicorn/pydantic) + test
        extras (pytest). 断言三者在 setup.cfg 中齐备 — 缺任一, CI 的
        单源安装就会缺包 (分叉回潮).
        """
        main, extras = _setup_cfg_deps()
        assert {"numpy", "pandas", "scipy", "xarray", "netcdf4", "matplotlib"} <= main
        assert "fastapi" in extras.get("web", set())
        assert "uvicorn" in extras.get("web", set())
        assert "pydantic" in extras.get("web", set())
        assert "pytest" in extras.get("test", set())
        # Python 3.12 venv 不再自带 setuptools: 打包清单守卫测试需要它
        # (CI 3.12 曾因此 9 个测试 ModuleNotFoundError)
        assert "setuptools" in extras.get("test", set())
        # emulator (可选 ML 代理) 测试需要 scikit-learn; 见 [test] 注释
        assert "scikit-learn" in extras.get("test", set())

    def test_ci_specific_tools_still_handwritten(self):
        """CI 专属工具 (black/httpx/fonttools/pypdf) 不属包依赖, 允许手写."""
        text = CI.read_text()
        for tool in ("black", "httpx", "fonttools", "pypdf"):
            assert tool in text, f"CI 专属工具 {tool} 的安装步骤丢失"

    def test_console_requirements_still_superset(self):
        """CC1 守卫回归联动: console 清单 ⊇ 主表 (两份清单仍一致)."""
        main, _ = _setup_cfg_deps()
        console = set()
        for line in (REPO_ROOT / "requirements-console.txt").read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                console.add(
                    line.split("[")[0].split(">")[0].split("=")[0].strip().lower()
                )
        assert not (main - console), "主表包缺于 console 清单 (CC1 守卫回潮)"
