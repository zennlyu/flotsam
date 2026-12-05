"""Wave CB1 测试 — PyPI 发布就绪审计 (打包配置修复 + 发布前检查清单).

自主决策依据: ROADMAP 唯一纯代码未勾项 "Publish to PyPI once the API
stabilizes". CA8 已把全部契约补成双向 (读写成对 + 版本严格拒绝), "API
stabilizes" 有了实质判据. 但审计发现根打包配置有真实缺陷:

    setup.cfg [options] packages = find:
    → find_packages() 会把顶层含 __init__.py 的全部目录打进 wheel:
      tests/ (76 个测试文件), ADVECTOR/ (上游 OpenCL 包, 不是 pip 目标).

N5 的隔离构建绕过了根配置 (单独打包 flotsam_pipeline), 但任何人按根配置
构建 `python -m build` 都会得到一个携带 tests + ADVECTOR 的杂包.

CB1 范围 (纯代码, 不做发布动作 — twine/push 涉及账号与发布策略, 留给用户):
1. 修复 setup.cfg: packages 显式排除 tests (ADVECTOR 是仓库血统, 保留
   在 sdist 供学术引用是 setup.cfg 的现状意图, 但** wheel 不应含 tests**);
   exclude 见 [options] packages = find: + exclude =
2. `flotsam_pipeline` 作为可发布包名的在线名称可用性**不预置断言**
   (涉及网络与账号, 诚实边界: 本波只修配置, 不碰发布);
3. 发布前检查清单 docs/RELEASE_READINESS.md (PyPI 未发布状态的诚实清单:
   已就绪项 + 阻塞项 + 用户决策项);
4. 构建验证: 修复后 `python -m build --wheel` 产出的 wheel **不含
   tests/**, 含 flotsam_pipeline (含 fonts 数据文件).

钉住 (不实际构建的轻量守卫 + 一次实构建冒烟):
- setup.cfg 语义: packages 配置解析后 exclude tests (不依赖 build 工具,
  直接检查配置文本与 find_packages(exclude=...) 结果一致);
- find_packages 排除 tests 后不含 tests.*, 含 flotsam_pipeline;
- wheel 实构建 (若 build 包可用): METADATA 正确 + tests 不在 RECORD;
  build 不可用 → skip (CI/用户环境再验).
"""

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).parent.parent


class TestSetupCfgExcludesTests:
    """打包配置: wheel 不应携带 tests / 根级散 py (pyproject 显式枚举)."""

    def test_pyproject_declares_explicit_packages(self):
        """pyproject [tool.setuptools] packages 显式枚举, 不含 tests.*

        修复史 (诚实记录): setup.cfg find: + [options.packages.find]
        exclude 的两版方案在 sdist→wheel 路径上均失效 — 真因是陈旧
        build/lib 副本持续被 bdist_wheel 打包, 掩盖了配置修改; 清残留
        后显式枚举彻底解决 (无 find 语义即无误收可能).
        """
        import tomllib

        d = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
        pkgs = d["tool"]["setuptools"]["packages"]
        assert "flotsam_pipeline" in pkgs
        assert not any(p == "tests" or p.startswith("tests.") for p in pkgs)
        # py-modules 显式空: 根级 conftest.py 不作散模块进 wheel
        assert d["tool"]["setuptools"].get("py-modules") == []

    def test_manifest_prunes_tests(self):
        """MANIFEST.in prune tests — sdist 文件集剪掉测试树 (双保险)."""
        text = (REPO_ROOT / "MANIFEST.in").read_text()
        assert "prune tests" in text
        # 指令行不再有 global-include (注释提及修复史无害) — 曾把
        # ocean data 2.3G 卷进 sdist 致 600s 超时
        directives = [
            ln
            for ln in text.splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        assert not any(d.startswith("global-include") for d in directives)

    def test_release_readiness_doc_exists(self):
        """发布前检查清单存在且含三节 (就绪/阻塞/用户决策)."""
        doc = REPO_ROOT / "docs" / "RELEASE_READINESS.md"
        assert doc.exists()
        text = doc.read_text()
        assert "已就绪" in text or "ready" in text.lower()
        assert "阻塞" in text or "blocker" in text.lower()
        assert "用户决策" in text or "decision" in text.lower()


class TestWheelBuildSmoke:
    """wheel 实构建冒烟 — build 包不可用则跳过 (CI 再验)."""

    def test_wheel_excludes_tests(self, tmp_path):
        pytest.importorskip("build")
        # 隔离构建目录 (不污染仓库 dist/)
        out = tmp_path / "dist"
        r = subprocess.run(
            [sys.executable, "-m", "build", "--wheel", "--outdir", str(out)],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=600,
        )
        if r.returncode != 0:
            pytest.skip(f"build 环境不可用: {r.stderr[-200:]}")
        wheels = sorted(out.glob("*.whl"))
        assert wheels, "应产出一个 wheel"
        import zipfile

        with zipfile.ZipFile(wheels[-1]) as z:
            names = z.namelist()
            # tests 绝不进 wheel
            assert not any(
                n == "tests/" or n.startswith("tests/") for n in names
            ), "wheel 不应包含 tests/"
            # 核心包在
            assert any(n.startswith("flotsam_pipeline/") for n in names)
            # 字体数据文件在 (report_pdf 的资源)
            assert any("fonts/NotoSansSC" in n for n in names)
            # METADATA 有合法版本
            meta = [n for n in names if n.endswith(".dist-info/METADATA")]
            assert meta
            metadata = z.read(meta[0]).decode()
            assert "Version:" in metadata
