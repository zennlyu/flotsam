"""Wave CB2 测试 — PyPI 依赖拆分 (主表瘦身 + gpu extras + 版本下限).

CB1 的 RELEASE_READINESS 阻塞项: OpenCL 依赖 (pyopencl 在主表, 但 numpy
内核路线不需要 — 纯 pip 用户被强迫装 OpenCL, macOS 上常失败)、wget
(全仓库零 Python import — 只在上游示例 shell 命令里出现)、无版本下限.

审计事实 (本轮实测):
- `import flotsam_pipeline` 加载 0 个 ADVECTOR 模块 — flotsam_pipeline
  完全独立于 OpenCL 路线;
- pyopencl/dask/tqdm 只被 ADVECTOR/ (drivers/kernel_wrappers/io_tools/
  plotting/examples) 使用 — 上游 GPU 路线依赖;
- wget: `grep -rn "import wget" ADVECTOR/` = 0 处 (示例用 shell wget
  命令, 非 Python 包) — 主表里的 wget 是幽灵依赖;
- flotsam_pipeline HTTP 全部 stdlib urllib.request (hycom/fvcom/beach).

CB2 方案:
- 主表 = flotsam 核心运行依赖 (numpy/pandas/scipy/xarray/netcdf4/
  matplotlib + 下限版本);
- 新 extras `gpu` = pyopencl/dask/tqdm (上游 OpenCL 路线, 想跑 ADVECTOR
  3D/百万粒子的用户 `pip install flotsam[gpu]`);
- 删 wget;
- extras `opencl` 作为 `gpu` 的别名 (向后可发现).

钉住:
- setup.cfg 解析: 主表无 pyopencl/dask/tqdm/wget, 有 numpy>=x;
- gpu extras 含 pyopencl/dask/tqdm;
- flotsam_pipeline 导入链在"只装主表依赖"的语义下不触碰这些包
  (sys.modules 检查, 防回归);
- 既有 extras (test/web/verify) 不破.
"""

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).parent.parent


def _parsed_setup_cfg():
    from setuptools.config.setupcfg import read_configuration

    return read_configuration(str(REPO_ROOT / "setup.cfg"))


class TestDependencySplit:
    def test_runtime_deps_exclude_opencl_route(self):
        """主表 (install_requires) 不含 pyopencl/dask/tqdm —
        numpy 内核用户不被迫装 OpenCL (macOS 常失败)."""
        cfg = _parsed_setup_cfg()
        deps = [d.lower() for d in cfg["options"]["install_requires"]]
        for heavy in ("pyopencl", "dask", "tqdm"):
            assert not any(
                d.startswith(heavy) for d in deps
            ), f"{heavy} 应拆到 gpu extras, 不在主表: {deps}"

    def test_wget_ghost_dep_removed(self):
        """wget 全仓库零 Python import (只在上游示例 shell 命令里出现),
        主表的 wget 是幽灵依赖 — 必须删."""
        cfg = _parsed_setup_cfg()
        deps = [d.lower() for d in cfg["options"]["install_requires"]]
        assert not any(d.startswith("wget") for d in deps)
        # 反证: 上游示例确实用 shell wget (不是 Python 包), 依赖删掉不影响它
        upstream = (
            REPO_ROOT
            / "ADVECTOR"
            / "examples"
            / "data_downloaders"
            / "download_and_process_currents.py"
        )
        assert '"wget"' in upstream.read_text()  # shell 命令字符串

    def test_core_deps_have_lower_bounds(self):
        """核心依赖有版本下限 (长期可装性): numpy/pandas/scipy/xarray."""
        cfg = _parsed_setup_cfg()
        deps = {
            d.split(">")[0].split("<")[0].strip().lower(): d
            for d in cfg["options"]["install_requires"]
        }
        for core in ("numpy", "pandas", "scipy", "xarray"):
            assert core in deps, f"核心依赖 {core} 缺失"
            assert ">=" in deps[core], f"{core} 无版本下限: {deps[core]}"

    def test_gpu_extras_carries_opencl_route(self):
        """gpu extras = 上游 OpenCL 路线依赖 (pyopencl/dask/tqdm)."""
        cfg = _parsed_setup_cfg()
        extras = cfg["options"]["extras_require"]
        assert "gpu" in extras
        gpu = [d.lower() for d in extras["gpu"]]
        for heavy in ("pyopencl", "dask", "tqdm"):
            assert any(d.startswith(heavy) for d in gpu), f"gpu 缺 {heavy}"

    def test_existing_extras_intact(self):
        """既有 extras (test/web/verify) 不破."""
        cfg = _parsed_setup_cfg()
        extras = cfg["options"]["extras_require"]
        for name in ("test", "web", "verify"):
            assert name in extras and extras[name], f"extras[{name}] 丢失"


class TestImportChainNoHeavyDeps:
    def test_flotsam_pipeline_never_loads_opencl_stack(self):
        """flotsam_pipeline 导入链不加载 pyopencl/dask (顶层或惰性均无)
        — `pip install flotsam`(只装主表) 后 import 必须成功且不触碰 gpu 栈.

        诚实边界: 本测试验证的是"导入不触发", 不是"完整功能集在无 GPU 包
        下可用" — ADVECTOR OpenCL 路线本就需要 gpu extras (按需安装).
        """
        before = set(sys.modules)
        import flotsam_pipeline  # noqa: F401

        loaded = set(sys.modules) - before
        leaked = [
            m for m in loaded if m.split(".")[0] in ("pyopencl", "dask", "wget", "tqdm")
        ]
        assert not leaked, (
            f"flotsam_pipeline 导入链加载了 gpu 栈模块: {leaked} — "
            "主表依赖下 pip install 后 import 会失败"
        )
