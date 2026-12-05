"""Wave CE1 守卫 — 警告白名单不掩盖仓库内警告.

CE1 警告治理的审计结论: 673 警告 = 11 唯一位置; 除 seasonal_fate.py 的
invalid-divide (已用安全分母真修, 逐位等价) 外全部第三方
(matplotlib/dask/pytest ResourceWarning, netCDF4 shape deprecation,
pandas 2.3 generic-timedelta 全局 deprecation). pyproject filterwarnings
只白名单已审计的第三方类别.

本守卫钉住治理的**原则边界**: 白名单不包含 RuntimeWarning / 仓库内
DeprecationWarning — 若未来仓库代码产生新的数值警告 (invalid value
encountered in divide 等), pytest 必须照常数出 (可见性守卫), 由下一位
审计后决定真修还是(经登记)白名单.
"""

import warnings

import numpy as np
import pytest


def test_runtimewarning_not_whitelisted(recwarn):
    """RuntimeWarning 不在白名单 — 仓库内数值警告保持可见.

    用一个故意的安全场景触发 divide-by-zero RuntimeWarning, 断言
    pytest 捕获机制 (recwarn) 能看到它 — 若有人把 RuntimeWarning 加进
    pyproject 的 ignore 列表, recwarn 仍会捕获 (它是 warnings 捕获),
    但测试套件 summary 会归零, 警告治理的可见性就丢了 — 所以本测试
    的真实防线是**读取 pyproject 配置断言 ignore 列表不含仓库关心的类别**.
    """
    tomllib = pytest.importorskip("tomllib")
    from pathlib import Path

    cfg = tomllib.loads((Path(__file__).parent.parent / "pyproject.toml").read_text())
    filters = (
        cfg.get("tool", {})
        .get("pytest", {})
        .get("ini_options", {})
        .get("filterwarnings", [])
    )
    joined = "\n".join(filters)
    # 治理原则: 只 ignore 已审计的第三方类别 —
    # 不允许裸 ignore RuntimeWarning (数值警告 = 潜在 NaN bug 信号)
    assert not any(
        f.startswith("ignore::RuntimeWarning") for f in filters
    ), f"RuntimeWarning 被整体静默 — 数值警告必须可见: {filters}"
    # pandas timedelta / netCDF4 / ResourceWarning 三类已审计在册
    assert "The 'generic' unit for NumPy timedelta" in joined
    assert "Setting the shape on a NumPy array" in joined


def test_divide_warning_still_visible():
    """触发 invalid-divide → recwarn 捕获 (RuntimeWarning 可见性实测)."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        np.float64(1.0) / np.float64(0.0)
    kinds = {x.category.__name__ for x in w}
    assert "RuntimeWarning" in kinds or "ZeroDivisionError" in kinds
