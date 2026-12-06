"""报告缺值格式 (E-10): 一个策略 — 缺值就是 "—", 数值按 spec 格式化.

历史上报告里"缺值"有三种写法 (—, nan, 空字符串), 取决于哪段代码先到;
有的地方还会把 NaN 直接格式化出来 ("nan%" / "nan km"). fmt_opt 是唯一入口.
"""

from __future__ import annotations

import numpy as np
import pytest

from flotsam_pipeline.report import fmt_opt


class TestFmtOpt:
    def test_none_is_the_placeholder(self):
        assert fmt_opt(None) == "—"

    def test_nan_and_inf_are_the_placeholder(self):
        assert fmt_opt(float("nan")) == "—"
        assert fmt_opt(float("inf")) == "—"
        assert fmt_opt(np.float64("nan")) == "—"

    def test_finite_values_use_the_spec(self):
        assert fmt_opt(0.1234, ".1f") == "0.1"
        assert fmt_opt(0.5, "+.2f") == "+0.50"

    def test_scale_and_suffix_build_percentages(self):
        assert fmt_opt(0.42, "g", scale=100, suffix="%") == "42%"
        assert fmt_opt(0.5, "+.2f", scale=100, suffix="%") == "+50.00%"

    def test_missing_text_is_configurable(self):
        assert fmt_opt(None, missing="n/a") == "n/a"
        # 保留既有 "n/a" 口径的调用点不必改成 "—"
        assert fmt_opt(float("nan"), missing="n/a") == "n/a"

    def test_non_numeric_is_the_placeholder(self):
        assert fmt_opt("not a number") == "—"


class TestReportsNeverPrintNan:
    """渲染层的验收: 缺值数据不得在报告里出现 "nan".

    这些数值来自"空组中位数"等合法空态 (drogue/回收捕获表), 以前直接格式化
    成 "nan%" — 报告读者无从判断是"没测到"还是"算坏了".
    """

    def test_hit_table_renders_dash_for_missing_cells(self):
        from flotsam_pipeline.recovery_validation_report import _hit_table

        twin = {
            "hit_rates": {
                "R=10.0km": {
                    "plan": float("nan"),
                    "centroid": 0.5,
                    "prior_top": float("nan"),
                    "random_mean": 0.1,
                    "random_p95": 0.2,
                }
            }
        }
        text = "\n".join(_hit_table(twin))
        assert "nan" not in text.lower()
        assert "| — |" in text and "50.0%" in text

    def test_onshore_rho_and_p_render_dash(self):
        from flotsam_pipeline.onshore_sweep import _fmt_p, _fmt_rho

        assert _fmt_rho(float("nan")) == "—"
        assert _fmt_p(float("nan")) == "—"
        assert _fmt_rho(-0.48) == "-0.480"
        assert _fmt_p(0.135) == "0.135"
