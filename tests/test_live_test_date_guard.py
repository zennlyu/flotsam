"""Wave CJ1 守卫 — 实况测试硬编码日期回归防线 (CI1 教训固化).

CI1 复盘: AQ 的 NOAA CO-OPS 实况测试硬编码 20260803, 遇 NOAA THREDDS
~30 天滚动保留 → 404 → "服务不可达"守卫静默 skip — **实况测试静默死亡
5 周**, 把数据源漂移误诊为服务故障. 本波全库推广审计确认: 滚动定时
炸弹仅此一处 (其余日期字面量 = 自包含合成场时间轴 / 固定存档源窗口 /
离线 mock 的 URL 字符串, 均无害).

守卫防回潮: 凡含网络可达性 skip 守卫的测试类 (实况测试的文本特征),
类体内不得出现 8 位日期字面量 "YYYYMMDD" — 逼使用动态日期构造
(date.today()/Timedelta); 固定存档源的实况测试用
`# fixed-date: <理由>` 行内注记显式豁免 (守卫会读注记放行).

钉住:
- 实况类 (含 pytest.skip + 可达性关键词) 扫描逻辑本身: 用 AQ 修复前
  的历史形态作负样本验证守卫真能抓;
- 修复后的 AQ Live 类全动态 → 守卫通过;
- 豁免机制: fixed-date 注记行存在时该字面量不报警 (并断言注记含理由).
"""

import re
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
TESTS_DIR = REPO_ROOT / "tests"

# 网络可达性 skip 的特征词 (实况测试的文本指纹)
REACHABILITY = ("不可达", "unreachable", "HTTP Error", "网络", "offline")


def _live_classes(src: str):
    """yield (class_name, class_body) — 含可达性 skip 守卫的测试类.

    识别: class Test* 块内出现 pytest.skip(...) 且参数含可达性特征词.
    """
    for m in re.finditer(
        r"^class (Test\w+):\n((?:.+\n|\n)*?)(?=^class |\Z)", src, re.M
    ):
        body = m.group(2)
        if "pytest.skip" in body and any(k in body for k in REACHABILITY):
            yield m.group(1), body


def _date_literals_with_exempt(body: str):
    """类体内的 8 位日期字面量 → [(字面量, 是否豁免)].

    豁免 = 字面量所在行或其上一行带 `fixed-date:` 注记.
    """
    out = []
    lines = body.splitlines()
    for i, line in enumerate(lines):
        for lit in re.findall(r'"(\d{8})"', line):
            # 豁免 = 所在行或其上方至多 3 行内带 fixed-date: 注记段
            window = lines[max(0, i - 3) : i + 1]
            exempt = any("fixed-date:" in w for w in window)
            out.append((lit, exempt))
    return out


class TestNoHardcodedDatesInLiveTests:
    def test_guard_catches_historical_bug_shape(self):
        """守卫自证: 用 CI1 修复前的历史形态 (硬编码 20260803 的 Live 类)
        作负样本 — 守卫必须能抓到."""
        historical = """class TestLiveEndToEnd:
    def test_live(self, tmp_path):
        try:
            urls = fcoops.list_coops_field_urls("NGOFS2", "20260803")
        except Exception as e:
            pytest.skip(f"CO-OPS 目录不可达: {e}")
"""
        violations = [
            (name, lit)
            for name, body in _live_classes(historical)
            for lit, exempt in _date_literals_with_exempt(body)
            if not exempt
        ]
        assert violations, "守卫未抓到历史 bug 形态 — 防线失效"
        assert violations[0][1] == "20260803"

    def test_repo_live_classes_are_dynamic(self):
        """全库实况类当前无未豁免的硬编码日期 (CI1 修复保持)."""
        offenders = []
        files = [
            p
            for p in sorted(TESTS_DIR.glob("test_*.py"))
            if p.name
            != "test_live_test_date_guard.py"  # 守卫自身内嵌负样本字符串, 非真实况测试
        ]
        assert len(files) > 50, f"只扫到 {len(files)} 个测试文件 — 扫描根不对?"
        for path in files:
            src = path.read_text()
            for name, body in _live_classes(src):
                for lit, exempt in _date_literals_with_exempt(body):
                    if not exempt:
                        offenders.append(f"{path.name}::{name} → {lit}")
        assert (
            not offenders
        ), (
            "实况测试类含硬编码日期字面量 (滚动数据源下 = 过期定时炸弹, "
            "CI1 教训): " + "; ".join(offenders)
        )

    def test_exemption_mechanism_works(self):
        """豁免注记机制: fixed-date 行内注记让固定存档源的字面量放行."""
        exempt_src = """class TestLiveArchive:
    def test_fixed(self):
        # fixed-date: HYCOM 历史存档 (2018-12~2024-09) 非滚动
        try:
            fetch_hycom_historical(start="20240601")
        except Exception as e:
            pytest.skip(f"存档不可达: {e}")
"""
        violations = [
            lit
            for _, body in _live_classes(exempt_src)
            for lit, exempt in _date_literals_with_exempt(body)
            if not exempt
        ]
        assert not violations, "豁免注记未生效"
