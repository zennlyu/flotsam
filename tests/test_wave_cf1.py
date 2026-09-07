"""Wave CF1 守卫 — ITERATION_STATE 导航目录完整性.

CF1 决策记录: 3300 行单源文件**不拆分** (状态唯一源铁律: HANDOVER/
定时器 prompt/历史锚点全指向单文件, 拆分引入转发漂移风险 > 阅读负担),
而是加无损导航目录 (Wave → Markdown 锚跳转).

守卫钉住:
- 目录条数 = 文件内 Wave 章节数 (新增 Wave 忘加目录时测试失败提醒);
- 每个目录条目的锚 = 章节标题的 GitHub 锚规则推导 (漂移即失败);
- 单源完整性: 里程碑块/铁律段/Wave 总览表仍在文件内 (拆分反转守卫).
"""

import re
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
DOC = REPO_ROOT / "docs" / "ITERATION_STATE.md"


def _github_anchor(title: str) -> str:
    a = title.strip().lower()
    a = re.sub(r"[^\w\s\u4e00-\u9fff-]", "", a)
    return re.sub(r"\s+", "-", a)


class TestNavigationIndex:
    def test_toc_count_matches_sections(self):
        s = DOC.read_text()
        sections = re.findall(r"^## (Wave [A-Z]{1,2}[^\n]*)$", s, re.M)
        toc_entries = re.findall(r"^\- \*\*Wave [A-Z]{1,2}\*\*.*跳转\]\(#", s, re.M)
        assert len(sections) == len(toc_entries), (
            f"Wave 章节 {len(sections)} 个 vs 目录 {len(toc_entries)} 条 — "
            "新 Wave 忘加导航目录 (CF1 维护约定)"
        )

    def test_toc_anchors_resolve(self):
        s = DOC.read_text()
        sections = re.findall(r"^## (Wave [A-Z]{1,2}[^\n]*)$", s, re.M)
        anchors = {_github_anchor(t) for t in sections}
        toc_links = re.findall(r"跳转\]\(#([^)]+)\)", s)
        assert toc_links, "导航目录缺失"
        broken = [a for a in toc_links if a not in anchors]
        assert not broken, f"目录锚漂移 {len(broken)} 条: {broken[:3]}"

    def test_single_source_invariants(self):
        """单源铁律反转守卫: 关键结构都在本文件 (若有人拆分走文件, 这测试
        会提醒把拆出去的内容如何重新索引)."""
        s = DOC.read_text()
        for must in (
            "本文档仍是逐项工作的唯一状态源",
            "## Wave 总览",
            "科学严谨性铁律",
            "回归铁律",
        ):
            assert must in s, f"单源关键结构缺失: {must!r}"
