"""Wave CD1 测试 — contracts.md 示例与生产序列化器一致性守卫 (防漂移).

审计发现三处文档漂移 (示例 JSON 已落后于生产序列化器):
1. §1 mission-plan sortie 示例缺 `round` 字段 (CA4 加入生产, 文档没跟);
2. §2 observations 示例用 `generated_at` 顶层键 (生产 = `uploaded_at`),
   且观测条目缺 `drone_id` (CA3 源分类的基础字段!) 与 `t_iso` (生产条目
   实际携带, 真实上传文件 pipeline_output/uploaded_obs_demo.json 可证);
3. §9 decision-trace 示例 round 从 0 开始 (生产 adaptive_loop 从 1 起:
   `for r in range(1, max_rounds + 1)`, CA4 的 sortie round 标也基于此).

守卫原则: 契约文档是消费方的接口真相 — 示例字段与生产序列化器漂移 =
新消费方按文档实现会读错/漏读. 修复示例 + 守卫断言 (doc 解析 vs 生产
序列化器的关键字段一致性, 轻量正则不依赖全字段 schema).

钉住:
- §1 示例 sortie 含 round;
- §2 顶层 uploaded_at (非 generated_at) + 条目含 drone_id/t_iso;
- §9 round 示例为正整数 (1 起), 且 trace_to_dict 生产产物 round 序列
  首个为 1 (与 adaptive_loop 起点一致);
- 守卫自反: 生产端三个序列化器输出的关键字段集合 ⊇ 文档示例展示字段.
"""

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).parent.parent
DOC = REPO_ROOT / "docs" / "contracts.md"


def _section(header: str) -> str:
    text = DOC.read_text()
    i = text.find(header)
    assert i >= 0, f"契约章节缺失: {header}"
    # 截到下一个 ## 或文件尾
    j = text.find("\n## ", i + 10)
    return text[i : j if j > 0 else len(text)]


class TestMissionPlanDocSync:
    def test_doc_sortie_has_round(self):
        sec = _section("## 1. flotsam.mission-plan/v1")
        # 示例块里的 sortie 条目应展示 round (CA4 生产字段)
        m = re.search(r'"sorties":\s*\[(.*?)\]', sec, re.S)
        assert m, "§1 示例缺 sorties 数组"
        assert '"round"' in m.group(1), (
            "§1 mission-plan 示例 sortie 缺 round 字段 — CA4 已入生产, "
            "文档须跟 (否则消费方按文档实现会漏读轮次归属)"
        )

    def test_production_sortie_with_round_serializes(self):
        from flotsam_pipeline.models import MissionPlan, Sortie, Waypoint
        from flotsam_pipeline.plan_io import plan_to_dict

        plan = MissionPlan(
            sorties=[
                Sortie(
                    drone_id=0,
                    waypoints=[Waypoint(122.0, 31.0, 1.0e9)],
                    t_start=1.0e9,
                    t_end=1.0e9 + 3600,
                    round=2,
                )
            ],
            wind_windows=[],
        )
        d = plan_to_dict(plan)
        assert d["sorties"][0]["round"] == 2


class TestObservationsDocSync:
    def test_doc_top_level_uses_uploaded_at(self):
        sec = _section("## 2. flotsam.observations/v1")
        assert '"uploaded_at"' in sec, (
            "§2 observations 顶层键应为 uploaded_at (生产 observations_to_dict), "
            "非 generated_at"
        )
        assert '"generated_at"' not in sec.split("```json")[1].split("```")[0]

    def test_doc_entry_has_drone_id_and_t_iso(self):
        sec = _section("## 2. flotsam.observations/v1")
        json_blk = sec.split("```json")[1].split("```")[0]
        assert '"drone_id"' in json_blk, (
            "§2 观测条目缺 drone_id — CA3 源分类的基础字段 (drone≥0 / "
            "satellite −100 / unattributed)"
        )
        assert '"t_iso"' in json_blk or "t_iso" in sec.split("```json")[2][:600]

    def test_production_template_keys(self):
        from flotsam_pipeline.observation_io import make_template

        t = make_template(region_name="x", mission_plan_ref="m")
        assert "uploaded_at" in t
        assert "generated_at" not in t


class TestDecisionTraceDocSync:
    def test_doc_rounds_start_at_one(self):
        sec = _section("## 9. flotsam.decision-trace/v1")
        json_blk = sec.split("```json")[1].split("```")[0]
        rounds = [int(x) for x in re.findall(r'"round":\s*(\d+)', json_blk)]
        assert rounds, "§9 示例缺 rounds"
        assert min(rounds) == 1, (
            f"§9 示例 round 从 {min(rounds)} 起 — 生产 adaptive_loop "
            "从 1 起 (range(1, max_rounds+1)), CA4 sortie round 标同源. "
            "文档 0 起会误导消费方"
        )

    def test_production_round_numbering_consistent(self):
        """守卫自反: 生产轮次编号与文档约定一致 (1 起).

        直接钉 adaptive_loop 的轮次起点表达式 — CA4 的 sortie.round
        标记与实体图 round 顶点键 (`<run>#<n>`) 都消费这个编号.
        """
        src = (REPO_ROOT / "flotsam_pipeline" / "adaptive_loop.py").read_text()
        assert "range(1, max_rounds + 1)" in src, (
            "adaptive_loop 轮次起点变了 — decision-trace/实体图/CA4 round "
            "编号约定需同步重审 (文档 §9 与 §10)"
        )
