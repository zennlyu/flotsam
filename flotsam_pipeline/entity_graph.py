"""时空实体图 (Wave CA1) — 污染溯源调查平台的本体层最小版.

"环保界 Palantir" 方向的第一层皮: **Ontology 统一数据层**. 把一次运行的
现有版本化产物 (run-manifest / mission-plan / decision-trace /
recovery-plan / source-attribution, 均为 flotsam.* JSON 契约) 装载进本地
SQLite, 形成可查询的证据链图:

    source --EMITTED_BY--> run --ZONE_OF--> recovery zone
                         run --ROUND_OF--> decision round
                         run --SORTIE_OF--> sortie (无人机出动)
    zone  --ATTRIBUTED_BY--> source attribution (溯源归因)
    observation --OBSERVED_AT--> run (上传观测, run 的输入)

核心价值: "这个回收区是怎么来的" (zone_evidence_chain) 成为**单次图查询** —
支撑它的运行、逐轮决策、溯源归因一次穿透, 而非逐个文件翻找.

诚实边界 (不虚构):
- observation 明细不随 run 归档 (仿真检测不落盘, 人工上传是**输入**),
  只能经 observations_path 显式装载, 缺位记 data_gaps["observations"].
- mission-plan 无 round 字段 → sortie 边挂到 run 而非具体轮次, 如实
  (记 data_gaps["sortie_round_link"]), 不猜轮次归属.
- source_attribution.json 是 --attribute-source 的可选产物, 缺位 =
  该 run 未开溯源 (data_gaps["source_attribution"]), 不是错误.

不接 run_pipeline (默认关): 独立 CLI, 对已有归档 run 做**事后**装载 —
历史产物不动, 现有管线逐位不变.

CLI:
    python -m flotsam_pipeline.entity_graph <db.sqlite> load <run_dir> \
        [--region yangtze] [--observations obs.json]
    python -m flotsam_pipeline.entity_graph <db.sqlite> chain <zone_id> <run_key>
    python -m flotsam_pipeline.entity_graph <db.sqlite> stats
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from dataclasses import dataclass, field
from pathlib import Path

ENTITY_MODEL_SCHEMA = "flotsam.entity-model/v1"

# 边类型: 单一参考 (docs/contracts.md §10)
EDGE_EMITTED_BY = "EMITTED_BY"  # source → run (源排放于该 run 的清单)
EDGE_ROUND_OF = "ROUND_OF"  # round → run (决策轮次属于该 run)
EDGE_SORTIE_OF = "SORTIE_OF"  # sortie → run (出动属于该 run)
EDGE_ZONE_OF = "ZONE_OF"  # zone → run (回收区由该 run 规划)
EDGE_ATTRIBUTED_BY = "ATTRIBUTED_BY"  # attribution → run (溯源结论由该 run 产出)
EDGE_OBSERVED_AT = "OBSERVED_AT"  # observation → run (观测是 run 的输入)

# 观测源分类 (CA3): 按 drone_id 分流 — 调查平台的证据溯源必需
# ("这条证据是谁给的"). 与 satellite_io.SATELLITE_SOURCE_ID 契约一致.


def observation_source(drone_id: int) -> str:
    """drone_id → 观测源类别.

    ≥0 = "drone" (真实无人机, 出动编号); SATELLITE_SOURCE_ID (−100) =
    "satellite" (W11 卫星适配器产物); 其他负值 (含 Observation 默认 −1)
    = "unattributed" (未署名源 — 人工机组上传未填 drone_id 等).
    """
    if drone_id >= 0:
        return "drone"
    if drone_id == -100:
        return "satellite"
    return "unattributed"


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS vertex (
    id INTEGER PRIMARY KEY,
    kind TEXT NOT NULL,            -- run|source|round|sortie|zone|attribution|observation
    key TEXT NOT NULL,             -- kind 内唯一标识 (run_key / 源名 / 轮次复合键 ...)
    data TEXT NOT NULL,            -- JSON: 实体属性 (契约原样字段)
    UNIQUE(kind, key)
);
CREATE TABLE IF NOT EXISTS edge (
    src_id INTEGER NOT NULL REFERENCES vertex(id),
    dst_id INTEGER NOT NULL REFERENCES vertex(id),
    kind TEXT NOT NULL,            -- EDGE_* 单一参考
    data TEXT NOT NULL DEFAULT '{}',
    UNIQUE(src_id, dst_id, kind)
);
CREATE TABLE IF NOT EXISTS meta (
    k TEXT PRIMARY KEY,
    v TEXT NOT NULL
);
"""


@dataclass
class LoadReport(dict):
    """单次 run 装载结果 — status: ok (产物缺位如实记 data_gaps) / error.

    继承 dict (dataclass 字段同时可下标访问): CLI 与调用方都拿 JSON 形状,
    与 run_pipeline 的 --json 摘要风格一致.
    """

    status: str  # "ok" | "error"
    run_key: str
    n_vertices: int = 0
    data_gaps: list[str] = field(default_factory=list)
    error: str = ""

    def __post_init__(self) -> None:
        super().__init__(self.to_dict())
        for f in self.__dataclass_fields__:
            object.__setattr__(self, f, getattr(self, f))

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "run_key": self.run_key,
            "n_vertices": self.n_vertices,
            "data_gaps": list(self.data_gaps),
            "error": self.error,
        }


class EntityGraph:
    """本地 SQLite 时空实体图 — 只依赖标准库, 无服务器."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.executescript(_SCHEMA_SQL)
        self._conn.commit()

    # ---------- 基础图操作 ----------

    def add_vertex(self, kind: str, key: str, data: dict) -> int:
        """幂等插入顶点 (同 kind+key 已存在 → 返回既有 id, data 不覆盖).

        幂等是装载语义的一部分: 同一 run 重复装载不产生重复顶点
        (归档 promote + 装载脚本重跑都安全).
        """
        row = self._conn.execute(
            "SELECT id FROM vertex WHERE kind=? AND key=?", (kind, key)
        ).fetchone()
        if row is not None:
            return int(row[0])
        cur = self._conn.execute(
            "INSERT INTO vertex (kind, key, data) VALUES (?,?,?)",
            (kind, key, json.dumps(data, ensure_ascii=False)),
        )
        self._conn.commit()
        return int(cur.lastrowid)

    def add_edge(
        self, src_id: int, dst_id: int, kind: str, data: dict | None = None
    ) -> None:
        self._conn.execute(
            "INSERT OR IGNORE INTO edge (src_id, dst_id, kind, data) VALUES (?,?,?,?)",
            (src_id, dst_id, kind, json.dumps(data or {}, ensure_ascii=False)),
        )
        self._conn.commit()

    def vertex_id(self, kind: str, key: str) -> int | None:
        row = self._conn.execute(
            "SELECT id FROM vertex WHERE kind=? AND key=?", (kind, key)
        ).fetchone()
        return int(row[0]) if row is not None else None

    def count_vertices(self, kind: str) -> int:
        (n,) = self._conn.execute(
            "SELECT COUNT(*) FROM vertex WHERE kind=?", (kind,)
        ).fetchone()
        return int(n)

    def count_edges(self, kind: str) -> int:
        (n,) = self._conn.execute(
            "SELECT COUNT(*) FROM edge WHERE kind=?", (kind,)
        ).fetchone()
        return int(n)

    def count_observations_by_source(self, source: str) -> int:
        """按观测源类别计数 (drone / satellite / unattributed).

        源类别存于 observation 顶点 data["source"] (装载时分类), 与
        observation_source() 单一参考一致.
        """
        (n,) = self._conn.execute(
            "SELECT COUNT(*) FROM vertex WHERE kind='observation' "
            "AND json_extract(data, '$.source')=?",
            (source,),
        ).fetchone()
        return int(n)

    # ---------- run 装载 ----------

    def load_run(
        self,
        run_dir: str | Path,
        *,
        region_key: str = "",
        observations_path: str | Path | None = None,
    ) -> LoadReport:
        """把一个归档 run 目录的现有契约产物装载为证据链图.

        Args:
            run_dir: run 目录 (含 run_manifest.json 等产物; run_key 默认取
                目录名, 与归档布局 <region>_<timestamp>Z 一致).
            region_key: 可选区域键 (仅记入 run 顶点属性, 不参与 run_key).
            observations_path: 可选观测上传 JSON (flotsam.observations/v1).
                观测是 run 的**输入**而非归档产物, 因此只能显式传入.

        Returns:
            LoadReport: status=ok 时产物缺位记在 data_gaps (观测明细 /
            sortie-轮次链接 / 溯源产物), 绝不虚构; manifest 缺失/不合法 →
            status=error (run 顶点都不建 — 没有清单就无法界定这次运行).
        """
        run_dir = Path(run_dir)
        run_key = run_dir.name
        gaps: list[str] = []

        manifest_path = run_dir / "run_manifest.json"
        if not manifest_path.exists():
            return LoadReport("error", run_key, error="run_manifest.json 缺失")
        try:
            manifest = json.loads(manifest_path.read_text())
        except json.JSONDecodeError as exc:
            return LoadReport(
                "error", run_key, error=f"run_manifest.json 不合法: {exc}"
            )
        if manifest.get("schema") != "flotsam.run-manifest/v1":
            return LoadReport(
                "error",
                run_key,
                error=f"run_manifest.json schema 不识别: {manifest.get('schema')}",
            )

        region = manifest.get("region", {})
        run_data = {
            "run_key": run_key,
            "region_key": region_key or region.get("key", ""),
            "region_name": region.get("name", ""),
            "bbox": region.get("bbox", []),
            "forcing": manifest.get("forcing", {}),
            "summary": manifest.get("summary", {}),
            "generated_at": manifest.get("generated_at", ""),
        }
        run_id = self.add_vertex("run", run_key, run_data)

        # 源清单 → source 顶点 (EMITTED_BY run)
        for src in manifest.get("sources", []):
            sid = self.add_vertex("source", str(src.get("label", "")), dict(src))
            self.add_edge(sid, run_id, EDGE_EMITTED_BY)

        # 决策轨迹 → round 顶点 (ROUND_OF run)
        trace = self._read_json(run_dir / "decision_trace.json")
        if trace is not None:
            for rnd in trace.get("rounds", []):
                rid = self.add_vertex(
                    "round", f"{run_key}#{int(rnd.get('round', 0))}", dict(rnd)
                )
                self.add_edge(rid, run_id, EDGE_ROUND_OF)
        else:
            gaps.append("decision_trace")

        # 任务计划 → sortie 顶点. CA4: sortie 带 round 字段时边挂对应
        # round 顶点 (SORTIE_OF 语义细化为轮次归属); 无 round (旧产物) →
        # 挂 run + data_gap 如实 (不猜轮次).
        plan = self._read_json(run_dir / "mission_plan.json")
        if plan is not None:
            any_unstamped = False
            for i, s in enumerate(plan.get("sorties", [])):
                key = f"{run_key}#sortie{i}"
                vid = self.add_vertex("sortie", key, dict(s))
                rnd = s.get("round")
                if rnd is not None:
                    rid = self.vertex_id("round", f"{run_key}#{int(rnd)}")
                    if rid is not None:
                        self.add_edge(vid, rid, EDGE_SORTIE_OF)
                    else:
                        # mission_plan 有 round 但 decision_trace 缺该轮:
                        # 如实挂 run + 记 gap (trace 与 plan 不一致的异常)
                        self.add_edge(vid, run_id, EDGE_SORTIE_OF)
                        any_unstamped = True
                else:
                    self.add_edge(vid, run_id, EDGE_SORTIE_OF)
                    any_unstamped = True
            if any_unstamped:
                gaps.append("sortie_round_link")
        else:
            gaps.append("mission_plan")

        # 回收计划 → zone 顶点 (ZONE_OF run)
        rec = self._read_json(run_dir / "recovery_plan.json")
        if rec is not None:
            for z in rec.get("zones", []):
                zid = int(z.get("zone_id", 0))
                vid = self.add_vertex("zone", f"{run_key}#z{zid}", dict(z))
                self.add_edge(vid, run_id, EDGE_ZONE_OF)
        else:
            gaps.append("recovery_plan")

        # 溯源产物 → attribution 顶点 (ATTRIBUTED_BY run; 对全 run 归因,
        # 不是逐 zone 归因 — 契约粒度如此, 不虚构 zone 级链接)
        attr = self._read_json(run_dir / "source_attribution.json")
        if attr is not None:
            vid = self.add_vertex("attribution", f"{run_key}#attr", dict(attr))
            self.add_edge(vid, run_id, EDGE_ATTRIBUTED_BY)
        else:
            gaps.append("source_attribution")

        # 归档观测 → observation 顶点 (OBSERVED_AT run).
        # CA3 修正: run_manifest.json 的 observations 数组本就逐条归档观测
        # (report.py 落盘), CA1 曾误判为缺位 — 现直接装载并按 drone_id
        # 分类源 (drone / satellite / unattributed). observations_path
        # 保留: 补装载"上传输入"的观测 (manifest 之外的独立上传文件).
        manifest_obs = manifest.get("observations")
        obs_records = list(manifest_obs) if manifest_obs else []
        if observations_path is not None:
            obs_doc = self._read_json(Path(observations_path))
            if obs_doc is not None:
                obs_records.extend(obs_doc.get("observations", []))
            else:
                gaps.append("observations_upload")
        for i, o in enumerate(obs_records):
            data = dict(o)
            data["source"] = observation_source(int(o.get("drone_id", -1)))
            vid = self.add_vertex("observation", f"{run_key}#obs{i}", data)
            self.add_edge(vid, run_id, EDGE_OBSERVED_AT)
        if not obs_records:
            gaps.append("observations")

        n = sum(
            self.count_vertices(k)
            for k in (
                "run",
                "source",
                "round",
                "sortie",
                "zone",
                "attribution",
                "observation",
            )
        )
        return LoadReport("ok", run_key, n_vertices=n, data_gaps=gaps)

    # ---------- 证据链查询 ----------

    def zone_evidence_chain(self, zone_id: int, run_key: str) -> dict:
        """回收区证据链单查询: zone → run → 轮次决策 + 溯源归因.

        回答调查员的核心问题: "这个回收区是怎么来的?" — 支撑它的运行
        (何时/什么强迫场/预估多少)、逐轮决策统计 (几轮收敛/每轮覆盖)、
        以及 (若开了溯源) 归因到哪个源. 缺位字段为 None, 不虚构.

        Raises:
            KeyError: run_key 或 zone_id 不存在 (调用方拼错键, 不是数据
                缺位 — 数据缺位由 None 表达).
        """
        run_row = self._vertex_row("run", run_key)
        if run_row is None:
            raise KeyError(f"run 不存在: {run_key}")
        zone_row = self._vertex_row("zone", f"{run_key}#z{zone_id}")
        if zone_row is None:
            raise KeyError(f"zone 不存在: run={run_key} zone_id={zone_id}")

        rounds = [
            json.loads(r[0])
            for r in self._conn.execute(
                "SELECT v.data FROM vertex v JOIN edge e ON e.src_id=v.id "
                "WHERE v.kind='round' AND e.kind=? AND e.dst_id=? ORDER BY v.key",
                (EDGE_ROUND_OF, run_row[0]),
            )
        ]
        # CA4: 轮次带出其 sorties (sortie→round 边); 无归属的轮次不带
        # (旧产物不虚构) — SQL: 每个 round 顶点的入边计数.
        for rnd in rounds:
            rnd_num = int(rnd.get("round", 0))
            (n,) = self._conn.execute(
                "SELECT COUNT(*) FROM vertex sv "
                "JOIN edge se ON se.src_id=sv.id "
                "JOIN vertex rv ON se.dst_id=rv.id "
                "WHERE sv.kind='sortie' AND se.kind=? "
                "AND rv.kind='round' AND rv.key=?",
                (EDGE_SORTIE_OF, f"{run_key}#{rnd_num}"),
            ).fetchone()
            if int(n) > 0:
                rnd["n_sorties"] = int(n)
        attr_row = self._conn.execute(
            "SELECT v.data FROM vertex v JOIN edge e ON e.src_id=v.id "
            "WHERE v.kind='attribution' AND e.kind=? AND e.dst_id=?",
            (EDGE_ATTRIBUTED_BY, run_row[0]),
        ).fetchone()
        # 支撑观测的源构成 (CA3): 调查员要知道"证据是谁给的" —
        # 无人机 / 卫星 / 未署名各多少条 (manifest 归档 + 上传合并装载).
        comp = {"drone": 0, "satellite": 0, "unattributed": 0}
        for (src,) in self._conn.execute(
            "SELECT json_extract(v.data, '$.source') FROM vertex v "
            "JOIN edge e ON e.src_id=v.id "
            "WHERE v.kind='observation' AND e.kind=? AND e.dst_id=?",
            (EDGE_OBSERVED_AT, run_row[0]),
        ):
            comp[str(src)] = comp.get(str(src), 0) + 1
        comp["total"] = sum(comp.values())
        return {
            "zone": json.loads(zone_row[2]),
            "run": json.loads(run_row[2]),
            "rounds": rounds,
            "attribution": json.loads(attr_row[0]) if attr_row is not None else None,
            "observation_sources": comp,
        }

    # ---------- 导出 / 统计 ----------

    def export_model(self) -> dict:
        """导出 flotsam.entity-model/v1 JSON (可落盘 / 进 web_console)."""
        vertices = [
            {"kind": k, "key": key, "data": json.loads(data)}
            for k, key, data in self._conn.execute(
                "SELECT kind, key, data FROM vertex ORDER BY kind, key"
            )
        ]
        edges = [
            {"kind": kind, "src": src, "dst": dst}
            for src, dst, kind in self._conn.execute(
                "SELECT src_id, dst_id, kind FROM edge ORDER BY kind, src_id"
            )
        ]
        return {
            "schema": ENTITY_MODEL_SCHEMA,
            "n_vertices": len(vertices),
            "n_edges": len(edges),
            "vertices": vertices,
            "edges": edges,
        }

    def stats(self) -> dict:
        return {
            "n_runs": self.count_vertices("run"),
            "n_sources": self.count_vertices("source"),
            "n_rounds": self.count_vertices("round"),
            "n_sorties": self.count_vertices("sortie"),
            "n_zones": self.count_vertices("zone"),
            "n_attributions": self.count_vertices("attribution"),
            "n_observations": self.count_vertices("observation"),
        }

    # ---------- 内部 ----------

    @staticmethod
    def _read_json(path: Path) -> dict | None:
        """读可选产物: 存在且合法 → dict; 否则 None (调用方记 data_gap)."""
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text())
        except json.JSONDecodeError:
            return None

    def _vertex_row(self, kind: str, key: str):
        return self._conn.execute(
            "SELECT id, kind, data FROM vertex WHERE kind=? AND key=?", (kind, key)
        ).fetchone()

    def close(self) -> None:
        self._conn.close()


# ============================================================
# entity-model/v1 读回器 (CA8) — 版本演进约定闭合
# ============================================================


@dataclass
class EntityModel:
    """flotsam.entity-model/v1 载荷的对象形态 (export_model 的反读产物).

    schema / n_vertices / n_edges / vertices / edges 与导出 dict 逐字段
    对应; to_dict() 再序列化与原载荷逐位一致 (round-trip 契约).
    """

    schema: str
    n_vertices: int
    n_edges: int
    vertices: list[dict]
    edges: list[dict]

    def to_dict(self) -> dict:
        return {
            "schema": self.schema,
            "n_vertices": self.n_vertices,
            "n_edges": self.n_edges,
            "vertices": self.vertices,
            "edges": self.edges,
        }


def entity_model_from_dict(d: dict) -> EntityModel:
    """dict (schema flotsam.entity-model/v1) → EntityModel.

    CA8 读回器: 严格校验 — 未知 schema / 未知版本 / 顶点缺 kind 或
    key / n_vertices 与实际不一致 → ValueError, 不猜测. (消费方:
    工作台离线载入导出图 / 跨工具交换.)
    """
    schema = d.get("schema", "")
    if not schema.startswith("flotsam.entity-model/"):
        raise ValueError(f"未知的实体模型 schema: {schema!r}")
    version = schema.split("/", 1)[1]
    if version != "v1":
        raise ValueError(f"不支持的实体模型版本: {version} (本模块支持 v1)")
    vertices = d.get("vertices")
    edges = d.get("edges")
    if not isinstance(vertices, list) or not isinstance(edges, list):
        raise ValueError("vertices / edges 须为数组")
    for i, v in enumerate(vertices):
        if "kind" not in v or "key" not in v:
            raise ValueError(f"vertices[{i}] 缺 kind 或 key")
    n_v = d.get("n_vertices", len(vertices))
    if int(n_v) != len(vertices):
        raise ValueError(f"n_vertices={n_v} 与实际顶点数 {len(vertices)} 不一致")
    n_e = d.get("n_edges", len(edges))
    if int(n_e) != len(edges):
        raise ValueError(f"n_edges={n_e} 与实际边数 {len(edges)} 不一致")
    return EntityModel(
        schema=schema,
        n_vertices=len(vertices),
        n_edges=len(edges),
        vertices=list(vertices),
        edges=list(edges),
    )


# ============================================================
# CLI — 事后装载 + 查询 (不改 run_pipeline, 默认关)
# ============================================================


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m flotsam_pipeline.entity_graph",
        description="时空实体图: 把归档 run 的契约产物装载为证据链 SQLite 图",
    )
    p.add_argument("db", help="SQLite 图库路径 (不存在则创建)")
    sub = p.add_subparsers(dest="cmd", required=True)

    pl = sub.add_parser("load", help="装载一个归档 run 目录")
    pl.add_argument("run_dir")
    pl.add_argument("--region", default="", help="区域键 (记入 run 顶点属性)")
    pl.add_argument(
        "--observations",
        default=None,
        help="观测上传 JSON (flotsam.observations/v1, run 的输入)",
    )

    pc = sub.add_parser("chain", help="查回收区证据链")
    pc.add_argument("zone_id", type=int)
    pc.add_argument("run_key")

    sub.add_parser("stats", help="图统计")
    sub.add_parser("export", help="导出 flotsam.entity-model/v1 JSON")

    args = p.parse_args(argv)
    g = EntityGraph(args.db)
    try:
        if args.cmd == "load":
            report = g.load_run(
                args.run_dir,
                region_key=args.region,
                observations_path=args.observations,
            )
            print(json.dumps(report.to_dict(), ensure_ascii=False, indent=1))
            return 0 if report.status == "ok" else 1
        if args.cmd == "chain":
            chain = g.zone_evidence_chain(args.zone_id, args.run_key)
            print(json.dumps(chain, ensure_ascii=False, indent=1))
            return 0
        if args.cmd == "stats":
            print(json.dumps(g.stats(), ensure_ascii=False, indent=1))
            return 0
        if args.cmd == "export":
            print(json.dumps(g.export_model(), ensure_ascii=False, indent=1))
            return 0
    finally:
        g.close()
    return 2


if __name__ == "__main__":
    sys.exit(main())
