# Flotsam 数据契约参考（wire contracts）

> 面向 agentic 编排器与外部集成方的单一参考文档。
> 所有契约均为**版本化 JSON**：顶层 `schema` 字段标识契约名与版本，
> 解析方应先校验 `schema` 再取字段。模块间唯一耦合点即这些契约
> （见 `docs/agentic_pipeline_architecture.md` §3）。

## 契约总览

| 契约 | 方向 | 载体 | 定义模块 |
|---|---|---|---|
| `flotsam.mission-plan/v1` | 出站（规划 → 机组/飞控） | `mission_plan.json` | `plan_io.py` |
| `flotsam.observations/v1` | 入站（机组/外部 → 同化层） | 上传 JSON | `observation_io.py` |
| `flotsam.waypoints/v1` | 出站（规划 → 硬件适配器） | 航点线格式 | `hardware_adapter.py` |
| `flotsam.recovery-plan/v1` | 出站（定位 → 回收执行器） | `recovery_plan.json` | `recovery.py` |
| `flotsam.recovery-accounting/v1` | 入站（回收执行器 → 汇报） | 核算 JSON | `recovery.py` |
| `flotsam.decision-trace/v1` | 出站（自适应循环 → 编排器复盘） | `decision_trace.json` | `decision_trace.py` |
| `flotsam.run-manifest/v1` | 出站（管线 → 控制台/PDF） | `run_manifest.json` | `report.py` |
| `flotsam.run-summary/v1` | 出站（CLI → 编排器） | stdout 末行 | `run_pipeline.py` |
| `flotsam.batch-summary/v1` | 出站（CLI → 编排器） | stdout 末行 | `batch_regions.py` |
| `flotsam.source-attribution/v1` | 出站（溯源 → 报告/审计） | `source_attribution.json` | `backtrack.py` |
| `flotsam.entity-model/v1` | 出站（实体图 → 调查工作台） | 导出 JSON / SQLite | `entity_graph.py` |
| `flotsam.ais-intersection/v1` | 出站（溯源锥 × AIS → 调查清单） | `ais_intersect.py` stdout / JSON | `ais_intersect.py` |

## 1. flotsam.mission-plan/v1（任务计划）

规划层产物，供真实飞控 / 人工机组（RFC 0002）消费。

```json
{
  "schema": "flotsam.mission-plan/v1",
  "generated_at": "<ISO8601 UTC>",
  "region": "<区域名>",
  "n_sorties": 2,
  "total_distance_km": 228.6,
  "wind_windows": [
    {"t_start": 1755388800.0, "t_end": 1755399600.0,
     "start_iso": "...", "end_iso": "...", "max_wind_ms": 5.0}
  ],
  "sorties": [
    {"drone_id": 0, "t_start": 1755388800.0, "t_end": 1755392400.0,
     "start_iso": "...", "end_iso": "...", "duration_h": 1.0,
     "distance_km": 120.0, "target_cells": 5, "round": 1,
     "waypoints": [{"lon": 122.0, "lat": 31.5}, ...]}
  ],
  "meta": {"n_rounds": 3, "wind_source": "era5", "current_source": "hycom",
           "region": "yangtze"}
}
```

- **round（CA4 可选字段）**：sortie 级自适应轮次归属 （`Sortie.round`，`plan_to_dict` 序列化；`None` → 键不出现，旧产物逐位不变）。消费方：实体图据此建 sortie→round 边（缺失时挂 run + data_gap 如实）。
- 双向：`plan_to_json` / `plan_from_json`（`plan_io.py`）。
- 无风约束时 `wind_windows` 含哨兵窗口（`max_wind_ms=0.0`，全时段）；
  消费方见 `flight_briefing.py` 的 `_is_no_wind_sentinel` 处理。
- 离线回放模式产出**空计划**（`sorties: []`）——观测来自真实飞行，
  无仿真架次；控制台依赖该文件存在才能加载运行。

## 2. flotsam.observations/v1（观测上传）

机组/外部平台回传的观测批次，进同化层。

```json
{
  "schema": "flotsam.observations/v1",
  "uploaded_at": "<ISO8601 UTC>",
  "region": "<区域名>",
  "mission_plan_ref": "<所履行的计划标识, 可选>",
  "n_observations": 3,
  "observations": [
    {"t": 1755390000.0, "t_iso": "2025-08-16T23:00:00Z",
     "lon": 122.1, "lat": 31.4,
     "count": 12, "confidence": 0.8, "drone_id": 0}
  ]
}
```

- 双向 + 严格校验：`observations_to_json` / `observations_from_json`
  （`observation_io.py`）；逐条校验 t/lon/lat/count/confidence
  （数值、有限、范围），布尔拒作数字。
- `drone_id` 语义（CA3 消费方须知）：≥0 = 无人机（跨轮全局唯一,
  round = drone_id // perRound + 1）；`SATELLITE_SOURCE_ID`（−100）= 卫星
  （W11 适配器）；其他负值（含默认 −1）= 未署名。实体图据此做观测源
  分类（`entity_graph.observation_source`）。
- 工具：`python -m flotsam_pipeline.observation_io --template/--check/--merge`
  （`--merge` 把多机组批次合并为单批时序上传，逐文件完整校验，
  `--dedupe` 可选剔除完全重复，`meta.merged_from` 溯源）；
  Web 上传 `POST /api/run/{key}/upload`（同规则）。
- 消费：`run_pipeline --observations`（在线回放）或
  `--prior <prior.nc> --observations`（离线回放）。

## 3. flotsam.waypoints/v1（硬件航点线格式）

规划 → 硬件适配器的翻译层出站格式（RFC 0002 模式 2）。

- 定义：`hardware_adapter.py` `WAYPOINTS_SCHEMA` +
  `waypoints_to_dict` / `waypoints_from_dict`。
- 入站侧：`detections_to_observations` 把硬件检出翻译为
  `flotsam.observations/v1`（含校验）。
- 抽象基类 `HardwareSurveyExecutor.fly_mission` —— 真实适配器只需
  实现这一个方法；仓库内无具体驱动（不虚构硬件能力）。

## 4. flotsam.recovery-plan/v1（被动回收计划）

定位层产物 → 回收执行器。

```json
{
  "schema": "flotsam.recovery-plan/v1",
  "generated_at": "<ISO8601 UTC>",
  "region": "<区域名>",
  "n_zones": 2,
  "confirmed_mass_fraction": 0.7,
  "zones": [
    {"zone_id": 0, "lon": 122.0, "lat": 32.0, "mass_fraction": 0.7,
     "confidence": 0.8, "n_cells": 3, "intercept_lon": 122.3,
     "intercept_lat": 32.0, "drift_km": 15.0, "horizon_h": 24.0}
  ],
  "meta": {"horizon_h": 24.0, "conf_threshold": 0.7}
}
```

- 双向 + 逐区校验：`recovery_to_json` / `recovery_from_json`。
- 拦截点 = 回收区质心沿**同一套流场**前向平流 horizon 小时；
  离线回放（无流场）时拦截点退回质心（诚实标注）。
- 仅置信 ≥ 阈值的已确认格参与（先巡航确认，再谈回收）。

## 5. flotsam.recovery-accounting/v1（回收核算）

`RecoveryExecutor.execute(plan)` 的类型化返回值（协议预留，无实现）。

```json
{
  "schema": "flotsam.recovery-accounting/v1",
  "generated_at": "<ISO8601 UTC>",
  "region": "<区域名>",
  "n_zones_attempted": 2,
  "n_zones_deployed": 1,
  "recovered_mass": 12.5,
  "zones": [
    {"zone_id": 0, "deployed": true, "recovered_mass": 12.5, "note": "布设成功"},
    {"zone_id": 1, "deployed": false, "recovered_mass": 0.0, "note": "海况超限"}
  ],
  "meta": {}
}
```

- 双向 + 严格校验：`accounting_to_json` / `accounting_from_json`
  （deployed 严格布尔、质量非负有限、布尔拒作数字）。
- 逐区归因与总量口径**独立**（不做求和强制）：称重总量可合法 ≠ 逐区和。

## 6. flotsam.run-manifest/v1（运行清单）

管线 → 控制台 / PDF 的数据契约（`report.py` 生成，随运行归档）。

```json
{
  "schema": "flotsam.run-manifest/v1",
  "generated_at": "<ISO8601 UTC>",
  "region": {"key": "yangtze", "name": "长江口", "bbox": [121, 124, 30, 33]},
  "forcing": {"current_source": "hycom", "wind_source": "era5",
              "stokes_source": "marine", "river_source": "dynamic"},
  "sources": [{"label": "长江口", "lon": 122.0, "lat": 31.0,
               "strength": 1.0, "n_particles": 1200}],
  "summary": {"total_estimated": 240.0, "total_detected": 240,
              "n_observations": 64, "n_sorties": 2, "n_drones": 2,
              "total_distance_km": 228.6, "coverage_percent": 100.0,
              "n_rounds": 1},
  "hotspots": [{"rank": 1, "lon": 122.1, "lat": 31.4,
                "density": 0.4, "confidence": 0.8}],
  "wind_windows": [{"t_start": 1755388800.0, "t_end": 1755392400.0,
     "start_iso": "2025-08-17T00:00:00Z", "end_iso": "2025-08-17T01:00:00Z",
     "max_wind_ms": 12.0}], "sorties": [{"drone_id": 0, "t_start": 1755388800.0, "t_end": 1755392400.0,
     "duration_h": 1.0, "distance_km": 120.5, "n_waypoints": 4,
     "n_observations": 12}], "observations": [{"t": 1755390000.0, "t_iso": "2025-08-17T01:00:00Z",
     "lon": 122.1, "lat": 31.4, "count": 12, "confidence": 0.8,
     "drone_id": 0}]
}
```

- 消费方：`web_console`（`/api/run/{key}/manifest`）、`report_pdf.py`。

## 7. flotsam.run-summary/v1（CLI 运行摘要）

`run_pipeline --json`：成功时 stdout **最后一行**单行 JSON。
编排器约定：`json.loads(stdout.splitlines()[-1])`。

```json
{
  "schema": "flotsam.run-summary/v1",
  "status": "ok",
  "mode": "simulation | replay | offline-replay",
  "region": "yangtze",
  "run_key": "yangtze_20260817T063909Z",
  "duration_s": 2.1,
  "artifacts": {
    "run_dir": "pipeline_output/runs/<run_key>",
    "manifest": ".../run_manifest.json",
    "report_md": ".../pollution_report.md",
    "field_nc": ".../distribution_field.nc",
    "evolution_nc": ".../evolution.nc",
    "mission_plan": ".../mission_plan.json",
    "recovery_plan": ".../recovery_plan.json",
    "decision_trace": ".../decision_trace.json",
    "prior": ".../prior.nc",
    "ensemble": ".../ensemble.nc"
  },
  "summary": {"n_rounds": 5, "n_sorties": 10, "n_observations": 64,
              "total_detected": 240, "total_distance_km": 228.6,
              "total_estimated": 240.0, "coverage_percent": 100.0,
              "termination": "converged",
              "assimilator": "bayes", "targeter": "eig"},
  "recovery": {"n_zones": 2, "confirmed_mass_fraction": 0.7}
}
```

- 产物路径相对仓库根、真实存在；`summary` 与 `run_manifest.json`
  交叉一致（单一事实源）。
- `summary.assimilator` / `summary.targeter`（AX）：该次运行的闭环配置
  自证（`bayes|heuristic` / `eig|heuristic`），归档可审计；
  `artifacts.ensemble`：集合不确定产物（`--ensemble` 默认开后常在,
  离线回放无）。
- 离线回放模式无 `evolution_nc` 字段；失败路径**不打印**
  （非零退出码即信号）；`--dry-run --json` 不打印摘要。

## 8. flotsam.batch-summary/v1（CLI 批量摘要）

`batch_regions --json`：聚合各子进程 `run-summary` 的批量摘要，
同样打印为 stdout 最后一行。

```json
{
  "schema": "flotsam.batch-summary/v1",
  "status": "ok | partial",
  "n_ok": 9, "n_total": 9,
  "duration_s": 120.5,
  "runs": [
    {"region": "yangtze", "ok": true, "duration_s": 2.1,
     "run_key": "yangtze_...", "summary": {...}, "recovery": {...}},
    {"region": "nile", "ok": false, "duration_s": 3.0,
     "error": "<stderr 尾行或 timeout>"}
  ]
}
```

- 退出码语义不变：0 = 全成功，1 = 任一失败/超时。

## 9. flotsam.decision-trace/v1（自适应闭环决策轨迹）

多轮自适应循环的**决策过程**归档：每轮统计 + 循环为何停止。
此前只打印到 stdout，归档运行无法回答"这次循环为什么停了"。

```json
{
  "schema": "flotsam.decision-trace/v1",
  "generated_at": "<ISO8601 UTC>",
  "region": "<区域名>",
  "mode": "simulation | replay",
  "n_rounds": 2,
  "termination": "converged | plateau | max_rounds",
  "rounds": [
    {"round": 1, "n_sorties": 2, "distance_km": 120.5,
     "n_observations": 12, "n_detected": 8, "mass_covered": 0.4,
     "converged": false, "plateau": false},
    {"round": 2, "n_sorties": 2, "distance_km": 90.0,
     "n_observations": 10, "n_detected": 6, "mass_covered": 0.8,
     "converged": true, "plateau": false}
  ],
  "meta": {}
}
```

- 双向 + 严格校验：`trace_to_json` / `trace_from_json`
  （`decision_trace.py`）；逐轮校验数值有限/非负、`mass_covered ∈ [0,1]`、
  布尔严格、`termination` 枚举。
- 停止原因语义：`converged` = 末轮达标（置信/质量目标）；
  `plateau` = 连续无实质进展提前停止；`max_rounds` = 达到轮数上限。
- 随运行归档（`runs/<key>/decision_trace.json` + 根 latest 布局）；
  控制台 `GET /api/run/{key}/decision-trace`（旧版运行 404）+ 侧栏
  DECISION TRACE 面板（停止原因 + 逐轮统计）+ 底部"决策轨迹 JSON"链接；
  `run-summary` 的 `summary.termination` 与 `artifacts.decision_trace`
  与之交叉一致。
- 诚实边界：记录的是**仿真/回放**闭环的决策，不是真实飞行日志。

- 双向（CA8）：`attribution_to_dict` / `attribution_from_dict`
  （`backtrack.py`）；未知 schema / 未知版本 / 缺关键字段 /
  fractions+unattributed 不归一 → ValueError。`duration_h` / `t_end` /
  `transport` 是写方审计上下文，不参与本体 round-trip（读方再序列化时
  重新声明自己的口径）。

## 10. flotsam.entity-model/v1（时空实体图导出）

污染溯源调查平台（"环保界 Palantir"方向）的**本体层**：把归档 run 的
契约产物装载为本地 SQLite 证据链图后可导出的统一视图。不改任何现有
管线 —— 事后装载（`entity_graph.py` 独立 CLI，默认不接 run_pipeline）。

```json
{
  "schema": "flotsam.entity-model/v1",
  "n_vertices": 18,
  "n_edges": 17,
  "vertices": [
    {"kind": "run",  "key": "yangtze_20260825T010429Z", "data": {…run_manifest 摘要…}},
    {"kind": "source", "key": "长江口", "data": {…manifest 源清单…}},
    {"kind": "round", "key": "<run_key>#<n>", "data": {…decision-trace 轮次…}},
    {"kind": "sortie", "key": "<run_key>#sortie<i>", "data": {…mission-plan 出动…}},
    {"kind": "zone", "key": "<run_key>#z<zone_id>", "data": {…recovery-plan 区…}},
    {"kind": "attribution", "key": "<run_key>#attr", "data": {…source-attribution…}},
    {"kind": "observation", "key": "<run_key>#obs<i>", "data": {…observations/v1…}}
  ],
  "edges": [
    {"kind": "EMITTED_BY",   "src": "<source id>",      "dst": "<run id>"},
    {"kind": "ROUND_OF",     "src": "<round id>",       "dst": "<run id>"},
    {"kind": "SORTIE_OF",    "src": "<sortie id>",      "dst": "<run id>"},
    {"kind": "ZONE_OF",      "src": "<zone id>",        "dst": "<run id>"},
    {"kind": "ATTRIBUTED_BY","src": "<attribution id>", "dst": "<run id>"},
    {"kind": "OBSERVED_AT",  "src": "<observation id>", "dst": "<run id>"}
  ]
}
```

- 装载（`EntityGraph.load_run`）：run 目录缺 `run_manifest.json` 或不合法
  → `status=error`；其余产物缺位 → `status=ok` + `data_gaps` 如实记录
  （`observations` = manifest 与上传文件均无观测明细（旧版布局；
  report.py 落盘的 manifest 本就逐条归档 observations，正常归档 run 不缺）；
  `source_attribution` = 该 run 未开 `--attribute-source`；
  `sortie_round_link` = mission-plan 无 round 字段，出动边挂 run 不猜轮次）。
- 观测源分类（CA3）：manifest/上传观测按 `drone_id` 分流 — ≥0 = `drone`、
  `SATELLITE_SOURCE_ID`（−100）= `satellite`、其他负值 = `unattributed`；
  存于顶点 `data.source`，`zone_evidence_chain` 返回
  `observation_sources` 构成（证据"是谁给的"，调查平台必需）。
- 幂等：同 run 重复装载不产生重复顶点（`UNIQUE(kind,key)` + 先查后插）。
- 证据链单查询：`zone_evidence_chain(zone_id, run_key)` → zone + run +
  逐轮决策 + 溯源归因 + 观测源构成（缺位为 `None`，不虚构）。
- 诚实边界：attribution 是**全 run 粒度**（契约如此），不虚构 zone 级
  归因；observation 明细仿真运行不落盘，只能显式传上传文件。

- 双向（CA8）：`export_model` / `entity_model_from_dict`
  （`EntityModel.to_dict()` 再序列化逐位一致）；顶点缺 kind/key、
  n_vertices/n_edges 与实际不一致 → ValueError。

## 11. flotsam.ais-intersection/v1（溯源锥 × AIS 船迹相交）

执法级调查用例（Wave CA2）：已确认污染 → `backtrack_2d_trajectory`
反向时序锥 → 与 AIS 船迹时空相交 → 嫌疑过路船候选清单（**排查线索，
非执法证据**）。离线、零网络：AIS 数据由调用方从任意源（GFW /
MarineCadastre / 商业 API）转成统一 JSON 后喂入。

```json
{
  "schema": "flotsam.ais-intersection/v1",
  "verdict": "contact | no_contact",
  "n_ships_input": 12,
  "n_ships": 1,
  "proximity_km": 5.0,
  "t_window": [1420761600.0, 1420848000.0],
  "ships": [
    {"mmsi": 412556688, "n_contacts": 7,
     "proximity_score": 0.69, "min_distance_km": 0.58,
     "mean_speed_ms": 0.32,
     "first_contact_t": 1420812000.0, "last_contact_t": 1420833600.0}
  ]
}
```

- 输入格式：AIS `[{"mmsi": int, "track": [{"t", "lon", "lat"}, …]}, …]`；
  锥 `{points, times, lons, lats}`（`_traj_from_json` 形状自恢复）。
- 奉献度：`proximity_score` = Σ 高斯距离权重（σ = proximity_km）× 航速
  因子（静止平台降权 ×0.1，不清零 — 锚泊船仍可能排放，留给人工判断）。
- 诚实边界：锥无扩散项（窄锥），proximity_km 是宽松接触半径；AIS 相邻
  记录间隔 > max_gap_h（默认 3h）不跨缺口插值（不虚构船的连续存在）；
  零接触船不进清单（`verdict="no_contact"` 空清单如实返回）。

- 双向（CA8）：`intersection_to_dict` / `intersection_from_dict`；
  verdict 非枚举 / 船记录缺 mmsi 等关键字段 → ValueError。

## 版本演进约定

- 契约名形如 `flotsam.<name>/v<N>`；**破坏性变更必须升版本**
  （新增可选字段不算破坏性）。
- 解析方遇到未知版本应报错而非猜测字段（各 `*_from_dict` 已如此实现）。
- 时间戳统一 Unix 秒（`t_start`/`t_end`）+ ISO8601 冗余字段（`*_iso`）。
- 质量/密度均为**相对单位**（系统不换算绝对吨位，诚实边界）。
