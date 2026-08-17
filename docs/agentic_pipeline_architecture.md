# Flotsam Agentic Pipeline — 架构设计

> 版本：v0.1 ｜ 2026-08-16
> 目标：洋流/风场/河流预测塑料流向 → 自动编排无人机蜂群巡航定位 → 形成区域污染分布场模型 → 可汇报

---

## 1. 全流程闭环

```
┌─────────────────────────────────────────────────────────────────┐
│                        AGENTIC LOOP                             │
│                                                                 │
│  ① PREDICT          ② PLAN            ③ SURVEY                  │
│  漂移概率场预测  →   蜂群任务规划   →   无人机巡航观测            │
│  (洋流+风+河流源)    (约束+风窗口)      (真实/仿真)              │
│       ▲                                    │                    │
│       │                                    ▼                    │
│  ⑤ REPORT           ④ ASSIMILATE                              │
│  分布场报告     ←   观测同化更新                                │
│  (markdown+NC)      (后验概率场)                                │
│                          │                                      │
│                          ▼                                      │
│                    ⑦ RECOVERY                                   │
│                    已确认区 → 下游被动拦截点                     │
│                                                                 │
│  循环: 新观测 → 更新分布场 → 下一轮规划瞄准高不确定性区域         │
└─────────────────────────────────────────────────────────────────┘
```

每一层都是独立模块，通过明确的数据契约连接。v0.2 实现**仿真版全链路**；
真实硬件接入 = 替换第 ③ 层的执行器，其余层不变。

## 2. 五层模块设计

### ① probability_field — 漂移概率场预测

**输入**：释放源（河流口/事故点，可多个）、流场、风场、时长
**输出**：`ProbabilityField` — 规则网格上的到达概率 + 不确定性

- 每个源释放 N 粒子（默认 2000），用现有 `advect_2d` 内核
- 粒子终点落格 → 归一化为概率密度（粒子数 / 总粒子数 / 格面积）
- 多源叠加（按源强度加权）
- 附带 `uncertainty`：格内粒子到达时间的标准差（越大 = 越值得实地确认）

**与现有代码的关系**：复用 `numpy_advector.advect_2d` + `CurrentField2D`。
数据源（均可互换，签名一致）：
- **流场**：HYCOM ESPC-D-V02 1/12° 近实时（分析 + 8 天预报，OpenDAP 免费，
  `hycom_currents.py`，默认）；ECCO 1° 离线气候态（回退）
- **风场**：ERA5 真实风（Open-Meteo，近期时间窗自动走 Forecast API、
  历史走 Archive API）；气候态解析风（离线回退）
- **Stokes 漂移**：Open-Meteo Marine API 波高/周期/波向 → 深水 Stokes 速度
  （`stokes_drift.py`），内核中作为直接速度项叠加（与风漂并列）
- **河流输入**：降水 → 线性水库径流 → 粒子分批释放 + 时变源强
  （`river_forcing.py`），复用内核逐粒子 `release_date` 机制

### ② mission_planner — 蜂群任务规划

**输入**：概率场、无人机队规格、风窗口、基地位置
**输出**：`MissionPlan` — 每架无人机的航段列表（waypoints + 时间）

规划算法（贪心版，可替换）：
1. 概率场按"期望发现量 = 概率 × 格面积"排序取 top-K 目标格
2. 目标格聚类（距离阈值），每簇分配一架无人机
3. 每架无人机：基地 → 簇内覆盖路径 → 基地，受航程约束裁剪
4. 时间调度：所有 sortie 必须落在风窗口内（风速 < 阈值）

**覆盖路径**（v0.3）：默认 boustrophedon 往返"割草机"测绘线 — 簇内格按
纬度分行，每行铺一条东西向线穿过格中心，逐行交替方向。相比 v0.2 最近邻
跳跃：线穿过格中心保证探测（幅宽 ≪ 格距时最近邻只采样点），只跨有格的
经度不飞空格，且是真实无人机测绘的标准模式。`path_mode="nearest"` 保留
v0.2 行为供对比。

**约束模型**（`DroneSpec`）：航程 km、巡航速度 m/s、抗风上限 m/s、
单次续航 h、观测幅宽 m（相机视场在地面的投影宽度）。

### ③ drone_simulator — 无人机巡航仿真

**输入**：MissionPlan、"真实"塑料分布（仿真用的 ground truth）
**输出**：`Observation` 列表（时间、位置、检测数、置信度）

- 沿航段以巡航速度推进，每个 dt 采样一次
- 检测模型：航迹两侧幅宽内的 ground-truth 粒子，按检测概率 p_detect 抽样
- 风影响：超抗风上限的时段标记为 `degraded`（观测质量下降）
- **真实硬件接入点**：实现 `SurveyExecutor` 协议即可替换本层
  （MavLink / DJI Cloud API / 自研飞控），接口不变

### ④ assimilation — 观测同化

**输入**：先验概率场、观测列表
**输出**：后验 `DistributionField`（更新后的密度场 + 置信度）

v0.2 采用轻量核密度同化：
- 每个 detection 以高斯核（σ = 观测幅宽）摊回网格，累加
- 证据按**峰值**归一到 [0,1]，后验 = 先验概率 × (1 + α × 证据)，再归一化
  —— 观测格最多被抬升 (1+α) 倍，**保留未观测区的先验质量**
  （旧版按总和归一再乘格数，稀疏观测会压掉全部未观测先验，
  导致后验过度自信、收敛判据首轮即虚高）
- 无观测区域保持先验；观测密集区域不确定性下降
- 输出 `confidence`：观测覆盖度（有观测的格 / 高概率格）

### ⑤ report — 分布场报告

**输入**：后验分布场、任务执行摘要、观测统计
**输出**：
- `pollution_report.md` — 人类可读汇报（总量估计、热点 top-N、覆盖率、建议）
- `distribution_field.nc` — 机器可读 NetCDF（CF 约定，可供 GIS/后续建模）

### ⑥ adaptive_loop — 多轮自适应闭环

把 ②③④ 闭合成真正的 agentic 循环：`[规划 → 巡航 → 同化] × N 轮`。

- **重规划策略**：第 N+1 轮目标格按 `density × (1 - confidence)` 排序
  （信息增益贪心）— 高密度低置信格优先确认，已确认格不重复飞
- **收敛判据**：`mass_covered` = 后验密度质量中落在高置信格
  （confidence ≥ conf_target）的比例；达到 mass_target 即停止
- **兜底停止**：本轮零观测（继续飞无增益）或达到 max_rounds
- 跨轮 drone_id 全局唯一（观测继承，报告按 id 统计）

### ⑦ recovery — 被动回收规划（北极星第四阶段）

**输入**：后验分布场、流场、平流时长
**输出**：`RecoveryPlan` — 回收区列表 + 每区被动拦截点

被动回收原理（对齐 The Ocean Cleanup 拦截器模式）：拦截装置不主动追逐
塑料，而是布设在下游汇聚通道，让洋流把漂浮物自然输送进收集口。

1. **回收区识别**：只取 confidence ≥ 阈值（默认 0.7，观测确认过）的格，
   密度加权贪心聚类 → 每区质心 / 质量份额 / 平均置信度
2. **拦截点**：每区质心沿**同一套流场**前向平流 horizon 小时（默认 24h，
   对齐可靠预测窗口），复用 `advect_2d` 内核（eddy_diffusivity=0 保证确定性）
3. **诚实边界**：只产出规划建议（`recovery_plan.json`，schema
   `flotsam.recovery-plan/v1`），不控制真实回收装置；未确认区不投入回收
   资源（先巡航确认，再谈回收）；拦截点精度继承预测子系统（~15-25km）

## 3. 数据契约（模块间唯一耦合点）

```python
ProbabilityField:  lon, lat, prob (nlat, nlon), uncertainty, meta
MissionPlan:       sorties: [{drone_id, waypoints: [(lon, lat)], t_start, t_end}]
Observation:       t, lon, lat, count, confidence
DistributionField: lon, lat, density (nlat, nlon), confidence, meta
RecoveryPlan:      zones: [{zone_id, lon, lat, mass_fraction, confidence,
                            intercept_lon, intercept_lat, drift_km, horizon_h}]
RecoveryAccounting: zones: [{zone_id, deployed, recovered_mass, note}],
                            recovered_mass, meta   # flotsam.recovery-accounting/v1
```

所有契约定义在 `flotsam_pipeline/models.py`，各层只依赖契约不依赖彼此实现。
JSON 线格式契约（9 个 `flotsam.*/v1` schema 的形状/方向/校验/版本约定）
汇总于 `docs/contracts.md`。

## 4. Open Core 边界（对齐 docs/open_source_strategy.md §3）

| 层 | v0.2 开源内容 | 未来闭源层 |
|---|---|---|
| ① 概率场 | 全部（科学内核） | 本地高分辨率标定 |
| ② 规划 | 贪心算法基础版 | 生产级调度（空域审批、多机冲突消解、SLA） |
| ③ 巡航 | 仿真器 + SurveyExecutor 协议 | 实飞部署、飞控对接实现 |
| ④ 同化 | 核密度同化基础版 | 高级数据同化（EnKF 等） |
| ⑤ 报告 | markdown + NetCDF 生成 | 客户控制台、ESG 核算 |
| ⑥ 自适应循环 | 信息增益贪心 + 质量收敛判据 | 生产级多轮调度（跨天任务、充电/维护约束） |
| ⑦ 被动回收 | 回收区识别 + 下游拦截点规划 + 核算契约（`flotsam.recovery-accounting/v1`） | 真实拦截装置控制、ESG 报告 |

## 5. 目录结构

```
flotsam_pipeline/
├── __init__.py
├── models.py            # 数据契约 (dataclass)
├── probability_field.py # ① 多源粒子 → 概率场
├── mission_planner.py   # ② 概率场 + 约束 → 巡航计划
├── drone_simulator.py   # ③ 计划 + ground truth → 观测
├── assimilation.py      # ④ 先验 + 观测 → 后验分布场
├── report.py            # ⑤ 后验 → markdown + NetCDF + 地图
├── adaptive_loop.py     # ⑥ 多轮闭环: 同化 → 瞄准低置信高密度区 → 重规划
├── wind.py              # 风场接入: ERA5 优先, 气候态回退 (供 ①②③)
├── hycom_currents.py    # 流场接入: HYCOM 1/12° 近实时优先, ECCO 回退; GLBy0.08 历史存档 (浮标验证)
├── stokes_drift.py      # Stokes 漂移: Open-Meteo Marine 波浪 → 表层输运速度
├── river_forcing.py     # 河流动态输入: 降水 → 径流 → 分批释放 + 时变源强
├── benchmark.py         # 预测验证基准: 6 个解析解标准案例 + 评分报告
├── external_validation.py # 外部验证: 真实 GDP 浮标 vs 预测 (分离距离 + 技巧评分)
├── validation_campaign.py # 验证战役: 6 海域 × 75 浮标, 纯洋流 vs 加风对比
├── regions.py           # 河口区域注册表: bbox + 释放源 + 基地 (--region 参数化)
├── preflight.py         # 区域预检: 定义校验 + 数据源可用性探测 (--check)
├── plan_io.py           # MissionPlan JSON 导出/回读 (schema v1)
├── recovery.py          # ⑦ 被动回收规划: 回收区 → 下游拦截点 (schema v1)
├── batch_regions.py     # 批量跑多河口 → 归档到 pipeline_output/runs/
└── run_pipeline.py      # 端到端编排 (任意注册区域, 默认长江口)
tests/
└── test_pipeline.py     # 各层单测 + 端到端冒烟测试 (125 tests)
```

## 6. 与 ROADMAP 的对应

- 本管线 = ROADMAP Phase 2 的"河流输入"（多源释放）+ Phase 4 的
  "无人机任务规划"前哨 + Wow Demo 第 1/3 条（48h 概率图 + 蜂群风窗口调度）
- 已完成（v0.2.x–v0.3）：ERA5 真实风接入（风漂 + 风窗口 + 观测降级，离线回退）、
  MissionPlan JSON 导出（真实飞控/人工机组接口）、峰值归一同化（多轮自适应
  真正生效）、中文地图渲染、**HYCOM 1/12° 近实时流场**（替代 ECCO 1°，
  分析 + 8 天预报）、ERA5 近期时间窗自动走 Forecast API、自适应循环平台期检测、
  **Stokes 漂移**（Open-Meteo Marine）、**河流动态输入**（降水→径流→分批释放）、
  **预测验证基准**（6 个解析解案例，6/6 通过）、**外部验证框架**
  （浮标轨迹 vs 预测，分离距离 + 技巧评分，可插拔数据源）
- 下一步（v0.4）：CMEMS GLORYS12 高分辨率流场（备选源，需 Copernicus 账号）、
  规划器升级（覆盖路径规划 boustrophedon）、真实 SurveyExecutor 适配器
  （无人机硬件接入点已预留）、多区域泛化（--region 参数化 + 河口源注册表）
