# Flotsam 项目交接文档（HANDOVER）

> 写给下一位接手开发者。截至 2026-08-23，自主迭代循环已停止（cron 已删除），
> 本文档是接手入口；`ITERATION_STATE.md` 仍是逐项工作的唯一状态源。

---

## 1. 项目是什么

Flotsam = 建在 The Ocean Cleanup 的 ADVECT V1.0 之上的**海漂塑料预测 +
回收规划全栈系统**。核心链路：

```
洋流/风强迫 → 拉格朗日粒子漂移（纯 NumPy 内核，无 GPU）
  → 概率搁浅（三态机 + 质量守恒）
  → 无人机群勘察仿真 → 贝叶斯同化 → 污染报告
  → 被动回收规划 + 反向溯源归因
  → FastAPI + Leaflet 控制台（34 个端点，蓝图风格前端）
```

与上游 ADVECT 的差异见 `README.md` 的对照表（NumPy 内核、Web 控制台、
agentic 闭环、贝叶斯同化、季节/多年/趋势产品族、Docker 一键部署）。

## 2. 当前状态（数字说话）

| 项 | 数值 |
|---|---|
| pytest 回归 | **752 passed + 3 skipped**（`python3 -m pytest tests/ -q --ignore=tests/src`，约 105s） |
| 前端逻辑断言 | **306 条**（`node web_console/test_console_logic.mjs`，vm 沙箱纯数值） |
| 解析基准 | 6/6 通过（`pipeline_output/benchmark_scorecard.md`） |
| 本地提交 | 160+ 次，**从未 push**；每个工作项一次提交，feat/docs/data 前缀 |
| Wave 进度 | A–F、G–Z、AA–AK 全部 done |
| 部署 | `docker compose up --build` → http://localhost:8300，离线闭环 ~15s，镜像 506MB |

## 3. 能力地图（按时间尺度）

- **天气尺度（小时-天）**：2D 漂移内核（Taylor-2 + 双线性插值）、风漂
  （windage）、涡扩散、概率搁浅、反向溯源、贝叶斯同化、EIG 观测规划
- **季节尺度**：一阶谐波季风参数化 × 长期搁浅引擎（G1）、跨盆地输运
  矩阵（G2）、逐岸段通量（G3）、动力学归趋图（H1/H2）、亚盆地聚类（I）
- **年际尺度**：确定性伪随机年际调制（J1）、气候态产品族（J2/K/L/M）、
  集合方差分解（N1/O1：年际 vs 参数不确定性）
- **年代际尺度**：线性趋势参数化 × 归趋/空间热点/岸段通量/跨盆地输运
  （P–V 趋势产品族完整）
- **信息论层**：输运路径 Shannon 熵·可预测性（Y）、年际熵变率（Z）、
  重现期风险水平（X：T 年一遇搁浅份额）
- **全栈呈现**：每个库层产品都有对应 API 端点（404/422/200 全路径校验）
  + 前端面板 + mjs 数值断言

## 4. 可信度分层（接手前必读，诚实版）

**强证据**：
- 内核物理：6/6 解析基准（位置误差 <0.04 km 量级）
- 24h 开阔洋面漂移：**75 条真实 NOAA GDP 浮标 × HYCOM 1/12° 历史流场**
  验证战役（`pipeline_output/validation_campaign_report.md`）：纯洋流
  中位技巧 0.225、59% 优于不动基线；区域分化大——黑潮延续体最好
  （中位 0.558，100%>0），加利福尼亚流最差（中位 −0.273）；
  **加 2% 风漂反而拖累技巧**（中位 0.225→0.006，负结果已如实记录）
- **windage 敏感性扫描**（Wave AA，`pipeline_output/windage_sweep_report.md`）：
  同批 75 浮标 × 6 档（0/0.5/1/2/3/5%）× 6 海域 + ERA5 风：全局合并
  中位技巧 0% 0.224 / 0.5% 0.225 / 1% 0.178 / 2% 0.003 / 5% −0.423，
  **技巧最优 windage = 0–0.5%**（5/6 海域纯洋流最优，北大西洋漂流
  偏好 1%）——浮标（15m 拖伞）近零 windage 敏感性被完整量化；
  诚实边界：这是 drifter-fit 数值，非塑料真实 windage（文献 0.5–5%）
- **搁浅 vs 真实海滩垃圾**（Wave AB，诚实负结果，
  `pipeline_output/beaching_validation_report.md`）：OSPAR Southern
  North Sea 2024 12 海滩 × HYCOM 14d 历史流场，均匀离岸 1200 粒 →
  Spearman **ρ=−0.113, p=0.727（不显著）**，三种子 + 释放区敏感性
  诊断确认稳健。后续源解析河流释放探针（Wave AC 候选，假设生成性）：
  5 河口 × 两季（1 月/6 月）→ **ρ=−0.527/−0.580（显著/近显著为负）**，
  排除单一窗口假象。**结论（跨季节稳健）**：均匀离岸源与源解析河流源
  都无法复现该海域海滩垃圾空间排序——格局很可能由本地丢弃/波浪-潮汐
  向岸输运（模型无此过程）/历史累积主导，非 14 天表层流输运结构。
  这是完整可辩护的科学陈述，不应通过调参伪造正技巧

**参数化、未经真实数据验证（最大缺口）**：
- 季节/年际/趋势/重现期/熵产品族全部建立在伪随机年际调制与人为线性
  趋势上——是"相对风险排序"，不是真实海洋概率预报（代码内 honest
  boundary 均已标注）
- **浮标 ≠ 塑料**：Wave AA 已量化偏差方向（浮标拟合最优 0–0.5% vs
  塑料文献 0.5–5%），但塑料自身的真实 windage 仍需专门投放实验闭合
- **搁浅验证完成四种源口径的负结果**（Wave AB 均匀离岸 ρ≈0 ＋ AC1-AC4
  河口点源正式战役 夏 ρ=−0.483/p=0.112 冬 ρ=−0.458/p=0.135 ＋ AL3 向岸
  参数化 ＋ AC 探针）：**源解析河口释放与均匀离岸都无法复现** Southern
  North Sea 海滩垃圾空间排序 — 该海域格局由本地丢弃/历史累积/清理活动
  主导；模型缺波浪-潮汐向岸输运过程是明确能力缺口；**翻正路径已被战役
  系统性检验关闭**，剩余可行路径 = 本地源源解析建模或真实投放-搁浅数据
  （见 `pipeline_output/estuary_beaching_report.md` 四口径闭环表）
- 无真实塑料投放-追踪-回收闭环实验（**实验设计+合作提案已就绪**：
  `docs/FIELD_EXPERIMENT_PROPOSAL.md`，Wave AD；**分析工具链+一键编排器
  已实现并测试**：windage 差分拟合 / 回收记录 / 命中率 / 搁浅对照 /
  `experiment_analysis` CLI，Wave AE/AF/AG。缺的是外部合作执行）
- 河网模块（river_flux/river_forcing）无真实河流数据验证

## 5. 建议的下一步（按优先级）

1. ~~**Wave AA：windage 敏感性真实验证战役**~~ **已完成（2026-08-23）**：
   6 海域 × 6 档 × 75 浮标，全局最优 windage 0.5%（见
   `pipeline_output/windage_sweep_report.md` 与 ITERATION_STATE AA1 Evidence）
2. ~~搁浅验证：对接海滩垃圾监测公开数据~~ **已完成并两度扩展（AB 负结果
   → AC1-AC4 源解析战役，2026-09-07）**：AB 均匀离岸 ρ=−0.113 不显著；
   AC 战役 (5 河口加权 × OSPAR 12 海滩 × HYCOM 双季节窗) 夏 ρ=−0.483/
   p=0.112 冬 ρ=−0.458/p=0.135 — **预注册判据下跨季节稳健负结果**，
   "源解析释放翻正"路径已被系统性检验关闭。**不要重走**（再调源口径/
   粒子数/窗口都是折磨数据）；剩余路径 = 本地源源解析建模（工作量：
   逐海滩本地源清单，暂无公开数据）或真实投放-搁浅实验（见第 3 条）
3. 一次小规模真实投放实验（与清理组织合作）——叙事闭环的临门一脚。
   **实验设计 + 合作提案已就绪（Wave AD，2026-08-23）**：
   `docs/FIELD_EXPERIMENT_PROPOSAL.md`（目标海域 criteria-driven 首选
   长江口—舟山；windage 差分标定法；追踪采样协议复用 observations/v1
   上传端点零新增代码；回收口径 = 回收率 + 预测命中率 + 实测 windage 分布；
   分机构谈判要点 TOC/NOAA AOML/国内打捞）。**剩余工作 = 外部合作洽谈，
   非代码工作**
4. 素材缺口（`docs/WOW_DEMO.md`）：hero 图、30s GIF、真实数据 PDF 样例
   **已本地生成（Wave AD）**：`docs/assets/hero.png` /
   `demo_evolution.gif` / `sample_report.pdf`，README 顶部已嵌入 hero+GIF。
   **仅剩 GitHub Release tag 依赖 push（与铁律冲突，留待用户决策）**；
   控制台交互录屏（反向溯源）仍需人工补录

## 6. 工程纪律（继续开发请保持）

- **铁律**：先定义验证方案（解析基准/对照/A-B）→ 先写测试 → 实现 →
  跑验证 → 记录 evidence 到 ITERATION_STATE.md → git commit（仅本地）
- 回归只增不减；**绝不改 `tests/src`**（上游 ADVECT 原始测试）
- 方向性断言的数值必须先用探针脚本预验证再写死（G4 纪律：情景饱和
  改情景数值，不放松断言）
- 每个函数/端点保持 honest-boundary 注释，禁止虚构能力
- 前端验证不读图：`node web_console/test_console_logic.mjs` 数值断言 +
  curl 检查 API JSON
- 平台注意：macOS 无 `timeout` 命令；python3 用系统 miniconda；
  源 label 参与逐源种子（`seed + sha256(label) % 10000`），改 label
  会改变 RNG 流

## 7. 关键入口

| 文件 | 作用 |
|---|---|
| `docs/ITERATION_STATE.md` | 逐项工作状态源（Wave 总览表 + Evidence + Progress Log） |
| `docs/WOW_DEMO.md` | 演示路径 + 素材缺口 + 发布前检查 |
| `docs/FIELD_EXPERIMENT_PROPOSAL.md` | 真实投放-追踪-回收实验设计 + 合作提案（Wave AD，对接 TOC/NOAA/国内执行方） |
| `flotsam_pipeline/windage_field_experiment.py` | 投放实验 windage 差分拟合（Wave AE1，参照浮标扣流场项，8 项测试） |
| `flotsam_pipeline/recovery_records.py` | 回收记录 schema v1 + 命中率/二项显著性（Wave AE2，10 项测试） |
| `flotsam_pipeline/beaching_trajectory_validation.py` | 单投放点搁浅足迹 + 观测落点评分（Wave AF1，6 项测试） |
| `flotsam_pipeline/experiment_analysis.py` | 投放实验一键分析编排器 + CLI（Wave AG，7 项测试） |
| `flotsam_pipeline/oracle_crossval.py` | Parcels 独立后端交叉验证 + dt 收敛骨架（Wave AH4，8 项测试） |
| `flotsam_pipeline/stokes_fallback.py` | 波浪获取失败的风查表 Stokes 降级（Wave AH2，7 项测试；OpenDrift 思想零代码复用） |
| README "Attribution & technical lineage" | 借鉴/许可证诚实标注表（发布前审计材料，AH0） |
| `flotsam_pipeline/seasonal_fate.py` | 季节/多年/趋势/信息论产品族（~2400 行） |
| `flotsam_pipeline/validation_campaign.py` | 真实浮标验证战役（Wave AA 接入点） |
| `flotsam_pipeline/external_validation.py` | 浮标验证内核 + ERDDAP/合成数据源 |
| `web_console/app.py` | FastAPI 控制台（34 端点） |
| `web_console/static/console.js` | 前端（describe* 纯函数均可 vm 测试） |
| `tests/test_pipeline.py` | 主测试文件（~12000 行，按 Wave 分测试类） |

## 8. 落地/合作备忘（2026-08-23 与用户讨论结论）

- **叙事闭环现状**：软件闭环完整（预测→勘察→同化→报告→回收→溯源），
  现实世界闭环未闭合——没有"用了系统多捞了 X 吨"的证据，这是融资/
  合作谈判最缺的筹码
- **合作对象**：The Ocean Cleanup（上游）、NOAA AOML（浮标数据方）、
  国内海洋研究所/高校海洋塑料方向、实际打捞执行机构（他们手里有真实
  回收结果数据）
- **深圳扶持**：可以谈，但项目现状是"技术验证充分、商业闭环未证明"，
  建议先以科研合作/开源影响力切入；做出第 5 节第 3 条的真实闭环实验
  后再谈扶持最有利
- **PyPI 发布**：有意挂起（setup.cfg 目前打包的是上游 ADVECTOR 包，
  发 flotsam-pipeline 需独立打包元数据 + 名称冲突检查，见 WOW_DEMO.md）
