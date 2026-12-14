<!-- SPDX-License-Identifier: MIT -->

<p align="center">
  <img src="docs/assets/banner.png" alt="Flotsam —— 预测海漂物会漂向哪里" width="100%">
</p>

<p align="center">
  <a href="https://github.com/zennlyu/flotsam/actions/workflows/ci.yml"><img src="https://github.com/zennlyu/flotsam/actions/workflows/ci.yml/badge.svg" alt="CI 状态"></a>
  <a href="https://github.com/zennlyu/flotsam/releases/latest"><img src="https://img.shields.io/github/v/release/zennlyu/flotsam?color=26456E&label=release&style=flat" alt="最新发布"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-26456E?style=flat" alt="许可证：MIT"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.9%2B-26456E?style=flat" alt="Python 3.9+"></a>
  <a href="#8-引用与许可"><img src="https://img.shields.io/badge/cite-CITATION.cff-A5493A?style=flat" alt="引用：CITATION.cff"></a>
  <a href="README.md"><img src="https://img.shields.io/badge/English-README-6F6A5E?style=flat" alt="英文文档：README.md"></a>
</p>

<p align="center"><b>预测海漂物会漂向哪里，并据此决定下一步做什么。</b></p>

## 摘要

**Flotsam 是一个开源的海洋漂浮垃圾漂移预测软件，并在此之上给出「该怎么办」的判断。**
拉格朗日表层漂移内核与一条软件闭环相连：由 HYCOM 流场、ERA5 风场、Stokes 漂移和
河流输入驱动出漂移概率场；按期望信息增益（EIG）规划、由仿真器执行的无人机巡测；
对观测做贝叶斯对数几率同化；最后产出区域污染报告与被动拦截选址。预报用 75 条
NOAA 全球漂流浮标轨迹评分，内核用解析解和独立的 Parcels 实现对照，决策闭环则用
可复现的孪生实验检验——负结果与正结果一样如实记录。NumPy 内核不需要 GPU，
整条闭环可以在一台笔记本上离线跑完，只需一条命令。

**关键词：** 海洋垃圾 · 海洋塑料 · 拉格朗日粒子追踪 · 漂移预报 · 贝叶斯数据同化 ·
巡测规划 · 回收选址 · 可复现研究软件

<p align="center"><sub>
<a href="#1-引言">1 引言</a> ·
<a href="#2-系统概览">2 系统概览</a> ·
<a href="#3-评估">3 评估</a> ·
<a href="#4-快速开始">4 快速开始</a> ·
<a href="#5-仓库结构">5 仓库结构</a> ·
<a href="#6-文档">6 文档</a> ·
<a href="#7-可复现性">7 可复现性</a> ·
<a href="#8-引用与许可">8 引用与许可</a>
</sub></p>

---

## 1. 引言

漂浮垃圾的清理问题，首先是一个输运问题：只有先预测出「垃圾团会漂到哪里」，
巡测、报告和拦截决策才谈得上。这类工具已经存在，但通常默认你有 GPU 硬件、
事先下载好的强迫场数据，以及一位站在流程每一环之间的人工分析员。

Flotsam 建立在 The Ocean Cleanup 的
[ADVECT V1.0](https://github.com/TheOceanCleanupAlgorithms/ADVECTOR)（MIT，
以 `ADVECTOR/` 目录原样引入）之上，并向四个方向扩展：**纯 NumPy 内核**，
任何机器都能跑；两个 **Web 界面**（最小化的 Leaflet 演示与任务控制台）；
一条把预报变成巡测计划、同化报告和回收选址的 **Agentic 流水线**；
以及一份明确区分「已对照观测」与「尚未评分」的**验证记录**。

**范围。** 本仓库是漂移预测**软件**。不含飞控、机载视觉、空域流程，也不含
打捞装置控制器。巡测航迹来自软件仿真器；外部观测只按
[`flotsam.observations/v1`](docs/contracts_zh.md) 版本化 JSON 进入。每项能力的
边界都写在表 1 里——一个暗示了代码中并不存在的能力的演示，比没有演示更糟。

## 2. 系统概览

<p align="center">
  <img src="docs/assets/fig_architecture.png" alt="Flotsam 架构：预报、巡测与同化、交付产物" width="100%">
</p>

<p align="center"><sub><b>图 1.</b> 软件闭环。强迫场驱动二维拉格朗日内核；集合漂移
概率场生成 EIG 巡测计划；观测（仿真的，或由真实作业队上传的）被同化为后验；
每一轮都产出报告、回收计划和逐轮决策轨迹。箭头：深蓝为数据流，青绿为自适应
轮次循环。</sub></p>

### 2.1 漂移预报

强迫场按运行选择，全部是免费、零注册的数据源：**HYCOM GLBy0.08（1/12°）** 或
ECCO 流场、**ERA5** 或 Open-Meteo 风场、波浪 **Stokes 漂移**，以及由降水驱动的
**河流输入**。每个数据源都能优雅降级到离线；仓库内置的合成样例场让整条闭环
在完全无网络时也能跑通。

二维内核用 Taylor-2 格式平流，叠加涡旋扩散与按类别区分的风漂（windage）；向量化的
NumPy 版本（`flotsam_pipeline/numpy_advector.py`）复现了上游 OpenCL 二维内核的
格式与不搁浅边界。上游 OpenCL 二维/三维内核保留给 GPU 规模的工作，支持具有真实
尺寸、形状和密度的粒子。内核之上还有概率化（质量守恒）搁浅、季节与多月归趋统计、
粗→细单向嵌套，以及 4 成员集合预报。

### 2.2 巡测、同化与回收

**巡测规划器**按期望信息增益（EIG）选择目标格点，在风窗口约束下把航点分配给
机队；架次由 `DroneSimulator` 执行。观测以**贝叶斯对数几率**同化，循环持续到
证据收敛或轮次预算用尽。当某一轮什么都没发现时，*探索*模式会把 48 个预先注册
的备选源假设平流到目标时刻并逐一搜索，而不是重复飞一片空海。

在后验之上，`plan_recovery` 产出**限制在水域格点的回收区**（同化会把近岸证据
抹到陆地上，所以搁浅质量写进报告，而不是在岸上选址），以及从**决策时刻**向前
平流的**被动拦截点**。每份产物都是有版本的、双向可校验的契约
（`flotsam.mission-plan/v1`、`flotsam.recovery-plan/v1`、
`flotsam.observations/v1`）；见 [docs/contracts_zh.md](docs/contracts_zh.md)。

### 2.3 产物

每次运行归档一份**报告**（Markdown、CF NetCDF 与可打印 PDF）、一份**任务计划**、
一份**回收计划**、一份**决策轨迹**、可选的**溯源归因**文件，以及运行清单。
**任务控制台**（`web_console/`，FastAPI + Leaflet）把场渲染成等值线图、回放任
务时间轴、对比多次运行，并导出报告 PDF。

<p align="center">
  <img src="docs/assets/console.png" alt="任务控制台拦截步骤：已确认的塑料团、建议的被动拦截点，以及其中一条建议的证据链" width="880">
</p>

<p align="center"><sub><b>图 2.</b> 任务控制台的拦截步骤：已确认的塑料团、建议的被动
拦截点，以及其中一条建议背后的证据链。强迫场是真实的 HYCOM + ERA5；巡测观测是
仿真的。</sub></p>

**表 1. 能力与边界。**

| 能力 | 你得到什么 | 边界 |
|---|---|---|
| 漂移预测 | 无需 GPU 的二维 NumPy 内核，以及上游 OpenCL 二维/三维模型。强迫场：HYCOM、ERA5 风、Stokes 漂移、河流输入，或离线样例场。 | 已评分的窗口是 24–48 小时。到 72 小时，样本最大的两个海域技巧接近 0。 |
| 软件闭环 | 任务控制台 `http://localhost:8300`：概率场、仿真航迹、同化、报告、拦截选址建议。一条命令：`docker compose up --build`。 | 巡测是 `DroneSimulator`。没有飞控。 |
| 观测进入 | 上传 `flotsam.observations/v1` JSON，对归档先验回放。 | 这是数据文件。仓库里没有相机，也没有检测模型。 |
| 报告离开 | Markdown、CF NetCDF、PDF、任务计划 JSON、回收计划 JSON、决策轨迹。 | 拦截输出是选址建议，不会去布放拦网。 |
| 已记录的评分 | 75 条 NOAA 浮标 × HYCOM、OSPAR 北海海滩、解析解、Parcels 与 OpenDrift 实现对照。 | 数字、海域和负结果见 [docs/VALIDATION_zh.md](docs/VALIDATION_zh.md)。 |

## 3. 评估

### 3.1 对真实浮标的技巧

预测栈用 **75 条 NOAA/AOML 全球漂流浮标计划**的轨迹评分，流场为同时段的
HYCOM GLBy0.08 历史分析场，技巧定义为 `1 − 分离距离 / 实际漂移距离`
（0 = 预测原地不动，1 = 完美）。24 小时、纯洋流配置下，**中位技巧 +0.23**，
59% 的浮标优于「不动」基线，中位分离距离 22.3 km。强而连贯的急流区技巧为正
（黑潮延续体 +0.56、美国东岸陆架 +0.31），弱而多涡的加利福尼亚流为负（−0.27）。
算术平均是负的（−0.55）：近静止浮标使 `实际漂移 → 0`、`技巧 → −∞`，因此对外
引用一律用中位数。

**表 2. 验证战役汇总**（24 小时、6 个海域、HYCOM，n = 75）。

| 配置 | 中位技巧 | 优于「不动」的浮标 |
|---|---|---|
| 纯洋流 | **+0.225** | 59% |
| 洋流 + 2% 风漂 | +0.006 | 53% |

<p align="center">
  <img src="docs/assets/fig_validation.png" alt="各海域中位技巧与技巧随预报时长的衰减" width="100%">
</p>

<p align="center"><sub><b>图 3.</b>（a）各海域 24 小时中位技巧，虚线为合并中位数。
（b）技巧随预报时长的衰减：两个最大样本到 72 小时已接近 0，因此可靠规划窗口写作
24–48 小时，而不是演示里用的 72 小时。</sub></p>

### 3.2 风漂系数与「浮标→塑料」的系统偏差

同一批浮标在六个 windage 档位上重评分，六个海域中有五个的技巧最优档是
**0–0.5%**，从 2% 起技巧掉到 0 附近。这是**对浮标轨迹的最优拟合值**，不是表层
塑料的真实风漂系数（文献值约 0.5–5%）：GDP 浮标带 15 m 拖伞，行为接近纯洋流
示踪物，因此这项实验量化的是一个需要专门的塑料漂移实验才能闭合的系统偏差。

<p align="center">
  <img src="docs/assets/fig_windage.png" alt="六个海域与合并浮标集的中位技巧随 windage 的变化" width="100%">
</p>

<p align="center"><sub><b>图 4.</b> 六个海域与合并浮标集的中位技巧随 windage 的变化。
对带拖伞的浮标，风漂项是拖累；合并曲线到 2% 已降到 0。</sub></p>

### 3.3 搁浅对海滩垃圾（一个如实记录的负结果）

概率搁浅模型对真实的 **OSPAR** 海滩垃圾监测数据（南北海，2024，12 个海滩，
每 100 m 塑料件数）评分，流场为 HYCOM：均匀离岸释放 1200 个粒子，平流 14 天，
搁浅粒子分配到最近监测海滩，与观测做秩相关。结果
**Spearman ρ = −0.11（n = 12，p = 0.73，不显著）**，在三个随机种子和三个释放区
变体下都稳健；常数向岸输运扫描也从未显著（最高 +0.18，p = 0.59，按多重比较
只是假设生成）。记录下来的解释是**源假设错位**，不是模型 bug：该海域海滩垃圾
以本地丢弃、河流和沿岸短程输运为主，均匀离岸的代理源无法复现其空间格局。

<p align="center">
  <img src="docs/assets/fig_beaching.png" alt="12 个 OSPAR 海滩：模型搁浅粒子数 vs 观测件数" width="72%">
</p>

<p align="center"><sub><b>图 5.</b> 12 个监测海滩的模型搁浅粒子数与 OSPAR 每 100 m
塑料件数对比。秩相关为负且不显著，观测到的空间排序没有被复现——作为负结果记录，
源假设诊断见 [docs/VALIDATION_zh.md](docs/VALIDATION_zh.md)。</sub></p>

### 3.4 实现一致性

「物理对不对」和「代码算得对不对」是两个问题。NumPy 内核与
**[Parcels](https://github.com/Parcels-code/Parcels)** 在相同流场、相同扰动释放点
上做对照（12 小时漂移，50 个粒子；以 Parcels RK4 为参考）：

| 合成流场 | Δt | 中位分离距离 |
|---|---|---|
| 线性剪切 | 1800 s | 0.092 km |
| 线性剪切 | 600 s | 0.025 km |
| 非线性正弦 | 1800 s | 0.120 km |
| 非线性正弦 | 600 s | 0.040 km |

在业务时间步长下，两套独立实现在 **12 小时漂移上一致到 25–40 m**，且分离距离
随时步减小按二次收敛——正是 Taylor-2 理论预期的行为。报告：
[`pipeline_output/oracle_crossval_report.md`](pipeline_output/oracle_crossval_report.md)。

### 3.5 决策闭环实验

流水线自己的决策在可复现的孪生实验中检验（`python -m flotsam_pipeline.recovery_validation`）：
真值由实验生成，闭环必须把它找出来。结果：闭环方案以数量级优势胜过随机零假设；
完全错误的先验（真值偏移≈36 km）下探索模式仍能恢复，7/7 个种子在 ≥4 轮内发现垃圾；
在架次成本相同时，多机并行优于单机多轮；后验期望拦截曲线支撑「多布一张拦网能多
拦多少」的决策。孪生实验也记录了闭环**失败**的边界：中等错位（≈12 km）时仍输给
先验基线；假警报叠加错误先验会产生一个无法在不误删真实污染的前提下滤掉的伪回收区
——最终交付的是一个诚实的逐区证据标注，而不是静默删除。完整预注册记录见
[`pipeline_output/recovery_validation_report.md`](pipeline_output/recovery_validation_report.md)
与 [CHANGELOG.md](CHANGELOG.md)。

## 4. 快速开始

### 4.1 一条命令（Docker；离线、无 GPU）

```bash
docker compose up --build
# → http://localhost:8300   （任务控制台）
```

镜像内置一个**合成样例流场**并以离线模式运行，整条闭环约 1 秒完成，无需网络。
样例场仅供演示、不是真实海洋环流；去掉 `docker-compose.yml` 里的
`FLOTSAM_OFFLINE=1` 即可改用真实的 HYCOM + ERA5 强迫。

### 4.2 本地运行（不用 Docker）

```bash
pip install -r requirements-console.txt
python -m flotsam_pipeline.sample_data
FLOTSAM_ECCO_NC=simulation_output/sample_currents.nc \
  python -m flotsam_pipeline.run_pipeline --region yangtze \
    --currents ecco --wind climate --no-stokes --no-river-dynamic
python -m web_console.app        # → http://127.0.0.1:8300
```

### 4.3 真实强迫与验证

```bash
python -m flotsam_pipeline.run_pipeline --region yangtze        # HYCOM + ERA5，需要网络
python -m flotsam_pipeline.external_validation --source erddap  # 对 NOAA 浮标评分
python -m flotsam_pipeline.validation_campaign                  # 75 条浮标战役
```

### 4.4 演示

<p align="center">
  <img src="docs/assets/demo_evolution.gif" alt="48 小时漂移概率场演化，末段出现回收区" width="640">
</p>

<p align="center"><sub><b>图 6.</b> 一次演示运行（长江口）的 48 小时预报随时间向前
平流；末段回收区淡入。这是对运行产物 `evolution.nc` 的数据驱动动画，不是屏幕录制。</sub></p>

### 4.5 测试

```bash
# 流水线与控制台（NumPy 内核，离线）
python -m pytest tests/ -q --ignore=tests/src

# 上游 ADVECT 内核（OpenCL 测试在 tests/src 下）
pip install -e ".[test]"
pytest -m "not opencl"
```

完整参数、任务控制台 REST API、作业队工具（`flight_briefing`、`observation_io`）
与故障排查见 **[docs/USAGE.md](docs/USAGE.md)**。

## 5. 仓库结构

```
├── ADVECTOR/              上游 ADVECT 模型核心（OpenCL 内核、驱动、I/O）
├── INTEGRATOR/            上游工具：由 U/V 推导垂直速度 W
├── flotsam_pipeline/      NumPy 内核、强迫场、同化、巡测、回收、报告
├── web_console/           任务控制台（FastAPI REST + Leaflet/canvas 前端）
├── web_demo/              最小化的独立 Leaflet 演示
├── docs/                  验证记录、契约、架构与治理文档
├── documentation/         上游 NetCDF 强迫场格式规范
├── pipeline_output/       已提交的验证报告与图（数据文件可再生）
├── scripts/               图与演示素材生成脚本
└── tests/                 pytest 测试（便携套件 + OpenCL）
```

## 6. 文档

| 文档 | 内容 |
|---|---|
| [docs/USAGE.md](docs/USAGE.md) | 安装、Docker、CLI 参数、控制台 API、作业队工具、数据源、产物、故障排查 |
| [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) | 贡献者工作流：环境搭建、make 目标、测试、CI 调试、架构守卫 |
| [docs/VALIDATION_zh.md](docs/VALIDATION_zh.md) | 每个已评分的海域与数据集，含负结果（[English](docs/VALIDATION.md)） |
| [docs/CAPABILITY_AUDIT_zh.md](docs/CAPABILITY_AUDIT_zh.md) | 每项能力处在哪一级：已对照观测、已核对实现，或仅能跑通（[English](docs/CAPABILITY_AUDIT.md)） |
| [docs/TECHNICAL_ROUTE_zh.md](docs/TECHNICAL_ROUTE_zh.md) | 这个软件接下来会做什么、不会做什么（[English](docs/TECHNICAL_ROUTE.md)） |
| [docs/agentic_pipeline_architecture_zh.md](docs/agentic_pipeline_architecture_zh.md) | 流水线模块与数据流（[English](docs/agentic_pipeline_architecture.md)） |
| [docs/contracts_zh.md](docs/contracts_zh.md) | 版本化数据契约（单一参考）（[English](docs/contracts.md)） |
| [docs/WOW_DEMO.md](docs/WOW_DEMO.md) | 五分钟演示路径，附诚实边界 |
| [docs/ATTRIBUTION.md](docs/ATTRIBUTION.md) | 代码、数据与文献的来源与许可证审计 |
| [docs/governance/](docs/governance/) | 架构不变量、ADR、技术债清单 |
| [CONTRIBUTING.md](CONTRIBUTING.md) | 如何贡献；[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) |

`ROADMAP.md` 是历史清单；与 `TECHNICAL_ROUTE.md` 冲突时，以路线文档为准。

## 7. 可复现性

- **测试。** 便携套件离线运行（`pytest tests/ -q --ignore=tests/src`；写作时 1,315 通过、2 跳过）；CI 在
  Python 3.11 与 3.12 上运行，另有 `verify` 任务覆盖 Parcels 对照，以及固定版本的
  `black` 格式检查。
- **确定性孪生实验。** 回收验证孪生实验固定其合成场（`_pin_validation_field`），
  并有守护测试钉住偏移孪生实验的精确输出，使数字只能在有意识地重新生成报告时改变。
- **分析脚本。** 验证战役、windage 扫描、搁浅评分与实现对照都是 `python -m` 入口，
  报告提交在 `pipeline_output/`。本 README 中的插图中
  [`scripts/make_figures.py`](scripts/make_figures.py) 从这些报告的数字重新生成。
- **数据。** 强迫场数据不随仓库分发（体积原因）；合成样例场按需生成，每个在线源
  都有离线回退。

## 8. 引用与许可

若在学术工作中使用 Flotsam，请通过 [CITATION.cff](CITATION.cff) 引用，并同时
引用上游 ADVECT 模型：

```bibtex
@software{flotsam,
  title  = {Flotsam: marine debris drift prediction built on ADVECT},
  author = {Zenn},
  year   = {2026},
  note   = {Version 0.3.0},
  url    = {https://github.com/zennlyu/flotsam},
  license = {MIT}
}
```

**来源与归属。** ADVECT V1.0（MIT）以 `ADVECTOR/` 原样引入；Parcels（MIT）仅作为
外部交叉验证参考；plasticparcels（MIT）贡献了移植的 Leeway 风滑移内核；
OpenDrift（GPL-2.0）只借用思路，按已发表方法重写、没有复制代码；PyGNOME（CC0）
是架构参考；Delft3D/SCHISM/FVCOM 是外部引擎，只在进程边界交换 NetCDF。完整的
来源表、数据来源与各风漂先验的文献依据见 [docs/ATTRIBUTION.md](docs/ATTRIBUTION.md)。

Flotsam 以 [MIT 许可证](LICENSE)发布。上游模型、其 OpenCL 内核与文档版权归
© 2021 Boyan Slat / The Ocean Cleanup 所有，同为 MIT 许可。

## 参考文献

1. The Ocean Cleanup Algorithms. *ADVECT V1.0* —— 全海洋海漂物输运模型。
   <https://github.com/TheOceanCleanupAlgorithms/ADVECTOR>
2. Delandmeter, P. & van Sebille, E. (2019). The Parcels v2.0 Lagrangian
   framework: new field interpolation schemes. *Geoscientific Model
   Development* 12, 3571–3584.
3. Dagestad, K.-F., Röhrs, J., Breivik, Ø. & Ådlandsvik, B. (2018). OpenDrift
   v1.0: a generic framework for trajectory modelling. *Frontiers in Marine
   Science* 5, 246.
4. Hersbach, H. et al. (2020). The ERA5 global reanalysis. *Quarterly Journal
   of the Royal Meteorological Society* 146, 1999–2049.
5. NOAA Global Drifter Program / AOML Physical Oceanography Division.
   <https://www.aoml.noaa.gov/phod/gdp/>
6. Chassignet, E. P. et al. (2007). The HYCOM (HYbrid Coordinate Ocean Model)
   data assimilative system. *Journal of Marine Systems* 65, 60–83.
