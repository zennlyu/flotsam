# Flotsam

**预测海洋漂浮物会漂向哪里。**

Flotsam 是一个海洋垃圾输运模拟项目，基于 The Ocean Cleanup 的
[ADVECT V1.0](https://github.com/TheOceanCleanupAlgorithms/ADVECTOR)
构建。它在原版 GPU 加速模型之上扩展了**无需 GPU 的 NumPy 内核**和交互式
**Web 演示**，让漂移预测可以在任何机器上运行和实验。

> 🇬🇧 English documentation: [README.md](README.md)

本仓库是漂移预测**软件**。不含飞控、机载视觉、空域流程或打捞装置控制。
仓库内的巡测来自软件仿真器。外部观测只按
[`flotsam.observations/v1`](docs/contracts.md) 进入。

已验证的海域和数据集：[docs/VALIDATION.md](docs/VALIDATION.md)。
每项能力处在哪一级（已对照观测 / 只核对过实现 / 只是能跑）：[docs/CAPABILITY_AUDIT.md](docs/CAPABILITY_AUDIT.md)。
之后的技术路线：[docs/TECHNICAL_ROUTE.md](docs/TECHNICAL_ROUTE.md)。

![任务控制台 — 拦截步骤：已确认的塑料团、建议的被动拦截点、其中一条建议的证据链](docs/assets/console.png)

<sub>任务控制台，第 03 步「拦截」。强迫场是真实的 HYCOM + ERA5；巡测观测是仿真的。</sub>

## 主要能力

克隆这个仓库之后，能做的是下面五件事。飞控和打捞装置不在其中。

| 能力 | 你得到什么 | 边界 |
|---|---|---|
| 漂移预测 | 无需 GPU 的 2D NumPy 内核，以及上游 OpenCL 2D/3D。强迫场可以是 HYCOM、ERA5 风、Stokes、河流，或离线样例场。 | 已评分的窗口是 24–48 小时。72 小时上，样本最大的两个海域技巧接近 0。 |
| 软件闭环 | 任务控制台 `http://localhost:8300`：概率场、仿真航迹、同化、报告、拦截点建议。一条命令：`docker compose up --build`。 | 巡测是 `DroneSimulator`。没有飞控。 |
| 观测进入 | 上传 `flotsam.observations/v1`（CSV 行或契约 JSON），对归档先验回放。 | 这是数据文件。仓库里没有相机，也没有检测模型。 |
| 报告离开 | Markdown、CF NetCDF、PDF、任务 JSON、拦截建议 JSON、决策轨迹。 | 拦截输出是选址建议，不会去布放拦网。 |
| 已记录的评分 | 75 条 NOAA GDP 浮标 × HYCOM、OSPAR 北海海滩、解析解、Parcels 与 OpenDrift 的实现对照。 | 数字、海域和负结果见 [docs/VALIDATION.md](docs/VALIDATION.md)。 |

---

## 它能做什么

给定海洋表面流场（可选风场），Flotsam 模拟漂浮垃圾——塑料、渔具、任何
有浮力的废弃物——在数天到数年间如何跨越海洋移动。支持：

- **2D 表面漂移** —— 粒子受表面流平流、风致漂移（windage）和涡旋扩散驱动
- **3D 全海洋输运** —— 具有真实尺寸、形状、密度的粒子，受浮力、风致垂直
  混合和深度相关扩散影响（上游 ADVECT 能力，OpenCL/GPU）
- **大规模并行计算** —— 上游 OpenCL 内核可处理百万级粒子和 TB 级驱动数据，
  自动分块适配任意内存预算

## Flotsam 相比上游 ADVECT 的新增内容

| | 上游 ADVECT | Flotsam |
|---|---|---|
| 2D 内核 | OpenCL（需要 GPU/CPU 驱动） | **+ 纯 NumPy 移植版** —— 零 GPU 依赖，随处可跑 |
| Web 演示 | 无 | **+ FastAPI + Leaflet**：在地图上点一下，看 500 个粒子漂移 |
| 数据管线 | 样例数据下载器 | **+ ECCO 对齐管线**（时间插值的 2D 流场） |
| 风场驱动 | 需要下载真实风场 | **+ 气候态风近似**，快速演示用 |
| Agentic 管线 | 无 | **+ 预测 → 仿真巡测 → 同化 → 报告 → 拦截点建议**，多轮自适应，任意注册河口。不含飞控 |
| 数据同化 | 无 | **+ 贝叶斯对数几率同化 + EIG 目标选择 + 概率评分（CRPS/Brier/可靠性）** |
| 长时程归趋 | 无 | **+ 概率搁浅（质量守恒）、季节/季风漂移图、跨月归趋与跨盆地输运统计** |
| 多尺度 | 无 | **+ 粗→细单向嵌套、多类别 windage 粒子、集合离散度** |
| 反向溯源 | 无 | **+ 反向积分 + 源归因**（控制台面板） |
| 调查平台 | 无 | **+ 时空实体图**：逐回收区证据链（运行→轮次→归因→跨源观测）、溯源锥×AIS 船迹相交（嫌疑过路船清单——供人工排查的线索，非执法证据）、出动级轮次溯源、控制台 EVIDENCE CHAIN 面板 |
| 部署 | 无 | **+ 一条命令 Docker 部署**，内置合成样例流场（无网络、无 GPU） |
| 文档 | 仅英文 | 英文 + 中文 |

NumPy 内核（`web_demo/numpy_advector.py`）是对 OpenCL 2D 内核的忠实向量化
移植：相同的 Taylor-2 平流格式、相同的涡旋扩散、相同的无搁浅边界处理。

## 快速开始

### 方式 0：一条命令部署（Docker，无网络、无 GPU）

最快看到完整闭环的方式。镜像内置一个小体量**合成样例流场**，以离线模式
运行（合成流场 + 气候态风 —— 不调用 HYCOM/ERA5/Open-Meteo），因此完全
无网络也能跑：

```bash
docker compose up --build
# → http://localhost:8300  （任务控制台）
```

控制台里点"新运行 NEW RUN"，即可对样例场跑完整 agentic 闭环
（预测 → 巡航 → 同化 → 报告 → 回收），约 1 秒完成，随后渲染蓝图风格
分布图、反向溯源/源归因面板与集合离散度图层。运行与归档持久化在命名卷中。

> 内置流场是**演示用合成场**（非真实环流）。生产请从 `docker-compose.yml`
> 去掉 `FLOTSAM_OFFLINE=1`，容器会拉取真实 HYCOM/ERA5 强迫（需网络）。

没有 Docker？本地生成样例场并跑同样的离线闭环：

```bash
pip install -r requirements-console.txt
python -m flotsam_pipeline.sample_data          # → simulation_output/sample_currents.nc
FLOTSAM_ECCO_NC=simulation_output/sample_currents.nc \
  python -m flotsam_pipeline.run_pipeline --region yangtze \
    --currents ecco --wind climate --no-stokes --no-river-dynamic
python -m web_console.app                        # → http://localhost:8300
```

### 方式 A：Web 演示（无需 GPU，约 5 分钟）

```bash
# 1. 安装依赖
pip install -r web_demo/requirements.txt

# 2. 准备流场数据（需要 ECCO 数据，见下方"数据"一节）
python web_demo/run_pipeline.py

# 3. 启动 Web 应用
cd web_demo/web
python -m uvicorn app:app --host 0.0.0.0 --port 8000
```

打开 http://localhost:8000 —— 在海洋上任意点击，观察粒子描绘漂移轨迹。

### 方式 B：完整 ADVECT 模型（OpenCL，用于正式模拟）

```bash
conda create -n advect && conda activate advect
pip install .                          # 安装 ADVECTOR 包
ADVECTOR_download_sample_data          # 下载 ECCO 样例数据（需 NASA Earthdata 账号）
ADVECTOR_examples_2D                   # 或 ADVECTOR_examples_3D
```

驱动数据和源/配置文件规范见[上游文档](documentation/)。

## 仓库结构

```
├── ADVECTOR/              # 上游模型核心（OpenCL 内核、驱动、I/O）
│   ├── kernels/           #   2D/3D OpenCL 内核
│   ├── model_core/        #   物理过程：平流、浮力、扩散、风阻…
│   ├── examples/          #   ECCO 示例 + 样例数据下载器
│   └── io_tools/          #   NetCDF 读写工具
├── INTEGRATOR/            # 上游工具：由 U/V 流场积分推导垂直速度 W
├── web_demo/              # ★ Flotsam 新增
│   ├── numpy_advector.py  #   2D 内核的无 GPU NumPy 移植
│   ├── run_pipeline.py    #   ECCO → 对齐 2D 流场 → 轨迹
│   └── web/               #   FastAPI 后端 + Leaflet 前端
├── documentation/         # 上游 NetCDF 格式规范
├── docs/                  # 项目战略与研究笔记
└── tests/                 # pytest 测试套件（内核单测 + 集成测试）
```

## 数据

驱动数据（海流、风场）**不随本仓库分发**——体积太大。两种获取方式：

1. **ECCO 样例数据** —— 运行 `ADVECTOR_download_sample_data`（需要免费的
   NASA Earthdata 账号）。
2. **自备流场** —— 任何符合
   [驱动数据规范](documentation/forcing_data_specifications.md) 的 NetCDF。

Web 演示使用 ECCO 2015 年表面流（EVEL/NVEL），由 `web_demo/run_pipeline.py`
完成对齐与时间插值。

## 测试

```bash
# Flotsam agentic 管线 + 控制台（NumPy 内核，无 GPU、无网络）
python -m pytest tests/ -q --ignore=tests/src     # 约 1200 项测试

# 上游 ADVECT 内核测试
pip install -e ".[test]"
pytest -m "not opencl"     # NumPy + 纯 Python 测试（无需 GPU）
pytest                     # 完整套件（需要可用的 OpenCL 运行时）
```

管线测试套件对每个物理/统计模块都用解析解验证（EIG 曲线形状、FTLE
应变/旋转、搁浅质量守恒、嵌套边界一致性、季节季风反转、集合往返一致），
外加端到端控制台端点测试。

## 验证与路线

已经对照过的海域、数据集和技巧数字见
[docs/VALIDATION.md](docs/VALIDATION.md)。

这个软件仓库接下来做什么、以及不接收什么（飞控、机载视觉、打捞装置），见
[docs/TECHNICAL_ROUTE.md](docs/TECHNICAL_ROUTE.md)。

[ROADMAP.md](ROADMAP.md) 是历史清单。它和 `TECHNICAL_ROUTE.md` 不一致时，
以路线文档为准。

## 参与贡献

见 [CONTRIBUTING.md](CONTRIBUTING.md)。适合新手的任务包括 ERA5 风场接入、
Stokes 漂移、文档翻译、轨迹动画改进等。

## 技术借鉴与血统（诚实标注）

Flotsam 借鉴了多个不同许可证的开源项目。下表逐项记录"借鉴了什么、以何种方式使用"，
使许可证边界可审计（英文详表见 [README.md](README.md#attribution--technical-lineage)）：

| 项目 | 许可证 | 借鉴内容 | 使用方式 |
|---|---|---|---|
| [ADVECT V1.0](https://github.com/TheOceanCleanupAlgorithms/ADVECTOR) | MIT | 2D/3D OpenCL 内核、数据格式 | 上游代码直接保留（`ADVECTOR/`） |
| [Parcels](https://github.com/Parcels-code/Parcels) | MIT | 独立交叉验证参考解 | 作为独立依赖：`oracle_crossval.py` 从同一网格数组构建 Parcels FieldSet 对照积分（不复制其代码进本仓库） |
| [plasticparcels](https://github.com/Parcels-code/plasticparcels) | MIT | 风滑内核（WindageDrift 的 Leeway 形式）**已移植**为 numpy 内核的可选参数 `wind_slip_form="leeway"`；Stokes/biofouling 作为参考阅读 | 直接移植并署名（MIT）；纯垂直过程超出 2D 表层内核范围，诚实不做 |
| [OpenDrift](https://github.com/OpenDrift/OpenDrift) | **GPL-2.0** | 仅两个思想：风查表 Stokes 近似；Leeway 物体分类学 | **零代码复用**——按公开方法自行实现为闭式近似（`stokes_fallback.py`）与文献值先验表（`particle_classes.py`） |
| PyGNOME | CC0 | 溢油预报架构参考 | 仅思想 |
| Delft3D / SCHISM / FVCOM | AGPL/混合 | 河口尺度水动力 | 仅作外部引擎——进程边界交换 NetCDF 文件，绝不链接或 vendor |

`particle_classes.py` 的 windage 先验引用公开文献值：Allen & Plourde 1999
（USCG leeway 数据库）；Breivik et al. 2011（leeway 方法）；Novelli et al.
2017（漂浮塑料风漂实测）。风查表 Stokes 降级比值（~1.4%）落在 Rascle &
Ardhuin (2013) 报告的全球比值带内。所有借用常数在代码内声明区间与溯源，
且均为工程先验。GDP 浮标不是塑料，见
[docs/VALIDATION.md](docs/VALIDATION.md) 与
[docs/TECHNICAL_ROUTE.md](docs/TECHNICAL_ROUTE.md)。

### 内核独立后端交叉验证（与 Parcels 对照）

在信任任何模型之前，先检验它的*实现*是否正确。Flotsam 用
**[Parcels](https://github.com/Parcels-code/Parcels)**（乌得勒支大学，MIT，
完全独立的粒子追踪实现）对 numpy 内核做交叉验证——同一流场、同一组
带抖动的释放点：

**实测一致性（12 h 漂移，50 粒子，Parcels RK4 作参考解）：**

| 合成场 | 时间步 | 中位分离 | 最大分离 |
|---|---|---|---|
| 线性剪切 | 1800 s | 0.092 km | 0.092 km |
| 线性剪切 | 600 s | 0.025 km | 0.025 km |
| 非线性正弦调制 | 1800 s | 0.120 km | 0.120 km |
| 非线性正弦调制 | 600 s | **0.040 km** | 0.040 km |

在业务时间步下，两个独立实现的分歧仅 **12 小时累计 25–40 米**，
且随 dt 加密按二阶收敛——与 Taylor-2 理论预期一致。完整报告：
[`pipeline_output/oracle_crossval_report.md`](pipeline_output/oracle_crossval_report.md)。

一条命令复现：

```bash
pip install parcels    # 可选; 未安装自动降级为离线 dt 收敛模式
python -m flotsam_pipeline.oracle_crossval --out pipeline_output/oracle_crossval_report.md
```

诚实边界：该检验度量的是**实现一致性**（格式+插值），不是物理技巧；
物理精度由 GDP 浮标验证战役单独评分。

## 血统与致谢

Flotsam 站在
[ADVECT V1.0](https://github.com/TheOceanCleanupAlgorithms/ADVECTOR)
（Doug Klink / The Ocean Cleanup Algorithms）的肩膀上。上游模型、其 OpenCL
内核及文档版权归 Boyan Slat 2021 所有，MIT 许可。Flotsam 的新增部分
（NumPy 内核、Web 演示、管线、文档）以相同的 MIT 许可发布。

如在学术工作中使用本软件，请参见 [CITATION.cff](CITATION.cff)。

## 许可证

[MIT](LICENSE)
