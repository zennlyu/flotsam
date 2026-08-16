# Flotsam

**预测海洋漂浮物会漂向哪里。**

Flotsam 是一个海洋垃圾输运模拟项目，基于 The Ocean Cleanup 的
[ADVECT V1.0](https://github.com/TheOceanCleanupAlgorithms/ADVECTOR)
构建。它在原版 GPU 加速模型之上扩展了**无需 GPU 的 NumPy 内核**和交互式
**Web 演示**，让漂移预测可以在任何机器上运行和实验。

> 🇬🇧 English documentation: [README.md](README.md)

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
| 文档 | 仅英文 | 英文 + 中文 |

NumPy 内核（`web_demo/numpy_advector.py`）是对 OpenCL 2D 内核的忠实向量化
移植：相同的 Taylor-2 平流格式、相同的涡旋扩散、相同的无搁浅边界处理。

## 快速开始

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
pip install -e ".[test]"
pytest -m "not opencl"     # NumPy + 纯 Python 测试（无需 GPU）
pytest                     # 完整套件（需要可用的 OpenCL 运行时）
```

## 路线图

见 [ROADMAP.md](ROADMAP.md) —— 要点：真实风场/波浪驱动（ERA5、Stokes 漂移）、
近岸高分辨率模型、公开的漂移预测 benchmark，以及（更长期的愿景）用于垃圾
检测的无人机巡查集成。

## 参与贡献

见 [CONTRIBUTING.md](CONTRIBUTING.md)。适合新手的任务包括 ERA5 风场接入、
Stokes 漂移、文档翻译、轨迹动画改进等。

## 血统与致谢

Flotsam 站在
[ADVECT V1.0](https://github.com/TheOceanCleanupAlgorithms/ADVECTOR)
（Doug Klink / The Ocean Cleanup Algorithms）的肩膀上。上游模型、其 OpenCL
内核及文档版权归 Boyan Slat 2021 所有，MIT 许可。Flotsam 的新增部分
（NumPy 内核、Web 演示、管线、文档）以相同的 MIT 许可发布。

如在学术工作中使用本软件，请参见 [CITATION.cff](CITATION.cff)。

## 许可证

[MIT](LICENSE)
