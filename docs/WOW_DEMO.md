# Wow Demo 素材清单 (W20 开源发布准备)

> 目标：给开源访客/投资人/合作方一条 **5 分钟内能跑完、能记住** 的演示路径。
> 所有命令均已在本机验证（2026-08-23，658 passed）。诚实边界：合成样例场
> 仅用于离线演示，真实技巧数字来自 NOAA 浮标验证（见 README）。

---

## 路径 1 · 一条命令（Docker，零网络）— 首选

```bash
docker compose up --build
# 打开 http://localhost:8300
```

> 已容器内验证（N6，2026-08-23）：构建时生成合成样例场，离线闭环 ~15s，
> 10 项产物齐全（含 4 成员集合），ensemble/backtrack 端点可用；
> 镜像 506MB（N5 起不再需要 web_demo/）。

演示脚本（约 90 秒）：
1. 顶栏 "新运行 NEW RUN" → 选 yangtze → 启动。约 1 秒完成完整闭环。
2. 地图：蓝图风格密度等值线 + 航迹 + 观测点逐次点亮（时间轴播放）。
3. 右侧遥测：估计总量 / 覆盖率 / 架次 / 决策轨迹（停止原因）。
4. 图层开关：打开 CONFIDENCE、ENSEMBLE SPREAD（默认运行即含 4 成员集合）。
5. BACKTRACK 面板：勾选点选 → 在热点处点 2-3 个观测点 → 反向溯源 →
   归因条形图指出主导源（"长江口"）。
6. 底部链接：汇报 PDF（蓝图风格 4 页）/ 飞行简报 / 任务计划 JSON。

**Wow 点**：无网络、无 GPU、1 秒闭环、反向溯源指认污染源。

## 路径 2 · 本地离线（无 Docker）

```bash
pip install -r requirements-console.txt
python -m flotsam_pipeline.sample_data
FLOTSAM_ECCO_NC=simulation_output/sample_currents.nc \
  python -m flotsam_pipeline.run_pipeline --region yangtze \
    --currents ecco --wind climate --no-stokes --no-river-dynamic
python -m web_console.app
```

同路径 1 演示（默认 4 成员集合已让 ENSEMBLE SPREAD 图层有数据）。

## 路径 3 · 真实数据（需网络）— 展示"真家伙"

```bash
python -m flotsam_pipeline.run_pipeline --region yangtze   # HYCOM + ERA5
python -m flotsam_pipeline.external_validation --source erddap   # NOAA 浮标验证
```

**Wow 点**：近实时 HYCOM 1/12° 流场 + 真实浮标技巧评分（README 有诚实数字：
中位技巧 +0.23，可靠窗口 24-48h）。

## 路径 4 · 科学深度（给学术/技术观众）

```bash
python -m pytest tests/ -q --ignore=tests/src        # 658 项, 解析解验证
python -m flotsam_pipeline.validation_campaign       # 6 区域 75 浮标战役
```

可展开讲的模块（每个都有解析验证 + 诚实边界注释）：
- 贝叶斯对数几率同化 + EIG 目标选择（`bayes_assimilation.py` / `eig_planner.py`）
- 概率搁浅三态状态机 + 质量守恒账本（`beaching.py`）
- 季节/季风漂移图（`seasonal.py`）+ 长期归趋/跨盆地输运（`fate_stats.py`）
- 多尺度嵌套（`nesting.py`）+ 多类别 windage（`particle_classes.py`）
- FTLE/LCS 回收选址（`recovery_siting.py`）
- 真实浮标季节反转验证（`seasonal.py` 的 `seasonal_reversal_skill`，r=0.58）+ ML 代理模型（`emulator.py`，~100× 加速）

## 素材缺口（发布前补齐）

- [x] 30 秒 GIF：`docs/assets/demo_evolution.gif`（1280×800，43 帧，总时长
      ~30.4s，`scripts/make_demo_gif.py` 从真实 `pipeline_output/evolution.nc`
      8 切片时序插值生成，末段回收区淡入 + 时间轴进度条）。
      **诚实边界**：这是数据驱动的预报演化动画，非控制台屏幕录制；
      "新运行 → 反向溯源"的交互录屏仍需人工补录（需要真实屏幕操作）。
- [x] README 学术版式与插图：`docs/assets/banner.png`（字标 + 技能衰减曲线）、
      `fig_architecture.png`（系统闭环）、`fig_validation.png`（分海域技巧与
      预报时长衰减）、`fig_windage.png`、`fig_beaching.png`、控制台截图、
      GIF —— 全部由 `scripts/make_figures.py` 从已提交报告的数字重绘。
      `docs/assets/hero.png` 保留为蓝图风格素材（旧版 README 使用）。
- [x] README 中英文版同结构重写（摘要 / 关键词 / 编号章节 / 图注 / 表注 /
      参考文献），冗长的运行细节移入 `docs/USAGE.md`。
- [x] 真实数据运行的 PDF 报告样例：`docs/assets/sample_report.pdf`
      （`render_run_pdf('pipeline_output')`，蓝图风格 4 页，51.8KB）
- [ ] GitHub Release tag + release notes（引用 1,315 tests / 浮标技巧数字）
      —— **依赖 push，与"仅本地绝不 push"铁律冲突，留待用户决策**

> 素材再生成：`python3 scripts/make_figures.py`（README/验证文档插图）、
> `python3 scripts/make_hero.py`、`python3 scripts/make_demo_gif.py`
> （hero/GIF 依赖 pillow；CJK 用系统字体 Arial Unicode MS）。

## 发布前检查（PyPI / 仓库卫生）

- [x] `flotsam_pipeline` 是可导入的正规包（`__version__ = "0.2.0"`，相对导入）
- [x] 依赖清单 `requirements-console.txt`（仅 numpy/pandas/xarray/netCDF4/
      matplotlib/fastapi/uvicorn/pydantic，无 GPU 重依赖）
- [x] `.gitignore` 排除大文件（simulation_output/*.nc、ocean data/）
- [x] `.dockerignore` 排除上游 ADVECTOR/大产物，镜像上下文小
- [x] **打包准备（N5）**：`flotsam_pipeline` 已自洽 — 内核/风场 vendored 进包、
      无 sys.path hack、隔离 wheel 构建 + 干净目录安装导入验证通过（TestPackaging 6 项）。
- [ ] **PyPI 决策**：当前 `setup.cfg` 打包的是上游 `ADVECTOR` 包（非 flotsam）。
      发布 flotsam 到 PyPI 需新增独立打包元数据（如 `pyproject` 的
      `[project] name="flotsam-pipeline"`），并与上游 ADVECTOR 的 PyPI 名做
      冲突检查 —— **未执行**，留待确认命名与发布策略后再做（诚实边界）。
- [x] LICENSE 头部年份/署名核对（MIT，上游 © 2021 Boyan Slat 已致谢）
- [x] CITATION.cff 更新到当前版本/作者（0.2.0 / 2026-08-23，补贝叶斯/集合关键词）
