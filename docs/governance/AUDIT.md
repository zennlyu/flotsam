# 架构审计 — 最终报告

> 基线提交 `4a3fabf`（重构前快照） → 当前 `HEAD`（`governance/arch-hardening` 分支，32 个改进提交）。
> 本文所有数字均为实测；验证命令见文末。

## 1. 方法

每批改动遵循同一闭环：

```
扫描 → 定位架构熵 → 分析真实调用方 → 比较方案 → 选总复杂度最低的
→ 建行为基线 → 完整迁移调用方 → 删除被替代实现 → 独立复审
→ 全量验证 → 加防回归约束 → 记录 (PROGRESS / BACKLOG / ADR)
```

**Deletion Test** 是每层的判据：删掉这层，复杂度是消失，还是扩散到调用方？
`md_table`（一次试验后被删除）、`_advect_trajectories`、`advect_truth`、
`synthesizeManifest`、`advect_truth` 都是判据为「扩散」而删除的例子。

## 2. 起点：实测的架构熵

| 指标 | 基线 (`4a3fabf`) |
|---|---|
| 测试大文件 | `tests/test_pipeline.py` 单文件 **15,269 行** |
| 最大科学模块 | `seasonal_fate.py` **2,354 行 / 32 个顶层函数**（三类无关职责） |
| 控制台 | `console.js` 3,577 行 + `app.py` 2,434 行，两端各有一套运行清单/图层/状态逻辑 |
| 平行实现 | 同一语义 2–3 份：CRPS、Brier、rank/corr、经纬距、掩码转 float、网格采样、PDF rcParams、清单形状 |
| 契约定义 | `flotsam.*` schema 值在 2 处各写一次（Python 与 JS） |
| 依赖方向 | 科学包反向 `sys.path` 注入 `web_demo/` 副本；watershed 依赖 pipeline 的私有名 |
| 自动约束 | 无：没有循环依赖检查、契约唯一性检查、模块体积上限 |

## 3. 治理后的实测状态

| 指标 | 现在 | 证据 |
|---|---|---|
| 导入环 (SCC>1) | **0** | `tests/test_architecture_contracts.py::test_import_graph_is_acyclic` |
| 跨文件重复实现（≥8 行 AST 同构） | **0** 组（起点 16 组） | `test_no_duplicate_implementations`（不变式 7，机器强制） |
| `flotsam.*` schema 值定义次数 | 16 个值，**各 1 处** | `test_schema_values_have_one_definition` |
| `models.py` 纯净性（包内零依赖） | 强制 | `test_models_is_pure` |
| 科学包 → Web 层反向依赖 | **0** 处 | `test_science_never_imports_web` |
| watershed → pipeline 允许面 | 冻结为 5 个模块 | `test_watershed_surface_is_frozen` |
| 模块体积上限 | 棘轮：只许降，涨需就地写明理由 | `test_module_size_ratchet` |
| 测试 | **1306 passed / 3 skipped / 0 failed**（主检出，OpenDrift 可用） | 全量运行，见 §6 |
| 最大模块 | `console.js` 3,514 / `app.py` 2,212 / `recovery_validation` 2,085 / `seasonal_fate` **1,275** | `wc -l` |
| 生产模块数 | 92 → 97（新增 9 个深模块，删除 4 个神模块/平行模块） | `git ls-tree` |

### 3.1 新增的权威模块（每层都有真实调用方，无空壳）

| 模块 | 行数 | 拥有什么 | 入度（依赖它的模块数） |
|---|---|---|---|
| `models.py` | 220 | 全部领域数据类（唯一内核） | 34 |
| `geo.py` | 51 | 经纬距/度-公里换算 | 14 |
| `contracts.py` | 44 | `require_schema()` —— 版本化契约的唯一校验口 | 9 |
| `stats.py` | 62 | rank / corr / spearman（含 undefined 语义） | 4 |
| `transport.py` | 148 | 平流、末值、密度采样 | 4 |
| `gridding.py` | 75 | 规则 (lat,lon,time) 网格取样与坐标生成 | 2 |
| `run_index.py` | 48 | 两个控制台共用的运行目录扫描 | 2 |
| `seasonal_fate_maps.py` / `_transport.py` | 424 / 713 | 从神模块按领域切出的空间产品 / 输运与熵 | 1 + 测试 |

### 3.2 删除的平行/神模块

- `web_demo/numpy_advector.py`、`web_demo/*` 引导副本（11 个测试文件 + 3 个脚本改用 `flotsam_pipeline.numpy_advector`）
- `prob_validation.py`（234 行）→ 并入 `ensemble.py`（它评分的对象）
- `seasonal_validation.py`（263 行）→ 并入 `seasonal.py`（它验证的模型）
- `tests/test_pipeline.py`（15,269 行）→ 9 个按领域切分的测试文件 + `tests/pipeline_helpers.py`
- `console.js` 的 `synthesizeManifest`（运行清单的 JS 副本）→ 服务端 `report.manifest_from_plan()`

## 4. 七项工程属性的落点

| 属性 | 具体落点 |
|---|---|
| Single Source of Truth | 16 个 schema 值各 1 处；图层/面板/模式由 `LAYERS`、`PANEL_RENDERERS` 注册表派生；已评分时长 = `external_validation.SCORED_HORIZON_H`，经 manifest 下发；PDF 调色板与 rcParams = `report_pdf.blueprint_rc()` |
| Canonical Implementation | `geo`（距离）、`stats`（秩/相关）、`transport`（平流）、`gridding`（网格取样）、`contracts.require_schema`（版本校验）、`report.fmt_opt`（缺值渲染）、`run_index.scan_runs`（运行清单）—— 每项都删掉了被替代的副本 |
| Deep Modules | `geo` 51 行 / 入度 14；`contracts` 44 行 / 入度 9 —— 接口一行，内部封装整个语义 |
| High Cohesion, Low Coupling | `models` 入度 34、`numpy_advector` 21、`geo` 14 的稳定底层；`run_pipeline`（出度 25）与 `app.py`（19）是仅有的两个宽适配层，方向始终向下；0 个环 |
| Locality of Change | 改图层加一行 `LAYERS`；改面板加一行 `PANEL_RENDERERS`；改已评分时长改一个 Python 常量；改 CJK 字体策略改 `blueprint_rc` 一个函数 |
| Deletion over Accumulation | 每个新抽象都在同一提交里迁走全部调用方并删掉旧实现；见 §3.2 |
| Enforceable Architecture | 7 条架构不变式（含"同一实现不得有两份"）+ 3 个领域守卫（打包反向依赖、报告格式、清单溯源）+ 体积棘轮；每个全库扫描都断言了扫描量，防止"空集恒绿" |

## 5. 需要产品/数据决策（已记录，未擅自实施）

| 编号 | 事项 | 为何不能单方面做 |
|---|---|---|
| E-36 | `mission_planner.cluster_targets` 中第二点经纬度传反（潜伏 bug） | 修好会改变已发布的双胞胎摘要与回归数字 |
| E-13 | `us_east_shelf` 战役时长 `days=30` vs `days=14` | 影响对外报告的战役口径 |
| E-33 | 三条版本轨（ADVECTOR 0.1.0 / flotsam_pipeline 0.2.0 / flotsam_watershed 0.1.0）与分发名 | 对外发布契约 |
| E-47 | `watershed.html` 两个静态状态芯片渲染「OFFLINE READY」「B/C · 物理守恒已核对」 | 文案与产品诚实边界表述 |
| E-32 | 根目录 `pipeline_output/*` 受版本控制却被每次运行重写 | 发布流程约定 |

## 6. 如何验证与守住

```bash
# 全量测试（约 6 分钟；-m "not opencl" 跳过需 GPU 的用例）
MPLCONFIGDIR=/tmp/mplcache FLOTSAM_ECCO_NC=simulation_output/sample_currents.nc \
  python -m pytest -q -m "not opencl"

# 前端逻辑（无浏览器，纯函数级）
node web_console/test_console_logic.mjs
node web_console/test_watershed_logic.mjs

# 格式
python -m black --check flotsam_pipeline tests web_console
```

**新增代码时的自动闸门**：导入环、契约唯一性、`models` 纯净性、科学包不下沉、
watershed 冻结面、模块体积棘轮。**增长规则**：棘轮只许降；确需上涨必须在该行
注释里写明「涨的这几十行换掉了什么」。

## 7. 已知残余（可接受）

- `recovery_validation.py`（2,085 行）与 `run_pipeline.py`（1,447 行）仍偏大，但它们各自是单一职责的"长流程"，拆分点不清晰，硬拆会把状态在线程里传递；已由棘轮锁定不再增长。
- `tests/test_wave_*.py` 的文件名仍带内部波次编号（E-34）：改名是纯噪声 diff，收益只有观感，故不做。
- 控制台的 `console.js`（3,514 行）是单页应用的全部交互，没有构建步骤，无法按模块拆分而不引入工具链 —— 已在 `ARCHITECTURE.md` 说明这是有意的取舍。
