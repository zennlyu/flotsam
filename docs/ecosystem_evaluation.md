# 开源生态评估：可整合的框架、数据源与可视化库

> 评估日期：2026-08-16 ｜ 目的：为 ROADMAP Phase 2/3 选择可整合的现成开源技术
> 方法：GitHub API / 官方文档 / 实际 API 调用核实（star 数、许可证、活跃度均为实测）

---

## 0. 一句话结论

**保留 numpy 内核作为零依赖快速路径；用 Parcels（MIT、ECCO 原生）做验证与重计算后端；
用 plasticparcels / OpenDrift 的物理思想（而非代码）补齐 Stokes 与风漂；
数据侧用 Open-Meteo（demo）+ CMEMS（正式模拟）双轨。**

---

## 1. 粒子追踪框架对比

| 框架 | Stars | 许可证 | 活跃度 | Stokes | 风漂 | 搁浅 | 3D | ECCO 直读 | 整合方式 |
|---|---|---|---|---|---|---|---|---|---|
| **Parcels** | 357 | MIT | 极高 | 需自写 kernel | 同上 | 无内置 | ✅ | ✅（MITgcm C-grid 原生） | 验证 oracle + 可选重后端 |
| **plasticparcels** | 19 | MIT | 高 | ✅ | ✅ | 部分 | ✅ | 可改造 | **借用物理 kernel** |
| **OpenDrift** | 313 | ⚠️ GPL-2.0 | 高 | ✅（含从风查表） | ✅ | ✅ | ✅ | ✅（CF-generic + earthaccess） | 参考/对标（**禁抄代码**） |
| **PyGNOME** | 76 | CC0 | 中高 | ❌ | ✅ | ✅ | 部分 | ✅ | 架构参考（C++ 太重） |
| **ADVECT 上游** | 18 | MIT | **已死（2022）** | ❌ | ✅ | ❌ | ✅ | ✅ | Flotsam 即其继承者 |
| Delft3D | 56 | ⚠️ AGPL 混合 | 极高 | 可耦合 | ❌ | ✅ | ✅ | 自产流场 | Phase 4 河口流场源 |
| LTRANS / Ichthyop | — | — | 已死/错位 | — | — | — | — | — | 跳过 |

### 关键事实

- **Parcels**（https://github.com/Parcels-code/Parcels）：ECCO 就是 MITgcm 产品（C-grid），
  Parcels 提供 `parcels.convert.mitgcm_to_sgrid` + `FieldSet.from_sgrid_conventions` 直接读取，
  现有 ECCO 数据几乎零改造可喂入。MIT 许可零风险。
- **plasticparcels**（https://github.com/Parcels-code/plasticparcels，JOSS DOI 10.21105/joss.07094）：
  含 Stokes 漂移、风拖曳、biofouling 沉降逻辑，MIT 许可，kernel 可移植为 numpy 版。
- **OpenDrift**（https://github.com/OpenDrift/OpenDrift）：GPL-2.0 是硬约束——Flotsam 基于 MIT，
  vendor 其代码会污染许可证。可行方式：独立进程交叉验证；研读其 plastdrift 物理参数化后自行实现。
  特别值得借鉴：`drift:use_tabularised_stokes_drift`（无波浪数据时从风查表近似 Stokes）。
- **ADVECT 上游已休眠 4 年+**（最后推送 2022-04-12，无 V2 迹象）。Flotsam 的 numpy 移植
  已是该技术路线的事实继承者。README/CITATION 可注明"上游已停止维护"。

---

## 2. 数据源对比

| 数据源 | 变量 | 分辨率 | 获取方式 | 许可 | 难度 | 价值 |
|---|---|---|---|---|---|---|
| **ERA5 via Open-Meteo** | 10m U/V 风 | 0.25°/1h | REST，**零注册** | 非商业免费 | 极低 | ★★★★★ demo 实时真实风 |
| **ERA5 via cdsapi** | 10m U/V 风 | 0.25°/1h | CDS API，需注册 | Copernicus 免费+署名 | 低 | ★★★★★ 科研可复现 |
| **CMEMS GLORYS12** (001_030) | 海流 uo/vo | **1/12°**/日 | copernicusmarine | 免费+署名 | 低-中 | ★★★★★ 流场升级一个量级 |
| **CMEMS 波浪 NRT** (001_027) | **Stokes drift** VSDX/VSDY | 1/12°/3h | copernicusmarine | 免费+署名 | 低-中 | ★★★★★ Stokes 唯一顺路来源 |
| CMEMS WAVERYS (001_032) | 波浪再分析 | 1/5°/3h | copernicusmarine | 免费+署名 | 低-中 | ★★★ 历史回溯（1980 起） |
| HYCOM ESPC-D-V02 | 海流 | 1/12°，48h 更新 | THREDDS/OPeNDAP，免注册 | 公开 | 低 | ★★★★ 实时预报 + 独立验证源 |
| Met Office Wave (AWS) | SWH/周期（无 Stokes） | WW3 网格 | S3 直读，免注册 | CC BY-SA | 低 | ★★ 备用波浪源 |
| NMDC 中国近海 | 实测/区域 | 不定 | 注册申请 | 受限 | 高 | ★★ 补充验证 |

### 关键事实与风险

- **Open-Meteo 实测可用**：`archive-api.open-meteo.com/v1/archive?...&models=era5` 无需 key
  即返回长江口（31.4°N, 121.8°E）逐小时 10m U/V 风。⚠️ 许可为**非商业免费**——
  开源 demo 可用，商业化时需购买许可或切 cdsapi。
- **cdsapi**（Apache-2.0）：正式科研路径，0.25° 逐小时，1940 至今，API 可选 NetCDF 输出。
- **CMEMS 一个依赖解决两个 ROADMAP 目标**：GLORYS12 流场（1/12° ≈ 9km，覆盖长江口）
  + 波浪产品的 Stokes drift。`copernicusmarine` 工具箱（EUPL-1.2，调用不受传染）
  支持 subset 下载 NetCDF/Zarr + xarray 懒加载，无配额限制。
- ⚠️ **ERA5 波浪数据集不含 Stokes drift 直接输出**（只有 SWH/方向/周期）。
  Stokes 必须走 CMEMS 波浪产品，不要指望从 ERA5 推导。
- **中国近岸**：CMEMS 无中国海专属区域产品。河口尺度（<5km）的正解是 Phase 4
  自跑 SCHISM/FVCOM，用 GLORYS12/ERA5 做边界条件。

---

## 3. 可视化库对比

| 库 | 许可证 | 与 Leaflet 兼容 | 核心场景 | 难度 | 价值 |
|---|---|---|---|---|---|
| **wind-layer** | MIT | ✅ 原生插件 | 风场/流场粒子动画 | 低 | ★★★★★ |
| **leaflet-velocity** | CSIRO BSD/MIT | ✅ 原生 | 轻量速度场粒子 | 极低 | ★★★★ |
| **deck.gl TripsLayer** | MIT | 可叠加 | 轨迹拖尾、热图、时间拖动 | 中 | ★★★★★ |
| kepler.gl | MIT | 独立 React | 概率热图探索 | 中-高 | ★★★ |
| globe.gl | MIT | 独立 | 全球路径展示 | 中 | ★★★ |
| CesiumJS | Apache-2.0 | 替换式 | 3D 地球 | 高 | ★★（现阶段） |
| cambecc/earth | MIT | — | 算法参考（2022 停滞） | — | 参考用 |

- **wind-layer**（https://github.com/sakitam-fdd/wind-layer）：专为 earth.nullschool 风格
  风场粒子动画设计，原生支持 Leaflet，2.x WebGL 版支持 GeoTIFF 数据源 + 时序播放。
  现有 demo 就是 Leaflet，迁移成本最低。
- **deck.gl TripsLayer**：`getPath`/`getTimestamps` + `currentTime`/`trailLength`
  原生实现拖尾动画，GPU 渲染可处理数万轨迹。Phase 3 的时间拖动/概率热图即其标准用例。

---

## 4. 整合优先级（执行顺序）

### P0 — 立刻做（1-2 周）

1. **Open-Meteo ERA5 接入 web demo**：零注册，把气候态近似升级为真实 ERA5 风，
   保住"零下载"卖点。（对应 RFC 0001 的前哨）
2. ~~**Parcels 验证 oracle**~~ **已落地（Wave AH4，2026-08-23）**：
   `flotsam_pipeline/oracle_crossval.py` — 同网格数组重建 FieldSet，
   AdvectionRK4 参考 vs numpy Taylor-2，合成场 12h 分离 <0.12 km（探针实测）；
   无 parcels 环境自动降级 dt-convergence 模式。真实 HYCOM 场对照
   （含陆地掩码对齐）留待后续 Wave。

### P1 — Phase 2 主体（2-4 周）

3. **wind-layer 风场粒子动画**：现有 Leaflet 上叠加，视觉升级立竿见影。
4. ~~**copernicusmarine 工具箱**~~ **数据侧已落地（Wave AJ2，2026-08-23）**：
   `flotsam_pipeline/cmems_currents.py` 接入 GLORYS12 流场（uo/vo 归一化离线可测；
   真实拉取需免费注册 `copernicusmarine login`，无凭据环境自动 skip），
   `load_current_field(source="glorys")` 已接线。波浪 Stokes 侧已接
   （Wave AK1：`stokes_cmems.py` VSDX/VSDY 三级降级链第二级）。
5. **从 plasticparcels 移植 Stokes/风漂 kernel** 为 numpy 版（MIT 许可兼容）——
   风漂侧已落地（Wave AJ1，2026-08-23）：WindageDrift 的 Leeway 风滑形式
   已移植为 numpy 内核 opt-in `wind_slip_form="leeway"`；Stokes 侧已有自研
   实现（stokes_drift + AH2 降级），biofouling 属纯垂直过程，2D 内核诚实不做。

### P2 — Phase 3 验证期

6. **deck.gl TripsLayer** 替换轨迹绘制，为时间拖动/概率热图打基础。
7. **HYCOM**（免注册 OPeNDAP）作为 GLORYS12 独立对照源。
8. **OpenDrift 交叉验证**（独立进程，GPL 隔离）+ 搁浅功能设计参考。
   ✅ 交叉验证已落地（Wave AN，2026-08-24）：`opendrift_crossval.py` —
   OpenDrift 装在仓库外独立 venv（`../.opendrift_venv`），只经 subprocess
   + CF NetCDF/JSON 文件交换调用，绝不 import 进 Flotsam 进程。实测
   中位分离 0.0003–0.0005 km（标准自检场，12 h / 50 粒子）。搁浅功能
   设计参考仍为待办（Flotsam 已有自研概率搁浅 W10，参考优先级低）。

### 暂缓

CesiumJS（等全球尺度需求）、NMDC（注册重）、cambecc/earth（仅参考）、
Delft3D 粒子模块（Phase 4 河口流场源，注意 AGPL）。

---

## 5. 许可证红线备忘

| 来源 | 许可证 | 能否 vendor 代码 |
|---|---|---|
| Parcels / plasticparcels / wind-layer / deck.gl | MIT | ✅ 可以（保留署名） |
| cdsapi / ecmwf-opendata | Apache-2.0 | ✅ 可以 |
| PyGNOME | CC0 | ✅ 可以（公共领域） |
| **OpenDrift** | **GPL-2.0** | ❌ **禁止**，只能独立进程/思想借鉴 |
| **Delft3D** | **AGPL 混合** | ❌ SaaS 有传染风险，Open Core 拆分时隔离 |
| copernicusmarine 工具箱 | EUPL-1.2 | ⚠️ 调用 API 不受传染，vendor 需谨慎 |
| Open-Meteo API | 非商业免费 | ⚠️ 商业化需购买许可 |
