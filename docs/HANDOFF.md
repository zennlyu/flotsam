# Flotsam / ADVECT 项目交接文档

> 生成时间：2026-08-17 ｜ 最新提交：`c7aaeba`（main，已推送）｜ 测试：280 passed + 前端 115 项断言
> 本文档面向下一位接手的开发者/agent，读完即可独立推进。

> **🌙 夜间自主会话收尾（2026-08-17 晨）**：20 分钟循环已按用户指令停止。
> 本夜共交付 **9 个里程碑**（170 → 280 测试，前端 65 → 115 项断言，全部已推送 main）：
> ① 回收核算契约 `flotsam.recovery-accounting/v1`（RecoveryExecutor 类型化返回）
> ② `run_pipeline --json` 机器可读运行摘要（agentic 编排器末行解析）
> ③ `batch_regions --json` 批量聚合摘要（status ok|partial）
> ④ 汇报 PDF 被动回收专页（第 4 页：回收区地图 + 漂移箭头 + 分区清单；字体子集重建 161KB/420 字）
> ⑤ `docs/contracts.md` 契约单一参考（9 个版本化 JSON 契约）+ CLI 摘要 schema 标识
> ⑥ 自适应闭环决策轨迹契约 `flotsam.decision-trace/v1`（逐轮统计 + 停止原因，随运行归档）
> ⑦ 控制台 DECISION TRACE 侧栏面板 + 决策轨迹 JSON 链接
> ⑧ `observation_io --merge` 多机组观测合并（去重可选、region 冲突如实标注、stdout 纯 JSON）
> ⑨ pearl 运行重跑带决策轨迹（默认视图 `pearl_20260817T091832Z`）
> **待用户**：http://localhost:8300 目视确认（蓝图风格 / 演化动画 / 4 页 PDF / 决策轨迹面板）。
> 控制台服务器保持运行（端口 8300）；20 分钟自动化已删除，如需继续请重新设定。

---

## 一、最终目标（北极星）

**海洋塑料追踪的全流程 agentic 系统**：

洋流 + 风 + 河流 → 预测塑料去向 → 自动编排无人机蜂群巡航确认 →
产出**可引用、可报告的区域污染分布场模型**。

**当前阶段定位**：预测子系统已可用（区域规划工具）；分布场已有
**可交互的蓝图风格任务控制台**（`web_console/`，见下）；巡航层默认仿真、
无真实无人机，但**人工机组观测上传闭环已打通**（RFC 0002 模式 3，
`run_pipeline --observations`）——无无人机也能跑真实观测的同化与汇报。

---

## 二、硬性约束（接手必读）

1. **⚠️ 不要直接读取图片**：当前模型不是多模态模型，之前有模型尝试读图导致卡死。
   所有渲染验证只能通过"消除警告"或数值检查，**绝不能**用视觉能力看
   `distribution_map.png` 等图片。前端验证用 `node web_console/test_console_logic.mjs`
   （数值断言）+ curl 检查 API JSON。
2. **用户暂无无人机**：硬件接口（`SurveyExecutor`）已预留，**翻译层已就绪**
   （`hardware_adapter.py`：航点线格式 + 检出校验 + 抽象基类，真实适配器只需
   实现 `fly_mission`；无具体驱动、不虚构硬件能力）。**优先推进预测系统**。
   无无人机时的真实观测路径 = 人工机组模式（`--observations`，见 §四/§七）。
3. **推送已授权**：私有仓库 `zennlyu/flotsam`，可直接 push 到 main。
4. **诚实报告**：不夸大能力。系统不预测洋流（HYCOM 预测），我们只预测
   "给定洋流下垃圾去哪"。

---

## 三、仓库与环境

- 路径：`/Users/zenn/Desktop/side.project/ADVECT-main/`
- 远程：`https://github.com/zennlyu/flotsam.git`（main 分支）
- 环境：miniconda3 Python 3.12.7；numpy / xarray / netCDF4 / matplotlib / pandas / scipy / fastapi / uvicorn
- 平台：macOS（**无 `timeout` 命令**，长任务用 pytest 超时或后台运行）
- 测试：`python -m pytest tests/ -q` → **280 passed**
- 前端逻辑测试：`node web_console/test_console_logic.mjs` → 115 项数值断言
- 版本：`flotsam_pipeline/__init__.py` 中 `__version__ = "0.2.0"`
- 数据契约单一参考：`docs/contracts.md`（9 个版本化 JSON 契约的形状/
  方向/校验规则/版本演进约定）

---

## 四、架构（6 层 agentic 管线）

```
predict → plan → survey → assimilate → report → adaptive_loop
```

| 层 | 文件 | 说明 |
|---|---|---|
| ① 预测 | `flotsam_pipeline/probability_field.py` | 多源粒子释放 → 漂移概率场（默认 48h） |
| ①b 演化 | `flotsam_pipeline/evolution.py` | 同一次平流的 t+6h…t+48h 概率场快照序列（`evolution.nc`） |
| 平流内核 | `web_demo/numpy_advector.py` | `advect_2d`（Taylor-2）、`CurrentField2D` |
| 洋流 | `flotsam_pipeline/hycom_currents.py` | HYCOM ESPC 近实时 + GLBy0.08 历史分析 |
| 风 | ERA5（Open-Meteo） | 真实风优先，离线降级气候态 |
| ② 规划 | `flotsam_pipeline/mission_planner.py` | boustrophedon 覆盖路径 + 风窗口 |
| ③ 巡航 | `SurveyExecutor` 协议（`drone_simulator.py`） | 仿真 `DroneSimulator` / 人工机组回放 `ReplayExecutor`；真实硬件实现同协议 |
| ③b 观测上传 | `flotsam_pipeline/observation_io.py` | 人工机组观测 JSON 契约（`flotsam.observations/v1`，RFC 0002 模式 3） |
| ③c 飞行简报 | `flotsam_pipeline/flight_briefing.py` | mission_plan.json → 机组可读 Markdown（风窗口 + 航点表 + 上传步骤） |
| ③d Web 上传 | `web_console/`（`/api/run/{key}/upload`） | 控制台弹窗校验+归档机组观测（同 `--check` 规则，不自动回放） |
| ③e 浏览器回放 | `web_console/`（`/api/run/{key}/replay`） | 后台子进程离线回放已归档观测，轮询状态，完成后自动加载新运行 |
| ③g 控制台运行 | `web_console/`（`/api/pipeline-run`） | 控制台触发完整管线闭环（后台子进程，与回放共享单任务槽，`/api/job-status` 轮询） |
| ③f 硬件适配层 | `flotsam_pipeline/hardware_adapter.py` | 模式 2 翻译层：航点线格式 `flotsam.waypoints/v1` + 检出校验 + 抽象 `HardwareSurveyExecutor`（无具体驱动） |
| ④ 同化 | 峰值归一 | 观测更新概率场 |
| ⑤ 报告 | markdown + NetCDF + JSON + **run_manifest.json** + **report.pdf** | 控制台数据契约 + 蓝图风格 PDF 汇报 |
| ⑥ 自适应 | `flotsam_pipeline/adaptive_loop.py` + `decision_trace.py` | 瞄准"高密度×低置信"格重规划；决策轨迹归档 `decision_trace.json`（契约 `flotsam.decision-trace/v1`：逐轮统计 + 停止原因） |
| ⑦ 回收 | `flotsam_pipeline/recovery.py` | 已确认分布场 → 回收区 → 下游被动拦截点；双向契约 `flotsam.recovery-plan/v1`（计划）+ `flotsam.recovery-accounting/v1`（核算，`RecoveryExecutor.execute()` 的类型化返回值）；协议预留，无实现 |
| ⑧ 控制台 | `web_console/` | 蓝图风格 Web 查看器（分布场等值线 + 任务回放 + 回收规划 + 决策轨迹面板 + 预测演化动画） |

**关键入口**：

```bash
# 端到端闭环（9 个河口可选）
python -m flotsam_pipeline.run_pipeline --region yangtze
python -m flotsam_pipeline.run_pipeline --list-regions

# 干跑预览: 离线打印运行配置/网格/模式/预期产物 (无网络, 不写文件)
python -m flotsam_pipeline.run_pipeline --region yangtze --dry-run

# agentic 编排: 成功后 stdout 最后一行打印机器可读 JSON 摘要
# (status/mode/run_key/产物路径/关键数值/回收区数; 失败不打印, 退出码即信号)
python -m flotsam_pipeline.run_pipeline --region yangtze --json

# 批量多区域 + 聚合机器可读汇总 (每区域 run_key/摘要/回收, status ok|partial)
python -m flotsam_pipeline.batch_regions --json

# 人工机组模式（RFC 0002 模式 3）: 回放上传观测, 跳过仿真
python -m flotsam_pipeline.run_pipeline --region yangtze \
    --observations pipeline_output/uploaded_obs_demo.json

# 机组侧观测上传工具: 生成模板 / 校验上传文件 / 合并多机组批次
python -m flotsam_pipeline.observation_io --template --out obs.json
python -m flotsam_pipeline.observation_io --check obs.json
python -m flotsam_pipeline.observation_io --merge crew_a.json crew_b.json --out obs.json

# 机组侧飞行简报: mission_plan.json → 可读 Markdown (航点坐标/风窗口/上传步骤)
python -m flotsam_pipeline.flight_briefing pipeline_output/mission_plan.json

# 离线回放: 对归档先验 (prior.nc) 同化上传观测, 跳过预测阶段
python -m flotsam_pipeline.run_pipeline --region yangtze \
    --prior pipeline_output/runs/<run>/prior.nc --observations obs.json

# 任务控制台（蓝图风格分布场查看器, http://localhost:8300）
python -m web_console.app

# 批量跑所有注册河口 → 归档到 pipeline_output/runs/ (控制台多区域对比)
python -m flotsam_pipeline.batch_regions

# 验证战役（6 海区真实浮标）
python -m flotsam_pipeline.validation_campaign
python -m flotsam_pipeline.validation_campaign --leadtime-study
python -m flotsam_pipeline.validation_campaign --estuary-selfcheck

# 真实浮标验证（单区域）
python -m flotsam_pipeline.external_validation --source erddap
```

---

## 五、数据源（全部免费 / 零注册）

| 数据 | 来源 | 用途 |
|---|---|---|
| 近实时洋流 | HYCOM ESPC-D-V02 1/12° | 业务预测 |
| 历史洋流 | HYCOM GLBy0.08 GOFS 3.1（2018-12 ~ 2024-09） | 浮标验证配对 |
| 风 | Open-Meteo ERA5（Archive + Forecast） | 风漂 / 风窗口 |
| 漂流浮标 | NOAA/AOML GDP via ERDDAP | 真值验证 |

---

## 六、验证结论（诚实版，已写入 README/ROADMAP/CHANGELOG）

**75 个真实 GDP 浮标、6 海区、24h**：

- 稳健**中位技巧分 +0.23**，59% 浮标优于"原地不动"基线
- 中位绝对分离 ~22 km / 24h
- 强流区好：黑潮中位 +0.56；美东陆架（最接近目标场景）均值 +0.28、73% 优于基线
- 弱流 / 涡旋区差：加州沿岸 −0.27
- **均值技巧为负（−0.55）是统计假象**——近静止浮标使分母→0、skill→−∞，必须用中位数
- 风漂对浮标技巧有害（GDP 浮标带 15m 拖曳伞跟随次表层流，非表面漂浮物的完美代理）

**预报时长敏感性**（`--leadtime-study`）：

- 技巧在 72h 衰减到接近零：Gulf Stream（n=29）+0.28→+0.13→−0.08；
  US East Shelf（n=11）+0.31→+0.08→−0.02
- **可靠规划窗口 = 24-48h**，因此默认时长已从 72h 改为 48h

**目标河口（长江 / 珠江）无真实 GDP 浮标**，只有合成孪生自洽性检查
（yangtze 中位 0.535、pearl 0.844，分离 2-3.5km 仅反映扩散展宽，**非真实技巧**）。

---

## 七、生产就绪判定（已告知用户）

- ✅ 预测子系统：**可作区域规划 / 参考工具**（绝对精度 ~15-25km），不能精确点对点定位
- ✅ 被动回收规划：**规划建议级**（`recovery.py`）——只回收已观测确认
  （conf≥0.7）的质量，拦截点 = 回收区质心沿流场前向平流（24h），精度继承
  预测子系统；**无真实回收硬件**，真实执行 = 未来 Recovery Executor 层
- ✅ 人工机组闭环（RFC 0002 模式 3）：**已可用**——`mission_plan.json` 导出 →
  人工/外部平台飞行 → 观测按 `flotsam.observations/v1` 上传 →
  `run_pipeline --observations` 回放同化 → 报告/回收规划更新。
  事后上传用 `--prior runs/<run>/prior.nc` 对归档先验离线同化（不重跑预测）。
  这是无无人机条件下最接近真实运营的闭环。
- ❌ 完整 agentic 闭环：**未生产就绪**（巡航层是仿真，无真实无人机）
- 可靠窗口 24-48h

---

## 八、近期提交历史

```
c7aaeba  docs: observation_io --merge in README / ROADMAP / CHANGELOG / HANDOFF / contracts.md (280 tests)
0846d1f  feat: observation_io --merge — combine multi-crew observation batches into one upload
0d8fa81  docs: console decision-trace panel in README / ROADMAP / CHANGELOG / HANDOFF / contracts.md
257c3d1  feat: console DECISION TRACE panel — adaptive-loop stop reason + per-round stats in the sidebar
e843051  data: regenerate pearl run with decision trace (pearl_20260817T091832Z)
884d3be  docs: decision-trace contract in contracts.md §9 / README / ROADMAP / CHANGELOG / HANDOFF (273 tests)
c860002  feat: adaptive-loop decision trace — flotsam.decision-trace/v1 archived with each run
f1ba326  docs: contracts reference cross-links in README / ROADMAP / CHANGELOG / HANDOFF / architecture
283b732  feat: contracts reference (docs/contracts.md) + schema ids on CLI summary payloads
3302cc0  docs: passive-recovery PDF page in README / ROADMAP / CHANGELOG / HANDOFF (265 tests)
a213345  feat: report PDF gains a dedicated passive-recovery page (north-star stage 4)
6a722b8  docs: batch_regions --json in README / ROADMAP / CHANGELOG / HANDOFF (264 tests)
505bdf0  feat: batch_regions --json — aggregated machine-readable batch summary
f74be0f  docs: run_pipeline --json in README / ROADMAP / CHANGELOG / HANDOFF (260 tests)
c1f902f  feat: run_pipeline --json — machine-readable run summary for agentic orchestrators
d5293e4  docs: recovery accounting contract in README / ROADMAP / CHANGELOG / HANDOFF / architecture (256 tests)
d44bea6  feat: recovery accounting contract — flotsam.recovery-accounting/v1 (typed RecoveryExecutor result)
a54a4a4  docs: console-triggered pipeline runs in README / ROADMAP / CHANGELOG / HANDOFF (250 tests)
014b729  data: console-triggered run demo (pearl_20260817T063909Z)
a6fd61f  feat: console-triggered pipeline runs — start the full agentic loop from the browser
6854484  docs: pipeline --dry-run in README / ROADMAP / CHANGELOG / HANDOFF (242 tests)
98f8b1c  feat: run_pipeline --dry-run — offline preview of a run (no network, no writes)
5fdc7b4  docs: recovery contract stack in README / ROADMAP / CHANGELOG / HANDOFF (235 tests)
1100403  feat: recovery contract stack — two-way recovery_plan.json + RecoveryExecutor protocol (north-star stage 4)
e72e65c  docs: hardware adapter translation layer in RFC 0002 / README / ROADMAP / CHANGELOG / HANDOFF (228 tests)
4a5d469  feat: hardware adapter translation layer (RFC 0002 mode 2)
c7f7ca5  data: restore full-featured latest view (yangtze full run yangtze_20260817T055047Z)
5d291e5  docs: browser replay in RFC 0002 / README / ROADMAP / CHANGELOG / HANDOFF (218 tests)
a7b5e95  data: browser-replay demo — uploaded obs + replayed run (yangtze_20260817T054812Z)
1de4a4c  feat: browser replay — close the mode-3 loop from the console
e79ef8e  docs: web observation upload in RFC 0002 / README / ROADMAP / CHANGELOG / HANDOFF (210 tests)
3629eb9  feat: web observation upload — mode-3 crews validate+archive obs from the console
c2bcb27  docs: flight briefing in RFC 0002 / README / ROADMAP / CHANGELOG / HANDOFF (201 tests)
aceeabf  feat: flight briefing for mode-3 crews (mission_plan.json → readable Markdown)
03b034a  docs: offline observation replay (--prior) in README/ROADMAP/CHANGELOG/HANDOFF (184 tests)
b11ca73  data: mode-3 demo pair — online run (prior.nc) + offline replay against it
5548e76  feat: offline observation replay against archived prior (--prior)
76fa96c  fix: atomic run promotion — stage artifacts, promote root only on success
c9183bf  docs: observation upload CLI in README/ROADMAP/CHANGELOG/HANDOFF (177 tests)
fd21491  feat: observation upload CLI — --template / --check for mode-3 crews
cb032ad  docs: human-in-the-loop observation upload in README/HANDOFF (170 tests)
ca647b9  feat: human-in-the-loop observation upload (RFC 0002 mode 3)
ea091a8  docs: contour cross-dissolve in README/ROADMAP/CHANGELOG/HANDOFF (65 JS assertions)
afcc13c  feat: evolution playback contour cross-dissolve — 帧间等值线淡入淡出
4b50f74  docs: font_subset tooling in HANDOFF/ROADMAP/CHANGELOG (150 tests)
b02f213  feat: script report CJK vocab maintenance — font_subset.py (--check/--rebuild)
0b40730  docs: note bundled CJK font in README PDF feature line
9eec565  docs: bundled CJK font in README/ROADMAP/CHANGELOG/HANDOFF (145 tests)
9d90133  feat: bundle OFL Noto Sans SC subset for portable PDF CJK rendering
752b8a0  docs: smooth evolution playback in README/ROADMAP/CHANGELOG/HANDOFF (61 JS assertions)
cddc970  feat: smooth evolution playback — rAF 驱动帧间逐格插值
2fbcb96  docs: HANDOFF commit history + speed-tier note (55 JS assertions)
fd08200  feat: evolution playback speed tiers (0.5×/1×/2×) + docs
5d717a9  docs: report PDF export in README/ROADMAP/CHANGELOG/HANDOFF (142 tests)
427cf5d  feat: blueprint-styled report PDF export — /api/run/{key}/report.pdf
98337e6  docs: evolution auto-playback in README/ROADMAP/CHANGELOG/HANDOFF (46 JS assertions)
4b38817  feat: evolution frame auto-playback — 播放按钮循环播放预测帧 (900ms/帧)
05b2286  data: backfill evolution.nc for all 9 estuaries (8 frames each)
008434b  feat: forecast evolution — 概率场时间序列 (t+6h…t+48h) 管线+控制台
9c01b3a  docs: multi-run comparison in README/ROADMAP/CHANGELOG/HANDOFF (129 tests)
```

---

## 九、踩过的坑（避免重蹈）

1. **`region.center` 返回 `(lon, lat)`**，解包顺序别写反（`region_lon, region_lat = region.center`）。
2. **boustrophedon 不能加半格外延**（会超 range 触发裁剪，降低检出率）。
3. **可复现性**：禁用内置 `hash()`（PYTHONHASHSEED 每进程随机），用 `hashlib.sha256`。
4. **ERDDAP 三坑**：运算符要 URL-encode；约束不能带括号；时间是 1970 起的**秒**；
   响应时间是 ISO-8601 字符串。
5. **时间窗错配**：GDP 数据止于 2025-06，需用历史流场（GLBy0.08）配对，不能用近实时。
6. **控制台前端验证**：不要读图/截图。用 `node web_console/test_console_logic.mjs`
   （vm 沙箱数值断言）+ `curl` 检查 API JSON。浏览器 webview 在桌面空闲时可能
   不 attach（"browser guest not attached"），此时退回数值验证即可。
7. **console.js 是纯浏览器脚本**（无模块导出）：测试用 Node `vm` 沙箱 + DOM/Leaflet/fetch 桩加载。
8. **NetCDF 时间坐标**：`units` 写成 `"hours since forecast start"` 会让 xarray
   按 CF datetime 编码并解析失败（"forecast start" 不是日期）。用纯 `"hours"`
   + `long_name` 说明语义，读取端加 `decode_times=False`。
9. **matplotlib 3.10 移除了 `QuadContourSet.collections`**：逐层改线宽要用
   `contour(..., linewidths=[...])` 列表，不能再遍历 `cs.collections`。
   CJK 字形走回退字体（Arial Unicode MS），主字体缺字形的 UserWarning 是
   噪声，渲染作用域内 `filterwarnings("ignore", message="Glyph .* missing")`。
10. **PDF 中文字体打包**：`flotsam_pipeline/fonts/NotoSansSC-Subset.otf`
    是 pyftsubset 按报告字汇裁剪的子集。**新增中文文案后必须重跑子集**
    （否则新字缺字形）— 已脚本化：
    `python -m flotsam_pipeline.font_subset --check`（检查覆盖，CI 可用）
    `python -m flotsam_pipeline.font_subset --rebuild --source <完整字体>`。
    测试 `TestBundledCjkFont` + `TestFontSubsetTool` 断言字汇覆盖，
    缺字会直接失败提醒。
11. **重建字体子集后必须重启控制台**：运行中的 `web_console.app` 进程在
    启动时把字体文件注册进 FreeType；若之后 `--rebuild` 覆盖了
    `NotoSansSC-Subset.otf`，进程持有的旧文件句柄失效，PDF 首次渲染报
    `Could not load glyph (invalid stream operation)`（第二次请求因缓存/
    重注册而成功）。`pkill -f web_console.app` 后重启即可。
12. **磁盘满（ENOSPC）会阻塞一切**（git/pytest/控制台日志全部失败）。
    2026-08-17 曾发生：根分区 99%（仅剩 182Mi）。安全清理 = 只删
    `/private/var/folders/*/*/T/` 下的**陈旧** Instruments `*.ktrace`
    （性能分析临时产物）与 `iPad-Temporary-Files.noindex`（先确认
    `-newermt "-2 hours"` 无命中再删），一次释放 ~33G。**不要**动
    用户个人文件（Pictures/Movies/Desktop）、模拟器运行时（58G，iOS 开发
    在用）、`~/.zcode`（harness 运行时数据）。
13. **根 latest 布局曾被半截运行污染**（`evolution.nc` 反复出现 A 区域、
    manifest 是 B 区域）。根因：`run_pipeline` 逐步直写根目录，任何中断
    （kill/ENOSPC/Ctrl-C，**也包括测试里跑 `main()` 走到 step 1b**）都会
    留下半截、区域不一致的根。已修复：产物先写
    `pipeline_output/.staging/<region>_<pid>/`，全程成功后才归档 + 提升到
    根（step 7b `promote_run_to_root`）+ 清理 staging；陈旧 staging（>1h）
    下次运行自动回收；`.staging/` 已 gitignore。**测试里跑 `main()` 必须
    `monkeypatch.setattr(rp, "REPO_ROOT", tmp_path)`**，否则会写真实仓库根。

---

## 十、下一步建议（ROADMAP v0.4，按优先级）

1. **CMEMS GLORYS12 洋流**（需 Copernicus 账号）——提升近岸分辨率
2. **真实 SurveyExecutor 适配器**——翻译层已就绪（`hardware_adapter.py`：
   航点线格式 `flotsam.waypoints/v1` + 检出校验 + 抽象基类），等用户有
   无人机后只需实现 `fly_mission` 一个方法；在此之前**人工机组模式已可用**
   （`--observations` 回放上传观测，RFC 0002 模式 3）
3. **真实 Recovery Executor 适配器**——拦截装置硬件接入；契约已就绪
   （recovery_plan.json 双向契约 schema `flotsam.recovery-plan/v1` +
   `RecoveryExecutor` 协议预留, 实现 `execute(plan) -> RecoveryAccounting`
   即可, 核算经 `flotsam.recovery-accounting/v1` 序列化/校验；
   仓库内暂无实现, 不虚构回收能力）
4. **近岸高分辨率水动力**（SCHISM / FVCOM）——河口场景精度
5. （HANDOFF §10 可执行项已全部交付；剩余项均需外部条件：CMEMS 账号 / 硬件 / 大型水动力模型）

> 已完成：多区域控制台运行（9 河口归档）+ 被动回收规划（第四阶段）
> + 多运行对比（`/api/compare`，同区域 Δ(B−A) 等值线 + 数值统计）
> + **分布场时间演化**（`evolution.py` → `evolution.nc` → 控制台
> FORECAST EVOLUTION 开关 + 滑杆，t+6h…t+48h 逐帧切换预测概率场等值线）
> + **演化帧自动播放**（播放按钮循环步进 8 帧；拖帧/关层即暂停）
> + **演化播放速度档位**（0.5× / 1× / 2×，rAF 循环实时读取速度）
> + **演化帧间等值线淡入淡出**（rAF 驱动 cross-dissolve：出帧等值线
> 淡出 + 入帧淡入，掩盖等值线生灭的拓扑突变；每帧等值线缓存复用，
> tick 只更新透明度；停止时吸附整数帧恢复单图层精确渲染）
> + **汇报 PDF 导出**（`report_pdf.py` → `/api/run/{key}/report.pdf`，
> 蓝图风格最多 4 页：任务摘要/分布场/预测演化/被动回收
> （回收区地图 + 质心→拦截点漂移箭头 + 分区清单 + 已确认质量，
> 有回收区才渲染；页面按数据可用性裁剪、页码动态编号），
> 按需渲染并缓存到 `runs/<key>/report.pdf`；控制台顶栏"汇报 PDF"链接）
> + **PDF 中文化字体打包**（OFL Noto Sans SC 子集 161KB，覆盖报告全部
> 420 个中文字符，随仓库分发 `flotsam_pipeline/fonts/`；无系统中文字体
> 的机器也能渲染中文，测试断言字汇覆盖 + PDF 文本层含中文）
> + **报告字汇扩充脚本化**（`font_subset.py`：`--check` 检查覆盖 /
> `--rebuild` 重建子集 + 生成 vocab.txt；新增中文文案后一条命令更新）
> + **人工机组观测上传闭环**（RFC 0002 模式 3）：`observation_io.py`
> 定义 `flotsam.observations/v1` 上传契约（版本化 schema、unix+ISO 双时间戳、
> 逐条校验）；`ReplayExecutor` 把上传观测 one-shot 回放进自适应循环
> （不重复计入证据）；`run_pipeline --observations <file.json>` 跳过仿真
> 直接同化真实观测。机组侧工具已配齐：
> `python -m flotsam_pipeline.observation_io --template`（生成待填模板）/
> `--check <file.json>`（独立校验, 退出码 0/1）/
> `--merge a.json b.json [--out merged.json] [--dedupe]`（多机组批次 →
> 单批时序合并, 逐文件完整校验, 去重可选且只剔完全重复, meta 溯源）。
> 无无人机条件下最接近
> 真实运营的闭环：导出 mission_plan.json → 人工飞行 → 上传观测 → 回放 →
> 报告/回收规划更新。
> + **离线观测回放**（`--prior`）：每次运行归档先验概率场 `prior.nc`
> （step 1a）；机组事后上传观测时用
> `run_pipeline --prior runs/<run>/prior.nc --observations obs.json`
> 对**产出该计划的那个先验**做同化, 跳过整个预测阶段（不重拉流场/风场）。
> 诚实边界：无流场 → 回收拦截点退回质心；无风窗口；无 evolution.nc
> （控制台自动禁用演化开关）。修复了 `_local_spread` 形状 bug
> （曾返回 (H-1, W-1), 与概率场网格错位）。
> + **运行产物原子提升**（`run_pipeline` 可靠性修复）：产物先写
> `pipeline_output/.staging/<region>_<pid>/`，全程成功后才归档 + 提升到根
> latest 布局 + 清理 staging；中断的运行不再污染控制台 'latest' 视图
> （此前会出现 A 区域 evolution.nc 配 B 区域 manifest 的半截根）。
> + **飞行简报**（`flight_briefing.py`）：模式 3 机组的可读文档——
> mission_plan.json 是机器契约，机组需要能照着飞的简报：风窗口、逐架次
> 航点表（纬度/经度/预计到达，起飞/返回基地标注）、飞行后上传步骤。
> 诚实细节：无风场时规划器的哨兵窗口（全 horizon、max_wind_ms=0）渲染为
> "无风约束"而非假窗口；运行归档了 prior.nc 时回放命令自动带
> `--prior <run>/prior.nc`（离线回放）。入口：CLI
> `python -m flotsam_pipeline.flight_briefing <mission_plan.json>` +
> 控制台 `GET /api/run/{key}/briefing`（顶栏"飞行简报 FLIGHT BRIEFING"）。
> + **Web 观测上传**（控制台模式 3 入口）：顶栏"上传观测 UPLOAD OBS"→
> 蓝图风格弹窗，接受 CSV 行（时间ISO/unix,经度,纬度,数量,置信度；空行/#
> 注释跳过）或整段契约 JSON；`POST /api/run/{key}/upload` 用与
> `observation_io --check` 相同的规则校验，归档到
> `runs/<key>/uploaded_obs.json`，返回摘要 + 精确回放命令（prior.nc 存在
> 时自动带 `--prior`）。**不自动回放**：回放是重计算且改写根 latest 布局，
> 保持为终端显式命令（弹窗内展示）。校验失败 → 422 带索引错误；latest
> 伪运行拒绝归档（409）。`GET /api/run/{key}/upload-template` 提供预填
> 区域名/计划引用的模板下载。
> + **浏览器回放**（模式 3 闭环的最后一环）：弹窗"回放观测 REPLAY OBS"
> 按钮 → `POST /api/run/{key}/replay` 以独立子进程后台跑
> `run_pipeline --prior <run>/prior.nc --observations <run>/uploaded_obs.json`
> （日志 `.staging/replay_<region>.log`），`GET /api/replay-status` 轮询
> running/done/failed/idle，完成时报告新运行键（runs/ 前后差分检出）并
> 自动加载新运行。**单任务锁**串行回放（回放改写根 latest 布局，不能并发）；
> 任务状态存内存（服务重启即清空，归档运行不受影响）。前提：该运行已归档
> uploaded_obs.json 且有 prior.nc。离线回放无网络、秒级完成，故可安全在
> 控制台触发；终端命令仍可用（弹窗内展示）。至此模式 3 全流程
> （简报→飞行→上传→回放→新分布场）可完全在浏览器内完成。
> + **控制台触发管线运行**（完整闭环进浏览器）：顶栏"新运行 NEW RUN"
> 弹窗（区域下拉来自注册表 + 时长/机数/轮数参数）→ `POST /api/pipeline-run`
> 以独立子进程后台跑完整 `run_pipeline`（日志 `.staging/pipeline_<region>.log`），
> `GET /api/job-status` 统一轮询（回放/管线运行共用，`kind` 字段区分；
> `/api/replay-status` 保留为兼容别名）。区域键按注册表校验、数值参数
> 有界（越界 422）。回放任务管理器泛化为**共享单任务槽**（`_JOB`）：
> 回放与管线运行都改写根 latest 布局，故串行执行。冷启动需拉 HYCOM/ERA5
> （网络），缓存命中秒级（弹窗内如实标注）。完成后自动加载新运行。
>
> **演化功能注意**：快照是**预测**（给定流场下的粒子位置），不是观测；
> 每帧各自归一化（sum=1），展现的是空间展布随时间的演化。旧归档运行无
> `evolution.nc`，端点返回 404，前端自动禁用开关（显示"无演化数据"）。
> 重跑 `run_pipeline` 或 `batch_regions` 即可为历史区域补齐演化数据。
>
> **对比功能注意**：管线是确定性的（固定 seed + 缓存流场），同输入必复现
> 同分布场（corr=1.0, moved=0.0 是正确结果，不是 bug）。对比要产生有意义的
> 差异，需要不同输入：不同时刻的近实时流场（HYCOM 更新后重跑）、不同
> --duration/--drones/--rounds 参数、或未来接入实时数据后随时间自然变化。

---

**一句话交接**：预测子系统已验证可用（区域尺度、24-48h 窗口、中位技巧 +0.23），
北极星四阶段（预测→巡检→定位→被动回收）已全部有规划级实现并在蓝图风格控制台
（`web_console/`，`python -m web_console.app`）可视化，支持多运行对比与
t+6h…t+48h 预测演化平滑动画（rAF 帧间等值线淡入淡出 + 速度档位）、一键导出蓝图风格汇报 PDF
（中文渲染用打包的 OFL Noto Sans SC 子集，跨平台一致，字汇扩充已脚本化）；
人工机组观测上传闭环已打通（RFC 0002 模式 3：`--observations` 回放真实观测，
机组侧 `observation_io --template/--check/--merge` 工具 + `flight_briefing` 飞行简报
+ 控制台 Web 上传弹窗"上传观测" + 浏览器回放"回放观测" + 控制台触发
"新运行 NEW RUN"（完整 predict→survey→locate→recover 闭环可在浏览器内
发起与回放）配齐）；模式 2 硬件适配翻译层已就绪（`hardware_adapter.py`：
航点线格式 + 检出校验 + 抽象基类，真实适配器只需实现 `fly_mission`，
无具体驱动、不虚构硬件能力）；回收阶段契约栈已补齐（recovery_plan.json
双向契约 + 回收核算契约 `flotsam.recovery-accounting/v1`
（`RecoveryExecutor.execute()` 的类型化返回值，逐区布设/回收量/备注 +
严格校验）+ `RecoveryExecutor` 协议预留，与巡航层对称，无实现不虚构）；
管线 CLI 增加 `--dry-run` 干跑预览（离线打印配置/网格/模式/预期产物，
无网络不写文件，输入文件本地校验）与 `--json` 机器可读运行摘要
（成功后 stdout 最后一行单行 JSON：status/mode/run_key/产物路径/
关键数值/回收区数，供 agentic 编排器 `json.loads` 末行解析，
失败不打印、退出码即信号；`batch_regions --json` 同契约聚合
多区域批量摘要：status ok|partial + 每区域 run_key/摘要/回收/error；
两个 CLI 摘要载荷已带 schema 标识 `flotsam.run-summary/v1` /
`flotsam.batch-summary/v1`）；自适应闭环决策轨迹已归档
（`decision_trace.json`，契约 `flotsam.decision-trace/v1`：逐轮统计 +
停止原因 converged/plateau/max_rounds，此前只打印到 stdout；
随运行归档 + 根 latest + 控制台 `/api/run/{key}/decision-trace`，
旧版运行 404；控制台侧栏 DECISION TRACE 面板展示停止原因 + 逐轮统计，
底部"决策轨迹 JSON"链接直达契约原文）；全部 9 个版本化 JSON 契约的形状/方向/
校验/版本演进约定汇总于 `docs/contracts.md`；
汇报 PDF 增加被动回收专页（回收区地图 + 质心→拦截点漂移箭头 +
分区清单 + 已确认质量，有回收区才渲染；页面按数据可用性裁剪、
页码动态编号，完整运行 4 页；字体子集已按新字汇重建 161KB/420 字）；
9 河口分布场 + 回收规划已归档。代码干净、
280 测试通过、文档诚实。
下一步：CMEMS 高分辨率洋流或真实硬件适配器。**切记不要读图。**
