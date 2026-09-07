# Flotsam 迭代状态机（ITERATION_STATE）

> **⏹ 循环已停止（2026-08-23）**：每 25 分钟的自主迭代 cron 已按用户要求
> 删除（automation-27e14816 与旧副本 automation-5d0dc86b 均已删除，
> CronList 确认为空）。**接手开发者请先读 `docs/HANDOVER.md`**（交接
> 入口：现状数字、可信度分层、下一步建议 Wave AA、工程纪律、关键入口）。
>
> 本文档仍是逐项工作的唯一状态源。历史循环规则：读本文件 → 找 in_progress
> 项继续 / 取下一个 pending 项 → 实现 → 验证 → 记录 evidence → git commit
> → 更新本文件。
>
> **科学严谨性铁律**：每个工作项必须先定义验证方案（解析解基准 / 对照实验 / 与旧实现 A/B），先写测试再实现。禁止虚构能力。保持 honest-boundary 注释风格。
>
> **回归铁律**：`python3 -m pytest tests/ -q --ignore=tests/src` 必须全绿（当前基线 **909 passed**，只增不减）。不改 tests/src（上游 ADVECT 原始测试）。Python 用系统 python3（miniconda）。不 push，只本地提交。

---

## 总目标

把 Flotsam 从"闭环骨架 + 启发式脑子"迭代成"更长更广时空尺度的、概率信息论驱动的全栈海漂塑料预测系统"，同时保持每一步可验证、可复现、开源可信。

> **✅ 里程碑（2026-08-23）**：Wave A-F + 下一步候选 N1-N7 **全部完成**（W1-W20 含 W14 经 N7 复活）。测试基线 280 → **485 passed**。系统已具备：贝叶斯同化 + EIG 规划 + 概率评分、概率搁浅 + 质量守恒、季节/季风漂移图（真实浮标季节反转验证 r=0.58）、长期归趋 + 跨盆地输运（含动力学盆地划分/拉格朗日归趋图）、多尺度嵌套 + 多类别粒子（含逐类搁浅/归趋）、卫星/公民观测接入、反向溯源 + 源归因、集合不确定性（默认开启 N=4）、ML 代理模型（~100× what-if 加速）、一条命令 Docker 离线部署（容器内冒烟验证通过，镜像 506MB 无 web_demo）、开源发布定位、flotsam_pipeline 自洽可独立安装（wheel 验证通过）。候选清单已清空；后续方向见文末说明。
>
> **✅ 里程碑（2026-08-22，Wave G）**：用户新方向"更长更广时空尺度的全面全栈方案" → Wave G（超广域·超长时程）**G1-G5 全部完成**。测试基线 485 → **508 passed** + node 前端断言 116 → 137。新增能力：季节化长期归趋预报（W16 时变季风风 × W17 长期搁浅引擎首次耦合）、季节跨盆地输运矩阵（冬夏主导 dest 翻转）、逐岸段年度搁浅通量产品（守恒闭合）、集合化季节归趋（参数不确定性 IQR 区间）、控制台 SEASONAL FATE 面板（全栈呈现，live 冒烟物理合理）。25 分钟自主迭代循环运行中（automation-27e14816）。

## 章节导航目录（CF1, 无损索引 — 单源文件不变, 只加锚链接）

> 3300 行单源文件的阅读负担用导航解决而非拆分: 每条 = Wave 键 · 主题 →
> Markdown 锚跳转. 状态唯一源铁律保持 (HANDOVER/定时器/历史锚点零影响).

- **Wave A** · 发布前可信度 — [跳转](#wave-a-发布前可信度)
- **Wave B** · 贝叶斯核心 — [跳转](#wave-b-贝叶斯核心)
- **Wave C** · 规划工程 — [跳转](#wave-c-规划工程)
- **Wave D** · 新能力接入 — [跳转](#wave-d-新能力接入)
- **Wave E** · 长广时空尺度 — [跳转](#wave-e-长广时空尺度)
- **Wave F** · 全栈呈现与发布 — [跳转](#wave-f-全栈呈现与发布)
- **Wave G** · 超广域·超长时程 — [跳转](#wave-g-超广域超长时程用户新方向-2026-08-22)
- **Wave H** · 动力学 × 季节融合 — [跳转](#wave-h-动力学-季节融合循环自动选取-2026-08-22)
- **Wave I** · 亚盆地空间聚类 — [跳转](#wave-i-亚盆地空间聚类循环自动选取-2026-08-22)
- **Wave J** · 年际变率·多年归趋 — [跳转](#wave-j-年际变率多年归趋循环自动选取-2026-08-22)
- **Wave K** · 多年空间气候态 + 全栈接入 — [跳转](#wave-k-多年空间气候态-全栈接入循环自动选取-2026-08-22)
- **Wave L** · 多年岸段通量气候态 — [跳转](#wave-l-多年岸段通量气候态循环自动选取-2026-08-22)
- **Wave M** · 跨盆地输运年际气候态 — [跳转](#wave-m-跨盆地输运年际气候态循环自动选取-2026-08-22)
- **Wave N** · 多年集合预报·方差分解 — [跳转](#wave-n-多年集合预报方差分解循环自动选取-2026-08-22)
- **Wave O** · 多年集合方差分解控制台接入 — [跳转](#wave-o-多年集合方差分解控制台接入循环自动选取-2026-08-22)
- **Wave P** · 年代际趋势·十年际归趋 — [跳转](#wave-p-年代际趋势十年际归趋循环自动选取-2026-08-23)
- **Wave Q** · 趋势情景控制台接入 — [跳转](#wave-q-趋势情景控制台接入循环自动选取-2026-08-23)
- **Wave R** · 趋势空间化·逐格热点漂移 — [跳转](#wave-r-趋势空间化逐格热点漂移循环自动选取-2026-08-23)
- **Wave S** · 趋势斜率图控制台接入 — [跳转](#wave-s-趋势斜率图控制台接入循环自动选取-2026-08-23)
- **Wave T** · 趋势岸段通量斜率 — [跳转](#wave-t-趋势岸段通量斜率循环自动选取-2026-08-23)
- **Wave U** · 趋势岸段通量斜率控制台接入 — [跳转](#wave-u-趋势岸段通量斜率控制台接入循环自动选取-2026-08-23)
- **Wave V** · 趋势跨盆地输运斜率 — [跳转](#wave-v-趋势跨盆地输运斜率m1-p1-融合循环自动选取-2026-08-23)
- **Wave X** · 极值统计·重现期风险 — [跳转](#wave-x-极值统计重现期风险循环自动选取-2026-08-23)
- **Wave Y** · 输运路径熵·可预测性 — [跳转](#wave-y-输运路径熵可预测性循环自动选取-2026-08-23)
- **Wave Z** · 年际熵变率·可预测性漂移 — [跳转](#wave-z-年际熵变率可预测性漂移y1-j1循环自动选取-2026-08-23)
- **Wave AA** · windage 敏感性真实验证战役 — [跳转](#wave-aa-windage-敏感性真实验证战役交接任务2026-08-23)
- **Wave AE** · 真实投放实验分析工具链 — [跳转](#wave-ae-真实投放实验分析工具链提案-7-衔接点代码化2026-08-23)
- **Wave AB** · 搁浅预测 vs 真实海滩垃圾监测 — [跳转](#wave-ab-搁浅预测-vs-真实海滩垃圾监测交接任务-22026-08-23)
- **Wave AD** · 真实投放-追踪-回收实验设计 + 合作提案 + W20 素材补齐 — [跳转](#wave-ad-真实投放-追踪-回收实验设计-合作提案-w20-素材补齐交接任务-342026-08-23)
- **Wave AF** · 搁浅轨迹对照 + 回收记录控制台/PDF 集成 — [跳转](#wave-af-搁浅轨迹对照-回收记录控制台pdf-集成提案-7-收尾2026-08-23)
- **Wave AG** · 投放实验一键分析编排器 — [跳转](#wave-ag-投放实验一键分析编排器aeaf-工具串联2026-08-23)
- **Wave AH** · 生态整合基础 — [跳转](#wave-ah-生态整合基础2026-08-23用户方向)
- **Wave AI** · 掩码场 oracle + 集合扰动维度 — [跳转](#wave-ai-掩码场-oracle-集合扰动维度2026-08-23)
- **Wave AJ** · 内核移植 + CMEMS 接入 + 数值稳定性根因修复 — [跳转](#wave-aj-内核移植-cmems-接入-数值稳定性根因修复2026-08-23)
- **Wave AK** · 波浪 Stokes 三级链 + 双源交叉对照工具 — [跳转](#wave-ak-波浪-stokes-三级链-双源交叉对照工具2026-08-23)
- **Wave AL** · 拖伞天然对照 + 向岸输运参数化 + OSPAR 扫描 — [跳转](#wave-al-拖伞天然对照-向岸输运参数化-ospar-扫描2026-08-24)
- **Wave AM** · 拖伞天然风滑实验多窗口战役 — [跳转](#wave-am-拖伞天然风滑实验多窗口战役用户方向-2026-08-24)
- **Wave AN** · OpenDrift 独立进程交叉验证 — [跳转](#wave-an-opendrift-独立进程交叉验证用户方向-2026-08-24)
- **Wave AO** · OpenDrift 掩码场交叉验证 — [跳转](#wave-ao-opendrift-掩码场交叉验证2026-08-24)
- **Wave AP** · SCHISM/FVCOM 非结构网格流场接入 — [跳转](#wave-ap-schismfvcom-非结构网格流场接入2026-08-24)
- **Wave AQ** · 真实 NOAA CO-OPS FVCOM 端到端验证 — [跳转](#wave-aq-真实-noaa-co-ops-fvcom-端到端验证2026-08-24)
- **Wave AR** · 拖伞战役可检测效应量 MDE — [跳转](#wave-ar-拖伞战役可检测效应量-mde2026-08-24)
- **Wave AS** · 拖伞战役扩样 — [跳转](#wave-as-拖伞战役扩样2026-08-24)
- **Wave AT** · 拖伞战役稳健性 / 区域异质性诊断 — [跳转](#wave-at-拖伞战役稳健性-区域异质性诊断2026-08-24)
- **Wave AU** · CMEMS 真实凭据激活 + 四个真实数据缺口修复 — [跳转](#wave-au-cmems-真实凭据激活-四个真实数据缺口修复2026-08-24)
- **Wave AV** · 跨源闭环实验: GLORYS 当真相, HYCOM 当预测 — [跳转](#wave-av-跨源闭环实验-glorys-当真相-hycom-当预测2026-08-24)
- **Wave AW** · 假阳性矫正: 虚警可证伪 + 仿真注入 + 贝叶斯/EIG 生产接线 — [跳转](#wave-aw-假阳性矫正-虚警可证伪-仿真注入-贝叶斯eig-生产接线2026-08-25-用户方向)
- **Wave AX** · 真实海况虚警稳健性: AW 修复在真实 HYCOM/ERA5 下的验证 — [跳转](#wave-ax-真实海况虚警稳健性-aw-修复在真实-hycomera5-下的验证2026-08-25-接手被打断的战役)
- **Wave CA** · 时空实体图：污染溯源调查平台本体层最小版 — [跳转](#wave-ca-时空实体图污染溯源调查平台本体层最小版2026-09-06-用户方向环保界-palantir)
- **Wave CB** · 发布就绪审计 — [跳转](#wave-cb-发布就绪审计自主选取-2026-09-07-ca-清空后从-roadmap-未勾项-pypi-前置条件选取)
- **Wave AC** · 搁浅验证战役·源解析释放 — [跳转](#wave-ac-搁浅验证战役源解析释放ab-负结果翻正路径-正式立项-2026-09-07)
- **Wave CC** · 容器部署完整性 — [跳转](#wave-cc-容器部署完整性自主选取-2026-09-07-rfc-余项全外部依赖后转向部署路径审计)
- **Wave CD** · 契约文档一致性 — [跳转](#wave-cd-契约文档一致性自主选取-2026-09-07-上轮预登记候选-c-审计先行)
- **Wave CE** · 警告治理 — [跳转](#wave-ce-警告治理自主选取-2026-09-07-docker-e2e-仍受阻-转-673-警告巡检)
- **Wave CF** · 单源文档可导航性 — 拆分风险否决, 无损导航目录 + 完整性守卫 — [跳转](#wave-cf-单源文档可导航性自主选取-2026-09-07-docker-仍受阻-转上轮预登记拆分风险评估)
- **Wave CG** · CI 依赖单源化 — 拆分审计 + -e .[web,test] 对齐 + 守卫 — [跳转](#wave-cg-ci-依赖单源化自主选取-2026-09-07-docker-连续-7-轮受阻-转-parcels-abi-监控候选时发现更根本的分叉)
- **Wave CH** · verify extras CI 覆盖 — Parcels oracle + ABI 显性化 — [跳转](#wave-ch-verify-extras-ci-覆盖自主选取-2026-09-07-队列尽后-roadmap-7-未勾项全外部依赖-转上轮预登记候选-b)
- **Wave CI** · 测试套件健康度 — flaky 双跑 + AQ 静默死亡复活 — [跳转](#wave-ci-测试套件健康度自主选取-2026-09-07-队列尽后新方向评估)
- **Wave CJ** · 硬编码日期回归防线 — 推广审计 + 守卫防回潮 — [跳转](#wave-cj-硬编码日期回归防线ci1-教训推广-2026-09-07)

## Wave 总览

| Wave | 主题 | 工作项 | 状态 |
|---|---|---|---|
| A | 发布前可信度（便宜高回报） | W1 W2 W3 W4 | done ✅ |
| B | 贝叶斯核心（闭环的脑子） | W5 W6 W7 | done ✅ |
| C | 规划工程（硬件可信） | W8 W9 | done ✅ |
| D | 新能力接入 | W10 W11 W12 W13 W14 | done ✅（W14 经 N7 复活） |
| E | 长广时空尺度 | W15 W16 W17 | done ✅ |
| F | 全栈呈现与发布 | W18 W19 W20 | done ✅ |
| G | 超广域·超长时程（用户新方向 2026-08-22） | G1 G2 G3 G4 G5 | done ✅ |
| H | 动力学 × 季节融合（循环自动选取 2026-08-22） | H1 H2 | done ✅ |
| I | 亚盆地空间聚类（循环自动选取 2026-08-22） | I1 I2 | done ✅ |
| J | 年际变率·多年归趋（循环自动选取 2026-08-22） | J1 J2 | done ✅ |
| K | 多年空间气候态 + 全栈接入（循环自动选取 2026-08-22） | K1 K2 | done ✅ |
| L | 多年岸段通量气候态（循环自动选取 2026-08-22） | L1 | done ✅ |
| M | 跨盆地输运年际气候态（循环自动选取 2026-08-22） | M1 | done ✅ |
| N | 多年集合预报·方差分解（循环自动选取 2026-08-22） | N1 | done ✅ |
| O | 多年集合方差分解控制台接入（循环自动选取 2026-08-22） | O1 | done ✅ |
| P | 年代际趋势·十年际归趋（循环自动选取 2026-08-23） | P1 | done ✅ |
| Q | 趋势情景控制台接入（循环自动选取 2026-08-23） | Q1 | done ✅ |
| R | 趋势空间化·逐格热点漂移（循环自动选取 2026-08-23） | R1 | done ✅ |
| S | 趋势斜率图控制台接入（循环自动选取 2026-08-23） | S1 | done ✅ |
| T | 趋势岸段通量斜率（循环自动选取 2026-08-23） | T1 | done ✅ |
| U | 趋势岸段通量斜率控制台接入（循环自动选取 2026-08-23） | U1 | done ✅ |
| V | 趋势跨盆地输运斜率（循环自动选取 2026-08-23） | V1 V2 | done ✅ |
| X | 极值统计·重现期风险（循环自动选取 2026-08-23） | X1 X2 | done ✅ |
| Y | 输运路径熵·可预测性（循环自动选取 2026-08-23） | Y1 Y2 | done ✅ |
| Z | 年际熵变率·可预测性漂移（循环自动选取 2026-08-23） | Z1 Z2 | done ✅ |
| AA | windage 敏感性真实验证战役（交接任务 2026-08-23） | AA1 | done ✅ |
| AB | 搁浅预测 vs 真实海滩垃圾监测（交接任务 #2，2026-08-23） | AB1 AB2 AB3 | done ✅ |
| AD | 真实投放-追踪-回收实验设计 + 合作提案 + W20 素材补齐（交接任务 #3/#4，2026-08-23） | AD1 AD2 | done ✅（实验执行依赖外部合作） |
| AE | 真实投放实验分析工具链（提案 §7 衔接点代码化，2026-08-23） | AE1 AE2 | done ✅ |
| AF | 搁浅轨迹对照 + 回收记录控制台/PDF 集成（提案 §7 收尾，2026-08-23） | AF1 AF2 AF3 | done ✅ |
| AG | 投放实验一键分析编排器（AE/AF 工具串联，合作方一条命令入口，2026-08-23） | AG1 | done ✅ |
| AH | 生态整合基础：技术借鉴诚实标注 + Stokes 风查表降级 + 先验溯源 + Parcels oracle（用户方向 2026-08-23） | AH0 AH2 AH3 AH4 | done ✅ |
| AI | 真实掩码场 oracle 对照 (闭合 AH4 边界) + HYCOM time 维自适应修复 + 集合扰动维度扩展（2026-08-23） | AI1 AI1b AI2 | done ✅ |
| AJ | plasticparcels Leeway 风滑内核移植 (MIT) + CMEMS GLORYS12 接入 + polyfit 数值稳定性根因修复（2026-08-23） | AJ1 AJ2 AJ3 | done ✅ |
| AK | CMEMS 波浪 Stokes 三级降级链补齐 + HYCOM×GLORYS 双源交叉对照工具（2026-08-23） | AK1 AK2 | done ✅ |
| AL | 拖伞天然对照 + 向岸输运参数化 + OSPAR 扫描（2026-08-24） | AL1 AL2 AL3 | done ✅ |
| AM | 拖伞天然风滑实验多窗口战役 — 扩大 AL1 样本至可引用（用户方向 2026-08-24） | AM1 | done ✅ |
| AN | OpenDrift 独立进程交叉验证 — 第四个生态整合（ecosystem §8，用户方向 2026-08-24） | AN1 | done ✅ |
| AO | OpenDrift 掩码场交叉验证 — 闭合 AN 诚实边界（对称 AI1 Parcels masked，2026-08-24） | AO1 | done ✅ |
| AP | SCHISM/FVCOM 非结构网格流场接入 — 重心插值规则化打通嵌套管线（2026-08-24） | AP1 | done ✅ |
| AQ | 真实 NOAA CO-OPS FVCOM (NGOFS2) 端到端验证 — 闭合 AP 诚实边界 + 修 masked-array bug（2026-08-24） | AQ1 | done ✅ |
| AR | 拖伞战役可检测效应量 (MDE) — 把"有统计力"从 n≥20 落成 80% 统计力效应量口径（2026-08-24） | AR1 | done ✅ |
| AS | 拖伞战役扩样 — 探针定方向 + 6 个 2024 窗口, n=24/54→50/150, MDE 0.533→0.370（2026-08-24） | AS1 | done ✅ |
| AW | 假阳性矫正 — 虚警可证伪 + 仿真虚警注入 + 贝叶斯/EIG 生产接线（用户方向 2026-08-25） | AW1 AW2 AW3 AW4 | done ✅ |
| CA | 时空实体图 + 溯源锥×AIS(库+console) + 跨源证据链 + 轮次归属 + 调查工作台 — 污染溯源调查平台（用户方向 2026-09-06: "环保界 Palantir"） | CA1-CA10 (CA7 外部依赖) | done ✅ |

---

## Wave A — 发布前可信度

### W1 · 洋流双线性空间+时间插值 — `done` ✅
- **现状**：`web_demo/numpy_advector.py` `CurrentField2D.sample_uv` 是 9km 网格最近邻采样（空间+时间都是），NaN→0，引入阶梯误差。
- **方案**：实现 NaN 感知双线性空间插值 + 线性时间插值（角落权重按非 NaN 邻居重归一；全 NaN→NaN→调用方置 0 保持 zero_nans 语义；支持循环经度；纬度/时间越界 clamp）。`CurrentField2D` 增加 `interpolation="bilinear"|"nearest"` 参数，默认 bilinear，保留 nearest 做 A/B。`calculate_partials` 保持上游有限差分不动（Taylor2 修正项，与上游 ADVECT 一致）。`in_ocean_2d` 保持最近邻（掩码判断）。
- **验证方案**：
  1. 均匀流场：双线性采样处处精确（内点误差 < 1e-12）
  2. 线性剪切场 u=ax+b：双线性对线性场精确复现（误差 < 1e-10）
  3. 圆形流场轨迹：半径漂移 bilinear < nearest（对照实验）
  4. 时变线性场：中间时刻采样精确
  5. NaN 海岸：部分 NaN 角落 → 重归一正确；全 NaN → 0
  6. 循环经度：跨 ±180° 采样连续
  7. 回归：benchmark 6/6、全套 pytest 绿、E2E 时长可接受
- **evidence**（2026-08-22）：
  - 新增 11 个测试（TestBilinearSampling 10 个 + invalid-interpolation 1 个），全套 **291 passed**（基线 280 + 11）
  - benchmark 6/6 PASS（uniform 0.037km / circular 0.138% / diffusion 0.215% / windage 0.017km / stokes 0.010km / batched 0.5000）
  - 真实 HYCOM 缓存 E2E：yangtze 24h/2机/2轮，1.7s 闭环完成，4 回收区，确认质量 78.2%
  - A/B 对照：线性剪切场离网格采样 bilinear 误差 <1e-10，nearest 误差 >0.05 m/s（半格阶梯误差实证）
  - NaN 重归一测试：NaN 角落不稀释结果（4.0 精确 vs 朴素求和的 3.0）
- **notes**：`calculate_partials`（Taylor2 梯度项）保持上游最近邻有限差分——与上游 ADVECT 行为一致，梯度项是二阶修正，插值收益小且改动会破坏与上游的可比性。

### W2 · 源强数据驱动 — `done` ✅
- **现状**：`regions.py` 9 河口 source strength 是手工无量纲权重，无物理依据。
- **方案（执行中修正）**：原计划"通量驱动 strength"被证伪——概率场归一化（sum=1）会消掉绝对强度，单区域运行中改 strength 不改变概率场形状。修正后的正确用途：① 新建 `river_flux.py` 文献数据模块（Lebreton 2017 Table 1 + Meijer 2021 Table S5，数值逐项核自原文）② run_manifest.json 增加 `region.flux` 块（物理单位上下文）③ markdown 报告增加"河流塑料输入上下文"段落（含文献引用）④ `rank_regions_by_flux()` 跨区域优先级排序。无文献数据的河流（黄河/密西西比/尼罗）如实置 null，不编造。
- **验证方案**：9 河口相对强度排序与文献一致；管线输出变化可解释；pytest 绿。
- **evidence**（2026-08-22）：
  - 新增 14 个测试（TestRiverFlux 9 个 + manifest/markdown 集成 5 个），全套 **305 passed**（291 + 14）
  - 文献排序断言通过：长江(333kt) > 恒河(115kt) > 珠江(73.9kt) > 亚马逊(38.9kt) > 湄公河(22.8kt)，与 Lebreton 2017 Table 1 一致
  - 无数据河流（yellow/mississippi/nile）primary_flux 返回 None，manifest flux 块数值为 null（诚实边界测试通过）
  - 莱茵河 fallback 测试：Lebreton 未收录 → 退回 Meijer 正文值 5.4 t/年
- **notes**：子河口分配比例（如长江口/杭州湾之间）文献未给出，保持 regions.py 手工权重并在报告中标注为工程假设。未来多区域质量守恒模拟（W17）时绝对通量才真正进入动力学。

### W3 · 集合预报 demo — `done` ✅
- **现状**：`predict_endpoint` 单粒子确定性预报，无置信区间。
- **方案**：`ensemble.py` — 扰动物理参数（windage U(0.5,1.5)×、扩散 U(0.5,1.5)×、种子偏移）生成 N 成员集合 → 成员平均场 + 逐格 spread。概率评分：CRPS（离散分布形式 E|X−y|−½E|X−X'|，haversine 距离）+ 最小可信区覆盖率（概率降序累加至质量 ≥ level）。孪生实验真值：同内核独立种子 + 1.5× 扩散。CLI demo：`python -m flotsam_pipeline.ensemble`。
- **验证方案**：集合覆盖率；spread-skill；确定性退化（N=1 零扰动 → bit-identical）。
- **evidence**（2026-08-23）：
  - 新增 14 个测试（TestEnsemble），全套 **319 passed**（305 + 14）
  - 退化性质测试通过：1 成员 + 零扰动与确定性 build_probability_field bit-identical（rtol 1e-12）
  - CRPS 解析性质测试通过：点质量在观测处 = 0；点质量距观测 1°（赤道）→ CRPS ≈ 111.2 km（rel 1%）
  - 孪生 demo 实测：8 成员，CRPS 9.0 km，覆盖率 @50% = 63% / @80% = 93% / @95% = 100% —— 略过离散（保守方向，宁可区间偏宽不漏真值，科学上安全）
  - 覆盖率单调性测试通过（cov95 ≥ cov50）
- **notes**：诚实边界已写入模块 docstring 与 meta：扰动只覆盖参数不确定性，不含洋流场误差与模型结构误差，集合离散度是下界。孪生实验只测"参数扰动能否覆盖采样噪声"，不测真实海洋技巧。score_ensemble 的 crps_det 对照项目前与集合同值（均值场），真正的"确定性 vs 集合"对照需 W7 接入单成员基线。

### W4 · 反向平流溯源 demo — `done` ✅
- **现状**：只有正向平流。
- **方案**：`backtrack.py` — 反向中点法（二阶精度）：k1=v(x_n,t_n) → x_mid=x_n−k1Δt/2 → k2=v(x_mid,t_mid) → x_{n−1}=x_n−k2Δt。洋流+windage+Stokes 全部反向。负位移 no-beaching 边界（完整位移→单轴降级→原地）。`attribute_sources`：回溯终点→最近源半径内归因，够不着→未归因（不强行分配）。CLI demo：`python -m flotsam_pipeline.backtrack`。
- **验证方案**：正向释放→反向回溯回收率；解析场往返误差 < 网格尺度；归因逻辑测试。
- **evidence**（2026-08-23）：
  - 新增 11 个测试（TestBacktrack），全套 **330 passed**（319 + 11）
  - 均匀流场 48h 往返误差 **0.9 m**（亚米级，二阶中点法+双线性采样）
  - 线性剪切流场 24h 往返 < 1 km 测试通过
  - 20 观测点回溯归因 100% 到源；归因逻辑测试（50/50 分配、未归因、最近源优先）全过
- **notes**：诚实边界已写入模块 docstring：① 扩散项不可逆，backtrack 恒用零扩散，只追溯平流主导部分 ② 速度场误差随反向时长累积，可靠窗口同正向 24-48h ③ 搁浅-再悬浮历史无法反演。

---

## Wave B — 贝叶斯核心

### W5 · 贝叶斯数据同化 — done ✅
- **现状**：`assimilation.py` 乘性启发式 `prior×(1+α·evidence)+0.05α`，confidence 硬编码三档，未检出信息被丢弃。
- **方案**：log-odds 贝叶斯更新：显式检测似然 p(detect|present)、虚警率 p(detect|absent)、未检出负似然；后验 confidence 从后验概率自然导出；保留 peak-normalized 的质量守恒性质作为对照。接口不变（输入观测、先验场 → 后验场 + confidence），旧实现保留为 `method="heuristic"` 供 A/B。
- **验证方案**：合成真值实验（已知分布 + 模拟观测含虚警/漏检）：贝叶斯后验的 Brier score / 对数似然优于启发式；未检出降低后验概率（定向测试）；重复观测饱和（不会无限放大）；现有 adaptive loop E2E 仍收敛。
- **evidence**：`flotsam_pipeline/bayes_assimilation.py`（新模块）+ 13 个测试全过，343 passed（基线 330）。
  - 实现：逐格二元存在状态，先验经 **odds 映射**（odds=prob×scale, p=odds/(1+odds)，下界 odds≥1e-4 保证零先验格可被检出翻转）；检出 +ln(p_d/p_fa)≈+2.71 高斯核加权；未检出 ln((1−p_d)/(1−p_fa))≈−1.34，plan 支持列表（多轮独立巡查各贡献一份负证据，跨轮累积）；后验存在概率存入 meta 供 W6 EIG 消费。
  - 验证：① 参数校验（0<p_fa<p_d<1 之外抛错）② 检出抬升/未检出降低后验（定向）③ 未检出 vs 启发式方向性对比（启发式不变，贝叶斯下降）④ 重复检出增量递减饱和（sigmoid 有界）⑤ 多轮未检出单调累积下降 ⑥ confidence 连续值非三档硬编码 ⑦ 零先验格可被重复检出翻转（p>0.5）⑧ A/B：含虚警观测下贝叶斯虚警格质量更低、真值/虚警判别比更高 ⑨ E2E：贝叶斯同化器经 `assimilate_fn` 注入 run_adaptive_loop，3 轮正常检出且 used_nondetection=True。
  - 附带修复：`adaptive_loop.run_adaptive_loop` 新增 `assimilate_fn` 注入点（默认 None=启发式，向后兼容），plans 列表传入同化器。
- **notes**：诚实边界已写入 docstring：① 二元有/无是对连续密度的简化 ② p_d/p_fa 假设常数（真实随海况/光照变化，观测 confidence 已部分捕获并作权重）③ 未检出依赖 plan 航迹，无 plan 退化为仅检出更新 ④ 有检出格不再叠加负证据（避免双重计数的近似）。发现既有规划器局限（非 W5 回归）：2 架/150km 配置下 plan_mission 退化为基地原地航点（启发式路径同样退化），已记录待 W8 处理。

### W6 · 期望信息增益（EIG）规划器 — done ✅
- **现状**：`adaptive_loop.py` 目标得分 = density×(1-confidence)^penalty，无熵、无前瞻。
- **方案**：next-best-view：候选观测动作的 EIG = H[prior] − E_obs[H[posterior]]，用 W5 的贝叶斯更新模型解析/蒙特卡洛估计；贪心或 top-K 选择；旧启发式保留为 A/B 基线。
- **验证方案**：合成真值实验：EIG 策略达到同等 confirmed mass 所需架次/航程 ≤ 启发式；信息增益单调性测试；plateau 检测仍有效。
- **evidence**：`flotsam_pipeline/eig_planner.py`（新模块）+ 8 个测试全过，351 passed（基线 343）。
  - 实现：二元检测模型解析 EIG（无需蒙特卡洛）：q=p·p_d+(1−p)·p_fa，EIG=H(p)−q·H(p_det)−(1−q)·H(p_nod)，同时计入检出与未检出两种结果的期望信息；`select_eig_targets` 与 `high_value_cells` 同签名，经 `adaptive_loop.run_adaptive_loop` 新增的 `target_fn` 注入点接入（默认 None=启发式，向后兼容）。
  - 数值验证：EIG≥0 恒成立；峰值在 p≈0.5（~0.29 nats @ p_d=0.75, p_fa=0.05）；p→0/1 趋零（不重访已定论格）。
  - 判别力测试（启发式失败场景）：高密度已确认格 (p=0.99, density 0.9) vs 低密度未确认格 (p=0.4, density 0.1) — 启发式错选已确认格（得分 0.225 vs 0.09），EIG 正确选未确认格（0.290 vs 0.011，比值 26×）。
  - E2E：EIG + 贝叶斯同化器双注入 run_adaptive_loop 正常运行并检出。
- **notes**：诚实边界已写入 docstring：① 逐格独立 (mean-field) 近似，忽略观测高斯核的格间相关，簇内 EIG 被重复计数（排序语义不受影响）② 启发式后验无 posterior_presence_prob 时用 density odds 映射近似。E2E A/B 中两策略在孪生场景给出相同目标（后验排序巧合重合），判别力由单元测试的构造场景保证。

### W7 · 概率验证框架 — done ✅
- **现状**：skill = 1−sep/baseline 只评确定性点预报。
- **方案**：CRPS、reliability diagram、Brier score 接入 external_validation；集合预报（W3）+ 概率同化（W5）的统一评估入口。
- **验证方案**：对完美集合（孪生实验）CRPS 有界且小于气候态基线；reliability 对角线偏差量化。
- **evidence**：`flotsam_pipeline/prob_validation.py`（新模块）+ 9 个测试全过，360 passed（基线 351）。
  - 实现：三类 proper scoring rules 统一入口 `score_probabilistic_field`：① CRPS（复用 ensemble.crps_grid）+ 气候态（均匀分布）对照 + crps_skill ② Brier score + Brier skill score（相对气候态）③ reliability diagram 分箱 + 加权对角线偏差。样本型 CRPS（集合点值）供快速评分。
  - 数值验证：Brier 完美=0/气候态=0.25/BSS 完美=1/反向预报<0；校准预报 rel dev≈0.03、过自信≈0.42；样本 CRPS 点质量=0/偏移 d→d；点质量恰在观测 CRPS=0 skill=1 Brier=0。
  - 附带修复：`ensemble.score_ensemble` 确定性对照 bug — 原 crps_det 与 crps_ens 都用 mean（对照失效且从未返回），改为 member 0 单场 vs 集合混合场，新增 crps_deterministic_km 字段。
- **notes**：诚实边界已写入 docstring：① 二元有/无沿用 W5 简化，真值存在场需外部提供（孪生实验可生成）② reliability 需足够样本量，n_per_bin 一并返回供判断，样本过少时偏差仅作诊断不构成校准结论。

---

## Wave C — 规划工程

### W8 · VRP/TSP 航线优化 — done ✅
- **现状**：farthest-first 聚类（固定 30km）、所有出击塞 windows[0]、风窗口单点、boustrophedon 固定东西向。
- **方案**：扫描线按簇主轴旋转（PCA 主轴）；多风窗口时序调度；机间空间+时序分配（先做纯 numpy 启发式 VRP，OR-Tools 作为可选依赖不强制）。
- **验证方案**：同场景总航程/覆盖价值对比旧实现；风窗口利用率；pytest 绿。
- **evidence**：`flotsam_pipeline/vrp_planner.py`（新模块）+ 9 个测试全过，369 passed（基线 360）。
  - 实现：`cluster_principal_axis`（簇内格 PCA 主轴，局部切平面 km）；`pca_sweep_lines`（沿主轴旋转的 boustrophedon 扫描线）；`cells_under_segments`（点到线段距离覆盖判定，支持斜线）；`schedule_across_windows`（架次按时序贪心铺到多风窗口）。经 `plan_sortie(path_mode="boustrophedon_pca")` 与 `plan_mission(multi_window=True)` opt-in 接入，默认行为不变。
  - 数值验证：致密 45° 斜向带（3 宽×10 长）PCA 完整航程 570 km vs 东西向 719 km，**节省 20.7%**（正确指标是含转场的完整航程，非线长）；PCA 覆盖 20/30 格；轴对齐带 PCA 不显著更差（≤15%）；多窗口调度把架次铺到 w2（w1 只够 1 个 1.5h 架次）。
- **notes**：诚实边界已写入 docstring：① PCA 在局部切平面计算，高纬/大区域有投影误差（巡航区 <2° 可忽略）② 近圆簇特征值接近时主轴方向不稳定，但不会比东西向更差 ③ 多窗口调度是贪心时序铺排非全局最优 VRP，机间空间分配仍按簇价值。OR-Tools 未引入（纯 numpy 启发式已验证有效，避免重依赖）。

### W9 · 回收选址升级 — done ✅
- **现状**：只平流每区 1 个质心，确定性，无不确定性。
- **方案**：区内全格粒子前向平流 → 汇聚密度场取 argmax；FTLE/LCS 汇聚带指标（有限时间李雅普诺夫指数，基于流场梯度）作为选址辅助；拦截点附不确定性椭圆（来自 W3 集合）。
- **验证方案**：解析涡旋场中 FTLE 脊线与解析汇聚线一致；合成漂移粒子在拦截点的通过率高于质心法。
- **evidence**：`flotsam_pipeline/recovery_siting.py`（新模块）+ 9 个测试全过，378 passed（基线 369）。
  - 实现：`convergence_intercept`（回收区全格按密度加权前向平流 → 汇聚密度场 argmax 拦截点，附质心对照与漂移距离）；`ftle_field`（流图 Jacobian 中心差分 + 2×2 解析最大奇异值，FTLE=(1/T)ln σ_max，边界单侧差分退化，meta 记录 δ/T）；`intercept_uncertainty_ellipse`（拦截点样本协方差 2σ 椭圆：半长/半短轴 km + 朝向）。
  - 解析验证：① 纯应变流 u=αx,v=−αy：FTLE 均值 0.0999 ≈ α=0.1，std 0.00013（均匀应变处处相等）② 刚体旋转流（等距无拉伸）：FTLE ≈ 0.002 ≈ 0 ③ 剪切流：全区汇聚选址拦截点偏离质心 57 km（与解析位移一致），证明"质心≠质量汇聚处" ④ 椭圆：各向异性样本半长轴 >3× 半短轴，中心=样本均值。
- **notes**：诚实边界已写入 docstring：① FTLE 中心差分需 δ 远小于流场特征尺度，高 FTLE 数值依赖 δ/T 选取（meta 已记录）② 汇聚密度场继承平流内核精度（~15-25 km）③ 不确定性椭圆只反映样本离散度，不含模型结构误差 ④ 只产出选址建议（规划层），不控制真实回收装置。FTLE 尚未接入 plan_recovery 主流程（作为独立选址辅助工具，避免改动已固化的 recovery JSON 契约 v1）——接入留待 W18 报告层或契约 v2。

---

## Wave D — 新能力接入

### W10 · 搁浅（beaching）模型 — done ✅
- 现状 no-beaching（沿岸滑行）。方案：概率搁浅（上岸粒子按概率滞留/再悬浮），质量守恒账本（漂浮/搁浅/再悬浮三态）。验证：质量守恒恒等式、解析海岸场景。
- **evidence**：`flotsam_pipeline/beaching.py`（新模块）+ 7 个测试全过，385 passed（基线 378）。
  - 实现：三态状态机 FLOATING/BEACHED/EXITED：撞岸掷骰 p_beach 决定搁浅（停在最后海上位置）或沿用 no-beaching 沿岸滑行；搁浅粒子每步掷骰 p_resuspend 再悬浮（位置不变）。独立平流实现，复用内核 taylor2/eddy/XorshiftRNG/in_ocean_2d/no-beaching 边界 + 精确米→度转换，**不修改 advect_2d**（既有 380+ 测试与下游行为不变）。质量守恒账本：每 save 步记录 n_floating/n_beach/n_exited + 累计搁浅/再悬浮事件数。
  - 验证：① 合成海岸（东侧 NaN 陆地 + 1.5 m/s 东向流）：p_beach=1.0 → 40/40 搁浅，位置全在海岸海上侧（lon≤123.05）② p_beach=0.0 → 0 搁浅（纯 no-beaching）③ 质量守恒恒等式每步 violation=0 ④ p_resuspend=0.5 → 116 再悬浮事件（p_resuspend=0 → 0）⑤ 单次撞岸概率搁浅比例 0.57∈(0,1)。
- **notes**：诚实边界已写入 docstring：① p_beach/p_resuspend 常数假设（真实依赖海岸坡度/波能/粒径，W13 粒子分类可后续驱动逐类参数）② 搁浅位置=最后海上格（精度=一个网格步长，非真实岸线交点）③ 不模拟岸上输运。强向岸流下再悬浮粒子同一步又被推回海岸重新搁浅是物理正确（事件计数器可验证再悬浮确实发生）。

### W11 · 卫星遥感观测同化 — done ✅
- Sentinel-2 塑料检测契约适配器：检测结果 → `flotsam.observations/v1`（复用 observation_io 校验）。先做格式层 + 模拟数据 E2E（不依赖真实卫星账号）。honest boundary：真实卫星处理链为未来工作。
- **evidence**：`flotsam_pipeline/satellite_io.py`（新模块）+ 6 个测试全过，391 passed（基线 385）。
  - 实现：`SatelliteDetection` 输入契约（t/lon/lat/area_m2/classifier_confidence/cloud_fraction/plastic_index/scene_id）；`detection_to_observation` 语义映射：count=round(area/item_area) 面积代理件数（≥1）、confidence=classifier_conf×(1−cloud)^sensitivity 云量惩罚、drone_id=SATELLITE_SOURCE_ID(−100) 专用负值源标识；`satellite_observations_roundtrip` 经 observation_io 统一校验闸门往返；`make_synthetic_satellite_detections` 模拟检测供离线 E2E。
  - 验证：面积→件数折算（50m²/1m²=50 件、小面积≥1、大 item_area 件数少）；云量惩罚（0.9×0.8=0.72、sens=2 → 0.576、全云→0）；专用负 drone_id；参数校验（conf>1/cloud<0/area<0/item_area=0 抛错）；12 条模拟检测契约往返 count/drone_id 保持；喂给启发式与贝叶斯同化器均正常。
- **notes**：诚实边界已写入 docstring：① 真实 Sentinel-2 处理链（L2A 大气校正→漂浮物指数→分类器→检测）不在本模块，是未来工作 ② count 是面积代理，与无人机真实计数口径不同，绝对量纲不可直接比较（报告应注明源）③ 模拟检测只保证格式量纲合法，不模拟真实遥感物理。

### W12 · 公民科学观测入口 — done ✅
- 手机友好上传页（console 新增轻量入口）→ 同一 observations 契约。验证：上传→回放→同化 E2E。
- **evidence**：`flotsam_pipeline/citizen_io.py`（新模块）+ `web_console/static/citizen.html`（手机友好上报页）+ console `/citizen` 路由与 `/api/run/{key}/citizen-upload` 端点 + 9 个测试全过，400 passed（基线 391）。
  - 实现：`CitizenReport` 输入契约（abundance 等级 1-4 + report_quality 自评 + location_radius_m 位置不确定半径）；`report_to_observation` 语义映射：count=丰度→保守件数（默认 {1:1, 2:5, 3:20, 4:100}，宁可低估）、confidence=report_quality×exp(−radius/falloff) 位置惩罚、drone_id=CITIZEN_SOURCE_ID(−200)；console 端点接收简化报告格式 → citizen_io 适配 → observation_io 统一校验闸门 → 归档 citizen_obs.json + 回放命令；手机页支持地理定位（精度如实计入可信度）。
  - 验证：丰度→件数映射全等级正确；位置惩罚指数衰减（0m→0.8、500m→0.8×e⁻¹、单调递减）；专用负源 id 与卫星区分；参数校验；10 条模拟报告契约往返；喂两种同化器正常；console 端点 E2E（2 条报告 → 200 + total_count=21 + 归档路径 + 回放命令；越界 abundance/缺字段/空列表 → 422）；/citizen 页 200。
- **notes**：诚实边界已写入 docstring：① 公民观测是低置信补充证据，不能替代专业巡航；报告偏差（选择性上报热点、漏报无塑料区）是系统性误差，本模块不建模 ② 贝叶斯未检出负似然需要"有巡查计划"前提，公民报告不满足，故只作检出正证据 ③ 模拟报告不代表真实公众行为。

### W13 · 粒子分类（多类别 windage）— done ✅
- 塑料类型（薄膜/碎片/颗粒）→ 不同 windage + 浮力参数，类别化概率场。验证：类别分离的解析场景。
- **evidence**：`flotsam_pipeline/particle_classes.py`（新模块）+ 7 个测试全过，407 passed（基线 400）。
  - 实现：`ParticleClass`（windage + eddy_diffusivity + fraction + note）；`DEFAULT_CLASSES` 四类代表参数（pellet 0.1% / film 0.5% / fragment 1% / macro 3% 风速，取文献范围代表值，显式声明为工程假设）；`validate_classes`（非负校验 + fraction 归一化不改输入）；`build_class_probability_field`（逐类用自己的 windage/扩散独立平流 → 类别场字典 + 按占比加权总场）；`class_centroids`（类别分离诊断）。
  - 解析验证：静水 + 恒定北风 10 m/s：① 两类（0.1% vs 3%）质心纬度分离 0.227°（解析预期 ~0.19°，量级一致）② 默认四类质心按 windage 严格升序 pellet<film<fragment<macro ③ 总场归一化 sum=1 且 class_weighted 标记 ④ 无风时仅扩散差异不崩溃。
- **notes**：诚实边界已写入 docstring：① 每类单一代表 windage 是"类别平均"近似（类内方差大，W3 集合扰动可后续叠加）② fraction 是输入假设（河流/渔业/海漂来源差异大，应由现场数据约束）③ 类别间不相互作用，颗粒类下沉-再悬浮未建模。

### W14 · ML 代理模型 — done ✅（N7 复活）
- 小型回归代理加速 what-if 终点查询。用**合成训练对**（内核 predict_endpoint 生成）复活，不依赖 W3 数据积累。
- **evidence**：`flotsam_pipeline/emulator.py`（6 项测试，485 passed）。HGBR 多输出回归，特征 = 起点 + 局部速度 + 局部速度梯度（剪切/辐合，携带沿途非均匀平流信息）+ 时长。A/B（合成剪切流场，400 训练/80 测试）：代理 0.54km vs 平凡基线 local_v×dt 3.12km（**+83%**），推理 ~0.3ms/点 vs 内核 ~31ms/点（**~100× 加速**）。诚实边界：代理学的是内核映射本身（加速 what-if），不引入新物理、不声称真实海洋技巧；限定训练 bbox 内；scikit-learn 为可选依赖（缺失时测试 skip）。

---

## Wave E — 长广时空尺度

### W15 · 多尺度嵌套 — done ✅
- 粗网格全球/区域 → 河口高分辨率嵌套接口（CMEMS GLORYS12 适配器 + 本地高分辨率模型接口预留）。验证：嵌套边界一致性。
- **evidence**：`flotsam_pipeline/nesting.py`（新模块）+ 7 个测试全过，414 passed（基线 407）。
  - 实现：单向嵌套融合 u_nested = w·u_fine + (1−w)·u_coarse_interp；`nesting_weight`（距 bbox 边界内侧距离的余弦缓坡：边界 w=0、内部 w=1、过渡带 ½(1−cos)）；`sample_coarse_on_grid`（粗场双线性插值到细网格，复用内核 sample_uv_bilinear，NaN 退回细场）；`build_nested_field`（逐时刻融合，输出细网格 xr.Dataset 可直接建 CurrentField2D）；`boundary_consistency_error`（边界 RMS 诊断）。transition_deg 默认 = 粗格距×2。
  - 验证：① 权重边界=0/内部=1/值域[0,1]/过渡带单调 ② 边界一致性 RMS < 1e-6（边界严格=粗场插值）③ 内部 w=1 格嵌套场==细场（atol 1e-9）④ 输出网格/时刻=细场 ⑤ 嵌套场可建 CurrentField2D 驱动 advect_2d 平流。
- **notes**：诚实边界已写入 docstring：① 单向嵌套（粗→细），细场不反馈粗场 ② 融合权重是几何的（距边界），动力学 sponge layer 是未来工作 ③ 本地高分辨率模型接口预留（build_nested_field 消费任意两个 CurrentField2D，不绑定数据源；真实 GLORYS12 拉取需账号，是未来工作）。

### W16 · 季节/季风预报模式 — done ✅
- 气候态强迫的月尺度释放情景 → 季节性漂移概率图（清漂规划产品）。验证：与历史浮标季节统计对比。
- **evidence**：`flotsam_pipeline/seasonal.py`（11 项测试，425 passed）。
  - `seasonal_factor`：一阶谐波季节相位（1 月中 +1 冬 / 7 月中 −1 夏，含 20 天季节滞后）；`seasonal_wind_u_v`：稳态气候风 + 季风带（25°N 钟形权重）冬夏反转扰动，签名与 ERA5/气候风函数一致可互换，t=None 严格退化为稳态。
  - `monthly_release_scenarios`：12 个月"月中释放"情景（build_probability_field 新增 start_unix 参数锚定月份，默认行为不变）；`aggregate_seasonal` → 四季/年度概率图 + 季节性指数（月间变异系数）+ 逐格峰值月；`season_hotspots` 按季布防候选点。
  - 验证：解析（谐波相位、冬夏风向反转、南半球季风趋零 <1e-3）；E2E（12 月情景各归一化、冬季质心严格位于夏季质心西南 ≈1.7° 分离、热点降序）；`validate_seasonal_with_drifters` 同模型独立种子自洽性 r>0.998（四季）。真实历史浮标对比为数据任务，接口已预留（诚实边界）。

### W17 · 长期归趋统计 — done ✅
- 跨月-年尺度的搁浅累积、跨盆地输运统计（依赖 W10、W15）。验证：质量账本闭合。
- **evidence**：`flotsam_pipeline/fate_stats.py`（8 项测试，433 passed）。
  - `run_long_term_fate`：大 dt（默认 6h）长步数积分 horizon_days 天，复用 W10 三态搁浅状态机 + 质量账本；记录真实释放位置（meta.origin_lon/lat）供输运矩阵作 origin 基准（第一个 save 步可能已平流走，不能当 origin）。
  - `monthly_beaching_accumulation`：搁浅累积曲线按月重采样（气候月 30 天）；`basin_transport_matrix`：origin→dest 粒子数矩阵（dest ∈ 盆地 ∪ outside ∪ exited），行和 == n_total 守恒。
  - 验证：150 天长期积分账本恒等式 violation==0；无再悬浮曲线单调不减；慢流（0.03 m/s）+ 释放经度展开 → 月度累积跨月渐进（0.12→0.52→0.93→1.0，首月 <1）；输运矩阵行和闭合、west 释放粒子到达 east 岸区、真实释放 origin 归因正确。盆地划分为几何 bbox（非动力学盆地，诚实边界）。

---

## Wave F — 全栈呈现与发布

### W18 · Console 升级 — done ✅
- 集合/不确定性图层、反向溯源视图、溯源归因面板。
- **evidence**：后端 + 前端 + 10 项测试（443 passed）。
  - **流场归档**：`hycom_currents.save_current_field_nc/load_current_field_nc`（currents.nc 往返逐位一致、陆地 NaN 掩码保持）；在线运行自动归档（run_pipeline [0a]），`currents.nc` 加入 LATEST_ARTIFACTS。
  - **集合归档**：`ensemble.save_ensemble_nc/load_ensemble_nc`（成员/均值/离散度往返逐位一致）；`--ensemble N≥2` opt-in 构建扰动物理集合并归档 ensemble.nc（默认 0 关闭，成本不变），`ensemble.nc` 加入 LATEST_ARTIFACTS；`GET /api/run/{key}/ensemble`（均值归一化 + 离散度非负；无产物 → 404）。
  - **反向溯源端点**：`POST /api/run/{key}/backtrack` — 用归档流场反向积分（backtrack_and_attribute）+ 清单源归因；参数校验（1-200 点、duration 6-120h、radius 1-500km、lat 越界）→ 422；无 currents.nc（旧版运行）→ 404。
  - **前端**：BACKTRACK 面板（点选观测点 → 反向积分 → 归因条形图 + 主导源 + 观测点/回溯终点连线图层）；ENSEMBLE SPREAD 图层开关（仅 --ensemble 运行显示，紫色虚线等值线 = 集合离散度）；切换运行自动清除。
  - 诚实边界：回溯无扩散项（不可逆，见 backtrack 模块边界）；集合仅覆盖参数不确定性（windage/扩散），不含流场/模式结构误差（见 ensemble 模块边界）。

### W19 · 一键部署 — done ✅
- docker-compose + 一条命令起 console（含样例数据，无需网络拉 HYCOM）。验证：干净环境冒烟。
- **evidence**：`Dockerfile` + `docker-compose.yml` + `.dockerignore` + `requirements-console.txt` + `flotsam_pipeline/sample_data.py`（4 项测试，447 passed）。
  - **合成样例流场**：`sample_data.build_sample_field/generate_sample_data` — 长江口区域 0.1° 合成场（S 形岸线 + 沿岸流 + 中尺度涡，陆地 NaN，<1MB），默认写 `simulation_output/sample_currents.nc`（不覆盖真实 ECCO）。
  - **离线强迫接入**：`load_current_field(source="ecco")` 支持 `FLOTSAM_ECCO_NC` 环境变量覆盖路径；控制台 `POST /api/pipeline-run` 在 `FLOTSAM_OFFLINE=1` 时自动追加 `--currents ecco --wind climate --no-stokes --no-river-dynamic`。
  - **冒烟验证**（本机干净路径，docker daemon 未运行故未做容器内构建）：`FLOTSAM_ECCO_NC=... python -m flotsam_pipeline.run_pipeline --region yangtze --currents ecco --wind climate --no-stokes --no-river-dynamic` 全流程闭环 1.0-1.4s（含 currents.nc 归档、--ensemble 4 成员）；live console 冒烟：/api/health、/api/runs、/api/run/{key}/ensemble（n_members=4, mean sum=1.0）、/api/run/{key}/backtrack（回溯 + 归因"长江口" dominant）、/ 首页全部 200。
  - 诚实边界：~~容器内 `docker compose up --build` 冒烟需 docker daemon（本机未运行，未验证）~~ → 已由 N6 补齐（容器内构建 + 离线闭环 + 端点冒烟全通过）；合成场为演示用，非真实环流（生产用 --currents hycom）。

### W20 · 开源发布准备 — done ✅
- README 定位文案（唯一闭环/可验证/低门槛三支柱）、wow demo 素材清单、PyPI 发布检查。
- **evidence**：README.md / README_zh.md 更新 + `docs/WOW_DEMO.md`（447 passed 保持）。
  - **三支柱定位**：README 顶部新增"Closed loop / Verifiable / Low barrier"定位段（唯一从漂移到拦截回收的开源闭环、每模块解析解验证 + 真实浮标评分、纯 NumPy + 一条命令部署）。
  - **能力表**：What's new 表补齐 Wave A-F 全部新能力（贝叶斯同化/EIG/概率评分、搁浅/季节/归趋、嵌套/类别/集合、反向溯源、Docker 部署）；仓库结构、测试章节（447 tests + 解析验证说明）、控制台特性（backtrack/ensemble 端点）同步更新；README_zh 同步（此前缺 agentic 管线整节）。
  - **Quickstart 方式 0**：一条命令 Docker 部署 + 无 Docker 本地离线等价命令（均已本机验证）。
  - **wow demo 清单**：docs/WOW_DEMO.md — 4 条演示路径（Docker 零网络 / 本地离线 / 真实数据 / 科学深度）+ 素材缺口（GIF/hero 图/release tag）+ 发布前检查表。
  - **PyPI 检查（诚实边界）**：`flotsam_pipeline` 是正规可导入包（__version__=0.2.0，相对导入，find_packages 可发现）；但当前 setup.cfg 打包的是上游 ADVECTOR 包，发布 flotsam 需新增独立打包元数据 + PyPI 名冲突检查 —— **未执行**，留待命名/发布策略确认（不伪造已发布状态）。

---

## Wave G — 超广域·超长时程（用户新方向 2026-08-22）

> 用户要求"更长更广的时空尺度的全面全栈方案"。Wave E 已分别交付季节风
> (W16) 与长期归趋 (W17)，但二者**未耦合**：长期积分只见稳态风，跨月
> 归趋从不经历季风反转；季节产品只到 30 天概率场，无搁浅/归趋。Wave G
> 把时间尺度推到"年"、空间尺度推到"跨盆地"，并逐层接入全栈。

### G1 · 季节化长期归趋预报（W16×W17 耦合）— `done` ✅
- **现状**：`run_long_term_fate` 的 `wind_uv_fn` 可传任意风函数，但 W17
  文档/测试/产品全部用稳态风；`seasonal_wind_u_v(lat, lon, t)` 是时变的
  却从未被长期归趋引擎消费。跨月积分看不到季风反转 = 系统性偏差。
- **方案**：新模块 `seasonal_fate.py`：
  1. `run_seasonal_long_term_fate(field, p0, start_time, horizon_days, ...)`
     — 用 `seasonal_wind_u_v` 作为 wind_uv_fn 驱动 `run_long_term_fate`，
     释放时刻锚定到指定月份（月中，与 W16 monthly_release_scenarios 同约定）；
  2. `monthly_release_fate_scenarios(...)` — 12 个月释放情景 × 长期归趋，
     返回 {month: FateStatistics}；
  3. `aggregate_seasonal_fate(...)` — 四季/年度搁浅份额 + 季节性搁浅指数
     （月间变异系数）+ 逐月搁浅曲线堆叠；
  4. `seasonal_beaching_map(...)` — 逐季搁浅热点图（把终态搁浅粒子位置网格化），
     回答"哪个季节哪段岸冲上的塑料最多"。
- **验证方案**：
  1. 退化性质：monsoon 幅度=0 → 与稳态风 run_long_term_fate bit-identical
     （同 seed 同粒子）；
  2. 解析方向性：强季风带内，冬季释放 vs 夏季释放的搁浅位置/份额应有
     可预测的方向差（冬向岸流搁浅更多 or 更少，由构造场决定）；
  3. 质量账本：季节化长期积分每步 violation==0（复用 W10 恒等式）；
  4. 月度情景：12 个月各归一/账本闭合，聚合份额和=1；
  5. 回归：全套 pytest 绿（基线 485，只增不减）。
- **evidence**（2026-08-22）：`flotsam_pipeline/seasonal_fate.py`（新模块）
  + 6 项测试全过，全套 **491 passed**（485 + 6）。
  - 退化性质：monsoon_u=monsoon_v=0 时季节化积分与稳态气候风积分
    lon/lat/state/搁浅曲线**逐位一致**（np.array_equal，非近似）。
  - 时变消费证明：纯风驱场（洋流=0）同粒子同参数，1 月释放终点经度
    < 起点（冬季风向西），7 月释放 > 起点（夏季风向东）——引擎确实在
    积分中消费 t 演化的风，而非固定初始时刻。
  - 解析方向性：东海岸 + 纯风驱 + p_beach=1，夏季（向岸风）搁浅份额
    > 0.5，冬季（离岸风）= 0.0，summer > winter 严格成立。
  - 守恒：季节化 120 天积分（含再悬浮 p_resuspend=0.1）每步 W10 恒等式
    violation == 0。
  - 月度情景 + 聚合：12 月情景各自守恒；聚合的月度值与情景终态逐位一致、
    季节均值 = 该季各月均值、年度均值/峰值月/季节性指数性质全过。
  - 搁浅热点图：bbox 覆盖全场时图内计数 == 终态搁浅总数（守恒）；
    夏季热点落在近岸列（argmax 在最后 4 列内），冬季计数 = 0。
- **notes**：诚实边界已写入模块 docstring：① 季节风是 W16 一阶谐波参数化，
  度量"季风参数对长期归宿的影响"，非真实海洋季节归趋预报 ② 海流稳态
  背景 ③ 搁浅常数假设（W10）④ 月中单点释放代表该月强迫。接口预留：
  任意 fn(lat, lon, t) -> (u, v) 可替换季风风（真实月尺度风场是数据工作）。

### G2 · 跨盆地季节输运矩阵（G1×N3 融合）— `done` ✅
- 把 G1 的逐月归趋与 W17 输运统计结合：origin × 季节 → 盆地 dest 的
  输运矩阵（"某河口塑料冬天去哪片海域, 夏天又去哪"）。
- **evidence**（2026-08-22）：`seasonal_fate.seasonal_basin_transport`
  （G1 模块扩展）+ 4 项测试全过，全套 **495 passed**（491 + 4）。
  - 实现：逐月调用已验证的 W17 `basin_transport_matrix`（守恒性直接继承，
    不守恒即抛错拒绝聚合）→ 按 SEASON_DEF 累加计数 → 行和归一化份额 +
    逐季主导 dest + 季节对比（四季份额极差）。
  - 解析方向性（纯风驱宽域，monsoon_u=12）：1 月净漂移向西 ~6.3°、
    7 月向东 ~10°（先数值核算再写断言）；冬季主导 dest = west 盆地、
    夏季 = east 盆地，严格翻转。
  - 守恒：每季每 origin 行和 == 1（12 月全情景 + 年度矩阵）；季节计数 ==
    对应月份 W17 矩阵计数之和（聚合不丢粒子）。
  - 季节对比：west/east 盆地四季份额极差均 > 0.3（冬夏去向显著不同）。
- **notes**：诚实边界已写入 meta：几何 bbox 盆地（动力学盆地见 N3，
  融合版留待后续）；一阶谐波季风参数化；月中锚定。

### G3 · 年尺度搁浅累积预报产品（G1 产品化）— `done` ✅
- 12 月情景 → 逐岸段年度搁浅通量（岸线污染风险产品）+ markdown 报告段
  + CLI demo。
- **evidence**（2026-08-22）：`seasonal_fate.coastal_beaching_flux` +
  `format_beaching_flux_markdown` + `_demo` CLI（G1 模块扩展）+ 5 项测试
  全过，全套 **500 passed**（495 + 5）。
  - 实现：逐情景终态搁浅粒子 → `_assign_basin`（复用 W17）分配到命名岸段
    bbox → 按季计数 → 年化（计数 × 12 / 覆盖月数，各月等代表）+ 峰值季。
  - 守恒验证：各岸段计数 + 段外 == 总搁浅粒子数（conserved=True，不丢粒子）。
  - 方向性：夏季向岸风岸段计数 > 0、冬季离岸 = 0、峰值季 = summer。
  - 年化标度：2 月情景 annual_flux == 计数 × 6（×12/2 精确）。
  - markdown：表头/岸段行/守恒行/诚实边界齐全（报告层可直接消费）。
  - CLI demo 端到端：12 月情景 → 季节输运主导 dest 翻转（冬 outside /
    春夏 nearshore）+ 岸段通量表（守恒: 是）+ 诚实边界打印。
- **notes**：诚实边界已写入 meta 与 markdown：几何岸段、年化等代表假设、
  一阶谐波季风、常数搁浅概率 — 产品是相对风险排序，非绝对通量预报。
  报告层（report.py）自动接入留待 G5 全栈呈现一并处理（避免半成品接线）。

### G4 · 集合化季节归趋（G1×W3 融合）— `done` ✅
- 季节归趋叠加参数扰动集合 → 搁浅份额的不确定性区间。
- **evidence**（2026-08-22）：`seasonal_fate.ensemble_seasonal_fate`
  （G1 模块扩展）+ 4 项测试全过，全套 **504 passed**（500 + 4）。
  - 实现：逐月 × 逐成员用 W3 `EnsembleConfig.member_params` 扰动
    windage/扩散 + 成员种子偏移，各跑一次季节化长期归趋 → 成员搁浅份额
    分布 → 中位数 + IQR 区间 + 季节/年度聚合 + spread_index（各月 IQR 均值）。
  - 退化性质：n_members=1 + 零扰动 → 与确定性 monthly_release_fate_scenarios
    逐位一致（成员 0 seed_offset=0，abs=1e-12）。
  - 区间有序：q25 ≤ median ≤ q75，且 median ∈ [min, max] 成员值；
    季节中位 = 该季月度中位均值；年度中位 = 全年月度中位均值。
  - 敏感性（先数值核算再断言）：纯风驱场 horizon=3d 搁浅阈值在
    windage≈0.021；base=0.015 的 ±50% 扰动成员落 0.019-0.022 跨越阈值
    → IQR=0.35 > 0、3 个不同成员值；零扰动 IQR=0 严格成立。
- **notes**：诚实边界已写入 meta：集合仅扰动 windage/扩散（参数不确定性），
  不含流场/模式结构误差；季节风为一阶谐波参数化。测试调参过程体现科学
  严谨性：首次断言失败（60d 时长搁浅饱和）→ 数值核算敏感窗口 → 定位
  阈值 → 重设场景，而非放宽断言。

### G5 · 控制台季节归趋视图（全栈呈现）— `done` ✅
- console 新增 SEASONAL FATE 面板：季节搁浅份额条形图 + 岸段年度通量 +
  诚实边界。
- **evidence**（2026-08-22）：后端 `GET /api/run/{key}/seasonal-fate`
  （web_console/app.py）+ 前端面板（index.html + console.js
  describeSeasonalFate/runSeasonalFate/renderSeasonalFate）+ 4 项 pytest
  + 21 项 node 断言，全套 **508 passed**（504 + 4），node 前端逻辑测试
  全过（116 → 137 项断言）。
  - 后端：镜像 backtrack 端点模式 — 从归档 currents.nc + run_manifest.json
    按需计算（不写文件，4 情景 × 30 天 ~0.5s）；岸段 = 区域 bbox 按纬度
    中线自动南北划分；每源粒子上限 150 限速；months/horizon_days 参数
    校验（越界 422）；无 currents.nc/manifest → 404。
  - 前端：describeSeasonalFate 纯函数（vm 可测）整理载荷 → 四季份额条形
    + 年度均值/季节性指数/峰值月 + 岸段通量 + 守恒标记 + 诚实边界；
    按钮触发（同 backtrack，按需计算不自动拉取）；份额越界 clamp [0,100]。
  - live 冒烟（真实归档 yangtze 运行）：200 + 物理合理（冬季季风沿岸
    向南输运，south 段通量 852 主导，north 18，守恒 true）；旧运行 404；
    非法参数 422；首页含面板（3 处标记）。
- **notes**：诚实边界经端点 meta 透传到前端面板（一阶谐波季风 + 稳态流 +
  常数搁浅 = 相对风险排序，非绝对通量预报）。**Wave G 全部完成（G1-G5）**。

---

## Wave H — 动力学 × 季节融合（循环自动选取 2026-08-22）

> Wave G 完成后，G2 诚实边界明确标注"几何 bbox 盆地，动力学盆地见 N3，
> 融合版留待后续"。Wave H 把 N3 拉格朗日动力学盆地与 G1 季节风融合，
> 让"这片海域的水/塑料最终去哪"的动力学划分也带上季节维度。

### H1 · 季节化动力学归趋图（G1×N3 融合）— `done` ✅
- **现状**：N3 `build_fate_map` 把 start_time 硬编码为 `field.time[0]`，
  归趋图无季节维度；G1 季节风是时变的却从未驱动逐格归趋图。
- **方案**：
  1. `build_fate_map` 增加 `start_unix` 参数（默认 None = field.time[0]，
     向后兼容，既有 6 项测试不变）；
  2. `seasonal_fate.seasonal_fate_maps(field, bbox, year, months, ...)` —
     对指定月份各做一次"月中锚定"动力学归趋图（季节风驱动），返回
     {month: FateMap}；
  3. `seasonal_fate_map_diff(...)` — 冬夏归趋图差异诊断（逐格盆地标签
     翻转计数 + 翻转份额），回答"哪些海域的归趋随季节改变"。
- **evidence**（2026-08-22）：`dynamic_basins.build_fate_map` start_unix
  参数 + `seasonal_fate.seasonal_fate_maps` / `seasonal_fate_map_diff`
  + 4 项测试全过，全套 **512 passed**（508 + 4），N3 既有 6 项回归全绿。
  - 向后兼容：start_unix=None 与显式 field.time[0] 逐位一致
    （basin_id + end_lon array_equal）。
  - 退化性质：零季风 → 1 月与 7 月归趋图逐位一致（季节风无差异）。
  - 解析方向性（先数值核算再断言）：东海岸纯风驱场，冬季离岸风 →
    近岸全 FLOATING（0 搁浅）；夏季向岸风 → 171/187 格 BEACHED；
    翻转份额 0.914 > 0.5，翻转方向全为 FLOATING→BEACHED {(0,1): 171}，
    翻转格数 == 夏季搁浅格数（翻转的正是夏季搁浅的格）。
  - 校验：缺月份 / 形状不一致 → ValueError。
- **notes**：诚实边界已写入 meta：每单元单示踪粒子（同 N3，无扩散/集合）、
  搁浅常数假设（W10）、一阶谐波季风参数化（同 G1）、海流稳态背景。

### H2 · 季节动力学输运矩阵（H1×G2 融合）— `done` ✅
- 用 H1 的季节归趋图盆地标签作为 dest 分类，喂给 G2 季节输运聚合 →
  origin × 季节 → 动力学盆地 dest 矩阵（G2 几何版的动力学升级）。
- **evidence**（2026-08-22）：`dynamic_basins.basin_labels_at`（最近邻查询
  helper，N3 `basin_transport_from_fate_map` 重构复用，6 项回归全绿）+
  `seasonal_fate.seasonal_dynamic_transport` + 4 项测试全过，全套
  **516 passed**（512 + 4）。
  - 实现：逐情景粒子**终点位置**在归趋图上最近邻查询取拉格朗日归趋标签
    作 dest（出界粒子直接 exited；陆地/无效单元 → unassigned）→ 按季聚合
    份额 + 主导 dest + 季节对比。比 G1 终态搁浅份额多一层"最终去向"信息
    （仍漂浮的粒子按归趋图给出的最终归趋分类）。
  - 方向性（先数值核算再断言）：东海岸纯风驱，冬季离岸 → dest=floating
    份额 1.0；夏季向岸搁浅 → dest=beached 份额 1.0；主导 dest 严格翻转；
    beached/floating 季节对比度均 = 1.0。
  - 守恒：每季各 dest 份额之和 == 1（含 unassigned）；每季计数之和 ==
    该季情景粒子总数。
  - 修复：无情景月份的季节跳过（与 G2 一致），避免全 0 行破坏行和断言。
  - helper 一致性：basin_labels_at 与 N3 原函数对同点查询结果一致（重构
    不回归），陆地 → -1。
- **notes**：诚实边界已写入 meta：dest 取终点最近邻归趋图标签；归趋图
  三态无亚盆地空间聚类（同 N3）；一阶谐波季风；常数搁浅概率。**Wave H
  全部完成（H1-H2）**。

---

## Wave I — 亚盆地空间聚类（循环自动选取 2026-08-22）

> Wave H 完成后，N3 诚实边界明确标注"三态不做亚盆地空间聚类（如把
> FLOATING 再按终点位置分亚盆地）——那是后续工作"。Wave I 把归趋图的
> FLOATING 态进一步按**示踪粒子终点位置**聚类成亚盆地（汇聚区），让
> "漂浮塑料最终去哪"从三态细化到"哪几个汇聚带"，推进更广空间尺度。

### I1 · 归趋图亚盆地聚类（FLOATING 终点 k-means）— `done` ✅
- **现状**：N3 归趋图 FLOATING 态只说"仍在漂浮"，不说"漂到哪片汇聚区"。
  真实海洋漂浮塑料会汇聚到少数环流中心/辐聚带，亚盆地聚类刻画这一结构。
- **方案**：`dynamic_basins.cluster_floating_subbasins(fate_map, n_clusters, seed)`：
  1. 提取 FLOATING 单元的示踪粒子终点 (end_lon/end_lat)；
  2. 纯 numpy 确定性 k-means（局部切平面 km 坐标，k-means++ 初始化 +
     固定迭代，无 sklearn 依赖）聚类终点；
  3. 每个 FLOATING 单元分到其终点所属亚盆地；非 FLOATING/陆地 → -1；
  4. 返回亚盆地标签图 + 汇聚中心 (centroid) + 各亚盆地单元数/份额。
- **evidence**（2026-08-22）：`dynamic_basins.cluster_floating_subbasins`
  + 5 项测试全过，全套 **521 passed**（516 + 5），N3 既有 6 项回归全绿。
  - 实现：纯 numpy k-means — k-means++ 初始化（固定 seed 可复现）+ Lloyd
    迭代（提前收敛退出）；局部切平面 km 坐标（参考纬度 = 终点纬度中值）；
    空簇保持原中心（不重采样，保持确定性）；k 自动截断到 ≤ 点数。
  - 退化：n_clusters=1 → 所有 FLOATING 单元同一亚盆地（标签 0），
    非 FLOATING → -1，份额 = 1.0。
  - 解析可分：零流场（终点=网格）k=2 沿更宽经向分裂 — 每列同标签（无
    跨簇混分）、标签随列只切换一次、两簇中心分别落在 1/4 与 3/4 经度
    附近（abs=0.4 内）。
  - 确定性：同 seed 两次聚类 subbasin_id + centroids 逐位一致。
  - 结构：混合三态场下每 FLOATING 单元恰一个标签 ∈[0,k)、非 FLOATING → -1、
    counts 总和 = FLOATING 单元数、份额和 = 1；n_clusters=0 → ValueError。
- **notes**：诚实边界已写入 meta：k-means 是几何聚类（非动力学盆地边界，
  不保证输运屏障）；簇数是输入假设；每单元单示踪粒子（同 N3）；局部切
  平面近似（区域尺度有效）。

### I2 · 亚盆地季节对比（I1×H1 融合）— `done` ✅
- 对 H1 的逐月季节归趋图各做亚盆地聚类 → 季节间汇聚区位置/份额漂移
  （"冬天塑料汇到 A 带, 夏天汇到 B 带"）。
- **evidence**（2026-08-22）：`seasonal_fate.seasonal_subbasin_comparison`
  + 4 项测试全过，全套 **525 passed**（521 + 4）。
  - 实现：逐月 `cluster_floating_subbasins`（同 seed 可复现）+ 逐月
    FLOATING 终点均值（整体漂移稳健指标）+ 跨月簇**最近邻贪心配対**
    （确定性，k-means 标签跨月任意故需配対）→ 配对质心平均位移 km。
  - 方向性（先数值核算再断言）：纯风驱场，夏季向岸东风 → FLOATING 终点
    均值经度 7 月（~122.6°）> 1 月（~121.1°）东移；配对质心位移 > 50 km
    （核算 ~140 km）。
  - 退化：零季风 → 各月终点均值逐位一致（abs=1e-9）、质心位移 ≈ 0。
  - 确定性：同 seed 两次 per_month subbasin_id + 位移逐位一致。
  - 边界：某月全搁浅（无 FLOATING）→ 该月终点均值 NaN、位移 NaN（不崩溃）。
- **notes**：诚实边界已写入 meta：k-means 几何聚类（非动力学边界）；
  跨月簇配対是最近邻贪心（非全局最优匹配）；单示踪粒子；一阶谐波季风。
  **Wave I 全部完成（I1-I2）**。

---

## Wave J — 年际变率·多年归趋（循环自动选取 2026-08-22）

> Wave G/H/I 覆盖了季节时间尺度与空间细化，但时间尺度仍限于**单年
> 气候态**（季节风是纯年谐波，year 只用于定时刻）。真实海洋塑料归宿
> 受 ENSO 类低频气候变率影响，逐年不同。Wave J 把时间尺度推到年际/
> 多年：在季节风上叠加确定性年际调制，产出多年归趋气候态与年际变率。

### J1 · 年际调制风 + 多年季节归趋（G1×年际变率）— `done` ✅
- **现状**：`seasonal_wind_u_v` 是纯年谐波，任何年份同月同风；多年模拟
  只是重复同一年，无年际变率。
- **方案**：
  1. `seasonal_fate.interannual_amplitude(year_index, seed)` — 确定性
     伪随机年际指数 a(y) ∈ [−1, 1]（default_rng(seed) 序列第 y 项）；
  2. `seasonal_fate.interannual_wind_u_v(lat, lon, t, year_index, eps, ...)`
     — 在 seasonal_wind_u_v 上把季风幅度乘以 (1 + eps·a(y))；eps=0 严格
     退化为 seasonal_wind_u_v；eps ∈ [0, 1) 保证幅度非负（不反相）；
  3. `seasonal_fate.multiyear_seasonal_fate(field, sources, start_year,
     n_years, months, eps, ...)` — 逐年 × 逐月季节化长期归趋 →
     {year: {month: FateStatistics}} + 聚合（逐年搁浅份额、年际变异系数、
     极端年）。
- **验证方案**：
  1. 退化：eps=0 → 与 G1 monthly_release_fate_scenarios 逐位一致（同 seed
     同粒子，seasonal_factor 纯年内谐波跨年相同）；
  2. 年际变率：eps>0 多年 → 逐年年度搁浅份额不同（std > 0）；
  3. 方向性（先数值核算）：构造向岸风敏感场景，强调制年搁浅更多；
  4. 确定性：同 seed 两次逐年结果逐位一致；
  5. 守恒：逐年逐月账本 violation==0；
  6. 回归：全套 pytest 绿（基线 525，只增不减）。
- **诚实边界**（预写）：年际调制是**确定性伪随机参数化**（代理 ENSO 类
  低频变率的幅度起伏），不是真实 ENSO 指数/再分析；季节风仍为一阶谐波；
  海流稳态；搁浅常数假设。真实年际风场（ERA5 逐年月平均）接入是数据工作。
- **实现偏差（诚实记录）**：
  - 未单独实现 `interannual_wind_u_v` 函数：年际调制直接在
    `multiyear_seasonal_fate` 内逐年缩放 `monsoon_u/monsoon_v` 后复用
    `seasonal_wind_u_v`，等价且避免重复风函数（缩放因子 1+eps·a ∈ (0,2]）。
  - 退化测试只用 **1 月**：`seasonal_factor` 按 dayofyear，闰年 2/29 后
    doy 比平年多 1 天，7 月相位差 ~1/365 周期，破坏逐位一致（1-2 月不受
    影响）。已写入模块诚实边界。
  - 变率测试初版（7 月释放、p_beach=1.0）全饱和（annual 全 1.0，std=0）：
    夏季风向岸 + 气候风东向本底 2.2 m/s，任何年际缩放都 30 天内全搁浅。
    按 G4 纪律**重设计场景而非放宽断言**：改 1 月释放（冬季风西向对抗
    气候风：强年净离岸不搁浅、弱年净向岸大量搁浅），数值预验证
    annual=[0, 0, 0.975, 1.0]，std=0.49。
- **Evidence**（2026-08-22）：
  - `TestInterannualSeasonalFate` 6 项全绿：指数性质（值域/确定性/前缀
    一致）、eps=0 退化逐位一致（abs=1e-12）、年际变率 + **方向性负相关**
    （corr(amps, annual) < −0.8，实测强负相关：强冬季风年离岸多搁浅少）、
    同 seed 逐位一致、逐年逐月守恒 violation==0、eps=1.5 → ValueError。
  - 全量回归 **531 passed**（525 + 6，基线只增不减）。
  - 数值证据：4 年 1 月情景 annual=[0, 0, 0.975, 1.0]，amps=
    [0.27, −0.46, −0.92, −0.97]，极端年 max=2003/min=2000，逐年守恒 True。

### J2 · 多年归趋气候态产品（J1 产品化）— `done` ✅
- 多年逐年搁浅份额 → 多年均值/分位区间（"气候态归趋 + 年际不确定性"）
  + markdown 报告段。验证：多年均值收敛性（年数增加均值稳定）、分位
  区间包含各年值。
- **实现**：`seasonal_fate.multiyear_fate_climatology(my, quantiles)` —
  气候态均值 ± SEM（ddof=0 与 J1 CV 口径一致）+ np.quantile 分位区间 +
  逐月气候态（多年均值/min/max）+ 极端年；`format_multiyear_climatology_
  markdown` 渲染报告段（含诚实边界行）。
- **Evidence**（2026-08-22）：`TestMultiyearFateClimatology` 6 项全绿：
  均值/SEM 与 numpy 公式逐位一致（abs=1e-12）；分位数与 np.quantile 逐位
  一致且 (0,1) 区间包含全部年值；逐月气候态与逐年情景逐位一致；**前缀
  一致**（6 年运行前 3 年 == 3 年运行，均值更新幅度 ≤ 后 3 年值域）；
  markdown 含年数/逐年行/诚实边界；非法分位数 → ValueError。全量回归
  **537 passed**（531 + 6）。
- **诚实边界**：分位区间采样的是伪随机年际调制参数化，不是真实海洋年际
  概率分布；"收敛"指均值对样本长度的稳定性（前缀一致保证延长模拟不改
  变已有年份），不是对真实气候总体的统计收敛。

---

## Wave K — 多年空间气候态 + 全栈接入（循环自动选取 2026-08-22）

> J1/J2 的气候态是**标量**（逐年搁浅份额），空间维度未与年际融合；
> 多年产品也未接入控制台。Wave K 把年际气候态推到**逐格空间产品**
> 并打通全栈：K1 多年搁浅热点气候态图（逐格多年均值/分位/峰值年），
> K2 控制台端点 + 前端面板（多年归趋全栈闭环）。

### K1 · 多年搁浅热点气候态图（J1 × 空间网格化）— `done` ✅
- **现状**：`seasonal_beaching_map` 只做单年逐季热点计数；多年模拟的
  空间归宿从未被逐格聚合，"哪段岸在多年气候态下风险最高、年际摆动
  多大"无产品回答。
- **方案**：`seasonal_fate.multiyear_beaching_climatology_map(my, bbox,
  grid_res_deg)` — 对 J1 输出的每个 (year, month) 情景把终态搁浅粒子
  网格化（复用 seasonal_beaching_map 的 _grid_edges/histogram2d 约定），
  逐年求和得 annual_map[year]，再逐格跨多年统计：
  - `mean_map`：逐格多年平均搁浅计数（气候态热点图）
  - `q_low/q_high`：逐格分位区间（年际不确定性空间化）
  - `peak_year_map`：逐格计数最高的年份（哪年这片岸最严重）
  - `cv_map`：逐格年际变异系数（mean>0 处 std/mean，否则 0）
  - 守恒：逐格 mean_map 总和 × n_years == 各年 annual_map 总和之和
    （bbox 内计数守恒）。
- **验证方案**：
  1. 守恒：bbox 内逐格计数总和 == 各年 bbox 内搁浅粒子数之和（逐位）；
  2. 退化：n_years=1 → mean_map == 该年 annual_map，q_low == q_high；
  3. 逐格统计与 numpy 公式逐位一致（mean/quantile/peak_year/cv）；
  4. 方向性（先数值核算）：强冬季风年离岸 → 近岸格计数低；弱年高；
     逐格 cv 在近岸格 > 0；
  5. 回归：全套 pytest 绿（基线 537，只增不减）。
- **诚实边界**（预写）：bbox 外搁浅粒子不计入（同 seasonal_beaching_map）；
  逐格分位采样的是伪随机年际调制参数化；网格计数是粒子数不是质量。
- **Evidence**（2026-08-22）：`TestMultiyearBeachingClimatologyMap` 5 项
  全绿。守恒：逐格总和与独立核算（不经网格化）的逐年 bbox 内搁浅数逐位
  相等；n_years=1 退化 mean==q_low==q_high、cv==0；逐格 mean/quantile/
  peak/cv 与 numpy 公式逐位一致（atol=1e-12，平手取最早年、全零格 None）；
  方向性数值预验证：1 月释放 4 年，强冬季风年（amp=0.27/−0.46）搁浅 0、
  弱年（amp=−0.92/−0.97）近岸全搁浅（59/60），故近岸格峰值年 ∈ {2002,
  2003}、cv>0，远海格（lon<121）全零；grid_res=0 → ValueError。全量回归
  **542 passed**（537 + 5）。

### K2 · 控制台多年归趋端点 + 前端面板（全栈接入）— `done` ✅
- `GET /api/run/{key}/multiyear-fate`：读归档 currents.nc + run_manifest，
  按需计算多年季节归趋 + 气候态（n_years/eps 参数校验 422，缺 currents
  404，粒子数上限防超时）；前端 MULTIYEAR FATE 面板 + describeMultiyearFate
  纯函数 + test_console_logic.mjs 数值断言。
- 验证：curl 真实归档 run JSON 检查 + mjs 断言全绿 + pytest 端点测试。
- **Evidence**（2026-08-22）：
  - `TestConsoleMultiyearFateEndpoint` 4 项全绿：200 载荷齐全（气候态均值/
    SEM/CV/分位键 "0.05|0.50|0.95"/逐年值/诚实边界含 pseudo-random）；
    缺 currents.nc → 404；n_years=0/200、eps=1.5/−0.1、months=abc、
    horizon_days=3 → 422；eps=0 退化 → interannual_cv≈0 且逐年值一致。
  - 前端：describeMultiyearFate 纯函数 + MULTIYEAR FATE 面板（逐年条形 +
    气候态摘要 + 分位行 + 极端年 + 诚实边界）；mjs 断言 137→**156 全绿**
    （+19：null/缺字段、均值/SEM/CV/区间格式、逐年行排序与百分比、分位行、
    极端年透传、条形 clamp、缺 interval/极端年占位）。
  - 真实归档冒烟（yangtze_20260822T063256Z，curl）：200 + 结构完整；
    该参数下 1 月全搁浅/7 月零搁浅（双极饱和）→ 年均值 0.5 逐年相同、
    cv=0，是诚实的物理结果（年际调制不改变饱和端点；合成敏感场景的
    变率已由 K1/J1 测试证明）；422/404 路径实测通过。
  - 全量回归 **546 passed**（542 + 4）。
- **诚实边界**：端点年际变率同 J1（伪随机季风振幅调制，非真实 ENSO）；
  每源粒子上限 100、n_years ≤ 50 防按需计算超时。

---

## Wave L — 多年岸段通量气候态（循环自动选取 2026-08-22）

> K1 把年际气候态空间化到逐格热点图，但**岸段通量**（G3
> coastal_beaching_flux 的运营口径：哪段岸每年冲上多少）还没有年际
> 版本。Wave L 把 G3 岸段通量推到多年：逐年岸段通量 → 多年均值/
> 分位区间/峰值年 + markdown 报表，直接服务"多年尺度清漂岸段优先级"。

### L1 · 多年岸段搁浅通量气候态（G3 × J1 年际）— `done` ✅
- **现状**：`coastal_beaching_flux` 只吃单年逐月情景；多年模拟的岸段
  通量从未被逐年聚合，"哪段岸多年平均通量最高、年际摆动多大、最坏
  年份是哪年"无产品回答。
- **方案**：`seasonal_fate.multiyear_coastal_flux_climatology(my,
  segments)` — 对 J1 输出逐年调用 coastal_beaching_flux 得
  annual_flux[year][seg]（粒/年，已年化），再逐岸段跨多年统计：
  - `mean_flux[seg]`：多年平均年化通量（岸段优先级排序）
  - `q_low/q_high[seg]`：年际分位区间
  - `peak_year[seg]`：该段通量最高的年份
  - `cv[seg]`：年际变异系数（mean>0 处 std/mean）
  - 守恒：逐年 flux["conserved"] 全 True；多年均值总和 × n_years ==
    各年段内计数总和（段内计数守恒）。
- **验证方案**：
  1. 守恒：逐年 conserved True + 段内计数跨年和与均值自洽；
  2. 退化：n_years=1 → mean_flux == 该年 annual_flux，q_low == q_high；
  3. 逐段统计与 numpy 公式逐位一致（mean/quantile/peak/cv）；
  4. 方向性（先数值核算）：1 月释放弱季风年向岸 → 近岸段通量高、
     强季风年低 → cv>0 且峰值年为弱年；
  5. 回归：全套 pytest 绿（基线 546，只增不减）。
- **诚实边界**（预写）：年化沿用 G3 约定（各月等代表 ×12/月数）；
  段为几何 bbox；年际采样为伪随机调制参数化；计数为粒子数非质量。
- **Evidence**（2026-08-22）：`TestMultiyearCoastalFluxClimatology` 5 项
  全绿。守恒：逐年 coastal_beaching_flux conserved True，均值与独立核算
  逐位一致（abs=1e-9）；n_years=1 退化 mean==q_low==q_high、cv==0；逐段
  quantile/peak/cv 与 numpy 逐位一致；方向性数值预验证：1 月释放 4 年，
  强冬季风年（amp=0.27/−0.46）两段通量 0、弱年（amp=−0.92/−0.97）通量
  300/492（north）与 408/228（south）粒/年 → 峰值年 ∈ {2002, 2003}、
  cv>0；markdown 报表含岸段行/峰值年/诚实边界。全量回归 **551 passed**
  （546 + 5）。

---

## Wave M — 跨盆地输运年际气候态（循环自动选取 2026-08-22）

> K1/L1 把年际气候态空间化到热点图与岸段通量，但**跨盆地输运**
> （G2 seasonal_basin_transport：塑料最终去哪片海域）还没有年际版本。
> Wave M 把 G2 输运份额推到多年：逐年输运矩阵 → 多年均值/分位/
> 峰值年 + 主导去向稳定性诊断。

### M1 · 跨盆地输运年际气候态（G2 × J1 年际）— `done` ✅
- **现状**：`seasonal_basin_transport` 只吃单年逐月情景；多年模拟的
  输运份额从未被逐年聚合，"塑料去某盆地的份额年际摆动多大、最坏年
  是哪年、主导去向是否稳定"无产品回答。
- **方案**：`seasonal_fate.multiyear_basin_transport_climatology(my,
  basins)` — 对 J1 输出逐年调用 seasonal_basin_transport 得
  annual_matrix[year][(origin,dest)]（份额），再逐 (origin,dest) 跨多年
  统计：mean/q_low/q_high/peak_year/cv + 主导去向稳定性
  （各年主导 dest 的众数与一致率）。
- **验证方案**：
  1. 守恒：逐年输运矩阵行和守恒（seasonal_basin_transport 内部已校验，
     不守恒抛错）；均值份额 ∈ [0,1]；
  2. 退化：n_years=1 → mean == 该年 annual_matrix，q_low == q_high；
  3. 逐对统计与 numpy 公式逐位一致（mean/quantile/peak/cv）；
  4. 方向性（先数值核算）：1 月释放弱季风年向岸 → nearshore 份额高、
     强季风年 offshore 份额高 → 份额年际摆动 cv>0；
  5. 回归：全套 pytest 绿（基线 551，只增不减）。
- **诚实边界**（预写）：盆地为几何 bbox（同 G2）；年际采样为伪随机
  调制参数化；份额按行和归一，年际均值是份额的算术平均（非重归一）。
- **Evidence**（2026-08-22）：`TestMultiyearBasinTransportClimatology` 5 项
  全绿。逐年矩阵与独立核算逐位一致（abs=1e-12）、均值份额 ∈ [0,1]；
  n_years=1 退化 mean==q_low==q_high、cv==0；逐对 mean/quantile/peak/cv
  与 numpy 逐位一致；方向性数值预验证：1 月释放 4 年，强冬季风年
  offshore→offshore=1.0、弱年 offshore→nearshore=1.0 → 该对 cv>0、峰值年
  ∈ {2002,2003}，主导去向一致率 0.5（2/4 年翻转）；eps=0 退化一致率 1.0
  （无年际 → 去向稳定）。全量回归 **556 passed**（551 + 5）。

---

## Wave N — 多年集合预报·方差分解（循环自动选取 2026-08-22）

> G4 给了**单年**搁浅份额的参数不确定性区间（成员扰动），J1/J2 给了
> **多年**年际变率（伪随机季风调制），但二者从未合并：多年归趋的总
> 不确定性里，**年际变率**与**参数不确定性**各占多少？Wave N 把 G4
> 集合套进 J1 年际，产出多年集合预报 + 方差分解（年际 vs 参数）。

### N1 · 多年集合预报 + 年际/参数方差分解（G4 × J1）— `done` ✅
- **现状**：`ensemble_seasonal_fate` 只吃单年；`multiyear_seasonal_fate`
  无成员扰动。多年归趋的总不确定性无法拆成"年际变率"与"参数不确定性"
  两个来源，运营无法判断"该担心哪一年"还是"该担心参数没标定好"。
- **方案**：`seasonal_fate.ensemble_multiyear_fate(field, sources,
  start_year, n_years, months, eps, cfg, ...)` — 对每个集合成员 i 跑一次
  完整 J1 多年归趋（成员 windage/扩散扰动 + 成员种子偏移），得
  member → {year: 年度搁浅份额}。聚合：
  - `annual_median[year]`：成员中位年度份额
  - `annual_q[year]`：成员分位区间（参数不确定性）
  - `interannual_var`：年际变率（成员中位的逐年方差）
  - `param_var`：参数不确定性（各年成员方差的均值）
  - `variance_ratio`：interannual_var / (interannual_var + param_var)
    ∈ [0,1]，>0.5 = 年际主导，<0.5 = 参数主导。
- **验证方案**：
  1. 退化：n_members=1 零扰动 → 成员年度份额与确定性 multiyear_seasonal_fate
     逐位一致（成员 0 seed_offset=0）；
  2. 方差分解性质：interannual_var, param_var ≥ 0；ratio ∈ [0,1]；
  3. 方向性（先数值核算）：eps 大 + 零参数扰动 → ratio→1（年际主导）；
     eps=0 + 大参数扰动 → ratio→0（参数主导）；
  4. 确定性：同 seed 两次逐位一致；
  5. 回归：全套 pytest 绿（基线 556，只增不减）。
- **诚实边界**（预写）：成员只扰动 windage/扩散（参数不确定性），不含
  流场/模型结构误差；年际为伪随机调制；方差分解是描述性（样本方差），
  不是统计推断。
- **实现偏差（诚实记录）**：
  - 方向性 A 初版断言 param_var==0 失败（实测 1.5e-5）：成员种子偏移
    （seed + i×7919）即使零参数扰动也扰动搁浅掷骰的 Monte Carlo 噪声。
    这是集合设计的固有性质（G4 同款成员种子机制），非 bug。严格
    param_var==0 只在 n_members=1 退化时成立（该测试保持 abs=1e-12）；
    方向性 A 改为断言 param_var < 1e-3 且 ratio > 0.9（噪声 ≪ 年际方差
    ~0.25，数值核算支持）。
  - 方向性 B 场景设计（G4 纪律重设计而非放宽）：7 月释放 + 东向背景流
    0.03 + 短时长 4d + windage 0.015±50% 跨搁浅阈值（数值核算成员
    [0, 0.817, 0.467, 0.583]，std=0.29）；start_year=2001（非闰年，7 月
    doy 跨年一致）保证 eps=0 时 interannual_var 严格 0。
- **Evidence**（2026-08-22）：`TestEnsembleMultiyearFate` 5 项全绿：
  单成员退化与确定性 J1 逐位一致（abs=1e-12）+ param_var==0；方差分量
  ≥0、ratio ∈ [0,1]；方向性 A ratio>0.9（年际主导，param 噪声 <1e-3）；
  方向性 B interannual_var==0（abs=1e-12）+ param_var>0 + ratio<0.1
  （参数主导）；同 seed 逐位一致。全量回归 **561 passed**（556 + 5）。

---

## Wave O — 多年集合方差分解控制台接入（循环自动选取 2026-08-22）

> N1 产出了年际/参数方差分解，但只在库层。Wave O 把它接入控制台：
> 端点返回 variance_ratio + 逐年成员中位/区间，前端面板展示"该担心
> 哪一年 vs 该担心参数"，完成多年集合的全栈闭环。

### O1 · 多年集合方差分解端点 + 前端面板（N1 全栈）— `done` ✅
- **现状**：`ensemble_multiyear_fate` 只在库层；控制台无年际/参数
  方差分解视图，运营看不到"不确定性主要来自哪"。
- **方案**：
  1. `GET /api/run/{key}/multiyear-ensemble`：读归档 currents.nc +
     manifest，按需计算 ensemble_multiyear_fate（n_years/eps/n_members/
     months/horizon 校验 422，缺 currents 404，每源粒子上限防超时）。
     返回 annual_median/annual_q/interannual_var/param_var/variance_ratio。
  2. 前端 MULTIYEAR ENSEMBLE 面板 + describeMultiyearEnsemble 纯函数 +
     mjs 数值断言（variance_ratio 格式化、主导来源标签）。
- **验证方案**：
  1. 端点 200 载荷齐全（variance_ratio ∈ [0,1]、诚实边界）；
  2. 缺 currents 404；非法参数 422；
  3. mjs 断言全绿（describeMultiyearEnsemble 数值）；
  4. 回归：全套 pytest 绿（基线 561，只增不减）。
- **诚实边界**（预写）：同 N1（成员只扰动 windage/扩散；年际伪随机；
  方差分解描述性）。
- **Evidence**（2026-08-22）：`TestConsoleMultiyearEnsembleEndpoint` 3 项
  全绿：200 载荷齐全（variance_ratio ∈ [0,1]、annual_q 0.25≤0.75、
  dominant_source ∈ {interannual, parameter, none}、诚实边界含
  "parameter uncertainty"）；缺 currents 404；n_years=0/eps=1.5/
  n_members=0/100/months=abc/horizon=3 → 422。前端 describeMultiyearEnsemble
  + MULTIYEAR ENSEMBLE 面板（方差分解条 + 主导来源标签 + 逐年中位/IQR）；
  mjs 断言 156→**173 全绿**（+17：null/缺字段、ratio 格式/条宽、三种主导
  标签、方差格式、逐年行/IQR、缺分位占位、诚实边界透传）。全量回归
  **564 passed**（561 + 3）。

---

## Wave P — 年代际趋势·十年际归趋（循环自动选取 2026-08-23）

> Wave J-O 的年际变率是**零均值伪随机**（无长期趋势）。真实气候变化
> 下季风/环流可能有**长期趋势**（如季风增强/减弱）。Wave P 在年际调制
> 之上叠加线性趋势项，把时间尺度推到年代际/十年际，产出"归趋随年代的
> 漂移斜率"。

### P1 · 年代际趋势归趋（J1 × 线性趋势）— `done` ✅
- **现状**：`multiyear_seasonal_fate` 的年际指数 a(y) 零均值，多年平均
  无漂移；无法回答"若季风逐年增强/减弱，搁浅归趋往哪个方向漂、漂多快"。
- **方案**：`seasonal_fate.trend_multiyear_fate(field, sources, start_year,
  n_years, months, eps, trend, ...)` — 在 J1 缩放因子上叠加线性趋势：
  scale(y) = 1 + eps·a(y) + trend·(y − start_year)。trend=0 严格退化为
  multiyear_seasonal_fate。返回 J1 同构 dict + `trend_slope`（逐年搁浅
  份额对年份的最小二乘斜率）。
- **验证方案**：
  1. 退化：trend=0 → 与 multiyear_seasonal_fate 逐年逐位一致；
  2. 方向性（先数值核算）：夏季向岸敏感场景 + trend>0（季风逐年增强）→
     搁浅份额随年上升，trend_slope > 0；trend=0 → slope≈0；
  3. 确定性：同 seed 两次逐位一致；
  4. 守恒：逐年逐月账本 violation==0；
  5. 回归：全套 pytest 绿（基线 564，只增不减）。
- **诚实边界**（预写）：trend 是**人为设定的线性趋势参数化**（代理气候
  变化下季风长期变化），不是真实气候模式投影；真实趋势需 CMIP6 降尺度
  （数据工作）；其余同 J1（伪随机年际 + 一阶谐波 + 稳态海流 + 常数搁浅）。
- **实现偏差（诚实记录）**：trend 未新建独立函数族，而是给
  `multiyear_seasonal_fate` 加 opt-in `trend` 参数（默认 0，向后兼容，
  既有 J1/J2/K/L/M/N/O 调用不受影响），`trend_multiyear_fate` 是强制
  trend 显式的薄封装。新增两道域校验：|trend| ≤ 1.0（每年振幅变化不超
  100%）+ 最坏年缩放因子 > 0（防振幅反相）。
- **Evidence**（2026-08-23）：`TestTrendMultiyearFate` 5 项全绿：
  trend=0 退化与 J1 逐位一致（abs=1e-12）+ slope==0；方向性数值预验证
  （7 月 + 东向流 0.03 + 4d + windage 0.015 跨阈值，trend=+0.12 →
  annual [0,0,0,0,0.033,0.283]，slope=0.0433/yr > 0，末年 > 首年；
  trend=0 对照全零 slope==0）；同 seed 逐位一致；逐年逐月守恒
  violation==0；trend=1.5 → ValueError。全量回归 **569 passed**（564 + 5）。

---

## Wave Q — 趋势情景控制台接入（循环自动选取 2026-08-23）

> P1 产出了年代际趋势归趋（trend_slope），但只在库层。Wave Q 把它接入
> 控制台：端点返回 trend_slope + 逐年搁浅份额 + 趋势方向标签，前端面板
> 展示"归趋随年代往哪漂、漂多快"，完成趋势情景的全栈闭环。

### Q1 · 年代际趋势端点 + 前端面板（P1 全栈）— `done` ✅
- **现状**：`trend_multiyear_fate` 只在库层；控制台无趋势情景视图。
- **方案**：
  1. `GET /api/run/{key}/trend-fate`：读归档 currents.nc + manifest，
     按需计算 trend_multiyear_fate（n_years/eps/trend/months/horizon 校验
     422，缺 currents 404，每源粒子上限防超时）。返回 annual_beached_by_year/
     trend_slope/trend_direction（worsening/improving/flat）/interannual_cv。
  2. 前端 TREND FATE 面板 + describeTrendFate 纯函数 + mjs 数值断言
     （trend_slope 格式化、趋势方向标签）。
- **验证方案**：
  1. 端点 200 载荷齐全（trend_slope、trend_direction ∈ {worsening,
     improving, flat}、诚实边界）；
  2. 缺 currents 404；非法参数 422（含 trend 越界）；
  3. mjs 断言全绿（describeTrendFate 数值）；
  4. 回归：全套 pytest 绿（基线 569，只增不减）。
- **诚实边界**（预写）：同 P1（trend 为人为线性趋势参数化，非气候模式
  投影；伪随机年际 + 一阶谐波 + 稳态海流 + 常数搁浅）。
- **Evidence**（2026-08-23）：`TestConsoleTrendFateEndpoint` 3 项全绿：
  200 载荷齐全（trend_slope float、trend_direction ∈ 三枚举、逐年份额、
  诚实边界含 "linear"、meta.trend 透传）；缺 currents 404；n_years=0/
  eps=1.5/trend=±1.5/months=abc/horizon=3 → 422。前端 describeTrendFate +
  TREND FATE 面板（逐年条形 + 斜率%/年 + 方向标签）；mjs 断言 173→**188
  全绿**（+15：null/缺字段、斜率格式 "4.33%/年"、三种方向标签、逐年行、
  诚实边界透传；条形宽浮点用容差断言）。全量回归 **572 passed**（569 + 3）。

---

## Wave R — 趋势空间化·逐格热点漂移（循环自动选取 2026-08-23）

> P1 给了标量趋势斜率（trend_slope），K1 给了多年逐格热点气候态，但
> "搁浅热点在趋势情景下**往哪漂、漂多快**"没有空间化产品。Wave R 把
> P1 趋势 × K1 网格化：逐格搁浅计数对年份回归，产出逐格趋势斜率图。

### R1 · 逐格搁浅热点趋势斜率图（P1 × K1）— `done` ✅
- **现状**：`multiyear_beaching_climatology_map`（K1）只做零均值年际的
  逐格统计；趋势情景（P1）只有标量 trend_slope。"哪格岸在趋势下恶化
  最快"无产品回答。
- **方案**：`seasonal_fate.trend_beaching_slope_map(tr, bbox,
  grid_res_deg)` — 对 P1 输出的每个 (year, month) 情景把终态搁浅粒子
  网格化（复用 K1 约定），逐年求和得 annual_maps[year]，再逐格对年份做
  最小二乘回归 → `slope_map`（粒/年²）：>0 = 该格搁浅随年代增多（恶化），
  <0 = 减少（缓解）。附 `n_worsening`/`n_improving` 格数 + 最恶化格位置。
- **验证方案**：
  1. 守恒：逐格 annual_maps 总和 == 各年 bbox 内搁浅数（逐位）；
  2. 退化：trend=0 → slope_map 全零（无趋势无漂移）；
  3. 逐格斜率与 numpy polyfit 逐位一致；
  4. 方向性（先数值核算）：夏季向岸 + trend>0 → 近岸格 slope>0，
     n_worsening>0，最恶化格在近岸；
  5. 回归：全套 pytest 绿（基线 572，只增不减）。
- **诚实边界**（预写）：bbox 外搁浅不计入；逐格斜率是描述性最小二乘
  （n_years 通常 <10，自由度低，不做显著性推断）；trend 为人为线性
  参数化；计数为粒子数非质量。
- **Evidence**（2026-08-23）：`TestTrendBeachingSlopeMap` 5 项全绿。
  守恒：逐格 annual_maps 总和与独立核算（不经网格化）的逐年 bbox 内
  搁浅数逐位相等；trend=0 退化 slope_map 全零、n_worsening==n_improving==0；
  逐格斜率与 numpy polyfit 逐位一致（abs=1e-9，全零格记 0）；方向性数值
  预验证：夏季向岸 + trend=+0.12 → 逐年 bbox 内搁浅 [0,0,0,0,2,14]，
  n_worsening>0、最恶化格 lon≥122.5（近岸）、n_improving==0（单调增强
  趋势下无缓解格）；grid_res=0 → ValueError。全量回归 **577 passed**
  （572 + 5）。

---

## Wave S — 趋势斜率图控制台接入（循环自动选取 2026-08-23）

> R1 产出了逐格趋势斜率图（trend_beaching_slope_map），但只在库层。
> Wave S 把它接入控制台：端点返回 slope_map 摘要（最恶化格 + 恶化/缓解
> 格数 + 网格统计），前端面板展示"趋势下哪段岸恶化最快"，完成趋势
> 空间化的全栈闭环。

### S1 · 趋势斜率图端点 + 前端面板（R1 全栈）— `done` ✅
- **现状**：`trend_beaching_slope_map` 只在库层；控制台无趋势空间化视图。
- **方案**：
  1. `GET /api/run/{key}/trend-slope-map`：读归档 currents.nc + manifest，
     按需计算 trend_multiyear_fate + trend_beaching_slope_map（n_years/eps/
     trend/months/horizon/grid_res 校验 422，缺 currents 404，每源粒子上限
     防超时）。返回 slope_map 摘要：n_worsening/n_improving/worst_cell/
     max_slope/mean_slope（非零格）+ 网格 lon/lat。
  2. 前端 TREND SLOPE MAP 面板 + describeTrendSlopeMap 纯函数 + mjs 数值
     断言（最恶化格、恶化格数、斜率格式）。
- **验证方案**：
  1. 端点 200 载荷齐全（n_worsening/n_improving/worst_cell/诚实边界）；
  2. 缺 currents 404；非法参数 422（含 trend 越界、grid_res 越界）；
  3. mjs 断言全绿（describeTrendSlopeMap 数值）；
  4. 回归：全套 pytest 绿（基线 577，只增不减）。
- **诚实边界**（预写）：同 R1（bbox 外不计入；逐格斜率描述性最小二乘，
  低自由度不做显著性推断；trend 人为线性参数化；计数为粒子数非质量）。
- **Evidence**（2026-08-23）：`TestConsoleTrendSlopeMapEndpoint` 3 项全绿：
  200 载荷齐全（n_worsening/n_improving ≥0、conserved True、worst_cell
  含 lon/lat/slope 或 None、诚实边界含 "least squares"、meta.trend 透传）；
  缺 currents 404；n_years=0/trend=1.5/grid_res=0/5/months=abc/horizon=3
  → 422。前端 describeTrendSlopeMap + TREND SLOPE MAP 面板（恶化/缓解格数
  + 最恶化格坐标/斜率 + 最大/最小/非零均值斜率 + 守恒）；mjs 断言
  188→**201 全绿**（+13：null/缺字段、最恶化格格式 "(123.00, 31.50) 2.17
  粒/年²"、斜率格式、无恶化格占位、诚实边界透传）。全量回归 **580 passed**
  （577 + 3）。

---

## Wave T — 趋势岸段通量斜率（循环自动选取 2026-08-23）

> L1 给了多年岸段通量气候态（零均值年际），R1 给了逐格趋势斜率图，但
> "岸段通量在趋势情景下**漂多快**"没有岸段级产品。Wave T 把 P1 趋势 ×
> L1 岸段通量：逐岸段年化通量对年份回归，产出岸段趋势斜率。

### T1 · 岸段搁浅通量趋势斜率（P1 × L1）— `done` ✅
- **现状**：`multiyear_coastal_flux_climatology`（L1）只做零均值年际的
  岸段统计；趋势情景（P1）只有标量 trend_slope 与逐格 slope_map。"哪段
  岸的通量在趋势下恶化最快"无岸段级产品回答。
- **方案**：`seasonal_fate.trend_coastal_flux_slope(tr, segments)` — 对 P1
  输出逐年调用 coastal_beaching_flux 得 annual_flux[year][seg]（粒/年），
  再逐岸段对年份做最小二乘回归 → `slope[seg]`（粒/年²）：>0 = 该段通量
  随年代增多（恶化）。附 `worst_segment`（斜率最大段）+ 逐年通量表。
- **验证方案**：
  1. 守恒：逐年 coastal_beaching_flux conserved True；
  2. 退化：trend=0 → slope 全零（无趋势无漂移）；
  3. 逐段斜率与 numpy polyfit 逐位一致；
  4. 方向性（先数值核算）：夏季向岸 + trend>0 → 近岸段 slope>0，
     worst_segment 为该段；远岸段 slope==0；
  5. 回归：全套 pytest 绿（基线 580，只增不减）。
- **诚实边界**（预写）：年化沿用 G3 约定；段为几何 bbox；逐段斜率描述性
  最小二乘（低自由度不做显著性推断）；trend 人为线性参数化；计数为粒子数。
- **Evidence**（2026-08-23）：`TestTrendCoastalFluxSlope` 4 项全绿。
  守恒：逐年 coastal_beaching_flux conserved True，逐年通量与独立核算
  逐位一致（abs=1e-9）；trend=0 退化 slope 全零、worst_segment None；
  逐段斜率与 numpy polyfit 逐位一致（abs=1e-9，全零段记 0）；方向性数值
  预验证：夏季向岸 + trend=+0.12 → north 段逐年通量 [0,0,0,0,12,192]
  粒/年，slope=28.46 粒/年² > 0，south 段全零 slope==0，
  worst_segment=="north"。全量回归 **584 passed**（580 + 4）。

---

## Wave U — 趋势岸段通量斜率控制台接入（循环自动选取 2026-08-23）

> T1 产出了岸段通量趋势斜率（trend_coastal_flux_slope），但只在库层。
> Wave U 把它接入控制台：端点返回逐段斜率 + worst_segment + 逐年通量，
> 前端面板展示"趋势下哪段岸的通量恶化最快"，完成趋势岸段的全栈闭环。

### U1 · 趋势岸段通量斜率端点 + 前端面板（T1 全栈）— `done` ✅
- **现状**：`trend_coastal_flux_slope` 只在库层；控制台无趋势岸段视图。
- **方案**：
  1. `GET /api/run/{key}/trend-flux-slope`：读归档 currents.nc + manifest，
     按需计算 trend_multiyear_fate + trend_coastal_flux_slope（岸段 = 区域
     bbox 按纬度中线自动南北划分；n_years/eps/trend/months/horizon 校验
     422，缺 currents 404，每源粒子上限防超时）。返回 slope/worst_segment/
     annual_flux_by_year/conserved。
  2. 前端 TREND FLUX SLOPE 面板 + describeTrendFluxSlope 纯函数 + mjs 数值
     断言（逐段斜率、worst_segment、斜率格式）。
- **验证方案**：
  1. 端点 200 载荷齐全（slope/worst_segment/conserved/诚实边界）；
  2. 缺 currents 404；非法参数 422（含 trend 越界）；
  3. mjs 断言全绿（describeTrendFluxSlope 数值）；
  4. 回归：全套 pytest 绿（基线 584，只增不减）。
- **诚实边界**（预写）：同 T1（年化 G3 约定；几何岸段；逐段斜率描述性
  最小二乘，低自由度不做显著性推断；trend 人为线性参数化；计数为粒子数）。
- **Evidence**（2026-08-23）：`TestConsoleTrendFluxSlopeEndpoint` 3 项全绿：
  200 载荷齐全（slope 含 north/south、conserved True、annual_flux_by_year
  逐年 3 项、worst_segment ∈ 岸段或 None、诚实边界含 "least squares"、
  meta.trend 透传）；缺 currents 404；n_years=0/eps=1.5/trend=1.5/
  months=abc/horizon=3 → 422。前端 describeTrendFluxSlope + TREND FLUX
  SLOPE 面板（逐段斜率 + 最恶化段 ⚠ 标记 + 守恒）；mjs 断言 201→**214
  全绿**（+13：null/缺字段、北/南段标签与斜率格式、worst 标记、无最恶化段
  占位、诚实边界透传）。全量回归 **587 passed**（584 + 3）。

---

## Wave V — 趋势跨盆地输运斜率（M1 × P1 融合，循环自动选取 2026-08-23）

> 趋势交叉产品矩阵的最后一块：R1（趋势 × 空间搁浅图）、T1（趋势 × 岸段
> 通量）已 done；V 把 P1 趋势情景接到 M1 跨盆地输运气候态上，回答"趋势
> 情景下哪条跨盆地输运路径的份额随年代增强/减弱最快"。

### V1 · trend_basin_transport_slope（库层）— `done` ✅
- **现状**：`multiyear_basin_transport_climatology`（M1）只给多年均值/分位/
  峰值年/主导去向稳定性，无逐 (origin, dest) 对的趋势斜率；趋势情景
  （P1 trend_multiyear_fate）与跨盆地输运（G2/M1）尚未交叉。
- **方案**：新增 `trend_basin_transport_slope(tr, basins)`（与 T1
  `trend_coastal_flux_slope` 同构）：对 P1 输出逐年调用
  `seasonal_basin_transport` 得 annual_matrix[year][(o,d)]（份额，行和
  归一），逐 (o,d) 对对年份做最小二乘回归 → `slope[(o,d)]`（份额/年）：
  > 0 = 该路径份额随年代增强。返回 slope / annual_fraction_by_year /
  strengthening_pairs（正斜率降序）/ weakening_pairs（负斜率升序）/
  worst_pair（最大正斜率，无正则 None）/ dominant_dest_shift（各 origin
  首尾年主导去向是否翻转）/ conserved / meta。
- **验证方案**（先写测试）：
  1. 解析/对照：trend=0 时所有斜率 == 0（与 M1 气候态退化一致）；
  2. 方向性：正 trend 情景下至少一对斜率 > 0，worst_pair 命中最大正斜率；
     斜率与手工 np.polyfit 逐年份额一致（A/B）；
  3. 守恒：逐年 W17 矩阵守恒传递到 conserved=True；
  4. 参数校验：空 scenarios / 非法 quantiles 类错误路径（沿用 M1 口径）。
  数值先以探针脚本预验证再写死断言（G4 纪律：情景饱和则改情景数值，
  不放松断言）。
- **诚实边界**（预写）：盆地为几何 bbox（同 G2/M1）；份额斜率是描述性
  最小二乘（n_years 低自由度，不做显著性推断）；trend 为人为线性参数化；
  份额行和逐年归一，斜率单位 = 份额/年；主导去向翻转只比较首尾年
  （不追踪中间年路径）。
- **Evidence**（2026-08-23）：`TestTrendBasinTransportSlope` 6 项全绿：
  守恒+结构（逐年份额与独立 seasonal_basin_transport A/B 逐位一致）；
  trend=0 退化（slope 全零、无增强/减弱对、worst_pair None）；逐对斜率
  与 np.polyfit 逐位一致；方向性（trend=0.12 → north_sea→outside
  +0.128571 份额/年、north_sea→north_sea −0.128571，worst_pair =
  ('north_sea','outside')，增强降序/减弱升序）；dominant_dest_shift
  （trend=0.12 首年 north_sea 末年 outside → shifted=True；trend=0 不翻转）；
  空 scenarios → ValueError。实现偏差（诚实记录）：① 方向性数值最初按
  探针 label="v1" 预验证为 ±0.145238，但测试类 label="v1_src" 参与逐源
  种子（seed + sha256(label) % 10000），RNG 流不同 → 实测 ±0.128571，
  断言按实测值修正（方向与结构不变）；② polyfit 对常数序列有 ~1e-17
  浮点噪声，strengthening/weakening 分类加 |slope|<=1e-12 平带容差
  （否则 trend=0 退化测试误报减弱对）。全量回归 **593 passed**（587 + 6）。

### V2 · 趋势跨盆地输运斜率控制台接入（V1 全栈）— `done` ✅
- **方案**：`GET /api/run/{key}/trend-basin-slope`（basins 自动按区域 bbox
  经纬度中线四分 nw/ne/sw/se + outside/exited；参数校验 422 / 缺 currents
  404 / 每源粒子上限 100）+ 前端 TREND BASIN SLOPE 面板 +
  describeTrendBasinSlope 纯函数 + mjs 断言。
- **验证方案**：端点 200/404/422 全路径；mjs 数值断言全绿；回归只增不减。
- **Evidence**（2026-08-23）：`TestConsoleTrendBasinSlopeEndpoint` 3 项全绿：
  200 载荷齐全（slope 键为 "origin→dest" 字符串、strengthening/weakening
  对列表、worst_pair ∈ slope 或 None、dominant_dest_shift 每 origin 有
  first/last/shifted、诚实边界含 "least squares"、meta.trend 透传、
  basins_quadrants = [nw,ne,sw,se]）；缺 currents 404；n_years=0/eps=1.5/
  trend=1.5/months=abc/horizon=3 → 422。前端 describeTrendBasinSlope +
  TREND BASIN SLOPE 面板（逐对斜率降序 + ↑增强/↓减弱/·平标签 + worst ⚠
  标记 + 主导去向翻转首年→末年 + 守恒）；mjs 断言 214→**240 全绿**
  （+26：null/缺字段、行降序、斜率格式 0.1286/-0.1286、三态标签、worst、
  增强/减弱对数、翻转行 origin/from/to/shifted、无 worst → —、无翻转行、
  零斜率 → 平、诚实边界透传）。全量回归 **596 passed**（593 + 3）。

---

## Wave X — 极值统计·重现期风险（循环自动选取 2026-08-23）

> 概率信息论的风险产品层：把 J1 多年归趋的年际分布转成"重现期风险
> 水平"——T 年一遇的搁浅份额是多少。用 N 年模拟表达 >N 年时间尺度的
> 风险语言（呼应"更长时程"目标），且完全复用 J1 确定性年际样本，
> 无需新模拟成本。编号 X（跳过 W，避免与历史 Wave W1-W20 冲突）。

### X1 · return_period_risk（库层）— `done` ✅
- **现状**：J2 气候态给均值/分位区间，但无风险语言（"多少年一遇"）；
  决策者需要的是重现期水平而非抽象分位数。
- **方案**：新增 `return_period_risk(my, return_periods=(2, 5, 10, 20))`：
  对 J1 `annual_beached_by_year` 的 N 年样本，T 年重现期水平 =
  年样本的 (1 − 1/T) 经验分位（np.quantile 线性插值）；逐年经验超越
  概率用 Weibull 绘图位置 rank/(N+1)；T > N 的重现期标记 extrapolated
  （超出样本长度的外推，只作排序参考）。返回 return_levels /
  extrapolated / exceedance_prob_by_year / observed_max / worst_year /
  n_years / meta。
- **验证方案**（先写测试）：
  1. 解析：合成线性年序列，重现期水平与手工 np.quantile 逐位一致；
  2. 退化：常数序列 → 所有重现期水平 == 该常数；
  3. 单调性：重现期水平随 T 非降；
  4. 外推标记：T > N → extrapolated True，T ≤ N → False；
  5. 校验：空 scenarios → ValueError；T < 1 → ValueError。
- **诚实边界**（预写）：样本是确定性伪随机年际调制参数化的 N 年指数
  （非真实海洋年际抽样）；经验分位在 T > N 时是样本外插值，无统计
  保证，仅作风险排序参考；未拟合 GEV/GPD 极值分布（样本太短，拟合
  不可辨识）；搁浅份额为粒子数比例非质量。
- **Evidence**（2026-08-23）：`TestReturnPeriodRisk` 8 项全绿：解析
  （重现期水平与 np.quantile(vals, 1−1/T) 逐位一致）；常数序列退化；
  单调性（12 年随机样本 6 档重现期非降）；外推标记（N=5 时 T=10 →
  extrapolated True，T=2/5 False）；Weibull 绘图位置（严格递增序列
  逐年超越概率 = (N+1−rank)/(N+1) 逐位一致）；observed_max/worst_year
  命中最大年；空样本/T<1/空列表 → ValueError；端到端接真实
  multiyear_seasonal_fate（6 年一月释放）结构齐全 + 诚实边界含
  "quantile"。全量回归 **604 passed**（596 + 8）。

### X2 · 重现期风险控制台接入（X1 全栈）— `done` ✅
- **方案**：`GET /api/run/{key}/return-period-risk`（复用 multiyear-fate
  参数族 + return_periods 逗号列表校验）+ 前端 RETURN PERIOD RISK 面板 +
  describeReturnPeriodRisk 纯函数 + mjs 断言。
- **验证方案**：端点 200/404/422 全路径；mjs 数值断言全绿；回归只增不减。
- **Evidence**（2026-08-23）：`TestConsoleReturnPeriodRiskEndpoint` 3 项全绿：
  200 载荷齐全（return_levels/extrapolated 键为 "2"/"5"/"10" 字符串、
  T=10 > N=5 → extrapolated True、exceedance_prob_by_year 逐年 5 项、
  单调性 lv[5]≥lv[2]、诚实边界含 "quantile"）；缺 currents 404；
  n_years=0/eps=1.5/return_periods=0.5/return_periods=abc/months=abc/
  horizon=3 → 422。前端 describeReturnPeriodRisk + RETURN PERIOD RISK
  面板（重现期水平 % + 样本内/外推标签 + 外推 ⚠ 标记 + 逐年 Weibull
  超越概率 + 观测最大/最差年）；mjs 断言 240→**264 全绿**（+24：
  null/缺字段、行按 T 升序、水平百分比格式 42.0/71.0、样本内/外推标签、
  超越概率行按年升序、最差年标记、observedMax/worstYear 格式、占位 —、
  诚实边界透传）。全量回归 **607 passed**（604 + 3）。

---

## Wave Y — 输运路径熵·可预测性（循环自动选取 2026-08-23）

> 概率信息论产品层：目标要求"概率信息论驱动"，但近期 Wave 均为统计
> 趋势类，尚无专门信息论度量。Y 用 Shannon 熵度量"某源释放的塑料
> 去向有多分散"——熵低 = 路径集中可预测（好布防），熵高 = 去向弥散
> （难清理）。建立在 G2/M1 输运份额矩阵上，有干净解析基准。

### Y1 · transport_path_entropy（库层）— `done` ✅
- **现状**：G2/M1 给输运份额矩阵，但无"去向分散度"的信息论度量；
  决策者无法量化"这个源的塑料去向可预测吗"。
- **方案**：新增 `transport_path_entropy(bt, base=2)`：对
  `seasonal_basin_transport` 输出的 annual_matrix，逐 origin 计算
  Shannon 熵 H = −Σ p·log_b(p)（p = 该 origin 到各 dest 的份额，
  0·log0 = 0）；归一化 H/log_b(k)（k = 该 origin 有正份额的 dest 数，
  k≤1 时归一化记 0）；返回 entropy_by_origin / normalized_by_origin /
  n_active_dests_by_origin / most_predictable_origin（熵最低）/
  least_predictable_origin（熵最高）/ meta。
- **验证方案**（先写测试）：
  1. 解析：单去向 → H = 0；均匀 k 去向 → H = log₂k（逐位一致）；
  2. 归一化：均匀分布 → normalized = 1；单去向 → 0；
  3. 单调性：更集中的分布熵更低（构造两分布对照）；
  4. base 参数：base=e 时 H 换底一致（H₂·ln2 = Hₑ）；
  5. 校验：空 annual_matrix → ValueError。
- **诚实边界**（预写）：熵度量的是份额矩阵的分散度（几何盆地划分下），
  不是动力学混沌或真实海洋不确定性；归一化用活跃 dest 数（非全部
  dest 数），避免空 dest 稀释；0·log0 按极限取 0；份额为粒子数比例。
- **Evidence**（2026-08-23）：`TestTransportPathEntropy` 7 项全绿：
  单去向 H=0/归一化 0/活跃数 1；均匀 k∈{2,3,4} → H=log₂k 逐位一致 +
  归一化 1；集中 vs 分散对照（0.9/0.1 < 0.5/0.5）+ most/least
  predictable 命中；换底一致 Hₑ = H₂·ln2 逐位；零份额 dest 不计活跃数
  不贡献熵（0.5/0.5/0 → H=1, k=2）；空矩阵 → ValueError；端到端接真实
  seasonal_basin_transport（七月释放）结构齐全 + 熵非负 + 归一化 ∈[0,1]
  + 诚实边界含 "Shannon"。全量回归 **614 passed**（607 + 7）。

### Y2 · 输运路径熵控制台接入（Y1 全栈）— `done` ✅
- **方案**：`GET /api/run/{key}/transport-entropy`（复用 seasonal-fate
  参数族，basins 自动四分）+ 前端 TRANSPORT ENTROPY 面板 +
  describeTransportEntropy 纯函数 + mjs 断言。
- **验证方案**：端点 200/404/422 全路径；mjs 数值断言全绿；回归只增不减。
- **Evidence**（2026-08-23）：`TestConsoleTransportEntropyEndpoint` 3 项全绿：
  200 载荷齐全（逐 origin 熵非负、归一化 ∈[0,1]、most/least predictable
  ∈ origins、meta.base=2、诚实边界含 "Shannon"）；缺 currents 404；
  months=abc/months=13/horizon=3/horizon=200 → 422。前端
  describeTransportEntropy + TRANSPORT ENTROPY 面板（逐 origin 熵升序 +
  最可预测 ⚑/最弥散 ⚠ 标记 + 归一化 + 诚实边界）；mjs 断言 264→**286
  全绿**（+22：null/缺字段、行按熵升序、熵格式 0.000/0.500/1.011、
  归一化格式、最可预测/最弥散标签、占位 —、缺 base 默认 2、诚实边界
  透传）。全量回归 **618 passed**（614 + 3 端点 + 1 行和不变量回归）。
- **实现偏差（诚实记录，重要）**：Y2 端点测试暴露 `seasonal_basin_
  transport._aggregate` 的**潜在真实 bug**——fractions 字典推导误用
  上一个循环泄漏的裸变量 `o` 作行和分母（seasonal_fate.py:955），多
  origin 且行和不等时份额行和 ≠ 1（实测 nw 行和 0.9737），导致归一化
  熵 > 1。单 origin 场景下 bug 不可见，故 G2/M1 既有测试未暴露。修复：
  分母改为 `row_sums[key[0]]`；新增 `TestBasinTransportRowSumInvariant`
  回归测试（双 origin 74/76 粒情景锁定行和 == 1 不变量，含季节矩阵）。
  修复后 G2/M1 全部既有测试仍绿（单 origin 场景数值不变）。

---

## Wave Z — 年际熵变率·可预测性漂移（Y1 × J1，循环自动选取 2026-08-23）

> 把 Y1 信息论度量接到年际/趋势时间尺度：逐年计算输运路径熵，回答
> "可预测性是否逐年漂移"——趋势情景下去向从集中变弥散时熵应上升。
> 这是信息论 × 长时间尺度的首个交叉产品。

### Z1 · interannual_entropy_trend（库层）— `done` ✅
- **现状**：Y1 只对单年输运矩阵算熵；无"可预测性随年漂移"产品。
- **方案**：新增 `interannual_entropy_trend(tr, basins)`：对
  multiyear_seasonal_fate/trend_multiyear_fate 输出逐年调用
  seasonal_basin_transport + transport_path_entropy，得
  entropy_by_year[year][origin]；逐 origin 对年份做最小二乘回归 →
  entropy_slope[origin]（bit/年）：> 0 = 该源去向逐年更弥散（可预测性
  下降）。返回 entropy_by_year / entropy_slope / most_dispersing_origin
  （斜率最大正）/ conserved / meta。
- **验证方案**（先写测试）：
  1. 解析/对照：逐年熵与独立 transport_path_entropy 逐位一致（A/B）；
  2. 退化：trend=0 + eps=0 → 逐年熵恒定 → 斜率全 0；
  3. 方向性（数值预验证）：V1 情景（trend=0.12，outside 份额逐年增强）
     → 该 origin 熵逐年上升，斜率 > 0；
  4. 斜率与 np.polyfit 逐位一致；
  5. 校验：空 scenarios → ValueError。
- **诚实边界**（预写）：熵斜率是描述性最小二乘（低自由度不做显著性
  推断）；盆地为几何 bbox；trend 为人为线性参数化；熵单位 bit（base=2）。
- **Evidence**（2026-08-23）：`TestInterannualEntropyTrend` 5 项全绿：
  结构 + A/B（逐年熵与独立 transport_path_entropy 逐位一致）；trend=0
  退化（斜率全 0、most_dispersing None）；逐 origin 斜率与 np.polyfit
  逐位一致；方向性（trend=0.12 → north_sea 熵逐年 [0,0,0.353,0.687,
  0.987,0.960]，斜率 ≈ +0.231348 bit/年，most_dispersing = north_sea）；
  空 scenarios → ValueError。全量回归 **623 passed**（618 + 5）。

### Z2 · 年际熵变率控制台接入（Z1 全栈）— `done` ✅
- **方案**：`GET /api/run/{key}/entropy-trend`（basins 自动四分 +
  n_years/eps/trend/months/horizon 校验）+ 前端 ENTROPY TREND 面板 +
  describeEntropyTrend 纯函数 + mjs 断言。
- **验证方案**：端点 200/404/422 全路径；mjs 数值断言全绿；回归只增不减。
- **Evidence**（2026-08-23）：`TestConsoleEntropyTrendEndpoint` 3 项全绿：
  200 载荷齐全（entropy_by_year 逐年 3 项、entropy_slope 逐 origin、
  most_dispersing ∈ slope 或 None、conserved True、meta.base=2、诚实
  边界含 "least squares"、meta.trend 透传）；缺 currents 404；
  n_years=0/eps=1.5/trend=1.5/months=abc/horizon=3 → 422。前端
  describeEntropyTrend + ENTROPY TREND 面板（逐 origin 熵斜率降序 +
  ↑趋弥散/↓趋集中/·稳定三态标签 + 最趋弥散 ⚠ 标记 + 年数 + 守恒）；
  mjs 断言 286→**306 全绿**（+20：null/缺字段、行按斜率降序、斜率格式
  0.2313/-0.0500、三态标签、most 标记、年数/首年、守恒、对数底、占位 —、
  诚实边界透传）。全量回归 **626 passed**（623 + 3）。

---

## Wave AA — windage 敏感性真实验证战役（交接任务，2026-08-23）

> 项目最大缺口"真实世界证据"的第一优先项。现有 75 浮标战役只测了
> windage=0 vs 0.02 两档（加 2% 风漂反而拖累：中位技巧 0.225→0.006）；
> 而塑料的风漂系数随物体形状/吃水在 0.5%–5% 变化，且 GDP 浮标带 15m
> 拖伞 ≠ 表层塑料。本 Wave 做 windage 扫描（0/0.5/1/2/3/5%）× 多海域，
> 找"技巧最优 windage"，量化浮标→塑料的系统偏差。
> 可行性已勘察：ERDDAP 4.4s 可拉浮标、HYCOM 历史流场缓存命中、
> ERA5 Archive 风（Open-Meteo）0.4s 可达。

### AA1 · windage 扫描验证核心（库层）— `done` ✅
- **现状**：`run_campaign()` 硬编码 windage=0 vs 0.02 两档对比；无扫描
  能力、无"最优 windage"产品。
- **方案**：`validation_campaign.py` 新增：
  - `sweep_windage(field, tracks, windages, forecast_h, wind_uv_fn)` →
    `{windage: [ValidationResult]}`：同一批浮标逐档跑
    validate_against_drifters（windage=0 档忽略 wind_uv_fn，与现有
    currents_only 语义一致）
  - `run_windage_sweep(campaign, windages=[0,0.005,0.01,0.02,0.03,0.05])`：
    拉一次浮标 + 历史流场 + ERA5 风，逐档验证；返回
    `WindageSweepResult`（逐档中位技巧 + best_windage + 浮标数）
  - `render_windage_report(sweeps)`：逐海域 × windage 中位技巧矩阵 +
    逐海域最优 windage + 全局汇总 + honest boundary
  - CLI：`python -m flotsam_pipeline.validation_campaign --windage-sweep`
- **验证方案**（先写测试，方向性数值已探针预验证）：
  1. 解析锚点（探针实测）：均匀流场 0.3E+0.1N m/s + 恒定北风 −8 m/s，
     24h 终点纬度偏移随 windage 严格线性：0.5%→−0.0312°、1%→−0.0623°、
     5%→−0.3117°（斜率 ≈ −6.23°/单位 windage，与 −8m/s×24h×windage/111km
     解析一致）
  2. 孪生恢复：以 w_true=2% + 恒定风生成"真值"轨迹（无扩散），扫描的
     中位技巧在 w_true 处严格最大（V 形 |w−w_true|），best_windage=0.02
  3. 退化：wind_uv_fn=None → 所有 windage 档结果逐位一致（风漂项未激活）
  4. 结构：返回 dict 含全部 windage 键、各档有效浮标数一致、确定性
     （同输入两次调用逐位一致）
  5. run_windage_sweep 离线（monkeypatch 浮标/流场/风）可跑；无浮标 →
     error 字段；ERA5 失败 → 降级记录（不崩）
  6. render_windage_report：含逐海域矩阵、最优 windage 列、诚实边界
     （浮标≠塑料）
- **诚实边界**（预写）：① GDP 浮标带 15m 拖伞，有效 windage 远低于表层
  塑料——"技巧最优 windage"是**对浮标轨迹的最优拟合值**，不是塑料的
  真实风漂系数；浮标→塑料系统偏差需结合拖伞深度/塑料表层特性另行
  物理论证 ② ERA5 为 10m 风，风漂项不含 Stokes 漂移 ③ 24h 开阔洋面
  技巧，不含搁浅/近岸过程。
- **Evidence**（2026-08-23）：`TestWindageSweep` 10 项全绿，全量回归
  **636 passed**（626 + 10）。
  - 实现：`sweep_windage`（同一批浮标逐档 validate_against_drifters，
    windage=0 档即纯洋流语义）+ `run_windage_sweep`（拉一次浮标 + HYCOM
    历史流场 + ERA5 风，逐档扫描；风失败降级为纯洋流并如实记录
    wind_source=None）+ `WindageSweepResult`（逐档中位技巧 + best_windage）
    + `render_windage_report`（逐海域矩阵 + 全局汇总 + 诚实边界）+
    `render_windage_figure`（暗色主题逐海域曲线图）+ CLI `--windage-sweep`。
  - 测试：解析锚点（探针预验证：均匀流场 + 恒定北风 −8m/s，24h 纬度偏移
    随 windage 严格线性，斜率 ≈ −6.23°/单位 windage，与解析一致）；孪生
    恢复（w_true=2% 生成真值轨迹 → 中位技巧在 0.02 严格最大 =1.0，V 形
    单调，best=0.02）；退化（wind_uv_fn=None → 各档逐位一致）；结构与
    确定性（两次调用逐位一致）；run_windage_sweep 离线 monkeypatch 全路径
    （正常/无浮标 error/风失败降级）；报告渲染（矩阵列 + 最优列 + 诚实
    边界 + 错误战役行）；案例图离线渲染（>1KB，错误战役跳过不崩）；
    DEFAULT_WINDAGES == 任务书规格 6 档。
  - **真实战役**（`pipeline_output/windage_sweep_report.md` +
    `windage_sweep_figure.png`，2026-08-23 02:39）：6 海域 × 6 档 ×
    75 条真实 GDP 浮标，HYCOM 1/12° 历史流场 + ERA5 风（全部 era5 源，
    无降级）。逐海域最优 windage：黑潮 0%（0.557）、湾流 0%（0.287）、
    北大西洋漂流 1%（0.317）、阿古拉斯 0%（0.068）、加利福尼亚 0%
    （−0.271，全档为负）、美国东岸陆架 0%（0.302）。全局合并中位技巧：
    0% 0.224 / 0.5% 0.225 / 1% 0.178 / 2% 0.003 / 3% −0.083 / 5% −0.423
    → **全局最优 0.5%**（与 0% 几乎持平），技巧>0 比例 60%→35% 单调下降。
  - **科学结论**：① 5/6 海域纯洋流最优，加风漂单调拖累——与旧战役
    "加 2% 风漂拖累"的两档结论一致并细化为完整响应曲线；② 北大西洋
    漂流是唯一偏好 1% 风漂的海域（风驱漂流占比高的环流区）；③ 浮标
    对 windage 的近零敏感性直接量化了"GDP 浮标（15m 拖伞）≠ 表层塑料"
    的系统偏差方向：浮标拟合最优 windage ≈ 0–0.5%，而塑料文献范围
    0.5–5%，二者差距即浮标验证无法覆盖的塑料风漂不确定性。
  - README.md 验证段落已写入 windage 扫描发现（全局最优 0.5% + 诚实
    边界：drifter-fit 数值非塑料真实 windage）；测试计数 485→636 同步。

---

## Progress Log

- **2026-08-22 22:35** 循环建立。基线 280 passed。提交 f607cba（web_console UI checkpoint）。开始 W1。
- **2026-08-22 22:50** W1 完成：双线性空间+时间插值（NaN 感知、循环经度、clamp）。291 passed（+11），benchmark 6/6，真实 HYCOM E2E 1.7s 闭环。
- **2026-08-23 00:10** W2 完成：river_flux.py 文献通量模块（Lebreton 2017 + Meijer 2021 双口径，数值核自原文）接入 run_manifest + markdown 报告 + 跨区域排序。305 passed（+14）。方案修正：概率场归一化消掉绝对强度，通量用于物理上下文/排序而非改概率场形状。
- **2026-08-23 00:45** W3 完成：ensemble.py 扰动物理集合预报 + CRPS/可信区覆盖率评分 + 孪生实验 CLI demo。319 passed（+14）。孪生实测 CRPS 9.0 km，覆盖率 63%/93%/100%（保守过离散）。
- **2026-08-23 01:15** W4 完成：backtrack.py 反向中点法溯源 + 源归因。330 passed（+11）。均匀流场 48h 往返误差 0.9 m，20 点归因 100%。**Wave A 全部完成**，进入 Wave B（贝叶斯核心）。
- **2026-08-23 02:00** W5 完成：bayes_assimilation.py log-odds 贝叶斯同化（检出 +2.71 / 未检出 −1.34 LLR，odds 映射先验，多轮未检出累积）+ adaptive_loop 同化器注入点。343 passed（+13）。A/B：虚警抑制与判别比均优于启发式；E2E 贝叶斯闭环正常检出。发现既有规划器退化问题（2 架/150km 原地航点），记入 W8。
- **2026-08-23 02:30** W6 完成：eig_planner.py 解析二元 EIG（next-best-view，同时计入检出/未检出期望）+ adaptive_loop target_fn 注入点。351 passed（+8）。判别力：启发式失败场景（高密度已确认 vs 低密度未确认）EIG 正确选未确认格（比值 26×），启发式错选。EIG 性质：≥0、峰值 p≈0.5、两端趋零。
- **2026-08-23 03:00** W7 完成：prob_validation.py 概率验证框架（CRPS+气候态对照 / Brier+BSS / reliability 分箱+对角线偏差，统一入口 score_probabilistic_field）+ 修复 score_ensemble 确定性对照 bug。360 passed（+9）。**Wave B 全部完成**，进入 Wave C（规划工程）。
- **2026-08-23 03:30** W8 完成：vrp_planner.py（PCA 主轴扫描线 + 点到线段覆盖判定 + 多风窗口贪心调度），经 path_mode="boustrophedon_pca" 与 multi_window=True opt-in 接入，默认行为不变。369 passed（+9）。致密 45° 斜向带 PCA 完整航程节省 20.7%（570 vs 719 km）。
- **2026-08-23 04:00** W9 完成：recovery_siting.py（全区粒子平流汇聚选址 + FTLE/LCS 场 + 拦截点不确定性椭圆）。378 passed（+9）。解析验证：应变流 FTLE=0.0999≈α、旋转流 FTLE≈0、剪切流拦截点偏离质心 57 km。**Wave C 全部完成**，进入 Wave D（新能力接入）。
- **2026-08-23 04:30** W10 完成：beaching.py 概率搁浅三态状态机（撞岸掷骰搁浅/沿岸滑行 + 再悬浮）+ 质量守恒账本，独立平流实现不改 advect_2d。385 passed（+7）。合成海岸验证：p_beach=1 全搁浅且停在海上侧、守恒恒等式 violation=0、再悬浮事件计数正确。
- **2026-08-23 05:00** W11 完成：satellite_io.py 卫星检测契约适配器（SatelliteDetection → Observation，面积代理件数 + 云量惩罚置信度 + 专用负源标识，经 observation_io 统一校验闸门）。391 passed（+6）。模拟检测 E2E：契约往返保持、喂两种同化器正常。
- **2026-08-23 05:30** W12 完成：citizen_io.py 公民科学适配器（丰度→保守件数 + 位置惩罚置信度 + 专用源 id）+ console /citizen 手机友好上报页（地理定位精度计入可信度）+ /api/run/{key}/citizen-upload 端点。400 passed（+9）。端点 E2E：2 条报告 → 200 + 归档 + 回放命令；非法报告 → 422。
- **2026-08-23 06:00** W13 完成：particle_classes.py 多类别 windage（四类代表参数 + 逐类平流 + 加权总场 + 质心诊断）。407 passed（+7）。解析验证：恒定风场下类别质心按 windage 严格分离（两类分离 0.227°≈解析 0.19°，四类升序正确）。
- **2026-08-23 06:30** W15 完成：nesting.py 单向多尺度嵌套（余弦缓坡权重 + 粗场双线性插值到细网格 + 边界一致性 RMS 诊断）。414 passed（+7）。解析验证：边界上嵌套场与粗场插值 RMS<1e-6、过渡带内严格等于细场、权重单调且 0/1 边界正确、嵌套场可直接驱动 advect_2d。W14 标记 deferred（依赖 W3 数据积累，低优先），按用户"更长更广时空尺度"要求优先 Wave E。
- **2026-08-23 07:00** W16 完成：seasonal.py 季节/季风预报模式（一阶谐波季风风函数 + 12 月度释放情景 + 四季/年度概率图 + 季节性指数/峰值月 + 按季热点 + 浮标自洽性检验）。425 passed（+11）。解析验证：谐波相位（1 月 +1/7 月 −1）、冬夏风向反转、南半球季风趋零；E2E：冬季质心严格位于夏季质心西南（≈1.7° 分离）、独立种子自洽性 r>0.998。build_probability_field 新增 start_unix 参数（默认行为不变）。
- **2026-08-23 07:30** W17 完成：fate_stats.py 长期归趋统计（大 dt 长时程搁浅模拟 + 月度搁浅累积 + 跨盆地输运矩阵 + 真实释放 origin 归因）。433 passed（+8）。验证：150 天积分账本恒等式 violation==0、无再悬浮曲线单调、慢流月度累积跨月渐进（0.12→0.52→0.93→1.0）、输运矩阵行和闭合。**Wave E（长广时空尺度）全部完成**，进入 Wave F（全栈呈现与发布）。
- **2026-08-23 08:00** W18 完成：Console 升级三件套（集合/不确定性图层 + 反向溯源视图 + 溯源归因面板）。后端：hycom_currents 流场归档（currents.nc 往返逐位一致）+ ensemble 集合归档（ensemble.nc 成员/均值/离散度往返一致，--ensemble N≥2 opt-in）+ POST /api/run/{key}/backtrack（反向积分 + 清单源归因，校验 422 / 无流场 404）+ GET /api/run/{key}/ensemble（均值归一化 + 离散度，无产物 404）。前端：BACKTRACK 面板（点选 → 反向积分 → 归因条形图 + 主导源 + 连线图层）+ ENSEMBLE SPREAD 图层开关（仅 --ensemble 运行显示）。443 passed（+10）。
- **2026-08-23 08:30** W19 完成：一键部署。sample_data.py 合成样例流场（长江口 0.1°，S 形岸线 + 沿岸流 + 涡旋，<1MB，不覆盖真实 ECCO）+ FLOTSAM_ECCO_NC 覆盖 + FLOTSAM_OFFLINE=1 控制台离线运行 + Dockerfile/docker-compose/.dockerignore/requirements-console.txt。冒烟：离线全流程闭环 1.0-1.4s（含 --ensemble）、live console 五端点全 200（backtrack 归因"长江口"dominant）。docker daemon 未运行，容器内构建冒烟列为诚实边界。447 passed（+4）。
- **2026-08-23 09:00** W20 完成：开源发布准备。README/README_zh 三支柱定位（唯一闭环/可验证/低门槛）+ What's new 表补齐 Wave A-F 全部能力 + Quickstart 方式 0（一条命令 Docker）+ 测试章节（447 tests）+ docs/WOW_DEMO.md（4 条演示路径 + 素材缺口 + 发布前检查）。PyPI 检查：flotsam_pipeline 是正规包（0.2.0），但 setup.cfg 打包上游 ADVECTOR，发布 flotsam 需独立元数据 + 名冲突检查 —— 未执行，留待策略确认（诚实边界）。447 passed 保持。**Wave A-F 全部完成（W1-W20，W14 deferred）**。
- **2026-08-23 09:30** N4 完成：class_fate.py 逐类搁浅/归趋（W13×W10×W17 融合）。run_class_fate 逐类长期搁浅模拟（配对设计隔离类别参数效应）+ 按 fraction 加权总体曲线 + class_basin_transport 逐类输运矩阵。454 passed（+7）。验证：向岸风场下高 windage 类别搁浅严格更多（pellet 0.0 vs macro 1.0）、加权曲线逐点 = Σ fraction × 类别曲线、逐类账本 violation==0、逐类输运矩阵行和闭合、fraction 归一化、p_beach_by_class 覆盖（未知键抛错）。
- **2026-08-23 10:00** N3 完成：dynamic_basins.py 动力学盆地划分 / 拉格朗日归趋图（W17 升级）。build_fate_map 逐格示踪粒子正向平流（含 W10 搁浅）→ 三态归趋图 + fate_map_summary 份额 + basin_transport_from_fate_map 动力学输运。460 passed（+6）。验证：近岸列搁浅比例严格高于远岸列（1.0 vs 0.0）、三态份额和=1、零流场全 FLOATING、p_beach=1 近岸全 BEACHED、陆地释放点未分配。
- **2026-08-23 10:30** N2 完成：集合默认接入。A/B 评估（孪生实验 3 种子 × 40 真值点，合成剪切流场）：CRPS 集合 5.10km vs 确定性 5.13km（−0.6% 无技巧损失）、50% 可信区覆盖率 80% vs 58%（集合更诚实）、成本 +0.8s（全离线管线 1.2→2.0s，N=4）。决策：--ensemble 默认 0→4（0 显式关闭）；dry-run 预览 + --json artifacts 接线。465 passed（+5，A/B 结论固化为回归：CRPS 集合 ≤ 确定性 ×1.05）。
- **2026-08-23 11:30** N5 打包准备完成：flotsam_pipeline 自洽化。(a) vendoring numpy_advector + wind_climate + wind_era5 进包（逐字节一致）；(b) 16 处导入改包内相对导入，删除全部 sys.path→web_demo hack；(c) 隔离 wheel 构建 + pip install --target 干净目录导入 + 端到端冒烟全通过。471 passed（+6 TestPackaging：包内导入/防漂移守卫/无 hack/干净路径导入）。诚实边界：未发布 PyPI（命名/发布策略待用户决策；根 setup.cfg 仍打包上游 ADVECTOR）。
- **2026-08-23 12:00** N6 容器内冒烟完成（补齐 W19 诚实边界）：docker daemon 恢复（清理 stale backend 后重启）→ docker compose build 成功（构建时生成合成场）→ up -d 后离线闭环 13.2s exit 0、10 项产物齐全（ensemble.nc n_members=4，N2 默认集合容器内生效）、ensemble/backtrack 端点全通（归因 dominant=长江口）。N5 红利：Dockerfile 删 COPY web_demo/，重建确认容器内无 web_demo，闭环仍 17.4s exit 0，镜像 506MB。
- **2026-08-23 12:30** N1 真实浮标季节对比完成：seasonal_validation.py。真实 NOAA GDP 浮标（东海 2015，60 轨迹/14925 增量）vs W16 参数化季风：季节异常形状相关 0.582、符号一致 0.50（冬夏反转捕捉，春秋过渡偏弱）。479 passed（+8：7 合成解析 + 1 真实数据，离线自动 skip）。
- **2026-08-23 13:00** N7 完成（W14 ML 代理模型复活）：emulator.py。合成训练对（内核 predict_endpoint 生成）+ HGBR 多输出回归，特征含局部速度梯度。A/B（合成剪切流场）：代理 0.54km vs 基线 3.12km（+83%），推理 ~0.3ms/点 vs 内核 ~31ms/点（~100× 加速）。485 passed（+6）。诚实边界：代理学内核映射本身，不引入新物理；scikit-learn 可选依赖。**至此 N1-N7 全部完成。**
- **2026-08-22 15:00** 用户新方向"更长更广时空尺度的全面全栈方案" → 建立 Wave G（超广域·超长时程，G1-G5）+ 25 分钟自主迭代循环（automation-27e14816）。
- **2026-08-22 15:30** G1 完成：seasonal_fate.py 季节化长期归趋预报（W16 时变季风风 × W17 长期搁浅引擎首次耦合）。491 passed（+6）。退化性质逐位一致（零季风=稳态风）、时变消费证明（1 月向西/7 月向东）、解析方向性（夏季向岸搁浅 >0.5 vs 冬季离岸 =0.0）、120 天积分账本 violation==0、12 月情景聚合守恒、搁浅热点图计数守恒且夏季热点落近岸列。
- **2026-08-22 16:00** G2 完成：seasonal_basin_transport 季节跨盆地输运矩阵（G1 情景 × W17 输运统计）。495 passed（+4）。解析方向性先数值核算（1 月向西 6.3°/7 月向东 10°）再断言：冬夏主导 dest 严格翻转；每季行和==1；季节计数==逐月 W17 矩阵之和；四季份额极差 >0.3。
- **2026-08-22 16:30** G3 完成：coastal_beaching_flux 逐岸段年度搁浅通量（岸线污染风险产品）+ format_beaching_flux_markdown 报告段 + CLI demo。500 passed（+5）。守恒：岸段+段外==总搁浅数；方向性：夏季向岸>0/冬季离岸=0/峰值季 summer；年化标度精确（×12/月数）；demo 端到端季节输运翻转 + 通量表守恒闭合。
- **2026-08-22 17:00** G4 完成：ensemble_seasonal_fate 集合化季节归趋（G1 × W3）。504 passed（+4）。退化性质逐位一致（1 成员零扰动=确定性）；区间有序 q25≤median≤q75；敏感性先数值核算定位 windage 搁浅阈值（≈0.021 @3d）再设场景，±50% 扰动成员跨阈值 IQR=0.35>0、零扰动 IQR=0。首次断言失败（60d 饱和）→ 数值核算 → 重设场景，未放宽断言。
- **2026-08-22 17:30** G5 完成：控制台季节归趋视图（全栈呈现）。508 passed（+4）+ node 前端断言 116→137。后端 GET /api/run/{key}/seasonal-fate（镜像 backtrack 模式，归档 currents.nc + manifest 按需计算 ~0.5s，岸段自动南北划分，404/422 校验）；前端 SEASONAL FATE 面板（describeSeasonalFate 纯函数 + 四季份额条形 + 岸段通量 + 诚实边界透传）；live 冒烟真实 yangtze 运行物理合理（冬季向南输运 south 段 852 主导，守恒 true）。**Wave G（G1-G5）全部完成。**
- **2026-08-22 18:00** Wave G 清空 → 循环自动选取新方向，建立 Wave H（动力学 × 季节融合）。H1 完成：季节化动力学归趋图（G1 季节风 × N3 拉格朗日归趋图）。512 passed（+4）。build_fate_map 加 start_unix 参数（向后兼容逐位一致）；seasonal_fate_maps 逐月归趋图；seasonal_fate_map_diff 翻转诊断。方向性先数值核算：冬季离岸 0 搁浅全 FLOATING、夏季向岸 171/187 BEACHED、翻转份额 0.914、方向全 FLOATING→BEACHED。
- **2026-08-22 18:30** H2 完成：季节动力学输运（G1 情景 × N3 归趋图 dest × G2 聚合）。516 passed（+4）。basin_labels_at 最近邻查询 helper（N3 重构复用，6 项回归全绿）；seasonal_dynamic_transport 粒子终点动力学分类。方向性先数值核算：冬季 dest=floating 1.0 / 夏季 dest=beached 1.0，主导 dest 严格翻转，对比度 1.0；每季行和==1、计数==粒子总数。修复：无情景月份季节跳过（与 G2 一致）。**Wave H（H1-H2）全部完成。**
- **2026-08-22 19:00** Wave H 清空 → 循环自动选取新方向，建立 Wave I（亚盆地空间聚类）。I1 完成：归趋图亚盆地聚类（FLOATING 终点纯 numpy k-means，k-means++ 初始化 + Lloyd 迭代，局部切平面 km，无 sklearn 依赖）。521 passed（+5）。退化 k=1 单簇；解析可分（零流场 k=2 沿经向干净分裂，每列同标签、切换一次、簇中心落 1/4 与 3/4 经度）；同 seed 逐位一致；混合三态场结构/份额守恒；n_clusters=0 → ValueError。
- **2026-08-22 19:30** I2 完成：亚盆地季节对比（I1 聚类 × H1 季节归趋图）。525 passed（+4）。seasonal_subbasin_comparison：逐月聚类 + FLOATING 终点均值 + 跨月最近邻贪心配対质心位移。方向性先数值核算：夏季向岸东风 → 终点均值 7 月 ~122.6° > 1 月 ~121.1° 东移，配对质心位移 >50km（核算 ~140km）；零季风退化位移≈0；同 seed 逐位一致；全搁浅月 NaN 不崩溃。**Wave I（I1-I2）全部完成。**
- **2026-08-22 20:30** Wave J 建立（年际变率·多年归趋）。J1 完成：interannual_amplitude（确定性年际指数，前缀一致）+ multiyear_seasonal_fate（逐年×逐月季节归趋，季风振幅 ×(1+eps·a(y))，逐年搁浅份额/年际 CV/极端年）。531 passed（+6）。eps=0 退化与 G1 逐位一致（1 月，闰年 doy 边界已注明）；变率场景按 G4 纪律重设计（7 月全饱和 → 改 1 月冬季风对抗气候风，annual=[0,0,0.975,1.0]）并加方向性断言 corr(amps, annual)<−0.8；逐年逐月守恒 violation==0；同 seed 逐位一致。
- **2026-08-22 21:00** J2 完成：多年归趋气候态产品（multiyear_fate_climatology + markdown 报表）。537 passed（+6）。均值/SEM/分位数与 numpy 公式逐位一致；前缀一致验证（6 年前 3 年 == 3 年运行）；逐月气候态与情景逐位一致；非法分位数 422 式拒绝。**Wave J（J1-J2）全部完成。**
- **2026-08-22 21:30** Wave K 建立（多年空间气候态 + 全栈接入）。K1 完成：multiyear_beaching_climatology_map（J1 × 空间网格化：逐格多年均值/分位区间/峰值年/年际 CV）。542 passed（+5）。守恒与独立核算逐位相等；n_years=1 退化；逐格统计与 numpy 逐位一致；方向性数值预验证（强冬季风年搁浅 0、弱年近岸 59/60 → 峰值年 ∈ 弱年集）；grid_res=0 拒绝。
- **2026-08-22 22:00** K2 完成：控制台多年归趋端点 + 前端面板（全栈接入）。546 passed（+4），mjs 断言 137→156 全绿（+19）。GET /api/run/{key}/multiyear-fate（n_years/eps/months/horizon 校验 422、缺 currents 404、每源粒子上限 100）；describeMultiyearFate 纯函数 + MULTIYEAR FATE 面板；真实归档 curl 冒烟 200 + 422/404 实测（双极饱和 → cv=0 为诚实物理结果）。**Wave K（K1-K2）全部完成。**
- **2026-08-22 22:30** Wave L 建立（多年岸段通量气候态）。L1 完成：multiyear_coastal_flux_climatology + markdown 报表（G3 岸段通量 × J1 年际：逐段多年均值/分位区间/峰值年/年际 CV）。551 passed（+5）。逐年守恒 True；n_years=1 退化；逐段统计与 numpy 逐位一致；方向性数值预验证（强冬季风年通量 0、弱年 300-492 粒/年 → 峰值年 ∈ 弱年集）。**Wave L（L1）全部完成。**
- **2026-08-22 23:00** Wave M 建立（跨盆地输运年际气候态）。M1 完成：multiyear_basin_transport_climatology（G2 输运份额 × J1 年际：逐对多年均值/分位/峰值年/CV + 主导去向稳定性众数/一致率）。556 passed（+5）。逐年矩阵与独立核算逐位一致；n_years=1 退化；逐对统计与 numpy 逐位一致；方向性数值预验证（强年 offshore→offshore=1.0、弱年 offshore→nearshore=1.0 → cv>0、一致率 0.5）；eps=0 一致率 1.0。**Wave M（M1）全部完成。**
- **2026-08-22 23:30** Wave N 建立（多年集合预报·方差分解）。N1 完成：ensemble_multiyear_fate（G4 成员扰动 × J1 年际：成员×年矩阵 + 年际/参数方差分解 variance_ratio）。561 passed（+5）。单成员退化与确定性 J1 逐位一致；方向性 A 年际主导 ratio>0.9（种子噪声 <1e-3，诚实记录成员种子扰动搁浅掷骰的固有 MC 噪声）；方向性 B 参数主导 ratio<0.1（G4 纪律重设计：7 月+东向流+4d+windage 跨阈值，start_year=2001 避闰年 doy）；同 seed 逐位一致。**Wave N（N1）全部完成。**
- **2026-08-23 00:00** Wave O 建立（多年集合方差分解控制台接入）。O1 完成：GET /api/run/{key}/multiyear-ensemble 端点 + MULTIYEAR ENSEMBLE 前端面板（describeMultiyearEnsemble 纯函数 + 方差分解条 + 主导来源标签 + 逐年中位/IQR）。564 passed（+3），mjs 断言 156→173 全绿（+17）。端点 200/404/422 全路径测试；三种主导标签（年际/参数/无）数值断言。**Wave O（O1）全部完成。**
- **2026-08-23 00:30** Wave P 建立（年代际趋势·十年际归趋）。P1 完成：multiyear_seasonal_fate 加 opt-in trend 参数（scale=1+eps·a(y)+trend·y_idx，向后兼容）+ trend_multiyear_fate 薄封装 + trend_slope 最小二乘斜率 + 两道域校验（|trend|≤1、最坏年缩放>0 防反相）。569 passed（+5）。trend=0 退化与 J1 逐位一致；方向性数值预验证（trend=+0.12 → slope=0.0433/yr、末年>首年；trend=0 对照 slope==0）；逐年逐月守恒；trend=1.5 → ValueError。**Wave P（P1）全部完成。**
- **2026-08-23 01:00** Wave Q 建立（趋势情景控制台接入）。Q1 完成：GET /api/run/{key}/trend-fate 端点 + TREND FATE 前端面板（describeTrendFate 纯函数 + 斜率%/年 + 三方向标签）。572 passed（+3），mjs 断言 173→188 全绿（+15）。端点 200/404/422 全路径（含 trend=±1.5 越界）；方向标签数值断言。**Wave Q（Q1）全部完成。**
- **2026-08-23 01:30** Wave R 建立（趋势空间化·逐格热点漂移）。R1 完成：trend_beaching_slope_map（P1 趋势 × K1 网格化：逐格搁浅计数对年份最小二乘 → slope_map + n_worsening/n_improving + 最恶化格）。577 passed（+5）。守恒与独立核算逐位相等；trend=0 退化全零；逐格斜率与 numpy polyfit 逐位一致；方向性数值预验证（逐年搁浅 [0,0,0,0,2,14] → 最恶化格近岸、无缓解格）。**Wave R（R1）全部完成。**
- **2026-08-23 02:00** Wave S 建立（趋势斜率图控制台接入）。S1 完成：GET /api/run/{key}/trend-slope-map 端点 + TREND SLOPE MAP 前端面板（describeTrendSlopeMap 纯函数 + 恶化/缓解格数 + 最恶化格坐标/斜率 + 最大/最小/非零均值斜率）。580 passed（+3），mjs 断言 188→201 全绿（+13）。端点 200/404/422 全路径（含 trend=1.5、grid_res=0/5 越界）。**Wave S（S1）全部完成。**
- **2026-08-23 02:30** Wave T 建立（趋势岸段通量斜率）。T1 完成：trend_coastal_flux_slope（P1 趋势 × L1 岸段通量：逐段年化通量对年份最小二乘 → slope + worst_segment）。584 passed（+4）。逐年守恒 True；trend=0 退化全零；逐段斜率与 numpy polyfit 逐位一致；方向性数值预验证（north 段逐年通量 [0,0,0,0,12,192] → slope=28.46 粒/年²、worst_segment=north；south 段全零）。**Wave T（T1）全部完成。**
- **2026-08-23 03:00** Wave U 建立（趋势岸段通量斜率控制台接入）。U1 完成：GET /api/run/{key}/trend-flux-slope 端点 + TREND FLUX SLOPE 前端面板（describeTrendFluxSlope 纯函数 + 逐段斜率 + 最恶化段 ⚠ 标记）。587 passed（+3），mjs 断言 201→214 全绿（+13）。端点 200/404/422 全路径（含 trend=1.5 越界）。**Wave U（U1）全部完成。**
- **2026-08-23 03:30** Wave V 建立（趋势跨盆地输运斜率，M1 × P1 融合，趋势交叉产品矩阵最后一块）。V1 完成：trend_basin_transport_slope 库层（逐 (origin,dest) 份额最小二乘斜率 + 增强/减弱对排序 + worst_pair + 首尾年主导去向翻转）。593 passed（+6）。诚实记录两处实现偏差（label 参与逐源种子致方向性数值 ±0.145238→±0.128571；polyfit 浮点噪声加 1e-12 平带容差）。
- **2026-08-23 04:00** V2 完成：GET /api/run/{key}/trend-basin-slope 端点（盆地自动四分 nw/ne/sw/se）+ TREND BASIN SLOPE 前端面板（describeTrendBasinSlope 纯函数 + 逐对斜率降序 + ↑增强/↓减弱/·平三态标签 + 主导去向翻转首年→末年）。596 passed（+3），mjs 断言 214→240 全绿（+26）。端点 200/404/422 全路径（含 trend=1.5 越界）。**Wave V（V1+V2）全部完成。**
- **2026-08-23 04:30** Wave X 建立（极值统计·重现期风险，编号 X 跳过 W 避免与历史 W1-W20 冲突）。X1 完成：return_period_risk 库层（T 年一遇搁浅份额 = 年样本 (1−1/T) 经验分位 + Weibull 绘图位置超越概率 + T>N 外推标记）。604 passed（+8）。
- **2026-08-23 05:00** X2 完成：GET /api/run/{key}/return-period-risk 端点（return_periods 逗号列表校验，默认 2,5,10,20）+ RETURN PERIOD RISK 前端面板（describeReturnPeriodRisk 纯函数 + 重现期水平 % + 样本内/外推标签 + 逐年 Weibull 超越概率 + 观测最大/最差年）。607 passed（+3），mjs 断言 240→264 全绿（+24）。端点 200/404/422 全路径（含 return_periods=0.5/abc 越界）。**Wave X（X1+X2）全部完成。**
- **2026-08-23 05:30** Wave Y 建立（输运路径熵·可预测性，概率信息论产品层）。Y1 完成：transport_path_entropy 库层（逐 origin Shannon 熵 + 活跃 dest 归一化 + most/least predictable origin）。614 passed（+7）。
- **2026-08-23 06:00** Y2 完成：GET /api/run/{key}/transport-entropy 端点（basins 自动四分）+ TRANSPORT ENTROPY 前端面板（describeTransportEntropy 纯函数 + 逐 origin 熵升序 + 最可预测 ⚑/最弥散 ⚠ 标记）。618 passed（+4），mjs 断言 264→286 全绿（+22）。端点 200/404/422 全路径。**重要：Y2 测试暴露并修复 seasonal_basin_transport._aggregate 潜在真实 bug（fractions 字典推导误用泄漏裸变量 o 作行和分母，多 origin 行和不等时份额行和≠1），新增 TestBasinTransportRowSumInvariant 回归锁定。** **Wave Y（Y1+Y2）全部完成。**
- **2026-08-23 06:30** Wave Z 建立（年际熵变率·可预测性漂移，Y1 × J1/P1，信息论 × 长时间尺度首个交叉产品）。Z1 完成：interannual_entropy_trend 库层（逐年输运路径熵 + 逐 origin 熵斜率 + most_dispersing_origin）。623 passed（+5）。
- **2026-08-23 07:00** Z2 完成：GET /api/run/{key}/entropy-trend 端点（basins 自动四分）+ ENTROPY TREND 前端面板（describeEntropyTrend 纯函数 + 逐 origin 熵斜率降序 + ↑趋弥散/↓趋集中/·稳定三态标签）。626 passed（+3），mjs 断言 286→306 全绿（+20）。端点 200/404/422 全路径（含 trend=1.5 越界）。**Wave Z（Z1+Z2）全部完成。**
- **2026-08-23 07:00** 用户提出落地诉求（真实海洋/水网精准预测可信度、统计数据支持、真实实验、价值叙事闭环、开源宣传、合作对象、深圳扶持）。盘点结论：内核解析基准 6/6 + 75 条真实 NOAA GDP 浮标 × HYCOM 24h 验证战役（中位技巧 0.225，黑潮最好 0.558/加州流最差 −0.273，加风拖累）已有；**最大缺口 = 季节/年际/趋势/搁浅产品族未经真实数据验证、浮标≠塑料的 windage 系统偏差未量化、无搁浅 vs 真实海滩垃圾验证、无真实投放-回收闭环**。下一 Wave 转向真实数据验证（Wave AA）。
- **2026-08-23 08:00** **收尾（用户指令）**：① 每 25 分钟自主迭代 cron 已删除（automation-27e14816 活跃实例 + automation-5d0dc86b 旧副本，CronList 确认列表为空；删除后的一次触发为删除前已入队的派发，非残留任务）。② 新增 `docs/HANDOVER.md` 交接文档：项目定位、现状数字（626 passed / mjs 306 / 解析基准 6/6 / 160+ 本地提交未 push）、能力地图（天气→季节→年际→年代际→信息论五层）、可信度分层（强证据 vs 未验证缺口的诚实版）、下一步建议（Wave AA windage 敏感性真实验证战役，可行性已勘察：ERDDAP 4.4s 可拉浮标 / HYCOM 缓存 2.1GB / ERA5 可达）、工程纪律、关键入口、落地合作备忘。③ 本文件头部标注循环已停止 + 基线更新为 626 passed。**项目移交下一位开发者，入口 = docs/HANDOVER.md。**
- **2026-08-23（接手后）** **Wave AA1 完成**：windage 敏感性扫描验证核心
  （sweep_windage / run_windage_sweep / render_windage_report /
  render_windage_figure / CLI --windage-sweep）+ TestWindageSweep 10 项
  （解析锚点 + 孪生恢复 + 退化 + 确定性 + 离线编排全路径 + 报告/图渲染）。
  636 passed（626 + 10）。真实战役落地：6 海域 × 6 档 × 75 条真实 GDP
  浮标（HYCOM 1/12° + ERA5 风全源命中）→ 全局最优 windage 0.5%（合并
  中位技巧 0.225，与 0% 持平；1% 起单调下降，5% 至 −0.423）；5/6 海域
  纯洋流最优，北大西洋漂流偏好 1%。浮标近零 windage 敏感性 = 15m 拖伞
  效应的直接量化（drifter-fit 最优 0–0.5% vs 塑料文献 0.5–5%）。产出：
  pipeline_output/windage_sweep_report.md + windage_sweep_figure.png +
  README 验证段落更新。**Wave AA（AA1）完成，基线 636 passed。**
- **2026-08-23（接手后）** **Wave AB 完成**：搁浅预测 vs 真实海滩垃圾监测
  （交接任务 #2）。AB1 `beach_litter_io.py`（OSPAR ODIMS WFS 免登录接入，
  6 测试含在线实测）；AB2 `beaching_validation.py`（逐岸段/逐海滩搁浅风险 +
  Spearman 评分 + 纯 numpy p 值，11 测试，方向性探针预验证 80%/57%）；
  AB3 真实战役（OSPAR Southern North Sea 2024 12 海滩 × HYCOM 2024-06
  14d → 均匀离岸 1200 粒 → **Spearman ρ=−0.113, p=0.727, n=12 不显著**，
  三种子 + 释放区敏感性诊断确认负结果稳健）。科学结论（诚实负结果）：
  均匀离岸代理源无法复现南海海滩垃圾空间排序——该海域垃圾以本地/河流/
  沿岸短程源为主，与"开阔洋输运+搁浅"模型口径物理错位；闭合需逐岸段/
  逐河口源解析释放（后续 Wave）。产出：beaching_validation_report.md +
  figure + README/HANDOVER 同步。658 passed（636 + 22）。**Wave AB
  （AB1-AB3）完成，基线 658 passed。**
- **2026-08-23（接手后）** **Wave AC 候选探针（假设生成性，未实现）**：
  AB 负结果的翻正路径 = 源解析释放。探针（非正式战役，未写测试/未实现）：
  南海域 5 河口（莱茵/斯海尔德/埃姆斯/威悉/易北，释放点偏移到最近海洋格）
  各 300 粒 × 336h × p_beach=1 → 搁浅 575/1500（38%，远高于均匀离岸 8%）。
  **多季节稳健性探针**：6 月窗口 Spearman **ρ=−0.580, p=0.048**；1 月窗口
  **ρ=−0.527, p=0.078**（搁浅率 48%）——两季均显著/近显著为负，**排除
  "单一 6 月窗口假象"的解释**。模型把河流塑料路由到 NL003/DE002/DE005/
  DE008（河口近岸），观测高值却在 DE007/NL001/DE001/DE006。
  **解读（诚实，跨季节稳健）**：均匀离岸源（AB，ρ≈0 不显著）与源解析
  河流源（AC 探针，ρ≈−0.55 显著负）**两种源假设都无法复现** Southern
  North Sea 海滩垃圾的空间排序。该海域垃圾空间格局很可能由**本地丢弃/
  波浪-潮汐向岸输运（模型无此过程）/历史累积/清理活动**主导，而非 14 天
  窗口表层流输运结构。这是完整的、可辩护的科学陈述，不应通过"折磨数据"
  （反复调参直到正相关）伪造正技巧。若后续正式立项 Wave AC，须先写测试、
  明确以"复现观测排序"为通过判据，且诚实接受可能仍为负结果。
- **2026-08-23（接手后）** **Wave AD 完成（交接任务 #3/#4，文档+素材，无新代码）**：
  ① **AD1 合作提案**：`docs/FIELD_EXPERIMENT_PROPOSAL.md` — 小规模真实
  投放-追踪-回收实验设计（目标海域 criteria-driven：首选长江口—舟山，
  备选北海南部/黑潮开阔洋面；windage 差分标定法 = 同址参照浮标 + 待标定
  塑料物，v_obj − v_drifter ≈ w·v_wind，不依赖流场绝对精度；4 类投放物对齐
  particle_classes.py 先验 0.1/0.5/1/3%；追踪采样 5-15min GPS × ≥48h × ≥3 风况
  窗口；回收口径 = 回收率 + 预测命中率 + 实测 windage 分布 + 搁浅对照；
  数据回流复用 POST /api/run/{key}/upload 的 observations/v1 契约，零新增代码）
  + 分机构谈判要点（TOC/NOAA AOML/国内打捞执行机构）+ 通过判据（含诚实
  负结果条款）。所有引用数字溯源 §2 证据基线表。② **AD2 W20 素材补齐
  （本地可完成部分）**：`scripts/make_hero.py` → `docs/assets/hero.png`
  （1600×1000 蓝图风格，真实 evolution.nc 概率场 + 2 回收区 + 10 架次航迹 +
  遥测面板）；`scripts/make_demo_gif.py` → `docs/assets/demo_evolution.gif`
  （43 帧 × ~625ms ≈ 30.4s，8 切片概率场时序插值动画 + 末段回收区淡入 +
  时间轴进度条；诚实边界：数据驱动等价动画，非屏幕录制，反向溯源交互仍需
  人工补录）；`docs/assets/sample_report.pdf`（render_run_pdf 对真实
  pipeline_output 渲染，4 页蓝图风格，51.8KB）。素材均经魔数/尺寸/帧数/
  页数程序化验证（不读图）。**未做（依赖 push，与"绝不 push"铁律冲突，
  留待用户决策）**：README 顶部嵌入 hero/GIF、GitHub Release tag。
  回归未变 **658 passed**（本 Wave 无代码改动，仅文档/素材/脚本）。
- **2026-08-23（接手后）** **Wave AE 完成（提案 §7 衔接点代码化）**：
  ① AE1 `windage_field_experiment.py`：windage 差分拟合（参照浮标扣流场项，
  不依赖流场绝对精度）+ 多物体 campaign 逐类聚合；解析往返恢复已知
  windage 至机器精度（~1e-14）。② AE2 `recovery_records.py`：回收记录
  schema v1（提案 §3.4 字段表）+ 分类别回收率 + top-Y% 预测命中率 +
  二项精确双尾 p（纯 numpy）+ 实测 vs 文献先验对照。18 项新测试
  （8 AE1 + 10 AE2）全部探针预验证后写死断言。全量回归 **676 passed**
  （658 + 18）。第三个衔接点（单物体轨迹 vs 搁浅概率场评分）需真实
  搁浅事件才有验证意义，留待实验数据到位。
- **2026-08-23（接手后）** **Wave AF 完成（提案 §7 收尾）**：① AF1
  `beaching_trajectory_validation.py`：单投放点搁浅足迹 + 观测落点评分
  （prob_at_obs/percentile/separation_km/in_footprint），孪生方向性验证
  （命中 percentile 62.5/分离 8.6km vs 未命中 0/156.7km）。② AF2 控制台
  新增 recovery-template/recovery-upload 端点（API 端点实测 32→34），回收记录归档 +
  分类别回收率摘要。③ AF3 PDF 报告 FIELD RECOVERY 页（recovery_records.json
  存在时 5 页，损坏跳过）。字体覆盖守卫生效 → 按 font_subset.py 流程重建
  打包子集（442 CJK 字符）。14 项新测试（6+6+2）。全量回归 **690 passed**
  （676 + 14）。提案 §7 六衔接点四个就绪，仅剩 windage 回填与真实报告
  集成待实验数据。
- **2026-08-23（接手后）** **Wave AG 完成（AE/AF 工具串联）**：
  `experiment_analysis.py` 一键分析编排器 — 实验包契约
  `flotsam.experiment-package/v1`（模板生成器）→ windage 差分拟合（含
  DEFAULT_CLASSES 先验对照）→ 回收率 → 命中率 → 搁浅对照，缺失输入诚实
  跳过；markdown 报告渲染（honest_boundary 透传）；CLI --template/
  --package/--field-nc/--out。8 项集成测试（合成包端到端数值锁定：
  film 2.1%/macro 3.2%、回收率 75%、命中 2/3 p=0.208；搁浅对照分支
  真实执行）。全量回归 **698 passed**（690 + 8）。缺口 3 本地侧全部
  就绪，只欠外部合作执行。

---

## Wave AE — 真实投放实验分析工具链（提案 §7 衔接点代码化，2026-08-23）

> 性质：把 AD1 提案 §7 承诺的三个代码衔接点中**可本地完成**的两个实现为
> 已测试模块，使合作方一给数据即可立即分析（第三个"单物体轨迹 vs 搁浅
> 概率场评分"需要真实搁浅事件才有验证意义，留待实验数据到位）。

### AE1 · windage 差分拟合 — `done` ✅

- **产物**：`flotsam_pipeline/windage_field_experiment.py`
  - `fit_windage_differential`：单物体 vs 参照浮标轨迹，共同时间格点上
    速度差分 → 沿风向投影 → 逐段 w 中位拟合。流场项被参照浮标实时扣除，
    **不依赖流场模型绝对精度**（提案 §3.2 差分法）。风弱段（|v|<0.5 m/s）
    剔除；报告平均分离距离（流场剪切污染指标）；honest_boundary 标注
    同址假设/无 Stokes/GPS 噪声三条边界
  - `fit_windage_campaign`：多物体 × 多投放组批量拟合，逐类别中位 +
    四分位 + 件数聚合，输出可直接回填 `particle_classes.py` 的修正值
- **验证**（TestWindageFieldExperiment 8 项，全部探针预验证后写死）：
  东向/北向解析往返恢复已知 windage（误差 ~1e-14，机器精度）；弱风段
  剔除（19 段用 10 段）；全弱风 → fit=None 不虚构；窗口不重叠/风输入
  矛盾 → ValueError；wind_uv_fn 与逐段常风契约等价；campaign 2 类 × 6 件
  聚合数值（film 中位 0.0225 / macro 0.035 / 全局 0.0275）

### AE2 · 回收记录口径 + 命中率统计 — `done` ✅

- **产物**：`flotsam_pipeline/recovery_records.py`
  - `RecoveryRecord` dataclass（提案 §3.4 字段表：object_id/class/投放与
    回收时刻位置/recovery_type/condition/mass_g），构造即校验
  - `records_to_json`/`records_from_json`（schema `flotsam.recovery-records/v1`
    往返）
  - `recovery_rate_by_class`：分类别 + 总体回收率
  - `predicted_zone_mask` + `prediction_hit_rate`：top-Y% 概率区掩码 +
    命中率 + **二项精确双尾 p 值**（纯 numpy 对数空间求和，无 scipy；
    随机基线 = Y%）；丢失件不进分母（幸存者偏差已标注）
  - `windage_prior_comparison`：实测 vs 文献先验对照表（无实测 → None 不虚构）
- **验证**（TestRecoveryRecords 10 项）：校验拒绝非法记录 4 形态；JSON
  往返；schema 不匹配报错；回收率（film 0.75 / 总体 0.8）；掩码占比 ≈20%；
  聚集回收 6/8 命中 p=0.00246<0.01 显著；散布回收 0 命中 p=0.655 不显著
  （诚实负结果形态）；丢失件排除；二项 p 精确值（k=5,n=5,p=0.2 →
  2×0.2^5）；先验对照 deviation 数值
- **Evidence**：全量回归 **676 passed**（658 + 8 AE1 + 10 AE2）。探针
  纪律：所有方向性断言数值先经独立探针脚本验证（往返误差 1e-14、
  p=0.00246/0.65536 等）再写死。

---

## Wave AB — 搁浅预测 vs 真实海滩垃圾监测（交接任务 #2，2026-08-23）

> 项目"真实世界证据"缺口的第二优先项：搁浅（beaching）模型至今只有合成
> 海岸解析验证（W10），从未对照真实海滩垃圾调查。本 Wave 用 **OSPAR
> ODIMS Marine Litter Beach Monitoring 2024**（免注册 WFS API，100m 采样
> 单元带经纬度 + 调查日期 + 逐类塑料计数）验证概率搁浅模型的**相对空间
> 风险结构**——"哪段岸冲上的塑料更多"。
>
> **可行性已勘察（2026-08-23，全部实测）**：
> - OSPAR ODIMS WFS 免登录可达：`ospar_marine_litter_2024_02_001` 图层
>   570 个 100m 单元 / 175 海滩 / 7 海域，Southern North Sea（Region 3）
>   94 单元 / 25 海滩 / 4 国（德 28 / 法 44 / 荷 16 / 英 6），塑料计数
>   5–24996 件/100m，DE001（Sylt）有完整四季序列
> - HYCOM GLBy0.08 历史流场覆盖该海域（德国湾 2024-01 实测 25s 下载，
>   3h 分辨率，±0.4 m/s 合理流速），且 **42% 陆地掩码**（东侧德国海岸
>   NaN）——搁浅三态机可触发
> - 调查期 2024-02~10 落在 HYCOM 存档窗口（2018-12~2024-09）内
> - 排除项（如实记录）：NOAA MDMAP National Survey 仅候选点元数据无实测
>   丰度；ICES 门户需 Microsoft 登录；Ocean Conservancy / CSIRO 无开放
>   下载；中国沿海无公开对照数据（落地区域数据缺口，需自采或联系国内机构）

### AB1 · OSPAR 海滩垃圾数据接入（库层）— `done` ✅
- **现状**：无海滩垃圾观测数据接入；搁浅模型只有合成验证。
- **方案**：新模块 `flotsam_pipeline/beach_litter_io.py`：
  - `BeachLitterSurvey` dataclass：beach_id / beach_name / country / region /
    lon / lat（100m 单元起点十进制经纬度）/ survey_date / period /
    plastic_items（71 个 Plastic__* 计数字段求和）/ items_per_100m
  - `parse_ospar_wfs(geojson_dict) -> list[BeachLitterSurvey]`：解析 WFS
    FeatureCollection（离线可测，不依赖网络）；跳过无经纬度/无日期特征
  - `fetch_ospar_beach_litter(layer_name, region=None) -> list[...]`：在线
    拉 WFS（urllib，免登录），region 过滤（如 "3. Southern North Sea"）
  - `aggregate_by_beach(surveys) -> dict[beach_id, {...}]`：逐海滩聚合
    （平均 items_per_100m + 调查次数 + 坐标）
- **验证方案**（先写测试）：
  1. 解析：固定样本 GeoJSON（内嵌测试夹具，含 2 个真实结构特征）→ 字段
     正确、plastic_items = 71 类求和、items_per_100m = items/1（100m 单元）
  2. 过滤：无经纬度 / 无日期 / period=-1 的特征被跳过或标记（不崩）
  3. 聚合：同海滩多单元 → 平均正确、计数正确
  4. 校验：空 FeatureCollection → 空列表；非法几何 → 跳过
  5. 在线 fetch（ERDDAP 式 skip 守卫）：OSPAR 不可达时测试自动 skip
- **诚实边界**（预写）：① OSPAR 计数是"调查日现存垃圾"，含本地丢弃/
  历史累积，非"近期海漂搁浅增量"——模型对照的是**空间相对风险**，不是
  时间增量 ② 100m 单元经纬度是起点坐标，非单元中心（误差 <100m，对
  岸段聚合无影响）③ plastic_items 只计塑料类（71 类），不含橡胶/木/金属
  等其他垃圾类别。
- **Evidence**（2026-08-23）：`flotsam_pipeline/beach_litter_io.py`（新模块）
  + `TestBeachLitterIO` 6 项全绿。解析：固定夹具（按实测 174 属性结构）→
  字段正确、plastic_items=71 类求和（117，橡胶/木不计入）、DD/MM/YYYY→ISO；
  无效特征（无几何/无日期/空坐标）跳过不崩；空集合→空列表；聚合（同海滩
  多调查→平均/最大/次数正确）。在线实测（skip 守卫）：OSPAR ODIMS WFS
  免登录拉取 Southern North Sea 94 单元/25 海滩，DE001 四季序列确认。

### AB2 · 搁浅风险场 vs 观测评分核心（库层）— `done` ✅
- **现状**：`advect_with_beaching`（W10）产出逐粒子搁浅状态，但无"逐岸段
  搁浅风险"产品，也无与真实垃圾观测的评分入口。
- **方案**：新模块 `flotsam_pipeline/beaching_validation.py`：
  - `beaching_risk_by_segment(field, release_lon, release_lat, segments,
    start_time, duration_h, p_beach, ...) -> dict[seg_id, n_beached]`：
    从离岸释放区均匀释放粒子 → advect_with_beaching → 终态搁浅粒子按
    最近岸段（segment bbox）落格计数
  - `score_beaching_vs_litter(model_counts, observed_items) -> dict`：
    Spearman 秩相关（对非正态垃圾计数稳健）+ 秩一致率 + 样本数 +
    honest boundary
  - 孪生恢复测试：合成海岸 + 构造"已知高风险段"（向岸流集中处）→ 模型
    计数在该段严格更高（方向性）
  - 退化测试：无陆地掩码场 → 零搁浅；释放区全在陆地 → 零粒子
- **验证方案**（先写测试）：
  1. 孪生方向性：东海岸 + 向岸西风，西侧释放 → 东侧岸段搁浅计数 > 其他段
  2. 守恒：搁浅 + 漂浮 + 出界 == 释放总数（复用 W10 账本）
  3. 评分：完全一致排序 → Spearman=1；反向 → −1；含 NaN/零样本处理
  4. 退化：无陆地 → 全段计数 0
- **诚实边界**（预写）：① 释放源是**均匀离岸代理源**（真实垃圾源未知：
  本地/河流/远源），相关度量的是"流场+搁浅的空间结构"，不是源归因
  ② 模型粒子数 ≠ 观测件数，只比相对排序 ③ 单一代表流场窗口，不含季节
  变化（逐季对照留待 AB3 扩展）。
- **Evidence**（2026-08-23）：`flotsam_pipeline/beaching_validation.py`
  （新模块）+ `TestBeachingValidation` 11 项全绿。
  - 实现：`beaching_risk_by_segment`（bbox 岸段落格）+
    `beaching_risk_by_beach`（点海滩 haversine 最近邻分配，全覆盖无
    outside）+ `run_beaching_validation`（模型侧+评分侧编排）+
    `score_beaching_vs_litter`（Spearman 秩相关 + t 近似双尾 p 值，纯
    numpy 正则化不完全 beta 函数实现，无 scipy 依赖；n<3 诚实返回 None）。
  - 方向性（先探针预验证再断言）：东海岸 + 东向流 0.8 m/s + 向 lat=31.5
    经向收敛 → bbox 岸段中段搁浅占 80%（探针实测），点海滩最近邻中海滩
    占 57%（探针实测）；守恒（搁浅+漂浮+出界==释放总数，W10 账本
    ledger_ok=True，段内+outside==总搁浅）；退化（无陆地掩码→零搁浅）；
    确定性（同 seed 逐位一致）；评分（一致排序 ρ=1、反向 ρ=−1、n<3→None、
    强相关 p<0.01、诚实边界透传）。
  - 实现偏差（诚实记录）：初版探针用 0.5 m/s × 72h 零搁浅（漂移距离
    1.2° 到不了 123° 海岸）→ 按 G4 纪律改 0.8 m/s × 96h + 流场时间覆盖
    加长（3→6 天），非放宽断言。

### AB3 · Southern North Sea 2024 真实战役 — `done` ✅
- **方案**：拉 OSPAR Region 3（Southern North Sea）2024 观测 + HYCOM
  历史流场（覆盖调查期代表窗口）→ 均匀离岸释放 → 搁浅风险场 → 逐海滩
  Spearman 相关 vs 观测 items/100m → 报告 + 案例图。
- **验证方案**：真实相关系数 + p 值 + 样本数（25 海滩）；对照"随机排序"
  零假设；honest boundary 齐全。
- **产出目标**：可写进 README 的"搁浅预测 vs 真实海滩垃圾"真实数字 +
  一张验证案例图。
- **诚实边界**（预写）：同 AB1/AB2；另加——25 海滩样本量有限，相关系数
  置信区间宽；OSPAR 海滩位置与模型岸段网格化存在尺度匹配误差。
- **Evidence**（2026-08-23）：`run_ospar_beaching_campaign` +
  `render_beaching_report` + `render_beaching_figure` +
  `TestOsparBeachingCampaign` 5 项全绿（离线 monkeypatch 编排：一致观测
  ρ≈1、无观测 error、报告/图渲染、错误战役行）。
  - **真实战役**（`pipeline_output/beaching_validation_report.md` +
    `beaching_validation_figure.png`）：OSPAR Southern North Sea 2024
    12 海滩（德 8 / 荷 4，域内过滤）× HYCOM GLBy0.08 2024-06-01 +14d
    历史流场（50.6% 陆地掩码）→ 均匀离岸释放 1200 粒 / 336h / p_beach=1
    → 搁浅 96 粒（8%），逐海滩最近邻分配 → **Spearman ρ = −0.113,
    p = 0.727, n = 12（不显著）**。
  - **稳健性诊断**（探针）：三种子 ρ = −0.113 / −0.007 / −0.228（均不
    显著，负结果对随机释放采样稳健）；释放区敏感性（近岸带 ρ=+0.196、
    德国湾近岸 ρ=−0.125，搁浅率升至 12-17% 但 ρ 仍在零附近）——结论对
    释放区假设稳健。
  - **科学结论（诚实负结果）**：均匀离岸代理源**无法复现** Southern
    North Sea 海滩垃圾的空间排序。与物理预期一致：该海域海滩垃圾以
    **本地丢弃/河流输入/沿岸流短程输运**为主（OSPAR 高值海滩 DE007=362、
    NL001=340 items/100m 多邻近河口/人口密集岸段），而非开阔洋面远距离
    海漂。单一 14 天流场窗口 + 均匀离岸源度量的是"开阔洋输运+搁浅"结构，
    与"沿岸存量"观测口径不匹配。**这不是模型 bug，而是源假设与观测口径
    的物理错位**——闭合它需要逐岸段/逐河口的源解析释放（而非均匀离岸），
    属后续 Wave 工作。此负结果已如实写入报告与 README（不虚构正技巧）。
  - 全量回归 **658 passed**（636 + 6 AB1 + 11 AB2 + 5 AB3）。

---

## Wave AD — 真实投放-追踪-回收实验设计 + 合作提案 + W20 素材补齐（交接任务 #3/#4，2026-08-23）

> 性质：**文档 + 素材 Wave，无新管线代码**。目标：把"无真实投放-回收闭环
> 证据"（可信度分层最大缺口）转化为可直接对接执行方的提案；同时补齐
> WOW_DEMO.md 中不依赖 push 的素材。实验**执行**依赖外部合作，本 Wave
> 只完成"可谈判"状态。

### AD1 · 实验设计 + 合作提案 — `done` ✅

- **产物**：`docs/FIELD_EXPERIMENT_PROPOSAL.md`（v0.1 草案）。
- **设计要点**：
  - **目标海域**（criteria-driven）：首选长江口—舟山（旗舰演示区 + 国内
    执行方便利 + 舟山搁浅岸段；诚实边界：潮差大/浑浊/近岸分辨率不足，
    缓解 = 投放点选舟山以东 + 差分法扣流场项）；备选北海南部（已有 OSPAR
    管线，但 AB/AC 负结果区，实验目的须明确为"单物体轨迹搁浅预测"）、
    黑潮/湾流开阔洋面（Wave AA 技巧最高，纯 windage 标定最优，无搁浅分量）。
  - **windage 差分标定**（核心创新）：同址同刻布放参照浮标（windage≈0）
    + 待标定塑料物，`w ≈ [(v_obj − v_drifter)·v̂_wind]/|v_wind|`，流场项被
    参照浮标实时扣除，**不依赖流场模型绝对精度**，直接闭合 Wave AA 留下的
    浮标→塑料偏差缺口。4 类投放物对齐 `particle_classes.py` 先验
    （颗粒 0.1% / 薄膜 0.5% / 碎片 1% / 大件 3%），每类 ≥5 件 × ≥3 风况窗口。
  - **追踪采样协议**：GPS 5-15min × ≥48h（目标 72h）；同步 ERA5/实测风；
    每定位点可表示为 observations/v1（count=1, drone_id=object_id）→
    直接走现有 `POST /api/run/{key}/upload`，**数据回流零新增代码**。
  - **回收口径**：回收率（分类别）+ **预测命中率**（落在模型 top-Y% 概率格
    内被回收的占比，支撑回收规划现实有效性）+ 实测 windage 分布（回填
    particle_classes.py）+ 搁浅时刻/位置 vs 预测概率场。
  - **通过判据含诚实负结果条款**：命中率不高于随机基线则如实记录并修正
    模型（与 AB/AC 处理一致）。
  - **分机构谈判要点**：TOC（共用船时/许可 + 联合署名 windage 实测）、
    NOAA AOML（参照浮标硬件 + drifter/debris 分离经典问题）、国内打捞/
    研究所/高校（执行船时 + 真实回收数据 + 先科研合作后谈扶持）。
- **Evidence**：提案 §2 证据基线表全部溯源本仓库已验证产物
  （benchmark_scorecard / validation_campaign_report / windage_sweep_report /
  beaching_validation_report / particle_classes.py / observation_io.py）。

### AD2 · W20 素材补齐（本地可完成部分）— `done` ✅

- **产物**（均程序化验证：魔数/尺寸/帧数/页数，不读图）：
  - `docs/assets/hero.png`（1600×1000 PNG，127.8KB）：`scripts/make_hero.py`
    从真实 `pipeline_output/`（evolution.nc 最终时刻概率场 + recovery_plan
    2 回收区 + mission_plan 10 架次航迹 + manifest 源）渲染蓝图风格 hero +
    遥测面板（决策轮次/架次/航程/质量覆盖/确认回收份额/验证基线数字）。
    CJK 用系统完整字体（Arial Unicode MS；打包子集字体缺 16 字形，PNG 烘焙
    场景不需要跨平台一致性——与 report_pdf 的 PDF 场景取舍相反，已注释说明）。
  - `docs/assets/demo_evolution.gif`（1280×800，43 可寻址帧，总时长 30.4s，
    551.8KB）：`scripts/make_demo_gif.py` 把 evolution.nc 8 切片做时序线性
    插值动画（每切片间 6 插值帧）+ 末段 6 帧停留展示回收区淡入 + 时间轴
    进度条。PIL optimize 将末段相同帧合并为 1 帧长时长（4370ms），视觉等价。
    **诚实边界**：数据驱动等价动画，非控制台屏幕录制；"新运行→反向溯源"
    交互录屏仍需人工补录（WOW_DEMO 已标注）。
  - `docs/assets/sample_report.pdf`（%PDF-1.4，4 页，51.8KB）：
    `render_run_pdf('pipeline_output')` 对真实演示运行渲染（摘要/分布场/
    演化/被动回收 4 页）。
- **未做（依赖 push，与"绝不 push"铁律冲突）**：README 顶部嵌入 hero/GIF、
  GitHub Release tag + release notes。留待用户决策发布策略后执行。
- 回归未变 **658 passed**（无代码改动）。

---

## Wave AF — 搁浅轨迹对照 + 回收记录控制台/PDF 集成（提案 §7 收尾，2026-08-23）

> 性质：把提案 §7 剩余的可本地完成衔接点全部闭合。至此提案 §7 六个衔接点
> 中四个就绪（追踪回流/windage 拟合/回收记录/搁浅对照工具），仅剩两个
> 待真实数据（windage 回填、回收记录进真实报告——后者工具已就绪，只欠数据）。

### AF1 · 单物体搁浅轨迹 vs 模型搁浅足迹评分 — `done` ✅

- **产物**：`flotsam_pipeline/beaching_trajectory_validation.py`
  - `beaching_footprint`：单投放点释放 n 粒子（jitter 抖动避免数值退化）
    → advect_with_beaching → 搁浅粒子位置网格化为概率场（归一化）
  - `score_observed_beaching`：观测搁浅落点 vs 足迹 → prob_at_obs /
    percentile（非零格分位）/ separation_km（最近模型搁浅粒子）/
    in_footprint；无搁浅足迹时 percentile/separation=None 不虚构
- **验证**（TestBeachingTrajectoryValidation 6 项，探针预验证后写死）：
  均匀东向流 + 大抖动释放带 → 足迹沿海岸展开（212/600 搁浅，≥5 非零格）；
  孪生方向性：观测在释放带中心海岸 → in_footprint=True、percentile 62.5、
  分离 8.6km；观测在带外远南 → in_footprint=False、分离 156.7km；离岸流
  无搁浅 → None 统计；同种子逐格一致
- **诚实边界**：单释放点足迹（非全海域风险场）；足迹按固定 duration_h
  积分，真实搁浅时刻偏离会增大分离距离；网格分辨率影响平滑度

### AF2 · 回收记录控制台上传端点 — `done` ✅

- **产物**：`web_console/app.py` 新增 2 端点（API 端点实测 32 → 34；
  旧文档"31 端点"为过期计数，已按实测修正）
  - `GET /api/run/{key}/recovery-template`：回收记录上传模板
    （flotsam.recovery-records/v1 + 字段说明）
  - `POST /api/run/{key}/recovery-upload`：校验 + 归档
    `recovery_records.json` + 回收率摘要（分类别）；latest → 409（检查先于
    _run_dir 解析）；非法 schema/记录 → 422；回收记录是结果数据非观测，
    无 replay_command
- **验证**（TestConsoleRecoveryUpload 6 项）：模板字段、上传归档 + 摘要
  数值（3 记录/2 回收/1 丢失/率 2/3，film 0.5/macro 1.0）+ 文件往返、
  坏 schema 422、坏记录 422（带索引定位）、latest 409、未知运行 404

### AF3 · PDF 报告投放回收页 — `done` ✅

- **产物**：`report_pdf.py` 新增 `_page_field_recovery`（投放/回收位置图 +
  分类别回收率表 + 记录清单 + 诚实边界）；`_load_run_data` 读取
  `recovery_records.json`（损坏文件跳过不阻塞）；页面序列在 PASSIVE
  RECOVERY 后追加 FIELD RECOVERY（仅数据存在时）
- **验证**（TestReportPdfFieldRecovery 2 项）：有回收记录 → 5 页；
  损坏 JSON → 跳过回收页退回 4 页
- **字体子集重建**：新页面中文词汇超出打包子集 → 字体覆盖守卫测试
  （TestBundledCjkFont）如期失败 → 按 `font_subset.py` 文档流程下载完整
  Noto Sans SC 源字体重建子集（442 CJK 字符，166KB，--check 全覆盖）。
  这是守卫测试设计目的的正确兑现（改文案 → 重建子集 → 测试转绿）
- **Evidence**：全量回归 **690 passed**（676 + 6 AF1 + 6 AF2 + 2 AF3）。

---

## Wave AG — 投放实验一键分析编排器（AE/AF 工具串联，2026-08-23）

> 性质：把 AE/AF 的分散工具串成合作方"一条命令跑完"的入口，弥合
> "工具链存在"与"合作方可运行"之间的差距。至此缺口 3 的本地侧全部就绪。

### AG1 · experiment_analysis 编排器 + CLI — `done` ✅

- **产物**：`flotsam_pipeline/experiment_analysis.py`
  - 输入契约 `flotsam.experiment-package/v1`（`make_package_template`
    生成空模板）：tracks（AE1 契约）+ recovery_records（AE2 schema 内嵌）
    + probability_field（可选，命中率用）+ beaching_observations（可选，
    需 --field-nc）+ meta
  - `analyze_experiment`：编排 windage 差分拟合（含 DEFAULT_CLASSES 先验
    对照）→ 回收率 → 命中率 → 搁浅对照；**缺失输入的部分诚实跳过**
    （skipped 列表标注原因，不用代理数据冒充）
  - `render_experiment_report`：markdown 报告（windage 实测 vs 先验表 /
    回收率表 / 命中率 + 显著性 / 搁浅对照表 / 跳过项 / 诚实边界），
    AE/AF 各模块 honest_boundary 原样透传
  - CLI：`python -m flotsam_pipeline.experiment_analysis --package pkg.json
    [--field-nc currents.nc] [--top-pct 20] [--out report.md]`，
    `--template` 打印空模板
- **验证**（TestExperimentAnalysis 8 项，探针预验证后写死）：模板 schema；
  坏 schema 报错；合成包端到端数值锁定（film 中位 2.1% / macro 3.2% /
  偏差 +1.6%/+0.2% / 回收率 75% / 命中 2/3 p=0.208 不显著——诚实展示
  小样本形态）；无概率场 → 命中率诚实跳过且其余分析正常；报告章节齐全；
  CLI --template 与 --package --out 双路径；坏包 exit 1；
  beaching_observations + --field-nc 搁浅对照分支真实执行（n_beached>0、
  分离 8.6km）
- **Evidence**：全量回归 **698 passed**（690 + 8）。

---

## Wave AH — 生态整合基础（2026-08-23，用户方向）

> 性质：把 `docs/ecosystem_evaluation.md` 的选型结论落地为代码与文档——
> 补齐"借鉴了什么、以何种许可证方式使用"的诚实标注（发布前置条件），
> 并用生态位补三个工程 gap：Stokes 单点脆弱依赖、windage 先验无溯源、
> 内核无独立实现对照。铁律全程执行：探针预验证 → 测试 → 实现 → 回归。

### AH0 · README 技术借鉴致谢章节 — `done` ✅

- README.md 新增 "Attribution & technical lineage" 表 + README_zh.md 中文
  镜像章节：ADVECT(MIT, vendored) / Parcels(MIT, 独立依赖 oracle，
  不复制其代码) / plasticparcels(MIT, 移植参考) / OpenDrift(**GPL-2.0,
  零代码复用**——只借 tabularised stokes 与 Leeway 分类学两个思想) /
  PyGNOME(CC0, 思想) / Delft3D·SCHISM·FVCOM(AGPL, 仅外部引擎
  NetCDF 进程边界)。windage 先验逐类引用 Allen & Plourde 1999 /
  Breivik et al. 2011 / Novelli et al. 2017；Stokes 比值引 Rascle &
  Ardhuin 2013。发布时该表即许可证审计材料。

### AH2 · Stokes 风查表降级 — `done` ✅

- **产物**：`flotsam_pipeline/stokes_fallback.py`
- **方法**（OpenDrift 思想，解析化简自实现）：PM 充分发展海况
  Hs=a·U10², Tp=b·U10 → 代入既有 stokes_speed_ms 物理 → 闭式
  u_s = K·U10，K=4π³a²/(g·b³)=0.013724（≈1.37% 风速），方向对齐风矢。
- **探针预验证**：单调性 (1–30 m/s)；比值恒定且落在 Rascle & Ardhuin
  (2013) 全球比值带 1–3%；真实波参交叉量级一致 (Hs=2,Tp=8→0.0988 vs
  fallback@U10→0.1372)；方向对齐实现正确。
- **接线**：`run_pipeline.py` 波浪获取失败分支新增降级路径
  （默认开，`--no-stokes-fallback` 恢复旧行为），meta 标注
  `stokes_source="wind-table"`，打印诚实提示。
- **验证**（TestStokesWindFallback 7 项）：公式数值锁定；零/负风为零；
  单调；比值带；方向对齐；静风零输出；FALLBACK_META 含 PM 方法/
  充分发展假设/fetch 诚实边界/GPL 借鉴声明。
- 诚实边界：充分发展假设在近岸小风区海域偏离；这是量级保持降级，
  正式路径仍是真实波浪数据。

### AH3 · 先验溯源升级 — `done` ✅

- **产物**：`flotsam_pipeline/particle_classes.py` 增量改造：
  `ParticleClass` 新增 `windage_range`（文献区间）与 `provenance`
  （文献溯源）字段（带默认值，旧构造调用不变）；DEFAULT_CLASSES 四类
  全部补齐区间+溯源（代表值不变——回归保护）；新增 `GLOBAL_WINDAGE_BOUNDS`
  与 `prior_table()`（可 JSON 序列化展示行）；`validate_classes` 对声明
  区间的类别做越界校验并在重构对象时透传新字段。
- **验证**（TestParticleClassProvenance 6 项）：每类有溯源且 windage 在
  声明区间内；全表区间落在 0.05%–5% 文献总界内；越界报错；
  prior_table 字段齐全可序列化；代表值不变断言；旧位置参数构造兼容。
- 诚实边界：仍是"类别平均"工程先验，最终由投放实验实测闭合
  （FIELD_EXPERIMENT_PROPOSAL §3.4）。

### AH4 · Parcels oracle 交叉验证骨架 — `done` ✅

- **产物**：`flotsam_pipeline/oracle_crossval.py`
- 双模式：(1) **dt-convergence**（离线恒可用）同内核 dt vs dt/n 对照；
  (2) **parcels-crossmodel**（可选依赖，setup.cfg [verify] extra 已含
  parcels>=3.0）：从 CurrentField2D 存储数组重建 A-grid FieldSet，
  AdvectionRK4 作参考解，与 numpy Taylor-2 同抖动起点对照。
  `backend="auto"` 自动选择，强制 parcels 缺失时 ImportError 诚实失败
  （不静默降级）。
- **探针预验证**（50 粒子 × 12h 合成场，numpy↔Parcels RK4 分离）：
  线性剪切 dt1800 中位 0.091 km / dt600 0.025 km；非线性 sin 调制场
  dt1800 0.120 km / dt600 0.040 km —— 加密 3× 收敛 ~3×（二阶方向），
  12h 分离 <0.12 km。
- **验证**（TestOracleCrossvalOffline 6 项 + TestOracleCrossvalParcels
  2 项，后者无 parcels 环境 skip）：大圆距离对称/自零；dt 收敛模式
  meta 诚实标注；加密缩小分离；共享抖动起点确定论；强制 parcels 缺失
  抛错；两个真实跨模型断言锁定探针数值。
- 诚实边界：度量的是**实现一致性**（scheme+插值）而非物理技巧；
  合成场数值不外推到真实涡旋/急流流场；含陆地掩码的真实 HYCOM 场
  需先做海洋掩码对齐（后续 Wave）。
- **环境记录**：本次会话已安装 parcels 3.1.4，跨模型测试实际执行通过。

### Evidence

全量回归 **723 passed + 1 skipped**（698 + 26）。resolve_stokes 已重构为
run_pipeline 模块级函数以便接线分支可测；README/README_zh Attribution
章节 + ecosystem P0 oracle 落地。

**AH 补强（用户方向：oracle 结果写入 README 作为开源技术宣示）**：
oracle_crossval 新增 run_selfcheck_benchmark / render_oracle_report / CLI
（`python -m flotsam_pipeline.oracle_crossval --out ...`），真实跑出
pipeline_output/oracle_crossval_report.md（Parcels v3.1.4, crossmodel 模式）：
线性剪切 dt600 中位 0.0246 km / 非线性 dt600 0.0398 km / 最差档
(dt1800) 0.1195 km —— 业务步长下 12h 分离 25-40 m，二阶收敛。README
中英双语写入实测表格 + 一条命令复现 + 诚实边界（实现一致性 ≠ 物理技巧）。
新增 TestOracleSelfcheckCLI 2 项。
README/README_zh Attribution 章节 + ecosystem P0 oracle 落地。

---

## 下一步候选（Wave A-F 完成后）

> **✅ 2026-08-23 13:00：N1-N7 已全部完成，本候选清单清空。** 后续循环若触发：
> 先读本文件确认无 in_progress / pending 项；如需继续，由用户给出新方向
> （或从 WOW_DEMO.md 的"素材缺口/发布前检查"中挑选），不要重复已完成项。

> Wave A-F 已全部完成。后续循环从以下候选中按"科学价值 × 可验证性 × 用户优先级"选取，
> 仍遵循铁律：先定验证方案 → 先写测试 → 实现 → 记录 evidence → git commit。
> 不重复已完成项；每项保持 honest-boundary。

- **N1 · 真实浮标季节统计对比（W16 的数据闭环）— done ✅**：`flotsam_pipeline/seasonal_validation.py`（8 项测试，479 passed）。
  把 W16 参数化季风与真实 NOAA GDP 浮标（AOML ERDDAP，东海 2015 全年 60 条轨迹 / 14925 个 6h 增量）
  的表层漂移季节循环做客观对比。方法：浮标增量→m/s 等效速度→按季平均→去全年均值得季节异常，
  与模型 −s(t)·m(lat) 形状做 Pearson 相关（幅值自由度被消去，对 windage 不敏感）。
  **实测结果**：相关 0.582、符号一致 0.50 — 冬夏反转被捕捉（观测冬 u≈−0.032 / 夏 +0.035 m/s，
  模型冬负夏正），但春秋过渡季偏弱（一阶谐波固有局限）。诚实边界：浮标以洋流为主，
  相关度量的是"季风解释观测季节循环的比例"而非完整预报技巧；真实数据测试在 ERDDAP 不可达时自动 skip。
- **N2 · 集合产物默认接入控制台 — done ✅**：A/B 评估（孪生实验，3 组种子 × 40 真值点，
  合成剪切流场）：CRPS 集合 5.10km vs 确定性 5.13km（−0.6%，无技巧损失）；
  50% 可信区覆盖率集合 80% vs 确定性 58%（对分散孪生真值集合更诚实）；
  成本：全离线管线 1.2s → 2.0s（+0.8s，N=4）。决策：`--ensemble` 默认 0 → 4，
  `--ensemble 0` 显式关闭（成本敏感/批量）。接线：dry-run 预览显示集合配置、
  `--json` artifacts 含 ensemble 键（仅启用时）。465 passed（+5，含 A/B 结论
  固化为回归测试：CRPS 集合 ≤ 确定性 ×1.05）。诚实边界：A/B 只在孪生/合成场上
  验证，不声称真实海洋技巧；集合扰动仍仅覆盖参数不确定性。
- **N3 · 动力学盆地划分（W17 升级）— done ✅**：`flotsam_pipeline/dynamic_basins.py`（6 项测试，460 passed）。build_fate_map 逐格放示踪粒子正向平流（含 W10 概率搁浅）→ 三态归趋图（FLOATING/BEACHED/EXITED，陆地 −1）；fate_map_summary 各盆地份额；basin_transport_from_fate_map 释放点→动力学盆地 dest（W17 几何矩阵的动力学版本）。验证：慢流向岸流下近岸列搁浅比例严格高于远岸列（1.0 vs 0.0）、三态份额和=1、零流场全 FLOATING、p_beach=1 强向岸流近岸全 BEACHED、陆地释放点未分配。诚实边界：每单元单示踪粒子（无扩散/集合）、三态不做亚盆地空间聚类、搁浅沿用 W10 常数假设。
- **N4 · 逐类搁浅/归趋（W13×W10×W17 融合）— done ✅**：`flotsam_pipeline/class_fate.py`（7 项测试，454 passed）。run_class_fate 逐类跑 run_long_term_fate（各类用自己的 windage/eddy_diffusivity，同一初始粒子/种子配对设计）+ 按 fraction 加权总体搁浅曲线 + class_basin_transport 逐类输运矩阵。验证：向岸风场下高 windage 类别搁浅比例严格更高（pellet 0.0 vs macro 1.0）、总体曲线 = Σ fraction × 类别曲线（期望意义逐点成立）、逐类账本 violation==0、逐类输运矩阵行和闭合、fraction 自动归一化、p_beach_by_class 覆盖生效（未知键抛错）。诚实边界：逐类 p_beach 仅显式覆盖，不内置类别依赖搁浅物理；加权曲线是期望意义非混合平流。
- **N5 · PyPI 独立打包（W20 收尾）— 打包准备 done ✅（发布待命名决策）**：
  `flotsam_pipeline` 已自洽可独立安装（6 项测试，471 passed）。
  (a) vendoring：`numpy_advector.py` + `wind_climate.py` + `wind_era5.py` 逐字节复制进包
  （MD5 校验一致）；(b) 去 sys.path hack：14 处内核导入 + 2 处风场导入全部改为包内相对导入，
  删除全部 `sys.path.insert(...web_demo...)`（模块级 8 处 + 函数内 6 处）；
  (c) wheel 验证：隔离 scratch 包 `python -m build --wheel` 成功产出
  `flotsam_pipeline-0.2.0-py3-none-any.whl`（含 fonts 数据），`pip install --target` 到
  干净目录后从 /tmp 导入 + 端到端概率场冒烟全通过（解析到安装副本、sys.path 无 web_demo）。
  回归固化：TestPackaging 6 项（包内导入 / 逐字节防漂移守卫 / 无 sys.path hack / 干净路径导入）。
  诚实边界：**未发布到 PyPI** — 根 pyproject/setup.cfg 仍打包上游 ADVECTOR（README 方式 B 依赖），
  发布 flotsam 需独立打包元数据 + 名冲突检查 + 命名/发布策略决策（留给用户）。
- **N6 · 容器内冒烟（W19 收尾）— done ✅**：docker daemon 恢复后完成容器内验证。
  (a) `docker compose build` 成功（构建时 sample_data 生成合成场 51×46，23% 陆地）；
  (b) `docker compose up -d` 后控制台冒烟：GET / 200、/api/regions、POST /api/pipeline-run
  触发离线闭环 13.2s exit 0，10 项产物齐全（含 ensemble.nc，N2 默认集合在容器内生效，
  n_members=4）、/api/run/{key}/ensemble 与 backtrack（归因 dominant=长江口）全通；
  (c) **N5 红利**：Dockerfile 删除 `COPY web_demo/`（包已自洽），重建后容器内确认
  无 web_demo 目录，离线闭环仍 17.4s exit 0、ensemble/backtrack 端点全通，镜像 506MB。
  W19 的"容器内构建未验证"诚实边界已补齐。
- **N7 · W14 ML 代理模型 — done ✅**：见 W14 条目（emulator.py，合成训练对复活，
  A/B +83% / ~100× 加速，485 passed）。

---

## Wave AI — 掩码场 oracle + 集合扰动维度（2026-08-23）

> 性质：闭合 AH4 的诚实边界（"含陆地掩码的真实场对照需 NaN 对齐处理"），
> 并把集合预报从纯参数扰动扩展到释放条件扰动（业务化集合的标准维度）。
> 附带修复一个新测试抓出的真实 bug：HYCOM 服务端时间维改名导致实时
> 数据路径失效。

### AI1 · 掩码场 oracle 对照 — `done` ✅

- **产物**：`oracle_crossval.py` 新增 `run_oracle_check_masked` /
  `_pairwise_valid_mask`；`parcels_endpoints` 增 `fill_nan` 参数。
- **语义差异显式化**（探针实测，触岸几何：0.005° 网格 / 岸线 2.9 km /
  u=0.10 m/s / 12h）：numpy 内核最近格为陆地 → 粒子**冻结**于岸线前
  (x≈122.052)；Parcels NaN→0 填充后线性插值 → 渐近**爬行**过岸线
  (x≈122.0547)。中位分离 0.264 km ≈ 半个格距，50/50 全配对。
- 排除计数诚实呈现：n_total/n_compared/n_excluded_numpy/
  n_excluded_parcels 三方对账。无 parcels 时降级
  dt-convergence-masked（仅 numpy 侧时间收敛）。
- 测试：TestMaskedOracleOffline 2 + TestMaskedOracleCrossmodel 3。

### AI1b · 真实 HYCOM 小域对照 + bug 修复 — `done` ✅

- **新测试抓出真实 bug**：HYCOM ESPC FMRC 服务端时间维命名再次变更
  （历史上 water_u='time'/water_v='time1' 不一致，现统一回 'time'），
  硬编码切片使实时数据路径整体失效。
- **修复**：`hycom_currents.py` 改为逐变量探测时间维名
  ('time'|'time1')，切片后统一 rename —— 对两种服务端 schema 均兼容，
  已对真实服务端验证通过。
- 测试模式仿 N1：网络不可达自动 skip；本环境端到端 PASS（拉取
  1°×1° 小域 24h → masked crossmodel 对照，数值不锁定——真实场随时间变化）。
- 教训固化：滚动窗口数据集不能钉历史时刻做测试，用 field.time[0] 锚定。

### AI2 · 集合扰动维度扩展 — `done` ✅

- **产物**：`ensemble.py` EnsembleConfig 增 `position_jitter_km`
  （源中心位置 σ，河口口门摆动/事故点报告误差）与
  `release_time_jitter_h`(释放时刻系统延迟 σ，合成 release_times)；
  `jittered_sources()` 逐成员确定性偏移（独立 rng salt 104729，
  与 member_params 流互不干扰）；默认 0 = 与旧行为 bit-identical。
- 语义要点：固定预报窗内延迟释放 = 更短有效漂移 —— 时间抖动的作用
  机制是"窗内漂移时长不确定"，正是业务含义（排放时段未知）。
- run_pipeline 暴露 `--ensemble-pos-jitter` / `--ensemble-time-jitter`
  （默认 0，零行为变化），meta 记录抖动配置。
- 测试：TestEnsembleJitterDims 6（默认兼容 bit-identical / 位置隔离 /
  时间隔离(时变场+稳态场双语义) / 复现性 / 负值拒绝）。

### Evidence

全量回归 **734 passed + 1 skipped**（723 + 11）。AI1b 对真实 HYCOM
服务端端到端通过（含 bug 修复回归）；探针数值锁定断言见
tests/test_wave_ai.py 文档头。

---

## Wave AJ — 内核移植 + CMEMS 接入 + 数值稳定性根因修复（2026-08-23）

> 性质：落实用户点名的两项生态整合（plasticparcels MIT 移植 / CMEMS
> GLORYS12），外加一次环境漂移暴露的数值稳定性 bug 的根因修复。

### AJ1 · plasticparcels WindageDrift → Leeway 风滑形式 — `done` ✅

- **来源**：`plasticparcels.kernels.WindageDrift`（MIT, v0.4.0 源码直读）:
  u_obj = u_c + C_w·(u_w − u_c) — 风滑作用于"风减流"相对速度。
- **移植**：`numpy_advector.py` advect_2d 新增 opt-in 参数
  `wind_slip_form="additive"(默认旧行为)|"leeway"`；leeway 分支对近岸
  NaN 流速按 0 处理避免毒化位移。web_demo 与包内副本逐字节同步
  （N5 守卫测试通过）。
- 物理差异：无风时 leeway 给出 (1−C_w)×流速（部分浸没物体比水慢），
  additive 给出原速 — 前者更符合 Leeway 物理。
- 测试（TestLeewaySlipForm 5）：默认=旧行为逐位一致；无风解析精确
  (1−w) 缩放；强风弱流两形式差 <2%；非法形式拒绝；无风函数时等价。
- 诚实边界：Biofouling/SettlingVelocity/VerticalMixing/PolyTEOS10 为
  纯垂直过程，2D 表层内核不移植（README Attribution 已声明）。

### AJ2 · CMEMS GLORYS12 接入 — `done` ✅

- **产物**：`flotsam_pipeline/cmems_currents.py`：
  `normalize_glorys`（uo/vo→U/V、表层切片、[0,360)→[-180,180)、升序,
  纯函数）+ `fetch_glorys_currents`（copernicusmarine 懒加载, 缺安装/
  未登录抛 RuntimeError 带指引; NetCDF 缓存）+ `load_glorys_field`。
- **接线**：`load_current_field(source="glorys")` — HYCOM 的独立对照源
  （双源交叉验证是业务化基本要求）。归一化产物直接喂内核端到端冒烟。
- 测试（TestGlorysNormalize 3 + TestGlorysLiveFetch 1）：归一化三性质 +
  内核冒烟; 真实拉取无凭据自动 skip（免费注册后即真实执行）。

### AJ3 · polyfit 年份轴数值稳定性根因修复 — `done` ✅（计划外收获）

- **现象**：AJ 全量回归中 TestConsoleTrendSlopeMapEndpoint::..._200 失败
  （worst_cell.slope == 0.0）；stash 验证与 AJ 改动无关，干净 HEAD 同样失败
  ——AI 提交时还全绿。期间唯一变化: pip 装 plasticparcels/copernicusmarine
  时依赖被静默调整（protobuf 降级为证）→ 边界浮点行为翻转暴露脆弱断言。
- **根因**（复现实测斜率 6.9e-15）：`np.polyfit(原始年份 2000+, 整数计数)`
  Vandermonde 病态，精确零斜率染上 ~1e-15 噪声; 噪声符号翻正即"凭空
  出现恶化格"。整数计数的三年最小二乘斜率本应精确量化于 0.5。
- **修复**：新增 `_centered_year_slope()`（中心化闭式解, 数学等价、
  数值精确），替换 seasonal_fate.py 全部 4 处同病灶调用点
  （slope_map / P1 trend_slope / 岸段通量 / 跨盆地输运 / 熵变率）。
  app.py trend-slope-map 斜率显示精度 4→8 位（防小斜率显示抹零）。
- **教训固化**：(a) 跨进程 FP 边界断言必须用数值稳定算法, 不能赌噪声
  符号; (b) 装新依赖可能静默改变既有数值路径 — 回归全量跑的价值证明;
  (c) "734 passed"时代该测试的通过本身就是踩在噪声符号上的侥幸。

### Evidence

全量回归 **742 passed + 2 skipped**（734+11 AJ − 修复前后一致口径 +
trend 3 项恢复; skip = parcels-missing 无法测 + GLORYS 无凭据）。
测试文件 tests/test_wave_aj.py 9 项。

---

## Wave AK — 波浪 Stokes 三级链 + 双源交叉对照工具（2026-08-23）

> 性质：补齐 AJ 留下的两个尾巴 — CMEMS 波浪 Stokes（正式业务路径）与
> 双源交叉对照工具（让 GLORYS12 从"可接入"变成"产生价值"）。

### AK1 · CMEMS 波浪 Stokes（三级降级链第二级）— `done` ✅

- **产物**：`flotsam_pipeline/stokes_cmems.py`：
  `grid_from_cmems_ds`（VSDX/VSDY → StokesDriftGrid, [0,360)→[-180,180)
  升序, unix 时间轴, 形状转置为网格约定的 (nlat,nlon,ntime)——首版即
  此处踩坑, 测试抓出）、`fetch_wave_stokes_cmems`（懒加载+登录指引,
  `_open_cmems` 隔离依赖供测试替换）、`make_stokes_uv_fn_cmems`
  （与 Open-Meteo 版同签名）。
- **接线**：`run_pipeline.resolve_stokes` 升级为三级链：
  marine(零注册) → **cmems-waves(正式路径, VSDX/VSDY 谱积分产品)** →
  wind-table(AH2 近似) → off。每级失败打印诚实原因。
- 测试（TestCmemsWaveStokesGrid 4 + TestResolveStokesChain 2）：归一化/
  采样保真/时间轴/闭包一致性/错误包装指引/二级与三级降级路径。
- 诚实边界：数据集 ID 按新门户目录可能需参数覆盖；真实凭据路径以
  skip 标注。

### AK2 · HYCOM × GLORYS12 双源交叉对照工具 — `done` ✅

- **产物**：`flotsam_pipeline/source_crossval.py`：
  `load_pair`（诚实部分结果, 任一源失败不抛异常只记错误）、
  `compare_fields_stats`(A 网格视角采样 B: bias/RMSE/corr 逐分量)、
  `compare_trajectories`（同抖动起点同内核积分两场 → 终点分离 km,
  复用 oracle_crossval）、markdown 报告渲染 + CLI。
- 口径声明（写进报告诚实边界）：轨迹对照度量**流场输入差异**的下游
  影响（同一积分器）；积分器差异归 oracle_crossval 管。
- 测试（TestSourceCrossvalOffline 5）：零场零分离；偏移场 bias/RMSE
  解析精确 (Δu=0.04) 且轨迹中位分离 >0.5km；报告章节；CLI 落盘；
  live 双源拉取离线自动 skip。

### Evidence

全量回归 **752 passed + 3 skipped**（742 + 11）。AJ3 的教训再次应验：
本波首版 grid_from_cmems_ds 的形状转置错误被自己的测试当场抓住
（StokesDriftGrid 的 (nlat,nlon,ntime) 约定），未进入提交。
---

## Wave AL — 拖伞天然对照 + 向岸输运参数化 + OSPAR 扫描（2026-08-24）

> 性质：三条线收拢到同一个科学缺口 — "浮标≠塑料偏差"与"搁浅负结果的
> 物理根源"。AL1 用公开数据零成本探方向；AL2/AL3 直接检验 AB 负结果
> 的候选解释之一（模型缺向岸输运）。

### AL1 · 拖伞状态天然风滑实验 — `done` ✅（结果：样本不足，不可判定）

- **产物**：`flotsam_pipeline/drogue_windage.py`（分段 + 分组×档位评分 +
  MW-U 组间判别 + 报告渲染 + CLI）+ `external_validation.py` 增
  `include_drogue`（ERDDAP 拉 `drogue_lost_date` → 逐点拖伞标志）。
- **实测**（黑潮延续体 2024-06, `pipeline_output/drogue_windage_report.md`）：
  在位组 n=5 / 脱落组 n=12, 全部 MW-U p>0.5 不显著; 且脱落组各 windage
  档位中位技巧反而更负（−0.06~−0.14）, 与 Leeway 预期方向相反。
- **诚实结论**：**不可判定**。样本量远不够（在位段 5 条）; 脱落组技巧为负
  的方向异常可能与脱落浮标漂移更深/流场误差主导有关。**本报告不得对外
  引用为"验证了/否证了浮标≠塑料"** — 扩样本（多区域×全年窗口聚合）后
  才有结论价值。真实闭合仍以投放实验为准（FIELD_EXPERIMENT_PROPOSAL §3.2）。
  **→ 后续：Wave AM 已把样本扩到 n=24/54 并给出可引用的负结果（见文末）。**

### AL2 · 向岸输运参数化 — `done` ✅

- **产物**：`beaching.py advect_with_beaching` 新增 `onshore_speed_ms` /
  `onshore_band_km`：海岸带内（EDT 距陆地格距离 ≤ band）叠加指向最近
  陆地的单位法向速度。默认 0 = 关闭, 与旧行为**逐位一致**（测试断言）。
- 测试（TestOnshoreTransport 4）：默认关闭逐位一致；向岸推力跨冻结线
  （边际几何探针预验证）；守恒账本通过；带外粒子不受影响。
- meta honest_boundary 改为条件式（开启时如实标注"常数速度粗参数化"）。

### AL3 · OSPAR speed×band 扫描 — `done` ✅（结果：诚实负结果）

- **产物**：`flotsam_pipeline/onshore_sweep.py`（全积网格扫描 + best 选取
  简约平手规则 + markdown 报告含**预先注册的多重比较口径** + ρ-scan 图
  + CLI）+ `beaching_validation.py` 四层 API 参数贯穿（meta 记录）。
- **锚点复现**：基线格（speed=0 × 全部 band 对照格）逐位复现 AB 战役
  （96/1200 搁浅, ρ=−0.113, p=0.727, n=12 NL/DE 海滩）— 接线零回归 +
  生产环境对照不变量自检通过。
- **实测**（`pipeline_output/onshore_sweep_report.md`, HYCOM 2024-06 14d,
  speeds 0~5 cm/s × bands 10/25/50 km, 固定种子配对）：
  - 向岸参数化物理上有效: 搁浅率 8% → 27%（随速度单调上升）;
  - 但 **ρ 从未显著**: best 格（2 cm/s × 50 km）ρ=+0.175, p=0.586,
    其余正速度格 −0.06~+0.16 全部不显著（p≥0.59）;
  - 符号一致性弱（12 正速度格中 8 正 3 负 1 零, sign-test 亦不显著）。
- **诚实结论**：**常数速度向岸参数化不足以解释该海域海滩垃圾空间排序**
  （预先注册口径下的可辩护负结果）。至此三个候选解释已逐一检验关闭：
  均匀离岸源（AB, ρ≈0）/ 源解析河流源（AC 探针, ρ≈−0.55）/ 缺向岸
  输运过程（AL3, 加了也不显著）。证据进一步指向**源项主导**（本地丢弃/
  历史累积/清理活动）— 翻正该口径必须靠源解析建模或真实投放-搁浅数据
  （FIELD_EXPERIMENT_PROPOSAL），而非继续调参。

### Evidence

全量回归 **769 passed + 3 skipped**（752 + AL1 5 + AL2 4 + AL3 8;
其中 CLI 测试修复 region 键缺失后通过）。真实战役产物:
`pipeline_output/onshore_sweep_report.md` / `onshore_sweep_figure.png`
/ `drogue_windage_report.md`。运行方式:
`python -m flotsam_pipeline.onshore_sweep --field-bbox "3.0,9.0,50.7,55.8"
--out pipeline_output/onshore_sweep_report.md --figure pipeline_output/onshore_sweep_figure.png`
(field-bbox 显式给定以过滤 FR/UK 远岸海滩并避免跨 0° 经线 — 与 AB 口径一致)。

---

## Wave AM — 拖伞天然风滑实验多窗口战役（用户方向 2026-08-24）

> 用户指令："扩大 AL 拖伞实验样本（目前 n=5/n=12，报告明确标注'不可引用'
> 直到样本扩大）"。AM 把 AL1 单窗口实验升级为多窗口×多区域战役，样本
> 扩大 ~5 倍，达到预注册可引用判据，产出**可引用的负结果**。

### AM1 · 多窗口战役编排 + 真实战役 — `done` ✅（结果：citable null result）

- **产物**：`flotsam_pipeline/drogue_campaign.py`（窗口注册表 7 窗 +
  单窗口执行 + 池化组间判别 + 逐段 Δskill 自对照 + 同浮标配对诊断 +
  预注册可引用性判据 + 报告渲染 + CLI）+ `tests/test_wave_am.py`（21 项，
  全离线注入）。
- **样本扩大三条路径**：① 同区域多窗口（黑潮 3 窗）② 跨区域（湾流/
  阿古拉斯/北大西洋/美东陆架）③ 逐段 Δskill = skill(w) − skill(0)，
  每段自己做对照，剥离流场本身技巧的混杂。
- **预注册可引用性判据**（跑之前定死）：windage=0 档池化后两组各
  n ≥ 20 → citable（显著 = 方向性证据；不显著 = 有统计力的负结果，
  同样可引用）；未达 → hypothesis-generating（与 AL1 口径一致）。
- **实测**（7 窗口, 2024-05~07, HYCOM GLBy0.08 + ERA5, 全部 era5 风源）：
  - 6/7 窗口有数据（美东陆架窗口无浮标，如实记录）；95 条浮标轨迹 →
    池化 **在位 n=24 / 脱落 n=54**（AL1 的 ~5 倍）；
  - 组间判别全档位 MW-U p ≥ 0.51 不显著；windage=0 档在位 +0.187 vs
    脱落 +0.305（脱落组反而略高，与 Leeway 预期方向相反）；
  - Δskill 自对照：在位组 Δ 中位随 windage 单调下降（−0.026/−0.064/
    −0.137），脱落组在 0.5%/1% 档微正（+0.019/+0.024）— 方向上与
    "脱落段被风推"一致但量级极小且 p ≥ 0.44 不显著；
  - 同浮标配对诊断：1 只浮标（黑潮 2024-07）丢失拖伞前后各一段，
    脱落段技巧 −3.6~−4.4（远差于在位段 +0.2~+0.6）— 与 Leeway 预期
    相反，但 n=1 不构成证据，如实记录；
  - **判定：citable_null_result** — 两组 n=24/54 ≥ 20，p=0.824 ≥ 0.05。
- **诚实结论**：在浮标体（~0.4 m 球）口径下，**拖伞丢失未带来可检出
  的风滑技巧增益**。这是对"浮标≠塑料偏差"方向性约束的有统计力负结果：
  要么浮标体有效 windage 远小于塑料（偏差方向成立但量级低于本实验
  分辨力），要么 24h 预报窗口内流场误差主导掩盖了风滑信号。真实闭合
  仍以投放实验为准（FIELD_EXPERIMENT_PROPOSAL §3.2）。AL1 报告的
  "不可引用"标注由本战役解除（以 citable null result 形式）。
- **诚实边界**（报告与模块 docstring 均记录）：脱落段是浮标体非塑料
  （方向性下界约束）；拖伞丢失时刻 ±6h；同浮标多段不独立（池化 n 略
  高估有效样本量，配对诊断给出同浮标内对照）；多窗口×多档位多重比较；
  各窗口风源记录在 meta。

### Evidence

全量回归 **790 passed + 3 skipped**（769 + AM 21）。真实战役产物：
`pipeline_output/drogue_windage_report.md`（7 窗口明细 + 池化判别 +
Δskill + 配对诊断 + 可引用性判定）。运行方式：
`python -m flotsam_pipeline.drogue_campaign --out pipeline_output/drogue_windage_report.md`
（HYCOM 缓存 ~800MB 已落盘 simulation_output/hycom_cache/，重跑秒级）。

---

## Wave AN — OpenDrift 独立进程交叉验证（用户方向 2026-08-24）

> 用户目标点名的四个开源方案（Parcels / plasticparcels / CMEMS /
> OpenDrift）中前三个已整合（AH/AJ/AK），唯独 OpenDrift 未动。
> `docs/ecosystem_evaluation.md` P2 第 8 项"OpenDrift 交叉验证（独立
> 进程，GPL 隔离）"是明确未完成缺口。Wave AN 落地该项。

### AN1 · OpenDrift subprocess 桥接 + 真实端到端对照 — `done` ✅

- **产物**：`flotsam_pipeline/opendrift_crossval.py`（CF NetCDF 导出 +
  runner 脚本模板 + subprocess 调用 + 终点 JSON 回收 + 分离统计 +
  双自检场基准 + 报告渲染 + CLI）+ `tests/test_wave_an.py`（16 项，
  离线 mock + 真实端到端自动 skip）。
- **GPL-2.0 隔离红线（by construction）**：OpenDrift 绝不 import 进
  Flotsam 进程。装在**仓库外**独立 venv（`../.opendrift_venv`，
  OpenDrift 1.14.10），只经 subprocess + 文件交换：
  `export_field_for_opendrift`（CF NetCDF, u/v standard_name）→ runner.py
  + release.json → 独立进程积分 → endpoints.json 回收。解释器定位：
  `FLOTSAM_OPENDRIFT_PYTHON` 环境变量 > `../.opendrift_venv/bin/python`
  > PATH。找不到 → `available: False` 如实降级，不伪造对照。
- **纯洋流对照口径**：`seed:wind_drift_factor=0`（OpenDrift 默认 0.02）、
  `environment:fallback:horizontal_diffusivity=0`、关自动陆掩码
  （无陆合成场）— 须在 seed 前 set_config（1.14 版 Ready 模式后禁改）。
- **实测**（OpenDrift v1.14.10, 12 h / 50 粒子 / dt=1800 s / seed=42
  同抖动起点, `pipeline_output/opendrift_crossval_report.md`）：
  - linear-shear: 中位分离 **0.0003 km**（最大 0.0005）
  - nonlinear-sinusoidal: 中位分离 **0.0005 km**（最大 0.0007）
  - 两独立实现（numpy Taylor-2 vs OpenDrift RK 类积分）在光滑场上
    **亚米级一致** — 实现一致性极强，与 oracle_crossval 的 Parcels
    对照（0.09-0.12 km @dt=1800）互为补充。
- **诚实结论**：numpy 内核与 OpenDrift 的积分器/插值实现差异在光滑场
  上可忽略（亚米级）。这是实现一致性证据，不是物理技巧；物理技巧仍以
  GDP 浮标验证战役为准。OpenDrift 分离比 Parcels 对照更小，因两者
  均为高阶格式 + 双线性类插值，在光滑场上趋同。
- **诚实边界**（模块 docstring + 报告均记录）：度量实现一致性非物理
  正确性；GPL 隔离只走独立进程；合成光滑场数值不外推真实涡旋/急流；
  风滑/扩散强制为 0 做纯洋流对照；含陆掩码真实场对照是后续工作。

### Evidence

全量回归 **806 passed + 3 skipped**（790 + AN 16）。真实战役产物：
`pipeline_output/opendrift_crossval_report.md`。运行方式：
`python -m flotsam_pipeline.opendrift_crossval --out pipeline_output/opendrift_crossval_report.md`
（OpenDrift 装在仓库外 `../.opendrift_venv`，GPL 物理隔离；未装时
CLI 如实输出 opendrift-unavailable 不伪造）。

---

## Wave AO — OpenDrift 掩码场交叉验证（2026-08-24）

> AN 的诚实边界明确标注"含陆掩码真实场对照是后续工作"。Wave AO 闭合
> 该边界：含陆地 NaN 的海岸场上 numpy（冻结语义）vs OpenDrift
> （NaN→fill 后爬行）对照，与 AI1 的 Parcels masked oracle 对称。

### AO1 · 掩码场对照 + 海岸语义诊断 — `done` ✅

- **产物**：`opendrift_crossval.py` 扩展（`export_field_for_opendrift` /
  `opendrift_endpoints` 增 `fill_nan`；新增 `run_opendrift_crossval_masked`
  配对统计；`_coast_field` 标准掩码自检场；自检基准增 `coastal-masked`
  案例；报告增配对统计行）+ `tests/test_wave_ao.py`（9 项，离线 mock +
  真实端到端自动 skip）。
- **探针实测（OpenDrift 1.14.10，决定对照设计）**：
  - 原始 NaN 场：reader 做有效值外推，粒子**穿过**海岸到 123.07
    （不物理，但行为确定）；
  - NaN→0 填充场：粒子**爬行到海岸边缘停住**（122.996）— 与 AI1
    Parcels masked 的 "crawl into zero-filled coast" 口径一致。
  - 故掩码对照必须用 `fill_nan` 导出（原始 NaN 会穿岸，无对照意义）。
- **实测**（海岸场 0.05° 网格, 40 h / 50 粒子 / dt=3600 s / seed=42,
  `pipeline_output/opendrift_crossval_report.md`）：
  - numpy 冻结在 ~122.972（最近格陆地冻结），OpenDrift 爬到 ~122.996；
  - 中位分离 **2.21 km ≈ 半格**（网格 0.05° ≈ 4.7 km 经向 @31°N）；
  - 配对 50/50，两侧排除均 0 — **O(1 格) 预期成立**。
- **诚实结论**：掩码场上两实现海岸语义不同（numpy 冻结 / OpenDrift
  填充后爬行），分离 O(1 格) 是**预期的海岸语义差异**，不是积分器误差
  （光滑场分离仅亚米级，见 AN）。与 AI1 Parcels masked 结论完全对称。
  这是实现一致性 + 海岸语义诊断证据，不是物理技巧。
- **诚实边界**（模块 + 报告均记录）：度量掩码下实现一致性非物理正确性；
  GPL 隔离只走独立进程；合成海岸数值不外推真实海岸；风滑/扩散强制 0；
  原始 NaN 场外推穿岸行为已如实记录（不用于对照）。

### Evidence

全量回归 **815 passed + 3 skipped**（806 + AO 9）。真实战役产物：
`pipeline_output/opendrift_crossval_report.md`（含 coastal-masked 案例 +
配对统计）。运行方式同 AN：
`python -m flotsam_pipeline.opendrift_crossval --out pipeline_output/opendrift_crossval_report.md`

---

## Wave AP — SCHISM/FVCOM 非结构网格流场接入（2026-08-24）

> ROADMAP "Coastal high-resolution hydrodynamics (SCHISM / FVCOM
> integration)" 的第一步：非结构三角网格（节点/单元中心）流速 → 规则
> lon-lat 网格 → `CurrentField2D` → W15 嵌套管线。本波只做**接入适配器**
> （离线、合成非结构场），真实模型输出端到端验证列为后续（需要真实
> SCHISM/FVCOM 输出文件，本地暂无）。

### AP1 · 非结构→规则网格适配器 — `done` ✅

- **产物**：`flotsam_pipeline/unstructured_io.py`（新模块）+
  `tests/test_wave_ap.py`（20 项，全离线合成场）：
  - `UnstructuredVelocity` dataclass（lon/lat/time/u/v + meta，
    `__post_init__` 形状校验）；
  - `parse_schism_velocity`：`hvel(time, sigma, node, 2)` 取表层
    sigma=0，或简化 `u/v(time, node)`；坐标认 `SCHISM_hgrid_node_x/y`
    或 `lon/lat`；
  - `parse_fvcom_velocity`：`lonc/latc` 单元中心 + `u/v(time, siglay,
    nele)` 取表层 siglay=0，或 `(time, nele)`；
  - `unstructured_to_regular_grid`：scipy Delaunay **重心插值**，凸包
    外 → NaN（不外推，诚实边界）；
  - `regular_grid_from_bbox`（linspace 保证覆盖端点）、
    `load_unstructured_nc(path, model="auto")`（按 hvel/SCHISM_hgrid
    vs lonc/latc 自动判别）、`unstructured_to_current_field`
    （→ `CurrentField2D`，可直接进 W15 `build_nested_field`）。
- **数值验证**：线性场 `u=a+b·lon+c·lat` 在重心插值下**精确复现**
  （误差 <1e-9，重心坐标对线性函数是精确的）；凸包外 NaN 语义锁定；
  规则化细场进 `build_nested_field` 与粗场融合后 `sample_uv` 可采样。
- **诚实边界**（模块 docstring 记录）：合成非结构场验证，未用真实
  SCHISM/FVCOM 输出端到端跑通（本地无真实文件，列为后续）；Delaunay
  对病态网格（极狭长三角形）插值误差未测；只取表层（sigma=0/siglay=0），
  深层/三维输出不在本波范围；凸包外 NaN 不做外推填充。

### Evidence

全量回归 **835 passed + 3 skipped**（815 + AP 20）。

---

## Wave AQ — 真实 NOAA CO-OPS FVCOM 端到端验证（2026-08-24）

> AP 的诚实边界明确写着"解析器按文档化布局实现，未经真实模型输出文件
> 端到端验证"。Wave AQ 用**真实 NOAA CO-OPS 业务化河口预报系统 (OFS)
> 的 FVCOM 输出**闭合该边界 — 这是全球少数公开、免注册、近实时的非结构
> 网格水动力产品，同时落地 ROADMAP Phase 4 "Coastal high-resolution
> hydrodynamics" 的 FVCOM 侧。

### AQ1 · 真实 NGOFS2 端到端 + masked-array 鲁棒性修复 — `done` ✅

- **数据源勘察**（决定可行性）：NOAA CO-OPS THREDDS
  (`opendap.co-ops.nos.noaa.gov/thredds`) 免注册可达；NGOFS2（北墨西哥湾）
  为 FVCOM，布局 `lon/lat`(node) + `lonc/latc`(单元中心) +
  `u/v(time,siglay,nele)` — 正是 AP 解析器认的布局；全域单文件 ~600 MB，
  但 OpenDAP 只拉表层 + bbox 子集后极小。CBOFS 等是 ROMS 曲线网格（非
  非结构），不在本波范围。
- **产物**：`flotsam_pipeline/fvcom_coops.py`（新模块）+
  `tests/test_wave_aq.py`（19 项，离线 mock + 真实端到端自动 skip）：
  - `list_coops_field_urls(model, ymd, cycle, kind)`：解析 THREDDS 日目录
    XML，按 forecast/nowcast + 循环过滤，预报时次升序返回 OpenDAP URL；
  - `fetch_fvcom_coops(urls, bbox, cache_dir)`：netCDF4 **整层读 + 内存
    裁剪**（OpenDAP 对非连续 strided 索引读取极慢，整层 ~4 s 而 isel 子集
    挂死 — 已实测规避），经度 [0,360)→[-180,180)，多文件时间堆叠升序，
    本地 NetCDF 缓存（键含 URL 哈希 + bbox）；
  - `fetch_fvcom_coops_field(...)`：一站式 → `unstructured_to_current_field`
    → `CurrentField2D`（可直接喂 nesting / advect_2d）。
- **真实数据暴露并修复 AP 鲁棒性 bug**（诚实记录）：netCDF4-python 读
  FVCOM 返回 **masked array**（陆地/缺测单元），scipy Delaunay 直接拒绝
  （`Input points cannot be a masked array`）。修复：
  `UnstructuredVelocity.__post_init__` 统一归一 masked → NaN 填充 float64
  （**须先判 `isMaskedArray` 再 `asarray`** — `np.asarray` 会剥掉 mask，
  首版修复踩坑后改正）；`unstructured_to_regular_grid` 在三角剖分前剔除
  坐标非有限散点（qhull 守卫）。
- **实测**（NGOFS2 2026-08-03 t21z，密西西比三角洲小域 1.5°×1°，0.02°
  网格，3 个预报时刻 f000/f003/f006）：
  - 目录解析 0.8 s（该循环 17 个预报文件）；bbox 内 38658 单元；
  - 场构建 11.5 s（缓存命中 1.4 s）；网格覆盖 **83%** 在凸包内（17% NaN
    = 凸包外，诚实边界）；表层流速均值 0.18 m/s（最大 0.65）；
  - 20 粒子平流 6 h：平均漂移 **4.3 km**（最大 10.3），exit code 全 0。
- **诚实结论**：AP 适配器在**真实 FVCOM 业务输出**上端到端跑通（目录→
  bbox 子集→规则化→CurrentField2D→advect_2d），数值物理合理。这是
  **实现可用性证据**（真实布局 + 真实数据下管线闭环），不是物理技巧
  验证；物理技巧仍以 GDP 浮标验证战役为准。
- **诚实边界**（模块 docstring + ROADMAP 记录）：只取表层 siglay=0；
  OFS 文件保留期有限（近实时验证，非历史再分析）；FVCOM 单元中心散点
  插值仍一阶（继承 AP）；**SCHISM 侧未验证**（未找到公开 SCHISM 输出
  文件，ROADMAP 单列为后续 `[ ]`）。

### Evidence

全量回归 **854 passed + 3 skipped**（835 + AQ 19）。真实端到端测试
`tests/test_wave_aq.py::TestLiveEndToEnd`（网络不可达自动 skip）。

---

## Wave AR — 拖伞战役可检测效应量 MDE（2026-08-24）

> AM 把拖伞天然风滑实验扩到 n=24/54，预注册判据判为 citable_null_result
> （"有统计力的负结果"）。但"有统计力"只是 **n≥20 的样本量口径**。AR 把
> 它落成**效应量口径**：给定样本量与经验分布，80% 统计力到底能检测多大
> 的 Δskill？这让负结果的表述从笼统的"无效应"变成严谨的"排除 |Δ|≥MDE
> 的效应"。

### AR1 · min_detectable_shift + 接入战役/判据/报告 — `done` ✅

- **产物**：`drogue_campaign.py` 新增 `min_detectable_shift(skills_a,
  skills_b, alpha=0.05, power=0.80, n_boot=400, n_grid=41, seed=42)`
  （bootstrap-MW-U，离线确定性）+ 接入 `pool_campaign_results`（挂在
  windage=0 主判别档的 `comparison[0.0]["mde"]`）+ `assess_citability`
  （返回 `mde`/`observed_delta`，负结果 reason 追加 MDE 表述）+ 报告新增
  "可检测效应量 (AR)" 行。`tests/test_wave_ar.py`（13 项，全离线合成）。
- **方法**：池化两组经验分布 → 对候选 δ 网格 (0~δ_max) 重复 n_boot 次
  有放回重抽两组、给 b 组加 δ、MW-U 检验、记 p<α 比例 = 经验统计力 →
  MDE = 经验统计力首次 ≥ power 的 δ。δ_max = max(3×池化标准差, 0.5,
  2×|观测Δ|)。
- **实测**（重跑真实 AM 战役，n=24/54，p=0.824 复现一致）：
  - **最小可检测 Δskill = 0.533（80% 统计力）**；观测 Δ = +0.118；
  - |观测 Δ|=0.118 ≪ MDE=0.533 → 该负结果**仅能排除 |Δ|≥0.533 的效应，
    不能断言无效应**。这是对 AM "sufficiently-powered null" 的诚实收紧。
- **诚实结论**：预注册判据（n≥20）不变，MDE 只用于**解读**而非改判据。
  AM 的负结果在效应量口径下是"对 ≥0.533 的 windage 效应有足够统计力排除"，
  对更小的效应仍欠力 — 如实记录，不夸大"无 windage 效应"。
- **诚实边界**（模块 docstring + CHANGELOG 记录）：MDE 是事后（基于观测
  分布）估计；bootstrap-MW-U 检测分布位移，对纯形态差异（非平移）偏保守；
  同浮标多段不独立仍使有效样本量略低于池化 n（继承 AM 边界）。

### Evidence

全量回归 **867 passed + 3 skipped**（854 + AR 13）。真实战役重跑产物：
`pipeline_output/drogue_windage_report.md`（含"可检测效应量 (AR)"行，
MDE=0.533 / 观测 Δ=+0.118 / p=0.824）。

---

## Wave AS — 拖伞战役扩样（2026-08-24）

> AR 表明 n=24/54 的负结果只能排除 |Δ|≥0.533 的大效应。收紧 MDE 的正路是
> 扩大 pooled 样本。AS 先用**廉价 ERDDAP 探针**定方向，再扩窗重跑。

### AS1 · 探针 + 6 个 2024 窗口扩样 — `done` ✅

- **探针（先勘察再动手，诚实记录）**：对 8 个候选 2024 窗口拉 GDP 浮标
  （含 drogue_lost_date），统计"窗内状态切换"（同浮标既有在位段又有脱落段
  = 配对候选）。结果：**171 条轨迹仅 1 条有切换** → 14 天窗内拖伞丢失→
  配对段**稀有**，配对诊断无法作为主扩样杠杆；**pooled 样本才是正路**。
- **扩样**：`DROGUE_WINDOWS` 7→13 窗，新增 6 个高产出 2024 窗口
  （黑潮 2024-08/09、湾流 2024-07/08/09、北大西洋 2024-08），全部落在
  GLBy0.08 存档（2018-12~2024-09）内。`tests/test_wave_as.py`（7 项，离线
  校验窗口定义：键唯一/bbox 合法/起止在存档窗内/AS 新窗存在）。
- **重跑实测**（12 窗贡献；north_atlantic_aug 因 HYCOM GLBy0.08 OpenDAP
  500 服务端错误如实跳过、不回填）：
  - pooled **n=50 在位 / 150 脱落**（原 24/54，脱落组近 3 倍）；
  - **MDE 0.533 → 0.370**（80% 统计力）；观测 Δ **+0.118 → +0.323**
    （脱落中位技巧 +0.184 vs 在位 −0.140）；MW-U **p=0.146**（原 0.824）；
  - 判定仍 **citable_null_result**（p≥0.05），但观测效应已**逼近检测阈**
    （0.323 vs MDE 0.370）— 比 AR 的"远未达阈"信息量大得多；
  - 配对诊断 1→**2** 只浮标（新增湾流对，方向与 pooled 一致：脱落>在位）。
- **诚实结论**：扩样把 MDE 收紧 30%，观测 Δ 增大并逼近检测阈，但**仍不
  显著**（p=0.146）。方向（脱落浮标体段在纯流模型下技巧更高）与朴素 Leeway
  预期相反，如实记录、不过度解读。这是"效应逼近但未达检测阈"的可引用负
  结果，不是"无效应"证明。
- **诚实边界**：1 窗因 HYCOM 瞬态服务端错误缺失（记录不回填）；pooled n
  仍略高估有效样本量（同浮标段不独立）；MDE 为事后估计；多窗×多档多重比较。

### Evidence

全量回归 **874 passed + 3 skipped**（867 + AS 7）。真实战役重跑产物：
`pipeline_output/drogue_windage_report.md`（13 窗明细 + n=50/150 +
MDE=0.370 / 观测 Δ=+0.323 / p=0.146 + 2 浮标配对）。

---

## Wave AT — 拖伞战役稳健性 / 区域异质性诊断（2026-08-24）

> 性质：AS 把观测 Δ 推到逼近检测阈（p≈0.15）。近阈效应必须回答：它是
> 稳健的组间差异，还是被少数极端段或单一区域驱动？AT 给出两个诊断并
> 接入战役报告。（本波接手时发现前次会话在 drogue_campaign.py 中断留
> 下语法错误，已修复后补齐测试与接线。）

### AT1 · robustness_analysis + 战役/报告接线 — `done` ✅

- **产物**：`drogue_campaign.py` 新增 `robustness_analysis(pooled,
  base_w=0.0, outlier_thresh=3.0)`：
  - **离群稳健**：剔除 |skill|>3 的极端段后重算两组中位 + MW-U +
    观测 Δ；方向翻转检出（剔除后 Δ 与全池化异号 → 差异由离群驱动）；
  - **区域异质性**：按窗口前缀分组逐窗 Δ，与全池化方向同号计数
    （n_regions_consistent / total）；
  - 非有限 skill 由 `_skills` 过滤不计入剔除数（诚实口径）。
- **接线**：`pool_campaign_results` 返回值新增 `pooled_results`
  （原始逐段结果，诊断输入）；`run_drogue_campaign` 挂 `robustness`；
  报告新增"稳健性 / 异质性诊断 (AT)"节（含逐窗口 Δ 表）。
- 测试 `tests/test_wave_at.py`（9 项，全离线合成）：剔除计数/中位、
  翻转检出、前缀分组、单组窗口跳过、空组 NaN 安全、非有限过滤、
  inf 不崩、战役携带 robustness、报告渲染。

### 实测（重跑真实 13 窗战役）

- **样本变化（如实记录）**：上次 AS 跑因 HYCOM OpenDAP 瞬态 500 缺失的
  north_atlantic_aug 本次成功 → pooled **n=54 在位 / 157 脱落**
  （AS 时 50/150），配对诊断 2→**8 对**；
- **MDE 收紧至 0.361，观测 Δ=+0.351（p=0.114）**——效应已**到达检测阈**；
- **离群稳健**：剔 在位 4 / 脱落 9 段（|skill|>3）→ Δ=+0.319 几乎不变，
  方向不变——近阈差异**不是单点驱动的伪信号**；
- **区域一致性 8/11 窗口同号**——湾流系 4 窗全部强正（+0.55~+0.79），
  黑潮系混合（kuroshio_aug 反向 −0.52）；一致性尚可但非均质；
- 配对诊断出现**极端反例**：kuroshio_aug 单只浮标脱落段技巧 −3.6~−4.4
  （在位段 +0.2~+0.6），方向与朴素 Leeway 相反且幅度巨大——单例不构成
  证据，如实记录。

### 诚实结论

AS 的"效应逼近检测阈"经 AT 检验**稳健成立**：不是离群伪信号，多数
区域同向。它仍是 p≥0.05 的可引用负结果（citable_null_result），但现在
是"有结构的接近显著"，而非噪声边缘抖动。方向与朴素 Leeway 相反这一
反直觉特征持续存在（纯流模型下脱落浮标体段反而更贴模型），解释候选：
① 浮标体有效 windage 极小且拖伞脱落伴随的其他系统变化（如漂移深度）
主导；② 流场误差与拖伞状态相关。闭合仍需投放实验（FIELD_EXPERIMENT_
PROPOSAL §3.2）。继续扩样的边际收益已低（MDE 收敛放缓），建议冻结
本实验口径，转入外部合作路径。

### Evidence

全量回归 **883 passed + 3 skipped**（874 + AT 9）。产物：
`pipeline_output/drogue_windage_report.md`（含 AT 诊断节）。

---

## Wave AU — CMEMS 真实凭据激活 + 四个真实数据缺口修复（2026-08-24）

> 性质：用户注册 CMEMS 后首跑真实凭据路径。AJ/AK 的"无凭据自动 skip"
> 边界全部解除; 真实数据当场暴露 **4 个离线测试抓不到的问题**（含 2 个
> 影响正确性的 bug）— 这正是真实凭据测试存在的意义。

### AU1 · 数据集 ID 迁移（含地转流陷阱）— `done` ✅

- GLORYS: `cmems_rean_glo_phy_my_012deg_3Ddaily`（已下线）→
  **`cmems_mod_glo_phy_my_0.083deg_P1D-m`**（uo/vo 总流速）。
  **陷阱记录**（cmems_currents.py 注释）：新目录的
  `cmems_obs-mob_glo_phy_my_0.125deg_P1D-m` 的 ugo/vgo 是**纯地转流**
  （thermal wind, standard_name=geostrophic_*_velocity, 缺 Ekman/风生项）
  — 用它做漂移模拟在科学上是错的, 已用变量元数据实证后排除。
- 波浪 Stokes: `cmems_obs-wav_glo_phy-wav_nrt_012deg_3h`（已下线）→
  **`cmems_mod_glo_wav_anfc_0.083deg_PT3H-i`**（VSDX/VSDY 谱积分产品）。

### AU2 · normalize_glorys CF 维度名兼容 — `done` ✅

- 真实工具箱返回 latitude/longitude, 原实现只认合成 fixture 的 lat/lon
  → 首跑即 SyntaxError 级失败。现两种命名都接受（AU2 测试更新）。
- AJ live 测试窗口改为存档内 2024-06（再分析非近实时, 与验证战役同口径）。

### AU3 · load_pair HYCOM 历史路由 bug — `done` ✅

- 原实现对历史时刻走**近实时**拉取器 → 静默返回当前滚动窗,
  时间轴与 GLORYS my 不相交 → 两场被钳到各自边界帧 → 场统计恒定、
  corr=nan。修复: start ≤ 2024-09-30 自动路由 fetch_hycom_historical。

### AU4 · compare_fields_stats 纬经度传反 bug — `done` ✅

- `sample_uv(x=经度, y=纬度)`, 原代码把 lat 传到 x → 所有采样落在
  "北边界钳位行", U corr 0.814 是巧合结构、V −0.968 是边界伪影。
  修复后数字物理可信。此 bug 由"时间轴修好后数字仍可疑"的追问暴露 —
  离线合成测试两侧对称传反无法发现。

### 实测证据（长江口域 122–126°E / 29.5–33°N, 2024-06-01 起 48h）

`pipeline_output/source_crossval_real.md`:
- 场级 (n=1500): U bias −0.016 m/s / RMSE 0.075 / **corr 0.367**;
  V bias +0.022 / RMSE 0.076 / **corr 0.617**
- 轨迹级 (200 对): 终点分离中位 **7.20 km** / 48h（同一积分器,
  度量流场输入差异的下游影响）
- 解读: 两家独立分析系统（HYCOM/GLORYS）在陆架海的合理分歧量级;
  支撑"业务化需双源监控"的立场, 数字可对外引用（单窗口单区域口径）。

### Evidence

全量回归 **885 passed + 1 skipped**（883 + AU 新增; 原 3 个 skip 中
CMEMS 两个已转真执行, 仅剩 parcels 未安装 skip）。

---

## Wave AV — 跨源闭环实验: GLORYS 当真相, HYCOM 当预测（2026-08-24）

> 性质：**打破自循环证明**。原 agentic 闭环演示的 ground truth 从预测
> 概率场自身采样 (`GroundTruthField.from_probability_field`), "同化提升"
> 是同义反复 — 只证明管道通, 不证明系统有用。AV 用两家独立业务系统的
> 分歧作为真实不确定性的代理, 首次给出非循环的闭环收敛证据。

### AV1 · crosssource_loop 模块 + 真实战役 — `done` ✅

- **产物**：`flotsam_pipeline/crosssource_loop.py` + `tests/test_wave_av.py`
  (9 项, 全离线合成场, loader 注入点)。
- **设计**: 同一批释放粒子 (同 label 同 seed → 逐位相同的释放散布) 分别由
  HYCOM (预测侧) 与 GLORYS (真相侧) 输运; 真相粒子群经
  `GroundTruthField.from_probability_field(P_glorys)` 注入既有仿真器;
  任务规划基于 HYCOM 先验; 勘察观测回流 `assimilate_bayesian`。
- **指标 (搜索论口径)**: 质量盒命中率 = 真相粒子落入"覆盖分布 X% 质量
  的最小格集"的比例。弃用面积口径 top-Z% (紧致分布下零密度格并列,
  argsort 的 top 集被远角任意零格占据 — 指标退化, 单元测试锁定)。
- **核心非循环断言** (合成场测试): 真相相对预测有 ~1 格系统性偏移时,
  后验质量盒命中率先于验提升 ✓。

### 实测（长江口域 122–126°E / 29.5–33°N, 2024-06-01 起 48h）

`pipeline_output/crosssource_loop_real.md`:

| 指标 | 先验 | 后验 | 变化 |
|---|---|---|---|
| 真相落入预测质量盒 70% | 0.589 | 0.875 | **+0.287** |
| 真相落入预测质量盒 90% | 0.592 | 0.879 | **+0.287** |
| 覆盖 80% 真相所需格数 | 6 | 3 | **−3 (减半)** |

观测 80 条 (p_detect=0.85, 3 机队)。

**解读 (可对外引用, 口径见诚实边界)**: 当真相与预测的分歧达到
HYCOM×GLORYS 两家业务系统间的量级时 (AU 波实测: 场相关 0.37–0.62,
轨迹分离 ~7km/48h), 一次勘察+同化把定位能力从"六成把握"提升到
"九成把握", 搜索面积需求减半。这是系统价值主张 ("按预测去搜,
观测回流后越搜越准") 的第一个非循环定量证据。

**诚实边界**: GLORYS 是独立模型不是现实 — 回答的是"分歧达业务系统间
量级时能否收敛", 不是真实海况验证; 最终闭合仍需投放-追踪实验;
单窗口单区域不外推; 多轮自适应循环接入是后续工作 (当前单轮)。

### Evidence

全量回归 **894 passed + 1 skipped** (885 + AV 9)。
运行: `python -m flotsam_pipeline.crosssource_loop --out pipeline_output/crosssource_loop_real.md`

---

## Wave AW — 假阳性矫正: 虚警可证伪 + 仿真注入 + 贝叶斯/EIG 生产接线（2026-08-25, 用户方向）

> 性质：**修复假阳性审查发现的四个漏洞**。审查结论: 生产 agentic 闭环跑在
> 乘性启发式同化上 (无虚警建模), 证据格 confidence 硬编码 0.8 → 单条误检
> (机组上传/未来卫星源) 直通回收区; 贝叶斯同化 (W5) 与 EIG 规划器 (W6)
> 虽实现并测试齐全却从未接入生产; 贝叶斯路径本身也有"强虚警不可证伪"的
> 结构缺陷; 仿真器无虚警注入, 闭环从没见过假阳性。

### AW1 · 贝叶斯同化虚警可证伪 — `done` ✅
- **现状**: `detected_mask = update_count > 1e-6` 把检出高斯核整个 3σ 域
  排除出未检出负证据 → 一条大 count 虚警把格子钉死 p≈1, 连带 ~3km 邻域
  永久豁免, 复飞零检出永远压不回来; 且 count 直接乘 LLR 无上限。
- **方案**: (a) 按 (drone_id, 时间窗) 把观测归属到产生它的航次, 只有该
  航次回避自己的检出核心 (核权 ≥ `core_kernel_weight`=0.5), 其他航次复飞
  零检出照常累积负证据 → 虚警可证伪; 无法归属 (回放/卫星) 保守全屏蔽。
  (b) 检出证据双重封顶 `max_count_evidence`=5: 单条有效 count + 单格累计
  log-odds, 防卫星面积代理件数/同格相关虚警堆积钉死格子。
  (c) confidence 从"update_count 全局最大值归一"改为绝对更新门控 — 旧式
  让一个被重复检出 25 次的格 (可能是虚警格) 把其他所有格压到 conf<0.7。

### AW2 · 仿真虚警注入 — `done` ✅
- **现状**: `DroneSimulator` 无虚警路径, 闭环仿真全是真阳性, p_fa 只在
  同化数学里, 数据侧从未触发 → 上述漏洞仿真永远暴露不出来。
- **方案**: `DroneSpec.p_false_alarm` (默认 0 = 逐位旧行为), >0 时沿航迹
  按 `p_fa×confidence` 生成与真检出同契约、不可区分的虚警观测。
  `run_pipeline --sim-false-alarm P` 暴露为 CLI。

### AW3 · 生产管线接线贝叶斯 + EIG — `done` ✅
- **现状**: `run_pipeline` 调 `run_adaptive_loop` 不传 assimilate_fn/
  target_fn → 落回启发式; 离线回放路径同样硬编码启发式。
- **方案**: 默认 `--assimilator bayes --targeter eig` (启发式保留为 A/B
  开关); 离线回放同化也走同一开关; `--json`/`--dry-run` 如实报告配置。
  同化侧虚警模型: 仿真注入率已知则匹配, 否则默认传感器假设 p_fa=0.05。
- **接线暴露的两个交互缺陷 (一并修复)**: ① EIG 会瞄准超航程的远端低质量
  格 → `plan_sortie` 退化为基地原地航点、整轮零观测空转 →
  `_plan_from_targets` 加航程可行性过滤 (距基地 > range/2 的目标预滤除)。
  ② `DroneSimulator._consumed` 跨轮持有 → 复飞真值格必然零检出, 贝叶斯
  未检出负证据系统性侵蚀已确认真值质量 → `execute_plan` 每轮清空消耗集
  (无人机拍照不回收塑料, 持久目标应可重检)。

### AW4 · 回归测试 — `done` ✅
- 新增 `tests/test_wave_aw.py` (15 项, 全离线): 虚警可证伪/同航次不双重
  计数/未归属保守屏蔽/count 封顶/真值回归保护; 仿真注入默认关、无真值也
  产虚警、随率单调; 30% 高虚警率闭环 A/B (贝叶斯已确认质量中虚警占比
  <2% 且低于启发式); 生产 dry-run 默认 bayes+eig、启发式开关、越界拦截。

### 实测（离线合成场, 长江口 demo 域）
- **虚警可证伪**: count=5 虚警注入零先验格 p≈0.99; 10 个独立航次复飞零
  检出后 p 跌破 0.5 (旧实现恒为 ~1)。
- **30% 虚警率 A/B**: 同一含 63 条虚警的观测流, 贝叶斯已确认质量中虚警
  占比 <2%, 启发式显著更高 (证据格硬编码 conf=0.8, 虚警质量全部计入)。
- **生产闭环 (bayes+eig)**: 5 轮无退化空转, 已确认质量 48%→72% 单调收敛,
  与启发式 A/B (72%) 持平且回收区不再被单条虚警直通。

**诚实边界**: p_d/p_fa 仍是假设常数 (真实传感器随海况/光照变化); 同格
虚警封顶按"二元存在模型下冗余证据"处理, 真实连续密度场语义下多检出仍
携带信息 (此处保守封顶); 虚警注入是泊松独立近似, 真实虚警在格内/沿航迹
相关 (封顶已部分吸收); 生产闭环验证在离线合成场, 真实海况闭环验证由
Wave AX 补上 (真实 HYCOM/ERA5 注入 15% 虚警, 见下文), 真实海面检出的
最终闭合仍需投放-追踪实验 (衔接 AD 波提案)。

### Evidence

全量回归 **909 passed + 1 skipped** (894 + AW 15)。
运行: `python -m pytest tests/test_wave_aw.py -q`;
生产闭环: `FLOTSAM_ECCO_NC=simulation_output/sample_currents.nc python -m flotsam_pipeline.run_pipeline --region yangtze --currents ecco --wind climate --no-stokes --no-river-dynamic`。

---

## Wave AX — 真实海况虚警稳健性: AW 修复在真实 HYCOM/ERA5 下的验证（2026-08-25, 接手被打断的战役）

> 性质：**闭合 AW 留下的"生产闭环验证只在离线合成场"边界**。在真实
> HYCOM 1/12° 流场 + ERA5 再分析风驱动的闭环里注入 15% 虚警, 验证
> 假阳性修复 (虚警可证伪 + 贝叶斯/EIG) 在真实海洋条件下依然稳健。
> 战役首轮在真实数据上注入虚警后被中途打断, 本次接手补全评分/A-B/报告。

### AX-接手 · 中断现场重建 — `done` ✅
- 打断时已有两个真实数据 run: 基线 `yangtze_20260825T010429Z`
  (bayes+eig, p_fa=0, 3 轮收敛 0.978) 与注入 `yangtze_20260825T010452Z`
  (bayes+eig, 3 轮 0.808)。缺: 虚警率标注、评分、A/B、报告。
- 归档产物不记录 `sim_false_alarm` → 用**指纹法**还原: 真值从 prior.nc
  固定种子重建 (seed=7, n=8000, 与 run_pipeline 逐位一致), 枚举候选 p_fa
  重放 round-1, **p_fa=0.15 时 173 条观测逐位命中** → 确认注入率。

### AX1 · 真实海况评分 + 同先验同观测 A/B — `done` ✅
- 评分口径 (沿用 AW): 虚警格 = 有观测但无任何真值粒子的 0.1° 格;
  稳健性度量 = 已确认质量 (conf≥0.7) 中虚警格占比 + 回收区质心是否落虚警格。
- **生产闭环 (bayes+eig, p_fa=0.15)**: 482 条观测含 180 条虚警 (25 个虚警格),
  已确认质量中虚警仅 **0.13%**, 5 个回收区质心全部落真值格; 收敛变慢
  (0.808@3轮 vs 基线 0.978) 属"稳健性换速度", 非崩坏。
- **同先验同观测流 A/B** (482 条真实观测 + 同一真实 HYCOM 先验, 离线贝叶斯
  逐位复现管线后验 max|Δ|=0): 贝叶斯虚警占比 **0.13%** vs 启发式 **4.02%**
  (~31×), 启发式且把回收区#4 放在虚警格上 — AW 审查担心的"单条误检直通
  回收区"在真实海况下定量复现。
- 产物: `pipeline_output/false_alarm_real.md` + `scripts/score_false_alarm_real.py`。

### AX2 · 归档产物自证配置 (可复现性修复) — `done` ✅
- **现状**: manifest/trace 不记 assimilator/targeter/sim_false_alarm, 虚警率
  只能靠指纹法事后还原; 且河流动态输入用实时降水 (未归档), 跨时刻重跑先验
  漂移 (两次补跑先验相关仅 0.61) → 两条独立管线 run 无法同先验对比。
- **方案**: `run_pipeline` 把 `{assimilator,targeter,sim_false_alarm}` 写入
  `decision_trace.meta.loop_config` + `run_manifest.loop_config` (回放路径只记
  assimilator); 未传配置的旧调用方不出现该键 (后向兼容)。A/B 改用"同先验同
  观测流离线重放"规避先验漂移。
- **测试**: `tests/test_wave_ax.py` 6 项 (全离线): 默认/启发式/虚警配置记录、
  回放只记同化器、后向兼容、观测流指纹确定性。

### Evidence

全量回归 **915 passed + 1 skipped** (909 + AX 6)。
运行: `python -m pytest tests/test_wave_ax.py -q`;
评分: `python scripts/score_false_alarm_real.py`;
真实闭环: `python -m flotsam_pipeline.run_pipeline --region yangtze --duration 24 --rounds 3 --sim-false-alarm 0.15`。

**诚实边界**: 单窗口单区域不外推; p_fa=0.15 为注入假设 (真实传感器虚警率
随海况变化); 虚警为泊松独立近似 (真实成片相关, 偏乐观); ground truth 仍是
仿真采样 (回答"修复在真实流场/风场闭环里是否稳健", 非真实海面检出验证,
最终闭合需投放-追踪实验); 先验含实时降水项, 跨时刻不可逐位复现 (降水/径流
归档是后续可复现性改进项)。

## Wave CA — 时空实体图：污染溯源调查平台本体层最小版（2026-09-06, 用户方向"环保界 Palantir"）

> 用户方向：把 Flotsam 发展为污染溯源 + 自动定位 + 捕捉的调查平台（环保界
> Palantir）。差距分析结论：物理闭环（预测→巡查→同化→回收 + 反向溯源）已有，
> 缺的是 Palantir 三件套中的**本体层**（统一实体模型 + 证据链 provenance），
> 以及多源情报融合与调查工作台。CA1 = 本体层最小版。

### CA1 · flotsam_pipeline/entity_graph.py — SQLite 时空实体图 — `done` ✅

- **现状**：现有版本化产物（run-manifest / decision-trace / mission-plan /
  recovery-plan / source-attribution）各自是孤立 JSON 文件，"这个回收区是
  怎么来的"只能逐文件翻找，无统一查询。
- **方案**：`EntityGraph`（标准库 sqlite3，无新依赖）把一个归档 run 目录
  装载为证据链图：source --EMITTED_BY--> run <--ROUND_OF-- round /
  <--SORTIE_OF-- sortie / <--ZONE_OF-- zone / <--ATTRIBUTED_BY-- attribution /
  <--OBSERVED_AT-- observation。**事后装载，不改 run_pipeline（默认关），
  历史产物零改动**。核心查询 `zone_evidence_chain(zone_id, run_key)` 一次
  返回 zone + run + 逐轮决策 + 溯源归因。
- **诚实边界（data_gaps 如实记录，不虚构）**：
  - observation 明细不随 run 归档（仿真检测不落盘；人工上传是**输入**）→
    只能 `--observations` 显式装载，缺位记 `data_gaps["observations"]`；
  - mission-plan 契约无 round 字段 → sortie 边挂 run，不猜轮次归属
    （`data_gaps["sortie_round_link"]`，改进项：未来 mission-plan/v2 加
    round 字段后可升级）；
  - source_attribution 是 `--attribute-source` 可选产物 → 缺位 = 该 run 未开
    溯源（`data_gaps["source_attribution"]`），不是错误；
  - attribution 是全 run 粒度（契约如此），不虚构 zone 级归因。
- **契约**：`flotsam.entity-model/v1`（docs/contracts.md §10 + 总览行），
  `export_model()` 导出；装载幂等（`UNIQUE(kind,key)` + 先查后插），
  manifest 缺失/不合法 → status=error。
- **测试**：`tests/test_wave_ca.py` 13 项 — 合成 run 夹具装载计数 / 幂等 /
  缺位 data_gap / 观测显式装载 / manifest 缺失 error / 六类边计数 /
  证据链单查询（含归因缺位 None 与未知键 KeyError）/ 导出契约往返 /
  图统计 / **真实归档 run 对照**（`pipeline_output/runs/yangtze_20260825T010429Z`
  3 轮收敛 run：3 round/6 sortie/5 zone 计数与产物一致，未开溯源 →
  无归因顶点）。
- **CLI**（独立使用，不接管线）：`load`（产物缺位 → data_gaps JSON）/
  `chain` / `stats` / `export`。
- **Evidence**：全量回归 **1121 passed + 2 skipped**（1108 + CA 13）。
  CLI 冒烟（真实归档 run）：18 顶点，data_gaps 如实 3 项，
  `chain 0 yangtze_20260825T010429Z` → zone(122.2,31.15) + 3 轮决策
  （round 3 converged）+ attribution None。

### CA10 · README 双语补登调查平台行 — `done` ✅

- What's new 表新增"调查平台 / Investigation platform"行（EN+ZH 同步）:
  时空实体图 + 逐回收区证据链 + 溯源锥×AIS + 轮次溯源 + EVIDENCE CHAIN
  面板; 诚实边界随行 (嫌疑过路船清单 = 排查线索, 非执法证据).
- 纯文档工作项 (无代码变更, 无新增测试 — 双语一致即验证: 两表行序/
  键名对齐, EN 用 upstream/Flotsam 表格式同款).

### CA9 · 时间线回放轮次标注 — 观测着色 + 时间轴轮段 — `done` ✅

- **调研发现**: 时间线回放已完整存在 (initTimeline/renderFrame: 无人机
  沿航点插值飞行 + 已飞航段 + 观测按时间显现) — CA9 预注册时以为要
  造回放, 实际差距只是"回放中证据不可溯源到轮次/源".
- **方案 (最小增量, 吃 CA3/CA4 已有契约)**:
  1. `obsRoundClass(droneId, perRound)` 纯函数 — 观测点按轮次/源着色
     (r1-r4 色带 / satellite 白圈 / unattributed 灰); 轮次推断走
     adaptive_loop 跨轮唯一 id 契约: round = drone_id // perRound + 1;
     **perRound = n_drones / n_rounds** (summary.n_drones 是总机数,
     直接用会把 3 轮 run 全标成 r4 — 接线审计抓到的 bug), 轮数缺失 →
     unattributed 不猜;
  2. `timelineRoundSpans(sorties, tMin, tMax)` 纯函数 — 时间轴轮段背景条
     (R1/R2/... 区间), sorties 带 round (CA4 产物) 时逐轮渲染, 旧产物
     无 round → 空条不虚构;
  3. CSS: obs-rN 色带 + tl-rounds 背景条 (pointer-events:none 不挡拖动).
- **验证**: node 断言 358 ✓ (340 + CA9 18): 轮次/卫星/未署名归类, 三机队
  round 推断, nDrones=0 防御, 轮段区间 0-1 归一, 旧产物单段 null.
  **数字冒烟**: 真实 3 轮 run 的 191 条观测按推断口径分布 r1=79/r2=68/
  r3=44, 与 decision_trace 逐轮统计**精确一致** (推断不是猜测, 是契约
  的另一种读法).
- **Evidence**: node 358 ✓; pytest 见 Evidence 行 (预期 1169 持平 —
  CA9 纯前端).

## Wave CB — 发布就绪审计（自主选取 2026-09-07: CA 清空后从 ROADMAP 未勾项 PyPI 前置条件选取）

| Wave | 主题 | 工作项 | 状态 |
|---|---|---|---|
| CB | 发布就绪 + CLI 可达性 + 变更日志 — 打包修复 / 依赖拆分 / GLORYS 接线 / CHANGELOG 补登 | CB1 CB2 CB3 CB4 | done ✅ |
| CC | 容器部署完整性 — requirements-console 依赖分叉修复 + 防再分叉守卫 | CC1 | done ✅ |
| CD | 契约文档一致性 — 示例漂移修复 + 防漂移守卫 (全 12 节审计) | CD1 CD2 | done ✅ |
| CE | 警告治理 — 673→0: 全量审计 + 真修 2 处 + 第三方白名单 + 可见性守卫 | CE1 | done ✅ |
| CF | 单源文档可导航性 — 拆分风险否决, 无损导航目录 + 完整性守卫 | CF1 | done ✅ |
| CG | CI 依赖单源化 — 第三份清单分叉审计 + -e .[web,test] 对齐 + 守卫 | CG1 | done ✅ |
| CH | verify extras CI job — Parcels oracle 覆盖 + ABI 风险显性化 | CH1 | done ✅ |
| CI | 测试套件健康度 — flaky 双跑审计 + 静默 skip 复活 | CI1 | done ✅ |
| CJ | 硬编码日期回归防线 — CI1 教训推广审计 + 守卫固化 | CJ1 | done ✅ |
| AC | 搁浅验证战役 (源解析释放) — AB 翻正路径 | AC1-AC6 | done ✅ (战役收官+稳健性+交接同步) |

### CB1 · 打包修复 + 3.4G 构建残留清除 + RELEASE_READINESS 清单 — `done` ✅

- **自主决策依据**: ROADMAP 唯一纯代码未勾项 "Publish to PyPI once the API
  stabilizes"; CA8 已把 12 个契约全部补成双向, "stabilizes" 有实质判据.
  发布动作 (twine/push/包名) 涉及用户决策, 本波只做前置修复.
- **根因链 (全部实测复现)**:
  1. setup.cfg `packages = find:` 会把 tests (49 文件) 打进 wheel — 两版
     exclude 修复 (`[options] exclude=` 与 `[options.packages.find] exclude=`)
     **在 sdist→wheel 路径上均无效**;
  2. 真·元凶: 陈旧 **build/lib/** 副本 (含旧 tests 树) 持续被 bdist_wheel
     打包, 掩盖一切配置修改 — 删后才暴露配置的真实效果;
  3. 仓库根还有一个 **3.4GB stray advector-0.1.0/** sdist 解压残留 (全树
     审计: 与活树 0 差异, 独有仅 PKG-INFO, git 未跟踪 → 安全删除);
  4. MANIFEST.in `global-include *.nc` 会把 ocean data (2.3G) +
     simulation_output (1G) 卷进 sdist — sdist 构建 600s **超时实测**;
  5. fonts .otf 不在 package_data 模式 (wheel 冒烟 False 反证).
- **修复**: pyproject.toml PEP 621 — `[tool.setuptools]` packages **显式
  枚举** (12 包, 无 find 语义即无误收可能) + `py-modules = []` (根级
  conftest.py 不进 wheel) + dynamic version/依赖仍由 setup.cfg 供给;
  MANIFEST.in 改 `recursive-include ADVECTOR *.cl *.h` + prune tests;
  package_data 加 `flotsam_pipeline = fonts/*.otf,*.txt,*.ttf`;
  清除 3.4G stray + build/ 残留.
- **验证**: `tests/test_wave_cb1.py` 4 项 — pyproject 显式列表/无 tests +
  py-modules 空 / MANIFEST 指令行无 global-include + prune / 清单文档
  三节 / **wheel 实构建冒烟** (顶层只 ADVECTOR+flotsam_pipeline, tests 0,
  conftest 0, fonts True, METADATA 版本 0.1.0).
- **产物**: `docs/RELEASE_READINESS.md` — 已就绪 7 项 (证据列) / 阻塞 9 项
  (4 项本波修复完成) / 用户决策 4 项 (包名/双轨版本/push/twine).
- **Evidence**: node 358 ✓ (无前端变更); pytest 见下方.

### CB2 · 依赖拆分 — OpenCL 拆 gpu extras + 幽灵 wget 删除 + 版本下限 — `done` ✅

- **自主选取**: CB1 的 RELEASE_READINESS 剩余纯代码阻塞项 (依赖版本下限 /
  OpenCL 主表 / wget 幽灵依赖) 合并为一项小步推进.
- **审计事实 (本轮实测)**: `import flotsam_pipeline` 加载 **0 个** ADVECTOR
  模块 — flotsam_pipeline 完全独立于 OpenCL 路线; pyopencl/dask/tqdm 只被
  ADVECTOR/ (drivers/kernel_wrappers/io_tools/plotting/examples) 使用;
  wget 全仓库 **零 Python import** (上游示例用 shell wget 命令, 主表里的
  wget 是幽灵依赖); flotsam_pipeline HTTP 全部 stdlib urllib.
- **方案 (setup.cfg)**: 主表 = 6 个核心依赖带保守下限 (numpy>=1.24 /
  pandas>=2.0 / scipy>=1.11 / xarray>=2024.1 / netCDF4>=1.6 /
  matplotlib>=3.7 — 当前环境实测向下取稳定线, 不锁上限); 新 extras
  `gpu` = pyopencl>=2023.1 + dask>=2023.1 + tqdm>=4.60 (上游 OpenCL 路线,
  macOS 上 pyopencl 常装不上, 在主表会卡死纯 pip 安装); 删 wget.
- **验证**: tests/test_wave_cb2.py 6 项 — 主表无 pyopencl/dask/tqdm (安装
  不再卡死) / wget 幽灵依赖删除 (反证: 上游 shell wget 命令仍在) / 核心依赖
  下限 / gpu extras 内容 / 既有 extras 不破 / **导入链守卫** (import
  flotsam_pipeline 前后 sys.modules 差集无 pyopencl/dask/wget/tqdm —
  "只装主表"语义下 import 不失败的回归防线). CB1 wheel 冒烟回归 4 项仍绿.
- **wheel METADATA 实证**: Requires-Dist 6 条全带下限无 extras 条件;
  pyopencl/dask/tqdm 带 `extra == "gpu"` 条件; Provides-Extra 含 gpu;
  wget 消失.
- **Evidence**: 全量回归见本波 Evidence 行.

---

## Wave AC — 搁浅验证战役·源解析释放（AB 负结果翻正路径, 正式立项 2026-09-07）

> 按 ITERATION_STATE 探针预注册要求立项: 先写测试、明确以"复现观测
> 排序"为通过判据、诚实接受可能仍为负结果. 本轮 Docker E2E 候选受阻
> (daemon 未运行, 不自动启动用户桌面服务 — 如实登记转本项).

### AC1 · 点源释放能力 — 探针临时脚本 → 战役正式 API — `done` ✅

- **缺口**: `beaching_risk_by_beach` 只支持 bbox 均匀释放 (AB 口径);
  AC 探针 (南海 5 河口各 300 粒加权) 用的点源释放是临时脚本, 战役
  无正式 API.
- **实现** (`beaching_validation.py`):
  1. `_allocate_point_release(points, n)`: 权重比例分配 (n_i =
     round(w_i/Σw·n), 舍入余数给最大权重源, 总数守恒 assert);
  2. `release_points=[(lon,lat,w),...]` 与 `release_bbox` **互斥**
     (同给/都不给 → ValueError); 点源粒子加亚格抖动 (1/10 格距,
     不改源网格归属 — 无抖动则同格粒子无空间结构);
  3. meta 记 `release_mode`/`n_point_sources` (审计可辨源口径 —
     AB 教训: 口径必须自证);
  4. `campaign_pass_criteria(rho, p)` 预注册判据: **通过 = ρ>0 且
     p<0.05 (复现观测排序)**; 显著负相关/不显著/无相关一律不通过,
     诚实接受负结果 (探针两季 ρ=−0.58/−0.53 均为此类).
- **诚实边界**: 点源须在海中, 落陆由调用方保证 (与探针一致 — 探针
  曾把释放点偏移到最近海洋格); AC2 正式战役将复用该偏移逻辑.
- **验证** (tests/test_wave_ac1.py 8 项, 合成场离线): 权重分配
  (150/75/75 + 余数给最大 + 单源全量) / 互斥三类拒绝 / **搁浅链路**
  (源 123.8 紧邻 124.5 陆带, 72h@0.3m/s 实测 100/100 beached,
  账本守恒 — 夹具物理先诊断后定: 48h 只推 0.6 度到不了陆地) /
  meta 口径记录 / 判据语义四例 (含显著负相关 → 不通过).
- **Evidence**: 全量回归见本波 Evidence 行; AB 既有搁浅测试回归
  逐位不变 (bbox 路径未动).

### AC2 · 战役点源口径 + 南海河口清单 — 编排接通 — `done` ✅

- **实现** (`beaching_validation.py`):
  1. `SOUTHERN_NORTH_SEA_ESTUARIES`: AC 探针的 5 河口 (莱茵/斯海尔德/
     埃姆斯/威悉/易北) 从临时脚本坐标正式化; 权重 = Meijer 2021 河口
     通量相对量级 (Rhine 主导共识); 诚实边界 — 河口口门点坐标粗于实际
     羽流, 是源解析口径的最大不确定度来源;
  2. `run_ospar_beaching_campaign` 接 `release_points`: 口径互斥 (显式
     同给 → 可读 error 不下沉 traceback); `run_beaching_validation`
     透传; 流场域 = 释放点 ∪ 海滩外扩 0.5° (两种口径同构);
  3. 签名层 `release_bbox=None` 让"只给点源"与"只给区域"可辨, 都未给
     退回 `AB_DEFAULT_RELEASE_BBOX = (3.5, 8.5, 51.2, 55.3)` (AB 默认
     提为常量; 旧调用方行为逐位不变);
  4. `pass_criteria` 键: AC1 判据进入战役结果 (如实记录, 不预断言).
- **验证** (tests/test_wave_ac2.py 6 项, 桩 OSPAR/合成场离线): 5 河口
  清单 (Rhine 主导/域内/权重正) / 点源口径 meta release_mode=points +
  n_point_sources=5 + pass_criteria 键 / bbox 口径回归不变 / 显式同给
  可读 error / 签名默认语义.
- **诚实边界**: 真实数据战役 (OSPAR 2024 观测 × HYCOM 336h × 5 源 ×
  预注册判据) 是下一工作项 — 网络探针 OSPAR WFS 200 已确认可达,
  HYCOM 北海域缓存无 (需现拉). 判据预注册: ρ>0 且 p<0.05 才通过,
  显著负相关 = 诚实负结果.
- **Evidence**: 全量回归见本波 Evidence 行.

### AC3 · 真实数据战役执行 — 诚实负结果 — `done` ✅

- **执行**: OSPAR 2024 ODIMS WFS 现拉 (25 海滩 → AB/AL 同口径显式
  field_bbox=(3.0,9.0,50.7,55.8) 过滤英国远岸后 12 海滩, 与 AB3 完全
  同口径跨战役可比) × HYCOM GLBy0.08 历史流场 2024-06-01 336h (现拉
  131s) × 5 河口加权 1500 粒 × p_beach=1.0, seed=42.
- **过程 bug (真数据才暴露 — 正是真实战役的意义)**:
  1. 首跑流场域含英国海滩 (-4.94E) 跨 0/360 → HYCOM 拒绝; 修 = AB/AL
     同口径显式 field_bbox;
  2. **4/5 河口点落 HYCOM 陆掩码格 (U=V=0)** — 河口口门在 1/12° 网格
     上常被掩成陆地, 原地释放粒子坍缩 (BZ 同款问题), 首跑搁浅仅
     3/1500. 修 = `_nearest_wet_cell` (探针的"偏移到最近海洋格"口径
     正式化, 逐圈外扩找海格, meta.release_relocated 如实审计).
- **修复后战役结果**: 搁浅 **1041/1500 (69%)**, 账本守恒;
  **Spearman ρ=−0.483, p=0.112, n=12 → pass_criteria=False**.
- **科学结论 (诚实负结果, 与探针 ρ=−0.58/p=0.048 同向接近显著)**:
  源解析河口释放**仍无法复现** Southern North Sea 海滩垃圾空间排序.
  至此四口径闭环: 均匀离岸 (AB, ρ≈0) / 河口点源探针 (ρ=−0.58) /
  向岸参数化 (AL3, 不显著) / **河口点源正式战役 (AC3, ρ=−0.483)**
  — 该海域海滩垃圾格局由本地丢弃/历史累积/清理活动主导的证据进一步
  强化. 翻正只能靠源解析建模本地源或真实投放-搁浅数据
  (FIELD_EXPERIMENT_PROPOSAL), 不应调参伪造正技巧.
- **验证**: 偏移单元测试 2 项 (陆格偏移+meta 审计 / 海格不动);
  AC1+AC2 共 15 项全绿.
- **Evidence**: 全量回归见本波 Evidence 行. 战役产物
  `pipeline_output/ac2_point_campaign.json` (不提交, 数字进本登记).

### AC4 · 冬季窗口复跑 + 战役收官 — 跨季节稳健负结果 — `done` ✅

- **动机 (AM 波先例纪律)**: 探针曾以双窗排除"单一 6 月窗口假象";
  AC3 正式战役的负结果要可引用, 同样需要冬季窗口复跑.
- **执行**: 2024-01-15 起 336h (同口径: 5 河口加权 1500 粒, 4 源
  偏移, AB/AL field_bbox, seed=42).
- **结果**: 搁浅 1240/1500 (83%), **ρ=−0.458, p=0.135, n=12 →
  pass_criteria=False** — 与夏季窗口 (ρ=−0.483, p=0.112) **同向
  不显著负**, 跨季节稳健 (与探针 1 月窗 ρ=−0.527/p=0.078 结论一致).
- **战役收官产物**: `pipeline_output/estuary_beaching_report.md`
  (双窗表 + **四口径闭环表** AB/AC探针/AL3/AC3/AC4 + 逐海滩计数 +
  诚实边界 5 条) + `estuary_beaching_figure.png` (双窗散点, 英文标签
  — Noto subset vocab 缺 8 个用字, 不为图扩字体).
- **科学结论 (战役最终口径)**: 源解析河口释放无法复现 Southern North
  Sea 海滩垃圾空间排序; 该海域格局由本地丢弃/历史累积/清理活动主导.
  翻正路径 = 本地源源解析建模或真实投放-搁浅数据 (FIELD_EXPERIMENT_
  PROPOSAL). **Wave AC 收官** — AB 负结果→AC 探针→AC1-AC4 正式战役
  完整闭环, 全程预注册判据, 未调参.
- **Evidence**: 全量回归见本波 Evidence 行 (无代码变更, AC4 是执行轮).

### AC5 · HANDOVER 战役结论同步 — 防下一位重走已关闭路径 — `done` ✅

- **动机**: HANDOVER §5.2 曾把"源解析释放口径"列为翻正路径 — AC1-AC4
  已系统性检验并证伪该路径; 不更新的话交接文档会误导下一位开发者
  重走死路 (调源口径/粒子数/窗口都是折磨数据).
- **更新**: §4 能力边界 (两种源口径负结果 → **四种源口径**闭环, 四组
  实测 ρ/p 数字入文) + §5.2 (已完成 → 已完成并两度扩展, 明确"不要
  重走" + 剩余路径 = 本地源源解析建模 / 真实投放-搁浅实验).
- **Evidence**: 纯文档 (无代码变更), 基线见本波 Evidence 行.

### AC6 · 多种子稳健性 — 排除"种子运气"解释 — `done` ✅

- **动机 (AM 先例)**: 战役负结果可引用前排除最后一类平凡解释 —
  随机种子运气.
- **执行**: 2 窗 (2024-06/2024-01) × 3 seed (42/7/13) = 6 战役,
  全部同口径 (5 河口 1500 粒, AB/AL field_bbox, cache_dir 命中
  北海域场缓存 — AC3/AC4 未传 cache_dir, 本轮补拉一次后 3.2s 命中,
  seed42 与 AC3 逐位复现 1041/1500 作缓存正确性自证).
- **结果**: **逐 seed 完全一致** — Jun ρ=−0.483/p=0.112 ×3,
  Jan ρ=−0.458/p=0.135 ×3; 搁浅计数差 ≤3 粒 (1041/1040/1043;
  Jan 1240×3), 不改海滩间排序. Spearman 秩相关对粒子级扰动稳健,
  负结果不是种子运气.
- **产物**: `pipeline_output/ac_seed_robustness.json` +
  estuary_beaching_report.md 补多种子节 (不提交 pipeline_output,
  数字进本登记).
- **Evidence**: 纯执行轮 (无代码变更), 基线 **1216 passed + 2 skipped**
  持平 (开工时确认).

### CB3 · --currents glorys 接入生产 CLI — ROADMAP 340 闭环 — `done` ✅

- **自主选取**: CB 系发布阻塞清空后转 ROADMAP 未勾项 — GLORYS 项的加载器
  (AJ2 实现/AU1 真实凭据验证+数据集 ID 迁移) 全部就绪, 唯一缺口是
  run_pipeline --currents choices 只有 hycom|ecco — 生产 CLI 对 GLORYS
  **不可达**. 最后一公里纯接线.
- **方案**: choices 加 glorys + 帮助文本 (需 copernicusmarine 包+凭据,
  失败降级 ECCO) + 降级链 args.currents in ("hycom","glorys") (同 RuntimeError
  → ECCO 语义, AU 约定不动加载器); 顺带把 main() 内联 parser 构造提取为
  **build_parser()** (测试/编排器可检视 choices, 不跑管线; main 保留实例供
  parser.error 的 usage+exit 语义).
- **验证**: tests/test_wave_cb3.py 5 项 (离线) — choices 含 glorys 且
  hycom|ecco 既有不破 (默认仍 hycom) / 帮助文本可发现性 / **降级链桩测**
  (glorys 抛 RuntimeError → ECCO, current_source 如实记 ecco 不谎报
  glorys, 调用序列 glorys→ecco) / ecco 失败不静默降级. 修复提取重构的
  parser.error 引用 (TestOfflineReplay 抓到, NameError → main 重建实例).
- **Evidence**: 全量回归见本波 Evidence 行; CLI 冒烟: --help 输出
  --currents {hycom,ecco,glorys}.

### CB4 · CHANGELOG 补登 CA/CB 系 — 用户可见变化对外可读 — `done` ✅

- **自主选取**: ROADMAP 未勾项全部外部依赖; HANDOVER 素材项剩人工录屏.
  扫描仓库收尾债发现: CHANGELOG Unreleased 停在 Wave BZ — CA 系 10 项 +
  CB 系 3 项 (13 commits) 的用户可见变化对 Changelog 读者**不可见**, 是
  CB 系发布就绪的自然补全.
- **方案**: Keep a Changelog 既有格式 (粗体一句话标题 + Wave 标 +
  缩进说明 + 诚实边界), Unreleased/Added 段补 9 条目: 实体图/溯源锥×AIS
  (含"排查线索非执法证据"边界)/跨源证据链/轮次溯源/EVIDENCE CHAIN 面板
  + AIS 面板/时间线轮次标注 (含接线 bug 与推断-判据精确一致)/契约读回器/
  发布就绪 CB1-CB3 (残留清除·依赖拆分·GLORYS 接线).
- **双语约定核查**: CHANGELOG 为单语英文 (仓库现状惯例, README 才双语) —
  双语一致性要求不适用于本项.
- **Evidence**: 纯文档 (无代码变更), 基线 **1184 passed + 2 skipped**
  持平 (本轮开工时与收尾时各跑一次).

---

## Wave CC — 容器部署完整性（自主选取 2026-09-07: RFC 余项全外部依赖后转向部署路径审计）

### CC1 · requirements-console.txt 补 scipy — SEASONAL FATE 容器内修复 — `done` ✅

- **选向过程**: RFC 未实施项全外部依赖 (cdsapi 凭据 / NOTAM 数据源 /
  GRIB 生态未推荐); console 35 路由测试全覆盖审计通过; Docker 路径
  审计发现 **requirements-console.txt 缺 scipy**.
- **审计链 (静默能力债, 非启动 bug)**: console seasonal-fate 端点 →
  seasonal_fate.py **顶层** `from .beaching import BEACHED` → beaching.py
  **函数内** `from scipy.ndimage import distance_transform_edt` — 惰性
  导入使容器能正常启动, 但用户点 SEASONAL FATE / MULTIYEAR FATE 面板
  时 ImportError. setup.cfg 主表 (CB2) 有 scipy>=1.11, console 清单
  漏了 = 两份依赖清单分叉.
- **修复**: requirements-console.txt 补 `scipy>=1.11` (与主表同下限).
- **验证**: tests/test_wave_cc1.py 4 项 — scipy 在容器清单 / **防分叉
  守卫** (主表核心依赖必须 ⊆ console 清单 — console 跑完整闭环是管线
  超集, 主表核心一个都不能少; 解析器支持 uvicorn[standard] extras 语法) /
  console 专属依赖不破 / 审计链钉住 (seasonal_fate→beaching→scipy 断链
  时提醒重审).
- **Evidence**: 全量回归见本波 Evidence 行.

---

## Wave CD — 契约文档一致性（自主选取 2026-09-07: 上轮预登记候选 c, 审计先行）

### CD1 · contracts.md 三处示例漂移修复 + 防漂移守卫 — `done` ✅

- **审计发现** (doc 示例 JSON vs 生产序列化器逐契约比对):
  1. §1 mission-plan sortie 示例缺 `round` (CA4 已入生产, 文档没跟);
  2. §2 observations 顶层示例用 `generated_at` (生产 = `uploaded_at`),
     条目缺 `drone_id` (CA3 源分类的基础字段) 与 `t_iso` (生产条目实际
     携带, 真实上传文件可证);
  3. §9 decision-trace 示例 round 从 0 起 (生产 adaptive_loop 从 1 起:
     `range(1, max_rounds+1)`; CA4 sortie round 标与实体图 round 顶点键
     都消费该编号 — 0 起示例会误导消费方).
- **修复**: 三处示例对齐生产 (§1 sortie 补 round; §2 uploaded_at +
  mission_plan_ref + 条目 drone_id/t_iso + drone_id 语义附注 CA3 消费方
  须知; §9 round 改 1/2 起).
- **守卫** (tests/test_wave_cd1.py 7 项): §1/§2/§9 示例与生产序列化器
  关键字段一致性断言 (文档解析 vs plan_to_dict/make_template 产物) +
  生产侧编号约定钉住 (adaptive_loop `range(1, ...)` 表达式变更时强制
  重审 §9/§10 联动) — 守卫自反: 生产输出字段 ⊇ 文档示例展示字段.
- **文档漂移的危害** (修复动机): 契约文档是消费方接口真相 — 按 §2 示例
  实现的上传方不会带 drone_id, CA3 源分类全退化为 unattributed.
- **Evidence**: 全量回归见本波 Evidence 行.

### CD2 · 契约节 §4-§8 续审 — §7 run-summary 增量字段 + §6 示例合法化 — `done` ✅

- **续审结论**: §4 recovery-plan / §5 recovery-accounting / §8
  batch-summary 无漂移; §6 run-manifest 示例含 "[...]" 省略号 (**不是
  合法 JSON**, 任何按文档示例做解析测试的消费方会炸); §7 run-summary
  示例缺三个生产字段: `summary.assimilator/targeter` (AX 的闭环配置
  自证) 与 `artifacts.ensemble` (集合默认开后的产物).
- **修复**: §7 示例补三字段 + AX/集合字段附注; §6 三处 [...] 补全为
  单条真实记录 (observations/wind_windows/sorties), 示例整体可
  `json.loads`.
- **守卫** (tests/test_wave_cd2.py 6 项): **生产端实跑比对** — fixture
  离线样例场跑 `run_pipeline --json` (1 秒级), 断言文档示例顶层键 ⊆ 且
  ⊇ 生产输出顶层键 (双向), summary/artifacts 嵌套块键集一致; 解析器用
  `json.loads` 真解析第一层 (regex 全键扫描会把嵌套键误判为顶层键 —
  测试开发中自抓的断言 bug); §5/§6 键集轻量钉住.
- **Evidence**: 全量回归见本波 Evidence 行.

**后续候选（2026-09-06 二次更新，CA6/CA8 已完成）**：
- CA7 = 真实投放-追踪实验提案（docs/FIELD_EXPERIMENT_PROPOSAL.md）× 实体图
  结合 — 实测数据落图，把"仿真可信"变"实测可信"（**依赖外部合作，代码侧
  已就绪待数据**：AE/AG 工具链 + AG1 一键分析编排器已能吃投放实验数据）；



### CA2 · 溯源锥轨迹 + AIS 船迹相交 — 嫌疑过路船候选清单 — `done` ✅

- **现状**: BQ/BR 的源归因回答"哪个排放口"，但"哪个**移动平台**接触过
  污染输运路径"（违法倾废/排污排查的核心问题）无任何工具支撑;
  backtrack_2d 只返回终点，无时序锥可与外部轨迹数据相交。
- **方案**:
  1. `backtrack.backtrack_2d_trajectory` — backtrack_2d 的时序版
     （同物理/同边界/终点逐位一致），输出 `BacktrackTrajectory`
     (n_points, n_steps+1) + 递减 times = 溯源锥的平流骨架;
  2. `ais_intersect.intersect_ais_with_cone` — AIS 船迹
     (mmsi + {t,lon,lat} 时序) × 锥时空相交: 窗内记录逐条与锥最近步比对
     (haversine), 接触 = d ≤ proximity_km (默认 5km), 奉献度 =
     Σ 高斯距离权重 × 航速因子 (静止平台 ×0.1 降权不清零), 零接触船
     不进清单; 新契约 flotsam.ais-intersection/v1 (contracts.md §11);
  3. CLI: `python -m flotsam_pipeline.ais_intersect <ais> <cone>` (离线,
     AIS 数据源无关 — 调用方从 GFW/MarineCadastre/商业 API 转统一 JSON)。
- **诚实边界 (docstring 固化)**: 锥无扩散项 (窄锥), proximity_km 是宽松
  接触半径; AIS 相邻记录 > max_gap_h (默认 3h) 不跨缺口插值 (不虚构船的
  连续存在); **排查线索非执法证据** — 船在污染路径附近 ≠ 船排污, 渔船/
  货船正常过路也会被列入, 输出供人工判断。
- **验证 (预注册后实现, 全过)**:
  - 均匀场解析解: 反向轨迹逐步精确 (期望逐步累计 — m→deg 换算随 lat
    漂移, one-shot 期望差 2.5e-5 度, 逐步期望才是真解析对照);
  - 终点与 backtrack_2d **逐位一致** (同循环零回归, BQ/BR 契约不破);
  - 风漂路径: 零流场+东风 → 轨迹西移 (windage 参与反向);
  - AIS 三对照: 锥心船第一/远船不进清单/锥内动船 > 锥内静船;
  - 时间窗: 窗外记录不算接触; AIS 大缺口不跨点插值; 空清单 no_contact。
- **Evidence**: 真实样例场冒烟 — 苏北口正向 24h → 反向 24h 锥末端距源
  14.2km (往返自洽, BQ 同量级), 锥路径嫌疑船 mmsi=412556688: 7 触点,
  min_d 0.58km, 清洁船不进清单。CLI 链路 JSON 往返修复后过。
  测试 `tests/test_wave_ca2.py` 13 项; 全量回归 **1134 passed + 2 skipped** (1121 + CA2 13, 只增不减)。

### CA3 · 观测源分类 + manifest 观测装载修正 — 跨源证据链 — `done` ✅

- **发现 (CA1 边界修正)**: run_manifest.json 的 `observations` 数组**本来就
  逐条归档**观测 (report.py 落盘) — CA1 把观测当"只能显式上传的输入"是
  过度保守的误报。真实 3 轮归档 run 实带 191 条观测明细。
- **方案**:
  1. `EntityGraph.load_run` 直接装载 manifest["observations"] →
     observation 顶点; `observations_path` 保留 (补装载独立上传文件, 与
     manifest 观测合并); 均无观测才如实记 data_gaps["observations"];
  2. 观测源分类 `observation_source(drone_id)`: ≥0 = "drone" /
     SATELLITE_SOURCE_ID (−100) = "satellite" (W11 卫星适配器契约) /
     其他负值 = "unattributed" — 调查平台的证据溯源必需 ("这条证据是谁给的");
  3. `zone_evidence_chain` 增返回 `observation_sources` 构成
     (drone/satellite/unattributed/total); `count_observations_by_source` 统计.
- **跨源 E2E (W11 ↔ CA 图层接缝)**: SatelliteDetection →
  detection_to_observation (drone_id=-100) → manifest 观测 → 实体图
  source="satellite" — 卫星与无人机观测同一证据链, 按源可分离.
- **验证**: 真实归档 run 191 观测全入图 (source 全 drone, observations gap
  消失, 幂等); 无 observations 键旧 manifest → gap 如实; 混合源分类
  (1 drone + 1 satellite + 1 unattributed); 卫星适配器 E2E; 证据链源构成.
- **测试**: tests/test_wave_ca3.py 6 项 + test_wave_ca.py 更新 2 处
  (夹具注释 + 真实 run 观测计数断言)。CLI 冒烟: 209 顶点,
  data_gaps 只剩 sortie_round_link + source_attribution (都是真缺位).

### CA4 · sortie 轮次归属 — 闭合 sortie_round_link gap — `done` ✅

- **现状**: mission-plan 契约无 round 字段, CA1 实体图的 sortie 边只能挂 run
  不猜轮次 (data_gaps["sortie_round_link"]) — 调查员无法回答"这轮飞了哪些
  出动".
- **方案 (最小侵入, 全默认后向兼容)**:
  1. `Sortie.round: int | None = None` (models.py) — 旧构造逐位不变;
  2. `adaptive_loop.run_adaptive_loop` 每轮 sortie 打 round=r (与跨轮
     drone_id 全局唯一同一循环位置);
  3. `plan_io.plan_to_dict/plan_from_dict` 序列化 round — **None 键不出现**
     (旧产物逐位不变, AX loop_config 同款兼容策略);
  4. `entity_graph.load_run`: sortie 带 round 且对应 round 顶点存在 → 边挂
     round; 无 round (旧产物) → 挂 run + gap 如实; plan 有 round 但 trace
     缺该轮 (产物不一致异常) → 挂 run + gap;
  5. `zone_evidence_chain` 轮次带 n_sorties (SORTIE_OF 入边计数; 无归属
     轮次不带该键 — trace 原生 n_sorties 字段不受影响).
- **验证**: 默认 None 逐位不变 / 带轮次往返 / None 键省略 / 旧 JSON 读回
  None 不报错 / 仓库标准夹具下自适应循环逐轮打标 (round r 的 sortie 全
  round==r) / 实体图带轮挂 round 边+gap 消失 / 旧产物边全挂 run+gap 在 /
  真实归档 run (旧产物) 行为与 CA3 逐位一致.
- **E2E 冒烟**: 全新 2 轮管线 run → mission_plan.json sortie rounds
  [1,1,2,2] → 实体图装载 sortie_round_link gap 消失 (data_gaps 只剩
  source_attribution = 未开 --attribute-source 的真缺位), 证据链 round
  1/2 各 n_sorties=2 (与 trace 原生统计交叉一致).
- **Evidence**: 全量回归 **1149 passed + 2 skipped** (基线 1140 + CA4 9,
  只增不减)。tests/test_wave_ca4.py 9 项。

### CA5 · 调查工作台原型 — 证据链侧栏 (console) — `done` ✅

- **现状**: 实体图 (CA1-CA4) 只有 CLI, 调查员没有界面; console 有决策轨迹
  面板但无逐区穿透.
- **方案 (console 既有模式, 不读图铁律遵守)**:
  1. API `GET /api/run/{key}/evidence-chain/{zone_id}` — 即时构建 (内存临时
     SQLite, 不落盘), 复用 EntityGraph.load_run + zone_evidence_chain 全部
     CA1-CA4 行为; data_gaps 透传前端; 旧版运行 404 / 未知 zone 404 /
     装载失败 422;
  2. 前端纯函数 `describeEvidenceChain(chain)` — 缺位如实标注 (归因缺位
     = "未溯源（该运行未开启 --attribute-source）", 无源构成 = 占位), 多源
     份额渲染 ("长江口 70% · 苏北口 20% · 未归因 10%");
  3. EVIDENCE CHAIN 侧栏面板 (回收区下方) — 点击回收区行 → 地图定位 +
     证据链加载: zone 摘要 + 溯源归因 + 证据源构成 + 逐轮决策 (含 CA4 的
     n_sorties 轮次架次);
  4. 状态接线: S.evidenceChain, 新 run 加载复位.
- **验证 (node 325 断言, 新增 19)**: null/缺键 → null 占位; Z0 标签/坐标/
  质量/置信格式; 3 轮 + R3 收敛; 逐轮架次透传 (CA4); 归因缺位如实; 带归因
  多源份额; 旧产物 (无轮次/无源构成) 占位不虚构.
- **API 冒烟**: 真实 3 轮归档 run zone 0 → 200, 3 轮 (各 2 架次),
  attribution null, drone 191 观测, data_gaps 透传, 未知 zone 404.
- **Evidence**: node web_console/test_console_logic.mjs 325 ✓ (306 + 19);
  全量回归 **1149 passed + 2 skipped** (与 CA4 基线持平 — CA5 纯增量: API +
  前端, 不动 Python 测试逻辑).

### CA6 · 溯源锥 × AIS 相交接入 console — 嫌疑过路船面板 — `done` ✅

- **现状**: CA2 的 ais_intersect 只有 CLI/库调用, 调查员在 console 无法直接
  用; BACKTRACK 面板有"点选观测点 → 反向溯源"交互但无 AIS 出口.
- **方案 (CA5 同款 API+纯函数模式, 不读图铁律)**:
  1. API `POST /api/run/{key}/ais-intersect`: points (与 BACKTRACK 同批点选
     共享) + duration_h + proximity_km + **ais** (调用方提供, 数据源无关 —
     GFW/MarineCadastre/商业 API 导出转统一 JSON); 服务端归档 currents.nc →
     backtrack_2d_trajectory 时序锥 → intersect_ais_with_cone; 校验
     422 (points/duration/proximity/ais 结构逐项), 旧版运行 404;
  2. 前端 `describeAisIntersection` 纯函数 — contact/no_contact 标签 +
     注记 (诚实边界"排查线索非执法证据"固化在 UI 文案), 逐船 mmsi/触点/
     最近距离/航速/奉献度/首末触时刻 (UTC 短格式);
  3. BACKTRACK 面板新增 AIS 块 (textarea 输入 + 相交按钮 + 结果清单);
     按钮启用与 bt-run 同步 (共享观测点选择).
- **验证**: pytest 6 项 (TestClient 临时 run + 合成锥心船: contact + 清洁船
  不进清单 / no_contact / 三类 422 / 404 / 时间窗与流场基准一致);
  node 断言 340 ✓ (325 + CA6 15: 标签/注记/逐船字段/格式/缺位).
- **冒烟**: 真实归档 run (长江口, 归档 currents.nc) — 锥心航船 7 触点
  min_d 0.59km, 空柜 no_contact 如实.
- **Evidence**: node 340 ✓; pytest 见下方 (预期 1155 = 1149 + 6).

### CA8 · CA 系契约读回器补齐 — 版本演进约定闭合 — `done` ✅

- **审计发现**: CA 系三个出站契约只有写方没有读方 —
  source-attribution / entity-model / ais-intersection. 违反
  contracts.md 版本演进约定 "解析方遇到未知版本应报错而非猜测字段":
  无解析方 → 未来升 v2 时消费方静默吃进旧/新载荷.
- **方案**: 补三个 `*_from_dict` 严格读回器 (与本仓库既有读回器同款
  纪律: 未知 schema / 未知版本 / 缺关键字段 / 数值校验 → ValueError):
  - `backtrack.attribution_from_dict`: labels/fractions 长度一致 +
    fractions+unattributed 归一校验; None 透传 (与 to_dict 对称);
    **诚实边界**: duration_h/t_end/transport 是写方审计上下文, 不参与
    本体 round-trip (读方再序列化时重新声明自己的口径);
  - `entity_graph.entity_model_from_dict` → `EntityModel` (schema/
    n_vertices/n_edges/vertices/edges, `to_dict()` 再序列化逐位一致);
    顶点缺 kind/key、计数不一致 → 报错;
  - `ais_intersect.intersection_from_dict`: verdict 枚举 + 船记录
    关键字段校验.
- **测试**: tests/test_wave_ca8.py 14 项 — 往返逐位 / None 透传 / 三类
  拒绝路径 (未知 schema / 未知版本 / 缺字段) / 归一校验 / no_contact
  空清单往返 / 计数不匹配.
- **Evidence**: node 340 ✓ (无前端变更); pytest 见下方 (预期 1169 =
  1155 + 14).


---

## Wave CE — 警告治理（自主选取 2026-09-07: Docker E2E 仍受阻, 转 673 警告巡检）

### CE1 · 673 警告全量审计 + 治理 — 673 → 0 — `done` ✅

- **审计方法**: `-W always` 展开 → 673 警告 = **11 唯一位置**反复触发
  (pytest summary 按实例计数); 逐位置定性 (仓库内 vs 第三方).
- **仓库内真警告 2 处 (真修, 非静默)**:
  1. `seasonal_fate.py` `np.where(mean>0, std/mean, 0)` — where 先算两侧,
     mean=0 触发 invalid-divide; 修 = 安全分母 `np.where(mean>0, mean, 1)`,
     **逐位等价** (数值自证); 测试镜像位 `test_pipeline.py:11726` 同款修
     (修时引入缩进错误被 pytest 收集期当场抓出后修正);
  2. timedelta 'generic' unit — 实测定性为 **pandas 2.3 全局 deprecation**
     (任何 `pd.Timedelta` 构造都触发, 无仓库内修法), 归第三方白名单.
- **第三方白名单 (pyproject [tool.pytest.ini_options] filterwarnings,
  每条附审计注记)**: ResourceWarning (matplotlib/dask/pytest 内部句柄) /
  netCDF4 shape deprecation / pandas 2.3 generic-timedelta /
  **parcels 3.1.4 ndarray-size-changed (ABI)** — 实测复现: `import
  parcels` 于 matplotlib 加载后触发; 修复权在上游重编 wheel; 环境风险
  登记进 RELEASE_READINESS (parcels 仅 verify extras ��径依赖).
- **治理原则 (守卫固化)**: RuntimeWarning **整类不静默** (数值警告 =
  潜在 NaN bug 信号), 只 message 精确白名单; 仓库内新警告必须可见.
  守卫测试 `tests/test_wave_ce1.py` 2 项 — 断言 ignore 列表无
  `ignore::RuntimeWarning` + 三类已审计类别在册 + divide 可见性实测.
- **Evidence**: 全量回归见本波 Evidence 行 (预期 1220 = 1218 + 守卫 2,
  **警告 673 → 0**).

---

## Wave CF — 单源文档可导航性（自主选取 2026-09-07: Docker 仍受阻, 转上轮预登记拆分风险评估）

### CF1 · ITERATION_STATE 导航目录 — 拆分风险否决, 无损索引 — `done` ✅

- **风险评估 (为什么**不**拆分)**: 代码零消费 (grep 全库: 3 处注释性提及
  无解析依赖); 消费者 = 人 (HANDOVER 入口) + 定时器 prompt (读文末候选).
  但状态唯一源是铁律 ("本文档仍是逐项工作的唯一状态源") — 拆分引入
  转发/漂移/双源风险 > 3300 行阅读负担. **决策: 不拆分**.
- **方案 (纯增益)**: 文件头 (铁律段与 Wave 总览之间) 插入 54 条导航目录
  — 每条 = Wave 键 · 主题 → GitHub 锚跳转; 零删除零移动, 单源不变.
- **守卫** (tests/test_wave_cf1.py 3 项): 目录条数 = 章节数 (新 Wave 忘
  加目录时失败提醒) / 每条锚可解析 (GitHub 锚规则推导, 漂移即失败) /
  单源关键结构在位 (唯一状态源声明/总览表/两铁律段 — 拆分反转守卫).
- **Evidence**: 纯文档 + 3 守卫; 基线 **1218 passed + 2 skipped**
  (本轮开工确认, 零警告).

---

## Wave CG — CI 依赖单源化（自主选取 2026-09-07: Docker 连续 7 轮受阻, 转 parcels-ABI-监控候选时发现更根本的分叉）

### CG1 · CI 依赖清单单源化 — 第三份清单分叉审计 — `done` ✅

- **审计发现**: `.github/workflows/ci.yml` 的 test job 用**手写 pip install
  清单** — 仓库内第三份依赖清单 (① setup.cfg 主表 ② requirements-
  console.txt). CC1 已证此类分叉的真实危害 (console 缺 scipy → 容器内
  面板 ImportError); 当前 CI 清单恰好装齐, 但主表新增包不会同步进 CI →
  "CI 绿本地红"的分叉只是时间问题. 另: web extras 缺 pydantic (console
  实际需要 — TestClient/API 模型).
- **修复**: ci.yml test job 改 `pip install -e .[web,test] httpx fonttools
  pypdf` (主表+extras 单源由 setup.cfg 供给; 手写仅限 CI/测试基建专属
  工具 — httpx TestClient / fonttools+pypdf 字体子集测试);
  setup.cfg web extras 补 `pydantic>=2.0` (与 console 清单同下限).
- **风险验证**: `pip install -e ".[web,test]" --dry-run` 实跑 — extras
  解析成功 ("Would install ADVECTOR-0.1.0"), PEP 621 dynamic 桥接
  (CB1) + setup.cfg extras 供给链在真实 pip 下可用.
- **守卫** (tests/test_wave_cg1.py 5 项): CI 安装命令含 -e .[web,test] /
  **分叉反转守卫** (CI 内手写主表包名即失败) / extras 数学覆盖 CI 所需
  (主表 6 包 + web 3 包 + test) / CI 专属工具步骤在位 / CC1 守卫联动
  (console 清单 ⊇ 主表).
- **诚实边界**: verify extras (parcels) 仍无 CI job — parcels 3.1.4 的
  ABI 警告 (CE1 定性) 只在本地可见; 上 CI 需权衡装包时间 vs 覆盖价值,
  留候选不本轮强行.
- **Evidence**: 全量回归见本波 Evidence 行.

---

## Wave CH — verify extras CI 覆盖（自主选取 2026-09-07: 队列尽后 ROADMAP 7 未勾项全外部依赖, 转上轮预登记候选 b）

### CH1 · verify CI job — Parcels oracle 交叉验证路径的 CI 覆盖 — `done` ✅

- **选向**: ROADMAP 7 未勾项定性 — PyPI/社区/合作/OpenCore = 用户决策,
  两个 Hardware-in-the-loop = 需真实硬件, SCHISM = 需真实输出文件
  ("no public file located yet"), **全部外部依赖** → 转上轮登记候选:
  verify extras CI 覆盖.
- **缺口**: 主 test job 不装 parcels, AJ/AN 的 oracle 交叉验证测试
  (test_wave_ah/ai/aj/an/ao) 在 CI **全 skip** — 仓库最独立的第三方
  验证路径 (Parcels MIT, OpenDrift 独立进程) 实际零 CI 覆盖.
- **实现** (ci.yml 新 job): `pip install -e .[web,test,verify]` (CG1 单源
  纪律) + pytest 五个 oracle 测试文件 + 样例场; **不设 continue-on-error**
  (红就是信号 — CE1 定性的 parcels 3.1.4 ABI 警告在本 job 显性化:
  numpy 大版本升级后 parcels 路径可见地红, 而非静默漂移).
- **本地验证**: 五个测试文件本地实跑 36+34 passed (parcels 在本地
  可用 — CI 上从全 skip 变真跑); YAML 可解析, jobs = verify/lint/test.
- **守卫** (tests/test_wave_ch1.py 5 项): verify job 存在且 YAML 有效 /
  单源安装命令 (手写清单即失败) / 测试选择覆盖全部 oracle 文件 /
  无 continue-on-error / 覆盖面清单自反 (文件存在). 守卫开发中自抓
  正则块边界 bug (\Z 分支让 lazy 匹配抓过头) — 修正后 5 绿.
- **诚实边界**: verify job 在 CI 首跑前是"纸面验证" (本地等价运行 +
  YAML 校验, 但 GitHub Actions 环境差异 — pip 解析 parcels 依赖的
  numpy 版本可能与本地不同, 首跑结果以 CI 为准; ABI 警告若使 job 红,
  那正是设计的监控目的).
- **Evidence**: 全量回归见本波 Evidence 行.

---

## Wave CI — 测试套件健康度（自主选取 2026-09-07: 队列尽后新方向评估）

### CI1 · flaky 双跑审计 + AQ 实况测试静默死亡复活 — `done` ✅

- **审计方法**: 全量双跑结果集对比 (1231 passed + 2 skipped **完全
  一致**, 4:37 vs 4:55) → 无结果级 flaky; skip 全枚举分类.
- **真发现 (skip 分类挖出)**: `test_wave_aq.py` 的 NOAA CO-OPS 实况
  端到端测试 **静默死亡 5 周** — 硬编码日期 `20260803` 遇 NOAA THREDDS
  **滚动保留 ~30 天** (实测 2026-08 只剩 08/07 起, 08/03 已删) → 目录
  404 → 按设计 skip ("服务不可达"守卫**掩盖了数据源漂移**: 服务一直
  正常, 死的是过期的测试日期).
- **诊断链**: 近三天目录也 404 → 排除滚动删除 → MODELS/YYYY/MM/DD
  年层目录结构 (路径构造本身正确) → 08 月保留日期枚举 (08/07 起) →
  实锤 ~30 天滚动窗口.
- **修复**: 测试改动态昨日日期 (`date.today()-1`) — 服务正常时永远
  落在保留窗口内; 服务真不可达仍如实 skip. 类内全部硬编码日期
  统一换 ymd 变量.
- **验证**: 修复后实况测试**复活真跑** — PASSED 16.9s (拉真实
  NGOFS2 昨日场 + 密西西比三角洲平流 12 粒子, 覆盖率 >0.3 断言过),
  skip 从 2 → 1 (仅剩 parcels-已安装的反向 skip, 属预期).
- **教训固化 (诚实边界)**: "网络不可达自动 skip"守卫的盲区 = **把
  数据源漂移误诊为服务故障**. 实况测试的日期参数必须是动态的,
  硬编码日期 = 测试自带过期定时炸弹.
- **Evidence**: 全量回归见本波 Evidence 行.

---

## Wave CJ — 硬编码日期回归防线（CI1 教训推广, 2026-09-07）

### CJ1 · 实况测试硬编码日期守卫 — 推广审计 + 防回潮 — `done` ✅

- **推广审计 (CI1 教训的全面性检验)**: 全库日期字面量逐类定性 —
  ① 自包含合成场时间轴 (date_range 构造, 无炸弹) ② 固定存档源窗口
  (HYCOM historical 2018-12~2024-09 / GLORYS / GDP / OSPAR, 非滚动) 
  ③ 离线 mock 的 URL 字符串 (AQ 单元测试的 20260803 — _fetch_text 被
  桩, 无网络) ④ 生产代码零硬编码 (HYCOM NRT/ERA5 用 now() 动态).
  **结论: 滚动定时炸弹仅 AQ 一处 (CI1 已修)**.
- **守卫 (防回潮)**: 实况测试的文本指纹 = pytest.skip + 可达性特征词;
  凡实况类, 类内 8 位日期字面量 → 失败, 逼动态构造 (date.today()/
  Timedelta); 固定存档源用 `# fixed-date: <理由>` 注记段豁免 (检索
  窗口 = 字面量上方 3 行内).
- **守卫自证 (三重)**: ① 用 CI1 修复前的历史 bug 形态作负样本 — 守卫
  抓到 20260803; ② 修复后 AQ Live 类全动态 — 放行; ③ 豁免机制 — 注记
  段放行. 守卫开发中自抓两个自指问题 (扫描器吃掉自己内嵌的负样本
  字符串 → 排除自身文件; 豁免检索仅紧邻行漏注记段 → 扩到 3 行窗口).
- **教训 (CI1+CJ1 合并陈述)**: 滚动数据源的实况测试日期必须动态;
  守卫的存在让这条纪律不可静默退化.
- **Evidence**: 全量回归见本波 Evidence 行.