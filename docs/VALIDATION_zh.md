# 已验证的海域与数据集

> 🇨🇳 中文原文 · English version: [VALIDATION.md](VALIDATION.md)

> 英文摘要在文末。数字来自仓库里已提交的报告，生成日期写在各报告开头。
> 本文件只记录**已经跑过并留下报告**的对照。没有报告的海域不算已验证。

注册表里的 9 个河口（长江口、珠江口、黄河口、湄公河、恒河、密西西比、尼罗河、亚马孙、莱茵河）是演示配置。珠江口注册框有一份陆架浮标技巧分，见第 7 节。长江口注册框有 1 条浮标的个例，见第 8 节。口门附近，以及其余 7 个河口，仍然没有浮标技巧评分。

## 1. 开阔洋与陆架：24 小时漂移技巧

| 项 | 内容 |
|---|---|
| 海域 | 黑潮延续体、湾流、北大西洋漂流、阿古拉斯流、加利福尼亚流、美国东岸陆架 |
| 观测 | NOAA AOML GDP 漂流浮标，经 ERDDAP 获取，n=75 |
| 流场 | HYCOM GLBy0.08（1/12°）历史分析场 |
| 时长 | 24 h 为主；同批浮标另做了 48 h、72 h |
| 指标 | 技巧 = 1 − 分离距离 / 实际漂移距离。0 等于预测原地不动，1 等于完美 |
| 报告 | `pipeline_output/validation_campaign_report.md` |

纯洋流，24 h：

| 海域 | n | 中位技巧 | 技巧 > 0 |
|---|---|---|---|
| 黑潮延续体 | 4 | 0.558 | 100% |
| 美国东岸陆架 | 11 | 0.313 | 73% |
| 湾流 | 29 | 0.277 | 66% |
| 北大西洋漂流 | 13 | 0.247 | 54% |
| 阿古拉斯流 | 3 | 0.071 | 67% |
| 加利福尼亚流 | 15 | −0.273 | 27% |
| 全部 | 75 | 0.225 | 59% |

全部浮标的平均技巧是 −0.554。近乎不动的浮标会把均值拉到极负，所以对外引用中位数。

加 2% 风漂后，全局中位技巧从 0.225 降到 0.006。对这批带拖伞的浮标，风漂项是拖累。

预报时长（纯洋流，中位技巧）：

| 海域 | 24 h | 48 h | 72 h | n |
|---|---|---|---|---|
| 湾流 | 0.277 | 0.131 | −0.078 | 29 |
| 美国东岸陆架 | 0.313 | 0.082 | −0.016 | 11 |
| 黑潮延续体 | 0.558 | 0.639 | 0.681 | 4 |

样本最大的两个海域到 72 h 技巧接近 0。黑潮 72 h 仍为正，但只有 4 条浮标。可靠规划窗口按 **24–48 h** 写，不按演示里的 72 h 写。

## 2. 风漂敏感性与拖伞状态

同一批 75 条浮标，风来自 ERA5（Open-Meteo），windage 取 0 / 0.5 / 1 / 2 / 3 / 5%。报告：`pipeline_output/windage_sweep_report.md`。

六个海域里五个的技巧最优档是 0%。北大西洋漂流的最优档是 1%（中位 0.317）。全局从 2% 起中位技巧掉到约 0。

拖伞在位 vs 脱落（GDP 自身的天然对照，13 个时间窗，ERA5）：在位 n=54，脱落 n=157。各 windage 档的 Mann-Whitney p 都 ≥ 0.069，没有把两组分开。报告：`pipeline_output/drogue_windage_report.md`。

这组实验约束的是**浮标**，不是塑料。塑料文献里的 windage（约 0.5–5%）还没有用同址投放数据闭合。

## 3. 搁浅 vs 海滩垃圾

| 项 | 内容 |
|---|---|
| 海域 | 南北海（3. Southern North Sea），约 3.5–8.5°E、51.2–55.3°N |
| 观测 | OSPAR ODIMS 海滩垃圾监测，2024，12 个海滩，塑料件数/100 m |
| 流场 | HYCOM GLBy0.08 历史分析 |
| 报告 | `pipeline_output/beaching_validation_report.md`、`pipeline_output/estuary_beaching_report.md`、`pipeline_output/onshore_sweep_report.md` |

均匀离岸释放，336 h：Spearman ρ = −0.113（n=12，p=0.727）。三个随机种子都在零附近且不显著。

河口点源、夏冬两季：ρ = −0.483（p=0.112）和 −0.458（p=0.135），不显著。

常数向岸速度扫描里，最高一格 ρ = +0.175（p=0.586）。扫完再挑最大相关，这一格只是假设，不是确认结果。

结论：以现有源和 14 天窗口，模型排不出这 12 个海滩的垃圾存量顺序。OSPAR 件数含本地丢弃和历史堆积，对照的是空间排序，不是搁浅件数。

## 4. 长江口：真实强迫上的软件闭环

长江口—杭州湾（`regions.py` 的 `yangtze`，121–125°E，29.5–33°N）用 HYCOM 1/12° 与 ERA5 跑通过预测 → 仿真巡测 → 同化 → 报告 → 拦截点建议。

假警报压力测试（`pipeline_output/false_alarm_real.md`）：2026-08-25 一个 24 h 窗口，注入 15% 假检出。真值从先验概率场采样，**不是**海面塑料观测。它检验的是同化在真实流场和风场里会不会把假警报收成回收区。

## 5. 内核实现对照（不是物理技巧）

| 对照 | 数据 | 结果 | 报告 |
|---|---|---|---|
| 解析解 6 例 | 均匀流、圆流、纯扩散、风漂、Stokes、分批释放 | 6/6 通过 | `pipeline_output/benchmark_scorecard.md` |
| Parcels 3.1.4 | 合成剪切场与正弦场，12 h，50 粒子 | 中位分离约 0.025–0.12 km，随时步变小 | `pipeline_output/oracle_crossval_report.md` |
| OpenDrift 1.14.10 | 同上合成场；另加一块带陆地 NaN 的海岸场 | 合成场中位分离 0.0003–0.0005 km；海岸场约 2.21 km（两侧海岸算法不同，约半个格） | `pipeline_output/opendrift_crossval_report.md` |

OpenDrift 是 GPL-2.0，只在仓库外的独立进程里调用，不进入本包。

## 6. 流场读入，尚未做技巧评分

NOAA CO-OPS FVCOM NGOFS2（墨西哥湾北部）经 THREDDS 读入并平流：网格覆盖约 83%，表面平均流速 0.18 m/s，6 h 漂移约 4.3 km，退出码为 0。这是读入冒烟，不是浮标技巧。

SCHISM 解析器只用合成场测过，还没有一份公开的真实输出文件。

CMEMS GLORYS 可作为 `--currents glorys`（需要 Copernicus 账号）。`crosssource_loop.py` 用 GLORYS 当“真相”、HYCOM 当预测，比的是两家模式的分歧，不是观测。

ECCO 用于上游示例和离线样例路径，不在上面的 75 条浮标战役里。

## 7. 珠江口注册框：24 小时陆架漂移

| 项 | 内容 |
|---|---|
| 海域 | 珠江口注册框，112.5–116°E，20.5–23.5°N |
| 观测 | NOAA AOML GDP 6 小时质控，2019-10 至 2024-03，n=11。框内不少于 20 个点，且有一段间隔 ≤12 h、时长 ≥24 h 的连续轨迹 |
| 流场 | HYCOM GLBy0.08/expt_93.0 表面分析，每条浮标单独取预报起点前后的 36 h 子集 |
| 配置 | 纯洋流，windage = 0。内核、时间步、技巧定义与第 1 节的 75 条战役相同 |
| 报告 | `pipeline_output/pearl_gdp_skill_2026-10-20.md` |

预报从这段连续轨迹的**第一个框内定位**起算 24 h。这 11 个起点离最近的注册释放源 116–282 km，贴着注册框的边缘，不是珠江口或磨刀门。

| 指标 | 数值 |
|---|---|
| 中位技巧 | 0.076 |
| 平均技巧 | −0.182 |
| 技巧 > 0 | 6/11 |
| 中位分离 / 中位实际漂移 | 19.7 km / 24.4 km |

对外引用中位数。平均技巧被一条几乎没动的浮标拉低（实际漂移 3.9 km，技巧 −2.846）。

同一批浮标里，改从「离注册源最近、且后面还够 24 h」的定位起报：中位技巧 0.479，但这批最近点的中位距离仍是 126 km。距离 ≤100 km 的有 5 条，中位技巧 0.363。距离 ≤50 km 的有 1 条（磨刀门外 48 km，2024-03-25），技巧 −0.095。口门没有足够样本。

## 8. 长江口注册框：1 条浮标的 24 小时个例

| 项 | 内容 |
|---|---|
| 海域 | 长江口—杭州湾注册框，121–125°E，29.5–33°N |
| 观测 | NOAA AOML GDP，ID `300534061044640`，2021-09-16 至 2021-10-14，拖伞在位。GLBy 窗口内这个框只有这一条 |
| 流场 | HYCOM GLBy0.08/expt_93.0 表面分析，预报起点前后 36 h |
| 配置 | 与第 7 节相同：纯洋流，windage = 0 |
| 报告 | `pipeline_output/yangtze_gdp_skill_2026-10-20.md` |

从进入框的第一个定位起报，起点在东缘（124.86°E），离长江口 244 km，技巧 −0.020，分离 69.8 km，实际漂移 68.4 km。

离注册源最近、且后面还够 24 h 的定位在苏北口外 49 km（2021-10-12 18:00），技巧 0.302，分离 9.5 km，实际漂移 13.6 km。整段最近的 31 km 出现在最后一个定位，后面没有 24 h 可以评。

## English summary

Scored against observations: 75 NOAA GDP drifters on HYCOM GLBy0.08, 24 h median skill 0.225 (59% beat a no-motion baseline). Positive in the Kuroshio extension, the Gulf Stream, the North Atlantic drift, and the US East Shelf; negative in the California Current; marginal in the Agulhas (n=3). Skill in the two largest samples is near zero by 72 h. Adding windage hurts drogued-drifter skill. OSPAR Southern North Sea beach litter (12 beaches, 2024) does not rank with the beaching model (Spearman about −0.11, not significant). The Yangtze closed-loop run is a software loop on real HYCOM and ERA5 with simulated truth. The separate one-drifter score is in section 8. Parcels and OpenDrift comparisons measure implementation agreement on synthetic fields.

The nine registered estuaries are demo configurations. The Pearl River box has a shelf drifter score (n=11, 24 h median skill 0.076, origins 116–282 km from the registered sources). One Yangtze-box drifter (drogue on, 2021-09-16 to 2021-10-14) scores −0.020 from the eastern edge of the box and 0.302 from 49 km off the Subei mouth. The river mouths and the other seven estuaries are not in the skill campaign.
