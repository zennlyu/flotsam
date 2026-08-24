# 拖伞状态天然风滑实验 — 多窗口战役报告 (AM)

> 生成时间: 2026-08-24 12:50 ｜ 窗口数: 13

## 逐窗口明细

| 窗口 | 浮标数 | 在位段 | 脱落段 | 风源 | 状态 |
|---|---|---|---|---|---|
| kuroshio_jun | 17 | 4 | 8 | era5 | ok |
| kuroshio_jul | 20 | 5 | 11 | era5 | ok |
| kuroshio_aug | 17 | 4 | 9 | era5 | ok |
| gulf_stream | 26 | 7 | 17 | era5 | ok |
| agulhas | 3 | 0 | 3 | era5 | ok |
| north_atlantic | 12 | 4 | 6 | era5 | ok |
| us_east_shelf | 0 | 0 | 0 | — | 该窗口/区域无浮标 |
| kuroshio_aug2 | 24 | 4 | 15 | era5 | ok |
| kuroshio_sep | 30 | 7 | 19 | era5 | ok |
| gulf_stream_jul | 24 | 5 | 16 | era5 | ok |
| gulf_stream_aug | 25 | 4 | 19 | era5 | ok |
| gulf_stream_sep | 35 | 6 | 27 | era5 | ok |
| north_atlantic_aug | 12 | 4 | 7 | era5 | ok |

## 池化组间判别 (跨窗口)

| windage | 在位 n | 在位中位技巧 | 脱落 n | 脱落中位技巧 | MW-U p |
|---|---|---|---|---|---|
| 0.0% | 54 | -0.140 | 157 | +0.211 | 0.114 |
| 0.5% | 54 | -0.148 | 157 | +0.225 | 0.095 |
| 1.0% | 54 | -0.137 | 157 | +0.194 | 0.091 |
| 2.0% | 54 | -0.166 | 157 | +0.111 | 0.069 |

## 逐段 Δskill = skill(w) − skill(0)

每段自己做对照, 剥离流场本身技巧的混杂, 只留 windage 边际效应.

| windage | 在位 Δ中位 (n) | 脱落 Δ中位 (n) | MW-U p |
|---|---|---|---|
| 0.5% | -0.020 (54) | +0.012 (157) | 0.164 |
| 1.0% | -0.053 (54) | +0.013 (157) | 0.142 |
| 2.0% | -0.137 (54) | -0.061 (157) | 0.126 |

## 同浮标配对诊断

同一浮标丢失拖伞前后各有一段 (最强对照): **8** 对

| 窗口 | 浮标 | windage | 在位技巧 | 脱落技巧 | Δ |
|---|---|---|---|---|---|
| kuroshio_aug | kuroshio_aug:300534064299340 | 0.0% | +0.561 | -3.582 | -4.143 |
| kuroshio_aug | kuroshio_aug:300534064299340 | 0.5% | +0.482 | -3.793 | -4.275 |
| kuroshio_aug | kuroshio_aug:300534064299340 | 1.0% | +0.396 | -4.003 | -4.399 |
| kuroshio_aug | kuroshio_aug:300534064299340 | 2.0% | +0.217 | -4.422 | -4.639 |
| gulf_stream_aug | gulf_stream_aug:300534064909870 | 0.0% | +0.074 | +0.127 | +0.053 |
| gulf_stream_aug | gulf_stream_aug:300534064909870 | 0.5% | +0.003 | +0.161 | +0.158 |
| gulf_stream_aug | gulf_stream_aug:300534064909870 | 1.0% | -0.072 | +0.194 | +0.266 |
| gulf_stream_aug | gulf_stream_aug:300534064909870 | 2.0% | -0.230 | +0.261 | +0.491 |

## 可引用性判定 (预注册判据)

- 判据: windage=0 档池化后两组各 n ≥ 20
- 实际: 在位 n=54, 脱落 n=157
- 可检测效应量 (AR): 最小可检测 Δskill=0.361 (80% 统计力), 观测 Δ=+0.351
- **判定: citable_null_result**
- 两组池化 n=54/157 ≥ 20, MW-U p=0.114 ≥ 0.05 → 有统计力的负结果 (null result), 可引用; 最小可检测 Δskill=0.361 (80% 统计力), 观测 Δ=+0.351 — 本负结果仅能排除 |Δ|≥0.361 的效应, 不能断言无效应

## 稳健性 / 异质性诊断 (AT)

- 离群稳健 (剔除 |skill|>3): 剔 在位 4 / 脱落 9 段 → 在位中位 -0.063 vs 脱落中位 +0.256, Δ=+0.319 (MW-U p=0.125)
- 方向: 剔除离群后方向不变 — 差异非单点驱动
- 区域一致性: 8/11 窗口与全池化方向同号 — 一致性尚可

| 窗口 | n在位 | n脱落 | 中位在位 | 中位脱落 | Δ |
|---|---|---|---|---|---|
| gulf_stream | 7 | 17 | -0.227 | +0.324 | +0.550 |
| gulf_stream_aug | 4 | 19 | -0.676 | -0.038 | +0.638 |
| gulf_stream_jul | 5 | 16 | -0.637 | +0.147 | +0.784 |
| gulf_stream_sep | 6 | 27 | -0.635 | +0.144 | +0.779 |
| kuroshio_aug | 4 | 9 | +0.280 | -0.241 | -0.521 |
| kuroshio_aug2 | 4 | 15 | -0.162 | +0.377 | +0.538 |
| kuroshio_jul | 5 | 11 | -0.408 | +0.384 | +0.792 |
| kuroshio_jun | 4 | 8 | +0.155 | +0.202 | +0.047 |
| kuroshio_sep | 7 | 19 | +0.252 | +0.223 | -0.029 |
| north_atlantic | 4 | 6 | +0.361 | -0.658 | -1.020 |
| north_atlantic_aug | 4 | 7 | -0.195 | +0.358 | +0.553 |

## 诚实边界

- undrogued segments carry the buoy hull's effective windage (~0.4 m sphere), NOT plastic — direction/lower-bound constraint only; drogue-loss timing ±6 h; segments from the same drifter are not independent (pooled n slightly overstates effective sample size — see paired diagnostic); multiple windows × levels = multiple comparisons; per-window wind source recorded (climate-fallback windows degrade the windage interpretation)
