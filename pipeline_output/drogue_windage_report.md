# 拖伞状态天然风滑实验 — 多窗口战役报告 (AM)

> 生成时间: 2026-08-24 08:45 ｜ 窗口数: 13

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
| north_atlantic_aug | 12 | 0 | 0 | — | 历史流场拉取失败: GLBy0.08 OpenDAP 打开失败: [Errno -70] NetCDF: DAP server error: 'https://tds.hycom.org/thredds/dodsC/GLBy0.08/expt_93.0' |

## 池化组间判别 (跨窗口)

| windage | 在位 n | 在位中位技巧 | 脱落 n | 脱落中位技巧 | MW-U p |
|---|---|---|---|---|---|
| 0.0% | 50 | -0.140 | 150 | +0.184 | 0.146 |
| 0.5% | 50 | -0.130 | 150 | +0.226 | 0.110 |
| 1.0% | 50 | -0.092 | 150 | +0.205 | 0.113 |
| 2.0% | 50 | -0.099 | 150 | +0.173 | 0.118 |

## 逐段 Δskill = skill(w) − skill(0)

每段自己做对照, 剥离流场本身技巧的混杂, 只留 windage 边际效应.

| windage | 在位 Δ中位 (n) | 脱落 Δ中位 (n) | MW-U p |
|---|---|---|---|
| 0.5% | -0.014 (50) | +0.012 (150) | 0.216 |
| 1.0% | -0.037 (50) | +0.014 (150) | 0.208 |
| 2.0% | -0.129 (50) | -0.046 (150) | 0.274 |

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
- 实际: 在位 n=50, 脱落 n=150
- 可检测效应量 (AR): 最小可检测 Δskill=0.370 (80% 统计力), 观测 Δ=+0.323
- **判定: citable_null_result**
- 两组池化 n=50/150 ≥ 20, MW-U p=0.146 ≥ 0.05 → 有统计力的负结果 (null result), 可引用; 最小可检测 Δskill=0.370 (80% 统计力), 观测 Δ=+0.323 — 本负结果仅能排除 |Δ|≥0.370 的效应, 不能断言无效应

## 诚实边界

- undrogued segments carry the buoy hull's effective windage (~0.4 m sphere), NOT plastic — direction/lower-bound constraint only; drogue-loss timing ±6 h; segments from the same drifter are not independent (pooled n slightly overstates effective sample size — see paired diagnostic); multiple windows × levels = multiple comparisons; per-window wind source recorded (climate-fallback windows degrade the windage interpretation)
