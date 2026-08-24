# 拖伞状态天然风滑实验 — 多窗口战役报告 (AM)

> 生成时间: 2026-08-24 07:39 ｜ 窗口数: 7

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

## 池化组间判别 (跨窗口)

| windage | 在位 n | 在位中位技巧 | 脱落 n | 脱落中位技巧 | MW-U p |
|---|---|---|---|---|---|
| 0.0% | 24 | +0.187 | 54 | +0.305 | 0.824 |
| 0.5% | 24 | +0.181 | 54 | +0.267 | 0.653 |
| 1.0% | 24 | +0.150 | 54 | +0.217 | 0.541 |
| 2.0% | 24 | +0.057 | 54 | +0.023 | 0.512 |

## 逐段 Δskill = skill(w) − skill(0)

每段自己做对照, 剥离流场本身技巧的混杂, 只留 windage 边际效应.

| windage | 在位 Δ中位 (n) | 脱落 Δ中位 (n) | MW-U p |
|---|---|---|---|
| 0.5% | -0.026 (24) | +0.019 (54) | 0.439 |
| 1.0% | -0.064 (24) | +0.024 (54) | 0.445 |
| 2.0% | -0.137 (24) | -0.086 (54) | 0.585 |

## 同浮标配对诊断

同一浮标丢失拖伞前后各有一段 (最强对照): **4** 对

| 窗口 | 浮标 | windage | 在位技巧 | 脱落技巧 | Δ |
|---|---|---|---|---|---|
| kuroshio_aug | kuroshio_aug:300534064299340 | 0.0% | +0.561 | -3.582 | -4.143 |
| kuroshio_aug | kuroshio_aug:300534064299340 | 0.5% | +0.482 | -3.793 | -4.275 |
| kuroshio_aug | kuroshio_aug:300534064299340 | 1.0% | +0.396 | -4.003 | -4.399 |
| kuroshio_aug | kuroshio_aug:300534064299340 | 2.0% | +0.217 | -4.422 | -4.639 |

## 可引用性判定 (预注册判据)

- 判据: windage=0 档池化后两组各 n ≥ 20
- 实际: 在位 n=24, 脱落 n=54
- 可检测效应量 (AR): 最小可检测 Δskill=0.533 (80% 统计力), 观测 Δ=+0.118
- **判定: citable_null_result**
- 两组池化 n=24/54 ≥ 20, MW-U p=0.824 ≥ 0.05 → 有统计力的负结果 (null result), 可引用; 最小可检测 Δskill=0.533 (80% 统计力), 观测 Δ=+0.118 — 本负结果仅能排除 |Δ|≥0.533 的效应, 不能断言无效应

## 诚实边界

- undrogued segments carry the buoy hull's effective windage (~0.4 m sphere), NOT plastic — direction/lower-bound constraint only; drogue-loss timing ±6 h; segments from the same drifter are not independent (pooled n slightly overstates effective sample size — see paired diagnostic); multiple windows × levels = multiple comparisons; per-window wind source recorded (climate-fallback windows degrade the windage interpretation)
