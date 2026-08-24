# 拖伞状态天然风滑实验报告 (drogue_windage)

> 区域: 140,165,30,42

| 组 | windage | n | 中位技巧 |
|---|---|---|---|
| drogued | 0.0% | 5 | +0.498 |
| drogued | 0.5% | 5 | +0.457 |
| drogued | 1.0% | 5 | +0.416 |
| drogued | 2.0% | 5 | +0.330 |
| undrogued | 0.0% | 12 | -0.055 |
| undrogued | 0.5% | 12 | -0.133 |
| undrogued | 1.0% | 12 | -0.134 |
| undrogued | 2.0% | 12 | -0.141 |

## 组间判别

- windage=0.0%: 在位 +0.498 vs 脱落 -0.055 (MW-U p=0.506)
- windage=0.5%: 在位 +0.457 vs 脱落 -0.133 (MW-U p=0.574)
- windage=1.0%: 在位 +0.416 vs 脱落 -0.134 (MW-U p=0.646)
- windage=2.0%: 在位 +0.330 vs 脱落 -0.141 (MW-U p=0.721)
- 最优 windage: {'drogued': 0.0, 'undrogued': 0.0}

## 诚实边界

- undrogued segments carry the buoy hull's effective windage (~0.4 m sphere), NOT plastic — this experiment constrains the DIRECTION and lower bound of the drifter-vs-plastic bias, not plastic parameters; drogue-loss timing has ~6 h sensor uncertainty; report n alongside every median
