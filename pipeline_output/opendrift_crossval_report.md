# OpenDrift 独立进程交叉验证报告 (opendrift_crossval)

- 模式: **opendrift-crossmodel**（OpenDrift v1.14.10）
- 配置: 12 h / 50 粒子 / dt=1800 s / seed=42 / 同抖动起点

| 场 | 对照粒子 | 中位分离 (km) | 最大分离 (km) |
|---|---|---|---|
| linear-shear | 50/50 | 0.0003 | 0.0005 |
| nonlinear-sinusoidal | 50/50 | 0.0005 | 0.0007 |
| coastal-masked | 50/50 | 2.2069 | 2.2237 |

掩码场配对统计: 对照 50/50, numpy 侧排除 0, OpenDrift 侧排除 0 (陆地 NaN→0.0 填充; numpy 冻结 vs OpenDrift 爬行, 分离预期 O(1 格))。

## 结论口径

- Flotsam numpy Taylor-2 内核与 OpenDrift (独立实现) 在同一流场、同一组带抖动释放点上积分, 终点分离为**实现差异**(格式+插值), 与 oracle_crossval 的 Parcels 对照互为补充。
- 掩码场: 两侧海岸语义不同 (numpy 冻结 / OpenDrift 填充后爬行), 分离 O(1 格) 是预期行为, 与 AI1 Parcels masked 结论对称。

## 诚实边界

- measures implementation consistency (scheme+interpolation), not physics skill; OpenDrift is GPL-2.0 and is only ever invoked as a separate process (no code reuse, no in-process import); synthetic smooth-field numbers do not transfer to real eddy/jet fields; wind_drift_factor and horizontal_diffusivity are forced to 0 for a pure-current comparison

## 复现

```bash
# OpenDrift 是 GPL-2.0 — 装在仓库外独立 venv, 绝不 import 进 Flotsam
python3 -m venv ../.opendrift_venv
../.opendrift_venv/bin/python -m pip install opendrift
python -m flotsam_pipeline.opendrift_crossval --out pipeline_output/opendrift_crossval_report.md
```
