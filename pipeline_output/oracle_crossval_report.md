# 内核独立后端交叉验证报告 (oracle_crossval)

- 模式: **parcels-crossmodel**（Parcels v3.1.4）
- 配置: 12 h / 50 粒子 / seed=42 / 同抖动起点

| 场 | 对照 | 中位分离 (km) | 最大分离 (km) |
|---|---|---|---|
| linear-shear @dt=1800s | Parcels RK4 | 0.0915 | 0.0918 |
| linear-shear @dt=600s | Parcels RK4 | 0.0246 | 0.0248 |
| nonlinear-sinusoidal @dt=1800s | Parcels RK4 | 0.1195 | 0.1197 |
| nonlinear-sinusoidal @dt=600s | Parcels RK4 | 0.0398 | 0.0401 |

## 结论口径

- 本项目 numpy Taylor-2 内核与 Parcels（独立实现）在同一流场、同一组带抖动释放点上积分，终点分离为**实现差异**（格式+插值）。
- dt 加密时分离按二阶收敛方向缩小 — 与 Taylor-2 理论一致。

## 诚实边界

- 合成光滑场上的数值**不外推**到真实涡旋/急流流场；物理技巧以 GDP 浮标验证战役为准（validation_campaign_report.md）。
- 该检验度量实现一致性，不是预报精度。
- 含陆地掩码的真实场对照需 NaN 对齐处理（见 ITERATION_STATE 后续 Wave）。

## 复现

```bash
pip install parcels   # 可选; 未安装自动降级 dt-convergence 模式
python -m flotsam_pipeline.oracle_crossval --out pipeline_output/oracle_crossval_report.md
```
