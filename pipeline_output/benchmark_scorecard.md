# Flotsam 漂移预测验证基准

> 生成时间：2026-08-22 02:42 ｜ 内核：numpy_advector (Taylor-2)

| 案例 | 指标 | 数值 | 阈值 | 结果 |
|---|---|---|---|---|
| uniform_flow | max position error | 0.0374 km | 0.5 | ✅ PASS |
| circular_flow | mean radius drift | 0.1380 % | 5.0 | ✅ PASS |
| pure_diffusion | σ error vs √(2KT) | 0.2150 % | 15.0 | ✅ PASS |
| windage_drift | max position error | 0.0172 km | 0.5 | ✅ PASS |
| stokes_drift | max position error | 0.0098 km | 0.5 | ✅ PASS |
| batched_release | late/early displacement ratio | 0.5000 (expect ~0.5) | 0.65 | ✅ PASS |

**总分: 6/6 通过**
