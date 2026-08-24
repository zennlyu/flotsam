# 跨源闭环实验报告 (AV): GLORYS 当真相, HYCOM 当预测

> 区域: bbox=(122.0, 126.0, 29.5, 33.0)

同一批释放粒子分别由两家独立业务系统输运: 预测侧用 HYCOM 建
先验并规划无人机; 真相侧用 GLORYS 输运生成真相粒子群。
无人机对真相勘察的观测回流同化后, 度量定位能力的变化。'质量盒' = 覆盖对应分布 X% 质量的最小格集 (搜索论口径)。

| 指标 | 先验 | 后验 | 变化 |
|---|---|---|---|
| 真相落入预测质量盒 70% | 0.589 | 0.875 | +0.287 |
| 真相落入预测质量盒 90% | 0.592 | 0.879 | +0.287 |
| 覆盖 80% 真相所需格数 | 6 | 3 | -3 |

- 观测条数: 80 (p_detect=0.85)
- 真相粒子: 1500 在域内

**判读**: 质量盒命中率提升 > 0 即闭环在该分歧量级下收敛; ≤ 0 说明
当前勘察/同化配置在该分歧下无增益 (诚实记录, 不调参粉饰)。

---
**诚实边界**: GLORYS is an INDEPENDENT MODEL, not reality — this experiment answers 'when truth disagrees with prediction by the amount two operational systems disagree, does survey+assimilation converge?', NOT real-ocean validation; definitive closure requires the deploy-track-recover field experiment; single-window single-region result, do not extrapolate.