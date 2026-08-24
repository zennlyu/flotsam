# 向岸输运参数化扫描 vs 真实海滩垃圾报告 (AL3)

> 海域：3. Southern North Sea ｜ 数据源：OSPAR ODIMS Marine Litter Beach Monitoring ｜ 流场：HYCOM GLBy0.08 1/12° 历史分析

均匀离岸释放 1200 粒子（336 h, seed=42）, speed×band 全积网格扫描（固定种子配对比较），逐海滩最近邻分配 vs OSPAR items/100m Spearman 秩相关。

**基线**（speed=0, 复现 AB 口径）: ρ=-0.113, p=0.727, 搁浅率 8%
**best 格**（多重比较下仅作假设生成）: speed=2.0 cm/s, band=50 km → ρ=+0.175, p=0.586, 搁浅率 20%

## ρ 矩阵 (speed × band)

| speed (m/s) | band (km) | 搁浅粒数 | 搁浅率 | Spearman ρ | p | n |
|---|---|---|---|---|---|---|
| 0 | 10 | 96 | 8% | -0.113 ←基线 | 0.727 | 12 |
| 0 | 25 | 96 | 8% | -0.113 | 0.727 | 12 |
| 0 | 50 | 96 | 8% | -0.113 | 0.727 | 12 |
| 0.01 | 10 | 134 | 11% | +0.105 | 0.744 | 12 |
| 0.01 | 25 | 149 | 12% | -0.014 | 0.966 | 12 |
| 0.01 | 50 | 157 | 13% | -0.011 | 0.974 | 12 |
| 0.02 | 10 | 155 | 13% | -0.060 | 0.853 | 12 |
| 0.02 | 25 | 194 | 16% | +0.119 | 0.713 | 12 |
| 0.02 | 50 | 234 | 20% | +0.175 ←best | 0.586 | 12 |
| 0.03 | 10 | 175 | 15% | +0.042 | 0.896 | 12 |
| 0.03 | 25 | 220 | 18% | +0.158 | 0.625 | 12 |
| 0.03 | 50 | 278 | 23% | +0.000 | 1.000 | 12 |
| 0.05 | 10 | 189 | 16% | +0.028 | 0.931 | 12 |
| 0.05 | 25 | 252 | 21% | +0.144 | 0.656 | 12 |
| 0.05 | 50 | 328 | 27% | +0.116 | 0.721 | 12 |

## 多重比较警告（预先注册口径）

- 对同一份观测扫 K 个配置后取最大 ρ，即使模型无效也会系统性高报"最佳"表现 — best 格的 ρ **只是假设生成**，须在独立窗口/独立海域复验后方可作为确认结论；
- 若全格 ρ 均不显著为正，结论 = "常数速度向岸参数化不足以解释该海域海滩垃圾空间排序"（可辩护负结果，与 AB/AC 口径一致）；
- speed=0 各 band 对照格结果应逐位一致（band 无速度即无效），作为扫描管线自检。

---
**诚实边界**: Constant-speed onshore transport is a crude wave-setup proxy (no breaking/tidal-pumping variability); uniform offshore proxy source, stock-vs-increment mismatch, rank-order only (inherited from Wave AB). Sweep = MULTIPLE COMPARISONS on one observation set: the best cell's rho is hypothesis-generating ONLY and must be confirmed on an independent window/region before any claim; all-negative grid = defensible negative result (parameterization insufficient), not a bug to be tuned away.