# HYCOM × GLORYS12 双源流场交叉对照报告
## 场级 (A=HYCOM 视角网格点)
- 样本数 1500
- U 分量: bias -0.0163 m/s, RMSE 0.0745 m/s, corr 0.367
- V 分量: bias +0.0224 m/s, RMSE 0.0757 m/s, corr 0.617
## 轨迹级 (同内核积分两场, 同抖动起点)
- 配对 200/200 粒子
- 终点分离: 中位 **7.20 km**, 最大 7.21 km
- 平均终点: A (122.483, 29.926) → B (122.478, 29.991)
## 诚实边界
- 统计口径为 'HYCOM 网格视角下采样 GLORYS' (双线性插值);
- 轨迹对照度量**流场输入差异**的下游影响 (同一积分器),
  积分器实现差异见 oracle_crossval 报告;
- 单窗口单区域的结果不外推全球; 业务化建议按月滚动监控。
## 独立对照源的意义
cross-validation across independent analysis systems (different agencies, different assimilation schemes) 是业务化预报可信度的基本要求 — 单源预报无法区分'流场误差'与'模型误差'.