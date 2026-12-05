# `flotsam_watershed` — 流域“陆域—河网—水库”全自动塑料清扫与拦截数字孪生

`flotsam_watershed` 是挂载于本仓库的平行流域系统包，保持对 `flotsam_pipeline` 的**严格单向依赖**（`flotsam_pipeline` 永不反向导入本包），并维持零重型 GIS / OR / ML 外部依赖（仅基于 NumPy / SciPy 与标准库）。

## 闭环架构总览 (`L1 -> L2 -> L2.5 -> L3 -> Bridge`)

- **L1-A 陆域风险先验与无人机 EIG 规划 (`land_prior.py`)**: 综合路网距离、聚落边界、地形洼地 TPI、转运站服务缺口与历史清理点威布尔反弹风险，计算陆域先验分布；未经观测确认前先验封顶 `0.55`，杜绝未核实直接派单。
- **上下文感知防大棚虚警同化 (`site_assimilation.py`, `watershed_simulator.py`)**: 将农村覆膜农田/塑料大棚等先验 `p_fa` 与上下文阈值联动，并通过二阶段低空 3D 体积测算压制大棚误派。
- **L1-B 暴雨径流—风力冲刷动员 (`land_mobilization.py`)**: 基于 SCS-CN 产流、D8 汇流路由与阵风驱动塑料脱附输移至 1D 河段；单步与总质量守恒精确到浮点级。
- **L2 1D 树状河网滞留—释放—拦污求解 (`river_network.py`, `river_calibration.py`)**: 基于离散时间滞留-再悬浮 ODE 演化各河段漂浮负荷并支持示踪反演与步-歇随机过程等价性核验 (`verify_step_rest_equivalence`)。
- **L2.5 下游湖泊/水库风生流耦合与 USV 避障调度 (`lake_circulation.py`, `usv_planner.py`)**: 将河口出流 `ReachOutlet -> ReleaseSource` 与水库风生流+吞吐流耦合，调用 `flotsam_pipeline.beaching.advect_with_beaching` 识别库湾热点，并基于 `water_mask` 8 邻域 Dijkstra（防穿陆与对角切角）规划 USV 多趟收捞航线、动画轨迹帧与下游河口/海洋交接包。
- **L3 源-汇联合 MILP + 多趟车 CVRP (`cleanup_optimizer.py`)**: 基于 `scipy.optimize.milp` 联合分配陆域清运车（含 `scipy.sparse.csgraph.dijkstra` 多趟路网时限约束）与河道卡口拦污预算，并在 L2 非线性河道物理场中公平评估四组策略。
- **外部 3D/飞控纯契约桥接、自定义地理导入与多周飞轮 (`autonomy_bridge.py`, `geo_importer.py`)**: 支持 ESRI ASCII DEM（Priority-Flood 填洼）+ GeoJSON 导入、Open-Meteo 在线气象（离线自动降级）、`flotsam.mission-plan/v1` 导出、外部识别 JSON 回放决策，并通过 SQLite `WatershedEvidenceLedger` 追踪外包虚报退单与惯犯反弹周期学习。
- **离线报告、极限压测与 4D 控制台 (`/watershed`, `report_pdf.py`, `stress_benchmark.py`)**: 渲染含 USV 航线的 3 页蓝图风 PDF 汇报 (`render_watershed_pdf`)、5 场景红蓝压测 (`run_stress_benchmark`)，以及支持 `T-24h..T+48h` 4D 全自主闭环回放的交互式 Mission Console。

## 常用命令行入口

```bash
# 运行 48h 暴雨清扫沙盘（支持 --source linan_township_imported 与 --openmeteo）
python -m flotsam_watershed.run_sandbox --budget 6500 --seed 17 --out watershed_output/sandbox_latest --json

# 运行 5 大边界场景红蓝对抗压测（基准流域 / 85mm·h⁻¹特大暴雨 / ¥3200紧预算 / 风驱径流 / 导入乡镇DEM）
python -m flotsam_watershed.stress_benchmark --json

# 启动 Web Mission Console 并访问流域沙盘 /watershed
uvicorn web_console.app:app --reload
```

## 科学成熟度分级声明 (A / B / C / D)

| 层级 / 模块 | 当前分级 | 诚实边界说明 |
| :--- | :---: | :--- |
| 质量守恒 / Dijkstra / MILP 求解器与契约校验 | **A** | L1/L2 守恒残差 $<10^{-14}\,\mathrm{t}$，已由确定性单测与压测断言覆盖 |
| L2 步-歇示踪等价性 / L2.5 水库耦合 / Priority-Flood DEM 填洼 | **B** | 基于连续-蒙特卡洛互验及内部公开水系测试；仍待真实野外观测站标定 |
| 偷倒先验、大棚虚警率、清扫返工及经济效用系数 | **C** | 参数化经验先验，用于相对策略对比与敏感度分析，不应直接视作特定县域统计真值 |
| 无人机飞控固件 / 机载视觉权重 / 外部 3D 物理引擎 | **D** | 本仓库**不包含**飞控固件或深度学习权重，仅通过 `flotsam.mission-plan/v1` 与 JSON 契约解耦对接 |
