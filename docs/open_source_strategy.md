# 开源范围

> 2026-10-06 重写。此前一版写于仓库还没有真实风场和同化的时候，状态已失效。
> 验证记录：[VALIDATION.md](VALIDATION.md)。往后做什么：[TECHNICAL_ROUTE.md](TECHNICAL_ROUTE.md)。

## 结论

公开这个仓库里的**软件**：漂移内核、强迫场接口、仿真闭环、同化、报告、任务控制台、验证脚本。

不公开、也不放进本仓库的：飞控、机载视觉、检测模型、空域与飞行运营、打捞装置控制、客户交付系统。

许可证是 MIT。上游 ADVECT V1.0（The Ocean Cleanup，Boyan Slat，2021）同样是 MIT，说明见仓库根目录 `NOTICE`。

## 公开时仓库里有什么

- NumPy 2D 内核与上游 OpenCL 2D/3D 内核
- HYCOM、ECCO、ERA5、Stokes、河流、可选 GLORYS / FVCOM 的读取与离线回退
- 仿真巡测、贝叶斯同化、报告、拦截点建议、反向追踪
- 人工或外部系统用 `flotsam.observations/v1` 上传观测后再回放
- 9 个河口的演示配置、Mission Console、Docker 样例场
- 已跑完的验证报告（见 VALIDATION.md）

## 公开时仓库里没有什么

- 飞控驱动、地面站协议、航点上传实现（`hardware_adapter.py` 已从本版本删除）
- 相机、视觉模型、检测训练集
- 外场投放的合作提案与执行方案（不随软件发布）
- 真实拦网控制。`RecoveryExecutor` 没有实现
- NASA / Copernicus 账号、洋流缓存、大体积 NetCDF（`.gitignore` 已排除）

`satellite_io.py` 只把已有的检测记录映射成观测 JSON，里面没有分类器。

## 社区可以做什么

- 新的公开强迫场读取、数值对照、文档翻译、控制台可读性
- 用自己的河口配置跑演示，并按 VALIDATION.md 的口径附上浮标或海滩对照

不要提交飞控、视觉模型或运营流程。那些不在这个仓库的范围内。

## 发布状态

远程 `github.com/zennlyu/flotsam` 在整理本文件时仍是 private。把仓库改为 public 是另一步，不在文档修改里完成。PyPI 尚未发布，包名与版本号还是双轨（`ADVECTOR` 0.1.0 与 `flotsam_pipeline` 0.3.0）。

## 状态更新（2026-12-14）

仓库已 public；GitHub Release `v0.3.0` 已发布（含 CI 构建的 wheel + sdist，
见 [RELEASE_READINESS.md](RELEASE_READINESS.md)）；`main` 已启用分支保护。
PyPI 仍未发布（按当前决定），发行名保留为 `flotsam-drift`。
