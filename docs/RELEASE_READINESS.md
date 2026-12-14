# Flotsam PyPI 发布就绪审计（Wave CB1，2026-09-06）

> 目的：把 ROADMAP "Publish to PyPI once the API stabilizes" 的前置条件
> 做成**可验证的清单**——哪些就绪、哪些阻塞、哪些必须用户决策。
> 本波只修配置与文档，**不做任何发布动作**。

## 已就绪（有证据）

| 项 | 证据 |
|---|---|
| 包自洽 | `flotsam_pipeline` vendored 内核/风场，无 sys.path hack（N5，`tests/test_pipeline.py::TestPackaging`） |
| wheel 可构建 | N5 隔离构建冒烟通过；CB1 修复后根配置 `python -m build --wheel` 不含 tests（`tests/test_packaging_wheel.py`） |
| 契约双向 | 12 个版本化契约全部读写成对 + 未知版本严格拒绝（CA8 补齐最后三个读回器） |
| 测试基线 | 见 README 的 pytest 命令。2026-10-06 从开源树移除飞控适配器及其测试，旧的 1236 计数不再有效 |
| CI | GitHub Actions: pytest（非 OpenCL）+ lint（`.github/`） |
| 数据文件 | fonts（report_pdf 资源）随包（`[options.package_data]` + wheel 冒烟断言） |
| 文档 | README 双语 + 契约单一参考（contracts.md）+ CITATION.cff |

## 阻塞（发布前必须解决）

| 项 | 说明 | 状态 |
|---|---|---|
| 测试产物排除 | ~~setup.cfg find: 会把 tests 打进 wheel~~ **已修（CB1）**：pyproject `[tool.setuptools]` packages **显式枚举** + `py-modules = []`（根 conftest.py 不进） | done ✅ |
| 陈旧构建残留 | **3.4GB stray `advector-0.1.0/` + `build/lib/`** 副本持续被 bdist_wheel 打包（掩盖一切配置修复的真·元凶），已删；测试守卫 = CB1 wheel 冒烟（顶层只允许 ADVECTOR/flotsam_pipeline） | done ✅ |
| sdist 体积炸弹 | MANIFEST.in `global-include *.nc` 会把 ocean data（2.3G）+ simulation_output（1G）卷进 sdist（600s 构建超时实测）**已修**：改 `recursive-include ADVECTOR *.cl *.h` + prune tests | done ✅ |
| fonts 数据 | ~~.otf 不在 package_data 模式里~~ **已修（CB1）**：`flotsam_pipeline = fonts/*.otf, *.txt, *.ttf` | done ✅ |
| 依赖版本下限 | ~~无下限~~ **已修（CB2）**：核心依赖保守下限（numpy>=1.24 / pandas>=2.0 / scipy>=1.11 / xarray>=2024.1 / netCDF4>=1.6 / matplotlib>=3.7），下限由当前环境实测向下取稳定线 | done ✅ |
| OpenCL 依赖 | **已修（CB2）**：pyopencl/dask/tqdm 拆到 `gpu` extras（上游 OpenCL 路线，`pip install flotsam-drift[gpu]`）；审计证据：`import flotsam_pipeline` 加载 0 个 ADVECTOR 模块，守卫测试固化 | done ✅ |
| `wget` 依赖 | **已修（CB2）**：幽灵依赖删除 — 全仓库零 Python import（上游示例用 shell `wget` 命令，非 Python 包） | done ✅ |
| 长描述渲染 | `readme = "README.md"` 已配，PyPI 渲染（hero 图相对路径）未实测 | 发布时 |
| parcels ABI | parcels 3.1.4 wheel 编译于旧 numpy C-ABI（实测：numpy 2.5 下 import 发 ndarray-size-changed 警告；仅 verify extras 路径依赖它）——numpy 再大版本升级时 parcels 路径可能 break，重装 `pip install -U parcels` 或 pin numpy | 后续 Wave |
| 版本号 | **已修**：发行版名 `flotsam-drift`（PyPI 的 "flotsam" 已被无关项目占用），版本取 `flotsam_pipeline/_version.py`（0.3.0）单源；上游 `ADVECTOR._version` 只作为 vendored 血统保留 | done ✅ |

## 用户决策（非代码）

1. **包名**：PyPI 上 `flotsam` / `flotsam-pipeline` / 其他？是否已被占用需
   发布时核验（本审计不碰网络）。
2. ~~**版本号双轨**~~ **已解决**：发行版名改为 `flotsam-drift`，版本单源到
   `flotsam_pipeline/_version.py`（0.3.0），两个产品包同号。
3. **是否含 ADVECTOR**：wheel 携带上游包（血统保留）还是拆成独立 sdist？
   （CB1 保持现状：保留 + 注释说明。）
4. **push 仓库 + twine 上传**：与"不 push 只本地提交"铁律冲突，需明确放行。

## 诚实边界

- 本清单是**静态审计**：没有向 PyPI 发任何请求，没有注册/上传任何东西。
- "wheel 构建冒烟"依赖本机 build 包可用；CI 或发布环境需重验。
- 发布本身（twine / 版本策略 / README 渲染）超出 CB1 范围。

## 发布自动化（2026-12-14）

- 新增 `.github/workflows/release.yml`：`v*` tag → 构建 sdist+wheel →
  `twine check` → 上传 artifact；**不自动发布 PyPI**（需要维护者配置
  trusted publishing 后取消注释最后一步）。
- 新增 `scripts/check_version.py`：严格校验
  `_version.py` / `CITATION.cff` / 两个 README 的 BibTeX / CHANGELOG 章节。
  `make release-check` 与 release workflow 使用 `--strict`。
- **版本面已对齐（2026-12-14）**：包版本从 `0.2.0` 升到 `0.3.0`，与 CHANGELOG
  最新发布线一致；CITATION/两个 README/banner 同步，`make release-check` 通过。
  历史说明：仓库此前只有 `v0.1.0` 一个 tag，`0.2.x` 是未单独打 tag 的开发里程碑。
  现在可以按需打 `v0.3.0` tag 触发 release workflow（构建 + twine 校验 + artifact）。

## GitHub 发布与分支保护（2026-12-14）

- **GitHub Release `v0.3.0` 已发布**：tag `v0.3.0` 触发 release workflow，构建的
  `flotsam_drift-0.3.0` wheel + sdist 已作为 release 附件上传（SHA-256 见
  release notes）；`twine check` 通过。发布说明：CHANGELOG 0.3.0 段。
- **`main` 分支保护已启用**（`enforce_admins=false`，维护者可直推，CI 仍会跑）：
  - 必需检查（PR 上必过）：`Format, docs and font guards`、
    `Pytest (portable suite) (3.11)`、`Pytest (portable suite) (3.12)`、
    `Pytest (verify extras - Parcels oracle)`；要求分支为最新（strict）。
  - 要求 PR（0 approvals）、禁止 force push 与删除、要求讨论已解决。
  - `coverage` job 只在 main 运行，故意不作为 PR 必需项。
  - 若想让维护者也必须走 PR：仓库 Settings → Branches 勾选
    "Do not allow bypassing the above settings"。
- 仓库 description 与 topics 已设置（marine-debris、ocean-plastics 等）。
- **PyPI 按当前决定未发布**：发行名 `flotsam-drift`；配置 trusted publishing 后
  取消 `.github/workflows/release.yml` 注释即可自动发布 0.3.0。
