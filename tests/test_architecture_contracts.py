"""Architecture contracts — machine-enforceable invariants of the codebase.

These tests exist so that the architectural rules written down in
docs/governance/ARCHITECTURE.md cannot silently erode. Every invariant here
was measured on the repository before it was frozen; if one of them fails, the
change reintroduced entropy that the governance pass removed, or the rule needs
a deliberate, reviewed amendment (edit the constant, not the assertion).

Rules encoded:
  1. The internal import graph is acyclic.
  2. models.py (both packages) is a pure data contract with no intra-package
     imports — every layer may depend on it, it depends on nothing.
  3. Dependencies point downward: the science packages never import the web
     layer, scripts or tests.
  4. Every versioned JSON schema value has exactly one definition.
  5. flotsam_watershed depends on flotsam_pipeline through a frozen module
     surface (currently 5 modules) — new edges are a design decision.
  6. Oversized modules may only shrink (ratchet).
  7. No function body is implemented twice in different files (>=8 lines,
     docstring-insensitive AST comparison) — "deletion over accumulation".
"""

from __future__ import annotations

import ast
import collections
import hashlib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PIPELINE = REPO_ROOT / "flotsam_pipeline"
WATERSHED = REPO_ROOT / "flotsam_watershed"

SCIENCE_PACKAGES = ("flotsam_pipeline", "flotsam_watershed")
WEB_LAYER = ("web_console", "web_demo", "scripts", "tests")

# Invariant 5: the pipeline modules the watershed package is allowed to import.
# Adding an entry means "the watershed layer now needs that capability" — make
# it a deliberate, documented decision (see docs/governance/ADR).
WATERSHED_PIPELINE_SURFACE = {
    "flotsam_pipeline.models",
    "flotsam_pipeline.numpy_advector",
    "flotsam_pipeline.beaching",
    "flotsam_pipeline.eig_planner",
    "flotsam_pipeline.report_pdf",
    # E-33: 版本常量. 两个产品包同一个发行版 → 同号, 这是唯一的数据边,
    # 不含任何行为/类型依赖 (改动见 flotsam_pipeline/_version.py).
    "flotsam_pipeline._version",
}

# Invariant 6: line-count ceilings. These may only DECREASE. Raising a ceiling
# re-opens the god-module problem this governance pass is closing; split the
# file instead.
SIZE_CEILINGS = {
    # E-40: seasonal_fate 拆成三个模块 (情景/气候态 + 空间产品 + 输运/熵)
    # E-35/E-40: 验证逻辑并入被验证的模块 (prob_validation -> ensemble,
    # seasonal_validation -> seasonal)
    "flotsam_pipeline/ensemble.py": 772,
    "flotsam_pipeline/seasonal.py": 544,
    "flotsam_pipeline/seasonal_fate.py": 1275,
    "flotsam_pipeline/seasonal_fate_transport.py": 713,
    "flotsam_pipeline/seasonal_fate_maps.py": 424,
    # E-48: 渲染 (report) 从实验模块拆出
    "flotsam_pipeline/recovery_validation.py": 1178,
    "flotsam_pipeline/recovery_validation_report.py": 931,
    # 1447 -> 731: E-49 把目录生命周期/回放/CLI 定义拆成 run_store / run_replay / run_cli
    "flotsam_pipeline/run_pipeline.py": 731,
    "flotsam_pipeline/run_replay.py": 399,
    "flotsam_pipeline/run_cli.py": 290,
    "flotsam_pipeline/run_store.py": 98,
    "flotsam_pipeline/recovery.py": 1049,
    "flotsam_pipeline/validation_campaign.py": 1016,
    "flotsam_pipeline/drogue_campaign.py": 983,
    # 904 -> 930: blueprint_rc 的字体策略参数与说明 (E-41); 之后只许降.
    "flotsam_pipeline/report_pdf.py": 930,
    # 879: 一次性重排 (black 26.1 把长调用展开) 抬了 5 行; 之后只许降.
    "flotsam_pipeline/beaching_validation.py": 879,
    "flotsam_watershed/geo_importer.py": 988,
    "flotsam_watershed/run_sandbox.py": 898,
    "flotsam_watershed/autonomy_bridge.py": 803,
    # 2206 -> 2212: /manifest 增加了"仅有计划"的旧归档兜底 (E-26); 之后只许降.
    "web_console/app.py": 2212,
    # 3418 -> 3506: 图层注册表 (E-24) 把四处声明收敛成一张表 + 生成式开关面板;
    # 3506 -> 3535: 模态/状态行/图标 helper (E-23) 替掉 35 处手写 style/className.
    # 两次都是"声明 + 封装"换掉会漂移的重复, 之后只许降.
    # 3535 -> 3505: 删掉前端自带的一份 run-manifest 形状 (E-26)
    # 3505 -> 3514: scoredHorizonH() 读服务端下发的已评分时长 (E-25); 之后只许降.
    "web_console/static/console.js": 3514,
    # 1156 -> 1169: 连接态/校准失败态接真实请求结果 (E-47)
    "web_console/static/watershed.js": 1169,
    # E-31: the 15.3k-line test monolith was split by domain; these are its parts.
    # 2999 -> 3001: E2E/网络测试打 slow/network marker (+2, 见 CHANGELOG DX)
    "tests/test_seasonal_fate.py": 3001,
    "tests/test_console_api.py": 3069,
    "tests/test_analysis_planners.py": 2530,
    # CI 修复: emulator 测试的 skipif 守卫 (+1 行, 见 CHANGELOG CI 条目);
    # DX: TestEmulator 再加 slow marker (+1, 见 CHANGELOG); 之后只许降.
    "tests/test_pipeline_core.py": 1766,
    # 1397 -> 1410: 打包守卫改为按相对路径排除 + 排除自身 + 扫描量断言
    # (此前在 .worktrees/ 检出里静默失效, 整个重构期间没执行过)
    "tests/test_cli.py": 1464,
    "tests/test_beaching.py": 1120,
    "tests/test_recovery.py": 1058,
    "tests/test_forcing.py": 984,
}


def _module_paths():
    for pkg in SCIENCE_PACKAGES:
        for path in (REPO_ROOT / pkg).rglob("*.py"):
            if "__pycache__" in path.parts:
                continue
            yield path


def _module_name(path: Path) -> str:
    rel = path.relative_to(REPO_ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _internal_imports(path: Path) -> set[str]:
    """Absolute internal module names imported by *path* (relative resolved)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    own = _module_name(path).split(".")
    package_parts = own[:-1] if path.name != "__init__.py" else own
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package_parts[: len(package_parts) - (node.level - 1)]
                target = ".".join(base + ([node.module] if node.module else []))
                found.add(target)
            elif node.module:
                found.add(node.module)
    return found


def _is_internal(name: str) -> bool:
    return name.split(".")[0] in SCIENCE_PACKAGES


def test_import_graph_is_acyclic():
    """Invariant 1: no import cycles inside the science packages."""
    graph: dict[str, set[str]] = {}
    known = {_module_name(p) for p in _module_paths()}
    # 非空断言: 扫描范围若塌成空集, "无环" 会变成永远成立的假绿
    # (打包守卫就这样静默失效过一次, 见 test_cli.py 的同名教训).
    assert len(known) > 90, f"导入图只收到 {len(known)} 个模块 — 扫描根不对?"
    for path in _module_paths():
        mod = _module_name(path)
        edges = set()
        for name in _internal_imports(path):
            candidate = name
            while candidate and candidate not in known:
                candidate = candidate.rsplit(".", 1)[0] if "." in candidate else ""
            if candidate and candidate != mod:
                edges.add(candidate)
        graph[mod] = edges

    WHITE, GREY, BLACK = 0, 1, 2
    color = collections.defaultdict(int)
    cycles: list[list[str]] = []

    def visit(node: str, stack: list[str]) -> None:
        color[node] = GREY
        stack.append(node)
        for nxt in sorted(graph.get(node, ())):
            if color[nxt] == GREY:
                cycles.append(stack[stack.index(nxt) :] + [nxt])
            elif color[nxt] == WHITE:
                visit(nxt, stack)
        stack.pop()
        color[node] = BLACK

    for node in sorted(graph):
        if color[node] == WHITE:
            visit(node, [])
    assert not cycles, f"import cycle(s) detected: {cycles}"


def test_models_is_a_pure_contract():
    """Invariant 2: models.py depends on nothing inside its own package."""
    for pkg in SCIENCE_PACKAGES:
        path = REPO_ROOT / pkg / "models.py"
        internal = {n for n in _internal_imports(path) if _is_internal(n)}
        assert not internal, (
            f"{pkg}/models.py must stay a pure data contract, "
            f"but imports {sorted(internal)}"
        )


def test_science_packages_never_import_the_web_layer():
    """Invariant 3: dependencies point downward."""
    offenders = []
    for path in _module_paths():
        for name in _internal_imports(path):
            if name.split(".")[0] in WEB_LAYER:
                offenders.append(f"{_module_name(path)} -> {name}")
    assert not offenders, f"science packages must not import the web layer: {offenders}"


def test_every_schema_value_is_defined_once():
    """Invariant 4: one definition per versioned JSON schema."""
    seen: dict[str, list[str]] = collections.defaultdict(list)
    for pkg in SCIENCE_PACKAGES + ("web_console",):
        for path in (REPO_ROOT / pkg).rglob("*.py"):
            if "__pycache__" in path.parts:
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in tree.body:
                if not isinstance(node, ast.Assign):
                    continue
                if not (
                    isinstance(node.value, ast.Constant)
                    and isinstance(node.value.value, str)
                ):
                    continue
                if not node.value.value.startswith("flotsam."):
                    continue
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id.isupper():
                        seen[node.value.value].append(
                            f"{path.relative_to(REPO_ROOT)}:{target.id}"
                        )
    duplicates = {k: v for k, v in seen.items() if len(v) > 1}
    assert not duplicates, f"schema value defined in more than one place: {duplicates}"


def test_watershed_pipeline_dependency_surface():
    """Invariant 5: the watershed -> pipeline surface stays frozen."""
    edges = set()
    for path in WATERSHED.rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        for name in _internal_imports(path):
            if name.startswith("flotsam_pipeline"):
                edges.add(name)
    unexpected = edges - WATERSHED_PIPELINE_SURFACE
    assert not unexpected, (
        "flotsam_watershed imports pipeline modules outside the frozen surface: "
        f"{sorted(unexpected)} — amend WATERSHED_PIPELINE_SURFACE deliberately"
    )


def test_module_size_ratchet():
    """Invariant 6: oversized modules may only shrink."""
    over = []
    for rel, ceiling in SIZE_CEILINGS.items():
        path = REPO_ROOT / rel
        if not path.exists():
            continue
        lines = len(path.read_text(encoding="utf-8").splitlines())
        if lines > ceiling:
            over.append(f"{rel}: {lines} > {ceiling}")
    assert not over, (
        "module grew past its size ceiling (split it, or lower the ceiling "
        f"once you do): {over}"
    )


_DUP_SCAN_ROOTS = (
    "flotsam_pipeline",
    "flotsam_watershed",
    "web_console",
    "web_demo",
    "scripts",
    "tests",
)
_DUP_MIN_LINES = 8


def _body_fingerprint(node: ast.FunctionDef) -> str | None:
    """函数体 (去 docstring) 的 AST 指纹; 空体返回 None."""
    body = node.body
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        body = body[1:]
    if not body:
        return None
    return hashlib.md5(
        ast.dump(ast.Module(body=body, type_ignores=[])).encode()
    ).hexdigest()


def test_no_duplicate_implementations():
    """Invariant 7: 同一实现不得在第二个文件里存副本.

    ≥8 行、docstring 之外的 AST 同构即视为平行实现. 这条守卫把每轮人工跑的
    重复扫描固定下来 (治理期间 16 组 → 0 组). 已知盲点: 只看函数体不看签名,
    所以"同一份体 + 不同默认参数"不会被它判为重复 — 迁移时仍须逐个人工比对.
    """
    groups: dict[str, list[str]] = collections.defaultdict(list)
    scanned = 0
    for root in _DUP_SCAN_ROOTS:
        base = REPO_ROOT / root
        if not base.exists():
            continue
        for path in base.rglob("*.py"):
            if "__pycache__" in path.parts:
                continue
            scanned += 1
            tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"))
            rel = path.relative_to(REPO_ROOT)
            for node in ast.walk(tree):
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                if node.end_lineno - node.lineno + 1 < _DUP_MIN_LINES:
                    continue
                fp = _body_fingerprint(node)
                if fp is None:
                    continue
                groups[fp].append(f"{rel}:{node.name}")

    assert scanned > 100, f"只扫到 {scanned} 个文件 — 扫描根不对?"
    dupes = [
        locs for locs in groups.values() if len({loc.split(":")[0] for loc in locs}) > 1
    ]
    assert (
        not dupes
    ), f"发现 {len(dupes)} 组跨文件同构件数 (只留一份, 其余改为导入): " + "; ".join(
        " | ".join(sorted(d)) for d in dupes[:5]
    )
