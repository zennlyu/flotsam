"""
opendrift_crossval — OpenDrift 独立进程交叉验证 (AN, ecosystem_evaluation §8)
================================================================================

用 **OpenDrift** (挪威气象所, GPL-2.0) 作为第二个独立实现的粒子追踪器,
在同一流场、同一组带抖动释放点上积分, 与 Flotsam numpy 内核对比终点
分离 — 量化积分器/插值的**实现一致性** (与 oracle_crossval 的 Parcels
对照同口径, 互为补充).

**GPL-2.0 隔离红线** (docs/ecosystem_evaluation.md §5):
OpenDrift 是 GPL-2.0, Flotsam 是 MIT — **绝不 import 进本进程**。
本模块只通过 **subprocess 独立进程** 调用 OpenDrift, 数据经文件交换:

    Flotsam 进程 (MIT)                OpenDrift 进程 (GPL, 独立 venv)
    ─────────────────                 ────────────────────────────────
    export_field_for_opendrift  ──►  field.nc (CF NetCDF)
    写 runner 脚本 + 参数 JSON  ──►  runner.py + release.json
    subprocess.run(venv_python) ──►  读场 → seed → run → 导出轨迹
                              ◄──  endpoints.json (终点 lon/lat)

OpenDrift 安装 (仓库外独立 venv, 不污染 Flotsam 环境):

    python3 -m venv ../.opendrift_venv
    ../.opendrift_venv/bin/python -m pip install opendrift

解释器定位优先级: 环境变量 FLOTSAM_OPENDRIFT_PYTHON > 仓库外
`../.opendrift_venv/bin/python` > PATH 上的 `opendrift_python`。
找不到 → `opendrift_available()` 返回 False, 调用方如实降级/跳过
(不伪造对照结果)。

诚实边界:
- 度量**实现一致性** (scheme + 插值), 不是物理正确性; 物理技巧以
  GDP 浮标验证战役为准;
- OpenDrift OceanDrift 默认含 wind_drift_factor=0.02, 本对照显式置 0
  (纯洋流对照); 无风 reader 时风项为 0;
- OpenDrift 用 Runge-Kutta 类积分 + 自带插值, 与 numpy Taylor-2 的
  分离含两者格式与插值差异, 不能归因到单方;
- 合成光滑场数值不外推到真实涡旋/急流场;
- landmask: 对照场为无陆地合成场时显式 fallback land_binary_mask=0,
  避免 OpenDrift 全球陆掩误杀粒子 (真实掩码场对照是后续工作)。
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from .numpy_advector import CurrentField2D
from .oracle_crossval import integrate_endpoints, separation_km

REPO_ROOT = Path(__file__).parent.parent

# OpenDrift runner 脚本模板 — 在独立 venv 进程内执行 (GPL 隔离).
# 读 field.nc + release.json → OceanDrift 积分 → 写 endpoints.json.
_RUNNER_TEMPLATE = '''\
import json, sys
import numpy as np
import pandas as pd
import xarray as xr

from opendrift.models.oceandrift import OceanDrift
from opendrift.readers import reader_netCDF_CF_generic

cfg = json.load(open(sys.argv[1]))
o = OceanDrift(loglevel=50)
# 无陆合成场: 关自动陆掩码 + fallback land=0 (须在 seed 前)
o.set_config("general:use_auto_landmask", False)
o.set_config("environment:fallback:land_binary_mask", 0)
o.set_config("seed:seafloor", False)
# 纯洋流对照: 关风滑 (默认 0.02), 关随机扩散 — 须在 seed 前设置
o.set_config("seed:wind_drift_factor", 0.0)
o.set_config("environment:fallback:horizontal_diffusivity", 0.0)
r = reader_netCDF_CF_generic.Reader(filename=cfg["field_nc"])
o.add_reader(r)
o.seed_elements(
    lon=np.asarray(cfg["lon0"]), lat=np.asarray(cfg["lat0"]),
    time=pd.Timestamp(cfg["t0_iso"]), number=len(cfg["lon0"]),
)
o.run(
    time_step=cfg["dt_s"],
    duration=pd.Timedelta(hours=cfg["duration_h"]),
    outfile=cfg["traj_nc"], export_buffer_length=1,
)
ds = xr.open_dataset(cfg["traj_nc"])
lon = ds["lon"].values[:, -1]
lat = ds["lat"].values[:, -1]
json.dump({"lon": np.asarray(lon).tolist(),
           "lat": np.asarray(lat).tolist(),
           "opendrift_version": __import__("opendrift").__version__},
          open(cfg["out_json"], "w"))
'''


def _candidate_pythons() -> list[str]:
    """OpenDrift 解释器候选 (优先级从高到低)."""
    cands = []
    env = os.environ.get("FLOTSAM_OPENDRIFT_PYTHON")
    if env:
        cands.append(env)
    cands.append(str(REPO_ROOT.parent / ".opendrift_venv" / "bin" / "python"))
    on_path = shutil.which("opendrift_python")
    if on_path:
        cands.append(on_path)
    return cands


def find_opendrift_python() -> str | None:
    """定位可导入 opendrift 的解释器; 找不到返回 None (不触发网络)."""
    for py in _candidate_pythons():
        if not Path(py).exists():
            continue
        try:
            r = subprocess.run(
                [py, "-c", "import opendrift"],
                capture_output=True, timeout=60,
            )
            if r.returncode == 0:
                return py
        except (OSError, subprocess.TimeoutExpired):
            continue
    return None


def opendrift_available() -> bool:
    """OpenDrift 独立进程是否可用 (解释器存在且可导入)."""
    return find_opendrift_python() is not None


def export_field_for_opendrift(field: CurrentField2D, path: str | Path) -> Path:
    """CurrentField2D → CF NetCDF (u/v standard_name, time/lat/lon 维).

    OpenDrift reader_netCDF_CF_generic 按 CF standard_name 识别变量;
    陆地 NaN 原样写出 (对照用无陆合成场; 含陆场需先填充, 见诚实边界).
    """
    path = Path(path)
    ds = xr.Dataset(
        {
            "u": (("time", "lat", "lon"), np.asarray(field.U),
                  {"standard_name": "x_sea_water_velocity", "units": "m s-1"}),
            "v": (("time", "lat", "lon"), np.asarray(field.V),
                  {"standard_name": "y_sea_water_velocity", "units": "m s-1"}),
        },
        coords={
            "time": pd.to_datetime(field.time, unit="s").values,
            "lat": np.asarray(field.lat),
            "lon": np.asarray(field.lon),
        },
    )
    ds.to_netcdf(path)
    return path


def opendrift_endpoints(
    field: CurrentField2D,
    release: tuple[float, float],
    t0: float,
    duration_h: float,
    dt_s: float,
    n_particles: int = 50,
    seed: int = 42,
    jitter_km: float = 0.1,
    python: str | None = None,
    workdir: str | Path | None = None,
) -> dict:
    """独立进程跑 OpenDrift, 返回同源粒子终点.

    与 oracle_crossval.integrate_endpoints 共享同一抖动起点序列
    (同 seed 同公式), 分离为纯实现差异。

    Returns:
        {"lon": ndarray, "lat": ndarray, "opendrift_version": str}

    Raises:
        RuntimeError: OpenDrift 解释器不可用或子进程失败。
    """
    py = python or find_opendrift_python()
    if py is None:
        raise RuntimeError(
            "OpenDrift 解释器不可用 (设 FLOTSAM_OPENDRIFT_PYTHON 或建 "
            "../.opendrift_venv; 见模块 docstring)"
        )

    rng = np.random.default_rng(seed)
    dlon = rng.normal(0.0, jitter_km / 1000.0 / 1.11, n_particles)
    dlat = rng.normal(0.0, jitter_km / 1000.0 / 1.11, n_particles)

    tmp = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="od_xval_"))
    tmp.mkdir(parents=True, exist_ok=True)
    field_nc = tmp / "field.nc"
    export_field_for_opendrift(field, field_nc)
    runner = tmp / "runner.py"
    runner.write_text(_RUNNER_TEMPLATE, encoding="utf-8")
    cfg = {
        "field_nc": str(field_nc),
        "lon0": (release[0] + dlon).tolist(),
        "lat0": (release[1] + dlat).tolist(),
        "t0_iso": pd.Timestamp(t0, unit="s").isoformat(),
        "dt_s": float(dt_s),
        "duration_h": float(duration_h),
        "traj_nc": str(tmp / "traj.nc"),
        "out_json": str(tmp / "endpoints.json"),
    }
    cfg_path = tmp / "release.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    r = subprocess.run(
        [py, str(runner), str(cfg_path)],
        capture_output=True, text=True, timeout=600,
    )
    if r.returncode != 0:
        raise RuntimeError(
            f"OpenDrift 子进程失败 (rc={r.returncode}): "
            f"{(r.stderr or r.stdout)[-800:]}"
        )
    out = json.loads(Path(cfg["out_json"]).read_text(encoding="utf-8"))
    return {
        "lon": np.asarray(out["lon"], dtype=np.float64),
        "lat": np.asarray(out["lat"], dtype=np.float64),
        "opendrift_version": out.get("opendrift_version", ""),
    }


def run_opendrift_crossval(
    field: CurrentField2D,
    release: tuple[float, float],
    t0: float | None = None,
    duration_h: float = 12.0,
    dt_s: float = 1800.0,
    n_particles: int = 50,
    seed: int = 42,
    python: str | None = None,
) -> dict:
    """numpy 内核 vs OpenDrift 终点分离 (实现一致性对照).

    OpenDrift 不可用时返回 {"available": False, ...} 而非抛错 —
    调用方 (报告/CLI) 如实标注未对照, 不伪造。
    """
    if t0 is None:
        t0 = float(pd.Timestamp("2024-06-01").timestamp())

    lon_c, lat_c = integrate_endpoints(
        field, release, t0, duration_h, dt_s,
        n_particles=n_particles, seed=seed,
    )

    try:
        od = opendrift_endpoints(
            field, release, t0, duration_h, dt_s,
            n_particles=n_particles, seed=seed, python=python,
        )
    except RuntimeError as e:
        return {
            "available": False,
            "mode": "opendrift-unavailable",
            "reason": str(e),
            "n_particles": n_particles,
            "duration_h": duration_h,
            "dt_s": dt_s,
            "meta": {"honest_boundary": _HONEST_BOUNDARY},
        }

    sep = separation_km(lon_c, lat_c, od["lon"], od["lat"])
    finite = sep[np.isfinite(sep)]
    return {
        "available": True,
        "mode": "opendrift-crossmodel",
        "opendrift_version": od["opendrift_version"],
        "n_particles": n_particles,
        "duration_h": duration_h,
        "dt_s": dt_s,
        "n_compared": int(len(finite)),
        "separation_km_median": (
            float(np.median(finite)) if len(finite) else float("nan")
        ),
        "separation_km_max": (
            float(np.max(finite)) if len(finite) else float("nan")
        ),
        "meta": {
            "backend_note": (
                "reference = OpenDrift OceanDrift (independent GPL-2.0 "
                "implementation, run in a separate process); separation "
                "is scheme+interpolation implementation difference"
            ),
            "honest_boundary": _HONEST_BOUNDARY,
        },
    }


_HONEST_BOUNDARY = (
    "measures implementation consistency (scheme+interpolation), not "
    "physics skill; OpenDrift is GPL-2.0 and is only ever invoked as a "
    "separate process (no code reuse, no in-process import); synthetic "
    "smooth-field numbers do not transfer to real eddy/jet fields; "
    "wind_drift_factor and horizontal_diffusivity are forced to 0 for a "
    "pure-current comparison"
)


def run_opendrift_selfcheck_benchmark(
    duration_h: float = 12.0,
    n_particles: int = 50,
    seed: int = 42,
    python: str | None = None,
) -> dict:
    """标准自检基准: 线性 + 非线性两个自检场 × OpenDrift 对照.

    与 oracle_crossval.run_selfcheck_benchmark 同口径 (同 _selfcheck_field),
    便于 numpy-vs-Parcels 与 numpy-vs-OpenDrift 两组实现一致性数字并排。
    OpenDrift 不可用时各 case 如实标 available=False。
    """
    from .oracle_crossval import _selfcheck_field

    cases = []
    for name, nl in (("linear-shear", False), ("nonlinear-sinusoidal", True)):
        field = _selfcheck_field(nl)
        res = run_opendrift_crossval(
            field, release=(122.0, 30.0),
            t0=float(pd.Timestamp("2024-06-01").timestamp()),
            duration_h=duration_h, dt_s=1800.0,
            n_particles=n_particles, seed=seed, python=python,
        )
        res["case"] = name
        cases.append(res)
    return {
        "cases": cases,
        "duration_h": duration_h,
        "n_particles": n_particles,
        "seed": seed,
        "opendrift_version": next(
            (c.get("opendrift_version") for c in cases if c.get("available")),
            None,
        ),
    }


def render_opendrift_report(results: dict) -> str:
    """自检基准结果 → markdown 报告 (诚实边界 + 复现命令齐全)."""
    cases = results.get("cases", [])
    any_avail = any(c.get("available") for c in cases)
    ver = results.get("opendrift_version")
    lines = [
        "# OpenDrift 独立进程交叉验证报告 (opendrift_crossval)",
        "",
        f"- 模式: **{'opendrift-crossmodel' if any_avail else 'opendrift-unavailable'}**"
        f"（OpenDrift {'v' + ver if ver else '未安装/不可用'}）",
        f"- 配置: {results['duration_h']:.0f} h / {results['n_particles']} 粒子"
        f" / dt=1800 s / seed={results['seed']} / 同抖动起点",
        "",
    ]
    if not any_avail:
        reason = next((c.get("reason") for c in cases if not c.get("available")), "—")
        lines += [
            f"OpenDrift 未安装/不可用 — 本报告**不含**对照数值, 不伪造。原因: {reason}",
            "安装方法见模块 docstring (仓库外独立 venv, GPL 隔离)。",
            "",
        ]
    else:
        lines += [
            "| 场 | 对照粒子 | 中位分离 (km) | 最大分离 (km) |",
            "|---|---|---|---|",
        ]
        for c in cases:
            if c.get("available"):
                lines.append(
                    f"| {c['case']} | {c['n_compared']}/{c['n_particles']} "
                    f"| {c['separation_km_median']:.4f} "
                    f"| {c['separation_km_max']:.4f} |"
                )
            else:
                lines.append(f"| {c['case']} | 未对照 | — | — |")
        lines += [
            "",
            "## 结论口径",
            "",
            "- Flotsam numpy Taylor-2 内核与 OpenDrift (独立实现) 在"
            "同一流场、同一组带抖动释放点上积分, 终点分离为**实现差异**"
            "(格式+插值), 与 oracle_crossval 的 Parcels 对照互为补充。",
            "",
        ]
    hb = next(
        (c["meta"]["honest_boundary"] for c in cases if c.get("meta")),
        _HONEST_BOUNDARY,
    )
    lines += [
        "## 诚实边界",
        "",
        f"- {hb}",
        "",
        "## 复现",
        "",
        "```bash",
        "# OpenDrift 是 GPL-2.0 — 装在仓库外独立 venv, 绝不 import 进 Flotsam",
        "python3 -m venv ../.opendrift_venv",
        "../.opendrift_venv/bin/python -m pip install opendrift",
        "python -m flotsam_pipeline.opendrift_crossval "
        "--out pipeline_output/opendrift_crossval_report.md",
        "```",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI: 标准自检场 × OpenDrift 对照 → markdown 报告."""
    import argparse

    ap = argparse.ArgumentParser(
        prog="python -m flotsam_pipeline.opendrift_crossval",
        description="numpy 内核 vs OpenDrift 独立进程交叉验证",
    )
    ap.add_argument("--out", default=None, help="markdown 报告输出路径")
    ap.add_argument("--particles", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--python", default=None,
                    help="OpenDrift 解释器路径 (默认自动定位)")
    args = ap.parse_args(argv)

    results = run_opendrift_selfcheck_benchmark(
        n_particles=args.particles, seed=args.seed, python=args.python,
    )
    report = render_opendrift_report(results)
    if args.out:
        Path(args.out).write_text(report, encoding="utf-8")
        print(f"报告已写入 {args.out}")
    else:
        print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
