"""
fvcom_coops — NOAA CO-OPS 真实 FVCOM 非结构网格流场接入 (AQ, ROADMAP Phase 4)
==============================================================================

Wave AP 建好了 SCHISM/FVCOM 非结构网格 → 规则网格 → CurrentField2D 的
适配器, 但其诚实边界明确写着"未经真实模型输出文件端到端验证"。Wave AQ
用**真实 NOAA CO-OPS 业务化河口预报系统 (OFS) 的 FVCOM 输出**闭合这条
边界 — 这些是全球少数公开、免注册、近实时的非结构网格水动力产品。

数据源 (NOAA CO-OPS THREDDS / OpenDAP, 零注册免费):
    https://opendap.co-ops.nos.noaa.gov/thredds/
    - NGOFS2 (北墨西哥湾), CBOFS/GOMOFS/DBOFS/SFBOFS 等均为 FVCOM;
    - 文件布局: lon/lat (node) + lonc/latc (单元中心) +
      u/v (time, siglay, nele), 速度在单元中心 — 正是 AP 解析器认的布局;
    - 路径约定: NOAA/{MODEL}/MODELS/{YYYY}/{MM}/{DD}/
      {model}.t{HH}z.{YYYYMMDD}.fields.{fNNN|nNNN}.nc
      (fNNN = 预报第 N 小时, nNNN = nowcast; 每 3 小时一个文件, 每文件 1 时刻)。

设计 (务实取舍, 与 hycom_currents 一致):
    - 只拉 **bbox 子集 + 表层 (siglay=0)**, 避免全量下载 (全域单文件 ~600 MB);
    - 用 netCDF4 直接读**整层再内存裁剪**: OpenDAP 对非连续 (strided)
      索引读取极慢, 整层一次读 ~4 s, 内存裁剪 bbox 可忽略;
    - 经度从 FVCOM 的 [0,360) 归一到 [-180,180), 与 ECCO/HYCOM/管线一致;
    - netCDF4 返回 masked array (陆地/缺测单元) → 统一 NaN 填充
      (UnstructuredVelocity.__post_init__ 归一, scipy Delaunay 拒绝 masked);
    - 拉取结果缓存为本地 NetCDF, 重复运行零网络开销;
    - 网络/服务不可达 → 抛 RuntimeError, 调用方 (测试) 自动 skip 不阻塞 CI。

与 AP 的关系: 本模块产出 UnstructuredVelocity, 交给
`unstructured_io.unstructured_to_current_field` → CurrentField2D →
build_nested_field (W15) / advect_2d。即 AP 适配器的"真实数据侧"落地。

诚实边界:
    - 只取表层 siglay=0, 深层/三维不在范围;
    - bbox 内存裁剪对全域单文件需先读整层 (~数十 MB/层), 大区域多时刻
      会放大内存 — 验证场景用小 bbox + 少时刻;
    - 业务化 OFS 文件保留期有限 (通常数周), 历史回溯不可得 — 这是
      "近实时验证"而非"历史再分析";
    - FVCOM 单元中心散点插值仍是一阶近似 (继承 AP 诚实边界)。
"""

from __future__ import annotations

import re
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from .unstructured_io import UnstructuredVelocity

# NOAA CO-OPS THREDDS 根
COOPS_THREDDS = "https://opendap.co-ops.nos.noaa.gov/thredds"
DEFAULT_TIMEOUT_S = 60.0

# 公开 FVCOM 型 OFS (非结构网格)。ROMS 型 (CBOFS 等曲线网格) 不在此列。
FVCOM_MODELS = {
    "NGOFS2",  # 北墨西哥湾
    "CIOFS",  # Cook Inlet
    "SFBay",  # 旧金山湾 (SFBOFS)
}


# ============================================================
# THREDDS 目录导航 → 可用 field 文件清单
# ============================================================
def _fetch_text(url: str, timeout_s: float = DEFAULT_TIMEOUT_S) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "flotsam/aq"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return resp.read().decode("utf-8", errors="replace")


def coops_day_catalog_url(model: str, ymd: str) -> str:
    """某模型某日 (YYYYMMDD) 的 THREDDS 日目录 URL."""
    y, m, d = ymd[:4], ymd[4:6], ymd[6:8]
    return f"{COOPS_THREDDS}/catalog/NOAA/{model}/MODELS/{y}/{m}/{d}/catalog.xml"


def list_coops_field_urls(
    model: str,
    ymd: str,
    cycle: str | None = None,
    kind: str = "forecast",
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> list[str]:
    """解析日目录, 返回该日 field 文件的 OpenDAP URL 列表 (按预报时次升序).

    Args:
        model: OFS 名 (如 "NGOFS2")
        ymd: 运行日期 YYYYMMDD
        cycle: 预报循环 "t00z"/"t06z"/"t12z"/"t18z"; None = 取该日全部循环
        kind: "forecast" (fNNN) | "nowcast" (nNNN) | "all"

    Returns:
        OpenDAP URL 列表 (dodsC), 按文件名内预报/回算时次升序。

    Raises:
        RuntimeError: 目录不可达或无匹配文件。
    """
    xml = _fetch_text(coops_day_catalog_url(model, ymd), timeout_s)
    paths = re.findall(r'urlPath="([^"]+\.nc)"', xml)
    tag = {"forecast": "fields.f", "nowcast": "fields.n", "all": "fields."}[kind]

    sel = []
    for p in paths:
        fname = p.rsplit("/", 1)[-1]
        if tag not in fname:
            continue
        if cycle is not None and f".{cycle}." not in fname:
            continue
        sel.append(p)

    if not sel:
        raise RuntimeError(
            f"CO-OPS {model} {ymd} 无匹配 field 文件 (cycle={cycle}, kind={kind})"
        )

    def _hour(p: str) -> int:
        m = re.search(r"fields\.([fn])(\d+)\.nc$", p)
        return int(m.group(2)) if m else 0

    sel.sort(key=_hour)
    return [f"{COOPS_THREDDS}/dodsC/{p}" for p in sel]


# ============================================================
# 时间解码 (FVCOM: "seconds since YYYY-MM-DD HH:MM:SS")
# ============================================================
def _decode_fvcom_time(time_var) -> np.ndarray:
    """FVCOM time 变量 → unix seconds (手工解码, 不依赖 xarray)."""
    units = getattr(time_var, "units", "")
    m = re.match(r"\w+\s+since\s+(.+)", units)
    if not m:
        raise ValueError(f"无法解析 FVCOM 时间单位: {units!r}")
    base = pd.Timestamp(m.group(1).strip()).timestamp()
    return base + np.asarray(time_var[:], dtype=np.float64)


def _norm_lon(lon: np.ndarray) -> np.ndarray:
    """[0,360) → [-180,180)."""
    return ((np.asarray(lon, dtype=np.float64) + 180.0) % 360.0) - 180.0


def _filled(a) -> np.ndarray:
    """masked array → NaN 填充的 float64 ndarray.

    须先判 isMaskedArray 再 asarray — np.asarray 会剥掉 mask。
    """
    if np.ma.isMaskedArray(a):
        a = np.ma.filled(a, np.nan)
    return np.asarray(a).astype(np.float64)


# ============================================================
# 主抓取: OpenDAP bbox 子集 → UnstructuredVelocity
# ============================================================
def fetch_fvcom_coops(
    urls: list[str],
    lon_min: float,
    lon_max: float,
    lat_min: float,
    lat_max: float,
    cache_dir: str | Path | None = None,
    use_cache: bool = True,
    verbose: bool = False,
) -> UnstructuredVelocity:
    """拉取若干 FVCOM field 文件的表层流 bbox 子集 → UnstructuredVelocity.

    每个 URL 是一个单时刻 field 文件; 按给定顺序堆叠为时间维。网格
    (lonc/latc) 假定各文件一致 (同一模型同一网格), 以首个文件为准。

    Args:
        urls: OpenDAP URL 列表 (时间升序)
        lon_min..lat_max: bbox (度, lon ∈ [-180,180))
        cache_dir / use_cache: 本地 NetCDF 缓存
        verbose: 打印进度

    Returns:
        UnstructuredVelocity: lon/lat 为 bbox 内单元中心, u/v (nt, nele_sub)
        表层, time unix seconds 升序。

    Raises:
        RuntimeError: 网络/数据不可用 (调用方应 skip 或降级)。
    """
    import netCDF4 as nc

    # ---- 缓存键: URL 集 + bbox ----
    cache_path = None
    if cache_dir is not None:
        import hashlib

        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        url_hash = hashlib.sha1("|".join(urls).encode()).hexdigest()[:10]
        key = (
            f"fvcom_{url_hash}_{lon_min:.2f}_{lon_max:.2f}"
            f"_{lat_min:.2f}_{lat_max:.2f}.nc"
        )
        cache_path = cache_dir / key
        if use_cache and cache_path.exists():
            if verbose:
                print(f"[fvcom_coops] 使用缓存 {cache_path.name}")
            return _load_cached(cache_path)

    if not urls:
        raise RuntimeError("fetch_fvcom_coops: urls 为空")

    lonc = latc = None
    mask = None
    times, us, vs = [], [], []
    for u_url in urls:
        try:
            d = nc.Dataset(u_url)
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"FVCOM OpenDAP 打开失败 {u_url}: {e}") from e
        try:
            if lonc is None:
                lonc = _norm_lon(_filled(d.variables["lonc"][:]))
                latc = _filled(d.variables["latc"][:])
                mask = (
                    (lonc >= lon_min)
                    & (lonc <= lon_max)
                    & (latc >= lat_min)
                    & (latc <= lat_max)
                )
                if not mask.any():
                    raise RuntimeError(
                        f"bbox ({lon_min},{lat_min})-({lon_max},{lat_max}) "
                        f"内无 FVCOM 单元 (域 lon {lonc.min():.1f}~{lonc.max():.1f}, "
                        f"lat {latc.min():.1f}~{latc.max():.1f})"
                    )
                idx = np.where(mask)[0]
            # 表层 siglay=0, 单时刻 time=0; 整层读后内存裁剪 (strided 慢)
            u = _filled(d.variables["u"][0, 0, :])[idx]
            v = _filled(d.variables["v"][0, 0, :])[idx]
            t_unix = _decode_fvcom_time(d.variables["time"])[0]
        finally:
            d.close()
        times.append(float(t_unix))
        us.append(u)
        vs.append(v)
        if verbose:
            print(f"[fvcom_coops] {u_url.rsplit('/',1)[-1]}: nele_sub={len(idx)}")

    order = np.argsort(times)
    uv = UnstructuredVelocity(
        lon=lonc[idx],
        lat=latc[idx],
        time=np.asarray(times)[order],
        u=np.stack(us)[order],
        v=np.stack(vs)[order],
        meta={
            "source": "fvcom_coops",
            "layer": "surface siglay=0",
            "n_urls": len(urls),
        },
    )

    if cache_path is not None:
        _save_cached(uv, cache_path)
    return uv


# ============================================================
# 缓存读写 (UnstructuredVelocity ↔ NetCDF)
# ============================================================
def _save_cached(uv: UnstructuredVelocity, path: Path) -> None:
    import netCDF4 as nc

    with nc.Dataset(path, "w") as d:
        d.createDimension("n_pts", len(uv.lon))
        d.createDimension("time", len(uv.time))
        for name, arr, dim in [
            ("lon", uv.lon, "n_pts"),
            ("lat", uv.lat, "n_pts"),
            ("time", uv.time, "time"),
        ]:
            v = d.createVariable(name, "f8", (dim,))
            v[:] = arr
        for name, arr in [("u", uv.u), ("v", uv.v)]:
            v = d.createVariable(name, "f8", ("time", "n_pts"))
            v[:] = arr


def _load_cached(path: Path) -> UnstructuredVelocity:
    import netCDF4 as nc

    with nc.Dataset(path) as d:
        return UnstructuredVelocity(
            lon=_filled(d.variables["lon"][:]),
            lat=_filled(d.variables["lat"][:]),
            time=_filled(d.variables["time"][:]),
            u=_filled(d.variables["u"][:]),
            v=_filled(d.variables["v"][:]),
            meta={"source": "fvcom_coops", "cached": True},
        )


# ============================================================
# 一站式: 模型 + 日期 + bbox → CurrentField2D
# ============================================================
def fetch_fvcom_coops_field(
    model: str,
    ymd: str,
    lon_min: float,
    lon_max: float,
    lat_min: float,
    lat_max: float,
    cycle: str | None = None,
    kind: str = "forecast",
    max_files: int | None = None,
    resolution_deg: float = 0.02,
    cache_dir: str | Path | None = None,
    use_cache: bool = True,
    verbose: bool = False,
):
    """模型 + 日期 + bbox → CurrentField2D (可直接喂 nesting / advect_2d).

    组合 list_coops_field_urls + fetch_fvcom_coops +
    unstructured_to_current_field。max_files 限制时刻数 (控制内存/时长)。
    """
    from .unstructured_io import unstructured_to_current_field

    urls = list_coops_field_urls(model, ymd, cycle=cycle, kind=kind)
    if max_files is not None:
        urls = urls[:max_files]
    uv = fetch_fvcom_coops(
        urls,
        lon_min,
        lon_max,
        lat_min,
        lat_max,
        cache_dir=cache_dir,
        use_cache=use_cache,
        verbose=verbose,
    )
    return unstructured_to_current_field(uv, resolution_deg=resolution_deg)
