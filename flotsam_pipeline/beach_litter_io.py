"""
beach_litter_io — OSPAR 海滩垃圾监测数据接入 (Wave AB)
======================================================

把 OSPAR ODIMS (Marine Litter Beach Monitoring) 的真实海滩垃圾调查数据
接入搁浅验证链路。OSPAR 监测口径: 固定海滩的 100m 采样单元, 逐次调查
清点各类垃圾件数 (71 个塑料分类 + 橡胶/木/金属/玻璃等), 免登录 WFS
API 可拉 (GeoJSON)。

用途: 与概率搁浅模型的"逐岸段相对风险"做空间对照 (AB2/AB3) — 回答
"模型认为哪段岸冲上的塑料更多, 与真实调查排序是否一致"。

诚实边界 (重要, 禁止虚构能力):
    ① OSPAR 计数是**调查日现存垃圾存量**, 含本地丢弃/河流输入/历史累积,
       不是"近期海漂搁浅增量"。模型对照的是**空间相对风险结构**, 不是
       时间增量, 也不是绝对件数。
    ② plastic_items 只计 71 个塑料分类 (Plastic__* 字段), 不含橡胶/木/
       金属/玻璃/纸等其他类别 — 与"海漂塑料"模型口径对齐。
    ③ 100m 单元坐标取几何起点 (GeoJSON [lon, lat]), 误差 <100m, 对岸段
       聚合无影响。
    ④ 数据源: OSPAR Commission ODIMS 门户 (https://odims.ospar.org),
       开放数据, 免登录。
"""

from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime

ODIMS_WFS_URL = "https://odims.ospar.org/geoserver/odims/wfs"

# 默认图层: OSPAR Marine Litter Beach Monitoring 2024 (100m 采样单元)
DEFAULT_LAYER = "ospar_marine_litter_2024_02_001"


@dataclass
class BeachLitterSurvey:
    """一次 100m 采样单元的海滩垃圾调查."""

    beach_id: str
    beach_name: str
    country: str
    region: str
    lon: float  # 度 (单元起点)
    lat: float  # 度
    survey_date: str  # ISO YYYY-MM-DD
    period: int  # OSPAR 季度 (1-4; -1 = 未标注)
    plastic_items: int  # 71 个塑料分类计数求和
    items_per_100m: float  # 单元即 100m, 数值上 == plastic_items
    meta: dict = field(default_factory=dict)


def _plastic_total(props: dict) -> int:
    """71 个 Plastic__* 计数字段求和 (非塑料类别不计入)."""
    return int(
        sum(
            v
            for k, v in props.items()
            if k.startswith("Plastic") and isinstance(v, (int, float))
        )
    )


def _parse_date(raw: str) -> str | None:
    """OSPAR 日期 DD/MM/YYYY → ISO YYYY-MM-DD; 非法返回 None."""
    if not raw:
        return None
    try:
        return datetime.strptime(raw.strip(), "%d/%m/%Y").strftime("%Y-%m-%d")
    except ValueError:
        return None


def parse_ospar_wfs(geojson: dict) -> list[BeachLitterSurvey]:
    """解析 OSPAR ODIMS WFS FeatureCollection → BeachLitterSurvey 列表.

    离线可测 (不依赖网络)。跳过无效特征 (无几何/空坐标/无日期), 不崩。

    Args:
        geojson: WFS GetFeature (outputFormat=application/json) 响应

    Returns:
        有效调查列表 (顺序与输入一致)
    """
    surveys: list[BeachLitterSurvey] = []
    for feat in geojson.get("features", []):
        geom = feat.get("geometry")
        if not geom:
            continue
        coords = geom.get("coordinates") or []
        if not coords:
            continue
        # MultiLineString: [[[lon, lat], ...], ...] — 取第一条线起点
        try:
            first_line = coords[0]
            lon, lat = float(first_line[0][0]), float(first_line[0][1])
        except (IndexError, TypeError, ValueError):
            continue

        props = feat.get("properties") or {}
        date_iso = _parse_date(props.get("Survey_dat", ""))
        if date_iso is None:
            continue

        plastic = _plastic_total(props)
        surveys.append(
            BeachLitterSurvey(
                beach_id=str(props.get("Beach_ID", "")),
                beach_name=str(props.get("Beach_name", "")),
                country=str(props.get("Country", "")),
                region=str(props.get("Region", "")),
                lon=lon,
                lat=lat,
                survey_date=date_iso,
                period=int(props.get("Period", -1)),
                plastic_items=plastic,
                items_per_100m=float(plastic),
                meta={
                    "survey_id": props.get("Survey_ID"),
                    "ref_no": props.get("RefNo"),
                },
            )
        )
    return surveys


def fetch_ospar_beach_litter(
    layer_name: str = DEFAULT_LAYER,
    region: str | None = None,
    timeout: float = 60.0,
) -> list[BeachLitterSurvey]:
    """在线拉 OSPAR ODIMS WFS 图层 (免登录) → 调查列表.

    Args:
        layer_name: ODIMS 图层名 (如 ospar_marine_litter_2024_02_001)
        region: 可选 OSPAR 海域过滤 (如 "3. Southern North Sea")
        timeout: 请求超时 (秒)

    Returns:
        BeachLitterSurvey 列表 (已按 region 过滤)

    Raises:
        RuntimeError: 网络不可达 / 响应非 JSON
    """
    url = (
        f"{ODIMS_WFS_URL}?service=WFS&version=2.0.0&request=GetFeature"
        f"&typeNames=odims:{layer_name}&outputFormat=application/json"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "flotsam/0.2"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            geojson = json.loads(resp.read().decode("utf-8"))
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"OSPAR ODIMS WFS 拉取失败: {e}") from e

    surveys = parse_ospar_wfs(geojson)
    if region is not None:
        surveys = [s for s in surveys if s.region == region]
    return surveys


def aggregate_by_beach(
    surveys: list[BeachLitterSurvey],
) -> dict[str, dict]:
    """逐海滩聚合多次调查 → {beach_id: {统计}}.

    同一海滩通常有多个 100m 单元 × 多个季度调查; 聚合给出该海滩的
    平均/最大塑料丰度与调查次数, 供 AB2/AB3 逐海滩对照。

    Returns:
        {beach_id: {beach_name, country, region, lon, lat (均值),
                    n_surveys, mean_items_per_100m, max_items_per_100m}}
    """
    groups: dict[str, list[BeachLitterSurvey]] = {}
    for s in surveys:
        groups.setdefault(s.beach_id, []).append(s)

    out: dict[str, dict] = {}
    for beach_id, ss in groups.items():
        items = [s.items_per_100m for s in ss]
        out[beach_id] = {
            "beach_name": ss[0].beach_name,
            "country": ss[0].country,
            "region": ss[0].region,
            "lon": float(sum(s.lon for s in ss) / len(ss)),
            "lat": float(sum(s.lat for s in ss) / len(ss)),
            "n_surveys": len(ss),
            "mean_items_per_100m": float(sum(items) / len(items)),
            "max_items_per_100m": float(max(items)),
        }
    return out
