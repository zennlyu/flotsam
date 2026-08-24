"""Wave AS 测试 — 拖伞战役扩样窗口定义合法性 (drogue_campaign.DROGUE_WINDOWS).

AR 的可检测效应量分析 (MDE=0.533) 表明负结果只能排除大效应; 收紧 MDE 的
正路是扩大 pooled 样本。AS 在探针确认浮标产出后, 给 DROGUE_WINDOWS 增加
6 个 2024-07~09 高产出窗口 (黑潮 08/09 + 湾流 07/08/09 + 北大西洋 08)。

本测试离线校验窗口定义合法性 (不触网络):
    1. 键唯一、days>0;
    2. bbox 合法 (lon_min<lon_max, lat_min<lat_max, 经度 ∈ [-180,180],
       纬度 ∈ [-90,90]);
    3. 起始日期全部落在 GLBy0.08 历史存档窗口 (2018-12 ~ 2024-09) 内 —
       这是战役能用 HYCOM 历史流场的前提 (诚实边界, 见模块 docstring);
    4. AS 新增的 6 个窗口确实存在且 end=start+days 不越过 2024-09-30。

探针背景 (记录于 ITERATION_STATE Wave AS): 14 天窗内拖伞丢失→同浮标
配对段**稀有** (8 个候选窗 171 条轨迹仅 1 条有状态切换), 故扩样主攻
pooled 样本而非配对诊断。
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "web_demo"))

from flotsam_pipeline.drogue_campaign import DROGUE_WINDOWS  # noqa: E402

# GLBy0.08 历史存档窗口 (HYCOM 历史流场可用范围)
ARCHIVE_START = pd.Timestamp("2018-12-01", tz="UTC")
ARCHIVE_END = pd.Timestamp("2024-09-30", tz="UTC")

# AS 新增窗口键
AS_NEW_KEYS = {
    "kuroshio_aug2",
    "kuroshio_sep",
    "gulf_stream_jul",
    "gulf_stream_aug",
    "gulf_stream_sep",
    "north_atlantic_aug",
}


class TestWindowDefinitions:
    def test_keys_unique(self):
        keys = [w.key for w in DROGUE_WINDOWS.values()]
        assert len(keys) == len(set(keys))
        # dict 键与 window.key 一致
        for k, w in DROGUE_WINDOWS.items():
            assert k == w.key

    def test_days_positive(self):
        for w in DROGUE_WINDOWS.values():
            assert w.days > 0

    def test_bbox_valid(self):
        for w in DROGUE_WINDOWS.values():
            lon_min, lon_max, lat_min, lat_max = w.bbox
            assert lon_min < lon_max, f"{w.key}: lon_min>=lon_max"
            assert lat_min < lat_max, f"{w.key}: lat_min>=lat_max"
            assert -180.0 <= lon_min and lon_max <= 360.0, w.key
            assert -90.0 <= lat_min and lat_max <= 90.0, w.key

    def test_start_within_hycom_archive(self):
        for w in DROGUE_WINDOWS.values():
            start = pd.Timestamp(w.start, tz="UTC")
            end = start + pd.to_timedelta(int(w.days), unit="D")
            assert start >= ARCHIVE_START, f"{w.key}: start 早于存档"
            assert end <= ARCHIVE_END, f"{w.key}: end={end} 越过存档 2024-09-30"


class TestASExpansion:
    def test_new_windows_present(self):
        assert AS_NEW_KEYS.issubset(set(DROGUE_WINDOWS.keys()))

    def test_expanded_count(self):
        # 原 7 窗 + AS 6 窗 = 13 窗
        assert len(DROGUE_WINDOWS) == 13

    def test_new_windows_are_2024_h2(self):
        for k in AS_NEW_KEYS:
            start = pd.Timestamp(DROGUE_WINDOWS[k].start, tz="UTC")
            assert start.year == 2024 and start.month >= 7, k
