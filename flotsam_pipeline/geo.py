"""geo — great-circle geometry primitives (the single implementation).

History: the same haversine formula existed twelve times across this package
and `web_demo/`, in two argument orders (lat-first and lon-first) and with two
Earth radii (6371.0 and 6371.0088), and five of the copies omitted the clip that
keeps arcsin finite for antipodal inputs. This module is now the authority.

Convention:

    haversine_km(lon1, lat1, lon2, lat2) -> float | np.ndarray

Longitude first, both arguments accept scalars or arrays and broadcast against
each other. Output is in kilometres. Callers that think in (lat, lon) point
tuples must pass `p[1], p[0]` explicitly — there is deliberately no lat-first
alias, because that alias is how the ambiguity survived.
"""

from __future__ import annotations

import numpy as np

#: Mean Earth radius (km). The retired 6371.0088 variant differed by 1.4e-6
#: relative — sub-metre at 100 km, i.e. far below any observation error here.
EARTH_RADIUS_KM = 6371.0

#: Kilometres per degree of latitude (spherical mean). One definition.
KM_PER_DEG_LAT = 111.32

__all__ = ["EARTH_RADIUS_KM", "KM_PER_DEG_LAT", "haversine_km"]


def haversine_km(lon1, lat1, lon2, lat2):
    """Great-circle distance (km) between two degree positions.

    Scalars or broadcastable arrays; `np.clip` keeps `arcsin` finite for
    coincident/antipodal points where floating point pushes the sine above 1.
    """
    lon1, lat1, lon2, lat2 = (
        np.asarray(a, dtype=np.float64) for a in (lon1, lat1, lon2, lat2)
    )
    # 差值先算再转弧度 (deg2rad(δ)) — 与历史实现逐位一致; 先转弧度再相减会
    # 在末位产生差异, 进而扰动下游的整数计数 (簇/采样点) 与钉住值.
    dlon = np.deg2rad(lon2 - lon1)
    dlat = np.deg2rad(lat2 - lat1)
    h = np.sin(dlat / 2.0) ** 2 + (
        np.cos(np.deg2rad(lat1)) * np.cos(np.deg2rad(lat2)) * np.sin(dlon / 2.0) ** 2
    )
    dist = 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))
    # 标量进 → Python float 出 (与历史实现一致: 下游会把距离/时间戳直接
    # 塞进契约 dataclass 与 repr/哈希, np.float64 的 repr 不同会扰动钉住值).
    return float(dist) if dist.ndim == 0 else dist
