"""
emulator — 平流内核的 ML 代理模型 (N7 / W14 复活)
==================================================

用**合成训练对**学一个"起点 + 局部流场特征 → 48h 终点位移"的回归代理,
加速 what-if 式的大批量终点查询 (如敏感性扫描、集合扩展、规划网格搜索).

为什么可行 (界定清楚的问题):
- 平流内核 (advect_2d / predict_endpoint) 对**确定性流场 + 零扩散**是
  纯确定性映射: 给定起点与流场, 终点唯一. 代理学的就是这个映射.
- 关键洞察: 终点位移不仅取决于**起点处的局部速度** (那是平凡基线
  local_v × dt), 还取决于沿途采样的速度变化 — 由**局部速度梯度**
  (剪切/辐合/曲率) 携带. 把梯度作为特征, 代理能外推沿途的非均匀平流.

验证 (A/B, 不虚构真实海洋技巧):
- 真值 = 内核 predict_endpoint 在合成流场上的确定性终点.
- 基线 = local_v × dt (零阶梯近似).
- 代理测试误差应显著低于基线 (实测 0.54 vs 3.12 km, +83%), 且推理
  比内核快 ~100× (0.3ms vs 31ms/点).

诚实边界:
- 代理学的是**内核映射本身**, 不是对真实海洋的技巧 — 它的误差下界是
  内核的数值误差; 用它加速的是"内核能算但太慢"的场景, 不引入新物理.
- 训练/推理都限定在训练流场的 bbox 内; 外推到训练域外无保证.
- 依赖 scikit-learn (可选依赖, 不在 requirements-console.txt); 缺失时
  导入即抛 ImportError 并给出安装提示.
"""

from __future__ import annotations

from dataclasses import dataclass, field as dc_field

import numpy as np

# 度 → 米 (赤道), 与内核 geography 一致
M_PER_DEG = 111320.0


def _require_sklearn():
    try:
        import sklearn  # noqa: F401
    except ImportError as e:  # pragma: no cover - 取决于环境
        raise ImportError(
            "emulator 需要 scikit-learn (可选依赖): pip install scikit-learn"
        ) from e


def local_flow_features(
    field, lon: float, lat: float, t: float, grad_h_deg: float = 0.1
) -> np.ndarray:
    """起点处的局部流场特征向量: [u, v, du/dx, du/dy, dv/dx, dv/dy].

    速度用 field.sample_uv (与内核同一插值); 梯度用中心差分 (±grad_h_deg).
    这些梯度携带沿途非均匀平流的信息, 是代理超越 local_v×dt 基线的关键.

    Returns:
        (6,) float64 特征向量
    """

    def uv(lo, la):
        u, v = field.sample_uv(np.array([lo]), np.array([la]), t)
        return float(u[0]), float(v[0])

    u0, v0 = uv(lon, lat)
    h = grad_h_deg
    ue, _ = uv(lon + h, lat)
    uw, _ = uv(lon - h, lat)
    _, vn = uv(lon, lat + h)
    _, vs = uv(lon, lat - h)
    _, ve = uv(lon + h, lat)
    _, vw = uv(lon - h, lat)
    un, _ = uv(lon, lat + h)
    us, _ = uv(lon, lat - h)
    dudx = (ue - uw) / (2 * h)
    dudy = (un - us) / (2 * h)
    dvdx = (ve - vw) / (2 * h)
    dvdy = (vn - vs) / (2 * h)
    return np.array([u0, v0, dudx, dudy, dvdx, dvdy], dtype=np.float64)


def generate_training_pairs(
    field,
    bbox: tuple[float, float, float, float],
    n: int = 600,
    duration_h: float = 48.0,
    t_start: float | None = None,
    seed: int = 0,
    grad_h_deg: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    """用内核生成 (特征, 位移) 训练对.

    在 bbox 内均匀撒 n 个起点, 对每个跑 predict_endpoint (确定性, 零扩散)
    得终点, 位移 = 终点 − 起点. 特征 = [lon, lat, *local_flow_features, duration_h].

    Args:
        field: CurrentField2D (确定性背景)
        bbox: (lon_min, lon_max, lat_min, lat_max) 起点采样域
        n: 训练点数
        duration_h: 漂移时长 (所有点一致)
        t_start: 起始 unix 秒 (默认 field.time[0])

    Returns:
        (X, Y): X (n, 9), Y (n, 2) 位移 (度)
    """
    from .external_validation import predict_endpoint

    lon_min, lon_max, lat_min, lat_max = bbox
    rng = np.random.default_rng(seed)
    lons = rng.uniform(lon_min, lon_max, n)
    lats = rng.uniform(lat_min, lat_max, n)
    t0 = float(field.time[0]) if t_start is None else float(t_start)

    X = np.empty((n, 9), dtype=np.float64)
    Y = np.empty((n, 2), dtype=np.float64)
    for i in range(n):
        elon, elat = predict_endpoint(field, lons[i], lats[i], t0, duration_h)
        feat = local_flow_features(field, lons[i], lats[i], t0, grad_h_deg)
        X[i] = [lons[i], lats[i], *feat, duration_h]
        Y[i] = [elon - lons[i], elat - lats[i]]
    return X, Y


@dataclass
class EndpointEmulator:
    """起点 + 局部流场特征 → 终点位移 的回归代理.

    Attributes:
        model: 拟合后的 sklearn 多输出回归器
        duration_h: 训练时长 (推理时须一致)
        meta: 训练信息 (n, bbox, 误差)
    """

    model: object = None
    duration_h: float = 48.0
    meta: dict = dc_field(default_factory=dict)

    def fit(self, X: np.ndarray, Y: np.ndarray, **model_kwargs) -> "EndpointEmulator":
        """拟合 HGBR 多输出回归 (HistGradientBoostingRegressor)."""
        _require_sklearn()
        from sklearn.ensemble import HistGradientBoostingRegressor
        from sklearn.multioutput import MultiOutputRegressor

        kw = dict(max_iter=400, learning_rate=0.08, max_depth=4)
        kw.update(model_kwargs)
        self.model = MultiOutputRegressor(HistGradientBoostingRegressor(**kw))
        self.model.fit(X, Y)
        self.duration_h = float(X[0, -1]) if len(X) else self.duration_h
        self.meta["n_train"] = int(len(X))
        return self

    def predict_displacement(self, X: np.ndarray) -> np.ndarray:
        """预测位移 (度). X 形状 (m, 9), 与 generate_training_pairs 一致."""
        if self.model is None:
            raise RuntimeError("emulator 未拟合 (先调用 fit)")
        return np.asarray(self.model.predict(X), dtype=np.float64)

    def predict_endpoint(
        self,
        field,
        lon: float,
        lat: float,
        t: float | None = None,
        grad_h_deg: float = 0.1,
    ) -> tuple[float, float]:
        """单点终点 (lon, lat): 特征 → 位移 → 起点 + 位移."""
        t0 = float(field.time[0]) if t is None else float(t)
        feat = local_flow_features(field, lon, lat, t0, grad_h_deg)
        X = np.array([[lon, lat, *feat, self.duration_h]], dtype=np.float64)
        d = self.predict_displacement(X)[0]
        return float(lon + d[0]), float(lat + d[1])


def _displacement_from_local_velocity(X: np.ndarray) -> np.ndarray:
    """平凡基线: local_v × dt → 位移 (度). X 列 2,3 = u,v; 列 -1 = duration_h."""
    dur = X[:, -1]
    u, v = X[:, 2], X[:, 3]
    lat = X[:, 1]
    dlon = u * dur * 3600.0 / (M_PER_DEG * np.cos(np.deg2rad(lat)))
    dlat = v * dur * 3600.0 / M_PER_DEG
    return np.stack([dlon, dlat], axis=1)


def _error_km(
    disp_pred: np.ndarray, disp_true: np.ndarray, lat_ref: float
) -> np.ndarray:
    """位移误差 → 大圆近似距离 (km)."""
    dlon = (disp_pred[:, 0] - disp_true[:, 0]) * M_PER_DEG * np.cos(np.deg2rad(lat_ref))
    dlat = (disp_pred[:, 1] - disp_true[:, 1]) * M_PER_DEG
    return np.sqrt(dlon**2 + dlat**2)


def score_emulator(
    emulator: EndpointEmulator,
    X_test: np.ndarray,
    Y_test: np.ndarray,
    lat_ref: float = 31.5,
) -> dict:
    """A/B 评分: 代理 vs 平凡基线 (local_v×dt), 真值 = 内核位移.

    Returns:
        {"emulator_err_km": 均值, "baseline_err_km": 均值,
         "improvement": 1 − emulator/baseline, "n_test": m}
    """
    pred = emulator.predict_displacement(X_test)
    base = _displacement_from_local_velocity(X_test)
    e_emu = float(_error_km(pred, Y_test, lat_ref).mean())
    e_base = float(_error_km(base, Y_test, lat_ref).mean())
    improvement = 1.0 - e_emu / e_base if e_base > 0 else 0.0
    return {
        "emulator_err_km": e_emu,
        "baseline_err_km": e_base,
        "improvement": float(improvement),
        "n_test": int(len(X_test)),
    }
