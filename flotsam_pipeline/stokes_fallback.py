"""
stokes_fallback — 无波浪数据时的 Stokes 风查表降级 (AH2)
=========================================================

思想来源: OpenDrift 的 `drift:use_tabularised_stokes_drift`
(GPL-2.0, 只借鉴方法, 不使用其代码 — 见 README Attribution).
OpenDrift 用波况统计查表; 本模块将其解析化简为 Pierson-Moskowitz
充分发展海况假设下的闭式近似:

    Hs = a·U10²   (a = 0.0214 m·s⁻¹/(m/s)², PM 充分发展)
    Tp = b·U10    (b = 0.75 s/(m/s), PM 峰周期)
    u_s = 4π³Hs²/(gTp³)  (复用 stokes_drift.stokes_speed_ms 同一物理)
        ≡ K·U10,  K = 4π³a²/(g·b³) ≈ 0.013724

即表层 Stokes 漂移 ≈ **1.37% × 10m 风速**, 方向与风矢对齐.
该比值落在 Rascle & Ardhuin (2013) 全球波浪图谱给出的表层
Stokes/风速比带 (约 1–3%) 内.

用途: Open-Meteo Marine 波浪获取失败时 (离线/限流), 管线不再直接
丢弃 Stokes 项, 而是退到本近似并显式标注 `stokes_source="wind-table"`.

诚实边界:
- 充分发展海况假设在近岸 / 小风区 (fetch-limited) 海域系统性偏高
  或偏低: 实际涌浪周期与风区长度强相关, 单一风速不足以约束波况;
- 这是**量级保持**的降级路径, 不替代真实波浪数据 (CMEMS 波浪产品
  才是正式路径); meta 中始终携带 honest_boundary 说明;
- 数值常数经探针预验证 (单调性 / 比值恒定 / 方向对齐), 断言值见
  tests/test_forcing_stokes_wind_fallback.py.
"""

from __future__ import annotations

import numpy as np

G = 9.81  # m/s²
A_PM = 0.0214  # Hs = A_PM · U10²  (m per (m/s)²), Pierson–Moskowitz
B_PM = 0.75  # Tp = B_PM · U10   (s per m/s), PM 峰周期

# u_s = K · U10 — 代数化简自 4π³(A·U²)²/(g(B·U)³); 探针实测 0.013724
STOKES_WIND_RATIO_K: float = 4.0 * np.pi**3 * A_PM**2 / (G * B_PM**3)

FALLBACK_META: dict = {
    "method": (
        "Pierson-Moskowitz fully-developed-sea closed form: "
        "u_s = K·U10, K = 4π³a²/(g·b³) ≈ 1.37%"
    ),
    "assumption": "fully developed sea (PM); direction aligned with local wind",
    "honest_boundary": (
        "fetch-limited coastal seas deviate from the fully-developed "
        "assumption; magnitude-preserving fallback only — real wave data "
        "(Open-Meteo Marine / CMEMS waves) is preferred when available; "
        "idea after OpenDrift tabularised stokes drift (GPL-2.0, method "
        "only, no code reused)"
    ),
}


def stokes_speed_from_wind_ms(u10_ms) -> np.ndarray:
    """风查表 Stokes 幅值: u_s = K·U10 (K≈1.37%, 探针预验证).

    Args:
        u10_ms: 10m 风速幅值 (m/s), 标量或数组; ≤0 / NaN → 0.

    Returns:
        与输入同形状的 Stokes 表层速度幅值 (m/s).
    """
    U = np.asarray(u10_ms, dtype=np.float64)
    us = STOKES_WIND_RATIO_K * np.abs(U)
    return np.where((U > 0) & np.isfinite(us), us, 0.0)


def make_stokes_wind_fallback(wind_uv_fn):
    """由既有风函数构造 Stokes 降级函数 fn(lat, lon, t) -> (u_ms, v_ms).

    输出与 wind_uv_fn 同一插值约定 (参数顺序 lat, lon, t-unix-seconds,
    返回数组). 风矢为零 (静风) 时返回零 Stokes.

    Args:
        wind_uv_fn: fn(lat, lon, t) -> (u10_ms, v10_ms) — 与传给
            advect_2d 的风函数同签名.
    """

    def stokes_uv_fn(lat_q, lon_q, t_q):
        wu, wv = wind_uv_fn(lat_q, lon_q, t_q)
        wu = np.atleast_1d(np.asarray(wu, dtype=np.float64))
        wv = np.atleast_1d(np.asarray(wv, dtype=np.float64))
        speed = stokes_speed_from_wind_ms(np.hypot(wu, wv))
        ws = np.hypot(wu, wv)
        # 单位风向 × 幅值; 静风时 scale=0
        scale = np.where(ws > 1e-12, speed / np.where(ws > 1e-12, ws, 1.0), 0.0)
        return wu * scale, wv * scale

    return stokes_uv_fn
