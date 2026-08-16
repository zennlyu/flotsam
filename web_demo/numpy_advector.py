"""
ADVECT 2D 平流内核的 numpy 向量化重写
- 忠实移植 ADVECT 的 OpenCL kernel (kernel_2d.cl + advection_schemes.cl)
- 全程 double 精度 (np.float64)
- 向量化: 所有粒子并行计算, 利用 numpy SIMD
- 物理过程:
  1. Taylor2 二阶平流 (Black/Gay 1987) 或 Euler
  2. Eddy 扩散 (Wiener 过程随机游走, Rodean 1996 eq 8.43)
  3. 无搁浅边界 (slippery coastlines)
  4. 经纬度↔米双向转换 (American Practical Navigator 1975)

参考源文件:
- ADVECTOR/kernels/kernel_2d.cl (主循环, 行 1-138)
- ADVECTOR/model_core/advection_schemes.cl (Taylor2 公式)
- ADVECTOR/model_core/gradients.cl (有限差分偏导)
- ADVECTOR/model_core/diffusion.cl (随机游走)
- ADVECTOR/model_core/geography.cl (坐标转换)
- ADVECTOR/model_core/random.cl (Box-Muller 正态分布)
- ADVECTOR/model_core/particle.cl (边界处理)
"""

from __future__ import annotations

import numpy as np
import xarray as xr


# ============================================================
# 地理坐标转换 (移植自 geography.cl)
# ============================================================
def meters_to_degrees_lon(dx_meters: np.ndarray, lat: np.ndarray) -> np.ndarray:
    rlat = np.deg2rad(lat)
    cos_rlat = np.cos(rlat)
    # 避免除零 (极点处 cos=0)
    denom = np.where(
        np.isclose(cos_rlat, 0), 1.0, 111415.13 * cos_rlat - 94.55 * np.cos(3 * rlat)
    )
    return np.where(np.isclose(cos_rlat, 0), 0.0, dx_meters / denom)


def meters_to_degrees_lat(dy_meters: np.ndarray, lat: np.ndarray) -> np.ndarray:
    rlat = np.deg2rad(lat)
    return dy_meters / (111132.09 - 556.05 * np.cos(2 * rlat) + 1.2 * np.cos(4 * rlat))


def degrees_lon_to_meters(dx_deg: np.ndarray, lat: np.ndarray) -> np.ndarray:
    rlat = np.deg2rad(lat)
    return dx_deg * (111415.13 * np.cos(rlat) - 94.55 * np.cos(3 * rlat))


def degrees_lat_to_meters(dy_deg: np.ndarray, lat: np.ndarray) -> np.ndarray:
    rlat = np.deg2rad(lat)
    return dy_deg * (111132.09 - 556.05 * np.cos(2 * rlat) + 1.2 * np.cos(4 * rlat))


def constrain_longitude(lon: np.ndarray) -> np.ndarray:
    """约束到 (-180, 180]"""
    return ((lon + 180) - 360 * np.floor((lon + 180) / 360)) - 180


# ============================================================
# 随机数生成 (移植自 random.cl, Box-Muller)
# ============================================================
class XorshiftRNG:
    """xorshift32 RNG, 向量化版本. 移植自 random.cl.
    每个粒子有独立 state, 保证可复现且互不干扰."""

    def __init__(self, n_particles: int, seed: int = 42):
        # 每个粒子独立状态, 必须非零 (与 OpenCL kernel 一致: id+1)
        self.state = (np.arange(n_particles, dtype=np.uint32) + seed + 1).astype(
            np.uint32
        )

    def random(self) -> np.ndarray:
        """返回 [0, 1) 均匀分布, shape=(n_particles,)"""
        x = self.state.copy()
        x ^= x << 13
        x ^= x >> 17
        x ^= x << 5
        self.state = x
        return x.astype(np.float64) / np.float64(np.uint32(0xFFFFFFFF))

    def random_normal(self, mean: float, std: float) -> np.ndarray:
        """Box-Muller 正态分布. 移植自 random.cl::standard_normal"""
        a = np.sqrt(-2 * np.log(self.random() + 1e-300))  # +eps 防 log(0)
        b = 2 * np.pi * self.random()
        return mean + std * (a * np.sin(b))


# ============================================================
# 海流场封装
# ============================================================
class CurrentField2D:
    """2D 海流场, 封装经纬度网格与 U/V 速度.
    内部存为 numpy array 加速索引. 速度单位 m/s, 经纬度单位度."""

    def __init__(self, ds: xr.Dataset):
        # 期望 ds 含变量 U, V; 维度 time, lat, lon (已排序)
        self.lon = ds.lon.values.astype(np.float64)  # (nlon,)
        self.lat = ds.lat.values.astype(np.float64)  # (nlat,)
        self.time = ds.time.values.astype("datetime64[s]").astype(
            np.float64
        )  # unix seconds
        # U, V: 统一转置到 (time, lat, lon) 顺序, 用维度名而非位置
        self.U = ds.U.transpose("time", "lat", "lon").values.astype(np.float64)
        self.V = ds.V.transpose("time", "lat", "lon").values.astype(np.float64)

        # 网格间距 (假设均匀)
        self.lon_spacing = (
            (self.lon[-1] - self.lon[0]) / (len(self.lon) - 1)
            if len(self.lon) > 1
            else np.nan
        )
        self.lat_spacing = (
            (self.lat[-1] - self.lat[0]) / (len(self.lat) - 1)
            if len(self.lat) > 1
            else np.nan
        )
        self.time_spacing = (
            (self.time[-1] - self.time[0]) / (len(self.time) - 1)
            if len(self.time) > 1
            else np.nan
        )

        # 经度是否循环 (全球数据)
        tol = 0.001
        self.x_is_circular = (
            len(self.lon) >= 2
            and abs(
                constrain_longitude(np.array([self.lon[-1] + self.lon_spacing]))[0]
                - self.lon[0]
            )
            < tol
        )

        # 预计算掩码: 海洋=非NaN (用于边界判断)
        # in_ocean_2d: 最近网格点的 UV 都非NaN
        # 用第一个时间步的 UV 判断陆地/海洋. U/V 已转置为 (time, lat, lon)
        self._ocean_mask = ~(np.isnan(self.U[0]) | np.isnan(self.V[0]))  # (nlat, nlon)

    def find_nearest_idx(
        self, values: np.ndarray, arr: np.ndarray, spacing: float
    ) -> np.ndarray:
        """移植自 fields.cl::find_nearest_neighbor_idx (假设均匀间距)"""
        if np.isnan(spacing) or spacing == 0 or len(arr) <= 1:
            return np.zeros(len(values), dtype=np.int64)
        idx = np.round((values - arr[0]) / spacing).astype(np.float64)
        idx = np.clip(idx, 0, len(arr) - 1)
        return idx.astype(np.int64)

    def sample_uv(
        self, x: np.ndarray, y: np.ndarray, t: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """在粒子位置采样 U/V 速度. 移植自 particle.cl::find_nearest_vector + fields.cl::index_vector_field.
        NaN 替换为 0 (与 OpenCL kernel zero_nans=True 一致)."""
        x_idx = self.find_nearest_idx(x, self.lon, self.lon_spacing)
        y_idx = self.find_nearest_idx(y, self.lat, self.lat_spacing)
        # 时间: 若均匀用快速路径, 否则非均匀搜索
        if (
            not np.isnan(self.time_spacing)
            and self.time_spacing != 0
            and len(self.time) > 1
        ):
            t_idx = np.clip(
                np.round((t - self.time[0]) / self.time_spacing), 0, len(self.time) - 1
            ).astype(np.int64)
        else:
            t_idx = np.zeros(len(t), dtype=np.int64)
            for i, ti in enumerate(t):
                t_idx[i] = int(np.argmin(np.abs(self.time - ti)))

        U = self.U[t_idx, y_idx, x_idx]
        V = self.V[t_idx, y_idx, x_idx]
        # zero_nans
        U = np.where(np.isnan(U), 0.0, U)
        V = np.where(np.isnan(V), 0.0, V)
        return U, V

    def in_ocean_2d(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """移植自 particle.cl::in_ocean_2d: 最近网格点 UV 非NaN"""
        x_idx = self.find_nearest_idx(x, self.lon, self.lon_spacing)
        y_idx = self.find_nearest_idx(y, self.lat, self.lat_spacing)
        return self._ocean_mask[y_idx, x_idx]

    def calculate_partials(self, x: np.ndarray, y: np.ndarray, t: np.ndarray) -> dict:
        """移植自 gradients.cl. 返回 V_x, V_y, V_t (每个是 (U_partial, V_partial)).
        用有限差分: (V[higher] - V[lower]) / spacing."""
        n = len(x)
        x_idx = self.find_nearest_idx(x, self.lon, self.lon_spacing)
        y_idx = self.find_nearest_idx(y, self.lat, self.lat_spacing)
        if (
            not np.isnan(self.time_spacing)
            and self.time_spacing != 0
            and len(self.time) > 1
        ):
            t_idx = np.clip(
                np.round((t - self.time[0]) / self.time_spacing), 0, len(self.time) - 1
            ).astype(np.int64)
        else:
            t_idx = np.array([int(np.argmin(np.abs(self.time - ti))) for ti in t])

        # --- x 偏导 (经度循环) ---
        V_x = {"U": np.full(n, np.nan), "V": np.full(n, np.nan)}
        # 找 lower/higher x 索引
        x_lower = x_idx.copy()
        x_higher = x_idx.copy()
        # 判断粒子在邻居上方还是下方
        below = self.lon[x_idx] > x  # 粒子在邻居下方
        # 域内
        in_x_domain = (x > self.lon[0]) & (x < self.lon[-1])
        if self.x_is_circular:
            # 域外: 在最后一个和第一个之间循环
            out_x = ~in_x_domain
            x_lower[out_x] = len(self.lon) - 1
            x_higher[out_x] = 0
        # 域内: 根据上下调整
        mask_in_below = in_x_domain & below
        mask_in_above = in_x_domain & ~below
        x_lower[mask_in_below] = x_idx[mask_in_below] - 1
        x_higher[mask_in_above] = x_idx[mask_in_above] + 1
        # 安全 clip (防止越界, 主要影响域外非循环情况)
        x_lower = np.clip(x_lower, 0, len(self.lon) - 1)
        x_higher = np.clip(x_higher, 0, len(self.lon) - 1)

        V_higher_x = self.U[t_idx, y_idx, x_higher], self.V[t_idx, y_idx, x_higher]
        V_lower_x = self.U[t_idx, y_idx, x_lower], self.V[t_idx, y_idx, x_lower]
        dx_m = degrees_lon_to_meters(self.lon_spacing, y)
        V_x["U"] = (V_higher_x[0] - V_lower_x[0]) / dx_m
        V_x["V"] = (V_higher_x[1] - V_lower_x[1]) / dx_m
        # 域外非循环 → undefined (NaN 保留)

        # --- y 偏导 ---
        V_y = {"U": np.full(n, np.nan), "V": np.full(n, np.nan)}
        in_y_domain = (y > self.lat[0]) & (y < self.lat[-1])
        y_lower = y_idx.copy()
        y_higher = y_idx.copy()
        below_y = self.lat[y_idx] > y
        y_lower[below_y & in_y_domain] = y_idx[below_y & in_y_domain] - 1
        y_higher[~below_y & in_y_domain] = y_idx[~below_y & in_y_domain] + 1
        y_lower = np.clip(y_lower, 0, len(self.lat) - 1)
        y_higher = np.clip(y_higher, 0, len(self.lat) - 1)

        V_higher_y = self.U[t_idx, y_higher, x_idx], self.V[t_idx, y_higher, x_idx]
        V_lower_y = self.U[t_idx, y_lower, x_idx], self.V[t_idx, y_lower, x_idx]
        dy_m = degrees_lat_to_meters(self.lat_spacing, y)
        V_y["U"] = (V_higher_y[0] - V_lower_y[0]) / dy_m
        V_y["V"] = (V_higher_y[1] - V_lower_y[1]) / dy_m

        # --- t 偏导 ---
        V_t = {"U": np.full(n, np.nan), "V": np.full(n, np.nan)}
        in_t_domain = (t > self.time[0]) & (t < self.time[-1])
        t_lower = t_idx.copy()
        t_higher = t_idx.copy()
        below_t = self.time[t_idx] > t
        t_lower[below_t & in_t_domain] = t_idx[below_t & in_t_domain] - 1
        t_higher[~below_t & in_t_domain] = t_idx[~below_t & in_t_domain] + 1
        t_lower = np.clip(t_lower, 0, len(self.time) - 1)
        t_higher = np.clip(t_higher, 0, len(self.time) - 1)

        V_higher_t = self.U[t_higher, y_idx, x_idx], self.V[t_higher, y_idx, x_idx]
        V_lower_t = self.U[t_lower, y_idx, x_idx], self.V[t_lower, y_idx, x_idx]
        V_t["U"] = (V_higher_t[0] - V_lower_t[0]) / self.time_spacing
        V_t["V"] = (V_higher_t[1] - V_lower_t[1]) / self.time_spacing

        return {"V_x": V_x, "V_y": V_y, "V_t": V_t}


# ============================================================
# 平流方案 (移植自 advection_schemes.cl)
# ============================================================
def eulerian_displacement_2d(
    U: np.ndarray, V: np.ndarray, dt: float
) -> tuple[np.ndarray, np.ndarray]:
    """前向 Euler. 移植自 advection_schemes.cl:6-17"""
    return U * dt, V * dt


def taylor2_displacement_2d(
    field: CurrentField2D, x: np.ndarray, y: np.ndarray, t: np.ndarray, dt: float
) -> tuple[np.ndarray, np.ndarray]:
    """二阶 Taylor 展开平流. 移植自 advection_schemes.cl:19-45 (Black/Gay 1987).
    修正 Euler 在曲流场中的外旋漂移误差."""
    # 采样速度 V
    U, V = field.sample_uv(x, y, t)
    # 计算梯度
    partials = field.calculate_partials(x, y, t)
    V_x = partials["V_x"]
    V_y = partials["V_y"]
    V_t = partials["V_t"]

    # NaN → 0 (梯度在域外未定义, 用 0 即退化为 Euler)
    U_x = np.where(np.isnan(V_x["U"]), 0, V_x["U"])
    V_x_U = np.where(np.isnan(V_x["V"]), 0, V_x["V"])
    U_y = np.where(np.isnan(V_y["U"]), 0, V_y["U"])
    V_y_U = np.where(np.isnan(V_y["V"]), 0, V_y["V"])
    U_t = np.where(np.isnan(V_t["U"]), 0, V_t["U"])
    V_t_U = np.where(np.isnan(V_t["V"]), 0, V_t["V"])

    # 简化项 (advection_schemes.cl:36-37)
    u_ = U + (dt * U_t) / 2
    v_ = V + (dt * V_t_U) / 2

    # Black/Gay 1987 公式 (advection_schemes.cl:42-44)
    # 注意命名: V_x.x=∂U/∂x, V_x.y=∂V/∂x, V_y.x=∂U/∂y, V_y.y=∂V/∂y
    denom = (1 - U_x * dt / 2) * (1 - V_y_U * dt / 2) - (U_y * V_x_U * dt**2) / 4
    # 防除零
    denom = np.where(np.isclose(denom, 0), 1e-30, denom)

    # dx 分子: u_ + (V_y.x*v_ - V_y.y*u_) * dt/2 = u_ + (∂U/∂y*v_ - ∂V/∂y*u_) * dt/2
    dx = (u_ + (U_y * v_ - V_y_U * u_) * dt / 2) * dt / denom
    # dy 分子: v_ + (V_x.y*u_ - V_x.x*v_) * dt/2 = v_ + (∂V/∂x*u_ - ∂U/∂x*v_) * dt/2
    dy = (v_ + (V_x_U * u_ - U_x * v_) * dt / 2) * dt / denom

    return dx, dy


# ============================================================
# Eddy 扩散 (移植自 diffusion.cl)
# ============================================================
def eddy_diffusion_step_2d(
    eddy_diffusivity: float, dt: float, rng: XorshiftRNG
) -> tuple[np.ndarray, np.ndarray]:
    """Wiener 过程随机游走. 移植自 diffusion.cl:23-40 (Rodean 1996 eq 8.43).
    步长 ~ N(0, sqrt(2*K*dt))."""
    std = np.sqrt(dt)  # Wiener 步长标准差
    dW_x = rng.random_normal(0, std)
    dW_y = rng.random_normal(0, std)
    return np.sqrt(2 * eddy_diffusivity) * dW_x, np.sqrt(2 * eddy_diffusivity) * dW_y


# ============================================================
# 边界处理 (移植自 particle.cl::update_position_no_beaching_2d)
# ============================================================
def update_position_no_beaching_2d(
    field: CurrentField2D,
    x: np.ndarray,
    y: np.ndarray,
    dx_m: np.ndarray,
    dy_m: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """无搁浅边界: 尝试完整位移, 若上岸则降级到单轴移动. 移植自 particle.cl:74-103"""
    # 完整位移
    new_x = x + meters_to_degrees_lon(dx_m, y)
    new_y = y + meters_to_degrees_lat(dy_m, y)
    # 约束经度到 [-180, 180]
    new_x = constrain_longitude(new_x)
    # 极点处理 (越过北极/南极)
    over_north = new_y > 90
    new_y[over_north] = 180 - new_y[over_north]
    new_x[over_north] = new_x[over_north] + 180
    over_south = new_y < -90
    new_y[over_south] = -180 - new_y[over_south]
    new_x[over_south] = new_x[over_south] + 180
    new_x = constrain_longitude(new_x)

    in_sea = field.in_ocean_2d(new_x, new_y)
    # 简单情况: 在海里
    if np.all(in_sea):
        return new_x, new_y

    # 尝试只 x
    only_x_x = constrain_longitude(x + meters_to_degrees_lon(dx_m, y))
    only_x_y = y.copy()
    is_sea_x = field.in_ocean_2d(only_x_x, only_x_y)
    # 尝试只 y
    only_y_x = x.copy()
    only_y_y = y + meters_to_degrees_lat(dy_m, y)
    is_sea_y = field.in_ocean_2d(only_y_x, only_y_y)

    # 选择策略 (与 OpenCL 一致)
    result_x = new_x.copy()
    result_y = new_y.copy()

    # 不在海里的粒子
    ~in_sea
    beach = ~in_sea
    # x 和 y 都能走 (半岛型)
    both = beach & is_sea_x & is_sea_y
    # 选位移大的方向
    dx_m_abs = np.abs(degrees_lon_to_meters(dx_m, y))
    dy_m_abs = np.abs(degrees_lat_to_meters(dy_m, y))
    pick_x = both & (dx_m_abs > dy_m_abs)
    pick_y = both & ~pick_x
    result_x[pick_x] = only_x_x[pick_x]
    result_y[pick_x] = only_x_y[pick_x]
    result_x[pick_y] = only_y_x[pick_y]
    result_y[pick_y] = only_y_y[pick_y]

    # 只能走 x
    only_x_mask = beach & is_sea_x & ~is_sea_y
    result_x[only_x_mask] = only_x_x[only_x_mask]
    result_y[only_x_mask] = only_x_y[only_x_mask]
    # 只能走 y
    only_y_mask = beach & ~is_sea_x & is_sea_y
    result_x[only_y_mask] = only_y_x[only_y_mask]
    result_y[only_y_mask] = only_y_y[only_y_mask]
    # 都走不了 (角落): 原地不动
    # (已被 result = new_x/y 初始化覆盖, 但角落粒子应保持原位)
    stuck = beach & ~is_sea_x & ~is_sea_y
    result_x[stuck] = x[stuck]
    result_y[stuck] = y[stuck]

    return result_x, result_y


# ============================================================
# 主循环 (移植自 kernel_2d.cl::advect)
# ============================================================
def advect_2d(
    field: CurrentField2D,
    p0: xr.Dataset,
    start_time: float,  # unix seconds
    dt: float,  # seconds
    num_timesteps: int,
    save_every: int,
    advection_scheme: str = "taylor2",
    eddy_diffusivity: float = 0.0,
    seed: int = 42,
    windage: float = 0.0,  # 风漂系数 (0-0.05), 额外叠加在表流位移上
    wind_uv_fn=None,  # fn(lat, lon, t) -> (u_ms, v_ms) 返回 10m 风; t 为 unix seconds
    stokes_uv_fn=None,  # fn(lat, lon, t) -> (u_ms, v_ms) 返回表层 Stokes 漂移速度
) -> xr.Dataset:
    """主平流循环. 移植自 kernel_2d.cl:52-137.
    所有粒子并行向量化, double 精度."""
    n_particles = len(p0.p_id)

    # 初始化粒子状态
    x = p0.lon.values.astype(np.float64).copy()
    y = p0.lat.values.astype(np.float64).copy()
    release_date = p0.release_date.values.astype("datetime64[s]").astype(np.float64)
    exit_code = np.zeros(n_particles, dtype=np.int8)  # 0=success

    # 输出数组 (NaN 初始化, 与 kernel 一致)
    out_timesteps = num_timesteps // save_every
    X_out = np.full((n_particles, out_timesteps), np.nan, dtype=np.float64)
    Y_out = np.full((n_particles, out_timesteps), np.nan, dtype=np.float64)

    # RNG
    rng = XorshiftRNG(n_particles, seed=seed)

    scheme = advection_scheme.lower()
    if scheme not in ("taylor2", "eulerian"):
        raise ValueError(f"Invalid advection_scheme: {advection_scheme}")

    t = np.full(n_particles, start_time, dtype=np.float64)

    for step in range(num_timesteps):
        # 检查是否已释放
        unreleased = t < release_date
        # 已出错的粒子跳过
        ok = (exit_code == 0) & ~unreleased
        # null location 检查
        null_loc = np.isnan(x) | np.isnan(y)
        exit_code[ok & null_loc] = 1  # NULL_LOCATION
        ok = ok & ~null_loc

        # 是否在海里
        in_sea = np.zeros(n_particles, dtype=bool)
        in_sea[ok] = field.in_ocean_2d(x[ok], y[ok])

        # 需要平流的粒子
        advect_mask = ok & in_sea

        if np.any(advect_mask):
            idx = np.where(advect_mask)[0]
            xi, yi, ti = x[idx], y[idx], t[idx]

            if scheme == "eulerian":
                U, V = field.sample_uv(xi, yi, ti)
                dx_m = U * dt
                dy_m = V * dt
            else:  # taylor2
                dx_m, dy_m = taylor2_displacement_2d(field, xi, yi, ti, dt)

            # 风漂项 (windage): v_debris += windage * v_wind
            # wind_uv_fn 签名: fn(lat, lon, t) -> (u_ms, v_ms)
            # t 为 unix seconds; 稳态风场 (气候态) 可忽略 t 参数
            if windage > 0.0 and wind_uv_fn is not None:
                wu, wv = wind_uv_fn(yi, xi, ti)  # 参数 (lat, lon, time)
                dx_m = dx_m + windage * wu * dt
                dy_m = dy_m + windage * wv * dt

            # Stokes 漂移项: 波浪诱导的表层质量输运速度, 直接叠加 (m/s).
            # 对漂浮塑料很重要 — 波浪破碎产生的净表层流, 独立于风漂.
            # stokes_uv_fn 签名: fn(lat, lon, t) -> (u_ms, v_ms)
            if stokes_uv_fn is not None:
                su, sv = stokes_uv_fn(yi, xi, ti)  # 参数 (lat, lon, time)
                dx_m = dx_m + su * dt
                dy_m = dy_m + sv * dt

            # Eddy 扩散
            if eddy_diffusivity > 0:
                # 为这批粒子生成随机步
                # (简化: 用全局 rng, 因为 rng state 是 per-particle 的)
                sub_rng_state = rng.state[idx]
                sub_rng = XorshiftRNG.__new__(XorshiftRNG)
                sub_rng.state = sub_rng_state
                edx, edy = eddy_diffusion_step_2d(eddy_diffusivity, dt, sub_rng)
                rng.state[idx] = sub_rng.state
                dx_m = dx_m + edx
                dy_m = (
                    dy_m + edy_diffusion_step_2d(eddy_diffusivity, dt, sub_rng)[0]
                    if False
                    else dy_m + edy
                )

            # 更新位置 (无搁浅)
            new_x, new_y = update_position_no_beaching_2d(field, xi, yi, dx_m, dy_m)
            x[idx] = new_x
            y[idx] = new_y

            # 纬度越界检查
            bad_lat = np.abs(y[idx]) > 90
            if np.any(bad_lat):
                exit_code[idx[bad_lat]] = 2  # INVALID_LATITUDE

        # 时间推进
        t = t + dt
        # 未释放的粒子也推进时间
        # (已包含在 t = t + dt)

        # 保存
        if (step + 1) % save_every == 0:
            out_idx = (step + 1) // save_every - 1
            X_out[:, out_idx] = x
            Y_out[:, out_idx] = y

    # 构造输出 Dataset
    out_time = np.datetime64(int(start_time), "s") + (
        np.arange(1, out_timesteps + 1) * save_every * dt
    ).astype("timedelta64[s]")
    ds_out = p0.copy(deep=True).assign_coords({"time": out_time})
    ds_out = ds_out.assign(
        {
            "lon": (["p_id", "time"], X_out),
            "lat": (["p_id", "time"], Y_out),
            "exit_code": (["p_id"], exit_code),
        }
    )
    return ds_out
