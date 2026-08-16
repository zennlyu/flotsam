/*
 * Plastic Tracker 前端逻辑
 * - Leaflet 深色地图 + 点击放点
 * - 调 /simulate 拿到 200 条轨迹
 * - Canvas 覆盖层播放时间动画 (Play / Pause / 拖动时间轴)
 */

'use strict';

/* ============================ 全局状态 ============================ */
const State = {
  map: null,
  canvas: null,
  ctx: null,
  canvasLayer: null,
  releasePoint: null,           // {lat, lon}
  releaseMarker: null,
  simData: null,                // /simulate 完整响应
  currentStep: 0,               // 当前时间步索引
  playing: false,
  playTimer: null,
  playIntervalMs: 90,           // 每帧间隔
};

const COLORS = {
  particle: '#00e5a8',
  tailAlpha: 0.38,
  release: '#3aa7ff',
};

/* 渲染模式: 'particles' | 'heatmap' */
const RenderMode = { PARTICLES: 'particles', HEATMAP: 'heatmap' };
State.renderMode = RenderMode.PARTICLES;
State.windage = 0.0;             // 0-0.05 风漂系数
State.windSource = 'climate';    // 'climate' | 'era5' 风场来源

/* 热力图离屏 canvas (重建于 resize/reset) */
let offCanvas = null;
let offCtx = null;

/* ============================ 初始化 ============================ */
document.addEventListener('DOMContentLoaded', () => {
  initMap();
  initCanvas();
  bindUI();
  loadDataInfo();
});

function initMap() {
  State.map = L.map('map', {
    center: [20, -160],
    zoom: 3,
    minZoom: 2,
    maxZoom: 9,
    worldCopyJump: true,
    zoomControl: true,
    attributionControl: true,
  });

  // CartoDB dark_matter 暗色底图, 免费无需 key
  L.tileLayer('https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png', {
    attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OSM</a> &copy; <a href="https://carto.com/">CARTO</a>',
    subdomains: 'abcd',
    maxZoom: 19,
  }).addTo(State.map);

  State.map.on('click', (e) => {
    selectReleasePoint(e.latlng.lat, e.latlng.lng);
  });
}

function initCanvas() {
  // 用 L.Canvas 作为渲染层 (会自动跟随地图平移缩放重绘)
  const CanvasLayer = L.Layer.extend({
    onAdd: function (map) {
      const pane = map.getPane('overlayPane');
      const canvas = (State.canvas = L.DomUtil.create('canvas', 'particle-canvas'));
      canvas.style.position = 'absolute';
      canvas.style.pointerEvents = 'none';
      pane.appendChild(canvas);
      State.ctx = canvas.getContext('2d');
      map.on('moveend resize zoomend', this._reset, this);
      this._reset();
    },
    onRemove: function (map) {
      L.DomUtil.remove(State.canvas);
      map.off('moveend resize zoomend', this._reset, this);
    },
    _reset: function () {
      const size = State.map.getSize();
      const topLeft = State.map.containerPointToLayerPoint([0, 0]);
      L.DomUtil.setPosition(State.canvas, topLeft);
      // 高 DPI 支持
      const dpr = window.devicePixelRatio || 1;
      State.canvas.width = size.x * dpr;
      State.canvas.height = size.y * dpr;
      State.canvas.style.width = size.x + 'px';
      State.canvas.style.height = size.y + 'px';
      State.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      drawFrame();
    },
  });
  State.canvasLayer = new CanvasLayer();
  State.canvasLayer.addTo(State.map);
}

/* ============================ 数据信息顶栏 ============================ */
async function loadDataInfo() {
  try {
    const res = await fetch('/api/data_info');
    const info = await res.json();
    const start = info.time_start.slice(0, 10);
    const end = info.time_end.slice(0, 10);
    document.getElementById('data-badge-text').textContent =
      `ECCO ${info.n_days}天 · ${info.grid_res_deg}° · ${start}~${end}`;
  } catch (e) {
    document.getElementById('data-badge-text').textContent = '数据加载失败';
  }
}

/* ============================ UI 绑定 ============================ */
function bindUI() {
  document.getElementById('simulate-btn').addEventListener('click', runSim);
  document.getElementById('clear-btn').addEventListener('click', resetAll);
  document.getElementById('play-btn').addEventListener('click', togglePlay);
  document.getElementById('rt-particles').addEventListener('click', () => setRenderMode(RenderMode.PARTICLES));
  document.getElementById('rt-heatmap').addEventListener('click', () => setRenderMode(RenderMode.HEATMAP));
  document.getElementById('hint-demo-btn').addEventListener('click', () => {
    const p = { lat: 32.0, lon: -145.0 };
    State.map.flyTo([p.lat, p.lon], 4, { duration: 1.2 });
    setTimeout(() => selectReleasePoint(p.lat, p.lon), 600);
    // 延迟 800ms 自动开始仿真
    setTimeout(runSim, 1200);
  });
  document.querySelectorAll('.preset-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const lat = parseFloat(btn.dataset.lat);
      const lon = parseFloat(btn.dataset.lon);
      State.map.flyTo([lat, lon], Math.max(State.map.getZoom(), 4), { duration: 0.9 });
      selectReleasePoint(lat, lon);
    });
  });
  document.getElementById('tl-slider').addEventListener('input', (e) => {
    pausePlay();
    State.currentStep = parseInt(e.target.value, 10);
    drawFrame();
  });

  // 风漂滑块: 实时更新提示, change (松手) 时若已有模拟结果则重跑
  const wSlider = document.getElementById('windage-slider');
  wSlider.addEventListener('input', (e) => {
    const pct = parseFloat(e.target.value);
    State.windage = pct / 100;  // 0-5% → 0-0.05
    updateWindageUI(pct);
  });
  wSlider.addEventListener('change', () => {
    if (State.releasePoint && State.simData) runSim();
  });
  State.windage = 0;
  updateWindageUI(0);

  // 风场来源切换: climate (零依赖) / era5 (真实再分析风, 需联网)
  const wsClimate = document.getElementById('ws-climate');
  const wsEra5 = document.getElementById('ws-era5');
  const wsNote = document.getElementById('windsource-note');
  const setWindSource = (src) => {
    State.windSource = src;
    wsClimate.classList.toggle('ws-active', src === 'climate');
    wsEra5.classList.toggle('ws-active', src === 'era5');
    wsNote.textContent = src === 'era5'
      ? 'ERA5 再分析 · 需联网'
      : '解析近似 · 零依赖';
    if (State.releasePoint && State.simData && State.windage > 0) runSim();
  };
  wsClimate.addEventListener('click', () => setWindSource('climate'));
  wsEra5.addEventListener('click', () => setWindSource('era5'));
}

function updateWindageUI(pct) {
  const valueEl = document.getElementById('windage-value');
  const hintEl = document.getElementById('windage-hint');
  valueEl.textContent = pct.toFixed(1) + '%';
  let hint = '仅洋流';
  if (pct >= 4.5) hint = '泡沫 / 薄膜';
  else if (pct >= 2.5) hint = '轻质漂浮物';
  else if (pct >= 1.0) hint = '塑料瓶 / 渔网';
  else if (pct >= 0.2) hint = '部分沉水';
  hintEl.textContent = hint;
}

/* ============================ 渲染模式切换 ============================ */
function setRenderMode(mode) {
  if (State.renderMode === mode) return;
  State.renderMode = mode;
  document.getElementById('rt-particles').classList.toggle('rt-active', mode === RenderMode.PARTICLES);
  document.getElementById('rt-heatmap').classList.toggle('rt-active', mode === RenderMode.HEATMAP);
  drawFrame();
}

/* ============================ 选点 ============================ */
function selectReleasePoint(lat, lon) {
  State.releasePoint = { lat, lon };

  // 移除旧 marker
  if (State.releaseMarker) State.map.removeLayer(State.releaseMarker);

  const icon = L.divIcon({
    className: 'release-pin-wrap',
    html: '<div class="release-pin"></div>',
    iconSize: [18, 18],
    iconAnchor: [9, 9],
  });
  State.releaseMarker = L.marker([lat, lon], { icon }).addTo(State.map);

  document.getElementById('coord-display').textContent =
    `${formatLat(lat)}  ${formatLon(lon)}`;

  const btn = document.getElementById('simulate-btn');
  btn.disabled = false;
  document.getElementById('simulate-btn-text').textContent = `释放 200 个虚拟塑料颗粒`;
  document.getElementById('clear-btn').disabled = false;

  document.getElementById('hint-overlay').style.display = 'none';
}

function formatLat(v) { return `${Math.abs(v).toFixed(3)}°${v >= 0 ? 'N' : 'S'}`; }
function formatLon(v) { return `${Math.abs(v).toFixed(3)}°${v >= 0 ? 'E' : 'W'}`; }

/* ============================ 仿真调用 ============================ */
async function runSim() {
  if (!State.releasePoint) return;

  showLoading(true);
  try {
    const res = await fetch('/simulate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        lat: State.releasePoint.lat,
        lon: State.releasePoint.lon,
        windage: State.windage || 0,
        wind_source: State.windSource || 'climate',
      }),
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      const msg = (err.detail && err.detail.message) || `请求失败 (${res.status})`;
      showError(msg);
      return;
    }

    State.simData = await res.json();
    onSimSuccess();
  } catch (e) {
    showError(`网络错误: ${e.message}`);
  } finally {
    showLoading(false);
  }
}

function onSimSuccess() {
  const data = State.simData;

  // 视野对准释放点, zoom 调到能看清 ±0.2° 散布的程度 (zoom ≥ 5.5)
  State.map.flyTo([data.release_point.lat, data.release_point.lon],
                  Math.max(State.map.getZoom(), 5.5),
                  { duration: 0.8 });

  // 填充统计
  fillStats(data);

  // 显示时间轴
  const tl = document.getElementById('timeline-bar');
  tl.style.display = 'flex';
  const slider = document.getElementById('tl-slider');
  slider.max = data.times.length - 1;
  slider.value = 0;

  State.currentStep = 0;
  drawFrame();
  startPlay();
}

function fillStats(data) {
  const s = data.stats;
  const cfg = data.sim_config;
  const windagePct = ((cfg.windage || 0) * 100).toFixed(1);
  const section = document.getElementById('stats-section');
  section.style.display = 'block';
  const grid = document.getElementById('stats-grid');
  grid.innerHTML = `
    <div class="stat-item"><div class="stat-value">${s.n_particles}</div><div class="stat-key">粒子数</div></div>
    <div class="stat-item"><div class="stat-value">${s.sim_days} 天</div><div class="stat-key">模拟时长</div></div>
    <div class="stat-item"><div class="stat-value">${Math.round(s.avg_drift_km)} km</div><div class="stat-key">平均漂移</div></div>
    <div class="stat-item"><div class="stat-value">${Math.round(s.max_drift_km)} km</div><div class="stat-key">最远漂移</div></div>
    <div class="stat-item"><div class="stat-value">${windagePct}%</div><div class="stat-key">风漂</div></div>
    <div class="stat-item"><div class="stat-value">${s.compute_ms} ms</div><div class="stat-key">计算耗时</div></div>
  `;
}

/* ============================ Canvas 渲染 ============================ */
function drawFrame() {
  if (!State.ctx || !State.canvas) return;
  const ctx = State.ctx;
  const map = State.map;
  const size = map.getSize();

  ctx.clearRect(0, 0, size.x, size.y);

  if (!State.simData) return;

  const step = State.currentStep;
  const times = State.simData.times;

  // 时间标签
  updateTimeLabel(times[step]);

  if (State.renderMode === RenderMode.HEATMAP) {
    drawHeatmapFrame(ctx, map, size, step);
  } else {
    drawParticlesFrame(ctx, map, step);
  }
  updateSliderUI();
}

/* ---- 粒子模式 ---- */
function drawParticlesFrame(ctx, map, step) {
  const data = State.simData;
  const TRAIL_LEN = Math.min(10, step);

  // 根据 zoom 动态放大粒子点半径, 以保证可视性
  const radiusScale = Math.max(1, Math.pow(2, 4 - map.getZoom()));
  const pr = 2.4 * radiusScale;

  // 先画拖尾 (从后往前, 越往前越淡/越小)
  for (const traj of data.trajectories) {
    const lats = traj.lats, lons = traj.lons;
    for (let t = Math.max(0, step - TRAIL_LEN); t < step; t++) {
      const frac = (t - (step - TRAIL_LEN)) / Math.max(TRAIL_LEN, 1);
      const a = frac * 0.42;
      const tr = 1.2 + frac * 1.4;
      drawPointWithGlow(map, lats[t], lons[t], tr * radiusScale * 0.6, hexA(COLORS.particle, a));
    }
  }
  // 主粒子 (带 glow)
  for (const traj of data.trajectories) {
    const lats = traj.lats, lons = traj.lons;
    drawPointWithGlow(map, lats[step], lons[step], pr, COLORS.particle);
  }
}

function drawPointWithGlow(map, lat, lon, r, color) {
  if (lat == null || lon == null || isNaN(lat) || isNaN(lon)) return;
  const pt = map.latLngToContainerPoint([lat, lon]);
  const ctx = State.ctx;
  ctx.save();
  ctx.shadowColor = COLORS.particle;
  ctx.shadowBlur = r * 2.5;
  ctx.beginPath();
  ctx.arc(pt.x, pt.y, r, 0, Math.PI * 2);
  ctx.fillStyle = color;
  ctx.fill();
  ctx.restore();
}

/* ---- 热力图模式 ----
 * 在 offscreen 上以 additive blend 累积所有粒子的 radial gradient,
 * 再用 precomputed 颜色 ramp 把密度映射到 颜色+falpha.
 * 视觉: 海洋深处透明 → 低密度青色 → 高密度玉绿色高亮 → 中心白色热点 */
function ensureOffscreen(size) {
  if (!offCanvas || offCanvas.width !== size.x || offCanvas.height !== size.y) {
    offCanvas = document.createElement('canvas');
    offCanvas.width = size.x;
    offCanvas.height = size.y;
    offCtx = offCanvas.getContext('2d');
  }
  return offCtx;
}

// 预生成颜色 ramp: i ∈ [0,255] → [r,g,b,a], 类似 viridis 但偏玉绿
  let _ramp = null;
function getColorRamp() {
  if (_ramp) return _ramp;
  _ramp = new Uint8ClampedArray(256 * 4);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    // 三段: 透明 → 深蓝/青 → 玉绿高亮 (最高处微微偏白但不要惨白)
    let r, g, b, a;
    if (t < 0.08) {
      r = 0; g = 0; b = 0; a = 0;
    } else if (t < 0.32) {
      const s = (t - 0.08) / 0.24;
      // 深青 (0,60,120) → 玉绿 (0,220,155)
      r = 0;
      g = Math.round(60 * (1 - s) + 220 * s);
      b = Math.round(120 * (1 - s) + 155 * s);
      a = Math.round(s * 230);
    } else if (t < 0.6) {
      const s = (t - 0.32) / 0.28;
      // 玉绿 → 亮玉绿
      r = Math.round(0 * (1 - s) + 80 * s);
      g = Math.round(220 * (1 - s) + 255 * s);
      b = Math.round(155 * (1 - s) + 200 * s);
      a = 235;
    } else {
      const s = (t - 0.6) / 0.40;
      // 亮玉绿 → 金白微黄 (Ocean Cleanup 风格)
      r = Math.round(80 * (1 - s) + 255 * s);
      g = 255;
      b = Math.round(200 * (1 - s) + 220 * s);
      a = 245;
    }
    _ramp[i * 4 + 0] = r;
    _ramp[i * 4 + 1] = g;
    _ramp[i * 4 + 2] = b;
    _ramp[i * 4 + 3] = a;
  }
  return _ramp;
}

function drawHeatmapFrame(ctx, map, size, step) {
  const data = State.simData;
  const off = ensureOffscreen(size);

  // 清屏 + 累加
  off.globalCompositeOperation = 'source-over';
  off.clearRect(0, 0, size.x, size.y);
  off.globalCompositeOperation = 'lighter';

  // 半径: 随 zoom 缩放 (zoom 6 时 ~30 px, zoom 3 时 ~120 px, 形成蓬松云)
  const radiusPx = Math.max(18, 240 / Math.pow(2, map.getZoom() - 3));

  for (const traj of data.trajectories) {
    const lat = traj.lats[step], lon = traj.lons[step];
    if (lat == null || isNaN(lat)) continue;
    const pt = map.latLngToContainerPoint([lat, lon]);
    // 出屏剔除 (一点性能优化)
    if (pt.x < -radiusPx || pt.x > size.x + radiusPx || pt.y < -radiusPx || pt.y > size.y + radiusPx) continue;

    const grd = off.createRadialGradient(pt.x, pt.y, 0, pt.x, pt.y, radiusPx);
    grd.addColorStop(0, 'rgba(255,255,255,0.16)');
    grd.addColorStop(0.35, 'rgba(255,255,255,0.08)');
    grd.addColorStop(1, 'rgba(255,255,255,0)');
    off.fillStyle = grd;
    off.beginPath();
    off.arc(pt.x, pt.y, radiusPx, 0, Math.PI * 2);
    off.fill();
  }

  // 把 alpha 强度映射成颜色 ramp
  const img = off.getImageData(0, 0, size.x, size.y);
  const src = img.data;
  const ramp = getColorRamp();
  for (let i = 0; i < src.length; i += 4) {
    const alpha = src[i]; // radial gradient 的 R 通道被我们用 white 当 alpha
    const o = alpha * 4;
    src[i + 0] = ramp[o + 0];
    src[i + 1] = ramp[o + 1];
    src[i + 2] = ramp[o + 2];
    src[i + 3] = ramp[o + 3];
  }
  off.putImageData(img, 0, 0);

  // 画回主 canvas
  State.ctx.drawImage(offCanvas, 0, 0);
}

function hexA(hex, alpha) {
  const r = parseInt(hex.slice(1, 3), 16);
  const g = parseInt(hex.slice(3, 5), 16);
  const b = parseInt(hex.slice(5, 7), 16);
  return `rgba(${r},${g},${b},${alpha})`;
}

function drawPoint(map, lat, lon, r, color) {
  if (lat == null || lon == null || isNaN(lat) || isNaN(lon)) return;
  // Leaflet 把经纬度投影到 container 坐标
  const pt = map.latLngToContainerPoint([lat, lon]);
  ctx_fillCircle(pt.x, pt.y, r, color);
}

function ctx_fillCircle(x, y, r, color) {
  const ctx = State.ctx;
  ctx.beginPath();
  ctx.arc(x, y, r, 0, Math.PI * 2);
  ctx.fillStyle = color;
  ctx.fill();
}

function updateTimeLabel(isoTs) {
  const d = new Date(isoTs);
  const label = d.toISOString().slice(0, 16).replace('T', ' ');
  const dateStart = new Date(State.simData.times[0]);
  const dayIdx = Math.round((d - dateStart) / 86400000);
  document.getElementById('tl-time-label').textContent = label + ' UTC';
  // 数据起始于日中天 (12:00), 第一个保存点 dayIdx=0, 尾部 (dayIdx=17.75 → round=18)
  // 所以 clamp 到总共天数, 避免出现 "第 19 天 · 共 18 天"
  const totalDays = Math.round(State.simData.stats.sim_days);
  const dayHuman = Math.min(totalDays, dayIdx + 1);
  document.getElementById('tl-day-label').textContent = `第 ${dayHuman} 天 · 共 ${totalDays} 天`;
}

function updateSliderUI() {
  const slider = document.getElementById('tl-slider');
  const max = parseInt(slider.max, 10) || 1;
  const cur = parseInt(slider.value, 10);
  if (cur !== State.currentStep) slider.value = State.currentStep;
  const pct = (State.currentStep / max) * 100;
  slider.style.setProperty('--progress', pct + '%');
}

/* ============================ 播放控制 ============================ */
function togglePlay() { State.playing ? pausePlay() : startPlay(); }

function startPlay() {
  if (!State.simData) return;
  State.playing = true;
  document.getElementById('play-icon').style.display = 'none';
  document.getElementById('pause-icon').style.display = 'block';
  if (State.playTimer) clearInterval(State.playTimer);
  State.playTimer = setInterval(nextFrame, State.playIntervalMs);
}

function pausePlay() {
  State.playing = false;
  document.getElementById('play-icon').style.display = 'block';
  document.getElementById('pause-icon').style.display = 'none';
  if (State.playTimer) { clearInterval(State.playTimer); State.playTimer = null; }
}

function nextFrame() {
  if (!State.simData) { pausePlay(); return; }
  State.currentStep = (State.currentStep + 1) % State.simData.times.length;
  drawFrame();
}

/* ============================ 清除 ============================ */
function resetAll() {
  pausePlay();
  State.simData = null;
  State.currentStep = 0;
  if (State.releaseMarker) { State.map.removeLayer(State.releaseMarker); State.releaseMarker = null; }
  State.releasePoint = null;
  drawFrame();

  document.getElementById('coord-display').textContent = '尚未选择';
  document.getElementById('simulate-btn').disabled = true;
  document.getElementById('simulate-btn-text').textContent = '先在地图上选择海域';
  document.getElementById('clear-btn').disabled = true;
  document.getElementById('stats-section').style.display = 'none';
  document.getElementById('timeline-bar').style.display = 'none';
  document.getElementById('hint-overlay').style.display = 'flex';
}

/* ============================ 提示 ============================ */
function showLoading(show) {
  document.getElementById('loading-overlay').style.display = show ? 'flex' : 'none';
}

let errorTimer = null;
function showError(msg) {
  const toast = document.getElementById('error-toast');
  document.getElementById('error-text').textContent = msg;
  toast.style.display = 'flex';
  if (errorTimer) clearTimeout(errorTimer);
  errorTimer = setTimeout(() => { toast.style.display = 'none'; }, 4500);
}
