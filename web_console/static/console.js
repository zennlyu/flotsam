/* ═══════════════════════════════════════════════════════════
   FLOTSAM Mission Console — blueprint renderer
   等值线线稿 (marching squares) + 航迹回放 + 遥测面板
   ═══════════════════════════════════════════════════════════ */
"use strict";

// ------------------------------------------------------------
// 全局状态
// ------------------------------------------------------------
const S = {
  map: null,
  runKey: null,
  manifest: null,
  plan: null,
  field: null,
  ensemble: null,
  recovery: null,
  trace: null,
  evidenceChain: null, // CA5: 当前调查回收区的证据链
  aisResult: null, // CA6: 当前观测点的 AIS 相交结果
  evolution: null,
  evoEnabled: false,
  evoFrame: 0,
  evoPlaying: false,
  evoRafId: null,
  evoPos: 0, // 连续播放位置 (浮点帧号)
  evoLastTick: -1,
  evoCache: null, // 帧号 → 等值线层级数据缓存 (播放期间复用)
  evoSpeed: 1, // 播放速度倍率 (0.5× / 1× / 2×)
  mode: "forecast", // 左轨当前步骤 (MODES 的键)
  // 反向溯源 (W18)
  btPoints: [], // 用户点选的观测点 [{lon, lat}]
  btPicking: false,
  btLayer: null,
  layers: {
    density: null,
    confidence: null,
    tracks: null,
    observations: null,
    hotspots: null,
    recovery: null,
    sources: null,
    grid: null,
    compare: null,
    ensemble: null,
  },
  visible: {
    density: true,
    confidence: false,
    tracks: false,
    observations: false,
    hotspots: false,
    recovery: true,
    sources: true,
    grid: false,
    compare: true,
    ensemble: false,
  },
  // 时间轴
  tMin: 0,
  tMax: 1,
  tNow: 0,
  playing: false,
  speed: 8, // 倍速 (基准 60 仿真秒 / 真实秒)
  rafId: null,
  lastFrame: 0,
  droneMarkers: [],
  flownLines: [],
  obsMarkers: [],
  driftPts: null,
  driftLayer: null,
  driftNow: null,
};

const BASE_RATE = 60; // 1× = 60 仿真秒 / 真实秒

// ------------------------------------------------------------
// 工具
// ------------------------------------------------------------
function $(id) { return document.getElementById(id); }

function toast(msg, ms = 3200) {
  const el = $("toast");
  el.textContent = msg;
  el.style.display = "block";
  clearTimeout(el._timer);
  el._timer = setTimeout(() => { el.style.display = "none"; }, ms);
}

function fmtLon(lon) {
  return `${Math.abs(lon).toFixed(3)}°${lon >= 0 ? "E" : "W"}`;
}
function fmtLat(lat) {
  return `${Math.abs(lat).toFixed(3)}°${lat >= 0 ? "N" : "S"}`;
}

function fmtClock(tUnix, t0) {
  const dt = Math.max(0, tUnix - t0);
  const h = Math.floor(dt / 3600);
  const m = Math.floor((dt % 3600) / 60);
  return `T+${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}`;
}

function sourceName(s) {
  const known = { hycom: "HYCOM", era5: "ERA5", glorys: "GLORYS", ecco: "ECCO" };
  const key = String(s || "").toLowerCase();
  return known[key] || s;
}

function runLabel(r) {
  const name = (r && r.region) || "未命名区域";
  const m = String((r && r.key) || "").match(/(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})/);
  if (!m) return name;
  return `${name} · ${Number(m[2])}月${Number(m[3])}日 ${m[4]}:${m[5]}Z`;
}

function fmtUTC(tUnix) {
  const d = new Date(tUnix * 1000);
  const p = (n) => String(n).padStart(2, "0");
  return `${d.getUTCFullYear()}-${p(d.getUTCMonth() + 1)}-${p(d.getUTCDate())} ` +
    `${p(d.getUTCHours())}:${p(d.getUTCMinutes())}Z`;
}

async function getJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url} → HTTP ${r.status}`);
  return r.json();
}

// ------------------------------------------------------------
// Marching squares — 规则网格 → 等值线段 (lon/lat 空间)
// values[iy][ix], lat/lon 均升序
// ------------------------------------------------------------
function contourSegments(lon, lat, values, level) {
  const segs = [];
  const nlat = lat.length, nlon = lon.length;
  for (let iy = 0; iy < nlat - 1; iy++) {
    const row0 = values[iy], row1 = values[iy + 1];
    for (let ix = 0; ix < nlon - 1; ix++) {
      const bl = row0[ix], br = row0[ix + 1];
      const tr = row1[ix + 1], tl = row1[ix];
      let idx = 0;
      if (bl > level) idx |= 1;
      if (br > level) idx |= 2;
      if (tr > level) idx |= 4;
      if (tl > level) idx |= 8;
      if (idx === 0 || idx === 15) continue;

      const x0 = lon[ix], x1 = lon[ix + 1];
      const y0 = lat[iy], y1 = lat[iy + 1];
      // 边上插值点
      const bottom = () => [x0 + (x1 - x0) * (level - bl) / (br - bl), y0];
      const right = () => [x1, y0 + (y1 - y0) * (level - br) / (tr - br)];
      const top = () => [x0 + (x1 - x0) * (level - tl) / (tr - tl), y1];
      const left = () => [x0, y0 + (y1 - y0) * (level - bl) / (tl - bl)];

      const push = (a, b) => segs.push([a[0], a[1], b[0], b[1]]);
      switch (idx) {
        case 1: case 14: push(left(), bottom()); break;
        case 2: case 13: push(bottom(), right()); break;
        case 3: case 12: push(left(), right()); break;
        case 4: case 11: push(top(), right()); break;
        case 5: push(left(), top()); push(bottom(), right()); break;
        case 6: case 9: push(bottom(), top()); break;
        case 7: case 8: push(left(), top()); break;
        case 10: push(left(), bottom()); push(top(), right()); break;
      }
    }
  }
  return segs;
}

// 对数间隔等值层级 (密度场跨量级)
function densityLevels(values) {
  let vmax = 0;
  for (const row of values) for (const v of row) if (v > vmax) vmax = v;
  if (vmax <= 0) return [];
  const vmin = vmax * 1e-3;
  const levels = [];
  const n = 8;
  for (let i = 0; i < n; i++) {
    levels.push(vmin * Math.pow(vmax / vmin, i / (n - 1)));
  }
  return levels;
}

// ------------------------------------------------------------
// Canvas 等值线图层 (线稿风格)
// ------------------------------------------------------------
const ContourLayer = L.Layer.extend({
  initialize(options) {
    L.setOptions(this, options); // {segments, color, width, dash, alphaScale}
  },
  setData(segmentsByLevel) {
    this._levels = segmentsByLevel; // [{level, segs, major}]
    if (this._map) this._redraw();
  },
  setWash(lon, lat, values) {
    this._wash = lon && lat && values ? { lon, lat, values } : null;
    if (this._map) this._redraw();
  },
  setAlpha(a) {
    // 整体透明度倍率 (演化帧间淡入淡出用); 不触发重算, 仅重绘
    this._alphaScale = a;
    if (this._map) this._redraw();
  },
  onAdd(map) {
    this._map = map;
    this._canvas = L.DomUtil.create("canvas", "leaflet-contour-layer");
    this._canvas.style.pointerEvents = "none";
    // 地图整层是 z-index 400 的层叠上下文. 画布若挂在容器上且 z 低于 400, 会被瓦片完全盖住.
    let parent = null;
    if (map.getPane && map.createPane) {
      parent = map.getPane("plastic");
      if (!parent) {
        parent = map.createPane("plastic");
        parent.style.zIndex = "350";
        parent.style.pointerEvents = "none";
      }
      this._inPane = true;
    } else {
      this._canvas.style.position = "absolute";
      this._canvas.style.zIndex = "450";
      parent = map.getContainer();
      this._inPane = false;
    }
    parent.appendChild(this._canvas);
    map.on("move zoom viewreset resize", this._redraw, this);
    this._redraw();
  },
  onRemove(map) {
    L.DomUtil.remove(this._canvas);
    map.off("move zoom viewreset resize", this._redraw, this);
  },
  _redraw() {
    const map = this._map;
    const size = map.getSize();
    const canvas = this._canvas;
    if (canvas.width !== size.x) canvas.width = size.x;
    if (canvas.height !== size.y) canvas.height = size.y;
    if (this._inPane && map.containerPointToLayerPoint && L.DomUtil.setPosition) {
      L.DomUtil.setPosition(canvas, map.containerPointToLayerPoint([0, 0]));
    }
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, size.x, size.y);
    const opts = this.options;
    const alphaScale = this._alphaScale != null ? this._alphaScale : 1;
    // 有概率场: 画平滑色场 + 它自己的等值线 (在加密后的场上求, 一两格的场也不会出菱形框).
    if (this._wash) {
      this._paintField(ctx, map, size, alphaScale);
      return;
    }
    if (!this._levels) return;
    this._strokeLevels(ctx, map, size, this._levels, opts.color, opts.width, opts.alpha * alphaScale, opts.dash);
  },
  _strokeLevels(ctx, map, size, levels, color, width, alpha, dash) {
    const margin = 80;
    for (const { segs, major } of levels) {
      ctx.beginPath();
      ctx.strokeStyle = color;
      ctx.lineWidth = major ? width * 1.4 : width;
      ctx.globalAlpha = major ? alpha : alpha * 0.55;
      ctx.setLineDash(dash || []);
      for (const s of segs) {
        const a = map.latLngToContainerPoint([s[1], s[0]]);
        const b = map.latLngToContainerPoint([s[3], s[2]]);
        // 视口外裁剪
        if ((a.x < -margin && b.x < -margin) || (a.x > size.x + margin && b.x > size.x + margin) ||
            (a.y < -margin && b.y < -margin) || (a.y > size.y + margin && b.y > size.y + margin)) continue;
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
      }
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
    ctx.setLineDash([]);
  },
  _paintField(ctx, map, size, alphaScale) {
    const wash = this._wash;
    const fine = refineField(wash.lon, wash.lat, wash.values);
    if (!fine) return;
    const nw = map.latLngToContainerPoint([fine.latMax, fine.lonMin]);
    const se = map.latLngToContainerPoint([fine.latMin, fine.lonMax]);
    const w = se.x - nw.x, h = se.y - nw.y;
    if (!(w > 1 && h > 1)) return;
    if (nw.x > size.x || nw.y > size.y || se.x < 0 || se.y < 0) return;
    const raster = fieldRaster(fine);
    if (raster) {
      ctx.globalAlpha = alphaScale;
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";
      ctx.drawImage(raster, nw.x, nw.y, w, h);
      ctx.globalAlpha = 1;
    }
    this._strokeLevels(ctx, map, size, fine.isolines, "#bff4fb", 1, 0.5 * alphaScale, null);
  },
});

// ------------------------------------------------------------
// 概率场加密 + 着色 (ContourLayer 的色场用)
// ------------------------------------------------------------
// 粗网格 (约 10 km 一格) 直接画会是马赛克. 这里双线性加密, 行按墨卡托 y
// 等距重采样 (这样整张图一次 drawImage 就和底图对齐), 再求三条等值线.
// 结果按 values 数组缓存: 播放时每帧只算一次.
const FIELD_UPSAMPLE = 6;
const FIELD_FLOOR = 0.04; // 低于峰值 4% 不着色
const FIELD_RAMP = [
  // [相对峰值, r, g, b, alpha]
  [0.0, 14, 92, 120, 0.0],
  [0.12, 18, 122, 152, 0.42],
  [0.4, 30, 176, 206, 0.66],
  [0.72, 63, 216, 240, 0.82],
  [1.0, 236, 253, 255, 0.94],
];
const _fineCache = typeof WeakMap === "function" ? new WeakMap() : null;

function mercY(latDeg) {
  const φ = latDeg * Math.PI / 180;
  return Math.log(Math.tan(Math.PI / 4 + φ / 2));
}

function mercLat(y) {
  return (2 * Math.atan(Math.exp(y)) - Math.PI / 2) * 180 / Math.PI;
}

function rampColor(t) {
  const r = FIELD_RAMP;
  if (t <= r[0][0]) return r[0].slice(1);
  for (let i = 1; i < r.length; i++) {
    if (t <= r[i][0]) {
      const a = r[i - 1], b = r[i];
      const f = (t - a[0]) / (b[0] - a[0]);
      return [1, 2, 3, 4].map((k) => a[k] + (b[k] - a[k]) * f);
    }
  }
  return r[r.length - 1].slice(1);
}

// 返回 {lon[], lat[] (升序, 墨卡托等距), values[][] (0..1, 相对峰值), isolines, 边界}
function refineField(lon, lat, values) {
  if (!lon || !lat || !values || lon.length < 2 || lat.length < 2) return null;
  if (_fineCache && _fineCache.has(values)) return _fineCache.get(values);
  const nlat = Math.min(lat.length, values.length), nlon = lon.length;
  let vmax = 0;
  for (let iy = 0; iy < nlat; iy++) for (const v of values[iy]) if (v > vmax) vmax = v;
  let out = null;
  if (vmax > 0 && nlat >= 2) {
    const up = FIELD_UPSAMPLE;
    const W = (nlon - 1) * up + 1, H = (nlat - 1) * up + 1;
    const asc = lat[nlat - 1] >= lat[0];
    const latMin = asc ? lat[0] : lat[nlat - 1], latMax = asc ? lat[nlat - 1] : lat[0];
    const y0 = mercY(latMin), y1 = mercY(latMax);
    const fLon = [], fLat = [], fVal = [];
    for (let i = 0; i < W; i++) fLon.push(lon[0] + ((lon[nlon - 1] - lon[0]) * i) / (W - 1));
    for (let j = 0; j < H; j++) {
      const la = mercLat(y0 + ((y1 - y0) * j) / (H - 1));
      fLat.push(la);
      // 该纬度在原网格里的分数行号 (原网格纬度等距)
      let fy = ((la - lat[0]) / (lat[nlat - 1] - lat[0])) * (nlat - 1);
      fy = Math.max(0, Math.min(nlat - 1, fy));
      const r0 = Math.min(Math.floor(fy), nlat - 2), ty = fy - r0;
      const rowA = values[r0], rowB = values[r0 + 1];
      const row = new Array(W);
      for (let i = 0; i < W; i++) {
        const fx = i / up;
        const c0 = Math.min(Math.floor(fx), nlon - 2), tx = fx - c0;
        const v = (rowA[c0] || 0) * (1 - tx) * (1 - ty) + (rowA[c0 + 1] || 0) * tx * (1 - ty) +
          (rowB[c0] || 0) * (1 - tx) * ty + (rowB[c0 + 1] || 0) * tx * ty;
        row[i] = v / vmax;
      }
      fVal.push(row);
    }
    out = {
      lon: fLon, lat: fLat, values: fVal,
      lonMin: fLon[0], lonMax: fLon[W - 1], latMin, latMax,
      isolines: [0.15, 0.4, 0.75].map((lv, i) => ({
        level: lv,
        segs: contourSegments(fLon, fLat, fVal, lv),
        major: i === 2,
      })),
      raster: undefined,
    };
  }
  if (_fineCache) _fineCache.set(values, out);
  return out;
}

// 加密场 → 离屏画布 (一像素一格, 北在上). 没有 canvas 的环境 (测试桩) 返回 null.
function fieldRaster(fine) {
  if (fine.raster !== undefined) return fine.raster;
  fine.raster = null;
  if (typeof document === "undefined" || !document.createElement) return null;
  const cv = document.createElement("canvas");
  if (!cv || typeof cv.getContext !== "function") return null;
  const H = fine.values.length, W = fine.values[0].length;
  cv.width = W;
  cv.height = H;
  const cx = cv.getContext("2d");
  if (!cx || !cx.createImageData) return null;
  const img = cx.createImageData(W, H);
  for (let j = 0; j < H; j++) {
    const row = fine.values[H - 1 - j]; // 画布第 0 行 = 最北
    for (let i = 0; i < W; i++) {
      const t = row[i];
      if (!(t > FIELD_FLOOR)) continue;
      // 0.6 次幂: 把外围的低概率区提亮, 不然只看得见核心
      const c = rampColor(Math.pow(t, 0.6));
      const k = (j * W + i) * 4;
      img.data[k] = c[0];
      img.data[k + 1] = c[1];
      img.data[k + 2] = c[2];
      img.data[k + 3] = c[3] * 255;
    }
  }
  cx.putImageData(img, 0, 0);
  fine.raster = cv;
  return cv;
}

// ------------------------------------------------------------
// 数据加载
// ------------------------------------------------------------
async function loadRuns() {
  const { runs } = await getJSON("/api/runs");
  const sel = $("run-select");
  sel.innerHTML = "";
  if (!runs.length) {
    const opt = document.createElement("option");
    opt.textContent = "无运行输出";
    sel.appendChild(opt);
    setMapEmpty(true);
    toast("尚无运行 — 点「新运行」走完软件闭环");
    return;
  }
  setMapEmpty(false);
  for (const r of runs) {
    const opt = document.createElement("option");
    opt.value = r.key;
    opt.textContent = runLabel(r);
    opt.title = r.key;
    sel.appendChild(opt);
  }
  const wanted = urlParam("run");
  const first = runs.some((r) => r.key === wanted) ? wanted : runs[0].key;
  sel.value = first;
  sel.onchange = () => loadRun(sel.value);
  populateCompareSelects(runs);
  await loadRun(first);
  const frame = Number(urlParam("frame"));
  const nFrames = S.evolution && S.evolution.prob ? S.evolution.prob.length : 0;
  if (S.evoEnabled && Number.isInteger(frame) && frame > 0 && frame < nFrames) {
    S.evoFrame = frame;
    S.evoPos = frame;
    $("evo-slider").value = frame;
    updateEvoReadout();
    renderDensityContours();
  }
}

function synthesizeManifest(plan, field) {
  // 旧版运行无 run_manifest.json 时的前端兜底
  const sorties = plan.sorties || [];
  return {
    schema: "flotsam.run-manifest/v1 (synthesized)",
    region: { key: "", name: plan.region || "目标海域", bbox: null },
    forcing: (plan.meta) || {},
    sources: [],
    summary: {
      total_estimated: null,
      total_detected: null,
      n_observations: null,
      n_sorties: plan.n_sorties || sorties.length,
      n_drones: new Set(sorties.map((s) => s.drone_id)).size,
      total_distance_km: plan.total_distance_km || 0,
      coverage_percent: null,
      n_rounds: (plan.meta || {}).n_rounds,
    },
    hotspots: [],
    wind_windows: plan.wind_windows || [],
    sorties: sorties.map((s) => ({
      drone_id: s.drone_id,
      t_start: s.t_start,
      t_end: s.t_end,
      duration_h: s.duration_h,
      distance_km: s.distance_km,
      n_waypoints: (s.waypoints || []).length,
      n_observations: null,
    })),
  };
}

async function loadRun(key) {
  S.runKey = key;
  stopPlayback();
  stopEvoPlayback(); // 切换运行时停止上一运行的演化播放
  clearCompare(); // 切换运行时清除上一次对比 (差值场绑定特定运行对)
  clearBt(); // 切换运行时清除反向溯源 (回溯绑定特定运行的归档流场)
  try {
    const [plan, field] = await Promise.all([
      getJSON(`/api/run/${key}/plan`),
      getJSON(`/api/run/${key}/field`),
    ]);
    let manifest;
    try {
      manifest = await getJSON(`/api/run/${key}/manifest`);
    } catch {
      manifest = synthesizeManifest(plan, field);
    }
    let recovery = null;
    try {
      recovery = await getJSON(`/api/run/${key}/recovery`);
    } catch {
      recovery = null; // 旧版运行无回收规划
    }
    let trace = null;
    try {
      trace = await getJSON(`/api/run/${key}/decision-trace`);
    } catch {
      trace = null; // 旧版运行无决策轨迹
    }
    let evolution = null;
    try {
      evolution = await getJSON(`/api/run/${key}/evolution`);
    } catch {
      evolution = null; // 旧版运行无预测演化
    }
    let ensemble = null;
    try {
      ensemble = await getJSON(`/api/run/${key}/ensemble`);
    } catch {
      ensemble = null; // 未启用 --ensemble 的运行无集合产物
    }
    S.plan = plan;
    S.field = field;
    S.manifest = manifest;
    S.recovery = recovery;
    S.trace = trace;
    S.evidenceChain = null; // 新运行 → 证据链复位 (待用户点选回收区)
    S.aisResult = null; // 新运行 → AIS 相交复位
    S.evolution = evolution;
    S.ensemble = ensemble;
    S.driftPts = null;
    S.evoEnabled = !!(evolution && Array.isArray(evolution.prob) && evolution.prob.length > 1);
    S.evoFrame = 0;
    S.evoCache = null; // 新运行的演化数据不同, 清空等值线缓存
    renderAll();
    toast("这场预报已载入");
  } catch (e) {
    toast(`加载失败: ${e.message}`);
  }
}

// ------------------------------------------------------------
// 渲染
// ------------------------------------------------------------
function renderAll() {
  S.driftPts = driftTrack(S.evolution);
  renderHeader();
  renderStats();
  renderHotspots();
  renderSorties();
  renderWind();
  renderRecovery();
  renderDecisionTrace();
  renderEvidenceChain(); // CA5: 无选中区时显示占位提示
  renderEvolutionControls();
  renderFlowCard();
  renderForecastKpis();
  renderSources();
  renderEvidence();
  renderEvoTicks();
  renderMapLayers();
  initTimeline();
  setMode(S.mode || "forecast");
}

// 质量超过该帧峰值 2% 的格子: 质心 + 包络. 路径用质心, 视野用包络.
function massCentroid(lon, lat, values) {
  let vmax = 0;
  for (const row of values) for (const v of row) if (v > vmax) vmax = v;
  if (!(vmax > 0)) return null;
  const thr = vmax * 0.02;
  let wsum = 0, lonSum = 0, latSum = 0;
  let minLon = Infinity, maxLon = -Infinity, minLat = Infinity, maxLat = -Infinity;
  const nlat = Math.min(lat.length, values.length);
  for (let iy = 0; iy < nlat; iy++) {
    const row = values[iy];
    const nlon = Math.min(lon.length, row.length);
    for (let ix = 0; ix < nlon; ix++) {
      const v = row[ix];
      if (!(v > thr)) continue;
      wsum += v;
      lonSum += v * lon[ix];
      latSum += v * lat[iy];
      if (lon[ix] < minLon) minLon = lon[ix];
      if (lon[ix] > maxLon) maxLon = lon[ix];
      if (lat[iy] < minLat) minLat = lat[iy];
      if (lat[iy] > maxLat) maxLat = lat[iy];
    }
  }
  if (!(wsum > 0)) return null;
  return { lon: lonSum / wsum, lat: latSum / wsum, minLon, maxLon, minLat, maxLat };
}

function driftTrack(evo) {
  if (!evo || !Array.isArray(evo.prob)) return [];
  const times = evo.time_h || [];
  const pts = [];
  for (let i = 0; i < evo.prob.length; i++) {
    const c = massCentroid(evo.lon, evo.lat, evo.prob[i]);
    if (!c) continue;
    c.t = times[i] != null ? Number(times[i]) : i;
    c.frame = i;
    pts.push(c);
  }
  return pts;
}

function haversineKm(a, b) {
  const R = 6371;
  const dLat = (b.lat - a.lat) * Math.PI / 180;
  const dLon = (b.lon - a.lon) * Math.PI / 180;
  const la1 = a.lat * Math.PI / 180;
  const la2 = b.lat * Math.PI / 180;
  const h = Math.sin(dLat / 2) ** 2 + Math.cos(la1) * Math.cos(la2) * Math.sin(dLon / 2) ** 2;
  return 2 * R * Math.asin(Math.min(1, Math.sqrt(h)));
}

function bearingDeg(a, b) {
  const φ1 = a.lat * Math.PI / 180;
  const φ2 = b.lat * Math.PI / 180;
  const Δλ = (b.lon - a.lon) * Math.PI / 180;
  const y = Math.sin(Δλ) * Math.cos(φ2);
  const x = Math.cos(φ1) * Math.sin(φ2) - Math.sin(φ1) * Math.cos(φ2) * Math.cos(Δλ);
  return (Math.atan2(y, x) * 180 / Math.PI + 360) % 360;
}

function compass8(deg) {
  const names = ["北", "东北", "东", "东南", "南", "西南", "西", "西北"];
  return names[Math.round(deg / 45) % 8];
}

function hotCells(lon, lat, values, frac) {
  let vmax = 0;
  for (const row of values) for (const v of row) if (v > vmax) vmax = v;
  if (!(vmax > 0) || !lon || !lat) return [];
  const thr = vmax * frac;
  const cells = [];
  const nlat = Math.min(lat.length, values.length);
  for (let iy = 0; iy < nlat; iy++) {
    const row = values[iy];
    const nlon = Math.min(lon.length, row.length);
    for (let ix = 0; ix < nlon; ix++) {
      if (row[ix] > thr) cells.push({ lon: lon[ix], lat: lat[iy], v: row[ix] });
    }
  }
  cells.sort((a, b) => b.v - a.v);
  return cells;
}

// 两团相距很远、而且到预报结束都还在: 质心会落在中间的空海上, 不能画成一条漂移路径.
function splitField(evo) {
  if (!evo || !evo.prob || evo.prob.length < 2) return null;
  const first = hotCells(evo.lon, evo.lat, evo.prob[0], 0.4);
  const last = hotCells(evo.lon, evo.lat, evo.prob[evo.prob.length - 1], 0.4);
  if (first.length < 2 || last.length < 2) return null;
  const apart = haversineKm(first[0], first[1]);
  const still = haversineKm(last[0], last[1]);
  if (apart < 30 || still < 30) return null;
  return { apart, first, last };
}

function driftPhrase(pts) {
  const split = splitField(S.evolution);
  const km = pts && pts.length >= 2 ? haversineKm(pts[0], pts[pts.length - 1]) : 0;
  if (split) {
    return `塑料集中在相距约 ${split.apart.toFixed(0)} 公里的两处，到预报结束两处都还在。质量中心约移动 ${km.toFixed(0)} 公里。`;
  }
  if (!pts || pts.length < 2) return "";
  if (km < 8) return `质量中心只移动了约 ${Math.max(km, 0).toFixed(0)} 公里。`;
  const dir = compass8(bearingDeg(pts[0], pts[pts.length - 1]));
  return `质量中心向${dir}约 ${km.toFixed(0)} 公里。`;
}

function renderFlowCard() {
  const el = $("flow-sentence");
  if (!el || !S.manifest) return;
  const region = (S.manifest.region && S.manifest.region.name) || "这块海";
  const times = (S.evolution && S.evolution.time_h) || [];
  const start = times.length ? Number(times[0]) : null;
  const end = times.length ? Number(times[times.length - 1]) : null;
  const horizon = start != null && end != null
    ? `预报从 ${start.toFixed(0)} 小时到 ${end.toFixed(0)} 小时。`
    : "这场运行没有随时间变化的预报。";
  const move = driftPhrase(S.driftPts);
  const lead = move ? `${region}。${move}` : `${region}的塑料会随洋流移动。`;
  let where = "";
  const zones = (S.recovery && S.recovery.zones) || [];
  if (zones.length) {
    const z = zones.slice().sort((a, b) => Number(b.mass_fraction) - Number(a.mass_fraction))[0];
    where = `质量最集中的一处约占 ${(Number(z.mass_fraction) * 100).toFixed(0)}%。`;
  }
  el.textContent = `${lead}${horizon}${where}`;
}

function renderHeader() {
  const m = S.manifest;
  $("region-name").textContent = (m.region && m.region.name) || "—";
  const f = m.forcing || {};
  const badges = [];
  if (f.current_source) badges.push(`流 ${sourceName(f.current_source)}`);
  if (f.wind_source) badges.push(`风 ${sourceName(f.wind_source)}`);
  if (f.stokes_source && f.stokes_source !== "off") badges.push("斯托克斯漂移");
  if (f.river_source && f.river_source !== "static") badges.push("河流");
  $("forcing-badges").textContent = badges.length ? badges.join(" · ") : "—";
  $("report-link").href = `/api/run/${S.runKey}/report`;
  $("report-pdf-link").href = `/api/run/${S.runKey}/report.pdf`;
  $("briefing-link").href = `/api/run/${S.runKey}/briefing`;
  $("plan-link").href = `/api/run/${S.runKey}/plan`;
  $("recovery-link").href = `/api/run/${S.runKey}/recovery`;
  $("trace-link").href = `/api/run/${S.runKey}/decision-trace`;
}

function renderStats() {
  const s = S.manifest.summary || {};
  const set = (id, v) => { $(id).textContent = v == null ? "—" : v; };
  set("st-total", s.total_estimated != null ? Math.round(s.total_estimated) : null);
  set("st-coverage", s.coverage_percent != null ? `${s.coverage_percent.toFixed(1)}%` : null);
  set("st-sorties", s.n_sorties);
  set("st-distance", s.total_distance_km != null ? s.total_distance_km.toFixed(0) : null);
  set("st-obs", s.n_observations);
  set("st-rounds", s.n_rounds);
}

function renderHotspots() {
  const list = $("hotspot-list");
  list.innerHTML = "";
  const hs = S.manifest.hotspots || [];
  if (!hs.length) {
    list.innerHTML = '<div class="wind-row"><span class="wind-time">无热点数据</span></div>';
    return;
  }
  for (const h of hs) {
    const row = document.createElement("div");
    row.className = "hotspot-row";
    row.innerHTML = `
      <span class="hotspot-rank">#${h.rank}</span>
      <span class="hotspot-coord">${fmtLon(h.lon)} ${fmtLat(h.lat)}</span>
      <span class="hotspot-density">${h.density.toFixed(4)}</span>`;
    row.onclick = () => S.map.setView([h.lat, h.lon], Math.max(S.map.getZoom(), 8), { animate: true });
    list.appendChild(row);
  }
}

function renderSorties() {
  const tbody = $("sortie-table").querySelector("tbody");
  tbody.innerHTML = "";
  for (const s of S.manifest.sorties || []) {
    const tr = document.createElement("tr");
    const obs = s.n_observations != null ? s.n_observations : "—";
    tr.innerHTML = `<td>仿真器 ${Number(s.drone_id) + 1}</td>
      <td>${s.distance_km.toFixed(1)}</td>
      <td>${s.duration_h.toFixed(2)}</td>
      <td>${obs}</td>`;
    tbody.appendChild(tr);
  }
}

function renderWind() {
  const list = $("wind-list");
  list.innerHTML = "";
  const ws = S.manifest.wind_windows || [];
  if (!ws.length) {
    list.innerHTML = '<div class="wind-row"><span class="wind-time">无风窗口数据</span></div>';
    return;
  }
  for (const w of ws) {
    const row = document.createElement("div");
    row.className = "wind-row";
    row.innerHTML = `<span class="wind-time">${fmtUTC(w.t_start)} → ${fmtUTC(w.t_end)}</span>
      <span class="wind-max">≤ ${w.max_wind_ms.toFixed(1)} m/s</span>`;
    list.appendChild(row);
  }
}

function renderRecovery() {
  const summary = $("recovery-summary");
  const list = $("recovery-list");
  list.innerHTML = "";
  const rec = S.recovery;
  if (!rec || !(rec.zones || []).length) {
    summary.innerHTML = "这场运行没有拦截建议";
    return;
  }
  const conf = rec.confirmed_mass_fraction;
  summary.innerHTML =
    `已确认质量 <b>${(conf * 100).toFixed(1)}%</b> · 拦截区 <b>${rec.n_zones}</b> · ` +
    `向前看 <b>${(rec.meta && rec.meta.horizon_h) || 0} 小时</b>`;
  for (const z of rec.zones) {
    const row = document.createElement("div");
    row.className = "recovery-row";
    row.innerHTML = `
      <span class="recovery-id">R${z.zone_id}</span>
      <span class="recovery-coord">${fmtLon(z.intercept_lon)} ${fmtLat(z.intercept_lat)}<small>塑料团顺流 ${Number(z.drift_km || 0).toFixed(1)} km 到这里</small></span>
      <span class="recovery-mass">${(z.mass_fraction * 100).toFixed(1)}%</span>`;
    row.onclick = () => {
      S.map.setView([z.lat, z.lon], Math.max(S.map.getZoom(), 8), { animate: true });
      loadEvidenceChain(z.zone_id); // CA5: 逐区证据链穿透
    };
    list.appendChild(row);
  }
}

// ------------------------------------------------------------
// 决策轨迹 (DECISION TRACE): 自适应闭环为何停止 + 逐轮统计
// ------------------------------------------------------------
// 纯函数: 决策轨迹 → 展示模型 (vm 可测; 停止原因标签与
// flotsam.decision-trace/v1 的 termination 枚举一一对应)
function describeDecisionTrace(trace) {
  if (!trace || !Array.isArray(trace.rounds)) return null;
  const labels = {
    converged: "达标收敛 CONVERGED",
    plateau: "平台期停止 PLATEAU",
    max_rounds: "轮数上限 MAX ROUNDS",
  };
  const termination = labels[trace.termination] || trace.termination || "—";
  const rounds = trace.rounds.map((r) => ({
    round: r.round,
    label: `R${r.round}`,
    sorties: r.n_sorties,
    distance: Number(r.distance_km || 0).toFixed(0),
    obs: r.n_observations,
    detected: r.n_detected,
    mass: `${(Number(r.mass_covered || 0) * 100).toFixed(1)}%`,
    status: r.converged ? "收敛" : r.plateau ? "平台期" : "继续",
  }));
  const last = trace.rounds[trace.rounds.length - 1];
  return {
    termination,
    nRounds: trace.rounds.length,
    mode: trace.mode || "simulation",
    finalMass: last ? `${(Number(last.mass_covered || 0) * 100).toFixed(1)}%` : "—",
    rounds,
  };
}

function renderDecisionTrace() {
  const summary = $("trace-summary");
  const list = $("trace-list");
  list.innerHTML = "";
  const d = describeDecisionTrace(S.trace);
  if (!d) {
    summary.innerHTML = "无决策轨迹（旧版运行）";
    return;
  }
  summary.innerHTML =
    `停止原因 <b>${d.termination}</b> · 轮次 <b>${d.nRounds}</b> · ` +
    `末轮已确认质量 <b>${d.finalMass}</b>`;
  for (const r of d.rounds) {
    const row = document.createElement("div");
    row.className = "trace-row";
    row.innerHTML = `
      <span class="trace-id">${r.label}</span>
      <span class="trace-detail">${r.sorties} 架次 · ${r.distance} km · 观测 ${r.obs} · 检出 ${r.detected}</span>
      <span class="trace-mass">${r.mass}</span>
      <span class="trace-status">${r.status}</span>`;
    list.appendChild(row);
  }
}

// ------------------------------------------------------------
// 证据链 (EVIDENCE CHAIN, CA5): 回收区是怎么来的 — 逐区穿透
// 数据源: GET /api/run/{key}/evidence-chain/{zone_id} (entity_graph 逻辑)
// ------------------------------------------------------------
// 纯函数: 证据链载荷 → 展示模型 (vm 可测; 缺位如实标注, 不虚构)
function describeEvidenceChain(chain) {
  if (!chain || !chain.zone || !chain.run) return null;
  const z = chain.zone;
  const run = chain.run;
  const rounds = Array.isArray(chain.rounds) ? chain.rounds : [];
  const conv = rounds.findIndex((r) => r && r.converged);
  let attribution = "未溯源（该运行未开启 --attribute-source）";
  const a = chain.attribution;
  if (a && Array.isArray(a.source_labels)) {
    const parts = a.source_labels.map((lb, i) =>
      `${lb} ${Math.round(Number(a.fractions[i] || 0) * 100)}%`);
    const un = Math.round(Number(a.unattributed || 0) * 100);
    parts.push(`未归因 ${un}%`);
    attribution = parts.join(" · ");
  }
  let sources = "观测源未归档（旧版运行）";
  let sourcesDrone = 0;
  const os = chain.observation_sources;
  if (os && os.total != null) {
    sourcesDrone = Number(os.drone || 0);
    sources = `无人机 ${Number(os.drone || 0)} · 卫星 ${Number(os.satellite || 0)} · 未署名 ${Number(os.unattributed || 0)}`;
  }
  return {
    zoneLabel: `Z${Number(z.zone_id || 0)}`,
    zonePos: `${Number(z.lon).toFixed(2)}E, ${Number(z.lat).toFixed(2)}N`,
    mass: `${(Number(z.mass_fraction || 0) * 100).toFixed(1)}%`,
    conf: Number(z.confidence || 0).toFixed(2),
    region: (run.region && run.region_name) || run.region_name || "—",
    nRounds: rounds.length,
    convergedAt: conv >= 0 ? rounds[conv].round : null,
    rounds: rounds.map((r) => ({
      round: r.round,
      label: `R${r.round}`,
      sorties: r.n_sorties != null ? r.n_sorties : "—",
      obs: r.n_observations != null ? r.n_observations : "—",
      mass: `${(Number(r.mass_covered || 0) * 100).toFixed(1)}%`,
      status: r.converged ? "收敛" : r.plateau ? "平台期" : "继续",
    })),
    attribution,
    sources,
    sourcesDrone,
  };
}

function renderEvidenceChain() {
  const summary = $("evidence-summary");
  const list = $("evidence-list");
  list.innerHTML = "";
  const d = describeEvidenceChain(S.evidenceChain);
  if (!d) {
    summary.innerHTML = "选择一个回收区查看证据链";
    return;
  }
  summary.innerHTML =
    `<b>${d.zoneLabel}</b> @ ${d.zonePos} · 质量 <b>${d.mass}</b> · ` +
    `置信 <b>${d.conf}</b><br>溯源归因: ${d.attribution}<br>证据源: ${d.sources}`;
  for (const r of d.rounds) {
    const row = document.createElement("div");
    row.className = "trace-row";
    row.innerHTML = `
      <span class="trace-id">${r.label}</span>
      <span class="trace-detail">${r.sorties} 架次 · 观测 ${r.obs}</span>
      <span class="trace-mass">${r.mass}</span>
      <span class="trace-status">${r.status}</span>`;
    list.appendChild(row);
  }
}

async function loadEvidenceChain(zoneId) {
  // 拉取指定回收区的证据链 (CA1-CA4 能力的工作台出口)
  try {
    S.evidenceChain = await getJSON(
      `/api/run/${S.runKey}/evidence-chain/${zoneId}`
    );
    renderEvidenceChain();
  } catch (e) {
    S.evidenceChain = null;
    renderEvidenceChain();
    toast(`证据链加载失败: ${e.message}`);
  }
}

// ------------------------------------------------------------
// 嫌疑过路船 (CA6): 溯源锥 × AIS 相交 — BACKTRACK 面板第二出口
// 数据源: POST /api/run/{key}/ais-intersect (ais_intersect 模块, CA2)
// ------------------------------------------------------------
// 纯函数: 相交载荷 → 展示模型 (vm 可测; 排查线索非执法证据的边界固化)
function describeAisIntersection(payload) {
  if (!payload || !payload.verdict) return null;
  const contact = payload.verdict === "contact";
  const fmtT = (t) => {
    if (t == null) return "—";
    const d = new Date(Number(t) * 1000);
    const p = (x) => String(x).padStart(2, "0");
    return `${d.getUTCFullYear()}-${p(d.getUTCMonth() + 1)}-${p(d.getUTCDate())} ${p(d.getUTCHours())}:${p(d.getUTCMinutes())}`;
  };
  return {
    verdictLabel: contact ? "接触 CONTACT" : "无接触 NO CONTACT",
    note: contact
      ? `${payload.n_ships_input} 艘中 ${payload.n_ships} 艘曾出现在溯源锥接触半径内（排查线索，非执法证据）`
      : `${payload.n_ships_input} 艘船均未在溯源锥接触半径内出现`,
    ships: (payload.ships || []).map((s) => ({
      mmsi: String(s.mmsi),
      contacts: s.n_contacts,
      score: Number(s.proximity_score || 0).toFixed(3),
      dist: `${Number(s.min_distance_km).toFixed(2)} km`,
      speed: `${Number(s.mean_speed_ms || 0).toFixed(2)} m/s`,
      first: fmtT(s.first_contact_t),
      last: fmtT(s.last_contact_t),
    })),
  };
}

// ------------------------------------------------------------
// 时间线轮次标注 (CA9): 回放中的证据溯源 — 观测点按轮/源着色
// ------------------------------------------------------------
// 纯函数: drone_id → 轮次/源 CSS 类 (vm 可测).
// 轮次推断契约: adaptive_loop 跨轮 drone_id 全局唯一 —
// round = floor(drone_id / nDrones) + 1; 卫星 (W11, -100) 与
// 未署名 (<0 其余) 不猜轮次.
function obsRoundClass(droneId, nDrones) {
  if (droneId === -100) return "satellite";
  if (droneId < 0 || !(nDrones > 0)) return "unattributed";
  return `r${Math.floor(droneId / nDrones) + 1}`;
}

// 纯函数: sorties → 时间轴轮段 [{round, left, right}] (0-1 归一, vm 可测).
// round 字段 (CA4) 存在时逐轮取 [min t_start, max t_end] 并 clamp 到轴;
// 无 round (旧产物) → 单段 round=null 覆盖全轴 (如实标注"未标轮次").
function timelineRoundSpans(sorties, tMin, tMax) {
  if (!Array.isArray(sorties) || !sorties.length) return [];
  const span = tMax - tMin;
  if (!(span > 0)) return [];
  const byRound = new Map();
  for (const s of sorties) {
    const r = s.round != null ? s.round : null;
    if (!byRound.has(r)) byRound.set(r, [Infinity, -Infinity]);
    const b = byRound.get(r);
    b[0] = Math.min(b[0], s.t_start);
    b[1] = Math.max(b[1], s.t_end);
  }
  const rounds = [...byRound.keys()].sort((a, b) =>
    a == null ? 1 : b == null ? -1 : a - b);
  return rounds.map((r) => {
    const [lo, hi] = byRound.get(r);
    return {
      round: r,
      left: Math.max(0, (lo - tMin) / span),
      right: Math.min(1, (hi - tMin) / span),
    };
  });
}

function renderAisIntersection() {
  const box = $("ais-result");
  const d = describeAisIntersection(S.aisResult);
  if (!d) {
    box.innerHTML = "";
    return;
  }
  let html =
    `<div class="bt-attr-head">嫌疑过路船 SUSPECT TRANSITS · ${d.verdictLabel}</div>` +
    `<div class="ais-note">${d.note}</div>`;
  if (d.ships.length) {
    html += `<div class="bt-attr-head">MMSI · 触点 · 最近 · 航速 · 奉献度</div>`;
    for (const s of d.ships) {
      html += `<div class="bt-attr-row">
        <span class="bt-attr-label">${s.mmsi}</span>
        <span class="bt-attr-pct">${s.contacts} 触</span>
        <span class="bt-attr-label">${s.dist}</span>
        <span class="bt-attr-label">${s.speed}</span>
        <span class="bt-attr-pct">${s.score}</span>
      </div>`;
    }
    const s0 = d.ships[0];
    html += `<div class="ais-note">首触 ${s0.first} · 末触 ${s0.last} (UTC)</div>`;
  }
  box.innerHTML = html;
}

async function runAisIntersect() {
  // BACKTRACK 点选的观测点 → 溯源锥 → 与用户提供的 AIS 相交
  if (!S.runKey || !S.btPoints.length) return;
  let ais = [];
  const raw = $("ais-input").value.trim();
  if (raw) {
    try {
      ais = JSON.parse(raw);
    } catch (e) {
      toast(`AIS JSON 不合法: ${e.message}`);
      return;
    }
  }
  const duration_h = Number($("bt-duration").value) || 48;
  $("ais-run").disabled = true;
  try {
    const r = await fetch(`/api/run/${S.runKey}/ais-intersect`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ points: S.btPoints, duration_h, ais }),
    });
    if (!r.ok) {
      const err = await r.json().catch(() => ({}));
      toast(`AIS 相交失败: ${(err && err.detail) || "HTTP " + r.status}`);
      return;
    }
    S.aisResult = await r.json();
    renderAisIntersection();
  } catch (e) {
    toast(`AIS 相交失败: ${e.message}`);
  } finally {
    $("ais-run").disabled = !S.runKey;
  }
}

// ------------------------------------------------------------
// 季节归趋 (SEASONAL FATE, G5): 季节化长期搁浅风险 (Wave G 产品)
// ------------------------------------------------------------
const SEASON_LABELS = {
  winter: "冬 WINTER",
  spring: "春 SPRING",
  summer: "夏 SUMMER",
  autumn: "秋 AUTUMN",
};

/**
 * 把 /api/run/{key}/seasonal-fate 载荷整理成面板渲染数据.
 * 纯函数, vm 可测. 载荷缺失/非法 → null (面板显示占位).
 */
function describeSeasonalFate(sf) {
  if (!sf || !sf.season_beached || !sf.beaching_flux) return null;
  const seasons = [];
  for (const key of ["winter", "spring", "summer", "autumn"]) {
    const v = sf.season_beached[key];
    if (v == null) continue;
    seasons.push({
      key,
      label: SEASON_LABELS[key] || key,
      pct: `${(v * 100).toFixed(1)}%`,
      bar: Math.max(0, Math.min(100, v * 100)),
    });
  }
  const flux = sf.beaching_flux;
  const fluxRows = [];
  for (const [seg, annual] of Object.entries(flux.annual || {})) {
    fluxRows.push({
      seg,
      annual: Number(annual).toFixed(0),
      peak: flux.peak_season
        ? (SEASON_LABELS[flux.peak_season[seg]] || flux.peak_season[seg] || "—")
        : "—",
    });
  }
  return {
    seasons,
    annual: `${(Number(sf.annual_beached || 0) * 100).toFixed(1)}%`,
    seasonality: Number(sf.seasonality_index || 0).toFixed(2),
    peakMonth: sf.peak_month != null ? `${sf.peak_month} 月` : "—",
    fluxRows,
    conserved: flux.conserved === true,
    totalBeached: flux.total_beached != null ? flux.total_beached : 0,
    note: (sf.meta && sf.meta.honest_boundary) || "",
  };
}

async function runSeasonalFate() {
  if (!S.runKey) return;
  const btn = $("sf-run");
  const status = $("sf-status");
  btn.disabled = true;
  status.textContent = "季节归趋计算中（按需 ~1s）…";
  try {
    const j = await getJSON(`/api/run/${S.runKey}/seasonal-fate`);
    renderSeasonalFate(j);
    status.textContent = "";
  } catch (e) {
    status.textContent = `不可用: ${e.message}`;
  } finally {
    btn.disabled = false;
  }
}

function renderSeasonalFate(j) {
  const body = $("sf-body");
  const d = describeSeasonalFate(j);
  if (!d) {
    body.innerHTML = "无季节归趋数据";
    return;
  }
  let html = `<div class="bt-attr-head">季节搁浅份额 BEACHED FRACTION BY SEASON</div>`;
  for (const s of d.seasons) {
    html += `<div class="bt-attr-row">
      <span class="bt-attr-label">${s.label}</span>
      <span class="bt-attr-bar"><span class="bt-attr-fill" style="width:${s.bar.toFixed(1)}%"></span></span>
      <span class="bt-attr-pct">${s.pct}</span>
    </div>`;
  }
  html += `<div class="sf-summary">年度均值 <b>${d.annual}</b> · 季节性指数 <b>${d.seasonality}</b> · 峰值 <b>${d.peakMonth}</b></div>`;
  html += `<div class="bt-attr-head">岸段年度搁浅通量 COASTAL FLUX (粒/年)</div>`;
  for (const r of d.fluxRows) {
    html += `<div class="bt-attr-row">
      <span class="bt-attr-label">${r.seg === "north" ? "北段 NORTH" : "南段 SOUTH"}</span>
      <span class="bt-attr-pct">${r.annual}</span>
      <span class="bt-attr-label">峰值 ${r.peak}</span>
    </div>`;
  }
  html += `<div class="sf-conserved">总搁浅 ${d.totalBeached} 粒 · 守恒 ${d.conserved ? "是" : "否"}</div>`;
  if (d.note) html += `<div class="sf-note">诚实边界: ${d.note}</div>`;
  body.innerHTML = html;
}

// ------------------------------------------------------------
// 多年归趋气候态 (MULTIYEAR FATE, K2): 年际变率 × 多年平均 (Wave J 产品)
// ------------------------------------------------------------
/**
 * 把 /api/run/{key}/multiyear-fate 载荷整理成面板渲染数据.
 * 纯函数, vm 可测. 载荷缺失/非法 → null (面板显示占位).
 */
function describeMultiyearFate(my) {
  if (!my || !my.annual_values || my.climatology_mean == null) return null;
  const years = Object.keys(my.annual_values)
    .map(Number)
    .sort((a, b) => a - b);
  const rows = years.map((y) => {
    const v = Number(my.annual_values[String(y)] || 0);
    return {
      year: y,
      pct: `${(v * 100).toFixed(1)}%`,
      bar: Math.max(0, Math.min(100, v * 100)),
    };
  });
  const q = my.quantiles || {};
  const qKeys = Object.keys(q).sort();
  const interval = Array.isArray(my.interval) && my.interval.length === 2
    ? `${(my.interval[0] * 100).toFixed(1)}%–${(my.interval[1] * 100).toFixed(1)}%`
    : "—";
  const ext = my.extreme_years || {};
  return {
    nYears: my.n_years != null ? my.n_years : years.length,
    mean: `${(Number(my.climatology_mean || 0) * 100).toFixed(1)}%`,
    sem: `±${(Number(my.sem || 0) * 100).toFixed(1)}%`,
    cv: Number(my.interannual_cv || 0).toFixed(2),
    interval,
    quantileRows: qKeys.map((k) => ({ q: `q${k}`, pct: `${(q[k] * 100).toFixed(1)}%` })),
    rows,
    extremeMax: ext.max != null ? String(ext.max) : "—",
    extremeMin: ext.min != null ? String(ext.min) : "—",
    note: (my.meta && my.meta.honest_boundary) || "",
  };
}

async function runMultiyearFate() {
  if (!S.runKey) return;
  const btn = $("my-run");
  const status = $("my-status");
  btn.disabled = true;
  status.textContent = "多年归趋计算中（按需 ~数秒）…";
  try {
    const j = await getJSON(`/api/run/${S.runKey}/multiyear-fate`);
    renderMultiyearFate(j);
    status.textContent = "";
  } catch (e) {
    status.textContent = `不可用: ${e.message}`;
  } finally {
    btn.disabled = false;
  }
}

function renderMultiyearFate(j) {
  const body = $("my-body");
  const d = describeMultiyearFate(j);
  if (!d) {
    body.innerHTML = "无多年归趋数据";
    return;
  }
  let html = `<div class="bt-attr-head">逐年搁浅份额 ANNUAL BEACHED BY YEAR</div>`;
  for (const r of d.rows) {
    html += `<div class="bt-attr-row">
      <span class="bt-attr-label">${r.year}</span>
      <span class="bt-attr-bar"><span class="bt-attr-fill" style="width:${r.bar.toFixed(1)}%"></span></span>
      <span class="bt-attr-pct">${r.pct}</span>
    </div>`;
  }
  html += `<div class="sf-summary">${d.nYears} 年气候态 <b>${d.mean}</b> ${d.sem} · 年际 CV <b>${d.cv}</b> · 区间 <b>${d.interval}</b></div>`;
  html += `<div class="bt-attr-head">年际分位 QUANTILES</div>`;
  for (const q of d.quantileRows) {
    html += `<div class="bt-attr-row">
      <span class="bt-attr-label">${q.q}</span>
      <span class="bt-attr-pct">${q.pct}</span>
    </div>`;
  }
  html += `<div class="sf-conserved">极端年: 最多 ${d.extremeMax} · 最少 ${d.extremeMin}</div>`;
  if (d.note) html += `<div class="sf-note">诚实边界: ${d.note}</div>`;
  body.innerHTML = html;
}

// ------------------------------------------------------------
// 多年集合方差分解 (MULTIYEAR ENSEMBLE, O1): 年际 vs 参数不确定性 (Wave N 产品)
// ------------------------------------------------------------
const DOMINANT_LABELS = {
  interannual: "年际主导 INTERANNUAL",
  parameter: "参数主导 PARAMETER",
  none: "无显著不确定性 NONE",
};

/**
 * 把 /api/run/{key}/multiyear-ensemble 载荷整理成面板渲染数据.
 * 纯函数, vm 可测. 载荷缺失/非法 → null (面板显示占位).
 */
function describeMultiyearEnsemble(e) {
  if (!e || !e.annual_median || e.variance_ratio == null) return null;
  const years = Object.keys(e.annual_median)
    .map(Number)
    .sort((a, b) => a - b);
  const rows = years.map((y) => {
    const v = Number(e.annual_median[String(y)] || 0);
    const q = (e.annual_q && e.annual_q[String(y)]) || {};
    const lo = q["0.25"] != null ? (q["0.25"] * 100).toFixed(1) : "—";
    const hi = q["0.75"] != null ? (q["0.75"] * 100).toFixed(1) : "—";
    return {
      year: y,
      pct: `${(v * 100).toFixed(1)}%`,
      bar: Math.max(0, Math.min(100, v * 100)),
      iqr: `${lo}%–${hi}%`,
    };
  });
  const ratio = Number(e.variance_ratio || 0);
  return {
    nYears: e.n_years != null ? e.n_years : years.length,
    nMembers: e.n_members != null ? e.n_members : 0,
    ratioPct: `${(ratio * 100).toFixed(0)}%`,
    ratioBar: Math.max(0, Math.min(100, ratio * 100)),
    dominant: DOMINANT_LABELS[e.dominant_source] || e.dominant_source || "—",
    interannualVar: Number(e.interannual_var || 0).toFixed(4),
    paramVar: Number(e.param_var || 0).toFixed(4),
    rows,
    note: (e.meta && e.meta.honest_boundary) || "",
  };
}

async function runMultiyearEnsemble() {
  if (!S.runKey) return;
  const btn = $("me-run");
  const status = $("me-status");
  btn.disabled = true;
  status.textContent = "多年集合计算中（成员×年×月，按需 ~数秒）…";
  try {
    const j = await getJSON(`/api/run/${S.runKey}/multiyear-ensemble`);
    renderMultiyearEnsemble(j);
    status.textContent = "";
  } catch (err) {
    status.textContent = `不可用: ${err.message}`;
  } finally {
    btn.disabled = false;
  }
}

function renderMultiyearEnsemble(j) {
  const body = $("me-body");
  const d = describeMultiyearEnsemble(j);
  if (!d) {
    body.innerHTML = "无多年集合数据";
    return;
  }
  let html = `<div class="bt-attr-head">方差分解 VARIANCE DECOMPOSITION</div>`;
  html += `<div class="bt-attr-row">
    <span class="bt-attr-label">年际占比</span>
    <span class="bt-attr-bar"><span class="bt-attr-fill" style="width:${d.ratioBar.toFixed(1)}%"></span></span>
    <span class="bt-attr-pct">${d.ratioPct}</span>
  </div>`;
  html += `<div class="sf-summary">${d.nYears} 年 × ${d.nMembers} 成员 · 主导来源 <b>${d.dominant}</b> · 年际方差 ${d.interannualVar} / 参数方差 ${d.paramVar}</div>`;
  html += `<div class="bt-attr-head">逐年成员中位 + 参数区间 ANNUAL MEDIAN (IQR)</div>`;
  for (const r of d.rows) {
    html += `<div class="bt-attr-row">
      <span class="bt-attr-label">${r.year}</span>
      <span class="bt-attr-bar"><span class="bt-attr-fill" style="width:${r.bar.toFixed(1)}%"></span></span>
      <span class="bt-attr-pct">${r.pct} (${r.iqr})</span>
    </div>`;
  }
  if (d.note) html += `<div class="sf-note">诚实边界: ${d.note}</div>`;
  body.innerHTML = html;
}

// ------------------------------------------------------------
// 年代际趋势情景 (TREND FATE, Q1): 归趋随年代的漂移 (Wave P 产品)
// ------------------------------------------------------------
const TREND_LABELS = {
  worsening: "恶化 WORSENING",
  improving: "缓解 IMPROVING",
  flat: "平稳 FLAT",
};

/**
 * 把 /api/run/{key}/trend-fate 载荷整理成面板渲染数据.
 * 纯函数, vm 可测. 载荷缺失/非法 → null (面板显示占位).
 */
function describeTrendFate(t) {
  if (!t || !t.annual_beached_by_year || t.trend_slope == null) return null;
  const years = Object.keys(t.annual_beached_by_year)
    .map(Number)
    .sort((a, b) => a - b);
  const rows = years.map((y) => {
    const v = Number(t.annual_beached_by_year[String(y)] || 0);
    return {
      year: y,
      pct: `${(v * 100).toFixed(1)}%`,
      bar: Math.max(0, Math.min(100, v * 100)),
    };
  });
  const slope = Number(t.trend_slope || 0);
  return {
    nYears: t.n_years != null ? t.n_years : years.length,
    slopePctPerYr: `${(slope * 100).toFixed(2)}%/年`,
    direction: TREND_LABELS[t.trend_direction] || t.trend_direction || "—",
    cv: Number(t.interannual_cv || 0).toFixed(2),
    rows,
    note: (t.meta && t.meta.honest_boundary) || "",
  };
}

async function runTrendFate() {
  if (!S.runKey) return;
  const btn = $("tf-run");
  const status = $("tf-status");
  btn.disabled = true;
  status.textContent = "趋势情景计算中（按需 ~数秒）…";
  try {
    const j = await getJSON(`/api/run/${S.runKey}/trend-fate`);
    renderTrendFate(j);
    status.textContent = "";
  } catch (err) {
    status.textContent = `不可用: ${err.message}`;
  } finally {
    btn.disabled = false;
  }
}

function renderTrendFate(j) {
  const body = $("tf-body");
  const d = describeTrendFate(j);
  if (!d) {
    body.innerHTML = "无趋势情景数据";
    return;
  }
  let html = `<div class="bt-attr-head">逐年搁浅份额 ANNUAL BEACHED (TREND)</div>`;
  for (const r of d.rows) {
    html += `<div class="bt-attr-row">
      <span class="bt-attr-label">${r.year}</span>
      <span class="bt-attr-bar"><span class="bt-attr-fill" style="width:${r.bar.toFixed(1)}%"></span></span>
      <span class="bt-attr-pct">${r.pct}</span>
    </div>`;
  }
  html += `<div class="sf-summary">${d.nYears} 年趋势 <b>${d.slopePctPerYr}</b> · 方向 <b>${d.direction}</b> · 年际 CV ${d.cv}</div>`;
  if (d.note) html += `<div class="sf-note">诚实边界: ${d.note}</div>`;
  body.innerHTML = html;
}

// ------------------------------------------------------------
// 趋势斜率图 (TREND SLOPE MAP, S1): 逐格热点漂移 (Wave R 产品)
// ------------------------------------------------------------
/**
 * 把 /api/run/{key}/trend-slope-map 载荷整理成面板渲染数据.
 * 纯函数, vm 可测. 载荷缺失/非法 → null (面板显示占位).
 */
function describeTrendSlopeMap(s) {
  if (!s || s.n_worsening == null || s.n_improving == null) return null;
  const worst = s.worst_cell;
  return {
    nWorsening: s.n_worsening,
    nImproving: s.n_improving,
    worstCell: worst
      ? `(${worst.lon.toFixed(2)}, ${worst.lat.toFixed(2)}) ` +
        `${worst.slope.toFixed(2)} 粒/年²`
      : "—",
    maxSlope: Number(s.max_slope || 0).toFixed(2),
    minSlope: Number(s.min_slope || 0).toFixed(2),
    meanNonzero: Number(s.mean_nonzero_slope || 0).toFixed(2),
    conserved: s.conserved === true,
    note: (s.meta && s.meta.honest_boundary) || "",
  };
}

async function runTrendSlopeMap() {
  if (!S.runKey) return;
  const btn = $("ts-run");
  const status = $("ts-status");
  btn.disabled = true;
  status.textContent = "趋势斜率图计算中（按需 ~数秒）…";
  try {
    const j = await getJSON(`/api/run/${S.runKey}/trend-slope-map`);
    renderTrendSlopeMap(j);
    status.textContent = "";
  } catch (err) {
    status.textContent = `不可用: ${err.message}`;
  } finally {
    btn.disabled = false;
  }
}

function renderTrendSlopeMap(j) {
  const body = $("ts-body");
  const d = describeTrendSlopeMap(j);
  if (!d) {
    body.innerHTML = "无趋势斜率图数据";
    return;
  }
  let html = `<div class="bt-attr-head">逐格趋势 TREND SLOPE MAP</div>`;
  html += `<div class="bt-attr-row">
    <span class="bt-attr-label">恶化格</span>
    <span class="bt-attr-pct">${d.nWorsening}</span>
    <span class="bt-attr-label">缓解格</span>
    <span class="bt-attr-pct">${d.nImproving}</span>
  </div>`;
  html += `<div class="bt-attr-row">
    <span class="bt-attr-label">最恶化格</span>
    <span class="bt-attr-pct">${d.worstCell}</span>
  </div>`;
  html += `<div class="sf-summary">最大斜率 <b>${d.maxSlope}</b> · 最小 <b>${d.minSlope}</b> · 非零均值 ${d.meanNonzero} (粒/年²) · 守恒 ${d.conserved ? "是" : "否"}</div>`;
  if (d.note) html += `<div class="sf-note">诚实边界: ${d.note}</div>`;
  body.innerHTML = html;
}

// ------------------------------------------------------------
// 趋势岸段通量斜率 (TREND FLUX SLOPE, U1): 哪段岸恶化最快 (Wave T 产品)
// ------------------------------------------------------------
/**
 * 把 /api/run/{key}/trend-flux-slope 载荷整理成面板渲染数据.
 * 纯函数, vm 可测. 载荷缺失/非法 → null (面板显示占位).
 */
function describeTrendFluxSlope(f) {
  if (!f || !f.slope) return null;
  const segs = Object.keys(f.slope).sort();
  const rows = segs.map((seg) => ({
    seg,
    label: seg === "north" ? "北段 NORTH" : seg === "south" ? "南段 SOUTH" : seg,
    slope: Number(f.slope[seg] || 0).toFixed(2),
    worst: f.worst_segment === seg,
  }));
  return {
    rows,
    worstSegment: f.worst_segment != null ? String(f.worst_segment) : "—",
    conserved: f.conserved === true,
    note: (f.meta && f.meta.honest_boundary) || "",
  };
}

async function runTrendFluxSlope() {
  if (!S.runKey) return;
  const btn = $("tfs-run");
  const status = $("tfs-status");
  btn.disabled = true;
  status.textContent = "趋势岸段通量计算中（按需 ~数秒）…";
  try {
    const j = await getJSON(`/api/run/${S.runKey}/trend-flux-slope`);
    renderTrendFluxSlope(j);
    status.textContent = "";
  } catch (err) {
    status.textContent = `不可用: ${err.message}`;
  } finally {
    btn.disabled = false;
  }
}

function renderTrendFluxSlope(j) {
  const body = $("tfs-body");
  const d = describeTrendFluxSlope(j);
  if (!d) {
    body.innerHTML = "无趋势岸段通量数据";
    return;
  }
  let html = `<div class="bt-attr-head">岸段通量趋势斜率 FLUX SLOPE (粒/年²)</div>`;
  for (const r of d.rows) {
    html += `<div class="bt-attr-row">
      <span class="bt-attr-label">${r.label}${r.worst ? " ⚠" : ""}</span>
      <span class="bt-attr-pct">${r.slope}</span>
    </div>`;
  }
  html += `<div class="sf-summary">最恶化段 <b>${d.worstSegment}</b> · 守恒 ${d.conserved ? "是" : "否"}</div>`;
  if (d.note) html += `<div class="sf-note">诚实边界: ${d.note}</div>`;
  body.innerHTML = html;
}

// ------------------------------------------------------------
// 趋势跨盆地输运斜率 (TREND BASIN SLOPE, V2): 哪条输运路径增强最快 (Wave V 产品)
// ------------------------------------------------------------
/**
 * 把 /api/run/{key}/trend-basin-slope 载荷整理成面板渲染数据.
 * 纯函数, vm 可测. 载荷缺失/非法 → null (面板显示占位).
 */
function describeTrendBasinSlope(f) {
  if (!f || !f.slope) return null;
  const pairs = Object.keys(f.slope).sort(
    (a, b) => Number(f.slope[b] || 0) - Number(f.slope[a] || 0));
  const rows = pairs.map((pair) => {
    const s = Number(f.slope[pair] || 0);
    return {
      pair,
      slope: s.toFixed(4),
      worst: f.worst_pair === pair,
      tag: s > 1e-12 ? "↑增强" : s < -1e-12 ? "↓减弱" : "·平",
    };
  });
  const shifts = Object.keys(f.dominant_dest_shift || {}).sort().map((o) => {
    const sh = f.dominant_dest_shift[o] || {};
    return {
      origin: o,
      from: sh.first_year_dest != null ? String(sh.first_year_dest) : "—",
      to: sh.last_year_dest != null ? String(sh.last_year_dest) : "—",
      shifted: sh.shifted === true,
    };
  });
  return {
    rows,
    worstPair: f.worst_pair != null ? String(f.worst_pair) : "—",
    nStrengthening: Array.isArray(f.strengthening_pairs)
      ? f.strengthening_pairs.length : 0,
    nWeakening: Array.isArray(f.weakening_pairs)
      ? f.weakening_pairs.length : 0,
    shifts,
    conserved: f.conserved === true,
    note: (f.meta && f.meta.honest_boundary) || "",
  };
}

async function runTrendBasinSlope() {
  if (!S.runKey) return;
  const btn = $("tbs-run");
  const status = $("tbs-status");
  btn.disabled = true;
  status.textContent = "趋势跨盆地输运计算中（按需 ~数秒）…";
  try {
    const j = await getJSON(`/api/run/${S.runKey}/trend-basin-slope`);
    renderTrendBasinSlope(j);
    status.textContent = "";
  } catch (err) {
    status.textContent = `不可用: ${err.message}`;
  } finally {
    btn.disabled = false;
  }
}

function renderTrendBasinSlope(j) {
  const body = $("tbs-body");
  const d = describeTrendBasinSlope(j);
  if (!d) {
    body.innerHTML = "无趋势跨盆地输运数据";
    return;
  }
  let html = `<div class="bt-attr-head">跨盆地输运份额趋势斜率 (份额/年)</div>`;
  for (const r of d.rows) {
    html += `<div class="bt-attr-row">
      <span class="bt-attr-label">${r.pair}${r.worst ? " ⚠" : ""} ${r.tag}</span>
      <span class="bt-attr-pct">${r.slope}</span>
    </div>`;
  }
  html += `<div class="sf-summary">增强 ${d.nStrengthening} 对 · 减弱 ${d.nWeakening} 对 · 最强增强 <b>${d.worstPair}</b> · 守恒 ${d.conserved ? "是" : "否"}</div>`;
  if (d.shifts.length) {
    html += `<div class="bt-attr-head">主导去向翻转（首年 → 末年）</div>`;
    for (const sh of d.shifts) {
      html += `<div class="bt-attr-row">
        <span class="bt-attr-label">${sh.origin}${sh.shifted ? " ⚠" : ""}</span>
        <span class="bt-attr-pct">${sh.from} → ${sh.to}</span>
      </div>`;
    }
  }
  if (d.note) html += `<div class="sf-note">诚实边界: ${d.note}</div>`;
  body.innerHTML = html;
}

// ------------------------------------------------------------
// 重现期风险 (RETURN PERIOD RISK, X2): T 年一遇搁浅水平 (Wave X 产品)
// ------------------------------------------------------------
/**
 * 把 /api/run/{key}/return-period-risk 载荷整理成面板渲染数据.
 * 纯函数, vm 可测. 载荷缺失/非法 → null (面板显示占位).
 */
function describeReturnPeriodRisk(f) {
  if (!f || !f.return_levels) return null;
  const ts = Object.keys(f.return_levels).sort(
    (a, b) => Number(a) - Number(b));
  const rows = ts.map((t) => {
    const lvl = Number(f.return_levels[t] || 0);
    const extrap = !!(f.extrapolated && f.extrapolated[t]);
    return {
      t,
      label: `${t} 年一遇`,
      level: (lvl * 100).toFixed(1),
      extrap,
      tag: extrap ? "外推" : "样本内",
    };
  });
  const years = Object.keys(f.exceedance_prob_by_year || {}).sort(
    (a, b) => Number(a) - Number(b));
  const exceed = years.map((y) => ({
    year: y,
    prob: Number(f.exceedance_prob_by_year[y] || 0).toFixed(2),
    worst: Number(y) === Number(f.worst_year),
  }));
  return {
    rows,
    exceed,
    observedMax: f.observed_max != null
      ? (Number(f.observed_max) * 100).toFixed(1) : "—",
    worstYear: f.worst_year != null ? String(f.worst_year) : "—",
    nYears: Number(f.n_years || 0),
    note: (f.meta && f.meta.honest_boundary) || "",
  };
}

async function runReturnPeriodRisk() {
  if (!S.runKey) return;
  const btn = $("rpr-run");
  const status = $("rpr-status");
  btn.disabled = true;
  status.textContent = "重现期风险计算中（按需 ~数秒）…";
  try {
    const j = await getJSON(`/api/run/${S.runKey}/return-period-risk`);
    renderReturnPeriodRisk(j);
    status.textContent = "";
  } catch (err) {
    status.textContent = `不可用: ${err.message}`;
  } finally {
    btn.disabled = false;
  }
}

function renderReturnPeriodRisk(j) {
  const body = $("rpr-body");
  const d = describeReturnPeriodRisk(j);
  if (!d) {
    body.innerHTML = "无重现期风险数据";
    return;
  }
  let html = `<div class="bt-attr-head">重现期搁浅水平 RETURN LEVEL (% 份额)</div>`;
  for (const r of d.rows) {
    html += `<div class="bt-attr-row">
      <span class="bt-attr-label">${r.label}${r.extrap ? " ⚠" : ""} ${r.tag}</span>
      <span class="bt-attr-pct">${r.level}%</span>
    </div>`;
  }
  html += `<div class="sf-summary">观测最大 <b>${d.observedMax}%</b>（${d.worstYear} 年）· 样本 ${d.nYears} 年</div>`;
  if (d.exceed.length) {
    html += `<div class="bt-attr-head">逐年超越概率（Weibull 绘图位置）</div>`;
    for (const e of d.exceed) {
      html += `<div class="bt-attr-row">
        <span class="bt-attr-label">${e.year}${e.worst ? " ⚠" : ""}</span>
        <span class="bt-attr-pct">${e.prob}</span>
      </div>`;
    }
  }
  if (d.note) html += `<div class="sf-note">诚实边界: ${d.note}</div>`;
  body.innerHTML = html;
}

// ------------------------------------------------------------
// 输运路径熵 (TRANSPORT ENTROPY, Y2): 去向分散度·可预测性 (Wave Y 产品)
// ------------------------------------------------------------
/**
 * 把 /api/run/{key}/transport-entropy 载荷整理成面板渲染数据.
 * 纯函数, vm 可测. 载荷缺失/非法 → null (面板显示占位).
 */
function describeTransportEntropy(f) {
  if (!f || !f.entropy_by_origin) return null;
  const origins = Object.keys(f.entropy_by_origin).sort(
    (a, b) => Number(f.entropy_by_origin[a] || 0)
      - Number(f.entropy_by_origin[b] || 0));
  const rows = origins.map((o) => {
    const h = Number(f.entropy_by_origin[o] || 0);
    const norm = Number((f.normalized_by_origin || {})[o] || 0);
    return {
      origin: o,
      entropy: h.toFixed(3),
      normalized: norm.toFixed(2),
      most: f.most_predictable_origin === o,
      least: f.least_predictable_origin === o,
      tag: f.most_predictable_origin === o ? "最可预测"
        : f.least_predictable_origin === o ? "最弥散" : "",
    };
  });
  return {
    rows,
    mostPredictable: f.most_predictable_origin != null
      ? String(f.most_predictable_origin) : "—",
    leastPredictable: f.least_predictable_origin != null
      ? String(f.least_predictable_origin) : "—",
    base: Number((f.meta && f.meta.base) || 2),
    note: (f.meta && f.meta.honest_boundary) || "",
  };
}

async function runTransportEntropy() {
  if (!S.runKey) return;
  const btn = $("te-run");
  const status = $("te-status");
  btn.disabled = true;
  status.textContent = "输运路径熵计算中（按需 ~数秒）…";
  try {
    const j = await getJSON(`/api/run/${S.runKey}/transport-entropy`);
    renderTransportEntropy(j);
    status.textContent = "";
  } catch (err) {
    status.textContent = `不可用: ${err.message}`;
  } finally {
    btn.disabled = false;
  }
}

function renderTransportEntropy(j) {
  const body = $("te-body");
  const d = describeTransportEntropy(j);
  if (!d) {
    body.innerHTML = "无输运路径熵数据";
    return;
  }
  let html = `<div class="bt-attr-head">去向分散度 PATH ENTROPY (log${d.base}, bit)</div>`;
  for (const r of d.rows) {
    html += `<div class="bt-attr-row">
      <span class="bt-attr-label">${r.origin}${r.most ? " ⚑" : ""}${r.least ? " ⚠" : ""} ${r.tag}</span>
      <span class="bt-attr-pct">${r.entropy} (归一 ${r.normalized})</span>
    </div>`;
  }
  html += `<div class="sf-summary">最可预测 <b>${d.mostPredictable}</b> · 最弥散 <b>${d.leastPredictable}</b></div>`;
  if (d.note) html += `<div class="sf-note">诚实边界: ${d.note}</div>`;
  body.innerHTML = html;
}

// ------------------------------------------------------------
// 年际熵变率 (ENTROPY TREND, Z2): 可预测性逐年漂移 (Wave Z 产品)
// ------------------------------------------------------------
/**
 * 把 /api/run/{key}/entropy-trend 载荷整理成面板渲染数据.
 * 纯函数, vm 可测. 载荷缺失/非法 → null (面板显示占位).
 */
function describeEntropyTrend(f) {
  if (!f || !f.entropy_slope) return null;
  const origins = Object.keys(f.entropy_slope).sort(
    (a, b) => Number(f.entropy_slope[b] || 0)
      - Number(f.entropy_slope[a] || 0));
  const rows = origins.map((o) => {
    const s = Number(f.entropy_slope[o] || 0);
    return {
      origin: o,
      slope: s.toFixed(4),
      most: f.most_dispersing_origin === o,
      tag: s > 1e-12 ? "↑趋弥散" : s < -1e-12 ? "↓趋集中" : "·稳定",
    };
  });
  const years = Object.keys(f.entropy_by_year || {}).sort(
    (a, b) => Number(a) - Number(b));
  return {
    rows,
    years,
    mostDispersing: f.most_dispersing_origin != null
      ? String(f.most_dispersing_origin) : "—",
    conserved: f.conserved === true,
    base: Number((f.meta && f.meta.base) || 2),
    note: (f.meta && f.meta.honest_boundary) || "",
  };
}

async function runEntropyTrend() {
  if (!S.runKey) return;
  const btn = $("et-run");
  const status = $("et-status");
  btn.disabled = true;
  status.textContent = "年际熵变率计算中（按需 ~数秒）…";
  try {
    const j = await getJSON(`/api/run/${S.runKey}/entropy-trend`);
    renderEntropyTrend(j);
    status.textContent = "";
  } catch (err) {
    status.textContent = `不可用: ${err.message}`;
  } finally {
    btn.disabled = false;
  }
}

function renderEntropyTrend(j) {
  const body = $("et-body");
  const d = describeEntropyTrend(j);
  if (!d) {
    body.innerHTML = "无年际熵变率数据";
    return;
  }
  let html = `<div class="bt-attr-head">可预测性漂移 ENTROPY SLOPE (bit/年)</div>`;
  for (const r of d.rows) {
    html += `<div class="bt-attr-row">
      <span class="bt-attr-label">${r.origin}${r.most ? " ⚠" : ""} ${r.tag}</span>
      <span class="bt-attr-pct">${r.slope}</span>
    </div>`;
  }
  html += `<div class="sf-summary">最趋弥散 <b>${d.mostDispersing}</b> · ${d.years.length} 年 · 守恒 ${d.conserved ? "是" : "否"}</div>`;
  if (d.note) html += `<div class="sf-note">诚实边界: ${d.note}</div>`;
  body.innerHTML = html;
}

// ------------------------------------------------------------
// 预测演化 (FORECAST EVOLUTION): 概率场随时间扩散的帧序列
// ------------------------------------------------------------
function renderEvolutionControls() {
  const toggle = $("evo-toggle");
  const slider = $("evo-slider");
  const readout = $("evo-readout");
  const playBtn = $("evo-play");
  const evo = S.evolution;
  const nFrames = evo && evo.prob ? evo.prob.length : 0;
  if (!nFrames) {
    stopEvoPlayback();
    toggle.checked = false;
    toggle.disabled = true;
    slider.disabled = true;
    slider.max = 0;
    playBtn.disabled = true;
    readout.textContent = "无演化数据";
    const human = $("evo-human");
    if (human) human.textContent = "没有预报";
    return;
  }
  toggle.checked = !!S.evoEnabled;
  toggle.disabled = false;
  slider.max = nFrames - 1;
  slider.value = S.evoFrame;
  slider.disabled = !S.evoEnabled;
  playBtn.disabled = nFrames < 2;
  updateEvoReadout();
}

function updateEvoReadout() {
  const evo = S.evolution;
  if (!evo || !evo.prob || !evo.prob.length) return;
  const times = evo.time_h || [];
  if (S.evoPlaying && times.length) {
    // 播放中: 显示插值时刻 (帧间线性)
    const n = evo.prob.length;
    const pos = ((S.evoPos % n) + n) % n;
    const f0 = Math.floor(pos) % n;
    const frac = pos - Math.floor(pos);
    const t0 = times[f0], t1 = times[(f0 + 1) % n];
    const t = t0 + (t1 - t0) * frac;
    $("evo-readout").textContent = `t+${t.toFixed(0)}h`;
    setForecastClock(t);
  } else {
    const f = Math.min(S.evoFrame, evo.prob.length - 1);
    const t = times[f];
    $("evo-readout").textContent = t != null ? `t+${t.toFixed(0)}h` : `帧 ${f + 1}/${evo.prob.length}`;
    setForecastClock(t);
  }
  placeDriftNow();
}

function driftLatLngAt(pos) {
  const pts = S.driftPts;
  if (!pts || !pts.length || !Number.isFinite(pos)) return null;
  const first = pts[0];
  const last = pts[pts.length - 1];
  if (pos <= first.frame) return [first.lat, first.lon];
  if (pos >= last.frame) return [last.lat, last.lon];
  for (let i = 0; i < pts.length - 1; i++) {
    const a = pts[i];
    const b = pts[i + 1];
    if (a.frame <= pos && pos <= b.frame) {
      const span = b.frame - a.frame || 1;
      const f = (pos - a.frame) / span;
      return [a.lat + (b.lat - a.lat) * f, a.lon + (b.lon - a.lon) * f];
    }
  }
  return [last.lat, last.lon];
}

function placeDriftNow() {
  if (!S.driftNow) return;
  const pos = S.evoPlaying ? S.evoPos : S.evoFrame;
  const ll = driftLatLngAt(pos);
  if (ll) S.driftNow.setLatLng(ll);
}

function renderDriftPath() {
  if (S.driftLayer && S.map) {
    S.map.removeLayer(S.driftLayer);
  }
  S.driftLayer = null;
  S.driftNow = null;
  const pts = S.driftPts || [];
  if (!S.map || pts.length < 1 || splitField(S.evolution)) {
    syncPathLegend();
    return;
  }
  const moved = pts.length >= 2 ? haversineKm(pts[0], pts[pts.length - 1]) : 0;
  if (moved < 8) {
    syncPathLegend();
    return;
  }
  const group = L.layerGroup();
  if (pts.length >= 2) {
    group.addLayer(L.polyline(pts.map((p) => [p.lat, p.lon]), {
      color: "#7aebf5",
      weight: 3,
      opacity: 0.95,
      interactive: false,
    }));
    const prev = pts[pts.length - 2];
    const last = pts[pts.length - 1];
    if (haversineKm(pts[0], last) >= 3) {
      const deg = bearingDeg(prev, last);
      group.addLayer(L.marker([last.lat, last.lon], {
        interactive: false,
        icon: L.divIcon({
          className: "drift-arrow-wrap",
          html: `<span class="drift-arrow" style="transform:rotate(${deg.toFixed(0)}deg)"></span>`,
          iconSize: [14, 14],
          iconAnchor: [7, 7],
        }),
      }));
    }
    group.addLayer(L.marker([last.lat, last.lon], {
      interactive: false,
      icon: L.divIcon({
        className: "drift-tag",
        html: `<span>${Number(last.t).toFixed(0)} 小时</span>`,
        iconSize: [64, 20],
        iconAnchor: [32, -6],
      }),
    }));
  }
  const start = pts[0];
  group.addLayer(L.marker([start.lat, start.lon], {
    interactive: false,
    icon: L.divIcon({
      className: "drift-tag",
      html: `<span>${Number(start.t).toFixed(0)} 小时</span>`,
      iconSize: [64, 20],
      iconAnchor: [32, 26],
    }),
  }));
  S.driftNow = L.marker([start.lat, start.lon], {
    interactive: false,
    zIndexOffset: 800,
    icon: L.divIcon({
      className: "drift-now",
      html: '<span class="drift-now-dot"></span>',
      iconSize: [16, 16],
      iconAnchor: [8, 8],
    }),
  });
  group.addLayer(S.driftNow);
  group.addTo(S.map);
  S.driftLayer = group;
  placeDriftNow();
  syncPathLegend();
}

function syncPathLegend() {
  const legend = $("legend-path");
  if (legend) legend.hidden = !S.driftLayer;
}

function setForecastClock(hours) {
  const human = $("evo-human");
  if (!human || hours == null || Number.isNaN(Number(hours))) return;
  const h = Number(hours);
  // 预报序列关着时, 地图上是同化后的分布, 不是某个预报时刻
  if (!S.evoEnabled) { human.textContent = "同化后分布"; return; }
  human.textContent = h < 0.5 ? "现在" : `${h.toFixed(0)} 小时后`;
}

// 演化帧自动播放: rAF 驱动帧间淡入淡出 (cross-dissolve)
// 出帧等值线淡出 + 入帧等值线淡入 — 掩盖等值线生灭的拓扑突变;
// 每帧等值线缓存复用, rAF tick 只更新透明度 (不重算 marching squares)
const EVO_FRAME_MS = 900; // 1× 速度下推进一帧所需毫秒

// 单帧等值线层级数据 (缓存键 = 帧号)
function evoFrameLevels(f) {
  S.evoCache = S.evoCache || new Map();
  if (!S.evoCache.has(f)) {
    const prob = S.evolution.prob;
    const levels = densityLevels(prob[f]);
    S.evoCache.set(f, levels.map((lv, i) => ({
      level: lv,
      segs: contourSegments(S.evolution.lon, S.evolution.lat, prob[f], lv),
      major: i % 2 === 1,
    })));
  }
  return S.evoCache.get(f);
}

// 确保淡入淡出双图层存在 (复用 S.layers.density 槽位, 数组 [出, 入])
function ensureEvoLayers() {
  if (Array.isArray(S.layers.density)) return;
  clearLayerGroup("density");
  const out = new ContourLayer({ color: "#7aebf5", width: 1.4, alpha: 0.95 });
  const inn = new ContourLayer({ color: "#7aebf5", width: 1.4, alpha: 0.95 });
  out.addTo(S.map);
  inn.addTo(S.map);
  S.layers.density = [out, inn];
}

function startEvoPlayback() {
  const nFrames = S.evolution && S.evolution.prob ? S.evolution.prob.length : 0;
  if (nFrames < 2 || S.evoPlaying) return;
  if (!S.evoEnabled) {
    // 播放即隐含启用预测演化层
    S.evoEnabled = true;
    $("evo-toggle").checked = true;
    $("evo-slider").disabled = false;
  }
  S.evoPlaying = true;
  S.evoPos = S.evoFrame % nFrames;
  S.evoLastTick = -1; // 哨兵: 首个 rAF 回调只校时不推进
  $("evo-icon-play").style.display = "none";
  $("evo-icon-pause").style.display = "block";
  ensureEvoLayers();
  S.evoRafId = requestAnimationFrame(evoStep);
}

function evoStep(now) {
  if (!S.evoPlaying) return;
  if (S.evoLastTick < 0) S.evoLastTick = now; // 首帧 dt=0
  const dt = now - S.evoLastTick;
  S.evoLastTick = now;
  const nFrames = S.evolution.prob.length;
  S.evoPos = (S.evoPos + (dt / EVO_FRAME_MS) * S.evoSpeed) % nFrames;

  // 淡入淡出: 出帧 alpha 1→0, 入帧 alpha 0→1
  const f0 = Math.floor(S.evoPos) % nFrames;
  const frac = S.evoPos - Math.floor(S.evoPos);
  const f1 = (f0 + 1) % nFrames;
  const [outL, inL] = S.layers.density;
  outL.setData(evoFrameLevels(f0));
  outL.setWash(S.evolution.lon, S.evolution.lat, S.evolution.prob[f0]);
  outL.setAlpha(1 - frac);
  inL.setData(evoFrameLevels(f1));
  inL.setWash(S.evolution.lon, S.evolution.lat, S.evolution.prob[f1]);
  inL.setAlpha(frac);

  $("evo-slider").value = f0;
  updateEvoReadout();
  S.evoRafId = requestAnimationFrame(evoStep);
}

function setEvoSpeed(speed) {
  if (speed === S.evoSpeed) return;
  S.evoSpeed = speed;
  document.querySelectorAll(".evo-speed-btn").forEach((b) =>
    b.classList.toggle("speed-active", Number(b.dataset.evospeed) === speed)
  );
  // rAF 循环实时读取 S.evoSpeed, 无需重建
}

function stopEvoPlayback() {
  S.evoPlaying = false;
  if (S.evoRafId) {
    cancelAnimationFrame(S.evoRafId);
    S.evoRafId = null;
  }
  // 吸附到最近整数帧, 恢复单图层精确渲染
  if (S.evolution && S.evolution.prob && S.evolution.prob.length) {
    const n = S.evolution.prob.length;
    S.evoFrame = Math.round(((S.evoPos % n) + n) % n) % n;
    if (S.evoEnabled) {
      $("evo-slider").value = S.evoFrame;
      updateEvoReadout();
      renderDensityContours();
    }
  }
  const ip = $("evo-icon-play"), iq = $("evo-icon-pause");
  if (ip) ip.style.display = "block";
  if (iq) iq.style.display = "none";
}

// ------------------------------------------------------------
// 多运行对比 (同区域不同时刻): 差值等值线 + 数值统计
// ------------------------------------------------------------
function populateCompareSelects(runs) {
  // 只列 runs/ 布局的运行 (有完整 NetCDF); 排除 latest 伪运行
  const opts = runs.filter((r) => r.layout === "runs");
  for (const id of ["compare-a", "compare-b"]) {
    const sel = $(id);
    const prev = sel.value;
    sel.innerHTML = '<option value="">—</option>';
    for (const r of opts) {
      const o = document.createElement("option");
      o.value = r.key;
      o.textContent = runLabel(r);
      o.title = r.key;
      sel.appendChild(o);
    }
    if (prev && opts.some((r) => r.key === prev)) sel.value = prev;
  }
}

function updateCompareBtn() {
  const a = $("compare-a").value;
  const b = $("compare-b").value;
  $("compare-btn").disabled = !(a && b && a !== b);
}

function clearCompare() {
  if (S.layers.compare) {
    S.map.removeLayer(S.layers.compare);
    S.layers.compare = null;
  }
  $("compare-stats").innerHTML = "";
  $("compare-clear").style.display = "none";
}

async function runCompare() {
  const a = $("compare-a").value;
  const b = $("compare-b").value;
  if (!a || !b || a === b) return;
  try {
    const r = await fetch(`/api/compare?a=${encodeURIComponent(a)}&b=${encodeURIComponent(b)}`);
    if (!r.ok) {
      const err = await r.json().catch(() => ({}));
      toast(`对比失败: ${(err && err.detail) || "HTTP " + r.status}`);
      return;
    }
    const cmp = await r.json();
    renderCompare(cmp);
  } catch (e) {
    toast(`对比失败: ${e.message}`);
  }
}

function renderCompare(cmp) {
  clearCompare();

  // 差值等值线: 正 (增加, 青) / 负 (减少, 琥珀) 分别画
  const { lon, lat, diff, stats } = cmp;
  let dmax = 0;
  for (const row of diff) for (const v of row) if (Math.abs(v) > dmax) dmax = Math.abs(v);
  const group = L.layerGroup();

  if (dmax > 0) {
    const levels = [];
    const n = 4;
    for (let i = 1; i <= n; i++) levels.push((dmax * i) / (n + 1));

    // 增加区 (diff > 0): 实线青
    const posLevels = levels.map((lv, i) => ({
      level: lv,
      segs: contourSegments(lon, lat, diff, lv),
      major: i === n - 1,
    }));
    const posLayer = new ContourLayer({ color: "#00c4dd", width: 1.2, alpha: 0.9 });
    posLayer.setData(posLevels);
    group.addLayer(posLayer);

    // 减少区 (diff < 0): 对 -diff 取等值线, 虚线琥珀
    const neg = diff.map((row) => row.map((v) => -v));
    const negLevels = levels.map((lv, i) => ({
      level: lv,
      segs: contourSegments(lon, lat, neg, lv),
      major: i === n - 1,
    }));
    const negLayer = new ContourLayer({
      color: "#ffb454", width: 1.2, alpha: 0.9, dash: [4, 3],
    });
    negLayer.setData(negLevels);
    group.addLayer(negLayer);
  }

  S.layers.compare = group.addTo(S.map);
  $("compare-clear").style.display = "block";

  // 数值统计 (诚实数值, 无视觉判断)
  const moved = stats.moved_mass_fraction;
  const corr = stats.correlation;
  const shift = stats.top1_shift_km;
  $("compare-stats").innerHTML =
    `Δ(B−A) · 相关 <b>${corr.toFixed(3)}</b><br>` +
    `再分布质量 <b>${(moved * 100).toFixed(1)}%</b> · ` +
    `峰值位移 <b>${shift.toFixed(1)} km</b><br>` +
    `<span class="neg">青=增加 琥珀=减少</span>`;
}

// ------------------------------------------------------------
// 反向溯源 (W18): 点选观测点 → 反向积分 → 源归因
// ------------------------------------------------------------
function setBtPicking(on) {
  S.btPicking = on;
  $("bt-pick-toggle").checked = on;
  S.map.getContainer().style.cursor = on ? "crosshair" : "";
  if (document.body && document.body.classList) document.body.classList.toggle("is-picking", !!on);
}

function addBtPoint(lon, lat) {
  if (S.btPoints.length >= 200) {
    toast("反向溯源最多 200 个观测点");
    return;
  }
  S.btPoints.push({ lon, lat });
  renderBtMarkers();
  updateBtRunBtn();
}

function renderBtMarkers() {
  if (S.btLayer) {
    S.map.removeLayer(S.btLayer);
    S.btLayer = null;
  }
  if (!S.btPoints.length) return;
  const group = L.layerGroup();
  S.btPoints.forEach((p, i) => {
    L.circleMarker([p.lat, p.lon], {
      radius: 5, color: "#ff5c6c", weight: 1.5, fillColor: "#ff5c6c", fillOpacity: 0.9,
    }).bindTooltip(`观测点 #${i + 1}`).addTo(group);
  });
  S.btLayer = group.addTo(S.map);
}

function updateBtRunBtn() {
  $("bt-run").disabled = !(S.runKey && S.btPoints.length > 0);
  $("ais-run").disabled = $("bt-run").disabled; // CA6: 同一批观测点
  $("bt-status").textContent = S.btPoints.length
    ? `已选 ${S.btPoints.length} 个观测点`
    : "";
}

function clearBt() {
  S.btPoints = [];
  if (S.btLayer) {
    S.map.removeLayer(S.btLayer);
    S.btLayer = null;
  }
  $("bt-attribution").innerHTML = "";
  $("bt-clear").style.display = "none";
  setBtPicking(false);
  updateBtRunBtn();
}

async function runBacktrack() {
  if (!S.runKey || !S.btPoints.length) return;
  const duration_h = Number($("bt-duration").value) || 48;
  const radius_km = Number($("bt-radius").value) || 50;
  $("bt-run").disabled = true;
  $("bt-status").textContent = "反向积分中…";
  try {
    const r = await fetch(`/api/run/${S.runKey}/backtrack`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ points: S.btPoints, duration_h, radius_km }),
    });
    if (!r.ok) {
      const err = await r.json().catch(() => ({}));
      toast(`反向溯源失败: ${(err && err.detail) || "HTTP " + r.status}`);
      $("bt-status").textContent = "";
      return;
    }
    const j = await r.json();
    renderBtResult(j);
  } catch (e) {
    toast(`反向溯源失败: ${e.message}`);
  } finally {
    updateBtRunBtn();
  }
}

function renderBtResult(j) {
  // 回溯终点 + 观测点→回溯点连线
  if (S.btLayer) {
    S.map.removeLayer(S.btLayer);
    S.btLayer = null;
  }
  const group = L.layerGroup();
  j.back_points.forEach((bp, i) => {
    const op = S.btPoints[i];
    if (!op) return;
    L.polyline([[op.lat, op.lon], [bp.lat, bp.lon]], {
      color: "#00c4dd", weight: 1.2, dashArray: [4, 3], opacity: 0.8,
    }).addTo(group);
    L.circleMarker([bp.lat, bp.lon], {
      radius: 4, color: "#00c4dd", weight: 1.5, fillColor: "#00c4dd", fillOpacity: 0.7,
    }).bindTooltip(`回溯终点 #${i + 1}`).addTo(group);
  });
  S.btLayer = group.addTo(S.map);
  $("bt-clear").style.display = "block";

  // 归因面板
  const a = j.attribution;
  let html = `<div class="bt-attr-head">源归因 SOURCE ATTRIBUTION · ${a.n_points} 点 · r=${a.radius_km} km</div>`;
  const rows = [];
  (a.source_labels || []).forEach((label, i) => {
    const f = a.fractions[i] || 0;
    rows.push({ label: label || "(未命名源)", f });
  });
  rows.sort((x, y) => y.f - x.f);
  for (const r of rows) {
    const pct = (r.f * 100).toFixed(1);
    const dom = r.label === a.dominant_source ? " bt-attr-dom" : "";
    html += `<div class="bt-attr-row${dom}">
      <span class="bt-attr-label">${r.label}</span>
      <span class="bt-attr-bar"><span class="bt-attr-fill" style="width:${pct}%"></span></span>
      <span class="bt-attr-pct">${pct}%</span>
    </div>`;
  }
  html += `<div class="bt-attr-row bt-attr-unattr">
      <span class="bt-attr-label">未归因 UNATTRIBUTED</span>
      <span class="bt-attr-bar"><span class="bt-attr-fill" style="width:${(a.unattributed * 100).toFixed(1)}%"></span></span>
      <span class="bt-attr-pct">${(a.unattributed * 100).toFixed(1)}%</span>
    </div>`;
  if (a.dominant_source) {
    html += `<div class="bt-attr-dom-note">主导源 DOMINANT: <b>${a.dominant_source}</b></div>`;
  }
  $("bt-attribution").innerHTML = html;
  $("bt-status").textContent = `完成 · 回溯 ${j.meta.duration_h}h`;
}

// ------------------------------------------------------------
// 地图图层
// ------------------------------------------------------------
function initMap() {
  S.map = L.map("map", {
    zoomControl: true,
    attributionControl: true,
    worldCopyJump: true,
    zoomSnap: 0.25,
    zoomDelta: 0.5,
  }).setView([31.2, 122.5], 7);

  if (typeof window.addEventListener === "function") {
    window.addEventListener("resize", () => {
      if (!S.map || !S.field) return;
      clearTimeout(S._refitTimer);
      S._refitTimer = setTimeout(() => {
        S.map.invalidateSize();
        fitPlasticView(S.map, S.field);
      }, 80);
    });
  }

  // 暗色底图 (Esri Dark Gray). Carto 无密钥时整图盖 "API KEY REQUIRED".
  // 无网络时瓦片失败, 地图底色仍是海军蓝.
  L.tileLayer(
    "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}",
    {
      attribution: "&copy; Esri, HERE, Garmin, OpenStreetMap contributors",
      maxZoom: 16,
    }
  ).addTo(S.map);

  // 光标读数
  S.map.on("mousemove", (e) => {
    const { lng, lat } = e.latlng;
    let txt = `${fmtLon(lng)} ${fmtLat(lat)}`;
    if (S.field) {
      const d = sampleField(S.field, lng, lat);
      if (d) txt += ` · ρ ${d.density.toExponential(2)} · conf ${d.confidence.toFixed(2)}`;
    }
    const readout = $("cursor-readout");
    readout.hidden = false;
    readout.textContent = txt;
  });

  // 反向溯源点选 (W18): 拾取模式下点击地图添加观测点
  S.map.on("click", (e) => {
    if (!S.btPicking) return;
    addBtPoint(e.latlng.lng, e.latlng.lat);
  });

  // 图层开关
  document.querySelectorAll("#layer-toggles input").forEach((cb) => {
    cb.onchange = () => {
      S.visible[cb.dataset.layer] = cb.checked;
      applyVisibility();
    };
  });
}

function sampleField(field, lon, lat) {
  const { lon: lons, lat: lats, density, confidence } = field;
  if (lon < lons[0] || lon > lons[lons.length - 1] || lat < lats[0] || lat > lats[lats.length - 1]) return null;
  const dlon = lons[1] - lons[0], dlat = lats[1] - lats[0];
  const fx = (lon - lons[0]) / dlon, fy = (lat - lats[0]) / dlat;
  const x0 = Math.min(Math.floor(fx), lons.length - 2), y0 = Math.min(Math.floor(fy), lats.length - 2);
  const tx = Math.min(fx - x0, 1), ty = Math.min(fy - y0, 1);
  const bil = (g) =>
    g[y0][x0] * (1 - tx) * (1 - ty) + g[y0][x0 + 1] * tx * (1 - ty) +
    g[y0 + 1][x0] * (1 - tx) * ty + g[y0 + 1][x0 + 1] * tx * ty;
  return { density: bil(density), confidence: bil(confidence) };
}

function clearLayerGroup(name) {
  if (S.layers[name]) {
    S.map.removeLayer(S.layers[name]);
    S.layers[name] = null;
  }
}

// ---- 密度等值线 (主线稿): 后验密度场 或 精确演化帧 ----
// 播放中由 evoStep 的淡入淡出双图层驱动, 不走这里
function renderDensityContours() {
  clearLayerGroup("density");
  let lons = S.field.lon, lats = S.field.lat, values = S.field.density;
  if (S.evoEnabled && S.evolution && (S.evolution.prob || []).length) {
    lons = S.evolution.lon;
    lats = S.evolution.lat;
    values = S.evolution.prob[Math.min(S.evoFrame, S.evolution.prob.length - 1)];
  }
  const levels = densityLevels(values);
  const levelsData = levels.map((lv, i) => ({
    level: lv,
    segs: contourSegments(lons, lats, values, lv),
    major: i % 2 === 1,
  }));
  S.layers.density = new ContourLayer({ color: "#7aebf5", width: 1.4, alpha: 0.95 });
  S.layers.density.setData(levelsData);
  S.layers.density.setWash(lons, lats, values);
  S.layers.density.addTo(S.map);
}

function renderMapLayers() {
  const m = S.map;
  const field = S.field;
  const plan = S.plan;

  // ---- 视野: 塑料团包络; 没有演化帧时退回区域 bbox ----
  if (!fitPlasticView(m, field)) {
    const bbox = (S.manifest.region && S.manifest.region.bbox) || null;
    if (bbox) {
      m.fitBounds([[bbox[2], bbox[0]], [bbox[3], bbox[1]]], { padding: [30, 30], animate: false });
    } else {
      m.fitBounds([
        [field.lat[0], field.lon[0]],
        [field.lat[field.lat.length - 1], field.lon[field.lon.length - 1]],
      ], { padding: [30, 30], animate: false });
    }
  }

  // ---- 网格标注 ----
  const dlon = field.lon.length > 1 ? field.lon[1] - field.lon[0] : 0;
  const dlat = field.lat.length > 1 ? field.lat[1] - field.lat[0] : 0;
  $("grid-dims").textContent = `${field.lon.length}×${field.lat.length}`;
  $("cell-size").textContent = `${(dlon * 111.32).toFixed(0)}×${(dlat * 111.32).toFixed(0)}km`;

  // ---- 密度等值线 (主线稿) ----
  renderDensityContours();

  // ---- 置信度等值线 (虚线) ----
  clearLayerGroup("confidence");
  const confLevels = [0.25, 0.5, 0.75].map((lv) => ({
    level: lv,
    segs: contourSegments(field.lon, field.lat, field.confidence, lv),
    major: lv === 0.5,
  }));
  S.layers.confidence = new ContourLayer({ color: "#8fa8b8", width: 1.0, alpha: 0.7, dash: [5, 4] });
  S.layers.confidence.setData(confLevels);
  S.layers.confidence.addTo(m);

  // ---- 集合离散度等值线 (W18 不确定性图层; 仅 --ensemble 运行可用) ----
  clearLayerGroup("ensemble");
  const ensRow = $("ensemble-toggle-row");
  if (S.ensemble && S.ensemble.spread) {
    ensRow.style.display = "";
    const sp = S.ensemble.spread;
    let spmax = 0;
    for (const row of sp) for (const v of row) if (v > spmax) spmax = v;
    if (spmax > 0) {
      const ensLevels = [0.25, 0.5, 0.75].map((f, i) => ({
        level: spmax * f,
        segs: contourSegments(S.ensemble.lon, S.ensemble.lat, sp, spmax * f),
        major: i === 2,
      }));
      S.layers.ensemble = new ContourLayer({ color: "#4aa8ff", width: 1.0, alpha: 0.75, dash: [2, 3] });
      S.layers.ensemble.setData(ensLevels);
      S.layers.ensemble.addTo(m);
    }
  } else {
    ensRow.style.display = "none";
    const cb = ensRow.querySelector("input");
    if (cb) cb.checked = false;
    S.visible.ensemble = false;
  }

  // ---- 经纬网格 ----
  clearLayerGroup("grid");
  const gridGroup = L.layerGroup();
  const lonMin = field.lon[0], lonMax = field.lon[field.lon.length - 1];
  const latMin = field.lat[0], latMax = field.lat[field.lat.length - 1];
  const pad = 1.0;
  const step = (lonMax - lonMin) > 8 ? 2 : 1;
  for (let lon = Math.ceil(lonMin - pad); lon <= lonMax + pad; lon += step) {
    gridGroup.addLayer(L.polyline([[latMin - pad, lon], [latMax + pad, lon]], {
      color: "#12354f", weight: 1, interactive: false,
    }));
  }
  for (let lat = Math.ceil(latMin - pad); lat <= latMax + pad; lat += step) {
    gridGroup.addLayer(L.polyline([[lat, lonMin - pad], [lat, lonMax + pad]], {
      color: "#12354f", weight: 1, interactive: false,
    }));
  }
  S.layers.grid = gridGroup.addTo(m);

  // ---- 航迹 (规划全程虚线; 实线已飞段由回放驱动) ----
  clearLayerGroup("tracks");
  const trackGroup = L.layerGroup();
  S.flownLines = [];
  for (const s of plan.sorties || []) {
    const pts = (s.waypoints || []).map((w) => [w.lat, w.lon]);
    if (pts.length < 2) continue;
    trackGroup.addLayer(L.polyline(pts, {
      color: "#1d4a6b", weight: 1, dashArray: "3 4", interactive: false,
    }));
    const flown = L.polyline([], { color: "#ffffff", weight: 1.4, interactive: false });
    trackGroup.addLayer(flown);
    S.flownLines.push({ droneId: s.drone_id, sortie: s, line: flown });
  }
  // 起飞点属于仿真巡测，跟航迹一起开关，避免盖住塑料流向。
  const bases = new Set();
  for (const s of plan.sorties || []) {
    if (s.waypoints && s.waypoints.length) {
      const w0 = s.waypoints[0];
      bases.add(`${w0.lon.toFixed(4)},${w0.lat.toFixed(4)}`);
    }
  }
  for (const b of bases) {
    const [lon, lat] = b.split(",").map(Number);
    const icon = L.divIcon({
      className: "",
      html: '<div class="base-marker"></div><div class="base-label">起点</div>',
      iconSize: [14, 14],
      iconAnchor: [7, 7],
    });
    trackGroup.addLayer(L.marker([lat, lon], { icon, interactive: false }));
  }
  S.layers.tracks = trackGroup.addTo(m);

  // ---- 观测点 (回放时按时间逐个显现; CA9: 按轮次/源着色) ----
  clearLayerGroup("observations");
  const obsGroup = L.layerGroup();
  S.obsMarkers = [];
  // CA9 轮次/源着色: 由 drone_id 推断轮次 — summary.n_drones 是**总机数**
  // (跨轮唯一 id 契约: round = drone_id // perRound + 1), 故须除以 n_rounds
  // 得每轮机数; 轮数缺失 → 不猜轮次 (unattributed, 如实)
  const sum = S.manifest.summary || {};
  const nRounds = Number(sum.n_rounds || 0);
  const perRound = nRounds > 0 ? Math.floor(Number(sum.n_drones || 0) / nRounds) : 0;
  for (const o of S.manifest.observations || []) {
    const cls = obsRoundClass(o.drone_id, perRound);
    const icon = L.divIcon({
      className: "",
      html: `<div class="obs-marker obs-${cls}"></div>`,
      iconSize: [7, 7],
      iconAnchor: [3, 3],
    });
    const mk = L.marker([o.lat, o.lon], { icon, interactive: false });
    obsGroup.addLayer(mk);
    S.obsMarkers.push({ t: o.t, marker: mk });
  }
  S.layers.observations = obsGroup.addTo(m);

  // ---- 热点 ----
  clearLayerGroup("hotspots");
  const hotGroup = L.layerGroup();
  for (const h of S.manifest.hotspots || []) {
    const icon = L.divIcon({
      className: "",
      html: `<div class="hotspot-marker"><span>${h.rank}</span></div>`,
      iconSize: [22, 22],
      iconAnchor: [11, 11],
    });
    hotGroup.addLayer(L.marker([h.lat, h.lon], { icon, interactive: false }));
  }
  S.layers.hotspots = hotGroup.addTo(m);

  // ---- 被动回收: 回收区 (虚线圆) + 拦截点 (菱形) + 质心→拦截点漂移线 ----
  clearLayerGroup("recovery");
  const recGroup = L.layerGroup();
  if (S.recovery && (S.recovery.zones || []).length) {
    for (const z of S.recovery.zones) {
      // 回收区质心 (虚线圆 + 编号)
      const zoneIcon = L.divIcon({
        className: "",
        html: `<div class="recovery-zone-marker"><span>R${z.zone_id}</span></div>`,
        iconSize: [26, 26],
        iconAnchor: [13, 13],
      });
      recGroup.addLayer(L.marker([z.lat, z.lon], { icon: zoneIcon, interactive: false }));
      // 拦截点 (菱形)
      const intIcon = L.divIcon({
        className: "",
        html: '<div class="intercept-marker"></div>',
        iconSize: [12, 12],
        iconAnchor: [6, 6],
      });
      recGroup.addLayer(
        L.marker([z.intercept_lat, z.intercept_lon], { icon: intIcon, interactive: false })
      );
      // 质心 → 拦截点 漂移线 (虚线, 洋流输送方向)
      if (z.drift_km > 0.5) {
        recGroup.addLayer(
          L.polyline(
            [[z.lat, z.lon], [z.intercept_lat, z.intercept_lon]],
            { color: "#2fd48f", weight: 1, dashArray: "2 4", interactive: false }
          )
        );
      }
    }
  }
  S.layers.recovery = recGroup.addTo(m);

  // ---- 释放源 + 基地 ----
  clearLayerGroup("sources");
  const srcGroup = L.layerGroup();
  for (const src of S.manifest.sources || []) {
    const icon = L.divIcon({
      className: "",
      html: `<div class="source-marker" title="${src.label}"></div>
             <div class="source-label">${src.label}</div>`,
      iconSize: [10, 10],
      iconAnchor: [5, 5],
    });
    srcGroup.addLayer(L.marker([src.lat, src.lon], { icon, interactive: false }));
  }
  S.layers.sources = srcGroup.addTo(m);

  renderDriftPath();
  applyVisibility();
}

function fitPlasticView(m, field) {
  const evo = S.evolution;
  const lon = (evo && evo.lon) || (field && field.lon) || [];
  const lat = (evo && evo.lat) || (field && field.lat) || [];
  if (lon.length < 2 || lat.length < 2) return false;
  const box = coreBounds(evo, 0.2);
  if (!box) return false;
  const dlon = Math.abs(lon[1] - lon[0]);
  const dlat = Math.abs(lat[1] - lat[0]);
  const latSpan = Math.max(box.maxLat - box.minLat + dlat * 2, dlat * 4);
  const lonSpan = Math.max(box.maxLon - box.minLon + dlon * 2, dlon * 4);
  const latMid = (box.minLat + box.maxLat) / 2;
  const lonMid = (box.minLon + box.maxLon) / 2;
  const size = m.getSize ? m.getSize() : { x: 800, y: 600 };
  const leftPad = size.x >= 900 ? 380 : 12;
  const rightPad = 28;
  const topPad = size.x >= 900 ? 24 : 96;
  const bottomPad = 110;
  const availW = Math.max(160, size.x - leftPad - rightPad);
  const availH = Math.max(160, size.y - topPad - bottomPad);
  const cos = Math.max(0.2, Math.cos(latMid * Math.PI / 180));
  const mPerPx = Math.max(
    (latSpan * 111320) / (availH * 0.9),
    (lonSpan * 111320 * cos) / (availW * 0.9)
  );
  let z = Math.log2((156543.03392 * cos) / mPerPx);
  z = Math.max(6, Math.min(12, Math.round(z * 4) / 4));
  m.setView([latMid, lonMid], z, { animate: false });
  if (typeof m.panBy === "function") {
    const dx = (leftPad - rightPad) / 2;
    const dy = (topPad - bottomPad) / 2;
    m.panBy([-dx, -dy], { animate: false });
  }
  return true;
}

function coreBounds(evo, frac) {
  if (!evo || !evo.prob) return null;
  let minLon = Infinity, maxLon = -Infinity, minLat = Infinity, maxLat = -Infinity, n = 0;
  for (const values of evo.prob) {
    for (const c of hotCells(evo.lon, evo.lat, values, frac)) {
      n += 1;
      if (c.lon < minLon) minLon = c.lon;
      if (c.lon > maxLon) maxLon = c.lon;
      if (c.lat < minLat) minLat = c.lat;
      if (c.lat > maxLat) maxLat = c.lat;
    }
  }
  if (!n) return null;
  return { minLon, maxLon, minLat, maxLat };
}

function syncDroneMarkers() {
  if (!S.map || !S.droneMarkers) return;
  for (const dm of S.droneMarkers) {
    if (!dm.marker || !S.map.hasLayer) continue;
    if (S.visible.tracks) {
      if (!S.map.hasLayer(dm.marker)) dm.marker.addTo(S.map);
    } else if (S.map.hasLayer(dm.marker)) {
      S.map.removeLayer(dm.marker);
    }
  }
}

function applyVisibility() {
  for (const [name, layer] of Object.entries(S.layers)) {
    if (!layer) continue;
    // 播放中的密度层是 [出, 入] 双图层数组
    const list = Array.isArray(layer) ? layer : [layer];
    for (const ly of list) {
      if (S.visible[name]) {
        if (!S.map.hasLayer(ly)) ly.addTo(S.map);
      } else if (S.map.hasLayer(ly)) {
        S.map.removeLayer(ly);
      }
    }
  }
  syncDroneMarkers();
  if (S.driftLayer && S.map && S.map.hasLayer) {
    if (S.visible.density) {
      if (!S.map.hasLayer(S.driftLayer)) S.driftLayer.addTo(S.map);
    } else if (S.map.hasLayer(S.driftLayer)) {
      S.map.removeLayer(S.driftLayer);
    }
  }
}

// ------------------------------------------------------------
// 时间轴 + 回放
// ------------------------------------------------------------
function initTimeline() {
  const sorties = S.plan.sorties || [];
  if (!sorties.length) return;
  S.tMin = Math.min(...sorties.map((s) => s.t_start));
  S.tMax = Math.max(...sorties.map((s) => s.t_end));
  S.tNow = S.tMin;

  const slider = $("tl-slider");
  slider.value = 0;
  slider.oninput = () => {
    const f = slider.value / 1000;
    S.tNow = S.tMin + f * (S.tMax - S.tMin);
    renderFrame();
  };

  // 刻度
  const ticks = $("tl-ticks");
  ticks.innerHTML = "";
  const nTicks = 5;
  for (let i = 0; i < nTicks; i++) {
    const t = S.tMin + (i / (nTicks - 1)) * (S.tMax - S.tMin);
    const span = document.createElement("span");
    span.textContent = fmtClock(t, S.tMin);
    ticks.appendChild(span);
  }

  // 轮段背景条 (CA9): 回放中分辨"现在在第几轮" — sorties 带 round
  // (CA4) 时逐轮渲染; 旧产物无 round → 不渲染 (不虚构)
  const spans = timelineRoundSpans(sorties, S.tMin, S.tMax);
  const roundsBar = $("tl-rounds");
  if (roundsBar) {
    roundsBar.innerHTML = "";
    for (const sp of spans) {
      const seg = document.createElement("div");
      seg.className = "tl-round-seg";
      seg.style.left = `${(sp.left * 100).toFixed(2)}%`;
      seg.style.width = `${((sp.right - sp.left) * 100).toFixed(2)}%`;
      seg.textContent = sp.round != null ? `R${sp.round}` : "";
      roundsBar.appendChild(seg);
    }
  }

  // 无人机标记
  for (const mk of S.droneMarkers) {
    if (S.map.hasLayer(mk.marker)) S.map.removeLayer(mk.marker);
  }
  S.droneMarkers = sorties.map((s) => {
    const icon = L.divIcon({
      className: "",
      html: `<div class="drone-marker" id="drone-${s.drone_id}">
               <svg viewBox="0 0 16 16"><path d="M8 1 L14 14 L8 10.5 L2 14 Z" fill="currentColor"/></svg>
             </div>`,
      iconSize: [16, 16],
      iconAnchor: [8, 8],
    });
    const marker = L.marker([0, 0], { icon, interactive: false, zIndexOffset: 1000 });
    return { sortie: s, marker };
  });

  renderFrame();
  syncDroneMarkers();
}

// 沿航点按 t_arrive 插值位置; 返回 {lat, lon, heading, active, done}
function positionAt(sortie, t) {
  const wps = sortie.waypoints || [];
  if (!wps.length) return null;
  if (t <= sortie.t_start) return { lat: wps[0].lat, lon: wps[0].lon, heading: 0, active: false, done: false };
  if (t >= sortie.t_end) {
    const w = wps[wps.length - 1];
    return { lat: w.lat, lon: w.lon, heading: 0, active: false, done: true };
  }
  for (let i = 0; i < wps.length - 1; i++) {
    const a = wps[i], b = wps[i + 1];
    if (t >= a.t_arrive && t <= b.t_arrive) {
      const f = b.t_arrive > a.t_arrive ? (t - a.t_arrive) / (b.t_arrive - a.t_arrive) : 0;
      const lat = a.lat + f * (b.lat - a.lat);
      const lon = a.lon + f * (b.lon - a.lon);
      const heading = Math.atan2(b.lon - a.lon, b.lat - a.lat) * 180 / Math.PI;
      return { lat, lon, heading, active: true, done: false };
    }
  }
  const w = wps[wps.length - 1];
  return { lat: w.lat, lon: w.lon, heading: 0, active: false, done: true };
}

function renderFrame() {
  const t = S.tNow;
  $("tl-clock").textContent = fmtClock(t, S.tMin);
  $("tl-date").textContent = fmtUTC(t);
  const slider = $("tl-slider");
  if (document.activeElement !== slider) {
    slider.value = Math.round(((t - S.tMin) / (S.tMax - S.tMin)) * 1000);
  }

  for (const dm of S.droneMarkers) {
    const pos = positionAt(dm.sortie, t);
    if (!pos) continue;
    dm.marker.setLatLng([pos.lat, pos.lon]);
    const el = dm.marker.getElement();
    if (el) {
      const inner = el.querySelector(".drone-marker");
      if (inner) {
        inner.style.transform = `rotate(${pos.heading}deg)`;
        inner.classList.toggle("drone-active", pos.active);
        inner.classList.toggle("drone-done", pos.done);
      }
    }
  }

  // 已飞航段 (实线)
  for (const fl of S.flownLines) {
    const wps = fl.sortie.waypoints || [];
    const pts = [];
    for (const w of wps) {
      if (w.t_arrive <= t) pts.push([w.lat, w.lon]);
    }
    const pos = positionAt(fl.sortie, t);
    if (pos && pos.active) pts.push([pos.lat, pos.lon]);
    fl.line.setLatLngs(pts);
  }

  // 观测点按时间显现
  if (S.obsMarkers) {
    for (const om of S.obsMarkers) {
      const el = om.marker.getElement();
      if (el) el.style.opacity = om.t <= t ? "1" : "0";
    }
  }
}

function startPlayback() {
  if (S.playing) return;
  S.playing = true;
  S.lastFrame = performance.now();
  $("icon-play").style.display = "none";
  $("icon-pause").style.display = "block";
  const step = (now) => {
    if (!S.playing) return;
    const dt = (now - S.lastFrame) / 1000;
    S.lastFrame = now;
    S.tNow += dt * BASE_RATE * S.speed;
    if (S.tNow >= S.tMax) {
      S.tNow = S.tMax;
      renderFrame();
      stopPlayback();
      return;
    }
    renderFrame();
    S.rafId = requestAnimationFrame(step);
  };
  S.rafId = requestAnimationFrame(step);
}

function stopPlayback() {
  S.playing = false;
  if (S.rafId) cancelAnimationFrame(S.rafId);
  $("icon-play").style.display = "block";
  $("icon-pause").style.display = "none";
}

// ------------------------------------------------------------
// 事件绑定 + 启动
// ------------------------------------------------------------
function setMapEmpty(on) {
  const el = $("map-empty");
  if (el) el.hidden = !on;
  const card = $("flow-card");
  if (card) card.hidden = on;
}

function bindControls() {
  document.querySelectorAll(".rail-step").forEach((btn) => {
    btn.onclick = () => setMode(btn.dataset.mode);
  });
  document.querySelectorAll(".next-step").forEach((btn) => {
    btn.onclick = () => setMode(btn.dataset.goto);
  });
  const chip = $("evidence-chip");
  if (chip) chip.onclick = () => setMode("report");
  const emptyRun = $("empty-run-btn");
  if (emptyRun) emptyRun.onclick = () => { openRunModal(); loadRunRegions(); };
  const flowJump = $("flow-jump");
  if (flowJump) flowJump.onclick = () => {
    setMode("intercept");
    const zones = (S.recovery && S.recovery.zones) || [];
    if (!zones.length || !S.map) return;
    const z = zones.slice().sort((a, b) => Number(b.mass_fraction) - Number(a.mass_fraction))[0];
    S.map.setView([z.lat, z.lon], Math.max(S.map.getZoom(), 8), { animate: true });
  };

  $("play-btn").onclick = () => (S.playing ? stopPlayback() : startPlayback());

  document.querySelectorAll(".speed-btn").forEach((btn) => {
    btn.onclick = () => {
      document.querySelectorAll(".speed-btn").forEach((b) => b.classList.remove("speed-active"));
      btn.classList.add("speed-active");
      S.speed = Number(btn.dataset.speed);
    };
  });

  // 多运行对比
  $("compare-a").onchange = updateCompareBtn;
  $("compare-b").onchange = updateCompareBtn;
  $("compare-btn").onclick = runCompare;
  $("compare-clear").onclick = clearCompare;

  // 预测演化: 开关切换后验/预测帧, 滑杆选帧, 播放按钮循环动画
  $("evo-toggle").onchange = (e) => {
    S.evoEnabled = e.target.checked;
    if (!S.evoEnabled) stopEvoPlayback(); // 关闭演化层即停止播放
    $("evo-slider").disabled = !S.evoEnabled;
    updateEvoReadout();
    renderDensityContours();
    applyVisibility();
  };
  $("evo-slider").oninput = (e) => {
    stopEvoPlayback(); // 手动拖帧 = 暂停播放
    S.evoFrame = Number(e.target.value);
    S.evoPos = S.evoFrame; // 连续位置与帧号同步
    updateEvoReadout();
    if (S.evoEnabled) renderDensityContours();
  };
  $("evo-play").onclick = () => (S.evoPlaying ? stopEvoPlayback() : startEvoPlayback());

  // 演化播放速度档位 (0.5× / 1× / 2×)
  document.querySelectorAll(".evo-speed-btn").forEach((btn) => {
    btn.onclick = () => setEvoSpeed(Number(btn.dataset.evospeed));
  });

  // 观测上传 (模式 3)
  $("upload-btn").onclick = openUploadModal;
  $("upload-close").onclick = closeUploadModal;
  $("upload-download-template").onclick = downloadUploadTemplate;
  $("upload-submit").onclick = submitUpload;
  $("upload-replay-btn").onclick = startReplay;

  // 新运行 (控制台触发完整管线闭环)
  $("run-btn").onclick = () => { openRunModal(); loadRunRegions(); };
  $("run-close").onclick = closeRunModal;
  $("run-start").onclick = startPipelineRun;

  // 反向溯源 (W18)
  $("bt-pick-toggle").onchange = (e) => setBtPicking(e.target.checked);
  $("bt-run").onclick = runBacktrack;
  $("bt-clear").onclick = clearBt;
  // 嫌疑过路船 (CA6): 同一批点选观测点 → 溯源锥 × AIS
  $("ais-run").onclick = runAisIntersect;
  // 季节归趋 (G5)
  $("sf-run").onclick = runSeasonalFate;
  $("my-run").onclick = runMultiyearFate;
  $("me-run").onclick = runMultiyearEnsemble;
  $("tf-run").onclick = runTrendFate;
  $("ts-run").onclick = runTrendSlopeMap;
  $("tfs-run").onclick = runTrendFluxSlope;
  $("tbs-run").onclick = runTrendBasinSlope;
  $("rpr-run").onclick = runReturnPeriodRisk;
  $("te-run").onclick = runTransportEntropy;
  $("et-run").onclick = runEntropyTrend;
}

// ------------------------------------------------------------
// 观测上传 (模式 3 机组侧 Web 入口)
// ------------------------------------------------------------
const OBS_SCHEMA = "flotsam.observations/v1";

/**
 * 解析上传输入 → 观测数组. 两种格式:
 *  1. CSV 行: "时间ISO或unix秒, 经度, 纬度, 数量, 置信度" (空行/#注释跳过)
 *  2. 整段 JSON (以 { 开头) → 直接取其 observations (服务端权威校验)
 * 出错即抛 Error (含 1 基行号). 纯函数, vm 可测.
 */
function parseObservationLines(text) {
  const trimmed = text.trim();
  if (!trimmed) return [];
  if (trimmed.startsWith("{")) {
    let d;
    try {
      d = JSON.parse(trimmed);
    } catch (e) {
      throw new Error(`JSON 解析失败: ${e.message}`);
    }
    if (!Array.isArray(d.observations)) {
      throw new Error("JSON 缺少 observations 数组");
    }
    return d.observations;
  }
  const obs = [];
  const lines = trimmed.split(/\r?\n/);
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i].trim();
    if (!line || line.startsWith("#")) continue;
    const parts = line.split(",").map((s) => s.trim());
    if (parts.length !== 5) {
      throw new Error(`第 ${i + 1} 行须为 5 列 (时间,经度,纬度,数量,置信度), 实得 ${parts.length} 列`);
    }
    const [tRaw, lonRaw, latRaw, countRaw, confRaw] = parts;
    let t = Number(tRaw);
    if (!Number.isFinite(t)) {
      const ms = Date.parse(tRaw);
      if (Number.isNaN(ms)) throw new Error(`第 ${i + 1} 行时间无法解析: ${tRaw}`);
      t = ms / 1000;
    }
    const lon = Number(lonRaw);
    const lat = Number(latRaw);
    const count = Number(countRaw);
    const confidence = Number(confRaw);
    if (![lon, lat, count, confidence].every(Number.isFinite)) {
      throw new Error(`第 ${i + 1} 行含非数字字段: ${line}`);
    }
    if (lat < -90 || lat > 90) throw new Error(`第 ${i + 1} 行纬度超出 [-90, 90]: ${lat}`);
    if (count < 0 || !Number.isInteger(count)) {
      throw new Error(`第 ${i + 1} 行数量须为非负整数: ${countRaw}`);
    }
    if (confidence < 0 || confidence > 1) {
      throw new Error(`第 ${i + 1} 行置信度超出 [0, 1]: ${confRaw}`);
    }
    obs.push({ t, lon, lat, count, confidence });
  }
  return obs;
}

function buildObservationPayload(observations, regionName, planRef) {
  return {
    schema: OBS_SCHEMA,
    uploaded_at: new Date().toISOString(),
    region: regionName || "",
    mission_plan_ref: planRef || "",
    n_observations: observations.length,
    observations,
    meta: { source: "web_console" },
  };
}

function openUploadModal() {
  $("upload-overlay").style.display = "flex";
  $("upload-status").textContent = "";
  $("upload-status").className = "upload-status";
  $("upload-replay-hint").textContent =
    `python -m flotsam_pipeline.run_pipeline --region ` +
    `${(S.manifest && S.manifest.region && S.manifest.region.key) || "<key>"} ` +
    `--observations <uploaded_obs.json>`;
  $("upload-input").focus();
}

function closeUploadModal() {
  $("upload-overlay").style.display = "none";
}

async function downloadUploadTemplate() {
  try {
    const tpl = await getJSON(`/api/run/${S.runKey}/upload-template`);
    const blob = new Blob([JSON.stringify(tpl, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `obs_template_${S.runKey}.json`;
    a.click();
    URL.revokeObjectURL(a.href);
    toast("模板已下载 — 填写后可粘贴回此处或直接回放");
  } catch (e) {
    toast(`模板下载失败: ${e.message}`);
  }
}

async function submitUpload() {
  const status = $("upload-status");
  const btn = $("upload-submit");
  let obs;
  try {
    obs = parseObservationLines($("upload-input").value);
  } catch (e) {
    status.textContent = `✗ ${e.message}`;
    status.className = "upload-status err";
    return;
  }
  btn.disabled = true;
  status.textContent = obs.length
    ? `… 校验并归档 ${obs.length} 条观测`
    : "… 归档空观测批次 (无发现飞行)";
  status.className = "upload-status";
  const region = S.manifest && S.manifest.region ? S.manifest.region.name : "";
  const payload = buildObservationPayload(obs, region, "mission_plan.json");
  try {
    const r = await fetch(`/api/run/${S.runKey}/upload`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await r.json().catch(() => ({}));
    if (!r.ok) {
      const detail = data.detail || `HTTP ${r.status}`;
      status.textContent = `✗ ${detail}`;
      status.className = "upload-status err";
      return;
    }
    status.textContent =
      `✓ 已归档 ${data.n_observations} 条观测 (共 ${data.total_count} 件) → ${data.saved_to}\n` +
      `回放 (终端): ${data.replay_command}`;
    status.className = "upload-status ok";
    toast(`观测已归档: ${data.n_observations} 条`);
  } catch (e) {
    status.textContent = `✗ 上传失败: ${e.message}`;
    status.className = "upload-status err";
  } finally {
    btn.disabled = false;
  }
}

// 后台任务 (回放 / 管线运行): 轮询状态 → 完成后加载新运行
let jobPollTimer = null;

/**
 * 后台任务状态 → 用户可见消息. 纯函数, vm 可测.
 * kind: 'replay' (回放) | 'pipeline' (管线运行); 缺省按回放处理.
 * 返回 { text, cls } (cls ∈ "" | "ok" | "err").
 */
function describeJobStatus(st) {
  if (!st || typeof st !== "object") {
    return { text: "任务状态未知", cls: "err" };
  }
  const label = st.kind === "pipeline" ? "运行" : "回放";
  switch (st.status) {
    case "running":
      return {
        text: `… ${label}进行中 (${st.region || "?"}, 已 ${st.elapsed_s ?? 0}s)`,
        cls: "",
      };
    case "done":
      return {
        text:
          `✓ ${label}完成 → 新运行 ${st.run_key || "(未检出)"} (${st.elapsed_s ?? 0}s)\n` +
          `正在加载新运行…`,
        cls: "ok",
      };
    case "failed":
      return { text: `✗ ${st.error || label + "失败"}`, cls: "err" };
    case "idle":
      return { text: "当前无后台任务", cls: "" };
    default:
      return { text: "任务状态未知 (服务可能重启过)", cls: "err" };
  }
}

/** 兼容旧名: 回放状态 (无 kind 字段时按回放处理). */
function describeReplayStatus(st) {
  if (st && typeof st === "object" && !st.kind) st = { ...st, kind: "replay" };
  return describeJobStatus(st);
}

/**
 * 共享任务轮询 (回放与管线运行共用单任务槽, 故共用一个轮询器).
 * statusEl/btnEl: 状态显示元素与触发按钮 (轮询中保持禁用).
 */
async function pollJobStatus(statusEl, btnEl) {
  if (jobPollTimer) clearTimeout(jobPollTimer);
  let keepDisabled = false;
  try {
    const st = await getJSON("/api/job-status");
    const desc = describeJobStatus(st);
    statusEl.textContent = desc.text;
    statusEl.className = `upload-status ${desc.cls}`.trim();
    if (st.status === "running") {
      jobPollTimer = setTimeout(() => pollJobStatus(statusEl, btnEl), 1500);
      keepDisabled = true; // 轮询中保持禁用
      return;
    }
    if (st.status === "done") {
      toast(`${st.kind === "pipeline" ? "运行" : "回放"}完成: ${st.run_key || "新运行"}`);
      if (st.run_key) {
        await loadRuns();
        await loadRun(st.run_key);
      }
    } else if (st.status === "failed") {
      toast("任务失败 — 见状态区日志路径");
    }
  } catch (e) {
    statusEl.textContent = `✗ 状态查询失败: ${e.message}`;
    statusEl.className = "upload-status err";
  } finally {
    if (!keepDisabled) btnEl.disabled = false;
  }
}

async function startReplay() {
  const status = $("upload-status");
  const btn = $("upload-replay-btn");
  btn.disabled = true;
  status.textContent = "… 启动离线回放 (后台子进程)";
  status.className = "upload-status";
  try {
    const r = await fetch(`/api/run/${S.runKey}/replay`, { method: "POST" });
    const data = await r.json().catch(() => ({}));
    if (!r.ok) {
      status.textContent = `✗ ${data.detail || `HTTP ${r.status}`}`;
      status.className = "upload-status err";
      btn.disabled = false;
      return;
    }
    status.textContent = `… 回放进行中 (${data.region}, pid ${data.pid})`;
    pollJobStatus($("upload-status"), $("upload-replay-btn"));
  } catch (e) {
    status.textContent = `✗ 回放启动失败: ${e.message}`;
    status.className = "upload-status err";
    btn.disabled = false;
  }
}

// ------------------------------------------------------------
// 新运行 (控制台触发完整管线闭环)
// ------------------------------------------------------------
function openRunModal() {
  $("run-overlay").style.display = "flex";
  $("run-status").textContent = "";
  $("run-status").className = "upload-status";
  $("run-region").focus();
}

function closeRunModal() {
  $("run-overlay").style.display = "none";
}

async function loadRunRegions() {
  // 区域下拉: 从 /api/regions 拉取注册表 (失败保留已有选项)
  try {
    const data = await getJSON("/api/regions");
    const sel = $("run-region");
    sel.innerHTML = "";
    for (const r of data.regions) {
      const opt = document.createElement("option");
      opt.value = r.key;
      opt.textContent = `${r.key} — ${r.name}`;
      sel.appendChild(opt);
    }
    // 默认选中当前运行的区域 (若在注册表内)
    const cur = S.manifest && S.manifest.region ? S.manifest.region.key : "";
    if (cur) sel.value = cur;
  } catch {
    /* 保留空下拉, 启动时后端会用默认区域 */
  }
}

async function startPipelineRun() {
  const status = $("run-status");
  const btn = $("run-start");
  const body = {
    region: $("run-region").value || "yangtze",
    duration: Number($("run-duration").value),
    drones: Number($("run-drones").value),
    rounds: Number($("run-rounds").value),
  };
  btn.disabled = true;
  status.textContent = "… 启动管线运行 (后台子进程)";
  status.className = "upload-status";
  try {
    const r = await fetch("/api/pipeline-run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await r.json().catch(() => ({}));
    if (!r.ok) {
      status.textContent = `✗ ${data.detail || `HTTP ${r.status}`}`;
      status.className = "upload-status err";
      btn.disabled = false;
      return;
    }
    status.textContent =
      `… 运行进行中 (${data.region_name || data.region}, pid ${data.pid}; ` +
      `冷启动需拉流场/风场, 缓存命中秒级)`;
    pollJobStatus($("run-status"), $("run-start"));
  } catch (e) {
    status.textContent = `✗ 运行启动失败: ${e.message}`;
    status.className = "upload-status err";
    btn.disabled = false;
  }
}

// ------------------------------------------------------------
// 工作流模式: 左轨六步. 每一步只露出它需要的面板和图层.
// ------------------------------------------------------------
// evo: true = 逐时预报序列; false = 同化观测之后的分布
const MODES = {
  forecast: { kicker: "01 · 预测 FORECAST", evo: true,
    layers: { density: true, sources: true, confidence: false, hotspots: false, recovery: false, tracks: false, observations: false } },
  verify: { kicker: "02 · 核实 VERIFY", evo: false,
    layers: { density: true, sources: false, confidence: true, hotspots: false, recovery: false, tracks: true, observations: true } },
  intercept: { kicker: "03 · 拦截 INTERCEPT", evo: false,
    layers: { density: true, sources: true, confidence: false, hotspots: false, recovery: true, tracks: false, observations: false } },
  trace: { kicker: "04 · 溯源 TRACE", evo: false,
    layers: { density: true, sources: true, confidence: false, hotspots: false, recovery: false, tracks: false, observations: false } },
  outlook: { kicker: "05 · 归趋 OUTLOOK", evo: true, layers: null },
  report: { kicker: "06 · 报告 REPORT", evo: null, layers: null },
};

function setEvoEnabled(on) {
  const has = !!(S.evolution && Array.isArray(S.evolution.prob) && S.evolution.prob.length);
  const next = !!on && has;
  if (S.evoEnabled === next) return;
  S.evoEnabled = next;
  if (!next) stopEvoPlayback();
  $("evo-toggle").checked = next;
  $("evo-slider").disabled = !next;
  updateEvoReadout();
  if (S.field && S.map) renderDensityContours();
}

function setMode(mode) {
  const cfg = MODES[mode];
  if (!cfg) return;
  const prev = S.mode;
  S.mode = mode;
  if (document.body && document.body.dataset) document.body.dataset.mode = mode;
  document.querySelectorAll(".rail-step").forEach((b) =>
    b.classList.toggle("is-current", b.dataset.mode === mode)
  );
  document.querySelectorAll(".pane").forEach((p) => { p.hidden = p.dataset.pane !== mode; });
  const kicker = $("mode-kicker");
  if (kicker) kicker.textContent = cfg.kicker;

  // 离开核实 → 停巡测回放; 离开溯源 → 关拾取 (不然地图点击一直在加点)
  if (prev === "verify" && mode !== "verify") stopPlayback();
  if (S.map) setBtPicking(mode === "trace");

  if (cfg.layers) {
    Object.assign(S.visible, cfg.layers);
    document.querySelectorAll("#layer-toggles input").forEach((cb) => {
      if (cb.dataset.layer in cfg.layers) cb.checked = !!cfg.layers[cb.dataset.layer];
    });
  }
  if (!S.field) return;
  if (cfg.evo != null) setEvoEnabled(cfg.evo);
  applyVisibility();
}

// 预测面板的四个数
function renderForecastKpis() {
  const put = (id, html) => { const el = $(id); if (el) el.innerHTML = html; };
  const times = (S.evolution && S.evolution.time_h) || [];
  put("kp-horizon", times.length ? `${Number(times[times.length - 1]).toFixed(0)}<small>h</small>` : "—");
  const pts = S.driftPts || [];
  const split = splitField(S.evolution);
  if (pts.length >= 2) {
    const km = haversineKm(pts[0], pts[pts.length - 1]);
    put("kp-drift", `${km.toFixed(0)}<small>km</small>`);
    put("kp-bearing", split ? "分两团" : km < 8 ? "原地" : `向${compass8(bearingDeg(pts[0], pts[pts.length - 1]))}`);
  } else {
    put("kp-drift", "—");
    put("kp-bearing", "—");
  }
  put("kp-sources", String((S.manifest.sources || []).length || "—"));
}

function renderSources() {
  const list = $("src-list");
  if (!list) return;
  list.innerHTML = "";
  const srcs = S.manifest.sources || [];
  const total = srcs.reduce((a, x) => a + (Number(x.strength) || 0), 0);
  for (const src of srcs) {
    const share = total > 0 ? (Number(src.strength) || 0) / total : 0;
    const row = document.createElement("div");
    row.className = "src-row";
    row.innerHTML = `<span class="src-name">${src.label}</span>
      <span class="src-bar"><i style="width:${(share * 100).toFixed(0)}%"></i></span>
      <span class="src-pct">${(share * 100).toFixed(0)}%</span>`;
    list.appendChild(row);
  }
  if (!srcs.length) list.innerHTML = '<div class="note">这场运行没有记录释放源。</div>';
  const note = $("flux-note");
  if (!note) return;
  const flux = (S.manifest.region && S.manifest.region.flux) || null;
  if (!flux || !flux.river) { note.innerHTML = ""; return; }
  const parts = [];
  if (flux.meijer_2021_t_yr != null) parts.push(`Meijer 2021 <b>${Math.round(flux.meijer_2021_t_yr).toLocaleString()} t/年</b>`);
  else if (flux.meijer_2021_rank != null) parts.push(`Meijer 2021 全球第 <b>${flux.meijer_2021_rank}</b>`);
  if (flux.lebreton_2017_t_yr != null) parts.push(`Lebreton 2017 <b>${Math.round(flux.lebreton_2017_t_yr).toLocaleString()} t/年</b>`);
  note.innerHTML = parts.length
    ? `${flux.river} 入海塑料量的文献估计：${parts.join("；")}。两套口径差别很大，这里只作量级参考。`
    : "";
}

// 这场预报能信多少. 判断依据全部来自运行清单; 评分事实见 docs/VALIDATION.md.
const SCORED_HORIZON_H = 48;

function evidenceFacts(manifest, trace, evolution) {
  const f = (manifest && manifest.forcing) || {};
  const cur = String(f.current_source || "").toLowerCase();
  const wind = String(f.wind_source || "").toLowerCase();
  const realForcing = (cur === "hycom" || cur === "glorys") && wind !== "climate";
  const uploaded = wind === "offline-replay" || !!(trace && trace.mode && trace.mode !== "simulation");
  const times = (evolution && evolution.time_h) || [];
  const horizon = times.length ? Number(times[times.length - 1]) : null;
  const rows = [
    realForcing
      ? { tone: "ok", title: "真实强迫场", body: `洋流 ${sourceName(cur)}，风 ${sourceName(wind) || "—"}。` }
      : { tone: "warn", title: "演示强迫场", body: "洋流或风来自样例场/气候态，不是这一天的真实海况。只用来看流程。" },
    uploaded
      ? { tone: "ok", title: "同化了上传的观测", body: "观测来自你上传的文件，按 flotsam.observations/v1 进入。" }
      : { tone: "warn", title: "巡测是软件仿真", body: "“真值”是从先验概率场采样出来的，不是海面上真的看到的塑料。" },
    { tone: "warn", title: "这个区域没有技巧评分",
      body: "有评分的是另外 6 个海域的 75 条 NOAA GDP 浮标：24 小时中位技巧 0.225。注册河口是演示配置。" },
  ];
  if (horizon != null) {
    rows.push(horizon <= SCORED_HORIZON_H
      ? { tone: "ok", title: `预报 ${horizon.toFixed(0)} 小时，在已评分窗口内`, body: "浮标对照覆盖 24–48 小时。" }
      : { tone: "warn", title: `预报 ${horizon.toFixed(0)} 小时，${SCORED_HORIZON_H} 小时之后是外推`,
          body: "样本最大的两个海域，72 小时中位技巧接近 0。" });
  }
  const level = !realForcing ? "demo" : uploaded ? "observed" : "real";
  const label = !realForcing
    ? (uploaded ? "演示强迫 · 上传观测" : "演示数据 DEMO")
    : (uploaded ? "真实强迫 · 上传观测" : "真实强迫 · 仿真观测");
  return { level, label, rows };
}

function renderEvidence() {
  const ev = evidenceFacts(S.manifest, S.trace, S.evolution);
  const chip = $("evidence-chip");
  if (chip) {
    if (chip.dataset) chip.dataset.level = ev.level;
    const txt = $("evidence-chip-text");
    if (txt) txt.textContent = ev.label;
  }
  const box = $("evidence-detail");
  if (!box) return;
  box.innerHTML = ev.rows
    .map((r) => `<div class="evidence-row" data-tone="${r.tone}"><i></i><div><b>${r.title}</b><span>${r.body}</span></div></div>`)
    .join("");
}

// 预报时间轴刻度 + 已评分/外推分段. 滑杆按帧号等距, 所以位置也按帧号算.
function evoTickLayout(times, scoredH) {
  const n = times.length;
  if (n < 2) return { ticks: [], scoredFrac: 1 };
  const step = Math.max(1, Math.ceil(n / 9));
  const ticks = [];
  for (let i = 0; i < n; i += step) ticks.push({ frac: i / (n - 1), label: `${Number(times[i]).toFixed(0)}h` });
  if (ticks[ticks.length - 1].frac < 1) {
    // 末帧一定要有刻度; 和前一个挤在一起就替换掉它
    if (1 - ticks[ticks.length - 1].frac < step / (n - 1) / 2) ticks.pop();
    ticks.push({ frac: 1, label: `${Number(times[n - 1]).toFixed(0)}h` });
  }
  let scoredFrac = 1;
  if (Number(times[n - 1]) > scoredH) {
    scoredFrac = 0;
    for (let i = 0; i < n - 1; i++) {
      const a = Number(times[i]), b = Number(times[i + 1]);
      if (a <= scoredH && scoredH < b) { scoredFrac = (i + (scoredH - a) / (b - a)) / (n - 1); break; }
    }
  }
  return { ticks, scoredFrac };
}

function renderEvoTicks() {
  const ticksEl = $("evo-ticks"), band = $("evo-band");
  if (!ticksEl || !band) return;
  const times = (S.evolution && S.evolution.time_h) || [];
  const { ticks, scoredFrac } = evoTickLayout(times, SCORED_HORIZON_H);
  ticksEl.innerHTML = ticks
    .map((t) => `<span class="evo-tick" style="left:${(t.frac * 100).toFixed(2)}%">${t.label}</span>`)
    .join("");
  if (!ticks.length) { band.innerHTML = ""; return; }
  const pct = (scoredFrac * 100).toFixed(2);
  band.innerHTML = scoredFrac >= 1
    ? `<div class="evo-band-seg scored" style="left:0;width:100%"><span>已评分窗口 ≤${SCORED_HORIZON_H}H</span></div>`
    : `<div class="evo-band-seg scored" style="left:0;width:${pct}%"><span>${scoredFrac > 0.2 ? `已评分窗口 ≤${SCORED_HORIZON_H}H` : ""}</span></div>` +
      `<div class="evo-band-seg extrap" style="left:${pct}%;width:${(100 - scoredFrac * 100).toFixed(2)}%"><span>外推 EXTRAPOLATED</span></div>`;
}

// 地址栏参数: ?run=<运行键>&mode=<步骤>&frame=<预报帧号> — 让一个链接指向一个具体画面
function urlParam(name) {
  try {
    const loc = typeof window !== "undefined" && window.location;
    return loc && loc.search ? new URLSearchParams(loc.search).get(name) : null;
  } catch {
    return null;
  }
}

async function main() {
  initMap();
  bindControls();
  try {
    await getJSON("/api/health");
    $("conn-state").textContent = "LINK OK";
  } catch {
    $("conn-state").textContent = "LINK LOST";
  }
  setMode(MODES[urlParam("mode")] ? urlParam("mode") : "forecast");
  await loadRuns();
}

main();
