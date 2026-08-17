/**
 * console.js 前端逻辑冒烟测试 (Node, 无浏览器).
 *
 * 约束: 不读图、不看截图 — 只做数值断言.
 * 用 vm 沙箱加载 console.js, 桩掉 DOM / Leaflet / fetch,
 * 然后对纯函数 (等值线、回放插值、场采样、格式化) 做数值检查.
 *
 * 运行: node web_console/test_console_logic.mjs
 */
import { readFileSync } from "node:fs";
import { createContext, Script } from "node:vm";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

const here = dirname(fileURLToPath(import.meta.url));
const src = readFileSync(join(here, "static", "console.js"), "utf-8");

// ------------------------------------------------------------
// 桩: DOM 元素
// ------------------------------------------------------------
function makeEl(id) {
  return {
    id,
    textContent: "",
    innerHTML: "",
    value: "0",
    style: {},
    dataset: {},
    children: [],
    _listeners: {},
    classList: { add() {}, remove() {}, toggle() {} },
    appendChild(c) { this.children.push(c); return c; },
    querySelector() { return makeEl(id + "-child"); },
    querySelectorAll() { return []; },
    onclick: null,
    onchange: null,
    oninput: null,
    setAttribute() {},
    getAttribute() { return null; },
  };
}

const elements = new Map();
function getEl(id) {
  if (!elements.has(id)) elements.set(id, makeEl(id));
  return elements.get(id);
}

// ------------------------------------------------------------
// 桩: Leaflet
// ------------------------------------------------------------
const leafletCalls = { polylines: 0, markers: 0, layerGroups: 0 };

function makeLayer(extra = {}) {
  return {
    addTo() { return this; },
    remove() {},
    setLatLngs() {},
    setLatLng() {},
    getElement() { return makeEl("mk"); },
    on() {},
    off() {},
    ...extra,
  };
}

const L = {
  Layer: {
    extend(defs) {
      const base = class {
        constructor(o) {
          this.options = o || {};
          if (typeof this.initialize === "function") this.initialize(o);
        }
        addTo() { return this; }
        remove() {}
      };
      Object.assign(base.prototype, defs);
      return base;
    },
  },
  setOptions(inst, o) { inst.options = o; },
  DomUtil: { create() { return makeEl("domutil"); }, remove() {} },
  map() {
    return {
      setView() { return this; },
      fitBounds() { return this; },
      on() {},
      off() {},
      getSize() { return { x: 800, y: 600 }; },
      getContainer() { return makeEl("mapcontainer"); },
      latLngToContainerPoint() { return { x: 0, y: 0 }; },
      addLayer() {},
      removeLayer() {},
      hasLayer() { return false; },
      getZoom() { return 7; },
    };
  },
  tileLayer() { return makeLayer(); },
  layerGroup() { leafletCalls.layerGroups++; return makeLayer({ addLayer() {} }); },
  polyline() { leafletCalls.polylines++; return makeLayer(); },
  marker() { leafletCalls.markers++; return makeLayer(); },
  divIcon() { return {}; },
};

// ------------------------------------------------------------
// 桩: fetch (返回最小 fixture)
// ------------------------------------------------------------
const FIXTURE = {
  "/api/health": { ok: true },
  "/api/runs": { runs: [{ key: "test", region: "测试", generated_at: "", layout: "runs" }] },
  "/api/run/test/plan": {
    schema: "flotsam.mission-plan/v1",
    region: "测试",
    n_sorties: 1,
    total_distance_km: 100,
    wind_windows: [],
    meta: {},
    sorties: [{
      drone_id: 0,
      t_start: 1000,
      t_end: 2000,
      duration_h: 0.28,
      distance_km: 100,
      waypoints: [
        { lon: 121.0, lat: 31.0, t_arrive: 1000 },
        { lon: 122.0, lat: 31.0, t_arrive: 1500 },
        { lon: 122.0, lat: 32.0, t_arrive: 2000 },
      ],
    }],
  },
  "/api/run/test/field": {
    lon: [121, 122, 123],
    lat: [31, 32, 33],
    density: [[0, 0, 0], [0, 1, 0], [0, 0, 0]],
    confidence: [[0, 0, 0], [0, 0.8, 0], [0, 0, 0]],
    attrs: {},
  },
  "/api/run/test/manifest": {
    schema: "flotsam.run-manifest/v1",
    region: { key: "test", name: "测试海域", bbox: [121, 123, 31, 33] },
    forcing: {},
    sources: [],
    summary: { n_sorties: 1, n_observations: 0, total_distance_km: 100 },
    hotspots: [],
    wind_windows: [],
    sorties: [],
    observations: [],
  },
};

async function fakeFetch(url) {
  const body = FIXTURE[url];
  if (body === undefined) return { ok: false, status: 404, json: async () => ({}) };
  return { ok: true, status: 200, json: async () => body };
}

// ------------------------------------------------------------
// 沙箱
// ------------------------------------------------------------
const sandbox = {
  console,
  document: {
    getElementById: getEl,
    querySelectorAll: () => [],
    createElement: (t) => makeEl(t),
    activeElement: null,
  },
  fetch: fakeFetch,
  L,
  performance: { now: () => Date.now() },
  requestAnimationFrame: () => 0,
  cancelAnimationFrame: () => {},
  clearTimeout: () => {},
  setTimeout: (fn) => { return 0; },
  window: {},
};
sandbox.globalThis = sandbox;

// 捕获 main() 异步链中的未处理错误
let mainError = null;
process.on("unhandledRejection", (e) => { mainError = e; });

const ctx = createContext(sandbox);
new Script(src, { filename: "console.js" }).runInContext(ctx, { timeout: 5000 });

// 等 main() 的异步链跑完
await new Promise((r) => setTimeout(r, 300));

// ------------------------------------------------------------
// 断言
// ------------------------------------------------------------
let failures = 0;
function assert(cond, msg) {
  if (cond) {
    console.log(`  ✓ ${msg}`);
  } else {
    failures++;
    console.error(`  ✗ ${msg}`);
  }
}

console.log("== console.js 逻辑冒烟测试 ==");

// 1. 等值线: 中心峰场在 level 0.5 应产生线段
console.log("\n[contourSegments]");
{
  const lon = [0, 1, 2];
  const lat = [0, 1, 2];
  const vals = [[0, 0, 0], [0, 1, 0], [0, 0, 0]];
  const segs = ctx.contourSegments(lon, lat, vals, 0.5);
  assert(segs.length > 0, `中心峰 level=0.5 产生 ${segs.length} 条线段 (>0)`);
  // 每条线段 4 个数
  assert(segs.every((s) => s.length === 4), "每条线段为 [x0,y0,x1,y1]");
  // 线段端点应在格内
  assert(
    segs.every((s) => s[0] >= 0 && s[0] <= 2 && s[1] >= 0 && s[1] <= 2),
    "线段端点落在网格范围内"
  );
  // level 高于峰值 → 无线段
  assert(ctx.contourSegments(lon, lat, vals, 1.5).length === 0, "level>峰值 → 0 线段");
  // level 低于全零 → 无线段
  assert(ctx.contourSegments(lon, lat, vals, -0.5).length === 0, "level<0 → 0 线段");
}

// 2. 密度层级: 对数间隔
console.log("\n[densityLevels]");
{
  const vals = [[0, 0], [0, 1]];
  const levels = ctx.densityLevels(vals);
  assert(levels.length === 8, `产生 8 个层级 (got ${levels.length})`);
  assert(levels[0] > 0, "最小层级 > 0");
  assert(levels[levels.length - 1] <= 1, "最大层级 ≤ 峰值");
  const mono = levels.every((v, i) => i === 0 || v > levels[i - 1]);
  assert(mono, "层级严格递增 (对数间隔)");
  assert(ctx.densityLevels([[0, 0], [0, 0]]).length === 0, "全零场 → 空层级");
}

// 3. 回放插值
console.log("\n[positionAt]");
{
  const sortie = FIXTURE["/api/run/test/plan"].sorties[0];
  const p0 = ctx.positionAt(sortie, 900); // 起飞前
  assert(p0.lat === 31.0 && p0.lon === 121.0 && !p0.active, "t<t_start → 起点, 未激活");
  const pMid = ctx.positionAt(sortie, 1250); // 第一段中点
  assert(Math.abs(pMid.lon - 121.5) < 1e-9, `第一段中点 lon=121.5 (got ${pMid.lon})`);
  assert(pMid.active === true, "飞行中 → active");
  const pEnd = ctx.positionAt(sortie, 2500); // 结束后
  assert(pEnd.done === true, "t>t_end → done");
  assert(pEnd.lat === 32.0 && pEnd.lon === 122.0, "结束位置 = 末航点");
  const pTurn = ctx.positionAt(sortie, 1750); // 第二段中点
  assert(Math.abs(pTurn.lat - 31.5) < 1e-9, `第二段中点 lat=31.5 (got ${pTurn.lat})`);
}

// 4. 场采样 (双线性)
console.log("\n[sampleField]");
{
  const field = FIXTURE["/api/run/test/field"];
  const center = ctx.sampleField(field, 122, 32);
  assert(Math.abs(center.density - 1.0) < 1e-9, `格中心密度=1 (got ${center.density})`);
  assert(Math.abs(center.confidence - 0.8) < 1e-9, "格中心置信度=0.8");
  const edge = ctx.sampleField(field, 121.5, 32);
  assert(edge.density < 1.0 && edge.density > 0, `格间插值 0<ρ<1 (got ${edge.density})`);
  const outside = ctx.sampleField(field, 130, 40);
  assert(outside === null, "场外 → null");
}

// 5. 格式化
console.log("\n[formatters]");
{
  assert(ctx.fmtLon(121.5) === "121.500°E", "东经格式");
  assert(ctx.fmtLon(-89.2) === "89.200°W", "西经格式");
  assert(ctx.fmtLat(31.2) === "31.200°N", "北纬格式");
  assert(ctx.fmtLat(-2.0) === "2.000°S", "南纬格式");
  assert(ctx.fmtClock(4600, 1000) === "T+01:00", "T+时钟格式");
  assert(ctx.fmtUTC(0).startsWith("1970-01-01"), "UTC 格式");
}

// 6. main() 已执行: 运行选择器被填充
console.log("\n[main bootstrap]");
{
  assert(mainError === null, `main() 无未处理错误${mainError ? ": " + mainError : ""}`);
  const sel = getEl("run-select");
  assert(sel.children.length >= 1, `运行选择器已填充 ${sel.children.length} 个选项`);
  assert(getEl("conn-state").textContent === "LINK OK", "健康检查 → LINK OK");
}

console.log(`\n== 结果: ${failures === 0 ? "全部通过" : failures + " 项失败"} ==`);
process.exit(failures === 0 ? 0 : 1);
