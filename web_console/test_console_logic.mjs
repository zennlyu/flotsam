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
  "/api/run/test/evolution": {
    lon: [121, 122, 123],
    lat: [31, 32, 33],
    time_h: [6, 12, 18],
    prob: [
      [[0, 0, 0], [0, 1, 0], [0, 0, 0]],
      [[0, 0, 0], [0, 0.5, 0.5], [0, 0, 0]],
      [[0, 0, 0], [0, 0, 1], [0, 0, 0]],
    ],
    attrs: {},
  },
  "/api/run/test/decision-trace": {
    schema: "flotsam.decision-trace/v1",
    mode: "simulation",
    termination: "converged",
    n_rounds: 2,
    rounds: [
      { round: 0, n_sorties: 2, distance_km: 120.5, n_observations: 12,
        n_detected: 8, mass_covered: 0.4, converged: false, plateau: false },
      { round: 1, n_sorties: 2, distance_km: 90.0, n_observations: 10,
        n_detected: 6, mass_covered: 0.8, converged: true, plateau: false },
    ],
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
// setInterval/clearInterval 记录器 (保留备用) + rAF 捕获器 (演化播放引擎)
const intervals = { active: new Map(), nextId: 1 };
const raf = { cb: null, nextId: 1 };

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
  requestAnimationFrame: (fn) => { raf.cb = fn; return raf.nextId++; },
  cancelAnimationFrame: () => { raf.cb = null; },
  clearTimeout: () => {},
  setTimeout: (fn) => { return 0; },
  setInterval: (fn, ms) => {
    const id = intervals.nextId++;
    intervals.active.set(id, { fn, ms });
    return id;
  },
  clearInterval: (id) => { intervals.active.delete(id); },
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
  // 决策轨迹: loadRun 拉取 + 面板渲染
  const S0 = new Script("S").runInContext(ctx);
  assert(S0.trace !== null, "decision-trace 数据已加载");
  assert(/达标收敛/.test(getEl("trace-summary").innerHTML), "决策轨迹摘要渲染 (达标收敛)");
  assert(getEl("trace-list").children.length === 2, "决策轨迹逐轮行 = 2");
  assert(getEl("trace-link").href === "/api/run/test/decision-trace", "决策轨迹 JSON 链接");
}

// 7. 预测演化: 数据加载 + 自动播放 (rAF 帧间淡入淡出引擎)
console.log("\n[evo playback]");
{
  // S 是 console.js 顶层 const — 通过同上下文脚本求值访问
  const S = new Script("S").runInContext(ctx);
  assert(S.evolution !== null, "evolution 数据已加载");
  assert(S.evolution.prob.length === 3, `3 帧 (got ${S.evolution.prob.length})`);
  assert(getEl("evo-play").disabled === false, "播放按钮启用 (帧数 ≥ 2)");
  assert(getEl("evo-slider").max === 2, "滑杆 max = 帧数-1");

  // 启动播放 → 隐含启用演化层 + 注册 rAF 回调 + 双图层
  ctx.startEvoPlayback();
  assert(S.evoPlaying === true, "startEvoPlayback → evoPlaying");
  assert(S.evoEnabled === true, "播放隐含启用演化层");
  assert(getEl("evo-toggle").checked === true, "evo-toggle 被勾选");
  assert(raf.cb !== null, "注册 rAF 回调");
  assert(Array.isArray(S.layers.density) && S.layers.density.length === 2,
    "播放中密度层为 [出, 入] 双图层");

  // 首个 rAF 回调只校时 (dt=0), 位置不变
  raf.cb(0);
  assert(S.evoPos === 0, "首回调 dt=0, 位置不变");

  // 推进 450ms @1× → 半帧: 出帧 alpha 0.5, 入帧 alpha 0.5, 读数插值 t+9h
  raf.cb(450);
  assert(Math.abs(S.evoPos - 0.5) < 1e-9, `450ms → pos 0.5 (got ${S.evoPos})`);
  const [outL, inL] = S.layers.density;
  assert(Math.abs(outL._alphaScale - 0.5) < 1e-9, `出帧 alpha 0.5 (got ${outL._alphaScale})`);
  assert(Math.abs(inL._alphaScale - 0.5) < 1e-9, `入帧 alpha 0.5 (got ${inL._alphaScale})`);
  assert(getEl("evo-readout").textContent === "t+9h",
    `插值读数 t+9h (got ${getEl("evo-readout").textContent})`);
  assert(Number(getEl("evo-slider").value) === 0, "滑杆 = 出帧帧号 (floor)");

  // 再推进 450ms → 帧 1: 出帧=帧1 alpha 1, 入帧=帧2 alpha 0
  raf.cb(900);
  assert(Math.abs(S.evoPos - 1.0) < 1e-9, `900ms → pos 1.0 (got ${S.evoPos})`);
  assert(Number(getEl("evo-slider").value) === 1, "滑杆跟随帧");
  assert(getEl("evo-readout").textContent === "t+12h", "读数 t+12h");
  assert(outL._alphaScale === 1 && inL._alphaScale === 0,
    "整帧位置: 出帧全显, 入帧全隐");

  // 循环: 推进到 3 帧时长 → 回到 0
  raf.cb(2700);
  assert(S.evoPos < 1e-9, "末帧后回到 0 (循环)");

  // 停止 → rAF 取消, 吸附整数帧, 恢复单图层
  ctx.stopEvoPlayback();
  assert(S.evoPlaying === false, "stopEvoPlayback → 停止");
  assert(raf.cb === null, "rAF 回调已取消");
  assert(Number.isInteger(S.evoFrame), "停止后吸附整数帧");
  assert(!Array.isArray(S.layers.density), "停止后恢复单图层渲染");

  // 手动拖帧 = 暂停播放 + 同步连续位置
  ctx.startEvoPlayback();
  getEl("evo-slider").oninput({ target: { value: "2" } });
  assert(S.evoPlaying === false, "手动拖帧 → 暂停播放");
  assert(S.evoFrame === 2 && S.evoPos === 2, "拖帧设置帧号并同步 evoPos");
  assert(raf.cb === null, "拖帧后 rAF 已取消");

  // 关闭演化开关 = 停止播放
  ctx.startEvoPlayback();
  getEl("evo-toggle").onchange({ target: { checked: false } });
  assert(S.evoPlaying === false, "关闭演化层 → 停止播放");
  assert(raf.cb === null, "关层后 rAF 已取消");
}

// 8. 演化播放速度档位 + 等值线缓存
console.log("\n[evo speed + contour cache]");
{
  const S = new Script("S").runInContext(ctx);

  // evoFrameLevels: 缓存命中返回同一对象, 层级数据非空
  S.evoCache = null;
  const lv1 = ctx.evoFrameLevels(0);
  const lv2 = ctx.evoFrameLevels(0);
  assert(lv1 === lv2, "帧等值线缓存命中 (同一对象)");
  assert(lv1.length === 8 && lv1[0].segs.length > 0, "层级数据含线段");

  // 2× 速度: 450ms 推进一整帧 (900/2)
  S.evoFrame = 0; // 复位 (上一节拖帧到 2)
  ctx.setEvoSpeed(2);
  assert(S.evoSpeed === 2, "setEvoSpeed(2) → evoSpeed=2");
  ctx.startEvoPlayback();
  raf.cb(0);
  raf.cb(450);
  assert(Math.abs(S.evoPos - 1.0) < 1e-9, `2×: 450ms → 一整帧 (got ${S.evoPos})`);

  // 播放中换速 0.5×: 实时生效, 无需重建 (rAF 读取 S.evoSpeed)
  ctx.setEvoSpeed(0.5);
  raf.cb(450 + 1800); // 1800ms @0.5× = 一整帧
  assert(Math.abs(S.evoPos - 2.0) < 1e-9, `0.5×: 1800ms → 再一整帧 (got ${S.evoPos})`);

  ctx.stopEvoPlayback();
  assert(raf.cb === null, "停止后 rAF 已取消");

  // 未播放时换速: 只记录速度
  ctx.setEvoSpeed(2);
  assert(S.evoSpeed === 2 && raf.cb === null, "未播放换速不启动循环");
  ctx.setEvoSpeed(1); // 复位
}

console.log("\n[parseObservationLines]");
{
  // CSV 行解析: ISO 时间 + 数值字段
  const obs = ctx.parseObservationLines(
    "2026-08-17T06:00:00Z, 122.10, 31.05, 12, 0.8\n" +
    "# 注释行跳过\n\n" +
    "2026-08-17T07:30:00Z, 122.30, 31.20, 0, 0.5"
  );
  assert(obs.length === 2, `2 条观测 (注释/空行跳过, got ${obs.length})`);
  assert(obs[0].lon === 122.1 && obs[0].lat === 31.05, "第 1 条坐标正确");
  assert(obs[0].count === 12 && obs[0].confidence === 0.8, "第 1 条 count/confidence 正确");
  assert(Number.isFinite(obs[0].t) && obs[0].t > 1e9, "ISO 时间 → unix 秒");
  assert(obs[1].count === 0, "count=0 合法 (无发现记录点)");

  // unix 秒时间直通
  const obs2 = ctx.parseObservationLines("1786000000, 122.0, 31.0, 3, 0.9");
  assert(obs2[0].t === 1786000000, "unix 秒时间直通");

  // 空输入 → 空批次 (无发现飞行合法)
  assert(ctx.parseObservationLines("").length === 0, "空输入 → 空批次");
  assert(ctx.parseObservationLines("  \n # only comment\n").length === 0, "纯注释 → 空批次");

  // JSON 直通 (服务端权威校验)
  const obsJson = ctx.parseObservationLines(JSON.stringify({
    schema: "flotsam.observations/v1",
    observations: [{ t: 1.0, lon: 122.0, lat: 31.0, count: 5, confidence: 0.7 }],
  }));
  assert(obsJson.length === 1 && obsJson[0].count === 5, "JSON 格式直通取 observations");

  // 错误路径: 行号定位
  const bad = (s) => {
    try { ctx.parseObservationLines(s); return null; }
    catch (e) { return e.message; }
  };
  assert(/第 2 行/.test(bad("1, 122, 31, 1, 0.5\n1, 122, 31")), "缺列 → 报第 2 行");
  assert(/纬度超出/.test(bad("1, 122, 95, 1, 0.5")), "纬度越界拒绝");
  assert(/非负整数/.test(bad("1, 122, 31, -2, 0.5")), "负 count 拒绝");
  assert(/非负整数/.test(bad("1, 122, 31, 1.5, 0.5")), "小数 count 拒绝");
  assert(/置信度超出/.test(bad("1, 122, 31, 1, 1.5")), "confidence 越界拒绝");
  assert(/时间无法解析/.test(bad("not-a-time, 122, 31, 1, 0.5")), "坏时间拒绝");
  assert(/observations 数组/.test(bad('{"schema": "x"}')), "JSON 缺 observations 拒绝");
}

console.log("\n[buildObservationPayload]");
{
  const p = ctx.buildObservationPayload(
    [{ t: 1, lon: 122, lat: 31, count: 2, confidence: 0.6 }],
    "长江口", "mission_plan.json"
  );
  assert(p.schema === "flotsam.observations/v1", "payload schema 正确");
  assert(p.n_observations === 1 && p.observations.length === 1, "计数与数组一致");
  assert(p.region === "长江口" && p.mission_plan_ref === "mission_plan.json", "区域/计划引用");
  assert(p.meta.source === "web_console", "meta 标注来源");
}

console.log("\n[describeJobStatus: 无 kind 按回放处理]");
{
  const d = ctx.describeJobStatus;
  let r = d({ status: "running", region: "yangtze", elapsed_s: 3.2 });
  assert(r.cls === "" && /进行中/.test(r.text) && /yangtze/.test(r.text), "running → 进行中 + 区域");
  r = d({ status: "done", run_key: "yangtze_20260817T060000Z", elapsed_s: 8.1 });
  assert(r.cls === "ok" && /回放完成/.test(r.text) && /yangtze_20260817T060000Z/.test(r.text), "done → ok + 新运行键");
  r = d({ status: "done", run_key: null, elapsed_s: 5 });
  assert(/未检出/.test(r.text), "done 无 run_key → 未检出");
  r = d({ status: "failed", error: "退出码 1" });
  assert(r.cls === "err" && /退出码 1/.test(r.text), "failed → err + 错误信息");
  r = d({ status: "idle" });
  assert(/无后台任务/.test(r.text), "idle → 无任务");
  r = d({ status: "weird" });
  assert(r.cls === "err" && /状态未知/.test(r.text), "未知状态 → err");
  r = d(null);
  assert(r.cls === "err", "null → err");
}

console.log("\n[describeJobStatus]");
{
  const d = ctx.describeJobStatus;
  // pipeline kind → "运行" 措辞
  let r = d({ kind: "pipeline", status: "running", region: "pearl", elapsed_s: 2.0 });
  assert(/运行进行中/.test(r.text) && /pearl/.test(r.text), "pipeline running → 运行进行中");
  r = d({ kind: "pipeline", status: "done", run_key: "pearl_20260817T080000Z", elapsed_s: 4.5 });
  assert(r.cls === "ok" && /运行完成/.test(r.text), "pipeline done → 运行完成");
  // replay kind → "回放" 措辞
  r = d({ kind: "replay", status: "running", region: "yangtze", elapsed_s: 1.0 });
  assert(/回放进行中/.test(r.text), "replay running → 回放进行中");
  r = d({ kind: "replay", status: "failed", error: "进程退出码 3" });
  assert(r.cls === "err" && /退出码 3/.test(r.text), "replay failed → err");
}

console.log("\n[describeDecisionTrace]");
{
  const d = ctx.describeDecisionTrace;
  // null / 无 rounds → null (旧版运行面板显示占位)
  assert(d(null) === null, "null 轨迹 → null");
  assert(d({ termination: "converged" }) === null, "缺 rounds → null");

  const trace = {
    schema: "flotsam.decision-trace/v1",
    mode: "simulation",
    termination: "converged",
    rounds: [
      { round: 0, n_sorties: 2, distance_km: 120.5, n_observations: 12,
        n_detected: 8, mass_covered: 0.4, converged: false, plateau: false },
      { round: 1, n_sorties: 2, distance_km: 90.0, n_observations: 10,
        n_detected: 6, mass_covered: 0.8, converged: true, plateau: false },
    ],
  };
  const r = d(trace);
  assert(r.termination === "达标收敛 CONVERGED", "converged → 达标收敛标签");
  assert(r.nRounds === 2, "轮次数 = 2");
  assert(r.finalMass === "80.0%", "末轮已确认质量 80.0%");
  assert(r.rounds[0].label === "R0" && r.rounds[1].label === "R1", "轮次标签 R0/R1");
  assert(r.rounds[0].distance === "121", "航程四舍五入 120.5 → 121");
  assert(r.rounds[0].status === "继续", "未收敛未平台期 → 继续");
  assert(r.rounds[1].status === "收敛", "converged 轮 → 收敛");

  // plateau / max_rounds 标签 + 轮次状态
  const plateau = d({ termination: "plateau",
    rounds: [{ round: 0, n_sorties: 1, distance_km: 50, n_observations: 3,
               n_detected: 1, mass_covered: 0.3, converged: false, plateau: true }] });
  assert(plateau.termination === "平台期停止 PLATEAU", "plateau → 平台期标签");
  assert(plateau.rounds[0].status === "平台期", "plateau 轮 → 平台期状态");
  const maxr = d({ termination: "max_rounds", rounds: [] });
  assert(maxr.termination === "轮数上限 MAX ROUNDS", "max_rounds → 轮数上限标签");
  assert(maxr.finalMass === "—", "空轮次 → 末轮质量 —");
  // 未知 termination 原样透传 (不吞掉未来版本的新枚举)
  const unknown = d({ termination: "budget_exhausted", rounds: [] });
  assert(unknown.termination === "budget_exhausted", "未知 termination 原样透传");
}

console.log("\n[describeSeasonalFate]");
{
  const d = ctx.describeSeasonalFate;
  // null / 缺字段 → null (面板占位)
  assert(d(null) === null, "null 载荷 → null");
  assert(d({ season_beached: {} }) === null, "缺 beaching_flux → null");
  assert(d({ beaching_flux: {} }) === null, "缺 season_beached → null");

  const sf = {
    monthly_beached: { "1": 0.0, "7": 0.8 },
    season_beached: { winter: 0.0, spring: 0.4, summer: 0.8, autumn: 0.5 },
    annual_beached: 0.425,
    seasonality_index: 0.707,
    peak_month: 7,
    beaching_flux: {
      annual: { north: 120.0, south: 1600.0 },
      peak_season: { north: "winter", south: "summer" },
      total_beached: 1600,
      outside_count: 0,
      conserved: true,
    },
    meta: { months: [1, 4, 7, 10], horizon_days: 30,
            honest_boundary: "first-harmonic seasonal wind parameterization" },
  };
  const r = d(sf);
  assert(r.seasons.length === 4, "四季行 = 4");
  assert(r.seasons[0].label === "冬 WINTER", "冬季标签");
  assert(r.seasons[2].pct === "80.0%", "夏季份额 80.0%");
  assert(r.seasons[2].bar === 80, "夏季条形宽 80");
  assert(r.seasons[0].bar === 0, "冬季条形宽 0");
  assert(r.annual === "42.5%", "年度均值 42.5%");
  assert(r.seasonality === "0.71", "季节性指数 0.71");
  assert(r.peakMonth === "7 月", "峰值月 7 月");
  assert(r.fluxRows.length === 2, "岸段行 = 2");
  const south = r.fluxRows.find((x) => x.seg === "south");
  assert(south.annual === "1600", "南段年化通量 1600");
  assert(south.peak === "夏 SUMMER", "南段峰值季 夏");
  const north = r.fluxRows.find((x) => x.seg === "north");
  assert(north.annual === "120", "北段年化通量 120");
  assert(north.peak === "冬 WINTER", "北段峰值季 冬");
  assert(r.conserved === true, "守恒 = 是");
  assert(r.totalBeached === 1600, "总搁浅 1600");
  assert(/first-harmonic/.test(r.note), "诚实边界透传");

  // 份额越界被条形 clamp 到 [0,100]
  const over = d({ season_beached: { summer: 1.5 },
                   beaching_flux: { annual: {}, conserved: false, total_beached: 0 } });
  assert(over.seasons[0].bar === 100, "份额 1.5 → 条形 clamp 100");
  assert(over.conserved === false, "conserved=false 透传");
}

console.log("\n[describeMultiyearFate]");
{
  const d = ctx.describeMultiyearFate;
  // null / 缺字段 → null (面板占位)
  assert(d(null) === null, "null 载荷 → null");
  assert(d({ annual_values: {} }) === null, "缺 climatology_mean → null");
  assert(d({ climatology_mean: 0.5 }) === null, "缺 annual_values → null");

  const my = {
    n_years: 4,
    climatology_mean: 0.4938,
    sem: 0.2469,
    std: 0.4938,
    interannual_cv: 1.0002,
    quantiles: { "0.05": 0.0, "0.50": 0.4875, "0.95": 1.0 },
    interval: [0.0, 1.0],
    annual_values: { "2000": 0.0, "2001": 0.0, "2002": 0.975, "2003": 1.0 },
    extreme_years: { max: 2003, min: 2000 },
    monthly_climatology: { "1": { mean: 0.4938, min: 0.0, max: 1.0 } },
    meta: { months: [1], horizon_days: 30, eps: 0.6,
            honest_boundary: "pseudo-random interannual modulation" },
  };
  const r = d(my);
  assert(r.nYears === 4, "年数 4");
  assert(r.mean === "49.4%", "气候态均值 49.4%");
  assert(r.sem === "±24.7%", "SEM ±24.7%");
  assert(r.cv === "1.00", "年际 CV 1.00");
  assert(r.interval === "0.0%–100.0%", "区间 0.0%–100.0%");
  assert(r.rows.length === 4, "逐年行 = 4");
  assert(r.rows[0].year === 2000 && r.rows[0].pct === "0.0%", "2000 行 0.0%");
  assert(r.rows[3].year === 2003 && r.rows[3].pct === "100.0%", "2003 行 100.0%");
  assert(r.rows[3].bar === 100, "2003 条形宽 100");
  assert(r.rows[2].pct === "97.5%", "2002 行 97.5%");
  assert(r.quantileRows.length === 3, "分位行 = 3");
  assert(r.quantileRows[1].q === "q0.50" && r.quantileRows[1].pct === "48.8%",
         "中位数行 q0.50 48.8%");
  assert(r.extremeMax === "2003" && r.extremeMin === "2000", "极端年透传");
  assert(/pseudo-random/.test(r.note), "诚实边界透传");

  // 份额越界被条形 clamp; 缺 interval/极端年 → 占位
  const over = d({ climatology_mean: 0.5, sem: 0, interannual_cv: 0,
                   annual_values: { "2000": 1.5 }, quantiles: {} });
  assert(over.rows[0].bar === 100, "份额 1.5 → 条形 clamp 100");
  assert(over.interval === "—", "缺 interval → —");
  assert(over.extremeMax === "—" && over.extremeMin === "—", "缺极端年 → —");
}

console.log("\n[describeMultiyearEnsemble]");
{
  const d = ctx.describeMultiyearEnsemble;
  // null / 缺字段 → null (面板占位)
  assert(d(null) === null, "null 载荷 → null");
  assert(d({ annual_median: {} }) === null, "缺 variance_ratio → null");
  assert(d({ variance_ratio: 0.5 }) === null, "缺 annual_median → null");

  const e = {
    n_years: 3,
    n_members: 4,
    annual_median: { "2000": 0.1, "2001": 0.5, "2002": 0.9 },
    annual_q: {
      "2000": { "0.25": 0.05, "0.75": 0.15 },
      "2001": { "0.25": 0.4, "0.75": 0.6 },
      "2002": { "0.25": 0.85, "0.75": 0.95 },
    },
    interannual_var: 0.1067,
    param_var: 0.0033,
    variance_ratio: 0.97,
    dominant_source: "interannual",
    meta: { months: [1, 7], eps: 0.4,
            honest_boundary: "members perturb windage/diffusivity only " +
                             "(parameter uncertainty)" },
  };
  const r = d(e);
  assert(r.nYears === 3 && r.nMembers === 4, "年数/成员数透传");
  assert(r.ratioPct === "97%", "年际占比 97%");
  assert(r.ratioBar === 97, "年际占比条 97");
  assert(r.dominant === "年际主导 INTERANNUAL", "主导来源标签");
  assert(r.interannualVar === "0.1067", "年际方差格式");
  assert(r.paramVar === "0.0033", "参数方差格式");
  assert(r.rows.length === 3, "逐年行 = 3");
  assert(r.rows[1].pct === "50.0%", "2001 中位 50.0%");
  assert(r.rows[1].iqr === "40.0%–60.0%", "2001 IQR 40-60%");
  assert(r.rows[2].bar === 90, "2002 条形宽 90");
  assert(/parameter uncertainty/.test(r.note), "诚实边界透传");

  // 参数主导标签 + 缺 annual_q → IQR 占位
  const p = d({ annual_median: { "2000": 0.5 }, variance_ratio: 0.2,
                dominant_source: "parameter", annual_q: {} });
  assert(p.dominant === "参数主导 PARAMETER", "参数主导标签");
  assert(p.rows[0].iqr === "—%–—%", "缺分位 → IQR 占位");
  // 无显著不确定性
  const n = d({ annual_median: { "2000": 0.5 }, variance_ratio: 0,
                dominant_source: "none" });
  assert(n.dominant === "无显著不确定性 NONE", "none 标签");
}

console.log("\n[describeTrendFate]");
{
  const d = ctx.describeTrendFate;
  // null / 缺字段 → null (面板占位)
  assert(d(null) === null, "null 载荷 → null");
  assert(d({ annual_beached_by_year: {} }) === null, "缺 trend_slope → null");
  assert(d({ trend_slope: 0.01 }) === null, "缺 annual_beached_by_year → null");

  const t = {
    n_years: 6,
    annual_beached_by_year: { "2001": 0.0, "2002": 0.0, "2003": 0.0,
                              "2004": 0.0, "2005": 0.033, "2006": 0.283 },
    trend_slope: 0.0433,
    trend_direction: "worsening",
    interannual_cv: 0.9,
    extreme_years: { max: 2006, min: 2001 },
    meta: { months: [7], trend: 0.12,
            honest_boundary: "trend is a prescribed linear parameterization" },
  };
  const r = d(t);
  assert(r.nYears === 6, "年数 6");
  assert(r.slopePctPerYr === "4.33%/年", "斜率 4.33%/年");
  assert(r.direction === "恶化 WORSENING", "恶化标签");
  assert(r.cv === "0.90", "年际 CV 0.90");
  assert(r.rows.length === 6, "逐年行 = 6");
  assert(r.rows[0].pct === "0.0%", "2001 行 0.0%");
  assert(r.rows[5].pct === "28.3%", "2006 行 28.3%");
  assert(Math.abs(r.rows[5].bar - 28.3) < 1e-9, "2006 条形宽 28.3");
  assert(/linear/.test(r.note), "诚实边界透传");

  // 缓解/平稳标签
  const imp = d({ annual_beached_by_year: { "2000": 0.5 },
                  trend_slope: -0.02, trend_direction: "improving" });
  assert(imp.direction === "缓解 IMPROVING", "缓解标签");
  const flat = d({ annual_beached_by_year: { "2000": 0.5 },
                   trend_slope: 0.0, trend_direction: "flat" });
  assert(flat.direction === "平稳 FLAT", "平稳标签");
  assert(flat.slopePctPerYr === "0.00%/年", "零斜率格式");
}

console.log("\n[describeTrendSlopeMap]");
{
  const d = ctx.describeTrendSlopeMap;
  // null / 缺字段 → null (面板占位)
  assert(d(null) === null, "null 载荷 → null");
  assert(d({ n_worsening: 1 }) === null, "缺 n_improving → null");
  assert(d({ n_improving: 0 }) === null, "缺 n_worsening → null");

  const s = {
    n_worsening: 3,
    n_improving: 1,
    worst_cell: { lon: 123.0, lat: 31.5, slope: 2.17 },
    max_slope: 2.17,
    min_slope: -0.5,
    mean_nonzero_slope: 0.8,
    conserved: true,
    lon: [120, 121, 122],
    lat: [29, 30, 31],
    meta: { trend: 0.12,
            honest_boundary: "per-cell slope is descriptive least squares" },
  };
  const r = d(s);
  assert(r.nWorsening === 3, "恶化格 3");
  assert(r.nImproving === 1, "缓解格 1");
  assert(r.worstCell === "(123.00, 31.50) 2.17 粒/年²", "最恶化格格式");
  assert(r.maxSlope === "2.17", "最大斜率格式");
  assert(r.minSlope === "-0.50", "最小斜率格式");
  assert(r.meanNonzero === "0.80", "非零均值格式");
  assert(r.conserved === true, "守恒 = 是");
  assert(/least squares/.test(r.note), "诚实边界透传");

  // 无恶化格 → worst_cell 占位
  const none = d({ n_worsening: 0, n_improving: 0, worst_cell: null,
                   max_slope: 0, min_slope: 0, conserved: true });
  assert(none.worstCell === "—", "无最恶化格 → —");
  assert(none.conserved === true, "守恒透传");
}

console.log("\n[describeTrendFluxSlope]");
{
  const d = ctx.describeTrendFluxSlope;
  // null / 缺字段 → null (面板占位)
  assert(d(null) === null, "null 载荷 → null");
  assert(d({}) === null, "缺 slope → null");

  const f = {
    slope: { north: 28.46, south: 0.0 },
    worst_segment: "north",
    annual_flux_by_year: {
      north: { "2001": 0, "2005": 12, "2006": 192 },
      south: { "2001": 0, "2005": 0, "2006": 0 },
    },
    conserved: true,
    meta: { trend: 0.12,
            honest_boundary: "per-segment slope is descriptive least squares" },
  };
  const r = d(f);
  assert(r.rows.length === 2, "岸段行 = 2");
  const north = r.rows.find((x) => x.seg === "north");
  const south = r.rows.find((x) => x.seg === "south");
  assert(north.label === "北段 NORTH", "北段标签");
  assert(north.slope === "28.46", "北段斜率 28.46");
  assert(north.worst === true, "北段为最恶化段");
  assert(south.slope === "0.00", "南段斜率 0.00");
  assert(south.worst === false, "南段非最恶化段");
  assert(r.worstSegment === "north", "最恶化段 north");
  assert(r.conserved === true, "守恒 = 是");
  assert(/least squares/.test(r.note), "诚实边界透传");

  // 无最恶化段 → 占位
  const none = d({ slope: { north: 0, south: 0 }, worst_segment: null,
                   conserved: true });
  assert(none.worstSegment === "—", "无最恶化段 → —");
  assert(none.rows.every((x) => x.worst === false), "无段标记 worst");
}

console.log("\n[describeTrendBasinSlope]");
{
  const d = ctx.describeTrendBasinSlope;
  // null / 缺字段 → null (面板占位)
  assert(d(null) === null, "null 载荷 → null");
  assert(d({}) === null, "缺 slope → null");

  const f = {
    slope: {
      "north_sea→outside": 0.128571,
      "north_sea→north_sea": -0.128571,
      "north_sea→exited": 0.0,
    },
    strengthening_pairs: ["north_sea→outside"],
    weakening_pairs: ["north_sea→north_sea"],
    worst_pair: "north_sea→outside",
    dominant_dest_shift: {
      north_sea: { first_year_dest: "north_sea", last_year_dest: "outside",
                   shifted: true },
    },
    conserved: true,
    meta: { trend: 0.12,
            honest_boundary: "per-pair slope is descriptive least squares" },
  };
  const r = d(f);
  assert(r.rows.length === 3, "输运对行 = 3");
  // 行按斜率降序
  assert(r.rows[0].pair === "north_sea→outside", "首行 = 最强增强对");
  assert(r.rows[0].slope === "0.1286", "最强增强斜率 0.1286");
  assert(r.rows[0].tag === "↑增强", "增强标签");
  assert(r.rows[0].worst === true, "worst 标记");
  assert(r.rows[1].pair === "north_sea→exited", "次行 = 平对");
  assert(r.rows[1].tag === "·平", "平标签");
  assert(r.rows[2].pair === "north_sea→north_sea", "末行 = 减弱对");
  assert(r.rows[2].slope === "-0.1286", "减弱斜率 -0.1286");
  assert(r.rows[2].tag === "↓减弱", "减弱标签");
  assert(r.worstPair === "north_sea→outside", "最强增强对");
  assert(r.nStrengthening === 1, "增强对数 = 1");
  assert(r.nWeakening === 1, "减弱对数 = 1");
  assert(r.shifts.length === 1, "翻转行 = 1");
  assert(r.shifts[0].origin === "north_sea", "翻转 origin");
  assert(r.shifts[0].from === "north_sea", "翻转首年去向");
  assert(r.shifts[0].to === "outside", "翻转末年去向");
  assert(r.shifts[0].shifted === true, "翻转标记");
  assert(r.conserved === true, "守恒 = 是");
  assert(/least squares/.test(r.note), "诚实边界透传");

  // 无 worst_pair / 无翻转 → 占位
  const none = d({ slope: { "a→b": 0 }, worst_pair: null,
                   dominant_dest_shift: {}, conserved: true });
  assert(none.worstPair === "—", "无最强增强对 → —");
  assert(none.shifts.length === 0, "无翻转行");
  assert(none.rows[0].tag === "·平", "零斜率 → 平");
}

console.log("\n[describeReturnPeriodRisk]");
{
  const d = ctx.describeReturnPeriodRisk;
  // null / 缺字段 → null (面板占位)
  assert(d(null) === null, "null 载荷 → null");
  assert(d({}) === null, "缺 return_levels → null");

  const f = {
    return_levels: { "2": 0.42, "5": 0.58, "10": 0.66, "20": 0.71 },
    extrapolated: { "2": false, "5": false, "10": true, "20": true },
    exceedance_prob_by_year: { "2000": 0.5, "2001": 0.83, "2002": 0.17 },
    observed_max: 0.63,
    worst_year: 2001,
    n_years: 6,
    meta: { honest_boundary: "empirical quantiles of the deterministic sample" },
  };
  const r = d(f);
  assert(r.rows.length === 4, "重现期行 = 4");
  // 行按 T 升序
  assert(r.rows[0].t === "2", "首行 T=2");
  assert(r.rows[0].label === "2 年一遇", "T=2 标签");
  assert(r.rows[0].level === "42.0", "T=2 水平 42.0%");
  assert(r.rows[0].extrap === false, "T=2 样本内");
  assert(r.rows[0].tag === "样本内", "T=2 标签文本");
  assert(r.rows[2].t === "10", "第三行 T=10");
  assert(r.rows[2].extrap === true, "T=10 外推");
  assert(r.rows[2].tag === "外推", "T=10 标签文本");
  assert(r.rows[3].level === "71.0", "T=20 水平 71.0%");
  assert(r.exceed.length === 3, "超越概率行 = 3");
  // 超越概率行按年份升序
  assert(r.exceed[0].year === "2000", "超越首年 2000");
  assert(r.exceed[0].prob === "0.50", "2000 超越概率 0.50");
  assert(r.exceed[1].worst === true, "2001 为最差年");
  assert(r.exceed[0].worst === false, "2000 非最差年");
  assert(r.observedMax === "63.0", "观测最大 63.0%");
  assert(r.worstYear === "2001", "最差年 2001");
  assert(r.nYears === 6, "样本 6 年");
  assert(/quantiles/.test(r.note), "诚实边界透传");

  // 缺 worst_year / observed_max → 占位
  const none = d({ return_levels: { "2": 0.1 }, extrapolated: {},
                   exceedance_prob_by_year: {}, n_years: 1 });
  assert(none.observedMax === "—", "无观测最大 → —");
  assert(none.worstYear === "—", "无最差年 → —");
  assert(none.exceed.length === 0, "无超越概率行");
}

console.log("\n[describeTransportEntropy]");
{
  const d = ctx.describeTransportEntropy;
  // null / 缺字段 → null (面板占位)
  assert(d(null) === null, "null 载荷 → null");
  assert(d({}) === null, "缺 entropy_by_origin → null");

  const f = {
    entropy_by_origin: { nw: 1.011, sw: 0.0, ne: 0.5 },
    normalized_by_origin: { nw: 1.0, sw: 0.0, ne: 0.5 },
    n_active_dests_by_origin: { nw: 2, sw: 1, ne: 2 },
    most_predictable_origin: "sw",
    least_predictable_origin: "nw",
    meta: { base: 2,
            honest_boundary: "Shannon entropy of the transport-fraction matrix" },
  };
  const r = d(f);
  assert(r.rows.length === 3, "origin 行 = 3");
  // 行按熵升序 (最可预测在前)
  assert(r.rows[0].origin === "sw", "首行 = 最可预测 (熵最低)");
  assert(r.rows[0].entropy === "0.000", "sw 熵 0.000");
  assert(r.rows[0].normalized === "0.00", "sw 归一 0.00");
  assert(r.rows[0].most === true, "sw 最可预测标记");
  assert(r.rows[0].tag === "最可预测", "sw 标签");
  assert(r.rows[1].origin === "ne", "次行 = ne");
  assert(r.rows[1].entropy === "0.500", "ne 熵 0.500");
  assert(r.rows[1].tag === "", "ne 无标签");
  assert(r.rows[2].origin === "nw", "末行 = 最弥散 (熵最高)");
  assert(r.rows[2].entropy === "1.011", "nw 熵 1.011");
  assert(r.rows[2].least === true, "nw 最弥散标记");
  assert(r.rows[2].tag === "最弥散", "nw 标签");
  assert(r.mostPredictable === "sw", "最可预测 origin");
  assert(r.leastPredictable === "nw", "最弥散 origin");
  assert(r.base === 2, "对数底 2");
  assert(/Shannon/.test(r.note), "诚实边界透传");

  // 缺 most/least → 占位
  const none = d({ entropy_by_origin: { a: 0.3 },
                   normalized_by_origin: { a: 0.3 }, meta: {} });
  assert(none.mostPredictable === "—", "无最可预测 → —");
  assert(none.leastPredictable === "—", "无最弥散 → —");
  assert(none.base === 2, "缺 base 默认 2");
}

console.log("\n[describeEntropyTrend]");
{
  const d = ctx.describeEntropyTrend;
  // null / 缺字段 → null (面板占位)
  assert(d(null) === null, "null 载荷 → null");
  assert(d({}) === null, "缺 entropy_slope → null");

  const f = {
    entropy_by_year: {
      "2001": { north_sea: 0.0 }, "2002": { north_sea: 0.0 },
      "2003": { north_sea: 0.353 }, "2004": { north_sea: 0.687 },
    },
    entropy_slope: { north_sea: 0.231348, south_sea: 0.0,
                     east_sea: -0.05 },
    most_dispersing_origin: "north_sea",
    conserved: true,
    meta: { base: 2,
            honest_boundary: "entropy slope is descriptive least squares" },
  };
  const r = d(f);
  assert(r.rows.length === 3, "origin 行 = 3");
  // 行按斜率降序
  assert(r.rows[0].origin === "north_sea", "首行 = 最趋弥散");
  assert(r.rows[0].slope === "0.2313", "north_sea 斜率 0.2313");
  assert(r.rows[0].tag === "↑趋弥散", "趋弥散标签");
  assert(r.rows[0].most === true, "most 标记");
  assert(r.rows[1].origin === "south_sea", "次行 = south_sea");
  assert(r.rows[1].tag === "·稳定", "零斜率 → 稳定");
  assert(r.rows[2].origin === "east_sea", "末行 = east_sea");
  assert(r.rows[2].slope === "-0.0500", "east_sea 斜率 -0.0500");
  assert(r.rows[2].tag === "↓趋集中", "趋集中标签");
  assert(r.years.length === 4, "年数 = 4");
  assert(r.years[0] === "2001", "首年 2001");
  assert(r.mostDispersing === "north_sea", "最趋弥散 origin");
  assert(r.conserved === true, "守恒 = 是");
  assert(r.base === 2, "对数底 2");
  assert(/least squares/.test(r.note), "诚实边界透传");

  // 无 most_dispersing → 占位
  const none = d({ entropy_slope: { a: 0 }, entropy_by_year: {},
                   most_dispersing_origin: null, conserved: true });
  assert(none.mostDispersing === "—", "无最趋弥散 → —");
  assert(none.rows[0].tag === "·稳定", "零斜率 → 稳定");
}

console.log("\n[describeEvidenceChain]");
{
  const d = ctx.describeEvidenceChain;
  // null / 缺关键字段 → null (面板占位, 不虚构)
  assert(d(null) === null, "null 链 → null");
  assert(d({}) === null, "缺 zone → null");
  assert(d({ zone: {} }) === null, "缺 run → null");

  const chain = {
    zone: { zone_id: 0, lon: 122.2, lat: 31.15, mass_fraction: 0.348,
            confidence: 0.8, n_cells: 5, drift_km: 6.2, horizon_h: 12 },
    run: { run_key: "yangtze_20260825T010429Z", region_name: "长江口—杭州湾海域",
           generated_at: "2026-08-25T01:04:29Z",
           forcing: { current_source: "hycom", wind_source: "era5" } },
    rounds: [
      { round: 1, n_sorties: 2, n_observations: 79, n_detected: 114,
        mass_covered: 0.4136, converged: false, plateau: false },
      { round: 2, n_sorties: 2, n_observations: 68, n_detected: 101,
        mass_covered: 0.835, converged: false, plateau: false },
      { round: 3, n_sorties: 2, n_observations: 44, n_detected: 76,
        mass_covered: 0.9778, converged: true, plateau: false },
    ],
    attribution: null, // 未开 --attribute-source → 如实缺位
    observation_sources: { drone: 191, satellite: 0, unattributed: 0, total: 191 },
  };
  const r = d(chain);
  assert(r.zoneLabel === "Z0", "zone 标签 Z0");
  assert(r.zonePos === "122.20E, 31.15N", "zone 坐标格式");
  assert(r.mass === "34.8%", "质量占比 34.8%");
  assert(r.conf === "0.80", "置信度 0.80");
  assert(r.region === "长江口—杭州湾海域", "区域名透传");
  assert(r.nRounds === 3, "轮数 3");
  assert(r.convergedAt === 3, "第 3 轮收敛");
  assert(r.rounds[0].label === "R1", "轮次标签 R1");
  assert(r.rounds[0].mass === "41.4%", "轮次质量 41.4%");
  assert(r.rounds[0].obs === 79, "轮次观测数透传");
  assert(r.rounds[0].sorties === 2, "轮次架次透传 (CA4 round 归属)");
  assert(r.attribution === "未溯源（该运行未开启 --attribute-source）", "归因缺位如实标注");
  assert(r.sources === "无人机 191 · 卫星 0 · 未署名 0", "观测源构成");
  assert(r.sourcesDrone === 191, "drone 观测计数");

  // 带归因: 主导源 + 份额
  const withAttr = JSON.parse(JSON.stringify(chain));
  withAttr.attribution = {
    dominant_source: "长江口", source_labels: ["长江口", "苏北口"],
    fractions: [0.7, 0.2], unattributed: 0.1,
  };
  const r2 = d(withAttr);
  assert(r2.attribution === "长江口 70% · 苏北口 20% · 未归因 10%", "多源份额渲染");

  // 旧产物: rounds 空 → 仍可渲染 (占位轮次), sources 缺 → —
  const old = { zone: chain.zone, run: chain.run, rounds: [],
    attribution: null, observation_sources: null };
  const r3 = d(old);
  assert(r3.nRounds === 0, "无轮次 → 0 (如实)");
  assert(r3.sources === "观测源未归档（旧版运行）", "无源构成 → 占位");
}

console.log("\n[describeAisIntersection]");
{
  const d = ctx.describeAisIntersection;
  // null / 缺字段 → null (面板占位)
  assert(d(null) === null, "null 载荷 → null");
  assert(d({}) === null, "缺 verdict → null");

  // no_contact → 如实 (不虚构船)
  const nc = d({ verdict: "no_contact", n_ships: 0, n_ships_input: 3,
    proximity_km: 5, ships: [] });
  assert(nc.verdictLabel === "无接触 NO CONTACT", "no_contact 标签");
  assert(nc.note === "3 艘船均未在溯源锥接触半径内出现", "no_contact 注记");
  assert(nc.ships.length === 0, "空船清单");

  // contact → 逐船渲染 (奉献度降序已由后端保证)
  const c = d({ verdict: "contact", n_ships: 2, n_ships_input: 5,
    proximity_km: 5, t_window: [1420761600, 1420848000],
    ships: [
      { mmsi: 412556688, n_contacts: 7, proximity_score: 0.691,
        min_distance_km: 0.58, mean_speed_ms: 0.32,
        first_contact_t: 1420812000, last_contact_t: 1420833600 },
      { mmsi: 999888777, n_contacts: 2, proximity_score: 0.12,
        min_distance_km: 3.2, mean_speed_ms: 4.5,
        first_contact_t: 1420770000, last_contact_t: 1420780000 },
    ] });
  assert(c.verdictLabel === "接触 CONTACT", "contact 标签");
  assert(c.note === "5 艘中 2 艘曾出现在溯源锥接触半径内（排查线索，非执法证据）",
    "contact 注记含诚实边界");
  assert(c.ships[0].mmsi === "412556688", "mmsi 字符串化");
  assert(c.ships[0].contacts === 7, "触点数透传");
  assert(c.ships[0].score === "0.691", "奉献度 3 位小数");
  assert(c.ships[0].dist === "0.58 km", "最近距离带单位");
  assert(c.ships[0].speed === "0.32 m/s", "航速带单位");
  assert(c.ships[1].score === "0.120", "次船奉献度补零");
  // 首触时刻 ISO 渲染
  assert(/^\d{2}:\d{2} \d{2}:\d{2}/.test(c.ships[0].first) === false,
    "首触时刻为短日期格式 (不含秒)");
  assert(c.ships[0].first.length > 0, "首触时刻非空");
}

console.log("\n[obsRoundClass: 观测自带的轮次/来源标注]");
{
  const f = ctx.obsRoundClass;
  // 服务端标注 (report._write_manifest) 优先于任何推算
  assert(
    f({ drone_id: 0, round: 2, source: "drone" }, 4) === "r2",
    "自带 round 优先于 id 推算"
  );
  assert(
    f({ drone_id: 5, round: 1, source: "drone" }, 4) === "r1",
    "round=1 不被 id 覆盖"
  );
  // 卫星契约 (W11): 标注与旧 -100 常量都认
  assert(
    f({ drone_id: -100, round: null, source: "satellite" }, 4) === "satellite",
    "source=satellite → satellite 类"
  );
  assert(f({ drone_id: -100 }, 4) === "satellite", "-100 → satellite (旧归档)");
  assert(
    f({ drone_id: -1, round: null, source: "unattributed" }, 4) === "unattributed",
    "未署名 → unattributed"
  );
  // 旧归档 (无 round/source): 按跨轮全局唯一 id 约定回退
  assert(f({ drone_id: 0 }, 2) === "r1", "回退: 0//2 → r1");
  assert(f({ drone_id: 2 }, 2) === "r2", "回退: 2//2 → r2");
  assert(f({ drone_id: 5 }, 2) === "r3", "回退: 5//2 → r3");
  assert(f({ drone_id: 3 }, 3) === "r2", "回退: 3//3 → r2 (三机队)");
  assert(f({ drone_id: 0 }, 0) === "unattributed", "回退: 无每轮机数 → unattributed");
  assert(f(null, 2) === "unattributed", "null → unattributed");
}
console.log("\n[timelineRoundSpans CA9]");
{
  const f = ctx.timelineRoundSpans;
  // null / 空 → 空数组 (面板占位)
  assert(Array.isArray(f(null)) && f(null).length === 0, "null sorties → []");
  assert(f([]).length === 0, "空 sorties → []");
  // 两个轮次的 sortie (round 字段, CA4): 求时间区间
  const sorties = [
    { t_start: 100, t_end: 200, round: 1 },
    { t_start: 150, t_end: 260, round: 1 },
    { t_start: 300, t_end: 400, round: 2 },
  ];
  const spans = f(sorties, 100, 400);
  assert(spans.length === 2, "两轮 → 两段");
  assert(spans[0].round === 1, "首段 round=1");
  assert(spans[0].left === 0, "R1 起点 = 时间轴 0%");
  assert(Math.abs(spans[0].right - (260 - 100) / (400 - 100)) < 1e-9, "R1 终点 160/300");
  assert(Math.abs(spans[1].left - (300 - 100) / 300) < 1e-9, "R2 起点 200/300");
  assert(spans[1].right === 1, "R2 终点 = 100%");
  // 无 round 字段 (旧产物): 整段归"未标注", 不虚构轮次
  const old = [{ t_start: 0, t_end: 100 }];
  const o = f(old, 0, 100);
  assert(o.length === 1 && o[0].round === null, "无 round → 单段 round=null");
  assert(o[0].left === 0 && o[0].right === 1, "无 round 覆盖全轴");
}

console.log("\n[refineField 概率场加密]");
{
  const lon = [121, 122, 123], lat = [30, 31, 32];
  const vals = [[0, 0, 0], [0, 4, 0], [0, 0, 0]];
  const fine = ctx.refineField(lon, lat, vals);
  assert(fine.values.length === 13 && fine.values[0].length === 13, "3×3 加密 6 倍 → 13×13");
  let vmax = 0, at = null;
  fine.values.forEach((row, j) => row.forEach((v, i) => { if (v > vmax) { vmax = v; at = [i, j]; } }));
  // 行按墨卡托重采样后不一定正好落在 31°N 上, 峰略低于 1
  assert(vmax > 0.98 && vmax <= 1, `值按峰值归一 (峰 ${vmax.toFixed(4)} ≈ 1)`);
  assert(Math.abs(fine.lon[at[0]] - 122) < 1e-9, "峰的经度不变 (122°E)");
  assert(Math.abs(fine.lat[at[1]] - 31) < 0.1, "峰的纬度在一个细格内 (31°N)");
  assert(Math.abs(fine.lat[0] - 30) < 1e-9 && Math.abs(fine.lat[12] - 32) < 1e-9, "纬度边界保持 30–32");
  // 墨卡托等距: 高纬一侧的纬度步长更小
  assert(fine.lat[1] - fine.lat[0] > fine.lat[12] - fine.lat[11], "行按墨卡托 y 等距 (北侧纬度步长更小)");
  assert(fine.isolines.length === 3 && fine.isolines[1].segs.length > 0, "三条等值线, 40% 那条有线段");
  assert(ctx.refineField(lon, lat, vals) === fine, "同一 values 数组命中缓存");
  assert(ctx.refineField(lon, lat, [[0, 0, 0], [0, 0, 0], [0, 0, 0]]) === null, "全零场 → null (不画)");
  // 纬度降序的网格也要得到同样的边界
  const flip = ctx.refineField(lon, [32, 31, 30], [[0, 0, 0], [0, 4, 0], [0, 0, 0]]);
  assert(flip.latMin === 30 && flip.latMax === 32, "纬度降序网格: 边界仍是 30–32");
}

console.log("\n[evidenceFacts 证据等级]");
{
  const f = ctx.evidenceFacts;
  const evo48 = { time_h: [6, 48] }, evo72 = { time_h: [6, 72] };
  const real = f({ forcing: { current_source: "hycom", wind_source: "era5" } }, { mode: "simulation" }, evo48);
  assert(real.level === "real", "HYCOM+ERA5 + 仿真巡测 → real");
  assert(real.rows[0].tone === "ok" && real.rows[1].tone === "warn", "强迫场 ok, 观测 warn (仿真)");
  assert(real.rows[2].tone === "warn", "区域评分一行始终 warn (注册河口没有技巧评分)");
  assert(real.rows[3].tone === "ok", "48 h 在已评分窗口内");
  const demo = f({ forcing: { current_source: "ecco", wind_source: "climate" } }, null, evo48);
  assert(demo.level === "demo" && demo.rows[0].tone === "warn", "样例流场 + 气候态风 → demo");
  const clim = f({ forcing: { current_source: "hycom", wind_source: "climate" } }, null, evo48);
  assert(clim.level === "demo", "真实洋流 + 气候态风 仍算 demo");
  const obs = f({ forcing: { current_source: "hycom", wind_source: "era5" } }, { mode: "replay" }, evo48);
  assert(obs.level === "observed" && obs.rows[1].tone === "ok", "回放上传观测 → observed");
  const long = f({ forcing: { current_source: "hycom", wind_source: "era5" } }, null, evo72);
  assert(long.rows[3].tone === "warn", "72 h → 外推警告");
  assert(f({}, null, null).rows.length === 3, "没有预报序列 → 不写时长那一行");
}

console.log("\n[evoTickLayout 时间轴刻度]");
{
  const f = ctx.evoTickLayout;
  assert(f([6], 48).ticks.length === 0, "单帧 → 无刻度");
  const a = f([6, 12, 18, 24, 30, 36, 42, 48], 48);
  assert(a.ticks.length === 8 && a.ticks[0].frac === 0 && a.ticks[7].frac === 1, "8 帧 → 8 个刻度, 首尾 0/1");
  assert(a.scoredFrac === 1, "末帧 48 h → 全程在已评分窗口");
  const b = f([0, 24, 48, 72, 96], 48);
  assert(Math.abs(b.scoredFrac - 0.5) < 1e-9, "0–96 h: 48 h 落在帧轴中点");
  const c = f([0, 36, 72], 48);
  assert(Math.abs(c.scoredFrac - (1 + 12 / 36) / 2) < 1e-9, "48 h 落在两帧之间时按帧内线性插值");
  const d = f(Array.from({ length: 40 }, (_, i) => i * 3), 48);
  assert(d.ticks.length <= 10 && d.ticks[d.ticks.length - 1].frac === 1, "40 帧抽稀到 ≤10 个刻度, 末帧保留");
  assert(f([60, 72], 48).scoredFrac === 0, "整段都超过 48 h → 已评分段长度 0");
}

console.log("\n[runLabel]");
{
  const a = ctx.runLabel({ key: "yangtze_20260907T143034Z", region: "长江口" });
  const b = ctx.runLabel({ key: "yangtze_20260907T140349Z", region: "长江口" });
  assert(a === "长江口 · 9月7日 14:30Z", `带时分: ${a}`);
  assert(a !== b, "同一天的两场运行标签不同");
  assert(ctx.runLabel({ key: "latest", region: "旧布局" }) === "旧布局", "无时间戳的键 → 只有区域名");
}


console.log("\n[panel skeleton: 归趋/趋势面板共用标记]");
{
  assert(
    ctx.panelHead("T") === '<div class="bt-attr-head">T</div>',
    "标题标记"
  );
  const row = ctx.panelRow({ label: "L", pct: "12%" });
  assert(
    row.includes('class="bt-attr-row"') && row.includes(">L<") && row.includes(">12%<"),
    "行: 标签 + 数值"
  );
  assert(!row.includes("bt-attr-bar"), "无 bar 时不画进度条");
  const barRow = ctx.panelRow({ label: "L", bar: 42, pct: "p" });
  assert(barRow.includes('style="width:42.0%"'), "空 bar 保留一位小数");
  const extraRow = ctx.panelRow({ label: "L", pct: "p", extra: "峰值 9" });
  assert(
    extraRow.indexOf("峰值 9") > extraRow.indexOf(">p<"),
    "extra 单元格在数值之后"
  );
  assert(ctx.panelNote("") === "", "无诚实边界 → 空串");
  assert(ctx.panelNote("x").includes("诚实边界: x"), "诚实边界标记");
  assert(ctx.panelSummary("s").includes('class="sf-summary"'), "摘要标记");
  assert(ctx.panelConserved("c").includes('class="sf-conserved"'), "守恒标记");
}


console.log("\n[analysis panel wiring]");
{
  // 十个分析面板的按钮都由 wireAnalysisPanels() 按注册表绑定
  const keys = ["sf", "my", "me", "tf", "ts", "tfs", "tbs", "rpr", "te", "et"];
  const wired = keys.filter((k) => typeof getEl(`${k}-run`).onclick === "function");
  assert(wired.length === 10, `十个分析面板按钮已绑定 (${wired.length})`);
  assert(
    keys.every((k) => getEl(`${k}-status`) && getEl(`${k}-body`)),
    "每个面板都有状态与正文元素"
  );
}


console.log("\n[layer registry: 图层名只有一处来源]");
{
  const slots = Object.keys(ctx.layerSlots()).sort();
  const defaults = Object.keys(ctx.layerDefaults()).sort();
  assert(JSON.stringify(slots) === JSON.stringify(defaults), "槽位与默认值键集一致");
  const expected = ["compare", "confidence", "density", "ensemble", "grid",
    "hotspots", "observations", "recovery", "sources", "tracks"];
  assert(JSON.stringify(slots) === JSON.stringify(expected), "注册表键集 = 十个图层");

  const dflt = ctx.layerDefaults();
  assert(dflt.density === true && dflt.recovery === true && dflt.sources === true,
    "默认可见: 概率/拦截区/释放源");
  assert(dflt.confidence === false && dflt.grid === false, "默认隐藏: 置信度/经纬网");

  // 开关面板由注册表生成: 有 label 的九项, 内部覆盖层 compare 不出现
  ctx.renderLayerToggles();
  const panel = ctx.document.getElementById("layer-toggles").innerHTML;
  for (const k of ["density", "confidence", "ensemble", "sources", "hotspots",
    "recovery", "tracks", "observations", "grid"]) {
    assert(panel.includes(`data-layer="${k}"`), `开关面板含 ${k}`);
  }
  assert(!panel.includes('data-layer="compare"'), "内部覆盖层 compare 不上开关面板");
  assert(/data-layer="density" checked/.test(panel), "默认可见的图层默认勾选");

  // 逐模式开关: 与拆分前的手写照旧一致, 未声明的模式为 null
  const forecast = ctx.layerModeVisibility("forecast");
  const expectForecast = {
    density: true, confidence: false, sources: true, hotspots: false,
    recovery: false, tracks: false, observations: false,
  };
  assert(JSON.stringify(forecast) === JSON.stringify(expectForecast),
    "forecast 模式可见性与拆分前一致");
  const verify = ctx.layerModeVisibility("verify");
  assert(verify.confidence === true && verify.tracks === true && verify.sources === false,
    "verify 模式: 开置信度+航迹, 关释放源");
  assert(ctx.layerModeVisibility("intercept").recovery === true, "intercept 开拦截区");
  assert(ctx.layerModeVisibility("outlook") === null, "outlook 无图层声明 → null");
  assert(ctx.layerModeVisibility("report") === null, "report 无图层声明 → null");

  // 每个模式列表里的键都必须是注册表里的图层
  const known = new Set(slots);
  for (const mode of ["forecast", "verify", "intercept", "trace"]) {
    for (const k of Object.keys(ctx.layerModeVisibility(mode) || {})) {
      assert(known.has(k), `${mode}.layers 的 ${k} 是已注册图层`);
    }
  }
}

console.log("\n[ui helpers: 模态/状态行/图标]");
{
  // 模态层: 只有 flex / none 两种态, 由 helper 决定
  ctx.openModal("run-overlay");
  assert(getEl("run-overlay").style.display === "flex", "openModal → flex");
  ctx.closeModal("run-overlay");
  assert(getEl("run-overlay").style.display === "none", "closeModal → none");

  // 行/按钮: 显示时恢复 CSS 默认 (空串), 隐藏 → none
  ctx.showEl("compare-clear", true);
  assert(getEl("compare-clear").style.display === "", "showEl(true) → 恢复默认");
  ctx.showEl("compare-clear", false);
  assert(getEl("compare-clear").style.display === "none", "showEl(false) → none");

  // 状态行: 文案 + 语气, 类名只有 helper 一处产生
  ctx.setStatus("run-status", "… 进行中");
  assert(getEl("run-status").textContent === "… 进行中", "setStatus 写文案");
  assert(getEl("run-status").className === "upload-status", "无语气 → 基础类名");
  ctx.setStatus("run-status", "✗ 失败", "err");
  assert(getEl("run-status").className === "upload-status err", "err 语气");
  ctx.setStatus("run-status", "✓ 完成", "ok");
  assert(getEl("run-status").className === "upload-status ok", "ok 语气");

  // play/pause 双图标互斥
  ctx.setPlayIcons("icon-play", "icon-pause", true);
  assert(getEl("icon-play").style.display === "none", "播放中: play 图标隐藏");
  assert(getEl("icon-pause").style.display === "block", "播放中: pause 图标显示");
  ctx.setPlayIcons("icon-play", "icon-pause", false);
  assert(getEl("icon-play").style.display === "block", "停止: play 图标显示");
  assert(getEl("icon-pause").style.display === "none", "停止: pause 图标隐藏");
}


console.log("\n[scoredHorizonH: 权威在服务端]");
{
  const f = ctx.scoredHorizonH;
  assert(f({ summary: { scored_horizon_h: 72 } }) === 72, "读清单下发的上限");
  assert(f({ summary: {} }) === 48, "旧归档无字段 → 兜底 48");
  assert(f(null) === 48, "无清单 → 兜底 48");
}
console.log(`\n== 结果: ${failures === 0 ? "全部通过" : failures + " 项失败"} ==`);
process.exit(failures === 0 ? 0 : 1);
