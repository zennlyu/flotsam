import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";

const JS_PATH = path.resolve(
  path.dirname(new URL(import.meta.url).pathname),
  "static/watershed.js"
);
const code = fs.readFileSync(JS_PATH, "utf8");

function makeSampleBundle() {
  return {
    watershed: {
      watershed_id: "test_ws_36km2",
      name: "Test Watershed 36km2",
      lon: [120.2, 120.21, 120.22],
      lat: [31.4, 31.41, 31.42],
      dem_m: [
        [30, 22, 18],
        [24, 15, 11],
        [16, 10, 6],
      ],
      landuse: [
        [1, 5, 2],
        [2, 1, 5],
        [3, 2, 1],
      ],
      prior_prob: [
        [0.12, 0.35, 0.04],
        [0.42, 0.51, 0.08],
        [0.05, 0.28, 0.19],
      ],
      reach_mask: [
        [-1, -1, -1],
        [-1, 0, -1],
        [-1, 0, 1],
      ],
      road_nodes: [{ node_id: "N0", lon: 120.2, lat: 31.42, kind: "depot" }],
      road_edges: [
        {
          u_lon: 120.2,
          u_lat: 31.42,
          v_lon: 120.21,
          v_lat: 31.41,
          truck_accessible: true,
        },
      ],
      reaches: [
        {
          reach_id: "R1",
          width_m: 12.0,
          lon: 120.21,
          lat: 31.41,
          cells: [
            [1, 1],
            [2, 1],
          ],
        },
      ],
    },
    lake: {
      name: "Test Lake",
      lon: [120.215, 120.225, 120.235],
      lat: [31.385, 31.395, 31.405],
      water_mask: [
        [0, 1, 1],
        [1, 1, 1],
        [1, 1, 0],
      ],
      particles: [
        { lon: 120.225, lat: 31.395, state: 0 },
        { lon: 120.232, lat: 31.4, state: 1 },
      ],
      floating_fraction: 0.25,
      beached_fraction: 0.75,
      hotspots: [
        {
          hotspot_id: 0,
          lon: 120.232,
          lat: 31.4,
          mass_fraction: 0.75,
          n_particles: 15,
          beached_fraction: 0.9,
        },
      ],
      usv_plan: {
        dock_lon: 120.225,
        dock_lat: 31.395,
        inlet_mass_t: 0.92,
        total_intercepted_t: 0.44,
        interception_pct: 47.8,
        estuary_residual_t: 0.48,
        total_cost: 295.0,
        routes: [
          {
            unit_id: "USV_1",
            visited_hotspots: [0],
            trips: [[0]],
            total_distance_km: 1.4,
            total_mass_intercepted_t: 0.44,
            total_time_h: 0.85,
            total_cost: 295.0,
            waypoint_coords: [
              [120.225, 31.395],
              [120.232, 31.4],
              [120.225, 31.395],
            ],
          },
        ],
      },
      animation: {
        times_h: [0, 24, 48],
        frames: [
          [[120.225, 31.395, 0]],
          [[120.228, 31.398, 0]],
          [
            [120.225, 31.395, 0],
            [120.232, 31.4, 1],
          ],
        ],
      },
      estuary_handover: {
        schema: "flotsam.release-source-handover/v1",
        outlet_reach_id: "R1",
        watershed_export_t: 0.92,
        usv_intercepted_t: 0.44,
        net_downstream_residual_t: 0.48,
      },
    },
    timeline: {
      t_min_h: -24,
      t_max_h: 48,
      phases: [
        { id: "prior_eig", start_h: -24, end_h: -18, label: "阶段一：EIG 高空无人机广域初筛" },
        { id: "dispatch", start_h: -14, end_h: -2, label: "阶段三：陆域清扫车与河道卡口协同施工" },
        { id: "storm_lake", start_h: 0, end_h: 48, label: "阶段五：48h 暴雨脉冲过境与水库 USV 巡收" },
      ],
      drone_tracks: [
        {
          sortie_id: "STAGE1_EIG",
          stage: 1,
          start_h: -24,
          end_h: -18,
          coords: [
            [120.2, 31.4],
            [120.21, 31.41],
          ],
        },
      ],
      truck_window: { start_h: -14, end_h: -2 },
      verify_h: -2,
    },
    survey: {
      stage1_cells: [
        [0, 1],
        [1, 1],
      ],
      stage2_cells: [[1, 1]],
      confirmed_sites: [
        {
          site_id: "S01",
          lon: 120.21,
          lat: 31.41,
          est_mass_t: 1.85,
          escape_risk: 0.82,
          target_reach_id: "R1",
          deadline_h: 9.0,
          is_false_alarm: false,
        },
      ],
    },
    joint_plan: {
      land_orders: [
        {
          order_id: "O01",
          site_id: "S01",
          assigned_unit_id: "TRUCK_1",
          est_mass_t: 1.85,
          mass_ci90_t: [1.3, 2.5],
          escape_risk: 0.82,
          arrival_h: 2.1,
        },
      ],
      interceptions: [
        {
          reach_id: "R1",
          device_type: "boom",
          expected_pass_t: 1.2,
          expected_intercept_t: 0.78,
          efficiency: 0.65,
          cost: 1200,
        },
      ],
    },
    route_polylines: [
      {
        coords: [
          [120.2, 31.42],
          [120.21, 31.41],
        ],
      },
    ],
    verifications: {
      verifications: [{ site_id: "S01", verified: true, removal_ratio: 0.96 }],
    },
    storm: {
      times_h: [0, 12, 24, 36, 48],
      precip_mm_h: [2, 28, 34, 8, 1],
      baseline_outlet_t: [0.1, 1.8, 3.2, 1.4, 0.4],
      joint_outlet_t: [0.05, 0.3, 0.6, 0.25, 0.08],
      reach_post_flux_t: [[0.05, 0.3, 0.6, 0.25, 0.08]],
    },
    summary: {
      budget_limit: 6500,
      physics_checks: {
        l1_mass_balance_err_t: 2.2e-15,
        l2_mass_balance_err_t: 3.1e-15,
      },
      perception: {
        n_false_confirmed_context: 1,
        n_false_confirmed_naive_global: 6,
        n_true_confirmed: 1,
        n_true_sites: 1,
      },
      verification: {
        n_passed: 1,
        n_checked: 1,
        n_flagged_fraud: 0,
      },
      strategies: {
        no_action: {
          river_reduction_pct: 0.0,
          total_cost: 0,
          utility_score: 0,
          post_plan_river_export_t: 5.2,
          baseline_river_export_t: 5.2,
          local_mass_cleared_t: 0.0,
          n_land_orders: 0,
          n_interceptions: 0,
        },
        end_of_pipe_only: {
          river_reduction_pct: 51.0,
          total_cost: 2400,
          utility_score: 210,
          post_plan_river_export_t: 2.55,
          baseline_river_export_t: 5.2,
          local_mass_cleared_t: 0.0,
          n_land_orders: 0,
          n_interceptions: 2,
        },
        naive_land_greedy: {
          river_reduction_pct: 61.5,
          total_cost: 5900,
          utility_score: 280,
          post_plan_river_export_t: 2.0,
          baseline_river_export_t: 5.2,
          local_mass_cleared_t: 2.1,
          n_land_orders: 2,
          n_interceptions: 0,
        },
        joint_milp_cvrp: {
          river_reduction_pct: 82.3,
          total_cost: 5600,
          utility_score: 420,
          post_plan_river_export_t: 0.92,
          baseline_river_export_t: 5.2,
          local_mass_cleared_t: 1.85,
          n_land_orders: 1,
          n_interceptions: 1,
        },
      },
    },
  };
}

function makeMockCtx(counters) {
  return {
    clearRect: () => {},
    setTransform: () => {},
    fillRect: () => {
      counters.fillRect += 1;
    },
    strokeRect: () => {
      counters.strokeRect += 1;
    },
    beginPath: () => {},
    moveTo: () => {},
    lineTo: () => {},
    stroke: () => {
      counters.stroke += 1;
    },
    fill: () => {
      counters.fill += 1;
    },
    arc: () => {},
    fillText: () => {
      counters.fillText += 1;
    },
    setLineDash: () => {},
    save: () => {},
    restore: () => {},
    translate: () => {},
    rotate: () => {},
    fillStyle: "",
    strokeStyle: "",
    lineWidth: 1,
    font: "",
  };
}

function makeEl(id, counters) {
  const listeners = {};
  const ctx = makeMockCtx(counters);
  const el = {
    id,
    value: "",
    href: "",
    download: "",
    textContent: "",
    innerHTML: "",
    disabled: false,
    checked: true,
    dataset: {},
    style: {},
    width: 380,
    height: 110,
    firstElementChild: { textContent: "" },
    parentElement: {
      getBoundingClientRect: () => ({ width: 800, height: 600, left: 0, top: 0 }),
    },
    getBoundingClientRect: () => ({ width: 800, height: 600, left: 0, top: 0 }),
    getContext: () => ctx,
    classList: {
      _set: new Set(),
      add(c) {
        this._set.add(c);
      },
      remove(c) {
        this._set.delete(c);
      },
    },
    addEventListener(type, fn) {
      listeners[type] = listeners[type] || [];
      listeners[type].push(fn);
    },
    async trigger(type, evt = {}) {
      for (const fn of listeners[type] || []) {
        await fn(evt);
      }
    },
  };
  return el;
}

const counters = { fillRect: 0, strokeRect: 0, stroke: 0, fill: 0, fillText: 0 };
const elements = new Map();
function getEl(id) {
  if (!elements.has(id)) elements.set(id, makeEl(id, counters));
  return elements.get(id);
}

const railButtons = ["coupled", "watershed", "lake"].map((mode) => {
  const b = makeEl(`rail-${mode}`, counters);
  b.dataset = { view: mode };
  if (mode === "coupled") b.classList.add("is-current");
  return b;
});

const sampleBundle = makeSampleBundle();

const sandbox = {
  console,
  Math,
  Number,
  Array,
  Set,
  Map,
  JSON,
  Promise,
  encodeURIComponent,
  window: {
    devicePixelRatio: 1,
    addEventListener: () => {},
  },
  document: {
    getElementById: getEl,
    querySelectorAll: (sel) => (sel === ".rail-step" ? railButtons : []),
  },
  fetch: async (url, opts = {}) => {
    if (url === "/api/watershed/runs") {
      return {
        ok: true,
        json: async () => ({
          runs: [
            {
              key: "sandbox_latest",
              watershed_id: "test_ws_36km2",
              river_reduction_pct: 82.3,
            },
          ],
        }),
      };
    }
    if (url.startsWith("/api/watershed/run/sandbox_latest/replay-detections")) {
      const body = JSON.parse(opts.body);
      assert.equal(body.detections.length, 1);
      return {
        ok: true,
        json: async () => ({
          ok: true,
          run_key: "sandbox_latest",
          n_observations: 1,
          n_confirmed: 1,
          plan: sampleBundle.joint_plan_replay || {
            river_reduction_pct: 79.4,
            total_cost: 3400,
            land_orders: sampleBundle.joint_plan.land_orders,
            interceptions: sampleBundle.joint_plan.interceptions,
          },
        }),
      };
    }
    if (url.startsWith("/api/watershed/run/sandbox_latest")) {
      return {
        ok: true,
        json: async () => sampleBundle,
      };
    }
    if (url === "/api/watershed/custom-graphs") {
      return {
        ok: true,
        json: async () => ({
          custom_graphs: [
            {
              custom_id: "demo_c",
              name: "自定义示例流域",
              watershed_source: "custom:demo_c",
              n_reaches: 5,
            },
          ],
        }),
      };
    }
    if (url === "/api/watershed/import-custom") {
      const body = JSON.parse(opts.body);
      assert.ok(body.watershed_id);
      return {
        ok: true,
        json: async () => ({
          ok: true,
          custom_id: body.watershed_id,
          watershed_source: `custom:${body.watershed_id}`,
          name: body.name,
          nlat: 32,
          nlon: 32,
          n_reaches: 6,
          n_road_nodes: 8,
        }),
      };
    }
    if (url === "/api/watershed/calibration-check") {
      return {
        ok: true,
        json: async () => ({
          abs_diff: 0.0083,
          reach_length_km: 12.0,
          eulerian_retained_frac: 0.45,
          mc_retained_frac: 0.44,
          honest_note: "B-grade tracer equivalence test",
        }),
      };
    }
    if (url === "/api/watershed/multiweek") {
      return {
        ok: true,
        json: async () => ({
          ok: true,
          tau_mae_initial_days: 13.5,
          tau_mae_final_days: 11.76,
          total_fraud_caught: 1,
          total_rework_recovered: 1,
          total_rebounds_detected: 2,
          storm_week_river_reduction_vs_passive_pct: 15.8,
          weekly_metrics: [
            {
              label: "W1",
              cost_yuan: 4100,
              fraud_caught: 0,
              river_export_t: 0.4,
              cleaned_t: 2.1,
              rebounds_detected: 0,
              tau_mae_days: 13.1,
            },
          ],
        }),
      };
    }
    throw new Error(`Unexpected fetch URL: ${url}`);
  },
};

vm.runInNewContext(code, sandbox);

// Wait for async initial loadRuns() and loadCalibrationCheck() microtasks
await new Promise((r) => setTimeout(r, 25));

const api = sandbox.window.__WATERSHED_TEST_API__;
assert.ok(api, "test API hook exposed");

// 1. Verify initial state, KPI rendering, and export links
assert.equal(api.getState().currentRunKey, "sandbox_latest");
assert.equal(getEl("kpi-red").textContent, "82.3%");
assert.equal(getEl("kpi-fa").textContent, "1 误派");
assert.equal(
  getEl("ws-export-plan").href,
  "/api/watershed/run/sandbox_latest/mission-plan.json"
);
assert.equal(
  getEl("ws-export-pdf").href,
  "/api/watershed/run/sandbox_latest/report.pdf"
);
assert.ok(counters.fillRect > 5, "map rendered terrain/lake grid");
assert.ok(counters.stroke > 2, "map rendered roads/rivers/hydrograph");

// 2. Verify projection toXY <-> toLonLat exact round-trip across modes
for (const mode of ["coupled", "watershed", "lake"]) {
  api.getState().viewMode = mode;
  const proj = api.computeProjection(sampleBundle, 800, 600);
  const [px, py] = proj.toXY(120.2134, 31.4078);
  const [lonBack, latBack] = proj.toLonLat(px, py);
  assert.ok(Math.abs(lonBack - 120.2134) < 1e-9, `lon round-trip failed in ${mode}`);
  assert.ok(Math.abs(latBack - 31.4078) < 1e-9, `lat round-trip failed in ${mode}`);
}

// 3. Verify external replay modal open + submission
await getEl("ws-open-replay").trigger("click");
assert.equal(getEl("ws-replay-modal").style.display, "flex");
getEl("in-replay-json").value = JSON.stringify([
  { lon: 120.21, lat: 31.41, volume_m3: 2.5, confidence: 0.92 },
]);
await getEl("ws-replay-submit").trigger("click");
assert.match(getEl("ws-replay-status").textContent, /确认 1\/1 条外部观测/);
assert.match(getEl("ws-replay-result").innerHTML, /S01/);

// 4. Verify multiweek flywheel button update
await getEl("ws-mw-btn").trigger("click");
assert.match(getEl("ws-mw-summary").textContent, /13\.5d → 11\.8d/);

// 5. Verify Sprint 5 USV panel, estuary handover, 4D animation phases, and custom import
assert.match(getEl("ws-usv-list").innerHTML, /USV_1/);
assert.match(getEl("ws-estuary-note").textContent, /flotsam\.release-source-handover\/v1/);

const midPt = api.interpolatePolyline(
  [
    [120.0, 31.0],
    [120.2, 31.0],
  ],
  0.5
);
assert.ok(Math.abs(midPt[0] - 120.1) < 1e-9);

for (const [hr, expectedClock, phaseSub] of [
  [-20, "T-20.0h", /EIG/],
  [-8, "T-8.0h", /清扫车/],
  [12, "T+12.0h", /暴雨脉冲/],
]) {
  api.setAnimHour(hr);
  assert.equal(getEl("ws-anim-clock").textContent, expectedClock);
  assert.match(getEl("ws-anim-phase").textContent, phaseSub);
}

await getEl("ws-open-import").trigger("click");
assert.equal(getEl("ws-import-modal").style.display, "flex");
getEl("in-import-id").value = "demo_c2";
getEl("in-import-name").value = "Custom Basin";
getEl("in-import-asc").value = "ncols 8\nnrows 8";
getEl("in-import-geojson").value = JSON.stringify({ type: "FeatureCollection", features: [] });
await getEl("ws-import-submit").trigger("click");
assert.match(getEl("ws-import-status").textContent, /导入成功：6 河段/);

console.log("ALL WATERSHED CONSOLE JS TESTS PASSED");
