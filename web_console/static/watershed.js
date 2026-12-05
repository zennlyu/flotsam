(function () {
  "use strict";

  const state = {
    bundle: null,
    currentRunKey: null,
    viewMode: "coupled", // coupled | watershed | lake
    layers: {
      prior: true,
      greenhouse: true,
      roads: true,
      rivers: true,
      routes: true,
      survey: false,
      lake: true,
    },
    proj: null,
    animHour: 48,
    animPlaying: false,
    animSpeed: 1,
    animRafId: null,
    lastFrameTs: 0,
  };

  // 模态层开关: 两个控制台是各自独立的页面 bundle (没有模块系统/构建步骤),
  // 所以各带一个三行 helper — 但每个 bundle 内部只有这一处写法.
  function setModal(id, open) {
    const el = document.getElementById(id);
    if (el) el.style.display = open ? "flex" : "none";
  }

  function interpolatePolyline(coords, frac) {
    if (!coords || !coords.length) return null;
    if (coords.length === 1 || frac <= 0) return coords[0];
    if (frac >= 1) return coords[coords.length - 1];
    let tot = 0;
    const segs = [];
    for (let i = 1; i < coords.length; i++) {
      const d = Math.hypot(coords[i][0] - coords[i - 1][0], coords[i][1] - coords[i - 1][1]);
      segs.push(d);
      tot += d;
    }
    if (tot <= 1e-12) return coords[0];
    const target = tot * frac;
    let acc = 0;
    for (let i = 0; i < segs.length; i++) {
      if (acc + segs[i] >= target) {
        const local = segs[i] > 1e-12 ? (target - acc) / segs[i] : 0;
        return [
          coords[i][0] + (coords[i + 1][0] - coords[i][0]) * local,
          coords[i][1] + (coords[i + 1][1] - coords[i][1]) * local,
        ];
      }
      acc += segs[i];
    }
    return coords[coords.length - 1];
  }

  function phaseAtHour(timeline, h) {
    const phases = (timeline && timeline.phases) || [];
    for (const ph of phases) {
      if (h >= ph.start_h && h <= ph.end_h) return ph;
    }
    return phases.length ? phases[phases.length - 1] : null;
  }

  function updateAnimUI() {
    const t = state.animHour;
    const clockEl = document.getElementById("ws-anim-clock");
    if (clockEl) {
      clockEl.textContent = t < 0 ? `T${t.toFixed(1)}h` : `T+${t.toFixed(1)}h`;
    }
    const slEl = document.getElementById("ws-anim-slider");
    if (slEl) slEl.value = String(t);
    const playEl = document.getElementById("ws-anim-play");
    if (playEl) playEl.textContent = state.animPlaying ? "⏸ 暂停" : "▶ 回放闭环";
    const phEl = document.getElementById("ws-anim-phase");
    if (phEl) {
      const ph = phaseAtHour(state.bundle && state.bundle.timeline, t);
      phEl.textContent = ph ? ph.label.replace(/^阶段[^：]+：/, "") : "全流程终态";
    }
  }

  const canvas = document.getElementById("ws-canvas");
  const ctx = canvas.getContext("2d");

  function fmtNum(v, digits = 1) {
    return Number.isFinite(v) ? Number(v).toFixed(digits) : "—";
  }

  function resizeCanvas() {
    const rect = canvas.parentElement.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.max(300, Math.floor(rect.width * dpr));
    canvas.height = Math.max(300, Math.floor(rect.height * dpr));
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    renderMap();
  }

  function computeProjection(bundle, width, height) {
    const ws = bundle.watershed;
    const lk = bundle.lake;
    let lonMin = ws.lon[0], lonMax = ws.lon[ws.lon.length - 1];
    let latMin = ws.lat[0], latMax = ws.lat[ws.lat.length - 1];

    if (state.viewMode === "lake" && lk) {
      lonMin = lk.lon[0];
      lonMax = lk.lon[lk.lon.length - 1];
      latMin = lk.lat[0];
      latMax = lk.lat[lk.lat.length - 1];
    } else if (state.viewMode === "coupled" && lk && state.layers.lake) {
      lonMin = Math.min(lonMin, lk.lon[0]);
      lonMax = Math.max(lonMax, lk.lon[lk.lon.length - 1]);
      latMin = Math.min(latMin, lk.lat[0]);
      latMax = Math.max(latMax, lk.lat[lk.lat.length - 1]);
    }

    const pad = 42;
    const availW = Math.max(100, width - pad * 2);
    const availH = Math.max(100, height - pad * 2);
    const midLatRad = ((latMin + latMax) * 0.5 * Math.PI) / 180;
    const cosLat = Math.max(0.2, Math.cos(midLatRad));
    const spanX = Math.max(1e-6, (lonMax - lonMin) * cosLat);
    const spanY = Math.max(1e-6, latMax - latMin);
    const scale = Math.min(availW / spanX, availH / spanY);

    const drawW = spanX * scale;
    const drawH = spanY * scale;
    const offX = (width - drawW) * 0.5;
    const offY = (height - drawH) * 0.5;

    return {
      lonMin, lonMax, latMin, latMax, cosLat, scale, offX, offY, drawH,
      toXY(lon, lat) {
        const x = offX + (lon - lonMin) * cosLat * scale;
        const y = offY + (latMax - lat) * scale;
        return [x, y];
      },
      toLonLat(px, py) {
        const lon = lonMin + (px - offX) / (cosLat * scale);
        const lat = latMax - (py - offY) / scale;
        return [lon, lat];
      },
    };
  }

  function renderMap() {
    const rect = canvas.parentElement.getBoundingClientRect();
    const W = rect.width;
    const H = rect.height;
    ctx.clearRect(0, 0, W, H);
    if (!state.bundle) return;

    const b = state.bundle;
    const ws = b.watershed;
    const lk = b.lake;
    const p = computeProjection(b, W, H);
    state.proj = p;

    const showWatershed = state.viewMode !== "lake";
    const showLake = lk && (state.viewMode === "lake" || (state.viewMode === "coupled" && state.layers.lake));

    // 1. 流域陆域底图 (DEM 晕渲 + 风险先验 + 大棚虚警警示)
    if (showWatershed) {
      const nlat = ws.lat.length;
      const nlon = ws.lon.length;
      const dLon = nlon > 1 ? ws.lon[1] - ws.lon[0] : 0.0015;
      const dLat = nlat > 1 ? ws.lat[1] - ws.lat[0] : 0.0015;
      const cellW = Math.max(2, dLon * p.cosLat * p.scale + 0.6);
      const cellH = Math.max(2, dLat * p.scale + 0.6);

      let demMin = Infinity, demMax = -Infinity;
      for (let r = 0; r < nlat; r++) {
        for (let c = 0; c < nlon; c++) {
          const z = ws.dem_m[r][c];
          if (z < demMin) demMin = z;
          if (z > demMax) demMax = z;
        }
      }
      const demSpan = Math.max(1, demMax - demMin);

      for (let r = 0; r < nlat; r++) {
        for (let c = 0; c < nlon; c++) {
          const [cx, cy] = p.toXY(ws.lon[c], ws.lat[r]);
          const x = cx - cellW * 0.5;
          const y = cy - cellH * 0.5;
          const lu = ws.landuse[r][c];
          const isRiver = ws.reach_mask[r][c] >= 0;

          if (isRiver) {
            ctx.fillStyle = "rgba(63, 216, 240, 0.35)";
            ctx.fillRect(x, y, cellW, cellH);
            continue;
          }

          const elev = (ws.dem_m[r][c] - demMin) / demSpan;
          const baseV = Math.floor(14 + elev * 22);
          ctx.fillStyle = `rgb(${baseV}, ${baseV + 6}, ${baseV + 14})`;
          ctx.fillRect(x, y, cellW, cellH);

          if (state.layers.greenhouse && lu === 5) {
            ctx.fillStyle = "rgba(255, 180, 84, 0.14)";
            ctx.fillRect(x, y, cellW, cellH);
          }

          if (state.layers.prior) {
            const prob = ws.prior_prob[r][c];
            if (prob > 0.06) {
              const alpha = Math.min(0.65, (prob - 0.06) * 1.15);
              ctx.fillStyle = `rgba(63, 216, 240, ${alpha.toFixed(3)})`;
              ctx.fillRect(x, y, cellW, cellH);
            }
          }
        }
      }

      // 流域外框
      const [x0, y0] = p.toXY(ws.lon[0], ws.lat[nlat - 1]);
      const [x1, y1] = p.toXY(ws.lon[nlon - 1], ws.lat[0]);
      ctx.strokeStyle = "rgba(63, 216, 240, 0.28)";
      ctx.lineWidth = 1;
      ctx.strokeRect(x0 - cellW * 0.5, y0 - cellH * 0.5, x1 - x0 + cellW, y1 - y0 + cellH);

      // 2. 无人机双阶巡检航格
      if (state.layers.survey) {
        ctx.strokeStyle = "rgba(255, 255, 255, 0.22)";
        ctx.lineWidth = 1;
        for (const [r, c] of b.survey.stage1_cells) {
          const [cx, cy] = p.toXY(ws.lon[c], ws.lat[r]);
          ctx.strokeRect(cx - cellW * 0.35, cy - cellH * 0.35, cellW * 0.7, cellH * 0.7);
        }
        ctx.strokeStyle = "#3fd8f0";
        ctx.lineWidth = 1.4;
        for (const [r, c] of b.survey.stage2_cells) {
          const [cx, cy] = p.toXY(ws.lon[c], ws.lat[r]);
          ctx.strokeRect(cx - cellW * 0.42, cy - cellH * 0.42, cellW * 0.84, cellH * 0.84);
        }
      }

      // 3. 乡道路网
      if (state.layers.roads) {
        for (const e of ws.road_edges) {
          const [ux, uy] = p.toXY(e.u_lon, e.u_lat);
          const [vx, vy] = p.toXY(e.v_lon, e.v_lat);
          ctx.beginPath();
          ctx.moveTo(ux, uy);
          ctx.lineTo(vx, vy);
          ctx.strokeStyle = e.truck_accessible ? "rgba(228, 233, 238, 0.26)" : "rgba(255, 180, 84, 0.35)";
          ctx.setLineDash(e.truck_accessible ? [] : [4, 4]);
          ctx.lineWidth = e.truck_accessible ? 1.5 : 1.1;
          ctx.stroke();
        }
        ctx.setLineDash([]);
        for (const nd of ws.road_nodes) {
          if (nd.kind === "depot") {
            const [dx, dy] = p.toXY(nd.lon, nd.lat);
            ctx.fillStyle = "#ffffff";
            ctx.fillRect(dx - 4, dy - 4, 8, 8);
            ctx.font = "10px monospace";
            ctx.fillText("DEPOT", dx + 7, dy + 3);
          }
        }
      }

      // 4. 一维河网中心线与卡口拦截设施 (随 4D 时刻脉冲渲染洪峰负荷)
      const tCur = state.animHour;
      const fluxSeries = (b.storm && b.storm.reach_post_flux_t) || null;
      const ntIdx =
        tCur >= 0 && b.storm && b.storm.times_h && b.storm.times_h.length
          ? Math.min(b.storm.times_h.length - 1, Math.max(0, Math.round(tCur)))
          : -1;
      if (state.layers.rivers) {
        const interceptedSet = new Set((b.joint_plan.interceptions || []).map((i) => i.reach_id));
        ws.reaches.forEach((r, rIdx) => {
          const curFlux =
            ntIdx >= 0 && fluxSeries && fluxSeries[rIdx] ? fluxSeries[rIdx][ntIdx] || 0 : 0;
          const boost = Math.min(2.6, Math.sqrt(Math.max(0, curFlux)) * 1.15);
          if (r.cells.length > 1) {
            ctx.beginPath();
            r.cells.forEach(([rr, cc], idx) => {
              const [rx, ry] = p.toXY(ws.lon[cc], ws.lat[rr]);
              if (idx === 0) ctx.moveTo(rx, ry);
              else ctx.lineTo(rx, ry);
            });
            ctx.strokeStyle = curFlux > 0.25 ? "#7dd3fc" : "#3fd8f0";
            ctx.lineWidth = Math.max(1.8, Math.min(4.2, r.width_m / 5.5)) + boost;
            ctx.stroke();
          }
          if (interceptedSet.has(r.reach_id) && tCur >= -4) {
            const [ix, iy] = p.toXY(r.lon, r.lat);
            ctx.save();
            ctx.translate(ix, iy);
            ctx.rotate(Math.PI / 4);
            ctx.fillStyle = "#ffb454";
            ctx.strokeStyle = "#05080c";
            ctx.lineWidth = 1.5;
            ctx.fillRect(-6, -6, 12, 12);
            ctx.strokeRect(-6, -6, 12, 12);
            ctx.restore();
            ctx.fillStyle = "#ffb454";
            ctx.font = "10px monospace";
            ctx.fillText(`BOOM:${r.reach_id}`, ix + 9, iy + 3);
          }
        });
      }

      // 4.5 无人机双阶自主巡飞轨迹与实时信标 (-24h .. -14h)
      if (b.timeline && Array.isArray(b.timeline.drone_tracks)) {
        for (const tr of b.timeline.drone_tracks) {
          if (tCur >= tr.start_h && tCur <= tr.end_h && tr.coords && tr.coords.length >= 2) {
            const frac = (tCur - tr.start_h) / Math.max(0.5, tr.end_h - tr.start_h);
            const upto = Math.max(2, Math.ceil(frac * tr.coords.length));
            ctx.beginPath();
            for (let k = 0; k < Math.min(upto, tr.coords.length); k++) {
              const [ux, uy] = p.toXY(tr.coords[k][0], tr.coords[k][1]);
              if (k === 0) ctx.moveTo(ux, uy);
              else ctx.lineTo(ux, uy);
            }
            ctx.strokeStyle = tr.stage === 2 ? "#3ddc97" : "rgba(63, 216, 240, 0.72)";
            ctx.lineWidth = 1.4;
            ctx.setLineDash([3, 3]);
            ctx.stroke();
            ctx.setLineDash([]);

            const pos = interpolatePolyline(tr.coords, frac);
            if (pos) {
              const [dx, dy] = p.toXY(pos[0], pos[1]);
              ctx.beginPath();
              ctx.arc(dx, dy, 6, 0, Math.PI * 2);
              ctx.fillStyle = "#3fd8f0";
              ctx.fill();
              ctx.font = "10px monospace";
              ctx.fillText(tr.stage === 2 ? "UAV-3D" : "UAV-EIG", dx + 8, dy - 4);
            }
          }
        }
      }

      // 5. 清运车多趟次路径与施工行进动画
      if (state.layers.routes) {
        const routeColors = ["#3ddc97", "#7dd3fc", "#f472b6"];
        const tw = (b.timeline && b.timeline.truck_window) || { start_h: -14, end_h: -2 };
        b.route_polylines.forEach((rp, idx) => {
          if (!rp.coords || rp.coords.length < 2) return;
          ctx.beginPath();
          rp.coords.forEach(([lo, la], k) => {
            const [px, py] = p.toXY(lo, la);
            if (k === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          });
          ctx.strokeStyle = routeColors[idx % routeColors.length];
          ctx.lineWidth = 1.8;
          ctx.stroke();

          if (tCur >= tw.start_h && tCur <= tw.end_h) {
            const frac = (tCur - tw.start_h) / Math.max(0.5, tw.end_h - tw.start_h);
            const pos = interpolatePolyline(rp.coords, frac);
            if (pos) {
              const [tx, ty] = p.toXY(pos[0], pos[1]);
              ctx.fillStyle = routeColors[idx % routeColors.length];
              ctx.strokeStyle = "#05080c";
              ctx.lineWidth = 1.2;
              ctx.fillRect(tx - 5, ty - 5, 10, 10);
              ctx.strokeRect(tx - 5, ty - 5, 10, 10);
              ctx.font = "9px monospace";
              ctx.fillText(rp.unit_id || "CREW", tx + 7, ty + 3);
            }
          }
        });
      }

      // 6. 确诊堆点 (随 4D 时序展现发现 → 清运 → 核销演变)
      const orderBySite = new Map((b.joint_plan.land_orders || []).map((o) => [o.site_id, o]));
      const flaggedIds = new Set(
        ((b.verifications && b.verifications.verifications) || [])
          .filter((v) => !v.verified)
          .map((v) => v.site_id)
      );
      const twStart = (b.timeline && b.timeline.truck_window && b.timeline.truck_window.start_h) ?? -14;
      const verifyH = (b.timeline && b.timeline.verify_h) ?? -2;
      for (const s of b.survey.confirmed_sites) {
        const [sx, sy] = p.toXY(s.lon, s.lat);
        const radius = Math.max(4.5, Math.min(9.5, 3.2 + Math.sqrt(s.est_mass_t) * 2.1));
        const ord = orderBySite.get(s.site_id);
        const clearedNow = Boolean(ord && tCur >= twStart + Math.min(11, ord.arrival_h));
        const fraudNow = Boolean(flaggedIds.has(s.site_id) && tCur >= verifyH);

        ctx.beginPath();
        ctx.arc(sx, sy, radius, 0, Math.PI * 2);
        if (s.is_false_alarm || fraudNow) {
          ctx.fillStyle = "#ff5c6c";
        } else if (clearedNow) {
          ctx.fillStyle = "#3ddc97";
        } else {
          ctx.fillStyle = "#ffb454";
        }
        ctx.fill();
        ctx.strokeStyle = "#05080c";
        ctx.lineWidth = 1.2;
        ctx.stroke();
      }
    }

    // 7. 下游水库 L2.5 风生流、4D 粒子演进与 USV 避障巡收
    if (showLake) {
      const nlat = lk.lat.length;
      const nlon = lk.lon.length;
      const dLon = nlon > 1 ? lk.lon[1] - lk.lon[0] : 0.0015;
      const dLat = nlat > 1 ? lk.lat[1] - lk.lat[0] : 0.0015;
      const cw = Math.max(2, dLon * p.cosLat * p.scale + 0.6);
      const ch = Math.max(2, dLat * p.scale + 0.6);

      for (let r = 0; r < nlat; r++) {
        for (let c = 0; c < nlon; c++) {
          const [cx, cy] = p.toXY(lk.lon[c], lk.lat[r]);
          const isWater = lk.water_mask[r][c] === 1;
          ctx.fillStyle = isWater ? "rgba(18, 48, 72, 0.92)" : "rgba(255, 255, 255, 0.03)";
          ctx.fillRect(cx - cw * 0.5, cy - ch * 0.5, cw, ch);
        }
      }

      // 粒子云 (若处于暴雨期 0..48h 且存在 animation.frames, 随帧播放实测平流轨迹)
      const tCurLake = state.animHour;
      const anim = lk.animation;
      if (tCurLake >= 0 && anim && Array.isArray(anim.frames) && anim.frames.length) {
        const tMax = (b.timeline && b.timeline.t_max_h) || 48;
        const fIdx = Math.min(
          anim.frames.length - 1,
          Math.max(0, Math.round((tCurLake / Math.max(1, tMax)) * (anim.frames.length - 1)))
        );
        for (const [lo, la, st] of anim.frames[fIdx]) {
          const [px, py] = p.toXY(lo, la);
          ctx.fillStyle = st === 1 ? "rgba(255, 180, 84, 0.78)" : "rgba(63, 216, 240, 0.85)";
          ctx.fillRect(px - 1.3, py - 1.3, 2.6, 2.6);
        }
      } else if (tCurLake >= 0) {
        for (const pt of lk.particles) {
          const [px, py] = p.toXY(pt.lon, pt.lat);
          ctx.fillStyle = pt.state === 1 ? "rgba(255, 180, 84, 0.78)" : "rgba(63, 216, 240, 0.85)";
          ctx.fillRect(px - 1.3, py - 1.3, 2.6, 2.6);
        }
      }

      // USV 水域避障航线与无人船实时巡收信标
      const usvPlan = lk.usv_plan;
      if (usvPlan && Array.isArray(usvPlan.routes) && usvPlan.routes.length) {
        const [dlx, dly] = p.toXY(usvPlan.dock_lon, usvPlan.dock_lat);
        ctx.fillStyle = "#ffffff";
        ctx.fillRect(dlx - 4, dly - 4, 8, 8);
        const uCols = ["#3ddc97", "#7dd3fc"];
        usvPlan.routes.forEach((ur, idx) => {
          const pts = ur.waypoint_coords || [];
          if (pts.length < 2) return;
          ctx.beginPath();
          pts.forEach(([lo, la], k) => {
            const [ux, uy] = p.toXY(lo, la);
            if (k === 0) ctx.moveTo(ux, uy);
            else ctx.lineTo(ux, uy);
          });
          ctx.strokeStyle = uCols[idx % uCols.length];
          ctx.setLineDash([4, 3]);
          ctx.lineWidth = 1.6;
          ctx.stroke();
          ctx.setLineDash([]);

          if (tCurLake >= 0) {
            const frac = Math.min(1, tCurLake / Math.max(1, ur.total_time_h || 8));
            const uPos = interpolatePolyline(pts, frac);
            if (uPos) {
              const [ux, uy] = p.toXY(uPos[0], uPos[1]);
              ctx.beginPath();
              ctx.arc(ux, uy, 4.5, 0, Math.PI * 2);
              ctx.fillStyle = uCols[idx % uCols.length];
              ctx.fill();
              ctx.font = "9px monospace";
              ctx.fillText(ur.unit_id, ux + 6, uy - 4);
            }
          }
        });
      }

      // 库湾推荐无人船拦截热点圈
      for (const h of lk.hotspots) {
        const [hx, hy] = p.toXY(h.lon, h.lat);
        ctx.beginPath();
        ctx.arc(hx, hy, 10, 0, Math.PI * 2);
        ctx.strokeStyle = "#3fd8f0";
        ctx.lineWidth = 1.6;
        ctx.stroke();
        ctx.fillStyle = "#e4e9ee";
        ctx.font = "10px monospace";
        ctx.fillText(`BAY#${h.hotspot_id} ${(h.mass_fraction * 100).toFixed(0)}%`, hx + 12, hy + 3);
      }

      // 水库边框标注
      const [lx0, ly0] = p.toXY(lk.lon[0], lk.lat[nlat - 1]);
      const [lx1, ly1] = p.toXY(lk.lon[nlon - 1], lk.lat[0]);
      ctx.strokeStyle = "rgba(63, 216, 240, 0.45)";
      ctx.lineWidth = 1;
      ctx.strokeRect(lx0 - cw * 0.5, ly0 - ch * 0.5, lx1 - lx0 + cw, ly1 - ly0 + ch);
    }
  }

  function renderHydroChart(storm) {
    const c = document.getElementById("ws-hydro-chart");
    const g = c.getContext("2d");
    const W = c.width, H = c.height;
    g.clearRect(0, 0, W, H);
    if (!storm || !storm.times_h.length) return;

    const padL = 28, padR = 10, padT = 10, padB = 20;
    const pw = W - padL - padR;
    const ph = H - padT - padB;
    const n = storm.times_h.length;

    const maxRain = Math.max(1, ...storm.precip_mm_h);
    const maxFlux = Math.max(0.1, ...storm.baseline_outlet_t, ...storm.joint_outlet_t);

    // 降雨柱状背景
    g.fillStyle = "rgba(63, 216, 240, 0.16)";
    const bw = Math.max(2, pw / n - 1);
    for (let i = 0; i < n; i++) {
      const x = padL + (i / (n - 1)) * pw - bw * 0.5;
      const bh = (storm.precip_mm_h[i] / maxRain) * ph * 0.65;
      g.fillRect(x, padT + ph - bh, bw, bh);
    }

    function drawLine(arr, color) {
      g.beginPath();
      for (let i = 0; i < n; i++) {
        const x = padL + (i / (n - 1)) * pw;
        const y = padT + ph - (arr[i] / maxFlux) * ph;
        if (i === 0) g.moveTo(x, y);
        else g.lineTo(x, y);
      }
      g.strokeStyle = color;
      g.lineWidth = 1.8;
      g.stroke();
    }

    drawLine(storm.baseline_outlet_t, "#ff5c6c");
    drawLine(storm.joint_outlet_t, "#3ddc97");

    g.fillStyle = "#8a96a3";
    g.font = "10px monospace";
    g.fillText("0h", padL, H - 5);
    g.fillText("24h", padL + pw * 0.48, H - 5);
    g.fillText("48h", padL + pw - 22, H - 5);
    g.fillText(`${maxFlux.toFixed(1)}t/h`, 2, 12);
  }

  function renderPanel(b) {
    const s = b.summary;
    const p = s.perception;
    const joint = s.strategies.joint_milp_cvrp;
    const eop = s.strategies.end_of_pipe_only;
    const naive = s.strategies.naive_land_greedy;

    document.getElementById("ws-name").textContent = b.watershed.name;
    document.getElementById("ws-budget").textContent = `¥${Number(s.budget_limit).toLocaleString()}`;
    document.getElementById("ws-physics-tag").textContent =
      `L1 ${s.physics_checks.l1_mass_balance_err_t.toExponential(1)} · L2 ${s.physics_checks.l2_mass_balance_err_t.toExponential(1)}`;

    document.getElementById("ws-sentence").textContent =
      `预算 ¥${s.budget_limit} 下，源-汇联合求解清扫 ${joint.n_land_orders} 处临河堆点并布放 ${joint.n_interceptions} 道卡口拦污，入河塑料削减 ${joint.river_reduction_pct}%（比传统陆清高 ${(joint.river_reduction_pct - naive.river_reduction_pct).toFixed(1)} 个百分点）。`;

    document.getElementById("kpi-red").textContent = `${joint.river_reduction_pct}%`;
    document.getElementById("kpi-red-sub").textContent =
      `${joint.post_plan_river_export_t.toFixed(2)}t / 基线 ${joint.baseline_river_export_t.toFixed(2)}t`;
    document.getElementById("kpi-fa").textContent = `${p.n_false_confirmed_context} 误派`;
    document.getElementById("kpi-fa-sub").textContent =
      `朴素全局对照 ${p.n_false_confirmed_naive_global} 误派 · 确诊 ${p.n_true_confirmed}/${p.n_true_sites}`;
    document.getElementById("kpi-cost").textContent = `¥${Math.round(joint.total_cost).toLocaleString()}`;
    document.getElementById("kpi-cost-sub").textContent =
      `陆清 ${joint.local_mass_cleared_t.toFixed(1)}t + 河拦 ${joint.n_interceptions} 道`;
    document.getElementById("kpi-verif").textContent =
      `${s.verification.n_passed}/${s.verification.n_checked} 通过`;
    document.getElementById("kpi-verif-sub").textContent =
      s.verification.n_flagged_fraud > 0
        ? `检出 ${s.verification.n_flagged_fraud} 处外包虚报退回`
        : "全部清扫 3D 体积归零";

    // 四策略对比柱状图
    const stratDefs = [
      ["no_action", "0. 无干预基线", "#56616d"],
      ["end_of_pipe_only", "1. 纯末端河口拦污", "#ffb454"],
      ["naive_land_greedy", "2. 传统大堆优先陆清", "#7dd3fc"],
      ["joint_milp_cvrp", "3. 源-汇联合 MILP+CVRP", "#3ddc97"],
    ];
    document.getElementById("ws-strats").innerHTML = stratDefs
      .map(([k, label, color]) => {
        const st = s.strategies[k];
        return `<div class="strat-row">
          <div class="strat-meta">
            <span>${label}</span>
            <span style="font-family:var(--mono)">${st.river_reduction_pct.toFixed(1)}% · ¥${Math.round(st.total_cost)} · 效用 ${st.utility_score.toFixed(0)}</span>
          </div>
          <div class="strat-bar-bg">
            <div class="strat-bar-fill" style="width:${Math.max(2, st.river_reduction_pct)}%; background:${color}"></div>
          </div>
        </div>`;
      })
      .join("");

    renderHydroChart(b.storm);

    // 工单与验收清单
    const verifMap = new Map();
    for (const v of (b.verifications && b.verifications.verifications) || []) {
      verifMap.set(v.site_id, v);
    }
    const items = [];
    for (const o of b.joint_plan.land_orders || []) {
      const v = verifMap.get(o.site_id);
      const badge = v
        ? v.verified
          ? `<span class="ws-badge pass">核销 ${(v.removal_ratio * 100).toFixed(0)}%</span>`
          : `<span class="ws-badge fail">造假 ${(v.removal_ratio * 100).toFixed(0)}%</span>`
        : `<span class="ws-badge info">待复飞</span>`;
      items.push(`<div class="ws-item">
        <div class="ws-item-top"><span>${o.site_id} · ${o.assigned_unit_id}</span>${badge}</div>
        <div class="ws-sub">估重 ${o.est_mass_t.toFixed(2)}t (${o.mass_ci90_t[0].toFixed(2)}–${o.mass_ci90_t[1].toFixed(2)}t) · 逃逸率 ${(o.escape_risk * 100).toFixed(0)}% · ${o.arrival_h.toFixed(1)}h 到达</div>
      </div>`);
    }
    for (const it of b.joint_plan.interceptions || []) {
      items.push(`<div class="ws-item">
        <div class="ws-item-top"><span>${it.reach_id} · ${it.device_type}</span><span class="ws-badge warn">河道拦截</span></div>
        <div class="ws-sub">过境 ${it.expected_pass_t.toFixed(2)}t → 截获 ${it.expected_intercept_t.toFixed(2)}t (效率 ${(it.efficiency * 100).toFixed(0)}%, ¥${Math.round(it.cost)})</div>
      </div>`);
    }
    document.getElementById("ws-orders-count").textContent = `${items.length} 项`;
    document.getElementById("ws-orders-list").innerHTML = items.join("");

    // 下游水库热点与 USV 避障调度
    if (b.lake) {
      document.getElementById("ws-lake-stats").textContent =
        `漂浮 ${(b.lake.floating_fraction * 100).toFixed(0)}% / 搁浅 ${(b.lake.beached_fraction * 100).toFixed(0)}%`;
      document.getElementById("ws-lake-list").innerHTML = b.lake.hotspots
        .map(
          (h) => `<div class="ws-item">
            <div class="ws-item-top"><span>库湾热点 #${h.hotspot_id}</span><span class="ws-badge info">聚拢 ${(h.mass_fraction * 100).toFixed(1)}%</span></div>
            <div class="ws-sub">坐标 (${h.lon.toFixed(4)}, ${h.lat.toFixed(4)}) · 搁浅占比 ${(h.beached_fraction * 100).toFixed(0)}%</div>
          </div>`
        )
        .join("");

      const usvEl = document.getElementById("ws-usv-list");
      const up = b.lake.usv_plan;
      if (usvEl && up && Array.isArray(up.routes)) {
        usvEl.innerHTML = up.routes
          .map(
            (ur) => `<div class="ws-item">
              <div class="ws-item-top"><span>${ur.unit_id} (巡收 BAY ${ur.visited_hotspots.join(",")})</span><span class="ws-badge pass">截获 ${ur.total_mass_intercepted_t.toFixed(2)}t</span></div>
              <div class="ws-sub">水面绕岸 ${ur.total_distance_km.toFixed(2)}km · 耗时 ${ur.total_time_h.toFixed(1)}h · ¥${Math.round(ur.total_cost)}</div>
            </div>`
          )
          .join("");
      } else if (usvEl) {
        usvEl.innerHTML = "";
      }

      const estEl = document.getElementById("ws-estuary-note");
      const eh = b.lake.estuary_handover;
      if (estEl && eh) {
        estEl.textContent =
          `下泄交接 (${eh.outlet_reach_id}): 入湖 ${eh.watershed_export_t.toFixed(2)}t → USV 拦截 ${eh.usv_intercepted_t.toFixed(2)}t → 净余 ${eh.net_downstream_residual_t.toFixed(2)}t (${eh.schema})`;
      } else if (estEl && up) {
        estEl.textContent = `USV 拦截 ${up.total_intercepted_t.toFixed(2)}t (${up.interception_pct}%) · 河口余量 ${up.estuary_residual_t.toFixed(2)}t`;
      } else if (estEl) {
        estEl.textContent = "未激活 USV 调度或无河口交接数据";
      }
    }
  }

  /** 连接态: 只反映真实请求结果, 不预先宣称 (E-47). */
  function setConnState(ok) {
    const el = document.getElementById("ws-conn");
    if (!el) return;
    el.textContent = ok ? "本地后端已连接" : "后端不可用";
    el.dataset.state = ok ? "ok" : "offline";
  }

  async function loadRuns(preferKey) {
    const resp = await fetch("/api/watershed/runs");
    setConnState(resp.ok);
    const data = await resp.json();
    const sel = document.getElementById("ws-run-select");
    const runs = data.runs || [];

    if (!runs.length) {
      // 首次空目录自动跑一次默认沙盘以便立即演示
      await triggerRun({ budget_limit: 6500, peak_precip_mm_h: 34, peak_wind_ms: 14.5, seed: 17 });
      return;
    }

    sel.innerHTML = runs
      .map(
        (r) =>
          `<option value="${r.key}">${r.watershed_id} · 削减 ${fmtNum(r.river_reduction_pct)}% (${r.key})</option>`
      )
      .join("");
    const target = preferKey && runs.some((r) => r.key === preferKey) ? preferKey : runs[0].key;
    sel.value = target;
    await loadRunDetail(target);
  }

  function updateExportLinks(key) {
    if (!key) return;
    const enc = encodeURIComponent(key);
    const planEl = document.getElementById("ws-export-plan");
    if (planEl) {
      planEl.href = `/api/watershed/run/${enc}/mission-plan.json`;
      planEl.download = `${key}_mission_plan.json`;
    }
    const pdfEl = document.getElementById("ws-export-pdf");
    if (pdfEl) {
      pdfEl.href = `/api/watershed/run/${enc}/report.pdf`;
    }
  }

  function stopPlayback() {
    state.animPlaying = false;
    if (state.animRafId !== null && typeof cancelAnimationFrame === "function") {
      cancelAnimationFrame(state.animRafId);
    }
    state.animRafId = null;
    updateAnimUI();
  }

  function startPlayback() {
    if (!state.bundle) return;
    const tMin = (state.bundle.timeline && state.bundle.timeline.t_min_h) ?? -24;
    const tMax = (state.bundle.timeline && state.bundle.timeline.t_max_h) ?? 48;
    if (state.animHour >= tMax - 0.1) state.animHour = tMin;
    state.animPlaying = true;
    state.lastFrameTs = 0;
    updateAnimUI();
    if (typeof requestAnimationFrame !== "function") return;
    const step = (ts) => {
      if (!state.animPlaying) return;
      if (!state.lastFrameTs) state.lastFrameTs = ts;
      const dtSec = Math.min(0.15, (ts - state.lastFrameTs) / 1000);
      state.lastFrameTs = ts;
      state.animHour += dtSec * 4.5 * state.animSpeed;
      if (state.animHour >= tMax) {
        state.animHour = tMax;
        renderMap();
        stopPlayback();
        return;
      }
      updateAnimUI();
      renderMap();
      state.animRafId = requestAnimationFrame(step);
    };
    state.animRafId = requestAnimationFrame(step);
  }

  async function loadCustomGraphs(preferSource) {
    const sel = document.getElementById("in-source");
    if (!sel) return;
    try {
      const resp = await fetch("/api/watershed/custom-graphs");
      if (!resp.ok) return;
      const data = await resp.json();
      const customItems = data.custom_graphs || [];
      const baseOptions =
        `<option value="taihu_synthetic_36km2">长三角近郊标杆小流域 (36 km²)</option>` +
        `<option value="linan_township_imported">南方乡镇 DEM+GeoJSON 自动提取流域 (Priority-Flood + D8 水系)</option>`;
      const customOptions = customItems
        .map(
          (c) =>
            `<option value="${c.watershed_source}">[自定义] ${c.name} (${c.n_reaches} 河段)</option>`
        )
        .join("");
      sel.innerHTML = baseOptions + customOptions;
      if (preferSource) sel.value = preferSource;
    } catch (_) {
      // 忽略网络离线或测试沙盒缺少接口
    }
  }

  async function loadRunDetail(key) {
    const resp = await fetch(`/api/watershed/run/${encodeURIComponent(key)}`);
    if (!resp.ok) return;
    stopPlayback();
    state.currentRunKey = key;
    updateExportLinks(key);
    state.bundle = await resp.json();
    const tMax = (state.bundle.timeline && state.bundle.timeline.t_max_h) ?? 48;
    const tMin = (state.bundle.timeline && state.bundle.timeline.t_min_h) ?? -24;
    const sl = document.getElementById("ws-anim-slider");
    if (sl) {
      sl.min = String(tMin);
      sl.max = String(tMax);
    }
    state.animHour = tMax;
    updateAnimUI();
    renderPanel(state.bundle);
    renderMap();
  }

  async function loadCalibrationCheck() {
    try {
      const resp = await fetch("/api/watershed/calibration-check");
      const d = await resp.json();
      document.getElementById("ws-calib-badge").textContent = `误差 Δ=${d.abs_diff}`;
      document.getElementById("ws-calib-note").textContent =
        `B级等价性检验 (${d.reach_length_km}km): 连续L2滞留=${d.eulerian_retained_frac} vs 独立MC步-歇=${d.mc_retained_frac}。${d.honest_note}。`;
    } catch (_) {
      document.getElementById("ws-calib-badge").textContent = "不可用";
    }
  }

  async function triggerRun(payload) {
    const btn = document.getElementById("ws-run-submit");
    const st = document.getElementById("ws-run-status");
    btn.disabled = true;
    st.textContent = "正在运行 L1→L2→L2.5→L3 全闭环计算…";
    try {
      const resp = await fetch("/api/watershed/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) {
        st.textContent = "推演失败：" + (data.detail || JSON.stringify(data));
      } else {
        st.textContent = `完成：${data.run_key}`;
        setModal("ws-run-modal", false);
        await loadRuns(data.run_key);
      }
    } catch (e) {
      st.textContent = "请求异常：" + e;
    } finally {
      btn.disabled = false;
    }
  }

  // 事件绑定
  document.getElementById("ws-run-select").addEventListener("change", (e) => {
    loadRunDetail(e.target.value);
  });
  document.querySelectorAll(".rail-step").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".rail-step").forEach((b) => b.classList.remove("is-current"));
      btn.classList.add("is-current");
      state.viewMode = btn.dataset.view;
      renderMap();
    });
  });
  document.getElementById("ws-layers").addEventListener("change", (e) => {
    if (e.target.dataset && e.target.dataset.layer) {
      state.layers[e.target.dataset.layer] = e.target.checked;
      renderMap();
    }
  });
  canvas.addEventListener("mousemove", (e) => {
    if (!state.bundle || !state.proj) return;
    const rect = canvas.getBoundingClientRect();
    const [lon, lat] = state.proj.toLonLat(e.clientX - rect.left, e.clientY - rect.top);
    const ws = state.bundle.watershed;
    let nearest = null, minDist = Infinity;
    for (const s of state.bundle.survey.confirmed_sites) {
      const d = Math.hypot(s.lon - lon, s.lat - lat);
      if (d < minDist && d < 0.004) {
        minDist = d;
        nearest = s;
      }
    }
    const hover = document.getElementById("ws-hover").firstElementChild;
    if (nearest) {
      hover.textContent =
        `${nearest.site_id} | 估重 ${nearest.est_mass_t.toFixed(2)}t | 逃逸 ${(nearest.escape_risk * 100).toFixed(0)}% | 入河 ${nearest.target_reach_id || "—"} | 截止 ${nearest.deadline_h}h`;
    } else if (lon >= ws.lon[0] && lon <= ws.lon[ws.lon.length - 1] && lat >= ws.lat[0] && lat <= ws.lat[ws.lat.length - 1]) {
      const ri = ws.lat.reduce((best, v, i) => (Math.abs(v - lat) < Math.abs(ws.lat[best] - lat) ? i : best), 0);
      const ci = ws.lon.reduce((best, v, i) => (Math.abs(v - lon) < Math.abs(ws.lon[best] - lon) ? i : best), 0);
      hover.textContent = `坐标 (${lon.toFixed(4)}, ${lat.toFixed(4)}) | 高程 ${ws.dem_m[ri][ci]}m | 先验风险 ${(ws.prior_prob[ri][ci] * 100).toFixed(1)}%`;
    } else {
      hover.textContent = `坐标 (${lon.toFixed(4)}, ${lat.toFixed(4)})`;
    }
  });

  document.getElementById("ws-open-run").addEventListener("click", () => {
    setModal("ws-run-modal", true);
  });
  document.getElementById("ws-run-close").addEventListener("click", () => {
    setModal("ws-run-modal", false);
  });
  document.getElementById("ws-run-submit").addEventListener("click", () => {
    const omEl = document.getElementById("in-openmeteo");
    triggerRun({
      budget_limit: parseFloat(document.getElementById("in-budget").value),
      peak_precip_mm_h: parseFloat(document.getElementById("in-precip").value),
      peak_wind_ms: parseFloat(document.getElementById("in-wind").value),
      seed: parseInt(document.getElementById("in-seed").value, 10),
      watershed_source: document.getElementById("in-source").value,
      use_live_openmeteo: Boolean(omEl && omEl.checked),
    });
  });

  async function runMultiweekFlywheel() {
    const btn = document.getElementById("ws-mw-btn");
    const sumEl = document.getElementById("ws-mw-summary");
    const listEl = document.getElementById("ws-mw-list");
    btn.disabled = true;
    sumEl.textContent = "正在推演 4 周连续运营与反弹周期 τ 在线学习…";
    try {
      const resp = await fetch("/api/watershed/multiweek", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ n_weeks: 4, weekly_budget: 4800, seed: 17 }),
      });
      const d = await resp.json();
      if (!resp.ok || !d.ok) {
        sumEl.textContent = "推演失败";
        return;
      }
      sumEl.textContent =
        `惯犯反弹 τ 误差 ${d.tau_mae_initial_days.toFixed(1)}d → ${d.tau_mae_final_days.toFixed(1)}d · 拦截造假 ${d.total_fraud_caught} 起 (返工恢复 ${d.total_rework_recovered}) · 捕获复发 ${d.total_rebounds_detected} 次 · 暴雨周比被动清扫再降 ${d.storm_week_river_reduction_vs_passive_pct}%`;
      listEl.innerHTML = (d.weekly_metrics || [])
        .map(
          (w) => `<div class="ws-item">
            <div class="ws-item-top">
              <span>${w.label} · ¥${Math.round(w.cost_yuan)}</span>
              <span class="ws-badge ${w.fraud_caught > 0 ? "fail" : "pass"}">导出 ${w.river_export_t.toFixed(2)}t</span>
            </div>
            <div class="ws-sub">清扫 ${w.cleaned_t.toFixed(1)}t · 捕获复发 ${w.rebounds_detected} · 造假 ${w.fraud_caught} · τ-MAE ${w.tau_mae_days.toFixed(2)}d</div>
          </div>`
        )
        .join("");
    } catch (e) {
      sumEl.textContent = "请求异常：" + e;
    } finally {
      btn.disabled = false;
    }
  }
  function buildDefaultReplayJson() {
    const b = state.bundle;
    if (b && b.survey && Array.isArray(b.survey.confirmed_sites) && b.survey.confirmed_sites.length) {
      const sample = b.survey.confirmed_sites.slice(0, 2).map((s) => ({
        lon: Number(s.lon.toFixed(5)),
        lat: Number(s.lat.toFixed(5)),
        volume_m3: Number(Math.max(1.2, (s.est_mass_t || 1.0) * 1.4).toFixed(2)),
        confidence: 0.91,
        waste_class: "bulky_mixed",
        site_ref: s.site_id,
      }));
      return JSON.stringify(sample, null, 2);
    }
    if (b && b.watershed && b.watershed.lon && b.watershed.lat) {
      const ws = b.watershed;
      const lon = ws.lon[Math.floor(ws.lon.length / 2)];
      const lat = ws.lat[Math.floor(ws.lat.length / 2)];
      return JSON.stringify(
        [{ lon: Number(lon.toFixed(5)), lat: Number(lat.toFixed(5)), volume_m3: 3.5, confidence: 0.9 }],
        null,
        2
      );
    }
    return JSON.stringify([{ lon: 120.21, lat: 31.42, volume_m3: 3.5, confidence: 0.9 }], null, 2);
  }

  async function submitReplayDetections() {
    const btn = document.getElementById("ws-replay-submit");
    const st = document.getElementById("ws-replay-status");
    const resEl = document.getElementById("ws-replay-result");
    const rawText = (document.getElementById("in-replay-json") || {}).value || "[]";
    let detections;
    try {
      detections = JSON.parse(rawText);
    } catch (e) {
      st.textContent = "JSON 解析失败：" + e.message;
      return;
    }
    if (!Array.isArray(detections) || !detections.length) {
      st.textContent = "请提供非空 JSON 观测数组 ([{lon, lat, ...}])";
      return;
    }
    const key = state.currentRunKey || "sandbox_latest";
    const budget = parseFloat((document.getElementById("in-replay-budget") || {}).value) || 6500;
    const precip = parseFloat((document.getElementById("in-replay-precip") || {}).value) || 34;
    btn.disabled = true;
    st.textContent = "正在回放外部观测并重新求解 L3 MILP+CVRP…";
    resEl.innerHTML = "";
    try {
      const resp = await fetch(`/api/watershed/run/${encodeURIComponent(key)}/replay-detections`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          detections,
          budget_limit: budget,
          peak_precip_mm_h: precip,
        }),
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) {
        st.textContent = "回放失败：" + (data.detail || JSON.stringify(data));
        return;
      }
      const pl = data.plan || {};
      st.textContent = `确认 ${data.n_confirmed}/${data.n_observations} 条外部观测 · 削减 ${fmtNum(pl.river_reduction_pct)}% · 花费 ¥${Math.round(pl.total_cost || 0)}`;
      const rows = (pl.land_orders || []).map(
        (o) =>
          `<div class="ws-item"><div class="ws-item-top"><span>${o.site_id} · ${o.assigned_unit_id}</span><span class="ws-badge pass">${o.est_mass_t.toFixed(2)}t</span></div><div class="ws-sub">清扫 ¥${Math.round(o.cleanup_cost)} · ${o.arrival_h.toFixed(1)}h 到达 (截止 ${o.deadline_h}h)</div></div>`
      );
      for (const it of pl.interceptions || []) {
        rows.push(
          `<div class="ws-item"><div class="ws-item-top"><span>${it.reach_id} · ${it.device_type}</span><span class="ws-badge warn">拦截 ${it.expected_intercept_t.toFixed(2)}t</span></div></div>`
        );
      }
      resEl.innerHTML = rows.join("") || `<div class="ws-sub">当前观测条件下未触发高收益清扫工单。</div>`;
    } catch (e) {
      st.textContent = "请求异常：" + e;
    } finally {
      btn.disabled = false;
    }
  }

  const openReplayBtn = document.getElementById("ws-open-replay");
  if (openReplayBtn) {
    openReplayBtn.addEventListener("click", () => {
      const ta = document.getElementById("in-replay-json");
      if (ta && !ta.value.trim()) ta.value = buildDefaultReplayJson();
      const bInput = document.getElementById("in-replay-budget");
      if (bInput && state.bundle && state.bundle.summary) {
        bInput.value = state.bundle.summary.budget_limit || 6500;
      }
      document.getElementById("ws-replay-status").textContent = "";
      document.getElementById("ws-replay-result").innerHTML = "";
      setModal("ws-replay-modal", true);
    });
  }
  const closeReplayBtn = document.getElementById("ws-replay-close");
  if (closeReplayBtn) {
    closeReplayBtn.addEventListener("click", () => {
      setModal("ws-replay-modal", false);
    });
  }
  const submitReplayBtn = document.getElementById("ws-replay-submit");
  if (submitReplayBtn) {
    submitReplayBtn.addEventListener("click", submitReplayDetections);
  }

  const animPlayBtn = document.getElementById("ws-anim-play");
  if (animPlayBtn) {
    animPlayBtn.addEventListener("click", () => {
      if (state.animPlaying) stopPlayback();
      else startPlayback();
    });
  }
  const animSpeedBtn = document.getElementById("ws-anim-speed");
  if (animSpeedBtn) {
    animSpeedBtn.addEventListener("click", () => {
      state.animSpeed = state.animSpeed === 1 ? 3 : 1;
      animSpeedBtn.textContent = `×${state.animSpeed}`;
    });
  }
  const animSlider = document.getElementById("ws-anim-slider");
  if (animSlider) {
    animSlider.addEventListener("input", (e) => {
      stopPlayback();
      state.animHour = parseFloat(e.target.value);
      updateAnimUI();
      renderMap();
    });
  }

  const openImportBtn = document.getElementById("ws-open-import");
  if (openImportBtn) {
    openImportBtn.addEventListener("click", () => {
      document.getElementById("ws-import-status").textContent = "";
      setModal("ws-import-modal", true);
    });
  }
  const closeImportBtn = document.getElementById("ws-import-close");
  if (closeImportBtn) {
    closeImportBtn.addEventListener("click", () => {
      setModal("ws-import-modal", false);
    });
  }
  const demoImportBtn = document.getElementById("ws-import-demo");
  if (demoImportBtn) {
    demoImportBtn.addEventListener("click", async () => {
      const st = document.getElementById("ws-import-status");
      st.textContent = "正在载入南方乡镇示范 DEM + GeoJSON…";
      try {
        const resp = await fetch("/api/watershed/demo-import-fixture");
        const d = await resp.json();
        document.getElementById("in-import-id").value = d.watershed_id;
        document.getElementById("in-import-name").value = d.name;
        document.getElementById("in-import-asc").value = d.dem_asc;
        document.getElementById("in-import-geojson").value = JSON.stringify(d.geojson, null, 2);
        st.textContent = "已填入示范 DEM 与 GeoJSON，可点击「解析并保存流域」。";
      } catch (e) {
        st.textContent = "加载示范文本失败：" + e;
      }
    });
  }
  const submitImportBtn = document.getElementById("ws-import-submit");
  if (submitImportBtn) {
    submitImportBtn.addEventListener("click", async () => {
      const btn = submitImportBtn;
      const st = document.getElementById("ws-import-status");
      const wid = (document.getElementById("in-import-id").value || "").trim();
      const name = (document.getElementById("in-import-name").value || "").trim() || wid;
      const demAsc = document.getElementById("in-import-asc").value || "";
      let geojson;
      try {
        geojson = JSON.parse(document.getElementById("in-import-geojson").value || "{}");
      } catch (e) {
        st.textContent = "GeoJSON 解析失败：" + e.message;
        return;
      }
      btn.disabled = true;
      st.textContent = "正在执行 Priority-Flood 填洼与 D8 水系提取…";
      try {
        const resp = await fetch("/api/watershed/import-custom", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            watershed_id: wid,
            name,
            dem_asc: demAsc,
            geojson,
          }),
        });
        const d = await resp.json();
        if (!resp.ok || !d.ok) {
          st.textContent = "导入失败：" + (d.detail || JSON.stringify(d));
          return;
        }
        st.textContent = `导入成功：${d.n_reaches} 河段 / ${d.n_road_nodes} 路网节点`;
        await loadCustomGraphs(d.watershed_source);
        setModal("ws-import-modal", false);
        setModal("ws-run-modal", true);
      } catch (e) {
        st.textContent = "请求异常：" + e;
      } finally {
        btn.disabled = false;
      }
    });
  }

  document.getElementById("ws-mw-btn").addEventListener("click", runMultiweekFlywheel);

  window.__WATERSHED_TEST_API__ = {
    computeProjection,
    fmtNum,
    interpolatePolyline,
    getState: () => state,
    updateExportLinks,
    setAnimHour: (h) => {
      state.animHour = h;
      updateAnimUI();
      renderMap();
    },
  };

  window.addEventListener("resize", resizeCanvas);
  resizeCanvas();
  loadCustomGraphs();
  // 首屏请求失败也要落到"后端不可用", 而不是静默保持占位
  loadRuns().catch(() => setConnState(false));
  loadCalibrationCheck().catch(() => {
    const badge = document.getElementById("ws-calib-badge");
    if (badge) badge.textContent = "不可用";
  });
})();
