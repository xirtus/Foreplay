// SPDX-License-Identifier: GPL-3.0-only
// Real-browser proof for the Persona tissue jiggle lab.
//
//   node scripts/review/tissue_lab_web/prove_live_lab.cjs
//
// Loads the live Project Review lab at http://127.0.0.1:8767, drives the
// deterministic 120 Hz loop through the real controls, and measures the ACTUAL
// cage geometry (|position - rest| and non-rigid residual after removing the
// mean translation of the free points) rather than the solver's lag metric.
// Writes screenshot pairs and a JSON receipt under docs/persona/tissue-review-media.
//
// Env: TISSUE_LAB_PLAYWRIGHT (playwright-core dir), TISSUE_LAB_CHROMIUM
// (chromium/headless-shell executable), TISSUE_LAB_URL (default the local review).

const fs = require("node:fs");
const path = require("node:path");

const ROOT = path.resolve(__dirname, "../../..");
const MEDIA = path.join(ROOT, "docs/persona/tissue-review-media");
const URL = process.env.TISSUE_LAB_URL || "http://127.0.0.1:8767/#library?item=dfb4cbfc446e4440b6c5a937";
const PLAYWRIGHT = process.env.TISSUE_LAB_PLAYWRIGHT
  || "/Users/xmacbookm5/.npm/_npx/31e32ef8478fbf80/node_modules/playwright-core";
const CHROMIUM = process.env.TISSUE_LAB_CHROMIUM
  || "/Users/xmacbookm5/Library/Caches/ms-playwright/chromium_headless_shell-1259/chrome-headless-shell-mac-arm64/chrome-headless-shell";
const { chromium } = require(PLAYWRIGHT);

const RATE = 120;
const checks = [];
const measurements = {};
let failed = 0;

function check(condition, message) {
  console.log(`${condition ? "PASS" : "FAIL"} ${message}`);
  checks.push({ pass: Boolean(condition), message });
  if (!condition) failed += 1;
}

function round(value, digits = 4) {
  return Number(value.toFixed(digits));
}

// Interpolated up-crossings of zero in the signed probe series -> measured
// cadence in Hz (mean period between fractional crossing positions).
function cadence(signed, skip = 120) {
  const series = signed.slice(skip);
  const crossings = [];
  for (let i = 1; i < series.length; i += 1) {
    if (series[i - 1] <= 0 && series[i] > 0) {
      crossings.push(i - 1 + (-series[i - 1]) / (series[i] - series[i - 1]));
    }
  }
  if (crossings.length < 2) return 0;
  const period = (crossings[crossings.length - 1] - crossings[0]) / (crossings.length - 1);
  return RATE / period;
}

async function measure(page, ticks, axis) {
  const result = await page.evaluate(({ ticks, axis }) => {
    const l = window.__foreplayTissueLab;
    l.state.playing = false;
    l.resetSimulation();
    const parts = l.parts;
    const rests = parts.map((part) => Float32Array.from(part.cage.points));
    const pinned = parts.map((part) => new Set(part.cage.pins));
    let peak = 0;
    let peakTick = 0;
    let peakNonRigid = 0;
    let anchorMax = 0;
    let worstTetMin = Infinity;
    let driftMax = 0;
    let pinError = 0;
    let freeCount = 0;
    let skinPeak = 0;
    let skinPeakTick = 0;
    let skinPeakStats = null;
    const skinRegionPeaks = {};
    // Upper/lower quadrant coverage of the whole-organ skin mask.  "prior top"
    // is the rest-y maximum of the old 52 mm mask (1.2746 breast / 0.9284 glute).
    const priorTop = parts[0].id.startsWith("breast") ? 1.2746 : 0.9284;
    const oldMaskTop = parts[0].id.startsWith("breast") ? 1.2992 : 0.9529;
    const cageTops = {};
    let maskYMin = Infinity;
    let maskYMax = -Infinity;
    for (const part of parts) {
      let top = -Infinity;
      for (let i = 1; i < part.cage.points.length; i += 3) top = Math.max(top, part.cage.points[i]);
      cageTops[part.id] = top;
      const binding = l.wholeSkin.regions.get(part.id);
      if (!binding) continue;
      for (const vertex of binding.maskIndices) {
        const y = l.tinaBodyRest[vertex * 3 + 1];
        maskYMin = Math.min(maskYMin, y);
        maskYMax = Math.max(maskYMax, y);
      }
    }
    const quadrantStats = (partId) => {
      const binding = l.wholeSkin.regions.get(partId);
      const rest = l.tinaBodyRest;
      const pos = l.tinaBodyPositionAttr.array;
      const top = cageTops[partId];
      let upperN = 0, upperMoved = 0, upperSum = 0, lowerN = 0, lowerSum = 0;
      let aboveN = 0, aboveMoved = 0, aboveSum = 0;
      let chestN = 0, chestMoved = 0, chestSum = 0;
      for (const vertex of binding.maskIndices) {
        const y = rest[vertex * 3 + 1];
        const d = Math.hypot(pos[vertex * 3] - rest[vertex * 3],
          pos[vertex * 3 + 1] - rest[vertex * 3 + 1], pos[vertex * 3 + 2] - rest[vertex * 3 + 2]);
        if (y >= top) { upperN += 1; upperSum += d; if (d >= 0.0005) upperMoved += 1; }
        else { lowerN += 1; lowerSum += d; }
        if (y >= priorTop) { aboveN += 1; aboveSum += d; if (d >= 0.0005) aboveMoved += 1; }
        if (y >= oldMaskTop) { chestN += 1; chestSum += d; if (d >= 0.0005) chestMoved += 1; }
      }
      return { cageTop: top, upperN, upperMoved, upperMean: upperN ? upperSum / upperN : 0,
        lowerN, lowerMean: lowerN ? lowerSum / lowerN : 0,
        abovePriorN: aboveN, abovePriorMoved: aboveMoved,
        abovePriorMean: aboveN ? aboveSum / aboveN : 0,
        chestN, chestMoved, chestMean: chestN ? chestSum / chestN : 0 };
    };
    const signed = [];
    for (let k = 0; k < ticks; k += 1) {
      l.advance();
      l.applyWholeSkin();
      const skin = l.wholeSkinStats ? l.wholeSkinStats() : null;
      if (skin && skin.peak > skinPeak) { skinPeak = skin.peak; skinPeakTick = k; skinPeakStats = skin; }
      if (skin) {
        for (const [id, region] of Object.entries(skin.regions)) {
          const current = skinRegionPeaks[id];
          if (!current || region.peak > current.peak) {
            skinRegionPeaks[id] = { ...region, quadrants: quadrantStats(id) };
          }
        }
      }
      let tickDisplacement = 0;
      let tickSigned = 0;
      for (let pi = 0; pi < parts.length; pi += 1) {
        const part = parts[pi];
        const rest = rests[pi];
        const pins = pinned[pi];
        const pos = part.cagePositions;
        const n = part.cage.pointCount;
        let cx = 0, cy = 0, cz = 0, rx = 0, ry = 0, rz = 0, count = 0;
        for (let i = 0; i < n; i += 1) {
          if (pins.has(i)) continue;
          cx += pos[i * 3]; cy += pos[i * 3 + 1]; cz += pos[i * 3 + 2];
          rx += rest[i * 3]; ry += rest[i * 3 + 1]; rz += rest[i * 3 + 2];
          count += 1;
        }
        cx /= count; cy /= count; cz /= count;
        rx /= count; ry /= count; rz /= count;
        for (let i = 0; i < n; i += 1) {
          if (pins.has(i)) continue;
          const dx = pos[i * 3] - rest[i * 3];
          const dy = pos[i * 3 + 1] - rest[i * 3 + 1];
          const dz = pos[i * 3 + 2] - rest[i * 3 + 2];
          tickDisplacement = Math.max(tickDisplacement, Math.hypot(dx, dy, dz));
          tickSigned = Math.abs(dx * axis[0] + dy * axis[1] + dz * axis[2]) > Math.abs(tickSigned)
            ? dx * axis[0] + dy * axis[1] + dz * axis[2] : tickSigned;
          peakNonRigid = Math.max(peakNonRigid,
            Math.hypot(dx - (cx - rx), dy - (cy - ry), dz - (cz - rz)));
        }
        freeCount = count;
      }
      if (tickDisplacement > peak) { peak = tickDisplacement; peakTick = k; }
      signed.push(tickSigned);
      const anchor = l.tinaAnchor ? l.tinaAnchor.position : { x: 0, y: 0, z: 0 };
      anchorMax = Math.max(anchorMax, Math.abs(anchor.x), Math.abs(anchor.y), Math.abs(anchor.z));
      if (l.latest) {
        if (l.latest.worstTet != null) worstTetMin = Math.min(worstTetMin, l.latest.worstTet);
        if (l.latest.volume != null) driftMax = Math.max(driftMax, Math.abs(l.latest.volume - 1) * 100);
      }
    }
    l.refreshPositions();
    l.refreshStats();
    for (let pi = 0; pi < parts.length; pi += 1) {
      const part = parts[pi];
      const rest = rests[pi];
      const pos = part.cagePositions;
      for (const p of part.cage.pins) {
        pinError = Math.max(pinError, Math.hypot(pos[p * 3] - rest[p * 3],
          pos[p * 3 + 1] - rest[p * 3 + 1], pos[p * 3 + 2] - rest[p * 3 + 2]));
      }
    }
    return {
      ticks, freeCount, peak, peakTick, peakNonRigid, anchorMax, pinError,
      worstTetMin: Number.isFinite(worstTetMin) ? worstTetMin : null,
      driftMaxPct: driftMax, rollbacks: l.latest ? l.latest.rollbacks : 0,
      stateRollbacks: l.state.rollbacks, finalTick: l.state.tick, signed,
      skinPeak, skinPeakTick, skinPeakStats, skinRegionPeaks,
      skinMaskY: { min: maskYMin, max: maskYMax },
    };
  }, { ticks, axis });
  result.signedHz = cadence(result.signed);
  delete result.signed;
  return result;
}

/**
 * Measure the whole-organ contact drivers (Press / Grip) from the actual cage
 * positions. The contact frame (`part.contact`) is the same frame the driver
 * uses: whole-organ axis, lateral squeeze axis e1 and e2.
 *
 *   Press: depth = rest free front-most projection along axis - current.
 *   Grip:  depth = rest free e1 extent - current e1 extent.
 *
 * At the tick of maximum depth it records the moved-vertex fraction (>=0.5 mm),
 * the perpendicular silhouette-width gains (e1/e2 extents) and the whole-skin
 * peak; over the whole run it records peak |pos-rest|, min tet volume ratio,
 * min volume ratio and rollbacks.
 */
async function measureContact(page, ticks) {
  return await page.evaluate(({ ticks }) => {
    const l = window.__foreplayTissueLab;
    l.state.playing = false;
    l.resetSimulation();
    const motion = l.settings.motion;
    const ext = (arr, e, free) => {
      let lo = Infinity; let hi = -Infinity;
      for (const i of free) {
        const v = arr[i * 3] * e[0] + arr[i * 3 + 1] * e[1] + arr[i * 3 + 2] * e[2];
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
      return hi - lo;
    };
    const parts = l.parts.map((part) => {
      const n = part.cage.pointCount;
      const rest = Float32Array.from(part.cage.points);
      const pinSet = new Set(part.cage.pins);
      const free = [];
      for (let i = 0; i < n; i += 1) if (!pinSet.has(i)) free.push(i);
      const f = part.contact;
      let axisFront = -Infinity;
      for (const i of free) {
        axisFront = Math.max(axisFront,
          rest[i * 3] * f.axis[0] + rest[i * 3 + 1] * f.axis[1] + rest[i * 3 + 2] * f.axis[2]);
      }
      return { rest, free, f, e1Rest: ext(rest, f.e1, free), e2Rest: ext(rest, f.e2, free), axisFront, cagePositions: part.cagePositions };
    });
    let best = { depth: -1 };
    let peakDisp = 0;
    let volumeMin = 1;
    let worstTetMin = 1;
    let skinPeak = 0;
    for (let k = 0; k < ticks; k += 1) {
      l.advance();
      l.applyWholeSkin();
      let tickDepth = 0;
      for (const p of parts) {
        const pos = p.cagePositions;
        if (motion === "press") {
          let front = -Infinity;
          for (const i of p.free) {
            front = Math.max(front, pos[i * 3] * p.f.axis[0] + pos[i * 3 + 1] * p.f.axis[1]
              + pos[i * 3 + 2] * p.f.axis[2]);
          }
          tickDepth = Math.max(tickDepth, p.axisFront - front);
        } else {
          tickDepth = Math.max(tickDepth, p.e1Rest - ext(pos, p.f.e1, p.free));
        }
        for (const i of p.free) {
          peakDisp = Math.max(peakDisp, Math.hypot(
            pos[i * 3] - p.rest[i * 3], pos[i * 3 + 1] - p.rest[i * 3 + 1],
            pos[i * 3 + 2] - p.rest[i * 3 + 2]));
        }
      }
      if (tickDepth > best.depth) {
        let moved = 0;
        let freeCount = 0;
        let e1GainPct = -Infinity;
        let e2GainPct = -Infinity;
        for (const p of parts) {
          const pos = p.cagePositions;
          for (const i of p.free) {
            const d = Math.hypot(pos[i * 3] - p.rest[i * 3], pos[i * 3 + 1] - p.rest[i * 3 + 1],
              pos[i * 3 + 2] - p.rest[i * 3 + 2]);
            if (d >= 0.0005) moved += 1;
            freeCount += 1;
          }
          e1GainPct = Math.max(e1GainPct, (ext(pos, p.f.e1, p.free) / p.e1Rest - 1) * 100);
          e2GainPct = Math.max(e2GainPct, (ext(pos, p.f.e2, p.free) / p.e2Rest - 1) * 100);
        }
        const skin = l.wholeSkinStats();
        best = {
          depth: tickDepth, tick: k, moved, freeCount,
          movedFraction: freeCount ? moved / freeCount : 0,
          e1GainPct, e2GainPct, silhouetteGainPct: Math.max(e1GainPct, e2GainPct),
          skinPeak: skin ? skin.peak : 0, skinMoved: skin ? skin.moved : 0,
          skinCount: skin ? skin.count : 0,
        };
        if (skin && skin.peak > skinPeak) skinPeak = skin.peak;
      }
      if (l.latest) {
        if (l.latest.volume != null) volumeMin = Math.min(volumeMin, l.latest.volume);
        if (l.latest.worstTet != null) worstTetMin = Math.min(worstTetMin, l.latest.worstTet);
      }
    }
    l.refreshPositions();
    l.refreshStats();
    return {
      ticks, motion, depthPeakMm: best.depth * 1000, peakTick: best.tick,
      movedPeak: best.moved, freeCount: best.freeCount, movedFraction: best.movedFraction,
      e1GainPct: best.e1GainPct, e2GainPct: best.e2GainPct,
      silhouetteGainPct: best.silhouetteGainPct,
      skinPeak: best.skinPeak, skinPeakMax: skinPeak, skinMoved: best.skinMoved, skinCount: best.skinCount,
      peakDispMm: peakDisp * 1000, volumeMin, worstTetMin,
      rollbacks: l.state.rollbacks, stateRollbacks: l.state.rollbacks, finalTick: l.state.tick,
    };
  }, { ticks });
}

async function measureRing(page, driveTicks = 240, tailTicks = 600) {
  const raw = await page.evaluate(({ driveTicks, tailTicks }) => {
    const l = window.__foreplayTissueLab;
    const amplitude = l.settings.amplitude;
    // The ring gate measures the material ring about the rest pose, so the
    // constant gravity sag (which offsets the equilibrium) is turned off for
    // this measurement only and restored afterwards.
    const gravity = l.settings.gravity;
    l.settings.gravity = 0;
    l.state.playing = false;
    l.resetSimulation();
    const samples = [];
    let worstTetMin = Infinity;
    let driftMax = 0;
    for (let k = 0; k < driveTicks + tailTicks; k += 1) {
      if (k === driveTicks) l.settings.amplitude = 0;
      l.advance();
      let displacement = 0;
      let signed = 0;
      for (const part of l.parts) {
        const pos = part.cagePositions;
        const rest = part.cage.points;
        for (let i = 0; i < part.cage.pointCount; i += 1) {
          const dx = pos[i * 3] - rest[i * 3];
          const dy = pos[i * 3 + 1] - rest[i * 3 + 1];
          const dz = pos[i * 3 + 2] - rest[i * 3 + 2];
          const m = Math.hypot(dx, dy, dz);
          if (m > displacement) displacement = m;
          if (Math.abs(dy) > Math.abs(signed)) signed = dy;
        }
      }
      samples.push([Number(displacement.toFixed(6)), Number(signed.toFixed(6))]);
      if (l.latest) {
        if (l.latest.worstTet != null) worstTetMin = Math.min(worstTetMin, l.latest.worstTet);
        if (l.latest.volume != null) driftMax = Math.max(driftMax, Math.abs(l.latest.volume - 1) * 100);
      }
    }
    l.settings.amplitude = amplitude;
    l.settings.gravity = gravity;
    return { samples, rollbacks: l.state.rollbacks, worstTetMin, driftMax };
  }, { driveTicks, tailTicks });
  const drive = raw.samples.slice(0, driveTicks);
  const tail = raw.samples.slice(driveTicks);
  const drivePeak = Math.max(...drive.map((s) => s[0]));
  const stopDisplacement = tail[0][0];
  let halfLifeTicks = -1;
  for (let i = 1; i < tail.length; i += 1) {
    if (tail[i][0] < stopDisplacement / 2) { halfLifeTicks = i; break; }
  }
  // Visible rebound peaks: local maxima of the envelope after the stop, ignoring
  // the immediate stop sample and plateau noise below 0.5 mm.
  let rebounds = 0;
  let lastPeak = -100;
  const reboundAmplitudes = [];
  for (let i = 5; i < tail.length - 1; i += 1) {
    if (tail[i][0] > tail[i - 1][0] && tail[i][0] >= tail[i + 1][0] && tail[i][0] >= 0.0005) {
      if (i - lastPeak > 10) { rebounds += 1; lastPeak = i; reboundAmplitudes.push(tail[i][0]); }
      else if (tail[i][0] > tail[lastPeak][0]) { lastPeak = i; reboundAmplitudes[reboundAmplitudes.length - 1] = tail[i][0]; }
    }
  }
  let oscillations = 0;
  const stopSign = Math.sign(tail[0][1]) || 1;
  let lastSign = stopSign;
  let firstCross = -1;
  for (let i = 1; i < tail.length; i += 1) {
    if (Math.abs(tail[i][1]) < 0.0001) continue; // 0.1 mm deadband against noise
    const sign = Math.sign(tail[i][1]);
    if (sign !== lastSign) { oscillations += 1; lastSign = sign; if (firstCross < 0) firstCross = i; }
  }
  let oppositePeak = 0;
  if (firstCross >= 0) {
    for (let i = firstCross; i < tail.length; i += 1) oppositePeak = Math.max(oppositePeak, Math.abs(tail[i][1]));
  }
  return {
    driveTicks, tailTicks, drivePeak, stopDisplacement, halfLifeTicks,
    halfLifeSeconds: Number((halfLifeTicks / RATE).toFixed(3)),
    rebounds, reboundAmplitudes: reboundAmplitudes.map((v) => Number(v.toFixed(5))),
    oscillations, overshoot: stopDisplacement ? Number((oppositePeak / stopDisplacement).toFixed(3)) : 0,
    rollbacks: raw.rollbacks, worstTetMin: raw.worstTetMin, driftMaxPct: raw.driftMax,
    tailSampleEvery10Ticks: tail.filter((_, i) => i % 10 === 0).map((s) => Number((s[0] * 1000).toFixed(2))),
  };
}

async function measureCurvature(page) {
  return page.evaluate(() => {
    const l = window.__foreplayTissueLab;
    const out = {};
    for (const ragdoll of [false, true]) {
      l.state.playing = false;
      l.settings.ragdoll = ragdoll;
      l.resetSimulation();
      const skin = l.wholeSkin;
      const rest = l.tinaBodyRest;
      const pos = l.tinaBodyPositionAttr.array;
      const tris = skin.maskTriangles;
      const edges = new Map();
      for (let t = 0; t < tris.length; t += 3) {
        const a = tris[t], b = tris[t + 1], c = tris[t + 2];
        for (const [x, y] of [[a, b], [b, c], [c, a]]) {
          const key = x < y ? `${x}_${y}` : `${y}_${x}`;
          if (!edges.has(key)) edges.set(key, []);
          edges.get(key).push(t);
        }
      }
      const edgeTris = [...edges.values()].filter((v) => v.length === 2).map((v) => v[0]);
      const normalsOf = (P) => {
        const n = new Float32Array(tris.length);
        for (let t = 0; t < tris.length; t += 3) {
          const a = tris[t], b = tris[t + 1], c = tris[t + 2];
          const ux = P[b * 3] - P[a * 3], uy = P[b * 3 + 1] - P[a * 3 + 1], uz = P[b * 3 + 2] - P[a * 3 + 2];
          const vx = P[c * 3] - P[a * 3], vy = P[c * 3 + 1] - P[a * 3 + 1], vz = P[c * 3 + 2] - P[a * 3 + 2];
          const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
          const L = Math.hypot(nx, ny, nz) || 1;
          n[t] = nx / L; n[t + 1] = ny / L; n[t + 2] = nz / L;
        }
        return n;
      };
      const restN = normalsOf(rest);
      let maxAngle = 0, maxAngleTick = 0, maxLap = 0, maxDisp = 0;
      for (let k = 0; k < 480; k += 1) {
        l.advance();
        l.applyWholeSkin();
        const n = normalsOf(pos);
        for (const t of edgeTris) {
          const r1 = restN[t * 3] * restN[t * 3 + 3] + restN[t * 3 + 1] * restN[t * 3 + 4] + restN[t * 3 + 2] * restN[t * 3 + 5];
          const d1 = n[t * 3] * n[t * 3 + 3] + n[t * 3 + 1] * n[t * 3 + 4] + n[t * 3 + 2] * n[t * 3 + 5];
          const change = Math.abs(Math.acos(Math.max(-1, Math.min(1, d1))) - Math.acos(Math.max(-1, Math.min(1, r1))));
          if (change > maxAngle) { maxAngle = change; maxAngleTick = k; }
        }
        for (const v of skin.affectedVertices) {
          if (!skin.mask[v]) continue;
          const d = Math.hypot(pos[v * 3] - rest[v * 3], pos[v * 3 + 1] - rest[v * 3 + 1], pos[v * 3 + 2] - rest[v * 3 + 2]);
          if (d > maxDisp) maxDisp = d;
        }
      }
      out[ragdoll ? "ragdoll" : "weights"] = { maxDihedralChangeDeg: Number((maxAngle * 180 / Math.PI).toFixed(2)), maxAngleTick, maxDispMm: Number((maxDisp * 1000).toFixed(2)) };
    }
    l.settings.ragdoll = true;
    l.resetSimulation();
    return out;
  });
}

async function measureRun(page, ticks = 2400) {
  const raw = await page.evaluate((ticks) => {
    const l = window.__foreplayTissueLab;
    l.state.playing = false;
    l.resetSimulation();
    const parts = l.parts;
    const rests = parts.map((p) => Float32Array.from(p.cage.points));
    const pins = parts.map((p) => new Set(p.cage.pins));
    let worstTetMin = Infinity;
    let driftMax = 0;
    const best = parts.map(() => 0);
    const bi = parts.map(() => 0);
    for (let k = 0; k < ticks; k += 1) {
      l.advance();
      for (let pi = 0; pi < parts.length; pi += 1) {
        const part = parts[pi];
        const pos = part.cagePositions;
        const rest = rests[pi];
        for (let i = 0; i < part.cage.pointCount; i += 1) {
          if (pins[pi].has(i)) continue;
          const d = Math.hypot(pos[i * 3] - rest[i * 3], pos[i * 3 + 1] - rest[i * 3 + 1], pos[i * 3 + 2] - rest[i * 3 + 2]);
          if (d > best[pi]) { best[pi] = d; bi[pi] = i; }
        }
      }
      if (l.latest) {
        if (l.latest.worstTet != null) worstTetMin = Math.min(worstTetMin, l.latest.worstTet);
        if (l.latest.volume != null) driftMax = Math.max(driftMax, Math.abs(l.latest.volume - 1) * 100);
      }
    }
    const rollbacks = l.state.rollbacks;
    l.resetSimulation();
    const ys = parts.map(() => []);
    const xs = parts.map(() => []);
    for (let k = 0; k < ticks; k += 1) {
      l.advance();
      for (let pi = 0; pi < parts.length; pi += 1) {
        const pos = parts[pi].cagePositions;
        ys[pi].push(pos[bi[pi] * 3 + 1] - rests[pi][bi[pi] * 3 + 1]);
        xs[pi].push(pos[bi[pi] * 3] - rests[pi][bi[pi] * 3]);
      }
    }
    return { ys, xs, best, bi, frequency: l.settings.frequency,
      rollbacks, worstTetMin, driftMaxPct: driftMax };
  }, ticks);
  const f = raw.frequency;
  const start = 240;
  const amp = (sig, freq) => {
    let re = 0, im = 0, n = 0;
    for (let k = start; k < sig.length; k += 1) {
      const w = (2 * Math.PI * freq * k) / RATE;
      re += sig[k] * Math.cos(w); im -= sig[k] * Math.sin(w); n += 1;
    }
    return (2 * Math.hypot(re, im)) / n;
  };
  const phase = (sig, freq) => {
    let re = 0, im = 0;
    for (let k = start; k < sig.length; k += 1) {
      const w = (2 * Math.PI * freq * k) / RATE;
      re += sig[k] * Math.cos(w); im -= sig[k] * Math.sin(w);
    }
    return Math.atan2(im, re);
  };
  const drive = [];
  for (let k = 0; k < ticks; k += 1) {
    const ph = (Math.PI * f * k) / RATE;
    drive.push(0.6616 - Math.pow(Math.abs(Math.sin(ph)), 2 / 3) + 0.25 * Math.cos(2 * ph) + 0.30 * Math.cos(4 * ph));
  }
  const drivePhase = phase(drive, f);
  const cadenceAmp = Math.max(amp(raw.ys[0], f), amp(raw.ys[1], f));
  const harmonic2 = Math.max(amp(raw.ys[0], 2 * f), amp(raw.ys[1], 2 * f));
  const dispPhase = phase(raw.ys[0], f);
  let lag = ((drivePhase - dispPhase) / (2 * Math.PI * f)) * RATE;
  lag = ((lag % (RATE / f)) + RATE / f) % (RATE / f);
  let dot = 0, nl = 0, nr = 0;
  for (let k = start; k < ticks; k += 1) {
    dot += raw.xs[0][k] * raw.xs[1][k]; nl += raw.xs[0][k] ** 2; nr += raw.xs[1][k] ** 2;
  }
  const xCorrelation = dot / Math.sqrt(nl * nr || 1);
  return { ticks, frequency: f, cadenceAmpMm: Number((cadenceAmp * 1000).toFixed(2)),
    harmonic2Mm: Number((harmonic2 * 1000).toFixed(2)),
    phaseLagTicks: Number(lag.toFixed(1)), phaseLagMs: Number(((lag / RATE) * 1000).toFixed(1)),
    xCorrelationLR: Number(xCorrelation.toFixed(3)),
    peakMm: Number((Math.max(...raw.best) * 1000).toFixed(2)), best: raw.best, bi: raw.bi,
    rollbacks: raw.rollbacks, worstTetMin: raw.worstTetMin, driftMaxPct: raw.driftMaxPct };
}

async function measureSwing(page, ticks = 720) {
  const raw = await page.evaluate((ticks) => {
    const l = window.__foreplayTissueLab;
    l.state.playing = false;
    l.resetSimulation();
    const parts = l.parts;
    const rests = parts.map((p) => Float32Array.from(p.cage.points));
    const pins = parts.map((p) => new Set(p.cage.pins));
    let worstTetMin = Infinity;
    const best = parts.map(() => 0);
    const bi = parts.map(() => 0);
    for (let k = 0; k < ticks; k += 1) {
      l.advance();
      for (let pi = 0; pi < parts.length; pi += 1) {
        const pos = parts[pi].cagePositions;
        const rest = rests[pi];
        for (let i = 0; i < parts[pi].cage.pointCount; i += 1) {
          if (pins[pi].has(i)) continue;
          const d = Math.hypot(pos[i * 3] - rest[i * 3], pos[i * 3 + 1] - rest[i * 3 + 1], pos[i * 3 + 2] - rest[i * 3 + 2]);
          if (d > best[pi]) { best[pi] = d; bi[pi] = i; }
        }
      }
      if (l.latest && l.latest.worstTet != null) worstTetMin = Math.min(worstTetMin, l.latest.worstTet);
    }
    const rollbacks = l.state.rollbacks;
    l.resetSimulation();
    const zs = parts.map(() => []);
    const xs = parts.map(() => []);
    for (let k = 0; k < ticks; k += 1) {
      l.advance();
      for (let pi = 0; pi < parts.length; pi += 1) {
        const pos = parts[pi].cagePositions;
        zs[pi].push(pos[bi[pi] * 3 + 2] - rests[pi][bi[pi] * 3 + 2]);
        xs[pi].push(pos[bi[pi] * 3] - rests[pi][bi[pi] * 3]);
      }
    }
    return { zs, xs, best, worstTetMin, rollbacks };
  }, ticks);
  const corr = (a, b) => {
    let dot = 0, na = 0, nb = 0;
    for (let k = 240; k < a.length; k += 1) { dot += a[k] * b[k]; na += a[k] ** 2; nb += b[k] ** 2; }
    return dot / Math.sqrt(na * nb || 1);
  };
  const alpha = [];
  for (let k = 0; k < ticks; k += 1) {
    const u = (k % 240) / 240;
    let a = 0;
    if (u < 0.18) a = -Math.sin(Math.PI * u / 0.18);
    else if (u < 0.48) a = 2 * Math.sin(Math.PI * (u - 0.18) / 0.30);
    else if (u < 0.62) a = -Math.sin(Math.PI * (u - 0.48) / 0.14);
    alpha.push(a);
  }
  let bestLag = 0, bestCorr = 0;
  for (let lag = -20; lag <= 60; lag += 1) {
    let dot = 0, na = 0, nb = 0;
    for (let k = 240; k < ticks - 60; k += 1) {
      dot += alpha[k] * raw.zs[0][k + lag]; na += alpha[k] ** 2; nb += raw.zs[0][k + lag] ** 2;
    }
    const c = Math.abs(dot / Math.sqrt(na * nb || 1));
    if (c > bestCorr) { bestCorr = c; bestLag = lag; }
  }
  return { ticks, peakLmm: Number((raw.best[0] * 1000).toFixed(2)), peakRmm: Number((raw.best[1] * 1000).toFixed(2)),
    zCorrelationLR: Number(corr(raw.zs[0], raw.zs[1]).toFixed(3)),
    xCorrelationLR: Number(corr(raw.xs[0], raw.xs[1]).toFixed(3)),
    phaseLagTicks: bestLag, phaseCorrelation: Number(bestCorr.toFixed(3)),
    rollbacks: raw.rollbacks, worstTetMin: raw.worstTetMin };
}

async function settleAt(page, tick) {
  await page.evaluate((tick) => {
    const l = window.__foreplayTissueLab;
    l.state.playing = false;
    l.resetSimulation();
    while (l.state.tick < tick) l.advance();
    l.refreshPositions();
    l.refreshStats();
  }, tick);
  await page.waitForTimeout(220);
}

async function screenshot(page, name) {
  // Scroll the dialog so the lab sits just below its sticky title bar; the
  // element screenshot then captures the whole lab, not the surrounding doc.
  await page.evaluate(() => {
    const root = document.querySelector("[data-persona-tissue-lab]");
    const dialog = root.closest("dialog");
    if (dialog) {
      dialog.scrollTop += root.getBoundingClientRect().top - dialog.getBoundingClientRect().top - 76;
    }
  });
  await page.waitForTimeout(220);
  const rect = await page.evaluate(() => {
    const box = document.querySelector("[data-persona-tissue-lab]").getBoundingClientRect();
    return { x: Math.round(box.x), y: Math.round(box.y),
      width: Math.round(box.width), height: Math.round(box.height) };
  });
  // Clip screenshot (the locator screenshot would scroll the dialog back and
  // put the lab under the sticky document title bar).
  await page.screenshot({ path: path.join(MEDIA, name), clip: rect });
  console.log(`wrote docs/persona/tissue-review-media/${name} (${rect.width}x${rect.height})`);
}

async function setSlider(page, key, value) {
  const out = await page.evaluate(({ key, value }) => {
    const input = document.querySelector(`[data-set="${key}"]`);
    input.value = String(value);
    input.dispatchEvent(new Event("input", { bubbles: true }));
    input.dispatchEvent(new Event("change", { bubbles: true }));
    return document.querySelector(`[data-out="${key}"]`).textContent;
  }, { key, value });
  await page.waitForTimeout(60);
  return out;
}

async function waitBody(page, id, partCount) {
  await page.waitForFunction(({ id, partCount }) => {
    const l = window.__foreplayTissueLab;
    return l.settings.body === id && l.parts.length === partCount;
  }, { id, partCount }, { timeout: 30000 });
}

(async () => {
  const browser = await chromium.launch({ executablePath: CHROMIUM, headless: true });
  const page = await browser.newPage({ viewport: { width: 1440, height: 1100 }, deviceScaleFactor: 1 });
  const errors = [];
  page.on("pageerror", (error) => errors.push(String(error)));
  await page.goto(URL);
  await page.waitForFunction(() => window.__foreplayTissueLab?.state?.ready, null, { timeout: 30000 });
  // Widen the review dialog so the lab is captured at the documented 1280 px width.
  await page.evaluate(() => {
    const dialog = document.querySelector("[data-persona-tissue-lab]").closest("dialog");
    if (dialog) { dialog.style.width = "1320px"; dialog.style.maxWidth = "none"; }
  });
  await page.waitForTimeout(500);

  const initial = await page.evaluate(() => {
    const l = window.__foreplayTissueLab;
    return { body: l.settings.body, parts: l.parts.map((p) => p.id),
      tets: l.parts[0].cage.tetCount, amplitudeMax: document.querySelector('[data-set="amplitude"]').max };
  });
  check(initial.body === "block" && initial.tets === 1296,
    `lab opens on Block level 3 (${initial.tets} tets), amplitude max ${initial.amplitudeMax}`);

  // Block benchmark still behaves (the node verifier compares the exact numbers).
  const blockRun = await measure(page, 240, [0, 1, 0]);
  measurements.blockBounce = blockRun;
  check(blockRun.rollbacks === 0 && blockRun.peak > 0.005,
    `Block bounce still runs (${(blockRun.peak * 1000).toFixed(1)} mm peak, 0 rollbacks)`);

  // --- Tina breasts ---------------------------------------------------------
  await page.click('[data-body="breasts"]');
  await waitBody(page, "breasts", 2);
  await page.waitForTimeout(250);
  const breastIds = await page.evaluate(() => window.__foreplayTissueLab.parts.map((p) => p.id));
  check(breastIds.join(",") === "breast_left,breast_right", `Body button Tina · breasts loads ${breastIds.join(", ")}`);

  const maxAmp = await page.evaluate(() => document.querySelector('[data-set="amplitude"]').max);
  check(maxAmp === "30", `Tina Motion level slider is re-ranged to 0..30 (max ${maxAmp})`);

  await page.evaluate(() => {
    const l = window.__foreplayTissueLab;
    l.state.playing = false;
    l.resetSimulation();
  });
  await page.waitForTimeout(220);
  await screenshot(page, "jiggle-lab-tina-breasts-bounce-rest.png");

  const breastBounce = await measure(page, 480, [0, 1, 0]);
  measurements.breastBounce = breastBounce;
  console.log("breast bounce:", JSON.stringify({ ...breastBounce, signed: undefined }));
  check(breastBounce.peak > 0.008,
    `Tina breast Bounce: actual max |pos-rest| = ${(breastBounce.peak * 1000).toFixed(1)} mm (was 0.7-3.1 mm)`);
  check(breastBounce.peakNonRigid > 0.003,
    `Tina breast Bounce: non-rigid residual ${(breastBounce.peakNonRigid * 1000).toFixed(1)} mm after removing mean translation`);
  check(breastBounce.anchorMax === 0 && breastBounce.pinError < 1e-5,
    `Tina breast Bounce: body anchor stays [0,0,0] (max ${breastBounce.anchorMax}) and pinned rim error ${(breastBounce.pinError * 1e6).toFixed(2)} µm`);
  check(breastBounce.rollbacks === 0, `Tina breast Bounce: 0 rollbacks (30 s steady-state probe in verify_wasm)`);
  const breastSkin = breastBounce.skinPeakStats;
  check(breastBounce.skinPeak > 0.008 && breastSkin.moved >= 200 && breastSkin.maskAreaCm2 > 100,
    `Tina breast Bounce moves the WHOLE organ skin: ${(breastBounce.skinPeak * 1000).toFixed(1)} mm skin peak, mean ${(breastSkin.mean * 1000).toFixed(2)} mm, ` +
    `${breastSkin.moved}/${breastSkin.count} body verts >=0.5 mm, ${(breastSkin.maskAreaCm2 / 2).toFixed(1)} cm² per breast bound (was a 26.5 cm² cup)`);
  const breastRegions = breastBounce.skinRegionPeaks;
  check(breastRegions.breast_left && breastRegions.breast_right
        && breastRegions.breast_left.peak > 0.008 && breastRegions.breast_right.peak > 0.008,
    `Tina breasts: both regions move the whole skin (left peak ${(breastRegions.breast_left.peak * 1000).toFixed(1)} mm / ` +
    `${breastRegions.breast_left.maskAreaCm2.toFixed(1)} cm², right peak ${(breastRegions.breast_right.peak * 1000).toFixed(1)} mm / ` +
    `${breastRegions.breast_right.maskAreaCm2.toFixed(1)} cm²)`);
  const blq = breastRegions.breast_left.quadrants;
  const brq = breastRegions.breast_right.quadrants;
  check(breastBounce.skinMaskY.max >= 1.299 && breastBounce.skinMaskY.min <= 1.1711 && blq.upperMoved >= 50 && brq.upperMoved >= 50,
    `Tina breast mask now covers the upper pole: rest y ${breastBounce.skinMaskY.min.toFixed(4)}..${breastBounce.skinMaskY.max.toFixed(4)} ` +
    `(was 1.1998..1.2746), ${blq.upperMoved}/${blq.upperN} (L) and ${brq.upperMoved}/${brq.upperN} (R) verts above the cage top move >=0.5 mm, ` +
    `upper mean ${(blq.upperMean * 1000).toFixed(2)}/${(brq.upperMean * 1000).toFixed(2)} mm vs lower ${(blq.lowerMean * 1000).toFixed(2)}/${(brq.lowerMean * 1000).toFixed(2)} mm`);
  check(blq.abovePriorMoved >= 20 && brq.abovePriorMoved >= 20,
    `Tina breast upper pole above the OLD mask top (y>=1.2746) now moves: L ${blq.abovePriorMoved}/${blq.abovePriorN} (mean ${(blq.abovePriorMean * 1000).toFixed(2)} mm), ` +
    `R ${brq.abovePriorMoved}/${brq.abovePriorN} (mean ${(brq.abovePriorMean * 1000).toFixed(2)} mm)`);
  check(breastBounce.skinMaskY.max >= 1.3265 && blq.chestMoved >= 20 && brq.chestMoved >= 20
        && blq.chestMean > 0.001 && brq.chestMean > 0.001,
    `Tina chest follows the breast: mask reaches rest y ${breastBounce.skinMaskY.max.toFixed(4)} (was 1.2992), ` +
    `${blq.chestMoved}/${blq.chestN} (L) and ${brq.chestMoved}/${brq.chestN} (R) verts ABOVE the old 1.2992 top move >=0.5 mm, ` +
    `chest mean ${(blq.chestMean * 1000).toFixed(2)}/${(brq.chestMean * 1000).toFixed(2)} mm; ` +
    `${(breastSkin.maskAreaCm2 / 2).toFixed(0)} cm² per breast (was 132)`);
  await settleAt(page, breastBounce.peakTick + 1);
  await screenshot(page, "jiggle-lab-tina-breasts-bounce-peak.png");

  // --- post-stop ring: default Tina feel keeps ringing after the drive -------
  const ring = await measureRing(page);
  measurements.breastRing = ring;
  console.log("breast post-stop ring:", JSON.stringify(ring));
  check(ring.rollbacks === 0 && ring.worstTetMin > 0.5,
    `Tina default ring: 0 rollbacks, worst tet ${ring.worstTetMin.toFixed(2)} over ${ring.driveTicks + ring.tailTicks} ticks`);
  check(ring.halfLifeTicks >= 15,
    `Tina default ring: half-life ${ring.halfLifeTicks} ticks (${ring.halfLifeSeconds} s) vs 6 ticks (0.05 s) before feel tuning`);
  check(ring.rebounds >= 2 && ring.oscillations >= 3 && ring.overshoot >= 0.05,
    `Tina default ring: ${ring.rebounds} visible rebounds ${JSON.stringify(ring.reboundAmplitudes)} m, ${ring.oscillations} direction reversals, overshoot ${(ring.overshoot * 100).toFixed(0)} % of stop displacement`);
  check(ring.drivePeak > 0.02 && ring.drivePeak < 0.045,
    `Tina default drive peak ${(ring.drivePeak * 1000).toFixed(1)} mm stays below the 45 mm displacement cap`);

  // --- poke / curvature: Ragdoll depth field vs the raw per-vertex field ------
  const curvature = await measureCurvature(page);
  measurements.curvature = curvature;
  console.log("curvature:", JSON.stringify(curvature));
  check(curvature.ragdoll.maxDihedralChangeDeg < curvature.weights.maxDihedralChangeDeg * 0.9,
    `Ragdoll field lowers the worst surface bend: ${curvature.weights.maxDihedralChangeDeg}° (raw weights) -> ${curvature.ragdoll.maxDihedralChangeDeg}° (ragdoll), ` +
    `displacement peak ${curvature.weights.maxDispMm} -> ${curvature.ragdoll.maxDispMm} mm`);

  // --- Sway -----------------------------------------------------------------
  await page.click('[data-motion="sway"]');
  await page.waitForFunction(() => window.__foreplayTissueLab.settings.motion === "sway");
  const breastSway = await measure(page, 480, [1, 0, 0]);
  measurements.breastSway = breastSway;
  console.log("breast sway:", JSON.stringify({ ...breastSway, signed: undefined }));
  check(breastSway.peak > 0.01 && breastSway.peakNonRigid > 0.003 && breastSway.rollbacks === 0,
    `Tina breast Sway: actual ${(breastSway.peak * 1000).toFixed(1)} mm peak, non-rigid ${(breastSway.peakNonRigid * 1000).toFixed(1)} mm, 0 rollbacks`);
  check(breastSway.skinPeak > 0.008 && breastSway.skinPeakStats.moved >= 200,
    `Tina breast Sway moves the whole skin: ${(breastSway.skinPeak * 1000).toFixed(1)} mm, ${breastSway.skinPeakStats.moved}/${breastSway.skinPeakStats.count} body verts >=0.5 mm`);
  await settleAt(page, breastSway.peakTick + 1);
  await screenshot(page, "jiggle-lab-tina-breasts-sway-peak.png");

  // --- RUN: rhythm locked to the step cadence ---------------------------------
  await page.click('[data-motion="run"]');
  await page.waitForFunction(() => window.__foreplayTissueLab.settings.motion === "run");
  const runFrequency = await page.evaluate(() => window.__foreplayTissueLab.settings.frequency);
  check(Math.abs(runFrequency - 2.8) < 1e-6, `Run selects a 2.8 steps/s cadence (${runFrequency})`);
  const breastRun = await measureRun(page, 2400);
  measurements.breastRun = breastRun;
  console.log("breast run:", JSON.stringify(breastRun));
  check(breastRun.rollbacks === 0 && breastRun.worstTetMin > 0.5,
    `Tina breast Run 20 s: 0 rollbacks, worst tet ${breastRun.worstTetMin.toFixed(2)}, peak ${breastRun.peakMm} mm`);
  check(breastRun.cadenceAmpMm > 1.5 && breastRun.harmonic2Mm > 0.1,
    `Tina breast Run has spectral peaks at cadence (${breastRun.cadenceAmpMm} mm at ${runFrequency} Hz) and 2× (${breastRun.harmonic2Mm} mm at ${(2 * runFrequency).toFixed(1)} Hz)`);
  check(breastRun.xCorrelationLR < -0.5,
    `Run left/right lateral alternation: x correlation ${breastRun.xCorrelationLR}`);
  check(breastRun.phaseLagTicks > 2 && breastRun.phaseLagTicks < 40,
    `Run phase lag at cadence: ${breastRun.phaseLagTicks} ticks (${breastRun.phaseLagMs} ms)`);

  // --- SWING: wind-up -> slash -> recover torso yaw pulse ---------------------
  await page.click('[data-motion="swing"]');
  await page.waitForFunction(() => window.__foreplayTissueLab.settings.motion === "swing");
  const breastSwing = await measureSwing(page, 720);
  measurements.breastSwing = breastSwing;
  console.log("breast swing:", JSON.stringify(breastSwing));
  check(breastSwing.rollbacks === 0 && breastSwing.worstTetMin > 0.5 && breastSwing.peakLmm > 4 && breastSwing.peakRmm > 4,
    `Tina breast Swing: 0 rollbacks, worst tet ${breastSwing.worstTetMin.toFixed(2)}, peak L/R ${breastSwing.peakLmm}/${breastSwing.peakRmm} mm`);
  check(breastSwing.zCorrelationLR < -0.5,
    `Swing left/right breasts swing opposite phase: z correlation ${breastSwing.zCorrelationLR}`);
  check(breastSwing.phaseLagTicks > 2 && breastSwing.phaseLagTicks < 50 && breastSwing.phaseCorrelation > 0.4,
    `Swing lag vs torso yaw pulse: ${breastSwing.phaseLagTicks} ticks (corr ${breastSwing.phaseCorrelation})`);

  // --- external anchor API: per-tick setAnchorMotion drives the same path -----
  const anchorProbe = await page.evaluate(() => {
    const l = window.__foreplayTissueLab;
    const amp = l.settings.amplitude;
    l.settings.amplitude = 0;
    l.resetSimulation();
    const rest = l.parts.map((p) => Float32Array.from(p.cage.points));
    let peak = 0;
    for (let k = 0; k < 60; k += 1) {
      l.setAnchorMotion([0, 1.5, 0], [0, 0, 0], [0, 1.2, 0]);
      l.advance();
      for (let pi = 0; pi < l.parts.length; pi += 1) {
        const pos = l.parts[pi].cagePositions;
        for (let i = 0; i < l.parts[pi].cage.pointCount; i += 1) {
          peak = Math.max(peak, Math.hypot(pos[i * 3] - rest[pi][i * 3], pos[i * 3 + 1] - rest[pi][i * 3 + 1], pos[i * 3 + 2] - rest[pi][i * 3 + 2]));
        }
      }
    }
    l.clearAnchorMotion();
    l.settings.amplitude = amp;
    l.resetSimulation();
    return { peak, hasSetters: typeof l.setAnchorMotion === "function" && typeof l.clearAnchorMotion === "function" };
  });
  measurements.anchorProbe = anchorProbe;
  check(anchorProbe.hasSetters && anchorProbe.peak > 0.0003,
    `External anchor API (setAnchorMotion) drives tissue: peak ${(anchorProbe.peak * 1000).toFixed(2)} mm`);

  // --- Pinch ----------------------------------------------------------------
  await page.click('[data-motion="pinch"]');
  await page.waitForFunction(() => window.__foreplayTissueLab.settings.motion === "pinch");
  const breastPinch = await measure(page, 360, [1, 0, 0]);
  measurements.breastPinch = breastPinch;
  console.log("breast pinch:", JSON.stringify({ ...breastPinch, signed: undefined }));
  const pinchState = await page.evaluate(() => {
    const l = window.__foreplayTissueLab;
    l.state.playing = false;
    l.resetSimulation();
    let best = 0, bestTick = 0;
    for (let k = 0; k < 360; k += 1) {
      l.advance();
      const lag = l.latest.lag;
      if (lag > best) { best = lag; bestTick = k; }
    }
    while (l.state.tick < bestTick + 1) l.advance();
    l.refreshPositions();
    l.refreshStats();
    return { bestTick, visible: l.parts.every((p) => p.pinchVisual.visible),
      active: [...l.state.colliders.values()].every((c) => c.active) };
  });
  await page.waitForTimeout(220);
  await screenshot(page, "jiggle-lab-tina-pinch.png");
  check(breastPinch.peak > 0.005 && breastPinch.rollbacks === 0 && pinchState.visible && pinchState.active,
    `Tina Pinch still works: ${(breastPinch.peak * 1000).toFixed(1)} mm deformation, pinch sphere visible=${pinchState.visible}`);
  check(breastPinch.skinPeak > 0.005 && breastPinch.skinPeakStats.moved >= 100,
    `Tina Pinch skin deformation is also whole-organ: ${(breastPinch.skinPeak * 1000).toFixed(1)} mm, ${breastPinch.skinPeakStats.moved}/${breastPinch.skinPeakStats.count} body verts >=0.5 mm`);

  // --- whole-organ plate PRESS (one local-frame plane, whole-organ axis) -----
  check(await page.isVisible('[data-motion="press"]') && await page.isVisible('[data-motion="grip"]'),
    "Tina offers whole-organ Press and Grip motion buttons alongside Bounce / Sway / Pinch");
  await page.click('[data-motion="press"]');
  await page.waitForFunction(() => window.__foreplayTissueLab.settings.motion === "press");
  const breastPress = await measureContact(page, 240);
  measurements.breastPress = breastPress;
  console.log("breast press:", JSON.stringify(breastPress));
  check(breastPress.rollbacks === 0 && breastPress.depthPeakMm >= 10 && breastPress.depthPeakMm <= 14,
    `Tina breast Press compresses ${breastPress.depthPeakMm.toFixed(1)} mm with 0 rollbacks (one whole-organ plate)`);
  check(breastPress.movedFraction >= 0.9 && breastPress.silhouetteGainPct >= 5,
    `Tina breast Press moves ${breastPress.movedPeak}/${breastPress.freeCount} free cage verts >=0.5 mm ` +
    `(${(breastPress.movedFraction * 100).toFixed(0)}%), silhouette width grows ${breastPress.silhouetteGainPct.toFixed(2)}% ` +
    `(e1 ${breastPress.e1GainPct.toFixed(2)}%, e2 ${breastPress.e2GainPct.toFixed(2)}%), peak ${breastPress.peakDispMm.toFixed(1)} mm`);
  check(breastPress.skinPeak > 0.008 && breastPress.skinMoved >= 180,
    `Tina breast Press deforms the whole skin: ${(breastPress.skinPeak * 1000).toFixed(1)} mm peak, ` +
    `${breastPress.skinMoved}/${breastPress.skinCount} body verts >=0.5 mm`);
  await settleAt(page, breastPress.peakTick + 1);
  await screenshot(page, "jiggle-lab-tina-breasts-press-peak.png");

  // --- two-sided GRIP (two opposed local-frame planes on the lateral axis) ---
  await page.click('[data-motion="grip"]');
  await page.waitForFunction(() => window.__foreplayTissueLab.settings.motion === "grip");
  const breastGrip = await measureContact(page, 240);
  measurements.breastGrip = breastGrip;
  console.log("breast grip:", JSON.stringify(breastGrip));
  check(breastGrip.rollbacks === 0 && breastGrip.depthPeakMm >= 10 && breastGrip.depthPeakMm <= 14,
    `Tina breast Grip squeezes ${breastGrip.depthPeakMm.toFixed(1)} mm across the free surface with 0 rollbacks (two opposed pads)`);
  check(breastGrip.movedFraction >= 0.9 && breastGrip.silhouetteGainPct >= 5,
    `Tina breast Grip moves ${breastGrip.movedPeak}/${breastGrip.freeCount} free cage verts >=0.5 mm ` +
    `(${(breastGrip.movedFraction * 100).toFixed(0)}%), silhouette width grows ${breastGrip.silhouetteGainPct.toFixed(2)}%, ` +
    `peak ${breastGrip.peakDispMm.toFixed(1)} mm`);
  check(breastGrip.skinPeak > 0.004 && breastGrip.skinMoved >= 140,
    `Tina breast Grip deforms the whole skin: ${(breastGrip.skinPeak * 1000).toFixed(1)} mm peak, ` +
    `${breastGrip.skinMoved}/${breastGrip.skinCount} body verts >=0.5 mm`);
  await settleAt(page, breastGrip.peakTick + 1);
  await screenshot(page, "jiggle-lab-tina-breasts-grip-peak.png");

  // --- contact depth slider drives the compression ---------------------------
  await page.click('[data-motion="press"]');
  await page.waitForFunction(() => window.__foreplayTissueLab.settings.motion === "press");
  await setSlider(page, "contactDepth", 6);
  const breastPress6 = await measureContact(page, 240);
  measurements.breastPress6 = breastPress6;
  check(Math.abs(breastPress6.depthPeakMm - 6) <= 1.5 && breastPress6.depthPeakMm < breastPress.depthPeakMm * 0.75,
    `Contact depth slider changes the press: 12 mm -> ${breastPress.depthPeakMm.toFixed(1)} mm, ` +
    `6 mm -> ${breastPress6.depthPeakMm.toFixed(1)} mm`);
  await setSlider(page, "contactDepth", 12);

  await page.click('[data-motion="bounce"]');
  await page.waitForFunction(() => window.__foreplayTissueLab.settings.motion === "bounce");

  // --- controls: amplitude --------------------------------------------------
  const amplitude30before = await measure(page, 360, [0, 1, 0]);
  await setSlider(page, "amplitude", 10);
  const amplitude10 = await measure(page, 360, [0, 1, 0]);
  await setSlider(page, "amplitude", 30);
  const amplitude30 = await measure(page, 360, [0, 1, 0]);
  measurements.amplitude30before = amplitude30before;
  measurements.amplitude10 = amplitude10;
  measurements.amplitude30 = amplitude30;
  check(amplitude10.peak < amplitude30.peak * 0.85 && amplitude10.peak > 0.001,
    `Motion level slider changes magnitude: level 10 -> ${(amplitude10.peak * 1000).toFixed(1)} mm, level 30 -> ${(amplitude30.peak * 1000).toFixed(1)} mm`);

  // --- controls: rate -------------------------------------------------------
  await setSlider(page, "frequency", 0.75);
  const rate075 = await measure(page, 480, [0, 1, 0]);
  await setSlider(page, "frequency", 1.5);
  const rate15 = await measure(page, 480, [0, 1, 0]);
  measurements.rate075 = rate075;
  measurements.rate15 = rate15;
  check(Math.abs(rate075.signedHz - 0.75) < 0.15 && Math.abs(rate15.signedHz - 1.5) < 0.2,
    `Rate slider changes cadence: 0.75 Hz -> ${rate075.signedHz.toFixed(2)} Hz measured, 1.5 Hz -> ${rate15.signedHz.toFixed(2)} Hz measured`);

  // --- controls: damping / shear / bulk / iterations / substeps -------------
  await setSlider(page, "damping", 12);
  const damping12 = await measure(page, 360, [0, 1, 0]);
  await setSlider(page, "damping", 24);
  const damping24 = await measure(page, 360, [0, 1, 0]);
  measurements.damping12 = damping12;
  measurements.damping24 = damping24;
  check(Math.abs(damping12.peak - damping24.peak) > 0.0005,
    `Damping slider changes the response: 12/s -> ${(damping12.peak * 1000).toFixed(1)} mm, 24/s -> ${(damping24.peak * 1000).toFixed(1)} mm`);

  await setSlider(page, "shear", 500);
  const shear500 = await measure(page, 360, [0, 1, 0]);
  await setSlider(page, "shear", 1000);
  const shear1000 = await measure(page, 360, [0, 1, 0]);
  measurements.shear500 = shear500;
  measurements.shear1000 = shear1000;
  check(Math.abs(shear500.peak - shear1000.peak) > 0.0005,
    `Shear slider changes the response: 500 Pa -> ${(shear500.peak * 1000).toFixed(1)} mm, 1000 Pa -> ${(shear1000.peak * 1000).toFixed(1)} mm`);

  await setSlider(page, "bulk", 10000);
  const bulk10k = await measure(page, 360, [0, 1, 0]);
  await setSlider(page, "bulk", 100000);
  const bulk100k = await measure(page, 360, [0, 1, 0]);
  measurements.bulk10k = bulk10k;
  measurements.bulk100k = bulk100k;
  check(Math.abs(bulk10k.peak - bulk100k.peak) > 0.0005,
    `Bulk slider changes the response: 10 kPa -> ${(bulk10k.peak * 1000).toFixed(1)} mm, 100 kPa -> ${(bulk100k.peak * 1000).toFixed(1)} mm`);

  await setSlider(page, "iterations", 8);
  const iterations8 = await measure(page, 360, [0, 1, 0]);
  await setSlider(page, "iterations", 4);
  const iterations4 = await measure(page, 360, [0, 1, 0]);
  measurements.iterations8 = iterations8;
  measurements.iterations4 = iterations4;
  check(Math.abs(iterations8.peak - iterations4.peak) > 0.0002,
    `Iterations slider changes the response: 8 -> ${(iterations8.peak * 1000).toFixed(1)} mm, 4 -> ${(iterations4.peak * 1000).toFixed(1)} mm`);

  await setSlider(page, "substeps", 2);
  const substeps2 = await measure(page, 360, [0, 1, 0]);
  await setSlider(page, "substeps", 1);
  const substeps1 = await measure(page, 360, [0, 1, 0]);
  measurements.substeps2 = substeps2;
  measurements.substeps1 = substeps1;
  check(Math.abs(substeps2.peak - substeps1.peak) > 0.0002,
    `Substeps slider changes the response: 2 -> ${(substeps2.peak * 1000).toFixed(1)} mm, 1 -> ${(substeps1.peak * 1000).toFixed(1)} mm`);

  // --- pause / play through the real transport button ------------------------
  await page.evaluate(() => {
    const l = window.__foreplayTissueLab;
    if (!l.state.playing) document.querySelector('[data-action="toggle"]').click();
  });
  await page.waitForTimeout(250);
  const playA = await page.evaluate(() => window.__foreplayTissueLab.state.tick);
  await page.waitForTimeout(300);
  const playB = await page.evaluate(() => window.__foreplayTissueLab.state.tick);
  await page.click('[data-action="toggle"]');
  const pausedLabel = await page.textContent('[data-action="toggle"]');
  await page.waitForTimeout(120);
  const pauseA = await page.evaluate(() => window.__foreplayTissueLab.state.tick);
  await page.waitForTimeout(320);
  const pauseB = await page.evaluate(() => window.__foreplayTissueLab.state.tick);
  await page.click('[data-action="toggle"]');
  await page.waitForTimeout(250);
  const resumeA = await page.evaluate(() => window.__foreplayTissueLab.state.tick);
  check(playB > playA && pauseB === pauseA && resumeA > pauseB && pausedLabel === "Play",
    `Pause stops the clock (${pauseA}->${pauseB}), Play resumes (${resumeA}), button label "${pausedLabel}" during pause; live play ${playA}->${playB}`);

  // --- reset through the real button -----------------------------------------
  // Pause first so the reset state can be read without the frame loop racing it.
  await page.click('[data-action="toggle"]');
  const beforeResetTick = await page.evaluate(() => window.__foreplayTissueLab.state.tick);
  await page.click('[data-action="reset"]');
  const afterReset = await page.evaluate(() => {
    const l = window.__foreplayTissueLab;
    return { tick: l.state.tick, rollbacks: l.state.rollbacks, history: l.state.history.length,
      playing: l.state.playing };
  });
  check(afterReset.tick <= 1 && beforeResetTick > 2 && afterReset.rollbacks === 0
    && afterReset.history === 1 && afterReset.playing === false,
    `Reset restarts the simulation while paused (tick ${beforeResetTick} -> ${afterReset.tick}, history ${afterReset.history})`);
  await page.click('[data-action="toggle"]');
  await page.waitForTimeout(150);

  // --- glutes ---------------------------------------------------------------
  await page.click('[data-body="glutes"]');
  await waitBody(page, "glutes", 2);
  await page.waitForTimeout(250);
  await page.evaluate(() => {
    const l = window.__foreplayTissueLab;
    l.state.playing = false;
    l.resetSimulation();
  });
  await page.waitForTimeout(220);
  await screenshot(page, "jiggle-lab-tina-glutes-bounce-rest.png");
  const gluteBounce = await measure(page, 480, [0, 1, 0]);
  measurements.gluteBounce = gluteBounce;
  console.log("glute bounce:", JSON.stringify({ ...gluteBounce, signed: undefined }));
  check(gluteBounce.peak > 0.008,
    `Tina glute Bounce: actual max |pos-rest| = ${(gluteBounce.peak * 1000).toFixed(1)} mm`);
  check(gluteBounce.peakNonRigid > 0.003,
    `Tina glute Bounce: non-rigid residual ${(gluteBounce.peakNonRigid * 1000).toFixed(1)} mm`);
  check(gluteBounce.anchorMax === 0 && gluteBounce.pinError < 1e-5 && gluteBounce.rollbacks === 0,
    `Tina glute Bounce: anchor [0,0,0], pinned rim fixed, 0 rollbacks`);
  const gluteSkin = gluteBounce.skinPeakStats;
  check(gluteBounce.skinPeak > 0.004 && gluteSkin.moved >= 30 && gluteSkin.maskAreaCm2 > 70,
    `Tina glute Bounce moves the WHOLE organ skin: ${(gluteBounce.skinPeak * 1000).toFixed(1)} mm skin peak, mean ${(gluteSkin.mean * 1000).toFixed(2)} mm, ` +
    `${gluteSkin.moved}/${gluteSkin.count} body verts >=0.5 mm, ${(gluteSkin.maskAreaCm2 / 2).toFixed(1)} cm² per glute bound (was a 22.2 cm² cup)`);
  const gluteRegions = gluteBounce.skinRegionPeaks;
  check(gluteRegions.glute_left && gluteRegions.glute_right
        && gluteRegions.glute_left.peak > 0.004 && gluteRegions.glute_right.peak > 0.004,
    `Tina glutes: both regions move the whole skin (left peak ${(gluteRegions.glute_left.peak * 1000).toFixed(1)} mm / ` +
    `${gluteRegions.glute_left.maskAreaCm2.toFixed(1)} cm², right peak ${(gluteRegions.glute_right.peak * 1000).toFixed(1)} mm / ` +
    `${gluteRegions.glute_right.maskAreaCm2.toFixed(1)} cm²)`);
  const glq = gluteRegions.glute_left.quadrants;
  const grq = gluteRegions.glute_right.quadrants;
  check(gluteBounce.skinMaskY.max >= 0.9528 && gluteBounce.skinMaskY.min <= 0.818 && glq.upperMoved >= 30 && grq.upperMoved >= 30,
    `Tina glute mask now covers the whole glute: rest y ${gluteBounce.skinMaskY.min.toFixed(4)}..${gluteBounce.skinMaskY.max.toFixed(4)} ` +
    `(was 0.8399..0.9284), ${glq.upperMoved}/${glq.upperN} (L) and ${grq.upperMoved}/${grq.upperN} (R) verts above the cage top move >=0.5 mm, ` +
    `upper mean ${(glq.upperMean * 1000).toFixed(2)}/${(grq.upperMean * 1000).toFixed(2)} mm vs lower ${(glq.lowerMean * 1000).toFixed(2)}/${(grq.lowerMean * 1000).toFixed(2)} mm`);
  await settleAt(page, gluteBounce.peakTick + 1);
  await screenshot(page, "jiggle-lab-tina-glutes-bounce-peak.png");

  await page.click('[data-motion="sway"]');
  await page.waitForFunction(() => window.__foreplayTissueLab.settings.motion === "sway");
  const gluteSway = await measure(page, 480, [1, 0, 0]);
  measurements.gluteSway = gluteSway;
  check(gluteSway.peak > 0.008 && gluteSway.rollbacks === 0,
    `Tina glute Sway: actual ${(gluteSway.peak * 1000).toFixed(1)} mm peak, 0 rollbacks`);
  check(gluteSway.skinPeak > 0.004 && gluteSway.skinPeakStats.moved >= 30,
    `Tina glute Sway moves the whole skin: ${(gluteSway.skinPeak * 1000).toFixed(1)} mm, ${gluteSway.skinPeakStats.moved}/${gluteSway.skinPeakStats.count} body verts >=0.5 mm`);
  await settleAt(page, gluteSway.peakTick + 1);
  await screenshot(page, "jiggle-lab-tina-glutes-sway-peak.png");

  // --- glute ring after the drive (weightier glute defaults) -----------------
  await page.click('[data-motion="bounce"]');
  await page.waitForFunction(() => window.__foreplayTissueLab.settings.motion === "bounce");
  const gluteRing = await measureRing(page);
  measurements.gluteRing = gluteRing;
  console.log("glute post-stop ring:", JSON.stringify(gluteRing));
  check(gluteRing.rollbacks === 0 && gluteRing.worstTetMin > 0.5,
    `Tina glute ring: 0 rollbacks, worst tet ${gluteRing.worstTetMin.toFixed(2)}`);
  check(gluteRing.halfLifeTicks >= 10 && gluteRing.rebounds >= 2,
    `Tina glute ring: half-life ${gluteRing.halfLifeTicks} ticks, ${gluteRing.rebounds} rebounds, overshoot ${(gluteRing.overshoot * 100).toFixed(0)} %`);

  // --- RUN at the glutes ------------------------------------------------------
  await page.click('[data-motion="run"]');
  await page.waitForFunction(() => window.__foreplayTissueLab.settings.motion === "run");
  const gluteRun = await measureRun(page, 2400);
  measurements.gluteRun = gluteRun;
  console.log("glute run:", JSON.stringify(gluteRun));
  check(gluteRun.rollbacks === 0 && gluteRun.worstTetMin > 0.5 && gluteRun.cadenceAmpMm > 1.0,
    `Tina glute Run 20 s: 0 rollbacks, worst tet ${gluteRun.worstTetMin.toFixed(2)}, cadence peak ${gluteRun.cadenceAmpMm} mm, left/right corr ${gluteRun.xCorrelationLR}`);
  await page.click('[data-motion="bounce"]');
  await page.waitForFunction(() => window.__foreplayTissueLab.settings.motion === "bounce");

  // --- glute whole-organ PRESS and GRIP --------------------------------------
  await page.click('[data-motion="press"]');
  await page.waitForFunction(() => window.__foreplayTissueLab.settings.motion === "press");
  const glutePress = await measureContact(page, 240);
  measurements.glutePress = glutePress;
  console.log("glute press:", JSON.stringify(glutePress));
  check(glutePress.rollbacks === 0 && Math.abs(glutePress.depthPeakMm - 12) <= 2
        && glutePress.movedFraction >= 0.9 && glutePress.silhouetteGainPct >= 5,
    `Tina glute Press: ${glutePress.depthPeakMm.toFixed(1)} mm compression, ${glutePress.movedPeak}/${glutePress.freeCount} free verts moved, ` +
    `silhouette +${glutePress.silhouetteGainPct.toFixed(2)}%, 0 rollbacks`);
  check(glutePress.skinPeak > 0.003,
    `Tina glute Press deforms the whole skin: ${(glutePress.skinPeak * 1000).toFixed(1)} mm peak, ${glutePress.skinMoved}/${glutePress.skinCount} body verts >=0.5 mm`);
  await settleAt(page, glutePress.peakTick + 1);
  await screenshot(page, "jiggle-lab-tina-glutes-press-peak.png");

  await page.click('[data-motion="grip"]');
  await page.waitForFunction(() => window.__foreplayTissueLab.settings.motion === "grip");
  const gluteGrip = await measureContact(page, 240);
  measurements.gluteGrip = gluteGrip;
  console.log("glute grip:", JSON.stringify(gluteGrip));
  check(gluteGrip.rollbacks === 0 && Math.abs(gluteGrip.depthPeakMm - 12) <= 2
        && gluteGrip.movedFraction >= 0.9 && gluteGrip.silhouetteGainPct >= 5,
    `Tina glute Grip: ${gluteGrip.depthPeakMm.toFixed(1)} mm squeeze, ${gluteGrip.movedPeak}/${gluteGrip.freeCount} free verts moved, ` +
    `silhouette +${gluteGrip.silhouetteGainPct.toFixed(2)}%, 0 rollbacks`);
  await settleAt(page, gluteGrip.peakTick + 1);
  await screenshot(page, "jiggle-lab-tina-glutes-grip-peak.png");
  await page.click('[data-motion="bounce"]');
  await page.waitForFunction(() => window.__foreplayTissueLab.settings.motion === "bounce");

  // --- display toggles -------------------------------------------------------
  await page.click('[data-toggle="wire"]');
  const wire = await page.evaluate(() => {
    const l = window.__foreplayTissueLab;
    return { setting: l.settings.wire, visible: l.parts.every((p) => p.wire.visible) };
  });
  await page.waitForTimeout(180);
  await screenshot(page, "jiggle-lab-tina-glutes-wire.png");
  await page.click('[data-toggle="wire"]');
  await page.click('[data-toggle="clothes"]');
  const clothes = await page.evaluate(() => {
    const l = window.__foreplayTissueLab;
    return { setting: l.settings.clothes, visible: l.tinaClothes.visible };
  });
  await page.waitForTimeout(180);
  await screenshot(page, "jiggle-lab-tina-glutes-clothes.png");
  check(wire.setting && wire.visible, "Wireframe toggle shows the tetrahedral mesh");
  check(clothes.setting && clothes.visible, "Tina clothing toggle shows the static rest-pose clothing");
  await page.click('[data-toggle="clothes"]');

  // --- back to Block ---------------------------------------------------------
  await page.click('[data-body="block"]');
  await waitBody(page, "block", 1);
  const blockBack = await page.evaluate(() => {
    const l = window.__foreplayTissueLab;
    return { body: l.settings.body, tets: l.parts[0].cage.tetCount,
      amplitudeMax: document.querySelector('[data-set="amplitude"]').max };
  });
  check(blockBack.body === "block" && blockBack.tets === 1296 && blockBack.amplitudeMax === "80",
    `Body button Block returns the canonical 1,296-tet cage and its 0..80 mm amplitude range`);
  await page.waitForTimeout(300);
  await screenshot(page, "jiggle-lab-block-after-tina.png");

  check(errors.length === 0, `no page errors (${errors.length})`);
  await browser.close();

  const receipt = {
    schema: "foreplay.persona.tissue-lab-browser-proof/1",
    generatedAt: new Date().toISOString(),
    url: URL,
    viewport: { width: 1440, height: 1100 },
    rate_ticks_per_second: RATE,
    checks,
    measurements,
    screenshots: fs.readdirSync(MEDIA).filter((name) => /jiggle-lab.*\.png$/.test(name)),
    pageErrors: errors,
  };
  fs.writeFileSync(path.join(MEDIA, "jiggle-lab-browser-proof.json"), JSON.stringify(receipt, null, 2));
  console.log(`\n${checks.filter((c) => c.pass).length}/${checks.length} checks passed`);
  if (failed) {
    console.error(`${failed} check(s) failed`);
    process.exit(1);
  }
  console.log("All live jiggle-lab browser checks passed.");
})();
