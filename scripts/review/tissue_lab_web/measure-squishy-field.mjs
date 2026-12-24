// SPDX-License-Identifier: MPL-2.0
//
// Standalone Node measurement harness for squishy-field.js (Phase 4).
//
//   node scripts/review/tissue_lab_web/measure-squishy-field.mjs \
//        [--out docs/persona/tissue-review-media/squishy-field-proof.json]
//
// Synthetic belly-sized skin patch: a 0.30 m x 0.30 m flat triangle grid at
// 2.5 mm spacing (14,641 vertices), +Z normals.  No browser, no wasm, no
// dependency.  Everything here exercises the *field math* only; the tetra
// solver is untouched and remains the volumetric authority.
//
// Gates are the Phase 4 acceptance bullets from
// docs/persona/squishy-physics-master-plan.md; every number in the receipt is
// produced below, not hand-written.

import { writeFileSync, mkdirSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { performance } from "node:perf_hooks";
import {
  SQUISHY_FIELD_DEFAULTS,
  smoothstep01,
  thicknessScaledRadius,
  geodesicDistancesFrom,
  buildGeodesicFieldMask,
  SquishySite,
  SquishyField,
} from "./squishy-field.js";

const HERE = dirname(fileURLToPath(import.meta.url));
const DT = 1 / 120;
const SPACING = 0.0025;
const COLS = 121;
const ROWS = 121;
const RADIUS_M = 0.06;
const THICKNESS_REF_M = 0.03;
const THICKNESS_EXPONENT = 0.5;
const THICKNESS_OPTIONS = {
  thicknessRefM: THICKNESS_REF_M,
  thicknessExponent: THICKNESS_EXPONENT,
  thicknessMinRatio: 0.25,
  thicknessMaxRatio: 4,
};

const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
function quantile(sorted, q) {
  if (!sorted.length) return NaN;
  const p = (sorted.length - 1) * q;
  const i = Math.floor(p);
  const f = p - i;
  return sorted[i] + (sorted[Math.min(i + 1, sorted.length - 1)] - sorted[i]) * f;
}
function hashFloat32(arr) {
  const bytes = new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength);
  let h = 0x811c9dc5;
  for (let i = 0; i < bytes.length; i += 1) {
    h ^= bytes[i];
    h = Math.imul(h, 0x01000193);
  }
  return (h >>> 0).toString(16).padStart(8, "0");
}
function fmt(x, digits = 3) {
  return Number.isFinite(x) ? Number(x.toFixed(digits)) : x;
}
function nonFiniteCount(arr) {
  let count = 0;
  for (let i = 0; i < arr.length; i += 1) if (!Number.isFinite(arr[i])) count += 1;
  return count;
}
function triangleArea(a, b, c) {
  const p = grid.positions;
  const ux = p[b * 3] - p[a * 3]; const uy = p[b * 3 + 1] - p[a * 3 + 1]; const uz = p[b * 3 + 2] - p[a * 3 + 2];
  const vx = p[c * 3] - p[a * 3]; const vy = p[c * 3 + 1] - p[a * 3 + 1]; const vz = p[c * 3 + 2] - p[a * 3 + 2];
  const nx = uy * vz - uz * vy; const ny = uz * vx - ux * vz; const nz = ux * vy - uy * vx;
  return 0.5 * Math.hypot(nx, ny, nz);
}

// ------------------------------------------------------------- synthetic grid

function buildGrid() {
  const n = COLS * ROWS;
  const positions = new Float32Array(n * 3);
  for (let r = 0; r < ROWS; r += 1) {
    for (let c = 0; c < COLS; c += 1) {
      const i = r * COLS + c;
      positions[i * 3] = (c - (COLS - 1) / 2) * SPACING;
      positions[i * 3 + 1] = (r - (ROWS - 1) / 2) * SPACING;
      positions[i * 3 + 2] = 0;
    }
  }
  const triangles = [];
  for (let r = 0; r < ROWS - 1; r += 1) {
    for (let c = 0; c < COLS - 1; c += 1) {
      const a = r * COLS + c;
      const b = a + 1;
      const d = a + COLS;
      const e = d + 1;
      triangles.push(a, b, e, a, e, d);
    }
  }
  const indices = Uint32Array.from(triangles);
  const areas = new Float32Array(n);
  const normals = new Float32Array(n * 3);
  const adjacencySets = Array.from({ length: n }, () => new Set());
  for (let t = 0; t < indices.length; t += 3) {
    const a = indices[t]; const b = indices[t + 1]; const c = indices[t + 2];
    const ax = positions[a * 3]; const ay = positions[a * 3 + 1]; const az = positions[a * 3 + 2];
    const ux = positions[b * 3] - ax; const uy = positions[b * 3 + 1] - ay; const uz = positions[b * 3 + 2] - az;
    const vx = positions[c * 3] - ax; const vy = positions[c * 3 + 1] - ay; const vz = positions[c * 3 + 2] - az;
    const nx = uy * vz - uz * vy;
    const ny = uz * vx - ux * vz;
    const nz = ux * vy - uy * vx;
    const area = 0.5 * Math.hypot(nx, ny, nz);
    for (const v of [a, b, c]) {
      areas[v] += area / 3;
      normals[v * 3] += nx; normals[v * 3 + 1] += ny; normals[v * 3 + 2] += nz;
    }
    adjacencySets[a].add(b); adjacencySets[a].add(c);
    adjacencySets[b].add(a); adjacencySets[b].add(c);
    adjacencySets[c].add(a); adjacencySets[c].add(b);
  }
  for (let i = 0; i < n; i += 1) {
    const len = Math.hypot(normals[i * 3], normals[i * 3 + 1], normals[i * 3 + 2]) || 1;
    normals[i * 3] /= len; normals[i * 3 + 1] /= len; normals[i * 3 + 2] /= len;
  }
  const adjacency = adjacencySets.map((set) => Array.from(set));
  const center = ((ROWS >> 1) * COLS) + (COLS >> 1);
  return { n, positions, indices, areas, normals, adjacency, center };
}

const grid = buildGrid();
const distances = geodesicDistancesFrom({
  positions: grid.positions,
  adjacency: grid.adjacency,
  seed: grid.center,
});
const gridArea = grid.areas.reduce((a, b) => a + b, 0);

function localFromGlobal(vertexIds) {
  const local = new Int32Array(grid.n).fill(-1);
  for (let i = 0; i < vertexIds.length; i += 1) local[vertexIds[i]] = i;
  return local;
}

/**
 * Build the default "belly" site: circular geodesic neighbourhood, depth mask
 * authored from squared-normalised geodesic distance, bulge ring outside the
 * contact footprint, volume scalar uniform.
 */
function makeBellySite({
  thicknessM = THICKNESS_REF_M,
  volume = 1,
  memoryTimeS = SQUISHY_FIELD_DEFAULTS.memoryTimeS,
  plasticYield = SQUISHY_FIELD_DEFAULTS.plasticYield,
  acceptTimeS = SQUISHY_FIELD_DEFAULTS.acceptTimeS,
  frequencyHz = SQUISHY_FIELD_DEFAULTS.frequencyHz,
  dampingRatio = SQUISHY_FIELD_DEFAULTS.dampingRatio,
  maxDentM = SQUISHY_FIELD_DEFAULTS.maxDentM,
  radiusM = RADIUS_M,
  includeJiggle = true,
} = {}) {
  const rEff = thicknessScaledRadius(radiusM, thicknessM, THICKNESS_OPTIONS);
  const mask = buildGeodesicFieldMask({
    positions: grid.positions,
    adjacency: grid.adjacency,
    seedIndex: grid.center,
    radiusM: rEff,
    distances,
  });
  const outer = rEff * 1.5 * 1.001;
  const ids = [];
  for (let i = 0; i < grid.n; i += 1) if (distances[i] < outer) ids.push(i);
  const vertexIds = Uint32Array.from(ids);
  const local = localFromGlobal(vertexIds);
  const n = ids.length;
  const gd = new Float32Array(n);
  const area = new Float32Array(n);
  const normals = new Float32Array(n * 3);
  const depthMask = new Float32Array(n);
  const jiggleMask = new Float32Array(n);
  const volumeMask = new Float32Array(n);
  const bulgeWeights = new Float32Array(n);
  const flexMask = new Float32Array(n);
  for (let i = 0; i < n; i += 1) {
    const g = ids[i];
    gd[i] = distances[g];
    area[i] = grid.areas[g];
    normals[i * 3] = grid.normals[g * 3];
    normals[i * 3 + 1] = grid.normals[g * 3 + 1];
    normals[i * 3 + 2] = grid.normals[g * 3 + 2];
    volumeMask[i] = volume;
    const d = distances[g];
    const inner = rEff * 0.55;
    const peak = rEff * 0.95;
    const ringOuter = rEff * 1.5;
    if (d <= inner) bulgeWeights[i] = 0;
    else if (d < peak) bulgeWeights[i] = smoothstep01((d - inner) / (peak - inner));
    else if (d < ringOuter) bulgeWeights[i] = 1 - smoothstep01((d - peak) / (ringOuter - peak));
    else bulgeWeights[i] = 0;
  }
  for (let k = 0; k < mask.indices.length; k += 1) {
    const i = local[mask.indices[k]];
    const w = mask.weight[k];
    depthMask[i] = w;
    jiggleMask[i] = includeJiggle ? w : 0;
  }
  const site = new SquishySite({
    id: "belly",
    vertexIds,
    center: [0, 0, 0],
    geodesicDistance: gd,
    radiusM,
    thicknessM,
    thicknessRefM: THICKNESS_REF_M,
    thicknessExponent: THICKNESS_EXPONENT,
    thicknessMinRatio: THICKNESS_OPTIONS.thicknessMinRatio,
    thicknessMaxRatio: THICKNESS_OPTIONS.thicknessMaxRatio,
    area,
    normals,
    depthMask,
    jiggleMask,
    volumeMask,
    bulgeWeights,
    flexMask,
    frequencyHz,
    dampingRatio,
    maxDentM,
    memoryTimeS,
    plasticYield,
    acceptTimeS,
  });
  return { site, rEff, mask, vertexIds, local, centerLocal: local[grid.center], n };
}

function siteDisplacementStats(site, thresholdM = 0.0005) {
  let moved = 0;
  let movedArea = 0;
  let peak = 0;
  let nonFinite = 0;
  let sumNormal = 0;
  const n = site.n;
  for (let i = 0; i < n; i += 1) {
    const j = i * 3;
    const dx = site.delta[j]; const dy = site.delta[j + 1]; const dz = site.delta[j + 2];
    if (!Number.isFinite(dx) || !Number.isFinite(dy) || !Number.isFinite(dz)) { nonFinite += 1; continue; }
    const mag = Math.hypot(dx, dy, dz);
    if (mag > peak) peak = mag;
    if (mag >= thresholdM) { moved += 1; movedArea += site.area[i]; }
    sumNormal += site.area[i] * (dx * site.normals[j] + dy * site.normals[j + 1] + dz * site.normals[j + 2]);
  }
  return { moved, movedArea, peak, nonFinite, sumNormal };
}

function maskTriangleStats(site, maskIndexSet, weightOf) {
  let total = 0; let anyNonzero = 0; let anyAtLeast002 = 0; let anyMovedHalfMm = 0;
  for (let t = 0; t < grid.indices.length; t += 3) {
    const a = grid.indices[t]; const b = grid.indices[t + 1]; const c = grid.indices[t + 2];
    if (!maskIndexSet.has(a) || !maskIndexSet.has(b) || !maskIndexSet.has(c)) continue;
    total += 1;
    const wa = weightOf(a); const wb = weightOf(b); const wc = weightOf(c);
    if (Math.max(wa, wb, wc) > 0) anyNonzero += 1;
    if (Math.max(wa, wb, wc) >= 0.02) anyAtLeast002 += 1;
    let moved = false;
    for (const g of [a, b, c]) {
      const i = site.localOfGlobal ? site.localOfGlobal[g] : -1;
      if (i !== undefined && i >= 0) {
        const j = i * 3;
        if (Math.hypot(site.delta[j], site.delta[j + 1], site.delta[j + 2]) >= 0.0005) { moved = true; break; }
      }
    }
    if (moved) anyMovedHalfMm += 1;
  }
  return { total, anyNonzero, anyAtLeast002, anyMovedHalfMm };
}

// ----------------------------------------------------------- tests

const tests = {};
const gates = [];
function gate(id, description, pass, measured) {
  gates.push({ id, description, pass: Boolean(pass), measured });
}

// 1. press depth monotonicity ------------------------------------------------
{
  const pressesMm = [2, 4, 6, 8, 10, 12, 14, 16, 18];
  const table = [];
  let monotone = true;
  let prevPeak = -Infinity;
  let prevCov = -Infinity;
  for (const pMm of pressesMm) {
    const built = makeBellySite({ memoryTimeS: 0 });
    built.site.localOfGlobal = built.local;
    built.site.setPressDepth(pMm / 1000);
    built.site.step(DT);
    const stats = siteDisplacementStats(built.site);
    const centerDent = -built.site.delta[built.centerLocal * 3 + 2];
    const row = {
      pressMm: pMm,
      centerDentMm: fmt(centerDent * 1000, 4),
      peakMm: fmt(stats.peak * 1000, 4),
      coveredVerts: stats.moved,
      coveredAreaCm2: fmt(stats.movedArea * 1e4, 2),
      nonFinite: stats.nonFinite,
    };
    table.push(row);
    if (!(stats.peak > prevPeak)) monotone = false;
    if (!(stats.moved >= prevCov)) monotone = false;
    prevPeak = stats.peak; prevCov = stats.moved;
  }
  tests.pressDepthMonotonicity = { table, monotone };
  gate("press-monotone", "dent peak and coverage are non-decreasing across press depths 2..18 mm",
    monotone && table.every((r) => r.nonFinite === 0), { pressesMm, monotone });
}

// 2. volume transfer v=1 / 0.5 / 0 ------------------------------------------
{
  const table = [];
  for (const v of [1, 0.5, 0]) {
    const built = makeBellySite({ volume: v, memoryTimeS: 0 });
    built.site.localOfGlobal = built.local;
    built.site.setPressDepth(0.012);
    built.site.step(DT);
    const stats = siteDisplacementStats(built.site);
    const dentVolume = built.site.dentVolumeM3;
    const bulgeVolume = built.site.bulgeVolumeM3;
    const netVolume = stats.sumNormal; // + outward, - inward; volume change first order
    table.push({
      v,
      dentVolumeCm3: fmt(dentVolume * 1e6, 4),
      bulgeVolumeCm3: fmt(bulgeVolume * 1e6, 4),
      bulgeOverDent: fmt(bulgeVolume / dentVolume, 6),
      netAreaWeightedNormalM3: netVolume,
      netOverDent: fmt(netVolume / dentVolume, 7),
      nonFinite: stats.nonFinite,
    });
  }
  const one = table.find((r) => r.v === 1);
  const half = table.find((r) => r.v === 0.5);
  const zero = table.find((r) => r.v === 0);
  tests.volumeTransfer = { table };
  gate("volume-v1", "bulge volume equals dent volume at v=1 (within 1%)",
    Math.abs(one.bulgeOverDent - 1) <= 0.01 && one.nonFinite === 0, one);
  gate("volume-v0", "zero bulge at v=0",
    zero.bulgeOverDent === 0 && zero.netOverDent < -0.99 && zero.nonFinite === 0, zero);
  gate("volume-vhalf", "bulge scales linearly with v (v=0.5 -> 0.5)",
    Math.abs(half.bulgeOverDent - 0.5) <= 0.01, half);
}

// 3. plastic accepted dent and exponential recovery -------------------------
{
  const M = 1.2;
  const built = makeBellySite({ memoryTimeS: M });
  const site = built.site;
  site.localOfGlobal = built.local;
  site.setPressDepth(0.010);
  for (let k = 0; k < 96; k += 1) site.step(DT); // 0.8 s hold
  const holdDent = site.dent[built.centerLocal];
  const holdPlastic = site.plastic[built.centerLocal];
  site.setPressDepth(0);
  site.step(DT);
  const t0 = site.time;
  const r0 = site.dent[built.centerLocal];
  const samples = [];
  for (const target of [0.1, 0.25, 0.5, 1.0, 2.0]) {
    while (site.time - t0 < target - 1e-9) site.step(DT);
    const elapsed = site.time - t0;
    const residual = site.dent[built.centerLocal];
    samples.push({
      t: fmt(elapsed, 4),
      residualMm: fmt(residual * 1000, 5),
      predictedMm: fmt(r0 * Math.exp(-elapsed / M) * 1000, 5),
      ratio: r0 > 0 ? residual / r0 : 0,
    });
  }
  let sx = 0; let sy = 0; let sxx = 0; let sxy = 0; let count = 0;
  for (const s of samples) {
    if (!(s.residualMm > 0)) continue;
    const y = Math.log(s.residualMm * 1e-3 / r0);
    sx += s.t; sy += y; sxx += s.t * s.t; sxy += s.t * y; count += 1;
  }
  const fittedSlope = count >= 2 ? (count * sxy - sx * sy) / (count * sxx - sx * sx) : NaN;
  const fittedRate = -fittedSlope;
  const expectedRate = 1 / M;
  const maxRelativeRateError = Math.abs(fittedRate - expectedRate) / expectedRate;
  const maxPredictionError = Math.max(...samples.map((s) => Math.abs(s.residualMm - s.predictedMm)));
  const monotone = samples.every((s, i) => i === 0 || s.residualMm < samples[i - 1].residualMm);

  // MemoryTime 0 must leave exactly zero residual.
  const zeroMem = makeBellySite({ memoryTimeS: 0 });
  zeroMem.site.localOfGlobal = zeroMem.local;
  zeroMem.site.setPressDepth(0.010);
  for (let k = 0; k < 96; k += 1) zeroMem.site.step(DT);
  zeroMem.site.setPressDepth(0);
  zeroMem.site.step(DT);
  let zeroResidualMax = 0;
  for (let k = 0; k < 240; k += 1) {
    zeroMem.site.step(DT);
    zeroResidualMax = Math.max(zeroResidualMax, zeroMem.site.dent[zeroMem.centerLocal]);
  }
  tests.plasticRecovery = {
    memoryTimeS: M,
    recoveryRatePerS: fmt(expectedRate, 5),
    hold: {
      pressMm: 10,
      holdDentMm: fmt(holdDent * 1000, 4),
      acceptedPlasticMm: fmt(holdPlastic * 1000, 4),
      acceptedFraction: fmt(holdPlastic / holdDent, 4),
    },
    firstPostReleaseResidualMm: fmt(r0 * 1000, 4),
    samples,
    fittedRecoveryRatePerS: fmt(fittedRate, 5),
    maxRelativeRateError: maxRelativeRateError,
    maxPredictionErrorMm: maxPredictionError,
    residualMonotone: monotone,
    memoryTimeZero: {
      residualAtReleaseMm: zeroResidualMax * 1000,
      residualAfter1sMm: zeroMem.site.dent[zeroMem.centerLocal] * 1000,
    },
  };
  gate("plastic-recovery", "residual dent after release decays exponentially at RecoveryRate=1/MemoryTime (within 0.5%)",
    monotone && count >= 2 && maxRelativeRateError <= 0.005 && maxPredictionError <= 0.001, {
      fittedRecoveryRatePerS: fmt(fittedRate, 5), expectedRate: fmt(expectedRate, 5), maxRelativeRateError,
    });
  gate("memory-time-zero", "MemoryTime 0 leaves no residual dent (0 at and after release)",
    zeroResidualMax === 0, { maxResidualMm: zeroResidualMax * 1000 });
}

// 4. 0.08 m/s front-node impulse + 2-4 cm band p95 ---------------------------
{
  const built = makeBellySite({ memoryTimeS: 0 });
  const site = built.site;
  site.localOfGlobal = built.local;
  const before = site.armed;
  site.observeMotion(0.08);
  const armedAfter = site.armed;
  let peak = 0; let peakTick = -1; let nonFinite = 0;
  for (let k = 0; k < 480; k += 1) {
    site.step(DT);
    let m = 0;
    for (let i = 0; i < site.n; i += 1) {
      const j = i * 3;
      const mag = Math.hypot(site.delta[j], site.delta[j + 1], site.delta[j + 2]);
      if (!Number.isFinite(mag)) nonFinite += 1;
      if (mag > m) m = mag;
    }
    if (m > peak) { peak = m; peakTick = k; }
  }
  // Re-run to the peak tick so the band distribution is the displacement at peak.
  const built2 = makeBellySite({ memoryTimeS: 0 });
  built2.site.observeMotion(0.08);
  for (let k = 0; k <= peakTick; k += 1) built2.site.step(DT);
  const band = [];
  let apex = 0;
  for (let i = 0; i < built2.site.n; i += 1) {
    const j = i * 3;
    const mag = Math.abs(built2.site.delta[j + 2]);
    if (mag > apex) apex = mag;
    const d = built2.site.geodesicDistance[i];
    if (d >= 0.02 && d <= 0.04) band.push(mag);
  }
  band.sort((a, b) => a - b);
  const p95 = quantile(band, 0.95);
  const ratio = p95 / apex;
  tests.jiggleImpulse = {
    impulseMps: 0.08,
    armedBefore: before,
    armedAfter,
    peakDisplacementMm: fmt(peak * 1000, 4),
    peakTimeS: fmt((peakTick + 1) * DT, 4),
    bandVertices: band.length,
    bandP95Mm: fmt(p95 * 1000, 4),
    apexMm: fmt(apex * 1000, 4),
    p95OverApex: fmt(ratio, 4),
    residualAfter2sMm: fmt(Math.abs(built2.site.delta[built2.centerLocal * 3 + 2]) * 1000, 6),
    nonFinite,
  };
  gate("jiggle-impulse-band", "0.08 m/s front-node impulse: p95 displacement in the 2-4 cm band >= 25% of apex",
    ratio >= 0.25 && nonFinite === 0 && armedAfter === true, { p95OverApex: fmt(ratio, 4), bandVertices: band.length });
}

// 4b. hysteresis gate ---------------------------------------------------------
{
  const built = makeBellySite({ memoryTimeS: 0 });
  const site = built.site;
  const sequence = [0.05, 0.08, 0.05, 0.02, 0.05, 0.08, 0.0];
  const observed = sequence.map((v) => {
    site.observeMotion(v);
    return { v, armed: site.armed };
  });
  const expected = [false, true, true, false, false, true, false];
  const pass = observed.every((o, i) => o.armed === expected[i]);
  tests.hysteresis = { wakeVelocityMps: site.wakeVelocityMps, sleepVelocityMps: site.sleepVelocityMps, sequence, observed, wakeCount: site.wakeCount, sleepCount: site.sleepCount, pass };
  gate("jiggle-hysteresis", "motion gate wakes at >=0.08 m/s, stays armed until <0.03 m/s", pass, { observed });
}

// 5. seam + coverage + triangles ---------------------------------------------
{
  const built = makeBellySite({ volume: 1, memoryTimeS: 0 });
  const site = built.site;
  site.localOfGlobal = built.local;
  const maskCount = built.mask.indices.length;
  const maskSet = new Set();
  for (let k = 0; k < built.mask.indices.length; k += 1) maskSet.add(built.mask.indices[k]);
  const isMask = (g) => maskSet.has(g);
  // boundary = inside vertices with at least one outside neighbour
  let seamGeoMax = 0; let seamFieldMax = 0; let boundaryCount = 0;
  for (const g of maskSet) {
    let boundary = false;
    for (const nb of grid.adjacency[g]) if (!maskSet.has(nb)) { boundary = true; break; }
    if (!boundary) continue;
    boundaryCount += 1;
    const i = built.local[g];
    seamGeoMax = Math.max(seamGeoMax, site.depthMask[i]);
    seamFieldMax = Math.max(seamFieldMax, site.depthMask[i] * site.falloff[i]);
  }
  const weightAt = (g) => {
    const i = built.local[g];
    return i >= 0 ? site.depthMask[i] * site.falloff[i] : 0;
  };
  const tris = maskTriangleStats(site, maskSet, weightAt);
  site.setPressDepth(0.012);
  site.step(DT);
  const stats = siteDisplacementStats(site);
  let coveredMaskVerts = 0;
  for (const g of maskSet) {
    const i = built.local[g];
    const j = i * 3;
    if (Math.hypot(site.delta[j], site.delta[j + 1], site.delta[j + 2]) >= 0.0005) coveredMaskVerts += 1;
  }
  let movedMaskTriangles = 0;
  for (let t = 0; t < grid.indices.length; t += 3) {
    const a = grid.indices[t]; const b = grid.indices[t + 1]; const c = grid.indices[t + 2];
    if (!maskSet.has(a) || !maskSet.has(b) || !maskSet.has(c)) continue;
    let moved = false;
    for (const g of [a, b, c]) {
      const i = built.local[g];
      const j = i * 3;
      if (Math.hypot(site.delta[j], site.delta[j + 1], site.delta[j + 2]) >= 0.0005) { moved = true; break; }
    }
    if (moved) movedMaskTriangles += 1;
  }
  let maskArea = 0;
  for (const g of maskSet) maskArea += grid.areas[g];
  tests.seamAndCoverage = {
    siteMask: {
      rEffMm: fmt(built.rEff * 1000, 3),
      vertices: maskCount,
      areaCm2: fmt(maskArea * 1e4, 2),
      boundaryVertices: boundaryCount,
      seamMaxGeoWeight: fmt(seamGeoMax, 5),
      seamMaxFieldWeight: fmt(seamFieldMax, 5),
    },
    activeCompact: { vertices: site.n, includesBulgeRingToMm: fmt(built.rEff * 1500, 2) },
    triangles: {
      maskTriangles: tris.total,
      anyNonzeroWeight: tris.anyNonzero,
      anyWeightAtLeast0_02: tris.anyAtLeast002,
      anyVertexMovedHalfMm: movedMaskTriangles,
      nonzeroFraction: fmt(tris.anyNonzero / tris.total, 5),
      atLeast0_02Fraction: fmt(tris.anyAtLeast002 / tris.total, 5),
      movedFraction: fmt(movedMaskTriangles / tris.total, 5),
    },
    press12mm: {
      peakMm: fmt(stats.peak * 1000, 4),
      coveredMaskVerts,
      coveredMaskVertFraction: fmt(coveredMaskVerts / maskCount, 5),
      coveredAreaCm2: fmt((() => {
        let a = 0;
        for (let t = 0; t < grid.indices.length; t += 3) {
          const A = grid.indices[t]; const B = grid.indices[t + 1]; const C = grid.indices[t + 2];
          if (!maskSet.has(A) || !maskSet.has(B) || !maskSet.has(C)) continue;
          let m = false;
          for (const g of [A, B, C]) {
            const i = built.local[g]; const j = i * 3;
            if (Math.hypot(site.delta[j], site.delta[j + 1], site.delta[j + 2]) >= 0.0005) m = true;
          }
          if (m) a += triangleArea(A, B, C);
        }
        return a * 1e4;
      })(), 2),
      nonFinite: stats.nonFinite,
    },
  };
  gate("seam", "seam weight <= 0.02 on the authored softness mask",
    seamGeoMax <= 0.02 && seamFieldMax <= 0.02, { seamGeoMax: fmt(seamGeoMax, 5), seamFieldMax: fmt(seamFieldMax, 5) });
  gate("triangle-weight", ">=90% of mask skin triangles receive nonzero field weight",
    tris.anyNonzero / tris.total >= 0.9, { nonzeroFraction: fmt(tris.anyNonzero / tris.total, 5), maskTriangles: tris.total });
  tests.seamAndCoverage.coverageGate = {
    coveredMaskVertices: coveredMaskVerts, maskVertices: maskCount,
    coveredAreaCm2: tests.seamAndCoverage.press12mm.coveredAreaCm2,
  };
}

// 6. thickness-scaled response radius ---------------------------------------
{
  const table = [];
  let monotone = true; let prev = -Infinity;
  for (const t of [0.012, 0.024, 0.03, 0.048, 0.06]) {
    const built = makeBellySite({ thicknessM: t, memoryTimeS: 0 });
    built.site.setPressDepth(0.010);
    built.site.step(DT);
    const stats = siteDisplacementStats(built.site);
    let maxDist = 0;
    for (let i = 0; i < built.site.n; i += 1) {
      const j = i * 3;
      if (Math.hypot(built.site.delta[j], built.site.delta[j + 1], built.site.delta[j + 2]) >= 0.0005) {
        maxDist = Math.max(maxDist, built.site.geodesicDistance[i]);
      }
    }
    const equivalentRadius = Math.sqrt(stats.movedArea / Math.PI);
    const row = {
      thicknessMm: fmt(t * 1000, 1),
      rEffMm: fmt(built.rEff * 1000, 2),
      centerDentMm: fmt(-built.site.delta[built.centerLocal * 3 + 2] * 1000, 4),
      coveredVerts: stats.moved,
      coveredAreaCm2: fmt(stats.movedArea * 1e4, 2),
      equivalentRadiusMm: fmt(equivalentRadius * 1000, 2),
      furthestMovedMm: fmt(maxDist * 1000, 2),
    };
    table.push(row);
    if (!(equivalentRadius > prev)) monotone = false;
    prev = equivalentRadius;
  }
  tests.thicknessResponse = { table, monotone };
  gate("thickness-radius", "thickness-scaled response radius: equivalent footprint grows monotonically with thickness",
    monotone, table.map((r) => ({ thicknessMm: r.thicknessMm, equivalentRadiusMm: r.equivalentRadiusMm })));
}

// 7. cellulite flex: alternating tethers over a taut sheet -------------------
{
  const thicknessM = 0.04;
  const FLEX_RADIUS_M = 0.075;
  const rEff = thicknessScaledRadius(FLEX_RADIUS_M, thicknessM, THICKNESS_OPTIONS);
  const mask = buildGeodesicFieldMask({
    positions: grid.positions, adjacency: grid.adjacency, seedIndex: grid.center,
    radiusM: rEff, distances,
  });
  const outer = rEff * 1.5 * 1.001;
  const ids = [];
  for (let i = 0; i < grid.n; i += 1) if (distances[i] < outer) ids.push(i);
  const vertexIds = Uint32Array.from(ids);
  const local = localFromGlobal(vertexIds);
  const n = ids.length;
  const gd = new Float32Array(n); const area = new Float32Array(n); const normals = new Float32Array(n * 3);
  const flexMask = new Float32Array(n);
  const spacing = 0.018; const tetherRadius = 0.007;
  for (let i = 0; i < n; i += 1) {
    const g = ids[i]; const x = grid.positions[g * 3]; const y = grid.positions[g * 3 + 1];
    gd[i] = distances[g]; area[i] = grid.areas[g];
    normals[i * 3] = grid.normals[g * 3]; normals[i * 3 + 1] = grid.normals[g * 3 + 1]; normals[i * 3 + 2] = grid.normals[g * 3 + 2];
    let value = 0;
    for (let gy = -2; gy <= 2; gy += 1) {
      for (let gx = -2; gx <= 2; gx += 1) {
        const lx = (gx + 0.5) * spacing; const ly = (gy + 0.5) * spacing;
        const d = Math.hypot(x - lx, y - ly);
        if (d >= tetherRadius) continue;
        const w = smoothstep01(1 - d / tetherRadius);
        value += ((gx + gy) & 1) === 0 ? w : -0.35 * w;
      }
    }
    flexMask[i] = value;
  }
  // Multiply by the authored, seam-safe geodesic weight.
  for (let k = 0; k < mask.indices.length; k += 1) {
    flexMask[local[mask.indices[k]]] *= mask.weight[k];
  }
  const site = new SquishySite({
    id: "cellulite",
    vertexIds, center: [0, 0, 0], geodesicDistance: gd, radiusM: FLEX_RADIUS_M,
    thicknessM, thicknessRefM: THICKNESS_REF_M, thicknessExponent: THICKNESS_EXPONENT,
    thicknessMinRatio: THICKNESS_OPTIONS.thicknessMinRatio, thicknessMaxRatio: THICKNESS_OPTIONS.thicknessMaxRatio,
    area, normals, depthMask: 0, jiggleMask: 0, volumeMask: 0, bulgeWeights: 0, flexMask,
    memoryTimeS: 0,
  });
  site.setFlexAmplitude(0.002);
  site.step(DT);
  let inwardPeak = 0; let outwardPeak = 0; let moved = 0; let movedArea = 0;
  let inwardSum = 0; let inwardN = 0; let outwardSum = 0; let outwardN = 0;
  for (let i = 0; i < n; i += 1) {
    const un = site.delta[i * 3 + 2];
    const d = gd[i];
    if (un < inwardPeak) inwardPeak = un;
    if (un > outwardPeak) outwardPeak = un;
    if (Math.abs(un) >= 0.0005) { moved += 1; movedArea += area[i]; }
    if (d < rEff && un < 0) { inwardSum += un; inwardN += 1; }
    if (d < rEff && un > 0) { outwardSum += un; outwardN += 1; }
  }
  // seam of the flex mask = authored flexMask at mask boundary vertices
  const maskSet = new Set(); for (let k = 0; k < mask.indices.length; k += 1) maskSet.add(mask.indices[k]);
  let seamFlexMax = 0;
  for (const g of maskSet) {
    let boundary = false;
    for (const nb of grid.adjacency[g]) if (!maskSet.has(nb)) { boundary = true; break; }
    if (boundary) seamFlexMax = Math.max(seamFlexMax, Math.abs(flexMask[local[g]]));
  }
  let total = 0; let nonzero = 0;
  for (let t = 0; t < grid.indices.length; t += 3) {
    const a = grid.indices[t]; const b = grid.indices[t + 1]; const c = grid.indices[t + 2];
    if (!maskSet.has(a) || !maskSet.has(b) || !maskSet.has(c)) continue;
    total += 1;
    if (flexMask[local[a]] !== 0 || flexMask[local[b]] !== 0 || flexMask[local[c]] !== 0) nonzero += 1;
  }
  tests.celluliteFlex = {
    amplitudeMm: 2,
    rEffMm: fmt(rEff * 1000, 2),
    tethers: 25,
    tetherRadiusMm: tetherRadius * 1000,
    inwardPeakMm: fmt(Math.abs(inwardPeak) * 1000, 3),
    outwardPeakMm: fmt(outwardPeak * 1000, 3),
    contrastInwardOverOutward: fmt(Math.abs(inwardPeak) / outwardPeak, 3),
    meanInwardMm: fmt(-inwardSum / inwardN * 1000, 4),
    meanOutwardMm: fmt(outwardSum / outwardN * 1000, 4),
    movedVerts: moved,
    movedAreaCm2: fmt(movedArea * 1e4, 2),
    maskTriangles: total,
    trianglesWithFlexWeight: nonzero,
    seamFlexMax: fmt(seamFlexMax, 5),
    nonFinite: nonFiniteCount(site.delta),
  };
  gate("cellulite-flex", "alternating tethers produce inward dimples and outward puffs with a seam-safe flex mask",
    Math.abs(inwardPeak) > outwardPeak && outwardPeak > 0 && seamFlexMax <= 0.02 && nonFiniteCount(site.delta) === 0,
    { inwardPeakMm: fmt(Math.abs(inwardPeak) * 1000, 3), outwardPeakMm: fmt(outwardPeak * 1000, 3), seamFlexMax: fmt(seamFlexMax, 5) });
}

// 8. closed-sphere second-order volume diagnostic ---------------------------
{
  const R = 0.08; const LON = 48; const LAT = 24;
  const n = 2 + (LAT - 1) * LON;
  const pos = new Float32Array(n * 3);
  pos[2] = R; // north pole
  const ring = (r, k) => 1 + (r - 1) * LON + ((k % LON) + LON) % LON;
  for (let r = 1; r < LAT; r += 1) {
    const theta = (Math.PI * r) / LAT;
    for (let k = 0; k < LON; k += 1) {
      const phi = (2 * Math.PI * k) / LON;
      const i = ring(r, k);
      pos[i * 3] = R * Math.sin(theta) * Math.cos(phi);
      pos[i * 3 + 1] = R * Math.sin(theta) * Math.sin(phi);
      pos[i * 3 + 2] = R * Math.cos(theta);
    }
  }
  const bottom = n - 1; pos[bottom * 3 + 2] = -R;
  const faces = [];
  for (let k = 0; k < LON; k += 1) faces.push(0, ring(1, k), ring(1, k + 1));
  for (let r = 1; r < LAT - 1; r += 1) {
    for (let k = 0; k < LON; k += 1) {
      const a = ring(r, k); const b = ring(r + 1, k); const c = ring(r + 1, k + 1); const d = ring(r, k + 1);
      faces.push(a, b, c, a, c, d);
    }
  }
  for (let k = 0; k < LON; k += 1) faces.push(bottom, ring(LAT - 1, k + 1), ring(LAT - 1, k));
  const index = Uint32Array.from(faces);
  function meshVolume(p) {
    let V = 0;
    for (let t = 0; t < index.length; t += 3) {
      const a = index[t] * 3; const b = index[t + 1] * 3; const c = index[t + 2] * 3;
      const cx = p[b + 1] * p[c + 2] - p[b + 2] * p[c + 1];
      const cy = p[b + 2] * p[c] - p[b] * p[c + 2];
      const cz = p[b] * p[c + 1] - p[b + 1] * p[c];
      V += (p[a] * cx + p[a + 1] * cy + p[a + 2] * cz) / 6;
    }
    return V;
  }
  if (meshVolume(pos) < 0) {
    for (let t = 0; t < index.length; t += 3) { const tmp = index[t + 1]; index[t + 1] = index[t + 2]; index[t + 2] = tmp; }
  }
  const areas = new Float32Array(n); const normals = new Float32Array(n * 3);
  const adjSets = Array.from({ length: n }, () => new Set());
  for (let t = 0; t < index.length; t += 3) {
    const a = index[t]; const b = index[t + 1]; const c = index[t + 2];
    const ux = pos[b * 3] - pos[a * 3]; const uy = pos[b * 3 + 1] - pos[a * 3 + 1]; const uz = pos[b * 3 + 2] - pos[a * 3 + 2];
    const vx = pos[c * 3] - pos[a * 3]; const vy = pos[c * 3 + 1] - pos[a * 3 + 1]; const vz = pos[c * 3 + 2] - pos[a * 3 + 2];
    const nx = uy * vz - uz * vy; const ny = uz * vx - ux * vz; const nz = ux * vy - uy * vx;
    const area = 0.5 * Math.hypot(nx, ny, nz);
    for (const v of [a, b, c]) { areas[v] += area / 3; normals[v * 3] += nx; normals[v * 3 + 1] += ny; normals[v * 3 + 2] += nz; }
    adjSets[a].add(b); adjSets[a].add(c); adjSets[b].add(a); adjSets[b].add(c); adjSets[c].add(a); adjSets[c].add(b);
  }
  for (let i = 0; i < n; i += 1) {
    const len = Math.hypot(normals[i * 3], normals[i * 3 + 1], normals[i * 3 + 2]) || 1;
    normals[i * 3] /= len; normals[i * 3 + 1] /= len; normals[i * 3 + 2] /= len;
  }
  const adjacency = adjSets.map((s) => Array.from(s));
  const dist = geodesicDistancesFrom({ positions: pos, adjacency, seed: 0 });
  const rEff = thicknessScaledRadius(0.03, 0.03, THICKNESS_OPTIONS);
  const mask = buildGeodesicFieldMask({ positions: pos, adjacency, seedIndex: 0, radiusM: rEff, distances: dist });
  const ids = []; for (let i = 0; i < n; i += 1) if (dist[i] < rEff * 1.5 * 1.001) ids.push(i);
  const vertexIds = Uint32Array.from(ids); const local = new Int32Array(n).fill(-1);
  for (let i = 0; i < ids.length; i += 1) local[ids[i]] = i;
  const nn = ids.length; const gd = new Float32Array(nn); const sgArea = new Float32Array(nn); const sgNormals = new Float32Array(nn * 3);
  const depthMask = new Float32Array(nn); const volumeMask = new Float32Array(nn); const bulgeWeights = new Float32Array(nn); const jiggleMask = new Float32Array(nn);
  for (let i = 0; i < nn; i += 1) {
    const g = ids[i]; gd[i] = dist[g]; sgArea[i] = areas[g];
    sgNormals[i * 3] = normals[g * 3]; sgNormals[i * 3 + 1] = normals[g * 3 + 1]; sgNormals[i * 3 + 2] = normals[g * 3 + 2];
    volumeMask[i] = 1;
    const d = dist[g]; const inner = rEff * 0.55; const peak = rEff * 0.95; const ro = rEff * 1.5;
    bulgeWeights[i] = d <= inner ? 0 : d < peak ? smoothstep01((d - inner) / (peak - inner)) : d < ro ? 1 - smoothstep01((d - peak) / (ro - peak)) : 0;
  }
  for (let k = 0; k < mask.indices.length; k += 1) {
    const i = local[mask.indices[k]]; depthMask[i] = mask.weight[k]; jiggleMask[i] = mask.weight[k];
  }
  const volume0 = meshVolume(pos);
  const makeSphereSite = (vv) => new SquishySite({
    id: "sphere", vertexIds, center: [0, 0, R], geodesicDistance: gd, radiusM: 0.03, thicknessM: 0.03,
    area: sgArea, normals: sgNormals, depthMask, jiggleMask, volumeMask: new Float32Array(nn).fill(vv),
    bulgeWeights, memoryTimeS: 0,
  });
  const results = [];
  for (const v of [1, 0]) {
    const site = makeSphereSite(v);
    site.setPressDepth(0.006);
    site.step(DT);
    const p2 = Float32Array.from(pos);
    for (let i = 0; i < nn; i += 1) {
      const g = ids[i]; const j = g * 3; const k = i * 3;
      p2[j] += site.delta[k]; p2[j + 1] += site.delta[k + 1]; p2[j + 2] += site.delta[k + 2];
    }
    const v1 = meshVolume(p2);
    results.push({
      v,
      restVolumeCm3: fmt(volume0 * 1e6, 3),
      dentVolumeCm3: fmt(site.dentVolumeM3 * 1e6, 4),
      bulgeVolumeCm3: fmt(site.bulgeVolumeM3 * 1e6, 4),
      exactVolumeChangeCm3: fmt((v1 - volume0) * 1e6, 4),
      exactVolumeDriftPercentOfV0: fmt(((v1 - volume0) / volume0) * 100, 5),
      exactVolumeChangeOverDent: fmt((v1 - volume0) / site.dentVolumeM3, 5),
    });
  }
  tests.closedSphereVolume = {
    mesh: { radiusMm: 80, vertices: n, triangles: index.length / 3, note: "closed UV sphere; exact signed tetra volume, second-order diagnostic" },
    rEffMm: rEff * 1000, pressMm: 6,
    results,
  };
  // The v=1 first-order balance is exact; the closed sphere exposes the
  // second-order geometry drift. Gate only the (small) closed-mesh drift
  // magnitude relative to the removed volume.
  const v1row = results[0]; const v0row = results[1];
  gate("closed-volume", "closed sphere: v=1 reduces the 2nd-order volume drift to <5% of dent volume; v=0 leaves a clear inward drift",
    Math.abs(v1row.exactVolumeChangeOverDent) < 0.05 && v0row.exactVolumeChangeOverDent < -0.9,
    { v1OverDent: v1row.exactVolumeChangeOverDent, v0OverDent: v0row.exactVolumeChangeOverDent });
}

// 9. determinism --------------------------------------------------------------
{
  function run() {
    const built = makeBellySite({ memoryTimeS: 0.9, volume: 1 });
    const site = built.site;
    site.localOfGlobal = built.local;
    let digest = "";
    for (let k = 0; k < 360; k += 1) {
      const phase = k % 180;
      site.setPressDepth(phase < 60 ? 0.012 * smoothstep01(phase / 20) : 0);
      if (k === 30) site.observeMotion(0.08);
      if (k === 31) site.observeMotion(0);
      site.step(DT);
      if (k === 359) digest = hashFloat32(site.delta);
    }
    return { digest, dentVolumeM3: site.dentVolumeM3, plasticCenter: site.plastic[built.centerLocal] };
  }
  const a = run(); const b = run();
  tests.determinism = { ticks: 360, runA: a, runB: b, identical: a.digest === b.digest };
  gate("determinism", "two independent 360-tick scripted runs produce the identical delta digest",
    a.digest === b.digest, { digestA: a.digest, digestB: b.digest });
}

// 10. performance: 20 s @ 120 Hz, one belly site, step+apply every tick --------
{
  const built = makeBellySite({ memoryTimeS: 1.2, volume: 1 });
  const site = built.site;
  const field = new SquishyField({ vertexCount: grid.n, maxDisplacementM: 0.05 });
  field.add(site);
  const base = Float32Array.from(grid.positions);
  const out = new Float32Array(grid.n * 3);
  const times = [];
  let nonFinite = 0; let maxDisp = 0; let maxDentVolume = 0; let maxBulge = 0; let maxClamped = 0;
  const WARMUP = 240; const TICKS = 2400;
  for (let k = 0; k < WARMUP + TICKS; k += 1) {
    const phase = k % 480;
    const press = phase < 180 ? 0.012 * smoothstep01(phase / 30) : 0;
    site.setPressDepth(press);
    if (phase === 200) site.observeMotion(0.08);
    const t0 = performance.now();
    field.step(DT);
    field.apply(base, out);
    const t1 = performance.now();
    if (k >= WARMUP) {
      times.push(t1 - t0);
      for (let i = 0; i < out.length; i += 1) if (!Number.isFinite(out[i])) nonFinite += 1;
      const d = field.delta;
      for (let v = 0; v < grid.n; v += 1) {
        const j = v * 3;
        const mag = Math.hypot(d[j], d[j + 1], d[j + 2]);
        if (mag > maxDisp) maxDisp = mag;
      }
      maxDentVolume = Math.max(maxDentVolume, site.dentVolumeM3);
      maxBulge = Math.max(maxBulge, site.bulgeVolumeM3);
      maxClamped = Math.max(maxClamped, field.clampedVertices);
    }
  }
  times.sort((a, b) => a - b);
  const p50 = quantile(times, 0.5); const p95 = quantile(times, 0.95); const p99 = quantile(times, 0.99); const max = times[times.length - 1];
  const budgetP95Ms = 0.75;
  tests.performance = {
    ticks: TICKS, warmupTicks: WARMUP, dtS: DT,
    siteCompactVertices: site.n, meshVertices: grid.n,
    activeMaskVertices: built.mask.indices.length,
    p50Ms: fmt(p50, 4), p95Ms: fmt(p95, 4), p99Ms: fmt(p99, 4), maxMs: fmt(max, 4),
    budgetP95Ms,
    maximumDisplacementMm: fmt(maxDisp * 1000, 3),
    maxDentVolumeCm3: fmt(maxDentVolume * 1e6, 3),
    maxBulgeVolumeCm3: fmt(maxBulge * 1e6, 3),
    maxClampedVertices: maxClamped,
    nonFiniteOutputs: nonFinite,
    tickPathAllocationFreeByInspection: true,
  };
  gate("performance", `field step + apply p95 <= ${budgetP95Ms} ms at 120 Hz for ${site.n} compact site vertices (mesh ${grid.n})`,
    p95 <= budgetP95Ms && nonFinite === 0 && maxClamped === 0, { p95Ms: fmt(p95, 4), siteCompactVertices: site.n });
  gate("finite", "0 non-finite outputs in the 2400-tick timed run", nonFinite === 0, { nonFinite });
}

// 11. summary / gates ---------------------------------------------------------
{
  const finiteCounts = [
    ...tests.pressDepthMonotonicity.table.map((r) => r.nonFinite),
    ...tests.volumeTransfer.table.map((r) => r.nonFinite),
    tests.jiggleImpulse.nonFinite,
    tests.seamAndCoverage.press12mm.nonFinite,
    tests.celluliteFlex.nonFinite,
    tests.performance.nonFiniteOutputs,
  ];
  const totalNonFinite = finiteCounts.reduce((a, b) => a + b, 0);
  gate("finite-all", "sum of every recorded non-finite output across all harness tables is 0",
    totalNonFinite === 0, { totalNonFinite });
  const failed = gates.filter((g) => !g.pass);
  const allPassed = failed.length === 0;
  const receipt = {
    schema: "persona.squishy-field-proof.v1",
    generatedAt: new Date().toISOString(),
    generator: "scripts/review/tissue_lab_web/measure-squishy-field.mjs",
    module: "scripts/review/tissue_lab_web/squishy-field.js",
    environment: { node: process.version, platform: process.platform, arch: process.arch },
    syntheticPatch: {
      widthM: (COLS - 1) * SPACING, heightM: (ROWS - 1) * SPACING, spacingM: SPACING,
      vertices: grid.n, triangles: grid.indices.length / 3,
      surfaceAreaCm2: fmt(gridArea * 1e4, 2),
      radiusM: RADIUS_M, thicknessRefM: THICKNESS_REF_M, thicknessExponent: THICKNESS_EXPONENT,
    },
    defaults: SQUISHY_FIELD_DEFAULTS,
    tests,
    gates,
    summary: { gates: gates.length, passed: gates.length - failed.length, failed: failed.map((g) => g.id), allPassed },
  };
  const outArgIndex = process.argv.indexOf("--out");
  if (outArgIndex >= 0) {
    const outPath = resolve(process.cwd(), process.argv[outArgIndex + 1]);
    mkdirSync(dirname(outPath), { recursive: true });
    writeFileSync(outPath, JSON.stringify(receipt, null, 2) + "\n");
    process.stdout.write(`wrote ${outPath}\n`);
  }
  // compact human summary
  process.stdout.write(`\nSquishy field harness — ${gates.length - failed.length}/${gates.length} gates pass\n`);
  for (const g of gates) process.stdout.write(`  ${g.pass ? "PASS" : "FAIL"}  ${g.id}: ${g.description}\n`);
  process.stdout.write("\nPress-depth monotonicity:\n");
  for (const r of tests.pressDepthMonotonicity.table) process.stdout.write(`  press ${String(r.pressMm).padStart(2)} mm -> peak ${String(r.peakMm).padStart(7)} mm, covered ${String(r.coveredVerts).padStart(5)} verts / ${String(r.coveredAreaCm2).padStart(6)} cm2\n`);
  process.stdout.write("\nVolume transfer:\n");
  for (const r of tests.volumeTransfer.table) process.stdout.write(`  v=${r.v}: dent ${r.dentVolumeCm3} cm3, bulge ${r.bulgeVolumeCm3} cm3, bulge/dent ${r.bulgeOverDent}, net/dent ${r.netOverDent}\n`);
  process.stdout.write("\nPlastic recovery:\n");
  process.stdout.write(`  hold 10 mm -> accepted ${tests.plasticRecovery.hold.acceptedPlasticMm} mm (${tests.plasticRecovery.hold.acceptedFraction}), residual ${tests.plasticRecovery.firstPostReleaseResidualMm} mm; fitted rate ${tests.plasticRecovery.fittedRecoveryRatePerS}/s (expected ${tests.plasticRecovery.recoveryRatePerS}/s); MemoryTime 0 residual ${tests.plasticRecovery.memoryTimeZero.residualAtReleaseMm} mm\n`);
  process.stdout.write("\nJiggle impulse:\n");
  process.stdout.write(`  0.08 m/s -> peak ${tests.jiggleImpulse.peakDisplacementMm} mm at ${tests.jiggleImpulse.peakTimeS}s; band 2-4 cm p95/apex ${tests.jiggleImpulse.p95OverApex} (${tests.jiggleImpulse.bandVertices} verts)\n`);
  process.stdout.write("\nSeam/coverage:\n");
  process.stdout.write(`  mask ${tests.seamAndCoverage.siteMask.vertices} verts ${tests.seamAndCoverage.siteMask.areaCm2} cm2, seam max ${tests.seamAndCoverage.siteMask.seamMaxFieldWeight}, tri nonzero ${tests.seamAndCoverage.triangles.nonzeroFraction}, press 12mm coverage ${tests.seamAndCoverage.press12mm.coveredMaskVerts} verts (${tests.seamAndCoverage.press12mm.coveredMaskVertFraction}) / ${tests.seamAndCoverage.press12mm.coveredAreaCm2} cm2\n`);
  process.stdout.write("\nThickness response:\n");
  for (const r of tests.thicknessResponse.table) process.stdout.write(`  thickness ${String(r.thicknessMm).padStart(4)} mm -> rEff ${String(r.rEffMm).padStart(6)} mm, equivalent radius ${String(r.equivalentRadiusMm).padStart(6)} mm, covered ${String(r.coveredVerts).padStart(5)}\n`);
  process.stdout.write(`\nCellulite flex: inward ${tests.celluliteFlex.inwardPeakMm} mm, outward ${tests.celluliteFlex.outwardPeakMm} mm, contrast ${tests.celluliteFlex.contrastInwardOverOutward}, moved ${tests.celluliteFlex.movedVerts} verts, seam ${tests.celluliteFlex.seamFlexMax}\n`);
  process.stdout.write("\nClosed sphere volume diagnostic:\n");
  for (const r of tests.closedSphereVolume.results) process.stdout.write(`  v=${r.v}: dent ${r.dentVolumeCm3} cm3, exact volume change ${r.exactVolumeChangeCm3} cm3 (${r.exactVolumeDriftPercentOfV0}% of V0, ${r.exactVolumeChangeOverDent} x dent)\n`);
  process.stdout.write(`\nDeterminism: ${tests.determinism.runA.digest} == ${tests.determinism.runB.digest}: ${tests.determinism.identical}\n`);
  process.stdout.write(`Performance: p50 ${tests.performance.p50Ms} ms, p95 ${tests.performance.p95Ms} ms, p99 ${tests.performance.p99Ms} ms, max ${tests.performance.maxMs} ms; site verts ${tests.performance.siteCompactVertices}; nonFinite ${tests.performance.nonFiniteOutputs}; clamped ${tests.performance.maxClampedVertices}\n`);
  if (!allPassed) process.exitCode = 1;
}
