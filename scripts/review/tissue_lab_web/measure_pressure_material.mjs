// SPDX-License-Identifier: GPL-3.0-only
// Measure the opt-in whole-cage volume pressure and Maxwell viscoelastic
// material on the production implicit tetrahedral kernel (WebAssembly build).
//
//   node scripts/review/tissue_lab_web/measure_pressure_material.mjs [fixture.json] [out.json]
//
// Defaults: /tmp/fp-lab-fixture.json and
// docs/persona/tissue-review-media/jiggle-lab-pressure-material.json.
// The canonical block material (pressure 0, no viscoelastic relaxation) is
// exactly the verify_wasm.mjs default and is checked separately by that script.
import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import { fileURLToPath } from "node:url";
import { cageFor, RATE, REST_PLATE_X } from "./cages.js";

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, "../../..");
const fixturePath = process.argv[2] ?? "/tmp/fp-lab-fixture.json";
const outPath = process.argv[3] ?? path.join(root, "docs/persona/tissue-review-media/jiggle-lab-pressure-material.json");
const fixture = JSON.parse(fs.readFileSync(fixturePath, "utf8"));
const tina = JSON.parse(zlib.gunzipSync(fs.readFileSync(path.join(here, "../static/tissue-lab-tina.json.gz"))));
const ex = (await WebAssembly.instantiate(fs.readFileSync(path.join(here, "../static/tissue-lab.wasm")), {})).instance.exports;

const PRESSURE_DEFAULT = 400000;
const VISCO = { equilibrium: 0.35, relaxationSeconds: 1.5 };

function readError() {
  return new TextDecoder().decode(new Uint8Array(ex.memory.buffer, ex.lab_error_ptr(), ex.lab_error_len()));
}
function loadCage(cage) {
  const pb = cage.points.byteLength, tb = cage.tets.byteLength, nb = cage.pins.byteLength;
  const base = ex.lab_reserve(pb + tb + nb);
  const memory = new Uint8Array(ex.memory.buffer);
  memory.set(new Uint8Array(cage.points.buffer), base);
  memory.set(new Uint8Array(cage.tets.buffer), base + pb);
  memory.set(new Uint8Array(cage.pins.buffer), base + pb + tb);
  const status = ex.tet_load(cage.pointCount, cage.tetCount, cage.pins.length, base, base + pb, base + pb + tb);
  if (status !== 0) throw new Error(`tet_load ${status}: ${readError()}`);
}
function create(cage, { pressure = 0, visco = false } = {}) {
  loadCage(cage);
  const status = ex.tet_create_ex(
    1, 4, 1000, 100000, 24, 1000, 0.045, 1, 4e-3, 5e-13, 1e-8,
    pressure, VISCO.equilibrium, visco ? VISCO.relaxationSeconds : 0,
  );
  if (status !== 0) throw new Error(`tet_create_ex ${status}: ${readError()}`);
}
function metrics() {
  return new Float32Array(ex.memory.buffer, ex.tet_metrics_ptr(), 8);
}
function positions(cage) {
  return new Float32Array(ex.memory.buffer, ex.tet_positions_ptr(), cage.pointCount * 3);
}
function extent(pos, n, axis) {
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < n; i += 1) { const v = pos[i * 3 + axis]; if (v < lo) lo = v; if (v > hi) hi = v; }
  return hi - lo;
}
function localWeights(cage) {
  const n = cage.pointCount;
  const pinned = new Set(cage.pins);
  const weights = new Float32Array(n);
  let maxDistance = 0;
  for (let i = 0; i < n; i += 1) {
    if (pinned.has(i)) continue;
    let best = Infinity;
    for (const p of cage.pins) best = Math.min(best, Math.hypot(cage.points[i * 3] - cage.points[p * 3], cage.points[i * 3 + 1] - cage.points[p * 3 + 1], cage.points[i * 3 + 2] - cage.points[p * 3 + 2]));
    weights[i] = best;
    maxDistance = Math.max(maxDistance, best);
  }
  for (let i = 0; i < n; i += 1) {
    if (pinned.has(i)) continue;
    const t = weights[i] / maxDistance;
    weights[i] = t * t * (3 - 2 * t);
  }
  return weights;
}
function tinaCage(region) {
  const points = Float32Array.from(region.points);
  return {
    id: region.id, points, tets: Uint32Array.from(region.tetrahedra), pins: Uint32Array.from(region.pins),
    pointCount: points.length / 3, tetCount: region.tetrahedra.length / 4,
  };
}

// --- Block: the canonical matched squeeze driver, with opt-in pressure -------
function blockSqueeze(pressure) {
  const cage = cageFor("grid6");
  create(cage, { pressure });
  const rest = Float32Array.from(cage.points);
  const restY = extent(rest, cage.pointCount, 1), restZ = extent(rest, cage.pointCount, 2);
  let previousPlate = fixture.driver[0].indenter_x_m;
  let rollbacks = 0, maxDrift = 0, peakY = restY, peakZ = restZ, worstTet = Infinity, driftAt300 = 0;
  const driftSeries = [];
  for (let tick = 0; tick < fixture.driver.length; tick += 1) {
    const driver = fixture.driver[tick];
    const status = ex.tet_step(1 / RATE, driver.anchor_y_m, 0, driver.indenter_x_m, previousPlate, tick === 0 ? 0 : 1, 0, 0, 0, 0, 0);
    if (status < 0) throw new Error(`block tet_step ${status}: ${readError()}`);
    if (status === 2 || status === 3) rollbacks += 1;
    previousPlate = driver.indenter_x_m;
    if (tick > 0) {
      const m = metrics();
      const drift = Math.abs(m[5] - 1) * 100;
      maxDrift = Math.max(maxDrift, drift);
      driftSeries.push(drift);
      worstTet = Math.min(worstTet, m[1]);
      const pos = positions(cage);
      peakY = Math.max(peakY, extent(pos, cage.pointCount, 1));
      peakZ = Math.max(peakZ, extent(pos, cage.pointCount, 2));
      if (tick === 300) driftAt300 = drift;
    }
  }
  driftSeries.sort((a, b) => a - b);
  return {
    pressure, rollbacks,
    driftP95Pct: driftSeries[Math.ceil(driftSeries.length * 0.95) - 1],
    driftMaxPct: maxDrift, driftAtTick300Pct: driftAt300,
    lateralYPeakPct: ((peakY - restY) / restY) * 100,
    lateralZPeakPct: ((peakZ - restZ) / restZ) * 100,
    worstTet,
  };
}

// --- Tina: localized bounce impulse / pinch sphere ---------------------------
function tinaRun(region, { pressure = 0, visco = false, mode = "bounce", accel = 10, hz = 1.5, ticks = 480 } = {}) {
  const cage = tinaCage(region);
  create(cage, { pressure, visco });
  const n = cage.pointCount, pinned = new Set(cage.pins);
  const weights = localWeights(cage), rest = Float32Array.from(cage.points);
  const base = ex.lab_reserve(n * 16);
  const weightsPointer = base, targetsPointer = base + n * 4;
  new Float32Array(ex.memory.buffer, weightsPointer, n).set(weights);
  const targets = new Float32Array(ex.memory.buffer, targetsPointer, n * 3);
  let rollbacks = 0, peakDisplacement = 0, peakNonRigid = 0, maxDrift = 0, worstTet = Infinity;
  const radius = 0.020, depthMax = 0.012;
  const point = region.pinch_point, outward = region.pinch_outward;
  for (let tick = 0; tick < ticks; tick += 1) {
    if (mode === "bounce") {
      const impulse = (accel * Math.sin((2 * Math.PI * hz * tick) / RATE)) / RATE;
      if (ex.tet_impulse(0, impulse, 0, weightsPointer) !== 0) throw new Error(`tet_impulse ${readError()}`);
    }
    targets.set(rest);
    let status;
    if (mode === "pinch") {
      const pulse = 0.5 - 0.5 * Math.cos((2 * Math.PI * hz * tick) / RATE);
      const depth = depthMax * pulse;
      status = ex.tet_step_targets(1 / RATE, targetsPointer, REST_PLATE_X, REST_PLATE_X, 0,
        point[0] + outward[0] * (radius - depth), point[1] + outward[1] * (radius - depth),
        point[2] + outward[2] * (radius - depth), radius, 1);
    } else {
      status = ex.tet_step_targets(1 / RATE, targetsPointer, REST_PLATE_X, REST_PLATE_X, 0, 0, 0, 0, 0, 0);
    }
    if (status < 0) throw new Error(`tina tet_step_targets ${status}: ${readError()}`);
    if (status === 2 || status === 3) rollbacks += 1;
    const m = metrics();
    maxDrift = Math.max(maxDrift, Math.abs(m[5] - 1) * 100);
    worstTet = Math.min(worstTet, m[1]);
    const pos = positions(cage);
    let cx = 0, cy = 0, cz = 0, rx = 0, ry = 0, rz = 0, count = 0;
    for (let i = 0; i < n; i += 1) {
      if (pinned.has(i)) continue;
      cx += pos[i * 3]; cy += pos[i * 3 + 1]; cz += pos[i * 3 + 2];
      rx += rest[i * 3]; ry += rest[i * 3 + 1]; rz += rest[i * 3 + 2]; count += 1;
    }
    cx /= count; cy /= count; cz /= count; rx /= count; ry /= count; rz /= count;
    for (let i = 0; i < n; i += 1) {
      if (pinned.has(i)) continue;
      const dx = pos[i * 3] - rest[i * 3], dy = pos[i * 3 + 1] - rest[i * 3 + 1], dz = pos[i * 3 + 2] - rest[i * 3 + 2];
      peakDisplacement = Math.max(peakDisplacement, Math.hypot(dx, dy, dz));
      peakNonRigid = Math.max(peakNonRigid, Math.hypot(dx - (cx - rx), dy - (cy - ry), dz - (cz - rz)));
    }
  }
  return {
    id: region.id, mode, pressure, visco, ticks,
    peakMm: peakDisplacement * 1000, peakNonRigidMm: peakNonRigid * 1000,
    driftMaxPct: maxDrift, worstTet, rollbacks,
  };
}

// --- Tina: pinch to 12 mm, hold, release, then 2 s of recovery ---------------
function tinaHoldRelease(region, pressure) {
  const cage = tinaCage(region);
  create(cage, { pressure });
  const n = cage.pointCount, rest = Float32Array.from(cage.points);
  const base = ex.lab_reserve(n * 12);
  const targets = new Float32Array(ex.memory.buffer, base, n * 3);
  const radius = 0.020, depthMax = 0.012;
  const point = region.pinch_point, outward = region.pinch_outward;
  let peakDrift = 0, afterTwoSeconds = 0, rollbacks = 0, worstTet = Infinity;
  const depthAt = (tick) => {
    const t = tick / RATE;
    if (t < 0.5) return depthMax * (t / 0.5);
    if (t < 1.5) return depthMax;
    if (t < 2.0) return depthMax * (1 - (t - 1.5) / 0.5);
    return 0;
  };
  for (let tick = 0; tick < 600; tick += 1) {
    targets.set(rest);
    const depth = depthAt(tick);
    const status = ex.tet_step_targets(1 / RATE, base, REST_PLATE_X, REST_PLATE_X, 0,
      point[0] + outward[0] * (radius - depth), point[1] + outward[1] * (radius - depth),
      point[2] + outward[2] * (radius - depth), radius, 1);
    if (status < 0) throw new Error(`hold-release tet_step_targets ${status}: ${readError()}`);
    if (status === 2 || status === 3) rollbacks += 1;
    const m = metrics();
    peakDrift = Math.max(peakDrift, Math.abs(m[5] - 1) * 100);
    worstTet = Math.min(worstTet, m[1]);
    if (tick === 480) afterTwoSeconds = Math.abs(m[5] - 1) * 100; // t=4 s: 2 s after full release
  }
  return { id: region.id, pressure, peakDriftPct: peakDrift, twoSecondsAfterReleasePct: afterTwoSeconds, worstTet, rollbacks };
}

const results = {
  schema: "foreplay.persona.jiggle-lab-pressure-material/1",
  rateHz: RATE,
  defaults: { tinaVolumePressurePa: PRESSURE_DEFAULT, maxwell: VISCO },
  sag: {},
  block: [],
  tina: [],
  holdRelease: [],
};

// Production sag calibration helper (wasm export backed by solver.rs).
for (const sagMm of [10, 25, 110, 300, 100000]) {
  results.sag[sagMm] = ex.sag_frequency_hz(sagMm / 1000);
}
for (const sag of [0, -1, NaN]) results.sag[String(sag)] = ex.sag_frequency_hz(sag / 1000);

for (const pressure of [0, 100000, 400000]) results.block.push(blockSqueeze(pressure));

for (const pressure of [0, PRESSURE_DEFAULT]) {
  for (const region of tina.regions) {
    const accel = region.id.startsWith("glute") ? 20 : 10;
    results.tina.push(tinaRun(region, { pressure, mode: "bounce", accel }));
    results.tina.push(tinaRun(region, { pressure, mode: "pinch" }));
  }
}
for (const region of tina.regions) {
  results.holdRelease.push(tinaHoldRelease(region, PRESSURE_DEFAULT));
  results.holdRelease.push(tinaHoldRelease(region, 0));
}
// Maxwell viscoelasticity (opt-in): a 480-tick bounce and a 30 s stability run.
for (const region of tina.regions) {
  const accel = region.id.startsWith("glute") ? 20 : 10;
  results.tina.push(tinaRun(region, { pressure: PRESSURE_DEFAULT, visco: true, mode: "bounce", accel, ticks: 480 }));
  results.tina.push(tinaRun(region, { pressure: PRESSURE_DEFAULT, visco: true, mode: "bounce", accel, ticks: 3600 }));
}

fs.writeFileSync(outPath, JSON.stringify(results, null, 2) + "\n");
console.log(`wrote ${path.relative(root, outPath)}`);
console.log("sag (mm -> Hz):", JSON.stringify(results.sag));
console.log("block squeeze:"); console.table(results.block.map((r) => ({ p: r.pressure, rb: r.rollbacks, driftP95: r.driftP95Pct, driftMax: r.driftMaxPct, lateralY: r.lateralYPeakPct, lateralZ: r.lateralZPeakPct, worstTet: r.worstTet })));
console.log("tina pressure 0 vs default:");
console.table(results.tina.filter((r) => r.ticks === 480 && !r.visco).map((r) => ({ id: r.id, mode: r.mode, p: r.pressure, peakMm: +r.peakMm.toFixed(2), nonRigidMm: +r.peakNonRigidMm.toFixed(2), driftMax: +r.driftMaxPct.toFixed(2), worstTet: +r.worstTet.toFixed(3), rb: r.rollbacks })));
console.log("tina hold-release (pressure 0 vs default):");
console.table(results.holdRelease.map((r) => ({ id: r.id, p: r.pressure, peak: +r.peakDriftPct.toFixed(2), after2s: +r.twoSecondsAfterReleasePct.toFixed(3), rb: r.rollbacks })));
console.log("tina viscoelastic 0.48 s and 30 s runs:");
console.table(results.tina.filter((r) => r.visco).map((r) => ({ id: r.id, ticks: r.ticks, peakMm: +r.peakMm.toFixed(2), nonRigidMm: +r.peakNonRigidMm.toFixed(2), driftMax: +r.driftMaxPct.toFixed(2), worstTet: +r.worstTet.toFixed(3), rb: r.rollbacks })));
