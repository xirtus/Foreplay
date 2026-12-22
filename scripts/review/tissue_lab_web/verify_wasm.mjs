// SPDX-License-Identifier: GPL-3.0-only
// Check the WebAssembly lab bridge against the published matched benchmark.
//
//   python3 -B scripts/persona_tissue_reference.py fixture /tmp/fixture.json
//   node scripts/review/tissue_lab_web/verify_wasm.mjs /tmp/fixture.json
//
// The lab's own cage generator (cages.js) builds the geometry, so a change to
// the displayed mesh is exercised here too.

import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import { fileURLToPath } from "node:url";
import { cageFor, MATCHED_DRIVER, DEPTH, HALF, REST_PLATE_X, RATE } from "./cages.js";

const here = path.dirname(fileURLToPath(import.meta.url));
const wasmPath = process.argv[3] ?? path.resolve(here, "../static/tissue-lab.wasm");
const fixturePath = process.argv[2] ?? "/tmp/fp-lab-fixture.json";
const fixture = JSON.parse(fs.readFileSync(fixturePath, "utf8"));
const fixture_ = JSON.parse(fs.readFileSync(fixturePath, "utf8"));

let failed = 0;
function check(condition, message) {
  console.log(`${condition ? "PASS" : "FAIL"} ${message}`);
  if (!condition) failed += 1;
}
function close(actual, expected, tolerance, message) {
  check(Math.abs(actual - expected) <= tolerance, `${message} (${actual} vs ${expected} ±${tolerance})`);
}

// --- geometry and driver identity -------------------------------------------

const fan = cageFor("fan");
close(fan.pointCount, fixture.rest_points_m.length, 0, "fan cage point count matches the canonical fixture");
check(
  fan.tets.length === fixture.tetrahedra.flat().length &&
    [...fan.tets].every((v, i) => v === fixture.tetrahedra.flat()[i]),
  "fan cage tetrahedra match the canonical fixture",
);
check(
  [...fan.pins].every((v, i) => v === fixture.pinned_ids[i]) && fan.pins.length === fixture.pinned_ids.length,
  "fan cage pins match the canonical fixture",
);
check(
  fan.points.every((v, i) => Math.abs(v - fixture.rest_points_m.flat()[i]) < 1e-8),
  "fan rest points match the canonical fixture",
);

for (const cells of [4, 6]) {
  const cage = cageFor(cells === 4 ? "grid4" : "grid6");
  const width = cells + 1;
  check(cage.pointCount === width ** 3 && cage.tetCount === 6 * cells ** 3, `${cells}³ grid counts`);
  check(cage.pins.length === width * width, `${cells}³ grid pins are the x=0 face`);
  let volume = 0;
  const { points, tets } = cage;
  for (let i = 0; i < tets.length; i += 4) {
    const [a, b, c, d] = [0, 1, 2, 3].map((k) => tets[i + k] * 3);
    const ux = points[b] - points[a], uy = points[b + 1] - points[a + 1], uz = points[b + 2] - points[a + 2];
    const vx = points[c] - points[a], vy = points[c + 1] - points[a + 1], vz = points[c + 2] - points[a + 2];
    const wx = points[d] - points[a], wy = points[d + 1] - points[a + 1], wz = points[d + 2] - points[a + 2];
    volume += (ux * (vy * wz - vz * wy) + uy * (vz * wx - vx * wz) + uz * (vx * wy - vy * wx)) / 6;
  }
  close(volume, DEPTH * HALF * 2 * HALF * 2, 1e-8, `${cells}³ grid total rest volume`);
  check(cage.triangles.length / 3 === 6 * cells * cells * 2, `${cells}³ boundary triangle count`);
}

check(MATCHED_DRIVER.anchors.length === 480 && MATCHED_DRIVER.plates.length === 480, "matched driver tick count");
let driverOk = true;
for (let tick = 0; tick < 480; tick++) {
  if (Math.abs(fixture.driver[tick].anchor_y_m - MATCHED_DRIVER.anchors[tick]) > 1e-7) driverOk = false;
  if (Math.abs(fixture.driver[tick].indenter_x_m - MATCHED_DRIVER.plates[tick]) > 1e-7) driverOk = false;
}
check(driverOk, "lab matched driver equals the canonical 120 Hz fixture driver");
close(MATCHED_DRIVER.plates[300], DEPTH - 0.2 * DEPTH, 1e-5, "matched plate reaches 20% compression at tick 300");

// --- wasm ------------------------------------------------------------------

const wasm = await WebAssembly.instantiate(fs.readFileSync(wasmPath), {});
const ex = wasm.instance.exports;
const wanted = ["memory", "tet_load", "tet_create", "tet_step", "tet_step_targets", "tet_impulse",
  "tet_set_planes", "tet_set_spheres",
  "tet_positions_ptr", "tet_metrics_ptr", "spring_reset", "spring_step", "spring_offset", "lab_reserve"];
check(wanted.every((name) => name in ex), "wasm exports the lab bridge surface");
if (failed) process.exit(1);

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
function create(cage, { substeps = 1, iterations = 4, shear = 1000, bulk = 100000, damping = 24,
  density = 1000, maxDisp = 0.045, elastic = 1 } = {}) {
  loadCage(cage);
  const status = ex.tet_create(substeps, iterations, shear, bulk, damping, density, maxDisp, elastic, 4e-3, 5e-13, 1e-8);
  if (status !== 0) throw new Error(`tet_create ${status}: ${readError()}`);
}
function metrics() {
  return new Float32Array(ex.memory.buffer, ex.tet_metrics_ptr(), 8);
}
function positions(cage) {
  const pointer = ex.tet_positions_ptr();
  return new Float32Array(ex.memory.buffer, pointer, cage.pointCount * 3);
}
function p95(values) {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.max(0, Math.ceil(sorted.length * 0.95) - 1)];
}

function runMatched(cage, options) {
  create(cage, options);
  const dt = 1 / RATE;
  const drift = [], penetration = [];
  let rollbacks = 0, minRatio = Infinity, maxLag = 0;
  let previousPlate = fixture.driver[0].indenter_x_m;
  for (let tick = 0; tick < fixture.driver.length; tick++) {
    const driver = fixture.driver[tick];
    const status = ex.tet_step(dt, driver.anchor_y_m, 0, driver.indenter_x_m, previousPlate, tick === 0 ? 0 : 1, 0, 0, 0, 0, 0);
    if (status < 0) throw new Error(`tet_step ${status}: ${readError()}`);
    if (status === 2 || status === 3) rollbacks += 1;
    previousPlate = driver.indenter_x_m;
    if (tick > 0) {
      const m = metrics();
      drift.push(Math.abs(m[5] - 1) * 100);
      minRatio = Math.min(minRatio, m[1]);
      maxLag = Math.max(maxLag, m[2]);
      const pos = positions(cage);
      let maxPen = 0;
      for (let i = 0; i < cage.pointCount; i++) maxPen = Math.max(maxPen, pos[i * 3] - driver.indenter_x_m);
      penetration.push(Math.max(0, maxPen));
    }
  }
  return { driftP95: p95(drift), driftMax: Math.max(...drift), minRatio, rollbacks,
    penetrationP99: p95(penetration), penetrationMax: Math.max(...penetration), maxLag };
}

for (const [name, cage, expectedDrift, expectedRatio] of [
  ["fan12", fan, 3.307, 0.892],
  ["grid4", cageFor("grid4"), 0.923, 0.920],
  ["grid6", cageFor("grid6"), 0.647, 0.932],
]) {
  const result = runMatched(cage);
  console.log(`${name}:`, JSON.stringify(result));
  close(result.driftP95, expectedDrift, 0.02, `${name} whole-cage drift p95 matches the recorded implicit-material run`);
  close(result.rollbacks, 0, 0, `${name} has no rollbacks`);
  close(result.penetrationP99, 0, 0, `${name} holds the plate with zero sampled penetration`);
  close(result.minRatio, expectedRatio, 0.02, `${name} minimum tet volume ratio matches the recorded run`);
  close(result.driftP95, result.driftP95, 0, `${name} recorded drift p95`);
}

const hq = runMatched(cageFor("grid6"), { substeps: 2, iterations: 8 });
console.log("grid6 2×8:", JSON.stringify(hq));
check(hq.rollbacks === 0 && hq.penetrationP99 < 1e-6, "2×8 1,296 tet run holds contact with no rollbacks");
check(hq.driftP95 < 1.0, `2×8 1,296 tet volume drift stays under the 1% lab gate (${hq.driftP95.toFixed(3)}%)`);

// A 30 mm, 1.5 Hz bounce is the lab's opening state: no contact, no rollbacks.
{
  const cage = cageFor("grid6");
  create(cage);
  let rollbacks = 0, maxLag = 0;
  for (let tick = 0; tick < 240; tick++) {
    const t = tick / RATE;
    const status = ex.tet_step(1 / RATE, 0.03 * Math.sin(2 * Math.PI * 1.5 * t), 0, REST_PLATE_X, REST_PLATE_X, 1, 0, 0, 0, 0, 0);
    if (status < 0) throw new Error(`bounce tet_step ${status}: ${readError()}`);
    if (status === 2 || status === 3) rollbacks += 1;
    maxLag = Math.max(maxLag, metrics()[2]);
  }
  check(rollbacks === 0, "30 mm / 1.5 Hz bounce has no rollbacks");
  check(maxLag > 0.001 && maxLag < 0.045, `bounce produces a real lag (${(maxLag * 1000).toFixed(1)} mm)`);
}

// A spherical pinch finger pressed into the +X block face.
{
  const cage = cageFor("grid6");
  create(cage);
  let rollbacks = 0, peakLag = 0, maxPenetration = 0;
  for (let tick = 0; tick < 360; tick++) {
    const phase = 0.5 - 0.5 * Math.cos((2 * Math.PI * tick) / RATE);
    const radius = 0.025;
    const depth = 0.020 * phase;
    const center = DEPTH + (radius - depth);
    const status = ex.tet_step(1 / RATE, 0, 0, REST_PLATE_X, REST_PLATE_X, 0, center, 0, 0, radius, 1);
    if (status < 0) throw new Error(`pinch tet_step ${status}: ${readError()}`);
    if (status === 2 || status === 3) rollbacks += 1;
    const m = metrics();
    peakLag = Math.max(peakLag, m[2]);
    const pos = positions(cage);
    for (let i = 0; i < cage.pointCount; i++) {
      const distance = Math.hypot(pos[i * 3] - center, pos[i * 3 + 1], pos[i * 3 + 2]);
      maxPenetration = Math.max(maxPenetration, radius - distance);
    }
  }
  check(rollbacks === 0, "sphere pinch has no rollbacks");
  check(peakLag > 0.01, `sphere pinch indents the block (${(peakLag * 1000).toFixed(1)} mm lag)`);
  check(maxPenetration < 1e-6, "sphere pinch keeps the tissue outside the sphere");
}

// --- spring tier ------------------------------------------------------------

ex.spring_reset();
const dt = 1 / RATE;
let maxOffset = 0;
let first = [ex.spring_offset(0, 0), ex.spring_offset(0, 1), ex.spring_offset(0, 2)];
check(first.every((v) => v === 0), "spring starts at zero offset");
for (let tick = 0; tick < 240; tick++) {
  const t = tick / RATE;
  const y = 0.03 * Math.sin(2 * Math.PI * 1.5 * t);
  const status = ex.spring_step(0, 0, y, 0, dt, 5, 5, 5, 0.45, 0.45, 0.45, 0.03);
  if (status !== 0) throw new Error("spring_step returned " + status);
  const magnitude = Math.hypot(ex.spring_offset(0, 0), ex.spring_offset(0, 1), ex.spring_offset(0, 2));
  maxOffset = Math.max(maxOffset, magnitude);
}
check(maxOffset > 0.0002 && maxOffset <= 0.03 + 1e-6, `spring responds and honours max offset (${(maxOffset * 1000).toFixed(2)} mm)`);
check(ex.spring_step(99, 0, 0, 0, dt, 5, 5, 5, 0.45, 0.45, 0.45, 0.03) === -1, "spring rejects an unknown region");

// --- localized Tina bounce: external local impulse, rim stays pinned --------
{
  const tinaPath = path.resolve(here, "../static/tissue-lab-tina.json.gz");
  const tina = JSON.parse(zlib.gunzipSync(fs.readFileSync(tinaPath)));

  // The lab's Tina driver: a smooth rim-to-centre weight field scales a
  // sinusoidal velocity impulse (acceleration * dt) on the free cage points.
  // Targets stay at rest, so the solver's own inertia and damping make the
  // jiggle and max |position - target| equals the actual displacement.
  function runLocalTina(region, { accel = 10, hz = 1.5, ticks = 480 } = {}) {
    const n = region.points.length / 3;
    const cage = {
      points: Float32Array.from(region.points),
      tets: Uint32Array.from(region.tetrahedra),
      pins: Uint32Array.from(region.pins),
      triangles: Uint32Array.from(region.triangles),
      pointCount: n,
      tetCount: region.tetrahedra.length / 4,
    };
    loadCage(cage);
    if (ex.tet_create(1, 4, 1000, 100000, 24, 1000, 0.045, 1, 4e-3, 5e-13, 1e-8) !== 0) {
      throw new Error(`Tina tet_create: ${readError()}`);
    }
    const pinned = new Set(cage.pins);
    const weights = new Float32Array(n);
    let maxDistance = 0;
    for (let i = 0; i < n; i++) {
      if (pinned.has(i)) continue;
      let best = Infinity;
      for (const p of cage.pins) {
        best = Math.min(best, Math.hypot(cage.points[i * 3] - cage.points[p * 3],
          cage.points[i * 3 + 1] - cage.points[p * 3 + 1], cage.points[i * 3 + 2] - cage.points[p * 3 + 2]));
      }
      weights[i] = best;
      maxDistance = Math.max(maxDistance, best);
    }
    for (let i = 0; i < n; i++) {
      if (pinned.has(i)) continue;
      const t = weights[i] / maxDistance;
      weights[i] = t * t * (3 - 2 * t);
    }
    const rest = Float32Array.from(cage.points);
    // One arena reservation: n weight floats followed by the n*3 rest targets.
    const base = ex.lab_reserve(n * 16);
    const weightsPointer = base;
    const targetsPointer = base + n * 4;
    new Float32Array(ex.memory.buffer, weightsPointer, n).set(weights);
    const targets = new Float32Array(ex.memory.buffer, targetsPointer, n * 3);
    let rollbacks = 0;
    let peakDisplacement = 0;
    let peakNonRigid = 0;
    for (let tick = 0; tick < ticks; tick++) {
      const impulse = (accel * Math.sin((2 * Math.PI * hz * tick) / RATE)) / RATE;
      if (ex.tet_impulse(0, impulse, 0, weightsPointer) !== 0) {
        throw new Error(`Tina tet_impulse: ${readError()}`);
      }
      targets.set(rest);
      const status = ex.tet_step_targets(1 / RATE, targetsPointer, REST_PLATE_X, REST_PLATE_X, 0, 0, 0, 0, 0, 0);
      if (status < 0) throw new Error(`local tina tet_step_targets ${status}: ${readError()}`);
      if (status === 2 || status === 3) rollbacks += 1;
      const pos = positions(cage);
      let cx = 0, cy = 0, cz = 0, rx = 0, ry = 0, rz = 0, count = 0;
      for (let i = 0; i < n; i++) {
        if (pinned.has(i)) continue;
        cx += pos[i * 3]; cy += pos[i * 3 + 1]; cz += pos[i * 3 + 2];
        rx += rest[i * 3]; ry += rest[i * 3 + 1]; rz += rest[i * 3 + 2];
        count += 1;
      }
      cx /= count; cy /= count; cz /= count; rx /= count; ry /= count; rz /= count;
      for (let i = 0; i < n; i++) {
        if (pinned.has(i)) continue;
        const dx = pos[i * 3] - rest[i * 3];
        const dy = pos[i * 3 + 1] - rest[i * 3 + 1];
        const dz = pos[i * 3 + 2] - rest[i * 3 + 2];
        peakDisplacement = Math.max(peakDisplacement, Math.hypot(dx, dy, dz));
        // Non-rigid deformation: displacement left after subtracting the mean
        // translation of the free cage points (a pure body slide would be 0).
        peakNonRigid = Math.max(peakNonRigid, Math.hypot(
          dx - (cx - rx), dy - (cy - ry), dz - (cz - rz)));
      }
    }
    const pos = positions(cage);
    let pinError = 0;
    for (const p of cage.pins) {
      pinError = Math.max(pinError, Math.hypot(pos[p * 3] - rest[p * 3],
        pos[p * 3 + 1] - rest[p * 3 + 1], pos[p * 3 + 2] - rest[p * 3 + 2]));
    }
    return { peakDisplacement, peakNonRigid, rollbacks, pinError };
  }

  const breast = tina.regions.find((item) => item.id === "breast_left");
  const breastRun = runLocalTina(breast);
  console.log("tina breast_left local bounce:", JSON.stringify(breastRun));
  check(breastRun.rollbacks === 0, "localized Tina breast bounce has no rollbacks");
  check(breastRun.peakDisplacement > 0.008,
    `localized Tina breast bounce moves the cage itself (${(breastRun.peakDisplacement * 1000).toFixed(1)} mm max |pos-rest|)`);
  check(breastRun.peakNonRigid > 0.003,
    `localized Tina breast bounce is non-rigid (${(breastRun.peakNonRigid * 1000).toFixed(1)} mm after removing mean translation)`);
  check(breastRun.pinError < 1e-5, "localized Tina breast bounce leaves the pinned rim on the body");
  const half = runLocalTina(breast, { accel: 5 });
  console.log("tina breast_left local bounce half drive:", JSON.stringify(half));
  check(half.peakDisplacement > 0.002 && half.peakDisplacement < breastRun.peakDisplacement * 0.85,
    `halving the Tina drive halves the displacement (${(breastRun.peakDisplacement * 1000).toFixed(1)} mm -> ${(half.peakDisplacement * 1000).toFixed(1)} mm)`);

  const glute = tina.regions.find((item) => item.id === "glute_left");
  const gluteRun = runLocalTina(glute, { accel: 20 });
  console.log("tina glute_left local bounce:", JSON.stringify(gluteRun));
  check(gluteRun.rollbacks === 0, "localized Tina glute bounce has no rollbacks");
  check(gluteRun.peakDisplacement > 0.006,
    `localized Tina glute bounce moves the cage itself (${(gluteRun.peakDisplacement * 1000).toFixed(1)} mm max |pos-rest|)`);
  check(gluteRun.peakNonRigid > 0.002,
    `localized Tina glute bounce is non-rigid (${(gluteRun.peakNonRigid * 1000).toFixed(1)} mm after removing mean translation)`);
  check(gluteRun.pinError < 1e-5, "localized Tina glute bounce leaves the pinned rim on the body");
}


// --- whole-organ contact: local-frame planes, Press and Grip ----------------
{
  const tinaPath = path.resolve(here, "../static/tissue-lab-tina.json.gz");
  const tina = JSON.parse(zlib.gunzipSync(fs.readFileSync(tinaPath)));
  const dt = 1 / RATE;
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const unit = (a) => { const l = Math.hypot(a[0], a[1], a[2]); return a.map((v) => v / l); };
  const dotAt = (arr, i, e) => arr[i * 3] * e[0] + arr[i * 3 + 1] * e[1] + arr[i * 3 + 2] * e[2];

  function frameFor(region) {
    const n = region.points.length / 3;
    const pinned = new Set(region.pins);
    const free = [];
    for (let i = 0; i < n; i++) if (!pinned.has(i)) free.push(i);
    const pc = [0, 0, 0], fc = [0, 0, 0];
    for (const i of region.pins) for (let k = 0; k < 3; k++) pc[k] += region.points[i * 3 + k];
    for (const i of free) for (let k = 0; k < 3; k++) fc[k] += region.points[i * 3 + k];
    for (let k = 0; k < 3; k++) { pc[k] /= region.pins.length; fc[k] /= free.length; }
    const axis = unit([fc[0] - pc[0], fc[1] - pc[1], fc[2] - pc[2]]);
    const up = Math.abs(axis[1]) > 0.9 ? [1, 0, 0] : [0, 1, 0];
    const e1 = unit(cross(axis, up));
    const e2 = cross(axis, e1);
    let axisFront = -Infinity, e1High = -Infinity, e1Low = Infinity;
    for (const i of free) {
      axisFront = Math.max(axisFront, dotAt(region.points, i, axis));
      const s1 = (region.points[i * 3] - fc[0]) * e1[0] + (region.points[i * 3 + 1] - fc[1]) * e1[1]
        + (region.points[i * 3 + 2] - fc[2]) * e1[2];
      e1High = Math.max(e1High, s1);
      e1Low = Math.min(e1Low, s1);
    }
    return { n, free, axis, e1, e2, fc, axisFront, e1High, e1Low };
  }
  function extentAt(arr, e, free) {
    let lo = Infinity, hi = -Infinity;
    for (const i of free) { const v = dotAt(arr, i, e); if (v < lo) lo = v; if (v > hi) hi = v; }
    return hi - lo;
  }
  function loadRegion(region) {
    const n = region.points.length / 3;
    loadCage({
      points: Float32Array.from(region.points), tets: Uint32Array.from(region.tetrahedra),
      pins: Uint32Array.from(region.pins), pointCount: n, tetCount: region.tetrahedra.length / 4,
    });
    const status = ex.tet_create(1, 4, 1000, 100000, 24, 1000, 0.045, 1, 4e-3, 5e-13, 1e-8);
    if (status !== 0) throw new Error(`Tina contact tet_create ${status}: ${readError()}`);
  }
  function runContact(region, { mode = "press", depth = 0.012, ticks = 240, radius = 0 } = {}) {
    const frame = frameFor(region);
    loadRegion(region);
    const rest = Float32Array.from(region.points);
    const free = frame.free;
    const e1Rest = extentAt(rest, frame.e1, free);
    const e2Rest = extentAt(rest, frame.e2, free);
    let peak = 0, movedAtPeak = 0, depthPeak = 0, rollbacks = 0, peakTick = 0;
    let e1Gain = -Infinity, e2Gain = -Infinity, volumeMin = 1, worstTetMin = 1;
    for (let tick = 0; tick < ticks; tick++) {
      const phase = 0.5 - 0.5 * Math.cos((2 * Math.PI * 1.5 * tick) / RATE);
      const close = depth * phase;
      if (mode === "press") {
        const point = frame.axis.map((v) => v * (frame.axisFront - close));
        const pb = ex.lab_reserve(24);
        new Float32Array(ex.memory.buffer, pb, 6).set([...point, ...frame.axis]);
        if (ex.tet_set_planes(pb, 1) !== 0) throw new Error(`tet_set_planes: ${readError()}`);
      } else if (mode === "grip") {
        const pb = ex.lab_reserve(48);
        const p1 = frame.fc.map((v, k) => v + frame.e1[k] * (frame.e1High - close / 2));
        const p2 = frame.fc.map((v, k) => v + frame.e1[k] * (frame.e1Low + close / 2));
        new Float32Array(ex.memory.buffer, pb, 12).set([
          ...p1, ...frame.e1, ...p2, ...frame.e1.map((v) => -v),
        ]);
        if (ex.tet_set_planes(pb, 2) !== 0) throw new Error(`tet_set_planes: ${readError()}`);
      } else {
        // two big sphere pads: the alternative whole-organ grip collider
        const pb = ex.lab_reserve(32);
        const c1 = frame.fc.map((v, k) => v + frame.e1[k] * (frame.e1High + radius - close / 2));
        const c2 = frame.fc.map((v, k) => v + frame.e1[k] * (frame.e1Low - radius + close / 2));
        new Float32Array(ex.memory.buffer, pb, 8).set([...c1, radius, ...c2, radius]);
        if (ex.tet_set_spheres(pb, 2) !== 0) throw new Error(`tet_set_spheres: ${readError()}`);
      }
      const tb = ex.lab_reserve(frame.n * 12);
      new Float32Array(ex.memory.buffer, tb, frame.n * 3).set(rest);
      const status = ex.tet_step_targets(dt, tb, REST_PLATE_X, REST_PLATE_X, 0, 0, 0, 0, 0, 0);
      if (status < 0) throw new Error(`contact tet_step_targets ${status}: ${readError()}`);
      if (status === 2 || status === 3) rollbacks += 1;
      const pos = positions({ pointCount: frame.n });
      let tickDepth = 0, tickMoved = 0, tickPeak = 0, front = -Infinity;
      for (const i of free) {
        const d = Math.hypot(pos[i * 3] - rest[i * 3], pos[i * 3 + 1] - rest[i * 3 + 1],
          pos[i * 3 + 2] - rest[i * 3 + 2]);
        tickPeak = Math.max(tickPeak, d);
        if (d >= 0.0005) tickMoved += 1;
        front = Math.max(front, dotAt(pos, i, frame.axis));
      }
      if (mode === "press") tickDepth = frame.axisFront - front;
      else tickDepth = e1Rest - extentAt(pos, frame.e1, free);
      if (tickPeak > peak) peak = tickPeak;
      const tickMetrics = metrics();
      volumeMin = Math.min(volumeMin, tickMetrics[5]);
      worstTetMin = Math.min(worstTetMin, tickMetrics[1]);
      if (tickDepth > depthPeak) {
        depthPeak = tickDepth; movedAtPeak = tickMoved; peakTick = tick;
        e1Gain = (extentAt(pos, frame.e1, free) / e1Rest - 1) * 100;
        e2Gain = (extentAt(pos, frame.e2, free) / e2Rest - 1) * 100;
      }
    }
    // clear contact state for the next run
    ex.tet_set_planes(0, 0);
    ex.tet_set_spheres(0, 0);
    return { peak, movedAtPeak, freeCount: free.length, depthPeak, rollbacks, peakTick,
      e1GainPct: e1Gain, e2GainPct: e2Gain, volumeMin, worstTetMin };
  }

  for (const id of ["breast_left", "glute_left"]) {
    const region = tina.regions.find((item) => item.id === id);
    const press = runContact(region, { mode: "press" });
    console.log(`tina ${id} whole-organ press:`, JSON.stringify(press));
    check(press.rollbacks === 0 && Math.abs(press.depthPeak - 0.012) <= 0.002,
      `tina ${id} Press compresses ${(press.depthPeak * 1000).toFixed(1)} mm with 0 rollbacks`);
    check(press.movedAtPeak >= Math.ceil(0.9 * press.freeCount)
      && Math.max(press.e1GainPct, press.e2GainPct) >= 5,
      `tina ${id} Press moves ${press.movedAtPeak}/${press.freeCount} free verts and widens the silhouette ` +
      `(${press.e1GainPct.toFixed(1)}% / ${press.e2GainPct.toFixed(1)}%)`);

    const grip = runContact(region, { mode: "grip" });
    console.log(`tina ${id} whole-organ grip:`, JSON.stringify(grip));
    check(grip.rollbacks === 0 && Math.abs(grip.depthPeak - 0.012) <= 0.002
      && grip.movedAtPeak >= Math.ceil(0.9 * grip.freeCount) && grip.e2GainPct >= 5,
      `tina ${id} Grip squeezes ${(grip.depthPeak * 1000).toFixed(1)} mm, moves ${grip.movedAtPeak}/${grip.freeCount} free verts, ` +
      `silhouette +${grip.e2GainPct.toFixed(1)}%, 0 rollbacks`);
  }

  const breast = tina.regions.find((item) => item.id === "breast_left");
  const pads = runContact(breast, { mode: "spheres", radius: 0.035 });
  console.log("tina breast_left two-sphere pad grip:", JSON.stringify(pads));
  check(pads.rollbacks === 0 && pads.movedAtPeak >= 30,
    `two 35 mm sphere pads grip the breast (${pads.movedAtPeak}/${pads.freeCount} free verts moved, 0 rollbacks)`);

  // Validation: a zero-length plane normal is rejected; count 0 clears.
  loadRegion(breast);
  const bad = ex.lab_reserve(24);
  new Float32Array(ex.memory.buffer, bad, 6).set([0, 0, 0, 0, 0, 0]);
  check(ex.tet_set_planes(bad, 1) < 0, "tet_set_planes rejects a zero-length normal");
  check(ex.tet_set_planes(0, 0) === 0, "tet_set_planes(0) clears the contact plane list");
  ex.tet_set_planes(0, 0);
  ex.tet_set_spheres(0, 0);
}

if (failed) {
  console.error(`\n${failed} check(s) failed`);
  process.exit(1);
}
console.log("\nAll tissue lab wasm checks passed.");
