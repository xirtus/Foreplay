/* SPDX-License-Identifier: GPL-3.0-only
 * Foreplay Persona tissue jiggle lab.
 *
 * Live Three.js view of the production Persona tissue kernels, compiled to
 * WebAssembly:
 *   - crates/foreplay-persona/src/secondary_motion/solver.rs     (spring tier)
 *   - crates/foreplay-persona/src/secondary_motion/tetrahedral.rs + elastic.rs
 *
 * Two bodies are available: the canonical 0.12 x 0.18 x 0.18 m calibration
 * cage, and the authored MC Tina breast / glute close-up cages.  Every number
 * in the readouts is measured from those kernels in this tab.
 * This page is NOT the recorded native replay; see tissue-project-review.html.
 */

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import {
  RATE,
  DT,
  DEPTH,
  HALF,
  REST_PLATE_X,
  PLATE_SPAN,
  MAX_HISTORY,
  LEVELS,
  MOTIONS,
  MATCHED_DRIVER,
  cageFor,
  uniqueEdges,
  signedVolume,
} from "./cages.js";
import {
  THIGH_SITE_DEFAULTS,
  buildThighField as buildThighFieldGeometry,
} from "./thigh-sites.js";

// ----------------------------------------------------------- wasm engine ----

let wasmModulePromise = null;

async function loadWasmModule() {
  if (!wasmModulePromise) {
    wasmModulePromise = (async () => {
      const response = await fetch(new URL("./tissue-lab.wasm", import.meta.url));
      if (!response.ok) throw new Error(`The WebAssembly kernel could not load (HTTP ${response.status}).`);
      return WebAssembly.compile(await response.arrayBuffer());
    })();
  }
  return wasmModulePromise;
}

async function newEngine() {
  const instance = await WebAssembly.instantiate(await loadWasmModule(), {});
  return new Engine(instance.exports);
}

class Engine {
  constructor(exports) {
    this.x = exports;
  }

  error() {
    const length = this.x.lab_error_len();
    if (!length) return "unknown WebAssembly error";
    return new TextDecoder().decode(
      new Uint8Array(this.x.memory.buffer, this.x.lab_error_ptr(), length),
    );
  }

  reserve(bytes) {
    return this.x.lab_reserve(bytes);
  }

  loadCage(cage) {
    const pointBytes = cage.points.byteLength;
    const tetBytes = cage.tets.byteLength;
    const pinBytes = cage.pins.byteLength;
    const base = this.reserve(pointBytes + tetBytes + pinBytes);
    const memory = new Uint8Array(this.x.memory.buffer);
    memory.set(new Uint8Array(cage.points.buffer), base);
    memory.set(new Uint8Array(cage.tets.buffer), base + pointBytes);
    memory.set(new Uint8Array(cage.pins.buffer), base + pointBytes + tetBytes);
    const status = this.x.tet_load(
      cage.pointCount,
      cage.tetCount,
      cage.pins.length,
      base,
      base + pointBytes,
      base + pointBytes + tetBytes,
    );
    if (status !== 0) throw new Error(`tet_load: ${this.error()}`);
  }

  createTetra(settings) {
    // Whole-cage volume pressure and Maxwell viscoelasticity are Tina-only
    // material settings. The canonical Block benchmark always runs the exact
    // default material (`pressure = 0`, no viscoelastic history).
    const tina = settings.body !== "block";
    return this.x.tet_create_ex(
      settings.substeps,
      settings.iterations,
      settings.shear,
      settings.bulk,
      settings.damping,
      settings.density,
      settings.maxDispMm / 1000,
      settings.elastic ? 1 : 0,
      4e-3,
      5e-13,
      1e-8,
      tina ? settings.volumePressure : 0,
      tina && settings.viscoelastic ? 0.35 : 0,
      tina && settings.viscoelastic ? 1.5 : 0,
    );
  }

  /**
   * One fixed 120 Hz tetrahedral step. `sphere` is the optional lab pinch
   * finger: {x, y, z, radius, active}. The wasm side keeps points outside the
   * sphere; null means no sphere contact.
   */
  tetStep(dt, anchorY, anchorZ, plateX, previousPlateX, plateActive, sphere = null) {
    return this.x.tet_step(
      dt,
      anchorY,
      anchorZ,
      plateX,
      previousPlateX,
      plateActive,
      sphere?.x ?? 0,
      sphere?.y ?? 0,
      sphere?.z ?? 0,
      sphere?.radius ?? 0,
      sphere?.active ? 1 : 0,
    );
  }

  /**
   * Lab-only localized velocity impulse: add `(ax, ay, az) * weights[i]` m/s to
   * each particle before the next step. The solver's own inertia and damping
   * consume it; the rest shape, targets and contacts are untouched.
   */
  tetImpulse(ax, ay, az, weightsPointer) {
    return this.x.tet_impulse(ax, ay, az, weightsPointer);
  }

  /** Per-point target array (f32 pointer) for the localized Tina drivers. */
  tetStepTargets(dt, targetsPointer, plateX, previousPlateX, plateActive, sphere = null) {
    return this.x.tet_step_targets(
      dt,
      targetsPointer,
      plateX,
      previousPlateX,
      plateActive,
      sphere?.x ?? 0,
      sphere?.y ?? 0,
      sphere?.z ?? 0,
      sphere?.radius ?? 0,
      sphere?.active ? 1 : 0,
    );
  }

  /**
   * Local-frame half-space contact planes for the Tina whole-organ drivers.
   * Each plane is { point: [x, y, z], normal: [x, y, z] }; tissue is kept on
   * the negative side (dot(p - point, normal) <= 0). Pass [] to clear. The
   * block path never calls this, so its x-plane contact math is untouched.
   */
  tetSetPlanes(planes) {
    if (!planes.length) return this.x.tet_set_planes(0, 0);
    const base = this.reserve(planes.length * 24);
    const values = new Float32Array(this.x.memory.buffer, base, planes.length * 6);
    for (let i = 0; i < planes.length; i += 1) {
      values.set(planes[i].point, i * 6);
      values.set(planes[i].normal, i * 6 + 3);
    }
    return this.x.tet_set_planes(base, planes.length);
  }
}

// ------------------------------------------------------------- lab tables ----

const SLIDERS = {
  amplitude: { label: "Motion level", min: 0, max: 80, step: 1, digits: 0, unit: "mm", group: "motion", value: 30 },
  frequency: { label: "Rate", min: 0.4, max: 4, step: 0.05, digits: 2, unit: "Hz", group: "motion", value: 1.5 },
  pinchDepth: { label: "Pinch depth", min: 1, max: 30, step: 1, digits: 0, unit: "mm", group: "pinch", value: 12 },
  pinchRadius: { label: "Pinch radius", min: 5, max: 40, step: 1, digits: 0, unit: "mm", group: "pinch", value: 20 },
  contactDepth: { label: "Contact depth", min: 2, max: 24, step: 1, digits: 0, unit: "mm", group: "contact", value: 12 },
  substeps: { label: "Substeps", min: 1, max: 8, step: 1, digits: 0, unit: "×", group: "tetra", value: 1 },
  iterations: { label: "Iterations", min: 1, max: 24, step: 1, digits: 0, unit: "×", group: "tetra", value: 4 },
  shear: { label: "Shear", min: 100, max: 4000, step: 50, digits: 0, unit: "Pa", group: "tetra", value: 1000 },
  bulk: { label: "Bulk", min: 10000, max: 500000, step: 5000, digits: 0, unit: "Pa", group: "tetra", value: 100000 },
  damping: { label: "Damping", min: 0, max: 60, step: 1, digits: 0, unit: "/s", group: "tetra", value: 24 },
  maxDispMm: { label: "Max displacement", min: 5, max: 120, step: 5, digits: 0, unit: "mm", group: "tetra", value: 45 },
  volumePressure: { label: "Volume pressure (Tina)", min: 0, max: 400000, step: 10000, digits: 0, unit: "Pa", group: "tetra", value: 400000 },
  sag: { label: "Sag → frequency (Tina)", min: 0, max: 300, step: 5, digits: 0, unit: "mm", group: "tetra", value: 0 },
  gravity: { label: "Gravity (Tina)", min: 0, max: 20, step: 0.5, digits: 2, unit: "m/s²", group: "tetra", value: 0.25 },
  springHz: { label: "Frequency", min: 0.5, max: 12, step: 0.1, digits: 1, unit: "Hz", group: "spring", value: 5 },
  springDamping: { label: "Damping ratio", min: 0.05, max: 1.5, step: 0.05, digits: 2, unit: "ζ", group: "spring", value: 0.45 },
  springMaxMm: { label: "Max offset", min: 1, max: 80, step: 1, digits: 0, unit: "mm", group: "spring", value: 30 },
};

const STAT_ROWS = [
  ["ms", "Solve p95"],
  ["lag", "Max lag"],
  ["volume", "Vol. drift"],
  ["worstTet", "Worst tet"],
  ["penetration", "Penetration"],
  ["rollbacks", "Rollbacks"],
  ["time", "Sim time"],
  ["fps", "Render"],
];

const BODIES = [
  { id: "block", label: "Block", note: "0.12 × 0.18 × 0.18 m canonical benchmark cage." },
  {
    id: "breasts",
    label: "Tina · breasts",
    note: "MC Tina authored close-up cages — 2 × 100 tets, 68 points each. Bounce/sway move only the free cage points.",
  },
  {
    id: "glutes",
    label: "Tina · glutes",
    note: "MC Tina authored close-up cages — 2 × 26 tets, 23 points each. Bounce/sway move only the free cage points.",
  },
  {
    id: "thighs",
    label: "Tina · thighs",
    note: "Field-only upper-thigh sleeves: two geodesic skin sites, no tetra cage. Bounce/Run drive a damped vertical jiggle; total field-only.",
  },
];

const BODY_FRAMES = {
  block: { target: [0.042, 0, 0], radius: 0.185, direction: [0.70, 0.30, 0.66] },
  breasts: { target: [0, 1.228, 0.06], radius: 0.18, direction: [0.45, 0.16, 0.88] },
  glutes: { target: [0, 0.876, -0.085], radius: 0.175, direction: [0.45, 0.16, -0.88] },
  thighs: { target: [0, 0.69, 0.015], radius: 0.27, direction: [0.36, 0.12, 0.92] },
};

const TINA_MOTIONS = new Set(["bounce", "sway", "pinch", "press", "grip", "run", "swing"]);
const BLOCK_MOTIONS = new Set(["bounce", "sway", "squeeze", "matched", "pinch"]);
const THIGH_MOTIONS = new Set(["bounce", "run"]);

function allowedMotionsFor(body) {
  if (body === "thighs") return THIGH_MOTIONS;
  if (body === "block") return BLOCK_MOTIONS;
  return TINA_MOTIONS;
}

// Thigh mode acceleration (m/s²) at Motion level 30 for a 1.8 Hz drive.  The
// mode oscillator runs at the slider rate (site.frequencyHz = settings.frequency);
// thighDriveAt scales by (f/1.8)^2, so the resonant amplitude stays near 10.7 mm
// when the shared Run action switches the step cadence to 2.8 Hz.
const THIGH_DRIVE_ACCEL = 0.6;
const THIGH_REFERENCE_HZ = 1.8;

const DEFAULTS = {
  body: "block",
  solver: "tetra",
  level: 2,
  elastic: true,
  viscoelastic: false,
  ragdoll: true,
  motion: "bounce",
  plate: true,
  wire: false,
  clothes: false,
  density: 1000,
  ...Object.fromEntries(Object.entries(SLIDERS).map(([key, spec]) => [key, spec.value])),
};

// Tina default feel: softer shear and lower damping than the Block benchmark so
// the cage keeps swinging after the drive (a JigglePhysics-like underdamped
// ring).  The canonical Block benchmark stays on its exact 1000 Pa / 100 kPa /
// 24 s^-1 values, restored whenever Block is selected.  The drive acceleration
// is also scaled down (10 -> 10/3 m/s^2 at Motion level 30) so this soft
// underdamped default peaks near 30 mm instead of hitting the 45 mm cap.
const TINA_FEEL = { shear: 300, bulk: 100000, damping: 6 };
// Glutes are heavier fat: slightly softer and lower damping for a weightier,
// longer follow-through (and a little more gain than the breast).
const TINA_FEEL_GLUTES = { shear: 260, bulk: 100000, damping: 4 };
const TINA_DRIVE_SCALE = 1 / 3;
const BLOCK_FEEL = { shear: 1000, bulk: 100000, damping: 24 };

// ---------------------------------------------------------------- helpers ----

function cageRestVolume(cage) {
  if (cage.restVolume != null) return cage.restVolume;
  let volume = 0;
  const tet = [0, 0, 0, 0];
  for (let base = 0; base < cage.tets.length; base += 4) {
    for (let i = 0; i < 4; i++) tet[i] = cage.tets[base + i];
    volume += signedVolume(cage.points, tet);
  }
  cage.restVolume = volume;
  return volume;
}

function makeTinaCage(region) {
  const points = Float32Array.from(region.points);
  const tets = Uint32Array.from(region.tetrahedra);
  const pins = Uint32Array.from(region.pins);
  const triangles = Uint32Array.from(region.triangles);
  const edges = uniqueEdges(tets);
  return {
    id: region.id,
    points,
    tets,
    pins,
    triangles,
    edges,
    weights: null,
    pointCount: points.length / 3,
    tetCount: tets.length / 4,
    restVolume: region.rest_volume,
    pinchPoint: region.pinch_point,
    pinchOutward: region.pinch_outward,
  };
}

/**
 * Falloff for the localized Tina drivers. Pinned boundary points get 0; a free
 * surface point gets smoothstep(distance-to-nearest-pin / max) so the centre of
 * the patch travels most and the rim stays attached to the body.
 */
function tinaLocalWeights(cage) {
  const n = cage.pointCount;
  const pinned = new Uint8Array(n);
  for (const index of cage.pins) pinned[index] = 1;
  const weights = new Float32Array(n);
  let max = 0;
  for (let i = 0; i < n; i++) {
    if (pinned[i]) continue;
    let best = Infinity;
    for (const p of cage.pins) {
      best = Math.min(
        best,
        Math.hypot(
          cage.points[i * 3] - cage.points[p * 3],
          cage.points[i * 3 + 1] - cage.points[p * 3 + 1],
          cage.points[i * 3 + 2] - cage.points[p * 3 + 2],
        ),
      );
    }
    weights[i] = best;
    max = Math.max(max, best);
  }
  for (let i = 0; i < n; i++) {
    if (pinned[i]) continue;
    const t = weights[i] / max;
    weights[i] = t * t * (3 - 2 * t);
  }
  return { weights, half: max * 0.5 };
}

/**
 * Whole-organ contact frame for a Tina cage.
 *
 * The press axis runs from the centroid of the pinned attachment rim to the
 * centroid of the free surface (the organ's outward axis — not the skin normal
 * at one vertex). e1/e2 span the plane perpendicular to it: e1 is the lateral
 * squeeze axis of the Grip driver, e2 the other silhouette direction. All the
 * extents come from the free (movable) vertices, so the plate starts and ends
 * on the surface the lab can actually move.
 */
function tinaContactFrame(cage) {
  const n = cage.pointCount;
  const pinned = new Uint8Array(n);
  for (const index of cage.pins) pinned[index] = 1;
  const pinCentroid = [0, 0, 0];
  const freeCentroid = [0, 0, 0];
  let pinCount = 0;
  let freeCount = 0;
  for (let i = 0; i < n; i += 1) {
    const target = pinned[i] ? pinCentroid : freeCentroid;
    if (pinned[i]) pinCount += 1; else freeCount += 1;
    target[0] += cage.points[i * 3];
    target[1] += cage.points[i * 3 + 1];
    target[2] += cage.points[i * 3 + 2];
  }
  for (let k = 0; k < 3; k += 1) {
    pinCentroid[k] /= pinCount;
    freeCentroid[k] /= freeCount;
  }
  let ax = freeCentroid[0] - pinCentroid[0];
  let ay = freeCentroid[1] - pinCentroid[1];
  let az = freeCentroid[2] - pinCentroid[2];
  const length = Math.hypot(ax, ay, az) || 1;
  ax /= length; ay /= length; az /= length;
  // e1 = normalize(axis x up), e2 = axis x e1 -> (e1, e2, axis) right-handed.
  const up = Math.abs(ay) > 0.9 ? [1, 0, 0] : [0, 1, 0];
  let e1 = [ay * up[2] - az * up[1], az * up[0] - ax * up[2], ax * up[1] - ay * up[0]];
  const e1Length = Math.hypot(...e1) || 1;
  e1 = e1.map((value) => value / e1Length);
  const e2 = [ay * e1[2] - az * e1[1], az * e1[0] - ax * e1[2], ax * e1[1] - ay * e1[0]];
  const axis = [ax, ay, az];
  let axisFront = -Infinity;
  let e1High = -Infinity;
  let e1Low = Infinity;
  let e1Min = Infinity;
  let e1Max = -Infinity;
  let e2Min = Infinity;
  let e2Max = -Infinity;
  let axisMin = Infinity;
  let axisMax = -Infinity;
  for (let i = 0; i < n; i += 1) {
    if (pinned[i]) continue;
    const px = cage.points[i * 3];
    const py = cage.points[i * 3 + 1];
    const pz = cage.points[i * 3 + 2];
    const sa = px * ax + py * ay + pz * az;
    const s1 = (px - freeCentroid[0]) * e1[0] + (py - freeCentroid[1]) * e1[1] + (pz - freeCentroid[2]) * e1[2];
    const s2 = px * e2[0] + py * e2[1] + pz * e2[2];
    axisFront = Math.max(axisFront, sa);
    axisMin = Math.min(axisMin, sa);
    axisMax = Math.max(axisMax, sa);
    e1High = Math.max(e1High, s1);
    e1Low = Math.min(e1Low, s1);
    e1Min = Math.min(e1Min, s1);
    e1Max = Math.max(e1Max, s1);
    e2Min = Math.min(e2Min, s2);
    e2Max = Math.max(e2Max, s2);
  }
  return {
    axis, e1, e2, pinned,
    pinCentroid, freeCentroid, axisFront,
    e1High, e1Low,
    e1Extent: e1Max - e1Min, e2Extent: e2Max - e2Min, axisExtent: axisMax - axisMin,
  };
}

// ------------------------------------------------------- whole-organ skin ----

/**
 * The authored close-up cages bind only a front cup of the body skin (104
 * triangles, ~26.5 cm²).  To move the whole breast / glute, the lab derives a
 * whole-organ surface-deform binding from the same cage:
 *
 *   - geodesic mask: body-skin vertices within 120 mm (measured along the skin)
 *     of the region's nipple vertex, with a soft medial limit at the midline
 *     (x = 0, 25 mm window) so upper chest / sternum skin follows the breast;
 *   - weights: inverse-square distance to the free cage points, times a
 *     smoothstep geodesic fade and a medial fade to zero at the mask edge,
 *     then a few Laplacian passes
 *     over the mask mesh so the field is smooth;
 *   - every refresh the weighted free-point displacements move those body-mesh
 *     vertices.  The old 104-tri overlay is hidden (the cage wireframe stays)
 *     so there is no double surface and the real body skin is what deforms.
 */
const WHOLE_SKIN = {
  // 85 mm geodesic from the nipple vertex covers the upper pole (rest y up to
  // ~1.299) as well as the lower pole.  The medial gate stops the mask at the
  // sternum/cleft (x = 13 mm on the region's own side) with its own smoothstep
  // fade so the gated boundary also has zero weight (no seam).
  geodesicRadius: 0.120,
  fadeStart: 0.050,
  gluteFadeStart: 0.060,
  smoothPasses: 4,
  medialGate: 0.0,
  medialWindow: 0.025,
};

function heapPush(heap, item) {
  heap.push(item);
  let index = heap.length - 1;
  while (index > 0) {
    const parent = (index - 1) >> 1;
    if (heap[parent][0] <= heap[index][0]) break;
    [heap[parent], heap[index]] = [heap[index], heap[parent]];
    index = parent;
  }
}

function heapPop(heap) {
  const top = heap[0];
  const last = heap.pop();
  if (heap.length) {
    heap[0] = last;
    let index = 0;
    for (;;) {
      const left = index * 2 + 1;
      const right = left + 1;
      let smallest = index;
      if (left < heap.length && heap[left][0] < heap[smallest][0]) smallest = left;
      if (right < heap.length && heap[right][0] < heap[smallest][0]) smallest = right;
      if (smallest === index) break;
      [heap[index], heap[smallest]] = [heap[smallest], heap[index]];
      index = smallest;
    }
  }
  return top;
}

function bodyVertexAdjacency(bodyIndices, pointCount) {
  const adjacency = Array.from({ length: pointCount }, () => []);
  for (let t = 0; t < bodyIndices.length; t += 3) {
    const a = bodyIndices[t];
    const b = bodyIndices[t + 1];
    const c = bodyIndices[t + 2];
    adjacency[a].push(b, c);
    adjacency[b].push(a, c);
    adjacency[c].push(a, b);
  }
  return adjacency;
}

function bodyGeodesicDistances(adjacency, positions, start) {
  const count = adjacency.length;
  const distance = new Float64Array(count).fill(Infinity);
  const heap = [];
  distance[start] = 0;
  heapPush(heap, [0, start]);
  while (heap.length) {
    const [current, vertex] = heapPop(heap);
    if (current > distance[vertex]) continue;
    for (const neighbor of adjacency[vertex]) {
      const length = Math.hypot(
        positions[neighbor * 3] - positions[vertex * 3],
        positions[neighbor * 3 + 1] - positions[vertex * 3 + 1],
        positions[neighbor * 3 + 2] - positions[vertex * 3 + 2],
      );
      const candidate = current + length;
      if (candidate < distance[neighbor]) {
        distance[neighbor] = candidate;
        heapPush(heap, [candidate, neighbor]);
      }
    }
  }
  return distance;
}

function bodyTriangleArea(positions, a, b, c) {
  const ux = positions[b * 3] - positions[a * 3];
  const uy = positions[b * 3 + 1] - positions[a * 3 + 1];
  const uz = positions[b * 3 + 2] - positions[a * 3 + 2];
  const vx = positions[c * 3] - positions[a * 3];
  const vy = positions[c * 3 + 1] - positions[a * 3 + 1];
  const vz = positions[c * 3 + 2] - positions[a * 3 + 2];
  return 0.5 * Math.hypot(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx);
}

// ---------------------------------------------------------------- the lab ----

const mounted = new WeakSet();

export function mountTissueLab(root = document.querySelector("[data-persona-tissue-lab]")) {
  if (!root) return Promise.resolve();
  if (mounted.has(root)) return Promise.resolve();
  mounted.add(root);
  const lab = new TissueLab(root);
  root.__tissueLab = lab;
  globalThis.__foreplayTissueLab = lab;
  return lab.boot();
}

function autoMount() {
  for (const element of document.querySelectorAll("[data-persona-tissue-lab]")) {
    mountTissueLab(element);
  }
}

class TissueLab {
  constructor(root) {
    this.root = root;
    this.settings = { ...DEFAULTS };
    this.anchorMotion = null;
    this.blockEngine = null;
    this.parts = [];
    this.tinaData = null;
    this.tinaPromise = null;
    this.tinaEngines = {};
    this.tinaCages = {};
    this.tinaGroup = null;
    this.tinaAnchor = null;
    this.tinaClothes = null;
    this.wholeSkin = null;
    this.thighField = null;
    this.thighDescriptors = [];
    this.state = {
      ready: false,
      tick: 0,
      playing: true,
      lastPlateX: REST_PLATE_X,
      anchor: { anchorY: 0, anchorZ: 0 },
      history: [],
      msHistory: [],
      lastStatus: 0,
      rollbacks: 0,
      fps: 0,
      frames: 0,
      fpsTime: 0,
      lastStats: 0,
      colliders: new Map(),
      contactPlanes: new Map(),
      thighTime: 0,
    };
    this.statEls = {};
    this.sliderEls = {};
    this.groupEls = {};
    this.disposed = false;
  }

  async boot() {
    this.buildDom();
    this.bindControls();
    this.showMessage("Loading the production Persona kernels…");
    try {
      this.blockEngine = await newEngine();
      this.buildStage();
      this.buildParts();
      this.syncBodyVisibility();
      this.resetSimulation();
      this.state.ready = !this.state.failed;
      if (this.state.ready) this.showMessage("");
      this.state.fpsTime = performance.now();
      this.frame = this.frame.bind(this);
      this.request = requestAnimationFrame(this.frame);
      this.handleResize();
      // Warm the Tina bundle in the background so the body switch is quick.
      this.ensureTina().catch((error) => console.warn("Tina body preload failed", error));
    } catch (error) {
      console.error(error);
      this.showMessage(`The live lab could not start: ${error.message}`);
    }
  }

  level() {
    return LEVELS[this.settings.level];
  }

  cageForLevel() {
    return cageFor(this.level().cage);
  }

  // ------------------------------------------------------------- DOM shell --

  buildDom() {
    this.root.innerHTML = `
      <div class="tlab">
        <div class="tlab-main">
          <div class="tlab-stage">
            <div class="tlab-view" data-view></div>
            <div class="tlab-stage-top">
              <span class="tlab-live"><i></i>LIVE · production kernels in WebAssembly</span>
              <a class="tlab-link" href="tissue-project-review.html#interactive-replay" data-review-link>Recorded replays ↗</a>
            </div>
            <p class="tlab-message" data-message role="status" aria-live="polite"></p>
            <p class="tlab-hint">drag to orbit · scroll to zoom</p>
          </div>
          <div class="tlab-transport">
            <button class="tlab-button tlab-primary" type="button" data-action="toggle">Pause</button>
            <button class="tlab-button" type="button" data-action="reset">Reset</button>
            <span class="tlab-summary" data-summary></span>
          </div>
          <div class="tlab-chart-wrap">
            <div class="tlab-chart-head"><span>Max lag trace · last 4 s</span><span data-trace-value>0.0 mm</span></div>
            <canvas class="tlab-chart" data-trace aria-label="Maximum tissue lag over the last four seconds"></canvas>
          </div>
          <dl class="tlab-stats" data-stats></dl>
        </div>
        <aside class="tlab-panel" aria-label="Jiggle lab controls">
          <section class="tlab-section">
            <h2>Body</h2>
            <div class="tlab-seg tlab-seg-body" data-body role="group" aria-label="Body model"></div>
            <p class="tlab-body-note" data-body-note></p>
          </section>
          <section class="tlab-section">
            <h2>Motion</h2>
            <div class="tlab-seg tlab-seg-motion" data-motion role="group" aria-label="Motion driver"></div>
            <div data-group="motion"></div>
            <div data-group="pinch"></div>
            <div data-group="contact"></div>
          </section>
          <section class="tlab-section">
            <h2>Solver</h2>
            <div class="tlab-seg" data-solver role="group" aria-label="Solver tier"></div>
            <div class="tlab-levels" data-levels role="group" aria-label="Cage level"></div>
            <div data-group="tetra"></div>
            <div data-group="spring"></div>
          </section>
          <section class="tlab-section">
            <h2>Display</h2>
            <label class="tlab-check" data-plate-row><input type="checkbox" data-toggle="plate" checked> Garment panel + contact</label>
            <label class="tlab-check" data-clothes-row><input type="checkbox" data-toggle="clothes"> Tina clothing (static)</label>
            <label class="tlab-check"><input type="checkbox" data-toggle="wire"> Tetrahedral mesh</label>
            <label class="tlab-check" data-ragdoll-row><input type="checkbox" data-toggle="ragdoll" checked> Ragdoll depth field (Tina Bounce/Sway)</label>
          </section>
        </aside>
      </div>`;

    this.dom = {
      view: this.root.querySelector("[data-view]"),
      message: this.root.querySelector("[data-message]"),
      summary: this.root.querySelector("[data-summary]"),
      trace: this.root.querySelector("[data-trace]"),
      traceValue: this.root.querySelector("[data-trace-value]"),
      stats: this.root.querySelector("[data-stats]"),
      motion: this.root.querySelector("[data-motion]"),
      solver: this.root.querySelector("[data-solver]"),
      levels: this.root.querySelector("[data-levels]"),
      body: this.root.querySelector("[data-body]"),
      bodyNote: this.root.querySelector("[data-body-note]"),
      plateRow: this.root.querySelector("[data-plate-row]"),
      clothesRow: this.root.querySelector("[data-clothes-row]"),
    };

    for (const [key, label] of STAT_ROWS) {
      const wrapper = document.createElement("div");
      wrapper.className = "tlab-stat";
      const dt = document.createElement("dt");
      dt.textContent = label;
      const dd = document.createElement("dd");
      dd.textContent = "—";
      dd.dataset.stat = key;
      wrapper.append(dt, dd);
      this.dom.stats.append(wrapper);
      this.statEls[key] = dd;
    }

    for (const group of ["motion", "pinch", "contact", "tetra", "spring"]) {
      this.groupEls[group] = this.root.querySelector(`[data-group="${group}"]`);
    }

    for (const body of BODIES) {
      const button = document.createElement("button");
      button.type = "button";
      button.dataset.body = body.id;
      button.textContent = body.label;
      this.dom.body.append(button);
    }
    for (const motion of MOTIONS) {
      const button = document.createElement("button");
      button.type = "button";
      button.dataset.motion = motion.id;
      button.textContent = motion.label;
      this.dom.motion.append(button);
    }
    for (const [id, label] of [
      ["tetra", "Tetrahedral"],
      ["spring", "Spring"],
    ]) {
      const button = document.createElement("button");
      button.type = "button";
      button.dataset.solver = id;
      button.textContent = label;
      this.dom.solver.append(button);
    }
    for (let index = 0; index < LEVELS.length; index++) {
      const level = LEVELS[index];
      const button = document.createElement("button");
      button.type = "button";
      button.dataset.level = String(index);
      button.innerHTML = `<b>${level.name.replace("Level ", "")}</b><span>${level.detail}</span>`;
      this.dom.levels.append(button);
    }

    for (const [key, spec] of Object.entries(SLIDERS)) {
      const label = document.createElement("label");
      label.className = "tlab-slider";
      const head = document.createElement("span");
      head.className = "tlab-slider-head";
      const name = document.createElement("span");
      name.textContent = spec.label;
      const output = document.createElement("output");
      output.dataset.out = key;
      head.append(name, output);
      const input = document.createElement("input");
      input.type = "range";
      input.dataset.set = key;
      input.min = String(spec.min);
      input.max = String(spec.max);
      input.step = String(spec.step);
      input.value = String(spec.value);
      input.setAttribute("aria-label", spec.label);
      label.append(head, input);
      this.groupEls[spec.group].append(label);
      this.sliderEls[key] = { input, output, spec };
    }
    const xpbd = document.createElement("label");
    xpbd.className = "tlab-check";
    const xpbdInput = document.createElement("input");
    xpbdInput.type = "checkbox";
    xpbdInput.dataset.toggle = "xpbd";
    xpbd.append(xpbdInput, document.createTextNode(" Legacy XPBD (not implicit)"));
    this.groupEls.tetra.append(xpbd);
    const visco = document.createElement("label");
    visco.className = "tlab-check";
    visco.dataset.row = "viscoelastic";
    const viscoInput = document.createElement("input");
    viscoInput.type = "checkbox";
    viscoInput.dataset.toggle = "viscoelastic";
    visco.append(viscoInput, document.createTextNode(" Maxwell viscoelastic (k∞ 0.35 · τ 1.5 s)"));
    this.groupEls.tetra.append(visco);
    this.syncUi();
  }

  formatSlider(key) {
    const { spec } = this.sliderEls[key];
    if (key === "amplitude" && this.settings.body !== "block") {
      // Tina's Motion level is a 0..30 drive level, not millimetres of travel.
      return `${Number(this.settings[key]).toFixed(0)} / 30`;
    }
    if (key === "sag") {
      const mm = Number(this.settings.sag);
      if (!(mm > 0)) return "off";
      const hz = Math.sqrt(9.80665 / (mm / 1000)) / (2 * Math.PI);
      return `${mm.toFixed(0)} mm → ${Math.min(30, Math.max(0.1, hz)).toFixed(2)} Hz`;
    }
    return `${Number(this.settings[key]).toFixed(spec.digits)} ${spec.unit}`.trim();
  }

  syncUi() {
    const settings = this.settings;
    const block = settings.body === "block";
    const fieldOnly = settings.body === "thighs";
    for (const key of Object.keys(this.sliderEls)) {
      const { input, output } = this.sliderEls[key];
      if (key === "amplitude") input.max = block ? "80" : "30";
      input.value = String(settings[key]);
      output.textContent = this.formatSlider(key);
    }
    for (const button of this.dom.body.querySelectorAll("button")) {
      button.setAttribute("aria-pressed", String(button.dataset.body === settings.body));
    }
    const allowedMotions = allowedMotionsFor(settings.body);
    for (const button of this.dom.motion.querySelectorAll("button")) {
      button.setAttribute("aria-pressed", String(button.dataset.motion === settings.motion));
      button.hidden = !allowedMotions.has(button.dataset.motion);
    }
    for (const button of this.dom.solver.querySelectorAll("button")) {
      button.setAttribute("aria-pressed", String(button.dataset.solver === settings.solver));
      if (button.dataset.solver === "spring") button.disabled = !block;
    }
    for (const button of this.dom.levels.querySelectorAll("button")) {
      button.setAttribute("aria-pressed", String(Number(button.dataset.level) === settings.level));
    }
    this.dom.levels.hidden = !block;
    this.dom.solver.closest(".tlab-section").hidden = fieldOnly;
    this.groupEls.tetra.hidden = settings.solver !== "tetra";
    this.groupEls.spring.hidden = settings.solver !== "spring";
    this.groupEls.motion.hidden = settings.motion === "matched";
    this.groupEls.pinch.hidden = settings.motion !== "pinch";
    this.groupEls.contact.hidden = settings.motion !== "press" && settings.motion !== "grip";
    for (const key of ["amplitude", "frequency"]) {
      this.sliderEls[key].input.disabled = settings.motion === "matched";
    }
    this.sliderEls.amplitude.input.closest(".tlab-slider").hidden =
      settings.motion === "matched" || settings.motion === "squeeze" || settings.motion === "pinch"
      || settings.motion === "press" || settings.motion === "grip";
    this.dom.plateRow.hidden = !block;
    this.dom.clothesRow.hidden = block;
    this.root.querySelector('[data-toggle="plate"]').checked = settings.plate;
    this.root.querySelector('[data-toggle="wire"]').checked = settings.wire;
    this.root.querySelector('[data-toggle="clothes"]').checked = settings.clothes;
    this.root.querySelector('[data-toggle="xpbd"]').checked = !settings.elastic;
    this.root.querySelector('[data-toggle="viscoelastic"]').checked = settings.viscoelastic;
    this.root.querySelector('[data-toggle="ragdoll"]').checked = settings.ragdoll;
    this.root.querySelector('[data-toggle="ragdoll"]').closest(".tlab-check").hidden = block || fieldOnly;
    // Volume pressure + viscoelasticity are Tina materials; Block keeps its
    // canonical default material so verify_wasm's exact numbers do not move.
    this.sliderEls.volumePressure.input.closest(".tlab-slider").hidden = block || !settings.elastic;
    this.sliderEls.sag.input.closest(".tlab-slider").hidden = block || !settings.elastic;
    this.sliderEls.gravity.input.closest(".tlab-slider").hidden = block || !settings.elastic;
    this.root.querySelector('[data-toggle="viscoelastic"]').closest(".tlab-check").hidden =
      block || !settings.elastic;
    if (!block && !fieldOnly && settings.sag > 0) this.sliderEls.frequency.input.disabled = true;
    this.dom.bodyNote.textContent = BODIES.find((body) => body.id === settings.body)?.note ?? "";
    this.updateSummary();
  }

  updateSummary() {
    const settings = this.settings;
    let text;
    if (settings.body === "block") {
      if (settings.solver === "tetra") {
        const level = this.level();
        text = `Tetrahedral · ${settings.elastic ? "implicit Neo-Hookean" : "legacy XPBD"} · ${this.parts[0]?.cage.tetCount.toLocaleString("en-US") ?? level.detail} tets · ${settings.substeps}×${settings.iterations}`;
      } else {
        text = `Spring · ${Number(settings.springHz).toFixed(1)} Hz · ζ ${Number(settings.springDamping).toFixed(2)}`;
      }
    } else if (settings.body === "thighs") {
      const descriptors = this.thighField?.descriptors ?? [];
      const verts = descriptors.reduce((sum, d) => sum + d.maskVertexCount, 0);
      const area = descriptors.reduce((sum, d) => sum + d.maskAreaCm2, 0);
      const damping = descriptors.length ? descriptors[0].damping : 0;
      text = `Tina · thighs · field-only ${descriptors.length} sites · ${verts} skin verts · ${area.toFixed(0)} cm² · ${Number(settings.frequency).toFixed(2)} Hz · ζ ${Number(damping).toFixed(2)}`;
    } else {
      const tets = this.parts.reduce((total, part) => total + part.cage.tetCount, 0);
      const label = settings.body === "breasts" ? "Tina · breasts" : "Tina · glutes";
      text = `${label} · Tetrahedral · ${settings.elastic ? "implicit Neo-Hookean" : "legacy XPBD"} · ${tets} tets · ${settings.substeps}×${settings.iterations}`;
      if (settings.elastic && settings.volumePressure > 0) {
        text += ` · ${Math.round(settings.volumePressure / 1000)} kPa volume pressure`;
      }
      if (settings.elastic && settings.sag > 0) {
        text += ` · sag ${Math.round(settings.sag)} mm → ${this.tinaHz().toFixed(2)} Hz`;
      }
      if (settings.elastic && settings.viscoelastic) text += " · Maxwell viscoelastic";
    }
    const motion = MOTIONS.find((item) => item.id === settings.motion);
    this.dom.summary.textContent = `${text} · ${motion ? motion.label : settings.motion}`;
  }

  showMessage(text) {
    this.dom.message.textContent = text;
    this.dom.message.hidden = !text;
  }

  // -------------------------------------------------------------- controls --

  bindControls() {
    this.dom.body.addEventListener("click", (event) => {
      const button = event.target.closest("button[data-body]");
      if (button) this.selectBody(button.dataset.body);
    });
    this.dom.motion.addEventListener("click", (event) => {
      const button = event.target.closest("button[data-motion]");
      if (!button) return;
      if (["pinch", "press", "grip"].includes(button.dataset.motion) && this.settings.solver === "spring") {
        this.settings.solver = "tetra";
      }
      this.setSetting("motion", button.dataset.motion, true);
    });
    this.dom.solver.addEventListener("click", (event) => {
      const button = event.target.closest("button[data-solver]");
      if (!button || button.disabled) return;
      this.setSetting("solver", button.dataset.solver, true);
    });
    this.dom.levels.addEventListener("click", (event) => {
      const button = event.target.closest("button[data-level]");
      if (!button) return;
      this.setSetting("level", Number(button.dataset.level), true);
    });
    for (const [key, { input }] of Object.entries(this.sliderEls)) {
      input.addEventListener("input", () => {
        this.settings[key] = Number(input.value);
        this.sliderEls[key].output.textContent = this.formatSlider(key);
      });
      input.addEventListener("change", () => {
        this.settings[key] = Number(input.value);
        this.applyChange(true);
      });
    }
    this.root.querySelector('[data-toggle="plate"]').addEventListener("change", (event) => {
      this.settings.plate = event.target.checked;
      this.syncPlateVisibility();
    });
    this.root.querySelector('[data-toggle="wire"]').addEventListener("change", (event) => {
      this.settings.wire = event.target.checked;
      this.syncWireVisibility();
    });
    this.root.querySelector('[data-toggle="clothes"]').addEventListener("change", (event) => {
      this.settings.clothes = event.target.checked;
      this.syncClothesVisibility();
    });
    this.root.querySelector('[data-toggle="xpbd"]').addEventListener("change", (event) => {
      this.settings.elastic = !event.target.checked;
      this.syncUi();
      this.applyChange(true);
    });
    this.root.querySelector('[data-toggle="viscoelastic"]').addEventListener("change", (event) => {
      this.settings.viscoelastic = event.target.checked;
      this.syncUi();
      this.applyChange(true);
    });
    this.root.querySelector('[data-toggle="ragdoll"]').addEventListener("change", (event) => {
      this.settings.ragdoll = event.target.checked;
      this.syncUi();
      this.applyChange(true);
    });
    this.root.querySelector('[data-action="toggle"]').addEventListener("click", () => {
      this.state.playing = !this.state.playing;
      this.root.querySelector('[data-action="toggle"]').textContent = this.state.playing ? "Pause" : "Play";
    });
    this.root.querySelector('[data-action="reset"]').addEventListener("click", () => this.resetSimulation());
    this.resizeHandler = () => this.handleResize();
    window.addEventListener("resize", this.resizeHandler);
    if (typeof ResizeObserver !== "undefined") {
      this.resizeObserver = new ResizeObserver(() => this.handleResize());
      this.resizeObserver.observe(this.dom.view);
    }
  }

  async selectBody(body) {
    if (this.settings.body === body) return;
    if (body !== "block") {
      if (!this.tinaData) {
        this.showMessage("Loading the Tina body geometry…");
        try {
          await this.ensureTina();
        } catch (error) {
          console.error(error);
          this.showMessage(`The Tina body geometry could not load: ${error.message}`);
          return;
        }
      }
    }
    this.settings.body = body;
    if (body === "block" && (this.settings.motion === "press" || this.settings.motion === "grip")) {
      this.settings.motion = "bounce";
    }
    if (!allowedMotionsFor(body).has(this.settings.motion)) this.settings.motion = "bounce";
    if (body !== "block") {
      if (this.settings.solver === "spring") this.settings.solver = "tetra";
      // Tina's drive is calibrated at Motion level 30; the slider's 30..80
      // block range is meaningless for the localized velocity drive.
      this.settings.amplitude = Math.min(this.settings.amplitude, 30);
      // Tina default feel: softer, underdamped, keeps ringing after the drive.
      Object.assign(this.settings, body === "glutes" ? TINA_FEEL_GLUTES : TINA_FEEL);
      // The thigh field's authored default frequency (same Rate slider).
      if (body === "thighs") this.settings.frequency = THIGH_SITE_DEFAULTS.frequency;
    } else {
      // Block keeps the canonical benchmark material exactly.
      Object.assign(this.settings, BLOCK_FEEL);
    }
    this.state.playing = true;
    this.root.querySelector('[data-action="toggle"]').textContent = "Pause";
    this.buildParts();
    this.syncBodyVisibility();
    this.resetView();
    this.syncUi();
    this.resetSimulation();
    this.showMessage("");
  }

  setSetting(key, value, rebuild) {
    if (this.settings[key] === value) return;
    this.settings[key] = value;
    if (key === "motion" && value === "run" && this.settings.frequency < 2) {
      this.settings.frequency = 2.8;
    }
    if (key === "level") {
      const level = LEVELS[value];
      this.settings.substeps = level.substeps;
      this.settings.iterations = level.iterations;
      if (this.settings.body === "block") this.buildParts();
    }
    this.syncUi();
    if (rebuild) this.applyChange(true);
  }

  /** Re-create solver state after a parameter change. */
  applyChange(reset) {
    if (!this.state.ready) return;
    this.updateSummary();
    if (reset) this.resetSimulation();
  }

  // ---------------------------------------------------------------- Tina ----

  async ensureTina() {
    if (this.tinaData) return;
    if (!this.tinaPromise) this.tinaPromise = this.loadTina();
    await this.tinaPromise;
  }

  async loadTina() {
    const response = await fetch(new URL("./tissue-lab-tina.json.gz", import.meta.url));
    if (!response.ok) throw new Error(`Tina body bundle could not load (HTTP ${response.status}).`);
    if (typeof DecompressionStream === "undefined") {
      throw new Error("This browser cannot decompress the Tina body bundle (no DecompressionStream).");
    }
    const stream = response.body.pipeThrough(new DecompressionStream("gzip"));
    const data = await new Response(stream).json();
    const groups = { breasts: [], glutes: [] };
    for (const region of data.regions) groups[region.group].push(region);
    data.groups = groups;
    this.tinaData = data;
    this.buildTinaContext();
    for (const region of data.regions) {
      this.tinaCages[region.id] = makeTinaCage(region);
      this.tinaEngines[region.id] = await newEngine();
    }
    this.buildWholeSkin();
    this.buildThighField();
  }

  /**
   * Derive the whole-organ skin weights for all four Tina regions.  Runs once
   * when the Tina bundle loads (a 32k-vertex Dijkstra over the body mesh).
   */
  buildWholeSkin() {
    if (this.wholeSkin) return;
    const body = this.tinaData.meshes.body;
    const positions = Float32Array.from(body.positions);
    const indices = Uint32Array.from(body.indices);
    const count = positions.length / 3;
    const adjacency = bodyVertexAdjacency(indices, count);
    const regions = new Map();
    const inMask = new Uint8Array(count);
    let maxFree = 0;
    for (const region of this.tinaData.regions) {
      const points = Float32Array.from(region.points);
      const cageCount = points.length / 3;
      const pinned = new Set(region.pins);
      const free = [];
      for (let i = 0; i < cageCount; i += 1) if (!pinned.has(i)) free.push(i);
      const freeCount = free.length;
      maxFree = Math.max(maxFree, freeCount);
      const pinch = region.pinch_point;
      let start = 0;
      let best = Infinity;
      for (let i = 0; i < count; i += 1) {
        const d = Math.hypot(
          positions[i * 3] - pinch[0],
          positions[i * 3 + 1] - pinch[1],
          positions[i * 3 + 2] - pinch[2],
        );
        if (d < best) { best = d; start = i; }
      }
      const geodesic = bodyGeodesicDistances(adjacency, positions, start);
      // Left/right side: the left breast/glute has x > 0, the right x < 0.
      const side = pinch[0] >= 0 ? 1 : -1;
      const mask = [];
      for (let i = 0; i < count; i += 1) {
        if (geodesic[i] < WHOLE_SKIN.geodesicRadius
          && side * positions[i * 3] >= WHOLE_SKIN.medialGate) mask.push(i);
      }
      const local = new Map();
      mask.forEach((vertex, index) => local.set(vertex, index));
      let weights = new Float32Array(mask.length * freeCount);
      const fade = new Float32Array(mask.length);
      for (let m = 0; m < mask.length; m += 1) {
        const vertex = mask[m];
        let sum = 0;
        for (let j = 0; j < freeCount; j += 1) {
          const p = free[j] * 3;
          const d = Math.hypot(
            positions[vertex * 3] - points[p],
            positions[vertex * 3 + 1] - points[p + 1],
            positions[vertex * 3 + 2] - points[p + 2],
          );
          const w = 1 / (d * d + 1e-6);
          weights[m * freeCount + j] = w;
          sum += w;
        }
        for (let j = 0; j < freeCount; j += 1) weights[m * freeCount + j] /= sum;
        const fadeStart = region.group === "glutes" ? WHOLE_SKIN.gluteFadeStart : WHOLE_SKIN.fadeStart;
        const t = Math.min(1, Math.max(0,
          (WHOLE_SKIN.geodesicRadius - geodesic[vertex])
          / (WHOLE_SKIN.geodesicRadius - fadeStart)));
        const medial = Math.min(1, Math.max(0,
          (side * positions[vertex * 3] - WHOLE_SKIN.medialGate) / WHOLE_SKIN.medialWindow));
        fade[m] = t * t * (3 - 2 * t) * (medial * medial * (3 - 2 * medial));
        for (let j = 0; j < freeCount; j += 1) weights[m * freeCount + j] *= fade[m];
      }
      // Zero-extension (Dirichlet) Laplacian smoothing: neighbours outside the
      // mask count as zero in the average instead of being skipped.  Skipping
      // them leaked weight onto the mask boundary (avg row sum 0.11) so the
      // skin moved there while the next ring did not — a visible cone/poke at
      // the boundary.  Including the zero outside keeps the field continuous.
      for (let pass = 0; pass < WHOLE_SKIN.smoothPasses; pass += 1) {
        const next = new Float32Array(weights.length);
        for (let m = 0; m < mask.length; m += 1) {
          const vertex = mask[m];
          const neighbors = [];
          for (const neighbor of adjacency[vertex]) {
            const k = local.get(neighbor);
            if (k !== undefined) neighbors.push(k);
          }
          const total = adjacency[vertex].length;
          for (let j = 0; j < freeCount; j += 1) {
            let average = 0;
            for (const k of neighbors) average += weights[k * freeCount + j];
            average = total ? average / total : weights[m * freeCount + j];
            next[m * freeCount + j] = 0.5 * weights[m * freeCount + j] + 0.5 * average;
          }
        }
        weights = next;
      }
      // Ragdoll depth profile: 4 control displacements along the chest-base ->
      // nipple depth axis (the JigglePhysics Root/Breast/Tip chain idea). Skin
      // vertices blend the four controls with triangular kernels over their
      // depth t; the boundary fade still takes the field to zero. This is the
      // smooth, low-order deform used for Bounce/Sway — no per-cage-vertex
      // inverse-distance spikes reach the visible skin.
      let baseX = 0; let baseY = 0; let baseZ = 0;
      for (const pin of region.pins) {
        baseX += points[pin * 3]; baseY += points[pin * 3 + 1]; baseZ += points[pin * 3 + 2];
      }
      baseX /= region.pins.length; baseY /= region.pins.length; baseZ /= region.pins.length;
      const axisX = pinch[0] - baseX; const axisY = pinch[1] - baseY; const axisZ = pinch[2] - baseZ;
      const axisLength = Math.hypot(axisX, axisY, axisZ) || 1;
      const ux = axisX / axisLength; const uy = axisY / axisLength; const uz = axisZ / axisLength;
      const tCage = new Float32Array(cageCount);
      for (let i = 0; i < cageCount; i += 1) {
        tCage[i] = (((points[i * 3] - baseX) * ux) + ((points[i * 3 + 1] - baseY) * uy) + ((points[i * 3 + 2] - baseZ) * uz)) / axisLength;
      }
      const tSkin = new Float32Array(mask.length);
      for (let m = 0; m < mask.length; m += 1) {
        const vertex = mask[m];
        tSkin[m] = (((positions[vertex * 3] - baseX) * ux) + ((positions[vertex * 3 + 1] - baseY) * uy) + ((positions[vertex * 3 + 2] - baseZ) * uz)) / axisLength;
      }
      let regionArea = 0;
      for (let t = 0; t < indices.length; t += 3) {
        if (local.has(indices[t]) && local.has(indices[t + 1]) && local.has(indices[t + 2])) {
          regionArea += bodyTriangleArea(positions, indices[t], indices[t + 1], indices[t + 2]);
        }
      }
      regions.set(region.id, {
        id: region.id,
        maskIndices: Uint32Array.from(mask),
        freeIndices: Uint32Array.from(free),
        freeCount,
        weights,
        fade,
        tCage,
        tSkin,
        controlDisp: new Float32Array(4 * 3),
        maskAreaCm2: regionArea * 1e4,
      });
      for (const vertex of mask) inMask[vertex] = 1;
    }
    const maskTriangles = [];
    const affectedTriangles = [];
    const affectedVertices = new Set();
    let maskArea = 0;
    for (let t = 0; t < indices.length; t += 3) {
      const a = indices[t];
      const b = indices[t + 1];
      const c = indices[t + 2];
      if (inMask[a] || inMask[b] || inMask[c]) {
        affectedTriangles.push(a, b, c);
        affectedVertices.add(a); affectedVertices.add(b); affectedVertices.add(c);
        if (inMask[a] && inMask[b] && inMask[c]) {
          maskTriangles.push(a, b, c);
          maskArea += bodyTriangleArea(positions, a, b, c);
        }
      }
    }
    this.wholeSkin = {
      regions,
      mask: inMask,
      maskTriangles: Uint32Array.from(maskTriangles),
      maskAreaCm2: maskArea * 1e4,
      affectedTriangles: Uint32Array.from(affectedTriangles),
      affectedVertices: Uint32Array.from(affectedVertices),
      displacement: new Float32Array(maxFree * 3),
      rest: positions,
    };
  }

  /**
   * Author the two field-only upper-thigh sites on the body skin.  No tetra
   * cage is involved: this is the Phase 4 squishy field (geodesic sleeve mask,
   * thickness-scaled falloff, damped vertical jiggle mode, seam-safe weights).
   * The descriptor shape and numbers are in docs/persona/thigh-field.md.
   */
  buildThighField() {
    if (this.thighField) return;
    const body = this.tinaData.meshes.body;
    const started = performance.now();
    this.thighField = buildThighFieldGeometry({
      positions: this.tinaBodyRest,
      indices: Uint32Array.from(body.indices),
    });
    this.thighDescriptors = this.thighField.descriptors;
    this.thighBuildMs = performance.now() - started;
  }

  /** Current per-side thigh skin displacement summary (metres / vertices). */
  thighFieldStats() {
    const tf = this.thighField;
    if (!tf) return null;
    const delta = tf.field.delta;
    let peak = 0; let sum = 0; let moved = 0; let count = 0; let area = 0; let movedArea = 0;
    const regions = {};
    for (let r = 0; r < tf.descriptors.length; r += 1) {
      const d = tf.descriptors[r];
      let regionPeak = 0; let regionSum = 0; let regionMoved = 0; let regionCount = 0;
      let regionMovedArea = 0;
      for (let i = 0; i < d.mask.length; i += 1) {
        const v = d.mask[i];
        const mag = Math.hypot(delta[v * 3], delta[v * 3 + 1], delta[v * 3 + 2]);
        if (mag > regionPeak) regionPeak = mag;
        regionSum += mag;
        if (mag >= 0.0005) { regionMoved += 1; regionMovedArea += d.area[i]; }
        regionCount += 1;
      }
      regions[d.id] = {
        peak: regionPeak, mean: regionCount ? regionSum / regionCount : 0,
        moved: regionMoved, count: regionCount, maskAreaCm2: d.maskAreaCm2,
        movedAreaCm2: regionMovedArea * 1e4,
        maskVertices: d.maskVertexCount, maskTriangles: d.maskTriangleCount,
        thicknessMeanM: d.thicknessMeanM, rEffMeanM: d.rEffMeanM,
        softness: d.softness, frequency: d.frequency, damping: d.damping,
      };
      peak = Math.max(peak, regionPeak);
      sum += regionSum; moved += regionMoved; count += regionCount; area += d.maskAreaCm2;
      movedArea += regionMovedArea;
    }
    return { peak, mean: count ? sum / count : 0, moved, count, maskAreaCm2: area,
      movedAreaCm2: movedArea * 1e4, regions, clampCount: tf.field.clampedVertices };
  }

  /** Thigh mode acceleration at this tick (mirrors tinaDriveAt's impulse shape). */
  thighDriveAt(tick, descriptor) {
    const level = Math.min(this.settings.amplitude / 30, 1);
    const frequency = this.settings.frequency;
    const phase = Math.sin(Math.PI * 2 * frequency * (tick / RATE));
    let sign = 1;
    if (this.settings.motion === "run") sign = descriptor.side > 0 ? 1 : -1;
    // Resonant modal acceleration scales with omega^2, so Bounce at 1.8 Hz and
    // the shared Run action (2.8 Hz step cadence) keep the same ~10.7 mm peak.
    const rateScale = (frequency / THIGH_REFERENCE_HZ) ** 2;
    return phase * level * sign * THIGH_DRIVE_ACCEL * rateScale * descriptor.softness;
  }

  /** Step the field-only thigh sites one 120 Hz tick (Bounce or Run). */
  advanceThighField(tick) {
    const tf = this.thighField;
    if (!tf) return;
    for (let i = 0; i < tf.sites.length; i += 1) {
      const site = tf.sites[i];
      const descriptor = tf.descriptors[i];
      site.frequencyHz = this.settings.frequency;
      site.dampingRatio = descriptor.damping;
      site.addJiggleAcceleration(this.thighDriveAt(tick, descriptor), DT);
    }
    tf.field.step(DT);
    this.state.thighTime = (this.state.thighTime || 0) + DT;
  }

  /** Restore the thigh mask to rest + the field's additive normal/vector delta. */
  applyThighField() {
    const tf = this.thighField;
    const attr = this.tinaBodyPositionAttr;
    if (!tf || !attr) return;
    const positions = attr.array;
    const rest = this.tinaBodyRest;
    const delta = tf.field.delta;
    const mask = tf.maskVertices;
    for (let i = 0; i < mask.length; i += 1) {
      const v = mask[i];
      const j = v * 3;
      positions[j] = rest[j] + delta[j];
      positions[j + 1] = rest[j + 1] + delta[j + 1];
      positions[j + 2] = rest[j + 2] + delta[j + 2];
    }
    attr.needsUpdate = true;
  }

  /** Recompute normals only for vertices/triangles touched by a thigh mask. */
  updateThighNormals() {
    const tf = this.thighField;
    const attr = this.tinaBodyNormalAttr;
    if (!tf || !attr) return;
    const positions = this.tinaBodyPositionAttr.array;
    const normals = attr.array;
    const vertices = tf.affectedVertices;
    const triangles = tf.affectedTriangles;
    for (let i = 0; i < vertices.length; i += 1) {
      const v = vertices[i] * 3;
      normals[v] = 0; normals[v + 1] = 0; normals[v + 2] = 0;
    }
    for (let t = 0; t < triangles.length; t += 3) {
      const a = triangles[t]; const b = triangles[t + 1]; const c = triangles[t + 2];
      const ux = positions[b * 3] - positions[a * 3];
      const uy = positions[b * 3 + 1] - positions[a * 3 + 1];
      const uz = positions[b * 3 + 2] - positions[a * 3 + 2];
      const vx = positions[c * 3] - positions[a * 3];
      const vy = positions[c * 3 + 1] - positions[a * 3 + 1];
      const vz = positions[c * 3 + 2] - positions[a * 3 + 2];
      const nx = uy * vz - uz * vy;
      const ny = uz * vx - ux * vz;
      const nz = ux * vy - uy * vx;
      normals[a * 3] += nx; normals[a * 3 + 1] += ny; normals[a * 3 + 2] += nz;
      normals[b * 3] += nx; normals[b * 3 + 1] += ny; normals[b * 3 + 2] += nz;
      normals[c * 3] += nx; normals[c * 3 + 1] += ny; normals[c * 3 + 2] += nz;
    }
    for (let i = 0; i < vertices.length; i += 1) {
      const v = vertices[i] * 3;
      const nx = normals[v]; const ny = normals[v + 1]; const nz = normals[v + 2];
      const length = Math.hypot(nx, ny, nz);
      if (length > 1e-12) {
        normals[v] = nx / length; normals[v + 1] = ny / length; normals[v + 2] = nz / length;
      }
    }
    attr.needsUpdate = true;
  }

  /**
   * Apply the current cage displacement fields to the whole-organ body-skin
   * vertices (rest + sum of weighted free-point displacements).
   */
  applyWholeSkin() {
    const skin = this.wholeSkin;
    const attr = this.tinaBodyPositionAttr;
    if (!skin || !attr) return;
    const positions = attr.array;
    const rest = this.tinaBodyRest;
    for (const vertex of skin.affectedVertices) {
      positions[vertex * 3] = rest[vertex * 3];
      positions[vertex * 3 + 1] = rest[vertex * 3 + 1];
      positions[vertex * 3 + 2] = rest[vertex * 3 + 2];
    }
    for (const part of this.parts) {
      const binding = skin.regions.get(part.id);
      if (!binding) continue;
      const cagePoints = part.cage.points;
      const cagePositions = part.cagePositions;
      const free = binding.freeIndices;
      const freeCount = binding.freeCount;
      const displacement = skin.displacement;
      for (let j = 0; j < freeCount; j += 1) {
        const p = free[j] * 3;
        displacement[j * 3] = cagePositions[p] - cagePoints[p];
        displacement[j * 3 + 1] = cagePositions[p + 1] - cagePoints[p + 1];
        displacement[j * 3 + 2] = cagePositions[p + 2] - cagePoints[p + 2];
      }
      const mask = binding.maskIndices;
      const ragdoll = this.settings.ragdoll
        && (this.settings.motion === "bounce" || this.settings.motion === "sway"
          || this.settings.motion === "run" || this.settings.motion === "swing");
      if (ragdoll) {
        // Low-dim Ragdoll field: 4 depth-control displacements blended with
        // C1 Catmull-Rom weights over depth t (Root/Breast/Tip chain), faded
        // to zero at the mask boundary. No local cage-vertex spike is exposed.
        const controls = 4;
        const controlDisp = binding.controlDisp;
        const tCage = binding.tCage;
        const cageCount = part.cage.pointCount;
        const controlT = [0, 1 / 3, 2 / 3, 1];
        for (let c = 0; c < controls; c += 1) {
          let wx = 0; let wy = 0; let wz = 0; let wsum = 0;
          for (let i = 0; i < cageCount; i += 1) {
            const k = Math.max(0, 1 - Math.abs(tCage[i] - controlT[c]) * (controls - 1));
            if (k === 0) continue;
            const p = i * 3;
            wx += k * (cagePositions[p] - cagePoints[p]);
            wy += k * (cagePositions[p + 1] - cagePoints[p + 1]);
            wz += k * (cagePositions[p + 2] - cagePoints[p + 2]);
            wsum += k;
          }
          controlDisp[c * 3] = wsum > 0 ? wx / wsum : 0;
          controlDisp[c * 3 + 1] = wsum > 0 ? wy / wsum : 0;
          controlDisp[c * 3 + 2] = wsum > 0 ? wz / wsum : 0;
        }
        const tSkin = binding.tSkin;
        const fade = binding.fade;
        for (let m = 0; m < mask.length; m += 1) {
          const t = Math.min(1, Math.max(0, tSkin[m]));
          // C1 Catmull-Rom blending between the depth controls.  The old
          // triangular kernels were only C0: their slope jumped at t=1/3 and
          // 2/3, which showed up as a mechanical hinge at mid-breast in the
          // side profile.  Catmull-Rom is continuous in value and slope and
          // does not flatten the profile at the control depths.
          const scaled = t * (controls - 1);
          const seg = Math.min(controls - 2, Math.floor(scaled));
          const u = Math.min(1, Math.max(0, scaled - seg));
          const i0 = Math.max(0, seg - 1);
          const i1 = seg;
          const i2 = seg + 1;
          const i3 = Math.min(controls - 1, seg + 2);
          const u2 = u * u;
          const u3 = u2 * u;
          const f = fade[m];
          const cr = (k) => 0.5 * ((2 * controlDisp[i1 * 3 + k])
            + (-controlDisp[i0 * 3 + k] + controlDisp[i2 * 3 + k]) * u
            + (2 * controlDisp[i0 * 3 + k] - 5 * controlDisp[i1 * 3 + k]
              + 4 * controlDisp[i2 * 3 + k] - controlDisp[i3 * 3 + k]) * u2
            + (-controlDisp[i0 * 3 + k] + 3 * controlDisp[i1 * 3 + k]
              - 3 * controlDisp[i2 * 3 + k] + controlDisp[i3 * 3 + k]) * u3);
          const x = cr(0);
          const y = cr(1);
          const z = cr(2);
          const vertex = mask[m];
          positions[vertex * 3] = rest[vertex * 3] + x * f;
          positions[vertex * 3 + 1] = rest[vertex * 3 + 1] + y * f;
          positions[vertex * 3 + 2] = rest[vertex * 3 + 2] + z * f;
        }
      } else {
        for (let m = 0; m < mask.length; m += 1) {
          let x = 0; let y = 0; let z = 0;
          const row = m * freeCount;
          for (let j = 0; j < freeCount; j += 1) {
            const w = binding.weights[row + j];
            if (w === 0) continue;
            x += w * displacement[j * 3];
            y += w * displacement[j * 3 + 1];
            z += w * displacement[j * 3 + 2];
          }
          const vertex = mask[m];
          positions[vertex * 3] = rest[vertex * 3] + x;
          positions[vertex * 3 + 1] = rest[vertex * 3 + 1] + y;
          positions[vertex * 3 + 2] = rest[vertex * 3 + 2] + z;
        }
      }
    }
    attr.needsUpdate = true;
  }

  /** Recompute only the body-skin normals that the bound mask can move. */
  updateWholeSkinNormals() {
    const skin = this.wholeSkin;
    const attr = this.tinaBodyNormalAttr;
    if (!skin || !attr) return;
    const positions = this.tinaBodyPositionAttr.array;
    const normals = attr.array;
    for (const vertex of skin.affectedVertices) {
      normals[vertex * 3] = 0;
      normals[vertex * 3 + 1] = 0;
      normals[vertex * 3 + 2] = 0;
    }
    const triangles = skin.affectedTriangles;
    for (let t = 0; t < triangles.length; t += 3) {
      const a = triangles[t]; const b = triangles[t + 1]; const c = triangles[t + 2];
      const ux = positions[b * 3] - positions[a * 3];
      const uy = positions[b * 3 + 1] - positions[a * 3 + 1];
      const uz = positions[b * 3 + 2] - positions[a * 3 + 2];
      const vx = positions[c * 3] - positions[a * 3];
      const vy = positions[c * 3 + 1] - positions[a * 3 + 1];
      const vz = positions[c * 3 + 2] - positions[a * 3 + 2];
      const nx = uy * vz - uz * vy;
      const ny = uz * vx - ux * vz;
      const nz = ux * vy - uy * vx;
      normals[a * 3] += nx; normals[a * 3 + 1] += ny; normals[a * 3 + 2] += nz;
      normals[b * 3] += nx; normals[b * 3 + 1] += ny; normals[b * 3 + 2] += nz;
      normals[c * 3] += nx; normals[c * 3 + 1] += ny; normals[c * 3 + 2] += nz;
    }
    for (const vertex of skin.affectedVertices) {
      const nx = normals[vertex * 3];
      const ny = normals[vertex * 3 + 1];
      const nz = normals[vertex * 3 + 2];
      const length = Math.hypot(nx, ny, nz);
      if (length > 1e-12) {
        normals[vertex * 3] = nx / length;
        normals[vertex * 3 + 1] = ny / length;
        normals[vertex * 3 + 2] = nz / length;
      }
    }
    attr.needsUpdate = true;
  }

  /** Current whole-organ body-skin displacement summary for the lab proof. */
  wholeSkinStats() {
    const skin = this.wholeSkin;
    const attr = this.tinaBodyPositionAttr;
    if (!skin || !attr) return null;
    const positions = attr.array;
    const rest = this.tinaBodyRest;
    let peak = 0; let sum = 0; let moved = 0; let count = 0; let area = 0;
    const regions = {};
    for (const part of this.parts) {
      const binding = skin.regions.get(part.id);
      if (!binding) continue;
      let regionPeak = 0; let regionSum = 0; let regionMoved = 0; let regionCount = 0;
      for (const vertex of binding.maskIndices) {
        const d = Math.hypot(
          positions[vertex * 3] - rest[vertex * 3],
          positions[vertex * 3 + 1] - rest[vertex * 3 + 1],
          positions[vertex * 3 + 2] - rest[vertex * 3 + 2],
        );
        regionPeak = Math.max(regionPeak, d);
        regionSum += d;
        if (d >= 0.0005) regionMoved += 1;
        regionCount += 1;
      }
      regions[part.id] = { peak: regionPeak, mean: regionCount ? regionSum / regionCount : 0,
        moved: regionMoved, count: regionCount, maskAreaCm2: binding.maskAreaCm2 };
      peak = Math.max(peak, regionPeak);
      sum += regionSum;
      moved += regionMoved;
      count += regionCount;
      area += binding.maskAreaCm2;
    }
    return { peak, mean: count ? sum / count : 0, moved, count, maskAreaCm2: area, regions };
  }

  buildTinaContext() {
    if (this.tinaGroup) return;
    this.tinaGroup = new THREE.Group();
    this.tinaGroup.name = "tina";
    this.tinaAnchor = new THREE.Group();
    this.tinaGroup.add(this.tinaAnchor);
    this.scene.add(this.tinaGroup);
    // The rest-pose Tina body and head are the context for both Tina views.
    // The active cage uses the same skin material but a small polygon offset so
    // the coincident skin surface does not z-fight.
    for (const name of ["body", "head"]) {
      const mesh = this.tinaData.meshes[name];
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute("position", new THREE.BufferAttribute(Float32Array.from(mesh.positions), 3));
      geometry.setIndex(new THREE.BufferAttribute(Uint32Array.from(mesh.indices), 1));
      geometry.computeVertexNormals();
      geometry.computeBoundingSphere();
      const object = new THREE.Mesh(geometry, this.bodyMaterial);
      object.name = `tina-context-${name}`;
      this.tinaAnchor.add(object);
      if (name === "body") {
        // The whole-organ skin binding deforms this body mesh directly.
        this.tinaBodyGeometry = geometry;
        this.tinaBodyPositionAttr = geometry.attributes.position;
        this.tinaBodyNormalAttr = geometry.attributes.normal;
        this.tinaBodyRest = Float32Array.from(mesh.positions);
      }
    }
    this.tinaClothes = new THREE.Group();
    const cloth = [
      ["top", 0x7b98a4],
      ["shorts", 0x354854],
    ];
    for (const [name, color] of cloth) {
      const mesh = this.tinaData.meshes[name];
      if (!mesh) continue;
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute("position", new THREE.BufferAttribute(Float32Array.from(mesh.positions), 3));
      geometry.setIndex(new THREE.BufferAttribute(Uint32Array.from(mesh.indices), 1));
      geometry.computeVertexNormals();
      geometry.computeBoundingSphere();
      const object = new THREE.Mesh(
        geometry,
        new THREE.MeshPhysicalMaterial({ color, roughness: 0.72, metalness: 0, sheen: 0.3, sheenColor: 0xcfdde5 }),
      );
      object.name = `tina-${name}`;
      this.tinaClothes.add(object);
    }
    this.tinaAnchor.add(this.tinaClothes);
    this.tinaClothes.visible = this.settings.clothes;
    this.tinaGroup.visible = this.settings.body !== "block";
  }

  // --------------------------------------------------------------- stage ----

  buildStage() {
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.05;
    renderer.setClearColor(0x000000, 0);
    renderer.domElement.className = "tlab-canvas";
    renderer.domElement.setAttribute("aria-label", "Live 3D soft tissue jiggle simulation");
    this.dom.view.append(renderer.domElement);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(28, 1, 0.01, 6);
    camera.position.set(0.34, 0.16, 0.34);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.target.set(0.042, 0, 0);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.enablePan = false;
    controls.minDistance = 0.08;
    controls.maxDistance = 1.6;
    controls.minPolarAngle = 0.15;
    controls.maxPolarAngle = Math.PI - 0.15;
    controls.addEventListener("start", () => {
      this.userMovedCamera = true;
    });
    this.cameraDirection = new THREE.Vector3(0.70, 0.30, 0.66).normalize();

    const pmrem = new THREE.PMREMGenerator(renderer);
    scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    scene.environmentIntensity = 0.55;
    pmrem.dispose();

    const key = new THREE.DirectionalLight(0xffe4d4, 2.6);
    key.position.set(0.35, 0.45, 0.42);
    scene.add(key);
    const fill = new THREE.DirectionalLight(0x82d5e5, 1.4);
    fill.position.set(-0.4, 0.05, -0.45);
    scene.add(fill);
    const bounceLight = new THREE.DirectionalLight(0x6e91c9, 0.7);
    bounceLight.position.set(0.0, -0.5, 0.2);
    scene.add(bounceLight);

    this.renderer = renderer;
    this.scene = scene;
    this.camera = camera;
    this.controls = controls;

    // ------------------------------------------------- calibration block ----
    this.blockRoot = new THREE.Group();
    this.blockRoot.name = "block";
    scene.add(this.blockRoot);
    const mount = new THREE.Mesh(
      new THREE.BoxGeometry(0.038, 0.228, 0.228),
      new THREE.MeshStandardMaterial({ color: 0x263844, roughness: 0.55, metalness: 0.55 }),
    );
    mount.position.set(-0.022, 0, 0);
    this.blockRoot.add(mount);
    const mountTrim = new THREE.LineSegments(
      new THREE.EdgesGeometry(mount.geometry),
      new THREE.LineBasicMaterial({ color: 0x5c7786, transparent: true, opacity: 0.55 }),
    );
    mountTrim.position.copy(mount.position);
    this.blockRoot.add(mountTrim);

    const plate = new THREE.Group();
    const plateFace = new THREE.Mesh(
      new THREE.PlaneGeometry(PLATE_SPAN * 2, PLATE_SPAN * 2),
      new THREE.MeshPhysicalMaterial({
        color: 0x5cc7df,
        transparent: true,
        opacity: 0.16,
        roughness: 0.25,
        metalness: 0.1,
        side: THREE.DoubleSide,
        depthWrite: false,
      }),
    );
    plateFace.rotation.y = -Math.PI / 2;
    plate.add(plateFace);
    const plateGrid = new THREE.GridHelper(PLATE_SPAN * 2, 8, 0x86dcec, 0x386778);
    plateGrid.rotation.z = Math.PI / 2;
    plateGrid.material.transparent = true;
    plateGrid.material.opacity = 0.38;
    plateGrid.material.depthWrite = false;
    plate.add(plateGrid);
    const plateBorder = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.PlaneGeometry(PLATE_SPAN * 2, PLATE_SPAN * 2)),
      new THREE.LineBasicMaterial({ color: 0x9ce8f4, transparent: true, opacity: 0.7 }),
    );
    plateBorder.rotation.y = -Math.PI / 2;
    plate.add(plateBorder);
    plate.position.x = REST_PLATE_X;
    this.blockRoot.add(plate);
    this.plate = plate;

    this.partsRoot = new THREE.Group();
    this.partsRoot.name = "tissue-parts";
    scene.add(this.partsRoot);

    this.tissueMaterial = new THREE.MeshPhysicalMaterial({
      color: 0xd79a80,
      roughness: 0.56,
      metalness: 0,
      clearcoat: 0.22,
      clearcoatRoughness: 0.5,
      sheen: 0.35,
      sheenColor: 0xffd5c2,
      sheenRoughness: 0.6,
      // The active cage surface is the same triangles as the Tina body mesh;
      // pull it forward in depth so the two coincident surfaces do not z-fight.
      polygonOffset: true,
      polygonOffsetFactor: -2,
      polygonOffsetUnits: -2,
    });
    // The Tina cage skin sits on top of the static body skin and moves away
    // from it during a jiggle. The tiny rest-state offset was not enough at
    // peak displacement (the moving patch sank behind the body surface and
    // z-fought), so the Tina material gets a much larger depth offset while
    // the canonical Block keeps the original precision-friendly material.
    this.tissueMaterialTina = this.tissueMaterial.clone();
    this.tissueMaterialTina.polygonOffsetFactor = -4;
    this.tissueMaterialTina.polygonOffsetUnits = -100000;

    this.bodyMaterial = new THREE.MeshPhysicalMaterial({
      color: 0xd79a80,
      roughness: 0.56,
      metalness: 0,
      clearcoat: 0.22,
      clearcoatRoughness: 0.5,
      sheen: 0.35,
      sheenColor: 0xffd5c2,
      sheenRoughness: 0.6,
      polygonOffset: true,
      polygonOffsetFactor: 1,
      polygonOffsetUnits: 1,
    });
    this.wireMaterial = new THREE.LineBasicMaterial({ color: 0xfff1e4, transparent: true, opacity: 0.28 });
    this.pinchGeometry = new THREE.SphereGeometry(1, 20, 14);
    this.pinchMaterial = new THREE.MeshBasicMaterial({
      color: 0x9ce8f4,
      transparent: true,
      opacity: 0.16,
      depthWrite: false,
    });
    this.pinchWireMaterial = new THREE.LineBasicMaterial({ color: 0x9ce8f4, transparent: true, opacity: 0.45 });
    this.contactGeometry = new THREE.PlaneGeometry(1, 1);
    this.contactEdges = new THREE.EdgesGeometry(this.contactGeometry);
    this.contactMaterial = new THREE.MeshPhysicalMaterial({
      color: 0x5cc7df,
      transparent: true,
      opacity: 0.14,
      roughness: 0.25,
      metalness: 0.1,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    this.contactEdgeMaterial = new THREE.LineBasicMaterial({
      color: 0x9ce8f4, transparent: true, opacity: 0.7, depthWrite: false,
    });

    this.syncPlateVisibility();
    this.syncWireVisibility();
    this.handleResize();
  }

  resetView() {
    const frame = BODY_FRAMES[this.settings.body] ?? BODY_FRAMES.block;
    this.controls.target.set(...frame.target);
    this.cameraDirection.set(...frame.direction).normalize();
    this.userMovedCamera = false;
    this.handleResize();
  }

  handleResize() {
    if (!this.renderer) return;
    const rect = this.dom.view.getBoundingClientRect();
    const width = Math.max(240, Math.round(rect.width));
    const height = Math.max(260, Math.round(rect.height));
    this.renderer.setSize(width, height, false);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    if (!this.userMovedCamera && this.controls) {
      const frame = BODY_FRAMES[this.settings.body] ?? BODY_FRAMES.block;
      const half = Math.tan((this.camera.fov * Math.PI) / 360);
      const distance = Math.max(frame.radius / half, frame.radius / (half * this.camera.aspect));
      this.camera.position.copy(this.controls.target).addScaledVector(this.cameraDirection, distance);
      this.camera.lookAt(this.controls.target);
      this.controls.update();
    }
    this.resizeTrace();
  }

  syncWireVisibility() {
    for (const part of this.parts) if (part.wire) part.wire.visible = this.settings.wire;
  }

  syncPlateVisibility() {
    if (this.plate) this.plate.visible = this.settings.plate && this.settings.body === "block";
  }

  syncClothesVisibility() {
    if (this.tinaClothes) this.tinaClothes.visible = this.settings.clothes;
  }

  syncBodyVisibility() {
    if (this.blockRoot) this.blockRoot.visible = this.settings.body === "block";
    if (this.tinaGroup) this.tinaGroup.visible = this.settings.body !== "block";
    this.syncPlateVisibility();
    this.syncClothesVisibility();
    this.syncWireVisibility();
  }

  // ------------------------------------------------------------- geometry ----

  partPinch(part) {
    return part.pinch;
  }

  addPart(id, cage, engine, pinch) {
    const n = cage.pointCount;
    if (cage.restVolume == null) cageRestVolume(cage);
    const positionAttr = new THREE.BufferAttribute(new Float32Array(n * 3), 3);
    positionAttr.setUsage(THREE.DynamicDrawUsage);
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", positionAttr);
    geometry.setIndex(new THREE.BufferAttribute(cage.triangles, 1));
    geometry.computeVertexNormals();
    geometry.computeBoundingSphere();
    const mesh = new THREE.Mesh(
      geometry,
      this.settings.body === "block" ? this.tissueMaterial : this.tissueMaterialTina,
    );
    mesh.name = `tissue-${id}`;
    mesh.frustumCulled = false;
    // The authored 104-triangle cage overlay is only the block surface now: on
    // Tina the whole-organ body-skin binding (applyWholeSkin) draws the tissue
    // as the real body mesh, so the overlay must not z-fight on top of it.
    mesh.visible = this.settings.body === "block";
    this.partsRoot.add(mesh);

    const wireGeometry = new THREE.BufferGeometry();
    wireGeometry.setAttribute("position", positionAttr);
    wireGeometry.setIndex(new THREE.BufferAttribute(cage.edges, 1));
    wireGeometry.computeBoundingSphere();
    const wire = new THREE.LineSegments(wireGeometry, this.wireMaterial);
    wire.name = `tissue-wire-${id}`;
    wire.visible = this.settings.wire;
    this.partsRoot.add(wire);

    const pinchVisual = new THREE.Group();
    pinchVisual.visible = false;
    pinchVisual.add(new THREE.Mesh(this.pinchGeometry, this.pinchMaterial));
    pinchVisual.add(new THREE.LineSegments(new THREE.WireframeGeometry(this.pinchGeometry), this.pinchWireMaterial));
    this.partsRoot.add(pinchVisual);

    // Whole-organ contact pads (plate press = one plane, grip = two opposed
    // planes). They are display only: the solver-side contact is the
    // `tet_set_planes` half-space projection inside the wasm bridge.
    const contactVisual = new THREE.Group();
    contactVisual.name = `contact-${id}`;
    contactVisual.visible = false;
    const contactPads = [];
    for (let padIndex = 0; padIndex < 2; padIndex += 1) {
      const pad = new THREE.Group();
      pad.add(new THREE.Mesh(this.contactGeometry, this.contactMaterial));
      pad.add(new THREE.LineSegments(this.contactEdges, this.contactEdgeMaterial));
      pad.visible = false;
      contactVisual.add(pad);
      contactPads.push(pad);
    }
    this.partsRoot.add(contactVisual);

    engine.loadCage(cage);
    const part = {
      id,
      cage,
      engine,
      pinch,
      positionAttr,
      mesh,
      wire,
      pinchVisual,
      contactVisual,
      contactPads,
      cagePositions: new Float32Array(n * 3),
    };
    if (this.settings.body !== "block") {
      const local = tinaLocalWeights(cage);
      part.localWeights = local.weights;
      part.localSafe = local.half;
      part.contact = tinaContactFrame(cage);
      let cx = 0; let cy = 0; let cz = 0;
      for (let i = 0; i < n; i += 1) { cx += cage.points[i * 3]; cy += cage.points[i * 3 + 1]; cz += cage.points[i * 3 + 2]; }
      part.centre = [cx / n, cy / n, cz / n];
    }
    this.parts.push(part);
    return part;
  }

  clearParts() {
    for (const part of this.parts) {
      this.partsRoot.remove(part.mesh, part.wire, part.pinchVisual, part.contactVisual);
      part.mesh.geometry.dispose();
      part.wire.geometry.dispose();
    }
    this.parts = [];
  }

  buildParts() {
    this.clearParts();
    if (this.settings.body === "block") {
      const cage = this.cageForLevel();
      this.addPart("block", cage, this.blockEngine, { point: [DEPTH, 0, 0], outward: [1, 0, 0] });
    } else if (this.settings.body !== "thighs") {
      const regions = this.tinaData.groups[this.settings.body];
      for (const region of regions) {
        const cage = this.tinaCages[region.id];
        const engine = this.tinaEngines[region.id];
        this.addPart(region.id, cage, engine, { point: region.pinch_point, outward: region.pinch_outward });
      }
    }
    this.updateSummary();
  }

  // --------------------------------------------------------------- driver ----

  driverAt(tick) {
    const settings = this.settings;
    if (settings.body !== "block") {
      // The Tina body stays still. Its bounce/sway live in a localized
      // velocity impulse (tinaDriveAt), not the shared anchor translation.
      return { anchorY: 0, anchorZ: 0, plateX: REST_PLATE_X };
    }
    const t = tick / RATE;
    let anchorY = 0;
    let anchorZ = 0;
    let plateX = REST_PLATE_X;
    if (settings.motion === "bounce") {
      anchorY = (settings.amplitude / 1000) * Math.sin(Math.PI * 2 * settings.frequency * t);
    } else if (settings.motion === "sway") {
      anchorZ = (settings.amplitude / 1000) * Math.sin(Math.PI * 2 * settings.frequency * t);
    } else if (settings.motion === "squeeze") {
      const compression = 0.5 - 0.5 * Math.cos(Math.PI * 2 * settings.frequency * t);
      // The matched driver retracts the plate from +30 mm clearance to 20% of
      // the block depth. Squeeze uses the same travel; the old lab scaled only
      // the 20% term and the plate never reached the tissue.
      plateX = REST_PLATE_X - (REST_PLATE_X - 0.8 * DEPTH) * compression;
    } else if (settings.motion === "matched") {
      const index = tick % 480;
      anchorY = MATCHED_DRIVER.anchors[index];
      plateX = MATCHED_DRIVER.plates[index];
    }
    return { anchorY, anchorZ, plateX };
  }

  /**
   * Localized Tina drive acceleration (m/s²) at this tick.
   *
   * Bounce and Sway do not move the cage's targets: a smooth rim-to-centre
   * weight field scales a sinusoidal external velocity impulse injected into
   * the production solver (vertical for Bounce, world X for Sway). The solver's
   * own inertia and damping turn that impulse into a cyclic jiggle of the free
   * cage points only — the pinned rim and the rest of Tina never move.
   *
   * Motion level 30 is the calibrated drive. The glute cages are smaller and
   * stiffer (6 free points vs 35), so they get 2x the acceleration for a
   * comparable visible displacement.
   */
  tinaDriveAt(tick) {
    const level = Math.min(this.settings.amplitude / 30, 1);
    const gain = this.settings.body === "glutes" ? 2.5 : 1;
    const phase = Math.sin(Math.PI * 2 * this.tinaHz() * (tick / RATE));
    return phase * level * gain * 10 * TINA_DRIVE_SCALE;
  }

  /**
   * Run gait acceleration (m/s²) for one cage at this tick.
   *
   * The Rate slider is the step cadence (steps/s; default 2.8 when Run is
   * selected).  Vertical bob is a sharp |sin|^(2/3) foot-strike pulse at the
   * step frequency with a zero-mean offset (plus a small 2nd-harmonic accent),
   * the lateral component alternates sign every step (left/right breast and
   * glute out of phase), and a small fore-aft component completes the stride.
   */
  tinaRunAt(tick, part) {
    const level = Math.min(this.settings.amplitude / 30, 1);
    const gain = this.settings.body === "glutes" ? 2.5 : 1;
    const f = this.settings.frequency; // steps per second
    const phase = Math.PI * f * (tick / RATE);
    const s = Math.sin(phase);
    const c = Math.cos(phase);
    // mean of |sin(phase)|^(2/3) over a half period
    const strike = Math.pow(Math.abs(s), 2 / 3);
    const bob = (0.6616 - strike) + 0.25 * Math.cos(2 * phase) + 0.30 * Math.cos(4 * phase);
    const side = part.id.endsWith("_left") ? 1 : -1;
    const scale = level * gain * 10 * TINA_DRIVE_SCALE;
    return [side * 0.35 * s * scale, bob * scale, 0.15 * c * scale];
  }

  /**
   * Generic per-tick anchor motion input for baked animations.
   *
   * The runtime samples the chest / root bone world transform at 120 Hz,
   * finite-differences its linear and angular acceleration, and calls this
   * once before each advance():
   *
   *   lab.setAnchorMotion([ax, ay, az], [angAx, angAy, angAz], [cx, cy, cz]);
   *
   * acceleration is in m/s^2, angular acceleration in rad/s^2 about `centre`
   * (world metres).  Each Tina cage centre gets linear + angular x arm and
   * the resulting acceleration is injected through tet_impulse on the same
   * free-point weights as the built-in motions (gravity still on top).
   * Call clearAnchorMotion() when the clip stops.
   */
  setAnchorMotion(linearAccel = [0, 0, 0], angularAccel = [0, 0, 0], centre = [0, 0, 0]) {
    this.anchorMotion = {
      linearAccel: [Number(linearAccel[0]) || 0, Number(linearAccel[1]) || 0, Number(linearAccel[2]) || 0],
      angularAccel: [Number(angularAccel[0]) || 0, Number(angularAccel[1]) || 0, Number(angularAccel[2]) || 0],
      centre: [Number(centre[0]) || 0, Number(centre[1]) || 0, Number(centre[2]) || 0],
    };
    return this.anchorMotion;
  }

  clearAnchorMotion() {
    this.anchorMotion = null;
  }

  /**
   * Swing: a deterministic wind-up -> slash -> recover torso yaw pulse loop
   * (2 s).  It is an angular acceleration about the chest/pelvis pivot, so
   * the left and right cages get opposite tangential acceleration (opposite
   * phase) and the tissue trails the anchor (phase lag + ring).
   */
  tinaSwingAt(tick) {
    const loopTicks = RATE * 2;
    const u = (tick % loopTicks) / loopTicks;
    let alpha = 0;
    if (u < 0.18) alpha = -6.75 * Math.sin(Math.PI * u / 0.18);
    else if (u < 0.48) alpha = 13.5 * Math.sin(Math.PI * (u - 0.18) / 0.30);
    else if (u < 0.62) alpha = -4.5 * Math.sin(Math.PI * (u - 0.48) / 0.14);
    const level = Math.min(this.settings.amplitude / 30, 1);
    const gain = this.settings.body === "glutes" ? 2.5 : 1;
    alpha *= level * gain;
    const group = this.tinaData.groups[this.settings.body];
    let cy = 0; let cz = 0;
    for (const region of group) { cy += region.center[1]; cz += region.center[2]; }
    cy /= group.length; cz /= group.length;
    const centre = [0, cy, cz + (this.settings.body === "glutes" ? 0.05 : -0.05)];
    return { angularY: alpha, centre };
  }

  /**
   * Tina Bounce/Sway frequency. `sag > 0` switches to the MallangPhysics sag
   * calibration, evaluated by the production `sag_frequency_hz` helper in the
   * wasm kernel: f = sqrt(g / sag) / 2π clamped to 0.1..30 Hz. Zero sag uses
   * the Rate slider unchanged.
   */
  tinaHz() {
    if (this.settings.body !== "block" && this.settings.sag > 0 && this.blockEngine) {
      const hz = this.blockEngine.x.sag_frequency_hz(this.settings.sag / 1000);
      if (hz > 0) return hz;
    }
    return this.settings.frequency;
  }

  /** Sphere colliders for the pinch driver, in the same frame as the targets. */
  collidersAt(tick, driver) {
    const colliders = new Map();
    if (this.settings.motion !== "pinch") return colliders;
    const t = tick / RATE;
    const pulse = 0.5 - 0.5 * Math.cos(Math.PI * 2 * this.settings.frequency * t);
    const radius = this.settings.pinchRadius / 1000;
    const depth = (this.settings.pinchDepth / 1000) * pulse;
    for (const part of this.parts) {
      const { point, outward } = part.pinch;
      colliders.set(part.id, {
        x: point[0] + outward[0] * (radius - depth),
        y: point[1] + outward[1] * (radius - depth) + driver.anchorY,
        z: point[2] + outward[2] * (radius - depth) + driver.anchorZ,
        radius,
        active: true,
      });
    }
    return colliders;
  }

  /**
   * Whole-organ contact planes for the current tick.
   *
   * Press: one plane (normal = whole-organ axis) whose point starts at the
   * free surface's front-most projection and moves `contactDepth` inward with
   * the Rate slider: depth(t) = depth * (0.5 - 0.5 cos(2 pi f t)).
   * Grip: two opposed planes closing symmetrically on the free surface's
   * lateral (e1) extents by the same total depth, so the organ is squeezed
   * from both sides and bulges along the other axes.
   */
  contactPlanesAt(tick, part) {
    const motion = this.settings.motion;
    if (motion !== "press" && motion !== "grip") return [];
    const frame = part.contact;
    if (!frame) return [];
    const depth = this.settings.contactDepth / 1000;
    const pulse = 0.5 - 0.5 * Math.cos(Math.PI * 2 * this.settings.frequency * (tick / RATE));
    const { axis, e1, freeCentroid, axisFront, e1High, e1Low } = frame;
    if (motion === "press") {
      const distance = axisFront - depth * pulse;
      return [{ point: axis.map((value) => value * distance), normal: axis.slice() }];
    }
    const half = 0.5 * depth * pulse;
    return [
      {
        point: freeCentroid.map((value, k) => value + e1[k] * (e1High - half)),
        normal: e1.slice(),
      },
      {
        point: freeCentroid.map((value, k) => value + e1[k] * (e1Low + half)),
        normal: e1.map((value) => -value),
      },
    ];
  }

  resetSimulation() {
    const thighs = this.settings.body === "thighs";
    if (!this.blockEngine || (!thighs && !this.parts.length)) return;
    this.state.failed = false;
    this.state.tick = 0;
    this.state.lastPlateX = this.driverAt(0).plateX;
    this.state.history = [];
    this.state.msHistory = [];
    this.state.lastStatus = 0;
    this.state.rollbacks = 0;
    this.state.colliders = new Map();
    this.state.contactPlanes = new Map();
    this.state.thighTime = 0;
    if (this.thighField) this.thighField.field.reset();
    if (!thighs) {
      if (this.settings.solver === "tetra") {
        for (const part of this.parts) {
          const status = part.engine.createTetra(this.settings);
          if (status !== 0) {
            this.state.failed = true;
            this.showMessage(`Tetrahedral solver rejected these settings: ${part.engine.error()}`);
            return;
          }
        }
      } else {
        this.blockEngine.x.spring_reset();
      }
    }
    this.updateSummary();
    this.advance();
    this.refreshPositions();
    this.updatePlatePosition();
    this.refreshStats(true);
  }

  advance() {
    const settings = this.settings;
    const tick = this.state.tick;
    const driver = this.driverAt(tick);
    const plateActive = settings.body === "block" && settings.plate ? 1 : 0;
    const colliders = this.collidersAt(tick, driver);
    this.state.colliders = colliders;
    this.state.contactPlanes = new Map();
    let elapsed = 0;
    if (settings.body === "thighs") {
      const started = performance.now();
      this.advanceThighField(tick);
      elapsed = performance.now() - started;
      this.state.lastStatus = 1;
    } else if (settings.solver === "tetra") {
      for (const part of this.parts) {
        const started = performance.now();
        const sphere = colliders.get(part.id);
        let status;
        if (settings.body === "block") {
          status = part.engine.tetStep(
            DT,
            driver.anchorY,
            driver.anchorZ,
            driver.plateX,
            this.state.lastPlateX,
            plateActive,
            sphere,
          );
        } else {
          // Tina targets stay at rest: the motion is an external localized
          // velocity impulse (tinaDriveAt), not a target translation. This
          // keeps the pinned rim on the body and lets the solver's inertia and
          // damping produce the visible cyclic tissue deformation.
          const planes = this.contactPlanesAt(tick, part);
          const planeStatus = part.engine.tetSetPlanes(planes);
          if (planeStatus < 0) {
            this.showMessage(`The contact planes failed (${part.id}): ${part.engine.error()}`);
            this.state.playing = false;
            return;
          }
          if (planes.length) this.state.contactPlanes.set(part.id, planes);
          const n = part.cage.pointCount;
          const base = part.engine.reserve(n * 16);
          const memory = part.engine.x.memory.buffer;
          new Float32Array(memory, base, n).set(part.localWeights);
          const targetsPointer = base + n * 4;
          new Float32Array(memory, targetsPointer, n * 3).set(part.cage.points);
          const drivenMotion = settings.motion === "bounce" || settings.motion === "sway"
            || settings.motion === "run" || settings.motion === "swing";
          const anchor = this.anchorMotion;
          if (drivenMotion || anchor) {
            let ax = 0; let ay = 0; let az = 0;
            if (settings.motion === "bounce") ay += this.tinaDriveAt(tick);
            else if (settings.motion === "sway") ax += this.tinaDriveAt(tick);
            else if (settings.motion === "run") {
              const run = this.tinaRunAt(tick, part);
              ax += run[0]; ay += run[1]; az += run[2];
            } else if (settings.motion === "swing") {
              const swing = this.tinaSwingAt(tick);
              const rx = part.centre[0] - swing.centre[0];
              const rz = part.centre[2] - swing.centre[2];
              ax += swing.angularY * rz;
              az += -swing.angularY * rx;
            }
            // Tina-only gravity: constant downward acceleration on the same
            // free-point falloff weights (breast weight pulling on the chest).
            if (drivenMotion) ay -= (settings.gravity || 0);
            // Generic per-tick anchor motion from a baked root/chest animation.
            if (anchor) {
              const rx = part.centre[0] - anchor.centre[0];
              const ry = part.centre[1] - anchor.centre[1];
              const rz = part.centre[2] - anchor.centre[2];
              const w = anchor.angularAccel;
              ax += anchor.linearAccel[0] + w[1] * rz - w[2] * ry;
              ay += anchor.linearAccel[1] + w[2] * rx - w[0] * rz;
              az += anchor.linearAccel[2] + w[0] * ry - w[1] * rx;
            }
            status = part.engine.tetImpulse(ax * DT, ay * DT, az * DT, base);
            if (status < 0) {
              this.showMessage(`The localized impulse failed (${part.id}): ${part.engine.error()}`);
              this.state.playing = false;
              return;
            }
          }
          status = part.engine.tetStepTargets(
            DT,
            targetsPointer,
            driver.plateX,
            this.state.lastPlateX,
            plateActive,
            sphere,
          );
        }
        elapsed += performance.now() - started;
        if (status < 0) {
          this.showMessage(`The tetrahedral step failed (${part.id}): ${part.engine.error()}`);
          this.state.playing = false;
          return;
        }
        if (status === 2 || status === 3) this.state.rollbacks += 1;
        this.state.lastStatus = status;
      }
    } else {
      const started = performance.now();
      const hz = settings.springHz;
      const damping = settings.springDamping;
      this.blockEngine.x.spring_step(
        0,
        0,
        driver.anchorY,
        driver.anchorZ,
        DT,
        hz,
        hz,
        hz,
        damping,
        damping,
        damping,
        settings.springMaxMm / 1000,
      );
      elapsed = performance.now() - started;
      this.state.lastStatus = 1;
    }
    this.state.lastPlateX = driver.plateX;
    this.state.anchor = driver;
    if (this.tinaAnchor) this.tinaAnchor.position.set(0, driver.anchorY, driver.anchorZ);
    this.state.tick = tick + 1;
    this.recordTick(elapsed, driver);
  }

  readPartPositions(part) {
    const n = part.cage.pointCount;
    if (this.settings.solver === "tetra") {
      const pointer = part.engine.x.tet_positions_ptr();
      part.cagePositions.set(new Float32Array(part.engine.x.memory.buffer, pointer, n * 3));
    } else {
      const ex = part.engine.x;
      const ox = ex.spring_offset(0, 0);
      const oy = ex.spring_offset(0, 1);
      const oz = ex.spring_offset(0, 2);
      const points = part.cage.points;
      const weights = part.cage.weights;
      const anchor = this.state.anchor ?? { anchorY: 0, anchorZ: 0 };
      for (let i = 0; i < n; i++) {
        const w = weights[i];
        part.cagePositions[i * 3] = points[i * 3] + ox * w;
        part.cagePositions[i * 3 + 1] = points[i * 3 + 1] + anchor.anchorY + oy * w;
        part.cagePositions[i * 3 + 2] = points[i * 3 + 2] + anchor.anchorZ + oz * w;
      }
    }
    return part.cagePositions;
  }

  recordTick(elapsed, driver) {
    this.state.msHistory.push(elapsed);
    if (this.state.msHistory.length > 240) this.state.msHistory.shift();
    if (this.settings.body === "thighs") {
      const stats = this.thighFieldStats();
      const record = {
        lag: stats ? stats.peak : 0,
        penetration: 0,
        volume: null,
        worstTet: null,
        rollbacks: 0,
        tick: this.state.tick,
      };
      this.state.history.push(record);
      if (this.state.history.length > MAX_HISTORY) this.state.history.shift();
      this.latest = record;
      return;
    }
    let lag = 0;
    let penetration = 0;
    let volumeNumerator = 0;
    let volumeDenominator = 0;
    let worstTet = null;
    let rollbacks = 0;
    const usePlate = this.settings.body === "block" && this.settings.plate;
    for (const part of this.parts) {
      const positions = this.readPartPositions(part);
      const points = part.cage.points;
      const n = part.cage.pointCount;
      for (let i = 0; i < n; i++) {
        if (usePlate) penetration = Math.max(penetration, positions[i * 3] - driver.plateX);
      }
      const sphere = this.state.colliders.get(part.id);
      if (sphere?.active) {
        for (let i = 0; i < n; i++) {
          const dx = positions[i * 3] - sphere.x;
          const dy = positions[i * 3 + 1] - sphere.y;
          const dz = positions[i * 3 + 2] - sphere.z;
          penetration = Math.max(penetration, sphere.radius - Math.hypot(dx, dy, dz));
        }
      }
      const planes = this.state.contactPlanes?.get(part.id);
      if (planes?.length) {
        const pinnedMask = part.contact.pinned;
        for (let i = 0; i < n; i += 1) {
          if (pinnedMask[i]) continue;
          const px = positions[i * 3];
          const py = positions[i * 3 + 1];
          const pz = positions[i * 3 + 2];
          for (const plane of planes) {
            const signed = (px - plane.point[0]) * plane.normal[0]
              + (py - plane.point[1]) * plane.normal[1]
              + (pz - plane.point[2]) * plane.normal[2];
            if (signed > penetration) penetration = signed;
          }
        }
      }
      if (this.settings.solver === "tetra") {
        const metrics = part.engine.x.tet_metrics_ptr();
        const values = new Float32Array(part.engine.x.memory.buffer, metrics, 8);
        // metrics[2] is the solver's exact max |position - target| and works
        // for both the shared anchor targets and the localized Tina targets.
        lag = Math.max(lag, values[2]);
        volumeNumerator += values[5] * part.cage.restVolume;
        volumeDenominator += part.cage.restVolume;
        worstTet = worstTet == null ? values[1] : Math.min(worstTet, values[1]);
        rollbacks += values[3] + values[4];
      } else {
        for (let i = 0; i < n; i++) {
          const dx = positions[i * 3] - points[i * 3];
          const dy = positions[i * 3 + 1] - (points[i * 3 + 1] + driver.anchorY);
          const dz = positions[i * 3 + 2] - (points[i * 3 + 2] + driver.anchorZ);
          lag = Math.max(lag, Math.hypot(dx, dy, dz));
        }
      }
    }
    const volume = this.settings.solver === "tetra" ? volumeNumerator / volumeDenominator : null;
    const record = {
      lag,
      penetration: Math.max(0, penetration),
      volume,
      worstTet,
      rollbacks,
      tick: this.state.tick,
    };
    this.state.history.push(record);
    if (this.state.history.length > MAX_HISTORY) this.state.history.shift();
    this.latest = record;
  }

  refreshPositions() {
    for (const part of this.parts) {
      part.positionAttr.array.set(part.cagePositions);
      part.positionAttr.needsUpdate = true;
      part.mesh.geometry.computeVertexNormals();
      part.mesh.geometry.computeBoundingSphere();
      part.wire.geometry.computeBoundingSphere();
      const sphere = this.state.colliders.get(part.id);
      const visible = Boolean(sphere?.active) && this.settings.motion === "pinch";
      part.pinchVisual.visible = visible;
      if (visible) {
        part.pinchVisual.position.set(sphere.x, sphere.y, sphere.z);
        part.pinchVisual.scale.setScalar(sphere.radius);
      }
      this.updateContactVisual(part);
    }
    if (this.settings.body !== "block" && this.wholeSkin) {
      this.applyWholeSkin();
      this.updateWholeSkinNormals();
    }
    if (this.settings.body !== "block" && this.thighField) {
      this.applyThighField();
      this.updateThighNormals();
    }
  }

  /** Place the whole-organ contact pads on their current local-frame planes. */
  updateContactVisual(part) {
    const visual = part.contactVisual;
    if (!visual) return;
    const motion = this.settings.motion;
    const planes = (motion === "press" || motion === "grip")
      ? this.state.contactPlanes?.get(part.id) ?? [] : [];
    const frame = part.contact;
    visual.visible = Boolean(frame && planes.length);
    if (!frame) return;
    const press = motion === "press";
    const u = new THREE.Vector3(...(press ? frame.e1 : frame.e2));
    const v = new THREE.Vector3(...(press ? frame.e2 : frame.axis));
    const width = (press ? frame.e1Extent : frame.e2Extent) * 1.35;
    const height = (press ? frame.e2Extent : frame.axisExtent) * 1.35;
    for (let i = 0; i < part.contactPads.length; i += 1) {
      const pad = part.contactPads[i];
      const plane = planes[i];
      if (!plane) { pad.visible = false; continue; }
      pad.visible = true;
      const normal = new THREE.Vector3(...plane.normal);
      pad.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(u, v, normal));
      // Lift the display pad 0.6 mm off the contact plane so the skin and the
      // pad do not z-fight; the solver keeps its exact 1 um slop.
      pad.position.set(
        plane.point[0] + plane.normal[0] * 0.0006,
        plane.point[1] + plane.normal[1] * 0.0006,
        plane.point[2] + plane.normal[2] * 0.0006,
      );
      pad.scale.set(width, height, 1);
    }
  }

  updatePlatePosition() {
    if (this.plate) this.plate.position.x = this.driverAt(Math.max(0, this.state.tick - 1)).plateX;
  }

  // ---------------------------------------------------------------- frames ----

  frame(now) {
    if (this.disposed) return;
    if (!this.root.isConnected) {
      this.dispose();
      return;
    }
    this.request = requestAnimationFrame(this.frame);
    const delta = Math.min(0.1, (now - (this.previousNow ?? now)) / 1000);
    this.previousNow = now;
    this.state.frames += 1;
    if (now - this.state.fpsTime >= 500) {
      this.state.fps = (this.state.frames * 1000) / (now - this.state.fpsTime);
      this.state.frames = 0;
      this.state.fpsTime = now;
    }
    if (this.state.playing && this.state.ready && !this.state.failed) {
      this.accumulator = (this.accumulator ?? 0) + delta;
      let steps = 0;
      // Up to 0.1 s (12 fixed ticks) per animation frame: a slow software
      // WebGL frame still advances the 120 Hz clock close to real time.
      while (this.accumulator >= DT && steps < 12) {
        this.advance();
        this.accumulator -= DT;
        steps += 1;
      }
      if (steps) {
        this.refreshPositions();
        this.updatePlatePosition();
      }
      if (this.accumulator > DT * 12) this.accumulator = 0;
    }
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
    if (now - this.state.lastStats > 120) this.refreshStats();
  }

  refreshStats() {
    const state = this.state;
    if (!this.latest) return;
    const ms = state.msHistory;
    const sorted = [...ms].sort((a, b) => a - b);
    const p95 = sorted.length ? sorted[Math.min(sorted.length - 1, Math.ceil(sorted.length * 0.95) - 1)] : 0;
    this.statEls.ms.textContent = `${p95.toFixed(3)} ms`;
    this.statEls.lag.textContent = `${(this.latest.lag * 1000).toFixed(1)} mm`;
    this.statEls.volume.textContent =
      this.latest.volume == null ? "—" : `${((this.latest.volume - 1) * 100).toFixed(2)} %`;
    this.statEls.worstTet.textContent = this.latest.worstTet == null ? "—" : this.latest.worstTet.toFixed(3);
    this.statEls.penetration.textContent = `${(this.latest.penetration * 1000).toFixed(1)} mm`;
    this.statEls.rollbacks.textContent = String(this.latest.rollbacks);
    this.statEls.time.textContent = `${(state.tick / RATE).toFixed(2)} s`;
    this.statEls.fps.textContent = `${Math.round(state.fps)} fps`;
    this.dom.traceValue.textContent = `${(this.latest.lag * 1000).toFixed(1)} mm`;
    this.drawTrace();
    state.lastStats = performance.now();
  }

  resizeTrace() {
    const canvas = this.dom.trace;
    if (!canvas) return;
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.max(200, Math.round(canvas.clientWidth || 480));
    const height = 52;
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    canvas.style.height = `${height}px`;
    this.traceRect = { width, height, ratio };
    this.drawTrace();
  }

  drawTrace() {
    const canvas = this.dom.trace;
    if (!canvas) return;
    const context = canvas.getContext("2d");
    const ratio = this.traceRect?.ratio ?? 1;
    const width = canvas.width / ratio;
    const height = canvas.height / ratio;
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, width, height);
    context.fillStyle = "rgba(12, 22, 29, 0.75)";
    context.fillRect(0, 0, width, height);
    context.strokeStyle = "rgba(160, 227, 201, 0.25)";
    context.lineWidth = 1;
    context.beginPath();
    context.moveTo(0, height - 2);
    context.lineTo(width, height - 2);
    context.stroke();
    const history = this.state.history;
    if (!history.length) return;
    const maxLag = Math.max(0.001, ...history.map((entry) => entry.lag));
    context.strokeStyle = "#a0e3c9";
    context.lineWidth = 1.5;
    context.beginPath();
    history.forEach((entry, index) => {
      const x = (index / Math.max(1, MAX_HISTORY - 1)) * width;
      const y = height - 3 - (entry.lag / maxLag) * (height - 8);
      if (index === 0) context.moveTo(x, y);
      else context.lineTo(x, y);
    });
    context.stroke();
  }

  dispose() {
    this.disposed = true;
    cancelAnimationFrame(this.request);
    window.removeEventListener("resize", this.resizeHandler);
    this.resizeObserver?.disconnect();
    if (this.controls) this.controls.dispose();
    if (this.renderer) this.renderer.dispose();
  }
}

globalThis.ForeplayTissueLab = { mountTissueLab };
autoMount();
