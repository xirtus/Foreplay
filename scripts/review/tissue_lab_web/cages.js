/* SPDX-License-Identifier: GPL-3.0-only
 * Persona tissue lab — canonical cages and the matched driver.
 *
 * Geometry is generated from the same definitions as the native benchmark:
 * scripts/persona_tissue_reference.py (fixture) and
 * scripts/cook_persona_tissue_benchmark.py (grid_cage).
 */

const RATE = 120;
const DT = 1 / RATE;
const DEPTH = 0.12;
const HALF = 0.09;
const REST_PLATE_X = DEPTH + 0.03;
const PLATE_SPAN = HALF * 1.5;
const MAX_HISTORY = 480;

const FACE_CORNERS = [
  [1, 2, 3],
  [0, 3, 2],
  [0, 1, 3],
  [0, 2, 1],
];
const EDGE_CORNERS = [
  [0, 1],
  [0, 2],
  [0, 3],
  [1, 2],
  [1, 3],
  [2, 3],
];
const PERMUTATIONS = [
  [0, 1, 2],
  [0, 2, 1],
  [1, 0, 2],
  [1, 2, 0],
  [2, 0, 1],
  [2, 1, 0],
];

const clamp = (value, low, high) => Math.min(high, Math.max(low, value));
const smoothstep = (t) => t * t * (3 - 2 * t);

function signedVolume(points, tet) {
  const a = tet[0] * 3;
  const b = tet[1] * 3;
  const c = tet[2] * 3;
  const d = tet[3] * 3;
  const ux = points[b] - points[a];
  const uy = points[b + 1] - points[a + 1];
  const uz = points[b + 2] - points[a + 2];
  const vx = points[c] - points[a];
  const vy = points[c + 1] - points[a + 1];
  const vz = points[c + 2] - points[a + 2];
  const wx = points[d] - points[a];
  const wy = points[d + 1] - points[a + 1];
  const wz = points[d + 2] - points[a + 2];
  return (ux * (vy * wz - vz * wy) + uy * (vz * wx - vx * wz) + uz * (vx * wy - vy * wx)) / 6;
}

// --------------------------------------------------------------- cages ----

function makeFanCage() {
  const points = [];
  for (const x of [0, DEPTH]) {
    for (const y of [-HALF, HALF]) {
      for (const z of [-HALF, HALF]) points.push(x, y, z);
    }
  }
  points.push(DEPTH / 2, 0, 0);
  const faces = [
    [0, 1, 3, 2],
    [4, 6, 7, 5],
    [0, 4, 5, 1],
    [2, 3, 7, 6],
    [0, 2, 6, 4],
    [1, 5, 7, 3],
  ];
  const tets = [];
  for (const [a, b, c, d] of faces) {
    for (const face of [
      [a, b, c],
      [a, c, d],
    ]) {
      const tet = [8, ...face];
      if (signedVolume(points, tet) < 0) {
        const swap = tet[2];
        tet[2] = tet[3];
        tet[3] = swap;
      }
      tets.push(...tet);
    }
  }
  return { points: new Float32Array(points), tets: new Uint32Array(tets), pins: new Uint32Array([0, 1, 2, 3]) };
}

function makeGridCage(cells) {
  const width = cells + 1;
  const points = new Float32Array(width * width * width * 3);
  const ranges = [
    [0, DEPTH],
    [-HALF, HALF],
    [-HALF, HALF],
  ];
  let cursor = 0;
  for (let x = 0; x < width; x++) {
    for (let y = 0; y < width; y++) {
      for (let z = 0; z < width; z++) {
        points[cursor++] = ranges[0][0] + ((ranges[0][1] - ranges[0][0]) * x) / cells;
        points[cursor++] = ranges[1][0] + ((ranges[1][1] - ranges[1][0]) * y) / cells;
        points[cursor++] = ranges[2][0] + ((ranges[2][1] - ranges[2][0]) * z) / cells;
      }
    }
  }
  const pointId = (x, y, z) => (x * width + y) * width + z;
  const tets = [];
  for (let ox = 0; ox < cells; ox++) {
    for (let oy = 0; oy < cells; oy++) {
      for (let oz = 0; oz < cells; oz++) {
        for (const axes of PERMUTATIONS) {
          const corner = [ox, oy, oz];
          const tet = [pointId(corner[0], corner[1], corner[2])];
          for (const axis of axes) {
            corner[axis] += 1;
            tet.push(pointId(corner[0], corner[1], corner[2]));
          }
          if (signedVolume(points, tet) < 0) {
            const swap = tet[2];
            tet[2] = tet[3];
            tet[3] = swap;
          }
          tets.push(...tet);
        }
      }
    }
  }
  const pins = [];
  for (let i = 0; i < width * width; i++) pins.push(i);
  return { points, tets: new Uint32Array(tets), pins: new Uint32Array(pins) };
}

function boundaryTriangles(tets) {
  const faces = new Map();
  for (let base = 0; base < tets.length; base += 4) {
    for (const corners of FACE_CORNERS) {
      const tri = [
        tets[base + corners[0]],
        tets[base + corners[1]],
        tets[base + corners[2]],
      ];
      const key = [...tri].sort((a, b) => a - b).join(",");
      const entry = faces.get(key);
      if (entry) entry.count += 1;
      else faces.set(key, { tri, count: 1 });
    }
  }
  const out = [];
  for (const entry of faces.values()) if (entry.count === 1) out.push(...entry.tri);
  return new Uint32Array(out);
}

function uniqueEdges(tets) {
  const seen = new Set();
  const out = [];
  for (let base = 0; base < tets.length; base += 4) {
    for (const [a, b] of EDGE_CORNERS) {
      const u = tets[base + a];
      const v = tets[base + b];
      const key = u < v ? `${u},${v}` : `${v},${u}`;
      if (!seen.has(key)) {
        seen.add(key);
        out.push(u, v);
      }
    }
  }
  return new Uint32Array(out);
}

function springWeights(points) {
  const weights = new Float32Array(points.length / 3);
  for (let i = 0; i < weights.length; i++) {
    weights[i] = smoothstep(clamp(points[i * 3] / DEPTH, 0, 1));
  }
  return weights;
}

const cageCache = new Map();

function cageFor(name) {
  if (cageCache.has(name)) return cageCache.get(name);
  let cage;
  if (name === "fan") cage = makeFanCage();
  else if (name === "grid4") cage = makeGridCage(4);
  else cage = makeGridCage(6);
  cage.triangles = boundaryTriangles(cage.tets);
  cage.edges = uniqueEdges(cage.tets);
  cage.weights = springWeights(cage.points);
  cage.pointCount = cage.points.length / 3;
  cage.tetCount = cage.tets.length / 4;
  cageCache.set(name, cage);
  return cage;
}

const LEVELS = [
  { id: "fan", name: "Level 1", detail: "12 tets", cage: "fan", substeps: 1, iterations: 4 },
  { id: "grid4", name: "Level 2", detail: "384 tets", cage: "grid4", substeps: 1, iterations: 4 },
  { id: "grid6", name: "Level 3", detail: "1,296 tets", cage: "grid6", substeps: 1, iterations: 4 },
  { id: "grid6hq", name: "Level 4", detail: "1,296 tets · 2×8", cage: "grid6", substeps: 2, iterations: 8 },
];

const MOTIONS = [
  { id: "bounce", label: "Bounce" },
  { id: "sway", label: "Sway" },
  { id: "squeeze", label: "Squeeze" },
  { id: "matched", label: "Matched 4 s" },
  { id: "pinch", label: "Pinch" },
  { id: "press", label: "Press" },
  { id: "grip", label: "Grip" },
  { id: "run", label: "Run" },
  { id: "swing", label: "Swing" },
];

// --------------------------------------------------------- canonical driver --

/**
 * The canonical 481-sample tissue fixture driver, generated from the same
 * closed form as scripts/persona_tissue_reference.py (120 Hz, 4 s).
 * Kept here as generated ticks so the matched mode needs no fetch.
 */
const MATCHED_DRIVER = (() => {
  const ramp = (tick, start, end) => {
    if (tick <= start) return 0;
    if (tick >= end) return 1;
    const u = (tick - start) / (end - start);
    return u ** 3 * (10 + u * (-15 + 6 * u));
  };
  const anchors = new Float32Array(480);
  const plates = new Float32Array(480);
  for (let tick = 0; tick < 480; tick++) {
    anchors[tick] = 0.08 * (ramp(tick, 30, 96) - ramp(tick, 120, 180));
    plates[tick] =
      DEPTH + 0.03 - (0.03 + 0.2 * DEPTH) * (ramp(tick, 240, 300) - ramp(tick, 360, 420));
  }
  return { anchors, plates };
})();


export {
  RATE, DT, DEPTH, HALF, REST_PLATE_X, PLATE_SPAN, MAX_HISTORY,
  LEVELS, MOTIONS, MATCHED_DRIVER, cageFor,
  makeFanCage, makeGridCage, boundaryTriangles, uniqueEdges, springWeights,
  signedVolume,
};
