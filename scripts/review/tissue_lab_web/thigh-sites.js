// SPDX-License-Identifier: MPL-2.0
//
// thigh-sites.js — upper-thigh soft sites authored directly on MC Tina's body
// skin (no tetrahedral cage).  This is the Phase 4 squishy-field applied to a
// region the current cages do not cover: two geodesic sleeves around the front
// of each upper thigh, each with a thickness map, per-vertex softness weight,
// and a damped vertical jiggle mode.
//
// Gameplay-facing output is a small plain descriptor per thigh:
//
//   { mask, weights, thickness, softness, frequency, damping, ... }
//
//   mask       Uint32Array of compact body-vertex ids (one entry per active vert)
//   weights    Float32Array 0..1 authored geodesic/vertical/medial mask weight
//              (also the jiggle mask that fades to zero at every seam)
//   thickness  Float32Array metres per entry (estimated skin-to-centreline depth)
//   softness   0..1 authored drive gain (1 = softest; 1.0 default)
//   frequency  Hz of the site's damped jiggle oscillator
//   damping    damping ratio zeta
//
// Extra fields (center, side, seed, area, normals, geodesicDistance, radiusM,
// thicknessRefM, thicknessExponent, maxJiggleM, jiggleDirection, stats) are the
// adapter data used by createThighField()/the lab; a gameplay layer can ignore
// them and only persist the six contract fields above.

import {
  smoothstep01,
  thicknessScaledRadius,
  geodesicDistancesFrom,
  SquishySite,
  SquishyField,
} from "./squishy-field.js";

export const THIGH_SITE_DEFAULTS = Object.freeze({
  // Response radius at the reference thickness.  radiusM 0.24 with the
  // typical ~0.074 m thigh depth gives r_eff ~0.26..0.38 m, so the authored
  // mask (not the inner kernel) is what shapes the sleeve.
  radiusM: 0.24,
  thicknessRefM: 0.04,
  thicknessExponent: 0.5,
  thicknessMinRatio: 0.25,
  thicknessMaxRatio: 4,
  // Authored sleeve: geodesic from the front-of-thigh seed, then a soft
  // vertical gate that excludes the glute/hip above 0.835 and the knee below.
  maskRadiusM: 0.24,
  radialFadeM: 0.07,
  yTopM: 0.835,
  yBottomM: 0.50,
  yFadeM: 0.035,
  medialGateM: 0.005,
  medialWindowM: 0.020,
  // Calibration defaults (the lab's Rate/Motion sliders override frequency and
  // drive at runtime; the gameplay descriptor carries the defaults).
  softness: 1.0,
  frequency: 1.8,
  damping: 0.22,
  maxJiggleM: 0.015,
  maxDisplacementM: 0.03,
  jiggleDirection: [0, 1, 0],
  thicknessBinSizeM: 0.02,
  thicknessSmoothPasses: 2,
  thicknessMinM: 0.02,
  thicknessMaxM: 0.12,
});

function normalize3(x, y, z) {
  const length = Math.hypot(x, y, z) || 1;
  return [x / length, y / length, z / length];
}

/** Vertex areas + area-weighted rest normals for the body skin triangle mesh. */
export function bodySkinGeometry(positions, indices, vertexCount = positions.length / 3) {
  const areas = new Float32Array(vertexCount);
  const normals = new Float32Array(vertexCount * 3);
  for (let t = 0; t < indices.length; t += 3) {
    const a = indices[t]; const b = indices[t + 1]; const c = indices[t + 2];
    const ax = positions[a * 3]; const ay = positions[a * 3 + 1]; const az = positions[a * 3 + 2];
    const ux = positions[b * 3] - ax; const uy = positions[b * 3 + 1] - ay; const uz = positions[b * 3 + 2] - az;
    const vx = positions[c * 3] - ax; const vy = positions[c * 3 + 1] - ay; const vz = positions[c * 3 + 2] - az;
    const nx = uy * vz - uz * vy;
    const ny = uz * vx - ux * vz;
    const nz = ux * vy - uy * vx;
    const area = 0.5 * Math.hypot(nx, ny, nz);
    areas[a] += area / 3; areas[b] += area / 3; areas[c] += area / 3;
    normals[a * 3] += nx; normals[a * 3 + 1] += ny; normals[a * 3 + 2] += nz;
    normals[b * 3] += nx; normals[b * 3 + 1] += ny; normals[b * 3 + 2] += nz;
    normals[c * 3] += nx; normals[c * 3 + 1] += ny; normals[c * 3 + 2] += nz;
  }
  for (let i = 0; i < vertexCount; i += 1) {
    const length = Math.hypot(normals[i * 3], normals[i * 3 + 1], normals[i * 3 + 2]) || 1;
    normals[i * 3] /= length; normals[i * 3 + 1] /= length; normals[i * 3 + 2] /= length;
  }
  return { areas, normals };
}

/** Mesh adjacency from triangles (array of neighbour arrays). */
export function bodyAdjacency(indices, vertexCount) {
  const sets = Array.from({ length: vertexCount }, () => new Set());
  for (let t = 0; t < indices.length; t += 3) {
    const a = indices[t]; const b = indices[t + 1]; const c = indices[t + 2];
    sets[a].add(b); sets[a].add(c);
    sets[b].add(a); sets[b].add(c);
    sets[c].add(a); sets[c].add(b);
  }
  return sets.map((set) => Array.from(set));
}

/**
 * Find the left (x > 0) and right (x < 0) upper-thigh front centres by
 * geometry only: among body vertices in the upper-thigh band, prefer the
 * frontmost skin near the middle of the band and the cross-section centre-x.
 */
export function findThighSeeds(positions, options = {}) {
  const { yBandLow = 0.69, yBandHigh = 0.78, yTarget = 0.73, xTarget = 0.085, xMin = 0.03, xMax = 0.16, zMin = 0.02 } = options;
  const count = positions.length / 3;
  const seeds = [];
  for (const side of [1, -1]) {
    let bestIndex = -1; let bestScore = -Infinity;
    for (let i = 0; i < count; i += 1) {
      const x = positions[i * 3]; const y = positions[i * 3 + 1]; const z = positions[i * 3 + 2];
      const sx = side * x;
      if (sx < xMin || sx > xMax || Math.abs(x) > xMax) continue;
      if (y < yBandLow || y > yBandHigh || z <= zMin) continue;
      const score = z - 2 * Math.abs(y - yTarget) - 1.5 * Math.abs(sx - xTarget);
      if (score > bestScore) { bestScore = score; bestIndex = i; }
    }
    if (bestIndex < 0) throw new Error("thigh-sites: no upper-thigh skin centre found on side " + side);
    seeds.push({ side, index: bestIndex, score: bestScore, center: [positions[bestIndex * 3], positions[bestIndex * 3 + 1], positions[bestIndex * 3 + 2]] });
  }
  return seeds;
}

/**
 * Estimate skin-to-centreline thickness for the thigh mask.  The centreline is
 * the per-y slice centroid of the same-side thigh vertices (x/z centroid);
 * thickness = 3D distance from the skin vertex to that slice centroid, clamped
 * and smoothed over mask adjacency.  It is an approximation of skin-to-bone
 * depth (the bundle has no skeleton), not a measured femur distance.
 */
function estimateThickness(positions, side, maskIndices, adjacency, options) {
  const yMin = options.yBottomM; const yMax = options.yTopM;
  const binSize = options.thicknessBinSizeM;
  const binCount = Math.max(1, Math.ceil((yMax - yMin) / binSize));
  const sumX = new Float64Array(binCount); const sumY = new Float64Array(binCount); const sumZ = new Float64Array(binCount);
  const count = new Float64Array(binCount);
  for (let i = 0; i < positions.length / 3; i += 1) {
    const x = positions[i * 3]; const y = positions[i * 3 + 1]; const z = positions[i * 3 + 2];
    if (side * x < 0.005 || side * x > 0.20) continue;
    if (y < yMin || y >= yMax) continue;
    const bin = Math.min(binCount - 1, Math.floor((y - yMin) / binSize));
    sumX[bin] += x; sumY[bin] += y; sumZ[bin] += z; count[bin] += 1;
  }
  const centre = new Float64Array(binCount * 3); const centreValid = new Uint8Array(binCount);
  for (let b = 0; b < binCount; b += 1) {
    if (count[b] > 0) {
      centreValid[b] = 1;
      centre[b * 3] = sumX[b] / count[b]; centre[b * 3 + 1] = sumY[b] / count[b]; centre[b * 3 + 2] = sumZ[b] / count[b];
    }
  }
  const raw = new Float32Array(maskIndices.length);
  for (let m = 0; m < maskIndices.length; m += 1) {
    const v = maskIndices[m];
    const y = positions[v * 3 + 1];
    let bin = Math.min(binCount - 1, Math.max(0, Math.floor((y - yMin) / binSize)));
    if (!centreValid[bin]) {
      let best = -1;
      for (let d = 1; d < binCount && best < 0; d += 1) {
        if (bin - d >= 0 && centreValid[bin - d]) best = bin - d;
        else if (bin + d < binCount && centreValid[bin + d]) best = bin + d;
      }
      if (best < 0) { raw[m] = options.thicknessRefM; continue; }
      bin = best;
    }
    const cx = centre[bin * 3]; const cy = centre[bin * 3 + 1]; const cz = centre[bin * 3 + 2];
    const t = Math.hypot(positions[v * 3] - cx, positions[v * 3 + 1] - cy, positions[v * 3 + 2] - cz);
    raw[m] = Math.min(options.thicknessMaxM, Math.max(options.thicknessMinM, t));
  }
  // Laplacian smoothing of thickness over the mask (zero-extension average).
  const local = new Int32Array(positions.length / 3).fill(-1);
  for (let m = 0; m < maskIndices.length; m += 1) local[maskIndices[m]] = m;
  let thickness = raw;
  for (let pass = 0; pass < options.thicknessSmoothPasses; pass += 1) {
    const next = new Float32Array(thickness.length);
    for (let m = 0; m < maskIndices.length; m += 1) {
      let sum = 0; let n = 0;
      const neighbours = adjacency[maskIndices[m]];
      for (let k = 0; k < neighbours.length; k += 1) {
        const q = local[neighbours[k]];
        if (q >= 0) { sum += thickness[q]; n += 1; }
      }
      next[m] = n > 0 ? 0.5 * thickness[m] + 0.5 * (sum / n) : thickness[m];
    }
    thickness = next;
  }
  for (let m = 0; m < thickness.length; m += 1) {
    thickness[m] = Math.min(options.thicknessMaxM, Math.max(options.thicknessMinM, thickness[m]));
  }
  return thickness;
}

function triangleArea(positions, a, b, c) {
  const ax = positions[a * 3]; const ay = positions[a * 3 + 1]; const az = positions[a * 3 + 2];
  const ux = positions[b * 3] - ax; const uy = positions[b * 3 + 1] - ay; const uz = positions[b * 3 + 2] - az;
  const vx = positions[c * 3] - ax; const vy = positions[c * 3 + 1] - ay; const vz = positions[c * 3 + 2] - az;
  const nx = uy * vz - uz * vy; const ny = uz * vx - ux * vz; const nz = ux * vy - uy * vx;
  return 0.5 * Math.hypot(nx, ny, nz);
}

/**
 * Build the two thigh descriptors (left = x > 0 first, matching breast_left).
 * `positions`, `indices` are the MC Tina body skin arrays from the lab bundle.
 */
export function buildThighDescriptors({ positions, indices, adjacency = null, options = {} }) {
  const opts = { ...THIGH_SITE_DEFAULTS, ...options };
  const count = positions.length / 3;
  const adj = adjacency || bodyAdjacency(indices, count);
  const geometry = bodySkinGeometry(positions, indices, count);
  const seeds = findThighSeeds(positions, opts);
  const descriptors = [];
  for (const seed of seeds) {
    const side = seed.side;
    const distances = geodesicDistancesFrom({ positions, adjacency: adj, seed: seed.index });
    const maskIndices = [];
    const weights = [];
    for (let i = 0; i < count; i += 1) {
      const d = distances[i];
      if (!(d < opts.maskRadiusM)) continue;
      const x = positions[i * 3]; const y = positions[i * 3 + 1];
      if (y <= opts.yBottomM || y >= opts.yTopM) continue;
      if (side * x <= opts.medialGateM) continue;
      const radial = smoothstep01((opts.maskRadiusM - d) / opts.radialFadeM);
      const upper = smoothstep01((opts.yTopM - y) / opts.yFadeM);
      const lower = smoothstep01((y - opts.yBottomM) / opts.yFadeM);
      const medial = smoothstep01((side * x - opts.medialGateM) / opts.medialWindowM);
      const w = radial * upper * lower * medial;
      if (w > 0) { maskIndices.push(i); weights.push(w); }
    }
    const thickness = estimateThickness(positions, side, maskIndices, adj, opts);
    const vertexIds = Uint32Array.from(maskIndices);
    const n = vertexIds.length;
    const gd = new Float32Array(n); const area = new Float32Array(n); const normals = new Float32Array(n * 3);
    let thicknessMin = Infinity; let thicknessSum = 0; let thicknessMax = 0;
    let rEffMin = Infinity; let rEffSum = 0; let rEffMax = 0;
    let yMin = Infinity; let yMax = -Infinity;
    for (let m = 0; m < n; m += 1) {
      const v = vertexIds[m];
      gd[m] = distances[v];
      area[m] = geometry.areas[v];
      normals[m * 3] = geometry.normals[v * 3];
      normals[m * 3 + 1] = geometry.normals[v * 3 + 1];
      normals[m * 3 + 2] = geometry.normals[v * 3 + 2];
      const t = thickness[m];
      thicknessMin = Math.min(thicknessMin, t); thicknessMax = Math.max(thicknessMax, t); thicknessSum += t;
      const rEff = thicknessScaledRadius(opts.radiusM, t, {
        thicknessRefM: opts.thicknessRefM,
        thicknessExponent: opts.thicknessExponent,
        thicknessMinRatio: opts.thicknessMinRatio,
        thicknessMaxRatio: opts.thicknessMaxRatio,
      });
      rEffMin = Math.min(rEffMin, rEff); rEffMax = Math.max(rEffMax, rEff); rEffSum += rEff;
      const y = positions[v * 3 + 1]; yMin = Math.min(yMin, y); yMax = Math.max(yMax, y);
    }
    const maskSet = new Set(maskIndices);
    let maskArea = 0; let maskTriangles = 0;
    for (let t = 0; t < indices.length; t += 3) {
      const a = indices[t]; const b = indices[t + 1]; const c = indices[t + 2];
      if (maskSet.has(a) && maskSet.has(b) && maskSet.has(c)) {
        maskArea += triangleArea(positions, a, b, c);
        maskTriangles += 1;
      }
    }
    const descriptor = {
      id: side > 0 ? "thigh_left" : "thigh_right",
      side,
      center: seed.center.slice(),
      seed: seed.index,
      // The six gameplay contract fields.
      mask: vertexIds,
      weights: Float32Array.from(weights),
      thickness,
      softness: opts.softness,
      frequency: opts.frequency,
      damping: opts.damping,
      // Adapter / diagnostics.
      radiusM: opts.radiusM,
      thicknessRefM: opts.thicknessRefM,
      thicknessExponent: opts.thicknessExponent,
      thicknessMinRatio: opts.thicknessMinRatio,
      thicknessMaxRatio: opts.thicknessMaxRatio,
      geodesicDistance: gd,
      area,
      normals,
      maxJiggleM: opts.maxJiggleM,
      maxDisplacementM: opts.maxDisplacementM,
      jiggleDirection: opts.jiggleDirection.slice(),
      maskAreaCm2: maskArea * 1e4,
      maskTriangleCount: maskTriangles,
      maskVertexCount: n,
      thicknessMinM: thicknessMin,
      thicknessMeanM: thicknessSum / n,
      thicknessMaxM: thicknessMax,
      rEffMinM: rEffMin,
      rEffMeanM: rEffSum / n,
      rEffMaxM: rEffMax,
      yMinM: yMin,
      yMaxM: yMax,
    };
    descriptors.push(descriptor);
  }
  return descriptors;
}

/**
 * Build the SquishyField adapter for already-built descriptors and return the
 * helper geometry lists the lab uses to reset positions and recompute normals.
 * `indices` is only used to derive affectedVertices/affectedTriangles.
 */
export function createThighField({ descriptors, indices, vertexCount }) {
  const field = new SquishyField({
    vertexCount,
    maxDisplacementM: Math.max(...descriptors.map((d) => d.maxDisplacementM ?? 0.03)),
  });
  const sites = [];
  for (const d of descriptors) {
    const site = new SquishySite({
      id: d.id,
      vertexIds: d.mask,
      center: d.center,
      geodesicDistance: d.geodesicDistance,
      radiusM: d.radiusM,
      thicknessM: d.thickness,
      thicknessRefM: d.thicknessRefM,
      thicknessExponent: d.thicknessExponent,
      thicknessMinRatio: d.thicknessMinRatio,
      thicknessMaxRatio: d.thicknessMaxRatio,
      area: d.area,
      normals: d.normals,
      depthMask: 0,
      jiggleMask: d.weights,
      volumeMask: 0,
      bulgeWeights: 0,
      flexMask: 0,
      frequencyHz: d.frequency,
      dampingRatio: d.damping,
      maxJiggleM: d.maxJiggleM,
      maxDisplacementM: d.maxDisplacementM,
      jiggleDirection: d.jiggleDirection,
      memoryTimeS: 0,
      plasticYield: 0,
    });
    field.add(site);
    sites.push(site);
  }
  const inMask = new Uint8Array(vertexCount);
  const maskVertices = [];
  for (const d of descriptors) {
    for (let i = 0; i < d.mask.length; i += 1) {
      const v = d.mask[i];
      if (!inMask[v]) { inMask[v] = 1; maskVertices.push(v); }
    }
  }
  const affectedSet = new Set(maskVertices);
  const affectedTriangles = [];
  for (let t = 0; t < indices.length; t += 3) {
    const a = indices[t]; const b = indices[t + 1]; const c = indices[t + 2];
    if (inMask[a] || inMask[b] || inMask[c]) {
      affectedTriangles.push(a, b, c);
      affectedSet.add(a); affectedSet.add(b); affectedSet.add(c);
    }
  }
  return {
    descriptors,
    sites,
    field,
    maskVertices: Uint32Array.from(maskVertices),
    affectedVertices: Uint32Array.from(affectedSet),
    affectedTriangles: Uint32Array.from(affectedTriangles),
  };
}

/**
 * Convenience: detect centres, author masks, build the SquishyField adapter.
 */
export function buildThighField({ positions, indices, adjacency = null, options = {} }) {
  const descriptors = buildThighDescriptors({ positions, indices, adjacency, options });
  return createThighField({ descriptors, indices, vertexCount: positions.length / 3 });
}

/** Small serialisable summary for a descriptor (for a gameplay/authoring API). */
export function thighDescriptorSummary(descriptor) {
  return {
    id: descriptor.id,
    side: descriptor.side,
    center: descriptor.center.slice(),
    seed: descriptor.seed,
    maskVertexCount: descriptor.maskVertexCount,
    maskAreaCm2: descriptor.maskAreaCm2,
    maskTriangleCount: descriptor.maskTriangleCount,
    thicknessMinM: descriptor.thicknessMinM,
    thicknessMeanM: descriptor.thicknessMeanM,
    thicknessMaxM: descriptor.thicknessMaxM,
    rEffMinM: descriptor.rEffMinM,
    rEffMeanM: descriptor.rEffMeanM,
    rEffMaxM: descriptor.rEffMaxM,
    softness: descriptor.softness,
    frequency: descriptor.frequency,
    damping: descriptor.damping,
    maxJiggleM: descriptor.maxJiggleM,
    yMinM: descriptor.yMinM,
    yMaxM: descriptor.yMaxM,
  };
}
