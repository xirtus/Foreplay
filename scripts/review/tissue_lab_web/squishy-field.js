// SPDX-License-Identifier: MPL-2.0
//
// squishy-field.js — Phase 4 "squishy field": an additive, post-skinning
// displacement layer for softer / heterogeneous surfaces (stomach, cellulite,
// legs, marshmallow-scale foam).  It is NOT a second solver and it never writes
// the tetrahedral state: it samples the already-skinned base positions and adds
// a bounded, deterministic normal offset on top.
//
// One site is a geodesic neighbourhood with four authored 0..1 masks:
//
//   depthMask    how much an authored contact press becomes a dent
//   jiggleMask   how much the site's single damped oscillator mode shows
//   volumeMask   per-vertex volume-preservation scalar v (0 foam, 1 incompressible)
//   flexMask     signed two-layer bend / cellulite tether pattern (+1 = inward tether)
//
// Optional `jiggleDirection` (unit-ish vector) turns the jiggle mode into a
// world-space shear/sag vector instead of a normal offset — the thigh sites
// use [0, -1, 0] so the whole sleeve wobbles vertically.  Dent, bulge and flex
// remain normal offsets.  `addJiggleAcceleration(a, dt)` is the external
// velocity-increment boundary for an impulse/bounce/run driver (the same
// shape as the tetra solver's tet_impulse); observeMotion stays the hysteresis
// gated base-motion path.
//
// Plus a separate `bulgeWeights` distribution used to turn displaced dent
// volume into outward bulge volume.  The response radius is scaled by the
// local tissue thickness (distance from skin to core/bone):
//
//   r_eff = radiusM * clamp(thicknessM / thicknessRefM, 0.25, 4) ** exponent
//
// and the compact radial kernel is smoothstep(1 - d_geodesic / r_eff), so both
// the value and slope are zero at the seam (no pop when a mask ends).
//
// There is no allocation in SquishySite.step() or SquishyField.apply().
// Everything is Float32Array state sized once in the constructors, stepped at
// a fixed dt (1/120 s in the lab).  No Math.random, Date, DOM or Web APIs.
//
// See docs/persona/squishy-field.md for the design and the lab integration
// contract, and measure-squishy-field.mjs for the measured prototype.

export const SQUISHY_FIELD_DEFAULTS = Object.freeze({
  thicknessRefM: 0.03,
  thicknessExponent: 0.5,
  thicknessMinRatio: 0.25,
  thicknessMaxRatio: 4,
  frequencyHz: 2.2,
  dampingRatio: 0.25,
  maxDentM: 0.02,
  maxJiggleM: 0.012,
  maxDisplacementM: 0.05,
  // Plastic "memory foam" accepted dent.  memoryTimeS === 0 disables plastic
  // memory entirely: it is the exact "no residual dent" setting.
  plasticYield: 0.35,
  acceptTimeS: 0.04,
  memoryTimeS: 1.2,
  // Motion-jerk exciter hysteresis band (normal base velocity, m/s).
  wakeVelocityMps: 0.08,
  sleepVelocityMps: 0.03,
  jiggleGain: 1,
});

const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
const finite = (v) => (Number.isFinite(v) ? v : 0);

/** C1 quintic-ish smoothstep on [0,1] (zero slope at both ends). */
export function smoothstep01(t) {
  const c = clamp(t, 0, 1);
  return c * c * (3 - 2 * c);
}

/**
 * Thickness-scaled response radius.  A thicker soft layer spreads the dent
 * and the jiggle mode over a wider patch; a thin layer stays local.
 */
export function thicknessScaledRadius(radiusM, thicknessM, options = {}) {
  const ref = options.thicknessRefM ?? SQUISHY_FIELD_DEFAULTS.thicknessRefM;
  const exponent = options.thicknessExponent ?? SQUISHY_FIELD_DEFAULTS.thicknessExponent;
  const minRatio = options.thicknessMinRatio ?? SQUISHY_FIELD_DEFAULTS.thicknessMinRatio;
  const maxRatio = options.thicknessMaxRatio ?? SQUISHY_FIELD_DEFAULTS.thicknessMaxRatio;
  const t = Number.isFinite(thicknessM) && thicknessM > 0 ? thicknessM : ref;
  return radiusM * Math.pow(clamp(t / ref, minRatio, maxRatio), exponent);
}

/**
 * Dijkstra over mesh edges.  `adjacency` is an array (or array-like) of
 * neighbour index lists, exactly like main.js's bodyVertexAdjacency() output.
 * Returns Float64Array of distances in metres (Infinity outside the component).
 */
export function geodesicDistancesFrom({ positions, adjacency, seed }) {
  const count = adjacency.length;
  const distance = new Float64Array(count).fill(Infinity);
  // Binary heap of (distance, vertex) pairs stored as two parallel arrays.
  let heapD = new Float64Array(64);
  let heapV = new Int32Array(64);
  let heapSize = 0;
  const push = (d, v) => {
    if (heapSize === heapD.length) {
      const nd = new Float64Array(heapD.length * 2); nd.set(heapD); heapD = nd;
      const nv = new Int32Array(heapV.length * 2); nv.set(heapV); heapV = nv;
    }
    let i = heapSize++;
    heapD[i] = d; heapV[i] = v;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (heapD[p] <= heapD[i]) break;
      const td = heapD[p]; heapD[p] = heapD[i]; heapD[i] = td;
      const tv = heapV[p]; heapV[p] = heapV[i]; heapV[i] = tv;
      i = p;
    }
  };
  const pop = () => {
    const d = heapD[0]; const v = heapV[0];
    heapSize -= 1;
    if (heapSize > 0) {
      heapD[0] = heapD[heapSize]; heapV[0] = heapV[heapSize];
      let i = 0;
      for (;;) {
        const l = i * 2 + 1; const r = l + 1;
        if (l >= heapSize) break;
        let m = l;
        if (r < heapSize && heapD[r] < heapD[l]) m = r;
        if (heapD[i] <= heapD[m]) break;
        const td = heapD[i]; heapD[i] = heapD[m]; heapD[m] = td;
        const tv = heapV[i]; heapV[i] = heapV[m]; heapV[m] = tv;
        i = m;
      }
    }
    return [d, v];
  };
  distance[seed] = 0;
  push(0, seed);
  while (heapSize > 0) {
    const [current, vertex] = pop();
    if (current > distance[vertex]) continue;
    const neighbours = adjacency[vertex];
    for (let k = 0; k < neighbours.length; k += 1) {
      const nb = neighbours[k];
      if (nb === undefined) continue;
      const dx = positions[nb * 3] - positions[vertex * 3];
      const dy = positions[nb * 3 + 1] - positions[vertex * 3 + 1];
      const dz = positions[nb * 3 + 2] - positions[vertex * 3 + 2];
      const candidate = current + Math.sqrt(dx * dx + dy * dy + dz * dz);
      if (candidate < distance[nb]) {
        distance[nb] = candidate;
        push(candidate, nb);
      }
    }
  }
  return distance;
}

/**
 * Authoring helper: run a geodesic Dijkstra from `seedIndex` and return the
 * compact mask (indices inside radiusM, their geodesic distance, and a
 * seam-safe authored weight).  The weight uses a squared-normalised distance
 * so the boundary value and slope are zero:
 *
 *   weight = smoothstep((1 - d / radiusM) / fade)
 *
 * With fade = 1 and vertex spacing <= radius/24, a vertex adjacent to the
 * outside seam has weight <= 0.02 (see the measurement harness).  The
 * squared-normalised form used earlier failed that bound (0.034 at a diagonal
 * boundary neighbour), so the linear-distance fade is deliberate.
 */
export function buildGeodesicFieldMask({
  positions,
  adjacency,
  seedIndex,
  radiusM,
  fade = 1,
  distances = null,
}) {
  const distance = distances ?? geodesicDistancesFrom({ positions, adjacency, seed: seedIndex });
  const indices = [];
  const distancesOut = [];
  const weights = [];
  const safeFade = fade > 0 ? fade : 1;
  for (let i = 0; i < distance.length; i += 1) {
    const d = distance[i];
    if (!(d < radiusM)) continue;
    const q = d / radiusM;
    const w = smoothstep01((1 - q) / safeFade);
    indices.push(i);
    distancesOut.push(d);
    weights.push(w);
  }
  return {
    indices: Uint32Array.from(indices),
    distance: Float32Array.from(distancesOut),
    weight: Float32Array.from(weights),
  };
}

const maskArray = (value, n, sign) => {
  if (value === undefined || value === null) {
    const out = new Float32Array(n);
    out.fill(sign);
    return out;
  }
  const out = new Float32Array(n);
  const isArray = typeof value !== "number";
  for (let i = 0; i < n; i += 1) {
    const v = isArray ? value[i] : value;
    out[i] = Number.isFinite(v) ? v : 0;
  }
  return out;
};

/**
 * One authored squishy site.  Local index i runs over vertexIds.length; all
 * compact arrays are indexed by i.  The site owns:
 *   - one scalar jiggle oscillator (q, qv) with a hysteresis-gated motion jerk
 *     input (observeMotion), damped frequency f and ratio zeta;
 *   - per-vertex plastic accepted dent (a_i), plasticYield / acceptTimeS and
 *     memoryTimeS (recovery, exp decay; 0 disables memory);
 *   - per-vertex authored Depth / Jiggle / Volume / Flex masks;
 *   - per-vertex area and unit outward normals for volume accounting.
 *
 * Step order per tick: oscillator closed-form update, plastic update, dent =
 * max(elastic, plastic), dent volume -> normalized bulge, one normal offset per
 * vertex, clamp to maxDisplacementM.  The site deliberately has no tangential
 * component; it is a field of normal displacements on top of the skinned base.
 */
export class SquishySite {
  constructor(options) {
    const d = SQUISHY_FIELD_DEFAULTS;
    const {
      id = "site",
      vertexIds,
      center,
      geodesicDistance,
      radiusM,
      area,
      normals,
      thicknessM = d.thicknessRefM,
      thicknessRefM = d.thicknessRefM,
      thicknessExponent = d.thicknessExponent,
      thicknessMinRatio = d.thicknessMinRatio,
      thicknessMaxRatio = d.thicknessMaxRatio,
      depthMask,
      jiggleMask,
      volumeMask,
      bulgeWeights,
      flexMask,
      frequencyHz = d.frequencyHz,
      dampingRatio = d.dampingRatio,
      maxDentM = d.maxDentM,
      maxJiggleM = d.maxJiggleM,
      jiggleDirection = null,
      maxDisplacementM = d.maxDisplacementM,
      plasticYield = d.plasticYield,
      acceptTimeS = d.acceptTimeS,
      memoryTimeS = d.memoryTimeS,
      wakeVelocityMps = d.wakeVelocityMps,
      sleepVelocityMps = d.sleepVelocityMps,
      jiggleGain = d.jiggleGain,
    } = options;
    if (!vertexIds || !center || !geodesicDistance || !area || !normals || !(radiusM > 0)) {
      throw new Error("SquishySite needs vertexIds, center, geodesicDistance, area, normals and radiusM.");
    }
    const n = vertexIds.length;
    if (geodesicDistance.length !== n || area.length !== n || normals.length !== n * 3) {
      throw new Error("SquishySite compact arrays must all have vertexIds.length entries.");
    }
    this.id = id;
    this.n = n;
    this.vertexIds = vertexIds instanceof Uint32Array ? vertexIds : Uint32Array.from(vertexIds);
    this.center = Float32Array.from(center);
    this.radiusM = radiusM;
    this.thicknessRefM = thicknessRefM;
    this.thicknessExponent = thicknessExponent;
    this.thicknessMinRatio = thicknessMinRatio;
    this.thicknessMaxRatio = thicknessMaxRatio;
    this.area = Float32Array.from(area);
    this.normals = Float32Array.from(normals);
    this.geodesicDistance = Float32Array.from(geodesicDistance);
    this.depthMask = maskArray(depthMask, n, 1);
    this.jiggleMask = maskArray(jiggleMask, n, 1);
    this.volumeMask = maskArray(volumeMask, n, 0);
    this.flexMask = maskArray(flexMask, n, 0);
    this.bulgeWeights = maskArray(bulgeWeights, n, 0);

    this.frequencyHz = frequencyHz;
    this.dampingRatio = clamp(dampingRatio, 0, 0.999);
    this.maxDentM = maxDentM;
    this.maxJiggleM = maxJiggleM;
    this.maxDisplacementM = maxDisplacementM;
    if (jiggleDirection && jiggleDirection.length >= 3) {
      const dx = Number(jiggleDirection[0]); const dy = Number(jiggleDirection[1]); const dz = Number(jiggleDirection[2]);
      const length = Math.hypot(dx, dy, dz);
      this.jiggleDirection = length > 1e-9 ? Float32Array.from([dx / length, dy / length, dz / length]) : null;
    } else {
      this.jiggleDirection = null;
    }
    this.plasticYield = clamp(plasticYield, 0, 1);
    this.acceptTimeS = Math.max(0, acceptTimeS);
    this.memoryTimeS = Math.max(0, memoryTimeS);
    this.wakeVelocityMps = wakeVelocityMps;
    this.sleepVelocityMps = sleepVelocityMps;
    this.jiggleGain = jiggleGain;

    // Static response kernel from thickness-scaled geodesic distance.
    this.effectiveRadiusM = new Float32Array(n);
    this.falloff = new Float32Array(n);
    this.areaTotal = 0;
    for (let i = 0; i < n; i += 1) {
      const th = typeof thicknessM === "number" ? thicknessM : thicknessM[i];
      const r = thicknessScaledRadius(radiusM, th, {
        thicknessRefM,
        thicknessExponent,
        thicknessMinRatio,
        thicknessMaxRatio,
      });
      this.effectiveRadiusM[i] = r;
      this.falloff[i] = smoothstep01(1 - this.geodesicDistance[i] / r);
      this.areaTotal += this.area[i];
    }

    // Normalized outward-bulge distribution.  The per-vertex volume scalar
    // volumeMask (0 compressible .. 1 incompressible) weights the *removed*
    // dent volume; the authored bulgeWeights shape only distributes the
    // resulting outward volume.  Keeping them separate is what makes a
    // uniform v actually scale the bulge instead of cancelling out.
    this.bulgeDensity = new Float32Array(n);
    let bulgeDen = 0;
    for (let i = 0; i < n; i += 1) {
      const b = this.bulgeWeights[i];
      this.bulgeDensity[i] = b;
      bulgeDen += this.area[i] * b;
    }
    this.bulgeDen = bulgeDen;

    // Dynamic state, all preallocated.
    this.time = 0;
    this.pressDepthM = 0;
    this.flexAmplitudeM = 0;
    this.plastic = new Float32Array(n);
    this.dent = new Float32Array(n);
    this.delta = new Float32Array(n * 3);
    this.jigglePosition = 0;
    this.jiggleVelocity = 0;
    this.armed = false;
    this.lastNormalVelocity = 0;
    this.wakeCount = 0;
    this.sleepCount = 0;
    this.dentVolumeM3 = 0;
    this.volumeTargetM3 = 0;
    this.bulgeVolumeM3 = 0;
    this.maxDentMNow = 0;
    this.clampedVertices = 0;
  }

  /** Set the current authored contact press depth (metres, clamped). */
  setPressDepth(metres) {
    this.pressDepthM = clamp(finite(metres), 0, this.maxDentM);
  }

  /** Set the signed cellulite flex amplitude (metres).  +F lexes inward as authored. */
  setFlexAmplitude(metres) {
    const limit = this.maxDentM;
    this.flexAmplitudeM = clamp(finite(metres), -limit, limit);
  }

  /**
   * Feed the skinned base's normal velocity at the site's front node (m/s).
   * A normal-velocity *change* is a jerk and kicks the oscillator; the gate is
   * hysteresis: wake at |v| >= wakeVelocityMps, stay awake until
   * |v| < sleepVelocityMps.  Constant velocity (no jerk) does not pump energy.
   */
  observeMotion(normalVelocityMps) {
    if (!Number.isFinite(normalVelocityMps)) return;
    const v = normalVelocityMps;
    const speed = Math.abs(v);
    if (!this.armed) {
      if (speed >= this.wakeVelocityMps) {
        this.armed = true;
        this.wakeCount += 1;
      }
    } else if (speed < this.sleepVelocityMps) {
      this.armed = false;
      this.sleepCount += 1;
    }
    if (this.armed) {
      const dv = v - this.lastNormalVelocity;
      this.jiggleVelocity += -dv * this.jiggleGain;
      const limit = this.maxJiggleM * 2 * Math.PI * this.frequencyHz * 4;
      this.jiggleVelocity = clamp(this.jiggleVelocity, -limit, limit);
    }
    this.lastNormalVelocity = v;
  }

  /**
   * External acceleration on the single jiggle mode (`qv += a * dt`), the
   * field counterpart of tet_impulse.  The lab's thigh Bounce/Run driver uses
   * this; it bypasses the base-motion hysteresis gate on purpose.
   */
  addJiggleAcceleration(accelerationMps2, dt) {
    if (!Number.isFinite(accelerationMps2) || !(dt > 0) || !Number.isFinite(dt)) return;
    const limit = this.maxJiggleM * 2 * Math.PI * this.frequencyHz * 4;
    this.jiggleVelocity = clamp(this.jiggleVelocity + accelerationMps2 * dt, -limit, limit);
  }

  /** Advance state one fixed tick and rebuild `delta` (compact n*3). */
  step(dt) {
    if (!(dt > 0) || !Number.isFinite(dt)) return;
    this.time += dt;

    // --- single damped oscillator, exact closed-form step -----------------
    const omega = 2 * Math.PI * this.frequencyHz;
    const zeta = this.dampingRatio;
    const a = zeta * omega;
    const wd = omega * Math.sqrt(1 - zeta * zeta);
    const q0 = this.jigglePosition;
    const v0 = this.jiggleVelocity;
    if (wd > 1e-9) {
      const decay = Math.exp(-a * dt);
      const c = Math.cos(wd * dt);
      const s = Math.sin(wd * dt);
      const A = q0;
      const B = (v0 + a * A) / wd;
      this.jigglePosition = decay * (A * c + B * s);
      this.jiggleVelocity = decay * ((B * wd - a * A) * c + (-A * wd - a * B) * s);
    } else {
      const decay = Math.exp(-omega * dt);
      this.jigglePosition = q0 * decay;
      this.jiggleVelocity = (v0 - omega * q0) * decay;
    }
    if (!Number.isFinite(this.jigglePosition) || !Number.isFinite(this.jiggleVelocity)) {
      this.jigglePosition = 0; this.jiggleVelocity = 0;
    }
    const maxJ = this.maxJiggleM;
    if (this.jigglePosition > maxJ) { this.jigglePosition = maxJ; this.jiggleVelocity = 0; }
    else if (this.jigglePosition < -maxJ) { this.jigglePosition = -maxJ; this.jiggleVelocity = 0; }

    // --- plastic accepted dent + total dent ------------------------------
    const press = this.pressDepthM;
    const hasPress = press > 0;
    const memory = this.memoryTimeS;
    const hasMemory = memory > 0;
    const alpha = hasPress && hasMemory
      ? (this.acceptTimeS > 0 ? 1 - Math.exp(-dt / this.acceptTimeS) : 1)
      : 0;
    const decay = hasMemory ? Math.exp(-dt / memory) : 0;
    const yieldFactor = hasMemory ? this.plasticYield : 0;

    let dentVolume = 0;
    let volumeTarget = 0;
    let maxDent = 0;
    const n = this.n;
    for (let i = 0; i < n; i += 1) {
      const e = press * this.depthMask[i] * this.falloff[i];
      let p = this.plastic[i];
      if (hasMemory) {
        if (hasPress) {
          p += (yieldFactor * e - p) * alpha;
        } else {
          p *= decay;
        }
        if (!(p > 0)) p = 0;
      } else {
        p = 0;
      }
      this.plastic[i] = p;
      const dent = e > p ? e : p;
      this.dent[i] = dent;
      dentVolume += this.area[i] * dent;
      volumeTarget += this.area[i] * dent * this.volumeMask[i];
      if (dent > maxDent) maxDent = dent;
    }
    this.dentVolumeM3 = dentVolume;
    this.volumeTargetM3 = volumeTarget;
    this.maxDentMNow = maxDent;

    // --- one normal offset per vertex + normalized volume bulge -----------
    const q = this.jigglePosition;
    const flex = this.flexAmplitudeM;
    const bulgeDen = this.bulgeDen;
    const hasBulge = bulgeDen > 1e-30 && volumeTarget > 0;
    let bulgeVolume = 0;
    let clamped = 0;
    const maxDisplacement = this.maxDisplacementM;
    const jiggleDir = this.jiggleDirection;
    if (!jiggleDir) {
      // Original normal-offset path (kept byte-for-byte so the Phase 4 gates
      // and digest do not move): dent + modal normal jiggle + flex + bulge.
      for (let i = 0; i < n; i += 1) {
        const fo = this.falloff[i];
        let un = -this.dent[i]
          + q * this.jiggleMask[i] * fo
          - flex * this.flexMask[i] * fo;
        if (hasBulge) {
          const b = volumeTarget * this.bulgeDensity[i] / bulgeDen;
          un += b;
          bulgeVolume += this.area[i] * b;
        }
        if (un > maxDisplacement) { un = maxDisplacement; clamped += 1; }
        else if (un < -maxDisplacement) { un = -maxDisplacement; clamped += 1; }
        const j = i * 3;
        this.delta[j] = this.normals[j] * un;
        this.delta[j + 1] = this.normals[j + 1] * un;
        this.delta[j + 2] = this.normals[j + 2] * un;
      }
    } else {
      // Directional jiggle mode: the modal amplitude is a world-space vector
      // (e.g. vertical sag/bounce for thighs), everything else stays normal.
      const jx = jiggleDir[0]; const jy = jiggleDir[1]; const jz = jiggleDir[2];
      for (let i = 0; i < n; i += 1) {
        const fo = this.falloff[i];
        const jig = q * this.jiggleMask[i] * fo;
        let un = -this.dent[i] - flex * this.flexMask[i] * fo;
        if (hasBulge) {
          const b = volumeTarget * this.bulgeDensity[i] / bulgeDen;
          un += b;
          bulgeVolume += this.area[i] * b;
        }
        if (un > maxDisplacement) { un = maxDisplacement; clamped += 1; }
        else if (un < -maxDisplacement) { un = -maxDisplacement; clamped += 1; }
        const j = i * 3;
        let dx = this.normals[j] * un + jx * jig;
        let dy = this.normals[j + 1] * un + jy * jig;
        let dz = this.normals[j + 2] * un + jz * jig;
        const len = Math.sqrt(dx * dx + dy * dy + dz * dz);
        if (len > maxDisplacement) {
          const scale = maxDisplacement / len;
          dx *= scale; dy *= scale; dz *= scale;
          clamped += 1;
        }
        this.delta[j] = dx; this.delta[j + 1] = dy; this.delta[j + 2] = dz;
      }
    }
    this.bulgeVolumeM3 = bulgeVolume;
    this.clampedVertices = clamped;
  }

  /** Return the site to its authored rest state (zeros all dynamic state). */
  reset() {
    this.time = 0;
    this.pressDepthM = 0;
    this.flexAmplitudeM = 0;
    this.plastic.fill(0);
    this.dent.fill(0);
    this.delta.fill(0);
    this.jigglePosition = 0;
    this.jiggleVelocity = 0;
    this.armed = false;
    this.lastNormalVelocity = 0;
    this.wakeCount = 0;
    this.sleepCount = 0;
    this.dentVolumeM3 = 0;
    this.volumeTargetM3 = 0;
    this.bulgeVolumeM3 = 0;
    this.maxDentMNow = 0;
    this.clampedVertices = 0;
  }

  /** Add this site's compact displacement to a full-mesh n*3 Float32Array. */
  accumulate(out) {
    const n = this.n;
    const ids = this.vertexIds;
    const delta = this.delta;
    for (let i = 0; i < n; i += 1) {
      const j = i * 3;
      const k = ids[i] * 3;
      out[k] += delta[j];
      out[k + 1] += delta[j + 1];
      out[k + 2] += delta[j + 2];
    }
  }
}

/**
 * A thin container for several sites.  step(dt) advances each site then
 * rebuilds one full-mesh additive displacement buffer; apply() writes
 * base + displacement.  The vector sum is clamped to maxDisplacementM per
 * vertex (in case overlapping sites add).  No allocation occurs after the
 * constructor.
 */
export class SquishyField {
  constructor({ vertexCount, maxDisplacementM = SQUISHY_FIELD_DEFAULTS.maxDisplacementM }) {
    this.vertexCount = vertexCount;
    this.maxDisplacementM = maxDisplacementM;
    this.sites = [];
    this.delta = new Float32Array(vertexCount * 3);
    this.clampedVertices = 0;
  }

  add(site) {
    this.sites.push(site);
    return site;
  }

  reset() {
    for (let s = 0; s < this.sites.length; s += 1) this.sites[s].reset();
    this.delta.fill(0);
    this.clampedVertices = 0;
  }

  step(dt) {
    for (let s = 0; s < this.sites.length; s += 1) this.sites[s].step(dt);
    this.delta.fill(0);
    for (let s = 0; s < this.sites.length; s += 1) this.sites[s].accumulate(this.delta);
    const limit = this.maxDisplacementM;
    const delta = this.delta;
    let clamped = 0;
    for (let v = 0; v < this.vertexCount; v += 1) {
      const j = v * 3;
      const x = delta[j]; const y = delta[j + 1]; const z = delta[j + 2];
      const len2 = x * x + y * y + z * z;
      if (len2 > limit * limit) {
        const s = limit / Math.sqrt(len2);
        delta[j] = x * s; delta[j + 1] = y * s; delta[j + 2] = z * s;
        clamped += 1;
      }
    }
    this.clampedVertices = clamped;
  }

  /** out = base + field displacement.  out may alias base. */
  apply(base, out = base) {
    const d = this.delta;
    const n = this.vertexCount * 3;
    for (let k = 0; k < n; k += 1) out[k] = base[k] + d[k];
  }
}
