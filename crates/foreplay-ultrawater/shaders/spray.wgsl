// Generated from Ultra Water (MIT, (c) 2026 Humpalumps) src/water/Spray.js SPRAY_WGSL
// by tools/extract-shaders.mjs. Do not edit by hand: change the generator or port the change.
const PI: f32 = 3.14159265359;
const TWO_PI: f32 = 6.28318530718;
const N_TEX: f32 = 256.0;
const CAUSTIC_L: f32 = 12.0;
const CAUSTIC_TEXELS_PER_M: f32 = 42.6666667; // 512 / 12

struct WaterShared {
  viewProj: mat4x4f,            // 0
  invViewProj: mat4x4f,         // 16
  viewMat: mat4x4f,             // 32
  projMat: mat4x4f,             // 48
  invProjMat: mat4x4f,          // 64
  camWorld: mat4x4f,            // 80
  reflMatrix: mat4x4f,          // 96
  sunShadowMatrix: mat4x4f,     // 112
  floatShadowMatrix: mat4x4f,   // 128
  camPosTime: vec4f,            // 144: xyz = camPos, w = time
  camFwdSide: vec4f,            // 148: xyz = camForward, w = camSide
  resolutionNearFar: vec4f,     // 152: xy = res, z = near, w = far
  sunDirBias: vec4f,            // 156: xyz = sunDir, w = sunShadowBias
  sunColorFloatBias: vec4f,     // 160: xyz = sunColor, w = floatShadowBias
  cascadeLengths: vec4f,        // 164: [600, 85, 12, 2.1]
  shoreWave: vec4f,             // 168: amplitude, wavelength, speed, steepness
  shoreParams: vec4f,           // 172: shoreExtent, windSpeed, swellDir.x, swellDir.y
  waveDampGrid: vec4f,          // 176: dampSwell, dampChop, gridScale, cellStep
  absorptionSkyLod: vec4f,      // 180: xyz = absorption, w = skyMaxLod
  scatterGlint: vec4f,          // 184: xyz = scatterColor, w = glint
  foamTintCaustic: vec4f,       // 188: xyz = foamTint, w = causticStrength
  sssParams: vec4f,             // 192: peak, view, shadow, debugMode
  foamParams: vec4f,            // 196: bias, scale, shoreBand, brightness
  rockParams: vec4f,            // 200: heroRock x, z, radius, impact flag (-1 inland)
  opticsParams: vec4f,          // 204: roughness, refraction, reflDistort, fogDensity
  sprayParams: vec4f,           // 208: amount, size, maxDist, pxScale
  underParams: vec4f,           // 212: scattering, shafts, shaftRange, meniscus
  underFlags: vec4f,            // 216: fully submerged depth or zero, frameMod64, nearSurface, reflection active
  impacts: array<vec4f, 8>,     // 220..252: x, z, age, amplitude
  impactSizes: array<vec4f, 2>, // 252..260: 8 splash radii packed in 2 vec4f

  jet: vec4f,                   // enabled, speed, forward.xz
  jetTrack: array<vec4f, 33>,   // world xz, weighted forward
  jetNozzle: array<vec4f, 17>,  // nozzle xz, height, power
  jetAttitude: array<vec4f, 17>, // heading xz, forward.y, right.y

};

fn modPos(a: f32, b: f32) -> f32 {
  return a - b * floor(a / b);
}

fn linearDepthRZ(d: f32, nearP: f32, farP: f32) -> f32 {
  return (nearP * farP) / max(nearP + d * (farP - nearP), 1e-6);
}

// A camera above a trough can still cross the flat mirror's cutoff.
// Fade its premultiplied contribution to sky as the eye reaches that plane.
fn planarFade(eyeHeight: f32) -> f32 {
  return smoothstep(0.02, 0.55, eyeHeight);
}

// Distance through low-lying sea spray. Near the lens the air stays
// clear. Share the same extinction curve on both sides of the beach.
fn marineMist(d: f32, density: f32) -> f32 {
  return 1.0 - exp(-max(d - 6.0, 0.0) * density * (0.32 + 0.68 * smoothstep(6.0, 105.0, d)));
}

// Light scattered into a view ray by sea spray. A directional sun term
// and diffuse skylight keep individual cloud silhouettes out of the fog.
fn marineLight(dir: vec3f, sunDir: vec3f, sun: vec3f, sky: vec3f) -> vec3f {
  let alignment = clamp(dot(dir, sunDir), 0.0, 1.0);
  let forward = 0.15 / (1.15 - alignment);
  return sky * vec3f(0.82, 0.95, 1.04) + sun * (0.027 + 0.26 * forward * forward);
}

fn hash12(p: vec2f) -> f32 {
  var p3 = fract(vec3f(p.x, p.y, p.x) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

fn vnoise(p: vec2f) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(hash12(i), hash12(i + vec2f(1.0, 0.0)), u.x),
    mix(hash12(i + vec2f(0.0, 1.0)), hash12(i + vec2f(1.0, 1.0)), u.x),
    u.y
  );
}


@group(0) @binding(0) var<uniform> u_w: WaterShared;
@group(0) @binding(1) var linRepSmp: sampler;
@group(0) @binding(2) var linClampSmp: sampler;
@group(0) @binding(3) var dispArray: texture_2d_array<f32>;
@group(0) @binding(4) var shoreTex: texture_2d<f32>;
@group(0) @binding(5) var travelTex: texture_2d<f32>;
@group(0) @binding(6) var surfTex: texture_2d<f32>;
@group(0) @binding(7) var skyCube: texture_cube<f32>;
@group(0) @binding(8) var rockField: texture_2d_array<f32>;
@group(0) @binding(9) var<storage, read> emitBuf: array<vec4f>;
@group(0) @binding(10) var<storage, read> rockBuf: array<vec4f>;

@group(1) @binding(0) var sceneDepthTex: texture_depth_2d;


fn shoreSample(xz: vec2f) -> vec4f {
  let uv = xz / u_w.shoreParams.x + 0.5;
  if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0))) { return vec4f(-60.0, 1e4, 0.0, 0.0); }
  return textureSampleLevel(shoreTex, linClampSmp, uv, 0.0);
}

fn travelSample(xz: vec2f) -> vec4f {
  let uv = xz / u_w.shoreParams.x + 0.5;
  if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0))) { return vec4f(0.0); }
  return textureSampleLevel(travelTex, linClampSmp, uv, 0.0);
}

fn surfSample(xz: vec2f) -> f32 {
  let uv = xz / u_w.shoreParams.x + 0.5;
  if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0))) { return 6.0; }
  return textureSampleLevel(surfTex, linClampSmp, uv, 0.0).r;
}

// Two weak, oblique components travel along the crest. A crest advances
// through its group instead of repeating exactly the same curl on each tide.
// Shared phase keeps launch sites, wet sand, history and buoyancy in step.
fn crossingPhase(xz: vec2f) -> vec2f {
  let along = dot(xz, vec2f(-u_w.shoreParams.w, u_w.shoreParams.z));
  let t = u_w.camPosTime.w * u_w.shoreWave.z;
  return vec2f(0.154, 0.281) * along + vec2f(-0.197, 0.153) * t;
}

fn shoreNoisePhase(xz: vec2f) -> f32 {
  let bend = dot(vec2f(0.178, 0.071), sin(crossingPhase(xz)));
  return vnoise(xz * 0.0042) * 9.0 + vnoise(xz * 0.011 + 7.0) * 2.5 + bend;
}

fn shoreGroup(xz: vec2f) -> f32 {
  let t = u_w.camPosTime.w;
  let envelope = 0.45 + 0.55 * vnoise(xz * 0.004 + vec2f(t * 0.021, -t * 0.017));
  return envelope * (1.0 + dot(vec2f(0.13, 0.058), cos(crossingPhase(xz))));
}

fn shoreExposure(dir: vec2f) -> f32 {
  return mix(0.25, 1.0, smoothstep(-0.3, 0.7, dot(dir, u_w.shoreParams.zw)));
}

fn shoreDir(sh: vec4f, tr: vec4f) -> vec2f {
  if (dot(tr.yz, tr.yz) > 0.25) { return normalize(tr.yz); }
  return -sh.zw / max(length(sh.zw), 1e-3);
}

// A breaking wave runs up quickly and then drains over a longer interval.
// Share its arrival and crest across the shore mesh, wet sand and history.
// Shore-parallel variation makes small tongues run ahead of the main sheet.
fn uprush(xz: vec2f, amp: f32, phase: f32) -> vec2f {
  let band = vnoise(xz * vec2f(0.65, 0.34));
  let ribs = vnoise(xz * 1.73 + 0.88 * band);
  let reach = amp * (0.39 + 0.42 * band + 0.21 * ribs);
  let s = fract(phase / TWO_PI + 0.066 * (band - 0.5) + 0.019 * (ribs - 0.5));
  return vec2f(reach, s);
}

fn swashLevel(s: f32) -> f32 {
  return select(cos((s - 0.3) / 0.7 * 1.5708), sin(s / 0.3 * 1.5708), s < 0.3);
}

fn swashWeight(bed: f32) -> f32 {
  return smoothstep(-0.54, 0.025, bed) * (1.0 - smoothstep(0.81, 1.25, bed));
}


@group(0) @binding(11) var coveHistory: texture_2d_array<f32>;

fn coastalSample(xz: vec2f) -> vec4f {
  let delta = xz - vec2f(0.0, 144.0);
  let radius = max(abs(delta.x), abs(delta.y));
  if (radius >= 32.0) { return vec4f(0.0); }
  let uv = delta * (1.0 / 64.0) + 0.5;
  let tick = u_w.camPosTime.w * 60.0;
  // At an even tick the preceding snapshot is odd. Over this interval
  // move from the odd layer to the newly completed even layer, then reverse.
  let oddWeight = abs(fract(tick * 0.5) * 2.0 - 1.0);
  let seam = 1.0 - smoothstep(28.0, 32.0, radius);
  let toEye = u_w.camPosTime.xyz - vec3f(0.0, 0.0, 144.0);
  let fade = 1.0 - smoothstep(44100.0, 62500.0, dot(toEye, toEye));
  if (fade == 0.0) { return vec4f(0.0); }
  // Exact tick endpoints have just one contributor. Never snap a
  // fractional interval, including one very close to a tick boundary.
  if (oddWeight == 0.0 || oddWeight == 1.0) {
    return textureSampleLevel(coveHistory, linClampSmp, uv, i32(oddWeight), 0.0) * (seam * fade);
  }
  let even = textureSampleLevel(coveHistory, linClampSmp, uv, 0, 0.0);
  let odd = textureSampleLevel(coveHistory, linClampSmp, uv, 1, 0.0);
  return mix(even, odd, oddWeight) * (seam * fade);
}


struct Swash {
  R: f32,
  s: f32,
  w: f32,
  dir: vec2f,
};

fn swashWithPhase(xz: vec2f, phase: f32) -> Swash {
  var o = Swash(0.0, 0.0, 1.0, vec2f(0.0));
  let sh = shoreSample(xz);
  if (sh.y > 60.0 || u_w.shoreWave.x <= 0.0) { return o; }
  o.dir = shoreDir(sh, travelSample(xz));
  let A = min(u_w.shoreWave.x * shoreExposure(o.dir) * shoreGroup(xz), 0.42 * surfSample(xz) + 0.02);
  o.w = sqrt(9.81 * TWO_PI / u_w.shoreWave.y) * u_w.shoreWave.z;
  let wave = uprush(xz, A * smoothstep(0.35, 0.8, length(sh.zw)), o.w * u_w.camPosTime.w + phase);
  o.R = wave.x;
  o.s = wave.y;
  return o;
}

fn swashAt(xz: vec2f) -> Swash {
  return swashWithPhase(xz, shoreNoisePhase(xz));
}



fn getImpactSize(idx: u32) -> f32 {
  return u_w.impactSizes[idx >> 2u][idx & 3u];
}

fn impactWaves(xz: vec2f, kMax: f32) -> vec3f {
  if (u_w.rockParams.w < 0.5) { return vec3f(0.0); }
  var o = vec3f(0.0);
  for (var i = 0u; i < 8u; i++) {
    let e = u_w.impacts[i];
    if (e.w <= 0.0) { continue; }
    let dv = xz - e.xy;
    let r = length(dv) + 1e-3;
    let L = getImpactSize(i);
    let k = 9.81 * e.z * e.z / (4.0 * r * r);
    let kl2 = k * k * L * L;
    let amp = e.w * 2.72 * kl2 * exp(-kl2 - k * k / (kMax * kMax) - 0.12 * e.z) * L / (L + r);
    let ph = k * r;
    o.x += amp * cos(ph);
    let g = (dv / r) * (amp * k * sin(ph));
    o.y += g.x;
    o.z += g.y;
  }
  return o;
}

fn cascadeDamp(depth: f32) -> vec3f {
  let swell = smoothstep(2.0, u_w.waveDampGrid.x, depth);
  let chop = smoothstep(-0.4, 2.0, depth) * mix(u_w.waveDampGrid.y, 1.0, smoothstep(0.0, 10.0, depth));
  return vec3f(swell, chop, chop);
}



const TRACK_LENGTH = 48.0;

fn trackPoint(s: f32) -> vec4f {
  let p = clamp(s / 1.5, 0.0, 32.0);
  let j = min(u32(p), 31u);
  return mix(u_w.jetTrack[j], u_w.jetTrack[j + 1u], p - f32(j));
}

// Other consumers keep the dynamic uniform test. OceanSurface can
// specialize the same zero-wake result when the packed flag is zero.
override SKIP_WAKE: bool = false;

// Estimate arc length from the chord, then project onto the local tangent.
// Bounded cost, independent of the number of samples. Only evaluated at
// displaced grid vertices and buoyancy probes, never per fragment.
fn wakeCoords(xz: vec2f) -> vec4f {
  if (SKIP_WAKE || u_w.jet.x < 0.5) { return vec4f(0.0); }
  let delta = xz - u_w.jetTrack[0].xy;
  if (dot(delta, delta) > 56.0 * 56.0) { return vec4f(0.0, 64.0, 0.0, 0.0); }
  if (dot(delta, u_w.jet.zw) > 2.5) { return vec4f(0.0, -3.0, 0.0, 0.0); }
  let d = min(length(delta), TRACK_LENGTH);
  let a = trackPoint(d);
  let s = clamp(d - dot(xz - a.xy, normalize(a.zw)), 0.0, TRACK_LENGTH);
  let q = trackPoint(s);
  let fwd = normalize(q.zw);
  let rel = xz - q.xy;
  return vec4f(dot(rel, vec2f(fwd.y, -fwd.x)), s - dot(rel, fwd), q.zw);
}

// Return height, analytic XZ slope and aeration. Two flanking wave trains
// spread away from the chines, with a narrower turbulent streak from the jet.
fn wakeWave(q: vec4f, cell: f32) -> vec4f {
  let s = q.y;
  let arm = 0.51 + 0.33 * s;
  if (SKIP_WAKE || u_w.jet.x < 0.5 || s < -1.1 || s >= TRACK_LENGTH || abs(q.x) > arm + 3.8) {
    return vec4f(0.0);
  }
  let mag = length(q.zw);
  let wet = clamp(mag - 1.0, 0.0, 1.0);
  let energy = wet * smoothstep(-1.1, 0.2, s)
             * (1.0 - smoothstep(29.0, TRACK_LENGTH, s));
  if (energy <= 0.0) { return vec4f(0.0); }
  let fwd = q.zw / mag;
  let side = vec2f(fwd.y, -fwd.x);
  let lateral = sqrt(q.x * q.x + 0.012);
  let width = 0.53 + 0.021 * s;
  let u = (lateral - arm) / width;
  let crest = exp(-u * u);
  let echo = exp(-0.7 * (u + 2.55) * (u + 2.55));
  // Build up the crest behind the hull. The eight buoyancy probes under
  // the seat should respond to the swell rather than their own bow wave.
  let lift = energy * 0.235 * smoothstep(-0.35, 1.6, s) / (1.0 + 0.085 * s)
           * (1.0 - smoothstep(0.55, 1.8, cell / width));
  let h = lift * ((1.0 - 1.45 * u * u) * crest + 0.38 * echo);
  let dh = lift * ((2.9 * u * u - 4.9) * u * crest - 0.532 * (u + 2.55) * echo);
  let slope = (dh / width) * (side * (q.x / lateral) + fwd * (0.33 + 0.021 * u));
  let jetWidth = 0.52 + 0.085 * s;
  let wash = exp(-q.x * q.x / (jetWidth * jetWidth)) * smoothstep(0.8, 2.0, s);
  // Aeration is strongest on the rolling lip. Leave darker water between
  // the arms and the propulsive wash instead of whitening the entire V.
  var foam = energy * min(1.3, (0.84 * crest + 0.50 * sqrt(crest) + 0.24 * echo + 1.48 * wash) / (1.0 + 0.026 * s));
  if (s < 1.6) {
    // White water trapped against the planing chine reaches farther forward
    // than the diverging wave. Keep this strictly in the foam channel so
    // the mesh and all buoyancy probes see the same undisturbed bow height.
    let chine = (lateral - (0.56 + 0.10 * s)) / (0.22 + 0.09 * s);
    let contact = smoothstep(-1.1, -0.44, s) * (1.0 - smoothstep(0.4, 1.6, s));
    foam = max(foam, wet * contact * 1.32 * exp(-chine * chine));
  }
  return vec4f(h, slope, foam);
}


struct Breaker {
  strength: f32,
  foam: f32,
  lip: f32,
  residual: f32,
};

// One sample per active swell train. Rotate the lattice off the world axes
// and give each arriving crest its own patches of spilling water.
// Even where the depth limit is reached, only part of the crest spills.
fn breakerAt(xz: vec2f, ph: f32, train: f32, a: f32, rel: f32, limit: f32, c5: f32) -> Breaker {
  var b = Breaker(0.0, 0.0, 0.0, 0.0);
  if (rel <= 0.12 || limit <= 0.0) { return b; }
  let cycle = floor((ph + PI) / TWO_PI);
  let p = (0.116 * xz + 0.061 * vec2f(xz.y, -xz.x)) * (1.0 + 0.44 * train);
  let delay = vnoise(p + vec2f(cycle * 7.3, cycle * 3.1 + train * 31.0));
  let onset = smoothstep(0.12 + 0.14 * delay, 0.3 + 0.2 * delay, rel);
  b.strength = onset * limit * (1.0 - smoothstep(0.41, 0.75, delay));
  let shallow = select(0.0, smoothstep(0.18, 0.4, rel), train == 0.0);
  // Keep a low background in the troughs. The larger patch travelling
  // with a breaker vanishes before the cycle index rolls over.
  b.residual = shallow * limit * (0.11 + 0.19 * b.strength * c5);
  if (b.strength <= 0.0) { return b; }

  // Keep the peak at the physical crest. Strong pockets spread wider
  // and leave more spent foam. Both fade out at the trough before the
  // next cycle selects a new patch, so the history never sees a jump.
  let psi = ph - cycle * TWO_PI;
  let age = max(psi, 0.0) * (1.0 / PI);
  let spill = b.strength * max(0.0, 1.0 - age * age);
  let width = psi * (1.25 - 0.56 * b.strength);
  let big = smoothstep(0.2, 0.5, a);
  let tail = max(exp(-max(width, 0.0) * mix(0.45, 1.0, big)),
                 0.65 * smoothstep(0.3, 0.55, rel) * (1.0 - smoothstep(0.3, 2.4, width)));
  b.foam = spill * smoothstep(mix(-0.7, -0.35, big), 0.0, width) * tail * mix(0.55, 1.0, big);
  if (train == 0.0) {
    b.lip = b.strength * c5 * (1.0 - smoothstep(-0.2, 0.6, psi));
    b.residual += shallow * 0.51 * spill * smoothstep(-0.19, 0.33, psi);
  }
  return b;
}

// A height-limited wave can attain the same height on an exposed reef
// and on its sheltered side. Only the first receives the full incident
// energy. Retain that difference when deciding how much of the lip spills.
fn spillEnergy(a: f32, group: f32, exposure: f32) -> f32 {
  let fetch = smoothstep(0.20, 0.66, group * exposure);
  return smoothstep(0.03, 0.2, a) * mix(0.24, 1.0, fetch);
}

struct Shore {
  disp: vec3f,
  slope: vec2f,
  foam: f32,
  wave0: vec4f,
  breaking0: f32,
  dir: vec2f,
  lip: f32,
  residual: f32,
};

// Approximate k*a*coth(k*d) with a smooth transition from shallow a/d
// to deep k*a. The two wave trains and lip share one horizontal map.
// Reserve at least 23% of the original spacing at coincident crests.
fn orbitCompression(a: f32, k: f32, depth: f32, budget: f32) -> f32 {
  let d = max(depth, 0.55);
  return min(budget, u_w.shoreWave.w * a * sqrt(k * k + 1.0 / (d * d)));
}

fn shoreWavesCore(xz: vec2f, sh: vec4f, S: f32, noisePhase: f32, group: f32, cell: f32) -> Shore {
  var o = Shore(vec3f(0.0), vec2f(0.0), 0.0, vec4f(0.0), 0.0, vec2f(0.0), 0.0, 0.0);
  let depth = -sh.x;
  let sdf = sh.y;
  let gl = length(sh.zw);
  var env = smoothstep(180.0, 70.0, sdf) * smoothstep(0.35, 0.8, gl) * smoothstep(-0.9, 0.5, depth);
  if (env <= 0.0 || u_w.shoreWave.x <= 0.0) { return o; }
  let tr = travelSample(xz);
  let dir = shoreDir(sh, tr);
  o.dir = dir;
  let exposure = shoreExposure(dir);
  env *= exposure;
  let shoal = select(pow(clamp(max(depth, 0.6) / 14.0, 0.04, 1.0), -0.25), tr.w, dot(tr.yz, tr.yz) > 0.25);
  let cel = sqrt(9.81 * clamp(depth, 0.3, 14.0));
  let amax = 0.42 * min(max(depth, 0.0), S) + 0.14 * smoothstep(0.5, 2.0, S) + 0.02;
  let gate = smoothstep(1.4, 1.05, depth / max(S, 0.05));
  var jacobian = 1.0;
  for (var i = 0; i < 2; i++) {
    let lambda = u_w.shoreWave.y * select(0.61, 1.0, i == 0);
    let w = sqrt(9.81 * TWO_PI / lambda) * u_w.shoreWave.z;
    let k = w / cel;
    let a = min(u_w.shoreWave.x * select(0.45, 1.0, i == 0) * env * shoal * group, amax * select(0.5, 1.0, i == 0));
    let ph = w * (tr.x + u_w.camPosTime.w) + noisePhase * select(1.37, 1.0, i == 0) + f32(i) * 2.1;
    let cosPh = cos(ph);
    let c = 0.5 + 0.5 * cosPh;
    let s = sin(ph);
    let P = 1.6;
    let cp = pow(max(c, 0.0), P - 1.0);
    let rel = a / max(depth, 0.05);
    let energy = spillEnergy(a, group, exposure);
    var pitch = select(0.0, 2.0 * u_w.shoreWave.w * a * smoothstep(0.16, 0.28, rel) * (1.0 - smoothstep(0.4, 0.6, rel)) * gate, i == 0);
    pitch = min(pitch, 0.235 / (1.08 * k));
    pitch *= 1.0 - smoothstep(0.03, 0.1, k * cell / TWO_PI);
    let qak = orbitCompression(a, k, depth, select(0.19, 0.58 - 1.08 * pitch * k, i == 0));
    let c5 = c * c * c * c * c;
    let bl = 1.0 - smoothstep(0.1, 0.3, k * cell / TWO_PI);
    o.disp.y += bl * a * (2.0 * cp * c - 0.78);
    let dxz = bl * dir * ((qak / k) * s + pitch * c5 * c);
    o.disp.x += dxz.x;
    o.disp.z += dxz.y;
    jacobian += bl * (3.0 * pitch * k * c5 * s - qak * cosPh);
    o.slope += bl * dir * (a * k * P * cp * s);
    let b = breakerAt(xz, ph, f32(i), a, rel, gate * energy, c5);
    o.foam += b.foam;
    if (i == 0) {
      o.wave0 = vec4f(a, k, w, ph);
      o.breaking0 = b.strength;
      o.lip = b.lip;
      o.residual = b.residual;
    }
  }
  o.slope /= max(jacobian, 0.2);
  return o;
}

fn shoreWavesWithSurf(xz: vec2f, sh: vec4f, S: f32, noisePhase: f32, group: f32, cell: f32) -> Shore {
  if (sh.y >= 180.0 || -sh.x <= -0.9 || u_w.shoreWave.x <= 0.0) {
    return Shore(vec3f(0.0), vec2f(0.0), 0.0, vec4f(0.0), 0.0, vec2f(0.0), 0.0, 0.0);
  }
  return shoreWavesCore(xz, sh, S, noisePhase, group, cell);
}

fn shoreWaves(xz: vec2f, sh: vec4f, cell: f32) -> Shore {
  let depth = -sh.x;
  if (sh.y >= 180.0 || depth <= -0.9 || u_w.shoreWave.x <= 0.0) {
    return Shore(vec3f(0.0), vec2f(0.0), 0.0, vec4f(0.0), 0.0, vec2f(0.0), 0.0, 0.0);
  }
  return shoreWavesCore(xz, sh, surfSample(xz), shoreNoisePhase(xz), shoreGroup(xz), cell);
}

// Lean fragment-only shore waves (unrolled i=0,1; skips unused disp, skips pow() on 99% of shore, skips exp() when breaking==0!)
struct ShoreFrag {
  slope: vec2f,
  foam: f32,
  wave0: vec4f,
  dir: vec2f,
  lip: f32,
  residual: f32,
};

fn shoreWavesFrag(xz: vec2f, sh: vec4f, coast: vec3f, cell: f32, orbitScale: f32) -> ShoreFrag {
  let S = coast.x;
  var o = ShoreFrag(vec2f(0.0), 0.0, vec4f(0.0), vec2f(0.0), 0.0, 0.0);
  let depth = -sh.x;
  let sdf = sh.y;
  if (sdf >= 180.0 || depth <= -0.9 || u_w.shoreWave.x <= 0.0) { return o; }
  let gl = length(sh.zw);
  var env = smoothstep(180.0, 70.0, sdf) * smoothstep(0.35, 0.8, gl) * smoothstep(-0.9, 0.5, depth);
  if (env <= 0.0) { return o; }
  let tr = travelSample(xz);
  let dir = shoreDir(sh, tr);
  o.dir = dir;
  let exposure = shoreExposure(dir);
  env *= exposure;
  var shoal = tr.w;
  if (dot(tr.yz, tr.yz) <= 0.25) {
    shoal = inverseSqrt(sqrt(clamp(max(depth, 0.6) / 14.0, 0.04, 1.0)));
  }
  let invCel = inverseSqrt(9.81 * clamp(depth, 0.3, 14.0));
  let amax = 0.42 * min(max(depth, 0.0), S) + 0.14 * smoothstep(0.5, 2.0, S) + 0.02;
  let gate = smoothstep(1.4, 1.05, depth / max(S, 0.05));
  let noisePhase = coast.y;
  let group = coast.z;
  let invDepth = 1.0 / max(depth, 0.05);
  let baseAmp = u_w.shoreWave.x * env * shoal * group;
  let tTr = tr.x + u_w.camPosTime.w;
  let cellOver2Pi = cell * (1.0 / TWO_PI);

  // Wave 0 (primary swell train, with plunging lip & residual foam)
  let w0 = sqrt(9.81 * TWO_PI / u_w.shoreWave.y) * u_w.shoreWave.z;
  let k0 = w0 * invCel;
  let a0 = min(baseAmp, amax);
  let ph0 = w0 * tTr + noisePhase;
  let cos0 = cos(ph0);
  let c0 = 0.5 + 0.5 * cos0;
  let s0 = sin(ph0);
  let cp0 = pow(max(c0, 0.0), 0.6);
  let rel0 = a0 * invDepth;
  let energy0 = spillEnergy(a0, group, exposure);
  var pitch = 2.0 * u_w.shoreWave.w * a0 * smoothstep(0.16, 0.28, rel0) * (1.0 - smoothstep(0.4, 0.6, rel0)) * gate;
  pitch = min(pitch, 0.235 / (1.08 * k0)) * (1.0 - smoothstep(0.03, 0.1, k0 * cellOver2Pi));
  let qak0 = orbitCompression(a0, k0, depth, 0.58 - 1.08 * pitch * k0);
  let c0_2 = c0 * c0;
  let c0_5 = c0_2 * c0_2 * c0;
  let bl0 = 1.0 - smoothstep(0.1, 0.3, k0 * cellOver2Pi);
  let compression0 = bl0 * (qak0 * cos0 - 3.0 * pitch * k0 * c0_5 * s0);
  o.wave0 = vec4f(a0, k0, w0, ph0);
  let b0 = breakerAt(xz, ph0, 0.0, a0, rel0, gate * energy0, c0_5);
  o.foam = b0.foam;
  o.lip = b0.lip;
  o.residual = b0.residual;

  // Wave 1 (secondary crossed harmonic — pitch is identically 0, no c5, no lip/residual!)
  let w1 = w0 * 1.2803688; // 1 / sqrt(0.61)
  let k1 = w1 * invCel;
  let a1 = min(baseAmp * 0.45, amax * 0.5);
  let ph1 = w1 * tTr + noisePhase * 1.37 + 2.1;
  let cos1 = cos(ph1);
  let c1 = 0.5 + 0.5 * cos1;
  let s1 = sin(ph1);
  let cp1 = pow(max(c1, 0.0), 0.6);
  let rel1 = a1 * invDepth;
  let qak1 = orbitCompression(a1, k1, depth, 0.19);
  let bl1 = 1.0 - smoothstep(0.1, 0.3, k1 * cellOver2Pi);
  // Differentiate the combined surface, including the attenuated orbit
  // beside rock walls. The swash sheet already supplies its own normal.
  let jacobian = 1.0 - orbitScale * (compression0 + bl1 * qak1 * cos1);
  let rise = 1.6 * (bl0 * a0 * k0 * cp0 * s0 + bl1 * a1 * k1 * cp1 * s1);
  let sheet = select(0.0, swashWeight(sh.x), sdf < 60.0);
  o.slope = dir * ((1.0 - sheet) * rise / max(jacobian, 0.2));
  if (rel1 > 0.12 && gate > 0.0) {
    let energy1 = spillEnergy(a1, group, exposure);
    o.foam += breakerAt(xz, ph1, 1.0, a1, rel1, gate * energy1, 0.0).foam;
  }
  return o;
}

// Lean vertex-only shore displacement (skips breaking/foam/slope/lip/residual/vnoise!)
fn shoreDispOnly(xz: vec2f, sh: vec4f, S: f32, noisePhase: f32, group: f32, cell: f32) -> vec3f {
  let depth = -sh.x;
  let sdf = sh.y;
  if (sdf >= 180.0 || depth <= -0.9 || u_w.shoreWave.x <= 0.0) { return vec3f(0.0); }
  let gl = length(sh.zw);
  var env = smoothstep(180.0, 70.0, sdf) * smoothstep(0.35, 0.8, gl) * smoothstep(-0.9, 0.5, depth);
  if (env <= 0.0) { return vec3f(0.0); }
  let tr = travelSample(xz);
  let dir = shoreDir(sh, tr);
  env *= shoreExposure(dir);
  var shoal = tr.w;
  if (dot(tr.yz, tr.yz) <= 0.25) {
    shoal = inverseSqrt(sqrt(clamp(max(depth, 0.6) / 14.0, 0.04, 1.0)));
  }
  let invCel = inverseSqrt(9.81 * clamp(depth, 0.3, 14.0));
  let amax = 0.42 * min(max(depth, 0.0), S) + 0.14 * smoothstep(0.5, 2.0, S) + 0.02;
  let gate = smoothstep(1.4, 1.05, depth / max(S, 0.05));
  let baseAmp = u_w.shoreWave.x * env * shoal * group;
  let tTr = tr.x + u_w.camPosTime.w;
  let cellOver2Pi = cell * (1.0 / TWO_PI);

  let w0 = sqrt(9.81 * TWO_PI / u_w.shoreWave.y) * u_w.shoreWave.z;
  let k0 = w0 * invCel;
  let a0 = min(baseAmp, amax);
  let ph0 = w0 * tTr + noisePhase;
  let c0 = 0.5 + 0.5 * cos(ph0);
  let s0 = sin(ph0);
  let cp0 = pow(max(c0, 0.0), 0.6);
  let rel0 = a0 / max(depth, 0.05);
  var pitch = 2.0 * u_w.shoreWave.w * a0 * smoothstep(0.16, 0.28, rel0) * (1.0 - smoothstep(0.4, 0.6, rel0)) * gate;
  pitch = min(pitch, 0.235 / (1.08 * k0)) * (1.0 - smoothstep(0.03, 0.1, k0 * cellOver2Pi));
  let qak0 = orbitCompression(a0, k0, depth, 0.58 - 1.08 * pitch * k0);
  let c0_2 = c0 * c0;
  let c0_6 = c0_2 * c0_2 * c0_2;
  let bl0 = 1.0 - smoothstep(0.1, 0.3, k0 * cellOver2Pi);
  var disp = vec3f(0.0);
  disp.y = bl0 * a0 * (2.0 * cp0 * c0 - 0.78);
  let dxz0 = bl0 * dir * ((qak0 / k0) * s0 + pitch * c0_6);
  disp.x = dxz0.x;
  disp.z = dxz0.y;

  let w1 = w0 * 1.2803688;
  let k1 = w1 * invCel;
  let a1 = min(baseAmp * 0.45, amax * 0.5);
  let ph1 = w1 * tTr + noisePhase * 1.37 + 2.1;
  let c1 = 0.5 + 0.5 * cos(ph1);
  let s1 = sin(ph1);
  let cp1 = pow(max(c1, 0.0), 0.6);
  let qak1 = orbitCompression(a1, k1, depth, 0.19);
  let bl1 = 1.0 - smoothstep(0.1, 0.3, k1 * cellOver2Pi);
  disp.y += bl1 * a1 * (2.0 * cp1 * c1 - 0.78);
  let dxz1 = bl1 * dir * ((qak1 / k1) * s1);
  disp.x += dxz1.x;
  disp.z += dxz1.y;
  return disp;
}



fn sampleRockField(xz: vec2f) -> vec4f {
  let h = xz - u_w.rockParams.xy;
  let c = xz - vec2f(0.0, 144.0);
  let hero = max(abs(h.x), abs(h.y)) < 32.0;
  let d = select(c, h, hero);
  let edge = max(abs(d.x), abs(d.y));
  if (edge >= 32.0) { return vec4f(0.0, 0.0, 64.0, 0.0); }
  let field = textureSampleLevel(rockField, linClampSmp, d * (1.0 / 64.0) + 0.5, select(1, 0, hero), 0.0);
  let fade = smoothstep(28.0, 32.0, edge);
  return mix(field, vec4f(0.0, 0.0, 64.0, 0.0), fade);
}

// Delay the incoming crest by the extra distance travelled around a solid
// section. Wave speed uses local depth, bounded in the final thin sheet.
fn wavePath(xz: vec2f, bed: f32) -> vec3f {
  let h = xz - u_w.rockParams.xy;
  let hero = max(abs(h.x), abs(h.y)) < 32.0;
  let d = select(xz - vec2f(0.0, 144.0), h, hero);
  let edge = max(abs(d.x), abs(d.y));
  if (edge >= 32.0) { return vec3f(0.0); }
  let extra = textureSampleLevel(rockField, linClampSmp, d * (1.0 / 64.0) + 0.5, select(3, 2, hero), 0.0).xyz;
  let omega = sqrt(9.81 * TWO_PI / u_w.shoreWave.y) * u_w.shoreWave.z;
  let lag = omega * extra.x * inverseSqrt(9.81 * clamp(-bed, 0.65, 14.0));
  return vec3f(lag, extra.yz) * (1.0 - smoothstep(28.0, 32.0, edge));
}

fn rockPhaseLag(xz: vec2f, bed: f32) -> f32 {
  return wavePath(xz, bed).x;
}


struct BoundaryWave {
  disp: vec3f,
  // Interpolated slope change, local aeration and sheltered fraction.
  contact: vec4f,
  phase: f32,
  flow: vec2f,
  rockWash: f32,
  orbitScale: f32,
};

// Local shallow-water boundary condition shared with waterAt. The field is
// the signed distance to the actual mean-waterline cuts of the rock meshes.
fn interact(xz: vec2f, sh: vec4f, base: vec3f, noisePhase: f32, group: f32, surf: f32) -> BoundaryWave {
  var out = BoundaryWave(base, vec4f(0.0), noisePhase, vec2f(0.0), 0.0, 1.0);
  if (sh.y > 135.0 || sh.x > 1.25 || u_w.shoreWave.x <= 0.0) { return out; }
  let field = sampleRockField(xz);
  let bed = sh.x;
  if (bed < -0.54 && field.z > 7.0 && field.w <= 0.0) { return out; }
  let tr = travelSample(xz);
  let omega = sqrt(9.81 * TWO_PI / u_w.shoreWave.y) * u_w.shoreWave.z;
  let dir = shoreDir(sh, tr);
  let amp = u_w.shoreWave.x * group * shoreExposure(dir);
  let lee = clamp(field.w, 0.0, 1.0);
  var h = base.y * (1.0 - 0.84 * lee);
  out.orbitScale = 1.0 - 0.79 * lee;
  var offset = base.xz * out.orbitScale;
  out.contact.w = lee;
  if (bed > -0.54 && bed < 1.25 && sh.y < 60.0) {
    let wave = uprush(xz, min(amp, 0.42 * surf + 0.02) * smoothstep(0.35, 0.8, length(sh.zw)), omega * u_w.camPosTime.w + noisePhase);
    let reach = wave.x * swashLevel(wave.y) * (1.0 - 0.87 * lee);
    let sheet = reach - bed;
    // Limit uprush to a thin wedge. Let the dry part intersect the sand
    // below the surface, so depth testing exposes the receding waterline.
    let weight = swashWeight(bed);
    h = mix(h, bed + clamp(sheet * 0.62, -0.22, 0.135), weight);
    offset *= 1.0 - 0.96 * weight;
    out.orbitScale *= 1.0 - 0.96 * weight;
    // A thin layer hugs the sloping beach. Use a smooth, bounded normal
    // instead of exposing the individual triangles at glancing angles.
    let slope = dir * weight * (0.031 + 0.046 * smoothstep(0.15, 0.28, sheet));
    out.contact.x = slope.x;
    out.contact.y = slope.y;
    let edge = smoothstep(-0.025, 0.025, sheet) * (1.0 - smoothstep(0.05, 0.19, sheet));
    out.contact.z = edge * weight * (1.0 - 0.62 * smoothstep(0.17, 0.74, wave.y)) * smoothstep(0.025, 0.13, wave.x);
  }
  if (field.z < 7.0) {
    let n = field.xy;
    let gap = max(field.z, 0.0);
    let wall = 1.0 - smoothstep(0.0, 2.1, gap);
    let incident = u_w.shoreParams.zw;
    let face = clamp(-dot(n, incident), 0.0, 1.0);
    // The polar mesh moves with the eye. Stop vertex orbits smoothly
    // before the wall instead of snapping individual vertices back out.
    // Most transverse motion belongs to the foam, not the grid itself.
    let tangent = incident - n * dot(n, incident);
    let bend = wall * face * smoothstep(0.0, 0.75, gap);
    offset = offset * smoothstep(0.0, 5.0, gap) + tangent * (0.14 * bend * smoothstep(0.0, 0.3, amp));
    out.orbitScale *= smoothstep(0.0, 5.0, gap);
    out.flow = wall * (n * face + 0.35 * tangent * face);
    let phase = omega * (tr.x + u_w.camPosTime.w) + noisePhase;
    let k = omega * inverseSqrt(9.81 * clamp(-bed, 0.42, 14.0));
    // The reflected wave accumulates twice the distance to the wall.
    let reflected = cos(phase - 2.0 * k * gap);
    let pulse = smoothstep(-0.38, 0.92, reflected);
    // Conserve the depth-limited incident head. A few cm of uprush
    // cannot produce an offshore-sized reflected wave on the beach.
    let head = min(amp, 0.42 * min(max(-bed, 0.0), surf) + 0.035);
    let outside = smoothstep(-0.83, -0.04, field.z);
    let energy = head * (1.0 - lee) * (1.0 - smoothstep(-0.1, 0.13, bed)) * outside;
    let spread = 1.0 - smoothstep(0.0, 7.0, gap);
    let phaseSin = sin(phase - 2.0 * k * gap);
    h += energy * face * (0.34 * spread * reflected + 0.72 * wall * pulse);
    let tilt = n * energy * face * (0.68 * k * spread * phaseSin - 0.56 * wall * pulse);
    out.contact.x += tilt.x;
    out.contact.y += tilt.y;
    // Keep direct wave pressure out of the lee, but let spent bubbles
    // round the shoulders with the delayed crest. Match the two trains
    // and draining film on the stone, using cos(phase - 1.49) by addition.
    let secondary = (phase - 2.0 * k * gap - noisePhase) * inverseSqrt(0.61) + noisePhase * 1.37 + 2.1;
    let hit = max(pulse, 0.46 * smoothstep(-0.38, 0.92, cos(secondary)));
    let drain = smoothstep(-0.57, 0.85, 0.08071 * reflected + 0.99674 * phaseSin);
    // The reflected phase travels outwards, so the return sheet
    // separates from the impact as the waterline falls. Include uprush
    // on shallow ledges only while a film actually covers the bed.
    let sheet = smoothstep(0.01, 0.12, h - bed) * smoothstep(-0.36, 0.0, bed) * smoothstep(0.02, 0.19, amp);
    let supply = max(smoothstep(0.015, 0.19, head), 0.82 * sheet) * outside;
    let strike = (0.58 + 0.42 * face) * hit * (1.0 - 0.67 * lee);
    let tail = 0.63 * drain * (1.0 - 0.36 * lee);
    let froth = wall * supply * (strike + tail * (1.0 - strike));
    out.rockWash = min(0.93, froth);
    out.contact.z = max(out.contact.z, out.rockWash);
  }
  out.disp = vec3f(offset.x, h, offset.y);
  return out;
}

fn waterDisplacementWithShore(xz: vec2f, sh: vec4f, S: f32, noisePhase: f32, group: f32, lod: vec3f) -> BoundaryWave {
  let damp = cascadeDamp(-sh.x);
  var d = vec3f(0.0);
  if (damp.x > 0.001) {
    d += textureSampleLevel(dispArray, linRepSmp, xz / u_w.cascadeLengths.x, 0, max(lod.x, 0.0)).xyz * damp.x;
  }
  if (damp.y > 0.001) {
    d += textureSampleLevel(dispArray, linRepSmp, xz / u_w.cascadeLengths.y, 1, max(lod.y, 0.0)).xyz * damp.y
       + textureSampleLevel(dispArray, linRepSmp, xz / u_w.cascadeLengths.z, 2, max(lod.z, 0.0)).xyz * damp.z;
  }
  var path = vec3f(0.0);
  if (sh.y < 135.0 && sh.x < 1.25) { path = wavePath(xz, sh.x); }
  let phase = noisePhase - path.x;
  d += shoreDispOnly(xz, sh, S, phase, group, exp2(lod.x - 1.0) * u_w.cascadeLengths.x / N_TEX);
  d.y += impactWaves(xz + d.xz, 2.0 * N_TEX / (exp2(lod.z - 1.0) * u_w.cascadeLengths.z)).x;
  var response = interact(xz, sh, d, phase, group, S);
  response.flow += path.yz * (1.0 - min(length(response.flow), 1.0));
  if (sh.y < 180.0 && sh.x < 0.9 && u_w.shoreWave.x > 0.0) {
    // Lateral derivative of the phase offsets above, divided by the
    // local primary wave number. No extra fragment texture accesses.
    let bend = dot(vec2f(0.178, 0.071) * vec2f(0.154, 0.281), cos(crossingPhase(xz)));
    let invK = sqrt(clamp(-sh.x, 0.3, 14.0) * u_w.shoreWave.y / TWO_PI) / u_w.shoreWave.z;
    response.flow -= vec2f(-u_w.shoreParams.w, u_w.shoreParams.z) * clamp(bend * invK, -0.24, 0.24);
  }
  return response;
}

fn waterDisplacement(xz: vec2f, lod: vec3f) -> vec3f {
  let sh = shoreSample(xz);
  return waterDisplacementWithShore(xz, sh, surfSample(xz), shoreNoisePhase(xz), shoreGroup(xz), lod).disp;
}

fn waterAt(q: vec2f, lod: vec3f) -> vec3f {
  var p = q;
  var d = vec3f(0.0);
  for (var i = 0; i < 4; i++) {
    d = waterDisplacement(p, lod);
    p = q - d.xz;
  }
  // The wake adds only vertical displacement. Evaluate it once in world
  // space, after the horizontal inverse solve, for camera and hull probes.
  d = waterDisplacement(p, lod);
  d.y += wakeWave(wakeCoords(q), 0.0).x;
  return d;
}


struct SprayOut {
  @builtin(position) clip: vec4f,
  @location(0) uv: vec2f,
  @location(1) cov: f32,
  @location(2) alpha: f32,
  @location(3) light: vec3f,
  @location(4) seed: f32,
  @location(5) viewZ: f32,
};

fn deadSpray() -> SprayOut {
  return SprayOut(vec4f(2.0, 2.0, 2.0, 1.0), vec2f(0.0), 0.0, 0.0, vec3f(0.0), 0.0, 1.0);
}

// Drag-limited trajectory with wind entrainment. Work in camera space so
// each streak follows the projected velocity, including perspective motion.
// Particle classes share a single draw per source and an analytic coverage shader.
const DROP = 0u;
const FILAMENT = 1u;
const MIST = 2u;
const SPINDRIFT = 3u;
const GRAVITY = 9.81;
const MAX_ROCK_LIFT = 6.2;

fn sprayFlight(
  origin: vec3f, velocity: vec3f, wind: vec2f, age: f32, life: f32,
  radius: f32, opacity: f32, kind: u32, seed: f32, vi: u32, jet: bool, carried: bool
) -> SprayOut {
  if (age <= 0.0 || age >= life || opacity <= 0.001) { return deadSpray(); }
  let mist = kind >= MIST;
  let drop = kind == DROP;
  let drag = select(select(1.6, 0.95, drop), select(3.9, 2.6, kind == SPINDRIFT), mist);
  let decay = exp(-drag * age);
  let flight = (1.0 - decay) / drag;
  let terminal = vec3f(wind.x, -GRAVITY / drag, wind.y);
  let p = origin + velocity * flight + terminal * (age - flight);
  let center = (u_w.viewMat * vec4f(p, 1.0)).xyz;
  let depth = -center.z;
  let fall = select(0.25, 1.60, carried);
  if (depth <= 0.55 || p.y < origin.y - fall) { return deadSpray(); }

  let v = mix(terminal, velocity, decay);
  let vv = (u_w.viewMat * vec4f(v, 0.0)).xyz;
  let vScreen = vv.xy + center.xy * (vv.z / depth) + vec2f(0.0001, 0.0);
  let speed = max(length(vScreen), 1e-5);
  let along = vScreen / speed;
  let across = vec2f(-along.y, along.x);
  let scale = u_w.sprayParams.w / depth;
  let r = radius * u_w.sprayParams.y * scale;
  // A short exposure for bright droplets, a longer one for torn filaments.
  // Cap near-lens billboards before rasterization, then conserve subpixel area.
  // Close chase cameras resolve individual drops. Limit the shutter and
  // projected length together so fast glints cannot turn into white dashes.
  let shutter = select(select(0.014, 0.0032, drop),
                       select(0.0036, 0.00065 + 0.00085 * seed, drop), jet);
  let cap = select(select(9.0, 36.0, mist), 2.1, drop);
  let width = min(r, select(cap, select(19.0, 1.35, drop), jet));
  let tail = select(3.4, 0.35 + 0.56 * seed, jet);
  let extent = width * select(1.0, 1.6, kind == FILAMENT) + min(width * tail, shutter * speed * scale);
  let size = max(vec2f(0.85), vec2f(extent, width));
  let cov = (width * extent) / (size.x * size.y);
  let fade = smoothstep(0.0, 0.024, age) * (1.0 - smoothstep(0.44 * life, life, age))
           * smoothstep(0.55, 1.8, depth) * smoothstep(origin.y - fall, origin.y, p.y);
  let alpha = min(0.96, opacity * fade * u_w.sprayParams.x);
  if (alpha * cov < 0.002) { return deadSpray(); }
  let corner = quadCorner(vi);
  let offset = (along * (corner.x * size.x) + across * (corner.y * size.y)) / scale;
  let clip = u_w.projMat * vec4f(center.xy + offset, center.z, 1.0);

  let mu = dot(normalize(p - u_w.camPosTime.xyz), u_w.sunDirBias.xyz);
  let forward = inverseSqrt(max(1.36 - 1.20 * mu, 0.16));
  let phase = 0.095 * forward * forward * forward;
  let zenith = textureSampleLevel(skyCube, linClampSmp, vec3f(0.0, 1.0, 0.0), u_w.absorptionSkyLod.w).rgb;
  let sunlight = u_w.sunColorFloatBias.xyz * (0.61 + phase);
  let ambient = zenith * vec3f(0.88, 0.97, 1.0);
  let glint = select(0.0, 0.68 * smoothstep(0.82, 0.99, seed), drop);
  let light = ambient + sunlight * (0.82 + 0.34 * seed + glint);
  return SprayOut(clip, corner, cov, alpha, light, f32(kind) + seed * 0.99, depth);
}

fn ballistic(
  origin: vec3f, velocity: vec3f, wind: vec2f, age: f32, life: f32,
  radius: f32, opacity: f32, kind: u32, seed: f32, vi: u32
) -> SprayOut {
  return sprayFlight(origin, velocity, wind, age, life, radius, opacity, kind, seed, vi, false, false);
}

fn gust() -> vec2f {
  // Swell direction gives the dominant local fetch. Only the fine spray
  // couples strongly to this flow during its short flight.
  return u_w.shoreParams.zw * (min(u_w.shoreParams.y, 25.0) * 0.08);
}

// Circumscribed triangle covering the unit disc.
fn quadCorner(vi: u32) -> vec2f {
  var c = array<vec2f, 3>(
    vec2f(-1.7320508, -1.0),
    vec2f(1.7320508, -1.0),
    vec2f(0.0, 2.0)
  );
  return c[vi];
}

@fragment
fn fs_spray(i: SprayOut) -> @location(0) vec4f {
  let rr = dot(i.uv, i.uv);
  if (rr >= 1.0) { discard; }
  // Individual glints have a dense core. Broader spray dissolves into
  // translucent, tapered wisps. Never stamp sea-foam cells into the air.
  var mask = 1.0 - smoothstep(0.02, 0.92, rr);
  if (i.seed >= 1.0) {
    let edge = 1.0 - rr;
    if (i.seed >= 3.0) {
      // Thin, torn spray at the impact wall. Noise in particle space
      // stays attached during flight instead of shimmering on camera pans.
      let turbulence = vnoise(i.uv * vec2f(2.7, 4.5) + fract(i.seed) * 63.7);
      mask = edge * edge * smoothstep(0.12, 0.82, turbulence);
    } else if (i.seed >= 2.0) {
      mask = edge * edge * edge;
    } else {
      let fork = fract(i.seed) - 0.5;
      let bend = fork * (i.uv.x * i.uv.x - 0.20);
      let crossSection = i.uv.y + bend;
      let branch = crossSection - fork * (0.81 + 0.72 * i.uv.x);
      let wisp = 0.72 * max(0.0, edge - 9.0 * crossSection * crossSection)
               + 0.39 * max(0.0, edge - 27.0 * branch * branch);
      mask = min(wisp, 1.0) * edge;
    }
    let d = textureLoad(sceneDepthTex, vec2i(i.clip.xy), 0);
    let sceneZ = linearDepthRZ(d, u_w.resolutionNearFar.z, u_w.resolutionNearFar.w);
    mask *= clamp((sceneZ - i.viewZ) * 7.5, 0.0, 1.0);
  }
  let alpha = i.alpha * i.cov * mask;
  return vec4f(i.light * alpha, alpha);
}


// Reconstruct the wet chines from the attitude at launch. A yawing nozzle
// moves sideways relative to the hull, so its velocity alone is insufficient.
@vertex
fn vs_spray_jet(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> SprayOut {
  let toJet = u_w.jetNozzle[0].xy - u_w.camPosTime.xz;
  if (dot(toJet, toJet) > 14400.0 || dot(toJet, u_w.camFwdSide.xz) < -24.0) { return deadSpray(); }
  let id = f32(ii);
  // Reuse the same particle budget for four parts of the wake. Short-lived
  // bow spray recycles faster to form a dense rolling lip at the waterline.
  let band = ii % 4u;
  let central = band == 0u;
  let bow = band == 1u;
  let carried = band == 2u;
  let period = select(select(0.55, 0.96, carried || central), 0.26, bow);
  let clock = u_w.camPosTime.w / period + hash12(vec2f(id, 4.67));
  let age = fract(clock) * period;
  let p = age * 16.0;
  let j = min(u32(p), 15u);
  let a = u_w.jetNozzle[j];
  let b = u_w.jetNozzle[j + 1u];
  let launch = mix(a, b, fract(p));
  if (launch.w < 0.03) { return deadSpray(); }

  let seed = vec2f(id, floor(clock));
  let r1 = hash12(seed + 0.19);
  let r2 = hash12(seed + 9.62);
  let r3 = hash12(seed + 17.38);
  let r4 = hash12(seed + 28.73);
  let life = period * (0.68 + 0.32 * r3);
  if (age >= life) { return deadSpray(); }
  let axis = a.xy - b.xy;
  let speed = min(17.0, 16.0 * length(axis));
  let attitude = mix(u_w.jetAttitude[j], u_w.jetAttitude[j + 1u], fract(p));
  let forward = normalize(select(u_w.jet.zw, attitude.xy, dot(attitude.xy, attitude.xy) > 1e-6));
  let right = vec2f(forward.y, -forward.x);
  let side = select(-1.0, 1.0, r1 > 0.5);
  let textureSeed = hash12(seed + vec2f(47.12, 6.43));
  let kind = select(select(DROP, MIST, textureSeed < 0.32), SPINDRIFT, textureSeed < 0.095);

  // The hull flares from the nozzle to the saddle and narrows again
  // under the bow. Throw a stronger fan on the low side of a bank.
  let station = select(select(0.36 + 1.37 * r2, 1.40 + 1.08 * r2, bow), 0.0, central);
  let beam = 0.565 - 0.085 * abs(station - 1.62);
  let offset = select(side * (beam + 0.065 * r4), (r4 - 0.5) * 0.12, central);
  let pitchCos = sqrt(max(1.0 - attitude.z * attitude.z, 0.01));
  let rollSin = clamp(attitude.w / pitchCos, -1.0, 1.0);
  let starboard = right * sqrt(1.0 - rollSin * rollSin) - forward * (rollSin * attitude.z);
  let origin = launch.xy + forward * (station * pitchCos) + starboard * offset;
  let bankRise = offset * attitude.w;
  let wet = 1.0 - 0.78 * smoothstep(0.05, 0.29, bankRise);
  let power = launch.w * wet;
  let y0 = launch.z + station * attitude.z + max(-0.065, bankRise) + select(0.05, 0.105, central);
  let flare = (r2 - 0.5) * (2.7 + 3.8 * (1.0 - r3));
  let fan = select(select(3.4 + 4.0 * r4, 2.1 + 2.8 * r4, bow), 0.42 + 1.35 * r4, carried);
  let spread = select(side * fan, flare, central);
  let slip = select(0.36 + 0.42 * r3, 0.84 + 0.16 * r3, carried);
  let longitudinal = select(speed * slip, speed * 0.18 - 3.8 - 4.9 * r4, central);
  let vel = right * (spread * power) + forward * longitudinal;
  let lift = select(select(1.6 + 3.2 * r3 * r3, 0.56 + 2.1 * r3, carried), 0.55 + 1.6 * r3, bow);
  let up = select(lift, 3.85 + 3.45 * r3, central) * power;
  // Dense droplets, torn billows and fine mist share the same trajectory
  // model. Noise stays in the billow's own frame throughout its flight.
  let radius = select(0.0025 + 0.0045 * r4, 0.054 + 0.092 * age, kind >= MIST);
  let scale = select(1.0, 0.74, carried);
  let opacity = select(select(0.73, 0.205, kind == MIST), 0.43, kind == SPINDRIFT)
              * power * (1.0 - smoothstep(6400.0, 14400.0, dot(toJet, toJet)));
  // A crest can stand well above the following trough. Let the moving
  // water depth buffer occlude falling spray there instead of clipping
  // every trajectory against the elevation of the old crest.
  return sprayFlight(vec3f(origin.x, y0, origin.y), vec3f(vel.x, up, vel.y), gust(), age, life,
                     radius * scale * (0.78 + 0.46 * r2), opacity, kind, r4, vi, true, carried);
}

// Gate both coastal effects on the same primary phase as shoreWavesCore.
// Most particles can skip the full two-wave model between crests.
fn crestAge(e: vec2f, noisePhase: f32) -> f32 {
  let w = sqrt(GRAVITY * TWO_PI / u_w.shoreWave.y) * u_w.shoreWave.z;
  let phase = w * (travelSample(e).x + u_w.camPosTime.w) + noisePhase;
  return (modPos(phase + PI, TWO_PI) - PI) / max(w, 1e-4);
}

// Stay within the undiluted part of the cove distance field. The outer
// four metres blend to the no-obstacle sentinel in sampleRockField().
fn inCoveRockTile(p: vec2f) -> bool {
  let d = abs(p - vec2f(0.0, 144.0));
  return max(d.x, d.y) < 28.0;
}

// Low, wind-blown spindrift at the forward lip.
@vertex
fn vs_spray_breaker(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> SprayOut {
  let em = emitBuf[ii];
  let e = em.xy;
  let r1 = em.z;
  let r2 = em.w;
  let toE = e - u_w.camPosTime.xz;
  let maxDist = u_w.sprayParams.z;
  if (u_w.shoreWave.x <= 0.0 || dot(toE, toE) > maxDist * maxDist || dot(toE, u_w.camFwdSide.xz) < -10.0) { return deadSpray(); }

  let relative = e - u_w.rockParams.xy;
  let cove = inCoveRockTile(e);
  let nearRock = cove || dot(relative, relative) < 24.0 * 24.0;
  var noisePhase = shoreNoisePhase(e);
  if (nearRock) { noisePhase -= rockPhaseLag(e, shoreSample(e).x); }
  let age = crestAge(e, noisePhase) - r1 * 0.17;
  let life = 0.42 + 0.38 * r2;
  if (age <= 0.0 || age >= life) { return deadSpray(); }
  let s = shoreWavesWithSurf(e, shoreSample(e), surfSample(e), noisePhase, shoreGroup(e), 0.0);
  let a = s.wave0.x;
  var strength = s.breaking0 * smoothstep(0.12, 0.46, a);
  if (strength <= 0.01) { return deadSpray(); }
  if (nearRock) {
    // The colliding lip gives way to the directed rock jet. Keep generic
    // spindrift from following an unobstructed path through the silhouette.
    let rock = sampleRockField(e);
    let band = select(vec2f(1.0, 3.6), vec2f(0.35, 1.65), cove);
    strength *= smoothstep(band.x, band.y, rock.z) * (1.0 - smoothstep(0.0, 0.8, rock.w));
    if (strength <= 0.01) { return deadSpray(); }
  }

  let r3 = fract(r1 * 7.9);
  let kind = select(select(MIST, FILAMENT, r1 > 0.30), DROP, r1 > 0.76);
  let c = min(6.0, s.wave0.z / max(s.wave0.y, 1e-4));
  let side = vec2f(-s.dir.y, s.dir.x) * (fract(r1 * 31.7) - 0.5);
  let origin = e + side * 0.65;
  let vel = s.dir * c * (0.45 + 0.34 * fract(r2 * 17.3)) + side;
  let up = (1.4 + 2.4 * r3) * sqrt(min(a, 1.7));
  let radius = select(select(0.007, 0.052 + 0.067 * age, kind == FILAMENT),
                      0.115 + 0.19 * age, kind == MIST);
  let opacity = select(0.68, 0.22, kind == MIST) * strength
              * (1.0 - smoothstep(0.49, 1.0, dot(toE, toE) / (maxDist * maxDist)));
  return ballistic(vec3f(origin.x, 1.18 * a, origin.y), vec3f(vel.x, up, vel.y), gust(),
                   age, life, radius * (0.72 + 0.48 * r2), opacity, kind, r3, vi);
}

@vertex
fn vs_spray_splash(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> SprayOut {
  let slot = ii % 8u;
  let e = u_w.impacts[slot];
  let age = e.z;
  if (e.w <= 0.0 || age >= 0.87) { return deadSpray(); }
  let r1 = hash12(vec2f(f32(ii), 1.7));
  let r2 = hash12(vec2f(f32(ii), 8.3));
  let r3 = hash12(vec2f(f32(ii), 4.1));
  let life = 0.41 + 0.46 * r2;
  let kind = select(select(DROP, FILAMENT, r2 < 0.36), MIST, r2 < 0.09);
  let ang = r1 * TWO_PI;
  let outDir = vec2f(cos(ang), sin(ang));
  let strength = sqrt(min(e.w / 0.2, 1.3));
  let vy = (1.5 + 3.6 * r3 * r3) * strength;
  let xz = e.xy + outDir * (getImpactSize(slot) * (0.6 + 0.5 * r2));
  let vel = outDir * (0.5 + 2.0 * r3) * strength;
  let radius = select(select(0.007, 0.032, kind == FILAMENT), 0.08 + 0.08 * age, kind == MIST);
  return ballistic(vec3f(xz.x, 0.0, xz.y), vec3f(vel.x, vy, vel.y), gust(),
                   age, life, radius, select(0.74, 0.21, kind == MIST), kind, r1, vi);
}

// Trace the incident half of the baked waterline. The crag is asymmetric,
// so a fixed-radius ring would leave a gap of several metres at the flanks.
fn rockImpact(c: vec2f, radius: f32, seed: f32, rangeFade: f32, vi: u32) -> SprayOut {
  let incident = u_w.shoreParams.zw;
  let angle = (seed - 0.5) * 3.54;
  let ray = -incident * cos(angle) + vec2f(-incident.y, incident.x) * sin(angle);
  let guess = c + ray * (0.76 * radius);
  let first = sampleRockField(guess);
  let radialStep = first.z / max(dot(first.xy, ray), 0.57);
  let q = guess - ray * clamp(radialStep, -0.28 * radius, 0.47 * radius);
  let face = sampleRockField(q);
  if (dot(face.xy, face.xy) < 0.25) { return deadSpray(); }
  let n = normalize(face.xy);
  let normalSpeed = -dot(n, incident);
  let exposure = smoothstep(-0.10, 0.48, normalSpeed)
               * smoothstep(-0.18, 0.32, -dot(ray, incident))
               * (1.0 - smoothstep(0.0, 0.8, face.w));
  if (exposure < 0.01) { return deadSpray(); }

  let tick = u_w.camPosTime.w / 0.86 + fract(seed * 731.7);
  let age = fract(tick) * 0.86;
  let id = vec2f(seed * 199.0, floor(tick));
  let r1 = hash12(id);
  let r2 = hash12(id + 13.18);
  let r3 = hash12(id + 45.22);
  let life = 0.41 + 0.45 * r3;
  if (age >= life) { return deadSpray(); }
  let gap = 0.08 + 0.31 * r1;
  let e = q + n * (gap - face.z);
  // Recover the same wall pressure as interact(), evaluated at launch.
  // The return wave travels twice the distance from the wall. A smaller
  // second crest can drive a low wash between primary impacts.
  let sh = shoreSample(e);
  let tr = travelSample(e);
  let noisePhase = shoreNoisePhase(e);
  let incidentPhase = noisePhase - rockPhaseLag(e, sh.x);
  let group = shoreGroup(e);
  let omega = sqrt(GRAVITY * TWO_PI / u_w.shoreWave.y) * u_w.shoreWave.z;
  let k = omega * inverseSqrt(GRAVITY * clamp(-sh.x, 0.42, 14.0));
  let launch = omega * (tr.x + u_w.camPosTime.w - age) + incidentPhase - 2.0 * k * gap;
  let secondary = (launch - incidentPhase) * inverseSqrt(0.61) + incidentPhase * 1.37 + 2.1;
  let pulse = max(smoothstep(-0.38, 0.92, cos(launch)),
                  0.46 * smoothstep(-0.38, 0.92, cos(secondary)));
  let head = u_w.shoreWave.x * group * shoreExposure(shoreDir(sh, tr)) * (0.19 + 1.81 * pulse);
  if (head < 0.035) { return deadSpray(); }

  // The incident normal component turns upward and rebounds off the wall.
  // Transverse momentum carries the two fans around opposite shoulders.
  let impulse = min(sqrt(2.0 * GRAVITY * head * (1.18 + 1.91 * normalSpeed)), 7.45);
  let up = impulse * (0.50 + 0.50 * r3);
  let tangent = incident + n * normalSpeed;
  let vel = n * impulse * (0.08 + 0.27 * r1) + tangent * impulse * (0.25 + 0.20 * r2);
  // Most of the ejected water stays in narrow strands before it breaks
  // into drops. Keep the broad, windborne veil sparse and translucent.
  let filament = r2 < 0.39;
  let mist = r2 < 0.075;
  let kind = select(select(DROP, FILAMENT, filament), SPINDRIFT, mist);
  let strand = (0.043 + 0.048 * r1) * (1.0 - 0.41 * age);
  let size = select(select(0.006 + 0.011 * r1, strand, filament), 0.075 + 0.05 * r1 + 0.12 * age, mist);
  let opacity = select(select(0.83, 0.40, filament), 0.048, mist) * exposure * rangeFade * smoothstep(0.05, 0.45, head);
  let water = waterDisplacementWithShore(e, sh, surfSample(e), noisePhase, group, vec3f(0.0));
  // Retain part of the launch height when the crest retreats during flight.
  let current = smoothstep(-0.38, 0.92, cos(launch + omega * age));
  let retreat = max(pulse - current, 0.0) * min(0.66, head);
  let origin = vec3f(e.x, 0.02 + retreat, e.y) + water.disp;
  return ballistic(origin, vec3f(vel.x, up, vel.y), gust(),
                   age, life, size, opacity, kind, r1, vi);
}

@vertex
fn vs_spray_rock(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> SprayOut {
  let rk = rockBuf[ii];
  let c = rk.xy;
  let rr = rk.z;
  let toE = c - u_w.camPosTime.xz;
  let maxDist = u_w.sprayParams.z;
  if (dot(toE, toE) > maxDist * maxDist || u_w.shoreWave.x <= 0.0) { return deadSpray(); }
  let rangeFade = 1.0 - smoothstep(0.49, 1.0, dot(toE, toE) / (maxDist * maxDist));
  if (rr < 0.0) { return rockImpact(c, -rr, rk.w, rangeFade, vi); }

  let r1 = rk.w;
  let r2 = fract(r1 * 57.31 + 0.13);
  let r3 = fract(r1 * 23.17 + 0.71);
  let dir = shoreDir(shoreSample(c), travelSample(c));
  if (dot(dir, dir) < 0.5) { return deadSpray(); }
  let ang = (r1 - 0.5) * 2.6;
  let ray = -vec2f(dir.x * cos(ang) - dir.y * sin(ang), dir.x * sin(ang) + dir.y * cos(ang));
  var n = ray;
  var e = c + ray * rr * 1.08;
  // The 20 cm piles are analytic. The other cove emitters share the
  // mesh cut used by the water solver, including overlapping boulders.
  let mapped = rr > 0.25 && inCoveRockTile(c);
  var exposure = 1.0;
  var gap = 0.0;
  if (mapped) {
    let field = sampleRockField(e);
    // Reject missing cuts and ambiguous gradients between adjacent rocks.
    if (abs(field.z) > rr * 0.85 + 0.12 || dot(field.xy, field.xy) < 0.25) { return deadSpray(); }
    n = normalize(field.xy);
    if (dot(n, ray) <= 0.0) { return deadSpray(); }
    exposure = smoothstep(-0.06, 0.42, -dot(n, dir)) * (1.0 - smoothstep(0.0, 0.8, field.w));
    if (exposure < 0.01) { return deadSpray(); }
    gap = 0.055 + 0.085 * r1;
    e += n * (gap - field.z);
  }
  // Sample the incoming wave at the wet face, not at a dry rock centre.
  let sh = shoreSample(e);
  let broad = smoothstep(0.16, 1.85, rr);
  let life = (0.32 + 0.36 * broad) * (0.75 + 0.62 * r3);
  let noisePhase = shoreNoisePhase(e);
  var incidentPhase = noisePhase;
  if (mapped) { incidentPhase -= rockPhaseLag(e, sh.x); }
  var age = 0.0;
  var energy = 0.0;
  var y0 = 0.0;
  if (sh.x > -0.3) {
    let swash = swashWithPhase(e, incidentPhase);
    let runup = swash.R * select(2.1, 1.0, mapped);
    let h = max(sh.x, 0.0);
    if (runup < 0.05 || h > runup * 0.9) { return deadSpray(); }
    let arrival = 0.3 * asin(h / runup) / 1.5708;
    age = (swash.s - arrival) * TWO_PI / max(swash.w, 1e-4) - r2 * 0.12;
    energy = max(runup - h, 0.0) * 0.55;
    y0 = h + 0.035;
  } else {
    age = crestAge(e, incidentPhase) - r2 * 0.16;
    // The pressure peak at this point lags the incoming crest by twice
    // the distance to the wall divided by shallow water wave speed.
    age -= 2.0 * gap * inverseSqrt(GRAVITY * clamp(-sh.x, 0.42, 14.0));
    if (age <= 0.0 || age >= life) { return deadSpray(); }
    let sw = shoreWavesWithSurf(e, sh, surfSample(e), incidentPhase, shoreGroup(e), 0.0);
    energy = sw.wave0.x * (0.55 + 0.45 * sw.breaking0);
    y0 = 1.16 * sw.wave0.x;
  }
  if (age <= 0.0 || age >= life || energy <= 0.003) { return deadSpray(); }
  if (mapped) {
    // Evaluate displacement only for live bursts. Keep XZ on the projected
    // contour and follow the reflected crest and retreating sheet in Y.
    let contact = sampleRockField(e);
    if (contact.z < 0.0 || contact.z > 0.30) { return deadSpray(); }
    exposure *= 1.0 - smoothstep(0.0, 0.86, contact.w);
    if (exposure < 0.01) { return deadSpray(); }
    let water = waterDisplacementWithShore(e, sh, surfSample(e), noisePhase, shoreGroup(e), vec3f(0.0));
    if (water.disp.y < sh.x) { return deadSpray(); }
    y0 = water.disp.y + 0.025;
    // Limit energy to the available head. The thin, sliding sheet lifts
    // short fingers along the rock. Only deep, direct strikes eject spray.
    let head = max(0.0, water.disp.y - sh.x);
    energy = min(energy, head * 0.82) * exposure;
  }

  // Narrow posts split the flow. A broad obstacle can convert much more
  // of the incoming wave head into vertical speed. Keep one coherent burst
  // per arrival rather than re-seeding mid-flight when contact history fades.
  let splash = max(coastalSample(e).w, 0.0);
  let face = max(-dot(n, dir), 0.0);
  let strength = smoothstep(0.02, 0.29, energy) * (0.42 + 0.58 * face);
  let scale = 0.39 + 0.61 * broad;
  let impulse = min(sqrt(2.0 * GRAVITY * energy), MAX_ROCK_LIFT) * scale;
  let up = impulse * (0.34 + 0.66 * r3 * r3);
  let along = select(dir * 0.32, (dir + n * face) * (0.30 * impulse), mapped);
  let vel = n * impulse * (0.13 + 0.36 * r2) + along;
  let analytic = select(select(DROP, FILAMENT, r2 < 0.39), MIST, r2 < 0.10);
  // Vary the type independently of launch time, so the front does not
  // turn from mist into drops all at once. Retain the pier emitters.
  let spraySeed = fract(r1 * 91.47 + 0.37);
  let tear = select(DROP, FILAMENT, spraySeed < 0.44);
  let kind = select(analytic, select(tear, SPINDRIFT, spraySeed < 0.065), mapped);
  let finger = select(0.036 + 0.023 * age, (0.016 + 0.026 * r3) * (1.0 - 0.51 * age), mapped);
  let radius = select(select(0.008, finger, kind == FILAMENT), 0.071 + 0.13 * age, kind >= MIST);
  let alpha = select(select(0.91, 0.23, kind == MIST), 0.12, kind == SPINDRIFT)
            * select(1.0, 0.53, mapped && kind == FILAMENT);
  let opacity = alpha * strength * exposure * (0.73 + 0.27 * broad + 0.32 * splash) * rangeFade;
  return ballistic(vec3f(e.x, y0, e.y), vec3f(vel.x, up, vel.y), gust(),
                   age, life, radius * (0.62 + 0.38 * broad), opacity, kind, r3, vi);
}
