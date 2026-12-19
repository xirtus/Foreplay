// Generated from Ultra Water (MIT, (c) 2026 Humpalumps) src/water/UnderwaterPass.js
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
  jetWater: array<vec4f, 17>, // water y, slope along, slope across, pressure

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
@group(0) @binding(7) var dstLens: texture_storage_2d<rgba16float, write>;
@group(0) @binding(8) var rockField: texture_2d_array<f32>;
@group(0) @binding(9) var<storage, read_write> lensWet: atomic<u32>;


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
  return vec2f(.117, .315) * along + vec2f(.245, -.321) * t - vec2f(1.77, .35);
}

fn shortCrossK() -> vec2f {
  let w = sqrt(9.81 * TWO_PI / u_w.shoreWave.y) * u_w.shoreWave.z;
  return vec2f(-u_w.shoreParams.w, u_w.shoreParams.z) * (.08 * w);
}
fn shortPhase(xz: vec2f, primary: f32) -> f32 {
  return primary * 1.2803688 + 2.8 - dot(xz - vec2f(0.,144.), shortCrossK());
}

fn shoreNoisePhase(xz: vec2f) -> f32 {
  let bend = dot(vec2f(.69, .21), sin(crossingPhase(xz))) - .41;
  return vnoise(xz * 0.0042) * 9.0 + vnoise(xz * 0.011 + 7.0) * 2.5 + bend;
}

fn shoreGroup(xz: vec2f) -> f32 {
  let t = u_w.camPosTime.w;
  let envelope = 0.45 + 0.55 * vnoise(xz * 0.004 + vec2f(t * 0.021, -t * 0.017));
  return envelope * (.99 + dot(vec2f(.285, .134), cos(crossingPhase(xz))));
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
  let direction=u_w.shoreParams.zw;
  let rills=xz-.84*dot(direction,xz)*direction;
  let ribs=vnoise(rills*1.73+.88*band);
  let reach = amp * (.455 + .352 * band + .102 * ribs);
  let s = fract(phase / TWO_PI + .086 + .048 * (band - .5) + .013 * (ribs - .5));
  return vec2f(reach, s);
}


const RUN_FRACTION = .41;
const RUN_SCALE = .75*RUN_FRACTION;
const EBB_SCALE = .75*(1.-RUN_FRACTION);
fn swashStroke(s:f32)->vec2f {
  let speed=select(-1./(1.-RUN_FRACTION),1./RUN_FRACTION,s<RUN_FRACTION);
  let x=clamp(1.+(s-RUN_FRACTION)*speed,0.,1.);
  let toe=max(.125-x,0.);
  let crest=max(x-.625,0.);
  let distance=(4./3.)*(x-.0625+4.*toe*toe-(4./3.)*crest*crest);
  let rate=(4./3.)*(1.-8.*toe-(8./3.)*crest)*speed;
  return vec2f(distance,rate);
}
fn swashLevel(s:f32)->f32 { return swashStroke(s).x; }

// Invert the two parabolic ends and the linear centre. The local bed
// height gives a physical arrival/departure time for spray and moisture.
fn swashCrossing(depthRatio:f32)->f32 {
  let d=clamp(depthRatio,0.,1.);
  if(d>.75){return 1.-.75*sqrt(1.-d);}
  if(d<1./12.){return sqrt(.1875*d);}
  return .0625+.75*d;
}
fn swashExcursion()->f32 {return min(1.9,2.6*u_w.shoreWave.x);}

fn swashWeight(bed: f32) -> f32 {
  return smoothstep(-0.54, 0.025, bed) * (1.0 - smoothstep(0.81, 1.25, bed));
}



fn getImpactSize(idx: u32) -> f32 {
  return u_w.impactSizes[idx >> 2u][idx & 3u];
}

fn impactWaves(xz: vec2f, kMax: f32) -> vec3f {
  if (u_w.rockParams.w < 0.5) { return vec3f(0.0); }
  var o = vec3f(0.0);
  let end = min(u32(u_w.rockParams.w), 8u);
  for (var i = 0u; i < end; i++) {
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

  let jetWidth = .32 + .082 * s;
  let jetQ = q.x / jetWidth;
  let q2 = jetQ * jetQ;
  let core = exp(-q2);
  let wash = core * smoothstep(.82, 1.76, s);
  var pump = vec3f(0.);
  if (s > 1.62 && s < 16. && q2 < 15.) {
    let t = min(1., (s-1.62)*1.25);
    let endJet = max(0., (s-12.)*.25);
    let a = t*t*(3.-2.*t)-endJet*endJet*(3.-2.*endJet);
    let da = 7.5*t*(1.-t)-1.5*endJet*(1.-endJet);
    let amplitude = .109 * wet * exp(-.26*(s-2.42)) * (1.-smoothstep(.5,1.62,cell/jetWidth));
    let section = (2.*q2-1.)*core;
    let dx = amplitude*a*(6.-4.*q2)*jetQ*core/jetWidth;
    let ds = amplitude*(da-.26*a)*section - .082*jetQ*dx;
    pump = vec3f(amplitude*a*section, side*dx-fwd*ds);
  }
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
  return vec4f(vec3f(h, slope) + pump, foam);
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
  let onset = smoothstep(.134+.073*delay,.245+.069*delay,rel);
  b.strength = onset * limit * (1.0 - smoothstep(0.41, 0.75, delay));
  let shallow = select(0.0, smoothstep(.15,.264,rel), train == 0.0);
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
  let width = psi * (1.38 - .41*b.strength + .49*smoothstep(.16,.49,a)*smoothstep(0.,.79,psi));
  let big = smoothstep(0.2, 0.5, a);
  let tail = max(exp(-max(width, 0.0) * mix(0.58, 1.42, big)),
                 0.47 * smoothstep(.19,.267,rel) * (1.0 - smoothstep(0.3, 2.4, width)));
  b.foam = spill * smoothstep(mix(-.70, -.52, big), 0.0, width) * tail * mix(0.55, 1.0, big);
  if (train == 0.0) {
    b.lip = sqrt(b.strength) * c5 * (1.0 - smoothstep(-.12, .54, psi));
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

fn breakHead(depth:f32,shelter:f32,group:f32,k:f32)->f32 {
  // The maximum crest-to-trough range is (2.12 + 2*.34)*A. Limit
  // the combined height to .762 of the local depth and .134 wavelengths.
  let d = max(0.,min(depth,shelter));
  let ceiling = min(.272*d,.30/max(.001,k));
  return ceiling * (.81+.19*smoothstep(.34,1.25,group));
}

// Approximate k*a*coth(k*d) with a smooth transition from shallow a/d
// to deep k*a. The two wave trains and lip share one horizontal map.
// Reserve at least 23% of the original spacing at coincident crests.
fn orbitCompression(a: f32, k: f32, depth: f32, budget: f32) -> f32 {
  let d = max(depth, 0.55);
  return min(budget, u_w.shoreWave.w * a * sqrt(k * k + 1.0 / (d * d)));
}

fn waveHeight(c:f32,c6:f32,s:f32,pitchK:f32)->f32 {
  let load=2.42*pitchK;
  return c*(.57+(1.42-load)*c) + (.13+load)*c6 - .84682617
       + .1494140625*load + 1.61*pitchK*c*s*s*s;
}
fn faceRise(c:f32,s:f32,pitchK:f32)->f32 {
  // Analytic negative phase derivative for surface lighting.
  let load=2.42*pitchK;
  return (.285+(1.42-load)*c+(.39+3.*load)*c*c*c*c*c)*s
       - 1.61*pitchK*s*s*(3.*c*(2.*c-1.)-.5*s*s);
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
  let wMain = sqrt(9.81 * TWO_PI / u_w.shoreWave.y) * u_w.shoreWave.z;
  let amax = breakHead(depth,S,group,wMain/cel);
  let gate = smoothstep(1.4, 1.05, depth / max(S, 0.05));
  var compression = vec2f(0.);
  for (var i = 0; i < 2; i++) {
    let lambda = u_w.shoreWave.y * select(0.61, 1.0, i == 0);
    let w = sqrt(9.81 * TWO_PI / lambda) * u_w.shoreWave.z;
    let k = w / cel;
    let a = min(u_w.shoreWave.x * env * shoal * group, amax) * select(.34,1.,i == 0);

    let primary = wMain * (tr.x + u_w.camPosTime.w) + noisePhase;
    let ph = select(shortPhase(xz, primary), primary, i == 0);
    let cosPh = cos(ph);
    let c = 0.5 + 0.5 * cosPh;
    let s = sin(ph);
    let rootC = sqrt(max(c, 0.));
    let rel = a / max(depth, 0.05);
    let energy = spillEnergy(a, group, exposure);
    var pitch = select(0.0, 2.0 * u_w.shoreWave.w * a * smoothstep(.135, .267, rel) * smoothstep(.22, .56, depth) * gate, i == 0);
    pitch = min(pitch, .195 / k);
    pitch *= 1.0 - smoothstep(0.03, 0.1, k * cell / TWO_PI);
    let qak = orbitCompression(a, k, depth, select(.13, .39 - .86 * pitch * k, i == 0));
    let c5 = c * c * c * c * c;
    let bl = 1.0 - smoothstep(0.1, 0.3, k * cell / TWO_PI);
    o.disp.y += bl * a * select(2. * rootC * c - .8488264, waveHeight(c,c5*c,s,pitch*k), i == 0);
    let dxz = bl * dir * ((qak / k) * s + pitch * c5 * c);
    o.disp.x += dxz.x;
    o.disp.z += dxz.y;
    let axis = select(dir + shortCrossK() / k, dir, i == 0);
    compression += axis * bl * (qak * cosPh - 3.0 * pitch * k * c5 * s);
    o.slope += bl * axis * (a * k * select(1.5 * rootC * s, faceRise(c,s,pitch*k), i == 0));
    let b = breakerAt(xz, ph, f32(i), a, rel, gate * energy, c5);
    o.foam += b.foam;
    if (i == 0) {
      o.wave0 = vec4f(a, k, w, ph);
      o.breaking0 = b.strength;
      o.lip = b.lip;
      o.residual = b.residual;
    }
  }
  o.slope += compression * (dot(dir, o.slope) / max(1. - dot(dir, compression), .2));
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

fn shoreWavesFrag(xz: vec2f, sh: vec4f, coast: vec3f, cell: f32, flow: vec4f) -> ShoreFrag {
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
  let a0 = min(baseAmp,breakHead(depth,S,group,k0));
  let ph0 = w0 * tTr + noisePhase;
  o.wave0 = vec4f(a0, k0, w0, ph0);
  if (a0 == 0.) { return o; }
  let cos0 = cos(ph0);
  let c0 = 0.5 + 0.5 * cos0;
  let s0 = sin(ph0);
  let rel0 = a0 * invDepth;
  let energy0 = spillEnergy(a0, group, exposure);
  var pitch = 2.0 * u_w.shoreWave.w * a0 * smoothstep(.135, .267, rel0) * smoothstep(.22, .56, depth) * gate;
  pitch = min(pitch, .195 / k0) * (1.0 - smoothstep(0.03, 0.1, k0 * cellOver2Pi));
  let qak0 = orbitCompression(a0, k0, depth, .39 - .86 * pitch * k0);
  let c0_2 = c0 * c0;
  let c0_5 = c0_2 * c0_2 * c0;
  let bl0 = 1.0 - smoothstep(0.1, 0.3, k0 * cellOver2Pi);
  let compression0 = bl0 * (qak0 * cos0 - 3.0 * pitch * k0 * c0_5 * s0);

  let b0 = breakerAt(xz, ph0, 0.0, a0, rel0, gate * energy0, c0_5);
  o.foam = b0.foam;
  o.lip = b0.lip;
  o.residual = b0.residual;

  // Wave 1 (secondary crossed harmonic — pitch is identically 0, no c5, no lip/residual!)
  let w1 = w0 * 1.2803688; // 1 / sqrt(0.61)
  let k1 = w1 * invCel;
  let a1 = .34*a0;
  let ph1 = shortPhase(xz, ph0);
  let cos1 = cos(ph1);
  let c1 = 0.5 + 0.5 * cos1;
  let s1 = sin(ph1);
  let cp1 = sqrt(max(c1, 0.));

  let qak1 = orbitCompression(a1, k1, depth, .13);
  let bl1 = 1.0 - smoothstep(0.1, 0.3, k1 * cellOver2Pi);
  // Differentiate the combined surface, including the attenuated orbit
  // beside rock walls. The swash sheet already supplies its own normal.
  let axis0 = dir + flow.xy;
  let axis1 = axis0 + shortCrossK() / k1;
  let compression = flow.w * (axis0 * compression0 + axis1 * (bl1 * qak1 * cos1));
  let jacobian = max(1. - dot(dir, compression), .2);
  let rise = axis0 * (bl0 * a0 * k0 * faceRise(c0,s0,pitch*k0))
           + axis1 * (1.5 * bl1 * a1 * k1 * cp1 * s1);
  let sheet = select(0.0, swashWeight(sh.x), sdf < 60.0);
  o.slope = (1. - sheet) * (rise + compression * (dot(dir, rise) / jacobian));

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
  
  let gate = smoothstep(1.4, 1.05, depth / max(S, 0.05));
  let baseAmp = u_w.shoreWave.x * env * shoal * group;
  let tTr = tr.x + u_w.camPosTime.w;
  let cellOver2Pi = cell * (1.0 / TWO_PI);

  let w0 = sqrt(9.81 * TWO_PI / u_w.shoreWave.y) * u_w.shoreWave.z;
  let k0 = w0 * invCel;
  let a0 = min(baseAmp,breakHead(depth,S,group,k0));
  if (a0 == 0.) { return vec3f(0.); }
  let ph0 = w0 * tTr + noisePhase;
  let c0 = 0.5 + 0.5 * cos(ph0);
  let s0 = sin(ph0);
  let rel0 = a0 / max(depth, 0.05);
  var pitch = 2.0 * u_w.shoreWave.w * a0 * smoothstep(.135, .267, rel0) * smoothstep(.22, .56, depth) * gate;
  pitch = min(pitch, .195 / k0) * (1.0 - smoothstep(0.03, 0.1, k0 * cellOver2Pi));
  let qak0 = orbitCompression(a0, k0, depth, .39 - .86 * pitch * k0);
  let c0_2 = c0 * c0;
  let c0_6 = c0_2 * c0_2 * c0_2;
  let bl0 = 1.0 - smoothstep(0.1, 0.3, k0 * cellOver2Pi);
  var disp = vec3f(0.0);
  disp.y = bl0 * a0 * (waveHeight(c0,c0_6,s0,pitch*k0));
  let dxz0 = bl0 * dir * ((qak0 / k0) * s0 + pitch * c0_6);
  disp.x = dxz0.x;
  disp.z = dxz0.y;

  let w1 = w0 * 1.2803688;
  let k1 = w1 * invCel;
  let a1 = .34*a0;
  let ph1 = shortPhase(xz, ph0);
  let c1 = 0.5 + 0.5 * cos(ph1);
  let s1 = sin(ph1);
  let cp1 = sqrt(max(c1, 0.));
  let qak1 = orbitCompression(a1, k1, depth, .13);
  let bl1 = 1.0 - smoothstep(0.1, 0.3, k1 * cellOver2Pi);
  disp.y += bl1 * a1 * (2. * cp1 * c1 - .8488264);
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
  stroke: vec2f,
};

// Local shallow-water boundary condition shared with waterAt. The field is
// the signed distance to the actual mean-waterline cuts of the rock meshes.
fn interact(xz: vec2f, sh: vec4f, base: vec3f, noisePhase: f32, group: f32, surf: f32) -> BoundaryWave {
  var out = BoundaryWave(base, vec4f(0.0), noisePhase, vec2f(0.0), 0.0, 1.0, vec2f(.5,0.));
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
    out.stroke=swashStroke(wave.y);
    let reach=wave.x*out.stroke.x*(1.-.87*lee);
    let sheet = reach - bed;
    // Limit uprush to a thin wedge. Let the dry part intersect the sand
    // below the surface, so depth testing exposes the receding waterline.
    let weight = swashWeight(bed);
    let push=clamp(RUN_SCALE*out.stroke.y,0.,1.);
    let intake=smoothstep(-.21,.023,bed);
    let filling=mix(.62,.29+.29*push,intake);
    let head=max(sheet,0.)*filling;
    let skin=head/(1.+4.1*head*intake);
    let mound=push*smoothstep(.0,.034,sheet)*(1.-smoothstep(.034,.116,sheet));
    let layer=clamp(min(0.,sheet)*.62+skin+.010*mound,-.22,.135);
    h=mix(h,bed+layer,weight);
    offset *= 1.0 - 0.96 * weight;
    out.orbitScale *= 1.0 - 0.96 * weight;
    // A thin layer hugs the sloping beach. Use a smooth, bounded normal
    // instead of exposing the individual triangles at glancing angles.
    let slope=dir*weight*(.033+.041*smoothstep(.072,.28,sheet)
             +intake*(.024*(1.-push)+.021*mound-.026*push*(1.-smoothstep(.0,.034,sheet))));
    out.contact.x = slope.x;
    out.contact.y = slope.y;
    let edge = smoothstep(-0.025, 0.025, sheet) * (1.0 - smoothstep(0.05, 0.19, sheet));
    let airSupply=.17+.41*out.stroke.x+.51*push;
    out.contact.z=edge*weight*min(1.,airSupply)*smoothstep(.025,.13,wave.x);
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
    let head = min(amp, .272 * min(max(-bed, 0.0), surf) + 0.035);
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
    let secondary = shortPhase(xz, phase - 2.0 * k * gap);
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

// Analytic cut through the paired 20 cm piles in scene/cove.js.
// Project onto the pier tangent before rounding to the nearest bay.
// Each influence radius is shorter than half the nearest spacing.
fn pierRadial(p: vec2f) -> vec2f {
  let u = (p.y - 124.) / 39.;
  let g = (2. + 12. * u) / 39.;
  let dx = p.x - (12. + (2. + 6. * u) * u);
  let t = clamp(round(10. * (u + dx * g / (39. * (1. + g*g)))), 0., 10.) * .1;
  let side = normalize(vec2f(39., -2. - 12. * t));
  let v = p - vec2f(12. + (2. + 6. * t) * t, 124. + 39. * t);
  return v - side * select(-1.29, 1.29, dot(v, side) > 0.);
}

fn inPier(p: vec2f) -> bool {
  return all(abs(p - vec2f(16., 143.5)) < vec2f(7., 21.5));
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
  let cell = exp2(lod.z - 1.) * u_w.cascadeLengths.z / N_TEX;
  d += shoreDispOnly(xz, sh, S, phase, group, cell);
  d.y += impactWaves(xz + d.xz, 1. / cell).x;
  var response = interact(xz, sh, d, phase, group, S);
  response.flow += path.yz * (1.0 - min(length(response.flow), 1.0));
  if (sh.y < 180.0 && sh.x < 0.9 && u_w.shoreWave.x > 0.0) {
    // Lateral derivative of the phase offsets above, divided by the
    // local primary wave number. No extra fragment texture accesses.
    let bend = dot(vec2f(.69, .21) * vec2f(.117, .315), cos(crossingPhase(xz)));
    let invK = sqrt(clamp(-sh.x, 0.3, 14.0) * u_w.shoreWave.y / TWO_PI) / u_w.shoreWave.z;
    response.flow -= vec2f(-u_w.shoreParams.w, u_w.shoreParams.z) * clamp(bend * invK, -.42, .42);
  }
  // Resolve a tumbling crest as crossed short gravity waves. Suppress
  // wavelengths below the mesh resolution before evaluating their phases.
  let p = xz + response.disp.xz;
  let activeHead = smoothstep(.15, .86, response.disp.y)
                 * smoothstep(.15, .72, -sh.x) * (1. - smoothstep(3.6, 6.8, -sh.x))
                 * (1. - smoothstep(.09, .29, cell)) * (1. - response.contact.w)
                 * smoothstep(.08, .32, u_w.shoreWave.x);
  if (activeHead > 0.) {
    let dMain = u_w.shoreParams.zw;
    let tangent = vec2f(-dMain.y, dMain.x);
    let kA = dMain * 3.81 + tangent * 2.72;
    let kB = dMain * 6.24 - tangent * 6.13;
    let ph = vec2f(dot(kA, p), dot(kB, p))
           - vec2f(6.78, 9.26) * u_w.camPosTime.w * u_w.shoreWave.z
           + vec2f(.78, -1.1) * phase;
    let w = sin(ph);
    let amp = vec2f(.078, .032) + .043 * w.yx;
    let dh = cos(ph) * amp * activeHead;
    let tilt = dh.x * kA + dh.y * kB;
    response.disp.y += activeHead * (w.x * amp.x + .032 * w.y);
    response.contact.x += tilt.x;
    response.contact.y += tilt.y;
    response.contact.z = max(response.contact.z, activeHead * smoothstep(.34, 1.0, .63 * w.x + .37 * w.y));
  }

  // Pressure is evaluated in displaced world coordinates. This keeps the
  // run-up attached to the timber as the horizontal wave orbit moves past.
  if (inPier(p) && u_w.shoreWave.x > 0.) {
    let radial = pierRadial(p);
    let radius = length(radial);
    if (radius < 1.20) {
      let gap = max(0., radius - .20);
      let n = radial / max(.10, radius);
      let incident = shoreDir(sh, travelSample(xz));
      let face = -dot(n, incident);
      let strike = smoothstep(-.28, .91, face);
      let pulse = smoothstep(-.21, .73, response.disp.y);
      let wet = smoothstep(.0, .23, response.disp.y - sh.x) * smoothstep(.03, .36, u_w.shoreWave.x);
      let strength = wet * (.21 + .79 * pulse);
      let envelope = 1. - smoothstep(0., 1., gap);
      let skirt = clamp(gap / .43, 0., 1.);
      let toe = 1. - skirt * skirt * (3. - 2. * skirt);
      let rise = strength * (.053 + .143 * strike);
      // Outgoing capillary-gravity ripple and the differentiated contact head.
      let ring = 13.7 * gap - 11.59 * u_w.camPosTime.w * u_w.shoreWave.z;
      let ripple = .021 * strength * (.35 + .65 * strike) * (1. - smoothstep(.05, .22, cell));
      let slope = -rise * (6. / .43) * skirt * (1. - skirt)
                + ripple * (13.7 * cos(ring) * envelope - sin(ring) * 6. * gap * (1. - gap));
      let wrap = wet * (.37 + .63 * pulse) * (.47 + .53 * strike)
               * max(toe, envelope * (.66 + .24 * sin(ring)));
      response.disp.y += rise * toe + ripple * sin(ring) * envelope;
      response.contact.x += slope * n.x;
      response.contact.y += slope * n.y;
      response.contact.z = max(response.contact.z, wrap);
      response.contact.w = max(response.contact.w, .33 * wet * toe * max(0., -face));
      response.rockWash = max(response.rockWash, wrap);
    }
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


// Invert horizontal displacement at the footprint used by vs_ocean.
// Even when every FFT tap selects mip zero, the signed LOD controls the
// breaker pitch. A constant zero LOD can move the waterline by over 10 cm.
fn lensHeight(q: vec2f) -> f32 {
  var p = q;
  var previous = vec2f(0.0);
  var cell = 0.0;
  var d = vec3f(0.0);
  for (var i = 0; i < 8; i++) {
    cell = max(distance(p, u_w.camPosTime.xz), u_w.waveDampGrid.z) * u_w.waveDampGrid.w;
    let lod = log2(max(vec3f(cell * N_TEX) / u_w.cascadeLengths.xyz, vec3f(1e-4))) + 1.0;
    d = waterDisplacement(p, lod);
    let residual = (q - p) - d.xz;
    if (dot(residual, residual) < 9e-8) { break; }
    // Follow each ordinary step with a bounded secant correction.
    // This damps the oscillation of the inverse on steep wave faces.
    var stepSize = 1.0;
    if ((i & 1) != 0) {
      let denom = max(dot(previous, previous - residual), 1e-10);
      stepSize = clamp(dot(previous, previous) / denom, 0.45, 1.5);
    }
    previous = residual;
    p += stepSize * residual;
  }
  return d.y + wakeWave(wakeCoords(q), cell).x;
}

@compute @workgroup_size(8, 8, 1)
fn cs_uw_lens(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= 64u || gid.y >= 36u) { return; }
  let uv = (vec2f(gid.xy) + 0.5) / vec2f(64.0, 36.0);
  // WebGPU Reversed-Z near plane is ndcZ = 1.0, Y-down UV -> ndcY = 1.0 - uv.y * 2.0
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let v = u_w.invProjMat * vec4f(ndc, 1.0, 1.0);
  let viewNear = v.xyz / max(abs(v.w), 1e-6) * select(1.0, -1.0, v.w < 0.0);
  // A ray crossing the visible surface already has an explicit side tag.
  // Probe untagged rays 12 mm inside the frustum to overlap the tagged
  // region despite polar triangle and lens texture interpolation error.
  let nearW = (u_w.camWorld * vec4f(viewNear * 1.1, 1.0)).xyz;
  let depth = lensHeight(nearW.xz) - nearW.y;
  // Keep a 1 mm margin around zero. One wet sample anywhere on the
  // near plane retains the entire shaft map, including all filter taps.
  if (u_w.camFwdSide.w < -0.5 && !(depth <= -0.001)) { atomicStore(&lensWet, 1u); }
  textureStore(dstLens, vec2i(gid.xy), vec4f(depth, 0.0, 0.0, 1.0));
}
