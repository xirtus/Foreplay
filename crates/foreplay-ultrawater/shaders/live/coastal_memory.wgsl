// Generated from Ultra Water (MIT, (c) 2026 Humpalumps) src/water/CoastalMemory.js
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
@group(0) @binding(1) var<uniform> u_tick: vec4f;
@group(0) @binding(2) var linClampSmp: sampler;
@group(0) @binding(3) var shoreTex: texture_2d<f32>;
@group(0) @binding(4) var travelTex: texture_2d<f32>;
@group(0) @binding(5) var surfTex: texture_2d<f32>;
@group(0) @binding(6) var detailTex: texture_2d<f32>;
@group(0) @binding(7) var<storage, read> circles: array<vec4f>;
@group(0) @binding(8) var prevTex: texture_2d<f32>;
@group(0) @binding(9) var nextTex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(10) var rockField: texture_2d_array<f32>;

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
  let t = u_tick.x * u_w.shoreWave.z;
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
  let t = u_tick.x;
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
  let wave = uprush(xz, A * smoothstep(0.35, 0.8, length(sh.zw)), o.w * u_tick.x + phase);
  o.R = wave.x;
  o.s = wave.y;
  return o;
}

fn swashAt(xz: vec2f) -> Swash {
  return swashWithPhase(xz, shoreNoisePhase(xz));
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

    let primary = wMain * (tr.x + u_tick.x) + noisePhase;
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
  let tTr = tr.x + u_tick.x;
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
  let tTr = tr.x + u_tick.x;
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



@compute @workgroup_size(8, 8)
fn cs_coastal_memory(@builtin(global_invocation_id) gid: vec3u) {
  let pixel = vec2i(gid.xy);
  let detail = textureLoad(detailTex, pixel, 0);
  let bed = detail.x;
  let uv = (vec2f(gid.xy) + 0.5) / 256.0;
  let xz = (uv - 0.5) * 64.0 + vec2f(0.0, 144.0);
  let rock = textureLoad(rockField, pixel, 1, 0);
  let obstacle = circles[u32(detail.w)];
  let radial = xz - obstacle.xy;
  let radius = obstacle.z;
  let pile = abs(radius - 0.2) < 0.0001;
  let pileGap = select(64.0, length(radial) - radius, pile);
  let sdf = min(rock.z, pileGap);
  let lee = max(rock.w, select(0.0, detail.z, pile));
  if (u_tick.z == 0.0 || sdf < 0.0 || bed > 1.75) {
    textureStore(nextTex, pixel, vec4f(0.0));
    return;
  }
  let sh = shoreSample(xz);
  let edgeDist = 32.0 * max(abs(2.0 * uv.x - 1.0), abs(2.0 * uv.y - 1.0));
  let extraDistance = textureLoad(rockField, pixel, 3, 0).x * (1.0 - smoothstep(28.0, 32.0, edgeDist));
  let omega = sqrt(9.81 * TWO_PI / u_w.shoreWave.y) * u_w.shoreWave.z;
  // The speed of the wave uses the shared coarse bed. Resolve the actual
  // wet edge against the fine bed sampled at this cell's centre.
  let noisePhase = shoreNoisePhase(xz) - omega * extraDistance * inverseSqrt(9.81 * clamp(-sh.x, 0.65, 14.0));
  let wave = shoreWavesWithSurf(xz, sh, surfSample(xz), noisePhase, shoreGroup(xz), 0.0);
  let sw = swashWithPhase(xz, noisePhase);
  let phase = wave.wave0.w;
  let compression = smoothstep(0.35, 0.98, cos(phase));
  let shallow = 1.0 - smoothstep(1.4, 3.8, -bed);
  let power = smoothstep(0.025, 0.25, wave.wave0.x);
  let wall = 1.0 - smoothstep(0.0, 1.05, sdf);
  // Keep the filtered magnitude. Where two rock normals cancel there
  // is no single wall to redirect the flow or produce a spray impulse.
  let normal = select(rock.xy, radial / max(length(radial), 0.0001), pileGap < rock.z);
  let face = max(0.0, -dot(normal, sw.dir)) * wall;
  let stroke=swashStroke(sw.s);
  let level=sw.R*(1.-.87*lee)*stroke.x;
  let wet = smoothstep(-0.035, 0.025, level - bed);
  let film = wet * smoothstep(0.01, 0.08, sw.R);
  let edge = film * (1.0 - smoothstep(0.02, 0.18, level - bed));
  let collision = face * max(power * compression, edge) * (1.0 - lee);
  let white = clamp(max(wave.foam * (0.75 + 0.35 * compression), wave.lip)
      * shallow * (1.0 - lee) + collision * 0.9 + edge * (.115+.39*clamp(RUN_SCALE*stroke.y,0.,1.)), 0.0, 1.0);
  // A shared incoming direction keeps the patch length stationary over
  // long sessions. The actual transport below still follows local currents.
  let patches = vnoise(xz * 0.84 - u_w.shoreParams.zw * (u_tick.x * 0.42));
  let remnant = white * (0.24 + 0.76 * smoothstep(0.13, 0.86, patches));

  // Semi-Lagrangian backtrace. The front splits around impermeable walls.
  // Where the backtrace intersects even a thin pile, retain the local cell
  // rather than importing foam from the far side. Wetness never advects.
  let shoreSpeed = 0.22 + 1.55 * compression * power;
  // Time derivative of the rendered swash excursion. At the crest
  // both branches reach zero, then the remnants flow back downhill.
  let runSpeed=clamp(omega*swashExcursion()*stroke.y/TWO_PI,-1.77,1.77)*film;
  let speed = mix(shoreSpeed, runSpeed, smoothstep(-0.42, -0.12, bed));
  let flow = sw.dir * (speed * (1.0 - 0.8 * lee));
  var stepBack = (flow - normal * dot(flow, normal) * wall) / 60.0;
  if (pileGap < min(1., rock.z)) {
    let f = radius * radius / max(dot(radial, radial), radius * radius)
          * (1. - smoothstep(.48, 1., pileGap));
    let bend = flow - 2. * normal * dot(normal, flow);
    let bypass = flow + f * bend;
    stepBack = mix(stepBack, bypass / 60.0, 1. - smoothstep(.6, 1., pileGap));
  }
  // At 60 Hz the longest deflected step is under 6 cm. Conservatively stop if
  // the signed distance cannot guarantee a clear path to the source.
  if (rock.z * rock.z < dot(stepBack, stepBack)) { stepBack = vec2f(0.0); }
  if (pileGap < 1.05) {
    let along = clamp(dot(radial, stepBack) / max(dot(stepBack, stepBack), 1e-10), 0.0, 1.0);
    let d = radial - stepBack * along;
    if (dot(d, d) < radius * radius) { stepBack = vec2f(0.0); }
  }
  let old = textureSampleLevel(prevTex, linClampSmp, uv - stepBack / 64.0, 0.0);
  let stationary = textureLoad(prevTex, pixel, 0);
  let decay = vec4f(0.9628296404414405, 0.9948849216671609, 0.9979188352992993, 0.9160179684893867);
  let history = vec4f(old.xy, stationary.z, max(stationary.w, 0.0)) * decay * u_tick.y;
  let result = max(history, vec4f(white, remnant, film, collision));
  // Receding water leaves stationary moisture, never airborne splash
  // or floating foam stranded on the exposed beach.
  textureStore(nextTex, pixel, vec4f(result.xy * wet, result.z, result.w * wet - 0.8 * lee));
}
