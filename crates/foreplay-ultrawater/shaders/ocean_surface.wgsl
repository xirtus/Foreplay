// Generated from Ultra Water (MIT, (c) 2026 Humpalumps) src/water/OceanSurface.js OCEAN_SURFACE_WGSL
// by tools/extract-shaders.mjs. Do not edit by hand: change the generator or port the change.
const PI:f32=3.14159265;const INV_PI:f32=0.31830989;const TWO_PI:f32=6.28318531;
fn safeNormalize(v:vec3f,fb:vec3f)->vec3f{let d=dot(v,v);return select(fb,v*inverseSqrt(d),d>1e-30);}
fn fSch(c:f32,F:vec3f)->vec3f{let x=clamp(1.0-c,0.0,1.0);let x2=x*x;return F+(vec3f(1.0)-F)*(x2*x2*x);}
fn gSqrt(x:f32,a2:f32)->f32{return sqrt(x*x*(1.0-a2)+a2);}
fn dGgx(nh:f32,a:f32)->f32{let k=a/max(1.0-nh*nh+(nh*a)*(nh*a),1e-8);return k*k*INV_PI;}
fn vGgx(nv:f32,nl:f32,a:f32)->f32{let a2=a*a;return 0.5/max(nl*gSqrt(nv,a2)+nv*gSqrt(nl,a2),1e-5);}
fn envBrdfAB(r:f32,nv:f32)->vec2f{let a=r*r;let a2=a*a;let t=a/(nv+a);let x=1.0-nv;let x2=x*x;let E=clamp(1.0-(a2*(0.4*nv+0.2*a)+2.0*t*(1.0-t)*(0.1+a))/(1.0+0.5*a),0.05,1.0);let B=min((x2*x2*x+2.6*a*x2*x)/(1.0+80.0*a2+5.0*t*r),E);return vec2f(E-B,B);}
fn specE(F0:vec3f,ab:vec2f)->vec3f{return clamp((F0*ab.x+vec3f(ab.y))*(vec3f(1.0)+F0*(1.0/max(ab.x+ab.y,0.05)-1.0)),vec3f(0.0),vec3f(1.0));}
fn boxL(L0:vec3f,R:vec3f,aw:f32)->vec3f{let c=dot(L0,R)*R-L0;return safeNormalize(L0+c*clamp(aw/max(length(c),1e-4),0.0,1.0),L0);}
fn boxSp(nh:f32,nv:f32,nl:f32,a:f32,fl:f32)->f32{return dGgx(nh,a)*(PI*a*a)*clamp(4.0*nv*nl*vGgx(nv,nl,a),0.0,1.0)*fl;}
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


// Group 0: Shared uniforms + samplers + simulation / shore / sky / shadow textures (10 sampled textures)
@group(0) @binding(0) var<uniform> u_w: WaterShared;
@group(0) @binding(1) var linRepSmp: sampler;
@group(0) @binding(2) var linClampSmp: sampler;
@group(0) @binding(3) var cmpSmp: sampler_comparison;
@group(0) @binding(4) var dispArray: texture_2d_array<f32>;
@group(0) @binding(5) var slopeArray: texture_2d_array<f32>;
@group(0) @binding(6) var shoreTex: texture_2d<f32>;
@group(0) @binding(7) var travelTex: texture_2d<f32>;
@group(0) @binding(8) var surfTex: texture_2d<f32>;
@group(0) @binding(9) var skyCube: texture_cube<f32>;
@group(0) @binding(10) var foamTex: texture_2d<f32>;
@group(0) @binding(11) var sunShadowTex: texture_depth_2d;
@group(0) @binding(12) var floatShadowTex: texture_depth_2d;
@group(0) @binding(13) var<storage, read> slopeVar: array<vec4f, 1>;
@group(0) @binding(15) var rockField: texture_2d_array<f32>;

// Group 1: Dynamic per-resize frame textures (3 sampled textures)
@group(1) @binding(0) var sceneColorTex: texture_2d<f32>;
@group(1) @binding(1) var sceneDepthTex: texture_depth_2d;
@group(1) @binding(2) var reflTex: texture_2d<f32>;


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


@group(0) @binding(14) var coveHistory: texture_2d_array<f32>;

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


fn sampleFloatShadow(p: vec3f) -> f32 {
  let bias = u_w.sunColorFloatBias.w;
  if (bias <= 0.0) { return 1.0; }
  let sc = u_w.floatShadowMatrix * vec4f(p, 1.0);
  let uv = vec2f(sc.x * 0.5 + 0.5, 0.5 - sc.y * 0.5);
  let z = sc.z;
  if (any(uv <= vec2f(0.0)) || any(uv >= vec2f(1.0)) || z <= 0.0 || z >= 1.0) { return 1.0; }
  return textureSampleCompareLevel(floatShadowTex, cmpSmp, uv, clamp(z - bias, 0.0, 1.0));
}

fn sampleSunShadowOnly(p: vec3f) -> f32 {
  let sc = u_w.sunShadowMatrix * vec4f(p, 1.0);
  let uv = vec2f(sc.x * 0.5 + 0.5, 0.5 - sc.y * 0.5);
  let z = sc.z;
  if (any(uv <= vec2f(0.0)) || any(uv >= vec2f(1.0)) || z <= 0.0 || z >= 1.0) { return 1.0; }
  return textureSampleCompareLevel(sunShadowTex, cmpSmp, uv, clamp(z - u_w.sunDirBias.w, 0.0, 1.0));
}

fn sampleCombinedShadow(p: vec3f) -> f32 {
  return min(sampleSunShadowOnly(p), sampleFloatShadow(p));
}


// Specialize the three existing raster states. The crossing pipeline
// alone needs both the underside and above-water shading paths.
override FACE_MODE: i32 = 0;
override SKIP_DEBUG: bool = false;
struct OceanVsOut {
  @builtin(position) clip: vec4f,
  @location(0) worldPos: vec3f,
  @location(1) vXZ: vec2f,
  @location(2) coast: vec4f, // breaker limit, swell phase, wave group and wind slick
  @location(3) wake: vec4f,
  @location(4) contact: vec4f,
  @location(5) flow: vec4f, // xz flow correction, shed foam, horizontal orbit scale
};

@vertex
fn vs_ocean(@location(0) localXZ: vec2f) -> OceanVsOut {
  let r = length(localXZ);
  let scale = select(u_w.waveDampGrid.z, 1.0, r > 6000.0);
  let camPos = u_w.camPosTime.xyz;
  let xz = camPos.xz + localXZ * scale;
  let cell = max(r, 1.0) * u_w.waveDampGrid.w * scale;

  // Conservative sphere-frustum cull in view space before 10+ texture fetches (~72% of 360-deg polar grid culled!)
  let vp0 = (u_w.viewMat * vec4f(xz.x, 0.0, xz.y, 1.0)).xyz;
  let margin = max(32.0, cell * 4.5);
  let depthF = max(-vp0.z, 0.0);
  let p00 = u_w.projMat[0][0];
  let p11 = u_w.projMat[1][1];
  if (r < 2550.0 && (
    vp0.z > margin
    || abs(vp0.x) * p00 > depthF + margin * length(vec2f(p00, 1.0))
    || abs(vp0.y) * p11 > depthF + margin * length(vec2f(p11, 1.0))
  )) {
    return OceanVsOut(u_w.viewProj * vec4f(xz.x, 0.0, xz.y, 1.0), vec3f(xz.x, 0.0, xz.y), xz, vec4f(6.0, 0.0, 0.5, 0.5), vec4f(0.0), vec4f(0.0), vec4f(0.0));
  }

  let sh = shoreSample(xz);
  let surf = surfSample(xz);
  var noisePhase = 0.0;
  var group = 0.5;
  // Keep the low-frequency fields valid on both sides of the active surf
  // band. Interpolate the phase itself, never an angle wrapped at 2π.
  if (sh.y < 230.0 && sh.x < 12.0 && u_w.shoreWave.x > 0.0) {
    noisePhase = shoreNoisePhase(xz);
    group = shoreGroup(xz);
  }

  let lod = log2(max(vec3f(cell * N_TEX) / u_w.cascadeLengths.xyz, vec3f(1e-4))) + 1.0;
  let water = waterDisplacementWithShore(xz, sh, surf, noisePhase, group, lod);
  let d = water.disp;

  var wp = vec3f(xz.x + d.x, d.y, xz.y + d.z);
  let wake = wakeCoords(wp.xz);
  wp.y += wakeWave(wake, cell).x;
  if (wp.y < 0.0 && sh.x > -12.0) {
    let dc = distance(wp.xz, camPos.xz);
    wp.y = max(wp.y, min(shoreSample(wp.xz).x + 0.04 + 2e-7 * dc * dc, 0.0));
  }
  let slick = vnoise(xz * vec2f(0.054, 0.137) + u_w.camPosTime.w * vec2f(-0.041, 0.013));
  return OceanVsOut(u_w.viewProj * vec4f(wp, 1.0), wp, xz, vec4f(surf, water.phase, group, slick), wake, water.contact, vec4f(water.flow, water.rockWash, water.orbitScale));
}

// Both temporal glitter samples invert the same cumulative distribution.
// Preserve each sample's cutoff while advancing its probabilities once.
fn poissonPair(lam: f32, u: vec2f, initial: f32) -> vec2f {
  if (lam > 6.0) { return max(vec2f(0.0), lam + sqrt(lam) * log(u / (1.0 - u)) / 1.702); }
  var p = initial;
  var F = p;
  var n = vec2f(0.0);
  for (var k = 0; k < 14; k++) {
    let pending = u > vec2f(F);
    if (!any(pending)) { break; }
    n += select(vec2f(0.0), vec2f(1.0), pending);
    p *= lam / f32(k + 1);
    F += p;
  }
  return n;
}

fn skyLod(dirIn: vec3f, lod: f32) -> vec3f {
  let d = vec3f(dirIn.x, max(dirIn.y, 0.0), dirIn.z);
  return textureSampleLevel(skyCube, linClampSmp, d, lod).rgb;
}

fn sampleSceneDepthRZ(uv: vec2f, dim: vec2i) -> f32 {
  let px = clamp(vec2i(uv * vec2f(dim)), vec2i(0), dim - vec2i(1));
  return textureLoad(sceneDepthTex, px, 0);
}

@fragment
fn fs_ocean(i: OceanVsOut, @builtin(front_facing) ff: bool) -> @location(0) vec4f {
  // Compute screen derivatives once in uniform control flow (enables sparse textureSampleGrad branches!)
  let dxXZ = dpdx(i.vXZ);
  let dyXZ = dpdy(i.vXZ);
  let dxW = dpdx(i.worldPos.xz);
  let dyW = dpdy(i.worldPos.xz);
  let fwXZ = abs(dxXZ) + abs(dyXZ);
  let camPos = u_w.camPosTime.xyz;
  let tTime = u_w.camPosTime.w;
  let res = u_w.resolutionNearFar.xy;
  let resI = vec2i(res);
  let nearP = u_w.resolutionNearFar.z;
  let farP = u_w.resolutionNearFar.w;
  let sunDir = u_w.sunDirBias.xyz;
  let sunColor = u_w.sunColorFloatBias.xyz;
  let absorption = u_w.absorptionSkyLod.xyz;
  let skyMaxLod = u_w.absorptionSkyLod.w;
  let scatterCol = u_w.scatterGlint.xyz;
  let glint = u_w.scatterGlint.w;
  let foamTint = u_w.foamTintCaustic.xyz;
  let unresolved = max(0.003 + 0.00512 * u_w.shoreParams.y - slopeVar[0].x, 0.0);

  // Sparse cascade sampling via textureSampleGrad skips cascade 0 fetches on all shallow lagoon water!
  let sh = shoreSample(i.vXZ);
  let depthBelow = -sh.x;
  let damp = cascadeDamp(depthBelow);
  let invL = vec4f(1.0) / u_w.cascadeLengths;
  var s0 = vec4f(0.0);
  var t0 = 1.0;
  if (damp.x > 0.001) {
    let uv0 = i.vXZ * invL.x;
    let gx0 = dxXZ * invL.x;
    let gy0 = dyXZ * invL.x;
    s0 = textureSampleGrad(slopeArray, linRepSmp, uv0, 0, gx0, gy0) * damp.x;
    s0.z *= damp.x; s0.w *= damp.x;
    t0 = textureSampleGrad(dispArray, linRepSmp, uv0, 0, gx0, gy0).w;
  }
  var s1 = vec4f(0.0);
  var s2 = vec4f(0.0);
  var s3 = vec4f(0.0);
  var t1 = 1.0;
  var t2 = 1.0;
  if (damp.y > 0.001) {
    let uv1 = i.vXZ * invL.y; let gx1 = dxXZ * invL.y; let gy1 = dyXZ * invL.y;
    let uv2 = i.vXZ * invL.z; let gx2 = dxXZ * invL.z; let gy2 = dyXZ * invL.z;
    let uv3 = i.vXZ * invL.w; let gx3 = dxXZ * invL.w; let gy3 = dyXZ * invL.w;
    s1 = textureSampleGrad(slopeArray, linRepSmp, uv1, 1, gx1, gy1) * damp.y;
    s2 = textureSampleGrad(slopeArray, linRepSmp, uv2, 2, gx2, gy2) * damp.z;
    s3 = textureSampleGrad(slopeArray, linRepSmp, uv3, 3, gx3, gy3) * damp.z;
    s1.z *= damp.y; s1.w *= damp.y;
    s2.z *= damp.z; s2.w *= damp.z;
    s3.z *= damp.z; s3.w *= damp.z;
    t1 = textureSampleGrad(dispArray, linRepSmp, uv1, 1, gx1, gy1).w;
    t2 = textureSampleGrad(dispArray, linRepSmp, uv2, 2, gx2, gy2).w;
  }

  let slick = smoothstep(0.3, 0.7, i.coast.w);
  let sl2 = mix(0.72, 1.13, slick);
  let sl3 = mix(0.53, 1.38, slick);
  s2 = vec4f(s2.xy * sl2, s2.zw * (sl2 * sl2));
  s3 = vec4f(s3.xy * sl3, s3.zw * (sl3 * sl3));

  let shore = shoreWavesFrag(i.vXZ, sh, i.coast.xyz, max(fwXZ.x, fwXZ.y), i.flow.w);
  let imp = impactWaves(i.worldPos.xz, 2.0 / max(max(fwXZ.x, fwXZ.y), 1e-3));
  let wake = wakeWave(i.wake, max(fwXZ.x, fwXZ.y));
  let localSlope = shore.slope + i.flow.xy * dot(shore.slope, shore.dir);
  var slope = s0.xy + s1.xy + s2.xy + s3.xy + localSlope + imp.yz + wake.yz;
  slope = slope * (1.0 - 0.73 * i.contact.w) + i.contact.xy;
  let jac = mix(1.0, t0, damp.x) + mix(1.0, t1, damp.y) + mix(1.0, t2, damp.z) - 2.0;
  var crestLace = 0.0;
  // Centimetre ripples survive where shallow depth damps the gravity
  // spectrum. Advect them gently across the thinning film and filter by
  // its screen footprint so the reflection breaks up without shimmer.
  let footprint = max(fwXZ.x, fwXZ.y);
  if (footprint < 0.071) {
    let windUV = i.vXZ * vec2f(0.76, 0.45) + vec2f(-0.142, 0.068) * tTime;
    let wind = textureSampleGrad(foamTex, linRepSmp, windUV, dxXZ * vec2f(0.76, 0.45), dyXZ * vec2f(0.76, 0.45));
    let resolve = (1.0 - smoothstep(0.012, 0.071, footprint)) * (1.0 - 0.77 * i.contact.w);
    // In exposed water the wind breaks the long reflection into facets.
    // Keep the sheltered film intact. The wind map's other two channels
    // resolve small whitecaps on compressed, rising parts of the swell.
    let fetch = damp.x * smoothstep(2.5, 10.0, u_w.shoreParams.y);
    let capillary = mix(0.076, 0.153, slick) * (1.0 - 0.52 * smoothstep(0.0, 0.88, depthBelow) + 1.42 * fetch);
    slope += (wind.ba - 0.5) * (resolve * capillary);
    if (fetch > 0.0 && jac < u_w.foamParams.x + 0.52) {
      let crush = clamp((u_w.foamParams.x + 0.52 - jac) * u_w.foamParams.y, 0.0, 1.0);
      let rim = smoothstep(0.08, 0.48, i.worldPos.y) * crush;
      let flecks = smoothstep(0.60, 0.86, 0.78 * wind.r + 0.22 * wind.g + 0.33 * rim);
      crestLace = fetch * resolve * rim * flecks;
    }
  }
  // Short cross-ripples tear the long, smooth shoulder of the wake into
  // smaller glints. Filter by the pixel footprint before shading the slopes.
  if (wake.w > 0.005) {
    let tangent = i.wake.zw / max(length(i.wake.zw), 0.001);
    let side = vec2f(tangent.y, -tangent.x);
    let ripple = (1.0 - smoothstep(0.022, 0.095, max(fwXZ.x, fwXZ.y))) * wake.w;
    let p = i.worldPos.xz;
    let a = dot(p, vec2f(32.0, 19.0)) - 17.2 * tTime;
    let b = dot(p, vec2f(-23.0, 41.0)) + 20.8 * tTime;
    slope += ripple * (side * (0.084 * sin(a) + 0.046 * cos(b)) + tangent * (0.068 * sin(b - a)));
  }
  let variance = max(s0.zw - s0.xy * s0.xy, vec2f(0.0)) + max(s1.zw - s1.xy * s1.xy, vec2f(0.0))
               + max(s2.zw - s2.xy * s2.xy, vec2f(0.0)) + max(s3.zw - s3.xy * s3.xy, vec2f(0.0));
  let Nrm = normalize(vec3f(-slope.x, 1.0, -slope.y));
  let dndx = dpdx(Nrm);
  let dndy = dpdy(Nrm);

  let toCam = camPos - i.worldPos;
  let dist = max(length(toCam), 1e-4);
  let V = toCam / dist;
  let uv = i.clip.xy / res;

  // Normal tilt as WebGPU Y-down screen UV offset
  let vp = (u_w.viewMat * vec4f(i.worldPos, 1.0)).xyz;
  let dv = (u_w.viewMat * vec4f(Nrm.x, 0.0, Nrm.z, 0.0)).xyz;
  let nSgl = dv.xy - (vp.xy / min(vp.z, -1e-4)) * dv.z;
  let nS = vec2f(nSgl.x, -nSgl.y);

  let geoVar = min(0.25 * (dot(dndx, dndx) + dot(dndy, dndy)), 0.18);
  let alpha2 = u_w.opticsParams.x * u_w.opticsParams.x + unresolved * damp.z * damp.z * sl3 * sl3 + variance.x + variance.y + geoVar;
  let alpha = sqrt(max(alpha2, 1e-6));

  let NoV = clamp(dot(Nrm, V), 1e-4, 1.0);
  let NoL = dot(Nrm, sunDir);

  let history = coastalSample(i.worldPos.xz);
  let exposure = min(1.0 + min(history.w, 0.0), 1.0 - 0.88 * i.contact.w);
  let wash = i.contact.z;
  let shoreFoam = clamp(max(max(shore.foam * exposure, history.x), wash), 0.0, 1.0);
  let residual = max(shore.residual * exposure, history.y);
  var foam = clamp((u_w.foamParams.x - jac) * u_w.foamParams.y, 0.0, 1.0);
  var bubbles = 0.0;
  if (wake.w > 0.005) {
    // Advect the fine billows outward from the track. The larger breakup
    // follows the FFT displacement rather than sliding with the craft.
    let side = vec2f(i.wake.w, -i.wake.z) * clamp(i.wake.x, -1.0, 1.0);
    let flow = i.worldPos.xz - side * min(max(i.wake.y, 0.0), 18.0) * 0.058;
    let churn = textureSampleGrad(foamTex, linRepSmp, flow * 0.23 + tTime * 0.043, dxW * 0.23, dyW * 0.23);
    let eddy = vnoise(i.vXZ * 1.25 + tTime * 0.21);
    // The bubble cloud persists under the surface. The skin of white
    // foam tears into intermittent lines as the diverging crests age.
    let decay = 1.0 - 0.36 * smoothstep(1.2, 18.0, i.wake.y);
    let torn = smoothstep(0.23, 0.72, 0.54 * eddy + 0.46 * churn.r);
    bubbles = clamp(wake.w * (0.34 + 0.55 * eddy + 0.34 * churn.g), 0.0, 1.0);
    foam = max(foam, clamp(bubbles * decay * (0.49 + 0.73 * torn + 0.16 * churn.g), 0.0, 1.0));
  }

  // --- Seen from below: Snell's window + Total Internal Reflection ---
  if (FACE_MODE == 1 || (FACE_MODE == 0 && !ff)) {
    let Nu = -Nrm;
    let cosI = dot(V, Nu);
    let Rd = reflect(-V, Nu);
    let ambientU = skyLod(vec3f(0.0, 1.0, 0.0), skyMaxLod);
    var deep = scatterCol * (ambientU + sunColor * max(sunDir.y, 0.0)) * mix(0.55, 1.35, Rd.y * 0.5 + 0.5);
    // Outside Snell's window the underside is a mirror. Intersect the
    // reflected ray with the local bed and reuse the opaque scene where
    // screen depth agrees. Fade to in-scattering across disocclusions.
    let path = max(0.0, depthBelow + i.worldPos.y) / max(.025, -Rd.y);
    if (Rd.y < -.025 && path < 24.0) {
      let hit = u_w.viewProj * vec4f(i.worldPos + Rd * path, 1.0);
      let coords = .5 + vec2f(.5,-.5) * hit.xy / max(hit.w,.01);
      let bound = max(abs(coords.x - .5), abs(coords.y - .5));
      if (bound < .5 && hit.w > .01) {
        let depth = linearDepthRZ(sampleSceneDepthRZ(coords,resI),nearP,farP);
        let trust = (1.0 - smoothstep(.42,.5,bound)) * (1.0 - smoothstep(12.0,24.0,path))
          * (1.0 - smoothstep(.22,1.55 + .14 * path,abs(depth - hit.w)));
        if (trust > 0.0) {
          let floorLight = textureSampleLevel(sceneColorTex, linClampSmp, coords, 0.0).rgb;
          deep = mix(deep, floorLight, exp(-absorption * path) * (.77 * trust));
        }
      }
    }
    var colU = deep;
    let COS_CRIT = 0.6614;
    let edge = max(alpha * 1.5, 0.02);
    let win = smoothstep(COS_CRIT - edge, COS_CRIT + edge, cosI);
    // In total internal reflection only aerated sunlit patches need
    // the two shadow maps. Both lookups use explicit level zero.
    let cover = max(foam, shoreFoam);
    var shade = 0.0;
    if (win > 0.0 || (cover > 0.0 && NoL > 0.0)) {
      shade = sampleCombinedShadow(i.worldPos);
    }
    if (win > 0.0) {
      var Tdir = refract(-V, Nu, 1.33);
      if (dot(Tdir, Tdir) < 1e-6) { Tdir = normalize(-V - Nu * dot(-V, Nu)); }
      let cosT = clamp(dot(Tdir, Nrm), 0.0, 1.0);
      let Fu = 0.02 + 0.98 * pow(1.0 - cosT, 5.0);
      let wuv = clamp(uv + nS * 0.04, vec2f(0.001), vec2f(0.999));
      let aboveD = sampleSceneDepthRZ(wuv, resI);
      var above: vec3f;
      if (aboveD <= 1e-6) {
        above = skyLod(Tdir, clamp(log2(max(alpha * 900.0, 1.0)), 0.0, skyMaxLod));
      } else {
        above = textureSampleLevel(sceneColorTex, linClampSmp, wuv, 0.0).rgb;
      }
      let aT = max(alpha * 1.4, 0.03);
      let mu = max(dot(Tdir, sunDir), 0.0);
      let dT = mu * mu * (aT * aT - 1.0) + 1.0;
      let sunLobe = aT * aT / (PI * dT * dT) * 0.25;
      colU = mix(deep, mix(above + sunColor * sunLobe * shade, deep, Fu), win);
    }
    let air = foamTint * (ambientU * .13 + sunColor * shade * max(NoL, 0.0) * .085);
    colU = mix(colU, air, cover * .68);
    // Encode underside tag (< 0) AND finite f16-safe distance to water surface in rgba16float alpha!
    return vec4f(colU, -clamp(dist, 0.01, 50000.0));
  }

  // --- Refraction + Beer-Lambert absorption (skip 2nd depth + sceneColor taps on deep open ocean where T == 0!) ---
  let shadow = sampleCombinedShadow(i.worldPos);
  let waterDepth = linearDepthRZ(i.clip.z, nearP, farP);
  let rawSceneD = sampleSceneDepthRZ(uv, resI);
  let viewCos = max(dot(-V, u_w.camFwdSide.xyz), 0.05);
  // Above the lens a crest still has optical depth. Preserve the contact
  // fade at geometry intersections without dissolving that crest into sky.
  let viewSlope = max(V.y, 0.02);
  let eta = 0.75;
  let cosT = sqrt(1.0 - eta * eta * (1.0 - NoV * NoV));
  var thick = farP;
  var opticalPath = farP;
  var refracted = vec3f(0.0);
  var T = vec3f(0.0);
  if (rawSceneD > 1e-6 || sh.y <= 220.0) {
    let sceneDepth = select(farP, linearDepthRZ(rawSceneD, nearP, farP), rawSceneD > 1e-6);
    thick = max(sceneDepth - waterDepth, 0.0) / viewCos;
    opticalPath = thick;
    // Keep the camera-ray distance for contact effects. Light through
    // the crest follows a different, generally shorter, path to the bed.
    // Project -eta*V - bend*N. The -V term alters depth but cancels from
    // the screen offset. Even flat water bends a grazing ray downwards.
    let bed = max(0.0, depthBelow + i.worldPos.y);
    var ruv = uv;
    var keep = 0.0;
    if (bed > 0.0 && bed < 32.0 && thick > 0.0 && rawSceneD > 1e-6 && u_w.opticsParams.y > 0.0) {
      let amount = u_w.opticsParams.y * (1.0 / 0.06);
      let ratio = mix(1.0, eta, min(1.0, amount));
      let bend = (cosT - eta * NoV) * amount;
      let down = ratio * V.y + bend * Nrm.y;
      let nv = dv + u_w.viewMat[1].xyz * Nrm.y;
      let forward = max(0.05, ratio * viewCos + bend * nv.z);
      let path = min(thick, bed / max(0.12, down));
      let expected = waterDepth + forward * path;
      // Beer absorption depends on the bed and the direction through the
      // water. A foreground rock obscuring the projected *colour* must not
      // switch the optical path back to a much longer grazing camera ray.
      let reach = (1.0 - smoothstep(20.0, 32.0, bed)) * smoothstep(0.12, 0.32, down);
      let gap = abs(thick * viewSlope - bed);
      let floorTrust = 1.0 - smoothstep(0.28 + 0.4 * bed, 0.83 + 1.2 * bed, gap);
      // At a grazing angle the refracted bed is often hidden behind land
      // in the colour buffer. Ease out the vertical parallax before it
      // duplicates dry silhouettes. The fallback sees much farther along
      // the bottom, so retain the corresponding extinction. The blend is
      // continuous and independent of the quantized depth at the new UV.
      let incidence = smoothstep(0.24, 0.73, viewSlope);
      let bentWeight = min(1.0, amount) * reach * floorTrust;
      opticalPath = mix(thick, path, bentWeight * mix(0.26, 1.0, incidence));
      let proj = vec2f(-u_w.projMat[0].x, u_w.projMat[1].y);
      let tilt = nv.xy - vp.xy / min(vp.z, -1e-4) * nv.z;
      let shift = proj * mix(nSgl, tilt, incidence) * (0.5 * bend * path / expected);
      let radius = 0.0017 + 0.11 * incidence * incidence;
      let limit = radius * inverseSqrt(radius * radius + dot(shift, shift));
      ruv += shift * limit;
      let hit = linearDepthRZ(sampleSceneDepthRZ(ruv, resI), nearP, farP);
      let edge = max(abs(ruv.x - 0.5), abs(ruv.y - 0.5));
      let projected = incidence * limit;
      let reference = mix(sceneDepth, expected, projected);
      let spread = mix(thick, path, projected);
      let error = abs(hit - reference);
      keep = (1.0 - smoothstep(0.08 + 0.16 * spread, 0.28 + 0.54 * spread, error))
           * smoothstep(0.015, 0.12, hit - waterDepth)
           * (1.0 - smoothstep(0.465, 0.5, edge)) * reach;
      if (keep > 0.0) {
        refracted = textureSampleLevel(sceneColorTex, linClampSmp, ruv, 0.0).rgb;
      }
    }
    T = exp(-absorption * opticalPath);
    if (keep < 1.0 && (max(T.x, max(T.y, T.z)) > 1e-4 || thick * viewSlope < 0.14 + dist * 5e-4)) {
      refracted = mix(textureSampleLevel(sceneColorTex, linClampSmp, uv, 0.0).rgb, refracted, keep);
    }
  }

  // Shoreline & obstacle contact foam (gate 2x vnoise strictly when contact > 0 -> skips 8 hashes/px on 95% of Lagoon!)
  let vth = thick * viewSlope;
  var leadingEdge = 0.0;
  // A rising ray can traverse metres of breaking water in front of
  // a piling. Separate the immersed column from the short foam collar.
  // Vertical thickness alone collapses towards zero on these rays.
  var column = vth;
  var immersion = 0.0;
  var collar = 0.0;
  if ((thick < 1.4 || (viewSlope < 0.25 && vth < 0.8)) && dist < 95.0 && rawSceneD > 1e-6) {
    let solid = smoothstep(0.38, 1.25, depthBelow + i.worldPos.y - vth) *
      (1.0 - smoothstep(60.0, 95.0, dist));
    immersion = solid * (1.0 - smoothstep(0.65, 1.4, thick));
    // Both depth proxies meet when the turbidity ramp saturates.
    column = mix(vth, min(thick, 0.8), solid * (1.0 - smoothstep(0.16, 0.25, viewSlope)));
    if (immersion > 0.0 && thick < 0.23) {
      let skin = textureSampleGrad(foamTex, linRepSmp, i.worldPos.xz * 0.66 - tTime * 0.041,
                                   dxW * 0.66, dyW * 0.66);
      let band = smoothstep(0.0, 0.027, thick) * (1.0 - smoothstep(0.045, 0.23, thick));
      collar = immersion * band * smoothstep(0.41, 0.73, skin.r * 0.69 + skin.g * 0.31);
    }
  }
  if (depthBelow < 6.0) {
    let obst = smoothstep(0.5, 1.5, depthBelow + i.worldPos.y - vth);
    let act = clamp(residual * 1.5 + shoreFoam + 0.6 * obst, 0.0, 1.0);
    var contact = smoothstep(mix(u_w.foamParams.z, 1.0, obst), 0.0, vth) * smoothstep(6.0, 2.0, depthBelow) * mix(0.0, 0.5, act);
    contact *= smoothstep(0.03, 0.2, vth) * (1.0 - smoothstep(300.0, 600.0, dist));
    if (contact > 0.0) {
      // A position-dependent direction times absolute time stretches the
      // contact noise across the entire cove as the session gets older.
      contact *= smoothstep(0.3, 0.6, vnoise(i.vXZ * 0.7 - u_w.shoreParams.zw * tTime * 0.4) * 0.65 + vnoise(i.vXZ * 2.3) * 0.35);
      foam = max(foam, contact);
    }
    // The front gathers bubbles, then leaves a thinner trail behind.
    // Fade against the sand only once, after the individual cells resolve.
    if (vth > 0.0 && vth < 0.122 && depthBelow < 0.55 && dist < 64.0 && u_w.shoreWave.x > 0.0) {
      let sheet = (1.0 - smoothstep(0.08, 0.55, depthBelow)) * (1.0 - smoothstep(34.0, 64.0, dist));
      let edge = 1.0 - smoothstep(0.014, 0.122, vth);
      let wetSand = smoothstep(0.01, 0.19, u_w.shoreWave.x) * (1.0 - smoothstep(0.06, 0.38, depthBelow));
      leadingEdge = sheet * edge * max(wetSand, smoothstep(0.025, 0.47, act + 0.18 * history.z));
    }
  }

  // --- Lighting & Atlas SSS ---
  let ambient = skyLod(vec3f(0.0, 1.0, 0.0), skyMaxLod);
  let sun = sunColor * shadow;
  // Resolve a sunlit turquoise shelf and the much darker blue offshore
  // volume independently. Preserve the artist's absorption and colour controls.
  let shelf = 1.0 - smoothstep(1.3, 15.0, depthBelow);
  let scatterLight = ambient + sunColor * (0.18 + 0.82 * shadow) * max(sunDir.y, 0.0);
  let waterTint = mix(vec3f(0.76, 0.63, 0.86), vec3f(1.10, 1.24, 1.0), shelf);
  var inscatter = scatterCol * scatterLight * waterTint;
  inscatter *= 1.0 + 1.5 * exp(-0.3 * max(depthBelow, 0.0));
  let h = max(i.worldPos.y, 0.0);
  let k1 = u_w.sssParams.x * h * pow(clamp(dot(sunDir, -V), 0.0, 1.0), 4.0) * pow(0.5 - 0.5 * NoL, 3.0);
  let k2 = u_w.sssParams.y * pow(NoV, 2.0);
  var sss = (k1 + k2) * scatterCol * sun + u_w.sssParams.z * max(NoL, 0.0) * scatterCol * sun;
  sss += shore.lip * sun * exp(-absorption * 2.0) * 0.06 * (0.3 + 2.5 * pow(clamp(dot(sunDir, -V), 0.0, 1.0), 3.0));
  // Sunlight through the thin back of a curling lip is anisotropic.
  // Compression limits the lobe to the narrow translucent crest.
  let compression = max(shore.lip, (1.0 - smoothstep(0.08, 0.72, jac)) * smoothstep(0.01, 0.32, h));
  if (compression > 0.0) {
    let wrap = pow(clamp(0.42 + 0.58 * dot(sunDir, -V), 0.0, 1.0), 3.0);
    sss += sun * scatterCol * compression * (0.42 + 2.25 * wrap) * vec3f(0.65, 1.3, 1.12);
  }
  var body = refracted * T + (inscatter + sss) * (1.0 - T);

  var turb = clamp(residual * 0.8 + shoreFoam * 0.6, 0.0, 1.0) * smoothstep(5.0, 1.0, depthBelow) * smoothstep(0.1, 0.8, column);
  if (turb > 0.0) {
    // Advect along the incident swell. Multiplying a spatially varying
    // refracted direction by elapsed time stretches the field every lap.
    turb *= 0.6 + 0.4 * vnoise(i.vXZ * 0.08 - u_w.shoreParams.zw * tTime * 0.3);
    let ext = 0.7 * turb;
    let Tt = T * exp(-ext * opticalPath);
    let wm = min(ext / (ext + dot(absorption, vec3f(0.333))), 0.4);
    body = refracted * Tt + mix(inscatter + sss, inscatter * vec3f(1.2, 1.1, 0.75), wm) * (1.0 - Tt);
  }

  // Light returned from submerged bubbles persists after the lace dissolves.
  if (bubbles > 0.0) {
    let aerated = vec3f(0.17, 0.42, 0.43) * (ambient + sun * max(sunDir.y, 0.0));
    body = mix(body, aerated, 0.73 * bubbles * smoothstep(0.0, 0.28, vth));
  }

  // Average reflections for both polarizations using the same transmitted
  // angle as the bed ray. Keep the rough-surface grazing attenuation.
  let F0 = 0.02;
  let F90 = max(1.0 - 0.7 * sqrt(alpha), F0);
  let rs = (eta * NoV - cosT) / (eta * NoV + cosT);
  let rp = (NoV - eta * cosT) / (NoV + eta * cosT);
  let F = F0 + (F90 - F0) * (0.5 * (rs * rs + rp * rp) - F0) / (1.0 - F0);

  // Planar reflection (linear HDR premultiplied) over Hillaire sky cubemap (skipped when reflection pass is culled!)
  let R = reflect(-V, Nrm);
  // A ray pointing back into a wave sees adjacent water, not a second
  // mirrored sky. Round the transition over the unresolved slope cone.
  let skyView = smoothstep(-0.18 - alpha, 0.04 + alpha, R.y);
  let lod = clamp(log2(max(alpha * 650.0, 1.0)), 0.0, skyMaxLod);
  var planar = vec4f(0.0);
  if (u_w.underFlags.w > 0.5) {
    let pc = u_w.reflMatrix * vec4f(i.worldPos.x, 0.0, i.worldPos.z, 1.0);
    let puv = pc.xy / max(abs(pc.w), 1e-5) + nS * u_w.opticsParams.z / max(1.0, waterDepth * 0.01);
    let edge = max(abs(puv.x - 0.5), abs(puv.y - 0.5));
    let inFrame = 1.0 - smoothstep(0.465, 0.5, edge);
    // Keep branches legible in sheltered water and broaden their image
    // as the unresolved slope variance grows in more exposed patches.
    // The mirror clips at mean sea level. A thin swash above that plane
    // otherwise reflects its own bed as a sharp dark stripe on the sand.
    let shelfFade = smoothstep(-0.26, 0.22, depthBelow);
    planar = textureSampleLevel(reflTex, linClampSmp, puv, clamp(log2(max(alpha * 93.0, 1.0)), 0.0, 6.0))
           * (inFrame * shelfFade * planarFade(u_w.camPosTime.y));
  }
  var refl = planar.rgb;
  if (planar.a != 1.0) {
    refl = skyLod(R, lod) * (1.0 - planar.a) + planar.rgb;
  }
  refl = mix(body, refl, skyView);

  // GGX sun specular + Poisson micro-facet glitter
  let aS = max(alpha, 0.015);
  let H = normalize(sunDir + V);
  let NoH = clamp(dot(Nrm, H), 0.0, 1.0);
  let nl = max(NoL, 0.0);
  let D = dGgx(NoH, aS);
  let vis = vGgx(NoV, nl, aS);
  let Fs = fSch(dot(V, H), vec3f(F0)).x;
  var spec = sun * (PI * D * vis * Fs * nl);

  if (glint > 0.0 && dist > 4.0 && vth > 0.05 && dot(spec, vec3f(1.0)) > 0.02) {
    let FACETS = 2e4;
    let lf = log2(max(max(fwXZ.x, fwXZ.y), 1e-3)) + 1.0;
    let l0 = floor(lf);
    let per = FACETS * D * NoH * 6.8e-5 / (4.0 * max(dot(V, H), 0.05));
    var m = 0.0;
    for (var j = 0; j < 2; j++) {
      let l = l0 + f32(j);
      let sz = exp2(l);
      let cell = floor(i.vXZ / sz);
      let lam = per * sz * sz;
      let initial = exp(-lam);
      if (initial >= 0.9999) { continue; }
      let tt = tTime * 3.0 + hash12(cell + l * 17.17) * 64.0;
      let it = floor(tt);
      let draws = vec2f(hash12(cell * 1.31 + it * 3.7), hash12(cell * 1.31 + (it + 1.0) * 3.7));
      let n = poissonPair(lam, clamp(draws, vec2f(1e-4), vec2f(0.9999)), initial);
      m += select(lf - l0, 1.0 - (lf - l0), j == 0) * min(mix(n.x, n.y, smoothstep(0.0, 1.0, tt - it)) / max(lam, 1e-4), 30.0);
    }
    spec *= mix(1.0, m, glint * smoothstep(4.0, 30.0, dist) * smoothstep(0.05, 0.3, vth));
  }

  // Aeration interrupts the mirror at the hull and in the spent breaker.
  let air = max(bubbles, max(shoreFoam, history.y));
  let specKeep = 1.0 - 0.76 * smoothstep(0.18, 0.94, air);
  let interfaceDepth = max(column, mix(vth, thick, immersion));
  let reflected = F * mix(0.45, 1.0, max(immersion, smoothstep(0.08, 0.8, vth)));
  var col = mix(body, refl, reflected * specKeep) + spec * specKeep;
  col = mix(refracted, col, smoothstep(0.0, mix(0.12, 0.025, max(wash, immersion)) + dist * 5e-4, interfaceDepth));

  // --- Foam erosion & billow shading (gated textureSampleGrad skips ALL 7 taps on 90-99% of ocean pixels!) ---
  var cover = 0.0;
  var pat = 0.0;
  var fh = 0.5;
  var dens = 0.0;
  var fg = vec2f(0.0);
  var runTravel = vec2f(0.0);
  if (foam > 0.0) {
    let foamSampleA = textureSampleGrad(foamTex, linRepSmp, i.vXZ * 0.11, dxXZ * 0.11, dyXZ * 0.11);
    let foamSampleB = textureSampleGrad(foamTex, linRepSmp, i.vXZ * 0.031 + 0.37, dxXZ * 0.031, dyXZ * 0.031).r;
    pat = foamSampleA.r * 0.65 + foamSampleB * 0.35;
    cover = smoothstep(1.05 - foam, 1.3 - foam, pat) * sqrt(foam);
    fh = foamSampleA.g;
    fg = (foamSampleA.ba - 0.5) * 64.0 * 0.11;
    dens = foam;
  }
  let shallow = smoothstep(-0.54, 0.025, sh.x);
  let stream = (shore.dir + i.flow.xy) * (1.0 - 0.8 * i.contact.w);
  if (shallow > 0.0 && shore.wave0.z > 0.0) {
    // Follow the horizontal excursion of the sheet, whose front reaches
    // its apex at 30% of a cycle. Multiplying the instantaneous velocity
    // by the age of the foam used to fling it forward as the tide turned.
    let runPhase = fract((shore.wave0.z * tTime + i.coast.y) / TWO_PI);
    let excursion = min(1.3, 2.6 * u_w.shoreWave.x) * (swashLevel(runPhase) - 0.5);
    runTravel = stream * (shallow * excursion);
  }
  if (shoreFoam > 0.0 || leadingEdge > 0.0) {
    // The foam follows the water parcels, slower than the crest. Centre
    // both traces on zero age and hide the wrap with a smooth crossfade.
    let FLOW_T = 1.84;
    let transport = min(1.77, 0.49 * shore.wave0.z / max(shore.wave0.y, 1e-3));
    let drift = stream * (FLOW_T * mix(transport, 0.06, shallow));
    let f0 = fract(tTime / FLOW_T);
    let f1 = fract(f0 + 0.5);
    let wb = smoothstep(0.0, 1.0, abs(2.0 * f0 - 1.0));
    let trace = i.vXZ - runTravel;
    let b0 = textureSampleGrad(foamTex, linRepSmp, (trace - drift * (f0 - 0.5)) * 0.15, dxXZ * 0.15, dyXZ * 0.15);
    let b1 = textureSampleGrad(foamTex, linRepSmp, (trace - drift * (f1 - 0.5)) * 0.15 + 0.43, dxXZ * 0.15, dyXZ * 0.15);
    let bMacro = textureSampleGrad(foamTex, linRepSmp, trace * 0.037 + 0.5, dxXZ * 0.037, dyXZ * 0.037).r;
    let sh_ = mix(b0.g, b1.g, wb);
    let sPattern = mix(b0.r, b1.r, wb) * 0.64 + sh_ * 0.36 + (bMacro - 0.5) * 0.64;
    var sCover = smoothstep(0.97 - shoreFoam, 1.34 - shoreFoam, sPattern) * sqrt(shoreFoam);
    sCover = max(sCover, 0.3 * smoothstep(0.45, 0.9, shoreFoam) * smoothstep(0.35, 0.7, sPattern) * smoothstep(0.1, 0.5, vth));
    sCover *= mix(0.55, 1.0, max(wash, smoothstep(0.05, 0.4, vth)));
    // Break up the saturated curtain along the spill. Preserve opaque
    // islands in its boiling centre and openings around the edge. Fade
    // the erosion out once the eddies fall below the pixel footprint.
    let laceScale = 1.0 - smoothstep(0.045, 0.23, footprint);
    let laceEdge = mix(b0.r, b1.r, wb) + 0.22 * (sh_ - 0.5);
    let gaps = 1.0 - smoothstep(0.23, 0.48, laceEdge);
    sCover *= 1.0 - 0.80 * gaps * laceScale;
    let rim = leadingEdge * smoothstep(0.31, 0.62, 0.71 * sPattern + 0.29 * sh_ + 0.225 * leadingEdge)
            * (1.0 - 0.67 * gaps * laceScale);
    sCover = max(sCover, rim);
    let rockWash = i.flow.z;
    if (rockWash > 0.0 && dist < 115.0) {
      // Reuse the advected billows on both waterline tiles. Keep the
      // mesh-derived contact separate from the beach swash in wash.
      let local = smoothstep(0.0, 0.18, rockWash) * (1.0 - smoothstep(80.0, 115.0, dist));
      let lace = 0.73 * sPattern + 0.27 * sh_;
      let washCover = smoothstep(0.06, 0.66, rockWash) * smoothstep(0.28, 0.64, lace + 0.14 * rockWash);
      let pores = smoothstep(0.17, 0.48, lace);
      sCover = mix(sCover, max(sCover * (0.49 + 0.51 * pores), washCover), local);
    }
    if (sCover >= cover) {
      pat = sPattern; fh = sh_; dens = max(shoreFoam, rim);
      fg = mix(b0.ba, b1.ba, wb) * (64.0 * 0.15) - 32.0 * 0.15;
    }
    cover = max(cover, sCover);
  }
  // strand cannot exceed residual and patches cannot exceed 0.78 * history.y.
  // Keep ties because they replace the shading normal and density.
  if (residual > 0.0 && residual >= cover) {
    let fpRes = fract(tTime / 8.0);
    let drift = stream * 2.8;
    let r0 = textureSampleGrad(foamTex, linRepSmp, (i.worldPos.xz - drift * (fpRes - 0.5)) * 0.06, dxW * 0.06, dyW * 0.06).r;
    let r1 = textureSampleGrad(foamTex, linRepSmp, (i.worldPos.xz - drift * (fract(fpRes + 0.5) - 0.5)) * 0.06 + 0.5, dxW * 0.06, dyW * 0.06).r;
    let rp = mix(r0, r1, smoothstep(0.0, 1.0, abs(2.0 * fpRes - 1.0)));
    let strand = smoothstep(1.2 - residual, 1.35 - residual, rp) * residual;
    // Old bubbles are translucent and sparse. The fast whitecap threshold
    // would erase these patches long before the simulated field decays.
    let patches = 0.78 * history.y * smoothstep(0.52, 0.72, rp + 0.25 * history.y);
    let rCover = max(strand, patches);
    if (rCover >= cover) { pat = rp; fh = 0.5; fg = vec2f(0.0); dens = residual * 0.5; }
    cover = max(cover, rCover);
  }
  // Resolve centimetre-scale cells inside the larger animated billows.
  // Rotate the sample footprint to avoid repeating the base lace. One
  // additional filtered fetch only in close, aerated water.
  if (max(cover, air) > 0.025 && (cover > 0.0 || air > 0.14) && dist < 46.0 && footprint < 0.044) {
    let rot = mat2x2f(vec2f(0.8, -0.6), vec2f(0.6, 0.8));
    let fineUV = rot * ((i.vXZ - runTravel) * 0.83 + 0.10 * slope + vec2f(0.029, -0.055) * tTime);
    let micro = textureSampleGrad(foamTex, linRepSmp, fineUV, rot * dxXZ * 0.83, rot * dyXZ * 0.83);
    let resolveCells = (1.0 - smoothstep(0.009, 0.044, max(fwXZ.x, fwXZ.y))) *
                       (1.0 - smoothstep(24.0, 46.0, dist));
    let edge = 4.0 * cover * (1.0 - cover);
    let porous = clamp(cover + edge * (micro.r - 0.45) * 0.88, 0.0, 1.0);
    let froth = smoothstep(0.14, 0.82, air) * smoothstep(0.40, 0.72, micro.r + 0.25 * air);
    cover = mix(cover, max(porous, 0.69 * froth), resolveCells);
    // Even the densest sheet drains into small clear holes. Apply these
    // after the billow minimum so the saturated edge can still break up.
    let holes = 1.0 - smoothstep(0.33, 0.59, micro.r + 0.24 * (pat - 0.5));
    // Clear pockets open through a churned wake as well as a draining
    // beach. The bubble cloud below them still scatters light.
    let drainage = max(max(leadingEdge, i.flow.z), 0.69 * bubbles);
    cover *= 1.0 - 0.83 * holes * drainage * resolveCells;
    fg += (micro.ba - 0.5) * (4.2 * resolveCells * cover);
    fh = mix(fh, micro.g, 0.32 * resolveCells);
  }
  // Composite wind flecks here to avoid triggering the billow texture
  // lookups on otherwise clear offshore water.
  cover = max(cover, max(0.64 * collar, crestLace));
  if (cover > 0.0) {
    // Dense clusters reach the last few millimetres of water. Clear
    // channels open farther back along the same advected pattern.
    let toeDepth = mix(0.05, 0.022 - 0.018 * cover, leadingEdge);
    let fadeDepth = min(toeDepth, mix(0.05, 0.011, wash));
    cover *= smoothstep(0.0, fadeDepth + dist * 3e-4, interfaceDepth);
    let fN = normalize(Nrm - vec3f(fg.x, 0.0, fg.y) * (0.03 + 0.12 * dens));
    let fl = dot(fN, sunDir);
    let ao = mix(0.45, 1.0, smoothstep(0.15, 0.75, fh));
    let solid = smoothstep(0.2, 0.9, dens * (0.55 + 0.7 * fh));
    let foamAlbedo = mix(foamTint, vec3f(0.93, 0.92, 0.88), max(solid, smoothstep(0.3, 0.9, pat) * 0.6));
    var lit = sun * (0.15 + 0.85 * clamp(fl * 0.8 + 0.2, 0.0, 1.0)) * mix(ao, 1.0, 0.4) + ambient * 1.1 * ao;
    lit += sun * pow(clamp(dot(sunDir, -V), 0.0, 1.0), 4.0) * 0.4 * (1.0 - solid);
    var foamCol = u_w.foamParams.w * foamAlbedo * lit;
    // A shallow raft has little self-shadow and picks up light scattered
    // back through the film by the sunlit sand. Preserve the shadow term.
    let shallowFoam = leadingEdge * smoothstep(0.21, 0.82, cover);
    foamCol += u_w.foamParams.w * shallowFoam * vec3f(0.93,0.94,0.95) *
               (sun * max(sunDir.y, 0.0) * 0.61 + ambient * (1.06 - 0.63 * ao));
    foamCol += sun * pow(max(dot(fN, H), 0.0), 90.0) * 0.5 * smoothstep(0.55, 0.85, fh) * solid;
    col = mix(col, foamCol, cover * mix(0.8, 1.0, solid));
  }

  // Aerial perspective into horizon sky
  let fog = marineMist(dist, u_w.opticsParams.w);
  var haze = marineLight(-V, sunDir, sunColor, ambient);
  if (dist > 160.0) {
    haze = mix(haze, skyLod(-V, 3.0), smoothstep(160.0, 1800.0, dist));
  }
  col = mix(col, haze, fog);

  let dbg = select(i32(round(u_w.sssParams.w)), 0, SKIP_DEBUG);
  if (dbg == 1) { col = Nrm * 0.5 + 0.5; }
  else if (dbg == 2) { col = spec; }
  else if (dbg == 3) { col = vec3f(foam, cover, shoreFoam); }
  else if (dbg == 4) { col = vec3f(alpha * 5.0, sqrt(geoVar) * 5.0, sqrt(variance.x + variance.y) * 5.0); }
  else if (dbg == 5) { col = vec3f(F); }
  else if (dbg == 6) { col = body; }
  else if (dbg == 7) { col = refl; }

  // Alpha = 2.0 tags top of water surface for UnderwaterPass meniscus detection
  return vec4f(col, 2.0);
}
