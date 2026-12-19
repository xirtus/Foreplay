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
@group(0) @binding(16) var foamPhoto: texture_2d<f32>;
@group(0) @binding(17) var foamBubbles: texture_2d<f32>;
@group(0) @binding(11) var sunShadowTex: texture_depth_2d;
@group(0) @binding(12) var floatShadowTex: texture_depth_2d;
@group(0) @binding(13) var<storage, read> slopeVar: array<vec4f, 1>;
@group(0) @binding(15) var rockField: texture_2d_array<f32>;

// Group 1: Dynamic per-resize frame textures (3 sampled textures)
@group(1) @binding(0) var sceneColorTex: texture_2d<f32>;
@group(1) @binding(1) var sceneDepthTex: texture_depth_2d;
@group(1) @binding(2) var reflTex: texture_2d<f32>;
@group(1) @binding(3) var reflectedDepth: texture_depth_2d;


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
  @location(6) spacing: vec3f,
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
    return OceanVsOut(u_w.viewProj * vec4f(xz.x, 0.0, xz.y, 1.0), vec3f(xz.x, 0.0, xz.y), xz, vec4f(6.0, 0.0, 0.5, 0.5), vec4f(0.0), vec4f(0.0), vec3f(cell,.5,0.), vec4f(0.0));
  }


  // Near the outlet the ocean ceases to heave, then runs under the
  // channel bed. The wide shoulders of this volume lie inside dry land.
  // Keep the original sea everywhere beyond this small corner of the bay.
  var sheltered=0.;
  var floorY=0.;
  if(xz.y<136. && xz.y> -40. && abs(xz.x-18.)<63.) {
    let bend=smoothstep(64.,120.,xz.y);
    let lateral=abs(xz.x-47.*bend);
    let extent=25.-9.*bend;
    sheltered=(1.-smoothstep(extent,extent+8.,lateral))*
      (1.-smoothstep(120.,136.,xz.y))*smoothstep(-40.,-18.,xz.y);
    floorY=-8.*(1.-smoothstep(93.,112.,xz.y));
    if(sheltered>=1. && xz.y<=93.) {
      let bed=vec3f(xz.x,floorY,xz.y);
      return OceanVsOut(u_w.viewProj*vec4f(bed,1.),bed,xz,
         vec4f(6.,0.,.5,.5),vec4f(0.),vec4f(0.),vec3f(cell,.5,0.),vec4f(0.));
    }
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
  wp=mix(wp,vec3f(xz.x,floorY,xz.y),sheltered);
  let slick = vnoise(xz * vec2f(0.054, 0.137) + u_w.camPosTime.w * vec2f(-0.041, 0.013));
  return OceanVsOut(u_w.viewProj * vec4f(wp, 1.0), wp, xz, vec4f(surf, water.phase, group, slick), wake, water.contact, vec3f(cell,water.stroke), vec4f(water.flow, water.rockWash, water.orbitScale));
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
    
    let uv3 = mix(i.vXZ, i.worldPos.xz, .37) * invL.w;
    
    let oblique = smoothstep(.009,.092,max(fwXZ.x,fwXZ.y));
    let fineFilter = 1.08 + .65*oblique;
    let gx3 = mix(dxXZ, dxW, .37) * (invL.w*fineFilter);
    let gy3 = mix(dyXZ, dyW, .37) * (invL.w*fineFilter);
    s1 = textureSampleGrad(slopeArray, linRepSmp, uv1, 1, gx1, gy1) * damp.y;
    s2 = textureSampleGrad(slopeArray, linRepSmp, uv2, 2, gx2*(1.+.39*oblique), gy2*(1.+.39*oblique)) * damp.z;

    let littleWaves = damp.z + .61 * (1. - damp.z) * smoothstep(.01,.32,damp.z);
    s3 = textureSampleGrad(slopeArray, linRepSmp, uv3, 3, gx3, gy3) * littleWaves;
    s1.z *= damp.y; s1.w *= damp.y;
    s2.z *= damp.z; s2.w *= damp.z;
    s3.z *= littleWaves; s3.w *= littleWaves;
    t1 = textureSampleGrad(dispArray, linRepSmp, uv1, 1, gx1, gy1).w;
    t2 = textureSampleGrad(dispArray, linRepSmp, uv2, 2, gx2, gy2).w;
  }

  let slick = smoothstep(0.3, 0.7, i.coast.w);
  
  let swellSlope = s0.xy+s1.xy;
  let highFace = smoothstep(.12,1.05,i.worldPos.y);
  let sl2 = mix(.72,1.13,slick)*(1.+.16*highFace);
  
  let sl3 = (1.-.19*highFace)*mix(.50, 1.03, slick) * (.82 + .24*smoothstep(1.2, 10., u_w.shoreParams.y));
  s2 = vec4f(s2.xy * sl2, s2.zw * (sl2 * sl2));
  s3 = vec4f(s3.xy * sl3, s3.zw * (sl3 * sl3));

  let spectrumSlope = swellSlope + s2.xy + s3.xy;
  let variance = max(s0.zw - s0.xy * s0.xy, vec2f(0.0)) + max(s1.zw - s1.xy * s1.xy, vec2f(0.0))
               + max(s2.zw - s2.xy * s2.xy, vec2f(0.0)) + max(s3.zw - s3.xy * s3.xy, vec2f(0.0));
  let jac = mix(1.0, t0, damp.x) + mix(1.0, t1, damp.y) + mix(1.0, t2, damp.z) - 2.0;
  
  let shore = shoreWavesFrag(i.vXZ, sh, i.coast.xyz, i.spacing.x, i.flow);
  let run = smoothstep(.045,.49,shore.wave0.x);
  let rollSlope = shore.slope+swellSlope;
  let wall = normalize(vec3f(-rollSlope.x,1.,-rollSlope.y));
  let turn = run*(1.-wall.y*wall.y);
  let imp = impactWaves(i.worldPos.xz, 2.0 / max(max(fwXZ.x, fwXZ.y), 1e-3));
  let wake = wakeWave(i.wake, max(fwXZ.x, fwXZ.y));
  let localSlope = shore.slope;
  var slope = spectrumSlope + localSlope + imp.yz + wake.yz;
  slope = slope * (1.0 - 0.73 * i.contact.w) + i.contact.xy;
  var crestLace = 0.0;
  // Centimetre ripples survive where shallow depth damps the gravity
  // spectrum. Advect them gently across the thinning film and filter by
  // its screen footprint so the reflection breaks up without shimmer.
  let footprint = max(fwXZ.x, fwXZ.y);
  if (footprint < 0.071) {
    let windScale = vec2f(.69, 1.08);
    let windUV = mix(i.vXZ, i.worldPos.xz, 0.19) * windScale + vec2f(-0.142, 0.068) * tTime;
    let wind = textureSampleGrad(foamTex, linRepSmp, windUV,
      mix(dxXZ, dxW, 0.19) * windScale, mix(dyXZ, dyW, 0.19) * windScale);
    let resolve = (1.0 - smoothstep(0.012, 0.071, footprint)) * (1.0 - 0.77 * i.contact.w);
    // In exposed water the wind breaks the long reflection into facets.
    // Keep the sheltered film intact. The wind map's other two channels
    // resolve small whitecaps on compressed, rising parts of the swell.
    let fetch = damp.x * smoothstep(2.5, 10.0, u_w.shoreParams.y);
    let eddyStrength = smoothstep(.015,.42,dot(localSlope,localSlope));
    let capillary = mix(.047, .106, slick) * (.85 + .57 * fetch + (.91-.52*turn)*eddyStrength);
    let wrinkles=smoothstep(-.19,.024,sh.x)*(.082+.039*abs(i.spacing.z));
    slope+=(wind.ba-.5)*vec2f(.72,1.18)*(resolve*(capillary+wrinkles));
    if (fetch > 0.0 && jac < u_w.foamParams.x + 0.52) {
      let crush = clamp((u_w.foamParams.x + 0.52 - jac) * u_w.foamParams.y, 0.0, 1.0);
      let rim = smoothstep(0.08, 0.48, i.worldPos.y) * crush;
      let tuft = 0.62 * wind.r + 0.38 * wind.g;
      let flecks = smoothstep(0.50, 0.84, tuft + 0.28 * rim);
      let spill = smoothstep(0.13, 0.56, rim) * smoothstep(0.31, 0.75, wind.g);
      crestLace = fetch * resolve * min(0.86, 1.18 * rim * flecks + 0.17 * spill);
    }
  }

  var bubbles = 0.;
  var wakeSkin = 0.;
  var wakeCover = 0.;
  var dye = 0.;
  var filmPattern = 0.;
  var filmHeight = 0.;
  var filmGradient = vec2f(0.);
  if (wake.w > .005) {
    let tangent = i.wake.zw / max(length(i.wake.zw),.001);
    let side = vec2f(tangent.y,-tangent.x);

    let s=max(i.wake.y,0.);
    let speed=1./(1.+.114*s);
    let travel=.163*s*speed;
    let radius=.32+1.31*travel;
    let spread=i.wake.x*inverseSqrt(radius*radius+i.wake.x*i.wake.x);
    let outflow=side*spread;
    let trace=mix(i.vXZ,i.worldPos.xz,.23)-outflow*travel+tangent*(.057*s*speed);
    let sw=textureSampleGrad(foamTex,linRepSmp,trace*.154,dxXZ*.154,dyXZ*.154);
    let shear=trace+(sw.ba-.5)*.052+side*(.042*(sw.r-.5))-outflow*(.068*sw.g);
    let film = textureSampleGrad(foamPhoto,linRepSmp,shear*.426,dxXZ*.426,dyXZ*.426);
    let resolveJet = 1.-smoothstep(.016,.091,max(fwXZ.x,fwXZ.y));
    let roll = dot(i.worldPos.xz,vec2f(-13.,19.)) + 16.*tTime + sw.r*4.2;
    slope += resolveJet*wake.w*((film.ba-.5)*.32+(sw.ba-.5)*.39+outflow*.094*sin(roll));
    let jetFilm = film;
    let jetSwirl = sw;
    let jetOut = outflow;
    dye = sw.g;
    filmPattern = film.r;
    filmHeight = clamp(jetFilm.g+.47*(jetSwirl.g-.5),0.,1.);
    filmGradient = (.5-jetFilm.ba)*9.5+(.5-jetSwirl.ba)*3.7+jetOut*(.76-1.52*jetFilm.r);
    let age = smoothstep(1.3,17.,i.wake.y);

    // Retain the boundaries of air channels in the jet's radial outflow.
    let weight=jetFilm.r+.42*(jetFilm.r-jetFilm.g)+.64*(jetSwirl.r-.5);
    // Air lingers under the wave as the whitewater is broken into
    // streaks. The skin drains faster than the submerged bubble cloud.
    let eddies = smoothstep(.26,.65,weight);
    bubbles = min(1.,wake.w*(.18+.34*jetSwirl.g+.48*eddies));
    let cap = wake.w*(1.-.52*age)*(.51+.55*eddies);
    let net = smoothstep(.74-.46*cap,1.04-.46*cap,weight);
    let solid = smoothstep(.62,1.25,cap)*(.26+.67*jetFilm.r);
    wakeSkin = min(1.,cap*(.42+.66*jetFilm.g+.35*jetSwirl.g));
    wakeCover = max(solid,net*min(1.,sqrt(cap)));
  }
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
          deep = mix(deep, floorLight, exp(-(absorption + vec3f(u_w.underParams.x)) * path) * (.90 * trust));
        }
      }
    }
    var colU = deep;
    let COS_CRIT = sqrt(1. - 1. / (1.332 * 1.332));
    let edge = max(alpha * 1.5, 0.02);
    let win = smoothstep(COS_CRIT - edge, COS_CRIT + edge, cosI);
    // In total internal reflection only aerated sunlit patches need
    // the two shadow maps. Both lookups use explicit level zero.

    let rolling = max(shore.lip,.72*shore.foam*exposure);
    let crushing = (1.-smoothstep(.18,.85,jac))*smoothstep(.03,.49,i.worldPos.y);
    let plunging = clamp(max(rolling,crushing)+.39*residual,0.,1.);
    let cover = clamp(max(max(foam,shoreFoam),.46*plunging),0.,1.);
    var shade = 0.0;
    if (win > 0.0 || (cover > 0.0 && NoL > 0.0)) {
      shade = sampleCombinedShadow(i.worldPos);
    }
    if (win > 0.0) {

      let etaExit = 1.332;
      let ci = clamp(cosI, 0., 1.);
      let ct = sqrt(max(0., 1. - etaExit * etaExit * (1. - ci * ci)));
      let Tdir = normalize(-etaExit * (V + ci * Nrm) + ct * Nrm);
      let amplitudes = vec2f(etaExit * ci - ct, ci - etaExit * ct) /
                       max(vec2f(etaExit * ci + ct, ci + etaExit * ct), vec2f(.0001));
      let Fu = .5 * dot(amplitudes, amplitudes);
      // Aim at the local pier/shore height. Bound parallax for very
      // oblique air rays, where the colour buffer runs out of coverage.
      let reachAir = clamp((1.72 - i.worldPos.y) / max(.1,Tdir.y), .25, 8.);
      let projectedAir = u_w.viewProj * vec4f(i.worldPos + reachAir * Tdir, 1.);
      let offsetAir = .5 + vec2f(.5,-.5) * projectedAir.xy / max(.02,projectedAir.w) - uv;
      let wuv = uv + offsetAir * (.24 * inverseSqrt(.0576 + dot(offsetAir,offsetAir)));
      let margin = max(abs(wuv.x - .5), abs(wuv.y - .5));
      let aboveD = sampleSceneDepthRZ(wuv, resI);
      let visibleAir = aboveD > 1e-6 && margin < .5 && projectedAir.w > .02 &&
                       linearDepthRZ(aboveD, nearP, farP) > -vp.z + .008;
      var above: vec3f;
      if (visibleAir) {
        above = textureSampleLevel(sceneColorTex, linClampSmp, wuv, 0.).rgb;
      } else {
        above = skyLod(Tdir, clamp(log2(max(alpha * 900., 1.)), 0., skyMaxLod));
      }
      let aT = max(alpha * 1.4, 0.03);
      let mu = max(dot(Tdir, sunDir), 0.0);
      let dT = mu * mu * (aT * aT - 1.0) + 1.0;
      let sunLobe = aT * aT / (PI * dT * dT) * 0.25;
      colU = mix(deep, mix(above + sunColor * sunLobe * shade * select(1.,0.,visibleAir), deep, Fu), win);
    }

    if(cover>.006) {
      // Filter both scales on the actual water-surface footprint. Move
      // the lookup in world space to keep parallax when diving past a pile.
      let density = smoothstep(.012,.82,cover);
      let spread = .048+.66*plunging+.19*density;
      let slant = min(dist,min(1.62,spread/max(.27,abs(cosI))));
      let drift = (V.xz-.51*shore.dir)*slant;
      let fracTime = tTime*.16;
      let cells = textureSampleGrad(foamPhoto,linRepSmp,
          (i.vXZ+.18*drift)*.59+shore.dir*fracTime,dxXZ*.59,dyXZ*.59);
      let suspended = textureSampleGrad(foamTex,linRepSmp,
          (i.worldPos.xz+.76*drift)*.36+.23*(cells.ba-.5)-vec2f(.19,.27)*fracTime,
          dxW*.36,dyW*.36);
      let lacy = smoothstep(.21,.81,.66*cells.r+.34*cells.g+.44*(suspended.g-.5));
      let cloud = smoothstep(.19,.81,suspended.r+.37*(cells.g-.5));
      let plume = (.15+.85*cloud)*(.35+1.44*plunging)*slant;
      let mist = 1.-exp(-cover*(plume*2.03+lacy*2.38+.18));
      let foamLight = ambientU*.34+sunColor*(shade*(.12+.31*max(NoL,0.)));
      let filtering = exp(-absorption*(.13+.91*slant));
      let air = foamTint*foamLight*filtering*vec3f(.73,.93,1.02)*(.61+.68*lacy+.22*cloud);
      colU = mix(colU, air, mist);
    }
    // Encode underside tag (< 0) AND finite f16-safe distance to water surface in rgba16float alpha!
    return vec4f(colU, -clamp(dist, 0.01, 50000.0));
  }

  // --- Refraction + Beer-Lambert absorption (skip 2nd depth + sceneColor taps on deep open ocean where T == 0!) ---

  let coastShadow = sampleSunShadowOnly(i.worldPos);
  let mobileShadow = sampleFloatShadow(i.worldPos);
  let shadow = min(coastShadow,mobileShadow);
  var volumeLight = shadow;
  var hullShade = 0.;
  var faceReach = run;
  var churn = 0.;
  if (!SKIP_WAKE && u_w.jet.x > .5) {
    let dp = i.worldPos.xz-u_w.jetTrack[0].xy;
    if (dot(dp,dp)<49.) {
      faceReach *= smoothstep(25.,49.,dot(dp,dp));
      // Approximate a shallow optical integral down the view ray. Project
      // toward the surface along the transmitted sun direction. Keep the
      // real surface silhouette for direct glints, crest light and foam.
      let tv = refract(-V,vec3f(0.,1.,0.),.75019);
      let ts = refract(-sunDir,vec3f(0.,1.,0.),.75019);
      let slope = tv.xz/max(.36,-tv.y)-ts.xz/max(.36,-ts.y);
      let stepSun = vec3f(slope.x,0.,slope.y);
      let s1 = sampleFloatShadow(i.worldPos+.41*stepSun);
      let s2 = sampleFloatShadow(i.worldPos+1.24*stepSun);
      let part = .23*mobileShadow+.26*s1+.17*s2+.34;
      volumeLight = min(coastShadow,mix(part,mobileShadow,smoothstep(22.,49.,dot(dp,dp))));
      // Solve for the inclined keel and the nearest chine. z is measured
      // forward from the saddle, x to starboard, in metres.
      let attitude = u_w.jetAttitude[0];
      let z = dot(dp,attitude.xy);
      let x = dot(dp,vec2f(attitude.y,-attitude.x));
      let nose = max(0.,z-.65);
      let tail = max(0.,-z-.88);
      let beam = max(.035,.612-.061*z*z-.33*nose*nose-.108*tail*tail);
      let section = min(1.,abs(x)/beam);
      let forward = z+.84;
      let keel = -.303+.045*forward*forward+.251*nose*nose+.205*tail*tail;
      let baseY = u_w.jetNozzle[0].z-.018+(z+1.675)*attitude.z+x*attitude.w;
      let bottom = baseY+keel+(.15+.212*section)*section*(1.-.52*nose);
      let gap = bottom-i.worldPos.y;
      let side = max(abs(x)-beam,0.);
      let end = max(0.,abs(z-.0375)-1.6375);
      let r2 = side*side+end*end;
      let dist2 = r2 + max(gap,0.)*max(gap,0.);
      
      let solidAngle = (1.-smoothstep(.65,4.,dist2))/(1.+2.95*dist2+5.9*r2);
      hullShade = solidAngle*(1.-smoothstep(.38,.94,-gap));
      let pressure = clamp(u_w.jetWater[0].w,0.,1.);
      churn = exp(-r2*6.4)*(1.-smoothstep(.16,.57,gap))*(1.-smoothstep(.26,.85,-gap))*
               smoothstep(-.06,.54,1.-z)*pressure;
    }
  }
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
  var submergedSolid = 0.;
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
    var transmission = 1.;
    if (bed > 0.0 && bed < 32.0 && thick > 0.0 && rawSceneD > 1e-6 && u_w.opticsParams.y > 0.0) {
      let amount = u_w.opticsParams.y * (1.0 / 0.06);
      let ratio = mix(1.0, eta, min(1.0, amount));
      let bend = (cosT - eta * NoV) * amount;
      let down = ratio * V.y + bend * Nrm.y;
      let nv = dv + u_w.viewMat[1].xyz * Nrm.y;
      let forward = max(0.05, ratio * viewCos + bend * nv.z);
      
      let nearWave = (1.-smoothstep(6.+4.*faceReach,20.+6.*faceReach,dist))*smoothstep(.18,1.1,bed);
      let crossWave = min(1.,(1.28+.5*faceReach)*nearWave)*(1.-smoothstep(.11+.16*faceReach,.25+.2*faceReach,viewSlope))
                    * smoothstep(.22,.95,thick) * min(1.,amount);
      let bedPath = bed / max(0.12,down);
      let path = mix(min(thick,bedPath),bedPath,crossWave);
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
      
      let raised = smoothstep(.08, .52, bed - thick*viewSlope) * (1. - smoothstep(1.5, 4., thick));
      // Derive parallax from the wave alone. Driving this angle with the
      // opaque depth makes the offset jump on crossing a submerged edge.
      
      let incidence = max(.77*nearWave, smoothstep(.185,.715,viewSlope));
      let bentWeight = min(1.0, amount) * reach * floorTrust;
      opticalPath = mix(thick, path, bentWeight * mix(0.26, 1.0, incidence));
      let proj = vec2f(-u_w.projMat[0].x, u_w.projMat[1].y);
      let tilt = nv.xy - vp.xy / min(vp.z, -1e-4) * nv.z;
      let shift = proj * mix(nSgl, tilt, incidence) * (0.5 * bend * path / expected);
      let radius = .002 + .010 * smoothstep(.055,.24,viewSlope) + .101 * incidence * incidence;
      let limit = radius * inverseSqrt(radius * radius + dot(shift, shift));
      ruv += shift * limit;
      let hit = linearDepthRZ(sampleSceneDepthRZ(ruv, resI), nearP, farP);
      
      let dyView = 2. * (uv.y - ruv.y) / u_w.projMat[1].y;
      let hitY = camPos.y + hit * (dyView * u_w.camWorld[1].y - V.y / viewCos);
      let edge = max(abs(ruv.x - 0.5), abs(ruv.y - 0.5));
      let projected = incidence * limit;
      let reference = mix(sceneDepth, expected, projected);
      let spread = mix(thick, path, projected);
      let error = abs(hit - reference);

      let skin=(1.-smoothstep(.066,.18,bed))*(1.-smoothstep(.72,1.75,dist));
      let trust=1.-smoothstep(mix(.08+.16*spread,.002+.092*spread,skin),
                             mix(.28+.54*spread,.006+.25*spread,skin),error);
      let bentLength = max(0., hit-waterDepth) / mix(viewCos,forward,limit);
      let receiver = smoothstep(.08,.54,bed-bentLength*max(.12,down)) *
                     (1. - smoothstep(1.55,4.,bentLength));
      let nearSolid = max(max(raised,receiver),crossWave);
      let submerged = 1. - smoothstep(-.04,.06,hitY-i.worldPos.y);
      let deepEnough = smoothstep(.008,.085,hit-waterDepth) * submerged;
      keep = max(trust,nearSolid) * deepEnough * (1. - smoothstep(.486,.5,edge)) * reach;

      // A valid bent ray can still hit submerged timber. If it misses,
      // return the in-scattering of the water instead of unwarped timber.
      if (keep > 0.) {
        refracted = textureSampleLevel(sceneColorTex, linClampSmp, ruv, 0.).rgb;
      }
      transmission = mix(1.,keep,crossWave);
      keep = max(keep,crossWave);
      submergedSolid = mix(raised,receiver,keep);
      thick = mix(thick,bed/viewSlope,crossWave);
      // When the refracted ray misses the near object, recover the same
      // attenuation as the adjacent unobstructed shelf.
      let bedRoute = mix(bentLength,min(bentLength,bedPath),mix(.26,1.,incidence));
      opticalPath = mix(opticalPath,mix(bedRoute,min(bentLength,bedPath),receiver),nearSolid*keep);

    }
    
    // Red dies off first along the sloping shelf. Turbulent troughs
    // extinguish a little more of the bottom through the sheet of water.
    
    let agitation = min(1., .55 * abs(i.worldPos.y) + .4 * shoreFoam + .36 * residual);
    let cloud = turn*(.24+.39*shore.lip+.19*shoreFoam);
    let foamPath = min(opticalPath,1.65)*cloud;
    let aeration = min(1., shore.lip + .65 * bubbles + .45 * shoreFoam);
    
    // The thin, aerated layer clinging to a submerged obstacle scatters
    // light before it reaches the eye. Fold the layer into the optical
    // depth at the actual bent hit, not the unwarped foreground silhouette.
    var bubbleExt = 0.;
    if (submergedSolid > 0.) {
      let pitch = smoothstep(.045,.58,1.-Nrm.y*Nrm.y);
      let white = min(1.,max(shoreFoam,shore.lip)+.43*residual+.63*bubbles);
      var washPower = 0.;
      if (!SKIP_WAKE && u_w.jet.x > .5) {
        let d = i.worldPos.xz-u_w.jetTrack[0].xy;
        washPower = (1.-smoothstep(2.25,12.,dot(d,d))) * smoothstep(1.,8.,abs(u_w.jet.y));
      }
      let churned = .27 + .54*pitch + 3.2*white + (1.94+1.68*pitch)*washPower;
      bubbleExt = submergedSolid * churned * min(1., .76/max(.01,opticalPath));
    }
    let extinction = absorption * vec3f(1.08, 1.03, 1.13) * (1. + .31*agitation)
                   + vec3f(u_w.underParams.x * (.88 + .63 * agitation) + bubbleExt);
    T = transmission * exp(-(extinction + .063 * aeration) * opticalPath - foamPath - vec3f(2.22,1.66,1.32)*churn*min(opticalPath,.74));
    if (keep < 1.0 && (max(T.x, max(T.y, T.z)) > 1e-4 || thick * viewSlope < 0.14 + dist * 5e-4)) {
      refracted = mix(textureSampleLevel(sceneColorTex, linClampSmp, uv, 0.0).rgb, refracted, keep);
    }
  }

  let vth = thick * viewSlope;
  let flood=clamp(RUN_SCALE*i.spacing.z,0.,1.);
  let ebb=clamp(-EBB_SCALE*i.spacing.z,0.,1.);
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
      let band = smoothstep(0.0, 0.027, thick) * (1.0 - smoothstep(0.045, 0.23, thick));
      collar = immersion * band;
    }
  }
  if (depthBelow < 6.0) {
    let obst = smoothstep(0.5, 1.5, depthBelow + i.worldPos.y - vth);
    let act = clamp(residual * 1.5 + shoreFoam + 0.6 * obst, 0.0, 1.0);
    var contact = smoothstep(mix(u_w.foamParams.z, 1.0, obst), 0.0, vth) * smoothstep(6.0, 2.0, depthBelow) * mix(0.0, 0.5, act);
    contact *= smoothstep(0.03, 0.2, vth) * (1.0 - smoothstep(300.0, 600.0, dist));
    collar = max(collar, (0.55 + 0.65 * obst) * contact);
    // The front gathers bubbles, then leaves a thinner trail behind.
    // Fade against the sand only once, after the individual cells resolve.
    if (vth > 0.0 && vth < 0.122 && depthBelow < 0.55 && dist < 64.0 && u_w.shoreWave.x > 0.0) {
      let sheet = (1.0 - smoothstep(0.08, 0.55, depthBelow)) * (1.0 - smoothstep(34.0, 64.0, dist));
      let edge=(1.-smoothstep(.007,.073+.035*flood,vth))
              *(.26+.55*i.spacing.y+.37*flood)*(1.-.54*ebb);
      let wetSand = smoothstep(0.01, 0.19, u_w.shoreWave.x) * (1.0 - smoothstep(0.06, 0.38, depthBelow));
      leadingEdge = sheet * min(1.,edge) * max(wetSand, smoothstep(0.025, 0.47, act + 0.18 * history.z));
    }
  }

  if (collar > 0.0) {
    // Anchor to the displaced waterline and carry the cells past the post.
    // A varying local velocity times absolute time would stretch the lace.
    let skin = textureSampleGrad(foamPhoto, linRepSmp, i.worldPos.xz * 0.53 - u_w.shoreParams.zw * (0.091 * tTime),
                                 dxW * 0.53, dyW * 0.53);
    collar *= smoothstep(0.32, 0.81, skin.r * 0.73 + skin.g * 0.27);
  }

  // --- Lighting & Atlas SSS ---
  let ambient = skyLod(vec3f(0.0, 1.0, 0.0), skyMaxLod);
  let sun = sunColor * shadow;

  let h = max(i.worldPos.y, 0.);
  let shelf = 1. - smoothstep(.83, 9.5, depthBelow);
  
  let relative = i.worldPos.y/max(.31,shore.wave0.x);
  let shoulder = smoothstep(.015,1.27,relative);
  let lee = smoothstep(-.18,.49,dot(wall.xz,shore.dir));
  let irradianceCos = mix(NoL,dot(wall,sunDir),run);
  let sheltered = 1.-smoothstep(.045,.79,irradianceCos);
  let core = run*(.35+.36*lee+.29*sheltered)*(1.-shoulder);
  let scatterLight = ambient + sunColor * ((.13 + .87*volumeLight) * max(sunDir.y, 0.));
  
  let waterTint = mix(vec3f(.66,.495,.665), vec3f(.99,1.09,.91), shelf);
  let daylight = smoothstep(.06,.41,sunDir.y);
  let loss = 1.-daylight*(.42*core+.23*sheltered);
  let shallows = 1. + .76 * exp(-.48 * max(depthBelow, 0.));
  
  let backscatter = scatterCol * waterTint;
  let broad = dot(backscatter, vec3f(.20,.68,.12));
  let filtered = mix(backscatter,vec3f(broad),.072);
  var inscatter = (filtered * scatterLight * shallows + .014 * ambient) * loss;
  let alignment = clamp(-dot(sunDir,V), 0., 1.);
  let wrap = clamp(.42 - .58 * dot(sunDir,V),0.,1.);
  let forwardLight = wrap * wrap * wrap;
  let backFace = clamp(.5-.5*irradianceCos,0.,1.);
  let k1 = u_w.sssParams.x * h * (alignment*alignment*alignment*alignment) * backFace*backFace*backFace;
  let k2 = u_w.sssParams.y * NoV * NoV;
  var sss = (k1 + k2 + u_w.sssParams.z * max(irradianceCos,0.)) * scatterCol * sunColor * volumeLight;
  let compression = max(shore.lip, (1. - smoothstep(.08,.72,jac)) * smoothstep(.01,.32,h));
  let thin = max(compression,run*shoulder*(.68+.32*lee));
  if (thin > .001) {
    let headRoom = max(0.,1.27*shore.wave0.x-h);
    let entry = max(.24,.81*sunDir.y+.19*abs(irradianceCos));
    let chord = .14+min(3.6,(headRoom+.53*(1.-thin))/entry)*(1.-.71*compression);
    let beam = sunColor * volumeLight * exp(-absorption * chord);
    let scatterGain = .48+2.64*forwardLight+run*(.36+.98*turn+.31*sheltered);
    let volume = filtered*vec3f(1.11,1.42,1.22)*(thin*scatterGain);
    let entrained = max(max(shore.lip,crestLace),.58*turn*shoulder);
    let cloudy = foamTint*entrained*(.018+.078*forwardLight+.026*turn);
    sss += beam*(volume+cloudy);
  }
  var body = refracted * T + (inscatter + sss) * (1.0 - T);

  var turb = clamp(residual * 0.8 + shoreFoam * 0.6, 0.0, 1.0) * smoothstep(5.0, 1.0, depthBelow) * smoothstep(0.1, 0.8, column);
  if (turb > 0.0) {
    turb *= .57+.25*i.coast.w+.12*i.coast.z;
    let ext = .88 * turb;
    let Tt = T * exp(-ext * opticalPath);
    let wm = min(ext / (ext + dot(absorption, vec3f(0.333))), 0.4);
    body = refracted * Tt + mix(inscatter + sss, inscatter * vec3f(1.2, 1.1, 0.75), wm) * (1.0 - Tt);
    let suspension = smoothstep(0.04, 0.65, turb) * max(shoreFoam, residual);
    let milky = vec3f(0.21, 0.43, 0.41) * (ambient + sun * max(sunDir.y, 0.0));
    body = mix(body, milky, (.13+.18*shoulder+run*(.12*compression-.035-.062*shoulder))*suspension);
  }

  // Crests shelter the adjacent trough from direct sunlight.
  // Leave the thin run-up sheet clear over the sand.
  body *= 1.-daylight*core*smoothstep(.06,.55,column)*vec3f(.51,.38,.21);
  // Light returned from submerged bubbles persists after the lace dissolves.
  if (bubbles > 0.0) {

    let aerated = mix(vec3f(.035,.18,.24),vec3f(.20,.46,.47),dye) * (ambient+sun*max(sunDir.y,0.));
    body = mix(body, aerated, 0.73 * bubbles * smoothstep(0.0, 0.28, vth));
  }

  // Average reflections for both polarizations using the same transmitted
  // angle as the bed ray. Keep the rough-surface grazing attenuation.
  let F0 = 0.02;
  
  // The filtered capillary map loses slope variance beyond its first
  // few mips. Broaden the reflected cone on exposed, rough water.
  
  let unresolvedWind = smoothstep(.006,.073,footprint);
  let chop = min(1.,damp.z + dot(localSlope,localSlope));
  let windVariance = chop * (.00063 + .00147*slick + unresolvedWind*(.0022 + .0015*slick));
  let cone = sqrt(alpha2 + windVariance);
  let F90 = max(1. - .29 * sqrt(cone), F0);
  
  let grazing = (1. - smoothstep(.12,.40,NoV));
  
  let fCos = min(1.,sqrt(NoV*NoV + grazing*(.76*cone*cone+.0028*unresolvedWind)));
  let transCos = sqrt(1. - eta*eta*(1. - fCos*fCos));
  let rs = (eta * fCos - transCos) / (eta * fCos + transCos);
  let rp = (fCos - eta * transCos) / (fCos + eta * transCos);
  
  // Smith masking accounts for neighbouring facets hiding the grazing
  // lobe. Remain continuous as the tilted normal turns away from the eye.
  let Gview = 2.*NoV / (NoV+sqrt(NoV*NoV + cone*cone*(1.-NoV*NoV)));
  let F = F0 + (F90 - F0) * (.5*(rs*rs+rp*rp)-F0) * (.24+.76*Gview) / (1. - F0);

  // Planar reflection (linear HDR premultiplied) over Hillaire sky cubemap (skipped when reflection pass is culled!)
  let R = reflect(-V, Nrm);
  // A ray pointing back into a wave sees adjacent water, not a second
  // mirrored sky. Round the transition over the unresolved slope cone.


  // Facets tilt past horizontal on a passing crest. A reflected ray
  // travelling back into the adjacent wave inherits its filtered body
  // colour. Let the rough cone straddle the horizon without a hard cut.
  // A trough sees a smaller solid angle of sky than its crest. Allow the
  // neighbouring swell to mask the horizon, keeping a smooth penumbra
  // even when the mirror ray points just below the waterline.
  
  let across = abs(dot(R.xz,shore.dir));
  let horizon = R.y+.096*min(i.worldPos.y,0.)-core*(.066+.22*across);
  let skyView = smoothstep(-.064-1.26*cone,.084+1.53*cone,horizon);
  var refl = body;
  if (skyView > 0.) {
    var planar = vec4f(0.);
    if (u_w.underFlags.w > .5 && depthBelow > -.26) {
      // Seed the reflection ray near its receiver. An offshore hull
      // can be metres from the fragment even when the beach is far away.
      var span = clamp(2.2+.86*sh.y,2.2,32.)*(1.-.8*immersion);
      if (!SKIP_WAKE && u_w.jet.x > .5) {
        let toward = u_w.jetTrack[0].xy-i.worldPos.xz;
        let sq = dot(toward,toward);
        if(sq<100.) {
          let along = dot(toward,R.xz);
          let align = smoothstep(-.35,.28,along)*(1.-smoothstep(.8,6.25,sq-along*along));
          span = mix(span,max(.32,along),align*(1.-smoothstep(45.,100.,sq)));
        }
      }
      span *= 13.7*u_w.opticsParams.z;
      let origin = vec3f(-toCam.x,camPos.y+i.worldPos.y,-toCam.z);
      let ray = origin+span*R;
      let pc = u_w.reflMatrix*vec4f(ray,0.);
      var puv = pc.xy/max(.001,pc.w);
      if (pc.w>.001 && all(abs(puv-.5)<vec2f(.5))) {
        var nearHit = 0.;
        var above = 1.;
        if (dist < 24. && cone < .205 && span>.0) {
          let size = vec2i(textureDimensions(reflectedDepth));
          let px = clamp(vec2i(puv*vec2f(size)),vec2i(0),size-1);
          let depth = textureLoad(reflectedDepth,px,0);
          if (depth > 0.) {
            // Recover the world point on the mirror ray, including the
            // oblique clipping plane. Project that point onto the actual
            // reflected direction and reproject once. At a flat interface
            // origin and R are parallel, making the UV correction zero.
            let ratio = u_w.reflMatrix[3].z / max(1.e-5,depth*pc.w-pc.z);
            let along = min(48.,span + (ratio-1.)*dot(ray,R));
            let confidence = (1.-smoothstep(14.,24.,dist)) * (1.-smoothstep(.12,.205,cone));
            let corrected = (max(.04,along)-span)*confidence;
            let projR = u_w.reflMatrix*vec4f(R,0.);
            let delta = (projR.xy-puv*projR.w)*(corrected/max(.14,pc.w+projR.w*corrected));
            // Bound motion across a foreground silhouette. An intersection
            // behind the crest falls back to sky rather than a clipped copy.
            puv += delta * (.032*inverseSqrt(.001024+dot(delta,delta)));
            let hitY = ratio*ray.y-camPos.y;
            let exposed = smoothstep(-.38,.08,hitY-i.worldPos.y)*smoothstep(-.45,.09,along);
            above = mix(1.,exposed,confidence);
            nearHit = confidence*(1.-smoothstep(1.,13.,along));
          }
        }
        let edge = max(abs(puv.x-.5),abs(puv.y-.5));
        let exposureP = (1.-smoothstep(.458,.5,edge))*smoothstep(-.26,.22,depthBelow);
        // A short reflected path subtends fewer texels. Resolve the ribs
        // on a hull and ropes on the pier without sharpening the horizon.
        let level = clamp(log2(max(cone*(73.-44.*nearHit),1.)),0.,6.);
        planar = textureSampleLevel(reflTex,linClampSmp,puv,level)
               * (exposureP*above*planarFade(camPos.y));
      }
    }
    var incoming = planar.rgb;
    if (planar.a < 1.) {
      let lod = clamp(log2(max(cone*326.,1.)),0.,skyMaxLod);
      incoming += skyLod(R,lod)*(1.-planar.a);
    }
    refl = mix(body,incoming,skyView);
  }

  let aS = clamp(.87*cone, .019, .89);
  let H = normalize(sunDir + V);
  let NoH = clamp(dot(Nrm,H),0.,1.);
  let nl = max(NoL,0.);
  let cos2 = max(NoH*NoH,.001);
  let sunWidth2 = .000051 + aS*aS*(.69 + .24*daylight);
  let peakD = exp((cos2-1.) / (sunWidth2*cos2)) / (PI*sunWidth2*cos2*cos2);
  let D = mix(dGgx(NoH,aS),peakD,glint*(.86+.12*daylight));
  let vis = vGgx(NoV,nl,aS);
  let Fs = fSch(dot(V,H),vec3f(F0)).x;
  var spec = sun * (PI*D*vis*Fs*nl);

  // Aeration interrupts the mirror at the hull and in the spent breaker.
  let air = max(bubbles, max(shoreFoam, history.y));
  let specKeep = 1.-(.46-.18*run*(1.-compression))*smoothstep(.18,.94,air);
  let interfaceDepth = max(column, mix(vth, thick, immersion));
  let reflected = F * mix(.86, 1., max(immersion, smoothstep(.03,.53,vth)));
  spec *= (1. - .24 * daylight * smoothstep(.018, .11, cone))
        * smoothstep(-.043, .064, dot(Nrm,V));
  var col = mix(body, refl, reflected * specKeep) + spec * specKeep;
  col = mix(refracted, col, smoothstep(0.0, mix(.063, .023, max(wash, immersion)) + dist * 5e-4, interfaceDepth));


  // Use the primary train's displaced travel time. The overturning mesh
  // leaves the peak at phase zero and arrives about half a radian ahead.
  // All phase windows close at both ends of the wrapped interval.
  let surfBand=smoothstep(.16,.44,shore.wave0.x)*(1.-smoothstep(6.5,11.,depthBelow));
  let phaseFace=shore.wave0.w-TWO_PI*floor((shore.wave0.w+PI)/TWO_PI);
  let crestFall=smoothstep(-.66,-.12,phaseFace)*(1.-smoothstep(.025,.51,phaseFace));
  let spentSide=smoothstep(.08,.78,phaseFace)*(1.-smoothstep(1.64,2.92,phaseFace));
  let contactSkin=max(i.flow.z,max(history.w,0.));
  let exposedFace=surfBand*(1.-smoothstep(.0,.28,contactSkin));
  let activeFilm=crestFall*max(shore.lip*exposure,shoreFoam);
  let downhill=clamp(dot(localSlope,localSlope),0.,1.);
  let fallFilm=max(activeFilm,shoreFoam*(.095+.32*spentSide));
  // Crossed ripples feed detached flecks but never fill an entire face.
  let frontFilm=max(fallFilm, wash*(.24+.55*crestFall));
  let capSupply=mix(shoreFoam,max(i.flow.z,frontFilm),exposedFace);
  let rollWash=mix(wash,max(i.flow.z,wash*(.17+.75*crestFall)),exposedFace);
  let carry=1.-exposedFace*(.72-.49*spentSide);
  let remnants=max(0.,residual-.112*exposedFace)*carry;
  let spentFilm=min(remnants,history.y*carry);
  let surfaceAir=max(bubbles,max(capSupply,spentFilm));
  foam*=1.-exposedFace*(.72-.66*crestFall);
  // --- Foam erosion & billow shading (gated textureSampleGrad skips ALL 7 taps on 90-99% of ocean pixels!) ---
  var cover = 0.0;
  var pat = 0.0;
  var fh = 0.5;
  var dens = 0.0;
  var fg = vec2f(0.0);
  var runTravel = vec2f(0.0);
  var rimLight=0.;
  var washDetail=0.;
  var cellShade=0.;
  var glints=0.;
  var backwash = 0.0;
  if (foam > 0.0 && wakeCover <= sqrt(foam)) {
    let foamSampleA = textureSampleGrad(foamPhoto, linRepSmp, i.vXZ * 0.11, dxXZ * 0.11, dyXZ * 0.11);
    let foamSampleB = textureSampleGrad(foamTex, linRepSmp, i.vXZ * 0.031 + 0.37, dxXZ * 0.031, dyXZ * 0.031).r;

    let capillaryFilm=foamSampleA.r+.54*(foamSampleA.r-foamSampleA.g);
    pat=clamp(.77*capillaryFilm+.23*foamSampleB,0.,1.);
    cover = smoothstep(1.05 - foam, 1.3 - foam, pat) * sqrt(foam);
    fh = foamSampleA.g;
    fg = (0.5 - foamSampleA.ba) * 64.0 * 0.11;
    dens = foam;
  }

  if (wakeCover > cover) {
    cover = wakeCover;
    pat = filmPattern;
    fh = filmHeight;
    fg = filmGradient;
    dens = wakeSkin;
  }
  let shallow = smoothstep(-0.54, 0.025, sh.x);
  var stream = (shore.dir + i.flow.xy) * (1.0 - 0.8 * i.contact.w);
  var turnRate = 0.;
  var pileFilm=0.;
  if (i.flow.z > 0. && inPier(i.worldPos.xz)) {
    let radial = pierRadial(i.worldPos.xz);
    let r2 = max(dot(radial, radial), .04);
    let gap = sqrt(r2) - .20;
    let bend = stream - radial * (2. * dot(radial, stream) / r2);
    stream += bend * (.04 / r2) * (1. - smoothstep(.48, 1., gap));
    turnRate = 1. - smoothstep(.0, 1., gap);
    // Use the displaced cylinder normal to put the pressure tongue on the
    // upstream part of the pile. Flow separates on both flanks. A thinner
    // ribbon follows the converging current behind the post.
    let nose=-dot(shore.dir,radial)*inverseSqrt(r2);
    let flank=1.-abs(nose);
    let stern=smoothstep(.26,.88,-nose);
    let strike=smoothstep(-.31,.78,nose);
    let curved=turnRate*flank;
    let around=stream-radial*(dot(stream,radial)/r2);
    stream+=around*(.29*curved);
    pileFilm=i.flow.z*turnRate*(.23+.69*strike+.32*curved+.14*stern);

  }
  if (shallow > 0.0 && shore.wave0.z > 0.0) {
    let excursion=swashExcursion()*(i.spacing.y-.5);
    runTravel=stream*(shallow*excursion);
    let head=smoothstep(.15,.48,u_w.shoreWave.x)*smoothstep(.02,.17,i.coast.x);
    backwash=shallow*head*exposure*(.08+.57*i.spacing.y+.28*flood)*(1.-.34*ebb);
  }
  if (capSupply > 0.0 || leadingEdge > 0.0 || backwash > 0.0) {
    // The foam follows the water parcels, slower than the crest. Centre
    // both traces on zero age and hide the wrap with a smooth crossfade.
    let FLOW_T = 1.84;
    let transport = min(1.77, 0.49 * shore.wave0.z / max(shore.wave0.y, 1e-3));
    // Shorten the backtrace as the flow turns around a narrow pile.

    // Surface shear follows the wind along the swell. Gravity drives the
    // liquid downhill on either side of a tipping wave. Only the bounded,
    // staggered parcel ages multiply local velocities, so the field does
    // not stretch or jump as time accumulates.
    let headWind=u_w.shoreParams.zw*(min(.47,.028*u_w.shoreParams.y)*crestFall);
    let descent=localSlope*(.82*inverseSqrt(1.+dot(localSlope,localSlope)));
    let slip=exposedFace*(headWind-descent);
    let drift=(stream*mix(transport,.06,shallow)+slip)*(FLOW_T*(1.-.82*turnRate));

    let cycle = tTime / FLOW_T;
    let f0 = fract(cycle);
    let f1 = fract(cycle + 0.5);
    let wb = smoothstep(0.0, 1.0, abs(2.0 * f0 - 1.0));
    let uv0 = fract(vec2f(0.754878, 0.569840) * floor(cycle));
    let uv1 = fract(vec2f(0.414214, 0.732051) * floor(cycle + 0.5) + 0.43);
    let turn = mat2x2f(vec2f(0.8, 0.6), vec2f(-0.6, 0.8));
    // Keep most of the texture in parcel space. Compress the upper face
    // along the orbit as it pitches, and stretch the film at the advancing lip.

    let axis=u_w.shoreParams.zw;
    let stretch=mat2x2f(vec2f(1.22,0.)-.55*axis.x*axis,
                        vec2f(0.,1.22)-.55*axis.y*axis);
    let shear=.24+.42*max(turnRate,.79*shallow);
    let trace=mix(i.vXZ,i.worldPos.xz,shear)-runTravel
             +.024*localSlope-.16*shore.dir*max(0.,i.worldPos.y);
    let traceDx=mix(dxXZ,dxW,shear);
    let traceDy=mix(dyXZ,dyW,shear);
    let flowUV=stretch*trace;
    let flowStep=stretch*drift;
    let flowDx=stretch*traceDx;
    let flowDy=stretch*traceDy;
    let b0=textureSampleGrad(foamPhoto,linRepSmp,(flowUV-flowStep*(f0-.5))*.238+uv0,
                              flowDx*.238,flowDy*.238);
    let b1=textureSampleGrad(foamPhoto,linRepSmp,turn*(flowUV-flowStep*(f1-.5))*.279+uv1,
                              turn*flowDx*.279,turn*flowDy*.279);
    // Coarse billows survive the mip levels where individual bubbles
    // disappear. Use their height and gradient to light the same ridges.
    let roller = trace - .58 * u_w.shoreParams.zw * tTime * u_w.shoreWave.z;
    let billows = textureSampleGrad(foamTex, linRepSmp, roller * .088 + .5, traceDx * .088, traceDy * .088);
    // Restore contrast as a new parcel of film replaces the old one.
    let contrast = 1.0 + 1.46 * wb * (1.0 - wb);
    let film = clamp(0.5 + (mix(b0.r, b1.r, wb) - 0.5) * contrast, 0.0, 1.0);
    let sh_ = clamp(0.5 + (mix(b0.g, b1.g, wb) - 0.5) * contrast, 0.0, 1.0);

    let membranes=clamp(film+.76*(film-sh_),0.,1.);
    let sPattern=.84*membranes+.16*sh_+.44*(billows.r-.5)+.15*(billows.g-.5);
    let laceScale = 1.0 - smoothstep(0.04, 0.21, footprint);
    // Thrown whitewater is dense inside the tumbling lip. Farther back
    // connected filaments thin out, revealing windows onto the wave face.
    let crown = smoothstep(0.55, 1.14, i.worldPos.y / max(0.33, shore.wave0.x))
              * smoothstep(0.07, 0.33, shore.wave0.x);
    let breaking = max(crown, max(leadingEdge, i.flow.z));
    // Flood newly breaking ridges. Drain larger holes on the face and
    // trailing side so clear transmitted water survives under the top film.
    let lip = shore.lip * exposure * smoothstep(.0, .15, capSupply);
    let tuft = smoothstep(.19, .77, billows.r + .27 * (film - .5));
    let spill = min(1., capSupply * (.69 + .31 * breaking) * (.64 + .42 * tuft)
                        + .25 * lip + .19 * i.flow.z);

    // A fresh plunging lip traps much more air than its steep draining
    // face. Use the coarse parcel field to break the front into separate
    // tongues. Keep the contact and swash terms independent of the tilt.
    let waveBand=smoothstep(.09,.36,shore.wave0.x)*(1.-shallow);

    // The smooth billow field marks neighbouring groups of bubbles,
    // while the plate supplies the fine walls. Let groups run slightly
    // ahead of the crest as tongues, with clear channels between them.
    let tongue=smoothstep(.20,.71,billows.g+.39*(billows.r-.5));
    let crownSupply=activeFilm*(.61+.53*tongue);
    let shifted=phaseFace+.27*(tongue-.5);
    let traceFall=smoothstep(-.92,-.19,shifted)*(1.-smoothstep(.015,.45,shifted));
    let airborne=shore.lip*exposure*traceFall;
    let laceHead=clamp(crownSupply+.26*airborne*tuft,0.,1.);
    let pouring=mix(waveBand*max(lip,crown*smoothstep(.12,.76,capSupply)),
                    laceHead,exposedFace);
    let drainage=waveBand*(1.-crown)*(1.-max(leadingEdge,i.flow.z));
    let room=exposedFace*(1.-crestFall);
    let rawRaft=spill*(1.-drainage*(.52-.4*tuft))+pouring*(.08+.29*tuft);
    let raft=clamp(rawRaft*(1.-room*(.18+.29*downhill))+
                   exposedFace*airborne*(.025+.17*tongue),0.,1.);
    let filled=smoothstep(.68,.99,raft);
    let net=smoothstep(.72-.57*raft,1.11-.54*raft,sPattern);
    let pockets=smoothstep(.082,.63,membranes+.19*(billows.r-.5));
    let boil=filled*mix(1.,.16+.73*pockets+.26*pouring*(1.-pockets),laceScale);
    var sCover=max(net*sqrt(raft),boil)*(.88+.12*breaking);
    // Gather bubbles into a denser line on the advancing toe, then
    // stretch and separate them into lace on the draining sheet.

    // A little air piles behind the moving nose. The broken net below
    // stretches into channels on reversal instead of travelling intact
    // backwards. Both motions borrow the existing advected billow field.
    let rollerHead=shallow*flood*leadingEdge;
    let trough=shallow*ebb*(1.-tuft);
    let rim=leadingEdge*mix(1.,.12+.88*pockets,laceScale);
    let bank=rollerHead*smoothstep(.09,.74,.53*membranes+.47*tuft);
    sCover=max(sCover,bank);
    let washPower = max(0.65 * backwash, max(0.70 * rollWash, leadingEdge));
    let ribbons = smoothstep(0.78 - 0.43 * washPower, 1.04 - 0.43 * washPower, sPattern);
    sCover = max(sCover, max(rim, ribbons * sqrt(washPower) * (0.58 + 0.4 * max(leadingEdge, rollWash))));
    sCover*=1.-trough*(.54-.36*membranes);
    let rockWash = i.flow.z;
    sCover=max(sCover,pileFilm*(.42+.58*pockets));
    if (rockWash > 0.0 && dist < 115.0) {
      // Reuse the advected billows on both waterline tiles. Keep the
      // mesh-derived contact separate from the beach swash in wash.
      let local = smoothstep(0.0, 0.18, rockWash) * (1.0 - smoothstep(80.0, 115.0, dist));
      // A fresh strike fills holes beside the face, then drains
      // down the deflected current after the pressure pulse has passed.
      let strike = max(history.w, 0.0) * rockWash;
      let lace = 0.66 * sPattern + 0.34 * sh_ + 0.14 * strike;
      let washCover = smoothstep(0.018, 0.54, rockWash) * smoothstep(0.27, 0.75, lace + 0.12 * rockWash);
      let pores = smoothstep(0.17, 0.48, lace);
      let ribbons = smoothstep(0.32, 0.66, lace) * rockWash * (0.64 + 0.22 * strike);
      sCover = mix(sCover, max(sCover * (0.49 + 0.51 * pores), max(ribbons, washCover)), local);
    }
    if (sCover >= cover) {
      pat = sPattern;
      fh=clamp(sh_+.56*(billows.g-.5)+.09*lip+.24*bank-.18*trough,0.,1.);
      dens=max(max(raft*exposedFace,pileFilm),max(spill*(1.-room*.44),max(rim,sCover)));
      let n0 = (b0.ba - 0.5) * (-7.3);
      let n1 = transpose(turn) * (b1.ba - 0.5) * (-8.1);
      fg=stretch*mix(n0,n1,wb)*contrast+2.75*(billows.ba-.5);
    }
    cover = max(cover, sCover);
  }
  // strand cannot exceed residual and patches cannot exceed 0.78 * history.y.
  // Keep ties because they replace the shading normal and density.
  if (remnants > 0.0 && remnants >= cover) {
    let spent = tTime / 8.0;
    let fpRes = fract(spent);
    let shiftA = fract(vec2f(0.618034, 0.414214) * floor(spent));
    let shiftB = fract(vec2f(0.569840, 0.754878) * floor(spent + 0.5) + 0.5);
    let drift = stream * 2.8;
    let r0 = textureSampleGrad(foamPhoto, linRepSmp, (i.worldPos.xz - drift * (fpRes - 0.5)) * 0.13 + shiftA, dxW * 0.13, dyW * 0.13).r;
    let r1 = textureSampleGrad(foamPhoto, linRepSmp, (i.worldPos.xz - drift * (fract(spent + 0.5) - 0.5)) * 0.16 + shiftB, dxW * 0.16, dyW * 0.16).r;
    let rp = mix(r0, r1, smoothstep(0.0, 1.0, abs(2.0 * fpRes - 1.0)));
    let strand = smoothstep(0.85 - 0.65 * remnants, 1.05 - 0.65 * remnants, rp) * remnants;
    // Old bubbles are translucent and sparse. The fast whitecap threshold
    // would erase these patches long before the simulated field decays.
    let patches = 0.78 * spentFilm * smoothstep(0.52, 0.72, rp + 0.25 * spentFilm);
    let rCover = max(strand, patches);
    if (rCover >= cover) { pat = rp; fh = 0.24 + 0.51 * rp; fg = vec2f(0.0); dens = remnants * 0.5; }
    cover = max(cover, rCover);
  }
  // Resolve centimetre-scale cells inside the larger animated billows.
  // Rotate the sample footprint to avoid repeating the base lace. One
  // additional filtered fetch only in close, aerated water.
  if (max(cover, surfaceAir) > 0.025 && (cover > 0.0 || surfaceAir > 0.14) && dist < 46.0 && footprint < 0.044) {
    let rot = mat2x2f(vec2f(0.8, -0.6), vec2f(0.6, 0.8));

    // Keep a constant world frequency. Varying it with water depth causes
    // sliding and violent screen-space aliasing as the toe moves.
    let fineUV=rot*((i.vXZ-runTravel)*.973+.032*localSlope
                    -.062*shore.dir*max(0.,i.worldPos.y)-.051*u_w.shoreParams.zw*tTime);
    let micro=textureSampleGrad(foamPhoto,linRepSmp,fineUV,rot*dxXZ*.973,rot*dyXZ*.973);
    let resolveCells=(1.-smoothstep(.009,.044,footprint))*(1.-smoothstep(24.,46.,dist));
    let membrane=clamp(micro.r+.82*(micro.r-micro.g),0.,1.);
    let edge=4.*cover*(1.-cover);
    let porous=clamp(cover+.81*edge*(membrane-.5),0.,1.);
    let thread=smoothstep(.14,.82,surfaceAir)*smoothstep(.48,.87,membrane+.12*surfaceAir);
    let opened=1.-smoothstep(.058,.45,membrane+.26*(pat-.5));
    // Only the fresh, aerated part of the crest retains much white
    // between the strands. Receding water exposes a wet specular film.
    let fresh=max(max(leadingEdge,i.flow.z),max(shore.lip,bubbles));
    let drained=max(porous,.64*thread)*(1.-opened*(.81-.31*fresh));
    cover=mix(cover,drained,resolveCells);
    let wall=transpose(rot)*(.5-micro.ba);
    fg+=wall*(5.3*resolveCells*cover);
    fh=mix(fh,micro.g,.29*resolveCells);
    // As liquid drains through a shallow raft the windows stay clear
    // even in otherwise dense sheets. Leave a higher meniscus around
    // the holes and light its sunward side from the same signed relief.
    washDetail=resolveCells*(1.-smoothstep(.026,.16,interfaceDepth))*shallow;
    if(washDetail>.001){
      let pore=membrane+.17*(pat-.5);
      let cell=smoothstep(.21,.54,pore);
      let rim=4.*cell*(1.-cell);
      let lace=smoothstep(.205,.735,cover+.31*(membrane-.5))*(.08+.92*cell);
      cover=mix(cover,lace,.91*washDetail);
      fh=mix(fh,clamp(.48*fh+.42*membrane+.25*rim,0.,1.),washDetail);
      rimLight=washDetail*rim*clamp(.55+5.*dot(wall,sunDir.xz),0.,1.);
      fg+=wall*(washDetail*(4.+5.*rim));
    }
    // The same liquid parcels carry all three scales (17, 4 and 1.7 mm).
    // Roll them out before a bubble spans less than two pixels. Explicit
    // gradients filter through oblique views without quad derivatives.
    if(cover>.042 && footprint<.009 && dist<11.){
      let close=(1.-smoothstep(.0028,.009,footprint))
               *(1.-smoothstep(5.,11.,dist))*smoothstep(.042,.26,cover);
      let parcel=(i.vXZ-runTravel)+.013*localSlope
                -.026*shore.dir*max(0.,i.worldPos.y)-.052*u_w.shoreParams.zw*tTime;
      let big=textureSampleGrad(foamBubbles,linRepSmp,parcel*1.92,dxXZ*1.92,dyXZ*1.92);
      var cap=big.ba-.5;
      var cavity=big.r;
      var border=big.g;
      if(footprint<.0034){
        let tiny=textureSampleGrad(foamBubbles,linRepSmp,rot*parcel*7.83,
                                   rot*dxXZ*7.83,rot*dyXZ*7.83);
        // Small cells occupy the spaces between large caps.
        let packed=(1.-smoothstep(.0009,.0034,footprint))*
                   clamp(.77+.34*membrane-.64*big.r,0.,1.);
        cap=mix(cap,transpose(rot)*(tiny.ba-.5),packed);
        cavity=mix(cavity,tiny.r,.71*packed);
        border=mix(border,tiny.g,.75*packed);
      }
      let draining=close*shallow*ebb;
      let depression=close*cavity;
      let wallDepth=close*border;
      let shell=clamp(1.-.68*cavity+.46*border,0.,1.);
      let hole=smoothstep(.46,.86,cavity)*(.88-.24*cover+.24*draining);
      cover=clamp(cover*(1.-close*hole)+wallDepth*.26*(1.-cover),0.,1.);
      fh=mix(fh,.41*fh+.59*shell,.81*close);
      // Use the oriented cap and half-vector for a finite glint lobe.
      // No per-pixel hash and no sparkle left at unresolved distances.
      let gleam=cap-.37*H.xz;
      let pinpoint=max(0.,1.-38.*dot(gleam,gleam));
      let face=clamp(.49+1.41*dot(cap,sunDir.xz),0.,1.);
      // Counterlight catches the far side of the liquid border through
      // each aperture. Clear openings keep a cooler, darker crescent.
      let transmitted=border*(1.-face)*(1.-face);
      glints=close*(border*(.12+.62*face)+.21*transmitted+2.43*pinpoint*pinpoint*(.18+.82*cavity));
      cellShade=(.87-.46*face)*depression-.11*wallDepth;
      fg-=cap*(close*3.6);
      // Only a dense, resolved raft has the tiny bubbles trapped along
      // its borders. Decouple their glints from the normals of the much
      // larger caps. Blending those normals makes the film appear glazed.
      if(footprint<.0009 && cover>.20){
        let spin=mat2x2f(vec2f(.28,.96),vec2f(-.96,.28));
        let beads=textureSampleGrad(foamBubbles,linRepSmp,spin*parcel*18.92,
                                    spin*dxXZ*18.92,spin*dyXZ*18.92);
        let resolved=1.-smoothstep(.0004,.0009,footprint);
        let nest=resolved*smoothstep(.20,.62,cover);
        let trapped=nest*clamp(1.04+.26*border-.76*cavity,0.,1.);
        // Recover contrast lost to normal filtering without a binary
        // coverage threshold. The plate retains optical area in mips.
        let hollow=clamp(.36+1.62*(beads.r-.36),0.,1.);
        let ridge=clamp(.28+1.76*(beads.g-.28),0.,1.);
        let axis=transpose(spin)*(beads.ba-.5);
        let delta=axis-.18*H.xz;
        let spark=max(0.,1.-153.*dot(delta,delta));
        let litRim=ridge*clamp(.51+2.4*dot(axis,sunDir.xz),0.,1.);
        glints=glints*(1.-.65*nest)+trapped*(.7*litRim+.88*spark*spark*hollow);
        cellShade+=trapped*(.52*hollow-.19*ridge-.065);
        cover*=1.-trapped*.31*smoothstep(.39,.97,hollow);
        fg-=axis*(5.4*trapped);
      }
    }
  }
  // Composite wind flecks here to avoid triggering the billow texture
  // lookups on otherwise clear offshore water.
  cover=max(cover,max(.73*collar,crestLace*(1.-.66*exposedFace*(1.-crestFall))));
  if (cover > 0.0) {
    // Dense clusters reach the last few millimetres of water. Clear
    // channels open farther back along the same advected pattern.
    let toeDepth = mix(0.05, 0.022 - 0.018 * cover, leadingEdge);
    let fadeDepth = min(toeDepth, mix(0.05, 0.011, wash));
    cover *= smoothstep(0.0, fadeDepth + dist * 3e-4, interfaceDepth);
    let fN = normalize(Nrm - vec3f(fg.x, 0.0, fg.y) * (0.05 + 0.18 * dens));

    let fl = dot(fN, sunDir);
    let frothDepth=(.14+1.79*dens)*(.47+fh)*(.36+.64*cover);
    let pathFog = frothDepth / max(.43,dot(fN,V));
    let cloudTransmission = exp(-pathFog);
    let ao = mix(0.32, 1.0, smoothstep(0.23, 0.98, fh));
    let solid=smoothstep(.24,.95,dens*(.31+.48*fh+.54*cover));
    let foamAlbedo = mix(foamTint, vec3f(0.935, 0.954, 0.965), max(solid, smoothstep(0.3, 0.9, pat) * 0.6));
    var lit = sun * (0.15 + 0.85 * clamp(fl * 0.8 + 0.2, 0.0, 1.0)) * mix(ao, 1.0, 0.21) + ambient * vec3f(0.86, 1.02, 1.18) * ao;
    lit += sun * pow(clamp(dot(sunDir, -V), 0.0, 1.0), 4.0) * 0.4 * (1.0 - solid);
    var foamCol = u_w.foamParams.w * foamAlbedo * lit;
    // A shallow raft has little self-shadow and picks up light scattered
    // back through the film by the sunlit sand. Preserve the shadow term.
    let shallowFoam = max(leadingEdge, 0.28 * shallow) * smoothstep(0.19, 0.82, cover);
    foamCol += u_w.foamParams.w * shallowFoam * vec3f(0.93,0.94,0.95) *
               (sun * max(sunDir.y, 0.0) * (0.14 + 0.21 * ao) + ambient * (0.67 - 0.41 * ao));
    foamCol += sun * pow(max(dot(fN, H), 0.0), 90.0) * 0.5 * smoothstep(0.55, 0.85, fh) * solid;
    // Contact shadow on the bed through translucent gaps in the toe.
    // The white caps, deeper water and bare sand remain unaffected.

    let boundary=cover*(1.-cover);
    let overhang=shallow*leadingEdge*(1.-smoothstep(.003,.032,vth));
    // Shade the sand through thin gaps under the moving nose. When the
    // film breaks, only an irregular shadow remains in those openings.
    col*=1.-boundary*(.58*max(leadingEdge,i.flow.z)+1.04*washDetail)
           -.31*overhang*(1.-cover)*smoothstep(.04,.53,pat);
    foamCol*=1.-overhang*(.065+.22*clamp(.83-fl,0.,1.));
    foamCol*=1.-washDetail*(.071+.56*boundary+.17*(1.-fh));
    foamCol*=1.-cellShade;
    foamCol+=glints*(vec3f(1.02,1.12,1.23)*sun+vec3f(.85,1.,1.29)*ambient);
    foamCol+=rimLight*(vec3f(.19,.28,.42)*sun+vec3f(.34,.49,.67)*ambient);

    // Clear air gaps on the lee of a breaking rib expose its blue-green
    // underside. Multiple scattering returns neutral light in thicker foam.
    let bubblyShade = vec3f(.69,.87,.98)+vec3f(.31,.13,.02)*clamp(fl+.36,0.,1.);
    foamCol *= mix(vec3f(1.),bubblyShade,cloudTransmission);
    let filmOpacity=1.-.72*cloudTransmission;
    col=mix(col,foamCol,cover*mix(filmOpacity,.987,solid));
  }


  // The nearby hull blocks a progressively larger part of the sky
  // hemisphere as the gap closes. No fixed dark footprint during a jump.
  col *= 1.-hullShade*vec3f(.42,.34,.29);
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


struct CurlStation {
  crest: vec4f, // xyz, local breaking head in metres
  travel: vec4f, // forward, dimensionless flight time and aeration
  material: vec4f, // surface coordinates, wind shear and overturn
};
@group(2) @binding(0) var<storage,read> curlRead: array<CurlStation>;

// The jet thickens normal to its trajectory as it turns downward.
// Throw it past the landing point as the pocket closes. Both faces
// still share the exact measured landing point at u=1.
fn curlThrow(s:CurlStation,signY:f32)->f32 {
  return .43+s.material.w*(.59+.08*s.material.z+.095*signY);
}
fn curlSidePoint(s:CurlStation,u:f32,signY:f32,seat:f32)->vec3f {
  let t=u*s.travel.z;
  let run=1.12*t*(1.+.076*s.material.z)*(1.+curlThrow(s,signY)*(1.-u));
  let radial=.158*(1.-u*u)*(.82+.31*s.travel.w);
  let y=-.113+(1.85-1.58*t)*t+signY*radial-seat+.096*s.material.z*u*(2.-u);
  return s.crest.xyz+s.crest.w*vec3f(s.travel.x*run,y,s.travel.y*run);
}

@group(1) @binding(12) var<storage,read_write> curlWrite: array<CurlStation>;

// Positive root of the ballistic profile. The lip starts slightly
// inside the water, so its nose seats back into the receiving surface.
fn fallTime(drop:f32)->f32 {
  return (1.85+sqrt(1.85*1.85+6.32*clamp(drop,0.,1.83)))/3.16;
}

@compute @workgroup_size(64)
fn cs_curl(@builtin(global_invocation_id) gid: vec3u) {
  let slot = gid.y*384u+gid.x;
  let eye = u_w.camPosTime.xyz;
  let omega = sqrt(9.81*TWO_PI/u_w.shoreWave.y)*u_w.shoreWave.z;
  // Constant world X slices in the south cove. Its shoaling eikonal
  // descends toward -Z. Fade before the rays turn around the headlands.
  let x = floor(eye.x*4.)*.25 + .25*(f32(gid.x)-192.);
  let frame = (omega*(u_w.camPosTime.w+10.)+5.)/TWO_PI;
  let wave = floor(frame)+f32(gid.y)-3.;
  let q = wave*TWO_PI - omega*u_w.camPosTime.w;
  let tau = (q-5.)/omega;
  var p = vec2f(x,clamp(134.+(2.+.16*tau)*tau,130.,236.));
  let none = CurlStation(vec4f(x,0.,p.y,0.), vec4f(0.,-1.,0.,0.), vec4f(p,0.,0.));
  curlWrite[slot] = none;
  if (q< -4. || q>omega*24.+16. || abs(x)>55. || abs(x-eye.x)>46.) {return;}
  // Solve omega*travel + crossing phase - 2*pi*n = 0. Newton
  // correction follows the travel map rather than global wind. Reject
  // incoherent solutions at folds in the eikonal, not the wave itself.
  for (var j=0; j<4; j++) {
    let tr=travelSample(p);
    let h = shoreSample(p).x;
    // On the last correction use the same propagation delay behind
    // rock and pilings as the receiver. A solved crest bends around
    // obstructions instead of disappearing on the lee side.
    var phase = omega*tr.x + shoreNoisePhase(p)-q;
    if(j==3){phase-=rockPhaseLag(p,h);}
    let dz = phase*sqrt(9.81*clamp(-h,.3,8.))/(omega*max(.76,-tr.z));
    p.y = clamp(p.y-clamp(dz,-12.,12.),128.,239.);
  }
  let dif = p-eye.xz;
  let d2=dot(dif,dif);
  let bed = shoreSample(p);
  let depth = -bed.x;
  if (p.y<136. && abs(p.x-47.)<15.) {return;}
  if (d2>45.*45. || depth<=.40 || depth>=5.95 || dot(dif,u_w.camFwdSide.xz)< -8.) {return;}
  // Reject stations outside the view before the spectral fetches, three
  // shore solutions and two receiver probes. Include the full folding
  // arc and spray outside the grid, as well as both normal neighbours.
  let center=(u_w.viewMat*vec4f(p.x,0.,p.y,1.)).xyz;
  let f=vec2f(u_w.projMat[0][0],u_w.projMat[1][1]);
  if(any(abs(center.xy)*f>vec2f(-center.z)+16.*sqrt(1.+f*f))){return;}
  let tr=travelSample(p);
  if(-tr.z<.68){return;}
  let group=shoreGroup(p);
  let noise=shoreNoisePhase(p);
  let S=surfSample(p);
  let cell=max(1.,sqrt(d2))*u_w.waveDampGrid.w;
  let lod=log2(vec3f(max(.001,cell)*N_TEX)/u_w.cascadeLengths.xyz)+1.;
  let w=waterDisplacementWithShore(p,bed,S,noise,group,lod);
  let origin=p+w.disp.xz;
  // Keep a valid crest for the last tapering column. Never interpolate
  // a visible end down to y=0 if the adjacent phase solution is lost.
  let solved = 1.-smoothstep(.08,.33,abs(omega*tr.x+w.phase-q));
  if(solved==0. || w.disp.y<.042) {
    curlWrite[slot]=CurlStation(vec4f(origin.x,w.disp.y,origin.y,0.),none.travel,none.material);
    return;
  }
  let surface = shoreWavesCore(p,bed,S,w.phase,group,cell);
  // The ray bends as it meets a cross swell or a post. Retain the
  // shoreward component and carry the transverse current into the throw.
  let crossFlow=w.flow-surface.dir*dot(w.flow,surface.dir);
  let launch=surface.dir+.46*crossFlow;
  let dir=launch*inverseSqrt(max(.01,dot(launch,launch)));
  let A=surface.wave0.x;
  let rel=A/max(.32,depth);
  let inc=surface.wave0.w;
  let short = shortPhase(p,inc);
  let spur = .5+.5*cos(short);
  let converge = smoothstep(.41,1.19,w.disp.y/max(.05,A));
  // A finite line of breaking runs along the crest. Advect the group at
  // a fraction of the carrier celerity and use the oblique second train
  // to stagger the onset. The rising and falling flanks have different
  // ages even when the water depth is constant along a sand bar.
  let along=dot(p,vec2f(.981,-.193));
  let drift=along-.34*omega*u_w.shoreWave.y/TWO_PI*u_w.camPosTime.w;
  let lobes=vnoise(vec2f(.113*drift,wave*2.53));
  let peel=.51*drift+2.42*lobes+.51*short+2.38*wave;
  let ramp=.5+.5*cos(peel);
  // The group envelope controls whether a pocket exists. Where two
  // trains overtake each other keep the fold continuous across multiple
  // lobes, and use their phase difference to vary its stage of collapse.
  let press=.50*ramp+.27*lobes+.32*surface.breaking0+.20*spur;
  // A short crest overtaking the main swell can spill across a gap
  // between two peeling sections, especially at a sandbar. Its high
  // pressure shoulder is visible from behind the incoming wave.
  let meeting=smoothstep(.58,.98,spur)*smoothstep(.172,.246,rel);
  let pocket=smoothstep(.11,.75,press+.24*meeting);
  let pitch=smoothstep(.115,.223,rel)*smoothstep(.137,.399,A);
  let roll = clamp(.52*surface.breaking0 + .39*spur + .41*converge,0.,1.);
  let haze = smoothstep(.45,.85,depth)*(1.-smoothstep(4.5,5.85,depth));
  let field = (1.-smoothstep(36.*36.,44.*44.,d2)) * smoothstep(-7.,-2.,dot(dif,u_w.camFwdSide.xz))
            * (1.-smoothstep(42.,52.,abs(x))) * smoothstep(.73,.98,-tr.z)
            * (1.-smoothstep(33.,45.,abs(eye.y)))
            * (1.-smoothstep(3.1,4.,abs(frame-wave)));
  // Keep the entire flight arc clear of hulls, boulders and timber.
  // Rock heights and near-wall waves remain owned by interact().
  let barrier = sampleRockField(origin).z;
  var clear = smoothstep(.40,1.7,barrier);
  if(inPier(origin)) {
    clear*=smoothstep(.35,1.34,length(pierRadial(origin)));
  }
  var height = w.disp.y;
  if(u_w.jet.x>.5) {
    let radius=distance(u_w.jetTrack[0].xy,origin);
    clear*=smoothstep(2.45,4.58,radius);
    height+=wakeWave(wakeCoords(origin),cell).x;
  }
  let energy = haze*field*solved*pitch*clear*pocket*converge;
  var head = min(1.53,A*energy*(1.10+.61*roll+.29*ramp));
  
  // The deck envelope extends beyond individual post contact radii.
  // Include the moving crown and its fade on every side of the pier.
  if(all(abs(origin-vec2f(16.,143.5))<vec2f(10.,26.))){
    let peakAt=origin+.81*head*dir;
    let pierT=clamp((peakAt.y-124.)/39.,0.,1.);
    let pierCentre=vec2f(12.+(2.+6.*pierT)*pierT,124.+39.*pierT);
    let offset=distance(peakAt,pierCentre);
    let shelter=1.-smoothstep(1.65,2.9,offset);
    let joist=1.40+1.28*min(1.,pierT/.9);
    let clearance=max(0.,joist-height-.06);
    head=mix(head,min(head,clearance/.71),shelter);
    // Each row of piles interrupts the coherent lip even between two
    // adjacent posts. Hand that volume to the displaced surface, pile
    // run-up and contact spray rather than forming a tiny isolated tube.
    head*=smoothstep(1.98,3.85,offset);
  }
  // The break develops as the crest shoals. A meeting short wave
  // pitches the tongue earlier. A spent lip plunges into the trough.
  let progress=smoothstep(.134,.305,rel+.101*sin(peel)+.038*sin(short)-.029*(1.-spur));
  var shear=0.;
  var impact=1.54;
  if(head>.015) {
    // Continuous wind shear per moving station. No short wavelengths
    // above the station Nyquist limit or per-vertex temporal jitter.
    shear=2.*vnoise(vec2f(1.56*x+wave*3.7,.38*p.y+.65*u_w.camPosTime.w))-1.;
    let run=1.12*(1.+.076*shear);
    // The advanced outer rim projects up to 1.008 times the landing
    // distance. Bound that excursion before testing the whole segment.
    let arc=dir*(run*1.84*head);
    let middle=origin+.5*arc;
    if(inPier(middle)){
      let r=pierRadial(middle);
      let extent=length(arc)*.5;
      let gap=length(r-dir*clamp(dot(r,dir),-extent,extent));
      head*=smoothstep(.27,.85,gap);
    }
    if (u_w.jet.x>.5) {
      let toHull=u_w.jetTrack[0].xy-origin;
      let wetGap=length(toHull-dir*clamp(dot(toHull,dir),0.,length(arc)));
      head*=smoothstep(1.75,2.55,wetGap);
    }
    if (barrier<5. && head>.04) {
      // A rock can be clear at the root but block the falling tongue.
      let rimGap=sampleRockField(origin+arc).z;
      head*=smoothstep(.12,.72,min(rimGap,sampleRockField(middle).z));
    }
    // Predict the water under the falling nose, then correct for the
    // horizontal orbit of that receiving wave. Both probes share the
    // parent surface's spectrum and current shore displacement.
    if(head>.04 && progress>0.) {
      let foot=origin+dir*(run*1.54*head);
      let d0=waterDisplacement(foot-.36*w.disp.xz,lod);
      let t0=fallTime((height-d0.y)/head);
      let nose=origin+dir*(run*t0*head);
      let d1=waterDisplacement(nose-d0.xz,lod);
      let t1=fallTime((height-d1.y)/head);
      impact=mix(impact,t1,smoothstep(.04,.27,head));
    }
  }
  let flight=mix(.66+.085*roll,impact,progress);
  let whiten=clamp(surface.breaking0*.69+.26*progress+.14*spur+.31*meeting,0.,1.);
  curlWrite[slot] = CurlStation(vec4f(origin.x,height,origin.y,head),
    vec4f(dir,flight,whiten),vec4f(p,shear,progress));
}

struct CurlVertex {
  @builtin(position) clip: vec4f,
  @location(0) pt: vec3f,
  @location(1) normal: vec3f,
  @location(2) shape: vec4f,
  @location(3) warp: vec2f,
};

@vertex
fn vs_curl(@builtin(vertex_index) vi:u32,@builtin(instance_index) wave:u32)->CurlVertex {
  let row=vi%22u;
  let column=vi/22u;
  let idx=wave*384u+column;
  let s=curlRead[idx];
  // Entirely collapsed cells have zero area. Clip these cells early.
  // Keep interpolants on either side of an active cell so no
  // attribute or gradient changes where the tongue tapers to nothing.
  if(s.crest.w==0.) {
    let left=idx-min(1u,column);
    let right=idx+min(1u,383u-column);
    if(curlRead[left].crest.w==0. && curlRead[right].crest.w==0.) {
      return CurlVertex(vec4f(2.,2.,2.,1.),s.crest.xyz,vec3f(0.,1.,0.),vec4f(0.),vec2f(0.));
    }
  }
  let signY=select(1.,-1.,row>10u);
  let u=f32(row%11u)/10.;
  let a=s.crest.w;
  let dir=s.travel.xy;
  let load=s.travel.w;
  let period=s.travel.z;
  let damage=s.material.w;
  let p=s.material.xy;
  // Ballistic flight in metres. The advancing crest carries the
  // sheet at celerity, gravity accelerates it down the front.
  let shear=s.material.z;
  let reach=1.12*period*(1.+.076*shear);
  let fall=1.58*period*period;
  // Begin at the measured displaced crest, not a guessed distance
  // behind it. Both faces are embedded at the same horizontal point.
  // Fast orbital flow carries the shoulder forward. The surge eases
  // away before impact, preserving both horizontal endpoints.
  let throwK=curlThrow(s,signY);
  let x=reach*u*(1.+throwK*(1.-u));
  let lift=1.85*period;
  let centre=-.113 + lift*u-fall*u*u;
  let radius=.158*(1.-u*u)*(.82+.31*load);
  // Seat the tongue inside the moving crest even where the polar
  // triangles interpolate between fast, steep wave displacements.
  // Scale this overlap by the head so spent stations still collapse.
  let m=min(1.,3.*u);
  let seat=.31*(1.-m*m*(3.-2.*m));
  let y=centre+signY*radius-seat;
  let proj=s.crest.xz+dir*(a*x);
  let h=s.crest.y+a*(y+.096*shear*u*(2.-u))-.054;
  let world=vec3f(proj.x,h,proj.y);
  // Keep the sign of dx as the lip rolls under. A slope clamped to
  // positive dx would turn the underside into a vertical planar face.
  let dx=reach*(1.+throwK*(1.-2.*u));
  let dy=lift-2.*fall*u-signY*.316*u*(.82+.31*load)+5.58*m*(1.-m)+.192*shear*(1.-u);
  let baseN=normalize(vec3f(-dir.x*dy,dx,-dir.y*dy)+vec3f(0.,1e-6,0.));
  let before=curlRead[idx-min(1u,column)];
  let after=curlRead[idx+min(1u,383u-column)];
  let transverse=curlSidePoint(after,u,signY,seat)-curlSidePoint(before,u,signY,seat);
  let across=cross(transverse,vec3f(dir.x*dx,dy,dir.y*dx));
  let crossN=across*inverseSqrt(max(.0001,dot(across,across)));
  let trust=smoothstep(.18,.65,dot(baseN,crossN))*smoothstep(.015,.14,min(before.crest.w,after.crest.w));
  let n=signY*normalize(mix(baseN,crossN,.72*trust));
  // The front accelerates as it falls. Give that part of the sheet
  // more texture length so the bubbles don't stretch into vertical bars.
  let t=u*period;
  let along=t-.59;
  let runout=(1.51*t+.58*along*along*along)*(.49+.51*a);
  let uv=vec2f(p.x+.077*p.y-.07*shear+.16*runout,.18*p.y+runout-.43*u_w.camPosTime.w);
  return CurlVertex(u_w.viewProj*vec4f(world,1.),world,n,vec4f(u,a,load,damage),uv);
}

@fragment
fn fs_curl(i:CurlVertex)->@location(0) vec4f {
  let u=i.shape.x;
  let patchSize=i.shape.y;
  let roll=i.shape.z;
  let phase=i.shape.w;
  let large=textureSample(foamPhoto,linRepSmp,i.warp*vec2f(.42,.46));
  let cells=textureSample(foamTex,linRepSmp,i.warp*vec2f(1.2,.91)+(large.ba-.5)*.24);
  // Fine cells follow the curved world surface. The projected velocity
  // over a steep face needn't match the launch-frame flow of larger foam.
  let film=vec2f(i.pt.x+.42*i.pt.y+.23*i.pt.z,.89*i.pt.y-.44*i.pt.z+.24*i.pt.x);
  let spray=textureSample(foamPhoto,linRepSmp,film*1.72+(cells.ba-.5)*.23+vec2f(.0,-.72*u_w.camPosTime.w));
  let ragged=.34*large.r+.24*large.g+.19*cells.r+.23*spray.r;
  // A torn tip transitions into an uneven line of re-entry. The physical
  // nose remains seated, while foam and impact spray take over gradually
  // along the last part of the descent instead of a straight cut edge.
  let plunge=smoothstep(.52,.91,phase);
  let seam=mix(.62,.52,plunge)+.27*ragged+.09*(spray.b-.5);
  let tear=smoothstep(seam,min(.99,seam+.245),u);
  let hide=smoothstep(.025,.155,patchSize)*(1.-tear);
  if(hide<.018) {discard;}
  let toEye=u_w.camPosTime.xyz-i.pt;
  let dist=max(length(toEye),.0001);
  let V=toEye/dist;
  let chop=.32*(cells.ba-.5)+.44*(spray.ba-.5)+.13*(large.ba-.5);
  let n=normalize(i.normal+vec3f(chop.x,0.,chop.y));
  let viewSide=smoothstep(-.28,.28,dot(V,n));
  let N=select(-n,n,dot(V,n)>=0.);
  let L=u_w.sunDirBias.xyz;
  let shade=sampleCombinedShadow(i.pt);
  let sun=u_w.sunColorFloatBias.xyz*shade;
  let sky=skyLod(vec3f(0.,1.,0.),u_w.absorptionSkyLod.w);
  let NoL=mix(max(0.,dot(-n,L)),max(0.,dot(n,L)),viewSide);
  let NoV=max(.001,dot(N,V));
  let back=pow(max(0.,dot(-V,L)),3.);
  let edge=smoothstep(.47,1.,u);
  // Air entrainment grows across the face. The still-connected root
  // transmits light between streaks of bubbles. Only the torn edge
  // approaches the opacity of fresh impact foam.
  let entrained=smoothstep(.07,.63,u+.26*(large.g-.5));
  let lace=smoothstep(.26,.74,ragged+.11*roll+.14*edge);
  let bubbles=(.22+.43*roll+.16*phase+.34*edge)*(.27+.84*entrained);
  // Capillary streaks roll over the crown before they fall with the
  // jet. A narrow broken line at grazing angles hides the smooth edge
  // where the sheet turns against the bright sky behind it.
  let crown=1.-smoothstep(.025,.22,abs(dot(V,n)));
  let white=clamp(bubbles*lace+.06*cells.g+.29*crown*entrained*lace,.025,.975);
  let F=.0204+.92*pow(1.-min(1.,NoV),5.);
  let R=reflect(-V,N);
  let hemi=sky+sun*(.14+.74*max(0.,L.y));
  let foamTint=u_w.foamTintCaustic.xyz;
  let ocean=u_w.scatterGlint.xyz;
  let scatter=mix(ocean,vec3f(dot(ocean,vec3f(.15,.66,.19))),.16);
  let thickness=(.09+.36*patchSize)*(1.-.63*edge)/max(.23,NoV);
  let transmit=exp(-u_w.absorptionSkyLod.xyz*thickness);
  // Light entering the down-facing side travels through a thin sheet
  // before being redirected by fine entrained air. The lip is a window
  // into the swell until the bubble cover closes over the falling rim.
  let rimLight = clamp(-dot(N,L)+.27,0.,1.);
  let forward = (rimLight+.49*back)*(1.-white);
  let subsurface = scatter*vec3f(.96,1.39,1.04)*hemi*(1.38+.58*roll+1.01*back)
                 + sun*transmit*vec3f(.018,.138,.103)*forward;
  let viewW=mix(.72,1.,viewSide);
  let aerial=skyLod(R,.64+2.24*white);
  var reflection=mix(scatter*hemi,aerial,smoothstep(-.16,.13,R.y));
  if(u_w.underFlags.w>.5 && R.y>-.1) {
    let ray=i.pt-vec3f(u_w.camPosTime.x,-u_w.camPosTime.y,u_w.camPosTime.z)+R*4.;
    let mirror=u_w.reflMatrix*vec4f(ray,0.);
    let uv=mirror.xy/max(.01,mirror.w);
    let d=abs(uv-.5);
    let usable=1.-smoothstep(.39,.50,max(d.x,d.y));
    if(usable>.001 && mirror.w>.01) {
      let terrain=textureSampleLevel(reflTex,linClampSmp,uv,1.22+2.7*white);
      reflection=mix(reflection,terrain.rgb,usable*terrain.a);
    }
  }
  let lobe=pow(max(0.,dot(R,L)),mix(260.,59.,white));
  let sheen=reflection*F+sun*lobe*(1.8+2.*back);
  let base = subsurface*transmit*(1.-F)+sheen;
  let albedo=mix(foamTint,vec3f(.935,.954,.965),.74*white);
  let billow=albedo*(sky*.86+sun*(.18+.76*NoL+.33*back))*(.55+.49*cells.g+.39*spray.g);
  var colour=mix(base,billow,white)*viewW;
  let fog=marineMist(dist,u_w.opticsParams.w);
  colour=mix(colour,marineLight(-V,L,u_w.sunColorFloatBias.xyz,sky),fog);
  // The underlying displaced surface contributes transmitted light.
  // Keep its original wet/dry classification in the HDR alpha channel.
  // A transmitted ray bends into water. The unbent camera ray can miss
  // the sea entirely at the silhouette, and would reveal dry beach or
  // sky through the wave. Reject those receivers and retain the
  // Beer-filtered in-scattering above. Wet receivers still transmit.
  let res=u_w.resolutionNearFar;
  let raw=sampleSceneDepthRZ(i.clip.xy/res.xy,vec2i(res.xy));
  let depth=linearDepthRZ(raw,res.z,res.w);
  let hitY=u_w.camPosTime.y-V.y*depth/max(.05,dot(-V,u_w.camFwdSide.xyz));
  let submerged=select(0.,1.-smoothstep(-.68,-.09,hitY),raw>1e-6);
  let scattered=1.-exp(-thickness*(2.67+3.5*white+1.04*roll-1.75*edge));
  // Merge the wet root into the parent crest without unmasking sand.
  let wetOpacity=min(.985,.23+.76*scattered+.16*F)*mix(.08,1.,smoothstep(.07,.37,u));
  let opacity=hide*mix(1.,wetOpacity,submerged);
  return vec4f(colour,opacity);
}

