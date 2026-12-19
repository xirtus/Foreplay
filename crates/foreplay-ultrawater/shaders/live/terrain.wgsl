// Generated from Ultra Water (MIT, (c) 2026 Humpalumps) src/scene/terrain.js TERRAIN_WGSL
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


const HELMET_FIRST = 33945u;
fn riderPose(m: mat4x4f) -> mat4x4f {
  let pivot = vec3f(0.0, 1.249, 0.043);
  // Partial compensation only, up to about seven degrees on either axis.
  let tilt = clamp(vec2f(m[0].y, m[2].y) * vec2f(0.25, 0.36), vec2f(-0.12), vec2f(0.12));
  let right = normalize(vec3f(1.0, -tilt.x, 0.0));
  let up = normalize(vec3f(tilt.x, 1.0, tilt.y));
  let rotation = mat3x3f(right, up, cross(right, up));
  return m * mat4x4f(vec4f(right, 0.0), vec4f(up, 0.0), vec4f(rotation[2], 0.0),
                     vec4f(pivot - rotation * pivot, 1.0));
}


struct CamOverride {
  viewProj: mat4x4f,
  viewMat: mat4x4f,
  eyeFlags: vec4f, // xyz = eye, w = useOverride (>0.5 for planar reflection)
};

struct DrawConfig {
  mode: u32,       // 0 terrain, 1 rock, 2 prop, 3 plant, 4 reef, 5 pier, 6 jet ski, 7 shingle, 8 cliff
  baseInst: u32,
  roughness: f32,
  metallic: f32,
};

// Group 0: Shared world uniforms, textures & rock shelter data.
@group(0) @binding(0) var<uniform> u_w: WaterShared;
@group(0) @binding(1) var<uniform> u_cam: CamOverride;
@group(0) @binding(2) var linRepSmp: sampler;
@group(0) @binding(3) var linClampSmp: sampler;
@group(0) @binding(4) var cmpSmp: sampler_comparison;
@group(0) @binding(5) var shoreTex: texture_2d<f32>;
@group(0) @binding(6) var travelTex: texture_2d<f32>;
@group(0) @binding(7) var surfTex: texture_2d<f32>;
@group(0) @binding(8) var causticsNearTex: texture_2d<f32>;
@group(0) @binding(9) var causticsDeepTex: texture_2d<f32>;
@group(0) @binding(10) var skyCube: texture_cube<f32>;
@group(0) @binding(11) var sunShadowTex: texture_depth_2d;
@group(0) @binding(12) var floatShadowTex: texture_depth_2d;
@group(0) @binding(13) var rockIdxTex: texture_2d<i32>;
@group(0) @binding(14) var<storage, read> rockData: array<vec4f>;
@group(0) @binding(15) var skyIrrCube: texture_cube<f32>;
@group(0) @binding(16) var skyPrefCube: texture_cube<f32>;
@group(0) @binding(18) var sandTex: texture_2d_array<f32>;
@group(0) @binding(19) var rockField: texture_2d_array<f32>;
@group(0) @binding(20) var strataTex: texture_2d<f32>;
// The river uses this binding for its gravel. On the coast it carries
// the completed planar reflection for the thin film on exposed sand.
@group(0) @binding(21) var bedDetail: texture_2d<f32>;

// Group 1: Per-draw config + instance model matrices
@group(1) @binding(0) var<uniform> u_draw: DrawConfig;
@group(1) @binding(1) var<storage, read> models: array<mat4x4f>;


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


fn waveCaustic(entryXZ: vec2f, depth: f32, lod: f32) -> f32 {
  let uv = entryXZ * (1.0 / CAUSTIC_L);
  var v = 0.0;
  if (depth < 4.0) {
    v = textureSampleLevel(causticsNearTex, linRepSmp, uv, max(lod, 0.0)).r;
  }
  if (depth > 1.5) {
    let deepLod = max(lod - 1.0, 0.0) + log2(max(depth / 10.0, 1.0));
    let d = textureSampleLevel(causticsDeepTex, linRepSmp, uv, deepLod).rg;
    if (depth < 4.0) {
      v = mix(v, d.r, (depth - 1.5) / 2.5);
    } else {
      v = mix(d.r, d.g, clamp((depth - 4.0) / 6.0, 0.0, 1.0));
    }
  }
  return mix(1.0, v, clamp(depth / 1.5, 0.0, 1.0));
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


@group(0) @binding(17) var coveHistory: texture_2d_array<f32>;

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



fn closeContact(p: vec2f, px: f32) -> f32 {
  if (px >= .042 || p.x < -38. || p.x >= 7. || p.y < 127.45 || p.y > 135.80) { return 0.; }
  let middle = 131.16 + 2.91 * smoothstep(-29., -12., p.x) - 4.83 * smoothstep(-13., -3., p.x);
  let dz = p.y - middle;
  if (abs(dz) >= 1.72) { return 0.; }
  let grid = vec2f((p.x + 38.) / 2.25, 1. + dz / 1.72);
  let tile = min(39u,u32(grid.x) + 20u * u32(grid.y));
  let uv = (fract(grid) * 254. + 1.) / 256.;
  let ao = textureSampleLevel(rockField, linClampSmp, uv, 6 + i32(tile >> 2u), 0.);
  return ao[tile & 3u] * (1. - smoothstep(.014,.042,px)) * (1. - smoothstep(1.52,1.72,abs(dz)));
}
fn pebbleAO(p: vec2f, px: f32) -> f32 {
  let lagoon = p.y >= 138.25;
  let strip = select(vec4f(-37, 126.25, 26, 12), vec4f(-35, 138.25, 18.5, 26), lagoon);
  // At walking distance the sand contact extends a little beyond the
  // shaded shoulder. Follow the sun without moving the submerged bars.
  let offset = select(0.016, 0.0, lagoon) * u_w.sunDirBias.xz;
  let q = (p + offset - strip.xy) / strip.zw;
  if (all(q >= vec2f(0.0)) && q.x < 2.0 && q.y < 1.0) {
    let footprint = px / select(0.08, 0.17, lagoon);
    if (footprint >= 2.6) { return 1.0; }
    // One shared texel on both sides of the seam keeps linear filtering
    // continuous while reading a single channel in a single texture tap.
    let uv = vec2f((1.0 + fract(q.x) * 254.0) / 256.0, q.y);
    let mask = textureSampleLevel(rockField, linClampSmp, uv, 4, 0.0);
    let shade = select(mask.rg, mask.ba, lagoon);
    let fade = 1.0 - smoothstep(0.6, 2.6, footprint);
    let occlusion = select(shade.x, shade.y, q.x >= 1.0);
    // Keep the shadow dense against the foot of the stone. Let the outer
    // part of the filtered kernel disappear into the surrounding sand.
    let contact = occlusion * (0.73 + 0.48 * smoothstep(0.035, 0.43, occlusion));
    let footShade = closeContact(p + .005 * u_w.sunDirBias.xz, px);
    return 1.0 - max(footShade, select(contact, occlusion, lagoon) * fade);
  }
  let reef = p.y > 200.0;
  let centre = select(vec2f(18, 165), vec2f(0, 243), reef);
  // Underwater illumination enters obliquely. Shift the centre of the soft
  // contact slightly away from the sun, by less than half a texel.
  let uv = (p + 0.022 * u_w.sunDirBias.xz - centre) / 12.0 + 0.5;
  if (any(uv <= vec2f(0.0)) || any(uv >= vec2f(1.0))) { return 1.0; }
  return 1.0 - textureSampleLevel(rockField, linClampSmp, uv, select(2, 3, reef), 0.0).a;
}


fn rootShade(bits: vec4u, sub: vec2u) -> f32 {
  let lane = sub.x/3u + 2u*(sub.y/3u);
  let bit = sub.x%3u + 3u*(sub.y%3u);
  return f32((bits[lane] >> bit) & 1u);
}
fn groveAO(p: vec2f, bank: bool) -> f32 {
  let strip = select(vec4f(-50.8, 112, 25.4, 19), vec4f(-19, 4, 38, 19), bank);
  let q = (p - strip.xy) / strip.zw;
  let along = select(q, q.yx, bank);
  if (any(along < vec2f(0.0)) || any(along >= vec2f(4.0, 1.0))) { return 1.0; }
  let origin = vec2f(1.0, select(1.0, 129.0, bank));
  let uv = (origin + fract(q) * vec2f(254.0, 126.0)) / 256.0;
  let layer = u32(along.x);
  if(bank) { return 1.0 - textureSampleLevel(rockField,linClampSmp,uv,5,0.)[layer]; }
  let pixel = uv*256.-.5;
  let ij = vec2i(pixel);
  let packed = bitcast<vec4u>(vec4f(
    textureLoad(rockField,ij,5,0)[layer],
    textureLoad(rockField,ij+vec2i(1,0),5,0)[layer],
    textureLoad(rockField,ij+vec2i(0,1),5,0)[layer],
    textureLoad(rockField,ij+vec2i(1,1),5,0)[layer]));
  let ao = (vec4f(packed >> vec4u(23u))-115.)*(1./32.);
  let uvf = fract(pixel);
  let broad = 1.-mix(mix(ao.x,ao.y,uvf.x),mix(ao.z,ao.w,uvf.x),uvf.y);
  let bits = (packed >> vec4u(13u)) & vec4u(511u);
  if (all(bits==vec4u(0u))) { return broad; }
  let sub = vec2u(uvf*3.+1.);
  let f = fract(uvf*3.);
  let a = mix(rootShade(bits,sub),rootShade(bits,sub+vec2u(1,0)),f.x);
  let b = mix(rootShade(bits,sub+vec2u(0,1)),rootShade(bits,sub+vec2u(1,1)),f.x);
  return broad*(1.-.63*mix(a,b,f.y));
}


struct TerIn {
  @location(0) pos: vec3f,
  @location(1) norm: vec3f,
  @location(2) col: vec3f,
};

// The large ground and reef draws use constant material IDs. The remaining
// small draws share the same pipeline and choose their material by uniform.
override SURFACE: u32 = 255u;
// Only the main coastal rock, sand and vegetation draws use this shortcut.
// Keep the original uniform tests for all inland and mirrored cameras.
override COAST_MAIN: bool = false;
override COAST_MIRROR: bool = false;
override COAST_BED: bool = false;
fn surfaceMode() -> u32 {
  if (SURFACE != 255u) { return SURFACE; }
  return u_draw.mode;
}

struct TerOut {
  @builtin(position) clip: vec4f,
  @location(0) wPos: vec3f,
  @location(1) wNrm: vec3f,
  @location(2) vCol: vec3f,
  @location(3) jetLocal: vec3f,
  // A sliver of rope, a pebble or a leaflet may cover just one MSAA sample.
  // At the pixel centre its paint can extrapolate far outside the triangle.
  @location(4) @interpolate(perspective, centroid) paint: vec3f,
  @location(5) @interpolate(flat) groveMask: vec2f,
};

@vertex
fn vs_terrain(v: TerIn, @builtin(instance_index) ii: u32, @builtin(vertex_index) vi: u32) -> TerOut {
  var wp = v.pos;
  var wn = v.norm;
  var col = v.col;
  var materialPoint = v.pos;
  var groveMask=vec2f(0.,1.);
  if (surfaceMode() == 4u) {
    // Negative red marks flexible seagrass. Keep its base rooted in the sand.
    if (col.r < 0.0) {
      col.r = -col.r;
      let flow = 1.85 * u_w.camPosTime.w + dot(wp.xz, vec2f(1.25, 0.7)) + wp.y;
      wp.x += 0.056 * sin(flow);
      wp.z += 0.022 * cos(0.77 * flow);
    }
  } else if (surfaceMode() != 0u && surfaceMode() != 5u && surfaceMode() < 7u) {
    var m = models[u_draw.baseInst + select(ii,ii&0xfffffu,surfaceMode()==3u)];
    if (surfaceMode()==3u && (ii>>20u)!=0u) {
      let band=ii>>20u;
      let d=distance(u_w.camPosTime.xyz,m[3].xyz);
      let lo=select(14.,22.,(band&8u)!=0u);
      let inner=smoothstep(lo,lo+13.,d);
      let outer=smoothstep(104.,150.,d);
      let kind=band&3u;
      if(kind==1u){groveMask=vec2f(inner,1.);}
      if(kind==2u){
        let start=select(0.,outer,(band&16u)!=0u);
        let end=select(1.,inner,(band&4u)!=0u);
        groveMask=select(vec2f(start,end),vec2f(smoothstep(67.,91.,d),end),(band&32u)!=0u);
      }
      if(kind==3u){groveMask=vec2f(0.,outer);}
    }
    if (surfaceMode() == 6u && vi >= HELMET_FIRST) { m = riderPose(m); }
    wp = (m * vec4f(v.pos, 1.0)).xyz;
    if (surfaceMode() == 1u || surfaceMode() == 3u) {
      // Rotation times nonuniform scale. Apply the inverse transpose so
      // highlights follow tilted rocks and stretched trunks and fronds.
      let scale2 = vec3f(dot(m[0].xyz, m[0].xyz), dot(m[1].xyz, m[1].xyz), dot(m[2].xyz, m[2].xyz));
      wn = normalize((m * vec4f(v.norm / scale2, 0.0)).xyz);
    } else {
      wn = normalize((m * vec4f(v.norm, 0.0)).xyz);
    }
    if (surfaceMode() == 3u) {
      let phase = dot(m[3].xz, vec2f(0.27, 0.41));
      let gust = sin(1.58 * u_w.camPosTime.w + phase) + 0.32 * sin(3.4 * u_w.camPosTime.w + phase + v.pos.x);
      if(ii!=0u){wp.x += gust * clamp(v.pos.y * 0.013, 0.0, 0.2);}
      let warmth = fract(phase * 5.37) - 0.5;
      materialPoint.x += .86 * warmth;
      materialPoint.y += (.19 * v.pos.y + 1.07) * warmth;
      if (v.col.b < 0.) {
        // A whole number of wraps plus a per-tree origin keeps the seam
        // continuous. V follows real growth height rather than model XZ.
        let pitch = mix(.98,1.14,fract(phase*1.776));
        
        let hardwood = v.col.r<0.;
        let u = select(v.col.r,-1.-v.col.r,hardwood)+warmth;
        let lengthV = v.col.g*pitch+fract(phase*2.739);
        materialPoint = select(vec3f(u,lengthV,-16.+.0625*v.pos.y),
          vec3f(u,lengthV*1.27,-32.+.0625*v.pos.y),hardwood);
        col = (vec3f(.243,.189,.147)+warmth*vec3f(.035,.006,-.014)) * (-v.col.b);
      }
      if (v.col.r < 0. && v.col.b >= 0.) {
        let leafBits = u32(v.col.b);
        let red = floor(v.col.g*.25);
        let dye = f32(leafBits >> 20u) * (1./15.);
        materialPoint = vec3f(-1.-v.col.r, v.col.g-4.*red-2., -7.-dye-.11*warmth);
        col = vec3f(red, f32(leafBits & 1023u), f32((leafBits >> 10u) & 1023u))*(1./1536.);
      }

      if(v.col.g<0. && v.col.b>=0. && v.col.r>=0.){
        materialPoint = vec3f(v.col.r,v.col.g+2.,41.);
        materialPoint.y *= 1.09+.14*warmth+.09*materialPoint.y*(v.col.b-.81);
        let vigor = smoothstep(.41,1.42,v.col.b);
        col = mix(vec3f(.022,.080,.032),vec3f(.048,.132,.031),vigor)*v.col.b;
      }
      let tint = select(vec3f(0.0), vec3f(0.48, 0.12, -0.29), col.g > col.r);
      col *= (0.78 + 0.43 * fract(phase)) * (vec3f(1.0) + warmth * tint);
    }
    if (surfaceMode() == 1u && !COAST_MIRROR && !COAST_MAIN) {
      // Keep the baked cavity and the local height on the boulder. The
      // elevated river cannot use sea level as its only tide mark.
      col.g = v.pos.y;
      col.b = fract(dot(m[3].xz, vec2f(.139, .317)));
    } else if (surfaceMode() == 1u) {
      // Interpolate broad mineral bands on the actual rock triangles.
      // Preserve the baked ridge and cavity signal in red. Small cracks,
      // pores and salt crusts still use filtered world-space detail.
      col = vec3f(col.r, tn3(wp * .9), tn3(wp * 3.7 + 7.));
    }
  }
  var vp = u_w.viewProj;
  if (surfaceMode() == 0u && COAST_MAIN && !COAST_MIRROR && (COAST_MAIN || u_cam.eyeFlags.w < 0.5) &&
      u_w.shoreWave.x > 0.0 && v.col.g > 0.5) {
    // The offshore phase and amplitude envelopes vary over tens of metres.
    // Interpolate those two slow terms across the sand triangles in the
    // spare colour channels. Keep travel time and crests per fragment.
    let sunRay = refract(-u_w.sunDirBias.xyz, vec3f(0.0, 1.0, 0.0), 1.0 / 1.33);
    let entry = wp.xz + sunRay.xz / min(sunRay.y, -0.05) * max(-wp.y, 0.0);
    col = vec3f(col.r, shoreNoisePhase(entry), shoreGroup(entry));
  }
  if ((COAST_MIRROR || (!COAST_MAIN && u_cam.eyeFlags.w > 0.5))) { vp = u_cam.viewProj; }
  return TerOut(vp * vec4f(wp, 1.0), wp, wn, col, select(vec3f(0.0), materialPoint, surfaceMode() == 6u || surfaceMode() == 3u), col,groveMask);
}

struct PlantTissue { pigment: vec3f, bark: bool, uv: vec2f, roughness: f32 }

fn barkNormal(world: vec3f, n: vec3f, p: vec3f, plant: PlantTissue) -> vec4f {
  let stemDX = dpdx(plant.uv);
  let stemDY = dpdy(plant.uv);
  let tx = dpdx(world);
  let ty = dpdy(world);
  if (!plant.bark) {
    let px = max(dot(stemDX,stemDX),dot(stemDY,stemDY));
    if (p.z>39.) {
      if (px>.21) { return vec4f(n,1.); }
      let leaf = sprayLeaf(p.xy);
      let tangent = cross(ty,n);
      let axis = cross(n,tx);
      let across = tangent*stemDX.y+axis*stemDY.y;
      let scale = sign(dot(tx,tangent))*inverseSqrt(max(1.e-18,dot(across,across)));
      let curl = (.51-.34*leaf.w)*clamp(leaf.y*5.,-1.,1.)+.29*leaf.w-.14;
      let bend = curl*scale*(1.-smoothstep(.002,.21,px));
      return vec4f(normalize(n+across*bend),1.);
    }
    if(px>.00065) { return vec4f(n,1.); }
    let ribAt = abs(p.y);
    let ridge = sign(p.y) * smoothstep(.0,.016,ribAt)*(1.-smoothstep(.017,.077,ribAt));
    let phase = (p.x-.114*ribAt+.041*ribAt*ribAt)*(23.+11.*clamp(-7.-p.z,0.,1.));
    let vein = fract(phase)-.5;
    let flank = vein*(1.-smoothstep(.03,.26,abs(vein)));
    let across = cross(ty,n);
    let along = cross(n,tx);
    let u = across*stemDX.x+along*stemDY.x;
    let v = across*stemDX.y+along*stemDY.y;
    let scale = sign(dot(tx,across))*inverseSqrt(max(1.e-18,max(dot(u,u),dot(v,v))));
    let tilt = u*flank*.92 + v*(ridge*.135-.22*flank*sign(p.y));
    return vec4f(normalize(n+tilt*scale*(1.-smoothstep(.000013,.00065,px))),1.);
  }
  let barkLayer = select(17,15,p.z < -28.);
  let geom = textureSampleGrad(sandTex,linRepSmp,plant.uv,barkLayer,stemDX,stemDY);
  var xy = 2.*geom.rg-1.;
  var cavity = geom.b;
  // Resolve the narrow fibre splits at inspection distance. Keep the U
  // multiplier integral so both sides of the longitudinal seam agree.
  let footprint = max(dot(stemDX,stemDX),dot(stemDY,stemDY));
  if (footprint < .000013) {
    let weight = 1.-smoothstep(.000001,.000013,footprint);
    let freq = vec2f(6.,4.13);
    let micro = textureSampleGrad(sandTex,linRepSmp,plant.uv*freq + vec2f(.17,p.z),barkLayer,
                                  stemDX*freq,stemDY*freq);
    xy += (.59*weight)*(2.*micro.rg-1.);
    // Alpha is local height with the broad illumination removed. Colour
    // the individual splinters even on the unlit side of the trunk.
    let splits = 1.83*(micro.a-.489)-.38*(1.-micro.b);
    cavity *= 1.+weight*clamp(splits,-.44,.33);
  }
  let a = cross(ty,n);
  let b = cross(n,tx);
  let tu = a*stemDX.x + b*stemDY.x;
  let tv = a*stemDX.y + b*stemDY.y;
  let scale = sign(dot(tx,a))*inverseSqrt(max(1.e-18,max(dot(tu,tu),dot(tv,tv))));
  let tilt = (tu*xy.x + tv*xy.y)*scale;
  let normal = normalize(n+tilt*(.94*inverseSqrt(1.+1.4*dot(tilt,tilt))));
  return vec4f(normal,cavity);
}


fn sprayLeaf(uv:vec2f) -> vec4f {
  let radius = abs(uv.y);
  let side = select(-1.,1.,uv.y>0.);
  let station = (uv.x-.18*radius+.036*radius*radius)*6.7-.45+.16*side;
  let node = floor(station+.5);
  let dye = fract(node*(.618+.173*side)+.314*side);
  let taper = node-2.27;
  let reach = clamp(.726+.286*dye-.037*taper*taper,.29,.99);
  let t = radius/reach;
  // A curved midrib carries each tip a little to either side. Keep the
  // broadest part of the blade inside its station to avoid straight cuts.
  let arc = (dye-.5)*t*(.43*t-.12);
  return vec4f(t,station-node+arc,node,dye);
}

fn sprayCoverage(uv:vec2f, footprint:vec2f) -> f32 {
  let leaf = sprayLeaf(uv);
  let edge = .018+min(.29,3.35*footprint.x+.65*footprint.y);
  let t = leaf.x;
  let shoulder = (.41+.054*leaf.w)+(leaf.w-.5)*.39*(saturate(t)-.5);
  let halfWidth = shoulder*4.*t*(1.-t);
  let opening = select(-1.,halfWidth-abs(leaf.y),leaf.z>=0. && leaf.z<6.);
  let stem = .033-.021*uv.x-abs(uv.y);
  let end = (uv.x-.794)*4.855;
  let terminal = .87*end*(1.-end)-abs(uv.y);
  let margin = max(opening,2.1*max(stem,terminal));
  let alpha = smoothstep(-edge,edge,margin);
  // As the individual blades shrink below a pixel, conserve their
  // approximate projected coverage without the periodic sparkle.
  let unresolved = smoothstep(.065,.202,footprint.x+.19*footprint.y);
  let envelope = .94-1.6*(uv.x-.49)*(uv.x-.49);
  return mix(alpha,.66*(1.-smoothstep(envelope-.23,envelope+.11,abs(uv.y))),unresolved);
}
fn plantTissue(p: vec3f, c: vec3f) -> PlantTissue {
  let bark = p.z < -15.;
  let hardwood = p.z < -28.;
  let t = (p.y + 0.5) / 11.5;
  let across = p.x + 0.73 * p.z - t * (4.69 - 2.58 * t);
  let mapped = p.z < -6.8 && p.z > -8.2;
  let sideLeaf = clamp(p.y,-1.11,1.11);
  let bladeT = clamp(p.x,0.,1.);
  let leafSeed = clamp(-7.-p.z,0.,1.);
  let acrossLeaf = abs(sideLeaf);
  let sampleUV = vec2f(.13 + .71*bladeT - .092*acrossLeaf + .11*leafSeed,
                       .496 + (.365+.047*leafSeed)*sideLeaf);
  let crownLeaf = p.z>39.;
  let terminalT = (p.x-.794)*4.855;
  let terminal = .87*terminalT*(1.-terminalT)>abs(p.y);
  let leaflet = select(sprayLeaf(p.xy),vec4f(terminalT,p.y*2.15,6.,.41),terminal);
  let sprayUV = vec2f(.13+.73*leaflet.x+.06*leaflet.w,.496+.76*leaflet.y);
  let bladeWidth = min(.54,6.7*fwidth(p.x)+1.2*fwidth(p.y));
  let blade = select(select(p.xz + p.y * vec2f(.67,-.82),sampleUV/vec2f(.43,1.2),mapped),sprayUV/vec2f(.43,1.2),crownLeaf);
  let coarse = select(blade * 0.27, vec2f(p.y, across) * vec2f(0.31, 0.56), bark);
  let fine = select(blade * 0.97, vec2f(across, p.y) * vec2f(0.76, 0.26), bark);
  let a = textureSample(strataTex, linRepSmp, select(coarse,p.xy*vec2f(1.,.43),hardwood));
  let leafGrain = vec2f(bladeT*4.81 - .33*acrossLeaf,sideLeaf*.97+leafSeed);
  let b = textureSample(strataTex, linRepSmp, select(select(fine,leafGrain,mapped),p.xy*vec2f(3.,.77),hardwood) + 0.025 * a.r);
  let grain = clamp(0.36 + 0.91 * a.a + 0.47 * b.a - 0.26 * a.g, 0.36, 1.58);
  let mottling = 0.68 + 0.42 * a.r + 0.28 * b.b;
  let fade = smoothstep(0.43, 0.75, a.r + 0.15 * b.a);
  let wood = c * grain * mix(vec3f(0.88, 0.79, 0.73), vec3f(1.18, 1.24, 1.28), fade);
  
  let trunk = mix(vec3f(0.0683, 0.03612, 0.02314), vec3f(0.48424, 0.37603, 0.27363), smoothstep(.23,.81,a.a)) * grain;
  let bladeHue = mix(vec3f(0.0391, 0.08763, 0.00118), vec3f(0.08122, 0.15583, 0.00825), fade);
  let chlorophyll = mix(bladeHue, vec3f(0.31668, 0.37464, 0.03552), .33 * smoothstep(.56,.75,b.a));
  let tissue = mix(c, chlorophyll, .17 * smoothstep(.0,.067,c.g - c.r));

  let grainWarp = vec2f(.052*(a.r-.5)+.009*(b.b-.5),.031*(a.b-.5));
  let plantUV = select(vec2f(blade.x*.43,blade.y*1.2),select(p.xy,p.xy+grainWarp,hardwood),bark);
  let plate = textureSample(sandTex,linRepSmp,plantUV,select(select(18,16,bark),14,hardwood));
  
  let height = 16.*(p.z+select(16.,32.,hardwood));
  let rootDamp = 1.-smoothstep(-.07,.33,height);
  let stemTone = clamp(c / vec3f(.243,.189,.147),vec3f(.14),vec3f(1.29));
  let streak=smoothstep(.44,.77,.70*a.r+.46*b.b-.15*a.g);
  let foot=1.-smoothstep(.14,1.78,height+.44*a.r);
  let encrusted=foot*smoothstep(.43,.73,b.g+.21*a.r)*smoothstep(.22,.57,plate.g);
  let cambium=mix(vec3f(.88,.85,.86),vec3f(1.14,1.08,1.01),streak);
  let tannin = mix(vec3f(.47,.34,.22),vec3f(.82,.79,.71),smoothstep(.26,.74,a.r+.38*b.b));
  let sapwood = linearPlate(plate.rgb);
  let hardwoodGrain = mix(sapwood,vec3f(.181,.157,.13),.29)*tannin;
  let stem = select(sapwood,hardwoodGrain,hardwood) * stemTone * cambium
           * (1.-rootDamp*vec3f(.52,.46,.49))
           * mix(vec3f(1.),vec3f(.63,.78,.42),encrusted);
  let leafPhoto = linearPlate(plate.rgb);
  var leafHue = mix(tissue, leafPhoto * vec3f(.91,1.13,1.80), .33 * smoothstep(-.01,.046,c.g-c.r));
  // Contour the veins along the blade. Suppress the finer line work as
  // the ribs approach a pixel wide, including grazing and mirror views.
  let veinPhase = (bladeT-.114*acrossLeaf+.041*acrossLeaf*acrossLeaf)*(23.+11.*leafSeed);
  let veinFilter = 1.-smoothstep(.15,.55,fwidth(veinPhase));
  let ribWidth = min(.16,fwidth(sideLeaf));
  if(crownLeaf) {
    let fold = abs(leaflet.y);
    let along = saturate(leaflet.x);
    let rib = (1.-smoothstep(.007,.032-.015*along+.5*bladeWidth,fold))*(1.-smoothstep(.039,.22,bladeWidth));
    let secondary = (along-fold*(.36+.17*leaflet.w-.28*fold))*(8.+5.*leaflet.w);
    let arc = abs(fract(secondary)-.5);
    let veins = (1.-smoothstep(.009,.083+bladeWidth,arc))*(1.-smoothstep(.036,.108,bladeWidth));
    let spots = smoothstep(.36,.69,b.b+.31*a.g-.23*a.r);
    let gold = leaflet.w*.36+.29*along+.32*spots;
    let hue = mix(vec3f(.49,.88,1.14),vec3f(1.84,1.23,.62),gold);
    let grainLight = .73+.41*smoothstep(.04,.26,leafPhoto.g)+.36*(a.r+b.b-.85);
    let roll = 1.+.21*clamp(leaflet.y*9.,-1.,1.)-.48*fold;
    let pigment = hue*grainLight*roll*(.82+.26*leaflet.w+.25*along);
    let sunlit = c*(pigment + vec3f(1.42,.61,.23)*(1.13*rib+.29*veins));
    let axis = 1.-smoothstep(.006,.026+.17*bladeWidth,abs(p.y));
    return PlantTissue(mix(sunlit,c*vec3f(1.98,1.,.51),axis),false,plantUV,.53);
  }
  if(mapped) {
    let margin = smoothstep(.67,1.07,acrossLeaf);
    let rib = 1.-smoothstep(.008, .057+ribWidth,acrossLeaf);
    let vein = max(0., 1. - 8.*abs(fract(veinPhase)-.5)) * veinFilter;
    let wear = smoothstep(.43,.73,b.r+.19*a.r) * margin;
    let damage=smoothstep(.66,.85,b.a+.29*b.g+.15*leafSeed)
      *smoothstep(.60,1.,margin+.31*bladeT+.21*leafSeed);
    let flecks = smoothstep(.68,.83,b.a+.19*a.g) * (.37+.63*leafSeed);
    let fibres = mix(vec3f(1.), vec3f(.56,.62,.66) + leafPhoto*vec3f(3.9,2.45,2.7), .67);
    leafHue = c * fibres * (vec3f(1.,.98,.88) + vec3f(.45,.13,-.12)*rib);
    leafHue *= vec3f(1.) + (vein-.1)*vec3f(.31,.165,.065) + wear*vec3f(.53,-.09,-.19)
      + flecks*vec3f(.29,-.32,-.35) + (b.r-.49)*.35;
    // Windburn progresses inward from the margins of the blade.
    let healthy=leafHue*vec3f(.91,.945,.99);
    let dry=dot(leafHue,vec3f(.32,.73,.09))*vec3f(1.43,.79,.26);
    leafHue=mix(healthy,dry,damage);
  }
  return PlantTissue(select(leafHue * mottling, stem, bark), bark, plantUV, plate.a);
}


fn tn(p: vec2f) -> f32 { return vnoise(p); }

fn th3(pIn: vec3f) -> f32 {
  var p = fract(pIn * 0.1031);
  p += dot(p, p.zyx + 31.32);
  return fract((p.x + p.y) * p.z);
}

fn tn3(p: vec3f) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(
      mix(th3(i), th3(i + vec3f(1.0, 0.0, 0.0)), u.x),
      mix(th3(i + vec3f(0.0, 1.0, 0.0)), th3(i + vec3f(1.0, 1.0, 0.0)), u.x),
      u.y
    ),
    mix(
      mix(th3(i + vec3f(0.0, 0.0, 1.0)), th3(i + vec3f(1.0, 0.0, 1.0)), u.x),
      mix(th3(i + vec3f(0.0, 1.0, 1.0)), th3(i + vec3f(1.0, 1.0, 1.0)), u.x),
      u.y
    ),
    u.z
  );
}

// Resolve the existing basalt joints up close. Farther away a single
// pixel can span several times the width of a crack. Filter the repeated
// line in phase space before it can break up into isolated dark dots.
fn basaltJoint(stratum: f32, width: f32, invDepth: f32, strength: f32, base: f32) -> f32 {
  let split = 1.0 - smoothstep(0.012, 0.095 + width, abs(sin(stratum * 6.2)));
  let sharp = max(base, split * strength);
  if (invDepth >= 0.025 || width <= 0.02) { return sharp; }

  // The zero-footprint line covers 3.408% of a half-wave. The symmetric
  // smoothstep kernel integrates to its radius. Fold at the nearest joint
  // and approach the mean once an entire period fits in the footprint.
  let cycles = 6.2 / PI;
  let span = width * cycles;
  let radius = min(0.5, span);
  let offset = abs(fract(stratum * cycles + 0.5) - 0.5);
  let kernel = (1.0 - smoothstep(0.0, radius, offset)) / radius;
  let coverage = 0.03408 * mix(kernel, 1.0, smoothstep(0.5, 1.0, span));
  let filtered = base + coverage * max(strength - base, 0.0);
  let weight = (1.0 - smoothstep(0.0125, 0.025, invDepth)) * smoothstep(0.02, 0.065, width);
  return mix(sharp, filtered, weight);
}

// Triplanar relief follows ledges around corners without UV seams. Filtering
// is driven by the screen footprint on each face of the projection.

fn coveLight(p: vec2f, fw: vec2f) -> f32 {
  let uv = (p - vec2f(-44.,103.)) / vec2f(74.,64.);
  let dist = min(uv, 1. - uv);
  let fade = smoothstep(0.,.055,min(dist.x,dist.y));
  if(fade <= 0.) {return 1.;}
  let lod = min(4.,log2(max(1.,8.*max(fw.x,fw.y))));
  let open = textureSampleLevel(sandTex,linClampSmp,uv,21,lod).a;
  return mix(1.,open,.83*fade);
}

const CLIFF_BASE=mat3x3f(vec3f(.124,-.008,-.026),vec3f(.009,.133,.014),vec3f(.025,-.019,.123));
const CLIFF_BED=mat3x3f(vec3f(.067,-.004,.021),vec3f(.006,.072,.009),vec3f(-.021,-.01,.067));
const CLIFF_WASH=vec3f(.158,.12,.155);
const CLIFF_PORE=.633;
fn cliffFlow(p:vec3f)->vec3f{
  // Deflect fabric around the broader joints. The small derivative
  // relative to CLIFF_BASE prevents the projection folding back on itself.
  return .048*sin(.26*p.yzx+.19*p.zxy)+.017*sin(.48*p-.24*p.zxy);
}
fn cliffWeights(g:vec3f)->vec3f {
  // Both sides of a smooth edge must sample the same material. A face
  // derivative here can swap entire texture layers across a diagonal.
  // Keep the fourth-power falloff and cull grazing axes continuously.
  let sq=g*g;
  let weights=max(vec3f(0.),sq*sq-.002);
  return weights/max(1.e-6,dot(weights,vec3f(1.)));
}
// One sun texel covers 27 cm of the desktop coast. Comparing all four
// depths against a single value creates false ribs on a sloping wall.
// Reconstruct each tap on the common receiver plane. Interpolate the
// geometric normal so even the bias is continuous across smooth edges.
// Fine relief is independent of this coarse occlusion calculation.
fn cliffShadow(p:vec3f,n:vec3f)->f32 {
  let m=u_w.sunShadowMatrix;
  let sc=m*vec4f(p,1.);
  let uv=vec2f(.5+.5*sc.x,.5-.5*sc.y);
  let mobile=sampleFloatShadow(p);
  if(any(uv<=vec2f(0.))||any(uv>=vec2f(1.))||sc.z<=0.||sc.z>=1.){ return mobile; }
  let size=vec2f(textureDimensions(sunShadowTex));
  let local=(m*vec4f(n,0.)).xyz;
  let sx=vec3f(m[0].x,m[1].x,m[2].x);
  let sz=vec3f(m[0].z,m[1].z,m[2].z);
  // The matrix is orthographic, with equal horizontal and vertical
  // scales. In screen coordinates the vertical axis is inverted.
  let tilt=2.*dot(sz,sz)/max(1.e-16,dot(sx,sx)*max(abs(local.z),.000024));
  let slope=vec2f(-local.x,local.y)*(sign(local.z)*tilt)/size;
  let pt=uv*size-.5;
  let a=fract(pt);
  let bias=u_w.sunDirBias.w;
  let originZ=sc.z-1.2*bias-dot(slope,a);
  // Use explicit depth loads. The existing sky sampler is filtering,
  // which is incompatible with a non-comparison depth gather in WebGPU.
  let low=vec2i(floor(pt));
  let hi=vec2i(size)-1;
  let p0=clamp(low,vec2i(0),hi);
  let p1=clamp(low+1,vec2i(0),hi);
  let z=vec4f(textureLoad(sunShadowTex,vec2i(p0.x,p1.y),0),
              textureLoad(sunShadowTex,p1,0),
              textureLoad(sunShadowTex,vec2i(p1.x,p0.y),0),
              textureLoad(sunShadowTex,p0,0));
  // A narrow depth penumbra suppresses self-shadow flicker when the
  // receiver spans a gentle bend. Fully lit flat surfaces stay at 1.
  let fade=vec4f(max(1.e-8,.92*bias));
  let tapDepth=originZ+vec4f(slope.y,slope.x+slope.y,slope.x,0.);
  let lit=smoothstep(-fade,fade,z-tapDepth);
  return min(mobile,mix(mix(lit.w,lit.z,a.x),mix(lit.x,lit.y,a.x),a.y));
}
fn cliffWater(y:f32,slab:vec3f,shale:vec3f,mineral:vec3f)->f32 {
  let level=y+.51*(mineral.g-.36)+.43*(slab.g-shale.g);
  let tide=1.-smoothstep(.21,1.35,level);
  let weep=smoothstep(.18,.35,shale.r-slab.g+.17*mineral.g);
  return max(tide,.41*weep);
}
fn seaCliff(p:vec3f,g:vec3f,bend:vec3f,slab:vec3f,shale:vec3f,mineral:vec3f,
            detail:f32,wet:f32,deposit:f32,fracture:f32,exposure:f32)->vec3f {
  // Cross-cut the beds with broad channels draining from the upper
  // faces. The vertical joints interrupt the inclined cleavage, leaving
  // irregular islands of exposed core between the oxidised patches.
  let runoff=sin(.52*p.x-.071*p.y+.31*p.z+16.*bend.y+1.23*shale.g);
  let joint=dot(bend,vec3f(8.,-5.,11.));
  let dip=p.y-.06*p.x-.14*p.z+.65*joint;
  let seam=sin(.78*dip+.82*joint+1.24*shale.r);
  let shelter=1.-smoothstep(.28,.94,exposure);
  let hollow=1.-smoothstep(.17,.49,shale.g);
  let course=smoothstep(.23,.92,runoff+.5*hollow+.17*shelter);
  let worn=smoothstep(-.81,.85,joint+.23*seam-.48*course+1.69*(shale.r-.32)+.22*g.y);
  let oxide=smoothstep(.027,.156,shale.r-shale.b+.074*slab.r)*worn;
  let fresh=vec3f(.043,.05,.058);
  let bleached=vec3f(.202,.192,.179);
  let rind=mix(fresh,bleached,.09+.81*worn+.10*deposit);
  let ash=mix(rind,vec3f(.238,.151,.089),.67*oxide);
  let grain=clamp(.4+1.04*slab.g+.49*shale.r+.2*(detail-.5),.4,1.47);
  let damp=shelter*course;
  let colour=ash*grain*(.42+.58*fracture)*(1.-.37*damp);
  // Splash leaves a pale, broken salt line above the darker tide mark.
  let spray=1.-smoothstep(.21,1.21,abs(p.y-1.42+.62*(slab.r-.37)));
  let salt=.28*spray*smoothstep(.31,.61,shale.g+.17*deposit);
  let stone=mix(colour,vec3f(.269,.253,.217),salt)*(1.-.52*wet);
  // Only the pockets on upward shelves can retain a bed of wet soil.
  // The green plate describes individual fronds inside these colonies;
  // it is not a broad wetness mask on sunlit vertical stone.
  let shelf=smoothstep(.19,.69,g.y+.17*hollow+.31*damp);
  let spores=.53*mineral.g+1.21*(mineral.g-mineral.r)+.22*hollow+.22*course+.18*shelter+.13*wet;
  let growth=smoothstep(.32,.64,spores)*shelf*smoothstep(1.3,3.65,p.y);
  let moss=mix(vec3f(.018,.035,.011),vec3f(.093,.131,.032),smoothstep(.21,.6,mineral.g));
  return mix(stone,moss,.87*growth);
}

fn linearPlate(c: vec3f) -> vec3f {
  return c * (c * (c * .305306 + .6821711) + .0125229);
}
fn shotStone(point: vec3f, axis: vec3f, layer: i32, dx: vec3f, dy: vec3f) -> vec4f {
  let x = textureSampleGrad(sandTex,linRepSmp,point.zy,layer,dx.zy,dy.zy);
  let y = textureSampleGrad(sandTex,linRepSmp,point.xz,layer,dx.xz,dy.xz);
  let z = textureSampleGrad(sandTex,linRepSmp,point.xy,layer,dx.xy,dy.xy);
  return x * axis.x + y * axis.y + z * axis.z;
}
struct PhotoRelief { offset: vec3f, occlusion: f32 };
fn surfaceSlope(point: vec3f, axis: vec3f, layer: i32, dx: vec3f, dy: vec3f) -> PhotoRelief {
  let x = textureSampleGrad(sandTex,linRepSmp,point.zy,layer,dx.zy,dy.zy).rgb;
  let y = textureSampleGrad(sandTex,linRepSmp,point.xz,layer,dx.xz,dy.xz).rgb;
  let z = textureSampleGrad(sandTex,linRepSmp,point.xy,layer,dx.xy,dy.xy).rgb;
  let gx = vec3f(0.,x.g-.5,x.r-.5);
  let gy = vec3f(y.r-.5,0.,y.g-.5);
  let gz = vec3f(z.r-.5,z.g-.5,0.);
  return PhotoRelief(2. * (gx * axis.x + gy * axis.y + gz * axis.z), dot(vec3f(x.b,y.b,z.b),axis));
}

fn stoneDetail(p: vec3f, normal: vec3f) -> vec3f {
  let s = normal * normal;
  let w = s * s / max(dot(s, s), 0.0001);
  return textureSample(strataTex, linRepSmp, p.zy).rgb * w.x
       + textureSample(strataTex, linRepSmp, p.xz).rgb * w.y
       + textureSample(strataTex, linRepSmp, p.xy).rgb * w.z;
}

struct StonePlane {
  color: vec3f,
  slope: vec2f,
};

// Fit a plane through three samples centred on this point. Resolve both
// colour and slope in the same footprint, including on grazing faces.
// Differencing the blended height in screen space picked up changes in
// triplanar weights and stamped 2x2 stair steps into the sunlit edges.
fn filteredPlane(uv: vec2f, footprint: f32) -> StonePlane {
  let resolution = f32(textureDimensions(strataTex, 0).x);
  let radius = max(1.15 / resolution, 0.65 * footprint);
  let mip = max(0.25, log2(max(1.0, resolution * footprint)));
  let a = textureSampleLevel(strataTex, linRepSmp, uv + radius * vec2f(0.0, -1.0), mip).rgb;
  let b = textureSampleLevel(strataTex, linRepSmp, uv + radius * vec2f(0.8660254, 0.5), mip).rgb;
  let c = textureSampleLevel(strataTex, linRepSmp, uv + radius * vec2f(-0.8660254, 0.5), mip).rgb;
  let relief = vec2f(0.071, -0.009);
  let dx = dot(b.rg - c.rg, relief) * 0.57735027;
  let dy = dot(b.rg + c.rg - 2.0 * a.rg, relief) / 3.0;
  return StonePlane((a + b + c) / 3.0, vec2f(dx, dy) / radius);
}

fn stonePlane(uv: vec2f) -> StonePlane {
  return filteredPlane(uv, max(length(dpdx(uv)), length(dpdy(uv))));
}

fn bedLightAt(at: vec3f, depth: f32) -> f32 {
  let sun = sampleSunShadowOnly(at);
  let movable = sampleFloatShadow(at);
  let mixLight = smoothstep(.18,4.9,depth);
  return min(sun,mix(movable,1.,mixLight*.86));
}

fn materialNormal(p: vec3f, normal: vec3f, height: f32) -> vec3f {
  let dx = dpdx(p);
  let dy = dpdy(p);
  let u = cross(dy, normal);
  let v = cross(normal, dx);
  let det = dot(dx, u);
  let change = (dpdxFine(height) * u + dpdyFine(height) * v) * sign(det);
  // Limit extreme perturbations at silhouettes and tiny subpixel faces.
  return normalize(normal - change / max(max(abs(det), 1e-10), 1.18 * length(change)));
}

fn rockSwash(xz: vec2f, dir: vec2f, k: i32) -> vec2f {
  if (k < 0) { return vec2f(0.0); }
  let rk = rockData[u32(k)];
  let d = xz - rk.xy;
  let r = rk.z;
  let l = length(d);
  let along = dot(d, dir);
  let across = abs(dir.x * d.y - dir.y * d.x);
  let lee = smoothstep(r, 0.45 * r, across + 0.28 * along) * smoothstep(-0.3 * r, 0.4 * r, along);
  let face = smoothstep(-0.25, 0.55, -along / max(l, 1e-3)) * smoothstep(0.6 + 0.2 * r, 0.0, l - r);
  return vec2f(lee, face);
}

// Film thickness, aerated coverage and dampness on the exposed crag.
// Trace to the same mesh cut and reflected wave as the spray. This is a
// material response on solid stone, independent of the displacement grid.
fn rockRunoff(p: vec3f, crag: vec3f, grain: vec3f, cove: bool) -> vec3f {
  if (p.y < -0.85 || p.y > 2.6 || u_w.shoreWave.x <= 0.0) { return vec3f(0.0); }
  let incident = u_w.shoreParams.zw;
  let wall = sampleRockField(p.xz);
  let facing = smoothstep(-0.23, 0.58, -dot(wall.xy, incident));
  var face = facing * (1.0 - wall.w) * smoothstep(-3.0, -1.65, wall.z);
  if (cove) {
    // The smaller cove rocks also receive a thin wash along the flanks.
    // Stop before the crest of each rock and fade uncut, submerged shelves.
    face = (0.53 + 0.47 * facing) * (1.0 - 0.74 * wall.w)
         * smoothstep(-1.08, -0.33, wall.z) * (1.0 - smoothstep(0.12, 0.48, wall.z));
  }
  face *= smoothstep(-0.85, -0.22, p.y);
  if (face <= 0.0) { return vec3f(0.0); }
  let gap = 0.14;
  let e = p.xz + wall.xy * (gap - wall.z);
  let sh = shoreSample(e);
  let tr = travelSample(e);
  let amplitude = u_w.shoreWave.x * shoreGroup(e) * shoreExposure(shoreDir(sh, tr));
  let surf = surfSample(e);
  let head = min(amplitude, .272 * min(max(-sh.x, 0.0), surf) + 0.035);
  let omega = sqrt(9.81 * TWO_PI / u_w.shoreWave.y) * u_w.shoreWave.z;
  let k = omega * inverseSqrt(9.81 * clamp(-sh.x, 0.42, 14.0));
  let offset = shoreNoisePhase(e) - rockPhaseLag(e, sh.x);
  let t = u_w.camPosTime.w;
  let phase = omega * (tr.x + t) + offset - 2.0 * k * gap;
  let secondary = shortPhase(e, phase);
  let pulse = max(smoothstep(-0.38, 0.92, cos(phase)),
                  0.46 * smoothstep(-0.38, 0.92, cos(secondary)));
  // The draining tail peaks after the wall pressure. Its footprint
  // contracts into channels, leaving glossy dark stone above them.
  let drain = smoothstep(-0.57, 0.85, cos(phase - 1.49));
  let strength = pulse + 0.76 * drain * (1.0 - pulse);
  let across = dot(p.xz - u_w.rockParams.xy, vec2f(-incident.y, incident.x));
  let grooves = tn(vec2f(across * 1.77 + 0.36 * crag.r, p.y * 0.76));
  var reach = head * (0.58 + 2.93 * strength) * (0.42 + 0.58 * face);
  var supply = smoothstep(0.015, 0.2, head);
  var retained = 0.0;
  if (cove) {
    // Sample seaward of the mesh cut. The history tile is deliberately empty
    // inside stone. A damp patch on the beach cannot wet the entire cliff.
    let memory = coastalSample(e);
    let wave = head * (1.0 - 0.84 * wall.w) * (0.82 + 1.78 * facing) * strength;
    let shallow = smoothstep(-0.54, 0.025, sh.x);
    var wash = 0.0;
    if (shallow > 0.0) {
      // Match the thin wedge in interact(), including the sheltered side.
      let front = uprush(e, min(amplitude, 0.42 * surf + 0.02) * smoothstep(0.35, 0.8, length(sh.zw)), omega * t + offset);
      let sheet = front.x * swashLevel(front.y) * (1.0 - 0.87 * wall.w) - sh.x;
      wash = sh.x + clamp(sheet * 0.62, -0.22, 0.135);
      supply = mix(supply, smoothstep(-0.018, 0.075, sheet), shallow);
    }
    reach = mix(wave, wash + wave * 0.64, shallow);
    retained = memory.z * (1.0 - smoothstep(0.01, 0.29, p.y - max(sh.x, 0.0) - head * (0.67 + grooves)));
  }
  let top = min(2.31, reach * (0.53 + 0.82 * grooves) + select(0.32, 0.12, cove) * (grain.r - 0.5));
  // Let thin channels drain downhill. Using run-up height as a texture
  // coordinate projects the phase contours back onto the stone as stripes.
  let cut = dot(p.xz, incident);
  let rivulet = tn(vec2f(across * 10.4 + 1.47 * grooves + .57 * cut + 1.25 * crag.g,
                         p.y * 3.9 + 1.5 * cut + 1.8 * t + .66 * grain.r));
  let sheet = 1.0 - smoothstep(select(-0.26, -0.086, cove), 0.08, p.y - top);
  let coat = sheet * face * supply;
  let bubbles = 0.48 * rivulet + 0.24 * grain.b + 0.19 * grain.r + 0.09 * grooves;
  let foam = coat * smoothstep(0.45, 0.78, bubbles + 0.11 * pulse) * (0.26 + 0.51 * strength);
  let damp = face * max(retained, 1.0 - smoothstep(0.0, select(0.63, 0.26, cove), p.y - top - head * drain))
           * (1.0 - smoothstep(2.33, 2.6, p.y));
  return vec3f(0.05 * coat, foam, damp);
}

// Sheet thickness, breaking edge, retained moisture and rock contact.
fn evalSwash(xz: vec2f, hgt: f32, camXZ: vec2f) -> vec4f {
  if (!COAST_MIRROR && !COAST_MAIN) { return vec4f(0.0); }
  if (hgt < -0.3 || hgt >= 1.74 * u_w.shoreWave.x) { return vec4f(0.0); }
  let S = swashWithPhase(xz, shoreNoisePhase(xz) - rockPhaseLag(xz, hgt));
  let dim = vec2i(textureDimensions(rockIdxTex, 0));
  let uv = xz / u_w.shoreParams.x + 0.5;
  var rk = vec2f(0.0);
  let field = sampleRockField(xz);
  if (field.z < 63.0) {
    rk = vec2f(field.w, 0.0);
  } else if (all(uv >= vec2f(0.0)) && all(uv <= vec2f(1.0))) {
    let px = clamp(vec2i(uv * vec2f(dim)), vec2i(0), dim - vec2i(1));
    let ids = textureLoad(rockIdxTex, px, 0).xy;
    rk = max(rockSwash(xz, S.dir, ids.x), rockSwash(xz, S.dir, ids.y));
  }
  let R = S.R * (1.0 - 0.87 * rk.x);
  let up = 1.0 + 1.1 * rk.y;
  // Crevices at the foot of a boulder hold water between washes. Reuse
  // the mesh cut, fading vertically where the rock tapers away from it.
  let contact = (1.0 - smoothstep(-0.13, 0.27, field.z)) * smoothstep(-0.30, -0.11, hgt)
              * (1.0 - smoothstep(0.11, 0.38, hgt)) * smoothstep(0.0, 0.14, 1.74 * u_w.shoreWave.x - hgt);
  let supply = smoothstep(0.01, 0.055, R);
  if (supply <= 0.0) { return vec4f(0.0, 0.0, 0.0, contact); }
  let reach = R * up;
  if (hgt > reach) {
    let wick = 1.0 - smoothstep(0.0, max(.034,.19*reach), hgt - reach);
    return vec4f(0.0, 0.0, .31 * wick * supply, contact);
  }
  let s = S.s;
  var eta = R * swashLevel(s);
  eta *= mix(up, 1.0, smoothstep(0.25, 0.45, s));
  let th = eta - hgt;
  let aa = 0.005 + 5e-5 * distance(xz, camXZ);
  let sPass=1.-(1.-RUN_FRACTION)*swashCrossing(hgt/R);
  let dry=fract(s-sPass)*TWO_PI/max(S.w,1e-4);
  let advance=1.-smoothstep(.29,.53,s);
  let wetEdge=smoothstep(-aa,aa,th)*(1.-smoothstep(.006,.044+aa,th));
  let trail=(1.-smoothstep(.04,.68,dry))*(1.-smoothstep(-aa,aa,th))
           *smoothstep(.0,.046,reach-hgt);
  let edge=max(max(wetEdge*(.28+.72*advance),.53*trail),
               rk.y*smoothstep(0.,.02,th)*(1.-smoothstep(.22,.64,s)));
  // Blend the edge of the wetted footprint. With a hard cut at R even
  // a tiny change in wave group could flip a whole patch from wet to dry.
  let moisture = mix(exp(-dry / 5.0), 1.0, smoothstep(-aa, aa, th));
  let retained=mix(.31,moisture,smoothstep(.0,.033,reach-hgt));
  return vec4f(vec3f(max(th, 0.0), edge, retained) * supply, contact);
}

fn brdfEnvAB(rg: f32, nv: f32) -> vec2f {
  let r = rg * vec4f(-1.0, -0.0275, -0.572, 0.022) + vec4f(1.0, 0.0425, 1.04, -0.04);
  let a = min(r.x * r.x, exp2(-9.28 * nv)) * r.x + r.y;
  return vec2f(-1.04, 1.04) * a + r.zw;
}

// Close canyon walls, gravel bars and vegetation share a much smaller
// lighting path. There is no tidal history or ocean shoreline inland.

struct RidgeSkin {
  diffuse: vec3f,
  cover: f32,
  lip: f32
}

// Keep the dry-season line winding through the gullies. A shelf can hold
// topsoil and trees, but a sheer face only keeps lichen near a water seam.
fn ridgeSkin(p:vec3f, grade:f32, runoff:f32, n:vec3f, ribs:vec3f,
             plate:vec3f, detail:vec3f, ao:f32) -> RidgeSkin {
  let broken = max(ribs.g,.72*(1.-ao));
  let chute = smoothstep(.28,.84,runoff+.24*(ribs.g-.5)+.3*(.51-plate.g));
  let bed = dot(p,vec3f(.115,1.,-.078)) + 4.4*n.z + .79*plate.r;
  let split = fract(.074*bed + .21*ribs.r + .094*n.x);
  let line = 1.-smoothstep(.012,.078,abs(split-.52));
  let seam = line*smoothstep(.33,.71,plate.g+.24*ribs.b);
  let oxide = smoothstep(.41,.78,.62*plate.r+.37*ribs.r+.38*(n.z-.44)-.21*chute);
  let wash = smoothstep(.27,.84,.49*broken+.46*(1.-plate.g)+.52*chute);
  let rock = mix(vec3f(.069,.080,.084),vec3f(.336,.266,.198),oxide);
  let crust = linearPlate(plate)*mix(vec3f(1.27,1.19,1.13),vec3f(.69,.80,.86),wash);
  let grain = clamp(1.+1.62*(detail.g-.49)+.74*(ribs.r-.47),.52,1.44);
  let stone = mix(rock,crust,.59)*grain*(1.-.37*seam-.23*wash-.19*chute);

  let damp = .35*chute+.28*wash+.27*broken+.26*seam;
  let crown = .5*ribs.b+.28*plate.b+.65*detail.g-.38*detail.r;
  let debris = .32*(n.x-.5)+.22*(n.z-.5)+.47*(crown-.51);
  let soil = grade+.36*(n.y-.5)+debris+.18*runoff-.11*chute-.12*seam;
  let wood = smoothstep(.52,.71,soil)*(1.-smoothstep(78.,126.,p.y+14.*n.z));
  let moss = smoothstep(.27,.71,grade+.19*debris+.18*damp)
           * smoothstep(.47,.84,crown+.68*damp)*(.29+.51*damp);
  let cover = saturate(max(wood,moss));
  let sunlit = smoothstep(.21,.79,.42*n.x+.41*n.z+.34*crown-.36*runoff);
  let fern = mix(vec3f(.009,.039,.021),vec3f(.092,.145,.039),sunlit);
  let leaves = clamp(.79+2.11*(crown-.51)+.72*(n.y-.5),.28,1.57);
  let growth = fern*leaves*(1.-.47*seam-.17*broken);
  let cavity = clamp(.97+.74*(plate.g-.5)+.46*(ribs.b-.52)-.52*broken,.25,1.27);
  return RidgeSkin(mix(stone,growth,cover)*cavity,cover,seam);
}

// A high shoulder sees less salt aerosol than a beach at the same range.
// Apply this to the trees too so they stay in the same air as their roots.
fn ridgeDensity(h:f32) -> f32 {
  return u_w.opticsParams.w*(1.-.29*smoothstep(6.,36.,h))/(1.+.007*max(h,0.));
}
fn valleyLight(i: TerOut, Ng: vec3f, eye: vec3f, mirror: bool) -> vec4f {
  let p = i.wPos;
  let V = normalize(eye - p);
  let dist = distance(eye, p);
  let L = u_w.sunDirBias.xyz;
  let sun = u_w.sunColorFloatBias.xyz;
  let sky = textureSampleLevel(skyIrrCube, linClampSmp, Ng, 0.0).rgb;
  var N = Ng;
  var color = select(i.vCol, i.paint, surfaceMode() == 3u);
  var specular = 0.0;
  var ambient = 0.83;
  let leaf = surfaceMode() == 3u;
  if (leaf) {
    // Let warm light through the back of thin fronds.
    let plant = plantTissue(i.jetLocal, color);
    
    let bole = barkNormal(p,N,i.jetLocal,plant);
    N = bole.xyz;
    color = plant.pigment * vec3f(0.83,0.78,0.69)*bole.w;
    if (!plant.bark && dot(N, V) < 0.0) { N = -N; }
    ambient = 0.63 + 0.18 * smoothstep(1.0, 7.0, p.y);
  } else {
    let flat = smoothstep(0.51,0.94,Ng.y);
    let stream = select(0.0, i.vCol.b, surfaceMode() == 0u);
    let east = 54.*smoothstep(65.,125.,p.z);
    let bank = abs(p.x-east);
    let side = smoothstep(15.,25.,bank);
    let reach = max(smoothstep(117.,139.,-p.z),smoothstep(88.,117.,p.z));
    let flank = max(side,reach)*(1.-smoothstep(.12,.94,stream));
    let shore = smoothstep(76.,115.,p.z);
    var local = vec3f(.5);
    if(flank>0.) {
      local = vec3f(tn(p.xz*.08),tn(p.xz*.6),tn(p.xz*.013));
    }
    var jointPos = p;
    var wall = 0.0;
    var flute = 0.0;
    if (surfaceMode() == 0u || surfaceMode() == 8u) {
      // Bend the broad fracture network across both the canyon and its
      // projecting slabs. Keep the fine mineral grain in true metre space.
      wall = smoothstep(1.8,6.2,p.y) * (1.0 - flat) * (1.0 - stream);
      let fold = sin(vec2f(dot(p,vec3f(.253,.364,-.207)), dot(p,vec3f(.71,.057,.493))));
      jointPos += .47 * vec3f(.83 * fold.x, .61 * fold.y - .32 * fold.x, -.74 * fold.x);
      flute = fold.y + .29 * fold.x;
    }
    let base = stoneDetail(jointPos * vec3f(0.094, 0.14, 0.094), Ng);
    
    // The exposed grain and its normal map must use identical projections,
    // even on the narrow returns of a cleft. Never differentiate the weights.
    let stonePos = p * .279 + vec3f(.34,.18,.53);
    let stoneDx = dpdx(stonePos);
    let stoneDy = dpdy(stonePos);
    // The interpolated normal can turn well before the actual lip. Keep
    // its soft blend except when a projected footprint nearly collapses.
    let axis2 = Ng * Ng;
    let area = cross(stoneDx,stoneDy);
    let projected = area*area / max(1e-20,dot(area,area));
    let fades = smoothstep(vec3f(.0025),vec3f(.125),projected);
    let weights = axis2*axis2 * (fades+.001) + .036*projected*projected;
    var axes = weights / dot(weights,vec3f(1.));
    if(surfaceMode()==8u && p.z < -110.) {
      axes=mix(axes,projected,.84);
    }
    let face = shotStone(stonePos,axes,6,stoneDx,stoneDy);
    var pores = PhotoRelief(vec3f(0.),1.);
    if (!mirror) {
      pores = surfaceSlope(stonePos,axes,7,stoneDx,stoneDy);
    }
    // Extract the organic pattern from a different plate and frequency.
    // A second set of colonies can collect in humid near-vertical joints.
    
    let outer = flank>.21;
    let mineralPoint = p*.067+vec3f(.083*local.z,.048*local.x,-.058*local.z);
    let freq = select(3.67,.067/.279,outer);
    let samplePoint = select(stonePos*3.67,mineralPoint,outer);
    let colony = shotStone(samplePoint,axes,select(8,21,outer),stoneDx*freq,stoneDy*freq).rgb;
    let film = 1.-smoothstep(0.,.21,flank);
    let spores = mix(.31,smoothstep(.012,.173,colony.g-.5*(colony.r+colony.b)),film);
    let blotch = textureSample(strataTex, linRepSmp, vec2f(p.x + 0.6 * p.z, p.y + 0.15 * p.z) * 0.031);
    
    let cracks = max(base.g, .65 * (1.-smoothstep(.10,.30,face.g)));
    let mineral = linearPlate(face.rgb);
    let stain = smoothstep(.005,.099,face.r-face.b);
    let cavity = clamp(.70+.58*base.r-.48*cracks,.34,1.16)*pores.occlusion;
    let oxide = smoothstep(0.31,0.69,base.r * 0.58 + 0.3 * blotch.r + stain * 0.12);
    let stone = mix(mix(vec3f(0.08386, 0.05442, 0.03018), vec3f(0.09211, 0.08337, 0.07808), .45) * .71, vec3f(0.27761, 0.20702, 0.14025) * 1.21, oxide);
    
    let bench = smoothstep(-.27,.91,Ng.y);
    let ledges = .38*bench + .27*base.b + .18*blotch.b + .27*cracks;
    let deposit = mix(vec3f(1.,1.18,1.32),vec3f(1.62,1.32,1.07),oxide);
    let stratum = mix(stone, mineral * deposit, .76);
    let boulder = surfaceMode() == 1u;
    let waterline = select(p.y, i.vCol.g + .12 * (base.r - .5), boulder && p.z < .45 && p.y > 11.);
    let damp = 1.0 - smoothstep(1.0, 14.0, length(vec2f(max(abs(p.x) - 3.0,0.0), p.z)));
    let growth = smoothstep(.57,.88,ledges + .104*damp + .29*(spores-.29) + .19*(1.-pores.occlusion) + .26*(.37-face.g))
               * smoothstep(-0.1,1.2,p.y + base.r - 0.6) * (1.0 - smoothstep(24.0,48.0,p.y))
               * (1.0 - .96 * stream);
    
    let fresh = smoothstep(.22,.87,spores + .18*damp + .51*(.52-base.r));
    let moss = mix(vec3f(.061,.052,.022),vec3f(.036,.072,.017),fresh)
             * clamp(.054+1.68*mix(.45,colony.g,film)+.58*face.g,.29,1.47);
    color = mix(stratum, moss, growth) * cavity;
    if (surfaceMode() == 0u || surfaceMode() == 8u) {
      // Rain darkens long flutes, leaving warmer iron stains on the drier
      // shoulders. Break each trail at a different seam in the parent rock.
      let seep = smoothstep(.24,1.04,.57 * flute + .83 * (1.0 - blotch.r) + .24 * cracks);
      let rind = mix(vec3f(1.06,.96,.86), vec3f(.55,.69,.75), seep);
      color *= mix(vec3f(1.0), rind, wall * (1.0 - .78 * growth));
    }
    if (surfaceMode() == 8u) {
      // Exposed ledges bleach, while fractured undersides and the deep
      // vertical seams are sheltered. Keep the mesh's baked cavity tint.
      // Crag tint has symmetric red and blue offsets. Recover its original
      // green here so the attribute can carry sky visibility instead.
      let tint = vec3f(i.vCol.r, .5 * (i.vCol.r + i.vCol.b), i.vCol.b);
      color *= tint * mix(vec3f(0.79,0.85,0.86),vec3f(1.18,1.13,1.05),flat);
    }
    let wet = max(max(stream, damp * 0.76), 1.0 - smoothstep(0.04,0.82,waterline + 0.44 * (base.r-0.5)));
    if (boulder) {
      let stained = mix(vec3f(.052,.063,.061),vec3f(.24,.184,.129),.59 * oxide + .41 * i.vCol.b);
      let lichen = growth * smoothstep(.13,.76,waterline) * (.4 + .56 * blotch.g);
      color = mix(mix(stained,stratum,.75), moss, lichen) * cavity * (0.61 + .6 * i.vCol.r);
    }
    color *= 1.0 - 0.43 * wet;

    
    // Subpixel pits contribute to roughness as they recede. Reconstructing
    // their normals from a single screen derivative creates checkerboard
    // highlights, particularly on wet boulders seen across the gorge.
    let nearDetail = 1.0 - smoothstep(4.0, 32.0, dist);
    // Keep mineral speckle in the colour. Its high frequencies become
    // square glints when differentiated in 2x2 shading groups.
    
    if (!mirror) {
      // This is the fine grit between the larger, individually modelled stones.
      let uv = p.xz * 0.86 + 0.018 * blotch.rb;
      let dx = dpdx(uv); let dy = dpdy(uv);
      let bar = flat * max(stream * .76, 1.0 - smoothstep(-0.02,1.14,p.y + 0.54 * (base.r - 0.5)));
      if (!boulder && bar > 0.001) {
        let chips = textureSampleGrad(bedDetail,linRepSmp,uv,dx,dy);
        let gravel = mix(vec3f(0.157,0.144,0.117),vec3f(0.61,0.46,0.27),base.r) * (.61 + face.g);
        let grit = mix(vec3f(0.06445, 0.04466, 0.03149), vec3f(0.54139, 0.44507, 0.33376), smoothstep(.04,.85,chips.b)) * (.68 + .64 * blotch.r);
        color = mix(color, mix(gravel,grit,0.74 * chips.a) * (1.0 - wet * 0.34),bar);
        
        N = normalize(Ng + vec3f(chips.r-0.5,0.0,chips.g-0.5) * (bar * 0.62));
      }
      if (surfaceMode() == 0u) { color *= groveAO(p.xz, true); }
      let poreSlope = pores.offset - Ng * dot(Ng,pores.offset);
      N = normalize(N + poreSlope*(1.18-.31*growth)*(1.-.88*bar));
      let polish = saturate((.86-face.a)*3.+.76*wet);
      specular = (.016+.136*wet) * (.51+.65*polish) * (1.-.79*growth) * cavity * (0.59 + 0.41 * nearDetail)
               * pow(max(dot(N,normalize(V+L)),0.0),25.0 + 14.0 * nearDetail);
    }
    ambient = (.50 + .32*bench) * (.47 + .56*cavity);
    if(flank>0.) {
      let plate = mix(face.rgb,colony,smoothstep(.21,.74,flank));
      let skin = ridgeSkin(p,saturate(Ng.y),0.,local,base,plate,face.rgb,pores.occlusion);
      let sandLine = 1.7+1.45*local.z+.65*local.x+.46*(local.y-.5);
      let sand = mix(vec3f(.765,.656,.504),vec3f(.597,.444,.291),local.x);
      let toe = shore*smoothstep(.69,.94,Ng.y)*(1.-smoothstep(sandLine,sandLine+2.4,p.y));
      let dry = smoothstep(.4,4.2,p.y);
      let ground = mix(skin.diffuse,sand*mix(.54,1.,smoothstep(.02,.64,p.y)),toe);
      let fade = flank*max(toe,dry);
      color = mix(color,ground,fade);
      ambient = mix(ambient,.9,fade);
      specular *= 1.-.86*fade;
    }
    if(surfaceMode()==1u && p.z< -112.) {
      let height=mix(60.84,59.33,smoothstep(-121.6,-119.5,p.z));
      let film=1.-smoothstep(.09,.61,p.y-height+.20*(face.g-.5));
      color*=mix(vec3f(.77,.78,.78),vec3f(.26,.33,.33),film);
      specular+=film*.13*pow(max(0.,dot(N,normalize(V+L))),50.);
    }
    if (surfaceMode() == 0u || surfaceMode() == 8u) { ambient *= i.vCol.g; }
    if(surfaceMode()==8u && p.z < -110.) {
      let bore = i.vCol.r;
      let sprayFilm = 1.-smoothstep(.08,2.4,abs(p.y-mix(60.84,59.33,smoothstep(-121.6,-119.5,p.z)))+.27*blotch.b);
      let grow = smoothstep(.31,.62,.42*blotch.g+.28*base.g+.24*spores+.31*flat+.12*sprayFilm);
      let rind = mix(vec3f(.021,.047,.014),vec3f(.106,.159,.033),face.g);
      let wall = mix(linearPlate(face.rgb)*vec3f(1.16,1.07,.96),rind,grow*.85);
      color = wall * bore * (.52+.69*pores.occlusion)*(1.-.54*sprayFilm);
      specular *= bore*(1.+1.6*sprayFilm);
      let inside=(1.-smoothstep(-125.2,-122.,p.z))*(1.-smoothstep(1.7,3.,abs(p.x+2.1)));
      ambient=mix(ambient,.83,inside);
      color*=mix(vec3f(1.),vec3f(.56,.84,.95),inside);
      if(i.vCol.b>.5){
        color=select(vec3f(.076,.041,.022),rind*1.17,i.vCol.b>1.5)*bore;
        specular*=.24;
      }
    }
  }
  let below = max(-p.y,0.0);
  let rsun = refract(-L, vec3f(0.0,1.0,0.0), 0.75188);
  let entry = p.xz + rsun.xz / min(rsun.y,-0.05) * below;
  let fw = fwidth(entry);
  let shade = sampleSunShadowOnly(select(p + Ng * 0.04, vec3f(entry.x,0.05,entry.y),below > 0.04));
  let nl = dot(N,select(L,-rsun,below > 0.04));
  var diffuse = max(nl,select(0.0,0.095 - nl * 0.32,leaf));
  if (below > 0.03) {
    let focus = waveCaustic(entry, below, log2(max(1.0,max(fw.x,fw.y) * CAUSTIC_TEXELS_PER_M)));
    diffuse *= mix(1.0,focus,u_w.foamTintCaustic.w * smoothstep(0.05,0.6,below));
    color *= exp(-u_w.absorptionSkyLod.xyz * below / max(-rsun.y,0.2));
  }
  let shelter = select(1.-saturate(ambient),0.,leaf || below > .03);
  let indirect = mix(sky,dot(sky,vec3f(.213,.715,.072))*vec3f(1.33,1.05,.77),.61*shelter);
  let lit = color * indirect * ambient + (color * diffuse + specular) * sun * shade;
  let haze = marineLight(-V,L,sun,sky);
  return vec4f(mix(lit,haze,marineMist(dist,ridgeDensity(p.y))),1.0);
}

// The 12 m FFT tile already focuses light from short ripples. Project
// it through the longer shore swell as well. Backtrack a refracted ray
// at first order in slope. The two crest phases match shoreWavesFrag.
fn coastCaustic(entry: vec2f, depth: f32, lod: f32, envelope: vec2f) -> f32 {
  var sampleXZ = entry;
  if (depth < 12.0 && u_w.shoreWave.x > 0.0 && (COAST_MAIN || u_w.rockParams.w >= 0.0)) {
    let tr = travelSample(entry);
    var phase = envelope.x;
    var group = envelope.y;
    if (surfaceMode() != 0u) {
      phase = shoreNoisePhase(entry);
      group = shoreGroup(entry);
    }
    let omega = sqrt(9.81 * TWO_PI / u_w.shoreWave.y) * u_w.shoreWave.z;
    let t = (u_w.camPosTime.w + tr.x) * omega;
    let slope = dot(vec2f(1., .4353254), sin(vec2f(t + phase, shortPhase(entry,t+phase))));
    let a = min(.272 * depth, u_w.shoreWave.x * shoreExposure(tr.yz) * tr.w * group);
    let k = omega * inverseSqrt(9.81 * max(depth, 0.3));
    let fade = 1.0 - smoothstep(6.0, 12.0, depth);
    sampleXZ -= tr.yz * (0.25 * depth * fade * clamp(a * k * slope, -0.32, 0.32));
  }
  // The finite sun disc and unresolved capillary waves spread each
  // focus with distance. Preserve unit flux for uniform illumination.
  let spread = max(lod, log2(max(1.0, depth * .036 * CAUSTIC_TEXELS_PER_M)));
  let contrast = .83 / (1. + depth * u_w.underParams.x * 2.2);
  return mix(1.0, waveCaustic(sampleXZ, depth, spread), contrast);
}


const VISOR_CURVATURE: f32 = 8.32; // inverse bend radius in metres

struct JetFinish {
  base: vec3f,
  normal: vec3f,
  rough: f32,
  metal: f32,
  coat: f32,
  dielectric: f32,
  sheen: f32,
};

// Integrate a narrow seam over the pixel footprint. At a distance even
// the centre of a subpixel groove covers only a fraction of the sample.
fn seamCoverage(d: f32, radius: f32, halfPixel: f32) -> f32 {
  return max(0.0, min(halfPixel, d + radius) - max(-halfPixel, d - radius)) / (2.0 * halfPixel);
}

fn jetSkiFinish(i: TerOut, Ng: vec3f) -> JetFinish {
  let p = i.jetLocal;
  let fabric = i.paint.r < 0.0;
  var base = abs(i.paint);
  // These colour ranges remain disjoint after the visibility bake. In
  // particular, a deep orange panel in shadow must never turn into steel.
  let glass = base.b - base.g > 0.009 && base.r < 0.05;
  let steel = base.r > 0.10 && base.r < 0.33 && base.b > base.g && base.g > base.r;
  let paint = !fabric && !steel && base.r > 0.20;
  let cloth = fabric && !steel;

  // Keep creases and finish variation attached to the rigid assembly even
  // as it rolls. Both scales use the existing mip-filtered grain channel.
  let uv = vec2f(p.x + 0.61 * p.y, p.z - 0.83 * p.y);
  let detail = textureSample(sandTex, linRepSmp, uv * 0.67, 0);
  let grain = detail.b - 0.51;
  let damp = smoothstep(0.35, 0.66, detail.a);
  let folds = textureSample(sandTex, linRepSmp, uv * vec2f(0.12, 0.26), 0).b - 0.51;
  let knees = (1.0 - smoothstep(0.063, 0.123, abs(p.y - 0.54))) *
              (1.0 - smoothstep(0.046, 0.106, abs(p.z)));
  let elbow = (1.0 - smoothstep(0.044, 0.133, abs(p.y - 0.96))) *
              (1.0 - smoothstep(0.06, 0.17, abs(p.z - 0.07))) * smoothstep(0.19, 0.28, abs(p.x));
  let tension = max(knees, elbow);
  // Compression ribs on the outside of each knee. Warp the ridges at
  // the edges of the pad, and fade the pitch before it becomes subpixel.
  let patella = p.y + 1.3 * (abs(p.x) - 0.26) * (abs(p.x) - 0.26) - 0.19 * p.z;
  let rib = (0.5 + 0.5 * cos(TWO_PI * 27.0 * patella)) * knees *
            (1.0 - smoothstep(0.23, 0.53, fwidth(patella) * 27.0));
  // Broad ripstop reinforcement on the rescue vest and the denser knit
  // underneath. Fade each thread direction separately before Nyquist.
  // The base roughness carries the fibres too fine for the camera.
  let glove = smoothstep(0.318, 0.348, p.z);
  let boots = 1.0 - smoothstep(0.284, 0.312, p.y);
  let grip = max(glove, boots);
  let bib = smoothstep(0.88, 0.96, p.y) * (1.0 - smoothstep(0.18, 0.225, abs(p.x)));
  let panel = bib * smoothstep(0.13, 0.25, base.r - base.g);
  let yarn = vec2f(p.x + 0.53 * p.z + 0.18 * p.y, p.y - 0.21 * p.x - 0.46 * p.z) *
             select(vec2f(210.0, 260.0), vec2f(73.0, 81.0), base.r > 0.20);
  let threadWeight = 1.0 - smoothstep(vec2f(0.21), vec2f(0.49), fwidth(yarn));
  let weave = 0.5 * dot(cos(TWO_PI * yarn), threadWeight);
  // Two compressed channels across the foam inserts. Their pitch follows
  // the forward lean of the vest, interrupted by its webbing and zip.
  let channel = abs(p.y + 0.27 * p.z + 0.54 * p.x * p.x - 1.046) - 0.043;
  let quilt = panel * seamCoverage(channel, 0.003, max(0.0005, 0.55 * fwidth(channel)));
  let crease = (0.5 + 0.5 * cos(182.0 * (p.z + 0.61 * p.y))) * elbow *
               (1.0 - smoothstep(0.22, 0.48, 29.0 * fwidth(p.z + 0.61 * p.y)));
  
  let sleeve = smoothstep(.19,.28,abs(p.x))*(1.-grip) *
               smoothstep(.84,.93,p.y)*(1.-smoothstep(1.08,1.16,p.y));
  let foldCoord = 12.8*(p.z+.43*p.y-.62*abs(p.x))+.43*folds;
  let pleat = (.5+.5*cos(TWO_PI*foldCoord)) * sleeve *
              (1.-smoothstep(.18,.5,fwidth(foldCoord)));
  let tuck = pleat*pleat;
  let needles = panel*seamCoverage(abs(channel)-.006,.0011,max(.0005,.55*fwidth(channel)));
  let thread = 107.*(p.x-.52*p.z);
  let seam = needles*(.68+.32*cos(TWO_PI*thread)*(1.-smoothstep(.18,.48,fwidth(thread))));
  let clothHeight = .00064*seam-.0036*tuck + folds * (0.0028 + 0.004 * tension) + grain * 0.00067 + 0.0017 * rib
                  + 0.00019 * weave - 0.0015 * quilt - 0.0019 * crease;

  // Recessed seal around the service hatch. The spline runs up the two
  // painted shoulders, turns under the latch and closes across the bow.
  let dz = p.z - 0.72;
  let shoulder = abs(p.x) - (0.291 - dz * (0.045 + 0.22 * dz));
  let lip = max(p.z + 2.25 * p.x * p.x - 1.449, 0.65 + 1.15 * p.x * p.x - p.z);
  let arc = max(0.052 - abs(shoulder - lip), 0.0);
  let edge = max(shoulder, lip) + arc * arc / 0.208;
  let aa = max(0.0005, 0.55 * fwidth(edge));
  let deck = smoothstep(0.699, 0.729, p.y + 0.406 * dz);
  let seal = deck * seamCoverage(edge, 0.004, aa);
  
  let ridge = deck * seamCoverage(edge - 0.007, 0.002, aa);
  let inlay = deck*seamCoverage(edge+.016,.0034,aa);
  let salt = deck*seamCoverage(edge-.012,.005,aa)*smoothstep(-.15,.18,folds+grain);
  // Dark moulded twill on the intake ramps and the central deck pad.
  // Filter both directions to keep the weave stable as the ski banks.
  let tow = vec2f(p.x+.83*p.z,p.x-.83*p.z)*63.;
  let fibre = cos(TWO_PI*tow)*(1.-smoothstep(vec2f(.17),vec2f(.48),fwidth(tow)));
  let intake = deck*smoothstep(.72,.88,p.z)*(1.-smoothstep(1.31,1.43,p.z));

  // Moulded, non-slip decking. The channels follow the cross-bars instead
  // of the world horizon. A small welt surrounds the pillion's vinyl pad.
  let board = smoothstep(0.087, 0.116, p.y) * (1.0 - smoothstep(0.166, 0.19, p.y)) *
              (1.0 - smoothstep(0.03, 0.14, p.z)) * smoothstep(0.6, 0.9, Ng.y);
  let mat = vec2f(p.x + 0.62 * p.z, p.x - 0.62 * p.z) * 26.0;
  let lines = (0.5 + 0.5 * cos(TWO_PI * mat)) * (1.0 - smoothstep(vec2f(0.2), vec2f(0.5), fwidth(mat)));
  let valley = max(lines.x * lines.x, lines.y * lines.y);
  let tread = board * valley * valley;
  let pad = abs(p.x) + 1.64 * (p.z + 0.81) * (p.z + 0.81) - 0.123;
  let top = smoothstep(0.53, 0.59, p.y) * (1.0 - smoothstep(0.71, 0.73, p.y));
  let padAA = max(0.0005, 0.55 * fwidth(pad));
  let welt = top * seamCoverage(pad, 0.003, padAA);
  let stitch = top * seamCoverage(pad + 0.008, 0.0013, padAA);
  let vinyl = top * (1.0 - smoothstep(-0.005, 0.005, pad));
  let saddle = top * (1.0 - smoothstep(0.14, 0.22, p.z)) *
               (1.0 - smoothstep(0.20, 0.23, abs(p.x)));

  let wet = 1.0 - smoothstep(0.075, 0.41, min(i.wPos.y, p.y + 0.12) + 0.12 * folds);
  let pixel = fwidth(p.y);
  var relief = 0.0;
  var slope = 1.0;
  var rough = 0.50 - 0.21 * wet + 0.18 * grain;
  var coat = 0.54 * wet;
  var metal = 0.0;
  var dielectric = 0.04;
  var sheen = 0.0;
  if (glass) {
    // Tinted, mirrored film above a dark backing. Preserve the visor's
    // continuous tint and let the moving reflected sky provide its detail.
    if (p.y > 1.22) {
      // The visor bows in both directions. Its horizontal sweep comes
      // from the rings. Give the vertical section a 12 cm bend radius so
      // the brow catches sky and the lower rim reflects the sea.
      relief = p.y + 0.053 * (p.z - 0.10) - 1.342;
      slope = -VISOR_CURVATURE * relief;
    }
    let brow = smoothstep(1.363, 1.398, p.y + 0.044 * (p.z - 0.16));
    base = mix(base, vec3f(0.052, 0.127, 0.168), 0.58) * (1.0 - 0.52 * brow);
    
    let guard = smoothstep(1.21,1.27,p.y);
    let foot = smoothstep(1.304,1.323,p.y+.22*p.x*p.x);
    let tint = mix(vec3f(.008,.016,.019),vec3f(.048,.107,.128),guard*foot);
    base = mix(base,tint,.61) * (1.-.32*brow);
    metal = .69 + .17*guard;
    rough = 0.079 + min(0.11, 2.5 * pixel);
    coat = 0.0;
  } else if (steel) {
    base *= 1.56;
    metal = 0.94;
    rough = 0.24;
  } else if (cloth) {
    // The neoprene darkens where compressed. Raised, damp folds retain
    // a wide low-energy lobe instead of the narrow shine of the helmet.
    relief = (0.78 - 0.50 * grip) * clothHeight;
    base *= (0.95 + 0.51 * folds + 0.27 * grain + 0.12 * weave - 0.13 * damp) *
            (1.0 - 0.12 * tension - 0.24 * rib - 0.18 * crease - 0.46 * quilt);
    // Matte nylon and damp neoprene have a fibre sheen at grazing angles.
    // Coated fingers and boot soles pick up a tighter, neutral reflection.
    
    base = base * (1.-.31*tuck) + vec3f(.24,.125,.058)*seam;
    rough = mix(0.79 + 0.064 * panel - 0.07 * tension, 0.53, grip)
          + 0.13 * folds - 0.076 * damp + 0.043 * weave;
    dielectric = mix(0.015, 0.032, grip);
    sheen = (0.037 + 0.028 * panel) * (1.0 - grip) * (1.0 - 0.48 * damp);
    coat = 0.0;
  } else if (paint) {
    // Pigment under the clear finish. Retain the light ceramic stripes
    // while moving the broad hot orange panels away from tone-map clipping.
    let vermilion = smoothstep(0.11, 0.34, base.r - base.g);
    base *= mix(vec3f(0.69, 0.72, 0.74), vec3f(0.57, 0.53, 0.51), vermilion);
    
    let enamel = vermilion*inlay;
    base *= 1. + .18*folds + .33*ridge;
    base = mix(base,vec3f(.68,.62,.51),.74*enamel+.12*salt);
    base = mix(base, vec3f(0.009, 0.012, 0.014), 0.91 * seal);
    // A rounded bevel with a continuous slope at both ends. Widen its
    // profile on distant surfaces while preserving the depth of the seal.
    let radius = 0.008 + aa;
    let x = edge / radius;
    let profile = max(0.0, 1.0 - x * x);
    relief = edge;
    slope = 0.0056 * deck * x * profile * profile / radius;
    // Pearl graphics are satin under the same clear lacquer. A broken
    // film of spray makes only the damp orange shoulders mirror-smooth.
    let spray = damp * (1.0 - smoothstep(0.35, 0.92, p.y));
    rough = 0.305 - 0.066 * vermilion + 0.105 * folds + 0.076 * grain + 0.32 * seal - 0.067 * spray;
    coat = (0.62 + 0.19 * vermilion + 0.18 * spray) * (1.0 - 0.95 * seal);
    
    rough += .09*salt + .034*enamel;
    dielectric = 0.034;
  } else {
    relief = 0.00068 * grain - 0.00123 * tread - 0.00176 * welt;
    base *= (1.0 + 0.31 * folds + 0.22 * grain) * (1.0 - 0.49 * tread - 0.66 * welt + 0.21 * vinyl);
    
    base += vec3f(.067,.048,.038)*stitch;
    base *= 1.+intake*(.17+.45*fibre.x*fibre.y);
    rough = mix(rough,.29+.073*(fibre.x-fibre.y)+.09*folds,intake);
    rough = mix(rough, 0.65 + 0.18 * grain + 0.082 * tread, board);
    rough = mix(rough, 0.57 + 0.15 * grain - 0.066 * vinyl - 0.046 * damp, saddle);
    dielectric = mix(0.026, 0.036, wet);
    coat *= (1.0 - 0.84 * max(board, saddle));
  }
  // Differentiate the local coordinate, then apply the analytic slope
  // at *this* pixel. Differencing a curved height directly quantises the
  // visor and paint highlights into two-pixel steps while banking.
  let dx = dpdxFine(i.wPos);
  let u = cross(dpdyFine(i.wPos), Ng);
  let v = cross(Ng, dx);
  let det = dot(dx, u);
  let filmUV = vec2f(p.z-.48*p.x, p.y+.47*p.x+.08*p.z);
  let uvx = dpdxFine(filmUV);
  let uvy = dpdyFine(filmUV);
  let beadUV = filmUV*42.+vec2f(.36,-.27)*folds;
  let cell = floor(beadUV);
  var hsh = fract(vec3f(cell.xyx)*vec3f(.1031,.1030,.0973));
  hsh += dot(hsh, hsh.yzx+33.33);
  let rng = fract((hsh.xxy+hsh.yzz)*hsh.zyx);
  let offset = (fract(beadUV)-.5-(rng.xy-.5)*.62)*vec2f(1.,.83);
  let extent = .035 + .114*rng.z*rng.z;
  let footprint = max(length(uvx),length(uvy))*42.;
  let cap = 1.-smoothstep(.25,1.,dot(offset,offset)/(extent*extent));
  let beads = cap*(1.-smoothstep(.108,.39,footprint))*smoothstep(.16,.54,rng.z+.38*grain)*
              select(.0,1.,glass||paint||(!fabric&&p.y<.165));
  
  let orangePeel = select(.0,.038,paint)*(.81+.58*damp)*(1.-seal);
  let filmGrad = -.91*beads/extent*offset + orangePeel*(detail.rg-.5);
  let streak = smoothstep(-.066,.115,grain+.23*folds);
  if (cloth) {
    let soaked = (.14+.46*damp+.22*streak)*(.31+.69*max(wet,grip));
    rough -= .18*soaked;
    base *= 1.-.29*soaked;
    sheen *= 1.-.63*soaked;
  } else {
    let film = clamp(.11+.57*wet+.31*streak,0.,1.);
    base *= 1.-film*(.044+.081*streak);
    coat = mix(coat,1.,max(beads,.39*film*(1.-saddle)));
    rough = max(.075,rough-.075*film-.13*beads);
  }
  let ripples = dot(filmGrad,uvx)*u + dot(filmGrad,uvy)*v;
  let change = sign(det)*ripples + (dpdxFine(relief) * u + dpdyFine(relief) * v) * sign(det) * slope;
  let N = normalize(Ng - change / max(max(abs(det), 1e-10), 1.18 * length(change)));
  return JetFinish(base * (1.0 - 0.29 * wet), N, rough, metal, coat, dielectric, sheen);
}



fn grainSurface(p:vec2f,lod:vec2f) -> vec4f {
  let axes=mat2x2f(vec2f(.6,.8),vec2f(-.8,.6));
  let fine=textureSampleLevel(sandTex,linRepSmp,p*18.1+vec2f(.29,.63),22,lod.x);
  let grit=textureSampleLevel(sandTex,linRepSmp,axes*p*8.47,22,lod.y);
  // The tips of a few larger shell fragments rise through the smaller
  // grains. Smooth maximum, with its derivative blending the slopes.
  let bedHeight=.71*fine.a+.14*grit.a;
  let tipHeight=1.34*grit.a-.54;
  let tip=clamp(.5+(tipHeight-bedHeight)/.32,0.,1.);
  let height=mix(bedHeight,tipHeight,tip)+.16*tip*(1.-tip);
  let side=transpose(axes)*(grit.rg-.5);
  let slope=mix(3.35*(fine.rg-.5)+.31*side,2.93*side,tip);
  return vec4f(slope,mix(fine.b,grit.b,tip),height);
}

// First intersection from above the tallest tips. The undisturbed
// plane crosses the mean height, so leaning over the beach exposes
// new pits instead of sliding the whole material over its foundation.
fn grainHit(p:vec2f,span:vec2f,lod:vec2f) -> vec2f {
  // At grazing angles, keep steps near a texel (~0.11 mm) to avoid
  // jumping over narrow peaks as the camera moves along the strand.
  let stride=1./clamp(length(span)*9550.,6.,24.);
  // Both alpha samples are UNORM. The bed is at most .85 and the
  // tip at most .80, so their smooth maximum cannot exceed .868907.
  // Retain the last original step above that ceiling for interpolation.
  let first=i32(.125/stride);
  var previous=1.-f32(first)*stride;
  var last=previous-grainSurface(p+(previous-.45)*span,lod).a;
  for(var k=first+1;k<=24;k++){
    let z=max(0.,1.-f32(k)*stride);
    let point=p+(z-.45)*span;
    let gap=z-grainSurface(point,lod).a;
    if(gap<=0.){
      return point+span*((previous-z)*(-gap)/max(.00001,last-gap));
    }
    last=gap;
    previous=z;
  }
  return p-.45*span;
}

// March from the visible face towards the sun. This masks direct
// illumination only, leaving diffuse sky and the wet film independent.
fn grainShade(hit:vec2f,h:f32,span:vec2f,lod:vec2f) -> f32 {
  var blocker=0.;
  // The old fourth height was .88+.12*h, always above the smooth
  // maximum. No material can block the light beyond this point.
  for(var k=1;k<=3;k++){
    let z=(1.-h)*(.22*f32(k));
    blocker=max(blocker,grainSurface(hit+z*span,lod).a-(h+z));
  }
  return smoothstep(.024,.16,blocker);
}

// At standing distance quartz falls below a pixel. Trace the larger
// fragments and their surrounding compacted beds with a single
// correction, appropriate to the filtered slope at this distance.
fn gritSurface(p:vec2f,lod:vec2f) -> vec4f {
  let a=mat2x2f(vec2f(.6,.8),vec2f(-.8,.6));
  let b=mat2x2f(vec2f(.8,-.6),vec2f(.6,.8));
  let sand=textureSampleLevel(sandTex,linRepSmp,a*p*8.47,22,lod.x);
  let chip=textureSampleLevel(sandTex,linRepSmp,b*p*2.68,22,lod.y);
  let h=.56*sand.a+.44*chip.a;
  let side=3.56*transpose(a)*(sand.rg-.5)+1.75*transpose(b)*(chip.rg-.5);
  let value=.93*(sand.b-.454)+.56*(chip.b-.454);
  return vec4f(side,value,h);
}


struct SandCrossing {
  height: f32,         // perpendicular clearance in units of one cell
  gradient: vec3f,     // xz in cell axes, y along the triangle normal
  tint: f32,
  facet: f32,
}
struct SandDepth {
  @location(0) color: vec4f,
  @builtin(frag_depth) depth: f32,
}

// Aperiodic seeds are fixed to the beach. Separate the upper and lower
// words so each point of a grain, its shadow, and both eyes see one solid.
fn mineralSeed(id:vec2i)->vec4u {
  let k=bitcast<vec2u>(id);
  let seed=(k.x*0x9e3779b9u)^(k.y*0x63d83595u);
  var h=vec4u(seed)+vec4u(11u,103u,251u,677u);
  h=(h^(h>>vec4u(16u)))*0x7feb352du;
  h=(h^(h>>vec4u(15u)))*0x846ca68bu;
  return h^(h>>vec4u(16u));
}

// Endpoints of the ray are on the coarse triangle at y=0 and above
// all grains at y=.46. Each mineral is a rotated ellipsoid clipped by
// an inclined plane of cleavage. At most .66 radius + .23/.51 travel
// fits inside the .12 centre inset of the nine-cell neighbourhood.
fn intersectSand(base:vec2f, slope:vec2f, floorHeight:f32)->SandCrossing {
  let midpoint=base+.23*slope;
  // Conservative support of the entire ray segment in either axis.
  // Ignore rows and slots that cannot contain a centre even for the
  // roundest 0.66-radius grain. Include the 0.12 inset in each cell.
  // On sun rays the near hit is already known. Below this floor no
  // blocker can affect the shadow. Above the highest possible centre
  // the sphere shrinks monotonically, tightening the search further.
  let cap=max(0.,floorHeight-.055)*2.5;
  let radius=.66*sqrt(max(0.,1.-cap*cap));
  // The extreme horizontal radius and the highest point cannot occur
  // together. Project the largest ellipsoid onto each ray-normal axis
  // to trim the far side as well, including at oblique camera angles.
  let travel=abs(slope);
  let projection=sqrt(vec2f(.66*.66)+(.40*.40)*travel*travel);
  let ahead=min(radius+.46*travel,projection+.055*travel);
  let behind=radius-floorHeight*travel;
  let extent=.5*(ahead+behind)-.12;
  let shift=.5*sign(slope)*(ahead-behind);
  let floorY=floor(midpoint.y);
  let yy=(base.y-floorY)+shift.y;
  let slope2=dot(slope,slope);
  var best=SandCrossing(floorHeight,vec3f(0.,1.,0.),.5,0.);
  let lastRow=select(0,1,yy+extent.y>=1.);
  for(var j=select(0,-1,yy<=extent.y);j<=lastRow;j++){
    // Dislocate adjacent rows by an irrational fraction of the pitch.
    // Search each row about its own origin, including for the sun ray.
    let row=floorY+f32(j);
    let phase=fract(.381966*row);
    let slot=floor(midpoint.x-phase);
    let local=base-vec2f(slot+phase,row);
    let xx=local.x+shift.x;
    let lastSlot=select(0,1,xx+extent.x>=1.);
    for(var k=select(0,-1,xx<=extent.x);k<=lastSlot;k++){
      let key=mineralSeed(vec2i(i32(slot)+k,i32(row)));
      let d=vec4f(key>>vec4u(16u))*(1./65536.);
      let s=vec4f(key&vec4u(65535u))*(1./65536.);
      let delta=local-(vec2f(f32(k),0.)+.12+.76*d.xy);
      let major=.22+.44*d.z;
      let squash=.57+.43*d.w;
      let lift=.11+.29*s.z;
      let centre=.11*(s.w-.5);
      // Evaluate the same rotated ellipsoid as a rank-one quadratic.
      // Clear the common major-axis denominator. The remaining horizontal
      // correction is a single projection on the shorter axis.
      let axis=s.xy-vec2f(.50001);
      let axis2=dot(axis,axis);
      let sq=squash*squash;
      let extra=(1.-sq)/(sq*axis2);
      let onAxis=dot(delta,axis);
      let across=dot(slope,axis);
      let major2=major*major;
      let vertical=major2/(lift*lift);
      let a=slope2+extra*across*across+vertical;
      let b=dot(slope,delta)+extra*across*onAxis-vertical*centre;
      let radial=dot(delta,delta)+extra*onAxis*onAxis+vertical*centre*centre-major2;
      let disc=b*b-a*radial;
      if(disc<=0.) { continue; }
      let root=sqrt(disc);
      if(root<=b+best.height*a) { continue; }
      // Clip the near sphere intersection to the flat face. The lower
      // endpoint rejects a plane entirely beyond the back of the grain.
      let tilt=(.13+.31*s.x)*inverseSqrt(axis2);
      let plane=axis*tilt;
      let denom=1.+tilt*across;
      let intercept=centre+lift*(.54+.79*s.y)-tilt*onAxis;
      // The largest slope is 1/.51 and the steepest tilt .44. Thus
      // denom is positive and the clip can use one interval test.
      let near=(root-b)/a;
      let bevel=near*denom>intercept;
      let t=select(near,intercept/denom,bevel);
      if(t<=best.height || t*a<=-b-root){continue;}
      let sides=delta+t*slope+axis*(extra*(onAxis+t*across));
      let smoothSide=vec3f(sides.x,(t-centre)*vertical,sides.y);
      let facet=vec3f(plane.x,1.,plane.y);
      let tint=f32((key.x>>8u)&255u)*(1./255.);
      best=SandCrossing(t,select(smoothSide,facet,bevel),tint,select(0.,1.,bevel));
    }
  }
  return best;
}

// Project the displacement, avoiding a second subtraction of the large
// world origin. At a fragment, clip.w is already reciprocal clip W.
fn mineralZ(clip:vec4f, shift:vec3f)->f32 {
  let delta=u_w.viewProj*vec4f(shift,0.);
  return clamp((clip.z+delta.z*clip.w)/(1.+delta.w*clip.w),0.,1.);
}



fn crownSurface(i:TerOut) -> vec4f {
  let d=fwidth(i.jetLocal.xy);
  let uv=i.jetLocal.xy;
  let clump=i.jetLocal.z>39.;
  let pair=sprayLeaf(uv);
  let axis=1.-smoothstep(.01,.11,abs(pair.y));
  let detail=sprayCoverage(uv,d);
  // A wide central lobe reaches full coverage. Constant half coverage
  // would cancel the same MSAA samples on every overlapping branch.
  let t=uv.x-.47;
  let fill=1.-smoothstep(.42,.94,abs(uv.y)+1.14*t*t);
  let distant=smoothstep(.045,.174,d.x+.25*d.y);
  let alpha=select(1.,mix(detail,fill,distant),clump);
  let L=u_w.sunDirBias.xyz;
  let sun=u_w.sunColorFloatBias.xyz;
  let eye=select(u_w.camPosTime.xyz,u_cam.eyeFlags.xyz,COAST_MIRROR);
  let v=i.wPos-eye;
  let len=max(length(v),.0001);
  let ray=v/len;
  let n=normalize(i.wNrm);
  let normal=select(n,-n,dot(n,ray)>0.);
  let nl=dot(normal,L);
  let fold=1.-smoothstep(.04,.19,d.x+.28*d.y);
  let hue=vec3f(.84,.96,.91)+vec3f(.24,.11,.02)*pair.w;
  let tissue=hue*(.78+.21*pair.x+.22*axis*fold+.12*pair.w);
  let albedo=i.paint*select(vec3f(.53,.47,.42),tissue,clump);
  let vis=sampleCombinedShadow(i.wPos+normal*.045);
  let forward=max(0.,dot(ray,L));
  // Match the two-sided leaf lighting in shadeTerrain. In particular a
  // canopy viewed from below should transmit the same afternoon sun.
  let backlight=select(0.,.16-.47*nl,clump);
  let through=select(0.,smoothstep(.02,.87,-nl),clump);
  let beam=max(nl,backlight)*(.17+.83*vis);
  let env=textureSampleLevel(skyIrrCube,linClampSmp,normal,0.).rgb;
  let tint=vec3f(1.)+through*vec3f(.31,.163,-.053);
  let diffuse=albedo*tint*(env*1.43+sun*(beam+.085+.035*forward*forward))/PI;
  let sky=textureSampleLevel(skyCube,linClampSmp,vec3f(0.,1.,0.),u_w.absorptionSkyLod.w).rgb;
  let mist=marineMist(len,ridgeDensity(i.wPos.y));
  return vec4f(mix(diffuse,marineLight(ray,L,sun,sky),mist*.91),alpha);
}
@fragment fn fs_crown(i:TerOut) -> @location(0) vec4f {
  let layer=crownSurface(i);
  if(!groveSample(i)){discard;}
  return layer;
}
@fragment fn fs_crown_single(i:TerOut) -> @location(0) vec4f {
  let c=crownSurface(i);
  if(c.a<.46 || !groveSample(i)){discard;}
  return vec4f(c.rgb,1.);
}
fn sprayColor(i:TerOut) -> vec4f {
  let footprint = fwidth(i.jetLocal.xy);
  let lit = shadeTerrain(i,false).color;

  let alpha=select(lit.a,sprayCoverage(i.jetLocal.xy,footprint),i.jetLocal.z>39.);
  let crownMix=smoothstep(7.5,21.5,distance(u_w.camPosTime.xyz,i.wPos));
  return mix(vec4f(lit.rgb,alpha),crownSurface(i),crownMix);
}
@fragment fn fs_sprays(i:TerOut) -> @location(0) vec4f {
  let layer=sprayColor(i);
  if(!groveSample(i)){discard;}
  return layer;
}
@fragment fn fs_sprays_single(i:TerOut) -> @location(0) vec4f {
  let layer = sprayColor(i);
  if(layer.a<.45 || !groveSample(i)){discard;}
  return vec4f(layer.rgb,1.);
}

fn groveSample(i:TerOut) -> bool {
  let gradient=fract(52.9829189*fract(dot(floor(i.clip.xy),vec2f(.06711056,.00583715))));
  return gradient>=i.groveMask.x && gradient<i.groveMask.y;
}
// Ordinary opaque foliage keeps its early-Z pipeline outside the overlap.
@fragment fn fs_grove_transition(i:TerOut) -> @location(0) vec4f {
  let layer=shadeTerrain(i,false).color;
  if(!groveSample(i)){discard;}
  return layer;
}

@fragment
fn fs_terrain(i: TerOut) -> @location(0) vec4f {
  return shadeTerrain(i,false).color;
}
@fragment
fn fs_grains(i: TerOut) -> SandDepth {
  return shadeTerrain(i,true);
}
fn shadeTerrain(i: TerOut,solidSand:bool) -> SandDepth {
  var depthOut=i.clip.z;

  let isRefl = (COAST_MIRROR || (!COAST_MAIN && u_cam.eyeFlags.w > 0.5));
  let camPos = select(u_w.camPosTime.xyz, u_cam.eyeFlags.xyz, isRefl);
  let tTime = u_w.camPosTime.w;
  let sunDir = u_w.sunDirBias.xyz;
  let sunColor = u_w.sunColorFloatBias.xyz;
  let absorption = u_w.absorptionSkyLod.xyz;

  // Uniform control flow derivatives (move rock-only dpdx/dpdy/fwPosLen inside uniform mode == 1u!)
  let fwXZ = fwidth(i.wPos.xz);
  let filmDx = dpdx(i.wPos.xz);
  let filmDy = dpdy(i.wPos.xz);
  let grainPlane=normalize(cross(dpdy(i.wPos),dpdx(i.wPos)));

  let Ng = normalize(i.wNrm);
  if (!COAST_MIRROR && !COAST_MAIN && (surfaceMode() < 2u || surfaceMode() == 3u || surfaceMode() == 8u)) {
    return SandDepth(valleyLight(i, Ng, camPos, isRefl),depthOut);
  }
  let dxyN = max(abs(dpdx(Ng)), abs(dpdy(Ng)));
  let geoRough = max(max(dxyN.x, dxyN.y), dxyN.z);
  let hgt = i.wPos.y;
  let flat_ = clamp(Ng.y, 0.0, 1.0);
  let wdepth = select(max(-hgt, 0.0), 0.0, isRefl);
  let rsun = refract(-sunDir, vec3f(0.0, 1.0, 0.0), 1.0 / 1.33);
  let entry = i.wPos.xz + rsun.xz / min(rsun.y, -0.05) * wdepth;
  let fwc = fwidth(entry);
  let causticLod = log2(max(max(fwc.x, fwc.y) * CAUSTIC_TEXELS_PER_M, 1.0));

  let painted = surfaceMode() == 3u || surfaceMode() == 5u || surfaceMode() == 7u;
  var albedo = select(i.vCol, i.paint, painted);
  var jetPixelHeight = 0.0;
  var jetDielectric = 0.04;
  var jetSheen = 0.0;
  var rough = u_draw.roughness;
  // Specialised ground, basalt, foliage and shingle draws are dielectrics.
  // Let those pipelines discard the unused metallic multiscattering lobe.
  let dielectricDraw = SURFACE == 0u || SURFACE == 1u || SURFACE == 3u || SURFACE == 7u;
  var metal = select(u_draw.metallic, 0.0, dielectricDraw);
  var varnish = 0.0;
  var N = Ng;
  var runoff = vec3f(0.0);
  var useRunoff = false;
  var mineralRough = .76;
  var grainSun=1.;
  var grainSky=1.;
  var grainPeak=0.;
  var grainShadow=-1.;

  if (surfaceMode() == 7u) {
    // Roll mineral colour around the rim, then settle coarse grains into
    // the fractures. Their packed slopes survive filtering at grazing angles.
    let mineral = stoneDetail(i.wPos * 1.87, Ng);
    let pigment = mineral.r + 0.28 * mineral.g;
    let wet = 1.0 - smoothstep(0.025, 0.48, hgt + 0.12 * (pigment - 0.5));
    let vein = smoothstep(0.32, 0.84, mineral.g) * smoothstep(0.26, 0.63, pigment);
    let grain = (mineral.b - 0.52) * 0.39 + (pigment - 0.49) * 0.69;
    albedo = mix(albedo, vec3f(0.72, 0.68, 0.57), 0.17 * vein);
    albedo *= (1.0 + grain) * (1.0 - 0.32 * wet);
    let tidal = smoothstep(-0.30, 0.0, hgt);
    rough = mix(0.77, 0.39, wet) + 0.17 * grain + 0.25 * smoothstep(0.0, 0.16, wdepth);
    varnish = wet * smoothstep(-0.08, 0.03, hgt) * 0.5;
    let uv = (i.wPos.xz + i.wPos.y * vec2f(0.63, -0.47)) * 1.34;
    let du = dpdx(uv);
    let dv = dpdy(uv);
    let chipPosition = i.wPos*8.71;
    let chipDX = dpdx(chipPosition);
    let chipDY = dpdy(chipPosition);
    let angular = Ng*Ng;
    let planes = angular*angular/dot(angular,angular);
    if (tidal > 0.0 && !isRefl) {
      // Match the larger axis on the rolled shoulder. Resolving isolated
      // bright grains along its shorter axis produces dancing highlights.
      let texels = f32(textureDimensions(sandTex, 0).x);
      let footprint = texels * texels * max(dot(du, du), dot(dv, dv));
      let grit = textureSampleLevel(sandTex, linRepSmp, uv, 0, 0.5 * log2(max(1.0, footprint)) + 0.25);
      
      let dermis = smoothstep(.074,.25,i.vCol.r - 2.39 * i.vCol.g);

      if (dermis > 0.) {
        let skin = shotStone(chipPosition*.63,planes,19,chipDX*.63,chipDY*.63);
        let papulae = shotStone(chipPosition*.427,planes,0,chipDX*.427,chipDY*.427);
        let scales = linearPlate(skin.rgb);
        albedo = mix(albedo, scales * vec3f(1.16,.94,.85), .63 * dermis);
      let pits = smoothstep(.64,.83,1. - mineral.b + .28 * (.5 - papulae.b));
      let poreTint = mix(vec3f(0.21395, 0.0147, 0.0019), vec3f(0.46525, 0.08735, 0.01671), 1. - pits);
      let plates = smoothstep(.665,.895,papulae.b + .31 * (mineral.b - .5));
      let spines = mix(poreTint, vec3f(0.71585, 0.38023, 0.19899), plates);
      albedo = mix(albedo, spines * (1.11 + .51 * (mineral.r - .5)), dermis * (.27 + .48 * max(pits, plates)));
      }
      let polish = smoothstep(0.27, 0.79, mineral.r + 0.27 * grit.b - 0.32 * mineral.g);
      let salt = smoothstep(0.43, 0.79, grit.b + 0.36 * mineral.g);
      let dust = vec3f(0.66, 0.53, 0.39) * (0.57 + 0.54 * grit.b);
      albedo *= 1.0 + tidal * (0.68 * (grit.b - 0.53) - 0.28 * mineral.g);
      albedo = mix(albedo, dust, tidal * salt * (0.22 - 0.16 * polish));

      let shard = textureSampleGrad(sandTex,linRepSmp,uv * 1.84,20,du*1.84,dv*1.84);
      let pebble = linearPlate(shard.rgb);
      albedo *= 1. + (.38 - .30 * dermis) * (pebble - vec3f(.31,.24,.17));
      rough = mix(rough, 0.85 - 0.29 * wet - 0.091 * polish + 0.10 * (grit.b - 0.5), tidal);
      varnish *= 0.13 + 0.38 * polish;
      let chips = grit.rg - 0.5;
      let g = vec3f(chips.x, dot(chips, vec2f(0.63, -0.47)), chips.y);
      N = normalize(Ng - (g - Ng * dot(g, Ng)) * tidal * (0.69 - 0.38 * polish));
      let nearStone=1.-smoothstep(.00034,.0052,max(dot(chipDX,chipDX),dot(chipDY,chipDY)));
      if (nearStone>0.) {
        let deposit = shotStone(chipPosition,planes,6,chipDX,chipDY);
        let micro = surfaceSlope(chipPosition,planes,7,chipDX,chipDY);
        let shell = nearStone*tidal*(1.-dermis);
        let pebbleTone=clamp(.26+1.45*deposit.g+.53*(micro.occlusion-.69),.39,1.51);
        albedo*=mix(1.,pebbleTone,shell);
        let calcite=smoothstep(.57,.76,deposit.g)*shell;
        albedo=mix(albedo,vec3f(.74,.64,.47)*micro.occlusion,.52*calcite);
        let tangent=micro.offset;
        let skin=dermis*nearStone;
        N=normalize(N+(.57*shell+.27*skin)*(tangent-Ng*dot(tangent,Ng)));
        // Wet skin reflects as a continuous softer lobe between the
        // pale spines. The same water film darkens the porous stone.
        rough=mix(rough,.67-.29*wet-.17*polish+.11*deposit.a,shell);
        rough=mix(rough,.54-.19*wet+.12*micro.occlusion,skin);
        varnish=max(varnish,wet*(.41*skin+.35*shell));
      }
    }
  } else if (surfaceMode() == 6u) {
    // Derivatives must be evaluated before the depth-dependent early return.
    jetPixelHeight = fwidth(i.jetLocal.y);
    let finish = jetSkiFinish(i, Ng);
    albedo = finish.base;
    N = finish.normal;
    rough = finish.rough;
    metal = finish.metal;
    varnish = finish.coat;
    jetDielectric = finish.dielectric;
    jetSheen = finish.sheen;
  } else if (surfaceMode() == 3u && !isRefl) {
    let plant = plantTissue(i.jetLocal, albedo);
    albedo = plant.pigment;


    let bole = barkNormal(i.wPos,N,i.jetLocal,plant);
    N= bole.xyz;
    albedo *= bole.w;
    rough = select(mix(.68,plant.roughness,.42),clamp(plant.roughness,.56,.94),plant.bark);
    jetDielectric = select(0.024, 0.033, plant.bark);
    if (!plant.bark) {
      if (dot(N, camPos - i.wPos) < 0.0) { N = -N; }
      let through = smoothstep(0.02, 0.87, -dot(N, sunDir));
      albedo *= vec3f(1.0) + through * vec3f(.31,.163,-.053);
    }
  } else if (surfaceMode() == 5u && !isRefl) {
    let p = i.wPos;
    let isDeck = abs(Ng.y) > 0.75;
    // The end beams overlap both piles. A world-space box turns the
    // grain sideways partway down the uprights and their knee braces.
    let horizontal = isDeck || albedo.r < 0.0;
    albedo.r = abs(albedo.r);
    let postUV = vec2f(p.y, p.x + 0.79 * p.z);
    let longUV = vec2f(p.x - 0.32 * p.z, select(p.y, p.z + 0.32 * p.x, isDeck));
    let uv = select(postUV, longUV, horizontal);
    let ring = textureSample(strataTex, linRepSmp, uv * vec2f(0.56, 1.67));
    let pores = textureSample(strataTex, linRepSmp, uv * vec2f(1.43, 3.1) + 0.026 * ring.r);
    let wood = smoothstep(0.11, 0.26, (albedo.g - albedo.b) / max(albedo.g, 0.01))
             * (1.0 - smoothstep(2.0, 3.0, albedo.r / max(albedo.g, 0.01)));
    let steel = albedo.b > albedo.g && albedo.r > 0.14;
    let scars = (1.0 - smoothstep(0.10, 0.27, ring.a)) * smoothstep(0.19, 0.56, ring.r);
    let wet = 1.0 - smoothstep(0.15, 0.61, p.y + 0.29 * ring.r - 0.11 * pores.b);
    let salt = smoothstep(0.51, 0.71, pores.b) * (1.0 - smoothstep(0.02, 0.23, abs(p.y + 0.19 * ring.r - 0.56)));
    let algae = smoothstep(0.34, 0.75, ring.r + 0.15 * pores.a) * wet;
    let grain = clamp(0.21 + 1.02 * ring.a + 0.56 * pores.a - 0.45 * scars + 0.21 * (ring.b - 0.5), 0.19, 1.65);
    let bleach = vec3f(0.53893, 0.4844, 0.43801) * (0.74 + 0.46 * ring.r);
    let heart = mix(vec3f(0.12571, 0.07931, 0.05618), vec3f(0.33113, 0.25553, 0.20512), smoothstep(.27,.72,ring.a));
    let oldOak = mix(mix(albedo, heart, .39), bleach, .39 * smoothstep(.46,.87,ring.r + .17 * ring.b));
    albedo = mix(albedo, mix(oldOak * grain, vec3f(0.063, 0.096, 0.048) * grain, 0.79 * algae), wood);
    albedo = mix(albedo * (1.0 - 0.28 * wet), bleach, 0.68 * wood * salt);

    let plankUV = uv.yx * vec2f(1.18,.52) + vec2f(.027,.008) * ring.r;
    let plank = textureSample(sandTex,linRepSmp,plankUV,14);
    let plankRelief = textureSample(sandTex,linRepSmp,plankUV,15);
    let grainColour = linearPlate(plank.rgb) * mix(vec3f(.65,.50,.37),vec3f(.89,.87,.81),pores.g);
    albedo = mix(albedo,grainColour*plankRelief.b*(.92-.51*wet)*(.80+.52*ring.a),wood*.81);
    N = materialNormal(p, Ng, (0.0021 * ring.a + 0.0013 * pores.a - 0.0012 * scars + wet * 0.0033 * pores.b) * wood);
    metal = select(0.0, 0.87, steel);
    rough = select(mix(0.57 + 0.23 * ring.a, 0.29, wet), 0.22 + 0.14 * ring.b, steel);

    let fibres = (plankRelief.xy-.5)*wood;
    let grainN = select(vec3f(fibres.x, fibres.y,.79*fibres.x),vec3f(fibres.y,fibres.x,0.),horizontal);
    N = normalize(N + .85*(grainN - Ng*dot(Ng,grainN)));
    rough = mix(rough,plank.a,.68 * (1.-wet) * wood);
    varnish = select(max(0.36 * wet, 0.0), 0.72, steel);
    if (steel) {
      let polished = smoothstep(.21,.36,albedo.r);
      let patina = min(1., .60*algae + .74*salt + .20*scars);
      rough = mix(.36, .141, polished) + .066 * pores.a + .21 * patina;
      metal = .95 - .68 * patina;
      albedo = mix(albedo, vec3f(.17,.18,.094) * (.6+.6*pores.r), patina);
      varnish *= 1. - .81 * patina;
    } else if (wood < .03 && albedo.r > .18) {
      let wear = smoothstep(.46,.74,pores.b+.22*scars);
      albedo = mix(albedo, vec3f(.63,.52,.39), .26*wear);
      albedo *= .84 + .26 * plankRelief.b;
      rough = .54 + .22*wear;
      varnish = .16 * (1. - wear);
    }
  } else if (surfaceMode() == 4u) {
    let p = i.wPos;
    // The green sign is constant across each face. Use the mip-filtered
    // pore channel on living tissue and reserve deep fissures for the rock.
    let living = albedo.g < 0.0;
    albedo.g = abs(albedo.g);
    let shelf = stoneDetail(p * select(0.65, 0.87, living), Ng);
    let polyps = stoneDetail(p * 2.17 + vec3f(0.37, 0.12, 0.58), Ng);
    let footprint = fwidth(p);
    var relief: f32;
    if (living) {
      // Undo the fracture term from weathering() to recover the broad
      // pigment variation between patches of polyps.
      let pigment = shelf.r + 0.28 * shelf.g;
      // The fine pore map has about 104 cells per metre. Raise a pale
      // rim around each recessed centre only when it spans several pixels.
      // Use the two existing filtered samples so growth follows the mesh.
      let resolved = 1.0 - smoothstep(.0016, .0058, max(footprint.x, max(footprint.y, footprint.z)));
      let pore = (1.0 - smoothstep(.16, .41, polyps.b)) * resolved;
      let rim = (1.0 - smoothstep(.025, .122, abs(polyps.b - .385))) * resolved;
      let band = smoothstep(.39, .75, shelf.b) * smoothstep(.30, .68, pigment);
      albedo *= clamp(.09 + .96 * pigment + .43 * shelf.b + .42 * polyps.b, .42, 1.66);
      albedo *= (1.0 - .44 * pore + .25 * rim) * mix(vec3f(.97, .87, .86), vec3f(1.07, 1.08, 1.19), band);
      relief = .007 * pigment + .0018 * shelf.b + .00075 * polyps.b + .00066 * rim - .0009 * pore;
    } else {
      let algae = smoothstep(0.41, 0.72, shelf.r * 0.8 + polyps.r * 0.38) * (0.55 + 0.45 * flat_);
      let sponge = smoothstep(0.55, 0.81, shelf.b + 0.28 * polyps.g) * smoothstep(0.48, 0.67, polyps.r);
      let cavity = clamp(1.0 - 0.83 * shelf.g - 0.59 * polyps.g, 0.19, 1.0);
      let fleck = 0.38 + 0.64 * polyps.b + 0.66 * shelf.r + 0.23 * (polyps.r - 0.5);
      albedo *= mix(vec3f(1.27, 1.15, 1.05), vec3f(0.78, 1.03, 0.59), algae);
      albedo = mix(albedo, vec3f(0.69, 0.28, 0.18), 0.56 * sponge) * (cavity * fleck);
      relief = 0.033 * shelf.r + 0.009 * polyps.r + 0.0016 * polyps.b;
    }
    let shelfDX=dpdx(p)*.81;
    let shelfDY=dpdy(p)*.81;
    let sq=Ng*Ng;
    let axis=sq*sq/max(dot(sq,sq),.00001);
    let lime=shotStone(p*.81,axis,12,shelfDX,shelfDY);
    let pores=surfaceSlope(p*.81,axis,13,shelfDX,shelfDY);
    let limeHue=linearPlate(lime.rgb);
    albedo=mix(albedo,limeHue,select(.52,.048,living))*(.51+.49*pores.occlusion);
    let poreSlope=pores.offset-Ng*dot(pores.offset,Ng);
    N=normalize(Ng+select(1.08,.71,living)*poreSlope);
    // The reef is fully submerged. The water/limestone interface has
    // very low specular reflectance. Shade it directly in the transmitted
    // light field, omitting the above-water GGX and sky-reflection lobes.
    let direct = bedLightAt(vec3f(entry.x, 0.05, entry.y),wdepth);
    let pattern = coastCaustic(entry, wdepth, causticLod, i.vCol.gb);
    let flux = max(0.0, mix(1.0, pattern, u_w.foamTintCaustic.w * mix(0.94, 0.62, smoothstep(1.5, 6.0, wdepth))));
    let solar = max(sunDir.y, 0.0);
    let trans = 0.98 * (1.0 - pow(1.0 - solar, 5.0));
    let bounce = vec3f(0.76, 0.91, 0.83) * (solar * (0.10 + 0.20 * (1.0 - flat_)));
    let ambient = textureSampleLevel(skyIrrCube, linClampSmp, N, 0.0).rgb;
    let incident = dot(N, -rsun);
    let diffuse = select(max(incident, 0.0), max(incident, 0.066 - 0.074 * incident), living);
    
    let lightCone = direct*trans*flux;
    let branch = select(0.,smoothstep(-.13,.81,-incident),living);
    let membrane = vec3f(.193,.123,.067) * branch;
    let cavities = .63+.33*pores.occlusion;
    let fill = .70+.19*saturate(.5+.5*N.y);
    let irradiance = ambient*(fill*cavities)
      +sunColor*(.89*cavities*bounce+lightCone*(vec3f(diffuse)+membrane));
    let path = wdepth * (0.6 / max(-rsun.y, 0.1) + 0.4);
    return SandDepth(vec4f(albedo * irradiance * exp(-absorption * path), 1.0),depthOut);
  } else if (surfaceMode() < 2u) {
    var n1 = i.vCol.g;
    if (surfaceMode() == 0u) { n1 = tn(i.wPos.xz * 0.08); }
    var dampHeight = hgt;
    var settling = 0.0;
    var shingle = 0.0;

    if (surfaceMode() == 1u) {
      let r1 = i.vCol.g;
      let r2 = i.vCol.b;
      let strata = sin(hgt * 2.2 + r1 * 3.0) * 0.5 + 0.5;
      var rockCol = mix(vec3f(0.03423, 0.03123, 0.0314) * vec3f(1.47,1.81,2.13), vec3f(0.22547, 0.18755, 0.14763) * 1.33, r1 * 0.6 + strata * 0.25 + r2 * 0.15);
      // Recesses stay damp as the raised ridges dry. Break up the tide mark
      // using the same eroded beds and pits as the stone beneath it.
      dampHeight += 0.26 * (r1 - 0.5) + 0.13 * (r2 - 0.5);
      let tide = (1.0 - smoothstep(0.23, 0.95 + 0.43 * r1, dampHeight)) * smoothstep(-3.0, -0.8, hgt);
      rockCol = mix(rockCol, vec3f(0.093, 0.113, 0.076) * (0.7 + 0.6 * r2), tide * 0.67);
      rockCol = mix(rockCol, vec3f(0.80, 0.78, 0.72), smoothstep(0.7, 0.92, flat_) * smoothstep(1.0, 2.0, hgt) * smoothstep(0.55, 0.8, r2) * 0.55);
      albedo = rockCol; // vertex cavity AO applied after wet-pore darkening (matches upstream vertex-color multiply order)

      if (!isRefl) {
        let p = i.wPos;
        let scale = vec3f(0.19, 0.32, 0.19);
        let q = p * scale;
        let x = stonePlane(q.zy);
        let y = stonePlane(q.xz);
        let z = stonePlane(q.xy);
        let s = Ng * Ng;
        let w = s * s / dot(s, s);
        let crag = x.color * w.x + y.color * w.y + z.color * w.z;
        
        // Project in metres. Keep the fine relief from distorting its
        // own sampling footprint, especially on the seams of a joint.
        let rockUV = p * vec3f(.41,.47,.41) + vec3f(.1,.3,.6) + vec3f(.017,.032,.019) * r2;
        let dxR = dpdx(rockUV);
        let dyR = dpdy(rockUV);
        let face = shotStone(rockUV,w,6,dxR,dyR);
        let stoneN = surfaceSlope(rockUV,w,7,dxR,dyR);
        // Upper faces and the deep bottom receive no tidal organisms.
        // Save all six algae lookups there without breaking derivatives.
        var patinaSample = face;
        var barnacles = stoneN;
        if (tide > 0.) {
          patinaSample = shotStone(rockUV*1.38,w,8,dxR*1.38,dyR*1.38);
          barnacles = surfaceSlope(rockUV*1.38,w,9,dxR*1.38,dyR*1.38);
        }
        let grain = vec3f(.26 + face.g*.69,1. - stoneN.occlusion,.29 + face.r*.75);
        let stratum = p.y + dot(p.xz, vec2f(.24, -.17))
          + .23 * r1 + .135 * r2 + .078 * crag.r;
        let stainLine = .34 * p.y + dot(p.xz,vec2f(.91,.42)) + .13*r2;
        let faultPx=fwidth(stainLine);
        let vein=1.-smoothstep(.004,.019+faultPx,
              abs(fract(stainLine+.015*crag.r)-.5));
        let crack = basaltJoint(stratum, fwidth(stratum), i.clip.w,
                                smoothstep(0.32, 0.66, r1 + 0.3 * grain.r), crag.g);
        let shell = smoothstep(0.63, 0.81, grain.b + 0.16 * crag.g)
                  * (1.0 - smoothstep(0.15, 0.86, abs(hgt + 0.32 * crag.r - 0.44)));
        dampHeight += 0.14 * (crag.r - 0.5) - 0.10 * crack;
        let patina = smoothstep(0.44, 0.86, r2 + 0.19 * grain.r + 0.13 * crack) * tide;
        albedo *= mix(vec3f(1.0), vec3f(0.73, 1.19, 0.60), patina);
        // Salt blooms on dry ledges. Exposed iron stains the fracture
        // margins, leaving small, cooler inclusions on intact planes.
        let salt = smoothstep(.49, .76, grain.b + .26 * crag.g)
                 * smoothstep(.31, .96, dampHeight) * (.24 + .76 * flat_);
        let oxide = smoothstep(.43, .75, crag.r + .29 * crack) * (1. - tide);
        albedo *= mix(vec3f(.85, .92, 1.03), vec3f(1.23, .93, .68), oxide);
        
        // Dull, dark cores show through the broken weathering rind. The
        // rusty yellow colonies grow on the dry, sun-facing shoulders.
        let core = mix(vec3f(0.09211, 0.08337, 0.07808), vec3f(0.22547, 0.18755, 0.14763), smoothstep(.27,.69,crag.r + .19 * grain.g));
        albedo = mix(albedo, core, .28 * (1. - tide));
        let dryPatch = smoothstep(.45,.65,crag.b - .16 * crag.g + .17 * (r1 - .5));
        let lichen = dryPatch * smoothstep(.642,.84, grain.b + .08 * crack) * (1. - tide);
        albedo = mix(albedo, vec3f(.52,.246,.049), .71 * lichen);
        albedo = mix(albedo, vec3f(0.53139, 0.46677, 0.37334), .31 * salt);
        albedo *= clamp(-.14 + 1.03 * crag.r + .83 * grain.b + .67 * grain.r - .76 * crack - .82 * grain.g, .18, 1.92);
        albedo = mix(albedo, vec3f(0.55, 0.51, 0.38), 0.61 * shell);

        let bandKelp = tide * smoothstep(.21,.68,.32*crag.r + .82*patinaSample.g + .18*r2);
        let basalt = linearPlate(face.rgb) * vec3f(1.35,1.52,1.73) * mix(.70,1.29,r1);
        let kelpBed = linearPlate(patinaSample.rgb) * vec3f(1.14,1.22,1.18);
        let dryRock = mix(basalt,kelpBed,bandKelp);
        let cavityAO = mix(stoneN.occlusion,barnacles.occlusion,bandKelp);
        let planes = clamp(.54 + .94*crag.r - .54*crag.g - .61*crack,.15,1.45);
        albedo = mix(albedo,dryRock * planes * cavityAO,.74);
        let rind = smoothstep(.43,.78,face.r + .3*crag.g - .2*crack) * (1.-tide);
        albedo *= mix(vec3f(.88,.96,1.04),vec3f(1.22,.96,.74),rind);
        albedo = mix(albedo,vec3f(.52,.46,.35), .33*salt*rind);
        // Dissolved carbonate is deposited sparsely on protected faces.
        let calcite = vein*(1.-smoothstep(.01,.065,faultPx))
          *smoothstep(.43,.81,r1+.34*face.g)*(1.-.81*bandKelp);
        albedo=mix(albedo,vec3f(.61,.56,.46)*planes*cavityAO,.41*calcite);
        mineralRough = mix(face.a,patinaSample.a,bandKelp)-.14*calcite;
        // Rotate each local gradient into the same world axes before mixing.
        let gradient = scale * (vec3f(0.0, x.slope.yx) * w.x + vec3f(y.slope.x, 0.0, y.slope.y) * w.y
                               + vec3f(z.slope, 0.0) * w.z);
        let tangent = gradient - Ng * dot(gradient, Ng);
        N = normalize(Ng - tangent * inverseSqrt(1.0 + 3.2 * dot(tangent, tangent)));

        let offsetN = mix(stoneN.offset,barnacles.offset,bandKelp);
        let fissure = (1. - smoothstep(.003,.042,faultPx)) * (1.-.4*bandKelp);
        N = normalize(N + (.85+.32*fissure) * (offsetN - Ng * dot(Ng,offsetN)));
        let delta = p.xz - u_w.rockParams.xy;
        let toCove = abs(p.xz - vec2f(0.0, 144.0));
        let cove = max(toCove.x, toCove.y) < 28.0;
        useRunoff = cove || dot(delta, delta) < 2.25 * u_w.rockParams.z * u_w.rockParams.z;
        if (useRunoff) { runoff = rockRunoff(p, crag, grain, cove); }
      }
    } else {
      let n2 = tn(i.wPos.xz * 0.6);
      let n3 = tn(i.wPos.xz * 0.013);
      let sandLine = 1.7 + 1.45 * n3 + 0.65 * n1 + .46 * (n2 - .5);
      let shellSand = mix(vec3f(0.76535, 0.65566, 0.50382), vec3f(0.59684, 0.44434, 0.29055), n1);
      let sand = mix(shellSand, vec3f(0.38712, 0.24264, 0.13284), .26 * smoothstep(.41,.85,n2)) * (1.04 + .17 * n2);
      // Moisture wicks further up the bank in fine-grained patches. This
      // only affects the material. The swash always uses the mesh height.
      dampHeight += 0.14 * (n1 - 0.5) + 0.078 * (n2 - 0.5);
      // Broken patches of turtle grass between sand bars make the depth
      // and the shape of the shoals legible even from high above the rim.
      let meadow = smoothstep(0.48, 0.67, n1 * 0.38 + n3 * 0.41 + n2 * 0.21) * smoothstep(0.61, 3.15, -hgt);
      let seabed = mix(vec3f(0.78, 0.69, 0.52), vec3f(0.056, 0.119, 0.085), meadow) * (0.72 + 0.43 * n2);
      let grass = mix(vec3f(0.045, 0.12, 0.035), vec3f(0.18, 0.27, 0.073), n1) * (0.65 + 0.55 * n2);
      let rock = mix(vec3f(0.088, 0.094, 0.096), vec3f(0.28, 0.245, 0.197), n2) * (0.64 + 0.55 * n3);
      var tc = mix(seabed, sand, smoothstep(-0.35, 0.18, hgt));
      tc = mix(tc, grass, smoothstep(sandLine, sandLine + 1.5, hgt) * smoothstep(0.62, 0.8, flat_));
      tc = mix(tc, rock, smoothstep(0.78, 0.62, flat_) * smoothstep(-6.0, 1.0, hgt));
      tc = mix(tc, rock, smoothstep(69.0, 100.0, hgt + n1 * 13.0));
      let head=vec3f(i.wPos.z-186.,i.wPos.y,-104.-i.wPos.x);
      let apron=smoothstep(-28.,-18.,head.z)*(1.-smoothstep(28.,59.,head.z));
      let rim=apron*(1.-smoothstep(31.,59.,abs(head.x)+6.*(n3-.5)))
                   *smoothstep(-2.8,-.65,head.y)
                   *(1.-smoothstep(20.,48.,head.y+3.*(n1-.5)));
      let faceDX=dpdx(head);
      let faceDY=dpdy(head);
      let wall=rim*max(1.-smoothstep(.57,.92,flat_),smoothstep(.08,1.2,hgt));
      if (!isRefl) {
        // Long vertical rain channels cross shorter, dipping beds. Project
        // onto all three faces so a near-vertical wall keeps its resolution.
        let terrainDX = dpdx(i.wPos);
        let terrainDY = dpdy(i.wPos);
        let inland = smoothstep(sandLine, sandLine + 2.4, hgt)*(1.-smoothstep(.84,1.,wall));
        if (inland > 0.0) {
          let tile = vec3f(.041,.027,.041);
          let q = i.wPos * tile + vec3f(0.071 * n3, 0.024 * n1, -0.046 * n3);
          let dx = terrainDX * tile;
          let dy = terrainDY * tile;
          let f = cross(terrainDY,terrainDX);
          let faceNormal = normalize(select(-f,f,dot(f,Ng)>=0.));
          let area = faceNormal*faceNormal;
          let s = Ng*Ng;
          let weight = s*s*(.26+.74*smoothstep(vec3f(.001),vec3f(.045),area))+.007*area;
          let w = weight/dot(weight,vec3f(1.));
          let ribs = textureSampleGrad(strataTex, linRepSmp, q.zy, dx.zy, dy.zy).rgb * w.x
                   + textureSampleGrad(strataTex, linRepSmp, q.xz, dx.xz, dy.xz).rgb * w.y
                   + textureSampleGrad(strataTex, linRepSmp, q.xy, dx.xy, dy.xy).rgb * w.z;
          let rockPoint = i.wPos*.067+vec3f(.083*n3,.048*n1,-.058*n3);
          let jointRock = shotStone(rockPoint,w,21,terrainDX*.067,terrainDY*.067).rgb;
          let weather = i.wPos*.213+vec3f(.12*n3,.07*n1,.018*n3);
          let pores = surfaceSlope(weather,w,7,terrainDX*.213,terrainDY*.213);

          let stream = clamp(1.-i.vCol.b,0.,1.);
          let clump = shotStone(weather,w,6,terrainDX*.213,terrainDY*.213).rgb;
          let grade = mix(flat_,abs(faceNormal.y),.12);
          let skin = ridgeSkin(i.wPos,grade,stream,vec3f(n1,n2,n3),ribs,jointRock,clump,pores.occlusion);
          tc = mix(tc,skin.diffuse,inland);
          let tangent = pores.offset-Ng*dot(pores.offset,Ng);
          let scarp = smoothstep(.21,.82,1.-grade);
          let bevel = inland*(1.-skin.cover)*(.054+.13*scarp+.15*skin.lip);
          // Salt and iron weather the projecting edge, while the joint
          // receives less diffuse sky and reflected light from the basin.
          grainSky *= 1.-inland*(.18*(1.-pores.occlusion)+.13*skin.lip);
          N = normalize(mix(Ng,faceNormal,bevel)+tangent*inland*(1.16-.49*skin.cover));
        }
      }
      if(wall>.001){
        let G=vec3f(Ng.z,Ng.y,-Ng.x);
        grainShadow=cliffShadow(i.wPos,Ng);
        let W=cliffWeights(G);
        let bend=cliffFlow(head);
        let base=CLIFF_BASE*head+vec3f(2.3,-.7,1.1)+bend;
        let dx=CLIFF_BASE*faceDX*1.14;
        let dy=CLIFF_BASE*faceDY*1.14;
        let slab=shotStone(base,W,6,dx,dy).rgb;
        let shale=shotStone(CLIFF_BED*head,W,21,CLIFF_BED*faceDX,CLIFF_BED*faceDY).rgb;
        let mineral=shotStone(head*CLIFF_WASH,W,8,faceDX*CLIFF_WASH,faceDY*CLIFF_WASH).rgb;
        let detail=shotStone(head*CLIFF_PORE,W,12,faceDX*CLIFF_PORE,faceDY*CLIFF_PORE).g;
        let relief=surfaceSlope(base,W,7,dx,dy);
        let gradient=vec3f(-relief.offset.z,relief.offset.y,relief.offset.x);
        let stoneN=normalize(Ng+.85*(gradient-Ng*dot(gradient,Ng)));
        N=normalize(mix(N,stoneN,wall));
        let fracture=smoothstep(.095,.256,min(shale.g*1.17,slab.g));
        let deposit=smoothstep(.43,.66,mineral.r+.12*slab.r-.08*shale.b);
        let wet=cliffWater(hgt,slab,shale,mineral);
        let opening=clamp(.39+.61*G.y,0.,1.);
        let skin=seaCliff(head,G,bend,slab,shale,mineral,detail,wet,deposit,fracture,opening);
        tc=mix(tc,skin*(.45+.55*relief.occlusion),wall);
      }
      albedo = tc;

      if (!isRefl) {
        // Preserve both pixel axes for grazing views. Compute derivatives
        // before rejecting distant tiles and steep faces.
        let p = i.wPos.xz;
        let uvA = p / 4.8 + vec2f(0.27 * n1, 0.05 * n2 + 0.16 * n1);
        let turn = mat2x2f(vec2f(0.8, -0.6), vec2f(0.6, 0.8));
        let uvB = turn * p * 0.67 + 0.15 * n2;
        let ax = dpdx(uvA);
        let ay = dpdy(uvA);
        let bx = dpdx(uvB);
        let by = dpdy(uvB);
        let px = max(fwXZ.x, fwXZ.y);
        let sandMask = (1.0 - smoothstep(sandLine - 0.5, sandLine + 0.5, hgt))*(1.-wall)
                     * smoothstep(0.85, 0.95, flat_) * (1.0 - smoothstep(0.10, 0.26, px));
        if (sandMask > 0.001) {
          let sandA = textureSampleGrad(sandTex, linRepSmp, uvA, 0, ax, ay);
          let sandB = textureSampleGrad(sandTex, linRepSmp, uvB, 0, bx, by);
          let sorted = (sandA.a - 0.5) * (0.38 + 0.7 * n2) + 0.48 * (sandB.a - 0.5);
          // Fine, dark grains below the ripple crest hold water longest.
          // Both scales are mip-filtered before the moisture threshold.
          settling = sandMask * (sorted - 0.15 * (sandB.b - 0.5));
          dampHeight -= 0.083 * settling;
          // Backwash leaves broken deposits of dark mineral grains and
          // pale shell chips along successive, uneven high-water marks.
          let oldRun = abs(dampHeight - 0.38 + 0.13 * (n3 - 0.5) + 0.05 * sorted);
          let newRun = abs(dampHeight - 0.15 - 0.18 * (n1 - 0.5));
          let edge = min(oldRun, newRun * 1.54);
          let line = 1.0 - smoothstep(0.002, 0.032 + 0.067 * px, edge);
          let deposit = line * smoothstep(0.4, 0.78, n2 + 1.14 * sorted);
          
          
          let wetLine = (1. - smoothstep(.19,.64,dampHeight - .19 * sorted));
          let bankUV = uvA * vec2f(1.41,1.17) + vec2f(.031 * n2,.08 * n3);
          let bankDX = ax * vec2f(1.41,1.17);
          let bankDY = ay * vec2f(1.41,1.17);
          // Skip the absent material at either end of the blend.
          var highSand = vec4f(0.);
          var bedNormal = vec4f(0.);
          var dampSand = vec4f(0.);
          var wetNormal = vec4f(0.);
          if(wetLine<1.) {
            highSand = textureSampleGrad(sandTex, linRepSmp, bankUV, 2, bankDX, bankDY);
            bedNormal = textureSampleGrad(sandTex,linRepSmp,bankUV,3,bankDX,bankDY);
          }
          if(wetLine>0.) {
            dampSand = textureSampleGrad(sandTex, linRepSmp, uvB*.71, 4, bx*.71, by*.71);
            wetNormal = textureSampleGrad(sandTex,linRepSmp,uvB*.71,5,bx*.71,by*.71);
          }
          let exposed = mix(highSand,dampSand,wetLine);
          let grainUV = uvB * 1.55 + vec2f(.13,.55);
          // Fade the finest grit to the measured mip tail when viewed
          // through a metre of water. Recover it during a dive.
          let gritResolve=1. - smoothstep(.39,1.08,wdepth)*smoothstep(-.12,.42,camPos.y);
          var coarse = vec4f(.783,.688,.570,.852);
          var granular = vec4f(.50,.50,.949,.50);
          if(gritResolve>0.) {
            coarse=mix(coarse,textureSampleGrad(sandTex,linRepSmp,grainUV,10,bx*1.55,by*1.55),gritResolve);
            granular=mix(granular,textureSampleGrad(sandTex,linRepSmp,grainUV,11,bx*1.55,by*1.55),gritResolve);
          }
          // Retire the broad painted flecks as the physical grit resolves.
          let lithic=1.-smoothstep(.00045,.0031,px);
          coarse=mix(coarse,vec4f(.783,.688,.570,.852),.52*lithic);
          granular=mix(granular,vec4f(.50,.50,.949,.50),.46*lithic);
          let crystal = mix(bedNormal,wetNormal,wetLine);
          let silica = linearPlate(exposed.rgb);
          let limestone = linearPlate(coarse.rgb);
          let matte = mix(vec3f(1.04,1.20,1.39),vec3f(1.43,1.8,2.25),wetLine);
          let tintSand = mix(silica * matte,limestone*vec3f(1.15,1.24,1.44),.24+.19*n2);
          let reefMask = 1. - smoothstep(.21,2.68,wdepth);
          let settled = tintSand * mix(.92,1.12,n1) * (.58+.42*crystal.b) * granular.b;
          albedo = mix(albedo,settled,sandMask * (.21+.64*reefMask));
          let fine = vec4f(granular.rg, dot(coarse.rgb, vec3f(.25,.55,.2)) - .218, crystal.a);
          let grain = .29 * (sandA.b - .51) + .54 * (sandB.b - .51) + .77 * (fine.b - .51);
          // A darker seam of iron-rich sand, punctuated by little shell banks.
          let gritPocket = smoothstep(.10,.35,sorted + .13 * n2 - .11 * fine.a);
          let heavies = smoothstep(.072,.31, .53 - fine.b + .16 * gritPocket);
          albedo = mix(albedo, vec3f(0.22254, 0.15689, 0.10375), .36 * heavies * sandMask);
          albedo = mix(albedo, vec3f(0.06445, 0.04466, 0.03149), .19 * gritPocket * sandMask);
          settling += .083 * sandMask * (fine.a + heavies - .61);
          let shell = smoothstep(0.74, 0.94, max(sandA.b, sandB.b) + 0.09 * deposit);
          let shore = smoothstep(-0.47, -0.035, hgt);
          let tint = vec3f(0.31, 0.41, 0.51) * sorted + vec3f(0.37, 0.43, 0.48) * deposit
                   + shore * (vec3f(0.29, 0.30, 0.28) * sorted + vec3f(0.24, 0.23, 0.18) * deposit);
          // The same carbonate chips are stained and partly buried in the
          // submerged meadows. Preserve the pale, dry chips on the beach.
          let stained = smoothstep(.4, 2., wdepth) * (.5 + .5 * meadow);
          let base = albedo * max(vec3f(0.14), 1.0 - tint)
                   * clamp(1.0 + (1.16 + 0.40 * shore) * grain, 0.22, 1.31 - 0.17 * stained);
          let chip = mix(vec3f(.96, .89, .76), albedo * 1.27, stained);
          albedo = mix(albedo, min(mix(base, chip, shell * (1.0 - .48 * stained)), vec3f(.98)), sandMask);
          rough += sandMask * (.19 * sorted - .28 * shell - .076 * (fine.b + heavies));

          // The active swash smooths out relief. Wind ripples return
          // above the wet line and stronger wave ripples below it.
          let wash = smoothstep(-0.54, 0.02, hgt) * (1.0 - smoothstep(0.24, 0.87, dampHeight));
          let ripple = mix(.40, 1.0, smoothstep(.2,.8,n2)) * (1.0 + .29 * smoothstep(.2,.62,hgt));
          rough = mix(rough,exposed.a,.63 * sandMask);
          let flank = mix(bedNormal.rg - .5, transpose(turn) * (wetNormal.rg - .5),wetLine);
          let g = -.92 * flank - transpose(turn) * (fine.rg - .5) * .79 + (sandA.rg - 0.5) * (.44 * ripple)
                + transpose(turn) * (sandB.rg - 0.5) * (0.245 + 0.18 * shore);
          N = normalize(N - vec3f(g.x, 0.0, g.y) * sandMask * (1.0 - 0.53 * wash));
          if(!COAST_BED && hgt>-.21 && px<.048) {
            let dryBed=smoothstep(-.21,-.02,hgt)*sandMask;
            let footprint=sqrt(max(.00000001,abs(filmDx.x*filmDy.y-filmDx.y*filmDy.x)));
            let detail=dryBed*(1.-smoothstep(.014,.048,px));
            let major=sqrt(max(dot(filmDx,filmDx),dot(filmDy,filmDy)));
            let radius=max(footprint,.54*major);
            let gritResolvePx=detail*(1.-smoothstep(.0023,.0039,radius));
            let resolve=detail*(1.-smoothstep(.00026,.00084,radius));
            // For the exposed shore the direct-light path uses this exact
            // biased point. Sample it once, before either local sun trace.
            // In full shade only the camera rays and sky occlusion matter.
            if(radius<.00094 && hgt>.05) {
              grainShadow=sampleCombinedShadow(i.wPos+Ng*.04);
            }
            // Decouple low-frequency shadow baked into the colour plate
            // from actual mineral contacts. Keep shell drifts and heavy
            // deposits on the same section of the beach at all distances.
            let matrixTone=mix(shellSand,limestone,.29)*(.99-.19*wetLine-.21*gritPocket-.12*deposit);
            albedo=mix(albedo,matrixTone,.48*gritResolvePx);
            let coarseSand=albedo;
            let view=camPos-i.wPos;
            let eye=normalize(view);
            let cosine=dot(eye,grainPlane);
            let resolved=select(0.,detail*smoothstep(.51,.66,cosine)
                          *(1.-smoothstep(.00034,.00094,radius))
                          *(1.-smoothstep(.47,.72,length(view))),solidSand);

            let chips=mat2x2f(vec2f(.96,.28),vec2f(-.28,.96));
            let micro=mat2x2f(vec2f(.6,.8),vec2f(-.8,.6));
            // At unit coverage the filtered ray hit replaces every
            // component of the coarser field. Keep its start height only
            // when tracing the larger grit or blending into distant beds.
            var cluster=vec4f(.5,.5,.454,.453);
            var shard=cluster;
            if(gritResolvePx<1.) {
              cluster=textureSampleGrad(sandTex,linRepSmp,chips*p*1.13,22,
                                        chips*filmDx*1.13,chips*filmDy*1.13);
            }
            if(resolve<1.){
              shard=textureSampleGrad(sandTex,linRepSmp,turn*p*2.68,22,
                                      turn*filmDx*2.68,turn*filmDy*2.68);
            }
            let near=1.-smoothstep(.0016,.0045,footprint);
            var dust=vec4f(.5,.5,.454,.453);
            if(near>0. && resolve<1.){
              dust=textureSampleGrad(sandTex,linRepSmp,micro*p*8.47,22,
                                   micro*filmDx*8.47,micro*filmDy*8.47);
            }
            // At macro distances resolve the finer fraction inside each
            // cluster. Hand off its contrast rather than counting the same
            // cavity at four scales. The finest field costs one filtered
            // lookup only when a pixel is smaller than a coarse grain.
            let fineBed=1.-smoothstep(.00061,.00175,footprint);
            var quartz=vec4f(.5,.5,.454,.453);
            if(fineBed>0. && gritResolvePx<1.){
              quartz=textureSampleGrad(sandTex,linRepSmp,p*18.1+vec2f(.29,.63),22,
                                     filmDx*18.1,filmDy*18.1);
            }
            let quartzWeight=detail*fineBed;
            let bank=.45+.24*gritPocket+.15*deposit;
            let small=1.-smoothstep(.004,.013,footprint);
            let weights=vec3f(bank,.82*small,.92*near)*detail
                       *mix(vec3f(1.),vec3f(.19,.23,.56),fineBed);
            // Centre both quantities on the mean of the 512² bake. A
            // footprint crossing many grains keeps the base exposure.
            var value=dot(weights,vec3f(cluster.b,shard.b,dust.b)-.454)+quartzWeight*(quartz.b-.454);
            var lift=dot(weights,vec3f(cluster.a,shard.a,dust.a)-.453)+quartzWeight*(quartz.a-.453);
            var tilt=transpose(chips)*(cluster.rg-.5)*weights.x
                    +transpose(turn)*(shard.rg-.5)*weights.y
                    +transpose(micro)*(dust.rg-.5)*weights.z
                    +(quartz.rg-.5)*(1.23*quartzWeight);
            // Bound the oblique ray and let the filtered fields take over
            // before the bed projects to less than a pixel. Compute mip
            // widths on the original surface, never across occlusion edges.
            if(gritResolvePx>0. && resolve<1.){
              let eye=normalize(camPos-i.wPos);
              let texels=f32(textureDimensions(sandTex,0).x);
              let lod=log2(max(vec2f(1.),vec2f(8.47,2.68)*(.60*radius*texels)));
              let depth=.00174*(1.-.24*wash);
              let eyeSpan=eye.xz*(depth/max(.30,dot(Ng,eye)));
              let rise=.56*dust.a+.44*shard.a-.453;
              let hit=p+rise*eyeSpan;
              let face=gritSurface(hit,lod);
              let ray=sunDir.xz*(depth/max(.21,dot(Ng,sunDir)));
              if(grainShadow!=0. && resolved<1.){
                let wall=gritSurface(hit+.34*ray,lod).a;
                grainSun=1.-.74*gritResolvePx*smoothstep(.20,.47,wall-face.a);
              }
              grainSky=1.-.41*gritResolvePx*(1.-smoothstep(.12,.48,face.a));
              value=mix(value,face.b,gritResolvePx);
              lift=mix(lift,face.a-.453,gritResolvePx);
              tilt=mix(tilt,face.rg*.78,gritResolvePx);
            }
            if(resolve>0.){
              let eye=normalize(camPos-i.wPos);
              let texels=f32(textureDimensions(sandTex,0).x);
              let lod=log2(max(vec2f(1.),vec2f(18.1,8.47)*(.91*radius*texels)));
              let depth=.00063*(1.-.17*wash);
              let eyeSpan=eye.xz*(depth/max(.22,dot(Ng,eye)));
              let hit=grainHit(p,eyeSpan,lod);
              let face=grainSurface(hit,lod);
              let ray=sunDir.xz*(depth/max(.19,dot(Ng,sunDir)));
              if(grainShadow!=0. && resolved<1.){
                let blocked=grainShade(hit,face.a,ray,lod);
                grainSun=mix(grainSun,1.-.79*blocked,resolve);
              }
              grainSky=mix(grainSky,1.-.46*(1.-smoothstep(.06,.46,face.a)),resolve);
              value=mix(value,face.b-.454,resolve);
              lift=mix(lift,face.a-.445,resolve);
              tilt=mix(tilt,face.rg*.68,resolve);
            }
            // Retain the broad colour and bedding of the old plate, but
            // use the new relief for cavities, moving highlights and
            // differential drainage instead of painting them into albedo.
            let recess=clamp((.42-.08*fineBed)*lift,-.32,.16);
            let tone=clamp(1.+(1.33+.15*fineBed)*value+recess,.34,1.47);
            let vitreous=smoothstep(.08,.34,value+.32*lift);
            let mineralTint=vec3f(1.)+vec3f(-.092,.025,.31)*value;
            albedo=min(vec3f(.98),albedo*tone*mineralTint);
            let facing=tilt*(1.52-.35*wash);
            N=normalize(N+vec3f(facing.x,0.,facing.y));
            rough=clamp(rough-(.23+.22*fineBed)*vitreous+.07*max(-lift,0.),.285,1.);
            // Clear inclusions soften the falloff on the side facing
            // away from the light. The small, polished cleavage face
            // reflects the actual sun and sky through the terrain BRDF.
            let clearTip=smoothstep(.11,.30,value+.21*lift)*gritResolvePx;
            let transmitted=clearTip*(1.-smoothstep(.10,.91,dot(N,sunDir)));
            albedo=mix(albedo,vec3f(.85,.82,.73),.36*transmitted);
            rough=mix(rough,.213+.073*wash+.088*(1.-fineBed),clearTip);
            grainPeak=gritResolvePx*smoothstep(.014,.25,lift);
            settling-=.32*lift;
              if(resolved>0.){
                // Pitch in metres. Retain the fine sediment between
                // larger quartz, basalt and shell grains.
                let pitch=.00119;
                let axes=mat2x2f(vec2f(.8,.6),vec2f(-.6,.8));
                let start=(axes*p)/pitch;
                let slope=(axes*eye.xz)/cosine;
                let grain=intersectSand(start,slope,0.);
                let height=grain.height;
                let occupation=resolved*smoothstep(.008,.101,height);
                let offset=eye*(pitch*height*resolved/cosine);
                depthOut=mineralZ(i.clip,offset);
                // Trace from the same surface point along the sun. The
                // supporting plane is the common ray origin for both
                // intersections. This also shades the exposed gaps.
                let lightCos=dot(grainPlane,sunDir);
                let light=(axes*sunDir.xz)/max(.51,lightCos);
                var shade=0.;
                if(grainShadow!=0. && lightCos>.51 && height<.427){
                  let shadowHit=intersectSand(start+(slope-light)*height,light,height+.027);
                  shade=smoothstep(.028,.23,shadowHit.height-height)
                         *smoothstep(.51,.65,lightCos);
                }
                let side=transpose(axes)*grain.gradient.xz;
                let gn=normalize(vec3f(side.x,0.,side.y)+grainPlane*grain.gradient.y);
                let dark=1.-smoothstep(.018,.077,grain.tint);
                let pale=smoothstep(.76,.97,grain.tint);
                let amber=smoothstep(.1,.23,grain.tint)*(1.-smoothstep(.24,.43,grain.tint));
                let shell=clamp(.80+.39*grain.tint-.47*dark+.20*pale,.29,1.38);
                // Millimetre contacts receive sky even under occlusion.
                // Use a softened normal for scattering through the grain
                // while the geometrical normal retains its outline.
                let crystal=normalize(gn+grainPlane*(.46-.28*grain.facet));
                let litTip=smoothstep(.03,.37,height);
                let stain=vec3f(1.)+vec3f(.13,-.075,-.17)*amber+vec3f(-.10,.041,.18)*dark;
                let mineralBase=min(vec3f(.96),coarseSand*shell*stain+vec3f(.07,.10,.15)*pale);
                let exposedGrain=occupation*(.90-.10*wash);
                albedo=mix(albedo,mineralBase,exposedGrain);
                N=normalize(mix(N,crystal,exposedGrain));
                // Only a subset of fresh cleavage planes reflect a clear
                // highlight. Broaden their lobe with the projected texel
                // footprint so a receding glint cannot become a firefly.
                let polished=grain.facet*smoothstep(.33,.80,grain.tint);
                let blur=smoothstep(.00013,.00069,radius);
                let crystalRough=.61-.14*pale-.084*wash;
                rough=mix(rough,mix(crystalRough,.194+.25*blur,polished),exposedGrain);
                grainSun=mix(grainSun,1.-(.75-.19*wash)*shade,resolved);
                grainSky=mix(grainSky,.69+.31*litTip,resolved);
                // Raised grains dry first. Recesses stay filled with water
                // between waves, yielding a fragmented glancing reflection.
                settling+=.55*resolved*(.14-height);
                grainPeak=max(grainPeak,resolved*litTip);
                let rim=1.-abs(dot(gn,eye));
                albedo+=exposedGrain*pale*rim*rim*vec3f(.086,.071,.049);
              }

          }
        }
        shingle = 1.0 - pebbleAO(i.wPos.xz, px);
        albedo *= 1.0 - shingle;
        dampHeight -= 0.091 * shingle;
        if (hgt > 0.5) { albedo *= groveAO(i.wPos.xz, false); }
      }
    }

    // At depth the sand is fully saturated and lit by the refracted sun.
    // Its water/mineral interface has very low specular contrast. Treat it
    // as diffuse, retaining the ripples, caustics, skylight and direct shadows.
    if (COAST_BED || (surfaceMode() == 0u && wdepth >= 0.8)) {
      let path = wdepth * (0.6 / max(-rsun.y, 0.1) + 0.4);
      let bed = albedo * .6 * exp(-absorption * path);
      let sky = textureSampleLevel(skyIrrCube, linClampSmp, N, 0.0).rgb;
      let shade = bedLightAt(vec3f(entry.x, 0.05, entry.y),wdepth);
      let flux = coastCaustic(entry, wdepth, causticLod, i.vCol.gb);
      let strength = u_w.foamTintCaustic.w * mix(0.85, 0.34, smoothstep(1.4, 9.0, wdepth));
      let focus = max(0.0, mix(1.0, flux, strength));
      let transmitted = 0.98 * (1.0 - pow(1.0 - max(sunDir.y, 0.0), 5.0));
      let light = sunColor * (shade * transmitted * focus * max(dot(N, -rsun), 0.0));
      return SandDepth(vec4f(bed * (sky * (.9*coveLight(i.wPos.xz,fwXZ)) + light), 1.0),depthOut);
    }
    var sw = vec4f(runoff.x, 0.0, runoff.z, 0.0);
    if (!useRunoff) { sw = evalSwash(i.wPos.xz, hgt, camPos.xz); }
    var history = vec4f(0.0);
    if (surfaceMode() == 0u && (COAST_MAIN || u_w.rockParams.w >= 0.0)) { history = coastalSample(i.wPos.xz); }
    let wick = select(vec2f(0.083, 0.27 + 0.12 * n1), vec2f(0.12, 0.43 + 0.2 * n1), surfaceMode() == 1u);
    let wet = max(max(1.0 - smoothstep(wick.x, wick.y, dampHeight - 0.095 * sw.w), sw.z), history.z);
    let darkening = select(vec3f(.525,.453,.381), vec3f(0.59, 0.61, 0.63), surfaceMode() == 1u);
    albedo *= mix(vec3f(1.0), mix(darkening, vec3f(0.6), smoothstep(0.0, -0.8, hgt)), wet);
    let film = smoothstep(0.0, 0.032 + 0.035 * n1, sw.x) * smoothstep(-0.05, 0.05, hgt);
    albedo *= mix(vec3f(1.0), vec3f(0.9, 0.97, 0.97), smoothstep(0.0, 0.06, sw.x) * film);
    if (sw.y > 0.0) {
      // The landward fringe is a layer of stranded bubbles, left on the
      // sand as the sheet recedes. Match the relief used on the sea.
      let fringe = textureSampleGrad(sandTex, linRepSmp, i.wPos.xz * 0.38, 1, filmDx * 0.38, filmDy * 0.38);

      let strandFilm=fringe.r+.78*(fringe.r-fringe.g);
      let lace=smoothstep(.65-.37*sw.y,.89-.34*sw.y,strandFilm+.27*settling);
      let foamBed = mix(vec3f(0.39,0.45,0.46), vec3f(0.92,0.93,0.91), fringe.g);

      let stranded=min(1.,1.4*sw.y)*lace*(.83-.54*smoothstep(.001,.027,sw.x));
      // Stranded film sits still in tiny hollows while the wash slides
      // away. Shade the raised rims from the same signed wall gradients.
      let rimFacing=clamp(.55+2.5*dot(fringe.ba-.5,sunDir.xz),0.,1.);
      albedo=mix(albedo,foamBed*(.66+.51*rimFacing),stranded);
    }
    let drying = smoothstep(0.46, 0.99, history.z) * smoothstep(-0.15, 0.0, hgt);
    varnish = max(film, drying) * smoothstep(-0.08, 0.02, hgt);
    if (surfaceMode() == 0u) {
      // Saturated grains darken first. A much thinner layer of free water
      // reflects the sky after the wave recedes. Drain that film from high
      // points first, retaining short streaks in rills and by buried stones.
      let basin = clamp(0.51 + 1.42 * settling + 0.54 * shingle, 0.0, 1.0);
      // Drain projections first. The moisture record lasts several
      // seconds, while a continuous reflective film survives far less.
      let fresh=smoothstep(.773,.997,max(history.z,sw.z)+.16*(basin-.5));
      let edge = 1.0 - smoothstep(0.024, 0.175, dampHeight);
      // The last thin film survives in the dark troughs. Exposed crests
      // regain their roughness as soon as the water drains through them.
      let glaze = max(fresh, edge * (0.22 + 0.75 * basin));
      // The rendered wave supplies its own interface. Attenuate the bed's
      // specular lobe by local water thickness rather than a sea-level cut.
      let covered = smoothstep(0.003, 0.061, max(sw.x, -hgt));
      varnish = glaze * (1.0 - covered);
      let dampRoughness = mix(rough, 0.39 - 0.14 * basin, wet*(1.-.75*grainPeak));
      rough = mix(mix(dampRoughness, 0.113, glaze), 0.69, covered);
      N = normalize(mix(N, Ng, glaze * flat_ * (.83-.54*grainPeak*(1.-covered))));
      albedo *= (1.0 - 0.40 * sw.w) * (1.0 - 0.34 * varnish);
    } else {
      // The new sheet catches the sky. A damp surface below it keeps more
      // of its mineral roughness once the last rivulets have drained.
      varnish *= 0.58;
      rough = mix(mineralRough,.24 + .15 * mineralRough, wet) + .06 * (1. - flat_) - .095 * film;
      N = normalize(mix(N, Ng, 0.33 * film));
    }
  }

  // Underwater absorption & direct sun (oblique reflection plane clips y < 0, so skip underwater branch when isRefl!)
  if (wdepth > 0.0) {
    let sunPath = wdepth / max(-rsun.y, 0.1);
    albedo *= exp(-absorption * (sunPath * 0.6 + wdepth * 0.4));
  }
  if (surfaceMode() == 1u) {
    albedo *= i.vCol.r;
    if (useRunoff) {
      // White water bridges small cavities instead of inheriting rock AO.
      albedo = mix(albedo, mix(u_w.foamTintCaustic.rgb, vec3f(0.94), 0.69), runoff.y);
      rough = mix(rough, 0.52, runoff.y);
      varnish *= 1.0 - runoff.y;
    }
  }
  rough = min(max(rough, 0.045) + geoRough, 1.0);

  let under = select(smoothstep(0.05, -0.25, hgt), 0.0, isRefl);
  var shadowAt = i.wPos + Ng * 0.04;
  var L = sunDir;
  var directSun = sunColor * PI; // matches DirectionalLight intensity = PI * sunColor
  if (under > 0.0) {
    let viaSurface = rsun.y < -0.05 && under > 0.5;
    if (viaSurface) {
      shadowAt = vec3f(i.wPos.x - rsun.x / rsun.y * hgt, 0.05, i.wPos.z - rsun.z / rsun.y * hgt);
    }
    L = normalize(mix(sunDir, -rsun, under));
    let Ft = 0.02 + 0.98 * pow(1.0 - max(sunDir.y, 0.0), 5.0);
    directSun *= 1.0 - Ft * under;
  }

  // Standard PBR GGX + Hillaire sky cubemap IBL (envMapIntensity = 0.9)
  // Gate shadow + caustics strictly inside NoL > 0 (saves 4K shadow + caustic taps on all back-facing pixels!)
  let V = normalize(camPos - i.wPos);
  let NoV = max(dot(N, V), 1e-4);
  // Back-lit fronds transmit part of the light through their thin blades.
  let nl = dot(N, L);
  let NoL = max(nl, select(0.0, 0.16 - 0.47 * nl, surfaceMode() == 3u && albedo.g > albedo.r));
  // Under water the refractive-index contrast of a quartz pebble against
  // its surroundings falls to about 0.5% reflectance at normal incidence.
  let dielectric = select(jetDielectric, mix(0.04, 0.005, under), surfaceMode() == 7u);
  let F0 = mix(vec3f(dielectric), albedo, metal);
  var directDiff = vec3f(0.0);
  var directSpec = vec3f(0.0);
  if (NoL > 0.0) {
    var shadow=grainShadow;
    if (shadow<0.) { shadow=sampleCombinedShadow(shadowAt); }
    if (surfaceMode()==3u && i.jetLocal.z>39.) { shadow = .18+.82*shadow; }
    if (shadow > 0.001) {
      directSun *= shadow*grainSun;
      var causticMul = 1.0;
      if (wdepth > 0.0 && rsun.y < -0.05) {
        let c = coastCaustic(entry, wdepth, causticLod, i.vCol.gb);
        let cs = u_w.foamTintCaustic.w * mix(0.94, 0.62, smoothstep(1.5, 6.0, wdepth)) * smoothstep(0.0, 0.36, wdepth);
        causticMul = max(mix(1.0, c, cs), 0.0);
      }
      let a = max(rough * rough, 0.0025);
      let a2 = a * a;
      let H = normalize(V + L);
      let NoH = max(dot(N, H), 0.0);
      let VoH = max(dot(V, H), 0.0);
      let denom = NoH * NoH * (a2 - 1.0) + 1.0;
      let D = a2 / max(PI * denom * denom, 1e-7);
      let vis = 0.5 / max(NoL * sqrt(NoV * NoV * (1.0 - a2) + a2) + NoV * sqrt(NoL * NoL * (1.0 - a2) + a2), 1e-5);
      let F = F0 + (vec3f(1.0) - F0) * pow(1.0 - VoH, 5.0);
      directDiff = (1.0 - metal) * albedo * (1.0 / PI) * directSun * NoL * causticMul;
      directSpec = F * (D * vis) * directSun * NoL;
      if (surfaceMode() == 3u) {
        // Resolve the silver fringe into scattered highlights from the
        // small folds. The sun only reflects from the illuminated face.
        directSpec *= smoothstep(0.0, 0.19, nl) * (0.24 + 0.57 * smoothstep(0.0, 0.54, NoV));
      }
    }
  }

  // Exact Three.js MeshStandardMaterial PMREM IBL (RE_IndirectSpecular_Physical + Fdez-Aguera multiscattering)
  let r2 = rough * rough;
  let r4 = r2 * r2;
  let R = normalize(mix(reflect(-V, N), N, r4));
  let envScale = select(0.9, 1.0, surfaceMode() == 2u);
  // Recessed folds get less skylight. Direct sunlight uses the shadow map.
  
  var skyVisibility = 1.;
  if (surfaceMode() == 0u) { skyVisibility = i.vCol.r * grainSky * coveLight(i.wPos.xz,fwXZ); }
  
  if (surfaceMode()==1u) {
    skyVisibility = mix(.53,1.,saturate(i.vCol.r));
  } else if (surfaceMode()==5u) {
    let span = saturate((i.wPos.z-124.)/35.1);
    let underDeck = 1.65+1.28*span-hgt;
    let overlap = smoothstep(.06,.29,underDeck)*(1.-smoothstep(.54,2.67,underDeck));
    skyVisibility = 1.-overlap*(.25+.22*saturate(.5+.5*N.y));
  } else if (surfaceMode()==3u) {
    let clearance = smoothstep(-.1,1.8,hgt);
    skyVisibility = .74+.26*clearance;
  }
  let envDiff = textureSampleLevel(skyIrrCube, linClampSmp, N, 0.0).rgb * (envScale * skyVisibility);
  var envSpec = textureSampleLevel(skyPrefCube, linClampSmp, R, rough * 4.0).rgb * envScale;
  if (surfaceMode() == 5u && metal > .42) {
    let polished = 1. - smoothstep(.16,.42,rough);
    let angular = textureSampleLevel(skyCube,linClampSmp,R,2.65+rough*6.).rgb;
    let colourBelow = u_w.scatterGlint.xyz * (envDiff + sunColor * max(sunDir.y,0.));
    let shoreLight = mix(angular, colourBelow, .64 * smoothstep(.015,.39,-R.y));
    envSpec = mix(envSpec, shoreLight, polished);
  }
  if (surfaceMode() == 6u) {
    // Glazing and clear enamel resolve the actual cloud field. The sky
    // cube also includes sea Fresnel below the horizon. Retain that sweep
    // of light on the visor as the rider banks through a turn.
    // On the curved visor the reflected ray turns twice as fast as the
    // normal. Filter at least that much of the 1024-pixel cube face.
    let visor = i.jetLocal.y > 1.22 && metal > 0.5 && metal < 0.9;
    let span = jetPixelHeight * VISOR_CURVATURE * f32(textureDimensions(skyCube, 0).x);
    let mip = max(2.2 + 6.4 * rough, select(0.0, log2(max(1.0, span)), visor));
    let angular = textureSampleLevel(skyCube, linClampSmp, R, mip).rgb;
    let crisp = 1.0 - smoothstep(0.13, 0.42, rough);
    envSpec = mix(envSpec, angular, crisp);
    let bounce = u_w.scatterGlint.rgb * (envDiff + sunColor * max(sunDir.y, 0.0));
    
    let ocean = smoothstep(-.16,.36,-R.y);
    let wetSide = bounce + sunColor*(.017*max(0.,sunDir.y));
    envSpec = mix(envSpec,wetSide,.42*crisp*ocean)+.29*ocean*bounce;
    if (visor) {
      let film = mix(vec3f(.64,1.14,1.28),vec3f(1.46,1.16,.77),smoothstep(.18,.74,1.-NoV));
      envSpec *= film*(1.13-.47*ocean);
    }
  }
  if (surfaceMode() == 3u) { envSpec *= 0.46 + 0.54 * smoothstep(0.0, 0.58, NoV); }
  let fab = brdfEnvAB(rough, NoV);
  let ess = fab.x + fab.y;
  let ems = 1.0 - ess;
  // Dielectric multiscattering (F0 set by the surface finish)
  let fssD = vec3f(dielectric * fab.x + fab.y);
  let favgD = vec3f(dielectric + (1.0 - dielectric) * 0.047619);
  let fmsD = fssD * favgD / max(vec3f(1.0) - ems * favgD, vec3f(1e-4));
  let msD = fmsD * ems;
  // Metallic multiscattering (F0 = albedo)
  let fssM = albedo * fab.x + vec3f(fab.y);
  let favgM = albedo + (vec3f(1.0) - albedo) * 0.047619;
  let fmsM = fssM * favgM / max(vec3f(1.0) - ems * favgM, vec3f(1e-4));
  let msM = fmsM * ems;
  let singleScatter = mix(fssD, fssM, metal);
  let multiScatter = mix(msD, msM, metal);
  let totalScatterD = fssD + msD;
  
  // A reflection directed into the receiving surface is occluded.
  // Widen the response for rough materials and for the sand's thin film.
  if (surfaceMode()==0u || surfaceMode()==1u || surfaceMode()==5u) {
    let horizon = saturate(.64+dot(R,Ng));
    envSpec *= mix(horizon,1.,rough) * (.24+.76*skyVisibility);
  }
  let indirectSpec = envSpec * singleScatter + envDiff * multiScatter;
  let indirectDiff = albedo * (1.0 - metal) * (vec3f(1.0) - totalScatterD) * envDiff;
  let indirect = indirectSpec + indirectDiff;

  var outgoing = directDiff + directSpec + indirect;
  if (surfaceMode() == 6u) {
    // Soft return from sunlit shallows on the shaded planes of the hull
    // and a narrow grazing sheen on the woven rescue vest and wetsuit.
    let sea = u_w.scatterGlint.rgb * sunColor * max(sunDir.y, 0.0);
    outgoing += albedo * sea * (1.0 - N.y) * (1.0 - metal) * 0.57;
    if (jetSheen > 0.0) {
      let rim = 1.0 - min(NoV, 1.0);
      let fibres = mix(vec3f(1.0), sqrt(albedo), 0.34);
      
      // Retroreflective nylon lights up on a glancing fold. Its broad
      // response falls away smoothly on the wet panel and in shadow.
      let nap = saturate(dot(L,V)*.5+.5);
      outgoing += (envDiff+1.14*directDiff*nap) * fibres * (1.54*jetSheen*rim*rim);
    }
  }
  if (surfaceMode() == 1u) {
    // Sunlit sand returns warm light to the landward planes of low rocks.
    // The same hemisphere on the seaward side sees blue-green shallows.
    // Keep the equilibrated light out of cavities and submerged surfaces.
    let facing = smoothstep(-0.48, 0.68, dot(Ng.xz, u_w.shoreParams.zw));
    let ground = mix(vec3f(0.070, 0.158, 0.149), vec3f(0.54, 0.435, 0.31), facing);
    let horizon = 0.5 - 0.5 * N.y;
    let clearance = smoothstep(-0.02, 0.42, hgt) * (1.0 - smoothstep(2.8, 6.0, hgt));
    outgoing += albedo * ground * sunColor * (max(sunDir.y, 0.0) * clearance * horizon * 0.76);
  }
  if (surfaceMode() == 5u || surfaceMode() == 1u) {
    // Diffuse return from the bright seabed reaches shaded walls and the
    // undersides of shelves. It is already attenuated along the sun path.
    outgoing += under * (0.10 + 0.20 * (1.0 - flat_)) * albedo * sunColor *
                vec3f(0.76, 0.91, 0.83) * max(sunDir.y, 0.0);
  }
  if (varnish > 0.0 && !isRefl) {
    let fresnel = 0.021 + 0.979 * pow(1.0 - min(NoV, 1.0), 5.0);
    var filmLight = envSpec;
    if (surfaceMode() == 0u && u_w.underFlags.w > 0.5) {
      // The mirror eye sits below sea level. For the raised strand,
      // project a direction from that eye so the film never samples
      // the underside of its own bed. Break the image up on sand ridges.
      let ray = reflect(-V, normalize(mix(vec3f(0.,1.,0.), N, .32)));
      let clip = u_w.reflMatrix * vec4f(ray, 0.);
      let uv = clip.xy / max(clip.w, .001);
      let rim = abs(uv - .5);
      let weight = (1. - smoothstep(.45, .5, max(rim.x, rim.y)))
                 * smoothstep(.0, .12, ray.y) * (1. - smoothstep(.14, .38, hgt));
      let reflected = textureSampleLevel(bedDetail, linClampSmp, uv, 1.35 + 3.8 * rough);
      filmLight += (weight * planarFade(u_w.camPosTime.y)) * (reflected.rgb - reflected.a * envSpec);
    }
    let waterFilm = select(0.58, 0.96, surfaceMode() == 0u);
    outgoing = mix(outgoing, filmLight + directSpec, waterFilm * varnish * fresnel);
  }

  // Share the marine layer with the water, using the mirrored eye for
  // reflected headlands. A higher ridge spends less of its path in mist.
  let toW = i.wPos - camPos;
  let dist = length(toW);
  let fdir = toW / max(dist, 1e-4);
  let pathDensity = ridgeDensity(hgt);
  let fogAmt = marineMist(dist, pathDensity);
  let skyLight = textureSampleLevel(skyCube, linClampSmp, vec3f(0.0, 1.0, 0.0), u_w.absorptionSkyLod.w).rgb;
  // Long paths through the marine layer get a cool skylight return.
  // Sand bounce warms the underside of the shaded pier and low fronds.
  let seaDay = smoothstep(.08,.42,sunDir.y);
  if (surfaceMode() == 3u || surfaceMode() == 5u) {
    let shadeReturn = (1. - smoothstep(.0, .72, nl)) * (1. - smoothstep(1.5, 14., hgt));
    
    // Low fronds and the beach end of the pier catch warm bounce from
    // the beach. Return cooler light higher up the seaward timbers.
    let shore = smoothstep(130.,142.,i.wPos.z);
    let bounced = mix(vec3f(.083,.065,.032),vec3f(.023,.071,.079),shore);
    outgoing += albedo * sunColor * bounced * seaDay * shadeReturn * (1. - under) * skyVisibility;
  }
  let mist = marineLight(fdir, sunDir, sunColor, skyLight);
  // Keep contrast on the first line of palms. Moisture still accumulates
  // along long sight lines over the bay, below the distant ridges.
  let lowHaze = seaDay * smoothstep(61., 190., dist) * (1. - smoothstep(18., 85., hgt));
  outgoing = mix(outgoing, mist * mix(vec3f(1.), vec3f(.86,1.08,1.28), lowHaze),
                 min(1., fogAmt * (1. - .13 * seaDay + .46 * lowHaze)));

  return SandDepth(vec4f(max(outgoing, vec3f(0.0)), 1.0),depthOut);
}
