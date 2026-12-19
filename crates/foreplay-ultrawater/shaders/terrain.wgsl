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
@group(0) @binding(18) var sandTex: texture_2d<f32>;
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
    return 1.0 - select(contact, occlusion, lagoon) * fade;
  }
  let reef = p.y > 200.0;
  let centre = select(vec2f(18, 165), vec2f(0, 243), reef);
  // Underwater illumination enters obliquely. Shift the centre of the soft
  // contact slightly away from the sun, by less than half a texel.
  let uv = (p + 0.022 * u_w.sunDirBias.xz - centre) / 12.0 + 0.5;
  if (any(uv <= vec2f(0.0)) || any(uv >= vec2f(1.0))) { return 1.0; }
  return 1.0 - textureSampleLevel(rockField, linClampSmp, uv, select(2, 3, reef), 0.0).a;
}


fn groveAO(p: vec2f, bank: bool) -> f32 {
  let strip = select(vec4f(-50.8, 112, 25.4, 16), vec4f(-19, 4, 38, 19), bank);
  let q = (p - strip.xy) / strip.zw;
  let along = select(q, q.yx, bank);
  if (any(along < vec2f(0.0)) || any(along >= vec2f(4.0, 1.0))) { return 1.0; }
  let origin = vec2f(1.0, select(1.0, 129.0, bank));
  let uv = (origin + fract(q) * vec2f(254.0, 126.0)) / 256.0;
  return 1.0 - textureSampleLevel(rockField, linClampSmp, uv, 5, 0.0)[u32(along.x)];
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
};

@vertex
fn vs_terrain(v: TerIn, @builtin(instance_index) ii: u32, @builtin(vertex_index) vi: u32) -> TerOut {
  var wp = v.pos;
  var wn = v.norm;
  var col = v.col;
  if (surfaceMode() == 4u) {
    // Negative red marks flexible seagrass. Keep its base rooted in the sand.
    if (col.r < 0.0) {
      col.r = -col.r;
      let flow = 1.85 * u_w.camPosTime.w + dot(wp.xz, vec2f(1.25, 0.7)) + wp.y;
      wp.x += 0.056 * sin(flow);
      wp.z += 0.022 * cos(0.77 * flow);
    }
  } else if (surfaceMode() != 0u && surfaceMode() != 5u && surfaceMode() < 7u) {
    var m = models[u_draw.baseInst + ii];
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
      wp.x += gust * clamp(v.pos.y * 0.013, 0.0, 0.2);
      col *= 0.78 + 0.43 * fract(phase);
    }
    if (surfaceMode() == 1u && !COAST_MAIN && u_w.rockParams.w < 0.0) {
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
  if (surfaceMode() == 0u && (COAST_MAIN || u_w.rockParams.w >= 0.0) && (COAST_MAIN || u_cam.eyeFlags.w < 0.5) &&
      u_w.shoreWave.x > 0.0 && v.col.g > 0.5) {
    // The offshore phase and amplitude envelopes vary over tens of metres.
    // Interpolate those two slow terms across the sand triangles in the
    // spare colour channels. Keep travel time and crests per fragment.
    let sunRay = refract(-u_w.sunDirBias.xyz, vec3f(0.0, 1.0, 0.0), 1.0 / 1.33);
    let entry = wp.xz + sunRay.xz / min(sunRay.y, -0.05) * max(-wp.y, 0.0);
    col = vec3f(col.r, shoreNoisePhase(entry), shoreGroup(entry));
  }
  if (!COAST_MAIN && u_cam.eyeFlags.w > 0.5) { vp = u_cam.viewProj; }
  return TerOut(vp * vec4f(wp, 1.0), wp, wn, col, select(vec3f(0.0), v.pos, surfaceMode() == 6u), col);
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
  let head = min(amplitude, 0.42 * min(max(-sh.x, 0.0), surf) + 0.035);
  let omega = sqrt(9.81 * TWO_PI / u_w.shoreWave.y) * u_w.shoreWave.z;
  let k = omega * inverseSqrt(9.81 * clamp(-sh.x, 0.42, 14.0));
  let offset = shoreNoisePhase(e) - rockPhaseLag(e, sh.x);
  let t = u_w.camPosTime.w;
  let phase = omega * (tr.x + t) + offset - 2.0 * k * gap;
  let secondary = (phase - offset) * inverseSqrt(0.61) + offset * 1.37 + 2.1;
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
  if (!COAST_MAIN && u_w.rockParams.w < 0.0) { return vec4f(0.0); }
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
    let wick = 1.0 - smoothstep(0.0, max(0.036, 0.5 * reach), hgt - reach);
    return vec4f(0.0, 0.0, 0.5 * wick * supply, contact);
  }
  let s = S.s;
  var eta = R * swashLevel(s);
  eta *= mix(up, 1.0, smoothstep(0.25, 0.45, s));
  let th = eta - hgt;
  let aa = 0.005 + 5e-5 * distance(xz, camXZ);
  var edge = select(
    0.3 * smoothstep(0.0, 0.03, th) * (1.0 - smoothstep(0.35, 0.6, s)),
    smoothstep(-aa, aa, th) * (1.0 - smoothstep(0.0, 0.06 + aa, th)),
    s < 0.35
  );
  edge = max(edge, rk.y * smoothstep(0.0, 0.02, th) * (1.0 - smoothstep(0.15, 0.55, s)));
  let sPass = 0.3 + 0.7 * acos(clamp(hgt / R, 0.0, 1.0)) / 1.5708;
  let dry = select(s + 1.0 - sPass, s - sPass, s >= sPass) * TWO_PI / max(S.w, 1e-4);
  // Blend the edge of the wetted footprint. With a hard cut at R even
  // a tiny change in wave group could flip a whole patch from wet to dry.
  let moisture = mix(exp(-dry / 5.0), 1.0, smoothstep(-aa, aa, th));
  let retained = mix(0.5, moisture, smoothstep(0.0, 0.033, reach - hgt));
  return vec4f(vec3f(max(th, 0.0), edge, retained) * supply, contact);
}

fn brdfEnvAB(rg: f32, nv: f32) -> vec2f {
  let r = rg * vec4f(-1.0, -0.0275, -0.572, 0.022) + vec4f(1.0, 0.0425, 1.04, -0.04);
  let a = min(r.x * r.x, exp2(-9.28 * nv)) * r.x + r.y;
  return vec2f(-1.04, 1.04) * a + r.zw;
}

// Close canyon walls, gravel bars and vegetation share a much smaller
// lighting path. There is no tidal history or ocean shoreline inland.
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
    let uv = (p.xz + p.y * vec2f(0.67, -0.82)) * 0.9;
    let mottling = textureSample(strataTex, linRepSmp, uv);
    color *= vec3f(0.81,0.75,0.64) * (0.49 + mottling.b * 1.08);
    ambient = 0.63 + 0.18 * smoothstep(1.0, 7.0, p.y);
  } else {
    let flat = smoothstep(0.51,0.94,Ng.y);
    let stream = select(0.0, i.vCol.b, surfaceMode() == 0u);
    var jointPos = p;
    var wall = 0.0;
    var flute = 0.0;
    if (surfaceMode() == 0u || surfaceMode() == 8u) {
      // Bend the broad fracture network across both the canyon and its
      // projecting slabs. Keep the fine mineral grain in true metre space.
      wall = smoothstep(1.8,6.2,p.y) * (1.0 - flat) * (1.0 - stream);
      let fold = sin(vec2f(dot(p,vec3f(.253,.364,-.207)), dot(p,vec3f(.71,.057,.493))));
      jointPos += wall * vec3f(.83 * fold.x, .61 * fold.y - .32 * fold.x, -.74 * fold.x);
      flute = fold.y + .29 * fold.x;
    }
    let base = stoneDetail(jointPos * vec3f(0.094, 0.14, 0.094), Ng);
    let rock = stoneDetail(p * vec3f(0.43,0.72,0.43) + vec3f(0.36,0.06,0.17), Ng);
    let blotch = textureSample(strataTex, linRepSmp, vec2f(p.x + 0.6 * p.z, p.y + 0.15 * p.z) * 0.031);
    let cracks = max(base.g, 0.78 * rock.g);
    let oxide = smoothstep(0.31,0.69,base.r * 0.58 + 0.3 * blotch.r + rock.b * 0.12);
    let stone = mix(vec3f(0.046,0.053,0.052), vec3f(0.27,0.219,0.146), oxide);
    let ledges = 0.5 * flat + base.b * 0.69 + 0.34 * blotch.b + 0.17 * cracks;
    let boulder = surfaceMode() == 1u;
    let waterline = select(p.y, i.vCol.g + .12 * (base.r - .5), boulder && p.z < .45 && p.y > 11.);
    let damp = 1.0 - smoothstep(1.0, 14.0, length(vec2f(max(abs(p.x) - 3.0,0.0), p.z)));
    let growth = smoothstep(0.5,0.77,ledges + 0.14 * damp + 0.32 * (rock.r - 0.5))
               * smoothstep(-0.1,1.2,p.y + base.r - 0.6) * (1.0 - smoothstep(24.0,48.0,p.y))
               * (1.0 - .96 * stream);
    let moss = mix(vec3f(0.009,0.024,0.007),vec3f(0.104,0.168,0.041),smoothstep(0.31,0.78,rock.b + 0.35 * (base.r-0.5)));
    let cavity = clamp(0.17 + base.r * 1.04 + 0.63 * rock.r + 0.38 * (rock.b - 0.5) - 0.76 * cracks,0.17,1.49);
    color = mix(stone, moss, growth) * cavity;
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
      color = mix(stained, moss, lichen) * cavity * (0.61 + .6 * i.vCol.r);
    }
    color *= 1.0 - 0.43 * wet;
    // Subpixel pits contribute to roughness as they recede. Reconstructing
    // their normals from a single screen derivative creates checkerboard
    // highlights, particularly on wet boulders seen across the gorge.
    let nearDetail = 1.0 - smoothstep(4.0, 32.0, dist);
    // Keep mineral speckle in the colour. Its high frequencies become
    // square glints when differentiated in 2x2 shading groups.
    var bump = (base.r * 0.133 - 0.041 * base.g) * (.69 + .31 * nearDetail)
             + (0.008 + 0.018 * nearDetail) * (rock.r + .28 * rock.g);
    if (!mirror) {
      // This is the fine grit between the larger, individually modelled stones.
      let uv = p.xz * 0.86 + 0.018 * blotch.rb;
      let dx = dpdx(uv); let dy = dpdy(uv);
      let bar = flat * max(stream * .76, 1.0 - smoothstep(-0.02,1.14,p.y + 0.54 * (base.r - 0.5)));
      if (!boulder && bar > 0.001) {
        let chips = textureSampleGrad(bedDetail,linRepSmp,uv,dx,dy);
        let gravel = mix(vec3f(0.157,0.144,0.117),vec3f(0.61,0.46,0.27),base.r) * (0.48 + rock.r);
        let grit = mix(vec3f(0.25,0.25,0.23),vec3f(0.77,0.65,0.44),blotch.r) * (chips.b + 0.07);
        color = mix(color, mix(gravel,grit,0.45 * chips.a) * (1.0 - wet * 0.34),bar);
        bump *= 1.0 - 0.86 * bar;
        N = normalize(Ng + vec3f(chips.r-0.5,0.0,chips.g-0.5) * (bar * 0.62));
      }
      if (surfaceMode() == 0u) { color *= groveAO(p.xz, true); }
      N = materialNormal(p, N, bump);
      specular = (0.035 + 0.22 * wet) * (0.59 + 0.41 * nearDetail)
               * pow(max(dot(N,normalize(V+L)),0.0),25.0 + 14.0 * nearDetail);
    }
    ambient = (0.54 + 0.29 * flat) * (0.73 + 0.32 * cavity);
    if (surfaceMode() == 0u || surfaceMode() == 8u) { ambient *= i.vCol.g; }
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
  let lit = color * sky * ambient + (color * diffuse + specular) * sun * shade;
  let haze = marineLight(-V,L,sun,sky);
  return vec4f(mix(lit,haze,marineMist(dist,u_w.opticsParams.w)),1.0);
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
    let slope = dot(vec2f(1.0, 0.576166), sin(vec2f(t + phase, 1.2803688 * t + 1.37 * phase + 2.1)));
    let a = min(0.42 * depth, u_w.shoreWave.x * shoreExposure(tr.yz) * tr.w * group);
    let k = omega * inverseSqrt(9.81 * max(depth, 0.3));
    let fade = 1.0 - smoothstep(6.0, 12.0, depth);
    sampleXZ -= tr.yz * (0.25 * depth * fade * clamp(a * k * slope, -0.32, 0.32));
  }
  // The finite sun disc and unresolved capillary waves spread each
  // focus with distance. Preserve unit flux for uniform illumination.
  let spread = max(lod, log2(max(1.0, depth * 0.022 * CAUSTIC_TEXELS_PER_M)));
  let contrast = 1.0 / (1.0 + depth * u_w.underParams.x * 1.7);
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
  let fabric = i.vCol.r < 0.0;
  var base = abs(i.vCol);
  // These colour ranges remain disjoint after the visibility bake. In
  // particular, a deep orange panel in shadow must never turn into steel.
  let glass = base.b - base.g > 0.009 && base.r < 0.05;
  let steel = base.r > 0.10 && base.r < 0.33 && base.b > base.g && base.g > base.r;
  let paint = !fabric && !steel && base.r > 0.20;
  let cloth = fabric && !steel;

  // Keep creases and finish variation attached to the rigid assembly even
  // as it rolls. Both scales use the existing mip-filtered grain channel.
  let uv = vec2f(p.x + 0.61 * p.y, p.z - 0.83 * p.y);
  let detail = textureSample(sandTex, linRepSmp, uv * 0.67);
  let grain = detail.b - 0.51;
  let damp = smoothstep(0.35, 0.66, detail.a);
  let folds = textureSample(sandTex, linRepSmp, uv * vec2f(0.12, 0.26)).b - 0.51;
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
  let clothHeight = folds * (0.0028 + 0.004 * tension) + grain * 0.00067 + 0.0017 * rib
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
    metal = 0.81;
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
    base *= 1.0 + 0.125 * folds + 0.33 * ridge;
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
    dielectric = 0.034;
  } else {
    relief = 0.00068 * grain - 0.00123 * tread - 0.00176 * welt;
    base *= (1.0 + 0.31 * folds + 0.22 * grain) * (1.0 - 0.49 * tread - 0.66 * welt + 0.21 * vinyl);
    base += vec3f(0.067, 0.048, 0.038) * stitch;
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
  let change = (dpdxFine(relief) * u + dpdyFine(relief) * v) * sign(det) * slope;
  let N = normalize(Ng - change / max(max(abs(det), 1e-10), 1.18 * length(change)));
  return JetFinish(base * (1.0 - 0.29 * wet), N, rough, metal, coat, dielectric, sheen);
}


@fragment
fn fs_terrain(i: TerOut) -> @location(0) vec4f {
  let isRefl = !COAST_MAIN && u_cam.eyeFlags.w > 0.5;
  let camPos = select(u_w.camPosTime.xyz, u_cam.eyeFlags.xyz, isRefl);
  let tTime = u_w.camPosTime.w;
  let sunDir = u_w.sunDirBias.xyz;
  let sunColor = u_w.sunColorFloatBias.xyz;
  let absorption = u_w.absorptionSkyLod.xyz;

  // Uniform control flow derivatives (move rock-only dpdx/dpdy/fwPosLen inside uniform mode == 1u!)
  let fwXZ = fwidth(i.wPos.xz);

  let Ng = normalize(i.wNrm);
  if (!COAST_MAIN && u_w.rockParams.w < 0.0 && (surfaceMode() < 2u || surfaceMode() == 3u || surfaceMode() == 8u)) {
    return valleyLight(i, Ng, camPos, isRefl);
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
    if (tidal > 0.0 && !isRefl) {
      // Match the larger axis on the rolled shoulder. Resolving isolated
      // bright grains along its shorter axis produces dancing highlights.
      let texels = f32(textureDimensions(sandTex, 0).x);
      let footprint = texels * texels * max(dot(du, du), dot(dv, dv));
      let grit = textureSampleLevel(sandTex, linRepSmp, uv, 0.5 * log2(max(1.0, footprint)) + 0.25);
      let polish = smoothstep(0.27, 0.79, mineral.r + 0.27 * grit.b - 0.32 * mineral.g);
      let salt = smoothstep(0.43, 0.79, grit.b + 0.36 * mineral.g);
      let dust = vec3f(0.66, 0.53, 0.39) * (0.57 + 0.54 * grit.b);
      albedo *= 1.0 + tidal * (0.68 * (grit.b - 0.53) - 0.28 * mineral.g);
      albedo = mix(albedo, dust, tidal * salt * (0.22 - 0.16 * polish));
      rough = mix(rough, 0.85 - 0.29 * wet - 0.091 * polish + 0.10 * (grit.b - 0.5), tidal);
      varnish *= 0.13 + 0.38 * polish;
      let chips = grit.rg - 0.5;
      let g = vec3f(chips.x, dot(chips, vec2f(0.63, -0.47)), chips.y);
      N = normalize(Ng - (g - Ng * dot(g, Ng)) * tidal * (0.69 - 0.38 * polish));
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
    let p = i.wPos.xz + i.wPos.y * vec2f(0.67, -0.82);
    let mottling = tn(p * 2.8);
    let fleck = tn(p * 13.2);
    let textureWeight = 1.0 - smoothstep(0.03, 0.14, max(fwXZ.x, fwXZ.y));
    albedo *= 0.78 + 0.43 * mottling + (fleck - 0.5) * 0.48 * textureWeight;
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
    let bleach = vec3f(0.56, 0.50, 0.40) * (0.74 + 0.46 * ring.r);
    let oldOak = mix(albedo, bleach, 0.33 * smoothstep(0.42, 0.86, ring.r + 0.17 * ring.b));
    albedo = mix(albedo, mix(oldOak * grain, vec3f(0.063, 0.096, 0.048) * grain, 0.79 * algae), wood);
    albedo = mix(albedo * (1.0 - 0.28 * wet), bleach, 0.68 * wood * salt);
    N = materialNormal(p, Ng, (0.0021 * ring.a + 0.0013 * pores.a - 0.0012 * scars + wet * 0.0033 * pores.b) * wood);
    metal = select(0.0, 0.87, steel);
    rough = select(mix(0.57 + 0.23 * ring.a, 0.29, wet), 0.22 + 0.14 * ring.b, steel);
    varnish = select(max(0.36 * wet, 0.0), 0.72, steel);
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
    N = materialNormal(p, Ng, relief);
    // The reef is fully submerged. The water/limestone interface has
    // very low specular reflectance. Shade it directly in the transmitted
    // light field, omitting the above-water GGX and sky-reflection lobes.
    let direct = sampleCombinedShadow(vec3f(entry.x, 0.05, entry.y));
    let pattern = coastCaustic(entry, wdepth, causticLod, i.vCol.gb);
    let flux = max(0.0, mix(1.0, pattern, u_w.foamTintCaustic.w * mix(0.94, 0.62, smoothstep(1.5, 6.0, wdepth))));
    let solar = max(sunDir.y, 0.0);
    let trans = 0.98 * (1.0 - pow(1.0 - solar, 5.0));
    let bounce = vec3f(0.76, 0.91, 0.83) * (solar * (0.10 + 0.20 * (1.0 - flat_)));
    let ambient = textureSampleLevel(skyIrrCube, linClampSmp, N, 0.0).rgb;
    let incident = dot(N, -rsun);
    let diffuse = select(max(incident, 0.0), max(incident, 0.066 - 0.074 * incident), living);
    let irradiance = ambient * 0.90 + sunColor * (bounce + vec3f(direct * trans * flux * diffuse));
    let path = wdepth * (0.6 / max(-rsun.y, 0.1) + 0.4);
    return vec4f(albedo * irradiance * exp(-absorption * path), 1.0);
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
      var rockCol = mix(vec3f(0.085, 0.09, 0.102), vec3f(0.35, 0.29, 0.21), r1 * 0.6 + strata * 0.25 + r2 * 0.15);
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
        let grain = stoneDetail(p * 1.48 + vec3f(0.17, 0.32, 0.23), Ng);
        let stratum = p.y + dot(p.xz, vec2f(0.32, -0.11)) + 0.32 * r2 + 0.055 * crag.r;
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
        albedo = mix(albedo, vec3f(.57, .54, .46), .49 * salt);
        albedo *= clamp(-.14 + 1.03 * crag.r + .83 * grain.b + .67 * grain.r - .76 * crack - .82 * grain.g, .18, 1.92);
        albedo = mix(albedo, vec3f(0.55, 0.51, 0.38), 0.61 * shell);
        // Rotate each local gradient into the same world axes before mixing.
        let gradient = scale * (vec3f(0.0, x.slope.yx) * w.x + vec3f(y.slope.x, 0.0, y.slope.y) * w.y
                               + vec3f(z.slope, 0.0) * w.z);
        let tangent = gradient - Ng * dot(gradient, Ng);
        N = normalize(Ng - tangent * inverseSqrt(1.0 + 3.2 * dot(tangent, tangent)));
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
      let sand = mix(vec3f(0.91, 0.82, 0.66), vec3f(0.67, 0.51, 0.32), n1) * (0.88 + 0.24 * n2);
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
      if (!isRefl) {
        // Long vertical rain channels cross shorter, dipping beds. Project
        // onto all three faces so a near-vertical wall keeps its resolution.
        let terrainDX = dpdx(i.wPos);
        let terrainDY = dpdy(i.wPos);
        let inland = smoothstep(sandLine, sandLine + 2.4, hgt);
        if (inland > 0.0) {
          let tile = vec3f(0.026, 0.0074, 0.026);
          let q = i.wPos * tile + vec3f(0.071 * n3, 0.024 * n1, -0.046 * n3);
          let dx = terrainDX * tile;
          let dy = terrainDY * tile;
          let s = Ng * Ng;
          let w = s * s / dot(s, s);
          let ribs = textureSampleGrad(strataTex, linRepSmp, q.zy, dx.zy, dy.zy).rgb * w.x
                   + textureSampleGrad(strataTex, linRepSmp, q.xz, dx.xz, dy.xz).rgb * w.y
                   + textureSampleGrad(strataTex, linRepSmp, q.xy, dx.xy, dy.xy).rgb * w.z;
          let bedPlane = mat3x2f(vec2f(0.016, 0.007), vec2f(0.0, 0.045), vec2f(-0.021, -0.004));
          let bedUV = bedPlane * i.wPos + vec2f(0.048 * n3, 0.031 * n1);
          let bedFit = filteredPlane(bedUV, max(length(bedPlane * terrainDX), length(bedPlane * terrainDY)));
          let bed = bedFit.color;
          let fissure = max(ribs.g, bed.g * 0.69);
          let pale = smoothstep(0.27, 0.71, 0.64 * ribs.r + 0.36 * bed.r + 0.23 * (n3 - 0.5));
          let basalt = mix(vec3f(0.052, 0.059, 0.064), vec3f(0.265, 0.233, 0.184), pale);
          // Soil collects on benches and damp cuts. Interrupt the canopy
          // with individual clumps along the exposed ledges.
          let leaves = 0.64 * ribs.b + 0.36 * bed.b;
          let pocket = 0.28 * (n1 - 0.5) + 0.36 * (n3 - 0.5) + 0.68 * (leaves - 0.5);
          // The old height threshold let ground cover climb all the way
          // up sheer faces. Soil accumulates in breaks between harder ribs.
          let scour = .21 * smoothstep(.43,.65, ribs.r + .36 * (bed.r - .5));
          let scrub = smoothstep(0.48, 0.74, flat_ + pocket + 0.08 * fissure - scour)
                    * (1.0 - smoothstep(63.0, 105.0, hgt + 17.0 * n1));
          let canopy = mix(vec3f(0.016, 0.047, 0.022), vec3f(0.108, 0.183, 0.039),
                           smoothstep(0.31, 0.76, leaves + 0.31 * (bed.r - 0.5)));
          let cavity = clamp(0.91 + 0.85 * (bed.r - 0.5) + 0.48 * (ribs.b - 0.5) - 0.51 * fissure, 0.21, 1.48);
          tc = mix(tc, mix(basalt, canopy, scrub) * cavity, inland);
          // Bed relief is attached to the hillside. Differentiating the
          // scrub mask in screen space put a checkerboard on distant faces.
          let gradient = (bedFit.slope * bedPlane) * (inland * mix(5.2, 2.3, scrub));
          let tangent = gradient - Ng * dot(gradient, Ng);
          N = normalize(Ng - tangent * inverseSqrt(1.0 + 3.1 * dot(tangent, tangent)));
        }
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
        let sandMask = (1.0 - smoothstep(sandLine - 0.5, sandLine + 0.5, hgt))
                     * smoothstep(0.85, 0.95, flat_) * (1.0 - smoothstep(0.10, 0.26, px));
        if (sandMask > 0.001) {
          let sandA = textureSampleGrad(sandTex, linRepSmp, uvA, ax, ay);
          let sandB = textureSampleGrad(sandTex, linRepSmp, uvB, bx, by);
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
          let grain = 0.84 * (sandA.b - 0.5) + 0.91 * (sandB.b - 0.5);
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
          rough += sandMask * (0.18 * sorted - 0.33 * shell - 0.06);

          // The active swash smooths out relief. Wind ripples return
          // above the wet line and stronger wave ripples below it.
          let wash = smoothstep(-0.54, 0.02, hgt) * (1.0 - smoothstep(0.24, 0.87, dampHeight));
          let ripple = mix(.40, 1.0, smoothstep(.2,.8,n2)) * (1.0 + .29 * smoothstep(.2,.62,hgt));
          let g = (sandA.rg - 0.5) * (0.49 * ripple)
                + transpose(turn) * (sandB.rg - 0.5) * (0.17 + 0.15 * shore);
          N = normalize(N - vec3f(g.x, 0.0, g.y) * sandMask * (1.0 - 0.53 * wash));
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
    if (surfaceMode() == 0u && wdepth >= 0.8) {
      let path = wdepth * (0.6 / max(-rsun.y, 0.1) + 0.4);
      let bed = albedo * .6 * exp(-absorption * path);
      let sky = textureSampleLevel(skyIrrCube, linClampSmp, N, 0.0).rgb;
      let shade = sampleCombinedShadow(vec3f(entry.x, 0.05, entry.y));
      let flux = coastCaustic(entry, wdepth, causticLod, i.vCol.gb);
      let strength = u_w.foamTintCaustic.w * mix(0.85, 0.34, smoothstep(1.4, 9.0, wdepth));
      let focus = max(0.0, mix(1.0, flux, strength));
      let transmitted = 0.98 * (1.0 - pow(1.0 - max(sunDir.y, 0.0), 5.0));
      let light = sunColor * (shade * transmitted * focus * max(dot(N, -rsun), 0.0));
      return vec4f(bed * (sky * 0.9 + light), 1.0);
    }
    var sw = vec4f(runoff.x, 0.0, runoff.z, 0.0);
    if (!useRunoff) { sw = evalSwash(i.wPos.xz, hgt, camPos.xz); }
    var history = vec4f(0.0);
    if (surfaceMode() == 0u && (COAST_MAIN || u_w.rockParams.w >= 0.0)) { history = coastalSample(i.wPos.xz); }
    let wick = select(vec2f(0.083, 0.27 + 0.12 * n1), vec2f(0.12, 0.43 + 0.2 * n1), surfaceMode() == 1u);
    let wet = max(max(1.0 - smoothstep(wick.x, wick.y, dampHeight - 0.095 * sw.w), sw.z), history.z);
    let darkening = select(vec3f(0.47, 0.415, 0.35), vec3f(0.59, 0.61, 0.63), surfaceMode() == 1u);
    albedo *= mix(vec3f(1.0), mix(darkening, vec3f(0.6), smoothstep(0.0, -0.8, hgt)), wet);
    let film = smoothstep(0.0, 0.032 + 0.035 * n1, sw.x) * smoothstep(-0.05, 0.05, hgt);
    albedo *= mix(vec3f(1.0), vec3f(0.9, 0.97, 0.97), smoothstep(0.0, 0.06, sw.x) * film);
    let fwP = max(fwXZ.x, fwXZ.y);
    if (sw.y > 0.0) {
      var lace = smoothstep(0.75 - 0.4 * sw.y, 0.92 - 0.3 * sw.y, tn(i.wPos.xz * 3.1 + tTime * 0.15) * 0.6 + tn(i.wPos.xz * 7.3) * 0.4);
      lace = mix(lace, 0.3, smoothstep(0.05, 0.3, fwP));
      albedo = mix(albedo, albedo * 0.4 + vec3f(0.42, 0.41, 0.38), min(sw.y * 1.4, 1.0) * lace * 0.7);
    }
    let drying = smoothstep(0.46, 0.99, history.z) * smoothstep(-0.15, 0.0, hgt);
    varnish = max(film, drying) * smoothstep(-0.08, 0.02, hgt);
    if (surfaceMode() == 0u) {
      // Saturated grains darken first. A much thinner layer of free water
      // reflects the sky after the wave recedes. Drain that film from high
      // points first, retaining short streaks in rills and by buried stones.
      let basin = clamp(0.51 + 1.42 * settling + 0.54 * shingle, 0.0, 1.0);
      let fresh = smoothstep(0.51, 0.97, max(history.z, sw.z) + (basin - 0.5) * 0.22);
      let edge = 1.0 - smoothstep(0.024, 0.175, dampHeight);
      // The last thin film survives in the dark troughs. Exposed crests
      // regain their roughness as soon as the water drains through them.
      let glaze = max(fresh, edge * (0.22 + 0.75 * basin));
      // The rendered wave supplies its own interface. Attenuate the bed's
      // specular lobe by local water thickness rather than a sea-level cut.
      let covered = smoothstep(0.003, 0.061, max(sw.x, -hgt));
      varnish = glaze * (1.0 - covered);
      let dampRoughness = mix(rough, 0.39 - 0.14 * basin, wet);
      rough = mix(mix(dampRoughness, 0.113, glaze), 0.69, covered);
      N = normalize(mix(N, Ng, glaze * flat_ * 0.83));
      albedo *= (1.0 - 0.40 * sw.w) * (1.0 - 0.34 * varnish);
    } else {
      // The new sheet catches the sky. A damp surface below it keeps more
      // of its mineral roughness once the last rivulets have drained.
      varnish *= 0.58;
      rough = mix(0.81, 0.40, wet) + 0.11 * (1.0 - flat_) - 0.14 * film;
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
  let NoL = max(nl, select(0.0, 0.18 - 0.24 * nl, surfaceMode() == 3u && albedo.g > albedo.r));
  // Under water the refractive-index contrast of a quartz pebble against
  // its surroundings falls to about 0.5% reflectance at normal incidence.
  let dielectric = select(jetDielectric, mix(0.04, 0.005, under), surfaceMode() == 7u);
  let F0 = mix(vec3f(dielectric), albedo, metal);
  var directDiff = vec3f(0.0);
  var directSpec = vec3f(0.0);
  if (NoL > 0.0) {
    let shadow = sampleCombinedShadow(shadowAt);
    if (shadow > 0.001) {
      directSun *= shadow;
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
    }
  }

  // Exact Three.js MeshStandardMaterial PMREM IBL (RE_IndirectSpecular_Physical + Fdez-Aguera multiscattering)
  let r2 = rough * rough;
  let r4 = r2 * r2;
  let R = normalize(mix(reflect(-V, N), N, r4));
  let envScale = select(0.9, 1.0, surfaceMode() == 2u);
  // Recessed folds get less skylight. Direct sunlight uses the shadow map.
  let skyVisibility = select(1.0, i.vCol.r, surfaceMode() == 0u);
  let envDiff = textureSampleLevel(skyIrrCube, linClampSmp, N, 0.0).rgb * (envScale * skyVisibility);
  var envSpec = textureSampleLevel(skyPrefCube, linClampSmp, R, rough * 4.0).rgb * envScale;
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
    envSpec += bounce * smoothstep(0.08, 0.69, -R.y) * 0.57;
  }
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
      outgoing += envDiff * fibres * (jetSheen * rim * rim);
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
  let pathDensity = u_w.opticsParams.w / (1.0 + 0.007 * max(hgt, 0.0));
  let fogAmt = marineMist(dist, pathDensity);
  let skyLight = textureSampleLevel(skyCube, linClampSmp, vec3f(0.0, 1.0, 0.0), u_w.absorptionSkyLod.w).rgb;
  outgoing = mix(outgoing, marineLight(fdir, sunDir, sunColor, skyLight), fogAmt);

  return vec4f(max(outgoing, vec3f(0.0)), 1.0);
}
