// Generated from Ultra Water (MIT, (c) 2026 Humpalumps) src/water/MarineSnow.js MARINE_SNOW_WGSL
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
@group(0) @binding(1) var<storage, read> seeds: array<vec4f>;

struct SnowOut {
  @builtin(position) clip: vec4f,
  @location(0) uv: vec2f,
  @location(1) col: vec3f,
  @location(2) dist: f32,
};

fn quadCorner(vi: u32) -> vec2f {
  var c = array<vec2f, 3>(
    vec2f(-1.7320508, -1.0),
    vec2f(1.7320508, -1.0),
    vec2f(0.0, 2.0)
  );
  return c[vi];
}

fn mod3(a: vec3f, b: f32) -> vec3f {
  return a - b * floor(a / b);
}

@vertex
fn vs_snow(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> SnowOut {
  let aSeed = seeds[ii].xyz;
  let t = u_w.camPosTime.w;
  let camPos = u_w.camPosTime.xyz;
  var p = aSeed * 24.0 + vec3f(0.11, -0.03, 0.07) * t
        + 0.3 * sin(t * (0.3 + aSeed.yzx) + aSeed.zxy * 40.0);
  p = camPos + mod3(p - camPos + 12.0, 24.0) - 12.0;

  let viewP = u_w.viewMat * vec4f(p, 1.0);
  if (-viewP.z < 0.4 || p.y > 0.0) {
    return SnowOut(vec4f(2.0, 2.0, 2.0, 1.0), vec2f(0.0), vec3f(0.0), 1.0);
  }
  let clip0 = u_w.projMat * viewP;
  let pxSize = clamp((0.004 + 0.01 * fract(aSeed.x * 91.7)) * u_w.sprayParams.w / -viewP.z, 1.0, 4.0);
  let corner = quadCorner(vi);
  let ndcOffset = corner * (pxSize / max(u_w.resolutionNearFar.xy, vec2f(1.0)));
  let clip = vec4f(clip0.xy + ndcOffset * clip0.w, clip0.z, clip0.w);
  // Suspended grains reflect a broader spectrum than the water itself.
  // Filter the incident light by depth. The pass after this one handles
  // the separate path from the grain to the camera.
  let tint = mix(u_w.scatterGlint.xyz, vec3f(u_w.scatterGlint.y), .78);
  let light = u_w.sunColorFloatBias.xyz * max(u_w.sunDirBias.y, 0.0) + vec3f(1.0);
  
  let sun = -refract(-u_w.sunDirBias.xyz,vec3f(0.,1.,0.),.75019);
  let glimmer = max(0.,dot(normalize(p-camPos),sun));
  let grain = fract(aSeed.y * 37.1);
  let glint = 1. + glimmer*glimmer*glimmer*2.6;
  let col = tint * light * exp(u_w.absorptionSkyLod.xyz * p.y) * glint*(1.75+7.1*grain*grain);
  return SnowOut(clip, corner, col, length(viewP.xyz));
}

@fragment
fn fs_snow(i: SnowOut) -> @location(0) vec4f {
  let r2 = dot(i.uv, i.uv);
  if (r2 > 1.0) { discard; }
  // Slightly brighter centre with unit mean energy over the disc.
  // Alpha in (0.0001..0.5) signals underwater marine snow with exact distance encoded as a * 100.0
  return vec4f(i.col * (1.28 - .56 * r2), clamp(i.dist * 0.01, 0.0001, 0.5));
}
