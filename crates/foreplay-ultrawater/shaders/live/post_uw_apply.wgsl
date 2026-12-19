// Generated from Ultra Water (MIT, (c) 2026 Humpalumps) src/engine/PostFX.js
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
@group(0) @binding(1) var linClampSmp: sampler;
@group(0) @binding(2) var srcHdr: texture_2d<f32>;
@group(0) @binding(3) var sceneDepthTex: texture_depth_2d;
@group(0) @binding(4) var lensTex: texture_2d<f32>;
@group(0) @binding(5) var shaftsTex: texture_2d<f32>;
@group(0) @binding(6) var skyCube: texture_cube<f32>;
@group(0) @binding(7) var dstHdr: texture_storage_2d<rgba16float, write>;

fn isFront(a: f32) -> f32 { return step(1.5, a); }
fn isBack(a: f32) -> f32 { return select(0.0, 1.0, a < 0.0); }

fn sampleShaftsBilateral(uv: vec2f, dist: f32) -> vec3f {
  let hs = vec2f(textureDimensions(shaftsTex, 0));
  let st = uv * hs - 0.5;
  let f = fract(st);
  let i0 = vec2i(floor(st));
  let maxI = vec2i(hs) - vec2i(1);
  var sum = vec3f(0.0);
  var wsum = 1e-5;
  for (var k = 0; k < 4; k++) {
    let o = vec2i(k & 1, k >> 1);
    let t = textureLoad(shaftsTex, clamp(i0 + o, vec2i(0), maxI), 0);
    let wx = select(1.0 - f.x, f.x, o.x == 1);
    let wy = select(1.0 - f.y, f.y, o.y == 1);
    let w = wx * wy / (1e-3 + abs(t.a - dist) / max(dist, 0.5));
    sum += t.rgb * w;
    wsum += w;
  }
  return sum / wsum;
}

@compute @workgroup_size(8, 8, 1)
fn cs_uw_apply(@builtin(global_invocation_id) gid: vec3u) {
  let dim = textureDimensions(dstHdr);
  if (gid.x >= dim.x || gid.y >= dim.y) { return; }
  let uv0 = (vec2f(gid.xy) + 0.5) / vec2f(dim);
  let src = textureLoad(srcHdr, vec2i(gid.xy), 0);

  // Fast pass-through copy when camera is well above water
  if (u_w.underFlags.z < 0.5 || (u_w.camFwdSide.w < -0.5 && src.a >= 1.5)) {
    textureStore(dstHdr, vec2i(gid.xy), vec4f(src.rgb, 1.0));
    return;
  }

  let full = u_w.underFlags.x > 0.5;
  var d = u_w.underFlags.x;
  if (!full) { d = textureSampleLevel(lensTex, linClampSmp, uv0, 0.0).r; }
  let under = isBack(src.a) > 0.5 || (isFront(src.a) < 0.5 && d > 0.0);

  var meniscus = 1.0;
  // Outside the transition or without a water-face tag, the weight below
  // is exactly zero. Keep the same four taps wherever it can be nonzero.
  if (!full && abs(d) < 0.35 && (src.a >= 1.5 || src.a < 0.0)) {
    let px = 2.0 / vec2f(dim);
    var fSum = 0.0;
    var bSum = 0.0;
    let offs = array<vec2f, 4>(vec2f(px.x, 0.0), vec2f(-px.x, 0.0), vec2f(0.0, px.y), vec2f(0.0, -px.y));
    for (var k = 0; k < 4; k++) {
      let a = textureSampleLevel(srcHdr, linClampSmp, clamp(uv0 + offs[k], vec2f(0.001), vec2f(0.999)), 0.0).a;
      fSum += isFront(a);
      bSum += isBack(a);
    }
    meniscus -= u_w.underParams.w * max(isFront(src.a) * min(bSum, 1.0), isBack(src.a) * min(fSum, 1.0))
              * smoothstep(0.35, 0.1, abs(d));
  }

  if (!under) {
    textureStore(dstHdr, vec2i(gid.xy), vec4f(src.rgb * meniscus, 1.0));
    return;
  }
  d = max(d, 0.0);


  // The camera and scene share the medium. Reuse the exact depth-tagged
  // sample at the lens so the pier, fish and grains cannot shear apart.
  let uv = uv0;
  let pxI = vec2i(gid.xy);
  var col = src.rgb;
  let tagA = src.a;

  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let vFar = u_w.invProjMat * vec4f(ndc, 0.0, 1.0);
  let viewDir = normalize(vFar.xyz / max(abs(vFar.w), 1e-6) * select(1.0, -1.0, vFar.w < 0.0));
  let dir = normalize((u_w.camWorld * vec4f(viewDir, 0.0)).xyz);

  var dist = 1e5;
  if (tagA < 0.0) {
    dist = -tagA;
  } else if (tagA > 0.0 && tagA < 0.55) {
    dist = tagA * 100.0;
  } else {
    let z = textureLoad(sceneDepthTex, pxI, 0);
    if (z > 1e-6) {
      let vHit = u_w.invProjMat * vec4f(ndc, z, 1.0);
      let hp = vHit.xyz / max(abs(vHit.w), 1e-6) * select(1.0, -1.0, vHit.w < 0.0);
      dist = length(hp);
    }
  }

  let absorption = u_w.absorptionSkyLod.xyz;
  let sigT = absorption + vec3f(u_w.underParams.x);
  let ambient = textureSampleLevel(skyCube, linClampSmp, vec3f(0.0, 1.0, 0.0), u_w.absorptionSkyLod.w).rgb;

  let kd = .72 * absorption;
  let incident = exp(-kd * d);
  let terminal = exp(-kd * max(0., d - dir.y * dist));
  let T = exp(-sigT * dist);
  let integral = clamp((incident - T * terminal) * sigT /
                       max(sigT - kd * dir.y, vec3f(1e-6)), vec3f(0.), 1. - T);
  let diffuse = ambient + u_w.sunColorFloatBias.xyz * (.54 * max(u_w.sunDirBias.y, 0.));
  
  let rs = -refract(-u_w.sunDirBias.xyz,vec3f(0.,1.,0.),.752);
  let intoSun = saturate(dot(rs,dir));
  let bounce = mix(.39,1.22,.5*dir.y+.5)+.22*intoSun*intoSun;
  let returning = u_w.scatterGlint.xyz * vec3f(1.11,.93,1.17);
  
  let suspension=smoothstep(.5,1.65,u_w.underParams.x);
  let radiance=mix(diffuse*bounce,vec3f(1.1,1.61,1.83)*(.86+.24*dir.y),suspension);
  col = col * T + returning * radiance * integral;
  if (u_w.underParams.y > 0.0) {
    col += u_w.sunColorFloatBias.xyz * sampleShaftsBilateral(uv, dist) * (u_w.underParams.x * u_w.underParams.y * (2.21+.68*intoSun));
  }
  textureStore(dstHdr, vec2i(gid.xy), vec4f(col * meniscus, 1.0));
}
