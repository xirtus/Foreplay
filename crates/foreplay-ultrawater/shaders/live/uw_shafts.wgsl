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
@group(0) @binding(2) var cmpSmp: sampler_comparison;
@group(0) @binding(3) var causticsNearTex: texture_2d<f32>;
@group(0) @binding(4) var causticsDeepTex: texture_2d<f32>;
@group(0) @binding(5) var sunShadowTex: texture_depth_2d;
@group(0) @binding(6) var floatShadowTex: texture_depth_2d;
@group(0) @binding(7) var hdrColorTex: texture_2d<f32>;
@group(0) @binding(8) var sceneDepthTex: texture_depth_2d;
@group(0) @binding(9) var dstShafts: texture_storage_2d<rgba16float, write>;
@group(0) @binding(10) var<storage, read> lensWet: u32;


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


@compute @workgroup_size(8, 8, 1)
fn cs_uw_shafts(@builtin(global_invocation_id) gid: vec3u) {
  // Front-only water cannot write negative alpha. If every lens texel
  // is dry, bilinear filtering stays dry and cs_uw_apply never reads
  // shafts. Fully submerged frames skip the lens and must ignore the flag.
  if (u_w.camFwdSide.w < -0.5 && u_w.underFlags.x == 0.0 && lensWet == 0u) { return; }
  let outDim = textureDimensions(dstShafts);
  if (gid.x >= outDim.x || gid.y >= outDim.y) { return; }
  let uv = (vec2f(gid.xy) + 0.5) / vec2f(outDim);
  let fullDim = vec2i(textureDimensions(sceneDepthTex, 0));
  let px = clamp(vec2i(uv * vec2f(fullDim)), vec2i(0), fullDim - vec2i(1));

  let alpha = textureLoad(hdrColorTex, px, 0).a;
  if (alpha>=1.5 && all(vec2i(outDim)*2==fullDim) &&
      all(gid.xy>vec2u(0u)) && all(gid.xy+1u<outDim)) {
    let t=1./vec2f(fullDim);
    let a=textureGather(3,hdrColorTex,linRepSmp,uv-t);
    let b=textureGather(3,hdrColorTex,linRepSmp,uv+vec2f(t.x,-t.y));
    let c=textureGather(3,hdrColorTex,linRepSmp,uv+vec2f(-t.x,t.y));
    let d=textureGather(3,hdrColorTex,linRepSmp,uv+t);
    if(all(min(min(a,b),min(c,d))>=vec4f(1.5))) { return; }
  }

  // Reconstruct view ray direction (Reversed-Z)
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let vFar = u_w.invProjMat * vec4f(ndc, 0.0, 1.0);
  let viewDir = normalize(vFar.xyz / max(abs(vFar.w), 1e-6) * select(1.0, -1.0, vFar.w < 0.0));
  let dir = normalize((u_w.camWorld * vec4f(viewDir, 0.0)).xyz);

  var dist = 1e5;
  if (alpha < 0.0) {
    dist = -alpha;
  } else if (alpha > 0.0 && alpha < 0.55) {
    dist = alpha * 100.0;
  } else {
    let z = textureLoad(sceneDepthTex, px, 0);
    if (z > 1e-6) {
      let vHit = u_w.invProjMat * vec4f(ndc, z, 1.0);
      let hp = vHit.xyz / max(abs(vHit.w), 1e-6) * select(1.0, -1.0, vHit.w < 0.0);
      dist = length(hp);
    }
  }

  let camPos = u_w.camPosTime.xyz;
  let absorption = u_w.absorptionSkyLod.xyz;
  let sigT = absorption + vec3f(u_w.underParams.x);
  let sunDir = u_w.sunDirBias.xyz;
  let rs = refract(-sunDir, vec3f(0.0, 1.0, 0.0), 1.0 / 1.33);
  var acc = vec3f(0.0);
  // A rising ray from sea level or above breaks on its first sample.
  // Still write the geometry depth for the bilateral reconstruction.
  if (rs.y < -0.05 && (camPos.y < 0.0 || dir.y < 0.0)) {
    let range = min(dist, u_w.underParams.z);
    let STEPS = 24;
    let stepL = range / f32(STEPS);
    let fragCoordYUp = vec2f(f32(gid.x) + 0.5, f32(outDim.y - 1u - gid.y) + 0.5);
    let jit = fract(52.9829189 * fract(dot(fragCoordYUp, vec2f(0.06711056, 0.00583715))) + u_w.underFlags.y * 0.618034);
    let mu = dot(dir, -rs);

    let cosine = clamp(mu,-1.,1.);
    let forward = .5644*pow(1.4356-1.32*cosine,-1.5);
    let backward = .8775*pow(1.1225+.70*cosine,-1.5);
    let phase = mix(forward,backward,.23)/(4.*PI);
    let dbase = dir.xz - (rs.xz / rs.y) * dir.y;
    let lod = max(log2(max(length(dbase) * stepL * CAUSTIC_TEXELS_PER_M, 1.0)), 1.0);
    // Both the view and refracted sun distances vary linearly along
    // this ray. Integrate Beer-Lambert extinction by a geometric sequence
    // instead of evaluating three exponentials in each of the 24 steps.
    let pathStep = stepL * (1.0 + dir.y / rs.y);
    let tau = sigT * pathStep;
    let stepT = exp(-tau);
    // The jitter moves the shadow and caustic probes, not the energy
    // of an entire column of uniformly lit water. Integrate extinction
    // over the segment once. For near-zero optical thickness use the
    // endpoint mean to avoid cancellation, including a ray along the sun.
    let thin = abs(tau) < vec3f(.008);
    let meanT = select((1.0 - stepT) / select(tau, vec3f(1.0), thin),
                       .5 * (1.0 + stepT), thin);
    var beamT = exp(-sigT * (camPos.y / rs.y)) * meanT;
    for (var i = 0; i < STEPS; i++) {
      let s = (f32(i) + jit) * stepL;
      let p = camPos + dir * s;
      let pd = -p.y;
      if (pd <= 0.0 && dir.y >= 0.0) { break; }
      let transmission = beamT;
      beamT *= stepT;
      if (pd <= 0.0) { continue; }
      let entry = p.xz + (rs.xz / rs.y) * pd;
      let lit = sampleCombinedShadow(vec3f(entry.x, 0.0, entry.y));
      if (lit == 0.0) { continue; }
      
      let flux = waveCaustic(entry, pd, max(1.,lod-.49));
      let contrast = .31+.69*smoothstep(.05,1.45,pd);
      let focused = max(0.,1.+(flux-1.)*(1.+.62*contrast));
      acc += focused * lit * transmission * smoothstep(.0,.38,pd);
    }
    acc *= phase * stepL;
  }
  textureStore(dstShafts, vec2i(gid.xy), vec4f(acc, min(dist, 65000.0)));
}
