// Generated from Ultra Water (MIT, (c) 2026 Humpalumps) src/scene/sky.js
// by tools/extract-shaders.mjs. Do not edit by hand: change the generator or port the change.
const PI: f32 = 3.14159265359;
const TWO_PI: f32 = 6.28318530718;

fn faceDir(uv: vec2f, face: u32) -> vec3f {
  let c = uv * 2.0 - 1.0;
  if (face == 0u) { return vec3f( 1.0, -c.y, -c.x); }
  if (face == 1u) { return vec3f(-1.0, -c.y,  c.x); }
  if (face == 2u) { return vec3f( c.x,  1.0,  c.y); }
  if (face == 3u) { return vec3f( c.x, -1.0, -c.y); }
  if (face == 4u) { return vec3f( c.x, -c.y,  1.0); }
  return vec3f(-c.x, -c.y, -1.0);
}

fn radicalInverseVdC(bitsIn: u32) -> f32 {
  var b = (bitsIn << 16u) | (bitsIn >> 16u);
  b = ((b & 0x55555555u) << 1u) | ((b & 0xAAAAAAAAu) >> 1u);
  b = ((b & 0x33333333u) << 2u) | ((b & 0xCCCCCCCCu) >> 2u);
  b = ((b & 0x0F0F0F0Fu) << 4u) | ((b & 0xF0F0F0F0u) >> 4u);
  b = ((b & 0x00FF00FFu) << 8u) | ((b & 0xFF00FF00u) >> 8u);
  return f32(b) * 2.3283064365386963e-10;
}


struct PrefParams {
  size: u32,
  pad0: u32,
  rough: f32,
  pad1: f32,
};

@group(0) @binding(0) var<uniform> u_pref: PrefParams;
@group(0) @binding(1) var skyCube: texture_cube<f32>;
@group(0) @binding(2) var linSmp: sampler;
@group(0) @binding(3) var dstPref: texture_storage_2d_array<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_bake_sky_pref(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= u_pref.size || gid.y >= u_pref.size || gid.z >= 6u) { return; }
  let uv = (vec2f(gid.xy) + 0.5) / f32(u_pref.size);
  let N = normalize(faceDir(uv, gid.z));
  if (u_pref.rough <= 0.001) {
    let sharp = textureSampleLevel(skyCube, linSmp, N, 0.0).rgb;
    textureStore(dstPref, vec2i(gid.xy), i32(gid.z), vec4f(sharp, 1.0));
    return;
  }

  let upVec = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(N.y) > 0.999);
  let T = normalize(cross(upVec, N));
  let B = cross(N, T);
  let a = max(u_pref.rough * u_pref.rough, 1e-4);
  let a2 = a * a;

  const SAMPLES: u32 = 64u;
  const SA_TEXEL: f32 = 4.0 * PI / (6.0 * f32(1024u) * f32(1024u));
  var acc = vec3f(0.0);
  var wSum = 0.0;
  for (var i = 0u; i < SAMPLES; i++) {
    let u1 = (f32(i) + 0.5) / f32(SAMPLES);
    let u2 = radicalInverseVdC(i);
    let phi = TWO_PI * u1;
    let cosTheta = sqrt(clamp((1.0 - u2) / (1.0 + (a2 - 1.0) * u2), 0.0, 1.0));
    let sinTheta = sqrt(max(1.0 - cosTheta * cosTheta, 0.0));
    let H = T * (cos(phi) * sinTheta) + B * (sin(phi) * sinTheta) + N * cosTheta;
    let L = 2.0 * dot(N, H) * H - N;
    let NoL = dot(N, L);
    if (NoL > 0.0) {
      let denom = cosTheta * cosTheta * (a2 - 1.0) + 1.0;
      let D = a2 / max(PI * denom * denom, 1e-6);
      let pdf = max(D * 0.25, 1e-6);
      let saSample = 1.0 / (f32(SAMPLES) * pdf);
      let lod = clamp(0.5 * log2(saSample / SA_TEXEL), 0.0, f32(10u));
      acc += textureSampleLevel(skyCube, linSmp, L, lod).rgb * NoL;
      wSum += NoL;
    }
  }
  textureStore(dstPref, vec2i(gid.xy), i32(gid.z), vec4f(acc / max(wSum, 1e-5), 1.0));
}
