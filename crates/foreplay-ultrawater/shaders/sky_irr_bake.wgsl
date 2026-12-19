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


@group(0) @binding(0) var skyCube: texture_cube<f32>;
@group(0) @binding(1) var linSmp: sampler;
@group(0) @binding(2) var dstIrr: texture_storage_2d_array<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_bake_sky_irr(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= 32u || gid.y >= 32u || gid.z >= 6u) { return; }
  let uv = (vec2f(gid.xy) + 0.5) / f32(32u);
  let N = normalize(faceDir(uv, gid.z));
  let upVec = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(N.y) > 0.999);
  let T = normalize(cross(upVec, N));
  let B = cross(N, T);

  const SAMPLES: u32 = 128u;
  const SA_TEXEL: f32 = 4.0 * PI / (6.0 * f32(1024u) * f32(1024u));
  var acc = vec3f(0.0);
  for (var i = 0u; i < SAMPLES; i++) {
    let u1 = (f32(i) + 0.5) / f32(SAMPLES);
    let u2 = radicalInverseVdC(i);
    let cosTheta = sqrt(max(1.0 - u2, 1e-6));
    let sinTheta = sqrt(max(u2, 0.0));
    let phi = TWO_PI * u1;
    let L = T * (cos(phi) * sinTheta) + B * (sin(phi) * sinTheta) + N * cosTheta;
    let saSample = PI / (f32(SAMPLES) * max(cosTheta, 0.05));
    let lod = clamp(0.5 * log2(saSample / SA_TEXEL), 2.0, 6.0);
    acc += textureSampleLevel(skyCube, linSmp, L, lod).rgb;
  }
  textureStore(dstIrr, vec2i(gid.xy), i32(gid.z), vec4f(acc / f32(SAMPLES), 1.0));
}
