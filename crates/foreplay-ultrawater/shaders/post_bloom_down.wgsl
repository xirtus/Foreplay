// Generated from Ultra Water (MIT, (c) 2026 Humpalumps) src/engine/PostFX.js
// by tools/extract-shaders.mjs. Do not edit by hand: change the generator or port the change.
struct BloomStepUniforms {
  texel: vec4f, // xy = source texel size
};

@group(0) @binding(0) var<uniform> u_st: BloomStepUniforms;
@group(0) @binding(1) var srcTex: texture_2d<f32>;
@group(0) @binding(2) var linSmp: sampler;
@group(0) @binding(3) var dstTex: texture_storage_2d<rgba16float, write>;

fn tap(uv: vec2f) -> vec3f {
  return textureSampleLevel(srcTex, linSmp, clamp(uv, vec2f(0.0), vec2f(1.0)), 0.0).rgb;
}

@compute @workgroup_size(8, 8, 1)
fn cs_bloom_down(@builtin(global_invocation_id) gid: vec3u) {
  let dim = textureDimensions(dstTex);
  if (gid.x >= dim.x || gid.y >= dim.y) { return; }
  let uv = (vec2f(gid.xy) + 0.5) / vec2f(dim);
  let t = u_st.texel.xy;
  let a = tap(uv + vec2f(-2.0,  2.0) * t);
  let b = tap(uv + vec2f( 0.0,  2.0) * t);
  let c = tap(uv + vec2f( 2.0,  2.0) * t);
  let d = tap(uv + vec2f(-2.0,  0.0) * t);
  let e = tap(uv);
  let f = tap(uv + vec2f( 2.0,  0.0) * t);
  let g = tap(uv + vec2f(-2.0, -2.0) * t);
  let h = tap(uv + vec2f( 0.0, -2.0) * t);
  let k = tap(uv + vec2f( 2.0, -2.0) * t);
  let j = tap(uv + vec2f(-1.0,  1.0) * t);
  let m = tap(uv + vec2f( 1.0,  1.0) * t);
  let n = tap(uv + vec2f(-1.0, -1.0) * t);
  let o = tap(uv + vec2f( 1.0, -1.0) * t);
  let g0 = (a + b + d + e) * 0.25;
  let g1 = (b + c + e + f) * 0.25;
  let g2 = (d + e + g + h) * 0.25;
  let g3 = (e + f + h + k) * 0.25;
  let g4 = (j + m + n + o) * 0.25;
  let r = g4 * 0.5 + (g0 + g1 + g2 + g3) * 0.125;
  textureStore(dstTex, vec2i(gid.xy), vec4f(r, 1.0));
}
