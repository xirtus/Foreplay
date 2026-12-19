// Generated from Ultra Water (MIT, (c) 2026 Humpalumps) src/engine/PostFX.js
// by tools/extract-shaders.mjs. Do not edit by hand: change the generator or port the change.
struct BloomStepUniforms {
  texel: vec4f, // xy = coarse source texel size
};

@group(0) @binding(0) var<uniform> u_st: BloomStepUniforms;
@group(0) @binding(1) var coarseTex: texture_2d<f32>;
@group(0) @binding(2) var baseTex: texture_2d<f32>;
@group(0) @binding(3) var linSmp: sampler;
@group(0) @binding(4) var dstTex: texture_storage_2d<rgba16float, write>;

fn ctap(uv: vec2f) -> vec3f {
  return textureSampleLevel(coarseTex, linSmp, clamp(uv, vec2f(0.0), vec2f(1.0)), 0.0).rgb;
}

@compute @workgroup_size(8, 8, 1)
fn cs_bloom_up(@builtin(global_invocation_id) gid: vec3u) {
  let dim = textureDimensions(dstTex);
  if (gid.x >= dim.x || gid.y >= dim.y) { return; }
  let uv = (vec2f(gid.xy) + 0.5) / vec2f(dim);
  let t = u_st.texel.xy;
  let s = ctap(uv + vec2f(-t.x, -t.y))
        + ctap(uv + vec2f( 0.0, -t.y)) * 2.0
        + ctap(uv + vec2f( t.x, -t.y))
        + ctap(uv + vec2f(-t.x,  0.0)) * 2.0
        + ctap(uv) * 4.0
        + ctap(uv + vec2f( t.x,  0.0)) * 2.0
        + ctap(uv + vec2f(-t.x,  t.y))
        + ctap(uv + vec2f( 0.0,  t.y)) * 2.0
        + ctap(uv + vec2f( t.x,  t.y));
  let base = textureLoad(baseTex, vec2i(gid.xy), 0).rgb;
  textureStore(dstTex, vec2i(gid.xy), vec4f(max(base + s * (1.0 / 16.0), vec3f(0.0)), 1.0));
}
