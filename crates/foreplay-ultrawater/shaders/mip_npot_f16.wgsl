// Generated from Ultra Water (MIT, (c) 2026 Humpalumps) src/engine/mipgen.js
// by tools/extract-shaders.mjs. Do not edit by hand: change the generator or port the change.
@group(0) @binding(0) var srcTex: texture_2d<f32>;
@group(0) @binding(1) var srcSmp: sampler;
@group(0) @binding(2) var dstTex: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_mip_npot(@builtin(global_invocation_id) gid: vec3u) {
  // Each view spans exactly one mip. Query it directly so resolution
  // changes never allocate or upload a per-level dimensions buffer.
  let size = textureDimensions(dstTex);
  if (any(gid.xy >= size)) { return; }
  let uv = (vec2f(gid.xy) + 0.5) / vec2f(size);
  let c = textureSampleLevel(srcTex, srcSmp, uv, 0.0);
  textureStore(dstTex, vec2i(gid.xy), c);
}
