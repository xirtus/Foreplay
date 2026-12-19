// Ported from Ultra Water (MIT, (c) 2026 Humpalumps) src/water/OceanSim.js CLEAR_TURB_WGSL (N = 256, DISP_LAYERS = 3).
@group(0) @binding(0) var dstTex: texture_storage_2d_array<rgba16float, write>;
@compute @workgroup_size(8, 8, 1)
fn cs_clear_turb(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= 256u || gid.y >= 256u || gid.z >= 3u) { return; }
  textureStore(dstTex, vec2i(gid.xy), i32(gid.z), vec4f(0.0, 0.0, 0.0, 1.0));
}
