// Generated from Ultra Water (MIT, (c) 2026 Humpalumps) src/water/OceanSim.js
// by tools/extract-shaders.mjs. Do not edit by hand: change the generator or port the change.
@group(0) @binding(0) var slopeTex: texture_2d_array<f32>;
@group(0) @binding(1) var<storage, read_write> outVar: array<vec4f, 1>;

@compute @workgroup_size(1, 1, 1)
fn cs_slope_var() {
  let m0 = textureLoad(slopeTex, vec2i(0, 0), 0, 8);
  let m1 = textureLoad(slopeTex, vec2i(0, 0), 1, 8);
  let m2 = textureLoad(slopeTex, vec2i(0, 0), 2, 8);
  let m3 = textureLoad(slopeTex, vec2i(0, 0), 3, 8);
  outVar[0] = vec4f(m0.z + m0.w + m1.z + m1.w + m2.z + m2.w + m3.z + m3.w, 0.0, 0.0, 0.0);
}
