// Generated from Ultra Water (MIT, (c) 2026 Humpalumps) src/scene/groves.js GROVE_AO_WGSL
// by tools/extract-shaders.mjs. Do not edit by hand: change the generator or port the change.
fn groveAO(p: vec2f, bank: bool) -> f32 {
  let strip = select(vec4f(-50.8, 112, 25.4, 16), vec4f(-19, 4, 38, 19), bank);
  let q = (p - strip.xy) / strip.zw;
  let along = select(q, q.yx, bank);
  if (any(along < vec2f(0.0)) || any(along >= vec2f(4.0, 1.0))) { return 1.0; }
  let origin = vec2f(1.0, select(1.0, 129.0, bank));
  let uv = (origin + fract(q) * vec2f(254.0, 126.0)) / 256.0;
  return 1.0 - textureSampleLevel(rockField, linClampSmp, uv, 5, 0.0)[u32(along.x)];
}
