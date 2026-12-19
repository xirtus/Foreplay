// Generated from Ultra Water (MIT, (c) 2026 Humpalumps) src/water/waterWgsl.js SWASH_FUNCS_WGSL
// by tools/extract-shaders.mjs. Do not edit by hand: change the generator or port the change.
struct Swash {
  R: f32,
  s: f32,
  w: f32,
  dir: vec2f,
};

fn swashWithPhase(xz: vec2f, phase: f32) -> Swash {
  var o = Swash(0.0, 0.0, 1.0, vec2f(0.0));
  let sh = shoreSample(xz);
  if (sh.y > 60.0 || u_w.shoreWave.x <= 0.0) { return o; }
  o.dir = shoreDir(sh, travelSample(xz));
  let A = min(u_w.shoreWave.x * shoreExposure(o.dir) * shoreGroup(xz), 0.42 * surfSample(xz) + 0.02);
  o.w = sqrt(9.81 * TWO_PI / u_w.shoreWave.y) * u_w.shoreWave.z;
  let wave = uprush(xz, A * smoothstep(0.35, 0.8, length(sh.zw)), o.w * u_w.camPosTime.w + phase);
  o.R = wave.x;
  o.s = wave.y;
  return o;
}

fn swashAt(xz: vec2f) -> Swash {
  return swashWithPhase(xz, shoreNoisePhase(xz));
}
