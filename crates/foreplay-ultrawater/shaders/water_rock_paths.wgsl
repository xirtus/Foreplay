// Generated from Ultra Water (MIT, (c) 2026 Humpalumps) src/water/waterWgsl.js ROCK_PATHS_WGSL
// by tools/extract-shaders.mjs. Do not edit by hand: change the generator or port the change.
fn sampleRockField(xz: vec2f) -> vec4f {
  let h = xz - u_w.rockParams.xy;
  let c = xz - vec2f(0.0, 144.0);
  let hero = max(abs(h.x), abs(h.y)) < 32.0;
  let d = select(c, h, hero);
  let edge = max(abs(d.x), abs(d.y));
  if (edge >= 32.0) { return vec4f(0.0, 0.0, 64.0, 0.0); }
  let field = textureSampleLevel(rockField, linClampSmp, d * (1.0 / 64.0) + 0.5, select(1, 0, hero), 0.0);
  let fade = smoothstep(28.0, 32.0, edge);
  return mix(field, vec4f(0.0, 0.0, 64.0, 0.0), fade);
}

// Delay the incoming crest by the extra distance travelled around a solid
// section. Wave speed uses local depth, bounded in the final thin sheet.
fn wavePath(xz: vec2f, bed: f32) -> vec3f {
  let h = xz - u_w.rockParams.xy;
  let hero = max(abs(h.x), abs(h.y)) < 32.0;
  let d = select(xz - vec2f(0.0, 144.0), h, hero);
  let edge = max(abs(d.x), abs(d.y));
  if (edge >= 32.0) { return vec3f(0.0); }
  let extra = textureSampleLevel(rockField, linClampSmp, d * (1.0 / 64.0) + 0.5, select(3, 2, hero), 0.0).xyz;
  let omega = sqrt(9.81 * TWO_PI / u_w.shoreWave.y) * u_w.shoreWave.z;
  let lag = omega * extra.x * inverseSqrt(9.81 * clamp(-bed, 0.65, 14.0));
  return vec3f(lag, extra.yz) * (1.0 - smoothstep(28.0, 32.0, edge));
}

fn rockPhaseLag(xz: vec2f, bed: f32) -> f32 {
  return wavePath(xz, bed).x;
}
