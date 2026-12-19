// Generated from Ultra Water (MIT, (c) 2026 Humpalumps) src/scene/sky.js
// by tools/extract-shaders.mjs. Do not edit by hand: change the generator or port the change.
@group(0) @binding(0) var dst: texture_storage_3d<rgba8unorm, write>;

fn site(cell: vec3i, period: i32) -> vec3f {
  let i = vec3u(cell & vec3i(period - 1));
  var h = (i.x * 1597334677u) ^ (i.y * 3812015801u) ^ (i.z * 2798796415u) ^ 0xf24512a9u;
  h = (h ^ (h >> 16u)) * 0x7feb352du;
  h = (h ^ (h >> 15u)) * 0x846ca68bu;
  h ^= h >> 16u;
  return vec3f(vec3u(h, h >> 10u, h >> 20u) & vec3u(1023u)) / 1023.0;
}

fn valueNoise(uv: vec3f, period: i32) -> f32 {
  let p = uv * f32(period);
  let i = vec3i(p);
  let u = smoothstep(vec3f(0.0), vec3f(1.0), fract(p));
  var v = 0.0;
  for (var k = 0; k < 8; k++) {
    let corner = vec3i(k & 1, (k >> 1u) & 1, k >> 2u);
    let w = mix(1.0 - u, u, vec3f(corner));
    v += site(i + corner, period).x * w.x * w.y * w.z;
  }
  return v;
}

fn cellular(uv: vec3f, period: i32) -> f32 {
  let p = uv * f32(period);
  let i = vec3i(p);
  var r2 = 1.0;
  for (var z = -1; z <= 1; z++) {
    for (var y = -1; y <= 1; y++) {
      for (var x = -1; x <= 1; x++) {
        let cell = i + vec3i(x, y, z);
        let delta = p - (vec3f(cell) + site(cell, period));
        r2 = min(r2, dot(delta, delta));
      }
    }
  }
  return 1.0 - sqrt(r2);
}

@compute @workgroup_size(4, 4, 4)
fn cs_cloud_noise(@builtin(global_invocation_id) id: vec3u) {
  let uv = (vec3f(id) + 0.5) / 96.0;
  let weather = mix(valueNoise(uv, 8), valueNoise(uv, 16), 0.28);
  let billow = mix(cellular(uv, 16), cellular(uv, 32), 0.33);
  // The previously unused alpha channel carries the fine turbulent edges.
  // A whole number of periods keeps the field continuous across its seams.
  textureStore(dst, vec3i(id), vec4f(mix(weather, billow, 0.33), billow, valueNoise(uv, 32), valueNoise(uv, 64)));
}
