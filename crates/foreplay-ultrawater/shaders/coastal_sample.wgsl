// Generated from Ultra Water (MIT, (c) 2026 Humpalumps) src/water/CoastalMemory.js coastalSampleWGSL()
// by tools/extract-shaders.mjs. Do not edit by hand: change the generator or port the change.
@group(0) @binding(__BINDING__) var coveHistory: texture_2d_array<f32>;

fn coastalSample(xz: vec2f) -> vec4f {
  let delta = xz - vec2f(0.0, 144.0);
  let radius = max(abs(delta.x), abs(delta.y));
  if (radius >= 32.0) { return vec4f(0.0); }
  let uv = delta * (1.0 / 64.0) + 0.5;
  let tick = u_w.camPosTime.w * 60.0;
  // At an even tick the preceding snapshot is odd. Over this interval
  // move from the odd layer to the newly completed even layer, then reverse.
  let oddWeight = abs(fract(tick * 0.5) * 2.0 - 1.0);
  let seam = 1.0 - smoothstep(28.0, 32.0, radius);
  let toEye = u_w.camPosTime.xyz - vec3f(0.0, 0.0, 144.0);
  let fade = 1.0 - smoothstep(44100.0, 62500.0, dot(toEye, toEye));
  if (fade == 0.0) { return vec4f(0.0); }
  // Exact tick endpoints have just one contributor. Never snap a
  // fractional interval, including one very close to a tick boundary.
  if (oddWeight == 0.0 || oddWeight == 1.0) {
    return textureSampleLevel(coveHistory, linClampSmp, uv, i32(oddWeight), 0.0) * (seam * fade);
  }
  let even = textureSampleLevel(coveHistory, linClampSmp, uv, 0, 0.0);
  let odd = textureSampleLevel(coveHistory, linClampSmp, uv, 1, 0.0);
  return mix(even, odd, oddWeight) * (seam * fade);
}
