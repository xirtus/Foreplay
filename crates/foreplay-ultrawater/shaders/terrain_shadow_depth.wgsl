// Generated from Ultra Water (MIT, (c) 2026 Humpalumps) src/scene/terrain.js SHADOW_DEPTH_WGSL
// by tools/extract-shaders.mjs. Do not edit by hand: change the generator or port the change.
const HELMET_FIRST = 33945u;
fn riderPose(m: mat4x4f) -> mat4x4f {
  let pivot = vec3f(0.0, 1.249, 0.043);
  // Partial compensation only, up to about seven degrees on either axis.
  let tilt = clamp(vec2f(m[0].y, m[2].y) * vec2f(0.25, 0.36), vec2f(-0.12), vec2f(0.12));
  let right = normalize(vec3f(1.0, -tilt.x, 0.0));
  let up = normalize(vec3f(tilt.x, 1.0, tilt.y));
  let rotation = mat3x3f(right, up, cross(right, up));
  return m * mat4x4f(vec4f(right, 0.0), vec4f(up, 0.0), vec4f(rotation[2], 0.0),
                     vec4f(pivot - rotation * pivot, 1.0));
}

struct ShadowDraw {
  mode: u32,
  baseInst: u32,
  rough: f32,
  metal: f32,
};

@group(0) @binding(0) var<uniform> u_lightVP: mat4x4f;
@group(1) @binding(0) var<uniform> u_sdraw: ShadowDraw;
@group(1) @binding(1) var<storage, read> models: array<mat4x4f>;

@vertex
fn vs_shadow(@location(0) pos: vec3f, @builtin(instance_index) ii: u32,
             @builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
  var m = models[u_sdraw.baseInst + ii];
  if (u_sdraw.mode == 6u && vi >= HELMET_FIRST) { m = riderPose(m); }
  let wp = m * vec4f(pos, 1.0);
  return u_lightVP * wp;
}
