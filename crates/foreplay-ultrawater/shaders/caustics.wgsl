// Generated from Ultra Water (MIT, (c) 2026 Humpalumps) src/water/Caustics.js CAUSTICS_WGSL
// by tools/extract-shaders.mjs. Do not edit by hand: change the generator or port the change.
struct CausticUniforms {
  sunDir: vec4f,    // xyz = sunDir (towards sun), w = depth / L
  gridInfo: vec4f,  // x = cells, y = lod, z = margin, w = res
  maskRf: vec4f,    // xyz = rgb channel mask, w = unused
  flatOff: vec4f,   // xy = flat-water rf.xz / -rf.y precomputed on CPU
};

@group(0) @binding(0) var<uniform> u_c: CausticUniforms;
@group(0) @binding(1) var slopeArray: texture_2d_array<f32>;
@group(0) @binding(2) var linRepSmp: sampler;

struct CausticOut {
  @builtin(position) clip: vec4f,
  @location(0) oldPos: vec2f,
};

fn slopeBSpline(i: vec2f, cells: f32, lod: f32) -> vec2f {
  // The selected slope mip is exactly cells wide. Every vertex lies on a
  // texel centre, including the repeated margins. Fold the cubic weights
  // at compile time while keeping the original f32 order of operations.
  const f = vec2f(0.0);
  const f2 = f * f;
  const f3 = f2 * f;
  let w0 = (1.0 - 3.0 * f + 3.0 * f2 - f3) / 6.0;
  let w1 = (4.0 - 6.0 * f2 + 3.0 * f3) / 6.0;
  let w2 = (1.0 + 3.0 * f + 3.0 * f2 - 3.0 * f3) / 6.0;
  let w3 = f3 / 6.0;
  let g0 = w0 + w1;
  let g1 = w2 + w3;
  let h0 = (i - 0.5 + w1 / g0) / cells;
  let h1 = (i + 1.5 + w3 / g1) / cells;
  return g0.y * (
    g0.x * textureSampleLevel(slopeArray, linRepSmp, h0, 2, lod).xy +
    g1.x * textureSampleLevel(slopeArray, linRepSmp, vec2f(h1.x, h0.y), 2, lod).xy
  ) + g1.y * (
    g0.x * textureSampleLevel(slopeArray, linRepSmp, vec2f(h0.x, h1.y), 2, lod).xy +
    g1.x * textureSampleLevel(slopeArray, linRepSmp, h1, 2, lod).xy
  );
}

@vertex
fn vs_caustics(@location(0) pos: vec2f) -> CausticOut {
  let cells = u_c.gridInfo.x;
  let lod = u_c.gridInfo.y;
  let margin = u_c.gridInfo.z;
  let res = u_c.gridInfo.w;
  let sun = u_c.sunDir.xyz;

  let i = pos + 0.5 * cells;
  let t = (i + 0.5) / cells;
  let s = slopeBSpline(i, cells, lod);
  let r = refract(-sun, normalize(vec3f(-s.x, 1.0, -s.y)), 0.751879699);
  var d = (r.xz / max(-r.y, 0.05) - u_c.flatOff.xy) * u_c.sunDir.w;
  d = clamp(d, vec2f(-margin), vec2f(margin));
  let landed = t + d;
  // WebGPU clip Y=+1 is row 0 (uv.y=0), matching entryXZ / 12 sampling registration
  return CausticOut(vec4f(landed.x * 2.0 - 1.0, 1.0 - landed.y * 2.0, 0.0, 1.0), t * res);
}

@fragment
fn fs_caustics(i: CausticOut) -> @location(0) vec4f {
  let a = dpdx(i.oldPos);
  let b = dpdy(i.oldPos);
  let ratio = min(abs(a.x * b.y - a.y * b.x), 16.0);
  return vec4f(u_c.maskRf.rgb * ratio, 0.0);
}
