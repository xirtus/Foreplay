// Generated from Ultra Water (MIT, (c) 2026 Humpalumps) src/engine/PostFX.js
// by tools/extract-shaders.mjs. Do not edit by hand: change the generator or port the change.
struct BloomPreUniforms {
  texelClamp: vec4f, // xy = source texel size (1/W, 1/H), z = clamp, w = unused
  curve: vec4f,      // threshold-knee, 2*knee, 0.25/knee, threshold
};

@group(0) @binding(0) var<uniform> u_bl: BloomPreUniforms;
@group(0) @binding(1) var srcTex: texture_2d<f32>;
@group(0) @binding(2) var linSmp: sampler;
@group(0) @binding(3) var dstTex: texture_storage_2d<rgba16float, write>;

fn luma(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }

fn preTap(uv: vec2f) -> vec3f {
  var c = max(textureSampleLevel(srcTex, linSmp, clamp(uv, vec2f(0.0), vec2f(1.0)), 0.0).rgb, vec3f(0.0));
  var l = max(luma(c), 1e-4);
  c *= min(1.0, u_bl.texelClamp.z / l);
  l = min(l, u_bl.texelClamp.z);
  let q = clamp(l - u_bl.curve.x, 0.0, u_bl.curve.y);
  return c * (max(u_bl.curve.z * q * q, l - u_bl.curve.w) / l);
}

fn karis(a: vec3f, b: vec3f, c: vec3f, d: vec3f, e: vec3f, f: vec3f,
         g: vec3f, h: vec3f, k: vec3f, j: vec3f, m: vec3f, n: vec3f, o: vec3f) -> vec4f {
  let g0 = (a + b + d + e) * 0.25;
  let g1 = (b + c + e + f) * 0.25;
  let g2 = (d + e + g + h) * 0.25;
  let g3 = (e + f + h + k) * 0.25;
  let g4 = (j + m + n + o) * 0.25;
  let w0 = 0.125 / (1.0 + luma(g0));
  let w1 = 0.125 / (1.0 + luma(g1));
  let w2 = 0.125 / (1.0 + luma(g2));
  let w3 = 0.125 / (1.0 + luma(g3));
  let w4 = 0.5   / (1.0 + luma(g4));
  let r = (g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4) / (w0 + w1 + w2 + w3 + w4);
  return vec4f(r, 1.0);
}

// Odd source dimensions do not have a 2:1 grid. Preserve the fractional
// sample locations on resize rather than rounding the image to even sizes.
@compute @workgroup_size(8, 8, 1)
fn cs_bloom_prefilter(@builtin(global_invocation_id) gid: vec3u) {
  let dim = textureDimensions(dstTex);
  if (gid.x >= dim.x || gid.y >= dim.y) { return; }
  let uv = (vec2f(gid.xy) + 0.5) / vec2f(dim);
  let t = u_bl.texelClamp.xy;
  let r = karis(
    preTap(uv + vec2f(-2.0,  2.0) * t), preTap(uv + vec2f(0.0,  2.0) * t), preTap(uv + vec2f(2.0,  2.0) * t),
    preTap(uv + vec2f(-2.0,  0.0) * t), preTap(uv),                          preTap(uv + vec2f(2.0,  0.0) * t),
    preTap(uv + vec2f(-2.0, -2.0) * t), preTap(uv + vec2f(0.0, -2.0) * t), preTap(uv + vec2f(2.0, -2.0) * t),
    preTap(uv + vec2f(-1.0,  1.0) * t), preTap(uv + vec2f(1.0,  1.0) * t),
    preTap(uv + vec2f(-1.0, -1.0) * t), preTap(uv + vec2f(1.0, -1.0) * t)
  );
  textureStore(dstTex, vec2i(gid.xy), r);
}

// For a 2:1 reduction, adjacent outputs share all but one row/column of
// their 3x3 wide taps and 2x2 inner taps. Store the two lattices separately.
// 181 filtered samples per 8x8 tile, down from 832. Keep preTap in f32.
var<workgroup> wide: array<vec3f, 100>;
var<workgroup> inner: array<vec3f, 81>;

@compute @workgroup_size(8, 8, 1)
fn cs_bloom_prefilter_tiled(@builtin(global_invocation_id) gid: vec3u,
                            @builtin(local_invocation_id) lid: vec3u,
                            @builtin(local_invocation_index) lane: u32) {
  let dim = textureDimensions(dstTex);
  let origin = vec2f(gid.xy - lid.xy);
  for (var k = lane; k < 100u; k += 64u) {
    let p = origin + vec2f(f32(k % 10u), f32(k / 10u)) - 0.5;
    wide[k] = preTap(p / vec2f(dim));
  }
  for (var k = lane; k < 81u; k += 64u) {
    let p = origin + vec2f(f32(k % 9u), f32(k / 9u));
    inner[k] = preTap(p / vec2f(dim));
  }
  // Even the lanes outside the final partial tile contribute halo samples.
  workgroupBarrier();
  if (gid.x >= dim.x || gid.y >= dim.y) { return; }
  let a = lid.x + 10u * lid.y;
  let b = lid.x + 9u * lid.y;
  let r = karis(
    wide[a + 20u], wide[a + 21u], wide[a + 22u],
    wide[a + 10u], wide[a + 11u], wide[a + 12u],
    wide[a],       wide[a + 1u],  wide[a + 2u],
    inner[b + 9u], inner[b + 10u], inner[b], inner[b + 1u]
  );
  textureStore(dstTex, vec2i(gid.xy), r);
}
