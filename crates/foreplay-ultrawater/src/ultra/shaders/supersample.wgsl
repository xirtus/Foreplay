// uw4-beyond: gamma-correct k x k box downsample of the supersampled composite.
// The composite holds sRGB-encoded values in a UNORM target (PostFX encodes
// itself), so decode, average in linear light, encode again.
@group(0) @binding(0) var src: texture_2d<f32>;

struct P { k: u32, };
@group(0) @binding(1) var<uniform> u: P;

@vertex
fn vs_full(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let uv = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4f(uv * 2.0 - 1.0, 0.0, 1.0);
}

fn toLinear(c: vec3f) -> vec3f {
  return select(pow((c + 0.055) / 1.055, vec3f(2.4)), c / 12.92, c <= vec3f(0.04045));
}
fn toSrgb(c: vec3f) -> vec3f {
  return select(1.055 * pow(c, vec3f(1.0 / 2.4)) - 0.055, c * 12.92, c <= vec3f(0.0031308));
}

@fragment
fn fs_down(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let base = vec2i(pos.xy) * i32(u.k);
  var acc = vec3f(0.0);
  for (var y = 0u; y < u.k; y++) {
    for (var x = 0u; x < u.k; x++) {
      acc += toLinear(textureLoad(src, base + vec2i(i32(x), i32(y)), 0).rgb);
    }
  }
  let n = f32(u.k * u.k);
  return vec4f(toSrgb(clamp(acc / n, vec3f(0.0), vec3f(1.0))), 1.0);
}
