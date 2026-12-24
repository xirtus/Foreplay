// SPDX-License-Identifier: MPL-2.0
// A photographer's table: a sheet of paper lit from behind the water, and the film in the camera.
struct Stage { top: vec4f, low: vec4f, size: vec4f }
@group(0) @binding(0) var<uniform> g: Stage;
@group(0) @binding(1) var hdr_t: texture_2d<f32>;
struct Full { @builtin(position) clip: vec4f, @location(0) uv: vec2f }
@vertex fn full_vs(@builtin(vertex_index) i: u32) -> Full {
    let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    return Full(vec4f(p * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), 0.0, 1.0), p);
}
@fragment fn paper_fs(i: Full) -> @location(0) vec4f {
    let q = (i.uv - vec2f(0.5, g.top.w)) * vec2f(g.size.x / g.size.y, 1.0);
    let lamp = exp(-dot(q, q) * g.low.w);
    return vec4f(mix(g.low.rgb, g.top.rgb, lamp), 1.0);
}
fn film(x: vec3f) -> vec3f {
    // straight up to two thirds, then a soft shoulder that reaches white at 2.2
    let a = vec3f(0.66); let t = max(x - a, vec3f(0.0)) / 1.54;
    let y = min(x, a) + (1.0 - a) * (1.0 - pow(max(1.0 - t, vec3f(0.0)), vec3f(4.53)));
    return select(1.055 * pow(max(y, vec3f(0.0)), vec3f(1.0 / 2.4)) - 0.055, y * 12.92, y < vec3f(0.0031308));
}
@fragment fn film_fs(i: Full) -> @location(0) vec4f {
    let c = textureLoad(hdr_t, vec2i(i.clip.xy), 0).rgb;
    let grain = fract(52.9829189 * fract(dot(floor(i.clip.xy), vec2f(0.06711056, 0.00583715)))) - 0.5;
    return vec4f(film(c * g.size.z) + grain / 255.0, 1.0);
}
