// SPDX-License-Identifier: MPL-2.0
@group(0) @binding(0) var hdr: texture_2d<f32>;
@group(0) @binding(1) var<uniform> t: vec4f;       // exposure, samples per side, bloom, unused
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}
fn film(x: vec3f) -> vec3f {
    // filmic curve (Hable) with a white point of 6
    let a = x * (0.22 * x + 0.03) + 0.002;
    let b = x * (0.22 * x + 0.3) + 0.06;
    let w = (6.0 * (0.22 * 6.0 + 0.03) + 0.002) / (6.0 * (0.22 * 6.0 + 0.3) + 0.06) - 0.0333;
    return clamp((a / b - 0.0333) / w, vec3f(0.0), vec3f(1.0));
}
fn toned(p: vec2i) -> vec3f {
    let s = vec2i(textureDimensions(hdr)) - 1;
    return film(textureLoad(hdr, clamp(p, vec2i(0), s), 0).rgb * t.x * 2.2);
}
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    let k = i32(t.y);
    let base = vec2i(floor(pos.xy)) * k;
    var c = vec3f(0.0);
    for (var y = 0; y < k; y++) { for (var x = 0; x < k; x++) { c += toned(base + vec2i(x, y)); } }
    c /= f32(k * k);
    if (k == 1) {
        // one sample a pixel: soften steps along strong edges
        let w = vec3f(0.3, 0.6, 0.1);
        let l = dot(toned(base + vec2i(-1, 0)), w); let r = dot(toned(base + vec2i(1, 0)), w);
        let u = dot(toned(base + vec2i(0, -1)), w); let d = dot(toned(base + vec2i(0, 1)), w);
        let m = dot(c, w);
        let hi = max(max(l, r), max(max(u, d), m)); let lo = min(min(l, r), min(min(u, d), m));
        if (hi - lo > max(0.04, hi * 0.12)) {
            let g = vec2f(u - d, l - r) * vec2f(-1.0, 1.0);
            let q = normalize(g + vec2f(1e-5)) * 1.0;
            let a = toned(base + vec2i(round(q))); let b = toned(base - vec2i(round(q)));
            c = mix(c, (a + b) * 0.5, 0.5);
        }
    }
    c = pow(c, vec3f(1.0 / 2.2));
    let n = fract(52.9829189 * fract(dot(pos.xy, vec2f(0.06711056, 0.00583715)))) - 0.5;
    return vec4f(c + n / 255.0, 1.0);
}
