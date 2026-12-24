// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// The last look: glow round bright things, film-like tones, a little lens.
@group(1) @binding(0) var from_t: texture_2d<f32>;
@group(1) @binding(1) var glow_t: texture_2d<f32>;
struct Out { @builtin(position) clip: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex fn full(@builtin(vertex_index) i: u32) -> Out {
    let p = vec2(f32((i << 1u) & 2u), f32(i & 2u));
    var o: Out; o.clip = vec4(p * vec2(2.0, -2.0) + vec2(-1.0, 1.0), 0.0, 1.0); o.uv = p; return o;
}
fn four(t: texture_2d<f32>, uv: vec2<f32>, r: f32) -> vec3<f32> {
    let e = r / vec2<f32>(textureDimensions(t));
    return 0.25 * (min(textureSampleLevel(t, edge, uv + e * vec2(-1.0, -1.0), 0.0).rgb, vec3(60.0)) + min(textureSampleLevel(t, edge, uv + e * vec2(1.0, -1.0), 0.0).rgb, vec3(60.0))
        + min(textureSampleLevel(t, edge, uv + e * vec2(-1.0, 1.0), 0.0).rgb, vec3(60.0)) + min(textureSampleLevel(t, edge, uv + e * vec2(1.0, 1.0), 0.0).rgb, vec3(60.0)));
}
@fragment fn down(i: Out) -> @location(0) vec4<f32> { return vec4(four(from_t, i.uv, 1.0), 1.0); }
@fragment fn up(i: Out) -> @location(0) vec4<f32> { return vec4(mix(four(from_t, i.uv, 0.5), four(glow_t, i.uv, 1.2), 0.62), 1.0); }
fn tone(x: vec3<f32>) -> vec3<f32> {
    // film's curve (Krzysztof Narkowicz's fit of ACES); very bright colours lose their colour, as on film
    let l = dot(x, vec3(0.2126, 0.7152, 0.0722));
    let v = mix(x, vec3(l), 0.55 * ease(1.2, 12.0, l));
    let y = clamp((v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14), vec3(0.0), vec3(1.0));
    return select(1.055 * pow(y, vec3(1.0 / 2.4)) - 0.055, y * 12.92, y < vec3(0.0031308));
}
@fragment fn finish(i: Out) -> @location(0) vec4<f32> {
    var uv = i.uv;
    let wide = f.size.x / f.size.y;
    // drops on the glass bend what is behind them
    if (f.size.w > 0.0) {
        for (var k = 0u; k < 22u; k++) {
            let when = floor(f.eye.w / 2.6 + hash1(k * 5u)); let u = fract(f.eye.w / 2.6 + hash1(k * 5u));
            let s = u32(when) * 31u + k * 5u;
            var c = vec2(hash1(s + 1u), hash1(s + 2u)); c.y += u * u * 0.05;
            let r = (0.008 + 0.022 * pow(hash1(s + 3u), 3.0)) * f.size.w * (1.0 - u);
            let d = (i.uv - c) * vec2(wide, 1.0) / r;
            let l = dot(d, d);
            if (l < 1.0) { uv = c - (i.uv - c) * 3.0 * (1.0 - 0.4 * l) + d * 0.01; break; }
        }
    }
    let q = uv - 0.5; let r2 = dot(q * vec2(wide, 1.0), q * vec2(wide, 1.0));
    var c = textureSampleLevel(from_t, edge, uv, 0.0).rgb;
    c.r = textureSampleLevel(from_t, edge, uv + q * r2 * 0.0022, 0.0).r;
    c.b = textureSampleLevel(from_t, edge, uv - q * r2 * 0.0022, 0.0).b;
    c = mix(c, textureSampleLevel(glow_t, edge, uv, 0.0).rgb, 0.075);
    c *= 0.62 * f.sun_c.w * (1.0 - 0.22 * r2);
    // a little more bite between light and shade
    c = 0.20 * pow(max(c, vec3(0.0)) / 0.20, vec3(1.16));
    c = max(mix(vec3(dot(c, vec3(0.2126, 0.7152, 0.0722))), c, 0.98), vec3(0.0));
    c = tone(c);
    c += (hash1(u32(i.clip.x) + u32(i.clip.y) * 4099u + u32(f.eye.w * 60.0) * 7919u) - 0.5) * 0.012;
    return vec4(c, 1.0);
}
