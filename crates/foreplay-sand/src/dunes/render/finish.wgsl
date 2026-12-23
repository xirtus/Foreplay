// SPDX-License-Identifier: MPL-2.0
@group(1) @binding(0) var scene_t: texture_2d<f32>;
@group(1) @binding(1) var air_t: texture_2d<f32>;
struct Full { @builtin(position) pos: vec4f, @location(0) uv: vec2f }
@vertex fn vs_full(@builtin(vertex_index) i: u32) -> Full { let q = vec2f(f32((i << 1u) & 2u), f32(i & 2u)); return Full(vec4f(q * 2. - 1., 0., 1.), vec2f(q.x, 1. - q.y)); }
fn way(uv: vec2f) -> vec3f { let q = g.back * vec4f(uv.x * 2. - 1., 1. - uv.y * 2., .5, 1.); return normalize(q.xyz / q.w - g.eye.xyz); }
fn dist_at(c: vec2i) -> f32 { let n = vec2i(textureDimensions(scene_t)); let d = textureLoad(scene_t, clamp(c, vec2i(0), n - 1), 0).a; return select(d, 1e5, d <= 0.); }
// the half-size air, from those of its pixels that looked as far as this one
fn air_for(uv: vec2f, far: f32) -> vec4f {
    let n = vec2f(textureDimensions(air_t)); let full = vec2f(textureDimensions(scene_t)); let q = uv * n - .5; let b = floor(q); var s = vec4f(0.); var w = 0.;
    for (var j = -1; j <= 2; j++) { for (var i = -1; i <= 2; i++) {
        let c = clamp(b + vec2f(f32(i), f32(j)), vec2f(0.), n - 1.); let e = dist_at(vec2i((c + .5) / n * full)); let o = q - (b + vec2f(f32(i), f32(j)));
        let k = exp(-dot(o, o) * .55) * (1e-4 + exp(-abs(log(e / far)) * 9.)); s += textureLoad(air_t, vec2i(c), 0) * k; w += k;
    } }
    return s / w;
}
fn film(x: vec3f) -> vec3f { // soft shoulder, colours that pale as they burn
    let a = mat3x3f(.842, .0784, .0792, .0423, .878, .0792, .0424, .0784, .879); let v = clamp((log2(max(transpose(a) * x, vec3f(1e-6))) + 11.0) / 15.6, vec3f(0.), vec3f(1.)); let q = v * v; let f = q * q;
    let y = 15.5 * f * q - 40.14 * f * v + 31.96 * f - 6.868 * q * v + .4298 * q + .1191 * v - .00232; return y;
}
@fragment fn fs_finish(v: Full) -> @location(0) vec4f {
    let s = i32(g.res.z); var o = vec3f(0.); let c0 = vec2i(v.pos.xy) * s;
    for (var j = 0; j < s; j++) { for (var i = 0; i < s; i++) {
        let c = c0 + vec2i(i, j); let uv = (vec2f(c) + .5) / (g.res.xy * g.res.z); let t = textureLoad(scene_t, c, 0); let d = way(uv); var x = t.rgb;
        let far = select(t.a, 1e5, t.a <= 0.);
        if (t.a > 0.) { // haze: thickest low down, the colour of the sky behind it
            let k = 1. / 420.; let b = d.y * k; let y = max(g.eye.y, 0.); let run = select((1. - exp(-b * far)) / b, far, abs(b * far) < 1e-4); let a = 1. - exp(-g.sun_c.w * exp(-y * k) * run * vec3f(.85, 1., 1.25));
            x = mix(x, haze_color(d), a);
        }
        let q = air_for(uv, far); x = x * q.a + q.rgb; x *= g.above.w; o += x / (1. + max(x.x, max(x.y, x.z)) * .12);
    } }
    o /= f32(s * s); o = o / max(1. - max(o.x, max(o.y, o.z)) * .12, .05);
    var y = film(o); let l = dot(y, vec3f(.2126, .7152, .0722)); y = pow(max(mix(vec3f(l), y, 1.34), vec3f(0.)), vec3f(1.22));
    let e = v.uv - .5; y *= 1. - .32 * dot(e, e); y += (h21(v.pos.xy + fract(g.eye.w) * 91.) - .5) / 170.;
    return vec4f(y, 1.);
}
