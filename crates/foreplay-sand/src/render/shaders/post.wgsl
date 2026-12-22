// Picture finishing: view distance, contact shadow, bloom, focus and the AgX curve.
struct Post {
    size: vec4f,   // width and height of the picture, of the source being read
    lens: vec4f,   // near, far, 1/proj.x, 1/proj.y
    grade: vec4f,  // exposure, bloom, vignette, saturation
    focus: vec4f,  // distance, aperture, time, contact shadow radius
    mood: vec4f,   // 0, 0, first bloom step, 0
}
@group(0) @binding(0) var<uniform> u: Post;
@group(0) @binding(1) var s: sampler;
@group(0) @binding(2) var a_t: texture_2d<f32>;
@group(0) @binding(3) var d_t: texture_2d<f32>;
@group(0) @binding(4) var ao_t: texture_2d<f32>;
@group(0) @binding(5) var b1_t: texture_2d<f32>;
@group(0) @binding(6) var b2_t: texture_2d<f32>;
@group(0) @binding(7) var b3_t: texture_2d<f32>;
@group(0) @binding(8) var m_t: texture_2d<f32>;

struct V { @builtin(position) pos: vec4f, @location(0) uv: vec2f }
@vertex fn vs(@builtin(vertex_index) i: u32) -> V { let q = vec2f(f32((i << 1u) & 2u), f32(i & 2u)); return V(vec4f(q * 2. - 1., 0., 1.), vec2f(q.x, 1. - q.y)); }

// In a pass of half the size a pixel's middle falls exactly between two of these: the quarter decides, or
// rounding would, row by row.
fn dist(uv: vec2f) -> f32 { let n = vec2f(textureDimensions(d_t)); return textureLoad(d_t, vec2i(clamp(uv * n + .25, vec2f(0.), n - 1.)), 0).r; }
fn view(uv: vec2f) -> vec3f { let d = dist(uv); return vec3f((uv.x * 2. - 1.) * u.lens.z * d, (1. - uv.y * 2.) * u.lens.w * d, -d); }
fn spin(p: vec2f) -> f32 { return fract(52.9829 * fract(dot(p, vec2f(.06711, .00583)))) * 6.283; }

@fragment fn fs_ao(v: V) -> @location(0) vec4f {
    let p = view(v.uv); if (-p.z > 60.) { return vec4f(1.); }
    let e = 2. / u.size.xy; let l = p - view(v.uv - vec2f(e.x, 0.)); let r = view(v.uv + vec2f(e.x, 0.)) - p; let b = p - view(v.uv + vec2f(0., e.y)); let t = view(v.uv - vec2f(0., e.y)) - p;
    let n = normalize(cross(select(r, l, abs(l.z) < abs(r.z)), select(t, b, abs(b.z) < abs(t.z)))); var a = spin(v.pos.xy); var o = 0.; let R = u.focus.w * clamp(-p.z, .35, 8.);
    for (var i = 0; i < 12; i++) { a += 2.39996; let k = R * sqrt((f32(i) + .5) / 12.) / -p.z * .9; let q = view(v.uv + vec2f(cos(a), sin(a)) * k * vec2f(u.size.y / u.size.x, 1.)) - p; let d2 = dot(q, q); o += max(dot(q, n) + .003 * p.z, 0.) / (sqrt(d2) + 1e-4) * (1. - smoothstep(0., R * R * 2.6, d2)); }
    return vec4f(clamp(1. - o / 12. * 1.9, 0., 1.));
}
@fragment fn fs_blur(v: V) -> @location(0) vec4f { var c = 0.; for (var i = -2; i < 2; i++) { for (var j = -2; j < 2; j++) { c += textureSampleLevel(a_t, s, v.uv + (vec2f(f32(i), f32(j)) + .5) * 2. / u.size.xy, 0.).r; } } return vec4f(c / 16.); }
@fragment fn fs_down(v: V) -> @location(0) vec4f {
    var c = vec3f(0.); var w = 0.;
    for (var j = -1; j <= 1; j++) { for (var i = -1; i <= 1; i++) {
        var q = min(textureSampleLevel(a_t, s, v.uv + vec2f(f32(i), f32(j)) / u.size.zw, 0.).rgb, vec3f(60.)); let l = max(q.r, max(q.g, q.b)); var k = f32((2 - abs(i)) * (2 - abs(j)));
        if (u.mood.z > .5) { q *= smoothstep(1.6, 4.5, l); k /= 1. + l * .25; } c += q * k; w += k; } }
    return vec4f(c / w, 1.);
}
fn agx(q: vec3f) -> vec3f {
    let a = mat3x3f(.842479062253094, .0423282422610123, .0423756549057051, .0784335999999992, .878468636469772, .0784336, .0792237451477643, .0791661274605434, .879142973793104);
    let b = mat3x3f(1.19687900512017, -.0528968517574562, -.0529716355144438, -.0980208811401368, 1.15190312990417, -.0980434501171241, -.0990297440797205, -.0989611768448433, 1.15107367264116);
    var v = clamp((log2(max(a * q, vec3f(1e-10))) + 12.47393) / 16.5, vec3f(0.), vec3f(1.)); let x2 = v * v; let x4 = x2 * x2;
    v = 15.5 * x4 * x2 - 40.14 * x4 * v + 31.96 * x4 - 6.868 * x2 * v + .4298 * x2 + .1191 * v - .00232;
    let l = dot(v, vec3f(.2126, .7152, .0722)); v = pow(max(v, vec3f(0.)), vec3f(1.22)); v = l + (v - l) * 1.30; // a little contrast back
    return pow(max(b * v, vec3f(0.)), vec3f(2.2));
}
@fragment fn fs_final(v: V) -> @location(0) vec4f {
    let uv = v.uv; let here = textureSampleLevel(a_t, s, uv, 0.); var c = here.rgb;
    if (u.focus.y > 0.) { // gather blur by distance from the focal plane; a bright speck counts for little, so that no glint turns into a disc
        let d0 = dist(uv); let co = clamp(abs(1. / d0 - 1. / u.focus.x) * u.focus.y, 0., 1.); var t = vec3f(0.); var w = 0.; var a = spin(v.pos.xy);
        for (var i = 0; i < 22; i++) {
            a += 2.39996; let r = sqrt(f32(i) / 22.); let q = uv + vec2f(cos(a), sin(a)) * r * .020 * vec2f(u.size.y / u.size.x, 1.) * co; let d = dist(q); let k = clamp(abs(1. / d - 1. / u.focus.x) * u.focus.y, 0., 1.);
            let z = min(textureSampleLevel(a_t, s, q, 0.).rgb, vec3f(30.)); let gw = select(1., .03, d < d0 - .02 && k < r * co * .7) / (1. + 1.2 * max(z.r, max(z.g, z.b))); t += z * gw; w += gw;
        }
        c = t / w;
    }
    c *= mix(1., textureSampleLevel(ao_t, s, uv, 0.).r, .85 * here.a); let m = textureSampleLevel(m_t, s, uv, 0.); c = c * (1. - m.a) + m.rgb;
    c += (textureSampleLevel(b1_t, s, uv, 0.).rgb * .5 + textureSampleLevel(b2_t, s, uv, 0.).rgb * .3 + textureSampleLevel(b3_t, s, uv, 0.).rgb * .3) * u.grade.y;
    let q = uv - .5; c = agx(c * (1. - u.grade.z * dot(q, q) * 1.1) * u.grade.x); let l = dot(c, vec3f(.2126, .7152, .0722)); c = max(l + (c - l) * u.grade.w, vec3f(0.));
    c = mix(c * 12.92, 1.055 * pow(max(c, vec3f(1e-5)), vec3f(1. / 2.4)) - .055, step(vec3f(.0031308), c));
    return vec4f(c + (fract(sin(dot(v.pos.xy, vec2f(12.9898, 78.233)) + u.focus.z) * 43758.5453) - .5) * .012, 1.);
}
@fragment fn fs_copy(v: V) -> @location(0) vec4f { return textureLoad(a_t, vec2i(v.pos.xy), 0); }
