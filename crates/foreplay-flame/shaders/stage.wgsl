// SPDX-License-Identifier: MPL-2.0
// The stage of the `flame` program: ground, boxes and bars, found ray by ray, under the smoke's
// shadow and the fire's light.

struct Stage {
    view_proj: mat4x4f,
    inv_view_proj: mat4x4f,
    eye: vec4f,             // w = boxes
    sun: vec4f,             // w = bars
    sun_colour: vec4f,      // w = kind of ground
    sky: vec4f,             // w = brightness of glowing iron
    sun_size: vec4f,        // width, height, size of a pixel a metre away
};
struct Block { mid: vec4f, half: vec4f, colour: vec4f };
struct Rod { a: vec4f, b: vec4f, glow: vec4f };         // w = radius
@group(0) @binding(0) var<uniform> s: Stage;
@group(0) @binding(1) var<storage, read> blocks: array<Block>;
@group(0) @binding(2) var<storage, read> rods: array<Rod>;
@group(0) @binding(5) var<storage, read> balls: array<vec4f>;  // round all rods, then round every eight

@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}
fn hash(c: vec2f) -> f32 {
    var h = (bitcast<u32>(i32(c.x)) * 0x8da6b343u) ^ (bitcast<u32>(i32(c.y)) * 0xd8163841u);
    h ^= h >> 13u; h *= 0x5bd1e995u; h ^= h >> 15u; h *= 0x5bd1e995u; h ^= h >> 13u;
    return f32(h & 0xffffffu) / 16777215.0;
}
fn noise(q: vec2f) -> f32 {
    let c = floor(q); let t = fract(q); let f = t * t * (3.0 - 2.0 * t);
    return mix(mix(hash(c), hash(c + vec2f(1.0, 0.0)), f.x), mix(hash(c + vec2f(0.0, 1.0)), hash(c + vec2f(1.0, 1.0)), f.x), f.y);
}
/// Roughness of the ground at `q`, with nothing finer than `size`.
fn bumps(q: vec2f, size: f32) -> f32 {
    var sum = 0.0; var a = 0.5; var f = 0.13;
    for (var i = 0; i < 11; i++) {
        sum += a * mix(0.5, noise(q * f + f32(i) * 13.7), 1.0 - smoothstep(0.25, 0.6, f * size));
        a *= 0.6; f *= 2.1;
    }
    return sum;
}
fn sky(d: vec3f) -> vec3f {
    let up = max(d.y, 0.0);
    let haze = exp(-up * 5.0);
    let c = max(dot(d, s.sun.xyz), 0.0);
    return s.sky.rgb * mix(vec3f(0.42, 0.68, 1.25), vec3f(1.25, 1.18, 1.10), haze) + s.sun_colour.rgb * (0.05 * pow(c, 8.0) + 0.25 * pow(c, 200.0) + 30.0 * smoothstep(0.99994, 0.99997, c));
}
struct Hit { t: f32, n: vec3f, colour: vec3f, shine: vec3f, what: u32 };
fn block(i: u32, o: vec3f, d: vec3f, h: ptr<function, Hit>) {
    let b = blocks[i];
    let inv = 1.0 / select(d, vec3f(1e-6), abs(d) < vec3f(1e-6));
    let a0 = (b.mid.xyz - b.half.xyz - o) * inv; let a1 = (b.mid.xyz + b.half.xyz - o) * inv;
    let lo = min(a0, a1); let hi = max(a0, a1);
    let near = max(lo.x, max(lo.y, lo.z));
    if (near < 1e-3 || near > (*h).t || near > min(hi.x, min(hi.y, hi.z))) { return; }
    let n = -sign(d) * step(vec3f(near), lo);
    *h = Hit(near, n, b.colour.rgb, vec3f(0.0), 2u);
}
fn rod(i: u32, o: vec3f, d: vec3f, h: ptr<function, Hit>) {
    let r = rods[i];
    let ba = r.b.xyz - r.a.xyz; let oa = o - r.a.xyz;
    let baba = dot(ba, ba); let bard = dot(ba, d); let baoa = dot(ba, oa); let rdoa = dot(d, oa); let oaoa = dot(oa, oa);
    let a = baba - bard * bard;
    let b = baba * rdoa - baoa * bard;
    let c = baba * oaoa - baoa * baoa - r.a.w * r.a.w * baba;
    let q = b * b - a * c;
    if (q < 0.0) { return; }
    var t = (-b - sqrt(q)) / max(a, 1e-9);
    let y = baoa + t * bard;
    var n = vec3f(0.0);
    if (y > 0.0 && y < baba) { n = (oa + d * t - ba * y / baba) / r.a.w; }
    else {
        let oc = select(o - r.b.xyz, oa, y <= 0.0);
        let bb = dot(d, oc); let g = bb * bb - (dot(oc, oc) - r.a.w * r.a.w);
        if (g < 0.0) { return; }
        t = -bb - sqrt(g);
        n = (oc + d * t) / r.a.w;
    }
    if (t < 1e-3 || t > (*h).t) { return; }
    *h = Hit(t, n, vec3f(r.b.w, r.b.w * 0.9, r.b.w * 0.82), r.glow.rgb * s.sky.w, 3u);
}
/// Whether a ray comes through a ball before `far`.
fn meets(b: vec4f, o: vec3f, d: vec3f, far: f32) -> bool {
    let m = b.xyz - o; let along = dot(m, d); let mm = dot(m, m) - b.w * b.w;
    return mm < 0.0 || (along > 0.0 && along * along > mm && mm < far * 2.0 * along);
}
fn first(o: vec3f, d: vec3f, far: f32) -> Hit {
    var h = Hit(far, vec3f(0.0), vec3f(0.0), vec3f(0.0), 0u);
    if (d.y < -1e-5) { let t = -o.y / d.y; if (t > 1e-3 && t < far) { h = Hit(t, vec3f(0.0, 1.0, 0.0), vec3f(0.0), vec3f(0.0), 1u); } }
    for (var i = 0u; i < u32(s.eye.w); i++) { block(i, o, d, &h); }
    let many = u32(s.sun.w);
    if (many == 0u || !meets(balls[0], o, d, h.t)) { return h; }
    for (var g = 0u; g * 8u < many; g++) {
        if (!meets(balls[g + 1u], o, d, h.t)) { continue; }
        for (var i = g * 8u; i < min(g * 8u + 8u, many); i++) { rod(i, o, d, &h); }
    }
    return h;
}
struct Out { @location(0) colour: vec4f, @builtin(frag_depth) depth: f32 };
@fragment fn fs(@builtin(position) pos: vec4f) -> Out {
    let uv = pos.xy / s.sun_size.xy;
    let w = s.inv_view_proj * vec4f(uv * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), 0.5, 1.0);
    let d = normalize(w.xyz / w.w - s.eye.xyz);
    var h = first(s.eye.xyz, d, 4000.0);
    if (h.what == 0u) { return Out(vec4f(sky(d), 1.0), 0.0); }
    let q = s.eye.xyz + d * h.t;
    let px = h.t * s.sun_size.z;
    var n = h.n;
    var white = h.colour;
    if (h.what == 1u) {
        let e = max(px, 0.02);
        let size = px / max(-d.y, 0.05);
        let b = bumps(q.xz, size);
        let steep = 1.3;
        n = normalize(vec3f((b - bumps(q.xz + vec2f(e, 0.0), size)) / e * steep * 0.12, 1.0, (b - bumps(q.xz + vec2f(0.0, e), size)) / e * steep * 0.12));
        let spots = bumps(q.xz * 0.21 + 40.0, size);
        white = mix(vec3f(0.17, 0.13, 0.095), vec3f(0.36, 0.29, 0.21), smoothstep(0.35, 0.8, b * 0.6 + spots * 0.6));
        if (s.sun_colour.w > 0.5) { white = vec3f(0.075, 0.074, 0.072) * (0.6 + 0.9 * b) * mix(0.75, 1.1, spots); }
    } else if (h.what == 2u) {
        let side = select(select(q.xy, q.zy, abs(n.x) > 0.5), q.xz, abs(n.y) > 0.5);
        white *= 0.62 + 0.75 * bumps(side * 1.7, px);
    }
    let o = q + n * 0.01 + h.n * 0.01;
    var sun = max(dot(n, s.sun.xyz), 0.0);
    if (sun > 0.0 && first(o, s.sun.xyz, 400.0).what != 0u) { sun = 0.0; }
    let sky_ = mix(vec3f(0.42, 0.36, 0.30) * 0.45, vec3f(1.0), n.y * 0.5 + 0.5) * s.sky.rgb;
    var c = white * (s.sun_colour.rgb * sun * veil_sun(o) + sky_ * veil_sky(o + n * 0.5) + veil_fire(q, n)) + h.shine;
    let far = 1.0 - exp(-h.t / 2600.0);
    c = mix(c, sky(normalize(vec3f(d.x, 0.02, d.z))), far);
    let p = s.view_proj * vec4f(q, 1.0);
    return Out(vec4f(c, 1.0), p.z / p.w);
}

@group(0) @binding(3) var hdr: texture_2d<f32>;
@group(0) @binding(4) var lin: sampler;
@fragment fn develop(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    let n = vec2f(textureDimensions(hdr));
    var c = textureLoad(hdr, vec2i(pos.xy), 0).rgb;
    // bright light spills a little in every lens
    var glow = vec3f(0.0); var all_ = 0.0;
    for (var i = 1; i < 40; i++) {
        let a = f32(i) * 2.39996; let r = sqrt(f32(i) / 40.0) * 0.045 * n.y;
        let w = 1.0 / (1.0 + r * 0.05);
        glow += min(textureSampleLevel(hdr, lin, (pos.xy + vec2f(cos(a), sin(a)) * r) / n, 0.0).rgb, vec3f(30.0)) * w; all_ += w;
    }
    c = mix(c, glow / all_, 0.045);
    // film: light that is too strong turns white slowly, through its own hue
    let m = mat3x3f(0.8566, 0.1373, 0.1119, 0.0951, 0.7612, 0.0768, 0.0483, 0.1014, 0.8113);
    var v = clamp((log2(max(m * c, vec3f(1e-6))) + 10.0) / 15.0, vec3f(0.0), vec3f(1.0));
    let v2 = v * v; let v4 = v2 * v2;
    v = 15.5 * v4 * v2 - 40.14 * v4 * v + 31.96 * v4 - 6.868 * v2 * v + 0.4298 * v2 + 0.1191 * v - 0.00232;
    v = max(v, vec3f(0.0));
    let grey = dot(v, vec3f(0.2126, 0.7152, 0.0722));
    v = max(grey + (pow(v, vec3f(1.12)) - pow(grey, 1.12)) * 1.5 + pow(grey, 1.12) - grey, vec3f(0.0));
    let back = mat3x3f(1.1968, -0.1524, -0.1387, -0.1203, 1.1598, -0.0992, -0.0765, -0.0074, 1.2379);
    return vec4f(clamp(back * v, vec3f(0.0), vec3f(1.0)), 1.0);
}
