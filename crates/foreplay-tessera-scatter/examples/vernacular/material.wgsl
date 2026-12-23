// SPDX-License-Identifier: MPL-2.0
// What the hand-built buildings (log cabin, tents, Moroccan houses) and their grounds are made of, and their light: sun with soft shadows, sky light with real
// shadows from SKY_VIEWS directions, light off the ground, and reflections.

struct Env {
    sun_vp: mat4x4f,
    sky_vp: array<mat4x4f, SKY_VIEWS>,
    sky_dir: array<vec4f, SKY_VIEWS>,
    streaks: array<vec4f, 64>,
    misc: vec4f,            // streak count, sun penumbra (uv), sun offset (m)
    sun: vec4f,
    sun_col: vec4f,
};
// streaks[0]: light inside a room, haze per metre, 1 = inside; from [1] on: bright spots that light the
// room, with their strength
@group(3) @binding(0) var<uniform> env: Env;
@group(3) @binding(1) var sun_map: texture_depth_2d;
@group(3) @binding(2) var sky_maps: texture_depth_2d_array;
@group(3) @binding(3) var cmp: sampler_comparison;

struct GBufferOut { @location(0) color: vec4f, @location(1) nrm: vec4f };

fn h1(x: u32) -> f32 {
    var h = x * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    return f32((h >> 22u) ^ h) / 4294967295.0;
}
struct Look { albedo: vec3f, rough: f32, f0: f32, metal: f32, occ: f32, n: vec3f, glow: vec3f, mirror: f32 };

fn bump(p: vec3f, n: vec3f, freq: f32, amount: f32) -> vec3f {
    let e = 0.35;
    let q = p * freq;
    let c = vnoise(q);
    let g = vec3f(vnoise(q + vec3f(e, 0.0, 0.0)) - c, vnoise(q + vec3f(0.0, e, 0.0)) - c, vnoise(q + vec3f(0.0, 0.0, e)) - c) / e;
    return normalize(n - (g - n * dot(g, n)) * amount);
}

// what a pane or water sees: sky, a line of trees, lawn
fn outside(d: vec3f) -> vec3f {
    let c = sky(d);
    let along = atan2(d.x, d.z) * 9.0;
    let top = 0.13 + 0.09 * fbm3(vec3f(along, 0.0, 1.0)) + 0.03 * vnoise(vec3f(along * 6.0, 2.0, 1.0));
    let leaf = vec3f(0.055, 0.075, 0.030) * (0.6 + 0.8 * vnoise(vec3f(along * 9.0, d.y * 60.0, 3.0)));
    var o = mix(c, leaf, smoothstep(top + 0.012, top - 0.012, d.y));
    return mix(o, vec3f(0.12, 0.15, 0.055), smoothstep(0.02, -0.02, d.y));
}

// warm porous stone: beds, pits, soot where rain does not reach (see `soot`)
fn travertine(s: ScatterSurface, o0: Look, w: vec3f, n0: vec3f, dist: f32) -> Look {
    var o = o0;
    let r = h1(s.seed); let r2 = h1(s.seed + 3u);
    var c = mix(vec3f(0.300, 0.236, 0.162), vec3f(0.465, 0.378, 0.268), r * 0.6 + 0.4 * r2);
    c = mix(c, vec3f(0.47, 0.30, 0.17), smoothstep(0.80, 1.0, r2) * 0.5);
    let bed = vnoise(vec3f(w.x * 0.7, w.y * 9.0 + 2.0 * vnoise(w * 0.9) + r * 30.0, w.z * 0.7));
    c *= 0.86 + 0.26 * bed;
    c *= 0.74 + 0.48 * fbm3(w * 1.3 + r * 5.0);
    c = mix(c, vec3f(0.45, 0.27, 0.145), smoothstep(0.50, 0.75, fbm3(w * vec3f(0.35, 0.16, 0.35) + 11.0)) * 0.45);
    c = mix(c, vec3f(0.20, 0.175, 0.14), smoothstep(0.42, 0.68, fbm3(w * vec3f(0.22, 0.08, 0.22) + 27.0)) * 0.58 * (1.0 - abs(n0.y)));
    // rain runs
    let run = vnoise(vec3f(w.x * 2.6, w.y * 0.16, w.z * 2.6)) * 0.6 + 0.4 * vnoise(vec3f(w.x * 7.0, w.y * 0.35, w.z * 7.0));
    c *= 1.0 - 0.55 * smoothstep(0.50, 0.78, run) * (1.0 - abs(n0.y));
    c = mix(c, vec3f(0.23, 0.215, 0.165), smoothstep(0.6, 1.0, n0.y) * smoothstep(0.30, 0.6, fbm3(w * 0.9 + 2.0)) * 0.75);
    c = mix(c, vec3f(0.10, 0.088, 0.072), smoothstep(0.1, -0.7, n0.y) * 0.55);
    // pits lie along the beds
    let q = w * vec3f(7.0, 26.0, 7.0);
    let near = smoothstep(60.0, 12.0, dist);
    let pit = smoothstep(0.66, 0.76, vnoise(q)) * smoothstep(0.35, 0.6, vnoise(w * vec3f(1.3, 5.0, 1.3) + 4.0));
    c *= 1.0 - 0.55 * pit * near;
    // clamp holes the scrap hunters left
    let hole = smoothstep(0.80, 0.87, vnoise(w * 4.6 + 31.0)) * (1.0 - abs(n0.y));
    c *= 1.0 - 0.50 * hole * step(s.a, 0.5);
    o.albedo = c; o.rough = 0.88;
    o.n = bump(w, n0, 9.0, 0.16 * smoothstep(90.0, 10.0, dist));
    return o;
}

// a: 0 white, 1 yellow, 2 porphyry, 3 grey granite, 4 white with purple veins, 5 aged white outside, 6 pink granite
fn marble(s: ScatterSurface, o0: Look, w: vec3f, n0: vec3f, dist: f32) -> Look {
    var o = o0;
    let r = h1(s.seed);
    let q = w + 3.0 * vec3f(vnoise(w * 0.7 + r * 9.0), vnoise(w * 0.7 + 5.0 + r * 9.0), vnoise(w * 0.7 + 9.0));
    let vein = smoothstep(0.045, 0.0, abs(vnoise(q * vec3f(1.6, 2.6, 1.6) + r * 40.0) - 0.5)) * smoothstep(0.35, 0.6, vnoise(w * 0.9 + 7.0));
    let fine = fbm3(w * 2.4 + r * 11.0);
    var c = vec3f(0.60, 0.565, 0.49) * (0.86 + 0.24 * fine) * (1.0 - 0.20 * vein);
    o.rough = 0.28;
    if (s.a > 0.5) { c = mix(vec3f(0.53, 0.36, 0.155), vec3f(0.62, 0.48, 0.265), fine) * (1.0 - 0.35 * vein); }
    if (s.a > 1.5) { c = mix(vec3f(0.165, 0.045, 0.045), vec3f(0.24, 0.085, 0.075), fine); c = mix(c, vec3f(0.42, 0.30, 0.27), smoothstep(0.76, 0.82, vnoise(w * 55.0)) * smoothstep(20.0, 4.0, dist)); }
    if (s.a > 2.5) { c = mix(vec3f(0.24, 0.25, 0.255), vec3f(0.36, 0.365, 0.36), fine); c *= 0.8 + 0.4 * vnoise(w * 40.0); }
    if (s.a > 3.5) { c = mix(vec3f(0.60, 0.55, 0.47), vec3f(0.34, 0.19, 0.20), smoothstep(0.45, 0.72, fbm3(q * 3.1)) * 0.60); }
    if (s.a > 4.5) {
        c = mix(vec3f(0.50, 0.44, 0.345), vec3f(0.66, 0.605, 0.51), r) * (0.78 + 0.42 * fine);
        let run = vnoise(vec3f(w.x * 4.0, w.y * 0.35, w.z * 4.0));
        c *= 1.0 - 0.40 * smoothstep(0.55, 0.82, run) * (1.0 - abs(n0.y));
        c = mix(c, vec3f(0.13, 0.12, 0.10), smoothstep(0.1, -0.7, n0.y) * 0.45);
        c = mix(c, vec3f(0.26, 0.245, 0.20), smoothstep(0.7, 1.0, n0.y) * 0.5);
        o.rough = 0.75;
        o.n = bump(w, n0, 14.0, 0.06 * smoothstep(60.0, 8.0, dist));
    }
    if (s.a > 5.5) { c = mix(vec3f(0.33, 0.255, 0.22), vec3f(0.46, 0.38, 0.33), fine) * (0.75 + 0.5 * vnoise(w * 34.0)); o.rough = 0.6; }
    o.albedo = c;
    return o;
}

// aux: 0 skin, 1 hair, 2 top, 3 trousers, 4 shoes
fn cloth(s: ScatterSurface) -> vec3f {
    let r = h1(s.seed + 17u); let k = u32(s.aux + 0.5);
    if (k == 0u) { return mix(vec3f(0.10, 0.050, 0.030), vec3f(0.55, 0.33, 0.23), r); }
    if (k == 1u) { return mix(vec3f(0.01), vec3f(0.35, 0.22, 0.06), step(0.7, r)); }
    if (k == 4u) { return vec3f(0.55); }
    let h = select(h1(s.seed + 5u), 0.55 + 0.15 * h1(s.seed + 9u), k == 3u);
    let c = clamp(abs(fract(vec3f(h) + vec3f(0.0, 0.6667, 0.3333)) * 6.0 - 3.0) - 1.0, vec3f(0.0), vec3f(1.0));
    return select(mix(vec3f(0.75), c * 0.75 + 0.02, step(0.25, r)), c * 0.12 + 0.02, k == 3u);
}

// a: 0 forum, 1 rocky valley, 2 town square
fn earth(s: ScatterSurface, o0: Look, w: vec3f, n0: vec3f, dist: f32) -> Look {
    var o = o0;
    o.rough = 0.95;
    let fine = mix(1.0, 0.60 + 0.8 * vnoise(w * vec3f(31.0, 3.0, 31.0)), smoothstep(70.0, 10.0, dist));
    var g = mix(vec3f(0.27, 0.215, 0.145), vec3f(0.37, 0.305, 0.215), fbm3(w * 0.35)) * (0.7 + 0.55 * fbm3(w * 2.7)) * fine;
    var t = mix(vec3f(0.180, 0.170, 0.062), vec3f(0.285, 0.235, 0.110), fbm3(w * 0.4 + 3.0)) * (0.62 + 0.76 * fbm3(w * 5.0)) * fine;
    if (s.a < 0.5) {
        // dark basalt road round the building, dusty at the edges
        let far = (length(vec2f(w.x / 94.0, w.z / 78.0)) - 1.0) * 80.0;
        let lawn = smoothstep(0.42, 0.50, noise2(w)) * smoothstep(9.0, 14.0, far);
        let cell = w.xz / vec2f(1.05, 0.75);
        let id = floor(cell + vec2f(0.5 * floor(cell.y), 0.0));
        let f = abs(fract(cell + vec2f(0.5 * floor(cell.y), 0.0)) - 0.5);
        let joint = smoothstep(0.42, 0.485, max(f.x, f.y));
        var b = mix(vec3f(0.20, 0.19, 0.175), vec3f(0.34, 0.32, 0.285), h3(vec3i(vec2i(id), 4))) * (0.75 + 0.5 * fbm3(w * 1.9));
        b = mix(b, g * 0.75, joint * smoothstep(90.0, 20.0, dist));
        g = mix(g, b, smoothstep(0.62, 0.42, fbm3(w * 0.22 + 40.0)) * smoothstep(34.0, 20.0, far));
        o.albedo = mix(g, t, lawn);
        if (w.y < -2.0) { o.albedo = g * 0.75; }
        o.n = bump(w, n0, 5.0, 0.30 * smoothstep(90.0, 10.0, dist));
        return o;
    }
    if (s.a > 1.5) {
        // setts in lines
        let cell = w.xz / 0.13;
        let sh = cell + vec2f(0.5 * floor(cell.y), 0.0);
        let f = abs(fract(sh) - 0.5);
        let near = smoothstep(26.0, 7.0, dist);
        var b = mix(vec3f(0.115, 0.11, 0.105), vec3f(0.215, 0.205, 0.19), mix(0.5, h3(vec3i(vec2i(floor(sh)), 4)), near)) * (0.72 + 0.55 * fbm3(w * 0.8));
        b = mix(b, vec3f(0.10, 0.09, 0.075), smoothstep(0.36, 0.47, max(f.x, f.y)) * near);
        o.albedo = b * 1.25; o.rough = 0.62;
        o.n = bump(w, n0, 7.0, 0.22 * near);
        return o;
    }
    // valley of white limestone, scrub and gravel
    let steep = smoothstep(0.93, 0.76, n0.y);
    var k = mix(vec3f(0.42, 0.385, 0.32), vec3f(0.56, 0.52, 0.435), fbm3(w * 0.45));
    let bed = vnoise(vec3f(w.x * 0.16, w.y * 2.6 + 1.5 * vnoise(w * 0.5), w.z * 0.16));
    k *= 1.0 - steep * 0.45 * smoothstep(0.50, 0.80, bed);
    k *= 0.66 + 0.65 * fbm3(w * vec3f(3.0, 5.0, 3.0));
    k = mix(k, vec3f(0.24, 0.235, 0.21), smoothstep(0.50, 0.70, fbm3(w * 0.6 + 14.0)) * 0.55);
    let turf = (1.0 - steep) * smoothstep(0.38, 0.50, fbm3(w * 0.16 + 30.0)) * smoothstep(1.2, 3.0, w.y);
    o.albedo = mix(k, t * 0.9, turf * 0.9);
    // wet line at the river
    o.albedo *= mix(0.45, 1.0, smoothstep(0.05, 0.50, w.y));
    o.n = bump(w, n0, 1.3, 0.55 * smoothstep(260.0, 30.0, dist));
    o.n = bump(w, o.n, 5.5, 0.50 * smoothstep(110.0, 15.0, dist));
    return o;
}
// the same patches as ground.rs draws its lawns in, near enough
fn noise2(w: vec3f) -> f32 { return fbm3(vec3f(w.x * 0.05 + 3.0, 0.0, w.z * 0.05)); }


// a: 0 rag rug, 1 red wool blanket, 2 linen tick, 3 black goat hair, 4 sadu weave, 5 Moroccan rug, 6 cushions, 7 white canvas
fn textile(s: ScatterSurface, o0: Look, w: vec3f, n0: vec3f, dist: f32) -> Look {
    var o = o0;
    let r = h1(s.seed);
    let k = u32(s.a + 0.5);
    let uv = s.uv;
    let weave = 0.88 + 0.12 * sin(uv.x * 900.0) * sin(uv.y * 900.0) * smoothstep(3.0, 0.5, dist);
    var c = vec3f(0.5);
    if (k == 0u) {
        let band = floor(uv.y / 0.045 + vnoise(vec3f(uv * 4.0, 1.0)) * 0.6);
        let pick = h1(u32(band + 300.0) + s.seed);
        c = mix(mix(vec3f(0.30, 0.10, 0.07), vec3f(0.12, 0.16, 0.22), step(0.45, pick)), vec3f(0.42, 0.36, 0.26), step(0.75, pick));
        c *= 0.8 + 0.4 * vnoise(vec3f(uv * 60.0, 3.0));
    } else if (k == 1u) {
        c = vec3f(0.38, 0.05, 0.04);
        c = mix(c, vec3f(0.02), smoothstep(0.42, 0.45, abs(fract(uv.y * 2.2) - 0.5)));
        c *= 0.85 + 0.25 * vnoise(vec3f(uv * 30.0, 1.0));
    } else if (k == 2u) {
        c = vec3f(0.55, 0.50, 0.40) * (0.85 + 0.2 * vnoise(vec3f(uv * 12.0, 2.0)));
        c = mix(c, vec3f(0.25, 0.30, 0.42), smoothstep(0.46, 0.49, abs(fract(uv.x * 12.0) - 0.5)) * 0.6);
    } else if (k == 3u) {
        // woven strips of goat hair, sun-browned along the top, with light warp stripes
        c = mix(vec3f(0.012, 0.011, 0.010), vec3f(0.042, 0.034, 0.028), vnoise(vec3f(uv * vec2f(3.0, 40.0), 4.0)));
        let strip = fract(uv.x / 0.62);
        c = mix(c, vec3f(0.30, 0.28, 0.24), smoothstep(0.47, 0.49, abs(strip - 0.5)) * 0.25);
        c = mix(c, vec3f(0.07, 0.055, 0.04), smoothstep(0.2, 0.9, n0.y) * 0.45);
        c *= 0.8 + 0.4 * vnoise(vec3f(uv * vec2f(160.0, 4.0), 7.0));
    } else if (k == 4u) {
        // sadu: red and black bands with white teeth
        let y = fract(uv.y / 0.5);
        c = select(vec3f(0.36, 0.035, 0.03), vec3f(0.02), y > 0.55);
        let teeth = abs(fract(uv.x / 0.08) - 0.5) * 2.0;
        c = select(c, vec3f(0.62, 0.58, 0.50), abs(y - 0.55) < 0.06 * teeth);
        c = select(c, vec3f(0.55, 0.40, 0.08), abs(y - 0.25) < 0.025);
    } else if (k == 5u) {
        // knotted rug: field, lozenges and a border
        let q = uv;
        let d = abs(fract(q * vec2f(1.4, 1.0)) - 0.5);
        let loz = step(d.x + d.y, 0.32) - step(d.x + d.y, 0.22);
        c = mix(vec3f(0.33, 0.045, 0.05), vec3f(0.06, 0.08, 0.20), loz);
        c = mix(c, vec3f(0.62, 0.50, 0.30), step(d.x + d.y, 0.06));
        c *= 0.85 + 0.25 * vnoise(vec3f(q * 50.0, 5.0));
    } else if (k == 6u) {
        // madder red, indigo, saffron, deep green, undyed wool
        let pal = array<vec3f, 5>(vec3f(0.34, 0.05, 0.04), vec3f(0.05, 0.07, 0.20), vec3f(0.50, 0.32, 0.06), vec3f(0.06, 0.15, 0.07), vec3f(0.48, 0.42, 0.33));
        c = pal[u32(r * 4.99)] * (0.85 + 0.25 * vnoise(vec3f(uv * 20.0, 2.0)));
        c = mix(c, vec3f(0.55, 0.42, 0.12), smoothstep(0.46, 0.49, abs(fract(uv.y * 5.0) - 0.5)) * 0.8);
    } else {
        c = vec3f(0.66, 0.62, 0.54) * (0.88 + 0.16 * vnoise(vec3f(uv * 8.0, 9.0)));
    }
    o.albedo = c * weave; o.rough = 0.95; o.f0 = 0.02;
    return o;
}

// glazed tiles cut in a star and grid pattern; a picks the palette (0 green and white, 1 blue, 2 roof green)
fn star8(f: vec2f) -> f32 {
    let a = abs(f);
    return max(max(a.x, a.y), (a.x + a.y) * 0.7071);
}

// zellij: cut glazed pieces set in plaster. a: 0 dado (green, black, white, ochre, blue stars),
// 1 blue border, 2 green roof tiles, 3 court floor (small black and white squares with green)
fn zellige(s: ScatterSurface, o0: Look, w: vec3f, n0: vec3f, dist: f32) -> Look {
    var o = o0;
    let side = normalize(vec3f(n0.z, 0.0, -n0.x) + vec3f(1e-4, 0.0, 0.0));
    var q = vec2f(dot(w, side), w.y);
    if (abs(n0.y) > 0.7) { q = w.xz; }
    let white = vec3f(0.78, 0.76, 0.70);
    let black = vec3f(0.035, 0.035, 0.04);
    let green = vec3f(0.03, 0.30, 0.17);
    let blue = vec3f(0.03, 0.12, 0.38);
    let ochre = vec3f(0.62, 0.40, 0.08);
    let grout = vec3f(0.50, 0.47, 0.42);
    var c = white;
    var edge = 1.0;
    var id = vec3i(0);
    if (s.a > 3.5) {
        // a band of turquoise and white tiles: small squares on the diagonal
        let r = vec2f(q.x + q.y, q.x - q.y) * 0.7071 / 0.07;
        let cell = floor(r);
        let f = fract(r) - 0.5;
        let turq = vec3f(0.05, 0.42, 0.40);
        var cc = select(white, turq, ((i32(cell.x) + i32(cell.y)) & 1) == 1);
        cc *= 0.85 + 0.25 * h3(vec3i(vec2i(cell), 6));
        cc = mix(cc, grout, smoothstep(0.42, 0.5, max(abs(f.x), abs(f.y))) * 0.8 * smoothstep(30.0, 3.0, dist));
        o.albedo = cc; o.rough = 0.15; o.f0 = 0.05;
        o.n = bump(w, n0, 30.0, 0.02);
        return o;
    }
    if (s.a > 1.5 && s.a < 2.5) {
        // roof tiles: one green, glossy, darker in the laps
        c = vec3f(0.04, 0.20, 0.10) * (0.8 + 0.4 * fbm3(w * 3.0));
        o.albedo = c; o.rough = 0.15; o.f0 = 0.05;
        o.n = bump(w, n0, 20.0, 0.03);
        return o;
    }
    if (s.a > 2.5 && s.a < 3.5) {
        // floor: squares 6 cm set on the diagonal, white with black, a green star every so often
        let r = vec2f(q.x + q.y, q.x - q.y) * 0.7071 / 0.06;
        let cell = floor(r);
        let f = fract(r) - 0.5;
        let chk = (i32(cell.x) + i32(cell.y)) & 1;
        c = select(white, black, chk == 1);
        let big = floor(q / 0.48);
        let fb = fract(q / 0.48) - 0.5;
        if (star8(fb) < 0.16) { c = green; }
        edge = max(abs(f.x), abs(f.y));
        id = vec3i(vec2i(cell), 3);
        let joint = smoothstep(0.42, 0.5, edge) + smoothstep(0.012, 0.0, abs(star8(fb) - 0.16)) * 0.8;
        c *= 0.86 + 0.22 * h3(id);
        c = mix(c, grout, clamp(joint, 0.0, 1.0) * 0.85 * smoothstep(14.0, 2.0, dist));
        o.albedo = c; o.rough = 0.12; o.f0 = 0.05;
        o.n = bump(w, n0, 40.0, 0.015);
        return o;
    }
    let size = select(0.20, 0.045, s.a > 0.5);
    let g = q / size;
    let cell = floor(g);
    let f = fract(g) - 0.5;
    if (s.a > 0.5) {
        // border: a run of blue and white chevrons
        let k = fract(g.x + abs(f.y));
        c = select(white, blue, k < 0.5);
        let joint = smoothstep(0.03, 0.0, abs(k - 0.5)) + smoothstep(0.03, 0.0, k);
        c *= 0.86 + 0.22 * h3(vec3i(vec2i(cell), 5));
        c = mix(c, grout, clamp(joint, 0.0, 1.0) * 0.8 * smoothstep(10.0, 2.0, dist));
        o.albedo = c; o.rough = 0.12; o.f0 = 0.05;
        o.n = bump(w, n0, 40.0, 0.015);
        return o;
    }
    // the eight-pointed star in each cell, a white strap round it, small stars at the corners,
    // black filler between; every star cut into eight petals
    let d = star8(f);
    let fc = f - sign(f) * 0.5;
    let dc = star8(fc);
    let ang = atan2(f.y, f.x);
    let petal = abs(fract(ang / 0.7854 + 0.5) - 0.5);
    let pick = h3(vec3i(vec2i(cell), 9));
    var starc = green;
    if (pick > 0.55) { starc = blue; }
    if (pick > 0.85) { starc = ochre; }
    var joint = 0.0;
    if (d < 0.27) {
        c = starc;
        joint = smoothstep(0.03, 0.0, petal * d * 2.0) + smoothstep(0.012, 0.0, abs(d - 0.12));
        if (d < 0.12) { c = select(white, ochre, pick > 0.5); }
        id = vec3i(vec2i(cell), i32(floor(ang / 0.7854)) + 20);
    } else if (d < 0.30) {
        c = black;
        joint = smoothstep(0.012, 0.0, abs(d - 0.27)) + smoothstep(0.012, 0.0, abs(d - 0.30));
        id = vec3i(vec2i(cell), 40);
    } else if (dc < 0.13) {
        c = select(ochre, blue, pick > 0.4);
        joint = smoothstep(0.012, 0.0, abs(dc - 0.13));
        id = vec3i(vec2i(cell), 50);
    } else {
        c = white;
        joint = smoothstep(0.012, 0.0, abs(dc - 0.13)) + smoothstep(0.012, 0.0, abs(d - 0.30));
        id = vec3i(vec2i(cell), 60);
    }
    c *= 0.85 + 0.25 * h3(id);
    c = mix(c, grout, clamp(joint, 0.0, 1.0) * 0.8 * smoothstep(14.0, 1.5, dist));
    o.albedo = c; o.rough = 0.12; o.f0 = 0.05;
    // each cut piece sits a little off the plane of its neighbours
    let tilt = (vec3f(h3(id + vec3i(1, 0, 0)), h3(id + vec3i(0, 1, 0)), h3(id + vec3i(0, 0, 1))) - 0.5) * 0.06;
    o.n = normalize(n0 + tilt);
    return o;
}

// ground from TerrainForge: a 0 forest floor, 1 desert sand and gravel, 2 dusty town earth; aux = rock
fn land(s: ScatterSurface, o0: Look, w: vec3f, n0: vec3f, dist: f32) -> Look {
    var o = o0;
    let fine = mix(1.0, 0.60 + 0.8 * vnoise(w * vec3f(31.0, 3.0, 31.0)), smoothstep(60.0, 8.0, dist));
    let steep = smoothstep(0.92, 0.70, n0.y);
    var rock = mix(vec3f(0.26, 0.245, 0.22), vec3f(0.40, 0.375, 0.33), fbm3(w * 0.6)) * (0.7 + 0.5 * fbm3(w * vec3f(4.0, 9.0, 4.0)));
    var c = vec3f(0.3);
    if (s.a < 0.5) {
        // leaf litter, moss and dark soil
        var litter = mix(vec3f(0.085, 0.060, 0.035), vec3f(0.19, 0.13, 0.07), fbm3(w * 1.4 + 2.0));
        litter = mix(litter, vec3f(0.24, 0.12, 0.04), smoothstep(0.6, 0.8, vnoise(w * 7.0)) * 0.6);
        litter *= 0.6 + 0.7 * vnoise(w * vec3f(22.0, 2.0, 22.0));
        let moss = smoothstep(0.50, 0.66, fbm3(w * 0.5 + 9.0));
        c = mix(litter, vec3f(0.06, 0.09, 0.022) * (0.7 + 0.6 * vnoise(w * 9.0)), moss * 0.85);
        c = mix(c, vec3f(0.08, 0.06, 0.04), smoothstep(0.55, 0.75, fbm3(w * 2.2 + 30.0)) * 0.4);
        rock = mix(rock, vec3f(0.16, 0.18, 0.09), smoothstep(0.5, 0.7, fbm3(w * 1.1)) * 0.5);
    } else if (s.a < 1.5) {
        c = mix(vec3f(0.52, 0.34, 0.19), vec3f(0.64, 0.45, 0.27), fbm3(w * 0.25));
        c *= 0.86 + 0.22 * fbm3(w * 3.0);
        let ripple = sin(dot(w.xz, vec2f(0.8, 0.6)) * 9.0 + 3.0 * fbm3(w * 0.4));
        c *= 1.0 - 0.06 * ripple * smoothstep(30.0, 4.0, dist);
        c = mix(c, vec3f(0.30, 0.22, 0.15), smoothstep(0.62, 0.80, vnoise(w * 3.0)) * 0.35);
        rock = mix(vec3f(0.36, 0.22, 0.14), vec3f(0.50, 0.33, 0.21), fbm3(w * 0.5));
    } else {
        c = mix(vec3f(0.44, 0.33, 0.22), vec3f(0.55, 0.43, 0.30), fbm3(w * 0.5));
        c *= 0.78 + 0.35 * fbm3(w * 4.0);
    }
    c = mix(c, rock, clamp(max(steep, s.aux), 0.0, 1.0));
    o.albedo = c * fine; o.rough = 0.95;
    o.n = bump(w, n0, 2.0, 0.40 * smoothstep(120.0, 15.0, dist));
    o.n = bump(w, o.n, 9.0, 0.35 * smoothstep(40.0, 5.0, dist));
    return o;
}

fn look(s: ScatterSurface, n0: vec3f, v: vec3f, dist: f32) -> Look {
    let w = s.world_pos;
    let r = h1(s.seed); let r2 = h1(s.seed + 3u); let r3 = h1(s.seed + 7u);
    let near = smoothstep(30.0, 6.0, dist);
    var o = Look(vec3f(0.4), 0.8, 0.04, 0.0, 1.0, n0, vec3f(0.0), 0.0);
    switch s.material {
        case 2u: {                                             // basalt slabs, polished by wheels
            let c = mix(vec3f(0.105, 0.100, 0.095), vec3f(0.20, 0.19, 0.175), r) * (0.70 + 0.6 * fbm3(w * 3.0));
            o.albedo = mix(c, vec3f(0.27, 0.22, 0.155), smoothstep(0.42, 0.70, fbm3(w * 0.9 + 4.0)) * 0.65); o.rough = 0.55;
            o.n = bump(w, n0, 6.0, 0.18 * near);
        }
        case 8u: {                                             // lead
            o.albedo = mix(vec3f(0.16, 0.17, 0.18), vec3f(0.26, 0.27, 0.28), fbm3(w * 2.0)) * (0.92 + 0.16 * r); o.rough = 0.5; o.f0 = 0.08;
        }
        case 9u: { o.albedo = vec3f(0.55, 0.36, 0.14); o.rough = 0.3; o.metal = 1.0; }
        case 10u: {                                            // terracotta
            var c = mix(vec3f(0.33, 0.135, 0.065), vec3f(0.44, 0.23, 0.13), r);
            c *= 0.75 + 0.45 * fbm3(w * 3.0);
            c = mix(c, vec3f(0.16, 0.14, 0.09), smoothstep(0.5, 0.75, fbm3(w * 1.3 + 4.0)) * 0.5);
            o.albedo = c; o.rough = 0.85;
        }
        case 11u: {                                            // light paving
            var c = mix(vec3f(0.40, 0.375, 0.325), vec3f(0.52, 0.49, 0.43), r);
            c *= 0.80 + 0.36 * fbm3(w * 2.2);
            c *= mix(1.0, 0.86 + 0.28 * vnoise(w * 70.0), near);
            o.albedo = c * (1.0 - 0.15 * s.aux); o.rough = 0.8;
        }
        case 17u: {                                            // leaves; a: 0 broad tree, 1 dark shrub, 2 box hedge, 3 olive and dry scrub
            var c = mix(vec3f(0.050, 0.088, 0.018), vec3f(0.115, 0.150, 0.034), r);
            if (s.a > 0.5) { c = mix(vec3f(0.026, 0.056, 0.016), vec3f(0.055, 0.090, 0.024), r); }
            if (s.a > 1.5) { c = mix(vec3f(0.055, 0.092, 0.020), vec3f(0.085, 0.125, 0.032), r); }
            if (s.a > 2.5) { c = mix(vec3f(0.115, 0.125, 0.066), vec3f(0.21, 0.185, 0.095), r); }
            c *= 0.65 + 0.7 * vnoise(s.local_pos * 9.0 + r * 40.0);
            o.albedo = c * (0.55 + 0.45 * smoothstep(0.5, 1.0, s.aux)); o.rough = 0.5; o.f0 = 0.03;
            o.occ = 0.35 + 0.65 * smoothstep(0.45, 1.0, s.aux);
        }
        case 18u: {                                            // grass; a = 0 dry summer grass, 1 green woodland grass and ferns
            var c = mix(vec3f(0.150, 0.150, 0.052), vec3f(0.260, 0.220, 0.095), smoothstep(0.35, 0.65, fbm3(w * 0.5 + 3.0)));
            if (s.a > 0.5) { c = mix(vec3f(0.05, 0.10, 0.02), vec3f(0.11, 0.15, 0.04), smoothstep(0.3, 0.7, fbm3(w * 0.7 + 3.0))); }
            c *= (0.60 + 0.65 * s.aux) * (0.80 + 0.4 * r);
            o.albedo = c; o.rough = 0.6; o.occ = 0.6 + 0.4 * s.aux;
        }
        case 19u: { o = earth(s, o, w, n0, dist); }
        case 20u: { o = travertine(s, o, w, n0, dist); }
        case 30u: {                                            // Roman brick: thin, wide joints, patched
            var c = mix(vec3f(0.275, 0.150, 0.092), vec3f(0.315, 0.185, 0.118), r);
            c = mix(c, vec3f(0.36, 0.265, 0.17), smoothstep(0.42, 0.72, fbm3(w * 0.5 + 17.0)) * 0.7);
            c *= 0.72 + 0.5 * fbm3(w * 2.3 + r * 5.0);
            let row = w.y / 0.062;
            let along = dot(w, normalize(vec3f(n0.z, 0.0, -n0.x) + vec3f(1e-4, 0.0, 0.0))) / 0.27 + 0.5 * floor(row);
            let clear = smoothstep(46.0, 14.0, dist) * (1.0 - abs(n0.y));
            let j = max(smoothstep(0.30, 0.42, abs(fract(row) - 0.5)), smoothstep(0.44, 0.48, abs(fract(along) - 0.5)));
            c *= mix(1.0, 0.72 + 0.6 * h3(vec3i(i32(floor(along)), i32(floor(row)), 3)), clear);
            c = mix(c, vec3f(0.44, 0.37, 0.28), j * 0.62 * clear);
            if (s.a > 0.5) { c *= 0.80; }
            // rows of bigger tiles bind the core
            c *= 1.0 - 0.16 * smoothstep(0.40, 0.47, abs(fract(w.y / 1.45) - 0.5)) * (1.0 - abs(n0.y));
            c = mix(c, vec3f(0.16, 0.135, 0.10), smoothstep(0.45, 0.80, fbm3(w * vec3f(1.6, 0.3, 1.6) + 5.0)) * 0.50);
            c = mix(c, vec3f(0.27, 0.25, 0.16), smoothstep(0.7, 1.0, n0.y) * 0.6);
            o.albedo = c; o.rough = 0.92;
            o.n = bump(w, n0, 7.0, 0.22 * smoothstep(120.0, 10.0, dist));
        }
        case 31u: {                                            // concrete and rubble core
            var c = mix(vec3f(0.225, 0.170, 0.115), vec3f(0.35, 0.275, 0.190), fbm3(w * 0.7 + r * 3.0));
            c *= 0.62 + 0.75 * fbm3(w * 3.1);
            c = mix(c, vec3f(0.42, 0.21, 0.12), smoothstep(0.62, 0.70, vnoise(w * vec3f(5.0, 9.0, 5.0))) * 0.45);
            c = mix(c, vec3f(0.25, 0.24, 0.14), smoothstep(0.7, 1.0, n0.y) * smoothstep(0.35, 0.6, fbm3(w * 0.8 + 9.0)) * 0.7);
            if (s.a > 2.5) { c = vec3f(0.50, 0.46, 0.39) * (0.72 + 0.42 * fbm3(w * vec3f(0.9, 0.5, 0.9))) * (0.94 + 0.12 * r); }
            o.albedo = c; o.rough = 0.95;
            o.n = bump(w, n0, 4.0, select(0.42, 0.06, s.a > 2.5) * smoothstep(140.0, 10.0, dist));
        }
        case 32u: {
            let g = fbm3(w * vec3f(14.0, 2.0, 1.2));
            o.albedo = mix(vec3f(0.15, 0.105, 0.07), vec3f(0.27, 0.205, 0.14), g) * (0.85 + 0.3 * r); o.rough = 0.8;
        }
        case 33u: { o = marble(s, o, w, n0, dist); }
        case 35u: {                                            // Roman house plaster; a picks the colour
            var c = mix(vec3f(0.50, 0.27, 0.12), vec3f(0.56, 0.38, 0.18), fract(s.a * 0.37));
            if (s.a > 2.5) { c = mix(vec3f(0.52, 0.22, 0.13), vec3f(0.50, 0.42, 0.30), fract(s.a * 0.61)); }
            if (s.a < 0.5) { c = vec3f(0.12, 0.17, 0.14); }
            c *= 0.72 + 0.5 * fbm3(w * vec3f(0.6, 0.25, 0.6));
            o.albedo = c; o.rough = 0.9;
        }
        case 34u: { o.albedo = cloth(s); o.rough = 0.85; }

        case 40u: {                                            // round logs: grey weathered wood, bark left in patches
            let q = vec3f(s.uv.y, s.uv.x, 0.0);
            let grain = vnoise(vec3f(q.x * 1.2, q.y * 38.0, 0.5) + r * 30.0);
            var c = mix(vec3f(0.235, 0.215, 0.185), vec3f(0.36, 0.33, 0.29), r * 0.5 + 0.5 * fbm3(w * 1.1));
            c *= 0.80 + 0.30 * grain;
            let bark = smoothstep(0.52, 0.62, fbm3(vec3f(q.x * 0.9, q.y * 5.0, q.z * 5.0) + r * 13.0));
            let plates = vnoise(vec3f(q.x * 9.0, q.y * 30.0, q.z * 30.0));
            c = mix(c, vec3f(0.11, 0.085, 0.06) * (0.6 + 0.6 * plates), bark * step(s.a, 0.5));
            // checks: thin dark cracks along the log
            let check = smoothstep(0.035, 0.0, abs(vnoise(vec3f(q.x * 0.7, q.y * 9.0, q.z * 9.0) + r * 7.0) - 0.5));
            c *= 1.0 - 0.55 * check * smoothstep(25.0, 4.0, dist);
            // end grain is lighter with rings
            c = mix(c, vec3f(0.16, 0.16, 0.10), smoothstep(0.6, 1.0, n0.y) * smoothstep(0.45, 0.7, fbm3(w * 1.7 + 5.0)) * 0.6);
            // a = 2: tent poles of desert wood (tamarisk, acacia), standing upright:
            // warm brown, stripped of most bark, with knots, long splits and hand-polished bands
            if (s.a > 1.5) {
                let lay = vec3f(w.x * 40.0, w.y * 1.6, w.z * 40.0);
                var p = mix(vec3f(0.30, 0.205, 0.125), vec3f(0.44, 0.315, 0.19), fbm3(lay * 0.5 + r * 9.0));
                p *= 0.82 + 0.3 * vnoise(vec3f(w.x * 90.0, w.y * 7.0, w.z * 90.0));
                let strip = smoothstep(0.55, 0.62, fbm3(vec3f(w.x * 28.0, w.y * 0.9, w.z * 28.0) + r * 5.0));
                p = mix(p, vec3f(0.10, 0.075, 0.05) * (0.7 + 0.5 * vnoise(w * 60.0)), strip);
                let knot = smoothstep(0.80, 0.86, vnoise(vec3f(w.x * 30.0, w.y * 6.0, w.z * 30.0) + r * 3.0));
                p *= 1.0 - 0.6 * knot;
                let split = smoothstep(0.03, 0.0, abs(vnoise(vec3f(w.x * 35.0, w.y * 1.2, w.z * 35.0) + 2.0) - 0.5));
                p *= 1.0 - 0.5 * split * smoothstep(8.0, 1.0, dist);
                // hands and shoulders polish the wood at chest height
                let rub = smoothstep(0.9, 1.2, w.y) * smoothstep(1.8, 1.4, w.y);
                o.albedo = p * (1.0 + 0.15 * rub); o.rough = mix(0.8, 0.45, rub);
                o.n = bump(vec3f(w.x * 3.0, w.y * 0.3, w.z * 3.0), n0, 30.0, 0.25 * smoothstep(10.0, 1.0, dist));
                return o;
            }
            o.albedo = c; o.rough = 0.88;
            o.n = bump(w, n0, 16.0, 0.12 * smoothstep(30.0, 4.0, dist));
        }
        case 41u: {                                            // split boards and shakes, silver with age
            let grain = vnoise(vec3f(s.uv.y * 1.4 + r * 40.0, s.uv.x * 60.0, 0.5));
            var c = mix(vec3f(0.25, 0.235, 0.21), vec3f(0.40, 0.375, 0.335), r);
            if (s.a > 0.5) { c = mix(vec3f(0.24, 0.16, 0.095), vec3f(0.34, 0.23, 0.14), r); }  // oiled indoor wood
            c *= 0.78 + 0.34 * grain;
            c *= 0.85 + 0.25 * fbm3(w * 3.0 + r * 9.0);
            c = mix(c, vec3f(0.12, 0.13, 0.08), smoothstep(0.6, 1.0, n0.y) * smoothstep(0.5, 0.75, fbm3(w * 2.3 + 1.0)) * 0.55 * step(s.a, 0.5));
            c *= 1.0 - 0.25 * s.aux;
            o.albedo = c; o.rough = 0.82;
            o.n = bump(w, n0, 30.0, 0.06 * smoothstep(20.0, 3.0, dist));
        }
        case 42u: {                                            // daub between the logs
            var c = mix(vec3f(0.34, 0.31, 0.26), vec3f(0.44, 0.41, 0.35), fbm3(w * 2.0));
            c *= 0.80 + 0.30 * vnoise(w * 25.0);
            c = mix(c, vec3f(0.30, 0.26, 0.20), smoothstep(0.55, 0.8, fbm3(w * 1.2 + 3.0)) * 0.35);
            if (s.a > 0.5) { c = vec3f(0.035, 0.03, 0.028) * (0.7 + 0.6 * vnoise(w * 6.0)); }   // soot
            o.albedo = c; o.rough = 0.95;
            o.n = bump(w, n0, 22.0, 0.35 * smoothstep(20.0, 3.0, dist));
        }
        case 43u: {                                            // field stone: granite with lichen
            var c = mix(vec3f(0.27, 0.26, 0.245), vec3f(0.43, 0.41, 0.38), r);
            c = mix(c, vec3f(0.42, 0.33, 0.24), smoothstep(0.7, 0.95, r2) * 0.6);
            c *= 0.75 + 0.45 * fbm3(w * 6.0 + r * 9.0);
            c *= 0.85 + 0.3 * vnoise(w * 70.0);
            let lichen = smoothstep(0.58, 0.70, fbm3(w * 4.0 + r * 3.0)) * smoothstep(-0.2, 0.6, n0.y);
            c = mix(c, vec3f(0.42, 0.44, 0.30), lichen * 0.55);
            c = mix(c, vec3f(0.10, 0.12, 0.05), smoothstep(0.65, 0.85, fbm3(w * 3.0 + 40.0)) * smoothstep(0.3, 0.9, n0.y) * 0.6);
            o.albedo = c; o.rough = 0.85;
            o.n = bump(w, n0, 12.0, 0.25 * smoothstep(30.0, 3.0, dist));
        }
        case 44u: {                                            // old glass
            o.n = bump(w, n0, 3.0, 0.03);
            o.albedo = vec3f(0.012, 0.014, 0.012); o.rough = 0.03; o.f0 = 0.08;
        }
        case 45u: { if (s.a > 99.5) { o = carpet(s, o, n0, dist); } else { o = textile(s, o, w, n0, dist); } }
        case 46u: { o = zellige(s, o, w, n0, dist); }
        case 47u: {                                            // rammed earth in lifts, with the holes of the form ties
            let lift = w.y / 0.80;
            let f = fract(lift);
            var c = mix(vec3f(0.40, 0.19, 0.10), vec3f(0.50, 0.27, 0.15), fbm3(w * 0.4 + r * 3.0));
            if (s.a > 0.5) { c = mix(vec3f(0.48, 0.35, 0.22), vec3f(0.58, 0.45, 0.30), fbm3(w * 0.4)); }
            c *= 0.80 + 0.30 * fbm3(w * vec3f(2.0, 6.0, 2.0) + floor(lift) * 3.1);
            c *= 0.90 + 0.15 * vnoise(w * 45.0);
            // pebbles in the earth and flecks of straw
            let peb = step(0.86, vnoise(w * 22.0));
            c = mix(c, vec3f(0.52, 0.46, 0.40) * (0.8 + 0.4 * vnoise(w * 60.0)), peb * 0.7 * smoothstep(12.0, 2.0, dist));
            let straw = step(0.9, vnoise(vec3f(w.x * 90.0, w.y * 12.0, w.z * 90.0)));
            c = mix(c, vec3f(0.62, 0.50, 0.30), straw * 0.5 * smoothstep(6.0, 1.0, dist));
            let wallish = 1.0 - abs(n0.y);
            c *= 1.0 - 0.28 * smoothstep(0.05, 0.0, f) * wallish * smoothstep(40.0, 5.0, dist);
            // putlog holes along the lift lines
            let side = normalize(vec3f(n0.z, 0.0, -n0.x) + vec3f(1e-4, 0.0, 0.0));
            let along = dot(w, side) / 0.9 + floor(lift) * 0.5;
            let hole = smoothstep(0.10, 0.06, length(vec2f((fract(along) - 0.5) * 0.9, (f - 0.06) * 0.8 / 0.8 * 1.6)));
            c *= 1.0 - 0.85 * hole * wallish * step(0.5, h1(u32(floor(along) * 7.0 + floor(lift) * 13.0 + 50000.0)));
            // rain gullies
            let run = vnoise(vec3f(w.x * 3.0, w.y * 0.25, w.z * 3.0));
            c *= 1.0 - 0.3 * smoothstep(0.6, 0.85, run) * wallish;
            o.albedo = c; o.rough = 0.95;
            o.n = bump(w, n0, 9.0, 0.35 * smoothstep(40.0, 4.0, dist));
        }
        case 48u: {                                            // lime plaster; a: 0 white, 1 cream, 2 Marrakech pink, 3 carved
            var c = vec3f(0.74, 0.72, 0.67);
            if (s.a > 0.5 && s.a < 1.5) { c = vec3f(0.70, 0.62, 0.48); }
            if (s.a > 1.5 && s.a < 2.5) { c = vec3f(0.62, 0.36, 0.26); }
            if (s.a > 2.5) { c = vec3f(0.80, 0.76, 0.66); }
            c *= 0.90 + 0.12 * fbm3(w * 1.3 + 7.0);
            c = mix(c, c * vec3f(0.78, 0.74, 0.68), smoothstep(1.2, 0.0, w.y - s.world_pos.y + 0.0) * 0.0);
            if (s.a > 2.5) {
                // carved plaster: a fine lattice of cut lines
                let q = vec2f(dot(w, normalize(vec3f(n0.z, 0.0, -n0.x) + vec3f(1e-4, 0.0, 0.0))), w.y) / 0.11;
                let g = abs(fract(q + vec2f(q.y, -q.x) * 0.5) - 0.5);
                let cut = smoothstep(0.08, 0.02, min(g.x, g.y)) + smoothstep(0.06, 0.0, abs(length(fract(q) - 0.5) - 0.32));
                c *= 1.0 - 0.55 * clamp(cut, 0.0, 1.0) * smoothstep(15.0, 2.0, dist);
                o.n = bump(w, n0, 60.0, 0.25 * smoothstep(8.0, 1.0, dist));
                o.albedo = c; o.rough = 0.8;
                return o;
            }
            let run = vnoise(vec3f(w.x * 5.0, w.y * 0.4, w.z * 5.0));
            c *= 1.0 - 0.18 * smoothstep(0.6, 0.85, run) * (1.0 - abs(n0.y));
            // old lime render: dirt splashed up at the foot, and here and there it has fallen away
            // to show the brick behind, with a darker broken edge
            let wallish = 1.0 - abs(n0.y);
            c *= mix(0.97, 1.03, vnoise(w * 0.7));
            let lost = fbm3(w * vec3f(0.55, 0.8, 0.55) + 11.0) + 0.25 * vnoise(w * 6.0);
            let edge = smoothstep(0.78, 0.82, lost);
            if (lost > 0.82 && wallish > 0.5 && s.a > 0.5 && s.a < 2.5) {
                let side = normalize(vec3f(n0.z, 0.0, -n0.x) + vec3f(1e-4, 0.0, 0.0));
                let row = floor(w.y / 0.06);
                let along = dot(w, side) / 0.26 + row * 0.5;
                let fb = vec2f(fract(along), fract(w.y / 0.06));
                var brick = mix(vec3f(0.34, 0.18, 0.11), vec3f(0.45, 0.25, 0.15), h3(vec3i(i32(floor(along)), i32(row), 3)));
                let mortar = smoothstep(0.08, 0.02, min(min(fb.x, 1.0 - fb.x) * 4.3, min(fb.y, 1.0 - fb.y)));
                brick = mix(brick, vec3f(0.55, 0.50, 0.42), mortar);
                o.albedo = brick * (0.85 + 0.3 * fbm3(w * 5.0)); o.rough = 0.92;
                o.n = bump(w, n0, 25.0, 0.4 * smoothstep(20.0, 2.0, dist));
                return o;
            }
            if (s.a > 0.5 && s.a < 2.5) { c *= 1.0 - 0.35 * (edge - smoothstep(0.80, 0.82, lost)) * wallish; }
            o.albedo = c; o.rough = 0.85;
            o.n = bump(w, n0, 18.0, 0.05 * smoothstep(20.0, 3.0, dist));
        }
        case 49u: {                                            // carved and painted cedar
            var c = mix(vec3f(0.22, 0.12, 0.06), vec3f(0.33, 0.19, 0.10), vnoise(vec3f(s.uv.y * 2.0, s.uv.x * 40.0, 0.5) + r * 20.0));
            if (s.a > 0.5) {
                // painted cedar: bands along the grain and small rosettes, faded and worn
                let q = vec2f(s.uv.x, s.uv.y) * 9.0;
                let band = abs(fract(q.x * 0.5) - 0.5);
                let ros = length(fract(q) - 0.5);
                var paint = vec3f(0.34, 0.08, 0.04);
                if (band < 0.12) { paint = vec3f(0.05, 0.17, 0.11); }
                if (abs(ros - 0.28) < 0.025) { paint = vec3f(0.45, 0.32, 0.10); }
                let worn = smoothstep(0.35, 0.65, vnoise(w * 7.0));
                c = mix(c, paint, 0.32 * (1.0 - worn) * smoothstep(0.0, 0.2, band + 0.1));
            }
            o.albedo = c * (0.85 + 0.3 * r); o.rough = 0.6;
            o.n = bump(w, n0, 40.0, 0.12 * smoothstep(12.0, 2.0, dist));
        }
        case 50u: { o.albedo = vec3f(0.035, 0.032, 0.03) * (0.8 + 0.5 * fbm3(w * 8.0)); o.rough = 0.55; o.f0 = 0.2; }
        case 51u: { o = land(s, o, w, n0, dist); }
        case 54u: {                                            // sandstone rubble laid in lifts, pink-ochre, lime-pointed
            let lift = w.y / 0.32;
            let row = floor(lift);
            let side = normalize(vec3f(n0.z, 0.0, -n0.x) + vec3f(1e-4, 0.0, 0.0));
            var along = dot(w, side);
            if (abs(n0.y) > 0.7) { along = w.x + w.z; }
            let k = along / (0.38 + 0.2 * h3(vec3i(i32(row), 1, 7))) + h3(vec3i(i32(row), 2, 7)) * 3.0;
            let stone = vec2f(floor(k), row);
            let f = vec2f(fract(k), fract(lift));
            let pick = h3(vec3i(vec2i(stone), 11));
            var c = mix(vec3f(0.58, 0.33, 0.24), vec3f(0.70, 0.45, 0.33), pick);
            c = mix(c, vec3f(0.48, 0.40, 0.33), step(0.85, h3(vec3i(vec2i(stone), 12))));
            c *= 0.82 + 0.3 * fbm3(w * 3.0);
            let e = min(min(f.x, 1.0 - f.x) * 0.38, min(f.y, 1.0 - f.y) * 0.32) + 0.02 * (vnoise(w * 9.0) - 0.5);
            let joint = smoothstep(0.035, 0.012, e) * smoothstep(40.0, 4.0, dist);
            c = mix(c, vec3f(0.62, 0.56, 0.48), joint * 0.85);
            // dark weathering streaks down from ledges
            c *= 1.0 - 0.22 * smoothstep(0.55, 0.85, vnoise(vec3f(w.x * 2.0, w.y * 0.15, w.z * 2.0))) * (1.0 - abs(n0.y));
            o.albedo = c; o.rough = 0.9;
            o.n = bump(w, n0, 6.0, (0.2 + 0.4 * joint) * smoothstep(40.0, 3.0, dist));
        }
        case 55u: {                                            // fired brick of Fes (ajurr) in lime, as laid behind the plaster
            // bricks about 27 x 13 x 3.5 cm with thick lime joints; header courses every
            // fifth, so the panel ends show brick ends
            let side = normalize(vec3f(n0.z, 0.0, -n0.x) + vec3f(1e-4, 0.0, 0.0));
            let up = abs(n0.y) > 0.7;
            let course = 0.048;
            let row = floor(w.y / course);
            var along = dot(w, side);
            if (up) { along = w.x + w.z * 0.37; }
            let header = (i32(row) % 5) == 0;
            let unit = select(0.285, 0.145, header);
            let a = along / unit + row * 0.5;
            let fb = vec2f(fract(a), fract(w.y / course));
            let id = vec3i(i32(floor(a)), i32(row), 7);
            var c = mix(vec3f(0.30, 0.13, 0.075), vec3f(0.46, 0.22, 0.12), h3(id));
            c *= 0.85 + 0.3 * fbm3(w * 6.0 + vec3f(f32(id.x) * 0.37, 0.0, 0.0));
            // overfired dark ends and pale underfired ones, as in old Fes walls
            c = mix(c, vec3f(0.22, 0.11, 0.07), step(0.9, h3(id + vec3i(0, 0, 3))));
            c = mix(c, vec3f(0.62, 0.45, 0.30), step(0.93, h3(id + vec3i(0, 0, 5))));
            let joint = min(min(fb.x, 1.0 - fb.x) * unit / 0.012, min(fb.y, 1.0 - fb.y) * course / 0.010);
            // far off the joints blur into an even tone instead of shimmering
            let mortar = mix(0.22, smoothstep(1.0, 0.6, joint), smoothstep(45.0, 12.0, dist));
            c = mix(c, vec3f(0.60, 0.56, 0.48) * (0.8 + 0.3 * vnoise(w * 30.0)), mortar);
            o.albedo = c; o.rough = 0.9;
            o.n = bump(w, n0, 30.0, (0.25 + 0.4 * mortar) * smoothstep(20.0, 2.0, dist));
        }
        case 52u: {                                            // still water in a basin: dark, clear, mirror-like
            o.n = bump(w, n0, 6.0, 0.01);
            o.albedo = vec3f(0.010, 0.028, 0.030); o.rough = 0.02; o.f0 = 0.02;
            // a = 1: falling threads and jets, broken white with light
            if (s.a > 0.5) { o.albedo = vec3f(0.62, 0.70, 0.72) * (0.8 + 0.4 * vnoise(w * 40.0)); o.rough = 0.08; o.f0 = 0.04; }
        }
        case 53u: {                                            // white marble with grey veins, polished and worn
            let v = abs(sin(dot(w, vec3f(3.1, 1.7, 2.3)) * 2.0 + 6.0 * fbm3(w * 1.3)));
            var c = mix(vec3f(0.70, 0.69, 0.66), vec3f(0.80, 0.79, 0.76), fbm3(w * 4.0));
            c = mix(c * 0.72, c, smoothstep(0.0, 0.08, v));
            o.albedo = c; o.rough = 0.22; o.f0 = 0.04;
        }
        case 21u, 24u: {                                       // loose rock and limestone; a = 1 clean
            var c = mix(vec3f(0.38, 0.345, 0.285), vec3f(0.56, 0.51, 0.42), r) * select(1.0, 0.66, s.material == 21u);
            c *= 0.74 + 0.5 * fbm3(w * 3.0 + r * 9.0);
            c = mix(c, vec3f(0.22, 0.21, 0.185), smoothstep(0.45, 0.70, fbm3(w * 2.1 + 6.0)) * 0.55 * step(s.a, 0.5));
            c = mix(c, vec3f(0.16, 0.14, 0.115), smoothstep(0.1, -0.7, n0.y) * 0.35);
            let run = vnoise(vec3f(w.x * 7.0, w.y * 0.6, w.z * 7.0));
            c *= 1.0 - 0.22 * smoothstep(0.6, 0.85, run) * (1.0 - abs(n0.y));
            o.albedo = c; o.rough = 0.88;
            o.n = bump(w, n0, select(24.0, 5.0, s.material == 21u), select(0.05, 0.40, s.material == 21u));
        }
        case 22u: {                                            // river
            let q = w * vec3f(1.0, 0.0, 1.0);
            let e = 0.08; let k0 = 1.0 / (1.0 + dist * 0.02);
            let f = vec3f(1.4, 1.0, 0.8);
            let h0 = fbm3(q * f); let hx = fbm3((q + vec3f(e, 0.0, 0.0)) * f); let hz = fbm3((q + vec3f(0.0, 0.0, e)) * f);
            o.n = normalize(vec3f(-(hx - h0) / e * 0.045 * k0, 1.0, -(hz - h0) / e * 0.045 * k0));
            let calm = smoothstep(0.35, 0.65, fbm3(q * 0.12));
            o.albedo = mix(vec3f(0.030, 0.055, 0.045), vec3f(0.050, 0.085, 0.062), calm); o.rough = 0.05; o.f0 = 0.04; o.mirror = 1.0;
        }
        case 26u: {
            let g = fbm3(w * vec3f(9.0, 2.0, 9.0));
            o.albedo = mix(vec3f(0.075, 0.060, 0.045), vec3f(0.19, 0.16, 0.125), g); o.rough = 0.9;
            o.n = bump(w, n0, 12.0, 0.4);
        }
        case 13u: {                                            // the dark inside; a = 1 glowing embers
            o.albedo = vec3f(0.02); o.rough = 0.9;
            if (s.a > 0.5) {
                let e = smoothstep(0.35, 0.8, fbm3(w * 14.0));
                o.albedo = vec3f(0.03, 0.025, 0.02);
                o.glow = vec3f(2.6, 0.75, 0.15) * (0.25 + 1.5 * e);
            }
        }
        default: { o.albedo = vec3f(0.02); o.rough = 0.9; }
    }
    return o;
}

fn sun_at(p: vec3f, n: vec3f, turn: f32) -> f32 {
    let q = env.sun_vp * vec4f(p + n * env.misc.z + normalize(SUN) * env.misc.z, 1.0);
    let uv = q.xy * vec2f(0.5, -0.5) + 0.5;
    if (max(abs(q.x), abs(q.y)) >= 1.0) { return 1.0; }
    var lit = 0.0;
    for (var i = 0; i < 14; i = i + 1) {
        let r = sqrt((f32(i) + 0.5) / 14.0) * env.misc.y;
        let a = f32(i) * 2.3999632 + turn;
        lit += textureSampleCompareLevel(sun_map, cmp, uv + r * vec2f(cos(a), sin(a)), q.z);
    }
    return lit / 14.0;
}

fn scatter_gbuffer(s: ScatterSurface, n0: vec3f) -> GBufferOut {
    SUN = env.sun.xyz; SUN_COL = env.sun_col.xyz; DRIFT = env.sun.w;
    let mode = env.streaks[0];
    let cam = frame.cam_pos_proj_scale.xyz;
    let dist = distance(cam, s.world_pos);
    let v = (cam - s.world_pos) / dist;
    var k = look(s, n0, v, dist);
    let n = k.n;
    let p = s.world_pos;
    let turn = 6.2831853 * h3(vec3i(floor(p * 1931.0)));
    let l = normalize(SUN);
    let ndl = max(dot(n, l), 0.0) * smoothstep(-0.02, 0.06, dot(n0, l));
    var sun = 0.0;
    if (ndl > 0.0) { sun = sun_at(p, n0, turn); }
    // sky light, each direction with its own shadow map
    // the maps get coarser with the size of the view
    let gap = max(0.050, 0.010 + 0.0000078 / env.misc.y);
    var amb = vec3f(0.0); var open = 0.0; var total = 0.0;
    let soft = max(1.3 / SKY_SIZE, 0.16 / (0.01456 / env.misc.y));
    for (var i = 0u; i < SKY_VIEWS_U; i = i + 1u) {
        let d = env.sky_dir[i].xyz;
        let c = dot(n, d);
        let c0 = dot(n0, d);
        total += max(c0, 0.0);
        if (c <= 0.0 || c0 <= 0.0) { continue; }
        let q = env.sky_vp[i] * vec4f(p + n0 * gap + d * gap * 0.5, 1.0);
        var vis = 1.0;
        if (max(abs(q.x), abs(q.y)) < 0.995) {
            // three taps over a patch, turned per pixel, melt the edges of the 24 shadows together
            let uv = q.xy * vec2f(0.5, -0.5) + 0.5;
            vis = 0.0;
            for (var t = 0; t < 3; t = t + 1) {
                let a = turn + f32(t) * 2.0943951 + f32(i) * 1.7;
                vis += textureSampleCompareLevel(sky_maps, cmp, uv + soft * (0.35 + 0.32 * f32(t)) * vec2f(cos(a), sin(a)), i, q.z) / 3.0;
            }
        }
        amb += sky(d) * (c * vis); open += c0 * vis;
    }
    amb *= 2.0 / f32(SKY_VIEWS_U) * 0.86;
    open = open / max(total, 1e-3);
    // soot where the rain does not reach
    if (s.material == 20u || (s.material == 33u && s.a > 4.5) || s.material == 30u) {
        let soot = smoothstep(0.75, 0.25, open) * smoothstep(0.30, 0.62, fbm3(p * vec3f(0.8, 0.45, 0.8) + 50.0));
        k.albedo *= mix(vec3f(1.0), vec3f(0.33, 0.31, 0.295), soot * (1.0 - mode.z) * select(1.0, 0.45, s.material == 30u));
    }
    // light off the sunny ground, dimmer the deeper a place is
    let down = clamp(0.5 - 0.5 * n.y, 0.0, 1.0);
    amb += vec3f(0.50, 0.41, 0.28) * down * mix(0.30, 1.0, open) * (1.0 - mode.z);
    amb += vec3f(0.150, 0.122, 0.085) * (1.0 - open) * (1.0 - mode.z);
    // inside: what the walls and the bright spots give back
    amb += vec3f(1.0, 0.86, 0.66) * mode.x * (0.85 - 0.25 * n.y) * (0.55 + 0.45 * open);
    for (var i = 1u; i < u32(env.misc.x); i = i + 1u) {
        let to = env.streaks[i].xyz - p;
        let d2 = dot(to, to);
        amb += vec3f(1.0, 0.80, 0.55) * env.streaks[i].w * (0.25 + 0.75 * max(dot(n, to / sqrt(d2 + 1e-4)), 0.0)) / (d2 + 16.0);
    }
    amb *= k.occ;

    let ndv = max(dot(n, v), 1e-3);
    let hv = normalize(l + v);
    let ndh = max(dot(n, hv), 0.0);
    let f0 = mix(vec3f(k.f0), k.albedo, k.metal);
    let a = k.rough * k.rough;
    let den = ndh * ndh * (a * a - 1.0) + 1.0;
    let D = a * a / (3.14159 * den * den + 1e-6);
    let V = 0.25 / (mix(ndv, 1.0, a) * mix(max(ndl, 0.02), 1.0, a) + 0.05);
    let Fs = f0 + (1.0 - f0) * pow(1.0 - max(dot(hv, v), 0.0), 5.0);
    let spec = min(D * V, 60.0) * Fs * ndl;
    let gloss = 1.0 - k.rough;
    let F = f0 + (max(vec3f(gloss), f0) - f0) * pow(1.0 - ndv, 5.0);
    let r = reflect(-v, n);
    var mirror = outside(r);
    if (s.material == 22u) { mirror = sky(vec3f(r.x, abs(r.y) + 0.001, r.z)); }
    let blur = smoothstep(0.12, 0.6, k.rough);
    if (mode.z > 0.5) { mirror = amb * 0.9; }
    let env_spec = mix(mirror, amb * 0.9 + 0.03, blur) * F * mix(open, 1.0, 0.35 * (1.0 - blur));
    var c = k.albedo * (1.0 - k.metal) * (SUN_COL * ndl * sun + amb);
    c += SUN_COL * spec * sun + env_spec + k.glow;
    // sun through leaves and grass
    if (s.material == 17u || s.material == 18u) {
        let back = max(dot(-n0, l), 0.0) * 0.55 + 0.10;
        c += k.albedo * vec3f(1.15, 1.25, 0.55) * SUN_COL * back * sun_at(p, l, turn) * k.occ;
    }
    // dust in the beam that falls through a round opening of the radius `mode.w` over the origin
    if (mode.w > 0.0) {
        let o1 = cam - vec3f(0.0, 42.8, 0.0);
        let d1 = -v;
        let oc = o1 - l * dot(o1, l); let dc = d1 - l * dot(d1, l);
        let A = dot(dc, dc); let B = dot(oc, dc); let C = dot(oc, oc) - mode.w * mode.w;
        let disc = B * B - A * C;
        if (disc > 0.0) {
            var t0 = max((-B - sqrt(disc)) / A, 0.0); var t1 = min((-B + sqrt(disc)) / A, dist);
            // only below the opening
            let top = (42.8 - cam.y) / d1.y;
            if (d1.y > 0.0) { t1 = min(t1, top); }
            c += SUN_COL * 0.0030 * max(t1 - t0, 0.0);
        }
    }
    // the finishing pass hazes for a street; undo most of it for a big view
    let was = exp(-max(dist - 6.0, 0.0) * 0.0018);
    let now = exp(-max(dist - 6.0, 0.0) * mode.y);
    let haze = vec3f(0.95, 0.80, 0.66);
    c = (mix(haze * vec3f(0.80, 0.95, 1.20), c, now) - haze * (1.0 - was)) / was;
    var o: GBufferOut;
    o.color = vec4f(c, 1.0);
    // mirror weight for wet ground, resolved on screen afterwards
    o.nrm = vec4f(n, k.mirror * F.x * mix(open, 1.0, 0.35));
    return o;
}
