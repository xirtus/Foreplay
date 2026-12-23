// SPDX-License-Identifier: MPL-2.0
// What the cathedrals and their grounds are made of, and their light: sun with soft shadows, sky light with real
// shadows from SKY_VIEWS directions, coloured light through leaded glass, light off the ground, and reflections.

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

// Stained glass. The pictures come from `stained_glass.rs`, painted piece by piece: light that gets
// through in rgb, 0 in w where lead lies. A layer is one opening wide and six high.
@group(3) @binding(4) var glass_pages: texture_2d_array<f32>;
@group(3) @binding(5) var glass_smooth: sampler;

// q: openings from the left edge and from the foot; px: openings that a pixel covers
fn picture(layer: i32, q: vec2f, px: f32) -> vec4f {
    let level = log2(max(px * f32(textureDimensions(glass_pages).x), 1.0));
    return textureSampleLevel(glass_pages, glass_smooth, vec2f(q.x, q.y / 6.0), layer, max(level - 0.4, 0.0));
}
// Two chapel windows tell the Passion: the Mount of Olives, the fourteen Stations of the Cross and the
// Resurrection, by `foreplay-tableau`. Each light has two pictures, read like a page, on a foot of
// tracery. Layers 16 to 21 hold the medallions for the head and the foot of the lights, three to a
// layer, no two alike; those at the foot carry the signs of the Passion. at: window and light from
// the left.
@group(3) @binding(PASSION_SLOT) var passion_pages: texture_2d_array<f32>;
@group(3) @binding(PASSION_SLOT_SMOOTH) var passion_smooth: sampler;
fn passion(q: vec2f, at: vec2i, px: f32) -> vec4f {
    let size = vec2f(textureDimensions(passion_pages));
    let high = size.y / size.x;
    let foot = high / 3.0;
    let y = (q.y - foot) / high;
    let place = at.x * 8 + at.y;
    var layer = place + select(4, 0, y >= 1.0); var v = fract(y); var x = q.x;
    if (y < 0.0 || y >= 2.0) {
        let k = place + select(4, 0, y >= 2.0);
        layer = 16 + k / 3;
        var up = select(q.y / foot, (y - 2.0) * 3.0, y >= 2.0);
        if (up > 0.985) {
            // the point over the panel: more of its ground, a free patch folded over and over
            x = 0.17 + 0.10 * abs(1.0 - 2.0 * fract((q.x - 0.5) / 0.20));
            up = 0.86 + 0.08 * abs(1.0 - 2.0 * fract((up - 0.985) / 0.16));
        }
        v = (f32(k % 3) + clamp(up, 0.002, 0.998)) / 3.0;
    }
    let level = max(log2(max(px * size.x, 1.0)) - 0.4, 0.0);
    return textureSampleLevel(passion_pages, passion_smooth, vec2f(x, v), layer, level);
}
// lancet `wide` m wide that is the light number `id`
fn lancet(q: vec2f, wide: f32, id: vec3i, px: f32) -> vec4f {
    let k = h3(id);
    if (wide < 1.15 && id.z == 7 && (id.x == 44 || id.x == 45)) { return passion(q, vec2i(45 - id.x, 5 - id.y), px / wide); }
    if (wide > 1.15) { return picture(6 + ((id.x + id.y * 2) & 3), q + vec2f(0.0, 3.0 * floor(k * 1.99)), px / wide); }
    // every third window has ruby grounds, the others blue
    return picture(select(array(0, 1, 3, 4)[i32(floor(k * 3.99))], select(2, 5, k > 0.5), id.x % 3 == 0), q + vec2f(0.0, floor(fract(k * 37.0) * 5.99)), px / wide);
}
// round light: q in radii from its middle
fn roundel(q: vec2f, k: f32, px: f32) -> vec4f {
    let i = i32(floor(k * 11.99));
    return picture(10 + i / 6, 0.5 + 0.5 * q + vec2f(0.0, f32(i % 6)), px);
}
fn petal(q: vec2f, k: f32, px: f32) -> vec4f {
    let i = i32(floor(k * 3.99));
    return picture(12 + i / 2, vec2f(0.5 + 0.5 * q.x, 2.5 + 0.5 * q.y + 3.0 * f32(i % 2)), px);
}
// place on its window of a point of the long walls of nave and choir (they count from the towers and
// from the crossing): x from the middle of the bay, number of the bay
fn long_wall(z: f32) -> vec2f {
    var q = (-16.0 - z) / 5.6;
    if (z < -67.8) { q = (-74.8 - z) / 5.6 + 20.0; }
    return vec2f((fract(q) - 0.5) * 5.6, floor(q));
}
// foot of the clerestory windows
const SILL = 19.878;
fn long_light(z: f32, high: bool, side: f32) -> vec3i {
    let b = long_wall(z);
    return vec3i(i32(b.y) + select(0, 40, side > 0.0), i32(floor(b.x / select(0.925, 1.85, high))) + 4, 7);
}
fn long_glass(z: f32, y: f32, high: bool, side: f32, px: f32) -> vec4f {
    let pitch = select(0.925, 1.85, high); let wide = select(0.725, 1.59, high);
    let x = (fract(long_wall(z).x / pitch) - 0.5) * pitch / wide;
    if (abs(x) > 0.5) { return vec4f(0.0); }
    return lancet(vec2f(0.5 + x, (y - select(2.7, SILL, high)) / wide), wide, long_light(z, high, side), px);
}

// pale limestone of the Paris basin: beds, washed faces, grey where dirt stays (see `soot`); 
// a = 1: a panel of many stones, 2: the river wall, 3: carved, 4: drums of a shaft
fn travertine(s: ScatterSurface, o0: Look, w: vec3f, n0: vec3f, dist: f32) -> Look {
    var o = o0;
    var r = h1(s.seed); var r2 = h1(s.seed + 3u);
    let side = 1.0 - abs(n0.y);
    var joint = 0.0;
    let inside = env.streaks[0].z > 0.5;
    if (s.a > 3.5 && s.a < 4.5 && abs(n0.y) < 0.3) {
        // a shaft: drums 0.74 m high, each from its own block
        let row = (w.y - 0.93) / 0.74;
        let id = vec3i(i32(floor(w.x / 3.0 + 0.5)), i32(floor(row)), i32(floor(w.z / 5.6)));
        r = h3(id); r2 = h3(id + vec3i(0, 50, 4));
        joint = smoothstep(0.008 + 0.0011 * dist, 0.002, (0.5 - abs(fract(row) - 0.5)) * 0.74) * smoothstep(90.0, 20.0, dist);
    }
    if (s.a > 0.5 && s.a < 1.5 && abs(n0.y) < 0.5) {
        let row = w.y / 0.52;
        let t = normalize(vec3f(n0.z, 0.0, -n0.x) + vec3f(1e-4, 0.0, 0.0));
        let along = dot(w, t) / 1.02 + 0.5 * floor(row) + 0.2 * h3(vec3i(i32(floor(row)), 1, 2));
        let id = vec3i(i32(floor(along)), i32(floor(row)), 7);
        let plain = smoothstep(190.0, 60.0, dist);
        r = mix(0.5, h3(id), plain); r2 = mix(0.5, h3(id + vec3i(0, 0, 4)), plain);
        let px = 0.0011 * dist;
        let e = vec2f((0.5 - abs(fract(along) - 0.5)) * 1.02, (0.5 - abs(fract(row) - 0.5)) * 0.52);
        joint = smoothstep(0.012 + px, 0.003, min(e.x, e.y)) * smoothstep(140.0, 25.0, dist);
    }
    var c = mix(vec3f(0.385, 0.348, 0.288), vec3f(0.540, 0.495, 0.418), r * 0.6 + 0.4 * r2);
    c = mix(c, vec3f(0.50, 0.385, 0.245), smoothstep(0.78, 1.0, r2) * 0.45);
    c = mix(c, vec3f(0.385, 0.375, 0.345), smoothstep(0.70, 1.0, r) * 0.35);
    c *= 0.90 + 0.18 * vnoise(vec3f(w.x * 0.8, w.y * 7.0 + r * 30.0, w.z * 0.8));
    c *= 0.80 + 0.36 * fbm3(w * 1.1 + r * 5.0);
    if (s.aux > 1.5) {
        // aged stone: the building says where dirt, damp and fresh breaks are
        let worn = clamp(s.aux - 2.0, 0.0, 1.0); let dirt = s.uv.x; let damp = s.uv.y;
        c = mix(c, vec3f(0.60, 0.535, 0.425), smoothstep(0.10, 0.65, worn) * 0.55);
        let grain = 0.75 + 0.5 * fbm3(w * 14.0);
        c = mix(c, vec3f(0.120, 0.108, 0.092), clamp(dirt * grain, 0.0, 0.86));
        c *= mix(vec3f(1.0), vec3f(0.56, 0.58, 0.46), clamp(damp * (0.6 + 0.7 * fbm3(w * 3.0)), 0.0, 1.0));
        // orange and grey lichen in the open
        c = mix(c, vec3f(0.46, 0.34, 0.13), smoothstep(0.70, 0.80, fbm3(w * 5.0 + 17.0)) * (1.0 - dirt) * 0.40);
        c *= 1.0 - 0.10 * smoothstep(0.70, 0.84, vnoise(w * 55.0)) * smoothstep(20.0, 4.0, dist);
    } else if (env.streaks[0].z < 0.5) {
        c = mix(c, vec3f(0.27, 0.245, 0.205), smoothstep(0.46, 0.74, fbm3(w * vec3f(0.20, 0.07, 0.20) + 27.0)) * 0.42 * side);
        // rain runs
        let run = vnoise(vec3f(w.x * 2.2, w.y * 0.14, w.z * 2.2)) * 0.6 + 0.4 * vnoise(vec3f(w.x * 6.0, w.y * 0.30, w.z * 6.0));
        c *= 1.0 - 0.38 * smoothstep(0.52, 0.80, run) * side;
        // lichen and dirt on ledges, black crust below them
        c = mix(c, vec3f(0.20, 0.190, 0.160), smoothstep(0.45, 0.95, n0.y) * smoothstep(0.25, 0.55, fbm3(w * 0.9 + 2.0)) * 0.80);
        c = mix(c, vec3f(0.115, 0.105, 0.092), smoothstep(0.1, -0.7, n0.y) * 0.60);
    } else {
        // cleaned stone inside: cream blocks, some honey, some grey, each with its own bedding
        c = mix(vec3f(0.560, 0.522, 0.455), vec3f(0.670, 0.635, 0.565), r);
        c = mix(c, vec3f(0.600, 0.500, 0.350), smoothstep(0.66, 1.0, r2) * 0.38);
        c = mix(c, vec3f(0.520, 0.515, 0.495), smoothstep(0.30, 0.0, r2) * 0.45);
        let bed = fbm3(vec3f(w.x * 0.9, w.y * 6.5 + r * 40.0, w.z * 0.9));
        c *= 0.91 + 0.18 * bed;
        // shells and small holes
        let close = smoothstep(26.0, 5.0, dist);
        c *= 1.0 - 0.13 * smoothstep(0.72, 0.84, vnoise(w * 60.0 + r * 20.0)) * close;
        c = mix(c, c * vec3f(1.10, 1.07, 1.02), smoothstep(0.72, 0.82, vnoise(w * vec3f(34.0, 60.0, 34.0))) * close);
        // candle smoke high up, hands and shoulders low down
        c *= 1.0 - 0.20 * smoothstep(0.40, 0.75, fbm3(w * vec3f(0.35, 0.10, 0.35) + 11.0)) * smoothstep(4.0, 16.0, w.y);
        c *= mix(1.0, 0.86, smoothstep(2.0, 1.0, w.y) * smoothstep(0.35, 0.65, fbm3(w * 1.6)) * side);
    }
    // river wall: damp and green towards the water
    if (s.a > 1.5 && s.a < 2.5) { c *= mix(vec3f(0.36, 0.40, 0.28), vec3f(0.74, 0.72, 0.68), smoothstep(-7.2, -3.0, w.y + 1.6 * vnoise(w * 0.5))); }
    c *= 1.0 - select(0.45, 0.30, inside) * joint;
    o.rough = 0.88;
    o.n = bump(w, n0, 11.0, 0.10 * smoothstep(60.0, 8.0, dist));
    if (inside) {
        // strokes of a toothed chisel, slanting, turned from block to block
        let t = normalize(vec3f(n0.z, 0.0, -n0.x) + vec3f(1e-4, 0.0, 0.0));
        let q = vec2f(dot(w, t), w.y) * 1.0; let lean = select(0.85, -0.7, r > 0.5);
        let near = smoothstep(16.0, 3.0, dist) * side * select(1.0, 0.25, s.a > 2.5 && s.a < 3.5);
        let wave = (q.x * lean + q.y) * 210.0 + 3.0 * vnoise(w * 9.0);
        o.n = normalize(o.n + (t * lean + vec3f(0.0, 1.0, 0.0)) * cos(wave) * 0.13 * near * smoothstep(0.25, 0.6, vnoise(w * 3.0 + r * 8.0)));
        o.n = normalize(mix(o.n, bump(w, o.n, 38.0, 0.10), smoothstep(12.0, 3.0, dist)));
        // worn smooth where people pass
        o.rough = mix(0.86, 0.52, smoothstep(2.2, 1.2, w.y) * side);
        if (s.a > 2.5 && s.a < 3.5) {
            // the ground of a carving keeps its dust and its shade, the ridges are rubbed clean
            let up = smoothstep(0.02, 0.85, s.aux);
            c *= mix(vec3f(0.52, 0.49, 0.45), vec3f(1.10, 1.09, 1.07), up);
            o.occ = mix(0.60, 1.0, up); o.rough = mix(0.9, 0.55, up);
        }
    }
    o.albedo = c;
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

// a: 0 town square, 1 garden by the river
fn earth(s: ScatterSurface, o0: Look, w: vec3f, n0: vec3f, dist: f32) -> Look {
    var o = o0;
    o.rough = 0.9;
    let fine = mix(1.0, 0.60 + 0.8 * vnoise(w * vec3f(31.0, 3.0, 31.0)), smoothstep(70.0, 10.0, dist));
    let t = mix(vec3f(0.090, 0.125, 0.030), vec3f(0.150, 0.185, 0.055), fbm3(w * 0.4 + 3.0)) * (0.62 + 0.76 * fbm3(w * 5.0)) * fine;
    let g = mix(vec3f(0.36, 0.31, 0.23), vec3f(0.46, 0.40, 0.31), fbm3(w * 0.35)) * (0.7 + 0.55 * fbm3(w * 2.7)) * fine;
    if (w.y < -1.6) { o.albedo = mix(vec3f(0.09, 0.085, 0.06), t, smoothstep(-6.0, -3.0, w.y)); return o; }
    if (s.a > 0.5 || w.x > 34.6) {
        // lawns with gravel walks
        let path = min(abs(fract(w.x / 19.0 + 0.25) - 0.5) * 19.0, abs(length(w.xz - vec2f(0.0, -112.0)) - 39.0));
        o.albedo = mix(g, t, smoothstep(1.5, 1.9, path + 0.3 * vnoise(w * 3.0)));
        o.n = bump(w, n0, 5.0, 0.25 * smoothstep(90.0, 10.0, dist));
        return o;
    }
    // sawn slabs in courses, setts near the edges
    let size = vec2f(0.95, 0.62);
    let v = floor(w.z / size.y);
    let cell = vec2f(w.x / size.x + 0.37 * v, w.z / size.y);
    let id = floor(cell);
    let f = (0.5 - abs(fract(cell) - 0.5)) * size;
    let near = smoothstep(150.0, 30.0, dist);
    var b = mix(vec3f(0.285, 0.268, 0.238), vec3f(0.425, 0.400, 0.352), mix(0.5, h3(vec3i(vec2i(id), 4)), near)) * (0.78 + 0.42 * fbm3(w * 0.7));
    b *= 0.84 + 0.30 * vnoise(w * 24.0);
    b = mix(b, vec3f(0.13, 0.12, 0.10), smoothstep(0.014 + 0.0012 * dist, 0.004, min(f.x, f.y)) * smoothstep(60.0, 12.0, dist) * 0.8);
    b = mix(b, b * 0.62, smoothstep(0.52, 0.72, fbm3(w * 0.24 + 40.0)) * 0.6);
    o.albedo = b; o.rough = 0.72;
    o.n = bump(w, n0, 7.0, 0.10 * near);
    return o;
}
// the same patches as ground.rs draws its lawns in, near enough
fn noise2(w: vec3f) -> f32 { return fbm3(vec3f(w.x * 0.05 + 3.0, 0.0, w.z * 0.05)); }

// ---- floor inside: cut marble and small cubes, after the star patterns of Seville, Toledo and Granada
const CREAM = vec3f(0.60, 0.555, 0.465); const COAL = vec3f(0.045, 0.045, 0.050); const OXBLOOD = vec3f(0.330, 0.050, 0.042);
const VERDE = vec3f(0.050, 0.205, 0.130); const AMBER = vec3f(0.660, 0.400, 0.085); const AZUL = vec3f(0.030, 0.105, 0.360);

// eight-pointed star of two squares, half side 1 at the value 1
fn star(p: vec2f) -> f32 {
    let a = abs(p);
    return min(max(a.x, a.y), (a.x + a.y) * 0.70710678);
}
fn line(d: f32, w: f32, px: f32) -> f32 { return smoothstep(w + px, max(w - px, 0.0), abs(d)); }
fn past(d: f32, px: f32) -> f32 { return smoothstep(-px, px, d); }

// two ribbons that cross over and under along x, in a lane from -1 to 1
fn braid(p: vec2f, px: f32) -> vec3f {
    let half = 1.35;
    let k = floor(p.x / half); let t = p.x * 3.14159265 / half;
    let steep = sqrt(1.0 + pow(0.62 * 3.14159265 / half * cos(t), 2.0));
    let a = (p.y - 0.62 * sin(t)) / steep; let b = (p.y + 0.62 * sin(t)) / steep;
    // the crossings lie at whole k; the one on top changes from one to the next
    let near = i32(round(p.x / half)); let first = (near & 1) == 0;
    var c = COAL;
    let da = select(b, a, first); let db = select(a, b, first);
    let ca = select(OXBLOOD, AZUL, first); let cb = select(AZUL, OXBLOOD, first);
    c = mix(c, mix(CREAM, cb, past(0.15 - abs(db), px)), past(0.25 - abs(db), px));
    c = mix(c, COAL, past(0.31 - abs(da), px));
    c = mix(c, mix(CREAM, ca, past(0.15 - abs(da), px)), past(0.25 - abs(da), px));
    // a bead in every eye
    let e = vec2f(p.x - (k + 0.5) * half, p.y);
    return mix(c, AMBER, past(0.16 - length(e), px));
}
// stars and crosses that share their edges
fn mosaic_field(p: vec2f, px0: f32) -> vec3f {
    var c = CREAM;
    let s = 0.62; let px = px0 / s;
    let g = vec2f(p.x - 1.20, p.y) / s; let id = floor(g);
    let q = fract(g) - 0.5; let m = star(q);
    let k = (i32(id.x) + i32(id.y)) & 1;
    let o = 0.5 - abs(q); let n = star(o);
    c = CREAM;
    c = mix(c, select(OXBLOOD, VERDE, k == 0), past(0.330 - m, px));
    c = mix(c, CREAM, past(0.225 - m, px));
    c = mix(c, select(AZUL, COAL, k == 0), past(0.195 - m, px));
    c = mix(c, AMBER, past(0.085 - m, px));
    c = mix(c, COAL, past(0.115 - n, px)); c = mix(c, AMBER, past(0.050 - n, px));
    return c;
}
fn mosaic(w: vec3f, dist: f32) -> vec3f {
    let px0 = 0.0006 * dist + 0.0015;
    let ax = abs(w.x);
    var c = CREAM;
    if (ax < 0.92) {
        // the middle walk: great stars, one after another, with small ones between
        let s = 1.70; let px = px0 / 0.85;
        var q = vec2f(w.x, (fract(w.z / s) - 0.5) * s) / 0.85;
        let m = star(q); let turned = star(vec2f(q.x + q.y, q.x - q.y) * 0.70710678 * 1.0);
        c = VERDE;
        c = mix(c, CREAM, past(0.705 - m, px));
        c = mix(c, OXBLOOD, past(0.665 - m, px));
        c = mix(c, CREAM, past(0.525 - m, px));
        c = mix(c, AZUL, past(0.495 - m, px));
        // rays between the points
        let a = atan2(q.y, q.x); let r = length(q);
        let ray = abs(fract(a / 0.78539816) - 0.5) * 0.78539816 * r;
        c = mix(c, CREAM, past(0.36 - m, px));
        c = mix(c, AMBER, past(0.335 - m, px));
        c = mix(c, COAL, past(0.05 * (1.0 - r * 1.6) - ray, px) * step(r, 0.45));
        c = mix(c, OXBLOOD, past(0.135 - turned, px));
        c = mix(c, CREAM, past(0.055 - r, px));
        // corners
        let o = abs(q) - vec2f(1.0);
        let n = star(o);
        c = mix(c, CREAM, past(0.33 - n, px)); c = mix(c, AMBER, past(0.29 - n, px)); c = mix(c, COAL, past(0.17 - n, px)); c = mix(c, CREAM, past(0.09 - n, px));
        c = mix(c, CREAM, line(ax / 0.85 - 1.05, 0.025, px));
    } else if (ax < 1.20) {
        c = braid(vec2f(w.z, ax - 1.06) / 0.14, px0 / 0.14);
    } else if (ax < 4.95 || (ax > 5.35 && w.z < -60.8 && w.z > -74.8)) {
        c = mosaic_field(vec2f(ax, w.z), px0);
    } else if (ax < 5.35) {
        c = braid(vec2f(w.z, ax - 5.15) / 0.20, px0 / 0.20);
    } else if (ax < 6.72) {
        // between the piers: waves of three colours
        let px = px0 / 0.34;
        let q = vec2f(w.z / 0.56, (ax - 5.35) / 0.34);
        let f = fract(q.y + abs(fract(q.x) - 0.5) * 1.5); let id = i32(floor(q.y + abs(fract(q.x) - 0.5) * 1.5)) & 1;
        c = mix(CREAM, select(VERDE, AZUL, id == 0), past(f - 0.42, px) * past(0.94 - f, px));
    } else {
        // aisles: cubes that seem to stand, framed bay by bay, with a wheel in each
        let bay = long_wall(w.z).x; let mid = select(9.45, 15.35, ax > 12.4);
        if (ax > 18.3) { return mosaic_field(vec2f(ax, w.z), px0) * (0.80 + 0.36 * fbm3(w * 2.1)); }
        let q = vec2f(ax - mid, bay); let r = length(q); let px = px0;
        let s = 0.30;
        let h = vec2f(q.x / s, q.y / (s * 1.7320508));
        let a = h - round(h); let b = h - 0.5 - round(h - 0.5);
        let A = a * vec2f(1.0, 1.7320508); let B = b * vec2f(1.0, 1.7320508);
        let v = select(B, A, dot(A, A) < dot(B, B));
        let t = atan2(v.y, v.x) + 6.2831853;
        let face = i32(floor(t / 2.0943951 + 0.25)) % 3;
        c = select(select(COAL * 1.6, CREAM, face == 0), VERDE, face == 1);
        // wheel of sixteen
        let R = 1.62;
        if (r < R) {
            let seg = atan2(q.y, q.x) / 0.39269908; let u = abs(fract(seg) - 0.5) * 0.39269908 * r;
            c = CREAM;
            c = mix(c, OXBLOOD, past(0.30 * (1.0 - abs(r - 0.85) / 0.62) * 0.55 - u, px));
            let seg2 = seg + 0.5; let u2 = abs(fract(seg2) - 0.5) * 0.39269908 * r;
            c = mix(c, AZUL, past(0.13 * (1.0 - abs(r - 1.12) / 0.30) - u2, px));
            c = mix(c, COAL, line(r - 1.55, 0.05, px)); c = mix(c, AMBER, line(r - 1.47, 0.018, px));
            let m = star(q);
            c = mix(c, COAL, past(0.27 - m, px)); c = mix(c, AMBER, past(0.24 - m, px)); c = mix(c, AZUL, past(0.13 - m, px));
        }
        let e = min(2.72 - abs(q.x), 2.72 - abs(q.y));
        c = mix(c, CREAM, past(0.16 - e, px)); c = mix(c, OXBLOOD, line(e - 0.05, 0.035, px));
    }
    // small cubes with mortar between, no two alike; veins
    let q = w.xz / 0.034; let id = floor(q);
    let e = 0.5 - abs(fract(q) - 0.5);
    let near = smoothstep(13.0, 4.0, dist);
    c *= mix(1.0, 0.74 + 0.50 * h3(vec3i(vec2i(id), 3)), near);
    c = mix(c, vec3f(0.23, 0.215, 0.19), smoothstep(0.10 + 0.03 * dist, 0.02, min(e.x, e.y)) * near * 0.75);
    c *= 0.80 + 0.36 * fbm3(w * 2.1);
    return c;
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
            o.albedo = mix(vec3f(0.115, 0.125, 0.133), vec3f(0.205, 0.215, 0.222), fbm3(w * vec3f(1.6, 0.5, 1.6))) * (0.88 + 0.24 * r); o.rough = 0.55; o.f0 = 0.06;
        }
        case 11u: {                                            // light paving
            var c = mix(vec3f(0.40, 0.375, 0.325), vec3f(0.52, 0.49, 0.43), r);
            c *= 0.80 + 0.36 * fbm3(w * 2.2);
            c *= mix(1.0, 0.86 + 0.28 * vnoise(w * 70.0), near);
            o.albedo = c * (1.0 - 0.15 * s.aux); o.rough = 0.8;
            if (env.streaks[0].z > 0.5) {
let p = mosaic(w, dist);
                o.albedo = p; o.rough = 0.30; o.mirror = 0.6;
            }
        }
        case 40u: {                                            // leaded glass
            let px = 0.0009 * dist;
            var g = vec4f(0.0);
            // seen from outside the pictures would be mirrored
            let q = vec2f(select(s.uv.x, select(1.0, 0.0, s.a < 0.0) - s.uv.x, env.streaks[0].z > 0.5), s.uv.y);
            let k = h1(s.seed + 11u);
            if (s.a > -0.5) {
                // the light on the floor and the walls picks the same pictures
                var id = vec3i(i32(s.seed & 1023u), 3, 5);
                if (abs(n0.x) > 0.95) { id = long_light(w.z, w.y > 18.5, w.x); }
                g = lancet(q, select(s.a, 0.8, s.a == 0.0), id, px);
            } else if (s.a > -1.5) { g = roundel(q, k, px / 1.2); } else { g = petal(q, fract((-2.0 - s.a) * 6.0 + 0.02), px / 1.5); }
            if (env.streaks[0].z > 0.5) {
                let toward = 0.62 + 1.0 * max(dot(-n0, normalize(SUN)), 0.0);
                o.albedo = vec3f(0.01); o.rough = 0.6;
                // the sky behind is not even, and six centuries of weather sit on the panes
                let sky_behind = 0.70 + 0.55 * vnoise(w * 0.55 + 3.0);
                let grime = 0.72 + 0.42 * fbm3(w * 5.0);
                o.glow = g.rgb * 1.25 * toward * sky_behind * grime;
            } else {
                o.albedo = mix(vec3f(0.035, 0.036, 0.040), g.rgb * 0.14 + 0.012, g.w); o.rough = mix(0.6, 0.12, g.w);
                o.n = normalize(n0 + 0.10 * (vec3f(vnoise(w * 5.0), vnoise(w * 5.0 + 7.0), vnoise(w * 5.0 + 3.0)) - 0.5));
            }
        }
        case 41u: { o.albedo = vec3f(0.028, 0.027, 0.026) * (0.8 + 0.4 * r); o.rough = 0.45; o.f0 = 0.06; }
        case 42u: { o.albedo = mix(vec3f(0.13, 0.25, 0.20), vec3f(0.22, 0.36, 0.29), fbm3(w * 1.7)) * (0.75 + 0.4 * vnoise(w * 6.0)); o.rough = 0.8; }
        case 17u: {                                            // leaves; a: 0 broad tree, 1 dark shrub, 2 box hedge, 3 olive and dry scrub
            var c = mix(vec3f(0.050, 0.088, 0.018), vec3f(0.115, 0.150, 0.034), r);
            if (s.a > 0.5) { c = mix(vec3f(0.026, 0.056, 0.016), vec3f(0.055, 0.090, 0.024), r); }
            if (s.a > 1.5) { c = mix(vec3f(0.055, 0.092, 0.020), vec3f(0.085, 0.125, 0.032), r); }
            if (s.a > 2.5) { c = mix(vec3f(0.115, 0.125, 0.066), vec3f(0.21, 0.185, 0.095), r); }
            c *= 0.65 + 0.7 * vnoise(s.local_pos * 9.0 + r * 40.0);
            o.albedo = c * (0.55 + 0.45 * smoothstep(0.5, 1.0, s.aux)); o.rough = 0.5; o.f0 = 0.03;
            o.occ = 0.35 + 0.65 * smoothstep(0.45, 1.0, s.aux);
        }
        case 18u: {                                            // dry summer grass
            var c = mix(vec3f(0.150, 0.150, 0.052), vec3f(0.260, 0.220, 0.095), smoothstep(0.35, 0.65, fbm3(w * 0.5 + 3.0)));
            c *= (0.60 + 0.65 * s.aux) * (0.80 + 0.4 * r);
            o.albedo = c; o.rough = 0.6; o.occ = 0.6 + 0.4 * s.aux;
        }
        case 19u: { o = earth(s, o, w, n0, dist); }
        case 20u: { o = painted(s, travertine(s, o, w, n0, dist), n0, dist); }
        case 32u: {
            let g = fbm3(w * vec3f(14.0, 2.0, 1.2));
            o.albedo = mix(vec3f(0.20, 0.135, 0.080), vec3f(0.36, 0.265, 0.165), g) * (0.85 + 0.3 * r); o.rough = 0.8;
            if (env.streaks[0].z < 0.5) { o.albedo *= 0.42; }
        }
        case 33u: { o = marble(s, o, w, n0, dist); }
        case 35u: {                                            // town houses: a 1 wall, 0 trim
            var c = mix(vec3f(0.46, 0.41, 0.32), vec3f(0.55, 0.50, 0.41), r);
            c *= 0.78 + 0.40 * fbm3(w * vec3f(0.6, 0.25, 0.6));
            o.albedo = c; o.rough = 0.9;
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
        case 43u: {                                            // ivy; uv lies in the leaf, stalk at 0; aux its shade
            let q = s.uv; let own = s.aux;
            var c = mix(vec3f(0.022, 0.058, 0.014), vec3f(0.060, 0.112, 0.022), own);
            c = mix(c, vec3f(0.125, 0.165, 0.040), smoothstep(0.90, 1.0, own));
            // five pale veins from the stalk
            var vein = 1.0;
            for (var i = 0; i < 5; i = i + 1) {
                let a = (f32(i) - 2.0) * 0.62; let d = vec2f(sin(a), cos(a));
                let p = q - vec2f(0.0, 0.10); let t = max(dot(p, d), 0.0);
                vein = min(vein, length(p - d * t) + t * 0.004);
            }
            let close = smoothstep(9.0, 3.0, dist);
            c = mix(c, vec3f(0.150, 0.190, 0.085), smoothstep(0.022, 0.006, vein) * 0.75 * close);
            c *= 0.80 + 0.4 * vnoise(w * 60.0 + own * 40.0);
            o.albedo = c; o.rough = mix(0.34, 0.55, fract(own * 7.0)); o.f0 = 0.04;
        }
        case 26u: {
            let g = fbm3(w * vec3f(9.0, 2.0, 9.0));
            o.albedo = mix(vec3f(0.075, 0.060, 0.045), vec3f(0.19, 0.16, 0.125), g); o.rough = 0.9;
            o.n = bump(w, n0, 12.0, 0.4);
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
    // the colour that the panes give the sun: the clerestory first, windows of the chapels for low places
    var tint = vec3f(1.0);
    if (mode.z > 0.5 && sun > 0.0) {
        var q = p + l * max((6.47 - p.x) / max(l.x, 0.05), 0.0);
        if (q.y < 18.5 || p.x > 6.2) { q = p + l * max((23.53 - p.x) / max(l.x, 0.05), 0.0); }
        // the sun is half a degree wide: far from the pane its colours melt together
        let wide = 0.006 * distance(p, q);
        var sum = vec3f(0.0);
        for (var i = 0; i < 16; i = i + 1) {
            let a = turn + f32(i) * 2.399963; let e = wide * sqrt((f32(i) + 0.5) / 16.0) * 1.6;
            let g = long_glass(q.z + e * cos(a), q.y + e * sin(a), q.y > 18.5, q.x, 0.004);
            sum += g.rgb * 2.6;
        }
        tint = sum / 16.0;
        let grey = dot(tint, vec3f(0.3, 0.5, 0.2));
        tint = max(mix(vec3f(grey), tint, 1.55), vec3f(0.0)) * 1.05 + 0.015;
    }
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
    if (s.material == 20u || s.material == 35u) {
        let soot = smoothstep(0.75, 0.25, open) * smoothstep(0.30, 0.62, fbm3(p * vec3f(0.8, 0.45, 0.8) + 50.0));
        k.albedo *= mix(vec3f(1.0), vec3f(0.33, 0.31, 0.295), soot * (1.0 - mode.z) * select(1.0, 0.45, s.material == 35u));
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
    if (mode.z > 0.5) { mirror = amb * 0.5; }
    let env_spec = mix(mirror, amb * 0.9 + 0.03, blur) * F * mix(open, 1.0, 0.35 * (1.0 - blur));
    var c = k.albedo * (1.0 - k.metal) * (SUN_COL * tint * ndl * sun + amb) + k.glow;
    c += SUN_COL * tint * spec * sun + env_spec;
    // sun through leaves and grass
    if (s.material == 17u || s.material == 18u || s.material == 43u) {
        let back = max(dot(-n0, l), 0.0) * 0.55 + 0.10;
        c += k.albedo * vec3f(1.15, 1.25, 0.55) * SUN_COL * back * sun_at(p, l, turn) * k.occ;
    }
    // this scene hazes itself: the finishing pass is told to add none
    let now = exp(-max(dist - 6.0, 0.0) * mode.y);
    let haze = vec3f(0.95, 0.80, 0.66);
    let air = select(haze * vec3f(0.80, 0.95, 1.20), vec3f(0.50, 0.475, 0.45), mode.z > 0.5);
    c = mix(air, c, now);
    var o: GBufferOut;
    o.color = vec4f(c, 1.0);
    // mirror weight for wet ground, resolved on screen afterwards
    o.nrm = vec4f(n, k.mirror * F.x * mix(open, 1.0, 0.35));
    return o;
}
