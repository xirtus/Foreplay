// SPDX-License-Identifier: MPL-2.0
// Stone, tile, paint, glass and carpet of the mosques. Ornament is drawn from distances and carries a
// height in metres, which turns the light like the carved or painted relief it stands for. No figures;
// the only word is "Allah" in square Kufic.

struct Env {
    sun_vp: mat4x4f,
    sky_vp: array<mat4x4f, SKY_VIEWS>,
    sky_dir: array<vec4f, SKY_VIEWS>,
    streaks: array<vec4f, 64>,
    misc: vec4f,            // streak count, sun penumbra (uv), sun offset (m)
    sun: vec4f,
    sun_col: vec4f,
};
// streaks[0]: light inside, haze per metre, 1 = inside, height of the big windows;
// streaks[1]: the soft light comes from maps cut open at this reach, reach of the sun, radius of the maps;
// from [2] on: lamps and windows that light the room, with their strength (below 0: cool)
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
struct Look { albedo: vec3f, rough: f32, f0: f32, metal: f32, occ: f32, n: vec3f, glow: vec3f, mirror: f32, h: f32 };
// a pattern: colour, height in metres, share of gold
struct Orn { c: vec3f, h: f32, gold: f32 };

const TAU: f32 = 6.2831853;
const COBALT = vec3f(0.013, 0.036, 0.215);
const NAVY = vec3f(0.008, 0.016, 0.085);
const TURQ = vec3f(0.018, 0.270, 0.310);
const PALE = vec3f(0.110, 0.360, 0.500);
const WHITE = vec3f(0.740, 0.715, 0.640);
const YELLOW = vec3f(0.640, 0.370, 0.050);
const LEAFG = vec3f(0.030, 0.165, 0.065);
const RED = vec3f(0.470, 0.050, 0.026);
const GOLD = vec3f(0.860, 0.560, 0.200);
const BUFF = vec3f(0.350, 0.250, 0.160);

var<private> GX: vec3f;
var<private> GY: vec3f;

// turns a normal by the slope of a height
fn raise(n: vec3f, hx: f32, hy: f32) -> vec3f {
    let r1 = cross(GY, n); let r2 = cross(n, GX);
    let det = dot(GX, r1);
    if (abs(det) < 1e-14) { return n; }
    let g = (r1 * hx + r2 * hy) / det;
    return normalize(n - g * min(1.0, 1.1 / max(length(g), 1e-5)));
}
fn bump(p: vec3f, n: vec3f, freq: f32, amount: f32) -> vec3f {
    let e = 0.35;
    let q = p * freq;
    let c = vnoise(q);
    let g = vec3f(vnoise(q + vec3f(e, 0.0, 0.0)) - c, vnoise(q + vec3f(0.0, e, 0.0)) - c, vnoise(q + vec3f(0.0, 0.0, e)) - c) / e;
    return normalize(n - (g - n * dot(g, n)) * amount);
}
fn cover(d: f32, px: f32) -> f32 { return clamp(0.5 - d / max(px, 1e-6), 0.0, 1.0); }
// paints a shape of the distance `d` over a pattern, raised by `up` with a soft edge
fn over(o: Orn, d: f32, px: f32, c: vec3f, up: f32) -> Orn {
    let k = cover(d, px);
    var r = o;
    r.c = mix(o.c, c, k);
    r.h = mix(o.h, up, smoothstep(0.0, 0.006 + px, -d + px * 0.5));
    r.gold = mix(o.gold, 0.0, k);
    return r;
}
fn gilded(o: Orn, d: f32, px: f32, up: f32) -> Orn {
    var r = over(o, d, px, GOLD, up);
    r.gold = mix(o.gold, 1.0, cover(d, px));
    return r;
}
fn turn2(p: vec2f, a: f32) -> vec2f { let c = cos(a); let s = sin(a); return vec2f(c * p.x - s * p.y, s * p.x + c * p.y); }
fn almond(p: vec2f, l: f32, w: f32) -> f32 {
    // two arcs that meet in points
    let q = abs(p);
    let r = (l * l + w * w) / (2.0 * w);
    return max(length(vec2f(q.x, q.y + r - w)) - r, q.x - l);
}
fn petals(p: vec2f, n: f32, r: f32, deep: f32) -> f32 {
    let a = atan2(p.y, p.x);
    return length(p) - r * (1.0 - deep + deep * abs(cos(a * n * 0.5)));
}
fn hash2(c: vec2f, k: i32) -> f32 { return h3(vec3i(vec2i(c), k)); }

struct Hues { stem: vec3f, leaf: vec3f, bloom: vec3f, eye: vec3f, small: vec3f };

// spirals that carry leaves, a flower in the middle of each and a small one where four meet;
// `size` metres from middle to middle
fn scroll(o0: Orn, p: vec2f, size: f32, px0: f32, hue: Hues, up: f32) -> Orn {
    var o = o0;
    let px = px0 / size;
    let q = p / size;
    let cell = floor(q);
    var f = fract(q) - 0.5;
    let corner = abs(f) - 0.5;
    let odd = (i32(cell.x) + i32(cell.y)) & 1;
    if (odd == 1) { f.x = -f.x; }
    let far = smoothstep(0.05, 0.20, px);
    let n = 3.1;
    let r = length(f);
    let a = atan2(f.y, f.x) + 0.8;
    let ph = a / TAU + r * n;
    let t = fract(ph) - 0.5;
    let across = t / n;
    let rc = max(r - across, 0.0);
    let live = r - 0.47;
    let u = 3.14159 * n * rc * rc / 0.105;
    let side = select(-1.0, 1.0, (i32(floor(u)) & 1) == 0);
    let l = turn2(vec2f((fract(u) - 0.5) * 0.105, across - side * 0.040), side * 0.75);
    let s = size;
    // sizes are kept in metres so that heights and edges stay right
    o = over(o, max(abs(across) - 0.0125, live) * s, px0, hue.stem, up * 0.6);
    o = over(o, max(almond(l, 0.050, 0.020), max(live, 0.12 - r)) * s, px0, hue.leaf, up);
    o = over(o, petals(f, 6.0, 0.150, 0.30) * s, px0, hue.bloom, up);
    o = over(o, petals(f, 6.0, 0.095, 0.45) * s, px0, hue.stem, up * 0.5);
    o = over(o, (r - 0.036) * s, px0, hue.eye, up);
    o = over(o, petals(corner, 8.0, 0.135, 0.35) * s, px0, hue.small, up);
    o = over(o, (length(corner) - 0.045) * s, px0, hue.eye, up * 0.6);
    o.c = mix(o.c, mix(o0.c, (hue.stem + hue.leaf + hue.bloom) / 3.0, 0.13), far);
    return o;
}
// large open spirals: a dark arm with a pale core, buds where four meet
fn curls(o0: Orn, p: vec2f, size: f32, px0: f32, up: f32) -> Orn {
    var o = o0;
    let q = p / size;
    let cell = floor(q);
    var f = fract(q) - 0.5;
    let corner = abs(f) - 0.5;
    if (((i32(cell.x) + i32(cell.y)) & 1) == 1) { f.x = -f.x; }
    let r = length(f);
    let n = 2.0;
    let across = (fract(atan2(f.y, f.x) / TAU + r * n) - 0.5) / n;
    let wide = 0.020 + 0.050 * r;
    o = over(o, max(abs(across) - wide - 0.016, r - 0.49) * size, px0, COBALT * 0.9, up);
    o = over(o, max(abs(across) - wide * 0.45, r - 0.47) * size, px0, WHITE, up * 1.3);
    o = over(o, (r - 0.075) * size, px0, COBALT, up);
    o = over(o, petals(f, 5.0, 0.060, 0.35) * size, px0, YELLOW, up);
    o = over(o, petals(corner, 4.0, 0.150, 0.55) * size, px0, COBALT, up);
    o = over(o, petals(corner, 4.0, 0.105, 0.55) * size, px0, YELLOW, up * 1.3);
    return o;
}
// wide band with a waving vine; y runs from -1 to 1
fn vine(o0: Orn, p: vec2f, w: f32, px: f32, hue: Hues, up: f32) -> Orn {
    var o = o0;
    let l = w * 2.6;
    let x = p.x / l;
    let i = floor(x); let f = fract(x) - 0.5;
    let sgn = select(-1.0, 1.0, (i32(i) & 1) == 0);
    let wave = sgn * cos(f * 3.14159) * 0.42 * w;
    let slope = sqrt(1.0 + pow(sgn * sin(f * 3.14159) * 3.14159 * 0.42 * w / l, 2.0));
    o = over(o, abs(p.y - wave) / slope - 0.045 * w, px, hue.stem, up * 0.6);
    let c = vec2f(f * l, p.y + sgn * 0.20 * w);
    // a palmette in every bow, leaves on the stem
    o = over(o, petals(turn2(c, 1.5708), 7.0, 0.50 * w, 0.34), px, hue.bloom, up);
    o = over(o, petals(turn2(c, 1.5708), 7.0, 0.31 * w, 0.40), px, hue.eye, up * 0.5);
    o = over(o, length(c) - 0.13 * w, px, hue.small, up);
    for (var k = -1.0; k < 2.0; k = k + 2.0) {
        let q = turn2(vec2f(f * l - k * 0.33 * l, p.y - sgn * 0.50 * w), k * sgn * 0.5);
        o = over(o, almond(q, 0.40 * w, 0.13 * w), px, hue.leaf, up);
    }
    return o;
}
fn rims(o0: Orn, y: f32, w: f32, px: f32, a: vec3f, b: vec3f) -> Orn {
    var o = o0;
    o = over(o, 0.80 * w - abs(y), px, a, 0.004);
    o = over(o, 0.885 * w - abs(y), px, b, 0.007);
    return o;
}
// the word Allah on a grid of 9 by 5 squares, y downwards
fn kufic_at(c: vec2f) -> f32 {
    let x = i32(floor(c.x)); let y = i32(floor(c.y));
    if (x < 0 || x > 8 || y < 0 || y > 4) { return 0.0; }
    var rows = array<u32, 5>(0x150u, 0x150u, 0x157u, 0x155u, 0x17Fu);
    return f32((rows[y] >> u32(x)) & 1u);
}
fn kufic(c: vec2f, px: f32) -> f32 {
    var k = 0.0;
    for (var i = 0; i < 9; i = i + 1) {
        k += kufic_at(c + (vec2f(f32(i % 3), f32(i / 3)) - 1.0) * 0.34 * max(px, 0.05));
    }
    return k / 9.0;
}
// eight-pointed stars that touch, with crosses between; distance to the edge, below 0 in the star
fn star8(p: vec2f) -> f32 {
    let q = abs(fract(p + 0.5) - 0.5);
    let r = 0.35355;
    return min(max(q.x, q.y), (q.x + q.y) * 0.70711) - r;
}
fn star12(p: vec2f, r: f32) -> f32 {
    let k = TAU / 12.0;
    let a = atan2(p.y, p.x);
    let b = abs(a - k * round(a / k));
    let q = length(p) * vec2f(cos(b), sin(b));
    return dot(q - vec2f(r, 0.0), vec2f(cos(1.10), sin(1.10)));
}

// joints of glazed tiles, each laid a touch out of true
struct Laid { tone: f32, joint: f32, tilt: vec2f };
fn tiles(p: vec2f, w: vec2f, px: f32) -> Laid {
    let q = p / w;
    let c = floor(q);
    let f = (0.5 - abs(fract(q) - 0.5)) * w;
    let near = smoothstep(0.05, 0.012, px);
    let r = hash2(c, 5);
    var o: Laid;
    o.tone = 1.0 + (r - 0.5) * 0.20 * mix(0.5, 1.0, near);
    o.joint = (1.0 - smoothstep(0.0012, 0.0030 + px * 0.6, min(f.x, f.y))) * smoothstep(0.03, 0.006, px);
    o.tilt = (vec2f(hash2(c, 6), hash2(c, 7)) - 0.5) * 0.030 * near;
    return o;
}

fn glazed(kind: u32, uv: vec2f, aux: f32, px: f32) -> Orn {
    var o = Orn(COBALT, 0.0, 0.0);
    let day = Hues(TURQ * 1.3, PALE, WHITE, YELLOW, YELLOW);
    switch kind {
        case 1u, 0u: {                                         // stars and crosses
            let s = 0.62;
            let p = uv / s;
            let d = star8(p) * s;
            let mid = (fract(p + 0.5) - 0.5) * s;
            let cross_ = (fract(p) - 0.5) * s;
            o.c = select(TURQ, COBALT, d < 0.0);
            o = over(o, petals(mid, 8.0, 0.155, 0.40), px, PALE, 0.003);
            o = over(o, petals(mid, 8.0, 0.105, 0.45), px, WHITE, 0.005);
            o = over(o, length(mid) - 0.030, px, YELLOW, 0.007);
            o = over(o, petals(cross_, 4.0, 0.20, 0.62), px, COBALT, 0.003);
            o = over(o, petals(turn2(cross_, 0.7854), 4.0, 0.085, 0.5), px, YELLOW, 0.005);
            o = over(o, abs(d) - 0.021, px, WHITE, 0.009);
            o = over(o, abs(d) - 0.006, px, NAVY, 0.006);
        }
        case 2u: {                                             // fine turquoise scrolls under large ones in gold
                o = scroll(o, uv + 0.3, 0.38, px, Hues(PALE * 0.8, TURQ, PALE, YELLOW, TURQ * 1.2), 0.003);
                o = scroll(o, uv, 1.10, px, Hues(YELLOW, LEAFG * 3.0, YELLOW, COBALT, WHITE), 0.008);
                // from far away the blue holds
                o.c = mix(o.c, vec3f(0.045, 0.125, 0.235), 0.80 * smoothstep(0.05, 0.16, px));
            }
        case 13u: {
                o.c = TURQ;
                o = scroll(o, uv + 0.3, 0.44, px, Hues(TURQ * 0.5, COBALT * 1.4, PALE * 1.2, COBALT, COBALT), 0.003);
                o = scroll(o, uv, 1.55, px, Hues(COBALT, COBALT, WHITE, YELLOW, WHITE), 0.009);
            }
        case 3u: {                                             // outside of a dome, uv in gores
            let g = max(aux, 0.05); let q = px / g;
            o.c = TURQ * 0.92;
            o = scroll(o, uv + vec2f(0.25, 0.0), 0.25, q, Hues(COBALT * 1.2, TURQ * 0.45, COBALT, YELLOW, TURQ * 0.4), 0.0015);
            // large curling arms in cobalt with a pale line in them, yellow buds between
            o = curls(o, uv, 1.0, q, 0.006);
            o.h *= g;
        }
        case 4u: { o = vine(o, uv, aux, px, Hues(TURQ * 1.4, PALE, WHITE, YELLOW, RED), 0.007); o = rims(o, uv.y, aux, px, YELLOW, TURQ); }
        case 9u: { o = vine(o, uv, aux, px, Hues(WHITE, TURQ * 1.25, WHITE, RED, WHITE), 0.007); o = rims(o, uv.y, aux, px, WHITE, RED); }
        case 14u: {
            let s = aux * 2.0;
            let f = vec2f((fract(uv.x / s) - 0.5) * s, uv.y);
            o.c = NAVY;
            o = over(o, max(abs(f.x), abs(f.y)) - 0.30 * s * 0.9, px, select(YELLOW, WHITE, (i32(floor(uv.x / s)) & 1) == 0), 0.008);
            o = over(o, abs(f.x) + abs(f.y) - 0.20 * s, px, TURQ, 0.004);
            o = over(o, 0.86 * aux - abs(uv.y), px, TURQ, 0.006);
        }
        case 5u: {                                             // band of writing over a scroll
            o = scroll(o, uv, aux * 0.82, px, Hues(TURQ * 0.8, TURQ * 0.55, TURQ, COBALT, TURQ * 0.7), 0.002);
            let c = aux * 1.36 / 5.0;
            let x = uv.x / c; let word = 13.0;
            let q = vec2f((fract(x / word) - 0.5) * word + 4.5, uv.y / c + 2.5);
            let k = kufic(q, px / c);
            o.c = mix(o.c, WHITE * 1.08, k); o.h = mix(o.h, 0.010, k);
            // a rosette between two words
            let g = vec2f((fract(x / word + 0.5) - 0.5) * c * word, uv.y);
            o = over(o, petals(g, 8.0, c * 1.35, 0.3), px, YELLOW, 0.008);
            o = over(o, petals(g, 8.0, c * 0.7, 0.3), px, COBALT, 0.004);
            o = rims(o, uv.y, aux, px, YELLOW, WHITE);
        }
        case 6u: {                                             // muqarnas cell, aux = 1 on the rim
            o.c = mix(COBALT * 1.25, PALE, 0.20);
            // a flower on a stem in the hollow, leaves at both sides
            o = over(o, max(abs(uv.x) - 0.014, uv.y - 0.40), px, YELLOW, 0.002);
            for (var e = -1.0; e < 2.0; e = e + 2.0) {
                let q = turn2(vec2f(e * uv.x - 0.15, uv.y - 0.20), 0.9);
                o = over(o, almond(q, 0.17, 0.055), px, LEAFG * 2.4, 0.003);
                o = over(o, almond(turn2(vec2f(e * uv.x - 0.20, uv.y - 0.47), 1.15), 0.13, 0.042), px, PALE * 1.5, 0.003);
            }
            o = over(o, petals(uv - vec2f(0.0, 0.42), 8.0, 0.135, 0.35), px, WHITE, 0.004);
            o = over(o, petals(uv - vec2f(0.0, 0.42), 8.0, 0.075, 0.35), px, YELLOW, 0.005);
            o = over(o, 0.44 - aux, px, TURQ, 0.004);
            let e = fwidth(aux) + 1e-4;
            o.c = mix(o.c, WHITE, smoothstep(0.62 - e, 0.62 + e, aux) * smoothstep(0.76 + e, 0.76 - e, aux));
            o.c = mix(o.c, YELLOW, smoothstep(0.90 - e, 0.90 + e, aux));
            o.h = max(o.h, 0.006 * smoothstep(0.86, 0.94, aux));
        }
        case 7u: { o.c = TURQ * 1.05; }
        case 8u: {                                             // Iznik: blue leaves in ogees, red flowers on white
            let s = vec2f(0.56, 0.84);
            var q = uv / s;
            let row = floor(q.y * 2.0);
            o.c = vec3f(0.700, 0.705, 0.670);
            for (var k = 0; k < 2; k = k + 1) {
                // two sets of ogees, one set between the other
                let sh = vec2f(0.5, 0.5) * f32(k);
                let f = (fract(q + sh) - 0.5);
                let m = f * s;
                let half = 0.25 * (1.0 + cos(f.y * TAU)) * s.x;
                let d = abs(abs(m.x) - half) * 0.80;
                o = over(o, d - 0.021, px, COBALT, 0.005);
                o = over(o, d - 0.006, px, WHITE, 0.003);
                // carnation: a fan of cut petals over a cup
                let c = m - vec2f(0.0, 0.03);
                let a = atan2(c.x, c.y);
                let fan = max(length(c) - 0.135 * (0.88 + 0.12 * cos(a * 14.0)), abs(a) - 1.25);
                o = over(o, max(fan, -c.y * 0.8 - 0.01) , px, RED, 0.009);
                o = over(o, max(length(c) - 0.075 * (0.85 + 0.15 * cos(a * 9.0)), -c.y), px, WHITE, 0.006);
                o = over(o, max(length(c) - 0.045, -c.y), px, RED, 0.009);
                o = over(o, almond(vec2f(c.y + 0.028, c.x), 0.050, 0.026), px, LEAFG, 0.008);
                o = over(o, max(abs(c.x) - 0.005, max(c.y, -c.y - 0.20)), px, LEAFG, 0.006);
                for (var e = -1.0; e < 2.0; e = e + 2.0) {
                    // tulips and leaves at both sides of the stem
                    let t = turn2(c - vec2f(e * 0.052, -0.105), -e * 0.55);
                    o = over(o, almond(vec2f(t.y, t.x), 0.062, 0.019), px, COBALT, 0.007);
                    o = over(o, almond(vec2f(t.y - 0.012, t.x), 0.040, 0.007), px, TURQ, 0.008);
                }
            }
        }
        case 10u: {                                            // inside of a dome, uv in gores
            let g = max(aux, 0.05); let q = px / g;
            // rings of fine scrolls that shrink towards the crown, on a blue that turns to gold there
            let up = smoothstep(4.5, 10.5, uv.y);
            o.c = COBALT * 1.15;
            o = scroll(o, uv + 0.125, 0.25, q, Hues(TURQ * 1.1, PALE, TURQ * 1.3, COBALT, PALE), 0.001);
            o = scroll(o, uv, 0.5, q, Hues(WHITE, mix(PALE * 1.6, YELLOW, up), WHITE, YELLOW, YELLOW), 0.004);
            // pointed fields, only their outline
            for (var k = 0; k < 2; k = k + 1) {
                let f = fract(uv * vec2f(1.0, 0.5) + 0.5 * f32(k)) - 0.5;
                let d = almond(vec2f(f.y * 2.0, f.x), 0.92, 0.42);
                o = over(o, abs(d) - 0.014, q, mix(TURQ * 1.5, YELLOW, max(up, 0.35)), 0.005);
            }
            o.c = mix(o.c, o.c * 0.55 + YELLOW * 0.42, up * 0.8);
            // the small sun in the crown, its rays let the scrolls through
            let row = floor(uv.y * 2.0);
            let m = vec2f(fract(uv.x + 0.5 * f32(i32(row) & 1)) - 0.5, (fract(uv.y * 2.0) - 0.5) * 0.5);
            let grow = 0.30 * smoothstep(6.5, 12.0, uv.y);
            o = over(o, select(1.0, almond(vec2f(m.y * 2.0, m.x), 0.5, 0.02 + grow), grow > 0.0), q, YELLOW * 1.05, 0.005);
            o = over(o, select(1.0, almond(vec2f(m.y * 2.0, m.x), 0.3, 0.01 + grow * 0.4), grow > 0.0), q, COBALT, 0.003);
            o = over(o, abs(uv.y - 12.2) - 0.10, q, WHITE, 0.004);
            o = over(o, 12.6 - uv.y, q, YELLOW * 1.05, 0.004);
            o = over(o, 15.0 - uv.y, q, NAVY, 0.004);
            // shields in the lowest ring
            let f = vec2f(fract(uv.x * 0.5) - 0.5, uv.y - 0.95) * vec2f(2.0, 1.0);
            let d = petals(f, 4.0, 0.52, 0.22);
            o = over(o, d, q, NAVY, 0.003);
            var in_ = scroll(Orn(BUFF * 1.25, 0.0, 0.0), f + 0.125, 0.25, q, Hues(NAVY, COBALT, WHITE, NAVY, TURQ), 0.004);
            let kk = cover(d + 0.05, q);
            o.c = mix(o.c, in_.c, kk); o.h = mix(o.h, in_.h, kk);
            o = over(o, abs(d) - 0.018, q, WHITE, 0.005);
            o.h *= g;
        }
        case 16u: {                                            // glazed bricks in zigzags round a shaft
            let b = vec2f(0.125, 0.062);
            let c = floor(uv / b);
            let x = abs(c.x - 12.0 * floor(c.x / 12.0) - 6.0);
            let t = c.y + 2.0 * x; let m = t - 12.0 * floor(t / 12.0);
            o.c = mix(TURQ, PALE, 0.15);
            if (m < 1.0) { o.c = WHITE * 0.75; } else if (m > 5.5 && m < 7.5) { o.c = COBALT * 1.5; }
            o.c *= 0.86 + 0.28 * hash2(c, 3);
            let f = (0.5 - abs(fract(uv / b) - 0.5)) * b;
            let j = 1.0 - smoothstep(0.003, 0.006 + px, min(f.x, f.y));
            o.c = mix(o.c, BUFF * 0.8, j * smoothstep(0.020, 0.004, px));
            o.h = -0.005 * j;
        }
        case 11u: {                                            // buff brick with glazed bricks in lozenges
            let b = vec2f(0.20, 0.10);
            let c = floor(uv / b);
            let n = 10.0;
            let u = abs(((c.x + c.y) - n * floor((c.x + c.y) / n)) - 0.5 * n);
            let v = abs(((c.x - c.y) - n * floor((c.x - c.y) / n)) - 0.5 * n);
            o.c = BUFF * (0.80 + 0.4 * hash2(c, 3));
            let m = max(u, v); let k = min(u, v);
            if (m > 4.5) { o.c = COBALT * 1.3; } else if (m > 3.5) { o.c = TURQ; }
            if (m < 1.5) { o.c = TURQ; }
            if (m < 0.5) { o.c = WHITE; }
            let f = (0.5 - abs(fract(uv / b) - 0.5)) * b;
            let j = 1.0 - smoothstep(0.004, 0.007 + px, min(f.x, f.y));
            o.c = mix(o.c, BUFF * 0.75, j * smoothstep(0.08, 0.02, px));
            o.h = -0.006 * j;
        }
        case 12u: {                                            // stars of twelve points on turquoise
            let s = 0.94;
            let f = (fract(uv / s) - 0.5) * s; let c = (fract(uv / s + 0.5) - 0.5) * s;
            o.c = COBALT * 1.5;
            o = over(o, petals((fract(uv / s * 4.0) - 0.5) * s * 0.25, 4.0, 0.06, 0.5), px, PALE, 0.002);
            let d = star12(f, 0.47 * s); let e = star12(turn2(c, 0.2618), 0.21 * s);
            o = over(o, d, px, NAVY * 1.5, 0.002);
            o = over(o, e, px, TURQ, 0.002);
            o = over(o, abs(d) - 0.011, px, WHITE, 0.009);
            o = over(o, abs(e) - 0.009, px, YELLOW, 0.009);
            o = over(o, star12(f, 0.27 * s), px, TURQ, 0.004);
            o = over(o, abs(star12(f, 0.27 * s)) - 0.013, px, WHITE, 0.009);
            o = over(o, petals(f, 6.0, 0.085, 0.4), px, YELLOW, 0.007);
        }
        case 15u: {                                            // round panel, uv in radii
            let q = px / max(aux, 0.05);
            let r = length(uv);
            o.c = NAVY;
            o = scroll(o, uv, 0.30, q, Hues(GOLD * 0.30, GOLD * 0.16, GOLD * 0.35, NAVY, GOLD * 0.22), 0.002);
            let c = 1.18 / 9.0;
            let k = kufic(vec2f(uv.x, -uv.y) / c + vec2f(4.5, 2.5), q / c);
            o.c = mix(o.c, GOLD, k); o.h = mix(o.h, 0.012, k); o.gold = k;
            o = gilded(o, abs(r - 0.90) - 0.018, q, 0.010);
            o = gilded(o, abs(r - 0.965) - 0.010, q, 0.010);
        }
        default: { o.c = TURQ; }
    }
    return o;
}

// painted hem at the foot of a dome: tulips in turn under a red line
fn hem(o0: Orn, uv: vec2f, q: f32) -> Orn {
    let f = vec2f(fract(uv.x * 2.0) - 0.5, uv.y * 2.0 - 0.75);
    var o = over(o0, almond(vec2f(f.y, f.x), 0.46, 0.20) * 0.5, q, COBALT * 1.3, 0.003);
    o = over(o, almond(vec2f(f.y + 0.06, f.x), 0.28, 0.09) * 0.5, q, RED, 0.005);
    o = over(o, abs(uv.y - 0.08) - 0.035, q, RED * 0.8, 0.004);
    return o;
}
// round panel in the crown of a dome with a fringe; `d` is the way up past its edge, in gores
fn rose(o0: Orn, uv: vec2f, d: f32, q: f32) -> Orn {
    var o = o0;
    let ray = abs(fract(uv.x) - 0.5) * 2.0;
    let half = abs(fract(uv.x + 0.5) - 0.5) * 2.0;
    o = over(o, -(d + 1.30 * pow(1.0 - ray, 1.6) + 0.12), q, NAVY * 1.8, 0.003);
    o = over(o, -(d + 0.75 * pow(1.0 - half, 1.6) + 0.12), q, RED * 0.75, 0.004);
    o = gilded(o, -d, q, 0.006);
    let deep = vec3f(0.010, 0.040, 0.034);
    o = over(o, -(d - 0.14), q, deep, 0.004);
    if (d > 0.14) {
        var in_ = scroll(o, uv, 0.5, q, Hues(GOLD * 0.75, GOLD * 0.6, GOLD * 0.8, RED, GOLD * 0.6), 0.004);
        // pairs of gilt strokes that run to the middle
        in_ = gilded(in_, max(abs(fract(uv.x) - 0.5) - 0.10, abs(d - 2.1) - 0.85), q, 0.007);
        in_ = over(in_, max(abs(fract(uv.x) - 0.5) - 0.045, abs(d - 2.1) - 0.80), q, deep, 0.004);
        in_ = gilded(in_, abs(d - 3.25) - 0.10, q, 0.007);
        in_ = over(in_, 5.4 - d, q, GOLD * 0.8, 0.005);
        o.c = in_.c; o.h = in_.h; o.gold = in_.gold;
    }
    return o;
}

fn painted(kind: u32, uv: vec2f, aux: f32, px: f32) -> Orn {
    let lime = vec3f(0.700, 0.665, 0.590);
    var o = Orn(lime, 0.0, 0.0);
    let hue = Hues(COBALT * 1.2, RED * 0.85, RED * 0.9, GOLD * 0.75, COBALT * 1.2);
    switch kind {
        case 1u: {                                             // dense scrolls in brown and blue on the pendentives
            o.c = vec3f(0.560, 0.440, 0.340);
            let brown = vec3f(0.170, 0.050, 0.032);
            o = scroll(o, uv + 0.2, 0.30, px, Hues(brown * 1.8, NAVY * 2.0, brown * 1.8, WHITE, brown), 0.002);
            o = scroll(o, uv, 0.90, px, Hues(NAVY * 1.6, brown, brown, GOLD * 0.7, NAVY * 1.6), 0.005);
        }
        case 7u: {                                             // lime wash with single stencilled roses
            let s = 2.7;
            let f = (fract(uv / s + 0.5) - 0.5) * s;
            let d = petals(f, 8.0, 0.42, 0.20);
            o = over(o, abs(d - 0.10) - 0.012, px, RED * 0.8, 0.002);
            o = over(o, petals(fract(uv / s) * s - 0.5 * s, 6.0, 0.13, 0.4), px, RED * 0.8, 0.003);
            o = over(o, d, px, mix(COBALT, PALE, 0.25), 0.003);
            var in_ = scroll(o, f, 0.22, px, Hues(GOLD * 0.7, WHITE, WHITE, RED, GOLD), 0.004);
            let k = cover(d + 0.04, px);
            o.c = mix(o.c, in_.c, k); o.h = mix(o.h, in_.h, k);
        }
        case 2u: {                                             // small domes, uv in gores: a hem of tulips and a rose
            let q = px / max(aux, 0.05);
            o = hem(o, uv, q);
            o = rose(o, uv, uv.y - 4.4, q);
            o.h *= max(aux, 0.05);
        }
        case 5u: {                                             // the great dome, 32 gores: buff with scattered palmettes
            let g = max(aux, 0.05); let q = px / g;
            let r = g * 32.0 / TAU;
            if (r < 11.7) {
                o.c = vec3f(0.520, 0.360, 0.235);
                o = scroll(o, uv, 0.5, q, Hues(vec3f(0.42, 0.23, 0.13), vec3f(0.60, 0.46, 0.32), vec3f(0.36, 0.17, 0.10), GOLD * 0.8, vec3f(0.44, 0.24, 0.14)), 0.002);
                let c = uv * 0.5; let row = floor(c.y);
                let f = vec2f(fract(c.x + 0.5 * f32(i32(row) & 1)) - 0.5, c.y - row - 0.5) * 2.0;
                let odd = (i32(row) & 1) == 1;
                o = over(o, almond(vec2f(f.y, f.x), 0.62, 0.23), q, select(NAVY * 2.2, RED * 0.55, odd), 0.004);
                o = over(o, almond(vec2f(f.y, f.x), 0.46, 0.12), q, GOLD * 0.8, 0.006);
                o = over(o, petals(f, 6.0, 0.13, 0.4), q, select(RED * 0.7, NAVY * 2.0, odd), 0.007);
                for (var e = -1.0; e < 2.0; e = e + 2.0) {
                    o = over(o, almond(turn2(vec2f(e * f.x - 0.30, f.y + 0.20), 0.7), 0.24, 0.085), q, PALE * 0.55, 0.004);
                }
            }
            o = over(o, abs(r - 11.75) - 0.07, px, RED * 0.7, 0.006);
            o = over(o, abs(r - 11.50) - 0.10, px, NAVY * 1.6, 0.005);
            o = rose(o, uv, uv.y - 8.0, q);
        }
        case 6u: {                                             // half domes, 32 gores: lime wash and half a rose
            let q = px / max(aux, 0.05);
            o = hem(o, uv, q);
            o = rose(o, uv, uv.y - 7.2, q);
            o.h *= max(aux, 0.05);
        }
        case 3u: {
            o.c = COBALT * 1.35;
            o = vine(o, uv, max(aux, 0.03), px, Hues(GOLD * 0.8, WHITE, RED, GOLD, WHITE), 0.004);
            o = gilded(o, 0.84 * aux - abs(uv.y), px, 0.005);
        }
        case 4u: {
            o.c = mix(COBALT * 1.4, lime, smoothstep(0.30, 0.62, aux));
            let e = fwidth(aux) + 1e-4;
            let k = smoothstep(0.86 - e, 0.86 + e, aux);
            o.c = mix(o.c, GOLD, k); o.gold = k;
        }
        default: {}
    }
    return o;
}

// squared stone in courses; `p` runs along the wall and up
fn ashlar(o0: Look, c0: vec3f, p: vec2f, w: vec3f, n0: vec3f, px: f32, inside: bool) -> Look {
    var o = o0;
    let flat = abs(n0.y);
    let ch = 0.46; let cw = 1.02;
    let row = floor(p.y / ch);
    let q = vec2f(p.x / cw + 0.37 * row + 0.3 * hash2(vec2f(row, 1.0), 2), p.y / ch);
    let c = floor(q);
    let f = (0.5 - abs(fract(q) - 0.5)) * vec2f(cw, ch);
    let near = smoothstep(0.10, 0.02, px) * step(flat, 0.7);
    let r = hash2(c, 9); let r2 = hash2(c, 10);
    let j = 1.0 - smoothstep(0.003, 0.009 + px * 0.7, min(f.x, f.y));
    let calm = select(1.0, 0.45, inside);
    var k = c0 * mix(1.0, 0.84 + 0.30 * r, calm * mix(0.45, 1.0, near) * step(flat, 0.7));
    k = mix(k, k * vec3f(1.05, 0.98, 0.89), r2 * 0.6 * calm);
    k *= 0.82 + 0.34 * fbm3(w * 1.7 + r * 5.0);
    if (!inside) {
        let run = vnoise(vec3f(w.x * 2.3, w.y * 0.15, w.z * 2.3)) * 0.6 + 0.4 * vnoise(vec3f(w.x * 6.0, w.y * 0.3, w.z * 6.0));
        k *= 1.0 - 0.17 * smoothstep(0.45, 0.85, run) * (1.0 - flat);
        k = mix(k, vec3f(0.14, 0.13, 0.115), smoothstep(0.1, -0.7, n0.y) * 0.40);
        k = mix(k, vec3f(0.22, 0.21, 0.165), smoothstep(0.7, 1.0, n0.y) * 0.5);
    }
    k *= 1.0 - select(0.45, 0.22, inside) * j * near;
    o.albedo = k; o.rough = select(0.86, 0.6, inside);
    // worn edges, chisel marks and a hollow joint
    let edge = smoothstep(0.0, 0.028, min(f.x, f.y));
    o.h = near * (0.007 * edge + 0.004 * (r - 0.5) + 0.0025 * vnoise(vec3f(p * vec2f(26.0, 9.0), r * 9.0)) * smoothstep(0.02, 0.004, px));
    o.n = bump(w, n0, 7.0, select(0.10, 0.03, inside) * smoothstep(0.08, 0.01, px));
    return o;
}

fn marble(o0: Look, a: f32, seed: u32, uv: vec2f, aux: f32, w: vec3f, n0: vec3f, px: f32, inside: bool) -> Look {
    var o = o0;
    let r = h1(seed);
    // grey bands of the stone of the Marmara island
    let q = w + 0.50 * vec3f(fbm3(w * 1.3 + r * 9.0), fbm3(w * 1.3 + 5.0 + r * 9.0), fbm3(w * 1.3 + 9.0));
    let dir = normalize(vec3f(h1(seed + 1u) - 0.5, 0.9, h1(seed + 2u) - 0.5));
    let wave = dot(q, dir) * 7.0 + r * 20.0;
    let vein = pow(abs(vnoise(vec3f(wave, q.x * 0.5, q.z * 0.5)) - 0.5) * 2.0, 1.5);
    let fine = fbm3(w * 2.4 + r * 11.0);
    var c = mix(vec3f(0.50, 0.50, 0.485), vec3f(0.665, 0.645, 0.595), smoothstep(0.0, 0.42, vein)) * (0.88 + 0.20 * fine) * (0.93 + 0.14 * r);
    o.rough = 0.30;
    if (a > 4.5 && a < 5.5) {
        let sp = fbm3(w * 7.0 + r * 30.0);
        c = mix(vec3f(0.275, 0.060, 0.040), vec3f(0.43, 0.150, 0.095), sp);
        c = mix(c, vec3f(0.56, 0.44, 0.36), smoothstep(0.62, 0.70, vnoise(w * 15.0 + r * 30.0)) * 0.6);
    }
    if (a > 1.5 && a < 2.5) {                                  // honey-coloured alabaster
        c = mix(vec3f(0.290, 0.185, 0.108), vec3f(0.460, 0.350, 0.240), smoothstep(0.0, 0.7, vein) * 0.6 + 0.4 * fine);
        c = mix(c, vec3f(0.60, 0.51, 0.40), smoothstep(0.62, 0.85, fbm3(q * 0.9 + r * 4.0)) * 0.6);
    }
    if (a > 2.5 && a < 3.5) { c = mix(vec3f(0.400, 0.270, 0.225), vec3f(0.500, 0.390, 0.335), fbm3(w * 6.0 + r * 30.0)); }
    if (a > 5.5) {
        // carved band: palmettes under arches, cut deep
        let wd = max(aux, 0.02);
        let s = wd * 1.55;
        let i = floor(uv.x / s);
        let f = vec2f((fract(uv.x / s) - 0.5) * s, select(uv.y, -uv.y, (i32(i) & 1) == 0));
        var k = Orn(vec3f(0.0), 0.0, 0.0);
        let one = vec3f(1.0);
        let d = max(abs(f.x) - 0.5 * s * sqrt(clamp((0.80 * wd - f.y) / (1.6 * wd), 0.0, 1.0)), abs(f.y) - 0.80 * wd);
        k = over(k, abs(d) - 0.045 * wd, px, one, 0.030 * min(wd * 5.0, 1.0));
        let g = f + vec2f(0.0, 0.42 * wd);
        for (var e = -2.0; e < 2.5; e = e + 1.0) {
            let t = turn2(g, e * 0.52);
            k = over(k, almond(vec2f(t.y - 0.48 * wd * (1.0 - 0.10 * abs(e)), t.x), 0.44 * wd * (1.0 - 0.12 * abs(e)), 0.115 * wd), px, one, 0.026 * min(wd * 5.0, 1.0));
        }
        k = over(k, 0.86 * wd - abs(uv.y), px, one, 0.030 * min(wd * 5.0, 1.0));
        c *= mix(0.42, 1.0, k.c.x);
        o.h = k.h; o.rough = 0.45;
    }
    if (!inside && a < 5.5) {
        let run = vnoise(vec3f(w.x * 4.0, w.y * 0.35, w.z * 4.0));
        c *= 1.0 - 0.25 * smoothstep(0.55, 0.82, run) * (1.0 - abs(n0.y));
        c = mix(c, vec3f(0.16, 0.15, 0.13), smoothstep(0.1, -0.7, n0.y) * 0.25);
        o.rough = 0.55;
    }
    o.albedo = c * select(0.86, 1.0, inside);
    return o;
}

// round panes in a web of plaster
fn panes(uv: vec2f, s: f32) -> vec3f {
    let k = vec2f(1.0, 1.7320508);
    let q = uv / s;
    let a = (fract(q / k + 0.5) - 0.5) * k; let b = (fract(q / k) - 0.5) * k;
    if (dot(a, a) < dot(b, b)) { return vec3f(length(a), floor(q / k + 0.5)); }
    return vec3f(length(b), floor(q / k) + 77.0);
}

fn look(s: ScatterSurface, n0: vec3f, v: vec3f, dist: f32, px: f32, uvpx: f32, same: bool, inside: bool) -> Look {
    let w = s.world_pos;
    let r = h1(s.seed); let r2 = h1(s.seed + 3u);
    let near = smoothstep(30.0, 6.0, dist);
    let kind = u32(s.a + 0.5);
    // along a wall and up; the measure of the piece where it has one in metres
    var wall = vec2f(dot(w, normalize(vec3f(n0.z, 0.0, -n0.x) + vec3f(1e-4, 0.0, 0.0))), w.y);
    if (same) { wall = s.uv; }
    var o = Look(vec3f(0.4), 0.8, 0.04, 0.0, 1.0, n0, vec3f(0.0), 0.0, 0.0);
    switch s.material {
        case 7u: { o.albedo = vec3f(0.035, 0.034, 0.033); o.rough = 0.5; o.metal = 0.3; }
        case 8u: {                                             // lead: sheets, white bloom, dark runs
            var c = mix(vec3f(0.120, 0.135, 0.150), vec3f(0.215, 0.235, 0.255), fbm3(w * 0.8));
            c *= 0.80 + 0.4 * fbm3(w * vec3f(4.0, 1.2, 4.0) + r * 9.0);
            c = mix(c, vec3f(0.31, 0.33, 0.34), smoothstep(0.50, 0.8, fbm3(w * vec3f(2.0, 0.5, 2.0) + 7.0)) * 0.5);
            o.albedo = c; o.rough = 0.48; o.f0 = 0.09;
            o.n = bump(w, n0, 2.1, 0.10 * smoothstep(0.20, 0.03, px));
        }
        case 9u: { o.albedo = vec3f(0.50, 0.32, 0.13) * (0.7 + 0.5 * fbm3(w * 9.0)); o.rough = 0.32; o.metal = 1.0; }
        case 42u: { o.albedo = GOLD * vec3f(1.05, 1.02, 0.95); o.rough = 0.26; o.metal = 1.0; o.n = bump(w, n0, 24.0, 0.05 * near); }
        case 11u: {
            let q = marble(o, 0.0, s.seed, s.uv, 0.0, w, n0, px, inside);
            o = q;
            o.albedo = q.albedo * mix(vec3f(0.62, 0.60, 0.55), vec3f(0.86, 0.83, 0.76), r) * (0.80 + 0.3 * fbm3(w * 1.3));
            o.rough = 0.42 + 0.2 * r2;
            o.n = bump(w, n0, 3.0, 0.05 * near);
        }
        case 13u: { o.albedo = vec3f(0.030, 0.022, 0.016); o.rough = 0.6; }
        case 17u: {                                            // leaves
            var c = mix(vec3f(0.050, 0.088, 0.018), vec3f(0.115, 0.150, 0.034), r);
            if (s.a > 0.5) { c = mix(vec3f(0.022, 0.050, 0.016), vec3f(0.050, 0.082, 0.024), r); }
            if (s.a > 1.5) { c = mix(vec3f(0.055, 0.092, 0.020), vec3f(0.085, 0.125, 0.032), r); }
            c *= 0.65 + 0.7 * vnoise(s.local_pos * 9.0 + r * 40.0);
            o.albedo = c * (0.55 + 0.45 * smoothstep(0.5, 1.0, s.aux)); o.rough = 0.5; o.f0 = 0.03;
            o.occ = 0.35 + 0.65 * smoothstep(0.45, 1.0, s.aux);
        }
        case 18u: {
            o.albedo = mix(vec3f(0.070, 0.110, 0.026), vec3f(0.150, 0.170, 0.055), fbm3(w * 0.5 + 3.0)) * (0.60 + 0.65 * s.aux) * (0.8 + 0.4 * r);
            o.rough = 0.6; o.occ = 0.6 + 0.4 * s.aux;
        }
        case 30u: {                                            // land; TerrainForge paints it
            let fine = mix(1.0, 0.62 + 0.76 * vnoise(w * vec3f(27.0, 3.0, 27.0)), smoothstep(70.0, 10.0, dist));
            o.albedo = vec3f(s.uv, s.aux) * (0.62 + 0.70 * fbm3(w * 1.9)) * fine; o.rough = 0.95;
            o.n = bump(w, n0, 3.0, 0.28 * smoothstep(120.0, 10.0, dist));
        }
        case 46u: {                                            // sea
            let k0 = 1.0 / (1.0 + dist * 0.004); let e = 0.4;
            let q = w * vec3f(0.16, 0.0, 0.42);
            let h0 = fbm3(q); let hx = fbm3(q + vec3f(e, 0.0, 0.0)); let hz = fbm3(q + vec3f(0.0, 0.0, e));
            o.n = normalize(vec3f(-(hx - h0) / e * 0.10 * k0, 1.0, -(hz - h0) / e * 0.16 * k0));
            o.albedo = vec3f(0.014, 0.050, 0.062); o.rough = 0.12;
        }
        case 22u: {
            let e = 0.08; let k0 = 1.0 / (1.0 + dist * 0.05);
            let q = w * vec3f(1.0, 0.0, 1.0);
            let h0 = fbm3(q); let hx = fbm3(q + vec3f(e, 0.0, 0.0)); let hz = fbm3(q + vec3f(0.0, 0.0, e));
            o.n = normalize(vec3f(-(hx - h0) / e * 0.012 * k0, 1.0, -(hz - h0) / e * 0.012 * k0));
            o.albedo = vec3f(0.018, 0.050, 0.055); o.rough = 0.04; o.mirror = 1.0;
        }
        case 20u: {
            let c = select(vec3f(0.425, 0.413, 0.380), vec3f(0.610, 0.590, 0.535), s.a > 0.5);
            o = ashlar(o, c, wall, w, n0, px, inside);
        }
        case 26u: {
            o.albedo = mix(vec3f(0.075, 0.060, 0.045), vec3f(0.19, 0.16, 0.125), fbm3(w * vec3f(9.0, 2.0, 9.0))); o.rough = 0.9;
            o.n = bump(w, n0, 12.0, 0.4);
        }
        case 45u: {                                            // buff brick
            let b = vec2f(0.235, 0.075);
            let row = floor(wall.y / b.y);
            let q = vec2f(wall.x / b.x + 0.5 * row, wall.y / b.y);
            let c = floor(q); let f = (0.5 - abs(fract(q) - 0.5)) * b;
            let nr = smoothstep(0.05, 0.01, px);
            let j = (1.0 - smoothstep(0.004, 0.008 + px * 0.7, min(f.x, f.y))) * nr;
            var k = BUFF * mix(1.0, 0.72 + 0.56 * hash2(c, 3), mix(0.3, 1.0, nr)) * (0.76 + 0.45 * fbm3(w * 1.1));
            k = mix(k, vec3f(0.40, 0.34, 0.26), j * 0.7);
            if (s.a > 1.5) { k *= mix(vec3f(0.62, 0.60, 0.58), vec3f(1.05, 1.02, 0.96), fract(s.a)); }
            o.albedo = k; o.rough = 0.92; o.h = nr * (-0.008 * j + 0.004 * hash2(c, 4));
            o.n = bump(w, n0, 9.0, 0.16 * nr);
        }
        case 32u: {
            let g = fbm3(w * vec3f(14.0, 1.2, 14.0));
            o.albedo = mix(vec3f(0.065, 0.032, 0.017), vec3f(0.155, 0.080, 0.040), g) * (0.85 + 0.3 * r); o.rough = 0.45;
        }
        case 33u: { o = marble(o, s.a, s.seed, s.uv, s.aux, w, n0, px, inside); }
        case 40u: {                                            // granite 1, porphyry 2, green 3, white 4
            let g = vnoise(w * 48.0) * smoothstep(0.03, 0.004, px) + 0.5 * (1.0 - smoothstep(0.03, 0.004, px));
            var c = mix(vec3f(0.24, 0.235, 0.23), vec3f(0.44, 0.43, 0.41), g);
            if (kind == 2u) { c = mix(vec3f(0.105, 0.034, 0.038), vec3f(0.180, 0.070, 0.068), fbm3(w * 5.0)); c = mix(c, vec3f(0.36, 0.26, 0.24), smoothstep(0.70, 0.80, g) * 0.7); }
            if (kind == 3u) { c = mix(vec3f(0.028, 0.080, 0.052), vec3f(0.095, 0.180, 0.130), fbm3(w * 4.0)); c = mix(c, vec3f(0.34, 0.42, 0.35), smoothstep(0.66, 0.72, vnoise(w * 9.0)) * 0.5); }
            if (kind == 4u) { o = marble(o, 0.0, s.seed, s.uv, 0.0, w, n0, px, true); c = o.albedo; }
            o.albedo = c * (0.88 + 0.24 * fbm3(w * 1.6)); o.rough = 0.22; o.f0 = 0.045;
        }
        case 35u: {
            let k = painted(kind, s.uv, s.aux, uvpx * select(1.0, max(s.aux, 0.05), kind == 2u || kind == 5u || kind == 6u));
            o.albedo = k.c * (0.90 + 0.18 * fbm3(w * 1.1)); o.rough = mix(0.82, 0.30, k.gold); o.metal = k.gold; o.h = k.h;
            o.n = bump(w, n0, 3.0, 0.035 * near);
        }
        case 41u: {
            let gores = kind == 3u || kind == 10u || kind == 15u;
            let m = uvpx * select(1.0, max(s.aux, 0.05), gores);
            var k = glazed(kind, s.uv, s.aux, m);
            var t = Laid(1.0, 0.0, vec2f(0.0));
            if (kind != 11u && kind != 16u && kind != 6u && kind != 15u && kind != 7u) {
                var p = s.uv; var tw = vec2f(0.235);
                if (kind == 3u || kind == 10u) { p = s.uv * max(s.aux, 0.05); }
                if (kind == 4u || kind == 5u || kind == 9u || kind == 14u) { p.y += s.aux; tw = vec2f(2.0 * s.aux / max(round(2.0 * s.aux / 0.235), 1.0)); }
                t = tiles(p, tw, m);
            }
            o.albedo = mix(k.c * t.tone, vec3f(0.36, 0.32, 0.26), t.joint * 0.75) * (0.93 + 0.12 * vnoise(w * 3.0));
            o.rough = mix(select(0.20, 0.42, kind == 11u || kind == 16u), 0.8, t.joint); o.f0 = 0.04;
            o.metal = k.gold;
            if (k.gold > 0.0) { o.rough = mix(o.rough, 0.28, k.gold); }
            o.h = k.h - 0.0015 * t.joint;
            let a = normalize(cross(n0, vec3f(0.31, 0.91, 0.27))); let b = cross(n0, a);
            o.n = normalize(bump(w, n0, 11.0, 0.012 * smoothstep(0.03, 0.004, px)) + a * t.tilt.x + b * t.tilt.y);
        }
        case 43u: {                                            // glass, seen from the side it faces
            let light = 2.7 * vec3f(0.90, 1.0, 1.12) * (0.75 + 0.25 * smoothstep(-0.6, 0.6, -v.y));
            if (kind == 9u) { o.glow = vec3f(5.6, 3.3, 1.35); o.albedo = vec3f(0.5); o.rough = 0.1; }
            else if (kind == 5u) {
                let q = panes(s.uv, 0.30);
                let hole = cover(q.x * 0.30 - 0.095, uvpx);
                o.albedo = mix(vec3f(0.44, 0.41, 0.35), vec3f(0.012, 0.016, 0.022), hole); o.rough = mix(0.8, 0.12, hole);
                o.h = -0.035 * smoothstep(0.110, 0.080, q.x * 0.30);
            } else if (kind == 3u) {                           // glazed lattice against the light
                let q = panes(s.uv, 0.26);
                let d = q.x * 0.26 - 0.085;
                let hole = cover(d, uvpx);
                o.albedo = mix(select(COBALT, TURQ, (i32(q.y) & 1) == 0), vec3f(0.02), hole); o.rough = 0.2;
                o.glow = select(vec3f(0.02), light * vec3f(1.0, 0.93, 0.78), inside) * hole;
                o.h = -0.03 * smoothstep(0.015, -0.010, d);
            } else if (kind == 6u || kind == 2u) {
                o.albedo = vec3f(0.012, 0.016, 0.020); o.rough = 0.08;
                if (kind == 2u && inside) { o.glow = light * 0.16; }
            } else {
                let sz = 0.205;
                let q = panes(s.uv, sz);
                let d = q.x * sz - 0.088;
                let hole = cover(d, uvpx);
                var c = vec3f(0.92, 0.97, 0.90);
                if (kind == 1u) {
                    // deep blue with lozenges of turquoise and clear panes, a little amber
                    let col = i32(abs(round(q.y))); let row = i32(abs(round(q.z)));
                    let e = (col + row) % 4;
                    if (e == 0) { c = vec3f(0.03, 0.42, 0.55); } else if (e == 2) { c = vec3f(0.55, 0.85, 0.95); }
                    else if (q.z > 40.0 && (col % 4) == 0) { c = vec3f(0.90, 0.40, 0.05); } else { c = vec3f(0.030, 0.10, 0.72); }
                }
                // bottle glass is thick in the middle
                c *= 0.75 + 0.35 * smoothstep(0.0, 0.05, abs(q.x * sz - 0.03));
                o.albedo = mix(vec3f(0.62, 0.58, 0.50), vec3f(0.03), hole); o.rough = mix(0.85, 0.1, hole);
                o.glow = c * light * select(1.0, 0.42, kind == 1u) * hole + vec3f(0.20, 0.19, 0.17) * (1.0 - hole);
                o.h = -0.020 * smoothstep(0.012, -0.006, d);
            }
        }
        case 44u: {                                            // carpet: one row of places for prayer
            let y = s.uv.y; let l = 0.62;
            let x = (fract(s.uv.x / l) - 0.5) * l;
            var c = Orn(vec3f(0.340, 0.034, 0.026), 0.0, 0.0);
            c = scroll(c, s.uv, 0.155, uvpx, Hues(vec3f(0.25, 0.022, 0.018), vec3f(0.42, 0.065, 0.040), vec3f(0.42, 0.065, 0.040), vec3f(0.52, 0.28, 0.07), vec3f(0.24, 0.022, 0.018)), 0.0015);
            let up = clamp((y - 0.80) / 0.36, 0.0, 1.0);
            let half = 0.235 * sqrt(1.0 - up * up);
            let d = max(abs(x) - select(0.235, half, y > 0.80), max(0.12 - y, y - 1.16));
            c = over(c, abs(d) - 0.012, uvpx, vec3f(0.55, 0.32, 0.09), 0.003);
            c = over(c, abs(d - 0.030) - 0.006, uvpx, vec3f(0.030, 0.035, 0.11), 0.003);
            // a hanging lamp in every niche
            c = over(c, almond(vec2f(y - 0.80, x), 0.10, 0.045), uvpx, vec3f(0.55, 0.32, 0.09), 0.003);
            c = over(c, max(abs(x) - 0.004, abs(y - 1.0) - 0.11), uvpx, vec3f(0.55, 0.32, 0.09), 0.002);
            // stripes between the rows
            let e = min(y, 1.32 - y);
            c = over(c, e - 0.055, uvpx, vec3f(0.030, 0.035, 0.11), 0.002);
            c = over(c, abs(e - 0.050) - 0.007, uvpx, vec3f(0.55, 0.32, 0.09), 0.003);
            let pile = vnoise(vec3f(s.uv * 160.0, 1.0)) * smoothstep(0.012, 0.002, uvpx);
            o.albedo = c.c * (0.80 + 0.30 * fbm3(w * vec3f(1.1, 1.0, 1.1)) + 0.25 * (pile - 0.3)); o.rough = 0.97; o.f0 = 0.02;
            o.h = c.h + 0.002 * pile;
            o.n = bump(w, n0, 2.0, 0.03);
        }
        default: { o.albedo = vec3f(0.02); o.rough = 0.9; }
    }
    return o;
}

// the sky of a clear day with small clouds
fn air(d: vec3f) -> vec3f {
    let y = max(d.y, 0.0);
    var c = mix(vec3f(0.80, 0.90, 1.02), vec3f(0.10, 0.285, 0.78), smoothstep(-0.03, 0.42, y));
    let s = max(dot(d, normalize(SUN)), 0.0);
    c += vec3f(1.0, 0.82, 0.58) * (0.22 * pow(s, 6.0) + 0.8 * pow(s, 80.0));
    let q = d / (y + 0.10);
    let puff = fbm3(vec3f(q.x * 1.25 + 7.0, q.z * 1.25, 4.0)) + 0.22 * (fbm3(vec3f(q.x * 6.0, q.z * 6.0, 9.0)) - 0.5);
    let k = smoothstep(0.53, 0.72, puff) * smoothstep(0.015, 0.12, y);
    let shade = smoothstep(0.60, 0.85, puff);
    return mix(c, mix(vec3f(1.75, 1.68, 1.58), vec3f(1.05, 1.08, 1.16), shade), k * 0.85);
}

fn sun_at(p: vec3f, n: vec3f, turn: f32) -> f32 {
    let q = env.sun_vp * vec4f(p + n * env.misc.z + normalize(SUN) * env.misc.z, 1.0);
    let uv = q.xy * vec2f(0.5, -0.5) + 0.5;
    if (max(abs(q.x), abs(q.y)) >= 1.0) { return 1.0 - step(0.5, env.streaks[0].z); }
    var lit = 0.0;
    for (var i = 0; i < 14; i = i + 1) {
        let r = sqrt((f32(i) + 0.5) / 14.0) * env.misc.y;
        let a = f32(i) * 2.3999632 + turn;
        lit += textureSampleCompareLevel(sun_map, cmp, uv + r * vec2f(cos(a), sin(a)), min(q.z, 0.9999));
    }
    return lit / 14.0;
}

fn scatter_gbuffer(s: ScatterSurface, n0: vec3f) -> GBufferOut {
    SUN = env.sun.xyz; SUN_COL = env.sun_col.xyz; DRIFT = env.sun.w;
    GX = dpdx(s.world_pos); GY = dpdy(s.world_pos);
    let ux = dpdx(s.uv); let uy = dpdy(s.uv);
    let lx = length(GX); let ly = length(GY);
    let px = 0.6 * max(lx, ly) + 0.4 * min(lx, ly);
    let uvpx = 0.6 * max(length(ux), length(uy)) + 0.4 * min(length(ux), length(uy));
    let same = abs(length(ux) - lx) < 0.12 * lx && abs(length(uy) - ly) < 0.12 * ly;
    let mode = env.streaks[0];
    let inside = mode.z > 0.5;
    let cam = frame.cam_pos_proj_scale.xyz;
    let dist = distance(cam, s.world_pos);
    let v = (cam - s.world_pos) / dist;
    if (s.material == 47u) {
        var o: GBufferOut;
        o.color = vec4f(air(-v), 1.0); o.nrm = vec4f(v, 0.0);
        return o;
    }
    var k = look(s, n0, v, dist, px, uvpx, same, inside);
    let n = raise(k.n, dpdx(k.h), dpdy(k.h));
    let p = s.world_pos;
    let turn = TAU * h3(vec3i(floor(p * 1931.0)));
    let l = normalize(SUN);
    let ndl = max(dot(n, l), 0.0) * smoothstep(-0.02, 0.06, dot(n0, l));
    var sun = 0.0;
    if (ndl > 0.0) { sun = sun_at(p, n0, turn); }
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
        // these maps were drawn with a nearer front plane, which leaves the domes out
        let cut = env.streaks[1];
        let qz = (q.z * (cut.y + cut.z) - cut.y + cut.x) / (cut.x + cut.z);
        if (max(abs(q.x), abs(q.y)) < 0.995 && qz > 0.0) {
            let uv = q.xy * vec2f(0.5, -0.5) + 0.5;
            vis = 0.0;
            for (var t = 0; t < 3; t = t + 1) {
                let a = turn + f32(t) * 2.0943951 + f32(i) * 1.7;
                vis += textureSampleCompareLevel(sky_maps, cmp, uv + soft * (0.35 + 0.32 * f32(t)) * vec2f(cos(a), sin(a)), i, qz) / 3.0;
            }
        }
        amb += select(sky(d), vec3f(1.0, 0.96, 0.90) * mode.x * 2.3, inside) * (c * vis); open += c0 * vis;
    }
    amb *= 2.0 / f32(SKY_VIEWS_U) * 0.86;
    open = open / max(total, 1e-3);
    let down = clamp(0.5 - 0.5 * n.y, 0.0, 1.0);
    if (inside) {
        // light that comes back from walls and carpet: stronger near the big windows, warm from below
        let high = smoothstep(0.0, mode.w, p.y);
        amb += vec3f(1.0, 0.93, 0.82) * mode.x * mix(0.17, 0.44, high) * (1.0 - 0.45 * n.y);
        amb += vec3f(1.0, 0.62, 0.42) * mode.x * 0.30 * down;
    } else {
        amb += vec3f(0.50, 0.41, 0.28) * down * mix(0.30, 1.0, open);
        amb += vec3f(0.150, 0.122, 0.085) * (1.0 - open);
    }
    var shine = vec3f(0.0);
    let gloss = 1.0 - k.rough;
    let f0 = mix(vec3f(k.f0), k.albedo, k.metal);
    let ndv = max(dot(n, v), 1e-3);
    let a = max(k.rough * k.rough, 0.02);
    let r = reflect(-v, n);
    for (var i = 2u; i < u32(env.misc.x); i = i + 1u) {
        let to = env.streaks[i].xyz - p;
        let d2 = dot(to, to);
        let dir = to / sqrt(d2 + 1e-4);
        let hue = select(vec3f(1.0, 0.74, 0.44), vec3f(0.92, 0.98, 1.08), env.streaks[i].w < 0.0);
        let e = hue * abs(env.streaks[i].w) / (d2 + 16.0);
        amb += e * (0.18 + 0.82 * max(dot(n, dir), 0.0));
        // a wide source: its gleam is spread
        let b = a + 0.05;
        let ndh = max(dot(n, normalize(dir + v)), 0.0);
        let den = ndh * ndh * (b * b - 1.0) + 1.0;
        shine += e * min(b * b / (3.14159 * den * den) * 0.6, 12.0) * step(0.0, dot(n0, dir));
    }
    amb *= k.occ;

    let hv = normalize(l + v);
    let ndh = max(dot(n, hv), 0.0);
    let den = ndh * ndh * (a * a - 1.0) + 1.0;
    let D = a * a / (3.14159 * den * den + 1e-6);
    let V = 0.25 / (mix(ndv, 1.0, a) * mix(max(ndl, 0.02), 1.0, a) + 0.05);
    let Fs = f0 + (1.0 - f0) * pow(1.0 - max(dot(hv, v), 0.0), 5.0);
    let spec = min(D * V, 60.0) * Fs * ndl;
    let F = f0 + (max(vec3f(gloss), f0) - f0) * pow(1.0 - ndv, 5.0);
    var mirror = air(vec3f(r.x, abs(r.y) + 0.001, r.z));
    if (r.y < 0.0 && s.material != 22u) { mirror = vec3f(0.42, 0.36, 0.27); }
    if (s.material == 22u) { mirror = surroundings(vec3f(r.x, abs(r.y) + 0.001, r.z)); }
    if (inside) {
        // a rough picture of the hall: rows of windows over darker walls
        let win = smoothstep(0.35, 0.75, sin(atan2(r.x, r.z) * 20.0) * 0.5 + 0.5) * smoothstep(0.05, 0.25, r.y) * smoothstep(0.75, 0.45, r.y);
        mirror = mode.x * mix(vec3f(0.55, 0.38, 0.27), vec3f(0.95, 0.88, 0.78), smoothstep(-0.3, 0.5, r.y)) + win * vec3f(1.1, 1.2, 1.3) * mode.x;
    }
    let blur = smoothstep(0.12, 0.6, k.rough);
    let env_spec = mix(mirror, amb * 0.9 + 0.03, blur) * F * mix(open, 1.0, select(0.35, 0.65, inside) * (1.0 - blur));
    var c = k.albedo * (1.0 - k.metal) * (SUN_COL * ndl * sun + amb);
    c += SUN_COL * spec * sun + env_spec + shine * F + k.glow;
    if (s.material == 17u || s.material == 18u) {
        let back = max(dot(-n0, l), 0.0) * 0.55 + 0.10;
        c += k.albedo * vec3f(1.15, 1.25, 0.55) * SUN_COL * back * sun_at(p, l, turn) * k.occ;
    }
    if (inside) {
        // dust in the shafts of sun, marched to the wall
        var beam = 0.0;
        for (var i = 0; i < 20; i = i + 1) {
            let t = dist * (f32(i) + h3(vec3i(floor(p * 877.0)) + vec3i(i, 0, 0))) / 20.0;
            let q = cam - v * t;
            let e = env.sun_vp * vec4f(q, 1.0);
            beam += textureSampleCompareLevel(sun_map, cmp, e.xy * vec2f(0.5, -0.5) + 0.5, e.z);
        }
        c += SUN_COL * 0.0016 * beam / 20.0 * dist;
    }
    // far things fade into the light over the horizon
    let now = exp(-max(dist - 6.0, 0.0) * mode.y);
    c = mix(air(normalize(vec3f(-v.x, 0.02, -v.z))) * 0.92, c, now);
    var o: GBufferOut;
    o.color = vec4f(c, 1.0);
    o.nrm = vec4f(n, k.mirror * F.x * mix(open, 1.0, 0.35));
    return o;
}
