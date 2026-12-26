// Living skin on people (mat::PERSON_SKIN, play/skin.rs): folds, goosebumps, veins,
// sweat and blood, at sizes far below the mesh. The relief is the one in
// crates/foreplay-skin (look.rs, wrinkle.rs), laid out in the rest pose so that
// it stays on the skin as it moves. Goosebumps are a little lower than there.

const SKIN_TAU: f32 = 6.2831853;
/// First row of the vein table in `b_deform`, after the ground marks.
const SKIN_VEINS: u32 = 65536u;
/// First row of the wrinkle tables after the veins, and rows for each person.
const SKIN_CREASES: u32 = 98304u;
const SKIN_CREASE_ROWS: u32 = 49152u;
// whose wrinkles, from 1; 0 for nobody's
var<private> skin_who: u32 = 0u;
// what crates/foreplay-persona/shaders/creases.wgsl reads
fn crease_row(i: u32) -> vec4f {
    if (skin_who == 0u) { return vec4f(0.0); }
    return b_deform[SKIN_CREASES + (skin_who - 1u) * SKIN_CREASE_ROWS + i];
}

struct Carried {
    rest: vec3f,
    phase: vec3f,
    height: f32,
    bary: vec2f,
    wide: f32,
    life: vec4f, // flush, water, goose, veins
    cloth: vec2f, // cloth over skin, trousers over other cloth
    skin: vec3f,
    upper: vec3f,
    lower: vec3f,
    who: f32,
}

fn skin_bits(x: f32, at: u32, bits: u32) -> f32 {
    let most = (1u << bits) - 1u;
    return f32((u32(x) >> at) & most) / f32(most);
}
fn skin_colour(x: f32) -> vec3f {
    let c = vec3f(skin_bits(x, 0u, 8u), skin_bits(x, 8u, 8u), skin_bits(x, 16u, 8u));
    return c * c;
}

// `Packed` in play/skin.rs
fn skin_carried(i: VIn) -> Carried {
    let q = i.color;
    var o: Carried;
    o.rest = (vec3f(skin_bits(i.uv.x, 8u, 16u), skin_bits(i.uv.y, 8u, 16u), skin_bits(q.x, 8u, 16u)) - 0.5) * 5.2;
    o.phase = (vec3f(skin_bits(q.y, 11u, 13u), skin_bits(q.z, 11u, 13u), skin_bits(q.w, 11u, 13u)) - 0.5) * 128.0;
    let h = skin_bits(q.x, 0u, 8u);
    o.height = h * h * 0.012;
    let corner = u32(q.z) & 3u;
    o.bary = vec2f(f32(corner == 0u), f32(corner == 1u));
    o.wide = 0.001 * exp2(skin_bits(q.y, 0u, 5u) * 6.5);
    let w = skin_bits(i.uv.y, 0u, 8u);
    o.life = vec4f(skin_bits(i.uv.x, 0u, 8u) * 4.0 - 1.0, w * w * 100.0, skin_bits(q.y, 5u, 6u) * 1.5, skin_bits(q.z, 5u, 6u) * 1.5);
    o.cloth = vec2f(skin_bits(q.w, 0u, 5u), skin_bits(q.w, 5u, 5u));
    o.skin = skin_colour(i.aux);
    o.upper = skin_colour(i.wind);
    o.lower = skin_colour(i.ao);
    o.who = f32((u32(q.z) >> 2u) & 7u);
    return o;
}

// ---- noise, bit for bit look.rs
fn skin_hash(c: vec3i, seed: u32) -> u32 {
    var h = seed ^ (bitcast<u32>(c.x) * 0x8da6b343u) ^ (bitcast<u32>(c.y) * 0xd8163841u) ^ (bitcast<u32>(c.z) * 0xcb1ab31fu);
    h ^= h >> 15u;
    h = h * 0x2c1b3c6du;
    h ^= h >> 12u;
    h = h * 0x297a2d39u;
    return h ^ (h >> 15u);
}
fn skin_share(h: u32) -> f32 { return f32(h >> 8u) / 16777216.0; }

fn skin_noise(p: vec3f, seed: u32) -> f32 {
    let b = floor(p);
    let t = p - b;
    let f = t * t * (3.0 - 2.0 * t);
    var s = 0.0;
    for (var k = 0; k < 8; k++) {
        let o = vec3i(k & 1, (k >> 1u) & 1, (k >> 2u) & 1);
        let w = select(1.0 - f, f, o == vec3i(1));
        s += w.x * w.y * w.z * skin_share(skin_hash(vec3i(b) + o, seed));
    }
    return s;
}
fn skin_sized_noise(p: vec3f, size: f32, seed: u32) -> f32 {
    let o = log2(max(size, 1e-4));
    let lo = floor(o);
    let t = smoothstep(0.0, 1.0, o - lo);
    let a = skin_noise(p * exp2(-lo), seed ^ (bitcast<u32>(i32(lo)) * 0x9E37u));
    let b = skin_noise(p * exp2(-lo - 1.0), seed ^ (bitcast<u32>(i32(lo) + 1) * 0x9E37u));
    return mix(a, b, t);
}

// ---- relief
struct SkinFold { height: f32, crease: f32 }

// `deep`: height here, after it has been varied along the fold
fn skin_fold(phase: vec3f, b: vec3f, deep: f32) -> SkinFold {
    let re = dot(b, cos(phase));
    let im = dot(b, sin(phase));
    let sure = min(length(vec2f(re, im)), 1.0);
    let ridge = abs(cos(0.5 * atan2(im, re)));
    let v = 1.0 - ridge;
    return SkinFold(-deep * sure * v, sure * v * v * v * min(deep / 0.002, 1.0));
}

fn skin_goose(p: vec3f, amount: f32) -> f32 {
    let q = p / 0.0031;
    let base = vec3i(floor(q));
    var h = 0.0;
    for (var k = 0; k < 27; k++) {
        let c = base + vec3i(k % 3, (k / 3) % 3, k / 9) - 1;
        let r = skin_hash(c, 0x6005u);
        let o = vec3f(skin_share(r), skin_share(r * 0x9E3779B1u), skin_share(r * 0x85EBCA77u));
        let d = length(vec3f(c) + 0.15 + 0.7 * o - q);
        let id = skin_share(r * 0xC2B2AE3Du);
        let hill = 1.0 - smoothstep(0.0, 0.40 + 0.12 * id, d);
        h = max(h, (0.7 + 0.6 * id) * hill * (1.0 - 0.25 * (1.0 - smoothstep(0.0, 0.12, d))));
    }
    return 0.00026 * amount * h;
}

// height, inside
fn skin_beads(p: vec3f, water: f32, px: f32) -> vec2f {
    var out = vec2f(0.0);
    for (var s = 0u; s < 3u; s++) {
        // cell, water at which this size starts and is common, how many
        let k = array<vec4f, 3>(vec4f(0.0015, 5.0, 26.0, 0.75), vec4f(0.0036, 14.0, 45.0, 0.62), vec4f(0.0075, 26.0, 75.0, 0.42))[s];
        let grown = smoothstep(k.y, k.z, water);
        if (grown <= 0.0 || px > k.x * 0.5) { continue; }
        let q = p / k.x;
        let base = vec3i(floor(q));
        for (var j = 0; j < 27; j++) {
            let c = base + vec3i(j % 3, (j / 3) % 3, j / 9) - 1;
            let h = skin_hash(c, 0x5EA7u + s * 977u);
            let id = skin_share(h * 0xC2B2AE3Du);
            if (id > k.w * (0.35 + 0.65 * grown)) { continue; }
            let o = vec3f(skin_share(h), skin_share(h * 0x9E3779B1u), skin_share(h * 0x85EBCA77u));
            let r = (0.16 + 0.24 * fract(id * 57.0)) * (0.55 + 0.45 * grown);
            let x = length(vec3f(c) + 0.15 + 0.7 * o - q) / r;
            if (x < 1.0) {
                out = max(out, vec2f(r * k.x * 0.62 * sqrt(1.0 - x * x), 1.0 - smoothstep(0.86, 1.0, x)));
            }
        }
    }
    return out;
}

// height, tint
fn skin_vein(p: vec3f, full: f32) -> vec2f {
    let head = b_deform[SKIN_VEINS];
    let slots = u32(head.x);
    if (slots == 0u) { return vec2f(0.0); }
    let cover = head.w;
    let show = exp(-cover / 0.0035);
    let key = floor(p / 0.012);
    var at = skin_hash(vec3i(key), 0x7E1Au) & (slots - 1u);
    var cell = vec4f(0.0);
    for (var k = 0; k < 24; k++) {
        cell = b_deform[SKIN_VEINS + 1u + at];
        if (cell.w == 0.0 || all(cell.xyz == key)) { break; }
        at = (at + 1u) & (slots - 1u);
    }
    if (!all(cell.xyz == key)) { return vec2f(0.0); }
    let list = u32(cell.w);
    var best = vec2f(0.0);
    for (var k = 0u; k < (list & 63u); k++) {
        let j = (list >> 6u) + k;
        let id = u32(b_deform[SKIN_VEINS + u32(head.y) + (j >> 2u)][j & 3u]);
        let a = b_deform[SKIN_VEINS + u32(head.z) + 2u * id];
        let b = b_deform[SKIN_VEINS + u32(head.z) + 2u * id + 1u];
        let ab = b.xyz - a.xyz;
        let t = clamp(dot(p - a.xyz, ab) / max(dot(ab, ab), 1e-12), 0.0, 1.0);
        let r = mix(a.w, b.w, t) * (0.75 + 0.75 * full);
        // skin drapes over the vein, so the ridge is wider than the vein
        let x = length(p - a.xyz - ab * t) / (r + 0.0009 + 0.7 * cover);
        best = max(best, vec2f(1.15 * r * full * full * show * exp(-x * x * 1.3), (0.25 + 0.75 * full) * show * exp(-x * x)));
    }
    return best;
}

// skin's own net of fine furrows
fn skin_net(p: vec3f) -> f32 {
    let q = p / 0.0009;
    let base = vec3i(floor(q));
    var d = vec2f(9.0);
    for (var k = 0; k < 27; k++) {
        let c = base + vec3i(k % 3, (k / 3) % 3, k / 9) - 1;
        let r = skin_hash(c, 0x3C3Cu);
        let o = vec3f(skin_share(r), skin_share(r * 0x9E3779B1u), skin_share(r * 0x85EBCA77u));
        let l = length(vec3f(c) + o - q);
        if (l < d.x) { d = vec2f(l, d.x); } else if (l < d.y) { d.y = l; }
    }
    return -0.000016 * (1.0 - smoothstep(0.0, 0.32, d.y - d.x));
}

// What reaches a pixel, and how it changes one pixel along and up.
struct SkinAt {
    life: vec4f,
    rest: vec3f, rx: vec3f, ry: vec3f,
    phase: vec3f, ax: vec3f, ay: vec3f,
    bary: vec3f, bx: vec3f, by: vec3f,
    hem: vec2f, // metres into the cloth, and into the trousers
}

// skin relief, bead height, bead inside
fn skin_relief(a: SkinAt, s: vec2f, deep: f32, px: f32) -> vec3f {
    let p = a.rest + a.rx * s.x + a.ry * s.y;
    var h = 0.0;
    if (deep > 0.0) {
        h += skin_fold(a.phase + a.ax * s.x + a.ay * s.y, a.bary + a.bx * s.x + a.by * s.y, deep).height;
    }
    if (px < 0.0004) {
        h += skin_net(p) * (1.0 - px / 0.0004) * (1.0 - clamp((a.life.y - 4.0) / 40.0, 0.0, 0.8));
    }
    if (a.life.z > 0.02 && px < 0.0016) {
        h += skin_goose(p, a.life.z) * smoothstep(0.0016, 0.0008, px);
    }
    h += skin_vein(p, a.life.w).x;
    var w = vec2f(0.0);
    if (a.life.y > 5.0) { w = skin_beads(p, a.life.y, px); }
    return vec3f(h, w);
}

// Tilts `n` by the slope of a relief that rises `d` over the steps `gx`, `gy`.
fn skin_bend(n: vec3f, gx: vec3f, gy: vec3f, d: vec2f, most: f32) -> vec3f {
    let r1 = cross(gy, n);
    let r2 = cross(n, gx);
    let det = dot(gx, r1);
    let g = (d.x * r1 + d.y * r2) * sign(det) / max(abs(det), 1e-14);
    return normalize(n - g * (most / (most + length(g))));
}

fn skin_shade(i: VOut, ff: bool, gx: vec3f, gy: vec3f, a: SkinAt) -> vec4f {
    let p = i.world;
    let v = normalize(g.cam_pos.xyz - p);
    var n = normalize(i.normal);
    if (!ff) { n = -n; }
    let sh = shadow_at(p, n) * cloud_shadow(p);
    let px = max(length(gx), length(gy));
    let water = a.life.y;
    var s: Surface;
    s.albedo = i.color.rgb;
    s.n = n;
    s.metal = 0.0;
    s.ao = 1.0;
    s.transl = 0.0;
    s.emissive = vec3f(0.0);
    var film = 0.0;
    var inside = 0.0;
    var nb = n;
    let covered = a.hem.x > 0.0;
    if (covered) { // cloth, shoes
        let wet = clamp((water - 8.0) / 60.0, 0.0, 1.0);
        let knit = sin(a.rest.x * 5200.0) * sin(a.rest.y * 5200.0) * max(1.0 - px / 0.0006, 0.0);
        s.albedo = select(i.upper, i.lower, a.hem.y > 0.0) * (1.0 - 0.5 * wet) * (1.0 + 0.10 * knit);
        // a turned hem
        let edge = min(a.hem.x, abs(a.hem.y));
        s.albedo *= 1.0 - 0.35 * (1.0 - smoothstep(0.0, 0.0012, edge));
        s.rough = 0.92 - 0.25 * wet;
        s.spec = 0.4;
    } else {
        // along and across its run a fold deepens and dies away again
        var deep = 0.0;
        var crease = 0.0;
        if (i.fold.w > 1e-6) {
            let l = clamp(i.bary.z, 0.001, 0.08);
            let k = skin_sized_noise(a.rest, 1.7 * l, 0x5EA1u) + 0.35 * (skin_sized_noise(a.rest, 0.5 * l, 0x5EA2u) - 0.5);
            // folds finer than two pixels only average out
            deep = i.fold.w * clamp(3.4 * (k - 0.30), 0.04, 1.6) * smoothstep(0.5, 0.2, px / l);
            crease = skin_fold(a.phase, a.bary, deep).crease;
        }
        let h0 = skin_relief(a, vec2f(0.0), deep, px);
        // steps of a pixel, but never so small that f32 runs out
        let k = max(1.0, 0.00012 / px);
        let hx = mix(h0, skin_relief(a, vec2f(k, 0.0), deep, px), 1.0 / k);
        let hy = mix(h0, skin_relief(a, vec2f(0.0, k), deep, px), 1.0 / k);
        // Wrinkles know their own slope: millimetres to a centimetre, at rest. The bend
        // below makes every relief 2.5 times as strong, this one is meant 1.3 times.
        skin_who = u32(i.local.x + 0.5);
        var line = vec4f(0.0);
        if (skin_who > 0u && px < 0.004) {
            line = crease_relief(a.rest * 100.0, normalize(cross(a.rx, a.ry)), px * 100.0);
        }
        let slope = 0.052 * vec2f(dot(line.xyz, a.rx), dot(line.xyz, a.ry));
        let nd = skin_bend(n, gx, gy, vec2f(hx.x, hy.x) - h0.x + slope, 2.5);
        film = smoothstep(1.0, 26.0, water);
        inside = h0.z;
        if (inside > 0.0) {
            nb = skin_bend(n, gx, gy, vec2f(hx.x + hx.y, hy.x + hy.y) - h0.x - h0.y, 1.6);
        }
        // Blood, in blotches: it takes out green and blue (Persona's hb).
        let blotch = 1.0 + 1.1 * (skin_noise(a.rest * 28.0, 0xB107u) - 0.5) + 0.5 * (skin_noise(a.rest * 130.0, 0xB108u) - 0.5);
        let blood = select(a.life.x, a.life.x * blotch, a.life.x > 0.0) + 0.2 * crease;
        s.albedo *= exp(-0.35 * blood * vec3f(0.02, 0.35, 0.30));
        // Pigment is never even.
        let mottle = skin_noise(a.rest * 90.0, 0x77u) + 0.6 * skin_noise(a.rest * 550.0, 0x78u) * smoothstep(0.0012, 0.0005, px) - 0.8;
        s.albedo *= exp(-0.10 * mottle * vec3f(0.65, 0.85, 1.0));
        let drained = clamp(-a.life.x, 0.0, 1.0);
        s.albedo *= mix(vec3f(1.0), vec3f(0.86, 0.90, 1.0) * (0.93 + 0.14 * skin_noise(a.rest * 55.0, 0x3A3Bu)), 0.75 * drained);
        // the skin over a vein loses its red
        s.albedo *= mix(vec3f(1.0), vec3f(0.70, 0.86, 0.90), 0.55 * skin_vein(a.rest, a.life.w).y);
        s.albedo *= 1.0 - 0.10 * film;
        s.rough = 0.62 * (1.0 - 0.4 * film);
        s.spec = 0.7;
        // cloth lies on the skin and shades it
        s.ao = (1.0 - 0.45 * crease) * (1.0 - 0.5 * smoothstep(-0.006, 0.0, a.hem.x));
        s.n = nd;
        s.albedo *= 1.0 - 0.25 * crease;
        s.albedo *= crease_colour(line.w);
        s.ao *= 1.0 - 0.35 * clamp(-line.w, 0.0, 1.0);
    }
    s.ao *= cave_sky(p);
    var col = shade(s, p, v, sh);
    let l = sun_dir();
    let sun = sun_radiance() * sh;
    if (!covered) {
        // light that went in comes out further on, red furthest: past the edge
        // of the shade and into the folds
        let wrap = vec3f(0.34, 0.20, 0.15);
        let nl = dot(n, l);
        let soft = max((vec3f(nl) + wrap) / (1.0 + wrap), vec3f(0.0)) - max(dot(s.n, l), 0.0);
        col += s.albedo * sun / PI * max(soft, vec3f(0.0)) * vec3f(0.65, 0.35, 0.25);
        if (film > 0.0) {
            let coat = normalize(mix(n, s.n, 0.55));
            col += skin_gloss(coat, v, l, sun, 0.22) * 0.35 * film * s.ao;
        }
        if (inside > 0.0) {
            // a bead is a lens: light gathers on the side away from the sun
            let side = dot(nb - n, l - n * nl);
            col *= 1.0 - inside * clamp(0.06 + 0.30 * side, -0.4, 0.22);
            col += skin_gloss(nb, v, l, sun, 0.13) * inside * s.ao;
        }
    }
    if (p.y < 0.0 && !way_in(p)) {
        col += s.albedo * sun * caustic(p.xz, g.cam_pos.w) * 0.3 * max(s.n.y, 0.0) * smoothstep(0.1, 1.0, -p.y);
    }
    if (g.cam_pos.y > 0.0 || p.y > 0.0) {
        col = apply_fog(col, p);
    }
    return vec4f(col, 1.0);
}

// sky and sun in a film of water
fn skin_gloss(n: vec3f, v: vec3f, l: vec3f, sun: vec3f, rough: f32) -> vec3f {
    let nv = max(dot(n, v), 1e-3);
    let nl = max(dot(n, l), 0.0);
    let h = normalize(l + v);
    let a = rough * rough;
    let f = 0.02 + 0.98 * pow(1.0 - nv, 5.0);
    let r = reflect(-v, n);
    let lobe = d_ggx(max(dot(n, h), 0.0), a) * v_smith(nv, nl, a) * (0.02 + 0.98 * pow(1.0 - max(dot(h, v), 0.0), 5.0));
    return sky_reflect(r) * f * smoothstep(-0.4, 0.3, r.y) + min(lobe * nl, 6.0) * sun;
}
