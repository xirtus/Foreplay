// SPDX-License-Identifier: MPL-2.0
// What the skyline set and its streets are made of (copied from the classical example and grown), and their light: sun with soft shadows, sky light with real
// shadows from SKY_VIEWS directions, light off the ground, and reflections.

struct Env {
    sun_vp: mat4x4f,
    sky_vp: array<mat4x4f, SKY_VIEWS>,
    sky_dir: array<vec4f, SKY_VIEWS>,
    streaks: array<vec4f, 64>,
    misc: vec4f,            // streak count, sun penumbra (uv), sun offset (m), 1 = plain grey
};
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
struct Look { albedo: vec3f, rough: f32, f0: f32, metal: f32, occ: f32, n: vec3f, glow: vec3f, mirror: f32, tint: vec3f };

fn bump(p: vec3f, n: vec3f, freq: f32, amount: f32) -> vec3f {
    let e = 0.35;
    let q = p * freq;
    let c = vnoise(q);
    let g = vec3f(vnoise(q + vec3f(e, 0.0, 0.0)) - c, vnoise(q + vec3f(0.0, e, 0.0)) - c, vnoise(q + vec3f(0.0, 0.0, e)) - c) / e;
    return normalize(n - (g - n * dot(g, n)) * amount);
}

// what a pane or polished steel sees: sky, a ragged line of towers with lit and dark windows, the street
fn outside(d: vec3f) -> vec3f {
    let c = sky(d);
    let along = atan2(d.x, d.z) * 14.0;
    let block = floor(along);
    let top = 0.03 + 0.20 * h3(vec3i(i32(block), 7, 1)) * h3(vec3i(i32(block), 3, 5));
    var face = mix(vec3f(0.20, 0.19, 0.18), vec3f(0.42, 0.40, 0.37), h3(vec3i(i32(block), 2, 9)));
    let gx = abs(fract(along * 9.0) - 0.5); let gy = abs(fract(d.y * 160.0) - 0.5);
    face = mix(face, vec3f(0.10, 0.12, 0.15), step(gx, 0.30) * step(gy, 0.25));
    face *= 0.65 + 0.35 * smoothstep(-0.3, 0.6, dot(normalize(vec3f(d.x, 0.0, d.z)), normalize(vec3f(SUN.x, 0.0, SUN.z))));
    var o = mix(c, face, smoothstep(top + 0.004, top - 0.004, d.y));
    return mix(o, vec3f(0.11, 0.105, 0.10), smoothstep(0.01, -0.02, d.y));
}

fn along_face(w: vec3f, n: vec3f) -> f32 {
    let t = normalize(vec3f(-n.z, 0.0, n.x) + vec3f(1e-4, 0.0, 0.0));
    return dot(w, t);
}

// Modelled wall tiles, `foreplay_polyamour::facade`: `aux` holds 10 + role + wear, or 20 + width
// for a pane, and `a` the stuffs and colours of the whole building.
// 1 when the picture shows what is left after the fall: dust lies round the origin
const RUIN: f32 = 0.0;

// steel out of a fire, `aux` 7 + nearness to its melted end: mill scale, rust, temper colours and
// a bright skin where it ran
fn burnt_steel(o: ptr<function, Look>, s: ScatterSurface, n0: vec3f, dist: f32) {
    let w = s.local_pos * vec3f(1.0) + f32(s.seed % 977u);
    let hot = clamp((s.aux - 7.0) / 0.88, 0.0, 1.0);
    let big = fbm3(w * 1.3); let fine = fbm3(w * 9.0);
    var c = mix(vec3f(0.055, 0.052, 0.052), vec3f(0.025, 0.025, 0.028), big);
    c = mix(c, mix(vec3f(0.24, 0.090, 0.034), vec3f(0.36, 0.165, 0.060), fine), smoothstep(0.40, 0.62, big * 0.6 + fine * 0.45));
    // straw, purple and blue in bands before the end, then grey slag with a skin like glass
    let band = hot * 1.25 + 0.22 * (fine - 0.5);
    let temper = mix(mix(vec3f(0.30, 0.20, 0.075), vec3f(0.17, 0.065, 0.12), smoothstep(0.38, 0.50, band)), vec3f(0.075, 0.105, 0.19), smoothstep(0.50, 0.62, band));
    c = mix(c, temper, smoothstep(0.28, 0.38, band) * (1.0 - smoothstep(0.66, 0.80, band)) * 0.75);
    let slag = smoothstep(0.68, 0.84, band);
    c = mix(c, vec3f(0.075, 0.070, 0.068) * (0.6 + 0.9 * fine), slag);
    (*o).albedo = c; (*o).metal = 0.25 * slag; (*o).f0 = 0.05 + 0.08 * slag;
    (*o).rough = mix(0.82, 0.34, slag);
    (*o).n = bump(w, n0, 14.0, 0.5 * smoothstep(90.0, 15.0, dist));
    (*o).n = bump(w, (*o).n, 45.0, 0.25 * smoothstep(40.0, 8.0, dist));
    // a few ends still glow deep in their cracks
    let ember = step(0.72, h1(s.seed + 41u)) * smoothstep(0.70, 1.10, band) * (0.25 + 0.75 * smoothstep(0.40, 0.70, vnoise(w * 5.0)));
    (*o).glow = mix(vec3f(0.55, 0.045, 0.008), vec3f(1.7, 0.42, 0.06), ember) * ember;
}

// broken masonry, `aux` 7 + depth of the broken face: fresh stone and grit inside, soot and dust
fn broken_face(o: ptr<function, Look>, s: ScatterSurface, n0: vec3f, dist: f32) {
    let w = s.local_pos + f32(s.seed % 977u);
    let deep = smoothstep(0.12, 0.55, (s.aux - 7.0) / 0.88);
    var c = (*o).albedo;
    // stones in the concrete, or the grain of the rock
    let grit = vnoise(w * 26.0);
    let core = mix(dot(c, vec3f(0.333)) * vec3f(0.92, 0.86, 0.78), vec3f(0.25, 0.23, 0.205), 0.4) * (0.62 + 0.75 * grit) * (0.8 + 0.4 * fbm3(w * 4.0));
    c = mix(c * (0.72 + 0.4 * fbm3(w * 1.7)), core, deep);
    (*o).n = bump(w, n0, 9.0, 0.45 * deep * smoothstep(90.0, 15.0, dist));
    (*o).n = bump(w, (*o).n, 30.0, 0.35 * smoothstep(45.0, 8.0, dist) * (0.3 + 0.7 * deep));
    // soot licks over some pieces
    let own = h1(s.seed + 17u);
    c = mix(c, vec3f(0.030, 0.027, 0.025), smoothstep(0.62 - 0.40 * own, 0.80 - 0.30 * own, fbm3(w * 0.8 + 5.0)) * 0.85);
    (*o).albedo = c; (*o).rough = 0.92; (*o).f0 = 0.04;
}

// grey dust settles on what faces up, thick near the heap
fn dusted(o: ptr<function, Look>, s: ScatterSurface, n0: vec3f) {
    let w = s.world_pos;
    let away = length(w.xz + vec2f(20.0, 0.0));
    let fall = exp(-away * away / 16000.0) * smoothstep(80.0, 20.0, w.y);
    let lie = smoothstep(0.15, 0.85, n0.y + 0.5 * (fbm3(w * 1.9) - 0.5)) * 0.85 + 0.18;
    let k = clamp(fall * lie * (0.65 + 0.7 * fbm3(w * 0.5)), 0.0, 0.92);
    (*o).albedo = mix((*o).albedo, vec3f(0.33, 0.305, 0.27) * (0.75 + 0.4 * fbm3(w * 3.1)), k);
    (*o).rough = mix((*o).rough, 0.95, k); (*o).metal *= 1.0 - k; (*o).f0 = mix((*o).f0, 0.03, k);
    (*o).glow *= 1.0 - 0.7 * k;
}

// stones laid as they came: distance to the nearest one, to the joint beside it, and its own number
fn stones(p: vec2f) -> vec3f {
    let base = floor(p); var near = 9.0; var next = 9.0; var who = 0.0;
    for (var j = -1; j < 2; j++) { for (var i = -1; i < 2; i++) {
        let c = vec3i(i32(base.x) + i, i32(base.y) + j, 71);
        let at = vec2f(f32(c.x), f32(c.y)) + 0.15 + 0.7 * vec2f(h3(c), h3(c + vec3i(0, 0, 9)));
        let d = distance(p, at);
        if (d < near) { next = near; near = d; who = h3(c + vec3i(0, 0, 21)); } else if (d < next) { next = d; }
    } }
    return vec3f(near, next - near, who);
}

struct Tile { role: i32, wear: f32, glass: i32, metal: bool, id: u32, pane: f32 };

fn tile_of(s: ScatterSurface) -> Tile {
    var t = Tile(-1, 0.5, 0, false, 0u, 0.0);
    if (s.aux < 9.5 || s.material == 48u) { return t; }       // 48 counts its kinds in aux
    if (s.aux > 19.0) { t.role = 7; t.pane = s.aux - 20.0; } else { t.role = i32(floor(s.aux)) - 10; t.wear = fract(s.aux); }
    let code = i32(s.a + 0.5);
    t.glass = (code % 10) % 5; t.metal = code % 10 > 4; t.id = u32(code / 10);
    if (s.material == 6u) {                                    // a pane on its own
        t.glass = select(0, clamp(i32((s.a - 8.0) * 5.0 + 1.5), 1, 4), s.a > 7.9 && s.a < 9.5); t.metal = false; t.id = 0u;
    }
    return t;
}

// the material number and colour a tile's part stands for
fn decoded(s0: ScatterSurface, t: Tile) -> ScatterSurface {
    var s = s0;
    if (t.role < 0) { return s; }
    if (t.role == 7) { s.material = 6u; s.a = 10.0; return s; }
    s.aux = t.wear;
    if (s0.material == 6u) { return s; }
    let code = i32(s0.a + 0.5);
    let wall = code / 10000; let trim = (code / 100) % 10;
    let stuff = array<u32, 8>(30u, 24u, 34u, 32u, 33u, 9u, 30u, 34u);
    s.material = stuff[clamp(wall, 0, 7)]; s.a = f32((code / 1000) % 10);
    if (t.role == 1 || (t.role == 2 && !t.metal)) { s.material = stuff[clamp(trim, 0, 7)]; s.a = f32((code / 10) % 10); }
    if (t.role == 2 && t.metal) { s.material = 41u; s.a = select(5.0, 6.0 + f32(t.glass), wall == 4); }
    if (t.role == 3) { s.material = 41u; s.a = select(floor(h1(t.id + 91u) * 4.99), select(6.0, 1.0, t.glass == 2), wall == 4); }
    if (t.role == 4) { s.material = 41u; s.a = 7.0; }
    if (t.role == 5) { s.material = 42u; }
    if (t.role == 6) { s.material = 43u; }
    return s;
}

// what is behind a pane: curtains or a blind just inside, then a room with walls, ceiling, a lamp
// and furniture, seen in true perspective
fn behind(s: ScatterSurface, t: Tile, v: vec3f, n: vec3f) -> vec3f {
    let w = s.world_pos;
    let side = normalize(vec3f(-n.z, 0.0, n.x) + vec3f(1e-4, 0.0, 0.0));
    let d = vec3f(dot(-v, side), -v.y, max(dot(v, n), 0.06));  // into the room is +z
    let lived = t.glass == 0 && !t.metal;
    let street = w.y < 4.5;
    let wide = select(6.4, 4.2, lived);
    let u = dot(w, side); let y = w.y - 1.0;
    let fl = select(floor(y / 3.6), 0.0, street);
    let cell = floor(u / wide);
    let own = vec3i(i32(cell), i32(fl), i32(n.x * 3.0) + i32(floor(dot(w, n) / 7.0)) * 5);
    let r0 = h3(own); let r1 = h3(own + 31); let r2 = h3(own + 67);
    let p0 = h1(s.seed); let p1 = h1(s.seed + 5u);
    let day = 0.30 + 0.35 * max(dot(n, normalize(SUN)), 0.0);
    if (!street) {
        // on the way in: cloth 10 cm behind the pane
        let c = s.uv + vec2f(d.x / d.z * 0.2 / max(t.pane, 0.3), d.y / d.z * 0.055);
        let cloth = mix(vec3f(0.74, 0.70, 0.62), array<vec3f, 4>(vec3f(0.62, 0.55, 0.44), vec3f(0.80, 0.79, 0.76), vec3f(0.42, 0.20, 0.15), vec3f(0.33, 0.38, 0.36))[i32(r1 * 3.99)], 0.6);
        let blind = 1.0 - select(0.55 * p1 * step(0.62, p0), 0.85 * p0 * p0, lived);
        if (c.y > blind) {
            let slat = select(1.0, 0.72 + 0.28 * smoothstep(0.1, 0.5, abs(fract(c.y * 34.0) - 0.5)), p1 > 0.45);
            return vec3f(0.80, 0.77, 0.69) * day * slat * (0.8 + 0.2 * p1);
        }
        let open = 1.0 - 0.42 * p1 * (0.7 + 0.5 * (1.0 - c.y));
        if (lived && r2 > 0.35 && abs(c.x) > open) {
            return cloth * day * (0.35 + 0.65 * (0.5 + 0.5 * sin(c.x * 46.0 + 2.0 * sin(c.y * 3.0 + p0 * 9.0))));
        }
    }
    let high = select(3.0, 4.1, street);
    let p = vec3f(u - cell * wide, select(y - fl * 3.6, w.y - 0.2, street), 0.0);
    let deep = select(4.5 + 3.0 * r0, 9.0, t.metal);
    // the nearest of side wall, floor, ceiling and back
    let tx = select(-p.x / min(d.x, -1e-3), (wide - p.x) / max(d.x, 1e-3), d.x > 0.0);
    let ty = select(-p.y / min(d.y, -1e-3), (high - p.y) / max(d.y, 1e-3), d.y > 0.0);
    let tz = deep / d.z;
    let k = max(min(tx, min(ty, tz)), 0.0);
    let q = p + d * k;
    let paint = mix(vec3f(0.52, 0.48, 0.41), array<vec3f, 5>(vec3f(0.60, 0.58, 0.52), vec3f(0.40, 0.46, 0.44), vec3f(0.55, 0.42, 0.30), vec3f(0.36, 0.40, 0.50), vec3f(0.58, 0.54, 0.38))[i32(r2 * 4.99)], 0.7);
    var c = paint;
    if (ty <= min(tx, tz)) {
        if (d.y > 0.0) {
            c = vec3f(0.62, 0.61, 0.58);
            if (!lived) { let g = abs(fract(q.xz / vec2f(1.6, 2.4)) - 0.5); c += vec3f(1.5, 1.45, 1.3) * step(g.x, 0.12) * step(g.y, 0.32) * step(0.35, r1); }
        } else { c = mix(vec3f(0.20, 0.13, 0.08), vec3f(0.24, 0.23, 0.22), step(0.5, r1)); }
    } else if (tz <= tx) {
        // a door and a picture on the back wall
        let door = step(abs(q.x - wide * (0.25 + 0.5 * r1)), 0.45) * step(q.y, 2.1);
        c = mix(c, vec3f(0.22, 0.16, 0.11), door);
        c = mix(c, vec3f(0.12 + 0.3 * r0, 0.14, 0.24 * r1 + 0.06), step(abs(q.x - wide * (0.8 - 0.5 * r1)), 0.4) * step(abs(q.y - 1.65), 0.3));
    }
    // furniture or goods: dark and coloured shapes standing at two depths
    for (var i = 0; i < 2; i = i + 1) {
        let z = select(1.1 + 1.6 * f32(i) + r0, 0.7 + 1.3 * f32(i), street);
        let at = p + d * (z / d.z);
        if (z / d.z > k) { continue; }
        let slot = floor(at.x / 0.75);
        let h = h3(own + vec3i(i32(slot), i * 7, 3));
        let top = select(0.45 + 0.65 * h * step(0.35, h), 0.6 + 1.25 * h, street);
        if (at.y < top && fract(at.x / 0.75) < 0.86) {
            c = mix(vec3f(0.10, 0.08, 0.07), vec3f(0.5 * h3(own + i32(slot)), 0.16 + 0.2 * h, 0.34 * fract(h * 7.0)), select(0.35, 0.8, street)); break;
        }
    }
    let lit = select(step(0.80, r0), 1.0, street);
    let lamp = p + d * (min(k, 2.0 / d.z)) - vec3f(wide * 0.5, 2.2, 2.0);
    let warm = select(vec3f(1.0, 0.95, 0.85), vec3f(1.0, 0.72, 0.42), lived);
    var o = c * (day * exp(-q.z * 0.42) * 1.1 + 0.03);
    o += c * warm * lit * 0.55;
    if (lived) { o += warm * lit * 0.035 / (0.03 + dot(lamp, lamp)); }
    return o;
}

fn pane(o: ptr<function, Look>, s: ScatterSurface, t: Tile, n0: vec3f, v: vec3f, dist: f32) {
    let tint = array<vec3f, 5>(vec3f(1.0), vec3f(0.55, 0.80, 1.08), vec3f(1.05, 0.78, 0.52), vec3f(1.10, 1.14, 1.18), vec3f(0.60, 0.95, 0.82))[t.glass];
    (*o).glow = behind(s, t, v, n0) * select(tint * 0.55, vec3f(0.85), t.glass == 0);
    // dirt gathers at the foot and the corners of a pane
    let grime = smoothstep(0.16, 0.0, s.uv.y) + smoothstep(0.80, 1.0, abs(s.uv.x)) * 0.5;
    (*o).albedo = vec3f(0.012) + vec3f(0.05, 0.047, 0.04) * grime;
    (*o).rough = 0.03 + 0.10 * grime; (*o).metal = 0.0;
    (*o).f0 = array<f32, 5>(0.075, 0.17, 0.14, 0.30, 0.15)[t.glass];
    (*o).tint = tint;
    // drawn and rolled glass is a little wavy, old glass more
    (*o).n = bump(s.world_pos, n0, 1.4, select(0.006, 0.014, t.glass == 0));
}

fn room(s: ScatterSurface, v: vec3f, n: vec3f) -> vec3f {
    // looks through the pane: curtains gathered to the sides, a half drawn blind, a dim room
    let side = normalize(vec3f(n.z, 0.0, -n.x));
    let d = vec3f(dot(-v, side), -v.y, dot(-v, n));
    let p = vec3f(s.uv, 0.0);
    let r0 = h1(s.seed); let r1 = h1(s.seed + 5u);
    let dz = max(-d.z, 0.10);
    let c = p + d * (0.16 / dz);
    let open = 0.36 + 0.06 * r0 + 0.10 * smoothstep(1.2, 0.3, c.y) - 0.10 * smoothstep(1.4, 3.0, c.y);
    if (abs(c.x) > open) {
        let fold = 0.5 + 0.5 * sin(c.x * 85.0 + 2.0 * sin(c.y * 1.1 + r0 * 9.0));
        return vec3f(0.50, 0.46, 0.38) * (0.25 + 0.75 * fold) * 0.75;
    }
    let blind = 1.5 + 1.2 * r1;
    if (c.y > blind) { return vec3f(0.55, 0.50, 0.40) * 0.42 * (0.94 + 0.06 * sin(c.y * 200.0)); }
    let fade = exp(-1.2 * max(-d.z, 0.0)) ;
    let deep = p + d * (4.5 / dz);
    var col = vec3f(0.050, 0.044, 0.036) * (0.6 + 0.8 * fade);
    let lamp = length(deep.xy - vec2f(1.5 * (r0 - 0.5), 1.9)) ;
    col += vec3f(0.9, 0.5, 0.2) * step(0.82, r1) * (0.10 / (0.3 + lamp * lamp));
    return col;
}

// 1 on the drive, 0 on the lawn. The same oval as on_drive() in land.rs.
fn drive(w: vec3f) -> f32 {
    let q = length(vec2f(w.x / 33.0, (w.z - 34.0) / 10.5));
    let e = 0.004;
    return smoothstep(0.70 - e, 0.70 + e, q) * smoothstep(1.12 + e, 1.12 - e, q);
}

// everybody dresses their own way: 2 top, 3 trousers, 4 shoes
fn dyed(s: ScatterSurface, kind: i32) -> vec3f {
    if (kind == 4) { return select(vec3f(0.80, 0.80, 0.84), vec3f(0.03, 0.03, 0.04), h1(s.seed + 5u) > 0.6); }
    let pick = u32(h1(s.seed + u32(kind) * 77u) * 9.99);
    var tops = array<vec3f, 10>(vec3f(1.0, 0.03, 0.30), vec3f(1.0, 0.64, 0.01), vec3f(0.01, 0.58, 0.80), vec3f(1.0, 0.10, 0.02), vec3f(0.20, 0.75, 0.04), vec3f(0.03, 0.14, 1.0), vec3f(0.92, 0.92, 1.0), vec3f(0.42, 0.05, 0.85), vec3f(0.02, 0.45, 0.32), vec3f(0.04, 0.04, 0.06));
    var legs = array<vec3f, 10>(vec3f(0.02, 0.03, 0.09), vec3f(0.03, 0.07, 0.20), vec3f(0.06, 0.13, 0.30), vec3f(0.01, 0.01, 0.02), vec3f(0.78, 0.78, 0.84), vec3f(0.55, 0.02, 0.20), vec3f(0.05, 0.02, 0.25), vec3f(0.02, 0.03, 0.09), vec3f(0.05, 0.08, 0.14), vec3f(0.30, 0.32, 0.36));
    return select(tops[pick], legs[pick], kind == 3) * (0.86 + 0.22 * vnoise(s.local_pos * 420.0));
}
fn folded(s: ScatterSurface, kind: i32, n0: vec3f) -> vec3f {
    let fold = select(vec3f(16.0, 30.0, 16.0), vec3f(34.0, 12.0, 34.0), kind == 3);
    return bump(s.local_pos * fold / 20.0, n0, 20.0, 0.32);
}

fn look(s: ScatterSurface, n0: vec3f, v: vec3f, dist: f32) -> Look {
    let w = s.world_pos;
    let r = h1(s.seed); let r2 = h1(s.seed + 3u); let r3 = h1(s.seed + 7u);
    let near = smoothstep(30.0, 6.0, dist);
    var o = Look(vec3f(0.4), 0.8, 0.04, 0.0, 1.0, n0, vec3f(0.0), 0.0, vec3f(1.0));
    switch s.material {
        case 2u: {                                             // slate
            var c = mix(vec3f(0.060, 0.068, 0.078), vec3f(0.115, 0.122, 0.130), r);
            c *= 0.8 + 0.4 * fbm3(w * 6.0);
            o.albedo = c; o.rough = 0.45; o.f0 = 0.05;
        }
        case 3u, 4u: {                                         // white paint on stone or wood
            var c = vec3f(0.655, 0.645, 0.615);
            if (s.material == 4u) { c = vec3f(0.68, 0.675, 0.655); }
            // coats of different age, thin rain runs, grey in the hollows
            c *= 0.965 + 0.05 * r;
            c *= 0.93 + 0.12 * fbm3(w * 0.8 + 3.0);
            let run = vnoise(vec3f(w.x * 9.0, w.y * 0.7, w.z * 9.0)) * vnoise(vec3f(w.x * 2.0, w.y * 0.25, w.z * 2.0) + 9.0);
            c = mix(c, c * vec3f(0.80, 0.785, 0.74), smoothstep(0.28, 0.62, run) * (1.0 - abs(n0.y)) * 0.55);
            c = mix(c, vec3f(0.52, 0.49, 0.43), smoothstep(0.1, -0.8, n0.y) * 0.22);
            c = mix(c, vec3f(0.50, 0.49, 0.44), smoothstep(0.75, 1.0, n0.y) * smoothstep(0.35, 0.7, fbm3(w * 2.5)) * 0.35);
            c = mix(c, vec3f(0.38, 0.38, 0.30), smoothstep(1.4, 0.0, w.y) * smoothstep(0.35, 0.65, fbm3(w * 2.0)) * 0.22 * step(s.a, 0.5));
            c *= 1.0 - 0.05 * s.aux;
            o.albedo = c; o.rough = 0.60; o.f0 = 0.04;
            if (s.material == 3u) { o.n = bump(w, n0, 60.0, 0.035 * near); }
        }
        case 6u: {                                             // window glass; a >= 10 a far curtain wall
            o.n = bump(w, n0, 1.6, 0.012);
            o.glow = room(s, v, n0);
            o.albedo = vec3f(0.006); o.rough = 0.02; o.f0 = 0.10;
            if (s.a > 4.5 && s.a < 5.5) { o.glow = vec3f(0.012, 0.013, 0.015); o.n = n0; }
            if (s.a > 6.5 && s.a < 7.5) {
                // topaz glass: the rooms seen through a pinkish grey tint, a warmer reflection
                o.glow = room(s, v, n0) * vec3f(0.30, 0.24, 0.21); o.albedo = vec3f(0.010, 0.008, 0.007); o.f0 = 0.12; o.n = n0;
            }
            if (s.a > 5.5 && s.a < 6.5) { o.glow = sky(-v) * 0.9; o.f0 = 0.04; o.n = n0; }
            if (s.a > 7.9 && s.a < 9.5) {
                // blue, bronze, silver, green
                let c = clamp(i32((s.a - 8.0) * 5.0 + 0.5), 0, 3);
                o.tint = array<vec3f, 4>(vec3f(0.50, 0.78, 1.10), vec3f(1.05, 0.76, 0.48), vec3f(1.15, 1.18, 1.20), vec3f(0.55, 0.95, 0.80))[c];
                o.f0 = array<f32, 4>(0.17, 0.13, 0.30, 0.15)[c]; o.glow *= o.tint * 0.5; o.n = n0;
            }
        }
        case 7u: {                                             // ironwork; a = 1 is painted white
            if (s.a > 0.5) { o.albedo = vec3f(0.70, 0.695, 0.67); o.rough = 0.45; }
            else { o.albedo = vec3f(0.02); o.rough = 0.4; }
        }
        case 8u: {                                             // lead
            o.albedo = mix(vec3f(0.16, 0.17, 0.18), vec3f(0.26, 0.27, 0.28), fbm3(w * 2.0)) * (0.92 + 0.16 * r); o.rough = 0.5; o.f0 = 0.08;
        }
        case 9u: {                                             // brass and bronze; a = 1 architectural bronze, oiled; 2 Muntz metal
            o.albedo = vec3f(0.55, 0.36, 0.14); o.rough = 0.3; o.metal = 1.0;
            if (s.a > 0.5 && s.a < 1.5) {
                let streak = vnoise(vec3f(w.x * 30.0, w.y * 0.6, w.z * 30.0));
                o.albedo = vec3f(0.26, 0.165, 0.09) * (0.8 + 0.35 * fbm3(w * 1.2) + 0.15 * streak); o.rough = 0.34 + 0.12 * streak;
            }
            if (s.a > 1.5 && s.a < 2.5) { o.albedo = vec3f(0.17, 0.10, 0.062) * (0.85 + 0.25 * fbm3(w * 2.0)); o.rough = 0.45; }
        }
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
        case 27u: {                                            // flowers
            var c = mix(vec3f(0.50, 0.020, 0.018), vec3f(0.62, 0.06, 0.03), r);
            if (s.a > 0.5) { c = mix(vec3f(0.72, 0.66, 0.50), vec3f(0.78, 0.55, 0.12), step(0.6, r)); }
            c = mix(vec3f(0.05, 0.10, 0.02), c, smoothstep(-0.45, 0.05, s.local_pos.y));
            o.albedo = c; o.rough = 0.6; o.occ = 0.5 + 0.5 * s.aux;
        }
        case 18u, 19u: {
            // mown lawn: stripes along the fall of the ground, patches, clover
            let stripe = smoothstep(-0.25, 0.25, sin((w.x + w.z * 0.35) * 1.75));
            var c = mix(vec3f(0.088, 0.128, 0.028), vec3f(0.135, 0.172, 0.044), stripe * 0.75);
            c *= 0.72 + 0.55 * fbm3(w * 0.45);
            c = mix(c, vec3f(0.20, 0.19, 0.075), smoothstep(0.52, 0.75, fbm3(w * vec3f(0.9, 0.0, 0.9) + 40.0)) * 0.35);
            if (s.material == 18u) {
                c *= (0.60 + 0.65 * s.aux) * (0.85 + 0.3 * r);
                o.albedo = c * 1.05; o.rough = 0.55; o.occ = 0.6 + 0.4 * s.aux;
            } else if (s.a < 0.9) {
                c *= mix(1.0, 0.55 + 0.9 * vnoise(w * vec3f(38.0, 1.0, 38.0)), smoothstep(60.0, 10.0, dist)) * 0.92;
                var road = drive(w);
                if (s.a > 0.4) { road = smoothstep(28.6, 28.2, w.z) * smoothstep(9.0, 12.0, w.z + 0.0 * w.x) * smoothstep(60.0, 26.0, abs(w.x)); }
                var g = vec3f(0.36, 0.33, 0.28) * (0.82 + 0.3 * fbm3(w * 1.2));
                g *= 0.75 + 0.5 * vnoise(w * vec3f(55.0, 1.0, 55.0));
                c = mix(c, g, road);
                // kerb line
                o.albedo = c; o.rough = 0.9;
                o.n = bump(w * vec3f(1.0, 0.0, 1.0), n0, 30.0, 0.16 * smoothstep(60.0, 8.0, dist));
            } else {
                // weathered grey limestone, warm where it broke, thin dry grass on the flats
                let steep = smoothstep(0.90, 0.72, n0.y);
                var g = mix(vec3f(0.40, 0.365, 0.305), vec3f(0.54, 0.49, 0.405), fbm3(w * 0.7));
                g = mix(g, vec3f(0.50, 0.36, 0.22), smoothstep(0.48, 0.72, fbm3(w * 0.33 + 8.0)) * 0.45);
                g *= 0.74 + 0.5 * fbm3(w * 5.0);
                // beds and joints of the stone, soot-grey lichen on the faces
                let bed = vnoise(vec3f(w.x * 0.22, w.y * 5.0 + 1.5 * vnoise(w * 0.8), w.z * 0.22));
                let joint = vnoise(vec3f(w.x * 2.4, w.y * 0.35, w.z * 2.4) + 3.0);
                g *= 1.0 - steep * (0.38 * smoothstep(0.55, 0.80, bed) + 0.34 * smoothstep(0.58, 0.80, joint));
                g = mix(g, vec3f(0.27, 0.265, 0.25), steep * 0.55 * smoothstep(0.35, 0.62, fbm3(w * 0.9 + 21.0)));
                g *= 0.70 + 0.60 * fbm3(w * vec3f(9.0, 14.0, 9.0));
                g *= mix(1.0, 0.62 + 0.76 * fbm3(w * vec3f(31.0, 44.0, 31.0)), smoothstep(75.0, 12.0, dist));
                g *= vec3f(0.47, 0.475, 0.49);
                g = mix(g, vec3f(0.21, 0.205, 0.185), smoothstep(0.50, 0.70, fbm3(w * 1.9 + 14.0)) * 0.55);
                let turf = (1.0 - steep) * smoothstep(0.30, 0.44, fbm3(w * 0.42 + 30.0) + 0.14 * (vnoise(w * 9.0) - 0.5));
                var t = mix(vec3f(0.200, 0.165, 0.092), vec3f(0.115, 0.120, 0.060), fbm3(w * 0.8 + 3.0));
                t *= 0.6 + 0.8 * vnoise(w * vec3f(31.0, 3.0, 31.0));
                o.albedo = mix(g, t, turf * 0.94); o.rough = 0.92;
                o.n = bump(w, n0, 1.7, 0.60 * smoothstep(160.0, 30.0, dist));
                o.n = bump(w, o.n, 6.5, 0.55 * smoothstep(110.0, 15.0, dist));
            }
        }
        case 20u: {                                            // Pentelic marble, honey coloured with age
            var c = mix(vec3f(0.50, 0.42, 0.30), vec3f(0.62, 0.55, 0.435), r);
            c = mix(c, vec3f(0.66, 0.62, 0.55), smoothstep(0.75, 0.95, r2) * 0.8);
            let vein = abs(vnoise(w * vec3f(0.9, 2.6, 0.9) + r * 20.0) - 0.5);
            c *= 0.90 + 0.20 * smoothstep(0.0, 0.10, vein);
            c *= 0.80 + 0.36 * fbm3(w * 1.4 + r * 5.0);
            // iron stain on what the rain washes, black crust under ledges
            c = mix(c, vec3f(0.54, 0.37, 0.20), smoothstep(0.50, 0.72, fbm3(w * vec3f(1.3, 0.35, 1.3) + 11.0)) * 0.42);
            c = mix(c, vec3f(0.15, 0.135, 0.115), smoothstep(0.1, -0.7, n0.y) * 0.42 * (0.4 + vnoise(w * 3.0)));
            let run = vnoise(vec3f(w.x * 6.0, w.y * 0.5, w.z * 6.0));
            c *= 1.0 - 0.30 * smoothstep(0.62, 0.85, run) * (1.0 - abs(n0.y));
            c = mix(c, vec3f(0.30, 0.29, 0.25), smoothstep(0.7, 1.0, n0.y) * smoothstep(0.35, 0.65, fbm3(w * 1.6 + 2.0)) * 0.6);
            let pit = smoothstep(0.70, 0.80, vnoise(w * 23.0)) * smoothstep(0.4, 0.7, vnoise(w * 2.1));
            c *= 1.0 - 0.35 * pit * smoothstep(70.0, 15.0, dist);
            c *= 1.0 - 0.10 * s.aux;
            o.albedo = c; o.rough = 0.65;
            o.n = bump(w, n0, 14.0, 0.05 * smoothstep(80.0, 10.0, dist));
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
            if (s.material == 24u) {
                // Indiana limestone ashlar: buff blocks in 2 ft courses, 5 ft long, each a little
                // different, fine joints, grime washed down from ledges
                let u = along_face(w, n0);
                let row = floor(w.y / 0.61);
                let bu = (u + 0.76 * (row % 2.0)) / 1.52;
                let id = h3(vec3i(i32(floor(bu)), i32(row), 11));
                var lc = vec3f(0.74, 0.69, 0.585) * (0.92 + 0.12 * id);
                lc *= 0.93 + 0.1 * fbm3(w * 5.0 + id * 7.0);
                lc = mix(lc, vec3f(0.48, 0.45, 0.40), 0.35 * smoothstep(0.55, 0.85, vnoise(vec3f(u * 3.0, w.y * 0.25, id * 5.0))) * (1.0 - abs(n0.y)));
                let jv = fract(w.y / 0.61);
                let ju = fract(bu);
                let joint = max(step(jv, 0.012) + step(0.994, jv), step(ju, 0.004) + step(0.997, ju));
                lc = mix(lc, lc * 0.72, clamp(joint, 0.0, 1.0) * smoothstep(60.0, 8.0, dist) * (1.0 - abs(n0.y)));
                // grey, pale, and the chocolate sandstone of the old rows
                let kind = s.a % 10.0;
                if (kind > 1.5) { lc *= vec3f(0.80, 0.83, 0.90); }
                if (kind > 2.5) { lc *= vec3f(1.42, 1.38, 1.32); }
                if (kind > 3.5) { lc *= vec3f(0.40, 0.29, 0.235); }
                o.albedo = lc; o.rough = 0.8;
            }
        }
        case 22u: {                                            // water
            o.n = normalize(vec3f(0.10 * (vnoise(w * vec3f(7.0, 1.0, 7.0)) - 0.5) + 0.05 * (vnoise(w * vec3f(23.0, 1.0, 23.0)) - 0.5), 1.0, 0.10 * (vnoise(w * vec3f(7.0, 1.0, 7.0) + 9.0) - 0.5) + 0.05 * (vnoise(w * vec3f(23.0, 1.0, 23.0) + 9.0) - 0.5)));
            o.albedo = vec3f(0.035, 0.060, 0.058); o.rough = 0.06; o.f0 = 0.03;
        }
        case 23u: { o.albedo = vec3f(0.85, 0.88, 0.90); o.rough = 0.3; o.glow = vec3f(0.55, 0.58, 0.62); }
        case 28u: {                                            // flag
            var c = select(vec3f(0.62, 0.61, 0.58), vec3f(0.42, 0.022, 0.030), fract(s.uv.y * 6.5) < 0.5);
            if (s.uv.x < 0.40 && s.uv.y > 0.4615) {
                let q = vec2f(s.uv.x / 0.40 * 6.0, (s.uv.y - 0.4615) / 0.5385 * 5.0);
                let star = min(length(fract(q) - 0.5), length(fract(q + 0.5) - 0.5));
                c = mix(vec3f(0.62), vec3f(0.018, 0.028, 0.095), smoothstep(0.14, 0.20, star));
            }
            o.albedo = c; o.rough = 0.8;
        }
        case 26u: {
            let g = fbm3(w * vec3f(9.0, 2.0, 9.0));
            o.albedo = mix(vec3f(0.075, 0.060, 0.045), vec3f(0.19, 0.16, 0.125), g); o.rough = 0.9;
            o.n = bump(w, n0, 12.0, 0.4);
        }
        case 30u: {                                            // glazed brick; a: 0 white, 1 grey, 2 black; +10 far wall with windows
            let k = s.a % 10.0;
            var c = vec3f(0.70, 0.685, 0.645);
            if (k > 0.5) { c = vec3f(0.36, 0.365, 0.37); }
            if (k > 1.5) { c = vec3f(0.045, 0.045, 0.05); }
            // a = 3: Botta's red brick, fired dark and light, flush in every other band of courses
            if (k > 2.5) { c = vec3f(0.27, 0.12, 0.08) * (0.85 + 0.3 * vnoise(w * 3.0)); }
            // street bricks: oxblood, buff, cream, orange
            if (k > 3.5) { c = vec3f(0.165, 0.062, 0.048) * (0.8 + 0.4 * vnoise(w * 3.0)); }
            if (k > 4.5) { c = vec3f(0.47, 0.355, 0.225) * (0.85 + 0.3 * vnoise(w * 3.0)); }
            if (k > 5.5) { c = vec3f(0.60, 0.53, 0.40) * (0.9 + 0.2 * vnoise(w * 3.0)); }
            if (k > 6.5) { c = vec3f(0.40, 0.185, 0.095) * (0.85 + 0.3 * vnoise(w * 3.0)); }
            let u = along_face(w, n0);
            // stretcher bond in world space so that every pier and spandrel lines up
            let row = floor(w.y / 0.0762);
            let bu = fract((u + 0.1016 * (row % 2.0)) / 0.2032);
            let bv = fract(w.y / 0.0762);
            let joint = max(step(bv, 0.13), step(bu, 0.05));
            c *= 0.90 + 0.14 * h3(vec3i(i32(floor((u + 0.1016 * (row % 2.0)) / 0.2032)), i32(row), 3));
            c = mix(c, c * 0.82 + 0.03, joint * smoothstep(40.0, 6.0, dist));
            // soot and rain runs on a city wall
            let run = vnoise(vec3f(w.x * 5.0, w.y * 0.35, w.z * 5.0)) * vnoise(vec3f(w.x * 1.3, w.y * 0.08, w.z * 1.3) + 4.0);
            c = mix(c, c * vec3f(0.78, 0.77, 0.75), smoothstep(0.20, 0.55, run) * (1.0 - abs(n0.y)) * 0.6);
            c *= 0.94 + 0.10 * fbm3(w * 0.15);
            o.albedo = c; o.rough = select(select(0.55, 0.38, k < 0.5), 0.82, k > 2.5); o.f0 = 0.05;
        }
        case 31u: {                                            // chromium-nickel stainless steel; a = 1 painted grey steel
            // brushed: fine streaks along the length of each sheet change the sheen
            let streak = vnoise(vec3f(w.x * 60.0, w.y * 0.8, w.z * 60.0));
            o.albedo = vec3f(0.62, 0.63, 0.645) * (0.94 + 0.08 * fbm3(w * 0.6) + 0.04 * streak); o.rough = 0.14 + 0.12 * streak; o.metal = 1.0;
            o.n = bump(w, n0, 3.0, 0.012);
            if (s.a > 0.5 && s.a < 1.5) { o.albedo = vec3f(0.11, 0.115, 0.12); o.rough = 0.4; o.metal = 0.0; }
            if (s.a > 1.5 && s.a < 9.5) { o.albedo *= 0.62; o.rough = 0.36; }   // a = 2 satin field between ribs
        }
        case 32u: {                                            // granite; a = 1 polished black, 3 white flamed, 4 black flamed
            let ga = s.a % 10.0;
            if (ga > 3.5) {
                o.albedo = vec3f(0.035, 0.034, 0.036) * (0.8 + 0.5 * vnoise(w * 50.0)); o.rough = 0.5; o.f0 = 0.045;
            } else if (ga > 2.5) {
                // white granite, flamed: pale grey with dark grains and a faint warm speckle
                var c = vec3f(0.66, 0.655, 0.635) * (0.86 + 0.2 * vnoise(w * 45.0));
                c = mix(c, vec3f(0.12), step(0.82, vnoise(w * 90.0)) * 0.6);
                o.albedo = c; o.rough = 0.62;
            } else if (ga > 1.5) {
                // pink granite in 5 ft squares, honed
                var c = vec3f(0.58, 0.44, 0.40) * (0.7 + 0.5 * vnoise(w * 35.0));
                c *= 0.9 + 0.15 * h3(vec3i(i32(floor(w.x / 1.52)), i32(floor(w.z / 1.52)), 4));
                let j = max(step(0.985, fract(w.x / 1.52)), step(0.985, fract(w.z / 1.52))) * step(0.5, n0.y);
                o.albedo = mix(c, c * 0.6, j); o.rough = 0.5;
            } else if (ga > 0.5) {
                o.albedo = vec3f(0.028, 0.027, 0.03) * (0.8 + 0.5 * vnoise(w * 40.0)); o.rough = 0.12; o.f0 = 0.05;
            } else {
                var c = vec3f(0.40, 0.39, 0.38) * (0.75 + 0.5 * vnoise(w * 30.0));
                c *= 0.85 + 0.3 * fbm3(w * 2.0);
                o.albedo = c; o.rough = 0.7;
            }
        }
        case 33u: {                                            // aluminium; a = 1 cast spandrel, dulled by ninety winters
            o.albedo = vec3f(0.78, 0.79, 0.80) * (0.93 + 0.1 * fbm3(w * 2.0)); o.rough = 0.32; o.metal = 1.0;
            if (s.a > 0.5 && s.a < 9.5) {
                let rib = fract(w.y * 5.0);
                o.albedo = vec3f(0.47, 0.475, 0.48) * (0.85 + 0.25 * fbm3(w * 4.0));
                o.rough = 0.55;
                o.n = normalize(n0 + vec3f(0.0, 0.35 * (smoothstep(0.0, 0.2, rib) - smoothstep(0.5, 0.7, rib)), 0.0));
            }
        }
        case 34u: {                                            // concrete; a = 1 ivory painted, 2 pale limestone grid, 3 white FRP with silica
            let ca = s.a % 10.0;
            var c = vec3f(0.42, 0.41, 0.385) * (0.8 + 0.35 * fbm3(w * 1.1));
            if (ca > 2.5 && ca < 9.5) {
                // glass-fibre panels faced with crushed silica: chalk white, a fine glitter in the sun
                c = vec3f(0.80, 0.80, 0.78) * (0.96 + 0.05 * fbm3(w * 0.8));
                c = mix(c, c * 0.9, smoothstep(0.6, 0.9, vnoise(vec3f(w.x * 4.0, w.y * 0.3, w.z * 4.0))) * (1.0 - abs(n0.y)) * 0.5);
                o.albedo = c; o.rough = 0.5; o.f0 = select(0.04, 0.35, h3(vec3i(w * 300.0)) > 0.985);
                break;
            }
            if (ca > 0.5) {
                c = vec3f(0.72, 0.69, 0.615);
                c *= 0.95 + 0.06 * fbm3(w * 0.5);
                // thin hairline cracks and grey where the rain runs off the bands
                let run = vnoise(vec3f(w.x * 6.0, w.y * 0.6, w.z * 6.0));
                c = mix(c, c * vec3f(0.84, 0.83, 0.80), smoothstep(0.62, 0.86, run) * (1.0 - abs(n0.y)) * 0.6);
                c = mix(c, vec3f(0.48, 0.47, 0.44), smoothstep(-0.2, -0.9, n0.y) * 0.25);
                o.rough = 0.5;
            } else { o.rough = 0.85; }
            if (n0.y > 0.9 && w.y > 6.0 && ca < 0.5) {
                // roofs: tar, gravel, silver paint, red cap sheet, patched and ponded
                c = array<vec3f, 6>(vec3f(0.060, 0.058, 0.057), vec3f(0.21, 0.195, 0.17), vec3f(0.36, 0.365, 0.37), vec3f(0.095, 0.088, 0.082), vec3f(0.17, 0.085, 0.06), vec3f(0.25, 0.235, 0.21))[i32(r * 5.99)];
                let lap = h3(vec3i(i32(floor(w.x / 3.2)), i32(floor(w.z / 1.0)), 5));
                c *= 0.80 + 0.22 * lap + 0.4 * (fbm3(w * vec3f(0.35, 0.0, 0.35)) - 0.4);
                c = mix(c, c * 0.45, smoothstep(0.58, 0.72, vnoise(w * vec3f(0.16, 0.0, 0.16) + r * 20.0)) * 0.7);
                o.rough = 0.8;
            }
            o.albedo = c;
        }
        case 35u: {                                            // asphalt: uv.x across from the middle, uv.y along
            var c = vec3f(0.085, 0.085, 0.088) * (0.75 + 0.5 * fbm3(w * 0.7));
            c *= mix(1.0, 0.7 + 0.6 * vnoise(w * vec3f(60.0, 1.0, 60.0)), smoothstep(50.0, 8.0, dist));
            c = mix(c, vec3f(0.16, 0.155, 0.15), smoothstep(0.55, 0.8, fbm3(w * 0.25 + 3.0)) * 0.6);
            // patched trenches and tyre polish
            c = mix(c, vec3f(0.05), smoothstep(0.5, 0.52, vnoise(vec3f(w.x * 0.12, 0.0, w.z * 0.6))) * 0.25);
            let x = s.uv.x;
            let lane = abs(fract(x / 3.4) - 0.5) * 3.4;
            let dash = step(fract(s.uv.y / 9.0), 0.33);
            let line = step(lane, 0.06) * dash * step(abs(x) + 1.0, s.aux * 20.0);
            c = mix(c, vec3f(0.62, 0.61, 0.57) * (0.75 + 0.3 * vnoise(w * 9.0)), line * 0.85);
            o.albedo = c; o.rough = 0.82;
            o.n = bump(w, n0, 9.0, 0.10 * smoothstep(40.0, 5.0, dist));
        }
        case 36u: {                                            // sidewalk flags with joints
            let f = abs(fract(vec2f(w.x, w.z) / 1.52) - 0.5);
            let joint = step(0.485, max(f.x, f.y));
            var c = vec3f(0.36, 0.35, 0.33) * (0.8 + 0.3 * fbm3(w * 0.9)) * (0.92 + 0.12 * h3(vec3i(i32(floor(w.x / 1.52)), 0, i32(floor(w.z / 1.52)))));
            c = mix(c, vec3f(0.13), joint * smoothstep(50.0, 6.0, dist) * 0.7);
            c = mix(c, vec3f(0.08), smoothstep(0.62, 0.8, vnoise(w * 3.0)) * 0.2);
            o.albedo = c; o.rough = 0.85;
        }
        case 37u: {                                            // white marble, veined
            var c = vec3f(0.74, 0.73, 0.70) * (0.92 + 0.10 * fbm3(w * 1.5));
            let vein = abs(vnoise(w * vec3f(1.6, 3.0, 1.6) + r * 20.0) - 0.5);
            c *= 0.90 + 0.10 * smoothstep(0.0, 0.06, vein);
            c = mix(c, c * 0.8, smoothstep(0.1, -0.7, n0.y) * 0.4);
            o.albedo = c; o.rough = 0.35; o.f0 = 0.045;
            if (s.a > 2.5 && s.a < 3.5) {
                // green serpentine: near black green with pale veins, polished
                var g = vec3f(0.035, 0.065, 0.048) * (0.8 + 0.4 * fbm3(w * 2.5 + r * 5.0));
                g = mix(g, vec3f(0.22, 0.30, 0.24), (1.0 - smoothstep(0.0, 0.035, vein)) * 0.6);
                o.albedo = g; o.rough = 0.18; o.f0 = 0.05;
            }
            if (s.a > 3.5 && s.a < 4.5) { o.albedo = vec3f(0.80, 0.78, 0.72) * (0.92 + 0.12 * fbm3(w * 1.5)); o.rough = 0.4; }
        }
        case 38u: {                                            // curtain wall glass, tinted; +10 far wall with mullions
            o.albedo = vec3f(0.010, 0.016, 0.018); o.rough = 0.03; o.f0 = 0.11;
            o.glow = vec3f(0.03, 0.035, 0.038) * (0.6 + 0.8 * h3(vec3i(i32(floor(along_face(w, n0) / 1.5)), i32(floor(w.y / 3.8)), 2)));
            if (abs(n0.y) < 0.5) {
                let u = along_face(w, n0);
                let m = max(step(abs(fract(u / 1.5) - 0.5), 0.03) * 0.0 + step(0.47, abs(fract(u / 1.5) - 0.5)), step(0.46, abs(fract(w.y / 3.8) - 0.5)));
                o.albedo = mix(o.albedo, vec3f(0.30, 0.31, 0.32), m); o.rough = mix(0.03, 0.4, m);
            }
        }
        case 39u: {                                            // park ground: worn grass, bare earth under trees
            var c = mix(vec3f(0.075, 0.105, 0.030), vec3f(0.125, 0.150, 0.045), fbm3(w * 0.35));
            c *= 0.7 + 0.6 * vnoise(w * vec3f(40.0, 1.0, 40.0)) * smoothstep(60.0, 8.0, dist) + 0.3 * smoothstep(8.0, 60.0, dist);
            c = mix(c, vec3f(0.17, 0.14, 0.10), smoothstep(0.55, 0.75, fbm3(w * 0.12 + 7.0)) * 0.7);
            o.albedo = c; o.rough = 0.9;
            o.n = bump(w, n0, 6.0, 0.25 * smoothstep(40.0, 5.0, dist));
        }
        case 40u: {                                            // copper under its green skin
            var c = mix(vec3f(0.16, 0.34, 0.28), vec3f(0.30, 0.50, 0.42), fbm3(w * vec3f(1.6, 0.4, 1.6)));
            c = mix(c, vec3f(0.12, 0.10, 0.07), smoothstep(0.62, 0.85, vnoise(vec3f(w.x * 3.0, w.y * 0.3, w.z * 3.0))) * 0.5);
            o.albedo = c * (1.0 - 0.25 * step(0.93, fract(along_face(w, n0) / 0.6))); o.rough = 0.6;
        }
        case 45u: {                                            // open land: uv.x plants, uv.y dirt road or path, aux rock
            let steep = smoothstep(0.76, 0.46, n0.y + 0.10 * (fbm3(w * 0.03) - 0.5));
            let tuft = vnoise(w * vec3f(1.7, 1.0, 1.7)); let field = fbm3(w * vec3f(0.013, 0.0, 0.013));
            var c = mix(vec3f(0.105, 0.120, 0.035), vec3f(0.036, 0.075, 0.018), clamp(s.uv.x * 1.2 + (field - 0.5) * 0.8, 0.0, 1.0));
            c *= 0.72 + 0.56 * mix(0.5, tuft, smoothstep(700.0, 60.0, dist));
            let bed = mix(fbm3(w * vec3f(0.012, 0.03, 0.012)), vnoise(vec3f(w.x * 0.004, w.y * 0.11 + 4.0 * vnoise(w * 0.012), w.z * 0.004)), 0.35);
            let crag = fbm3(w * vec3f(0.045, 0.09, 0.045));
            var stone = mix(vec3f(0.075, 0.066, 0.056), vec3f(0.185, 0.158, 0.126), bed) * (0.45 + 1.1 * crag) * (0.7 + 0.6 * fbm3(w * 0.21));
            // moss and ferns hold on wherever the rock leaves a ledge
            stone = mix(stone, vec3f(0.040, 0.070, 0.020), smoothstep(0.34, 0.56, fbm3(w * vec3f(0.02, 0.04, 0.02) + 5.0)) * smoothstep(0.25, 0.65, n0.y + 0.2) * 0.85);
            c = mix(c, stone, clamp(max(steep, s.aux * 0.9) + (fbm3(w * 0.09) - 0.5) * 0.7, 0.0, 1.0));
            let dirt = mix(vec3f(0.185, 0.135, 0.092), vec3f(0.285, 0.225, 0.160), fbm3(w * 0.4)) * (0.75 + 0.5 * vnoise(w * 3.1));
            c = mix(c, dirt, clamp(s.uv.y, 0.0, 1.0));
            // the beach and the wet sand at its foot
            let sand = mix(vec3f(0.62, 0.52, 0.36), vec3f(0.25, 0.20, 0.135), smoothstep(1.1, 0.2, w.y)) * (0.86 + 0.28 * fbm3(w * 0.5));
            c = mix(c, sand, smoothstep(4.6, 3.0, w.y + 1.4 * (fbm3(w * vec3f(0.03, 0.0, 0.03)) - 0.5)) * (1.0 - steep));
            o.albedo = c; o.rough = 0.93;
            o.n = bump(w, bump(w, n0, 0.045, 0.55 * steep), 0.35, 0.35 * smoothstep(900.0, 40.0, dist) * (0.4 + steep));
        }
        case 46u: {                                            // sea: uv.x depth in metres; the bed shows where it is shallow
            let far = smoothstep(2500.0, 100.0, dist);
            let q = w * vec3f(0.06, 0.0, 0.06);
            let a = vec2f(fbm3(q) + 0.4 * vnoise(w * 0.9), fbm3(q + 19.0) + 0.4 * vnoise(w * 0.9 + 7.0)) - 0.7;
            o.n = normalize(vec3f(a.x * (0.05 + 0.16 * far), 1.0, a.y * (0.05 + 0.16 * far)));
            let deep = s.uv.x;
            var c = mix(vec3f(0.30, 0.42, 0.32), vec3f(0.018, 0.200, 0.215), smoothstep(0.0, 4.0, deep));
            c = mix(c, vec3f(0.006, 0.040, 0.075), smoothstep(3.0, 14.0, deep));
            // surf: two broken lines that follow the shore
            let run = deep * 2.6 + 1.5 * vnoise(w * vec3f(0.02, 0.0, 0.02));
            let foam = smoothstep(0.80, 0.98, sin(run * 3.0)) * smoothstep(2.4, 0.5, deep) * smoothstep(0.35, 0.65, vnoise(w * vec3f(0.35, 0.0, 0.35)));
            c = mix(c, vec3f(0.80), clamp(foam + smoothstep(0.30, 0.02, deep) * 0.7, 0.0, 1.0));
            o.albedo = c; o.rough = mix(0.10, 0.6, foam); o.f0 = 0.03;
        }
        case 48u: {                                            // colour in the vertices: uv.x packed, aux 0 paint, 1 brick, 2 shingles, 3 plants, 4 ground, 5 metal, 6 yard side, 9 bare side, 10 old lime
            let n = i32(s.uv.x + 0.5); let kind = i32(s.aux + 0.5);
            var c = vec3f(f32(n / 1024), f32((n / 32) % 32), f32(n % 32)) / 31.0;
            c *= c;
            // the walls are a little bent, so the direction along them must not follow the normal
            let u = select(w.x, w.z, abs(n0.x) > abs(n0.z));
            let wide = fbm3(w * vec3f(1.3, 0.5, 1.3));
            c *= 0.80 + 0.38 * wide;
            o.rough = 0.62; o.f0 = 0.04;
            if (kind == 0) {                                   // rain runs and dust under every ledge
                let run = vnoise(vec3f(u * 6.0, w.y * 0.35, 3.0));
                c *= 1.0 - 0.22 * smoothstep(0.55, 0.85, run) * (1.0 - abs(n0.y));
                c = mix(c, vec3f(0.16, 0.14, 0.11), 0.18 * smoothstep(0.55, 0.8, fbm3(w * 0.8 + 3.0)));
            } else if (kind == 6) {                            // yard side: plaster with tall windows, some shuttered
                let q = vec2f(s.local_pos.x / 2.35 + 40.5, (s.local_pos.y - 0.9) / 3.05);
                let id = floor(q); let f = fract(q);
                let own = h3(vec3i(i32(id.x), i32(id.y), i32(s.seed % 997u)));
                c *= 1.0 - 0.25 * smoothstep(0.55, 0.85, vnoise(vec3f(u * 5.0, w.y * 0.3, 3.0)));
                let frame = f.x > 0.26 && f.x < 0.74 && f.y > 0.05 && f.y < 0.68 && id.y >= 0.0 && id.y < 6.0 && own > 0.1;
                let pane = frame && abs(f.x - 0.5) > 0.02 && abs(f.x - 0.5) < 0.20 && abs(fract(f.y / 0.21) - 0.5) < 0.44;
                if (frame) { c = vec3f(0.55, 0.53, 0.48); }
                if (pane) { c = mix(vec3f(0.025, 0.03, 0.035), vec3f(0.20, 0.18, 0.15), step(0.72, own)); o.rough = 0.12; }
            } else if (kind == 9) {                            // bare side: mended and fallen plaster, the mark of the house that stood there
                let own = f32(s.seed % 997u);
                let q = vec3f(u, w.y, own * 3.1);
                let old = fbm3(q * vec3f(0.45, 0.45, 1.0));
                c *= mix(0.84, 1.06, smoothstep(0.25, 0.75, old));
                // below the old neighbour's roof the wall was painted, or never saw rain
                let ridge = 8.0 + 7.0 * h3(vec3i(i32(own), 3, 1)) - 0.75 * abs(s.local_pos.z + 5.0 + 3.0 * h3(vec3i(i32(own), 5, 2)));
                let line = s.local_pos.y - ridge + 0.10 * (vnoise(q * 2.0) - 0.5);
                if (own % 3.0 < 2.0) {
                    let hue = mix(vec3f(0.80, 0.72, 0.62), vec3f(0.98, 0.86, 0.72), h3(vec3i(i32(own), 7, i32(floor(s.local_pos.y / 3.0)))));
                    c *= mix(vec3f(1.0), hue, smoothstep(0.06, -0.06, line));
                    c *= 1.0 - 0.45 * smoothstep(0.16, 0.05, abs(line));
                }
                // squares mended with new plaster
                let g = floor(q.xy / vec2f(2.3, 1.7)); let gf = fract(q.xy / vec2f(2.3, 1.7)) + 0.05 * vec2f(vnoise(q * 3.0), vnoise(q * 3.0 + 9.0));
                let mend = h3(vec3i(i32(g.x), i32(g.y), i32(own)));
                if (mend > 0.86 && gf.x > 0.15 && gf.x < 0.8 && gf.y > 0.2 && gf.y < 0.85) { c = mix(c, vec3f(0.40, 0.385, 0.35) * (0.6 + 0.6 * mend), 0.7); }
                // rain and soot run down from the roof, damp comes up from the ground
                c *= 1.0 - 0.30 * smoothstep(0.45, 0.95, vnoise(vec3f(u * 2.6, w.y * 0.10, own))) * smoothstep(2.0, 18.0, s.local_pos.y);
                let damp = smoothstep(2.6, 0.2, s.local_pos.y + 1.6 * (vnoise(q * vec3f(0.9, 0.3, 1.0)) - 0.5));
                c = mix(c, c * vec3f(0.52, 0.53, 0.46), damp);
                // where it fell off, the bricks show
                let gone = fbm3(q * vec3f(0.62, 0.62, 1.0) + 31.0) + 0.10 * damp + 0.05 * (vnoise(q * 9.0) - 0.5);
                let hole = smoothstep(0.655, 0.665, gone);
                let row = floor(w.y / 0.075);
                let bq = vec2f(u / 0.215 + 0.5 * (row - 2.0 * floor(row * 0.5)), w.y / 0.075);
                let tone = h3(vec3i(i32(floor(bq.x)), i32(row), 5));
                let joint = max(step(0.94, fract(bq.x)), step(0.86, fract(bq.y))) * smoothstep(90.0, 20.0, dist);
                let brick = mix(vec3f(0.27, 0.125, 0.080) * (0.6 + 0.8 * tone), vec3f(0.30, 0.275, 0.235), joint);
                c = mix(c * (1.0 - 0.25 * smoothstep(0.645, 0.655, gone)), brick, hole);
                o.rough = 0.9; o.f0 = 0.03;
                o.n = bump(w, n0, 5.0, 0.22 * smoothstep(80.0, 8.0, dist));
            } else if (kind == 10) {                           // lime on rubble and earth: coat over coat, none quite the same
                let own = f32(s.seed % 997u);
                let q = vec3f(u, w.y, own * 2.7);
                let seen = smoothstep(120.0, 10.0, dist);
                let flat_top = smoothstep(0.6, 0.9, abs(n0.y));
                // clouds of older washes: some warmer, some bleached by the sun
                let cloud = fbm3(q * vec3f(0.40, 0.55, 1.0));
                c = mix(c, c * vec3f(0.82, 0.70, 0.56), 0.75 * smoothstep(0.50, 0.68, cloud));
                c = mix(c, c * 0.70 + vec3f(0.18, 0.17, 0.15), 0.45 * smoothstep(0.46, 0.30, cloud));
                // the reach of an arm with a brush: bands that do not line up
                c *= 0.93 + 0.14 * vnoise(vec3f(u * 0.35, w.y * 1.6, own));
                // rain runs from the top and from every sill; damp and dust from the lane
                let wet = smoothstep(0.42, 0.62, fbm3(vec3f(u * 0.5, w.y * 0.35, own + 9.0)));        // not every stretch runs
                c *= 1.0 - 0.32 * wet * smoothstep(0.50, 0.90, vnoise(vec3f(u * 2.1 + 0.8 * vnoise(q * 0.9), w.y * 0.16, own + 4.0))) * (1.0 - flat_top);
                c *= 1.0 - 0.10 * wet * smoothstep(0.6, 0.9, vnoise(vec3f(u * 11.0, w.y * 0.30, own)));
                let damp = smoothstep(1.7, 0.1, s.local_pos.y + 1.5 * (fbm3(q * vec3f(0.8, 0.4, 1.0)) - 0.4)) * (1.0 - flat_top);
                c = mix(c, c * vec3f(0.60, 0.52, 0.42), damp * mix(0.45, 1.0, smoothstep(-2.5, 0.0, s.local_pos.y)));
                // the coat has come off in places, first its skin, then down to earth and stones
                let gone = fbm3(q * vec3f(0.75, 0.75, 1.0) + 17.0) + 0.13 * damp + 0.06 * (vnoise(q * 8.0) - 0.5);
                let skin = smoothstep(0.615, 0.625, gone); let bare = smoothstep(0.665, 0.680, gone);
                c = mix(c, vec3f(0.42, 0.315, 0.215) * (0.75 + 0.5 * vnoise(q * 5.0)), skin * 0.85);
                let bed = stones(vec2f(u / 0.25, w.y / 0.165) + 0.35 * vec2f(vnoise(q * 4.0), vnoise(q * 4.0 + 5.0)));
                let face = smoothstep(0.03, 0.16, bed.y);
                let rubble = mix(vec3f(0.30, 0.225, 0.155), mix(vec3f(0.29, 0.185, 0.115), vec3f(0.27, 0.245, 0.205), step(0.55, bed.z)) * (0.55 + 0.75 * fract(bed.z * 7.0)), face) * (0.8 + 0.4 * vnoise(q * 23.0));
                c = mix(c, rubble, bare);
                // cracks that run from window to window, and stop
                let run = stones(vec2f(u * 0.42, w.y * 0.33) + 0.55 * vec2f(fbm3(q * 1.7), fbm3(q * 1.7 + 8.0)) + own);
                c *= 1.0 - 0.40 * smoothstep(0.010, 0.002, run.y) * smoothstep(0.50, 0.62, vnoise(q * 0.8 + 21.0)) * smoothstep(40.0, 6.0, dist) * (1.0 - flat_top);
                o.rough = 0.93; o.f0 = 0.025;
                o.n = bump(w, bump(w, n0, 1.6, 0.20 * seen), 9.0, 0.08 * smoothstep(60.0, 6.0, dist));
                o.occ = 1.0 - 0.5 * bare * (1.0 - face) * smoothstep(50.0, 8.0, dist);
            } else if (kind == 1) {
                let row = floor(w.y / 0.075);
                let q = vec2f(u / 0.215 + 0.5 * (row - 2.0 * floor(row * 0.5)), w.y / 0.075);
                let tone = h3(vec3i(i32(floor(q.x)), i32(row), 5));
                let seen = smoothstep(90.0, 20.0, dist);
                let j = max(step(0.94, fract(q.x)), step(0.86, fract(q.y)));
                c = mix(c, c * (0.62 + 0.75 * tone), seen);
                c = mix(c, vec3f(0.36, 0.33, 0.29), j * seen * (1.0 - abs(n0.y)) * 0.8);
                o.rough = 0.88;
            } else if (kind == 2) {
                let row = floor(w.y / 0.11);
                let tone = h3(vec3i(i32(floor(u / 0.24 + 0.37 * row)), i32(row), 9));
                c *= mix(1.0, 0.65 + 0.7 * tone, smoothstep(160.0, 30.0, dist));
                c = mix(c, vec3f(0.07, 0.085, 0.035), 0.4 * smoothstep(0.6, 0.8, fbm3(w * 0.6)));
                o.rough = 0.9;
            } else if (kind == 3) {
                c *= 0.6 + 0.8 * vnoise(w * 7.0); o.rough = 0.75;
                o.n = bump(w, n0, 9.0, 0.6);
            } else if (kind == 4) {
                c *= 0.7 + 0.6 * vnoise(w * 2.3); o.rough = 0.92;
                o.n = bump(w, n0, 6.0, 0.25 * smoothstep(60.0, 8.0, dist));
            } else {
                o.rough = 0.4; o.f0 = 0.25;
            }
            o.albedo = c;
        }
        case 47u: {                                            // crowns of the rain forest from afar
            let own = h1(s.seed);
            // blue-green, olive and yellow-green kinds in groups, a few in flower or dry
            let kin = fbm3(vec3f(w.x, 0.0, w.z) * 0.012 + 40.0);
            var c = mix(vec3f(0.018, 0.043, 0.014), vec3f(0.062, 0.088, 0.022), own);
            c = mix(c, mix(vec3f(0.055, 0.062, 0.022), vec3f(0.090, 0.100, 0.030), own), smoothstep(0.50, 0.68, kin));
            c = mix(c, vec3f(0.120, 0.098, 0.040), step(0.97, own));
            c = mix(c, vec3f(0.160, 0.062, 0.120), step(0.992, own));
            c *= 0.45 + 0.75 * smoothstep(-0.6, 0.8, n0.y) * (0.55 + 0.9 * vnoise(s.local_pos * 9.0 + own * 50.0));
            o.albedo = c; o.rough = 0.8;
            if (s.aux > 2.5) {                                 // wood of a tree that stands near
                o.albedo = vec3f(0.115, 0.098, 0.078) * (0.6 + 0.8 * vnoise(w * vec3f(9.0, 2.0, 9.0)));
            } else if (s.aux > 0.9) {                          // its leaves
                let deep = smoothstep(-0.5, 0.9, s.local_pos.y);
                o.albedo = mix(vec3f(0.026, 0.062, 0.012), vec3f(0.085, 0.135, 0.024), own * 0.6 + 0.4 * (s.aux - 1.0)) * (0.45 + 0.75 * deep);
                o.rough = 0.55;
            } else {
                o.n = bump(s.local_pos * 1.0 + own * 9.0, n0, 7.0, 0.9);
            }
        }
        case 44u: {                                            // cedar staves gone grey, wet and mossy below
            let a = atan2(s.local_pos.z, s.local_pos.x) * 28.0 / 6.2831853;
            let id = floor(a);
            var c = mix(vec3f(0.135, 0.105, 0.080), vec3f(0.27, 0.245, 0.215), h3(vec3i(i32(id), i32(s.seed % 997u), 3)));
            c *= 0.72 + 0.5 * vnoise(vec3f(a * 9.0, w.y * 1.1, f32(s.seed % 97u)));
            c *= 1.0 - 0.55 * step(0.93, fract(a));
            c = mix(c, vec3f(0.065, 0.060, 0.042), smoothstep(0.5, 0.75, vnoise(vec3f(a * 0.7, w.y * 0.25, 4.0))) * 0.7);
            o.albedo = c; o.rough = 0.9;
        }
        case 41u: {                                            // paint and panels: 0 black, 1 bronze, 2 green, 3 white, 4 cream, 5 cast panel, 6.. glass towers, 7 grey
            let k = clamp(i32(s.a + 0.5), 0, 10);
            var c = array<vec3f, 11>(vec3f(0.022, 0.022, 0.024), vec3f(0.085, 0.060, 0.042), vec3f(0.030, 0.062, 0.045), vec3f(0.60, 0.59, 0.55), vec3f(0.50, 0.45, 0.34),
                                     vec3f(0.105, 0.098, 0.085), vec3f(0.30, 0.31, 0.32), vec3f(0.36, 0.35, 0.32), vec3f(0.13, 0.10, 0.075), vec3f(0.42, 0.44, 0.46), vec3f(0.10, 0.17, 0.15))[k];
            c *= 0.82 + 0.3 * fbm3(w * vec3f(2.0, 0.7, 2.0));
            // rust and chalking where water stands
            c = mix(c, vec3f(0.17, 0.075, 0.035), smoothstep(0.66, 0.84, vnoise(w * vec3f(5.0, 1.2, 5.0))) * 0.35 * step(s.a, 5.5));
            o.albedo = c; o.rough = 0.42 + 0.2 * r; o.f0 = 0.05;
            if (s.a > 4.5 && s.a < 5.5) { o.f0 = 0.10; o.rough = 0.38; }
            if (s.a > 5.5 && s.a != 7.0) { o.f0 = 0.14; o.rough = 0.24; }
        }
        case 42u: {                                            // awning cloth, plain or striped, faded on top
            let k = i32(r * 4.99);
            var c = array<vec3f, 5>(vec3f(0.36, 0.045, 0.035), vec3f(0.035, 0.12, 0.075), vec3f(0.04, 0.07, 0.17), vec3f(0.42, 0.30, 0.10), vec3f(0.07, 0.065, 0.06))[k];
            if (r2 > 0.55) { c = mix(c, vec3f(0.62, 0.59, 0.52), step(0.5, fract(s.local_pos.x / 0.42))); }
            o.albedo = mix(c, vec3f(0.45, 0.42, 0.37), 0.22 * max(n0.y, 0.0)) * (0.85 + 0.25 * fbm3(w * 3.0)); o.rough = 0.9;
        }
        case 43u: {                                            // sign board: a painted field and a border, no lettering
            let k = i32(r * 5.99);
            var c = array<vec3f, 6>(vec3f(0.03, 0.03, 0.035), vec3f(0.30, 0.035, 0.03), vec3f(0.03, 0.10, 0.07), vec3f(0.55, 0.52, 0.44), vec3f(0.03, 0.06, 0.16), vec3f(0.16, 0.09, 0.05))[k];
            o.albedo = c * (0.85 + 0.3 * fbm3(w * 2.0)); o.rough = 0.45; o.f0 = 0.05;
        }
        case 49u: {                                            // people from afar: aux 0 skin, 1 hair cap, 2 top, 3 trousers, 4 shoes, 5 and 6 eyes, 1.1 to 1.9 hair; uv.x packed
            let n = i32(s.uv.x + 0.5); let kind = i32(s.aux + 0.01);
            var c = vec3f(f32(n / 1024), f32((n / 32) % 32), f32(n % 32)) / 31.0;
            c *= c;
            let q = s.local_pos;
            o.rough = 0.85; o.f0 = 0.03;
            if (kind == 0) {
                c = mix(c, c * vec3f(1.12, 0.78, 0.74), 0.5 * smoothstep(0.45, 0.75, fbm3(q * 16.0)));
                o.rough = 0.48; o.f0 = 0.035;
            } else if (kind == 1) {
                let strand = (fract(s.aux) - 0.1) / 0.8;
                if (strand < -0.05) { c *= 0.55; } else { c *= (0.55 + 0.8 * strand) * (0.7 + 0.5 * s.uv.y); o.rough = 0.42; o.f0 = 0.045; }
            } else if (kind == 2 || kind == 3) {                 // everybody dresses their own way
                c = dyed(s, kind); o.n = folded(s, kind, n0);
            } else if (kind == 4) { c = dyed(s, kind); o.rough = 0.6;
            } else if (kind == 5) { c = vec3f(0.62, 0.60, 0.57); o.rough = 0.1; }
            else if (kind == 6) { c = vec3f(0.05, 0.035, 0.03); o.rough = 0.08; }
            o.albedo = c;
        }
        case 60u, 61u: {                                       // finished people and cars: red and green in uv, blue behind the point of aux; before it 0 skin, 1 hair, 2 eye, 3 dull, 4 metal, 5 gloss, 6 dye (uv.x 2 top, 3 trousers, 4 shoes, 5 lacquer). 61 panes: 0 clear, 1 smoked, 2 lens, 3 shut
            let kind = i32(s.aux);
            let q = s.local_pos;
            o.albedo = vec3f(s.uv, (fract(s.aux) - 0.05) / 0.85);
            if (s.material == 61u) { o.albedo *= select(0.25, 1.0, kind == 2); o.rough = 0.03; o.f0 = 0.05; }
            else if (kind == 0) {
                // pores, and light that comes back out of the skin reddened
                o.n = bump(q, n0, 900.0, 0.10); o.rough = 0.44; o.f0 = 0.028;
                o.albedo = 0.60 * pow(max(o.albedo, vec3f(0.0)), vec3f(0.96, 1.06, 1.06));
            }
            else if (kind == 1) { o.rough = 0.50; o.f0 = 0.02; o.albedo *= 0.80; }
            else if (kind == 2) { o.rough = 0.04; o.f0 = 0.035; }
            else if (kind == 3) { o.rough = 0.72; o.f0 = 0.04; }
            else if (kind == 4) { o.rough = 0.16; o.metal = 1.0; o.f0 = 0.6; }
            else if (kind == 5) { o.rough = 0.08; o.f0 = 0.045; }
            else {
                let worn = i32(s.uv.x + 0.5);
                if (worn == 5) {
                    var paints = array<vec3f, 8>(vec3f(0.80, 0.81, 0.83), vec3f(0.015, 0.016, 0.02), vec3f(0.30, 0.32, 0.35), vec3f(0.62, 0.02, 0.03), vec3f(0.02, 0.10, 0.50), vec3f(0.95, 0.50, 0.01), vec3f(0.01, 0.30, 0.34), vec3f(0.75, 0.05, 0.32));
                    o.albedo = paints[u32(h1(s.seed) * 7.99)];
                    o.rough = 0.07; o.f0 = 0.05;
                } else { o.albedo = dyed(s, worn); o.n = folded(s, worn, n0); o.rough = select(0.85, 0.6, worn == 4); o.f0 = 0.03; }
            }
        }
        default: { o.albedo = vec3f(0.02); o.rough = 0.9; }
    }
    return o;
}

// age of a modelled wall: hollows hold dirt, ledges shed dark runs, and big slow stains
fn aged(o: ptr<function, Look>, s: ScatterSurface, t: Tile, n0: vec3f) {
    if (t.role != 0 && t.role != 1 && t.role != 2) { return; }
    let w = s.world_pos;
    let own = h1(t.id * 7u + 13u);
    var c = (*o).albedo;
    c *= mix(0.66, 1.06, smoothstep(0.05, 0.75, t.wear));
    // no two owners bought the same stone, and a century of smoke turns the pale ones to honey
    let pale = smoothstep(0.18, 0.55, dot(c, vec3f(0.33)));
    let turned = array<vec3f, 5>(vec3f(0.88, 0.76, 0.58), vec3f(0.80, 0.71, 0.60), vec3f(0.92, 0.84, 0.70), vec3f(0.80, 0.64, 0.50), vec3f(0.72, 0.70, 0.66))[i32(own * 4.99)];
    c *= mix(vec3f(1.0), turned, pale);
    // under a sill the rain runs off at its two ends
    let u = along_face(w, n0);
    let run = vnoise(vec3f(u * 7.0, w.y * 0.35, own * 40.0)) * 0.6 + 0.4 * vnoise(vec3f(u * 19.0, w.y * 0.8, own * 9.0));
    let under = smoothstep(0.0, 0.85, s.local_pos.y) * step(s.local_pos.y, 0.86) * step(0.0, s.local_pos.y);
    let up = 1.0 - abs(n0.y);
    c = mix(c, c * vec3f(0.62, 0.60, 0.57), up * smoothstep(0.50, 0.78, run) * (0.35 + 0.45 * under) * (0.5 + 0.7 * own));
    c *= 0.88 + 0.24 * fbm3(vec3f(w.x * 0.07, w.y * 0.03, w.z * 0.07) + own * 30.0);
    // soot of a century under ledges, washed stone above them, wet dirt near the street
    c = mix(c, vec3f(0.050, 0.046, 0.042), smoothstep(-0.25, -0.9, n0.y) * 0.55);
    c = mix(c, c * vec3f(0.60, 0.58, 0.55), smoothstep(2.2, 0.0, w.y + 1.2 * vnoise(vec3f(u * 1.7, 0.0, own))) * 0.6);
    (*o).albedo = c;
}

// what a fire leaves, `sat`: 4 and 0 to 1 for how charred, and 2 more while it burns. Black scales with grey
// ash in their cracks, embers in the cracks of what burns.
fn charred(o: ptr<function, Look>, s: ScatterSurface, n0: vec3f, dist: f32) {
    let alight = s.sat > 5.5;
    let much = s.sat - select(4.0, 6.0, alight);
    let w = s.local_pos + f32(s.seed % 977u) * 0.37;
    let big = fbm3(w * 2.1); let fine = fbm3(w * 13.0);
    let k = smoothstep(0.02, 0.30, much * 1.15 - 0.45 * big);
    let crack = smoothstep(0.07, 0.0, abs(vnoise(w * 21.0) - 0.5));
    var c = mix(vec3f(0.012, 0.011, 0.011), vec3f(0.045, 0.040, 0.036), fine);
    c = mix(c, vec3f(0.24, 0.23, 0.22), smoothstep(0.56, 0.74, fine) * smoothstep(0.6, 1.0, much) * 0.6);
    // brown where the heat only just reached
    (*o).albedo = mix((*o).albedo * mix(vec3f(1.0), vec3f(0.42, 0.30, 0.20), smoothstep(0.0, 0.25, much)), c, k);
    (*o).rough = mix((*o).rough, 0.88, k); (*o).metal *= 1.0 - k; (*o).f0 = mix((*o).f0, 0.04, k); (*o).mirror *= 1.0 - k;
    (*o).n = bump(w, (*o).n, 24.0, 0.5 * k * smoothstep(40.0, 6.0, dist));
    let ember = select(0.0, 1.0, alight) * k * (0.12 + crack) * smoothstep(0.35, 0.65, vnoise(w * 3.0 + 9.0));
    (*o).glow = (*o).glow * (1.0 - k) + vec3f(3.2, 0.55, 0.06) * ember;
}

fn sun_at(p: vec3f, n: vec3f, turn: f32) -> f32 {
    let q = env.sun_vp * vec4f(p + n * env.misc.z + normalize(SUN) * env.misc.z, 1.0);
    let uv = q.xy * vec2f(0.5, -0.5) + 0.5;
    if (max(abs(q.x), abs(q.y)) >= 1.0) { return 1.0; }
    // land lower than the far end of the map is not in its shadow
    let z = min(q.z, 0.99999);
    var lit = 0.0;
    for (var i = 0; i < 14; i = i + 1) {
        let r = sqrt((f32(i) + 0.5) / 14.0) * env.misc.y;
        let a = f32(i) * 2.3999632 + turn;
        lit += textureSampleCompareLevel(sun_map, cmp, uv + r * vec2f(cos(a), sin(a)), z);
    }
    return lit / 14.0;
}

// What a map adds when the eyes are near. The island puts its own here.
fn close_up(o: ptr<function, Look>, s: ScatterSurface, n0: vec3f, dist: f32) {}
// Sun that hair sends on. Where people walk about, Persona's own stands here.
fn hair_sun(dye: vec3f, n: vec3f, v: vec3f, l: vec3f, open: f32) -> vec3f { return dye * max(dot(n, l), 0.0) * open; }
// The same for skin.
fn skin_sun(dye: vec3f, n: vec3f, l: vec3f, open: f32) -> vec3f { return dye * max(dot(n, l), 0.0) * open; }
fn skin_sky(dye: vec3f, sky: vec3f) -> vec3f { return dye * sky; }
// The side of a thing that the light counts as its own.
fn lit_side(s: ScatterSurface, n: vec3f) -> vec3f { return n; }

fn scatter_gbuffer(s0: ScatterSurface, drawn: vec3f) -> GBufferOut {
    DAY = 1.0;
    let n0 = lit_side(s0, drawn);
    let tile = tile_of(s0);
    let s = decoded(s0, tile);
    let cam = frame.cam_pos_proj_scale.xyz;
    let dist = distance(cam, s.world_pos);
    let v = (cam - s.world_pos) / dist;
    var k: Look;
    if (tile.role == 7) {
        k = Look(vec3f(0.4), 0.8, 0.04, 0.0, 1.0, n0, vec3f(0.0), 0.0, vec3f(1.0));
        pane(&k, s, tile, n0, v, dist);
    } else {
        k = look(s, n0, v, dist);
        aged(&k, s, tile, n0);
        close_up(&k, s, n0, dist);
    }
    let wrecked = s0.aux > 6.9 && s0.aux < 8.1;
    if (wrecked) {
        if (s.material == 31u || s.material == 7u || s.material == 33u || s.material == 9u) { burnt_steel(&k, s, n0, dist); }
        else { broken_face(&k, s, n0, dist); }
    }
    if (RUIN > 0.5) { dusted(&k, s, n0); }
    let burnt = s.sat > 3.99;
    if (burnt) { charred(&k, s, n0, dist); }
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
                vis += textureSampleCompareLevel(sky_maps, cmp, uv + soft * (0.35 + 0.32 * f32(t)) * vec2f(cos(a), sin(a)), i, min(q.z, 0.99999)) / 3.0;
            }
        }
        amb += sky(d) * (c * vis); open += c0 * vis;
    }
    amb *= 2.0 / f32(SKY_VIEWS_U) * 0.86;
    open = open / max(total, 1e-3);
    // light off the sunny ground, dimmer the deeper a place is
    let down = clamp(0.5 - 0.5 * n.y, 0.0, 1.0);
    let rocky = s.material == 20u || s.material == 21u || s.material == 24u || (s.material == 19u && s.a > 0.9);
    let off_ground = select(vec3f(0.26, 0.25, 0.23), vec3f(0.44, 0.35, 0.24), rocky);
    amb += off_ground * down * mix(0.40, 1.0, open);
    // white walls light each other in the shade
    if (s.material == 3u || s.material == 4u || s.material == 30u || s.material == 34u) { amb += vec3f(0.20, 0.19, 0.17) * (1.0 - open) * select(1.0, 0.4, s.material == 30u && s.a > 0.5); }
    if (s.material == 20u) { amb += vec3f(0.17, 0.135, 0.09) * (1.0 - open); }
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
    // out at sea there is no city to reflect
    var mirror = outside(r);
    if (s0.material == 46u) { mirror = sky(vec3f(r.x, max(r.y, 0.02), r.z)); }
    let blur = smoothstep(0.12, 0.6, k.rough);
    let env_spec = mix(mirror, amb * 0.9 + 0.03, blur) * F * mix(open, 1.0, 0.35 * (1.0 - blur));
    var c = k.albedo * (1.0 - k.metal) * (SUN_COL * ndl * sun + amb);
    c += (SUN_COL * spec * sun + env_spec) * k.tint;
    if (burnt || wrecked || s.material == 6u || s.material == 38u || s.material == 30u || s.material == 24u) { c = c + k.glow * (1.0 - F.x); }
    if (s.material == 23u) { c = c * 0.6 + k.glow; }
    if (s.material == 60u && i32(s.aux) == 0) {
        // the edge of a shadow melts in skin
        let side = normalize(cross(n0, vec3f(0.31, 0.83, 0.46))); let up = cross(n0, side);
        var open_sun = 0.0;
        for (var i = 0; i < 4; i = i + 1) {
            let way = turn + f32(i) * 1.5707963;
            open_sun += 0.25 * sun_at(p + (side * cos(way) + up * sin(way)) * 0.0045, n0, turn + f32(i));
        }
        c = skin_sun(k.albedo, normalize(mix(n, n0, 0.5)), l, open_sun) * SUN_COL + skin_sky(k.albedo, amb) + SUN_COL * spec * open_sun + env_spec;
    }
    if (s.material == 60u && i32(s.aux) == 1) {
        // light goes on through hair
        c = (hair_sun(k.albedo, n, v, l, sun_at(p, n0, turn)) + vec3f(spec * sun)) * SUN_COL + k.albedo * (amb * 0.8 + 0.12) + env_spec * 0.4;
    }
    // sun through leaves and grass
    if (s.material == 17u || s.material == 18u || s.material == 27u || s.material == 39u) {
        let back = max(dot(-n0, l), 0.0) * 0.55 + 0.10;
        c += k.albedo * vec3f(1.15, 1.25, 0.55) * SUN_COL * back * sun_at(p, l, turn) * k.occ;
    }
    var o: GBufferOut;
    o.color = vec4f(c, 1.0);
    if (s.material == 61u) {
        let shut = array<f32, 4>(0.30, 0.78, 0.80, 0.97)[clamp(i32(s.aux), 0, 3)];
        o.color = vec4f(c, mix(shut, 1.0, F.x));
    }
    // mirror weight for wet ground, resolved on screen afterwards
    o.nrm = vec4f(n, k.mirror * F.x * mix(open, 1.0, 0.35));
    return o;
}
