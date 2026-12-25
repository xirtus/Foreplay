// SPDX-License-Identifier: MPL-2.0
// The land: a grid of heights, with the colours TerrainForge gave it and the fine detail of what
// it is made of. Pasted after scene, rock_look and soil_look.
struct Cell { h: f32, c: u32 };     // c: 7 bits a colour, matter 3 bits, grass 8 bits
@group(0) @binding(0) var<uniform> sc: Scene;
@group(0) @binding(1) var<storage, read> cells: array<Cell>;
@group(0) @binding(2) var<storage, read> mask: array<f32>;
@group(0) @binding(3) var<storage, read> areas: array<u32>;     // roots of the colours, and how much
@group(1) @binding(0) var<uniform> view: mat4x4f;

const CHUNK: i32 = 64;
struct Out { @builtin(position) pos: vec4f, @location(0) world: vec3f };
fn cell(x: i32, z: i32) -> Cell {
    let n = i32(sc.map.w);
    let p = clamp(vec2i(x, z), vec2i(0), vec2i(n - 1));
    // tile by tile, as the map keeps them
    let t = p >> vec2u(6u); let on = p & vec2i(63);
    return cells[((t.y * ((n + 63) >> 6u) + t.x) << 12u) + (on.y << 6u) + on.x];
}
@vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) k: u32) -> Out {
    let step = 1 << (k >> 20u);
    let chunk = vec2i(i32(k & 1023u), i32((k >> 10u) & 1023u)) * CHUNK;
    let wide = CHUNK / step + 2;            // and a skirt all round
    let q = i32(i / 6u);
    var corner = array<vec2i, 6>(vec2i(0, 0), vec2i(0, 1), vec2i(1, 0), vec2i(1, 0), vec2i(0, 1), vec2i(1, 1));
    let g = vec2i(q % wide, q / wide) + corner[i % 6u] - 1;
    let on = clamp(g, vec2i(0), vec2i(CHUNK / step));
    let at = min(chunk + on * step, vec2i(i32(sc.map.w) - 1));
    var p = vec3f(sc.map.x + f32(at.x) * sc.map.z, cell(at.x, at.y).h, sc.map.y + f32(at.y) * sc.map.z);
    if (any(on != g)) { p.y -= 1.5 * f32(step) * sc.map.z; }
    return Out(view * vec4f(p, 1.0), p);
}

struct GOut { @location(0) albedo: vec4f, @location(1) normal: vec4f };
fn slope(x: i32, z: i32) -> vec2f {
    return vec2f(cell(x + 1, z).h - cell(x - 1, z).h, cell(x, z + 1).h - cell(x, z - 1).h) / (2.0 * sc.map.z);
}
fn colour(c: u32) -> vec3f {
    let q = vec3f(vec3u(c, c >> 7u, c >> 14u) & vec3u(127u)) / 127.0;
    return q * q;
}
fn mask_at(p: vec2f) -> f32 {
    if (sc.mask.w < 2.0) { return 1e6; }
    let q = (p - sc.mask.xy) / sc.mask.z;
    let n = i32(sc.mask.w);
    if (any(q < vec2f(0.0)) || any(q >= vec2f(f32(n - 1)))) { return 1e6; }
    let i = vec2i(q); let f = fract(q);
    let at = i.y * n + i.x;
    return mix(mix(mask[at], mask[at + 1], f.x), mix(mask[at + n], mask[at + n + 1], f.x), f.y);
}
// Rounded stones: height 0 to 1, a number for each stone, and the slope.
fn stones(p: vec2f, scale: f32, e: f32) -> vec4f {
    let a = soil_cells(p * scale, 0.95);
    let b = soil_cells((p + vec2f(e, 0.0)) * scale, 0.95);
    let c = soil_cells((p + vec2f(0.0, e)) * scale, 0.95);
    let h = sqrt(max(vec3f(1.0) - vec3f(a.x, b.x, c.x) * vec3f(a.x, b.x, c.x) * 2.2, vec3f(0.0)));
    return vec4f(h.x, a.w, clamp(vec2f(h.y - h.x, h.z - h.x) / (e * scale), vec2f(-1.2), vec2f(1.2)));
}
@fragment fn fs(i: Out) -> GOut {
    let p = i.world;
    let q = (p.xz - sc.map.xy) / sc.map.z;
    let c0 = vec2i(floor(q)); let f = fract(q);
    let s = mix(mix(slope(c0.x, c0.y), slope(c0.x + 1, c0.y), f.x), mix(slope(c0.x, c0.y + 1), slope(c0.x + 1, c0.y + 1), f.x), f.y);
    let n0 = normalize(vec3f(-s.x, 1.0, -s.y));
    let px = max(distance(sc.eye.xyz, p) * sc.eye.w, 1e-4);
    // the border between two grounds wanders by a good part of a cell
    let w = vec2f(rock_n(vec3f(p.xz * 1.3, 3.0)), rock_n(vec3f(p.xz * 1.3, 9.0))) * 0.45 + vec2f(rock_n(vec3f(p.xz * 5.0, 3.0)), rock_n(vec3f(p.xz * 5.0, 9.0))) * 0.25;
    let g = q + w; let gi = vec2i(floor(g)); let sharp = 0.2 * (1.0 - smoothstep(0.5, 1.5, sc.map.z)); // wide cells run into each other, or trails look like stairs
    let gf = smoothstep(vec2f(sharp), vec2f(1.0 - sharp), fract(g));
    var share: array<f32, 6>;
    var base = vec3f(0.0); var grass = 0.0;
    for (var k = 0; k < 4; k++) {
        let o = vec2i(k & 1, k >> 1);
        let one = cell(gi.x + o.x, gi.y + o.y).c;
        let weight = select(1.0 - gf.x, gf.x, o.x == 1) * select(1.0 - gf.y, gf.y, o.y == 1);
        share[(one >> 21u) & 7u] += weight;
        base += colour(one) * weight;
        grass += f32(one >> 24u) / 255.0 * weight;
    }
    // between the blades one sees last year's straw and the earth; from afar only the blades
    let blades = grass * smoothstep(0.02, 0.10, px);
    let mat = mix(vec3f(0.085, 0.062, 0.034), vec3f(0.16, 0.135, 0.062), clamp(0.5 + rock_n(p * 6.0) + 0.6 * rock_n(p * 45.0), 0.0, 1.0));
    base = mix(mix(base, mat, 0.80 * grass), base * vec3f(0.50, 0.56, 0.42), blades);
    var tone = vec3f(0.0); var bump = vec3f(0.0); var rough = 0.0;
    let big = 1.0 + 0.16 * rock_n(p * 0.21) + 0.10 * rock_n(p * 0.83);
    // earth between the plants
    if (share[0] > 0.01) {
        let a = rock_nd(p * 7.0); let b = rock_nd(p * 31.0); let c = rock_nd(p * 120.0);
        let k = vec3f(rock_keep(0.14, px), rock_keep(0.032, px), rock_keep(0.008, px));
        tone += share[0] * vec3f(big * (1.0 + 0.22 * a.w * k.x + 0.28 * b.w * k.y + 0.3 * c.w * k.z));
        bump += share[0] * (a.xyz * 0.14 * k.x + b.xyz * 0.22 * k.y + c.xyz * 0.20 * k.z);
        rough += share[0] * 0.95;
    }
    // sand in ripples
    if (share[1] > 0.01) {
        let bend = 1.6 * rock_n(p * 0.45) + 0.35 * rock_n(p * 1.7);
        let a = (p.x * 0.55 + p.z + bend) * 26.0;
        let k = rock_keep(0.2, px) * (0.35 + 0.65 * clamp(0.5 + rock_n(p * 0.8), 0.0, 1.0));
        let gr = rock_n(p * 700.0) * rock_keep(0.0016, px);
        tone += share[1] * vec3f(big * (1.0 + 0.10 * cos(a) * k + 0.25 * gr));
        bump += share[1] * (vec3f(0.48, 0.0, 0.87) * -sin(a) * 0.16 * k + rock_nd(p * 160.0).xyz * 0.10 * rock_keep(0.006, px));
        rough += share[1] * 0.9;
    }
    if (share[2] > 0.01) {
        let r = rock_look(RockAt(p, n0, vec3f(0.0, 1.0, 0.0), 1.0, 0.5 + 0.5 * rock_n(vec3f(1.0, p.y * 1.1, 2.0) + 0.1 * p), 0.0, 0.8, 0u, 5u, px, 0.35, 0.15, vec3f(0.10, 0.075, 0.05)));
        tone += share[2] * mix(vec3f(luma(r.albedo) / 0.26), r.albedo / 0.26, 0.35) * big;
        bump += share[2] * (n0 - r.normal);
        rough += share[2] * r.rough;
    }
    if (share[3] > 0.01) {
        // stones lying on each other: large ones, and small ones where those leave room
        let e = max(0.004, px * 0.7);
        let k = rock_keep(0.07, px); let k2 = rock_keep(0.022, px);
        let big_ = stones(p.xz, 13.0, e); let small = stones(p.xz + 3.7, 43.0, e);
        let on = smoothstep(0.10, 0.22, big_.x);
        let st = mix(small * vec4f(0.3, 1.0, 1.0, 1.0), big_ + vec4f(0.3, 0.0, 0.0, 0.0), on);
        let hue = mix(vec3f(1.12, 1.0, 0.86), vec3f(0.92, 1.0, 1.08), st.y);
        let shade = clamp(0.42 + 0.95 * st.x, 0.35, 1.1) * (0.62 + 0.76 * st.y);
        tone += share[3] * big * mix(vec3f(0.95), hue * shade, mix(k2, k, on)) * (1.0 + 0.16 * rock_n(p * 130.0) * rock_keep(0.008, px));
        bump += share[3] * vec3f(st.z, 0.0, st.w) * mix(k2, k, on) * 0.8;
        rough += share[3] * 0.85;
    }
    if (share[4] > 0.01) {
        let a = rock_nd(p * 2.1);
        tone += share[4] * vec3f(1.0 + 0.05 * a.w + 0.10 * rock_n(p * 400.0) * rock_keep(0.0025, px));
        bump += share[4] * (a.xyz * 0.08 * rock_keep(0.4, px) + rock_nd(p * 23.0).xyz * 0.05 * rock_keep(0.04, px));
        rough += share[4] * 0.75;
    }
    if (share[5] > 0.01) {
        let a = rock_nd(p * 9.0); let b = rock_nd(p * 44.0);
        let g = rock_grains(p * 30.0);
        let stone = smoothstep(0.6, 0.72, g.w) * rock_keep(0.034, px);
        tone += share[5] * vec3f(0.62 * big * (1.0 + 0.16 * a.w * rock_keep(0.11, px) + 0.22 * b.w * rock_keep(0.023, px)) * (1.0 + 0.5 * stone));
        bump += share[5] * (a.xyz * 0.13 * rock_keep(0.11, px) + b.xyz * 0.17 * rock_keep(0.023, px));
        rough += share[5] * 0.95;
    }
    let n = normalize(n0 - (bump - n0 * dot(n0, bump)));
    var c = clamp(base * tone, vec3f(0.0), vec3f(1.0));
    // areas show nothing in a game; here they are tinted, with stripes to tell them from the land
    if (sc.areas.w > 0.5) {
        let q = (p.xz - sc.areas.xy) / sc.areas.z; let n = i32(sc.areas.w);
        let on = floor(q); let f = q - on;
        if (all(on >= vec2f(0.0)) && all(on < vec2f(f32(n - 1)))) {
            var sum = vec4f(0.0);
            for (var k = 0; k < 4; k++) {
                let o = vec2i(k & 1, k >> 1);
                let one = unpack4x8unorm(areas[(i32(on.y) + o.y) * n + i32(on.x) + o.x]);
                sum += vec4f(one.rgb * one.rgb * one.a, one.a) * select(1.0 - f.x, f.x, o.x == 1) * select(1.0 - f.y, f.y, o.y == 1);
            }
            if (sum.w > 0.003) {
                let wide = exp2(ceil(log2(max(px * 9.0, 0.35))));
                let wave = abs(fract((p.x + p.z) / wide) - 0.5) * 2.0;
                let stripe = mix(0.42, 0.72, smoothstep(0.35, 0.65, wave));
                c = mix(c, sum.rgb / sum.w * (0.6 + 0.4 * luma(c) / 0.2), sum.w * stripe);
            }
        }
    }
    // the chosen patch and the brush, drawn on the land
    var ink = 0.0; var tint = vec3f(1.0, 0.048, 0.376);
    let d = mask_at(p.xz);
    if (d < 1e5) {
        let line = 1.0 - smoothstep(max(1.6 * px, 0.05), max(2.8 * px, 0.09), abs(d));
        ink = max(line * 0.95, select(0.0, 0.10, d < 0.0));
    }
    if (sc.brush.w > 0.5) {
        if (sc.brush.w > 1.5) { tint = vec3f(1.0, 0.75, 0.2); }
        let r = distance(p.xz, sc.brush.xy);
        let line = 1.0 - smoothstep(max(1.8 * px, 0.05), max(3.2 * px, 0.1), abs(r - sc.brush.z));
        ink = max(ink, max(line, select(0.0, 0.16, r < sc.brush.z)));
    }
    c = mix(c, tint, ink);
    return GOut(vec4f(c, rough), vec4f(n, -1.0 - ink));
}
