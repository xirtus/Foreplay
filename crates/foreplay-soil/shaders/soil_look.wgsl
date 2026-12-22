// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// foreplay-soil: the DRY look of a temperate forest floor, layer by layer.
//
// What lies at a point is a SoilMix: weights of moss, leaf litter, humus, topsoil, subsoil,
// turned (dug) soil and stone, plus how deep the moss and litter are there. soil_relief gives
// the micro height (moss cushions, leaves lying one over another, clods and crumbs) so a
// renderer can displace, ray-march or parallax it; soil_look gives colour, roughness, normal,
// cavity and the moss's translucency and sheen. Colours are linear light, from the Munsell
// chips of each horizon. No globals, no textures: callers pass world position (metres), the
// geometric normal and the size of a pixel on the ground (metres) so detail fades instead of
// shimmering. Wet it afterwards with foreplay-wetness's wet_look.wgsl.

struct SoilMix {
    moss: f32,
    litter: f32,
    humus: f32,
    topsoil: f32,
    subsoil: f32,
    turned: f32,
    stone: f32,
    // depth of the moss mat and of the litter where they lie (m)
    moss_depth: f32,
    litter_depth: f32,
    // organic share of turned soil (darker when high)
    organic: f32,
    // moss loft: 1 untouched, lower where crushed by a step
    loft: f32,
}

struct SoilSurface {
    albedo: vec3<f32>,
    rough: f32,
    normal: vec3<f32>,
    // micro height above the mean surface (m)
    height: f32,
    // 0 deep in a crevice .. 1 open
    cavity: f32,
    // light passing through thin moss shoots and leaf edges (0..1) and its tint
    transmit: f32,
    transmit_c: vec3<f32>,
    // velvet sheen of moss tips at grazing light (0..1)
    sheen: f32,
    // share of the surface that is living moss (for wetness: moss wets greener)
    moss: f32,
}

// ---------------------------------------------------------------- hashes and noise
fn soil_h12(p: vec2<f32>) -> f32 {
    var q = fract(p * vec2<f32>(0.1031, 0.1030));
    q = q + dot(q, q.yx + 33.33);
    return fract((q.x + q.y) * q.x);
}
fn soil_h22(p: vec2<f32>) -> vec2<f32> {
    var q = fract(vec3<f32>(p.xyx) * vec3<f32>(0.1031, 0.1030, 0.0973));
    q = q + dot(q, q.yzx + 33.33);
    return fract((q.xx + q.yz) * q.zy);
}
fn soil_h32(p: vec2<f32>) -> vec3<f32> {
    var q = fract(vec3<f32>(p.xyx) * vec3<f32>(0.1031, 0.1030, 0.0973));
    q = q + dot(q, q.yxz + 33.33);
    return fract((q.xxy + q.yzz) * q.zyx);
}
fn soil_vn(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = soil_h12(i);
    let b = soil_h12(i + vec2<f32>(1.0, 0.0));
    let c = soil_h12(i + vec2<f32>(0.0, 1.0));
    let d = soil_h12(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y) * 2.0 - 1.0;
}
// fbm whose finest octaves fade out once they are smaller than a pixel
fn soil_fbm(p: vec2<f32>, octaves: i32, scale_m: f32, pixel_m: f32) -> f32 {
    var s = 0.0;
    var a = 0.5;
    var q = p;
    var size = scale_m;
    for (var i = 0; i < octaves; i = i + 1) {
        let keep = smoothstep(pixel_m * 1.0, pixel_m * 2.5, size);
        s = s + a * soil_vn(q) * keep;
        q = mat2x2<f32>(1.6, 1.2, -1.2, 1.6) * q + vec2<f32>(5.3, 1.7);
        a = a * 0.5;
        size = size * 0.5;
    }
    return s;
}
fn soil_luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// Worley cell search: nearest feature point. Returns (distance, cell id hash, dx, dy) where
// (dx, dy) is the offset from the feature point, in cell units.
fn soil_cells(p: vec2<f32>, jitter: f32) -> vec4<f32> {
    let i = floor(p);
    let f = fract(p);
    var best = 8.0;
    var id = 0.0;
    var off = vec2<f32>(0.0);
    for (var y = -1; y <= 1; y = y + 1) {
        for (var x = -1; x <= 1; x = x + 1) {
            let g = vec2<f32>(f32(x), f32(y));
            let o = 0.5 + (soil_h22(i + g) - 0.5) * jitter;
            let r = g + o - f;
            let d = dot(r, r);
            if (d < best) {
                best = d;
                id = soil_h12(i + g + 17.0);
                off = -r;
            }
        }
    }
    return vec4<f32>(sqrt(best), id, off);
}

// ---------------------------------------------------------------- colours of the horizons
// dry Munsell chips (horizon.rs) in linear light
const SOIL_MOSS_DRY = vec3<f32>(0.188, 0.181, 0.042);
const SOIL_LITTER = vec3<f32>(0.250, 0.138, 0.073);
const SOIL_HUMUS = vec3<f32>(0.060, 0.042, 0.028);
const SOIL_TOPSOIL = vec3<f32>(0.159, 0.100, 0.055);
const SOIL_SUBSOIL = vec3<f32>(0.342, 0.175, 0.065);

// ---------------------------------------------------------------- moss
// A feather-moss mat: cushions a few centimetres across, each a dome of shoots; the shoot
// tips make a fine fuzz. x = height (m), y = how near the tip (0 base .. 1 tip), z = cushion id
fn soil_moss_field(xz: vec2<f32>, depth: f32, loft: f32, pixel_m: f32) -> vec3<f32> {
    let warp = vec2<f32>(soil_vn(xz * 31.0), soil_vn(xz * 29.0 + 7.0)) * 0.35;
    let kinds = soil_moss_kinds(xz);
    let c = soil_cells(xz * mix(22.0, 11.0, kinds.y) + warp, 0.9);
    let dome = pow(max(0.0, 1.0 - c.x * c.x * 0.75), mix(0.35, 0.6, kinds.y));
    // hummocks a hand across, cushions a thumb across, shoot tips a few millimetres
    let hummock = 0.5 + 0.5 * soil_vn(xz * 7.0 + 3.0) * 0.7 + 0.15 * soil_vn(xz * 15.0);
    // feather-moss shoots lie combed one way in each cushion: stretch the fine noise along it
    let ang = c.y * 6.2831;
    let dir = vec2<f32>(cos(ang), sin(ang));
    let comb = vec2<f32>(dot(xz, dir) * 380.0, dot(xz, vec2<f32>(-dir.y, dir.x)) * 1300.0);
    let fuzz = 0.6 * soil_fbm(comb, 3, 0.0009, pixel_m) + 0.4 * soil_fbm(xz * 900.0, 2, 0.0011, pixel_m);
    let tufts = soil_fbm(xz * 240.0 + 11.0, 3, 0.004, pixel_m);
    let crushed = mix(0.40, 1.0, loft);
    let h = depth * crushed * (0.30 + 0.25 * dome + 0.55 * hummock) + 0.0016 * fuzz + 0.0022 * tufts * crushed;
    let tip = clamp(0.30 + 0.35 * dome + 0.25 * hummock + 0.9 * fuzz + 0.35 * tufts, 0.0, 1.0);
    return vec3<f32>(h, tip, c.y);
}
// Which moss grows here (weights): feather moss, pale cushion moss, dark haircap moss, old brown
fn soil_moss_kinds(xz: vec2<f32>) -> vec4<f32> {
    let a = smoothstep(0.15, 0.45, soil_vn(xz * 1.4 + 21.0));
    let b = smoothstep(0.20, 0.50, soil_vn(xz * 1.7 + 37.0)) * (1.0 - a);
    let c = smoothstep(0.30, 0.60, soil_vn(xz * 2.2 + 53.0)) * (1.0 - a) * (1.0 - b);
    return vec4<f32>(max(0.0, 1.0 - a - b - c), a, b, c);
}
fn soil_moss_colour(xz: vec2<f32>, m: vec3<f32>, loft: f32) -> vec3<f32> {
    let k = soil_moss_kinds(xz);
    // feather moss: deep green to olive and golden, drifting over tens of centimetres
    let drift = 0.5 + 0.5 * (0.7 * soil_vn(xz * 2.2 + 5.0) + 0.3 * soil_vn(xz * 6.0));
    var feather = mix(vec3<f32>(0.040, 0.080, 0.016), vec3<f32>(0.075, 0.082, 0.022), smoothstep(0.2, 0.8, drift));
    feather = mix(feather, vec3<f32>(0.115, 0.100, 0.026), smoothstep(0.78, 1.0, drift) * 0.8);
    // cushion moss: pale, grey-blue green
    let cushion = vec3<f32>(0.085, 0.115, 0.060);
    // haircap moss: dark, nearly black-green with star tips
    let haircap = vec3<f32>(0.020, 0.042, 0.012);
    // old and dying: rusty brown
    let old = vec3<f32>(0.080, 0.050, 0.020);
    var c = feather * k.x + cushion * k.y + haircap * k.z + old * k.w;
    c = c * (0.85 + 0.30 * m.z);
    // tips are lighter and yellower, the base is dark and brown
    c = mix(c * vec3<f32>(0.40, 0.33, 0.30), c * vec3<f32>(1.25, 1.22, 1.05), m.y);
    // a crushed mat shows its darker stems
    c = c * mix(0.6, 1.0, loft);
    return c;
}

// ---------------------------------------------------------------- leaf litter
// Fallen leaves in three layers, each cell holding one leaf of random size, turn and colour.
// Returns (height m, leaf id or -1 for the gap, local u along the leaf, local v across).
fn soil_leaf(xz: vec2<f32>, layer: f32, scale: f32) -> vec4<f32> {
    let p = xz * scale + vec2<f32>(layer * 13.7, layer * 7.3);
    let i = floor(p);
    var best = vec4<f32>(-1.0, -1.0, 0.0, 0.0);
    for (var y = -1; y <= 1; y = y + 1) {
        for (var x = -1; x <= 1; x = x + 1) {
            let g = i + vec2<f32>(f32(x), f32(y));
            let r = soil_h32(g + layer * 31.0);
            let centre = g + 0.5 + (r.xy - 0.5) * 0.9;
            let a = r.z * 6.2831;
            let d = p - centre;
            let u = d.x * cos(a) + d.y * sin(a);
            let v = -d.x * sin(a) + d.y * cos(a);
            let kind = soil_h12(g + 9.7 + layer);
            let size = 0.55 + 0.5 * soil_h12(g + 3.1 + layer);
            // beech/oak ovate, narrow willow-like, round birch-like
            var aspect = 0.40 + 0.12 * r.x;
            if (kind < 0.18) { aspect = 0.20; } else if (kind > 0.82) { aspect = 0.62; }
            let uu = u / size;
            let vv = v / (size * aspect);
            let along = clamp(uu, -1.0, 1.0);
            let width = sqrt(max(0.0, 1.0 - along * along)) * (1.0 - 0.35 * smoothstep(0.0, 1.0, along));
            let edge = width - abs(vv);
            let lobes = select(0.06 * sin(uu * 14.0 + r.y * 6.0), 0.11 * abs(sin(uu * 9.0 + r.y * 6.0)) - 0.05, kind > 0.45 && kind < 0.62) * width;
            let stalk = select(0.0, 1.0, uu < -1.0 && uu > -1.25 && abs(vv) < 0.05);
            if (edge + lobes > 0.0 || stalk > 0.0) {
                // dry leaves cup along the midrib, curl up at the rim and lift at the tip
                let across = abs(vv) / max(width, 0.05);
                let rim = 1.0 - clamp((edge + lobes) * 4.0, 0.0, 1.0);
                let curl = (0.0025 * across * across + 0.0022 * rim + 0.0016 * along * along) * (0.6 + 0.8 * r.y);
                let h = layer * 0.0026 + curl + 0.0007;
                if (h > best.x) {
                    best = vec4<f32>(h, soil_h12(g + layer * 5.0), uu, vv / max(width, 0.05));
                }
            }
        }
    }
    return best;
}
// The top leaf over the point (or -1 where the humus shows through), its height and colour.
fn soil_litter_field(xz: vec2<f32>, depth: f32) -> vec4<f32> {
    var top = vec4<f32>(-1.0, -1.0, 0.0, 0.0);
    // more layers where the litter is deeper; a thin scatter leaves gaps
    let layers = clamp(depth / 0.007, 1.0, 4.0);
    let cover = clamp(depth / 0.005, 0.12, 1.0);
    for (var l = 0; l < 4; l = l + 1) {
        let fl = f32(l);
        if (fl >= layers) { break; }
        let leaf = soil_leaf(xz, fl, 19.0 + 4.0 * fl);
        let keep = soil_h12(vec2<f32>(leaf.y * 917.0, fl)) < cover;
        if (leaf.y >= 0.0 && keep && leaf.x > top.x) { top = leaf; }
    }
    return top;
}
fn soil_leaf_colour(leaf: vec4<f32>, xz: vec2<f32>, pixel_m: f32) -> vec3<f32> {
    let id = leaf.y;
    // beech tan, oak brown, rust, grey decayed, a few late yellow ones, some near black
    let tan = vec3<f32>(0.230, 0.140, 0.075);
    let oak = vec3<f32>(0.150, 0.090, 0.050);
    let rust = vec3<f32>(0.190, 0.085, 0.040);
    let grey = vec3<f32>(0.110, 0.090, 0.072);
    let yellow = vec3<f32>(0.270, 0.190, 0.070);
    let dark = vec3<f32>(0.055, 0.040, 0.028);
    var c = tan;
    if (id < 0.26) { c = oak; } else if (id < 0.34) { c = rust; } else if (id < 0.62) { c = grey; } else if (id < 0.66) { c = yellow; } else if (id < 0.84) { c = dark; }
    // midrib and side veins, lighter; blotches of decay, darker
    let u = leaf.z;
    let v = leaf.w;
    let rib = smoothstep(0.06, 0.0, abs(v)) * smoothstep(1.0, 0.6, u);
    let side = smoothstep(0.08, 0.0, abs(fract((u - abs(v) * 0.7) * 6.0) - 0.5) - 0.42) * smoothstep(0.9, 0.2, abs(v));
    let fine = smoothstep(pixel_m * 2.0, pixel_m * 5.0, 0.002);
    c = c * (1.0 + (0.45 * rib + 0.18 * side) * fine);
    let rot = soil_fbm(xz * 140.0 + id * 40.0, 3, 0.007, pixel_m);
    c = c * (0.78 + 0.35 * rot) * (1.0 - 0.45 * smoothstep(0.35, 0.8, rot + 0.3 * id));
    return c;
}

// ---------------------------------------------------------------- crumbs and clods
// Mineral soil and humus break into crumbs and clods: x = height (m), y = clod id, z = edge
fn soil_clods(xz: vec2<f32>, size_m: f32, relief: f32, pixel_m: f32) -> vec3<f32> {
    let warp = vec2<f32>(soil_vn(xz * 40.0), soil_vn(xz * 43.0 + 5.0)) * 0.3;
    let c = soil_cells(xz / size_m + warp, 0.95);
    let dome = sqrt(max(0.0, 1.0 - c.x * c.x * 1.1));
    let crumbs = soil_cells(xz / (size_m * 0.28) + 3.0, 1.0);
    let fine = soil_fbm(xz * 700.0, 3, 0.0014, pixel_m);
    let h = relief * (0.55 * dome + 0.25 * sqrt(max(0.0, 1.0 - crumbs.x * crumbs.x)) + 0.12 * fine);
    return vec3<f32>(h, c.y, 1.0 - dome);
}

// ---------------------------------------------------------------- what lies on bare soil
// Pebbles and grit, and roots running across: x = height (m), y = 0 soil / 1 pebble / 2 root,
// z = id
fn soil_bits(xz: vec2<f32>) -> vec3<f32> {
    var out = vec3<f32>(0.0, 0.0, 0.0);
    // roots: long, gently wandering ridges a finger thick
    let w = vec2<f32>(soil_vn(xz * 2.1), soil_vn(xz * 2.3 + 4.0)) * 0.35;
    let line = abs(soil_vn((xz + w) * vec2<f32>(0.9, 3.6) + 17.0));
    let present = smoothstep(0.15, 0.45, soil_vn(xz * 0.8 + 3.0));
    let root = smoothstep(0.035, 0.0, line) * present;
    if (root > 0.0) {
        out = vec3<f32>(0.009 * sqrt(root), 2.0, 0.5);
    }
    // pebbles: a few per hand's breadth, half sunk
    let c = soil_cells(xz * 34.0 + 2.0, 1.0);
    let has = soil_h12(vec2<f32>(c.y * 311.0, 2.0));
    if (has < 0.12) {
        let r = 0.22 + 0.2 * has / 0.12;
        let dome = sqrt(max(0.0, 1.0 - (c.x / r) * (c.x / r)));
        let h = dome * (0.003 + 0.005 * has / 0.12);
        if (dome > 0.0 && h > out.x) { out = vec3<f32>(h, 1.0, c.y); }
    }
    // grit: tiny stones a millimetre or two
    let g = soil_cells(xz * 260.0, 1.0);
    if (soil_h12(vec2<f32>(g.y * 97.0, 5.0)) < 0.18) {
        let dome = sqrt(max(0.0, 1.0 - (g.x / 0.35) * (g.x / 0.35)));
        let h = dome * 0.0012;
        if (dome > 0.0 && h > out.x) { out = vec3<f32>(h, 1.0, g.y); }
    }
    return out;
}

// ---------------------------------------------------------------- stone
fn soil_stone_colour(xz: vec2<f32>, pixel_m: f32) -> vec3<f32> {
    let n = soil_fbm(xz * 30.0, 5, 0.03, pixel_m);
    var c = mix(vec3<f32>(0.115, 0.108, 0.098), vec3<f32>(0.20, 0.19, 0.17), 0.5 + 0.5 * n);
    // lichen crusts: pale grey-green rosettes
    let lichen = soil_cells(xz * 60.0 + 4.0, 1.0);
    let crust = smoothstep(0.45, 0.25, lichen.x) * step(0.7, lichen.y) * smoothstep(0.0, 0.4, soil_vn(xz * 8.0));
    c = mix(c, vec3<f32>(0.24, 0.25, 0.21), crust * 0.6);
    return c;
}

// ---------------------------------------------------------------- the surface
// Micro height of the surface above the mean (m). Cheap enough to bake or ray-march.
// A few leaves lie on top of the moss: (height above the moss, leaf id or -1, u, v)
fn soil_leaf_on_moss(xz: vec2<f32>) -> vec4<f32> {
    let leaf = soil_leaf(xz, 6.0, 13.0);
    if (leaf.y < 0.0 || leaf.y < 0.84 && leaf.y > 0.62 || soil_h12(vec2<f32>(leaf.y * 517.0, 6.0)) > 0.10) {
        return vec4<f32>(0.0, -1.0, 0.0, 0.0);
    }
    return vec4<f32>(leaf.x - 6.0 * 0.0016 + 0.002, leaf.y, leaf.z, leaf.w);
}

fn soil_relief(xz: vec2<f32>, mix_: SoilMix, pixel_m: f32) -> f32 {
    var h = 0.0;
    if (mix_.moss > 0.0) {
        let mm = soil_moss_field(xz, mix_.moss_depth, mix_.loft, pixel_m).x;
        let on = soil_leaf_on_moss(xz);
        h = h + mix_.moss * select(mm, max(mm, mix_.moss_depth * 0.75 * mix_.loft + on.x), on.y >= 0.0);
    }
    if (mix_.litter > 0.0) {
        let leaf = soil_litter_field(xz, mix_.litter_depth);
        h = h + mix_.litter * max(leaf.x, 0.0);
    }
    let crumb = mix_.humus * 0.0025 + mix_.topsoil * 0.004 + mix_.subsoil * 0.003 + mix_.turned * 0.030;
    if (crumb > 0.0) {
        let size = mix(0.012, 0.020, mix_.turned);
        h = h + soil_clods(xz, size, crumb / max(mix_.humus + mix_.topsoil + mix_.subsoil + mix_.turned, 0.001), pixel_m).x
            * (mix_.humus + mix_.topsoil + mix_.subsoil + mix_.turned);
    }
    let bare = mix_.humus + mix_.topsoil;
    if (bare > 0.0) {
        h = h + bare * soil_bits(xz).x;
    }
    if (mix_.stone > 0.0) {
        h = h + mix_.stone * 0.0012 * soil_fbm(xz * 60.0, 4, 0.016, pixel_m);
    }
    return h;
}

// Colour and the rest at a point. `n` is the geometric normal of the surface under the relief.
fn soil_look(p: vec3<f32>, n: vec3<f32>, mix_: SoilMix, pixel_m: f32) -> SoilSurface {
    var s: SoilSurface;
    let xz = p.xz;
    var albedo = vec3<f32>(0.0);
    var rough = 0.0;
    var transmit = 0.0;
    var sheen = 0.0;
    var cavity = 1.0;
    var wsum = 0.0;

    if (mix_.moss > 0.0) {
        let m = soil_moss_field(xz, mix_.moss_depth, mix_.loft, pixel_m);
        let on = soil_leaf_on_moss(xz);
        let leafy = select(0.0, 1.0, on.y >= 0.0 && mix_.moss_depth * 0.75 * mix_.loft + on.x > m.x);
        albedo = albedo + mix_.moss * mix(soil_moss_colour(xz, m, mix_.loft), soil_leaf_colour(on, xz, pixel_m), leafy);
        rough = rough + mix_.moss * mix(0.85, 0.7, leafy);
        transmit = transmit + mix_.moss * mix((0.35 + 0.45 * m.y) * mix_.loft, 0.12, leafy);
        sheen = sheen + mix_.moss * (0.25 + 0.6 * m.y) * (1.0 - leafy);
        cavity = cavity - mix_.moss * (1.0 - m.y) * 0.55 * (1.0 - leafy);
        wsum = wsum + mix_.moss;
    }
    if (mix_.litter > 0.0) {
        let leaf = soil_litter_field(xz, mix_.litter_depth);
        var c: vec3<f32>;
        if (leaf.y < 0.0) {
            // between the leaves: crumbled leaf bits and humus in shadow
            let bits = soil_fbm(xz * 300.0, 3, 0.003, pixel_m);
            c = mix(SOIL_HUMUS, SOIL_LITTER * 0.55, 0.45 + 0.4 * bits);
            cavity = cavity - mix_.litter * 0.25;
        } else {
            c = soil_leaf_colour(leaf, xz, pixel_m);
            // leaves under others sit in their shadow
            cavity = cavity - mix_.litter * clamp(0.30 - leaf.x * 40.0, 0.0, 0.30);
            transmit = transmit + mix_.litter * 0.12;
        }
        albedo = albedo + mix_.litter * c;
        rough = rough + mix_.litter * 0.72;
        wsum = wsum + mix_.litter;
    }
    let mineral = mix_.humus + mix_.topsoil + mix_.subsoil + mix_.turned;
    if (mineral > 0.0) {
        let clod = soil_clods(xz, mix(0.012, 0.020, mix_.turned), 1.0, pixel_m);
        var c = (mix_.humus * SOIL_HUMUS + mix_.topsoil * SOIL_TOPSOIL + mix_.subsoil * SOIL_SUBSOIL) / max(mineral, 0.0001);
        if (mix_.turned > 0.0) {
            // every clod came from one layer: dark humus, brown topsoil, yellowish subsoil, a
            // torn bit of moss
            let pick = fract(clod.y * 7.31);
            var dug = SOIL_TOPSOIL;
            if (pick < 0.02 + 0.05 * mix_.organic) { dug = vec3<f32>(0.05, 0.075, 0.02); }
            else if (pick < 0.15 + 0.45 * mix_.organic) { dug = SOIL_HUMUS * 1.2; }
            else if (pick > 0.70) { dug = SOIL_SUBSOIL * 0.85; }
            // crumbs between the clods are a mix of everything
            let crumbs = mix(SOIL_TOPSOIL, SOIL_HUMUS, 0.5 * mix_.organic + 0.25);
            // mixed by the spade: clods keep only a hint of their layer, crumbs fill between
            dug = mix(crumbs, dug, 0.45);
            dug = mix(dug, crumbs * (0.8 + 0.4 * soil_vn(xz * 400.0)), smoothstep(0.30, 0.70, clod.z));
            // pale roots torn out with it
            let wr = abs(soil_vn(xz * vec2<f32>(9.0, 55.0) + clod.y * 9.0));
            dug = mix(dug, vec3<f32>(0.30, 0.22, 0.15), smoothstep(0.04, 0.0, wr) * step(0.6, fract(clod.y * 3.7)) * 0.8);
            c = mix(c, dug, mix_.turned / mineral);
        }
        let bare = (mix_.humus + mix_.topsoil) / mineral * smoothstep(0.6, 0.85, n.y);
        if (bare > 0.0) {
            let bit = soil_bits(xz);
            // damp patches: darker blotches where water lies longer
            let damp = smoothstep(0.1, 0.5, soil_vn(xz * 3.0 + 8.0));
            c = c * mix(1.0, 0.72, damp * bare);
            if (bit.y > 1.5) {
                c = mix(c, vec3<f32>(0.11, 0.075, 0.05) * (0.8 + 0.4 * soil_vn(xz * vec2<f32>(40.0, 300.0))), bare);
            } else if (bit.y > 0.5) {
                let tint = soil_h32(vec2<f32>(bit.z * 91.0, 1.0));
                let stone = mix(vec3<f32>(0.07, 0.065, 0.058), vec3<f32>(0.19, 0.17, 0.14), tint.x) * vec3<f32>(1.0, 0.95 + 0.1 * tint.y, 0.9 + 0.1 * tint.z);
                c = mix(c, stone, bare);
            }
        }
        // each clod a little different; crumbs lighter where they dried on top
        let jit = 0.82 + 0.36 * clod.y;
        let speck = soil_fbm(xz * 500.0 + 2.0, 3, 0.002, pixel_m);
        c = c * jit * (0.9 + 0.25 * speck);
        // fine roots and pale sand grains catch the light in mineral soil
        let roots = smoothstep(0.035, 0.0, abs(soil_vn(xz * vec2<f32>(18.0, 140.0) + 3.0))) * smoothstep(0.2, 0.6, soil_vn(xz * 9.0));
        c = mix(c, vec3<f32>(0.32, 0.25, 0.17), roots * 0.5 * (mix_.topsoil + mix_.humus) / mineral * smoothstep(0.004, 0.001, pixel_m));
        let grains = 0.45 * step(0.993, soil_h12(floor(xz * 900.0))) * smoothstep(0.003, 0.0008, pixel_m);
        c = mix(c, vec3<f32>(0.30, 0.28, 0.25), grains * (mix_.topsoil + mix_.subsoil + mix_.turned) / mineral);
        albedo = albedo + mineral * c;
        rough = rough + mineral * mix(0.92, 0.8, mix_.humus / mineral);
        cavity = cavity - mineral * clod.z * 0.5;
        wsum = wsum + mineral;
    }
    if (mix_.stone > 0.0) {
        var c = soil_stone_colour(xz, pixel_m);
        // moss climbs onto the tops of stones
        let up = smoothstep(0.55, 0.9, n.y);
        let patch_ = smoothstep(0.1, 0.5, soil_vn(xz * 9.0 + 2.0) + 0.3 * up);
        let mm = soil_moss_field(xz, 0.008, 1.0, pixel_m);
        c = mix(c, soil_moss_colour(xz, mm, 1.0), up * patch_);
        albedo = albedo + mix_.stone * c;
        rough = rough + mix_.stone * mix(0.6, 0.85, up * patch_);
        transmit = transmit + mix_.stone * up * patch_ * 0.4;
        wsum = wsum + mix_.stone;
    }
    let w = max(wsum, 0.0001);
    s.albedo = albedo / w;
    s.rough = rough / w;
    s.transmit = transmit / w;
    s.transmit_c = vec3<f32>(0.55, 0.75, 0.12);
    s.sheen = sheen / w;
    s.cavity = clamp(cavity, 0.15, 1.0);
    s.moss = mix_.moss / w;

    // normal from the relief, by differences over a footprint no smaller than a pixel
    let e = max(pixel_m * 0.75, 0.0004);
    let h0 = soil_relief(xz, mix_, pixel_m);
    let hx = soil_relief(xz + vec2<f32>(e, 0.0), mix_, pixel_m);
    let hz = soil_relief(xz + vec2<f32>(0.0, e), mix_, pixel_m);
    let g = vec2<f32>(hx - h0, hz - h0) / e;
    // tilt the geometric normal by the slope of the relief, in the surface's own frame
    let t = normalize(cross(n, vec3<f32>(0.0, 0.0, 1.0)) + vec3<f32>(1e-5, 0.0, 0.0));
    let b = cross(t, n);
    let up = abs(n.y);
    s.normal = normalize(n - (t * g.x + b * g.y) * up);
    s.height = h0;
    return s;
}

// ---------------------------------------------------------------- with no field at all
// For terrain meshes that only know where they are: the layers are chosen from the world the way
// foreplay-soil's Soil::forest chooses them. Moss on stable, gentle, raised ground; leaves drift
// into hollows; steep banks show humus and topsoil. `wet_chart` (0..1) is how damp the spot
// is on the whole (moss wants it damp); pass 0.5 if unknown.
fn soil_forest_mix(p: vec3<f32>, n: vec3<f32>, wet_chart: f32) -> SoilMix {
    var m: SoilMix;
    let xz = p.xz;
    let chart = 0.55 * soil_vn(xz * 0.7) + 0.30 * soil_vn(xz * 2.3 + 4.0) + 0.15 * soil_vn(xz * 7.0 + 9.0);
    let flat = smoothstep(0.55, 0.9, n.y);
    let steep = 1.0 - smoothstep(0.45, 0.75, n.y);
    let moss = smoothstep(0.0, 0.3, chart + 0.35 * (wet_chart - 0.5)) * flat;
    let leaves = 0.5 + 0.5 * soil_vn(xz * 1.6 + 2.0);
    let bare = steep * smoothstep(-0.2, 0.3, soil_vn(xz * 1.3 + 7.0));
    m.moss = moss * (1.0 - bare);
    m.litter = (1.0 - m.moss) * (1.0 - bare) * smoothstep(0.0, 0.25, leaves + 0.2);
    let rest = max(0.0, 1.0 - m.moss - m.litter);
    let deep = smoothstep(0.0, 0.6, soil_vn(xz * 2.0 + 1.0) * 0.5 + 0.5);
    m.humus = rest * (1.0 - deep * steep);
    m.topsoil = rest * deep * steep;
    m.subsoil = 0.0;
    m.turned = 0.0;
    m.stone = 0.0;
    m.moss_depth = 0.012 + 0.024 * (0.5 + 0.5 * soil_vn(xz * 9.0));
    m.litter_depth = 0.008 + 0.03 * leaves;
    m.organic = 0.7;
    m.loft = 1.0;
    return m;
}
fn soil_forest_floor(p: vec3<f32>, n: vec3<f32>, pixel_m: f32, wet_chart: f32) -> SoilSurface {
    return soil_look(p, n, soil_forest_mix(p, n, wet_chart), pixel_m);
}
