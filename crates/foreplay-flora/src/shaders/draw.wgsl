// SPDX-License-Identifier: MPL-2.0
// Flora drawing: leaves, bark, impostors, terrain, sky, rain / snow / falling
// leaves. Vertex pulling from storage buffers; per-draw bucket info comes in
// through a dynamic uniform.

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> vis: array<vec2<u32>>;

@group(1) @binding(0) var<storage, read> archs: array<Arch>;
@group(1) @binding(1) var<storage, read> trees: array<Tree>;
@group(1) @binding(2) var<storage, read> leaves: array<Leaf>;
@group(1) @binding(3) var<storage, read> bark: array<BarkV>;
@group(1) @binding(4) var<storage, read> bark_idx: array<u32>;
@group(1) @binding(5) var height_tex: texture_2d<f32>;
@group(1) @binding(6) var canopy_tex: texture_2d<f32>;
@group(1) @binding(7) var imp_leaf_a: texture_2d_array<f32>;
@group(1) @binding(8) var imp_leaf_b: texture_2d_array<f32>;
@group(1) @binding(9) var imp_bark_a: texture_2d_array<f32>;
@group(1) @binding(10) var imp_bark_b: texture_2d_array<f32>;
@group(1) @binding(11) var lin: sampler;
@group(1) @binding(12) var<storage, read> leaf_omms: array<LeafCardOmmGrid>;
@group(1) @binding(13) var<uniform> flora_dyn: FloraDynamicState;
@group(1) @binding(14) var scans: texture_2d_array<f32>;
@group(1) @binding(15) var tile: sampler;
// rock archetype meshes (2 vec4 per vertex), then this frame's instances
@group(1) @binding(16) var<storage, read> rock_data: array<vec4<f32>>;

// ---------------------------------------------------------------------
// Measured surfaces (CC0 photo scans, materials.rs). Layer pairs:
// albedo+roughness, then OpenGL normal. 0 ground, 2 bark, 4 rock, 6 litter.
// Triplanar projection after Threadline's weathered_stone.wgsl.
struct Scan {
    albedo: vec3<f32>,
    rough: f32,
    bump: vec3<f32>, // world-space normal offset
    lum: f32,        // a height proxy for blending
    shadow: f32,     // relief self-shadow toward the sun (1 = lit)
};

fn scan_tri(layer: i32, p: vec3<f32>, n: vec3<f32>) -> Scan {
    var s: Scan;
    let dx = dpdx(p);
    let dy = dpdy(p);
    let b = n * n;
    let w4 = b * b;
    let w = w4 / max(dot(w4, vec3<f32>(1.0)), 1e-5);
    var a = vec4<f32>(0.0);
    var bump = vec3<f32>(0.0);
    if (w.x > 0.002) {
        a += w.x * textureSampleGrad(scans, tile, p.zy, layer, dx.zy, dy.zy);
        let m = textureSampleGrad(scans, tile, p.zy, layer + 1, dx.zy, dy.zy);
        bump += w.x * vec3<f32>(0.0, 0.5 - m.y, m.x - 0.5) * sign(n.x);
    }
    if (w.y > 0.002) {
        a += w.y * textureSampleGrad(scans, tile, p.xz, layer, dx.xz, dy.xz);
        let m = textureSampleGrad(scans, tile, p.xz, layer + 1, dx.xz, dy.xz);
        bump += w.y * vec3<f32>(m.x - 0.5, 0.0, 0.5 - m.y);
    }
    if (w.z > 0.002) {
        a += w.z * textureSampleGrad(scans, tile, p.xy, layer, dx.xy, dy.xy);
        let m = textureSampleGrad(scans, tile, p.xy, layer + 1, dx.xy, dy.xy);
        bump += w.z * vec3<f32>(m.x - 0.5, 0.5 - m.y, 0.0) * sign(n.z);
    }
    s.albedo = pow(a.rgb, vec3<f32>(2.2));
    s.rough = a.a;
    s.bump = bump * 2.0;
    s.lum = dot(a.rgb, vec3<f32>(0.26, 0.63, 0.11));
    s.shadow = 1.0;
    return s;
}

// ---------------------------------------------------------------------
// Relief: parallax occlusion mapping on grown materials. The normal layer's
// alpha is height (1 = top, the geometric surface); frame.relief holds each
// material's real height range in uv units (metres of relief / metres of
// tile), so the ray dives by true depth at any mapping scale. Linear march,
// binary-search refinement, then a soft self-shadow march toward the sun.
// Steps fade with distance and the effect is off past RELIEF_FAR.
const RELIEF_NEAR: f32 = 2.5;
const RELIEF_FAR: f32 = 7.0;
const RELIEF_MAX_STEPS: i32 = 24;

struct Pom {
    uv: vec2<f32>,
    shadow: f32,
};

// 0..1 relief strength at a point: full near, none past RELIEF_FAR.
fn relief_fade(wp: vec3<f32>) -> f32 {
    return 1.0 - smoothstep(RELIEF_NEAR, RELIEF_FAR, distance(wp, frame.cam_pos.xyz));
}

fn relief_depth(nlayer: i32, uv: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>) -> f32 {
    return 1.0 - textureSampleGrad(scans, tile, uv, nlayer, dx, dy).a;
}

// nlayer: the normal layer. view: uv shift as the ray goes from the top to
// full depth. sun: uv shift per full depth climbing toward the sun (zero
// vector = no shadow march). steps: linear steps (0 = off).
fn pom(nlayer: i32, uv0: vec2<f32>, view: vec2<f32>, sun: vec2<f32>, steps: i32, dx: vec2<f32>, dy: vec2<f32>) -> Pom {
    var o: Pom;
    o.uv = uv0;
    o.shadow = 1.0;
    if (steps <= 0) {
        return o;
    }
    let dz = 1.0 / f32(steps);
    var lo = 0.0;
    var hi = 0.0;
    var hit = false;
    for (var i = 1; i <= RELIEF_MAX_STEPS; i++) {
        if (i > steps) {
            break;
        }
        let d = f32(i) * dz;
        if (d >= relief_depth(nlayer, uv0 + view * d, dx, dy)) {
            lo = d - dz;
            hi = d;
            hit = true;
            break;
        }
    }
    if (!hit) {
        lo = 1.0;
        hi = 1.0;
    }
    // the surface sits between lo (above) and hi (below): halve five times
    for (var j = 0; j < 5; j++) {
        let m = (lo + hi) * 0.5;
        if (m >= relief_depth(nlayer, uv0 + view * m, dx, dy)) {
            hi = m;
        } else {
            lo = m;
        }
    }
    let dh = (lo + hi) * 0.5;
    o.uv = uv0 + view * dh;
    // self-shadow: climb from the hit toward the sun; anything above the ray
    // occludes, softer the further along it is
    if (dot(sun, sun) > 0.0 && dh > 0.004) {
        var occ = 0.0;
        let n = 8;
        for (var k = 1; k <= n; k++) {
            let t = dh * f32(k) / f32(n);
            let ray = dh - t;
            let surf = relief_depth(nlayer, o.uv + sun * t, dx, dy);
            occ = max(occ, (ray - surf) * (1.0 - f32(k - 1) / f32(n)));
        }
        o.shadow = 1.0 - clamp(occ * 10.0, 0.0, 1.0);
    }
    return o;
}

fn pom_steps(vn: f32, fade: f32) -> i32 {
    // more steps at grazing angles, fewer with distance
    return i32(ceil(mix(6.0, f32(RELIEF_MAX_STEPS), 1.0 - vn) * fade));
}

// Triplanar plane: the plane's uv axes are world axes, so a world shift maps
// to uv one to one (times the mapping scale, which cancels against depth).
// The relief sits along the true surface normal: vt/lt are the view / sun
// shifts along the surface (per unit depth) projected onto the plane's
// (u, v); vn/ln their components along the surface normal. Using the plane
// axis instead blows the shift up on faces the plane sees edge-on.
fn pom_plane(nlayer: i32, uv: vec2<f32>, vt: vec2<f32>, vn_raw: f32, lt: vec2<f32>, ln: f32, depth: f32, fade: f32, dx: vec2<f32>, dy: vec2<f32>) -> Pom {
    if (depth <= 0.0 || fade <= 0.0) {
        var o: Pom;
        o.uv = uv;
        o.shadow = 1.0;
        return o;
    }
    let vn = max(vn_raw, 0.3);
    var sun = vec2<f32>(0.0);
    if (ln > 0.05) {
        sun = lt / ln * depth;
    }
    return pom(nlayer, uv, -vt / vn * depth, sun, pom_steps(vn, fade), dx, dy);
}

// scan_tri with relief at world point wp (p is its scaled texture-space
// position): `depth_uv` is frame.relief for this surface.
fn scan_tri_relief(layer: i32, p: vec3<f32>, wp: vec3<f32>, n: vec3<f32>, depth_uv: f32) -> Scan {
    // derivatives first: they need uniform control flow
    let dx = dpdx(p);
    let dy = dpdy(p);
    let fade = relief_fade(wp);
    var s: Scan;
    let depth = depth_uv * fade;
    let v0 = normalize(frame.cam_pos.xyz - wp);
    let l0 = frame.sun_dir.xyz;
    let vn = dot(v0, n);
    let ln = dot(l0, n);
    let v = v0 - n * vn; // tangential parts, along the surface
    let l = l0 - n * ln;
    let b = n * n;
    let w4 = b * b;
    let w = w4 / max(dot(w4, vec3<f32>(1.0)), 1e-5);
    var a = vec4<f32>(0.0);
    var bump = vec3<f32>(0.0);
    var shadow = 0.0;
    let sg = sign(n);
    if (w.x > 0.002) {
        var uv = p.zy;
        var sh = 1.0;
        if (w.x > 0.2) {
            let r = pom_plane(layer + 1, uv, v.zy, vn, l.zy, ln, depth, fade, dx.zy, dy.zy);
            uv = r.uv;
            sh = r.shadow;
        }
        a += w.x * textureSampleGrad(scans, tile, uv, layer, dx.zy, dy.zy);
        let m = textureSampleGrad(scans, tile, uv, layer + 1, dx.zy, dy.zy);
        bump += w.x * vec3<f32>(0.0, 0.5 - m.y, m.x - 0.5) * sg.x;
        shadow += w.x * sh;
    }
    if (w.y > 0.002) {
        var uv = p.xz;
        var sh = 1.0;
        if (w.y > 0.2) {
            let r = pom_plane(layer + 1, uv, v.xz, vn, l.xz, ln, depth, fade, dx.xz, dy.xz);
            uv = r.uv;
            sh = r.shadow;
        }
        a += w.y * textureSampleGrad(scans, tile, uv, layer, dx.xz, dy.xz);
        let m = textureSampleGrad(scans, tile, uv, layer + 1, dx.xz, dy.xz);
        bump += w.y * vec3<f32>(m.x - 0.5, 0.0, 0.5 - m.y);
        shadow += w.y * sh;
    }
    if (w.z > 0.002) {
        var uv = p.xy;
        var sh = 1.0;
        if (w.z > 0.2) {
            let r = pom_plane(layer + 1, uv, v.xy, vn, l.xy, ln, depth, fade, dx.xy, dy.xy);
            uv = r.uv;
            sh = r.shadow;
        }
        a += w.z * textureSampleGrad(scans, tile, uv, layer, dx.xy, dy.xy);
        let m = textureSampleGrad(scans, tile, uv, layer + 1, dx.xy, dy.xy);
        bump += w.z * vec3<f32>(m.x - 0.5, 0.5 - m.y, 0.0) * sg.z;
        shadow += w.z * sh;
    }
    s.albedo = pow(a.rgb, vec3<f32>(2.2));
    s.rough = a.a;
    s.bump = bump * 2.0;
    s.lum = dot(a.rgb, vec3<f32>(0.26, 0.63, 0.11));
    s.shadow = shadow / max(w.x + w.y + w.z, 1e-5);
    return s;
}

// A scan mapped by the surface's own uv (bark: u around, v along), with relief. The uv -> world
// mapping comes from screen derivatives (cotangent frame), so any stretch of
// the mapping is handled; relief depth in metres is depth_uv times the mean
// metres per uv unit.
fn scan_uv_relief(layer: i32, uv: vec2<f32>, wp: vec3<f32>, n: vec3<f32>, t: vec3<f32>, bt: vec3<f32>, depth_uv: f32) -> Scan {
    let dx = dpdx(uv);
    let dy = dpdy(uv);
    let p1 = dpdx(wp);
    let p2 = dpdy(wp);
    let fade = relief_fade(wp);
    var st = uv;
    var shadow = 1.0;
    let cr = cross(p1, p2);
    let area = length(cr);
    if (depth_uv > 0.0 && fade > 0.0 && area > 1e-12) {
        let nf = cr / area;
        // world-space gradients of u and v along the surface
        let gu = (cross(p2, nf) * dx.x + cross(nf, p1) * dy.x) / area;
        let gv = (cross(p2, nf) * dx.y + cross(nf, p1) * dy.y) / area;
        let m_per_uv = inverseSqrt(max(length(gu) * length(gv), 1e-8));
        let depth_m = depth_uv * fade * m_per_uv;
        let v = normalize(frame.cam_pos.xyz - wp);
        let vn = max(dot(v, n), 0.3);
        let vt = v - n * dot(v, n);
        let view = -vec2<f32>(dot(gu, vt), dot(gv, vt)) / vn * depth_m;
        let l = frame.sun_dir.xyz;
        let ln = dot(l, n);
        var sun = vec2<f32>(0.0);
        if (ln > 0.05) {
            let lt = l - n * ln;
            sun = vec2<f32>(dot(gu, lt), dot(gv, lt)) / ln * depth_m;
        }
        let r = pom(layer + 1, uv, view, sun, pom_steps(vn, fade), dx, dy);
        st = r.uv;
        shadow = r.shadow;
    }
    var s: Scan;
    let a = textureSampleGrad(scans, tile, st, layer, dx, dy);
    let m = textureSampleGrad(scans, tile, st, layer + 1, dx, dy).xy - 0.5;
    s.albedo = pow(a.rgb, vec3<f32>(2.2));
    s.rough = a.a;
    s.bump = (t * m.x - bt * m.y) * 2.0;
    s.lum = dot(a.rgb, vec3<f32>(0.26, 0.63, 0.11));
    s.shadow = shadow;
    return s;
}

@group(2) @binding(0) var shadow_tex: texture_depth_2d_array;
@group(2) @binding(1) var shadow_cmp: sampler_comparison;

@group(3) @binding(0) var<uniform> draw: Draw;

const IMP_GRID: f32 = 8.0;

struct MainOut {
    @location(0) hdr: vec4<f32>,
    @location(1) aux: vec4<f32>,
};

struct BakeOut {
    @location(0) a: vec4<f32>,
    @location(1) b: vec4<f32>,
};

fn degenerate() -> vec4<f32> {
    return vec4<f32>(2.0, 2.0, 2.0, 1.0);
}

fn tree_world(t: Tree, a: Arch, local: vec3<f32>) -> vec3<f32> {
    var p = tree_rot(t.yaw, local) * t.scale;
    if (t.fall > 0.0) {
        p = fall_rot(t.fall, t.fall_dir, p);
        // a log lies on the ground, then sinks as it rots
        if (t.state == 2u) {
            p.y += a.trunk_r * t.scale * (0.9 - t.decay * 1.4) - 0.3 * t.scale;
        }
    }
    return vec3<f32>(t.px, t.py, t.pz) + p;
}

fn tree_normal(t: Tree, n: vec3<f32>) -> vec3<f32> {
    return fall_rot(t.fall, t.fall_dir, tree_rot(t.yaw, n));
}

fn shadow_tap(layer: i32, uv: vec2<f32>, z: f32, texel: f32) -> f32 {
    var s = 0.0;
    s += textureSampleCompareLevel(shadow_tex, shadow_cmp, uv + vec2<f32>(-0.5, -0.5) * texel, layer, z);
    s += textureSampleCompareLevel(shadow_tex, shadow_cmp, uv + vec2<f32>(0.5, -0.5) * texel, layer, z);
    s += textureSampleCompareLevel(shadow_tex, shadow_cmp, uv + vec2<f32>(-0.5, 0.5) * texel, layer, z);
    s += textureSampleCompareLevel(shadow_tex, shadow_cmp, uv + vec2<f32>(0.5, 0.5) * texel, layer, z);
    return s * 0.25;
}

fn canopy_at(wp: vec3<f32>) -> f32 {
    let uv = wp.xz / frame.terrain.x + 0.5;
    return textureSampleLevel(canopy_tex, lin, uv, 0.0).r;
}

fn shadow_at(wp: vec3<f32>, n: vec3<f32>) -> f32 {
    if (frame.mode.x != 0u) {
        return 1.0;
    }
    let texel = 1.0 / f32(textureDimensions(shadow_tex).x);
    var p = frame.shadow0 * vec4<f32>(wp + n * 0.04, 1.0);
    var uv = p.xy * vec2<f32>(0.5, -0.5) + 0.5;
    if (all(uv > vec2<f32>(0.02)) && all(uv < vec2<f32>(0.98)) && p.z < 1.0) {
        return shadow_tap(0, uv, p.z - 0.0006, texel);
    }
    p = frame.shadow1 * vec4<f32>(wp + n * 0.25, 1.0);
    uv = p.xy * vec2<f32>(0.5, -0.5) + 0.5;
    if (all(uv > vec2<f32>(0.0)) && all(uv < vec2<f32>(1.0)) && p.z < 1.0) {
        let s = shadow_tap(1, uv, p.z - 0.001, texel);
        let edge = smoothstep(0.85, 1.0, max(abs(uv.x - 0.5), abs(uv.y - 0.5)) * 2.0);
        return mix(s, 1.0 - canopy_at(wp) * 0.75, edge);
    }
    // beyond the cascades: shade from the canopy cover map
    return 1.0 - canopy_at(wp) * 0.75;
}

fn wetness() -> f32 {
    return frame.weather.y;
}

// =====================================================================
// leaves

struct LeafVary {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) wp: vec3<f32>,
    @location(3) col_ao: vec4<f32>,
    @location(4) @interpolate(flat) info: vec4<f32>, // shape, fade, aspect, rank
    @location(5) side: vec3<f32>,
    @location(6) @interpolate(flat) species: u32,
};

@vertex
fn vs_leaf(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> LeafVary {
    var o: LeafVary;
    let v = vis[draw.base + ii];
    let t = trees[v.x];
    let a = archs[t.arch];
    let ff = unpack2x16unorm(v.y);
    let frac = max(ff.y, 0.0005);
    let li = vi / 6u;
    let corner = vi % 6u;
    o.clip = degenerate();
    o.species = a.species;
    if (li >= a.leaf_count) {
        return o;
    }
    let l = leaves[a.leaf_start + li];
    let rank = f32(l.rank_ao & 0xFFFFu) / 65535.0;
    var keep = t.leaf_mul;
    if (frame.mode.x != 2u) {
        keep *= season_leaf(a, t);
    }
    if (rank > frac * keep) {
        return o;
    }
    let comp = min(inverseSqrt(frac), 9.0);
    let n0 = oct_decode(l.normal);
    let ax = oct_decode(l.axis);
    let side = normalize(cross(n0, ax));
    let aspect = f32((l.wind >> 16u) & 0xFFu) / 127.0;
    var cu = array<vec2<f32>, 6>(vec2<f32>(-1.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0));
    let c = cu[corner];
    let size = l.size * comp;
    let flex = f32(l.wind & 0xFFu) / 255.0;
    let phase = f32((l.wind >> 8u) & 0xFFu) / 255.0;
    let curl = f32((l.wind >> 24u) & 0xFFu) / 255.0;
    let tm = frame.cam_pos.w;
    // flutter: damped by lean stiffness so TAA/ForeplaySR never smears wind-blown needles
    let stiff_damp = clamp(1.15 - flora_dyn.lean_stiffness * 0.75, 0.20, 1.0);
    let flut = sin(tm * (7.0 + phase * 6.0) + phase * 40.0) * frame.wind.z * tree_gust(vec2<f32>(t.px + l.px, t.pz + l.pz)) * 0.035 * flex * stiff_damp;
    let s2 = normalize(side + n0 * flut);
    var local = vec3<f32>(l.px, l.py, l.pz) + ax * (c.y * size) + s2 * (c.x * size * aspect * 0.5);
    // the tip droops a little (curved blade): the quad's far edge bends down
    local -= n0 * (c.y * c.y * curl * size * 0.18);
    let h01 = l.py / max(a.height, 0.1);
    var wp = tree_world(t, a, local);
    if (frame.mode.x != 2u) {
        let dist_cam = max(distance(wp, frame.cam_pos.xyz), 0.5);
        let proj_px = (size * t.scale / dist_cam) * frame.lod_pos.w;
        wp += tree_wind(flora_dyn, wp, h01, a.height * t.scale, flex, phase, t.hue, proj_px) * select(1.0, 0.0, t.state == 2u);
    }
    o.clip = frame.view_proj * vec4<f32>(wp, 1.0);
    o.uv = c;
    let nw = tree_normal(t, normalize(n0 + s2 * c.x * 0.25));
    o.normal = nw;
    o.side = tree_normal(t, s2);
    o.wp = wp;
    let ao = f32((l.rank_ao >> 16u) & 0xFFu) / 255.0;
    let tint = f32((l.rank_ao >> 24u) & 0xFFu) / 255.0;
    if (frame.mode.x == 2u) {
        o.col_ao = vec4<f32>(tint, 0.0, f32(a.flags & 1u), ao);
    } else {
        o.col_ao = vec4<f32>(leaf_colour(a, t, tint), ao);
    }
    // raw rank, also for impostor bakes: a baked texel keeps only its front
    // leaf, and on the real mesh leaves behind it fill in when it drops, so
    // the bake subset's low ranks stand in for the lowest rank along the ray
    o.info = vec4<f32>(f32((a.flags >> 8u) & 0xFFu), ff.x, aspect, rank);
    return o;
}

fn leaf_alpha(in: LeafVary, uv_fw: f32) -> f32 {
    let d = leaf_sdf(u32(in.info.x), vec2<f32>(in.uv.x, in.uv.y), in.info.z);
    let w = max(uv_fw, 1e-4);
    return clamp(0.5 - d / w, 0.0, 1.0);
}

fn dither_out(pos: vec4<f32>, fade: f32) -> bool {
    if (fade >= 0.999) {
        return false;
    }
    return hash21(floor(pos.xy)) > fade;
}

fn shade_foliage(albedo: vec3<f32>, n_in: vec3<f32>, wp: vec3<f32>, ao: f32, wet: f32, snow: f32) -> vec3<f32> {
    let v = normalize(frame.cam_pos.xyz - wp);
    var n = n_in;
    let l = frame.sun_dir.xyz;
    let sh = shadow_at(wp, n);
    let ndl = dot(n, l);
    let diff = max(ndl, 0.0);
    // light through the blade: thin leaves glow yellow-green against the sun
    let trans = max(-ndl, 0.0) * 0.65 + pow(max(dot(-v, l), 0.0), 5.0) * 0.45;
    let tcol = albedo * vec3<f32>(1.65, 1.75, 0.75);
    let h = normalize(v + l);
    let rough = mix(0.45, 0.12, wet);
    let spec = pow(max(dot(n, h), 0.0), 2.0 / (rough * rough)) * mix(0.04, 0.25, wet) * diff;
    let sun = frame.sun_col.rgb * frame.sun_dir.w;
    var base = albedo * mix(1.0, 0.65, wet);
    base = mix(base, vec3<f32>(0.85, 0.88, 0.92), snow);
    // a leaf that sees much of the sky is above the cover, not under it
    let cover = canopy_at(wp) * (1.0 - 0.8 * ao);
    let amb = forest_ambient(n, cover) * ao;
    // skylight passing through the blade from behind: what keeps an overcast
    // canopy green instead of black
    let sky_through = forest_ambient(-n, cover) * ao * 0.5 * (1.0 - snow);
    var c = base * (sun * diff * sh + amb) + tcol * sky_through + tcol * sun * trans * sh * (1.0 - snow) * (0.4 + 0.6 * ao) + sun * spec * sh;
    // rain drops on the blades catch the light
    if (wet > 0.1) {
        let g = hash31(floor(wp * 30.0));
        c += sun * sh * step(0.985, g) * wet * 2.5 * pow(max(dot(reflect(-v, n), l), 0.0), 8.0);
    }
    return c;
}

@fragment
fn fs_leaf(in: LeafVary, @builtin(front_facing) ff: bool) -> MainOut {
    var o: MainOut;
    // Keep derivatives in uniform control flow before OMM early-reject branches.
    let uv_fw = max(length(fwidth(in.uv)), 1e-4);
    let omm = leaf_omms[in.species];
    let omm_state = omm4_card_grid_decision(omm, in.uv);
    if (omm_state == 0u) {
        discard;
    }
    var alpha = 1.0;
    if (omm_state == 2u) {
        alpha = leaf_alpha(in, uv_fw);
    }
    if (frame.mode.y == 0u) {
        if (alpha < 0.5) {
            discard;
        }
        alpha = 1.0;
    } else if (alpha < 0.01) {
        discard;
    }
    if (dither_out(in.clip, in.info.y)) {
        discard;
    }
    let cr = eval_causal_flora_response(
        frame.causal.x,
        frame.causal.y,
        frame.causal.z,
        frame.causal.w,
        wetness(),
        frame.season.w,
        false,
    );
    if (in.info.w > cr.leaf_retention) {
        discard;
    }
    var n = normalize(in.normal);
    if (!ff) {
        n = -n;
    }
    var alb = mix(in.col_ao.rgb, vec3<f32>(0.24, 0.14, 0.04), cr.chlorophyll_browning * 0.85);
    alb = mix(alb * cr.porosity_darken, vec3<f32>(0.02), cr.char_blackening);
    let wet = max(wetness(), cr.wet_sheen);
    let snow = max(frame.season.w, cr.snow_bend) * smoothstep(0.2, 0.7, n.y) * 0.85;
    var c = shade_foliage(alb, n, in.wp, in.col_ao.w, wet, snow) + cr.emissive_rgb;
    c = apply_fog(c, in.wp);
    o.hdr = vec4<f32>(c, alpha);
    o.aux = vec4<f32>(distance(in.wp, frame.cam_pos.xyz), 0.0, 0.0, alpha);
    return o;
}

@fragment
fn fs_leaf_shadow(in: LeafVary) {
    let omm = leaf_omms[in.species];
    if (omm64_card_grid_skip(omm, in.uv)) {
        discard;
    }
    let omm_state = omm4_card_grid_decision(omm, in.uv);
    if (omm_state == 2u) {
        let d = leaf_sdf(u32(in.info.x), in.uv, in.info.z);
        if (d > 0.0) {
            discard;
        }
    }
    if (dither_out(in.clip, in.info.y)) {
        discard;
    }
}

@fragment
fn fs_leaf_bake(in: LeafVary, @builtin(front_facing) ff: bool) -> BakeOut {
    var o: BakeOut;
    let omm = leaf_omms[in.species];
    if (omm64_card_grid_skip(omm, in.uv)) {
        discard;
    }
    let omm_state = omm4_card_grid_decision(omm, in.uv);
    if (omm_state == 2u) {
        let d = leaf_sdf(u32(in.info.x), in.uv, in.info.z);
        if (d > 0.0) {
            discard;
        }
    }
    var n = normalize(in.normal);
    if (dot(n, frame.shadow_dir.xyz) < 0.0) {
        n = -n;
    }
    o.a = vec4<f32>(in.col_ao.x, in.info.w, in.col_ao.w, 1.0);
    o.b = vec4<f32>(n * 0.5 + 0.5, in.clip.z);
    return o;
}

// =====================================================================
// bark

struct BarkVary {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) wp: vec3<f32>,
    @location(3) col_ao: vec4<f32>,
    @location(4) @interpolate(flat) info: vec4<f32>, // pattern, fade, h01-of-base, moss
    @location(5) h_local: f32,
};

@vertex
fn vs_bark(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> BarkVary {
    var o: BarkVary;
    let v = vis[draw.base + ii];
    let t = trees[v.x];
    let a = archs[t.arch];
    let ff = unpack2x16unorm(v.y);
    let idx = bark_idx[a.bark_istart + vi];
    let b = bark[a.bark_vstart + idx];
    let local = vec3<f32>(b.px, b.py, b.pz);
    let n0 = oct_decode(b.normal);
    let flex = f32((b.wind >> 8u) & 0xFFu) / 255.0;
    let phase = f32((b.wind >> 16u) & 0xFFu) / 255.0;
    var wp = tree_world(t, a, local);
    if (frame.mode.x != 2u && t.state == 1u) {
        let h01 = b.py / max(a.height, 0.1);
        let dist_cam = max(distance(wp, frame.cam_pos.xyz), 0.5);
        let proj_px = (a.height * t.scale / dist_cam) * frame.lod_pos.w;
        wp += tree_wind(flora_dyn, wp, h01, a.height * t.scale, flex, phase, t.hue, proj_px);
    }
    o.clip = frame.view_proj * vec4<f32>(wp, 1.0);
    o.uv = unpack2x16float(b.uv);
    o.normal = tree_normal(t, n0);
    o.wp = wp;
    let ao = f32(b.wind & 0xFFu) / 255.0;
    o.col_ao = vec4<f32>(a.col_bark.rgb * (0.85 + 0.3 * t.hue), ao);
    o.info = vec4<f32>(f32((a.flags >> 16u) & 0xFFu), ff.x, t.decay, f32(t.state));
    o.h_local = b.py;
    return o;
}

// What a species' own pattern adds to its bark.
struct Bark {
    tone: f32,      // multiplies the bark colour
    rise: f32,      // height of the surface (m), 0 at the top of the ridges
};

// Cells that close around the trunk: `around` of them side by side, `along` per turn of length.
// x = 0 in the crack between two cells, growing inward; y = the cell's own number 0..1.
fn bark_cells(uv: vec2<f32>, around: f32, along: f32, salt: u32) -> vec2<f32> {
    let q = uv * vec2<f32>(around, along);
    let c = floor(q);
    var near = 9.0;
    var next = 9.0;
    var own = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let i = c + vec2<f32>(f32(x), f32(y));
            let k = vec2<f32>(i.x - around * floor(i.x / around), i.y);
            let r = cell_hash(k, salt);
            let d = distance(q, i + 0.15 + 0.7 * vec2<f32>(r, cell_hash(k, salt + 1u)));
            if (d < near) {
                next = near;
                near = d;
                own = r;
            } else {
                next = min(next, d);
            }
        }
    }
    return vec2<f32>(next - near, own);
}

// Short dark marks that lie across the trunk, thin and tapering. 1 inside a mark.
fn bark_marks(uv: vec2<f32>, around: f32, along: f32, share: f32, thick: f32, salt: u32) -> f32 {
    let q = uv * vec2<f32>(around, along) + vec2<f32>(0.0, 0.35 * vnoise(uv * vec2<f32>(around * 2.0, 6.0)));
    let i = floor(q);
    let k = vec2<f32>(i.x - around * floor(i.x / around), i.y);
    if (cell_hash(k, salt) > share) {
        return 0.0;
    }
    let long = mix(0.12, 0.46, cell_hash(k, salt + 1u));
    let at = vec2<f32>(mix(long, 1.0 - long, cell_hash(k, salt + 2u)), 0.5);
    let d = (q - i - at) / vec2<f32>(long, thick * mix(0.6, 1.0, cell_hash(k, salt + 3u)));
    return 1.0 - smoothstep(0.55, 1.0, dot(d, d));
}

fn bark_pattern(p: u32, uv: vec2<f32>, h: f32) -> Bark {
    let wander = vec2<f32>(vnoise(uv * vec2<f32>(5.0, 2.0)), vnoise(uv * vec2<f32>(9.0, 5.0) + 7.0)) - 0.5;
    switch p {
        case 1u: { // smooth (beech): grey, faintly banded, with pale lichen
            let band = vnoise(vec2<f32>(uv.x * 3.0, uv.y * 14.0));
            let lichen = smoothstep(0.58, 0.70, fbm2(uv * vec2<f32>(9.0, 7.0), 4) * 1.75);
            return Bark(0.74 + 0.26 * band + 0.42 * lichen, -0.0012 * band);
        }
        case 2u: { // birch: white paper, thin dashes, a few eye-shaped scars, black cracks at the foot
            let dash = max(bark_marks(uv, 7.0, 46.0, 0.42, 0.16, 5u), bark_marks(uv + vec2<f32>(0.37, 0.11), 13.0, 74.0, 0.34, 0.20, 15u) * 0.8);
            let rough = uv + (wander + 0.4 * (vnoise(uv * 60.0) - 0.5)) * vec2<f32>(0.05, 0.05);
            let scar = bark_marks(rough, 3.0, 3.4, 0.30, 0.20, 25u);
            let foot = smoothstep(1.3, 0.1, h + (vnoise(uv * vec2<f32>(8.0, 3.0)) - 0.5) * 1.3);
            let crack = foot * (1.0 - 0.6 * smoothstep(0.05, 0.30, bark_cells(uv + wander * 0.05, 9.0, 4.0, 3u).x));
            let paper = 0.86 + 0.20 * vnoise(vec2<f32>(uv.x * 4.0, uv.y * 30.0));
            return Bark(paper * (1.0 - 0.72 * dash) * (1.0 - 0.86 * scar) * (1.0 - 0.80 * crack), -0.002 * dash - 0.006 * scar - 0.012 * crack);
        }
        case 3u: { // plates (pine, spruce)
            let c = bark_cells(uv + wander * 0.07, 9.0, 6.0, 41u);
            let plate = smoothstep(0.02, 0.26, c.x);
            return Bark((0.34 + 0.70 * plate) * (0.80 + 0.40 * c.y), 0.012 * (plate - 1.0));
        }
        case 4u: { // fibrous (redwood): long soft ridges that split and join
            let c = bark_cells(uv + wander * vec2<f32>(0.05, 0.2), 17.0, 1.5, 61u);
            let ridge = smoothstep(0.0, 0.55, c.x);
            let fibre = vnoise(vec2<f32>(uv.x * 160.0, uv.y * 5.0));
            return Bark((0.36 + 0.72 * ridge) * (0.80 + 0.35 * fibre), 0.030 * (ridge - 1.0));
        }
        default: { // furrowed (oak, maple): ridges that wander, split and join
            let c = bark_cells(uv + wander * vec2<f32>(0.05, 0.12), 15.0, 4.2, 81u);
            let ridge = smoothstep(0.02, 0.42, c.x);
            return Bark((0.36 + 0.74 * ridge) * (0.82 + 0.30 * c.y), 0.020 * (ridge - 1.0));
        }
    }
}

@fragment
fn fs_bark(in: BarkVary) -> MainOut {
    var o: MainOut;
    if (dither_out(in.clip, in.info.y)) {
        discard;
    }
    let kind = u32(in.info.x);
    let pat = bark_pattern(kind, in.uv, in.h_local);
    // the pattern is a height: tilt the normal by how that height changes over the surface
    let dx = dpdx(in.wp);
    let dy = dpdy(in.wp);
    let hx = dpdx(pat.rise);
    let hy = dpdy(pat.rise);
    var n = normalize(in.normal);
    let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.y) > 0.9);
    let tang = normalize(cross(up, n));
    let along = cross(n, tang);
    let ra = cross(dy, n);
    let rb = cross(n, dx);
    let det = dot(dx, ra);
    let slope = (ra * hx + rb * hy) * sign(det) / max(abs(det), 1e-9);
    // finer than a pixel it is only noise
    let seen = smoothstep(0.012, 0.003, length(dx) + length(dy));
    // measured bark: the scan carries the fine relief and colour noise,
    // the species pattern the large-scale character (ridges, plates, birch)
    let bk = scan_uv_relief(2, vec2<f32>(in.uv.x * 2.0, in.uv.y * 0.8), in.wp, n, tang, along, frame.relief.y);
    let scan_w = select(0.75, 0.22, kind == 2u || kind == 1u);
    n = normalize(n - slope * (seen / max(1.0, length(slope) * 0.7)) + bk.bump * 1.2 * scan_w);
    let detail = mix(vec3<f32>(1.0), bk.albedo / vec3<f32>(0.053, 0.034, 0.021), scan_w * 0.75);
    var albedo = in.col_ao.rgb * pat.tone * clamp(detail, vec3<f32>(0.25), vec3<f32>(2.2));
    if (kind == 2u) {
        // where the paper has peeled the younger bark is warm
        albedo *= mix(vec3<f32>(1.0), vec3<f32>(1.02, 0.80, 0.62), 0.7 * smoothstep(0.50, 0.85, vnoise(vec2<f32>(in.uv.x * 5.0, in.uv.y * 9.0) + 31.0)));
    }
    // green algae on the damp side, moss climbing from the roots; logs get mossy as they rot
    let damp = fbm2(vec2<f32>(in.uv.x * 6.0, in.uv.y * 3.0) + in.wp.xz * 0.05, 4) * 1.75;
    albedo = mix(albedo, albedo * vec3<f32>(0.62, 0.80, 0.36), 0.75 * smoothstep(0.45, 0.80, damp) * smoothstep(9.0, 1.0, in.h_local));
    let climb = smoothstep(1.1, 0.0, in.h_local + (damp - 0.5) * 1.6) + in.info.z * 0.8 + wetness() * 0.15;
    let moss_amt = clamp(climb, 0.0, 1.0) * smoothstep(0.25, 0.6, vnoise(in.wp.xz * 9.0 + in.wp.y * 7.0));
    albedo = mix(albedo, mix(vec3<f32>(0.022, 0.040, 0.008), vec3<f32>(0.11, 0.16, 0.022), vnoise(in.wp.xz * 60.0 + in.wp.y * 43.0)), moss_amt * select(0.85, 1.0, in.info.w > 1.5));
    let wet = wetness();
    let cr = eval_causal_flora_response(
        frame.causal.x,
        frame.causal.y,
        frame.causal.z,
        frame.causal.w,
        wet,
        frame.season.w,
        false,
    );
    albedo *= mix(1.0, 0.55, wet) * cr.porosity_darken;
    albedo = mix(albedo, vec3<f32>(0.02), cr.char_blackening);
    let snow = max(frame.season.w, cr.snow_bend) * smoothstep(0.35, 0.75, n.y);
    albedo = mix(albedo, vec3<f32>(0.85, 0.88, 0.92), snow);
    let v = normalize(frame.cam_pos.xyz - in.wp);
    let l = frame.sun_dir.xyz;
    // relief self-shadow fades under moss and snow, which fill the cracks
    let sh = shadow_at(in.wp, n) * mix(1.0, bk.shadow, scan_w * (1.0 - snow) * (1.0 - moss_amt));
    let diff = max(dot(n, l), 0.0);
    let hv = normalize(v + l);
    let wet_eff = max(wet, cr.wet_sheen);
    let spec = pow(max(dot(n, hv), 0.0), mix(8.0, 60.0, wet_eff)) * mix(0.02, 0.3, wet_eff);
    let sun = frame.sun_col.rgb * frame.sun_dir.w;
    let ao = in.col_ao.w;
    // bark sits in the shade of its own crown: less open sky than a leaf
    let amb = forest_ambient(n, canopy_at(in.wp)) * ao * mix(0.75, 0.9, clamp(n.y, 0.0, 1.0));
    var c = albedo * (sun * diff * sh + amb) + sun * spec * sh * diff + cr.emissive_rgb * 0.45;
    c = apply_fog(c, in.wp);
    o.hdr = vec4<f32>(c, 1.0);
    o.aux = vec4<f32>(distance(in.wp, frame.cam_pos.xyz), 0.0, 0.0, 1.0);
    return o;
}

@fragment
fn fs_bark_bake(in: BarkVary) -> BakeOut {
    var o: BakeOut;
    let pat = bark_pattern(u32(in.info.x), in.uv, in.h_local);
    let n = normalize(in.normal);
    o.a = vec4<f32>(in.col_ao.w, pat.tone * 0.5, 0.0, 1.0);
    o.b = vec4<f32>(n * 0.5 + 0.5, in.clip.z);
    return o;
}

// =====================================================================
// impostors: hemi-octahedral 8x8 views baked per archetype

fn hemi_oct_encode(d: vec3<f32>) -> vec2<f32> {
    let p = d.xz / (abs(d.x) + abs(d.y) + abs(d.z));
    return vec2<f32>(p.x + p.y, p.x - p.y);
}

fn hemi_oct_decode(e: vec2<f32>) -> vec3<f32> {
    let p = vec2<f32>(e.x + e.y, e.x - e.y) * 0.5;
    return normalize(vec3<f32>(p.x, 1.0 - abs(p.x) - abs(p.y), p.y));
}

fn frame_basis(d: vec3<f32>) -> mat3x3<f32> {
    var up = vec3<f32>(0.0, 1.0, 0.0);
    if (d.y > 0.999) {
        up = vec3<f32>(0.0, 0.0, -1.0);
    }
    let right = normalize(cross(up, d));
    let upv = cross(d, right);
    return mat3x3<f32>(right, upv, d);
}

struct ImpVary {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) cell: vec2<f32>,
    @location(2) wp: vec3<f32>,
    @location(3) @interpolate(flat) info: vec4<f32>, // layer, fade, keep, tree index
    @location(4) @interpolate(flat) basis_r: vec3<f32>,
    @location(5) @interpolate(flat) basis_u: vec3<f32>,
    @location(6) @interpolate(flat) basis_d: vec3<f32>,
    @location(7) @interpolate(flat) rad: f32,
};

@vertex
fn vs_imp(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> ImpVary {
    var o: ImpVary;
    let v = vis[draw.base + ii];
    let t = trees[v.x];
    let a = archs[t.arch];
    let ff = unpack2x16unorm(v.y);
    let base = vec3<f32>(t.px, t.py, t.pz);
    let centre = base + vec3<f32>(0.0, a.height * 0.5 * t.scale, 0.0);
    var to_eye = normalize(frame.cam_pos.xyz - centre);
    if (frame.mode.x == 1u) {
        to_eye = frame.shadow_dir.xyz;
    }
    // into the tree's own frame (no yaw), upper hemisphere only
    var ld = tree_rot(-t.yaw, to_eye);
    ld.y = max(ld.y, 0.0);
    ld = normalize(ld);
    let e = hemi_oct_encode(ld);
    let g = clamp(round((e * 0.5 + 0.5) * (IMP_GRID - 1.0)), vec2<f32>(0.0), vec2<f32>(IMP_GRID - 1.0));
    let fd = hemi_oct_decode(g / (IMP_GRID - 1.0) * 2.0 - 1.0);
    let bas = frame_basis(fd);
    var cu = array<vec2<f32>, 6>(vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0));
    let c = cu[vi % 6u];
    let rad = a.radius * t.scale;
    let r_w = tree_rot(t.yaw, bas[0]);
    let u_w = tree_rot(t.yaw, bas[1]);
    let d_w = tree_rot(t.yaw, bas[2]);
    let wp = centre + (r_w * c.x + u_w * c.y) * rad;
    o.clip = frame.view_proj * vec4<f32>(wp, 1.0);
    o.uv = vec2<f32>(c.x * 0.5 + 0.5, 0.5 - c.y * 0.5);
    o.cell = g;
    o.wp = wp;
    o.info = vec4<f32>(f32(a.layer), 1.0 - ff.x, season_leaf(a, t) * t.leaf_mul, f32(v.x));
    o.basis_r = r_w;
    o.basis_u = u_w;
    o.basis_d = d_w;
    o.rad = rad;
    return o;
}

struct ImpSample {
    ok: bool,
    leaf: bool,
    a: vec4<f32>,
    n: vec3<f32>,
    depth: f32,
};

fn imp_sample(in: ImpVary) -> ImpSample {
    var s: ImpSample;
    let uv = (in.cell + clamp(in.uv, vec2<f32>(0.01), vec2<f32>(0.99))) / IMP_GRID;
    let layer = i32(in.info.x);
    let la = textureSampleLevel(imp_leaf_a, lin, uv, layer, 0.0);
    if (la.a > 0.5) {
        let a = la / la.a;
        if (a.y <= in.info.z) {
            let lb = textureSampleLevel(imp_leaf_b, lin, uv, layer, 0.0);
            s.ok = true;
            s.leaf = true;
            s.a = a;
            s.n = lb.xyz / la.a * 2.0 - 1.0;
            s.depth = lb.w / la.a;
            return s;
        }
    }
    let ba = textureSampleLevel(imp_bark_a, lin, uv, layer, 0.0);
    if (ba.a > 0.5) {
        let bb = textureSampleLevel(imp_bark_b, lin, uv, layer, 0.0);
        s.ok = true;
        s.leaf = false;
        s.a = ba / ba.a;
        s.n = bb.xyz / ba.a * 2.0 - 1.0;
        s.depth = bb.w / ba.a;
    }
    return s;
}

struct ImpOut {
    @location(0) hdr: vec4<f32>,
    @location(1) aux: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

@fragment
fn fs_imp(in: ImpVary) -> ImpOut {
    var o: ImpOut;
    // complement of the mesh's dither: drawn exactly where the mesh is not
    if (hash21(floor(in.clip.xy)) < 1.0 - in.info.y) {
        discard;
    }
    let s = imp_sample(in);
    if (!s.ok) {
        discard;
    }
    let t = trees[u32(in.info.w)];
    let a = archs[t.arch];
    let n = normalize(tree_rot(t.yaw, s.n));
    // the pixel's true position, from the baked depth
    let wp = in.wp + in.basis_d * ((0.5 - s.depth) * 2.0 * in.rad);
    var c: vec3<f32>;
    let wet = wetness();
    if (s.leaf) {
        let col = leaf_colour(a, t, s.a.x);
        let snow = frame.season.w * smoothstep(0.2, 0.7, n.y) * 0.85;
        c = shade_foliage(col, n, wp, s.a.z, wet, snow);
    } else {
        var albedo = a.col_bark.rgb * s.a.y * 2.0 * mix(1.0, 0.55, wet);
        albedo = mix(albedo, vec3<f32>(0.85, 0.88, 0.92), frame.season.w * smoothstep(0.35, 0.75, n.y));
        let sh = shadow_at(wp, n);
        c = albedo * (frame.sun_col.rgb * frame.sun_dir.w * max(dot(n, frame.sun_dir.xyz), 0.0) * sh + forest_ambient(n, canopy_at(wp) * 0.6) * s.a.x);
    }
    c = apply_fog(c, wp);
    o.hdr = vec4<f32>(c, 1.0);
    o.aux = vec4<f32>(distance(wp, frame.cam_pos.xyz), 0.0, 0.0, 1.0);
    // depth of the reconstructed surface, not the flat card
    let pc = frame.view_proj * vec4<f32>(wp, 1.0);
    o.depth = clamp(pc.z / pc.w, 0.0, 1.0);
    return o;
}

@fragment
fn fs_imp_shadow(in: ImpVary) {
    if (hash21(floor(in.clip.xy)) < 1.0 - in.info.y) {
        discard;
    }
    let s = imp_sample(in);
    if (!s.ok) {
        discard;
    }
}

// =====================================================================
// terrain

struct TerrVary {
    @builtin(position) clip: vec4<f32>,
    @location(0) wp: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) hollow: f32,
};

fn terr_h(i: vec2<i32>) -> f32 {
    let n = i32(frame.terrain.y);
    return textureLoad(height_tex, clamp(i, vec2<i32>(0), vec2<i32>(n - 1)), 0).r;
}

@vertex
fn vs_terrain(@builtin(vertex_index) vi: u32) -> TerrVary {
    return terrain_vertex(vi);
}

fn terrain_vertex(vi: u32) -> TerrVary {
    var o: TerrVary;
    let n = u32(frame.terrain.y);
    let quad = vi / 6u;
    let k = vi % 6u;
    var cu = array<vec2<u32>, 6>(vec2<u32>(0u, 0u), vec2<u32>(0u, 1u), vec2<u32>(1u, 0u), vec2<u32>(1u, 0u), vec2<u32>(0u, 1u), vec2<u32>(1u, 1u));
    let g = vec2<u32>(quad % (n - 1u), quad / (n - 1u)) + cu[k];
    let gi = vec2<i32>(g);
    let cell = frame.terrain.z;
    let h = terr_h(gi);
    let wp = vec3<f32>(f32(g.x) * cell - frame.terrain.x * 0.5, h, f32(g.y) * cell - frame.terrain.x * 0.5);
    let hx = terr_h(gi + vec2<i32>(1, 0)) - terr_h(gi - vec2<i32>(1, 0));
    let hz = terr_h(gi + vec2<i32>(0, 1)) - terr_h(gi - vec2<i32>(0, 1));
    o.normal = normalize(vec3<f32>(-hx, 2.0 * cell, -hz));
    // hollows hold water: lower than the ring around them
    var ring = 0.0;
    for (var j = 0; j < 8; j++) {
        let ang = f32(j) * 0.785;
        ring += terr_h(gi + vec2<i32>(i32(round(cos(ang) * 3.0)), i32(round(sin(ang) * 3.0))));
    }
    o.hollow = ring / 8.0 - h;
    o.wp = wp;
    o.clip = frame.view_proj * vec4<f32>(wp, 1.0);
    return o;
}

// ---------------------------------------------------------------------
// Near ground: nothing is flat. A finer grid around the camera carries
// hummocks, clods and banks on top of the 4 m heightfield, fading to zero
// at its edge where it meets the coarse mesh exactly.
const DETAIL_N: u32 = 192u;      // quads per side
const DETAIL_HALF: f32 = 32.0;   // metres

fn detail_center() -> vec2<f32> {
    let cell = frame.terrain.z;
    return floor(frame.cam_pos.xz / cell + 0.5) * cell;
}

// Height of the coarse mesh at a point, with its own triangle split.
fn base_height(x: f32, z: f32) -> f32 {
    let cell = frame.terrain.z;
    let half = frame.terrain.x * 0.5;
    let g = vec2<f32>(x + half, z + half) / cell;
    let gi = vec2<i32>(floor(g));
    let f = g - floor(g);
    let h00 = terr_h(gi);
    let h10 = terr_h(gi + vec2<i32>(1, 0));
    let h01 = terr_h(gi + vec2<i32>(0, 1));
    let h11 = terr_h(gi + vec2<i32>(1, 1));
    if (f.x + f.y <= 1.0) {
        return h00 + f.x * (h10 - h00) + f.y * (h01 - h00);
    }
    return h11 + (1.0 - f.x) * (h01 - h11) + (1.0 - f.y) * (h10 - h11);
}

// Relief above the coarse ground, >= 0 so the coarse mesh never covers it.
fn relief(p: vec2<f32>) -> f32 {
    let c = detail_center();
    let e = max(abs(p.x - c.x), abs(p.y - c.y));
    let fade = 1.0 - smoothstep(DETAIL_HALF * 0.7, DETAIL_HALF - 0.5, e);
    // banks and hummocks, then root-like ridges, clods and crumbs
    let big = fbm2(p * 0.16 + 3.7, 3) * 1.75;
    let banks = smoothstep(0.4, 0.9, big) * 0.6;
    let mid = vnoise(p * 0.75 + 11.0);
    let rq = p * 0.45 + vec2<f32>(vnoise(p * 0.3) * 2.0, vnoise(p * 0.3 + 9.0) * 2.0);
    let ridge = pow(1.0 - abs(vnoise(rq) * 2.0 - 1.0), 8.0) * 0.14;
    let small = vnoise(p * 2.6 + 5.0);
    let r = banks + mid * mid * 0.22 + ridge + small * 0.04;
    return r * fade;
}

fn detail_vertex(vi: u32) -> TerrVary {
    var o: TerrVary;
    let quad = vi / 6u;
    let k = vi % 6u;
    var cu = array<vec2<u32>, 6>(vec2<u32>(0u, 0u), vec2<u32>(0u, 1u), vec2<u32>(1u, 0u), vec2<u32>(1u, 0u), vec2<u32>(0u, 1u), vec2<u32>(1u, 1u));
    let g = vec2<u32>(quad % DETAIL_N, quad / DETAIL_N) + cu[k];
    let step = DETAIL_HALF * 2.0 / f32(DETAIL_N);
    let p = detail_center() - DETAIL_HALF + vec2<f32>(g) * step;
    let h = base_height(p.x, p.y) + relief(p);
    let e = 0.2;
    let hx = base_height(p.x + e, p.y) + relief(p + vec2<f32>(e, 0.0)) - base_height(p.x - e, p.y) - relief(p - vec2<f32>(e, 0.0));
    let hz = base_height(p.x, p.y + e) + relief(p + vec2<f32>(0.0, e)) - base_height(p.x, p.y - e) - relief(p - vec2<f32>(0.0, e));
    o.normal = normalize(vec3<f32>(-hx, 2.0 * e, -hz));
    // hollows: the coarse ring test plus dips between hummocks
    var ring = 0.0;
    for (var j = 0; j < 8; j++) {
        let ang = f32(j) * 0.785;
        ring += base_height(p.x + cos(ang) * 12.0, p.y + sin(ang) * 12.0);
    }
    o.hollow = ring / 8.0 - base_height(p.x, p.y) - relief(p) * 0.6;
    o.wp = vec3<f32>(p.x, h, p.y);
    o.clip = frame.view_proj * vec4<f32>(o.wp, 1.0);
    return o;
}

@vertex
fn vs_terrain_detail(@builtin(vertex_index) vi: u32) -> TerrVary {
    return detail_vertex(vi);
}

@vertex
fn vs_terrain_detail_shadow(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    return detail_vertex(vi).clip;
}

// ---------------------------------------------------------------------
// Ground cover near the camera: grass tufts and ferns, stateless clumps on
// a world-aligned grid over the detail ground (like Threadline's cover).
const COVER_G: u32 = 128u;          // cells per side over the detail patch
const COVER_VERTS: u32 = 84u;      // 7 cards x 2 segments x 6

fn cover_vertex(vi: u32, ii: u32) -> LeafVary {
    var o: LeafVary;
    o.clip = degenerate();
    let step = DETAIL_HALF * 2.0 / f32(COVER_G);
    let ctr = detail_center();
    let cell = vec2<f32>(f32(ii % COVER_G), f32(ii / COVER_G));
    let key = floor((ctr - DETAIL_HALF) / step + 0.5) + cell;
    let r = vec3<f32>(cell_hash(key, 1u), cell_hash(key, 2u), cell_hash(key, 3u));
    let p = (key + 0.5 + (r.xy - 0.5) * 0.9) * step;
    let dist = distance(p, frame.cam_pos.xz);
    let fade = 1.0 - smoothstep(DETAIL_HALF * 0.55, DETAIL_HALF * 0.8, dist);
    if (fade <= 0.0) {
        return o;
    }
    let canopy = canopy_at(vec3<f32>(p.x, 0.0, p.y));
    let patchy = fbm2(p * 0.09 + 2.0, 3) * 1.75;
    let ph = frame.season.x;
    let snow = frame.season.w;
    // what grows here: ferns in shaded damp patches, grass in the open
    let fern_p = smoothstep(0.45, 0.85, patchy + canopy * 0.35) * 0.85 * (1.0 - snow * 0.9);
    let grass_p = (1.0 - smoothstep(0.25, 0.7, canopy)) * 0.95 + 0.12;
    let pick = r.z;
    var kind = 0u; // 0 none, 1 fern, 2 grass
    if (pick < fern_p) {
        kind = 1u;
    } else if (cell_hash(key, 4u) < grass_p * (1.0 - snow * 0.7)) {
        kind = 2u;
    }
    if (kind == 0u) {
        return o;
    }
    // ferns: 7 fronds of 2 segments; grass: 14 single blades
    let corner = vi % 6u;
    var card = vi / 12u;
    var seg = (vi / 6u) % 2u;
    if (kind == 2u) {
        card = vi / 6u;
        seg = 0u;
    }
    let nc = select(14u, 7u, kind == 1u);
    if (card >= nc) {
        return o;
    }
    let h = base_height(p.x, p.y) + relief(p);
    let cr = vec3<f32>(cell_hash(key, 10u + card), cell_hash(key, 40u + card), cell_hash(key, 70u + card));
    let yaw = (f32(card) + cr.x * 0.7) / f32(nc) * 6.2832 + r.x * 6.2832;
    let out_d = vec3<f32>(cos(yaw), 0.0, sin(yaw));
    var cu = array<vec2<f32>, 6>(vec2<f32>(-1.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0));
    let c = cu[corner];
    let tm = frame.cam_pos.w;
    // leans with the gust that passes, and swings about that
    let push = frame.wind.z * wind_gust(p, frame.gusts.xy, frame.gusts.z, 0.3);
    let swing = sin(tm * 1.7 + r.x * 30.0 + f32(card));
    let across = cos(tm * 2.1 + r.y * 30.0 + f32(card)) * 0.02;
    let sway = push * (vec3<f32>(frame.wind.x, 0.0, frame.wind.y) * (0.07 + 0.035 * swing) + vec3<f32>(-frame.wind.y, 0.0, frame.wind.x) * across);
    var wp: vec3<f32>;
    var dir: vec3<f32>;
    var width: f32;
    var shape: u32;
    var col: vec3<f32>;
    if (kind == 1u) {
        // an arching frond: rises, then droops; two segments
        let len = mix(0.7, 1.35, cr.y) * mix(0.7, 1.25, r.y) * fade;
        let rise = mix(0.9, 1.25, cr.z);
        let d0 = normalize(out_d * 0.55 + vec3<f32>(0.0, rise, 0.0));
        let d1 = normalize(out_d + vec3<f32>(0.0, -0.25, 0.0));
        let base = vec3<f32>(p.x, h - 0.03, p.y) + out_d * 0.04;
        let mid = base + d0 * len * 0.5;
        let v = (f32(seg) + c.y) * 0.5;
        let a = select(base, mid, seg == 1u);
        let dseg = select(d0, d1, seg == 1u);
        dir = dseg;
        wp = a + dseg * (len * 0.5 * c.y) + sway * v * v;
        width = len * 0.26;
        shape = 9u;
        let green = mix(vec3<f32>(0.05, 0.11, 0.02), vec3<f32>(0.09, 0.15, 0.03), cr.y);
        let bracken = mix(vec3<f32>(0.30, 0.14, 0.04), vec3<f32>(0.22, 0.12, 0.05), cr.z);
        let autumn = smoothstep(0.6, 0.75, ph) * (1.0 - smoothstep(0.97, 1.0, ph));
        col = mix(green, bracken, autumn);
        o.uv = vec2<f32>(c.x, v);
        o.col_ao = vec4<f32>(col, mix(0.35, 1.0, v));
    } else {
        // a grass blade leaning out of the tuft
        let len = mix(0.18, 0.55, cr.y * cr.y) * mix(0.6, 1.2, r.y) * fade;
        let lean = mix(0.15, 0.7, cr.z);
        dir = normalize(out_d * lean + vec3<f32>(0.0, 1.0, 0.0));
        let base = vec3<f32>(p.x, h - 0.02, p.y) + out_d * 0.03 * cr.z;
        let v = c.y;
        wp = base + dir * len * v + (out_d * 0.12 + sway) * v * v * len;
        width = 0.022;
        shape = 8u;
        let summer = mix(vec3<f32>(0.06, 0.10, 0.02), vec3<f32>(0.11, 0.13, 0.035), cr.x);
        let straw = mix(vec3<f32>(0.32, 0.27, 0.13), vec3<f32>(0.22, 0.19, 0.09), cr.x);
        let autumn = smoothstep(0.55, 0.75, ph) * (1.0 - smoothstep(0.97, 1.0, ph)) + snow;
        let spring = clamp(1.0 - ph / 0.16, 0.0, 1.0);
        col = mix(summer, straw, clamp(autumn * mix(0.5, 1.0, cr.y), 0.0, 1.0));
        col = mix(col, vec3<f32>(0.12, 0.17, 0.04), spring * 0.5);
        o.uv = vec2<f32>(c.x, v);
        o.col_ao = vec4<f32>(col, mix(0.3, 1.0, v));
    }
    let side = normalize(cross(dir, vec3<f32>(0.0, 1.0, 0.0)) + vec3<f32>(1e-4, 0.0, 0.0));
    wp += side * (c.x * width * 0.5);
    o.wp = wp;
    o.clip = frame.view_proj * vec4<f32>(wp, 1.0);
    o.normal = normalize(cross(side, dir) + vec3<f32>(0.0, 0.35, 0.0));
    o.side = side;
    o.info = vec4<f32>(f32(shape), 1.0, 1.0, 0.0);
    return o;
}

@vertex
fn vs_cover(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> LeafVary {
    return cover_vertex(vi, ii);
}

fn ripples(p: vec2<f32>, t: f32) -> vec2<f32> {
    var g = vec2<f32>(0.0);
    let q = p * 3.0;
    let base = floor(q);
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let c = base + vec2<f32>(f32(x), f32(y));
            let h = hash21(c);
            let ctr = c + vec2<f32>(hash21(c + 3.1), hash21(c + 7.7));
            let ph = fract(t * 0.9 + h);
            let d = q - ctr;
            let r = length(d);
            let ring = sin((r - ph * 1.2) * 30.0) * (1.0 - ph) * exp(-abs(r - ph * 1.2) * 12.0);
            g += normalize(d + 1e-4) * ring;
        }
    }
    return g;
}

@fragment
fn fs_terrain(in: TerrVary) -> MainOut {
    return terrain_shade(in);
}

@fragment
fn fs_terrain_coarse(in: TerrVary) -> MainOut {
    // the detail grid owns the ground near the camera
    let d = abs(in.wp.xz - detail_center());
    if (max(d.x, d.y) < DETAIL_HALF * 0.7) {
        discard;
    }
    return terrain_shade(in);
}

fn terrain_shade(in: TerrVary) -> MainOut {
    var o: MainOut;
    let wp = in.wp;
    var n = normalize(in.normal);
    let canopy = canopy_at(wp);
    let slope = 1.0 - n.y;
    let ph = frame.season.x;
    // detail noise at three scales
    let d1 = fbm2(wp.xz * 0.35, 4);
    let d2 = vnoise(wp.xz * 3.0);
    let d3 = vnoise(wp.xz * 11.0);
    // measured surfaces: forest soil, leaf litter, rock face
    let soil = scan_tri_relief(0, wp * 0.62 + vec3<f32>(0.0, 0.0, 0.31), wp, n, frame.relief.x);
    let mud = scan_tri_relief(6, wp * 0.55 + vec3<f32>(0.4, 0.0, 0.0), wp, n, frame.relief.w);
    // rock only shows on steep ground: skip its relief march on the flat
    let rk = scan_tri_relief(4, wp * 0.45, wp, n, select(0.0, frame.relief.z, slope > 0.25));
    // litter collects under the canopy and in hollows; height-blend by the
    // scans themselves so the boundary follows leaves and clods, not a blur
    let litter_w = clamp(canopy * 0.9 + in.hollow * 2.0 + (d1 - 0.5) * 0.6, 0.0, 1.0);
    let lt = smoothstep(-0.08, 0.08, (litter_w - 0.5) + (mud.lum - soil.lum) * 0.8);
    var floor_c = mix(soil.albedo * 0.42, mud.albedo, lt);
    var bump = mix(soil.bump, mud.bump, lt);
    var rough = mix(soil.rough, mud.rough, lt);
    var rsh = mix(soil.shadow, mud.shadow, lt);
    let moss = smoothstep(0.58, 0.78, d1 + (soil.lum - 0.3) * 0.6) * (0.3 + wetness() * 0.3) * (1.0 - lt);
    floor_c = mix(floor_c, vec3<f32>(0.05, 0.085, 0.02) * (0.6 + soil.lum * 1.6), moss);
    // fresh autumn leaves on top of the old litter
    let litter = frame.terrain.w * smoothstep(0.35, 0.65, d3 * 0.6 + d2 * 0.4 + canopy * 0.3 + (mud.lum - 0.3));
    let lcol = mix(vec3<f32>(0.42, 0.16, 0.03), vec3<f32>(0.5, 0.36, 0.06), hash21(floor(wp.xz * 9.0)));
    floor_c = mix(floor_c, lcol * (0.6 + mud.lum * 1.5), litter * 0.8);
    // meadow grass where the canopy opens, by season, over the soil scan
    let grass_summer = mix(vec3<f32>(0.045, 0.075, 0.018), vec3<f32>(0.09, 0.105, 0.03), d2 * 0.7 + d1 * 0.3);
    let grass_autumn = vec3<f32>(0.16, 0.13, 0.06);
    let autumn = smoothstep(0.45, 0.62, ph) * (1.0 - smoothstep(0.95, 1.0, ph));
    let grass = mix(grass_summer, grass_autumn, autumn) * (0.55 + soil.lum * 1.6);
    let open_w = smoothstep(0.15, 0.55, canopy + (d1 - 0.5) * 0.3 + (soil.lum - 0.3) * 0.4);
    var albedo = mix(grass, floor_c, open_w);
    // rock where the ground is steep
    let rock = smoothstep(-0.06, 0.06, slope - 0.4 + (d1 - 0.5) * 0.2 + (rk.lum - 0.3) * 0.5);
    let rmoss = smoothstep(0.55, 0.9, n.y + (rk.lum - 0.3)) * 0.6;
    let rock_c = mix(rk.albedo, vec3<f32>(0.07, 0.10, 0.035) * (0.7 + rk.lum), rmoss);
    albedo = mix(albedo, rock_c, rock);
    bump = mix(bump, rk.bump * 1.3, rock);
    rough = mix(rough, rk.rough, rock);
    rsh = mix(rsh, rk.shadow, rock);
    // wet ground darkens
    let wet = wetness();
    albedo *= mix(1.0, 0.55, wet * (1.0 - rock * 0.4));
    // puddles in hollows
    let pud = frame.weather.z * smoothstep(0.02, 0.22, in.hollow + (d1 - 0.5) * 0.35) * (1.0 - rock) * (1.0 - frame.season.w);
    // snow
    let snow = frame.season.w * smoothstep(0.55, 0.85, n.y + (d2 - 0.5) * 0.2 + (soil.lum - 0.3) * 0.5) * (1.0 - canopy * 0.35);
    n = normalize(n + bump * (1.0 - pud) * (1.0 - snow * 0.8));
    var spec_amt = mix(0.03, 0.25, wet);
    rough = mix(clamp(rough, 0.45, 0.95), 0.3, wet);
    if (pud > 0.5) {
        let rp = ripples(wp.xz, frame.cam_pos.w) * frame.weather.x;
        n = normalize(vec3<f32>(rp.x * 0.15, 1.0, rp.y * 0.15));
        albedo = vec3<f32>(0.02, 0.025, 0.02);
        spec_amt = 1.0;
        rough = 0.03;
    }
    albedo = mix(albedo, vec3<f32>(0.82, 0.85, 0.9), snow);
    let v = normalize(frame.cam_pos.xyz - wp);
    let l = frame.sun_dir.xyz;
    // relief self-shadow, filled in by puddles, snow and grass
    let sh = shadow_at(wp, n) * mix(1.0, rsh, (1.0 - pud) * (1.0 - snow) * open_w);
    let diff = max(dot(n, l), 0.0);
    let hv = normalize(v + l);
    let spec = pow(max(dot(n, hv), 0.0), 2.0 / (rough * rough)) * spec_amt;
    let sun = frame.sun_col.rgb * frame.sun_dir.w;
    var c = albedo * (sun * diff * sh + forest_ambient(n, canopy)) + sun * spec * sh;
    c = apply_fog(c, wp);
    o.hdr = vec4<f32>(c, 1.0);
    let mask = select(0.0, 1.0, pud > 0.5) * (1.0 - snow);
    o.aux = vec4<f32>(distance(wp, frame.cam_pos.xyz), mask, n.x, n.z);
    return o;
}

@vertex
fn vs_terrain_shadow(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    return terrain_vertex(vi).clip;
}

// =====================================================================
// weathered rocks (foreplay_core::weathered_rock archetypes, instanced)

const ROCK_HI: u32 = 17280u;   // rocks::HI_VERTS
const ROCK_LO: u32 = 1080u;    // rocks::LO_VERTS
const ROCK_INST: u32 = 293760u; // ROCK_INST_OFFSET / 16

struct RockVary {
    @builtin(position) clip: vec4<f32>,
    @location(0) wp: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) info: vec4<f32>, // mineral, deposition, tint, height01
};

fn rock_vertex(vi: u32, ii: u32) -> RockVary {
    var o: RockVary;
    let i0 = rock_data[ROCK_INST + ii * 2u];
    let i1 = rock_data[ROCK_INST + ii * 2u + 1u];
    let code = u32(i1.z);
    let base = (code & 255u) * (ROCK_HI + ROCK_LO) + (code >> 8u) * ROCK_HI + vi;
    let a = rock_data[base * 2u];
    let b = rock_data[base * 2u + 1u];
    let sc = vec3<f32>(i1.x, i1.y, i1.x);
    let c = cos(i0.w);
    let s = sin(i0.w);
    let lp = a.xyz * sc;
    let wp = i0.xyz + vec3<f32>(c * lp.x - s * lp.z, lp.y, s * lp.x + c * lp.z);
    let nl = normalize(b.xyz / sc);
    o.clip = frame.view_proj * vec4<f32>(wp, 1.0);
    o.wp = wp;
    o.normal = vec3<f32>(c * nl.x - s * nl.z, nl.y, s * nl.x + c * nl.z);
    o.info = vec4<f32>(a.w, b.w, i1.w, a.y);
    return o;
}

@vertex
fn vs_rock(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> RockVary {
    return rock_vertex(vi, ii);
}

@vertex
fn vs_rock_shadow(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> @builtin(position) vec4<f32> {
    return rock_vertex(vi, ii).clip;
}

@fragment
fn fs_rock(in: RockVary) -> MainOut {
    var o: MainOut;
    let wp = in.wp;
    var n = normalize(in.normal);
    let mineral = in.info.x;
    let dep = in.info.y;
    let tint = in.info.z;
    let canopy = canopy_at(wp);
    let rk = scan_tri_relief(4, wp * 0.55 + vec3<f32>(tint * 17.0, 0.0, tint * 5.0), wp, n, frame.relief.z);
    let fine = scan_tri(4, wp * 1.9 + vec3<f32>(3.1, tint * 9.0, 0.0), n);
    // mineral channel: warm iron-stained to cool grey stone
    let stone = mix(vec3<f32>(1.08, 0.98, 0.86), vec3<f32>(0.86, 0.92, 1.02), mineral) * (0.8 + 0.4 * tint);
    // the scan is a warm sandstone; weathered forest stone is greyer
    let raw = rk.albedo * (0.8 + fine.lum * 0.8);
    var albedo = mix(vec3<f32>(dot(raw, vec3<f32>(0.3, 0.55, 0.15))), raw, 0.35) * stone * 0.9;
    var bump = rk.bump * 1.4 + fine.bump * 0.6;
    var rough = clamp(rk.rough, 0.5, 0.95);
    // the deposition channel: moss and lichen settle on sheltered ledges,
    // more under the canopy and where it is damp
    let d1 = vnoise(wp.xz * 2.3 + wp.y * 1.7);
    let moss_w = dep * (0.55 + canopy * 0.5 + wetness() * 0.2) + (d1 - 0.5) * 0.5 + (rk.lum - 0.3) * 0.6;
    let moss = smoothstep(0.42, 0.6, moss_w);
    let moss_c = mix(vec3<f32>(0.03, 0.055, 0.015), vec3<f32>(0.07, 0.085, 0.03), d1) * (0.5 + fine.lum * 1.1);
    albedo = mix(albedo, moss_c, moss);
    bump = mix(bump, fine.bump * 0.4, moss);
    rough = mix(rough, 0.9, moss);
    // pale lichen crusts on the bare open faces
    let lichen = smoothstep(0.8, 0.95, vnoise(wp.xz * 11.0 + wp.y * 7.0 + 7.0) * 0.7 + fine.lum * 0.6) * (1.0 - moss) * (1.0 - canopy * 0.6);
    albedo = mix(albedo, vec3<f32>(0.26, 0.28, 0.2), lichen * 0.45);
    // autumn leaves caught on the ledges
    let leaves = frame.terrain.w * smoothstep(0.55, 0.75, dep + vnoise(wp.xz * 8.0) * 0.4) * canopy;
    let mud = scan_tri(6, wp * 0.55, n);
    albedo = mix(albedo, mud.albedo * vec3<f32>(1.3, 0.9, 0.6), leaves);
    // soil splash and contact darkening where the rock meets the ground
    let foot = 1.0 - smoothstep(-0.05, 0.3, in.info.w);
    albedo = mix(albedo, mud.albedo * 0.7, foot * 0.6);
    let ao = mix(0.45, 1.0, smoothstep(-0.15, 0.4, in.info.w)) * (1.0 - canopy * 0.4);
    let wet = wetness();
    albedo *= mix(1.0, 0.5, wet * (1.0 - moss * 0.5));
    let snow = frame.season.w * smoothstep(0.45, 0.8, n.y + dep * 0.4 + (d1 - 0.5) * 0.3);
    albedo = mix(albedo, vec3<f32>(0.83, 0.86, 0.91), snow);
    n = normalize(n + bump * (1.0 - snow * 0.8));
    rough = mix(rough, 0.25, wet * (1.0 - moss));
    let v = normalize(frame.cam_pos.xyz - wp);
    let l = frame.sun_dir.xyz;
    let sh = shadow_at(wp, n) * mix(1.0, rk.shadow, (1.0 - moss) * (1.0 - snow));
    let diff = max(dot(n, l), 0.0);
    let hv = normalize(v + l);
    let spec = pow(max(dot(n, hv), 0.0), 2.0 / (rough * rough)) * mix(0.04, 0.35, wet);
    let sun = frame.sun_col.rgb * frame.sun_dir.w;
    var col = albedo * (sun * diff * sh + forest_ambient(n, canopy_at(in.wp)) * ao) + sun * spec * sh * diff;
    col = apply_fog(col, wp);
    o.hdr = vec4<f32>(col, 1.0);
    o.aux = vec4<f32>(distance(wp, frame.cam_pos.xyz), 0.0, 0.0, 1.0);
    return o;
}

// =====================================================================
// sky

fn sky_colour(d: vec3<f32>) -> vec3<f32> {
    let up = clamp(d.y, -0.2, 1.0);
    let hor = pow(1.0 - max(up, 0.0), 4.0);
    var c = mix(frame.sky_col.rgb, frame.horizon_col.rgb, hor);
    if (up < 0.0) {
        c = frame.fog.rgb;
    }
    let sd = max(dot(d, frame.sun_dir.xyz), 0.0);
    let sun = frame.sun_col.rgb * frame.sun_dir.w;
    c += sun * (pow(sd, 8.0) * 0.12 + pow(sd, 64.0) * 0.25) * (1.0 - frame.sky_col.w * 0.6);
    c += sun * smoothstep(0.9995, 0.99975, sd) * 40.0 * (1.0 - frame.sky_col.w);
    // clouds on a plane far above
    if (d.y > 0.01) {
        let p = d.xz / d.y * 0.6 + vec2<f32>(frame.cam_pos.w * 0.004, 0.0);
        let cov = frame.sky_col.w;
        let cl = smoothstep(0.62 - cov * 0.5, 0.95 - cov * 0.3, fbm2(p * 1.3, 5));
        let lit = mix(vec3<f32>(0.55, 0.57, 0.62) * (0.4 + frame.sun_dir.w * 0.25), vec3<f32>(1.0) * (0.25 + frame.sun_dir.w * 0.6), 0.5 + 0.5 * sd);
        c = mix(c, lit * (frame.horizon_col.rgb + 0.3), cl * smoothstep(0.01, 0.15, d.y));
    }
    return c;
}

struct SkyVary {
    @builtin(position) clip: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_sky(@builtin(vertex_index) vi: u32) -> SkyVary {
    var o: SkyVary;
    let p = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u)) * 2.0 - 1.0;
    o.clip = vec4<f32>(p, 0.0, 1.0);
    o.ndc = p;
    return o;
}

@fragment
fn fs_sky(in: SkyVary) -> MainOut {
    var o: MainOut;
    let w = frame.inv_view_proj * vec4<f32>(in.ndc, 0.5, 1.0);
    let d = normalize(w.xyz / w.w - frame.cam_pos.xyz);
    o.hdr = vec4<f32>(mix(sky_colour(d), haze_colour(d), haze_share(d, 1e5)), 1.0);
    o.aux = vec4<f32>(1e5, 0.0, 0.0, 1.0);
    return o;
}

// =====================================================================
// rain, snow and falling leaves: stateless, wrapped in a box around the eye

struct PartVary {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) col: vec4<f32>,
    @location(2) wp: vec3<f32>,
    @location(3) @interpolate(flat) kind: u32,
};

fn hash3u(i: u32) -> vec3<f32> {
    let f = f32(i);
    return vec3<f32>(hash11(f * 0.131 + 0.7), hash11(f * 0.173 + 3.1), hash11(f * 0.219 + 5.3));
}

@vertex
fn vs_particle(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> PartVary {
    var o: PartVary;
    let kind = draw.kind; // 0 rain, 1 snow, 2 leaves
    let r = hash3u(ii + kind * 100003u);
    let t = frame.cam_pos.w;
    var box = vec3<f32>(36.0, 22.0, 36.0);
    var vel = vec3<f32>(frame.wind.x * frame.wind.z * 0.6, -8.5, frame.wind.y * frame.wind.z * 0.6);
    if (kind == 1u) {
        vel = vec3<f32>(frame.wind.x * frame.wind.z * 0.35 + sin(t * 0.7 + r.x * 30.0) * 0.4, -1.1, frame.wind.y * frame.wind.z * 0.35 + cos(t * 0.6 + r.z * 30.0) * 0.4);
    } else if (kind == 2u) {
        box = vec3<f32>(50.0, 24.0, 50.0);
        vel = vec3<f32>(frame.wind.x * frame.wind.z * 0.5 + sin(t * 1.3 + r.x * 20.0) * 0.6, -0.9, frame.wind.y * frame.wind.z * 0.5 + cos(t * 1.1 + r.z * 20.0) * 0.6);
    }
    let cam = frame.cam_pos.xyz;
    let p0 = r * box + vel * t;
    let wp = cam + (fract((p0 - cam) / box) - 0.5) * box;
    var cu = array<vec2<f32>, 6>(vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0));
    let c = cu[vi % 6u];
    let to_eye = normalize(cam - wp);
    var p = wp;
    if (kind == 0u) {
        let dir = normalize(vel);
        let side = normalize(cross(dir, to_eye));
        let d = distance(cam, wp);
        // short streaks (motion blur of ~1/40 s), faded in the first metres so
        // drops next to the lens never smear across the frame
        p = wp + side * c.x * 0.004 + dir * c.y * 0.16;
        let near = smoothstep(1.5, 5.0, d);
        o.col = vec4<f32>(sky_ambient(vec3<f32>(0.0, 1.0, 0.0)) * 1.1 + 0.04, 0.16 * near);
    } else if (kind == 1u) {
        let side = normalize(cross(vec3<f32>(0.0, 1.0, 0.0), to_eye));
        let upv = cross(to_eye, side);
        p = wp + (side * c.x + upv * c.y) * 0.018;
        o.col = vec4<f32>(vec3<f32>(0.9, 0.92, 0.96) * (sky_ambient(vec3<f32>(0.0, 1.0, 0.0)) + frame.sun_col.rgb * frame.sun_dir.w * 0.5), 0.9);
    } else {
        // a tumbling leaf
        let ang = t * (2.0 + r.y * 3.0) + r.x * 20.0;
        let ax = normalize(vec3<f32>(cos(ang), sin(ang * 0.7) * 0.6, sin(ang)));
        let nn = normalize(cross(ax, vec3<f32>(sin(ang * 1.3), 1.0, cos(ang * 0.9))));
        let side = normalize(cross(nn, ax));
        p = wp + ax * (c.y * 0.5 + 0.5) * 0.07 + side * c.x * 0.03;
        let pick = hash11(r.x * 91.0);
        var lc = mix(vec3<f32>(0.55, 0.12, 0.03), vec3<f32>(0.62, 0.42, 0.05), pick);
        lc = mix(lc, vec3<f32>(0.25, 0.12, 0.05), step(0.8, hash11(r.z * 37.0)));
        let lit = frame.sun_col.rgb * frame.sun_dir.w * (0.5 + 0.5 * abs(dot(nn, frame.sun_dir.xyz))) + sky_ambient(nn);
        o.col = vec4<f32>(lc * lit, 1.0);
    }
    o.uv = vec2<f32>(c.x, c.y * 0.5 + 0.5);
    o.wp = p;
    o.kind = kind;
    o.clip = frame.view_proj * vec4<f32>(p, 1.0);
    return o;
}

@fragment
fn fs_particle(in: PartVary) -> MainOut {
    var o: MainOut;
    var a = in.col.a;
    if (in.kind == 1u) {
        let r = length(vec2<f32>(in.uv.x, in.uv.y * 2.0 - 1.0));
        a *= smoothstep(1.0, 0.4, r);
    } else if (in.kind == 2u) {
        if (leaf_sdf(0u, in.uv, 0.6) > 0.0) {
            discard;
        }
    } else {
        a *= 1.0 - abs(in.uv.x);
    }
    let c = apply_fog(in.col.rgb, in.wp);
    o.hdr = vec4<f32>(c * select(a, 1.0, in.kind == 2u), a);
    o.aux = vec4<f32>(distance(in.wp, frame.cam_pos.xyz), 0.0, 0.0, 1.0);
    return o;
}
