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
    let flut = sin(tm * (7.0 + phase * 6.0) + phase * 40.0) * frame.wind.z * 0.035 * flex * stiff_damp;
    let s2 = normalize(side + n0 * flut);
    var local = vec3<f32>(l.px, l.py, l.pz) + ax * (c.y * size) + s2 * (c.x * size * aspect * 0.5);
    // the tip droops a little (curved blade): the quad's far edge bends down
    local -= n0 * (c.y * c.y * curl * size * 0.18);
    let h01 = l.py / max(a.height, 0.1);
    var wp = tree_world(t, a, local);
    if (frame.mode.x != 2u) {
        let dist_cam = max(distance(wp, frame.cam_pos.xyz), 0.5);
        let proj_px = (size * t.scale / dist_cam) * frame.lod_pos.w;
        let guarded = guard_foliage_jitter(flora_dyn, h01, a.height * t.scale * 0.35, flex, phase, proj_px);
        let legacy = wind_offset(h01, flex, phase, t.hue, a.height * t.scale, tm);
        let wind_disp = mix(legacy, guarded, select(0.0, 0.85, (flora_dyn.instance_flags & GPU_INSTANCE_LEANS) != 0u));
        wp += wind_disp * select(1.0, 0.0, t.state == 2u);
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
    let trans = (max(-ndl, 0.0) * 0.6 + pow(max(dot(-v, l), 0.0), 6.0) * 0.9) * 0.6;
    let tcol = albedo * vec3<f32>(1.6, 1.9, 0.9);
    let h = normalize(v + l);
    let rough = mix(0.45, 0.12, wet);
    let spec = pow(max(dot(n, h), 0.0), 2.0 / (rough * rough)) * mix(0.04, 0.25, wet) * diff;
    let sun = frame.sun_col.rgb * frame.sun_dir.w;
    var base = albedo * mix(1.0, 0.65, wet);
    base = mix(base, vec3<f32>(0.85, 0.88, 0.92), snow);
    let amb = sky_ambient(n) * pow(ao, 1.25) * 0.85;
    // skylight passing through the blade from behind: what keeps an overcast
    // canopy green instead of black
    let sky_through = sky_ambient(-n) * ao * 0.45 * (1.0 - snow);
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
        let guarded = guard_foliage_jitter(flora_dyn, h01, a.height * t.scale * 0.35, flex, phase, proj_px);
        let legacy = wind_offset(h01, flex, phase, t.hue, a.height * t.scale, frame.cam_pos.w);
        wp += mix(legacy, guarded, select(0.0, 0.85, (flora_dyn.instance_flags & GPU_INSTANCE_LEANS) != 0u));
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

// Bark relief: (albedo multiplier, bump along around, bump along length)
fn bark_pattern(p: u32, uv: vec2<f32>, h: f32) -> vec3<f32> {
    let q = vec2<f32>(uv.x * 9.0, uv.y * 9.0);
    switch p {
        case 1u: { // smooth (beech): faint mottling
            let m = fbm2(q * vec2<f32>(1.0, 0.5), 3);
            return vec3<f32>(0.85 + 0.3 * m, 0.0, 0.0);
        }
        case 2u: { // birch: white with dark lenticels, black at the base
            let lent = smoothstep(0.55, 0.75, vnoise(vec2<f32>(uv.x * 5.0, uv.y * 26.0)) * vnoise(vec2<f32>(uv.x * 18.0, uv.y * 3.0)) * 1.8);
            let base = smoothstep(2.2, 0.4, h) * (0.5 + 0.5 * vnoise(q * 2.0));
            let m = 1.0 - lent * 0.8 - base * 0.75;
            return vec3<f32>(m, 0.0, lent * 0.6);
        }
        case 3u: { // plates (pine, spruce)
            let c = vnoise(vec2<f32>(uv.x * 7.0, uv.y * 4.0) + vnoise(q) * 0.8);
            let crack = smoothstep(0.42, 0.5, abs(fract(c * 3.0) - 0.5) * 2.0);
            return vec3<f32>(0.7 + 0.4 * c - crack * 0.4, crack * 0.6, crack * 0.3);
        }
        default: { // furrowed (oak, maple): vertical ridges that wander and split
            let w = vnoise(vec2<f32>(uv.x * 5.0, uv.y * 1.2)) * 1.6 + vnoise(vec2<f32>(uv.x * 11.0, uv.y * 3.0)) * 0.5;
            let ridge = abs(sin((uv.x * 13.0 + w) * PI));
            let fur = smoothstep(0.15, 0.7, ridge) * (0.75 + 0.25 * vnoise(q * vec2<f32>(1.0, 3.0)));
            return vec3<f32>(0.45 + 0.75 * fur, (fur - 0.5) * 1.4, 0.0);
        }
    }
}

@fragment
fn fs_bark(in: BarkVary) -> MainOut {
    var o: MainOut;
    if (dither_out(in.clip, in.info.y)) {
        discard;
    }
    let pat = bark_pattern(u32(in.info.x), in.uv, in.h_local);
    var n = normalize(in.normal);
    // bend the normal around the trunk by the relief
    let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.y) > 0.9);
    let tang = normalize(cross(up, n));
    n = normalize(n + tang * pat.y * 0.5);
    var albedo = in.col_ao.rgb * pat.x;
    // moss on the lower trunk, more where it is damp; logs get mossy as they rot
    let moss_amt = clamp((1.0 - in.h_local / 2.5) * 0.4 + in.info.z * 0.8 + wetness() * 0.15, 0.0, 1.0) * smoothstep(0.3, 0.7, vnoise(in.wp.xz * 3.0 + in.wp.y * 2.0));
    albedo = mix(albedo, vec3<f32>(0.10, 0.16, 0.04), moss_amt * select(0.6, 1.0, in.info.w > 1.5));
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
    let sh = shadow_at(in.wp, n);
    let diff = max(dot(n, l), 0.0);
    let hv = normalize(v + l);
    let wet_eff = max(wet, cr.wet_sheen);
    let spec = pow(max(dot(n, hv), 0.0), mix(8.0, 60.0, wet_eff)) * mix(0.02, 0.3, wet_eff);
    let sun = frame.sun_col.rgb * frame.sun_dir.w;
    let ao = in.col_ao.w;
    // bark sits in the shade of its own crown: less open sky than a leaf
    let amb = sky_ambient(n) * ao * mix(0.55, 0.8, clamp(n.y, 0.0, 1.0));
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
    o.a = vec4<f32>(in.col_ao.w, pat.x * 0.5, 0.0, 1.0);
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
        c = albedo * (frame.sun_col.rgb * frame.sun_dir.w * max(dot(n, frame.sun_dir.xyz), 0.0) * sh + sky_ambient(n) * s.a.x);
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
    // forest floor: old leaf litter, needles, soil, moss
    var floor_c = mix(vec3<f32>(0.075, 0.05, 0.03), vec3<f32>(0.16, 0.10, 0.05), d2 * 0.7 + d3 * 0.3);
    let moss = smoothstep(0.55, 0.75, d1) * (0.3 + wetness() * 0.3);
    floor_c = mix(floor_c, vec3<f32>(0.06, 0.10, 0.025), moss);
    // fresh autumn leaves on the ground
    let litter = frame.terrain.w * smoothstep(0.35, 0.65, d3 * 0.6 + d2 * 0.4 + canopy * 0.3);
    let lcol = mix(vec3<f32>(0.42, 0.16, 0.03), vec3<f32>(0.5, 0.36, 0.06), hash21(floor(wp.xz * 9.0)));
    floor_c = mix(floor_c, lcol, litter * 0.8);
    // meadow grass where the canopy opens, by season
    let grass_summer = mix(vec3<f32>(0.045, 0.075, 0.018), vec3<f32>(0.09, 0.105, 0.03), d2 * 0.7 + d1 * 0.3);
    let grass_autumn = vec3<f32>(0.16, 0.13, 0.06);
    let autumn = smoothstep(0.45, 0.62, ph) * (1.0 - smoothstep(0.95, 1.0, ph));
    let grass = mix(grass_summer, grass_autumn, autumn);
    var albedo = mix(grass, floor_c, smoothstep(0.15, 0.55, canopy + (d1 - 0.5) * 0.3));
    // rock on steep ground
    let rock = smoothstep(0.32, 0.5, slope + (d1 - 0.5) * 0.2);
    albedo = mix(albedo, vec3<f32>(0.24, 0.23, 0.21) * (0.7 + 0.5 * d2), rock);
    // wet ground darkens
    let wet = wetness();
    albedo *= mix(1.0, 0.55, wet * (1.0 - rock * 0.4));
    // puddles in hollows
    let pud = frame.weather.z * smoothstep(0.02, 0.22, in.hollow + (d1 - 0.5) * 0.35) * (1.0 - rock) * (1.0 - frame.season.w);
    // snow
    let snow = frame.season.w * smoothstep(0.55, 0.85, n.y + (d2 - 0.5) * 0.2) * (1.0 - canopy * 0.35);
    // bump
    let bump = vec3<f32>(vnoise(wp.xz * 5.0 + 1.3) - 0.5, 0.0, vnoise(wp.xz * 5.0 + 7.1) - 0.5) * 0.35 * (1.0 - pud) * (1.0 - snow);
    n = normalize(n + bump);
    var spec_amt = mix(0.02, 0.25, wet);
    var rough = mix(0.8, 0.35, wet);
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
    let sh = shadow_at(wp, n);
    let diff = max(dot(n, l), 0.0);
    let hv = normalize(v + l);
    let spec = pow(max(dot(n, hv), 0.0), 2.0 / (rough * rough)) * spec_amt;
    let sun = frame.sun_col.rgb * frame.sun_dir.w;
    let ao = 1.0 - canopy * 0.55;
    var c = albedo * (sun * diff * sh + sky_ambient(n) * ao) + sun * spec * sh;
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
    o.hdr = vec4<f32>(sky_colour(d), 1.0);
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
