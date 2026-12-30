// SPDX-License-Identifier: MPL-2.0
// GPU-driven forest: every plant is tested against the view each frame and
// sorted into draw buckets (archetype x detail level). No CPU work per tree.

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> trees: array<Tree>;
@group(0) @binding(2) var<storage, read> archs: array<Arch>;
@group(0) @binding(3) var<storage, read> buckets: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read_write> vis: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read_write> args: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> vis_wind: array<vec4<f32>>;
@group(0) @binding(7) var<uniform> flora_dyn: FloraDynamicState;

const NB: u32 = 8u;
const FERN: u32 = 9u;           // species::FIRST_UNDERSTORY
const HAZEL: u32 = 10u;
// species below this are broadleaf trees
const BROADLEAVES: u32 = 4u;
const CAP1: f32 = 0.50;
const CAP2: f32 = 0.25;
const CAP3: f32 = 0.12;
const CAP4: f32 = 0.055;
const CAP5: f32 = 0.025;

// Compute once per visible standing tree: (horiz_x, horiz_z, droop_y, gust) at h01 = 1.0.
fn compute_tree_wind(t: Tree, a: Arch) -> vec4<f32> {
    if (tree_state(t) != 1u) {
        return vec4<f32>(0.0);
    }
    let gust = tree_gust(vec2<f32>(t.px, t.pz));
    let ht = a.height * t.scale;
    let tm = frame.cam_pos.w;
    let lean = trunk_lean(1.0, t.hue, ht, tm, gust);
    var own = flora_dyn;
    own.wind_speed_mps *= gust;
    own.prev_time_sec += t.hue * 23.0;
    own.curr_time_sec += t.hue * 23.0;
    let lever_m = 0.35 * ht;
    let dt = max(own.curr_time_sec - own.prev_time_sec, 1e-4);
    let stiffness_scale = clamp(1.15 - own.lean_stiffness * 0.75, 0.20, 1.0);
    let k_scale = 0.4 + 0.6 * stiffness_scale;
    let prev_off = koopman_wind_offset(own.koopman, 1.0, lever_m, own.prev_time_sec, own.wind_speed_mps, own.snow_load) * k_scale;
    let curr_off = koopman_wind_offset(own.koopman, 1.0, lever_m, own.curr_time_sec, own.wind_speed_mps, own.snow_load) * k_scale;
    let delta = curr_off - prev_off;
    let max_step = min(max(own.max_frame_disp_m, 1e-4), max(own.max_angular_vel_rad_s, 0.1) * max(lever_m, 0.1) * dt);
    let d_len = length(delta);
    var guarded = curr_off;
    if (d_len > max_step) {
        guarded = prev_off + delta * (max_step / d_len);
    }
    let leans = (flora_dyn.instance_flags & GPU_INSTANCE_LEANS) != 0u;
    let total = lean + guarded * select(0.0, 0.85, leans);
    return vec4<f32>(total.x, total.z, total.y, gust);
}

fn push(b: u32, tree: u32, fade: f32, frac: f32, wind: vec4<f32>) {
    let slot = atomicAdd(&args[b * 12u + 1u], 1u);
    let bk = buckets[b];
    if (slot < bk.y) {
        vis[bk.x + slot] = vec2<u32>(tree, pack2x16unorm(vec2<f32>(fade, frac)));
        vis_wind[bk.x + slot] = wind;
    }
}

@compute @workgroup_size(256)
fn cull(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= arrayLength(&trees)) {
        return;
    }
    let t = trees[i];
    if (tree_state(t) == 0u) {
        return;
    }
    let a = archs[t.arch];
    let is_shadow = frame.mode.x == 1u;
    let is_sh1 = is_shadow && frame.mode.z == 1u;
    let base = vec3<f32>(t.px, t.py, t.pz);
    // near the eye the ferns are Tessera's (floor.rs); shadow passes skip tiny ferns
    if (a.species == FERN && (is_shadow || distance(base.xz, frame.lod_pos.xz) < frame.shadow_dir.w)) {
        return;
    }
    // Cascade 1 (37 cm/texel) skips sub-texel shrubs and understory.
    if (is_sh1 && (a.species == HAZEL || a.height * t.scale < 4.5)) {
        return;
    }
    var c = base + vec3<f32>(0.0, a.height * 0.5 * t.scale, 0.0);
    var r = a.radius * t.scale;
    if (t.fall > 0.0) {
        c = base;
        r = (a.radius + a.height * 0.5) * t.scale;
    }
    // Cascade 1 excludes trees whose entire shadow footprint already lies inside cascade 0.
    if (is_sh1) {
        let p0 = frame.shadow0 * vec4<f32>(c, 1.0);
        if (max(abs(p0.x), abs(p0.y)) + r / 45.0 < 0.94) {
            return;
        }
    }
    for (var k = 0u; k < 6u; k++) {
        let p = frame.planes[k];
        if (dot(p.xyz, c) + p.w < -r) {
            return;
        }
    }
    let d = max(distance(c, frame.lod_pos.xyz) - r * 0.5, 0.5);
    let m = a.height * t.scale / d * frame.lod_pos.w;
    if (m < frame.lod.w) {
        return;
    }
    let b0 = t.arch * NB;
    let is_log = tree_state(t) == 2u;
    // Cascade 1: impostor-only for standing trees, level 5 for fallen logs.
    if (is_sh1) {
        if (!is_log) {
            push(b0 + 7u, i, 0.0, CAP5, vec4<f32>(0.0));
            return;
        }
        if (m < frame.lod.w * 4.0) {
            return;
        }
        push(b0 + 5u, i, 1.0, CAP5, vec4<f32>(0.0));
        return;
    }
    // leaves per square pixel of the plant's projected height, at least a handful
    let want = max(frame.lod.x * m * m, 24.0);
    var frac = clamp(want / f32(max(a.leaf_count, 1u)), 0.0005, 1.0);
    // small plants switch to impostors later (in pixels)
    let small = clamp(a.height * t.scale / 18.0, 0.35, 1.0);
    let imp_lo = frame.lod.y * small;
    let imp_hi = frame.lod.z * small;
    var mesh_fade = 1.0;
    if (is_shadow) {
        // Cascade 0: no double crossfade; switch cleanly to imp_far below imp_lo * 1.15.
        if (!is_log && m < imp_lo * 1.15) {
            push(b0 + 7u, i, 0.0, frac, vec4<f32>(0.0));
            return;
        }
    } else if (!is_log && m <= imp_lo) {
        push(b0 + 7u, i, 0.0, frac, vec4<f32>(0.0));
        return;
    } else if (!is_log && m < imp_hi) {
        let f = clamp((m - imp_lo) / (imp_hi - imp_lo), 0.0, 1.0);
        push(b0 + 6u, i, f, frac, vec4<f32>(0.0));
        mesh_fade = f;
    }
    if (is_log && m < frame.lod.w * 4.0) {
        return;
    }
    if (is_shadow) {
        // Cascade 0 caps shadow mesh detail to level >= 2 (max CAP2 scaled leaves, bark_n[2]).
        frac = min(frac, CAP2);
    } else {
        // a shrub or young tree close by keeps its thin stems and many leaves near their own size
        let close = smoothstep(50.0, 220.0, m);
        if (a.species == HAZEL) {
            frac = max(frac, 0.7 * close);
        } else if (a.species < BROADLEAVES && a.height * t.scale < 11.0) {
            frac = max(frac, 0.4 * close);
        }
    }
    var level = 5u;
    if (frac > CAP1) {
        level = 0u;
    } else if (frac > CAP2) {
        level = 1u;
    } else if (frac > CAP3) {
        level = 2u;
    } else if (frac > CAP4) {
        level = 3u;
    } else if (frac > CAP5) {
        level = 4u;
    }
    // Guarantee every impostor cross-fading tree uses the dither-capable pipeline (level >= 3).
    if (!is_shadow && mesh_fade < 0.999) {
        level = max(level, 3u);
    }
    let wind = compute_tree_wind(t, a);
    push(b0 + level, i, mesh_fade, frac, wind);
}

// Clamp counts to bucket capacity and copy them to the leaf / impostor draws.
@compute @workgroup_size(64)
fn finalize(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    if (b >= arrayLength(&buckets)) {
        return;
    }
    let n = min(atomicLoad(&args[b * 12u + 1u]), buckets[b].y);
    atomicStore(&args[b * 12u + 1u], n);
    atomicStore(&args[b * 12u + 7u], n);
}
