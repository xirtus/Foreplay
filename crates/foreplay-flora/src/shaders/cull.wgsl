// SPDX-License-Identifier: MPL-2.0
// GPU-driven forest: every plant is tested against the view each frame and
// sorted into draw buckets (archetype x detail level). No CPU work per tree.

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> trees: array<Tree>;
@group(0) @binding(2) var<storage, read> archs: array<Arch>;
@group(0) @binding(3) var<storage, read> buckets: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read_write> vis: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read_write> args: array<atomic<u32>>;

const NB: u32 = 5u;
const FERN: u32 = 9u;           // species::FIRST_UNDERSTORY
const HAZEL: u32 = 10u;
// species below this are broadleaf trees
const BROADLEAVES: u32 = 4u;
const CAP1: f32 = 0.3;
const CAP2: f32 = 0.09;
const CAP3: f32 = 0.03;

fn push(b: u32, tree: u32, fade: f32, frac: f32) {
    let slot = atomicAdd(&args[b * 8u + 1u], 1u);
    let bk = buckets[b];
    if (slot < bk.y) {
        vis[bk.x + slot] = vec2<u32>(tree, pack2x16unorm(vec2<f32>(fade, frac)));
    }
}

@compute @workgroup_size(256)
fn cull(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= arrayLength(&trees)) {
        return;
    }
    let t = trees[i];
    if (t.state == 0u) {
        return;
    }
    let a = archs[t.arch];
    let base = vec3<f32>(t.px, t.py, t.pz);
    // near the eye the ferns are Tessera's (floor.rs)
    if (a.species == FERN && distance(base.xz, frame.lod_pos.xz) < frame.shadow_dir.w) {
        return;
    }
    var c = base + vec3<f32>(0.0, a.height * 0.5 * t.scale, 0.0);
    var r = a.radius * t.scale;
    if (t.fall > 0.0) {
        c = base;
        r = (a.radius + a.height * 0.5) * t.scale;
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
    // leaves per square pixel of the plant's projected height, at least a handful
    let want = max(frame.lod.x * m * m, 24.0);
    var frac = clamp(want / f32(max(a.leaf_count, 1u)), 0.0005, 1.0);
    // small plants switch to impostors later (in pixels)
    let small = clamp(a.height * t.scale / 18.0, 0.35, 1.0);
    let imp_lo = frame.lod.y * small;
    let imp_hi = frame.lod.z * small;
    let b0 = t.arch * NB;
    var mesh_fade = 1.0;
    let is_log = t.state == 2u;
    if (!is_log && m < imp_hi) {
        let f = clamp((m - imp_lo) / (imp_hi - imp_lo), 0.0, 1.0);
        push(b0 + 4u, i, f, frac);
        if (f <= 0.0) {
            return;
        }
        mesh_fade = f;
    }
    if (is_log && m < frame.lod.w * 4.0) {
        return;
    }
    // a shrub or young tree close by keeps its thin stems and many leaves near their own size
    let close = smoothstep(50.0, 220.0, m);
    if (a.species == HAZEL) {
        frac = max(frac, 0.7 * close);
    } else if (a.species < BROADLEAVES && a.height * t.scale < 11.0) {
        frac = max(frac, 0.4 * close);
    }
    var level = 3u;
    if (frac > CAP1) {
        level = 0u;
    } else if (frac > CAP2) {
        level = 1u;
    } else if (frac > CAP3) {
        level = 2u;
    }
    push(b0 + level, i, mesh_fade, frac);
}

// Clamp counts to bucket capacity and copy them to the leaf draws.
@compute @workgroup_size(64)
fn finalize(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    if (b >= arrayLength(&buckets)) {
        return;
    }
    let n = min(atomicLoad(&args[b * 8u + 1u]), buckets[b].y);
    atomicStore(&args[b * 8u + 1u], n);
    atomicStore(&args[b * 8u + 5u], n);
}
