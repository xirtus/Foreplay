// SPDX-License-Identifier: MPL-2.0
// Many small grains from few simulated clumps.
//   link         every clump goes into a hashed grid
//   form         a clump looks at its neighbours: how the sand round it is spread, which way is out,
//                and from both how many grains it is worth
//   scan_blocks  deterministic per-256-clump exclusive prefix sum (reuses dead `next` and `heads`)
//   scan_roots   exclusive prefix sum over block totals + merged `tally` (dispatch & draw args)
//   deal         deterministic zero-atomic chunk emission in exact input order
//   grind        places the grains of four chunks (raw sim `GRIST_WGSL` OR fused in-place crystal)
struct Settings {
    view_proj: mat4x4f,
    eye: vec4f,    // w: pixels that one metre covers at one metre
    grain: vec4f,  // radius, least radius in pixels, layers of grains over a clump, cell of the grid
    count: vec4u,  // clumps, mask of the grid, chunks there is room for, most chunks for one clump
    pack: vec4u,   // x: 0 = raw sim GRIST_WGSL, 1 = fused in-place crystal; y: scan block count; z: mat count
}
struct CrystalMat {
    color_a: vec4f,  // xyz linear color A, w = wet_darken
    color_b: vec4f,  // xyz linear color B, w = reserved
    shape_bits: u32, // cleavage_planes | (angularity<<8) | (glint<<16) | (rough<<24)
    seed_salt: u32,
    pad0: u32,
    pad1: u32,
}
struct Clump { at: vec3f, spacing: f32, velocity: vec3f, wet: f32, seed: u32, spread: f32, pad: vec2f }
// where the grains of a clump may lie: `a`, `b`, `c` turn a point of the unit ball into an offset
struct Form { a: vec4f, b: vec4f, c: vec4f, out: vec4f } // w: grains wanted, their radius, open, heaped
struct Grain { at: vec3f, radius: f32, packed: vec4u }

@group(0) @binding(0) var<uniform> s: Settings;
@group(0) @binding(1) var<storage, read> clumps: array<Clump>;
@group(0) @binding(2) var<storage, read_write> heads: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> next: array<u32>;
@group(0) @binding(4) var<storage, read_write> forms: array<Form>;
@group(0) @binding(5) var<storage, read_write> chunks: array<vec2u>;
// chunks wanted, chunks dealt, the arguments for `grind` (3) and for drawing (4), clumps that get any
@group(0) @binding(6) var<storage, read_write> sums: array<atomic<u32>, 10>;
@group(0) @binding(7) var<storage, read_write> grains: array<Grain>;
@group(0) @binding(8) var<uniform> materials: array<CrystalMat, 8>;

const CHUNK = 16u;
const MOST_SEEN = 192u; // clumps looked at in one crowded spot
const SCAN_WG = 256u;

var<workgroup> wg_scan: array<u32, 256>;

fn slot(c: vec3i) -> u32 {
    let q = bitcast<vec3u>(c) * vec3u(73856093u, 19349663u, 83492791u);
    return (q.x ^ q.y ^ q.z) & s.count.y;
}
fn cell(p: vec3f) -> vec3i { return vec3i(floor(p / s.grain.w)); }
fn mixed(q: vec3u) -> vec3u {
    var v = q * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y; v ^= v >> vec3u(16u);
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y; return v;
}
fn luck(a: u32, b: u32, c: u32) -> vec3f { return vec3f(mixed(vec3u(a, b, c)) >> vec3u(8u)) / 16777216.; }

@compute @workgroup_size(64) fn link(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x; if (i >= s.count.x) { return; }
    next[i] = atomicExchange(&heads[slot(cell(clumps[i].at))], i + 1u);
}

@compute @workgroup_size(64) fn form(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x; if (i >= s.count.x) { return; }
    let me = clumps[i]; let gap = me.spacing; var f = Form();
    // out of the picture: nothing. The margin is eight clumps wide.
    let v = s.view_proj * vec4f(me.at, 1.); let far = distance(me.at, s.eye.xyz);
    let lens = max(length(vec3f(s.view_proj[0].x, s.view_proj[1].x, s.view_proj[2].x)), length(vec3f(s.view_proj[0].y, s.view_proj[1].y, s.view_proj[2].y)));
    let edge = abs(v.w) + 8. * gap * lens;
    if (v.w < -8. * gap || abs(v.x) > edge || abs(v.y) > edge || gap <= 0.) { forms[i] = f; return; }

    let reach = s.grain.w; let c0 = cell(me.at);
    var w = 1.; var m = vec3f(0.); var cx = vec3f(0.); var cy = vec3f(0.); var cz = vec3f(0.); var seen = 0u; var near = 0.;
    for (var k = 0; k < 27; k++) {
        let c = c0 + vec3i(k % 3, (k / 3) % 3, k / 9) - 1;
        for (var j = atomicLoad(&heads[slot(c)]); j != 0u && seen < MOST_SEEN; j = next[j - 1u]) {
            let q = clumps[j - 1u].at;
            // two cells can share a slot: each clump counts only in its own
            if (j - 1u == i || any(cell(q) != c)) { continue; }
            seen++; let d = q - me.at; let t = 1. - dot(d, d) / (reach * reach); if (t <= 0.) { continue; }
            let a = t * t; w += a; near += a; m += a * d; cx += a * d * d.x; cy += a * d * d.y; cz += a * d * d.z;
        }
    }
    m /= w; cx = cx / w - m * m.x; cy = cy / w - m * m.y; cz = cz / w - m * m.z;
    // a clump with sand all round spreads as reach^2 / 9 along every axis
    let full = 9. / (reach * reach); let heaped = smoothstep(.8, 3.5, near); let lean = length(m) / reach;
    let open = mix(1., smoothstep(.05, .16, lean), heaped); let n = select(vec3f(0., 1., 0.), -m / max(lean * reach, 1e-9), lean > 1e-4);
    let loose = max(me.spread, .1) * gap; let snug = .95 * gap;
    f.a = vec4f(mix(vec3f(loose, 0., 0.), snug * (vec3f(.2, 0., 0.) + .8 * full * cx), heaped), 0.);
    f.b = vec4f(mix(vec3f(0., loose, 0.), snug * (vec3f(0., .2, 0.) + .8 * full * cy), heaped), 0.);
    f.c = vec4f(mix(vec3f(0., 0., loose), snug * (vec3f(0., 0., .2) + .8 * full * cz), heaped), 0.);
    // what falls fast is drawn out along its way, so a stream runs together and does not bead
    let fast = length(me.velocity);
    if (fast > .01) {
        let d = me.velocity / fast; let long = min(fast * .006 / gap, 2.5);
        f.a += vec4f(d * dot(d, f.a.xyz) * long, 0.); f.b += vec4f(d * dot(d, f.b.xyz) * long, 0.); f.c += vec4f(d * dot(d, f.c.xyz) * long, 0.);
    }

    // grains as small as they are, or as a pixel can still show
    let r = max(s.grain.x, s.grain.y * max(far, .01) / s.eye.w);
    let want = s.grain.z * gap * gap / (3.14159 * r * r); let most = f32(s.count.w * CHUNK);
    let k = min(want, most); let n_grains = max(k * open, 1.);
    f.a.w = n_grains; f.b.w = r * sqrt(want / k); f.c.w = open; f.out = vec4f(n, heaped);
    forms[i] = f; atomicAdd(&sums[0], u32(ceil(n_grains / f32(CHUNK)))); atomicAdd(&sums[9], 1u);
}

// What a clump gets when there is not room for all: fewer grains, each larger, so nothing thins out.
// Every clump may begin one chunk that it does not fill, and that room is set aside, so none is left out.
fn share() -> f32 {
    let room = f32(s.count.z) - f32(atomicLoad(&sums[9]));
    return clamp(room / max(f32(atomicLoad(&sums[0])), 1.), 1e-4, 1.);
}
fn dealt(f: Form) -> f32 { if (f.a.w <= 0.) { return 0.; } return max(f.a.w * share(), 1.); }
fn chunk_count_for(i: u32) -> u32 {
    if (i >= s.count.x) { return 0u; }
    let n = dealt(forms[i]);
    if (n <= 0.) { return 0u; }
    return u32(ceil(n / f32(CHUNK)));
}

// `M8` deterministic exclusive prefix sum, pass 1: per-256-clump block scan.
// Reuses `next` (local exclusive offsets) and `heads` (block sums) after `form` finishes reading them.
@compute @workgroup_size(256) fn scan_blocks(
    @builtin(workgroup_id) wid: vec3u,
    @builtin(local_invocation_id) lid: vec3u,
) {
    let i = wid.x * SCAN_WG + lid.x;
    let k = chunk_count_for(i);
    wg_scan[lid.x] = k;
    workgroupBarrier();

    // Hillis-Steele inclusive scan across 256 lanes.
    for (var offset = 1u; offset < SCAN_WG; offset = offset << 1u) {
        var add_val = 0u;
        if (lid.x >= offset) {
            add_val = wg_scan[lid.x - offset];
        }
        workgroupBarrier();
        wg_scan[lid.x] = wg_scan[lid.x] + add_val;
        workgroupBarrier();
    }

    let inclusive = wg_scan[lid.x];
    if (i < s.count.x) {
        next[i] = inclusive - k;
    }
    if (lid.x == SCAN_WG - 1u && wid.x < arrayLength(&heads)) {
        atomicStore(&heads[wid.x], inclusive);
    }
}

// `M8` deterministic exclusive prefix sum, pass 2 (merged with `tally`):
// scans block totals and writes indirect dispatch & draw args before `deal`.
@compute @workgroup_size(1) fn scan_roots() {
    let num_blocks = min(s.pack.y, arrayLength(&heads));
    var running = 0u;
    for (var b = 0u; b < num_blocks; b = b + 1u) {
        let total = atomicLoad(&heads[b]);
        atomicStore(&heads[b], running);
        running = select(0xffffffffu, running + total, running <= 0xffffffffu - total);
    }
    let n = min(running, s.count.z);
    atomicStore(&sums[1], n);
    atomicStore(&sums[2], (n + 3u) / 4u);
    atomicStore(&sums[3], 1u);
    atomicStore(&sums[4], 1u);
    atomicStore(&sums[5], 6u);
    atomicStore(&sums[6], n * CHUNK);
    atomicStore(&sums[7], 0u);
    atomicStore(&sums[8], 0u);
}

// Deterministic zero-atomic chunk emission in exact input clump order.
@compute @workgroup_size(64) fn deal(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x; if (i >= s.count.x) { return; }
    let k = chunk_count_for(i); if (k == 0u) { return; }
    let b = i / SCAN_WG;
    if (b >= arrayLength(&heads)) { return; }
    let first = atomicLoad(&heads[b]) + next[i];
    if (first >= s.count.z) { return; }
    let limit = min(k, s.count.z - first);
    for (var c = 0u; c < limit; c++) { chunks[first + c] = vec2u(i, c); }
}

fn is_finite_f32(x: f32) -> bool {
    return x == x && abs(x) <= 3.4028234e38;
}

fn finite01(x: f32) -> f32 {
    return select(0.0, clamp(x, 0.0, 1.0), is_finite_f32(x));
}

fn finite01_vec3(v: vec3f) -> vec3f {
    return vec3f(finite01(v.x), finite01(v.y), finite01(v.z));
}

fn norm3_safe(v: vec3f) -> vec3f {
    let len2 = dot(v, v);
    if (!(len2 >= 1.0e-16 && len2 < 1.0e30)) {
        return vec3f(0.0, 0.0, 1.0);
    }
    return v * inverseSqrt(len2);
}

fn packed_normal(n_in: vec3f) -> u32 {
    let n = norm3_safe(n_in);
    let denom = max(abs(n.x) + abs(n.y) + abs(n.z), 1.0e-8);
    var e = n.xy / denom;
    if (n.z < 0.) { e = (1. - abs(e.yx)) * select(vec2f(-1.), vec2f(1.), e >= vec2f(0.)); }
    return pack2x16snorm(clamp(e, vec2f(-1.0), vec2f(1.0)));
}

@compute @workgroup_size(64) fn grind(@builtin(global_invocation_id) id: vec3u) {
    let which = id.x / CHUNK; if (which >= atomicLoad(&sums[1])) { return; }
    let c = chunks[which]; let me = clumps[c.x]; let f = forms[c.x]; let k = c.y * CHUNK + id.x % CHUNK;
    let n = dealt(f); let up = f.out.xyz; let heaped = f.out.w; let open = f.c.w; let gap = me.spacing;
    var g = Grain();
    let l = luck(me.seed, k, 1u); let l2 = luck(me.seed, k, 2u);
    // the last one grows and shrinks, so none pops in or out
    var r = f.b.w / sqrt(share()) * mix(.68, 1.35, l2.x * l2.x) * clamp(n - f32(k), 0., 1.);
    let y = l.x * 2. - 1.; let a = l.y * 6.2831853; let flat_ = sqrt(max(1. - y * y, 0.));
    let u = vec3f(cos(a) * flat_, y, sin(a) * flat_) * pow(l.z, 1. / 3.);
    var o = f.a.xyz * u.x + f.b.xyz * u.y + f.c.xyz * u.z;
    // keep the outside of a heap even: what would stick out lies on the surface instead
    var high = dot(o, up); let top = .32 * gap; let over = max(high - top, 0.) * heaped * open;
    o -= up * over; high -= over;
    var clear = mix(1., smoothstep(-.75, .32, high / gap), heaped * open) * mix(1., .35 + .65 * open, heaped);
    if (k == 0u && heaped * (1. - open) > .3) {
        // inside a heap one large grain is all there is: it keeps light from showing through
        o = vec3f(0.); r = max(r, .5 * gap * heaped * (1. - open)); clear = .6;
    }
    let speed = length(me.velocity);
    let vel_dir = select(vec3f(0., 0., 1.), me.velocity / max(speed, 1e-20), speed > 1e-20);
    let oct_vel = packed_normal(vel_dir);
    let oct_up = packed_normal(up);

    if (s.pack.x == 1u) {
        // Fused in-place `matsynth` `GristGrainPacked` crystal output: zero `out_grains` mirror, zero pack pass!
        if (!(r > 0.0) || !is_finite_f32(r)) {
            // Park empty chunk tail slots strictly behind the camera near plane (clip.w < 0)
            // using the world-space forward row of `view_proj` so hardware clip-culls even downward views.
            let fwd = norm3_safe(vec3f(s.view_proj[0].w, s.view_proj[1].w, s.view_proj[2].w));
            g.at = s.eye.xyz - fwd * 1.0e5;
            g.radius = 0.0;
            g.packed = vec4u(oct_up, 0u, 0u, 0u);
        } else {
            let max_mat = max(s.pack.z, 1u) - 1u;
            // Decode FTZ-immune normal-float tag (`0x3f80_0000 | id`); default `0.0` maps to slot `0`.
            let tag_bits = bitcast<u32>(me.pad.x);
            let raw_mat = select(0u, tag_bits & 7u, (tag_bits & 0x7f800000u) == 0x3f800000u);
            let mat_id = min(raw_mat, max_mat);
            let mat = materials[mat_id];
            let wet = finite01(me.wet);
            // Hash persistent `(me.seed ^ mat.seed_salt, k, mat.seed_salt)` — immune to buffer index flicker
            // AND immune to 1-ULP `link` warp-order quantization flips in `oct_up`.
            let pm = mixed(vec3u(me.seed ^ mat.seed_salt, k, mat.seed_salt ^ 0x9e3779b9u));
            let grain_seed = pm.x;
            let pl = vec3f(pm >> vec3u(8u)) * (1.0 / 16777216.0);

            let planes = min(mat.shape_bits & 0xffu, 8u);
            let angularity = f32((mat.shape_bits >> 8u) & 0xffu) / 255.0;
            let glint_base = f32((mat.shape_bits >> 16u) & 0xffu) / 255.0;
            let rough_base = f32((mat.shape_bits >> 24u) & 0xffu) / 255.0;

            let base_axis = norm3_safe(up + vel_dir * (0.05 * min(clamp(speed, 0.0, 20.0), 1.0)));
            let jitter_scale = 0.18 + 0.85 * angularity;
            let faceted_n = norm3_safe(base_axis + (pl - vec3f(0.5)) * (2.0 * jitter_scale));

            let wet_dark = 1.0 - wet * min(finite01(mat.color_a.w), 0.95);
            let col_a = finite01_vec3(mat.color_a.xyz);
            let col_b = finite01_vec3(mat.color_b.xyz);
            let rgb = clamp(mix(col_a, col_b, pl.y) * wet_dark, vec3f(0.0), vec3f(1.0));
            let glint_u = u32(round(clamp(glint_base * (0.65 + 0.70 * pl.z), 0.0, 1.0) * 255.0));
            let rough_u = u32(round(clamp(rough_base * (0.85 + 0.30 * pl.x), 0.0, 1.0) * 255.0));
            let ang_u = u32(round(angularity * 255.0));
            let out_shape = (planes & 0xffu) | (ang_u << 8u) | (glint_u << 16u) | (rough_u << 24u);

            g.at = me.at + o;
            g.radius = r;
            g.packed = vec4u(
                packed_normal(faceted_n),
                pack4x8unorm(vec4f(rgb, wet)),
                grain_seed,
                out_shape,
            );
        }
    } else {
        g.at = me.at + o;
        g.radius = r;
        g.packed = vec4u(
            bitcast<u32>(speed),
            oct_vel,
            oct_up,
            pack4x8unorm(vec4f(me.wet, l2.y, clear, heaped * open)),
        );
    }
    grains[id.x] = g;
}
