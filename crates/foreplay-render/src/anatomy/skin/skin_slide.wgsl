// SPDX-License-Identifier: MPL-2.0
// Foreplay skin transfer (2/2): Lagrangian-on-Lagrangian skin sliding.
//
// Original position-based tangential glide model inspired by the class of
// skin-sliding methods (SmplSkin-like "skin glides over the substrate"), not
// copied from any implementation.  Both the skin and the substrate are
// Lagrangian surfaces.  The substrate provides, per skin vertex, a deformed
// anchor position `substrate_pos` and unit normal `substrate_normal`; the
// skin's relative tangential offset ("slip", metres) is a persistent state
// vector.  Each frame the slip is relaxed, rate-limited, radially limited,
// optionally smoothed over the mesh, and alternated with tapered-capsule
// landmark (knee / elbow / scapula proxy) non-penetration projection.
//
// Layouts mirror crates/foreplay-render/src/anatomy/skin/types.rs.
// All buffers are indexed by skin vertex; the workgroup size is 64.
// State is double-buffered: read `state_in`, write `state_out`, swap after.
//
// Not modelled: true contact/friction mechanics, plasticity, two-way skin->
// substrate forces, volumetric skin thickness, or medical accuracy.

struct SkinSlideParams {
    vertex_count: u32,
    landmark_count: u32,
    projection_iterations: u32, // clamped to 8
    flags: u32,                 // bit0 landmarks, bit1 smooth slip
    dt_s: f32,
    max_slip_rate_m_per_s: f32,
    _pad0: f32,
    _pad1: f32,
};

struct SkinSlideVertex {
    limit_m: f32,      // max tangential slip (m), scaled by mask
    offset_m: f32,     // rest normal separation skin<->substrate (m)
    mask: f32,         // smooth falloff [0,1]; 0 pins to the DM result
    smoothness: f32,   // neighbour slip averaging weight [0,1]
    friction: f32,     // slip-retention coefficient [0,1): d=prev+(1-f)(want-prev)
    clearance_m: f32,  // extra non-penetration margin (m)
    flags: u32,        // reserved, 0
    _pad: u32,
};

struct SkinSlideSubstrate {
    pos: vec4<f32>,    // xyz = deformed substrate anchor position (m), w reserved
    normal: vec4<f32>, // xyz = deformed substrate unit normal, w reserved
};

struct SkinLandmark {
    a_radius: vec4<f32>, // xyz = capsule endpoint A (m), w = radius at A (m)
    b_radius: vec4<f32>, // xyz = capsule endpoint B (m), w = radius at B (m)
};

// 1 uniform + 7 storage buffers <= 8 (WebGPU core max_storage_buffers_per_shader_stage).
// `slide_static_slab` packs static per-asset `[SkinSlideVertex (8 u32/v) | lap_offsets (N+1 u32) | (neighbor, weight_bits) * E]`.
@group(0) @binding(0) var<uniform> p: SkinSlideParams;
@group(0) @binding(1) var<storage, read> skin_in: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> substrate: array<SkinSlideSubstrate>;
@group(0) @binding(3) var<storage, read> slide_static_slab: array<u32>;
@group(0) @binding(4) var<storage, read> landmarks: array<SkinLandmark>;
@group(0) @binding(5) var<storage, read> state_in: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> state_out: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> skin_out: array<vec4<f32>>;

fn load_slide_vertex(i: u32) -> SkinSlideVertex {
    let b = i * 8u;
    return SkinSlideVertex(
        bitcast<f32>(slide_static_slab[b]),
        bitcast<f32>(slide_static_slab[b + 1u]),
        bitcast<f32>(slide_static_slab[b + 2u]),
        bitcast<f32>(slide_static_slab[b + 3u]),
        bitcast<f32>(slide_static_slab[b + 4u]),
        bitcast<f32>(slide_static_slab[b + 5u]),
        slide_static_slab[b + 6u],
        slide_static_slab[b + 7u],
    );
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn tangent_project(v: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    return v - n * dot(v, n);
}

fn clamp_len(v: vec3<f32>, limit: f32) -> vec3<f32> {
    let l = length(v);
    if (l > limit && l > 1e-12 && limit >= 0.0) {
        return v * (limit / l);
    }
    return v;
}

// Project `p_in` out of every tapered capsule landmark, adding `clearance`.
// If the point sits exactly on the capsule axis, push along `fallback_dir`
// (the substrate normal).  O(landmark_count) per invocation.
fn project_landmarks(
    p_in: vec3<f32>,
    clearance: f32,
    fallback_dir: vec3<f32>,
    landmark_count: u32,
) -> vec3<f32> {
    var q = p_in;
    let clr = max(clearance, 0.0);
    for (var k = 0u; k < landmark_count; k = k + 1u) {
        let lm = landmarks[k];
        let a = lm.a_radius.xyz;
        let b = lm.b_radius.xyz;
        let ab = b - a;
        let t = clamp(dot(q - a, ab) / max(dot(ab, ab), 1e-12), 0.0, 1.0);
        let c = a + ab * t;
        let r = mix(lm.a_radius.w, lm.b_radius.w, t) + clr;
        let v = q - c;
        let dist = length(v);
        if (dist < r) {
            let dir = select(fallback_dir, v / max(dist, 1e-8), dist > 1e-8);
            q = c + dir * r;
        }
    }
    return q;
}

// ---------------------------------------------------------------------------
// cs_skin_slide: one frame of slip relaxation + projection.
// outputs: skin_out (post-slide positions, w=1), state_out (xyz slip, w=mask)
// ---------------------------------------------------------------------------

@compute @workgroup_size(64)
fn cs_skin_slide(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.vertex_count) {
        return;
    }
    let sv = load_slide_vertex(i);
    let sub = substrate[i];
    let n_raw = sub.normal.xyz;
    let n_len = length(n_raw);
    let n = select(vec3<f32>(0.0, 1.0, 0.0), n_raw / max(n_len, 1e-8), n_len > 1e-8);
    let base = sub.pos.xyz + n * sv.offset_m;
    let x_in = skin_in[i].xyz;
    let mask = clamp(sv.mask, 0.0, 1.0);

    // 1) Slip update: relax toward the tangential offset of the Delta-Mush
    //    surface, with "friction" retention and a global rate cap.
    let u_want = tangent_project(x_in - base, n);
    let u_prev = tangent_project(state_in[i].xyz, n);
    let friction = clamp(sv.friction, 0.0, 0.9995);
    var d = u_prev + (u_want - u_prev) * (1.0 - friction);
    let rate_cap = max(p.max_slip_rate_m_per_s, 0.0) * max(p.dt_s, 0.0);
    d = u_prev + clamp_len(d - u_prev, rate_cap);

    // 2) Tangential limit scaled by the per-vertex falloff mask.
    let limit = max(sv.limit_m, 0.0) * mask;
    d = clamp_len(tangent_project(d, n), limit);

    // 3) Optional Jacobi smoothing of the slip field over the mesh CSR
    //    (reads the previous-frame state only -> deterministic, no race).
    if ((p.flags & 2u) != 0u && sv.smoothness > 1e-4) {
        let lap_base = p.vertex_count * 8u;
        let a = slide_static_slab[lap_base + i];
        let b = slide_static_slab[lap_base + i + 1u];
        let entry_base = lap_base + p.vertex_count + 1u;
        var acc = vec3<f32>(0.0);
        var wsum = 0.0;
        for (var k = a; k < b; k = k + 1u) {
            let nb = slide_static_slab[entry_base + k * 2u];
            let w = bitcast<f32>(slide_static_slab[entry_base + k * 2u + 1u]);
            acc = acc + w * tangent_project(state_in[nb].xyz, n);
            wsum = wsum + w;
        }
        if (wsum > 1e-6) {
            let avg = acc / wsum;
            let sm = clamp(sv.smoothness, 0.0, 1.0);
            d = clamp_len(tangent_project(mix(d, avg, sm), n), limit);
        }
    }

    // 4) Alternating projection: landmark non-penetration <-> tangential
    //    limit/adhesion.  The final landmark pass is the hard constraint.
    var x = base + d;
    let iters = min(p.projection_iterations, 8u);
    for (var it = 0u; it < iters; it = it + 1u) {
        if ((p.flags & 1u) != 0u) {
            x = project_landmarks(x, sv.clearance_m, n, p.landmark_count);
        }
        d = clamp_len(tangent_project(x - base, n), limit);
        x = base + d;
    }
    if ((p.flags & 1u) != 0u) {
        x = project_landmarks(x, sv.clearance_m, n, p.landmark_count);
    }

    // 5) Blend with the pinned Delta-Mush surface by the falloff mask and
    //    persist the tangential part of the final position as next frame's
    //    slip state.
    let result = mix(x_in, x, mask);
    skin_out[i] = vec4<f32>(result, 1.0);
    state_out[i] = vec4<f32>(tangent_project(x - base, n), mask);
}

// ---------------------------------------------------------------------------
// cs_skin_slide_reset: zero the slip state and pass the input through.
// Call on teleport / rebind / topology change before the next slide step.
// ---------------------------------------------------------------------------

@compute @workgroup_size(64)
fn cs_skin_slide_reset(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.vertex_count) {
        return;
    }
    skin_out[i] = skin_in[i];
    state_out[i] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
}
