// ============================================================ visibility buffer
// Nanite-style path for the island's merged static geometry (render/visbuf.rs):
// `cs_cull_clusters` (foreplay-render nanite_cluster_gpu: frustum, normal cone,
// screen-space-error DAG cut, reverse-Z Hi-Z occlusion) compacts the surviving
// clusters; `vs_visbuf` pulls their vertices from storage in ONE indirect draw
// and `fs_visbuf` writes a 32-bit triangle id; `fs_visbuf_resolve` rebuilds the
// triangle's attributes and analytic derivatives per pixel and runs the same
// material switch as the forward objects (`object_shade`).

// one mesh::Vertex (64 bytes) as four 16-byte loads
struct VRaw {
    q: array<vec4<u32>, 4>,
}

struct VisDraw {
    instance_index: u32,
    cluster_index: u32,
    lod_level: u32,
    first_index: u32,
    index_count: u32,
    base_vertex: i32,
    draw_flags: u32,
    reserved: u32,
}

// mesh::Vertex as 16 words: pos 0..2, normal 3..5, uv 6..7, color 8..11, mat 12, aux 13, wind 14, ao 15.
// Storage bindings are capped at 128 MiB (llvmpipe), so the vertex buffer is
// bound as up to eight 2^21-vertex chunks and the index buffer as four 2^25-index ones.
@group(3) @binding(0) var<storage, read> vb_w0: array<VRaw>;
@group(3) @binding(4) var<storage, read> vb_w1: array<VRaw>;
@group(3) @binding(5) var<storage, read> vb_w2: array<VRaw>;
@group(3) @binding(6) var<storage, read> vb_w3: array<VRaw>;
@group(3) @binding(8) var<storage, read> vb_w4: array<VRaw>;
@group(3) @binding(9) var<storage, read> vb_w5: array<VRaw>;
@group(3) @binding(10) var<storage, read> vb_w6: array<VRaw>;
@group(3) @binding(11) var<storage, read> vb_w7: array<VRaw>;
@group(3) @binding(1) var<storage, read> vb_i0: array<u32>;
@group(3) @binding(7) var<storage, read> vb_i1: array<u32>;
@group(3) @binding(12) var<storage, read> vb_i2: array<u32>;
@group(3) @binding(13) var<storage, read> vb_i3: array<u32>;
@group(3) @binding(2) var<storage, read> vb_draws: array<VisDraw>;
@group(3) @binding(3) var t_visbuf: texture_2d<u32>;

const VB_BACK: u32 = 0x80000000u;
const VB_CHUNK_SHIFT: u32 = 21u;
const IX_CHUNK_SHIFT: u32 = 25u;

fn vb_raw(v: u32) -> VRaw {
    let k = v & ((1u << VB_CHUNK_SHIFT) - 1u);
    switch (v >> VB_CHUNK_SHIFT) {
        case 0u: { return vb_w0[k]; }
        case 1u: { return vb_w1[k]; }
        case 2u: { return vb_w2[k]; }
        case 3u: { return vb_w3[k]; }
        case 4u: { return vb_w4[k]; }
        case 5u: { return vb_w5[k]; }
        case 6u: { return vb_w6[k]; }
        default: { return vb_w7[k]; }
    }
}

fn vb_idx(k: u32) -> u32 {
    let j = k & ((1u << IX_CHUNK_SHIFT) - 1u);
    switch (k >> IX_CHUNK_SHIFT) {
        case 0u: { return vb_i0[j]; }
        case 1u: { return vb_i1[j]; }
        case 2u: { return vb_i2[j]; }
        default: { return vb_i3[j]; }
    }
}

/// One static vertex with the identity instance (`render::IDENT`).
fn vb_fetch(v: u32) -> VIn {
    let r = vb_raw(v);
    let a = bitcast<vec4f>(r.q[0]);
    let b = bitcast<vec4f>(r.q[1]);
    let c = bitcast<vec4f>(r.q[2]);
    let d = r.q[3];
    var i: VIn;
    i.pos = a.xyz;
    i.normal = vec3f(a.w, b.xy);
    i.uv = b.zw;
    i.color = c;
    i.mat = d.x;
    i.aux = bitcast<f32>(d.y);
    i.wind = bitcast<f32>(d.z);
    i.ao = bitcast<f32>(d.w);
    i.m0 = vec4f(1.0, 0.0, 0.0, 0.0);
    i.m1 = vec4f(0.0, 1.0, 0.0, 0.0);
    i.m2 = vec4f(0.0, 0.0, 1.0, 0.0);
    i.m3 = vec4f(0.0, 0.0, 0.0, 1.0);
    i.n0 = vec4f(1.0, 0.0, 0.0, 0.0);
    i.n1 = vec4f(0.0, 1.0, 0.0, 0.0);
    i.n2 = vec4f(0.0, 0.0, 1.0, 0.0);
    i.tint = vec4f(1.0, 1.0, 1.0, 0.0);
    return i;
}

struct VbOut {
    @builtin(position) pos: vec4f,
    @location(0) @interpolate(flat) tri: u32,
}

@vertex
fn vs_visbuf(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VbOut {
    let d = vb_draws[ii];
    var o: VbOut;
    o.tri = 0u;
    if (vi >= d.index_count) {
        // unused slot of a short cluster: a zero-area triangle behind the eye
        o.pos = vec4f(0.0, 0.0, -1.0, 1.0);
        return o;
    }
    let k = d.first_index + vi;
    let t = transform(vb_fetch(u32(i32(vb_idx(k)) + d.base_vertex)));
    o.pos = t.pos;
    o.tri = k / 3u;
    return o;
}

@fragment
fn fs_visbuf(i: VbOut, @builtin(front_facing) ff: bool) -> @location(0) u32 {
    return (i.tri + 1u) | select(VB_BACK, 0u, ff);
}

/// Perspective-correct barycentrics of pixel `ndc` in the clip-space triangle
/// (a, b, c) and their screen derivatives per pixel step (x right, y down).
struct Bary {
    l: vec3f,
    dx: vec3f,
    dy: vec3f,
}

fn vb_bary(a: vec4f, b: vec4f, c: vec4f, ndc: vec2f) -> Bary {
    let inv_w = 1.0 / vec3f(a.w, b.w, c.w);
    let n0 = a.xy * inv_w.x;
    let n1 = b.xy * inv_w.y;
    let n2 = c.xy * inv_w.z;
    let inv_det = 1.0 / determinant(mat2x2f(n2 - n1, n0 - n1));
    var ddx = vec3f(n1.y - n2.y, n2.y - n0.y, n0.y - n1.y) * inv_det * inv_w;
    var ddy = vec3f(n2.x - n1.x, n0.x - n2.x, n1.x - n0.x) * inv_det * inv_w;
    var ddx_sum = dot(ddx, vec3f(1.0));
    var ddy_sum = dot(ddy, vec3f(1.0));
    let dv = ndc - n0;
    let interp_inv_w = inv_w.x + dv.x * ddx_sum + dv.y * ddy_sum;
    let interp_w = 1.0 / interp_inv_w;
    var o: Bary;
    o.l = vec3f(
        interp_w * (inv_w.x + dv.x * ddx.x + dv.y * ddy.x),
        interp_w * (dv.x * ddx.y + dv.y * ddy.y),
        interp_w * (dv.x * ddx.z + dv.y * ddy.z),
    );
    // one pixel = 2 / size in NDC; framebuffer y runs down, NDC y up
    let px = 2.0 * g.screen.zw;
    ddx *= px.x;
    ddx_sum *= px.x;
    ddy *= -px.y;
    ddy_sum *= -px.y;
    let w_dx = 1.0 / (interp_inv_w + ddx_sum);
    let w_dy = 1.0 / (interp_inv_w + ddy_sum);
    o.dx = w_dx * (o.l * interp_inv_w + ddx) - o.l;
    o.dy = w_dy * (o.l * interp_inv_w + ddy) - o.l;
    return o;
}

@fragment
fn fs_visbuf_resolve(@builtin(position) fc: vec4f) -> @location(0) vec4f {
    let id = textureLoad(t_visbuf, vec2i(fc.xy), 0).x;
    if (id == 0u) {
        discard;
    }
    let tri = (id & ~VB_BACK) - 1u;
    let ff = (id & VB_BACK) == 0u;
    let a = transform(vb_fetch(vb_idx(tri * 3u)));
    let b = transform(vb_fetch(vb_idx(tri * 3u + 1u)));
    let c = transform(vb_fetch(vb_idx(tri * 3u + 2u)));
    let ndc = vec2f(fc.x * g.screen.z * 2.0 - 1.0, 1.0 - fc.y * g.screen.w * 2.0);
    let w = vb_bary(a.pos, b.pos, c.pos, ndc);
    var o: VOut;
    o.pos = fc;
    o.world = w.l.x * a.world + w.l.y * b.world + w.l.z * c.world;
    o.normal = w.l.x * a.normal + w.l.y * b.normal + w.l.z * c.normal;
    o.uv = w.l.x * a.uv + w.l.y * b.uv + w.l.z * c.uv;
    o.color = w.l.x * a.color + w.l.y * b.color + w.l.z * c.color;
    o.mat = a.mat;
    o.aux = w.l.x * a.aux + w.l.y * b.aux + w.l.z * c.aux;
    o.ao = w.l.x * a.ao + w.l.y * b.ao + w.l.z * c.ao;
    o.local = w.l.x * a.local + w.l.y * b.local + w.l.z * c.local;
    let gx = w.dx.x * a.world + w.dx.y * b.world + w.dx.z * c.world;
    let gy = w.dy.x * a.world + w.dy.y * b.world + w.dy.z * c.world;
    let duvx = w.dx.x * a.uv + w.dx.y * b.uv + w.dx.z * c.uv;
    let duvy = w.dy.x * a.uv + w.dy.y * b.uv + w.dy.z * c.uv;
    return object_shade(o, ff, gx, gy, duvx, duvy);
}
