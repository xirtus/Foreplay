// SPDX-License-Identifier: MPL-2.0
// Tessera scatter: GPU cull + LOD pick (cs_cull) and instanced draw (vs_main / fs_main).
// The caller's material function is appended after this file, then sun.wgsl and lit.wgsl, or
// gbuffer.wgsl.

struct Instance {
    r0: vec4f, r1: vec4f, r2: vec4f,   // rows of the 3x4 object-to-world matrix
    proto: u32, seed: u32, a: f32, sat: f32,
};

struct Proto {
    center_radius: vec4f,               // object-space bounding sphere
    first_bucket: u32, lod_count: u32, material: u32, flags: u32,
};

struct Bucket {
    index_count: u32, first_index: u32, base_vertex: i32, segment: u32,
    min_px: f32, proto: u32, lod: u32, capacity: u32,
};

struct Frame {
    planes: array<vec4f, 6>,
    cam_pos_proj_scale: vec4f,          // xyz camera, w = viewport_h / (2 tan(fovy/2))
    view_proj: mat4x4f,
    sun_dir: vec4f,                     // xyz towards the sun, w unused
    sun_color: vec4f,                   // rgb, w = wrap for two-sided back lighting
    sky_color: vec4f,                   // rgb ambient from above
    ground_color: vec4f,                // rgb ambient from below
    counts: vec4u,                      // x = instance count, y = bucket count
    shadow_vp: mat4x4f,                 // world to the sun's clip space
    shadow: vec4f,                      // x = 1 when on, z = penumbra (uv), w = normal offset (m)
};

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> instances: array<Instance>;
@group(0) @binding(2) var<storage, read> protos: array<Proto>;
@group(0) @binding(3) var<storage, read> buckets: array<Bucket>;

// ---- cull ----
@group(1) @binding(0) var<storage, read_write> indirect: array<atomic<u32>>;   // 5 u32 per bucket
@group(1) @binding(1) var<storage, read_write> visible_out: array<u32>;

fn max_scale(i: Instance) -> f32 {
    let c0 = vec3f(i.r0.x, i.r1.x, i.r2.x);
    let c1 = vec3f(i.r0.y, i.r1.y, i.r2.y);
    let c2 = vec3f(i.r0.z, i.r1.z, i.r2.z);
    return sqrt(max(dot(c0, c0), max(dot(c1, c1), dot(c2, c2))));
}

fn xform(i: Instance, p: vec3f) -> vec3f {
    let h = vec4f(p, 1.0);
    return vec3f(dot(i.r0, h), dot(i.r1, h), dot(i.r2, h));
}

@compute @workgroup_size(256)
fn cs_cull(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
    let id = gid.x + gid.y * nwg.x * 256u;
    if (id >= frame.counts.x) { return; }
    let inst = instances[id];
    let pr = protos[inst.proto];
    let c = xform(inst, pr.center_radius.xyz);
    let r = pr.center_radius.w * max_scale(inst);
    for (var k = 0u; k < 6u; k = k + 1u) {
        let pl = frame.planes[k];
        if (dot(pl.xyz, c) + pl.w < -r) { return; }
    }
    let d = max(distance(frame.cam_pos_proj_scale.xyz, c), 1e-4);
    let px = 2.0 * r * frame.cam_pos_proj_scale.w / d;
    for (var l = 0u; l < pr.lod_count; l = l + 1u) {
        let b = pr.first_bucket + l;
        if (px >= buckets[b].min_px) {
            let slot = atomicAdd(&indirect[b * 5u + 1u], 1u);
            visible_out[buckets[b].segment + slot] = id;
            return;
        }
    }
}

// ---- draw ----
struct DrawParams { bucket: u32, p0: u32, p1: u32, p2: u32 };
@group(1) @binding(2) var<storage, read> visible: array<u32>;
@group(2) @binding(0) var<uniform> dp: DrawParams;

struct VsIn {
    @location(0) pos: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) aux: f32,
};

struct VsOut {
    @builtin(position) clip: vec4f,
    @location(0) world: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) aux: f32,
    @location(4) local_pos: vec3f,
    @location(5) @interpolate(flat) seed_proto: vec2u,
    @location(6) a_sat_scale: vec3f,
};

@vertex
fn vs_main(v: VsIn, @builtin(instance_index) ii: u32) -> VsOut {
    let bk = buckets[dp.bucket];
    let inst = instances[visible[bk.segment + ii]];
    var o: VsOut;
    let w = xform(inst, v.pos);
    o.world = w;
    o.clip = frame.view_proj * vec4f(w, 1.0);
    // inverse transpose; the columns stay at right angles, so divide by their squared lengths
    let cx = vec3f(inst.r0.x, inst.r1.x, inst.r2.x);
    let cy = vec3f(inst.r0.y, inst.r1.y, inst.r2.y);
    let cz = vec3f(inst.r0.z, inst.r1.z, inst.r2.z);
    o.normal = normalize(cx * (v.normal.x / dot(cx, cx)) + cy * (v.normal.y / dot(cy, cy))
        + cz * (v.normal.z / dot(cz, cz)));
    o.uv = v.uv;
    o.aux = v.aux;
    o.local_pos = v.pos;
    o.seed_proto = vec2u(inst.seed, inst.proto);
    o.a_sat_scale = vec3f(inst.a, inst.sat, length(cx));
    return o;
}

// Depth-only views (shadow maps): same selection lists, position only, no fragment stage.
@vertex
fn vs_depth(@location(0) pos: vec3f, @builtin(instance_index) ii: u32) -> @builtin(position) vec4f {
    let inst = instances[visible[buckets[dp.bucket].segment + ii]];
    return frame.view_proj * vec4f(xform(inst, pos), 1.0);
}

struct ScatterSurface {
    uv: vec2f,
    aux: f32,
    a: f32,
    sat: f32,
    scale: f32,                         // object to world scale (along object x)
    seed: u32,
    proto: u32,
    material: u32,
    lod: u32,
    local_pos: vec3f,
    world_pos: vec3f,
    front_facing: bool,
    normal: vec3f,                      // world space, toward the viewer
};

// The normal the light uses. A `scatter_material` may tilt it for detail finer than the mesh.
var<private> scatter_normal: vec3f;

fn surface_of(i: VsOut, ff: bool) -> ScatterSurface {
    var s: ScatterSurface;
    s.uv = i.uv; s.aux = i.aux;
    s.a = i.a_sat_scale.x; s.sat = i.a_sat_scale.y; s.scale = i.a_sat_scale.z;
    s.seed = i.seed_proto.x; s.proto = i.seed_proto.y;
    s.material = protos[i.seed_proto.y].material; s.lod = buckets[dp.bucket].lod;
    s.local_pos = i.local_pos; s.world_pos = i.world; s.front_facing = ff;
    s.normal = facing_normal(i, ff);
    scatter_normal = s.normal;
    return s;
}

// Shading normal, turned to the viewer's side on the back of two-sided pieces.
fn facing_normal(i: VsOut, ff: bool) -> vec3f {
    let n = normalize(i.normal);
    let two_sided = (protos[i.seed_proto.y].flags & 1u) != 0u;
    return select(n, -n, two_sided && !ff);
}
