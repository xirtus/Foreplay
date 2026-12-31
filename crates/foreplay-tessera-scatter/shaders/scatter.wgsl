// SPDX-License-Identifier: MPL-2.0
// Tessera scatter: GPU cull + LOD pick (cs_cull) and instanced draw (vs_main / fs_main).
// foreplay-ground's ground.wgsl comes before this file; the caller's material function comes
// after it, then sun.wgsl and lit.wgsl, or gbuffer.wgsl.

struct Instance {
    r0: vec4f, r1: vec4f, r2: vec4f,   // rows of the 3x4 object-to-world matrix
    proto: u32, seed: u32, a: f32, sat: f32,
};

struct Proto {
    center_radius: vec4f,               // object-space bounding sphere
    first_bucket: u32, lod_count: u32, material: u32, flags: u32,
    sway: vec4f,                        // x = bend (1/m), y = shake (m), both in a 5 m/s wind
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
    counts: vec4u,                      // x = instance count, y = bucket count, zw = ground cells
    ground: vec4f,                      // ground map: xy = corner, z = cell size, w = largest rise or fall
    wind: vec4f,                        // xy = velocity (m/s, world x and z), z = time (s), w = gustiness
    drift: vec4f,                       // xy = how far the air has moved (m)
    shadow_vp: mat4x4f,                 // world to the sun's clip space
    shadow: vec4f,                      // x = 1 when on, z = penumbra (uv), w = normal offset (m)
};

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> instances: array<Instance>;
@group(0) @binding(2) var<storage, read> protos: array<Proto>;
@group(0) @binding(3) var<storage, read> buckets: array<Bucket>;
@group(0) @binding(4) var<storage, read> ground_cells: array<GroundCell>;

// ---- the ground ----
// What has happened to the ground at world (x, z). A `scatter_material` may ask too.
fn scatter_ground(xz: vec2f) -> GroundCell {
    return ground_at(xz, frame.ground.xyz, frame.counts.zw);
}

// Evenly spread 0..1, the same for a given seed everywhere.
fn scatter_chance(seed: u32) -> f32 {
    var h = seed * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    return f32(((h >> 22u) ^ h) >> 8u) / 16777216.0;
}

const IGNORE = 0u;
const SURFACE = 1u;
const RIGID = 2u;
const LITTER = 3u;
const LIVING = 4u;
const PILE = 5u;

fn response_of(proto: u32) -> u32 { return protos[proto].flags >> 1u; }

struct Stand { inst: Instance, gone: bool };

// The instance as the ground lets it stand; `respond` in ground.rs is the same on the CPU.
fn respond(inst: Instance) -> Stand {
    var o = Stand(inst, false);
    let how = response_of(inst.proto);
    if (how < RIGID) { return o; }
    let g = scatter_ground(vec2f(inst.r0.w, inst.r2.w));
    if (how == PILE) {
        o.gone = scatter_chance(inst.seed) >= 1.0 + g.growth;
        return o;
    }
    if (how == RIGID) { o.inst.r1.w += min(g.height, 0.0); }
    var left = clamp(1.5 + g.height * 25.0, 0.0, 1.0);          // carried off with a hole of 2 to 6 cm
    if (how == LIVING) { left = min(left, 1.0 + g.growth); }
    o.gone = scatter_chance(inst.seed) >= left;
    return o;
}

struct Point { at: vec3f, normal: vec3f };

// How hard the wind pushes at world (x, z): 1 on average in a 5 m/s wind.
fn scatter_wind(xz: vec2f) -> f32 {
    return dot(frame.wind.xy, frame.wind.xy) / 25.0 * wind_gust(xz, frame.drift.xy, frame.wind.w, 0.0);
}

// Bends one point of a mesh in the wind. Every stem is an arc that starts upright at the root, so
// it keeps its length. All of it varies smoothly over space: nothing tears.
fn in_wind(inst: Instance, turn: f32, at: vec3f, normal: vec3f) -> Point {
    let sway = protos[inst.proto].sway;
    if ((sway.x == 0.0 && sway.y == 0.0) || dot(frame.wind.xy, frame.wind.xy) == 0.0) { return Point(at, normal); }
    // trodden plants lie still
    let push = scatter_wind(at.xz) * (1.0 - scatter_ground(at.xz).wear * f32(response_of(inst.proto) >= LITTER));
    let t = frame.wind.z;
    let own = scatter_chance(inst.seed) * 6.2831853;
    let beat = own + dot(at.xz, vec2f(21.0, 17.0));
    var p = Point(at, normal);
    let up = at.y - inst.r1.w;
    if (sway.x > 0.0 && up > 0.0 && push > 0.0) {
        // it swings about its lean, along the wind and a little across
        let k = sway.x * push * (1.0 + 0.45 * sin(t * (6.5 + 2.0 * sin(own)) + beat));
        let across = 0.5 * sin(t * 4.7 + beat * 1.3);
        let d = normalize(frame.wind.xy);
        let dir = normalize(d + vec2f(-d.y, d.x) * across);
        let angle = max(1.25 * tanh(k * up / 1.25), 1e-3);      // no stem folds over
        let side = up * (1.0 - cos(angle)) / angle;
        p.at = vec3f(at.x + dir.x * side, inst.r1.w + up * sin(angle) / angle, at.z + dir.y * side);
        let along = dot(normal.xz, dir);
        let n = vec2f(along * cos(angle) + normal.y * sin(angle), normal.y * cos(angle) - along * sin(angle));
        p.normal = vec3f(normal.x + dir.x * (n.x - along), n.y, normal.z + dir.y * (n.x - along));
    }
    // leaves on a branch tremble, each on its own
    let b = own + turn * 40.0;
    p.at += sway.y * min(push, 3.0) * vec3f(sin(t * 5.1 + b), 0.5 * sin(t * 7.3 + b * 1.7), sin(t * 4.3 + b * 2.3));
    return p;
}

// Moves one point of a mesh with the ground. `root` is where the instance stands. A plant or a
// leaf moves in whole parts (a blade, a leaflet, a stem), so nothing stretches: `part` is the foot
// of the part this point belongs to, and `turn` a number 0..1 of the part's own.
fn on_ground(inst: Instance, part: vec3f, turn: f32, at: vec3f, normal: vec3f) -> Point {
    let how = response_of(inst.proto);
    if (how == IGNORE || how == RIGID) { return Point(at, normal); }
    if (how == SURFACE) {
        // the slope of the change is added to the slope of the mesh
        let e = frame.ground.z;
        let dx = scatter_ground(at.xz + vec2f(e, 0.0)).height - scatter_ground(at.xz - vec2f(e, 0.0)).height;
        let dz = scatter_ground(at.xz + vec2f(0.0, e)).height - scatter_ground(at.xz - vec2f(0.0, e)).height;
        return Point(at + vec3f(0.0, scatter_ground(at.xz).height, 0.0),
            normalize(normal - vec3f(dx, 0.0, dz) * (normal.y / (2.0 * e))));
    }
    let g = scatter_ground(part.xz);
    if (how == PILE) { return in_pile(inst, g, part, turn, at, normal); }
    let root = root_of(inst);
    let fall = scatter_ground(root.xz).height - g.height;
    // Over a hole the part is torn off; a little of it may overhang.
    if (fall > 0.06) { return Point(root, normal); }
    // It sinks with the ground; under a heap it stays where it was and is buried.
    let sink = min(g.height, 0.0);
    // Worn ground means a foot was here. The part comes down, and what was upright in it lies
    // over sideways at its full length.
    let press = 1.0 - 0.88 * g.wear;
    let foot = max(part.y - root.y, 0.0);
    let h = at.y - part.y;
    // it keeps the thickness of a crushed leaf, so it lies on the ground and not in it
    let down = (max(foot + h, 0.0) - min(max(foot + h, 0.0), 0.009)) * (1.0 - press);
    let lie = vec2f(cos(turn * 6.2831853), sin(turn * 6.2831853)) * sqrt(1.0 - press * press);
    return Point(at + vec3f(lie.x * h, sink - down, lie.y * h),
        normalize(vec3f(normal.x, (normal.y - dot(lie, normal.xz)) / press, normal.z)));
}

// A fibre of a rug's pile. Pressed, it leans over its own foot, away from the instance's +y and
// along its +x, the way the nap runs, at its full length. No two lean quite alike.
fn in_pile(inst: Instance, g: GroundCell, part: vec3f, turn: f32, at: vec3f, normal: vec3f) -> Point {
    let up_raw = vec3f(inst.r0.y, inst.r1.y, inst.r2.y);
    let nap_raw = vec3f(inst.r0.x, inst.r1.x, inst.r2.x);
    let up2 = dot(up_raw, up_raw);
    let nap2 = dot(nap_raw, nap_raw);
    let up = select(vec3f(0.0, 1.0, 0.0), up_raw * inverseSqrt(max(up2, 1e-20)), up2 > 1e-20);
    let nap = select(vec3f(1.0, 0.0, 0.0), nap_raw * inverseSqrt(max(nap2, 1e-20)), nap2 > 1e-20);
    let side = cross(nap, up);
    let astray = (turn - 0.5) * 0.9;
    let along = nap * cos(astray) + side * sin(astray);
    let lean = g.wear * (1.2 + 0.25 * fract(turn * 7.0));
    let h = dot(at - part, up);
    let to = vec2f(dot(normal, along), dot(normal, up));
    let turned = vec2f(to.x * cos(lean) + to.y * sin(lean), to.y * cos(lean) - to.x * sin(lean));
    return Point(at + vec3f(0.0, g.height, 0.0) + h * (along * sin(lean) + up * (cos(lean) - 1.0)),
        normal + along * (turned.x - to.x) + up * (turned.y - to.y));
}

// ---- cull ----
@group(1) @binding(0) var<storage, read_write> indirect: array<atomic<u32>>;   // 5 u32 per bucket
@group(1) @binding(1) var<storage, read_write> visible_out: array<u32>;

// Bitcast finiteness checks cannot be optimized away under Metal fast-math.
fn is_finite_f32(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn is_finite_vec3(v: vec3f) -> bool {
    return is_finite_f32(v.x) && is_finite_f32(v.y) && is_finite_f32(v.z);
}

fn is_finite_vec4(v: vec4f) -> bool {
    return is_finite_f32(v.x) && is_finite_f32(v.y) && is_finite_f32(v.z) && is_finite_f32(v.w);
}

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

fn root_of(i: Instance) -> vec3f { return vec3f(i.r0.w, i.r1.w, i.r2.w); }

@compute @workgroup_size(256)
fn cs_cull(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
    let id = gid.x + gid.y * nwg.x * 256u;
    if (id >= frame.counts.x) { return; }
    let raw_inst = instances[id];
    if (raw_inst.proto >= arrayLength(&protos)) { return; }
    if (!is_finite_vec4(raw_inst.r0) || !is_finite_vec4(raw_inst.r1) || !is_finite_vec4(raw_inst.r2)) { return; }
    let stand = respond(raw_inst);
    if (stand.gone) { return; }
    let inst = stand.inst;
    let s = max_scale(inst);
    if (!is_finite_f32(s) || s <= 0.0) { return; }
    let pr = protos[inst.proto];
    let c = xform(inst, pr.center_radius.xyz);
    let r = pr.center_radius.w * s;
    if (!is_finite_vec3(c) || !is_finite_f32(r)) { return; }
    let how = response_of(inst.proto);
    var reach = r + select(frame.ground.w, 0.0, how == IGNORE || how == RIGID);
    if (how >= LITTER && frame.ground.w > 0.0) { reach += r; }   // it may lie over to the side
    if (dot(frame.wind.xy, frame.wind.xy) > 0.0) { reach += select(0.0, r, pr.sway.x > 0.0) + 5.2 * pr.sway.y; }
    for (var k = 0u; k < 6u; k = k + 1u) {
        let pl = frame.planes[k];
        if (dot(pl.xyz, c) + pl.w < -reach) { return; }
    }
    let d = max(distance(frame.cam_pos_proj_scale.xyz, c), 1e-4);
    let px = 2.0 * r * frame.cam_pos_proj_scale.w / d;
    if (!is_finite_f32(px)) { return; }
    let n_buckets = arrayLength(&buckets);
    for (var l = 0u; l < pr.lod_count; l = l + 1u) {
        let b = pr.first_bucket + l;
        if (b >= n_buckets) { return; }
        if (px >= buckets[b].min_px) {
            let cap = buckets[b].capacity;
            var slot = atomicLoad(&indirect[b * 5u + 1u]);
            loop {
                if (slot >= cap) { return; }
                let res = atomicCompareExchangeWeak(&indirect[b * 5u + 1u], slot, slot + 1u);
                if (res.exchanged) {
                    visible_out[buckets[b].segment + slot] = id;
                    return;
                }
                slot = res.old_value;
            }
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
    @location(4) part: vec4f,           // foot of the vertex's part in the bounding sphere, own number
};

fn part_of(i: Instance, part: vec4f) -> vec3f {
    let ball = protos[i.proto].center_radius;
    return xform(i, ball.xyz + part.xyz * ball.w);
}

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
    let inst = respond(instances[visible[bk.segment + ii]]).inst;
    var o: VsOut;
    // inverse transpose; the columns stay at right angles, so divide by their squared lengths
    let cx = vec3f(inst.r0.x, inst.r1.x, inst.r2.x);
    let cy = vec3f(inst.r0.y, inst.r1.y, inst.r2.y);
    let cz = vec3f(inst.r0.z, inst.r1.z, inst.r2.z);
    let raw_n = cx * (v.normal.x / max(dot(cx, cx), 1e-20))
        + cy * (v.normal.y / max(dot(cy, cy), 1e-20))
        + cz * (v.normal.z / max(dot(cz, cz), 1e-20));
    let raw_n2 = dot(raw_n, raw_n);
    let n = select(vec3f(0.0, 1.0, 0.0), raw_n * inverseSqrt(max(raw_n2, 1e-20)), raw_n2 > 1e-20);
    let blown = in_wind(inst, v.part.w, xform(inst, v.pos), n);
    let p = on_ground(inst, part_of(inst, v.part), v.part.w, blown.at, blown.normal);
    o.world = p.at;
    o.clip = frame.view_proj * vec4f(p.at, 1.0);
    o.normal = p.normal;
    o.uv = v.uv;
    o.aux = v.aux;
    o.local_pos = v.pos;
    o.seed_proto = vec2u(inst.seed, inst.proto);
    o.a_sat_scale = vec3f(inst.a, inst.sat, length(cx));
    return o;
}

// Depth-only views (shadow maps): same selection lists, position only, no fragment stage.
@vertex
fn vs_depth(@location(0) pos: vec3f, @location(4) part: vec4f, @builtin(instance_index) ii: u32) -> @builtin(position) vec4f {
    let inst = respond(instances[visible[buckets[dp.bucket].segment + ii]]).inst;
    let blown = in_wind(inst, part.w, xform(inst, pos), vec3f(0.0, 1.0, 0.0));
    let p = on_ground(inst, part_of(inst, part), part.w, blown.at, blown.normal);
    return frame.view_proj * vec4f(p.at, 1.0);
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
    let n2 = dot(i.normal, i.normal);
    let n = select(vec3f(0.0, 1.0, 0.0), i.normal * inverseSqrt(max(n2, 1e-20)), n2 > 1e-20);
    let two_sided = (protos[i.seed_proto.y].flags & 1u) != 0u;
    return select(n, -n, two_sided && !ff);
}
