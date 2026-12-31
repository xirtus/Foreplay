// SPDX-License-Identifier: MPL-2.0
// Draws the parcels: each is a smear whose thickness adds up exactly along the eye's way. They are
// added within thin slabs of depth, and the slabs are laid over each other from the front.
struct Parcel { at: vec3f, amount: f32, wide: vec3f, kind: u32, lean: vec3f, stir: f32 }
struct Shot {
    clip: mat4x4f, back: mat4x4f,
    deep: vec4f,         // dot with a place: how far it is
    size: vec4f,         // picture w h, nearest slab, 1 / depth of all of them
    many: vec4u,         // slabs, flags: 1 reversed depth, 2 hides behind the scene, 4 for the light
    eye: vec4f,          // , finest a parcel is drawn, pixels
    sun: vec4f, sun_colour: vec4f, sky: vec4f,
    lit: mat4x4f, lit_deep: vec4f, // the same for the light's own picture
    show: vec4f,
}
// ---- sorting
@group(0) @binding(0) var<uniform> s: Shot;
@group(0) @binding(1) var<storage, read> parcels: array<Parcel>;
@group(0) @binding(2) var<storage, read> tally: array<u32>;
@group(0) @binding(3) var<storage, read_write> bins: array<atomic<u32>>; // 4 a slab: calls; then where each has got to
@group(0) @binding(4) var<storage, read_write> order: array<u32>;

fn slab_of(p: Parcel) -> u32 {
    let c = s.clip * vec4f(p.at, 1.0);
    if (c.w <= 0.0) { return 9999u; }
    let r = 3.0 * sqrt(max(p.wide.x, max(p.wide.y, p.wide.z)));
    let grow = r * max(length(vec3f(s.clip[0].x, s.clip[1].x, s.clip[2].x)), length(vec3f(s.clip[0].y, s.clip[1].y, s.clip[2].y)));
    if (abs(c.x) > c.w + grow || abs(c.y) > c.w + grow) { return 9999u; }
    let d = dot(s.deep, vec4f(p.at, 1.0));
    if (d < 2.5 * r && (s.many.y & 4u) == 0u) { return 9999u; }
    // each has a slab's worth of luck in it, so that the slabs' edges never show
    let luck = f32((p.kind >> 2u) & 1023u) / 1024.0 - 0.5;
    return u32(clamp((d - s.size.z) * s.size.w * f32(s.many.x) + luck, 0.0, f32(s.many.x) - 0.001));
}
@compute @workgroup_size(64)
fn count(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= tally[0]) { return; }
    let k = slab_of(parcels[id.x]);
    if (k < s.many.x) { atomicAdd(&bins[4u * k + 1u], 1u); }
}
@compute @workgroup_size(1)
fn sum() {
    var n = 0u;
    for (var k = 0u; k < s.many.x; k++) {
        let c = atomicLoad(&bins[4u * k + 1u]);
        atomicStore(&bins[4u * k], 6u); atomicStore(&bins[4u * k + 2u], 0u); atomicStore(&bins[4u * k + 3u], 0u);
        atomicStore(&bins[4u * s.many.x + 2u * k], n); atomicStore(&bins[4u * s.many.x + 2u * k + 1u], 0u);
        n += c;
    }
}
@compute @workgroup_size(64)
fn place(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= tally[0]) { return; }
    let k = slab_of(parcels[id.x]);
    if (k >= s.many.x) { return; }
    let to = atomicLoad(&bins[4u * s.many.x + 2u * k]) + atomicAdd(&bins[4u * s.many.x + 2u * k + 1u], 1u);
    order[to] = id.x;
}

// ---- smears
@group(0) @binding(7) var<uniform> s: Shot;
@group(0) @binding(8) var<storage, read> parcels: array<Parcel>;
@group(0) @binding(0) var<storage, read> bins_r: array<u32>;
@group(0) @binding(1) var<storage, read> order_r: array<u32>;
@group(0) @binding(2) var<uniform> which: vec4u;
@group(0) @binding(3) var light_t: texture_3d<f32>;
@group(0) @binding(4) var lin: sampler;
@group(0) @binding(5) var<uniform> bands: Bands;
@group(0) @binding(6) var depth_t: texture_depth_2d;

fn sunlight(at: vec3f) -> vec3f {
    let c = s.lit * vec4f(at, 1.0); let uv = vec2f(0.5 + 0.5 * c.x, 0.5 - 0.5 * c.y);
    if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0))) { return vec3f(1.0); }
    let n = f32(textureDimensions(light_t).z);
    let t = clamp(dot(s.lit_deep, vec4f(at, 1.0)), 0.0, 1.0) * n;
    let col = textureSampleLevel(light_t, lin, vec3f(uv, (t - 0.5) / n), 0.0) * min(t, 1.0);
    var rgb = vec3f(0.0);
    for (var b = 0; b < 8; b++) { rgb += bands.to_rgb[b].rgb * slab(dot(bands.swallow[b], col), dot(bands.scatter[b], col)).through; }
    return max(rgb, vec3f(0.0));
}
struct Smear { @builtin(position) clip: vec4f, @location(0) q: vec2f, @location(1) @interpolate(flat) col: vec4f, @location(2) @interpolate(flat) light: vec4f, @location(3) @interpolate(flat) far: vec2f }
@vertex fn smear_vs(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> Smear {
    var o: Smear;
    let p = parcels[order_r[bins_r[4u * s.many.x + 2u * which.x] + i]];
    let c = s.clip * vec4f(p.at, 1.0); let n = c.xy / c.w; let half_ = 0.5 * s.size.xy;
    let r0 = vec3f(s.clip[0].x, s.clip[1].x, s.clip[2].x); let r1 = vec3f(s.clip[0].y, s.clip[1].y, s.clip[2].y); let r3 = vec3f(s.clip[0].w, s.clip[1].w, s.clip[2].w);
    let j0 = (r0 - n.x * r3) / c.w * half_.x; let j1 = (r1 - n.y * r3) / c.w * half_.y;
    let m0 = vec3f(p.wide.x * j0.x + p.lean.x * j0.y + p.lean.y * j0.z, p.lean.x * j0.x + p.wide.y * j0.y + p.lean.z * j0.z, p.lean.y * j0.x + p.lean.z * j0.y + p.wide.z * j0.z);
    let m1 = vec3f(p.wide.x * j1.x + p.lean.x * j1.y + p.lean.y * j1.z, p.lean.x * j1.x + p.wide.y * j1.y + p.lean.z * j1.z, p.lean.y * j1.x + p.lean.z * j1.y + p.wide.z * j1.z);
    let fine = s.eye.w * s.eye.w;
    let a = dot(j0, m0) + fine; let b = dot(j0, m1); let d = dot(j1, m1) + fine;
    let mid = 0.5 * (a + d); let off = sqrt(max(0.25 * (a - d) * (a - d) + b * b, 0.0));
    let l0 = mid + off; let l1 = max(mid - off, 0.5 * fine);
    var e = vec2f(1.0, 0.0);
    if (abs(b) > 1e-6 * mid) { e = normalize(vec2f(b, l0 - a)); } else if (d > a) { e = vec2f(0.0, 1.0); }
    let q = array<vec2f, 6>(vec2f(-1., -1.), vec2f(1., -1.), vec2f(-1., 1.), vec2f(-1., 1.), vec2f(1., -1.), vec2f(1., 1.))[v] * 2.9;
    let px = e * (q.x * sqrt(l0)) + vec2f(-e.y, e.x) * (q.y * sqrt(l1));
    o.clip = vec4f(n + px / half_, 0.5, 1.0); o.q = q;
    let slot = p.kind & 3u;
    let col = 1e4 * p.amount * length(cross(j0, j1)) / (6.2832 * sqrt(l0 * l1));
    o.col = vec4f(0.0); o.col[slot] = col;
    if ((s.many.y & 4u) == 0u) {
        let to_p = p.at - s.eye.xyz;
        let way = to_p / max(length(to_p), 1e-6);
        let x = dot(way, s.sun.xyz);
        let forward = mix(0.8, 0.64 / pow(1.36 - 1.2 * x, 1.5) , 0.25);
        // a slab is lit through the side it turns to the eye
        let far = dot(s.deep, vec4f(p.at, 1.0));
        let lit = sunlight(p.at - way * (0.7 / (f32(s.many.x) * s.size.w * max(dot(way, s.deep.xyz), 0.2))));
        let sun = s.sun_colour.rgb * forward * lit;
        let sky = s.sky.rgb * (0.38 + 0.62 * lit);
        let w = col * s.show[slot] * 1e-4;
        o.light = vec4f((sun + sky) * w, w);
        let r = sqrt(max(dot(s.deep.xyz * p.wide, s.deep.xyz), 1e-12));
        o.far = vec2f(far, r);
    }
    return o;
}
struct Two { @location(0) col: vec4f, @location(1) light: vec4f }
@fragment fn smear_fs(i: Smear) -> Two {
    var g = max(exp(-0.5 * dot(i.q, i.q)) - 0.0149, 0.0);
    if ((s.many.y & 2u) != 0u) {
        // the share of it in front of the scene
        let uv = i.clip.xy / s.size.xy; let dim_u = textureDimensions(depth_t); let dims = vec2f(dim_u);
        let px = clamp(vec2i(uv * dims), vec2i(0), max(vec2i(dim_u) - vec2i(1), vec2i(0)));
        let z = textureLoad(depth_t, px, 0);
        let w = s.back * vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, z, 1.0);
        let inv_w = select(1.0 / w.w, 1.0, abs(w.w) < 1e-9);
        let far = dot(s.deep, vec4f(w.xyz * inv_w, 1.0));
        let open_ = z == select(1.0, 0.0, (s.many.y & 1u) != 0u);
        if (!open_) { g *= smoothstep(-1.5, 1.5, (far - i.far.x) / i.far.y); }
    }
    return Two(i.col * g, i.light * g);
}
@fragment fn shade_fs(i: Smear) -> @location(0) vec4f { return i.col * max(exp(-0.5 * dot(i.q, i.q)) - 0.0149, 0.0); }
