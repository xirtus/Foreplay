// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// foreplay-soil: draws the forest floor piece by piece (src/scatter.rs).
// Passes: surface (what is seen), a sun depth map, one depth map per sky direction gathered
// into soft sky light, then the final lighting.
// Comes after wet_look.wgsl, piece_look.wgsl and piece_light.wgsl.

@group(1) @binding(0) var<uniform> S: SkyDir;

struct VIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) aux: f32,
    @location(4) m0: vec4<f32>,
    @location(5) m1: vec4<f32>,
    @location(6) m2: vec4<f32>,
    @location(7) ids: vec2<u32>,
    @location(8) mat: vec2<f32>,
}
struct VOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) aux: f32,
    @location(4) local: vec3<f32>,
    @location(5) mat: vec2<f32>,
    @location(6) @interpolate(flat) ids: vec2<u32>,
    @location(7) scale: f32,
}
fn place(v: VIn) -> vec3<f32> {
    let p = vec4<f32>(v.pos, 1.0);
    return vec3<f32>(dot(v.m0, p), dot(v.m1, p), dot(v.m2, p));
}
@vertex fn vs(v: VIn) -> VOut {
    var o: VOut;
    o.world = place(v);
    o.clip = F.clip * vec4<f32>(o.world, 1.0);
    // normals go by the inverse transpose; the columns are at right angles, so divide by
    // their squared lengths
    let cx = vec3<f32>(v.m0.x, v.m1.x, v.m2.x);
    let cy = vec3<f32>(v.m0.y, v.m1.y, v.m2.y);
    let cz = vec3<f32>(v.m0.z, v.m1.z, v.m2.z);
    o.normal = cx * (v.normal.x / dot(cx, cx)) + cy * (v.normal.y / dot(cy, cy)) + cz * (v.normal.z / dot(cz, cz));
    o.uv = v.uv;
    o.aux = v.aux;
    o.scale = length(cx);
    o.local = v.pos * o.scale;
    o.mat = v.mat;
    o.ids = v.ids;
    return o;
}
@vertex fn vs_sun(v: VIn) -> @builtin(position) vec4<f32> {
    return F.sun_clip * vec4<f32>(place(v), 1.0);
}
@vertex fn vs_sky(v: VIn) -> @builtin(position) vec4<f32> {
    return S.clip * vec4<f32>(place(v), 1.0);
}

@fragment fn fs(v: VOut) -> GOut {
    return piece_look(Bit(v.world, v.normal, v.uv, v.aux, v.local, v.mat, v.ids, v.scale), F.eye.xyz);
}

@group(2) @binding(0) var g_albedo: texture_2d<f32>;
@group(2) @binding(1) var g_normal: texture_2d<f32>;
@group(2) @binding(2) var g_mat: texture_2d<f32>;
@group(2) @binding(3) var g_depth: texture_depth_2d;
@group(2) @binding(4) var<storage, read_write> sky: array<vec4<f32>>;
@group(2) @binding(5) var depth_map: texture_depth_2d;
@group(2) @binding(6) var picture: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(8, 8) fn gather(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = u32(F.size.x);
    if (g.x >= w || g.y >= u32(F.size.y)) { return; }
    let p = vec2<i32>(g.xy);
    let d = textureLoad(g_depth, p, 0);
    if (d >= 1.0) { return; }
    let nn = textureLoad(g_normal, p, 0).xyz;
    let trans = textureLoad(g_albedo, p, 0).w;
    let kind = u32(textureLoad(g_mat, p, 0).y * 8.0 + 0.5);
    let q = world_at(p, d);
    let l = S.dir.xyz;
    let nl = dot(nn, l);
    var lit = max(nl, 0.0) + trans * max(-nl, 0.0);
    if (kind == 3u) { lit = mix(lit, 0.5, 0.35); }
    let side = select(1.0, -1.0, nl < 0.0);
    let o = q + nn * (side * S.dir.w * 1.0) + l * (S.dir.w * 1.1);
    let c = S.clip * vec4<f32>(o, 1.0);
    let tx = vec2<i32>((vec2<f32>(c.x, -c.y) * 0.5 + 0.5) * S.map.x);
    var vis = 1.0;
    if (all(tx >= vec2<i32>(0)) && all(tx < vec2<i32>(i32(S.map.x)))) {
        let gap = (c.z - textureLoad(depth_map, tx, 0)) * S.map.y;
        if (gap > 0.0) {
            // moss and leaves let some through; soil does not
            vis = select(0.0, 0.55 * exp(-gap / 0.0045), thin_kind(kind));
        }
    }
    let i = g.y * w + g.x;
    // where the sky is hidden, the ground around glows a little
    let bounce = vec3<f32>(0.060, 0.050, 0.026);
    sky[i] += vec4<f32>((sky_from(l) * vis + bounce * (1.0 - vis)) * lit, vis);
}

@compute @workgroup_size(8, 8) fn finish(@builtin(global_invocation_id) g: vec3<u32>) {
    let k = i32(F.size.z);
    let size = vec2<i32>(F.size.xy) / k;
    let o = vec2<i32>(g.xy);
    if (any(o >= size)) { return; }
    var c = vec3<f32>(0.0);
    for (var j = 0; j < k; j++) {
        for (var i = 0; i < k; i++) {
            // tone each sample, so a bright glint does not eat the pixel
            let q = o * k + vec2<i32>(i, j);
            let sk = sky[u32(q.y) * u32(F.size.x) + u32(q.x)] / F.sky_c.w;
            let s = light(q, sk) * F.eye.w;
            c += s / (1.0 + dot(s, vec3<f32>(0.2, 0.6, 0.1)));
        }
    }
    c /= f32(k * k);
    c = c / max(1.0 - dot(c, vec3<f32>(0.2, 0.6, 0.1)), 0.02);
    let u = (vec2<f32>(o) + 0.5) / vec2<f32>(size) - 0.5;
    c *= 1.0 - 0.45 * dot(u, u);
    textureStore(picture, o, vec4<f32>(tone(c), 1.0));
}
