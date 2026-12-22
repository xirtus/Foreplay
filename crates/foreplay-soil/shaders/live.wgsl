// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// foreplay-soil: lights the forest floor frame by frame (src/live.rs). Tessera scatter has drawn
// the G-buffer and the light maps. `lit` gathers sky light from a ring of depth maps, one of
// which is renewed each frame, and adds sun and wetness; `resolve` blends frames into one another.
// With the light memory in use the depth maps hold only loose things, and what lies still shades
// by what light_memory.wgsl remembers. Comes after wet_look.wgsl, piece_look.wgsl,
// piece_light.wgsl and light_memory.wgsl.

struct Live {
    before: mat4x4<f32>,     // world to last frame's clip, unjittered
    jitter: vec4<f32>,       // this frame's shift (clip units), 1 if the camera stands still, most frames to blend
    sky: array<SkyDir, 16>,
}
@group(1) @binding(0) var<uniform> L: Live;

@group(2) @binding(0) var g_albedo: texture_2d<f32>;
@group(2) @binding(1) var g_normal: texture_2d<f32>;
@group(2) @binding(2) var g_mat: texture_2d<f32>;
@group(2) @binding(3) var g_depth: texture_depth_2d;
@group(2) @binding(4) var depth_map: texture_depth_2d;
@group(2) @binding(5) var sky_maps: texture_depth_2d_array;
@group(2) @binding(6) var lit_out: texture_storage_2d<rgba16float, write>;

fn sky_light(p: vec2<i32>, d: f32) -> vec4<f32> {
    let nn = normalize(textureLoad(g_normal, p, 0).xyz);
    let trans = textureLoad(g_albedo, p, 0).w;
    let kind = u32(textureLoad(g_mat, p, 0).y * 8.0 + 0.5);
    let q = world_at(p, d);
    let bounce = vec3<f32>(0.060, 0.050, 0.026);
    var sum = vec4<f32>(0.0);
    let remembers = M.place.y > 0.5;
    var around: Standing;
    if (remembers) { around = standing(q + nn * M.map.y); }
    for (var i = 0; i < 16; i++) {
        let l = L.sky[i].dir.xyz;
        let texel = L.sky[i].dir.w;
        let nl = dot(nn, l);
        var share = max(nl, 0.0) + trans * max(-nl, 0.0);
        if (kind == 3u) { share = mix(share, 0.5, 0.35); }
        let side = select(1.0, -1.0, nl < 0.0);
        let c = L.sky[i].clip * vec4<f32>(q + nn * (side * texel) + l * (texel * 1.1), 1.0);
        let side_texels = L.sky[i].map.x;
        let tx = vec2<i32>(floor((vec2<f32>(c.x, -c.y) * 0.5 + 0.5) * side_texels));
        var vis = 1.0;
        if (all(tx >= vec2<i32>(0)) && all(tx < vec2<i32>(i32(side_texels)))) {
            let gap = (c.z - textureLoad(sky_maps, tx, i, 0)) * L.sky[i].map.y;
            if (gap > 0.0) { vis = select(0.0, 0.55 * exp(-gap / 0.0045), thin_kind(kind)); }
        }
        if (remembers) { vis *= sky_past(&around, l, thin_kind(kind)); }
        sum += vec4<f32>((sky_from(l) * vis + bounce * (1.0 - vis)) * share, vis);
    }
    return sum / 16.0;
}

@compute @workgroup_size(8, 8) fn lit(@builtin(global_invocation_id) g: vec3<u32>) {
    if (any(g.xy >= vec2<u32>(F.size.xy))) { return; }
    let p = vec2<i32>(g.xy);
    let d = textureLoad(g_depth, p, 0);
    var sk = vec4<f32>(0.0);
    if (d < 1.0) { sk = sky_light(p, d); }
    let s = light(p, sk) * F.eye.w;
    // tone each frame, so a bright glint does not eat the pixel
    textureStore(lit_out, p, vec4<f32>(s / (1.0 + dot(s, vec3<f32>(0.2, 0.6, 0.1))), 1.0));
}

@group(2) @binding(7) var lit_in: texture_2d<f32>;
@group(2) @binding(8) var history: texture_2d<f32>;
@group(2) @binding(9) var history_out: texture_storage_2d<rgba16float, write>;
@group(2) @binding(10) var picture: texture_storage_2d<rgba8unorm, write>;

// last frames at a point between pixels: Catmull-Rom, which stays sharp when repeated
fn remembered(at: vec2<f32>) -> vec4<f32> {
    let top = vec2<i32>(F.size.xy) - 1;
    let q = at - 0.5;
    let i = vec2<i32>(floor(q));
    let f = q - floor(q);
    let f2 = f * f;
    let f3 = f2 * f;
    let w = array<vec2<f32>, 4>(
        -0.5 * f3 + f2 - 0.5 * f,
        1.5 * f3 - 2.5 * f2 + 1.0,
        -1.5 * f3 + 2.0 * f2 + 0.5 * f,
        0.5 * f3 - 0.5 * f2,
    );
    var sum = vec4<f32>(0.0);
    for (var y = 0; y < 4; y++) {
        for (var x = 0; x < 4; x++) {
            let t = clamp(i + vec2<i32>(x - 1, y - 1), vec2<i32>(0), top);
            sum += textureLoad(history, t, 0) * (w[x].x * w[y].y);
        }
    }
    return max(sum, vec4<f32>(0.0));
}

@compute @workgroup_size(8, 8) fn resolve(@builtin(global_invocation_id) g: vec3<u32>) {
    let size = vec2<i32>(F.size.xy);
    let p = vec2<i32>(g.xy);
    if (any(p >= size)) { return; }
    let now = textureLoad(lit_in, p, 0).rgb;
    var mean = vec3<f32>(0.0);
    var square = vec3<f32>(0.0);
    var near = 1.0;
    var at = p;
    for (var j = -1; j <= 1; j++) {
        for (var i = -1; i <= 1; i++) {
            let o = clamp(p + vec2<i32>(i, j), vec2<i32>(0), size - 1);
            let c = textureLoad(lit_in, o, 0).rgb;
            mean += c;
            square += c * c;
            // follow the nearest thing around, so outlines keep their blend
            let d = textureLoad(g_depth, o, 0);
            if (d < near) { near = d; at = o; }
        }
    }
    mean /= 9.0;
    let spread = sqrt(max(square / 9.0 - mean * mean, vec3<f32>(0.0)));
    var old = vec4<f32>(0.0);
    if (L.jitter.z > 1.5) {
        // a cut: nothing to remember
    } else if (L.jitter.z > 0.5) {
        old = textureLoad(history, p, 0);
    } else {
        // where this point was a frame ago
        let far = near >= 1.0;
        let q = world_at(at, select(near, 0.99999, far));
        let c = L.before * vec4<f32>(q, 1.0);
        let uv = vec2<f32>(c.x, -c.y) / c.w * 0.5 + 0.5;
        if (c.w > 0.0 && all(uv > vec2<f32>(0.0)) && all(uv < vec2<f32>(1.0))) {
            old = remembered(uv * F.size.xy + vec2<f32>(p - at));
            old = vec4<f32>(clamp(old.rgb, mean - spread * 1.25, mean + spread * 1.25), min(old.a, 12.0));
        }
    }
    let n = min(old.a, L.jitter.w - 1.0);
    let c = mix(old.rgb, now, 1.0 / (n + 1.0));
    textureStore(history_out, p, vec4<f32>(c, n + 1.0));
    var o = c / max(1.0 - dot(c, vec3<f32>(0.2, 0.6, 0.1)), 0.02);
    let u = (vec2<f32>(p) + 0.5) / F.size.xy - 0.5;
    o *= 1.0 - 0.45 * dot(u, u);
    textureStore(picture, p, vec4<f32>(tone(o), 1.0));
}
