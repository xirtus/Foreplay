// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// foreplay-soil: the floor remembers how much sky each spot sees, so sky light needs no depth
// map a direction for anything that lies still. From two maps seen from straight above (the bare
// ground, and the top of everything lying on it) `remember` bakes, for a few heights between
// them, how high the surroundings stand in 16 directions. Reading it is `standing` and
// `sky_past`. The idea is the horizon map (Max 1988); Matsynth's horizon.rs is the version for
// one bare surface.
//
// What a map from above cannot hold is whatever hangs over something else: a lifted handful, the
// side of a leaf pile. Such loose things stay in the sky depth maps (live.wgsl).

struct Memory {
    clip: mat4x4<f32>,       // world to the maps from above
    map: vec4<f32>,          // map texels a side, metres a texel, cells a side, depth range (m)
    place: vec4<f32>,        // height of map depth 0, 1 if in use, first cell to bake (x, y)
}
@group(3) @binding(0) var<uniform> M: Memory;
@group(3) @binding(1) var<storage, read_write> memory: array<vec4<u32>>;
@group(3) @binding(2) var top_map: texture_depth_2d;
@group(3) @binding(3) var ground_map: texture_depth_2d;

const LEVELS = 3u;           // heights remembered: the ground, half way, the top
const REACH = 0.45;          // metres; what stands further off is left to the canopy

fn above(m: texture_depth_2d, at: vec2<i32>) -> f32 {
    let t = clamp(at, vec2<i32>(0), vec2<i32>(i32(M.map.x) - 1));
    return M.place.x - textureLoad(m, t, 0) * M.map.w;
}

@compute @workgroup_size(8, 8) fn remember(@builtin(global_invocation_id) g: vec3<u32>) {
    let cells = u32(M.map.z);
    let cell = g.xy + vec2<u32>(M.place.zw);
    if (any(cell >= vec2<u32>(cells))) { return; }
    let at = (vec2<f32>(cell) + 0.5) * (M.map.x / M.map.z);
    let lo = above(ground_map, vec2<i32>(at));
    let hi = max(above(top_map, vec2<i32>(at)), lo);
    for (var level = 0u; level < LEVELS; level++) {
        let y = mix(lo, hi, f32(level) / f32(LEVELS - 1u)) + 0.0005;
        var words = vec4<u32>(0u);
        for (var k = 0u; k < 16u; k++) {
            let a = f32(k) / 16.0 * 6.2831853;
            let d = vec2<f32>(cos(a), sin(a)) / M.map.y;
            var best = 0.0;
            var t = 0.0018;
            while (t < REACH) {
                best = max(best, (above(top_map, vec2<i32>(at + d * t)) - y) / t);
                t = max(t * 1.17, t + 0.0012);
            }
            words[k / 4u] |= u32(best / sqrt(1.0 + best * best) * 255.0 + 0.5) << (8u * (k % 4u));
        }
        memory[(cell.y * cells + cell.x) * LEVELS + level] = words;
    }
}

struct Standing {
    sines: array<vec4<f32>, 4>,  // how high things stand, 16 directions round the map
    under: f32,                  // metres below the top of what lies here
}
fn standing(o: vec3<f32>) -> Standing {
    let c = M.clip * vec4<f32>(o, 1.0);
    let uv = vec2<f32>(c.x, -c.y) * 0.5 + 0.5;
    let at = vec2<i32>(uv * M.map.x);
    let lo = above(ground_map, at);
    let hi = above(top_map, at);
    let up = clamp((o.y - lo) / max(hi - lo, 0.002), 0.0, 1.0) * f32(LEVELS - 1u);
    let level = min(u32(up), LEVELS - 2u);
    let f = up - f32(level);
    let cells = i32(M.map.z);
    let cp = uv * M.map.z - 0.5;
    let c0 = vec2<i32>(floor(cp));
    let cf = cp - floor(cp);
    var s: Standing;
    for (var j = 0; j < 4; j++) {
        let e = vec2<i32>(j & 1, j >> 1u);
        let m = mix(1.0 - cf.x, cf.x, f32(e.x)) * mix(1.0 - cf.y, cf.y, f32(e.y));
        let q = clamp(c0 + e, vec2<i32>(0), vec2<i32>(cells - 1));
        let i = u32(q.y * cells + q.x) * LEVELS + level;
        let a = memory[i];
        let b = memory[i + 1u];
        for (var w = 0; w < 4; w++) {
            s.sines[w] += m * mix(unpack4x8unorm(a[w]), unpack4x8unorm(b[w]), f);
        }
    }
    s.under = max(hi - o.y, 0.0);
    return s;
}
// Share of the sky light from direction l that gets past what stands around; thin things (moss,
// leaves) let some through.
fn sky_past(s: ptr<function, Standing>, l: vec3<f32>, thin: bool) -> f32 {
    // the map from above runs against world x and z
    let t = fract(atan2(-l.z, -l.x) / 6.2831853 + 1.0) * 16.0;
    let k = u32(t) % 16u;
    let n = (k + 1u) % 16u;
    let edge = mix((*s).sines[k / 4u][k % 4u], (*s).sines[n / 4u][n % 4u], fract(t));
    let open = clamp((l.y - edge) / 0.16 + 0.5, 0.0, 1.0);
    return select(open, max(open, 0.55 * exp(-(*s).under / max(l.y, 0.05) / 0.0045)), thin);
}
