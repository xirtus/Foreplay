// SPDX-License-Identifier: MPL-2.0
// Lamps with real shadows, shared by the stone and by the air.

struct Lamp { at: vec4f, colour: vec4f };                       // w: size of the light; w: near
struct Room {
    back: mat4x4f,
    vp: mat4x4f,
    cam: vec4f,                                                 // w: number of lamps
    size: vec4f,                                                // picture, samples a side, exposure
    misc: vec4f,                                                // x: dust in the air
    have: array<vec4f, 4>,                                      // which walls have pictures
    lamps: array<Lamp, 4>,
    faces: array<mat4x4f, 24>,
};
@group(GROUP) @binding(0) var<uniform> room: Room;
@group(GROUP) @binding(1) var dark: texture_depth_2d_array;
@group(GROUP) @binding(2) var cmp: sampler_comparison;
@group(GROUP) @binding(3) var wall_colour: texture_2d_array<f32>;
@group(GROUP) @binding(4) var wall_form: texture_2d_array<f32>;
@group(GROUP) @binding(5) var smooth_: sampler;

fn h3(p: vec3i) -> f32 {
    var h = bitcast<u32>(p.x) * 0x8da6b343u ^ bitcast<u32>(p.y) * 0xd8163841u ^ bitcast<u32>(p.z) * 0xcb1ab31fu;
    h ^= h >> 13u; h *= 0x5bd1e995u; h ^= h >> 15u;
    return f32(h & 0xffffffu) / 16777215.0;
}
fn vnoise(p: vec3f) -> f32 {
    let c = vec3i(floor(p)); let t = fract(p); let f = t * t * (3.0 - 2.0 * t);
    let a = mix(mix(h3(c), h3(c + vec3i(1, 0, 0)), f.x), mix(h3(c + vec3i(0, 1, 0)), h3(c + vec3i(1, 1, 0)), f.x), f.y);
    let b = mix(mix(h3(c + vec3i(0, 0, 1)), h3(c + vec3i(1, 0, 1)), f.x), mix(h3(c + vec3i(0, 1, 1)), h3(c + vec3i(1, 1, 1)), f.x), f.y);
    return mix(a, b, f.z);
}
fn fbm3(p: vec3f) -> f32 {
    return 0.5 * vnoise(p) + 0.25 * vnoise(p * 2.03 + 11.0) + 0.15 * vnoise(p * 4.1 + 5.0) + 0.1 * vnoise(p * 8.3 + 2.0);
}

// How much of lamp k reaches p. `wide` spreads the samples over the size of the light.
fn seen(k: i32, p: vec3f, taps: i32, turn: f32) -> f32 {
    let L = room.lamps[k];
    let d = p - L.at.xyz;
    let a = abs(d);
    var side = 0;
    if (a.y >= a.x && a.y >= a.z) { side = select(3, 2, d.y > 0.0); }
    else if (a.x >= a.z) { side = select(1, 0, d.x > 0.0); }
    else { side = select(5, 4, d.z > 0.0); }
    let face = k * 6 + side;
    let q = room.faces[face] * vec4f(p, 1.0);
    if (q.w <= 0.0) { return 1.0; }
    let uv = q.xy / q.w * vec2f(0.5, -0.5) + 0.5;
    let z = q.z / q.w;
    let r = L.at.w * 0.30 / max(length(d) , 0.3);
    var sum = 0.0;
    for (var i = 0; i < taps; i = i + 1) {
        let s = sqrt((f32(i) + 0.5) / f32(taps)) * r;
        let t = f32(i) * 2.3999632 + turn;
        sum += textureSampleCompareLevel(dark, cmp, clamp(uv + s * vec2f(cos(t), sin(t)), vec2f(0.0005), vec2f(0.9995)), face, z);
    }
    return sum / f32(taps);
}
