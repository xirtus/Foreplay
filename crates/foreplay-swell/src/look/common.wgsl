// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// What every pass shares: the frame, the sky and the light.
struct Frame {
    vp: mat4x4<f32>,
    back: mat4x4<f32>,
    eye: vec4<f32>,     // where, seconds
    sun: vec4<f32>,     // towards it, 1 when the eye is under water
    sun_c: vec4<f32>,   // its light, exposure
    size: vec4<f32>,    // picture in pixels, one pixel's angle, wetness of the lens
    wave: vec4<f32>,    // depth, tall, narrow, peel
    sheet: vec4<f32>,   // first age, last age, beat, pace
    more: vec4<f32>,    // wild, still picture 1, where the shadow map looks (x, z)
    shade: mat4x4<f32>, // the sun's view of the rider
    trail: array<vec4<f32>, 96>, // rail spray: where, strength
    fling: array<vec4<f32>, 96>, // and how it was thrown, when
    wake: array<vec4<f32>, 64>,  // foam the board left: along, calm-water metres, strength, seconds since; newest first
    span: vec4<f32>,             // how far along the wake reaches
    bones: array<array<vec4<f32>, 2>, 640>, // of the animals, 16 each: a turn, and what to add after it
};
@group(0) @binding(0) var<uniform> f: Frame;
@group(0) @binding(1) var linear: sampler;       // repeats
@group(0) @binding(2) var edge: sampler;         // does not
@group(0) @binding(3) var place_t: texture_2d<f32>;
@group(0) @binding(4) var flow_t: texture_2d<f32>;
@group(0) @binding(5) var light_t: texture_3d<f32>;
@group(0) @binding(6) var pattern_t: texture_2d<f32>;
@group(0) @binding(7) var sky_t: texture_2d<f32>;
@group(0) @binding(8) var slope_t: texture_2d<f32>;

const PI = 3.14159265;
// what a metre of this water takes from light, and what it throws about
const TAKES = vec3<f32>(0.52, 0.128, 0.112);
const THROWS = vec3<f32>(0.0032, 0.0200, 0.0232);

fn ease(a: f32, b: f32, x: f32) -> f32 { return smoothstep(a, b, x); }
fn hash1(n: u32) -> f32 {
    var h = n * 0x9E3779B1u;
    h = (h ^ (h >> 15u)) * 0x2C1B3C6Du;
    h = (h ^ (h >> 12u)) * 0x297A2D39u;
    return f32((h ^ (h >> 15u)) >> 8u) / 16777216.0;
}
fn hash4(n: vec4<u32>) -> vec4<f32> {
    var h = n * 0x9E3779B1u;
    h = (h ^ (h >> vec4(15u))) * 0x2C1B3C6Du;
    h = (h ^ (h >> vec4(12u))) * 0x297A2D39u;
    return vec4<f32>((h ^ (h >> vec4(15u))) >> vec4(8u)) / 16777216.0;
}
fn hash3(p: vec3<f32>) -> f32 {
    let q = vec3<u32>(vec3<i32>(floor(p)));
    return hash1(q.x * 0x1f123bb5u ^ q.y * 0x5f356495u ^ q.z * 0x6c8e9cf5u);
}
fn noise3(p: vec3<f32>) -> f32 {
    let i = floor(p); let t = p - i; let u = t * t * (3.0 - 2.0 * t);
    // hash3 at the eight corners; what they share is multiplied out once
    let q = vec3<u32>(vec3<i32>(i)) * vec3(0x1f123bb5u, 0x5f356495u, 0x6c8e9cf5u); let r = q + vec3(0x1f123bb5u, 0x5f356495u, 0x6c8e9cf5u);
    let c = vec4(q.y ^ q.z, r.y ^ q.z, q.y ^ r.z, r.y ^ r.z); let v = mix(hash4(c ^ vec4(q.x)), hash4(c ^ vec4(r.x)), u.x);
    let w = mix(v.xz, v.yw, u.y); return mix(w.x, w.y, u.z);
}
fn fbm3(p0: vec3<f32>, n: i32) -> f32 {
    var p = p0; var a = 0.5; var s = 0.0;
    for (var i = 0; i < n; i++) { s += a * noise3(p); p = p * 2.03 + vec3(17.1, 3.7, 9.2); a *= 0.5; }
    return s;
}
fn sky_uv(d: vec3<f32>) -> vec2<f32> {
    // twice as many rows near the horizon as overhead
    let e = clamp(d.y, -1.0, 1.0);
    return vec2(atan2(d.x, -d.z) / (2.0 * PI) + 0.5, 0.5 - 0.5 * sign(e) * sqrt(abs(e)));
}
fn sky(d: vec3<f32>) -> vec3<f32> { return textureSampleLevel(sky_t, linear, sky_uv(d), 0.0).rgb; }
// air between here and there: it lights up towards the sun
// under water: the glow of all the water that way, brightest up towards the sun
fn deep_glow(way: vec3<f32>) -> vec3<f32> {
    let up = 0.5 + 0.5 * way.y;
    let s = max(dot(way, normalize(f.sun.xyz + vec3(0.0, 1.2, 0.0))), 0.0);
    return f.sun_c.rgb * (vec3(0.0015, 0.0230, 0.0350) + vec3(0.006, 0.075, 0.098) * up * up + vec3(0.030, 0.110, 0.115) * pow(s, 5.0));
}
fn haze(c: vec3<f32>, way: vec3<f32>, far: f32) -> vec3<f32> {
    if (f.sun.w > 0.5) { return mix(deep_glow(way), c, exp(-far * vec3(0.30, 0.080, 0.070))); }
    let a = 1.0 - exp(-far * 0.00042);
    let g = pow(max(dot(way, f.sun.xyz), 0.0), 8.0);
    let air = sky(normalize(vec3(way.x, max(way.y, 0.02), way.z))) * 0.75 + f.sun_c.rgb * 0.05 * g;
    return mix(c, air, a);
}

// ---- the wave: the same sums as wave.rs ----
struct Rung { x: f32, y: f32, label: f32, white: f32 };
fn age_at(x: f32) -> f32 {
    let t = f.eye.w; let s = x - f.wave.w * t;
    let l = 0.26 * sin(x * 0.31 + 1.3 - t * 0.4) + 0.17 * sin(x * 0.73 + 0.7 * t) + 0.10 * sin(x * 1.63 + 2.1 - 0.9 * t);
    return -s / (f.wave.w * f.sheet.z) + l * f.more.x;
}
fn swell_at(x: f32) -> f32 {
    let t = f.eye.w; let s = x - f.wave.w * t;
    let l = 0.05 * sin(x * 0.19 + 0.5) + 0.035 * sin(x * 0.47 + 2.0 + 0.3 * t);
    return (1.0 - 0.45 * ease(15.0, 160.0, s) - 0.55 * ease(25.0, 140.0, -s)) * (1.0 + l * f.more.x);
}
fn bend_at(x: f32) -> f32 {
    let s = x - f.wave.w * f.eye.w;
    return -0.0022 * s * s / (1.0 + abs(s) / 60.0);
}
fn table_uv(age: f32, v: f32) -> vec2<f32> {
    let n = vec2<f32>(textureDimensions(place_t));
    let a = clamp((age - f.sheet.x) / (f.sheet.y - f.sheet.x), 0.0, 1.0);
    return (vec2(a, v) * (n - 1.0) + 0.5) / n;
}
// the light volume: metres to the skin, metres of water to the sun, sky
fn light_at(p: vec3<f32>) -> vec3<f32> {
    let n = vec3<f32>(textureDimensions(light_t));
    let a = clamp((age_at(p.x) - f.sheet.x) / (f.sheet.y - f.sheet.x), 0.0, 1.0);
    let ky = f.wave.x * f.wave.y * swell_at(p.x);
    let y = (p.y / ky + 0.42) / 1.0;
    let z = ((p.z - bend_at(p.x)) / (f.wave.x * f.wave.z) + 2.8) / 5.4;
    let q = (clamp(vec3(z, y, a), vec3(0.0), vec3(1.0)) * (n - 1.0) + 0.5) / n;
    var l = textureSampleLevel(light_t, edge, q, 0.0).xyz;
    l.x += max(y - 1.0, 0.0) * ky + min(y, 0.0) * ky;
    return l;
}
// sunlight that has come through `metres` of water
fn through(metres: f32) -> vec3<f32> { return exp(-TAKES * metres); }
