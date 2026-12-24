// SPDX-License-Identifier: MPL-2.0
// Low evening sun, a sky with thin cloud, and the row of houses across the street that glass
// and wet stone reflect.

var<private> SUN: vec3f = vec3f(-0.690, 0.485, 0.537);
var<private> SUN_COL: vec3f = vec3f(6.0, 4.5, 3.05);
var<private> DAY: f32 = 0.0;             // 0 low evening sun, 1 a clear day over a city
var<private> DRIFT: f32 = 0.0;           // how far the clouds have moved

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
fn sky(d: vec3f) -> vec3f {
    let y = max(d.y, 0.0);
    var c = mix(vec3f(0.98, 0.84, 0.70), vec3f(0.20, 0.38, 0.78), smoothstep(-0.05, 0.50, y));
    if (DAY > 0.5) {
        c = mix(vec3f(0.80, 0.86, 0.94), vec3f(0.36, 0.56, 0.90), smoothstep(-0.02, 0.22, y));
        c = mix(c, vec3f(0.12, 0.27, 0.66), smoothstep(0.15, 0.85, y));
    }
    let s = max(dot(d, normalize(SUN)), 0.0);
    c += vec3f(1.0, 0.68, 0.36) * (0.35 * pow(s, 4.0) + 0.9 * pow(s, 40.0));
    let q = d / max(d.y + 0.16, 0.08);
    let n = fbm3(vec3f(q.x * 1.1 + 3.0 + DRIFT, q.z * 2.3, 4.0));
    let cloud = smoothstep(0.47, 0.72, n) * smoothstep(0.02, 0.2, y);
    return mix(c, vec3f(1.20, 1.08, 0.98), cloud * 0.5);
}
// what a mirror on the front of the house sees
fn surroundings(d: vec3f) -> vec3f {
    let c = sky(d);
    if (d.z < 0.05) { return c; }
    // houses 14 m away on the other side, lit from behind
    let t = 17.0 / d.z;
    let x = d.x * t; let y = d.y * t;
    let plot = floor(x / 6.4);
    let top = 7.0 + 2.6 * h3(vec3i(i32(plot), 3, 9)) + 0.9 * step(0.72, fract(x / 6.4)) * step(fract(x / 6.4), 0.86);
    let house = smoothstep(top + 0.12, top - 0.12, y);
    var w = vec3f(0.17, 0.125, 0.10) * (0.75 + 0.5 * h3(vec3i(i32(plot), 1, 2)));
    let gx = abs(fract(x / 2.13) - 0.5); let gy = abs(fract(y / 3.1) - 0.45);
    w = mix(w, vec3f(0.42, 0.44, 0.46), step(gx, 0.19) * step(gy, 0.27) * step(0.2, y));
    return mix(c, w, house);
}
