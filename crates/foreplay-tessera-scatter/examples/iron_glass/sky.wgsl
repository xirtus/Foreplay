// SPDX-License-Identifier: MPL-2.0
// Afternoon sun over the ocean, thin high cloud, haze at the horizon.

const SUN = vec3f(-0.560, 0.610, 0.560);
const SUN_COL = vec3f(6.6, 5.5, 4.2);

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
    var c = mix(vec3f(0.86, 0.91, 0.95), vec3f(0.17, 0.36, 0.76), smoothstep(-0.04, 0.48, y));
    let s = max(dot(d, normalize(SUN)), 0.0);
    c += vec3f(1.0, 0.80, 0.55) * (0.30 * pow(s, 5.0) + 0.8 * pow(s, 60.0));
    let q = d / max(d.y + 0.14, 0.07);
    let n = fbm3(vec3f(q.x * 1.0 + 3.0, q.z * 1.7, 4.0)) + 0.25 * (fbm3(vec3f(q.x * 5.0, q.z * 8.0, 9.0)) - 0.5);
    let cloud = smoothstep(0.44, 0.70, n) * smoothstep(0.0, 0.16, y);
    return mix(c, vec3f(1.62, 1.55, 1.46), cloud * 0.66);
}
