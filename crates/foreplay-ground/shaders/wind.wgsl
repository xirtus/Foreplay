// SPDX-License-Identifier: MPL-2.0
// Gusts that travel with the wind, the same for everything that asks. `gust` in src/wind.rs is
// the same rule on the CPU.

fn wind_corner(c: vec2i) -> f32 {
    let s = (bitcast<u32>(c.x) * 0x8da6b343u ^ bitcast<u32>(c.y) * 0xd8163841u) * 747796405u + 2891336453u;
    let h = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return f32((h >> 22u) ^ h) / 4294967296.0;
}
fn wind_noise(p: vec2f) -> f32 {
    let i = floor(p);
    let f = p - i;
    let t = f * f * (3.0 - 2.0 * f);
    let c = vec2i(i);
    let n = vec4f(wind_corner(c), wind_corner(c + vec2i(1, 0)), wind_corner(c + vec2i(0, 1)), wind_corner(c + vec2i(1, 1)));
    return mix(mix(n.x, n.y, t.x), mix(n.z, n.w, t.x), t.y) * 2.0 - 1.0;
}

// How hard the wind pushes at world (x, z) compared with its average: 1 on average, never below 0.
// `drift` is how far the air has moved (m), `gusts` 0 steady .. 1 gusty. Something `span` metres
// wide does not feel gusts smaller than itself.
fn wind_gust(xz: vec2f, drift: vec2f, gusts: f32, span: f32) -> f32 {
    let q = xz - drift;
    var g = 0.0;
    if (span < 16.0) { g += 0.50 * clamp(2.0 - span / 8.00, 0.0, 1.0) * wind_noise(q / 16.0 + 11.0); }
    if (span < 5.00) { g += 0.50 * clamp(2.0 - span / 2.50, 0.0, 1.0) * wind_noise(q / 5.00 + 47.0); }
    if (span < 1.90) { g += 0.60 * clamp(2.0 - span / 0.95, 0.0, 1.0) * wind_noise(q / 1.90); }
    if (span < 0.55) { g += 0.25 * clamp(2.0 - span / 0.275, 0.0, 1.0) * wind_noise(q / 0.55 + 31.0); }
    return max(1.0 + 1.3 * gusts * g, 0.0);
}
