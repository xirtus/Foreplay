// SPDX-License-Identifier: MPL-2.0
// Colour by the laws of paint: eight bands of light, what each stuff swallows and throws back in
// them (Kubelka and Munk), and only then red, green and blue. Columns are in tenths of a millimetre
// of the undiluted stuff.
struct Bands { swallow: array<vec4f, 8>, scatter: array<vec4f, 8>, to_rgb: array<vec4f, 8> }
struct Slab { back: f32, through: f32 }
fn slab(k: f32, s: f32) -> Slab {
    let x = sqrt(k * (k + 2.0 * s) + 1e-10); let e = exp(-2.0 * x);
    let d = (s + k) * (1.0 - e) + x * (1.0 + e);
    return Slab(s * (1.0 - e) / d, 2.0 * x * exp(-x) / d);
}
