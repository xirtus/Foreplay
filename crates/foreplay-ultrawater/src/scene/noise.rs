//! Port of `src/scene/noise.js`: small seeded value-noise helpers for CPU-side
//! terrain generation. Everything is `f64`, like the JS numbers, and the hash
//! uses the same 32-bit wrapping multiplies as `Math.imul`.

/// JS `ToInt32` of an integral double (wraps modulo 2^32).
#[inline]
fn to_i32(x: f64) -> i32 {
    if x.abs() < 2147483648.0 { x as i32 } else { (x.rem_euclid(4294967296.0) as u32) as i32 }
}

/// `hash2(x, z, seed)`.
#[inline]
fn hash2(x: i32, z: i32, seed: i32) -> f64 {
    let mut h = x.wrapping_mul(374761393) ^ z.wrapping_mul(668265263) ^ seed.wrapping_mul(2147483647);
    h = (h ^ ((h as u32) >> 13) as i32).wrapping_mul(1274126177);
    ((h ^ ((h as u32) >> 16) as i32) as u32) as f64 / 4294967295.0
}

/// `valueNoise(x, z, seed = 0)`: smoothstep-interpolated lattice noise in [-1, 1].
pub fn value_noise(x: f64, z: f64, seed: i32) -> f64 {
    let (xf0, zf0) = (x.floor(), z.floor());
    let (xi, zi) = (to_i32(xf0), to_i32(zf0));
    let (xf, zf) = (x - xf0, z - zf0);
    let u = xf * xf * (3.0 - 2.0 * xf);
    let v = zf * zf * (3.0 - 2.0 * zf);
    // `xi + 1` is a double add in JS before ToInt32; wrapping_add matches it.
    let a = hash2(xi, zi, seed);
    let b = hash2(xi.wrapping_add(1), zi, seed);
    let c = hash2(xi, zi.wrapping_add(1), seed);
    let d = hash2(xi.wrapping_add(1), zi.wrapping_add(1), seed);
    (a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v) * 2.0 - 1.0
}

/// `fbm(x, z, octaves = 5, seed = 0)`: octaves rotated to hide the lattice.
pub fn fbm(mut x: f64, mut z: f64, octaves: u32, seed: i32) -> f64 {
    let (mut sum, mut amp, mut norm) = (0.0, 0.5, 0.0);
    for i in 0..octaves as i32 {
        sum += amp * value_noise(x, z, seed + i * 17);
        norm += amp;
        let nx = 1.6 * x - 1.2 * z;
        let nz = 1.2 * x + 1.6 * z;
        x = nx;
        z = nz;
        amp *= 0.5;
    }
    sum / norm
}

/// `ridged(x, z, octaves = 5, seed = 0)`.
pub fn ridged(mut x: f64, mut z: f64, octaves: u32, seed: i32) -> f64 {
    let (mut sum, mut amp, mut norm) = (0.0, 0.5, 0.0);
    for i in 0..octaves as i32 {
        let n = 1.0 - value_noise(x, z, seed + i * 31).abs();
        sum += amp * n * n;
        norm += amp;
        let nx = 1.6 * x - 1.2 * z;
        let nz = 1.2 * x + 1.6 * z;
        x = nx;
        z = nz;
        amp *= 0.5;
    }
    sum / norm
}
