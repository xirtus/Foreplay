// SPDX-License-Identifier: MPL-2.0
//! The colour of a desert sky: sunlight scattered once by air and by dust, worked out for a small
//! picture of the whole sky, with the light that reaches the ground.

/// Air and dust over the desert.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sky {
    /// Height of the sun above the horizon and where it stands (from +X towards +Z), radians.
    pub up: f32,
    pub around: f32,
    /// Fine dust in the whole air: 1 is a clear desert day, 6 a sky that has gone milky.
    pub dust: f32,
}

/// Rows from straight down to straight up, columns once round.
pub const WIDE: usize = 192;
pub const TALL: usize = 96;
/// Ways from the sun, half round, for which the sunlight in the air is worked out.
const WAYS: usize = 32;

#[derive(Clone, Debug)]
pub struct Baked {
    pub sun: [f32; 3],
    pub sun_color: [f32; 3],
    /// Light from the whole sky on a floor and on a wall.
    pub above: [f32; 3],
    pub side: [f32; 3],
    pub pixels: Vec<[f32; 4]>,
}

const EARTH: f64 = 6_360_000.0;
const TOP: f64 = 6_440_000.0;
/// Scattering of clean air at sea level for red, green and blue, 1/m.
const AIR: [f64; 3] = [5.8e-6, 13.5e-6, 33.1e-6];
/// Desert dust swallows blue light, which is what turns it orange.
const DUST: [f64; 3] = [1.0, 0.93, 0.74];
const HELD: [f64; 3] = [0.03, 0.10, 0.32];

fn thick(p: [f64; 3], d: [f64; 3], dust: f64, steps: usize) -> Option<[f64; 2]> {
    let b = p[0] * d[0] + p[1] * d[1] + p[2] * d[2];
    let r2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
    let ground = b * b - (r2 - EARTH * EARTH);
    if b < 0.0 && ground > 0.0 && -b - ground.sqrt() > 0.0 {
        return None;
    }
    let far = -b + (b * b - (r2 - TOP * TOP)).sqrt();
    let (mut air, mut fine, mut t0) = (0.0, 0.0, 0.0);
    for i in 0..steps {
        let t1 = far * ((i + 1) as f64 / steps as f64).powi(2);
        let t = (t0 + t1) * 0.5;
        let q = [p[0] + d[0] * t, p[1] + d[1] * t, p[2] + d[2] * t];
        let h = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt() - EARTH;
        air += (-h / 8000.0).exp() * (t1 - t0);
        fine += (-h / 1600.0).exp() * dust * (t1 - t0);
        t0 = t1;
    }
    Some([air, fine])
}

fn left(a: [f64; 2], k: usize) -> f64 {
    (-(AIR[k] * a[0] + 1.6e-5 * (DUST[k] + HELD[k]) * a[1])).exp()
}

impl Sky {
    pub fn toward_sun(&self) -> [f32; 3] {
        let c = self.up.cos();
        [c * self.around.cos(), self.up.sin(), c * self.around.sin()]
    }

    pub fn bake(&self) -> Baked {
        let sun = self.toward_sun();
        let s = sun.map(f64::from);
        let dust = f64::from(self.dust);
        let eye = [0.0, EARTH + 20.0, 0.0];
        let bright = 20.0;
        // light scattered more than once comes from all round
        let again = [0, 1, 2].map(|k: usize| 0.055 * (s[1] + 0.12).clamp(0.0, 1.0).sqrt() * (-(AIR[k] * 8000.0 + 1.6e-5 * HELD[k] * 2.5 * 1600.0 * dust) * 1.2 / (s[1] + 0.25)).exp());
        let hg = |g: f64, mu: f64| (1.0 - g * g) / (4.0 * std::f64::consts::PI * (1.0 + g * g - 2.0 * g * mu).powf(1.5));
        // a row of the sky lies at one height, so its air is the same all round; how much sun comes in
        // there changes slowly with the way from the sun and is worked out for a few ways only
        let flat = (s[0] * s[0] + s[2] * s[2]).sqrt();
        let ring = |up: f64, c: f64| -> Vec<[[f64; 9]; WAYS + 1]> {
            let far = {
                let b = eye[1] * up;
                -b + (b * b - (eye[1] * eye[1] - TOP * TOP)).sqrt()
            };
            let (mut deep, mut t0) = ([0.0; 2], 0.0);
            let steps = 28;
            (0..steps)
                .map(|i| {
                    let t1 = far * ((i + 1) as f64 / steps as f64).powf(2.4);
                    let t = (t0 + t1) * 0.5;
                    let q = [c * t, eye[1] + up * t, 0.0];
                    let h = ((q[0] * q[0] + q[1] * q[1]).sqrt() - EARTH).max(0.0);
                    let (a, m) = ((-h / 8000.0).exp() * (t1 - t0), (-h / 1600.0).exp() * dust * (t1 - t0));
                    let mid = [deep[0] + a * 0.5, deep[1] + m * 0.5];
                    deep = [deep[0] + a, deep[1] + m];
                    t0 = t1;
                    std::array::from_fn(|w| {
                        let (sn, cs) = (std::f64::consts::PI * w as f64 / WAYS as f64).sin_cos();
                        let sunlit = thick(q, [flat * cs, s[1], flat * sn], dust, 10);
                        let mut out = [0.0; 9];
                        for k in 0..3 {
                            let (ra, rm, here) = (AIR[k] * a, 1.6e-5 * DUST[k] * m, left(mid, k));
                            let l = sunlit.map_or(0.0, |l| left(l, k)) * here;
                            (out[k], out[3 + k], out[6 + k]) = (ra * l, rm * l, (ra + rm) * again[k] * here);
                        }
                        out
                    })
                })
                .collect()
        };
        let dir = |i: usize, j: usize| {
            let (u, v) = ((i as f64 + 0.5) / WIDE as f64, (j as f64 + 0.5) / TALL as f64);
            // more rows near the horizon
            let y = 2.0 * v - 1.0;
            let y = y * y.abs();
            let c = (1.0 - y * y).sqrt();
            let a = u * std::f64::consts::TAU;
            [c * a.cos(), y, c * a.sin()]
        };
        let mut pixels = vec![[0.0f32; 4]; WIDE * TALL];
        super::super::rows(&mut pixels, WIDE, |j, row| {
            let up = dir(0, j)[1];
            let ring = ring(up.max(0.0005), (1.0 - up * up).sqrt());
            let sums: [[f64; 9]; WAYS + 1] = std::array::from_fn(|w| std::array::from_fn(|k| ring.iter().map(|r| r[w][k]).sum()));
            for (i, p) in row.iter_mut().enumerate() {
                let mut d = dir(i, j);
                d[1] = d[1].max(0.0005);
                let mu = d[0] * s[0] + d[1] * s[1] + d[2] * s[2];
                let ray = 3.0 / (16.0 * std::f64::consts::PI) * (1.0 + mu * mu);
                let mie = 0.75 * hg(0.70, mu) + 0.25 * hg(0.1, mu);
                let off = ((i as f64 + 0.5) / WIDE as f64 * std::f64::consts::TAU - f64::from(self.around)).rem_euclid(std::f64::consts::TAU);
                let w = off.min(std::f64::consts::TAU - off) / std::f64::consts::PI * WAYS as f64;
                let w0 = (w as usize).min(WAYS - 1);
                let f = w - w0 as f64;
                let at = |k: usize| sums[w0][k] * (1.0 - f) + sums[w0 + 1][k] * f;
                let c = [0, 1, 2].map(|k| ((at(k) * ray + at(3 + k) * mie + at(6 + k)) * bright) as f32);
                *p = [c[0], c[1], c[2], 1.0];
            }
        });
        let (mut above, mut side, mut wa, mut ws) = ([0.0f64; 3], [0.0f64; 3], 0.0, 0.0);
        for j in TALL / 2..TALL {
            for i in 0..WIDE {
                let d = dir(i, j);
                let v = 2.0 * (j as f64 + 0.5) / TALL as f64 - 1.0;
                let area = 2.0 * v; // the rows are not equally tall
                let c = pixels[j * WIDE + i];
                wa += d[1] * area;
                ws += area;
                for k in 0..3 {
                    above[k] += f64::from(c[k]) * d[1] * area;
                    side[k] += f64::from(c[k]) * area;
                }
            }
        }
        let through = thick(eye, s, dust, 40).unwrap_or([1e9; 2]);
        Baked {
            sun,
            sun_color: [0, 1, 2].map(|k| (left(through, k) * bright * 0.55) as f32),
            above: above.map(|v| (v / wa * std::f64::consts::PI) as f32),
            side: side.map(|v| (v / ws * std::f64::consts::PI) as f32),
            pixels,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noon_is_blue_and_evening_is_warm() {
        let noon = Sky { up: 1.1, around: 0.0, dust: 1.0 }.bake();
        assert!(noon.above[2] > noon.above[0] * 1.3, "{:?}", noon.above);
        let late = Sky { up: 0.12, around: 0.0, dust: 1.5 }.bake();
        assert!(late.sun_color[0] > late.sun_color[2] * 2.0, "{:?}", late.sun_color);
        assert!(late.sun_color[0] < noon.sun_color[0]);
        println!("noon {:?} {:?}\nlate {:?} {:?}", noon.sun_color, noon.above, late.sun_color, late.above);
        assert!(noon.pixels.iter().flatten().all(|v| v.is_finite()));
    }
}
