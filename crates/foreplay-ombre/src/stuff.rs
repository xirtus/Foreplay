// SPDX-License-Identifier: MPL-2.0
//! What gets into the water: how heavy and thick it is, how fast it spreads by itself, and what it
//! does to light of each colour.

use bevy_math::Vec3;

/// Bands of light everything is reckoned in, before it becomes red, green and blue.
pub const BANDS: usize = 8;
/// Their edges, nm. Narrow where blood changes fast.
pub const EDGES: [f32; BANDS + 1] = [400.0, 440.0, 475.0, 510.0, 545.0, 578.0, 598.0, 625.0, 700.0];

/// The water itself.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Water {
    /// kg/m³.
    pub density: f32,
    /// Kinematic, m²/s.
    pub viscosity: f32,
}

impl Water {
    /// Tap water at 20 °C.
    pub const FRESH: Self = Self { density: 998.2, viscosity: 1.004e-6 };
    /// The sea at 20 °C, 35 g salt a kg.
    pub const SEA: Self = Self { density: 1024.8, viscosity: 1.05e-6 };
}

/// Something that mixes with water.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stuff {
    /// kg/m³.
    pub density: f32,
    /// How many times as thick as water.
    pub thickness: f32,
    /// Diffusion by itself, m²/s. Tiny for blood and paint: what thins them is being stretched.
    pub diffusion: f32,
    /// Speed at which it goes up through the water by itself, m/s: tiny drops of fat.
    pub rises: f32,
    /// Light swallowed and thrown back in each band, 1 per m of the undiluted stuff.
    pub swallow: [f32; BANDS],
    pub scatter: [f32; BANDS],
}

/// Molar extinction of haemoglobin with and without oxygen, 1/(cm mol/l), every 10 nm from 400:
/// S. Prahl's table (Oregon Medical Laser Center), after Gratzer and Kollias.
const HBO2: [f32; 31] = [
    266_232.0, 466_840.0, 480_360.0, 246_072.0, 102_580.0, 62_816.0, 44_480.0, 33_209.2, 26_629.2, 23_684.4, 20_932.8, 20_035.2, 24_202.4, 39_956.8, 53_236.0, 43_016.0, 32_613.2, 44_496.0, 50_104.0, 14_400.8, 3_200.0,
    1_506.0, 942.0, 610.0, 442.0, 368.0, 319.6, 294.0, 277.6, 276.0, 290.0,
];

fn light(nm: f32) -> [f32; 3] {
    // Wyman, Sloan and Shirley's fit of the CIE 1931 curves, then to linear sRGB
    let g = |m: f32, a: f32, b: f32| (-0.5 * ((nm - m) * if nm < m { a } else { b }).powi(2)).exp();
    let x = 0.362 * g(442.0, 0.0624, 0.0374) + 1.056 * g(599.8, 0.0264, 0.0323) - 0.065 * g(501.1, 0.0490, 0.0382);
    let y = 0.821 * g(568.8, 0.0213, 0.0247) + 0.286 * g(530.9, 0.0613, 0.0322);
    let z = 1.217 * g(437.0, 0.0845, 0.0278) + 0.681 * g(459.0, 0.0385, 0.0725);
    [3.2406 * x - 1.5372 * y - 0.4986 * z, -0.9689 * x + 1.8758 * y + 0.0415 * z, 0.0557 * x - 0.2040 * y + 1.0570 * z]
}

/// Share of each band in red, green and blue; each colour adds up to 1.
#[must_use]
pub fn to_rgb() -> [[f32; 3]; BANDS] {
    static TABLE: std::sync::OnceLock<[[f32; 3]; BANDS]> = std::sync::OnceLock::new();
    *TABLE.get_or_init(|| {
        let mut all = [[0.0f32; 3]; BANDS];
        let mut sum = [0.0f32; 3];
        for nm in 400..700 {
            let nm = nm as f32 + 0.5;
            let b = band(nm);
            let l = light(nm);
            for i in 0..3 {
                all[b][i] += l[i];
                sum[i] += l[i];
            }
        }
        all.map(|b| std::array::from_fn(|i| b[i] / sum[i]))
    })
}

fn band(nm: f32) -> usize {
    (1..BANDS).filter(|&i| nm >= EDGES[i]).count()
}

/// Averages a spectrum over each band.
fn banded(f: impl Fn(f32) -> f32) -> [f32; BANDS] {
    std::array::from_fn(|b| {
        let (a, z) = (EDGES[b], EDGES[b + 1]);
        (0..32).map(|i| f(a + (z - a) * (i as f32 + 0.5) / 32.0)).sum::<f32>() / 32.0
    })
}

/// Haemoglobin full of oxygen, 1/m, with `grams` of it in a litre.
fn haemoglobin(nm: f32, grams: f32) -> f32 {
    let t = ((nm - 400.0) / 10.0).clamp(0.0, 29.999);
    let i = t as usize;
    let e = HBO2[i] + (HBO2[i + 1] - HBO2[i]) * (t - i as f32);
    100.0 * std::f32::consts::LN_10 * e * grams / 64_500.0
}

impl Stuff {
    /// Blood with `grams` of haemoglobin a litre: a person has 150.
    #[must_use]
    pub fn blood(grams: f32) -> Self {
        let grams = if grams.is_finite() { grams.max(0.0) } else { 0.0 };
        let cells = grams / 150.0;
        Self {
            density: 1025.0 + 33.0 * cells,
            thickness: 1.3 * (2.9 / 1.3f32).powf(cells * 1.1),
            diffusion: 6.0e-11,
            rises: 0.0,
            swallow: banded(|nm| haemoglobin(nm, grams)),
            // red cells throw light mostly forwards; this is the share that turns back
            scatter: banded(|nm| 2200.0 * cells * (nm / 500.0).powf(-0.66)),
        }
    }

    /// A paint. `body` is what it throws back (1 is a covering white), `strength` how much colour
    /// it holds, `eats` the light it swallows in each of the bands from violet to deep red, 0..1.
    /// The curves of the ready-made ones are drawn by eye after common pigments, not measured.
    #[must_use]
    pub fn paint(body: f32, strength: f32, eats: [f32; BANDS]) -> Self {
        let body = if body.is_finite() { body.max(0.0) } else { 0.0 };
        let strength = if strength.is_finite() { strength.max(0.0) } else { 0.0 };
        let eats = eats.map(|e| if e.is_finite() { e.max(0.0) } else { 0.0 });
        Self { density: 1060.0, thickness: 30.0, diffusion: 4.0e-12, rises: 0.0, swallow: eats.map(|e| (e + 0.002) * strength * 6.0e4), scatter: [body * 6.0e4; BANDS] }
    }
    #[must_use]
    pub fn white() -> Self {
        Self { density: 1090.0, ..Self::paint(1.0, 0.02, [0.30, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]) }
    }
    #[must_use]
    pub fn yellow() -> Self {
        Self::paint(0.70, 1.0, [1.0, 0.95, 0.45, 0.035, 0.008, 0.004, 0.003, 0.003])
    }
    #[must_use]
    pub fn blue() -> Self {
        Self::paint(0.22, 1.0, [0.12, 0.05, 0.07, 0.24, 0.62, 0.95, 1.0, 0.95])
    }
    #[must_use]
    pub fn magenta() -> Self {
        Self::paint(0.30, 1.0, [0.20, 0.28, 0.75, 1.0, 0.95, 0.35, 0.03, 0.004])
    }
    /// Milky fat: droplets of a few hundredths of a millimetre, too small to see one by one.
    #[must_use]
    pub fn milk_of_fat(drop: f32) -> Self {
        let drop = if drop.is_finite() { drop.max(1e-6) } else { 1e-6 };
        Self {
            density: 1024.8, // its lift is already in `rises`
            thickness: 1.5,
            diffusion: 1.0e-12,
            rises: crate::fat::rise(drop, &Water::SEA, &crate::fat::Oil::LIVER),
            swallow: [90.0, 60.0, 25.0, 8.0, 4.0, 3.0, 3.0, 3.0],
            scatter: [0.3 / drop; BANDS],
        }
    }

    /// How strongly it colours the water, 1/m.
    #[must_use]
    pub fn shows(&self) -> f32 {
        self.swallow
            .iter()
            .zip(&self.scatter)
            .map(|(a, b)| {
                let s = a + b;
                if s.is_finite() { s.max(0.0) } else { 0.0 }
            })
            .sum::<f32>()
            / BANDS as f32
    }

    /// Red, green and blue of white light after `metres` of the undiluted stuff.
    #[must_use]
    pub fn through(&self, metres: f32) -> Vec3 {
        if !metres.is_finite() {
            return Vec3::ZERO;
        }
        let metres = metres.max(0.0);
        let w = to_rgb();
        let mut c = Vec3::ZERO;
        for b in 0..BANDS {
            let ext = self.swallow[b] + self.scatter[b];
            let k = if ext.is_finite() { ext.max(0.0) } else { 0.0 };
            c += Vec3::from(w[b]) * (-k * metres).exp();
        }
        c.max(Vec3::ZERO)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eight_bands_give_bloods_colour_as_three_hundred_do() {
        let blood = Stuff { scatter: [0.0; BANDS], ..Stuff::blood(150.0) };
        for um in [2.0f32, 10.0, 30.0, 100.0, 400.0, 1500.0] {
            let (mut c, mut all) = (Vec3::ZERO, Vec3::ZERO);
            for nm in 400..700 {
                let l = Vec3::from(light(nm as f32 + 0.5));
                c += l * (-haemoglobin(nm as f32 + 0.5, 150.0) * um * 1e-6).exp();
                all += l;
            }
            let (true_, ours) = ((c / all).max(Vec3::ZERO), blood.through(um * 1e-6));
            println!("{um} um: {true_} {ours}");
            assert!((true_ - ours).abs().max_element() < 0.06, "{um} um: {true_} {ours}");
        }
        // a skin is pale and yellowish, a layer is red, a pool nearly black
        let (skin, layer) = (blood.through(5e-6), blood.through(200e-6));
        assert!(skin.y > skin.z && skin.y > 0.6 && layer.x > 0.6 && layer.y < 0.05);
    }

    #[test]
    fn colours_add_up_to_white() {
        let w = to_rgb();
        for i in 0..3 {
            assert!((w.iter().map(|b| b[i]).sum::<f32>() - 1.0).abs() < 1e-4);
        }
    }

    #[test]
    fn degenerate_stuff_and_cached_to_rgb_stay_finite() {
        assert_eq!(to_rgb(), to_rgb());
        for g in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -50.0, 0.0] {
            let s = Stuff::blood(g);
            assert!(s.density.is_finite() && s.thickness.is_finite() && s.shows().is_finite());
            assert!(s.swallow.iter().all(|x| x.is_finite() && *x >= 0.0));
            assert!(s.scatter.iter().all(|x| x.is_finite() && *x >= 0.0));
            assert!(s.through(1e-4).is_finite());
            assert!(s.through(f32::NAN).is_finite());
            assert!(s.through(-1.0).is_finite());
        }
        let p = Stuff::paint(f32::NAN, -3.0, [f32::NAN; BANDS]);
        assert!(p.shows().is_finite() && p.through(0.01).is_finite());
        let m = Stuff::milk_of_fat(f32::NAN);
        assert!(m.rises.is_finite() && m.shows().is_finite());
        let m0 = Stuff::milk_of_fat(-1.0);
        assert!(m0.rises.is_finite() && m0.shows().is_finite());
    }
}
