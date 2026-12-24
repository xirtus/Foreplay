// SPDX-License-Identifier: MPL-2.0
//! The sky over Giza for any year.
//!
//! The axis of the earth goes round once in about 26,000 years, so another star stands over the
//! north in every age: Thuban when the pyramids were laid out, Polaris today. The poles of equator
//! and ecliptic follow Vondrák, Capitaine and Wallace (2011, with the corrigendum of 2012), as the
//! ERFA library has them (`ltpequ`, `ltpecl`): a few arcseconds over all of written history. Every
//! star also goes its own way through space, in three dimensions, so that Arcturus stands more than
//! two and a half degrees off its place of today when the first stone is laid.
//!
//! `data/stars.bin` holds the 9,981 stars down to magnitude 6.6: direction and yearly motion as
//! shares of the distance, magnitude and colour (B-V). It is taken from the HYG database 4.1 of
//! David Nash (CC BY-SA 4.0, and so is that file), which joins the Hipparcos, Yale and Gliese
//! catalogues.

use bevy_math::{DMat3, DVec3, Vec3};
use std::f64::consts::{PI, TAU};

/// North, radians.
pub const LATITUDE: f64 = 29.9792 * PI / 180.0;
const ARC: f64 = PI / 648_000.0;

type Term = [f64; 5];

const EQUATOR: ([[f64; 4]; 2], [Term; 14]) = (
    [[5_453.282_155, 0.425_284_1, -0.000_371_73, -0.000_000_152], [-73_750.930_350, -0.767_545_2, -0.000_187_25, 0.000_000_231]],
    [
        [256.75, -819.940_624, 75_004.344_875, 81_491.287_984, 1_558.515_853],
        [708.15, -8_444.676_815, 624.033_993, 787.163_481, 7_774.939_698],
        [274.20, 2_600.009_459, 1_251.136_893, 1_251.296_102, -2_219.534_038],
        [241.45, 2_755.175_630, -1_102.212_834, -1_257.950_837, -2_523.969_396],
        [2309.00, -167.659_835, -2_660.664_980, -2_966.799_730, 247.850_422],
        [492.20, 871.855_056, 699.291_817, 639.744_522, -846.485_643],
        [396.10, 44.769_698, 153.167_220, 131.600_209, -1_393.124_055],
        [288.90, -512.313_065, -950.865_637, -445.040_117, 368.526_116],
        [231.10, -819.415_595, 499.754_645, 584.522_874, 749.045_012],
        [1610.00, -538.071_099, -145.188_210, -89.756_563, 444.704_518],
        [620.00, -189.793_622, 558.116_553, 524.429_630, 235.934_465],
        [157.87, -402.922_932, -23.923_029, -13.549_067, 374.049_623],
        [220.30, 179.516_345, -165.405_086, -210.157_124, -171.330_180],
        [1200.00, -9.814_756, 9.344_131, -44.919_798, -22.899_655],
    ],
);
const ECLIPTIC: ([[f64; 4]; 2], [Term; 8]) = (
    [[5_851.607_687, -0.118_900_0, -0.000_289_13, 0.000_000_101], [-1_600.886_300, 1.168_981_8, -0.000_000_20, -0.000_000_437]],
    [
        [708.15, -5_486.751_211, -684.661_560, 667.666_730, -5_523.863_691],
        [2309.00, -17.127_623, 2_446.283_880, -2_354.886_252, -549.747_450],
        [1620.00, -617.517_403, 399.671_049, -428.152_441, -310.998_056],
        [492.20, 413.442_940, -356.652_376, 376.202_861, 421.535_876],
        [1183.00, 78.614_193, -186.387_003, 184.778_874, -36.776_172],
        [622.00, -180.732_815, -316.800_070, 335.321_713, -145.278_396],
        [882.00, -87.676_083, 198.296_701, -185.138_669, -34.744_450],
        [547.00, 46.140_315, 101.135_679, -120.972_830, 22.885_731],
    ],
);

fn series(poly: &[[f64; 4]; 2], terms: &[Term], t: f64) -> [f64; 2] {
    let mut o = [0.0; 2];
    for [period, cx, cy, sx, sy] in terms {
        let (s, c) = (TAU * t / period).sin_cos();
        o[0] += c * cx + s * sx;
        o[1] += c * cy + s * sy;
    }
    [0, 1].map(|k| (o[k] + poly[k].iter().rev().fold(0.0, |a, c| a * t + c)) * ARC)
}

/// Turns directions of the year 2000 into the equator and equinox of `year` (1 BC is 0). Columns of
/// the transposed matrix are the equinox, a right angle on along the equator, and the pole.
pub fn precession(year: f64) -> DMat3 {
    let (pole, ecliptic) = poles(year);
    let equinox = pole.cross(ecliptic).normalize();
    DMat3::from_cols(equinox, pole.cross(equinox), pole).transpose()
}

fn poles(year: f64) -> (DVec3, DVec3) {
    let t = (year - 2000.0) / 100.0;
    let [x, y] = series(&EQUATOR.0, &EQUATOR.1, t);
    let [p, q] = series(&ECLIPTIC.0, &ECLIPTIC.1, t);
    let w = (1.0 - p * p - q * q).max(0.0).sqrt();
    let (s, c) = (84_381.406 * ARC).sin_cos();
    (DVec3::new(x, y, (1.0 - x * x - y * y).max(0.0).sqrt()), DVec3::new(p, -q * c - w * s, -q * s + w * c))
}

/// Tilt of the earth's axis, radians: 24 degrees when the pyramids were built, 23.44 today.
pub fn tilt(year: f64) -> f64 {
    let (a, b) = poles(year);
    a.dot(b).clamp(-1.0, 1.0).acos()
}

/// When and in which season one looks up.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Moment {
    /// 1 BC is 0, 2 BC is -1.
    pub year: f64,
    /// How far the sun has come since the spring equinox, radians. It keeps its season in every
    /// age, which no calendar does.
    pub season: f64,
    /// Hours by the sun, noon is 12.
    pub hour: f64,
}

impl Moment {
    /// Direction of the equator's frame of the day in the world: x east, y up, z south.
    fn stand(&self) -> DMat3 {
        let sun = self.sun_in_sky();
        let sidereal = sun.y.atan2(sun.x) + (self.hour - 12.0) / 24.0 * TAU;
        // meridian, east, pole
        let turn = DMat3::from_rotation_z(-sidereal);
        let (s, c) = LATITUDE.sin_cos();
        // up = meridian cos + pole sin, north = pole cos - meridian sin
        let up = DMat3::from_cols(DVec3::new(0.0, c, s), DVec3::new(1.0, 0.0, 0.0), DVec3::new(0.0, s, -c));
        up * turn
    }

    fn sun_in_sky(&self) -> DVec3 {
        let e = tilt(self.year);
        DVec3::new(self.season.cos(), self.season.sin() * e.cos(), self.season.sin() * e.sin())
    }

    /// From directions of the year 2000 to the world.
    pub fn sky(&self) -> DMat3 {
        self.stand() * precession(self.year)
    }

    /// The way to the sun.
    pub fn sun(&self) -> DVec3 {
        self.stand() * self.sun_in_sky()
    }
}

/// One star of the catalogue; lengths as shares of its distance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Star {
    pub way: [f32; 3],
    /// A year's motion.
    pub goes: [f32; 3],
    pub magnitude: f32,
    /// B-V: -0.3 is blue, 1.8 deep orange.
    pub hue: f32,
}

const FILE: &[u8] = include_bytes!("../data/stars.bin");

/// Every star down to magnitude 6.6, brightest first.
pub fn catalogue() -> Vec<Star> {
    let f = |b: &[u8]| b.first_chunk::<4>().map_or(0.0, |b| f32::from_le_bytes(*b));
    FILE[4..]
        .chunks_exact(32)
        .map(|c| {
            let v: [f32; 8] = std::array::from_fn(|i| f(&c[i * 4..]));
            Star { way: [v[0], v[1], v[2]], goes: [v[3], v[4], v[5]], magnitude: v[6], hue: v[7] }
        })
        .collect()
}

impl Star {
    /// Its direction in the frame of the year 2000 as seen in another year, and its magnitude then.
    pub fn seen(&self, year: f64) -> (DVec3, f32) {
        let p = DVec3::from(self.way.map(f64::from)) + DVec3::from(self.goes.map(f64::from)) * (year - 2000.0);
        let far = p.length();
        (p / far, self.magnitude + 5.0 * far.log10() as f32)
    }

    /// Colour of its light, brightest part 1.
    pub fn color(&self) -> Vec3 {
        // Ballesteros' temperature for a colour index, then a fit to a glowing body
        let b = self.hue.clamp(-0.35, 2.0);
        let t = 4600.0 * (1.0 / (0.92 * b + 1.7) + 1.0 / (0.92 * b + 0.62)) / 6500.0;
        let c = Vec3::new(t.powf(-0.75).min(1.35), 1.0, t.powf(0.95).min(1.5));
        c / c.max_element()
    }
}

/// Places in [`catalogue`] of stars worth a name on the page.
pub const NAMED: &[(usize, &str)] = &[
    (0, "Sirius"), (1, "Canopus"), (2, "Arcturus"), (4, "Vega"), (5, "Capella"), (6, "Rigel"), (7, "Procyon"), (8, "Achernar"), (9, "Betelgeuse"), (11, "Altair"),
    (13, "Aldebaran"), (14, "Spica"), (15, "Antares"), (16, "Pollux"), (17, "Fomalhaut"), (19, "Deneb"), (21, "Regulus"), (29, "Alnilam"), (35, "Dubhe"), (37, "Alkaid"), (47, "Polaris"), (58, "Kochab"), (350, "Thuban"),
];

#[cfg(test)]
mod tests {
    use super::*;

    fn degrees(a: DVec3, b: DVec3) -> f64 {
        a.dot(b).clamp(-1.0, 1.0).acos().to_degrees()
    }
    fn star(name: &str) -> Star {
        catalogue()[NAMED.iter().find(|n| n.1 == name).unwrap().0]
    }

    #[test]
    fn the_pole_wanders_from_thuban_to_polaris() {
        let off = |name: &str, year: f64| 90.0 - (precession(year) * star(name).seen(year).0).z.asin().to_degrees();
        // ERFA (pyerfa 2.0) for these two: checked to a thousandth of a degree
        println!("Thuban {:?}", [-3000.0, -2800.0, -2787.0, -2560.0].map(|y| off("Thuban", y)));
        println!("Polaris {:?}", [2000.0, 2026.0, 2100.0].map(|y| off("Polaris", y)));
        assert!(off("Thuban", -2790.0) < 0.2 && off("Thuban", 2000.0) > 25.0);
        assert!((off("Polaris", 2000.0) - 0.736).abs() < 0.01, "{}", off("Polaris", 2000.0));
        assert!((tilt(-2560.0).to_degrees() - 23.975).abs() < 0.02, "{}", tilt(-2560.0).to_degrees());
        assert!((tilt(2000.0).to_degrees() - 23.4393).abs() < 0.001);
    }

    #[test]
    fn the_sun_goes_round_the_right_way() {
        let at = |season: f64, hour: f64| Moment { year: 2000.0, season, hour }.sun();
        // equinox: noon in the south at 60 degrees, sunrise in the east
        let noon = at(0.0, 12.0);
        assert!((noon.y.asin() - (PI / 2.0 - LATITUDE)).abs() < 1e-6 && noon.z > 0.0 && noon.x.abs() < 1e-9, "{noon}");
        assert!((at(0.0, 6.0) - DVec3::X).length() < 1e-6, "{}", at(0.0, 6.0));
        // midsummer noon stands 23.4 degrees higher
        assert!((at(PI / 2.0, 12.0).y.asin() - (PI / 2.0 - LATITUDE + 23.4393_f64.to_radians())).abs() < 1e-3);
        // midnight in midwinter: Sirius is up in the south
        let m = Moment { year: 2000.0, season: 1.5 * PI, hour: 0.0 };
        let s = m.sky() * star("Sirius").seen(2000.0).0;
        assert!(s.y > 0.6 && s.z > 0.0, "{s}");
        // and Polaris over the north at the height of the latitude
        let p = m.sky() * star("Polaris").seen(2000.0).0;
        assert!(degrees(p, DVec3::new(0.0, LATITUDE.sin(), -LATITUDE.cos())) < 0.8, "{p}");
    }

    #[test]
    fn arcturus_was_elsewhere() {
        let a = star("Arcturus");
        // 2.28 arcseconds a year
        assert!((degrees(a.seen(2000.0).0, a.seen(-2560.0).0) - 2.89).abs() < 0.05, "{}", degrees(a.seen(2000.0).0, a.seen(-2560.0).0));
    }
}
