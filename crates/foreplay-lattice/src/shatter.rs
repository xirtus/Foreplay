// SPDX-License-Identifier: MPL-2.0
//! How a piece of snow, sand or dirt breaks: one blow gives big pieces, crumbs and powder at once.
//!
//! Measured rubble follows one law over a wide range of sizes: the number of pieces larger than
//! `r` goes as `r^-D`. Taken by rank, the i-th largest piece then has the size `i^(-1/D)` of the
//! largest, and as all of them together weigh what was broken, `D` alone settles how big the
//! largest is and how much is powder. With D = 2.13 a third of the mass stays in one piece; with
//! D = 2.82 the largest holds a sixteenth and most of it is fine.
//!
//! What is measured, and by whom:
//! - Snow in avalanche deposits: D = 2.13 at Punta Seehore, "Fractal grain distribution in snow
//!   avalanche deposits", Journal of Glaciology; its authors put wet snow near 2 and dry above.
//! - Sandy clay 2.61, terrace sand and gravel 2.82: Turcotte's table, as given by Carpinteri and Pugno.
//! - Strength of snow: K rho^2.91 exp(-0.235 theta), Journal of the Japanese Society of Snow and
//!   Ice 64(4), theta the water content in percent of the volume.
//! - Snow only makes lasting granules above -1 degrees: Steinkogler and others 2015.
//! - Dry soil aggregates: 70 to 305 kPa (USDA, Man966).
//!
//! What is our own choice: how D goes from one measured end to the other in between, and that a
//! blow `v` times harder than needed makes `v^2` families of pieces, which is the size against
//! speed to the power -2/3 of Grady's theory of fragments.
use crate::util::*;

/// What is broken.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stuff {
    /// the D of the law, between 2 and 3: near 2 blocks, near 3 powder
    pub d: f32,
    /// what holds it together, in Pa
    pub strength: f32,
}
impl Stuff {
    /// Snow by density (kg/m3), temperature (degrees) and water (percent of the volume).
    pub fn snow(rho: f32, celsius: f32, water: f32) -> Stuff {
        let k = 4.97e-4; // new and settled snow
        let strength = k * rho.max(1.0).dpowf(2.91) * (-0.235 * water).dexp();
        // cold and light: powder. Close to melting, or packed hard: blocks
        let warm = smooth(-10.0, -1.0, celsius);
        let packed = smooth(120.0, 350.0, rho);
        Stuff {
            d: lerp(2.92, 2.13, 1.0 - (1.0 - warm * 0.7) * (1.0 - packed)),
            strength,
        }
    }
    /// Sand by the cohesion that its water gives it (kPa). Dry sand has none and is all grains.
    pub fn sand(kpa: f32) -> Stuff {
        let q = clamp(kpa / 1.2, 0.0, 1.0);
        // a touch of water binds a few crumbs, a full bond breaks as sandy clay does
        Stuff {
            d: 3.0 - (3.0 - 2.61) * q.sqrt(),
            strength: kpa * 1000.0,
        }
    }
    /// Loam by its water, 0 dry, 1 at the plastic limit, where it crumbles best; more is mud.
    pub fn soil(water: f32) -> Stuff {
        // dry clods are hard and break into blocks and dust, moist ones into crumbs, mud not at all
        let moist = clamp(water, 0.0, 1.0);
        let mud = smooth(1.0, 1.6, water);
        Stuff {
            d: lerp(lerp(2.61, 2.72, moist), 2.2, mud),
            strength: 150_000.0 * (-3.5 * water.max(0.0)).dexp(),
        }
    }
    /// Share of the mass in the largest of `families` equal largest pieces, each.
    fn largest(&self, families: f32) -> f32 {
        // the sum over i of i^(-3/D): the first terms, and the rest as an integral
        let s = 3.0 / clamp(self.d, 1.5, 2.995);
        let (mut sum, n) = (0.0, 24);
        for i in 1..=n {
            sum += (i as f32).dpowf(-s);
        }
        sum += (n as f32 + 0.5).dpowf(1.0 - s) / (s - 1.0);
        1.0 / (sum * families)
    }
    /// One piece picked by weight out of all that a blow `hard` times what it needs makes: its share of
    /// the mass. `u`, from 0 to 1, is how much of the mass lies in pieces smaller than it. For snow or
    /// dirt that is cut off bit by bit, where there is no one break to go through.
    pub fn pick(&self, hard: f32, u: f32) -> f32 {
        let d = clamp(self.d, 1.5, 2.995);
        self.largest((hard * hard).clamp(1.0, 64.0)) * u.dpowf(3.0 / (3.0 - d))
    }
    /// Break `kg` with a blow `hard` times what it needs. `each` gets the share of the mass of every
    /// piece, largest first, down to `least`, and says whether there is room for it. Gives the share
    /// that is finer than that: powder.
    pub fn shatter(
        &self,
        hard: f32,
        least: f32,
        rng: &mut Rng,
        mut each: impl FnMut(&mut Rng, f32) -> bool,
    ) -> f32 {
        let families = (hard * hard).clamp(1.0, 64.0);
        let big = self.largest(families);
        let mut left = 1.0f32;
        for i in 0..4096 {
            // every rank stands for `families` pieces of that size
            let rank = ((i as f32 + 0.5) / families).max(0.5) + 0.5;
            let even = big * rank.dpowf(-3.0 / self.d);
            if even < least || left < least {
                break;
            }
            let share = (even * (0.8 + 0.4 * rng.f())).min(left);
            if !each(rng, share) {
                break;
            }
            left -= share;
        }
        left
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Shares of the pieces, and of the powder, for pieces down to a ten thousandth.
    fn broken(s: Stuff, hard: f32) -> (Vec<f32>, f32) {
        let mut p = vec![];
        let dust = s.shatter(hard, 1e-4, &mut Rng(5), |_, m| {
            p.push(m);
            true
        });
        (p, dust)
    }

    #[test]
    fn nothing_is_lost_and_the_sizes_follow_the_measured_law() {
        for d in [2.13f32, 2.61, 2.82] {
            let (p, dust) = broken(Stuff { d, strength: 1.0 }, 1.0);
            assert!((p.iter().sum::<f32>() + dust - 1.0).abs() < 1e-4);
            // count the pieces above two sizes a factor of four in radius apart
            let more = |m: f32| p.iter().filter(|&&q| q > m).count() as f32;
            let (a, b) = (p[0] / 64.0, p[0] / 4096.0f32.min(p[0] / 1.2e-4));
            let got = 3.0 * (more(b) / more(a)).ln() / (a / b).ln();
            println!(
                "D {d}: got {got:.2}, largest {:.2}, {} pieces, powder {dust:.2}",
                p[0],
                p.len()
            );
            assert!((got - d).abs() < 0.3, "D {d}, counted {got}");
        }
    }
    /// Picked one by one by weight, pieces come out as they do from one break.
    #[test]
    fn picked_pieces_follow_the_same_law() {
        for rho in [100.0, 200.0, 330.0] {
            let s = Stuff::snow(rho, -8.0, 0.0);
            let (p, _) = broken(s, 1.5);
            let cut = p[0] / 100.0;
            let one = p.iter().filter(|q| **q < cut).sum::<f32>() + broken(s, 1.5).1;
            let many = (0..1000).filter(|i| s.pick(1.5, (*i as f32 + 0.5) / 1000.0) < cut).count() as f32 / 1000.0;
            println!("{rho} kg/m3: {one:.2} of it is small in one break, {many:.2} picked");
            assert!((one - many).abs() < 0.12);
        }
    }
    #[test]
    fn powder_snow_wet_snow_and_slabs_break_differently() {
        let powder = broken(Stuff::snow(80.0, -12.0, 0.0), 1.0);
        let slab = broken(Stuff::snow(320.0, -6.0, 0.0), 1.0);
        let wet = broken(Stuff::snow(300.0, 0.0, 3.0), 1.0);
        println!(
            "powder {:.2}/{:.2}, slab {:.2}/{:.2}, wet {:.2}/{:.2} largest/fine",
            powder.0[0], powder.1, slab.0[0], slab.1, wet.0[0], wet.1
        );
        assert!(
            powder.1 > 0.5 && powder.0[0] < 0.06,
            "mostly powder, with a few clumps"
        );
        assert!(
            slab.0[0] > 0.2 && slab.1 < 0.3 && slab.1 > 0.01,
            "blocks, crumbs and some powder"
        );
        assert!(wet.0[0] > 0.2);
        // measured: kPa for settled snow, about a tenth of a kPa for powder, half gone at 3 % water
        assert!((5e3..15e3).contains(&Stuff::snow(300.0, -5.0, 0.0).strength));
        assert!(Stuff::snow(80.0, -12.0, 0.0).strength < 300.0);
        let gone = Stuff::snow(300.0, 0.0, 3.0).strength / Stuff::snow(300.0, 0.0, 0.0).strength;
        assert!((gone - 0.494).abs() < 0.01);
    }
    #[test]
    fn dry_sand_is_grains_damp_sand_clods_and_a_harder_blow_breaks_finer() {
        assert!(broken(Stuff::sand(0.0), 1.0).1 > 0.95);
        let damp = Stuff::sand(1.2);
        let (soft, hard) = (broken(damp, 1.0), broken(damp, 3.0));
        assert!(soft.0[0] > 0.1, "{}", soft.0[0]);
        // three times the speed, 3^(-2/3) of the size
        let size = (hard.0[0] / soft.0[0]).cbrt();
        assert!((0.40..0.58).contains(&size), "{size}");
        assert!(hard.1 > soft.1);
    }
    #[test]
    fn moist_soil_crumbles_finest() {
        let big = |w| broken(Stuff::soil(w), 1.0).0[0];
        assert!(big(0.9) < big(0.0) && big(0.9) < big(1.6));
    }
}
