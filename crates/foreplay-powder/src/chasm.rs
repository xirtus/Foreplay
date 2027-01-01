// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Rock towers on a mountain side with a crack between them. A winter on them ([`crate::mountain::Mountain`]) grows over
//! the crack where it is narrow, and nobody who comes from above can see it.
//!
//! Downhill is +z. Above stands a bench, then a step down to a shoulder; the crack begins in the shoulder, a man's height
//! deep, gets deeper, opens to a mouth and comes out at the foot of the cliff in front. Sizes are after a reference clip of
//! such a fall, measured against a ski of 1.85 m and so good to about a third.

use bevy_math::Vec3;
use foreplay_quarry::grid::{Grid, layers};
use foreplay_quarry::mesh::{Soup, nets};
use foreplay_quarry::noise::{cell, fbm, noise};

#[derive(Clone, Copy, Debug)]
pub struct Chasm {
    /// Where the step down is, and where the cliff, metres down the hill.
    pub step: f32,
    pub cliff: f32,
    /// Heights of the rock on the bench over the shoulder's own, both at the step.
    pub high: f32,
    pub shoulder: f32,
    /// Half as wide as all of it.
    pub wide: f32,
    pub seed: f32,
    /// Whether there is a crack. The same towers without one tell how the snow lies over it.
    pub split: bool,
}

impl Default for Chasm {
    fn default() -> Self {
        Self { step: -1.0, cliff: 8.0, high: 2.8, shoulder: -1.6, wide: 7.0, seed: 3.0, split: true }
    }
}

/// Where the crack is: from the step, how wide it is there, and how deep its floor lies under the shoulder.
const CRACK: [[f32; 3]; 6] = [[0.7, 0.0, 4.4], [1.0, 1.3, 5.4], [1.9, 1.45, 8.5], [3.8, 1.6, 11.0], [8.0, 1.6, 12.0], [13.0, 1.8, 13.5]];
/// How far apart its walls stand at the brim, where they lean over it.
const BRIM: f32 = 1.15;

fn soft_min(a: f32, b: f32, k: f32) -> f32 {
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}

impl Chasm {
    /// The middle of the crack, across the hill.
    #[must_use]
    pub fn middle(&self, z: f32) -> f32 {
        0.28 * (0.9 * (z - self.step)).sin()
    }

    fn crack(&self, z: f32) -> (f32, f32) {
        if !self.split {
            return (-1.0, self.shoulder);
        }
        let s = z - self.step;
        let k = CRACK.iter().rposition(|c| c[0] <= s).unwrap_or(0).min(CRACK.len() - 2);
        let t = ((s - CRACK[k][0]) / (CRACK[k + 1][0] - CRACK[k][0])).clamp(0.0, 1.0);
        let at = |i: usize| CRACK[k][i] + (CRACK[k + 1][i] - CRACK[k][i]) * t;
        (if s < CRACK[0][0] { -1.0 } else { at(1) }, self.shoulder - at(2))
    }

    /// Metres from the towers without what is broken off them, below 0 inside.
    fn plain(&self, p: Vec3) -> f32 {
        // Side walls lean in a little and wind.
        let side = p.x.abs() - self.wide - 1.3 * noise(Vec3::new(p.x.signum() * 7.0, p.y * 0.2, p.z * 0.23 + self.seed)) + 0.10 * (p.y - self.shoulder);
        let bend = |k: f32| 1.1 * noise(Vec3::new(p.x * 0.35, k, self.seed));
        let bench = (0.94 * (p.y - self.shoulder - self.high + 0.35 * (p.z - self.step))).max(p.z - self.step - 0.5 * bend(1.0)).max(side + 1.5);
        let front = p.z - self.cliff - bend(4.0) + 0.08 * (p.y - self.shoulder);
        // Boulders lie on the shoulder: they make the pillows.
        let mut lies = 0.96 * (p.y - self.shoulder + 0.26 * (p.z - self.step));
        for k in 0..7 {
            let r = |i: i32| 0.5 + 0.5 * cell(k * 7 + i, 91);
            let (x, z) = (if k % 2 == 0 { 1.0 } else { -1.0 } * (1.7 + 4.2 * r(1).abs()), self.step + 1.8 + 6.5 * r(2).abs());
            let size = Vec3::new(0.8 + 0.6 * r(3), 0.45 + 0.5 * r(4), 0.8 + 0.5 * r(5));
            let d = (p - Vec3::new(x, self.shoulder - 0.26 * (z - self.step), z)) / size;
            lies = soft_min(lies, (d.length() - 1.0) * size.min_element(), 0.3);
        }
        let shoulder = lies.max(front).max(side);
        let (wide, floor) = self.crack(p.z);
        // From the brim down it widens.
        let brim = ((p.y - self.shoulder + 0.26 * (p.z - self.step) + 1.5) / 1.2).clamp(0.0, 1.0);
        let wide = if p.z < self.cliff - 0.8 { wide + (wide.min(BRIM) - wide) * brim } else { wide };
        let open = ((p.x - self.middle(p.z)).abs() - 0.5 * wide).max(floor - p.y);
        bench.min(shoulder).max(-open)
    }

    /// How far the rock stands out: beds a hand to a foot thick, cut into blocks by joints, some of them gone.
    fn broken(&self, p: Vec3) -> f32 {
        let bent = p.y + 0.10 * p.x + 0.5 * fbm(p * 0.25, 2, 0.5);
        let (thick, bed) = (0.42, (bent / 0.42).floor());
        let own = |k: f32, salt: u32| cell((bed * 31.0 + k) as i32, salt);
        let along = |v: f32, long: f32, salt: u32| {
            let q = v / long + 0.5 * own(0.0, salt);
            (q.floor(), (q - q.floor()).min(q.ceil() - q) * long)
        };
        let ((i, u), (j, v)) = (along(p.x + 0.3 * p.z, 1.15, 5), along(p.z - 0.3 * p.x, 0.95, 6));
        let within = bent / thick - bed;
        let rim = (within.min(1.0 - within) * thick).min(u).min(v);
        let block = own(i * 5.0 + j * 17.0, 9);
        0.13 * own(0.0, 2) + 0.11 * block - 0.05 * (1.0 - rim / 0.035).max(0.0) + 0.06 * fbm(p * 2.3, 3, 0.55)
    }

    /// Metres from the rock at a place, below 0 inside.
    #[must_use]
    pub fn far(&self, p: Vec3) -> f32 {
        let d = self.plain(p);
        if d.abs() > 0.8 { d } else { d - self.broken(p) }
    }

    /// The land below the towers is hollowed out in front of the cliff: how much lower it is there.
    #[must_use]
    pub fn scoop(&self, x: f32, z: f32) -> f32 {
        let ease = |a: f32, b: f32, v: f32| {
            let t = ((v - a) / (b - a)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        8.0 * ease(self.cliff - 3.5, self.cliff + 1.5, z) * (1.0 - ease(self.cliff + 8.0, self.cliff + 24.0, z)) * (-(x / 11.0).powi(2)).exp()
    }

    /// The land under the towers, hollowed out, and with the floor of the crack cut into it.
    fn under(&self, x: f32, z: f32, land: f32) -> f32 {
        let land = land - self.scoop(x, z);
        let (wide, floor) = self.crack(z);
        if z < self.step + CRACK[CRACK.len() - 1][0] && (x - self.middle(z)).abs() < 0.5 * wide + 0.3 { land.min(floor) } else { land }
    }

    /// Height of the highest rock at a place, if the land around is `land` high there.
    #[must_use]
    pub fn high(&self, x: f32, z: f32, land: f32) -> f32 {
        let land = self.under(x, z, land);
        if x.abs() > self.wide + 3.0 || z > self.cliff + 3.0 || z < self.step - 14.0 {
            return land;
        }
        // Down from above to the first rock.
        let mut y = self.shoulder + self.high + 8.0;
        while y > land {
            let d = self.far(Vec3::new(x, y, z));
            if d < 0.0 {
                return y;
            }
            y -= (0.6 * d).max(0.012);
        }
        land
    }

    /// Metres from the rock or the land around it, if that is `land` high there; below 0 inside.
    #[must_use]
    pub fn solid(&self, p: Vec3, land: f32) -> f32 {
        // Straight up from a slope of 40 degrees it is farther than out from it.
        self.far(p).min(0.77 * (p.y - self.under(p.x, p.z, land)))
    }

    /// Its skin in cells of `h` metres, for a picture. What is under `land` is left out.
    #[must_use]
    pub fn skin(&self, h: f32, land: impl Fn(f32, f32) -> f32 + Sync) -> Soup {
        let lo = Vec3::new(-self.wide - 2.5, self.shoulder - 16.0, self.step - 8.0);
        let hi = Vec3::new(self.wide + 2.5, self.shoulder + self.high + 3.5, self.cliff + 3.0);
        let mut g = Grid::new(lo, hi, h);
        let (n, origin) = (g.n, g.origin);
        layers(&mut g.v, n[0] * n[1], |k, layer| {
            for x in 0..n[0] {
                let (px, pz) = (origin.x + x as f32 * h, origin.z + k as f32 * h);
                let under = self.under(px, pz, land(px, pz)) - 0.6;
                for y in 0..n[1] {
                    let p = Vec3::new(px, origin.y + y as f32 * h, pz);
                    layer[x + n[0] * y] = self.far(p).max(under - p.y);
                }
            }
        });
        g.close();
        nets(&g)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mountain::{Mountain, Winter};
    use crate::rider::Rider;
    use crate::ski::{Skis, Wish};
    use bevy_math::Vec2;
    use foreplay_motion::duo::Build;
    use foreplay_snow::cover::{Cover, Land};

    fn hill() -> Mountain {
        let (c, n, cell) = (Chasm::default(), 320usize, 0.125);
        let from = Vec2::new(-20.0, -18.0);
        let rock = (0..n * n).map(|k| {
            let (x, z) = ((k % n) as f32 * cell + from.x, (k / n) as f32 * cell + from.y);
            c.high(x, z, -0.84 * z)
        });
        Mountain::new(rock.collect(), n, cell, from, Winter { depth: 2.0, rho: 65.0, evens: 0.4, gaps: 0.0, weak: None, ..Winter::default() })
    }

    /// Snow hides the crack where somebody comes down on it, and it stays open where it is wide.
    #[test]
    fn a_winter_hides_the_crack() {
        let (m, c) = (hill(), Chasm::default());
        // From above it looks like the snow beside it, and there is a house's height under it.
        for z in [2.0, 3.0, 4.0, 5.0] {
            let x = c.middle(z);
            assert!((m.column(x, z).top() - m.column(3.0, z).top()).abs() < 0.3, "it shows at {z}");
            assert!(m.hollow(x, z).is_some(), "no crack at {z}");
        }
        assert!(m.column(0.0, 5.0).top() - m.hollow(0.0, 5.0).unwrap().bed > 7.0);
        assert!(m.traps().len() > 5);
    }

    /// No crack is left under a trail that many have ridden across it, and beside the trail it still is.
    #[test]
    fn a_ridden_trail_has_no_roofs() {
        let (mut m, c) = (hill(), Chasm::default());
        let line = [-6.0, 6.0].map(|x| Vec3::new(x, 0.0, 3.0));
        m.tread(&line, 0.6, 420.0);
        let on = m.column(c.middle(3.0), 3.0);
        assert!(m.hollow(c.middle(3.0), 3.0).is_none() && on.rho > 400.0 && on.depth < 2.0, "{on:?}");
        assert!((on.top() - m.column(3.0, 3.0).top()).abs() < 0.5, "the trail has a hole");
        assert!(m.hollow(c.middle(5.0), 5.0).is_some());
    }

    /// Measured on a reference clip: who comes down on it at 6 to 7 m/s is gone within a quarter of a second, tumbles
    /// through the powder at much the same speed, and lies still about ten metres down within five seconds. A millimetre
    /// at the start sends a tumble another way, so nine falls are looked at: each must end well, and on average they
    /// must keep their speed. One may pass through a gap and go faster, but snow always brakes it.
    #[test]
    fn who_lands_on_it_falls_through() {
        let m = hill();
        let fastest: Vec<f32> = (0..9).map(|k| falls_in(&m, -1.8 + k as f32 * 0.001)).collect();
        assert!(fastest.iter().sum::<f32>() / 9.0 < 9.5, "the snow does not hold them back: {fastest:?}");
    }

    /// One fall from `z` up the hill: how fast they get, m/s.
    fn falls_in(m: &Mountain, z: f32) -> f32 {
        let mut cover = Cover::new(0.05);
        cover.pours = true;
        let mut r = Rider::new(Build::plain(1.78), Skis::POWDER, m, &cover, (0.0, z), 0.0);
        r.skier.velocity = Vec3::new(0.0, -0.3, 1.0) * 2.6;
        let snow = cover.top(m, 0.0, 0.8);
        let (mut poured, mut broke, mut under, mut fast, mut still) = (0.0, None, None, 0.0f32, None);
        for i in 0..420 {
            r.step(1.0 / 60.0, &Wish::default(), m, &mut cover);
            cover.settle(m);
            poured += cover.falls.drain(..).map(|f| f.kg).sum::<f32>();
            let (t, s) = (i as f32 / 60.0, &r.skier);
            if r.tumble.is_some() {
                broke = broke.or(Some(t));
                fast = fast.max(s.speed());
                if s.at.y < snow - 1.0 {
                    under = under.or(Some(t));
                }
                still = if s.speed() < 0.15 { still.or(Some(t)) } else { None };
            }
        }
        let (broke, under, still) = (broke.expect("it holds"), under.expect("they stay on top"), still.expect("they never lie still"));
        let deep = snow - r.skier.at.y;
        println!("under after {:.2} s, still after {:.2} s, {deep:.1} m down, {fast:.1} m/s at most, {poured:.0} kg after them", under - broke, still - broke);
        assert!(under - broke < 0.7 && still - broke < 5.0 && (8.0..12.0).contains(&deep) && poured > 500.0);
        let free = (2.6f32.powi(2) + 2.0 * 9.81 * deep).sqrt();
        assert!(fast < 0.85 * free, "{fast} m/s, as if through air ({free} m/s)");
        assert!(r.skier.at.x.abs() < 1.5, "inside the rock");
        fast
    }
}
