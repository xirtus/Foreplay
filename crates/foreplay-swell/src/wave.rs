// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The solved wave peeling along a coast, in metres and seconds.
//!
//! `x` runs along the crest the way the curl peels, `y` is up from still water
//! and `z` runs to the beach. The world walks with the crest line, so the wave
//! stays at `z = 0` while the curl runs along `x` at [`Wave::peel`]. What the
//! boards ride and what the shader draws (`look/wave.wgsl`) is the same sum.

use crate::sheet::{RUNGS, Sheet};
use bevy_math::Vec3;

const GRAVITY: f32 = 9.81;

#[derive(Clone, Debug)]
pub struct Wave {
    pub sheet: Sheet,
    /// Depth of the water before the reef (m); the whole wave grows with it.
    pub depth: f32,
    /// How much taller and narrower than the tank's wave it stands. A long
    /// straight crest in a tank breaks lower than one that bends round a reef.
    pub tall: f32,
    pub narrow: f32,
    /// Speed of the curl along the crest (m/s).
    pub peel: f32,
    /// How uneven it is, 0 a machine-made wave, 1 the sea.
    pub wild: f32,
}

/// A spot on the water.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Spot {
    pub at: Vec3,
    /// Out of the water.
    pub normal: Vec3,
    /// Up the sheet: from the beach over the face, the roof and the lip to the back.
    pub up: Vec3,
    /// Speed of the water in this world, which walks along with the crest line.
    pub flow: Vec3,
    pub white: f32,
    pub age: f32,
}

impl Default for Wave {
    fn default() -> Self {
        Self { sheet: Sheet::hollow(), depth: 5.0, tall: 1.42, narrow: 0.90, peel: 9.5, wild: 1.0 }
    }
}

/// 0 up to `a`, 1 from `b`, smooth between.
#[must_use]
pub fn ease(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl Wave {
    /// Seconds in one unit of the sheet's time.
    #[must_use]
    pub fn beat(&self) -> f32 {
        (self.depth / GRAVITY).sqrt()
    }

    /// How fast the crest line runs at the beach (m/s).
    #[must_use]
    pub fn pace(&self) -> f32 {
        self.sheet.pace * self.depth / self.beat() * self.narrow
    }

    /// Age of the section at `x`: 0 where the face stands upright, more behind the curl.
    #[must_use]
    pub fn age(&self, x: f32, t: f32) -> f32 {
        let s = x - self.peel * t;
        let lumps = 0.26 * (x * 0.31 + 1.3 - t * 0.4).sin() + 0.17 * (x * 0.73 + 0.7 * t).sin() + 0.10 * (x * 1.63 + 2.1 - 0.9 * t).sin();
        -s / (self.peel * self.beat()) + lumps * self.wild
    }

    /// How tall the wave stands at `x`, against the tank's.
    #[must_use]
    pub fn swell(&self, x: f32, t: f32) -> f32 {
        let s = x - self.peel * t;
        let lumps = 0.05 * (x * 0.19 + 0.5).sin() + 0.035 * (x * 0.47 + 2.0 + 0.3 * t).sin();
        (1.0 - 0.45 * ease(15.0, 160.0, s) - 0.55 * ease(25.0, 140.0, -s)) * (1.0 + lumps * self.wild)
    }

    /// The crest line bends out to sea away from the curl.
    #[must_use]
    pub fn bend(&self, x: f32, t: f32) -> f32 {
        let s = x - self.peel * t;
        -0.0022 * s * s / (1.0 + s.abs() / 60.0)
    }

    /// Where the water at `rung` lay when the sea was calm, in metres across
    /// the crest. The water keeps this number wherever the wave carries it, so
    /// foam and anything else that floats is held by it.
    #[must_use]
    pub fn calm(&self, x: f32, rung: f32, t: f32) -> f32 {
        self.sheet.at(self.age(x, t), rung).label * self.depth * self.narrow + self.bend(x, t)
    }

    pub(crate) fn point(&self, x: f32, rung: f32, t: f32) -> Vec3 {
        let r = self.sheet.at(self.age(x, t), rung);
        Vec3::new(x, r.y * self.depth * self.tall * self.swell(x, t), r.x * self.depth * self.narrow + self.bend(x, t))
    }

    /// The water at `x` along the crest and `rung` across it.
    #[must_use]
    pub fn spot(&self, x: f32, rung: f32, t: f32) -> Spot {
        let age = self.age(x, t);
        let r = self.sheet.at(age, rung);
        let at = self.point(x, rung, t);
        let along = self.point(x + 0.2, rung, t) - self.point(x - 0.2, rung, t);
        let up = (self.point(x, (rung - 0.6).max(0.0), t) - self.point(x, (rung + 0.6).min(RUNGS as f32 - 1.0), t)).normalize_or(Vec3::NEG_Z);
        let speed = self.depth / self.beat();
        Spot {
            at,
            normal: along.cross(up).normalize_or(Vec3::Y),
            up,
            flow: Vec3::new(0.0, r.v * speed * self.tall, (r.u - self.sheet.pace) * speed * self.narrow),
            white: r.white,
            age,
        }
    }

    /// How high the water is over a place, the top of it where the lip hangs over,
    /// with the small mixed sea that `look/water.wgsl` lays over it.
    #[must_use]
    pub fn height(&self, x: f32, z: f32, t: f32) -> f32 {
        let mut a = self.point(x, 0.0, t);
        let mut top = f32::MIN;
        let (mut near, mut off) = (a.y, (a.z - z).abs());
        for r in (3..RUNGS).step_by(3).chain([RUNGS - 1]) {
            let b = self.point(x, r as f32, t);
            if (a.z - z) * (b.z - z) <= 0.0 && (b.z - a.z).abs() > 1e-5 {
                top = top.max(a.y + (b.y - a.y) * (z - a.z) / (b.z - a.z));
            }
            if (b.z - z).abs() < off {
                (near, off) = (b.y, (b.z - z).abs());
            }
            a = b;
        }
        // past the ends of the sheet the sea is as high as there
        let past = if top > f32::MIN { 0.0 } else { off };
        let line = ((z + 0.0011 * x * x / (1.0 + x.abs() / 300.0)) * 0.0720 + 0.6 * (x * 0.006 + 1.0).sin()).sin();
        let small = ease(-30.0, -75.0, z) * (1.5 * (0.5 + 0.5 * line).powf(2.6) - 0.35)
            + 0.10 * (x * 0.33 + z * 0.21 - t * 1.9).sin()
            + 0.07 * (x * -0.27 + z * 0.52 + t * 2.3).sin()
            + 0.045 * (x * 0.9 + z * 0.6 - t * 3.1).sin();
        let open = (past / 12.0).min(1.0).max(ease(60.0, 200.0, (x - self.peel * t).abs()));
        (if past > 0.0 { near } else { top }) + small * (0.25 + 0.75 * open)
    }

    /// The rung whose water is nearest to `p`, looked for near `guess` first.
    #[must_use]
    pub fn nearest(&self, p: Vec3, t: f32, guess: Option<f32>) -> f32 {
        let far = |r: f32| self.point(p.x, r, t).distance_squared(p);
        let (from, to) = guess.map_or((0.0, RUNGS as f32 - 1.0), |g| ((g - 14.0).max(0.0), (g + 14.0).min(RUNGS as f32 - 1.0)));
        let mut best = (far(from), from);
        let mut r = from;
        while r <= to {
            let d = far(r);
            if d < best.0 {
                best = (d, r);
            }
            r += 1.0;
        }
        let mut step = 0.5;
        while step > 0.01 {
            for r in [best.1 - step, best.1 + step] {
                let r = r.clamp(0.0, RUNGS as f32 - 1.0);
                let d = far(r);
                if d < best.0 {
                    best = (d, r);
                }
            }
            step *= 0.6;
        }
        best.1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn water_keeps_its_place_on_the_calm_sea() {
        // carry a bit of water up the face with the flow: its number must not move
        let w = Wave { wild: 0.0, ..Wave::default() };
        let (x, dt) = (100.0, 1.0 / 240.0);
        for start in [200.0f32, 190.0, 175.0] {
            let mut t = x / w.peel - 3.0;
            let mut r = start;
            let mut p = w.spot(x, r, t).at;
            let from = w.calm(x, r, t);
            for _ in 0..360 {
                p += w.spot(x, r, t).flow * dt;
                t += dt;
                r = w.nearest(p, t, Some(r));
            }
            let moved = w.calm(x, r, t) - from;
            assert!(moved.abs() < 1.0, "water from rung {start} slid {moved} m along the skin");
        }
    }
}
