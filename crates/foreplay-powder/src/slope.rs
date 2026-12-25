// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Slopes for trying skis on. A real mountain comes from TerrainForge; these have one thing each.
//! All of them fall towards +z.

use crate::ski::{Skier, Wish};
use foreplay_snow::cover::{Column, Land};

/// A mogul field: rows `long` metres apart down the hill, bumps `wide` apart across it, every other row
/// shifted by half, `high` from trough to top.
#[derive(Clone, Copy, Debug)]
pub struct Moguls {
    pub long: f32,
    pub wide: f32,
    pub high: f32,
    /// Where they start and end down the hill.
    pub from: f32,
    pub to: f32,
}

impl Moguls {
    /// After xtricky's mogul gardens. The FIS rules on paper give the slope and the jumps, not the bumps;
    /// these sizes wait to be measured from film.
    pub const FIELD: Self = Self {
        long: 3.6,
        wide: 3.4,
        high: 0.75,
        from: 20.0,
        to: 160.0,
    };

    #[must_use]
    pub fn at(&self, x: f32, z: f32) -> f32 {
        use std::f32::consts::PI;
        let ease = |t: f32| {
            let t = t.clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        let inside = ease((z - self.from) / 6.0) * ease((self.to - z) / 6.0);
        // Bumps like bricks in a wall: round tops, and troughs that wind down between them.
        let bump = 0.5 + 0.5 * (2.0 * PI * x / self.wide).cos() * (PI * z / self.long).cos();
        self.high * inside * bump.powf(1.3)
    }

    /// The line between two columns of bumps that is nearest to a place, as its x.
    #[must_use]
    pub fn line(&self, x: f32) -> f32 {
        let half = 0.5 * self.wide;
        ((x - 0.5 * half) / half).round() * half + 0.5 * half
    }

    /// Skiing them: hips down the fall line `home` (from [`Self::line`]), skis from side to side, one turn
    /// a row, at about `fast` m/s. `early` turns before the bump (radians of the beat). Whoever gets too
    /// fast for that keeps the skis across the hill until they have it back.
    #[must_use]
    pub fn ride(&self, s: &Skier, home: f32, fast: f32, early: f32) -> Wish {
        let half = 0.5 * self.wide;
        let back =
            -1.5 * s.velocity.x.atan2(s.velocity.z) - 0.25 * (s.at.x - home).clamp(-2.0, 2.0);
        let odd = if ((home / half).floor() as i32).rem_euclid(2) == 0 {
            0.0
        } else {
            std::f32::consts::PI
        };
        let beat = (std::f32::consts::PI * s.at.z / self.long + early + odd).sin();
        let over = s.speed() - fast;
        if over > 2.5 {
            let away = home - s.at.x;
            let side = if away.abs() > 1.0 {
                away.signum()
            } else if s.yaw.abs() > 0.1 {
                s.yaw.signum()
            } else {
                beat.signum()
            };
            return Wish {
                turn: side,
                brake: 1.0,
                ..Wish::default()
            };
        }
        Wish {
            turn: beat + back,
            brake: (over * 0.3).clamp(0.0, 1.0),
            ..Wish::default()
        }
    }
}

/// A slope of one steepness, with one kind of snow on it.
#[derive(Clone, Copy, Debug)]
pub struct Slope {
    /// Tangent of how steep it is.
    pub fall: f32,
    pub depth: f32,
    /// kg/m3
    pub rho: f32,
    pub moguls: Option<Moguls>,
    /// A hollow between boulders, filled to the brim with the lightest snow: x, z, radius, depth.
    pub pit: Option<[f32; 4]>,
    /// A rock band: where its edge is (z) and how high it stands over what lies below.
    pub cliff: Option<[f32; 2]>,
}

impl Slope {
    #[must_use]
    pub fn new(degrees: f32, depth: f32, rho: f32) -> Self {
        Self {
            fall: degrees.to_radians().tan(),
            depth,
            rho,
            moguls: None,
            pit: None,
            cliff: None,
        }
    }
    /// Packed by a machine overnight.
    #[must_use]
    pub fn groomed(degrees: f32) -> Self {
        Self::new(degrees, 0.6, 560.0)
    }
    /// A deep, cold, fresh fall of snow.
    #[must_use]
    pub fn powder(degrees: f32) -> Self {
        Self::new(degrees, 2.0, 75.0)
    }
    #[must_use]
    pub fn moguls(degrees: f32) -> Self {
        Self {
            moguls: Some(Moguls::FIELD),
            ..Self::new(degrees, 0.8, 480.0)
        }
    }
}

/// How far a rock face leans out, metres.
const FACE: f32 = 1.6;

impl Slope {
    /// The edge of a rock band runs in and out: where it is at `x`.
    #[must_use]
    pub fn brink(edge: f32, x: f32) -> f32 {
        edge + 0.9 * (x * 0.31).sin() + 0.4 * (x * 0.83 + 1.0).sin()
    }
}

impl Land for Slope {
    fn column(&self, x: f32, z: f32) -> Column {
        let mut c = Column {
            bed: -self.fall * z - self.depth,
            depth: self.depth,
            rho: self.rho,
            loose: 0.0,
        };
        if let Some(m) = &self.moguls {
            c.bed += m.at(x, z);
        }
        if let Some([edge, high]) = self.cliff {
            let edge = Self::brink(edge, x);
            let far = (z - edge) / FACE;
            if far > 0.0 {
                c.bed -= high * far.min(1.0);
            }
            // Snow lies up to the edge and does not hold on the face.
            let lies = ((far - 0.5).abs() / 0.5 - 1.0).clamp(0.0, 0.25) * 4.0;
            let depth = (self.depth * lies).max(0.0005);
            c.bed += self.depth - depth;
            c.depth = depth;
            // The wind drops more at the foot.
            let foot = (-((z - edge - 5.0) / 3.5).powi(2)).exp() * (far - 1.0).clamp(0.0, 1.0);
            c.depth += 0.8 * foot;
        }
        if let Some([px, pz, r, deep]) = self.pit {
            let q = ((x - px).powi(2) + (z - pz).powi(2)).sqrt() / r;
            if q < 1.0 {
                let more = deep * (1.0 - q.powi(6));
                c.bed -= more;
                // Fresh snow bridges the gaps between boulders and is half air pockets under there: by eye from a film
                // of such a fall, 15 feet in about a second.
                c.rho = c.rho + (22.0 - c.rho) * (1.0 - q.powi(6));
                c.depth += more;
            }
        }
        c
    }
}
