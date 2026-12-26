// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Slopes for trying skis on. A real mountain comes from TerrainForge; these have one thing each.
//! All of them fall towards +z.

use bevy_math::Vec3;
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
    ///
    /// The numbers were searched for in some five thousand runs: one turn a row, the wished speed, knees that
    /// take the bumps, and legs that lean into a turn before the skis come round, as they do on film. There they
    /// are a third of a turn ahead, here a sixth.
    #[must_use]
    pub fn ride(&self, s: &Skier, home: f32, fast: f32, early: f32) -> Wish {
        let half = 0.5 * self.wide;
        let odd = if ((home / half).floor() as i32).rem_euclid(2) == 0 { 0.0 } else { std::f32::consts::PI };
        let beat = std::f32::consts::PI * s.at.z / self.long + early + odd - 0.95;
        let over = s.speed() - fast;
        if over > 4.0 {
            let away = home - s.at.x;
            let side = if away.abs() > 1.0 {
                away.signum()
            } else if s.yaw.abs() > 0.1 {
                s.yaw.signum()
            } else {
                beat.sin().signum()
            };
            return Wish { turn: side, brake: 1.0, ..Wish::default() };
        }
        // Quickly from one side to the other, and a while on each.
        let sways = |x: f32| (1.98 * x.sin()).tanh() / 1.98_f32.tanh();
        let back = -0.62 * s.velocity.x.atan2(s.velocity.z) - 0.14 * (s.at.x - home).clamp(-2.0, 2.0);
        Wish {
            turn: 1.485 * sways(beat) + back,
            brake: 0.68,
            // The further across, the more they scrape: that is what holds their speed.
            skid: Some((0.746 + 0.287 * over).clamp(0.1, 1.25) * sways(beat - 0.19)),
            ..Wish::default()
        }
    }
}

/// A halfpipe down the fall line: a flat between two walls that bend up to nearly upright.
#[derive(Clone, Copy, Debug)]
pub struct Pipe {
    /// Half of the flat, metres.
    pub flat: f32,
    /// How the walls bend, metres.
    pub round: f32,
    /// How steep they are at the lip, radians.
    pub steep: f32,
}

impl Pipe {
    /// As the rules for a big one ask: 22 feet high, about 20 m from lip to lip.
    pub const BIG: Self = Self { flat: 2.0, round: 8.4, steep: 1.36 };

    /// How high its floor is `x` from the middle.
    #[must_use]
    pub fn at(&self, x: f32) -> f32 {
        let u = (x.abs() - self.flat).clamp(0.0, self.round * self.steep.sin());
        self.round - (self.round * self.round - u * u).sqrt()
    }

    /// Riding from wall to wall. `side` is the wall they go to, 1 for the one at +x, and changes when they have
    /// used up their climb.
    #[must_use]
    pub fn ride(&self, s: &Skier, side: &mut f32) -> Wish {
        let n = s.ground;
        let along = Vec3::Z.reject_from_normalized(n).normalize_or(Vec3::Z);
        let up = (Vec3::X * *side).reject_from_normalized(n).reject_from_normalized(along).normalize_or(Vec3::X * *side);
        // They turn when little of their climb is left, or little of the wall.
        let climb = s.velocity.dot(up);
        let u = ((s.feet().x.abs() - self.flat) / self.round).clamp(0.0, 1.0);
        let left = (self.steep - u.asin()) * self.round;
        if s.at.x * *side > self.flat + 0.5 * self.round && (climb < 3.5 || left < 0.4 + 0.32 * climb) {
            *side = -*side;
            return self.ride(s, side);
        }
        let to = along * 0.55 + up * 0.83;
        let goes = s.velocity.reject_from_normalized(n).normalize_or(along);
        let off = n.dot(goes.cross(to)).atan2(goes.dot(to));
        Wish { turn: (2.0 * off).clamp(-1.3, 1.3), ..Wish::default() }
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
    /// A jump built of snow.
    pub kicker: Option<Kicker>,
    /// Rollers across the way, as on a ski cross course: from and to (z), from one top to the next, and how high.
    pub rollers: Option<[f32; 4]>,
    pub pipe: Option<Pipe>,
    /// A ski cross course.
    pub cross: Option<crate::race::Cross>,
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
            kicker: None,
            rollers: None,
            pipe: None,
            cross: None,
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

/// A jump of packed snow: the slope curves up in an arc of a circle to its lip and ends there.
#[derive(Clone, Copy, Debug)]
pub struct Kicker {
    /// Where the lip is, as x of its middle and z.
    pub lip: [f32; 2],
    /// How steep it throws them up, radians above the level.
    pub up: f32,
    /// Radius of the arc, metres.
    pub radius: f32,
    pub wide: f32,
    /// Where the landing is dug up to be soft, metres behind the lip: from, to. As light as it has to be for
    /// legs to bend as long as on film, a quarter of a second.
    pub chops: [f32; 2],
}

/// Dug up snow of a landing, kg/m3.
pub(crate) const CHOPPED: f32 = 130.0;

impl Kicker {
    /// One that friends dig in the mountains, about three metres high. On a slope of 28 degrees and with 8 m/s
    /// at its lip it gives the 1.6 s in the air of the filmed backflips; its shape was chosen for that.
    #[must_use]
    pub fn booter(x: f32, z: f32) -> Self {
        Self { lip: [x, z], up: 0.37, radius: 8.0, wide: 3.4, chops: [4.0, 24.0] }
    }

    /// As somebody sees it who comes down a slope that falls so much a metre.
    #[must_use]
    pub fn jump(&self, fall: f32) -> crate::pilot::Jump {
        let high = self.high(fall, self.lip[0], self.lip[1]);
        crate::pilot::Jump { lip: Vec3::new(self.lip[0], high - fall * self.lip[1], self.lip[1]), yaw: 0.0, up: self.up, fall, high, wide: self.wide }
    }

    /// How much snow it is at a place on a slope that falls so much a metre.
    #[must_use]
    pub fn high(&self, fall: f32, x: f32, z: f32) -> f32 {
        let hill = fall.atan();
        let back = self.lip[1] - z;
        let long = self.radius * (self.up.sin() + hill.sin());
        // The face under the lip is as steep as snow stands.
        let (back, face) = if back < 0.0 { (0.0, (1.0 + back / 0.45).max(0.0)) } else { (back, 1.0) };
        if back >= long || face <= 0.0 {
            return 0.0;
        }
        let at = (self.up.sin() - back / self.radius).clamp(-1.0, 1.0).asin();
        let rise = self.radius * (hill.cos() - at.cos()) + fall * (long - back);
        let side = ((0.5 * self.wide + 0.9 - (x - self.lip[0]).abs()) / 0.9).clamp(0.0, 1.0);
        rise.max(0.0) * face * side * side * (3.0 - 2.0 * side)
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
        if let Some(pipe) = self.pipe {
            c.bed += pipe.at(x);
        }
        if let Some(cross) = &self.cross {
            c.bed += cross.high(x, z);
        }
        if let Some([from, to, long, high]) = self.rollers {
            let ease = |t: f32| t.clamp(0.0, 1.0).powi(2) * (3.0 - 2.0 * t.clamp(0.0, 1.0));
            let inside = ease((z - from) / long) * ease((to - z) / long);
            c.bed += high * inside * (0.5 - 0.5 * (std::f32::consts::TAU * (z - from) / long).cos());
        }
        if let Some(k) = &self.kicker {
            let high = k.high(self.fall, x, z);
            c.bed += high;
            c.rho += (480.0 - c.rho).max(0.0) * (high / 0.05).min(1.0);
            let past = z - k.lip[1];
            let in_it = (past - k.chops[0]).min(k.chops[1] - past).min(1.2 * k.wide - (x - k.lip[0]).abs());
            c.rho += (CHOPPED - c.rho).min(0.0) * in_it.clamp(0.0, 1.0);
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
            // It ends there as a bank, higher than skis sink, and not flush with the rock.
            c.bed += (self.depth - depth - 0.8 * (1.0 - lies)).max(0.0);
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
