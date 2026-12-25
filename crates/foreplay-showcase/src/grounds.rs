//! Where people play in the meadow beside the skate park: a mown soccer pitch
//! an ice rink and an asphalt court for roller hockey ([`crate::rink`] is the model of both).
//!
//! The ground is graded, not levelled: the pitch lies on the plane that fits
//! the meadow best, with the small bumps every lawn has, and runs out into the
//! land around it. The game itself ([`crate::play::pitch`]) is played on that
//! plane. The rinks stand level on pads of their own.

use crate::layout::{Grid, Layout};
use bevy_math::{Mat4, Quat, Vec2, Vec3};
use foreplay_motion::ball::Goal;

/// Middle and heading of the pitch: past the skate park, where the meadow is
/// flat without its run-out.
const AT: Vec2 = Vec2::new(-125.0, 28.0);
const YAW: f32 = std::f32::consts::FRAC_PI_6;
/// Half as wide and half as long as what is played on (m).
pub const HALF: Vec2 = Vec2::new(6.5, 10.5);
/// The same of the rink, with the radius of its corners.
const RINK_AT: Vec2 = Vec2::new(-218.0, 112.0);
const RINK_YAW: f32 = 2.094;
/// Where the court on asphalt is; it is as large as the rink.
const COURT_AT: Vec2 = Vec2::new(-168.0, 136.0);
const COURT_YAW: f32 = 1.047;
pub const RINK: Vec2 = Vec2::new(7.0, 12.0);
pub const CORNER: f32 = 3.5;
/// The ice lies this far over the grass round it (m).
pub const OVER: f32 = 0.14;
/// Mown past the lines, and how far the grading runs out (m).
const MOWN: f32 = 1.2;
const RUNS_OUT: f32 = 4.5;

/// A field on a gentle slope.
#[derive(Clone, Copy, Debug)]
pub struct Field {
    /// Its middle, on the ground.
    pub at: Vec3,
    /// From the field, where the ground is level at 0, to the world.
    pub turn: Quat,
    pub half: Vec2,
    /// How round its corners are.
    pub corner: f32,
    pub floor: Floor,
}

/// What one plays on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Floor {
    Grass,
    Ice,
    Asphalt,
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl Field {
    /// On the plane through `grid` that is nearest to it.
    fn fit(grid: &Grid<f32>, at: Vec2, yaw: f32, half: Vec2) -> Self {
        let q = Quat::from_rotation_y(yaw);
        let (mut sum, mut rise, mut n) = (0.0, Vec2::ZERO, 0.0);
        let mut spread = Vec2::ZERO;
        for i in -20..=20 {
            for j in -20..=20 {
                let d = Vec2::new(i as f32, j as f32) / 20.0 * half;
                let w = q * Vec3::new(d.x, 0.0, d.y);
                let h = grid.sample(at.x + w.x, at.y + w.z);
                sum += h;
                rise += d * h;
                spread += d * d;
                n += 1.0;
            }
        }
        let slope = rise / spread;
        let up = Vec3::new(-slope.x, 1.0, -slope.y).normalize();
        Self { at: Vec3::new(at.x, sum / n, at.y), turn: q * Quat::from_rotation_arc(Vec3::Y, up), half, corner: 0.0, floor: Floor::Grass }
    }

    /// From the field to the world.
    #[must_use]
    pub fn frame(&self) -> Mat4 {
        Mat4::from_rotation_translation(self.turn, self.at)
    }

    /// A place in the world, seen from the field.
    #[must_use]
    pub fn local(&self, p: Vec3) -> Vec3 {
        self.turn.inverse() * (p - self.at)
    }

    /// The way a heading in the world points on the field.
    #[must_use]
    pub fn heading(&self) -> f32 {
        let z = self.turn * Vec3::Z;
        z.x.atan2(z.z)
    }

    /// Height of its plane.
    fn plane(&self, p: Vec2) -> f32 {
        let up = self.turn * Vec3::Y;
        self.at.y - ((p.x - self.at.x) * up.x + (p.y - self.at.z) * up.z) / up.y
    }

    /// Metres past its lines, negative on it.
    #[must_use]
    pub fn past(&self, p: Vec2) -> f32 {
        let d = self.local(Vec3::new(p.x, self.plane(p), p.y));
        let q = Vec2::new(d.x, d.z).abs() - self.half + self.corner;
        q.max(Vec2::ZERO).length() + q.x.max(q.y).min(0.0) - self.corner
    }

    /// How far it is mown, 0 to 1.
    #[must_use]
    pub fn mown(&self, p: Vec2) -> f32 {
        1.0 - smooth(MOWN, MOWN + 1.5, self.past(p))
    }

    /// The two hockey goals, on the ice.
    #[must_use]
    pub fn hockey_goals(&self) -> [Goal; 2] {
        let z = self.half.y - 2.6;
        [Goal::hockey(Vec3::NEG_Z * z, 0.0), Goal::hockey(Vec3::Z * z, std::f32::consts::PI)]
    }

    /// The two goals, on the field.
    #[must_use]
    pub fn goals(&self) -> [Goal; 2] {
        let z = self.half.y - 0.9;
        [Goal::small(Vec3::NEG_Z * z, 0.0), Goal::small(Vec3::Z * z, std::f32::consts::PI)]
    }
}

impl Layout {
    /// How far the grass is kept short at `p`, 0 to 1: on the pitch, and round
    /// the rink.
    #[must_use]
    pub fn mown(&self, p: Vec2) -> f32 {
        let pitch = self.pitch.as_ref().map_or(0.0, |f| f.mown(p));
        let rink = self.rinks().map(|f| f.mown(p) * smooth(0.0, 0.3, f.past(p))).fold(0.0, f32::max);
        pitch.max(rink)
    }

    /// The rink of ice and the one of asphalt.
    pub fn rinks(&self) -> impl Iterator<Item = &Field> {
        self.rink.iter().chain(&self.court)
    }

    /// Levels a place for the rink.
    pub(crate) fn build_rink(&mut self) {
        self.rink = Some(self.level(RINK_AT, RINK_YAW, Floor::Ice));
    }

    /// The same for the court.
    pub(crate) fn build_court(&mut self) {
        self.court = Some(self.level(COURT_AT, COURT_YAW, Floor::Asphalt));
    }

    fn level(&mut self, at: Vec2, yaw: f32, floor: Floor) -> Field {
        let mut f = Field::fit(&self.height, at, yaw, RINK);
        (f.turn, f.corner, f.floor) = (Quat::from_rotation_y(yaw), CORNER, floor);
        f.at.y += OVER + 0.04;
        let reach = Vec2::splat(RINK.length() + MOWN + RUNS_OUT + 2.0);
        let (lo, hi) = (at - reach, at + reach);
        self.edit(lo, hi, |old, p| {
            let t = smooth(MOWN + 0.6, MOWN + RUNS_OUT + 1.0, f.past(p));
            (f.at.y - OVER) * (1.0 - t) + old * t
        });
        self.paint(lo, hi, |mask, clear, p| {
            let m = f.mown(p);
            *clear = clear.max(m);
            mask[3] *= 1.0 - m;
            mask[2] *= 1.0 - m;
        });
        f
    }

    /// Grades and mows the pitch.
    pub(crate) fn build_pitch(&mut self) {
        let f = Field::fit(&self.height, AT, YAW, HALF);
        let reach = Vec2::splat(HALF.length() + MOWN + RUNS_OUT + 2.0);
        let (lo, hi) = (AT - reach, AT + reach);
        self.edit(lo, hi, |old, p| {
            let bumps = 0.012 * ((p.x * 1.3).sin() * (p.y * 0.9).cos() + (p.x * 0.43 + p.y * 0.71).sin());
            let t = smooth(MOWN, MOWN + RUNS_OUT, f.past(p));
            (f.plane(p) + bumps) * (1.0 - t) + old * t
        });
        self.paint(lo, hi, |mask, clear, p| {
            // No bushes and no trees on it.
            let m = f.mown(p);
            *clear = clear.max(m);
            mask[3] *= 1.0 - m;
            // Bare where goalkeepers stand.
            let d = f.local(Vec3::new(p.x, f.plane(p), p.y));
            let worn = f.goals().iter().map(|g| 1.0 - smooth(0.5, 1.9, (d - g.at - g.out * 0.7).with_y(0.0).length())).fold(0.0, f32::max);
            mask[2] = mask[2] * (1.0 - m) + 0.34 * worn * m;
        });
        self.pitch = Some(f);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::play::world::{test_layout, IslandWorld};
    use foreplay_gameplay::WorldQuery;

    #[test]
    fn the_pitch_is_playable() {
        let lay = test_layout();
        let f = lay.pitch.expect("a pitch");
        let world = IslandWorld::new(lay);
        let slope = (f.turn * Vec3::Y).y.acos().to_degrees();
        println!("at {} slope {slope:.2} degrees", f.at);
        assert!(slope < 2.5);
        let mut worst = (0.0f32, Vec3::ZERO, 0.0, world.surface(f.at.x, f.at.z));
        for x in -13..=13 {
            for z in -21..=21 {
                let l = Vec3::new(x as f32 * 0.5, 0.0, z as f32 * 0.5);
                let w = f.at + f.turn * l;
                let h = world.height(w.x, w.z);
                let t = lay.h(w.x, w.z);
                worst = if (h - w.y).abs() > worst.0.abs() { (h - w.y, l, t - w.y, world.surface(w.x, w.z)) } else { worst };
                let goal = f.goals().iter().any(|g| g.local(l).z < 0.3);
                assert!(goal || !world.blocked(w, 0.2), "something stands at {l}");
                assert!((f.local(w) - l).length() < 1e-3);
            }
        }
        println!("worst {worst:?}");
        assert!(worst.0.abs() < 0.05);
        // Both rinks are level, over the ground, and their boards have one gate.
        assert_eq!(lay.rinks().count(), 2);
        for r in lay.rinks() {
            for x in -13..=13 {
                for z in -23..=23 {
                    let l = Vec3::new(x as f32 * 0.5, 0.0, z as f32 * 0.5);
                    let w = r.at + r.turn * l;
                    let goal = r.hockey_goals().iter().any(|g| g.local(l).z < 0.3 && g.local(l).z > -1.5);
                    if r.past(Vec2::new(w.x, w.z)) < -0.4 {
                        assert!((world.ground_below(w + Vec3::Y * 0.5) - r.at.y).abs() < 0.01 && lay.h(w.x, w.z) < r.at.y - 0.05, "{l}");
                        assert!(goal || !world.blocked(w, 0.2), "something stands on the ice at {l}");
                    }
                }
            }
            let open = (0..400).filter(|i| {
                let p = crate::rink::round(*i as f32 / 400.0, 0.04).0;
                let w = r.at + r.turn * Vec3::new(p.x, 0.0, p.y);
                !world.blocked(w, 0.3)
            });
            let open: Vec<_> = open.collect();
            assert!((3..14).contains(&open.len()), "open at {open:?}");
        }
        // They stay off the skate park.
        let park = lay.skatepark.as_ref().unwrap();
        for i in 0..64 {
            let d = Vec2::from_angle(i as f32 * 0.0982) * (HALF.length() + MOWN + RUNS_OUT);
            assert!(lay.rinks().chain([&f]).all(|r| park.lip(r.at.x + d.x, r.at.z + d.y).is_none()));
        }
    }
}
