//! Small dents: what a boot, a bat, a cart or a parking bump leaves in a panel. Such marks are
//! finer than the nodes a crash folds, so they lie in the sheet itself and go along when it bends.

use super::{Frame, Part, Wreck, crack, stout};
use crate::kit::Finish;
use bevy_math::Vec3;

/// A panel springs back from less than this (J).
const SPRINGS: f32 = 2.0;
/// Joules per square metre of depth: a dome pressed into a sheet stretches it by about its depth,
/// π · yield (200 MPa) · thickness (0.75 mm).
const STRETCH: f32 = 4.7e5;
/// The bones behind a panel stop it here (m).
const DEEPEST: f32 = 0.06;
const MOST: usize = 48;
/// Side windows are hard glass: this goes through them (J).
const THROUGH: f32 = 45.0;

/// A dent in one body of the car.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dent {
    /// Where, and which way it was pushed in, on the car as drawn.
    pub at: Vec3,
    pub into: Vec3,
    pub deep: f32,
    pub wide: f32,
    body: u32,
}

/// What a blow found and what it did.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Struck {
    /// Where it landed, and the way out of the panel there; as [`Wreck::at`] has it.
    pub at: Vec3,
    pub out: Vec3,
    pub part: usize,
    /// How deep the new dent is (m); none in glass, rubber and what springs back.
    pub deep: f32,
    /// A pane has shattered.
    pub through: bool,
}

/// How much of a blow a finish keeps: plastic and rubber spring back.
fn keeps(f: Finish) -> f32 {
    match f {
        Finish::Moulded | Finish::Cladding | Finish::Under => 0.25,
        Finish::Tyre | Finish::Rubber | Finish::Black => 0.0,
        Finish::Glass | Finish::Pane | Finish::Smoked | Finish::LampGlass | Finish::Fluted | Finish::RedLens | Finish::AmberLens | Finish::BlueLens => 0.0,
        _ => 1.0,
    }
}

/// How deep a blow dents a panel (m).
#[must_use]
pub fn depth(joules: f32, stout: f32) -> f32 {
    ((joules - SPRINGS).max(0.0) / (STRETCH * stout)).sqrt().min(DEEPEST)
}

impl Dent {
    /// How far a point of the car as drawn has been pushed in.
    fn press(&self, q: Vec3) -> f32 {
        let d = q - self.at;
        let along = d.dot(self.into);
        let flat = d - self.into * along;
        if along.abs() > 0.15 || flat.length_squared() > 1.7 * self.wide * self.wide {
            return 0.0;
        }
        // no dent is round: it runs further one way than another
        let s = self.at * 37.0;
        let long = Vec3::new(s.x.sin(), s.y.cos(), s.z.sin()).reject_from(self.into).normalize_or_zero();
        let r2 = (flat.length_squared() - 0.4 * flat.dot(long).powi(2)) / (self.wide * self.wide);
        let hollow = (1.0 - r2).max(0.0);
        self.deep * hollow * hollow * (1.0 + 0.12 * (flat.dot(long) * 60.0 + s.x).sin())
    }
}

impl Wreck {
    /// The small dents there are.
    #[must_use]
    pub fn dents(&self) -> &[Dent] {
        &self.dents
    }

    /// A point of a part as drawn, with the small dents pressed in.
    pub(super) fn pressed(&self, body: u32, q: Vec3) -> Vec3 {
        self.dents.iter().filter(|d| d.body == body).fold(q, |x, d| x + d.into * d.press(q))
    }

    /// Something `wide` metres across comes from a place along `dir` and gives up this many joules
    /// to the first part it meets within `reach`. Places are as [`Wreck::at`] has them.
    pub fn blow(&mut self, from: Vec3, dir: Vec3, reach: f32, wide: f32, joules: f32) -> Option<Struck> {
        let p = self.pattern.clone();
        let dir = dir.try_normalize()?;
        let off = |x: Vec3| {
            let along = (x - from).dot(dir);
            (along, (x - from - dir * along).length_squared())
        };
        // parts with a node near its way, then the points of those
        let near: Vec<bool> = p.bodies.iter().map(|b| (b.from..b.to).any(|i| {
            let (along, across) = off(self.at[i as usize]);
            (-0.5..reach + 0.5).contains(&along) && across < 0.36
        })).collect();
        let field = self.field();
        let hit = |k: usize, part: &Part| {
            let (x, n) = self.bent(&field, part);
            x.into_iter().zip(n).enumerate().filter_map(|(i, (x, n))| {
                let (along, across) = off(x);
                ((0.0..reach).contains(&along) && across < wide * wide).then_some((along + across.sqrt() * 0.5, x, n, k, part.points.start as usize + i))
            }).min_by(|a, b| a.0.total_cmp(&b.0))
        };
        let (_, at, n, part, i) = (0..p.parts.len()).filter(|k| near[p.parts[*k].body as usize] && self.drawn(*k)).filter_map(|k| hit(k, &p.parts[k])).min_by(|a, b| a.0.total_cmp(&b.0))?;
        let facing = n.dot(dir);
        let out = if facing > 0.0 { -n } else { n };
        // a glancing blow slides off
        let joules = joules * (facing * facing).max(0.15);
        let part_of = &p.parts[part];
        let body = part_of.body;
        let mut struck = Struck { at, out, part, deep: 0.0, through: false };
        if crack::laminated(&part_of.name) {
            if joules > 12.0 {
                self.crack(p.skin.points[i], 0.08 + 0.03 * joules * wide);
            }
            return Some(struck);
        }
        if p.bodies[body as usize].frame == Frame::Glass {
            struck.through = joules > THROUGH;
            self.gone[body as usize] |= struck.through;
            return Some(struck);
        }
        let deep = depth(joules * keeps(part_of.finish), stout(p.name));
        if deep > 0.0 {
            let plain = p.plain()[i];
            let into = if facing > 0.0 { plain } else { -plain };
            let wide = wide + 4.0 * deep;
            struck.deep = deep;
            let at = p.skin.points[i];
            if let Some(d) = self.dents.iter_mut().find(|d| d.body == body && d.at.distance(at) < 0.4 * d.wide) {
                // the work done on one place adds up
                d.deep = d.deep.hypot(deep).min(DEEPEST);
                d.wide = d.wide.max(wide);
            } else {
                if self.dents.len() >= MOST
                    && let Some(k) = (0..self.dents.len()).min_by(|a, b| self.dents[*a].deep.total_cmp(&self.dents[*b].deep))
                {
                    self.dents.swap_remove(k);
                }
                self.dents.push(Dent { at, into, deep, wide, body });
            }
        }
        Some(struck)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_kick_dents_by_a_centimetre_or_two_and_a_push_by_nothing() {
        assert_eq!(depth(1.5, 1.0), 0.0);
        let kick = depth(110.0, 1.0);
        assert!((0.010..0.022).contains(&kick), "{kick}");
        assert!(depth(110.0, 1.9) < 0.8 * kick);
        assert!(depth(1e6, 1.0) <= DEEPEST);
    }
}
