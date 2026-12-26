//! Guts that move: they lie in the closed belly, slide out where its wall is
//! taken away, and follow what pulls at them.

use super::gut::{self, Around, Rest, Rope, STEPS, Tie};
use super::shapes::Table;
use super::{Cut, Layer};
use crate::organs::Tissue;
use crate::plan::{Plan, bone};
use bevy_math::{Vec3, vec3};
use std::collections::HashSet;
use std::sync::Arc;

/// A place of a gut that something holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hold {
    rope: usize,
    point: usize,
}

/// The guts of a hoofed animal in their belly. All places are at rest, in metres.
#[derive(Clone, Debug)]
pub struct Guts {
    ropes: Vec<Rope>,
    was: Vec<Vec3>,
    rest: Rest,
    ties: Vec<Tie>,
    ends: Vec<Vec3>,
    /// Organs that keep their place.
    balls: Arc<[(Vec3, f32)]>,
    /// Room in the closed belly, and round the animal.
    closed: Arc<Table>,
    down: Vec3,
    /// The animal's size, for all here is worked out at size one.
    size: f32,
    /// Seconds not yet worked out.
    left: f32,
    seed: u64,
}

impl Plan {
    /// The guts as they lie in the whole animal, `down` as it is seen from its loin at rest.
    /// `None` for an animal that has none of these.
    pub fn guts(&self, down: Vec3) -> Option<Guts> {
        let size = self.skin.size;
        let mut drawn = self.clone();
        drawn.scale(1.0 / size);
        drawn.skin.size = 1.0;
        let plan = &drawn;
        let hollow = plan.hollow();
        let last_rib = hollow.z(hollow.count()[0]);
        let cut = Cut { plan, last_rib, bones: Vec::new(), scraps: 0.0, age: 0.0, hollow, holes: Vec::new(), muscles: Vec::new(), mm: plan.hip / 1.24 * 1e-3 };
        if !(plan.equine() || cut.cud()) {
            return None;
        }
        let mut taken: HashSet<[i32; 3]> = HashSet::new();
        let mut balls = Vec::new();
        let innards = plan.innards(0.009);
        for o in innards.organs.iter().filter(|o| o.litres > 0.05 && !matches!(o.tissue, Tissue::Gut | Tissue::Colon | Tissue::Brain | Tissue::Tongue)) {
            for &i in &innards.body.indices[o.indices.clone()] {
                let v = &innards.body.vertices[i as usize];
                if taken.insert((v.pos / 0.018).floor().as_ivec3().to_array()) {
                    balls.push((v.pos - v.normal * 0.016, 0.016));
                }
            }
        }
        let ribs = cut.hollow.count();
        let (z0, z1) = (cut.hollow.z(ribs[0] + ribs[1] + 6.0), cut.hollow.z(3.0));
        let wide = 1.1 * plan.hip;
        let all = (vec3(-wide, -0.1, z0), vec3(wide, 1.35 * plan.hip, z1));
        // While they settle there is no outside.
        let inside = Table::new(all, 0.014, |p| cut.closed(p));
        let closed = Table::new(all, 0.014, |p| {
            let out = plan.outside(p);
            if out > 0.0 { out } else { cut.closed(p) }
        });
        let mut ropes = cut.ropes();
        let ties = super::tied(&ropes);
        let ends = ties.iter().map(|&((k, t), _)| ropes[k].at[((ropes[k].at.len() - 1) as f32 * t) as usize]).collect();
        {
            let round = Around { wall: &|p| inside.at(p), above: &|_| 1.0, down, balls: &balls };
            gut::settle(&mut ropes, &round, &ties, 700);
        }
        let was: Vec<Vec3> = ropes.iter().flat_map(|r| r.at.clone()).collect();
        let rest = Rest::new(&was, |p| closed.at(p));
        Some(Guts { was, rest, ropes, ties, ends, balls: balls.into(), closed: Arc::new(closed), down, size, left: 0.0, seed: plan.seed + 110 })
    }
}

impl Guts {
    /// The place of a gut nearest to `p`, no farther than `reach` from it.
    pub fn grip(&self, p: Vec3, reach: f32) -> Option<Hold> {
        let p = p / self.size;
        let all = self.ropes.iter().enumerate().flat_map(|(rope, r)| (0..r.at.len()).map(move |point| (Hold { rope, point }, (r.at[point].distance(p) - r.r[point]).max(0.0))));
        all.min_by(|a, b| a.1.total_cmp(&b.1)).filter(|h| h.1 < reach / self.size).map(|h| h.0)
    }

    pub fn at(&self, hold: Hold) -> Vec3 {
        self.ropes[hold.rope].at[hold.point] * self.size
    }

    /// What it is, and half its thickness there, in metres.
    pub fn what(&self, hold: Hold) -> (&'static str, f32) {
        let r = &self.ropes[hold.rope];
        (r.build.name, r.r[hold.point] * self.size)
    }

    /// How much longer than it is a gut is drawn beside this place: 1 is not at all.
    pub fn drawn(&self, hold: Hold) -> f32 {
        let r = &self.ropes[hold.rope];
        let i = hold.point;
        [i.checked_sub(1), Some(i + 1)].into_iter().flatten().filter_map(|j| Some(r.at.get(j)?.distance(r.at[i]) / r.step)).fold(1.0, f32::max)
    }

    /// Every point of every gut.
    pub fn points(&self) -> impl Iterator<Item = Vec3> + '_ {
        self.ropes.iter().flat_map(|r| r.at.iter().map(|p| *p * self.size))
    }

    /// `seconds` go by. `gone` says how many metres a place lies inside the hole in skin and
    /// wall, below 0 beside it; `above` how far it is over the ground; and every hold goes to
    /// its place.
    pub fn step(&mut self, seconds: f32, held: &[(Hold, Vec3)], gone: &(dyn Fn(Vec3) -> f32 + Sync), above: &(dyn Fn(Vec3) -> f32 + Sync)) {
        let k = self.size;
        self.left += seconds * STEPS;
        let steps = self.left as usize;
        self.left -= steps as f32;
        let from: Vec<Vec3> = held.iter().map(|(h, _)| self.ropes[h.rope].at[h.point]).collect();
        // Half full and soft, a gut squeezes through a hole half as wide as itself.
        let wall = |p: Vec3| self.closed.at(p).max(2.0 * gone(p * k) / k);
        let over = |p: Vec3| above(p * k) / k;
        let round = Around { wall: &wall, above: &over, down: self.down, balls: &self.balls };
        if steps > 0 {
            let held: Vec<_> = held.iter().zip(&from).map(|(&(h, to), &was)| (h.rope, h.point, [was, to / k])).collect();
            gut::fall(&mut self.ropes, &mut self.was, &round, &self.ties, &self.ends, &held, steps, Some(&mut self.rest));
        }
    }

    /// How they look now, with their sheets. `cell` is the size of the smallest detail.
    pub fn layers(&self, cell: f32, gone: &(dyn Fn(Vec3) -> f32 + Sync), above: &(dyn Fn(Vec3) -> f32 + Sync)) -> Vec<Layer> {
        let k = self.size;
        let wall = |p: Vec3| self.closed.at(p).max(gone(p * k) / k);
        let over = |p: Vec3| above(p * k) / k;
        let round = Around { wall: &wall, above: &over, down: self.down, balls: &self.balls };
        let mut ropes = self.ropes.clone();
        ropes.iter_mut().for_each(Rope::soften);
        let mut all = gut::skins(&ropes, &round, 1.1 * cell / k, self.seed);
        for r in ropes.iter().filter(|r| ["small intestine", "small colon"].contains(&r.build.name)) {
            all.push(gut::veil(r, &round, self.seed + 10));
        }
        all.iter_mut().for_each(|l| l.scale(k));
        for p in all.iter_mut().flat_map(|l| &mut l.points) {
            p.bones = [bone::LOIN as u8, 0, 0, 0];
        }
        all
    }
}
