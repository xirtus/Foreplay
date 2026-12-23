// SPDX-License-Identifier: MPL-2.0
//! Parts and the joints that hold them together: the building as it is really put together.

use crate::assembly::Material;
use crate::model::{Id, mix};
use bevy_math::{Quat, Vec3};
use std::collections::HashMap;

/// What a part does in the building.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PartKind {
    #[default]
    Foundation,
    Stud,
    Plate,
    Header,
    Joist,
    Deck,
    Slab,
    Column,
    Beam,
    CoreWall,
    Sheathing,
    Wrap,
    Siding,
    Masonry,
    Drywall,
    Insulation,
    Wire,
    Pipe,
    Duct,
    Hanger,
    Ceiling,
    FloorFinish,
    Rafter,
    RoofSheet,
    Trim,
    DoorLeaf,
    WindowFrame,
    Glass,
    Mullion,
    Stair,
    Item,
    /// One brick, slate or moulding of the outside: carries nothing, held by what is behind it.
    Facing,
}

impl PartKind {
    /// Carries load from floor to floor.
    #[must_use]
    pub fn is_structure(self) -> bool {
        matches!(
            self,
            Self::Foundation
                | Self::Stud
                | Self::Plate
                | Self::Header
                | Self::Joist
                | Self::Deck
                | Self::Slab
                | Self::Column
                | Self::Beam
                | Self::CoreWall
                | Self::Rafter
        )
    }
}

/// How a part looks. It always collides as its box.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Shape {
    #[default]
    Box,
    /// Box with soft corners: cushions, mattresses, basins.
    Cushion,
    /// Upright cylinder.
    Cylinder,
    Ball,
    /// Leaves around a stem.
    Foliage,
    /// Steel I section, long axis X, web upright in Z.
    IBeam,
}

/// The board, sheet or block a part was cut from, so its inside does not change when it breaks.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Board {
    /// Full size in the part's own axes, metres.
    pub size: Vec3,
    /// Centre of the part seen from the centre of the board.
    pub offset: Vec3,
    pub seed: u32,
}

/// Where a part belongs in the plan: what a click on it selects.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Owner {
    pub storey: u16,
    pub room: Id,
    pub wall: Id,
    pub item: Id,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Part {
    pub kind: PartKind,
    pub shape: Shape,
    /// A shape of its own instead of `shape`: 1 is the first one given to
    /// `render::Painter::set_shapes`, 0 is none. Everything but the picture still sees the box.
    pub own: u32,
    pub material: Material,
    pub center: Vec3,
    pub rotation: Quat,
    pub half: Vec3,
    /// Share of the box that is solid, for parts with a shape of their own; 0 goes by the kind.
    pub fill: f32,
    pub board: Board,
    /// Linear RGB of paint or dye; negative red leaves the bare material.
    pub paint: [f32; 3],
    pub owner: Owner,
}

/// No paint: the material shows.
pub const BARE: [f32; 3] = [-1.0, 0.0, 0.0];

impl Part {
    #[must_use]
    pub fn volume(&self) -> f32 {
        8.0 * self.half.x * self.half.y * self.half.z
    }

    #[must_use]
    pub fn mass(&self) -> f32 {
        if self.fill > 0.0 {
            return (self.volume() * self.material.properties().density * self.fill).max(0.02);
        }
        // furniture boxes are mostly air
        let fill = if self.kind == PartKind::Item { 0.55 } else { 1.0 };
        let hollow = match (self.kind, self.shape) {
            (_, Shape::IBeam) => 0.10,
            (PartKind::Column, _) if self.material == Material::Steel => 0.16,
            (PartKind::Stud | PartKind::Plate, _) if self.material == Material::MetalStud => 0.02,
            (PartKind::Mullion | PartKind::WindowFrame, _) => 0.12,
            _ => 1.0,
        };
        (self.volume() * self.material.properties().density * fill * hollow).max(0.02)
    }

    /// Solid share of the box's cross section, for strength.
    #[must_use]
    pub fn solidity(&self) -> f32 {
        if self.fill > 0.0 {
            return self.fill;
        }
        match (self.kind, self.shape) {
            (_, Shape::IBeam) => 0.10,
            (PartKind::Column, _) if self.material == Material::Steel => 0.16,
            (PartKind::Stud | PartKind::Plate, _) if self.material == Material::MetalStud => 0.02,
            (PartKind::Mullion | PartKind::WindowFrame, _) => 0.12,
            (PartKind::Item, _) => 0.3,
            _ => 1.0,
        }
    }

    /// How this piece of the outside, part `i`, is fixed to part `b` at a place.
    pub(crate) fn fixing(&self, i: u32, b: u32, at: Vec3) -> Joint {
        let mut h = self.half.to_array();
        h.sort_by(f32::total_cmp);
        let area = 4.0 * h[1] * h[2];
        // some beds of mortar are good, some have been dust for years
        let luck = (mix(u64::from(self.board.seed) ^ u64::from(i)) >> 40) as f32 / (1u64 << 24) as f32;
        let luck = 0.12 + 1.3 * luck * luck;
        let (kind, tension, shear) = match self.material {
            Material::Glass => (JointKind::Gasket, 700.0, 900.0),
            Material::Timber | Material::Oak | Material::Steel => (JointKind::Screw, 2.5e3 * luck, 3.5e3 * luck),
            _ => (JointKind::Mortar, (0.25e6 * area).min(9.0e3) * luck, (0.4e6 * area).min(14.0e3) * luck),
        };
        let weight = self.mass() * 9.81;
        let (tension, shear) = (tension.max(2.5 * weight), shear.max(3.0 * weight));
        Joint {
            a: i,
            b,
            kind,
            at,
            normal: (at - self.center).normalize_or(Vec3::NEG_Z),
            patch: [h[2], h[1]],
            tension,
            shear,
            compression: 1.0e6,
            moment: tension * h[1],
        }
    }

    /// Half size of the world-aligned box around the part.
    #[must_use]
    pub fn reach(&self) -> Vec3 {
        let r = |v: Vec3| (self.rotation * v).abs();
        r(Vec3::X * self.half.x) + r(Vec3::Y * self.half.y) + r(Vec3::Z * self.half.z)
    }
}

/// What holds two parts together.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum JointKind {
    /// The same board, not cut: wood fibre, gypsum, glass, concrete.
    #[default]
    Grain,
    Nail,
    Screw,
    Staple,
    /// Steel straps and anchor bolts between storeys and to the foundation.
    Strap,
    Mortar,
    Rebar,
    Bolt,
    Gasket,
    Hinge,
    Glue,
    /// Only stands there: friction.
    Rest,
}

/// Index for "fixed to the ground".
pub const GROUND: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Joint {
    pub a: u32,
    /// Part index or [`GROUND`].
    pub b: u32,
    pub kind: JointKind,
    pub at: Vec3,
    /// Unit vector from `a` to `b` across the contact.
    pub normal: Vec3,
    /// Half size of the contact patch.
    pub patch: [f32; 2],
    /// Newtons.
    pub tension: f32,
    pub shear: f32,
    pub compression: f32,
    /// Newton metres.
    pub moment: f32,
}

/// Every part and joint of a building.
#[derive(Clone, Debug, Default)]
pub struct Frame {
    pub parts: Vec<Part>,
    pub joints: Vec<Joint>,
}

impl Frame {
    #[must_use]
    pub fn mass(&self) -> f64 {
        self.parts.iter().map(|p| f64::from(p.mass())).sum()
    }

    /// Fixes pieces of the outside, each to the nearest part behind it within `reach`. What is
    /// too far from the structure is fixed to the pieces that are fixed already, and what is
    /// near nothing stands on the ground. Call after [`Self::join`]. Gives the number of the
    /// first piece.
    pub fn face(&mut self, pieces: &[Part], reach: f32) -> usize {
        const CELL: f32 = 0.5;
        type Grid = HashMap<bevy_math::IVec3, Vec<u32>>;
        let first = self.parts.len();
        let key = |v: Vec3| (v / CELL).floor().as_ivec3();
        let enter = |grid: &mut Grid, i: usize, p: &Part| {
            let r = p.reach() + Vec3::splat(reach);
            let (lo, hi) = (key(p.center - r), key(p.center + r));
            for x in lo.x..=hi.x {
                for y in lo.y..=hi.y {
                    for z in lo.z..=hi.z {
                        grid.entry(bevy_math::IVec3::new(x, y, z)).or_default().push(i as u32);
                    }
                }
            }
        };
        let mut grid = Grid::new();
        for (i, p) in self.parts.iter().enumerate() {
            if p.kind.is_structure() || matches!(p.kind, PartKind::Masonry | PartKind::Sheathing | PartKind::RoofSheet) {
                enter(&mut grid, i, p);
            }
        }
        let mut held: Vec<Option<(u32, Vec3)>> = vec![None; pieces.len()];
        let mut open: Vec<usize> = (0..pieces.len()).collect();
        while !open.is_empty() && !grid.is_empty() {
            let mut next = Grid::new();
            open.retain(|&k| {
                let p = &pieces[k];
                let near = grid.get(&key(p.center)).into_iter().flatten().map(|&h| {
                    let q = self.parts.get(h as usize).unwrap_or_else(|| &pieces[h as usize - first]);
                    let local = q.rotation.inverse() * (p.center - q.center);
                    let at = q.center + q.rotation * local.clamp(-q.half, q.half);
                    (h, at, at.distance(p.center))
                });
                let near = near.filter(|n| n.2 < reach + p.half.min_element()).min_by(|a, b| a.2.total_cmp(&b.2));
                let Some((h, at, _)) = near else { return true };
                held[k] = Some((h, at));
                enter(&mut next, first + k, p);
                false
            });
            grid = next;
        }
        // a gap wider than `reach` is no reason to hang in the air: such a piece is fixed to the
        // nearest thing, however far
        for k in open {
            let p = &pieces[k];
            if p.center.z - p.reach().z < 0.5 {
                continue;
            }
            let firm = |h: usize| if h < first { self.parts[h].kind.is_structure() || matches!(self.parts[h].kind, PartKind::Masonry | PartKind::Sheathing | PartKind::RoofSheet) } else { held[h - first].is_some_and(|x| (x.0 as usize) < first) };
            held[k] = (0..first + pieces.len())
                .filter(|&h| h != first + k && firm(h))
                .map(|h| {
                    let q = self.parts.get(h).unwrap_or_else(|| &pieces[h - first]);
                    let local = q.rotation.inverse() * (p.center - q.center);
                    (h as u32, q.center + q.rotation * local.clamp(-q.half, q.half))
                })
                .min_by(|a, b| a.1.distance(p.center).total_cmp(&b.1.distance(p.center)));
        }
        let bonds = self.joints.len();
        for (p, held) in pieces.iter().zip(held) {
            let i = self.parts.len() as u32;
            let (b, at) = held.unwrap_or((GROUND, p.center - Vec3::Z * p.reach().z));
            self.joints.push(p.fixing(i, b, at));
            self.parts.push(*p);
        }
        // a brick belongs to the wall that it hangs on
        for i in first..self.parts.len() {
            let mut at = i;
            while at >= first && self.parts[at].owner == Owner::default() && self.joints[at - first + bonds].b != GROUND {
                at = self.joints[at - first + bonds].b as usize;
            }
            self.parts[i].owner = self.parts[at].owner;
        }
        first
    }

    /// Drops parts that hang on nothing (a beam end inside a shaft) and joins without them.
    /// Items may stand free.
    pub fn prune(&mut self) {
        let keep = self.supported();
        if keep.iter().zip(&self.parts).all(|(k, p)| *k || p.kind == PartKind::Item) {
            return;
        }
        let mut new = vec![GROUND; self.parts.len()];
        let mut n = 0;
        for i in 0..self.parts.len() {
            if keep[i] || self.parts[i].kind == PartKind::Item {
                new[i] = n;
                self.parts[n as usize] = self.parts[i];
                n += 1;
            }
        }
        self.parts.truncate(n as usize);
        self.joints.retain(|j| new[j.a as usize] != GROUND && (j.b == GROUND || new[j.b as usize] != GROUND));
        for j in &mut self.joints {
            j.a = new[j.a as usize];
            if j.b != GROUND {
                j.b = new[j.b as usize];
            }
        }
    }

    /// Which parts are joined to the ground, directly or through others.
    #[must_use]
    pub fn supported(&self) -> Vec<bool> {
        let mut next: Vec<Vec<u32>> = vec![Vec::new(); self.parts.len()];
        let mut seen = vec![false; self.parts.len()];
        let mut stack = Vec::new();
        for j in &self.joints {
            if j.b == GROUND {
                stack.push(j.a);
            } else {
                next[j.a as usize].push(j.b);
                next[j.b as usize].push(j.a);
            }
        }
        while let Some(i) = stack.pop() {
            if !std::mem::replace(&mut seen[i as usize], true) {
                stack.extend(&next[i as usize]);
            }
        }
        seen
    }

    /// Finds everything that touches and joins it the way builders would. `ground` parts whose
    /// underside is at or below this height are anchored.
    pub fn join(&mut self, ground: f32) {
        self.joints.clear();
        const CELL: f32 = 1.0;
        let key = |v: Vec3| [(v.x / CELL).floor() as i32, (v.y / CELL).floor() as i32, (v.z / CELL).floor() as i32];
        let mut grid: HashMap<[i32; 3], Vec<u32>> = HashMap::new();
        let reach: Vec<Vec3> = self.parts.iter().map(|p| p.reach() + Vec3::splat(HANG / 2.0)).collect();
        for (i, p) in self.parts.iter().enumerate() {
            let (lo, hi) = (key(p.center - reach[i]), key(p.center + reach[i]));
            for x in lo[0]..=hi[0] {
                for y in lo[1]..=hi[1] {
                    for z in lo[2]..=hi[2] {
                        grid.entry([x, y, z]).or_default().push(i as u32);
                    }
                }
            }
        }
        let mut pairs: Vec<(u32, u32)> = Vec::new();
        for list in grid.values() {
            for (k, &a) in list.iter().enumerate() {
                for &b in &list[k + 1..] {
                    let d = (self.parts[a as usize].center - self.parts[b as usize].center).abs();
                    let r = reach[a as usize] + reach[b as usize];
                    if d.x < r.x && d.y < r.y && d.z < r.z {
                        pairs.push((a.min(b), a.max(b)));
                    }
                }
            }
        }
        pairs.sort_unstable();
        pairs.dedup();
        for (a, b) in pairs {
            if let Some(j) = touch(&self.parts, a, b) {
                self.joints.push(j);
            }
        }
        for (i, p) in self.parts.iter().enumerate() {
            let foot = p.center.z - reach[i].z + HANG / 2.0;
            if foot <= ground + 0.004 && matches!(p.kind, PartKind::Foundation | PartKind::Slab | PartKind::Column) {
                let area = 4.0 * p.half.x * p.half.y;
                self.joints.push(Joint {
                    a: i as u32,
                    b: GROUND,
                    kind: JointKind::Strap,
                    at: Vec3::new(p.center.x, p.center.y, foot),
                    normal: Vec3::NEG_Z,
                    patch: [p.half.x, p.half.y],
                    tension: area * 2.0e6,
                    shear: area * 3.0e6,
                    compression: f32::INFINITY,
                    moment: area * 2.0e6 * p.half.x.max(p.half.y),
                });
            }
        }
    }
}

/// Parts closer than this touch.
const TOUCH: f32 = 0.004;
const HANG: f32 = 0.03;

/// The contact between two boxes, if they touch.
fn touch(parts: &[Part], ia: u32, ib: u32) -> Option<Joint> {
    let (a, b) = (&parts[ia as usize], &parts[ib as usize]);
    let ax = |p: &Part| [p.rotation * Vec3::X, p.rotation * Vec3::Y, p.rotation * Vec3::Z];
    let (aa, ba) = (ax(a), ax(b));
    let d = b.center - a.center;
    let radius = |axes: &[Vec3; 3], h: Vec3, n: Vec3| {
        h.x * axes[0].dot(n).abs() + h.y * axes[1].dot(n).abs() + h.z * axes[2].dot(n).abs()
    };
    // things hang on walls with a little air behind them
    let hung = (a.kind == PartKind::Item) != (b.kind == PartKind::Item);
    // the face direction in which they overlap least
    let mut best = (f32::MIN, Vec3::Z);
    for n in aa.iter().chain(&ba) {
        let gap = d.dot(*n).abs() - radius(&aa, a.half, *n) - radius(&ba, b.half, *n);
        if gap > if hung && n.z.abs() < 0.5 { HANG } else { TOUCH } {
            return None;
        }
        if gap > best.0 + 1e-4 {
            best = (gap, if d.dot(*n) < 0.0 { -*n } else { *n });
        }
    }
    let n = best.1;
    // patch: overlap along the two axes of the smaller part most across n
    let (frame, other) = if a.volume() < b.volume() { (aa, true) } else { (ba, false) };
    let _ = other;
    let mut t: Vec<Vec3> = frame.to_vec();
    t.sort_by(|p, q| p.dot(n).abs().total_cmp(&q.dot(n).abs()));
    let mut patch = [0.0f32; 2];
    let mut at = a.center + n * radius(&aa, a.half, n);
    at -= n * (best.0.min(0.0) * -0.5);
    let base = at;
    for k in 0..2 {
        let u = t[k];
        let (ra, rb) = (radius(&aa, a.half, u), radius(&ba, b.half, u));
        let (ca, cb) = (a.center.dot(u), b.center.dot(u));
        let (lo, hi) = ((ca - ra).max(cb - rb), (ca + ra).min(cb + rb));
        if hi - lo < 0.002 {
            return None;
        }
        patch[k] = (hi - lo) / 2.0;
        at += u * ((hi + lo) / 2.0 - base.dot(u));
    }
    Some(strength(parts, ia, ib, at, n, patch))
}

/// Fastener schedules and material strengths for a contact.
pub(crate) fn strength(parts: &[Part], ia: u32, ib: u32, at: Vec3, n: Vec3, patch: [f32; 2]) -> Joint {
    use JointKind as J;
    use PartKind as K;
    let (a, b) = (&parts[ia as usize], &parts[ib as usize]);
    let area = 4.0 * patch[0] * patch[1];
    let long = 2.0 * patch[0].max(patch[1]);
    let (pa, pb) = (a.material.properties(), b.material.properties());
    let crush = pa.compression.min(pb.compression) * area * a.solidity().min(b.solidity()).max(0.02);
    let same_board = a.board.seed == b.board.seed && a.board.size == b.board.size && a.kind == b.kind;
    // fasteners along the contact, at least one
    let each = |spacing: f32| (long / spacing).round().max(1.0);
    let pair = |k: K| a.kind == k || b.kind == k;
    let either = |m: Material| a.material == m || b.material == m;
    let (kind, tension, shear) = if same_board {
        // fibre: strong along the board, weaker the other way
        let (t, s) = if pa.brittle { (1.0, 0.8) } else { (0.8, 0.5) };
        // laid floors are many small boards or tiles that only click or grout together
        let laid = if a.kind == K::FloorFinish { 0.06 } else { 1.0 };
        let f = pa.tension * area * a.solidity() * laid;
        (J::Grain, f * t, f * s)
    } else if a.kind == K::Item && b.kind == K::Item && a.owner.item == b.owner.item {
        let f = (area * 1.0e6).clamp(250.0, 4000.0);
        (J::Screw, f, f)
    } else if pair(K::Item) {
        let light = if a.kind == K::Item { a } else { b };
        let hung = n.z.abs() < 0.5 || (if a.kind == K::Item { n.z } else { -n.z }) > 0.5;
        // hung on the wall or from the ceiling: screws; otherwise it only stands there
        if hung && light.owner.item != Id::NONE && (a.kind != K::Item || b.kind != K::Item) {
            (J::Screw, 250.0 * each(0.4), 350.0 * each(0.4))
        } else {
            let w = light.mass() * 9.81;
            (J::Rest, 0.1 * w + 1.0, 0.6 * w + 2.0)
        }
    } else if pair(K::Insulation) || pair(K::Wire) || pair(K::Pipe) || pair(K::Duct) {
        let f = if pair(K::Insulation) { 25.0 } else if pair(K::Wire) { 180.0 } else { 900.0 };
        (J::Staple, f, f)
    } else if pair(K::Glass) {
        (J::Gasket, 2200.0 * long, 2800.0 * long)
    } else if pair(K::DoorLeaf) {
        (J::Hinge, 900.0, 1500.0)
    } else if pair(K::Hanger) {
        (J::Screw, 1200.0, 900.0)
    } else if pair(K::Ceiling) && !either(Material::Drywall) {
        (J::Rest, 12.0, 40.0)
    } else if pair(K::Drywall) || pair(K::Ceiling) {
        // tape at seams, screws at 300 mm into the frame
        if a.kind == b.kind {
            (J::Glue, 1500.0 * long, 1500.0 * long)
        } else {
            (J::Screw, 330.0 * each(0.3), 480.0 * each(0.3))
        }
    } else if pair(K::FloorFinish) {
        (J::Glue, 2.0e4 * area + 20.0, 4.0e4 * area + 40.0)
    } else if pair(K::RoofSheet) || pair(K::Sheathing) || pair(K::Siding) || pair(K::Wrap) || pair(K::Deck) {
        // the layers of a roof are all sheets, nailed through each other into the deck
        if a.kind == b.kind && !pair(K::Deck) && (a.kind != K::RoofSheet || a.material == b.material) {
            (J::Rest, 60.0 * long, 200.0 * long)
        } else {
            // 8d nails at 150 to 200 mm; decks are glued too
            let per = each(0.18);
            let glue = if pair(K::Deck) { 1.6 } else { 1.0 };
            (J::Nail, 480.0 * per * glue, 1300.0 * per * glue)
        }
    } else if either(Material::Concrete) && either(Material::Steel) {
        (J::Bolt, 90.0e3 * each(0.5), 160.0e3 * each(0.5))
    } else if a.material == Material::Steel && b.material == Material::Steel {
        let f = (area * 250.0e6 * 0.25).clamp(250.0e3, 2.4e6);
        (J::Bolt, f, f * 0.8)
    } else if pair(K::Masonry) {
        (J::Mortar, 0.35e6 * area, 0.8e6 * area)
    } else if a.material == Material::Concrete && b.material == Material::Concrete {
        // one percent steel through every cast joint
        (J::Rebar, area * 5.0e6, area * 3.5e6)
    } else if either(Material::Concrete) {
        // sill bolts and shot-fired pins
        let timber = either(Material::Timber);
        (J::Strap, if timber { 9.0e3 } else { 2.2e3 } * each(1.2), if timber { 12.0e3 } else { 3.0e3 } * each(1.2))
    } else if pair(K::Rafter) && (pair(K::Plate) || pair(K::Joist)) {
        (J::Strap, 3.2e3, 3.2e3)
    } else if pair(K::Mullion) || pair(K::WindowFrame) {
        (J::Screw, 4.0e3 * each(0.6), 4.0e3 * each(0.6))
    } else if pair(K::Stair) {
        (J::Screw, 2.5e3, 5.0e3)
    } else if pair(K::Trim) {
        (J::Nail, 200.0 * each(0.4), 300.0 * each(0.4))
    } else if either(Material::MetalStud) {
        (J::Screw, 900.0, 1100.0)
    } else {
        // framing: a few 16d nails at every crossing, more along laps
        let per = each(0.4) * 3.0;
        (J::Nail, 550.0 * per, 1450.0 * per)
    };
    let vary = |salt: u64| {
        let r = mix(u64::from(a.board.seed) ^ (u64::from(b.board.seed) << 32) ^ (u64::from(ia) << 20) ^ u64::from(ib) ^ salt);
        0.85 + 0.3 * (r >> 40) as f32 / (1u64 << 24) as f32
    };
    let lever = patch[0].max(patch[1]).max(0.01);
    let thin = patch[0].min(patch[1]).max(0.004);
    let (tension, shear) = (tension * vary(1), shear * vary(2));
    Joint {
        a: ia,
        b: ib,
        kind,
        at,
        normal: n,
        patch,
        tension,
        shear,
        compression: crush.max(tension),
        // bending: linear stress over a solid section, a fastener couple otherwise
        moment: if kind == J::Grain || kind == J::Rebar { tension * (lever * thin).sqrt() / 1.7 } else { tension * lever * 0.6 },
    }
}
