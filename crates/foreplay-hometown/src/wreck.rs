// SPDX-License-Identifier: MPL-2.0
//! A building that can be hit, shaken and brought down.
//!
//! What stands is one elastic structure ([`crate::solver`]); what has come loose is rigid pieces
//! that rapier moves, each a group of parts still joined. Pieces landing on what still stands
//! load it, so one floor can take down the next. Studs, slabs and beams carry; boards, glass,
//! wires and furniture hang on what carries them and tear off at the strength of their fasteners.

use crate::assembly::Material;
use crate::chips::{Around, Chip, Grid, Knock, Solid};
use crate::ground::Ground;
use crate::parts::{Frame, GROUND, Joint, JointKind, Part, PartKind};
use crate::solver::{Node, Pair6, Solver, Spring};
use bevy_math::{Quat, Vec2, Vec3};
use rapier3d::prelude as r3d;
use rayon::prelude::*;

const NONE: u32 = u32::MAX;
/// Buildings are built for this many times their own weight at least.
const SAFETY: f32 = 2.2;
const G: f32 = 9.81;
/// No piece of a building flies faster than this, m/s, or than a fall from the top makes it.
const FASTEST: f32 = 30.0;
/// Share of a contact's push in one step that a joint feels at once.
const BLUNT: f32 = 0.35;
/// Share of its height that a buckled column loses.
const FOLDS: f32 = 0.6;
/// Share of its bond that is left to a brick or slate once the board behind it flaps about.
const PEELED: f32 = 0.05;
/// Bricks and slates that may drop off falling pieces in one step, and loose bodies in motion
/// above which they wait.
const DROPS: usize = 80;
const BUSY: usize = 5000;
/// Radians and metres that a part of the standing structure may be out of its place.
const SWING: f32 = 0.16;
const STRAY: f32 = 0.35;
/// How far a piece pressed into the lawn comes up again in a step.
const LIFT: f32 = 0.012;
/// Metres that a piece may move in so many seconds and still count as lying still. Scraps jammed
/// inside tonnes of wall keep nudging it, so heavy pieces may move more: twice as far from 1.6 t,
/// five times from 25 t and never more.
const CREEP: f32 = 0.025;
const HEAVY: f32 = 200.0;
const REST: f32 = 0.5;
/// Share of its speed with which a falling piece may bounce, and the speed, m/s, that anything may
/// get upwards from a push.
const BOUNCE: f32 = 0.25;
const HOP: f32 = 1.2;
/// Speed, m/s, that a push may give in one step to what no limb touches.
const SHOVE: f32 = 4.0;

/// Something that happened in a step, for dust, sparks and sound.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Event {
    /// A joint gave way.
    Crack { at: Vec3, material: Material, area: f32 },
    /// A pane went to pieces.
    Shatter { part: u32, velocity: Vec3 },
    /// A loose piece of drywall or tile was crushed to powder and crumbs.
    Crumble { part: u32, velocity: Vec3 },
    /// A part burnt away.
    Ash { part: u32 },
    /// Loose pieces struck something: with this force, coming at this speed, and with the weight
    /// (kg) that was stopped there. What only lies on something has a `speed` near 0.
    Impact { at: Vec3, material: Material, force: f32, velocity: Vec3, mass: f32 },
}

/// Numbers of things sorted by the cells their boxes reach into, in one flat list.
struct Near {
    cell: f32,
    /// Where each bucket's things start in `items`; one more than there are buckets.
    start: Vec<u32>,
    items: Vec<u32>,
}

impl Near {
    fn cells(cell: f32, at: Vec3, reach: Vec3, mut f: impl FnMut(u32)) {
        let (lo, hi) = (((at - reach) / cell).floor().as_ivec3(), ((at + reach) / cell).floor().as_ivec3());
        for x in lo.x..=hi.x {
            for y in lo.y..=hi.y {
                for z in lo.z..=hi.z {
                    let h = (x as u32).wrapping_mul(73_856_093) ^ (y as u32).wrapping_mul(19_349_663) ^ (z as u32).wrapping_mul(83_492_791);
                    f(h ^ (h >> 15));
                }
            }
        }
    }

    /// `place` gives the middle and the reach of a thing.
    fn new(cell: f32, things: Vec<u32>, place: impl Fn(u32) -> (Vec3, Vec3) + Sync) -> Self {
        let buckets = (things.len() * 2).next_power_of_two().max(16);
        let mask = buckets as u32 - 1;
        // One pair buffer per Rayon worker instead of one heap allocation per part.
        let pairs: Vec<(u32, u32)> = things
            .par_iter()
            .fold(Vec::new, |mut local, &i| {
                let (at, reach) = place(i);
                Self::cells(cell, at, reach, |h| local.push((h & mask, i)));
                local
            })
            .reduce(Vec::new, |mut a, mut b| {
                if a.len() < b.len() {
                    std::mem::swap(&mut a, &mut b);
                }
                a.extend(b);
                a
            });
        let mut start = vec![0u32; buckets + 1];
        for p in &pairs {
            start[p.0 as usize + 1] += 1;
        }
        for k in 0..buckets {
            start[k + 1] += start[k];
        }
        let mut next = start.clone();
        let mut items = vec![0; pairs.len()];
        for (b, i) in pairs {
            items[next[b as usize] as usize] = i;
            next[b as usize] += 1;
        }
        Self { cell, start, items }
    }

    /// Everything whose cells the box touches, some of it more than once, and now and then
    /// something from far away.
    fn around(&self, at: Vec3, reach: Vec3, mut f: impl FnMut(u32)) {
        let mask = self.start.len() as u32 - 2;
        Self::cells(self.cell, at, reach, |h| {
            let b = (h & mask) as usize;
            for &i in &self.items[self.start[b] as usize..self.start[b + 1] as usize] {
                f(i);
            }
        });
    }
}

/// A part as far as it matters for what lies on what.
struct Lump {
    at: Vec3,
    reach: Vec3,
    mass: f32,
    body: u32,
    /// Touches the ground.
    low: bool,
    /// Stands, and can be leant on.
    firm: bool,
}

struct Heap {
    cell: f32,
    lumps: Vec<Lump>,
    /// Which bodies lie still.
    rests: Vec<bool>,
}

impl Heap {
    /// The resting bodies that lie on nothing, or not under their middle.
    fn adrift(&self) -> Vec<u32> {
        let rests = |p: &Lump| self.rests[p.body as usize];
        let all = || (0..self.lumps.len() as u32).map(|i| (i, &self.lumps[i as usize]));
        let near = Near::new(self.cell, all().filter(|(_, p)| rests(p) || p.firm).map(|(i, _)| i).collect(), |i| {
            let p = &self.lumps[i as usize];
            (p.at, p.reach + Vec3::splat(0.05))
        });
        let mut of_start = vec![0u32; self.rests.len() + 1];
        for p in self.lumps.iter().filter(|p| rests(p)) {
            of_start[p.body as usize + 1] += 1;
        }
        for b in 0..self.rests.len() {
            of_start[b + 1] += of_start[b];
        }
        let mut of_cursor = of_start.clone();
        let mut of_items = vec![0u32; of_start[self.rests.len()] as usize];
        for (i, p) in all().filter(|(_, p)| rests(p)) {
            let slot = &mut of_cursor[p.body as usize];
            of_items[*slot as usize] = i;
            *slot += 1;
        }
        // up from the ground and from what stands or still moves, which will be looked at later
        let mut open: Vec<u32> = all().filter(|(_, p)| !rests(p) || p.low).map(|(i, _)| i).collect();
        let mut held = vec![false; self.rests.len()];
        let mut seen = vec![false; self.lumps.len()];
        while let Some(i) = open.pop() {
            if std::mem::replace(&mut seen[i as usize], true) {
                continue;
            }
            let p = &self.lumps[i as usize];
            if rests(p) && !std::mem::replace(&mut held[p.body as usize], true) {
                // all of a piece is held where one part of it is
                let b = p.body as usize;
                open.extend_from_slice(&of_items[of_start[b] as usize..of_start[b + 1] as usize]);
            }
            let r = p.reach + Vec3::splat(0.05);
            near.around(p.at, r, |k| {
                let o = &self.lumps[k as usize];
                if !seen[k as usize] && rests(o) && (o.at - p.at).abs().cmple(r + o.reach).all() {
                    open.push(k);
                }
            });
        }
        let mut mids = vec![(Vec3::ZERO, 0.0f32); self.rests.len()];
        for p in &self.lumps {
            let m = &mut mids[p.body as usize];
            *m = (m.0 + p.at * p.mass, m.1 + p.mass);
        }
        // what lies on something must have it under its middle, or it tips over
        let mut under = vec![(Vec2::MAX, Vec2::MIN); self.rests.len()];
        for p in self.lumps.iter().filter(|p| held[p.body as usize]) {
            let r = p.reach + Vec3::splat(0.03);
            let on = &mut under[p.body as usize];
            let m = mids[p.body as usize];
            let mid = m.0 / m.1.max(1.0e-6);
            let done = |on: &(Vec2, Vec2)| on.0.cmple(mid.truncate()).all() && on.1.cmpge(mid.truncate()).all();
            if p.low {
                *on = (on.0.min((p.at - r).truncate()), on.1.max((p.at + r).truncate()));
            }
            if done(on) {
                continue;
            }
            near.around(p.at, r, |k| {
                let o = &self.lumps[k as usize];
                if o.body != p.body {
                    let (lo, hi) = ((p.at - r).max(o.at - o.reach), (p.at + r).min(o.at + o.reach));
                    if lo.cmple(hi).all() && lo.z < mid.z {
                        *on = (on.0.min(lo.truncate()), on.1.max(hi.truncate()));
                    }
                }
            });
        }
        (1..self.rests.len())
            .filter(|&id| {
                let mid = (mids[id].0 / mids[id].1.max(1.0e-6)).truncate();
                self.rests[id] && (!held[id] || mid.cmplt(under[id].0).any() || mid.cmpgt(under[id].1).any())
            })
            .map(|id| id as u32)
            .collect()
    }
}

/// A thick limb of something huge, pushed through the world.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Limb {
    pub a: Vec3,
    pub b: Vec3,
    pub radius: f32,
}

/// Time spent and work done in the last step.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Tally {
    pub structure_ms: f32,
    pub pieces_ms: f32,
    pub broken: usize,
    pub loose_bodies: usize,
    pub awake: usize,
    pub standing_parts: usize,
    /// Highest strain in what stands, 1 breaks.
    pub strain: f32,
}

impl Body {
    /// Counts the steps in which the piece stayed where it is, trembling or creeping aside. True
    /// when it has lain still long enough.
    fn lies(&mut self, at: Vec3, turned: Quat, mass: f32, dt: f32) -> bool {
        let creep = CREEP * (mass / HEAVY).cbrt().clamp(1.0, 5.0);
        if at.distance_squared(self.anchor.0) > creep * creep || turned.dot(self.anchor.1).abs() < 0.9985 {
            (self.anchor, self.still) = ((at, turned), 0);
        }
        self.still += 1;
        f32::from(self.still) * dt > REST
    }
}

#[derive(Clone, Debug)]
struct Body {
    /// Not valid for a bit in flight, which rapier does not know.
    handle: r3d::RigidBodyHandle,
    chip: Option<Chip>,
    parts: Vec<u32>,
    /// Contact force this piece has already survived.
    proved: f32,
    /// Steps it has hardly moved, since when it was where, and whether it now counts as ground.
    still: u16,
    anchor: (Vec3, Quat),
    settled: bool,
    /// How it moved a step ago, and whether bricks or slates hang on it.
    was: (Vec3, Vec3),
    /// Its speed after the step before the last, and its speed and place after the last.
    prior: Vec3,
    before: Vec3,
    place: (Quat, Vec3),
    faced: bool,
}

/// A bit after its step: its speed before, and what it knocked against.
struct Flown {
    body: u32,
    part: u32,
    chip: Chip,
    before: Vec3,
    knock: Option<Knock>,
}

/// All that the bits in flight need for one step, apart from the building itself.
struct Bits {
    flying: Vec<(u32, u32, Chip)>,
    grid: Grid,
    solids: Vec<Solid>,
    limbs: Vec<(Limb, Vec3)>,
    ground: Ground,
    top: f32,
    pull: Vec3,
    dt: f32,
    fastest: f32,
}

impl Bits {
    fn fly(&mut self, rest: &[Part], mass: &[f32]) -> Vec<Flown> {
        if self.flying.is_empty() {
            return Vec::new();
        }
        let (lo, hi) = (self.ground.lo.extend(-3.0), self.ground.hi.extend(self.top.max(26.0)));
        self.grid.fill(lo - Vec3::new(20.0, 20.0, 0.0), hi + Vec3::new(20.0, 20.0, 0.0), std::mem::take(&mut self.solids));
        let around = Around { grid: &self.grid, ground: &self.ground, limbs: &self.limbs, pull: self.pull, dt: self.dt, fastest: self.fastest };
        self.flying
            .par_iter()
            .with_min_len(64)
            .map_init(Vec::new, |near, &(body, part, mut chip)| {
                let before = chip.v;
                let knock = chip.fly(core_of(rest[part as usize].half), mass[part as usize], &around, near);
                // squeezed between big pieces it may not leap out, but a limb throws it
                if around.limbs.is_empty() {
                    chip.v.z = chip.v.z.min(before.z.max(before.length() * BOUNCE).max(HOP));
                }
                Flown { body, part, chip, before, knock }
            })
            .collect()
    }
}

/// See the module's words.
pub struct Wreck {
    rest: Vec<Part>,
    /// Parts where they are now.
    pub parts: Vec<Part>,
    pub gone: Vec<bool>,
    /// Sides where a part broke out of its board, two bits per axis: -X, +X, -Y, +Y, -Z, +Z.
    pub broken: Vec<u8>,
    joints: Vec<Joint>,
    joint_dead: Vec<bool>,
    /// Joints of each part: `links[start[i]..start[i + 1]]`.
    start: Vec<u32>,
    links: Vec<u32>,
    mass: Vec<f32>,
    /// Number in the solver, or [`NONE`] for parts that only hang on others.
    node: Vec<u32>,
    node_part: Vec<u32>,
    /// Joint number of each spring and spring of each joint.
    spring_joint: Vec<u32>,
    joint_spring: Vec<u32>,
    solver: Solver,
    /// What a hanging part hangs on.
    host: Vec<u32>,
    host_joint: Vec<u32>,
    guests: Vec<Vec<u32>>,
    /// 0 stands; others are loose pieces.
    body_of: Vec<u32>,
    bodies: Vec<Option<Body>>,
    collider: Vec<Option<r3d::ColliderHandle>>,
    ground: Ground,
    /// Height of the building, and how fast its pieces may get.
    top: f32,
    fastest: f32,
    /// Heaviest and longest (half) single piece that counts as a bit: bricks in a house, whole
    /// panels and beams in a tower.
    bit: (f32, f32),
    world: r3d::PhysicsWorld,
    limbs: Vec<(Limb, r3d::RigidBodyHandle)>,
    /// Limbs that push loose pieces about and leave what stands to others.
    gentle: Vec<bool>,
    /// Solid things that are not part of the building: middle and half size.
    blocks: Vec<(Vec3, Vec3)>,
    grid: Grid,
    /// How far every carrying part gave under the building's own weight. It was built like that,
    /// so nothing is seen to move by this much.
    settled_by: Vec<Pair6>,
    gravity_load: Vec<Pair6>,
    load_buf: Vec<Pair6>,
    mark: Vec<u32>,
    stamp: u32,
    worst_stamp: Vec<u32>,
    worst_val: Vec<f32>,
    contact: Vec<Vec3>,
    /// The same with pushes from below and above added up instead of cancelling out.
    pressed: Vec<Vec3>,
    /// Gives the resting pieces that float, once they are found.
    adrift: Option<Box<dyn FnOnce() -> Vec<u32> + Send + Sync>>,
    touched: Vec<u32>,
    /// Bricks and slates shaken off a falling piece, about to leave it.
    shaken: std::collections::VecDeque<u32>,
    leaving: Vec<bool>,
    steps: u32,
    standing: (Vec<u32>, Vec<u32>),
    quiet: u32,
    pub events: Vec<Event>,
    pub tally: Tally,
    /// Parts moved or gone since the last [`Self::take_changed`].
    changed: Vec<bool>,
    /// Joints that had to be made stronger so the building carries itself.
    pub reinforced: usize,
}

impl std::fmt::Debug for Wreck {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Wreck").field("parts", &self.parts.len()).field("tally", &self.tally).finish_non_exhaustive()
    }
}

fn carries(p: &Part) -> bool {
    p.kind.is_structure() || matches!(p.kind, PartKind::Masonry | PartKind::Stair | PartKind::Sheathing)
}

/// Too light or soft to stop anything.
fn flimsy(p: &Part) -> bool {
    matches!(p.kind, PartKind::Wire | PartKind::Wrap | PartKind::Insulation | PartKind::Hanger | PartKind::Facing)
}

/// Whether a place is where a limb may touch it.
fn near(l: &Limb, at: Vec3) -> bool {
    let ab = l.b - l.a;
    let on = l.a + ab * ((at - l.a).dot(ab) / ab.length_squared().max(1e-6)).clamp(0.0, 1.0);
    on.distance_squared(at) < (l.radius + 1.0).powi(2)
}

/// Half size of the solid inside a part: framing overlaps by a few millimetres at corners, and a
/// thinner solid keeps pieces apart.
fn core_of(half: Vec3) -> Vec3 {
    (half - Vec3::splat(0.004)).max(half * 0.6).max(Vec3::splat(0.002))
}

/// The axis of a part that stands up most.
fn upright(turn: Quat) -> usize {
    let z = [Vec3::X, Vec3::Y, Vec3::Z].map(|a| (turn * a).z.abs());
    (0..3).fold(0, |m, a| if z[a] > z[m] { a } else { m })
}

/// Whether a part on its own is small enough to fly as a [`Chip`].
fn is_bit(p: &Part, mass: f32, most: (f32, f32)) -> bool {
    mass < most.0 && p.half.max_element() < most.1
}

/// Small bits hit the ground, the building and big pieces, but not each other.
const BIG: r3d::Group = r3d::Group::GROUP_1;
const SMALL: r3d::Group = r3d::Group::GROUP_2;

fn soft_collider(p: &Part, mass: f32, i: u32, small: bool) -> r3d::ColliderBuilder {
    let h = core_of(p.half);
    let (friction, bounce) = match p.material {
        Material::Glass | Material::Ceramic | Material::Tile => (0.4, 0.1),
        Material::Steel | Material::Aluminium | Material::PaintedMetal => (0.45, 0.1),
        _ => (0.7, 0.02),
    };
    r3d::ColliderBuilder::cuboid(h.x, h.y, h.z)
        .position(r3d::Pose::from_parts(p.center, p.rotation))
        .mass(mass)
        .friction(friction)
        .restitution(bounce)
        .user_data(u128::from(i) + 1)
        .collision_groups(if small {
            r3d::InteractionGroups::new(SMALL, BIG, Default::default())
        } else {
            r3d::InteractionGroups::new(BIG, BIG | SMALL, Default::default())
        })
}

impl Wreck {
    /// How battered a part looks: whole while it stands untouched, worst once it has fallen.
    #[must_use]
    pub fn wear(&self, i: usize) -> f32 {
        if self.body_of[i] != 0 {
            0.95
        } else if self.broken[i] != 0 {
            0.6
        } else {
            0.0
        }
    }

    /// Takes over a building. `dt` is the time step it will be moved with.
    #[must_use]
    pub fn new(frame: Frame, ground: Ground, dt: f32) -> Self {
        let Frame { parts, joints } = frame;
        let n = parts.len();
        let mut start = vec![0u32; n + 1];
        for j in &joints {
            start[j.a as usize + 1] += 1;
            if j.b != GROUND {
                start[j.b as usize + 1] += 1;
            }
        }
        for i in 0..n {
            start[i + 1] += start[i];
        }
        let mut fill = start.clone();
        let mut links = vec![0u32; start[n] as usize];
        for (k, j) in joints.iter().enumerate() {
            for e in [j.a, j.b] {
                if e != GROUND {
                    links[fill[e as usize] as usize] = k as u32;
                    fill[e as usize] += 1;
                }
            }
        }
        let mass: Vec<f32> = parts.iter().map(Part::mass).collect();
        let top = parts.iter().map(|p| p.center.z + p.reach().z).fold(0.0, f32::max);
        let mut node = vec![NONE; n];
        let mut node_part = Vec::new();
        for (i, p) in parts.iter().enumerate() {
            if carries(p) {
                node[i] = node_part.len() as u32;
                node_part.push(i as u32);
            }
        }
        let mut w = Self {
            rest: parts.clone(),
            gone: vec![false; n],
            broken: vec![0; n],
            joint_dead: vec![false; joints.len()],
            host: vec![NONE; n],
            host_joint: vec![NONE; n],
            guests: vec![Vec::new(); n],
            body_of: vec![0; n],
            bodies: Vec::new(),
            collider: vec![None; n],
            ground,
            top,
            fastest: (2.0 * G * top).sqrt().max(FASTEST),
            bit: ((mass.iter().sum::<f32>() * 2.0e-5).max(16.0), (top * 0.02).max(0.75)),
            world: r3d::PhysicsWorld::new(),
            blocks: Vec::new(),
            grid: Grid::default(),
            limbs: Vec::new(),
            gentle: Vec::new(),
            settled_by: Vec::new(),
            gravity_load: Vec::new(),
            load_buf: Vec::new(),
            mark: vec![0; n],
            stamp: 0,
            worst_stamp: Vec::new(),
            worst_val: Vec::new(),
            contact: vec![Vec3::ZERO; n],
            pressed: vec![Vec3::ZERO; n],
            adrift: None,
            touched: Vec::new(),
            shaken: Default::default(),
            leaving: vec![false; n],
            steps: 0,
            standing: Default::default(),
            quiet: 0,
            events: Vec::new(),
            tally: Tally::default(),
            changed: vec![false; n],
            reinforced: 0,
            spring_joint: Vec::new(),
            joint_spring: vec![NONE; joints.len()],
            solver: Solver::new(Vec::new(), Vec::new(), dt),
            parts,
            joints,
            start,
            links,
            mass,
            node,
            node_part,
        };
        w.find_hosts();
        w.make_solver(dt);
        w.make_world(dt);
        w
    }

    fn links_of(&self, i: u32) -> impl Iterator<Item = u32> + '_ {
        self.links[self.start[i as usize] as usize..self.start[i as usize + 1] as usize].iter().copied().filter(|&k| !self.joint_dead[k as usize])
    }

    fn other(&self, k: u32, i: u32) -> u32 {
        let j = &self.joints[k as usize];
        if j.a == i { j.b } else { j.a }
    }

    /// Hangs every part that does not carry on the strongest joint towards something that does.
    fn find_hosts(&mut self) {
        let n = self.parts.len();
        let mut ring: Vec<u32> = (0..n as u32).filter(|&i| self.node[i as usize] != NONE).collect();
        let mut done: Vec<bool> = self.node.iter().map(|&x| x != NONE).collect();
        while !ring.is_empty() {
            let mut next: Vec<u32> = Vec::new();
            for &i in &ring {
                for k in self.links_of(i) {
                    let o = self.other(k, i);
                    if o != GROUND && !done[o as usize] {
                        next.push(o);
                    }
                }
            }
            next.sort_unstable();
            next.dedup();
            for &o in &next {
                let best = self
                    .links_of(o)
                    .filter(|&k| {
                        let h = self.other(k, o);
                        h != GROUND && done[h as usize]
                    })
                    .max_by(|&x, &y| self.joints[x as usize].shear.total_cmp(&self.joints[y as usize].shear));
                if let Some(k) = best {
                    self.host[o as usize] = self.other(k, o);
                    self.host_joint[o as usize] = k;
                }
            }
            for &o in &next {
                done[o as usize] = true;
                let h = self.host[o as usize];
                self.guests[h as usize].push(o);
            }
            ring = next;
        }
    }

    /// The carrying part a hanging one leads to, or itself.
    fn root(&self, mut i: u32) -> u32 {
        while self.node[i as usize] == NONE && self.host[i as usize] != NONE {
            i = self.host[i as usize];
        }
        i
    }

    fn make_solver(&mut self, dt: f32) {
        let nodes: Vec<Node> = self
            .node_part
            .iter()
            .map(|&i| {
                let p = &self.rest[i as usize];
                let m = self.mass[i as usize];
                Node { at: p.center, mass: m, inertia: m * p.half.length_squared() * 2.0 / 9.0 }
            })
            .collect();
        let mut springs = Vec::new();
        for (k, j) in self.joints.iter().enumerate() {
            let b = if j.b == GROUND { GROUND } else { self.node[j.b as usize] };
            let a = self.node[j.a as usize];
            if a == NONE || (b == NONE && j.b != GROUND) {
                continue;
            }
            self.joint_spring[k] = springs.len() as u32;
            self.spring_joint.push(k as u32);
            springs.push(Spring {
                a,
                b,
                at: j.at,
                normal: j.normal,
                tension: j.tension,
                compression: j.compression,
                shear: j.shear,
                moment: j.moment,
                lever: j.patch[0].max(j.patch[1]),
                left: 1.0,
                ductile: match j.kind {
                    JointKind::Nail => 0.016,
                    JointKind::Strap | JointKind::Bolt => 0.022,
                    JointKind::Rebar => 0.030,
                    JointKind::Screw => 0.007,
                    // green fibres hold on for a moment, steel for long
                    JointKind::Grain => match self.rest[j.a as usize].material {
                        Material::Steel => 0.035,
                        m if m.properties().brittle => 0.0,
                        _ => 0.006,
                    },
                    _ => 0.0,
                },
                bent: Pair6::default(),
                broken: false,
            });
        }
        let mut nodes = nodes;
        self.gravity_load = vec![Pair6::default(); nodes.len()];
        for i in 0..self.parts.len() as u32 {
            let r = self.root(i);
            let k = self.node[r as usize];
            if k == NONE {
                continue;
            }
            let f = Vec3::NEG_Z * (self.mass[i as usize] * G);
            let load = &mut self.gravity_load[k as usize];
            load.t += f;
            load.r += (self.rest[i as usize].center - self.rest[r as usize].center).cross(f);
            if r != i {
                // what hangs on a part moves with it
                nodes[k as usize].mass += self.mass[i as usize];
            }
        }
        self.solver = Solver::new(nodes, springs, dt);
        self.standing = ((0..self.node_part.len() as u32).collect(), (0..self.spring_joint.len() as u32).collect());
        // the weight at rest, and a designer who checked that everything carries it
        let (nodes, springs) = std::mem::take(&mut self.standing);
        let load = std::mem::take(&mut self.gravity_load);
        self.solver.solve(&nodes, &springs, &load, 1.0e-4, false, 3000, 2.0e-4);
        // then a moment in time steps, so nothing is left swinging
        let mut done = vec![false; springs.len()];
        for step in 0..12 {
            if step > 0 {
                self.solver.begin();
                self.solver.solve(&nodes, &springs, &load, 1.0, true, 40, 1.0e-3);
            }
            for &s in &springs {
                let need = self.solver.strain(s) * SAFETY;
                if need <= 1.0 {
                    continue;
                }
                self.reinforced += usize::from(!std::mem::replace(&mut done[s as usize], true));
                let j = &mut self.solver.springs[s as usize];
                j.tension *= need;
                j.compression *= need;
                j.shear *= need;
                j.moment *= need;
            }
        }
        self.solver.v.fill(Pair6::default());
        self.settled_by = self.solver.u.clone();
        self.standing = (nodes, springs);
        self.gravity_load = load;
    }

    fn make_world(&mut self, dt: f32) {
        let w = &mut self.world;
        w.gravity = Vec3::NEG_Z * G;
        w.integration_parameters.dt = dt;
        w.integration_parameters.normalized_max_corrective_velocity = 1.5;
        w.integration_parameters.num_solver_iterations = 4;
        // sweeping every fast piece against all that lies still costs a third of a step, and `step`
        // lifts out what slips into the ground
        w.integration_parameters.max_ccd_substeps = 0;
        // the ground: rapier's height fields are Y up
        // land laid out by hand has kerbs and pits, and is small
        let wide = (self.ground.hi - self.ground.lo).max_element() + 60.0;
        let (n, step) = if self.ground.shape.is_some() { (501usize, (wide / 500.0).max(0.16)) } else { (321, (wide / 320.0).max(0.5)) };
        let (from, z) = self.ground.grid(n, step);
        let side = (n - 1) as f32 * step;
        let heights = r3d::Array2::from_fn(n, n, |i, j| z[(n - 1 - i) * n + j]);
        let field = r3d::ColliderBuilder::heightfield(heights, Vec3::new(side, 1.0, side))
            .rotation(Vec3::X * std::f32::consts::FRAC_PI_2)
            .translation(Vec3::new(from.x + side * 0.5, from.y + side * 0.5, 0.0))
            .friction(0.9);
        w.insert_collider(field, None);
        for (i, p) in self.rest.iter().enumerate() {
            if !flimsy(p) {
                self.collider[i] = Some(w.insert_collider(soft_collider(p, self.mass[i], i as u32, false), None));
            }
        }
        self.bodies.push(None);
    }

    /// Where a loose part's piece is: turns the undamaged building's places into today's.
    fn pose(&self, body: u32) -> (Quat, Vec3) {
        match self.bodies.get(body as usize) {
            Some(Some(Body { chip: Some(c), parts, .. })) => {
                let r = &self.rest[parts[0] as usize];
                let q = (c.rotation * r.rotation.inverse()).normalize();
                (q, c.center - q * r.center)
            }
            Some(Some(b)) => {
                let p = self.world.bodies[b.handle].position();
                (p.rotation, p.translation)
            }
            _ => (Quat::IDENTITY, Vec3::ZERO),
        }
    }

    fn velocity_at(&self, body: u32, at: Vec3) -> Vec3 {
        match self.bodies.get(body as usize) {
            Some(Some(Body { chip: Some(c), .. })) => c.v + c.w.cross(at - c.center),
            Some(Some(b)) => {
                let rb = &self.world.bodies[b.handle];
                // a piece made in this very step has no middle yet
                let arm = if rb.mass() > 0.0 { at - rb.center_of_mass() } else { Vec3::ZERO };
                rb.linvel() + rb.angvel().cross(arm)
            }
            _ => Vec3::ZERO,
        }
    }

    /// Takes a set of parts out of piece `from` and lets them go as a piece of their own.
    fn release(&mut self, parts: Vec<u32>, from: u32) {
        if parts.is_empty() {
            return;
        }
        // whatever leaned on it may move again
        if self.bodies.len() > 1 && self.bodies[from as usize].as_ref().is_none_or(|b| b.settled) {
            let (lo, hi) = parts.iter().fold((Vec3::MAX, Vec3::MIN), |(l, h), &i| {
                let c = self.parts[i as usize].center;
                (l.min(c), h.max(c))
            });
            // but not tonnes of wall beside a loose brick: `drop_floating` sees when those lose their hold
            let mass: f32 = parts.iter().map(|&i| self.mass[i as usize]).sum();
            self.stir_up_to(lo - Vec3::splat(0.6), hi + Vec3::splat(0.6), 50.0 * mass);
        }
        let (mut q, mut t) = self.pose(from);
        let mut w = match &self.bodies[from as usize] {
            Some(b) => b.chip.map_or_else(|| self.world.bodies[b.handle].angvel(), |c| c.w),
            None => Vec3::ZERO,
        };
        let total: f32 = parts.iter().map(|&i| self.mass[i as usize]).sum();
        let com = parts.iter().map(|&i| self.rest[i as usize].center * self.mass[i as usize]).sum::<Vec3>() / total;
        let v = if from == 0 {
            // it goes on the way the structure was moving
            // from where the structure had bent to
            let (mut p, mut spin, mut off, mut turn, mut m) = (Vec3::ZERO, Vec3::ZERO, Vec3::ZERO, Vec3::ZERO, 1.0e-3);
            for &i in &parts {
                let root = self.root(i) as usize;
                let n = self.node[root];
                if n != NONE {
                    let (v, k) = (self.solver.v[n as usize], self.mass[i as usize]);
                    let u = self.bent(n);
                    p += v.t * k;
                    spin += v.r * k;
                    off += (u.t + u.r.cross(self.rest[i as usize].center - self.rest[root].center)) * k;
                    turn += u.r * k;
                    m += k;
                }
            }
            q = Quat::from_scaled_axis((turn / m).clamp_length_max(SWING * 1.5));
            t = com + (off / m).clamp_length_max(STRAY) - q * com;
            w = (spin / m).clamp_length_max(3.0);
            (p / m).clamp_length_max(6.0)
        } else { self.velocity_at(from, q * com + t) };
        if let [i] = parts[..]
            && is_bit(&self.rest[i as usize], total, self.bit)
        {
            let k = i as usize;
            if let Some(c) = self.collider[k].take() {
                self.world.remove_collider(c);
            }
            let id = self.bodies.len() as u32;
            self.body_of[k] = id;
            self.changed[k] = true;
            self.leave(from);
            let chip = Chip { center: q * self.rest[k].center + t, rotation: (q * self.rest[k].rotation).normalize(), v, w };
            self.bodies.push(Some(Body { handle: r3d::RigidBodyHandle::invalid(), chip: Some(chip), parts, proved: 0.0, still: 0, anchor: (Vec3::MAX, Quat::IDENTITY), settled: false, was: (v, w), prior: v, before: v, place: (q, t), faced: false }));
            return;
        }
        let body = r3d::RigidBodyBuilder::dynamic()
            .pose(r3d::Pose::from_parts(t, q))
            .linvel(v)
            .angvel(w)
            .linear_damping(0.05)
            .angular_damping(0.25)
            .ccd_enabled(false)
            .build();
        let handle = self.world.insert_body(body);
        let id = self.bodies.len() as u32;
        let solid = parts.iter().any(|&i| !flimsy(&self.rest[i as usize]));
        for &i in &parts {
            let k = i as usize;
            if let Some(c) = self.collider[k].take() {
                self.world.remove_collider(c);
            }
            self.body_of[k] = id;
            self.changed[k] = true;
            if !flimsy(&self.rest[k]) || !solid {
                let c = soft_collider(&self.rest[k], self.mass[k], i, total < 6.0);
                self.collider[k] = Some(self.world.insert_collider(c, Some(handle)));
            }
        }
        self.leave(from);
        let faced = parts.len() > 1 && parts.iter().any(|&i| self.rest[i as usize].kind == PartKind::Facing);
        self.bodies.push(Some(Body { handle, chip: None, parts, proved: 0.0, still: 0, anchor: (Vec3::MAX, Quat::IDENTITY), settled: false, was: (v, w), prior: v, before: v, place: (q, t), faced }));
    }

    /// A part moves with one piece only, or the two would tug it to and fro.
    fn leave(&mut self, from: u32) {
        if let Some(Some(b)) = self.bodies.get_mut(from as usize) {
            b.parts.retain(|&i| self.body_of[i as usize] == from);
        }
    }

    /// Lets a settled piece move again.
    fn wake(&mut self, id: usize) {
        let Some(b) = &mut self.bodies[id] else { return };
        (b.settled, b.still) = (false, 0);
        if b.chip.is_none() {
            self.world.bodies[b.handle].set_body_type(r3d::RigidBodyType::Dynamic, true);
        } else if let Some(c) = b.parts.first().and_then(|&i| self.collider[i as usize].take()) {
            self.world.remove_collider(c);
        }
    }

    fn rests(&self, id: u32) -> bool {
        self.bodies[id as usize].as_ref().is_some_and(|b| b.settled || (b.chip.is_none() && self.world.bodies[b.handle].is_sleeping()))
    }

    /// Everything that hangs on `i`, and `i`.
    fn family(&self, i: u32, out: &mut Vec<u32>) {
        out.push(i);
        self.guests_of(i, out);
    }

    /// Also what hung on something that is gone by now.
    fn guests_of(&self, i: u32, out: &mut Vec<u32>) {
        for &g in &self.guests[i as usize] {
            if self.gone[g as usize] {
                self.guests_of(g, out);
            } else {
                self.family(g, out);
            }
        }
    }

    fn kill_joint(&mut self, k: u32) {
        if std::mem::replace(&mut self.joint_dead[k as usize], true) {
            return;
        }
        self.tally.broken += 1;
        let j = self.joints[k as usize];
        let s = self.joint_spring[k as usize];
        if s != NONE {
            self.solver.springs[s as usize].broken = true;
        }
        let body = self.body_of[j.a as usize];
        let (q, t) = self.pose(body);
        let area = 4.0 * j.patch[0] * j.patch[1];
        if j.kind == JointKind::Grain {
            for (i, way) in [(j.a, j.normal), (j.b, -j.normal)] {
                let d = self.rest[i as usize].rotation.inverse() * way;
                let axis = (0..3).fold(0, |m, k| if d[k].abs() > d[m].abs() { k } else { m });
                self.broken[i as usize] |= 1 << (2 * axis + usize::from(d[axis] > 0.0));
                self.changed[i as usize] = true;
            }
        }
        if !matches!(j.kind, JointKind::Rest | JointKind::Staple) {
            // the more brittle side makes the dust
            let (a, b) = (self.rest[j.a as usize].material, self.rest.get(j.b as usize).map(|p| p.material));
            let material = match b {
                Some(b) if b.properties().brittle => b,
                _ => a,
            };
            self.events.push(Event::Crack { at: q * j.at + t, material, area });
        }
    }

    /// Tears a hanging part off its host, with what hangs on it.
    fn tear(&mut self, i: u32) {
        let mut all = Vec::new();
        self.family(i, &mut all);
        let from = self.body_of[i as usize];
        let h = self.host[i as usize];
        if h != NONE {
            self.guests[h as usize].retain(|&g| g != i);
            let node = self.node[self.root(h) as usize];
            if node != NONE {
                for &p in &all {
                    self.unload(p, node);
                }
            }
            self.host[i as usize] = NONE;
        }
        self.cut_out(&all);
        if self.shatters(i) {
            self.shatter(i);
            all.retain(|&p| p != i);
            // what hung on the pane falls on its own
            for g in std::mem::take(&mut self.guests[i as usize]) {
                self.host[g as usize] = NONE;
            }
        }
        self.release(all, from);
    }

    fn unload(&mut self, p: u32, node: u32) {
        let f = Vec3::NEG_Z * (self.mass[p as usize] * G);
        let at = self.rest[self.node_part[node as usize] as usize].center;
        let l = &mut self.gravity_load[node as usize];
        l.t -= f;
        l.r -= (self.rest[p as usize].center - at).cross(f);
        self.solver.nodes[node as usize].mass -= self.mass[p as usize];
    }

    fn next_stamp(&mut self) -> u32 {
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.mark.fill(0);
            self.stamp = 1;
        }
        self.stamp
    }

    /// Breaks every joint between these parts and all others.
    fn cut_out(&mut self, all: &[u32]) {
        if all.is_empty() {
            return;
        }
        let s = self.next_stamp();
        for &p in all {
            self.mark[p as usize] = s;
        }
        let mut cut = Vec::new();
        for &p in all {
            for k in self.links_of(p) {
                let o = self.other(k, p);
                if o == GROUND || self.mark[o as usize] != s {
                    cut.push(k);
                }
            }
        }
        for k in cut {
            self.kill_joint(k);
        }
    }

    fn shatters(&self, i: u32) -> bool {
        self.rest[i as usize].material == Material::Glass && !self.gone[i as usize]
    }

    /// Small loose pieces of plaster and fired clay go to powder when they are hit hard enough.
    fn crumbles(&self, i: u32, force: f32) -> bool {
        let k = i as usize;
        let p = &self.parts[k];
        matches!(self.rest[k].material, Material::Drywall | Material::CeilingTile | Material::Tile | Material::Ceramic)
            && !self.gone[k]
            && self.body_of[k] != 0
            && p.volume() < 0.006
            && force > 900.0
    }

    fn shatter(&mut self, i: u32) {
        let k = i as usize;
        let velocity = self.velocity_at(self.body_of[k], self.parts[k].center);
        self.gone[k] = true;
        self.changed[k] = true;
        if let Some(c) = self.collider[k].take() {
            self.world.remove_collider(c);
        }
        self.events.push(if self.rest[k].material == Material::Glass {
            Event::Shatter { part: i, velocity }
        } else {
            Event::Crumble { part: i, velocity }
        });
        let dead: Vec<u32> = self.links_of(i).collect();
        for d in dead {
            self.joint_dead[d as usize] = true;
        }
    }

    /// Leaves a part's fasteners `left` of their strength, 1 to 0.
    pub fn weaken(&mut self, part: u32, left: f32) {
        let links: Vec<u32> = self.links_of(part).collect();
        for k in links {
            let s = self.joint_spring[k as usize];
            if s != NONE {
                let spring = &mut self.solver.springs[s as usize];
                if left < spring.left - 0.02 {
                    spring.left = left.max(0.01);
                    self.quiet = 0;
                }
            }
        }
    }

    /// Lets go of a part that only hangs on others, such as a sheet whose screws no longer hold.
    pub fn drop_part(&mut self, part: u32) {
        let i = part as usize;
        if self.node[i] == NONE && self.host[i] != NONE && !self.gone[i] {
            self.tear(part);
        }
    }

    /// Sets off charges on bearing parts: each is cut loose from everything, a piece of `gap` metres
    /// is gone from its upper end, and the rest is kicked away at `kick`, m/s.
    pub fn blow(&mut self, charges: &[(u32, Vec3)], gap: f32) {
        for &(i, _) in charges {
            let k = i as usize;
            if self.gone[k] {
                continue;
            }
            let cut: Vec<u32> = self.links_of(i).filter(|&k| self.joint_spring[k as usize] != NONE).collect();
            for k in cut {
                self.kill_joint(k);
            }
            self.shorten(k, gap);
        }
        let from: std::collections::BTreeSet<u32> = charges.iter().map(|c| self.body_of[c.0 as usize]).collect();
        for body in from {
            self.quiet = 0;
            self.split(body);
        }
        for &(i, kick) in charges {
            if let Some(Some(b)) = self.bodies.get_mut(self.body_of[i as usize] as usize)
                && b.parts.first() == Some(&i)
            {
                if let Some(c) = &mut b.chip {
                    c.v = kick;
                } else {
                    self.world.bodies[b.handle].set_linvel(kick, true);
                }
                b.before = kick;
            }
        }
    }

    /// Gives a loose part that is a piece of its own a solid of its new size.
    fn remake(&mut self, i: u32) {
        let id = self.body_of[i as usize] as usize;
        let k = i as usize;
        if let Some(Some(b)) = self.bodies.get(id)
            && b.chip.is_none()
            && b.parts.len() == 1
        {
            let handle = b.handle;
            if let Some(c) = self.collider[k].take() {
                self.world.remove_collider(c);
            }
            self.collider[k] = Some(self.world.insert_collider(soft_collider(&self.rest[k], self.mass[k], i, false), Some(handle)));
        }
    }

    /// Takes `less` metres off the upper end of a part that stands up.
    fn shorten(&mut self, k: usize, less: f32) {
        let (p, now) = (&mut self.rest[k], self.parts[k].rotation);
        // as it lies today, not as it was built
        let up = upright(now);
        let less = (less * 0.5).min(p.half[up] * 0.8);
        let axis = [Vec3::X, Vec3::Y, Vec3::Z][up] * (now * [Vec3::X, Vec3::Y, Vec3::Z][up]).z.signum();
        p.half[up] -= less;
        p.center -= p.rotation * axis * less;
        self.parts[k].half = p.half;
        self.parts[k].center -= now * axis * less;
        self.changed[k] = true;
    }

    /// Newtons that a part of a heavy frame bears from a push, given as the part lies today, before
    /// it buckles or is punched through. None for all that breaks by its joints alone.
    fn bears(&self, i: u32, push: Vec3) -> Option<f32> {
        let k = i as usize;
        let p = &self.rest[k];
        if !matches!(p.material, Material::Steel | Material::Concrete) || !matches!(p.kind, PartKind::Column | PartKind::CoreWall | PartKind::Slab | PartKind::Beam) {
            return None;
        }
        let springs = || {
            self.links[self.start[k] as usize..self.start[k + 1] as usize].iter().filter_map(|&k| Some((&self.joints[k as usize], self.solver.springs.get(self.joint_spring[k as usize] as usize)?)))
        };
        // what lies on the ground cannot give
        if springs().any(|(j, s)| j.b == GROUND && !s.broken) {
            return None;
        }
        let local = self.parts[k].rotation.inverse() * push.normalize_or_zero();
        let up = upright(p.rotation);
        if matches!(p.kind, PartKind::Column | PartKind::CoreWall) && local[up].abs() > 0.7 {
            let along = p.rotation * [Vec3::X, Vec3::Y, Vec3::Z][up];
            // it was built to carry what stood on it, with some to spare
            return springs().filter(|(j, _)| j.normal.dot(along).abs() > 0.7).map(|(_, s)| s.compression).filter(|c| c.is_finite()).max_by(f32::total_cmp);
        }
        let hold: f32 = springs().map(|(_, s)| s.shear).filter(|c| c.is_finite()).sum();
        if p.material == Material::Steel {
            return Some(hold);
        }
        // concrete is punched through where half a square metre presses on it
        let thick = 2.0 * p.half.min_element();
        Some(hold.min(4.0 * (0.5 + thick) * thick * 2.0e6))
    }

    /// Columns that a landing presses harder than they bear fold up, floors are punched through, and
    /// what they carried goes on falling, slowed only by what they held.
    fn buckle(&mut self, hits: &[(u32, Vec3, Vec3)]) {
        // of each piece: the force of the landing, what of it could be held, and who failed
        let mut by_body: std::collections::BTreeMap<u32, (f32, f32, Vec<(u32, bool)>)> = std::collections::BTreeMap::new();
        for &(i, net, both) in hits {
            // pressed from two sides it feels the stronger push, though its own way hardly changes
            let force = (net.length() + both.length()) * 0.5 / BLUNT;
            let e = by_body.entry(self.body_of[i as usize]).or_default();
            e.0 += net.length() / BLUNT;
            match self.bears(i, both) {
                Some(most) if force > most => {
                    e.1 += most.min(net.length() / BLUNT);
                    let along = both.normalize_or_zero().dot(self.parts[i as usize].rotation * [Vec3::X, Vec3::Y, Vec3::Z][upright(self.parts[i as usize].rotation)]).abs() > 0.7;
                    e.2.push((i, along && matches!(self.rest[i as usize].kind, PartKind::Column | PartKind::CoreWall)));
                }
                _ => e.1 += net.length() / BLUNT,
            }
        }
        for (body, (force, held, failed)) in by_body {
            if failed.is_empty() {
                continue;
            }
            for &(i, folds) in &failed {
                let cut: Vec<u32> = self.links_of(i).filter(|&k| self.joint_spring[k as usize] != NONE).collect();
                for k in cut {
                    self.kill_joint(k);
                }
                let k = i as usize;
                let tall = self.rest[k].half[upright(self.parts[k].rotation)] * 2.0;
                if folds && tall > 1.0 {
                    self.shorten(k, tall * FOLDS);
                    self.remake(i);
                }
            }
            let kept = 1.0 - (held / force.max(1.0)).min(1.0);
            let going = self.bodies[body as usize].as_ref().filter(|b| b.chip.is_none()).map(|b| b.before + (b.prior - b.before) * kept);
            self.quiet = 0;
            self.split(body);
            if let (Some(v), Some(Some(b))) = (going, self.bodies.get_mut(body as usize)) {
                self.world.bodies[b.handle].set_linvel(v, true);
                b.before = v;
                b.proved = 0.0;
            }
        }
    }

    /// Takes a part out of the world: it has burnt away.
    pub fn burn_away(&mut self, part: u32) {
        let i = part as usize;
        if self.gone[i] {
            return;
        }
        if self.node[i] == NONE {
            self.drop_part(part);
        } else {
            let cut: Vec<u32> = self.links_of(part).filter(|&k| self.joint_spring[k as usize] != NONE).collect();
            for k in cut {
                self.kill_joint(k);
            }
            if self.body_of[i] == 0 {
                self.split(0);
            }
        }
        if !self.gone[i] {
            self.shatter(part);
            self.events.pop();
            self.events.push(Event::Ash { part });
        }
    }

    /// Joints between parts, as they were built.
    #[must_use]
    pub fn joints(&self) -> &[Joint] {
        &self.joints
    }

    /// Something solid that is not part of the building and never moves, such as the house next door.
    pub fn add_block(&mut self, center: Vec3, half: Vec3) {
        let shape = r3d::ColliderBuilder::cuboid(half.x, half.y, half.z).translation(center).friction(0.7);
        self.world.insert_collider(shape, None);
        self.blocks.push((center, half));
    }

    /// Lets a limb take part from now on.
    pub fn add_limb(&mut self, l: Limb) -> usize {
        let mid = (l.a + l.b) * 0.5;
        let body = r3d::RigidBodyBuilder::kinematic_position_based().translation(mid).build();
        let handle = self.world.insert_body(body);
        let shape = r3d::ColliderBuilder::capsule_from_endpoints(l.a - mid, l.b - mid, l.radius).friction(0.6);
        self.world.insert_collider(shape, Some(handle));
        self.limbs.push((l, handle));
        self.gentle.push(false);
        self.limbs.len() - 1
    }

    /// A limb that only loose pieces feel, for something whose blows on standing parts are worked
    /// out elsewhere and given to [`Self::knock`], such as a car.
    pub fn add_mover(&mut self, l: Limb) -> usize {
        let n = self.add_limb(l);
        self.gentle[n] = true;
        n
    }

    /// Weight of a part, kg.
    #[must_use]
    pub fn weight(&self, part: u32) -> f32 {
        self.mass[part as usize]
    }

    /// The sideways force that tears a standing part from its neighbours, newtons.
    #[must_use]
    pub fn strength(&self, part: u32) -> f32 {
        self.links_of(part).filter(|&k| !self.joint_dead[k as usize]).map(|k| self.joints[k as usize].shear).sum()
    }

    /// Breaks standing parts out of the building and sends them off at a speed.
    pub fn knock(&mut self, hit: &[(u32, Vec3)]) {
        let mut cut = false;
        for &(i, _) in hit {
            if !self.stands(i) {
                continue;
            }
            if self.node[i as usize] == NONE {
                self.tear(i);
            } else {
                let links: Vec<u32> = self.links_of(i).filter(|&k| self.joint_spring[k as usize] != NONE).collect();
                links.into_iter().for_each(|k| self.kill_joint(k));
                cut = true;
            }
        }
        if cut {
            self.split(0);
        }
        self.quiet = 0;
        for &(i, speed) in hit {
            if let Some(Some(b)) = self.bodies.get_mut(self.body_of[i as usize] as usize)
                && b.parts.first() == Some(&i)
            {
                match &mut b.chip {
                    Some(c) => c.v = speed,
                    None => self.world.bodies[b.handle].set_linvel(speed, true),
                }
            }
        }
    }

    /// Where the limb goes by the end of the next step. Its length and thickness stay.
    pub fn move_limb(&mut self, which: usize, a: Vec3, b: Vec3) {
        let (l, handle) = &mut self.limbs[which];
        let turn = Quat::from_rotation_arc((l.b - l.a).normalize_or(Vec3::Z), (b - a).normalize_or(Vec3::Z));
        let body = &mut self.world.bodies[*handle];
        let q = (turn * body.position().rotation).normalize();
        body.set_next_kinematic_position(r3d::Pose::from_parts((a + b) * 0.5, q));
        (l.a, l.b) = (a, b);
        self.quiet = 0;
    }

    fn push(&mut self, part: u32, f: Vec3) {
        if self.contact[part as usize] == Vec3::ZERO {
            self.touched.push(part);
        }
        self.contact[part as usize] += f;
        self.pressed[part as usize] += f * if f.z < 0.0 { -1.0 } else { 1.0 };
    }

    /// Lets settled pieces inside a box move again, for when what they lie on is about to go.
    pub fn stir(&mut self, lo: Vec3, hi: Vec3) {
        self.stir_up_to(lo, hi, f32::MAX);
    }

    fn stir_up_to(&mut self, lo: Vec3, hi: Vec3, most: f32) {
        for id in 1..self.bodies.len() {
            let near = self.bodies[id].as_ref().is_some_and(|b| {
                b.settled
                    && (b.chip.is_some() || self.world.bodies[b.handle].mass() < most)
                    && b.parts.iter().any(|&i| {
                        let c = self.parts[i as usize].center;
                        c.cmpgt(lo).all() && c.cmplt(hi).all()
                    })
            });
            if near {
                self.wake(id);
            }
        }
    }

    /// What the limbs do to parts that still stand.
    fn limbs_push(&mut self) {
        let mut torn = Vec::new();
        for n in 0..self.limbs.len() {
            let l = self.limbs[n].0;
            let velocity = self.world.bodies[self.limbs[n].1].linvel();
            let (lo, hi) = (l.a.min(l.b) - Vec3::splat(l.radius), l.a.max(l.b) + Vec3::splat(l.radius));
            if velocity.length_squared() > 1.0e-4 {
                self.stir(lo - Vec3::splat(1.0), hi + Vec3::splat(1.0));
            }
            if self.gentle[n] {
                continue;
            }
            for i in 0..self.rest.len() {
                if self.body_of[i] != 0 || self.gone[i] {
                    continue;
                }
                let p = &self.rest[i];
                let reach = p.half.max_element() * 1.74;
                if (p.center + Vec3::splat(reach)).cmplt(lo).any() || (p.center - Vec3::splat(reach)).cmpgt(hi).any() {
                    continue;
                }
                // nearest points of the limb's bone and the box, by turns
                let ab = l.b - l.a;
                let mut on_box = p.center;
                let mut on_bone = l.a;
                for _ in 0..3 {
                    on_bone = l.a + ab * ((on_box - l.a).dot(ab) / ab.length_squared().max(1e-6)).clamp(0.0, 1.0);
                    let q = p.rotation.inverse() * (on_bone - p.center);
                    on_box = p.center + p.rotation * q.clamp(-p.half, p.half);
                }
                let gap = on_box - on_bone;
                let depth = l.radius - gap.length();
                if depth <= 0.0 {
                    continue;
                }
                let away = (p.center - on_bone).normalize_or(Vec3::Z);
                let way = (velocity.normalize_or_zero() * 1.5 + away).normalize_or(away);
                if depth > 0.16 {
                    torn.push(i as u32);
                } else {
                    // it presses as hard as the part's own joints can take, not harder
                    let hold: f32 = self.links_of(i as u32).map(|k| self.joints[k as usize].shear).sum();
                    self.push(i as u32, way * (hold.min(4.0e6) * 1.2 * (depth / 0.1).min(1.0)));
                }
            }
        }
        // what the limb is deep inside of has broken, however strong it was
        for i in torn {
            if self.body_of[i as usize] != 0 || self.gone[i as usize] {
                continue;
            }
            if self.node[i as usize] == NONE {
                self.tear(i);
            } else {
                let cut: Vec<u32> = self.links_of(i).filter(|&k| self.joint_spring[k as usize] != NONE).collect();
                for k in cut {
                    self.kill_joint(k);
                }
                self.split(0);
            }
        }
    }

    /// Forces that touching pieces put on each other in the last step.
    fn read_contacts(&mut self) {
        let dt = self.solver.dt;
        let pairs: Vec<_> = self.world.contact_pairs().collect();
        let id = |h| self.world.colliders.get(h).map_or(0, |c| c.user_data as u32);
        let found: Vec<(u32, u32, Vec3)> = pairs
            .into_par_iter()
            .with_min_len(1024)
            .filter_map(|c| {
                // wood and plaster give: a blow lasts longer than one step
                let f = c.total_impulse() * (BLUNT / dt);
                (f.length_squared() >= 100.0).then(|| (id(c.collider1), id(c.collider2), f))
            })
            .collect();
        for (a, b, f) in found {
            for (i, f) in [(a, -f), (b, f)] {
                if i > 0 {
                    self.push(i - 1, f);
                }
            }
            let hard = f.length();
            for i in [a, b] {
                if i > 0 && self.crumbles(i - 1, hard) {
                    self.shatter(i - 1);
                }
            }
            // both are 0 when a piece on the ground was taken away in this very step
            if hard > 3000.0 && a + b > 0 && self.events.len() < 4000 {
                let i = if a > 0 { a - 1 } else { b - 1 } as usize;
                let fast = |i: u32| if i > 0 { self.bodies[self.body_of[i as usize - 1] as usize].as_ref().map_or(Vec3::ZERO, |b| b.prior) } else { Vec3::ZERO };
                let velocity = if a > 0 { fast(a) - fast(b) } else { fast(b) };
                let speed = velocity.dot(f).abs() / hard;
                self.events.push(Event::Impact { at: self.parts[i].center, material: self.rest[i].material, force: hard, velocity, mass: hard * dt / BLUNT / speed.max(0.5) });
            }
        }
    }

    /// Moves everything one time step on. `shake` is the acceleration of the ground.
    pub fn step(&mut self, shake: Vec3) {
        let clock = std::time::Instant::now();
        self.events.clear();
        self.tally = Tally::default();
        self.read_contacts();
        self.limbs_push();
        // glass and boards that are hit, and what passes through them to the structure
        let mut load: Vec<(u32, Vec3, Vec3)> = Vec::new();
        let hits: Vec<(u32, Vec3, Vec3)> = self.touched.iter().filter(|&&i| !self.gone[i as usize]).map(|&i| (i, self.contact[i as usize], std::mem::take(&mut self.pressed[i as usize]))).collect();
        self.buckle(&hits);
        for i in std::mem::take(&mut self.touched) {
            let f = std::mem::take(&mut self.contact[i as usize]);
            if self.gone[i as usize] {
                continue;
            }
            self.shed(i, f.length());
            self.pass_on(i, f, &mut load);
        }
        self.structure(&load, shake);
        self.let_go();
        self.pieces_break(&load);
        self.sag();
        self.steps += 1;
        // found on a core of its own and heeded half a second later, always at the same step
        if self.steps.is_multiple_of(60) && self.bodies.len() > 1 {
            let heap = self.heap();
            self.adrift = Some(if cfg!(target_arch = "wasm32") {
                let found = heap.adrift();
                Box::new(|| found)
            } else {
                let search = std::thread::spawn(move || heap.adrift());
                Box::new(|| search.join().unwrap_or_default())
            });
        }
        if self.steps % 60 == 30
            && let Some(found) = self.adrift.take()
        {
            self.drop_floating(&found());
        }
        self.tally.structure_ms = clock.elapsed().as_secs_f32() * 1000.0;
        let clock = std::time::Instant::now();
        self.world.gravity = Vec3::NEG_Z * G - shake;
        if shake != Vec3::ZERO {
            self.stir(Vec3::splat(-1.0e4), Vec3::splat(1.0e4));
            self.world.wake_up_all(false);
        }
        // what flies meets the big pieces where their speed takes them in this step, so that neither
        // has to wait for the other and no core is idle
        let mut bits = self.bits(shake);
        let (world, rest, mass) = (&mut self.world, &self.rest, &self.mass);
        let ((), flown) = rayon::join(|| world.step(), || bits.fly(rest, mass));
        self.grid = bits.grid;
        for id in 1..self.bodies.len() {
            let Some(b) = &self.bodies[id] else { continue };
            if b.parts.iter().all(|&i| self.gone[i as usize]) {
                // nothing left of it but dust
                if b.chip.is_none() {
                    self.world.remove_body(b.handle);
                }
                self.bodies[id] = None;
                continue;
            }
            self.tally.loose_bodies += 1;
            if b.chip.is_some() {
                continue;
            }
            let rb = &self.world.bodies[b.handle];
            if b.settled || rb.is_sleeping() {
                continue;
            }
            self.tally.awake += 1;
            let c = rb.center_of_mass();
            let ground = self.ground.height(c.x, c.y);
            if c.z < ground - 0.25 && c.z < self.ground.lowest_near(c.x, c.y) - 0.25 {
                // slipped through the lawn: put it back on top
                let up = Vec3::Z * (ground + 0.2 - c.z);
                let handle = b.handle;
                let rb = &mut self.world.bodies[handle];
                let p = *rb.position();
                rb.set_position(r3d::Pose::from_parts(p.translation + up, p.rotation), true);
                rb.set_linvel(Vec3::ZERO, true);
                continue;
            }
            if rb.linvel().length_squared() > self.fastest * self.fastest {
                // squeezed out from between two big things, like a wet bar of soap
                let v = rb.linvel().clamp_length_max(self.fastest * 0.6);
                self.world.bodies[b.handle].set_linvel(v, true);
            }
            let struck = shake != Vec3::ZERO || self.limbs.iter().any(|(l, _)| near(l, c));
            // a lump that wakes up wedged between others can be flung a metre in one step: it is
            // put back and may only creep out
            let rb = &self.world.bodies[b.handle];
            let dt = self.solver.dt;
            let (q0, t0) = b.place;
            let mid = rb.position().rotation.inverse() * (c - rb.position().translation);
            let from = q0 * mid + t0;
            let far = b.before.length() * 1.2 + SHOVE;
            let handle = b.handle;
            if !struck && c.distance_squared(from) > (far * dt).powi(2) {
                let v = rb.linvel().clamp_length_max(far * 0.5);
                let rb = &mut self.world.bodies[handle];
                rb.set_position(r3d::Pose::from_parts(t0 + v * dt, q0), true);
                rb.set_linvel(v, true);
            }
            // a blow from a limb throws things up; what falls on a heap or wakes in it must not leap
            let v = self.world.bodies[b.handle].linvel();
            // the heavier it is, the less
            let light = (HEAVY / self.world.bodies[b.handle].mass().max(HEAVY)).cbrt();
            let most = b.before.z.max(b.before.length() * BOUNCE * light).max(HOP * light);
            if v.z > most && !struck {
                self.world.bodies[b.handle].set_linvel(v.with_z(most), true);
            }
            // nor may the rubble that it sank into lift it out again
            let rb = &mut self.world.bodies[handle];
            let rise = rb.center_of_mass().z - from.z - v.z.clamp(0.0, most.max(0.0)) * dt;
            if light < 0.5 && rise > 0.0 && !struck {
                let p = *rb.position();
                rb.set_position(r3d::Pose::from_parts(p.translation - Vec3::Z * rise, p.rotation), true);
            }
            let rb = &self.world.bodies[b.handle];
            let (q, t) = (rb.position().rotation, rb.position().translation);
            let (mut sunk, mut arm) = (0.0f32, 0.0f32);
            if b.faced {
                self.jolt(id);
            }
            let Some(b) = &self.bodies[id] else { continue };
            for &i in &b.parts {
                let (r, p) = (&self.rest[i as usize], &mut self.parts[i as usize]);
                p.center = q * r.center + t;
                p.rotation = q * r.rotation;
                self.changed[i as usize] = true;
                arm = arm.max(r.half.max_element());
                if b.parts.len() > 1 {
                    arm = arm.max(p.center.distance(c));
                }
                let deep = self.ground.height(p.center.x, p.center.y) - p.center.z;
                if deep > sunk.max(0.4) {
                    sunk = sunk.max(self.ground.lowest_near(p.center.x, p.center.y) - p.center.z);
                }
            }
            let spin = self.world.bodies[b.handle].angvel();
            if spin.length() * arm > self.fastest * 0.6 {
                self.world.bodies[b.handle].set_angvel(spin.clamp_length_max(self.fastest * 0.6 / arm), true);
            }
            if sunk > 0.4 {
                // one end of something long, such as a run of wire, was pressed into the lawn: it
                // comes up again bit by bit
                let rb = &mut self.world.bodies[b.handle];
                rb.set_position(r3d::Pose::from_parts(t + Vec3::Z * (sunk - 0.2).min(LIFT), q), true);
                let v = rb.linvel();
                rb.set_linvel(v.with_z(v.z.max(0.0)), true);
            }
            if let Some(b) = &mut self.bodies[id] {
                let rb = &self.world.bodies[b.handle];
                b.prior = std::mem::replace(&mut b.before, rb.linvel());
                b.place = (rb.position().rotation, rb.position().translation);
                if b.lies(q * mid + t, q, rb.mass(), dt) && shake == Vec3::ZERO {
                    b.settled = true;
                    self.world.bodies[b.handle].set_body_type(r3d::RigidBodyType::Fixed, false);
                    // the next small bits land on it, and a heap grows
                    for &i in &b.parts {
                        if let Some(c) = self.collider[i as usize].and_then(|c| self.world.colliders.get_mut(c)) {
                            c.set_collision_groups(r3d::InteractionGroups::new(BIG, BIG | SMALL, Default::default()));
                        }
                    }
                }
            }
        }
        self.land_bits(flown, shake);
        self.drop_shaken();
        self.tally.pieces_ms = clock.elapsed().as_secs_f32() * 1000.0;
        self.tally.standing_parts = self.body_of.iter().zip(&self.gone).filter(|(b, g)| **b == 0 && !**g).count();
    }

    /// Single bricks and other bits, each by itself.
    /// The bits in flight and all that they can meet, for [`Bits::fly`].
    fn bits(&mut self, shake: Vec3) -> Bits {
        let mut flying: Vec<(u32, u32, Chip)> = Vec::new();
        for (id, b) in self.bodies.iter().enumerate() {
            if let Some(b) = b
                && let (Some(c), Some(&i)) = (b.chip, b.parts.first())
                && !b.settled
                && !self.gone[i as usize]
            {
                flying.push((id as u32, i, c));
            }
        }
        self.tally.awake += flying.len();
        let mut bits = Bits { flying, grid: std::mem::take(&mut self.grid), solids: Vec::new(), limbs: Vec::new(), ground: self.ground.clone(), top: self.top, pull: Vec3::NEG_Z * G - shake, dt: self.solver.dt, fastest: self.fastest };
        if bits.flying.is_empty() {
            return bits;
        }
        let dt = bits.dt;
        let still = (Vec3::ZERO, Vec3::ZERO, Vec3::ZERO);
        let ways: Vec<(Vec3, Vec3, Vec3)> = self
            .bodies
            .iter()
            .map(|b| match b {
                Some(b) if b.chip.is_none() && !b.settled => {
                    let rb = &self.world.bodies[b.handle];
                    // a piece made in this very step has no middle yet
                    let mid = if rb.mass() > 0.0 { rb.center_of_mass() } else { b.parts.iter().map(|&i| self.parts[i as usize].center).sum::<Vec3>() / b.parts.len().max(1) as f32 };
                    (rb.linvel(), rb.angvel(), mid)
                }
                _ => still,
            })
            .collect();
        bits.solids = (0..self.parts.len())
            .into_par_iter()
            .with_min_len(1024)
            .filter(|&i| self.collider[i].is_some() && !self.gone[i])
            .map(|i| {
                let p = &self.parts[i];
                let (v, w, mid) = ways[self.body_of[i] as usize];
                let center = p.center + (v + w.cross(p.center - mid)) * dt;
                Solid { center, axes: bevy_math::Mat3::from_quat(p.rotation), half: core_of(p.half), v, w, mid: mid + v * dt, part: i as u32 }
            })
            .collect();
        bits.solids.extend(self.blocks.iter().map(|&(center, half)| Solid { center, axes: bevy_math::Mat3::IDENTITY, half, v: Vec3::ZERO, w: Vec3::ZERO, mid: center, part: NONE }));
        bits.limbs = self.limbs.iter().map(|(l, h)| (*l, self.world.bodies[*h].linvel())).collect();
        bits
    }

    /// Puts the bits where they flew, and passes on what they hit.
    fn land_bits(&mut self, flown: Vec<Flown>, shake: Vec3) {
        for Flown { body: id, part: i, chip: c, before, knock } in flown {
            let k = i as usize;
            (self.parts[k].center, self.parts[k].rotation) = (c.center, c.rotation);
            self.changed[k] = true;
            if let Some(b) = &mut self.bodies[id as usize] {
                b.chip = Some(c);
                if b.lies(c.center, c.rotation, self.mass[k], self.solver.dt) && shake == Vec3::ZERO {
                    b.settled = true;
                    b.chip = Some(Chip { v: Vec3::ZERO, w: Vec3::ZERO, ..c });
                    // the next bits land on it, and a heap grows
                    let shape = soft_collider(&self.parts[k], self.mass[k], i, false);
                    self.collider[k] = Some(self.world.insert_collider(shape, None));
                }
            }
            let Some(knock) = knock else { continue };
            let push = knock.push * (BLUNT / self.solver.dt);
            let hard = push.length();
            if hard < 100.0 {
                continue;
            }
            if knock.on != NONE {
                self.push(knock.on, push);
            }
            if hard > 3000.0 && self.events.len() < 4000 {
                self.events.push(Event::Impact { at: c.center, material: self.rest[k].material, force: hard, velocity: before, mass: self.mass[k] });
            }
            if self.shatters(i) && hard > 350.0 || self.crumbles(i, hard) {
                self.shatter(i);
            }
        }
    }

    /// Finds what a falling piece loses of its bricks and slates by landing or tumbling.
    fn jolt(&mut self, id: usize) {
        let Some(b) = &mut self.bodies[id] else { return };
        let rb = &self.world.bodies[b.handle];
        let (v, w) = (rb.linvel(), rb.angvel());
        let (dv, dw) = (v - b.was.0, w - b.was.1);
        b.was = (v, w);
        if dv.length_squared() < 0.16 && dw.length_squared() < 0.25 && w.length_squared() < 9.0 {
            return;
        }
        let com = rb.center_of_mass();
        for &g in &b.parts {
            let k = g as usize;
            if self.rest[k].kind != PartKind::Facing || self.host[k] == NONE || self.gone[k] || self.leaving[k] {
                continue;
            }
            let r = self.parts[k].center - com;
            let pull = (dv + dw.cross(r)).length() * BLUNT / self.solver.dt + w.cross(w.cross(r)).length();
            if self.mass[k] * pull > self.joints[self.host_joint[k] as usize].shear * PEELED {
                self.leaving[k] = true;
                self.shaken.push_back(g);
            }
        }
    }

    fn drop_shaken(&mut self) {
        let mut left = if self.tally.awake > BUSY { 0 } else { DROPS };
        while left > 0 {
            let Some(g) = self.shaken.pop_front() else { break };
            let k = g as usize;
            // it may have left on its own, or be buried by now
            let resting = self.bodies[self.body_of[k] as usize].as_ref().is_none_or(|b| b.settled);
            if !self.gone[k] && self.host[k] != NONE && !resting {
                self.tear(g);
                left -= 1;
            }
        }
    }

    /// Bricks, slates and panes jump off a part that takes a blow, the badly bedded ones first.
    fn shed(&mut self, i: u32, blow: f32) {
        let off: Vec<u32> = self.guests[i as usize]
            .iter()
            .copied()
            .filter(|&g| {
                self.rest[g as usize].kind == PartKind::Facing && blow * 0.12 > self.joints[self.host_joint[g as usize] as usize].shear
            })
            .collect();
        for g in off {
            if !self.gone[g as usize] {
                self.tear(g);
            }
        }
    }

    /// Follows a push from the part it hits to the structure, breaking fasteners on the way.
    fn pass_on(&mut self, i: u32, f: Vec3, load: &mut Vec<(u32, Vec3, Vec3)>) {
        let hit = self.rest[i as usize].center;
        let (q, _) = self.pose(self.body_of[i as usize]);
        // into the undamaged building's axes
        // a part passes on no more than its own joints can hold; the rest goes into moving it
        let own: f32 = self.links_of(i).map(|k| self.joints[k as usize].shear.max(self.joints[k as usize].compression * 0.02)).sum();
        let mut force = (q.inverse() * f).clamp_length_max(own * 1.3);
        let mut at = i;
        loop {
            if self.shatters(at) && force.length() > 350.0 {
                self.tear(at);
                return;
            }
            if self.node[at as usize] != NONE {
                load.push((at, force, hit));
                return;
            }
            let h = self.host[at as usize];
            if h == NONE {
                return;
            }
            let hold: f32 = self
                .links_of(at)
                .filter(|&k| !self.guests[at as usize].contains(&self.other(k, at)))
                .map(|k| {
                    let j = &self.joints[k as usize];
                    let away = if j.a == at { -j.normal } else { j.normal };
                    let pull = force.normalize_or_zero().dot(away);
                    // pushed against its host it holds until it is crushed
                    if pull < -0.7 { j.compression.min(j.shear * 20.0) } else { j.shear + (j.tension - j.shear) * pull.max(0.0) }
                })
                .sum();
            let size = force.length();
            if size > hold {
                self.tear(at);
                return;
            }
            force *= (hold / size.max(1.0)).min(1.0);
            at = h;
        }
    }

    /// The standing building under its weight, the pushes and the shaking ground.
    fn structure(&mut self, pushes: &[(u32, Vec3, Vec3)], shake: Vec3) {
        let moved = shake != Vec3::ZERO
            || pushes.iter().any(|&(i, _, _)| self.body_of[i as usize] == 0);
        if moved {
            self.quiet = 0;
        }
        self.quiet += 1;
        // Skip cloning gravity_load entirely when quiet and unshaken!
        if (self.standing.0.is_empty() || self.quiet > 40) && shake == Vec3::ZERO {
            return;
        }
        self.load_buf.clear();
        self.load_buf.extend_from_slice(&self.gravity_load);
        for &(i, f, at) in pushes {
            if self.body_of[i as usize] == 0 {
                let l = &mut self.load_buf[self.node[i as usize] as usize];
                l.t += f;
                l.r += (at - self.rest[i as usize].center).cross(f);
            }
        }
        if shake != Vec3::ZERO {
            for (l, n) in self.load_buf.iter_mut().zip(&self.solver.nodes) {
                l.t -= shake * n.mass;
            }
            self.shake_loose(shake);
        }
        if self.quiet > 40 || self.standing.0.is_empty() {
            return;
        }
        let mut load = std::mem::take(&mut self.load_buf);
        self.solver.begin();
        for round in 0..3 {
            // later rounds find the new balance after a break, still in the same moment
            let (nodes, springs) = std::mem::take(&mut self.standing);
            self.solver.solve(&nodes, &springs, &load, 1.0, true, if round == 0 { 24 } else { 12 }, 2.0e-3);
            let broke = self.break_springs(&springs, true);
            self.standing = (nodes, springs);
            if !broke {
                break;
            }
            self.quiet = 0;
            self.split(0);
            for &i in &self.node_part {
                if self.body_of[i as usize] != 0 {
                    load[self.node[i as usize] as usize] = Pair6::default();
                }
            }
        }
        self.load_buf = load;
    }

    /// How far a carrying part is from where it was built.
    fn bent(&self, node: u32) -> Pair6 {
        let (u, s) = (self.solver.u[node as usize], self.settled_by[node as usize]);
        Pair6 { t: u.t - s.t, r: u.r - s.r }
    }

    /// The structure's arithmetic is for small bends. What hangs by its last nails and swings
    /// out further than that comes off as one piece, or it would stretch like rubber.
    fn let_go(&mut self) {
        let mut cut = Vec::new();
        let far = |s: &Self, n: u32| {
            let u = s.bent(n);
            u.r.length_squared() > SWING * SWING || u.t.length_squared() > STRAY * STRAY
        };
        for &s in &self.standing.1 {
            let j = &self.solver.springs[s as usize];
            if !j.broken && far(self, j.a) != (j.b != GROUND && far(self, j.b)) {
                cut.push(self.spring_joint[s as usize]);
            }
        }
        if !cut.is_empty() {
            for k in cut {
                self.kill_joint(k);
            }
            self.quiet = 0;
            self.split(0);
        }
    }

    /// Wakes pieces that came to rest on something that has left since, or beside their balance.
    fn drop_floating(&mut self, adrift: &[u32]) {
        for &id in adrift {
            // it may have broken or been struck since
            if self.bodies[id as usize].is_some() && self.rests(id) {
                self.wake(id as usize);
            }
        }
    }

    /// How everything lies now, to find out in peace what floats.
    fn heap(&self) -> Heap {
        // slabs and beams would fill hundreds of cells made for bricks
        let across: f32 = self.rest.iter().map(|p| p.half.max_element()).sum();
        let rests: Vec<bool> = (0..self.bodies.len() as u32).map(|id| self.rests(id)).collect();
        let lumps = self
            .parts
            .par_iter()
            .enumerate()
            .filter(|(i, _)| !self.gone[*i])
            .map(|(i, p)| {
                let (reach, body) = (p.reach(), self.body_of[i]);
                Lump {
                    at: p.center,
                    reach,
                    mass: self.mass[i],
                    body,
                    low: p.center.z - reach.z < self.ground.height(p.center.x, p.center.y) + 0.12,
                    firm: body == 0 && !flimsy(p),
                }
            })
            .collect();
        Heap { cell: (across / self.rest.len().max(1) as f32).clamp(0.4, 4.0), lumps, rests }
    }

    /// Moves what still stands to where the structure has bent to.
    fn sag(&mut self) {
        if self.quiet > 40 {
            return;
        }
        for i in 0..self.rest.len() {
            if self.body_of[i] != 0 || self.gone[i] {
                continue;
            }
            let root = self.root(i as u32);
            let n = self.node[root as usize];
            if n == NONE {
                continue;
            }
            let u = self.bent(n);
            let at = self.rest[i].center + u.t + u.r.cross(self.rest[i].center - self.rest[root as usize].center);
            if at.distance_squared(self.parts[i].center) > 1.0e-6 {
                self.parts[i].center = at;
                self.parts[i].rotation = (Quat::from_scaled_axis(u.r) * self.rest[i].rotation).normalize();
                self.changed[i] = true;
            }
        }
    }

    /// Breaks the springs that are over their strength: the worst of each neighbourhood, or only
    /// the worst of all, so that a loose piece cracks in two instead of into dust.
    fn break_springs(&mut self, springs: &[u32], standing: bool) -> bool {
        let over: Vec<(u32, f32)> = springs
            .iter()
            .filter_map(|&s| {
                let r = self.solver.strain(s);
                self.tally.strain = self.tally.strain.max(r);
                (r > 1.0).then_some((s, r))
            })
            .collect();
        if over.is_empty() {
            return false;
        }
        let n_nodes = self.node_part.len();
        if self.worst_stamp.len() < n_nodes {
            self.worst_stamp.resize(n_nodes, 0);
            self.worst_val.resize(n_nodes, 0.0);
        }
        let ws = self.next_stamp();
        for &(s, r) in &over {
            let j = &self.solver.springs[s as usize];
            for n in [j.a, j.b] {
                if n == GROUND {
                    continue;
                }
                let ni = n as usize;
                if self.worst_stamp[ni] != ws {
                    self.worst_stamp[ni] = ws;
                    self.worst_val[ni] = r;
                } else {
                    self.worst_val[ni] = self.worst_val[ni].max(r);
                }
            }
        }
        let most = over.iter().map(|o| o.1).fold(0.0, f32::max);
        let mut any = false;
        for (s, r) in over {
            let j = &self.solver.springs[s as usize];
            let wa = if self.worst_stamp[j.a as usize] == ws { self.worst_val[j.a as usize] } else { 0.0 };
            let wb = if j.b == GROUND || self.worst_stamp[j.b as usize] != ws { 0.0 } else { self.worst_val[j.b as usize] };
            let near = wa.max(wb);
            let top = if standing { near } else { most * 1.2 };
            if standing && !self.solver.bend(s, r) {
                self.quiet = 0;
                continue;
            }
            // a loose piece has no time to sag; its joints soak up the blow instead
            if !standing && r < 1.0 + self.solver.springs[s as usize].ductile * 120.0 {
                continue;
            }
            if r > 0.6 * top {
                self.kill_joint(self.spring_joint[s as usize]);
                any = true;
            }
        }
        any
    }

    /// Finds which parts of a piece no longer hang together and lets them go.
    fn split(&mut self, body: u32) {
        let nodes: Vec<u32> = if body == 0 {
            self.standing.0.iter().map(|&n| self.node_part[n as usize]).collect()
        } else {
            let Some(b) = &self.bodies[body as usize] else { return };
            b.parts.iter().copied().filter(|&i| self.node[i as usize] != NONE).collect()
        };
        let visited = self.next_stamp();
        let mut groups: Vec<(Vec<u32>, bool)> = Vec::new();
        let mut stack = Vec::new();
        for &i in &nodes {
            if self.mark[i as usize] == visited {
                continue;
            }
            let (mut set, mut ground) = (Vec::new(), false);
            self.mark[i as usize] = visited;
            stack.push(i);
            while let Some(p) = stack.pop() {
                set.push(p);
                let l0 = self.start[p as usize] as usize;
                let l1 = self.start[p as usize + 1] as usize;
                for &k in &self.links[l0..l1] {
                    if self.joint_dead[k as usize] || self.joint_spring[k as usize] == NONE {
                        continue;
                    }
                    let j = &self.joints[k as usize];
                    let o = if j.a == p { j.b } else { j.a };
                    if o == GROUND {
                        ground = true;
                    } else if self.mark[o as usize] != visited {
                        self.mark[o as usize] = visited;
                        stack.push(o);
                    }
                }
            }
            groups.push((set, ground));
        }
        // a loose piece keeps its largest part
        let keep = if body == 0 { None } else { (0..groups.len()).max_by_key(|&g| groups[g].0.len()) };
        let mut free = Vec::new();
        for (g, (set, ground)) in groups.into_iter().enumerate() {
            if ground || Some(g) == keep {
                continue;
            }
            let mut all = Vec::new();
            for &p in &set {
                self.family(p, &mut all);
            }
            free.push(all);
        }
        let some = !free.is_empty();
        for all in free {
            // hanging parts that bridge the crack tear on the weaker side
            self.cut_out(&all);
            self.release_with_loose(all, body);
        }
        if body == 0 {
            let on = |s: &Self, n: u32| s.body_of[s.node_part[n as usize] as usize] == 0;
            let nodes: Vec<u32> = self.standing.0.iter().copied().filter(|&n| on(self, n)).collect();
            let springs = self
                .standing
                .1
                .iter()
                .copied()
                .filter(|&s| !self.solver.springs[s as usize].broken && on(self, self.solver.springs[s as usize].a))
                .collect();
            self.standing = (nodes, springs);
        } else if some {
            let on = |s: &Self, i: u32| s.body_of[i as usize] == body;
            let Some(b) = &self.bodies[body as usize] else { return };
            let left: Vec<u32> = b.parts.iter().copied().filter(|&i| on(self, i)).collect();
            if let Some(b) = &mut self.bodies[body as usize] {
                b.parts = left;
                b.proved = 0.0;
            }
        }
    }

    /// Releases a piece; what only stood on it goes its own way.
    fn release_with_loose(&mut self, all: Vec<u32>, from: u32) {
        let mut free: Vec<Vec<u32>> = Vec::new();
        for &i in &all {
            let k = self.host_joint[i as usize];
            if self.host[i as usize] != NONE && !self.gone[i as usize] && self.joints[k as usize].kind == JointKind::Rest {
                let mut own = Vec::new();
                let h = self.host[i as usize];
                self.family(i, &mut own);
                self.guests[h as usize].retain(|&g| g != i);
                self.host[i as usize] = NONE;
                self.cut_out(&own);
                free.push(own);
            }
        }
        let away_s = self.next_stamp();
        for own in &free {
            for &i in own {
                self.mark[i as usize] = away_s;
            }
        }
        self.release(all.into_iter().filter(|&i| self.mark[i as usize] != away_s && !self.gone[i as usize]).collect(), from);
        let done_s = self.next_stamp();
        for own in free {
            let mut keep = Vec::with_capacity(own.len());
            for i in own {
                if !self.gone[i as usize] && self.mark[i as usize] != done_s {
                    self.mark[i as usize] = done_s;
                    keep.push(i);
                }
            }
            self.release(keep, from);
        }
    }

    /// Things that only stand somewhere slide when the ground jerks away under them.
    fn shake_loose(&mut self, shake: Vec3) {
        let side = shake.truncate().length();
        if side < 1.5 {
            return;
        }
        let mut free = Vec::new();
        for i in 0..self.rest.len() as u32 {
            let k = i as usize;
            let h = self.host_joint[k];
            if self.body_of[k] != 0 || self.gone[k] || h == NONE || self.host[k] == NONE || self.joints[h as usize].kind != JointKind::Rest {
                continue;
            }
            // tall things tip early, heavy flat ones slide late
            let p = &self.rest[k];
            let slip = 3.0 + 3.0 * (p.board.seed % 97) as f32 / 97.0;
            if side > slip.min(G * p.half.truncate().min_element() / p.half.z.max(0.01) + 1.0) {
                free.push(i);
            }
        }
        for i in free {
            if self.body_of[i as usize] == 0 && !self.gone[i as usize] {
                self.tear(i);
            }
        }
    }

    /// Loose pieces that hit something hard break where the blow is too much.
    fn pieces_break(&mut self, pushes: &[(u32, Vec3, Vec3)]) {
        let mut by_body: std::collections::BTreeMap<u32, Vec<usize>> = std::collections::BTreeMap::new();
        for (n, p) in pushes.iter().enumerate() {
            let b = self.body_of[p.0 as usize];
            if b != 0 {
                by_body.entry(b).or_default().push(n);
            }
        }
        let mut load = vec![Pair6::default(); 0];
        for (body, hits) in by_body {
            let Some(b) = &self.bodies[body as usize] else { continue };
            let total: f32 = hits.iter().map(|&h| pushes[h].1.length()).sum();
            if total < b.proved * 1.15 {
                continue;
            }
            let nodes: Vec<u32> = b.parts.iter().map(|&i| self.node[i as usize]).filter(|&n| n != NONE).collect();
            if nodes.len() < 2 {
                continue;
            }
            if load.is_empty() {
                load = vec![Pair6::default(); self.node_part.len()];
            }
            let mut springs = Vec::new();
            for &n in &nodes {
                load[n as usize] = Pair6::default();
                self.solver.u[n as usize] = Pair6::default();
                let p = self.node_part[n as usize];
                springs.extend(self.links_of(p).filter(|&k| self.joints[k as usize].a == p).map(|k| self.joint_spring[k as usize]).filter(|&s| s != NONE));
            }
            for h in hits {
                let (i, f, at) = pushes[h];
                if self.body_of[i as usize] != body {
                    continue;
                }
                let l = &mut load[self.node[i as usize] as usize];
                l.t += f;
                l.r += (at - self.rest[i as usize].center).cross(f);
            }
            self.solver.solve(&nodes, &springs, &load, 1.0, false, 16, 1.0e-2);
            let strain = self.tally.strain;
            if self.break_springs(&springs, false) {
                self.split(body);
            } else if let Some(b) = &mut self.bodies[body as usize] {
                b.proved = total;
            }
            self.tally.strain = strain;
        }
    }

    /// Parts to draw again since the last call.
    pub fn take_changed(&mut self) -> Vec<u32> {
        let mut out = Vec::new();
        for (i, c) in self.changed.iter_mut().enumerate() {
            if std::mem::take(c) {
                out.push(i as u32);
            }
        }
        out
    }

    /// Parts that more than one loose piece claims to carry.
    #[cfg(all(test, feature = "brickwork"))]
    pub(crate) fn shared_parts(&self) -> usize {
        let mut seen = std::collections::HashSet::new();
        self.bodies.iter().flatten().flat_map(|b| &b.parts).filter(|&&i| !seen.insert(i)).count()
    }

    /// True while a part still belongs to the standing building.
    #[must_use]
    pub fn stands(&self, part: u32) -> bool {
        self.body_of[part as usize] == 0 && !self.gone[part as usize]
    }

    /// How fast a part moves.
    #[must_use]
    pub fn velocity(&self, part: u32) -> Vec3 {
        self.velocity_at(self.body_of[part as usize], self.parts[part as usize].center)
    }
}
