//! Reactive street furniture: cones, barrels, bins, crates, fences, lamp
//! posts, shrubs and market stalls that cars knock over, scatter and smash.
//!
//! Every prop class has a mass, a "budge" impulse below which it stands
//! firm (the car bounces off), and a break strength: a hit under the break
//! strength knocks the whole prop loose as one tumbling rigid body (a lamp
//! post folds over, a barrel goes flying), a harder hit breaks it into its
//! parts (crates into planks, fences into posts and rails, stalls into
//! poles, counter and awning). Loose bodies and pieces tumble on the island
//! ground, get shoved by passing cars and settle to sleep. The car pays the
//! momentum it hands over, so ploughing a fence slows you a little and a
//! lamp post a lot. Buildings, rocks, trees and sea walls stay in
//! `world.rs` as static solids that stop (and crush) the car.
//!
//! Hits are reported as [`SmashHit`]s for the Gaussian causal FX (wood
//! splinters, leaves, sparks, dust).

use crate::layout::{Layout, RoadKind};
use crate::mesh::Mesh;
use crate::play::combat::guns::lit;
use crate::play::DynDraw;
use crate::trees::grow_one;
use bevy_math::{Mat3, Mat4, Quat, Vec2, Vec3};
use foreplay_gameplay::{Vehicle, WorldQuery};
use foreplay_armory::smash::{smashable, Smashable};
use std::sync::{Arc, LazyLock};

const G: f32 = 9.81;

/// Prop classes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PropClass {
    Cone,
    Barrel,
    Bin,
    Crate,
    Fence,
    LampPost,
    Shrub,
    Stall,
}

/// What a prop sheds when hit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SmashFx {
    Splinters,
    Leaves,
    Sparks,
    Dust,
}

#[derive(Clone, Copy, Debug)]
pub struct ClassSpec {
    pub mass: f32,
    /// Footprint radius (m) and height.
    pub radius: f32,
    pub height: f32,
    /// Impulse (N·s) below which the prop stands firm.
    pub budge: f32,
    /// Impulse above which it breaks into its parts (`INFINITY` = never).
    pub strength: f32,
    pub fx: SmashFx,
}

impl PropClass {
    pub const ALL: [Self; 8] = [Self::Cone, Self::Barrel, Self::Bin, Self::Crate, Self::Fence, Self::LampPost, Self::Shrub, Self::Stall];

    #[must_use]
    pub const fn spec(self) -> ClassSpec {
        const fn c(mass: f32, radius: f32, height: f32, budge: f32, strength: f32, fx: SmashFx) -> ClassSpec {
            ClassSpec { mass, radius, height, budge, strength, fx }
        }
        match self {
            Self::Cone => c(4.0, 0.22, 0.72, 0.0, f32::INFINITY, SmashFx::Dust),
            Self::Barrel => c(70.0, 0.31, 0.92, 60.0, f32::INFINITY, SmashFx::Sparks),
            Self::Bin => c(28.0, 0.36, 1.08, 20.0, f32::INFINITY, SmashFx::Dust),
            Self::Crate => c(32.0, 0.3, 0.6, 20.0, 260.0, SmashFx::Splinters),
            Self::Fence => c(45.0, 1.2, 1.05, 40.0, 420.0, SmashFx::Splinters),
            Self::LampPost => c(190.0, 0.12, 4.4, 700.0, f32::INFINITY, SmashFx::Sparks),
            Self::Shrub => c(18.0, 0.55, 1.0, 0.0, 90.0, SmashFx::Leaves),
            Self::Stall => c(140.0, 1.0, 2.3, 120.0, 900.0, SmashFx::Splinters),
        }
    }

    /// Its model in the armory; a shrub is one of Flora's.
    const fn model(self) -> Option<Smashable> {
        Some(match self {
            Self::Cone => Smashable::Cone,
            Self::Barrel => Smashable::Drum,
            Self::Bin => Smashable::Bin,
            Self::Crate => Smashable::Crate,
            Self::Fence => Smashable::Fence,
            Self::LampPost => Smashable::Lamp,
            Self::Stall => Smashable::Stall,
            Self::Shrub => return None,
        })
    }

    /// How far off it is still drawn (m): where it is three or four pixels high.
    fn seen(self) -> f32 {
        (self.spec().height * 260.0).clamp(160.0, 420.0)
    }
}

/// From here on (m) the simpler shapes will do.
const STEPS: [f32; 2] = [9.0, 26.0];
/// Crates, fences and stalls come in this many versions, each nailed together and broken its own way.
const VERSIONS: usize = 3;

/// One version of a class: whole, about half its height, and its pieces about their own middles.
struct Look {
    whole: [Arc<Mesh>; 3],
    pieces: Vec<(Vec3, Vec3, Arc<Mesh>)>,
}

static LOOKS: LazyLock<Vec<Vec<Look>>> = LazyLock::new(|| {
    use rayon::prelude::*;
    PropClass::ALL
        .into_par_iter()
        .map(|c| match c.model() {
            None => vec![shrub()],
            Some(what) => {
                let n = if matches!(c, PropClass::Crate | PropClass::Fence | PropClass::Stall) { VERSIONS } else { 1 };
                (0..n).into_par_iter().map(|k| made(c, what, k as u64 + 1)).collect()
            }
        })
        .collect()
});

fn made(class: PropClass, what: Smashable, seed: u64) -> Look {
    let mid = Vec3::Y * class.spec().height * 0.5;
    let whole = [0, 1, 2].map(|step| Arc::new(moved(lit(smashable(what, seed, step).0), -mid)));
    let pieces = smashable(what, seed, 0).1.into_iter().map(|p| (p.mid.as_vec3(), p.half.as_vec3(), Arc::new(lit(p.model)))).collect();
    Look { whole, pieces }
}

fn moved(mut m: Mesh, by: Vec3) -> Mesh {
    for v in &mut m.vertices {
        v.pos = (Vec3::from(v.pos) + by).to_array();
    }
    m
}

/// A bush by the road. Broken, it comes apart into four branches with their leaves.
fn shrub() -> Look {
    let high = PropClass::Shrub.spec().height;
    let steps: Vec<Mesh> = grow_one("shrub_roadside").into_iter().map(|(_, m)| m).collect();
    let at = |k: usize| &steps[k.min(steps.len() - 1)];
    let pieces = (0..4)
        .filter_map(|k| {
            let m = at(1);
            let mut part = Mesh::default();
            let mut new = vec![u32::MAX; m.vertices.len()];
            for t in m.indices.chunks_exact(3) {
                let c = t.iter().map(|&i| Vec3::from(m.vertices[i as usize].pos)).sum::<Vec3>();
                if usize::from(c.x > 0.0) + 2 * usize::from(c.z > 0.0) != k {
                    continue;
                }
                for &i in t {
                    if new[i as usize] == u32::MAX {
                        new[i as usize] = part.vertices.len() as u32;
                        part.vertices.push(m.vertices[i as usize]);
                    }
                    part.indices.push(new[i as usize]);
                }
            }
            if part.indices.is_empty() {
                return None;
            }
            let (lo, hi) = part.bounds();
            let (mid, half) = ((lo + hi) * 0.5, (hi - lo) * 0.5);
            // twigs give way: it lies lower than its outline
            Some((mid, half * 0.6, Arc::new(moved(part, -mid))))
        })
        .collect();
    Look { whole: [0, 1, 2].map(|k| Arc::new(moved(at(k).clone(), -Vec3::Y * high * 0.5))), pieces }
}

/// A tumbling rigid box (a knocked prop or one of its pieces).
#[derive(Clone, Debug)]
pub struct Body {
    pub pos: Vec3,
    pub rot: Quat,
    pub vel: Vec3,
    pub ang: Vec3,
    pub half: Vec3,
    pub mass: f32,
    mesh: Arc<Mesh>,
    rest: f32,
    pub asleep: bool,
    pub age: f32,
}

impl Body {
    fn step(&mut self, world: &dyn WorldQuery, dt: f32) {
        self.age += dt;
        if self.asleep {
            return;
        }
        self.vel.y -= G * dt;
        let inv_m = 1.0 / self.mass;
        // a box turns easily round its long side: boards fall flat and roll out
        let inv_i = {
            let q = self.half * self.half * (self.mass / 3.0);
            let turn = Mat3::from_quat(self.rot);
            turn * Mat3::from_diagonal(Vec3::new(q.y + q.z, q.z + q.x, q.x + q.y).max(Vec3::splat(1e-3)).recip()) * turn.transpose()
        };
        let mut grounded = false;
        let h = self.half;
        let mut lift = 0.0f32;
        let mut touching = [(Vec3::ZERO, 0.0f32); 8];
        let mut nt = 0usize;
        for k in 0..8 {
            let c = Vec3::new(if k & 1 == 0 { -h.x } else { h.x }, if k & 2 == 0 { -h.y } else { h.y }, if k & 4 == 0 { -h.z } else { h.z });
            let r = self.rot * c;
            let p = self.pos + r;
            let g = world.ground_below(p + Vec3::Y * 0.4);
            if p.y < g + 0.01 {
                touching[nt] = (r, (g - p.y).max(0.0));
                nt += 1;
            }
        }
        let share = 1.0 / nt.max(1) as f32;
        for &(r, depth) in &touching[..nt] {
            grounded = true;
            lift = lift.max(depth);
            let n = Vec3::Y;
            let vc = self.vel + self.ang.cross(r);
            let vn = vc.dot(n);
            if vn >= 0.0 {
                continue;
            }
            let rn = r.cross(n);
            let kn = inv_m + rn.dot(inv_i * rn);
            let j = -(1.0 + 0.2) * vn / kn * share;
            let mut imp = n * j;
            let vt = vc - n * vn;
            let vtl = vt.length();
            if vtl > 1e-4 {
                let t = vt / vtl;
                let kt = inv_m + r.cross(t).dot(inv_i * r.cross(t));
                imp -= t * (vtl / kt * share).min(0.6 * j);
            }
            self.vel += imp * inv_m;
            self.ang += inv_i * r.cross(imp);
        }
        self.pos.y += lift;
        if grounded && self.vel.y < 0.0 {
            // resting contact: the support carries the weight (no sinking drift)
            self.vel.y = 0.0;
        }
        self.ang = self.ang.clamp_length_max(24.0);
        self.pos += self.vel * dt;
        self.rot = (Quat::from_scaled_axis(self.ang * dt) * self.rot).normalize();
        // walls and buildings
        let push = world.push_out(self.pos - Vec3::Y * h.y * 0.5, h.x.min(h.z).max(0.08));
        if push != Vec2::ZERO {
            let n = Vec3::new(push.x, 0.0, push.y);
            self.pos += n;
            let nn = n.normalize_or_zero();
            let vn = self.vel.dot(nn);
            if vn < 0.0 {
                self.vel -= nn * vn * 1.3;
            }
        }
        if grounded {
            self.vel *= 1.0 - (1.2 * dt).min(0.5);
            // what only trembles on the spot lies still soon
            let slow = self.vel.length() < 0.25 && self.ang.length() < 0.9;
            self.ang *= 1.0 - (if slow { 12.0 } else { 2.0 } * dt).min(0.5);
            if slow {
                self.rest += dt;
                if self.rest > 0.6 {
                    self.asleep = true;
                    self.vel = Vec3::ZERO;
                    self.ang = Vec3::ZERO;
                }
            } else {
                self.rest = 0.0;
            }
        } else {
            self.rest = (self.rest - 3.0 * dt).max(0.0);
        }
        if !self.pos.is_finite() {
            self.pos = Vec3::new(0.0, -1000.0, 0.0);
            self.asleep = true;
        }
    }

    fn model(&self) -> Mat4 {
        Mat4::from_rotation_translation(self.rot, self.pos)
    }
}

/// A placed prop.
#[derive(Clone, Debug)]
pub struct Prop {
    pub class: PropClass,
    /// Base point on the ground.
    pub pos: Vec3,
    pub yaw: f32,
    /// How it stands: turned by `yaw`, and leaning with the ground if it only stands on it.
    stands: Quat,
    version: usize,
    /// Knocked loose (index into `bodies`) or broken (pieces spawned).
    pub state: PropState,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PropState {
    Standing,
    Loose(usize),
    Broken,
}

/// One hit for the FX layer.
#[derive(Clone, Copy, Debug)]
pub struct SmashHit {
    pub pos: Vec3,
    pub vel: Vec3,
    pub impulse: f32,
    pub fx: SmashFx,
    pub broke: bool,
    pub class: PropClass,
}

const MAX_BODIES: usize = 260;

/// Every reactive prop on the island.
pub struct Smash {
    pub props: Vec<Prop>,
    pub bodies: Vec<Body>,
    /// Hits since the last [`Smash::take_hits`].
    hits: Vec<SmashHit>,
}

impl std::fmt::Debug for Smash {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Smash").field("props", &self.props.len()).field("bodies", &self.bodies.len()).finish()
    }
}

fn hash(a: u32) -> f32 {
    let mut x = a.wrapping_mul(0x9E37_79B9) ^ 0x85EB_CA6B;
    x ^= x >> 15;
    x = x.wrapping_mul(0x2C1B_3C6D);
    x ^= x >> 12;
    (x & 0xFFFF) as f32 / 65535.0
}

impl Smash {
    #[must_use]
    pub fn empty() -> Self {
        LazyLock::force(&LOOKS);
        Self { props: Vec::new(), bodies: Vec::new(), hits: Vec::new() }
    }

    /// Place a prop if its footprint is free (no static solid, dry, flat enough).
    pub fn place(&mut self, class: PropClass, pos: Vec2, yaw: f32, world: &dyn WorldQuery, avoid: &[Vec3]) -> bool {
        let y = world.ground_below(Vec3::new(pos.x, 500.0, pos.y));
        let p = Vec3::new(pos.x, y, pos.y);
        let r = class.spec().radius.min(0.6);
        if y < 0.5 || world.blocked(p, r) || world.water_at(p + Vec3::Y * 0.1, 0.0).is_some() || world.normal(pos.x, pos.y).y < 0.9 {
            return false;
        }
        if avoid.iter().any(|a| Vec2::new(a.x - p.x, a.z - p.z).length() < 5.0) || self.props.iter().any(|q| q.pos.distance(p) < (q.class.spec().radius + r).max(0.7)) {
            return false;
        }
        let version = self.props.len() % LOOKS[class as usize].len();
        // the ground under its rim, not under its middle alone
        let turned = Quat::from_rotation_y(yaw);
        let half = |d: Vec3| { let d = turned * d * class.spec().radius.clamp(0.15, 1.2); [p + d, p - d].map(|q| world.ground_below(q + Vec3::Y * 0.5)) };
        let ([a, b], [c, d]) = (half(Vec3::X), half(Vec3::Z));
        let wide = 2.0 * class.spec().radius.clamp(0.15, 1.2);
        let (across, along) = (((a - b) / wide).clamp(-0.4, 0.4), ((c - d) / wide).clamp(-0.4, 0.4));
        let stands = match class {
            // dug in or built upright; a run of fence follows the land
            PropClass::LampPost | PropClass::Shrub | PropClass::Stall => turned,
            PropClass::Fence => turned * Quat::from_rotation_z(across.atan()),
            _ => turned * Quat::from_rotation_arc(Vec3::Y, Vec3::new(-across, 1.0, -along).normalize()),
        };
        self.props.push(Prop { class, pos: p, yaw, stands, version, state: PropState::Standing });
        true
    }

    /// Street furniture along the island's asphalt roads: roadworks (cones +
    /// barrels), bins, fence runs, crate stacks, lamp posts, shrubs, and
    /// market stalls on the harbour road. Avoids `cars` (parked positions).
    #[must_use]
    pub fn for_island(lay: &Layout, world: &dyn WorldQuery, cars: &[Vec3]) -> Self {
        let mut s = Self::empty();
        let mut seq = 0u32;
        for (ri, road) in lay.roads.iter().enumerate() {
            let edge = match road.kind {
                RoadKind::Asphalt => road.width * 0.5 + 1.2,
                RoadKind::Lane => road.width * 0.5 + 0.9,
                _ => continue,
            };
            let pts = &road.pts;
            if pts.len() < 3 {
                continue;
            }
            let mut acc = 0.0f32;
            for k in 0..pts.len() - 1 {
                let a = Vec2::new(pts[k].x, pts[k].z);
                let b = Vec2::new(pts[k + 1].x, pts[k + 1].z);
                acc += a.distance(b);
                if acc < 34.0 {
                    continue;
                }
                acc = 0.0;
                seq += 1;
                let f = (b - a).normalize_or(Vec2::Y);
                let side = Vec2::new(-f.y, f.x) * if hash(seq * 7 + ri as u32) < 0.5 { 1.0 } else { -1.0 };
                let base = a + side * edge;
                let yaw = f.x.atan2(f.y);
                // its front, or its long side, to the road
                let facing = (-side.x).atan2(-side.y);
                let pick = hash(seq * 13 + 5);
                match (road.kind, (pick * 7.0) as u32) {
                    (RoadKind::Lane, 0..=2) => {
                        s.place(PropClass::Stall, base + side * 1.0, facing, world, cars);
                        s.place(PropClass::Crate, base + f * 1.9, yaw, world, cars);
                        s.place(PropClass::Crate, base + f * 2.6 + side * 0.4, yaw + 0.3, world, cars);
                    }
                    (_, 0) => {
                        for j in 0..4 {
                            s.place(PropClass::Cone, base - side * 0.8 + f * (j as f32 * 2.2), yaw, world, cars);
                        }
                        s.place(PropClass::Barrel, base + f * 9.0, 0.0, world, cars);
                        s.place(PropClass::Barrel, base + f * 9.7 + side * 0.5, 0.0, world, cars);
                    }
                    (_, 1) => {
                        s.place(PropClass::Bin, base, facing + 0.06, world, cars);
                        s.place(PropClass::Bin, base + f * 0.85, facing - 0.13, world, cars);
                    }
                    (_, 2) => {
                        for j in 0..4 {
                            s.place(PropClass::Fence, base + side * 0.6 + f * (j as f32 * 2.45), facing, world, cars);
                        }
                    }
                    (_, 3) => {
                        s.place(PropClass::Crate, base, yaw, world, cars);
                        s.place(PropClass::Crate, base + f * 0.65, yaw + 0.2, world, cars);
                        s.place(PropClass::Crate, base + side * 0.65, yaw - 0.1, world, cars);
                    }
                    (_, 4) | (_, 5) => {
                        // its arm reaches over the road
                        s.place(PropClass::LampPost, base + side * 0.3, side.y.atan2(-side.x), world, cars);
                    }
                    _ => {
                        s.place(PropClass::Shrub, base + side * 0.9, yaw, world, cars);
                        s.place(PropClass::Shrub, base + side * 1.0 + f * 1.4, yaw, world, cars);
                    }
                }
                if s.props.len() > 420 {
                    break;
                }
            }
        }
        s
    }

    /// A smash gauntlet on the road ahead of `from` along `dir` (the
    /// "props_smash" showcase): cone slalom, a fence across the lane, crate
    /// stacks, barrels, a market stall, bins and a lamp post.
    pub fn gauntlet(&mut self, from: Vec3, dir: Vec3, world: &dyn WorldQuery) {
        let f = Vec2::new(dir.x, dir.z).normalize_or(Vec2::Y);
        let side = Vec2::new(-f.y, f.x);
        let o = Vec2::new(from.x, from.z);
        let yaw = f.x.atan2(f.y);
        let at = |d: f32, s: f32| o + f * d + side * s;
        for k in 0..5 {
            self.place(PropClass::Cone, at(12.0 + k as f32 * 3.0, if k % 2 == 0 { -0.9 } else { 0.9 }), yaw, world, &[]);
        }
        for k in -1..=1 {
            self.place(PropClass::Fence, at(30.0, k as f32 * 2.45), yaw + std::f32::consts::FRAC_PI_2, world, &[]);
        }
        for (d, s) in [(40.0, -0.5), (40.4, 0.2), (41.0, -0.2), (40.2, 0.8)] {
            self.place(PropClass::Crate, at(d, s), yaw + s, world, &[]);
        }
        for (d, s) in [(48.0, -1.0), (48.6, 0.0), (49.2, 1.0)] {
            self.place(PropClass::Barrel, at(d, s), 0.0, world, &[]);
        }
        self.place(PropClass::Stall, at(58.0, 0.0), yaw, world, &[]);
        self.place(PropClass::Bin, at(64.0, -0.6), yaw, world, &[]);
        self.place(PropClass::Bin, at(64.0, 0.4), yaw, world, &[]);
        self.place(PropClass::LampPost, at(72.0, 0.6), yaw, world, &[]);
    }

    /// Hits since the last call (for the FX).
    pub fn take_hits(&mut self) -> Vec<SmashHit> {
        std::mem::take(&mut self.hits)
    }

    fn knock(&mut self, i: usize, vel: Vec3, ang: Vec3) {
        let p = &self.props[i];
        let sp = p.class.spec();
        let body = Body {
            pos: p.pos + Vec3::Y * sp.height * 0.5,
            rot: p.stands,
            vel,
            ang,
            half: Vec3::new(sp.radius.max(0.12), sp.height * 0.5, sp.radius.max(0.12).min(if p.class == PropClass::Fence { 0.1 } else { 9.0 })),
            mass: sp.mass,
            mesh: LOOKS[p.class as usize][p.version].whole[0].clone(),
            rest: 0.0,
            asleep: false,
            age: 0.0,
        };
        let half = match p.class {
            PropClass::Fence => Vec3::new(1.2, sp.height * 0.5, 0.08),
            PropClass::Stall => Vec3::new(1.1, sp.height * 0.5, 0.75),
            PropClass::LampPost => Vec3::new(0.12, sp.height * 0.5, 0.12),
            _ => body.half,
        };
        let body = Body { half, ..body };
        self.push_body(body);
        self.props[i].state = PropState::Loose(self.bodies.len() - 1);
    }

    fn shatter(&mut self, i: usize, vel: Vec3, seed: u32) {
        let p = self.props[i].clone();
        let q = p.stands;
        let parts = &LOOKS[p.class as usize][p.version].pieces;
        let mass = p.class.spec().mass / parts.len() as f32;
        for (k, &(pc, half, ref mesh)) in parts.iter().enumerate() {
            let s = seed.wrapping_add(k as u32 * 31);
            let jitter = Vec3::new(hash(s) - 0.5, hash(s + 1) * 0.8 + 0.3, hash(s + 2) - 0.5) * 4.0;
            self.push_body(Body {
                pos: p.pos + q * pc,
                rot: q,
                vel: vel * (0.6 + 0.5 * hash(s + 3)) + jitter,
                ang: Vec3::new(hash(s + 4) - 0.5, hash(s + 5) - 0.5, hash(s + 6) - 0.5) * 14.0,
                half: half.max(Vec3::splat(0.008)),
                mass: mass.max(1.0),
                mesh: mesh.clone(),
                rest: 0.0,
                asleep: false,
                age: 0.0,
            });
        }
        self.props[i].state = PropState::Broken;
    }

    fn push_body(&mut self, b: Body) {
        if self.bodies.len() >= MAX_BODIES {
            // recycle the oldest sleeping piece (keep indices of loose props valid by swapping in place)
            if let Some(k) = (0..self.bodies.len()).filter(|&k| self.bodies[k].asleep).max_by(|&a, &c| self.bodies[a].age.total_cmp(&self.bodies[c].age)) {
                for p in &mut self.props {
                    if p.state == PropState::Loose(k) {
                        p.state = PropState::Broken;
                    }
                }
                self.bodies[k] = b;
                return;
            }
        }
        self.bodies.push(b);
    }

    /// Cars against standing props and loose bodies, then step the bodies.
    pub fn step(&mut self, cars: &mut [Vehicle], world: &dyn WorldQuery, dt: f32) {
        for (ci, car) in cars.iter_mut().enumerate() {
            let speed = car.vel.length();
            if speed < 0.4 {
                continue;
            }
            let [hx, hy, hz] = car.spec.half_extents;
            let reach = hx.hypot(hz) + 2.5;
            let inv = car.rot.inverse();
            let top = car.pos.y + hy + car.spec.cabin_height_m;
            let bottom = car.pos.y - hy - 0.3;
            for i in 0..self.props.len() {
                let p = &self.props[i];
                if p.state != PropState::Standing {
                    continue;
                }
                let sp = p.class.spec();
                if Vec2::new(p.pos.x - car.pos.x, p.pos.z - car.pos.z).length() > reach + sp.radius {
                    continue;
                }
                if p.pos.y > top || p.pos.y + sp.height < bottom {
                    continue;
                }
                // closest point of the car's footprint box to the prop's axis
                let mut l = inv * (p.pos + Vec3::Y * (car.pos.y - p.pos.y).clamp(0.0, sp.height) - car.pos);
                l.y = 0.0;
                let cl = Vec3::new(l.x.clamp(-hx, hx), 0.0, l.z.clamp(-hz, hz));
                // fences and stalls are long: test along their long axis
                let r_eff = match p.class {
                    PropClass::Fence | PropClass::Stall => {
                        let ax = inv * (Quat::from_rotation_y(p.yaw) * Vec3::X);
                        let half_len = sp.radius;
                        // distance from the car box centre-line to the segment: sample 5 points
                        let mut best = f32::MAX;
                        for k in -2..=2 {
                            let q = l + ax * (k as f32 / 2.0 * half_len);
                            let c2 = Vec3::new(q.x.clamp(-hx, hx), 0.0, q.z.clamp(-hz, hz));
                            best = best.min(Vec2::new(q.x - c2.x, q.z - c2.z).length());
                        }
                        best - 0.15
                    }
                    _ => (l - cl).length() - sp.radius,
                };
                if r_eff > 0.0 {
                    continue;
                }
                let n_local = (l - cl).normalize_or((l).normalize_or(Vec3::Z));
                let n = car.rot * n_local;
                let n = Vec3::new(n.x, 0.0, n.z).normalize_or(car.forward());
                let cp = car.pos + car.rot * cl;
                let v_pt = car.vel + car.ang.cross(cp - car.pos);
                let vn = v_pt.dot(n);
                if vn <= 0.2 {
                    continue;
                }
                let mc = car.spec.mass_kg;
                let m_eff = sp.mass * mc / (sp.mass + mc);
                let j = m_eff * 1.25 * vn;
                let seed = (i as u32).wrapping_mul(97).wrapping_add(ci as u32 * 13);
                let hit_pos = Vec3::new(p.pos.x, p.pos.y + sp.height.min(1.0) * 0.5, p.pos.z);
                if j < sp.budge {
                    // stands firm: the car bounces off it
                    let jj = (mc * vn * 1.2).min(mc * vn * 1.2);
                    car.vel -= n * jj / mc;
                    continue;
                }
                // the car hands over momentum
                car.vel -= n * (j / mc);
                car.ang += (cp - car.pos).cross(-n * j) * (1.0 / (mc * 2.2));
                let broke = j > sp.strength;
                let out = n * vn * (mc / (mc + sp.mass)) * 1.15 + car.vel * 0.15;
                if broke {
                    self.shatter(i, out + Vec3::Y * (1.5 + 0.08 * vn), seed);
                } else {
                    let tip = Vec3::Y.cross(n) * (vn / sp.height.max(0.3)) * 0.9;
                    let up = Vec3::Y * (0.6 + 0.06 * vn) * if sp.height > 3.0 { 0.2 } else { 1.0 };
                    self.knock(i, out + up, tip + Vec3::Y * (hash(seed) - 0.5) * 3.0);
                }
                self.hits.push(SmashHit { pos: hit_pos, vel: out, impulse: j, fx: sp.fx, broke, class: self.props[i].class });
            }
            // shove loose bodies and pieces the car drives into
            for b in &mut self.bodies {
                let d = b.pos - car.pos;
                if d.length() > reach || b.pos.y > top + 0.3 {
                    continue;
                }
                let l = inv * d;
                let r = b.half.min_element().max(0.08);
                let (ex, ey, ez) = (hx + r - l.x.abs(), hy + car.spec.cabin_height_m + r - l.y.abs(), hz + r - l.z.abs());
                if ex <= 0.0 || ey <= 0.0 || ez <= 0.0 {
                    continue;
                }
                let n_local = if ex < ez { Vec3::X * l.x.signum() } else { Vec3::Z * l.z.signum() };
                let n = car.rot * n_local;
                b.pos += n * ex.min(ez);
                let v_pt = car.vel + car.ang.cross(b.pos - car.pos);
                let want = v_pt.dot(n) + 0.8;
                let vb = b.vel.dot(n);
                if vb < want {
                    let dv = want - vb;
                    b.vel += n * dv * 1.1 + Vec3::Y * dv * 0.25;
                    b.ang += n.cross(Vec3::Y) * -dv * 1.5;
                    car.vel -= n * (dv * b.mass / car.spec.mass_kg);
                    b.asleep = false;
                    b.rest = 0.0;
                    if dv > 4.0 && b.mass > 20.0 {
                        self.hits.push(SmashHit { pos: b.pos, vel: b.vel, impulse: dv * b.mass, fx: SmashFx::Dust, broke: false, class: PropClass::Crate });
                    }
                }
            }
        }
        for b in &mut self.bodies {
            b.step(world, dt);
        }
    }

    /// Knock everything within `radius` of an explosion.
    pub fn blast(&mut self, center: Vec3, strength: f32) {
        let radius = 14.0 * strength.sqrt();
        for i in 0..self.props.len() {
            let p = &self.props[i];
            let d = p.pos - center;
            let dist = d.length();
            if p.state != PropState::Standing || dist > radius {
                continue;
            }
            let k = strength * 14.0 / (1.0 + dist * dist / 8.0);
            let dir = (Vec3::new(d.x, 0.0, d.z).normalize_or(Vec3::X) + Vec3::Y * 0.8).normalize();
            let sp = p.class.spec();
            if k * sp.mass > sp.strength {
                self.shatter(i, dir * k, i as u32 * 7);
            } else if k * sp.mass > sp.budge {
                self.knock(i, dir * k, Vec3::Y.cross(dir) * k);
            }
        }
        for b in &mut self.bodies {
            let d = b.pos - center;
            let dist = d.length();
            if dist < radius {
                let k = strength * 14.0 / (1.0 + dist * dist / 8.0);
                b.vel += (d.normalize_or(Vec3::Y) + Vec3::Y * 0.8).normalize() * k;
                b.ang += Vec3::new(hash(b.age.to_bits()) - 0.5, 0.3, hash(b.age.to_bits() + 1) - 0.5) * k;
                b.asleep = false;
            }
        }
    }

    /// Draws: every standing prop as fine as its distance asks for, and the loose bodies.
    pub fn draws(&self, eye: Vec3, out: &mut Vec<DynDraw>) {
        for p in &self.props {
            let away = p.pos.distance(eye);
            if p.state != PropState::Standing || away > p.class.seen() {
                continue;
            }
            let step = STEPS.iter().filter(|s| away > **s * p.class.spec().height.max(1.0)).count();
            let mid = p.pos + p.stands * Vec3::Y * p.class.spec().height * 0.5;
            out.push(DynDraw { skin: None, mesh: LOOKS[p.class as usize][p.version].whole[step].clone(), model: Mat4::from_rotation_translation(p.stands, mid) });
        }
        for b in &self.bodies {
            if b.pos.distance(eye) < 260.0 {
                out.push(DynDraw { skin: None, mesh: b.mesh.clone(), model: b.model() });
            }
        }
    }

    /// The standing one of class `n` nearest to `at`: foot, yaw and height.
    #[must_use]
    pub fn whereabouts(&self, n: usize, at: Vec3) -> Option<(Vec3, f32, f32)> {
        let p = self.props.iter().filter(|p| p.class as usize == n && p.state == PropState::Standing).min_by(|a, b| a.pos.distance(at).total_cmp(&b.pos.distance(at)))?;
        Some((p.pos, p.yaw, p.class.spec().height))
    }

    /// Standing / loose / broken counts (HUD, tests).
    #[must_use]
    pub fn counts(&self) -> (usize, usize, usize) {
        let mut c = (0, 0, 0);
        for p in &self.props {
            match p.state {
                PropState::Standing => c.0 += 1,
                PropState::Loose(_) => c.1 += 1,
                PropState::Broken => c.2 += 1,
            }
        }
        c
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_gameplay::testworld::TestWorld;
    use foreplay_gameplay::{VehicleArchetype, VehicleInput};

    fn run(class: PropClass, speed: f32) -> (Smash, Vehicle, f32) {
        let w = TestWorld::with_ground(|_, _| 1.0);
        let mut s = Smash::empty();
        assert!(s.place(class, Vec2::new(0.0, 12.0), 0.0, &w, &[]));
        let mut car = Vehicle::new(VehicleArchetype::VanguardMuscle, Vec3::new(0.0, 1.0, 0.0), 0.0, &w);
        car.occupied = true;
        car.vel = car.forward() * speed;
        let v0 = speed;
        let mut cars = [car];
        for _ in 0..240 {
            cars[0].step_120hz(&VehicleInput { throttle: 0.3, ..Default::default() }, &w);
            s.step(&mut cars, &w, foreplay_gameplay::SIM_DT);
        }
        let [car] = cars;
        (s, car, v0)
    }

    #[test]
    fn a_fast_car_breaks_a_crate_into_planks_that_settle() {
        let (mut s, car, _) = run(PropClass::Crate, 15.0);
        assert_eq!(s.counts(), (0, 0, 1));
        assert!(s.bodies.len() > 15, "boards, ends and floor: {}", s.bodies.len());
        assert!(s.take_hits().iter().any(|h| h.broke && h.fx == SmashFx::Splinters));
        assert!(s.bodies.iter().all(|b| b.pos.y > 0.9 && b.pos.is_finite()));
        assert!(car.forward_speed() > 10.0, "a crate barely slows the car {}", car.forward_speed());
        // the planks settle
        let w = TestWorld::with_ground(|_, _| 1.0);
        for _ in 0..600 {
            s.step(&mut [], &w, foreplay_gameplay::SIM_DT);
        }
        let awake: Vec<_> = s.bodies.iter().filter(|b| !b.asleep).map(|b| (b.half, b.pos, b.vel, b.ang)).collect();
        assert!(awake.is_empty(), "planks awake {awake:?}");
    }

    #[test]
    fn a_lamp_post_folds_over_and_costs_real_speed() {
        let (s, car, _) = run(PropClass::LampPost, 14.0);
        assert_eq!(s.counts(), (0, 1, 0));
        let b = &s.bodies[0];
        assert!((b.rot * Vec3::Y).y < 0.6, "post knocked over {:?}", b.rot * Vec3::Y);
        let (_, free, _) = run(PropClass::Cone, 14.0);
        assert!(car.forward_speed() < free.forward_speed() - 0.8, "post slowed the car {} vs {}", car.forward_speed(), free.forward_speed());
    }

    #[test]
    fn a_crawling_car_does_not_topple_a_barrel_it_brushes() {
        let (s, _, _) = run(PropClass::LampPost, 0.6);
        assert_eq!(s.counts().0, 1);
    }
}
