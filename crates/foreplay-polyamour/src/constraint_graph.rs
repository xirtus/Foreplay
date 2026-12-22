// SPDX-License-Identifier: MPL-2.0
//! RBD constraint network (portfolio row T03): an authored, solver-agnostic
//! [`ConstraintGraph`] keyed by stable piece ids, plus a small deterministic
//! CPU reference rigid solver ([`RigidWorld`]) that emits [`ConstraintEvent`]s.
//!
//! Design notes (own design; SideFX manuals were read for vocabulary only):
//! - Every constraint has a stable [`ConstraintId`] derived from its kind tag and
//!   the sorted pair of [`PieceId`]s, so recooking a fracture keeps the same ids.
//! - Graphs are built automatically from fracture adjacency ([`PieceContact`]:
//!   pieces that share an interior face), then edited by [`ConstraintOverride`]s
//!   addressed through named groups or piece selections.
//! - Break thresholds are impulses in newton-seconds (N*s). Angular impulses are
//!   converted to an equivalent linear impulse through a lever arm (metres).
//! - The reference solver iterates bodies and constraints in id order with a fixed
//!   tick, so identical inputs give bit-identical event logs on the same binary.
//!   It is a test oracle and a compile target, not a production rigid solver;
//!   runtime solvers (rapier backend, chaos_fracture strain graph) consume the same
//!   graph through adapters.

use std::collections::{BTreeMap, BTreeSet};

use bevy_math::{Mat3, Quat, Vec3};
use serde::{Deserialize, Serialize};

/// Stable identifier of a simulated piece (fracture shard or authored body).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct PieceId(pub u64);

/// Stable identifier of a constraint (hash of kind tag + sorted piece pair).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ConstraintId(pub u64);

/// FNV-1a 64-bit hash used for every stable id in the destruction tools.
#[must_use]
pub fn stable_hash64(parts: &[u64]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for p in parts {
        for b in p.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// Constraint behaviour. All quantities are SI.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum ConstraintKind {
    /// Rigid bond (locks relative translation and rotation). Breaks when the impulse
    /// carried in one tick exceeds `strength` (N*s); `strength < 0` never breaks.
    /// On break, every other glue sharing a piece loses `propagation` (0..1) of its
    /// remaining strength (damage spreading through the network).
    Glue { strength: f32, propagation: f32 },
    /// Revolute joint about `axis` (world space at authoring time).
    Hinge { axis: Vec3 },
    /// Prismatic joint: rotation locked, translation free along `axis`.
    Slide { axis: Vec3 },
    /// Ball joint (to the world when the constraint has no second piece).
    Pin,
    /// Damped spring between anchors: stiffness N/m, damping N*s/m, rest length m.
    Spring {
        rest_length: f32,
        stiffness: f32,
        damping: f32,
    },
}

impl ConstraintKind {
    /// Short tag used in stable id hashing and groups.
    #[must_use]
    pub const fn tag(&self) -> u64 {
        match self {
            Self::Glue { .. } => 1,
            Self::Hinge { .. } => 2,
            Self::Slide { .. } => 3,
            Self::Pin => 4,
            Self::Spring { .. } => 5,
        }
    }
}

/// One authored constraint.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Constraint {
    pub id: ConstraintId,
    pub a: PieceId,
    /// `None` attaches piece `a` to the static world.
    pub b: Option<PieceId>,
    /// World-space anchor at authoring (rest) time, metres.
    pub anchor: Vec3,
    pub kind: ConstraintKind,
    /// Break impulse for non-glue kinds (N*s). `None` = unbreakable.
    pub break_impulse: Option<f32>,
    /// Contact friction coefficient used when the pieces touch after breaking.
    pub friction: f32,
    /// Disable collision between `a` and `b` while the constraint is intact.
    pub disable_collision: bool,
    /// Authoring group name (for overrides and UI).
    pub group: String,
}

impl Constraint {
    /// Build with a stable id from the kind tag and the sorted piece pair.
    #[must_use]
    pub fn new(a: PieceId, b: Option<PieceId>, anchor: Vec3, kind: ConstraintKind) -> Self {
        let bb = b.map_or(u64::MAX, |p| p.0);
        let (lo, hi) = if a.0 <= bb { (a.0, bb) } else { (bb, a.0) };
        Self {
            id: ConstraintId(stable_hash64(&[kind.tag(), lo, hi])),
            a,
            b,
            anchor,
            kind,
            break_impulse: None,
            friction: 0.6,
            disable_collision: true,
            group: String::from("default"),
        }
    }

    /// Effective break threshold in N*s (`None` = unbreakable).
    #[must_use]
    pub fn threshold(&self) -> Option<f32> {
        match self.kind {
            ConstraintKind::Glue { strength, .. } => (strength >= 0.0).then_some(strength),
            _ => self.break_impulse,
        }
    }
}

/// Shared face between two fracture pieces (input to automatic graph building).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PieceContact {
    pub a: PieceId,
    pub b: PieceId,
    /// Shared interior face area, m^2.
    pub area: f32,
    /// Area-weighted centroid of the shared face, metres.
    pub centroid: Vec3,
}

/// Defaults for automatic glue networks.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GlueDefaults {
    /// Glue strength per square metre of shared face (N*s / m^2).
    pub strength_per_m2: f32,
    /// Damage propagation fraction 0..1.
    pub propagation: f32,
    pub friction: f32,
}

impl Default for GlueDefaults {
    fn default() -> Self {
        Self {
            strength_per_m2: 400.0,
            propagation: 0.25,
            friction: 0.6,
        }
    }
}

/// Which constraints an override touches.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ConstraintSelector {
    All,
    Group(String),
    /// Constraints touching any of these pieces.
    Pieces(Vec<PieceId>),
    Ids(Vec<ConstraintId>),
}

/// Edit applied to selected constraints.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum OverrideAction {
    SetGroup(String),
    /// Multiply glue strength / break impulse.
    ScaleStrength(f32),
    SetBreakImpulse(Option<f32>),
    /// Replace the kind (e.g. glue -> hinge for a door made of shards).
    SetKind(ConstraintKind),
    SetFriction(f32),
    Remove,
}

/// Override = selector + action; applied in authoring order.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConstraintOverride {
    pub selector: ConstraintSelector,
    pub action: OverrideAction,
}

/// Authored constraint network document.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ConstraintGraph {
    pub constraints: BTreeMap<ConstraintId, Constraint>,
    /// Collision layer per piece (default 0).
    pub collision_layers: BTreeMap<PieceId, u16>,
    /// Layer pairs that never collide (stored with `lo <= hi`).
    pub filtered_layer_pairs: BTreeSet<(u16, u16)>,
}

impl ConstraintGraph {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert or replace (same id) a constraint.
    pub fn insert(&mut self, c: Constraint) -> ConstraintId {
        let id = c.id;
        self.constraints.insert(id, c);
        id
    }

    /// Automatic glue network over fracture adjacency.
    #[must_use]
    pub fn from_adjacency(contacts: &[PieceContact], defaults: &GlueDefaults) -> Self {
        let mut g = Self::new();
        for c in contacts {
            let mut k = Constraint::new(
                c.a,
                Some(c.b),
                c.centroid,
                ConstraintKind::Glue {
                    strength: defaults.strength_per_m2 * c.area,
                    propagation: defaults.propagation,
                },
            );
            k.friction = defaults.friction;
            k.group = String::from("glue");
            g.insert(k);
        }
        g
    }

    fn selected(&self, sel: &ConstraintSelector) -> Vec<ConstraintId> {
        self.constraints
            .values()
            .filter(|c| match sel {
                ConstraintSelector::All => true,
                ConstraintSelector::Group(name) => &c.group == name,
                ConstraintSelector::Pieces(ps) => {
                    ps.contains(&c.a) || c.b.is_some_and(|b| ps.contains(&b))
                }
                ConstraintSelector::Ids(ids) => ids.contains(&c.id),
            })
            .map(|c| c.id)
            .collect()
    }

    /// Apply an override; returns the number of constraints touched.
    pub fn apply_override(&mut self, ov: &ConstraintOverride) -> usize {
        let ids = self.selected(&ov.selector);
        for id in &ids {
            if matches!(ov.action, OverrideAction::Remove) {
                self.constraints.remove(id);
                continue;
            }
            let Some(c) = self.constraints.get_mut(id) else {
                continue;
            };
            match &ov.action {
                OverrideAction::SetGroup(g) => c.group.clone_from(g),
                OverrideAction::ScaleStrength(s) => {
                    if let ConstraintKind::Glue { strength, .. } = &mut c.kind
                        && *strength >= 0.0
                    {
                        *strength *= *s;
                    }
                    if let Some(b) = &mut c.break_impulse {
                        *b *= *s;
                    }
                }
                OverrideAction::SetBreakImpulse(b) => {
                    if let ConstraintKind::Glue { strength, .. } = &mut c.kind {
                        *strength = b.unwrap_or(-1.0);
                    }
                    c.break_impulse = *b;
                }
                OverrideAction::SetKind(k) => c.kind = *k,
                OverrideAction::SetFriction(f) => c.friction = *f,
                OverrideAction::Remove => {}
            }
        }
        ids.len()
    }

    /// Mark a layer pair as non-colliding.
    pub fn filter_layers(&mut self, a: u16, b: u16) {
        self.filtered_layer_pairs.insert((a.min(b), a.max(b)));
    }

    /// Whether two pieces may collide by layer filtering alone.
    #[must_use]
    pub fn layers_collide(&self, a: PieceId, b: PieceId) -> bool {
        let la = self.collision_layers.get(&a).copied().unwrap_or(0);
        let lb = self.collision_layers.get(&b).copied().unwrap_or(0);
        !self
            .filtered_layer_pairs
            .contains(&(la.min(lb), la.max(lb)))
    }

    /// Group name -> sorted constraint ids.
    #[must_use]
    pub fn groups(&self) -> BTreeMap<String, Vec<ConstraintId>> {
        let mut out: BTreeMap<String, Vec<ConstraintId>> = BTreeMap::new();
        for c in self.constraints.values() {
            out.entry(c.group.clone()).or_default().push(c.id);
        }
        out
    }
}

/// Event emitted by a solver step.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum ConstraintEventKind {
    /// Constraint removed; `impulse` is the tick impulse that exceeded the threshold.
    Broken { impulse: f32, threshold: f32 },
    /// Glue strength reduced by propagation from a neighbouring break.
    Weakened { strength: f32 },
}

/// Deterministic solver event (tick-stamped).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConstraintEvent {
    pub tick: u64,
    pub constraint: ConstraintId,
    pub kind: ConstraintEventKind,
}

/// Rigid body description for the reference solver.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RigidBodyDesc {
    pub id: PieceId,
    /// Centre of mass, world, metres.
    pub position: Vec3,
    pub orientation: Quat,
    pub linear_velocity: Vec3,
    pub angular_velocity: Vec3,
    /// kg; `<= 0` means static/kinematic.
    pub mass: f32,
    /// Inertia tensor about the centre of mass, body frame, kg*m^2.
    pub inertia: Mat3,
    /// Bounding-sphere radius for the reference collision (metres).
    pub radius: f32,
}

impl RigidBodyDesc {
    /// Solid sphere-ish body helper (uniform box inertia of side `2*radius`).
    #[must_use]
    pub fn uniform(id: PieceId, position: Vec3, mass: f32, radius: f32) -> Self {
        let i = mass * (2.0 * radius).powi(2) / 6.0;
        Self {
            id,
            position,
            orientation: Quat::IDENTITY,
            linear_velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            mass,
            inertia: Mat3::from_diagonal(Vec3::splat(i.max(1e-9))),
            radius,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Body {
    id: PieceId,
    x: Vec3,
    q: Quat,
    v: Vec3,
    w: Vec3,
    inv_mass: f32,
    inv_inertia_local: Mat3,
    radius: f32,
}

impl Body {
    fn inv_inertia_world(&self) -> Mat3 {
        if self.inv_mass <= 0.0 {
            return Mat3::ZERO;
        }
        let r = Mat3::from_quat(self.q);
        r * self.inv_inertia_local * r.transpose()
    }
}

#[derive(Clone, Debug, PartialEq)]
struct Joint {
    id: ConstraintId,
    a: usize,
    b: Option<usize>,
    pa: PieceId,
    pb: Option<PieceId>,
    local_a: Vec3,
    /// Local anchor on b, or world anchor if `b` is `None`.
    local_b: Vec3,
    /// Axis in a's body frame (hinge/slide).
    axis_local_a: Vec3,
    rest_rel: Quat,
    kind: ConstraintKind,
    threshold: Option<f32>,
    broken: bool,
    lin_acc: Vec3,
    ang_acc: Vec3,
    disable_collision: bool,
    friction: f32,
}

/// Reference-solver settings.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RigidWorldConfig {
    /// Fixed tick, seconds.
    pub dt: f32,
    pub iterations: u32,
    pub gravity: Vec3,
    /// Baumgarte position-error feedback (0..1).
    pub baumgarte: f32,
    /// Lever arm (m) converting angular impulse (N*m*s) to N*s for breaking.
    pub break_lever: f32,
    /// Optional ground plane height (y up).
    pub ground_y: Option<f32>,
    pub ground_friction: f32,
}

impl Default for RigidWorldConfig {
    fn default() -> Self {
        Self {
            dt: 1.0 / 60.0,
            iterations: 12,
            gravity: Vec3::new(0.0, -9.81, 0.0),
            baumgarte: 0.2,
            break_lever: 1.0,
            ground_y: None,
            ground_friction: 0.6,
        }
    }
}

/// Deterministic CPU reference rigid solver (sequential impulses, fixed tick).
#[derive(Clone, Debug, PartialEq)]
pub struct RigidWorld {
    pub config: RigidWorldConfig,
    pub tick: u64,
    bodies: Vec<Body>,
    joints: Vec<Joint>,
    layers: Vec<u16>,
    filtered: BTreeSet<(u16, u16)>,
    /// All events so far, in emission order.
    pub events: Vec<ConstraintEvent>,
}

fn skew(r: Vec3) -> Mat3 {
    Mat3::from_cols(
        Vec3::new(0.0, r.z, -r.y),
        Vec3::new(-r.z, 0.0, r.x),
        Vec3::new(r.y, -r.x, 0.0),
    )
}

fn perp_basis(n: Vec3) -> (Vec3, Vec3) {
    let t = if n.x.abs() < 0.57 { Vec3::X } else { Vec3::Y };
    let t1 = n.cross(t).normalize_or_zero();
    (t1, n.cross(t1))
}

fn rotation_error(q: Quat) -> Vec3 {
    // Small-angle axis*angle of q (shortest arc).
    let q = if q.w < 0.0 { -q } else { q };
    Vec3::new(q.x, q.y, q.z) * 2.0
}

impl RigidWorld {
    /// Compile a graph + body list. Bodies are sorted by id; constraints by id.
    /// Constraints referencing unknown pieces are skipped.
    #[must_use]
    pub fn new(
        graph: &ConstraintGraph,
        bodies: &[RigidBodyDesc],
        config: RigidWorldConfig,
    ) -> Self {
        let mut descs = bodies.to_vec();
        descs.sort_by_key(|b| b.id);
        let index: BTreeMap<PieceId, usize> =
            descs.iter().enumerate().map(|(i, b)| (b.id, i)).collect();
        let bodies: Vec<Body> = descs
            .iter()
            .map(|d| {
                let inv_mass = if d.mass > 0.0 { 1.0 / d.mass } else { 0.0 };
                let inv_i = if d.mass > 0.0 && d.inertia.determinant().abs() > 1e-20 {
                    d.inertia.inverse()
                } else {
                    Mat3::ZERO
                };
                Body {
                    id: d.id,
                    x: d.position,
                    q: d.orientation.normalize(),
                    v: d.linear_velocity,
                    w: d.angular_velocity,
                    inv_mass,
                    inv_inertia_local: inv_i,
                    radius: d.radius,
                }
            })
            .collect();
        let mut joints = Vec::new();
        for c in graph.constraints.values() {
            let Some(&a) = index.get(&c.a) else { continue };
            let b = match c.b {
                Some(pb) => match index.get(&pb) {
                    Some(&i) => Some(i),
                    None => continue,
                },
                None => None,
            };
            let ba = &bodies[a];
            let local_a = ba.q.inverse() * (c.anchor - ba.x);
            let (local_b, rest_rel) = match b {
                Some(bi) => {
                    let bb = &bodies[bi];
                    (bb.q.inverse() * (c.anchor - bb.x), ba.q.inverse() * bb.q)
                }
                None => (c.anchor, ba.q.inverse()),
            };
            let axis = match c.kind {
                ConstraintKind::Hinge { axis } | ConstraintKind::Slide { axis } => {
                    ba.q.inverse() * axis.normalize_or_zero()
                }
                _ => Vec3::Z,
            };
            joints.push(Joint {
                id: c.id,
                a,
                b,
                pa: c.a,
                pb: c.b,
                local_a,
                local_b,
                axis_local_a: axis,
                rest_rel,
                kind: c.kind,
                threshold: c.threshold(),
                broken: false,
                lin_acc: Vec3::ZERO,
                ang_acc: Vec3::ZERO,
                disable_collision: c.disable_collision,
                friction: c.friction,
            });
        }
        let layers = descs
            .iter()
            .map(|d| graph.collision_layers.get(&d.id).copied().unwrap_or(0))
            .collect();
        Self {
            config,
            tick: 0,
            bodies,
            joints,
            layers,
            filtered: graph.filtered_layer_pairs.clone(),
            events: Vec::new(),
        }
    }

    /// Body state (position, orientation, linear velocity, angular velocity).
    #[must_use]
    pub fn body(&self, id: PieceId) -> Option<(Vec3, Quat, Vec3, Vec3)> {
        self.bodies
            .iter()
            .find(|b| b.id == id)
            .map(|b| (b.x, b.q, b.v, b.w))
    }

    /// Intact constraint ids.
    #[must_use]
    pub fn intact(&self) -> Vec<ConstraintId> {
        self.joints
            .iter()
            .filter(|j| !j.broken)
            .map(|j| j.id)
            .collect()
    }

    /// Total linear momentum of dynamic bodies.
    #[must_use]
    pub fn linear_momentum(&self) -> Vec3 {
        self.bodies
            .iter()
            .filter(|b| b.inv_mass > 0.0)
            .map(|b| b.v / b.inv_mass)
            .sum()
    }

    /// Total kinetic + gravitational potential energy (J), ground at y=0.
    #[must_use]
    pub fn total_energy(&self) -> f32 {
        let g = -self.config.gravity.y;
        self.bodies
            .iter()
            .filter(|b| b.inv_mass > 0.0)
            .map(|b| {
                let m = 1.0 / b.inv_mass;
                let iw = b.inv_inertia_world();
                let lw = if iw.determinant().abs() > 1e-20 {
                    iw.inverse() * b.w
                } else {
                    Vec3::ZERO
                };
                0.5 * m * b.v.length_squared() + 0.5 * b.w.dot(lw) + m * g * b.x.y
            })
            .sum()
    }

    fn apply_impulse(&mut self, idx: usize, p: Vec3, r: Vec3) {
        let b = &mut self.bodies[idx];
        if b.inv_mass <= 0.0 {
            return;
        }
        let iw = b.inv_inertia_world();
        b.v += p * b.inv_mass;
        b.w += iw * r.cross(p);
    }

    fn apply_ang(&mut self, idx: usize, l: Vec3) {
        let b = &mut self.bodies[idx];
        if b.inv_mass <= 0.0 {
            return;
        }
        let iw = b.inv_inertia_world();
        b.w += iw * l;
    }

    fn joint_frames(&self, j: &Joint) -> (Vec3, Vec3, Vec3, Vec3, Vec3) {
        let ba = &self.bodies[j.a];
        let ra = ba.q * j.local_a;
        let pa = ba.x + ra;
        let (pb, rb) = match j.b {
            Some(bi) => {
                let bb = &self.bodies[bi];
                let rb = bb.q * j.local_b;
                (bb.x + rb, rb)
            }
            None => (j.local_b, Vec3::ZERO),
        };
        let va = ba.v + ba.w.cross(ra);
        let vb = j.b.map_or(Vec3::ZERO, |bi| {
            let bb = &self.bodies[bi];
            bb.v + bb.w.cross(rb)
        });
        (ra, rb, pb - pa, vb - va, pa)
    }

    fn inv_i(&self, idx: Option<usize>) -> (f32, Mat3) {
        idx.map_or((0.0, Mat3::ZERO), |i| {
            let b = &self.bodies[i];
            (b.inv_mass, b.inv_inertia_world())
        })
    }

    fn solve_point(&mut self, ji: usize, mask_axis: Option<Vec3>) {
        let j = self.joints[ji].clone();
        let (ra, rb, err, dv, _) = self.joint_frames(&j);
        let (ma, ia) = self.inv_i(Some(j.a));
        let (mb, ib) = self.inv_i(j.b);
        let k = Mat3::from_diagonal(Vec3::splat(ma + mb))
            - skew(ra) * ia * skew(ra)
            - skew(rb) * ib * skew(rb);
        let beta = self.config.baumgarte / self.config.dt;
        let rhs = dv + err * beta;
        let p = match mask_axis {
            None => {
                if k.determinant().abs() < 1e-20 {
                    return;
                }
                k.inverse() * rhs
            }
            Some(axis) => {
                let (t1, t2) = perp_basis(axis);
                let mut p = Vec3::ZERO;
                for t in [t1, t2] {
                    let kt = t.dot(k * t);
                    if kt > 1e-12 {
                        p += t * (t.dot(rhs) / kt);
                    }
                }
                p
            }
        };
        self.apply_impulse(j.a, p, ra);
        if let Some(bi) = j.b {
            self.apply_impulse(bi, -p, rb);
        }
        self.joints[ji].lin_acc += p;
    }

    fn solve_angular(&mut self, ji: usize, free_axis: Option<Vec3>) {
        let j = self.joints[ji].clone();
        let qa = self.bodies[j.a].q;
        let (qb, wb) = j.b.map_or((Quat::IDENTITY, Vec3::ZERO), |bi| {
            (self.bodies[bi].q, self.bodies[bi].w)
        });
        let target_b = qa * j.rest_rel;
        let err = rotation_error(qb * target_b.inverse());
        let dw = wb - self.bodies[j.a].w;
        let (_, ia) = self.inv_i(Some(j.a));
        let (_, ib) = self.inv_i(j.b);
        let k = ia + ib;
        let beta = self.config.baumgarte / self.config.dt;
        let rhs = dw + err * beta;
        let l = match free_axis {
            None => {
                if k.determinant().abs() < 1e-20 {
                    return;
                }
                k.inverse() * rhs
            }
            Some(axis) => {
                let (t1, t2) = perp_basis(axis);
                let mut l = Vec3::ZERO;
                for t in [t1, t2] {
                    let kt = t.dot(k * t);
                    if kt > 1e-12 {
                        l += t * (t.dot(rhs) / kt);
                    }
                }
                l
            }
        };
        self.apply_ang(j.a, l);
        if let Some(bi) = j.b {
            self.apply_ang(bi, -l);
        }
        self.joints[ji].ang_acc += l;
    }

    fn apply_spring(&mut self, ji: usize) {
        let j = self.joints[ji].clone();
        let ConstraintKind::Spring {
            rest_length,
            stiffness,
            damping,
        } = j.kind
        else {
            return;
        };
        let (ra, rb, d, dv, _) = self.joint_frames(&j);
        let len = d.length();
        if len < 1e-9 {
            return;
        }
        let n = d / len;
        let f = stiffness * (len - rest_length) + damping * dv.dot(n);
        let p = n * (f * self.config.dt);
        self.apply_impulse(j.a, p, ra);
        if let Some(bi) = j.b {
            self.apply_impulse(bi, -p, rb);
        }
        self.joints[ji].lin_acc += p;
    }

    fn pair_jointed(&self, a: usize, b: usize) -> bool {
        self.joints.iter().any(|j| {
            !j.broken
                && j.disable_collision
                && ((j.a == a && j.b == Some(b)) || (j.a == b && j.b == Some(a)))
        })
    }

    /// Whether the reference collision pass would treat bodies `a` and `b` as colliding.
    #[must_use]
    pub fn may_collide(&self, a: PieceId, b: PieceId) -> bool {
        let ia = self.bodies.iter().position(|x| x.id == a);
        let ib = self.bodies.iter().position(|x| x.id == b);
        match (ia, ib) {
            (Some(ia), Some(ib)) => {
                let (la, lb) = (self.layers[ia], self.layers[ib]);
                !self.filtered.contains(&(la.min(lb), la.max(lb))) && !self.pair_jointed(ia, ib)
            }
            _ => false,
        }
    }

    fn collide(&mut self) {
        let n = self.bodies.len();
        for i in 0..n {
            for k in (i + 1)..n {
                let (la, lb) = (self.layers[i], self.layers[k]);
                if self.filtered.contains(&(la.min(lb), la.max(lb))) || self.pair_jointed(i, k) {
                    continue;
                }
                let (bi, bk) = (self.bodies[i], self.bodies[k]);
                let d = bk.x - bi.x;
                let dist = d.length();
                let rsum = bi.radius + bk.radius;
                if dist >= rsum || dist < 1e-9 {
                    continue;
                }
                let n = d / dist;
                let msum = bi.inv_mass + bk.inv_mass;
                if msum <= 0.0 {
                    continue;
                }
                let vn = (bk.v - bi.v).dot(n);
                let pen = rsum - dist;
                let bias = self.config.baumgarte / self.config.dt * pen;
                let jn = (-vn + bias).max(0.0) / msum;
                self.bodies[i].v -= n * jn * bi.inv_mass;
                self.bodies[k].v += n * jn * bk.inv_mass;
            }
        }
        if let Some(gy) = self.config.ground_y {
            let mu = self.config.ground_friction;
            let beta = self.config.baumgarte / self.config.dt;
            for b in &mut self.bodies {
                if b.inv_mass <= 0.0 {
                    continue;
                }
                let pen = gy - (b.x.y - b.radius);
                if pen <= 0.0 {
                    continue;
                }
                let vn = b.v.y;
                let jn = (-vn + beta * pen).max(0.0);
                b.v.y += jn;
                let vt = Vec3::new(b.v.x, 0.0, b.v.z);
                let vt_len = vt.length();
                if vt_len > 1e-9 {
                    let drop = (mu * jn).min(vt_len);
                    b.v -= vt / vt_len * drop;
                }
            }
        }
    }

    /// Advance one fixed tick; returns events emitted this tick.
    pub fn step(&mut self) -> Vec<ConstraintEvent> {
        let dt = self.config.dt;
        let g = self.config.gravity;
        for b in &mut self.bodies {
            if b.inv_mass > 0.0 {
                b.v += g * dt;
            }
        }
        for j in &mut self.joints {
            j.lin_acc = Vec3::ZERO;
            j.ang_acc = Vec3::ZERO;
        }
        for ji in 0..self.joints.len() {
            if !self.joints[ji].broken {
                self.apply_spring(ji);
            }
        }
        for _ in 0..self.config.iterations.max(1) {
            for ji in 0..self.joints.len() {
                if self.joints[ji].broken {
                    continue;
                }
                let axis_world = self.bodies[self.joints[ji].a].q * self.joints[ji].axis_local_a;
                match self.joints[ji].kind {
                    ConstraintKind::Glue { .. } => {
                        self.solve_point(ji, None);
                        self.solve_angular(ji, None);
                    }
                    ConstraintKind::Hinge { .. } => {
                        self.solve_point(ji, None);
                        self.solve_angular(ji, Some(axis_world));
                    }
                    ConstraintKind::Slide { .. } => {
                        self.solve_point(ji, Some(axis_world));
                        self.solve_angular(ji, None);
                    }
                    ConstraintKind::Pin => self.solve_point(ji, None),
                    ConstraintKind::Spring { .. } => {}
                }
            }
        }
        self.collide();
        for b in &mut self.bodies {
            if b.inv_mass <= 0.0 {
                continue;
            }
            b.x += b.v * dt;
            let wq = Quat::from_xyzw(b.w.x, b.w.y, b.w.z, 0.0);
            let dq = wq * b.q;
            b.q = Quat::from_xyzw(
                b.q.x + 0.5 * dt * dq.x,
                b.q.y + 0.5 * dt * dq.y,
                b.q.z + 0.5 * dt * dq.z,
                b.q.w + 0.5 * dt * dq.w,
            )
            .normalize();
        }
        // Break detection in id order, then propagation (order independent).
        let tick = self.tick;
        let lever = self.config.break_lever.max(1e-6);
        let mut out = Vec::new();
        let mut broken_now = Vec::new();
        for j in &mut self.joints {
            if j.broken {
                continue;
            }
            let Some(th) = j.threshold else { continue };
            let impulse = j.lin_acc.length() + j.ang_acc.length() / lever;
            if impulse > th {
                j.broken = true;
                broken_now.push((j.pa, j.pb, j.kind));
                out.push(ConstraintEvent {
                    tick,
                    constraint: j.id,
                    kind: ConstraintEventKind::Broken {
                        impulse,
                        threshold: th,
                    },
                });
            }
        }
        for (pa, pb, kind) in broken_now {
            let ConstraintKind::Glue { propagation, .. } = kind else {
                continue;
            };
            if propagation <= 0.0 {
                continue;
            }
            for j in &mut self.joints {
                if j.broken {
                    continue;
                }
                let touches = j.pa == pa
                    || Some(j.pa) == pb
                    || j.pb == Some(pa)
                    || (pb.is_some() && j.pb == pb);
                if let (true, ConstraintKind::Glue { strength, .. }, Some(th)) =
                    (touches, &mut j.kind, j.threshold.as_mut())
                {
                    *th *= 1.0 - propagation.clamp(0.0, 1.0);
                    *strength = *th;
                    out.push(ConstraintEvent {
                        tick,
                        constraint: j.id,
                        kind: ConstraintEventKind::Weakened { strength: *th },
                    });
                }
            }
        }
        // Friction is recorded for adapters; the reference contact uses ground friction.
        let _ = self.joints.iter().map(|j| j.friction).sum::<f32>();
        self.events.extend_from_slice(&out);
        self.tick += 1;
        out
    }

    /// Run `ticks` steps.
    pub fn run(&mut self, ticks: u64) {
        for _ in 0..ticks {
            self.step();
        }
    }

    /// Break events only, as `(tick, constraint)`.
    #[must_use]
    pub fn break_log(&self) -> Vec<(u64, ConstraintId)> {
        self.events
            .iter()
            .filter(|e| matches!(e.kind, ConstraintEventKind::Broken { .. }))
            .map(|e| (e.tick, e.constraint))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn three_body() -> (ConstraintGraph, Vec<RigidBodyDesc>, [ConstraintId; 3]) {
        let (a, b, c) = (PieceId(10), PieceId(20), PieceId(30));
        let mut g = ConstraintGraph::new();
        let pin = g.insert(Constraint::new(
            a,
            None,
            Vec3::new(-0.5, 2.0, 0.0),
            ConstraintKind::Pin,
        ));
        let glue = g.insert(Constraint::new(
            a,
            Some(b),
            Vec3::new(0.5, 2.0, 0.0),
            ConstraintKind::Glue {
                strength: 0.55,
                propagation: 0.3,
            },
        ));
        let mut h = Constraint::new(
            b,
            Some(c),
            Vec3::new(1.5, 2.0, 0.0),
            ConstraintKind::Hinge { axis: Vec3::Z },
        );
        h.break_impulse = Some(2.5);
        let hinge = g.insert(h);
        let mut bodies = vec![
            RigidBodyDesc::uniform(a, Vec3::new(0.0, 2.0, 0.0), 1.0, 0.5),
            RigidBodyDesc::uniform(b, Vec3::new(1.0, 2.0, 0.0), 1.0, 0.5),
            RigidBodyDesc::uniform(c, Vec3::new(2.0, 2.0, 0.0), 2.0, 0.5),
        ];
        // Spin the tip about the hinge-orthogonal axis to load the hinge.
        bodies[2].angular_velocity = Vec3::new(6.0, 0.0, 0.0);
        (g, bodies, [pin, glue, hinge])
    }

    #[test]
    fn three_body_glue_hinge_break_is_deterministic_across_reruns() {
        let mut logs = Vec::new();
        for _ in 0..3 {
            let (g, bodies, _) = three_body();
            let mut w = RigidWorld::new(&g, &bodies, RigidWorldConfig::default());
            w.run(240);
            logs.push((w.break_log(), w.events.clone(), w.body(PieceId(30))));
        }
        eprintln!("break log: {:?}", logs[0].0);
        assert!(!logs[0].0.is_empty(), "expected at least one break");
        assert_eq!(logs[0], logs[1]);
        assert_eq!(logs[1], logs[2]);
        let (_, _, [pin, glue, hinge]) = three_body();
        let broken: Vec<ConstraintId> = logs[0].0.iter().map(|e| e.1).collect();
        assert!(!broken.contains(&pin), "unbreakable pin must hold");
        assert!(broken.contains(&glue) || broken.contains(&hinge));
        // Breaks happen after the first tick (load builds up), at distinct authored ticks.
        assert!(logs[0].0.iter().all(|(t, _)| *t > 0 && *t < 240));
    }

    #[test]
    fn checkpoint_replay_reproduces_events() {
        let (g, bodies, _) = three_body();
        let mut w = RigidWorld::new(&g, &bodies, RigidWorldConfig::default());
        w.run(5);
        let mut checkpoint = w.clone();
        w.run(200);
        checkpoint.run(200);
        assert_eq!(w.events, checkpoint.events);
        assert_eq!(w.body(PieceId(20)), checkpoint.body(PieceId(20)));
    }

    #[test]
    fn unbreakable_network_never_breaks_and_pin_holds() {
        let (mut g, bodies, [pin, ..]) = three_body();
        g.apply_override(&ConstraintOverride {
            selector: ConstraintSelector::All,
            action: OverrideAction::SetBreakImpulse(None),
        });
        let mut w = RigidWorld::new(&g, &bodies, RigidWorldConfig::default());
        w.run(120);
        assert!(w.break_log().is_empty());
        assert_eq!(w.intact().len(), 3);
        assert!(w.intact().contains(&pin));
        let (pa, qa, _, _) = w.body(PieceId(10)).unwrap();
        let anchor = pa + qa * Vec3::new(-0.5, 0.0, 0.0);
        assert!(
            (anchor - Vec3::new(-0.5, 2.0, 0.0)).length() < 0.05,
            "{anchor}"
        );
    }

    #[test]
    fn adjacency_builds_stable_glue_ids_and_overrides_by_group() {
        let contacts = [
            PieceContact {
                a: PieceId(1),
                b: PieceId(2),
                area: 0.5,
                centroid: Vec3::ZERO,
            },
            PieceContact {
                a: PieceId(3),
                b: PieceId(2),
                area: 1.0,
                centroid: Vec3::X,
            },
        ];
        let g1 = ConstraintGraph::from_adjacency(&contacts, &GlueDefaults::default());
        let rev: Vec<PieceContact> = contacts
            .iter()
            .rev()
            .map(|c| PieceContact {
                a: c.b,
                b: c.a,
                ..*c
            })
            .collect();
        let mut g2 = ConstraintGraph::from_adjacency(&rev, &GlueDefaults::default());
        assert_eq!(
            g1.constraints.keys().collect::<Vec<_>>(),
            g2.constraints.keys().collect::<Vec<_>>()
        );
        let n = g2.apply_override(&ConstraintOverride {
            selector: ConstraintSelector::Pieces(vec![PieceId(3)]),
            action: OverrideAction::SetGroup("door".into()),
        });
        assert_eq!(n, 1);
        g2.apply_override(&ConstraintOverride {
            selector: ConstraintSelector::Group("door".into()),
            action: OverrideAction::SetKind(ConstraintKind::Hinge { axis: Vec3::Y }),
        });
        assert_eq!(g2.groups()["door"].len(), 1);
        assert_eq!(g2.groups()["glue"].len(), 1);
        let strengths: Vec<_> = g1
            .constraints
            .values()
            .filter_map(Constraint::threshold)
            .collect();
        assert!(strengths.contains(&200.0) && strengths.contains(&400.0));
    }

    #[test]
    fn filtered_layer_pair_does_not_collide() {
        let (a, b) = (PieceId(1), PieceId(2));
        let mut bodies = vec![
            RigidBodyDesc::uniform(a, Vec3::new(0.0, 0.0, 0.0), 1.0, 0.5),
            RigidBodyDesc::uniform(b, Vec3::new(2.0, 0.0, 0.0), 1.0, 0.5),
        ];
        bodies[0].linear_velocity = Vec3::new(3.0, 0.0, 0.0);
        let cfg = RigidWorldConfig {
            gravity: Vec3::ZERO,
            ..RigidWorldConfig::default()
        };
        let mut g = ConstraintGraph::new();
        let mut w = RigidWorld::new(&g, &bodies, cfg);
        w.run(60);
        assert!(
            w.body(b).unwrap().0.x > 2.5,
            "default layers collide and push b"
        );
        g.collision_layers.insert(a, 1);
        g.collision_layers.insert(b, 2);
        g.filter_layers(2, 1);
        assert!(!g.layers_collide(a, b));
        let mut w = RigidWorld::new(&g, &bodies, cfg);
        assert!(!w.may_collide(a, b));
        w.run(60);
        assert!(w.body(a).unwrap().0.x > 2.5, "filtered pair passes through");
        assert!((w.body(b).unwrap().0.x - 2.0).abs() < 1e-6);
    }

    #[test]
    fn glue_break_propagates_weakening_to_neighbours() {
        let (a, b, c) = (PieceId(1), PieceId(2), PieceId(3));
        let mut g = ConstraintGraph::new();
        g.insert(Constraint::new(
            a,
            Some(b),
            Vec3::new(0.5, 0.0, 0.0),
            ConstraintKind::Glue {
                strength: 0.05,
                propagation: 0.5,
            },
        ));
        let keep = g.insert(Constraint::new(
            b,
            Some(c),
            Vec3::new(1.5, 0.0, 0.0),
            ConstraintKind::Glue {
                strength: 1000.0,
                propagation: 0.5,
            },
        ));
        let mut bodies = vec![
            RigidBodyDesc::uniform(a, Vec3::ZERO, 1.0, 0.5),
            RigidBodyDesc::uniform(b, Vec3::X, 1.0, 0.5),
            RigidBodyDesc::uniform(c, Vec3::new(2.0, 0.0, 0.0), 1.0, 0.5),
        ];
        bodies[0].linear_velocity = Vec3::new(-1.0, 0.0, 0.0);
        let cfg = RigidWorldConfig {
            gravity: Vec3::ZERO,
            ..RigidWorldConfig::default()
        };
        let mut w = RigidWorld::new(&g, &bodies, cfg);
        let ev = w.step();
        assert!(
            ev.iter()
                .any(|e| matches!(e.kind, ConstraintEventKind::Broken { .. }))
        );
        assert!(ev.iter().any(|e| e.constraint == keep
            && matches!(e.kind, ConstraintEventKind::Weakened { strength } if (strength - 500.0).abs() < 1e-3)));
    }
}
