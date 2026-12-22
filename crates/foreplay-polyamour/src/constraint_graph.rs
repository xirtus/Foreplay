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
//! - Two glue models: [`ConstraintKind::ImpactGlue`] fuses pieces into one rigid body and
//!   breaks from collision impulses only (see [`crate::glue_spread`]); weight, tick length and
//!   iteration count cannot break it. [`ConstraintKind::Glue`] is a load-carrying bond.
//! - The reference solver iterates bodies and constraints in id order with a fixed
//!   tick, so identical inputs give bit-identical event logs on the same binary.
//!   It is a test oracle and a compile target, not a production rigid solver;
//!   runtime solvers (rapier backend, chaos_fracture strain graph) consume the same
//!   graph through adapters.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use bevy_math::{Mat3, Quat, Vec3};
use serde::{Deserialize, Serialize};

use crate::glue_spread::{GlueLink, GlueNetwork, GlueSpread, strength_factor};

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
    /// Fuses the two pieces into one rigid body until impacts break it. `strength` (N*s) is
    /// compared with the sum of the impact impulses stored at both ends; `< 0` never breaks.
    /// `rate` (0..1) is the share of a hit that travels over this link per hop. Same id as
    /// `Glue`, so switching the model keeps ids.
    ImpactGlue { strength: f32, rate: f32 },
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
            Self::Glue { .. } | Self::ImpactGlue { .. } => 1,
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
            ConstraintKind::Glue { strength, .. } | ConstraintKind::ImpactGlue { strength, .. } => {
                (strength >= 0.0).then_some(strength)
            }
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

/// Which bond [`ConstraintGraph::from_adjacency`] makes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum GlueModel {
    /// [`ConstraintKind::ImpactGlue`].
    #[default]
    Impact,
    /// [`ConstraintKind::Glue`].
    Load,
}

/// Defaults for automatic glue networks.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GlueDefaults {
    /// Glue strength per square metre of shared face (N*s / m^2).
    pub strength_per_m2: f32,
    /// Impact model: share of a hit passed on per hop. Load model: damage propagation. 0..1.
    pub propagation: f32,
    pub friction: f32,
    pub model: GlueModel,
    /// Random spread of the strength per link: uniform in `1 +/- variance` (0..1), mean kept.
    pub variance: f32,
    pub variance_seed: u64,
}

impl Default for GlueDefaults {
    fn default() -> Self {
        Self {
            strength_per_m2: 400.0,
            propagation: 0.25,
            friction: 0.6,
            model: GlueModel::Impact,
            variance: 0.0,
            variance_seed: 0,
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
            let mut k = Constraint::new(c.a, Some(c.b), c.centroid, ConstraintKind::Pin);
            let id = stable_hash64(&[1, c.a.0.min(c.b.0), c.a.0.max(c.b.0)]);
            let base = defaults.strength_per_m2 * c.area;
            let strength = if base >= 0.0 {
                base * strength_factor(defaults.variance_seed, id, defaults.variance)
            } else {
                base
            };
            k.id = ConstraintId(id);
            k.kind = match defaults.model {
                GlueModel::Impact => ConstraintKind::ImpactGlue {
                    strength,
                    rate: defaults.propagation,
                },
                GlueModel::Load => ConstraintKind::Glue {
                    strength,
                    propagation: defaults.propagation,
                },
            };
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
                    if let ConstraintKind::Glue { strength, .. }
                    | ConstraintKind::ImpactGlue { strength, .. } = &mut c.kind
                        && *strength >= 0.0
                    {
                        *strength *= *s;
                    }
                    if let Some(b) = &mut c.break_impulse {
                        *b *= *s;
                    }
                }
                OverrideAction::SetBreakImpulse(b) => {
                    if let ConstraintKind::Glue { strength, .. }
                    | ConstraintKind::ImpactGlue { strength, .. } = &mut c.kind
                    {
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

/// Dynamic body: one piece, or all pieces fused by impact glue.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Body {
    x: Vec3,
    q: Quat,
    v: Vec3,
    w: Vec3,
    inv_mass: f32,
    inv_inertia_local: Mat3,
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

/// Authored piece at a fixed place in its body.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Piece {
    id: PieceId,
    body: usize,
    local_x: Vec3,
    local_q: Quat,
    radius: f32,
    /// kg; `<= 0` = static.
    mass: f32,
    /// Piece frame.
    inertia: Mat3,
}

/// Contact found by the swept test: piece, other piece (`None` = ground), normal towards the
/// other one.
#[derive(Clone, Copy)]
struct Hit {
    a: usize,
    b: Option<usize>,
    n: Vec3,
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
    /// Memory and spread of impact glue.
    #[serde(default)]
    pub glue: GlueSpread,
    /// Contacts closing slower than this (m/s) are resting contacts, not impacts.
    #[serde(default = "default_impact_speed")]
    pub impact_min_speed: f32,
}

const fn default_impact_speed() -> f32 {
    0.5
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
            glue: GlueSpread::default(),
            impact_min_speed: default_impact_speed(),
        }
    }
}

/// Deterministic CPU reference rigid solver (sequential impulses, fixed tick).
#[derive(Clone, Debug, PartialEq)]
pub struct RigidWorld {
    pub config: RigidWorldConfig,
    pub tick: u64,
    pieces: Vec<Piece>,
    bodies: Vec<Body>,
    joints: Vec<Joint>,
    /// Intact joints that switch collision off, per piece pair (low, high).
    jointed: HashMap<(usize, usize), u32>,
    /// Impact glue; `links[i]` belongs to `joints[glue_joint[i]]`.
    glue: GlueNetwork,
    glue_joint: Vec<usize>,
    /// Pairs of one body whose bounding spheres already overlap at rest. They ignore each other
    /// after a break until they have come apart once.
    grace: BTreeSet<(usize, usize)>,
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
        let mut bodies: Vec<Body> = Vec::with_capacity(descs.len());
        let mut pieces: Vec<Piece> = Vec::with_capacity(descs.len());
        for (i, d) in descs.iter().enumerate() {
            bodies.push(Body {
                x: d.position,
                q: d.orientation.normalize(),
                v: d.linear_velocity,
                w: d.angular_velocity,
                inv_mass: if d.mass > 0.0 { 1.0 / d.mass } else { 0.0 },
                inv_inertia_local: if d.mass > 0.0 && d.inertia.determinant().abs() > 1e-20 {
                    d.inertia.inverse()
                } else {
                    Mat3::ZERO
                },
            });
            pieces.push(Piece {
                id: d.id,
                body: i,
                local_x: Vec3::ZERO,
                local_q: Quat::IDENTITY,
                radius: d.radius,
                mass: d.mass,
                inertia: d.inertia,
            });
        }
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
        let mut jointed = HashMap::new();
        let mut links = Vec::new();
        let mut glue_joint = Vec::new();
        for (ji, j) in joints.iter().enumerate() {
            if let (true, Some(b)) = (j.disable_collision, j.b) {
                *jointed.entry((j.a.min(b), j.a.max(b))).or_insert(0) += 1;
            }
            if let ConstraintKind::ImpactGlue { strength, rate } = j.kind {
                links.push(GlueLink {
                    a: j.a as u32,
                    b: j.b.map(|b| b as u32),
                    strength,
                    rate,
                    broken: false,
                });
                glue_joint.push(ji);
            }
        }
        let n = pieces.len();
        let mut world = Self {
            glue: GlueNetwork::new(n, links, config.glue),
            config,
            tick: 0,
            pieces,
            bodies,
            joints,
            jointed,
            glue_joint,
            grace: BTreeSet::new(),
            layers,
            filtered: graph.filtered_layer_pairs.clone(),
            events: Vec::new(),
        };
        if !world.glue_joint.is_empty() {
            world.fuse(&(0..n).collect::<Vec<_>>());
            for i in 0..n {
                for k in i + 1..n {
                    let (a, b) = (&world.pieces[i], &world.pieces[k]);
                    if a.body == b.body
                        && world.center(i).distance(world.center(k)) < a.radius + b.radius
                    {
                        world.grace.insert((i, k));
                    }
                }
            }
        }
        world
    }

    fn center(&self, i: usize) -> Vec3 {
        let p = &self.pieces[i];
        let b = &self.bodies[p.body];
        b.x + b.q * p.local_x
    }

    fn turn(&self, i: usize) -> Quat {
        let p = &self.pieces[i];
        self.bodies[p.body].q * p.local_q
    }

    /// Velocity of the piece centre.
    fn velocity(&self, i: usize) -> Vec3 {
        let p = &self.pieces[i];
        let b = &self.bodies[p.body];
        b.v + b.w.cross(b.q * p.local_x)
    }

    /// Regroup `members` (all pieces of one or more bodies) into rigid bodies along intact
    /// impact glue. Every new body takes over the motion the old one had at its centre of mass;
    /// a group that keeps all its pieces keeps its state unchanged.
    fn fuse(&mut self, members: &[usize]) {
        let mut root: BTreeMap<usize, usize> = members.iter().map(|&m| (m, m)).collect();
        fn find(r: &BTreeMap<usize, usize>, mut i: usize) -> usize {
            while r[&i] != i {
                i = r[&i];
            }
            i
        }
        let mut pinned: BTreeSet<usize> = BTreeSet::new();
        for (li, l) in self.glue.links().iter().enumerate() {
            let a = l.a as usize;
            if l.broken || self.joints[self.glue_joint[li]].broken || !root.contains_key(&a) {
                continue;
            }
            match l.b {
                None => {
                    pinned.insert(a);
                }
                Some(b) if root.contains_key(&(b as usize)) => {
                    let (x, y) = (find(&root, a), find(&root, b as usize));
                    root.insert(x.max(y), x.min(y));
                }
                Some(_) => {}
            }
        }
        let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for &m in members {
            let r = find(&root, m);
            root.insert(m, r); // path compression
            groups.entry(r).or_default().push(m);
        }
        let mut size: BTreeMap<usize, usize> = BTreeMap::new();
        for &m in members {
            *size.entry(self.pieces[m].body).or_insert(0) += 1;
        }
        let mut free: Vec<usize> = Vec::new();
        let mut made: Vec<(Vec<usize>, Body)> = Vec::new();
        for g in groups.into_values() {
            let old = self.pieces[g[0]].body;
            let fixed = g
                .iter()
                .any(|&i| self.pieces[i].mass <= 0.0 || pinned.contains(&i));
            let same = size[&old] == g.len()
                && g.iter().all(|&i| self.pieces[i].body == old)
                && (self.bodies[old].inv_mass <= 0.0) == fixed;
            if same {
                size.remove(&old);
                continue;
            }
            let mass: f32 = g.iter().map(|&i| self.pieces[i].mass.max(0.0)).sum();
            let com = if mass > 0.0 {
                g.iter()
                    .map(|&i| self.center(i) * self.pieces[i].mass.max(0.0))
                    .sum::<Vec3>()
                    / mass
            } else {
                self.center(g[0])
            };
            let mut body = Body {
                x: com,
                q: Quat::IDENTITY,
                v: Vec3::ZERO,
                w: Vec3::ZERO,
                inv_mass: 0.0,
                inv_inertia_local: Mat3::ZERO,
            };
            if !fixed && mass > 0.0 {
                let mut inertia = Mat3::ZERO;
                let mut linear = Vec3::ZERO;
                for &i in &g {
                    let p = &self.pieces[i];
                    let rot = Mat3::from_quat(self.turn(i));
                    let d = self.center(i) - com;
                    inertia += rot * p.inertia * rot.transpose()
                        + (Mat3::from_diagonal(Vec3::splat(d.length_squared()))
                            - Mat3::from_cols(d * d.x, d * d.y, d * d.z))
                            * p.mass;
                    linear += self.velocity(i) * p.mass;
                }
                body.inv_mass = 1.0 / mass;
                if inertia.determinant().abs() > 1e-20 {
                    body.inv_inertia_local = inertia.inverse();
                }
                body.v = linear / mass;
                let spin: Vec3 = g
                    .iter()
                    .map(|&i| {
                        let p = &self.pieces[i];
                        let rot = Mat3::from_quat(self.turn(i));
                        let own = rot * (p.inertia * (rot.transpose() * self.bodies[p.body].w));
                        (self.center(i) - com).cross(self.velocity(i) * p.mass) + own
                    })
                    .sum();
                body.w = body.inv_inertia_local * spin;
            }
            made.push((g, body));
        }
        // Reuse the slots of bodies that no longer exist.
        for (slot, _) in size {
            free.push(slot);
        }
        for (g, body) in made {
            let places: Vec<(Vec3, Quat)> = g
                .iter()
                .map(|&i| (self.center(i) - body.x, self.turn(i)))
                .collect();
            // The slot may still be read by later groups: write new bodies at the end first.
            self.bodies.push(body);
            let at = self.bodies.len() - 1;
            for (&i, (x, q)) in g.iter().zip(places) {
                self.pieces[i].local_x = x;
                self.pieces[i].local_q = q;
                self.pieces[i].body = at;
            }
        }
        // Compact, highest unused slot first, so the last body is always one in use.
        while let Some(slot) = free.pop() {
            let last = self.bodies.len() - 1;
            if slot >= last {
                self.bodies.truncate(last);
                continue;
            }
            self.bodies[slot] = self.bodies[last];
            self.bodies.truncate(last);
            for p in &mut self.pieces {
                if p.body == last {
                    p.body = slot;
                }
            }
        }
    }

    /// Number of rigid bodies (fused pieces count once).
    #[must_use]
    pub fn body_count(&self) -> usize {
        self.bodies.len()
    }

    /// Pieces grouped by rigid body, sorted.
    #[must_use]
    pub fn islands(&self) -> Vec<Vec<PieceId>> {
        let mut m: BTreeMap<usize, Vec<PieceId>> = BTreeMap::new();
        for p in &self.pieces {
            m.entry(p.body).or_default().push(p.id);
        }
        let mut v: Vec<_> = m.into_values().collect();
        v.sort();
        v
    }

    /// Stored impulses and link loads of the impact glue.
    #[must_use]
    pub fn glue(&self) -> &GlueNetwork {
        &self.glue
    }

    /// Hit a piece with an impulse (N*s) through its centre: moves its body and loads the glue.
    /// Returns `false` for an unknown piece or a non-finite impulse.
    pub fn apply_impact(&mut self, id: PieceId, impulse: Vec3) -> bool {
        let Ok(i) = self.pieces.binary_search_by_key(&id, |p| p.id) else {
            return false;
        };
        if !impulse.is_finite() {
            return false;
        }
        self.apply_impulse(i, impulse, Vec3::ZERO);
        self.glue.hit(i, impulse.length());
        true
    }

    /// Body state (position, orientation, linear velocity, angular velocity).
    #[must_use]
    pub fn body(&self, id: PieceId) -> Option<(Vec3, Quat, Vec3, Vec3)> {
        self.pieces.iter().position(|p| p.id == id).map(|i| {
            (
                self.center(i),
                self.turn(i),
                self.velocity(i),
                self.bodies[self.pieces[i].body].w,
            )
        })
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

    /// Impulse `p` on piece `idx`, `r` measured from the piece centre.
    fn apply_impulse(&mut self, idx: usize, p: Vec3, r: Vec3) {
        let r = self.lever(idx) + r;
        let b = &mut self.bodies[self.pieces[idx].body];
        if b.inv_mass <= 0.0 {
            return;
        }
        let iw = b.inv_inertia_world();
        b.v += p * b.inv_mass;
        b.w += iw * r.cross(p);
    }

    /// Body centre of mass to piece centre, world axes.
    fn lever(&self, idx: usize) -> Vec3 {
        let p = &self.pieces[idx];
        self.bodies[p.body].q * p.local_x
    }

    fn apply_ang(&mut self, idx: usize, l: Vec3) {
        let b = &mut self.bodies[self.pieces[idx].body];
        if b.inv_mass <= 0.0 {
            return;
        }
        let iw = b.inv_inertia_world();
        b.w += iw * l;
    }

    /// Lever arms from the piece centres, anchor gap, relative anchor velocity, anchor on `a`.
    fn joint_frames(&self, j: &Joint) -> (Vec3, Vec3, Vec3, Vec3, Vec3) {
        let ra = self.turn(j.a) * j.local_a;
        let pa = self.center(j.a) + ra;
        let (pb, rb) = match j.b {
            Some(bi) => {
                let rb = self.turn(bi) * j.local_b;
                (self.center(bi) + rb, rb)
            }
            None => (j.local_b, Vec3::ZERO),
        };
        let va = self.velocity(j.a) + self.bodies[self.pieces[j.a].body].w.cross(ra);
        let vb = j.b.map_or(Vec3::ZERO, |bi| {
            self.velocity(bi) + self.bodies[self.pieces[bi].body].w.cross(rb)
        });
        (ra, rb, pb - pa, vb - va, pa)
    }

    fn inv_i(&self, idx: Option<usize>) -> (f32, Mat3) {
        idx.map_or((0.0, Mat3::ZERO), |i| {
            let b = &self.bodies[self.pieces[i].body];
            (b.inv_mass, b.inv_inertia_world())
        })
    }

    /// Inverse effective mass of a piece centre along `n`.
    fn inv_eff(&self, i: usize, n: Vec3) -> f32 {
        let b = &self.bodies[self.pieces[i].body];
        let rn = self.lever(i).cross(n);
        b.inv_mass + rn.dot(b.inv_inertia_world() * rn)
    }

    fn solve_point(&mut self, ji: usize, mask_axis: Option<Vec3>) {
        let j = self.joints[ji].clone();
        let (ra, rb, err, dv, _) = self.joint_frames(&j);
        let (ma, ia) = self.inv_i(Some(j.a));
        let (mb, ib) = self.inv_i(j.b);
        let (la, lb) = (
            self.lever(j.a) + ra,
            j.b.map_or(rb, |bi| self.lever(bi) + rb),
        );
        let k = Mat3::from_diagonal(Vec3::splat(ma + mb))
            - skew(la) * ia * skew(la)
            - skew(lb) * ib * skew(lb);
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
        let qa = self.turn(j.a);
        let (qb, wb) = j.b.map_or((Quat::IDENTITY, Vec3::ZERO), |bi| {
            (self.turn(bi), self.bodies[self.pieces[bi].body].w)
        });
        let target_b = qa * j.rest_rel;
        let err = rotation_error(qb * target_b.inverse());
        let dw = wb - self.bodies[self.pieces[j.a].body].w;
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
        self.pieces[a].body == self.pieces[b].body
            || self
                .jointed
                .get(&(a.min(b), a.max(b)))
                .is_some_and(|n| *n > 0)
    }

    fn unjoin(&mut self, ji: usize) {
        let j = &self.joints[ji];
        if let (true, Some(b)) = (j.disable_collision, j.b)
            && let Some(n) = self.jointed.get_mut(&(j.a.min(b), j.a.max(b)))
        {
            *n = n.saturating_sub(1);
        }
    }

    /// Whether the reference collision pass would treat bodies `a` and `b` as colliding.
    #[must_use]
    pub fn may_collide(&self, a: PieceId, b: PieceId) -> bool {
        let ia = self.pieces.iter().position(|x| x.id == a);
        let ib = self.pieces.iter().position(|x| x.id == b);
        match (ia, ib) {
            (Some(ia), Some(ib)) => self.layers_meet(ia, ib) && !self.pair_jointed(ia, ib),
            _ => false,
        }
    }

    fn layers_meet(&self, a: usize, b: usize) -> bool {
        let (la, lb) = (self.layers[a], self.layers[b]);
        !self.filtered.contains(&(la.min(lb), la.max(lb)))
    }

    fn collide(&mut self) {
        let n = self.pieces.len();
        let centers: Vec<Vec3> = (0..n).map(|i| self.center(i)).collect();
        for i in 0..n {
            for k in (i + 1)..n {
                let d = centers[k] - centers[i];
                let dist = d.length();
                let rsum = self.pieces[i].radius + self.pieces[k].radius;
                if dist >= rsum || dist < 1e-9 {
                    continue;
                }
                if !self.layers_meet(i, k) || self.pair_jointed(i, k) {
                    continue;
                }
                let n = d / dist;
                let msum = self.inv_eff(i, n) + self.inv_eff(k, n);
                if msum <= 0.0 {
                    continue;
                }
                let vn = (self.velocity(k) - self.velocity(i)).dot(n);
                let pen = rsum - dist;
                let bias = self.config.baumgarte / self.config.dt * pen;
                let jn = (-vn + bias).max(0.0) / msum;
                self.apply_impulse(i, -n * jn, Vec3::ZERO);
                self.apply_impulse(k, n * jn, Vec3::ZERO);
            }
        }
        if let Some(gy) = self.config.ground_y {
            let mu = self.config.ground_friction;
            let beta = self.config.baumgarte / self.config.dt;
            for (i, center) in centers.iter().enumerate() {
                if self.bodies[self.pieces[i].body].inv_mass <= 0.0 {
                    continue;
                }
                let pen = gy - (center.y - self.pieces[i].radius);
                if pen <= 0.0 {
                    continue;
                }
                let v = self.velocity(i);
                let k = self.inv_eff(i, Vec3::Y);
                // Speed change along the normal.
                let dv = (-v.y + beta * pen).max(0.0);
                self.apply_impulse(i, Vec3::Y * (dv / k), Vec3::ZERO);
                let vt = Vec3::new(v.x, 0.0, v.z);
                let vt_len = vt.length();
                if vt_len > 1e-9 {
                    let t = vt / vt_len;
                    let kt = self.inv_eff(i, t);
                    let drop = (mu * dv / k).min(vt_len / kt);
                    self.apply_impulse(i, -t * drop, Vec3::ZERO);
                }
            }
        }
    }

    /// Touching contacts of fused bodies, solved together so that a body on many points stays
    /// still. Closing speeds above the impact limit are handled as an impact first.
    fn rest_contacts(&mut self) {
        let n = self.pieces.len();
        let centers: Vec<Vec3> = (0..n).map(|i| self.center(i)).collect();
        let mut hits: Vec<(Hit, f32)> = Vec::new();
        for i in 0..n {
            for k in i + 1..n {
                let d = centers[k] - centers[i];
                let dist = d.length();
                let pen = self.pieces[i].radius + self.pieces[k].radius - dist;
                if pen > 0.0
                    && dist >= 1e-9
                    && !self.grace.contains(&(i, k))
                    && self.layers_meet(i, k)
                    && !self.pair_jointed(i, k)
                {
                    let n = d / dist;
                    hits.push((
                        Hit {
                            a: i,
                            b: Some(k),
                            n,
                        },
                        pen,
                    ));
                }
            }
            if let Some(gy) = self.config.ground_y {
                let pen = gy - (centers[i].y - self.pieces[i].radius);
                if pen > 0.0 && self.bodies[self.pieces[i].body].inv_mass > 0.0 {
                    let n = Vec3::NEG_Y;
                    hits.push((Hit { a: i, b: None, n }, pen));
                }
            }
        }
        if hits.is_empty() {
            return;
        }
        let closing = |w: &Self, h: &Hit| {
            let vb = h.b.map_or(Vec3::ZERO, |b| w.velocity(b));
            (w.velocity(h.a) - vb).dot(h.n)
        };
        let fast: Vec<Hit> = hits
            .iter()
            .filter(|(h, _)| closing(self, h) > self.config.impact_min_speed)
            .map(|h| h.0)
            .collect();
        if !fast.is_empty() {
            self.resolve_impact(&fast);
        }
        let beta = self.config.baumgarte / self.config.dt;
        let mut total = vec![0.0f32; hits.len()];
        let mut slip = vec![0.0f32; hits.len()];
        for _ in 0..self.config.iterations.max(1) {
            for (c, (h, pen)) in hits.iter().enumerate() {
                let k = self.inv_eff(h.a, h.n) + h.b.map_or(0.0, |b| self.inv_eff(b, h.n));
                if k <= 0.0 {
                    continue;
                }
                // Push out slowly: overlap must not turn into launch speed.
                let push = (beta * pen).min(self.config.impact_min_speed * 0.5);
                let new = (total[c] + (closing(self, h) + push) / k).max(0.0);
                let p = h.n * (new - total[c]);
                total[c] = new;
                self.apply_impulse(h.a, -p, Vec3::ZERO);
                match h.b {
                    Some(b) => self.apply_impulse(b, p, Vec3::ZERO),
                    None => {
                        let v = self.velocity(h.a);
                        let vt = Vec3::new(v.x, 0.0, v.z);
                        let len = vt.length();
                        let room = self.config.ground_friction * total[c] - slip[c];
                        if len > 1e-9 && room > 0.0 {
                            let t = vt / len;
                            let j = room.min(len / self.inv_eff(h.a, t));
                            slip[c] += j;
                            self.apply_impulse(h.a, -t * j, Vec3::ZERO);
                        }
                    }
                }
            }
        }
    }

    /// Time until the next impact within `limit` seconds and all contacts of that instant.
    fn next_impact(&self, limit: f32) -> Option<(f32, Vec<Hit>)> {
        const SAME: f32 = 1e-5;
        let n = self.pieces.len();
        let min_speed = self.config.impact_min_speed;
        let state: Vec<(Vec3, Vec3)> = (0..n).map(|i| (self.center(i), self.velocity(i))).collect();
        let mut found: Vec<(f32, Hit)> = Vec::new();
        for i in 0..n {
            let (xi, vi) = state[i];
            for k in i + 1..n {
                let (d, v) = (state[k].0 - xi, state[k].1 - vi);
                let rsum = self.pieces[i].radius + self.pieces[k].radius;
                let (a, b, c) = (
                    v.length_squared(),
                    d.dot(v),
                    d.length_squared() - rsum * rsum,
                );
                // Apart (or just touching) and closing.
                if b >= 0.0 || c < -rsum * rsum * 1e-3 {
                    continue;
                }
                let disc = b * b - a * c;
                if disc <= 0.0 {
                    continue;
                }
                let t = ((-b - disc.sqrt()) / a).max(0.0);
                if t > limit {
                    continue;
                }
                let normal = (d + v * t).normalize_or_zero();
                if -v.dot(normal) <= min_speed || !self.layers_meet(i, k) || self.pair_jointed(i, k)
                {
                    continue;
                }
                found.push((
                    t,
                    Hit {
                        a: i,
                        b: Some(k),
                        n: normal,
                    },
                ));
            }
            if let Some(gy) = self.config.ground_y
                && -vi.y > min_speed
                && self.bodies[self.pieces[i].body].inv_mass > 0.0
            {
                let gap = xi.y - self.pieces[i].radius - gy;
                let t = (gap / -vi.y).max(0.0);
                if gap > -self.pieces[i].radius * 1e-3 && t <= limit {
                    found.push((
                        t,
                        Hit {
                            a: i,
                            b: None,
                            n: Vec3::NEG_Y,
                        },
                    ));
                }
            }
        }
        let first = found.iter().map(|f| f.0).min_by(f32::total_cmp)?;
        let hits = found
            .into_iter()
            .filter(|f| f.0 <= first + SAME)
            .map(|f| f.1)
            .collect();
        Some((first, hits))
    }

    /// Solve one instant of impact (no bounce) and load the glue with what each piece took.
    fn resolve_impact(&mut self, hits: &[Hit]) {
        let mut total = vec![0.0f32; hits.len()];
        for _ in 0..16 {
            for (h, sum) in hits.iter().zip(&mut total) {
                let k = self.inv_eff(h.a, h.n) + h.b.map_or(0.0, |b| self.inv_eff(b, h.n));
                if k <= 0.0 {
                    continue;
                }
                let vb = h.b.map_or(Vec3::ZERO, |b| self.velocity(b));
                let vn = (vb - self.velocity(h.a)).dot(h.n);
                let new = (*sum - vn / k).max(0.0);
                let p = h.n * (new - *sum);
                *sum = new;
                self.apply_impulse(h.a, -p, Vec3::ZERO);
                if let Some(b) = h.b {
                    self.apply_impulse(b, p, Vec3::ZERO);
                }
            }
        }
        for (h, &j) in hits.iter().zip(&total) {
            self.glue.hit(h.a, j);
            match h.b {
                Some(b) => self.glue.hit(b, j),
                None => {
                    let v = self.velocity(h.a);
                    let vt = Vec3::new(v.x, 0.0, v.z);
                    let len = vt.length();
                    if len > 1e-9 {
                        let t = vt / len;
                        let drop =
                            (self.config.ground_friction * j).min(len / self.inv_eff(h.a, t));
                        self.apply_impulse(h.a, -t * drop, Vec3::ZERO);
                    }
                }
            }
        }
    }

    fn integrate(&mut self, dt: f32) {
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
    }

    /// Advance one fixed tick; returns events emitted this tick.
    pub fn step(&mut self) -> Vec<ConstraintEvent> {
        let dt = self.config.dt;
        let g = self.config.gravity;
        // With impact glue gravity acts half before and half after the move: free flight then
        // ends at the same place at every tick length. Load-only worlds keep the plain scheme.
        let fused = !self.glue_joint.is_empty();
        let kick = if fused { dt * 0.5 } else { dt };
        for b in &mut self.bodies {
            if b.inv_mass > 0.0 {
                b.v += g * kick;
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
                if let Some(b) = self.joints[ji].b
                    && self.pieces[b].body == self.pieces[self.joints[ji].a].body
                {
                    continue; // both ends in one rigid body
                }
                let axis_world = self.turn(self.joints[ji].a) * self.joints[ji].axis_local_a;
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
                    ConstraintKind::Spring { .. } | ConstraintKind::ImpactGlue { .. } => {}
                }
            }
        }
        let tick = self.tick;
        let mut out = Vec::new();
        let mut left = dt;
        if !fused {
            self.collide();
        } else {
            self.rest_contacts();
            // Impacts are placed at their true time inside the tick, so that the pieces struck
            // and the impulses do not depend on the tick length.
            for _ in 0..32 {
                let Some((t, hits)) = self.next_impact(left) else {
                    break;
                };
                self.integrate(t);
                left -= t;
                self.resolve_impact(&hits);
                self.settle_glue(t, &mut out);
            }
        }
        self.integrate(left);
        if fused {
            self.settle_glue(left, &mut out);
            for b in &mut self.bodies {
                if b.inv_mass > 0.0 {
                    b.v += g * kick;
                }
            }
            self.grace_update();
        }
        // Break detection in id order, then propagation (order independent).
        let lever = self.config.break_lever.max(1e-6);
        let mut broken_now = Vec::new();
        let mut parted = Vec::new();
        for (ji, j) in self.joints.iter_mut().enumerate() {
            if j.broken || matches!(j.kind, ConstraintKind::ImpactGlue { .. }) {
                continue;
            }
            let Some(th) = j.threshold else { continue };
            let impulse = j.lin_acc.length() + j.ang_acc.length() / lever;
            if impulse > th {
                j.broken = true;
                parted.push(ji);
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
        for ji in parted {
            self.unjoin(ji);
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

    /// Let `dt` seconds pass for the stored impulses, take in new hits, and split bodies whose
    /// glue broke. Called at the moment of every impact, not at the end of the tick.
    fn settle_glue(&mut self, dt: f32, out: &mut Vec<ConstraintEvent>) {
        let mut loose: Vec<usize> = Vec::new();
        for (li, impulse) in self.glue.step(dt) {
            let ji = self.glue_joint[li];
            self.joints[ji].broken = true;
            self.unjoin(ji);
            loose.push(self.pieces[self.joints[ji].a].body);
            out.push(ConstraintEvent {
                tick: self.tick,
                constraint: self.joints[ji].id,
                kind: ConstraintEventKind::Broken {
                    impulse,
                    threshold: self.glue.links()[li].strength,
                },
            });
        }
        if !loose.is_empty() {
            let members: Vec<usize> = (0..self.pieces.len())
                .filter(|&i| loose.contains(&self.pieces[i].body))
                .collect();
            self.fuse(&members);
        }
    }

    fn grace_update(&mut self) {
        if self.grace.is_empty() {
            return;
        }
        let gone: Vec<(usize, usize)> = self
            .grace
            .iter()
            .copied()
            .filter(|&(a, b)| {
                self.pieces[a].body != self.pieces[b].body
                    && self.center(a).distance(self.center(b))
                        >= self.pieces[a].radius + self.pieces[b].radius
            })
            .collect();
        for g in gone {
            self.grace.remove(&g);
        }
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

    /// 6 m beam of twelve 0.5 m blocks (60 kg each) along x.
    fn beam(strength: f32, y: f32, wall: bool) -> (ConstraintGraph, Vec<RigidBodyDesc>) {
        let mut g = ConstraintGraph::new();
        let mut bodies = Vec::new();
        let kind = ConstraintKind::ImpactGlue {
            strength,
            rate: 0.5,
        };
        for i in 0..12u64 {
            let x = i as f32 * 0.5;
            bodies.push(RigidBodyDesc::uniform(
                PieceId(i),
                Vec3::new(x, y, 0.0),
                60.0,
                0.25,
            ));
            if i > 0 {
                g.insert(Constraint::new(
                    PieceId(i - 1),
                    Some(PieceId(i)),
                    Vec3::new(x - 0.25, y, 0.0),
                    kind,
                ));
            }
        }
        if wall {
            let mut c = Constraint::new(PieceId(0), None, Vec3::new(-0.25, y, 0.0), kind);
            c.kind = ConstraintKind::ImpactGlue {
                strength: -1.0,
                rate: 0.0,
            };
            g.insert(c);
        }
        (g, bodies)
    }

    fn at_hz(hz: f32) -> RigidWorldConfig {
        RigidWorldConfig {
            dt: 1.0 / hz,
            ground_y: Some(0.0),
            ..RigidWorldConfig::default()
        }
    }

    #[test]
    fn weight_never_breaks_impact_glue_in_60_s() {
        // Strength far below the weight times any tick: 600 kg carry 5.9 kN.
        for wall in [true, false] {
            let (g, bodies) = beam(0.5, if wall { 3.0 } else { 0.25 }, wall);
            let mut w = RigidWorld::new(&g, &bodies, at_hz(60.0));
            assert_eq!(w.body_count(), 1);
            w.run(3600);
            assert!(w.break_log().is_empty(), "wall {wall}");
            let tip = w.body(PieceId(11)).unwrap().0;
            assert!((tip.x - 5.5).abs() < 0.02, "{tip}");
            assert!(
                (tip.y - if wall { 3.0 } else { 0.25 }).abs() < 0.02,
                "{tip}"
            );
        }
        // The load model on the same beam does break: that is the difference.
        let (mut g, bodies) = beam(0.5, 3.0, true);
        for c in g.constraints.values_mut() {
            if c.b.is_some() {
                c.kind = ConstraintKind::Glue {
                    strength: 0.5,
                    propagation: 0.0,
                };
            } else {
                c.kind = ConstraintKind::Pin;
            }
        }
        let mut w = RigidWorld::new(&g, &bodies, at_hz(60.0));
        w.run(60);
        assert!(!w.break_log().is_empty());
    }

    /// Wall of 20 x 12 blocks, foot row bonded to the world, varied glue.
    fn wall(strength: f32) -> (ConstraintGraph, Vec<RigidBodyDesc>) {
        let id = |x: u64, y: u64| PieceId(x + 20 * y);
        let mut contacts = Vec::new();
        let mut bodies = Vec::new();
        for y in 0..12u64 {
            for x in 0..20u64 {
                let c = Vec3::new(x as f32 * 0.2, 0.1 + y as f32 * 0.2, 0.0);
                bodies.push(RigidBodyDesc::uniform(id(x, y), c, 19.2, 0.1));
                if x > 0 {
                    contacts.push((id(x - 1, y), id(x, y), c - Vec3::X * 0.1));
                }
                if y > 0 {
                    contacts.push((id(x, y - 1), id(x, y), c - Vec3::Y * 0.1));
                }
            }
        }
        let contacts: Vec<PieceContact> = contacts
            .into_iter()
            .map(|(a, b, centroid)| PieceContact {
                a,
                b,
                area: 0.04,
                centroid,
            })
            .collect();
        let mut g = ConstraintGraph::from_adjacency(
            &contacts,
            &GlueDefaults {
                strength_per_m2: strength / 0.04,
                propagation: 1.0,
                variance: 0.8,
                variance_seed: 3,
                ..GlueDefaults::default()
            },
        );
        for x in 0..20 {
            g.insert(Constraint::new(
                id(x, 0),
                None,
                Vec3::new(x as f32 * 0.2, 0.0, 0.0),
                ConstraintKind::ImpactGlue {
                    strength: -1.0,
                    rate: 0.0,
                },
            ));
        }
        (g, bodies)
    }

    #[test]
    fn same_hit_breaks_the_same_links_at_30_to_240_hz() {
        let mut sets: Vec<BTreeSet<ConstraintId>> = Vec::new();
        let mut links = 0;
        for hz in [30.0, 60.0, 120.0, 240.0] {
            let (g, mut bodies) = wall(60.0);
            links = g.constraints.len() - 20;
            // 60 kg ball at 20 m/s: 0.67 m per tick at 30 Hz, more than the wall is thick.
            let mut ball =
                RigidBodyDesc::uniform(PieceId(9999), Vec3::new(1.93, 1.27, 3.0), 60.0, 0.15);
            ball.linear_velocity = Vec3::new(0.0, 0.7, -20.0);
            bodies.push(ball);
            let mut w = RigidWorld::new(
                &g,
                &bodies,
                RigidWorldConfig {
                    glue: GlueSpread {
                        half_life: 0.1,
                        hops: 4,
                    },
                    ..at_hz(hz)
                },
            );
            assert_eq!(w.body_count(), 2);
            w.run((0.25 * hz) as u64);
            sets.push(w.break_log().into_iter().map(|e| e.1).collect());
            eprintln!(
                "{hz} Hz: {} of {links} broken, {} bodies",
                sets.last().unwrap().len(),
                w.body_count()
            );
        }
        assert!(sets[0].len() >= 10 && sets[0].len() < links / 2);
        for s in &sets[1..] {
            let differ = s.symmetric_difference(&sets[0]).count();
            let all = s.union(&sets[0]).count();
            assert!(differ * 20 <= all, "{differ} of {all} differ");
        }
    }

    #[test]
    fn broken_glue_splits_the_body_and_keeps_momentum() {
        let (mut g, mut bodies) = beam(100.0, 5.0, false);
        // One weak spot in the middle.
        let weak = g
            .constraints
            .values()
            .find(|c| c.a == PieceId(5))
            .unwrap()
            .id;
        g.apply_override(&ConstraintOverride {
            selector: ConstraintSelector::Ids(vec![weak]),
            action: OverrideAction::ScaleStrength(0.1),
        });
        for b in &mut bodies {
            b.linear_velocity = Vec3::new(1.0, 0.0, 0.0);
        }
        let cfg = RigidWorldConfig {
            gravity: Vec3::ZERO,
            ground_y: None,
            ..RigidWorldConfig::default()
        };
        let mut w = RigidWorld::new(&g, &bodies, cfg);
        let p0 = w.linear_momentum();
        assert!(w.apply_impact(PieceId(5), Vec3::new(0.0, 0.0, 30.0)));
        assert!(!w.apply_impact(PieceId(77), Vec3::X));
        w.run(30);
        assert_eq!(w.break_log().len(), 1);
        assert_eq!(w.islands().iter().map(Vec::len).collect::<Vec<_>>(), [6, 6]);
        let dp = w.linear_momentum() - p0 - Vec3::Z * 30.0;
        assert!(dp.length() < 0.02, "{dp}");
        // Halves stay rigid: the ends of one half keep their distance.
        let d = w
            .body(PieceId(0))
            .unwrap()
            .0
            .distance(w.body(PieceId(5)).unwrap().0);
        assert!((d - 2.5).abs() < 1e-3, "{d}");
        assert!(w.glue().stored().iter().all(|v| v.is_finite()));
    }
}
