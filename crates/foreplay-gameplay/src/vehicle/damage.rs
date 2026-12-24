//! Crush zones, dents, detachable parts, glass and debris bodies.
//!
//! Mirrors `ChassisDamageState`, `DetachablePartKind::{primary_zone,
//! detach_threshold}`, `FernbankVehicleMode::{apply_impact_impulse,
//! local_point_to_crush_zone, deform_local_chassis_vertex, spawn_debris_piece,
//! step_debris}` (foreplay-player/src/fernbank_vehicles.rs): 8 perimeter
//! crush zones fed by impulse above 1.2 kN·s, neighbours taking a share,
//! parts bending at 55 % of their threshold and shearing off at it, the
//! windshield cracking then shattering, engine smoke/fire from front crush.
//! Additions: local dents that follow the exact impact point, per-pane side
//! and rear glass, and debris that tumbles as real rigid boxes on the terrain.

use crate::WorldQuery;
use crate::math::{Digest, hash11};
use crate::vehicle::spec::VehicleSpec;
use bevy_math::{Quat, Vec2, Vec3};

pub const CRUSH_ZONE_COUNT: usize = 8;
pub const ENGINE_SMOKE_CRUSH: f32 = 0.65;
pub const ENGINE_FIRE_CRUSH: f32 = 0.80;
/// Impulse (N·s) below which nothing deforms.
pub const IMPACT_THRESHOLD: f32 = 1_200.0;

/// Body parts that can come off.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PartKind {
    Hood = 0,
    Trunk = 1,
    DoorLeft = 2,
    DoorRight = 3,
    BumperFront = 4,
    BumperRear = 5,
    WheelFL = 6,
    WheelFR = 7,
    WheelRL = 8,
    WheelRR = 9,
    SideMirrorLeft = 10,
    SideMirrorRight = 11,
    HubcapFL = 12,
    HubcapFR = 13,
    HubcapRL = 14,
    HubcapRR = 15,
    /// Any other piece of a car made of its real parts.
    Scrap = 16,
}

impl PartKind {
    /// Structural parts present on the procedural chassis.
    pub const ALL: [Self; 10] = [
        Self::Hood,
        Self::Trunk,
        Self::DoorLeft,
        Self::DoorRight,
        Self::BumperFront,
        Self::BumperRear,
        Self::WheelFL,
        Self::WheelFR,
        Self::WheelRL,
        Self::WheelRR,
    ];
    /// Optional trim whose location comes from the authored asset.
    pub const TRIM: [Self; 6] = [
        Self::SideMirrorLeft,
        Self::SideMirrorRight,
        Self::HubcapFL,
        Self::HubcapFR,
        Self::HubcapRL,
        Self::HubcapRR,
    ];

    #[must_use]
    pub const fn hubcap_corner(self) -> Option<usize> {
        match self {
            Self::HubcapFL => Some(0),
            Self::HubcapFR => Some(1),
            Self::HubcapRL => Some(2),
            Self::HubcapRR => Some(3),
            _ => None,
        }
    }
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }
    #[must_use]
    pub const fn is_wheel(self) -> bool {
        matches!(
            self,
            Self::WheelFL | Self::WheelFR | Self::WheelRL | Self::WheelRR
        )
    }
    /// Wheel corner (0 FL, 1 FR, 2 RL, 3 RR).
    #[must_use]
    pub const fn wheel(i: usize) -> Self {
        match i {
            0 => Self::WheelFL,
            1 => Self::WheelFR,
            2 => Self::WheelRL,
            _ => Self::WheelRR,
        }
    }
    /// Crush zone driving the latch. Zones clockwise from front-left:
    /// 0 FL, 1 F, 2 FR, 3 right side, 4 RR, 5 R, 6 RL, 7 left side.
    #[must_use]
    pub const fn primary_zone(self) -> usize {
        match self {
            Self::Hood | Self::BumperFront | Self::Scrap => 1,
            Self::Trunk | Self::BumperRear => 5,
            Self::DoorLeft | Self::SideMirrorLeft => 7,
            Self::DoorRight | Self::SideMirrorRight => 3,
            Self::WheelFL | Self::HubcapFL => 0,
            Self::WheelFR | Self::HubcapFR => 2,
            Self::WheelRL | Self::HubcapRL => 6,
            Self::WheelRR | Self::HubcapRR => 4,
        }
    }
    /// Crush felt by the part's latches. Hood, trunk and bumpers span the
    /// whole nose/tail, so an offset hit still loads them through the
    /// neighbouring corner zone (at 85 %).
    #[must_use]
    pub fn load(self, zones: &[f32; CRUSH_ZONE_COUNT]) -> f32 {
        let z = self.primary_zone();
        match self {
            Self::Hood | Self::BumperFront | Self::Trunk | Self::BumperRear => {
                zones[z].max(0.85 * zones[z - 1].max(zones[z + 1]))
            }
            _ => zones[z],
        }
    }
    /// Crush at which the part shears off.
    #[must_use]
    pub const fn detach_threshold(self) -> f32 {
        match self {
            Self::BumperFront | Self::BumperRear => 0.28,
            Self::Hood | Self::Trunk => 0.42,
            Self::DoorLeft | Self::DoorRight => 0.48,
            _ => 0.74,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Attach {
    #[default]
    Intact,
    Bent,
    Detached,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GlassState {
    #[default]
    Intact,
    Cracked,
    Shattered,
}

/// Glass panes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Pane {
    Windshield = 0,
    Rear = 1,
    Left = 2,
    Right = 3,
}

impl Pane {
    pub const ALL: [Self; 4] = [Self::Windshield, Self::Rear, Self::Left, Self::Right];
}

/// A dent at a body-local point, pushing the skin along `dir`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dent {
    pub at: Vec3,
    pub dir: Vec3,
    pub depth: f32,
    pub radius: f32,
}

/// Damage state of one car.
#[derive(Clone, Debug, PartialEq)]
pub struct Damage {
    pub zones: [f32; CRUSH_ZONE_COUNT],
    pub parts: [Attach; 10],
    /// Accumulated local fastener strain, indexed by [`PartKind::TRIM`].
    pub trim_strain: [f32; PartKind::TRIM.len()],
    pub glass: [GlassState; 4],
    pub dents: Vec<Dent>,
    pub front_peak: f32,
    pub engine_smoke: bool,
    pub engine_fire: bool,
    pub impacts: u32,
    pub last_impulse: f32,
    /// Bumps whenever the body shape or attached parts change (mesh cache key).
    pub revision: u32,
}

impl Default for Damage {
    fn default() -> Self {
        Self {
            zones: [0.0; CRUSH_ZONE_COUNT],
            parts: [Attach::Intact; 10],
            trim_strain: [0.0; PartKind::TRIM.len()],
            glass: [GlassState::Intact; 4],
            dents: Vec::new(),
            front_peak: 0.0,
            engine_smoke: false,
            engine_fire: false,
            impacts: 0,
            last_impulse: 0.0,
            revision: 0,
        }
    }
}

/// What one impact did (for events).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ImpactOutcome {
    pub detached: Vec<PartKind>,
    pub cracked: Vec<Pane>,
    pub shattered: Vec<Pane>,
    pub crush: f32,
}

/// Mechanical cost of the damage (xtricky `vehicle-damage.js`): crushed
/// corners lose suspension travel, a bent front pulls and wanders.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Penalties {
    /// Per wheel (FL, FR, RL, RR) fraction of suspension travel left.
    pub travel_scale: [f32; 4],
    /// Steady steering pull (rad, + = right).
    pub steer_bias: f32,
    /// Steering wander amplitude (rad).
    pub steer_slop: f32,
}

impl Damage {
    #[must_use]
    pub fn detached(&self, p: PartKind) -> bool {
        self.attachment(p) == Attach::Detached
    }

    #[must_use]
    pub fn attachment(&self, part: PartKind) -> Attach {
        let index = part.index();
        if index < PartKind::ALL.len() {
            return self.parts[index];
        }
        let strain = self.trim_strain[index - PartKind::ALL.len()];
        if strain >= 1.0 {
            Attach::Detached
        } else if strain >= 0.55 {
            Attach::Bent
        } else {
            Attach::Intact
        }
    }

    /// Apply the contact impulse to optional trim around the actual impact
    /// point. Mounts and contact use the same body-local frame in metres.
    /// Each mount receives at most one load per contact manifold.
    pub fn apply_trim_impact(
        &mut self,
        local: Vec3,
        impulse: f32,
        mounts: &[(PartKind, Vec3)],
    ) -> Vec<PartKind> {
        if !local.is_finite() || !impulse.is_finite() || impulse <= IMPACT_THRESHOLD {
            return Vec::new();
        }
        let mut detached = Vec::new();
        for (index, part) in PartKind::TRIM.into_iter().enumerate() {
            let old = self.trim_strain[index];
            if old >= 1.0 {
                continue;
            }
            let (sigma, failure_impulse) = if part.hubcap_corner().is_some() {
                (0.44_f32, 5_400.0)
            } else {
                (0.36_f32, 4_000.0)
            };
            let distance_sq = mounts
                .iter()
                .filter_map(|&(kind, mount)| {
                    (kind == part && mount.is_finite()).then(|| mount.distance_squared(local))
                })
                .fold(f32::INFINITY, f32::min);
            if distance_sq > (sigma * 2.5).powi(2) {
                continue;
            }
            let weight = (-0.5 * distance_sq / sigma.powi(2)).exp();
            let load = (impulse * weight - IMPACT_THRESHOLD).max(0.0) / failure_impulse;
            let strain = (old + load).min(1.0);
            self.trim_strain[index] = strain;
            if old != strain {
                self.revision = self.revision.wrapping_add(1);
            }
            if strain >= 1.0 {
                detached.push(part);
            }
        }
        detached
    }

    /// Corner strain (FL, FR, RL, RR) from the crush zones.
    #[must_use]
    pub fn corner_strain(&self) -> [f32; 4] {
        let z = &self.zones;
        [
            z[0].max(0.5 * z[7]).max(0.4 * z[1]),
            z[2].max(0.5 * z[3]).max(0.4 * z[1]),
            z[6].max(0.5 * z[7]).max(0.4 * z[5]),
            z[4].max(0.5 * z[3]).max(0.4 * z[5]),
        ]
    }

    /// Mirrors the strain -> penalty map of `vehicle-damage.js`:
    /// `travelScale = 1 - 0.5*strain`, `steerBias = (fr - fl)*0.18`,
    /// `steerSlop = (fl + fr)*0.08`.
    #[must_use]
    pub fn penalties(&self) -> Penalties {
        let c = self.corner_strain();
        // light scuffs (under 0.08) cost nothing
        let s = c.map(|x| ((x - 0.08) / 0.92).clamp(0.0, 1.0));
        Penalties {
            travel_scale: s.map(|x| 1.0 - 0.5 * x),
            steer_bias: (s[1] - s[0]) * 0.18,
            steer_slop: (s[0] + s[1]) * 0.08,
        }
    }

    #[must_use]
    pub fn wheels_attached(&self) -> usize {
        (0..4)
            .filter(|&i| !self.detached(PartKind::wheel(i)))
            .count()
    }

    /// Mirrors `local_point_to_crush_zone`.
    #[must_use]
    pub fn zone_of(local: Vec3, spec: &VehicleSpec) -> usize {
        let nx = -local.x / spec.half_extents[0].max(0.1); // +x local is the left side
        let nz = local.z / spec.half_extents[2].max(0.1);
        if nz >= 0.4 {
            if nx < -0.35 {
                0
            } else if nx > 0.35 {
                2
            } else {
                1
            }
        } else if nz <= -0.4 {
            if nx < -0.35 {
                6
            } else if nx > 0.35 {
                4
            } else {
                5
            }
        } else if nx >= 0.0 {
            3
        } else {
            7
        }
    }

    /// Apply a structural impulse at a body-local point. `local_n` is the
    /// body-local direction the hit pushes the skin (into the car).
    pub fn apply_impact(
        &mut self,
        local: Vec3,
        local_in: Vec3,
        impulse: f32,
        spec: &VehicleSpec,
    ) -> ImpactOutcome {
        let mut out = ImpactOutcome::default();
        if !local.is_finite()
            || !local_in.is_finite()
            || !impulse.is_finite()
            || impulse <= IMPACT_THRESHOLD
        {
            return out;
        }
        let z = Self::zone_of(local, spec);
        // Door skins have a fraction of the crumple depth of the nose and
        // tail rails, so the same impulse buckles a side zone further.
        let side = if z == 3 || z == 7 { 1.5 } else { 1.0 };
        let delta = (side * (impulse - IMPACT_THRESHOLD) / (46_000.0 * spec.ram_resistance))
            .clamp(0.0, 0.95);
        out.crush = delta;
        let (prev, next) = (
            (z + CRUSH_ZONE_COUNT - 1) % CRUSH_ZONE_COUNT,
            (z + 1) % CRUSH_ZONE_COUNT,
        );
        self.zones[z] = (self.zones[z] + delta).min(1.0);
        self.zones[prev] = (self.zones[prev] + delta * 0.58).min(1.0);
        self.zones[next] = (self.zones[next] + delta * 0.58).min(1.0);
        self.impacts += 1;
        self.last_impulse = impulse;
        // local dent at the exact contact
        let depth = (delta * 0.45).min(0.38);
        if depth > 0.01 {
            let dir = local_in.normalize_or(Vec3::NEG_Z);
            if let Some(d) = self.dents.iter_mut().find(|d| d.at.distance(local) < 0.35) {
                d.depth = (d.depth + depth).min(0.5);
            } else {
                if self.dents.len() >= 24 {
                    self.dents.remove(0);
                }
                self.dents.push(Dent {
                    at: local,
                    dir,
                    depth,
                    radius: 0.45 + delta * 0.5,
                });
            }
        }
        self.front_peak = self.zones[0].max(self.zones[1]).max(self.zones[2]);
        self.engine_smoke = self.front_peak > ENGINE_SMOKE_CRUSH;
        self.engine_fire = self.front_peak > ENGINE_FIRE_CRUSH;
        let max_crush = self.zones.iter().copied().fold(0.0, f32::max);
        // glass
        let set = |pane: Pane,
                   crack: bool,
                   shatter: bool,
                   out: &mut ImpactOutcome,
                   glass: &mut [GlassState; 4]| {
            let g = &mut glass[pane as usize];
            if shatter && *g != GlassState::Shattered {
                *g = GlassState::Shattered;
                out.shattered.push(pane);
            } else if crack && *g == GlassState::Intact {
                *g = GlassState::Cracked;
                out.cracked.push(pane);
            }
        };
        let zs = self.zones;
        set(
            Pane::Windshield,
            self.front_peak > 0.22 || max_crush > 0.45,
            self.front_peak > 0.5 || impulse > 30_000.0 && z <= 2,
            &mut out,
            &mut self.glass,
        );
        set(
            Pane::Rear,
            zs[5] > 0.2,
            zs[5] > 0.45 || zs[4].max(zs[6]) > 0.6,
            &mut out,
            &mut self.glass,
        );
        set(
            Pane::Left,
            zs[7] > 0.12 || zs[0] > 0.3,
            zs[7] > 0.3 || zs[6] > 0.55,
            &mut out,
            &mut self.glass,
        );
        set(
            Pane::Right,
            zs[3] > 0.12 || zs[2] > 0.3,
            zs[3] > 0.3 || zs[4] > 0.55,
            &mut out,
            &mut self.glass,
        );
        // parts
        for p in PartKind::ALL {
            let i = p.index();
            if self.parts[i] == Attach::Detached {
                continue;
            }
            let c = p.load(&self.zones);
            let th = p.detach_threshold();
            if c >= th {
                self.parts[i] = Attach::Detached;
                out.detached.push(p);
            } else if c >= th * 0.55 {
                self.parts[i] = Attach::Bent;
            }
        }
        self.revision = self.revision.wrapping_add(1);
        out
    }

    /// Displace a body-local skin vertex by the crush zones and dents.
    /// Mirrors `deform_local_chassis_vertex` (inward pull towards the core +
    /// metal buckle), plus the dents.
    #[must_use]
    pub fn deform(&self, p: Vec3, spec: &VehicleSpec) -> Vec3 {
        const ANCHORS: [[f32; 2]; CRUSH_ZONE_COUNT] = [
            [-0.85, 0.9],
            [0.0, 1.0],
            [0.85, 0.9],
            [1.0, 0.0],
            [0.85, -0.9],
            [0.0, -1.0],
            [-0.85, -0.9],
            [-1.0, 0.0],
        ];
        let hx = spec.half_extents[0].max(0.1);
        let hz = spec.half_extents[2].max(0.1);
        let nx = (-p.x / hx).clamp(-1.2, 1.2);
        let nz = (p.z / hz).clamp(-1.2, 1.2);
        let mut wc = 0.0;
        let mut ws = 0.0;
        for (i, a) in ANCHORS.iter().enumerate() {
            let d2 = (nx - a[0]).powi(2) + (nz - a[1]).powi(2);
            let w = (-d2 * 2.4).exp();
            wc += self.zones[i] * w;
            ws += w;
        }
        let crush = if ws > 1e-5 {
            (wc / ws).clamp(0.0, 1.0)
        } else {
            0.0
        };
        // the outer skin moves, the cabin core holds
        let edge = (nx.abs().max(nz.abs()) - 0.25).max(0.0) / 0.75;
        let mut q = p;
        if crush > 1e-4 {
            let k = crush * edge.min(1.0);
            let s = 1.0 - k * 0.32;
            // Smooth structural compression. The contact dents below supply
            // local curvature without a repeating wave along untouched panels.
            q = Vec3::new(p.x * s, p.y - k * 0.05, p.z * s);
        }
        for d in &self.dents {
            let r2 = (p - d.at).length_squared() / (d.radius * d.radius);
            if r2 < 4.0 {
                q += d.dir * d.depth * (-r2 * 1.5).exp();
            }
        }
        q
    }

    pub fn digest(&self, h: &mut Digest) {
        for z in self.zones {
            h.f(z);
        }
        for p in self.parts {
            h.bytes(&[p as u8]);
        }
        for g in self.glass {
            h.bytes(&[g as u8]);
        }
        if self.trim_strain.iter().any(|&strain| strain > 0.0) {
            for strain in self.trim_strain {
                h.f(strain);
            }
        }
    }
}

/// A part that came off and tumbles on its own.
#[derive(Clone, Debug, PartialEq)]
pub struct Debris {
    pub part: PartKind,
    pub pos: Vec3,
    pub rot: Quat,
    pub vel: Vec3,
    pub ang: Vec3,
    /// Collision box half extents (part local).
    pub half: Vec3,
    /// Offset from the part's mesh origin to the box centre (part local).
    pub center: Vec3,
    pub mass: f32,
    pub age: f32,
    pub sleeping: bool,
    /// What it lands on (part local): its outermost points. Empty: the corners of the box.
    pub feet: Vec<Vec3>,
}

impl Debris {
    #[must_use]
    pub fn new(part: PartKind, pos: Vec3, rot: Quat, vel: Vec3, half: Vec3, seed: u32) -> Self {
        let ang = Vec3::new(
            hash11(seed) * 7.0,
            hash11(seed + 1) * 6.0,
            hash11(seed + 2) * 8.0,
        );
        let vol = 8.0 * half.x * half.y * half.z;
        let mass = match part {
            PartKind::SideMirrorLeft | PartKind::SideMirrorRight => 0.85,
            part if part.hubcap_corner().is_some() => 1.4,
            part if part.is_wheel() => 22.0,
            _ => (vol * 260.0).clamp(6.0, 40.0),
        };
        Self {
            part,
            pos,
            rot,
            vel,
            ang,
            half,
            center: Vec3::ZERO,
            mass,
            age: 0.0,
            sleeping: false,
            feet: vec![],
        }
    }

    /// Land on the outermost of these points (part local) instead of on the box round them.
    pub fn stand_on(&mut self, points: &[Vec3]) {
        self.feet.clear();
        for k in 0..27 {
            let d = Vec3::new((k % 3) as f32 - 1.0, (k / 3 % 3) as f32 - 1.0, (k / 9) as f32 - 1.0);
            let far = points.iter().copied().max_by(|a, b| a.dot(d).total_cmp(&b.dot(d)));
            self.feet.extend(far.filter(|p| d != Vec3::ZERO && !self.feet.contains(p)));
        }
    }

    /// Keep a released panel outside the parent chassis while it is in flight.
    /// Project the oriented part bounds onto the body's three local axes.
    pub(super) fn contact_chassis(
        &mut self,
        origin: Vec3,
        rotation: Quat,
        half: Vec3,
        velocity: Vec3,
    ) {
        let inverse = rotation.inverse();
        let relative_rotation = inverse * self.rot;
        let extent = (relative_rotation * Vec3::X).abs() * self.half.x
            + (relative_rotation * Vec3::Y).abs() * self.half.y
            + (relative_rotation * Vec3::Z).abs() * self.half.z;
        let local = inverse * (self.pos + self.rot * self.center - origin);
        let overlap = half + extent - local.abs();
        if overlap.min_element() <= 0.0 {
            return;
        }
        let axis = if overlap.x <= overlap.y && overlap.x <= overlap.z {
            Vec3::X
        } else if overlap.y <= overlap.z {
            Vec3::Y
        } else {
            Vec3::Z
        };
        let normal = rotation * axis * if local.dot(axis) >= 0.0 { 1.0 } else { -1.0 };
        self.pos += normal * (overlap.dot(axis) + 0.002);
        let inbound = (self.vel - velocity).dot(normal).min(0.0);
        self.vel -= normal * 1.19 * inbound;
        self.sleeping = false;
    }

    /// Box-on-terrain rigid body step: gravity, corner contacts with
    /// restitution + Coulomb friction, prop push-out, sleeping.
    pub fn step(&mut self, world: &dyn WorldQuery, dt: f32) {
        self.age += dt;
        if self.sleeping {
            return;
        }
        self.vel.y -= crate::math::G * dt;
        self.pos += self.vel * dt;
        let w = self.ang;
        self.rot = (Quat::from_scaled_axis(w * dt) * self.rot).normalize();
        let h = self.half;
        let inv_m = 1.0 / self.mass;
        // box inertia (diagonal, body frame) inverse
        let ix = self.mass * (h.y * h.y + h.z * h.z) / 3.0;
        let iy = self.mass * (h.x * h.x + h.z * h.z) / 3.0;
        let iz = self.mass * (h.x * h.x + h.y * h.y) / 3.0;
        let inv_i = |v: Vec3, rot: Quat| -> Vec3 {
            let l = rot.inverse() * v;
            rot * Vec3::new(l.x / ix.max(1e-3), l.y / iy.max(1e-3), l.z / iz.max(1e-3))
        };
        // pushing back, and close enough to the ground to rest on
        let (mut contacts, mut near) = (0, 0);
        let box_corners = [0, 1, 2, 3, 4, 5, 6, 7].map(|k| {
            let side = |bit: i32| if k & bit == 0 { -1.0 } else { 1.0 };
            self.center + h * Vec3::new(side(4), side(2), side(1))
        });
        let feet = std::mem::take(&mut self.feet);
        for foot in if feet.is_empty() { &box_corners[..] } else { &feet } {
            let r = self.rot * *foot;
            let c = self.pos + r;
            let g = world.ground_below(Vec3::new(c.x, c.y + 0.6, c.z));
            near += usize::from(c.y < g + 0.015);
            if c.y >= g {
                continue;
            }
            contacts += 1;
            let n = if (g - world.height(c.x, c.z)).abs() < 0.05 {
                world.normal(c.x, c.z)
            } else {
                Vec3::Y
            };
            self.pos.y += (g - c.y) * 0.5;
            let vc = self.vel + self.ang.cross(r);
            let vn = vc.dot(n);
            if vn < 0.0 {
                let k = inv_m + n.dot(inv_i(r.cross(n), self.rot).cross(r));
                // what only settles does not bounce
                let bounce = if vn < -0.3 { 0.3 } else { 0.0 };
                let j = -(1.0 + bounce) * vn / k;
                let mut imp = n * j;
                let vt = vc - n * vn;
                let vtl = vt.length();
                if vtl > 1e-4 {
                    let t = vt / vtl;
                    let kt = inv_m + t.dot(inv_i(r.cross(t), self.rot).cross(r));
                    let jt = (vtl / kt).min(0.6 * j);
                    imp -= t * jt;
                }
                self.vel += imp * inv_m;
                self.ang += inv_i(r.cross(imp), self.rot);
            }
        }
        self.feet = feet;
        let push = world.push_out(self.pos, h.max_element());
        if push != Vec2::ZERO {
            self.pos += Vec3::new(push.x, 0.0, push.y);
            let n = Vec3::new(push.x, 0.0, push.y).normalize();
            let vn = self.vel.dot(n);
            if vn < 0.0 {
                self.vel -= n * vn * 1.3;
            }
        }
        if contacts > 0 {
            self.ang *= 1.0 - 2.0 * dt;
        }
        if near >= 3
            && self.vel.length_squared() < 0.04
            && self.ang.length_squared() < 0.04
            && self.age > 1.0
        {
            self.sleeping = true;
            self.vel = Vec3::ZERO;
            self.ang = Vec3::ZERO;
        }
    }
}
