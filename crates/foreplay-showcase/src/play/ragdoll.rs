//! Physical character reactions: zone hit flinches, capture-point stumbles,
//! full ragdoll falls and a get-up that hands back to the animation stack.
//!
//! Three layers, one controller ([`Physique`]) per character:
//! - **Flinch** (small hits): per-segment PD springs
//!   (`RagdollJointState::step_pd_torque` / `PdDriveGains`,
//!   foreplay-physics/src/active_ragdoll_locomotion.rs) kicked by the hit's
//!   torque about the struck zone and added on top of whatever the animation
//!   plays. A head shot snaps the head and neck, a shoulder hit spins the
//!   chest and throws the arm, a leg hit buckles the knee and drops the hips.
//! - **Stumble** (medium pushes): `BalanceController` (same file) watches the
//!   capture point `x_com + v_com / sqrt(g/h)` against the feet. Stepping to
//!   recover and stumbling hand the game a disturbance velocity that the
//!   body walks off with protective steps (arms out, torso lagging the push).
//! - **Ragdoll** (big hits, cars, blasts, falls from height): a 15-point
//!   Verlet body with distance constraints, hinge and cone limits, mass per
//!   point from `HumanoidSegment::mass_kg`, ground / prop / water contact
//!   through any [`WorldQuery`]. Ideas from `hyper_deer.rs`
//!   (foreplay-player): a reduced, constrained fall that keeps its anchors
//!   above the floor, then rests. Once settled the body gets up (face down:
//!   push up, all fours, kneel, stand; face up: sit up, kneel, stand) along
//!   keyframed poses that start from the resting ragdoll pose.
//!
//! Every layer produces a pose on the 30-joint procedural rig
//! ([`super::hero::rig`]); imported (Meshy) bodies pick it up through
//! [`super::hero::model::ModelBody`]'s retarget, and their switches in and out
//! go through the engine inertializer (`motion::Inertia::trigger`).

use super::hero::anim::{set_arm, set_leg, set_spine, LEFT, RIGHT};
use super::hero::rig::{self, frame_rot, two_bone_ik, Globals, Pose, Skeleton, NJ, PARENT};
use bevy_math::{Mat3, Mat4, Quat, Vec2, Vec3};
use foreplay_gameplay::WorldQuery;
use foreplay_physics::active_ragdoll_locomotion::{BalanceController, HumanoidSegment, LocomotionBalanceState, RagdollJointState};

const DT: f32 = 1.0 / 120.0;
const G: f32 = 9.81;
/// Body mass (kg): `ActiveRagdollRig::total_mass_kg`.
pub const BODY_MASS: f32 = 78.0;

/// Where a hit landed on the body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Zone {
    Head,
    Chest,
    Belly,
    LeftArm,
    RightArm,
    LeftLeg,
    RightLeg,
}

impl Zone {
    /// Classify a world hit point against a standing body at `feet` facing `yaw`
    /// (anim convention: 0 = +Z).
    pub fn classify(feet: Vec3, yaw: f32, point: Vec3, height: f32) -> Zone {
        let k = height / 1.82;
        let d = point - feet;
        let left = Vec3::new(yaw.cos(), 0.0, -yaw.sin());
        let side = d.dot(left);
        let y = d.y / k;
        if y > 1.5 {
            Zone::Head
        } else if y < 0.88 {
            if side >= 0.0 { Zone::LeftLeg } else { Zone::RightLeg }
        } else if side.abs() > 0.2 && y > 1.0 {
            if side > 0.0 { Zone::LeftArm } else { Zone::RightArm }
        } else if y > 1.15 {
            Zone::Chest
        } else {
            Zone::Belly
        }
    }

    fn particle(self) -> usize {
        match self {
            Zone::Head => HEAD,
            Zone::Chest => CHEST,
            Zone::Belly => PELVIS,
            Zone::LeftArm => L_EL,
            Zone::RightArm => R_EL,
            Zone::LeftLeg => L_KN,
            Zone::RightLeg => R_KN,
        }
    }
}

/// One physical hit on a character.
#[derive(Clone, Copy, Debug)]
pub struct Hit {
    /// World point of contact.
    pub point: Vec3,
    /// Impulse (N s) in world space (direction of the push).
    pub impulse: Vec3,
    pub zone: Zone,
    /// Go limp regardless of the balance verdict (death, car at speed, blast).
    pub knockdown: bool,
}

impl Hit {
    /// A bullet: ~ momentum transfer plus the flinch reflex (a 5.56 round is
    /// ~2 N s; we exaggerate for readability like every action game does).
    pub fn bullet(feet: Vec3, yaw: f32, point: Vec3, dir: Vec3, damage: f32, lethal: bool) -> Self {
        let zone = Zone::classify(feet, yaw, point, 1.82);
        let j = 10.0 + damage * 1.1;
        Self { point, impulse: dir.normalize_or(Vec3::Z) * j * if lethal { 3.0 } else { 1.0 }, zone, knockdown: lethal }
    }

    /// A car at relative speed `rel` (m/s) hitting a standing body.
    pub fn vehicle(feet: Vec3, yaw: f32, contact: Vec3, rel: Vec3, car_mass: f32) -> Self {
        let zone = Zone::classify(feet, yaw, contact, 1.82);
        let s = rel.length();
        // effective mass of a pedestrian against a car: the body takes the car's speed
        let m_eff = BODY_MASS * car_mass / (BODY_MASS + car_mass);
        let up = Vec3::Y * s.min(12.0) * 0.35;
        Self { point: contact, impulse: (rel + up) * m_eff * 1.2, zone, knockdown: s > 4.0 }
    }

    /// A blast `strength` 0..1 at `centre`.
    pub fn blast(feet: Vec3, centre: Vec3, strength: f32) -> Self {
        let d = (feet + Vec3::Y * 1.0 - centre).normalize_or(Vec3::Y);
        let dir = (d + Vec3::Y * 0.8).normalize();
        Self { point: feet + Vec3::Y * 1.1, impulse: dir * 600.0 * strength, zone: Zone::Chest, knockdown: strength > 0.35 }
    }
}

// ---------------------------------------------------------------- particles

const PELVIS: usize = 0;
const CHEST: usize = 1;
const HEAD: usize = 2;
const L_SH: usize = 3;
const L_EL: usize = 4;
const L_HA: usize = 5;
const R_SH: usize = 6;
const R_EL: usize = 7;
const R_HA: usize = 8;
const L_HIP: usize = 9;
const L_KN: usize = 10;
const L_FT: usize = 11;
const R_HIP: usize = 12;
const R_KN: usize = 13;
const R_FT: usize = 14;
const NP: usize = 15;

/// Rig joint each particle sits on.
const JOINT: [usize; NP] = [rig::HIPS, rig::CHEST, rig::HEAD, rig::L_UARM, rig::L_FARM, rig::L_HAND, rig::R_UARM, rig::R_FARM, rig::R_HAND, rig::L_THIGH, rig::L_SHIN, rig::L_FOOT, rig::R_THIGH, rig::R_SHIN, rig::R_FOOT];

fn mass(i: usize) -> f32 {
    use HumanoidSegment as S;
    match i {
        PELVIS => S::Pelvis.mass_kg() + 0.5 * S::Spine.mass_kg(),
        CHEST => S::Chest.mass_kg() + 0.5 * S::Spine.mass_kg() - 4.0,
        HEAD => S::Head.mass_kg(),
        L_SH | R_SH => 2.0,
        L_EL | R_EL => S::LeftUpperArm.mass_kg(),
        L_HA | R_HA => S::LeftForearm.mass_kg(),
        L_HIP | R_HIP => 2.0,
        L_KN | R_KN => S::LeftThigh.mass_kg(),
        _ => S::LeftShin.mass_kg() + S::LeftFoot.mass_kg(),
    }
}

fn radius(i: usize) -> f32 {
    match i {
        PELVIS => 0.14,
        CHEST => 0.15,
        HEAD => 0.11,
        L_SH | R_SH => 0.07,
        L_HIP | R_HIP => 0.09,
        L_FT | R_FT => 0.06,
        _ => 0.055,
    }
}

#[derive(Clone, Copy, Debug)]
struct Link {
    a: usize,
    b: usize,
    rest: f32,
    /// 0..1 correction per iteration.
    k: f32,
    /// Only push apart (joint limit), never pull together.
    min_only: bool,
}

/// A 15-point Verlet ragdoll in world space.
#[derive(Clone, Debug)]
pub struct Ragdoll {
    p: [Vec3; NP],
    prev: [Vec3; NP],
    links: Vec<Link>,
    /// Seconds simulated.
    pub time: f32,
    /// Seconds every point has been nearly still.
    pub still: f32,
    /// Strongest ground impact so far (m/s), for damage and FX.
    pub impact: f32,
    /// Fresh hard contacts this tick (point, speed) for dust.
    pub contacts: Vec<(Vec3, f32)>,
    /// Residual muscle tone 0..1 (protective bracing early in the fall).
    pub tone: f32,
    /// How much of the weight the legs still carry as they give way, 0..1,
    /// gone within half a second.
    pub legs: f32,
}

impl Ragdoll {
    /// Build from a posed skeleton (character space globals + model matrix),
    /// moving with `vel`.
    pub fn from_pose(sk: &Skeleton, g: &Globals, model: Mat4, vel: Vec3) -> Self {
        let mut p = [Vec3::ZERO; NP];
        for i in 0..NP {
            p[i] = model.transform_point3(g.pos[JOINT[i]]);
        }
        let _ = sk;
        let mut r = Self { p, prev: p, links: Vec::new(), time: 0.0, still: 0.0, impact: 0.0, contacts: Vec::new(), tone: 1.0, legs: 0.0 };
        for i in 0..NP {
            r.prev[i] = p[i] - vel * DT;
        }
        r.links = Self::build_links(sk);
        r
    }

    /// A standing body at `feet` facing `yaw` (anim convention) in the bind pose.
    pub fn standing(sk: &Skeleton, feet: Vec3, yaw: f32, vel: Vec3) -> Self {
        let g = Globals::solve(sk, &Pose::default());
        Self::from_pose(sk, &g, Mat4::from_rotation_translation(Quat::from_rotation_y(yaw), feet), vel)
    }

    fn build_links(sk: &Skeleton) -> Vec<Link> {
        let b = |i: usize| sk.bind[JOINT[i]];
        let mut l = Vec::new();
        let add = |l: &mut Vec<Link>, a: usize, c: usize, k: f32| l.push(Link { a, b: c, rest: b(a).distance(b(c)), k, min_only: false });
        // torso box (stiff), spine (slightly soft so it can bend)
        for &(a, c) in &[(L_SH, R_SH), (L_HIP, R_HIP), (L_SH, CHEST), (R_SH, CHEST), (L_HIP, PELVIS), (R_HIP, PELVIS), (L_SH, L_HIP), (R_SH, R_HIP)] {
            add(&mut l, a, c, 1.0);
        }
        add(&mut l, PELVIS, CHEST, 0.9);
        add(&mut l, L_SH, R_HIP, 0.45);
        add(&mut l, R_SH, L_HIP, 0.45);
        add(&mut l, CHEST, L_HIP, 0.6);
        add(&mut l, CHEST, R_HIP, 0.6);
        // neck: three links keep the head on a short cone
        add(&mut l, CHEST, HEAD, 1.0);
        add(&mut l, L_SH, HEAD, 0.35);
        add(&mut l, R_SH, HEAD, 0.35);
        // limbs
        for &(a, c) in &[(L_SH, L_EL), (L_EL, L_HA), (R_SH, R_EL), (R_EL, R_HA), (L_HIP, L_KN), (L_KN, L_FT), (R_HIP, R_KN), (R_KN, R_FT)] {
            add(&mut l, a, c, 1.0);
        }
        // joint limits: elbows / knees never fold flat, legs never cross through
        let lim = |a: usize, c: usize, frac: f32| Link { a, b: c, rest: b(a).distance(b(c)) * frac, k: 0.8, min_only: true };
        l.push(lim(L_SH, L_HA, 0.42));
        l.push(lim(R_SH, R_HA, 0.42));
        l.push(lim(L_HIP, L_FT, 0.5));
        l.push(lim(R_HIP, R_FT, 0.5));
        l.push(Link { a: L_KN, b: R_KN, rest: 0.16, k: 0.5, min_only: true });
        l.push(Link { a: L_FT, b: R_FT, rest: 0.14, k: 0.5, min_only: true });
        l.push(Link { a: L_HA, b: CHEST, rest: 0.16, k: 0.4, min_only: true });
        l.push(Link { a: R_HA, b: CHEST, rest: 0.16, k: 0.4, min_only: true });
        l.push(Link { a: HEAD, b: PELVIS, rest: b(HEAD).distance(b(PELVIS)) * 0.8, k: 0.6, min_only: true });
        // hips: the thigh stays in a cone in front of / below the pelvis
        l.push(Link { a: L_KN, b: CHEST, rest: b(L_KN).distance(b(CHEST)) * 0.62, k: 0.5, min_only: true });
        l.push(Link { a: R_KN, b: CHEST, rest: b(R_KN).distance(b(CHEST)) * 0.62, k: 0.5, min_only: true });
        l
    }

    /// Add an impulse (N s): 60 % on the struck point, the rest on the body.
    pub fn impulse(&mut self, at: usize, j: Vec3) {
        let dv_all = j * 0.4 / BODY_MASS;
        let dv_hit = (j * 0.6 / mass(at)).clamp_length_max(14.0);
        for i in 0..NP {
            let mut dv = dv_all;
            if i == at {
                dv += dv_hit;
            }
            self.prev[i] -= dv * DT;
        }
    }

    /// Apply a [`Hit`] to the nearest point of its zone.
    pub fn hit(&mut self, h: &Hit) {
        self.impulse(h.zone.particle(), h.impulse);
        self.still = 0.0;
    }

    pub fn velocity(&self, i: usize) -> Vec3 {
        (self.p[i] - self.prev[i]) / DT
    }

    pub fn pelvis(&self) -> Vec3 {
        self.p[PELVIS]
    }

    pub fn head(&self) -> Vec3 {
        self.p[HEAD]
    }

    /// Centre of mass.
    pub fn com(&self) -> Vec3 {
        let mut s = Vec3::ZERO;
        let mut m = 0.0;
        for i in 0..NP {
            s += self.p[i] * mass(i);
            m += mass(i);
        }
        s / m
    }

    /// The torso basis: (left, up along the spine, front of the chest).
    pub fn torso_axes(&self) -> (Vec3, Vec3, Vec3) {
        let up = (self.p[CHEST] - self.p[PELVIS]).normalize_or(Vec3::Y);
        let left = (self.p[L_HIP] - self.p[R_HIP] + self.p[L_SH] - self.p[R_SH]).reject_from(up).normalize_or(Vec3::X);
        (left, up, left.cross(up))
    }

    /// Lying face up (the chest's front looks at the sky)?
    pub fn face_up(&self) -> bool {
        self.torso_axes().2.y > 0.0
    }

    /// One fixed 1/120 s step.
    pub fn step(&mut self, world: &dyn WorldQuery, t: f32) {
        self.time += DT;
        self.tone = (self.tone - DT * 1.4).max(0.0);
        self.legs = (self.legs - DT * 1.4).max(0.0);
        self.contacts.clear();
        let had = self.energy();
        let mut wet = false;
        let mut maxv = 0.0f32;
        let on_feet = self.legs > 0.0 && [L_FT, R_FT].iter().any(|f| self.p[*f].y < world.ground_below(self.p[*f] + Vec3::Y * 0.35) + 0.2);
        for i in 0..NP {
            let v = self.p[i] - self.prev[i];
            self.prev[i] = self.p[i];
            let mut acc = Vec3::new(0.0, -G, 0.0);
            if on_feet && matches!(i, PELVIS | CHEST | HEAD | L_SH | R_SH | L_HIP | R_HIP) {
                acc.y *= 1.0 - self.legs;
            }
            // water: buoyancy (a body barely floats) and heavy drag
            if let Some(w) = world.water_at(self.p[i], t) {
                let depth = w.height - self.p[i].y;
                if depth > 0.0 {
                    wet = true;
                    acc.y += G * (0.9 + (depth * 4.0).min(0.35));
                    let flow = Vec3::new(w.flow.x, 0.0, w.flow.y);
                    acc += (flow - v / DT) * 2.5;
                }
            }
            let damp = 0.998;
            self.p[i] += v * damp + acc * DT * DT;
            maxv = maxv.max(v.length() / DT);
        }
        // protective bracing: early in the fall the arms reach toward the ground
        if self.tone > 0.0 {
            let (_, up, front) = self.torso_axes();
            let down = if front.y < 0.0 { front } else { -up };
            for (sh, ha) in [(L_SH, L_HA), (R_SH, R_HA)] {
                let want = self.p[sh] + (down + Vec3::Y * -0.3).normalize_or(-Vec3::Y) * 0.5;
                self.p[ha] += (want - self.p[ha]) * 0.02 * self.tone;
            }
        }
        for _ in 0..8 {
            for k in 0..self.links.len() {
                let l = self.links[k];
                let d = self.p[l.b] - self.p[l.a];
                let len = d.length();
                if len < 1e-6 || (l.min_only && len >= l.rest) {
                    continue;
                }
                let (wa, wb) = (1.0 / mass(l.a), 1.0 / mass(l.b));
                let corr = d * ((len - l.rest) / len) * l.k / (wa + wb);
                self.p[l.a] += corr * wa;
                self.p[l.b] -= corr * wb;
            }
            self.hinges();
            self.collide(world);
        }
        if !wet {
            self.only_falls(had);
        }
        if maxv < 0.35 {
            self.still += DT;
        } else {
            self.still = 0.0;
        }
    }

    /// What the body has in it by its height and by its speed, joule.
    fn energy(&self) -> (f32, f32) {
        (0..NP).fold((0.0, 0.0), |(high, fast), i| (high + mass(i) * G * self.p[i].y, fast + 0.5 * mass(i) * self.velocity(i).length_squared()))
    }

    /// Nobody who falls gets faster than the fall makes them. A body folded together pushes itself
    /// apart, and points that are set right count as moved: that must not throw it across the street.
    fn only_falls(&mut self, had: (f32, f32)) {
        let (high, fast) = self.energy();
        // Lifted out of the ground it was in is not falling up.
        let most = had.1 + (had.0 - high).max(0.0);
        if fast > most {
            let k = (most / fast).sqrt();
            for i in 0..NP {
                self.prev[i] = self.p[i] - (self.p[i] - self.prev[i]) * k;
            }
        }
    }

    /// Knees bend forward and elbows backward: push a hyper-extended middle
    /// joint back over the line between its ends.
    fn hinges(&mut self) {
        let (left, up, front) = self.torso_axes();
        let _ = left;
        for (a, m, c, sign) in [(L_HIP, L_KN, L_FT, 1.0f32), (R_HIP, R_KN, R_FT, 1.0), (L_SH, L_EL, L_HA, -1.0), (R_SH, R_EL, R_HA, -1.0)] {
            let mid = (self.p[a] + self.p[c]) * 0.5;
            let axis = (self.p[c] - self.p[a]).normalize_or(-up);
            let pole = (front * sign).reject_from(axis).normalize_or_zero();
            let off = (self.p[m] - mid).dot(pole);
            if off < 0.0 {
                self.p[m] -= pole * off * 0.5;
            }
        }
    }

    /// Things that move, such as cars, push the body out: `inside` says how far and which way a point
    /// of this radius has to go, and how fast that thing moves there.
    pub fn keep_out(&mut self, inside: impl Fn(Vec3, f32) -> Option<(Vec3, Vec3)>) {
        for i in 0..NP {
            let Some((by, going)) = inside(self.p[i], radius(i)) else { continue };
            let n = by.normalize_or(Vec3::Y);
            let rel = (self.p[i] - self.prev[i]) / DT - going;
            let into = rel.dot(n).min(0.0);
            self.impact = self.impact.max(-into);
            // it does not bounce, and slides on over the paint
            let v = going + (rel - n * into) * 0.985;
            self.p[i] += by;
            self.prev[i] = self.p[i] - v * DT;
        }
    }

    fn collide(&mut self, world: &dyn WorldQuery) {
        for i in 0..NP {
            let r = radius(i);
            let q = self.p[i];
            let floor = world.ground_below(Vec3::new(q.x, q.y + 0.35, q.z));
            if q.y < floor + r {
                let vin = (self.prev[i].y - q.y) / DT;
                if vin > 2.0 {
                    self.contacts.push((Vec3::new(q.x, floor, q.z), vin));
                    self.impact = self.impact.max(vin);
                }
                self.p[i].y = floor + r;
                // Coulomb-ish friction: pull the previous position toward the
                // current one along the ground (kills sliding)
                let mu = 0.35;
                let px = self.prev[i].x + (self.p[i].x - self.prev[i].x) * mu;
                let pz = self.prev[i].z + (self.p[i].z - self.prev[i].z) * mu;
                self.prev[i].x = px;
                self.prev[i].z = pz;
                if self.prev[i].y < self.p[i].y {
                    // low restitution
                    self.prev[i].y = self.p[i].y - (self.p[i].y - self.prev[i].y).min(0.0) * 0.1;
                }
            }
            let push = world.push_out(self.p[i], r);
            if push != Vec2::ZERO {
                self.p[i].x += push.x;
                self.p[i].z += push.y;
            }
        }
    }

    /// Point on the ground under the pelvis.
    pub fn rest_point(&self, world: &dyn WorldQuery) -> Vec3 {
        let p = self.p[PELVIS];
        Vec3::new(p.x, world.ground_below(p + Vec3::Y * 0.3), p.z)
    }

    /// Pose of the procedural rig matching the particles, in the character
    /// frame `frame` (character -> world).
    pub fn to_pose(&self, sk: &Skeleton, frame: Mat4) -> Pose {
        let inv = frame.inverse();
        let mut q = [Vec3::ZERO; NP];
        for i in 0..NP {
            q[i] = inv.transform_point3(self.p[i]);
        }
        pose_from_points(sk, &q)
    }

    /// A drawable frame for raiders' rigid parts: world positions by particle.
    pub fn points(&self) -> &[Vec3; NP] {
        &self.p
    }
}

/// Particle indices for drawing rigid-part bodies (raiders).
pub mod pt {
    pub const PELVIS: usize = super::PELVIS;
    pub const CHEST: usize = super::CHEST;
    pub const HEAD: usize = super::HEAD;
    pub const L_SH: usize = super::L_SH;
    pub const L_EL: usize = super::L_EL;
    pub const L_HA: usize = super::L_HA;
    pub const R_SH: usize = super::R_SH;
    pub const R_EL: usize = super::R_EL;
    pub const R_HA: usize = super::R_HA;
    pub const L_HIP: usize = super::L_HIP;
    pub const L_KN: usize = super::L_KN;
    pub const L_FT: usize = super::L_FT;
    pub const R_HIP: usize = super::R_HIP;
    pub const R_KN: usize = super::R_KN;
    pub const R_FT: usize = super::R_FT;
}

/// Somebody sitting in a car, hips at the origin, for bodies that nobody has drawn yet.
pub fn sitting(sk: &Skeleton) -> Pose {
    let mut k = Pose { hips: -sk.bind[rig::HIPS], ..Pose::default() };
    k.rot[rig::HIPS] = Quat::from_rotation_x(-0.3);
    for l in [LEFT, RIGHT] {
        set_leg(&mut k, l, 1.3, 0.1, 0.9, 0.0);
        set_arm(&mut k, l, 1.0, 0.1, 0.0, 0.7);
    }
    k
}

fn basis(x: Vec3, y: Vec3) -> Quat {
    let y = y.normalize_or(Vec3::Y);
    let x = x.reject_from(y).normalize_or(y.any_orthonormal_vector());
    let z = x.cross(y);
    Quat::from_mat3(&Mat3::from_cols(x, y, z)).normalize()
}

/// Solve the rig's local rotations from character-space particle positions.
pub fn pose_from_points(sk: &Skeleton, q: &[Vec3; NP]) -> Pose {
    let mut g = [Quat::IDENTITY; NJ];
    let b = |j: usize| sk.bind[j];
    // torso: hips and chest frames, spine in between
    let hips_up = q[CHEST] - q[PELVIS];
    let bind_up = b(rig::CHEST) - b(rig::HIPS);
    let tilt = Quat::from_rotation_arc(Vec3::Y, bind_up.normalize());
    let gh = basis(q[L_HIP] - q[R_HIP], hips_up) * tilt.inverse();
    let gc = basis(q[L_SH] - q[R_SH], hips_up * 0.4 + ((q[L_SH] + q[R_SH]) * 0.5 - q[CHEST]) * 1.0) * tilt.inverse();
    g[rig::ROOT] = Quat::IDENTITY;
    g[rig::HIPS] = gh;
    g[rig::SPINE] = rig::slerp_short(gh, gc, 0.33);
    g[rig::SPINE1] = rig::slerp_short(gh, gc, 0.66);
    g[rig::CHEST] = gc;
    // neck + head toward the head point
    let neck0 = q[CHEST] + gc * (b(rig::NECK) - b(rig::CHEST));
    let bind_nh = b(rig::HEAD) - b(rig::NECK);
    let gn = (Quat::from_rotation_arc((gc * bind_nh).normalize(), (q[HEAD] - neck0).normalize_or(gc * Vec3::Y)) * gc).normalize();
    g[rig::NECK] = rig::slerp_short(gc, gn, 0.6);
    g[rig::HEAD] = gn;
    g[rig::JAW] = gn;
    // arms
    for (clav, ua, fa, ha, f1, f2, th, s, e, h) in [
        (rig::L_CLAV, rig::L_UARM, rig::L_FARM, rig::L_HAND, rig::L_FING1, rig::L_FING2, rig::L_THUMB, L_SH, L_EL, L_HA),
        (rig::R_CLAV, rig::R_UARM, rig::R_FARM, rig::R_HAND, rig::R_FING1, rig::R_FING2, rig::R_THUMB, R_SH, R_EL, R_HA),
    ] {
        g[clav] = gc;
        let d0 = b(fa) - b(ua);
        let d1 = q[e] - q[s];
        let up1 = (q[h] - q[e]).reject_from(d1);
        let up1 = if up1.length_squared() > 1e-5 { up1 } else { gc * Vec3::Z };
        let gu = frame_rot(d0, Vec3::Z.reject_from(d0), d1, up1);
        g[ua] = gu;
        let gf = (Quat::from_rotation_arc((gu * (b(ha) - b(fa))).normalize(), (q[h] - q[e]).normalize_or(gu * d0.normalize())) * gu).normalize();
        g[fa] = gf;
        g[ha] = gf;
        g[f1] = gf;
        g[f2] = gf;
        g[th] = gf;
    }
    // legs
    for (thigh, shin, foot, toe, hp, kn, ft) in [(rig::L_THIGH, rig::L_SHIN, rig::L_FOOT, rig::L_TOE, L_HIP, L_KN, L_FT), (rig::R_THIGH, rig::R_SHIN, rig::R_FOOT, rig::R_TOE, R_HIP, R_KN, R_FT)] {
        let d0 = b(shin) - b(thigh);
        let d1 = q[kn] - q[hp];
        let up1 = (q[ft] - q[kn]).reject_from(d1);
        let up1 = if up1.length_squared() > 1e-5 { up1 } else { gh * Vec3::NEG_Z };
        let gt = frame_rot(d0, Vec3::NEG_Z.reject_from(d0), d1, up1);
        g[thigh] = gt;
        let gs = (Quat::from_rotation_arc((gt * (b(foot) - b(shin))).normalize(), (q[ft] - q[kn]).normalize_or(gt * d0.normalize())) * gt).normalize();
        g[shin] = gs;
        g[foot] = gs;
        g[toe] = gs;
    }
    let mut pose = Pose::default();
    for j in 1..NJ {
        pose.rot[j] = (g[PARENT[j]].inverse() * g[j]).normalize();
    }
    // hips translation: put the hips joint on the pelvis point
    pose.hips = q[PELVIS] - b(rig::HIPS);
    pose
}

// ---------------------------------------------------------------- get-up

/// Get-up keyframes in the final standing frame (+Z forward, feet at origin).
fn getup_keys(sk: &Skeleton, face_up: bool) -> [Pose; 3] {
    let s = sk.scale();
    let hip_y = sk.bind[rig::HIPS].y;
    let mut k1 = Pose::default();
    let mut k2 = Pose::default();
    if face_up {
        // sitting up: torso upright over the pelvis, legs out in front
        k1.rot[rig::HIPS] = Quat::from_rotation_x(-0.25);
        k1.hips = Vec3::new(0.0, 0.16 * s - hip_y, -0.45 * s);
        set_leg(&mut k1, LEFT, 1.35, 0.08, 0.5, 0.2);
        set_leg(&mut k1, RIGHT, 1.1, 0.06, 1.4, 0.0);
        set_spine(&mut k1, 0.55, 0.0, 0.0);
        set_arm(&mut k1, LEFT, -0.5, 0.35, 0.0, 0.2);
        set_arm(&mut k1, RIGHT, -0.4, 0.3, 0.0, 0.3);
    } else {
        // pushed up onto hands and knees
        k1.rot[rig::HIPS] = Quat::from_rotation_x(1.2);
        k1.hips = Vec3::new(0.0, 0.56 * s - hip_y, -0.3 * s);
        let g = Globals::solve(sk, &k1);
        for l in [LEFT, RIGHT] {
            let knee_ground = Vec3::new(g.pos[l.thigh].x, 0.1 * s, g.pos[l.thigh].z);
            let foot = knee_ground + Vec3::new(0.0, 0.02, -0.42 * s);
            two_bone_ik(sk, &mut k1, l.thigh, l.shin, l.foot, foot, Vec3::new(0.0, -1.0, 0.1));
            let hand = Vec3::new(l.side * 0.24 * s, 0.05, 0.38 * s);
            two_bone_ik(sk, &mut k1, l.uarm, l.farm, l.hand, hand, Vec3::new(l.side * 0.6, 0.2, -1.0));
        }
    }
    // kneeling on the left knee, right foot planted, hand on the right knee
    k2.rot[rig::HIPS] = Quat::from_rotation_x(0.22);
    k2.hips = Vec3::new(0.0, 0.62 * s - hip_y, -0.06 * s);
    set_spine(&mut k2, 0.25, 0.0, 0.0);
    let g = Globals::solve(sk, &k2);
    two_bone_ik(sk, &mut k2, rig::L_THIGH, rig::L_SHIN, rig::L_FOOT, Vec3::new(g.pos[rig::L_THIGH].x, 0.12 * s, -0.42 * s), Vec3::new(0.0, -0.4, 1.0));
    two_bone_ik(sk, &mut k2, rig::R_THIGH, rig::R_SHIN, rig::R_FOOT, Vec3::new(g.pos[rig::R_THIGH].x, 0.09 * s, 0.34 * s), Vec3::new(0.0, 0.3, 1.0));
    let g = Globals::solve(sk, &k2);
    two_bone_ik(sk, &mut k2, rig::R_UARM, rig::R_FARM, rig::R_HAND, g.pos[rig::R_SHIN] + Vec3::new(0.0, 0.06, 0.02), Vec3::new(-0.5, -0.3, -1.0));
    set_arm(&mut k2, LEFT, 0.2, 0.25, 0.0, 0.5);
    // standing, arms relaxed, slight bend (the animator's idle takes over from here)
    let mut k3 = Pose::default();
    set_arm(&mut k3, LEFT, 0.05, -0.12, 0.0, 0.25);
    set_arm(&mut k3, RIGHT, 0.05, -0.12, 0.0, 0.25);
    k3.hips.y = -0.03 * s;
    set_leg(&mut k3, LEFT, 0.08, 0.0, 0.14, -0.06);
    set_leg(&mut k3, RIGHT, 0.08, 0.0, 0.14, -0.06);
    [k1, k2, k3]
}

/// Out of a car, in the frame of standing beside it with one's back to it: turned round on the
/// sill with the feet on the ground, up from there with the head down under the roof, standing.
/// `sill` is how high the hips are in the seat, `back` how far behind the standing place.
fn climb_keys(sk: &Skeleton, sill: f32, back: f32) -> [Pose; 3] {
    let s = sk.scale();
    let hip_y = sk.bind[rig::HIPS].y;
    let legs = |k: &mut Pose, z: f32| {
        for l in [LEFT, RIGHT] {
            let foot = Vec3::new(l.side * 0.13 * s, 0.09 * s, z + 0.05 * l.side);
            two_bone_ik(sk, k, l.thigh, l.shin, l.foot, foot, Vec3::new(l.side * 0.25, 0.4, 1.0));
        }
    };
    let mut k1 = Pose::default();
    k1.hips = Vec3::new(0.0, sill.min(0.8 * hip_y) - hip_y, -back);
    k1.rot[rig::HIPS] = Quat::from_rotation_x(0.1);
    set_spine(&mut k1, 0.55, 0.0, 0.0);
    legs(&mut k1, -back + 0.42 * s);
    set_arm(&mut k1, LEFT, 0.5, 0.35, 0.0, 0.5);
    set_arm(&mut k1, RIGHT, 0.4, 0.4, 0.0, 0.4);
    let mut k2 = Pose::default();
    k2.hips = Vec3::new(0.0, -0.32 * s, -0.45 * back);
    k2.rot[rig::HIPS] = Quat::from_rotation_x(0.55);
    set_spine(&mut k2, 0.45, 0.0, 0.0);
    legs(&mut k2, -0.15 * back);
    // a hand on the thigh, the other for balance
    set_arm(&mut k2, LEFT, 0.7, 0.1, 0.0, 0.6);
    set_arm(&mut k2, RIGHT, 0.1, 0.5, 0.0, 0.4);
    [k1, k2, getup_keys(sk, true)[2]]
}

#[derive(Clone, Debug)]
struct GetUp {
    t: f32,
    dur: f32,
    face_up: bool,
    from: Pose,
    keys: [Pose; 3],
    /// Final standing frame (feet + yaw, anim convention).
    feet: Vec3,
    yaw: f32,
}

/// How far the skin is from the joints that touch the ground while somebody gets up (m).
const SKIN: [(usize, f32); 11] = [
    (rig::HIPS, 0.11),
    (rig::L_SHIN, 0.065),
    (rig::R_SHIN, 0.065),
    (rig::L_FOOT, 0.05),
    (rig::R_FOOT, 0.05),
    (rig::L_FARM, 0.05),
    (rig::R_FARM, 0.05),
    (rig::L_HAND, 0.025),
    (rig::R_HAND, 0.025),
    (rig::CHEST, 0.10),
    (rig::HEAD, 0.06),
];

/// How deep a body with its feet frame on the ground is in it (m).
fn sunk(sk: &Skeleton, pose: &Pose) -> f32 {
    let g = Globals::solve(sk, pose);
    SKIN.iter().map(|(j, r)| r * sk.scale() - g.pos[*j].y).fold(0.0, f32::max)
}

impl GetUp {
    /// On the way from one key to the next a knee or an elbow would go through the ground: the
    /// body is held above it.
    fn pose_on(&self, sk: &Skeleton) -> Pose {
        let mut pose = self.pose();
        pose.hips.y += sunk(sk, &pose);
        pose
    }

    fn pose(&self) -> Pose {
        let u = (self.t / self.dur).clamp(0.0, 1.0);
        let e = |a: f32, b: f32| super::hero::anim::smooth(((u - a) / (b - a)).clamp(0.0, 1.0));
        let (a, b, c) = if self.face_up { (0.38, 0.72, 1.0) } else { (0.32, 0.66, 1.0) };
        if u < a {
            self.from.blend(&self.keys[0], e(0.0, a))
        } else if u < b {
            self.keys[0].blend(&self.keys[1], e(a, b))
        } else {
            self.keys[1].blend(&self.keys[2], e(b, c))
        }
    }
}

// ---------------------------------------------------------------- flinch springs

/// Spring segments of the flinch layer and the rig joints each one turns.
const FLINCH: [(HumanoidSegment, &[usize]); 7] = [
    (HumanoidSegment::Pelvis, &[rig::HIPS]),
    (HumanoidSegment::Spine, &[rig::SPINE, rig::SPINE1]),
    (HumanoidSegment::Chest, &[rig::CHEST]),
    (HumanoidSegment::Head, &[rig::NECK, rig::HEAD]),
    (HumanoidSegment::LeftUpperArm, &[rig::L_UARM]),
    (HumanoidSegment::RightUpperArm, &[rig::R_UARM]),
    (HumanoidSegment::LeftThigh, &[rig::L_THIGH]),
];

/// What the controller wants from the game this tick.
#[derive(Clone, Copy, Debug, Default)]
pub struct PhysOut {
    /// Disturbance velocity to add to the body (stagger steps), world m/s.
    pub push: Vec3,
    /// 0..1 how much of the player's / brain's move input still applies.
    pub control: f32,
    /// The body is down or getting up: the game freezes the locomotion rig.
    pub down: bool,
    /// Where the feet should be (and facing) while down / after the get-up.
    pub feet: Option<(Vec3, f32)>,
    /// The fall started this tick.
    pub fell: bool,
    /// Standing again this tick.
    pub stood_up: bool,
    /// Hard ground contacts this tick (dust).
    pub thuds: [Option<(Vec3, f32)>; 2],
}

/// A pose layer for [`super::hero::Hero::set_physics`].
#[derive(Clone, Copy, Debug)]
pub struct PoseLayer {
    pub pose: Pose,
    /// Character -> world for `pose` (None: the animator's own).
    pub model: Option<Mat4>,
    /// Weight of the procedural upper body over an imported clip (flinches).
    pub upper: f32,
}

/// Per-character physical reaction controller.
#[derive(Clone, Debug)]
pub struct Physique {
    pub balance: BalanceController,
    springs: [RagdollJointState; 7],
    /// Disturbance velocity still being walked off.
    push: Vec3,
    /// Knee buckle 0..1 (leg hits).
    buckle: f32,
    pub ragdoll: Option<Ragdoll>,
    getup: Option<GetUp>,
    /// Hits waiting for the next pose (a ragdoll needs the current pose).
    pending: Vec<Hit>,
    /// Pose + frame of the last ragdoll output (the get-up starts there).
    last: Option<(Pose, Mat4)>,
    /// Model-body inertializer request (seconds) for the next frame.
    pub blend_request: Option<f32>,
    flinch_mag: f32,
    height: f32,
}

impl Default for Physique {
    fn default() -> Self {
        Self::new(1.82)
    }
}

impl Physique {
    pub fn new(height: f32) -> Self {
        let springs = std::array::from_fn(|i| {
            let mut s = RagdollJointState::neutral(FLINCH[i].0, Vec3::ZERO);
            // softer than the balance drive: a visible, quickly-damped snap
            s.gains.kp *= 0.35;
            s.gains.kd *= 0.55;
            s
        });
        let mut balance = BalanceController::default();
        balance.config.collapse_speed_mps = 4.2;
        Self { balance, springs, push: Vec3::ZERO, buckle: 0.0, ragdoll: None, getup: None, pending: Vec::new(), last: None, blend_request: None, flinch_mag: 0.0, height }
    }

    /// Down on the ground or getting up.
    pub fn is_down(&self) -> bool {
        self.ragdoll.is_some() || self.getup.is_some()
    }

    pub fn is_ragdoll(&self) -> bool {
        self.ragdoll.is_some()
    }

    /// Something physical is playing (worth posing every frame).
    pub fn active(&self) -> bool {
        self.is_down() || self.flinch_mag > 0.01 || self.push.length_squared() > 0.01 || !self.pending.is_empty()
    }

    /// Queue a hit (applied on the next [`Physique::step`]).
    pub fn hit(&mut self, h: Hit) {
        self.pending.push(h);
    }

    /// Fall over now (death, a crash landing), keeping the body's motion.
    pub fn collapse(&mut self, vel: Vec3) {
        self.pending.push(Hit { point: Vec3::ZERO, impulse: vel * 0.0, zone: Zone::Belly, knockdown: true });
    }

    /// Goes limp as `body` is.
    pub fn fall(&mut self, body: Ragdoll) {
        self.ragdoll = Some(body);
        self.getup = None;
        self.push = Vec3::ZERO;
        self.blend_request = Some(0.12);
    }

    /// Climbs out of a car in `dur` seconds: from how `body` sits in it to standing at `feet` with
    /// the back to it. From a car on its roof one crawls.
    pub fn climb(&mut self, sk: &Skeleton, body: &Ragdoll, feet: Vec3, yaw: f32, dur: f32, crawls: bool) {
        let frame = Mat4::from_rotation_translation(Quat::from_rotation_y(yaw), feet);
        let from = body.to_pose(sk, frame);
        let hip = frame.inverse().transform_point3(body.pelvis());
        let keys = if crawls { getup_keys(sk, false) } else { climb_keys(sk, hip.y, (-hip.z).clamp(0.3, 0.6)) };
        self.getup = Some(GetUp { t: 0.0, dur, face_up: false, from, keys, feet, yaw });
        self.ragdoll = None;
        self.push = Vec3::ZERO;
        self.blend_request = Some(0.2);
    }

    /// Advance one 120 Hz tick. `feet`, `vel`, `yaw` describe the body as the
    /// locomotion rig has it; `posed` is the last drawn pose (skeleton,
    /// globals, character -> world), needed to start a ragdoll from it.
    pub fn step(&mut self, feet: Vec3, vel: Vec3, yaw: f32, world: &dyn WorldQuery, t: f32, posed: Option<(&Skeleton, &Globals, Mat4)>, can_die_down: bool) -> PhysOut {
        let mut out = PhysOut { control: 1.0, ..Default::default() };
        // ---- hits
        let hits = std::mem::take(&mut self.pending);
        for h in &hits {
            let dv = h.impulse / BODY_MASS;
            if let Some(r) = self.ragdoll.as_mut() {
                r.hit(h);
                continue;
            }
            let knock = h.knockdown || dv.length() > self.balance.config.collapse_speed_mps;
            if knock {
                if let Some((sk, g, model)) = posed {
                    let mut r = Ragdoll::from_pose(sk, g, model, vel + self.push);
                    if h.impulse.length_squared() > 0.0 {
                        r.hit(h);
                    }
                    self.ragdoll = Some(r);
                    self.getup = None;
                    self.push = Vec3::ZERO;
                    self.balance = BalanceController { config: self.balance.config, ..BalanceController::default() };
                    out.fell = true;
                    self.blend_request = Some(0.12);
                    continue;
                }
            }
            if self.getup.is_some() {
                // knocked while getting up: back down next tick
                self.pending.push(Hit { knockdown: true, ..*h });
                continue;
            }
            // stumble push (horizontal) and flinch torque about the pelvis
            self.push += Vec3::new(dv.x, 0.0, dv.z) * 1.6;
            self.kick(feet, yaw, h);
        }
        // ---- ragdoll
        if let Some(r) = self.ragdoll.as_mut() {
            r.step(world, t);
            for (k, c) in r.contacts.iter().take(2).enumerate() {
                out.thuds[k] = Some(*c);
            }
            let p = r.rest_point(world);
            let (left, up, front) = r.torso_axes();
            let _ = (left, up);
            let head_dir = Vec3::new(r.head().x - r.pelvis().x, 0.0, r.head().z - r.pelvis().z).normalize_or(Vec3::Z);
            let face_up = front.y > 0.0;
            // face up: they sit up facing their feet; face down: push up toward the head
            let dir = if face_up { -head_dir } else { head_dir };
            let yaw2 = dir.x.atan2(dir.z);
            out.down = true;
            out.control = 0.0;
            out.feet = Some((p, yaw2));
            let settled = r.still > 0.45 || r.time > 6.0;
            let in_water = world.water_at(r.pelvis() + Vec3::Y * 0.2, t).is_some_and(|w| w.height > r.pelvis().y + 0.1);
            if settled && r.time > 1.0 && !can_die_down && !in_water {
                let sk_frame = Mat4::from_rotation_translation(Quat::from_rotation_y(yaw2), p);
                if let Some((sk, _, _)) = posed {
                    let from = r.to_pose(sk, sk_frame);
                    let keys = getup_keys(sk, face_up);
                    let dur = if face_up { 2.0 } else { 1.7 };
                    self.getup = Some(GetUp { t: 0.0, dur, face_up, from, keys, feet: p, yaw: yaw2 });
                    self.ragdoll = None;
                    self.blend_request = Some(0.3);
                }
            } else if in_water && r.time > 1.5 {
                // in the water the swim rig takes over
                let at = r.pelvis() - Vec3::Y * 0.9;
                self.ragdoll = None;
                out.down = false;
                out.stood_up = true;
                out.feet = Some((at, yaw2));
                self.blend_request = Some(0.4);
            }
            return out;
        }
        // ---- get-up
        if let Some(gu) = self.getup.as_mut() {
            gu.t += DT;
            out.down = true;
            out.control = 0.0;
            out.feet = Some((gu.feet, gu.yaw));
            if gu.t >= gu.dur {
                self.getup = None;
                out.down = false;
                out.stood_up = true;
                out.control = 0.3;
                self.blend_request = Some(0.35);
            }
            return out;
        }
        // ---- balance: capture point of the pushed body vs the feet
        let fwd = Vec3::new(yaw.sin(), 0.0, yaw.cos());
        let left = Vec3::new(fwd.z, 0.0, -fwd.x);
        let com = feet + Vec3::Y * 0.95 * self.height / 1.82;
        let (lf, rf) = (feet + left * 0.11, feet - left * 0.11);
        self.balance.update(com, vel + self.push, vel, lf, rf, true, true, feet.y, 1.0, DT);
        let brake = match self.balance.state {
            LocomotionBalanceState::Balanced => 9.0,
            LocomotionBalanceState::SteppingToRecover => 5.0,
            LocomotionBalanceState::Stumbling => 2.6,
            // the capture point ran away: go down
            LocomotionBalanceState::RagdollCollapse | LocomotionBalanceState::GettingUp if posed.is_some() => 0.0,
            // nobody has seen this body yet, so there is no pose to fall from: it stumbles on
            _ => 3.0,
        };
        if matches!(self.balance.state, LocomotionBalanceState::RagdollCollapse) {
            self.balance = BalanceController { config: self.balance.config, ..BalanceController::default() };
            if posed.is_some() {
                let j = self.push * BODY_MASS * 0.5;
                self.pending.push(Hit { point: com, impulse: j, zone: Zone::Belly, knockdown: true });
            }
        }
        out.push = self.push;
        out.control = match self.balance.state {
            LocomotionBalanceState::Balanced => 1.0 - (self.push.length() / 3.0).min(0.6),
            LocomotionBalanceState::SteppingToRecover => 0.35,
            _ => 0.1,
        } * (1.0 - 0.5 * self.buckle);
        self.push *= (-brake * DT).exp();
        if self.push.length_squared() < 1e-4 {
            self.push = Vec3::ZERO;
        }
        self.buckle = (self.buckle - DT * 1.6).max(0.0);
        // stagger lean: torso lags behind the push (a spring toward the push direction)
        let lean = self.push.clamp_length_max(3.0) * 0.09;
        let local = Vec3::new(lean.dot(left), 0.0, lean.dot(fwd));
        let target = Quat::from_rotation_x(local.z) * Quat::from_rotation_z(-local.x);
        let mut mag = 0.0f32;
        for (k, s) in self.springs.iter_mut().enumerate() {
            let tgt = if k == 1 || k == 2 { target } else { Quat::IDENTITY };
            s.step_pd_torque(tgt, 1.0, DT);
            mag = mag.max(s.local_rotation.angle_between(Quat::IDENTITY)).max(s.angular_velocity.length() * 0.05);
        }
        self.flinch_mag = mag.max(self.buckle * 0.5).max(self.push.length() * 0.1);
        out
    }

    /// Kick the springs with the hit's torque about the hips, in the
    /// character frame.
    fn kick(&mut self, feet: Vec3, yaw: f32, h: &Hit) {
        let to_char = Quat::from_rotation_y(-yaw);
        let j = to_char * h.impulse;
        let arm = to_char * (h.point - (feet + Vec3::Y * 1.0));
        let arm = if arm.length_squared() < 1e-4 { Vec3::Y * 0.3 } else { arm };
        let tau = arm.cross(j);
        let scale = |seg: HumanoidSegment| 0.11 / seg.inertia().max(0.1);
        let mut add = |k: usize, w: f32| {
            let seg = FLINCH[k].0;
            let v = (self.springs[k].angular_velocity + tau * scale(seg) * w).clamp_length_max(14.0);
            self.springs[k].angular_velocity = v;
        };
        match h.zone {
            Zone::Head => {
                add(3, 2.2);
                add(2, 0.6);
            }
            Zone::Chest => {
                add(2, 1.2);
                add(1, 0.7);
                add(3, 0.6);
            }
            Zone::Belly => {
                add(1, 1.1);
                add(0, 0.7);
                // doubling over: pitch forward
                self.springs[1].angular_velocity.x += 2.5;
            }
            Zone::LeftArm => {
                add(4, 2.0);
                add(2, 0.8);
            }
            Zone::RightArm => {
                add(5, 2.0);
                add(2, 0.8);
            }
            Zone::LeftLeg | Zone::RightLeg => {
                add(0, 0.8);
                add(6, 1.0);
                self.buckle = (self.buckle + 0.6).min(1.0);
            }
        }
        // a hand goes to the wound
        self.flinch_mag = self.flinch_mag.max(0.3);
    }

    /// The pose layer for this frame given the animation's own pose.
    pub fn layer(&mut self, sk: &Skeleton, base: &Pose, _model: Mat4) -> Option<PoseLayer> {
        if let Some(r) = &self.ragdoll {
            let p = r.pelvis();
            let frame = Mat4::from_translation(Vec3::new(p.x, p.y - sk.bind[rig::HIPS].y, p.z));
            let pose = r.to_pose(sk, frame);
            self.last = Some((pose, frame));
            return Some(PoseLayer { pose, model: Some(frame), upper: 0.0 });
        }
        if let Some(gu) = &self.getup {
            let frame = Mat4::from_rotation_translation(Quat::from_rotation_y(gu.yaw), gu.feet);
            return Some(PoseLayer { pose: gu.pose_on(sk), model: Some(frame), upper: 0.0 });
        }
        if self.flinch_mag < 0.01 {
            return None;
        }
        let mut pose = *base;
        for (k, s) in self.springs.iter().enumerate() {
            let q = s.local_rotation;
            let joints = FLINCH[k].1;
            let w = 1.0 / joints.len() as f32;
            for &j in joints {
                let part = Quat::IDENTITY.slerp(q, w);
                pose.rot[j] = (part * pose.rot[j]).normalize();
            }
        }
        // the right thigh mirrors the left spring (leg hits buckle both a little)
        let lt = self.springs[6].local_rotation;
        pose.rot[rig::R_THIGH] = (Quat::IDENTITY.slerp(lt, 0.4) * pose.rot[rig::R_THIGH]).normalize();
        // knee buckle: hips drop, knees bend
        if self.buckle > 0.0 {
            let b = self.buckle;
            pose.hips.y -= 0.12 * b;
            for (th, sh) in [(rig::L_THIGH, rig::L_SHIN), (rig::R_THIGH, rig::R_SHIN)] {
                pose.rot[th] = Quat::from_rotation_x(-0.35 * b) * pose.rot[th];
                pose.rot[sh] = Quat::from_rotation_x(0.6 * b) * pose.rot[sh];
            }
        }
        // stumbling: arms out for balance
        let st = match self.balance.state {
            LocomotionBalanceState::SteppingToRecover => 0.5,
            LocomotionBalanceState::Stumbling => 1.0,
            _ => 0.0,
        };
        if st > 0.0 {
            let mut arms = pose;
            set_arm(&mut arms, LEFT, 0.3, 0.9, 0.0, 0.5);
            set_arm(&mut arms, RIGHT, 0.3, 0.9, 0.0, 0.5);
            for j in [rig::L_UARM, rig::L_FARM, rig::R_UARM, rig::R_FARM] {
                pose.rot[j] = rig::slerp_short(pose.rot[j], arms.rot[j], st);
            }
        }
        Some(PoseLayer { pose, model: None, upper: (self.flinch_mag * 3.0).min(1.0) })
    }
}

/// Fall damage (hp) for a landing at `speed` m/s under game gravity `g`:
/// nothing below a 4 m drop, lethal near 22 m.
pub fn fall_damage(speed: f32, g: f32) -> f32 {
    let h = speed * speed / (2.0 * g.max(1.0));
    if h < 4.0 {
        0.0
    } else {
        ((h - 4.0) / 18.0).powf(1.3) * 100.0
    }
}

/// Fallen far enough to go limp on landing (drop height in m).
pub fn landing_knocks_down(speed: f32, g: f32) -> bool {
    speed * speed / (2.0 * g.max(1.0)) > 9.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::play::combat::raycast::test_world::FlatWorld;

    fn sk() -> Skeleton {
        Skeleton::new(rig::Proportions::andreas())
    }

    #[test]
    fn standing_ragdoll_falls_and_settles_on_the_floor() {
        let sk = sk();
        let w = FlatWorld::new(2.0);
        let mut r = Ragdoll::standing(&sk, Vec3::new(0.0, 2.0, 0.0), 0.0, Vec3::ZERO);
        r.impulse(CHEST, Vec3::new(0.0, 0.0, -120.0));
        for i in 0..(120 * 5) {
            r.step(&w, i as f32 * DT);
        }
        assert!(r.still > 0.3, "settles (still {})", r.still);
        for p in r.points() {
            assert!(p.y >= 2.0 + 0.03 && p.y < 2.6, "on the floor: {p}");
            assert!(p.is_finite());
        }
        // pushed backwards from the chest: lies roughly face up
        assert!(r.face_up());
        // limbs kept their lengths
        let l = r.points()[L_KN].distance(r.points()[L_FT]);
        let l0 = sk.bind[rig::L_SHIN].distance(sk.bind[rig::L_FOOT]);
        assert!((l - l0).abs() < 0.03, "shin {l} vs {l0}");
    }

    /// Whoever sinks down after a small push lies about where they stood.
    #[test]
    fn nobody_shoots_away_from_a_small_push() {
        let (sk, w) = (sk(), FlatWorld::new(0.0));
        let mut most = 0.0f32;
        for k in 0..48 {
            let way = Quat::from_rotation_y(k as f32 * 0.7) * Vec3::Z;
            let mut r = Ragdoll::standing(&sk, Vec3::ZERO, 0.0, Vec3::ZERO);
            r.impulse([CHEST, PELVIS, L_KN, R_FT][k % 4], way * (40.0 + 5.0 * k as f32));
            for i in 0..(120 * 4) {
                r.step(&w, i as f32 * DT);
            }
            most = most.max(r.pelvis().with_y(0.0).length());
        }
        println!("at most {most} m away");
        // A push of 280 N s moves 80 kg at 3.5 m/s, and a body is 1 m from hip to foot.
        assert!(most < 2.3, "{most} m");
    }

    #[test]
    fn a_body_never_drawn_is_knocked_aside_and_comes_to_rest() {
        let w = FlatWorld::new(0.0);
        let mut p = Physique::default();
        let mut feet = Vec3::ZERO;
        p.hit(Hit { point: Vec3::Y, impulse: Vec3::X * 8.0 * BODY_MASS, zone: Zone::Belly, knockdown: true });
        for i in 0..600 {
            feet += p.step(feet, Vec3::ZERO, 0.0, &w, i as f32 * DT, None, false).push * DT;
        }
        assert!((0.5..8.0).contains(&feet.length()) && !p.active(), "ends up {feet}");
    }

    #[test]
    fn pose_from_points_reproduces_the_bind_pose() {
        let sk = sk();
        let g = Globals::solve(&sk, &Pose::default());
        let mut q = [Vec3::ZERO; NP];
        for i in 0..NP {
            q[i] = g.pos[JOINT[i]];
        }
        let pose = pose_from_points(&sk, &q);
        let g2 = Globals::solve(&sk, &pose);
        for i in 0..NP {
            assert!(g2.pos[JOINT[i]].distance(q[i]) < 0.02, "joint {} off by {}", JOINT[i], g2.pos[JOINT[i]].distance(q[i]));
        }
    }

    /// Knocked down from every side, they get up on the ground and not through it, without a jump.
    #[test]
    fn nobody_gets_up_through_the_ground() {
        let sk = sk();
        let w = FlatWorld::new(0.0);
        let (mut deep, mut would, mut fast) = (0.0f32, 0.0f32, 0.0f32);
        for k in 0..12 {
            let a = k as f32 * std::f32::consts::TAU / 12.0;
            let mut p = Physique::default();
            let (g, model) = (Globals::solve(&sk, &Pose::default()), Mat4::IDENTITY);
            p.hit(Hit { point: Vec3::Y * 1.5, impulse: Vec3::new(a.sin(), 0.1, a.cos()) * 55.0, zone: Zone::Head, knockdown: true });
            let mut last: Option<f32> = None;
            for i in 0..(12 * 120) {
                p.step(Vec3::ZERO, Vec3::ZERO, 0.0, &w, i as f32 * DT, Some((&sk, &g, model)), false);
                if let Some(gu) = &p.getup {
                    would = would.max(sunk(&sk, &gu.pose()));
                    let pose = gu.pose_on(&sk);
                    deep = deep.max(sunk(&sk, &pose));
                    if let Some(l) = last.replace(pose.hips.y) {
                        fast = fast.max((pose.hips.y - l).abs() / DT);
                    }
                }
            }
            assert!(last.is_some() && !p.is_down(), "{k} is up again");
        }
        println!("{would:.3} m in the ground without help, {deep:.3} m with it, hips at most {fast:.2} m/s");
        assert!(would > 0.05 && deep < 0.001);
        assert!(fast < 2.5, "the hips jump at {fast} m/s");
    }

    #[test]
    fn pose_follows_a_lying_ragdoll() {
        let sk = sk();
        let w = FlatWorld::new(0.0);
        let mut r = Ragdoll::standing(&sk, Vec3::ZERO, 0.3, Vec3::ZERO);
        r.impulse(CHEST, Vec3::new(80.0, 0.0, 60.0));
        for i in 0..(120 * 4) {
            r.step(&w, i as f32 * DT);
        }
        let p = r.pelvis();
        let frame = Mat4::from_translation(Vec3::new(p.x, p.y - sk.bind[rig::HIPS].y, p.z));
        let pose = r.to_pose(&sk, frame);
        let g = Globals::solve(&sk, &pose);
        for i in [PELVIS, CHEST, HEAD, L_KN, R_FT, L_EL] {
            let d = frame.transform_point3(g.pos[JOINT[i]]).distance(r.points()[i]);
            assert!(d < 0.12, "particle {i} drawn {d} m off");
        }
    }

    #[test]
    fn small_hits_flinch_big_hits_knock_down_and_the_body_gets_up() {
        let sk = sk();
        let w = FlatWorld::new(0.0);
        let g = Globals::solve(&sk, &Pose::default());
        let model = Mat4::IDENTITY;
        let mut ph = Physique::new(1.82);
        // a pistol round in the shoulder: flinch, no fall
        ph.hit(Hit::bullet(Vec3::ZERO, 0.0, Vec3::new(0.25, 1.4, 0.0), Vec3::Z, 20.0, false));
        let mut downs = 0;
        for i in 0..60 {
            let o = ph.step(Vec3::ZERO, Vec3::ZERO, 0.0, &w, i as f32 * DT, Some((&sk, &g, model)), false);
            downs += o.down as u32;
        }
        assert_eq!(downs, 0);
        assert!(ph.layer(&sk, &Pose::default(), model).is_some(), "the flinch shows");
        // a car at 12 m/s: down, then up within ~8 s
        ph.hit(Hit::vehicle(Vec3::ZERO, 0.0, Vec3::new(0.0, 0.8, -0.3), Vec3::new(0.0, 0.0, 12.0), 1500.0));
        let (mut fell, mut stood) = (false, false);
        for i in 0..(120 * 10) {
            let o = ph.step(Vec3::ZERO, Vec3::ZERO, 0.0, &w, i as f32 * DT, Some((&sk, &g, model)), false);
            fell |= o.fell;
            if o.stood_up {
                stood = true;
                break;
            }
            let l = ph.layer(&sk, &Pose::default(), model);
            if ph.is_down() {
                let l = l.expect("down poses come from the layer");
                assert!(l.pose.rot.iter().all(|q| q.is_finite()));
            }
        }
        assert!(fell && stood, "fell {fell} stood {stood}");
    }

    #[test]
    fn a_hard_shove_stumbles_without_falling() {
        let w = FlatWorld::new(0.0);
        let mut ph = Physique::new(1.82);
        ph.hit(Hit { point: Vec3::new(0.0, 1.3, 0.0), impulse: Vec3::new(0.0, 0.0, 70.0), zone: Zone::Chest, knockdown: false });
        let mut moved = 0.0;
        let mut min_ctl = 1.0f32;
        for i in 0..240 {
            let o = ph.step(Vec3::ZERO, Vec3::ZERO, 0.0, &w, i as f32 * DT, None, false);
            moved += o.push.z * DT;
            min_ctl = min_ctl.min(o.control);
            assert!(!o.down);
        }
        assert!(moved > 0.25, "stepped back {moved}");
        assert!(min_ctl < 0.6);
    }

    #[test]
    fn zones_and_fall_damage() {
        assert_eq!(Zone::classify(Vec3::ZERO, 0.0, Vec3::new(0.0, 1.7, 0.0), 1.82), Zone::Head);
        assert_eq!(Zone::classify(Vec3::ZERO, 0.0, Vec3::new(0.0, 0.4, 0.0), 1.82), Zone::LeftLeg);
        assert_eq!(Zone::classify(Vec3::ZERO, 0.0, Vec3::new(-0.3, 1.3, 0.0), 1.82), Zone::RightArm);
        assert_eq!(fall_damage(8.0, 19.0), 0.0);
        assert!(fall_damage(20.0, 19.0) > 10.0);
        assert!(fall_damage(30.0, 19.0) >= 100.0);
    }
}
