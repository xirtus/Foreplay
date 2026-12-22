//! The engine animation stack on imported bodies (the Fernbank / Hyper
//! motion pipeline, `foreplay_core::locomotion_crafter`, `ik_motion`).
//!
//! [`super::model::ModelBody`] produces a source pose per frame (baked clips,
//! the procedural rig retargeted, layers); this module turns it into the
//! final pose the way Fernbank's in-place locomotion does:
//!
//! 1. [`Inertia`]: every source switch (idle <-> walk, walk -> stop, jump,
//!    land, aim, attack, talk) is a Bollo velocity-difference inertialized
//!    transition (`BonePoseInertializer`): the outgoing pose and its joint
//!    velocities decay into the single incoming pose, no double evaluation,
//!    no frozen-pose cross-fade.
//! 2. [`gait_sync`]: walk / run share one foot phase (`FootPhaseSyncGroup`,
//!    left heel strikes aligned per clip) so blending never crosses the legs.
//! 3. [`Gaze`]: anatomical look-at (`AnatomicalLookAtSolver`: 40/60 neck /
//!    head, clamped yaw / pitch, critically damped).
//! 4. [`Grounding`]: foot planting on the real ground under each foot
//!    (decks, paving, stairs, sand, slopes, the drawn road ribbons): measured
//!    sole contact points (heel, ball, toe tip) of the model's own mesh,
//!    world-space foot locks while planted (no sliding), shuffle steps when
//!    turning in place, the pelvis dropping to the lower foot, analytic
//!    two-bone leg IK (`ik_motion::solve_two_bone_ik`) and ankles aligned to
//!    the ground normal (`SlopeFootPlantSolver::clamp_slope_alignment`).

use crate::play::models::clip::{Clip, LocalPose};
use crate::play::models::skel::{Bone, Skel, Trs};
use crate::play::models::CharacterAsset;
use bevy_math::{Mat4, Quat, Vec2, Vec3};
use foreplay_motion::body::{heel_turn, heel_up};
use foreplay_core::ik_motion::solve_two_bone_ik;
use foreplay_core::locomotion_crafter::{
    compute_pose_velocities, AnatomicalLookAtConfig, AnatomicalLookAtSolver, BonePoseInertializer, FootPhaseSyncGroup, FootSyncEventKind, FootSyncMarker, HumanoidPoseTrs, JointTrs, JointVelocity, QuinticScalarDecay,
    SlopeFootPlantSolver,
};
use foreplay_gameplay::WorldQuery;

fn rot_of(m: &Mat4) -> Quat {
    m.to_scale_rotation_translation().1.normalize()
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a).max(1e-5)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn ease(dt: f32, tau: f32) -> f32 {
    if dt <= 0.0 {
        1.0
    } else {
        1.0 - (-dt / tau.max(1e-4)).exp()
    }
}

fn wrap_pi(a: f32) -> f32 {
    (a + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI
}

/// Critically damped spring step (x, v) towards `target`.
fn spring(x: f32, v: f32, target: f32, omega: f32, dt: f32) -> (f32, f32) {
    if dt <= 0.0 {
        return (target, 0.0);
    }
    let e = x - target;
    let ex = (-omega * dt).exp();
    let k = v + omega * e;
    (target + (e + k * dt) * ex, (v - omega * k * dt) * ex)
}

// ------------------------------------------------------------ inertialization

/// Bollo inertialization of a model's local pose (see the module docs).
#[derive(Debug, Default)]
pub struct Inertia {
    inert: BonePoseInertializer,
    since: f32,
    prev: Option<HumanoidPoseTrs>,
    prev_vel: Vec<JointVelocity>,
    pending: Option<f32>,
}

impl Inertia {
    fn to_h(sk: &Skel, p: &LocalPose) -> HumanoidPoseTrs {
        let hips = sk.bone(Bone::Hips);
        HumanoidPoseTrs::new(sk.joints.iter().enumerate().map(|(j, jt)| JointTrs::from_tr(if Some(j) == hips { p.hips } else { jt.rest.t }, p.rot[j])).collect())
    }

    /// Start a transition of `dur` seconds on the next [`Self::apply`]
    /// (the longest request in a frame wins).
    pub fn trigger(&mut self, dur: f32) {
        self.pending = Some(self.pending.map_or(dur, |d: f32| d.max(dur)));
    }

    pub fn active(&self) -> bool {
        self.inert.is_active()
    }

    /// Inertialize `pose` (the incoming source pose) in place.
    pub fn apply(&mut self, sk: &Skel, dt: f32, pose: &mut LocalPose) {
        let h = Self::to_h(sk, pose);
        if let (Some(dur), Some(prev)) = (self.pending.take(), self.prev.as_ref()) {
            // clamp the outgoing velocities: a pop upstream must not fling the decay
            let vel: Vec<JointVelocity> = self.prev_vel.iter().map(|v| JointVelocity { linear: v.linear.clamp_length_max(3.0), angular: v.angular.clamp_length_max(14.0) }).collect();
            self.inert.trigger_transition(prev, &vel, &h, &[], dur);
            self.since = 0.0;
        }
        self.since += dt;
        let out = self.inert.evaluate_at(&h, self.since);
        if let Some(prev) = &self.prev {
            if dt > 1e-4 {
                self.prev_vel = compute_pose_velocities(prev, &out, dt);
            }
        }
        let hips = sk.bone(Bone::Hips);
        for (j, jt) in out.joints.iter().enumerate() {
            pose.rot[j] = jt.rotation;
            if Some(j) == hips {
                pose.hips = jt.translation;
            }
        }
        self.prev = Some(out);
    }
}

// ------------------------------------------------------------ gait phase sync

/// Phase (0..1) of the left heel strike in a walk / run clip: the frame
/// where the left foot is furthest ahead of the right one.
pub fn heel_strike_phase(sk: &Skel, clip: &Clip) -> f32 {
    let (Some(lf), Some(rf)) = (sk.bone(Bone::LFoot), sk.bone(Bone::RFoot)) else { return 0.0 };
    let mut p = LocalPose::rest(sk);
    let mut trs = Vec::new();
    let mut g = Vec::new();
    let n = 48;
    let mut best = (f32::MIN, 0.0);
    for k in 0..n {
        let u = k as f32 / n as f32;
        clip.sample(u * clip.duration(), true, &mut p);
        p.to_trs(sk, &mut trs);
        sk.globals(&trs, &mut g);
        let d = g[lf].w_axis.z - g[rf].w_axis.z;
        if d > best.0 {
            best = (d, u);
        }
    }
    best.1
}

/// The walk / run sync group: one foot phase for both clips, their left
/// heel strikes aligned.
pub fn gait_sync(asset: &CharacterAsset, walk: usize, run: Option<usize>, walk_speed: f32, run_speed: f32) -> FootPhaseSyncGroup {
    let mut g = FootPhaseSyncGroup::new("model_locomotion");
    for (k, speed) in [(Some(walk), walk_speed), (run, run_speed)] {
        let Some(c) = k.and_then(|k| asset.clips.get(k)) else { continue };
        let lhs = heel_strike_phase(&asset.skel, c);
        g.add_clip(c.name.clone(), c.duration(), speed, vec![FootSyncMarker::new(FootSyncEventKind::LeftHeelStrike, lhs), FootSyncMarker::new(FootSyncEventKind::RightHeelStrike, (lhs + 0.5).rem_euclid(1.0))]);
    }
    g
}

// ------------------------------------------------------------ look-at

/// Anatomical head / neck look-at on a model skeleton.
#[derive(Debug)]
pub struct Gaze {
    solver: AnatomicalLookAtSolver,
}

impl Default for Gaze {
    fn default() -> Self {
        Self { solver: AnatomicalLookAtSolver::new(AnatomicalLookAtConfig { spring_omega: 7.0, ..Default::default() }) }
    }
}

impl Gaze {
    /// Turn the neck and head of `pose` towards `target` (world), springing
    /// back to the animation when there is none. `scene_to_world` places the
    /// skeleton.
    pub fn apply(&mut self, sk: &Skel, pose: &mut LocalPose, scene_to_world: Mat4, target: Option<Vec3>, dt: f32) {
        let (Some(nj), Some(hj), Some(cj)) = (sk.bone(Bone::Neck), sk.bone(Bone::Head), sk.bone(Bone::Spine2).or(sk.bone(Bone::Spine1))) else { return };
        let mut trs = Vec::new();
        let mut g = Vec::new();
        pose.to_trs(sk, &mut trs);
        sk.globals(&trs, &mut g);
        let rw = rot_of(&scene_to_world);
        // chest facing (rest faces +Z) in world
        let chest = (rw * rot_of(&g[cj]) * sk.rest_rot[cj].inverse()).normalize();
        let fwd = chest * Vec3::Z;
        let chest_yaw = Quat::from_rotation_y(fwd.x.atan2(fwd.z));
        let (ty, tp) = match target {
            Some(t) => {
                let head = scene_to_world.transform_point3(g[hj].w_axis.truncate());
                let d = chest_yaw.inverse() * (t - head);
                let yaw = d.x.atan2(d.z);
                // behind the shoulder: give up rather than snap the neck
                if yaw.abs() > 2.1 { (0.0, 0.0) } else { (yaw, d.y.atan2(Vec2::new(d.x, d.z).length().max(1e-3))) }
            }
            None => (0.0, 0.0),
        };
        let out = self.solver.solve_angles(ty, tp, dt);
        if out.clamped_yaw_rad.abs() < 1e-3 && out.clamped_pitch_rad.abs() < 1e-3 {
            return;
        }
        let total = Quat::from_euler(bevy_math::EulerRot::YXZ, out.clamped_yaw_rad, -out.clamped_pitch_rad, 0.0);
        let qn = chest_yaw * out.neck_rotation * chest_yaw.inverse();
        let qt = chest_yaw * total * chest_yaw.inverse();
        let parent = |j: usize| sk.joints[j].parent.map(|p| rw * rot_of(&g[p])).unwrap_or(rw);
        let rn = rw * rot_of(&g[nj]);
        let rh = rw * rot_of(&g[hj]);
        let rn2 = (qn * rn).normalize();
        let rh2 = (qt * rh).normalize();
        pose.rot[nj] = (parent(nj).inverse() * rn2).normalize();
        // the head's parent is the neck in every rig we load
        if sk.joints[hj].parent == Some(nj) {
            pose.rot[hj] = (rn2.inverse() * rh2).normalize();
        }
    }
}

// ------------------------------------------------------------ grounding

/// Sole contact points of one foot, measured on the bind mesh.
#[derive(Clone, Copy, Debug)]
pub struct FootContacts {
    pub foot: usize,
    pub toe: Option<usize>,
    /// Heel and ball in the foot joint's bind frame, the toe tip in the toe's.
    heel: Vec3,
    ball: Vec3,
    tip: Vec3,
    /// Bind-pose ankle (foot joint) height over the sole, scene units.
    pub ankle_height: f32,
    /// Bind-pose sole height (lowest foot vertex), scene units.
    pub sole_y: f32,
}

/// Heel / ball / toe-tip contacts of both feet from the model's skinned
/// vertices (those weighted mostly to a foot or toe joint).
pub fn measure_feet(asset: &CharacterAsset) -> [Option<FootContacts>; 2] {
    let sk = &asset.skel;
    let mut out = [None, None];
    for (side, (fb, tb)) in [(Bone::LFoot, Bone::LToe), (Bone::RFoot, Bone::RToe)].into_iter().enumerate() {
        let Some(foot) = sk.bone(fb) else { continue };
        // the foot and everything under it (toe, toe end)
        let mut under = vec![false; sk.len()];
        under[foot] = true;
        for j in 0..sk.len() {
            if let Some(p) = sk.joints[j].parent {
                if under[p] {
                    under[j] = true;
                }
            }
        }
        let mut pts: Vec<Vec3> = Vec::new();
        for part in &asset.model.parts {
            if part.weights.is_empty() {
                continue;
            }
            for (v, w) in part.mesh.vertices.iter().zip(&part.weights) {
                let mut s = 0.0;
                for k in 0..4 {
                    if (w.j[k] as usize) < under.len() && under[w.j[k] as usize] {
                        s += w.w[k];
                    }
                }
                if s > 0.6 {
                    pts.push(Vec3::from(v.pos));
                }
            }
        }
        if pts.len() < 12 {
            continue;
        }
        let zmin = pts.iter().map(|p| p.z).fold(f32::MAX, f32::min);
        let zmax = pts.iter().map(|p| p.z).fold(f32::MIN, f32::max);
        let len = (zmax - zmin).max(1e-3);
        let sole_y = pts.iter().map(|p| p.y).fold(f32::MAX, f32::min);
        let band = |a: f32, b: f32, z: f32| -> Vec3 {
            let sel: Vec<&Vec3> = pts.iter().filter(|p| p.z >= zmin + a * len && p.z <= zmin + b * len).collect();
            let y = sel.iter().map(|p| p.y).fold(f32::MAX, f32::min);
            let x = sel.iter().map(|p| p.x).sum::<f32>() / sel.len().max(1) as f32;
            Vec3::new(x, if y == f32::MAX { sole_y } else { y }, zmin + z * len)
        };
        let heel = band(0.0, 0.25, 0.1);
        let ball = band(0.55, 0.8, 0.68);
        let tip = band(0.88, 1.0, 0.96);
        let toe = sk.bone(tb);
        let local = |j: usize, p: Vec3| sk.rest_global[j].inverse().transform_point3(p);
        out[side] = Some(FootContacts {
            foot,
            toe,
            heel: local(foot, heel),
            ball: local(foot, ball),
            tip: local(toe.unwrap_or(foot), tip),
            ankle_height: sk.rest_pos[foot].y - sole_y,
            sole_y,
        });
    }
    out
}

#[derive(Clone, Copy, Debug, Default)]
struct FootLock {
    locked: bool,
    anchor: Vec2,
    yaw: f32,
    release_dir: Vec2,
    release: QuinticScalarDecay,
    release_t: f32,
    /// Shuffle step: (from, elapsed).
    step: Option<(Vec2, f32, f32)>,
    w: f32,
}

/// Per-frame telemetry (tests, tuning).
#[derive(Clone, Copy, Debug, Default)]
pub struct GroundStats {
    /// Lowest sole contact minus the ground under it after the solve (m).
    pub sole_err: [f32; 2],
    /// The same before the solve (the animation as authored).
    pub sole_err_anim: [f32; 2],
    pub planted: [f32; 2],
    pub locked: [bool; 2],
    pub ankle: [Vec3; 2],
    pub ankle_anim: [Vec3; 2],
    pub pelvis: f32,
    pub steps: u32,
    /// Ball of the foot in the world after the solve.
    pub ball: [Vec3; 2],
}

/// What [`Grounding::apply`] needs about the frame.
#[allow(missing_debug_implementations)]
pub struct GroundIn<'a> {
    pub world: &'a dyn WorldQuery,
    /// Scene (skeleton) space -> world.
    pub scene_to_world: Mat4,
    /// The simulation's feet height (`AnimState::pos.y`).
    pub ref_y: f32,
    pub dt: f32,
    /// Feet on the ground this frame (walk / sprint / crouch, grounded).
    pub active: bool,
    /// Standing (no clip stepping): feet stay locked, turning shuffles.
    pub idle: bool,
    /// Extra pelvis drop (landing), m.
    pub dip: f32,
    /// Where the learned motion has the feet; it plants them itself.
    pub feet: Option<[FootPrint; 2]>,
}

/// A foot the motion has placed, on a flat floor.
#[derive(Clone, Copy, Debug)]
pub struct FootPrint {
    /// Ball of the foot over the ground, world xz.
    pub ball: Vec2,
    /// Lowest point of the sole over the ground, m.
    pub lift: f32,
    pub stands: bool,
}

/// Foot planting (see the module docs).
#[derive(Debug)]
pub struct Grounding {
    pub feet: [Option<FootContacts>; 2],
    lock: [FootLock; 2],
    pelvis: f32,
    pelvis_v: f32,
    ik_w: f32,
    /// How much the feet follow [`GroundIn::feet`].
    placed: f32,
    /// How much lower the hips ride for legs shorter than the motion's, m.
    stretch: f32,
    heel_up: [f32; 2],
    pub enabled: bool,
    pub stats: GroundStats,
    trs: Vec<Trs>,
    g: Vec<Mat4>,
}

impl Grounding {
    pub fn new(asset: &CharacterAsset) -> Self {
        Self { feet: measure_feet(asset), lock: Default::default(), pelvis: 0.0, pelvis_v: 0.0, ik_w: 0.0, placed: 0.0, stretch: 0.0, heel_up: [0.0; 2], enabled: true, stats: GroundStats::default(), trs: Vec::new(), g: Vec::new() }
    }

    fn ground(world: &dyn WorldQuery, x: f32, z: f32, ref_y: f32) -> f32 {
        world.ground_below(Vec3::new(x, ref_y + 0.5, z))
    }

    /// Plant the feet of `pose` (scene space, see [`GroundIn`]).
    pub fn apply(&mut self, sk: &Skel, pose: &mut LocalPose, inp: &GroundIn) {
        let dt = inp.dt;
        let want = (inp.active && self.enabled && self.feet.iter().all(|f| f.is_some())) as u8 as f32;
        self.ik_w += (want - self.ik_w) * ease(dt, 0.08);
        if want == 0.0 && self.ik_w < 0.02 {
            self.ik_w = 0.0;
            self.lock = Default::default();
            self.pelvis = 0.0;
            self.pelvis_v = 0.0;
            self.placed = 0.0;
            return;
        }
        let legs = [[Bone::LUpLeg, Bone::LLeg, Bone::LFoot], [Bone::RUpLeg, Bone::RLeg, Bone::RFoot]].map(|b| b.map(|b| sk.bone(b)));
        let chains: Vec<[usize; 3]> = legs.iter().filter_map(|l| Some([l[0]?, l[1]?, l[2]?])).collect();
        if chains.len() != 2 || chains.iter().any(|c| sk.joints[c[1]].parent != Some(c[0]) || sk.joints[c[2]].parent != Some(c[1])) {
            return;
        }
        let (Some(f0), Some(f1)) = (self.feet[0], self.feet[1]) else { return };
        let feet = [f0, f1];
        pose.to_trs(sk, &mut self.trs);
        sk.globals(&self.trs, &mut self.g);
        let w2s = inp.scene_to_world;
        let rw = rot_of(&w2s);
        let world = inp.world;
        let ref_y = inp.ref_y;
        let g = &self.g;
        // ---- the animated feet in world space
        struct Foot {
            ankle: Vec3,
            rot: Quat,
            v: [Vec3; 3],
            yaw: f32,
            low: f32,
        }
        let mut f = [0, 1].map(|i| {
            let fc = feet[i];
            let fm = w2s * g[fc.foot];
            let ankle = fm.w_axis.truncate();
            let tm = w2s * g[fc.toe.unwrap_or(fc.foot)];
            let pts = [fm.transform_point3(fc.heel), fm.transform_point3(fc.ball), tm.transform_point3(fc.tip)];
            let rot = rot_of(&fm);
            let fwd = rot * (sk.rest_rot[fc.foot].inverse() * Vec3::Z);
            Foot { ankle, rot, v: pts.map(|p| p - ankle), yaw: fwd.x.atan2(fwd.z), low: pts.iter().map(|p| p.y).fold(f32::MAX, f32::min) - ref_y }
        });
        // Fresh on the ground: start on the prints. Coming from a clip: ease over.
        let to = inp.feet.is_some() as u8 as f32;
        self.placed = if self.ik_w < 0.3 { to } else { self.placed + (to - self.placed) * ease(dt, 0.06) };
        // ---- planted weights
        let lo = f[0].low.min(f[1].low);
        for i in 0..2 {
            let raw = if let Some(p) = inp.feet { p[i].stands as u8 as f32 } else if inp.idle { 1.0 } else { (1.0 - smoothstep(0.025, 0.07, f[i].low - lo)) * (1.0 - smoothstep(0.07, 0.18, f[i].low)) };
            let l = &mut self.lock[i];
            l.w += (raw - l.w) * ease(dt, 0.03);
            let hk = |p: Vec3| p.y - Self::ground(world, p.x, p.z, ref_y);
            self.stats.sole_err_anim[i] = f[i].v.iter().map(|v| hk(f[i].ankle + *v)).fold(f32::MAX, f32::min);
            self.stats.ankle_anim[i] = f[i].ankle;
        }
        // ---- locks, release, shuffle steps
        let stepping = self.lock.iter().any(|l| l.step.is_some());
        let errs = [0, 1].map(|i| {
            let l = &self.lock[i];
            let a = Vec2::new(f[i].ankle.x, f[i].ankle.z);
            if l.locked { ((l.anchor - a).length(), wrap_pi(f[i].yaw - l.yaw).abs()) } else { (0.0, 0.0) }
        });
        // the foot further off steps first, one at a time
        let mut step_now = None;
        if inp.idle && !stepping {
            let need = |i: usize| errs[i].0 > 0.075 || errs[i].1 > 0.38;
            let pick = if errs[0].0 + errs[0].1 * 0.2 >= errs[1].0 + errs[1].1 * 0.2 { [0, 1] } else { [1, 0] };
            step_now = pick.into_iter().find(|&i| need(i) && self.lock[i].locked);
        }
        let mut targets = [Vec2::ZERO; 2];
        let mut lifts = [0.0f32; 2];
        let mut yaw_fix = [0.0f32; 2];
        for i in 0..2 {
            let mut a = Vec2::new(f[i].ankle.x, f[i].ankle.z);
            let l = &mut self.lock[i];
            if let Some(p) = inp.feet {
                a = a.lerp(p[i].ball - Vec2::new(f[i].v[1].x, f[i].v[1].z), self.placed);
                (l.locked, l.step) = (false, None);
                targets[i] = a;
                // Should a clip take over: lock where the foot is.
                l.anchor = a;
                l.yaw = f[i].yaw;
                l.release_dir = Vec2::ZERO;
                continue;
            }
            if step_now == Some(i) {
                l.step = Some((l.anchor, 0.0, wrap_pi(l.yaw - f[i].yaw)));
                l.locked = false;
                self.stats.steps += 1;
            }
            if let Some((from, el, yaw0)) = l.step {
                let el = el + dt;
                let dur = 0.32;
                let u = (el / dur).clamp(0.0, 1.0);
                let s = u * u * (3.0 - 2.0 * u);
                targets[i] = from.lerp(a, s);
                lifts[i] = 0.055 * (u * std::f32::consts::PI).sin();
                yaw_fix[i] = yaw0 * (1.0 - s);
                l.w = l.w.min(1.0 - (u * std::f32::consts::PI).sin());
                if u >= 1.0 {
                    l.step = None;
                    l.locked = true;
                    l.anchor = a;
                    l.yaw = f[i].yaw;
                } else {
                    l.step = Some((from, el, yaw0));
                }
                continue;
            }
            let release = l.release.evaluate_at(l.release_t);
            l.release_t += dt;
            let cur = a + l.release_dir * release;
            if !l.locked && l.w > 0.6 {
                l.locked = true;
                l.anchor = cur;
                l.yaw = f[i].yaw;
            } else if l.locked && (l.w < 0.35 || (!inp.idle && (l.anchor - a).length() > 0.3)) {
                l.locked = false;
                let d = l.anchor - a;
                l.release_dir = d.normalize_or_zero();
                l.release = QuinticScalarDecay::new(d.length(), 0.0, 0.22);
                l.release_t = 0.0;
            }
            if l.locked {
                targets[i] = l.anchor;
                yaw_fix[i] = wrap_pi(l.yaw - f[i].yaw);
            } else {
                targets[i] = if l.locked { l.anchor } else { a + l.release_dir * l.release.evaluate_at(l.release_t) };
            }
        }
        // ---- ankle heights from the sole contacts on the ground under them
        let mut want_y = [0.0f32; 2];
        let mut rots = [Quat::IDENTITY; 2];
        for i in 0..2 {
            let t = targets[i];
            let w = self.lock[i].w;
            let e = 0.12;
            let gx = Self::ground(world, t.x + e, t.y, ref_y) - Self::ground(world, t.x - e, t.y, ref_y);
            let gz = Self::ground(world, t.x, t.y + e, ref_y) - Self::ground(world, t.x, t.y - e, ref_y);
            let n = Vec3::new(-gx, 2.0 * e, -gz).normalize();
            let align = Quat::IDENTITY.slerp(SlopeFootPlantSolver::clamp_slope_alignment(n, 0.45), w);
            let r = (align * Quat::from_rotation_y(yaw_fix[i]) * f[i].rot).normalize();
            let d = r * f[i].rot.inverse();
            let v = f[i].v.map(|v| d * v);
            f[i].v = v;
            rots[i] = r;
            let contact = v.iter().map(|v| Self::ground(world, t.x + v.x, t.y + v.z, ref_y) - v.y).fold(f32::MIN, f32::max);
            let swing = f[i].ankle.y + (Self::ground(world, t.x, t.y, ref_y) - ref_y);
            want_y[i] = (swing + (contact - swing) * w).max(contact) + lifts[i];
            if let Some(p) = inp.feet {
                want_y[i] += (contact + p[i].lift - want_y[i]) * self.placed;
            }
        }
        // ---- heels up over the ball where shorter legs than the motion's need it
        if let Some(p) = inp.feet {
            for i in 0..2 {
                let [th, sh, _] = chains[i];
                let (hip, knee) = ((w2s * g[th]).w_axis.truncate(), (w2s * g[sh]).w_axis.truncate());
                let reach = 0.985 * (hip.distance(knee) + knee.distance(f[i].ankle));
                let ankle = Vec3::new(targets[i].x, want_y[i], targets[i].y);
                let ball = f[i].v[1];
                let need = if p[i].stands { heel_up(hip + Vec3::Y * self.pelvis, ankle, ball, reach) } else { 0.0 };
                self.heel_up[i] = need.max(self.heel_up[i] * (1.0 - ease(dt, 0.05)));
                let turn = heel_turn(ball, self.heel_up[i] * self.placed);
                let to = ankle + ball - turn * ball;
                targets[i] = Vec2::new(to.x, to.z);
                want_y[i] = to.y;
                f[i].v = f[i].v.map(|v| turn * v);
                rots[i] = (turn * rots[i]).normalize();
            }
        }
        // ---- pelvis: down to the lower foot, up when both feet must rise
        let dy = [want_y[0] - f[0].ankle.y, want_y[1] - f[1].ankle.y];
        let mut target_p = dy[0].min(dy[1]);
        if inp.feet.is_some() {
            // The motion carries the hips; only the ground moves them, and a
            // standing foot out of reach that coming up on its ball (for one
            // left behind) does not bring near enough.
            let mut p = [0, 1].map(|i| Self::ground(world, targets[i].x, targets[i].y, ref_y) - ref_y).into_iter().fold(f32::MAX, f32::min);
            let mut stretch = 0.0f32;
            for i in 0..2 {
                let [th, sh, _] = chains[i];
                let (hip, knee) = ((w2s * g[th]).w_axis.truncate(), (w2s * g[sh]).w_axis.truncate());
                let reach = 0.99 * (hip.distance(knee) + knee.distance(f[i].ankle));
                let flat = Vec2::new(hip.x, hip.z).distance(targets[i]);
                if inp.feet.is_some_and(|f| f[i].stands) && flat < reach {
                    stretch = stretch.min(want_y[i] + (reach * reach - flat * flat).sqrt() - hip.y - p);
                }
            }
            // Stay as low as the last steps needed, not down and up with each.
            self.stretch = stretch.min(self.stretch * (1.0 - ease(dt, 1.0)));
            p += self.stretch;
            target_p += (p - target_p) * self.placed;
        }
        let target_p = (target_p - inp.dip).clamp(-0.45, 0.45);
        (self.pelvis, self.pelvis_v) = spring(self.pelvis, self.pelvis_v, target_p, 18.0, dt);
        let p = self.pelvis * self.ik_w;
        self.stats.pelvis = p;
        // ---- legs: analytic two-bone IK in world space
        let parent_rot = |j: usize| sk.joints[j].parent.map(|q| rw * rot_of(&g[q])).unwrap_or(rw);
        let mut new_rot: Vec<(usize, Quat)> = Vec::with_capacity(6);
        for i in 0..2 {
            let [th, sh, ft] = chains[i];
            let up = Vec3::Y * p;
            let hip = (w2s * g[th]).w_axis.truncate() + up;
            let knee = (w2s * g[sh]).w_axis.truncate() + up;
            let ankle = f[i].ankle + up;
            let full = Vec3::new(targets[i].x, want_y[i], targets[i].y);
            let target = f[i].ankle.lerp(full, self.ik_w);
            let mid = (hip + ankle) * 0.5;
            let fwd = rw * Vec3::Z;
            let bend = (knee - mid).try_normalize().filter(|_| (knee - mid).length() > 0.01).unwrap_or(fwd);
            let (nk, na) = solve_two_bone_ik(hip, knee, ankle, target, knee + bend * 0.5);
            let r_th = rw * rot_of(&g[th]);
            let r_sh = rw * rot_of(&g[sh]);
            let q1 = Quat::from_rotation_arc((knee - hip).normalize_or(Vec3::NEG_Y), (nk - hip).normalize_or(Vec3::NEG_Y));
            let lower = q1 * (ankle - knee);
            let q2 = Quat::from_rotation_arc(lower.normalize_or(Vec3::NEG_Y), (na - nk).normalize_or(Vec3::NEG_Y));
            let r_th2 = (q1 * r_th).normalize();
            let r_sh2 = (q2 * q1 * r_sh).normalize();
            let r_ft2 = f[i].rot.slerp(rots[i], self.ik_w).normalize();
            new_rot.push((th, (parent_rot(th).inverse() * r_th2).normalize()));
            new_rot.push((sh, (r_th2.inverse() * r_sh2).normalize()));
            new_rot.push((ft, (r_sh2.inverse() * r_ft2).normalize()));
            // telemetry: final sole clearance
            let dd = r_ft2 * rots[i].inverse();
            let low = f[i].v.iter().map(|v| {
                let q = na + dd * *v;
                q.y - Self::ground(world, q.x, q.z, ref_y)
            });
            self.stats.sole_err[i] = low.fold(f32::MAX, f32::min);
            self.stats.ankle[i] = na;
            self.stats.planted[i] = inp.feet.map_or(self.lock[i].w, |p| p[i].stands as u8 as f32);
            self.stats.ball[i] = na + dd * f[i].v[1];
            self.stats.locked[i] = self.lock[i].locked;
        }
        for (j, q) in new_rot {
            pose.rot[j] = q;
        }
        // pelvis translation into the hips' parent space
        if let Some(h) = sk.bone(Bone::Hips) {
            let d_scene = w2s.inverse().transform_vector3(Vec3::Y * p);
            let pm = sk.joints[h].parent.map(|q| g[q]).unwrap_or(sk.base[h]);
            pose.hips += pm.inverse().transform_vector3(d_scene);
        }
    }
}

#[cfg(test)]
mod tests;
