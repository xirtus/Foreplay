//! Hand to hand on the hero's rig: plays the [`Cue`] of `play::combat::fight`
//! (moves from `foreplay_motion::combat`) with the feet where they stand.

use super::rig::{self, Globals, Pose, Skeleton, HIPS, PARENT, ROOT};
use super::anim::{Limb, LEFT, RIGHT};
use crate::play::combat::fight::Cue;
use bevy_math::{Quat, Vec3};
use foreplay_gameplay::{AnimState, AvatarMode};
use foreplay_motion::body::{BodyDriver, BodyPose};
use foreplay_motion::combat::{self, Arms, Frame};
use foreplay_motion::joints::{self, Joint};
use foreplay_motion::skeleton::{Rig, Skeleton as MotionSkeleton};

/// Fingers of a closed fist (1 = round a handle).
const FIST: f32 = 1.3;

pub struct Fight {
    sk: MotionSkeleton,
    legs: Rig,
    driver: BodyDriver,
    adviser: Option<super::learned::Adviser>,
    /// Size of the body against the one the moves are written for.
    pub scale: f32,
    frame: Frame,
    body: BodyPose,
    /// The blade in the right hand's own (T-pose) axes.
    pub blade: Quat,
    /// The off-hand blade in the left hand's own (T-pose) axes (dual blades).
    pub off_blade: Quat,
    /// The move shown last, and whether only its upper half was.
    shown: Option<(u32, bool)>,
    free: bool,
}

impl std::fmt::Debug for Fight {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Fight").field("shown", &self.shown).finish()
    }
}

/// What [`Fight::apply`] did to the pose.
#[derive(Clone, Copy, Debug)]
pub struct Shown {
    /// Something new began: fade over this many seconds.
    pub fade: Option<f32>,
    /// The move has the whole body, feet included.
    pub whole: bool,
}

impl Fight {
    pub fn new(sk: &Skeleton) -> Option<Self> {
        let (own, _) = combat::body();
        let scale = super::learned::driver(&own, sk)?.leg_ratio;
        let own = own.scaled(scale);
        let driver = super::learned::driver(&own, sk)?;
        let (one, legs) = combat::body();
        let adviser = super::learned::Adviser::new(&one);
        Some(Self { adviser, sk: one, legs, driver, scale, frame: Frame::default(), body: BodyPose::default(), blade: combat::carried(), off_blade: combat::carried_left(), shown: None, free: true })
    }

    /// Can the hero fight like this now?
    pub fn covers(a: &AnimState) -> bool {
        a.grounded && matches!(a.mode, AvatarMode::Walk | AvatarMode::Sprint | AvatarMode::Crouch)
    }

    /// Lay the move over `pose`.
    pub fn apply(&mut self, sk: &Skeleton, a: &AnimState, cue: Option<&Cue>, dt: f32, pose: &mut Pose) -> Shown {
        let before = self.shown;
        let Some(cue) = cue.filter(|_| Self::covers(a)) else {
            self.shown = None;
            // Back to just carrying it.
            let k = 1.0 - (-dt / 0.15).exp();
            self.blade = self.blade.slerp(combat::carried(), k);
            self.off_blade = self.off_blade.slerp(combat::carried_left(), k);
            return Shown { fade: before.map(|_| 0.35), whole: false };
        };
        let walking = cue.guard && a.speed > 0.3;
        cue.play.at(cue.time, cue.alive, &self.sk, &self.legs, &mut self.frame);
        let f = &mut self.frame;
        if let Some((_, q)) = f.blade {
            let hand = f.globals.rot[self.sk.find(&["RightHand"]).unwrap_or(0)];
            self.blade = (hand.inverse() * q).normalize();
        }
        if let Some((_, q)) = f.off_blade {
            let hand = f.globals.rot[self.sk.find(&["LeftHand"]).unwrap_or(0)];
            self.off_blade = (hand.inverse() * q).normalize();
        }
        let two_hand = cue.play.arms.is_two_handed();
        // Two hands on one grip leave the arms no choice worth asking about.
        if let Some(i) = self.adviser.as_ref().filter(|_| !two_hand && cue.play.arms != Arms::Dual) {
            i.advise(&self.sk, &mut f.globals);
        }
        for p in &mut f.globals.pos {
            *p *= self.scale;
        }
        // Two hands on one grip have to meet there. Any other arm keeps its
        // angles, so a fist stays in line with its forearm on longer arms too.
        self.driver.copy(&f.globals, if two_hand { 1.0 } else { 0.0 }, &mut self.body);
        // From where the move began into the body's own space now.
        let back = Quat::from_rotation_y(cue.yaw - a.yaw);
        let here = Quat::from_rotation_y(-a.yaw) * (cue.pos - a.pos);
        let world = |j: usize| back * self.body.world[j];
        let joints = if walking { rig::SPINE..rig::L_THIGH } else { HIPS..rig::R_TOE + 1 };
        let g = Globals::solve(sk, pose);
        if !walking {
            pose.rot[ROOT] = Quat::IDENTITY;
            pose.hips = back * self.body.pos[HIPS] + Vec3::new(here.x, 0.0, here.z) - sk.bind[HIPS];
        }
        for j in joints.filter(|j| *j != rig::JAW) {
            let q = (world(PARENT[j]).inverse() * world(j)).normalize();
            pose.rot[j] = match j {
                HIPS => world(HIPS),
                // Walking, the back keeps half of the stride's own swing.
                rig::SPINE if walking => (g.rot[HIPS].inverse() * g.rot[HIPS].slerp(world(rig::SPINE), 0.5)).normalize(),
                _ => q,
            };
        }
        // Away from the blow itself, wrists stay inside their easy range (a
        // two-handed weapon is held by both, so there they fit the grip).
        if !two_hand {
            let m = &cue.play;
            let away = if m.end > 0.0 { (m.hit - 0.03 - cue.time).max(cue.time - m.through - 0.02) } else { 1.0 };
            let ease = (away / 0.12).clamp(0.0, 1.0);
            for l in [LEFT, RIGHT] {
                let held = joints::limit(Joint::Wrist, l.side > 0.0, pose.rot[l.hand]);
                pose.rot[l.hand] = pose.rot[l.hand].slerp(held, ease * ease * (3.0 - 2.0 * ease));
            }
        }
        let left_armed = two_hand || cue.play.arms == Arms::Dual;
        let fists = cue.play.arms == Arms::Fists;
        super::anim::set_fingers(pose, RIGHT, if fists { FIST } else { 1.05 }, 1.0);
        let curl = if fists { (FIST, 1.0) } else if left_armed { (1.05, 1.0) } else { (0.35, 0.3) };
        super::anim::set_fingers(pose, LEFT, curl.0, curl.1);
        self.shown = Some((cue.serial, walking));
        self.free = !two_hand;
        let fade = match before {
            Some(b) if b == (cue.serial, walking) => None,
            Some(_) if !cue.guard => Some(0.10),
            _ => Some(0.20),
        };
        Shown { fade, whole: !walking }
    }

    pub fn on(&self) -> bool {
        self.shown.is_some()
    }

    /// Fighting with nothing that takes both hands: the arms keep their
    /// angles on the drawn body.
    pub fn free_hands(&self) -> bool {
        self.on() && self.free
    }
}

/// Ankles and turns of the feet, character space.
pub fn ankles(sk: &Skeleton, pose: &Pose) -> [(Vec3, Quat); 2] {
    let g = Globals::solve(sk, pose);
    [LEFT, RIGHT].map(|l| (g.pos[l.foot], g.rot[l.foot]))
}

/// Put the feet of a fading pose where the new one has them.
pub fn replant(sk: &Skeleton, pose: &mut Pose, feet: &[(Vec3, Quat); 2], weight: f32) {
    for (l, foot) in [LEFT, RIGHT].into_iter().zip(feet) {
        let (to, turn) = foot;
        let g = Globals::solve(sk, pose);
        let mid = (g.pos[l.thigh] + g.pos[l.foot]) * 0.5;
        let pole = (g.pos[l.shin] - mid).normalize_or(Vec3::Z) + Vec3::Z * 0.2;
        rig::two_bone_ik(sk, pose, l.thigh, l.shin, l.foot, g.pos[l.foot].lerp(*to, weight), pole);
        let now = Globals::solve(sk, pose);
        pose.rot[l.foot] = (now.rot[l.shin].inverse() * rig::slerp_short(g.rot[l.foot], *turn, weight)).normalize();
    }
}

/// The balls of the feet and their headings, in the world, as a body `scale`
/// times the fighters' own has them.
pub fn feet(g: &Globals, model: bevy_math::Mat4, scale: f32) -> crate::play::combat::fight::Feet {
    let (_, r, _) = model.to_scale_rotation_translation();
    [LEFT, RIGHT].map(|l: Limb| {
        let d = r * g.rot[l.foot] * Vec3::Z;
        (model.transform_point3(combat::ball_of(g.pos[l.foot], g.rot[l.foot], scale)), d.x.atan2(d.z))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::play::combat::fight::Fighter;
    use crate::play::combat::melee::{weapon_data, MoveId};
    use crate::play::combat::raycast::test_world::FlatWorld;
    use crate::play::hero::Hero;

    /// The hero throws a chain at someone: fists end on them with a long arm,
    /// and a foot that stands stays where it is.
    #[test]
    fn the_hero_lands_a_chain_with_planted_feet() {
        const DT: f32 = 1.0 / 120.0;
        let w = FlatWorld::new(0.0);
        let mut hero = Hero::andreas();
        hero.anim.fight = Fight::new(&hero.ch.sk);
        let mut f = Fighter::default();
        let foe = Vec3::new(0.0, 1.2, 1.3);
        let (mut pos, mut t) = (Vec3::ZERO, 0.0f32);
        let pose = |hero: &mut Hero, f: &mut Fighter, pos: Vec3, t: f32| {
            let a = AnimState { pos, grounded: true, action: -1.0, mode_time: t, ..Default::default() };
            hero.set_fight(f.cue.as_ref());
            hero.pose(&a, &w, t);
            let (feet, scale) = hero.fight_feet().unwrap();
            (f.feet, f.scale) = (Some(feet), scale);
            feet
        };
        pose(&mut hero, &mut f, pos, t);
        let mut was: Option<crate::play::combat::fight::Feet> = None;
        let (mut slid, mut stood) = (0.0f32, 0);
        for (id, hand) in [(MoveId::Light1, rig::L_HAND), (MoveId::Light2, rig::R_HAND), (MoveId::Heavy1, 0)] {
            f.attack(Arms::Fists, id, pos, 0.0, Some((foe, 0.15)));
            let s = weapon_data(Arms::Fists, id).spec;
            let all = (s.startup_frames + s.active_frames + s.recovery_frames) as u32 * 2;
            for tick in 0..all {
                t += DT;
                pos += f.step(Some(Arms::Fists), Some((id, tick)), None, false, false, pos, 0.0, 0.0).0;
                if tick % 2 == 1 {
                    let feet = pose(&mut hero, &mut f, pos, t);
                    if let Some(was) = was {
                        for (a, b) in feet.iter().zip(&was) {
                            // On the floor, and not on its way up or down.
                            if a.0.y < 0.05 && (a.0.y - b.0.y).abs() < 1e-4 {
                                slid += (a.0 - b.0).length();
                                stood += 1;
                            }
                        }
                    }
                    was = Some(feet);
                }
                if hand != 0 && tick == s.startup_frames as u32 * 2 {
                    let (fist, _) = hero.joint_world(hand);
                    let gap = (foe - fist).with_y(0.0).length();
                    assert!(gap < 0.35, "{id:?}: the wrist is {gap} m from the middle of them");
                    let arm = if hand == rig::L_HAND { LEFT } else { RIGHT };
                    let g = hero.globals();
                    let bend = (g.pos[arm.farm] - g.pos[arm.uarm]).angle_between(g.pos[arm.hand] - g.pos[arm.farm]);
                    assert!(bend < 0.8, "{id:?} lands with the elbow bent {bend} rad");
                }
            }
        }
        assert!(stood > 60, "only {stood} standing frames");
        let speed = slid / stood as f32 * 60.0;
        assert!(speed < 0.06, "standing feet slide {speed} m/s");
    }
}
