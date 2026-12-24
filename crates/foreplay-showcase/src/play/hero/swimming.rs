//! Swimming on the hero's rig (`foreplay_motion::swim`, plugin
//! `learned-motion`): treading water, breaststroke, crawl and swimming under
//! water, chosen by speed, each stroke as long as the way it makes.

use super::anim::{set_fingers, LEFT, RIGHT};
use super::rig::{self, Pose, Skeleton, HIPS, PARENT, ROOT};
use bevy_math::{Quat, Vec3};
use foreplay_gameplay::{AnimState, AvatarMode};
use foreplay_motion::body::{BodyDriver, BodyPose};
use foreplay_motion::swim::{self, Moment, Stroke, Swimmer, ALL};

/// The feet of someone afloat are this far under the surface (where the
/// avatar's physics has them), whatever stroke they swim.
pub const FEET_UNDER: f32 = 1.42;
/// Swimming slower than this is keeping afloat, m/s.
const STILL: f32 = 0.35;
/// The crawl takes over from the breaststroke here, m/s, and hands back a
/// little lower.
const CRAWL: [f32; 2] = [1.75, 2.0];
/// Seconds from one stroke to another.
const CHANGE: f32 = 0.55;

pub struct Swimming {
    swimmer: Swimmer,
    driver: BodyDriver,
    adviser: Option<super::learned::Adviser>,
    scale: f32,
    /// Share of each stroke in the pose, and where it is in its loop.
    share: [f32; ALL.len()],
    phase: [f32; ALL.len()],
    now: Stroke,
    climb: f32,
    /// Off dry land: start with the stroke at once.
    fresh: bool,
    one: Moment,
    all: Moment,
    body: BodyPose,
    /// How hard the water is pushed, 0..1.
    pub push: f32,
}

impl std::fmt::Debug for Swimming {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Swimming").field("stroke", &self.now).finish()
    }
}

fn index(s: Stroke) -> usize {
    ALL.iter().position(|a| *a == s).unwrap_or(0)
}

impl Swimming {
    pub fn new(sk: &Skeleton) -> Option<Self> {
        let swimmer = Swimmer::default();
        let scale = super::learned::driver(&swimmer.sk, sk)?.leg_ratio;
        let driver = super::learned::driver(&swimmer.sk.scaled(scale), sk)?;
        Some(Self {
            adviser: super::learned::Adviser::new(&swimmer.sk),
            swimmer,
            driver,
            scale,
            share: Default::default(),
            phase: Default::default(),
            now: Stroke::Tread,
            climb: 0.0,
            fresh: true,
            one: Moment::default(),
            all: Moment::default(),
            body: BodyPose::default(),
            push: 0.0,
        })
    }

    pub fn covers(a: &AnimState) -> bool {
        matches!(a.mode, AvatarMode::Swim | AvatarMode::Dive)
    }

    /// Out of the water.
    pub fn leave(&mut self) {
        self.fresh = true;
        self.push = 0.0;
    }

    pub fn stroke(&self) -> Stroke {
        self.now
    }

    /// The stroke for this way of moving.
    fn choose(&self, a: &AnimState) -> Stroke {
        let v = if a.mode == AvatarMode::Dive { a.velocity.length() } else { a.speed } / self.scale;
        if v < STILL {
            return Stroke::Tread;
        }
        if a.mode == AvatarMode::Dive {
            return Stroke::Under;
        }
        if v > CRAWL[usize::from(self.now != Stroke::Crawl)] { Stroke::Crawl } else { Stroke::Breast }
    }

    /// The pose in character space for this frame; `base` for the joints
    /// swimming has nothing to say about.
    pub fn pose(&mut self, sk: &Skeleton, a: &AnimState, dt: f32, base: &Pose) -> Pose {
        let v = a.velocity.length().max(a.speed) / self.scale;
        self.now = self.choose(a);
        let under = a.mode == AvatarMode::Dive;
        let flat = a.velocity.with_y(0.0).length();
        // Upright and still, going up or down turns nobody over.
        let climb = if under { a.velocity.y.atan2(flat.max(0.6)).clamp(-1.1, 0.9) } else { 0.0 };
        self.climb += (climb - self.climb) * if self.fresh { 1.0 } else { 1.0 - (-dt / 0.25).exp() };
        for (k, s) in ALL.into_iter().enumerate() {
            let on = s == self.now;
            if on && self.share[k] <= 0.0 {
                // Every stroke starts from its glide.
                self.phase[k] = 0.0;
            }
            let step = if self.fresh { 1.0 } else { dt / CHANGE };
            self.share[k] = (self.share[k] + if on { step } else { -step }).clamp(0.0, 1.0);
            // As many strokes as the way takes, within what arms can do.
            let easy = 1.0 / swim::seconds(s);
            let rate = match swim::metres(s) {
                m if m > 0.0 => (v / m).clamp(0.75 * easy, 1.6 * easy),
                _ => easy,
            };
            self.phase[k] = (self.phase[k] + rate * dt).rem_euclid(1.0);
        }
        self.fresh = false;

        let ease = |x: f32| x * x * (3.0 - 2.0 * x);
        let mut sum = 0.0;
        self.push = 0.0;
        for (k, s) in ALL.into_iter().enumerate() {
            let w = ease(self.share[k]);
            if w <= 0.0 {
                continue;
            }
            self.swimmer.at(s, self.phase[k], if s == Stroke::Tread { 0.0 } else { self.climb }, &mut self.one);
            sum += w;
            let t = w / sum;
            self.push += (self.one.push - self.push) * t;
            if t >= 1.0 {
                std::mem::swap(&mut self.one, &mut self.all);
                continue;
            }
            self.all.root = self.all.root.lerp(self.one.root, t);
            for (a, b) in self.all.rot.iter_mut().zip(&self.one.rot) {
                *a = rig::slerp_short(*a, *b, t);
            }
        }
        let m = &mut self.all;
        let rest = sk.bind[HIPS].y;
        self.swimmer.sk.fk(m.root, &m.rot, &mut m.globals);
        if let Some(i) = &self.adviser {
            i.advise(&self.swimmer.sk, &mut m.globals);
        }
        let hips = m.globals.pos[0];
        for p in &mut m.globals.pos {
            *p = (*p - hips) * self.scale;
        }
        self.driver.copy(&m.globals, 0.0, &mut self.body);

        let mut pose = *base;
        pose.rot[ROOT] = Quat::IDENTITY;
        pose.rot[HIPS] = self.body.world[HIPS];
        for j in (HIPS + 1..=rig::R_TOE).filter(|j| *j != rig::JAW) {
            pose.rot[j] = (self.body.world[PARENT[j]].inverse() * self.body.world[j]).normalize();
        }
        // Under water the middle of the body is where it is; afloat it hangs
        // from the surface.
        pose.hips = Vec3::Y * if under { 0.0 } else { FEET_UNDER + hips.y * self.scale - rest };
        for l in [LEFT, RIGHT] {
            set_fingers(&mut pose, l, 0.10, 0.05);
        }
        pose
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::play::hero::anim::Gait;
    use crate::play::hero::Hero;
    use bevy_math::Vec2;
    use foreplay_gameplay::{Surface, WaterSample, WorldQuery};

    struct Lake;
    impl WorldQuery for Lake {
        fn height(&self, _: f32, _: f32) -> f32 {
            -20.0
        }
        fn normal(&self, _: f32, _: f32) -> Vec3 {
            Vec3::Y
        }
        fn water(&self, _: f32, _: f32, _: f32) -> Option<WaterSample> {
            Some(WaterSample { height: 0.0, normal: Vec3::Y, flow: Vec2::ZERO, breaking: 0.0 })
        }
        fn blocked(&self, _: Vec3, _: f32) -> bool {
            false
        }
        fn push_out(&self, _: Vec3, _: f32) -> Vec2 {
            Vec2::ZERO
        }
        fn surface(&self, _: f32, _: f32) -> Surface {
            Surface::Sand
        }
    }

    /// Off a still start through every stroke, under water and up again:
    /// no joint jumps, and at the surface the head stays at the surface.
    #[test]
    fn the_hero_changes_strokes_without_a_jump() {
        const DT: f32 = 1.0 / 60.0;
        let mut hero = Hero::from_character(Hero::andreas().ch.clone(), Gait::BRAWLER);
        let mut pos = Vec3::new(0.0, -FEET_UNDER, 0.0);
        let mut v = Vec3::ZERO;
        let mut was: Option<Vec<Vec3>> = None;
        let mut seen = std::collections::BTreeSet::new();
        for i in 0..60 * 14 {
            let t = i as f32 * DT;
            let (mode, want) = match t {
                t if t < 2.0 => (AvatarMode::Swim, Vec3::ZERO),
                t if t < 5.0 => (AvatarMode::Swim, Vec3::Z * 1.4),
                t if t < 8.0 => (AvatarMode::Swim, Vec3::Z * 2.8),
                t if t < 10.0 => (AvatarMode::Dive, Vec3::new(0.0, -1.2, 1.8)),
                t if t < 12.0 => (AvatarMode::Dive, Vec3::new(0.0, 1.2, 1.8)),
                _ => (AvatarMode::Swim, Vec3::Z * 0.1),
            };
            v += (want - v) * (1.0 - (-2.6 * DT).exp());
            pos += v * DT;
            if mode == AvatarMode::Swim {
                pos.y = -FEET_UNDER;
            }
            let a = AnimState { mode, pos, velocity: v, speed: v.with_y(0.0).length(), action: -1.0, mode_time: t, ..Default::default() };
            hero.pose(&a, &Lake, t);
            seen.insert(format!("{:?}", hero.anim.swimming.as_ref().unwrap().stroke()));
            let at: Vec<Vec3> = (HIPS..=rig::R_TOE).map(|j| hero.joint_world(j).0 - pos).collect();
            if let Some(was) = &was {
                for (k, (a, b)) in at.iter().zip(was).enumerate() {
                    let speed = a.distance(*b) / DT;
                    assert!(speed < 13.0, "{t:.2} s: {} at {speed:.1} m/s", rig::JOINT_NAMES[k + HIPS]);
                }
            }
            let head = hero.joint_world(rig::HEAD).0.y;
            if mode == AvatarMode::Swim && !(11.9..12.8).contains(&t) {
                assert!((-0.25..0.45).contains(&head), "{t:.2} s: head at {head:.2}");
            }
            was = Some(at);
        }
        assert_eq!(seen.len(), 4, "{seen:?}");
    }
}
