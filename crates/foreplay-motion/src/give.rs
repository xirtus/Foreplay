// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Waist, back and neck give a little.
//!
//! A body is asked for as if back and neck were held exactly so. Nobody holds them like that: what
//! is above a joint is heavy, stays behind when the joint is pushed along, and swings back. [`Give`]
//! adds just that, from how the shown body really moves, so every step, stop and lift goes up
//! through waist, back and neck, each a moment after the one below it. Who stands still is still.
//!
//! Give it the body after [`Flow::body`](crate::flow::Flow::body), and place the hands after it.
//!
//! How much: people walking, also with something in their hands and on uneven ground, and stepping
//! over things (CMU motion capture 03_01, 03_02, 07_01, 07_04, 07_05, 35_01, 36_10, 36_20, 113_22,
//! 113_26). Twice in each stride the chest nods by 1.0 to 1.7 degrees and the head by 1 to 2, and
//! once in each stride the head tips by 0.7 to 1.9 and turns by 2 to 4. How stiff
//! and how damped the two springs are is set so that ours comes out there, not measured by itself.
//! That who bends over gives less, because the muscles that hold them up are tight, is a guess.

use crate::limbs::One;
use crate::skeleton::{Globals, Skeleton};
use bevy_math::{Quat, Vec3};

/// What one part does above the joints that carry it.
#[derive(Clone, Copy, Debug)]
struct Part {
    joints: [usize; 3],
    /// How much of a nod, a turn and a tilt each of the joints takes, as measured.
    shares: [Vec3; 3],
    /// Its middle as it is asked for is on the way from the first joint to this one.
    top: usize,
    /// How fast it would swing by itself (rad/s), and how soon that dies away (1: at once).
    swings: f32,
    damped: f32,
    /// How far it is off (as a turn, seen from the joint below) and how that changes.
    off: Vec3,
    rate: Vec3,
    was: Option<Was>,
}

/// The joint that carries it, a moment ago.
#[derive(Clone, Copy, Debug)]
struct Was {
    at: Vec3,
    turn: Quat,
    speed: Vec3,
    spin: Vec3,
    /// Speeds are known from the second moment on.
    moves: bool,
}

/// No push harder than that is believed (m/s², rad/s²): somebody was put somewhere else.
const PUSH: f32 = 25.0;
const TWIST: f32 = 40.0;
/// They never give further than that (radians).
const MOST: f32 = 0.11;

impl Part {
    fn step(&mut self, sk: &Skeleton, dt: f32, much: f32, g: &mut Globals) {
        let j = self.joints[0];
        let up = sk.parents[j].unwrap_or(j);
        let (at, turn) = (g.pos[j], g.rot[up]);
        let arm = (g.pos[self.top] - at) * 0.5;
        let mut now = Was { at, turn, speed: Vec3::ZERO, spin: Vec3::ZERO, moves: true };
        let (mut push, mut twist) = (Vec3::ZERO, Vec3::ZERO);
        if let Some(was) = self.was {
            now.speed = (at - was.at) / dt;
            let q = turn * was.turn.inverse();
            now.spin = if q.w < 0.0 { -q } else { q }.to_scaled_axis() / dt;
            if was.moves {
                push = ((now.speed - was.speed) / dt).clamp_length_max(PUSH);
                twist = ((now.spin - was.spin) / dt).clamp_length_max(TWIST);
            }
        } else {
            now.moves = false;
        }
        self.was = Some(now);
        // A rod that is pushed at its foot, and turned there, stays behind.
        let behind = turn.inverse() * (-arm.cross(push) / (4.0 / 3.0 * arm.length_squared()).max(1e-4) - twist * 0.5);
        let steps = (dt * 60.0).ceil().max(1.0);
        let h = dt / steps;
        for _ in 0..steps as usize {
            self.rate = (self.rate + (behind - self.off * self.swings.powi(2)) * h) / (1.0 + 2.0 * self.damped * self.swings * h);
            self.off += self.rate * h;
        }
        let far = self.off.length();
        // Muscles take over long before a joint is at its end.
        let shown = self.off * (much * MOST * (far / MOST).tanh() / far.max(1e-6));
        for (j, share) in self.joints.into_iter().zip(self.shares) {
            bends(sk, g, j, turn * Quat::from_scaled_axis(shown * share) * turn.inverse());
        }
    }
}

/// Turns a joint, with all that hangs on it.
fn bends(sk: &Skeleton, g: &mut Globals, j: usize, q: Quat) {
    let at = g.pos[j];
    let mut on = vec![false; sk.len()];
    for i in j..sk.len() {
        on[i] = i == j || sk.parents[i].is_some_and(|up| on[up]);
        if on[i] {
            g.rot[i] = (q * g.rot[i]).normalize();
            g.pos[i] = at + q * (g.pos[i] - at);
        }
    }
}

/// Waist, back and neck of one body.
#[derive(Clone, Debug)]
pub struct Give {
    /// 1 as measured, 0 for who holds quite stiff.
    pub much: f32,
    parts: [Part; 2],
}

impl Give {
    /// `None` for a skeleton with other names than [`crate::own::skeleton`].
    #[must_use]
    pub fn new(sk: &Skeleton) -> Option<Self> {
        let f = |n: &str| sk.find(&[n]);
        let part = |joints, top, swings, damped, shares| Part { joints, shares, top, swings, damped, off: Vec3::ZERO, rate: Vec3::ZERO, was: None };
        let back = [Vec3::new(0.61, 0.31, 0.62), Vec3::new(0.13, 0.47, 0.13), Vec3::new(0.26, 0.22, 0.25)];
        let neck = [Vec3::new(0.42, 0.32, 0.32), Vec3::new(0.42, 0.42, 0.44), Vec3::new(0.16, 0.26, 0.24)];
        Some(Self {
            much: 1.0,
            parts: [
                part([f("Spine1")?, f("Spine2")?, f("Chest")?], f("Neck1")?, 14.0, 0.40, back),
                part([f("Neck1")?, f("Neck2")?, f("Head")?], f("HeadEnd")?, 20.0, 0.50, neck),
            ],
        })
    }

    /// Start anew, for a body that was put somewhere else.
    pub fn reset(&mut self) {
        for p in &mut self.parts {
            (p.off, p.rate, p.was) = (Vec3::ZERO, Vec3::ZERO, None);
        }
    }

    /// `dt` seconds later: the back gives to what the hips do, and the neck to what the back does.
    /// `strain` is how near back and neck are to the end of their range as they are asked for (0 in
    /// the middle, 1 at the end): what has no room left does not give.
    pub fn step(&mut self, sk: &Skeleton, dt: f32, strain: [f32; 2], g: &mut Globals) {
        if dt > 0.0 {
            let bent = 1.0 - g.rot[self.parts[0].joints[2]].mul_vec3(Vec3::Y).y.clamp(0.0, 1.0);
            let much = self.much * (1.0 - 0.45 * bent);
            for (p, strain) in self.parts.iter_mut().zip(strain) {
                p.step(sk, dt, much * ((1.0 - strain) / 0.4).clamp(0.0, 1.0), g);
            }
        }
    }

    /// [`Self::step`] with how near back and neck of `one` are to the end of their range.
    pub(crate) fn rides(&mut self, dt: f32, one: &One, g: &mut Globals) {
        let strain = [&one.joints.trunk[1..], &one.joints.neck].map(|p| p.iter().map(|j| one.rules.pain(g, *j)).fold(0.0, f32::max));
        self.step(&one.build.sk, dt, strain, g);
    }
}

/// Guards a [`Give`] spring against non-finite inputs, long pauses (`dt > 0.25 s`),
/// and root teleports (`> max(12 * dt, 1.0)` metres in one step).
#[derive(Clone, Debug)]
pub struct GiveGuard {
    give: Give,
    root: Option<Vec3>,
}

impl GiveGuard {
    /// `None` for a skeleton with other names than [`crate::own::skeleton`].
    #[must_use]
    pub fn new(sk: &Skeleton) -> Option<Self> {
        Some(Self { give: Give::new(sk)?, root: None })
    }

    /// Wrap an existing [`Give`] instance with fresh teleport tracking.
    #[must_use]
    pub const fn from_give(give: Give) -> Self {
        Self { give, root: None }
    }

    /// Shared access to the underlying [`Give`] spring.
    #[inline]
    #[must_use]
    pub const fn give(&self) -> &Give {
        &self.give
    }

    /// Mutable access to the underlying [`Give`] spring (e.g. to tune [`Give::much`]).
    #[inline]
    #[must_use]
    pub fn give_mut(&mut self) -> &mut Give {
        &mut self.give
    }

    /// Last finite root position observed by the teleport guard, if any.
    #[inline]
    #[must_use]
    pub const fn root(&self) -> Option<Vec3> {
        self.root
    }

    /// Clears both the spring state and the tracked root position.
    #[inline]
    pub fn reset(&mut self) {
        self.give.reset();
        self.root = None;
    }

    fn check(&mut self, dt: f32, root: Vec3) -> bool {
        if !root.is_finite() || !dt.is_finite() {
            self.reset();
            return false;
        }
        if dt <= 0.0 {
            return false;
        }
        let max_step = (12.0 * dt).max(1.0);
        let jumped = self.root.is_some_and(|was| was.distance_squared(root) > max_step * max_step);
        self.root = Some(root);
        if dt > 0.25 || jumped {
            self.give.reset();
            return false;
        }
        true
    }

    /// Guarded [`Give::step`]: resets cleanly on non-finite `dt`/`root`, `dt > 0.25`,
    /// or a root teleport exceeding `max(12 * dt, 1.0)` metres.
    pub fn step(&mut self, sk: &Skeleton, dt: f32, root: Vec3, strain: [f32; 2], g: &mut Globals) {
        if self.check(dt, root) {
            self.give.step(sk, dt, strain, g);
        }
    }

    /// Guarded [`Give::rides`] using `one.joints.trunk[0]` as the tracked root.
    pub(crate) fn rides(&mut self, dt: f32, one: &One, g: &mut Globals) {
        let root = g.pos.get(one.joints.trunk[0]).copied().unwrap_or(Vec3::NAN);
        if self.check(dt, root) {
            self.give.rides(dt, one, g);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::own::skeleton;

    /// A straight body whose hips go where `path` says: how far, in degrees, chest and head are off
    /// upright at each moment of the last `last` seconds.
    fn goes(rate: f32, takes: f32, last: f32, path: impl Fn(f32) -> Vec3) -> Vec<[f32; 2]> {
        let sk = skeleton();
        let mut give = Give::new(&sk).unwrap();
        let still = vec![Quat::IDENTITY; sk.len()];
        let ends = ["Chest", "Head"].map(|n| sk.find(&[n]).unwrap());
        let mut out = vec![];
        for n in 0..(takes * rate) as usize {
            let t = n as f32 / rate;
            let mut g = Globals::default();
            sk.fk(path(t), &still, &mut g);
            give.step(&sk, 1.0 / rate, [0.0; 2], &mut g);
            if t >= takes - last {
                out.push(ends.map(|j| g.rot[j].to_scaled_axis().length().to_degrees()));
            }
        }
        out
    }

    fn most(all: &[[f32; 2]]) -> [f32; 2] {
        all.iter().fold([0.0f32; 2], |m, a| [m[0].max(a[0]), m[1].max(a[1])])
    }

    #[test]
    fn who_stands_or_glides_is_still() {
        assert_eq!(most(&goes(60.0, 1.0, 1.0, |_| Vec3::Y)), [0.0; 2]);
        let glides = most(&goes(60.0, 3.0, 0.5, |t| Vec3::new(0.0, 1.0, 2.0 * t)));
        assert!(glides[0] < 0.05 && glides[1] < 0.05, "{glides:?}");
    }

    #[test]
    fn back_and_neck_give_to_a_stop_and_come_to_rest() {
        // From 1.4 m/s to nothing in 0.3 s.
        let path = |t: f32| Vec3::new(0.0, 1.0, if t < 1.0 { 1.4 * t } else { 1.4 + 1.4 * (t.min(1.3) - 1.0) - 1.4 / 0.6 * (t.min(1.3) - 1.0).powi(2) });
        let stops = most(&goes(60.0, 1.6, 0.6, path));
        assert!((0.8..6.5).contains(&stops[0]) && (0.8..9.0).contains(&stops[1]), "{stops:?}");
        let after = most(&goes(60.0, 3.0, 0.3, path));
        assert!(after[0] < 0.1 && after[1] < 0.1, "{after:?}");
    }

    #[test]
    fn it_is_the_same_at_any_rate() {
        let sways = |t: f32| Vec3::new(0.03 * (5.5 * t).sin(), 1.0 + 0.012 * (11.0 * t).cos(), 1.2 * t);
        let [a, b, c] = [30.0, 60.0, 120.0].map(|r| most(&goes(r, 5.0, 2.0, sways)));
        for k in 0..2 {
            assert!((0.3..4.0).contains(&b[k]), "{b:?}");
            assert!((a[k] - b[k]).abs() < 0.35 * b[k] && (c[k] - b[k]).abs() < 0.25 * b[k], "{a:?} {b:?} {c:?}");
        }
    }

    #[test]
    fn somebody_put_elsewhere_does_not_break() {
        let jumps = most(&goes(60.0, 1.0, 0.6, |t| if t < 0.5 { Vec3::Y } else { Vec3::new(50.0, 3.0, 0.0) }));
        assert!(jumps[0] < 7.0 && jumps[1] < 14.0, "{jumps:?}");
    }

    #[test]
    fn give_guard_resets_on_nan_pause_and_teleport() {
        let sk = skeleton();
        let mut guard = GiveGuard::new(&sk).unwrap();
        let still = vec![Quat::IDENTITY; sk.len()];
        let chest = sk.find(&["Chest"]).unwrap();
        let head = sk.find(&["Head"]).unwrap();
        let dt = 1.0 / 60.0;

        // Prime spring with a brisk acceleration.
        let mut g = Globals::default();
        for n in 0..30 {
            let t = n as f32 * dt;
            let root = Vec3::new(0.0, 1.0, 2.5 * t * t);
            sk.fk(root, &still, &mut g);
            guard.step(&sk, dt, root, [0.0; 2], &mut g);
        }
        assert!(guard.root().is_some());
        assert!(g.rot[chest].to_scaled_axis().length().to_degrees() > 0.2);

        // Teleport > max(12 * dt, 1.0) resets cleanly with zero bend on the jump frame.
        let jumped = Vec3::new(25.0, 1.0, 0.0);
        sk.fk(jumped, &still, &mut g);
        guard.step(&sk, dt, jumped, [0.0; 2], &mut g);
        assert_eq!(guard.root(), Some(jumped));
        assert!(g.rot[chest].to_scaled_axis().length() < 1e-6);
        assert!(g.rot[head].to_scaled_axis().length() < 1e-6);

        // Long pause dt > 0.25 resets cleanly without NaN or spike.
        sk.fk(jumped + Vec3::Z * 0.1, &still, &mut g);
        guard.step(&sk, 0.5, jumped + Vec3::Z * 0.1, [0.0; 2], &mut g);
        assert!(g.pos.iter().all(|v| v.is_finite()));
        assert!(g.rot.iter().all(|q| q.is_finite()));
        assert!(g.rot[chest].to_scaled_axis().length() < 1e-6);

        // Non-finite dt clears root and resets spring safely.
        for bad_dt in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            sk.fk(jumped, &still, &mut g);
            guard.step(&sk, dt, jumped, [0.0; 2], &mut g);
            assert!(guard.root().is_some());
            guard.step(&sk, bad_dt, jumped, [0.0; 2], &mut g);
            assert!(guard.root().is_none(), "bad_dt {bad_dt} must clear root");
        }

        // Non-finite root clears root and resets spring safely.
        sk.fk(jumped, &still, &mut g);
        guard.step(&sk, dt, jumped, [0.0; 2], &mut g);
        assert!(guard.root().is_some());
        guard.step(&sk, dt, Vec3::new(f32::NAN, 1.0, 0.0), [0.0; 2], &mut g);
        assert!(guard.root().is_none());

        // Non-positive finite dt is a no-op preserving tracked root.
        sk.fk(jumped, &still, &mut g);
        guard.step(&sk, dt, jumped, [0.0; 2], &mut g);
        guard.step(&sk, 0.0, jumped, [0.0; 2], &mut g);
        guard.step(&sk, -0.01, jumped, [0.0; 2], &mut g);
        assert_eq!(guard.root(), Some(jumped));
    }
}
