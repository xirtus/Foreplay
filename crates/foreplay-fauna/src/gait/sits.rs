//! On its haunches: how a dog or a cat sits down, and gets up again.

use super::{Joint, Walker, ease, flat, hunt};
use crate::plan::{Leg, Plan, bone};
use bevy_math::{Quat, Vec3, vec3};
use foreplay_motion::animal::land;
use foreplay_motion::animal::sit::{Sit, Sits};

/// The angle of a knee that is folded all the way, and how far ahead of straight
/// down the bone above the toes points with the heel on the ground, in radians.
/// (Both by eye.)
const FOLDS: f32 = 0.44;
const FLAT: f32 = 1.50;

/// How one body comes to sit.
#[derive(Clone, Copy, Debug)]
pub(super) struct Seat {
    by: &'static Sits,
    /// How far the loin comes up for the rump to be on the ground, in radians.
    up: f32,
    /// How far the hind feet step ahead.
    under: f32,
    /// The top of the forelegs, and how far it goes down and ahead.
    top: Vec3,
    lets: Vec3,
}

/// Loin, pelvis and chest as they stand, tipped up by `up` and rounded, with the
/// top of the forelegs in its place.
fn tipped(plan: &Plan, by: &Sits, top: Vec3, up: f32) -> Joint {
    let b = &plan.bones;
    let loin = Quat::from_rotation_x(-up);
    let chest = loin * Quat::from_rotation_x(by.rounds[0]);
    let at = top - Vec3::Y * by.lets[0] * plan.hip - chest * (top - b[bone::CHEST].head) - loin * (b[bone::CHEST].head - b[bone::LOIN].head);
    let hips = loin * Quat::from_rotation_x(-by.rounds[1]);
    (hips, at + loin * (b[bone::PELVIS].head - b[bone::LOIN].head))
}

pub(super) fn seat(plan: &Plan) -> Option<Seat> {
    let by = crate::ways::sits(plan.name)?;
    let b = &plan.bones;
    let toes = |i: usize| b[plan.legs[i].foot].tail.z;
    let top = b[plan.legs[0].upper].head.with_x(0.0);
    // How high the lowest flesh of the pelvis is.
    let low = |up: f32| {
        let (turn, at) = tipped(plan, by, top, up);
        let y = |p: Vec3| (at + turn * (p - b[bone::PELVIS].head)).y;
        plan.flesh
            .iter()
            .filter(|f| f.bone == bone::PELVIS)
            .map(|f| (y(f.a) - f.ra).min(y(f.b) - f.rb))
            .fold(f32::MAX, f32::min)
    };
    let (mut lo, mut hi) = (0.0, 1.4);
    for _ in 0..24 {
        let mid = 0.5 * (lo + hi);
        if low(mid) > 0.0 { lo = mid } else { hi = mid }
    }
    // The knee is folded as far as it goes and points up beside the belly, over a
    // heel that is flat on the ground. That says where the hind toes come.
    let leg = plan.legs[2];
    let (turn, at) = tipped(plan, by, top, lo);
    let hip = at + turn * (b[leg.upper].head - b[bone::PELVIS].head);
    let [one, two, cannon] = [leg.upper, leg.lower, leg.cannon].map(|k| b[k].head.distance(b[k].tail));
    let far = (one * one + two * two - 2.0 * one * two * FOLDS.cos()).sqrt();
    let deep = hip.y - b[leg.foot].head.y - cannon * FLAT.cos();
    let toe = hip.z + (far * far - deep * deep).max(0.0).sqrt() + cannon * FLAT.sin() + b[leg.foot].tail.z - b[leg.foot].head.z;
    // A short body leans back on its forelegs, to leave them their place.
    let ahead = (by.lets[1] * plan.hip).min(toes(0) - by.toes * plan.hip - toe);
    Some(Seat { by, up: lo, under: toe + ahead - toes(2), top, lets: vec3(0.0, -by.lets[0] * plan.hip, ahead) })
}

impl Walker {
    /// Let it sit down on its haunches, or get up again. Only dogs and cats do:
    /// false for all others. As with [`Walker::rest`] it stands still until it is up.
    pub fn sit(&mut self, sits: bool) -> bool {
        self.sits = sits && self.seat.is_some();
        self.sits == sits
    }

    /// 0 on its feet, 1 on its haunches.
    pub fn sitting(&self) -> f32 {
        self.sit.part
    }

    pub(super) fn seats(&mut self, dt: f32, hurry: f32) {
        let Some(seat) = self.seat else { return };
        self.wash.step(dt, self.washes && self.sits && self.sit.part > 0.9, (0.25 / self.plan.hip).sqrt());
        // Its paw is on the ground again before it gets up.
        let sits = (self.sits || self.wash.up.part > 0.05) && !self.rests && self.down() == 0.0 && self.speed < 0.05 * self.plan.hip;
        if !sits && self.sit.part == 0.0 && self.comes == 0.0 {
            return;
        }
        let was = self.sit.part;
        // It goes all the way down only over feet that have come up under it.
        let home = flat(self.yaw, 0.0, seat.under);
        let far = [2, 3].map(|i| {
            let home = home + flat(self.yaw, self.plan.bones[self.plan.legs[i].foot].tail.x, self.plan.bones[self.plan.legs[i].foot].tail.z);
            let toe = self.feet[i].toe - self.at;
            (toe.x - home.x).hypot(toe.z - home.y) / seat.under
        });
        let to = if sits { (1.0 - far[0].max(far[1])).clamp(0.0, 1.0) } else { 0.0 };
        self.sit.step(dt, seat.by, if to > 0.9 { 1.0 } else { to }, self.plan.hip, hurry);
        // It may change its mind with a foot in the air.
        let part = self.sit.part;
        let comes = if sits { (0.45 + 1.3 * part).min(1.0) } else { part };
        let most = 0.7 * (0.62 / self.plan.hip).sqrt() * dt;
        self.comes += (comes - self.comes).clamp(-most, most);
        if !sits {
            // Up it comes over its hind feet, and its forefeet follow.
            let p = flat(self.yaw, 0.0, (was - self.sit.part) * seat.under);
            self.at += vec3(p.x, 0.0, p.y);
        }
    }

    /// Put it down on its haunches, where it has been sitting for a while.
    pub fn seated(&mut self) {
        let Some(seat) = self.seat.filter(|_| self.sit(true)) else { return };
        (self.sit, self.comes) = (Sit::settled(), 1.0);
        for i in [2, 3] {
            let home = self.plan.bones[self.plan.legs[i].foot].tail;
            let p = flat(self.yaw, home.x, home.z + seat.under);
            let toe = self.at + vec3(p.x, 0.0, p.y);
            let f = &mut self.feet[i];
            (f.toe, f.from, f.air, f.seen) = (toe, toe, None, (toe, Vec3::ZERO));
        }
    }

    /// How far ahead of where they stand the hind feet belong now: they come up under
    /// it in two steps each, and the rump goes down with them.
    pub(super) fn steps_up(&self) -> f32 {
        self.seat.map_or(0.0, |s| s.under * self.comes)
    }

    /// How far its chest points up for that.
    pub(super) fn sits_up(&self) -> f32 {
        self.seat.map_or(0.0, |s| (s.up - s.by.rounds[0]) * self.sit.part)
    }

    /// The trunk goes down behind and stays where it is in front.
    pub(super) fn sat(&self, pose: &mut [Joint]) {
        let (Some(seat), true) = (self.seat, self.sit.part > 0.0) else { return };
        let (b, part) = (&self.plan.bones, self.sit.part);
        let top = |p: Joint| p.1 + p.0 * (seat.top - b[bone::CHEST].head);
        let stays = top(pose[bone::CHEST]);
        let [loin, hips, chest] = [bone::LOIN, bone::PELVIS, bone::CHEST].map(|k| pose[k].0);
        let tip = loin * Quat::from_rotation_x(-seat.up * part);
        pose[bone::LOIN].0 = tip;
        for (k, was, round) in [(bone::PELVIS, hips, -seat.by.rounds[1]), (bone::CHEST, chest, seat.by.rounds[0])] {
            pose[k] = (
                tip * Quat::from_rotation_x(round * part) * loin.inverse() * was,
                pose[bone::LOIN].1 + tip * (b[k].head - b[bone::LOIN].head),
            );
        }
        let off = stays + Quat::from_rotation_y(self.yaw) * seat.lets * part - top(pose[bone::CHEST]);
        for k in [bone::LOIN, bone::PELVIS, bone::CHEST] {
            pose[k].1 += off;
        }
    }

    /// The hind leg under it: the heel comes down flat, and the knee folds up beside
    /// the belly.
    pub(super) fn haunch(&self, pose: &mut [Joint], leg: Leg) {
        let b = &self.plan.bones;
        let part = ease(self.sit.part);
        let [upper, lower, cannon] = [leg.upper, leg.lower, leg.cannon].map(|k| b[k].tail - b[k].head);
        let body = Quat::from_rotation_y(self.yaw) * Quat::from_rotation_x(self.pitch);
        let (ahead, side) = (body * Vec3::Z, body * Vec3::X);
        let out = side * b[leg.upper].head.x.signum();
        let (hip, toe) = (pose[leg.upper].1, pose[leg.foot].1);
        // How far ahead of straight down the last bone points.
        let way = pose[leg.cannon].0 * cannon;
        let lean = way.dot(ahead).atan2(-way.dot(body * Vec3::Y));
        let heel = Quat::from_axis_angle(side, (lean - FLAT) * part) * pose[leg.cannon].0;
        let hock = toe - heel * cannon;
        let (one, two) = (upper.length(), lower.length());
        let line = hock - hip;
        let far = line.length().clamp((one - two).abs() * 1.02, (one + two) * 0.999);
        let line = line.normalize_or(Vec3::NEG_Y);
        let was = (pose[leg.lower].1 - hip).reject_from_normalized(line).normalize_or(ahead);
        let to = (ahead + body * Vec3::Y * 0.8 + out * 0.45).reject_from_normalized(line).normalize_or(ahead);
        let knee = was.lerp(to, part).reject_from_normalized(line).normalize_or(ahead);
        let along = (one * one + far * far - two * two) / (2.0 * far);
        let knee = hip + line * along + knee * (one * one - along * along).max(0.0).sqrt();
        let hock = hip + line * far;
        for (k, bone, from, to) in [(leg.upper, upper, hip, knee), (leg.lower, lower, knee, hock)] {
            let turn = pose[k].0;
            pose[k] = (Quat::from_rotation_arc((turn * bone).normalize(), (to - from).normalize()) * turn, from);
        }
        pose[leg.cannon] = (heel, hock);
        pose[leg.foot].1 = hock + heel * cannon;
    }

    /// Let it wash its face while it sits. Only cats do: false for all others.
    pub fn washes(&mut self, washes: bool) -> bool {
        self.washes = washes && self.seat.is_some() && self.way == Some(land::CAT);
        self.washes == washes
    }

    /// The head as it washes: down to the paw, and then turned into it.
    pub(super) fn bows(&self, to: [f32; 4]) -> [f32; 4] {
        let part = ease(self.wash.up.part);
        if part == 0.0 {
            return to;
        }
        let w = self.wash.now();
        let nod = 0.07 * w.nods + 0.22 * w.face * w.along;
        let by = [0.30, 0.25, 0.45 + nod, 0.30 + 0.25 * w.face];
        std::array::from_fn(|i| to[i] * if i == 3 { 1.0 - part } else { 1.0 } + by[i] * part)
    }

    /// The left forepaw at its face.
    pub(super) fn wipes(&self, pose: &mut [Joint]) {
        let (b, h, w) = (&self.plan.bones, self.plan.hip, self.wash.now());
        let part = self.wash.up.part;
        let leg = self.plan.legs[0];
        let [upper, lower, cannon, foot] = [leg.upper, leg.lower, leg.cannon, leg.foot].map(|k| b[k].tail - b[k].head);
        let head = pose[bone::HEAD];
        let on = |p: Vec3| head.1 + head.0 * (p - b[bone::HEAD].head);
        let side = b[leg.upper].head.x.signum();
        let ear = b[if b[bone::EAR_L].head.x.signum() == side { bone::EAR_L } else { bone::EAR_R }];
        let eye = if self.plan.eyes[0].x.signum() == side { self.plan.eyes[0] } else { self.plan.eyes[1] };
        let mouth = self.plan.mouth;
        let out = |p: Vec3, x: f32, y: f32, z: f32| p + vec3(x * side, y, z) * h;
        // Where the wrist and the tips of the toes are, on the head.
        let wet = [out(mouth, 0.10, -0.16, 0.10), out(mouth, 0.0, 0.0, 0.05)];
        let way = [
            [out(ear.head, 0.17, -0.02, 0.02), out(ear.head, 0.03, 0.12, 0.03)],
            [out(eye, 0.17, -0.02, 0.05), out(eye, 0.02, 0.06, 0.06)],
            [out(mouth, 0.14, -0.10, 0.08), out(mouth, 0.0, 0.05, 0.07)],
        ];
        // In one bow through all three.
        let s = w.along;
        let bow = |k: usize| {
            let [ear, eye, nose] = [way[0][k], way[1][k], way[2][k]];
            ear * (1.0 - s) * (1.0 - 2.0 * s) + eye * 4.0 * s * (1.0 - s) + nose * s * (2.0 * s - 1.0)
        };
        let off = vec3(0.10 * side, 0.0, 0.10) * h * w.off;
        let [wrist, tip] = [0, 1].map(|k| on(wet[k].lerp(bow(k) + off, w.face)));
        // Up from the ground, a little ahead of the chest.
        let up = ease(part);
        let face = Quat::from_rotation_y(self.yaw);
        let arc = face * vec3(0.0, 0.0, 0.20) * h * (std::f32::consts::PI * up).sin();
        let stood = [pose[leg.cannon].1, pose[leg.foot].1 + pose[leg.foot].0 * foot];
        let (wrist, tip) = (stood[0].lerp(wrist, up) + arc, stood[1].lerp(tip, up) + arc);
        let top = pose[leg.upper].1;
        // It goes by before the shoulder, never through it.
        let fore = face * Vec3::Z;
        let (least, soft) = (0.30 * h * ease((3.0 * up).min(1.0)), 0.04 * h);
        let push = soft * ((least - (wrist - top).dot(fore)) / soft).min(30.0).exp().ln_1p() * (3.0 * up).min(1.0);
        let (wrist, tip) = (wrist + fore * push, tip + fore * push * 0.5);
        let line = wrist - top;
        let (one, two) = (upper.length(), lower.length());
        let far = line.length().clamp((one - two).abs() * 1.02, (one + two) * 0.995);
        let line = line.normalize_or(Vec3::NEG_Y);
        // The elbow is behind a leg that hangs, below one that reaches ahead, before one
        // that reaches up.
        let across = face * Vec3::X;
        let elbow = across.cross(line).normalize_or(Vec3::NEG_Y) + across * side * 0.25;
        let elbow = elbow.reject_from_normalized(line).normalize_or(Vec3::NEG_Y);
        let along = (one * one + far * far - two * two) / (2.0 * far);
        let elbow = top + line * along + elbow * (one * one - along * along).max(0.0).sqrt();
        let wrist = top + line * far;
        let paw = (tip - wrist).normalize_or(line);
        // Its toes bend on over the face.
        let mut at = top;
        for (k, bone, to) in [(leg.upper, upper, elbow - top), (leg.lower, lower, wrist - elbow), (leg.cannon, cannon, paw), (leg.foot, foot, paw)] {
            let turn = pose[k].0;
            let new = Quat::from_rotation_arc((turn * bone).normalize(), to.normalize()) * turn;
            pose[k] = (turn.slerp(new, ease((3.0 * part).min(1.0))), at);
            at += pose[k].0 * bone;
        }
    }

    /// How far it is into a howl, 0 while it breathes in.
    pub(super) fn howling(&self) -> f32 {
        // Wolves of the Mackenzie valley howl for 4.14 s on average (Hennelly and others
        // 2017, Current Zoology 63, PMC5804178). The breath in between is a guess.
        let t = self.howl % (4.14 + 1.3);
        ease((t / 0.45).min(1.0)) * ease(((4.14 - t) / 0.5).clamp(0.0, 1.0))
    }

    pub(super) fn howls(&mut self, dt: f32, howls: bool) {
        self.howl = if howls { self.howl + dt } else { 0.0 };
        if self.stretching() {
            // It yawns as it bows.
            self.gape[2] = self.gape[2].max(0.75 * self.bows_down());
        }
        if howls {
            // (By eye, from a photo of a howling wolf: iNaturalist observation 17408589.)
            self.gape[2] = self.gape[2].max(0.42 * self.howling()).max(1e-3);
        }
    }

    /// The tail lies on the ground, and a long one comes round beside the feet.
    pub(super) fn tucks(&self, pose: &mut [Joint], id: usize) {
        let (h, b) = (self.plan.hip, &self.plan.bones);
        let part = ease(self.sit.part);
        let side = if self.plan.seed % 2 == 0 { 1.0 } else { -1.0 };
        let round = if id == bone::TAIL { 0.0 } else { 0.24 * part * side };
        let (turn, at) = pose[id];
        let bone = b[id].tail - b[id].head;
        let body = Quat::from_rotation_y(self.yaw);
        let turn = if id == bone::TAIL {
            // As it hangs when it stands, and there before the rump comes down on it.
            let tips = self.seat.map_or(0.0, |s| s.up + s.by.rounds[1]) * self.sit.part;
            let turn = Quat::from_axis_angle(body * Vec3::X, tips) * turn;
            let part = ease((2.5 * self.sit.part).min(1.0));
            // Off to one side behind it, not under it.
            let to = body * vec3(0.55 * side, -0.25, -1.0).normalize();
            Quat::IDENTITY.slerp(Quat::from_rotation_arc((turn * bone).normalize(), to), part) * turn
        } else {
            // Down to the ground, bone by bone, and along it.
            let to = (turn * bone).normalize();
            let down = vec3(to.x, to.y.min(-0.35), to.z).normalize();
            Quat::from_rotation_y(round) * Quat::IDENTITY.slerp(Quat::from_rotation_arc(to, down), part) * turn
        };
        let thick = if self.plan.tail_bones().is_empty() { 0.10 } else { 0.045 };
        let low = self.at.y - self.pitch.tan() * (at + turn * bone - self.at).dot(body * Vec3::Z) + thick * h;
        pose[id].0 = hunt::lifted(turn, bone, low - at.y, self.yaw, 0.0);
    }
}
