//! How a bird of the sea lives: it soars, skims the swell, falls on fish or
//! dives after them, sits on the water or ashore, walks and pecks.
//!
//! A [`Life`] does as it is told by its [`Wish`]; a [`Perch`] is the one that
//! stands or floats, for a game that wants no more than that. Heights of
//! ground and water come from the game, in metres.

use crate::coat::smooth;
use crate::habits::{Habit, Hold, raked};
use crate::seabird::{Hunt, Kind, mid};
use crate::shape::luck;
use crate::webfoot::FLAT;
use crate::wing::Flight;
use crate::wink::Wink;
use crate::{Effort, Pose};
use bevy_math::{FloatExt, Quat, Vec2, Vec3, vec2, vec3};
use std::f32::consts::{PI, TAU};
use std::sync::Arc;

/// How much of the time a foot is on the ground.
const DUTY: f32 = 0.62;

pub(crate) fn soft(rate: f32, dt: f32) -> f32 {
    1.0 - (-rate * dt).exp()
}

pub(crate) fn turned(from: f32, to: f32) -> f32 {
    (to - from + PI).rem_euclid(TAU) - PI
}

pub(crate) fn ahead(yaw: f32) -> Vec3 {
    vec3(yaw.sin(), 0.0, yaw.cos())
}

/// Thigh and shank of a leg, at rest `[hip, hock, sole]`, that reaches from
/// one place to the other. The hip gives where the leg is too short, and the
/// hock points to `back`, which counts as `body` lies.
pub(crate) fn leg(
    [hip, hock, sole]: [Vec3; 3],
    mut hip_at: Vec3,
    sole_at: Vec3,
    (body, back): (Quat, Vec3),
) -> [(Quat, Vec3); 2] {
    let (a, b) = (hip.distance(hock), hock.distance(sole));
    let (least, most) = (1.03 * (a - b).abs(), 0.995 * (a + b));
    let to = sole_at - hip_at;
    let far = to.length().max(1e-3);
    hip_at += to * (1.0 - far.clamp(least, most) / far);
    let to = sole_at - hip_at;
    let far = to.length();
    let along = (a * a - b * b + far * far) / (2.0 * far);
    let off = (a * a - along * along).max(0.0).sqrt();
    let way = to / far;
    let back = body * back;
    let bends = (back - way * way.dot(back)).normalize_or(back);
    let hock_at = hip_at + way * along + bends * off;
    let turn = |rest: Vec3, now: Vec3| body * swung(rest, body.inverse() * now);
    let thigh = turn(hock - hip, hock_at - hip_at);
    let shank = turn(sole - hock, sole_at - hock_at);
    [(thigh, hip_at), (shank, hock_at)]
}

/// One with its wings shut: it stands, walks, pecks, floats and paddles, and
/// swims under water. Wears [`Kind::standing`].
#[derive(Clone, Debug)]
pub struct Perch {
    pub kind: &'static Kind,
    /// The ground between its feet, or the water it sits on; under water the
    /// middle of its trunk.
    pub at: Vec3,
    pub yaw: f32,
    /// Metres a second, and what it would like.
    pub speed: f32,
    pub pace: f32,
    /// Where it wants to go.
    pub goal: Option<Vec3>,
    /// What it eyes, or nothing.
    pub mark: Option<Vec3>,
    /// How far down its bill is: 1 picks from the ground.
    pub peck: f32,
    /// Where in a double step it is, 0..1.
    pub phase: f32,
    /// Its head: round to its left, and down.
    pub look: Vec2,
    /// 0 on its feet, 1 on the water.
    pub float: f32,
    /// 1 when it swims under water, and how far its nose points up there.
    pub under: f32,
    pub nose: f32,
    /// How the water tilts it: nose down, and to its right.
    /// How hard its feet work in the water, which they take up softly.
    rows: f32,
    /// Radians a second it turns, and where its bill is going up or down
    /// under water.
    veer: f32,
    dips: f32,
    /// Under water or not, and where it looks, a moment before it has got
    /// there.
    sinks: f32,
    looks: Vec2,
    tilt: Vec2,
    want: Vec2,
    until: f32,
    picks: f32,
    time: f32,
    turns: u32,
    template: LifeTemplate,
    /// What it does on the spot, for how long already, and how it holds itself.
    habit: Option<(Habit, f32)>,
    /// Whether it does that with its left side; [`Perch::act`] picks one.
    pub left: bool,
    /// Its wings as they beat in the air, for those that open them on land.
    arms: Option<Box<Flight>>,
    pub(crate) hold: Hold,
    pub eyes: Wink,
    eyes_seed: f32,
}

/// Measurements shared by a flock of the same kind. Each bird still has
/// its own flight, footfalls, eyes, wind response and clock.
#[derive(Clone, Debug)]
pub struct LifeTemplate {
    kind: &'static Kind,
    rest: Arc<[Vec3]>,
    wings: Arc<[Vec3]>,
    gaze: Vec3,
    /// The tip of the bill at rest.
    bill: Vec3,
    /// How far it turns to lie level, and how high its hips are then over the
    /// water.
    level: f32,
    rise: f32,
}

/// Where one foot is in its stroke through the water.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Stroke {
    /// The leg: 0 straight down, a quarter turn straight back; and how long it
    /// is held, 1 stretched.
    pub(crate) swing: f32,
    pub(crate) reach: f32,
    /// How far its toes point down, and on back and up.
    pub(crate) pitch: f32,
    /// 1 with the web spread, 0 folded.
    pub(crate) spread: f32,
}

impl Stroke {
    pub(crate) fn new([swing, reach, pitch, spread]: [f32; 4]) -> Self {
        Self {
            swing,
            reach,
            pitch,
            spread,
        }
    }

    pub(crate) fn lerp(self, to: Self, t: f32) -> Self {
        Self {
            swing: self.swing.lerp(to.swing, t),
            reach: self.reach.lerp(to.reach, t),
            pitch: self.pitch.lerp(to.pitch, t),
            spread: self.spread.lerp(to.spread, t),
        }
    }

    /// Through those places in turn, each at its time, round and round.
    pub(crate) fn through(keys: &[(f32, [f32; 4])], t: f32) -> Self {
        let n = keys.len();
        let k = (0..n).rev().find(|&k| keys[k].0 <= t).unwrap_or(0);
        let (from, to) = (keys[k], keys[(k + 1) % n]);
        let end = if k + 1 == n { 1.0 + to.0 } else { to.0 };
        let s = smooth(0.0, 1.0, (t - from.0) / (end - from.0));
        Self::new(from.1).lerp(Self::new(to.1), s)
    }

    /// Afloat: back with an open foot under the belly, ahead with a shut one.
    fn paddling(t: f32, go: f32) -> Self {
        let still = Self::new([0.25, 0.74, 0.85, 0.55]);
        let row = Self::through(
            &[
                (0.0, [-0.35, 0.74, 0.55, 0.55]),
                (0.10, [-0.25, 0.80, 0.85, 1.0]),
                (0.48, [0.95, 0.90, 1.75, 1.0]),
                (0.62, [0.95, 0.80, 2.15, 0.10]),
                (0.88, [-0.30, 0.66, 1.25, 0.10]),
            ],
            t,
        );
        still.lerp(row, go)
    }

    /// Under water as cormorants do it: a shove from below the tail straight
    /// back, then half the time with the feet trailing, then up again shut.
    fn diving(t: f32) -> Self {
        Self::through(
            &[
                (0.0, [0.55, 0.84, 1.20, 0.90]),
                (0.06, [0.62, 0.90, 1.35, 1.0]),
                (0.27, [1.42, 0.97, 2.05, 1.0]),
                (0.42, [1.52, 0.97, 2.85, 0.25]),
                (0.74, [1.52, 0.97, 2.90, 0.12]),
                (0.86, [0.60, 0.80, 1.75, 0.10]),
            ],
            t,
        )
    }
}

impl LifeTemplate {
    #[must_use]
    pub fn new(kind: &'static Kind) -> Self {
        let body = kind.trunk(false);
        let [neck, rump, _] = kind.stand.marks;
        let (a, b) = (mid(&body, neck), mid(&body, rump));
        let level = (a.y - b.y).atan2(a.z - b.z);
        let eye = kind.eye(&body, false);
        let rest = kind.standing_joints(&body, eye);
        let turn = Quat::from_rotation_x(level);
        let (mut low, mut high) = (f32::MAX, f32::MIN);
        for i in 0..=24 {
            let a = neck + (rump - neck) * i as f32 / 24.0;
            low = low.min((turn * (body.at(a, PI) - rest[0])).y);
            high = high.max((turn * (body.at(a, 0.0) - rest[0])).y);
        }
        let rest: Arc<[Vec3]> = rest.into();
        // For a swimming bird the flippers are already in its standing rig.
        let wings = if kind.flipper.is_some() { rest.clone() } else { kind.bones().into() };
        Self {
            kind,
            rest,
            wings,
            gaze: eye.1,
            bill: kind.tip(false),
            level,
            rise: -low - kind.draft * (high - low),
        }
    }

    fn flight(&self, at: Vec3, yaw: f32, time: f32) -> Flight {
        Flight::new(self.kind.manner, &self.wings, at, yaw, time)
    }

    /// A new standing or floating bird at the given time.
    #[must_use]
    pub fn perch(&self, at: Vec3, yaw: f32, time: f32) -> Perch {
        let kind = self.kind;
        Perch {
            kind,
            at,
            yaw,
            speed: 0.0,
            pace: 1.5 * (kind.legs.hip.y - kind.legs.foot.y) * 0.001 * 1.8,
            goal: None,
            mark: None,
            peck: 0.0,
            phase: 0.0,
            look: Vec2::ZERO,
            float: 0.0,
            under: 0.0,
            rows: 0.0,
            veer: 0.0,
            dips: 0.0,
            sinks: 0.0,
            looks: Vec2::ZERO,
            nose: 0.0,
            tilt: Vec2::ZERO,
            want: Vec2::ZERO,
            until: time,
            picks: 0.0,
            time,
            turns: 0,
            template: self.clone(),
            habit: None,
            left: true,
            arms: kind.flipper.is_none().then(|| Box::new(self.flight(Vec3::ZERO, 0.0, 0.0))),
            hold: Hold::default(),
            eyes: Wink::default(),
            eyes_seed: luck(at.x * 3.1 + yaw, at.z * 5.7),
        }
    }
}

impl Perch {
    #[must_use]
    pub fn new(kind: &'static Kind, at: Vec3, yaw: f32, time: f32) -> Self {
        LifeTemplate::new(kind).perch(at, yaw, time)
    }

    /// Has it pick `times` things up from the ground or the water before it.
    pub fn pick(&mut self, times: u32) {
        self.picks = times as f32;
    }

    /// Has it do that, or stop with nothing.
    pub fn act(&mut self, habit: Option<Habit>) {
        self.habit = habit.map(|h| (h, 0.0));
        self.turns += 1;
        self.left = self.turns % 2 == 0;
    }

    /// What it is doing on the spot.
    #[must_use]
    pub fn doing(&self) -> Option<Habit> {
        self.habit.map(|h| h.0)
    }

    /// Keeps a chick near its mother: it runs after her when she is off, to a
    /// place of its own round her, and else minds its own business.
    pub fn follow(&mut self, mother: &Self) {
        let own = |k: f32| luck(self.template.rest.len() as f32 + 7.3 * self.eyes_seed, k);
        let round = mother.yaw + PI + (own(2.0) - 0.5) * 3.6;
        let near = 0.0011 * mother.leg() * (0.75 + 0.5 * own(3.0));
        // Out of the way of her wings.
        let wings = matches!(mother.doing(), Some(Habit::Stretch | Habit::Flap | Habit::Bathe));
        let near = if wings { 1.9 * near } else { near };
        let crowded = wings && (self.at - mother.at).with_y(0.0).length() < 0.8 * near;
        let place = mother.at + ahead(round) * near;
        let far = (place - self.at).with_y(0.0).length();
        if crowded {
            self.picks = 0.0;
        }
        if far > 1.2 * near || crowded {
            self.habit = None;
            self.goal = Some(place);
        }
        // It runs when it has fallen behind.
        let walk = 1.5 * (self.kind.legs.hip.y - self.kind.legs.foot.y) * 0.001 * 1.8;
        self.pace = walk * (1.0 + 1.9 * smooth(1.2 * near, 3.0 * near, far));
    }

    /// Whether its bill is busy.
    #[must_use]
    pub fn picking(&self) -> bool {
        self.picks > 0.0 || self.peck > 0.02
    }

    /// Hip to sole, in millimetres.
    fn leg(&self) -> f32 {
        self.template.rest[4].distance(self.template.rest[5]) + self.template.rest[5].distance(self.template.rest[6])
    }

    /// Metres it gets ahead with two steps.
    fn stride(&self) -> f32 {
        0.0018 * (self.template.rest[4].y - self.template.rest[6].y)
    }

    /// On by `dt` seconds. `ground` and `sea` are how high those are at a
    /// place; where there is no water, `sea` is below the ground. It wades
    /// until the water carries it.
    pub fn step(&mut self, dt: f32, ground: impl Fn(Vec3) -> f32, sea: impl Fn(Vec3) -> f32) {
        self.time += dt;
        self.sinks *= 1.0 - soft(9.0, dt);
        self.under += (self.sinks - self.under) * soft(9.0, dt);
        self.dips *= 1.0 - soft(9.0, dt);
        self.nose += (self.dips - self.nose) * soft(9.0, dt);
        let (land, water) = (ground(self.at), sea(self.at));
        let deep = 0.45 * self.leg() * 0.001;
        let swims = self.kind.draft > 0.0 && water - land > deep;
        self.float += (f32::from(swims) - self.float) * soft(5.0, dt);
        let mut pace = 0.0;
        let mut hold = Hold::default();
        if let Some((habit, t)) = &mut self.habit {
            *t += dt;
            hold = habit.holds(*t, self.left);
            pace = hold.pace * self.pace;
            if *t > habit.lasts() {
                self.habit = None;
            }
        }
        self.hold.follow(&hold, soft(14.0, dt));
        if let Some(arms) = &mut self.arms {
            // An estimate: five beats a second.
            arms.phase = (arms.phase + 5.0 * dt).fract();
        }
        self.eyes.drowsy = self.eyes.drowsy.max(self.hold.doze) * f32::from(self.hold.doze > 0.02);
        if let Some(goal) = self.goal.filter(|_| self.habit.is_none() && self.hold.sit < 0.1) {
            let to = (goal - self.at).with_y(0.0);
            if to.length() < 0.05 {
                self.goal = None;
            } else {
                let turn = turned(self.yaw, to.x.atan2(to.z));
                let quick = 3.0 - 1.4 * self.float;
                let quick = (8.0 * turn).clamp(-quick, quick);
                self.veer += (quick - self.veer) * soft(12.0, dt);
                self.yaw += self.veer * dt;
                pace = self.pace * smooth(1.6, 0.4, turn.abs()).max(0.12);
                // It does not walk with its bill on the ground.
                pace *= smooth(0.3, 0.0, self.peck);
            }
        }
        self.speed += (pace - self.speed) * soft(7.0 - 5.0 * self.float, dt);
        if self.speed.abs() > 0.01 {
            // Afloat the water slips through its toes: no foot rows faster
            // than it can.
            let steps = self.speed / self.stride();
            let rate = steps + (steps.min(1.8) - steps) * self.float;
            self.phase = (self.phase + rate * dt).rem_euclid(1.0);
        }
        self.rows += (smooth(0.0, 0.12, self.speed) - self.rows) * soft(4.0, dt);
        self.at += ahead(self.yaw) * self.speed * dt;
        let (land, water) = (ground(self.at), sea(self.at));
        self.at.y = if self.float > 0.001 {
            land + (water - land) * self.float
        } else {
            land
        };
        self.ride(dt, &sea);
        // A quick stab, a moment on the ground, and up again.
        if self.picks > 0.0 && self.speed < 0.08 {
            self.picks = (self.picks - dt * 1.15).max(0.0);
            let t = 1.0 - self.picks.fract();
            let t = if self.picks == 0.0 { 1.0 } else { t };
            self.peck = smooth(0.05, 0.30, t) * smooth(0.98, 0.62, t);
        } else {
            self.peck = (self.peck * (-8.0 * dt).exp()).max(hold.dip);
        }
        self.watch(dt);
    }

    /// Lies on the slope of the water, and lags behind it a little.
    fn ride(&mut self, dt: f32, sea: &impl Fn(Vec3) -> f32) {
        let mut want = Vec2::ZERO;
        if self.float > 0.01 {
            let half = 0.35 * (self.kind.stand.marks[1] * 0.001);
            let (on, left) = (ahead(self.yaw) * half, ahead(self.yaw + PI * 0.5) * half);
            let slope = |d: Vec3| {
                let s = (sea(self.at + d) - sea(self.at - d)) / (2.0 * half);
                if s.is_finite() { s.atan() } else { 0.0 }
            };
            want = vec2(-slope(on), slope(left)) * self.float;
        }
        self.tilt += (want.clamp_length_max(0.9) - self.tilt) * soft(6.0, dt);
    }

    fn watch(&mut self, dt: f32) {
        let own = |k: f32| luck(self.turns as f32 * 0.071 + self.yaw, k);
        if let Some(mark) = self.mark {
            let eye = (self.template.rest[1].y - self.template.rest[6].y) * 0.001;
            let to = Quat::from_rotation_y(-self.yaw) * (mark - self.at - Vec3::Y * eye);
            // Eyes on its sides: it looks with one of them, not with both.
            let round = to.x.atan2(to.z);
            let aside = if round > 0.0 { -0.9 } else { 0.9 };
            self.want = vec2(
                (round + aside).clamp(-1.6, 1.6),
                (-to.y).atan2(to.with_y(0.0).length()).clamp(-0.7, 0.7),
            );
        } else if self.time > self.until {
            self.want = vec2((own(1.0) - 0.5) * 2.2, 0.30 * own(3.0) - 0.10);
            self.until = self.time + 0.8 + 2.6 * own(5.0);
            self.turns += 1;
        }
        let calm = 1.0 - 0.6 * smooth(0.05, 0.3, self.speed);
        self.looks += (self.want * calm - self.looks) * soft(24.0, dt);
        let turned = (self.looks - self.look) * soft(24.0, dt);
        self.look += turned;
        let fast = turned.length() / dt.max(1e-4);
        self.eyes.step(dt, self.peck, fast, self.yaw);
    }

    /// On by `dt` seconds under water, towards a place there, at so many
    /// metres a second. Its feet kick together.
    pub fn swim(&mut self, dt: f32, to: Vec3, speed: f32) {
        self.time += dt;
        self.float = 1.0;
        self.peck = 0.0;
        self.sinks += (1.0 - self.sinks) * soft(9.0, dt);
        self.under += (self.sinks - self.under) * soft(9.0, dt);
        let off = to - self.at;
        let flat = off.with_y(0.0).length();
        if flat > 0.05 {
            // No spinning over a place right below or above it.
            let turn = turned(self.yaw, off.x.atan2(off.z));
            let quick = (3.0 * turn * smooth(0.05, 0.6, flat)).clamp(-3.5, 3.5);
            self.veer += (quick - self.veer) * soft(9.0, dt);
            self.yaw += self.veer * dt;
        }
        let nose = off.y.atan2(flat.max(0.05)).clamp(-1.35, 1.35);
        self.dips += (nose - self.dips) * soft(9.0, dt);
        self.nose += (self.dips - self.nose) * soft(6.0, dt);
        self.phase = (self.phase + 1.5 * dt).fract();
        // Every kick shoves it on.
        let kick = 0.65 + 0.8 * smooth(0.03, 0.25, self.phase) * smooth(0.95, 0.30, self.phase);
        self.speed += (speed * kick - self.speed) * soft(5.0, dt);
        let way = ahead(self.yaw) * self.nose.cos() + Vec3::Y * self.nose.sin();
        self.rows += (1.0 - self.rows) * soft(4.0, dt);
        self.at += way * self.speed * dt;
        self.tilt *= 1.0 - soft(6.0, dt);
        self.looks *= 1.0 - soft(16.0, dt);
        self.look += (self.looks - self.look) * soft(16.0, dt);
    }

    /// Turns of trunk, nape and skull, and where nape, skull and tail are, with
    /// its bill so far down. In the bird's own frame.
    fn spine(&self, down: f32) -> [(Quat, Vec3); 4] {
        let rest = &self.template.rest;
        let (float, dry) = (self.float, 1.0 - self.float);
        let hold = &self.hold;
        // A chick sits as upright as it stands.
        let squats = hold.sit * if self.kind.downy() { 0.45 } else { 1.0 };
        let go = smooth(0.03, 0.25, self.speed.abs()) * dry;
        let beat = self.phase * TAU;
        let size = self.leg() / 130.0;
        // Low on its legs when it walks, and rolling from foot to foot.
        let sink = (-7.0 * go - 1.2 * go * (2.0 * beat).cos() - 10.0 * down * dry) * size;
        let stood = rest[0] + vec3(-3.0 * go * beat.sin() * size, sink, 0.0);
        let bob = 1.5 * (self.time * 2.1).sin();
        let lain = rest[0].with_y(rest[6].y + (self.template.rise + bob) * (1.0 - self.under));
        let sits = rest[0].with_y(rest[6].y + self.template.rise + 0.4 * bob);
        let hip = stood.lerp(lain, float).lerp(sits, hold.sit * dry);
        // One with a long neck bends that, not its back.
        let [lean, bend] = if self.kind.stand.marks[0] > 240.0 && self.leg() > 350.0 { [0.79, 1.52] } else { [0.95, 0.45] };
        let breath = 0.008 * (self.time * 3.4).sin();
        let nose = Quat::from_rotation_x(-self.nose * self.under);
        let wave = Quat::from_rotation_x(self.tilt.x) * Quat::from_rotation_z(self.tilt.y);
        let trunk = nose
            * wave
            * Quat::from_rotation_x(
                lean * down * (1.0 - 0.6 * float) + 0.05 * go + breath + self.template.level * float.max(squats)
                    + hold.stoop,
            )
            * Quat::from_rotation_z(0.09 * go * beat.sin() + hold.lean);
        let nod = 0.10 * go * (2.0 * beat + 0.8).sin();
        let nape = trunk
            * Quat::from_rotation_y(0.3 * self.look.x * (1.0 - down).max(0.0) + hold.round)
            * Quat::from_rotation_x(
                bend * down * (1.0 + float) + nod
                    - 0.85 * self.template.level * float.max(squats) * (1.0 - 0.8 * self.under)
                    + hold.neck,
            );
        // Busy, it does not look about.
        let free = (1.0 - down).max(0.0) * smooth(0.5, 0.1, hold.turn.abs() + hold.tilt.abs());
        let level = nose
            * Quat::from_rotation_y(self.look.x * free + hold.turn)
            * Quat::from_rotation_x(self.look.y * free + 1.05 * down + hold.tilt);
        let nape_at = hip + trunk * (rest[3] - rest[0]);
        let skull_at = nape_at + nape * (rest[1] - rest[3]);
        let tail = trunk * Quat::from_rotation_x(0.06 * go * (2.0 * beat).sin() - 0.25 * down);
        [
            (trunk, hip),
            (level, skull_at),
            (tail, hip + trunk * (rest[2] - rest[0])),
            (nape, nape_at),
        ]
    }

    fn tip(&self, spine: &[(Quat, Vec3); 4]) -> Vec3 {
        spine[1].1 + spine[1].0 * (self.template.bill - self.template.rest[1])
    }

    /// The tip of its bill, in the world.
    #[must_use]
    pub fn bill(&self) -> Vec3 {
        self.place(self.tip(&self.spine(self.lowered())))
    }

    fn place(&self, p: Vec3) -> Vec3 {
        let base = self.kind.legs.foot.with_x(0.0);
        self.at + Quat::from_rotation_y(self.yaw) * (p - base) * 0.001
    }

    /// How far it leans down, so that at `peck` 1 the bill just meets the
    /// ground, or dips into the water.
    fn lowered(&self) -> f32 {
        if self.peck < 0.001 {
            return 0.0;
        }
        let end = self.kind.legs.foot.y - 15.0 * self.float;
        let (mut low, mut high) = (0.0f32, 1.7f32);
        for _ in 0..12 {
            let m = 0.5 * (low + high);
            if self.tip(&self.spine(m)).y > end {
                low = m;
            } else {
                high = m;
            }
        }
        low * self.peck
    }

    #[must_use]
    pub fn pose(&self) -> Pose {
        let rest = &self.template.rest;
        let spine = self.spine(self.lowered());
        let round = Quat::from_rotation_y(self.yaw);
        let mut all: Vec<(Quat, Vec3)> = spine.to_vec();
        let go = smooth(0.0, 0.12, self.speed.abs());
        let long = self.leg();
        let mut toes = Vec::new();
        for (i, side) in [1.0f32, -1.0].into_iter().enumerate() {
            let [hip, hock, sole] = [4, 5, 6].map(|k| rest[k + 3 * i]);
            let t = (self.phase + 0.5 * i as f32).fract();
            let half = 0.5 * DUTY * self.stride() * 1000.0;
            // On the ground it goes back as fast as the bird goes ahead.
            let (on, up, fold) = if t < DUTY {
                (half - 2.0 * half * t / DUTY, 0.0, 0.0)
            } else {
                let s = (t - DUTY) / (1.0 - DUTY);
                let air = (s * PI).sin();
                (
                    -half + 2.0 * half * smooth(0.0, 1.0, s),
                    0.22 * long * air,
                    air,
                )
            };
            let mut walks = sole + vec3(0.0, up * go, on * go);
            if let Some((_, s)) = self.hold.rake.filter(|r| r.0 == i) {
                let [ahead, up] = raked(s);
                walks += vec3(0.0, up, ahead) * long;
            }
            if let Some((_, far)) = self.hold.reach.filter(|r| r.0 == i) {
                walks += vec3(0.0, 0.10, -0.62) * long * far;
            }
            // The knee under the feathers takes part of every step.
            let mut hip_at = spine[0].1 + spine[0].0 * (hip - rest[0]);
            hip_at.z += 0.55 * on * go * (1.0 - self.float);
            // Sitting, its thighs lie up along its flanks, not under it.
            hip_at.y += 0.20 * long * self.hold.sit;
            // Reared up, the front edge of the thigh stays in the flank.
            hip_at += vec3(0.0, 0.14, -0.20) * long * (-self.hold.stoop).max(0.0);
            // At the surface one foot shoves after the other, under water
            // both at once, and then they trail while the bird glides.
            let level = spine[0].0 * Quat::from_rotation_x(-self.template.level);
            let own = self.phase + 0.5 * i as f32;
            let row = Stroke::paddling(own.fract(), self.rows)
                .lerp(Stroke::diving(self.phase), smooth(0.0, 1.0, self.under));
            let (back, down) = row.swing.sin_cos();
            let rows = vec3(
                side * (0.05 + 0.20 * self.under * (1.0 - row.spread * 0.4)),
                -down * row.reach,
                -back * row.reach,
            ) * long;
            let sole_at = walks.lerp(hip_at + level * rows, self.float);
            all.extend(leg(
                [hip, hock, sole],
                hip_at,
                sole_at,
                (Quat::IDENTITY, Vec3::NEG_Z),
            ));
            let steps = Quat::from_rotation_x(0.9 * fold * go);
            let oar = level * Quat::from_rotation_x(row.pitch);
            let foot = steps.slerp(oar, self.float);
            all.push((foot, sole_at));
            let spread = (1.0 - 0.85 * fold * go).lerp(row.spread, self.float);
            let shoe = self.kind.foot(FLAT);
            let make = shoe.make;
            for k in (0..make.toes.len()).filter(|&k| k != make.middle) {
                // Those beside it fold in under the middle one.
                let off = make.toes[k].turn - make.toes[make.middle].turn;
                let turn = Quat::from_rotation_y(-side * off * 0.88 * (1.0 - spread))
                    * Quat::from_rotation_x(0.42 * (1.0 - spread));
                toes.push((foot * turn, sole_at));
            }
        }
        all.append(&mut toes);
        all.extend(face(self.kind, rest, spine[1], self.template.gaze, self.hold.gape, &self.eyes));
        Pose {
            joints: all
                .into_iter()
                .map(|(q, p)| (round * q, self.place(p)))
                .collect(),
            stream: Vec3::ZERO,
            effort: Effort::default(),
        }
    }
}

impl Perch {
    /// Which wing is open, the left and the right: with one it wears that
    /// [`Kind::winged`] and is posed by [`Perch::pose_winged`].
    #[must_use]
    pub fn opens(&self) -> [bool; 2] {
        self.hold.wings.map(|w| self.arms.is_some() && w > 0.12)
    }

    /// The bones of [`Kind::winged`]: those of [`Perch::pose`], and four of each wing.
    #[must_use]
    pub fn pose_winged(&self) -> Pose {
        let mut pose = self.pose();
        let Some(arms) = &self.arms else { return pose };
        let (trunk, on) = pose.joints[0];
        let (turn, from, to) = self.kind.girdle();
        let root = to * 0.001 - self.template.rest[0] * 0.001;
        // From the shoulder out to the flank, on which a shut one lies.
        let shape = self.kind.shape(false).marks;
        let body = self.kind.trunk(false);
        let wide = body.at(shape[0] + 0.3 * (shape[1] - shape[0]), PI * 0.5).x.abs() - self.kind.arm.shoulder.x;
        for (i, open) in self.hold.wings.into_iter().enumerate() {
            let side = [1.0, -1.0][i];
            let shut = smooth(0.55, 0.12, open);
            let mut one = (**arms).clone();
            one.settle = 1.0 - 0.62 * open.clamp(0.0, 1.0);
            one.beat = self.hold.beat;
            one.strain = 1.0;
            let air = one.pose();
            let (body, at) = air.joints[0];
            for k in 3 + 4 * i..7 + 4 * i {
                let (q, p) = air.joints[k];
                // As it is against the trunk in the air, so it is on the ground.
                // They open from its flank, and one that lies in the dust lets
                // them hang into it.
                let hang = Quat::from_rotation_x(0.75 * smooth(0.62, 0.20, open))
                    * Quat::from_rotation_z(-side * (0.75 * self.hold.sit).max(1.25 * shut));
                let own = one.rest[3 + 4 * i];
                let place = one.rest[0] + body.inverse() * (p - at);
                let place = own + hang * (place - own) + Vec3::X * side * wide.max(0.0) * 0.001 * shut;
                let off = root + turn * (place - from * 0.001);
                pose.joints.push((trunk * turn * hang * body.inverse() * q * turn.inverse(), on + trunk * off));
            }
        }
        pose
    }
}

/// The bones of a face, behind all others: the lower half of the bill, open
/// by `gape` of all it can, and three lids to each eye.
pub(crate) fn face(kind: &Kind, rest: &[Vec3], (head, on): (Quat, Vec3), gaze: Vec3, gape: f32, eyes: &Wink) -> Vec<(Quat, Vec3)> {
    let own = &rest[rest.len() - 7..];
    let place = |p: Vec3| on + head * (p - rest[1]);
    let mut all = vec![(head * Quat::from_rotation_x(0.66 * gape), place(own[0]))];
    for (i, side) in [1.0f32, -1.0].into_iter().enumerate() {
        let socket = kind.socket((Vec3::ZERO, gaze * vec3(side, 1.0, 1.0)));
        for (lid, &shut) in eyes.shut.iter().enumerate() {
            all.push((head * socket.winked(lid, shut), place(own[1 + 3 * i + lid])));
        }
    }
    all
}

/// The turn that takes a piece of a leg from `rest` to `now`: back or forth
/// first, as its joints go, and then the little that it stands out. However far
/// back it goes, it never turns over.
fn swung(rest: Vec3, now: Vec3) -> Quat {
    let back = |v: Vec3| v.z.atan2(-v.y);
    let swing = Quat::from_rotation_x(back(rest) - back(now));
    let from = swing * rest.normalize_or(Vec3::NEG_Y);
    Quat::from_rotation_arc(from, now.normalize_or(from)) * swing
}

/// What one is after.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Wish {
    /// Round and round on the wind, as high as `centre`.
    Circle { centre: Vec3, round: f32 },
    /// Low along the water, up and down with the swell, to that place. The way
    /// pelicans go in line: give every one its own place behind the first.
    Skim { to: Vec3 },
    /// The fish there, each in the way of its kind.
    Fish { at: Vec3 },
    /// Down there to sit, on land or water.
    Sit { at: Vec3 },
}

/// What one is doing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Doing {
    Flying,
    /// Falls on a fish.
    Stooping,
    /// Under water after its fall.
    Sunk,
    /// Swims under water after a fish.
    Chasing,
    /// Sits, stands, walks or floats.
    Sitting,
}

/// What a game may want to show or tell.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum News {
    /// It broke the water there, so fast.
    Splash {
        at: Vec3,
        speed: f32,
    },
    /// It got to its fish.
    Caught {
        at: Vec3,
    },
    /// It sat down, or took off.
    Landed {
        at: Vec3,
    },
    Left {
        at: Vec3,
    },
}

/// One bird from the air to the bottom of the bay.
#[derive(Clone, Debug)]
pub struct Life {
    pub kind: &'static Kind,
    pub wish: Wish,
    pub doing: Doing,
    pub fly: Flight,
    pub sit: Perch,
    /// Metres a second, in the air.
    pub way: Vec3,
    /// What it goes back to after a fish.
    after: Wish,
    /// Seconds since it began what it does.
    since: f32,
    time: f32,
    own: f32,
    news: Vec<News>,
}

impl LifeTemplate {
    /// One in the air. `own` sets it apart from the others of its kind.
    #[must_use]
    pub fn flying(&self, at: Vec3, yaw: f32, own: f32) -> Life {
        let kind = self.kind;
        let wish = Wish::Circle {
            centre: at,
            round: 30.0,
        };
        let time = 40.0 * luck(own, 2.0);
        Life {
            kind,
            wish,
            doing: Doing::Flying,
            fly: self.flight(at, yaw, time),
            sit: self.perch(at, yaw, time),
            way: ahead(yaw) * kind.manner.speed,
            after: wish,
            since: 0.0,
            time,
            own,
            news: Vec::new(),
        }
    }

    /// One that sits there already.
    #[must_use]
    pub fn sitting(&self, at: Vec3, yaw: f32, own: f32) -> Life {
        let mut one = self.flying(at, yaw, own);
        one.wish = Wish::Sit { at };
        one.after = one.wish;
        one.doing = Doing::Sitting;
        one.way = Vec3::ZERO;
        one
    }
}

impl Life {
    /// One in the air. To make a flock, reuse one [`LifeTemplate`] per kind.
    #[must_use]
    pub fn new(kind: &'static Kind, at: Vec3, yaw: f32, own: f32) -> Self {
        LifeTemplate::new(kind).flying(at, yaw, own)
    }

    /// One that sits there already.
    #[must_use]
    pub fn sitting(kind: &'static Kind, at: Vec3, yaw: f32, own: f32) -> Self {
        LifeTemplate::new(kind).sitting(at, yaw, own)
    }

    // A game can replace the public kind or perch. Only reuse measurements
    // for the same immutable recipe.
    fn template(&self) -> LifeTemplate {
        if std::ptr::eq(self.kind, self.sit.template.kind) {
            self.sit.template.clone()
        } else {
            LifeTemplate::new(self.kind)
        }
    }

    /// Whether it wears [`Kind::grow`] now, with its wings open, or else
    /// [`Kind::standing`].
    #[must_use]
    pub fn winged(&self) -> bool {
        matches!(self.doing, Doing::Flying | Doing::Stooping | Doing::Sunk)
    }

    #[must_use]
    pub fn pose(&self) -> Pose {
        if self.winged() {
            self.fly.pose()
        } else {
            self.sit.pose()
        }
    }

    #[must_use]
    pub fn at(&self) -> Vec3 {
        if self.winged() {
            self.fly.at
        } else {
            self.sit.at
        }
    }

    /// What happened since this was last asked.
    pub fn news(&mut self) -> Vec<News> {
        std::mem::take(&mut self.news)
    }

    fn begin(&mut self, doing: Doing) {
        self.doing = doing;
        self.since = 0.0;
    }

    /// How far its trunk is over its soles when it sits, in metres.
    fn tall(&self) -> f32 {
        let j = &self.kind.legs;
        (0.6 * (j.hip.y - j.foot.y)) * 0.001
    }

    /// On by `dt` seconds. `ground` and `sea` are how high those are at a
    /// place; where there is no water, `sea` is below the ground.
    pub fn step(&mut self, dt: f32, ground: impl Fn(Vec3) -> f32, sea: impl Fn(Vec3) -> f32) {
        let dt = dt.clamp(1e-4, 0.05);
        self.since += dt;
        self.time += dt;
        if !matches!(self.wish, Wish::Fish { .. }) {
            self.after = self.wish;
        }
        match self.doing {
            Doing::Flying => self.air(dt, &ground, &sea),
            Doing::Stooping => self.stoop(dt, &sea),
            Doing::Sunk => self.sunk(dt, &sea),
            Doing::Chasing => self.chase(dt, &ground, &sea),
            Doing::Sitting => self.rest(dt, &ground, &sea),
        }
    }

    fn air(&mut self, dt: f32, ground: &impl Fn(Vec3) -> f32, sea: &impl Fn(Vec3) -> f32) {
        let m = self.kind.manner;
        let at = self.fly.at;
        let top = |p: Vec3| ground(p).max(sea(p));
        let below = top(at);
        // Never into a wave or a hill that comes.
        let next = |t: f32| top(at + self.way.with_y(0.0) * t);
        let floor = below.max(next(0.4)).max(next(0.8)) + 0.10 * self.kind.arm.tips * 0.004;
        // Brown pelicans glide 0.33 m over the water, give or take 0.05, and
        // beat at 0.52 give or take 0.10: Hainsworth 1988, J Exp Biol 135:431.
        // Up on its beats and down as it glides, then.
        let swing = (self.time * 0.9 + self.own * 9.0).sin() + (self.time * 0.37 + self.own).sin();
        let beats = self.fly.beat.min(1.0);
        let skim = floor + 0.20 + 0.19 * beats + (0.05 + 0.05 * beats) * swing;
        // As fast through the air as it likes: slowly over the ground against
        // the wind, and fast with it.
        let mut speed = self.fly.wind.makes(self.way, at.y, m.speed);
        let mut settle = 0.0;
        let mut down = 3.0;
        let (to, high) = match self.wish {
            Wish::Circle { centre, round } => {
                let off = (at - centre).with_y(0.0);
                let far = off.length().max(0.1);
                let out = off / far;
                let along = vec3(out.z, 0.0, -out.x);
                let miss = ((far - round) / round).clamp(-1.2, 1.2);
                // A circle has to be led into.
                let lead = 0.45 * self.way.length() / round;
                let to = along - out * (1.4 * miss + lead);
                (
                    to,
                    centre.y + 0.6 * (self.time * 0.23 + self.own * 7.0).sin(),
                )
            }
            Wish::Skim { to } => {
                let off = (to - at).with_y(0.0);
                if off.length() < 4.0 {
                    self.wish = Wish::Circle {
                        centre: to.with_y(skim + 1.5),
                        round: 22.0,
                    };
                }
                (off, skim)
            }
            Wish::Fish { at: fish } => {
                let off = (fish - at).with_y(0.0);
                let far = off.length();
                match self.kind.hunt {
                    Hunt::Plunge(fall) => {
                        let fall_ = at.y - sea(fish);
                        let time = (2.0 * fall_.max(0.5) / 9.0).sqrt();
                        if fall_ > 0.6 * fall && far < 0.75 * m.speed * time {
                            self.begin(Doing::Stooping);
                            return self.stoop(dt, sea);
                        }
                        (off, sea(fish) + fall)
                    }
                    Hunt::Snatch => {
                        if far < 0.9 && at.y < floor + 0.6 {
                            self.news.push(News::Caught { at: fish });
                            self.wish = self.after;
                        }
                        down = 5.0;
                        // It comes round again when it has missed.
                        speed *= 1.0 - 0.45 * smooth(16.0, 3.0, far);
                        (off, floor + 0.05 + 0.35 * (far - 4.0).max(0.0))
                    }
                    Hunt::Chase => {
                        if far < 3.0 && at.y < sea(fish) + 0.6 {
                            settle = 0.5;
                        }
                        if self.alight(fish.with_y(sea(fish)), &mut speed, &mut settle, dt, sea) {
                            return;
                        }
                        (off, sea(fish) + self.tall() + 0.22 * far)
                    }
                }
            }
            Wish::Sit { at: spot } => {
                let spot = spot.with_y(top(spot));
                if self.alight(spot, &mut speed, &mut settle, dt, sea) {
                    return;
                }
                let far = (spot - at).with_y(0.0).length();
                (spot - at, spot.y + self.tall() + 0.22 * far.min(80.0))
            }
        };
        let lands = settle > 0.0;
        // It turns as far as it can lean, and then some when it is slow.
        let now = self.way.with_y(0.0).length().max(0.5);
        let yaw = self.way.x.atan2(self.way.z);
        let turn = turned(yaw, to.x.atan2(to.z));
        let most = (9.81 * 0.75f32.tan() / now).min(3.5);
        let yaw = yaw + (2.2 * turn).clamp(-most, most) * dt;
        // Off the water it needs a moment to get up to speed.
        let now = now + (speed - now).clamp(-5.0 * dt, 4.0 * dt);
        let miss = high - at.y;
        let mut climb = (1.3 * miss).clamp(-down, 2.6);
        if !lands && at.y < floor {
            climb = climb.max(5.0 * (floor - at.y)).min(5.0);
        }
        let rise = self.way.y + (climb - self.way.y) * soft(4.0, dt);
        self.way = ahead(yaw) * now + Vec3::Y * rise;
        let mut next = at + self.way * dt;
        if !lands {
            next.y = next.y.max(top(next) + 0.05);
        }
        let through = (self.way - self.fly.wind.mean(at.y)).length();
        let works = self.works(miss, through);
        // Up from where it sat, its wings open.
        let settle =
            settle.max(0.55 * smooth(0.5, 0.0, self.since) * f32::from(through < 0.6 * m.speed));
        let settle = self.fly.settle + (settle - self.fly.settle) * soft(7.0, dt);
        self.fly.tuck *= 1.0 - soft(6.0, dt);
        self.fly.carry(dt, next, works, settle);
    }

    /// How hard it beats: always when it climbs or is slow, else as is the
    /// manner of its kind.
    fn works(&self, miss: f32, speed: f32) -> f32 {
        let m = self.kind.manner;
        if speed < 0.75 * m.speed || miss > 1.2 {
            return 1.0;
        }
        let t = self.time + 13.0 * self.own;
        let tired = (t * 0.31).sin() + (t * 0.127).sin() > 1.0;
        // No two bursts are as long as each other: how long is a guess.
        let uneven = t + 1.3 * (0.43 * t).sin() + 0.35 * (1.07 * t + 5.0 * self.own).sin();
        let bursts = (uneven / 5.5).fract() < 0.55;
        match self.wish {
            Wish::Skim { .. } if self.kind.draft > 0.0 => f32::from(bursts || m.busy) * 0.75,
            _ => f32::from(tired != m.busy) * 0.8,
        }
    }

    /// Slows down over its place, rears up and sits. True once it is so near
    /// that this has moved it.
    fn alight(
        &mut self,
        spot: Vec3,
        speed: &mut f32,
        settle: &mut f32,
        dt: f32,
        sea: &impl Fn(Vec3) -> f32,
    ) -> bool {
        let off = spot + Vec3::Y * self.tall() - self.fly.at;
        let far = off.with_y(0.0).length();
        *speed = (2.0 * 3.0 * far).sqrt().clamp(0.8, *speed);
        *settle = 0.5 * smooth(5.0, 1.0, far) * smooth(3.0, 1.0, off.y.abs());
        let near = far < 0.35 && off.y.abs() < 0.35;
        if near {
            // The last bit straight down, wings shut.
            let near = (self.fly.settle + 2.6 * dt).min(1.0);
            let at = self.fly.at + off * soft(9.0, dt);
            self.way *= 1.0 - soft(9.0, dt);
            self.fly.carry(dt, at, 0.6 * (1.0 - near), near);
            *settle = near;
            if near > 0.97 {
                let yaw = self.fly.yaw;
                self.sit = self.template().perch(spot, yaw, self.time);
                self.sit.float = f32::from(self.kind.draft > 0.0 && sea(spot) >= spot.y - 0.01);
                self.news.push(News::Landed { at: spot });
                self.begin(Doing::Sitting);
            }
        }
        near
    }

    fn stoop(&mut self, dt: f32, sea: &impl Fn(Vec3) -> f32) {
        let Wish::Fish { at: fish } = self.wish else {
            self.begin(Doing::Flying);
            return self.fly.carry(dt, self.fly.at + self.way * dt, 0.0, 0.0);
        };
        let at = self.fly.at;
        let water = sea(at);
        let fall = (at.y - water).max(0.0);
        let sinks = -self.way.y;
        let left = ((sinks * sinks + 2.0 * 9.0 * fall).sqrt() - sinks) / 9.0;
        // It steers all the way down.
        let want = (fish - at).with_y(0.0) / left.max(0.12);
        let flat = self.way.with_y(0.0);
        let flat = flat + (want - flat).clamp_length_max(16.0 * dt);
        self.way =
            flat.clamp_length_max(1.2 * self.kind.manner.speed) + Vec3::Y * (self.way.y - 9.0 * dt);
        // Bent at first, laid back just before the water.
        let tuck = if left < 0.22 { 1.0 } else { 0.55 };
        self.fly.tuck += (tuck - self.fly.tuck) * soft(if left < 0.22 { 16.0 } else { 5.0 }, dt);
        self.fly.carry(dt, at + self.way * dt, 0.0, 0.0);
        let nose = self.way.normalize_or(Vec3::NEG_Y)
            * self.kind.tip(true).distance(self.fly.rest[0] * 1000.0)
            * 0.001;
        let tip = self.fly.at + nose;
        if tip.y <= sea(tip) {
            self.news.push(News::Splash {
                at: tip.with_y(sea(tip)),
                speed: self.way.length(),
            });
            self.news.push(News::Caught { at: fish });
            self.begin(Doing::Sunk);
        }
    }

    fn sunk(&mut self, dt: f32, sea: &impl Fn(Vec3) -> f32) {
        let water = sea(self.fly.at);
        let under = water - self.fly.at.y;
        // Water stops it, and lifts it.
        let drag = if under > 0.0 {
            1.2 + 0.55 * self.way.length()
        } else {
            0.2
        };
        self.way *= (-drag * dt).exp();
        self.way.y += if under > 0.0 { 6.0 } else { -4.0 } * dt;
        self.fly.at += self.way * dt;
        self.fly.tuck += (1.0 - self.fly.tuck) * soft(16.0, dt);
        self.fly.beat *= 1.0 - soft(16.0, dt);
        self.fly.bank *= 1.0 - soft(3.0, dt);
        let level = smooth(0.25, 1.1, self.since);
        self.fly.pitch += (0.25 * level - self.fly.pitch) * soft(4.0 * level, dt);
        if self.since > 0.5 && self.way.y > 0.0 && under < 0.04 {
            let (at, yaw) = (self.fly.at, self.fly.yaw);
            self.sit = self.template().perch(at.with_y(water), yaw, self.time);
            self.sit.float = 1.0;
            // It lifts its head to swallow.
            self.sit.look = vec2(0.0, -0.35);
            self.fly.tuck = 0.0;
            self.begin(Doing::Sitting);
        }
    }

    fn chase(&mut self, dt: f32, ground: &impl Fn(Vec3) -> f32, sea: &impl Fn(Vec3) -> f32) {
        let water = sea(self.sit.at);
        let bed = ground(self.sit.at) + 0.25;
        let fish = if let Wish::Fish { at } = self.wish {
            Some(at)
        } else {
            None
        };
        let to = match fish {
            Some(fish) => fish.with_y(fish.y.min(water - 0.5).max(ground(fish) + 0.2)),
            // Up for air, a little way on.
            None => (self.sit.at + ahead(self.sit.yaw) * 1.5).with_y(water + 0.6),
        };
        self.sit.swim(dt, to, 1.5);
        if self.sit.at.y < bed {
            self.sit.at.y = bed;
        }
        match fish {
            Some(fish) if self.sit.bill().distance(to) < 0.30 || self.since > 25.0 => {
                if self.since <= 25.0 {
                    self.news.push(News::Caught { at: fish });
                }
                self.wish = self.after;
                // Back up first, whatever it wants next.
                self.since = 0.0;
            }
            None if self.sit.at.y > water - 0.01 => {
                self.sit.at.y = water;
                self.begin(Doing::Sitting);
            }
            _ => {}
        }
        // One that surfaces does not leave the water.
        self.sit.at.y = self.sit.at.y.min(sea(self.sit.at));
    }

    fn rest(&mut self, dt: f32, ground: &impl Fn(Vec3) -> f32, sea: &impl Fn(Vec3) -> f32) {
        self.sit.step(dt, ground, sea);
        let mut go = false;
        match self.wish {
            Wish::Sit { at } => {
                let far = (at - self.sit.at).with_y(0.0).length();
                go = far > 12.0;
                if far > 0.6 && !go && self.sit.goal.is_none() {
                    self.sit.goal = Some(at);
                }
            }
            // It has just come up with one, and swallows it first.
            Wish::Fish { at } if self.kind.hunt != Hunt::Chase => {
                let near = (at - self.sit.at).with_y(0.0).length() < 3.0;
                if near && matches!(self.kind.hunt, Hunt::Plunge(_)) {
                    if self.since > 3.5 {
                        self.wish = self.after;
                    }
                } else {
                    go = true;
                }
            }
            Wish::Fish { at } => {
                let far = (at - self.sit.at).with_y(0.0).length();
                if self.sit.float > 0.9 && far < 12.0 {
                    let at = self.sit.at;
                    self.news.push(News::Splash { at, speed: 1.0 });
                    self.begin(Doing::Chasing);
                    return;
                }
                go = true;
            }
            Wish::Circle { .. } | Wish::Skim { .. } => go = self.since > 2.5,
        }
        if go && self.sit.peck < 0.05 {
            let yaw = self.sit.yaw;
            let at = self.sit.at + Vec3::Y * self.tall();
            self.news.push(News::Left { at });
            let wind = self.fly.wind;
            self.fly = self.template().flight(at, yaw, self.time);
            self.fly.wind = wind;
            self.fly.settle = 0.9;
            self.fly.beat = 1.0;
            self.way = ahead(yaw) * 1.8 + Vec3::Y * 2.2;
            self.begin(Doing::Flying);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{cormorant, crane, eagle, fowl, frigatebird, griffon, gull, hawk, pelican, tern, vulture};

    const ALL: [&Kind; 14] = [
        &gull::WESTERN,
        &pelican::CALIFORNIAN,
        &cormorant::DOUBLE_CRESTED,
        &tern::ELEGANT,
        &frigatebird::MAGNIFICENT,
        &eagle::GOLDEN,
        &hawk::RED_TAILED,
        &crane::SANDHILL,
        &crate::roadrunner::ROADRUNNER,
        &crate::duck::MALLARD,
        &crate::goose::GREYLAG,
        &crate::turkey::GOBBLER,
        &vulture::TURKEY,
        &griffon::WHITE_BACKED,
    ];
    const DT: f32 = 1.0 / 60.0;

    #[test]
    fn flock_templates_share_measurements_but_keep_each_animation_independent() {
        let at = vec3(1.0, 3.0, -2.0);
        for kind in &ALL[..5] {
            let template = LifeTemplate::new(kind);
            assert_eq!(&*template.rest, kind.joints());
            assert_eq!(&*template.wings, kind.bones());
            let mut one = template.sitting(at, 0.3, 0.27);
            let other = template.flying(-at, 1.2, 0.73);
            assert!(Arc::ptr_eq(&one.sit.template.rest, &other.sit.template.rest));
            assert!(Arc::ptr_eq(&one.sit.template.wings, &other.sit.template.wings));
            assert_eq!(one.wish, Wish::Sit { at });
            assert_eq!(one.way, Vec3::ZERO);
            assert_eq!(other.wish, Wish::Circle { centre: -at, round: 30.0 });
            let flight = kind.flight(-at, 1.2, 40.0 * luck(0.73, 2.0));
            assert_eq!(other.fly.pose().joints, flight.pose().joints);
            let resting = other.sit.pose().joints;
            one.sit.pick(2);
            one.sit.step(DT, |_| 3.0, |_| 0.0);
            one.fly.rest[0].x += 1.0;
            assert_eq!(other.sit.pose().joints, resting);
            assert_eq!(other.fly.rest, flight.rest);
        }
    }

    #[test]
    fn flippers_reuse_standing_bones_and_replacing_a_kind_rebuilds_the_rig() {
        let kind = &crate::penguin::EMPEROR;
        let template = LifeTemplate::new(kind);
        assert!(Arc::ptr_eq(&template.rest, &template.wings));
        assert_eq!(&*template.rest, kind.joints());
        let mut bird = template.sitting(Vec3::ZERO, 0.0, 0.0);
        assert!(bird.sit.arms.is_none());
        bird.kind = &gull::WESTERN;
        assert_eq!(&*bird.template().wings, gull::WESTERN.bones());
    }

    fn bed(_: Vec3) -> f32 {
        -6.0
    }

    /// A swell of a metre and a half.
    fn swell(t: f32) -> impl Fn(Vec3) -> f32 {
        move |p: Vec3| 0.75 * (p.z * 0.16 + p.x * 0.05 + t * 0.7).sin()
    }

    #[test]
    fn they_walk_without_sliding_and_get_there() {
        for kind in ALL.into_iter().chain([&fowl::COCK, &crate::hen::HEN, &crate::chick::CHICK]) {
            let mut bird = Perch::new(kind, Vec3::ZERO, 1.0, 0.0);
            let goal = vec3(0.0, 0.0, 3.0);
            bird.goal = Some(goal);
            let mut was: Option<[Vec3; 2]> = None;
            let mut slid = 0.0f32;
            for i in 0..60 * 25 {
                bird.step(DT, |_| 0.0, |_| -1.0);
                let feet = [6, 9].map(|k| bird.pose().joints[k].1);
                for (k, foot) in feet.into_iter().enumerate() {
                    assert!(foot.y > 0.0, "{}: a foot in the ground", kind.name);
                    let Some(old) = was else { continue };
                    let down = kind.legs.thick * 0.0009 + 0.0004;
                    if i > 90 && foot.y.max(old[k].y) < down && bird.speed > 0.97 * bird.pace {
                        slid = slid.max(foot.distance(old[k]));
                    }
                }
                was = Some(feet);
            }
            assert!(slid < 0.0025, "{} slides {slid} m a frame", kind.name);
            assert!(bird.goal.is_none(), "{} is lost", kind.name);
        }
    }

    #[test]
    fn they_pick_from_the_ground() {
        for kind in ALL.into_iter().chain([&crate::goldfinch::MALE, &fowl::COCK, &crate::hen::HEN, &crate::chick::CHICK]) {
            let mut bird = Perch::new(kind, vec3(1.0, 2.0, 3.0), 0.4, 0.0);
            bird.pick(2);
            let mut lowest = f32::MAX;
            for _ in 0..60 * 4 {
                bird.step(DT, |_| 2.0, |_| 0.0);
                lowest = lowest.min(bird.bill().y - 2.0);
            }
            let name = kind.name;
            assert!(
                (-0.004..0.008).contains(&lowest),
                "{name}: {lowest} m over it"
            );
            assert!(!bird.picking());
        }
    }

    #[test]
    fn they_float_on_the_swell() {
        for kind in ALL.into_iter().filter(|k| k.draft > 0.0) {
            let mut bird = Perch::new(kind, Vec3::ZERO, 0.6, 0.0);
            let body = kind.standing_far();
            let mut t = 0.0;
            for _ in 0..60 * 12 {
                t += DT;
                bird.step(DT, bed, swell(t));
            }
            let sea = swell(t)(bird.at);
            assert!((bird.at.y - sea).abs() < 0.02, "{} is not on it", kind.name);
            let posed = body.posed(&bird.pose());
            let up = posed.iter().map(|v| v.0.y - sea).fold(f32::MIN, f32::max);
            let down = posed.iter().map(|v| v.0.y - sea).fold(f32::MAX, f32::min);
            assert!(
                up > 0.08 && down < -0.03 && down > -0.35,
                "{} {up} {down}",
                kind.name
            );
        }
    }

    /// Lives for so long and gives what happened.
    fn lives(bird: &mut Life, seconds: f32, mut each: impl FnMut(&Life, f32)) -> Vec<News> {
        let mut t = bird.time;
        let mut all = Vec::new();
        for _ in 0..(seconds / DT) as usize {
            t += DT;
            let was = bird.at();
            let doing = bird.doing;
            bird.step(DT, bed, swell(t));
            let far = bird.at().distance(was);
            assert!(far < 0.4, "{} jumped {far} m, {doing:?}", bird.kind.name);
            assert!(
                bird.pose()
                    .joints
                    .iter()
                    .all(|j| j.0.is_finite() && j.1.is_finite())
            );
            each(bird, t);
            all.extend(bird.news());
        }
        all
    }

    #[test]
    fn they_keep_to_their_circle() {
        for kind in ALL {
            let mut bird = Life::new(kind, vec3(30.0, 14.0, 0.0), PI, 0.3);
            let centre = vec3(0.0, 14.0, 0.0);
            bird.wish = Wish::Circle {
                centre,
                round: 30.0,
            };
            lives(&mut bird, 90.0, |b, _| {
                let far = b.at().with_y(0.0).length();
                assert!(
                    (18.0..42.0).contains(&far),
                    "{} is {far} m out",
                    b.kind.name
                );
                assert!((b.at().y - 14.0).abs() < 4.0);
            });
        }
    }

    #[test]
    fn a_pelican_skims_the_swell_and_never_gets_wet() {
        let mut bird = Life::new(&pelican::CALIFORNIAN, vec3(0.0, 6.0, 0.0), 0.0, 0.7);
        bird.wish = Wish::Skim {
            to: vec3(20.0, 0.0, 400.0),
        };
        let (mut highest, mut lowest) = (f32::MIN, f32::MAX);
        lives(&mut bird, 25.0, |b, t| {
            let over = b.at().y - swell(t)(b.at());
            lowest = lowest.min(over);
            if t - b.own > 8.0 && b.since > 8.0 {
                highest = highest.max(over);
            }
        });
        assert!(
            lowest > 0.2 && highest < 2.2,
            "{lowest} to {highest} m over it"
        );
    }

    #[test]
    fn a_pelican_falls_on_its_fish_and_comes_up() {
        for kind in [&pelican::CALIFORNIAN, &tern::ELEGANT] {
            let mut bird = Life::new(kind, vec3(-30.0, 9.0, 0.0), 1.57, 0.1);
            let fish = vec3(15.0, -0.6, 3.0);
            bird.wish = Wish::Fish { at: fish };
            let mut deepest = 0.0f32;
            let news = lives(&mut bird, 14.0, |b, t| {
                deepest = deepest.max(swell(t)(b.at()) - b.at().y);
            });
            let hit = news.iter().find_map(|n| match n {
                News::Splash { at, speed } => Some((*at, *speed)),
                _ => None,
            });
            let (at, speed) = hit.expect("no splash");
            let miss = (at - fish).with_y(0.0).length();
            assert!(miss < 1.2, "{} missed by {miss} m", kind.name);
            assert!(speed > 7.0, "{} fell at {speed} m/s", kind.name);
            assert!(
                (0.2..2.5).contains(&deepest),
                "{} went {deepest} m deep",
                kind.name
            );
            assert!(
                news.iter().any(|n| matches!(n, News::Left { .. })),
                "it never left"
            );
        }
    }

    #[test]
    fn a_cormorant_lands_dives_and_catches() {
        let mut bird = Life::new(&cormorant::DOUBLE_CRESTED, vec3(-40.0, 5.0, 0.0), 1.57, 0.2);
        let fish = vec3(20.0, -4.0, 6.0);
        bird.wish = Wish::Fish { at: fish };
        let mut deepest = 0.0f32;
        let news = lives(&mut bird, 45.0, |b, t| {
            deepest = deepest.max(swell(t)(b.at()) - b.at().y);
        });
        assert!(
            news.iter().any(|n| matches!(n, News::Landed { .. })),
            "never landed"
        );
        assert!(
            news.iter().any(|n| matches!(n, News::Caught { .. })),
            "never caught"
        );
        assert!(
            news.iter().any(|n| matches!(n, News::Left { .. })),
            "never left"
        );
        assert!(deepest > 2.5, "{deepest} m deep");
    }

    #[test]
    fn a_gull_snatches_sits_and_leaves() {
        let mut bird = Life::new(&gull::WESTERN, vec3(-30.0, 9.0, 0.0), 1.57, 0.4);
        bird.wish = Wish::Fish {
            at: vec3(20.0, 0.0, 0.0),
        };
        let news = lives(&mut bird, 40.0, |_, _| {});
        assert!(
            news.iter().any(|n| matches!(n, News::Caught { .. })),
            "never caught"
        );
        bird.wish = Wish::Sit {
            at: vec3(10.0, 0.0, 10.0),
        };
        let news = lives(&mut bird, 40.0, |_, _| {});
        assert!(
            news.iter().any(|n| matches!(n, News::Landed { .. })),
            "never landed"
        );
        assert_eq!(bird.doing, Doing::Sitting);
        bird.wish = Wish::Skim {
            to: vec3(0.0, 0.0, 200.0),
        };
        lives(&mut bird, 6.0, |_, _| {});
        assert_eq!(bird.doing, Doing::Flying);
    }
}
