//! How an animal stands, walks, trots, gallops, looks about and grazes.
//!
//! Speed and size choose the gait, as they do for real animals: the Froude
//! number says when a walk stops paying. A foot on the ground stays where it
//! is, and the leg above it bends to reach it. In the air it swings to where
//! the body will need it next.

use crate::plan::{Plan, bone, dice};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use std::f32::consts::{PI, TAU};

/// What the head is doing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Head {
    /// Carried low and easy, the way it walks when nothing is wrong.
    Easy,
    /// High, ears forward: something moved.
    Up,
    /// Lips to the ground, to graze or to drink.
    Ground,
    /// Turned towards a point in the world.
    Look(Vec3),
}

/// What the animal wants to do now. Eris, or a player, decides this.
#[derive(Clone, Copy, Debug)]
pub struct Intent {
    /// Metres a second.
    pub speed: f32,
    /// Radians a second, left is positive.
    pub turn: f32,
    pub head: Head,
    /// 0 calm, 1 alarmed: ears, tail and stiffness show it.
    pub alarm: f32,
}

impl Intent {
    pub const STAND: Self = Self {
        speed: 0.0,
        turn: 0.0,
        head: Head::Easy,
        alarm: 0.0,
    };

    pub fn go(speed: f32) -> Self {
        Self {
            speed,
            ..Self::STAND
        }
    }

    pub fn head(self, head: Head) -> Self {
        Self { head, ..self }
    }
}

#[derive(Clone, Copy, Debug)]
struct Foot {
    /// Where the tip of the hoof is.
    toe: Vec3,
    /// Where it left the ground.
    from: Vec3,
    /// 0..1 through the air, or none while it stands.
    air: Option<f32>,
    /// How far the hoof is rolled over its tip.
    roll: f32,
    /// How far the knee is folded, front legs.
    fold: f32,
}

/// When each leg lands, as a part of the stride: left front, right front, left
/// hind, right hind. Walk, trot, gallop.
const LANDS: [[f32; 4]; 3] = [
    [0.25, 0.75, 0.0, 0.5],
    [0.5, 1.0, 0.0, 0.5],
    [0.60, 0.48, 0.0, 0.10],
];
/// The part of the stride that a foot spends on the ground.
const DUTY: [f32; 3] = [0.64, 0.43, 0.24];
/// How high a foot is lifted, in hip heights.
const LIFT: [f32; 3] = [0.09, 0.16, 0.22];

/// One moving animal.
#[derive(Clone, Debug)]
pub struct Walker {
    plan: Plan,
    /// The ground under the middle of the animal.
    pub at: Vec3,
    pub yaw: f32,
    pub speed: f32,
    /// 0..1 through the stride.
    pub phase: f32,
    /// 0 walk, 1 trot, 2 gallop, and between while it changes.
    pub gait: f32,
    feet: [Foot; 4],
    /// Bends of neck, nape and head, then the turn, each with its speed.
    neck: [(f32, f32); 4],
    pitch: f32,
    drop: f32,
    lean: f32,
    /// How far the shoulders are let down to reach the ground.
    bow: f32,
    alarm: f32,
    time: f32,
}

fn ease(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}

fn toward(x: f32, to: f32, rate: f32, dt: f32) -> f32 {
    to + (x - to) * (-rate * dt).exp()
}

fn flat(yaw: f32, x: f32, z: f32) -> Vec2 {
    let (s, c) = yaw.sin_cos();
    vec2(c * x + s * z, c * z - s * x)
}

/// A value between the gaits.
fn between(row: impl Fn(usize) -> f32, gait: f32) -> f32 {
    let i = (gait as usize).min(1);
    row(i) + (row(i + 1) - row(i)) * (gait - i as f32)
}

type Joint = (Quat, Vec3);

impl Walker {
    pub fn new(plan: &Plan, at: Vec3, yaw: f32) -> Self {
        let feet = [0, 1, 2, 3].map(|i| {
            let toe = plan.bones[plan.legs[i].foot].tail;
            let p = flat(yaw, toe.x, toe.z);
            let toe = at + vec3(p.x, 0.0, p.y);
            Foot {
                toe,
                from: toe,
                air: None,
                roll: 0.0,
                fold: 0.0,
            }
        });
        let mut plan = plan.clone();
        plan.flesh.clear();
        plan.antlers.clear();
        Self {
            plan,
            at,
            yaw,
            speed: 0.0,
            phase: dice(1, yaw.to_bits() as u64),
            gait: 0.0,
            feet,
            neck: [(0.2, 0.0), (0.1, 0.0), (-0.2, 0.0), (0.0, 0.0)],
            pitch: 0.0,
            drop: 0.0,
            lean: 0.0,
            bow: 0.0,
            alarm: 0.0,
            time: 0.0,
        }
    }

    /// Length of one stride at this speed (after R. McNeill Alexander).
    pub fn stride(&self) -> f32 {
        let h = self.plan.hip;
        let froude = self.speed * self.speed / (9.81 * h);
        (2.4 * h * froude.powf(0.34)).max(0.55 * h)
    }

    /// Which feet carry weight: left front, right front, left hind, right hind.
    pub fn standing(&self) -> [bool; 4] {
        self.feet.map(|f| f.air.is_none())
    }

    /// Where the tips of the hooves are.
    pub fn hooves(&self) -> [Vec3; 4] {
        self.feet.map(|f| f.toe)
    }

    /// Move on by `dt`. `ground` gives the height of the ground at x, z.
    pub fn step(&mut self, dt: f32, want: &Intent, ground: impl Fn(Vec2) -> f32) {
        if self.time == 0.0 {
            // It is put down wherever the ground is.
            self.at.y = ground(vec2(self.at.x, self.at.z));
            for f in &mut self.feet {
                f.toe.y = ground(vec2(f.toe.x, f.toe.z));
            }
        }
        self.time += dt;
        let h = self.plan.hip;
        let hurry = 2.5 + 5.0 * want.alarm;
        self.speed += (want.speed - self.speed).clamp(-hurry * 1.4 * dt, hurry * dt);
        self.yaw += want.turn * dt;
        let way = flat(self.yaw, 0.0, 1.0);
        self.at += vec3(way.x, 0.0, way.y) * self.speed * dt;
        self.alarm = toward(self.alarm, want.alarm, 6.0, dt);

        let froude = self.speed * self.speed / (9.81 * h);
        let gait = match self.gait {
            g if g < 0.5 => {
                if froude > 0.55 {
                    1.0
                } else {
                    0.0
                }
            }
            g if g < 1.5 => {
                if froude > 3.2 {
                    2.0
                } else if froude < 0.40 {
                    0.0
                } else {
                    1.0
                }
            }
            _ => {
                if froude < 2.4 {
                    1.0
                } else {
                    2.0
                }
            }
        };
        let rate = self.speed / self.stride();
        self.gait += (gait - self.gait).clamp(-1.6 * rate * dt, 1.6 * rate * dt);
        let moving = self.speed > 0.08;
        if moving {
            self.phase = (self.phase + rate * dt).fract();
        }
        self.walk(dt, rate, moving, &ground);

        // The body follows the ground under the feet.
        let high = |z: f32| {
            let p = flat(self.yaw, 0.0, z) + vec2(self.at.x, self.at.z);
            ground(p)
        };
        let (fore, hind) = (0.30 * h / 0.85, -0.50 * h / 0.85);
        let slope = ((high(fore) - high(hind)) / (fore - hind)).atan();
        self.pitch = toward(self.pitch, -slope * 0.85, 7.0, dt);
        self.at.y = toward(self.at.y, (high(fore) + high(hind)) * 0.5, 9.0, dt);
        self.lean = toward(
            self.lean,
            (-want.turn * self.speed / 9.81).clamp(-0.3, 0.3),
            5.0,
            dt,
        );
        self.drop = toward(self.drop, self.short(), 24.0, dt);
        let bow = if want.head == Head::Ground { 1.0 } else { 0.0 };
        self.bow = toward(self.bow, bow, 3.5, dt);
        self.carry(dt, want, &ground);
    }

    fn walk(&mut self, dt: f32, rate: f32, moving: bool, ground: &impl Fn(Vec2) -> f32) {
        let h = self.plan.hip;
        let duty = between(|i| DUTY[i], self.gait);
        let lift = between(|i| LIFT[i], self.gait) * h;
        // Faster, it pushes off further over the tip of the hoof.
        let push = 0.55 + 0.45 * self.gait.min(1.0);
        let any_up = self.feet.iter().any(|f| f.air.is_some());
        let mut free = !any_up;
        for i in 0..4 {
            let home = self.plan.bones[self.plan.legs[i].foot].tail;
            let front = i < 2;
            let lands = between(|g| LANDS[g][i], self.gait);
            let part = (self.phase - lands).rem_euclid(1.0);
            let mut f = self.feet[i];
            let under = |ahead: f32| {
                let p = flat(self.yaw, home.x, home.z + ahead) + vec2(self.at.x, self.at.z);
                vec3(p.x, ground(p), p.y)
            };
            let was = f.air;
            let ahead = [0.13, -0.05, 0.0, 0.0][i] * h * self.bow;
            let mut land = under(ahead);
            if moving {
                f.air = (part >= duty).then(|| (part - duty) / (1.0 - duty));
                // Halfway through its next stance the foot is under the body.
                let left = f.air.map_or(0.0, |s| (1.0 - s) * (1.0 - duty) / rate);
                land = under(self.speed * (left + 0.5 * duty / rate));
            } else if let Some(s) = f.air {
                f.air = Some(s + dt / 0.34).filter(|&s| s < 1.0);
            } else if free && f.toe.distance(land) > 0.05 * h {
                // Standing badly: put one foot right at a time.
                f.air = Some(0.0);
                free = false;
            }
            match f.air {
                Some(s) => {
                    if was.is_none() {
                        f.from = f.toe;
                    }
                    let s = s.min(1.0);
                    let flying = if moving { lift } else { 0.05 * h };
                    f.toe = f.from.lerp(land, ease(s));
                    f.toe.y = f.toe.y.max(ground(vec2(f.toe.x, f.toe.z)));
                    f.toe.y += flying * (PI * s.powf(0.85)).sin();
                    let k = flying / (0.22 * h);
                    // The hoof folds back as it leaves, and opens to land.
                    let bow = (PI * s.powf(0.7)).sin().max(0.0);
                    f.roll = push * (1.0 - s).powi(3) + (0.7 + 0.8 * k) * bow * (1.0 - 0.6 * s)
                        - 0.12 * s;
                    f.fold = if front { (0.55 + 1.15 * k) * bow } else { 0.0 };
                }
                None => {
                    if was.is_some() {
                        f.toe = land;
                        f.toe.y = ground(vec2(land.x, land.z));
                    }
                    let off = if moving {
                        ((part / duty - 0.72) / 0.28).max(0.0)
                    } else {
                        0.0
                    };
                    let load = if moving {
                        (PI * (part / duty).min(1.0)).sin() * 0.10 * self.gait
                    } else {
                        0.0
                    };
                    f.roll = toward(f.roll, push * off * off - load, 40.0, dt);
                    f.fold = toward(f.fold, 0.0, 30.0, dt);
                }
            }
            self.feet[i] = f;
        }
    }

    /// Head and neck, moved like something with weight.
    fn carry(&mut self, dt: f32, want: &Intent, ground: &impl Fn(Vec2) -> f32) {
        let run = (self.gait - 1.0).max(0.0);
        let easy = [
            0.22 + 0.22 * run,
            0.10 + 0.05 * run,
            -0.22 - 0.12 * run,
            0.0,
        ];
        let to = match want.head {
            Head::Easy => easy,
            Head::Up => [-0.06, -0.05, 0.06, 0.0],
            Head::Ground => {
                let (mut lo, mut hi) = (0.0, 1.25);
                for _ in 0..14 {
                    let r = 0.5 * (lo + hi);
                    let m = self.mouth(Self::reach(r));
                    if m.y > ground(vec2(m.x, m.z)) + 0.012 {
                        lo = r
                    } else {
                        hi = r
                    }
                }
                Self::reach(lo)
            }
            Head::Look(p) => {
                let d = Quat::from_rotation_y(-self.yaw) * (p - self.at)
                    - vec3(0.0, self.plan.hip * 1.4, 0.4);
                let side = d.x.atan2(d.z).clamp(-2.0, 2.0);
                let up = (d.y / d.length().max(0.1)).asin().clamp(-0.7, 0.6);
                [-0.06, -0.05, 0.06 - up, side]
            }
        };
        let quick = 5.5 + 7.0 * want.alarm;
        for ((x, v), to) in self.neck.iter_mut().zip(to) {
            // A spring that never swings past.
            let a = quick * quick * (to - *x) - 2.0 * quick * *v;
            *v += a * dt;
            *x += *v * dt;
        }
    }

    /// The bends of a neck that goes all the way down.
    fn reach(r: f32) -> [f32; 4] {
        [1.40 * r, 0.66 * r, -1.12 * r, 0.0]
    }

    fn mouth(&self, neck: [f32; 4]) -> Vec3 {
        let mut pose = vec![(Quat::IDENTITY, Vec3::ZERO); self.plan.bones.len()];
        self.trunk(&mut pose);
        self.head(&mut pose, neck);
        let (turn, start) = pose[bone::HEAD];
        start + turn * (self.plan.mouth - self.plan.bones[bone::HEAD].head)
    }

    /// How far the body must sink for every standing leg to reach its foot.
    fn short(&self) -> f32 {
        let mut need = 0.0f32;
        for (leg, f) in self.plan.legs.iter().zip(&self.feet) {
            if f.air.is_some() {
                continue;
            }
            let b = &self.plan.bones;
            let top = b[leg.upper].head;
            let p = flat(self.yaw, top.x, top.z) + vec2(self.at.x, self.at.z);
            let reach = [leg.upper, leg.lower, leg.cannon]
                .iter()
                .map(|&i| b[i].head.distance(b[i].tail))
                .sum::<f32>()
                * 0.965
                + b[leg.foot].head.y;
            let out = p.distance(vec2(f.toe.x, f.toe.z)) * if leg.front { 0.72 } else { 0.9 };
            let can = f.toe.y + (reach * reach - out * out).max(0.0).sqrt();
            need = need.max(self.at.y + top.y - can);
        }
        need.clamp(0.0, 0.3 * self.plan.hip)
    }

    fn joint(&self, pose: &mut [Joint], id: usize, bend: Quat) {
        let b = &self.plan.bones;
        let up = b[id].parent.unwrap_or(id);
        let (turn, start) = pose[up];
        pose[id] = (turn * bend, start + turn * (b[id].head - b[up].head));
    }

    fn trunk(&self, pose: &mut [Joint]) {
        let h = self.plan.hip;
        let (g, ph) = (self.gait, self.phase);
        let go = (self.speed / (0.6 * h)).min(1.0);
        let duty = between(|i| DUTY[i], g);
        let weight = |i: f32| (1.0 - (g - i).abs()).max(0.0) * go;
        let (walk, trot, run) = (weight(0.0), weight(1.0), weight(2.0));
        let wave = |k: f32, at: f32| (TAU * (k * ph - at)).cos();
        // Lowest when the legs are loaded, highest in the air.
        let bob = -0.010 * walk * wave(2.0, duty)
            - 0.026 * trot * wave(2.0, duty)
            - 0.040 * run * wave(2.0, 0.30);
        let rock = 0.012 * walk * wave(2.0, 0.1) - 0.085 * run * wave(1.0, 0.17);
        let sway = 0.020 * walk * wave(1.0, 0.32);
        let arch = 0.02 + 0.24 * run * wave(1.0, 0.95) + 0.03 * run;
        let breath = 0.004 * (self.time * (1.6 + 2.5 * self.gait)).sin();

        let turn = Quat::from_rotation_y(self.yaw)
            * Quat::from_rotation_x(self.pitch + rock + 0.13 * self.bow)
            * Quat::from_rotation_z(self.lean + sway * 0.8);
        let pivot = vec3(0.0, 0.0, 0.0);
        let mid = vec3(0.0, 0.85 * h, -0.05 * h);
        let lift = vec3(0.0, (bob - 0.045 * self.bow) * h - self.drop, 0.0);
        let still = Quat::from_rotation_y(self.yaw) * Quat::from_rotation_x(self.pitch);
        let place = |p: Vec3| self.at + lift + still * (mid - pivot) + turn * (p - mid);
        let b = &self.plan.bones;
        // The loin leads: chest and pelvis bend away from it.
        pose[bone::LOIN] = (turn, place(b[bone::LOIN].head));
        let hips = Quat::from_rotation_x(-arch)
            * Quat::from_rotation_y(sway * 1.5)
            * Quat::from_rotation_z(sway * 1.6);
        pose[bone::PELVIS] = (turn * hips, place(b[bone::PELVIS].head));
        self.joint(
            pose,
            bone::CHEST,
            Quat::from_rotation_x(arch * 0.55 + breath) * Quat::from_rotation_y(-sway),
        );
    }

    fn head(&self, pose: &mut [Joint], n: [f32; 4]) {
        let go = (self.speed / (0.6 * self.plan.hip)).min(1.0);
        let walk = (1.0 - self.gait).max(0.0) * go;
        let run = (self.gait - 1.0).max(0.0) * go;
        let nod = 0.045 * walk * (TAU * (2.0 * self.phase - 0.35)).cos()
            + 0.10 * run * (TAU * (self.phase - 0.20)).cos();
        let bend = |down: f32, side: f32| Quat::from_rotation_y(side) * Quat::from_rotation_x(down);
        self.joint(pose, bone::NECK, bend(n[0] + nod, n[3] * 0.34));
        self.joint(pose, bone::NAPE, bend(n[1], n[3] * 0.30));
        self.joint(pose, bone::HEAD, bend(n[2] - nod, n[3] * 0.36));
    }

    /// Every bone: its turn, and where it starts. See [`crate::Body::posed`].
    pub fn pose(&self) -> Vec<(Quat, Vec3)> {
        let mut pose = vec![(Quat::IDENTITY, Vec3::ZERO); self.plan.bones.len()];
        self.trunk(&mut pose);
        self.head(&mut pose, self.neck.map(|n| n.0));
        for (id, side) in [(bone::EAR_L, 1.0f32), (bone::EAR_R, -1.0)] {
            // Ears turn on their own, one at a time, and lie back in a run.
            let beat = self.time * 0.45 + side * 0.23 + self.plan.seed as f32 * 0.37;
            let own = dice(
                self.plan.seed,
                beat.floor() as i64 as u64 + if side > 0.0 { 500 } else { 900 },
            );
            let flick = (beat.fract() * 7.0).min(1.0) * ((1.0 - beat.fract()) * 7.0).min(1.0);
            let turned = side * (0.55 * (own - 0.35) * flick + 0.25) * (1.0 - self.alarm);
            let back = -0.55 * (self.gait - 1.0).max(0.0);
            self.joint(
                &mut pose,
                id,
                Quat::from_rotation_x(back)
                    * Quat::from_rotation_y(turned)
                    * Quat::from_rotation_z(-side * 0.35 * (1.0 - self.alarm)),
            );
        }
        // The tail hangs and flicks; in alarm it goes up like a flag.
        let beat = self.time * 0.31 + self.plan.seed as f32 * 0.61;
        let flick = (1.0 - (beat.fract() * 6.0 - 1.0).abs()).max(0.0) * (self.time * 26.0).sin();
        let wag = 0.35 * flick * (1.0 - self.alarm) + 0.3 * self.alarm * (TAU * self.phase).sin();
        self.joint(
            &mut pose,
            bone::TAIL,
            Quat::from_rotation_z(wag) * Quat::from_rotation_x(0.05 + 2.2 * self.alarm),
        );
        for i in 0..4 {
            self.leg(&mut pose, i);
        }
        pose
    }

    fn leg(&self, pose: &mut [Joint], i: usize) {
        let b = &self.plan.bones;
        let leg = self.plan.legs[i];
        let foot = &self.feet[i];
        let hoof = Quat::from_rotation_y(self.yaw) * Quat::from_rotation_x(foot.roll);
        let ankle = foot.toe - hoof * (b[leg.foot].tail - b[leg.foot].head);

        if let Some(blade) = leg.blade {
            // The shoulder blade swings with the leg, which is half the stride.
            let (turn, start) = pose[bone::CHEST];
            let top = start + turn * (b[blade].head - b[bone::CHEST].head);
            let to = turn.inverse() * (ankle - top);
            let rest = b[leg.foot].head - b[blade].head;
            let swing = to.z.atan2(-to.y) - rest.z.atan2(-rest.y);
            self.joint(
                pose,
                blade,
                Quat::from_rotation_x(-0.42 * swing.clamp(-0.8, 0.8)),
            );
        }
        self.joint(pose, leg.upper, Quat::IDENTITY);
        let start = pose[leg.upper].1;
        let base = pose[if leg.front { bone::CHEST } else { bone::PELVIS }].0;
        let to = base.inverse() * (ankle - start);

        // The joints fold together, as the tendons make them do.
        let chain = [leg.upper, leg.lower, leg.cannon];
        let folds = |u: f32| {
            if leg.front {
                [0.0, -u, -u + foot.fold + 0.10 * u.max(0.0)]
            } else {
                [0.0, u, u - 0.92 * u]
            }
        };
        let end = |u: f32| -> Vec3 {
            chain
                .iter()
                .zip(folds(u))
                .map(|(&k, a)| Quat::from_rotation_x(a) * (b[k].tail - b[k].head))
                .sum()
        };
        let far = to.length();
        let (mut lo, mut hi) = (if leg.front { -0.75 } else { -0.55 }, 1.9);
        for _ in 0..22 {
            let u = 0.5 * (lo + hi);
            if end(u).length() > far {
                lo = u
            } else {
                hi = u
            }
        }
        let u = 0.5 * (lo + hi);
        let w = end(u);
        let to = to * (w.length() / far.max(1e-4));
        // Swing the whole leg fore and aft, then out to the side.
        let depth = vec2(w.y, w.z).length();
        let z = to.z.clamp(-depth * 0.999, depth * 0.999);
        let y = -(depth * depth - z * z).sqrt();
        let swing = z.atan2(y) - w.z.atan2(w.y);
        let side = to.y.atan2(to.x) - y.atan2(w.x);
        let whole = base * Quat::from_rotation_z(side) * Quat::from_rotation_x(swing);
        let mut at = start;
        for (&k, a) in chain.iter().zip(folds(u)) {
            let turn = whole * Quat::from_rotation_x(a);
            pose[k] = (turn, at);
            at += turn * (b[k].tail - b[k].head);
        }
        pose[leg.foot] = (hoof, at);
    }
}
