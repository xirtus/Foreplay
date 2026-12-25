//! How an animal stands, walks, trots, gallops, looks about and grazes.
//!
//! Speed and size choose the gait, as they do for real animals: the Froude
//! number says when a walk stops paying. A foot on the ground stays where it
//! is, and the leg above it bends to reach it. In the air it swings to where
//! the body will need it next.

use crate::plan::{Gait, Leg, Plan, bone, dice};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use foreplay_motion::animal::graze::{Grazer, Grazes};
use foreplay_motion::animal::land::Way;
use foreplay_motion::animal::rest::{Lies, Rest};
use std::f32::consts::{PI, TAU};

/// What the head is doing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Head {
    /// Carried low and easy, the way it walks when nothing is wrong.
    Easy,
    /// High, ears forward: something moved.
    Up,
    /// Lips to the ground, to drink or to smell.
    Ground,
    /// Cropping grass, bite after bite. See [`Walker::moves_on`].
    Graze,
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
    /// How hard its leg pushes, and how hard it swings.
    hold: f32,
    swing: f32,
}

/// One moving animal.
#[derive(Clone, Debug)]
pub struct Walker {
    plan: Plan,
    /// How long its strides are and how its body leads.
    way: Option<Way>,
    /// The ground under the middle of the animal.
    pub at: Vec3,
    pub yaw: f32,
    pub speed: f32,
    /// 0..1 through the stride.
    pub phase: f32,
    /// Which of [`Plan::gaits`], and between two while it changes.
    pub gait: f32,
    feet: [Foot; 4],
    /// Bends of neck, nape and head, then the turn, each with its speed.
    neck: [(f32, f32); 4],
    pitch: f32,
    drop: f32,
    lean: f32,
    /// How far the trunk is bent into its turn, and how fast it speeds up.
    /// The bend has weight: the last number is where it is on its way to.
    curl: [f32; 2],
    push: f32,
    /// How far the shoulders are let down to reach the ground.
    bow: f32,
    alarm: f32,
    /// Whether it wants to lie, how far it is down, and how high its breastbone
    /// is when it stands.
    rests: bool,
    rest: Rest,
    lies: &'static Lies,
    grazes: &'static Grazes,
    grazer: Grazer,
    /// Whether its folded feet were set out ahead for getting up.
    set: bool,
    keel: f32,
    /// Bones of a heavy tail, and how low the middle of each may come.
    tail: Vec<(usize, f32)>,
    /// Where long hair blows, with its speed.
    stream: (Vec3, Vec3),
    time: f32,
}

/// An animal in the middle of a movement.
#[derive(Clone, Debug)]
pub struct Pose {
    /// Every bone: its turn, and where it starts.
    pub joints: Vec<(Quat, Vec3)>,
    /// How far the end of a loose lock is blown from where it would hang.
    pub stream: Vec3,
    /// How hard the muscles work.
    pub effort: Effort,
}

/// How hard an animal works, 0 slack to 1 all it has.
#[derive(Clone, Copy, Debug, Default)]
pub struct Effort {
    /// The muscles that carry it and push it on, by leg.
    pub hold: [f32; 4],
    /// The muscles that bring the leg forward, by leg.
    pub swing: [f32; 4],
    pub back: f32,
    pub neck: f32,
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
                hold: 0.2,
                swing: 0.0,
            }
        });
        let keel = plan
            .flesh
            .iter()
            .filter(|f| f.bone == bone::CHEST)
            .map(|f| (f.a.y - f.ra).min(f.b.y - f.rb))
            .fold(0.7 * plan.hip, f32::min);
        let tail = crate::croc_body::drags(plan);
        let lies = crate::ways::lies(plan.name);
        let grazes = crate::ways::grazes(plan.name);
        let mut plan = plan.clone();
        plan.flesh.clear();
        plan.antlers.clear();
        Self {
            way: crate::ways::of(plan.name),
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
            curl: [0.0; 2],
            push: 0.0,
            bow: 0.0,
            alarm: 0.0,
            rests: false,
            rest: Rest::default(),
            lies,
            grazes,
            grazer: Grazer::new(yaw.to_bits() ^ at.x.to_bits() ^ 0x5bd1_e995),
            set: false,
            keel,
            tail,
            stream: (Vec3::ZERO, Vec3::ZERO),
            time: 0.0,
        }
    }

    /// A value between the gait it leaves and the one it takes.
    fn between(&self, of: impl Fn(&Gait) -> f32) -> f32 {
        let g = &self.plan.gaits;
        let i = (self.gait as usize).min(g.len() - 2);
        of(&g[i]) + (of(&g[i + 1]) - of(&g[i])) * (self.gait - i as f32)
    }

    /// Speed as its legs feel it: 1 is what a fall from its hips would give.
    fn pace(&self) -> f32 {
        self.speed / (9.81 * self.plan.hip).sqrt()
    }

    /// Length of one stride at this speed.
    pub fn stride(&self) -> f32 {
        let h = self.plan.hip;
        if let Some(way) = &self.way {
            return h * way.stride(self.pace());
        }
        let froude = self.speed * self.speed / (9.81 * h);
        (2.4 * h * froude.powf(0.34)).max(0.55 * h) * self.between(|g| g.stride)
    }

    /// How far a start tips its nose up, in radians; a stop tips it down.
    fn tips(&self) -> f32 {
        self.way.map_or(0.0, |w| w.squats) * self.push
    }

    /// How far a body with this much weight bends into a turn, in radians.
    fn bent(&self, turn: f32) -> f32 {
        let h = self.plan.hip;
        let bent = 1.2 * h * turn / self.speed.hypot(0.5 * (9.81 * h).sqrt());
        self.way.map_or(0.0, |w| w.bends) * bent.tanh()
    }

    /// Let it lie down, or get up again. It gets up by itself before it goes
    /// anywhere, and stands still until it is up.
    pub fn rest(&mut self, rests: bool) {
        self.rests = rests;
    }

    /// 0 on its feet, 1 lying on its breastbone with its legs under it.
    pub fn down(&self) -> f32 {
        self.rest.down()
    }

    /// Put it down where it has been lying for a while.
    pub fn settle(&mut self) {
        self.rests = true;
        self.rest = Rest::settled();
    }

    /// Whether it has cropped what is before it and wants to take a step on.
    /// Give it a slow `speed` while this is so; its head may stay down.
    pub fn moves_on(&self) -> bool {
        self.grazer.on()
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
    /// Puts it somewhere else in the middle of its movement, turned by `turn` about the upright.
    pub fn bring(&mut self, to: Vec3, turn: f32) {
        let was = self.at;
        let q = Quat::from_rotation_y(turn);
        for f in &mut self.feet {
            f.toe = to + q * (f.toe - was);
            f.from = to + q * (f.from - was);
        }
        self.at = to;
        self.yaw += turn;
    }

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
        // Down takes its time; up goes as fast as it has to.
        let lie = self.rests && self.speed < 0.05 * h;
        let hurry = want.alarm.max(want.speed / (9.81 * h).sqrt()).min(1.0);
        let was = self.rest.ends[1];
        self.rest.step(dt, self.lies, lie, h, hurry);
        if self.rest.ends == [1.0; 2] {
            self.set = true;
            // Folded, its feet are where it will put them: out ahead.
            for (leg, f) in self.plan.legs.iter().zip(&mut self.feet) {
                let home = self.plan.bones[leg.foot].tail;
                let p = flat(self.yaw, home.x, home.z + self.lies.ahead * h);
                f.toe = self.at + vec3(p.x, 0.0, p.y);
                f.toe.y = ground(vec2(f.toe.x, f.toe.z));
                f.air = None;
            }
        } else if self.set {
            // The body comes over them as the hind end gets up.
            let p = flat(self.yaw, 0.0, (was - self.rest.ends[1]) * self.lies.ahead * h);
            self.at += vec3(p.x, 0.0, p.y);
            self.set = self.down() > 0.0;
        }
        let mut want = *want;
        if self.rests || self.down() > 0.0 {
            (want.speed, want.turn) = (0.0, 0.0);
        }
        want.speed = want.speed.min(self.plan.top());
        let want = &want;
        let hurry = 2.5 + 5.0 * want.alarm;
        let was = self.speed;
        self.speed += (want.speed - self.speed).clamp(-hurry * 1.4 * dt, hurry * dt);
        let gain = (self.speed - was) / (9.81 * dt.max(1e-6));
        self.yaw += want.turn * dt;
        let way = flat(self.yaw, 0.0, 1.0);
        self.at += vec3(way.x, 0.0, way.y) * self.speed * dt;
        self.alarm = toward(self.alarm, want.alarm, 6.0, dt);

        let froude = self.speed * self.speed / (9.81 * h);
        // It changes up when the next gait pays, and back a little later.
        let now = self.gait.round() as usize;
        let gaits = &self.plan.gaits;
        let gait = if gaits.get(now + 1).is_some_and(|g| froude > g.from) {
            now + 1
        } else if froude < gaits[now].from * 0.73 {
            now - 1
        } else {
            now
        } as f32;
        let rate = self.speed / self.stride();
        self.gait += (gait - self.gait).clamp(-1.6 * rate * dt, 1.6 * rate * dt);
        let moving = self.speed > 0.094 * h;
        if moving {
            self.phase = (self.phase + rate * dt).fract();
        }
        self.walk(dt, rate, moving, want.turn, &ground);

        // The body follows the ground under the feet.
        let high = |z: f32| {
            let p = flat(self.yaw, 0.0, z) + vec2(self.at.x, self.at.z);
            ground(p)
        };
        let (fore, hind) = (0.30 * h / 0.85, -0.50 * h / 0.85);
        // A small body answers sooner, as its stride does.
        let quick = (0.85 / h).max(1.0).sqrt();
        let slope = ((high(fore) - high(hind)) / (fore - hind)).atan();
        self.pitch = toward(self.pitch, -slope * 0.85, 7.0 * quick, dt);
        self.at.y = toward(self.at.y, (high(fore) + high(hind)) * 0.5, 9.0 * quick, dt);
        self.lean = toward(
            self.lean,
            (-want.turn * self.speed / 9.81).clamp(-0.3, 0.3),
            5.0 * quick,
            dt,
        );
        self.push = toward(self.push, gain, 7.0 * quick, dt);
        self.curl[1] = toward(self.curl[1], self.bent(want.turn), 4.0 * quick, dt);
        self.curl[0] = toward(self.curl[0], self.curl[1], 4.0 * quick, dt);
        // Down as soon as a leg needs it; up again without haste when it goes slow.
        let need = self.short();
        let rises = if need < self.drop { (self.speed / (0.8 * h)).clamp(0.2, 1.0) } else { 1.0 };
        self.drop = toward(self.drop, need, 32.0 * rises * quick, dt);
        let bow = if matches!(want.head, Head::Ground | Head::Graze) {
            self.plan.bow
        } else {
            0.0
        };
        self.bow = toward(self.bow, bow, 3.5, dt);
        let crops = want.head == Head::Graze && self.down() == 0.0;
        self.grazer.step(dt, self.grazes, crops, self.speed * dt / h);
        self.carry(dt, want, &ground);

        // Long hair trails behind the speed, and swings against every stride.
        let bob =
            self.between(|g| g.bob[0] * (TAU * g.bob[1] * (self.phase - g.bob[2] - 0.12)).cos());
        let go = 1.0 - (-0.16 * self.speed).exp();
        let gust = (self.time * 1.3).sin() * 0.018 + (self.time * 3.1).sin() * 0.009;
        let to = vec3(-way.x, 0.55, -way.y) * go * 0.42 * h
            + vec3(way.y, 0.0, -way.x) * gust
            + Vec3::Y * bob * (rate * 1.4).min(3.0) * h;
        let (x, v) = &mut self.stream;
        *v += (110.0 * (to - *x) - 11.0 * *v) * dt;
        *x += *v * dt;
    }

    fn walk(&mut self, dt: f32, rate: f32, moving: bool, turn: f32, ground: &impl Fn(Vec2) -> f32) {
        let h = self.plan.hip;
        let quick = (0.85 / h).max(1.0).sqrt();
        let mut duty = match &self.way {
            Some(way) => way.stands(self.pace()),
            None => self.between(|g| g.duty),
        };
        if self.plan.paws.is_some() && moving {
            // No stance is longer than the front legs reach ahead and back.
            let b = &self.plan.bones;
            let leg = self.plan.legs[0];
            let all: f32 = [leg.upper, leg.lower, leg.cannon]
                .iter()
                .map(|&k| b[k].head.distance(b[k].tail))
                .sum();
            let high = 0.93 * (b[leg.upper].head.y - b[leg.foot].head.y);
            let far = 0.85 * (all * all - high * high).max(0.0).sqrt();
            duty = duty.min(2.0 * far * rate / self.speed).max(0.85 * duty);
        }
        let lift = self.between(|g| g.lift) * h;
        // Faster, it pushes off further over the tip of the hoof.
        let push = (0.55 + 0.45 * self.gait.min(1.0)) * self.between(|g| g.tip);
        let tip = 0.4 + 0.6 * self.between(|g| g.tip);
        let any_up = self.feet.iter().any(|f| f.air.is_some());
        let mut free = !any_up;
        for i in 0..4 {
            let mut home = self.plan.bones[self.plan.legs[i].foot].tail;
            if i >= 2 && matches!(self.plan.skin.wild, Some(crate::wild_coat::Wild::Cat(_))) {
                // A cat stands with its hocks behind it, and walks with its
                // hind feet under its hips.
                home.z += 0.12 * h * (self.speed / (0.6 * h)).min(1.0);
            }
            let lands = self.between(|g| g.lands[i]);
            let part = (self.phase - lands).rem_euclid(1.0);
            let mut f = self.feet[i];
            // Where the foot belongs `ahead` of here, and `soon` along the turn.
            let turn = if self.way.is_some() { turn } else { 0.0 };
            let under = |ahead: f32, soon: f32| {
                let p = flat(self.yaw + turn * soon, home.x, home.z)
                    + flat(self.yaw + 0.5 * turn * soon, 0.0, ahead)
                    + vec2(self.at.x, self.at.z);
                vec3(p.x, ground(p), p.y)
            };
            let was = f.air;
            let ahead = [0.13, -0.05, 0.0, 0.0][i] * h * self.bow.min(1.2);
            let mut land = under(ahead, 0.0);
            if moving {
                f.air = (part >= duty).then(|| (part - duty) / (1.0 - duty));
                // Halfway through its next stance the foot is under the body.
                let left = f.air.map_or(0.0, |s| (1.0 - s) * (1.0 - duty) / rate);
                let soon = left + 0.5 * duty / rate;
                land = under(self.speed * soon, soon);
            } else if let Some(s) = f.air {
                f.air = Some(s + dt / (0.37 * h.sqrt())).filter(|&s| s < 1.0);
            } else if free && self.rest.down() == 0.0 && f.toe.distance(land) > 0.05 * h {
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
                    let roll = push * (1.0 - s).powi(3)
                        + (1.1 + 0.9 * k) * bow * (1.0 - 0.6 * s) * tip
                        - 0.12 * s;
                    // A paw is soft: it hangs from the wrist and folds half as far.
                    let (roll, rate) = match self.plan.paws.is_some() {
                        true => (0.5 * roll, 30.0),
                        // Short legs fold little, or the knee is above the hip.
                        false if !self.tail.is_empty() => (0.42 * roll, 30.0),
                        false => (roll, 60.0),
                    };
                    f.roll = toward(f.roll, roll, rate * quick, dt);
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
                        (PI * (part / duty).min(1.0)).sin() * 0.10 * self.gait.min(2.0)
                    } else {
                        0.0
                    };
                    f.roll = toward(f.roll, push * off * off - load, 60.0 * quick, dt);
                }
            }
            // Faster means more weight on each foot for less time.
            let hard = 0.35 + 0.65 * (self.gait / 2.0).min(1.0);
            let (hold, swing) = match f.air {
                None if moving => ((PI * (part / duty).min(1.0)).sin() * hard + 0.1, 0.0),
                None => (0.2, 0.0),
                Some(s) => (0.0, (PI * s.min(1.0)).sin() * hard),
            };
            f.hold = toward(f.hold, hold, 22.0 * quick, dt);
            f.swing = toward(f.swing, swing, 22.0 * quick, dt);
            self.feet[i] = f;
        }
    }

    /// Head and neck, moved like something with weight.
    fn carry(&mut self, dt: f32, want: &Intent, ground: &impl Fn(Vec2) -> f32) {
        let run = self.between(|g| g.rush);
        let (easy, high) = (self.plan.easy, self.plan.high);
        let easy = [
            easy[0] + 0.22 * run,
            easy[1] + 0.05 * run,
            easy[2] - 0.12 * run,
            0.0,
        ];
        // It looks where it is going before its body gets there.
        let lead = self.bent(want.turn) * 1.3;
        let mut to = match want.head {
            // On its belly it lays its jaw on the ground.
            Head::Easy if self.down() > 0.5 && !self.tail.is_empty() => self.reach(self.low(ground)),
            Head::Easy => easy,
            Head::Up => [high[0], high[1], high[2], 0.0],
            Head::Ground | Head::Graze => self.reach(self.low(ground)),
            Head::Look(p) => {
                let d = Quat::from_rotation_y(-self.yaw) * (p - self.at)
                    - vec3(0.0, 1.4, 0.47) * self.plan.hip;
                let side = d.x.atan2(d.z).clamp(-2.0, 2.0);
                let up = (d.y / d.length().max(0.1)).asin().clamp(-0.7, 0.6);
                [high[0], high[1], high[2] - up, side]
            }
        };
        if matches!(want.head, Head::Easy | Head::Up) {
            to[3] += lead;
            // The head stays level while the body tips under it.
            to[1] += 0.6 * self.tips();
        }
        // The head goes down and ahead to help the hind end up.
        let throw = self.rest.throw(self.lies);
        for (to, low) in to.iter_mut().zip(self.reach(0.55)) {
            *to += (low - *to) * throw;
        }
        let quick = (5.5 + 7.0 * want.alarm) / (self.plan.hip / 0.85).sqrt();
        for ((x, v), to) in self.neck.iter_mut().zip(to) {
            // A spring that never swings past.
            let a = quick * quick * (to - *x) - 2.0 * quick * *v;
            *v += a * dt;
            *x += *v * dt;
        }
    }

    /// How far the neck has to go for the mouth to be at the ground.
    fn low(&self, ground: &impl Fn(Vec2) -> f32) -> f32 {
        let (mut lo, mut hi) = (0.0, 1.25);
        for _ in 0..14 {
            let r = 0.5 * (lo + hi);
            let mut neck = self.reach(r);
            neck[3] = self.grazer.side();
            let m = self.mouth(neck);
            if m.y > ground(vec2(m.x, m.z)) + 0.014 * self.plan.hip + 0.035 * self.plan.hip * self.grazer.side().abs().min(0.2) / 0.2 {
                lo = r
            } else {
                hi = r
            }
        }
        lo
    }

    /// The bends of a neck that goes all the way down.
    fn reach(&self, r: f32) -> [f32; 4] {
        let g = self.plan.graze;
        [g[0] * r, g[1] * r, g[2] * r, 0.0]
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
            // On its sole, a leg reaches for the ankle, behind the toes.
            let (last, toe) = if leg.sole {
                let back = flat(self.yaw, 0.0, b[leg.foot].tail.z - b[leg.cannon].head.z);
                (leg.cannon, vec2(f.toe.x, f.toe.z) - back)
            } else {
                (leg.foot, vec2(f.toe.x, f.toe.z))
            };
            let bones = [leg.upper, leg.lower, leg.cannon];
            let reach = bones[..if leg.sole { 2 } else { 3 }]
                .iter()
                .map(|&i| b[i].head.distance(b[i].tail))
                .sum::<f32>()
                * if leg.sole { 0.93 } else { 0.965 }
                + b[last].head.y;
            let out = p.distance(toe) * if leg.front { 0.72 } else { 0.9 };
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
        let ph = self.phase;
        let go = (self.speed / (0.6 * h)).min(1.0);
        let wave = |k: f32, at: f32| (TAU * k * (ph - at)).cos();
        // Lowest when the legs are loaded, highest in the air.
        let bob = -go * self.between(|g| g.bob[0] * wave(g.bob[1], g.bob[2]));
        let rock = -go * self.between(|g| g.rock[0] * wave(g.rock[1], g.rock[2]));
        let sway = go * self.between(|g| g.sway) * wave(1.0, 0.32);
        let arch = 0.02 + go * self.between(|g| g.arch[0] * (wave(1.0, g.arch[1]) + 0.12));
        let breath = 0.004 * (self.time * (1.6 + 2.0 * self.gait)).sin();

        let [fore, hind] = self.rest.ends;
        let kneel = ((fore - hind) * self.keel / (0.95 * h)).atan();
        let turn = Quat::from_rotation_y(self.yaw)
            * Quat::from_rotation_x(self.pitch + rock - self.tips() + 0.13 * self.bow + kneel)
            * Quat::from_rotation_z(self.lean + sway * 0.8);
        let pivot = vec3(0.0, 0.0, 0.0);
        let mid = vec3(0.0, 0.85 * h, -0.05 * h);
        let lift = vec3(0.0, (bob - 0.045 * self.bow) * h - self.drop, 0.0)
            - Vec3::Y * (0.5 * (fore + hind) * (self.keel - 0.012 * h));
        let still = Quat::from_rotation_y(self.yaw) * Quat::from_rotation_x(self.pitch);
        let place = |p: Vec3| self.at + lift + still * (mid - pivot) + turn * (p - mid);
        let b = &self.plan.bones;
        // The loin leads: chest and pelvis bend away from it.
        pose[bone::LOIN] = (turn, place(b[bone::LOIN].head));
        let hips = Quat::from_rotation_x(-arch)
            * Quat::from_rotation_y(sway * 1.5 - 0.45 * self.curl[0])
            * Quat::from_rotation_z(sway * 1.6);
        pose[bone::PELVIS] = (turn * hips, place(b[bone::PELVIS].head));
        self.joint(
            pose,
            bone::CHEST,
            Quat::from_rotation_x(arch * 0.55 + breath)
                * Quat::from_rotation_y(0.55 * self.curl[0] - sway),
        );
    }

    fn head(&self, pose: &mut [Joint], n: [f32; 4]) {
        let go = (self.speed / (0.6 * self.plan.hip)).min(1.0);
        let walk = (1.0 - self.gait).max(0.0) * go;
        let run = self.between(|g| g.rush) * go;
        let nod = 0.045 * walk * (TAU * (2.0 * self.phase - 0.35)).cos()
            + 0.10 * run * (TAU * (self.phase - 0.20)).cos();
        let bend = |down: f32, side: f32| Quat::from_rotation_y(side) * Quat::from_rotation_x(down);
        self.joint(pose, bone::NECK, bend(n[0] + nod, n[3] * 0.34));
        self.joint(pose, bone::NAPE, bend(n[1], n[3] * 0.30));
        self.joint(pose, bone::HEAD, bend(n[2] - nod, n[3] * 0.36));
    }

    /// The animal as it is now. See [`crate::Body::posed`].
    pub fn pose(&self) -> Pose {
        let mut pose = vec![(Quat::IDENTITY, Vec3::ZERO); self.plan.bones.len()];
        self.trunk(&mut pose);
        let mut neck = self.neck.map(|n| n.0);
        // The next tuft, and the pluck that tears it off.
        let pluck = self.grazer.pluck();
        neck[0] -= 0.045 * pluck;
        neck[2] -= 0.120 * pluck;
        neck[3] += self.grazer.side();
        self.head(&mut pose, neck);
        for (id, side) in [(bone::EAR_L, 1.0f32), (bone::EAR_R, -1.0)] {
            // Ears turn on their own, one at a time, and lie back in a run.
            let beat = self.time * 0.45 + side * 0.23 + self.plan.seed as f32 * 0.37;
            let own = dice(
                self.plan.seed,
                beat.floor() as i64 as u64 + if side > 0.0 { 500 } else { 900 },
            );
            let flick = (beat.fract() * 7.0).min(1.0) * ((1.0 - beat.fract()) * 7.0).min(1.0);
            // A cat's were measured as they stand when it looks at something.
            let aside = if self.plan.masked().is_some() { 0.0 } else { 1.0 };
            let turned = side * (0.55 * (own - 0.35) * flick + 0.25 * aside) * (1.0 - self.alarm);
            let back = -0.55 * self.between(|g| g.rush);
            // At ease most ears hang out to the sides; a squirrel's and a hare's stand.
            let hang = match self.plan.name {
                "red squirrel" => 0.05,
                "snowshoe hare" => 0.10,
                _ => 0.35,
            };
            // An ear that hangs only swings.
            let free = if self.plan.skin.dog.is_some_and(|d| d.fold.is_some()) { 0.25 } else { 1.0 };
            let (turned, back) = (turned * free, back * free);
            self.joint(
                &mut pose,
                id,
                Quat::from_rotation_x(back)
                    * Quat::from_rotation_y(turned)
                    * Quat::from_rotation_z(-side * hang * free * aside * (1.0 - self.alarm)),
            );
        }
        // The tail hangs and flicks; in alarm it goes up like a flag.
        let beat = self.time * 0.31 + self.plan.seed as f32 * 0.61;
        let flick = (1.0 - (beat.fract() * 6.0 - 1.0).abs()).max(0.0) * (self.time * 26.0).sin();
        let wag = 0.35 * flick * (1.0 - self.alarm) + 0.3 * self.alarm * (TAU * self.phase).sin();
        self.joint(
            &mut pose,
            bone::TAIL,
            Quat::from_rotation_z(wag) * Quat::from_rotation_x(0.05 + self.plan.flag * self.alarm),
        );
        if !self.tail.is_empty() {
            self.drag(&mut pose);
        }
        // A long one swings from side to side in a slow wave that runs down it,
        // and in a run it stretches out behind.
        let long = self.plan.tail_bones();
        let count = long.len() as f32;
        let run = self.between(|g| g.rush).min(1.0);
        for (i, id) in long.enumerate().filter(|_| self.tail.is_empty()) {
            let t = (i as f32 + 1.0) / count;
            let swing =
                (self.time * 1.15 - 1.5 * t + self.plan.seed as f32).sin() * (0.05 + 0.09 * t);
            let curl = (self.time * 0.7 - 1.1 * t).sin() * 0.07 * t;
            let rest = self.plan.bones[id];
            let was = self.plan.bones[rest.parent.unwrap_or(id)];
            let fall = |b: crate::plan::Bone| (b.head.y - b.tail.y).atan2(b.head.z - b.tail.z);
            // Out of the bend it has at rest.
            // A trunk hangs whatever the pace.
            let level = if rest.parent.is_some_and(|p| p < bone::LEGS && p != bone::TAIL) || self.plan.name == "elephant" {
                0.0
            } else {
                run * 0.75 * (fall(was) - fall(rest))
            };
            self.joint(
                &mut pose,
                id,
                Quat::from_rotation_y(swing) * Quat::from_rotation_x(curl - level),
            );
        }
        for i in 0..4 {
            self.leg(&mut pose, i);
        }
        Pose {
            joints: pose,
            stream: self.stream.0,
            effort: Effort {
                hold: self.feet.map(|f| f.hold.min(1.0)),
                swing: self.feet.map(|f| f.swing.min(1.0)),
                back: 0.12 + 0.6 * self.between(|g| g.rush),
                neck: 0.15 + 0.3 * self.between(|g| g.rush) + 0.3 * self.alarm,
            },
        }
    }

    /// A heavy tail of many bones: it swings behind the hips, each part a
    /// little later than the one before it, and never sinks into the ground.
    fn drag(&self, pose: &mut [Joint]) {
        let b = &self.plan.bones;
        let go = (self.speed / (0.6 * self.plan.hip)).min(1.0);
        let body = Quat::from_rotation_y(self.yaw) * Quat::from_rotation_x(self.pitch);
        let up =
            |p: Vec3| p.y - (self.at.y - self.pitch.tan() * (body.inverse() * (p - self.at)).z);
        let slow = (self.time * 0.35 + self.plan.seed as f32).sin();
        for (k, &(id, least)) in self.tail.iter().enumerate() {
            let k = k as f32;
            let swing = go
                * (0.10 + 0.075 * k)
                * (1.0 - 0.5 * self.between(|g| g.rush))
                * (TAU * (self.phase - 0.32 - 0.11 * k)).cos();
            let turn = swing + (1.0 - go) * 0.035 * k * slow - 0.9 * k * self.lean;
            let parent = b[id].parent.unwrap_or(id);
            let (base, start) = pose[parent];
            let at = start + base * (b[id].head - b[parent].head);
            let bone = b[id].tail - b[id].head;
            let mut to = body * Quat::from_rotation_y(turn);
            // Held up as far as the hips are, and lifted off the ground.
            let tip = to * bone;
            let deep = least - up(at + tip);
            if deep > 0.0 {
                let long = bone.length();
                let high = (tip.y + deep).min(0.98 * long);
                let flat = vec3(tip.x, 0.0, tip.z).normalize() * (long * long - high * high).sqrt();
                to = Quat::from_rotation_arc(tip / long, (flat + Vec3::Y * high) / long) * to;
            }
            pose[id] = (to, at);
        }
    }

    fn leg(&self, pose: &mut [Joint], i: usize) {
        let b = &self.plan.bones;
        let leg = self.plan.legs[i];
        let foot = &self.feet[i];
        // A sole peels off the ground from the heel, over toes that stay.
        let bent = if leg.sole { 0.4 * foot.roll } else { foot.roll };
        let hoof = Quat::from_rotation_y(self.yaw) * Quat::from_rotation_x(bent);
        let knuckle = foot.toe - hoof * (b[leg.foot].tail - b[leg.foot].head);
        let heel = Quat::from_rotation_y(self.yaw) * Quat::from_rotation_x(foot.roll);
        let ankle = if leg.sole {
            knuckle - heel * (b[leg.cannon].tail - b[leg.cannon].head)
        } else {
            knuckle
        };

        // Seen from the top of the leg: how far it leans from where it stands,
        // and how much shorter it is.
        let of = if leg.front { bone::CHEST } else { bone::PELVIS };
        let base = pose[of];
        let top = leg.blade.unwrap_or(leg.upper);
        let high = base.1 + base.0 * (b[top].head - b[of].head);
        let to = base.0.inverse() * (ankle - high);
        let last = if leg.sole { leg.cannon } else { leg.foot };
        let rest = b[last].head - b[top].head;
        let turned = to.z.atan2(-to.y) - rest.z.atan2(-rest.y);
        let short = 1.0 - to.length() / rest.length();
        // Learned from real horses, and the same in every gait to two degrees:
        // the bones inside the body take half of the swing, and come up with
        // the folding leg. Those below only have to meet the hoof.
        let [half, up] = if leg.front {
            [0.54, 0.70]
        } else {
            [0.46, 0.43]
        };
        let ease = (half * turned + up * short).clamp(-0.75, 0.95);
        if let Some(blade) = leg.blade {
            // Lying, it has let go of its shoulder blades.
            let lets = 1.0 - self.rest.ends[usize::from(!leg.front)];
            self.joint(pose, blade, Quat::from_rotation_x(-ease * lets));
        }
        self.joint(pose, leg.upper, Quat::IDENTITY);
        let start = pose[leg.upper].1;
        let base = base.0;
        let to = base.inverse() * (ankle - start);

        // Bones only bend in the plane of the leg, which leans out to the side.
        let chain = [leg.upper, leg.lower, leg.cannon];
        let bones = chain.map(|k| b[k].tail - b[k].head);
        let used = if leg.sole { 2 } else { 3 };
        let wide: f32 = bones[..used].iter().map(|v| v.x).sum();
        let deep = -(to.x * to.x + to.y * to.y - wide * wide).max(1e-6).sqrt();
        let side = to.y.atan2(to.x) - deep.atan2(wide);
        let mut to = vec2(to.z, -deep);
        // Lean ahead from straight down, and length, in that plane.
        let [upper, lower, cannon] = bones.map(|v| (v.z.atan2(-v.y), vec2(v.z, v.y).length()));
        let along = |(lean, long): (f32, f32)| vec2(lean.sin(), lean.cos()) * long;
        let left = |to: Vec2, t: f32| to - along((upper.0 + t, upper.1));
        // The two bones below straighten softly, never with a snap, and the upper
        // bone goes further along for the rest. Under weight the knee of a front
        // leg locks, so there the upper bone alone gives, like a spring.
        let reach = (lower.1 + cannon.1) * 0.9995;
        let aim = to.x.atan2(to.y) - upper.0;
        let off = |to: Vec2, t: f32| {
            let far = to.length();
            let cos = (upper.1 * upper.1 + far * far - t * t) / (2.0 * upper.1 * far);
            cos.clamp(-1.0, 1.0).acos()
        };
        let soft = 0.05;
        if self.plan.paws.is_some() && !leg.sole && !leg.front {
            // A hind leg left behind the body comes straight softly too.
            let (all, soft) = (upper.1 + reach, 0.02);
            let over = to.length() / all - 1.0 + soft;
            if over > 0.0 {
                to *= (1.0 - soft * (-over / soft).exp()) * all / to.length();
            }
        }
        let mut far = left(to, ease).length() / reach;
        let mut ease = ease;
        if self.plan.paws.is_some() && !leg.sole {
            // Above a paw the last bone is short. It bends this far, softly,
            // and the upper bone folds the leg for the rest.
            let cos = 0.9f32.cos();
            let least = (lower.1 * lower.1 + cannon.1 * cannon.1 + 2.0 * lower.1 * cannon.1 * cos)
                .sqrt()
                / reach;
            let give = 0.015;
            far = least
                + give
                    * ((far - least) / give)
                        .min(30.0)
                        .exp()
                        .ln_1p()
                        .max((far - least) / give);
            let wide = off(to, far * reach);
            // Elbows stay behind the line to the paw, knees ahead of it.
            ease = if leg.front { aim - wide } else { aim + wide };
        }
        if far > 1.0 - soft {
            let far = 1.0 - soft * (-(far - 1.0 + soft) / soft).exp();
            let wide = off(to, far * reach);
            ease = if ease < aim { aim - wide } else { aim + wide };
        }
        if leg.sole {
            // On its soles, two bones are all there is to meet the heel.
            // Nearly straight, they give a little and do not snap.
            let all = upper.1 + lower.1;
            let far = to.length() / all;
            let over = far - 1.0 + soft;
            let far = if over > 0.0 {
                1.0 - soft * (-over / soft).exp()
            } else {
                far
            };
            to *= far * all / to.length();
            let wide = off(to, lower.1);
            ease = if leg.front { aim - wide } else { aim + wide };
        } else if leg.front {
            // It breaks as the hoof leaves the ground and is straight again
            // before it lands, and an animal on its way down is on its knees.
            let slow = if self.plan.paws.is_some() { 0.4 } else { 0.25 };
            let up = foot
                .air
                .map_or(0.0, |s| (s / slow).min((1.0 - s) / slow).min(1.0));
            let locked = (1.0 - up * up * (3.0 - 2.0 * up)) * (1.0 - self.rest.ends[0]).powi(4);
            let mut to = to;
            if self.plan.paws.is_some() {
                // A leg stretched out for the ground comes straight softly.
                let (all, soft) = (upper.1 + reach, 0.02);
                let over = to.length() / all - 1.0 + soft;
                if over > 0.0 {
                    to *= (1.0 - soft * (-over / soft).exp()) * all / to.length();
                }
            }
            ease += (aim - off(to, reach) - ease) * locked;
        }
        let rest = left(to, ease);
        let far = rest
            .length()
            .clamp((lower.1 - cannon.1).abs() * 1.001 + 1e-5, reach);
        // The knee goes ahead of the line to the hoof, the hock behind it.
        let ahead = if leg.front { 1.0 } else { -1.0 };
        let cos = (lower.1 * lower.1 + far * far - cannon.1 * cannon.1) / (2.0 * lower.1 * far);
        let bend = if leg.sole {
            0.0
        } else {
            cos.clamp(-1.0, 1.0).acos()
        };
        let one = rest.x.atan2(rest.y) + ahead * bend;
        let knee = along((one, lower.1));
        let down = rest * (far / rest.length().max(1e-6)) - knee;
        let two = down.x.atan2(down.y);
        let whole = base * Quat::from_rotation_z(side);
        let mut at = start;
        for (k, (v, lean)) in chain
            .iter()
            .zip(bones.iter().zip([ease, one - lower.0, two - cannon.0]))
            .take(used)
        {
            let turn = whole * Quat::from_rotation_x(-lean);
            pose[*k] = (turn, at);
            at += turn * *v;
        }
        if leg.sole {
            pose[leg.cannon] = (heel, at);
            at += heel * (b[leg.cannon].tail - b[leg.cannon].head);
        }
        pose[leg.foot] = (hoof, at);
        let sunk = self.rest.ends[usize::from(!leg.front)];
        if sunk > 0.0 {
            self.fold(pose, leg, sunk);
        }
    }

    /// The leg on its way under the body: the front one folds back at the
    /// knee, the hind one lies forward along the belly.
    fn fold(&self, pose: &mut [Joint], leg: Leg, part: f32) {
        let b = &self.plan.bones;
        let h = self.plan.hip;
        let body = Quat::from_rotation_y(self.yaw) * Quat::from_rotation_x(self.pitch);
        let out = b[leg.upper].head.x.signum();
        let up =
            |p: Vec3| p.y - (self.at.y - self.pitch.tan() * (body.inverse() * (p - self.at)).z);
        // Which way each bone points, across and along the body, and how high
        // its far end lies.
        let lies = if !self.tail.is_empty() {
            crate::croc_body::sprawl(leg.front)
        } else if leg.front && self.plan.paws.is_some() {
            // On its elbows, paws ahead.
            [
                (0.10, -0.62, 0.130),
                (0.06, 1.0, 0.060),
                (0.04, 1.0, 0.040),
                (0.02, 1.0, 0.025),
            ]
        } else if leg.front {
            [
                (0.10, -0.62, 0.150),
                (0.10, 1.0, 0.052),
                (0.16, -1.0, 0.042),
                (0.10, -1.0, 0.022),
            ]
        } else {
            [
                (0.42, 0.80, 0.190),
                (0.10, -1.0, 0.060),
                (0.20, 1.0, 0.040),
                (0.05, 1.0, 0.020),
            ]
        };
        let chain = [leg.upper, leg.lower, leg.cannon, leg.foot];
        // How low the end of each may come: from where it stood to where it lies.
        let mut least = [0.0; 4];
        for (i, &k) in chain.iter().enumerate() {
            let stood = up(pose[k].1 + pose[k].0 * (b[k].tail - b[k].head));
            let lying = 0.9 * lies[i].2 * h;
            least[i] = stood.min(lying) + (lying - stood.min(lying)) * part;
        }
        // How a bone that starts here lies.
        let laid = |i: usize, at: Vec3| {
            let (x, z, high) = lies[i];
            let bone = b[chain[i]].tail - b[chain[i]].head;
            let long = bone.length();
            // As far down as it reaches, without a jolt where it cannot.
            let fall = (high * h - up(at)) / long;
            let fall = 0.97 * fall / (1.0 + fall.powi(8)).powf(0.125);
            let along = vec2(x * out, z).normalize() * (1.0 - fall * fall).sqrt();
            // Bend it as a joint does, about the axis across the body.
            let own = bone.z.atan2(-bone.y);
            let to = along.y.atan2(-fall);
            let bend = Quat::from_rotation_x(own - to);
            let bent = bend * bone / long;
            Quat::from_rotation_arc(bent, vec3(along.x, fall, along.y)) * bend
        };
        // A turn as three: how far ahead of straight down the bone points, how
        // far out, and how it is twisted. Between two of them it always goes
        // by way of down, as a leg does.
        let split = |i: usize, turn: Quat| {
            let to = turn * (b[chain[i]].tail - b[chain[i]].head).normalize();
            let (ahead, out) = (to.z.atan2(-to.y), to.x.clamp(-1.0, 1.0).asin());
            let way = Quat::from_rotation_x(-ahead) * Quat::from_rotation_z(out);
            (ahead, out, way.inverse() * turn)
        };
        // At first it only bends over the foot it stands on. A front leg with
        // a hoof is down on its knee long before the body is on the ground.
        let (from, to) = match (leg.front, self.plan.paws.is_some()) {
            (true, false) => (0.10, 0.62),
            _ => (0.10, 0.66),
        };
        let by = ease(((part - from) / (to - from)).clamp(0.0, 1.0));
        let mut at = pose[leg.upper].1;
        let start = at;
        let bones = chain.map(|k| b[k].tail - b[k].head);
        let mut turns = [Quat::IDENTITY; 4];
        for i in 0..4 {
            let from = split(i, body.inverse() * pose[chain[i]].0);
            let to = split(i, laid(i, at));
            turns[i] = body
                * Quat::from_rotation_x(-(from.0 + (to.0 - from.0) * by))
                * Quat::from_rotation_z(from.1 + (to.1 - from.1) * by)
                * from.2.slerp(to.2, by);
            at += turns[i] * bones[i];
        }
        // Whatever is below has to fit under the upper bone, so that lifts its
        // far end until nothing goes through the ground.
        let mut need = least[3];
        for i in (1..4).rev() {
            need = (need - (turns[i] * bones[i]).y).max(least[i - 1]);
        }
        let upper = turns[0] * bones[0];
        let lack = need - up(start + upper);
        if lack > 0.0 {
            let side = body * Vec3::X;
            let long = upper.reject_from(side).length();
            let now = (-upper.y / long).clamp(-1.0, 1.0).acos();
            let then = ((-upper.y - lack) / long).clamp(-0.4, 1.0).acos();
            // Elbows go back, and knees ahead.
            let way = if leg.front { 1.0 } else { -1.0 };
            turns[0] = Quat::from_axis_angle(side, way * (then - now)) * turns[0];
        }
        let mut at = start;
        for i in 0..4 {
            pose[chain[i]] = (turns[i], at);
            at += turns[i] * bones[i];
        }
    }
}
