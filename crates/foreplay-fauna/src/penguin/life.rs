//! How a penguin gets about: upright it waddles, on its belly it shoves itself
//! along with feet and flippers, it floats low in the water, and under water
//! it flies. All of it with the one body of [`Kind::standing`].
//!
//! Heights of ground and water come from the game, in metres.
//!
//! What it goes by: the trunk of one that waddles swings over the foot it
//! stands on like a pendulum turned over, which saves the work its short legs
//! would cost it. Under water it beats its flippers up and down, and shoves
//! with both strokes, while the feet trail and steer. Out of the water it
//! jumps with the speed it has, and lands on its belly.

use crate::coat::smooth;
use crate::seabird::{Kind, mid};
use crate::seabird_life::{Stroke, ahead, face, leg, soft, turned};
use crate::shape::luck;
use crate::webfoot::FLAT;
use crate::wink::Wink;
use crate::{Effort, Pose};
use bevy_math::{FloatExt, Quat, Vec2, Vec3, vec2, vec3};
use foreplay_motion::animal::{air, steps};
use std::f32::consts::{FRAC_PI_2, PI, TAU};

const GRAVITY: f32 = 9.81;

/// What one is after.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Wish {
    /// To stand there, and look about.
    Stand,
    /// Upright to that place.
    Walk { to: Vec3 },
    /// On its belly to that place.
    Slide { to: Vec3 },
    /// On top of the water to that place.
    Float { to: Vec3 },
    /// Under water to that place, a fish or a hole in the ice.
    Dive { to: Vec3 },
}

/// What one is doing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Doing {
    Upright,
    /// Lets itself fall on its belly.
    Flopping,
    Sliding,
    /// Gets up on its feet.
    Rising,
    Floating,
    Flying,
    /// In the air between water and land, or water and water.
    Leaping,
}

/// How a flipper is held: away from the body, up to its back, turned round its
/// own length, and how far its outer bones bend up. In radians.
#[derive(Clone, Copy, Debug, Default)]
struct Held {
    out: f32,
    up: f32,
    turn: f32,
    bend: f32,
}

impl Held {
    fn lerp(self, to: Self, t: f32) -> Self {
        Self {
            out: self.out.lerp(to.out, t),
            up: self.up.lerp(to.up, t),
            turn: self.turn.lerp(to.turn, t),
            bend: self.bend.lerp(to.bend, t),
        }
    }
}

/// One penguin.
#[derive(Clone, Debug)]
pub struct Penguin {
    pub kind: &'static Kind,
    pub wish: Wish,
    pub doing: Doing,
    /// Between its hips, in the world.
    pub at: Vec3,
    pub yaw: f32,
    /// Metres a second the way it looks.
    pub speed: f32,
    /// How far its nose points up, and how far it leans to its left.
    pub nose: f32,
    pub bank: f32,
    /// Where in a double step, a shove or a beat it is, 0..1.
    pub phase: f32,
    /// 0 upright, 1 on its belly.
    pub prone: f32,
    /// 1 where water carries it, and 1 where it flies under water.
    pub wet: f32,
    pub under: f32,
    /// Its head: round to its left, and down.
    pub look: Vec2,
    /// What it eyes.
    pub mark: Option<Vec3>,
    /// Its lids, and how far its bill is open, 0..1.
    pub eyes: Wink,
    pub gape: f32,
    /// Where its left eye looks, as it is made.
    gaze: Vec3,
    /// How far the way of the feet has come up to full steps.
    go: f32,
    /// How fast it turns.
    turning: f32,
    /// And how fast its nose comes up under water.
    dipping: f32,
    /// 1 in the air.
    air: f32,
    fall: f32,
    since: f32,
    time: f32,
    until: f32,
    want: Vec2,
    turns: u32,
    rest: Vec<Vec3>,
    /// How far it turns to lie level.
    level: f32,
    /// Its hips over the ground, upright and on its belly, and over the water.
    tall: f32,
    low: f32,
    rise: f32,
}

impl Penguin {
    /// One that stands there: `ground` is the place between its feet.
    ///
    /// # Panics
    ///
    /// If that kind has no flippers.
    #[must_use]
    pub fn new(kind: &'static Kind, ground: Vec3, yaw: f32, own: f32) -> Self {
        assert!(kind.flipper.is_some(), "{} has wings", kind.name);
        let body = kind.trunk(false);
        let [neck, rump, _] = kind.stand.marks;
        let (a, b) = (mid(&body, neck * 1.5), mid(&body, rump * 0.94));
        let level = (a.y - b.y).atan2(a.z - b.z);
        let rest = kind.joints();
        let turn = Quat::from_rotation_x(level);
        let (mut low, mut high) = (f32::MAX, f32::MIN);
        for i in 0..=30 {
            let a = neck + (rump - neck) * i as f32 / 30.0;
            low = low.min((turn * (body.at(a, PI) - rest[0])).y);
            high = high.max((turn * (body.at(a, 0.0) - rest[0])).y);
        }
        let tall = (rest[0].y - kind.legs.foot.y) * 0.001;
        Self {
            kind,
            wish: Wish::Stand,
            doing: Doing::Upright,
            at: ground + Vec3::Y * tall,
            yaw,
            speed: 0.0,
            nose: 0.0,
            bank: 0.0,
            phase: luck(own, 1.0),
            prone: 0.0,
            wet: 0.0,
            under: 0.0,
            look: Vec2::ZERO,
            mark: None,
            eyes: Wink::default(),
            gape: 0.0,
            gaze: kind.eye(&body, false).1,
            go: 0.0,
            turning: 0.0,
            dipping: 0.0,
            air: 0.0,
            fall: 0.0,
            since: 0.0,
            time: 30.0 * luck(own, 2.0),
            until: 0.0,
            want: Vec2::ZERO,
            turns: 0,
            rest,
            level,
            tall,
            low: -low * 0.001,
            rise: (-low - 0.74 * (high - low)) * 0.001,
        }
    }

    /// Its height from crown to sole, in metres.
    fn high(&self) -> f32 {
        (self.rest[1].y - self.kind.legs.foot.y) * 0.001
    }

    /// Hip to sole along the leg, in millimetres.
    fn leg(&self) -> f32 {
        self.rest[4].distance(self.rest[5]) + self.rest[5].distance(self.rest[6])
    }

    /// How it steps and how it flies under water, by Instinct.
    fn ways(&self) -> (&'static steps::Way, &'static air::Diver) {
        match self.kind.name {
            "emperor penguin" => (&steps::EMPEROR_PENGUIN, &air::EMPEROR_PENGUIN),
            "king penguin" => (&steps::KING_PENGUIN, &air::KING_PENGUIN),
            _ => (&steps::AFRICAN_PENGUIN, &air::AFRICAN_PENGUIN),
        }
    }

    /// What it does at its best, in metres a second.
    #[must_use]
    pub fn pace(&self) -> f32 {
        match self.doing {
            Doing::Upright | Doing::Rising => 0.62 * self.high().sqrt(),
            Doing::Flopping | Doing::Sliding => 1.5,
            Doing::Floating => 0.7,
            Doing::Flying | Doing::Leaping => self.ways().1.speed,
        }
    }

    fn begin(&mut self, doing: Doing) {
        self.doing = doing;
        self.since = 0.0;
    }

    fn goal(&self) -> Option<Vec3> {
        match self.wish {
            Wish::Stand => None,
            Wish::Walk { to } | Wish::Slide { to } | Wish::Float { to } | Wish::Dive { to } => {
                Some(to)
            }
        }
    }

    /// Turns to where it wants to go, at most so fast. How far off that is,
    /// and how well it looks there.
    fn steer(&mut self, dt: f32, quick: f32) -> (f32, f32) {
        let to = self.goal().map_or(Vec3::ZERO, |goal| goal - self.at);
        let far = to.with_y(0.0).length();
        let there = far < 0.12;
        let turn = if there {
            0.0
        } else {
            turned(self.yaw, to.x.atan2(to.z))
        };
        let rate = (turn * 3.0).clamp(-quick, quick);
        self.turning += (rate - self.turning) * soft(7.0, dt);
        self.yaw += self.turning * dt;
        // It leans into its turn.
        let lean = (self.turning * 0.10 * self.speed).clamp(-0.7, 0.7);
        self.bank += (lean * self.prone - self.bank) * soft(4.0, dt);
        if there {
            (0.0, f32::from(self.goal().is_some()))
        } else {
            (far, smooth(1.7, 0.3, turn.abs()))
        }
    }

    /// On by `dt` seconds. `ground` and `sea` are how high those are at a
    /// place; where there is no water, `sea` is below the ground.
    pub fn step(&mut self, dt: f32, ground: impl Fn(Vec3) -> f32, sea: impl Fn(Vec3) -> f32) {
        let dt = dt.clamp(1e-4, 0.05);
        self.time += dt;
        self.since += dt;
        let (land, water) = (ground(self.at), sea(self.at));
        let swims = water - land > 0.55 * self.tall;
        let mut under = 0.0;
        let mut prone: Option<f32> = None;
        // How it lies on a slope. An edge is none.
        let slope = {
            let half = 0.3 * self.high();
            let d = ahead(self.yaw) * half;
            let rise = |h: f32| if h.abs() < 1.6 * half { h } else { 0.0 };
            let s = rise(ground(self.at + d) - land) + rise(land - ground(self.at - d));
            if s.is_finite() { s / (2.0 * half) } else { 0.0 }
        };
        // What it stands on, or what carries it.
        let bed = if swims {
            water + self.rise - self.low
        } else {
            land
        };
        // Over an edge it falls.
        let floor = land.max(water) + self.tall.lerp(self.low, self.prone);
        if matches!(
            self.doing,
            Doing::Upright | Doing::Flopping | Doing::Sliding
        ) && self.at.y > floor + 0.10 + 0.12 * self.high()
        {
            self.fall = self.speed * self.nose.sin();
            self.begin(Doing::Leaping);
        }
        match self.doing {
            Doing::Upright => {
                prone = Some(0.0);
                let (far, right) = self.steer(dt, 1.6);
                let walks = matches!(self.wish, Wish::Walk { .. }) || swims;
                let pace = if walks && far > 0.0 {
                    self.pace() * right.max(0.15) * smooth(0.0, 0.5, far).max(0.3)
                } else {
                    0.0
                };
                self.speed += (pace - self.speed) * soft(5.0, dt);
                if swims {
                    self.begin(Doing::Floating);
                } else if matches!(self.wish, Wish::Slide { .. } | Wish::Dive { .. })
                    && far > 0.0
                    && right > 0.6
                {
                    self.begin(Doing::Flopping);
                } else if matches!(self.wish, Wish::Float { .. }) && far > 0.0 {
                    // It walks in until the water carries it.
                    self.speed += (self.pace() - self.speed) * soft(5.0, dt);
                }
                self.settle(dt, bed + self.tall, 14.0);
                self.nose *= 1.0 - soft(6.0, dt);
            }
            Doing::Flopping => {
                let long = 0.62 * self.high().sqrt() + 0.12;
                let t = (self.since / long).min(1.0);
                // It tips over its toes, slow at first.
                self.prone = t.powf(2.3);
                self.speed += (0.9 - self.speed) * soft(3.0, dt);
                self.settle(dt, bed + self.tall.lerp(self.low, self.prone), 30.0);
                self.nose += (slope.atan() * self.prone - self.nose) * soft(9.0, dt);
                if t >= 1.0 {
                    self.begin(Doing::Sliding);
                }
            }
            Doing::Sliding => {
                prone = Some(1.0);
                let (far, right) = self.steer(dt, 1.1);
                let on = matches!(
                    self.wish,
                    Wish::Slide { .. } | Wish::Dive { .. } | Wish::Float { .. }
                );
                let steep = slope.atan();
                // Shoves in time with its feet, against snow under its belly.
                let shove = if on && far > 0.0 && self.speed < self.pace() * right.max(0.2) {
                    4.6 * smooth(0.02, 0.15, (2.0 * self.phase).fract())
                        * smooth(0.60, 0.35, (2.0 * self.phase).fract())
                } else {
                    0.0
                };
                let drag = 0.11 * GRAVITY * steep.cos() + 0.12 * self.speed * self.speed;
                self.speed = (self.speed + (shove - GRAVITY * steep.sin() - drag) * dt).max(0.0);
                self.settle(dt, bed + self.low, if swims { 6.0 } else { 22.0 });
                self.nose += (steep - self.nose) * soft(9.0, dt);
                if swims {
                    self.begin(if matches!(self.wish, Wish::Dive { .. }) {
                        Doing::Flying
                    } else {
                        Doing::Floating
                    });
                } else if self.speed < 0.25 && self.since > 0.5 && (!on || far == 0.0) {
                    self.begin(Doing::Rising);
                }
            }
            Doing::Rising => {
                let long = 1.1 * self.high().sqrt() + 0.25;
                let t = (self.since / long).min(1.0);
                // First the chest comes up, on bill and flippers; then it gets
                // its feet under it.
                self.prone = 1.0 - 0.30 * smooth(0.0, 0.45, t) - 0.70 * smooth(0.40, 1.0, t);
                self.speed *= 1.0 - soft(6.0, dt);
                self.settle(dt, land + self.tall.lerp(self.low, self.prone), 16.0);
                self.nose *= 1.0 - soft(6.0, dt);
                if t >= 1.0 {
                    self.begin(Doing::Upright);
                }
            }
            Doing::Floating => {
                prone = Some(1.0);
                let (far, right) = self.steer(dt, 1.4);
                let pace = if far > 0.0 {
                    self.pace() * right.max(0.2)
                } else {
                    0.0
                };
                self.speed += (pace - self.speed) * soft(1.8, dt);
                self.settle(dt, water + self.rise, 6.0);
                let d = ahead(self.yaw) * 0.3 * self.high();
                let tilt = ((sea(self.at + d) - sea(self.at - d)) / (0.6 * self.high())).atan();
                let tilt = if tilt.is_finite() { tilt } else { 0.0 };
                self.nose += (tilt + 0.06 - self.nose) * soft(5.0, dt);
                if !swims {
                    self.begin(Doing::Sliding);
                } else if self.dives(&ground, &sea) {
                    self.begin(Doing::Flying);
                }
            }
            Doing::Flying => {
                prone = Some(1.0);
                under = 1.0;
                self.fly(dt, [land, water], &ground, &sea);
            }
            Doing::Leaping => {
                prone = Some(1.0);
                under = 1.0;
                self.fall -= GRAVITY * dt;
                self.at.y += self.fall * dt;
                let nose = self.fall.atan2(self.speed.max(0.3)).clamp(-1.2, 1.2);
                self.nose += (nose - self.nose) * soft(8.0, dt);
                if land > water && self.at.y <= land + self.low {
                    self.at.y = land + self.low;
                    self.begin(Doing::Sliding);
                } else if water > land && self.at.y < water && self.fall < 0.0 {
                    // It goes in the way it falls, and keeps its speed.
                    self.speed = self.speed.hypot(self.fall);
                    self.begin(Doing::Flying);
                }
            }
        }
        if let Some(to) = prone {
            self.prone += (to - self.prone) * soft(4.5, dt);
        }
        let wet = f32::from(matches!(
            self.doing,
            Doing::Floating | Doing::Flying | Doing::Leaping
        ));
        self.wet += (wet - self.wet) * soft(5.0, dt);
        if self.doing != Doing::Flying {
            self.dipping = 0.0;
        }
        let air = f32::from(self.doing == Doing::Leaping);
        self.air += (air - self.air) * soft(9.0, dt);
        self.under += (under - self.under) * soft(4.0, dt);
        self.go += (smooth(0.03, 0.25, self.speed) - self.go) * soft(7.0, dt);
        let on = self.at + ahead(self.yaw) * self.speed * dt * self.level_part();
        // A wall of ice or rock under water stops it, until it is over it.
        let wall = matches!(self.doing, Doing::Flying | Doing::Leaping)
            && ground(on) + 0.4 * self.low > self.at.y
            && ground(on) > land + 0.1;
        if !wall {
            self.at = on;
        }
        let turns = match self.doing {
            Doing::Flying => self.ways().1.beats * (0.45 + 0.55 * self.speed / self.pace()),
            Doing::Leaping => 0.0,
            Doing::Floating => 0.35 + 0.8 * self.speed,
            Doing::Sliding | Doing::Flopping => 0.35 + 0.55 * self.speed.min(1.6),
            Doing::Upright | Doing::Rising => self.speed / self.ways().0.stride(self.speed),
        };
        self.phase = (self.phase + turns * dt).fract();
        self.watch(dt);
    }

    /// The share of its speed that goes along the ground.
    fn level_part(&self) -> f32 {
        if self.doing == Doing::Leaping {
            1.0
        } else {
            self.nose.cos()
        }
    }

    fn settle(&mut self, dt: f32, high: f32, quick: f32) {
        self.at.y += (high - self.at.y) * soft(quick, dt);
    }

    /// Whether it goes down now: after a fish, or to get out of the water,
    /// which takes a run from below.
    fn dives(&self, ground: &impl Fn(Vec3) -> f32, sea: &impl Fn(Vec3) -> f32) -> bool {
        self.since > 0.8
            && match self.wish {
                Wish::Dive { .. } => true,
                Wish::Walk { to } | Wish::Slide { to } => {
                    ground(to) > sea(to) && self.speed > 0.4 && {
                        let deep = sea(self.at) - ground(self.at);
                        deep > 1.4 * self.high()
                    }
                }
                _ => false,
            }
    }

    /// Under water: `land` and `water` are how high those are where it is.
    fn fly(
        &mut self,
        dt: f32,
        [land, water]: [f32; 2],
        ground: &impl Fn(Vec3) -> f32,
        sea: &impl Fn(Vec3) -> f32,
    ) {
        let (far, right) = self.steer(dt, 2.2);
        let goal = self.goal().unwrap_or(self.at);
        let out = !matches!(self.wish, Wish::Dive { .. }) && ground(goal) > sea(goal);
        let up = match self.wish {
            Wish::Dive { to } => (to.y - self.at.y).atan2(far.max(0.4)),
            // To land it goes along deep and then up steeply, as fast as it can.
            _ if out => {
                let shore = self.at + ahead(self.yaw) * (1.0 + 1.6 * self.high());
                if ground(shore) > sea(shore) - 0.25 * self.high() {
                    0.95
                } else {
                    (water - 1.1 * self.high() - self.at.y).atan2(1.2)
                }
            }
            _ => 0.6,
        };
        // It keeps off the bottom.
        let floor = smooth(3.0, 1.2, (self.at.y - land) / self.low);
        let up = up.lerp(up.max(0.35), floor).clamp(-1.3, 1.3);
        self.dipping += ((up - self.nose) * 3.6 - self.dipping) * soft(9.0, dt);
        self.nose += self.dipping * dt;
        let pace = self.pace() * right.max(0.4) * if out { 1.25 } else { 1.0 };
        let pace = if far == 0.0 && !out { 0.5 } else { pace };
        self.speed +=
            (pace * (1.0 + 0.07 * (2.0 * self.phase * TAU).sin()) - self.speed) * soft(2.0, dt);
        self.at.y += self.speed * self.nose.sin() * dt;
        self.at.y = self.at.y.max(land + self.low);
        if water - land <= 0.55 * self.tall {
            self.begin(Doing::Sliding);
        } else if self.at.y > water - 0.2 * self.low && self.nose > 0.25 && self.speed > 1.6 {
            self.fall = self.speed * self.nose.sin();
            self.speed *= self.nose.cos();
            if out {
                // Just as hard as it takes to land on top.
                let top = ground(self.at + ahead(self.yaw)).max(land) + self.low + 0.2;
                let jump = (2.0 * GRAVITY * (top - self.at.y).clamp(0.0, 1.2)).sqrt();
                self.fall = self.fall.max(jump);
                self.speed = self.speed.max(1.7);
            }
            self.begin(Doing::Leaping);
        } else if self.at.y > water + self.rise - 0.02
            && !out
            && !matches!(self.wish, Wish::Dive { .. })
        {
            self.begin(Doing::Floating);
        }
    }

    fn watch(&mut self, dt: f32) {
        let own = |k: f32| luck(self.turns as f32 * 0.071 + self.yaw, k);
        if let Some(mark) = self.mark {
            let eye = self.at + Vec3::Y * (self.high() - self.tall) * (1.0 - self.prone);
            let to = Quat::from_rotation_y(-self.yaw) * (mark - eye);
            // Eyes on its sides: it looks with one of them, not with both.
            let round = to.x.atan2(to.z);
            let aside = if round > 0.0 { -0.8 } else { 0.8 };
            self.want = vec2(
                (round + aside).clamp(-1.3, 1.3),
                (-to.y).atan2(to.with_y(0.0).length()).clamp(-0.7, 0.7),
            );
        } else if self.time > self.until {
            self.want = vec2((own(1.0) - 0.5) * 1.9, 0.45 * own(3.0) - 0.25);
            self.until = self.time + 1.2 + 3.4 * own(5.0);
            self.turns += 1;
        }
        let calm = (1.0 - 0.7 * self.go) * (1.0 - 0.9 * self.under);
        let looks = (self.want * calm - self.look) * soft(5.0, dt);
        self.look += looks;
        self.eyes.step(dt, self.gape, looks.length() / dt, self.level + self.tall);
    }

    /// Both flippers, the left one first.
    fn paddles(&self) -> [Held; 2] {
        let beat = self.phase * TAU;
        let breath = 0.02 * (self.time * 1.9).sin();
        [0.0, 0.5].map(|half: f32| {
            let own = (self.phase + half).fract();
            // Held off the body as it waddles, more over the lifted foot.
            let walk = Held {
                out: 0.05 + breath + self.go * (0.34 + 0.12 * (own * TAU).cos()),
                up: self.go * (0.10 * (own * TAU + 0.6).sin() - 0.18),
                turn: 0.22 * self.go,
                bend: 0.05 * self.go * (own * TAU + 1.2).sin(),
            };
            // Out and back to break the fall, or to shove itself up.
            let brace = Held {
                out: 1.05,
                up: -0.35,
                turn: 0.75,
                bend: 0.14,
            };
            // It rows over the snow, one after the other.
            let push = self.go * smooth(2.4, 1.4, self.speed);
            let row = (own * TAU).sin();
            let slide = Held {
                out: 0.22 + push * (0.42 + 0.34 * row),
                up: -0.12 - push * (0.62 - 0.22 * (own * TAU).cos()),
                turn: 0.35 + 0.25 * push,
                bend: 0.10 * push * (own * TAU + 1.0).sin(),
            };
            let paddle = Held {
                out: 0.55 + 0.35 * self.go * beat.sin(),
                up: 0.16 * beat.cos() - 0.40,
                turn: 0.8,
                bend: 0.08 * beat.sin(),
            };
            // Up and down together; the outer hand lags, and its front edge
            // points the way it is going, so that both strokes shove it on.
            let hard = 0.55 + 0.45 * (self.speed / self.pace()).min(1.2);
            let still = self.air;
            let hard = hard * (1.0 - 0.8 * still);
            let fly = Held {
                out: 1.22 - 0.35 * still,
                up: 0.70 * hard * beat.cos() - 0.10,
                turn: FRAC_PI_2 - 0.06 - 0.44 * hard * beat.sin(),
                bend: 0.24 * hard * beat.sin(),
            };
            let tips = (self.prone * (1.0 - self.prone) * 4.0).clamp(0.0, 1.0);
            walk.lerp(slide, smooth(0.5, 1.0, self.prone))
                .lerp(brace, tips * (1.0 - self.wet))
                .lerp(paddle, self.wet * (1.0 - self.under))
                .lerp(fly, self.under)
        })
    }

    #[must_use]
    pub fn pose(&self) -> Pose {
        let rest = &self.rest;
        let (lies, dry) = (self.prone, 1.0 - self.wet);
        let go = self.go * (1.0 - lies);
        let beat = self.phase * TAU;
        let long = self.leg();
        let steps = self.ways().0;
        let duty = steps.stands(self.speed);
        // Its left foot stands in the middle of the first part of a double
        // step: there it leans over it.
        let over = (beat - PI * duty + FRAC_PI_2).sin();
        let turn = Quat::from_rotation_z(-self.bank) * Quat::from_rotation_x(-self.nose);
        let shove = self.go * lies * dry * smooth(2.4, 1.4, self.speed);
        let breath = 0.006 * (self.time * 1.9).sin();
        let wag = 0.05 * shove * beat.sin();
        let trunk = turn
            * Quat::from_rotation_z(-steps.rocks * go * over - wag)
            * Quat::from_rotation_y(0.13 * go * beat.cos() + wag)
            * Quat::from_rotation_x(self.level * lies + breath + 0.05 * go);
        let heave = self.under * 6.0 * beat.cos() * self.high();
        let hip = vec3(
            0.10 * long * go * over,
            (0.035 * go * (2.0 * (beat - PI * duty)).cos() - 0.05 * go) * long + heave,
            0.0,
        );
        // The bill looks ahead upright and on its belly alike.
        let gaze = turn
            * Quat::from_rotation_y(self.look.x)
            * Quat::from_rotation_x(self.look.y - 0.10 * lies * dry + 0.05 * self.under)
            * Quat::from_rotation_z(-0.05 * go * over);
        let nape = trunk.slerp(gaze, 0.42);
        let nape_at = hip + trunk * (rest[3] - rest[0]);
        let skull_at = nape_at + nape * (rest[1] - rest[3]);
        let rudder = 0.10 * go * over + 0.35 * self.under * self.bank;
        let tail = trunk
            * Quat::from_rotation_y(rudder)
            * Quat::from_rotation_x(-0.75 * lies + 0.10 * self.under);
        let mut all = vec![
            (trunk, hip),
            (gaze, skull_at),
            (tail, hip + trunk * (rest[2] - rest[0])),
            (nape, nape_at),
        ];
        let base = turn * Quat::from_rotation_z(-wag);
        let mut toes = Vec::new();
        for (i, side) in [1.0f32, -1.0].into_iter().enumerate() {
            let [hip_, hock, sole] = [4, 5, 6].map(|k| rest[k + 3 * i]);
            let t = (self.phase + 0.5 * i as f32).fract();
            let half = 0.5 * duty * steps.stride(self.speed) * 1000.0;
            let (on, up, fold) = if t < duty {
                (half - 2.0 * half * t / duty, 0.0, 0.0)
            } else {
                let s = (t - duty) / (1.0 - duty);
                // Without a kick at either end: a leg that is nearly straight
                // turns far for a little lift.
                let air = (s * PI).sin().powi(2);
                (
                    -half + 2.0 * half * smooth(0.0, 1.0, s),
                    0.20 * long * air,
                    air,
                )
            };
            let mut hip_at = hip + trunk * (hip_ - rest[0]);
            // The knee in the trunk takes part of every step.
            hip_at.z += 0.6 * on * go;
            let stands = sole - rest[0] + vec3(0.0, up * go, on * go);
            let still = Stroke::new([1.36, 0.92, 2.35, 0.35]);
            // It shoves with its toes in the snow, one foot after the other.
            let kick = Stroke::through(
                &[
                    (0.0, [1.02, 0.74, 1.65, 1.0]),
                    (0.42, [1.42, 0.97, 2.25, 1.0]),
                    (0.60, [1.46, 0.90, 2.60, 0.3]),
                    (0.90, [1.05, 0.72, 1.90, 0.5]),
                ],
                t,
            );
            let trail = Stroke::new([1.50, 0.97, 2.92, 0.15 + 0.5 * self.bank.abs()]);
            let row = still
                .lerp(kick, shove)
                .lerp(trail, self.wet * (0.6 + 0.4 * self.under));
            let (back, down) = row.swing.sin_cos();
            let rows = vec3(side * 0.10, -down * row.reach, -back * row.reach) * long;
            let lifted = smooth(0.15, 0.85, lies);
            let mut lain = hip_at + base * rows;
            // Its toes go into the snow, the foot does not.
            let floor = 0.30 * self.kind.legs.toe - self.low * 1000.0;
            lain.y += (floor - lain.y).max(0.0) * dry;
            let sole_at = stands.lerp(lain, lifted);
            // Before the leg is quite straight the hip gives, softly.
            let to = sole_at - hip_at;
            let soft = 0.040 * long;
            let give = soft * (1.0 + ((to.length() - 0.945 * long) / soft).exp()).ln();
            let hip_at = hip_at + to.normalize_or(Vec3::NEG_Y) * give;
            all.extend(leg(
                [hip_, hock, sole],
                hip_at,
                sole_at,
                (trunk, Vec3::NEG_Z),
            ));
            let rolls = Quat::from_rotation_x(0.55 * fold * go);
            let foot = rolls.slerp(base * Quat::from_rotation_x(row.pitch), lifted);
            all.push((foot, sole_at));
            let spread = (1.0 - 0.5 * fold * go).lerp(row.spread, lifted);
            let make = self.kind.foot(FLAT).make;
            for k in (0..make.toes.len()).filter(|&k| k != make.middle) {
                let off = make.toes[k].turn - make.toes[make.middle].turn;
                let turn = Quat::from_rotation_y(-side * off * 0.8 * (1.0 - spread));
                toes.push((foot * turn, sole_at));
            }
        }
        all.append(&mut toes);
        let first = usize::from(self.kind.paddles());
        for (i, held) in self.paddles().into_iter().enumerate() {
            let side = if i == 0 { 1.0 } else { -1.0 };
            let at = [0, 1, 2].map(|k| rest[first + 3 * i + k]);
            let bend = Quat::from_rotation_z(side * held.bend);
            let root = trunk
                * Quat::from_rotation_y(side * held.up)
                * Quat::from_rotation_z(side * held.out)
                * Quat::from_rotation_y(side * held.turn);
            let shoulder = hip + trunk * (at[0] - rest[0]);
            let wrist = shoulder + root * (at[1] - at[0]);
            let hand = root * bend;
            all.push((root, shoulder));
            all.push((hand, wrist));
            all.push((hand * bend, wrist + hand * (at[2] - at[1])));
        }
        all.extend(face(self.kind, rest, (gaze, skull_at), self.gaze, self.gape, &self.eyes));
        let round = Quat::from_rotation_y(self.yaw);
        Pose {
            joints: all
                .into_iter()
                .map(|(q, p)| (round * q, self.at + round * p * 0.001))
                .collect(),
            stream: Vec3::ZERO,
            effort: Effort::default(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::penguin::{AFRICAN, EMPEROR, KING};

    const DT: f32 = 1.0 / 60.0;

    /// Ice that ends at a wall, and the sea before it.
    fn ice(p: Vec3) -> f32 {
        if p.z < 12.0 {
            0.15 * (0.4 * p.x).sin() * 0.2
        } else {
            -7.0
        }
    }

    fn sea(p: Vec3) -> f32 {
        if p.z < 12.0 {
            -9.0
        } else {
            -0.35 + 0.05 * (p.x + p.z).sin()
        }
    }

    fn day(kind: &'static Kind) -> Vec<(Penguin, Pose)> {
        let mut one = Penguin::new(kind, Vec3::ZERO, 0.4, 0.7);
        let mut all = Vec::new();
        let wishes = [
            (120, Wish::Stand),
            (
                420,
                Wish::Walk {
                    to: vec3(1.0, 0.0, 3.0),
                },
            ),
            (
                900,
                Wish::Slide {
                    to: vec3(0.0, 0.0, 9.0),
                },
            ),
            (240, Wish::Stand),
            (
                900,
                Wish::Dive {
                    to: vec3(3.0, -4.0, 26.0),
                },
            ),
            (
                400,
                Wish::Float {
                    to: vec3(8.0, 0.0, 24.0),
                },
            ),
            (
                2000,
                Wish::Walk {
                    to: vec3(6.0, 0.0, 6.0),
                },
            ),
        ];
        for (n, wish) in wishes {
            one.wish = wish;
            for _ in 0..n {
                one.step(DT, ice, sea);
                all.push((one.clone(), one.pose()));
            }
        }
        all
    }

    #[test]
    fn it_does_all_it_can() {
        for kind in [&EMPEROR, &KING, &AFRICAN] {
            let all = day(kind);
            for doing in [
                Doing::Upright,
                Doing::Flopping,
                Doing::Sliding,
                Doing::Rising,
                Doing::Floating,
                Doing::Flying,
                Doing::Leaping,
            ] {
                assert!(
                    all.iter().any(|(p, _)| p.doing == doing),
                    "{} never was {doing:?}",
                    kind.name
                );
            }
            // Out of the sea and back on its feet, where it wished to be.
            let (last, _) = all.last().unwrap();
            assert_eq!(last.doing, Doing::Upright, "{}", kind.name);
            let off = (last.at - vec3(6.0, 0.0, 6.0)).with_y(0.0).length();
            assert!(off < 0.3, "{} is {off} m off", kind.name);
        }
    }

    #[test]
    fn nothing_jumps_or_shakes() {
        for kind in [&EMPEROR, &KING, &AFRICAN] {
            let all = day(kind);
            let high = all[0].0.high();
            let mut old: Option<Vec<Vec3>> = None;
            for (i, w) in all.windows(2).enumerate() {
                let (a, b) = (&w[0].1.joints, &w[1].1.joints);
                // Bill and lids are the last seven; a blink is over in a moment.
                assert_eq!(a.len(), 27);
                let step: Vec<Vec3> = a.iter().zip(b).map(|(p, q)| q.1 - p.1).collect();
                for (k, d) in step.iter().enumerate() {
                    assert!(d.is_finite());
                    // Nothing moves faster than a leap and the beat on top.
                    assert!(
                        d.length() < 9.5 * DT,
                        "{} {i} {:?}: joint {k} goes {} m/s",
                        kind.name,
                        w[1].0.doing,
                        d.length() / DT
                    );
                    let turn = a[k].0.angle_between(b[k].0);
                    assert!(
                        // Small ones are quicker.
                        k >= 20 || turn < 0.32 * high.powf(-0.5).max(1.0),
                        "{} {i} {:?}: joint {k} turns {turn}",
                        kind.name,
                        w[1].0.doing
                    );
                }
                // No sudden change of speed but where it hits something.
                if let Some(old) = old.as_ref().filter(|_| w[1].0.since > 1.5 * DT) {
                    for (k, (v, u)) in step.iter().zip(old).enumerate().take(4) {
                        let jerk = (*v - *u).length() / DT;
                        assert!(
                            jerk < 2.4 * high.max(0.8),
                            "{} {i} {:?}: joint {k} jerks {jerk} m/s",
                            kind.name,
                            w[1].0.doing
                        );
                    }
                }
                old = Some(step);
            }
        }
    }

    #[test]
    fn a_foot_on_the_ground_stays_there() {
        for kind in [&EMPEROR, &KING, &AFRICAN] {
            let mut one = Penguin::new(kind, Vec3::ZERO, 0.0, 0.0);
            one.wish = Wish::Walk {
                to: vec3(0.0, 0.0, 50.0),
            };
            for _ in 0..240 {
                one.step(DT, |_| 0.0, |_| -9.0);
            }
            for _ in 0..240 {
                let (was, a) = (one.phase, one.pose().joints[6].1);
                one.step(DT, |_| 0.0, |_| -9.0);
                let b = one.pose().joints[6].1;
                if was > 0.02
                    && one.phase < one.ways().0.stands(one.speed) - 0.02
                    && one.phase > was
                {
                    let slip = (b - a).with_y(0.0).length() / DT;
                    assert!(slip < 0.06, "{} slips {slip} m/s", kind.name);
                    assert!((b.y - a.y).abs() < 1e-3);
                }
            }
        }
    }

    #[test]
    fn its_belly_lies_on_the_snow() {
        for kind in [&EMPEROR, &KING, &AFRICAN] {
            let mut one = Penguin::new(kind, Vec3::ZERO, 0.0, 0.0);
            one.wish = Wish::Slide {
                to: vec3(0.0, 0.0, 50.0),
            };
            for _ in 0..200 {
                one.step(DT, |_| 0.0, |_| -9.0);
            }
            assert_eq!(one.doing, Doing::Sliding);
            let body = kind.standing_far();
            let low = body
                .posed(&one.pose())
                .iter()
                .map(|v| v.0.y)
                .fold(f32::MAX, f32::min);
            assert!((-0.06..0.02).contains(&low), "{}: {low}", kind.name);
        }
    }
}
