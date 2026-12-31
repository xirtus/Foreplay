//! A clearing in the snow with someone in it: walk, dig with your hands, pack, throw, set balls down as
//! building blocks, and break what you built. Knows nothing of windows; [`Play::update`] moves it and
//! [`Play::frame`] says what to draw.
use crate::render::{Draw, Frame, Mat, MeshId, Paint, Renderer};
use crate::util::{Rng, clamp, lerp, smooth};
use crate::volume::{Blob, Mesh};
use crate::{Detail, Snow, V3, v3};
use bevy_math::{EulerRot, Quat, Vec2, Vec3, Vec4};
use std::collections::HashMap;

pub mod arms;
pub mod balls;
pub mod body;
mod build;
pub mod cat;
pub mod env;
pub mod fight;
pub mod foley;
pub mod folk;
pub mod glove;
pub mod ground;
pub mod human;
pub mod igloo;
pub mod machine;
pub mod mason;
pub mod roller;
pub mod stacker;
mod shapes;
pub mod shovel;
pub mod show;
#[cfg(test)]
mod tests;

use arms::{Act, Arms, Eye, Moving};
use balls::Balls;
use body::Body;
use build::Dice;
use cat::Cat;
use env::Env;
use fight::{Fight, Level, Mark};
use foreplay_gameplay::avatar::{Avatar, AvatarInput};
use foreplay_motion::duo::Build;
use foreplay_motion::snowball::{Order, SIDE};
use foreplay_motion::wade::Wish;
use ground::SnowGround;
use igloo::Igloo;
use roller::Roller;
use shovel::Shovel;

pub(crate) fn c3(v: Vec3) -> V3 {
    v3(v.x, v.y, v.z)
}
pub(crate) fn g3(v: V3) -> Vec3 {
    Vec3::new(v.x, v.y, v.z)
}

/// What the player holds down or has just pressed.
#[derive(Clone, Copy, Debug, Default)]
pub struct Input {
    /// forwards and to the right, each -1 to 1
    pub walk: Vec2,
    pub run: bool,
    pub jump: bool,
    pub crouch: bool,
    pub scoop: bool,
    /// hold to wind up, let go to throw; with empty hands it scoops first
    pub fire: bool,
    pub pack: bool,
    pub put: bool,
    pub smooth: bool,
    /// press: start rolling a big ball from the snow ahead; press again to leave it there, or on
    /// top of the built snow you look at (a snowman's next ball)
    pub roll: bool,
    /// press: take the shovel out, or put it away. With it, fire cuts and heaves, scoop lays a block
    pub shovel: bool,
    /// press: start an igloo in front of you (or go on with the one there), or put it aside. Fire
    /// sends the block in hand to where its outline shows
    pub igloo: bool,
    /// press: bring the snowcat and climb in, or climb out. Walk drives (forward and back, left and
    /// right steer), crouch lifts the blade
    pub cat: bool,
    /// press: start a snowball fight against three rivals, or end it
    pub fight: bool,
}
/// Something to hear, or to answer to.
#[derive(Clone, Copy, Debug)]
pub enum Event {
    Step {
        sink: f32,
        crust: f32,
    },
    Scoop(f32),
    Pat(f32),
    Throw(f32),
    /// an ice block set in its place
    Ice(f32),
    Hit {
        p: Vec3,
        speed: f32,
        board: bool,
        wood: bool,
    },
    /// a snowball hit someone: who (0 the walker), thrown by whom, where (0 head, 1 chest, 2 hips,
    /// 3 and 4 knees)
    Struck {
        who: usize,
        by: u8,
        part: u8,
        v: Vec3,
        r: f32,
        pack: f32,
    },
    /// someone went down, and who threw the last ball
    Down {
        who: usize,
        by: u8,
    },
    /// the fight is won
    Won {
        by: u8,
    },
}

/// A camera placed by a script.
#[derive(Clone, Copy, Debug)]
pub struct View {
    pub p: Vec3,
    pub at: Vec3,
    /// degrees
    pub fov: f32,
}

#[derive(Debug)]
struct Shown {
    gloves: [MeshId; 2],
    sleeves: [MeshId; 2],
    body: MeshId,
    ball: MeshId,
    bank: Vec<MeshId>,
    ball_seen: u32,
    roller: MeshId,
    roller_seen: u32,
    shovel: MeshId,
    heaps: Vec<MeshId>,
    ice_seated: MeshId,
    ice_moving: MeshId,
    ice_seen: (u32, u32),
    /// made when the snowcat is first brought out
    cat: Option<machine::Machine>,
    rival_ball: MeshId,
    folk: Vec<Vec<MeshId>>,
    bricks: HashMap<usize, MeshId>,
    flying: HashMap<u32, MeshId>,
    spare: Vec<MeshId>,
}
/// The clearing's six low walls: ends, height, thickness, crenellated.
type WallLine = ((f32, f32), (f32, f32), f32, f32, bool);
const WALLS: [WallLine; 6] = [
    ((-1.6, 7.6), (1.5, 8.0), 1.0, 0.27, true),
    ((8.2, 1.2), (8.6, 3.9), 1.02, 0.27, true),
    ((-7.2, 1.0), (-6.7, 3.8), 0.98, 0.27, true),
    ((1.6, -5.2), (4.4, -5.0), 1.02, 0.27, true),
    ((0.6, 1.6), (2.2, 2.4), 0.72, 0.25, false),
    ((-2.8, 0.4), (-1.6, 1.0), 0.70, 0.25, false),
];

/// Optional host weather sampler (wind XZ, point, seconds, shelter).
pub type AirSampler = fn(Vec2, Vec3, f32, f32) -> Vec2;

#[derive(Debug)]
pub struct Play {
    /// Hosts can supply spatial gusts without bringing their renderer into snow.
    pub sample_air: Option<AirSampler>,
    pub snow: Snow,
    pub env: Env,
    pub arms: Arms,
    pub body: Body,
    pub balls: Balls,
    pub roller: Roller,
    pub shovel: Shovel,
    pub igloo: Option<Igloo>,
    pub cat: Cat,
    /// the snowball fight and its rivals
    pub fight: Fight,
    /// who plays the rivals, if not the drawn figures
    cast: Guests,
    /// laying igloo blocks
    pub icing: bool,
    /// who builds it, seen from outside
    mason: mason::Mason,
    /// your own body carries the ball you rolled onto another
    stacker: Option<stacker::Stacker>,
    igloo_gen: u32,
    pub avatar: Avatar,
    /// where the eyes look
    pub yaw: f32,
    pub pitch: f32,
    pub time: f32,
    /// what happened in the last update
    pub events: Vec<Event>,
    pub fov: f32,
    /// A camera outside the walker, for pictures of the whole figure: distance and turn from
    /// straight in front. The walker still looks with its own eyes.
    pub watch: Option<(f32, f32)>,
    /// A camera placed by a script (the showcase): where it is, what it looks at, and its field
    /// of view in degrees. The walker is drawn whole, as with `watch`.
    pub view: Option<View>,
    rng: Rng,
    eye_y: Option<f32>,
    kick: Vec3,
    recoil: f32,
    stride: f32,
    crouch: f32,
    clock: f32,
    pad: f32,
    mark: Vec4,
    drift: Vec3,
    shown: Option<Shown>,
    /// the built snow was thrown away: drop its meshes at the next frame
    wipe: bool,
}
/// Who plays the rivals, and when they were drawn last.
#[derive(Default)]
struct Guests {
    who: Option<Box<dyn folk::Cast>>,
    /// the walker as others see them, while they are seen from outside
    you: Option<folk::Actor>,
    /// kg of snow between their hands
    kg: f32,
    /// the throw was already asked for when it began
    fires: bool,
    drawn: f32,
    /// whoever drives the snowcat, while they do
    crew: Option<machine::Crew>,
}
impl std::fmt::Debug for Guests {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Guests({})", self.who.is_some())
    }
}
/// This far from the middle of an igloo a tall person stands upright, with the roof on (measured in the film).
const MIDDLE: f32 = 0.45;
impl Play {
    /// These people play the rivals, and the walker where they are seen from outside, moved by [`foreplay_motion::snowball`].
    pub fn invite(&mut self, cast: Box<dyn folk::Cast>) {
        for (k, f) in self.fight.rivals.iter_mut().enumerate() {
            f.build = cast.build(k).map(|(build, name)| {
                f.name = name;
                build
            });
        }
        self.cast.who = Some(cast);
    }
    /// The clearing at `temp` degrees, with six low walls to hide behind.
    pub fn new(q: Detail, temp: f32) -> Play {
        let mut snow = Snow::new(q);
        snow.f.thaw = 1.0;
        snow.reset(temp);
        let env = Env::new(&mut snow);
        let arms = Arms::new(&mut snow);
        let shovel = Shovel::new(&mut snow, 230.0);
        let mut p = Play {
            shovel,
            igloo: None,
            cat: Cat::new(),
            fight: Fight::new(),
            cast: Guests::default(),
            icing: false,
            mason: Default::default(),
            stacker: None,
            igloo_gen: 0,
            env,
            arms,
            body: Body::new(),
            balls: Balls::default(),
            roller: Roller::default(),
            avatar: Avatar::new(Vec3::ZERO, 0.0),
            yaw: 0.0,
            pitch: 0.0,
            time: 0.0,
            events: vec![],
            fov: 74f32.to_radians(),
            watch: None,
            view: None,
            rng: Rng(77),
            eye_y: None,
            kick: Vec3::ZERO,
            recoil: 0.0,
            stride: 0.0,
            crouch: 0.0,
            clock: 0.0,
            pad: 0.0,
            mark: Vec4::ZERO,
            sample_air: None,
            drift: Vec3::ZERO,
            shown: None,
            wipe: false,
            snow,
        };
        let t = &mut p.avatar.tuning;
        (
            t.radius,
            t.crouch,
            t.gravity,
            t.jump_speed,
            t.double_jump_speed,
        ) = (0.28, 1.6, 9.81, 3.5, 0.0);
        for (a, b, h, th, crenel) in WALLS {
            p.wall(a.into(), b.into(), h, th, crenel);
        }
        p.warp(Vec2::new(0.0, 9.3), 0.0);
        p
    }
    /// Build a snow wall from lumps along a line.
    pub fn wall(&mut self, a: Vec2, b: Vec2, h: f32, th: f32, crenel: bool) {
        let mut r = Dice(12345 + (a.x * 100.0) as i32 as u32 % 1000);
        let n = (a.distance(b) / 0.24).ceil() as i32;
        let heading = (b.x - a.x).atan2(b.y - a.y);
        for i in 0..=n {
            let p = a.lerp(b, i as f32 / n as f32);
            let y = self.snow.f.surf(p.x, p.y);
            let top = if crenel && (i >> 1) % 2 == 1 {
                h - 0.22
            } else {
                h
            };
            for j in 0..(h / 0.20).ceil() as i32 {
                let up = j as f32 * 0.20 + 0.02;
                if up > top - 0.05 {
                    break;
                }
                let q = Quat::from_rotation_y(heading + (r.r() - 0.5) * 0.3);
                let c = v3(
                    p.x + (r.r() - 0.5) * 0.05,
                    y + up,
                    p.y + (r.r() - 0.5) * 0.05,
                );
                let wide = th * (1.0 - 0.28 * up / h) * (0.9 + 0.2 * r.r());
                self.snow.world_add(
                    &Blob {
                        c,
                        r: v3(wide, 0.155, 0.19),
                        q: q.to_array(),
                        rough: 0.28,
                        facets: 0.0,
                        seed: r.r() * 90.0,
                    },
                    0.09,
                    None,
                );
            }
        }
    }
    pub fn warp(&mut self, p: Vec2, yaw: f32) {
        self.yaw = yaw;
        self.leave_yourself();
        self.body.stand_at(
            &mut self.snow,
            p,
            yaw + std::f32::consts::PI,
            &mut self.events,
        );
        self.avatar.place(
            Vec3::new(
                p.x,
                SnowGround::new(&self.snow, &self.env).stand(p.x, p.y),
                p.y,
            ),
            yaw,
        );
        self.eye_y = None;
    }
    /// What melts besides the ground and the walls: the igloo's ice, the ball in the hand, the one being rolled.
    fn thaw(&mut self, dt: f32) {
        self.snow.f.shade.clear();
        if let Some(g) = &self.igloo {
            self.snow.f.shade.push((g.c.x, g.c.z, 1.75));
        }
        let f = &self.snow.f;
        let (ice, packed) = (f.melt_depth(dt, igloo::ICE), f.melt_depth(dt, 400.0));
        if packed <= 0.0 {
            return;
        }
        self.arms.melt(&mut self.snow, packed);
        let kg = self.roller.melt(&mut self.snow, packed);
        self.snow.drip(kg);
        if self.igloo.as_mut().is_some_and(|g| g.melt(ice))
            && let Some(g) = self.igloo.take()
        {
            // too thin to stand: every block comes down in pieces
            for (p, r, kg) in g.rubble() {
                self.snow.source(kg);
                // ice, not snow: hard enough to land whole. Crushed to grains, half a ton would pile up in spikes
                self.snow.lump(c3(p), v3(0.0, -0.2, 0.0), r, kg, 6.0, 1.0);
            }
            self.icing = false;
            self.igloo_gen = self.igloo_gen.wrapping_add(1);
            self.events.push(Event::Ice(1.0));
        }
    }
    /// Let `secs` seconds of weather at `t` degrees pass over the clearing, then go back to today's.
    pub fn weather(&mut self, t: f32, secs: f32) {
        let today = self.snow.f.temp;
        self.snow.set_temp(t);
        for _ in 0..(secs * 10.0) as usize {
            self.thaw(0.1);
            self.snow.melt(0.1);
            self.snow.f.relax(self.snow.detail.tiles);
        }
        self.snow.set_temp(today);
    }
    pub fn set_temp(&mut self, t: f32) {
        self.snow.set_temp(t);
    }
    pub fn eye(&self) -> Eye {
        if self.cat.on {
            // a chase camera behind and above the machine; the mouse looks up and down
            let yaw = self.cat.yaw + std::f32::consts::PI;
            let q = Quat::from_euler(EulerRot::YXZ, yaw, self.pitch * 0.5 - 0.32, 0.0);
            let at = self.cat.p + Vec3::Y * 1.3;
            return Eye {
                p: at - q * Vec3::NEG_Z * 6.5,
                q,
            };
        }
        let f = self.ahead();
        let go = clamp(self.body.vel.length() / 4.0, 0.0, 1.0);
        let p = Vec3::new(
            self.body.pos.x + f.x * 0.10,
            self.eye_y.unwrap_or(1.6) + (self.stride * 2.0).sin() * 0.014 * go,
            self.body.pos.y + f.z * 0.10,
        );
        Eye {
            p,
            q: Quat::from_euler(
                EulerRot::YXZ,
                self.yaw - self.kick.x * 0.3,
                self.pitch + self.kick.y - self.recoil * 0.028,
                self.stride.cos() * 0.004 * go + self.kick.x * 0.35,
            ),
        }
    }
    fn ahead(&self) -> Vec3 {
        Vec3::new(-self.yaw.sin(), 0.0, -self.yaw.cos())
    }
    /// What the eye rests on within reach.
    fn look(&self, max: f32) -> Option<crate::Hit> {
        let e = self.eye();
        self.snow.raycast(c3(e.p), c3(e.q * Vec3::NEG_Z), max)
    }
    /// Where the hand would dig: what you look at, or the snow in front of your feet.
    fn dig_point(&self) -> (Vec3, Vec3, bool) {
        if let Some(h) = self.look(1.75).filter(|h| h.t > 0.45) {
            return (g3(h.p), g3(h.n), h.built);
        }
        let q = self.body.pos + Vec2::new(self.ahead().x, self.ahead().z) * 0.62;
        (
            Vec3::new(q.x, self.snow.f.surf(q.x, q.y), q.y),
            Vec3::Y,
            false,
        )
    }

    /// Move everything by `dt` seconds.
    pub fn update(&mut self, dt: f32, i: &Input) {
        let dt = dt.min(1.0 / 24.0);
        if dt <= 0.0 {
            return;
        }
        self.time += dt;
        self.events.clear();
        self.snow.caps.clear();
        self.meet_yourself();
        if i.cat {
            self.toggle_cat();
        }
        if i.fight {
            let lv = self.fight.level;
            self.set_fight(if self.fight.on { None } else { Some(lv) });
        }
        // knocked down: lie in the snow a while
        let lying = Input {
            crouch: true,
            ..Default::default()
        };
        let i = if self.fight.down > 0.0 { &lying } else { i };
        if self.cat.on {
            self.drive_cat(dt, i);
        } else {
            self.locomotion(dt, i);
            self.hands(dt, i);
        }
        let eye = self.eye();
        self.balls.people.clear();
        self.balls.people.push(if self.cat.on {
            [(Vec3::splat(1e4), 0.0); 5]
        } else {
            fight::targets(&self.body)
        });
        if self.fight.on {
            let (env, igloo, cat) = (&self.env, &self.igloo, &self.cat);
            let push = |s: &Snow, p: Vec2, r: f32| {
                env.push(p, r)
                    + SnowGround::new(s, env).wall_push(p, r)
                    + igloo.as_ref().map_or(Vec2::ZERO, |g| g.push(p, r))
                    + cat.push(p, r)
            };
            let me = Mark::of(
                &self.body,
                self.fight.down == 0.0 && !self.cat.on && !self.fight.demo,
            );
            self.fight.update(
                &mut self.snow,
                &mut self.balls,
                me,
                eye.p,
                dt,
                &push,
                &mut self.events,
            );
        }
        let n = self.events.len();
        self.balls
            .step(&mut self.snow, &mut self.env, eye.p, dt, &mut self.events);
        for k in n..self.events.len() {
            if let Event::Struck {
                who,
                by,
                part,
                v,
                r,
                pack,
            } = self.events[k]
            {
                let pw =
                    self.fight
                        .struck(&mut self.snow, who, by, part, v, r, pack, &mut self.events);
                if who == 0 && pw > 0.0 {
                    let side = v
                        .normalize_or(Vec3::Z)
                        .dot(Quat::from_rotation_y(self.yaw) * Vec3::X);
                    self.kick += Vec3::new(side * 0.08 * pw, 0.05 * pw, 0.0);
                }
            }
        }
        self.snow.d.spheres.clear();
        if self.fight.on {
            for f in &self.fight.rivals {
                f.body.spheres(&mut self.snow);
            }
        }
        if self.cat.here {
            self.cat.spheres(&mut self.snow);
        }
        if !self.cat.on {
            self.body.spheres(&mut self.snow);
        }
        let t = self.time;
        let base = Vec2::new(0.55 + 0.35 * (t * 0.23).sin(), 0.2 + 0.2 * (t * 0.17).sin());
        let wind = self.sample_air.map_or(base, |sample| sample(base, eye.p, t, 0.0));
        self.snow.d.wind = v3(wind.x, 0.0, wind.y);
        self.thaw(dt);
        self.snow.step(dt);
        self.env.update(&mut self.snow, &mut self.rng, eye.p, dt);
        let flakes = if self.sample_air.is_some() { wind } else { Vec2::new(0.5, 0.2) };
        self.drift += Vec3::new(dt * flakes.x, 0.0, dt * flakes.y);
    }
    /// Foreplay's own walker, slowed by the snow it wades through, with feet that leave real prints.
    fn locomotion(&mut self, dt: f32, i: &Input) {
        let p = self.body.pos;
        let (f, r) = (self.ahead(), Quat::from_rotation_y(self.yaw) * Vec3::X);
        let w =
            (Vec2::new(f.x, f.z) * i.walk.x + Vec2::new(r.x, r.z) * i.walk.y).clamp_length_max(1.0);
        self.crouch += (i.crouch as u32 as f32 - self.crouch) * (1.0 - (-dt * 11.0).exp());
        let ground = SnowGround::new(&self.snow, &self.env);
        let slow = ground.slowing(p.x, p.y, w);
        if self.cast.you.is_some() {
            return self.walk_yourself(dt, w * if self.roller.on { 0.95 } else { 3.3 });
        }
        let t = &mut self.avatar.tuning;
        let pushing = if self.roller.on { 0.42 } else { 1.0 };
        (t.walk, t.sprint, t.accel) = (3.3 * slow * pushing, 5.4 * slow * pushing, 14.0);
        let sprint =
            i.run && i.walk.x > 0.0 && self.crouch < 0.4 && !self.arms.busy() && !self.roller.on;
        let input = AvatarInput {
            mv: w,
            jump: i.jump,
            sprint,
            crouch: i.crouch && !i.run,
            aim_pitch: self.pitch,
            ..Default::default()
        };
        let was_up = !self.avatar.grounded;
        self.clock += dt;
        while self.clock >= foreplay_gameplay::SIM_DT {
            self.clock -= foreplay_gameplay::SIM_DT;
            self.avatar.step_120hz(&input, &ground, self.time);
        }
        let mut to = Vec2::new(self.avatar.pos.x, self.avatar.pos.z);
        let out = self.env.push(to, 0.28)
            + ground.wall_push(to, 0.27)
            + self.igloo.as_ref().map_or(Vec2::ZERO, |g| g.push(to, 0.28))
            + self.cat.push(to, 0.28);
        to += out;
        let floor = ground.stand(to.x, to.y);
        (self.avatar.pos.x, self.avatar.pos.z) = (to.x, to.y);
        self.body.air = if self.avatar.grounded {
            0.0
        } else {
            (self.avatar.pos.y - floor).max(0.001)
        };
        let old = self.body.pos;
        self.body.crouch = self.crouch * 0.9;
        let speed = to.distance(old) / dt;
        let depth = self.snow.f.depth(to.x, to.y);
        self.body.lean = 0.05 + 0.10 * clamp(speed / 3.0, 0.0, 1.0) * (2.0 - slow);
        self.body.walk(
            &mut self.snow,
            to,
            self.yaw + std::f32::consts::PI,
            dt,
            &mut self.events,
        );
        if was_up && self.avatar.grounded {
            self.body.stomp(&mut self.snow, &mut self.events);
            self.kick.y -= 0.06;
        }
        // wading: thighs and shins shoulder the snow aside when it is deep
        if depth > 0.34 && speed > 0.4 && self.avatar.grounded {
            let y = self.snow.f.ground_h(to.x, to.y) + depth * 0.62;
            self.snow.plough(
                (old.x, old.y),
                (to.x + 1e-4, to.y),
                0.17,
                y,
                0.45,
                0.16,
                0.8,
                dt.max(0.008),
            );
        }
        for e in &self.events {
            if let Event::Step { sink, .. } = e {
                self.kick.y -= if *sink > 0.1 {
                    0.010 + sink * 0.02
                } else {
                    0.0
                };
            }
        }
        self.stride += speed * dt * 4.2;
        self.body.pose(dt);
        let y = self.body.hip.unwrap_or(0.9) + 0.665 - 0.06 * self.crouch;
        self.eye_y = Some(
            self.eye_y
                .map_or(y, |e| lerp(e, y, 1.0 - (-dt * 16.0).exp())),
        );
        self.recoil = (self.recoil - dt * 4.5).max(0.0);
        self.kick *= (-dt * 7.0).exp();
        let want = 74.0 + 5.0 * smooth(4.0, 5.4, speed) - 5.0 * self.arms.charge;
        self.fov = lerp(self.fov.to_degrees(), want, 1.0 - (-dt * 10.0).exp()).to_radians();
    }
    /// Their own body goes, and what it has in its hands falls.
    fn leave_yourself(&mut self) {
        let Some(you) = self.cast.you.take() else { return };
        let kg = std::mem::take(&mut self.cast.kg);
        if kg > 0.0 {
            let at = you.now.ball.map_or(self.body.hands[0], |b| b.at);
            self.snow.burst(c3(at), v3(0.0, 0.3, 0.0), kg, 0.05, 0.8, 190.0, c3(Vec3::Y));
        }
    }
    /// Seen from outside, and with people here, the walker has a body like theirs.
    fn meet_yourself(&mut self) {
        let outside = (self.watch.is_some() || self.view.is_some()) && !self.cat.on;
        if !outside || self.cast.you.is_none() {
            self.mason = Default::default();
        }
        if !outside {
            self.leave_yourself();
        } else if self.cast.you.is_none()
            && let Some((build, _)) = self.cast.who.as_ref().and_then(|c| c.build(folk::YOU))
        {
            let you = folk::Actor::new(build, self.body.pos, self.body.yaw, &self.snow, 17);
            self.cast.you = Some(you);
        }
    }
    /// Their steps lead, and the rest of the walker comes along.
    fn walk_yourself(&mut self, dt: f32, go: Vec2) {
        let Some(mut you) = self.cast.you.take() else {
            return;
        };
        let builds = self.igloo.as_ref().filter(|_| self.icing).and_then(|g| self.mason.leads(g, &mut you, &self.snow));
        let builds = match (&mut self.stacker, self.roller.on) {
            (Some(s), true) => Some(s.leads(&self.roller, &mut you)),
            _ => {
                self.stacker = None;
                builds
            }
        };
        let go = builds.map_or(go, |w| w.go);
        let to = self.body.pos + go * dt;
        let ground = SnowGround::new(&self.snow, &self.env);
        let out = self.env.push(to, 0.28)
            + ground.wall_push(to, 0.27)
            + self.igloo.as_ref().map_or(Vec2::ZERO, |g| g.push(to, 0.28))
            + self.cat.push(to, 0.28);
        let go = go + (out / dt).clamp_length_max(1.5);
        let a = &self.arms;
        let busy = (a.busy() || a.has()) && !self.shovel.out;
        you.me.shovel = self.shovel.out;
        you.me.stoops = builds.map_or(0.0, |w| w.stoops);
        if !self.icing {
            you.me.block = false;
            you.me.ends = None;
            you.me.big = self.roller.on.then_some((self.roller.p, self.roller.r));
            (you.me.turns, you.me.twist) = (self.roller.q, roller::TWIST);
            you.me.skins = you.me.palms_on().filter(|_| self.roller.on).map(|on| on.map(|(n, _)| self.roller.skin(&self.snow, n)));
        }
        let rolls = self.roller.on && self.stacker.is_none();
        if rolls != you.rolls {
            you.rolls = rolls;
            if rolls {
                you.me.order(Order::Push);
            } else if self.stacker.is_none() {
                // Who puts it on top goes on from here by themselves.
                you.me.order(Order::Rise);
            }
        }
        you.me.palms = busy.then(|| [&a.left, &a.right].map(|h| (h.palm(0.0, 0.075), h.q * Vec3::NEG_Z, h.q * Vec3::Y)));
        let eye = self.eye();
        // with a shovel the back turns for a throw to the side, not the feet
        // and the blade, not the chest, is where they look
        let ahead = self.yaw + std::f32::consts::PI - if self.shovel.out { SIDE } else { 0.0 };
        let aside = (ahead - you.me.legs.place().1).cos();
        let throws = self.shovel.out && (you.me.digs() || go.length() < 0.2 && aside > 0.45);
        let wish = Wish {
            velocity: Vec3::new(go.x, 0.0, go.y),
            // who goes ahead goes where the feet point, and turns on the way
            face: builds.map(|w| w.face).or((!throws && (self.shovel.out || go.length() < 0.2 || go.dot(self.ahead_flat()) < 0.7 * go.length())).then_some(ahead)),
            look: builds.is_none().then_some(eye.p + eye.q * Vec3::NEG_Z * 3.0),
            effort: 9.0,
            ..Wish::default()
        };
        you.step(&mut self.snow, &wish, dt, &mut self.events);
        if let Some(g) = self.igloo.as_mut().filter(|_| self.icing)
            && self.mason.follows(g, &you, &self.snow, dt)
        {
            self.events.push(Event::Ice(1.0));
        }
        match self.stacker.as_mut().map(|s| s.follows(&mut self.roller, &you, dt)) {
            Some(stacker::Now::Done) => {
                self.roller.set(&mut self.snow, 0.11);
                self.events.push(Event::Pat(1.5));
                self.stacker = None;
            }
            Some(stacker::Now::Lost) => self.stacker = None,
            _ => {}
        }
        you.show_in(&mut self.body, dt);
        let y = self.body.joints[0].y;
        self.body.hip = Some(y);
        self.body.air = 0.0;
        let floor = SnowGround::new(&self.snow, &self.env).stand(self.body.pos.x, self.body.pos.y);
        self.avatar.pos = Vec3::new(self.body.pos.x, floor, self.body.pos.y);
        self.stride += self.body.vel.length() * dt * 4.2;
        // the hands work at the height of somebody who stands, and the back brings them there
        let low = you.now.wading.treads.iter().filter(|t| !t.swings).map(|t| t.at.y).fold(f32::INFINITY, f32::min);
        let up = if low.is_finite() { low } else { floor } + 0.935 + 0.665;
        self.eye_y = Some(self.eye_y.map_or(up, |e| lerp(e, up, 1.0 - (-dt * 6.0).exp())));
        self.cast.you = Some(you);
    }
    fn hands(&mut self, dt: f32, i: &Input) {
        let mut m = Moving {
            go: clamp(self.body.vel.length() / 3.5, 0.0, 1.0),
            stride: self.stride,
            hold: None,
            hold_right: None,
            clasp: false,
        };
        let free = !self.arms.busy();
        self.snowball_happens();
        if i.shovel {
            if self.shovel.out {
                self.shovel.stow(&mut self.snow);
            } else if free && !self.arms.has() && !self.roller.on {
                self.shovel.out = true;
            }
        }
        if i.igloo {
            self.toggle_igloo(free);
        }
        if self.icing && self.cast.you.is_some() {
            self.mason.left = (self.mason.left + u32::from(i.fire)).min(2);
            self.icing = self.igloo.as_ref().is_some_and(|g| !g.done());
            return self.hands_follow(dt, m);
        }
        if self.icing {
            let f2 = self.ahead_flat();
            let (eye, f) = (self.eye().p, Vec3::new(f2.x, 0.0, f2.y));
            if let Some(g) = self.igloo.as_mut()
                && let Some((h, seated)) = g.carry(dt, i.fire, eye, f)
            {
                if seated {
                    self.events.push(Event::Ice(1.0));
                }
                (m.hold_right, m.hold) = (Some(h[0]), Some(h[1]));
                return self.hands_follow(dt, m);
            }
            self.icing = false;
        }
        if self.shovel.out && self.cast.you.is_some() {
            return self.dig_yourself(i);
        }
        if self.shovel.out {
            let g = self.dig_with_shovel(dt, i);
            (m.hold_right, m.hold, m.clasp) = (Some(g.right), Some(g.left), true);
            return self.hands_follow(dt, m);
        }
        if i.roll && free {
            self.toggle_roll();
        }
        if self.cast.you.is_some() && free && !self.arms.has() && !self.roller.on && self.snowball_yourself(i) {
            return self.hands_follow(dt, m);
        }
        if self.roller.on {
            [m.hold_right, m.hold] = self.push_roller(dt).map(Some);
            return self.hands_follow(dt, m);
        }
        let first = i.fire && !self.arms.has();
        if free && self.arms.r < 0.118 && (i.scoop || first) {
            let (p, n, built) = self.dig_point();
            if built || self.snow.f.depth(p.x, p.z) > 0.04 {
                // a bigger ball takes bigger handfuls; cold powder needs one more squeeze
                let want = if first {
                    0.055
                } else {
                    lerp(0.045, 0.085, clamp(self.arms.r / 0.08, 0.0, 1.0))
                        * if built { 1.2 } else { 1.0 }
                };
                self.arms.scoop(
                    p,
                    n,
                    built && n.y < 0.7,
                    want,
                    if self.snow.f.props_at(p.x, p.z).cohesion < 0.3 {
                        3
                    } else {
                        2
                    },
                );
            }
        } else if free && i.fire {
            self.arms.wind_up();
        }
        if let (false, Some(Act::Wind { t })) = (i.fire, self.arms.act) {
            let heavy = clamp((self.arms.r - 0.045) / 0.07, 0.0, 1.0);
            self.arms
                .release(lerp(14.0, 25.0, clamp(t / 0.55, 0.0, 1.0)) * (1.0 - 0.35 * heavy));
        }
        if i.pack && free {
            self.arms.pat(3, 0.17);
        }
        if i.put && free && self.arms.has() {
            self.put_ball();
        }
        if i.smooth && free {
            m.hold = self.smooth_wall(dt);
        }
        self.mark = Vec4::ZERO;
        if i.scoop || !self.arms.has() {
            let (p, _, built) = self.dig_point();
            if !built {
                self.mark = Vec4::new(p.x, p.z, 0.55, 0.085);
            }
        }
        self.hands_follow(dt, m);
    }
    /// The arms follow what the hands are doing, and a ball wound up and let go flies.
    fn hands_follow(&mut self, dt: f32, m: Moving) {
        let eye = self.eye();
        if let Some(t) = self
            .arms
            .update(&mut self.snow, &eye, dt, &m, &mut self.events)
        {
            let v = balls::lob(t.p, self.rests_on(), t.speed)
                + Vec3::new(self.body.vel.x, 0.0, self.body.vel.y) * 0.5;
            self.recoil = 1.0;
            self.balls.throw(&mut self.snow, t, v);
        }
    }
    /// What the eye rests on, for a throw.
    fn rests_on(&self) -> Vec3 {
        let eye = self.eye();
        let d = eye.q * Vec3::NEG_Z;
        let mut far = self.snow.raycast(c3(eye.p), c3(d), 30.0).map_or(30.0, |h| h.t);
        if let Some(h) = self
            .env
            .hit(&mut Rng(1), eye.p, eye.p + d * 30.0, 0.02)
            .filter(|h| !matches!(h.what, env::Surface::Bough(_)))
        {
            far = far.min(h.t * 30.0);
        }
        eye.p + d * far.max(1.4)
    }
    /// Whether the walker's own body has a pressed ball ready to throw.
    pub fn has_a_ball(&self) -> bool {
        self.cast.you.as_ref().is_some_and(|y| self.cast.kg > 0.0 && y.me.armed() && y.me.free())
    }
    /// What the walker's own hands did with a snowball since the last time. It counts whatever they have
    /// been told to take up since then: otherwise a ball that has left the hand would be nowhere.
    fn snowball_happens(&mut self) {
        let Some(you) = self.cast.you.as_mut() else { return };
        if let Some(at) = you.now.scooped {
            self.cast.kg = you.take_up(&mut self.snow, at);
            self.events.push(Event::Scoop(1.0));
        }
        if let Some((from, v, r)) = you.now.thrown {
            let kg = std::mem::take(&mut self.cast.kg);
            let mesh = self.fight.ball.clone();
            self.balls.throw(&mut self.snow, arms::Thrown { p: from, q: Quat::IDENTITY, speed: v.length(), r, kg, pack: 0.65, mesh }, v);
            self.events.push(Event::Throw(0.4));
        }
    }
    /// The walker's own body takes snow with both hands, presses it and throws it, as the rivals do.
    /// Whether it has anything to do with that now; what it has no move for is left to the hands alone.
    fn snowball_yourself(&mut self, i: &Input) -> bool {
        let asks = !std::mem::replace(&mut self.cast.fires, i.fire) && i.fire;
        let (to, ready) = (self.rests_on(), self.has_a_ball());
        let (p, _, built) = self.dig_point();
        let snow = self.snow.f.depth(p.x, p.z) > 0.04;
        let Some(you) = self.cast.you.as_mut() else { return false };
        you.me.aim(to);
        if ready && i.put {
            // from here on it is one of the balls that become part of what is built
            if let Some(b) = you.me.drop_ball() {
                let kg = std::mem::take(&mut self.cast.kg);
                self.arms.given(&mut self.snow, kg, b.at, b.turn);
            }
            self.put_ball();
        } else if ready && asks {
            you.me.order(Order::Throw(to));
        } else if self.cast.kg == 0.0 && you.me.free() && (i.scoop || asks) {
            if built || !snow {
                return false;
            }
            you.me.order(Order::Scoop);
        }
        self.cast.kg > 0.0 || !self.cast.you.as_ref().is_some_and(|y| y.me.free())
    }
    /// Start a big ball from the snow at your feet, or leave the one you are rolling.
    fn toggle_roll(&mut self) {
        if self.stacker.is_some() {
            return;
        }
        if self.roller.on {
            // on top of a ball already built, if you look at one and this one is small enough
            let top = self.look(if self.cast.you.is_some() { 5.0 } else { 2.4 }).filter(|h| h.built && self.roller.r < 0.42);
            match top {
                Some(h) if self.cast.you.is_some() => {
                    let top = self.crown(g3(h.p));
                    self.stacker = Some(stacker::Stacker::new(top + Vec3::Y * (self.roller.r * 0.70)));
                    return;
                }
                Some(h) => self.roller.stack(&mut self.snow, g3(h.p), 0.11),
                None => self.roller.set(&mut self.snow, 0.11),
            };
            self.events.push(Event::Pat(1.5));
            return;
        }
        if self.arms.has() {
            return;
        }
        let q = self.body.pos + self.ahead_flat() * 0.55;
        if self.snow.f.depth(q.x, q.y) > 0.05 {
            // Nobody walks bent down to a ball as small as a fist: with a body to bend they first heap up
            // one that reaches their shins.
            let r = if self.cast.you.is_some() { 0.17 } else { 0.11 };
            self.roller.start(&mut self.snow, q.x, q.y, r);
            self.events.push(Event::Scoop(0.8));
        }
    }
    /// You are putting a ball on top of another.
    #[must_use]
    pub fn stacks(&self) -> bool {
        self.stacker.is_some()
    }
    /// The highest built snow round about `p`: the middle of its top.
    fn crown(&self, p: Vec3) -> Vec3 {
        let tops: Vec<Vec3> = (0..17 * 17)
            .filter_map(|k| {
                let o = Vec3::new((k % 17 - 8) as f32, 0.0, (k / 17 - 8) as f32) * 0.04;
                self.snow.raycast(c3(p + o + Vec3::Y), c3(Vec3::NEG_Y), 2.0).filter(|h| h.built).map(|h| g3(h.p))
            })
            .collect();
        let y = tops.iter().map(|t| t.y).fold(p.y, f32::max);
        let near: Vec<Vec3> = tops.into_iter().filter(|t| t.y > y - 0.05).collect();
        if near.is_empty() { p } else { (near.iter().sum::<Vec3>() / near.len() as f32).with_y(y) }
    }
    /// Keep the ball just ahead of you; returns where the right and left palms rest on it.
    fn push_roller(&mut self, dt: f32) -> [(Vec3, Vec3, Vec3); 2] {
        let f = self.ahead_flat();
        let mut t = self.body.pos + f * (0.42 + self.roller.r);
        if let Some(you) = &self.cast.you {
            // it goes where the palms push it, and waits until they are on it
            t = you.me.pushes().map_or(Vec2::new(self.roller.p.x, self.roller.p.z), |p| Vec2::new(p.x, p.z));
        }
        let (dx, dz) = (t.x - self.roller.p.x, t.y - self.roller.p.z);
        self.roller.roll(&mut self.snow, dx, dz, dt);
        let a = Vec3::new(f.x, 0.0, f.y);
        self.roller.hands(a)
    }
    fn toggle_cat(&mut self) {
        if self.cat.on {
            // climb out on the left of the cab
            let (p, yaw) = (self.cat.p, self.cat.yaw);
            let f = Vec3::new(yaw.sin(), 0.0, yaw.cos());
            let at = p + Vec3::new(f.z, 0.0, -f.x) * 1.1 + f * 0.3;
            self.cat.on = false;
            self.cat.v = 0.0;
            self.yaw = yaw + std::f32::consts::PI;
            self.place_walker(Vec2::new(at.x, at.z));
            return;
        }
        if self.arms.busy() || self.arms.has() || self.roller.on {
            return;
        }
        if self.shovel.out {
            self.shovel.stow(&mut self.snow);
        }
        self.icing = false;
        let f = self.ahead_flat();
        if !self.cat.here || Vec2::new(self.cat.p.x, self.cat.p.z).distance(self.body.pos) > 4.0 {
            let p = self.body.pos + f * 1.2;
            self.cat.warp(
                clamp(p.x, -17.0, 17.0),
                clamp(p.y, -17.0, 17.0),
                f.x.atan2(f.y),
            );
        }
        self.cat.on = true;
        self.pitch = 0.0;
    }
    fn place_walker(&mut self, at: Vec2) {
        self.leave_yourself();
        let y = SnowGround::new(&self.snow, &self.env).stand(at.x, at.y);
        self.avatar.pos = Vec3::new(at.x, y, at.y);
        self.body.pos = at;
        self.body.vel = Vec2::ZERO;
        self.eye_y = None;
    }
    fn drive_cat(&mut self, dt: f32, i: &Input) {
        let env = &self.env;
        let up = if i.crouch { 1.0 } else { 0.0 };
        self.cat
            .drive(&mut self.snow, i.walk.x, -i.walk.y, up, dt, |q| {
                env.push(q, 1.15)
            });
        let cast = &self.cast.who;
        let crew = self.cast.crew.get_or_insert_with(|| {
            let build = cast.as_ref().and_then(|c| c.build(folk::YOU));
            machine::Crew::new(build.map_or_else(|| Build::plain(1.75), |b| b.0))
        });
        crew.step(&self.cat, i.walk.x, -i.walk.y, dt);
        self.body.pos = Vec2::new(self.cat.p.x, self.cat.p.z);
        self.avatar.pos = self.cat.p;
        self.body.vel = Vec2::ZERO;
    }
    /// Whoever builds by hand has nothing more to set.
    pub fn waits_for_a_block(&self) -> bool {
        self.mason.left == 0
    }
    /// The igloo some time later: all but the last `left` blocks are in their places.
    pub fn igloo_up_to(&mut self, left: usize) {
        let Some(g) = self.igloo.as_mut() else { return };
        let n = g.blocks.len().saturating_sub(left);
        if n <= g.placed {
            return;
        }
        g.drop_held();
        (g.placed, g.changes) = (n, g.changes.wrapping_add(1));
        self.mason = Default::default();
        if let Some(you) = &mut self.cast.you {
            you.me.unload();
        }
        // The ice leans in over the wall: whoever stood at the wall would have their head in it by now.
        let (mid, room) = (Vec2::new(g.c.x, g.c.z), g.size.inner);
        let from = self.body.pos - mid;
        if self.cast.you.is_some() && (MIDDLE..room).contains(&from.length()) {
            self.leave_yourself();
            self.body.pos = mid + from.normalize() * MIDDLE;
            self.meet_yourself();
        }
    }
    fn toggle_igloo(&mut self, free: bool) {
        if self.icing {
            self.icing = false;
            if let Some(g) = self.igloo.as_mut() {
                g.drop_held();
            }
            self.mason = Default::default();
            if let Some(you) = &mut self.cast.you {
                you.me.unload();
            }
            return;
        }
        if !free || self.arms.has() || self.roller.on || self.shovel.out {
            return;
        }
        if self.igloo.as_ref().is_none_or(|g| g.done()) {
            let f = self.ahead_flat();
            // one to stand in for somebody whose own hands set the blocks
            let (size, far) = if self.cast.you.is_some() { (igloo::Size::TALL, 3.4) } else { (igloo::Size::SMALL, 2.6) };
            let p = self.body.pos + f * far;
            let (x, z) = (clamp(p.x, -16.0, 16.0), clamp(p.y, -16.0, 16.0));
            let mut g = Igloo::sized(&mut self.snow, x, z, (-f.x).atan2(-f.y), size);
            g.outline = self.cast.you.is_none();
            // what was thrown up round it comes to rest before anybody sees it
            for _ in 0..90 {
                self.snow.step(1.0 / 60.0);
            }
            self.igloo = Some(g);
            self.igloo_gen = self.igloo_gen.wrapping_add(1);
        }
        self.icing = true;
    }
    /// The walker's own body holds the shovel: it is told what to do, and the snow does what the blade does.
    fn dig_yourself(&mut self, i: &Input) {
        let lays = self.look(3.6).map(|h| g3(h.p));
        let Some(you) = self.cast.you.as_mut() else {
            return;
        };
        let loaded = self.shovel.kg > 0.4;
        if (i.fire || i.scoop) && you.me.free() {
            let (_, yaw, _) = you.me.legs.place();
            you.lays = None;
            if loaded && i.scoop && lays.is_some() {
                you.lays = lays;
                you.me.order(Order::Lay(lays.unwrap_or_default()));
            } else if loaded {
                // to the side they look to, and else to their left
                let turn = (self.yaw + std::f32::consts::PI - SIDE - yaw + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
                you.me.order(Order::Heave(if turn.abs() < 0.1 { 0.8 } else { turn.clamp(-0.95, 0.95) }));
            } else if i.fire {
                you.me.order(Order::Dig(0.24));
            }
        }
        let Some(t) = you.now.shovel else { return };
        let to = you.lays;
        let mut heard = vec![];
        self.shovel.held(&mut self.snow, [t.tip, t.grip, t.face], t.cuts, &mut heard);
        if t.lets_go {
            self.shovel.let_go(&mut self.snow, t.speed, to, &mut heard);
        }
        self.hear(heard);
    }
    fn hear(&mut self, heard: Vec<shovel::Sound>) {
        for h in heard {
            self.events.push(match h {
                shovel::Sound::Cut(a) => Event::Scoop(a),
                shovel::Sound::Heave(a) => Event::Throw(a),
                shovel::Sound::Lay(a) => Event::Pat(a),
            });
        }
    }
    fn dig_with_shovel(&mut self, dt: f32, i: &Input) -> shovel::Grip {
        let eye = self.eye();
        let f2 = self.ahead_flat();
        let f = Vec3::new(f2.x, 0.0, f2.y);
        let dir = eye.q * Vec3::NEG_Z;
        let vel = Vec3::new(self.body.vel.x, 0.0, self.body.vel.y);
        let looks = [2.3f32, 3.6].map(|d| self.look(d).map(|h| (g3(h.p), h.built)));
        let look = |d: f32| if d < 2.5 { looks[0] } else { looks[1] };
        let mut heard = vec![];
        let g = self.shovel.work(
            &mut self.snow,
            dt,
            i.fire,
            i.scoop,
            eye.p,
            f,
            look,
            dir,
            vel,
            &mut heard,
        );
        self.hear(heard);
        g
    }
    /// Straight ahead along the ground, as (x, z).
    fn ahead_flat(&self) -> Vec2 {
        let a = self.ahead();
        Vec2::new(a.x, a.z).normalize_or(Vec2::NEG_Y)
    }
    /// Set the ball down where you look; it becomes part of what is built there.
    fn put_ball(&mut self) {
        let Some(h) = self.look(2.2) else { return };
        let p = g3(h.p) + g3(h.n) * (self.arms.r * 0.55);
        self.snow
            .world_ball(arms::HELD, c3(p), self.arms.ball_q.to_array(), 0.06);
        self.events.push(Event::Pat(1.2));
        self.arms.drop_ball(&mut self.snow);
        self.arms.cake(0.02);
    }
    fn smooth_wall(&mut self, dt: f32) -> Option<(Vec3, Vec3, Vec3)> {
        let h = self.look(1.9).filter(|h| h.built)?;
        let (t, n) = (self.time * 5.5, g3(h.n));
        let u = n.cross(Vec3::Y).normalize_or(Vec3::X);
        let v = u.cross(n);
        let p = g3(h.p) + u * (t.sin() * 0.09) + v * ((t * 2.0).sin() * 0.035);
        self.snow.world_pad(c3(p), 0.15, clamp(dt * 9.0, 0.0, 1.0));
        self.pad -= dt;
        if self.pad < 0.0 {
            self.pad = 0.29;
            self.events.push(Event::Pat(0.55));
            self.snow.grain(
                c3(p + n * 0.03),
                v3(n.x * 0.4, 0.1, n.z * 0.4),
                0.002,
                0.0,
                2.0,
                false,
            );
            self.arms.cake(0.01);
        }
        Some((p + n * 0.004, -n, v + u * 0.25))
    }

    /// Snow made or lost by mistake since the start, in kilograms; balls in the air and in
    /// rivals' hands count.
    pub fn drift(&self) -> f64 {
        self.snow.ledger().drift
            + self.balls.list.iter().map(|b| b.kg as f64).sum::<f64>()
            + self.fight.held()
            + f64::from(self.cast.kg)
    }
    /// Back to a fresh clearing at `temp` degrees: the snow, the walls and every tool put away.
    /// The trees and the drawing stay.
    pub fn reset(&mut self, temp: f32) {
        self.fight.stop(&mut self.snow);
        self.balls.list.clear();
        self.igloo = None;
        self.snow.f.shade.clear();
        self.icing = false;
        self.igloo_gen = self.igloo_gen.wrapping_add(1);
        (self.cat.on, self.cat.here, self.cat.v) = (false, false, 0.0);
        self.roller = Roller::default();
        self.stacker = None;
        self.shovel = Shovel::new(&mut self.snow, 230.0);
        self.arms.drop_ball(&mut self.snow);
        self.leave_yourself();
        self.snow.reset(temp);
        self.wipe = true;
        for (a, b, h, th, crenel) in WALLS {
            self.wall(a.into(), b.into(), h, th, crenel);
        }
        self.warp(Vec2::new(0.0, 9.3), 0.0);
        (self.pitch, self.kick, self.recoil) = (0.0, Vec3::ZERO, 0.0);
        self.view = None;
    }
    /// Start a snowball fight at `level`, or end it with None.
    pub fn set_fight(&mut self, level: Option<Level>) {
        match level {
            Some(lv) => self.fight.start(&mut self.snow, lv),
            None => self.fight.stop(&mut self.snow),
        }
    }

    // ---- drawing ----
    fn show(&mut self, r: &mut Renderer) -> Shown {
        machine::Machine::prepare();
        let s = &mut self.snow;
        let (right, left, skin) = glove::build(s, 0.0025);
        let (body, body_skin) = body::build(s);
        let sleeves = [-0.45, 0.0].map(|from| glove::sleeve(s, from));
        let none = Mesh::default();
        Shown {
            gloves: [
                r.skinned(&right.v, &right.i, Some(&skin)),
                r.skinned(&left.v, &left.i, Some(&skin)),
            ],
            sleeves: [r.mesh(&sleeves[0]), r.mesh(&sleeves[1])],
            body: r.skinned(&body.v, &body.i, Some(&body_skin)),
            ball: r.mesh(&none),
            bank: self.arms.bank.iter().map(|m| r.mesh(m)).collect(),
            ball_seen: u32::MAX,
            roller: r.mesh(&none),
            roller_seen: u32::MAX,
            shovel: r.mesh(&self.shovel.mesh),
            heaps: self.shovel.heaps.iter().map(|m| r.mesh(m)).collect(),
            ice_seated: {
                let id = r.mesh(&none);
                r.hang_ice(id);
                id
            },
            ice_moving: {
                let id = r.mesh(&none);
                r.hang_ice(id);
                id
            },
            ice_seen: (u32::MAX, u32::MAX),
            cat: None,
            rival_ball: r.mesh(&self.fight.ball),
            folk: vec![],
            bricks: HashMap::new(),
            flying: HashMap::new(),
            spare: vec![],
        }
    }
    /// Everything to draw, seen through the player's eyes.
    pub fn frame(&mut self, r: &mut Renderer) -> Frame {
        let mut sh = match self.shown.take() {
            Some(s) => s,
            None => self.show(r),
        };
        let own = self.eye();
        let first = self.watch.is_none() && self.view.is_none();
        let eye = self.watch.map_or(own, |(d, turn)| {
            let yaw = self.yaw + std::f32::consts::PI + turn;
            let at = Vec3::new(self.body.pos.x, 0.95, self.body.pos.y);
            let q = Quat::from_euler(EulerRot::YXZ, yaw, -0.06, 0.0);
            Eye {
                p: at - q * Vec3::NEG_Z * d + Vec3::Y * 0.1,
                q,
            }
        });
        let eye = self.view.map_or(eye, |v| {
            let d = (v.at - v.p).normalize_or(Vec3::NEG_Z);
            Eye {
                p: v.p,
                q: Quat::from_euler(
                    EulerRot::YXZ,
                    (-d.x).atan2(-d.z),
                    d.y.clamp(-1.0, 1.0).asin(),
                    0.0,
                ),
            }
        });
        let ahead = eye.q * Vec3::NEG_Z;
        let flicker = 0.92 + 0.08 * (self.time * 7.3).sin() * (self.time * 3.1).sin();
        let mut f = Frame {
            eye: eye.p,
            turn: eye.q,
            fov: self.view.map_or(self.fov, |v| v.fov.to_radians()),
            time: self.time,
            wet: smooth(-0.8, 2.0, self.snow.f.temp),
            near: (eye.p + ahead * 1.6, 3.2),
            mark: if first { self.mark } else { Vec4::ZERO },
            cab: if self.cat.here { machine::cab(&self.cat) } else { Vec4::ZERO },
            flake_wind: self.drift,
            wake: eye.p.extend(0.25),
            focus: (2.0, 0.0),
            ..Default::default()
        };
        f.lamps[0] = (
            self.env.lamp,
            1.6 * r.light.lamp * flicker,
            Vec3::new(1.0, 0.50, 0.17),
        );
        self.env.draw(r, &mut self.snow, &mut f);
        // built snow: bricks that changed are meshed again, at most 32 a frame once things are running: a ball
        // set down is all there at once
        let built = Mat::snow(0.31, 0.06, 1.0, 0.16);
        if std::mem::take(&mut self.wipe) {
            for (_, m) in sh.bricks.drain() {
                r.refill(m, &[], &[]);
                sh.spare.push(m);
            }
            for (_, m) in sh.flying.drain() {
                sh.spare.push(m);
            }
        }
        for _ in 0..if sh.bricks.is_empty() { 4096 } else { 32 } {
            let id = self.snow.w.next_mesh();
            if id < 0 {
                break;
            }
            let m = &self.snow.w.mesh;
            match sh.bricks.get(&(id as usize)) {
                Some(b) => r.refill(*b, &m.v, &m.i),
                None if m.i.is_empty() => {}
                None => {
                    let b = match sh.spare.pop() {
                        Some(b) => {
                            r.refill(b, &m.v, &m.i);
                            b
                        }
                        None => r.mesh(m),
                    };
                    sh.bricks.insert(id as usize, b);
                }
            }
        }
        f.draws.extend(sh.bricks.values().map(|m| Draw {
            mesh: *m,
            paint: Paint::Snow,
            mat: built,
            cast: true,
            show: true,
        }));
        // balls in the air
        let list = &self.balls.list;
        let spare = &mut sh.spare;
        sh.flying.retain(|k, m| {
            list.iter().any(|b| b.id == *k) || {
                spare.push(*m);
                false
            }
        });
        for b in list {
            let id = *sh.flying.entry(b.id).or_insert_with(|| match spare.pop() {
                Some(m) => {
                    r.refill(m, &b.mesh.v, &b.mesh.i);
                    m
                }
                None => r.mesh(&b.mesh),
            });
            f.draws.push(Draw {
                mesh: id,
                paint: Paint::Snow,
                mat: Mat::snow(0.36, 0.14, 1.0, 0.0).at(b.p, b.q, 1.0),
                cast: true,
                show: true,
            });
        }
        // the shovel and its load
        if self.shovel.out {
            let sv = &self.shovel;
            f.draws.push(Draw {
                mesh: sh.shovel,
                paint: Paint::Stuff,
                mat: Mat::stuff(
                    -1.0,
                    Vec3::new(0.32, 0.34, 0.37),
                    Vec3::new(0.36, 0.23, 0.12),
                )
                .at(sv.p, sv.q, 1.0),
                cast: true,
                show: true,
            });
            if let Some(k) = sv.heap {
                f.draws.push(Draw {
                    mesh: sh.heaps[k],
                    paint: Paint::Snow,
                    mat: Mat::snow(0.27, 0.2, 1.0, 0.0).at(sv.load_at(), sv.q, 1.0),
                    cast: true,
                    show: true,
                });
            }
        }
        // the igloo: blocks set, and the one in hand with the outline of its place
        let ice_gen =
            self.igloo.as_ref().map_or(0, |g| g.changes) ^ self.igloo_gen.wrapping_mul(7919);
        if sh.ice_seen.0 != ice_gen {
            sh.ice_seen.0 = ice_gen;
            let m = self
                .igloo
                .as_ref()
                .map(|g| g.seated_mesh())
                .unwrap_or_default();
            r.refill(sh.ice_seated, &m.v, &m.i);
        }
        match self.igloo.as_ref().filter(|_| self.icing) {
            Some(g) => {
                let m = g.moving_mesh();
                r.refill(sh.ice_moving, &m.v, &m.i);
                sh.ice_seen.1 = 1;
            }
            None if sh.ice_seen.1 != 0 => {
                r.refill(sh.ice_moving, &[], &[]);
                sh.ice_seen.1 = 0;
            }
            None => {}
        }
        // a big ball being rolled
        if self.roller.on {
            if sh.roller_seen != self.roller.changes {
                sh.roller_seen = self.roller.changes;
                let m = self.roller.mesh_of(&self.snow);
                r.refill(sh.roller, &m.v, &m.i);
            }
            f.draws.push(Draw {
                mesh: sh.roller,
                paint: Paint::Snow,
                mat: Mat::snow(0.32, 0.06, 1.0, 0.0).at(self.roller.p, self.roller.q, 1.0),
                cast: true,
                show: true,
            });
        }
        // hands and what they hold
        let a = &self.arms;
        if sh.ball_seen != a.changes {
            sh.ball_seen = a.changes;
            r.refill(sh.ball, &a.mesh.v, &a.mesh.i);
        }
        if a.has() {
            f.draws.push(Draw {
                mesh: sh.ball,
                paint: Paint::Snow,
                mat: Mat::snow(0.33, 0.16, 1.0, 0.0).at(a.ball_p, a.ball_q, 1.0),
                cast: true,
                show: true,
            });
        }
        if let Some((k, p, q, scale)) = a.handful() {
            f.draws.push(Draw {
                mesh: sh.bank[k],
                paint: Paint::Snow,
                mat: Mat::snow(0.24, 0.30, 1.0, 0.0).at(p, q, scale),
                cast: true,
                show: true,
            });
        }
        // the snowcat
        if self.cat.here {
            let m = sh.cat.get_or_insert_with(|| machine::Machine::new(r));
            m.draws(&self.cat, self.cast.crew.as_ref(), self.time, &mut f.draws);
            if self.cat.on {
                // the sharp shadows go to the machine
                f.near = (machine::inside(&self.cat, Vec3::new(0.0, 0.8, 0.5)), 3.0);
            }
        }
        // everybody whom the cast plays
        if let Some(cast) = &mut self.cast.who {
            let rivals = self.fight.rivals.iter().filter(|_| self.fight.on).map(|f| f.actor.as_ref());
            let you = (!first).then_some(self.cast.you.as_ref()).flatten();
            let now: Vec<_> = rivals.enumerate().chain([(folk::YOU, you)]).filter_map(|(k, a)| Some((k, &a?.now))).collect();
            let since = self.time - self.cast.drawn;
            let mut played = cast.draw(&now, since);
            let mut who: Vec<usize> = now.iter().map(|n| n.0).collect();
            if let Some(c) = self.cast.crew.as_ref().filter(|_| self.cat.on) {
                who.push(folk::YOU);
                played.push(cast.drive(&c.now, since));
            }
            self.cast.drawn = self.time;
            for (k, seen) in who.iter().zip(&played) {
                sh.folk.resize_with(sh.folk.len().max(k + 1), Vec::new);
                for (n, one) in seen.iter().enumerate() {
                    if sh.folk[*k].len() == n {
                        sh.folk[*k].push(r.mesh(&Mesh::default()));
                    }
                    r.folk(sh.folk[*k][n], one.seen_from(eye.p).as_flattened(), &one.tris, &one.colours);
                    let mut mat = Mat::stuff(0.0, Vec3::ONE, Vec3::ONE);
                    mat.cake.x = f32::from(u8::from(self.cat.on && *k == folk::YOU));
                    f.draws.push(Draw {
                        mesh: sh.folk[*k][n],
                        paint: Paint::Folk,
                        mat,
                        cast: true,
                        show: true,
                    });
                }
            }
        }
        // the balls in people's hands
        if let Some(b) = self.cast.you.as_ref().filter(|_| !first).and_then(|y| y.now.ball) {
            f.draws.push(Draw {
                mesh: sh.rival_ball,
                paint: Paint::Snow,
                mat: Mat::snow(0.15 + 0.2 * b.pressed, 0.16, 1.0, 0.0).at(b.at, b.turn, b.radius / 0.05),
                cast: true,
                show: true,
            });
        }
        // the rivals
        if self.fight.on {
            for fr in &self.fight.rivals {
                if let Some(a) = &fr.actor {
                    if let Some(b) = a.now.ball {
                        f.draws.push(Draw {
                            mesh: sh.rival_ball,
                            paint: Paint::Snow,
                            mat: Mat::snow(0.15 + 0.2 * b.pressed, 0.16, 1.0, 0.0).at(b.at, b.turn, b.radius / 0.05),
                            cast: true,
                            show: true,
                        });
                    }
                    continue;
                }
                let mut mat = Mat::stuff(-2.0, fr.coat, fr.knit);
                mat.cake.w = 0.5;
                mat.tint.z = f.bones.len() as f32;
                f.bones.extend_from_slice(&fr.body.bones);
                f.draws.push(Draw {
                    mesh: sh.body,
                    paint: Paint::Skin,
                    mat,
                    cast: true,
                    show: true,
                });
                if fr.armed {
                    f.draws.push(Draw {
                        mesh: sh.rival_ball,
                        paint: Paint::Snow,
                        mat: Mat::snow(0.33, 0.16, 1.0, 0.0).at(fr.ball_at(), Quat::IDENTITY, 1.0),
                        cast: true,
                        show: true,
                    });
                }
            }
        }
        // the walker, unless in the cab
        if !self.cat.on && (first || self.cast.you.is_none()) {
            let coat = Vec3::new(0.05, 0.16, 0.30);
            let wool = Vec3::new(0.52, 0.035, 0.035);
            for (mesh, h) in sh.gloves.iter().zip([&a.right, &a.left]) {
                let mut mat = Mat::stuff(0.0, wool, wool);
                mat.cake = Vec4::new(h.cake, 1.0, h.side * 3.0 + 5.0, 0.0);
                mat.tint.z = f.bones.len() as f32;
                f.bones.extend_from_slice(&h.bones);
                f.draws.push(Draw {
                    mesh: *mesh,
                    paint: Paint::Skin,
                    mat,
                    cast: true,
                    show: first,
                });
            }
            for (p, q) in a.sleeves(&own) {
                // the long sleeve is only for the eye; its shadow ends at the elbow like an arm's
                let mat = Mat::stuff(1.0, coat, coat).at(p, q, 1.0);
                f.draws.push(Draw {
                    mesh: sh.sleeves[0],
                    paint: Paint::Stuff,
                    mat,
                    cast: false,
                    show: first,
                });
                f.draws.push(Draw {
                    mesh: sh.sleeves[1],
                    paint: Paint::Stuff,
                    mat,
                    cast: true,
                    show: false,
                });
            }
            let mut mat = Mat::stuff(-2.0, coat, Vec3::new(0.50, 0.03, 0.03));
            // the arms and head are the eye's own
            mat.col2.w = first as u32 as f32;
            mat.cake.w = 0.5;
            mat.tint.z = f.bones.len() as f32;
            f.bones.extend_from_slice(&self.body.bones);
            f.draws.push(Draw {
                mesh: sh.body,
                paint: Paint::Skin,
                mat,
                cast: true,
                show: true,
            });
        }
        self.shown = Some(sh);
        f
    }
}
