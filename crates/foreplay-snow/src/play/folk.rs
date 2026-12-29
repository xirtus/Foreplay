//! Rivals with a body of their own: [`foreplay_motion::snowball::Thrower`] moves them through the
//! snow that is really there, and a [`Cast`] says how they are built and what they look like. A
//! program that has finished people hands their cast to [`super::Play::invite`]; without one the
//! rivals keep the drawn figure of [`super::body`].
use super::body::Body;
use super::{Event, c3};
use crate::field::rho_for_pressure;
use crate::{Snow, v3};
use bevy_math::{Quat, Vec2, Vec3};
use foreplay_motion::cab::Driving;
use foreplay_motion::duo::Build;
use foreplay_motion::snowball::{Playing, Thrower};
use foreplay_motion::wade::Wish;

/// Under one boot that carries everything, kPa.
const BOOT: f32 = 42.0;

/// What a surface of somebody is made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Made {
    Cloth,
    /// leather, metal and eyes
    Shiny,
    Skin,
    Hair,
}
/// A surface of somebody at this moment, in the world.
#[derive(Clone, Debug, Default)]
pub struct Surface {
    /// place, way out, [`Made`] and how far it gives way ([`Self::gives_way`]), for each point
    pub(crate) points: Vec<[f32; 8]>,
    /// linear
    pub(crate) colours: Vec<[f32; 3]>,
    pub tris: Vec<u32>,
}
impl Surface {
    /// With room for so many points.
    #[must_use]
    pub fn new(points: usize, tris: Vec<u32>) -> Self {
        Surface { points: Vec::with_capacity(points), colours: Vec::with_capacity(points), tris }
    }
    /// The same somewhere else.
    #[must_use]
    pub fn moved(mut self, at: Vec3, turn: Quat) -> Self {
        for p in &mut self.points {
            let (q, n) = (at + turn * Vec3::new(p[0], p[1], p[2]), turn * Vec3::new(p[3], p[4], p[5]));
            p[..6].copy_from_slice(&[q.x, q.y, q.z, n.x, n.y, n.z]);
        }
        self
    }
    /// Where this says how many metres, whatever else is there so close behind it is seen instead: a
    /// fold of the trousers never looks through the jacket over it.
    pub fn gives_way(&mut self, by: impl Fn(Vec3) -> f32) {
        for p in &mut self.points {
            p[7] = by(Vec3::new(p[0], p[1], p[2]));
        }
    }
    /// The points as somebody at `eye` sees them: what gives way goes straight back from there, so it
    /// stays where it is in the picture.
    pub(crate) fn seen_from(&self, eye: Vec3) -> Vec<[f32; 8]> {
        self.points.iter().map(|p| {
            let at = Vec3::new(p[0], p[1], p[2]);
            let q = at + (at - eye).normalize_or_zero() * p[7];
            [q.x, q.y, q.z, p[3], p[4], p[5], p[6], 0.0]
        }).collect()
    }
    pub fn point(&mut self, at: Vec3, out: Vec3, colour: Vec3, made: Made) {
        self.points.push([at.x, at.y, at.z, out.x, out.y, out.z, f32::from(made as u8), 0.0]);
        self.colours.push(colour.into());
    }
}
/// The number of whoever walks, after the three rivals.
pub const YOU: usize = 3;
/// The people who play the rivals and the walker.
pub trait Cast {
    /// How rival `who`, or [`YOU`], is built, and what they are called.
    fn build(&self, who: usize) -> Option<(Build, &'static str)>;
    /// Everything there is to see of each, `dt` seconds after the last time. All at once, so that
    /// they can share the cores.
    fn draw(&mut self, now: &[(usize, &Playing)], dt: f32) -> Vec<Vec<Surface>>;
    /// The same of [`YOU`] in the cab of the snowcat. Nobody is seen there unless a cast has somebody.
    fn drive(&mut self, _now: &Driving, _dt: f32) -> Vec<Surface> {
        vec![]
    }
}

/// The body of one rival.
pub struct Actor {
    pub me: Thrower,
    pub now: Playing,
    /// they were told to push a big ball
    pub rolls: bool,
    /// where what is on their shovel goes
    pub lays: Option<Vec3>,
    boots: [Vec3; 2],
}
impl std::fmt::Debug for Actor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Actor").field("at", &self.me.legs.place().0).finish_non_exhaustive()
    }
}

/// How high a boot stands that carries `load` of its owner: snow gives way until it is dense enough.
fn under(s: &Snow, x: f32, z: f32, load: f32) -> f32 {
    let top = s.f.surf(x, z);
    if load <= 0.0 {
        return top;
    }
    let left = (s.f.density(x, z) / rho_for_pressure(BOOT * load)).min(1.0);
    top - s.f.depth(x, z) * (1.0 - left)
}

impl Actor {
    pub fn new(build: Build, at: Vec2, yaw: f32, s: &Snow, seed: u32) -> Actor {
        let mut me = Thrower::new(build, Vec3::new(at.x, 0.0, at.y), yaw, &|x, z, l| under(s, x, z, l), seed);
        // so that there is somebody to see at once
        let mut now = Playing::default();
        me.step(1.0 / 60.0, &Wish::default(), &|x, z, l| under(s, x, z, l), &mut now);
        let boots = now.wading.treads.map(|foot| foot.at);
        Actor {
            me,
            now,
            rolls: false,
            lays: None,
            boots,
        }
    }
    /// Move on, and do to the snow what boots and shins do.
    pub fn step(&mut self, s: &mut Snow, wish: &Wish, dt: f32, out: &mut Vec<Event>) {
        self.me.step(dt, wish, &|x, z, l| under(s, x, z, l), &mut self.now);
        let [length, width] = self.me.legs.boot_size();
        for (t, was) in self.now.wading.treads.into_iter().zip(&mut self.boots) {
            if t.lands {
                let seed = (s.d.rng.f() * 1e6) as u32;
                let r = s.stamp_foot(t.at.x, t.at.z, t.yaw, length, width, BOOT, seed);
                out.push(Event::Step {
                    sink: r.sink,
                    crust: r.broke,
                });
            } else if t.swings && s.f.surf(t.at.x, t.at.z) > t.at.y + 0.02 && was.distance(t.at) < 0.3 {
                // the boot drags the lip of the last print with it
                s.plough((was.x, was.z), (t.at.x + 1e-4, t.at.z), width * (0.075 / 0.115), t.at.y, 0.45, 0.32, 0.9, dt.max(0.008));
            }
            *was = t.at;
        }
    }
    /// Where things are, for whoever aims at them, pushes snow or hits them.
    pub fn show_in(&self, b: &mut Body, dt: f32) {
        let (at, yaw, _) = self.me.legs.place();
        let to = Vec2::new(at.x, at.z);
        b.vel = (to - b.pos) / dt.max(1e-4);
        (b.pos, b.yaw) = (to, yaw);
        let g = &self.now.wading.body;
        let sk = &self.me.build().sk;
        let find = |n: &str| sk.find(&[n]).and_then(|j| g.pos.get(j)).copied().unwrap_or(at + Vec3::Y);
        b.joints = ["Hips", "Chest", "Head", "RightShin", "LeftShin", "RightFoot", "LeftFoot"].map(find);
        b.hands = ["RightHand", "LeftHand"].map(find);
    }
    /// Snow comes off the ground between both hands: what of it they keep, kg.
    pub fn take_up(&self, s: &mut Snow, p: Vec3) -> f32 {
        let y = s.f.surf(p.x, p.z);
        let kg = s.f.carve(p.x, y + 0.015, p.z, 0.10, 0.10, 0.09, 0.0, 0.8);
        let keeps = kg.min(0.16);
        if kg > keeps {
            let fwd = Quat::from_rotation_y(self.me.legs.place().1) * Vec3::Z;
            s.burst(v3(p.x, y + 0.05, p.z), c3(Vec3::Y * 0.9 - fwd * 0.3), kg - keeps, 0.07, 0.7, 190.0, c3(Vec3::Y));
        }
        keeps
    }
}
