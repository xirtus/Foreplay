// SPDX-License-Identifier: MPL-2.0
//! Somebody with a body of their own builds the igloo: they lift each block off the floor, carry it to
//! its place and set it, from inside, as snow houses are built. The last arch stones are set from
//! outside, before the doorway. Made up here: that the next block lies ready, cut from the floor.
use super::folk::Actor;
use super::igloo::Igloo;
use crate::snow::Snow;
use crate::util::{clamp, smooth};
use bevy_math::{Quat, Vec2, Vec3};
use foreplay_motion::snowball::Order;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum Step {
    #[default]
    Fetch,
    Lift,
    Bring,
    Set,
}
#[derive(Debug, Default)]
pub struct Mason {
    step: Step,
    /// seconds in this step
    t: f32,
    /// blocks they were told to set and have not
    pub left: u32,
    /// where the next block lies
    lies: Option<Vec3>,
    /// from where the block they set started
    from: f32,
}
/// Where they want to go, which way they turn, and how far they duck.
#[derive(Debug, Clone, Copy)]
pub struct Way {
    pub go: Vec2,
    pub face: f32,
    pub stoops: f32,
}
/// Where the next block lies, where it goes, and where somebody stands for each.
struct Place {
    lies: Vec3,
    half: Vec3,
    home: Vec3,
    turn: Quat,
    fetch: (Vec2, f32),
    set: (Vec2, f32),
}
pub(super) fn flat(v: Vec3) -> Vec2 {
    Vec2::new(v.x, v.z)
}
fn way(a: f32) -> Vec3 {
    Vec3::new(a.sin(), 0.0, a.cos())
}
fn place(g: &Igloo, size: f32, s: &Snow) -> Option<Place> {
    let (b, half) = g.next()?;
    let home = g.c + b.c;
    let outside = g.outside();
    let r = flat(b.c).length();
    // The keystone has no side; it goes on as they look out of the door.
    let a = if r < 0.2 { g.door } else { b.c.x.atan2(b.c.z) };
    let high = smooth(1.3 * size, 2.0 * size, b.c.y + 0.06);
    let low = smooth(0.7 * size, 0.2 * size, b.c.y);
    let ahead = (0.66 - 0.36 * high - 0.16 * low) * size;
    let (set, to_block, spot) = if outside {
        let out = way(g.door);
        let along = b.c.dot(out);
        let by = g.door + std::f32::consts::FRAC_PI_2;
        let beside = b.c.dot(way(by));
        ((g.c + out * (along + ahead) + way(by) * (0.8 * beside), g.door + std::f32::consts::PI), by, g.c + out * (along + 1.35) + way(by) * 0.75)
    } else {
        let by = a + 1.35;
        ((g.c + way(a) * (r - ahead), a), by, g.c + way(by) * 0.80)
    };
    // The middle between its ends before the middle of the body.
    let across = way(set.1 + std::f32::consts::FRAC_PI_2);
    let [left, right] = [across, -across].map(|d| g.end(b.q, d).unwrap_or(half.x));
    let set = (set.0 + across * (0.5 * (left - right)), set.1);
    let lies = Vec3::new(spot.x, s.f.surf(spot.x, spot.z) + half.y, spot.z);
    Some(Place {
        lies,
        half,
        home,
        turn: b.q,
        fetch: (flat(lies - way(to_block) * 0.50), to_block),
        set: (flat(set.0), set.1),
    })
}
/// Straight there, or through the doorway if a wall is between.
fn route(g: &Igloo, at: Vec2, to: (Vec2, f32), size: f32, ducked: f32) -> Way {
    let c = flat(g.c);
    let wall = (g.size.inner + g.size.outer) * 0.5;
    let out = flat(way(g.door));
    let (r, inside) = ((at - c).length(), (at - c).length() < wall);
    let mut goal = to;
    let mut stoops = 0.0;
    if g.placed > 0 && inside != ((to.0 - c).length() < wall) {
        let d = at - c;
        let (along, off) = (d.dot(out), d.dot(out.perp()));
        let sign = if inside { 1.0 } else { -1.0 };
        let face = if inside { g.door } else { g.door + std::f32::consts::PI };
        // first in line with the door, then through it
        let lined = off.abs() < 0.10 && along > 0.0;
        stoops = f32::from(u8::from(lined));
        goal = (c + out * if lined && ducked < 0.93 { along } else if lined { wall + sign * 0.9 } else if inside { wall - 0.95 } else { wall + 1.0 }, face);
    }
    if g.placed > 0 && (at - c).angle_to(out).abs() < 0.5 && (r - wall).abs() < 0.75 {
        stoops = 1.0;
    }
    let d = goal.0 - at;
    let l = d.length();
    let most = 0.85 * size * (1.0 - 0.45 * stoops);
    let go = d / l.max(1e-4) * (2.2 * l).min(most);
    // far off they look where they go
    let face = if l > 0.55 && stoops <= 0.0 { d.x.atan2(d.y) } else { goal.1 };
    Way { go: if l < 0.05 { Vec2::ZERO } else { go }, face, stoops }
}
pub(super) fn there(you: &Actor, to: (Vec2, f32)) -> bool {
    let (at, yaw, _) = you.me.legs.place();
    let turn = (yaw - to.1 + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
    (flat(at) - to.0).length() < 0.09 && turn.abs() < 0.12
}
impl Mason {
    /// Before they take their step: what they are told, and which way they go.
    pub fn leads(&mut self, g: &Igloo, you: &mut Actor, s: &Snow) -> Option<Way> {
        let size = you.me.build().size;
        let mut p = place(g, size, s)?;
        p.lies = *self.lies.get_or_insert(p.lies);
        you.me.block = true;
        you.me.big = Some((p.lies, p.half.x));
        // The palms go to where the ice is: the keystone is round, and no block is quite square.
        let (_, yaw, _) = you.me.legs.place();
        let across = way(yaw + std::f32::consts::FRAC_PI_2);
        let turn = g.held.map_or(p.turn, |h| h.1);
        let far = |d: Vec3, or: f32| g.end(turn, d).unwrap_or(or);
        you.me.ends = Some([far(across, p.half.x), far(-across, p.half.x), far(-way(yaw), p.half.z)]);
        let at = flat(you.me.legs.place().0);
        let to = match self.step {
            Step::Fetch | Step::Lift => p.fetch,
            Step::Bring | Step::Set => p.set,
        };
        match self.step {
            Step::Fetch if self.left > 0 && self.t > RISES && there(you, to) => {
                you.me.order(Order::Lift);
                self.begin(Step::Lift);
            }
            Step::Bring if there(you, to) => {
                you.me.order(Order::Set(p.home));
                self.from = you.now.load.map_or(0.0, |l| l.at.distance(p.home));
                self.begin(Step::Set);
            }
            _ => {}
        }
        if self.step == Step::Fetch && self.left == 0 {
            return None;
        }
        Some(route(g, at, to, size, you.me.ducked()))
    }
    /// After it: the block goes with their hands. True when one was seated.
    pub fn follows(&mut self, g: &mut Igloo, you: &Actor, s: &Snow, dt: f32) -> bool {
        self.t += dt;
        let Some(mut p) = place(g, you.me.build().size, s) else {
            g.held = None;
            return false;
        };
        p.lies = *self.lies.get_or_insert(p.lies);
        let lies = Quat::from_rotation_y(p.fetch.1);
        match (self.step, you.now.load) {
            (Step::Fetch, _) | (Step::Lift, None) => {
                let up = if self.step == Step::Fetch { smooth(0.0, RISES, self.t) } else { 1.0 };
                g.held = Some((p.lies - Vec3::Y * (2.05 * p.half.y * (1.0 - up)), lies));
            }
            (Step::Set, Some(l)) => {
                let far = clamp(1.0 - l.at.distance(p.home) / self.from.max(0.1), 0.0, 1.0);
                g.held = Some((l.at, l.turn.slerp(p.turn, smooth(0.15, 0.95, far))));
            }
            (Step::Set, None) if self.t > 0.5 => {
                g.seat();
                self.lies = None;
                self.left = self.left.saturating_sub(1);
                self.begin(Step::Fetch);
                return true;
            }
            (Step::Set, None) => {}
            (_, Some(l)) => {
                g.held = Some((l.at, l.turn));
                if self.step == Step::Lift && you.me.free() {
                    self.begin(Step::Bring);
                }
            }
            (Step::Bring, None) => self.begin(Step::Fetch),
        }
        false
    }
    fn begin(&mut self, step: Step) {
        (self.step, self.t) = (step, 0.0);
    }
}
/// Seconds until the next block is out of the floor (made up).
const RISES: f32 = 1.2;
