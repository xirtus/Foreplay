// SPDX-License-Identifier: MPL-2.0
//! Someone on foot in the city: what they stand on and walk into, the trains they ride, and what
//! they see.

use crate::draw::{Eye, Mover};
use crate::level::Which;
use crate::line::{Line, LineSpec};
use crate::pack::Pack;
use crate::ride::{Trains, lean};
use crate::station::{COVER, INVERT, StationSpec, TUNNEL_WALL};
use crate::walk::Floor;
use bevy_math::{Quat, Vec2, Vec3};
use foreplay_gameplay::{Avatar, AvatarEvent, AvatarInput, Surface, WaterSample, WorldQuery};

/// Seconds of one step.
pub const TICK: f32 = 1.0 / 120.0;
/// Eyes over the soles of a standing person.
const EYES: f32 = 1.68;
/// How much higher than the feet a body is tested, as the walker does.
const STEP: f32 = 0.45;

/// Everything solid.
#[derive(Debug)]
pub struct Town<'a> {
    pub which: Which,
    floors: Vec<Floor<'a>>,
    /// Empty in the grand station, which has its own plan.
    stations: Vec<StationSpec>,
    /// Middles of the stations along the line, and half their lengths.
    stops: Vec<[f32; 2]>,
    pub trains: Trains,
    /// The middle of the line, two metres apart: place, and level direction to the right.
    marks: Vec<(Vec3, Vec2)>,
    /// Where the feet were when the step began.
    feet: Vec3,
}

/// Where someone is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Spot {
    Street,
    Station(usize),
    Tunnel,
    /// In a car: its number and how fast it goes.
    Train(usize),
}

impl<'a> Town<'a> {
    fn new(p: &'a Pack, which: Which) -> Self {
        let l: &Line = &which.line();
        let marks = (0..=(l.len() / 2.0) as usize).map(|i| {
            let (at, turn) = l.at(i as f64 * 2.0);
            (at.as_vec3(), Vec2::new(turn.z_axis.x as f32, turn.z_axis.z as f32).normalize())
        }).collect();
        let s = LineSpec::default();
        let stations = if which == Which::City { vec![s.first, s.second] } else { Vec::new() };
        let stops = l.stops.iter().zip(&l.halves).map(|(s, h)| [*s as f32, *h as f32]).collect();
        Self { which, floors: (0..l.stops.len()).map(|k| Floor::new(p, k)).collect(), stations, stops, trains: Trains::new(l, p, which), marks, feet: Vec3::ZERO }
    }

    /// The neighbourhood somebody is in, and where in its own axes.
    #[must_use]
    pub fn hood(&self, p: Vec3) -> Option<(usize, Vec3)> {
        (0..self.floors.len()).map(|k| (k, self.floors[k].inside(p))).find(|(k, q)| self.floors[*k].holds(*q))
    }

    /// A place given in the axes of neighbourhood `k`.
    #[must_use]
    pub fn place(&self, k: usize, p: Vec3) -> Vec3 {
        self.floors[k].outside(p)
    }

    #[must_use]
    pub fn station(&self, k: usize) -> &StationSpec {
        &self.stations[k]
    }

    /// Height of the rails and way to the right of the middle, in a tunnel.
    fn bore(&self, p: Vec3) -> Option<(f32, f32, Vec2)> {
        let flat = |q: Vec3| Vec2::new(q.x - p.x, q.z - p.z);
        let (i, (m, right)) = self.marks.iter().enumerate().min_by(|a, b| flat(a.1.0).length_squared().total_cmp(&flat(b.1.0).length_squared()))?;
        let off = -flat(*m).dot(*right);
        let in_station = self.hood(p).is_some_and(|(k, _)| {
            // right, turned back a quarter, is ahead
            let s = i as f32 * 2.0 - flat(*m).dot(Vec2::new(right.y, -right.x));
            (s - self.stops[k][0]).abs() < self.stops[k][1] + 0.05
        });
        (off.abs() < TUNNEL_WALL as f32 + 0.6 && flat(*m).length() < TUNNEL_WALL as f32 + 1.6 && p.y < m.y + COVER as f32 - 0.8 && p.y > m.y + INVERT as f32 - 1.0 && !in_station).then_some((m.y, off, *right))
    }

    #[must_use]
    pub fn spot(&self, feet: Vec3) -> Spot {
        if let Some(k) = self.trains.cars.on(feet) {
            return Spot::Train(k);
        }
        if self.bore(feet).is_some() {
            return Spot::Tunnel;
        }
        match self.hood(feet) {
            Some((k, q)) if q.y < COVER as f32 - 1.4 || self.which == Which::Loop => Spot::Station(k),
            _ => Spot::Street,
        }
    }

    /// Whether anything over ground, and under it, can be seen from here.
    #[must_use]
    pub fn sights(&self, eye: Vec3) -> (bool, bool) {
        let Some((k, q)) = self.hood(eye) else { return (false, true) };
        if self.which == Which::Loop {
            return (false, true);
        }
        let s = &self.stations[k];
        let st = s.stairs();
        // the stairway on this side; the other is the same turned half round
        let (x, z) = if q.z > 0.0 { (q.x, q.z) } else { (-q.x, -q.z) };
        if q.y < COVER as f32 - 0.6 {
            let near = x > st.foot as f32 - 16.0 && x < st.top() as f32 + 2.0 && z > st.near as f32 - 4.0;
            (near, true)
        } else {
            let near = (x - st.top() as f32).abs() < 22.0 && (z - st.near as f32).abs() < 14.0;
            (true, near)
        }
    }
}

impl WorldQuery for Town<'_> {
    fn height(&self, x: f32, z: f32) -> f32 {
        self.ground_below(Vec3::new(x, self.feet.y + STEP, z))
    }

    fn normal(&self, _: f32, _: f32) -> Vec3 {
        // steps and slabs are level; slopes here are gentle
        Vec3::Y
    }

    fn blocked(&self, p: Vec3, r: f32) -> bool {
        self.blocked_span(p, r, 1.82 - STEP)
    }

    fn push_out(&self, p: Vec3, r: f32) -> Vec2 {
        self.push_out_span(p, r, 1.82 - STEP)
    }

    fn blocked_span(&self, p: Vec3, r: f32, h: f32) -> bool {
        // what a car has in the way is measured to the millimetre, columns only to ten centimetres
        self.push_out_span(p, r, h).length_squared() > 4e-4
    }

    fn push_out_span(&self, p: Vec3, r: f32, h: f32) -> Vec2 {
        let mut out = Vec2::ZERO;
        let aboard = self.trains.cars.on(p - Vec3::Y * (STEP - 0.1)).is_some();
        if !aboard && let Some((k, q)) = self.hood(p) {
            out += self.floors[k].out(self.floors[k].push(q, r, h));
        }
        if !aboard && let Some((_, off, right)) = self.bore(p) {
            let most = TUNNEL_WALL as f32 - 0.25 - r;
            out -= right * (off - off.clamp(-most, most));
        }
        out + self.trains.cars.push_out(p - Vec3::Y * (STEP - 0.05), r)
    }

    fn surface(&self, _: f32, _: f32) -> Surface {
        Surface::Asphalt
    }

    fn water(&self, _: f32, _: f32, _: f32) -> Option<WaterSample> {
        None
    }

    fn ground_below(&self, p: Vec3) -> f32 {
        let hood = self.hood(p).and_then(|(k, q)| self.floors[k].below(q).map(|y| y + p.y - q.y));
        // stone up to the ties
        let bore = self.bore(p).map(|(y, off, _)| if off.abs() > TUNNEL_WALL as f32 - 0.62 { y + 0.62 } else { y - 0.17 }).filter(|y| *y <= p.y + 0.05);
        [hood, bore, self.trains.cars.floor_below(p)].into_iter().flatten().fold(-60.0, f32::max)
    }

    fn solid(&self, p: Vec3) -> bool {
        self.blocked_span(p, 0.05, 0.05)
    }
}

/// What the player wants in this step.
#[derive(Clone, Copy, Debug, Default)]
pub struct Wish {
    /// Right and ahead.
    pub go: Vec2,
    /// Turn of the head since the last step, radians.
    pub look: Vec2,
    pub jump: bool,
    pub hurry: bool,
    pub crouch: bool,
}

#[derive(Debug)]
pub struct Game<'a> {
    pub town: Town<'a>,
    pub who: Avatar,
    /// Where the head looks: about the upright, 0 along +X, and up.
    pub yaw: f32,
    pub pitch: f32,
    pub time: f32,
    pub spot: Spot,
    /// Steps heard this tick: strength.
    pub footfall: Option<f32>,
    /// How far the eyes lag behind the feet on stairs, and lean with the car.
    lag: f32,
    up: Vec3,
    low: f32,
    stride: f32,
}

impl<'a> Game<'a> {
    #[must_use]
    pub fn new(pack: &'a Pack, which: Which) -> Self {
        let spec = LineSpec::default();
        let mut town = Town::new(pack, which);
        // on the pavement, a few steps from the way down
        let st = spec.first.stairs();
        // or by the gates of the grand station's hall
        let from = if which == Which::Loop { Vec3::new(0.9, crate::mezzanine::HALL as f32 + 0.5, (crate::mezzanine::MIDDLE + crate::mezzanine::SIDE) as f32 - 1.3) } else { Vec3::new(st.top() as f32 + 9.0, spec.first.street as f32 + 3.0, st.near as f32 + 0.6) };
        town.feet = from;
        let y = town.ground_below(from);
        let mut who = Avatar::new(from.with_y(y), 0.0);
        who.tuning.radius = 0.25;
        who.tuning.walk = 1.9;
        who.tuning.sprint = 4.6;
        who.tuning.accel = 14.0;
        who.tuning.jump_speed = 4.6;
        who.tuning.gravity = 9.81;
        let yaw = if which == Which::Loop { std::f32::consts::FRAC_PI_2 } else { std::f32::consts::PI };
        Self { town, who, yaw, pitch: 0.0, time: 0.0, spot: Spot::Street, footfall: None, lag: 0.0, up: Vec3::Y, low: 0.0, stride: 0.0 }
    }

    pub fn put(&mut self, at: Vec3, yaw: f32) {
        self.who.place(at, 0.0);
        self.yaw = yaw;
        self.lag = 0.0;
    }

    /// Goes on by [`TICK`].
    pub fn step(&mut self, w: &Wish) {
        self.time += TICK;
        if let Some((_, p, turn)) = self.town.trains.step(self.who.pos, TICK) {
            self.who.pos = p;
            self.yaw += turn;
            let q = Quat::from_rotation_y(turn);
            self.who.vel = q * self.who.vel;
        }
        self.yaw = (self.yaw + w.look.x).rem_euclid(std::f32::consts::TAU);
        self.pitch = (self.pitch + w.look.y).clamp(-1.45, 1.45);
        self.town.feet = self.who.pos;
        let ahead = Vec2::new(self.yaw.cos(), -self.yaw.sin());
        let right = Vec2::new(-ahead.y, ahead.x);
        let input = AvatarInput { mv: right * w.go.x + ahead * w.go.y, jump: w.jump, sprint: w.hurry, crouch: w.crouch, aim_pitch: self.pitch, ..AvatarInput::default() };
        let before = self.who.pos;
        self.who.step_120hz(&input, &self.town, self.time);
        let rise = self.who.pos.y - before.y;
        if self.who.grounded && rise.abs() > 0.015 && rise.abs() < 0.6 {
            self.lag -= rise;
        }
        self.lag *= (-TICK / 0.09).exp();
        let was = self.spot;
        self.spot = self.town.spot(self.who.pos);
        let up = match self.spot { Spot::Train(k) => lean(&self.town.trains.cars.cars[k].at), _ => Vec3::Y };
        self.up = self.up.lerp(up, 1.0 - (-TICK / 0.2).exp()).normalize();
        self.low += (f32::from(u8::from(w.crouch)) * 0.65 - self.low) * (1.0 - (-TICK / 0.1).exp());
        self.footfall = self.who.events().iter().find_map(|e| match e { AvatarEvent::Landed { speed } | AvatarEvent::HardLanding { speed } => Some((speed / 5.0).clamp(0.3, 1.0)), _ => None });
        if self.who.grounded {
            let speed = Vec2::new(self.who.vel.x, self.who.vel.z).length();
            self.stride += speed * TICK / (0.62 + 0.13 * speed);
            if self.stride > 1.0 {
                self.stride -= 1.0;
                self.footfall = Some((0.25 + speed * 0.12).min(1.0));
            }
        }
        if std::mem::discriminant(&was) != std::mem::discriminant(&self.spot) {
            self.lag = self.lag.clamp(-0.3, 0.3);
        }
    }

    #[must_use]
    pub fn eye(&self) -> Eye {
        // the head sinks a little at every step, and hardly swings
        let speed = Vec2::new(self.who.vel.x, self.who.vel.z).length().min(4.0);
        let bob = ((self.stride * std::f32::consts::TAU).cos() - 1.0) * 0.0045 * speed;
        let at = self.who.pos + Vec3::Y * (EYES - self.low + self.lag + bob);
        let ahead = Vec3::new(self.yaw.cos() * self.pitch.cos(), self.pitch.sin(), -self.yaw.sin() * self.pitch.cos());
        Eye { at, ahead, up: self.up, fov: 66.0 }
    }

    #[must_use]
    pub fn movers(&self) -> Vec<(Mover, usize)> {
        self.town.trains.movers(self.who.pos, 260.0)
    }

    /// Turns the head towards a place, and walks there: for films and tests. True once there.
    pub fn walk_to(&mut self, goal: Vec3, look: Option<Vec3>, hurry: bool) -> bool {
        let d = goal - self.who.pos;
        let flat = Vec2::new(d.x, d.z);
        let near = flat.length() < 0.18;
        let to = look.map_or(Vec3::new(d.x, 0.0, d.z), |l| l - self.eye().at);
        let (mut turn, mut nod) = (0.0, -self.pitch);
        if Vec2::new(to.x, to.z).length() > 0.3 {
            turn = ((-to.z).atan2(to.x) - self.yaw + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
            nod = to.y.atan2(Vec2::new(to.x, to.z).length()) - self.pitch;
        }
        let k = 1.0 - (-TICK / 0.35f32).exp();
        let most = 1.9 * TICK;
        let look = Vec2::new((turn * k).clamp(-most, most), (nod * k).clamp(-most, most));
        let yaw = self.yaw + look.x;
        let (ahead, right) = (Vec2::new(yaw.cos(), -yaw.sin()), Vec2::new(yaw.sin(), yaw.cos()));
        let go = if near { Vec2::ZERO } else { flat.normalize() * (flat.length() * 2.5).min(1.0) };
        self.step(&Wish { go: Vec2::new(go.dot(right), go.dot(ahead)), look, hurry, ..Wish::default() });
        near
    }
}
