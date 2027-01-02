//! Motorcycles, scooters and bicycles made of parts, ridden.
//!
//! A two-wheeler from `foreplay_crumple::cycles` runs on the two-wheel solver of
//! `foreplay_physics::bmx`, with its own weight, wheelbase, wheels, springs and engine. This file
//! is its rider: how far to lean for a bend, how hard to brake before a wheel locks, when to ease
//! the throttle because the front comes up. When the front washes out, a landing is too hard or
//! something solid is in the way, the rider comes off and the bike goes on as an ordinary rigid
//! body, or as its parts if the knock was hard enough to bend them.
//!
//! Everything a figure on it needs (seat, grips, pegs or pedals, which foot is down) is in
//! [`Saddle`].

use super::{SIM_DT, Vehicle, VehicleEvent, VehicleInput, shell};
use crate::math::{G, approach, smoothstep};
use crate::{ContactPatch, WorldQuery};
use bevy_math::{Mat4, Quat, Vec2, Vec3};
use foreplay_crumple::cycles::{Cycle, Fit, Goes, Stand};
use foreplay_crumple::live::Pattern;
use foreplay_motion::balance::{Balance, Ridden, Sway};
use foreplay_motion::riding::Perch;
use foreplay_physics::bmx::{BmxInput, BmxRig, BmxSurface, BmxWorld, TwoWheelFrame};

/// The one in the saddle, kg.
const RIDER: f32 = 75.0;
/// How far the wheels of a frame without springs move against the rider, whose arms and legs give.
const LIMBS: f32 = 0.05;
/// Falling faster than this onto the ground throws the rider (m/s).
const HARDEST_LANDING: f32 = 9.5;
/// Legs are spun out at this many times the top speed: drag and rolling take the rest.
const OVER: f32 = 1.12;
/// As deep as it can wade (m).
const WADE: f32 = 0.65;

/// How one two-wheeler is ridden, and how it stands now.
#[derive(Clone, Debug)]
pub struct Ride {
    bike: &'static Cycle,
    rig: BmxRig,
    /// Place and speed the solver last gave the car: what differs now was done by others.
    gave: (Vec3, Vec3),
    /// Which way the left grip points outwards on the drawing.
    outward: Vec3,
    /// The rig's origin above the road, and its place along the bike, on the drawing.
    origin: Vec3,
    /// No longer on its wheels.
    down: bool,
    /// Sideways pull asked of the tyres, m/s2, right positive.
    pull: f32,
    /// How far it leans on its stand, 0 ridden to 1 parked.
    parked: f32,
    /// Seconds the wheels have been sliding away, still, and in the air.
    loose: f32,
    still: f32,
    air: f32,
    /// Turn of the cranks from the left foot in front.
    crank: f32,
    effort: f32,
    /// Out of the saddle, 0..1; bent knees, 0..1; feet on the ground, 0..1.
    out_of_saddle: f32,
    crouch: f32,
    foot_down: f32,
    /// The rider's weight on the bike, pushed about by the ride.
    balance: Balance,
    /// The springs are held down for a jump.
    loading: bool,
    /// How often its shape had changed when last looked at.
    shape: u32,
}

/// Where a rider's body goes, in the frame of the vehicle ([`Vehicle::pos`], [`Vehicle::rot`]):
/// +Z ahead, +Y up, +X left. Pairs are left, right.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Saddle {
    /// Lowest point of the rider on the seat.
    pub seat: Vec3,
    /// Middle of the grips, turned with the bars, and the way each points outwards.
    pub grips: [Vec3; 2],
    pub outward: [Vec3; 2],
    /// Balls of the feet, and how far the toes point down (rad).
    pub feet: [Vec3; 2],
    pub toes_down: [f32; 2],
    /// 0 sitting to 1 standing on the pegs or pedals.
    pub out_of_saddle: f32,
    /// 0 easy to 1 folded up, to soak up a bump or load a jump.
    pub crouch: f32,
    /// Chest down behind low bars at speed, 0..1.
    pub tuck: f32,
    /// How far the eyes go into the bend beside straight ahead (rad, right positive).
    pub look: f32,
    /// How much each foot has left its peg for the ground.
    pub on_ground: [f32; 2],
    /// Lean and steering (rad, right positive), and speed (m/s).
    pub lean: f32,
    pub steer: f32,
    pub speed: f32,
    /// How the ride moves the body about its place.
    pub sway: Sway,
}

impl Saddle {
    /// For the riding pose: with the ground beside the bike ([`Vehicle::footholds`]) and the
    /// thickness of the soles worn (m).
    #[must_use]
    pub fn perch(&self, ground: [Vec3; 2], sole: f32) -> Perch {
        Perch {
            seat: self.seat,
            grips: self.grips,
            outward: self.outward,
            feet: self.feet,
            toes_down: self.toes_down,
            ground,
            on_ground: self.on_ground,
            standing: self.out_of_saddle,
            crouch: self.crouch,
            tuck: self.tuck,
            lean: self.lean,
            look: self.look,
            sole,
            sway: self.sway,
        }
    }
}

/// The world as two narrow tyres meet it.
struct Road<'a> {
    world: &'a dyn WorldQuery,
    /// Look for decks and floors below this height.
    from: f32,
    time: f32,
    load: f32,
    /// Reach of the wall query.
    reach: f32,
}

impl BmxWorld for Road<'_> {
    fn surface(&self, x: f32, z: f32) -> BmxSurface {
        let height = self.height(x, z);
        let on_land = (height - self.world.height(x, z)).abs() < 0.05;
        let normal = if on_land { self.world.normal(x, z) } else { Vec3::Y };
        let mut patch = ContactPatch::tire(Vec3::new(x, height, z), self.load, 0.006);
        patch.normal = normal;
        let r = self.world.surface_response(&patch, self.time);
        BmxSurface { height, normal, friction: 0.5 * (r.mu_static_long + r.mu_static_lat), material: r.legacy as u32 }
    }

    fn height(&self, x: f32, z: f32) -> f32 {
        self.world.ground_below(Vec3::new(x, self.from, z))
    }

    fn clearance(&self, p: Vec3) -> f32 {
        // walls and trunks push out sideways, a bank too steep to climb is a wall as well
        let push = self.world.push_out(p - Vec3::Y * 0.2, self.reach);
        let wall = if push == Vec2::ZERO { self.reach } else { self.reach - push.length() };
        let land = p.y - self.world.height(p.x, p.z);
        // under a bridge or in a tunnel the land is overhead
        if land < 0.4 && self.from > self.world.height(p.x, p.z) { wall.min(land * self.world.normal(p.x, p.z).y) } else { wall }
    }
}

/// Even pull (N) up to a speed (m/s), even power from there, and where it is gone, with which the solver
/// reaches 27 m/s after the seconds this bike needs and runs out at its top speed.
fn engine_for(b: &Cycle, mass: f32) -> (f32, f32, f32) {
    let t = &b.car.drives;
    let rolling = 0.031 * mass * G;
    // more only spins the rear tyre, or lifts the front
    let push = (1.7 * 27.0 / t.to_sixty).max(1.9).min(0.80 * G * t.grip.min(1.0)) * mass;
    // slow ones never get there: look at the way up to most of what they have
    let (goal, within) = if t.top_speed > 34.0 { (26.8, t.to_sixty) } else { (0.8 * t.top_speed, 0.55 * t.to_sixty) };
    // no engine beats the grip there is
    let within = within.max(1.05 * goal * mass / (push - rolling));
    // the air at the top speed takes what is left there; the solver's own fading does the rest
    let air = 0.6 * t.drag_area;
    let need = (air * t.top_speed.powi(2) + rolling) * t.top_speed;
    let end = |power: f32| t.top_speed / (1.0 - need / power).max(0.02).sqrt();
    let takes = |power: f32| {
        let end = end(power);
        let (mut v, mut s) = (0.0f32, 0.0f32);
        while v < goal && s < 60.0 {
            v += (push.min(power / v.max(0.1)) * (1.0 - (v / end).powi(2)) - air * v * v - rolling) / mass * 0.02;
            s += 0.02;
        }
        s
    };
    let (mut low, mut high) = (1.03 * need, (50.0 * need).max(4.0e5));
    for _ in 0..24 {
        let mid = (low * high).sqrt();
        if takes(mid) > within { low = mid } else { high = mid }
    }
    (push, high / push, end(high))
}

/// Weight, wheels, springs and pull of a two-wheeler with someone on it.
fn frame_for(b: &Cycle, p: &Pattern) -> TwoWheelFrame {
    let base = TwoWheelFrame::default();
    let t = &b.car.drives;
    let radii = [p.hubs[0].y, p.hubs[2].y];
    let mid = 0.5 * (radii[0] + radii[1]);
    let mass = p.mass + RIDER;
    let wheelbase = p.hubs[0].z - p.hubs[2].z;
    let travel = b.fit.springs.map(|s| s.max(LIMBS));
    let sag = travel.map(|s| 0.27 * s);
    let rate = 0.5 * mass * G / (0.5 * (sag[0] + sag[1]));
    let (drive, knee, top_speed) = if b.pedalled() {
        // legs: a firm push from standing, then what a sprinter gives
        (260.0, 850.0 / 260.0, OVER * t.top_speed)
    } else {
        engine_for(b, mass)
    };
    let middle = Vec3::new(0.0, mid, 0.5 * (p.hubs[0].z + p.hubs[2].z));
    let grip = b.fit.grip - middle;
    TwoWheelFrame {
        wheelbase,
        radii,
        travel,
        sag,
        mass,
        tyre_rate: base.tyre_rate * (mass / base.mass).max(1.0),
        damping: (rate * 0.5 * mass / (0.5 * base.static_load() * base.mass / 0.058)).sqrt(),
        drive,
        knee,
        top_speed,
        drag: 0.6 * t.drag_area,
        brake: if b.pedalled() { 3.8 } else { 3.4 + 2.2 * t.grip.min(1.0) },
        center: if b.pedalled() { base.center } else { (0.60 + 0.7 * (b.fit.seat.y - 0.79)).clamp(0.45, 0.75) },
        pitch_inertia: base.pitch_inertia * mass / base.mass * (wheelbase / base.wheelbase).powi(2),
        rim: if b.pedalled() { base.rim } else { 6.0 },
        fastest: 1.7 * t.top_speed,
        nose: 0.5 * wheelbase + 0.73 * radii[0],
        bar: [grip.z, grip.y, grip.x],
        helmet: b.fit.seat.y + 0.72 - mid,
        ..base
    }
}

impl Ride {
    /// Which two-wheeler it is, with its measures.
    #[must_use]
    pub fn bike(&self) -> &'static Cycle {
        self.bike
    }

    /// Off its wheels, and nobody on it.
    #[must_use]
    pub fn down(&self) -> bool {
        self.down
    }

    /// The solver as it is now.
    #[must_use]
    pub fn rig(&self) -> &BmxRig {
        &self.rig
    }

    /// Steering angle, right positive, and the turn of the cranks from the left foot in front.
    #[must_use]
    pub fn turned(&self) -> (f32, f32) {
        (self.rig.steer, self.crank)
    }

    /// Everything that turns with the bars: about this place, by this much (frame of the vehicle).
    #[must_use]
    pub fn fork(&self) -> (Vec3, Quat) {
        let steer = if self.down { 0.0 } else { self.rig.steer };
        (
            self.bike.fit.head - self.origin,
            Quat::from_axis_angle(self.bike.fit.up.normalize_or(Vec3::Y), -steer),
        )
    }

    /// How far each wheel has moved up against the frame, front and rear; only where there are springs.
    #[must_use]
    pub fn stroke(&self) -> [f32; 2] {
        [0, 1].map(|i| if self.bike.fit.springs[i] > 0.0 && !self.down { self.rig.wheels[i].travel - self.rig.frame.sag[i] } else { 0.0 })
    }

    /// How far it leans when nobody holds it (rad).
    fn stand(&self) -> f32 {
        let f = &self.bike.fit;
        match self.bike.ways.stand {
            Stand::Centre => 0.0,
            // it lies on the left grip
            Stand::None => -(f.grip.y / f.grip.x).atan().min(1.24),
            Stand::Side => -0.17,
        }
    }

    fn lean(&self) -> f32 {
        let k = smoothstep(0.0, 1.0, self.parked);
        self.rig.lean * (1.0 - k) + self.stand() * k
    }

    /// How far the rider's arms tip the bike from side to side while pedalling (rad, right positive).
    fn rock(&self) -> f32 {
        self.balance.rock() * (1.0 - smoothstep(0.0, 1.0, self.parked))
    }

    /// Place and turn of the vehicle for where the solver has the wheels.
    fn pose(&self) -> (Vec3, Quat) {
        self.pose_at(self.lean() + self.rock())
    }

    fn pose_at(&self, lean: f32) -> (Vec3, Quat) {
        let r = &self.rig;
        let f = &r.frame;
        let ahead = r.forward();
        let yaw = Quat::from_rotation_y(ahead.x.atan2(ahead.z));
        // where there are no springs the frame goes with the wheels, and the rider gives instead
        let up = [0, 1].map(|i| if self.bike.fit.springs[i] > 0.0 { 0.0 } else { f.sag[i] - r.wheels[i].travel });
        let pitch = r.pitch + ((up[0] - up[1]) / f.wheelbase).atan();
        let flat = yaw * Quat::from_rotation_x(-pitch);
        let low = r.position + Vec3::Y * (0.5 * (up[0] + up[1])) - flat * Vec3::Y * (0.5 * (f.radii[0] + f.radii[1]));
        let rot = (flat * Quat::from_rotation_z(lean)).normalize();
        (low + rot * Vec3::Y * self.origin.y, rot)
    }

    /// What the rider's hands and feet do with the player's wishes.
    fn ridden(&mut self, i: &VehicleInput) -> BmxInput {
        let f = self.rig.frame;
        let legs = self.bike.pedalled();
        let speed = self.rig.speed();
        let [front, rear] = self.rig.wheels;
        let grip = 0.5 * (front.surface.friction + rear.surface.friction);
        // lean for the bend, not further than the ground will hold, and not in no time
        let most = (0.78 * grip * G).min(9.5);
        let rate = if legs { 30.0 } else { 22.0 };
        self.pull = approach(self.pull, i.steer.clamp(-1.0, 1.0) * most, rate * SIM_DT);
        let lock = if legs { 0.62 } else { 0.52 };
        let angle = (self.pull * f.wheelbase / (speed * speed).max(0.6)).atan().clamp(-lock, lock);
        let steer = angle / (0.68 / (1.0 + 0.018 * speed * speed));
        // nose against the ground under the wheels
        let slope = if front.contact || rear.contact { (front.point.y - rear.point.y).atan2(f.wheelbase) } else { self.rig.pitch };
        let nose = self.rig.pitch - slope;
        let mut throttle = i.throttle.clamp(0.0, 1.0);
        if legs {
            // all the weight goes on the pedals to get away or up a hill
            throttle *= if i.boost { 1.0 } else { 1.0 - 0.38 * smoothstep(2.0, 5.0, speed) };
        } else {
            // boost lets the front wheel hang in the air for longer
            let (a, b) = if i.boost { (0.42, 0.72) } else { (0.05, 0.22) };
            // long springs squat a good deal before the wheel lifts
            let squat = 0.35 * (f.travel[0] + f.travel[1]) / f.wheelbase;
            throttle *= 1.0 - smoothstep(a, b, nose - squat);
            throttle *= 1.0 - 0.85 * smoothstep(0.22, 0.55, rear.slip);
        }
        // the front does most of it, and no wheel is to lock or to lift the rear
        let hold = (0.80 * grip * G / f.brake).min(1.0);
        let brake = i.brake.clamp(0.0, 1.0);
        let slide = i.handbrake && !self.hops();
        BmxInput {
            pedal: if brake > 0.05 { 0.0 } else { throttle },
            steer,
            front_brake: brake * hold * (1.0 - smoothstep(0.04, 0.20, -nose)),
            rear_brake: if slide { 1.0 } else { brake * hold * 0.55 },
            pump: if self.hops() && (i.handbrake || i.boost && throttle < 0.05) { 1.0 } else { 0.0 },
            hop: false,
        }
    }

    /// Light enough to be jumped: on these the handbrake key loads the springs, and letting go hops.
    #[must_use]
    pub fn hops(&self) -> bool {
        self.rig.frame.mass < RIDER + 13.0
    }

    /// The rider's body and the cranks follow what the bike does.
    fn body(&mut self, i: &VehicleInput, ridden: bool) {
        let dt = SIM_DT;
        let f = self.rig.frame;
        let [front, rear] = self.rig.wheels;
        let flying = !front.contact && !rear.contact;
        let speed = self.rig.speed();
        // leant right over, a pedal would hit the ground
        let clear = self.bike.ways.fixed || self.rig.lean.abs() < 0.42;
        self.effort = approach(self.effort, if ridden && self.bike.pedalled() && clear && i.brake < 0.05 { i.throttle } else { 0.0 }, 5.0 * dt);
        if self.bike.pedalled() {
            let turn = std::f32::consts::TAU;
            let legs = rear.omega / self.bike.ways.turns.unwrap_or(2.0);
            if self.bike.ways.fixed {
                self.crank = (self.crank + legs * dt).rem_euclid(turn);
            } else if self.effort > 0.05 && !flying {
                // no faster than two turns a second: there is a gear for that
                let legs = legs.clamp(0.0, 1.9 * turn);
                self.crank = (self.crank + legs * dt).rem_euclid(turn);
            } else {
                // Feet level, whichever is nearer; well over in a bend the outside one goes down
                // and takes the weight.
                let half = 0.5 * turn;
                let goal = if self.rig.lean.abs() > 0.30 && !flying {
                    let down = 0.5 * half * self.rig.lean.signum();
                    down + ((self.crank - down) / turn).round() * turn
                } else {
                    (self.crank / half).round() * half
                };
                self.crank = approach(self.crank, goal, 4.0 * dt);
            }
        }
        let rough = (front.travel_rate.abs() + rear.travel_rate.abs()) * 0.5;
        let dirt = self.bike.ways.dirt || self.hops();
        let stand = if !ridden || speed < 1.0 {
            0.0
        } else if flying {
            1.0
        } else if self.bike.pedalled() && i.boost && self.effort > 0.4 {
            0.9
        } else if dirt && self.bike.pedalled() {
            // the saddle of a BMX is only there to be stood over
            smoothstep(1.0, 3.0, speed)
        } else if dirt {
            smoothstep(0.15, 0.7, rough).max(if i.handbrake { 1.0 } else { 0.0 })
        } else {
            0.0
        };
        let quick = if stand > self.out_of_saddle { 7.0 } else { 1.6 };
        self.out_of_saddle += (stand - self.out_of_saddle) * (1.0 - (-quick * dt).exp());
        let give = [0, 1].map(|k| (self.rig.wheels[k].travel - f.sag[k]) / f.travel[k]);
        let bent = (0.6 * (give[0] + give[1])).clamp(0.0, 1.0).max(if self.hops() && i.handbrake && !flying { 0.9 } else { 0.0 });
        self.crouch += (bent - self.crouch) * (1.0 - (-14.0 * dt).exp());
        let foot = if ridden && speed < 0.9 { 1.0 } else { 0.0 };
        self.foot_down = approach(self.foot_down, foot, 3.2 * dt);
        if !ridden {
            self.balance = Balance::default();
            return;
        }
        let most = (0.78 * 0.5 * (front.surface.friction + rear.surface.friction) * G).min(9.5);
        self.balance.step(
            &Ridden {
                velocity: self.rig.velocity,
                turn: self.pose_at(self.lean()).1,
                lean: self.rig.lean,
                wanted: (i.steer.clamp(-1.0, 1.0) * most / G).atan() * smoothstep(1.0, 4.0, speed),
                crank: self.crank,
                effort: if flying { 0.0 } else { self.effort },
                standing: self.out_of_saddle,
                // light ones are thrown about under the body, heavy ones leant with
                loose: if dirt { 1.0 } else if self.bike.pedalled() { 0.6 } else { 0.1 },
                flying,
                held: self.foot_down,
            },
            dt,
        );
    }
}

/// Which way the left grip points outwards. Bars without rubber grips are drop bars, held where
/// they run back.
fn outward(p: &Pattern) -> Vec3 {
    let Some(grip) = p.parts.iter().find(|x| x.name.starts_with("bar grip left")) else { return Vec3::new(0.12, -0.25, -1.0).normalize() };
    let all = &p.skin.points[grip.points.start as usize..grip.points.end as usize];
    let (lo, hi) = all.iter().fold((f32::MAX, f32::MIN), |(lo, hi), v| (lo.min(v.x), hi.max(v.x)));
    let end = |inside: &dyn Fn(f32) -> bool| {
        let near: Vec<Vec3> = all.iter().copied().filter(|v| inside((v.x - lo) / (hi - lo))).collect();
        near.iter().sum::<Vec3>() / near.len().max(1) as f32
    };
    (end(&|t| t > 0.8) - end(&|t| t < 0.2)).normalize_or(Vec3::X)
}

impl Vehicle {
    /// Put this two-wheeler on its own solver.
    pub(super) fn make_cycle(&mut self, bike: &'static Cycle, p: &Pattern, world: &dyn WorldQuery) {
        let origin = Vec3::new(0.0, p.hubs[0].y + 0.55 * 0.42, 0.5 * (p.hubs[0].z + p.hubs[2].z));
        self.spec.wheel_radius_m = p.hubs[0].y;
        // hubs on the drawing, not on a box
        for k in 0..4 {
            self.wheels[k].hub_rest = p.hubs[k] - origin;
        }
        let frame = frame_for(bike, p);
        let mut ride = Ride {
            bike,
            rig: self.stood_up(frame, world),
            gave: (self.pos, self.vel),
            outward: outward(p),
            origin,
            down: false,
            pull: 0.0,
            parked: 1.0,
            loose: 0.0,
            still: 0.0,
            air: 0.0,
            crank: 0.0,
            effort: 0.0,
            out_of_saddle: 0.0,
            crouch: 0.0,
            foot_down: 0.0,
            balance: Balance::default(),
            loading: false,
            shape: 0,
        };
        self.follow_ride(&mut ride, 0.0);
        self.ride = Some(Box::new(ride));
    }

    /// A rig on the ground below the vehicle, facing the way it faces.
    fn stood_up(&self, frame: TwoWheelFrame, world: &dyn WorldQuery) -> BmxRig {
        let f = self.forward();
        let ahead = Vec3::new(f.x, 0.0, f.z).normalize_or(Vec3::Z);
        let road = Road { world, from: self.pos.y + 0.8, time: self.time, load: frame.static_load(), reach: 0.3 };
        BmxRig::with_frame(frame, self.pos, ahead, 0.0, &road)
    }

    /// The two-wheeler's own state, for vehicles that are one.
    #[must_use]
    pub fn ride(&self) -> Option<&Ride> {
        self.ride.as_deref()
    }

    /// Can it go on two wheels, with both of them still there?
    fn rideable(&self) -> bool {
        !self.wrecked && self.wheels.iter().all(|w| w.attached)
    }

    /// Set it back on its wheels where it lies.
    pub(super) fn pick_up(&mut self, world: &dyn WorldQuery) {
        if !self.rideable() {
            return;
        }
        let Some(mut r) = self.ride.take() else { return };
        r.rig = self.stood_up(r.rig.frame, world);
        (r.down, r.pull, r.loose, r.still, r.air) = (false, 0.0, 0.0, 0.0, 0.0);
        r.balance = Balance::default();
        self.follow_ride(&mut r, 0.0);
        self.ride = Some(r);
    }

    /// The bike lets go of its rider and tumbles on by itself.
    fn fall(&mut self, r: &mut Ride) {
        if r.down {
            return;
        }
        r.down = true;
        r.still = 0.0;
        let side = if r.rig.lean.abs() > 0.05 { r.rig.lean.signum() } else { 1.0 };
        self.ang += self.forward() * (1.8 * side);
        for w in &mut self.wheels {
            w.steer = 0.0;
        }
        if self.occupied {
            let velocity = self.vel + Vec3::Y * (0.12 * self.vel.length()).min(2.0);
            self.events.push(VehicleEvent::Thrown { velocity });
            self.trauma = (self.trauma + 0.35).min(1.0);
        }
    }

    /// One tick of a bike with nobody on it: it topples off its two narrow wheels, slides on
    /// whatever sticks out, and lies still.
    fn tumble(&mut self, fit: &Fit, origin: Vec3, world: &dyn WorldQuery) {
        const LOOPS: usize = 6;
        let mass = self.spec.mass_kg;
        let base = self.wheels[0].hub_rest.z - self.wheels[2].hub_rest.z;
        let radii = [self.wheels[0].hub_rest.y + origin.y, self.wheels[2].hub_rest.y + origin.y];
        // a flat thing: easily rolled, harder to turn end over end
        let long = 0.42 * base;
        let tall = 0.30 * fit.grip.y;
        let inertia = mass * Vec3::new(long * long + tall * tall, long * long + 0.03, tall * tall + 0.03);
        // its weight is lower than the seat and above the hubs
        let middle = Vec3::new(0.0, 0.55 * fit.seat.y - origin.y, 0.0);
        self.vel.y -= G * SIM_DT;
        if let Some(w) = world.water_at(self.pos, self.time)
            && w.height > self.pos.y
        {
            // it sinks, slowly
            self.vel.y += 0.35 * G * SIM_DT;
            self.vel *= 1.0 - 1.6 * SIM_DT;
            self.ang *= 1.0 - 2.0 * SIM_DT;
        }
        // both tyres at the road, ahead and behind, then all that sticks out on either side
        let mut points = [(Vec3::ZERO, false); 17];
        let mut pt_count = 0usize;
        for (k, r) in radii.into_iter().enumerate() {
            let hub = self.wheels[2 * k].hub_rest;
            let diag = std::f32::consts::FRAC_1_SQRT_2;
            for (s, c) in [
                (0.0f32, 1.0f32),
                (diag, diag),
                (-diag, diag),
                (1.0, 0.0),
                (-1.0, 0.0),
                (0.0, -1.0),
            ] {
                points[pt_count] = (hub.with_x(0.0) + Vec3::new(0.0, -r * c, r * s), c > 0.6);
                pt_count += 1;
            }
        }
        for p in [fit.grip, fit.peg] {
            points[pt_count] = (p - origin, false);
            points[pt_count + 1] = (Vec3::new(-p.x, p.y, p.z) - origin, false);
            pt_count += 2;
        }
        points[pt_count] = (fit.seat - origin, false);
        pt_count += 1;
        let spin = |rot: Quat, v: Vec3| rot * ((rot.inverse() * v) / inertia);
        let heart = self.pos + self.rot * middle;
        let mut vel = self.vel + self.ang.cross(self.rot * middle);
        let mut ang = self.ang;
        let ahead = self.forward();
        #[derive(Clone, Copy)]
        struct Touch {
            arm: Vec3,
            normal: Vec3,
            rolls: bool,
            deep: f32,
            pushed: f32,
            rubbed: Vec3,
        }
        const EMPTY_TOUCH: Touch = Touch {
            arm: Vec3::ZERO,
            normal: Vec3::Y,
            rolls: false,
            deep: 0.0,
            pushed: 0.0,
            rubbed: Vec3::ZERO,
        };
        let mut touches = [EMPTY_TOUCH; 34];
        let mut touch_count = 0usize;
        for &(p, rolls) in &points[..pt_count] {
            let at = self.pos + self.rot * p;
            let g = world.ground_below(at + Vec3::Y * 0.6);
            let normal = if (g - world.height(at.x, at.z)).abs() < 0.05 {
                world.normal(at.x, at.z).normalize_or(Vec3::Y)
            } else {
                Vec3::Y
            };
            let deep = (g - at.y) * normal.y;
            if deep > -0.01 {
                touches[touch_count] = Touch {
                    arm: at - heart,
                    normal,
                    rolls,
                    deep,
                    pushed: 0.0,
                    rubbed: Vec3::ZERO,
                };
                touch_count += 1;
            }
            let out = world.push_out(at - Vec3::Y * 0.2, 0.05);
            let out3 = Vec3::new(out.x, 0.0, out.y);
            if let Some(push_normal) = out3.try_normalize() {
                let len = out3.length();
                if len.is_finite() {
                    touches[touch_count] = Touch {
                        arm: at - heart,
                        normal: push_normal,
                        rolls: false,
                        deep: len - 0.05,
                        pushed: 0.0,
                        rubbed: Vec3::ZERO,
                    };
                    touch_count += 1;
                }
            }
        }
        for _ in 0..LOOPS {
            for t in &mut touches[..touch_count] {
                let soft = |d: Vec3| 1.0 / mass + spin(self.rot, t.arm.cross(d)).cross(t.arm).dot(d);
                let v = vel + ang.cross(t.arm);
                // come out of the ground gently, and never bounce
                let want = if t.deep > 0.0 { (6.0 * (t.deep - 0.004).max(0.0)).min(1.5) } else { t.deep / SIM_DT };
                let more = ((want - v.dot(t.normal)) / soft(t.normal)).max(-t.pushed);
                t.pushed += more;
                vel += t.normal * (more / mass);
                ang += spin(self.rot, t.arm.cross(t.normal * more));
                let v = vel + ang.cross(t.arm);
                let mut slide = v - t.normal * v.dot(t.normal);
                if t.rolls {
                    // a wheel runs on by itself along the bike
                    let way = (ahead - t.normal * ahead.dot(t.normal)).normalize_or_zero();
                    slide -= way * (0.985 * slide.dot(way));
                }
                let fast = slide.length();
                if fast > 1e-4 {
                    let d = slide / fast;
                    let old = t.rubbed;
                    t.rubbed = (old - d * (fast / soft(d))).clamp_length_max(0.65 * t.pushed);
                    let j = t.rubbed - old;
                    vel += j / mass;
                    ang += spin(self.rot, t.arm.cross(j));
                }
            }
        }
        if touch_count > 2 {
            // scraping and rocking die away
            vel *= 1.0 - 0.8 * SIM_DT;
            ang *= 1.0 - 2.5 * SIM_DT;
        }
        self.ang = ang.clamp_length_max(20.0);
        let turn = Quat::from_scaled_axis(self.ang * SIM_DT);
        self.rot = (turn * self.rot).normalize();
        self.pos = heart + vel * SIM_DT - self.rot * middle;
        self.vel = vel - self.ang.cross(self.rot * middle);
        for k in 0..4 {
            let w = &mut self.wheels[k];
            w.hub = self.pos + self.rot * w.hub_rest;
            w.contact = false;
            w.omega *= 1.0 - 0.8 * SIM_DT;
            w.spin += w.omega * SIM_DT;
            w.skid = 0.0;
            w.load = 0.0;
        }
    }

    /// One tick on two wheels. False for a vehicle that is not a two-wheeler.
    pub(super) fn step_ride(&mut self, input: &VehicleInput, world: &dyn WorldQuery) -> bool {
        let Some(mut r) = self.ride.take() else { return false };
        for i in 0..4 {
            self.wheels[i].attached = !self.damage.detached(super::PartKind::wheel(i));
        }
        let on = self.ride_tick(&mut r, input, world);
        self.ride = Some(r);
        on
    }

    fn ride_tick(&mut self, r: &mut Ride, input: &VehicleInput, world: &dyn WorldQuery) -> bool {
        // a crash since the last tick: the parts have been the bike
        let shape = self.shell.as_ref().map_or(0, |s| s.revision());
        if shape != r.shape {
            r.shape = shape;
            self.fall(r);
        }
        if !r.down && !self.rideable() {
            self.fall(r);
        }
        if r.down {
            r.still = if self.vel.length() < 0.5 && self.ang.length() < 0.6 { r.still + SIM_DT } else { 0.0 };
            if !(self.occupied && r.still > 0.8 && self.rideable()) {
                if r.still < 1.5 || self.up().y >= 0.7 {
                    self.tumble(&r.bike.fit, r.origin, world);
                } else {
                    (self.vel, self.ang) = (Vec3::ZERO, Vec3::ZERO);
                }
                return true;
            }
            // whoever gets on picks it up first
            r.rig = self.stood_up(r.rig.frame, world);
            (r.down, r.pull, r.loose, r.still, r.parked) = (false, 0.0, 0.0, 0.0, 1.0);
            r.balance = Balance::default();
            // nothing from before the fall counts as a knock
            (self.vel, self.ang) = (Vec3::ZERO, Vec3::ZERO);
            r.gave = (self.pos, self.vel);
        }
        // pushes and knocks from other cars and blasts
        r.rig.position += self.pos - r.gave.0;
        let knock = self.vel - r.gave.1;
        r.rig.velocity += knock;
        let ridden = self.occupied;
        let speed = r.rig.speed();
        if !ridden && speed > 1.2 || Vec3::new(knock.x, 0.0, knock.z).length() > 2.0 {
            self.fall(r);
            return true;
        }
        // parked and at rest: nothing to work out
        r.parked = approach(r.parked, if ridden { 0.0 } else { 1.0 }, SIM_DT / 0.6);
        r.still = if !ridden && speed < 0.05 { r.still + SIM_DT } else { 0.0 };
        if r.still > 1.5 && r.parked >= 1.0 {
            r.rig.velocity = Vec3::ZERO;
            self.vel = Vec3::ZERO;
            self.ang = Vec3::ZERO;
            r.gave = (self.pos, self.vel);
            return true;
        }
        let none = VehicleInput { brake: 1.0, ..Default::default() };
        let wish = if ridden { *input } else { none };
        let held = r.rig.wheels.map(|w| w.contact);
        let mut hands = r.ridden(&wish);
        if !ridden {
            (hands.front_brake, hands.rear_brake) = (1.0, 1.0);
        }
        // letting go of a loaded jump is the jump
        hands.hop = r.loading && !wish.handbrake && held != [false; 2];
        r.loading = r.hops() && wish.handbrake;
        // backwards goes with the feet
        if ridden && wish.brake > 0.05 && wish.throttle < 0.05 && speed < 0.9 && held[1] {
            let back = -r.rig.forward();
            if r.rig.velocity.dot(back) < 0.8 {
                r.rig.velocity += back * (wish.brake * 2.2 * SIM_DT);
            }
            (hands.front_brake, hands.rear_brake) = (0.0, 0.0);
        }
        let before = r.rig.velocity;
        let road = Road { world, from: r.rig.position.y + 0.55, time: self.time, load: r.rig.frame.static_load(), reach: 0.3 };
        r.rig.step(hands, &road);
        r.body(&wish, ridden);
        let flying = r.rig.wheels.iter().all(|w| !w.contact);
        if flying {
            r.air += SIM_DT;
            // look where it will land, and bring the wheels in line with that
            let v = r.rig.velocity;
            let flat = v.with_y(0.0).length();
            if flat > 1.0 {
                let goal = (v.y / flat).atan().clamp(-0.6, 0.45);
                r.rig.pitch += (goal - r.rig.pitch) * (1.6 * SIM_DT);
            }
        }
        self.follow_ride(r, wish.throttle);
        // ---- what can throw the rider
        if r.rig.impact > shell::CRASH_SPEED {
            let ahead = r.rig.forward();
            let nose = r.rig.position + ahead * r.rig.frame.nose;
            self.vel = before;
            r.gave.1 = before;
            self.fall(r);
            let ground = road.height(self.pos.x, self.pos.z);
            self.begin_crash(nose, -ahead, r.rig.impact, ground);
            return true;
        }
        if !flying && r.air > 0.0 {
            let n = (r.rig.wheels[0].surface.normal + r.rig.wheels[1].surface.normal).normalize_or(Vec3::Y);
            let hard = -before.dot(n);
            let slope = (r.rig.wheels[0].point.y - r.rig.wheels[1].point.y).atan2(r.rig.frame.wheelbase);
            if r.air > 0.25 {
                self.events.push(VehicleEvent::Landed { speed: hard.max(0.0) });
                self.trauma = (self.trauma + (hard / 22.0).clamp(0.0, 0.35)).min(1.0);
            }
            let crooked = r.air > 0.25 && (r.rig.pitch - slope).abs() > 0.95;
            r.air = 0.0;
            if hard > HARDEST_LANDING || crooked {
                self.fall(r);
                return true;
            }
        }
        let [front, rear] = r.rig.wheels;
        let gone = front.contact && front.slip > 0.55 || rear.contact && rear.slip > 0.92 && r.rig.lean.abs() > 0.5;
        r.loose = if gone && r.rig.lean.abs() > 0.4 && speed > 4.0 { r.loose + SIM_DT } else { (r.loose - 2.0 * SIM_DT).max(0.0) };
        let wet = world.water_at(self.pos, self.time).is_some_and(|w| w.height - (r.rig.position.y - r.rig.frame.radii[0]) > WADE);
        if r.loose > 0.35 || wet {
            self.fall(r);
        }
        true
    }

    /// The rigid body and its four wheels, two and two in one place, follow the solver.
    fn follow_ride(&mut self, r: &mut Ride, throttle: f32) {
        let old = self.rot;
        (self.pos, self.rot) = r.pose();
        self.vel = r.rig.velocity;
        let mut d = self.rot * old.inverse();
        if d.w < 0.0 {
            d = -d;
        }
        self.ang = (d.to_scaled_axis() / SIM_DT).clamp_length_max(12.0);
        r.gave = (self.pos, self.vel);
        let (head, turn) = r.fork();
        let stroke = r.stroke();
        for k in 0..4 {
            let (i, side) = (k / 2, k % 2);
            let from = &r.rig.wheels[i];
            let w = &mut self.wheels[k];
            let mut hub = w.hub_rest;
            if i == 0 {
                hub = head + turn * (hub + r.bike.fit.up.normalize_or(Vec3::Y) * stroke[0] - head);
            } else {
                hub.y += stroke[1];
            }
            w.hub = self.pos + self.rot * hub;
            w.omega = from.omega;
            w.spin = from.spin;
            w.steer = if i == 0 { r.rig.steer } else { 0.0 };
            w.compression = from.travel - r.rig.frame.sag[i];
            w.contact = from.contact;
            w.contact_point = from.point;
            w.normal = from.surface.normal;
            w.load = 0.5 * from.load;
            w.slip_ratio = from.slip;
            w.skid = if from.contact && side == 0 { smoothstep(0.35, 0.9, from.slip) * smoothstep(1.5, 5.0, r.rig.speed()) } else { 0.0 };
        }
        self.airborne_time = r.air;
        if r.bike.pedalled() {
            self.rpm = 0.0;
        } else {
            let along = r.rig.velocity.dot(r.rig.forward());
            self.gear = self.gear.max(0);
            self.update_gearbox(along, throttle);
            let g = self.gear.max(1) as usize - 1;
            let turning = self.wheels[2].omega.abs() * self.spec.gear_ratios[g] * self.spec.final_drive() * 60.0 / std::f32::consts::TAU;
            let idle = if self.occupied { 0.18 * self.spec.redline_rpm } else { 0.0 };
            let goal = turning.max(idle + 0.25 * throttle * self.spec.redline_rpm).min(self.spec.redline_rpm);
            self.rpm += (goal - self.rpm) * (1.0 - (-14.0 * SIM_DT).exp());
        }
    }

    /// Where the parts that go with `what` are, from where they are drawn: both in the frame of the
    /// vehicle. Everything stays put on four wheels.
    #[must_use]
    pub fn part_place(&self, what: Goes) -> Mat4 {
        /// From the hinge of a swinging arm to the axle, m.
        const ARM: f32 = 0.52;
        let Some(r) = self.ride.as_deref() else { return Mat4::IDENTITY };
        let f = &r.bike.fit;
        let about = |at: Vec3, q: Quat| Mat4::from_translation(at) * Mat4::from_quat(q) * Mat4::from_translation(-at);
        let (head, steer) = r.fork();
        let stroke = r.stroke();
        let up = Mat4::from_translation(f.up.normalize_or(Vec3::Y) * stroke[0]);
        let round = |k: usize| about(self.wheels[k].hub_rest.with_x(0.0), Quat::from_rotation_x(self.wheels[k].spin));
        let axle = self.wheels[2].hub_rest;
        let arm = about(axle.with_x(0.0) + Vec3::Z * ARM, Quat::from_rotation_x((stroke[1] / ARM).clamp(-0.5, 0.5).asin()));
        let fore = about(self.wheels[0].hub_rest.with_x(0.0) - Vec3::Z * ARM, Quat::from_rotation_x((-stroke[0] / ARM).clamp(-0.5, 0.5).asin()));
        let crank = |level: Option<f32>| {
            f.cranks.map_or(Mat4::IDENTITY, |(axle, long)| {
                let (axle, q) = (axle - r.origin, Quat::from_rotation_x(r.crank));
                level.map_or_else(|| about(axle, q), |way| {
                    let out = Vec3::Z * (way * long);
                    Mat4::from_translation(q * out - out)
                })
            })
        };
        match what {
            Goes::Frame => Mat4::IDENTITY,
            Goes::Bars => about(head, steer),
            Goes::FrontWheel => about(head, steer) * up,
            Goes::FrontSpin => about(head, steer) * up * round(0),
            Goes::FrontArm => fore,
            Goes::RearWheel => arm,
            Goes::RearSpin => arm * round(2),
            Goes::Cranks => crank(None),
            Goes::PedalLeft => crank(Some(1.0)),
            Goes::PedalRight => crank(Some(-1.0)),
        }
    }

    /// Where a foot put down beside the bike finds the ground, left and right, in the frame of the
    /// vehicle.
    #[must_use]
    pub fn footholds(&self, world: &dyn WorldQuery) -> Option<[Vec3; 2]> {
        let r = self.ride.as_deref()?;
        let seat = r.bike.fit.seat - r.origin;
        Some([1.0, -1.0].map(|way| {
            let mut at = self.pos + self.rot * Vec3::new(way * 0.30, seat.y, seat.z + 0.16);
            at.y = world.ground_below(at);
            self.rot.inverse() * (at - self.pos)
        }))
    }

    /// Where the rider sits, holds on and puts the feet; none on four wheels or when it is down.
    #[must_use]
    pub fn saddle(&self) -> Option<Saddle> {
        let r = self.ride.as_deref().filter(|r| !r.down)?;
        let f = &r.bike.fit;
        let (head, turn) = r.fork();
        let both = |p: Vec3| [p, Vec3::new(-p.x, p.y, p.z)];
        let grips = both(f.grip - r.origin).map(|p| head + turn * (p - head));
        let outward = both(r.outward).map(|way| turn * way);
        let mut feet = both(f.peg - r.origin);
        let mut toes_down = [0.0; 2];
        if let Some((axle, long)) = f.cranks {
            for (k, way) in [1.0f32, -1.0].into_iter().enumerate() {
                let (s, c) = r.crank.sin_cos();
                let off = f.peg - (axle + Vec3::Z * long);
                feet[k] = axle - r.origin + Vec3::new(way * off.x, off.y - way * s * long, off.z + way * c * long);
                // heels rise behind the stroke
                toes_down[k] = 0.16 - 0.22 * way * c + 0.10 * way * s;
            }
        }
        // the left foot goes down first; with a low seat both reach
        let both_reach = f.seat.y < 0.82;
        let on_ground = [smoothstep(0.0, 1.0, r.foot_down), if both_reach { smoothstep(0.2, 1.0, r.foot_down) } else { 0.0 }];
        // bars near the height of the seat are there to lie down behind
        let low = smoothstep(0.20, 0.05, f.grip.y - f.seat.y);
        Some(Saddle {
            seat: f.seat - r.origin,
            tuck: low * smoothstep(0.25, 0.75, r.rig.speed() / self.spec.top_speed_mps.max(1.0)),
            look: 0.45 * r.lean() + 0.5 * r.rig.steer,
            grips,
            outward,
            feet,
            toes_down,
            out_of_saddle: r.out_of_saddle,
            crouch: r.crouch,
            on_ground,
            // what the bike does under the body, the shoulders do not
            lean: r.lean() + r.rock(),
            steer: r.rig.steer,
            speed: r.rig.speed(),
            sway: r.balance.sway(),
        })
    }
}

#[cfg(test)]
#[path = "cycle_tests.rs"]
mod tests;

#[cfg(test)]
mod w14b_cycle_tests {
    use super::*;
    use crate::testworld::TestWorld;
    use crate::{Surface, WaterSample};
    use foreplay_crumple::cycles::CYCLES;
    use std::sync::Arc;

    struct SubnormalPushCycleWorld {
        push: Vec2,
    }

    impl WorldQuery for SubnormalPushCycleWorld {
        fn height(&self, _x: f32, _z: f32) -> f32 {
            0.0
        }

        fn blocked(&self, _p: Vec3, _r: f32) -> bool {
            false
        }

        fn push_out(&self, _p: Vec3, _r: f32) -> Vec2 {
            self.push
        }

        fn surface(&self, _x: f32, _z: f32) -> Surface {
            Surface::Asphalt
        }

        fn water(&self, _x: f32, _z: f32, _t: f32) -> Option<WaterSample> {
            None
        }
    }

    #[test]
    fn tumble_subnormal_push_out_never_produces_nan() {
        let flat = TestWorld::flat();
        let bike = &CYCLES[0];
        let pat = Arc::new(Pattern::new(&bike.car));
        for subnormal in [
            Vec2::new(1e-30, 0.0),
            Vec2::new(0.0, f32::MIN_POSITIVE * 1e-4),
            Vec2::new(-1e-38, 1e-38),
            Vec2::new(f32::NAN, 0.0),
        ] {
            let mut v = Vehicle::from_parts(pat.clone(), Vec3::ZERO, 0.0, &flat);
            v.occupied = false;
            {
                let r = v.ride.as_mut().expect("two-wheeler ride");
                r.down = true;
                r.still = 0.0;
            }
            v.vel = Vec3::new(0.0, -0.5, 2.0);
            let w = SubnormalPushCycleWorld { push: subnormal };
            for _ in 0..30 {
                v.step_120hz(&VehicleInput::default(), &w);
                assert!(
                    v.pos.is_finite() && v.vel.is_finite() && v.ang.is_finite() && v.rot.is_finite() && v.rot.is_normalized(),
                    "tumble produced non-finite state on subnormal push {subnormal:?}: pos={:?} vel={:?} ang={:?} rot={:?}",
                    v.pos,
                    v.vel,
                    v.ang,
                    v.rot,
                );
            }
        }
    }
}
