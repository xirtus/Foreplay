//! Cars made of their real parts (`foreplay-crumple`), wrecked while they are driven.
//!
//! A car with a [`Shell`] is a rigid body on its suspension until something hits it harder than a
//! parking bump. From then on, for a tenth of a second or so, the parts themselves are the car:
//! every node of the shell meets the ground, the walls and other cars, the metal folds, joints let
//! go, and where the cabin ends up and how fast it still goes is where the rigid car picks up
//! again. The crush zones, latches and panes of [`Damage`](super::damage::Damage) are read off the
//! shell afterwards, so everything that asks them (steering pull, engine, sounds) stays right.

use super::damage::{Attach, Debris, GlassState, Pane, PartKind};
use super::seat::Cockpit;
use super::spec::{VehicleArchetype, VehicleSpec};
use super::{SIM_DT, Vehicle, VehicleEvent};
use crate::WorldQuery;
use bevy_math::{IVec3, Quat, Vec2, Vec3};
use foreplay_crumple::kit::Drives;
use foreplay_crumple::live::dangle::{Dangler, Ride};
use foreplay_crumple::live::dent::Struck;
use foreplay_crumple::live::{Balance, Corner, Door, Face, Hold, Pattern, STEP, Scrap, Whose, Wreck, step_both};
use std::sync::Arc;

/// Closing speed (m/s) at which metal starts to give.
pub const CRASH_SPEED: f32 = 2.5;
/// The same for the belly on the ground, which is built for a knock.
pub const SLAM_SPEED: f32 = 5.0;
/// No crash is followed for longer than this (s).
const LONGEST: f32 = 0.4;
/// Seconds a door takes to open or shut.
const DOOR_TIME: f32 = 0.8;
/// Pieces lying about that belong to one car.
const MAX_SCRAPS: usize = 40;

/// A piece that came off, with the mesh it had at that moment.
#[derive(Clone, Debug)]
pub struct ShellScrap {
    pub body: Debris,
    pub scrap: Arc<Scrap>,
}

/// The real parts of one car.
#[derive(Clone, Debug)]
pub struct Shell {
    wreck: Wreck,
    /// The rig's origin on the drawing.
    origin: Vec3,
    crashing: bool,
    /// Seconds into this crash, and seconds nothing much has happened.
    since: f32,
    calm: f32,
    eaten: f32,
    /// Time not yet stepped.
    owed: f32,
    /// Stepped together with another car.
    linked: bool,
    /// Pushes of the other car: this tick, all together; the fastest they closed, and whether the
    /// metal has sprung back.
    blow: Blow,
    total: Vec3,
    closing: f32,
    sprung: bool,
    /// The wall it ran into: where, and which way it pushes.
    wall: Option<(Vec3, Vec3)>,
    /// How far the wheels stood below the ground when the crash began: springs do not count here.
    sunk: f32,
    faces: Vec<(u32, Face)>,
    /// What a rigid neighbour offers for the next tick, and what it has been given so far.
    later: Vec<(u32, Face)>,
    given: (Vec3, Vec3, f32),
    last: Quat,
    pub scraps: Vec<ShellScrap>,
    hull: (Vec3, Vec3),
    /// Weight, and how often it has changed.
    balance: Balance,
    weighed: u32,
    revision: u32,
    lost: Vec<(PartKind, Vec3)>,
    /// Panels that hang on by a bolt or two, and the speed of the car a tick ago.
    dangling: Vec<Dangler>,
    before: Vec3,
    /// How far each door is meant to stand open, and where it is on its way, both 0 to 1.
    wanted: Vec<f32>,
    on_way: Vec<f32>,
    cockpit: Option<Cockpit>,
    /// Reusable flat CSR broadphase scratch for car-to-car crash pairs (0 steady-state allocs).
    scratch: PairScratch,
}

fn archetype(t: &Drives) -> VehicleArchetype {
    if t.low { VehicleArchetype::ApexGT } else { VehicleArchetype::VanguardMuscle }
}

/// The rig's numbers for a car made from parts.
#[must_use]
pub fn spec_for(p: &Pattern, t: &Drives) -> VehicleSpec {
    let (lo, hi) = p.bounds;
    let hy = 0.42;
    let base = 0.5 * (p.hubs[0].z - p.hubs[2].z);
    let origin_y = p.hubs[0].y + 0.55 * hy;
    let base_spec = archetype(t).spec();
    VehicleSpec {
        mass_kg: p.mass,
        half_extents: [0.5 * (hi.x - lo.x), hy, 0.5 * (hi.z - lo.z)],
        cabin_height_m: (hi.y - origin_y - 0.9 * hy).max(0.1),
        wheel_radius_m: p.tyre.0,
        wheel_width_m: p.tyre.1,
        wheelbase_half_z: base,
        track_half_x: 0.25 * (p.hubs[0].x - p.hubs[1].x + p.hubs[2].x - p.hubs[3].x),
        suspension_stiffness: t.spring,
        suspension_damping: 0.42 * 2.0 * (t.spring * p.mass * 0.25).sqrt(),
        top_speed_mps: t.top_speed,
        peak_drive_force_n: (2.1 * p.mass * 27.0 / t.to_sixty).min(0.62 * 9.81 * p.mass * t.grip),
        brake_force_n: 0.95 * 9.81 * p.mass * t.grip,
        max_steer_rad: 0.56,
        tire_grip: t.grip,
        front_drive_bias: t.front_drive,
        ram_resistance: 1.0,
        redline_rpm: t.redline_rpm,
        drag_area: t.drag_area,
        ride_offset: 0.0,
        rear_wing: false,
        ..base_spec
    }
}

/// The latched parts and panes every car has, by the names its builder gave them.
fn names(p: PartKind) -> &'static [&'static str] {
    match p {
        PartKind::Hood => &["hood", "bonnet", "front lid"],
        PartKind::Trunk => &["boot lid", "tailgate", "engine lid"],
        PartKind::DoorLeft => &["front door left", "door left"],
        PartKind::DoorRight => &["front door right", "door right"],
        PartKind::BumperFront => &["front bumper cover", "front bumper", "front bumper left"],
        PartKind::BumperRear => &["rear bumper cover", "rear bumper", "rear bumper left"],
        PartKind::WheelFL => &["front tyre left"],
        PartKind::WheelFR => &["front tyre right"],
        PartKind::WheelRL => &["rear tyre left"],
        PartKind::WheelRR => &["rear tyre right"],
        _ => &[],
    }
}

fn pane_names(p: Pane) -> &'static [&'static str] {
    match p {
        Pane::Windshield => &["windscreen", "windscreen left"],
        Pane::Rear => &["rear window"],
        Pane::Left => &["front door glass left", "door glass left"],
        Pane::Right => &["front door glass right", "door glass right"],
    }
}

impl Shell {
    /// Where the driver sits, when the car has a seat behind a steering wheel.
    #[must_use]
    pub fn cockpit(&self) -> Option<&Cockpit> {
        self.cockpit.as_ref()
    }

    #[must_use]
    pub fn new(pattern: Arc<Pattern>) -> Self {
        let p = &pattern;
        let origin = Self::origin_of(p);
        let hull = (p.bounds.0 - origin, p.bounds.1 - origin);
        let doors = p.doors.len();
        let cockpit = Cockpit::of(p, origin);
        let mut balance = p.balance();
        balance.middle -= origin;
        Self {
            cockpit,
            balance,
            weighed: 0,
            wreck: Wreck::new(pattern),
            origin,
            crashing: false,
            since: 0.0,
            calm: 0.0,
            eaten: 0.0,
            owed: 0.0,
            linked: false,
            blow: Blow::default(),
            total: Vec3::ZERO,
            closing: 0.0,
            sprung: false,
            wall: None,
            sunk: 0.0,
            faces: vec![],
            later: vec![],
            given: Default::default(),
            last: Quat::IDENTITY,
            scraps: vec![],
            hull,
            revision: 0,
            lost: vec![],
            dangling: vec![],
            before: Vec3::ZERO,
            wanted: vec![0.0; doors],
            on_way: vec![0.0; doors],
            scratch: PairScratch::default(),
        }
    }

    #[must_use]
    pub fn wreck(&self) -> &Wreck {
        &self.wreck
    }

    #[must_use]
    pub fn pattern(&self) -> &Arc<Pattern> {
        &self.wreck.pattern
    }

    /// Where the origin of such a car lies on its drawing.
    #[must_use]
    pub fn origin_of(p: &Pattern) -> Vec3 {
        Vec3::new(0.0, p.hubs[0].y + 0.55 * 0.42, 0.5 * (p.hubs[0].z + p.hubs[2].z))
    }

    /// Where the drawing's origin is in the frame of the car.
    #[must_use]
    pub fn origin(&self) -> Vec3 {
        self.origin
    }

    /// Panels that hang on by a bolt or two and swing by themselves. [`Shell::skin`] has them as
    /// the crash left them; [`Dangler::place`], about [`Shell::origin`], says where they are now.
    #[must_use]
    pub fn dangling(&self) -> &[Dangler] {
        &self.dangling
    }

    /// Leave every panel where it hangs, as part of the metal again.
    fn hold_still(&mut self) {
        for d in std::mem::take(&mut self.dangling) {
            self.wreck.leave(&d);
        }
    }

    /// Metal is folding right now.
    #[must_use]
    pub fn crashing(&self) -> bool {
        self.crashing
    }

    /// Changes whenever the shape does; 0 is as new.
    #[must_use]
    pub fn revision(&self) -> u32 {
        self.revision
    }

    /// What the car weighs as it stands, where its centre of gravity is and its inertia about that,
    /// in the frame of the car. New numbers when a part has come off, metal has bent or a door has
    /// swung, once that is over: see [`Shell::weighed`].
    #[must_use]
    pub fn balance(&self) -> &Balance {
        &self.balance
    }

    /// Changes whenever [`Shell::balance`] does; 0 is as new.
    #[must_use]
    pub fn weighed(&self) -> u32 {
        self.weighed
    }

    /// The tyres as drawn, in the frame of the car: front left, front right, rear left, rear right.
    #[must_use]
    pub fn corners(&self) -> [Corner; 4] {
        self.wreck.pattern.corners.map(|c| Corner { hub: c.hub - self.origin, ..c })
    }

    /// Something small goes through or into the windscreen at a point in the frame of the car.
    pub(super) fn star(&mut self, local: Vec3, size: f32) {
        self.wreck.crack(local + self.origin, size);
        self.revision = self.revision.wrapping_add(1);
    }

    /// A small thing strikes the car at rest or driving, in its own frame.
    fn blow(&mut self, from: Vec3, dir: Vec3, reach: f32, wide: f32, joules: f32) -> Option<Struck> {
        let mut hit = self.wreck.blow(from + self.origin, dir, reach, wide, joules)?;
        hit.at -= self.origin;
        self.revision = self.revision.wrapping_add(1);
        Some(hit)
    }

    /// A bullet has struck near this place.
    pub(super) fn pock(&mut self, local: Vec3, dir: Vec3) {
        // through a pane it leaves by itself; metal takes some tens of joules before it tears
        self.blow(local - dir * 1.2, dir, 2.4, 0.03, 40.0);
    }

    /// Has it airbags at all?
    #[must_use]
    pub fn has_airbags(&self) -> bool {
        self.wreck.pattern.parts.iter().any(|p| p.name.ends_with("airbag"))
    }

    fn weigh(&mut self) {
        self.balance = self.wreck.balance();
        self.balance.middle -= self.origin;
        self.weighed = self.weighed.wrapping_add(1);
    }

    /// Box round the bent car, in its own frame.
    #[must_use]
    pub fn hull(&self) -> (Vec3, Vec3) {
        self.hull
    }

    /// Points and normals of [`Pattern::skin`], bent, in the frame of a car at `pos`, `rot`.
    #[must_use]
    pub fn skin(&self, pos: Vec3, rot: Quat) -> (Vec<Vec3>, Vec<Vec3>) {
        let (mut p, mut n) = self.wreck.skin();
        if self.crashing {
            let back = rot.inverse();
            p.iter_mut().for_each(|x| *x = back * (*x - pos));
            n.iter_mut().for_each(|x| *x = back * *x);
        } else {
            p.iter_mut().for_each(|x| *x -= self.origin);
        }
        (p, n)
    }

    /// Everything that opens, in the order [`Vehicle::open_door`] counts them.
    #[must_use]
    pub fn doors(&self) -> &[Door] {
        &self.wreck.pattern.doors
    }

    /// Is this door open, or on its way?
    #[must_use]
    pub fn door_is_open(&self, door: usize) -> bool {
        self.wanted[door] > 0.0
    }

    /// Does this door still hang on its hinge as it should?
    fn opens(&self, door: usize) -> bool {
        self.wreck.swings(door) && !self.dangling.iter().any(|d| d.bodies.contains(&self.doors()[door].bodies[0]))
    }

    fn step_doors(&mut self, dt: f32) {
        for k in 0..self.wanted.len() {
            let (to, now) = (self.wanted[k], self.on_way[k]);
            if to == now {
                continue;
            }
            let next = if to > now { (now + dt / DOOR_TIME).min(to) } else { (now - dt / DOOR_TIME).max(to) };
            self.on_way[k] = next;
            // off with a push, to rest on its stop
            if !self.opens(k) || !self.wreck.swing(k, next * next * (3.0 - 2.0 * next)) {
                (self.wanted[k], self.on_way[k]) = (0.0, 0.0);
            }
            self.revision = self.revision.wrapping_add(1);
            if self.on_way[k] == self.wanted[k] {
                self.weigh();
            }
        }
    }

    /// Points of a pane on the unharmed car, in the frame of the car.
    #[must_use]
    pub fn pane(&self, pane: Pane) -> Vec<Vec3> {
        let p = &self.wreck.pattern;
        let Some(b) = p.body(pane_names(pane)) else { return vec![] };
        p.parts.iter().filter(|x| x.body == b).flat_map(|x| &p.skin.points[x.points.start as usize..x.points.end as usize]).map(|x| *x - self.origin).collect()
    }

    /// Middle of a wheel and the way it stands, in the frame of a car at `pos`, `rot`.
    #[must_use]
    pub fn wheel(&self, k: usize, pos: Vec3, rot: Quat) -> (Vec3, Quat) {
        let (c, q) = self.wreck.wheel(k);
        if self.crashing { (rot.inverse() * (c - pos), rot.inverse() * q) } else { (c - self.origin, q) }
    }
}

impl Vehicle {
    /// A parked car made of its real parts.
    #[must_use]
    pub fn from_parts(pattern: Arc<Pattern>, at: Vec3, yaw: f32, world: &dyn WorldQuery) -> Self {
        let bike = foreplay_crumple::cycles::Cycle::named(pattern.name);
        let t = bike.map(|b| &b.car).or_else(|| foreplay_crumple::CARS.iter().find(|c| c.name == pattern.name)).expect("a pattern is of a car in the garage").drives;
        let mut car = Self::with_spec(archetype(&t), spec_for(&pattern, &t), at, yaw, world);
        // the one with pumps on its legs
        car.level = (pattern.name == "cashmere").then(|| super::LevelRide::new(24_000.0, 7000.0));
        if let Some(b) = bike {
            car.make_cycle(b, &pattern, world);
        }
        car.bay = car.ride.is_none().then(|| super::Bay::of(&pattern));
        car.shell = Some(Box::new(Shell::new(pattern)));
        if car.ride.is_none() {
            car.take_weight();
            let own = car.shell.as_ref().map(|s| s.corners());
            for (c, o) in car.corners.iter_mut().zip(own.into_iter().flatten()) {
                c.rim_m = o.rim.clamp(0.4 * o.tyre, 0.85 * o.tyre);
            }
        }
        car
    }

    /// Weight, centre of gravity and inertia as the parts have them now.
    pub(super) fn take_weight(&mut self) {
        let Some(s) = &self.shell else { return };
        let b = s.balance();
        let (f, r) = (self.wheels[0].hub_rest.z, self.wheels[2].hub_rest.z);
        self.spec.mass_kg = b.mass;
        self.heft = super::Heft {
            center: b.middle.with_x(0.0),
            turns: b.inertia.inverse(),
            unsprung: b.unsprung.map(|u| u.max(10.0)),
            front: ((b.middle.z - r) / (f - r).max(0.5)).clamp(0.2, 0.8),
        };
    }

    /// The real parts, for cars that have them.
    #[must_use]
    pub fn shell(&self) -> Option<&Shell> {
        self.shell.as_deref()
    }

    /// Open or shut one of [`Shell::doors`]. False when it is not there any more, or metal is folding.
    pub fn open_door(&mut self, door: usize, open: bool) -> bool {
        let Some(s) = &mut self.shell else { return false };
        if door >= s.wanted.len() || s.crashing || !s.opens(door) {
            return false;
        }
        s.wanted[door] = f32::from(u8::from(open));
        if open && s.doors()[door].along.z > 0.5 {
            // a canopy that slides forward needs the room over the hood
            for k in 0..s.wanted.len() {
                if s.doors()[k].name == "hood" {
                    s.wanted[k] = 0.0;
                }
            }
        }
        true
    }

    /// The door, hood or lid that somebody at `from` can lay a hand on: the nearest one still
    /// hanging on its hinge, no farther than `reach` metres.
    #[must_use]
    pub fn door_near(&self, from: Vec3, reach: f32) -> Option<usize> {
        let s = self.shell.as_ref()?;
        let p = &s.wreck.pattern;
        let at = self.rot.inverse() * (from - self.pos) + s.origin;
        let far = |k: usize| {
            let b = s.doors()[k].bodies[0];
            let points = p.parts.iter().filter(|x| x.body == b).flat_map(|x| &p.skin.points[x.points.start as usize..x.points.end as usize]);
            // height does not matter: a hand goes up and down
            points.map(|x| Vec2::new(x.x - at.x, x.z - at.z).length()).fold(f32::MAX, f32::min)
        };
        (0..s.doors().len()).filter(|&k| s.opens(k)).map(|k| (far(k), k)).filter(|x| x.0 < reach).min_by(|a, b| a.0.total_cmp(&b.0)).map(|x| x.1)
    }

    /// A boot, a bat or a cart `wide` metres across comes from a place in the world along `dir` and
    /// gives up this many joules, and `push` (N·s), to the first thing of the car within `reach`.
    /// Where it landed and how deep the dent is (m). A car that is folding in a crash feels none.
    pub fn struck(&mut self, from: Vec3, dir: Vec3, reach: f32, wide: f32, joules: f32, push: f32) -> Option<(Vec3, f32)> {
        let back = self.rot.inverse();
        let s = self.shell.as_mut().filter(|s| !s.crashing)?;
        let hit = s.blow(back * (from - self.pos), back * dir, reach, wide, joules)?;
        let at = self.pos + self.rot * hit.at;
        let body = s.wreck.pattern.parts[hit.part].body;
        for pane in Pane::ALL {
            if s.wreck.pattern.body(pane_names(pane)) != Some(body) {
                continue;
            }
            let g = &mut self.damage.glass[pane as usize];
            if hit.through && *g != GlassState::Shattered {
                *g = GlassState::Shattered;
                self.events.push(VehicleEvent::GlassShattered { pane, pos: at });
            } else if pane == Pane::Windshield && *g == GlassState::Intact && !s.wreck.cracks().is_empty() {
                *g = GlassState::Cracked;
                self.events.push(VehicleEvent::GlassCracked { pane });
            }
        }
        if push > 0.0 {
            self.knock(at, dir.normalize_or_zero() * push);
        }
        Some((at, hit.deep))
    }

    /// Knocks the car as a whole, newton seconds, also in the middle of a crash.
    pub fn shoved(&mut self, at: Vec3, push: Vec3) {
        match &mut self.shell {
            Some(s) if s.crashing => s.wreck.strike(push, at),
            _ => self.knock(at, push),
        }
    }

    /// Something far heavier than the car lies on it, stamps on it or sweeps through it: a car made
    /// of parts is crushed by it in its next step. `inside` says for a place in the world where the
    /// nearest surface of that thing is, which way it faces and how fast it moves, if the place is
    /// inside. True when it touches the car.
    pub fn crushed(&mut self, ground: f32, inside: impl Fn(Vec3) -> Option<(Vec3, Vec3, Vec3)>) -> bool {
        let (pos, rot) = (self.pos, self.rot);
        let Some(s) = &self.shell else { return false };
        let pat = s.wreck.pattern.clone();
        let place = |i: usize| if s.crashing { s.wreck.at[i] } else { pos + rot * (s.wreck.at[i] - s.origin) };
        let on: Vec<(usize, (Vec3, Vec3, Vec3))> = (0..pat.nodes()).filter_map(|i| Some((i, inside(place(i))?))).collect();
        let Some(&(_, (at, normal, velocity))) = on.first() else { return false };
        if !s.crashing {
            let closing = (velocity - self.vel).dot(normal);
            if closing < 0.5 {
                return true;
            }
            self.begin_crash(at, normal, closing, ground);
        }
        if let Some(s) = &mut self.shell {
            s.later.extend(on.into_iter().map(|(i, (at, normal, velocity))| (i as u32, Face { whose: Whose::World, at, normal, velocity, friction: 0.6 })));
        }
        true
    }

    /// Rolling into something too slowly to crash still marks a panel. `share` is how much of the
    /// weight of the car is behind it. Bumpers give and come back at a walk, doors do not.
    pub(super) fn soft_bump(&mut self, p: Vec3, n: Vec3, closing: f32, share: f32) {
        let end = (self.rot.inverse() * n).z.abs() > 0.7;
        let free = if end { 1.1 } else { 0.4 };
        if self.shell.is_none() || self.far || closing <= free {
            return;
        }
        // most of it goes into the springs and the tyres
        let joules = 0.06 * self.spec.mass_kg * share * (closing * closing - free * free);
        // from well outside: where cars touch may already lie a hand inside the bumper
        self.struck(p + n * 1.6, -n, 2.6, 0.14, joules, 0.0);
    }

    pub(super) fn step_doors(&mut self, dt: f32) {
        if let Some(s) = &mut self.shell {
            s.step_doors(dt);
        }
    }

    /// Lower and upper corner of the body box (only x and z are used).
    pub(super) fn hull_box(&self) -> (Vec3, Vec3) {
        let h = Vec3::from_array(self.spec.half_extents);
        self.shell.as_ref().map_or((-h, h), |s| s.hull)
    }

    /// How far someone standing at `feet`, `r` metres round, has to step aside to be out of the car.
    #[must_use]
    pub fn step_aside(&self, feet: Vec3, r: f32) -> Vec3 {
        const TALL: f32 = 1.7;
        let (lo, hi) = self.hull_box();
        let [_, hy, _] = self.spec.half_extents;
        let at = self.rot.inverse() * (feet + Vec3::Y * 0.5 * TALL - self.pos);
        let roof = hy + self.spec.cabin_height_m;
        if at.y - 0.5 * TALL > roof - 0.25 || at.y + 0.5 * TALL < -hy {
            return Vec3::ZERO;
        }
        let near = Vec3::new(at.x.clamp(lo.x, hi.x), at.y, at.z.clamp(lo.z, hi.z));
        let gap = at - near;
        let out = if gap != Vec3::ZERO {
            gap.normalize() * (r - gap.length()).max(0.0)
        } else {
            // inside: by the shortest way
            [Vec3::X * (hi.x - at.x + r), Vec3::X * (lo.x - at.x - r), Vec3::Z * (hi.z - at.z + r), Vec3::Z * (lo.z - at.z - r)].into_iter().min_by(|a, b| a.length_squared().total_cmp(&b.length_squared())).unwrap_or_default()
        };
        (self.rot * out).with_y(0.0)
    }

    /// Somebody goes through a pane while the car folds: it leaves its frame.
    pub fn burst(&mut self, pane: Pane) {
        let Some(s) = self.shell.as_mut().filter(|s| s.crashing) else { return };
        if let Some(b) = s.wreck.pattern.body(pane_names(pane)) {
            s.wreck.tear(b);
        }
    }

    pub fn crashing(&self) -> bool {
        self.shell.as_ref().is_some_and(|s| s.crashing)
    }

    /// Hand the car over to its parts.
    pub(super) fn begin_crash(&mut self, p: Vec3, n: Vec3, closing: f32, world_ground: f32) {
        let (pos, rot, vel, ang) = (self.pos, self.rot, self.vel, self.ang);
        let Some(s) = &mut self.shell else { return };
        if s.crashing {
            return;
        }
        s.hold_still();
        let to = pos - rot * s.origin;
        s.wreck.place(to, rot, vel + ang.cross(to - pos), ang);
        s.crashing = true;
        (s.since, s.calm, s.owed) = (0.0, 0.0, 0.0);
        s.wreck.tick = if self.far { 2.0 * STEP } else { STEP };
        (s.blow, s.total, s.closing, s.sprung) = (Blow::default(), Vec3::ZERO, 0.0, false);
        s.wall = None;
        s.eaten = s.wreck.eaten;
        s.last = rot;
        let pat = s.wreck.pattern.clone();
        let low = s.wreck.at.iter().enumerate().filter(|(i, _)| pat.rolls(*i)).map(|(_, x)| x.y).fold(f32::MAX, f32::min);
        s.sunk = (world_ground - low).clamp(0.0, 0.25);
        s.wreck.pushed = Default::default();
        self.events.push(VehicleEvent::Impact { point: p, normal: n, impulse: self.spec.mass_kg * closing });
        self.trauma = (self.trauma + (closing / 14.0).clamp(0.18, 1.0)).min(1.0);
        self.damage.impacts += 1;
        self.damage.last_impulse = self.spec.mass_kg * closing;
    }

    /// What it hit does not move: it is thrown back from there once the metal stops folding.
    pub(super) fn crash_into_wall(&mut self, p: Vec3, n: Vec3) {
        if let Some(s) = &mut self.shell {
            s.wall = Some((p, n));
        }
    }

    /// One tick of a crash: find what every node may touch, then step (unless another car does).
    pub(super) fn step_crash(&mut self, world: &dyn WorldQuery) {
        let Some(s) = &mut self.shell else { return };
        if s.linked && s.owed >= s.wreck.tick {
            // the other car has not come by; go on alone
            s.linked = false;
            run(s, None);
        }
        s.faces.clear();
        s.faces.append(&mut s.later);
        for (i, x) in s.wreck.at.iter().enumerate() {
            let v = s.wreck.speed[i];
            let ahead = *x + v * SIM_DT;
            let g = world.ground_below(Vec3::new(x.x, x.y + 0.6, x.z));
            if ahead.y.min(x.y) < g + 0.1 {
                let normal = if (g - world.height(x.x, x.z)).abs() < 0.05 { world.normal(x.x, x.z) } else { Vec3::Y };
                s.faces.push((i as u32, Face { whose: Whose::World, at: Vec3::new(x.x, g - s.sunk, x.z), normal, velocity: Vec3::ZERO, friction: 0.7 }));
            }
            // walls push sideways; look where the node will be
            // (each at its own height: a kerb holds the sill and lets the roof go on)
            let push = world.push_out_span(Vec3::new(ahead.x, ahead.y - 0.02, ahead.z), 0.02, 0.04);
            if push != Vec2::ZERO {
                let push = Vec3::new(push.x, 0.0, push.y);
                let normal = push.normalize();
                s.faces.push((i as u32, Face { whose: Whose::World, at: ahead + push - normal * 0.02, normal, velocity: Vec3::ZERO, friction: 0.45 }));
            }
        }
        s.owed += SIM_DT;
        if !s.linked {
            run(s, None);
        }
        self.follow_crash();
    }

    /// Read place, speed and damage back from the parts; end the crash when it is over.
    fn follow_crash(&mut self) {
        let Some(s) = &mut self.shell else { return };
        s.since += SIM_DT;
        s.revision = s.revision.wrapping_add(1);
        let (at, q) = s.wreck.pose();
        self.rot = q.normalize();
        self.pos = at + self.rot * s.origin;
        if let (Some((p, n)), false) = (s.wall, s.sprung) {
            let (v, m) = s.wreck.at_point(p);
            s.closing = s.closing.max(-v.dot(n));
            if v.dot(n) > -0.4 {
                s.sprung = true;
                let j = bounce(s.closing) * s.closing / (1.0 / m + n.dot(s.wreck.swayed(p, n)));
                s.wreck.strike(n * j, p);
            }
        }
        self.vel = s.wreck.cabin();
        let mut d = self.rot * s.last.inverse();
        if d.w < 0.0 {
            d = -d;
        }
        self.ang = d.to_scaled_axis() / SIM_DT;
        s.last = self.rot;
        // nothing folds any more: the crash is over
        let lively = (s.wreck.eaten - s.eaten) / (self.spec.mass_kg * SIM_DT);
        s.eaten = s.wreck.eaten;
        let pressed = s.wreck.pushed.iter().map(|p| p.0).sum::<Vec3>().length() / (self.spec.mass_kg * SIM_DT);
        let (g, o) = (&mut s.given, s.wreck.pushed[Whose::Other as usize]);
        *g = (g.0 + o.0, g.1 + o.1, g.2 + o.2);
        s.wreck.pushed = Default::default();
        // (once it has sprung back, what still grinds inside is no longer worth following)
        s.calm = if (lively < 60.0 || s.sprung) && pressed < 40.0 { s.calm + SIM_DT } else { 0.0 };
        // the hood takes a moment to come back out of the cabin
        if (s.since > 0.05 && s.calm > 0.02 && s.wreck.hood_in_cabin() < 0.01) || s.since > LONGEST {
            self.end_crash();
        }
        for i in 0..4 {
            if let Some(s) = &self.shell {
                self.wheels[i].hub = self.pos + self.rot * s.wheel(i, self.pos, self.rot).0;
            }
        }
    }

    /// Back to a rigid car, bent.
    fn end_crash(&mut self) {
        let Some(s) = &mut self.shell else { return };
        let done = s.wreck.settle(false);
        s.crashing = false;
        s.linked = false;
        s.dangling = s.wreck.unzip();
        s.before = done.speed;
        self.rot = done.turn.normalize();
        self.pos = done.at + self.rot * s.origin;
        self.ang = done.spin;
        self.vel = done.speed + done.spin.cross(self.pos - done.middle);
        self.scatter(done.off);
        self.read_damage();
        if let (Some(b), Some(s)) = (&mut self.bay, &self.shell) {
            b.crashed(&s.wreck, |fault| self.events.push(VehicleEvent::Failed { fault }));
        }
    }

    /// Pieces that fly off become bodies of their own.
    fn scatter(&mut self, off: Vec<Scrap>) {
        let Some(s) = &mut self.shell else { return };
        let pat = s.wreck.pattern.clone();
        for scrap in off {
            let part = PartKind::ALL.into_iter().find(|k| pat.body(names(*k)).is_some_and(|b| scrap.bodies.contains(&b)));
            let half = (0.5 * (scrap.high - scrap.low)).max(Vec3::splat(0.015));
            let mut body = Debris::new(part.unwrap_or(PartKind::Scrap), scrap.at, scrap.turn, scrap.speed, half, 0);
            body.ang = scrap.spin;
            body.mass = scrap.mass.max(0.3);
            body.center = 0.5 * (scrap.high + scrap.low);
            body.stand_on(&scrap.mesh.points);
            if let Some(k) = part {
                s.lost.push((k, scrap.at));
            }
            if s.scraps.len() >= MAX_SCRAPS {
                s.scraps.remove(0);
            }
            s.scraps.push(ShellScrap { body, scrap: Arc::new(scrap) });
        }
    }

    /// Crush zones, latches, panes and wheels, as the parts now have them.
    fn read_damage(&mut self) {
        let Some(s) = &mut self.shell else { return };
        let pat = s.wreck.pattern.clone();
        s.revision = s.revision.wrapping_add(1);
        let (lo, hi) = s.wreck.bounds();
        let lost = std::mem::take(&mut s.lost);
        s.hull = (lo - s.origin, hi - s.origin);
        s.weigh();
        let (lo, hi) = pat.bounds;
        let mid = 0.5 * (lo + hi);
        let y = pat.hubs[0].y + 0.25;
        for z in 0..8 {
            // clockwise from the front left
            let side = [1.0, 0.0, -1.0, -1.0, -1.0, 0.0, 1.0, 1.0][z];
            let end = [1.0, 1.0, 1.0, 0.0, -1.0, -1.0, -1.0, 0.0][z];
            let at = Vec3::new(mid.x + side * (hi.x - mid.x) * 0.8, y, mid.z + end * (hi.z - mid.z) * 0.86);
            let deep = s.wreck.moved(at, 0.6) / if end == 0.0 { 0.30 } else { 0.55 };
            // spring and shake of an unhurt end is no damage
            self.damage.zones[z] = self.damage.zones[z].max(((deep - 0.05) / 0.95).clamp(0.0, 1.0));
        }
        for part in PartKind::ALL {
            let Some(b) = pat.body(names(part)) else { continue };
            let now = match s.wreck.hold(b) {
                Hold::Fast => Attach::Intact,
                // a wheel on a bent arm still turns
                Hold::Hanging if part.is_wheel() => Attach::Intact,
                Hold::Hanging => Attach::Bent,
                Hold::Off => Attach::Detached,
            };
            self.damage.parts[part.index()] = now;
        }
        for pane in Pane::ALL {
            let Some(b) = pat.body(pane_names(pane)) else { continue };
            let g = &mut self.damage.glass[pane as usize];
            if s.wreck.hold(b) == Hold::Off && *g != GlassState::Shattered {
                *g = GlassState::Shattered;
                let k = pat.parts.iter().find(|p| p.body == b).map_or(Vec3::ZERO, |p| pat.skin.points[p.points.start as usize]);
                self.events.push(VehicleEvent::GlassShattered { pane, pos: self.pos + self.rot * (k - s.origin) });
            } else if pane == Pane::Windshield && *g == GlassState::Intact && !s.wreck.cracks().is_empty() {
                *g = GlassState::Cracked;
                self.events.push(VehicleEvent::GlassCracked { pane });
            }
        }
        let rest = super::mesh::wheel_hubs(&self.spec);
        for k in 0..4 {
            let off = s.wreck.wheel(k).0 - pat.hubs[k];
            self.wheels[k].hub_rest = rest[k] + off.clamp_length_max(0.4);
        }
        if self.ride.is_none() {
            self.take_weight();
        }
        let Some(s) = &mut self.shell else { return };
        // folded wings do not hurt an engine; being driven into the cabin does
        let engine = pat.body(&["engine block", "engine", "gearbox"]).map_or(Vec3::new(mid.x, y, pat.hubs[0].z), |b| pat.middle_of(b));
        self.damage.front_peak = self.damage.front_peak.max((s.wreck.moved(engine, 0.35) - 0.05).max(0.0) / 0.95).min(1.0);
        self.damage.engine_smoke = self.damage.front_peak > super::damage::ENGINE_SMOKE_CRUSH;
        self.damage.engine_fire = self.damage.front_peak > super::damage::ENGINE_FIRE_CRUSH;
        self.damage.revision = self.damage.revision.wrapping_add(1);
        for (part, pos) in lost {
            self.events.push(VehicleEvent::PartDetached { part, pos });
        }
        // how hard it was, felt by the engine
        // (where the parts are known one by one, a blow alone lights no fire: petrol or oil does)
        let least = if self.bay.is_some() { self.engine_health.min(1.4 * super::wreck::FIRE) } else { 0.0 };
        self.engine_health = self.engine_health.min((super::wreck::ENGINE_MAX * (1.0 - 0.95 * self.damage.front_peak)).max(least));
    }

    /// Rip one of the latched parts off a car made of parts, outwards along `out`.
    pub(super) fn tear_off(&mut self, part: PartKind, out: Vec3) -> bool {
        let (pos, rot, vel, ang) = (self.pos, self.rot, self.vel, self.ang);
        let Some(s) = &mut self.shell else { return false };
        let Some(b) = s.wreck.pattern.body(names(part)) else { return true };
        if s.wreck.hold(b) == Hold::Off {
            return true;
        }
        s.hold_still();
        s.wreck.tear(b);
        if s.crashing {
            return true; // it goes its own way from here
        }
        let to = pos - rot * s.origin;
        s.wreck.place(to, rot, vel + ang.cross(to - pos), ang);
        let mut done = s.wreck.settle(true);
        for x in &mut done.off {
            x.speed += out * 3.0 + Vec3::Y * 2.5;
        }
        s.dangling = s.wreck.unzip();
        self.scatter(done.off);
        self.read_damage();
        true
    }

    /// Panels on their last bolts swing, drag along the road, and drop off when they are worn.
    pub(super) fn step_dangling(&mut self, world: &dyn WorldQuery, dt: f32) {
        let (pos, rot, vel, ang) = (self.pos, self.rot, self.vel, self.ang);
        let Some(s) = &mut self.shell else { return };
        if s.dangling.is_empty() || s.crashing {
            return;
        }
        let (origin, back) = (s.origin, rot.inverse());
        let jerk = ((vel - s.before) / dt).clamp_length_max(80.0);
        s.before = vel;
        let base = pos - rot * origin;
        let ride = Ride { pull: back * (Vec3::NEG_Y * 9.81 - jerk), speed: back * (vel + ang.cross(base - pos)), spin: back * ang };
        let moves = vel.length_squared() > 0.01 || jerk.length_squared() > 4.0;
        let road = |x: Vec3| {
            let x = base + rot * x;
            let g = world.ground_below(Vec3::new(x.x, x.y + 0.6, x.z));
            (x.y < g).then(|| {
                let n = if (g - world.height(x.x, x.z)).abs() < 0.05 { world.normal(x.x, x.z) } else { Vec3::Y };
                (g - x.y, back * n)
            })
        };
        let mut done = false;
        for d in &mut s.dangling {
            if moves {
                d.wake();
            } else if d.asleep() {
                continue;
            }
            if let Some(x) = d.step(&ride, road, dt)
                && x.sparks
            {
                self.events.push(VehicleEvent::Scrape { pos: base + rot * x.at, intensity: (x.power / 1500.0).clamp(0.0, 0.8) });
            }
            done |= d.done();
        }
        if !done {
            return;
        }
        let worn: Vec<Dangler> = s.dangling.extract_if(.., |d| d.done()).collect();
        let to = pos - rot * s.origin;
        let rest = s.dangling.clone();
        s.hold_still();
        for d in &worn {
            s.wreck.leave(d);
            s.wreck.drop_off(d);
        }
        s.wreck.place(to, rot, vel + ang.cross(to - pos), ang);
        let done = s.wreck.settle(true);
        // the others hang on as they did
        s.dangling = s.wreck.unzip();
        for d in &mut s.dangling {
            if let Some(o) = rest.iter().find(|o| o.bodies[0] == d.bodies[0]) {
                (d.spin, d.tired) = (o.spin, o.tired);
            }
        }
        self.scatter(done.off);
        self.read_damage();
    }

    /// Loose pieces roll and slide on.
    pub(super) fn step_scraps(&mut self, world: &dyn WorldQuery, dt: f32) {
        let Some(s) = &mut self.shell else { return };
        for x in &mut s.scraps {
            x.body.step(world, dt);
        }
    }
}

/// Step a car by what it is owed, with another next to it if they touch.
fn run(s: &mut Shell, with: Option<(&mut Shell, &mut [Pair])>) {
    let tick = s.wreck.tick;
    let Some((o, pairs)) = with else {
        let steps = (s.owed / tick + 1e-3) as usize;
        s.owed -= steps as f32 * tick;
        (0..steps).for_each(|_| s.wreck.step(&s.faces));
        s.wreck.sort_out();
        return;
    };
    // (in a pile-up one of them may have had its steps with a third car)
    let steps = (s.owed.max(o.owed) / tick + 1e-3) as usize;
    let moves = [s.owed >= tick, o.owed >= tick];
    let blow = &mut s.blow;
    step_both(steps, moves, (&mut s.wreck, &s.faces), (&mut o.wreck, &o.faces), |a, b| meet(a, b, pairs, blow));
    for (s, moved) in [(s, moves[0]), (o, moves[1])] {
        if moved {
            s.owed = (s.owed - steps as f32 * tick).max(0.0);
        }
        s.wreck.sort_out();
    }
}

/// Share of the closing speed with which the corner that was hit goes up, at full drama.
const THROW: f32 = 0.8;

/// A node of each car, how near they may come, and the force at which what is between them gives.
#[derive(Clone, Copy, Debug)]
struct Pair {
    a: u32,
    b: u32,
    near: f32,
    most: f32,
    /// How they rub, and how much faster the first one's skin goes than its node: a turning tyre
    /// bites into whatever it meets and climbs it.
    rough: f32,
    runs: Vec3,
}

/// 16-byte contiguous node entry stored in CSR cell order for sequential L1 scans.
#[derive(Clone, Copy, Debug, Default)]
struct PackedNode {
    pos: Vec3,
    idx: u32,
}

/// Reusable flat CSR scratch owned by [`Shell`] to keep car-to-car broadphase allocation-free.
#[derive(Clone, Debug, Default)]
struct PairScratch {
    ours: Vec<u32>,
    theirs: Vec<(u32, IVec3)>,
    counts: Vec<u32>,
    entries: Vec<PackedNode>,
    hash_entries: Vec<(PackedNode, IVec3)>,
    pairs: Vec<Pair>,
}

/// Metal of one car stays this far from metal of the other (m).
const SKIN: f32 = 0.11;
/// Newtons at which a fold between two sheets is flattened, and a casting digs into its opposite.
const FLATTEN: f32 = 6.0e4;
const DIG: f32 = 2.0e5;

/// Keep the nodes of two cars apart. What one gets the other gives, and nothing is ever flung.
fn meet(a: &mut Wreck, b: &mut Wreck, list: &mut [Pair], blow: &mut Blow) {
    let dt = a.tick;
    for m in list {
        let (i, j) = (m.a as usize, m.b as usize);
        let d = b.at[j] - a.at[i];
        if !d.is_finite() {
            continue;
        }
        let l = d.length();
        if l >= m.near || l < 1e-4 {
            continue;
        }
        let n = d / l;
        let (wa, wb) = (a.lightness(i), b.lightness(j));
        // no more than stops them, and no harder than the metal bears; the rest stays squeezed
        let stop = ((a.speed[i] - b.speed[j]).dot(n) * dt).max(0.0);
        let fix = (m.near - l).min(stop).min(m.most * dt * dt * (wa + wb));
        m.near = l + fix;
        let push = n * (fix / (wa + wb));
        // rubbing
        let slip = a.speed[i] - b.speed[j] + m.runs;
        let slip = slip - n * slip.dot(n);
        let rub = (slip / (wa + wb)).clamp_length_max(m.rough * fix / (wa + wb) / dt) * dt;
        a.shove(i, -(push + rub) * wa);
        b.shove(j, (push + rub) * wb);
        let hard = push.length() / dt;
        blow.push -= (push + rub) / dt;
        blow.at += a.at[i] * hard;
        blow.much += hard;
    }
}

/// Which nodes of the two are about to touch, written into reused flat CSR `scratch`.
fn pairs_into(a: &Wreck, b: &Wreck, turning: [&[Vec3; 4]; 2], lets: f32, scratch: &mut PairScratch) {
    /// What two cars can close in one tick at the worst, and then some.
    const MAX_AHEAD: f32 = 0.45;
    const CELL: f32 = SKIN + MAX_AHEAD;
    const INV_CELL: f32 = 1.0 / CELL;
    const TOUCH: f32 = SKIN + 0.05;
    const THRESH_SQ: f32 = TOUCH * TOUCH;
    const MAX_GRID_CELLS: usize = 24 * 24 * 24;
    const HASH_BUCKETS: usize = 2048;
    const HASH_MASK: usize = HASH_BUCKETS - 1;

    scratch.ours.clear();
    scratch.theirs.clear();
    scratch.pairs.clear();

    let mut lb_all = Vec3::MAX;
    let mut hb_all = Vec3::MIN;
    let mut vb_min = Vec3::MAX;
    let mut vb_max = Vec3::MIN;
    let mut has_b = false;
    for (j, &x) in b.at.iter().enumerate() {
        let v = b.speed[j];
        if b.there(j) && x.is_finite() && v.is_finite() {
            lb_all = lb_all.min(x);
            hb_all = hb_all.max(x);
            vb_min = vb_min.min(v);
            vb_max = vb_max.max(v);
            has_b = true;
        }
    }
    if !has_b {
        return;
    }

    let pad = Vec3::splat(CELL);
    let b_lo_pad = lb_all - pad;
    let b_hi_pad = hb_all + pad;
    let mut la = Vec3::MAX;
    let mut ha = Vec3::MIN;
    let mut va_min = Vec3::MAX;
    let mut va_max = Vec3::MIN;
    for (i, &x) in a.at.iter().enumerate() {
        let v = a.speed[i];
        if a.there(i)
            && x.is_finite()
            && v.is_finite()
            && x.cmpge(b_lo_pad).all()
            && x.cmple(b_hi_pad).all()
        {
            scratch.ours.push(i as u32);
            la = la.min(x);
            ha = ha.max(x);
            va_min = va_min.min(v);
            va_max = va_max.max(v);
        }
    }
    if scratch.ours.is_empty() {
        return;
    }

    // Exact triangle-inequality quick-reject radius from this tick's actual max relative speed.
    let rel_max = (va_max - vb_min).abs().max((vb_max - va_min).abs()).length();
    let quick_r = if rel_max.is_finite() {
        TOUCH + rel_max * SIM_DT + 1e-3
    } else {
        TOUCH + MAX_AHEAD
    };
    let quick_sq = quick_r * quick_r;

    let tight_pad = Vec3::splat(quick_r.min(CELL));
    let a_lo_pad = la - tight_pad;
    let a_hi_pad = ha + tight_pad;
    // Align origin to an integer CELL multiple near a non-outlier node so dense grid cell
    // partitions match world-aligned (x / CELL).floor() identically even when extreme +-1e30
    // outliers are present, while staying i32-safe far from world origin.
    let ref_pos = {
        let mid = a.at[scratch.ours[scratch.ours.len() / 2] as usize];
        if mid.abs().cmple(Vec3::splat(1e6)).all() {
            mid
        } else {
            scratch
                .ours
                .iter()
                .map(|&idx| a.at[idx as usize])
                .find(|p| p.abs().cmple(Vec3::splat(1e6)).all())
                .unwrap_or(la)
        }
    };
    let base = (ref_pos * INV_CELL).floor();
    let origin = if base.is_finite() && base.abs().cmple(Vec3::splat(1_000_000.0)).all() {
        base * CELL
    } else {
        ref_pos
    };
    let cell_of = |x: Vec3| -> Option<IVec3> {
        let q = ((x - origin) * INV_CELL).floor();
        if !q.is_finite()
            || q.x < -1_000_000.0
            || q.x > 1_000_000.0
            || q.y < -1_000_000.0
            || q.y > 1_000_000.0
            || q.z < -1_000_000.0
            || q.z > 1_000_000.0
        {
            return None;
        }
        Some(IVec3::new(q.x as i32, q.y as i32, q.z as i32))
    };

    let mut lo_c = IVec3::MAX;
    let mut hi_c = IVec3::MIN;
    for (j, &x) in b.at.iter().enumerate() {
        if b.there(j)
            && x.is_finite()
            && b.speed[j].is_finite()
            && x.cmpge(a_lo_pad).all()
            && x.cmple(a_hi_pad).all()
            && let Some(c) = cell_of(x)
        {
            scratch.theirs.push((j as u32, c));
            lo_c = lo_c.min(c);
            hi_c = hi_c.max(c);
        }
    }
    if scratch.theirs.is_empty() {
        return;
    }

    let mut wa_hubs = [None; 4];
    let mut wb_hubs = [None; 4];
    let emit_pair = |i: usize,
                     a_skin: &mut Option<Option<Vec3>>,
                     node: PackedNode,
                     x: Vec3,
                     d: Vec3,
                     wa_hubs: &mut [Option<Vec3>; 4],
                     wb_hubs: &mut [Option<Vec3>; 4],
                     out: &mut Vec<Pair>| {
        let ju = node.idx as usize;
        let most = if a.solid(i) && b.solid(ju) { DIG } else { FLATTEN };
        let p = *a_skin.get_or_insert_with(|| {
            a.tread(i).map(|k| {
                let hub = *wa_hubs[k].get_or_insert_with(|| a.wheel(k).0);
                turning[0][k].cross(x - hub)
            })
        });
        let q = b.tread(ju).map(|k| {
            let hub = *wb_hubs[k].get_or_insert_with(|| b.wheel(k).0);
            turning[1][k].cross(node.pos - hub)
        });
        let rough = lets * if p.is_some() || q.is_some() { 0.9 } else { 0.35 };
        out.push(Pair {
            a: i as u32,
            b: node.idx,
            near: d.length().min(SKIN),
            most,
            rough,
            runs: p.unwrap_or_default() - q.unwrap_or_default(),
        });
    };

    let grid_dims = (|| -> Option<(i32, i32, i32, usize)> {
        let dx = hi_c.x.checked_sub(lo_c.x)?.checked_add(1)?;
        let dy = hi_c.y.checked_sub(lo_c.y)?.checked_add(1)?;
        let dz = hi_c.z.checked_sub(lo_c.z)?.checked_add(1)?;
        if dx <= 0 || dy <= 0 || dz <= 0 {
            return None;
        }
        let total = (dx as usize).checked_mul(dy as usize)?.checked_mul(dz as usize)?;
        (total <= MAX_GRID_CELLS).then_some((dx, dy, dz, total))
    })();

    let b_lo_tight = lb_all - tight_pad;
    let b_hi_tight = hb_all + tight_pad;
    let b_speed = b.speed.as_slice();

    if let Some((dx, dy, _dz, total)) = grid_dims {
        scratch.counts.clear();
        scratch.counts.resize(total + 1, 0);
        let dxy = dx * dy;
        for &(_, c) in &scratch.theirs {
            let idx = ((c.x - lo_c.x) + dx * (c.y - lo_c.y) + dxy * (c.z - lo_c.z)) as usize;
            scratch.counts[idx + 1] += 1;
        }
        for idx in 1..=total {
            scratch.counts[idx] += scratch.counts[idx - 1];
        }
        scratch.entries.resize(scratch.theirs.len(), PackedNode::default());
        for &(j, c) in &scratch.theirs {
            let idx = ((c.x - lo_c.x) + dx * (c.y - lo_c.y) + dxy * (c.z - lo_c.z)) as usize;
            let dst = scratch.counts[idx] as usize;
            scratch.entries[dst] = PackedNode { pos: b.at[j as usize], idx: j };
            scratch.counts[idx] += 1;
        }
        scratch.counts.copy_within(0..total, 1);
        scratch.counts[0] = 0;

        for &i_u32 in &scratch.ours {
            let i = i_u32 as usize;
            let x = a.at[i];
            if !x.cmpge(b_lo_tight).all() || !x.cmple(b_hi_tight).all() {
                continue;
            }
            let Some(k) = cell_of(x) else { continue };
            let x0 = (k.x - 1).max(lo_c.x);
            let x1 = (k.x + 1).min(hi_c.x);
            let y0 = (k.y - 1).max(lo_c.y);
            let y1 = (k.y + 1).min(hi_c.y);
            let z0 = (k.z - 1).max(lo_c.z);
            let z1 = (k.z + 1).min(hi_c.z);
            if x0 > x1 || y0 > y1 || z0 > z1 {
                continue;
            }
            let v = a.speed[i];
            let mut a_skin = None;
            for kz in z0..=z1 {
                let z_off = dxy * (kz - lo_c.z);
                for ky in y0..=y1 {
                    let yz_off = z_off + dx * (ky - lo_c.y);
                    let row_start = (yz_off + (x0 - lo_c.x)) as usize;
                    let row_end = (yz_off + (x1 - lo_c.x)) as usize;
                    // Adjacent x-cells are contiguous in the CSR array, so scan the entire x-strip at once!
                    let start = scratch.counts[row_start] as usize;
                    let end = scratch.counts[row_end + 1] as usize;
                    for &node in &scratch.entries[start..end] {
                        let d = node.pos - x;
                        if d.length_squared() >= quick_sq {
                            continue;
                        }
                        let u = v - b_speed[node.idx as usize];
                        let t = (d.dot(u) / u.length_squared().max(1e-6)).clamp(0.0, SIM_DT);
                        if (d - u * t).length_squared() < THRESH_SQ {
                            emit_pair(i, &mut a_skin, node, x, d, &mut wa_hubs, &mut wb_hubs, &mut scratch.pairs);
                        }
                    }
                }
            }
        }
        return;
    }

    // Oversized span fallback (e.g. a 200 m detached outlier): fixed-bucket flat CSR spatial hash.
    let bucket_of = |c: IVec3| -> usize {
        ((c.x as u32).wrapping_mul(73_856_093)
            ^ (c.y as u32).wrapping_mul(19_349_663)
            ^ (c.z as u32).wrapping_mul(83_492_791)) as usize
            & HASH_MASK
    };
    scratch.counts.clear();
    scratch.counts.resize(HASH_BUCKETS + 1, 0);
    for &(_, c) in &scratch.theirs {
        scratch.counts[bucket_of(c) + 1] += 1;
    }
    for idx in 1..=HASH_BUCKETS {
        scratch.counts[idx] += scratch.counts[idx - 1];
    }
    scratch.hash_entries.resize(scratch.theirs.len(), (PackedNode::default(), IVec3::ZERO));
    for &(j, c) in &scratch.theirs {
        let b_idx = bucket_of(c);
        let dst = scratch.counts[b_idx] as usize;
        scratch.hash_entries[dst] = (PackedNode { pos: b.at[j as usize], idx: j }, c);
        scratch.counts[b_idx] += 1;
    }
    scratch.counts.copy_within(0..HASH_BUCKETS, 1);
    scratch.counts[0] = 0;

    for &i_u32 in &scratch.ours {
        let i = i_u32 as usize;
        let x = a.at[i];
        if !x.cmpge(b_lo_tight).all() || !x.cmple(b_hi_tight).all() {
            continue;
        }
        let Some(k) = cell_of(x) else { continue };
        let v = a.speed[i];
        let mut a_skin = None;
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let nc = k + IVec3::new(dx, dy, dz);
                    let b_idx = bucket_of(nc);
                    let start = scratch.counts[b_idx] as usize;
                    let end = scratch.counts[b_idx + 1] as usize;
                    for &(node, jc) in &scratch.hash_entries[start..end] {
                        if jc == nc {
                            let d = node.pos - x;
                            if d.length_squared() >= quick_sq {
                                continue;
                            }
                            let u = v - b_speed[node.idx as usize];
                            let t = (d.dot(u) / u.length_squared().max(1e-6)).clamp(0.0, SIM_DT);
                            if (d - u * t).length_squared() < THRESH_SQ {
                                emit_pair(i, &mut a_skin, node, x, d, &mut wa_hubs, &mut wb_hubs, &mut scratch.pairs);
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
fn pairs(a: &Wreck, b: &Wreck, turning: [&[Vec3; 4]; 2], lets: f32) -> Vec<Pair> {
    let mut scratch = PairScratch::default();
    pairs_into(a, b, turning, lets, &mut scratch);
    scratch.pairs
}

/// What two cars have given each other in this tick, or a wall has given one.
#[derive(Clone, Copy, Debug, Default)]
struct Blow {
    push: Vec3,
    at: Vec3,
    much: f32,
}

/// Share of the closing speed bent metal gives back: a parked car knocked at walking pace bounces
/// well, one driven into a wall at 56 km/h leaves it at some seven.
fn bounce(closing: f32) -> f32 {
    0.08 + 0.42 * (-closing / 6.5).exp()
}

/// Contact between two cars of which at least one is made of parts. False when it is no crash and
/// the rigid contact should deal with it.
pub(super) fn collide(a: &mut Vehicle, b: &mut Vehicle) -> bool {
    if !a.crashing() && !b.crashing() {
        return false;
    }
    let drama = a.drama.max(b.drama);
    // spin of each wheel, as the ground had it
    let turning = [&*a, &*b].map(|c| c.wheels.each_ref().map(|w| if w.attached { c.rot * Vec3::X * w.omega } else { Vec3::ZERO }));
    match (&mut a.shell, &mut b.shell) {
        (Some(s), Some(o)) if s.crashing && o.crashing => {
            // both step together, as finely as the one that is looked at
            let tick = s.wreck.tick.min(o.wreck.tick);
            (s.wreck.tick, o.wreck.tick) = (tick, tick);
            if s.owed.max(o.owed) >= tick {
                // once one is on its way up, torn metal lets it go
                let lets = if s.sprung { 1.0 - 0.9 * drama.min(1.0) } else { 1.0 };
                let mut scratch = std::mem::take(&mut s.scratch);
                pairs_into(&s.wreck, &o.wreck, [&turning[0], &turning[1]], lets, &mut scratch);
                run(s, Some((o, &mut scratch.pairs)));
                s.scratch = scratch;
                spring_back(s, o, drama);
            }
            (s.linked, o.linked) = (true, true);
            true
        }
        _ => {
            if b.crashing() {
                against(b, a);
            } else {
                against(a, b);
            }
            true
        }
    }
}

/// Two cars have stopped closing: what bent without staying bent pushes them apart.
fn spring_back(s: &mut Shell, o: &mut Shell, drama: f32) {
    let now = std::mem::take(&mut s.blow);
    if now.much <= 0.0 {
        return;
    }
    s.total += now.push;
    // it is not over while they still shove each other about, a third car behind them perhaps
    if now.much > 0.5 * s.pattern().mass.min(o.pattern().mass) {
        (s.calm, o.calm) = (0.0, 0.0);
    }
    // (they push each other along; the odd edge that rides up is in the metal already)
    let (n, p) = (s.total.with_y(0.0).normalize_or_zero(), now.at / now.much);
    if s.sprung || n == Vec3::ZERO {
        return;
    }
    let ((va, ma), (vb, mb)) = (s.wreck.at_point(p), o.wreck.at_point(p));
    let opening = (va - vb).dot(n);
    s.closing = s.closing.max(-opening);
    if opening < -0.4 {
        return;
    }
    (s.sprung, o.sprung) = (true, true);
    let lever = |w: &Wreck, m: f32| 1.0 / m + n.dot(w.swayed(p, n));
    let j = n * (bounce(0.5 * s.closing) * s.closing / (lever(&s.wreck, ma) + lever(&o.wreck, mb)));
    s.wreck.strike(j, p);
    o.wreck.strike(-j, p);
    // Where two cars lock together one rides up on the other: whichever is easier to lift there,
    // from the corner that was hit, so it goes up and round at once. What would press the other
    // down goes through its wheels into the road.
    // A glancing hit closes slowly but may still take much of a car's speed.
    let hard = s.closing.max(s.total.length() / ma.min(mb));
    let up = drama * THROW * crate::math::smoothstep(4.0, 14.0, hard) * hard.min(25.0);
    let ease = |w: &Wreck, m: f32| 1.0 / m + w.swayed(p, Vec3::Y).y;
    let (es, eo) = (ease(&s.wreck, ma), ease(&o.wreck, mb));
    let lift = Vec3::Y * (up / es.max(eo));
    if es > eo { s } else { o }.wreck.strike(lift, p);
}

/// A crashing car against one that stays rigid.
fn against(a: &mut Vehicle, b: &mut Vehicle) {
    let (lo, hi) = b.hull_box();
    let (hy, cab) = (b.spec.half_extents[1], b.spec.cabin_height_m);
    let back = b.rot.inverse();
    let Some(s) = &mut a.shell else { return };
    // (these are used in the next tick, when the other one has moved on; a third car it folds
    // together with still steps it)
    for (i, x) in s.wreck.at.iter().enumerate().filter(|(i, _)| s.wreck.there(*i)) {
        let q = back * (*x + s.wreck.speed[i] * SIM_DT - (b.pos + b.vel * SIM_DT));
        if q.x < lo.x || q.x > hi.x || q.z < lo.z || q.z > hi.z || q.y < -hy || q.y > hy + cab {
            continue;
        }
        let out = [(hi.x - q.x, Vec3::X, hi.x), (q.x - lo.x, Vec3::NEG_X, lo.x), (hi.z - q.z, Vec3::Z, hi.z), (q.z - lo.z, Vec3::NEG_Z, lo.z)];
        let (_, n, at) = out.into_iter().min_by(|x, y| x.0.total_cmp(&y.0)).unwrap_or(out[0]);
        let on = b.pos + b.rot * (n.abs() * at + q * (Vec3::ONE - n.abs()));
        s.later.push((i as u32, Face { whose: Whose::Other, at: on, normal: b.rot * n, velocity: b.vel + b.ang.cross(on - b.pos), friction: 0.35 }));
    }
    let (push, at, much) = std::mem::take(&mut s.given);
    if much > 1.0 {
        let at = at / much;
        let r = at - b.pos;
        b.knock(at, -push);
        let n = -push.normalize_or(Vec3::Y);
        // hard enough, and it folds as well from the next tick on
        let closing = -(b.vel + b.ang.cross(r) - a.vel - a.ang.cross(at - a.pos)).dot(n);
        if b.shell.is_some() && closing > CRASH_SPEED {
            // a new blow: it will be thrown back from this one too
            (s.total, s.closing, s.sprung, s.since, s.calm) = (Vec3::ZERO, 0.0, false, 0.0, 0.0);
            let ground = b.wheels.iter().filter(|w| w.contact).map(|w| w.contact_point.y).fold(f32::MIN, f32::max);
            b.begin_crash(at, n, closing, ground);
            return;
        }
        let (local, local_in) = (back * r, back * n);
        b.structural_hit(at, n, local, local_in, push.length());
    }
}

#[cfg(test)]
#[path = "shell_tests.rs"]
mod tests;
