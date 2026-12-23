//! Crash cars made of real parts and print what happened, one line for each crash.
//!
//! `cargo run -p foreplay-gameplay --example crash_bench -- [wall|offset|headon|side|rear|curb|all] [car,car]`
//!
//! Worked-out cars are kept in the target folder, so only the first run is slow.

use bevy_math::Vec3;
use foreplay_crumple::CARS;
use foreplay_crumple::live::{Pattern, key};
use foreplay_gameplay::testworld::{SolidBox, TestWorld};
use foreplay_gameplay::vehicle::{Attach, collide_cars};
use foreplay_gameplay::{SIM_DT, Vehicle, VehicleEvent, VehicleInput};
use std::f32::consts::PI;
use std::sync::Arc;

fn pattern(name: &str) -> Arc<Pattern> {
    let car = CARS.iter().find(|c| c.name == name).unwrap_or_else(|| panic!("no car {name}"));
    let dir = std::path::Path::new("target/crash-bench");
    // KEEP=1 while only the solver changes, not the cars
    let file = dir.join(if std::env::var_os("KEEP").is_some() { format!("{name}-keep") } else { format!("{name}-{:x}", key()) });
    if let Some(p) = std::fs::read(&file).ok().and_then(|b| Pattern::from_bytes(&b)) {
        return Arc::new(p);
    }
    let p = Pattern::new(car);
    let _ = std::fs::create_dir_all(dir).and_then(|()| std::fs::write(&file, p.to_bytes()));
    Arc::new(p)
}

/// What one car went through.
struct Log {
    long: f32,
    /// Speed before, and the hardest braking over 10 ms and over 60 ms, in g.
    from: f32,
    speeds: Vec<Vec3>,
    /// Highest a wheel has been off the ground, and the lowest wheel at the same time.
    lift: f32,
    clear: f32,
    pitch: f32,
    roll: f32,
    yaw: f32,
    metal: f32,
    burst: usize,
    sparks: usize,
}

impl Log {
    fn new(c: &Vehicle) -> Self {
        let (lo, hi) = c.shell().map_or((Vec3::ZERO, Vec3::ZERO), |s| s.hull());
        Self { long: hi.z - lo.z, from: c.vel.length(), speeds: vec![c.vel], lift: 0.0, clear: 0.0, pitch: 0.0, roll: 0.0, yaw: 0.0, metal: 0.0, burst: 0, sparks: 0 }
    }
    fn see(&mut self, c: &Vehicle) {
        self.speeds.push(c.vel);
        let h = c.wheels.iter().filter(|w| w.attached).map(|w| w.hub.y - c.spec.wheel_radius_m);
        let (l, h) = h.fold((f32::MAX, f32::MIN), |(l, m), y| (l.min(y), m.max(y)));
        self.lift = self.lift.max(h);
        self.clear = self.clear.max(l);
        let nose = c.forward().y.asin();
        if nose.abs() > self.pitch.abs() {
            self.pitch = nose;
        }
        let lean = (c.rot * Vec3::X).y.asin();
        if lean.abs() > self.roll.abs() {
            self.roll = lean;
        }
        if c.ang.y.abs() > self.yaw.abs() {
            self.yaw = c.ang.y;
        }
        self.metal += f32::from(u8::from(c.shell().is_some_and(|s| s.crashing()))) * SIM_DT;
        for e in c.events() {
            match e {
                VehicleEvent::TyreBurst { .. } => self.burst += 1,
                VehicleEvent::Scrape { .. } => self.sparks += 1,
                _ => {}
            }
        }
    }
    fn hardest(&self, over: usize) -> f32 {
        self.speeds.windows(over + 1).map(|w| w[0].distance(w[over])).fold(0.0, f32::max) / (over as f32 * SIM_DT * 9.81)
    }
    fn say(&self, what: &str, c: &Vehicle) {
        let s = c.shell().expect("made of parts");
        let (lo, hi) = s.hull();
        let lost = c.damage.parts.iter().filter(|p| **p == Attach::Detached).count();
        println!(
            "{what:<18} {:<12} {:5.0} kg {:5.1} km/h | shorter {:.2} m, {:4.0} g (10 ms) {:4.0} g (60 ms), metal {:3.0} ms, {:4.0} kJ | wheel up {:.2} m, all up {:.2} m, pitch {:5.1}° lean {:5.1}° yaw {:4.1} rad/s | leaves at {:4.1} km/h | {lost} parts off, {} pieces, engine {:4.0}, tyres burst {}, sparks {}",
            s.pattern().name, c.spec.mass_kg, self.from * 3.6, self.long - (hi.z - lo.z), self.hardest(1), self.hardest(7), self.metal * 1e3, s.wreck().eaten / 1e3,
            self.lift, self.clear, self.pitch.to_degrees(), self.roll.to_degrees(), self.yaw, c.vel.length() * 3.6, s.scraps.len(), c.engine_health, self.burst, self.sparks
        );
    }
}

fn car(p: &Arc<Pattern>, at: Vec3, yaw: f32, kmh: f32, w: &TestWorld) -> Vehicle {
    let mut c = Vehicle::from_parts(p.clone(), at, yaw, w);
    c.occupied = true;
    for _ in 0..60 {
        c.step_120hz(&VehicleInput::default(), w);
    }
    c.pos.x = at.x;
    c.pos.z = at.z;
    c.vel = c.forward() * kmh / 3.6;
    c.gear = 4;
    let spin = kmh / 3.6 / c.spec.wheel_radius_m;
    c.wheels.iter_mut().for_each(|x| x.omega = spin);
    c
}

fn follow(w: &TestWorld, mut a: Vehicle, mut b: Option<Vehicle>, what: &str) {
    let (mut la, mut lb) = (Log::new(&a), b.as_ref().map(Log::new));
    for _ in 0..240 {
        a.step_120hz(&VehicleInput::default(), w);
        if let Some(b) = &mut b {
            b.step_120hz(&VehicleInput::default(), w);
            collide_cars(&mut a, b);
        }
        la.see(&a);
        if let (Some(b), Some(l)) = (&b, &mut lb) {
            l.see(b);
        }
    }
    la.say(what, &a);
    if let (Some(b), Some(l)) = (&b, &lb) {
        l.say(what, b);
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let what = args.next().unwrap_or_else(|| "all".into());
    let cars = args.next().unwrap_or_else(|| "poplin,denim,paisley,muslin,lame,burlap".into());
    let on = |n: &str| what == n || what == "all";
    let list: Vec<_> = std::thread::scope(|s| cars.split(',').map(|n| s.spawn(|| pattern(n))).collect::<Vec<_>>().into_iter().map(|h| h.join().expect("built")).collect());
    let (flat, mut wall, mut half, mut curb) = (TestWorld::flat(), TestWorld::flat(), TestWorld::flat(), TestWorld::flat());
    let solid = |x0: f32, x1: f32, h: f32, d: f32| SolidBox { min: Vec3::new(x0, -1.0, 5.0), max: Vec3::new(x1, h, 5.0 + d) };
    wall.boxes.push(solid(-8.0, 8.0, 4.0, 4.0));
    half.boxes.push(solid(0.15, 8.0, 4.0, 4.0));
    curb.boxes.push(solid(-8.0, 8.0, 0.15, 60.0));
    for p in &list {
        let long = p.bounds.1.z - p.bounds.0.z;
        for kmh in [35.0, 56.0, 100.0] {
            if on("wall") {
                follow(&wall, car(p, Vec3::ZERO, 0.0, kmh, &flat), None, "wall");
            }
            if on("offset") {
                follow(&half, car(p, Vec3::ZERO, 0.0, kmh, &flat), None, "half a wall");
            }
        }
        if on("curb") {
            for kmh in [30.0, 60.0, 100.0] {
                follow(&curb, car(p, Vec3::new(0.0, 0.0, 0.0), 0.0, kmh, &flat), None, "curb");
            }
        }
        let o = &list[0];
        let apart = 0.5 * (long + o.bounds.1.z - o.bounds.0.z) + 0.6;
        if on("headon") {
            for (off, kmh, name) in [(0.0, 65.0, "head-on"), (0.7, 65.0, "head-on, offset"), (0.3, 110.0, "head-on, fast")] {
                follow(&flat, car(p, Vec3::ZERO, 0.0, kmh, &flat), Some(car(o, Vec3::new(off, 0.0, apart), PI, kmh, &flat)), name);
            }
        }
        if on("side") {
            follow(&flat, car(p, Vec3::ZERO, 0.0, 65.0, &flat), Some(car(o, Vec3::new(1.2, 0.0, 0.5 * long + 1.6), 0.5 * PI, 40.0, &flat)), "into its side");
        }
        if on("rear") {
            follow(&flat, car(p, Vec3::ZERO, 0.0, 80.0, &flat), Some(car(o, Vec3::new(0.3, 0.0, apart), 0.0, 10.0, &flat)), "into its tail");
        }
    }
}
