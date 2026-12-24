//! Crash cars made of real parts and print what happened, one line for each crash.
//!
//! `cargo run -p foreplay-gameplay --example crash_bench -- [wall|offset|headon|side|rear|curb|flat|worn|roll|all] [car,car]`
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

fn wheels(c: &Vehicle) -> String {
    (0..4)
        .map(|i| {
            let (k, t) = (&c.corners[i], &c.tyres[i]);
            let tyre = match (c.wheels[i].attached, k.bare(), t.burst) {
                (false, ..) => "gone".into(),
                (_, true, _) => "on the rim".into(),
                (.., true) => format!("burst {:.0}%", k.carcass * 100.0),
                _ => format!("{:.1} bar", t.pressure_bar()),
            };
            format!("[{tyre}, rim {:.0}+{:.0} mm, toe {:.1} camber {:.1}, damper {:.0}%, sag {:.0} mm{}]", k.bent_m * 1e3, k.ground_m * 1e3, k.toe.to_degrees(), k.camber.to_degrees(), k.damper * 100.0, k.sag_m * 1e3, if k.spring_broken { ", spring broken" } else { "" })
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Four seconds after the blow: does it roll, how high does it go, how does it end up?
fn tumble(w: &TestWorld, mut a: Vehicle, mut b: Option<Vehicle>, what: &str) {
    #[derive(Default)]
    struct Seen {
        tilt: f32,
        rolled: f32,
        high: f32,
        air: f32,
        yaw: f32,
        from: f32,
    }
    let mut seen = [Seen { from: a.center_of_gravity().y, ..Seen::default() }, Seen { from: b.as_ref().map_or(0.0, |b| b.center_of_gravity().y), ..Seen::default() }];
    let show = std::env::var("SHOW").is_ok();
    for n in 0..480 {
        a.step_120hz(&VehicleInput::default(), w);
        if let Some(b) = &mut b {
            b.step_120hz(&VehicleInput::default(), w);
            collide_cars(&mut a, b);
        }
        for (s, c) in seen.iter_mut().zip([Some(&a), b.as_ref()].into_iter().flatten()) {
            s.tilt = s.tilt.max((c.rot * Vec3::Y).y.clamp(-1.0, 1.0).acos().to_degrees());
            s.rolled += c.ang.dot(c.forward()) * SIM_DT;
            s.high = s.high.max(c.center_of_gravity().y - s.from);
            s.yaw += c.ang.y * SIM_DT;
            s.air += if c.wheels.iter().any(|w| w.contact) { 0.0 } else { SIM_DT };
            if show && n % 4 == 0 && n < 200 {
                println!("  {:<8} t {:.2} crash {} up {:.2} roll {:6.1} spin {:5.1} {:5.1} {:5.1} v {:5.1} {:5.1} {:5.1} touch {}", c.shell().unwrap().pattern().name, n as f32 * SIM_DT, c.shell().unwrap().crashing(), (c.rot * Vec3::Y).y, s.rolled.to_degrees(), c.ang.x, c.ang.y, c.ang.z, c.vel.x, c.vel.y, c.vel.z, c.wheels.iter().filter(|w| w.contact).count());
            }
        }
    }
    for (s, c) in seen.iter().zip([Some(&a), b.as_ref()].into_iter().flatten()) {
        println!("{what:<18} {:<8} tilt {:4.0}°, rolled {:5.2} turns, spun {:5.2} turns, up {:.2} m, no wheel down {:.1} s, ends {} at {:.0} km/h", c.shell().map_or("", |s| s.pattern().name), s.tilt, s.rolled / (2.0 * PI), s.yaw / (2.0 * PI), s.high, s.air, if (c.rot * Vec3::Y).y > 0.7 { "on its wheels" } else if (c.rot * Vec3::Y).y < -0.7 { "on its roof" } else { "on its side" }, c.vel.length() * 3.6);
    }
}

/// A front tyre is shot out and the driver keeps going at 70 km/h.
fn flat_tyre(p: &Arc<Pattern>, w: &TestWorld) {
    let mut c = car(p, Vec3::ZERO, 0.0, 70.0, w);
    c.tyres[0].burst = true;
    let (mut far, mut last) = (0.0, String::new());
    for n in 0..120 * 400 {
        let gas = (0.5 * (70.0 / 3.6 - c.vel.length())).clamp(0.0, 1.0);
        let steer = (0.05 * c.pos.x + 2.0 * c.forward().x).clamp(-1.0, 1.0);
        c.step_120hz(&VehicleInput { throttle: gas, steer, ..Default::default() }, w);
        far += c.vel.length() * SIM_DT;
        let k = &c.corners[0];
        let now = if !c.wheels[0].attached { "wheel gone" } else if k.bare() { "on the rim" } else { "flat" }.to_owned();
        if now != last {
            println!("flat front left    {:<12} {far:6.0} m, {:4.0} s: {now}, {:3.0} km/h, {:.1} m off the line, hub {:.2} m up", c.shell().map_or("", |s| s.pattern().name), n as f32 * SIM_DT, c.vel.length() * 3.6, c.pos.x, c.wheels[0].hub.y);
            last = now;
        }
        if !c.wheels[0].attached && c.vel.length() < 1.0 {
            break;
        }
    }
    println!("    ends after {far:.0} m at {:.0} km/h: {}", c.vel.length() * 3.6, wheels(&c));
}

/// A road full of holes and humps at 80 km/h, and what it does to the springs.
fn bumps(p: &Arc<Pattern>) {
    let mut w = TestWorld::flat();
    for k in 0..400 {
        let z = 10.0 + 12.0 * k as f32;
        let left = if k % 2 == 0 { -8.0 } else { 0.0 };
        w.boxes.push(SolidBox { min: Vec3::new(left, -1.0, z), max: Vec3::new(left + 8.0, 0.06, z + 0.5) });
    }
    let mut c = car(p, Vec3::ZERO, 0.0, 80.0, &w);
    for n in 1..=120 * 200 {
        let gas = (0.5 * (80.0 / 3.6 - c.vel.length())).clamp(0.0, 1.0);
        let steer = (0.05 * c.pos.x + 2.0 * c.forward().x).clamp(-1.0, 1.0);
        c.step_120hz(&VehicleInput { throttle: gas, steer, ..Default::default() }, &w);
        if n % (120 * 50) == 0 {
            println!("bad road           {:<12} {:5.0} m, {:3.0} km/h, {:.1} m off the line: {}", p.name, c.pos.z, c.vel.length() * 3.6, c.pos.x, wheels(&c));
        }
    }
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
            if let VehicleEvent::Failed { fault } = e {
                print!("[{}] ", fault.says());
            }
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
        if what.starts_with("curb") {
            println!("    {:.2} m off the line, heading {:.1}°: {}", c.pos.x, c.forward().x.atan2(c.forward().z).to_degrees(), wheels(c));
        }
    }
}

/// Cars running into a stopped queue on the motorway: what a 60 Hz frame costs, and what is left.
fn pile(w: &TestWorld, list: &[Arc<Pattern>], many: usize) {
    let mut cars: Vec<Vehicle> = (0..many)
        .map(|i| {
            let (z, kmh) = if i < 2 { (i as f32 * -7.0, 0.0) } else { (-7.0 - (i - 1) as f32 * 14.0, 100.0) };
            car(&list[i % list.len()], Vec3::new(0.7 * [0.0, 1.0, -1.0][i % 3], 0.0, z), 0.0, kmh, w)
        })
        .collect();
    let (mut worst, mut busy, mut all, mut most) = (0.0f64, 0, 0.0f64, 0);
    for _ in 0..300 {
        let t = std::time::Instant::now();
        for _ in 0..2 {
            for c in &mut cars {
                c.step_120hz(&VehicleInput::default(), w);
            }
            for i in 0..many {
                for j in i + 1..many {
                    let (a, b) = cars.split_at_mut(j);
                    collide_cars(&mut a[i], &mut b[0]);
                }
            }
        }
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let folding = cars.iter().filter(|c| c.crashing()).count();
        most = most.max(folding);
        if folding > 0 {
            (busy, all) = (busy + 1, all + ms);
        }
        worst = worst.max(ms);
    }
    let over = cars.iter().filter(|c| c.up().y < 0.5).count();
    println!("pile of {many}: a frame costs {:.1} ms while metal folds, {worst:.1} at worst; {busy} such frames, {most} cars folding at once, {over} not on their wheels", all / f64::from(busy.max(1)));
}

fn car(p: &Arc<Pattern>, at: Vec3, yaw: f32, kmh: f32, w: &TestWorld) -> Vehicle {
    let mut c = Vehicle::from_parts(p.clone(), at, yaw, w);
    c.occupied = true;
    c.far = std::env::var_os("FAR").is_some();
    if let Some(d) = std::env::var("DRAMA").ok().and_then(|d| d.parse().ok()) {
        c.drama = d;
    }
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
    if std::env::var_os("DANGLE").is_some() {
        for c in [Some(&a), b.as_ref()].into_iter().flatten() {
            let s = c.shell().expect("parts");
            for d in s.dangling() {
                let n = &s.pattern().parts[d.parts[0] as usize].name;
                println!("    {n} hangs: {:.1} kg on {} joints{}, turned {:.0}°, worn {:.0} %", d.mass, d.joints, if d.hinge.is_some() { " in a row" } else { "" }, 2.0 * d.turn.w.abs().min(1.0).acos().to_degrees(), d.tired * 100.0);
            }
        }
    }
}

/// How the cabins slow down: every hundredth of a second round the blow.
fn jerk(w: &TestWorld, mut a: Vehicle, mut b: Option<Vehicle>, what: &str) {
    println!("{what}: ms | km/h ahead, and lost since the last line (g) | nose down °, turn rate rad/s | up m");
    let from = [Some(&a), b.as_ref()].map(|c| c.map_or((0.0, Vec3::ZERO), |c| (c.pos.y, c.forward())));
    let mut last = [Some(&a), b.as_ref()].map(|c| c.map_or(Vec3::ZERO, |c| c.vel));
    let mut hit = 0;
    for n in 0..240 {
        a.step_120hz(&VehicleInput::default(), w);
        if let Some(b) = &mut b {
            b.step_120hz(&VehicleInput::default(), w);
            collide_cars(&mut a, b);
        }
        if hit == 0 && a.crashing() {
            hit = n;
        }
        if hit > 0 && (n - hit) % 2 == 0 && n < hit + 40 {
            let line = [Some(&a), b.as_ref()].into_iter().flatten().enumerate().map(|(i, c)| {
                let g = (c.vel - last[i]).length() / (2.0 * SIM_DT * 9.81);
                last[i] = c.vel;
                format!("{:6.1} {g:5.1} g | {:5.1}° {:5.1} | {:5.2}", c.vel.dot(from[i].1) * 3.6, -c.forward().y.asin().to_degrees(), c.ang.length(), c.pos.y - from[i].0)
            });
            println!("  {:4.0} | {}", (n - hit) as f32 * SIM_DT * 1000.0, line.collect::<Vec<_>>().join("  ||  "));
        }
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
    let mut corner = TestWorld::flat();
    corner.boxes.push(solid(0.0, 8.0, 0.15, 60.0));
    for p in &list {
        let long = p.bounds.1.z - p.bounds.0.z;
        for kmh in [18.0, 35.0, 56.0, 100.0] {
            if on("wall") {
                follow(&wall, car(p, Vec3::ZERO, 0.0, kmh, &flat), None, "wall");
            }
            if on("offset") {
                follow(&half, car(p, Vec3::ZERO, 0.0, kmh, &flat), None, "half a wall");
            }
        }
        if on("flat") {
            flat_tyre(p, &flat);
        }
        if on("worn") {
            bumps(p);
        }
        if on("curb") {
            for kmh in [30.0, 60.0, 100.0] {
                follow(&curb, car(p, Vec3::ZERO, 0.0, kmh, &flat), None, "curb");
                follow(&corner, car(p, Vec3::ZERO, 0.0, kmh, &flat), None, "curb, left wheels");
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
        if on("roll") {
            let half = 0.5 * long;
            // sideways into a kerb; into its flank; a rear corner clipped on the motorway
            for kmh in [20.0, 30.0, 50.0] {
                let mut c = car(p, Vec3::ZERO, 0.5 * PI, 0.0, &flat);
                c.vel = Vec3::Z * kmh / 3.6;
                tumble(&curb, c, None, &format!("trips at {kmh} km/h"));
            }
            for kmh in [70.0, 100.0] {
                tumble(&flat, car(p, Vec3::ZERO, 0.0, kmh, &flat), Some(car(o, Vec3::new(-0.8, 0.0, half + 1.6), 0.5 * PI, 40.0, &flat)), &format!("flank at {kmh}"));
            }
            for (side, turn) in [(1.1, 0.0), (1.4, -0.12), (0.9, 0.15)] {
                tumble(&flat, car(p, Vec3::ZERO, turn, 130.0, &flat), Some(car(o, Vec3::new(side, 0.0, long + 0.3), 0.0, 70.0, &flat)), &format!("clips {side} {turn}"));
            }
            tumble(&flat, car(p, Vec3::ZERO, 0.0, 80.0, &flat), Some(car(o, Vec3::new(1.2, 0.0, long + 0.3), PI, 80.0, &flat)), "head-on, corners");
        }
        if what == "jerk" {
            jerk(&wall, car(p, Vec3::ZERO, 0.0, 64.0, &flat), None, "wall at 40 mph");
            jerk(&flat, car(p, Vec3::ZERO, 0.0, 100.0, &flat), Some(car(o, Vec3::new(-0.8, 0.0, 0.5 * long + 1.6), 0.5 * PI, 40.0, &flat)), "flank at 100, as in the film");
            jerk(&flat, car(p, Vec3::ZERO, 0.0, 64.0, &flat), Some(car(o, Vec3::new(0.3, 0.0, apart), PI, 64.0, &flat)), "head-on, 40 mph each");
        }
        if on("rear") {
            follow(&flat, car(p, Vec3::ZERO, 0.0, 80.0, &flat), Some(car(o, Vec3::new(0.3, 0.0, apart), 0.0, 10.0, &flat)), "into its tail");
        }
    }
    if on("pile") {
        for many in [3, 6, 12] {
            pile(&flat, &list, many);
        }
    }
}
