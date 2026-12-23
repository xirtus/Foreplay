//! Measures the tyres on a flat road: `cargo run -p foreplay-gameplay --example tyre_bench`.
use foreplay_gameplay::testworld::TestWorld;
use foreplay_gameplay::vehicle::{Vehicle, VehicleArchetype, VehicleEvent, VehicleInput};
use bevy_math::Vec3;
use std::env;

fn car(a: VehicleArchetype, w: &TestWorld) -> Vehicle {
    let mut c = Vehicle::new(a, Vec3::ZERO, 0.0, w);
    c.occupied = true;
    for _ in 0..60 {
        c.step_120hz(&VehicleInput::default(), w);
    }
    c
}

fn row(name: &str, t: f32, c: &Vehicle) {
    let y = &c.tyres[2];
    let slip = c.forward().angle_between(c.vel.normalize_or(c.forward())).to_degrees();
    println!(
        "{name},{t:.2},{:.1},{:.1},{:.0},{:.0},{:.0},{:.2},{:.2},{:.1},{:.2},{:.2},{:.2},{}",
        c.vel.length() * 3.6, slip, y.tread_c, y.flash_c, y.core_c, y.pressure_bar(), y.tread_left() * 1000.0, y.lost_kg * 1000.0, y.flat_spot() * 1000.0, y.smoke, y.mark, y.burst
    );
}

fn main() {
    let w = TestWorld::flat();
    println!("run,time_s,speed_kmh,body_slip_deg,tread_c,flash_c,core_c,pressure_bar,tread_mm,rubber_lost_g,flat_spot_mm,smoke,mark,burst");
    let only = env::args().nth(1);
    let on = |n: &str| only.as_deref().is_none_or(|o| o == n);
    for a in [VehicleArchetype::ApexGT, VehicleArchetype::VanguardMuscle] {
        if on("numbers") {
            let mut c = car(a, &w);
            let (mut t, mut hundred) = (0.0f32, 0.0);
            while c.vel.length() < 100.0 / 3.6 && t < 20.0 {
                c.step_120hz(&VehicleInput { throttle: 1.0, ..Default::default() }, &w);
                t += 1.0 / 120.0;
                hundred = t;
            }
            for abs in [true, false] {
                let mut s = c.clone();
                s.abs = abs;
                let z = s.pos;
                while s.vel.length() > 0.3 {
                    s.step_120hz(&VehicleInput { brake: 1.0, ..Default::default() }, &w);
                }
                println!("# {a:?}: 0-100 km/h {hundred:.2} s, 100-0 {:.1} m abs {abs}, flat spots {:?} mm", s.pos.distance(z), s.tyres.map(|t| (t.flat_spot() * 1e4).round() / 10.0));
            }
            // steady corner: hold 20 m/s and wind the wheel on
            let mut best = 0.0f32;
            let mut s = c.clone();
            for k in 0..2400 {
                let v0 = s.vel;
                let throttle = if s.vel.length() < 22.0 { 0.6 } else { 0.0 };
                s.step_120hz(&VehicleInput { throttle, steer: k as f32 / 2400.0, ..Default::default() }, &w);
                let a = (s.vel - v0) * 120.0;
                let side = a - s.vel.normalize() * a.dot(s.vel.normalize());
                if k > 200 {
                    best = best.max(side.length() / 9.81);
                }
            }
            println!("# {a:?}: most cornering {best:.2} g");
        }
    }
    if on("burnout") {
        let mut c = car(VehicleArchetype::VanguardMuscle, &w);
        for k in 0..120 * 240 {
            c.step_120hz(&VehicleInput { throttle: 1.0, brake: 0.6, ..Default::default() }, &w);
            if c.events().iter().any(|e| matches!(e, VehicleEvent::TyreBurst { .. })) {
                row("burnout_burst", k as f32 / 120.0, &c);
                break;
            }
            if k % 120 == 0 && (k < 1200 || k % 1200 == 0) {
                row("burnout", k as f32 / 120.0, &c);
            }
        }
        println!("# moved {:.2} m, wheel speed {:.1} m/s", c.pos.length(), c.wheels[2].omega * c.spec.wheel_radius_m);
    }
    if on("drift") {
        let mut c = car(VehicleArchetype::VanguardMuscle, &w);
        for k in 0..120 * 40 {
            let t = k as f32 / 120.0;
            // a driver holding a slide: gas for the angle, wheel against it
            let f = c.forward();
            let v = c.vel.normalize_or(f);
            let angle = v.cross(f).y; // + = nose to the left
            let input = if t < 5.0 {
                VehicleInput { throttle: if c.vel.length() < 16.0 { 1.0 } else { 0.2 }, ..Default::default() }
            } else if t < 5.7 {
                VehicleInput { throttle: 0.6, steer: -0.8, handbrake: true, ..Default::default() }
            } else {
                let want = 0.5f32;
                VehicleInput { throttle: (0.75 + 1.2 * (want - angle)).clamp(0.15, 1.0), steer: (1.6 * (angle - want) + 0.45 * c.ang.y + 0.35).clamp(-1.0, 1.0), ..Default::default() }
            };
            c.step_120hz(&input, &w);
            if k % 120 == 0 {
                row("drift", t, &c);
            }
        }
    }
}
