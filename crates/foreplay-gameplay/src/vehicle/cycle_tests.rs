use super::*;
use crate::testworld::{SolidBox, TestWorld};
use foreplay_crumple::cycles::CYCLES;
use std::sync::{Arc, OnceLock};

fn pattern(name: &str) -> Arc<Pattern> {
    static ALL: OnceLock<Vec<Arc<Pattern>>> = OnceLock::new();
    ALL.get_or_init(|| std::thread::scope(|s| CYCLES.iter().map(|c| s.spawn(|| Arc::new(Pattern::new(&c.car)))).collect::<Vec<_>>().into_iter().map(|h| h.join().expect("built")).collect()))
        .iter()
        .find(|p| p.name == name)
        .expect("a two-wheeler")
        .clone()
}

fn on(name: &str, at: Vec3, w: &TestWorld) -> Vehicle {
    let mut v = Vehicle::from_parts(pattern(name), at, 0.0, w);
    v.occupied = true;
    v
}

/// Ride for some seconds; whether the rider was thrown.
fn go(v: &mut Vehicle, w: &TestWorld, secs: f32, i: VehicleInput) -> bool {
    let mut thrown = false;
    for _ in 0..(secs * 120.0) as usize {
        v.step_120hz(&i, w);
        assert!(v.pos.is_finite() && v.vel.is_finite() && v.rot.is_normalized());
        thrown |= v.events().iter().any(|e| matches!(e, VehicleEvent::Thrown { .. }));
    }
    thrown
}

const GAS: VehicleInput = VehicleInput { throttle: 1.0, brake: 0.0, steer: 0.0, handbrake: false, boost: false };

#[test]
fn every_one_stands_pulls_away_leans_and_stops() {
    let w = TestWorld::flat();
    let mut slow = vec![];
    for c in CYCLES {
        let name = c.car.name;
        let mut v = Vehicle::from_parts(pattern(name), Vec3::ZERO, 0.0, &w);
        go(&mut v, &w, 4.0, VehicleInput::default());
        assert!(v.ride().unwrap().rig.position.with_y(0.0).length() < 0.05 && v.vel.length() < 0.01, "{name} stays where it was parked: {}", v.pos);
        v.occupied = true;
        assert!(!go(&mut v, &w, 1.0, VehicleInput::default()));
        assert!(v.up().y > 0.999, "{name} is held upright");
        for k in [0, 2] {
            let low = v.wheels[k].hub.y - [v.ride().unwrap().rig.frame.radii[0], v.ride().unwrap().rig.frame.radii[1]][k / 2];
            assert!(low.abs() < 0.03, "{name} wheel {k} stands {low} off the road");
        }
        let mut t27 = f32::NAN;
        for k in 0..200 {
            assert!(!go(&mut v, &w, 0.1, GAS), "{name} throws its rider pulling away");
            if v.vel.length() > 26.8 && t27.is_nan() {
                t27 = 0.1 * k as f32;
            }
        }
        let top = v.vel.length();
        let from = v.pos;
        // a bend to the right
        assert!(!go(&mut v, &w, 1.5, VehicleInput { steer: 0.7, throttle: 0.3, ..GAS }), "{name} falls in a bend at {top}");
        let lean = v.saddle().expect("ridden").lean;
        let right = (v.pos - from).x;
        assert!(!go(&mut v, &w, 1.0, VehicleInput { throttle: 0.3, ..GAS }));
        let upright = v.up().y;
        let (fast, at) = (v.vel.length(), v.pos);
        assert!(!go(&mut v, &w, 9.0 + 0.08 * fast, VehicleInput { brake: 1.0, throttle: 0.0, ..GAS }), "{name} falls braking");
        println!("{name}: 27 m/s in {t27:.1} s (drawn {:.1}), {top:.1} m/s after 20 s (top {:.1}), leans {lean:.2}, went {right:.1} right, stops from {fast:.1} in {:.1} m, back to {:.2}", c.car.drives.to_sixty, c.car.drives.top_speed, v.pos.distance(at), v.vel.dot(v.forward()));
        assert!(lean > 0.15 && right < 0.0, "{name} leans into the bend: {lean}, {right}");
        assert!(upright > 0.99, "{name} comes up again: {upright}");
        slow.extend((!(if c.pedalled() { 0.45 } else { 0.55 }..1.05).contains(&(top / c.car.drives.top_speed))).then(|| format!("{name} runs {top}")));
        assert!((-1.5..0.3).contains(&v.vel.dot(v.forward())), "{name} stops, then goes back on foot");
        if c.car.drives.to_sixty < 10.0 {
            slow.extend((!(0.65..1.7).contains(&(t27 / c.car.drives.to_sixty))).then(|| format!("{name} takes {t27} s to 27 m/s")));
        }
    }
    assert!(slow.is_empty(), "{slow:#?}");
}

#[test]
fn a_wall_bends_the_bike_and_throws_the_rider_who_can_pick_it_up_after_a_knock() {
    let mut w = TestWorld::flat();
    w.boxes.push(SolidBox { min: Vec3::new(-5.0, 0.0, 6.0), max: Vec3::new(5.0, 3.0, 9.0) });
    for c in CYCLES {
        let name = c.car.name;
        let mut v = on(name, Vec3::ZERO, &w);
        go(&mut v, &w, 0.8, VehicleInput::default());
        v.vel = Vec3::Z * 10.0;
        // riding is taken from the solver: hand it the speed as a push of the whole bike
        v.ride.as_mut().unwrap().rig.velocity = v.vel;
        v.ride.as_mut().unwrap().gave.1 = v.vel;
        assert!(go(&mut v, &w, 1.0, VehicleInput::default()), "{name}: the rider is thrown");
        assert!(v.shell().unwrap().revision() > 0, "{name} is bent");
        assert!(v.saddle().is_none(), "{name}: nobody sits on it");
        v.occupied = false;
        go(&mut v, &w, 4.0, VehicleInput::default());
        println!("{name}: lies at {:.2}, up {:.2}, moving {:.2}", v.pos, v.up(), v.vel.length());
        assert!(v.up().y < 0.7, "{name} has fallen over: {}", v.up());
        assert!(v.pos.y > 0.0 && v.pos.y < 0.9 && v.pos.z < 6.3 && v.vel.length() < 0.6, "{name} rests before the wall: {} {}", v.pos, v.vel);
        // a parking bump does nothing
        let mut v = on(name, Vec3::new(0.0, 0.0, 3.0), &w);
        assert!(!go(&mut v, &w, 3.0, VehicleInput { throttle: 0.10, ..GAS }) || v.vel.length() > 0.0);
        assert!(v.pos.z < 6.0);
    }
}

fn hills(x: f32, z: f32) -> f32 {
    0.35 * (z * 0.45).sin() + 0.25 * (x * 0.3 + z * 0.13).sin()
}

#[test]
fn rough_ground_a_jump_and_too_hard_a_landing() {
    let w = TestWorld::with_ground(hills);
    for name in ["drill", "jersey", "cambric"] {
        let mut v = on(name, Vec3::ZERO, &w);
        let mut low = f32::MAX;
        for k in 0..100 {
            assert!(!go(&mut v, &w, 0.1, VehicleInput { throttle: if name == "drill" { 0.5 } else { 1.0 }, steer: 0.3 * (k as f32 * 0.1).sin(), ..GAS }), "{name} falls on the hills at {k} going {}", v.vel);
            if k < 10 {
                // still being lifted off its side
                continue;
            }
            for i in [0, 2] {
                low = low.min(v.wheels[i].hub.y - hills(v.wheels[i].hub.x, v.wheels[i].hub.z));
            }
        }
        println!("{name}: {:.1} m/s, lowest hub {low:.2}", v.vel.length());
        assert!(low > 0.15, "{name}: a wheel is in the ground, hub at {low}");
    }
    let flat = TestWorld::flat();
    let mut v = on("jersey", Vec3::ZERO, &flat);
    go(&mut v, &flat, 3.0, GAS);
    go(&mut v, &flat, 0.5, VehicleInput { handbrake: true, ..Default::default() });
    let rest = v.pos.y;
    let mut top = 0.0f32;
    for _ in 0..120 {
        go(&mut v, &flat, 0.01, VehicleInput::default());
        top = top.max(v.pos.y - rest);
    }
    println!("hop {top:.2} m");
    assert!((0.25..1.0).contains(&top), "a hop of {top} m");
    // dropped from a roof
    let mut v = on("dupioni", Vec3::ZERO, &flat);
    go(&mut v, &flat, 0.8, VehicleInput::default());
    v.pos.y += 9.0;
    assert!(go(&mut v, &flat, 2.5, VehicleInput::default()), "nobody stays on after nine metres");
}

#[test]
fn the_hands_stay_on_the_bars_and_the_feet_go_round() {
    let w = TestWorld::flat();
    let mut v = on("voile", Vec3::ZERO, &w);
    let mut seen = [f32::MAX, f32::MIN];
    for _ in 0..240 {
        go(&mut v, &w, 0.02, GAS);
        let s = v.saddle().expect("ridden");
        seen = [seen[0].min(s.feet[0].y), seen[1].max(s.feet[0].y)];
        assert!((s.feet[0].distance(s.feet[1])) > 0.3, "one foot down, one up");
    }
    assert!((seen[1] - seen[0] - 0.34).abs() < 0.03, "a full turn of the cranks: {seen:?}");
    let mut v = on("drill", Vec3::ZERO, &w);
    go(&mut v, &w, 0.6, VehicleInput::default());
    let a = v.saddle().unwrap();
    assert!(a.on_ground[0] > 0.9, "a foot is down at rest");
    go(&mut v, &w, 1.0, VehicleInput { steer: 1.0, ..Default::default() });
    let b = v.saddle().unwrap();
    assert!(b.steer > 0.3 && b.grips[0].z > a.grips[0].z + 0.05 && b.grips[1].z < a.grips[1].z - 0.05, "turned right: the left grip goes ahead");
}

/// The drawn parts go where the solver has them: hubs, grips and pedals.
#[test]
fn parts_move_with_what_they_hang_on() {
    let w = TestWorld::with_ground(|_, z| 0.04 * (z * 1.7).sin());
    for name in ["jersey", "drill", "habotai"] {
        let mut v = on(name, Vec3::ZERO, &w);
        for k in 0..60 {
            go(&mut v, &w, 0.1, VehicleInput { throttle: 0.4, steer: 0.4 * (k as f32 * 0.2).sin(), ..GAS });
            let s = v.saddle().expect("ridden");
            let r = v.ride().unwrap();
            for (k, what) in [(0, Goes::FrontSpin), (2, Goes::RearSpin)] {
                let hub = v.rot.inverse() * (v.wheels[k].hub - v.pos);
                let off = v.part_place(what).transform_point3(v.wheels[k].hub_rest.with_x(0.0)).distance(hub.with_x(if k == 0 { hub.x } else { 0.0 }));
                assert!(off < 0.02, "{name}: {what:?} is {off} m off its axle");
            }
            let grip = r.bike.fit.grip - r.origin;
            assert!(v.part_place(Goes::Bars).transform_point3(grip).distance(s.grips[0]) < 1e-3, "{name}: grip");
            if r.bike.fit.cranks.is_some() {
                let peg = r.bike.fit.peg - r.origin;
                assert!(v.part_place(Goes::PedalLeft).transform_point3(peg).distance(s.feet[0]) < 1e-3, "{name}: pedal");
            }
        }
    }
}

#[test]
fn whoever_gets_on_a_fallen_bike_stays_on() {
    let w = TestWorld::flat();
    let mut v = on("habotai", Vec3::ZERO, &w);
    assert!(!go(&mut v, &w, 3.0, VehicleInput { throttle: 1.0, ..Default::default() }));
    // off at speed: it runs on alone and falls over
    v.occupied = false;
    go(&mut v, &w, 8.0, VehicleInput::default());
    assert!(v.ride().unwrap().down());
    v.occupied = true;
    assert!(!go(&mut v, &w, 2.0, VehicleInput::default()), "thrown off by an old knock");
    assert!(!v.ride().unwrap().down());
}
