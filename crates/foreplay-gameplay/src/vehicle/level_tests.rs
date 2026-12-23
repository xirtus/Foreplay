//! A long saloon with active suspension beside the same car on ordinary springs.

use super::*;
use crate::testworld::TestWorld;

/// Speed bumps in two rows, set half a step apart, so that left and right wheels never climb together.
fn staggered(x: f32, z: f32) -> f32 {
    let (step, long, high) = (2.4, 0.9, 0.07);
    if z < 20.0 || z > 60.0 || x.abs() > 2.0 {
        return 0.0;
    }
    let shift = if x > 0.0 { 0.0 } else { 0.5 * step };
    let u = (z + shift).rem_euclid(step);
    if u < long { high * (std::f32::consts::PI * u / long).sin().powi(2) } else { 0.0 }
}

fn hill(_: f32, z: f32) -> f32 {
    if z < 30.0 { 0.0 } else { (z - 30.0) * 0.12 }
}

fn saloon(w: &TestWorld, active: bool) -> Vehicle {
    let mut s = VehicleArchetype::VanguardMuscle.spec();
    s.mass_kg = 2700.0;
    s.half_extents = [1.0, 0.42, 2.66];
    s.wheelbase_half_z = 1.625;
    s.track_half_x = 0.87;
    s.wheel_radius_m = 0.394;
    s.suspension_stiffness = 46_000.0;
    s.suspension_damping = 0.35 * 2.0 * (46_000.0f32 * 675.0).sqrt();
    s.suspension_travel_m = 0.13;
    s.suspension_rest_m = 0.30;
    s.peak_drive_force_n = 14_000.0;
    let mut c = Vehicle::with_spec(VehicleArchetype::VanguardMuscle, s, Vec3::ZERO, 0.0, w);
    c.occupied = true;
    if active {
        c.level = Some(LevelRide::new(24_000.0, 7000.0));
    }
    c
}

/// A pyramid of full glasses on the hood: what it feels.
#[derive(Debug, Default)]
struct Tower {
    /// Slope of the wine against the rim, as a swinging bob: angle and rate, both ways.
    swing: [[f32; 2]; 2],
    slosh: f32,
    side: f32,
    lightest: f32,
    before: Option<Vec3>,
}

impl Tower {
    fn feel(&mut self, c: &Vehicle, dt: f32) {
        let arm = c.rot * Vec3::new(0.0, 0.45, 1.9);
        let v = c.vel + c.ang.cross(arm);
        let Some(b) = self.before.replace(v) else { return };
        let a = c.rot.inverse() * ((v - b) / dt + Vec3::Y * G);
        self.side = self.side.max((a.x.hypot(a.z) / a.y.max(0.1)).abs());
        self.lightest = self.lightest.min(a.y / G);
        // first slosh of a coupe 45 mm in radius, wine 30 mm deep
        let w2 = 1.841 / 0.045 * (1.841f32 * 0.03 / 0.045).tanh();
        for (s, push) in self.swing.iter_mut().zip([a.x, a.z]) {
            let acc = -w2 * (a.y * s[0] + push) - 2.0 * 0.03 * (w2 * G).sqrt() * s[1];
            s[1] += acc * dt;
            s[0] += s[1] * dt;
        }
        self.slosh = self.slosh.max(0.045 * self.swing[0][0].hypot(self.swing[1][0]));
    }
}

#[derive(Debug)]
struct Trip {
    heave: f32,
    pitch: f32,
    roll: f32,
    jolt: f32,
    pump: f32,
    tower: Tower,
}

fn trip(w: &TestWorld, active: bool, speed: f32) -> Trip {
    let mut c = saloon(w, active);
    let mut t = Trip { heave: 0.0, pitch: 0.0, roll: 0.0, jolt: 0.0, pump: 0.0, tower: Tower { lightest: 1.0, ..Tower::default() } };
    for _ in 0..240 {
        c.step_120hz(&VehicleInput::default(), w);
    }
    let (y0, mut last) = (c.pos.y, c.vel);
    let mut n = 0;
    while c.pos.z < 66.0 && n < 120 * 90 {
        n += 1;
        let e = speed - c.forward_speed();
        let i = VehicleInput { throttle: (0.08 + 0.12 * e).clamp(0.0, 0.25), ..Default::default() };
        c.step_120hz(&i, w);
        t.tower.feel(&c, SIM_DT);
        if c.pos.z > 15.0 {
            t.heave = t.heave.max((c.pos.y - y0).abs());
            t.pitch = t.pitch.max(c.forward().y.asin().abs().to_degrees());
            t.roll = t.roll.max((c.rot * Vec3::X).y.asin().abs().to_degrees());
            t.jolt = t.jolt.max((c.vel.y - last.y).abs() / SIM_DT);
            if let Some(l) = &c.level {
                t.pump = l.pump.iter().fold(t.pump, |a, b| a.max(b.abs()));
            }
        }
        last = c.vel;
    }
    assert!(c.pos.z >= 66.0, "never got across: {:?}", c.pos);
    t
}

/// Worst heave (m), pitch and roll (degrees) while `f` drives.
fn worst(c: &mut Vehicle, w: &TestWorld, secs: f32, mut f: impl FnMut(&Vehicle) -> VehicleInput) -> [f32; 3] {
    let y0 = c.pos.y;
    let mut m = [0.0f32; 3];
    for _ in 0..(secs * 120.0) as usize {
        let i = f(c);
        c.step_120hz(&i, w);
        let now = [c.pos.y - y0, c.forward().y.asin().to_degrees(), (c.rot * Vec3::X).y.asin().to_degrees()];
        for (a, b) in m.iter_mut().zip(now) {
            *a = a.max(b.abs());
        }
    }
    m
}

#[test]
fn the_body_stays_level_over_staggered_speed_bumps() {
    let w = TestWorld::with_ground(staggered);
    for speed in [3.0, 6.0, 12.0] {
        let (plain, level) = (trip(&w, false, speed), trip(&w, true, speed));
        println!("{speed} m/s\n  springs {plain:?}\n  active  {level:?}");
        assert!(plain.roll > 1.0 && level.roll < 0.2 && level.pitch < 0.25, "{speed}: {level:?}");
        assert!(level.jolt < 0.1 * plain.jolt, "{speed}: {level:?}");
        assert!(level.pump < 7000.0);
        // the wine stays in the glasses and the glasses stay on the hood
        // (they slide at 0.2 g; 10 mm of glass stands above the wine)
        assert!(level.tower.slosh < 0.010 && level.tower.side < 0.2 && level.tower.lightest > 0.9, "{speed}: {level:?}");
        assert!(plain.tower.slosh > 0.010 && plain.tower.side > 0.27, "{speed}: ordinary springs kept the tower? {plain:?}");
    }
}

#[test]
fn braking_and_cornering_do_not_tip_the_body() {
    let w = TestWorld::flat();
    let lean = [false, true].map(|active| {
        let mut c = saloon(&w, active);
        worst(&mut c, &w, 8.0, |_| VehicleInput { throttle: 0.8, ..Default::default() });
        let turn = worst(&mut c, &w, 2.5, |_| VehicleInput { steer: 0.25, throttle: 0.2, ..Default::default() });
        worst(&mut c, &w, 2.0, |_| VehicleInput::default());
        let stop = worst(&mut c, &w, 1.5, |_| VehicleInput { brake: 1.0, ..Default::default() });
        [turn[2], stop[1]]
    });
    println!("roll, dive: springs {:?} active {:?}", lean[0], lean[1]);
    for k in 0..2 {
        assert!(lean[1][k] < 0.5 && lean[1][k] < 0.4 * lean[0][k], "{lean:?}");
    }
}

#[test]
fn it_still_climbs_real_hills_and_lands_from_a_jump() {
    let w = TestWorld::with_ground(hill);
    let mut c = saloon(&w, true);
    worst(&mut c, &w, 12.0, |c| VehicleInput { throttle: if c.forward_speed() < 15.0 { 0.7 } else { 0.0 }, ..Default::default() });
    let slope = c.forward().y / c.forward().z;
    assert!((slope - 0.12).abs() < 0.01 && c.pos.z > 60.0, "slope {slope} at {:?}", c.pos);
    assert!(c.wheels.iter().all(|w| w.contact), "all wheels on the hill");

    let w = TestWorld::flat();
    let mut c = saloon(&w, true);
    // let it find its height first
    worst(&mut c, &w, 5.0, |_| VehicleInput::default());
    let y0 = c.pos.y;
    c.pos.y += 0.8;
    // it comes back to its height slowly, on purpose
    worst(&mut c, &w, 7.0, |_| VehicleInput::default());
    assert!((c.pos.y - y0).abs() < 0.01 && c.vel.length() < 0.02, "{} {:?}", c.pos.y - y0, c.vel);
}

#[test]
fn it_kneels_when_empty_and_rides_on_its_springs_when_switched_off() {
    let w = TestWorld::flat();
    let mut c = saloon(&w, true);
    worst(&mut c, &w, 2.0, |_| VehicleInput::default());
    let y0 = c.pos.y;
    c.occupied = false;
    worst(&mut c, &w, 4.0, |_| VehicleInput::default());
    assert!((y0 - c.pos.y - 0.05).abs() < 0.01, "kneels {}", y0 - c.pos.y);
    c.occupied = true;
    c.level.as_mut().unwrap().on = false;
    worst(&mut c, &w, 8.0, |_| VehicleInput::default());
    assert!((y0 - c.pos.y).abs() < 0.02 && c.up().y > 0.999, "springs alone {}", y0 - c.pos.y);
}
