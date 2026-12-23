use super::*;
use crate::VehicleInput;
use crate::testworld::{SolidBox, TestWorld};
use crate::vehicle::collide_cars;
use foreplay_crumple::CARS;
use std::sync::OnceLock;

fn saloon() -> Arc<Pattern> {
    static P: OnceLock<Arc<Pattern>> = OnceLock::new();
    P.get_or_init(|| Arc::new(Pattern::new(CARS.iter().find(|c| c.name == "poplin").expect("built")))).clone()
}

fn go(car: &mut Vehicle, w: &TestWorld, secs: f32, i: &VehicleInput) -> Vec<VehicleEvent> {
    let mut e = vec![];
    for _ in 0..(secs * 120.0) as usize {
        car.step_120hz(i, w);
        e.extend_from_slice(car.events());
    }
    e
}

fn say(car: &Vehicle, what: &str) {
    let s = car.shell().expect("parts");
    let (lo, hi) = s.hull();
    println!(
        "{what}: pos {:.2} vel {:.2} ang {:.2} up {:.2} hull {lo:.2} {hi:.2} zones {:.2?} parts {:?} glass {:?} engine {:.0} scraps {:?}",
        car.pos,
        car.vel,
        car.ang,
        car.up(),
        car.damage.zones,
        car.damage.parts,
        car.damage.glass,
        car.engine_health,
        s.scraps.iter().map(|x| s.pattern().parts[x.scrap.parts[0].0 as usize].name.as_str()).collect::<Vec<_>>()
    );
}

#[test]
fn it_drives_like_a_car_and_a_nudge_leaves_no_mark() {
    let mut w = TestWorld::flat();
    w.boxes.push(SolidBox { min: Vec3::new(-5.0, 0.0, 120.0), max: Vec3::new(5.0, 3.0, 125.0) });
    let mut car = Vehicle::from_parts(saloon(), Vec3::ZERO, 0.0, &w);
    car.occupied = true;
    go(&mut car, &w, 1.0, &VehicleInput::default());
    assert!(car.vel.length() < 0.1 && car.up().y > 0.999, "it stands still: {:?}", car.vel);
    for k in 0..4 {
        let (s, hub) = (car.shell().expect("parts"), car.rot.inverse() * (car.wheels[k].hub - car.pos));
        assert!((hub - (s.pattern().hubs[k] - s.origin())).length() < 0.02, "wheel {k} sits in its arch: {hub}");
    }
    go(&mut car, &w, 5.0, &VehicleInput { throttle: 1.0, ..Default::default() });
    let v = car.vel.length();
    assert!((13.0..32.0).contains(&v), "{v} m/s after five seconds");
    let mut car = Vehicle::from_parts(saloon(), Vec3::new(0.0, 0.0, 115.0), 0.0, &w);
    car.vel = Vec3::Z * 1.5;
    go(&mut car, &w, 1.0, &VehicleInput::default());
    assert_eq!(car.shell().map(Shell::revision), Some(0), "a parking bump bends nothing");
}

#[test]
fn a_wall_at_35_mph_folds_the_nose_and_spares_the_cabin() {
    let mut w = TestWorld::flat();
    w.boxes.push(SolidBox { min: Vec3::new(-5.0, 0.0, 6.0), max: Vec3::new(5.0, 3.0, 9.0) });
    let mut car = Vehicle::from_parts(saloon(), Vec3::ZERO, 0.0, &w);
    car.occupied = true;
    go(&mut car, &w, 0.2, &VehicleInput::default());
    car.vel = Vec3::Z * 15.65;
    let long = car.shell().map(|s| s.hull().1.z).unwrap_or_default();
    let clock = std::time::Instant::now();
    let mut slowest = std::time::Duration::ZERO;
    for _ in 0..90 {
        let t = std::time::Instant::now();
        car.step_120hz(&VehicleInput::default(), &w);
        slowest = slowest.max(t.elapsed());
        if car.crashing() {
            println!("z {:.3} v {:.2} ang {:.2}", car.pos.z, car.vel, car.ang);
        }
    }
    println!("{:?}, slowest tick {slowest:?}, engine {:.0}", clock.elapsed(), car.engine_health);
    assert!((200.0..900.0).contains(&car.engine_health), "steam, no fire: {}", car.engine_health);
    say(&car, "wall");
    assert!(!car.crashing(), "it is over");
    let (lo, hi) = car.shell().expect("parts").hull();
    assert!((0.3..0.9).contains(&(long - hi.z)), "nose shorter by {:.2} m", long - hi.z);
    assert!(lo.z < -2.4, "the tail is whole: {lo}");
    assert!(car.vel.length() < 3.0 && car.pos.y < 0.8 && car.up().y > 0.95);
    assert!(car.damage.zones[1] > 0.4 && car.damage.zones[5] < 0.1, "{:?}", car.damage.zones);
    // and it can still be pushed about as a rigid car
    go(&mut car, &w, 1.0, &VehicleInput::default());
    assert!(car.pos.is_finite() && car.up().y > 0.95);
}

#[test]
fn hit_in_the_side_both_cars_bend_and_momentum_is_kept() {
    let w = TestWorld::flat();
    let mut a = Vehicle::from_parts(saloon(), Vec3::ZERO, std::f32::consts::FRAC_PI_2, &w);
    let mut b = Vehicle::from_parts(saloon(), Vec3::new(4.4, 0.0, 0.0), 0.0, &w);
    a.vel = a.forward() * 15.0;
    let before = a.vel + b.vel;
    let mut most = Vec3::ZERO;
    for n in 0..60 {
        a.step_120hz(&VehicleInput::default(), &w);
        b.step_120hz(&VehicleInput::default(), &w);
        collide_cars(&mut a, &mut b);
        if n % 4 == 0 {
            println!("{n} a {:.2} {:.2} b {:.2} {:.2} {} {}", a.pos, a.vel, b.pos, b.vel, a.crashing(), b.crashing());
        }
        most = most.max(b.vel);
    }
    say(&a, "a");
    say(&b, "b");
    let kept = (a.vel + b.vel).x / before.x;
    assert!((0.6..1.05).contains(&kept), "{kept:.2} of the momentum is left");
    assert!(most.x > 4.0, "the other car is pushed along");
    let (za, zb) = (a.damage.zones, b.damage.zones);
    assert!(za[1] > 0.1, "{za:?}");
    assert!(zb[3].max(zb[7]) > 0.2, "{zb:?}");
}

#[test]
fn a_car_of_the_old_kind_is_hit_as_hard() {
    let w = TestWorld::flat();
    let mut a = Vehicle::from_parts(saloon(), Vec3::ZERO, 0.0, &w);
    let mut b = Vehicle::new(VehicleArchetype::VanguardMuscle, Vec3::new(0.0, 0.0, 5.6), 0.0, &w);
    a.vel = Vec3::Z * 15.0;
    let mut most = 0.0f32;
    for _ in 0..60 {
        a.step_120hz(&VehicleInput::default(), &w);
        b.step_120hz(&VehicleInput::default(), &w);
        collide_cars(&mut a, &mut b);
        most = most.max(b.vel.z);
    }
    say(&a, "a");
    println!("b {:.2} zones {:?}", b.vel, b.damage.zones);
    assert!((4.0..13.0).contains(&most), "{most}");
    assert!(b.damage.zones[5] > 0.1);
    assert!(a.damage.zones[1] > 0.1);
}

#[test]
fn a_roll_dents_the_roof_and_ends() {
    let w = TestWorld::flat();
    let mut a = Vehicle::from_parts(saloon(), Vec3::ZERO, 0.0, &w);
    a.pos.y += 0.9;
    a.vel = Vec3::new(9.0, 2.0, 6.0);
    a.ang = Vec3::new(0.0, 0.0, -6.0);
    let mut ticks = 0;
    for n in 0..720 {
        a.step_120hz(&VehicleInput::default(), &w);
        ticks += usize::from(a.crashing());
        if n % 60 == 0 {
            println!("{n} {:.2} v {:.2} ang {:.2} up {:.2} {}", a.pos, a.vel, a.ang, a.up(), a.crashing());
        }
    }
    println!("{ticks} ticks folding");
    say(&a, "rolled");
    assert!(a.vel.length() < 1.0 && a.pos.y < 1.6, "it lies still");
    assert!(a.shell().is_some_and(|s| s.revision() > 0));
}

#[test]
fn doors_can_be_torn_off() {
    let w = TestWorld::flat();
    let mut a = Vehicle::from_parts(saloon(), Vec3::ZERO, 0.0, &w);
    assert!(a.tear_off(PartKind::DoorLeft, Vec3::X));
    say(&a, "door");
    assert!(a.damage.detached(PartKind::DoorLeft));
    assert_eq!(a.damage.parts.iter().filter(|p| **p == Attach::Detached).count(), 1);
    go(&mut a, &w, 3.0, &VehicleInput::default());
    let s = a.shell().expect("parts");
    assert!(!s.scraps.is_empty() && s.scraps[0].body.pos.y < 1.0);
}

#[test]
fn a_heavy_car_at_town_speed_wrecks_a_light_one_but_leaves_it_a_car() {
    let w = TestWorld::flat();
    let of = |n: &str| Arc::new(Pattern::new(CARS.iter().find(|c| c.name == n).expect("built")));
    let mut a = Vehicle::from_parts(of("brocade"), Vec3::ZERO, std::f32::consts::FRAC_PI_2, &w);
    let mut b = Vehicle::from_parts(of("sateen"), Vec3::new(4.6, 0.0, 0.0), 0.0, &w);
    a.vel = a.forward() * 12.5;
    let mut apart = 0.0f32;
    for _ in 0..60 {
        a.step_120hz(&VehicleInput::default(), &w);
        b.step_120hz(&VehicleInput::default(), &w);
        collide_cars(&mut a, &mut b);
        apart = apart.max(b.vel.x - a.vel.x);
    }
    say(&a, "a");
    say(&b, "b");
    assert!(!a.burning && !b.burning, "no fire at 45 km/h");
    // metal gives little back: they part slowly, and hardly anything flies off
    assert!(apart < 3.5, "they part at {apart:.1} m/s");
    let loose: usize = [&a, &b].iter().filter_map(|v| v.shell()).map(|s| s.scraps.len()).sum();
    assert!(loose < 8, "{loose} pieces on the road");
}

#[test]
fn a_fire_engine_wrecks_a_light_car_and_shoves_it_along() {
    let w = TestWorld::flat();
    let of = |n: &str| Arc::new(Pattern::new(CARS.iter().find(|c| c.name == n).expect("built")));
    let mut a = Vehicle::from_parts(of("flannel"), Vec3::ZERO, std::f32::consts::FRAC_PI_2, &w);
    let reach = a.spec.half_extents[2] + 1.2;
    let mut b = Vehicle::from_parts(of("sateen"), Vec3::new(reach, 0.0, 0.0), 0.0, &w);
    a.occupied = true;
    a.vel = a.forward() * 10.0;
    let mut most = 0.0f32;
    for _ in 0..120 {
        a.step_120hz(&VehicleInput::default(), &w);
        b.step_120hz(&VehicleInput::default(), &w);
        collide_cars(&mut a, &mut b);
        most = most.max(b.vel.length());
    }
    say(&a, "a");
    say(&b, "b");
    assert!(a.vel.x > 6.0, "eleven tonnes hardly slow: {:.1} m/s", a.vel.x);
    assert!((5.0..15.0).contains(&most), "the light one is pushed, not shot away: {most:.1} m/s");
    assert!(b.pos.x > a.pos.x + 2.0, "and is ahead, not driven through");
    assert!(b.damage.zones[3].max(b.damage.zones[7]) > 0.2, "{:?}", b.damage.zones);
}

#[test]
fn buses_and_trucks_pull_away_and_steer() {
    let w = TestWorld::flat();
    for name in ["worsted", "nankeen", "hopsack", "flannel", "muslin"] {
        let p = Arc::new(Pattern::new(CARS.iter().find(|c| c.name == name).expect("built")));
        let mut a = Vehicle::from_parts(p, Vec3::ZERO, 0.0, &w);
        assert!(a.spec.wheelbase_half_z > 1.9 && a.spec.wheel_radius_m > 0.35, "{name} stands on its road wheels: {:?}", a.spec);
        a.occupied = true;
        go(&mut a, &w, 6.0, &VehicleInput { throttle: 1.0, ..Default::default() });
        let v = a.vel.z;
        assert!((4.0..16.0).contains(&v), "{name}: {v:.1} m/s after six seconds");
        go(&mut a, &w, 2.0, &VehicleInput { throttle: 0.2, steer: 0.5, ..Default::default() });
        assert!(a.forward().x.abs() > 0.2 && a.up().y > 0.98, "{name} turns and stays upright: {:.2} {:.2}", a.forward(), a.up());
    }
}
