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

/// Wheels turning as fast as the car goes.
fn rolling(car: &mut Vehicle) {
    let w = car.forward_speed() / car.spec.wheel_radius_m;
    car.wheels.iter_mut().for_each(|x| x.omega = w);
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
    rolling(&mut car);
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
    // feet off the pedals: braked wheels would take their share of the momentum
    (a.occupied, b.occupied) = (true, true);
    a.vel = a.forward() * 15.0;
    rolling(&mut a);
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
    assert!(za[0].max(za[1]).max(za[2]) > 0.1, "{za:?}");
    assert!(zb[3].max(zb[7]) > 0.2, "{zb:?}");
}

#[test]
fn a_kerb_taken_sideways_trips_the_car() {
    let mut w = TestWorld::flat();
    w.boxes.push(SolidBox { min: Vec3::new(-8.0, -1.0, 5.0), max: Vec3::new(8.0, 0.15, 60.0) });
    let tilt = |kmh: f32| {
        let mut c = Vehicle::from_parts(saloon(), Vec3::ZERO, std::f32::consts::FRAC_PI_2, &w);
        c.occupied = true;
        go(&mut c, &w, 0.5, &VehicleInput::default());
        c.vel = Vec3::Z * kmh / 3.6;
        (0..240).fold(0.0f32, |m, _| {
            c.step_120hz(&VehicleInput::default(), &w);
            m.max(c.up().y.clamp(-1.0, 1.0).acos().to_degrees())
        })
    };
    let (slow, fast) = (tilt(20.0), tilt(50.0));
    println!("{slow:.0} and {fast:.0} degrees");
    assert!(slow < 15.0 && fast > 70.0, "{slow:.0} and {fast:.0} degrees");
}

#[test]
fn hit_hard_in_the_side_a_car_leaves_the_ground() {
    let w = TestWorld::flat();
    let up = |drama: f32| {
        let mut a = Vehicle::from_parts(saloon(), Vec3::ZERO, 0.0, &w);
        let mut b = Vehicle::from_parts(saloon(), Vec3::new(-0.8, 0.0, a.spec.half_extents[2] + 1.6), std::f32::consts::FRAC_PI_2, &w);
        for (c, kmh) in [(&mut a, 100.0), (&mut b, 40.0)] {
            c.occupied = true;
            c.drama = drama;
            c.vel = c.forward() * (kmh / 3.6);
            rolling(c);
        }
        let from = [a.center_of_gravity().y, b.center_of_gravity().y];
        let mut high = 0.0f32;
        for _ in 0..180 {
            a.step_120hz(&VehicleInput::default(), &w);
            b.step_120hz(&VehicleInput::default(), &w);
            collide_cars(&mut a, &mut b);
            high = high.max(a.center_of_gravity().y - from[0]).max(b.center_of_gravity().y - from[1]);
        }
        high
    };
    let (real, film) = (up(0.0), up(0.6));
    println!("{real:.2} m and {film:.2} m");
    assert!(film > 0.6 && film < 3.0 && film > real, "{real:.2} m and {film:.2} m");
}

#[test]
fn cars_in_a_crash_touch_in_every_tick() {
    let w = TestWorld::flat();
    let mut a = Vehicle::from_parts(saloon(), Vec3::ZERO, 0.0, &w);
    let mut b = Vehicle::from_parts(saloon(), Vec3::new(0.0, 0.0, 5.4), 0.0, &w);
    (a.occupied, b.occupied) = (true, true);
    a.vel = Vec3::Z * 20.0;
    rolling(&mut a);
    let mut still = 0;
    for _ in 0..36 {
        let was = a.vel.z;
        a.step_120hz(&VehicleInput::default(), &w);
        b.step_120hz(&VehicleInput::default(), &w);
        collide_cars(&mut a, &mut b);
        // once metal has met, no tick goes by without a push while they still close
        if a.crashing() && was < 19.0 && a.vel.z - b.vel.z > 4.0 {
            still += usize::from(was - a.vel.z < 0.02);
        }
    }
    assert!(b.vel.z > 4.0 && still == 0, "{still} ticks without a push, {} {}", a.vel, b.vel);
}

#[test]
fn whoever_sits_in_it_is_thrown_against_the_belt() {
    let mut w = TestWorld::flat();
    let mut car = Vehicle::from_parts(saloon(), Vec3::ZERO, 0.0, &w);
    car.occupied = true;
    car.vel = Vec3::Z * 17.9;
    rolling(&mut car);
    go(&mut car, &w, 0.5, &VehicleInput::default());
    let brakes = VehicleInput { brake: 1.0, ..VehicleInput::default() };
    let mut car_b = car.clone();
    let mut braked = 0.0f32;
    for _ in 0..60 {
        car_b.step_120hz(&brakes, &w);
        braked = braked.max(car_b.lurch().z);
    }
    w.boxes.push(SolidBox { min: Vec3::new(-8.0, -1.0, car.pos.z + 3.5), max: Vec3::new(8.0, 4.0, car.pos.z + 8.0) });
    let (mut hit, mut from, mut stopped) = (0.0f32, None, 0.0);
    for n in 0..120 {
        car.step_120hz(&VehicleInput::default(), &w);
        hit = hit.max(car.lurch().z);
        if car.vel.z < 17.0 {
            from.get_or_insert(n);
        }
        if let (Some(f), true, 0.0) = (from, car.vel.z < 0.5, stopped) {
            stopped = (n - f) as f32 * SIM_DT;
        }
    }
    println!("braking {braked:.3} m, wall {hit:.3} m, stopped in {stopped:.3} s");
    assert!(braked > 0.01 && braked < 0.12 && hit > 0.3 && hit <= 0.6, "{braked} {hit}");
    assert!(stopped > 0.03 && stopped < 0.12, "{stopped} s");
    assert!(car.lurch().length() < 0.05, "back in the seat");
}

#[test]
fn a_panel_on_its_last_bolts_swings_drags_and_drops_off() {
    let w = TestWorld::flat();
    let mut wall = TestWorld::flat();
    wall.boxes.push(SolidBox { min: Vec3::new(0.15, -1.0, 5.0), max: Vec3::new(8.0, 4.0, 9.0) });
    let mut car = Vehicle::from_parts(saloon(), Vec3::ZERO, 0.0, &w);
    car.vel = Vec3::Z * 9.7;
    rolling(&mut car);
    go(&mut car, &wall, 2.0, &VehicleInput::default());
    let s = car.shell().expect("parts");
    let named = |c: &Vehicle| c.shell().expect("parts").dangling().iter().map(|d| (c.shell().expect("parts").pattern().parts[d.parts[0] as usize].name.clone(), d.bodies[0], d.joints)).collect::<Vec<_>>();
    println!("{:?}", named(&car));
    assert!(!s.dangling().is_empty(), "half a wall at 35 km/h leaves something hanging");
    // it hangs down, on whole joints, and nothing has flown away with it
    for d in s.dangling() {
        assert!(d.joints > 0 && d.turn.is_finite() && d.spin.length() < 1.0, "{:?}", d.spin);
        assert!(d.bodies.iter().all(|b| s.wreck().hold(*b) != Hold::Off));
    }
    // dragged along the road at speed
    let (hung, scraps) = (named(&car), s.scraps.len());
    car.occupied = true;
    (car.pos, car.rot) = (car.pos + Vec3::Z * -40.0, Quat::IDENTITY);
    let mut scrapes = 0;
    for _ in 0..120 * 40 {
        car.vel = Vec3::Z * 25.0;
        (car.ang, car.rot) = (Vec3::ZERO, Quat::IDENTITY);
        car.step_120hz(&VehicleInput::default(), &w);
        scrapes += car.events().iter().filter(|e| matches!(e, VehicleEvent::Scrape { .. })).count();
        assert!(car.vel.is_finite());
    }
    let left = named(&car);
    println!("{left:?}, {scrapes} scrapes");
    assert!(scrapes > 100, "{scrapes}");
    assert!(left.len() < hung.len() && car.shell().expect("parts").scraps.len() > scraps, "worn through, it lies on the road");
    // the next crash takes the rest as it hangs
    car.vel = Vec3::Z * 15.0;
    car.pos = Vec3::new(0.0, car.pos.y, 0.0);
    go(&mut car, &wall, 2.0, &VehicleInput::default());
    assert!(car.pos.is_finite() && car.shell().expect("parts").wreck().at.iter().all(|x| x.is_finite() && x.length() < 6.0));
}

#[test]
fn between_two_others_a_car_folds_no_faster() {
    let w = TestWorld::flat();
    let mut cars: Vec<Vehicle> = [0.0, 5.3, 10.6].map(|z| Vehicle::from_parts(saloon(), Vec3::new(0.0, 0.0, z), 0.0, &w)).into();
    cars[0].vel = Vec3::Z * 25.0;
    cars[2].vel = Vec3::Z * -25.0;
    let (mut may, mut all) = ([0.0f32; 3], 0);
    for _ in 0..120 {
        let before = [0, 1, 2].map(|i| cars[i].crashing());
        cars.iter_mut().for_each(|c| c.step_120hz(&VehicleInput::default(), &w));
        for (i, j) in [(0, 1), (0, 2), (1, 2)] {
            let (a, b) = cars.split_at_mut(j);
            collide_cars(&mut a[i], &mut b[0]);
        }
        all += usize::from(cars.iter().all(Vehicle::crashing));
        // (a tick missed may be made up for later, but none is had twice)
        for (i, c) in cars.iter().enumerate() {
            may[i] += if before[i] || c.crashing() { SIM_DT } else { 0.0 };
            let time = c.shell().expect("parts").wreck().time;
            assert!(time < may[i] + 1e-3, "car {i}: {time} s of folding in {} s", may[i]);
        }
    }
    assert!(all > 5, "all three fold at once: {all}");
    // the first is hit on the nose, the last (all face the same way) on the tail
    let deep = [0, 2].map(|i| cars[i].damage.zones.iter().fold(0.0f32, |m, z| m.max(*z)));
    assert!(deep.iter().all(|d| *d > 0.3), "both outer cars are stove in: {deep:?}");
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

fn door(car: &Vehicle, name: &str) -> usize {
    car.shell().expect("parts").doors().iter().position(|d| d.name == name).expect("it has one")
}

#[test]
fn doors_open_shut_and_latch() {
    let w = TestWorld::flat();
    let mut car = Vehicle::from_parts(saloon(), Vec3::ZERO, 0.0, &w);
    let still = VehicleInput::default();
    let names: Vec<_> = car.shell().expect("parts").doors().iter().map(|d| d.name.clone()).collect();
    assert_eq!(names.len(), 6, "four doors, a hood and a boot lid: {names:?}");
    let before = car.shell().expect("parts").skin(car.pos, car.rot).0;
    let beside = car.pos + car.rot * Vec3::new(1.6, 0.0, 0.3);
    assert_eq!(car.door_near(beside, 1.5), Some(door(&car, "front door left")), "the one within reach");
    assert_eq!(car.door_near(beside + Vec3::X * 9.0, 1.5), None);
    for k in 0..names.len() {
        assert!(car.open_door(k, true));
    }
    go(&mut car, &w, 1.0, &still);
    let s = car.shell().expect("parts");
    let open = s.skin(car.pos, car.rot).0;
    let far = |name: &str| {
        let r = &s.pattern().parts.iter().find(|p| p.name == name).expect("a part").points;
        (r.start as usize..r.end as usize).map(|i| (open[i] - before[i]).length()).fold(0.0, f32::max)
    };
    for n in ["front door left", "front door glass left", "front door casing right", "rear door right", "hood", "hood frame", "boot lid"] {
        assert!((0.45..2.0).contains(&far(n)), "{n} moved {} m", far(n));
    }
    for n in ["front wing left", "roof", "windscreen", "centre console"].into_iter().filter(|n| s.pattern().body(&[*n]).is_some()) {
        assert!(far(n) < 1e-3, "{n} moved {} m", far(n));
    }
    // doors keep their shape: only a turn
    for d in s.doors() {
        for p in s.pattern().parts.iter().filter(|p| d.bodies.contains(&p.body)) {
            let (a, b) = (p.points.start as usize, p.points.end as usize - 1);
            assert!(((open[a] - open[b]).length() - (before[a] - before[b]).length()).abs() < 2e-3, "{} is bent", p.name);
        }
    }
    for k in 0..names.len() {
        assert!(car.open_door(k, false));
    }
    go(&mut car, &w, 1.0, &still);
    let shut = car.shell().expect("parts").skin(car.pos, car.rot).0;
    let off = shut.iter().zip(&before).map(|(a, b)| (*a - *b).length()).fold(0.0, f32::max);
    assert!(off < 1e-3, "shut again to {off} m");
    assert_eq!(car.damage.parts, [Attach::Intact; 10], "opening a door breaks nothing");
}

#[test]
fn a_door_left_open_is_open_in_the_crash() {
    let mut w = TestWorld::flat();
    w.boxes.push(SolidBox { min: Vec3::new(-5.0, 0.0, 8.0), max: Vec3::new(5.0, 3.0, 12.0) });
    let crash = |open: bool| {
        let mut car = Vehicle::from_parts(saloon(), Vec3::ZERO, 0.0, &w);
        let k = door(&car, "rear door left");
        car.open_door(k, open);
        go(&mut car, &w, 1.0, &VehicleInput::default());
        car.vel = Vec3::Z * 13.0;
        go(&mut car, &w, 1.0, &VehicleInput::default());
        say(&car, if open { "open" } else { "shut" });
        assert!(car.damage.zones[1] > 0.2 && car.pos.is_finite() && car.up().y > 0.9);
        car
    };
    let (shut, mut open) = (crash(false), crash(true));
    assert!((shut.pos.z - open.pos.z).abs() < 0.6, "one door does not change the crash");
    let k = door(&open, "rear door left");
    let s = open.shell().expect("parts");
    assert!(!s.wreck().swings(k) || s.wreck().open(k) == 1.0);
    // whatever still hangs can still be moved, or says that it can't
    for k in 0..6 {
        let hangs = open.shell().expect("parts").wreck().swings(k);
        assert_eq!(open.open_door(k, true), hangs);
    }
    go(&mut open, &w, 1.0, &VehicleInput::default());
    assert!(open.shell().expect("parts").skin(open.pos, open.rot).0.iter().all(|p| p.is_finite()));
}

#[test]
fn a_fire_engine_wrecks_a_light_car_and_shoves_it_along() {
    let w = TestWorld::flat();
    let of = |n: &str| Arc::new(Pattern::new(CARS.iter().find(|c| c.name == n).expect("built")));
    let mut a = Vehicle::from_parts(of("buckram"), Vec3::ZERO, std::f32::consts::FRAC_PI_2, &w);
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
    // 45 kJ over the whole length of a side: about a quarter of a metre, as in side crash tests
    let z = b.damage.zones;
    assert!(z[3].max(z[7]) > 0.15 && z.iter().fold(0.0f32, |m, x| m.max(*x)) > 0.25, "{z:?}");
}

#[test]
fn buses_and_trucks_pull_away_and_steer() {
    let w = TestWorld::flat();
    for name in ["worsted", "nankeen", "hopsack", "buckram", "gauze"] {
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

#[test]
fn a_bullet_stars_the_windscreen_and_leaves_it_in() {
    use crate::vehicle::GlassState;
    let w = TestWorld::flat();
    let mut c = Vehicle::from_parts(saloon(), Vec3::ZERO, 0.0, &w);
    go(&mut c, &w, 0.3, &VehicleInput::default());
    let glass = c.shell().expect("parts").pane(Pane::Windshield);
    let at = c.pos + c.rot * (glass.iter().sum::<Vec3>() / glass.len() as f32);
    for k in 0..3 {
        c.bullet_hit(at + c.rot * Vec3::X * 0.3 * k as f32, -c.forward(), 40.0);
    }
    assert_eq!(c.damage.glass[Pane::Windshield as usize], GlassState::Cracked);
    let s = c.shell().expect("parts");
    assert_eq!(s.wreck().cracks().len(), 3);
    assert!(s.revision() > 0, "it is to be drawn anew");
}

/// The skin point nearest to a place on the side of the car, from outside.
fn side(c: &Vehicle, y: f32, z: f32) -> Vec3 {
    c.pos + c.rot * Vec3::new(2.2, y, z)
}

#[test]
fn a_kick_leaves_a_dent_that_a_push_does_not() {
    let w = TestWorld::flat();
    let mut c = Vehicle::from_parts(saloon(), Vec3::ZERO, 0.0, &w);
    go(&mut c, &w, 0.3, &VehicleInput::default());
    let whole = c.shell().expect("parts").skin(c.pos, c.rot).0;
    let from = side(&c, 0.1, 0.4);
    let into = c.rot * Vec3::NEG_X;
    let (_, none) = c.struck(from, into, 2.0, 0.09, 1.0, 0.0).expect("the door is there");
    assert_eq!(none, 0.0);
    assert!(c.struck(from, into, 0.3, 0.09, 110.0, 50.0).is_none(), "out of reach");
    let (at, deep) = c.struck(from, into, 2.0, 0.09, 110.0, 50.0).expect("the door is there");
    assert!((0.008..0.025).contains(&deep), "{deep}");
    let moved = |c: &Vehicle| {
        let now = c.shell().expect("parts").skin(c.pos, c.rot).0;
        let far: Vec<f32> = now.iter().zip(&whole).map(|(a, b)| a.distance(*b)).collect();
        (far.iter().filter(|d| **d > 0.001).count(), far.into_iter().fold(0.0, f32::max))
    };
    let (n, most) = moved(&c);
    println!("kick {deep:.4} m, {n} points, {most:.4} m, at {at}");
    assert!(n >= 8 && (0.6 * deep..1.3 * deep).contains(&most), "{n} points moved, {most} m for {deep}");
    // the same place again: deeper, still one dent
    c.struck(from, into, 2.0, 0.09, 110.0, 0.0);
    let dents = c.shell().expect("parts").wreck().dents();
    assert!(dents.len() == 1 && dents[0].deep > 1.3 * deep);
    assert!(!c.wrecked, "a kick stops no car");
}

#[test]
fn a_bullet_pocks_the_metal() {
    let w = TestWorld::flat();
    let mut c = Vehicle::from_parts(saloon(), Vec3::ZERO, 0.0, &w);
    go(&mut c, &w, 0.3, &VehicleInput::default());
    c.bullet_hit(c.pos + c.rot * Vec3::new(0.9, 0.1, 0.4), c.rot * Vec3::NEG_X, 30.0);
    assert_eq!(c.shell().expect("parts").wreck().dents().len(), 1);
}

#[test]
fn a_parking_bump_marks_a_door_but_not_a_bumper() {
    let w = TestWorld::flat();
    for (speed, turned, marks) in [(0.9, 0.0f32, false), (2.0, 0.0, true), (1.2, 1.571, true)] {
        let mut a = Vehicle::from_parts(saloon(), Vec3::ZERO, 0.0, &w);
        let gap = if turned == 0.0 { 5.1 } else { 3.7 };
        let mut b = Vehicle::from_parts(saloon(), Vec3::Z * gap, turned, &w);
        a.occupied = true;
        a.vel = Vec3::Z * speed;
        rolling(&mut a);
        for _ in 0..200 {
            a.step_120hz(&VehicleInput::default(), &w);
            b.step_120hz(&VehicleInput::default(), &w);
            collide_cars(&mut a, &mut b);
        }
        let dents = b.shell().expect("parts").wreck().dents();
        println!("{speed} m/s turned {turned}: {:?}", dents.iter().map(|d| d.deep).collect::<Vec<_>>());
        assert_eq!(!dents.is_empty(), marks, "{speed} m/s, turned {turned}");
    }
}

#[test]
fn nobody_stands_in_a_car() {
    let w = TestWorld::flat();
    let c = Vehicle::from_parts(saloon(), Vec3::ZERO, 0.7, &w);
    let to = |x: f32, z: f32| (c.pos + c.rot * Vec3::new(x, 0.0, z)).with_y(0.0);
    for (x, z) in [(0.0, 0.0), (0.8, 0.5), (1.05, -1.0), (0.2, 2.45), (-0.9, -2.3)] {
        let feet = to(x, z);
        let out = feet + c.step_aside(feet, 0.3);
        assert!(out != feet, "{x} {z} is in the car");
        assert!(c.step_aside(out, 0.299).length() < 1e-3, "{x} {z}: still in it");
    }
    assert_eq!(c.step_aside(to(1.6, 0.0), 0.3), Vec3::ZERO);
    assert_eq!(c.step_aside(to(0.0, 0.0) + Vec3::Y * 1.6, 0.3), Vec3::ZERO, "on the roof");
}

/// A crooked piece lies on its own points, not on the corners of the box round it.
#[test]
fn what_comes_off_lies_on_its_own_points() {
    let world = TestWorld::flat();
    // a plate with a mirror on a stalk
    let points: Vec<Vec3> = [(-0.5, 0.0, -0.5), (0.5, 0.0, -0.5), (0.5, 0.0, 0.5), (-0.5, 0.0, 0.5), (0.4, 0.25, 0.4)].map(|(x, y, z)| Vec3::new(x, y, z)).into();
    for k in 0..8 {
        let turn = Quat::from_rotation_x(0.8 * k as f32) * Quat::from_rotation_z(0.5 * k as f32);
        let mut d = Debris::new(PartKind::Scrap, Vec3::Y * 1.5, turn, Vec3::X * 3.0, Vec3::new(0.5, 0.125, 0.5), k);
        d.center = Vec3::Y * 0.125;
        d.stand_on(&points);
        (0..120 * 8).for_each(|_| d.step(&world, 1.0 / 120.0));
        let mut high: Vec<f32> = points.iter().map(|p| (d.pos + d.rot * *p).y).collect();
        high.sort_by(f32::total_cmp);
        println!("{k}: {high:.3?} {}", d.sleeping);
        assert!(d.sleeping && high[0] > -0.02 && high[2] < 0.03, "{k}: {high:?} after {:?}", d.ang);
    }
}

#[test]
fn bench_120hz_crash_and_pairs_release() {
    use std::hint::black_box;
    use std::time::Instant;

    let w = TestWorld::flat();
    let mut a = Vehicle::from_parts(saloon(), Vec3::ZERO, std::f32::consts::FRAC_PI_2, &w);
    let mut b = Vehicle::from_parts(saloon(), Vec3::new(4.4, 0.0, 0.0), 0.0, &w);
    (a.occupied, b.occupied) = (true, true);
    a.vel = a.forward() * 15.0;
    rolling(&mut a);

    let mut snap_a = None;
    let mut snap_b = None;
    let crash_start = Instant::now();
    for _ in 0..60 {
        a.step_120hz(&VehicleInput::default(), &w);
        b.step_120hz(&VehicleInput::default(), &w);
        collide_cars(&mut a, &mut b);
        if snap_a.is_none() && a.crashing() && b.crashing() {
            snap_a = Some(a.clone());
            snap_b = Some(b.clone());
        }
    }
    let crash_ms = crash_start.elapsed().as_secs_f64() * 1e3;

    let sa = snap_a.expect("cars crashed");
    let sb = snap_b.expect("cars crashed");
    let wa = &sa.shell().expect("shell").wreck;
    let wb = &sb.shell().expect("shell").wreck;
    let turns = [[Vec3::ZERO; 4]; 2];
    let mut scratch = PairScratch::default();
    pairs_into(wa, wb, [&turns[0], &turns[1]], 1.0, &mut scratch);
    let iters = if cfg!(debug_assertions) { 50 } else { 2000 };
    let t0 = Instant::now();
    let mut count = 0usize;
    for _ in 0..iters {
        pairs_into(
            black_box(wa),
            black_box(wb),
            black_box([&turns[0], &turns[1]]),
            black_box(1.0),
            &mut scratch,
        );
        count += black_box(scratch.pairs.len());
    }
    let us_pairs = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
    eprintln!(
        "[BENCH vehicle::shell] 60tick_120hz_crash={crash_ms:.2} ms, pairs={us_pairs:.2} us/call, total_pairs={count}"
    );
    assert!(count > 0);
}

#[test]
fn pairs_handles_200m_outlier_and_nan_nodes_without_oom_or_panic() {
    let w = TestWorld::flat();
    let mut a = Vehicle::from_parts(saloon(), Vec3::ZERO, std::f32::consts::FRAC_PI_2, &w);
    let mut b = Vehicle::from_parts(saloon(), Vec3::new(4.4, 0.0, 0.0), 0.0, &w);
    (a.occupied, b.occupied) = (true, true);
    a.vel = a.forward() * 15.0;
    rolling(&mut a);
    for _ in 0..20 {
        a.step_120hz(&VehicleInput::default(), &w);
        b.step_120hz(&VehicleInput::default(), &w);
        collide_cars(&mut a, &mut b);
        if a.crashing() && b.crashing() {
            break;
        }
    }
    let mut wa = a.shell().expect("shell").wreck.clone();
    let mut wb = b.shell().expect("shell").wreck.clone();
    let turns = [[Vec3::ZERO; 4]; 2];
    let baseline = pairs(&wa, &wb, [&turns[0], &turns[1]], 1.0);
    assert!(!baseline.is_empty());

    // Inject a 200 m outlier node on both wrecks (would have allocated >1 GB of Vec<Vec<u32>>)
    // plus a NaN node (would have overflowed i32 cell bounds).
    wa.at[0] = Vec3::new(200.0, 200.0, 200.0);
    wb.at[0] = Vec3::new(200.0, 200.0, 200.0);
    wa.at[1] = Vec3::splat(f32::NAN);
    wb.at[1] = Vec3::splat(f32::INFINITY);

    let mut scratch = PairScratch::default();
    pairs_into(&wa, &wb, [&turns[0], &turns[1]], 1.0, &mut scratch);
    assert!(!scratch.pairs.is_empty(), "valid overlapping nodes still produce contact pairs");
    assert!(
        scratch.pairs.iter().all(|p| p.a != 1 && p.b != 1 && p.near.is_finite() && p.runs.is_finite()),
        "NaN/INF nodes must be skipped cleanly"
    );
}

#[test]
fn pairs_handles_extreme_1e30_outliers_on_both_wrecks_without_overflow() {
    let w = TestWorld::flat();
    let mut a = Vehicle::from_parts(saloon(), Vec3::ZERO, std::f32::consts::FRAC_PI_2, &w);
    let mut b = Vehicle::from_parts(saloon(), Vec3::new(4.4, 0.0, 0.0), 0.0, &w);
    (a.occupied, b.occupied) = (true, true);
    a.vel = a.forward() * 15.0;
    rolling(&mut a);
    for _ in 0..20 {
        a.step_120hz(&VehicleInput::default(), &w);
        b.step_120hz(&VehicleInput::default(), &w);
        collide_cars(&mut a, &mut b);
        if a.crashing() && b.crashing() {
            break;
        }
    }
    let mut wa = a.shell().expect("shell").wreck.clone();
    let mut wb = b.shell().expect("shell").wreck.clone();
    let turns = [[Vec3::ZERO; 4]; 2];
    let baseline = pairs(&wa, &wb, [&turns[0], &turns[1]], 1.0);
    assert!(!baseline.is_empty());

    // Inject +-1e30 outliers on both wrecks alongside the overlapping crash: must not saturate
    // to i32::MAX/MIN or panic on k.x +- 1 in the dense grid path, and must keep valid pairs.
    wa.at[0] = Vec3::splat(1e30);
    wb.at[0] = Vec3::splat(1e30);
    wa.at[1] = Vec3::splat(-1e30);
    wb.at[1] = Vec3::splat(-1e30);

    let mut scratch = PairScratch::default();
    pairs_into(&wa, &wb, [&turns[0], &turns[1]], 1.0, &mut scratch);
    assert!(!scratch.pairs.is_empty(), "valid overlapping nodes must still collide");
    assert!(scratch.pairs.iter().all(|p| p.near.is_finite() && p.runs.is_finite()));
}
