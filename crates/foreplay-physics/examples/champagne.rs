//! A tower of full champagne glasses on the hood of a car driven over staggered ramps.
//!
//! The car is the real [`Vehicle`] on its own suspension; the glasses are rigid bodies stacked on
//! a board and held there by friction alone; the wine is a sloshing bob in each glass that spills
//! what goes over the rim. Writes where everything is, frame by frame, for `crumple ride`.
//!
//! ```text
//! cargo run --release -p foreplay-physics --example champagne -- OUT.txt [active|springs] [M/S]
//! ```

use bevy_math::{Quat, Vec2, Vec3};
use foreplay_crumple::live::Pattern;
use foreplay_gameplay::vehicle::{Vehicle, VehicleInput};
use foreplay_gameplay::{Surface, WaterSample, WorldQuery};
use rapier3d::prelude as r3d;
use std::error::Error;
use std::fmt::Write as _;
use std::sync::Arc;

const SIM_DT: f32 = 1.0 / 120.0;
const FPS: usize = 24;
/// Rubber ramps, one wheelbase apart on each side, the right-hand row half a step behind.
const RAMP: Vec3 = Vec3::new(0.75, 0.070, 0.90);
const STEP: f32 = 3.35;
const FIRST: f32 = 24.0;
const RAMPS: usize = 14;
/// Coupe: how tall, the rim, where the bowl starts, the foot.
const TALL: f32 = 0.118;
const RIM: f32 = 0.046;
const BOWL: f32 = 0.076;
const FOOT: f32 = 0.034;
const TIERS: usize = 5;
/// The board: middle ahead of the front axle, half its size, its top above the road.
const BOARD: Vec3 = Vec3::new(0.29, 0.05, 0.27);

struct Road;

fn ramps() -> impl Iterator<Item = Vec2> {
    (0..RAMPS).map(|i| Vec2::new(if i % 2 == 0 { 0.87 } else { -0.87 }, FIRST + 0.5 * STEP * i as f32))
}

impl WorldQuery for Road {
    fn height(&self, x: f32, z: f32) -> f32 {
        ramps().fold(0.0, |h, r| {
            let v = ((z - r.y) / (0.5 * RAMP.z)).abs();
            if v < 1.0 && (x - r.x).abs() < 0.5 * RAMP.x { h.max(RAMP.y * (1.0 - v.powf(1.6)).max(0.0) + 0.006) } else { h }
        })
    }
    fn surface(&self, _: f32, _: f32) -> Surface {
        Surface::Asphalt
    }
    fn water(&self, _: f32, _: f32, _: f32) -> Option<WaterSample> {
        None
    }
    fn blocked(&self, _: Vec3, _: f32) -> bool {
        false
    }
    fn push_out(&self, _: Vec3, _: f32) -> Vec2 {
        Vec2::ZERO
    }
}

/// Small numbers that look random and are the same every time.
struct Dice(u32);

impl Dice {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.0 >> 8) as f32 / 16_777_216.0 - 0.5
    }
    fn dir(&mut self) -> Vec3 {
        Vec3::new(self.next(), self.next(), self.next()) * 2.0
    }
}

struct Glass {
    body: r3d::RigidBodyHandle,
    was: Vec3,
    /// Slope of the wine in the glass's own frame, and its rate.
    tilt: Vec2,
    rate: Vec2,
    /// Depth of wine above the bottom of the bowl (m).
    depth: f32,
    whole: bool,
}

/// Wine in the air, or splinters: place, speed, size, and turn for splinters.
struct Bit {
    at: Vec3,
    v: Vec3,
    size: f32,
    glass: bool,
}

/// Share of the bowl that is full at `depth`; it widens as it goes up.
fn wine(depth: f32) -> f32 {
    (depth / (TALL - BOWL)).clamp(0.0, 1.0).powi(2)
}

fn main() -> Result<(), Box<dyn Error>> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let out = a.first().ok_or("say where to write")?;
    let active = a.get(1).is_none_or(|s| s == "active");
    let speed: f32 = a.get(2).map_or(Ok(5.0), |s| s.parse())?;
    let car = foreplay_crumple::CARS.iter().find(|c| c.name == "cashmere").ok_or("no such car")?;
    let pattern = Arc::new(Pattern::new(car));
    let mut car = Vehicle::from_parts(pattern.clone(), Vec3::ZERO, 0.0, &Road);
    car.occupied = true;
    if !active {
        car.level = None;
    }
    let origin = car.shell().ok_or("no shell")?.origin();
    for _ in 0..480 {
        car.step_120hz(&VehicleInput::default(), &Road);
    }

    let mut w = r3d::PhysicsWorld::new();
    let sub = 8;
    w.integration_parameters.dt = SIM_DT / sub as f32;
    w.gravity = Vec3::Y * -9.81;
    w.insert_collider(r3d::ColliderBuilder::cuboid(400.0, 0.5, 400.0).translation(Vec3::Y * -0.5).friction(0.6), None);
    let pose = |c: &Vehicle| r3d::Pose::from_parts(c.pos - c.rot * origin, c.rot);
    let hull = w.insert_body(r3d::RigidBodyBuilder::kinematic_position_based().pose(pose(&car)));
    for p in pattern.parts.iter().filter(|p| ["hood", "windscreen", "front wing left", "front wing right", "front bumper cover", "roof"].contains(&p.name.as_str())) {
        // a curved panel as strips, each its own hull
        let points = &pattern.skin.points[p.points.start as usize..p.points.end as usize];
        for k in 0..8 {
            for side in [-1.0f32, 1.0] {
                let (lo, hi) = points.iter().fold((f32::MAX, f32::MIN), |(l, h), p| (l.min(p.z), h.max(p.z)));
                let (from, to) = (lo + (hi - lo) * k as f32 / 8.0, lo + (hi - lo) * (k + 1) as f32 / 8.0);
                let strip: Vec<Vec3> = points.iter().copied().filter(|p| p.z >= from - 0.01 && p.z <= to + 0.01 && p.x * side > -0.01).collect();
                if strip.len() > 6 && let Some(c) = r3d::ColliderBuilder::convex_hull(&strip) {
                    w.insert_collider(c.friction(0.25), Some(hull));
                }
            }
        }
    }
    // the board lies level on the hood
    let hood = pattern.parts.iter().find(|p| p.name == "hood").ok_or("no hood")?;
    let top = pattern.skin.points[hood.points.start as usize..hood.points.end as usize].iter().filter(|p| p.x.abs() < BOARD.x && (p.z - 0.12).abs() < BOARD.z).map(|p| p.y).fold(0.0, f32::max) + 0.012;
    let board = Vec3::new(0.0, top - BOARD.y, 0.12);
    w.insert_collider(r3d::ColliderBuilder::cuboid(BOARD.x, BOARD.y, BOARD.z).translation(board).friction(0.45), Some(hull));

    let mut glasses = vec![];
    let at = pose(&car);
    for tier in 0..TIERS {
        let n = TIERS - tier;
        for i in 0..n * n {
            let mid = 0.5 * (n as f32 - 1.0);
            let p = Vec3::new(((i % n) as f32 - mid) * (2.0 * RIM + 0.001), top + tier as f32 * (TALL + 0.0002) + 0.0004, 0.12 + ((i / n) as f32 - mid) * (2.0 * RIM + 0.001));
            let body = w.insert_body(r3d::RigidBodyBuilder::dynamic().pose(r3d::Pose::from_parts(at.translation + at.rotation * p, at.rotation)).ccd_enabled(false));
            let cyl = |h: f32, r: f32, y: f32, kg: f32| r3d::ColliderBuilder::cylinder(0.5 * h, r).translation(Vec3::Y * (y + 0.5 * h)).mass(kg).friction(0.35).restitution(0.05);
            w.insert_collider(cyl(0.006, FOOT, 0.0, 0.055), Some(body));
            w.insert_collider(cyl(BOWL - 0.006, 0.005, 0.006, 0.02), Some(body));
            // the bowl and what is in it
            w.insert_collider(cyl(0.5 * (TALL - BOWL), 0.032, BOWL, 0.06), Some(body));
            w.insert_collider(cyl(0.5 * (TALL - BOWL), RIM, 0.5 * (TALL + BOWL), 0.14), Some(body));
            glasses.push(Glass { body, was: Vec3::ZERO, tilt: Vec2::ZERO, rate: Vec2::ZERO, depth: 0.031, whole: true });
        }
    }

    let mut text = String::new();
    writeln!(text, "car {} {active}", pattern.name)?;
    for r in ramps() {
        writeln!(text, "ramp {} {} {} {} {}", r.x, r.y, RAMP.x, RAMP.y, RAMP.z)?;
    }
    writeln!(text, "board {} {} {} {} {} {}", board.x, board.y, board.z, BOARD.x, BOARD.y, BOARD.z)?;
    let (mut bits, mut dice, mut spilled) = (Vec::<Bit>::new(), Dice(7), 0.0f32);
    let (mut tick, mut frame, mut lean, mut dip) = (0usize, 0usize, 0.0f32, 0.0f32);
    let full = glasses.len() as f32 * wine(0.031);
    let start = FIRST - 7.0;
    let mut from = None;
    while car.pos.z < FIRST + STEP * 0.5 * (RAMPS as f32 + 1.0) && tick < 120 * 60 {
        // a second to settle, then off gently
        let t = tick as f32 * SIM_DT;
        let want = speed * ((t - 1.0) / 7.0).clamp(0.0, 1.0);
        let throttle = if t < 1.0 { 0.0 } else { (0.02 + 0.10 * (want - car.forward_speed())).clamp(0.0, 0.3) };
        let before = pose(&car);
        car.step_120hz(&VehicleInput { throttle, ..Default::default() }, &Road);
        let after = pose(&car);
        for k in 1..=sub {
            let s = k as f32 / sub as f32;
            w.bodies[hull].set_next_kinematic_position(r3d::Pose::from_parts(before.translation.lerp(after.translation, s), before.rotation.slerp(after.rotation, s)));
            w.step();
        }
        for g in glasses.iter_mut().filter(|g| g.whole) {
            let b = &w.bodies[g.body];
            let (at, q, v) = (b.translation(), *b.rotation(), b.linvel());
            let pull = q.inverse() * ((v - g.was) / SIM_DT + Vec3::Y * 9.81);
            g.was = v;
            // first slosh of a coupe: a bob that hangs along the pull
            let w2 = 1.841 / RIM * (1.841f32 * 0.031 / RIM).tanh();
            let down = pull.y.clamp(-30.0, 30.0);
            for _ in 0..4 {
                let acc = -w2 * (down * g.tilt + Vec2::new(pull.x, pull.z).clamp_length_max(40.0)) - 2.0 * 0.04 * (w2 * 9.81).sqrt() * g.rate;
                g.rate += acc * SIM_DT * 0.25;
                g.tilt = (g.tilt + g.rate * SIM_DT * 0.25).clamp_length_max(4.0);
            }
            let up = (q * Vec3::Y).y;
            let room = if up < 0.05 { 0.0 } else { (TALL - BOWL - RIM * g.tilt.length()).max(0.0) };
            if tick > 60 && g.depth > room {
                let lost = wine(g.depth) - wine(room);
                spilled += lost;
                g.depth = room;
                let side = g.tilt.normalize_or(Vec2::X);
                for _ in 0..(lost * 60.0).ceil() as usize {
                    let rim = at + q * (Vec3::new(side.x * RIM, TALL, side.y * RIM) + dice.dir() * 0.012);
                    let size = 0.0035 + 0.0025 * dice.next().abs();
                    bits.push(Bit { at: rim, v: v + dice.dir() * 0.35 + q * Vec3::new(side.x, 0.4, side.y) * 0.3, size, glass: false });
                }
            }
            if at.y < 0.13 && v.length() > 1.0 && at.y < TALL {
                g.whole = false;
                for _ in 0..26 {
                    let size = 0.006 + 0.022 * dice.next().abs();
                    bits.push(Bit { at: at + dice.dir() * 0.03, v: v * 0.7 + dice.dir() * 0.9 + Vec3::Y * 0.8, size, glass: true });
                }
                w.bodies[g.body].set_enabled(false);
            }
        }
        for b in &mut bits {
            b.v.y -= 9.81 * SIM_DT;
            b.at += b.v * SIM_DT;
            if b.at.y < 0.004 {
                b.at.y = 0.004;
                b.v = if b.glass { Vec3::new(b.v.x * 0.80, -0.25 * b.v.y, b.v.z * 0.80) } else { Vec3::ZERO };
            }
        }
        tick += 1;
        if car.pos.z < start {
            continue;
        }
        lean = lean.max((car.rot * Vec3::X).y.asin().abs().to_degrees());
        dip = dip.max(car.forward().y.asin().abs().to_degrees());
        let from = *from.get_or_insert(tick);
        if (tick - from) * FPS < frame * 120 {
            continue;
        }
        frame += 1;
        let line = |text: &mut String, k: &str, p: Vec3, q: Quat| write!(text, "{k} {:.5} {:.5} {:.5} {:.6} {:.6} {:.6} {:.6}", p.x, p.y, p.z, q.x, q.y, q.z, q.w);
        writeln!(text, "frame {:.4}", car.forward_speed())?;
        line(&mut text, "body", after.translation, after.rotation)?;
        text.push('\n');
        for wheel in &car.wheels {
            line(&mut text, "wheel", wheel.hub, car.rot * Quat::from_rotation_y(-wheel.steer) * Quat::from_rotation_x(wheel.spin))?;
            text.push('\n');
        }
        for g in glasses.iter().filter(|g| g.whole) {
            let b = &w.bodies[g.body];
            line(&mut text, "glass", b.translation(), *b.rotation())?;
            writeln!(text, " {:.4} {:.4} {:.5}", g.tilt.x, g.tilt.y, g.depth)?;
        }
        for b in &bits {
            writeln!(text, "{} {:.4} {:.4} {:.4} {:.4}", if b.glass { "chip" } else { "drop" }, b.at.x, b.at.y, b.at.z, b.size)?;
        }
    }
    std::fs::write(out, text)?;
    let board = pose(&car);
    let left = glasses.iter().filter(|g| {
        let p = board.rotation.inverse() * (w.bodies[g.body].translation() - board.translation);
        g.whole && p.y > top - 0.02 && (w.bodies[g.body].rotation() * Vec3::Y).y > 0.95
    }).count();
    println!("{}: {frame} frames, {:.1} m/s, leans {lean:.2} and dips {dip:.2} degrees, {left} of {} glasses stand, {:.1}% of the wine spilled", if active { "active" } else { "springs" }, car.forward_speed(), glasses.len(), 100.0 * spilled / full);
    Ok(())
}
