//! Photographs of one of the cast playing basketball: nothing is posed, they
//! dribble, shoot and fetch by themselves until the moment asked for.
//!
//! `hoops_stills OUT.ppm NAME SECONDS W H RAYS DEGREES HEIGHT FIELD EYE BACK CLOTH`;
//! with 0 rays it prints what happens when.
use bevy_math::{Mat4, Quat, Vec3};
use foreplay_motion::ball::{Ball, Hoop, Touch};
use foreplay_motion::hoops::Practice;
use foreplay_motion::own::Style;
use foreplay_people::PoseSpec;
use foreplay_people::mover::{MotionLibrary, Mover};
use foreplay_people::playing::Player;
use foreplay_showcase::play::people::GamePerson;
use foreplay_showcase::play::things::{basket, basketball, rough};
use std::f32::consts::PI;

#[path = "common/photo.rs"]
mod photo;
#[path = "common/set.rs"]
mod set;
#[path = "common/wear.rs"]
mod wear;
use photo::{Camera, Scene, Stuff, noise};
use set::*;
use wear::Clothes;

/// Where they start, from under the ring.
const START: Vec3 = v(0.5, 0.0, 5.0);
const DT: f32 = 1.0 / 60.0;

/// An old outdoor court: coated asphalt with its stones, worn lines, cracks
/// and hollows. The ring is over the origin and the court lies towards +Z.
fn court(s: &mut Set, near: Vec3) {
    let line = |x: f32, z: f32| {
        let half = 0.025;
        let on = |d: f32| d.abs() - half;
        let throw = Hoop::FREE_THROW;
        let lane = if z > -1.6 && z < throw + half { on(x.abs() - 2.44) } else { 1.0 };
        let free = if x.abs() < 2.44 { on(z - throw) } else { 1.0 };
        let ring = if z > throw { on(v(x, 0.0, z - throw).length() - 1.83) } else { 1.0 };
        let base = on(z + 1.6);
        let far = if z > 0.0 { on(v(x, 0.0, z).length() - 7.24) } else { 1.0 };
        lane.min(free).min(ring).min(base).min(far)
    };
    let mut patch = |lo: [f32; 2], hi: [f32; 2], step: f32, hole: Option<([f32; 2], [f32; 2])>| {
        let (cols, rows) = (((hi[0] - lo[0]) / step) as usize + 1, ((hi[1] - lo[1]) / step) as usize + 1);
        let all: Vec<(Vec3, Vec3)> = (0..rows * cols)
            .map(|i| {
                let p = v(lo[0] + (i % cols) as f32 * step, 0.0, lo[1] + (i / cols) as f32 * step);
                let stones = noise(p * 130.0);
                let hollow = rough(p * 0.8);
                let crack = (rough(p * 1.1 + v(7.0, 0.0, 3.0)) + 0.35 * rough(p * 6.0)).abs();
                let crack = (1.0 - crack / 0.006).clamp(0.0, 1.0) * f32::from(noise(p * 0.45) > 0.52);
                let y = 0.0022 * (stones - 1.0) + 0.004 * (hollow - 0.4) - 0.006 * crack;
                // The coat has gone where most feet were.
                let worn = (rough(p * 2.3) + 0.5 * (stones - 0.5) + 0.25).clamp(0.0, 1.0);
                let lane = p.x.abs() < 2.44 && p.z > -1.6 && p.z < Hoop::FREE_THROW;
                let coat = if lane { v(0.150, 0.060, 0.045) } else { v(0.050, 0.088, 0.085) };
                let tar = v(0.085, 0.080, 0.074) * (0.6 + 0.8 * stones);
                let mut c = coat.lerp(tar, 0.25 + 0.55 * worn) * (0.85 + 0.3 * noise(p * 0.7));
                let paint = (-line(p.x, p.z) / 0.004).clamp(0.0, 1.0) * f32::from(stones + rough(p * 9.0) > 0.24);
                c = c.lerp(v(0.62, 0.60, 0.55), 0.85 * paint);
                let y = if hole.is_some_and(|(a, b)| p.x > a[0] && p.x < b[0] && p.z > a[1] && p.z < b[1]) { y - 0.02 } else { y };
                (p + Vec3::Y * y, c * (1.0 - 0.8 * crack))
            })
            .collect();
        s.painted(rows, cols, false, &all, Stuff::Solid { rough: 0.85, coat: 0.3 });
    };
    let (lo, hi) = ([near.x - 2.2, near.z - 2.2], [near.x + 2.2, near.z + 2.2]);
    patch([-11.0, -7.0], [11.0, 13.0], 0.025, Some(([lo[0] + 0.05, lo[1] + 0.05], [hi[0] - 0.05, hi[1] - 0.05])));
    patch(lo, hi, 0.005, None);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |i: usize, or: &str| args.get(i).cloned().unwrap_or(or.into());
    let num = |i: usize, or: f32| args.get(i).and_then(|a| a.parse().ok()).unwrap_or(or);
    let t = num(3, 4.0);
    let (w, h, rays) = (num(4, 400.0) as usize, num(5, 500.0) as usize, num(6, 0.0) as u32);
    let mut one = GamePerson::named_in(&arg(2, "Zuri"), 60_000, |o| *o = o.base_body()).expect("nobody of that name");

    let library = MotionLibrary::own(&Style::relaxed());
    let mut player = Player::new(&one.person, 0.95, 5).expect("hands");
    let hoop = Hoop::new(Vec3::ZERO, 0.0);
    let mut go = Practice::new(START, PI, 5);
    let mut legs = Mover::new(&library, &one.person, go.at.to_array(), go.yaw).unwrap();
    let mut now = Ball::at(go.at + v(0.0, 1.1, -0.35));
    player.hooper.give();

    let man = one.person.recipe.sex > 0.5;
    let set = [
        (if man { "muscle tank" } else { "tank top" }, Some(if man { [0.055, 0.060, 0.070] } else { [0.080, 0.030, 0.034] })),
        ("shorts", Some([0.022, 0.024, 0.030])),
    ];
    let mut clothes: Option<Clothes> = None;
    let mut spec = PoseSpec::default();
    for i in 0..=(t / DT) as usize {
        let want = go.step(DT, &player.hooper, &now, &hoop);
        legs.follow(go.at.to_array(), go.yaw, go.velocity.to_array(), DT);
        let touch = player.step(DT, (go.at, go.yaw, go.velocity), Some(&legs), want, &mut now, true, Some(&hoop));
        if rays == 0 {
            if i % 12 == 0 || player.now().shot || touch.contains(Touch::NET) {
                println!("{:.2} {want:?} at {:.2} ball {:.2} {:?}{}", i as f32 * DT, player.hooper.place().unwrap(), now.at, player.now().touches, if player.now().shot { " SHOT" } else if touch.contains(Touch::NET) { " IN" } else { "" });
            }
            continue;
        }
        spec = player.pose(&one.person);
        let skin = one.person.pose(&spec).unwrap();
        match &mut clothes {
            Some(c) => c.step(&skin, DT),
            None => clothes = Some(Clothes::new(&one.person, &set, "runners", &spec, 0.02)),
        }
    }
    let Some(mut clothes) = clothes else {
        return;
    };
    let mut skin = one.person.pose(&spec).unwrap();
    clothes.finer(&skin);
    let worn = clothes.draw(&one.person, &spec, &mut skin);
    let (at, turn) = player.skull();
    one.let_hair_fall(turn);

    let mut s = Set { scene: Scene::default() };
    s.person(&one.draws(&skin, at, turn, Mat4::IDENTITY));
    for c in &worn {
        let n = foreplay_drape::trim::normals(&c.at, &c.tris);
        let look = Stuff::Solid { rough: c.rough, coat: c.coat };
        let dye: Vec<Vec3> = c.at.iter().map(|p| c.colour * (0.93 + 0.14 * noise(*p * 90.0))).collect();
        s.scene.add(&c.at, &n, &dye, c.tris.iter().copied(), |_| look);
    }
    let first = s.scene_len();
    basketball(&mut s, 260);
    s.scene.place(first, now.at, now.turn);
    let here = player.hooper.place().unwrap();
    court(&mut s, here);
    basket(&mut s, 200.0);
    // Walled in, as courts between houses are.
    let brick = v(0.30, 0.15, 0.10);
    s.wall(v(0.0, 0.0, -6.0), Vec3::X, 20.0, 3.4, brick);
    s.wall(v(9.6, 0.0, 3.0), Vec3::Z, 18.6, 2.9, brick * 0.9);
    s.scene.sky = [v(0.62, 0.72, 0.86), v(0.22, 0.38, 0.72)];
    // Late sun from the side.
    let way = num(7, 150.0).to_radians();
    let (sin, cos) = way.sin_cos();
    let sun = Quat::from_rotation_y(-0.9) * v(sin, 0.0, cos) + Vec3::Y * 0.75;
    s.scene.sun = Some((sun.normalize(), v(5.2, 4.4, 3.4), 0.02));
    let look = here.with_y(num(8, 1.0));
    let eye = look + v(sin, 0.0, cos) * num(11, 4.6) + Vec3::Y * num(10, 0.3);
    s.scene.ready();
    let camera = Camera { eye, target: look, fov: num(9, 0.50), lens: 0.010 };
    let bytes = s.scene.photograph(&camera, w, h, rays, 0.75);
    let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
    out.extend(bytes);
    std::fs::write(arg(1, "/tmp/hoops.ppm"), out).unwrap();
}
