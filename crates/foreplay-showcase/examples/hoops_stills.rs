//! Photographs of one of the cast playing basketball: nothing is posed, they
//! dribble, shoot and fetch by themselves until the moment asked for.
//!
//! `hoops_stills OUT.ppm NAME SECONDS W H RAYS DEGREES HEIGHT FIELD EYE BACK CLOTH`;
//! with 0 rays it prints what happens when.
use bevy_math::{Mat4, Quat, Vec3};
use foreplay_motion::ball::{Ball, Hoop, RADIUS, Touch};
use foreplay_motion::hoops::Practice;
use foreplay_motion::own::Style;
use foreplay_people::PoseSpec;
use foreplay_people::mover::{MotionLibrary, Mover};
use foreplay_people::playing::Player;
use foreplay_showcase::play::people::GamePerson;
use std::f32::consts::{PI, TAU};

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

const fn matt(rough: f32) -> Stuff {
    Stuff::Solid { rough, coat: 0.3 }
}

/// Smooth noise in a few sizes, from -1 to 1.
fn rough(p: Vec3) -> f32 {
    (0..4).map(|i| (noise(p * (1 << i) as f32) - 0.5) / (1 << i) as f32).sum::<f32>()
}

/// Leather with pebbles, and seams that are deeper and darker.
fn ball(s: &mut Set, ball: &Ball) {
    let (rows, cols) = (260usize, 520usize);
    let look = |r: usize, c: usize| {
        let (a, b) = (r as f32 / (rows - 1) as f32 * PI, c as f32 / cols as f32 * TAU);
        let d = v(a.sin() * b.sin(), a.cos(), a.sin() * b.cos());
        // Two great circles, and a curve on either side.
        let bow = (d.x.abs() - 0.62 - 0.17 * (1.0 - 2.0 * d.z * d.z)).abs();
        let seam = d.y.abs().min(d.x.abs()).min(bow) * RADIUS;
        let deep = (1.0 - (seam / 0.0034).powi(2)).clamp(0.0, 1.0);
        let pebble = noise(d * 62.0) - 0.5;
        let at = d * (RADIUS - 0.0016 * deep + 0.0005 * pebble * (1.0 - deep));
        let worn = 0.86 + 0.28 * noise(d * 5.0) + 0.12 * pebble;
        let hide = v(0.33, 0.105, 0.032) * worn;
        (ball.at + ball.turn * at, hide.lerp(v(0.012, 0.010, 0.009), (deep * 1.6).min(1.0)))
    };
    let all: Vec<(Vec3, Vec3)> = (0..rows * cols).map(|i| look(i / cols, i % cols)).collect();
    painted(s, rows, cols, true, &all, matt(0.5));
}

/// Rows of points with a colour each.
fn painted(s: &mut Set, rows: usize, cols: usize, round: bool, all: &[(Vec3, Vec3)], stuff: Stuff) {
    let mut tris = vec![];
    for r in 0..rows as u32 - 1 {
        for c in 0..if round { cols } else { cols - 1 } as u32 {
            let (n, w) = ((c + 1) % cols as u32, cols as u32);
            let [a, b, d, e] = [r * w + c, r * w + n, (r + 1) * w + c, (r + 1) * w + n];
            tris.extend([[a, d, b], [b, d, e]]);
        }
    }
    let at: Vec<Vec3> = all.iter().map(|a| a.0).collect();
    let dye: Vec<Vec3> = all.iter().map(|a| a.1).collect();
    let n = foreplay_drape::trim::normals(&at, &tris);
    s.scene.add(&at, &n, &dye, tris.into_iter(), |_| stuff);
}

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
        painted(s, rows, cols, false, &all, matt(0.85));
    };
    let (lo, hi) = ([near.x - 2.2, near.z - 2.2], [near.x + 2.2, near.z + 2.2]);
    patch([-11.0, -7.0], [11.0, 13.0], 0.025, Some(([lo[0] + 0.05, lo[1] + 0.05], [hi[0] - 0.05, hi[1] - 0.05])));
    patch(lo, hi, 0.005, None);
}

/// Board, ring, net and the post that carries them.
fn basket(s: &mut Set, hoop: &Hoop) {
    let (paint, side) = (v(0.30, 0.055, 0.02), Vec3::Y.cross(hoop.out));
    let iron = matt(0.45);
    let ring: Vec<Vec3> = (0..=72).map(|i| i as f32 / 72.0 * TAU).map(|a| hoop.rim + (side * a.sin() + hoop.out * a.cos()) * Hoop::RING).collect();
    s.pipe(&ring, Hoop::BAR, paint, iron);
    let face = hoop.rim - hoop.out * Hoop::BOARD;
    for x in [-0.09, 0.09] {
        s.pipe(&[face + side * x, hoop.rim + side * x * 1.6 - hoop.out * (Hoop::RING - 0.02)], 0.008, paint, iron);
        s.pipe(&[face + side * x - Vec3::Y * 0.12, hoop.rim + side * x * 2.0 - hoop.out * (Hoop::RING - 0.04) - Vec3::Y * 0.008], 0.007, paint, iron);
    }
    // The board: painted steel, scuffed round the square.
    let [w, h] = Hoop::BOARD_HALF;
    let middle = face + Vec3::Y * Hoop::BOARD_UP;
    let (cols, rows) = (367, 215);
    let all: Vec<(Vec3, Vec3)> = (0..rows * cols)
        .map(|i| {
            let (x, y) = ((i % cols) as f32 / (cols - 1) as f32 * 2.0 - 1.0, (i / cols) as f32 / (rows - 1) as f32 * 2.0 - 1.0);
            let (x, y) = (x * w, y * h);
            let edge = (w - x.abs()).min(h - y.abs());
            let square = {
                let (a, b) = (x.abs() - 0.305, (y + Hoop::BOARD_UP - 0.2286).abs() - 0.2286);
                a.max(b)
            };
            let p = v(x, y, 0.0);
            let dirt = 0.75 + 0.35 * noise(p * 3.0) + 0.25 * rough(p * 14.0);
            let lines = edge < 0.05 || (-0.05..0.0).contains(&square);
            let c = if lines { v(0.20, 0.045, 0.02) } else { v(0.62, 0.60, 0.55) } * dirt;
            let round = 0.012 * (1.0 - (edge / 0.012).min(1.0)).powi(2);
            (middle + side * x + Vec3::Y * y - hoop.out * (round + 0.0012 * rough(p * 4.0)), c)
        })
        .collect();
    painted(s, rows, cols, false, &all, matt(0.5));
    let first = s.scene_len();
    s.block(v(-w, -h, -0.03), v(w, h, -0.011), 0.008, v(0.25, 0.25, 0.24), iron);
    s.scene.place(first, middle, Quat::from_rotation_arc(Vec3::Z, hoop.out));
    // The post stands back from the court.
    let foot = (hoop.rim - hoop.out * 1.75).with_y(0.0);
    let steel = v(0.055, 0.075, 0.070);
    s.pipe(&[foot, foot + Vec3::Y * 1.5, foot + v(0.004, 3.0, 0.0), foot + Vec3::Y * 3.35], 0.057, steel, iron);
    for y in [0.12, 0.62] {
        s.pipe(&[foot + Vec3::Y * (3.25 - (0.62 - y) * 0.9), middle - hoop.out * 0.03 + Vec3::Y * (y - 0.35)], 0.03, steel, iron);
    }
    // Twelve loops of cord, knotted crosswise, narrower further down.
    let knot = |row: usize, k: f32| {
        let (y, r) = [(0.012, 0.228), (0.10, 0.212), (0.19, 0.188), (0.28, 0.172), (0.36, 0.168), (0.43, 0.176)][row];
        let a = (k + if row % 2 == 1 { 0.5 } else { 0.0 }) / 12.0 * TAU;
        let own = v(noise(v(k, row as f32, 1.0)) - 0.5, noise(v(k, row as f32, 5.0)) - 0.5, noise(v(k, row as f32, 9.0)) - 0.5) * 0.016;
        hoop.rim - Vec3::Y * y + (side * a.sin() + hoop.out * a.cos()) * r + if row > 0 { own } else { Vec3::ZERO }
    };
    for k in 0..12 {
        for row in 0..5 {
            for step in [0.0, 1.0] {
                let shift = if row % 2 == 0 { -step } else { step };
                let (a, b) = (knot(row, k as f32), knot(row + 1, (k as f32 + shift).rem_euclid(12.0)));
                let sag = a.lerp(b, 0.5) + (hoop.rim.with_y(a.y) - a) * 0.02 - Vec3::Y * 0.004;
                s.pipe(&[a, a.lerp(sag, 0.6), sag, sag.lerp(b, 0.4), b], 0.0028, v(0.60, 0.58, 0.53), matt(0.9));
            }
        }
    }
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
    ball(&mut s, &now);
    let here = player.hooper.place().unwrap();
    court(&mut s, here);
    basket(&mut s, &hoop);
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
