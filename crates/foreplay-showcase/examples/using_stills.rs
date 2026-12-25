//! Somebody of the cast uses something: drinks at a fountain, sits at a bar,
//! has a smoke. Photographed on the processor.
//!
//!   cargo run --release -p foreplay-showcase --example using_stills -- OUT.ppm fountain|bar|smoke Selene TIME [WIDTH HEIGHT RAYS] [DEGREES] [HEIGHT_LOOKED_AT] [FIELD]
use bevy_math::{Mat4, Quat, Vec3};
use foreplay_motion::knacks;
use foreplay_motion::using::{Cue, Now, Using};
use foreplay_people::User;
use foreplay_showcase::play::people::GamePerson;
use foreplay_showcase::play::things::{self, BRASS, OAK, WALNUT};

#[path = "common/photo.rs"]
mod photo;
#[path = "common/set.rs"]
mod set;
#[path = "common/wear.rs"]
mod wear;
use set::*;
use wear::Clothes;
use photo::{Camera, Lamp, Scene, Stuff, noise};

fn room(s: &mut Set) {
    let coat = Stuff::Wood;
    // The floor in boards, the wall behind panelled.
    for i in -26..=26 {
        for k in 0..5 {
            let own = noise(v(i as f32 * 3.7, k as f32 * 8.1, 1.0));
            let (z, x) = (i as f32 * 0.14, (k as f32 - 2.5 + 0.7 * own) * 1.9);
            s.block(
                v(x, -0.03, z + 0.0015),
                v(x + 1.897, -0.0015 * own, z + 0.1385),
                0.003,
                OAK * (0.5 + 0.55 * own),
                Stuff::Wood,
            );
        }
    }
    s.block(
        v(-6.0, 0.0, -3.4),
        v(6.0, 3.2, -3.2),
        0.01,
        v(0.055, 0.115, 0.10),
        Stuff::Solid {
            rough: 0.55,
            coat: 0.8,
        },
    );
    for i in -8..=8 {
        let x = i as f32 * 0.62;
        s.block(
            v(x + 0.05, 0.22, -3.24),
            v(x + 0.57, 1.02, -3.17),
            0.016,
            WALNUT * 1.3,
            coat,
        );
    }
    s.block(
        v(-6.0, 1.08, -3.24),
        v(6.0, 1.15, -3.13),
        0.012,
        WALNUT * 1.5,
        coat,
    );
    s.block(
        v(-6.0, 0.0, -3.24),
        v(6.0, 0.17, -3.15),
        0.012,
        WALNUT * 1.5,
        coat,
    );
    // Lamps hang over the bar, and one lights the room.
    for x in [-1.25, 0.0, 1.25] {
        let at = v(x, 1.98, 0.62);
        s.turned(
            at,
            Quat::IDENTITY,
            [1.0; 2],
            &[
                (0.150, 0.0),
                (0.145, 0.045),
                (0.055, 0.135),
                (0.022, 0.16),
                (0.0, 0.165),
            ],
            0.03,
            BRASS,
            Stuff::Metal { rough: 0.25 },
        );
        s.pipe(
            &[at + Vec3::Y * 0.16, at + Vec3::Y * 1.2],
            0.004,
            v(0.02, 0.02, 0.02),
            Stuff::Solid {
                rough: 0.5,
                coat: 1.0,
            },
        );
        s.scene.lamps.push(Lamp {
            at: at + Vec3::Y * 0.012,
            u: Vec3::X * 0.07,
            v: Vec3::Z * 0.07,
            light: v(62.0, 40.0, 20.0),
        });
    }
    s.scene.lamps.push(Lamp {
        at: v(3.4, 1.9, 1.6),
        u: v(0.35, 0.0, -0.75),
        v: Vec3::Y * 0.85,
        light: v(2.3, 2.9, 3.7),
    });
    s.scene.lamps.push(Lamp {
        at: v(-1.0, 2.9, -1.9),
        u: Vec3::X * 0.9,
        v: Vec3::Z * 0.25,
        light: v(6.0, 4.0, 2.3),
    });
    s.scene.sky = [v(0.05, 0.042, 0.036), v(0.07, 0.055, 0.045)];
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |i: usize, or: &str| args.get(i).cloned().unwrap_or(or.into());
    let num = |i: usize, or: f32| args.get(i).and_then(|a| a.parse().ok()).unwrap_or(or);
    let what = arg(2, "fountain");
    let knack = match what.as_str() {
        "bar" => knacks::bar(1.07, 1),
        "smoke" => knacks::smoke_break(0.75),
        _ => knacks::drinking_fountain(0.97),
    };
    let t = num(4, 3.0);
    let (w, h, rays) = (
        num(5, 500.0) as usize,
        num(6, 625.0) as usize,
        num(7, 12.0) as u32,
    );
    let mut one = GamePerson::named_in(&arg(3, "Selene"), 60_000, |o| *o = o.base_body())
        .expect("nobody of that name");
    let mut user = User::new(&one.person).unwrap();
    let mut using = Using::new(&knack, user.able.clone(), 5);
    using.stay(30.0);
    let mut now = Now::default();
    // Sewn clothes, put on standing and worn all the way there.
    let calm = |c: [f32; 3]| Some(c);
    let man = one.person.recipe.sex > 0.5;
    let (set, shoes) = match what.as_str() {
        "bar" => (vec![("cords", calm([0.020, 0.018, 0.017])), ("sweatshirt", calm([0.24, 0.20, 0.155]))], "chelsea boots"),
        "smoke" => (vec![("jeans", calm([0.030, 0.042, 0.075])), ("fisherman sweater", calm([0.030, 0.034, 0.042]))], "work boots"),
        _ if man => (vec![("jeans", calm([0.030, 0.042, 0.075])), ("boxy t-shirt", calm([0.050, 0.075, 0.060]))], "court sneakers"),
        _ => (vec![("jeans", calm([0.030, 0.042, 0.075])), ("black t-shirt", calm([0.060, 0.030, 0.034]))], "court sneakers"),
    };
    using.at(0.0, &mut now);
    let clock = std::time::Instant::now();
    let mut clothes = Clothes::new(&one.person, &set, shoes, &user.pose(&now), num(14, 0.02));
    println!("dressed after {:.0} s", clock.elapsed().as_secs_f32());
    let (pace, dt) = (2.0, 1.0 / 60.0);
    let kept = arg(15, "");
    let there = !kept.is_empty() && clothes.again(&kept);
    for i in 1..=if there { 0.0 } else { t / (dt * pace) } as usize {
        using.at(i as f32 * dt * pace, &mut now);
        clothes.step(&one.person.pose(&user.pose(&now)).unwrap(), dt);
    }
    using.at(t, &mut now);
    let spec = user.pose(&now);
    let body = one.person.pose(&spec).unwrap();
    if !there {
        for _ in 0..25 {
            clothes.step(&body, dt);
        }
        clothes.finer(&body);
        if !kept.is_empty() {
            clothes.keep(&kept);
        }
    }
    println!("there after {:.0} s", clock.elapsed().as_secs_f32());
    for i in 0..60 {
        one.live(&user.face(&now), t - 1.0 + i as f32 / 60.0);
    }
    let mut skin = one.person.pose(&spec).unwrap();
    let worn = clothes.draw(&one.person, &spec, &mut skin);
    let (at, turn) = user.skull();
    one.let_hair_fall(turn);
    let mut s = Set {
        scene: Scene::default(),
    };
    s.person(&one.draws(&skin, at, turn, Mat4::IDENTITY));
    for c in &worn {
        let n = foreplay_drape::trim::normals(&c.at, &c.tris);
        let look = Stuff::Solid { rough: c.rough, coat: c.coat };
        let dye: Vec<Vec3> = c.at.iter().map(|p| c.colour * (0.93 + 0.14 * noise(*p * 90.0))).collect();
        s.scene.add(&c.at, &n, &dye, c.tris.iter().copied(), |_| look);
    }
    println!(
        "{} {t} s of {:.1}: {:?}, lips {:.3} m off",
        one.person.height_m,
        using.seconds(),
        now.cue,
        user.lips().distance(now.lips)
    );

    match what.as_str() {
        "bar" => {
            things::bar(&mut s);
            room(&mut s);
        }
        "smoke" => things::ash_stand(&mut s),
        _ => things::fountain(
            &mut s,
            matches!(now.cue, Cue::Press | Cue::Swallow) || now.beat == 2,
        ),
    }
    if what != "bar" {
        s.paving(
            v(0.60, 0.05, 0.40),
            v(0.40, 0.37, 0.33),
            Stuff::Stone,
            [9, 14],
        );
        s.scene.sky = [v(0.62, 0.72, 0.86), v(0.22, 0.38, 0.72)];
    }
    for (i, l) in user.items(&now).iter().enumerate().filter(|l| !l.1.hidden) {
        things::item(&mut s, &knack.items[i].name, l);
    }
    let way = num(8, 60.0).to_radians();
    let look = v(num(11, 0.0), num(9, 0.95), num(12, 0.16));
    let (sin, cos) = way.sin_cos();
    let eye = look + v(sin * 3.6, num(13, 0.32), cos * 3.6);
    if what != "bar" {
        // The sun over the camera's shoulder, a wall behind them.
        let to = Quat::from_rotation_y(-0.85) * v(sin, 0.0, cos);
        s.scene.sun = Some(((to + Vec3::Y * 0.85).normalize(), v(5.2, 4.5, 3.6), 0.02));
        let back = v(sin, 0.0, cos);
        s.wall(
            back * -2.6,
            Vec3::Y.cross(back),
            9.0,
            3.2,
            v(0.42, 0.33, 0.24),
        );
    }
    s.scene.ready();
    let bytes = s.scene.photograph(
        &Camera {
            eye,
            target: look,
            fov: num(10, 0.52),
            lens: 0.012,
        },
        w,
        h,
        rays,
        if what == "bar" { 1.5 } else { 0.75 },
    );
    let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
    out.extend(bytes);
    std::fs::write(arg(1, "/tmp/using.ppm"), out).unwrap();
}
