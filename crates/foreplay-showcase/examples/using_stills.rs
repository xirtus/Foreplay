//! Somebody of the cast uses something: drinks at a fountain, sits at a bar,
//! has a smoke. Photographed on the processor.
//!
//!   cargo run --release -p foreplay-showcase --example using_stills -- OUT.ppm fountain|bar|smoke Selene TIME [WIDTH HEIGHT RAYS] [DEGREES] [HEIGHT_LOOKED_AT] [FIELD]
use bevy_math::{Mat4, Quat, Vec3};
use foreplay_motion::knacks;
use foreplay_motion::using::{Cue, Now, Using};
use foreplay_people::User;
use foreplay_showcase::play::people::GamePerson;
use std::f32::consts::{PI, TAU};

#[path = "common/photo.rs"]
mod photo;
#[path = "common/set.rs"]
mod set;
#[path = "common/wear.rs"]
mod wear;
use set::*;
use wear::Clothes;
use photo::{Camera, Lamp, Scene, Stuff, noise};

fn fountain(s: &mut Set, runs: bool) {
    let steel = Stuff::Metal { rough: 0.24 };
    // A cast pillar, a pressed bowl, a chromed spout.
    s.turned(
        v(0.0, 0.0, 0.50),
        Quat::IDENTITY,
        [1.0, 0.86],
        &[
            (0.0, 0.0),
            (0.19, 0.0),
            (0.19, 0.05),
            (0.135, 0.09),
            (0.115, 0.45),
            (0.13, 0.78),
            (0.0, 0.79),
        ],
        0.03,
        v(0.33, 0.34, 0.33),
        Stuff::Stone,
    );
    let bowl = [
        (0.0, 0.775),
        (0.10, 0.775),
        (0.185, 0.85),
        (0.205, 0.945),
        (0.218, 0.955),
        (0.212, 0.965),
        (0.192, 0.952),
        (0.165, 0.90),
        (0.05, 0.872),
        (0.0, 0.870),
    ];
    s.turned(
        v(0.0, 0.0, 0.45),
        Quat::IDENTITY,
        [1.0, 0.97],
        &bowl,
        0.02,
        STEEL,
        steel,
    );
    s.turned(
        v(0.0, 0.866, 0.44),
        Quat::IDENTITY,
        [1.0, 1.0],
        &[(0.0, 0.004), (0.022, 0.006), (0.026, 0.0)],
        0.003,
        STEEL * 0.5,
        steel,
    );
    let spout = [
        v(0.0, 0.93, 0.62),
        v(0.0, 0.985, 0.615),
        v(0.0, 1.0, 0.60),
        v(0.0, 1.005, 0.585),
        v(0.0, 1.003, 0.572),
    ];
    s.pipe(&spout, 0.011, STEEL, Stuff::Metal { rough: 0.08 });
    s.turned(
        v(0.0, 0.93, 0.618),
        Quat::IDENTITY,
        [1.0; 2],
        &[(0.0, 0.035), (0.019, 0.032), (0.026, 0.0)],
        0.008,
        STEEL,
        Stuff::Metal { rough: 0.10 },
    );
    let out = Quat::from_rotation_arc(Vec3::Y, v(-0.35, 0.35, -1.0).normalize());
    s.turned(
        v(-0.125, 0.878, 0.272),
        out,
        [1.0; 2],
        &[
            (0.034, -0.03),
            (0.034, 0.012),
            (0.024, 0.014),
            (0.023, 0.022),
            (0.0, 0.024),
        ],
        0.004,
        STEEL,
        Stuff::Metal { rough: 0.10 },
    );
    if runs {
        // A bow of water through the lips' place.
        let way: Vec<Vec3> = (0..=40)
            .map(|i| {
                let t = i as f32 / 40.0;
                let z = 0.572 - 0.36 * t;
                let peak = (z - 0.40) / 0.172;
                v(0.0015 * (t * 31.0).sin(), 1.066 - 0.063 * peak * peak, z)
            })
            .take_while(|p| p.z > 0.355)
            .collect();
        s.pipe(
            &way,
            0.0055,
            v(0.985, 0.992, 0.995),
            Stuff::Clear { index: 1.33 },
        );
    }
}

fn glass(s: &mut Set, at: Vec3, turn: Quat, full: f32) {
    let clear = Stuff::Clear { index: 1.5 };
    let wall = [
        (0.0, 0.0),
        (0.029, 0.0),
        (0.0365, 0.136),
        (0.0345, 0.137),
        (0.0275, 0.012),
        (0.0, 0.011),
    ];
    s.turned(
        at,
        turn,
        [1.0; 2],
        &wall,
        0.0015,
        v(0.97, 0.985, 0.98),
        clear,
    );
    let r = |y: f32| 0.0272 + (y - 0.012) / 0.125 * 0.0070;
    // Beer keeps level; a tipped glass shows it as a slope.
    let down = turn.inverse() * Vec3::Y;
    let top =
        |x: f32, z: f32| (full - (x * down.x + z * down.z) / down.y.max(0.35)).clamp(0.014, 0.134);
    let rows = 14;
    for (from, to, c, stuff) in [
        (0.0, 1.0, v(0.90, 0.62, 0.20), Stuff::Clear { index: 1.34 }),
        (
            1.0,
            2.0,
            v(0.86, 0.80, 0.66),
            Stuff::Solid {
                rough: 0.8,
                coat: 0.6,
            },
        ),
    ] {
        s.sheet(rows + 2, 48, true, c, stuff, |i, k| {
            let a = k as f32 / 48.0 * TAU;
            let t = from + (to - from) * (i.clamp(1, rows) - 1) as f32 / (rows - 1) as f32;
            let edge = |y: f32| (a.sin() * r(y), a.cos() * r(y));
            let (x, z) = edge(full);
            let (beer, foam) = (top(x, z), (top(x, z) + 0.012).min(0.135));
            let y = if t <= 1.0 {
                0.0125 + (beer - 0.0125) * t
            } else {
                beer + 0.0003 + (foam - beer) * (t - 1.0)
            };
            let (x, z) = edge(y);
            let hub = if i == 0 || i == rows + 1 { 0.0 } else { 1.0 };
            let y = if hub == 0.0 {
                if i == 0 && from == 0.0 {
                    0.0125
                } else {
                    full + if t > 1.0 { 0.012 } else { 0.0 }
                }
            } else {
                y
            };
            at + turn * v(x * hub, y, z * hub)
        });
    }
}

fn bar(s: &mut Set) {
    let coat = Stuff::Wood;
    let top = 1.07;
    s.block(
        v(-2.2, top - 0.05, 0.25),
        v(2.2, top, 0.86),
        0.018,
        OAK,
        coat,
    );
    s.block(
        v(-2.2, top - 0.085, 0.30),
        v(2.2, top - 0.05, 0.80),
        0.008,
        WALNUT,
        coat,
    );
    // Framed panels in front.
    s.block(
        v(-2.15, 0.0, 0.54),
        v(2.15, top - 0.08, 0.76),
        0.006,
        WALNUT,
        coat,
    );
    for i in -4..=4 {
        let x = i as f32 * 0.48;
        s.block(
            v(x - 0.045, 0.0, 0.505),
            v(x + 0.045, top - 0.09, 0.56),
            0.008,
            WALNUT * 1.25,
            coat,
        );
        s.block(
            v(x + 0.085, 0.24, 0.525),
            v(x + 0.395, 0.86, 0.56),
            0.012,
            WALNUT * 1.4,
            coat,
        );
    }
    for (y, h) in [(0.0, 0.16), (0.92, 0.07)] {
        s.block(
            v(-2.15, y, 0.50),
            v(2.15, y + h, 0.56),
            0.008,
            WALNUT * 1.2,
            coat,
        );
    }
    let brass = Stuff::Metal { rough: 0.16 };
    s.pipe(
        &(0..=20)
            .map(|i| v(-2.2 + 0.22 * i as f32, 0.17, 0.42))
            .collect::<Vec<_>>(),
        0.019,
        BRASS,
        brass,
    );
    // Stools; one is taken.
    for n in -2..=2 {
        let at = v(n as f32 * 0.66, 0.0, -0.07);
        let seat = top - 0.32;
        s.turned(
            at,
            Quat::IDENTITY,
            [1.0; 2],
            &[
                (0.0, seat - 0.075),
                (0.150, seat - 0.075),
                (0.182, seat - 0.055),
                (0.186, seat - 0.018),
                (0.150, seat + 0.004),
                (0.0, seat - 0.008),
            ],
            0.025,
            v(0.22, 0.045, 0.030),
            Stuff::Solid {
                rough: 0.34,
                coat: 1.2,
            },
        );
        s.turned(
            at,
            Quat::IDENTITY,
            [1.0; 2],
            &[
                (0.178, seat - 0.088),
                (0.188, seat - 0.088),
                (0.190, seat - 0.066),
                (0.180, seat - 0.062),
            ],
            0.004,
            BRASS,
            brass,
        );
        s.turned(
            at,
            Quat::IDENTITY,
            [1.0; 2],
            &[
                (0.0, 0.028),
                (0.0, 0.0),
                (0.215, 0.0),
                (0.215, 0.012),
                (0.10, 0.030),
                (0.032, 0.055),
                (0.026, 0.12),
                (0.026, seat - 0.08),
            ],
            0.012,
            v(0.10, 0.10, 0.105),
            Stuff::Metal { rough: 0.32 },
        );
        let ring: Vec<Vec3> = (0..=48)
            .map(|i| {
                let a = i as f32 / 48.0 * TAU;
                at + v(a.sin() * 0.235, top - 0.32 - 0.458, a.cos() * 0.235)
            })
            .collect();
        s.pipe(&ring, 0.011, BRASS, brass);
        for k in 0..4 {
            let a = (k as f32 + 0.5) * PI * 0.5;
            s.pipe(
                &[
                    at + v(0.0, top - 0.32 - 0.458, 0.0),
                    at + v(a.sin() * 0.235, top - 0.32 - 0.458, a.cos() * 0.235),
                ],
                0.007,
                BRASS,
                brass,
            );
        }
    }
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

fn ash_stand(s: &mut Set) {
    let at = v(-0.33, 0.0, 0.42);
    s.turned(
        at,
        Quat::IDENTITY,
        [1.0; 2],
        &[
            (0.0, 0.0),
            (0.150, 0.0),
            (0.150, 0.03),
            (0.115, 0.045),
            (0.115, 0.67),
            (0.128, 0.70),
            (0.128, 0.75),
            (0.118, 0.752),
            (0.108, 0.725),
            (0.0, 0.722),
        ],
        0.010,
        v(0.14, 0.15, 0.155),
        Stuff::Metal { rough: 0.30 },
    );
    // Raked sand.
    s.sheet(22, 60, true, v(0.52, 0.44, 0.33), Stuff::Stone, |i, k| {
        let (r, a) = (i as f32 / 21.0 * 0.113, k as f32 / 60.0 * TAU);
        let p = at + v(a.sin() * r, 0.728, a.cos() * r);
        p + Vec3::Y * (0.004 * noise(p * 60.0) + 0.002 * (p.x * 420.0).sin())
    });
    for (x, z, a) in [
        (0.03f32, -0.05f32, 0.4f32),
        (-0.05, 0.02, 2.0),
        (0.05, 0.05, 3.9),
    ] {
        let p = at + v(x, 0.727, z);
        s.pipe(
            &[p, p + v(0.012 * a.sin(), 0.022, 0.012 * a.cos())],
            0.0038,
            v(0.70, 0.42, 0.20),
            Stuff::Solid {
                rough: 0.8,
                coat: 0.5,
            },
        );
    }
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
        "bar" => bar(&mut s),
        "smoke" => ash_stand(&mut s),
        _ => fountain(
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
        match knack.items[i].name.as_str() {
            "cigarette" => {
                let p = |z: f32| l.at + l.turn * v(0.0, 0.0, z);
                let paper = Stuff::Solid {
                    rough: 0.8,
                    coat: 0.6,
                };
                s.pipe(&[p(-0.040), p(-0.016)], 0.0039, v(0.72, 0.42, 0.18), paper);
                s.pipe(&[p(-0.016), p(0.036)], 0.0038, v(0.86, 0.85, 0.82), paper);
                s.pipe(&[p(0.036), p(0.044)], 0.0036, v(0.24, 0.23, 0.22), paper);
            }
            "lighter" => {
                s.turned(
                    l.at,
                    l.turn,
                    [1.0, 0.6],
                    &[(0.0, 0.0), (0.012, 0.0), (0.012, 0.062), (0.0, 0.062)],
                    0.003,
                    v(0.55, 0.03, 0.02),
                    Stuff::Solid {
                        rough: 0.2,
                        coat: 1.0,
                    },
                );
                s.turned(
                    l.at + l.turn * v(0.0, 0.062, 0.0),
                    l.turn,
                    [1.0, 0.6],
                    &[(0.011, 0.0), (0.011, 0.014), (0.0, 0.015)],
                    0.002,
                    STEEL,
                    Stuff::Metal { rough: 0.2 },
                );
            }
            _ => glass(&mut s, l.at, l.turn, 0.100),
        }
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
