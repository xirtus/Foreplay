//! Somebody of the cast touches one thing after another, in one movement
//! (`foreplay_motion::reach` through `flow`). Photographed on the processor.
//!
//!   cargo run --release -p foreplay-showcase --example reach_stills -- DIR Selene WIDTH HEIGHT RAYS DEGREES FROM STEP X,Y,Z [X,Y,Z ...]
//!
//! Every STEP-th picture (60 a second) from FROM on goes to DIR/0000.ppm.
//! X to the left of the person, Y up, Z ahead, in metres. The clothes are worn
//! from the first picture on, so also pictures left out take their time.
use bevy_math::{Mat4, Quat, Vec3};
use foreplay_motion::using::{Now, Using};
use foreplay_motion::reach::Reach;
use foreplay_motion::flow::{Flow, Holds};
use foreplay_motion::give::Give;
use foreplay_people::User;
use foreplay_showcase::play::people::GamePerson;
use foreplay_showcase::play::things::{BRASS, OAK, WALNUT};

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
        for k in 0..6 {
            let own = noise(v(i as f32 * 3.7, k as f32 * 8.1, 1.0));
            let (z, x) = (i as f32 * 0.14, (k as f32 - 3.0 + noise(v(i as f32 * 3.7, 5.3, 1.0))) * 1.9);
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
    std::fs::create_dir_all(&args[1]).expect("a folder for the pictures");
    let num = |i: usize| args[i].parse::<f32>().unwrap();
    let (w, h, rays) = (num(3) as usize, num(4) as usize, num(5) as u32);
    let things: Vec<Vec3> = args[9..].iter().map(|a| { let n: Vec<f32> = a.split(',').map(|n| n.parse().unwrap()).collect(); v(n[0], n[1], n[2]) }).collect();
    let mut one = GamePerson::named_in(&args[2], 60_000, |o| *o = o.base_body()).expect("nobody of that name");
    let mut user = User::new(&one.person).unwrap();
    let sk = user.able.build.sk.clone();
    let reach = Reach::new(&sk).unwrap();
    let using = Using::new(&foreplay_motion::knacks::chat(1.0, true), user.able.clone(), 5);
    let mut now = Now::default();
    using.at(0.0, &mut now);
    now.held = [None; 2];
    now.meets = 0.0;
    now.items.clear();
    for f in &mut now.fingers { f.curl = 0.22; }
    let calm = |c: [f32; 3]| Some(c);
    let man = one.person.recipe.sex > 0.5;
    let set = if man { vec![("jeans", calm([0.030, 0.042, 0.075])), ("boxy t-shirt", calm([0.02, 0.25, 0.22]))] } else { vec![("jeans", calm([0.030, 0.042, 0.075])), ("black t-shirt", calm([0.40, 0.05, 0.16]))] };
    let dt = 1.0 / 60.0;
    // The whole movement first.
    let mut flow = Flow::new(&sk).unwrap();
    let mut give = Give::new(&sk).unwrap();
    let mut shown: Vec<foreplay_motion::skeleton::Globals> = vec![];
    let mut touch = vec![];
    for (k, to) in things.iter().enumerate() {
        let plan = reach.touch(*to, 0.16, None);
        let mut t = if k == 0 { 0.0 } else { reach.enter(&plan, shown.last().unwrap()) };
        println!("{to} hand {} short {:.3} strange {:.2} touches {:.2} from {t:.2}", plan.hand, plan.short, plan.mix.strange, plan.touches());
        while t < plan.touches() + 0.22 {
            let mut g = foreplay_motion::skeleton::Globals::default();
            reach.pose(&plan, t.min(plan.touches()), &mut g);
            let mut hands = [0.0; 2];
            hands[plan.hand] = { let x = (1.0 - (plan.touches() - t) / 0.15).clamp(0.0, 1.0); x * x * (3.0 - 2.0 * x) };
            let asked = g.clone();
            flow.body(&sk, dt, &Holds::default(), &mut g);
            give.step(&sk, dt, reach.strain(&asked), &mut g);
            flow.arms_as(&sk, dt, hands, &asked, &mut g);
            shown.push(g);
            t += dt;
            if t >= plan.touches() && touch.len() == k { touch.push(shown.len()); }
        }
    }
    println!("{} pictures at 60, touches at {touch:?}", shown.len());
    now.body = shown[0].clone();
    let mut clothes = Clothes::new(&one.person, &set, "court sneakers", &user.pose(&now), 0.02);
    let body = one.person.pose(&user.pose(&now)).unwrap();
    for _ in 0..60 { clothes.step(&body, dt); }
    let way = num(6).to_radians();
    let (from, step) = (num(7) as usize, num(8) as usize);
    let look = v(0.0, 0.98, 0.25);
    let (sin, cos) = way.sin_cos();
    let eye = look + v(sin * 4.2, 0.35, cos * 4.2);
    let clock = std::time::Instant::now();
    for (f, g) in shown.iter().enumerate() {
        now.body = g.clone();
        let spec = user.pose(&now);
        clothes.step(&one.person.pose(&spec).unwrap(), dt);
        one.live(&user.face(&now), f as f32 * dt);
        let (skull, turn) = user.skull();
        one.let_hair_fall(turn);
        if f < from || (f - from) % step != 0 { continue; }
        let mut skin = one.person.pose(&spec).unwrap();
        let worn = clothes.draw(&one.person, &spec, &mut skin);
        let mut s = Set { scene: Scene::default() };
        s.person(&one.draws(&skin, skull, turn, Mat4::IDENTITY));
        for c in &worn {
            let n = foreplay_drape::trim::normals(&c.at, &c.tris);
            let look = Stuff::Solid { rough: c.rough, coat: c.coat };
            let dye: Vec<Vec3> = c.at.iter().map(|p| c.colour * (0.93 + 0.14 * noise(*p * 90.0))).collect();
            s.scene.add(&c.at, &n, &dye, c.tris.iter().copied(), |_| look);
        }
        room(&mut s);
        // Brass bowls: high ones hang, low ones stand on a thin post.
        for to in &things {
            s.turned(*to - Vec3::Y * 0.02, Quat::IDENTITY, [1.0; 2], &[(0.0, -0.045), (0.03, -0.04), (0.045, -0.01), (0.047, 0.02), (0.044, 0.02), (0.0, -0.035)], 0.004, v(0.95, 0.30, 0.06), Stuff::Solid { rough: 0.2, coat: 1.0 });
            let ends = if to.y > 1.5 { [v(to.x, 3.2, to.z), *to + Vec3::Y * 0.02] } else { [v(to.x, 0.0, to.z), *to - Vec3::Y * 0.065] };
            s.pipe(&ends, 0.006, BRASS, Stuff::Metal { rough: 0.3 });
        }
        s.scene.ready();
        let bytes = s.scene.photograph(&Camera { eye, target: look, fov: 0.56, lens: 0.0 }, w, h, rays, 1.6);
        let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
        out.extend(bytes);
        std::fs::write(format!("{}/{f:04}.ppm", args[1]), out).unwrap();
        println!("{f} after {:.0} s", clock.elapsed().as_secs_f32());
    }
}
