//! Photographs of one of the cast who does not look where they walk: the
//! kerb, the slab or the step down is really there, and what the body does
//! about it is its own doing.
//!
//! `stumble_stills OUT NAME WHAT FROM TO EVERY W H RAYS DEGREES HEIGHT FIELD BACK ATTENTION TIRED SPEED MOOD FALLS TOP ACHES`
//! writes `OUT-000.ppm`, ... of FROM to TO seconds after it happened;
//! WHAT is `kerb`, `slab` or `down`, MOOD `calm`, `happy`, `sad`, `angry` or
//! `afraid` (which also sets their pace); with `falls` they
//! may end up on the ground; TOP is what they wear above the trousers;
//! ACHES is what hurts and how much, such as `knee=0.8,ribs=0.5`;
//! `crutches=1` stands them on two plain sticks, off the left leg. With 0 rays it prints what happens when.
use bevy_math::{Mat4, Quat, Vec3};
use foreplay_motion::mood::Bearing;
use foreplay_motion::own::Style;
use foreplay_motion::reflex::{Aches, Startle, Wits};
use foreplay_anatomy::pose::Side;
use foreplay_motion::crutches::{BEND, Crutch};
use foreplay_people::PoseSpec;
use foreplay_people::face::FaceMuscles;
use foreplay_people::mover::{MotionLibrary, Mover};
use foreplay_showcase::play::people::{GamePerson, Laid};
use foreplay_showcase::play::slings::Sling;
use foreplay_showcase::play::things::{Build as _, rough};

#[path = "common/photo.rs"]
mod photo;
#[path = "common/set.rs"]
mod set;
#[path = "common/wear.rs"]
mod wear;
use photo::{Camera, Scene, Stuff, noise};
use set::*;
use wear::Clothes;

/// People move in 30 poses a second; cloth needs smaller steps.
const DT: f32 = 1.0 / 30.0;
const THREADS: usize = 12;
/// Slabs across and along.
const SLAB: [f32; 2] = [0.60, 0.40];
const KERB: f32 = 0.14;
/// Half the thickness of a crutch's grip.
const STICK: f32 = 0.016;

/// A round bar.
fn bar(s: &mut Set, a: Vec3, b: Vec3, radius: f32, c: Vec3, stuff: Stuff) {
    let along = (b - a).normalize();
    let (x, y) = along.any_orthonormal_pair();
    let pts: Vec<(Vec3, Vec3)> = [(a, 0.0), (a, 1.0), (b, 1.0), (b, 0.0)]
        .iter()
        .flat_map(|(p, w)| (0..25).map(move |i| {
            let (sin, cos) = (i as f32 / 24.0 * std::f32::consts::TAU).sin_cos();
            (*p + (x * cos + y * sin) * radius * w, c)
        }))
        .collect();
    s.painted(4, 25, false, &pts, stuff);
}

/// Something to judge the walk by, not what a crutch looks like.
fn stick(s: &mut Set, c: &Crutch) {
    let (up, ahead) = (c.turn * Vec3::Y, c.turn * Vec3::Z);
    let metal = Stuff::Solid { rough: 0.35, coat: 0.5 };
    let rubber = Stuff::Solid { rough: 0.8, coat: 0.2 };
    let neck = c.grip - ahead * 0.055;
    let cuff = neck + Quat::from_axis_angle(c.turn * Vec3::X, -BEND) * up * 0.21;
    let foot = c.tip + up * 0.05;
    bar(s, foot, neck, 0.011, v(0.45, 0.46, 0.48), metal);
    bar(s, neck, cuff, 0.011, v(0.45, 0.46, 0.48), metal);
    bar(s, c.tip, foot, 0.019, v(0.03, 0.03, 0.03), rubber);
    bar(s, neck, c.grip + ahead * 0.06, STICK, v(0.03, 0.03, 0.03), rubber);
}

/// How the slab around a point lies: its middle, its height, its tilt.
fn slab(x: f32, z: f32, what: &str) -> (Vec3, Quat) {
    let k = (z / SLAB[1]).floor();
    let odd = if k.rem_euclid(2.0) == 0.0 { 0.5 } else { 0.0 };
    let i = (x / SLAB[0] - odd).floor();
    let own = |n: f32| noise(v(i * 7.7 + n, n, k * 3.1)) - 0.5;
    let mut m = v((i + odd + 0.5) * SLAB[0], 0.004 * own(1.0), (k + 0.5) * SLAB[1]);
    let mut tilt = v(0.010 * own(2.0), 0.0, 0.007 * own(3.0));
    // A root has lifted this row at its near side.
    if what == "slab" && k == 0.0 {
        m.y += 0.022;
        tilt.x += 0.085;
    }
    (m, Quat::from_scaled_axis(tilt))
}

/// Height of the walked surface: what is drawn is what is stepped on.
fn height(p: Vec3, what: &str) -> f32 {
    let road = |z: f32| 0.012 * (rough(p * 0.7) - 0.2) - 0.012 * (z / 2.0).min(1.0);
    let walk = |p: Vec3| {
        let (m, q) = slab(p.x, p.z, what);
        m.y - (q * Vec3::Y).dot(v(p.x - m.x, 0.0, p.z - m.z)) / (q * Vec3::Y).y
    };
    match what {
        "slab" => walk(p),
        "down" if p.z < 0.0 => walk(p),
        "down" => road(p.z) - KERB,
        _ if p.z < 0.0 => road(-p.z) - KERB,
        _ => walk(p),
    }
}

fn street(s: &mut Set, what: &str) {
    let on_walk = |z: f32| match what {
        "slab" => true,
        "down" => z < -0.15,
        _ => z > 0.15,
    };
    let stone = v(0.36, 0.34, 0.31);
    for k in -14..15 {
        for i in -7..8 {
            let (x, z) = ((i as f32 + 0.25) * SLAB[0], (k as f32 + 0.5) * SLAB[1]);
            if !on_walk(z) {
                continue;
            }
            let (m, turn) = slab(x, z, what);
            let own = noise(m * 5.3);
            let h = v(SLAB[0] * 0.5 - 0.003, 0.0, SLAB[1] * 0.5 - 0.003);
            let first = s.scene_len();
            s.block(-h - Vec3::Y * 0.06, h, 0.006, stone * (0.78 + 0.4 * own), Stuff::Stone);
            s.scene.place(first, m, turn);
        }
    }
    s.block(v(-6.0, -0.30, if what == "down" { -8.0 } else if what == "slab" { -8.0 } else { 0.14 }), v(6.0, -0.018, if what == "down" { -0.14 } else { 8.0 }), 0.01, v(0.05, 0.045, 0.04), Stuff::Solid { rough: 0.9, coat: 0.3 });
    if what == "slab" {
        return;
    }
    // Kerbstones, each worn its own way.
    let side = if what == "down" { -1.0 } else { 1.0 };
    for i in -7..7 {
        let own = noise(v(i as f32 * 3.7, 1.0, 0.0));
        let x = i as f32 * 0.9 + 0.2;
        let (a, b) = (0.004 * own * side, 0.148 * side);
        s.block(v(x, -0.32, a.min(b)), v(x + 0.894, 0.001 - 0.003 * own, a.max(b)), 0.014, v(0.30, 0.295, 0.285) * (0.8 + 0.4 * own), Stuff::Stone);
    }
    // Old asphalt with its stones.
    let mut patch = |lo: [f32; 2], hi: [f32; 2], step: f32, sink: f32| {
        let (cols, rows) = (((hi[0] - lo[0]) / step) as usize + 1, ((hi[1] - lo[1]) / step) as usize + 1);
        let all: Vec<(Vec3, Vec3)> = (0..rows * cols)
            .map(|i| {
                let p = v(lo[0] + (i % cols) as f32 * step, 0.0, lo[1] + (i / cols) as f32 * step);
                let stones = noise(p * 130.0);
                let crack = (rough(p * 1.1 + v(7.0, 0.0, 3.0)) + 0.35 * rough(p * 6.0)).abs();
                let crack = (1.0 - crack / 0.006).clamp(0.0, 1.0) * f32::from(noise(p * 0.45) > 0.5);
                let y = height(p, what) + 0.002 * (stones - 1.0) - 0.006 * crack - sink;
                let c = v(0.085, 0.082, 0.078) * (0.55 + 0.9 * stones) * (0.8 + 0.4 * noise(p * 0.9));
                (p + Vec3::Y * y, c * (1.0 - 0.8 * crack))
            })
            .collect();
        s.painted(rows, cols, false, &all, Stuff::Solid { rough: 0.85, coat: 0.3 });
    };
    let (a, b) = if what == "down" { (0.001, 6.0) } else { (-6.0, -0.001) };
    patch([-5.0, a], [5.0, b], 0.03, 0.012);
    let (a, b) = if what == "down" { (0.001, 2.6) } else { (-2.6, -0.001) };
    patch([-1.6, a], [1.6, b], 0.005, 0.0);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |i: usize, or: &str| args.get(i).cloned().unwrap_or(or.into());
    let num = |i: usize, or: f32| args.get(i).and_then(|a| a.parse().ok()).unwrap_or(or);
    let what = arg(3, "kerb");
    let (from, to, every) = (num(4, -0.2), num(5, 1.4), num(6, 0.2));
    let (w, h, rays) = (num(7, 300.0) as usize, num(8, 380.0) as usize, num(9, 0.0) as u32);
    let wits = Wits { attention: num(14, 0.0), tired: num(15, 0.0) };
    let felt = arg(17, "calm");
    let mood: [f32; 7] = std::array::from_fn(|k| f32::from(u8::from(["happy", "sad", "angry", "afraid"].get(k) == Some(&felt.as_str()))));
    // What hurts, such as "knee=0.8,ribs=0.6": legs on the left, the rest on the right.
    let mut aches = Aches::default();
    let mut slung = false;
    let mut crutched = false;
    for a in arg(20, "").split(',').filter_map(|a| a.split_once('=')) {
        let much = a.1.parse().unwrap_or(0.8);
        match a.0 {
            "hip" => aches.hip[0] = much,
            "knee" => aches.knee[0] = much,
            "foot" => aches.foot[0] = much,
            "shoulder" => aches.shoulder[1] = much,
            "hand" => aches.hand[1] = much,
            "ribs" => aches.ribs[1] = much,
            "back" => aches.back = much,
            "sling" => {
                aches.shoulder[1] = 1.0;
                slung = true;
            }
            "crutches" => crutched = true,
            other => panic!("nothing hurts at {other}"),
        }
    }
    let speed = num(16, 1.35) * if crutched { 1.0 } else { Bearing::of(&mood).pace * aches.pace() };
    let somebody = || GamePerson::named_in(&arg(2, "Zuri"), 60_000, |o| *o = o.base_body()).expect("nobody of that name");
    let mut one = somebody();
    let library = MotionLibrary::own(&Style::relaxed());
    let ground = |p: [f32; 3]| height(p.into(), &what);
    let place = |t: f32| v(0.1, 0.0, -3.4 + speed * t);
    let walk = |one: &GamePerson, upto: f32, each: &mut dyn FnMut(f32, Vec3, &mut Mover, Option<Startle>)| {
        let mut legs = Mover::new(&library, &one.person, place(0.0).to_array(), 0.0).expect("legs");
        legs.carries_mood(mood);
        legs.aches(aches);
        if crutched {
            legs.on_crutches(&one.person, Some(Side::Left), STICK).expect("hands");
        }
        legs.may_fall(arg(18, "") == "falls");
        let mut p = place(0.0);
        for i in 0..=(upto / DT) as usize {
            let t = i as f32 * DT;
            // Whoever lies there is waited for.
            let goes = if let Some((at, _)) = legs.lies() {
                p = Vec3::from(at).with_y(0.0);
                0.0
            } else {
                p.z += if i > 0 { speed * DT } else { 0.0 };
                speed
            };
            let hit = legs.follow_on([p.x, ground(p.to_array()), p.z], 0.0, [0.0, 0.0, goes], DT, wits, &ground);
            each(t, p, &mut legs, hit);
        }
    };
    // When it happens, then again with clothes and a camera.
    let mut when = None;
    let mut fell = false;
    walk(&one, 8.0, &mut |t, _, legs, hit| {
        if legs.lies().is_some() != fell {
            fell = !fell;
            println!("{t:.2} s: {}", if fell { "falls" } else { "stands again" });
        }
        if let Some(s) = hit {
            println!("{t:.2} s: {s:?}");
            when.get_or_insert((t, s.at));
        }
    });
    let (zero, _) = when.unwrap_or_else(|| {
        println!("nothing happens");
        (3.4 / speed, Vec3::ZERO)
    });
    if rays == 0 {
        return;
    }

    let man = one.person.recipe.sex > 0.5;
    let top = arg(19, if man { "t-shirt" } else { "sweatshirt" });
    let set = [(top.as_str(), Some([0.30, 0.075, 0.050])), ("sweatpants", Some([0.055, 0.060, 0.072]))];
    let mut poses: Vec<(f32, Vec3, PoseSpec, (Vec3, Quat), [f32; 7], Option<Startle>, Option<[Crutch; 2]>)> = vec![];
    // How the head is held follows from the face, so the face goes first.
    let feel = |one: &mut GamePerson, t: f32, p: Vec3, feels: [f32; 7], hit: Option<Startle>| {
        [one.feels.happy, one.feels.sad, one.feels.angry, one.feels.afraid, one.feels.disgusted, one.feels.surprised, one.feels.pain] = std::array::from_fn(|k| feels[k].max(0.7 * mood[k]));
        if let Some(s) = hit {
            one.caught(s.strength, s.toward(p, 0.0, v(0.0, 0.0, speed), 1.6));
        }
        one.live(&FaceMuscles::default(), t);
        one.nod
    };
    let mut before = somebody();
    walk(&one, zero + to, &mut |t, p, legs, hit| {
        legs.hold_head(feel(&mut before, t, p, legs.feels(), hit));
        poses.push((t, p, legs.pose(0.0), legs.skull(), legs.feels(), hit, legs.crutches()));
    });
    let mut sling = if slung { Sling::new(&one.person, false) } else { None };
    let mut clothes: Option<Clothes> = None;
    let mut next = 0;
    let mut was: Vec<[f32; 3]> = vec![];
    // The cloth needs a second of walking before the first picture.
    for (t, p, spec, (skull, turn), feels, hit, crutches) in poses.into_iter().filter(|p| p.0 > zero + from - 1.0) {
        feel(&mut one, t, p, feels, hit);
        let mut skin = one.person.pose(&spec).unwrap();
        let c = match &mut clothes {
            Some(c) => {
                for i in 1..=THREADS {
                    let k = i as f32 / THREADS as f32;
                    let part: Vec<[f32; 3]> = was.iter().zip(&skin).map(|(a, b)| Vec3::from(*a).lerp((*b).into(), k).to_array()).collect();
                    c.step(&part, DT / THREADS as f32);
                }
                c
            }
            None => clothes.insert(Clothes::new(&one.person, &set, "runners", &spec, 0.02)),
        };
        was.clone_from(&skin);
        if t < zero + from + next as f32 * every - 1e-4 {
            continue;
        }
        let worn = c.draw(&one.person, &spec, &mut skin);
        one.let_hair_fall(turn);
        let mut s = Set { scene: Scene::default() };
        s.person(&one.draws(&skin, skull, turn, Mat4::IDENTITY));
        for c in crutches.iter().flatten() {
            stick(&mut s, c);
        }
        if let Some(sling) = &mut sling {
            let laid = Laid { mats: one.person.bone_matrices(&spec).unwrap(), skin: skin.clone(), skull, turn };
            let worn: Vec<_> = worn.iter().map(|c| (c.at.clone(), foreplay_drape::trim::normals(&c.at, &c.tris))).collect();
            // `Set::person` would comb it like hair.
            let m = sling.draw(&laid, &worn, Mat4::IDENTITY).mesh;
            let [at, n, dye] = [0, 1, 2].map(|k| m.vertices.iter().map(|q| Vec3::from([q.pos, q.normal, [q.color[0], q.color[1], q.color[2]]][k])).collect::<Vec<_>>());
            s.scene.add(&at, &n, &dye, m.indices.chunks_exact(3).map(|t| [t[0], t[1], t[2]]), |_| Stuff::Solid { rough: 0.8, coat: 0.3 });
        }
        for c in &worn {
            let n = foreplay_drape::trim::normals(&c.at, &c.tris);
            let look = Stuff::Solid { rough: c.rough, coat: c.coat };
            let dye: Vec<Vec3> = c.at.iter().map(|p| c.colour * (0.93 + 0.14 * noise(*p * 90.0))).collect();
            s.scene.add(&c.at, &n, &dye, c.tris.iter().copied(), |_| look);
        }
        street(&mut s, &what);
        let way = num(10, 90.0).to_radians();
        let (sin, cos) = way.sin_cos();
        let out = v(sin, 0.0, cos);
        s.scene.sky = [v(0.62, 0.72, 0.86), v(0.22, 0.38, 0.72)];
        let sun = Quat::from_rotation_y(-0.8) * out + Vec3::Y * 0.8;
        s.scene.sun = Some((sun.normalize(), v(5.2, 4.4, 3.4), 0.02));
        s.wall(out * -4.2 - Vec3::Y * 0.3, Vec3::Y.cross(out), 14.0, 3.6, v(0.34, 0.20, 0.14));
        s.scene.ready();
        // The camera goes along at the speed they walk.
        let look = v(0.1, num(11, 0.85), p.z + 0.1);
        let eye = look + out * num(13, 4.2) + Vec3::Y * 0.35;
        let camera = Camera { eye, target: look, fov: num(12, 0.52), lens: 0.006 };
        let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
        out.extend(s.scene.photograph(&camera, w, h, rays, 0.75));
        std::fs::write(format!("{}-{next:03}.ppm", arg(1, "/tmp/stumble")), out).unwrap();
        next += 1;
    }
}
