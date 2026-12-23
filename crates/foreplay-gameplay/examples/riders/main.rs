//! Our people riding the two-wheelers, seen by the path tracer that comes with the vehicles.
//!
//! ```text
//! riders SKY.hdr OUT.png [--bike NAME] [--who NAME] [--after SECONDS] [--gas 0..1] [--steer -1..1]
//!        [--brake 0..1] [--ground road|dirt|hills|flat] [--eye x,y,z --at x,y,z --fov DEG] [--samples N] [--size WxH]
//! ```
//!
//! The bike is ridden for that long by the game's own code; then it, its parts and the person on
//! it are drawn as they are at that moment. Eye and aim turn with the bike's heading.

#[path = "../../../foreplay-crumple/src/bin/crumple/desk.rs"]
#[allow(dead_code)]
mod desk;
#[path = "../../../foreplay-crumple/src/bin/crumple/paint.rs"]
#[allow(dead_code)]
mod paint;
#[path = "../../../foreplay-skate/examples/skate_film/people.rs"]
#[allow(dead_code)]
mod people;
mod land;

use bevy_math::{Mat4, Quat, Vec3};
use desk::{Args, picture_on, size, sky};
use foreplay_crumple::cycles::{Cycle, Goes};
use foreplay_crumple::live::Pattern;
use foreplay_crumple::trace::{Camera, Look, Scene};
use foreplay_gameplay::WorldQuery;
use foreplay_gameplay::testworld::TestWorld;
use foreplay_gameplay::vehicle::{Vehicle, VehicleInput};
use foreplay_people::astride::AstrideBody;
use people::{Colours, Drawn, Skater, Stuff};
use std::collections::HashMap;
use std::error::Error;
use std::path::Path;
use std::sync::Arc;

/// Soles of the shoes, m.
const SOLE: f32 = 0.022;

fn colours(who: &str) -> Colours {
    let c = |r, g, b| Vec3::new(r, g, b);
    match who.to_lowercase().as_str() {
        "wren" => Colours { shirt: c(0.80, 0.02, 0.28), trousers: c(0.030, 0.028, 0.040), shoes: c(0.42, 0.80, 0.02) },
        "alma" => Colours { shirt: c(0.02, 0.45, 0.50), trousers: c(0.05, 0.06, 0.16), shoes: c(0.85, 0.30, 0.03) },
        "ellis" => Colours { shirt: c(0.90, 0.42, 0.02), trousers: c(0.06, 0.06, 0.07), shoes: c(0.80, 0.80, 0.78) },
        _ => Colours { shirt: c(0.88, 0.88, 0.86), trousers: c(0.03, 0.09, 0.42), shoes: c(0.85, 0.03, 0.18) },
    }
}

/// Something of the person into the picture; each colour becomes a look of its own.
fn add(scene: &mut Scene, d: &Drawn, place: Mat4) {
    let stuff = d.stuff.unwrap_or(Stuff::Cloth);
    let look = |base: Vec3| match stuff {
        Stuff::Skin => Look { base, rough: 0.46, bump: 0.05, bump_size: 0.0012, ..Look::default() },
        Stuff::Eye => Look { base, rough: 0.3, coat: 1.0, coat_rough: 0.02, ..Look::default() },
        Stuff::Hair => Look { base, rough: 0.42, ..Look::default() },
        Stuff::Rubber => Look { base, rough: 0.6, ..Look::default() },
        _ => Look { base, rough: 0.95, bump: 0.25, bump_size: 0.0011, ..Look::default() },
    };
    let mut known: HashMap<[u8; 3], u16> = HashMap::new();
    for t in &d.tris {
        let mean = t.iter().map(|i| d.colour[*i as usize]).sum::<Vec3>() / 3.0;
        let key = mean.to_array().map(|c| (c.clamp(0.0, 1.0).sqrt() * 160.0).round() as u8);
        let k = *known.entry(key).or_insert_with(|| {
            scene.looks.push(look(Vec3::from(key.map(|c| (f32::from(c) / 160.0).powi(2)))));
            scene.looks.len() as u16 - 1
        });
        scene.tris.push(t.map(|i| place.transform_point3(d.at[i as usize])));
        scene.normals.push(t.map(|i| place.transform_vector3(d.normal[i as usize]).normalize_or(Vec3::Y)));
        scene.look.push(k);
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let a = Args(std::env::args().skip(1).collect());
    let name = a.text("--bike").unwrap_or("habotai");
    let who = a.text("--who").unwrap_or("Dorian");
    let bike = Cycle::named(name).ok_or("no bike of that name")?;
    let kind = a.text("--ground").unwrap_or("road");
    let laid = matches!(kind, "road" | "dirt");
    if laid {
        land::lay(kind == "dirt");
    }
    let world = match kind {
        "hills" => TestWorld::with_ground(|x, z| 0.35 * (z * 0.45).sin() + 0.25 * (x * 0.3 + z * 0.13).sin()),
        "flat" => TestWorld::flat(),
        _ => TestWorld::with_ground(land::height),
    };

    let mut v = Vehicle::from_parts(Arc::new(Pattern::new(&bike.car)), Vec3::Y * world.height(0.0, 0.0), 0.0, &world);
    v.occupied = true;
    let input = VehicleInput { throttle: a.number("--gas", 0.4)?, brake: a.number("--brake", 0.0)?, steer: a.number("--steer", 0.0)?, handbrake: false, boost: false };
    let (after, bend) = (a.number("--after", 3.0)?, a.number("--bend", 1.2)?);
    for k in 0..(after * 120.0) as usize {
        // straight on first, then into the bend
        let steer = if k as f32 / 120.0 > after - bend { input.steer } else { 0.0 };
        v.step_120hz(&VehicleInput { steer, ..input }, &world);
    }
    let s = v.saddle().ok_or("the rider fell off")?;
    println!("{:.1} m/s, lean {:.2}, steer {:.2}, standing {:.2}, tuck {:.2}, feet down {:?}", s.speed, s.lean, s.steer, s.out_of_saddle, s.tuck, s.on_ground);

    // the picture has its ground at height 0: stand the bike there
    let floor = Vec3::Y * v.wheels[2].contact_point.y;
    let heading = v.forward().with_y(0.0).normalize_or(Vec3::Z);
    let level = Quat::from_rotation_y(heading.x.atan2(heading.z)).inverse();
    let origin = v.pos.with_y(0.0) + floor;
    let frame = Mat4::from_quat(level) * Mat4::from_translation(-origin) * Mat4::from_rotation_translation(v.rot, v.pos);

    let mut scene = Scene::default();
    let zero = v.shell().ok_or("made of parts")?.origin();
    for p in (bike.car.make)().0 {
        for left in [true, false] {
            let goes = Goes::of(&p.name, if left { 1.0 } else { -1.0 });
            let paired = matches!(goes, Goes::PedalLeft | Goes::PedalRight);
            if !paired && !left {
                continue;
            }
            let place = frame * v.part_place(goes) * Mat4::from_translation(-zero);
            let tris: Vec<[u32; 3]> = p.mesh.tris.iter().copied().filter(|t| !paired || (p.mesh.points[t[0] as usize].x > 0.0) == left).collect();
            let points: Vec<Vec3> = p.mesh.points.iter().map(|x| place.transform_point3(*x)).collect();
            paint::part(&mut scene, &p.name, &points, &p.mesh.points, &tris, &[], p.finish, &bike.car.trim);
        }
    }

    let strands = a.number("--strands", 40_000.0)? as usize;
    let mut skater = Skater::new(who, colours(who), strands).ok_or("no such person")?;
    let mut body = AstrideBody::new(&skater.person).ok_or("a whole skeleton")?;
    let ground = v.footholds(&world).ok_or("a bike")?;
    let p = s.perch(ground, SOLE);
    // the clothes settle into the pose from standing at rest
    let (spec, at, turn) = body.pose(&p);
    let mut skin = vec![];
    let easy = foreplay_people::PoseSpec::rest();
    for k in 0..=24u32 {
        let share = (k as f32 / 16.0).min(1.0);
        let part = foreplay_people::PoseSpec {
            root_translation: spec.root_translation.map(|c| c * share),
            joints: spec.joints.iter().cloned().map(|mut j| {
                j.degrees *= share;
                j
            }).collect(),
        };
        skin = skater.wear(if k == 0 { &easy } else { &part }, 1.0 / 30.0);
    }
    println!("ankles {:?}", body.ankles());
    for d in skater.draw(&skin) {
        add(&mut scene, &d, frame);
    }
    let (at, turn) = skater.head_at(at, turn);
    for d in &skater.head {
        add(&mut scene, d, frame * Mat4::from_rotation_translation(turn, at));
    }

    if laid {
        land::show(&mut scene, v.pos, Mat4::from_quat(level) * Mat4::from_translation(-origin));
    }
    let floor = (!laid).then(paint::asphalt);

    let cam = Camera { eye: a.place("--eye", Vec3::new(-2.6, 1.25, 2.2))?, look_at: a.place("--at", Vec3::new(0.0, 0.75, -0.1))?, fov: a.number("--fov", 38.0)?, lens: 0.0 };
    let sky = sky(a.word(0)?, a.number("--turn", 0.0)?, a.number("--expose", 1.0)?)?;
    picture_on(&scene, floor, &sky, &cam, size(&a)?, a.number("--samples", 16.0)? as u32, Path::new(a.word(1)?))
}
