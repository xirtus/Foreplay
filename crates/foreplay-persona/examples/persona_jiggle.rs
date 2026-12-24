// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Films of Jiggle: the same person without it (left) and with it (right).
//!
//! `cargo run --release -p foreplay-persona --example persona_jiggle -- OUT_DIR JOB...`
//!
//! A JOB is `NAME:key=value,...`: `move=walk|run|jump`, `build=Runner`, `sex`,
//! `h`, `kg`, `seed`, `tone`, `age`, `secs`, `fps`, `size` (pixels high),
//! `yaw`, `hair=STRANDS`, `amount`, `firm`, `hold` (support of the clothes), `paint=clay`, `only=FRAME`.

#[path = "common/living_studio.rs"]
mod studio;

use bevy_math::Vec3;
use foreplay_anatomy::pose::{PoseSpec, segment_length};
use foreplay_people::{
    Jiggle, JiggleDrive, LivingSkin, Motion, MotionLibrary, Mover, Person, PersonRecipe, Style, body_type, breathe,
};
use foreplay_persona::people_bridge::persona_person;
use foreplay_skin::{Drive, Surroundings};
use studio::{Camera, Paint, Shot, Subject, shoot, sportswear, write_png};

const X: [f32; 3] = [1.0, 0.0, 0.0];

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let out = std::path::Path::new(&a[0]);
    std::fs::create_dir_all(out).expect("out dir");
    for job in &a[1..] {
        let (name, keys) = job.split_once(':').expect("NAME:key=value");
        run(out, name, &keys.split(',').filter_map(|kv| kv.split_once('=')).collect::<Vec<_>>());
    }
}

fn run(out: &std::path::Path, name: &str, keys: &[(&str, &str)]) {
    let text = |k: &str| keys.iter().find(|p| p.0 == k).map(|p| p.1);
    let num = |k: &str, or: f32| text(k).map_or(or, |v| v.parse().expect("number"));
    let mut r = PersonRecipe {
        variety: 0.0,
        face_variety: 0.4,
        ..if num("sex", 0.0) > 0.5 {
            PersonRecipe::man(num("seed", 1.0) as u64, num("h", 1.78), num("kg", 80.0))
        } else {
            PersonRecipe::woman(num("seed", 1.0) as u64, num("h", 1.66), num("kg", 64.0))
        }
    };
    if let Some(b) = text("build") {
        r = r.with_build(body_type(b).expect("build name"));
    }
    r.skin_tone = num("tone", r.skin_tone);
    let person = persona_person(&r).expect("person");
    let (secs, fps) = (num("secs", 2.0), num("fps", 24.0));
    let (kind, drive) = match text("move").unwrap_or("walk") {
        "run" => (2, Drive::run(2.9)),
        "jump" => (0, Drive::REST),
        _ => (1, Drive::run(1.35)),
    };
    let speed = [0.0, 1.35, 2.9][kind];
    let library = MotionLibrary::own(&Style::relaxed());
    let mut mover = Mover::new(&library, &person, [0.0; 3], 0.0).expect("mover");
    let mut jiggle = Jiggle::new(&person).expect("jiggle");
    jiggle.controls.amount = num("amount", 1.0);
    jiggle.controls.firmness = num("firm", 1.0);
    let cloth = sportswear(&person);
    jiggle.wear(&cloth, num("hold", 0.5));
    let mut plain = LivingSkin::new(&person);
    plain.set_age(num("age", 32.0));
    plain.vitals.advance(180.0, &drive, &Surroundings::mild());
    let mut soft = plain.clone();

    let dt = 1.0 / fps;
    // Four small steps a frame, after a second or more to get going.
    let (lead, fine) = (if kind == 0 { 12 } else { 60 }, dt / 4.0);
    let mut z = 0.0;
    let still = person.bone_matrices(&Motion::Idle.pose(&person.anatomy, 0.0)).expect("pose");
    let stand = person.skin(&still);
    let low = stand.iter().map(|p| p[1]).fold(f32::MAX, f32::min);
    let high = stand.iter().map(|p| p[1]).fold(f32::MIN, f32::max);
    for frame in 0..lead + (secs * fps) as i32 {
        let shown = frame - lead;
        let (mut bones, mut flesh) = (Vec::new(), Vec::new());
        for k in 0..4 {
            soft.vitals.step(fine, &drive, &Surroundings::mild());
            let moves = soft.vitals.motion();
            let time = shown as f32 * dt + (k + 1) as f32 * fine;
            let mut pose = if kind == 0 {
                jump(&person, time)
            } else {
                z += speed * fine;
                mover.follow([0.0, 0.0, z], 0.0, [0.0, 0.0, speed], fine);
                mover.pose(0.0)
            };
            breathe(&mut pose, &moves, time);
            let mats = person.bone_matrices(&pose).expect("pose");
            bones = person.skin(&mats);
            let drive = JiggleDrive {
                motion: moves,
                ..JiggleDrive::default()
            };
            flesh = jiggle.step(&mats, &bones, &drive, fine).to_vec();
        }
        plain.vitals = soft.vitals.clone();
        let sides = [(&mut plain, bones), (&mut soft, flesh)].map(|(l, body)| {
            let skin = l.settle(&body).iter().map(|p| Vec3::from(*p)).collect::<Vec<_>>();
            (&*l, skin)
        });
        if shown < 0 || text("only").is_some_and(|f| f.parse() != Ok(shown)) {
            continue;
        }
        // The camera travels with the person and stands level.
        let air = if kind == 0 { 0.12 } else { 0.0 };
        let tall = (high - low) * (1.16 + air);
        let target = Vec3::new(0.0, low + (high - low) * (0.51 + 0.5 * air), if kind == 0 { 0.0 } else { z });
        let yaw = num("yaw", 38.0).to_radians();
        let dir = Vec3::new(yaw.sin(), 0.04, yaw.cos());
        let height = num("size", 640.0) as usize;
        let shot = Shot {
            width: height * 5 / 8,
            height,
            camera: Camera::look(target + dir * tall * 4.0, target, tall),
            samples: 2,
            split: 2,
            exposure: 0.8,
            light_yaw: 0.0,
        };
        let pictures = sides.map(|(living, skin)| {
            shoot(
                &Subject {
                    person: &person,
                    living,
                    skin,
                    folded: true,
                    paint: if text("paint") == Some("clay") { Paint::Clay } else { Paint::Skin },
                    cloth: &cloth,
                    cloth_colour: Vec3::new(0.028, 0.03, 0.036),
                    hair_strands: num("hair", 9000.0) as usize,
                    look_at: None,
                    look: None,
                },
                &shot,
            )
        });
        let row = shot.width * 3;
        let both: Vec<u8> = (0..height)
            .flat_map(|y| pictures.iter().flat_map(move |p| p[y * row..(y + 1) * row].iter().copied()))
            .collect();
        write_png(&out.join(format!("{name}_{shown:04}.png")), shot.width * 2, height, &both);
    }
    println!("{name} done");
}

/// A small standing jump: down, up at 1.9 m/s, and a landing the knees soak
/// up. Feet stay on the floor except in the air.
fn jump(person: &Person, t: f32) -> PoseSpec {
    const DOWN: f32 = 0.45;
    const PUSH: f32 = 0.24;
    const UP: f32 = 1.9;
    const DEEP: f32 = 0.2;
    const SOAK: f32 = 0.2;
    let fly = 2.0 * UP / 9.81;
    let t = t.max(0.0);
    // Hip height over standing.
    let (rise, air) = if t < DOWN {
        (-DEEP * (0.5 - 0.5 * (std::f32::consts::PI * t / DOWN).cos()), 0.0)
    } else if t < DOWN + PUSH {
        let s = (t - DOWN) / PUSH;
        (-DEEP * (2.0 * s * s * s - 3.0 * s * s + 1.0) + UP * PUSH * (s * s * s - s * s), 0.0)
    } else if t < DOWN + PUSH + fly {
        let s = t - DOWN - PUSH;
        (UP * s - 4.905 * s * s, (std::f32::consts::PI * s / fly).sin())
    } else {
        let s = t - DOWN - PUSH - fly;
        (-UP * s * (-s / SOAK).exp(), 0.0)
    };
    let mut p = Motion::Idle.pose(&person.anatomy, 0.0);
    let leg = segment_length(&person.anatomy, "femur.L").unwrap_or(0.41) * 2.0;
    let bent = (1.0 + rise.min(0.0) / leg).clamp(0.3, 1.0).acos().to_degrees() + 6.0 * air;
    p.root_translation[1] += rise;
    p.rotate_sym("femur", X, -bent);
    p.rotate_sym("tibia", X, 2.0 * bent);
    p.rotate_sym("talus", X, -bent + 28.0 * air);
    // Lean forward over the feet and swing the arms.
    for b in ["lumbar_4", "lumbar_2", "thoracic_12", "thoracic_9"] {
        p.rotate(b, X, 0.14 * bent);
    }
    p.rotate("cervical_5", X, -0.3 * bent);
    p.rotate_sym("humerus", X, 0.5 * bent - 35.0 * air);
    p
}
