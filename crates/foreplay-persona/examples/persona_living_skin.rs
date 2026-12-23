// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Pictures of living skin: sliding, folding, flushing, sweating, shivering.
//!
//! `cargo run --release -p foreplay-persona --example persona_living_skin -- OUT_DIR JOB...`
//!
//! A JOB is `NAME:key=value,...`:
//! * who: `build=Runner`, `sex`, `h`, `kg`, `fat`, `muscle`, `seed`, `tone`, `age`
//! * pose: `elbow`, `knee`, `hip`, `bow`, `turn`, `twist`, `wrist`, `raise`, `fore` in degrees
//! * state: `run=MIN` at `speed=M/S`, then `rest=MIN`, `cold=MIN` at `air=C`
//! * camera: `at=BONE` (a Genny bone), `yaw`, `pitch`, `tall=METRES`, `up`, `side`, `size=W`, `ratio`
//! * picture: `paint=skin|clay|grid|strain`, `glued=1`, `hair=STRANDS`, `dye=pink|blue|violet|teal`,
//!   and a dial per reaction: `slide`, `wrinkles`, `flush`, `sweat`, `veins`, `goose`
//! * film: `frames=N` at `fps`; a pose or camera value written `0~120` swings
//!   there and back over the film (`follow=1` keeps the camera on the bone), and the body breathes and shivers in real time

#[path = "common/living_studio.rs"]
mod studio;

use bevy_math::Vec3;
use foreplay_anatomy::pose::{PoseSpec, Side, affine_point, bone_index};
use foreplay_people::{LivingSkin, Motion, Person, PersonRecipe, body_type};
use foreplay_persona::people_bridge::persona_person;
use foreplay_skin::{BodyMotion, Drive, Surroundings};
use std::f32::consts::{PI, TAU};
use studio::{Camera, Paint, Shot, Subject, shoot, sportswear, write_png};

const X: [f32; 3] = [1.0, 0.0, 0.0];
const Y: [f32; 3] = [0.0, 1.0, 0.0];
const Z: [f32; 3] = [0.0, 0.0, 1.0];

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
    let parse = |v: &str| v.parse::<f32>().expect("number");
    // A value at `t` 0..1 of the film; `a~b` swings from a to b and back.
    let at = |k: &str, or: f32, t: f32| match text(k) {
        None => or,
        Some(v) => v.split_once('~').map_or_else(
            || parse(v),
            |(a, b)| parse(a) + (parse(b) - parse(a)) * (0.5 - 0.5 * (TAU * t).cos()),
        ),
    };
    let num = |k: &str, or: f32| at(k, or, 0.0);
    let mut r = PersonRecipe {
        variety: 0.0,
        face_variety: 0.4,
        ..PersonRecipe::default()
    };
    if let Some(b) = text("build") {
        r = r.with_build(body_type(b).expect("build name"));
    }
    r.sex = num("sex", r.sex);
    r.height_m = num("h", r.height_m);
    r.body_fat = num("fat", r.body_fat);
    r.muscle = num("muscle", r.muscle);
    r.seed = num("seed", r.seed as f32) as u64;
    r.skin_tone = num("tone", r.skin_tone);
    if text("kg").is_some() {
        r.mass_kg = Some(num("kg", 70.0));
    }
    let mut person = persona_person(&r).expect("person");
    person.outfit.hair_color = match text("dye") {
        Some("pink") => [0.80, 0.02, 0.28],
        Some("blue") => [0.01, 0.10, 0.62],
        Some("violet") => [0.22, 0.03, 0.60],
        Some("teal") => [0.0, 0.34, 0.36],
        _ => person.outfit.hair_color,
    };
    let mut living = LivingSkin::new(&person);
    living.set_age(num("age", 30.0));
    let c = &mut living.controls;
    for (k, v) in [
        ("slide", &mut c.slide),
        ("wrinkles", &mut c.wrinkles),
        ("flush", &mut c.flush),
        ("sweat", &mut c.sweat),
        ("veins", &mut c.veins),
        ("goose", &mut c.goosebumps),
    ] {
        *v = num(k, *v);
    }
    let v = &mut living.vitals;
    let room = Surroundings::at(num("air", 27.0));
    let chill = Surroundings::at(num("air", 5.0));
    v.advance(120.0, &Drive::REST, &Surroundings::at(27.0));
    v.advance(60.0 * num("run", 0.0), &Drive::run(num("speed", 3.3)), &room);
    v.advance(60.0 * num("rest", 0.0), &Drive::REST, &room);
    v.advance(60.0 * num("cold", 0.0), &Drive::REST, &chill);
    let now = if text("cold").is_some() { chill } else { room };
    let cloth = sportswear(&person);
    let chest = chest(&person);
    let (frames, fps) = (num("frames", 1.0) as usize, num("fps", 24.0));
    for frame in 0..frames {
        let t = frame as f32 / frames as f32;
        let num = |k: &str, or: f32| at(k, or, t);
        if frame > 0 {
            living.vitals.step(1.0 / fps, &Drive::REST, &now);
        }
        let moves = living.vitals.motion();
        let mut pose = Motion::Idle.pose(&person.anatomy, 0.0);
        bend(&mut pose, &|k| num(k, 0.0));
        if frames > 1 {
            breathe(&mut pose, &moves, frame as f32 / fps);
        }
        let mats = person.bone_matrices(&pose).expect("pose");
        let mut body = person.skin(&mats);
        if frames > 1 {
            let nrm = foreplay_persona::face_space::vertex_normals(
                &body.iter().map(|p| Vec3::from(*p)).collect::<Vec<_>>(),
                &living.mesh.triangles,
            );
            for ((p, n), c) in body.iter_mut().zip(&nrm).zip(&chest) {
                *p = (Vec3::from(*p) + *n * *c * moves.breath).to_array();
            }
        }
        let t0 = std::time::Instant::now();
        let glued = num("glued", 0.0) > 0.0;
        // A still, or a film's first frame, starts already settled.
        let warm = if frame == 0 { 8 } else { 1 };
        for _ in 0..warm {
            living.settle(&body);
        }
        let ms = t0.elapsed().as_secs_f32() * 1000.0 / warm as f32;
        let far = (0..body.len()).map(|i| Vec3::from(living.slide_of(&body, i)).length()).fold(0.0, f32::max);
        let skin = if glued { body } else { living.settle(&body).to_vec() };
        let bone = text("at").unwrap_or("thoracic_4");
        let i = bone_index(&person.anatomy, bone).expect("bone name");
        let h = person.anatomy.bones()[i].head;
        // Films hold the camera still on where the bone stands, or `follow` it.
        let still = person.bone_matrices(&Motion::Idle.pose(&person.anatomy, 0.0)).expect("pose");
        let from = if frames > 1 && text("follow").is_none() { &still } else { &mats };
        let mut target = Vec3::from(affine_point(&from[i], [h[0], h[1], h[2]]));
        let (yaw, pitch) = (num("yaw", 0.0).to_radians(), num("pitch", 5.0).to_radians());
        let dir = Vec3::new(yaw.sin() * pitch.cos(), pitch.sin(), yaw.cos() * pitch.cos());
        target += Vec3::Y * num("up", 0.0) + Vec3::Y.cross(dir).normalize() * num("side", 0.0);
        let tall = num("tall", 0.4);
        let width = num("size", 900.0) as usize;
        let shot = Shot {
            width,
            height: (width as f32 * num("ratio", 1.0)) as usize,
            camera: Camera::look(target + dir * (tall * 4.0).max(0.6), target, tall),
            samples: num("samples", 2.0) as usize,
            split: num("split", 4.0) as u32,
            exposure: num("exposure", 0.8),
            light_yaw: 0.0,
        };
        let t1 = std::time::Instant::now();
        let rgb = shoot(
            &Subject {
                person: &person,
                living: &living,
                skin: skin.into_iter().map(Vec3::from).collect(),
                folded: !glued,
                paint: match text("paint") {
                    Some("clay") => Paint::Clay,
                    Some("grid") => Paint::Grid,
                    Some("strain") => Paint::Strain,
                    _ => Paint::Skin,
                },
                cloth: &cloth,
                cloth_colour: Vec3::new(0.02, 0.35, 0.55),
                hair_strands: num("hair", 0.0) as usize,
                look_at: None,
            },
            &shot,
        );
        let file = if frames > 1 { format!("{name}_{frame:04}.png") } else { format!("{name}.png") };
        write_png(&out.join(&file), shot.width, shot.height, &rgb);
        let v = &living.vitals;
        println!(
            "{file} skin_ms={ms:.1} most_slide_mm={:.1} picture_s={:.1} pulse={:.0} breaths={:.0} breath={:.2} tremor={:.2}",
            far * 1000.0,
            t1.elapsed().as_secs_f32(),
            v.heart_bpm,
            v.breaths_per_min(),
            moves.breath,
            moves.tremor,
        );
    }
}

/// Adds joint angles by name on top of a standing pose.
fn bend(p: &mut PoseSpec, num: &dyn Fn(&str) -> f32) {
    let s = Side::Left;
    for b in ["ulna", "radius"] {
        p.rotate_side(b, s, Y, -num("elbow"));
    }
    p.rotate_side("humerus", s, Z, num("raise"));
    p.rotate_side("humerus", s, X, -num("fore"));
    p.rotate_side("radius", s, X, num("twist"));
    p.rotate_side("carpal_proximal", s, Z, num("wrist"));
    p.rotate_side("femur", s, X, -num("hip"));
    p.rotate_side("tibia", s, X, num("knee"));
    for b in ["lumbar_5", "lumbar_4", "lumbar_3", "lumbar_2", "lumbar_1", "thoracic_12", "thoracic_10", "thoracic_8"] {
        p.rotate(b, X, num("bow") / 8.0);
        p.rotate(b, Y, num("turn") / 8.0);
    }
}

/// Simple breathing and shivering for these films, from what [`BodyMotion`]
/// says. In games the soft-body system does this.
fn breathe(p: &mut PoseSpec, m: &BodyMotion, time: f32) {
    p.rotate("thoracic_8", X, -2.6 * m.breath);
    p.rotate("cervical_5", X, 1.8 * m.breath);
    let shake = |k: f32| m.tremor * (TAU * m.tremor_hz * time * (1.0 + 0.07 * k) + 2.0 * k).sin();
    for (i, s) in [Side::Left, Side::Right].into_iter().enumerate() {
        let i = i as f32;
        let up = if i == 0.0 { 1.0 } else { -1.0 };
        p.rotate_side("humerus", s, Z, up * (1.6 * m.breath + 1.3 * shake(1.0 + i)));
        p.rotate_side("humerus", s, X, 1.0 * shake(3.0 + i));
        p.rotate_side("ulna", s, Y, 1.6 * shake(5.0 + i));
        p.rotate_side("radius", s, Y, 1.6 * shake(5.0 + i));
    }
    p.rotate("thoracic_4", Y, 0.5 * shake(7.0));
    p.rotate("cervical_5", Y, 0.7 * shake(8.0));
}

/// How far a full breath pushes each vertex out, metres.
fn chest(person: &Person) -> Vec<f32> {
    let k = person.rest_height() / 1.7;
    person
        .rest_skin()
        .iter()
        .map(|q| {
            let (x, y) = (q[0].abs() / k, q[1] / k);
            let hump = |c: f32, w: f32| ((y - c) / w).abs().min(1.0).mul_add(PI, 0.0).cos() * 0.5 + 0.5;
            let trunk = ((0.19 - x) / 0.05).clamp(0.0, 1.0);
            let front = (0.55 + q[2] / k * 5.0).clamp(0.15, 1.0);
            trunk * front * (0.013 * hump(1.24, 0.22) + 0.009 * hump(1.06, 0.16))
        })
        .collect()
}
