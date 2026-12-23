// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Renders game people in fitted sportswear, one picture per person and view.
//!
//! `cargo run --release -p foreplay-persona --example persona_body_sheet -- OUT_DIR JOB...`
//!
//! A JOB is `NAME:key=value,key=value`. Keys: `sex` (0 woman .. 1 man),
//! `h` (metres), `kg`, `fat`, `muscle`, `seed`, `variety`, `sculpt`, `measured`, and every body
//! slider by name, such as `waist=-1.5` (`foreplay_people::BodyArea`), every
//! muscle, fat pad and bone (`foreplay_people::BodyLayers`), `tone`,
//! `estrogen`, `testosterone`, `age`, `fitness`, `weight` and `life` (0 to 1). `build=Statue` starts
//! from a named build (`foreplay_people::BODY_TYPES`).
//! `motion=walk` or `run` with `t` (seconds) shows the person moving.
//! `grid=1` shows a plain grey mannequin with the mesh lines over it, at twice
//! the size, for judging shape.
//! Views: front, three-quarter, side and back. Writes PPM images.

#[path = "common/closeup_raster.rs"]
mod raster;

use bevy_math::{Quat, Vec3};
use foreplay_people::{BodyArea, Hormones, Life, Motion, Person, PersonRecipe, body_type};
use foreplay_persona::people_bridge::persona_person;
use raster::{Camera, Frame, Look, Mesh, write_ppm};

const W: usize = 560;
const H: usize = 1200;

/// Above 0 where fitted sportswear covers the rest skin: shorts for all, a
/// sports top for women.
fn sportswear(p: &Person) -> Vec<f32> {
    let k = p.rest_height() / 1.7;
    // Anyone with breast tissue gets the top too.
    let woman = p.recipe.sex < 0.5 || p.recipe.hormones().estrogen > 0.4;
    p.body
        .rest_positions
        .iter()
        .map(|q| {
            let (x, y) = (q[0].abs() / k, q[1] / k);
            let shorts = (y - 0.70).min(1.0 - y).min(0.30 - x);
            // A tank top: scooped neckline, straps over the shoulders.
            let neck = 1.335 + 0.1 * (x / 0.08).powi(4);
            let armhole = 0.135 + 1.6 * (1.345 - y).max(0.0);
            let top = (y - 1.085).min(neck - y).min(armhole - x);
            if woman { shorts.max(top) } else { shorts }
        })
        .collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let out = std::path::Path::new(&a[1]);
    std::fs::create_dir_all(out).expect("out dir");
    let next = std::sync::atomic::AtomicUsize::new(2);
    let (a, next) = (&a, &next);
    std::thread::scope(|sc| {
        for _ in 0..4 {
            sc.spawn(move || {
                while let Some(job) = a.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
                {
                    let (name, keys) = job.split_once(':').expect("NAME:key=value");
                    let mut r = PersonRecipe {
                        variety: 0.0,
                        face_variety: 0.4,
                        ..PersonRecipe::default()
                    };
                    let (mut motion, mut time) = (Motion::Idle, 0.0);
                    let mut grid = false;
                    // Degrees below level, on the rest T-pose.
                    let mut arms = None;
                    for kv in keys.split(',').filter(|s| !s.is_empty()) {
                        let (k, v) = kv.split_once('=').expect("key=value");
                        if k == "build" {
                            r = r
                                .with_build(body_type(v).unwrap_or_else(|| panic!("no build {v}")));
                            continue;
                        }
                        if k == "motion" {
                            motion = match v {
                                "walk" => Motion::Walk,
                                "run" => Motion::Run,
                                _ => Motion::Idle,
                            };
                            continue;
                        }
                        let v: f32 = v.parse().expect("number");
                        match k {
                            "t" => time = v,
                            "arms" => arms = Some(v),
                            "grid" => grid = v > 0.0,
                            "sex" => r.sex = v,
                            "h" => r.height_m = v,
                            "kg" => r.mass_kg = Some(v),
                            "fat" => r.body_fat = v,
                            "muscle" => r.muscle = v,
                            "seed" => r.seed = v as u64,
                            "variety" => r.variety = v,
                            "sculpt" => r.sculpt = v,
                            "measured" => r.measured = v,
                                "estrogen" => r.set_hormones(Hormones { estrogen: v, ..r.hormones() }),
                            "testosterone" => r.set_hormones(Hormones { testosterone: v, ..r.hormones() }),
                            "life" => r.set_life(Life::at(v)),
                            "age" => r.set_life(Life { age_years: v, ..r.life() }),
                            "fitness" => r.set_life(Life { fitness: v, ..r.life() }),
                            "weight" => r.set_life(Life { weight: v, ..r.life() }),
                            _ if r.layers.set(k, v) => {}
                            _ => r.body.set(
                                BodyArea::from_name(k).unwrap_or_else(|| panic!("unknown key {k}")),
                                v,
                            ),
                        }
                    }
                    let t0 = std::time::Instant::now();
                    let person = persona_person(&r).expect("person");
                    println!(
                        "{name}: {:.2} m, {:.0} kg, waist {:.0}, hips {:.0}, ribs {:.0}, thigh {:.0}, calf {:.0}, upper arm {:.0} cm, {} ms",
                        person.height_m,
                        person.mass_kg,
                        person.tape.cm(BodyArea::Waist),
                        person.tape.cm(BodyArea::Hips),
                        person.tape.cm(BodyArea::Ribcage),
                        person.tape.cm(BodyArea::Thighs),
                        person.tape.cm(BodyArea::Calves),
                        person.tape.cm(BodyArea::UpperArms),
                        t0.elapsed().as_millis()
                    );
                    let mut pose = motion.pose(&person.anatomy, time);
                r.life().stoop(&mut pose);
                if let Some(d) = arms {
                    pose = pose.scaled(0.0);
                    pose.rotate("humerus.L", [0.0, 0.0, 1.0], -d);
                    pose.rotate("humerus.R", [0.0, 0.0, 1.0], d);
                }
                let skin = person.pose(&pose).expect("pose");
                    let cover = sportswear(&person);
                    let idx: Vec<u32> = person.triangles().iter().flatten().copied().collect();
                    let c = Vec3::new(0.0, 0.92, 0.0);
                    let (w, h) = if grid { (2 * W, 2 * H) } else { (W, H) };
                    for (view, deg) in [
                        ("front", 0.0_f32),
                        ("three", 40.0),
                        ("side", 90.0),
                        ("back", 180.0),
                    ] {
                        // The person turns, so every side gets the same light.
                        let turn = Quat::from_rotation_y(-deg.to_radians());
                        let pos: Vec<Vec3> = skin.iter().map(|&p| turn * Vec3::from(p)).collect();
                        let eye = c + Vec3::new(0.0, 0.1, 6.0);
                        let mut f = Frame::new(w, h, Camera::look(eye, c, 20.0), c, 1.1);
                        f.exposure = 0.55;
                        f.add(&Mesh {
                            pos: &pos,
                            idx: &idx,
                            look: if grid {
                                Look::Mannequin(Vec3::splat(0.35))
                            } else {
                                Look::Sportswear(&cover, Vec3::new(0.05, 0.07, 0.10))
                            },
                        });
                        write_ppm(
                            &out.join(format!("{name}_{view}.ppm")).to_string_lossy(),
                            w,
                            h,
                            &f.resolve(),
                        );
                    }
                }
            });
        }
    });
}
