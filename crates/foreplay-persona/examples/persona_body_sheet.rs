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
//! `who=Luca` gives them a cast member's face and grooming; with `years=70` the
//! whole cast member, face and body, at that age.
//! `colour=chestnut` dyes their hair (black, dark, chestnut, auburn, copper, honey, blonde, silver).
//! `cut=quiff` gives them any haircut (`foreplay_persona::haircut::Haircut`), `px` sizes head pictures.
//! `motion=walk` or `run` with `t` (seconds) shows the person moving.
//! `hair=0` leaves the hair out, to see neck and shoulders; other numbers are
//! strands. `head=1` draws head and shoulders only, from the front, side and back,
//! at three times the size. People are drawn as they are: their own skin, eyes, brows and
//! hair, with their face at rest. `grid=1` instead shows a plain grey mannequin with the mesh lines over it, at twice
//! the size, for judging shape.
//! Views: front, three-quarter, side and back. Writes PPM images.

#[path = "common/living_studio.rs"]
mod studio;
#[path = "common/closeup_raster.rs"]
mod raster;

use bevy_math::{Quat, Vec3};
use foreplay_people::{BodyArea, Hormones, Life, LivingSkin, Motion, Person, PersonRecipe, body_type};
use foreplay_persona::aging::person_at;
use foreplay_persona::face_cast::{CastMember, cast_member};
use foreplay_persona::face_space::FaceParams;
use foreplay_persona::people_bridge::{people_params, persona_person, sculpt_face};
use foreplay_persona::scalp_hair::HairStyle;
use foreplay_skin::{Drive, Surroundings};
use raster::write_ppm;

const W: usize = 840;
const H: usize = 1800;
/// Width and height of a head picture.
const HEAD: usize = 1200;
/// Name and turn (degrees) of each view.
const VIEWS: [(&str, f32); 4] = [("front", 0.0), ("three", 40.0), ("side", 90.0), ("back", 180.0)];
/// Middle of the pictures: the same for everyone, so that sizes compare.
const MIDDLE: Vec3 = Vec3::new(0.0, 0.95, 0.0);

/// What to draw, from the command line.
struct Job {
    recipe: PersonRecipe,
    motion: Motion,
    time: f32,
    grid: bool,
    /// Degrees below level, on the rest T-pose.
    arms: Option<f32>,
    hair: usize,
    head: bool,
    who: Option<&'static CastMember>,
    years: Option<f32>,
    cut: Option<HairStyle>,
    colour: Option<[f32; 3]>,
    px: usize,
}

impl Job {
    fn parse(keys: &str) -> Self {
        let recipe = PersonRecipe { variety: 0.0, face_variety: 0.4, ..PersonRecipe::default() };
        let mut job = Self { recipe, motion: Motion::Idle, time: 0.0, grid: false, arms: None, hair: 120_000, head: false, who: None, years: None, cut: None, colour: None, px: HEAD };
        for kv in keys.split(',').filter(|s| !s.is_empty()) {
            let (k, v) = kv.split_once('=').expect("key=value");
            if k == "build" {
                job.recipe = job.recipe.with_build(body_type(v).unwrap_or_else(|| panic!("no build {v}")));
            } else if k == "who" {
                job.who = Some(cast_member(v).unwrap_or_else(|| panic!("no cast member {v}")));
            } else if k == "colour" {
                job.colour = Some(natural(v));
            } else if k == "cut" {
                job.cut = Some(HairStyle::parse(v).unwrap_or_else(|| panic!("no haircut {v}")));
            } else if k == "motion" {
                job.motion = match v {
                    "walk" => Motion::Walk,
                    "run" => Motion::Run,
                    _ => Motion::Idle,
                };
            } else {
                job.set(k, v.parse().expect("number"));
            }
        }
        job
    }

    fn set(&mut self, k: &str, v: f32) {
        let r = &mut self.recipe;
        match k {
            "t" => self.time = v,
            "years" => self.years = Some(v),
            "arms" => self.arms = Some(v),
            "grid" => self.grid = v > 0.0,
            "hair" => self.hair = v as usize,
            "px" => self.px = v as usize,
            "head" => self.head = v > 0.0,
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
            _ => r.body.set(BodyArea::from_name(k).unwrap_or_else(|| panic!("unknown key {k}")), v),
        }
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let out = std::path::Path::new(&a[1]);
    std::fs::create_dir_all(out).expect("out dir");
    for job in &a[2..] {
        let (name, keys) = job.split_once(':').expect("NAME:key=value");
        let mut job = Job::parse(keys);
        let t0 = std::time::Instant::now();
        let aged = job.who.zip(job.years).map(|(who, years)| person_at(who, years).expect("person"));
        let (mut person, look) = match aged {
            Some((p, look)) => (p, Some(look)),
            None => (persona_person(&job.recipe).expect("person"), None),
        };
        if look.is_some() {
            job.recipe = person.recipe.clone();
        }
        if let Some(c) = job.colour {
            person.outfit.hair_color = c;
        }
        if let Some(who) = job.who.filter(|_| look.is_none()) {
            sculpt_face(&mut person, &who.face().sculpt);
        }
        println!(
            "{name}: {:?} hair, {:.2} m, {:.0} kg, waist {:.0}, hips {:.0}, ribs {:.0}, thigh {:.0}, calf {:.0}, upper arm {:.0} cm, {} ms",
            foreplay_persona::people_bridge::hair_style(&person),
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
        let mut pose = job.motion.pose(&person.anatomy, job.time);
        job.recipe.life().stoop(&mut pose);
        if let Some(d) = job.arms {
            pose = pose.scaled(0.0);
            pose.rotate("humerus.L", [0.0, 0.0, 1.0], -d);
            pose.rotate("humerus.R", [0.0, 0.0, 1.0], d);
        }
        let body = person.pose(&pose).expect("pose");
        if job.grid {
            mannequin(&person, &body, out, name);
        } else {
            portrait(&person, &body, &job, look, out, name);
        }
    }
}

/// The person as they are.
fn portrait(person: &Person, body: &[[f32; 3]], job: &Job, aged: Option<FaceParams>, out: &std::path::Path, name: &str) {
    let mut living = LivingSkin::new(person);
    living.set_age(job.recipe.life().age_years);
    living.vitals.advance(120.0, &Drive::REST, &Surroundings::at(21.0));
    for _ in 0..8 {
        living.settle(body);
    }
    let skin = living.settle(body).to_vec();
    let cloth = studio::sportswear(person);
    let subject = studio::Subject {
        person,
        living: &living,
        skin: skin.into_iter().map(Vec3::from).collect(),
        folded: true,
        paint: studio::Paint::Skin,
        cloth: &cloth,
        cloth_colour: Vec3::new(0.028, 0.03, 0.036),
        hair_strands: job.hair,
        // Straight ahead, wherever the camera is.
        look_at: Some(Vec3::new(0.0, person.height_m * 0.93, 6.0)),
        // Their own hair colour, in the cut asked for or the cast member's.
        look: (job.who.is_some() || job.cut.is_some()).then(|| {
            let look = aged.unwrap_or_else(|| job.who.map_or_else(|| people_params(person), CastMember::params));
            FaceParams { hair_colour: Vec3::from(person.outfit.hair_color), hair: job.cut.unwrap_or(look.hair), ..look }
        }),
    };
    let (w, h, middle, tall) = if job.head { (job.px, job.px, Vec3::new(0.0, person.height_m * 0.905, 0.0), 0.5) } else { (W, H, MIDDLE, 2.0) };
    for (view, deg) in VIEWS {
        if job.head && !matches!(view, "front" | "side" | "back") {
            continue;
        }
        // The lights go with the camera, so every side gets the same light.
        let turn = Quat::from_rotation_y(deg.to_radians());
        let shot = studio::Shot {
            width: w,
            height: h,
            camera: studio::Camera::look(middle + turn * Vec3::new(0.0, 0.1, if job.head { 1.6 } else { 6.0 }), middle, tall),
            samples: 2,
            split: 2,
            exposure: 0.7,
            light_yaw: deg.to_radians(),
        };
        write_ppm(&out.join(format!("{name}_{view}.ppm")).to_string_lossy(), w, h, &studio::shoot(&subject, &shot));
    }
}

/// A plain grey mannequin with mesh lines, for judging shape.
fn mannequin(person: &Person, body: &[[f32; 3]], out: &std::path::Path, name: &str) {
    let idx: Vec<u32> = person.triangles().iter().flatten().copied().collect();
    let (w, h) = (W * 4 / 3, H * 4 / 3);
    let c = Vec3::new(0.0, 0.92, 0.0);
    for (view, deg) in VIEWS {
        let turn = Quat::from_rotation_y(-deg.to_radians());
        let pos: Vec<Vec3> = body.iter().map(|&p| turn * Vec3::from(p)).collect();
        let camera = raster::Camera::look(c + Vec3::new(0.0, 0.1, 6.0), c, 20.0);
        let mut f = raster::Frame::new(w, h, camera, c, 1.1);
        f.exposure = 0.55;
        f.add(&raster::Mesh { pos: &pos, idx: &idx, look: raster::Look::Mannequin(Vec3::splat(0.35)) });
        write_ppm(&out.join(format!("{name}_{view}.ppm")).to_string_lossy(), w, h, &f.resolve());
    }
}

/// Natural hair colours, linear.
fn natural(name: &str) -> [f32; 3] {
    match name {
        "black" => [0.012, 0.010, 0.009],
        "dark" => [0.036, 0.022, 0.014],
        "chestnut" => [0.085, 0.041, 0.021],
        "auburn" => [0.15, 0.045, 0.018],
        "copper" => [0.33, 0.105, 0.032],
        "honey" => [0.33, 0.185, 0.080],
        "blonde" => [0.56, 0.38, 0.19],
        "silver" => [0.42, 0.41, 0.40],
        _ => panic!("no hair colour {name}"),
    }
}
