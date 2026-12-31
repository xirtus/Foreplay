// SPDX-License-Identifier: GPL-3.0-only
//! Draws the sheets of small pictures that come with the tool:
//! `cargo run --release -p foreplay-face-studio --example cards -- DIR [KIND…]`,
//! then copy them into `crates/foreplay-face-studio/assets`.

use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use foreplay_face_studio::body::{BodyLook, BodyStudio};
use foreplay_face_studio::cards::{ROW, cell, shot, subject};
use foreplay_face_studio::clothes::{card_look, every_outfit, every_piece, shown_on_a_man};
use foreplay_people::tailored::{Outfit, Own};
use foreplay_people::{BODY_TYPES, Expression};
use foreplay_persona::PersonaShapeSpace;
use foreplay_persona::face_cast::measured_cast;
use foreplay_persona::face_studio::{FaceStudio, Look};
use foreplay_persona::person_draft::PersonDraft;
use foreplay_persona::person_looks::{LOOK_PRESETS, LookArea, hair_name, hair_styles};

fn names(kind: &str) -> Vec<String> {
    let all: Vec<&'static str> = match kind {
        "outfit" => return every_outfit().iter().map(|o| o.name.clone()).collect(),
        "piece" => return every_piece().map(|p| p.name().to_owned()).collect(),
        "person" => measured_cast().map(|c| c.name).collect(),
        "hair" => hair_styles().map(hair_name).collect(),
        "teeth" => LOOK_PRESETS
            .iter()
            .filter(|p| p.area == LookArea::Teeth)
            .map(|p| p.name)
            .collect(),
        "make-up" => LOOK_PRESETS
            .iter()
            .filter(|p| p.area == LookArea::MakeUp)
            .map(|p| p.name)
            .collect(),
        "feeling" => Expression::ALL.into_iter().map(Expression::name).collect(),
        _ => BODY_TYPES.iter().map(|b| b.name).collect(),
    };
    all.into_iter().map(str::to_owned).collect()
}

/// Somebody in an outfit, or in one piece and plain things.
fn wearer(kind: &str, name: &str) -> (PersonDraft, BodyLook) {
    let own = Own::new(name).filter(|_| kind == "piece");
    let (man, wear) = match &own {
        Some(_) => {
            let with = match name {
                "suit jacket" => Some("dress shirt"),
                "overalls" => Some("t-shirt"),
                "fishnets" => Some("denim shorts"),
                _ => None,
            };
            // inner first
            let all: Vec<&str> = if name == "fishnets" {
                std::iter::once(name).chain(with).collect()
            } else {
                with.into_iter().chain([name]).collect()
            };
            (shown_on_a_man(name), Outfit::of(&all))
        }
        None => {
            let all = every_outfit();
            let o = all.iter().find(|o| o.name == name).expect("an outfit");
            (o.on_a_man(), o.wear.clone())
        }
    };
    let mut p = PersonDraft::of(if man { "Mateo" } else { "Selene" }).expect("cast");
    p.wear = wear;
    (p, card_look(own.as_ref()))
}

/// One picture at twice its size, made small: smooth edges for little time.
fn draw(kind: &str, name: &str, face: &mut FaceStudio, body: &mut BodyStudio) -> image::RgbImage {
    let [w, h] = cell(kind);
    let (width, height) = (w * 2, h * 2);
    let rgb = if kind == "build" {
        let man = BODY_TYPES.iter().any(|b| b.name == name && b.sex > 0.5);
        let mut p = PersonDraft::of(if man { "Mateo" } else { "Selene" }).expect("cast");
        p.body.build = BODY_TYPES.iter().find(|b| b.name == name).map(|b| b.name);
        body.draw(
            &p,
            &BodyLook {
                width,
                height,
                fine: true,
                ..BodyLook::default()
            },
        )
        .expect("a body")
        .rgb
    } else if matches!(kind, "outfit" | "piece") {
        let (p, look) = wearer(kind, name);
        let look = BodyLook {
            width,
            height,
            ..look
        };
        body.draw(&p, &look).expect("a dressed body").rgb
    } else {
        let (draft, muscles) = subject(kind, name).expect("a name of this kind");
        face.draw(
            &draft,
            &Look {
                width,
                height,
                muscles,
                fine: true,
                ..shot(kind)
            },
        )
        .expect("a face")
        .rgb
    };
    let img = image::RgbImage::from_raw(width as u32, height as u32, rgb).expect("size");
    image::imageops::resize(
        &img,
        w as u32,
        h as u32,
        image::imageops::FilterType::Triangle,
    )
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dir = Path::new(args.first().map_or("cards", String::as_str));
    std::fs::create_dir_all(dir).expect("make the folder");
    let kinds: Vec<&str> = if args.len() > 1 {
        args[1..].iter().map(String::as_str).collect()
    } else {
        vec![
            "person", "hair", "teeth", "make-up", "feeling", "build", "outfit", "piece",
        ]
    };
    let space = std::fs::read("assets/persona/mhr_lod0_face.pssp")
        .ok()
        .and_then(|b| PersonaShapeSpace::from_bytes(&b).ok());
    let (mut face, mut body) = (FaceStudio::new(space), BodyStudio::default());
    for kind in kinds {
        let all = names(kind);
        let [w, h] = cell(kind).map(|v| v as u32);
        let mut sheet = image::RgbImage::new(
            w * ROW.min(all.len()) as u32,
            h * all.len().div_ceil(ROW) as u32,
        );
        // Clothes hang on one core each, so several are dressed at a time.
        let clothes = matches!(kind, "outfit" | "piece");
        let next = AtomicUsize::new(0);
        let shared = Mutex::new(&mut sheet);
        let work = |face: &mut FaceStudio, body: &mut BodyStudio| {
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(n) = all.get(i) else {
                    return;
                };
                let img = draw(kind, n, face, body);
                image::imageops::replace(
                    *shared.lock().expect("the sheet"),
                    &img,
                    i64::from(w) * (i % ROW) as i64,
                    i64::from(h) * (i / ROW) as i64,
                );
                println!("{kind} {n}");
            }
        };
        std::thread::scope(|s| {
            for _ in 1..if clothes { 4 } else { 1 } {
                s.spawn(|| work(&mut FaceStudio::new(None), &mut BodyStudio::default()));
            }
            work(&mut face, &mut body);
        });
        let mut jpg = std::io::Cursor::new(Vec::new());
        sheet
            .write_with_encoder(image::codecs::jpeg::JpegEncoder::new_with_quality(
                &mut jpg, 88,
            ))
            .expect("jpg");
        std::fs::write(dir.join(format!("{kind}.jpg")), jpg.into_inner()).expect("write");
        std::fs::write(dir.join(format!("{kind}.txt")), all.join("\n")).expect("write");
        println!("{kind}: {}", all.len());
    }
}
