// SPDX-License-Identifier: GPL-3.0-only
//! Draws the sheets of small pictures that come with the tool:
//! `cargo run --release -p foreplay-face-studio --example cards -- DIR [KIND…]`,
//! then copy them into `crates/foreplay-face-studio/assets`.

use std::path::Path;

use foreplay_face_studio::body::{BodyLook, BodyStudio};
use foreplay_face_studio::cards::{ROW, cell, shot, subject};
use foreplay_people::{BODY_TYPES, Expression};
use foreplay_persona::PersonaShapeSpace;
use foreplay_persona::face_cast::latest_cast;
use foreplay_persona::face_studio::{FaceStudio, Look};
use foreplay_persona::person_draft::PersonDraft;
use foreplay_persona::person_looks::{LOOK_PRESETS, LookArea, hair_name, hair_styles};

fn names(kind: &str) -> Vec<&'static str> {
    match kind {
        "person" => latest_cast().iter().map(|c| c.name).collect(),
        "hair" => hair_styles().map(hair_name).collect(),
        "teeth" => LOOK_PRESETS
            .iter()
            .filter(|p| p.area == LookArea::Teeth)
            .map(|p| p.name)
            .collect(),
        "feeling" => Expression::ALL.into_iter().map(Expression::name).collect(),
        _ => BODY_TYPES.iter().map(|b| b.name).collect(),
    }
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
        vec!["person", "hair", "teeth", "feeling", "build"]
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
        for (i, n) in all.iter().enumerate() {
            let img = draw(kind, n, &mut face, &mut body);
            image::imageops::replace(
                &mut sheet,
                &img,
                i64::from(w) * (i % ROW) as i64,
                i64::from(h) * (i / ROW) as i64,
            );
        }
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
