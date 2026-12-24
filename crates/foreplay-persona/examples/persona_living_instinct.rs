// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Renders photorealistic proof sheets of Persona's newest face set
//! (`latest_cast()` — `"lifelike"`: Elowen, Lucia, Maeve, Diego) driven live by
//! `foreplay-motion`'s `/rig/biped/face` `FaceInstinct` and `SpeechVisemeDriver`
//! composited with `foreplay-people`'s unified One-Blink `RestingFace` +
//! `MicroPulse` through `FaceStudio`'s real portrait renderer.

use std::path::PathBuf;

use foreplay_motion::{FaceContext, FaceInstinct, SpeechVisemeDriver};
use foreplay_people::{MicroPulse, MicroPulseKind};
use foreplay_persona::face_cast::{cast_member, default_cast_member, latest_cast_set};
use foreplay_persona::face_instinct_bridge::instinct_to_face_muscles;
use foreplay_persona::face_studio::{FaceDraft, FaceStudio, Look};
use foreplay_persona::PersonaShapeSpace;
use image::{Rgb, RgbImage};

fn finest_head() -> Option<PersonaShapeSpace> {
    let candidates = [
        std::env::var("FOREPLAY_PERSONA_PSSP").ok(),
        Some("crates/foreplay-persona/data/mhr_lod0.pssp".to_string()),
    ];
    for path in candidates.into_iter().flatten() {
        if let Ok(bytes) = std::fs::read(&path) {
            if let Ok(space) = PersonaShapeSpace::from_bytes(&bytes) {
                eprintln!("Using finest head PSSP: {path}");
                return Some(space);
            }
        }
    }
    None
}

fn blit(dst: &mut RgbImage, ox: u32, oy: u32, w: usize, h: usize, rgb: &[u8]) {
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) * 3;
            dst.put_pixel(ox + x as u32, oy + y as u32, Rgb([rgb[idx], rgb[idx + 1], rgb[idx + 2]]));
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let out_dir = PathBuf::from(
        std::env::args()
            .nth(1)
            .unwrap_or_else(|| "/tmp/genny-v5-proof".to_string()),
    );
    std::fs::create_dir_all(&out_dir)?;

    let (set_name, _) = latest_cast_set();
    let default_who = default_cast_member();
    eprintln!(
        "Newest face set: `{set_name}` | default face: `{}`",
        default_who.name
    );

    let mut studio = FaceStudio::new(finest_head());
    let instinct = FaceInstinct::train_default_starter();

    // 1. 4-panel newest LIFELIKE cast driven by FaceInstinct warm smile
    let cast_names = ["Elowen", "Lucia", "Maeve", "Diego"];
    let smile_ctx = FaceContext {
        valence: 0.85,
        arousal: 0.45,
        social_smile: 0.90,
        ..FaceContext::default()
    };
    let mut smile_state = instinct.predict(&smile_ctx);
    // Gentle open-eye smile (matches Persona's open-eye smile tuning).
    smile_state.values[10] = 0.0;
    smile_state.values[11] = 0.0;
    let smile_muscles = instinct_to_face_muscles(&smile_state);

    let (tw, th, pad) = (320usize, 380usize, 8usize);
    let mut cast_sheet = RgbImage::from_pixel(
        (cast_names.len() * tw + (cast_names.len() + 1) * pad) as u32,
        (th + 2 * pad) as u32,
        Rgb([28, 30, 36]),
    );
    for (i, name) in cast_names.iter().enumerate() {
        let who = cast_member(name).unwrap_or(default_who);
        let draft = FaceDraft::of(who.name).unwrap_or_default();
        let look = Look {
            width: tw,
            height: th,
            muscles: smile_muscles,
            alive: Some(0.0),
            hair: true,
            fine: true,
            ..Look::default()
        };
        let pic = studio.draw(&draft, &look)?;
        blit(
            &mut cast_sheet,
            (pad + i * (tw + pad)) as u32,
            pad as u32,
            pic.width,
            pic.height,
            &pic.rgb,
        );
    }
    let cast_png = out_dir.join("persona_lifelike_cast.png");
    cast_sheet.save(&cast_png)?;
    eprintln!("Wrote {}", cast_png.display());

    // 2. 6-frame default newest face (Elowen) speaking with unified RestingFace
    //    One-Blink + timed FlashSmile pulse (zero duplicate blink layering).
    let draft = FaceDraft::default();
    let speech = SpeechVisemeDriver::from_text("Hello world! Amazing!", 2.0, 30.0);
    let flash_pulse = Some(MicroPulse {
        kind: MicroPulseKind::FlashSmile,
        start_s: 20.0 / 30.0,
        duration_s: 0.32,
        peak: 0.72,
    });
    let sample_frames = [0usize, 10, 22, 34, 46, 56];
    let mut tl_sheet = RgbImage::from_pixel(
        (sample_frames.len() * tw + (sample_frames.len() + 1) * pad) as u32,
        (th + 2 * pad) as u32,
        Rgb([28, 30, 36]),
    );
    let mut panel = 0usize;
    for (fi, base) in speech.iter().enumerate().take(60) {
        if panel < sample_frames.len() && fi == sample_frames[panel] {
            let look = Look {
                width: tw,
                height: th,
                muscles: instinct_to_face_muscles(base),
                alive: Some(fi as f32 / 30.0),
                pulse: flash_pulse,
                hair: true,
                fine: true,
                ..Look::default()
            };
            let pic = studio.draw(&draft, &look)?;
            blit(
                &mut tl_sheet,
                (pad + panel * (tw + pad)) as u32,
                pad as u32,
                pic.width,
                pic.height,
                &pic.rgb,
            );
            panel += 1;
        }
    }
    let tl_png = out_dir.join("persona_lifelike_speech.png");
    tl_sheet.save(&tl_png)?;
    eprintln!("Wrote {}", tl_png.display());
    Ok(())
}
