// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Looks for bald spots: a person's hair is dyed black, their head is drawn
//! from every side, and wherever the scalp of a full head of hair comes out
//! bright and reddish, skin shows through.
//!
//! `tests/no_bald_spots.rs` does this for everybody we have.

use crate::face_space::FaceRigError;
use crate::face_studio::{FaceDraft, FaceStudio, Look};
use crate::scalp_hair::{HairParams, HairStyle, above_hairline, scalp_weight};
use bevy_math::Vec3;

/// The sides a head is looked at from: name, turn and nod in degrees.
pub const SIDES: [(&str, f32, f32); 6] = [
    ("front", 0.0, 0.0),
    ("above", 0.0, 50.0),
    ("left", 90.0, 10.0),
    ("right", -90.0, 10.0),
    ("behind", 180.0, 0.0),
    ("behind, above", 180.0, 40.0),
];

/// More bare scalp than this reads as going bald. The fine line of a parting
/// stays below it.
pub const TOO_BARE: f32 = 0.02;

/// Skin below black hair is redder and brighter than this (8-bit red, and red
/// over blue).
const SKIN: [f32; 2] = [38.0, 1.2];

/// The bare share of the scalp (0 .. 1) as seen from each of [`SIDES`], for
/// the places where this cut should cover it. Empty for cuts that show skin
/// all over, such as a shaved head.
///
/// # Errors
/// If the head cannot be drawn.
pub fn bare_scalp(studio: &mut FaceStudio, draft: &FaceDraft) -> Result<Vec<(&'static str, f32)>, FaceRigError> {
    let mut draft = draft.clone();
    draft.looks.hair_colour = Some([0.008, 0.008, 0.009]);
    draft.looks.set("hair_dye", Some(1.0));
    let params = draft.resolve().params;
    if matches!(params.hair, HairStyle::None | HairStyle::Buzz) {
        return Ok(Vec::new());
    }
    // Clippers leave skin on purpose; longer hair has to cover.
    let plan = HairParams { style: params.hair, seed: params.seed, edit: params.hair_edit.clone(), ..HairParams::default() }.cut_plan();
    let long = |q: Vec3| plan.as_ref().is_none_or(|c| c.grows(q) > 0.95 && c.stroke_at(q).length > 1.5);
    // A line that went back at the temples with the years is forehead now. The
    // crown and the parting have to stay covered at any age.
    let line = params.hair_loss().temples();
    let forehead = |q: Vec3| line.at(q) > 0.05;
    let (head, mean, _) = studio.settled_head(&draft)?;
    // The ears, and what they hide from one side or another.
    let ear = |q: Vec3| q.x.abs() > 5.0 && q.y < 167.0 && (-3.5..7.0).contains(&q.z);
    let points: Vec<(Vec3, Vec3)> = mean
        .iter()
        .zip(head)
        .filter(|(q, _)| scalp_weight(**q) > 0.99 && above_hairline(**q).0 > 2.4 && !ear(**q) && !forehead(**q) && long(**q))
        .map(|(q, p)| (*q, *p))
        .collect();
    if points.len() < 40 {
        return Ok(Vec::new());
    }
    // The scalp bulges out from here, which tells what faces the camera. At
    // the very edge of the head a pixel is half hair, half forehead.
    let middle = Vec3::new(0.0, 164.5, 0.5);
    let mut out = Vec::new();
    for (name, yaw, pitch) in SIDES {
        let look = Look { width: 260, height: 260, yaw, pitch, zoom: 1.1, ..Look::default() };
        let picture = studio.draw(&draft, &look)?;
        let (mut seen, mut bare) = (0, 0);
        for (q, p) in &points {
            let at = picture.stage.place(*p);
            let away = picture.stage.turn * (*q - middle).normalize();
            if away.dot((picture.stage.camera.eye - at).normalize()) < 0.5 {
                continue;
            }
            let Some((x, y, _)) = picture.stage.camera.project(at, picture.width, picture.height) else { continue };
            if x < 0.0 || y < 0.0 || x as usize >= picture.width || y as usize >= picture.height {
                continue;
            }
            // A spot is a few millimetres wide; single hairs may stand apart.
            let skin = |dx: usize, dy: usize| {
                let (x, y) = (x as usize + dx, y as usize + dy);
                let i = 3 * (y.saturating_sub(1).min(picture.height - 1) * picture.width + x.saturating_sub(1).min(picture.width - 1));
                let (red, blue) = (f32::from(picture.rgb[i]), f32::from(picture.rgb[i + 2]));
                red > SKIN[0] && red > SKIN[1] * blue
            };
            seen += 1;
            bare += usize::from((0..9).filter(|k| skin(k % 3, k / 3)).count() >= 6);
        }
        if seen > 20 {
            out.push((name, bare as f32 / seen as f32));
        }
    }
    Ok(out)
}
