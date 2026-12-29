// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Procedural eyes for imported Persona characters.
//!
//! An imported head brings eyeballs drawn with the generic PBR material and a
//! painted iris texture. Here the eyeball maps are replaced by maps baked
//! from `foreplay-eyes` (grown iris, vessels, limbal ring, ordered
//! occlusion) in the same "front projection" UV layout, so every imported
//! character gets the shared eyes.
//!
//! `FOREPLAY_PERSONA_EYES=source` keeps the imported textures;
//! `FOREPLAY_PERSONA_EYE_COLOUR` picks the colour (blue, grey, green, hazel,
//! amber, light_brown, brown, dark_brown); `FOREPLAY_PERSONA_EYE_SEED` the detail.

use std::sync::{Arc, Mutex, OnceLock};

use foreplay_eyes::{EyeRecipe, IrisPreset, UvLayout};
use foreplay_render::{ImportedImage, ImportedPbrTextures};

/// Which eyeball an imported mesh name is, if any.
pub(super) fn eyeball_side(name: &str) -> Option<bool> {
    if name.starts_with("eyeLeft") {
        Some(true)
    } else if name.starts_with("eyeRight") {
        Some(false)
    } else {
        None
    }
}

/// Whether imported eyeballs get the procedural maps.
pub(super) fn procedural_eyes_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("FOREPLAY_PERSONA_EYES").as_deref() != Ok("source"))
}

fn colour() -> IrisPreset {
    match std::env::var("FOREPLAY_PERSONA_EYE_COLOUR").as_deref() {
        Ok("blue") => IrisPreset::Blue,
        Ok("grey") => IrisPreset::Grey,
        Ok("green") => IrisPreset::Green,
        Ok("amber") => IrisPreset::Amber,
        Ok("light_brown") => IrisPreset::LightBrown,
        Ok("brown") => IrisPreset::Brown,
        Ok("dark_brown") => IrisPreset::DarkBrown,
        _ => IrisPreset::Hazel,
    }
}

/// Imported eyeball UV layout measured on the imported eye texture:
/// gaze at UV (0.5, 0.5), limbus 0.167 UV, pupil 0.052 UV.
const IMPORTED_LAYOUT: UvLayout = UvLayout { centre: [0.5, 0.5], limbus_uv: 0.167, flip_u: false, v_down: true };

/// Maps for the (left, right) eyeball, baked once per process.
pub(super) fn eyeball_maps(left: bool) -> Arc<ImportedPbrTextures> {
    type Pair = (Arc<ImportedPbrTextures>, Arc<ImportedPbrTextures>);
    static CACHE: OnceLock<Mutex<Option<Pair>>> = OnceLock::new();
    let mut guard = CACHE.get_or_init(|| Mutex::new(None)).lock().expect("eye cache");
    let pair = guard.get_or_insert_with(|| {
        let seed = std::env::var("FOREPLAY_PERSONA_EYE_SEED").ok().and_then(|v| v.parse().ok()).unwrap_or(21);
        let mut recipe = EyeRecipe::preset(colour(), seed);
        // The imported texture's pupil (0.052 / 0.167 of the limbus) in mm.
        recipe.anatomy.pupil_radius = recipe.anatomy.limbus_radius * 0.052 / 0.167 * 0.95;
        let (mut l, mut r) = recipe.build_pair();
        for e in [&mut l, &mut r] {
            // The upper lid rests about 1.6 mm lower (blink rest in glb.rs),
            // so its shadow starts lower on the ball, and it hides the real
            // glint: paint a small catchlight on the upper pupil edge.
            e.surface.lid_shadow_top = -0.01;
            let pr = e.anatomy.pupil_radius;
            e.surface.catchlight = Some((-0.55 * pr, 0.75 * pr, 0.35));
        }
        let bake = |eye: &foreplay_eyes::Eye| {
            // The renderer has no socket occlusion of its own around the eye.
            let t = eye.bake(&IMPORTED_LAYOUT, 2048, 0.45);
            let img = |rgba: Vec<u8>| ImportedImage::new(t.size, t.size, rgba).expect("eye map");
            let roughness = img(t.roughness.clone()).with_packed_metallic_roughness();
            Arc::new(ImportedPbrTextures {
                albedo: Some(img(t.albedo.clone())),
                // No normal map: the iris relief lies under the smooth
                // cornea, whose normals carry the highlight.
                normal: None,
                roughness: Some(roughness),
                ambient_occlusion: Some(img(t.occlusion.clone())),
                ..Default::default()
            })
        };
        (bake(&l), bake(&r))
    });
    if left { pair.0.clone() } else { pair.1.clone() }
}

/// Push the iris part of an imported eyeball back to where a real iris sits:
/// a nearly flat disc ~2.5 mm behind the cornea, resting on the lens. The
/// iris then moves against the white with the view (parallax) and catches
/// the lid's shadow the way a real one does, instead of reading as a picture
/// printed on a ball. The vertices keep the authored (corneal) normals, so
/// the light and the corneal highlight still sit on the clear dome.
///
/// `rest` and `positions` are the primitive's local positions (rest pose and
/// current), `uvs` its front-projection UVs.
pub(super) fn recess_iris(positions: &mut [bevy_math::Vec3], rest: &mut [bevy_math::Vec3], uvs: &[[f32; 2]]) {
    use bevy_math::Vec3;
    let limbus_uv = IMPORTED_LAYOUT.limbus_uv;
    if uvs.len() != rest.len() || rest.len() < 32 {
        return;
    }
    let ruv = |i: usize| (uvs[i][0] - 0.5).hypot(uvs[i][1] - 0.5);
    // Globe centre: least-squares sphere through the white (away from the
    // corneal bulge).
    let white: Vec<Vec3> = (0..rest.len()).filter(|&i| (0.22..0.4).contains(&ruv(i))).map(|i| rest[i]).collect();
    let Some(centre) = sphere_centre(&white) else { return };
    let front: Vec3 = (0..rest.len()).filter(|&i| ruv(i) < 0.04).map(|i| rest[i] - centre).sum();
    let Some(g) = front.try_normalize() else { return };
    let ring: Vec<(f32, f32)> = (0..rest.len())
        .filter(|&i| (ruv(i) - limbus_uv).abs() < 0.012)
        .map(|i| {
            let q = rest[i] - centre;
            let z = q.dot(g);
            (z, (q - g * z).length())
        })
        .collect();
    if ring.is_empty() {
        return;
    }
    let z_limbus = ring.iter().map(|r| r.0).sum::<f32>() / ring.len() as f32;
    let r_limbus = ring.iter().map(|r| r.1).sum::<f32>() / ring.len() as f32;
    // Our anatomy, scaled to this eye's limbus.
    let a = foreplay_eyes::EyeAnatomy::default();
    let k = r_limbus / a.limbus_radius;
    let pupil = a.limbus_radius * 0.052 / limbus_uv * k;
    for i in 0..rest.len() {
        let t = ruv(i);
        if t >= limbus_uv {
            continue;
        }
        let q = rest[i] - centre;
        let z = q.dot(g);
        let lat = q - g * z;
        let s = ((lat.length() - pupil) / (r_limbus - pupil)).clamp(0.0, 1.0);
        let depth = (a.iris_root_depth - a.iris_bow * (1.0 - s).powf(1.6)) * k;
        // Ease into the recess over the last 4 % of the radius (the limbal wall).
        let w = foreplay_eyes::noise::smoothstep(limbus_uv, limbus_uv * 0.96, t);
        let z_new = z + ((z_limbus - depth) - z) * w;
        let delta = g * (z_new - z);
        rest[i] += delta;
        positions[i] += delta;
    }
}

fn sphere_centre(p: &[bevy_math::Vec3]) -> Option<bevy_math::Vec3> {
    use bevy_math::{Mat3, Vec3};
    if p.len() < 8 {
        return None;
    }
    // |x - c|^2 = r^2 -> 2 x.c + (r^2 - |c|^2) = |x|^2; solve the 4x4 normal
    // equations by eliminating the constant (subtract the mean).
    let n = p.len() as f32;
    let mean = p.iter().copied().sum::<Vec3>() / n;
    let mean_sq = p.iter().map(|x| x.length_squared()).sum::<f32>() / n;
    let mut m = Mat3::ZERO;
    let mut b = Vec3::ZERO;
    for x in p {
        let d = *x - mean;
        let rhs = x.length_squared() - mean_sq;
        m += Mat3::from_cols(d * (2.0 * d.x), d * (2.0 * d.y), d * (2.0 * d.z));
        b += d * rhs;
    }
    (m.determinant().abs() > 1e-18).then(|| m.inverse() * b)
}

