// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Persona's face parts on `foreplay-people` crowds.
//!
//! `foreplay-people` ships the MHR lod1 basis inside the crate; this bridge
//! turns that basis into a [`PersonaShapeSpace`] so Persona's [`FaceRig`]
//! (eyeballs, lashes, brows, the eye-opening cut) and [`ScalpHair`] run on
//! every [`Person`] without any data download. Vertex order is the same as
//! [`Person::skin`], so everything works on posed skin.

use crate::face_sculpt::{FaceSculpt, MEAN_HEIGHT_CM};
use crate::face_space::{EyeGlobe, FaceParams, FaceRig, FaceRigError, HairStrand, vertex_normals};
use crate::shape_space::ShapeTargets;
use crate::shape_space::{
    PersonaShapeSpace, REGION_ARM, REGION_THIGH_CORE, REGION_TORSO, REGION_UPPER_ARM_CORE,
    ShapeBlockKind, SparseShapeBlock,
};
use bevy_math::Vec3;
use foreplay_people::basis::{Basis, SparseBlock};
use foreplay_people::person::Rng;
use foreplay_people::{Person, PersonRecipe};
use std::sync::OnceLock;

fn v3(p: [f32; 3]) -> Vec3 {
    Vec3::new(p[0], p[1], p[2])
}

fn block(kind: ShapeBlockKind, b: &SparseBlock) -> SparseShapeBlock {
    SparseShapeBlock {
        kind,
        indices: b.index.clone(),
        shapes: b
            .shapes
            .iter()
            .map(|s| s.iter().map(|&p| v3(p)).collect())
            .collect(),
    }
}

/// Persona's shape space built from the people basis (cached).
///
/// # Panics
/// Never for the built-in basis (its indices are validated on load).
pub fn shape_space() -> &'static PersonaShapeSpace {
    static S: OnceLock<PersonaShapeSpace> = OnceLock::new();
    S.get_or_init(|| {
        let b = Basis::builtin();
        let names: Vec<&str> = b.joints.iter().map(|j| j.name.as_str()).collect();
        let arm = |n: &str| {
            [
                "uparm", "lowarm", "wrist", "pinky", "ring", "middle", "index", "thumb",
            ]
            .iter()
            .any(|s| n.contains(s))
        };
        let core = |v: usize, prefix: &str| -> f32 {
            (0..8)
                .filter(|&k| {
                    let n = names[b.skin_joints[v][k] as usize];
                    n == prefix || n.starts_with(&format!("{prefix}_twist"))
                })
                .map(|k| b.skin_weights[v][k])
                .sum()
        };
        let regions: Vec<u8> = (0..b.vertex_count())
            .map(|v| {
                let w: f32 = (0..8)
                    .filter(|&k| arm(names[b.skin_joints[v][k] as usize]))
                    .map(|k| b.skin_weights[v][k])
                    .sum();
                if core(v, "l_uparm") > 0.6 {
                    REGION_UPPER_ARM_CORE
                } else if w >= 0.2 {
                    REGION_ARM
                } else if core(v, "l_upleg") > 0.6 {
                    REGION_THIGH_CORE
                } else {
                    REGION_TORSO
                }
            })
            .collect();
        let mut s = PersonaShapeSpace::from_parts(
            b.base.iter().map(|&p| v3(p)).collect(),
            b.body
                .iter()
                .map(|c| c.iter().map(|&p| v3(p)).collect())
                .collect(),
            b.triangles.clone(),
            b.uvs.clone(),
            b.uv_triangles.clone(),
            regions,
        )
        .expect("people basis converts to a Persona shape space");
        s.blocks.push(block(ShapeBlockKind::HeadIdentity, &b.head));
        s.blocks
            .push(block(ShapeBlockKind::Expression, &b.expressions));
        s
    })
}

/// Persona's face rig for people (eye openings found once on the mean mesh).
///
/// # Errors
/// If the eye openings are not found on the basis mesh.
pub fn face_rig() -> Result<&'static FaceRig, FaceRigError> {
    static R: OnceLock<Result<FaceRig, FaceRigError>> = OnceLock::new();
    R.get_or_init(|| FaceRig::new(shape_space(), 1))
        .as_ref()
        .map_err(Clone::clone)
}

/// Eyes, lashes and brows for one posed person.
#[derive(Debug, Clone)]
pub struct PeopleFace {
    /// Both eyeballs (left, right), with iris and pupil sizes.
    pub eyes: [EyeGlobe; 2],
    /// Lash and brow hairs.
    pub hairs: Vec<HairStrand>,
    /// Skin triangles with the flat eye-closing triangles removed and the
    /// lip seam opened where the lips part.
    pub skin_triangles: Vec<[u32; 3]>,
    /// Iris colour, linear RGB.
    pub iris: [f32; 3],
}

/// Persona eyes, lashes and brows on `skin` (positions from
/// [`Person::skin`] / [`Person::animate`]); the eyes converge on `look_at`.
///
/// # Errors
/// If the face rig cannot be built.
pub fn people_face(
    person: &Person,
    skin: &[[f32; 3]],
    look_at: [f32; 3],
) -> Result<PeopleFace, FaceRigError> {
    let rig = face_rig()?;
    let pos: Vec<Vec3> = skin.iter().map(|&p| v3(p)).collect();
    let eyes = rig.eyes(&pos, v3(look_at));
    let normals = vertex_normals(&pos, &rig.skin_faces);
    let params = FaceParams {
        sex_spectrum: person.recipe.sex,
        ..FaceParams::default()
    };
    let mut hairs = rig.lashes(&pos, &normals, &eyes, person.recipe.seed as u32);
    hairs.extend(rig.brows(&pos, &normals, &params, &eyes));
    Ok(PeopleFace {
        eyes,
        hairs,
        skin_triangles: rig.visible_faces(&pos),
        iris: iris_colour(person.recipe.seed, person.recipe.skin_tone),
    })
}

/// Applies Persona's [`FaceSculpt`] sliders to a person's rest skin.
pub fn sculpt_face(person: &mut Person, sculpt: &FaceSculpt) {
    if sculpt.is_neutral() {
        return;
    }
    let base = &Basis::builtin().base;
    // The basis is in metres; sculpt offsets are centimetres on the MHR mean
    // (MEAN_HEIGHT_CM tall).
    let k = person.rest_height() / MEAN_HEIGHT_CM;
    let d: Vec<[f32; 3]> = base
        .iter()
        .map(|&m| {
            let o = sculpt.displacement_cm(v3(m) * 100.0) * k;
            [o.x, o.y, o.z]
        })
        .collect();
    person.add_rest_offsets(&d);
}

/// A natural sculpt for a recipe: finer, straighter noses than the scan
/// average, softer jaws and fuller lips for women, firmer jaws and brows for
/// men, plus a little per-seed variety.
#[must_use]
pub fn natural_sculpt(recipe: &PersonRecipe) -> FaceSculpt {
    let f = 1.0 - recipe.sex.clamp(0.0, 1.0);
    let m = 1.0 - f;
    let mut r = Rng::new(recipe.seed ^ 0x5C0F_7ACE);
    let mut s = FaceSculpt::default();
    let mut put = |k: &str, base: f32, sd: f32, r: &mut Rng| {
        s.set(k, base + sd * r.normal().clamp(-2.0, 2.0));
    };
    put("nose_classic", 0.5, 0.25, &mut r);
    put("nose_bridge_width", -0.45 - 0.15 * f, 0.15, &mut r);
    put("nose_tip_width", -0.45 - 0.2 * f, 0.15, &mut r);
    put("nose_width", -0.25 - 0.2 * f, 0.15, &mut r);
    put("nostril_flare", -0.2, 0.1, &mut r);
    put("nose_bridge", 0.2 + 0.1 * m, 0.2, &mut r);
    put("nose_tip_up", 0.15 * f, 0.15, &mut r);
    put("nose_hump", 0.0, 0.25 * m, &mut r);
    put("cheek_fullness", -0.3, 0.15, &mut r);
    put("cheekbone_height", 0.25 * f + 0.1, 0.15, &mut r);
    put("cheekbone_width", 0.1, 0.15, &mut r);
    put("jaw_width", 0.35 * m - 0.35 * f, 0.15, &mut r);
    put("jaw_angle", 0.5 * m - 0.1 * f, 0.15, &mut r);
    put("chin_width", 0.2 * m - 0.35 * f, 0.15, &mut r);
    put("chin_projection", 0.2 + 0.15 * m, 0.15, &mut r);
    put("brow_ridge", 0.35 * m - 0.3 * f, 0.15, &mut r);
    put("lip_fullness", 0.35 * f, 0.15, &mut r);
    put("eye_size", 0.15 * f, 0.1, &mut r);
    put("eye_tilt", 0.15 * f, 0.1, &mut r);
    put("face_width", -0.15 - 0.15 * f, 0.1, &mut r);
    s
}

/// A person with Persona's natural face sculpt applied.
///
/// # Errors
/// As [`Person::new`].
pub fn persona_person(recipe: &PersonRecipe) -> Result<Person, foreplay_people::PersonError> {
    let mut p = Person::new(recipe)?;
    sculpt_face(&mut p, &natural_sculpt(recipe));
    Ok(p)
}

/// Waist-to-hip girth ratios of Blender Studio's CC0 realistic base bodies
/// (measured on the 677k-vertex sculpts: female 65.0 / 96.5 cm, male
/// 80.3 / 98.3 cm). Our population average is 0.77 (women) and 0.97 (men).
pub const CC0_WAIST_HIP_FEMALE: f32 = 0.67;
/// See [`CC0_WAIST_HIP_FEMALE`].
pub const CC0_WAIST_HIP_MALE: f32 = 0.82;

/// A person whose waist (if wider) moves toward the proportions of the CC0 sculpted
/// bodies at the same height and mass (`shapeliness` 0 = scan average,
/// 1 = the sculpt's waist-to-hip ratio), with Persona's natural face sculpt.
/// Costs a tape-measure fit (tens of milliseconds) on top of [`Person::new`].
///
/// # Errors
/// As [`Person::new`].
pub fn shapely_person(
    recipe: &PersonRecipe,
    shapeliness: f32,
) -> Result<Person, foreplay_people::PersonError> {
    let base = Person::new(recipe)?;
    let space = shape_space();
    let now = space.measure(&space.evaluate(&base.body_coefficients, recipe.height_m));
    let m = recipe.sex.clamp(0.0, 1.0);
    let ideal = CC0_WAIST_HIP_FEMALE * (1.0 - m) + CC0_WAIST_HIP_MALE * m;
    let t = shapeliness.clamp(0.0, 1.0);
    let targets = ShapeTargets {
        body_fat: recipe.body_fat,
        // Only ever slims the waist: bodies already that shapely keep theirs.
        waist_cm: Some(
            now.waist_cm
                .min(now.waist_cm + (now.hips_cm * ideal - now.waist_cm) * t),
        ),
        hips_cm: Some(now.hips_cm),
        ..ShapeTargets::new(recipe.height_m * 100.0, base.mass_kg, recipe.sex)
    };
    let c = space.fit_targets(&targets, base.body_coefficients.len(), 0.5);
    let mut body = base.body_coefficients;
    for (b, v) in body.iter_mut().zip(c) {
        *b = v;
    }
    let mut p = Person::from_body_coefficients(recipe, body)?;
    sculpt_face(&mut p, &natural_sculpt(recipe));
    Ok(p)
}

/// An iris colour (linear RGB): brown is most common, lighter eyes more
/// likely with fair skin.
#[must_use]
pub fn iris_colour(seed: u64, skin_tone: f32) -> [f32; 3] {
    let r = ((seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as f32) / (1u64 << 24) as f32;
    let light = (0.55 - skin_tone).max(0.0) * 1.2;
    if r < light * 0.45 {
        [0.10, 0.20, 0.32] // blue
    } else if r < light * 0.8 {
        [0.14, 0.20, 0.10] // green / hazel
    } else if r < 0.75 {
        [0.16, 0.08, 0.035] // brown
    } else {
        [0.05, 0.025, 0.012] // dark brown
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_people::{Motion, PersonRecipe};

    #[test]
    fn people_get_persona_eyes_on_posed_skin() {
        let p = Person::new(&PersonRecipe::woman(3, 1.66, 60.0)).unwrap();
        let skin = p.animate(Motion::Walk, 0.3).unwrap();
        let f = people_face(&p, &skin, [0.0, 1.6, 3.0]).unwrap();
        for e in &f.eyes {
            assert!(
                (0.009..0.015).contains(&e.radius),
                "eye radius {}",
                e.radius
            );
            assert!(!e.indices.is_empty());
            assert!(
                e.centre.y > 1.4 && e.centre.y < 1.7,
                "eye height {}",
                e.centre.y
            );
        }
        assert!(f.eyes[0].centre.x > f.eyes[1].centre.x, "left eye on +X");
        assert!(f.hairs.len() > 200);
        assert!(f.skin_triangles.len() < p.triangles().len());
    }

    #[test]
    fn shapely_people_move_toward_cc0_waist_to_hip() {
        let space = shape_space();
        for (sex, ideal) in [(0.0, CC0_WAIST_HIP_FEMALE), (1.0, CC0_WAIST_HIP_MALE)] {
            let mut r = PersonRecipe::random(11);
            r.sex = sex;
            r.mass_kg = Some(29.0 * r.height_m * r.height_m);
            let t0 = std::time::Instant::now();
            let a = Person::new(&r).unwrap();
            let b = shapely_person(&r, 1.0).unwrap();
            let ma = space.measure(&space.evaluate(&a.body_coefficients, r.height_m));
            let mb = space.measure(&space.evaluate(&b.body_coefficients, r.height_m));
            let (ra, rb) = (ma.waist_cm / ma.hips_cm, mb.waist_cm / mb.hips_cm);
            println!(
                "sex {sex}: waist/hip {ra:.3} -> {rb:.3} (ideal {ideal}), mass {:.1} -> {:.1}, {:?}",
                a.mass_kg,
                b.mass_kg,
                t0.elapsed()
            );
            assert!(
                (rb - ideal).abs() < (ra - ideal).abs() * 0.7,
                "waist/hip {ra} -> {rb}"
            );
            assert!(
                (b.mass_kg - a.mass_kg).abs() / a.mass_kg < 0.04,
                "mass kept"
            );
        }
    }

    #[test]
    fn natural_sculpt_moves_the_face() {
        let r = PersonRecipe::woman(5, 1.65, 58.0);
        let a = Person::new(&r).unwrap();
        let b = persona_person(&r).unwrap();
        let moved = a
            .body
            .rest_positions
            .iter()
            .zip(&b.body.rest_positions)
            .filter(|(p, q)| (0..3).any(|k| (p[k] - q[k]).abs() > 5e-4))
            .count();
        assert!(moved > 200 && moved < 6000, "moved {moved}");
    }
}
