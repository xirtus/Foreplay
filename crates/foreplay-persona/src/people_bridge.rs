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

use crate::anatomy::{DefinitionParams, PersonaRig, sculpt_definition};
use crate::face_form::FormMix;
use crate::face_range::FaceRange;
use crate::face_tissue::{FaceTissue, SCANNED};
use crate::lid_seal::{LidSeal, squeeze};
use crate::lid_shape::EyeShape;
use crate::lip_seal::{LipSeal, held_shut};
use crate::face_sculpt::{FaceSculpt, MEAN_HEIGHT_CM, SCULPT_CONTROLS};
use crate::haircut::Haircut;
use crate::scalp_hair::{GrownStrand, HairPaint, HairParams, HairStyle, ScalpHair};
use crate::face_space::{BrowShape, EyeGlobe, FaceParams, FaceRig, FaceRigError, HairStrand, IrisColour, vertex_normals, whole_mouth_seam};
use crate::shape_space::ShapeTargets;
use crate::shape_space::{
    PersonaShapeSpace, REGION_ARM, REGION_THIGH_CORE, REGION_TORSO, REGION_UPPER_ARM_CORE,
    ShapeBlockKind, SparseShapeBlock,
};
use bevy_math::Vec3;
use foreplay_people::basis::{Basis, HeadSculpts, SparseBlock};
use foreplay_people::person::Rng;
use foreplay_people::scan_face::SCAN_EXPRESSIONS;
use foreplay_people::{FaceMuscles, Muscle, Person, PersonRecipe, ScanExpression, ScanFaces};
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

/// Carries head shapes from the people basis (lod1) to another MHR mesh of the
/// same mean head, such as lod0's 73k-vertex face. Each vertex blends the
/// nearest lod1 vertices that face the same way, so the two lips and the two
/// lids, which touch but face each other, never pull on one another.
#[derive(Clone, Debug)]
pub struct HeadCarry {
    /// Lod1 vertices and weights for each vertex of the other mesh.
    from: Vec<Vec<(u32, f32)>>,
}

impl HeadCarry {
    /// Finds the partners for a mesh's `mean` vertices (metres) and triangles.
    #[must_use]
    pub fn new(mean: &[Vec3], faces: &[[u32; 3]]) -> Self {
        const CELL: f32 = 0.01;
        let base = &Basis::builtin().base;
        let coarse: Vec<Vec3> = base.iter().map(|&p| v3(p)).collect();
        let coarse_n = vertex_normals(&coarse, &shape_space().faces);
        let fine_n = vertex_normals(mean, faces);
        let key = |p: Vec3| (p / CELL).floor().as_ivec3();
        let mut grid: std::collections::HashMap<bevy_math::IVec3, Vec<usize>> =
            std::collections::HashMap::new();
        for (i, p) in base.iter().enumerate().filter(|(_, p)| p[1] > 1.35) {
            grid.entry(key(v3(*p))).or_default().push(i);
        }
        let partners = |(&p, &n): (&Vec3, &Vec3)| {
            let mut near: Vec<(u32, f32)> = Vec::new();
            if p.y < 1.36 {
                return near;
            }
            let k = key(p);
            // The scalp's vertices lie far apart, so the reach grows there.
            let scalp = ((p.y - 1.655) / 0.03).max((0.06 - p.z) / 0.04).clamp(0.0, 1.0);
            let reach = CELL * (1.0 + 2.0 * scalp);
            let r = (reach / CELL).ceil() as i32;
            let mut weight = 0.0_f32;
            for x in -r..=r {
                for y in -r..=r {
                    for z in -r..=r {
                        let cell = grid.get(&(k + bevy_math::IVec3::new(x, y, z)));
                        for &i in cell.into_iter().flatten() {
                            let d2 = (v3(base[i]) - p).length_squared();
                            let fade = (1.0 - d2 / (reach * reach)).max(0.0);
                            let same = n.dot(coarse_n[i]).max(0.02).powi(3);
                            let w = same * fade * fade / (d2 + 1e-6);
                            if w > 0.0 {
                                near.push((i as u32, w));
                                weight += w;
                            }
                        }
                    }
                }
            }
            for (_, w) in &mut near {
                *w /= weight;
            }
            near
        };
        Self {
            from: mean.iter().zip(&fine_n).map(partners).collect(),
        }
    }

    /// `offsets` (one per lod1 vertex) at every vertex of the other mesh.
    #[must_use]
    pub fn apply(&self, offsets: &[[f32; 3]]) -> Vec<Vec3> {
        let blend = |near: &Vec<(u32, f32)>| {
            near.iter().map(|&(i, w)| v3(offsets[i as usize]) * w).sum()
        };
        self.from.iter().map(blend).collect()
    }
}

/// The CC0 head sculpts carried onto another MHR mesh of the same mean head
/// (see [`HeadCarry`]), as offsets in metres per vertex of `mean`.
#[must_use]
pub fn cc0_head_offsets(mean: &[Vec3], faces: &[[u32; 3]], sex: f32) -> Vec<Vec3> {
    let mut off = vec![[0.0_f32; 3]; Basis::builtin().base.len()];
    HeadSculpts::builtin().add_into(&mut off, sex, 1.0);
    HeadCarry::new(mean, faces).apply(&off)
}

/// A scanned face ([`ScanFaces`] numbers) carried onto another MHR mesh of the
/// same mean head, as offsets in metres per vertex of `mean`.
#[must_use]
pub fn scan_face_offsets(mean: &[Vec3], faces: &[[u32; 3]], face: &[f32]) -> Vec<Vec3> {
    let mut off = vec![[0.0_f32; 3]; Basis::builtin().base.len()];
    ScanFaces::builtin().add_into(&mut off, face, 1.0);
    HeadCarry::new(mean, faces).apply(&off)
}

/// A scanned expression carried onto another MHR mesh of the same mean head,
/// as offsets in metres per vertex of `mean` at full strength.
#[must_use]
pub fn scan_expression_offsets(
    mean: &[Vec3],
    faces: &[[u32; 3]],
    expression: ScanExpression,
) -> Vec<Vec3> {
    let mut off = vec![[0.0_f32; 3]; Basis::builtin().base.len()];
    let mut w = [0.0; SCAN_EXPRESSIONS];
    w[expression as usize] = 1.0;
    let shapes = &ScanFaces::builtin().expressions;
    shapes.add_into(&mut off, &w, 1.0);
    HeadCarry::new(mean, faces).apply(&off)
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
    /// Lash hairs first (`hairs[..lash_count]`), then brow hairs.
    pub hairs: Vec<HairStrand>,
    /// How many of `hairs` are lashes (draw them near-black, brows in the hair colour).
    pub lash_count: usize,
    /// Skin triangles with the flat eye-closing triangles removed and the
    /// lip seam opened where the lips part.
    pub skin_triangles: Vec<[u32; 3]>,
    /// Iris colour, linear RGB.
    pub iris: [f32; 3],
}

/// Lash length for a build: women's full, men's a good deal shorter.
#[must_use]
pub fn lash_length(sex: f32) -> f32 {
    1.0 - 0.45 * sex.clamp(0.0, 1.0)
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
    let params = FaceParams {
        sex_spectrum: person.recipe.sex,
        ..FaceParams::default()
    };
    people_face_styled(person, skin, look_at, &params)
}

/// As [`people_face`], with brows (shape, fullness) from `params`, for
/// example a [`crate::face_cast::CastMember::params`] look.
///
/// # Errors
/// If the face rig can't be built.
pub fn people_face_styled(
    person: &Person,
    skin: &[[f32; 3]],
    look_at: [f32; 3],
    params: &FaceParams,
) -> Result<PeopleFace, FaceRigError> {
    let rig = face_rig()?;
    let pos: Vec<Vec3> = skin.iter().map(|&p| v3(p)).collect();
    let mut eyes = rig.eyes(&pos, v3(look_at));
    for eye in &mut eyes {
        params.dress_eye(eye);
    }
    let normals = vertex_normals(&pos, &rig.skin_faces);
    let mut hairs: Vec<HairStrand> = rig
        .natural_lashes(&normals, &eyes, person.recipe.sex, person.recipe.seed as u32);
    let lash_count = hairs.len();
    hairs.extend(rig.brows(&pos, &normals, params, &eyes));
    Ok(PeopleFace {
        eyes,
        hairs,
        lash_count,
        skin_triangles: rig.visible_faces(&pos),
        iris: iris_colour(person.recipe.seed, person.recipe.skin_tone),
    })
}

/// Applies Persona's [`FaceSculpt`] sliders to a person's rest skin, and shapes
/// the eye corners as [`FaceRig::evaluate`] does.
pub fn sculpt_face(person: &mut Person, sculpt: &FaceSculpt) {
    let base = &Basis::builtin().base;
    // The basis is in metres; sculpt offsets are centimetres on the MHR mean
    // (MEAN_HEIGHT_CM tall).
    let k = person.rest_height() / MEAN_HEIGHT_CM;
    let d: Vec<[f32; 3]> = base
        .iter()
        .map(|&m| {
            let m = v3(m) * 100.0;
            let o = (sculpt.displacement_cm(m) + crate::face_sculpt::eye_corner_cm(m)) * k;
            [o.x, o.y, o.z]
        })
        .collect();
    person.add_rest_offsets(&d);
}

/// Gives a person's rest skin the eye opening of `shape`, as
/// [`FaceRig::evaluate`] does. Call it once, after the face is set.
pub fn shape_eyes(person: &mut Person, shape: EyeShape) {
    let Ok(rig) = face_rig() else {
        return;
    };
    let before: Vec<Vec3> = person.body.rest_positions.iter().map(|&p| v3(p)).collect();
    let mut after = before.clone();
    for (i, d) in crate::lid_shape::almond_offsets(shape, &rig.eyes, &before, 0.0) {
        after[i] += d;
    }
    crate::lid_shape::smooth_lids(&rig.eyes, &rig.skin_faces, &mut after);
    let d: Vec<[f32; 3]> = after.iter().zip(&before).map(|(a, b)| (*a - *b).to_array()).collect();
    person.add_rest_offsets(&d);
}

/// A named face style: the [`FaceSculpt`] slider values it starts from, and how much of the CC0 head sculpt goes under them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FaceLook {
    /// Name for menus and command lines.
    pub name: &'static str,
    /// Share of the CC0 head sculpt (0 .. 1).
    pub sculpted_head: f32,
    /// `(control, value)`; controls not listed start at 0.
    pub sliders: &'static [(&'static str, f32)],
}

/// The light-hearted face styles behind the "cavepeople" cast: two for women,
/// then three for men. (Crowds use the true-to-life [`crate::face_form`]s.)
pub const FACE_LOOKS: [FaceLook; 5] = [
    // Tall round lids, a small nose and mouth, a tapered jaw, a slim neck.
    FaceLook {
        name: "soft",
        sculpted_head: 0.2,
        sliders: &[
            ("head_width", -0.9),
            ("feature_level", -0.7),
            ("face_taper", 0.6),
            ("neck_width", -0.8),
            ("eye_open", 0.6),
            ("eye_size", 0.3),
            ("brow_ridge", -0.4),
            ("nose_width", -0.75),
            ("nostril_flare", -0.3),
            ("nose_bridge_width", -0.45),
            ("nose_tip_width", -0.6),
            ("nose_tip_up", 0.3),
            ("mouth_width", -0.55),
            ("lip_fullness", 0.6),
            ("cheekbone_width", 0.2),
            ("jaw_width", -0.45),
            ("chin_width", -0.55),
        ],
    },
    // A long narrow head, low hooded brows, a straight strong nose, a wide
    // mouth and a clear jaw line.
    FaceLook {
        name: "striking",
        sculpted_head: 0.5,
        sliders: &[
            ("head_width", -1.3),
            ("feature_level", -0.2),
            ("face_taper", 0.25),
            ("neck_width", -1.0),
            ("eye_open", 0.1),
            ("eye_size", 0.35),
            ("eye_depth", 0.5),
            ("eye_tilt", 0.3),
            ("brow_height", -0.5),
            ("brow_ridge", 0.2),
            ("nose_classic", 0.7),
            ("nose_length", 0.4),
            ("nose_width", -0.5),
            ("nose_bridge_width", -0.4),
            ("nose_tip_width", -0.5),
            ("nose_bridge", 0.4),
            ("mouth_width", 0.1),
            ("lip_fullness", 0.65),
            ("cheek_fullness", -0.7),
            ("cheekbone_width", 0.5),
            ("cheekbone_height", 0.4),
            ("jaw_angle", 0.3),
            ("jaw_width", -0.15),
            ("chin_length", 0.4),
        ],
    },
    // A broad jaw and cheekbones, from the CC0 male sculpt.
    FaceLook {
        name: "strong",
        sculpted_head: 1.0,
        sliders: &[
            ("face_length", -0.8),
            ("jaw_width", -0.3),
            ("feature_level", -0.5),
            ("chin_length", -0.2),
            ("head_width", -0.9),
            ("face_width", -0.6),
            ("face_taper", 0.5),
            ("neck_width", -1.0),
            ("eye_open", 0.4),
            ("eye_size", 0.25),
            ("nose_width", -0.7),
            ("nostril_flare", -0.3),
            ("nose_bridge_width", -0.4),
            ("nose_tip_width", -0.5),
            ("nose_bridge", 0.2),
            ("mouth_width", -0.2),
            ("lip_fullness", 0.35),
            ("jaw_angle", 0.4),
            ("cheek_fullness", -0.9),
            ("cheekbone_width", 0.3),
            ("brow_ridge", 0.2),
        ],
    },
    // A leaner, longer face with a straight nose and deeper eyes.
    FaceLook {
        name: "lean",
        sculpted_head: 0.9,
        sliders: &[
            ("face_length", -0.5),
            ("feature_level", -0.4),
            ("head_width", -1.2),
            ("face_width", -0.8),
            ("face_taper", 0.8),
            ("neck_width", -1.1),
            ("eye_open", 0.3),
            ("eye_size", 0.3),
            ("eye_depth", 0.4),
            ("nose_classic", 0.6),
            ("nose_length", 0.0),
            ("nose_width", -0.8),
            ("nose_bridge_width", -0.4),
            ("nose_tip_width", -0.6),
            ("mouth_width", -0.1),
            ("lip_fullness", 0.4),
            ("cheek_fullness", -1.0),
            ("cheekbone_width", 0.5),
            ("chin_length", 0.0),
            ("jaw_width", -0.5),
        ],
    },
    // Heavy low brows over deep eyes, hollow cheeks, a firm chin.
    FaceLook {
        name: "rugged",
        sculpted_head: 1.0,
        sliders: &[
            ("face_length", -0.7),
            ("jaw_width", -0.3),
            ("feature_level", -0.5),
            ("chin_length", -0.1),
            ("head_width", -1.0),
            ("face_width", -0.6),
            ("face_taper", 0.7),
            ("neck_width", -0.9),
            ("eye_open", 0.05),
            ("eye_size", 0.1),
            ("eye_depth", 0.8),
            ("brow_height", -0.7),
            ("brow_ridge", 0.9),
            ("nose_classic", 0.4),
            ("nose_bridge", 0.3),
            ("nose_width", -0.6),
            ("nose_bridge_width", -0.2),
            ("nose_tip_width", -0.4),
            ("mouth_width", -0.1),
            ("lip_fullness", 0.15),
            ("cheek_fullness", -1.0),
            ("cheekbone_width", 0.4),
            ("jaw_angle", 0.4),
            ("chin_projection", 0.5),
        ],
    },
];

/// Finer variation on top of the range: `(control, standard deviation)`.
const VARIATION: [(&str, f32); 14] = [
    ("feature_level", 0.12),
    ("eye_spacing", 0.2),
    ("eye_tilt", 0.2),
    ("brow_height", 0.2),
    ("nose_width", 0.3),
    ("nose_bridge", 0.25),
    ("nose_hump", 0.25),
    ("nose_tip_up", 0.25),
    ("nose_length", 0.25),
    ("mouth_width", 0.2),
    ("lip_fullness", 0.35),
    ("jaw_width", 0.2),
    ("chin_length", 0.25),
    ("ear_out", 0.3),
];

/// Age in years for a recipe: adults of every age, more of them young.
#[must_use]
pub fn natural_age(recipe: &PersonRecipe) -> f32 {
    20.0 + 56.0 * Rng::new(recipe.seed ^ 0xA6E5_0F17).uniform().powf(1.6)
}

/// How much of each group's average face ([`ScanFaces::average`]: Middle
/// Eastern, Asian, white, black) suits a recipe's skin, so tone and features
/// belong together.
fn natural_groups(recipe: &PersonRecipe) -> [f32; 4] {
    let mut r = Rng::new(recipe.seed ^ 0x6209_5EED);
    let deep = ((recipe.skin_tone - 0.45) / 0.2).clamp(0.0, 1.0);
    let fair = ((0.5 - recipe.skin_tone) / 0.25).clamp(0.0, 1.0);
    let mut own = || r.uniform().powi(3) + 0.02;
    [
        own() * (1.0 - deep) * (1.4 - fair),
        own() * (1.0 - deep),
        own() * (1.0 - deep) * (0.2 + fair),
        own() * 0.3 * (1.0 - fair) + deep,
    ]
}

/// How much of a man's face goes with a build: 0 for women and 1 for men, with
/// a smooth way between them.
fn man_share(sex: f32) -> f32 {
    let t = ((sex - 0.12) / 0.76).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The face for a recipe: its own place in the range of real faces
/// ([`crate::face_range`]), aged and filled out to match, with finer variation.
#[must_use]
pub fn natural_face(recipe: &PersonRecipe) -> FormMix {
    let mut r = Rng::new(recipe.seed ^ 0x100C_FACE);
    let man = man_share(recipe.sex);
    let typical_fat = 0.27 - 0.09 * man;
    let range = FaceRange {
        sex: man,
        ways: std::array::from_fn(|_| r.normal().clamp(-1.8, 1.8) * recipe.face_variety),
        age: ((natural_age(recipe) - 32.0) / 43.0).clamp(0.0, 1.0),
        weight: 0.6 * ((recipe.body_fat - typical_fat) / 0.2).clamp(-0.6, 1.1),
    };
    let mut face = range.face();
    if let Some(scan) = &mut face.scan {
        let scans = ScanFaces::builtin();
        let own = scans.average(recipe.sex, natural_groups(recipe));
        let any = scans.average(recipe.sex, [1.0; 4]);
        let mut r = Rng::new(recipe.seed ^ 0x5CA4_FACE);
        for (i, s) in scan.iter_mut().enumerate() {
            let n = r.normal().clamp(-2.0, 2.0);
            *s += own[i] - any[i] + 0.65 * recipe.face_variety * scans.spread[i] * n;
        }
        if let Some(kg) = recipe.mass_kg {
            let bmi = kg / (recipe.height_m * recipe.height_m);
            // The rest of a build's effect is in the sliders.
            scans.set_weight(&mut scan[..], scans.average_bmi + 0.6 * (bmi - 23.5));
        }
    }
    // Resting, not wide-eyed.
    face.add("eye_open", man - 0.7);
    let mut r = Rng::new(recipe.seed ^ 0x5C0F_7ACE);
    for name in SCULPT_CONTROLS {
        let spread = VARIATION.iter().find(|v| v.0 == name).map_or(0.0, |v| v.1);
        face.add(name, spread * r.normal().clamp(-2.0, 2.0) * recipe.face_variety);
    }
    face
}

/// A look's sliders at `amount` (1 = the full look).
#[must_use]
pub fn look_sculpt(look: &FaceLook, amount: f32) -> FaceSculpt {
    let mut s = FaceSculpt::default();
    for &(name, v) in look.sliders {
        s.set(name, v * amount);
    }
    s
}

/// Brows for a recipe: men's lower, straighter and thicker, everyone's own.
fn natural_brows(recipe: &PersonRecipe) -> BrowShape {
    let mut r = Rng::new(recipe.seed ^ 0xB120_5EED);
    let man = recipe.sex.clamp(0.0, 1.0);
    BrowShape {
        height: 1.46 - 0.33 * man + 0.16 * (r.uniform() - 0.5),
        arch: 0.27 - 0.1 * man + 0.24 * (r.uniform() - 0.5),
        drop: 0.1 + 0.2 * r.uniform(),
        thickness: 0.72 + 0.12 * man + 0.25 * (r.uniform() - 0.5),
        density: 0.65 + 0.25 * r.uniform(),
    }
}

/// The recipe with the CC0 head share of its face.
fn with_face(recipe: &PersonRecipe, face: &FormMix) -> PersonRecipe {
    PersonRecipe {
        sculpted_head: recipe.sculpted_head * face.sculpted_head,
        scan_face: if face.scan.is_some() { 1.0 } else { recipe.scan_face },
        ..recipe.clone()
    }
}

/// The people basis's skeleton as a [`PersonaRig`] for Persona's anatomy layer.
#[must_use]
pub fn people_rig() -> &'static PersonaRig {
    static R: OnceLock<PersonaRig> = OnceLock::new();
    R.get_or_init(|| {
        let b = Basis::builtin();
        PersonaRig {
            names: b.joints.iter().map(|j| j.name.clone()).collect(),
            parents: b.joints.iter().map(|j| j.parent).collect(),
            rest: b.joint_rest.iter().map(|&p| v3(p)).collect(),
            influences: 8,
            skin_joint: b.skin_joints.iter().flatten().map(|&j| u32::from(j)).collect(),
            skin_weight: b.skin_weights.iter().flatten().copied().collect(),
        }
    })
}

/// [`Person::new`] with Persona's muscle definition under the skin: the
/// recipe's `body_fat` and `muscle` decide how much of it shows. `face` is
/// as in [`Person::with_scan_face`].
///
/// # Errors
/// As [`Person::new`].
pub fn defined_person(recipe: &PersonRecipe, face: Option<&[f32]>) -> Result<Person, foreplay_people::PersonError> {
    let params = DefinitionParams {
        body_fat: recipe.body_fat,
        muscle: recipe.muscle,
        amount: recipe.layers.tone,
        female: 1.0 - recipe.sex,
        sizes: Muscle::ALL.map(|m| recipe.layers.muscle(m)),
    };
    Person::sculpted(recipe, face, &|skin, joints| {
        let mut body: Vec<Vec3> = skin.iter().map(|&p| v3(p)).collect();
        let joints: Vec<Vec3> = joints.iter().map(|&p| v3(p)).collect();
        let faces = &Basis::builtin().triangles;
        let _ = sculpt_definition(&mut body, faces, people_rig(), &joints, params);
        for (o, p) in skin.iter_mut().zip(body) {
            *o = p.to_array();
        }
    })
}

/// Evaluates `person`'s rest-pose skin positions with their body layers, tone,
/// body-fat attenuation, and `flex` applied.
#[must_use]
pub fn apply_voluntary_flex(
    person: &foreplay_people::Person,
    flex: &foreplay_people::VoluntaryFlex,
) -> Vec<[f32; 3]> {
    person.flexed_rest_positions(flex)
}

/// Computes `person`'s regional soft-tissue biomechanical profile under `flex`.
#[must_use]
pub fn person_soft_tissue_profile(
    person: &foreplay_people::Person,
    flex: &foreplay_people::VoluntaryFlex,
) -> foreplay_people::SoftTissueProfile {
    person.soft_tissue_profile(flex)
}

/// A person with Persona's natural face. Bodies with moved sliders
/// ([`PersonRecipe::body`]) also get their muscle definition.
///
/// # Errors
/// As [`Person::new`].
pub fn persona_person(recipe: &PersonRecipe) -> Result<Person, foreplay_people::PersonError> {
    let face = natural_face(recipe);
    let own = with_face(recipe, &face);
    let scan = face.scan.as_ref().map(|s| &s[..]);
    let mut p = match scan {
        _ if !recipe.body.is_scan() || !recipe.layers.is_none() => defined_person(&own, scan)?,
        Some(scan) => Person::with_scan_face(&own, scan)?,
        None => Person::new(&own)?,
    };
    face.apply(&mut p);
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
    let face = natural_face(recipe);
    let recipe = &with_face(recipe, &face);
    let base = Person::new(recipe)?;
    let space = shape_space();
    let now = space.measure(&space.evaluate(&base.body_coefficients, recipe.height_m));
    let m = recipe.sex.clamp(0.0, 1.0);
    let ideal = CC0_WAIST_HIP_FEMALE * (1.0 - m) + CC0_WAIST_HIP_MALE * m;
    let t = shapeliness.clamp(0.0, 1.0);
    let mut targets = ShapeTargets {
        body_fat: recipe.body_fat,
        // Only ever slims the waist: bodies already that shapely keep theirs.
        waist_cm: Some(
            now.waist_cm
                .min(now.waist_cm + (now.hips_cm * ideal - now.waist_cm) * t),
        ),
        hips_cm: Some(now.hips_cm),
        ..ShapeTargets::new(recipe.height_m * 100.0, base.mass_kg, recipe.sex)
    };
    let fit = |targets: &ShapeTargets| {
        let mut body = base.body_coefficients;
        let c = space.fit_targets(targets, body.len(), 0.5);
        body.iter_mut().zip(c).for_each(|(b, v)| *b = v);
        match &face.scan {
            Some(scan) => Person::from_body_and_scan_face(recipe, body, &scan[..]),
            None => Person::from_body_coefficients(recipe, body),
        }
    };
    let mut p = fit(&targets)?;
    // The fit weighs the plain scan; the sculpted form on top weighs more or
    // less, so ask again until the finished person keeps their mass.
    for _ in 0..3 {
        if (p.mass_kg / base.mass_kg - 1.0).abs() < 0.01 {
            break;
        }
        targets.mass_kg += base.mass_kg - p.mass_kg;
        p = fit(&targets)?;
    }
    face.apply(&mut p);
    let man = recipe.sex > 0.5;
    shape_eyes(&mut p, if man { EyeShape::Level } else { EyeShape::Almond });
    Ok(p)
}

/// Persona's scalp roots on the people mesh (scattered once).
pub fn scalp() -> &'static ScalpHair {
    static S: OnceLock<ScalpHair> = OnceLock::new();
    S.get_or_init(|| {
        let b = Basis::builtin();
        let rest_cm: Vec<Vec3> = b.base.iter().map(|&p| v3(p) * 100.0).collect();
        ScalpHair::new(&rest_cm, &b.triangles, 120_000, 0xA11)
    })
}

/// The Persona cut that matches a person's painted outfit hair.
#[must_use]
pub fn hair_style(person: &Person) -> HairStyle {
    use foreplay_people::Hair;
    let pick = (person.recipe.seed.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 33) % 4;
    let female = person.recipe.sex < 0.5;
    let of = |cuts: &[Haircut]| HairStyle::Cut(cuts[(person.recipe.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 33) as usize % cuts.len()]);
    match person.outfit.hair {
        Hair::Shaved if female => HairStyle::Buzz,
        Hair::Shaved => HairStyle::Cut(Haircut::BuzzFade),
        Hair::Short if female => of(&[Haircut::Pixie, Haircut::FringeBob]),
        Hair::Short => of(&Haircut::MENS),
        Hair::Long if person.recipe.skin_tone > 0.7 && pick == 0 => HairStyle::Coily,
        Hair::Long if female => of(&[Haircut::WavyLob, Haircut::CurtainLayers, Haircut::LongCurls, Haircut::Ponytail]),
        Hair::Long if pick == 1 => HairStyle::LongWavy,
        Hair::Long => HairStyle::Long,
    }
}

/// The scalp below [`people_hair`]: paint the skin with it in every renderer,
/// or people look as if they were going bald. A fade shows skin.
#[must_use]
pub fn people_scalp(person: &Person) -> HairPaint {
    people_scalp_styled(person, &people_params(person))
}

/// The scalp below [`people_hair_styled`].
#[must_use]
pub fn people_scalp_styled(person: &Person, look: &FaceParams) -> HairPaint {
    scalp().paint(&hair_params(person, 0, look))
}

/// Real strand hair (Persona's groom) for one posed person, in the cut and
/// colour of their outfit. `strands` around 20k-60k; the roots follow `skin`.
#[must_use]
pub fn people_hair(person: &Person, skin: &[[f32; 3]], strands: usize) -> Vec<GrownStrand> {
    people_hair_styled(person, skin, strands, &people_params(person))
}

/// [`people_hair`] in the cut and colour of a groomed look, such as a cast
/// member's, so that hair, brows and the paint under the hair always match.
#[must_use]
pub fn people_hair_styled(person: &Person, skin: &[[f32; 3]], strands: usize, look: &FaceParams) -> Vec<GrownStrand> {
    let pos: Vec<Vec3> = skin.iter().map(|&p| v3(p)).collect();
    let nrm = vertex_normals(&pos, person.triangles());
    scalp().grow(&pos, &nrm, &hair_params(person, strands, look), person.height_m)
}

fn hair_params(person: &Person, strands: usize, look: &FaceParams) -> HairParams {
    HairParams {
        style: look.hair,
        colour: look.hair_colour,
        grey: 0.0,
        dark_roots: look.dark_roots,
        part: hair_part(person),
        loss: look.hair_loss(),
        strands,
        seed: person.recipe.seed as u32,
        edit: look.hair_edit.clone(),
    }
}

/// Where a person parts their hair ([`HairParams::part`]).
#[must_use]
pub fn hair_part(person: &Person) -> f32 {
    if person.recipe.sex > 0.5 { 0.6 } else { 0.3 }
}

/// Persona's skin, hair and iris settings for a person, for its skin shader
/// and portrait renderer. The shape and expression live in the person's skin.
#[must_use]
pub fn people_params(person: &Person) -> FaceParams {
    let r = &person.recipe;
    let [red, green, blue] = iris_colour(r.seed, r.skin_tone);
    let man = man_share(r.sex);
    let by_sex = |w: f32, m: f32| w + (m - w) * man;
    FaceParams {
        sex_spectrum: r.sex,
        melanin: r.skin_tone,
        seed: r.seed as u32,
        smile: 0.0,
        // Two men in three have some stubble.
        stubble: man * (Rng::new(r.seed ^ 0xBEA2D).uniform() * 1.5 - 0.5).max(0.0),
        brow_fullness: 0.9,
        lash_fullness: by_sex(0.3, 0.1),
        flush: by_sex(0.6, 0.5),
        lip_colour: by_sex(0.45, 0.1),
        lid_rest: 0.2,
        age_years: natural_age(r),
        bare: by_sex(0.6, 1.0),
        brow_shape: Some(natural_brows(r)),
        eye_shade: by_sex(0.42, 0.27),
        natural_lashes: true,
        hair: hair_style(person),
        hair_colour: v3(person.outfit.hair_color),
        iris: if blue > green {
            IrisColour::Blue
        } else if green > red {
            IrisColour::Green
        } else {
            IrisColour::Brown
        },
        ..FaceParams::default()
    }
}

/// [`people_params`] for someone from [`foreplay_people::SCAN_CAST`], with
/// their own age, brows, lashes, lips and hair cut.
#[must_use]
pub fn scan_person_params(who: &foreplay_people::ScanPerson, person: &Person) -> FaceParams {
    let mut p = people_params(person);
    p.age_years = who.age;
    // Brow height, arch, drop, thickness, density; lashes; lip colour; hair.
    let (brow, lashes, lips, hair) = match who.name {
        "Freya" => ([1.12, 0.34, 0.14, 0.50, 0.55], 0.7, 0.55, HairStyle::LongWavy),
        "Marisol" => ([0.98, 0.52, 0.30, 0.66, 0.9], 0.75, 0.7, HairStyle::Bob),
        "Imani" => ([1.10, 0.46, 0.22, 0.56, 0.8], 0.75, 0.6, HairStyle::Coily),
        "Mina" => ([1.08, 0.16, 0.10, 0.52, 0.65], 0.6, 0.6, HairStyle::Long),
        "Yuna" => ([1.12, 0.30, 0.34, 0.42, 0.45], 0.3, 0.35, HairStyle::Bob),
        "Kenji" => ([0.90, 0.24, 0.26, 0.80, 0.8], 0.1, 0.1, HairStyle::Cut(Haircut::SidePart)),
        "Ren" => ([1.02, 0.12, 0.06, 0.62, 0.65], 0.2, 0.2, HairStyle::Cut(Haircut::TexturedCrop)),
        // Paloma, and anyone new: as generated.
        _ => return p,
    };
    let [height, arch, drop, thickness, density] = brow;
    p.brow_shape = Some(BrowShape { height, arch, drop, thickness, density });
    p.lash_fullness = lashes;
    p.lip_colour = lips;
    p.hair = hair;
    if who.name == "Ren" {
        p.stubble = 0.0;
    }
    p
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

/// A fine head that moves with a person's own muscles: MHR's shapes at full
/// detail, plus what this person's tissue changes about them.
#[derive(Debug, Clone)]
pub struct HeadActor<'a> {
    space: &'a PersonaShapeSpace,
    tissue: FaceTissue,
    still: Vec<Vec3>,
    /// The plain evaluation that `still` is measured against.
    mean: Vec<Vec3>,
    height: f32,
    carry: HeadCarry,
    shapes: SparseBlock,
    seal: LipSeal,
    lids: LidSeal,
}

/// Air behind the cheeks pushes the soft part between jaw and cheekbone out
/// into a ball. The scanned shape alone only fills the hollow.
fn blown_cheek_cm(rest: Vec3, puff: [f32; 2]) -> Vec3 {
    let side = if rest.x < 0.0 { 1 } else { 0 };
    let far = (Vec3::new(rest.x.abs(), rest.y, rest.z) - Vec3::new(4.3, 156.3, 9.9)) / Vec3::new(2.3, 2.0, 2.6);
    let out = Vec3::new(0.62_f32.copysign(rest.x), -0.05, 0.5);
    out * puff[side].clamp(0.0, 1.0) * (-far.length_squared()).exp()
}

impl<'a> HeadActor<'a> {
    /// `head` is the finished face at rest, on `space`'s mesh (metres).
    #[must_use]
    pub fn new(space: &'a PersonaShapeSpace, tissue: FaceTissue, head: &[Vec3], height: f32) -> Self {
        let k = height * 100.0 / crate::face_sculpt::MEAN_HEIGHT_CM;
        // This head on the game mesh: each vertex goes where its place on the
        // fine mesh went.
        let mut rows: Vec<Vec<u32>> = vec![Vec::new(); 600];
        let row = |y: f32| ((y / 0.004) as usize).min(599);
        for (i, p) in space.mean.iter().enumerate().take(head.len()) {
            rows[row(p.y)].push(i as u32);
        }
        let to_fine = |p: Vec3| {
            let y = row(p.y);
            rows[y.saturating_sub(1)..(y + 2).min(600)]
                .iter()
                .flatten()
                .map(|&i| i as usize)
                .min_by(|&a, &b| {
                    space.mean[a].distance_squared(p).total_cmp(&space.mean[b].distance_squared(p))
                })
                .map_or(p * k, |i| p * k + head[i] - space.mean[i] * k)
        };
        let rest: Vec<[f32; 3]> = Basis::builtin()
            .base
            .iter()
            .map(|p| {
                let p = Vec3::from(*p);
                if p.y > 1.4 { to_fine(p) } else { p * k }.to_array()
            })
            .collect();
        let rest_cm: Vec<Vec3> = space.mean.iter().map(|p| *p * 100.0).collect();
        let mean = space.evaluate_with_face(&[], &[], &[], height);
        let seam = whole_mouth_seam(space, &rest_cm);
        Self {
            shapes: tissue.shapes(&rest, k),
            tissue,
            still: head.to_vec(),
            seal: LipSeal::new(&rest_cm, &space.faces, &seam),
            lids: LidSeal::new(&rest_cm, &space.faces, head),
            mean,
            height,
            carry: HeadCarry::new(&space.mean, &space.faces),
            space,
        }
    }

    /// The head with its muscles at work (metres).
    #[must_use]
    pub fn pose(&self, m: &FaceMuscles) -> Vec<Vec3> {
        let w = self.tissue.weights(m);
        let mut fine = w;
        for k in SCANNED {
            fine[k] = 0.0;
        }
        let fine = &fine[..foreplay_people::face::MHR_EXPRESSIONS];
        let basis = Basis::builtin();
        let mut change = vec![[0.0; 3]; basis.base.len()];
        self.shapes.add_into(&mut change, &w, 1.0);
        basis.expressions.add_into(&mut change, fine, -1.0);
        let change = self.carry.apply(&change);
        let moved = self.space.evaluate_with_face(&[], &[], fine, self.height);
        let k = self.height * 100.0 / crate::face_sculpt::MEAN_HEIGHT_CM;
        let mut head: Vec<Vec3> = (0..self.still.len())
            .map(|i| self.still[i] + moved[i] - self.mean[i] + change[i] * k)
            .collect();
        if m.cheek_puff.iter().any(|v| *v > 0.0) {
            for (p, rest) in head.iter_mut().zip(&self.space.mean) {
                *p += blown_cheek_cm(*rest * 100.0, m.cheek_puff) * k * 0.01;
            }
        }
        self.seal.close(&self.still, &mut head, k * 0.01, held_shut(m));
        self.lids.settle(&mut head, squeeze(m));
        head
    }

    /// The muscles behind [`HeadActor::pose`].
    #[must_use]
    pub fn tissue(&self) -> &FaceTissue {
        &self.tissue
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn looks_name_real_controls_in_range() {
        let names = VARIATION.iter().map(|v| v.0);
        let sliders = FACE_LOOKS.iter().flat_map(|l| l.sliders);
        for &(name, v) in sliders.clone() {
            assert!(v.abs() <= 1.5, "{name} {v}");
        }
        for name in names.chain(sliders.map(|s| s.0)) {
            assert!(SCULPT_CONTROLS.contains(&name), "unknown control {name}");
        }
    }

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

    /// Muscle definition stops where the forearm turns to tendon: the last
    /// quarter before the wrist is the plain body's, with no step or dent.
    #[test]
    fn forearm_muscles_end_before_the_wrist() {
        for name in ["Statue", "Bodybuilder"] {
            let r = foreplay_people::body_type(name).unwrap().recipe(1);
            let p = defined_person(&r, None).unwrap();
            let plain = Person::new(&r).unwrap();
            let bone = |n: &str| {
                let i = foreplay_anatomy::pose::bone_index(&p.anatomy, n).unwrap();
                let h = p.anatomy.bones()[i].head;
                Vec3::new(h[0], h[1], h[2])
            };
            let (elbow, wrist) = (bone("ulna.L"), bone("carpal_proximal.L"));
            let along = wrist - elbow;
            let (mut upper, mut lower) = (0.0_f32, 0.0_f32);
            for (a, b) in p.body.rest_positions.iter().zip(&plain.body.rest_positions) {
                let q = Vec3::from(*b) - elbow;
                let t = q.dot(along) / along.length_squared();
                if (q - along * t).length() < 0.08 {
                    let moved = (Vec3::from(*a) - Vec3::from(*b)).length();
                    if (0.1..0.4).contains(&t) {
                        upper = upper.max(moved);
                    } else if (0.75..0.95).contains(&t) {
                        lower = lower.max(moved);
                    }
                }
            }
            assert!(upper > 0.002 && lower < 0.0005, "{name}: {upper} by the elbow, {lower} by the wrist");
        }
    }

    #[test]
    fn calf_relief_ends_before_the_ankle() {
        for name in ["Statue", "Bodybuilder"] {
            let mut r = foreplay_people::body_type(name).unwrap().recipe(1);
            let bare = {
                let mut r = r;
                r.layers.tone = 0.0;
                defined_person(&r, None).unwrap()
            };
            r.layers.tone = 1.4;
            let p = defined_person(&r, None).unwrap();
            let height = |n: &str| {
                let i = foreplay_anatomy::pose::bone_index(&p.anatomy, n).unwrap();
                p.anatomy.bones()[i].head[1]
            };
            let (knee, ankle) = (height("tibia.L"), height("talus.L"));
            for (a, b) in p.body.rest_positions.iter().zip(&bare.body.rest_positions) {
                let t = (knee - b[1]) / (knee - ankle);
                if (0.68..0.95).contains(&t) {
                    let moved = (Vec3::from(*a) - Vec3::from(*b)).length();
                    assert!(moved < 0.0008, "{name}: {moved} at {t}");
                }
            }
        }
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
        // The head and upper neck, never the body below them.
        assert!(moved > 200, "moved {moved}");
        // A head of another height keeps the person's stature, so the body may
        // stretch by a fraction of a percent.
        let low = (a.body.rest_positions.iter())
            .zip(&b.body.rest_positions)
            .filter(|(p, _)| p[1] < 1.2)
            .all(|(p, q)| (0..3).all(|k| (p[k] - q[k]).abs() < 1e-2));
        assert!(low, "the body moved");
    }

    /// The size test alone cut lid skin away on this mesh, which showed as
    /// torn eye whites and a stare: the opening must be the cap strip only.
    #[test]
    fn eye_openings_are_the_cap_and_not_lid_skin() {
        let rig = face_rig().unwrap();
        let base = &Basis::builtin().base;
        for e in &rig.eyes {
            let ids: std::collections::BTreeSet<u32> = e.faces.iter().flatten().copied().collect();
            assert_eq!(e.faces.len(), ids.len() - 2, "a strip has two fewer faces than vertices");
            let range = |k: usize| {
                let v: Vec<f32> = ids.iter().map(|&i| base[i as usize][k] * 100.0).collect();
                v.iter().copied().fold(f32::MIN, f32::max) - v.iter().copied().fold(f32::MAX, f32::min)
            };
            println!("{} faces, {:.2} x {:.2} cm", e.faces.len(), range(0), range(1));
            assert!((2.3..3.2).contains(&range(0)), "aperture width {}", range(0));
            assert!((0.7..1.2).contains(&range(1)), "aperture height {}", range(1));
        }
    }

    #[test]
    fn a_scanned_smile_opens_the_lips_in_one_clean_gap() {
        use foreplay_people::{Expression, ScanExpression, scan_person};
        let sp = shape_space();
        let rig = FaceRig::new(sp, 1).unwrap();
        let mut p = scan_person("Marisol").unwrap().person().unwrap();
        p.set_face(&Expression::Neutral.muscles());
        let mut cut = |amount: f32| {
            p.set_scan_expression(ScanExpression::Happy, amount);
            let skin = p.animate(Motion::Idle, 0.0).unwrap();
            let pos: Vec<Vec3> = skin.into_iter().map(Vec3::from).collect();
            let seen: std::collections::HashSet<_> = rig.visible_faces(&pos).into_iter().collect();
            let mut x: Vec<f32> = rig
                .skin_faces
                .iter()
                .filter(|t| !seen.contains(*t))
                .map(|t| t.iter().map(|&i| sp.mean[i as usize].x).sum::<f32>() * 100.0 / 3.0)
                .collect();
            x.sort_by(f32::total_cmp);
            x
        };
        assert!(cut(0.0).is_empty(), "a resting mouth stays closed");
        let x = cut(1.0);
        assert!(x[0] < -1.9 && x[x.len() - 1] > 1.9, "open to near the corners");
        assert!(x.windows(2).all(|w| w[1] - w[0] < 0.4), "no skin left across: {x:?}");
    }
}
