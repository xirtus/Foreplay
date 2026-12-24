// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! [`PersonRecipe`] -> [`Person`]: a realistic, rigged, posable human.

use crate::basis::{Basis, SparseBlock};
use crate::body_form;
use crate::body_frame::{keep_frame, soft_nape, straight_front};
use crate::body_layers::BodyLayers;
use crate::body_shape::{BodyArea, BodyShape, BodyTape};
use crate::breast::free_breasts;
use crate::extremities::{self, LimbEnd};
use crate::face::{FACE_SHAPES, FaceMuscles};
use crate::life::{Hormones, Life};
use crate::measured;
use crate::motion::Motion;
use crate::outfit::{Outfit, Region};
use crate::pelvic::{OcclusionClip, PelvicAnatomy, PelvicState};
use crate::perineum_bed::PerineumBed;
use crate::skin_bed::SkinBed;
use crate::resting::RestingFace;
use crate::scan_face::{FaceWarp, SCAN_EXPRESSIONS, ScanExpression, ScanFaces};
use foreplay_anatomy::pose::{Affine, PoseSpec, skinning_matrices};
use foreplay_anatomy::rigged::{GennyBody, RigJoint, RiggedMesh, fit_dna, mhr_landmarks};
use foreplay_anatomy::{AnatomyAsset, AnatomyDna, AnatomyError, generate_anatomy};

/// Body components used for body shape.
pub const BODY_COMPONENTS: usize = 20;
/// Head identity components (face shape).
pub const HEAD_COMPONENTS: usize = 20;

/// Everything that decides how a person looks. Cheap to copy and store.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PersonRecipe {
    /// Same seed, same person.
    pub seed: u64,
    /// 0 = female build .. 1 = male build (values between blend).
    pub sex: f32,
    /// Standing height, metres.
    pub height_m: f32,
    /// Body mass, kg. `None` keeps whatever the shape gives.
    pub mass_kg: Option<f32>,
    /// Body fat fraction (0.05..0.5), sets tissue density and Genny fat.
    pub body_fat: f32,
    /// Muscle mass multiplier for Genny's anatomy (1 = average).
    pub muscle: f32,
    /// How far from the average body the shape may wander (0 = mean body).
    pub variety: f32,
    /// How far from the average face (0 = mean face).
    pub face_variety: f32,
    /// Skin tone, 0 = very fair .. 1 = very deep.
    pub skin_tone: f32,
    /// How far the face moves toward the artist-sculpted CC0 heads
    /// (Blender Studio Human Base Meshes): 0 = the scan average, 1 = full.
    pub sculpted_head: f32,
    /// Head size against the body: 1 is a real adult's (about 7.6 heads
    /// tall), 0 the small-headed scan mean, more is stylised.
    pub head_size: f32,
    /// How much of the face is a scanned one ([`ScanFaces`]) picked by
    /// `seed`, `sex`, `face_variety` and body mass (heavier people have
    /// fuller faces): 0 = none, 1 = all of it, replacing
    /// the scan mean's own variety and `sculpted_head`.
    pub scan_face: f32,
    /// How far the body moves from the scans' average to what real adults of
    /// this height and weight measure (1 = all the way). Off for the named
    /// builds, which are drawn on the scan body, and without a `mass_kg`.
    pub measured: f32,
    /// How much of the sculpted form the body has: real breasts, chest
    /// muscles, collarbones and back instead of the scans' blurred ones
    /// (0 = none, 1 = all).
    pub sculpt: f32,
    /// Sliders per body area, on top of the height and mass above (the mass
    /// changes with them; [`Person::mass_kg`] is the result).
    pub body: BodyShape,
    /// Single muscles, tone, fat pads and bones, on top of the sliders.
    pub layers: BodyLayers,
    /// Set with [`PersonRecipe::set_hormones`]; `None` = typical for `sex`.
    pub hormones: Option<Hormones>,
    /// Set with [`PersonRecipe::set_life`]; `None` = an ordinary 30.
    pub life: Option<Life>,
}

impl Default for PersonRecipe {
    fn default() -> Self {
        Self {
            seed: 1,
            sex: 0.5,
            height_m: 1.70,
            mass_kg: None,
            body_fat: 0.25,
            muscle: 1.0,
            variety: 0.6,
            face_variety: 0.8,
            skin_tone: 0.35,
            sculpted_head: 1.0,
            head_size: 1.0,
            scan_face: 0.0,
            measured: 1.0,
            sculpt: 1.0,
            body: BodyShape::SCAN,
            layers: BodyLayers::NONE,
            hormones: None,
            life: None,
        }
    }
}

/// Small deterministic RNG (SplitMix64 + Box-Muller).
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in [0, 1).
    pub fn uniform(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
    /// Standard normal.
    pub fn normal(&mut self) -> f32 {
        let u1 = self.uniform().max(1e-7);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
}

impl PersonRecipe {
    /// A random adult from everyday population ranges (heights by sex
    /// from adult anthropometric means, BMI about 19..33).
    pub fn random(seed: u64) -> Self {
        let mut r = Rng::new(seed);
        let male = r.uniform() < 0.5;
        let sex = if male {
            0.9 + 0.1 * r.uniform()
        } else {
            0.1 * r.uniform()
        };
        let (h_mean, h_sd) = if male { (1.76, 0.07) } else { (1.63, 0.065) };
        let height_m = (h_mean + h_sd * r.normal().clamp(-2.5, 2.5)).clamp(1.45, 2.05);
        let bmi = (23.5 + 3.2 * r.normal().clamp(-1.4, 2.8)).clamp(18.5, 34.0);
        let body_fat = if male {
            0.10 + (bmi - 18.5) * 0.012
        } else {
            0.20 + (bmi - 18.5) * 0.013
        };
        Self {
            seed,
            sex,
            height_m,
            mass_kg: Some(bmi * height_m * height_m),
            body_fat: body_fat.clamp(0.06, 0.48),
            muscle: (1.0 + 0.12 * r.normal()).clamp(0.75, 1.35),
            variety: 0.6,
            face_variety: 0.85,
            // Fair to light tan for most, deep for about one in seven.
            skin_tone: {
                let t = r.uniform();
                if t < 0.85 {
                    0.1 + t * 0.44
                } else {
                    0.56 + (t - 0.85) * 2.2
                }
            },
            sculpted_head: 1.0,
            head_size: 1.0,
            scan_face: 0.0,
            measured: 1.0,
            sculpt: 1.0,
            body: BodyShape::SCAN,
            layers: BodyLayers::NONE,
            hormones: None,
            life: None,
        }
    }

    /// [`PersonRecipe::random`] with a face from real head scans
    /// ([`PersonRecipe::scan_face`]) and a skin tone that goes with it.
    pub fn random_scanned(seed: u64) -> Self {
        Self {
            scan_face: 1.0,
            skin_tone: ScanFaces::skin_tone(seed),
            ..Self::random(seed)
        }
    }

    /// An everyday woman of this height and mass.
    pub fn woman(seed: u64, height_m: f32, mass_kg: f32) -> Self {
        Self {
            seed,
            sex: 0.0,
            height_m,
            mass_kg: Some(mass_kg),
            body_fat: 0.28,
            ..Default::default()
        }
    }

    /// An everyday man of this height and mass.
    pub fn man(seed: u64, height_m: f32, mass_kg: f32) -> Self {
        Self {
            seed,
            sex: 1.0,
            height_m,
            mass_kg: Some(mass_kg),
            body_fat: 0.18,
            ..Default::default()
        }
    }

    /// Whole-body density, kg/m^3 (Siri two-compartment: fat 0.90, lean 1.10).
    pub fn density(&self) -> f32 {
        let f = self.body_fat.clamp(0.02, 0.7);
        1000.0 / (f / 0.90 + (1.0 - f) / 1.10)
    }

    /// Body and head coefficients for this recipe (mass not yet matched).
    fn coefficients(&self) -> ([f32; BODY_COMPONENTS], [f32; HEAD_COMPONENTS]) {
        let mut r = Rng::new(self.seed.wrapping_mul(0xD1B5_4A32_D192_ED03));
        let mut body = [0.0f32; BODY_COMPONENTS];
        for (i, c) in body.iter_mut().enumerate() {
            // Higher components carry finer detail and get less spread.
            let sd = self.variety * if i < 6 { 0.8 } else { 0.55 };
            *c = sd * r.normal().clamp(-2.5, 2.5);
        }
        body[1] = build_axis_value(self.sex) + 0.25 * self.variety * r.normal().clamp(-2.0, 2.0);
        let mut head = [0.0f32; HEAD_COMPONENTS];
        for (i, c) in head.iter_mut().enumerate() {
            let sd = self.face_variety * if i < 8 { 0.75 } else { 0.55 };
            *c = sd * r.normal().clamp(-2.5, 2.5);
        }
        // MHR head components 0 and 1 carry most of the female/male face
        // difference (Persona's face work found a female head near -1.6, -1.4).
        let s = self.sex.clamp(0.0, 1.0);
        head[0] += -1.6 * (1.0 - s);
        head[1] += -1.4 * (1.0 - s);
        (body, head)
    }
}

/// MHR body component 1 runs female (+) to male (-); this is its value
/// for a sex setting (0 female .. 1 male), from Persona's fitted presets.
pub fn build_axis_value(sex: f32) -> f32 {
    1.8 * (1.0 - 2.0 * sex.clamp(0.0, 1.0))
}

/// Why a person could not be made.
#[derive(Debug)]
pub enum PersonError {
    Anatomy(AnatomyError),
    Pose(String),
    /// A face warp did not match the built-in identity block.
    Face(String),
}

impl std::fmt::Display for PersonError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PersonError::Anatomy(e) => write!(f, "anatomy: {e:?}"),
            PersonError::Pose(s) => write!(f, "pose: {s}"),
            PersonError::Face(s) => write!(f, "face: {s}"),
        }
    }
}
impl std::error::Error for PersonError {}
impl From<AnatomyError> for PersonError {
    fn from(e: AnatomyError) -> Self {
        PersonError::Anatomy(e)
    }
}

/// A render-ready mesh, split on UV seams.
#[derive(Clone, Debug, Default)]
pub struct PersonMesh {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    /// Linear RGB per vertex: skin tone, painted clothes and hair.
    pub colors: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
    /// The vertex of [`Person::skin`] each vertex is, or lies nearest to
    /// (real hands and feet have vertices of their own).
    pub source: Vec<u32>,
}

/// A realistic, rigged person on Genny's anatomy skeleton.
///
/// Space: metres, +Y up, +Z front (the person faces +Z), +X the person's
/// left, feet on y = 0 at rest.
#[derive(Clone, Debug)]
pub struct Person {
    pub recipe: PersonRecipe,
    pub body_coefficients: [f32; BODY_COMPONENTS],
    pub head_coefficients: [f32; HEAD_COMPONENTS],
    /// Genny anatomy (skeleton, muscles, tissue cage) fitted to this body.
    pub anatomy: AnatomyAsset,
    /// The skin, rigged to Genny's bones, in Genny's T-pose.
    pub body: GennyBody,
    /// Measured from the final mesh.
    pub mass_kg: f32,
    pub height_m: f32,
    /// Tape measurements of the finished body, in its scan rest pose.
    pub tape: BodyTape,
    /// Painted-on clothes and hair (change it, then call [`Person::set_outfit`]).
    pub outfit: Outfit,
    /// Hands with knuckles, tendons and nails in [`Person::mesh`] (on by
    /// default); off gives the scan's smooth gloves, for far-away crowds.
    pub real_hands: bool,
    /// Adult external pelvic anatomy in [`Person::mesh`] (on by default);
    /// off is the scan's smooth pelvis, for far-away crowds or garment LODs
    /// that do not need it.
    pub real_genitalia: bool,
    /// This person's generated pelvic layer (always built, drawn according to
    /// [`Person::real_genitalia`]). Exposed for inspection and LOD tooling.
    pub pelvic: PelvicAnatomy,
    /// Dense, locally owned anterior skin-bed patch around the vulva
    /// (`skin_bed.rs`). Separate from the shared `Basis` topology and from
    /// the 121×161 pelvic layer: it only replaces the coarse body triangles
    /// under the bed so the recess can be continuous. `None` for men.
    pub skin_bed: Option<SkinBed>,
    /// Dense, locally owned posterior/underside perineum patch: the welded
    /// external anus and perineal raphe on the corrected arc (`perineum_bed.rs`).
    /// Disjoint from `skin_bed`; `None` for men.
    pub perineum_bed: Option<PerineumBed>,
    /// Their face when they do nothing in particular, which they start out
    /// with ([`Person::set_resting_face`]).
    pub resting: RestingFace,
    regions: Vec<Region>,
    /// Rest skin -> Genny space scale (head uses it for expressions).
    head_scale: f32,
    face: [f32; FACE_SHAPES],
    /// Own expression shapes in place of the average ones.
    face_shapes: Option<std::sync::Arc<SparseBlock>>,
    scan_expression: [f32; SCAN_EXPRESSIONS],
    seam: SeamSplit,
}

#[derive(Clone, Debug, Default)]
struct SeamSplit {
    /// Source vertex of each render vertex.
    source: Vec<u32>,
    uvs: Vec<[f32; 2]>,
    indices: Vec<u32>,
    /// One texture point per source vertex.
    uv_of: Vec<[f32; 2]>,
}

fn seam_split(b: &Basis) -> SeamSplit {
    let mut map = std::collections::HashMap::new();
    let mut s = SeamSplit {
        uv_of: vec![[0.0; 2]; b.base.len()],
        ..SeamSplit::default()
    };
    for (t, ut) in b.triangles.iter().zip(&b.uv_triangles) {
        for k in 0..3 {
            let key = (t[k], ut[k]);
            let next = s.source.len() as u32;
            let id = *map.entry(key).or_insert_with(|| {
                s.source.push(t[k]);
                s.uvs
                    .push(b.uvs.get(ut[k] as usize).copied().unwrap_or([0.0, 0.0]));
                next
            });
            s.indices.push(id);
        }
    }
    for (&v, &uv) in s.source.iter().zip(&s.uvs) {
        s.uv_of[v as usize] = uv;
    }
    s
}

/// MHR expression weights for `m`. A scanned face's lids already rest where
/// that person's do, so it goes without the scan mean's lid correction.
fn face_weights(m: &FaceMuscles, scan_face: f32) -> [f32; FACE_SHAPES] {
    let mut w = m.mhr_weights();
    for (k, raised) in [14, 15].into_iter().zip(m.levator_palpebrae) {
        let rest = FaceMuscles::LID_REST * (1.0 - raised.clamp(0.0, 1.0));
        w[k] = (w[k] - rest * scan_face.clamp(0.0, 1.0)).max(0.0);
    }
    w
}

fn y_range(v: &[[f32; 3]]) -> (f32, f32) {
    v.iter().fold((f32::MAX, f32::MIN), |(lo, hi), p| {
        (lo.min(p[1]), hi.max(p[1]))
    })
}

#[inline]
fn face_normal(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> [f32; 3] {
    let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ]
}

/// Enclosed volume, m^3.
pub fn mesh_volume(v: &[[f32; 3]], tris: &[[u32; 3]]) -> f32 {
    let s: f64 = tris
        .iter()
        .map(|t| {
            let (a, b, c) = (v[t[0] as usize], v[t[1] as usize], v[t[2] as usize]);
            let cr = [
                b[1] * c[2] - b[2] * c[1],
                b[2] * c[0] - b[0] * c[2],
                b[0] * c[1] - b[1] * c[0],
            ];
            (a[0] * cr[0] + a[1] * cr[1] + a[2] * cr[2]) as f64
        })
        .sum();
    (s / 6.0).abs() as f32
}

/// Lets the pit of the stomach fall in under the ribs, as it does on thin
/// people: the shapes that take flesh off leave it standing out in front of
/// the breastbone. `t` 1 is about 1.6 cm.
fn hollow(skin: &mut [[f32; 3]], t: f32, scale: f32) {
    if t <= 0.0 {
        return;
    }
    // GUESS: place and size, by eye and by the profile of thin bodies.
    for p in skin.iter_mut() {
        let [x, y, z] = p.map(|c| c / scale);
        let up = (y - 1.165) / if y > 1.165 { 0.05 } else { 0.075 };
        let side = x / 0.11;
        let front = (z / 0.07).clamp(0.0, 1.0);
        let w = (-0.5 * (up * up + side * side)).exp() * front * front * (3.0 - 2.0 * front);
        p[2] -= 0.016 * t * w * scale;
    }
}

impl Person {
    /// A random everyday adult. Same seed, same person.
    pub fn random(seed: u64) -> Result<Self, PersonError> {
        Self::new(&PersonRecipe::random(seed))
    }

    /// A crowd of `n` different people.
    pub fn crowd(n: usize, seed: u64) -> Result<Vec<Self>, PersonError> {
        (0..n)
            .map(|i| Self::random(seed.wrapping_mul(1_000_003).wrapping_add(i as u64)))
            .collect()
    }

    /// Build a person from a recipe (about 10-30 ms).
    pub fn new(recipe: &PersonRecipe) -> Result<Self, PersonError> {
        let (body_c, _) = recipe.coefficients();
        Self::build(recipe, body_c, recipe.mass_kg, None, None, None, true)
    }

    /// A person with this exact scanned face (up to
    /// [`IDENTITY`](crate::scan_face::IDENTITY) numbers) instead of one picked
    /// by the seed. `recipe.scan_face` still says how much of it to use.
    ///
    /// # Errors
    /// If the anatomy fit fails.
    pub fn with_scan_face(recipe: &PersonRecipe, face: &[f32]) -> Result<Self, PersonError> {
        let (body_c, _) = recipe.coefficients();
        Self::build(recipe, body_c, recipe.mass_kg, Some(face), None, None, true)
    }

    /// A person with explicit body shape coefficients (for example from a
    /// tape-measure fit); the head still comes from the recipe. The
    /// recipe's `mass_kg` is not re-matched.
    ///
    /// # Errors
    /// If the anatomy fit fails.
    pub fn from_body_coefficients(
        recipe: &PersonRecipe,
        body: [f32; BODY_COMPONENTS],
    ) -> Result<Self, PersonError> {
        Self::build(recipe, body, None, None, None, None, true)
    }

    /// As [`Person::from_body_coefficients`] for a body measured off a model:
    /// its limbs already have the model's own shape.
    pub(crate) fn from_measured(
        recipe: &PersonRecipe,
        body: [f32; BODY_COMPONENTS],
    ) -> Result<Self, PersonError> {
        Self::build(recipe, body, None, None, None, None, false)
    }

    /// [`Person::new`] with a last pass over the finished body before the
    /// skeleton is fitted: `finish(skin, joints)` gets the skin in the scan's
    /// rest pose (metres, basis vertex order) and the joints (basis order).
    /// Persona's muscle definition goes in here. `face` is as in
    /// [`Person::with_scan_face`].
    ///
    /// # Errors
    /// If the anatomy fit fails.
    pub fn sculpted(
        recipe: &PersonRecipe,
        face: Option<&[f32]>,
        finish: &dyn Fn(&mut [[f32; 3]], &[[f32; 3]]),
    ) -> Result<Self, PersonError> {
        let (body_c, _) = recipe.coefficients();
        Self::build(recipe, body_c, recipe.mass_kg, face, Some(finish), None, true)
    }

    /// As [`Person::from_body_coefficients`], with this exact scanned face.
    ///
    /// # Errors
    /// If the anatomy fit fails.
    pub fn from_body_and_scan_face(
        recipe: &PersonRecipe,
        body: [f32; BODY_COMPONENTS],
        face: &[f32],
    ) -> Result<Self, PersonError> {
        Self::build(recipe, body, None, Some(face), None, None, true)
    }

    /// A body measured off a model plus its fitted scanned face: the calves
    /// are already the model's own, so do not sculpt them again. This is the
    /// measured-body-with-face path [`crate::body_fit::BodyPreset::person`]
    /// uses for presets carrying `scan` and `face`.
    pub(crate) fn from_measured_with_scan_face(
        recipe: &PersonRecipe,
        body: [f32; BODY_COMPONENTS],
        face: &[f32],
    ) -> Result<Self, PersonError> {
        Self::build(recipe, body, None, Some(face), None, None, false)
    }

    /// [`Person::from_measured_with_scan_face`] plus a dense numeric face warp.
    pub(crate) fn from_measured_with_scan_face_warp(
        recipe: &PersonRecipe,
        body: [f32; BODY_COMPONENTS],
        face: &[f32],
        warp: &FaceWarp,
    ) -> Result<Self, PersonError> {
        warp.validate().map_err(PersonError::Face)?;
        Self::build(recipe, body, None, Some(face), None, Some(warp), false)
    }

    /// [`Person::with_scan_face`] plus a dense numeric [`FaceWarp`] on top of
    /// the 170 GNM numbers. This is what a fitted reference-face preset uses;
    /// `recipe.scan_face` still scales both.
    ///
    /// # Errors
    /// If the warp does not match the identity block or the anatomy fit fails.
    pub fn with_scan_face_warp(
        recipe: &PersonRecipe,
        face: &[f32],
        warp: &FaceWarp,
    ) -> Result<Self, PersonError> {
        warp.validate().map_err(PersonError::Face)?;
        let (body_c, _) = recipe.coefficients();
        Self::build(recipe, body_c, recipe.mass_kg, Some(face), None, Some(warp), true)
    }

    /// [`Person::from_body_and_scan_face`] plus a dense numeric [`FaceWarp`].
    ///
    /// # Errors
    /// If the warp does not match the identity block or the anatomy fit fails.
    pub fn from_body_and_scan_face_warp(
        recipe: &PersonRecipe,
        body: [f32; BODY_COMPONENTS],
        face: &[f32],
        warp: &FaceWarp,
    ) -> Result<Self, PersonError> {
        warp.validate().map_err(PersonError::Face)?;
        Self::build(recipe, body, None, Some(face), None, Some(warp), true)
    }

    fn build(
        recipe: &PersonRecipe,
        mut body_c: [f32; BODY_COMPONENTS],
        match_mass: Option<f32>,
        face: Option<&[f32]>,
        finish: Option<&dyn Fn(&mut [[f32; 3]], &[[f32; 3]])>,
        face_warp: Option<&FaceWarp>,
        own_limbs: bool,
    ) -> Result<Self, PersonError> {
        let basis = Basis::builtin();
        let (_, mut head_c) = recipe.coefficients();
        let scanned = recipe.scan_face.clamp(0.0, 1.0);
        let mut scan_offsets = Vec::new();
        if scanned > 0.0 {
            let faces = ScanFaces::builtin();
            let mut own;
            let c = match face {
                Some(c) => c,
                None => {
                    own = faces.random(recipe.seed, recipe.sex, recipe.face_variety);
                    if let Some(kg) = recipe.mass_kg {
                        faces.set_weight(&mut own, kg / recipe.height_m.powi(2));
                    }
                    &own
                }
            };
            scan_offsets = vec![[0.0; 3]; basis.base.len()];
            faces.add_into(&mut scan_offsets, c, scanned);
            if let Some(w) = face_warp {
                for (&vi, off) in faces.identity.index.iter().zip(&w.offsets) {
                    let o = &mut scan_offsets[vi as usize];
                    for a in 0..3 {
                        o[a] += off[a] * scanned;
                    }
                }
            }
            for h in &mut head_c {
                *h *= 1.0 - scanned;
            }
        }
        let sculpted = recipe.sculpted_head * (1.0 - scanned);
        let shape = |c: &[f32]| -> (Vec<[f32; 3]>, Vec<[f32; 3]>, f32) {
            let (mut v, mut j) = basis.evaluate(c, &head_c);
            if sculpted != 0.0 {
                crate::basis::HeadSculpts::builtin().add_into(&mut v, recipe.sex, sculpted);
            }
            for (p, d) in v.iter_mut().zip(&scan_offsets) {
                for a in 0..3 {
                    p[a] += d[a];
                }
            }
            if recipe.head_size != 0.0 {
                let means = basis.base.iter().chain(&basis.joint_rest);
                for (p, m) in v.iter_mut().chain(j.iter_mut()).zip(means) {
                    let d = crate::basis::head_size_offset(*m, recipe.sex);
                    for a in 0..3 {
                        p[a] += d[a] * recipe.head_size;
                    }
                }
            }
            let (lo, hi) = y_range(&v);
            let s = recipe.height_m / (hi - lo).max(1e-3);
            for p in v.iter_mut().chain(j.iter_mut()) {
                p[1] -= lo;
                for a in p.iter_mut() {
                    *a *= s;
                }
            }
            let vol = mesh_volume(&v, &basis.triangles);
            (v, j, vol)
        };
        // The survey's measurements hold for the sculpted bodies.
        let real = match match_mass {
            Some(kg) if recipe.sculpt > 0.0 && recipe.measured > 0.0 => BodyShape::SCAN.plus(
                &measured::correction(recipe.sex, recipe.height_m, kg),
                recipe.measured.min(1.0),
            ),
            _ => BodyShape::SCAN,
        };
        let l = &recipe.layers;
        let sculpt = recipe.sculpt.clamp(0.0, 1.0);
        let scale = recipe.height_m / crate::body_shape::MEAN_HEIGHT;
        let settle = |pos: &mut [[f32; 3]], joints: &mut [[f32; 3]], thinner: f32| {
            keep_frame(pos, joints, recipe.height_m, recipe.sex);
            body_form::apply(pos, joints, recipe.sex, sculpt, scale);
            // Thin people have less muscle too, and the sculpted man is a
            // strong one.
            let weaker = thinner * (0.3 + 0.2 * recipe.sex.clamp(0.0, 1.0)) * sculpt;
            crate::body_build::apply(pos, joints, recipe.sex, l.brawn - weaker, l.flesh - thinner);
            if own_limbs {
                crate::limb_form::centre_arms(pos, joints, sculpt);
            }
            hollow(pos, thinner.max(0.0) * (0.3 + 0.7 * recipe.sex.clamp(0.0, 1.0)), scale);
            if !real.is_scan() {
                real.apply(pos, joints);
            }
            mesh_volume(pos, &basis.triangles)
        };
        let (mut pos, mut joints, mut vol);
        if let Some(m) = match_mass {
            // Component 0 is overall mass. Below a light but healthy body it
            // folds the ribs in: from there on only flesh comes off, and
            // the ribs give way last of all.
            // GUESS: where that starts, in the component's own spread.
            const LIGHT: f32 = -1.6;
            let want = m / recipe.density();
            let mut build = |mass: f32, thinner: f32| {
                body_c[0] = mass;
                let (mut p, mut j, _) = shape(&body_c);
                let v = settle(&mut p, &mut j, thinner);
                (p, j, v)
            };
            let most = (1.5 + l.flesh).max(0.0);
            // Runs `x` from lighter to heavier until the volume is right.
            let mut find = |mut lo: f32, mut hi: f32, at: &dyn Fn(f32) -> (f32, f32)| {
                let (mut below, mut above) = (None, None);
                let mut best = None;
                for k in 0..24 {
                    // A straight line between the two ends, or halfway.
                    let x = match (below, above) {
                        (Some(a), Some(b)) if k % 3 != 2 => lo + (hi - lo) * (want - a) / (b - a),
                        _ => 0.5 * (lo + hi),
                    };
                    let (mass, thinner) = at(x);
                    let made: (_, _, f32) = build(mass, thinner);
                    let v = made.2;
                    best = Some(made);
                    if (v - want).abs() < 0.0005 * want {
                        break;
                    }
                    if v < want {
                        (lo, below) = (x, Some(v));
                    } else {
                        (hi, above) = (x, Some(v));
                    }
                }
                best.expect("at least one round")
            };
            let light = |thinner: f32| (LIGHT, thinner);
            (pos, joints, vol) = find(LIGHT, 3.5, &|x| (x, 0.0));
            if vol > 1.002 * want && most > 0.0 {
                (pos, joints, vol) = find(-most, 0.0, &|x| light(-x));
            }
            if vol > 1.002 * want {
                (pos, joints, vol) = find(-3.0, LIGHT, &|x| (x, most));
            }
        } else {
            (pos, joints, vol) = shape(&body_c);
            // Given coefficients (a fitted preset, a cast body) get the
            // same sculpted form as bodies made to a mass.
            if sculpt > 0.0 {
                vol = settle(&mut pos, &mut joints, 0.0);
            }
        }
        let shape_limbs = |pos: &mut [[f32; 3]], joints: &[[f32; 3]]| {
            let size = crate::limb_form::calf_strength(recipe).map(|c| c * sculpt);
            crate::limb_form::shape_calves(pos, joints, size);
        };
        let plain = recipe.body.is_scan() && recipe.layers.is_none();
        if !plain || match_mass.is_some() || finish.is_some() {
            // The bust goes on last: its chest wall is its own surface.
            let mut trunk = recipe.body;
            let [bigger, higher] = [BodyArea::Bust, BodyArea::BustLift].map(|a| {
                trunk.set(a, 0.0);
                0.01 * a.step_cm() * recipe.body.get(a) * scale
            });
            // Men get breasts only as far as the slider asks for them.
            let breasts = (1.0 - recipe.sex).max(bigger / (0.02 * scale)).min(1.0);
            if sculpt > 0.0 {
                trunk.apply(&mut pos, &mut joints);
                recipe.layers.apply(&mut pos, &mut joints);
                let own = 1.0 - recipe.sex.clamp(0.0, 1.0);
                body_form::resize_breasts(&mut pos, own, bigger, higher, scale);
            } else {
                // The named builds' small waists hollow the front under the
                // chest; take that out too.
                trunk.apply(&mut pos, &mut joints);
                straight_front(&mut pos, recipe.sex);
                recipe.layers.apply(&mut pos, &mut joints);
                soft_nape(&mut pos);
                free_breasts(&mut pos, breasts, bigger, higher);
            }
            if own_limbs {
                shape_limbs(&mut pos, &joints);
            }
            if let Some(f) = finish {
                f(&mut pos, &joints);
            }
            vol = mesh_volume(&pos, &basis.triangles);
        } else {
            // Every body gets its navel, even with nothing else changed.
            recipe.body.apply(&mut pos, &mut joints);
            if own_limbs {
                shape_limbs(&mut pos, &joints);
            }
        }
        let tape = BodyTape::measure(&pos, &joints);
        let rig = RiggedMesh {
            positions: pos,
            triangles: basis.triangles.clone(),
            joints: basis
                .joints
                .iter()
                .zip(&joints)
                .map(|(bj, &rest)| RigJoint {
                    name: bj.name.clone(),
                    parent: bj.parent,
                    rest,
                })
                .collect(),
            skin_joints: basis.skin_joints.iter().map(|j| j.map(u16::from)).collect(),
            skin_weights: basis.skin_weights.clone(),
        };
        let lm = mhr_landmarks(&rig)?;
        let mut base = AnatomyDna::default().with_seed(recipe.seed);
        base.body_fat = recipe.body_fat.clamp(0.04, 0.5);
        base.muscle_mass = recipe.muscle.clamp(0.6, 1.6);
        let dna = fit_dna(&lm, &base)?;
        let anatomy = generate_anatomy(&dna)?;
        let body = GennyBody::from_rigged(&anatomy, &rig)?;
        let (glo, ghi) = y_range(&body.rest_positions);
        let head_scale = (ghi - glo) / recipe.height_m;
        let pelvic = PelvicAnatomy::try_build_with_state(
            &body,
            &anatomy,
            recipe,
            ghi - glo,
            PelvicState::default(),
        )
        .unwrap_or_else(|| {
            PelvicAnatomy::empty(
                recipe,
                PelvicState::default(),
                0.506 * (ghi - glo),
                0.0,
            )
        });
        let outfit = Outfit::random(recipe.seed, recipe.sex);
        let regions = outfit.regions(&body.rest_positions);
        let mut person = Person {
            recipe: *recipe,
            outfit,
            real_hands: true,
            real_genitalia: true,
            pelvic,
            skin_bed: None,
            perineum_bed: None,
            regions,
            body_coefficients: body_c,
            head_coefficients: head_c,
            anatomy,
            body,
            mass_kg: vol * recipe.density(),
            height_m: recipe.height_m,
            tape,
            head_scale,
            face_shapes: None,
            face: face_weights(&RestingFace::of(recipe.seed).still(), recipe.scan_face),
            resting: RestingFace::of(recipe.seed),
            scan_expression: [0.0; SCAN_EXPRESSIONS],
            seam: seam_split(basis),
        };
        // The reference vulva sits in a slightly recessed anterior crotch
        // block. Recess the skin, then regrow the registered external layer
        // from that skin so the default Person path lands the reference Y and
        // Z anchors (docs/people/crotch-resurfacing-pass-2.md).
        if person.resurface_crotch_front() > 0 {
            person.rebuild_skin_bed();
            person.rebuild_pelvic();
            person.rebuild_perineum_bed();
        }
        // The reference skin blend puts 30-80% femur on the mons and labia.
        // The already-built layer rides those host triangles by per-triangle
        // frames, so a hip pose shears it apart. Pin the host vertices the
        // layer rides to the pelvis and the shield (skin and layer) rides the
        // sacrum as one piece.
        person.couple_pelvic_skin_weights();
        person.couple_perineum_skin_weights();
        person.update_skin_bed_sacrum_mask();
        Ok(person)
    }

    /// Rebuild the external pelvic layer in a procedural deformation state:
    /// male erection / axial stretch or female labial spread / vestibular
    /// opening. Values are clamped to `0..=1`; the default state reproduces
    /// the neutral layer exactly. Call `mesh` afterwards as usual.
    pub fn set_pelvic_state(&mut self, state: PelvicState) {
        let lm = self.pelvic.pubic_landmark();
        if let Some(p) = PelvicAnatomy::try_build_with_state_at(
            &self.body,
            &self.anatomy,
            &self.recipe,
            self.rest_height(),
            state,
            lm[0],
            lm[1],
            self.skin_bed.as_ref(),
        ) {
            self.pelvic = p;
            self.couple_pelvic_skin_weights();
            self.couple_perineum_skin_weights();
        }
    }

    /// (Re)build the dense skin-bed patch from the current rest skin.
    fn rebuild_skin_bed(&mut self) {
        let [py, pz] = self.pelvic.pubic_landmark();
        let h = self.rest_height();
        self.skin_bed = SkinBed::build(
            &self.body.rest_positions,
            &self.body.triangles,
            py,
            pz,
            h,
            self.recipe.sex,
        );
    }

    /// (Re)build the posterior/underside perineum patch (anus + raphe) from
    /// the current rest skin. It excludes the anterior bed's hidden vertices
    /// so the two dense patches never overlap.
    fn rebuild_perineum_bed(&mut self) {
        let [py, pz] = self.pelvic.pubic_landmark();
        let h = self.rest_height();
        let mut ah: std::collections::HashSet<u32> = std::collections::HashSet::new();
        if let Some(b) = &self.skin_bed {
            let tris = &self.body.triangles;
            for &ti in &b.hidden {
                for &v in &tris[ti as usize] {
                    ah.insert(v);
                }
            }
        }
        self.perineum_bed = PerineumBed::build(
            &self.body.rest_positions,
            &self.body.triangles,
            &ah,
            py,
            pz,
            h,
            self.recipe.sex,
        );
    }

    /// Rebuild the external pelvic layer after the rest skin moved (a body
    /// wrap, or any other rest-offset pass). The layer is anchored to host
    /// triangles, so leaving the old one behind would keep folds from the
    /// pre-wrap skin and can bury or float the vulva. State is preserved.
    pub fn rebuild_pelvic(&mut self) {
        let state = self.pelvic.state;
        let lm = self.pelvic.pubic_landmark();
        // A wrap moved the rest skin: re-evaluate the dense bed on it through
        // its host binds before the layer is grown from the dense surface.
        if let Some(b) = self.skin_bed.as_mut() {
            b.reflow(&self.body.rest_positions);
        }
        if let Some(b) = self.perineum_bed.as_mut() {
            b.reflow(&self.body.rest_positions);
        }
        // A wrapped crotch can move out of the pubis-anchored grid; then the
        // rebuild has no valid sample and we keep the old layer (which is
        // still bound to the moved host triangles) instead of panicking.
        if let Some(p) = PelvicAnatomy::try_build_with_state_at(
            &self.body,
            &self.anatomy,
            &self.recipe,
            self.rest_height(),
            state,
            lm[0],
            lm[1],
            self.skin_bed.as_ref(),
        ) {
            self.pelvic = p;
            self.couple_pelvic_skin_weights();
            self.couple_perineum_skin_weights();
        }
    }

    /// Pin the host skin the external pelvic layer rides to the pelvis.
    ///
    /// A generated layer vertex rides one host triangle frame. Where the
    /// reference skin blend gives the mons/labia 30-80% femur weight, hip
    /// flexion turns neighbouring host triangles by tens of degrees against
    /// each other; the layer then shears (up to 8x edge stretch on Vicky at
    /// 45 deg), inverts, and the introitus opens. Those are not anatomical
    /// skin weights for vulva skin: it has to follow the pelvis. Every host
    /// vertex any layer vertex binds to is set to the sacrum.
    fn couple_pelvic_skin_weights(&mut self) {
        let Some(sacrum) = foreplay_anatomy::pose::bone_index(&self.anatomy, "sacrum") else {
            return;
        };
        let tris = &Basis::builtin().triangles;
        let mut pinned = std::collections::BTreeSet::new();
        for i in 0..self.pelvic.vertex_count() {
            let (ht, _, _) = self.pelvic.host_bind(i);
            for &v in &tris[ht as usize] {
                pinned.insert(v as usize);
            }
        }
        for v in pinned {
            // The first slot always holds the dominant bone; the render skin
            // uses four. Clearing the rest keeps the vertex exactly on one
            // bone, so hip rotation cannot blend it at all.
            self.body.bones[v] = [sacrum as u32, 0, 0, 0];
            self.body.weights[v] = [1.0, 0.0, 0.0, 0.0];
        }
        self.update_skin_bed_sacrum_mask();
    }

    fn update_skin_bed_sacrum_mask(&mut self) {
        let Some(sacrum) = foreplay_anatomy::pose::bone_index(&self.anatomy, "sacrum") else {
            return;
        };
        let mask: Vec<bool> = self
            .body
            .bones
            .iter()
            .zip(&self.body.weights)
            .map(|(b, w)| b[0] as usize == sacrum && w[0] >= 0.999)
            .collect();
        let rest = self.body.rest_positions.clone();
        if let Some(bed) = self.skin_bed.as_mut() {
            bed.set_sacrum_mask(&mask, &rest);
        }
    }

    /// Pin the host skin the posterior perineum bed rides to the pelvis.
    ///
    /// Same contract as `couple_pelvic_skin_weights`: the dense bed rides one
    /// host triangle frame per vertex, and the MHR crotch blend gives those
    /// underside triangles 30-90% femur weight. A Walk hip pose then turns
    /// neighbouring host triangles by tens of degrees against each other and
    /// the sheet crosses itself (1521 pairs at 0.3 s). Setting every host
    /// vertex the bed binds to the sacrum makes the buried perineum ride the
    /// pelvis as one piece (the visible boundary ring is welded to it).
    fn couple_perineum_skin_weights(&mut self) {
        let Some(sacrum) = foreplay_anatomy::pose::bone_index(&self.anatomy, "sacrum") else {
            return;
        };
        let Some(bed) = self.perineum_bed.as_ref() else {
            return;
        };
        let tris = &Basis::builtin().triangles;
        let mut pinned = std::collections::BTreeSet::new();
        for i in 0..bed.vertex_count() {
            let (ht, _, _) = bed.host_bind(i);
            for &v in &tris[ht as usize] {
                pinned.insert(v as usize);
            }
        }
        for v in pinned {
            self.body.bones[v] = [sacrum as u32, 0, 0, 0];
            self.body.weights[v] = [1.0, 0.0, 0.0, 0.0];
        }
    }

    /// Change the painted outfit.
    pub fn set_outfit(&mut self, outfit: Outfit) {
        self.outfit = outfit;
        self.regions = outfit.regions(&self.body.rest_positions);
    }

    /// What covers each skin vertex.
    pub fn regions(&self) -> &[Region] {
        &self.regions
    }

    /// Linear RGB per skin vertex (welded order).
    pub fn vertex_colors(&self) -> Vec<[f32; 3]> {
        let skin = self.skin_albedo();
        self.regions
            .iter()
            .map(|r| match r {
                Region::Skin => skin,
                Region::Hair => self.outfit.hair_color,
                Region::Top => self.outfit.top,
                Region::Bottom => self.outfit.bottom,
                Region::Shoes => self.outfit.shoes,
            })
            .collect()
    }

    /// Apply the crotch resurfacing pass to the rest skin (docs/people/
    /// crotch-resurfacing-pass-1.md): lift the fixed midline underside strip
    /// onto the reference fourchette / perineal body / anus arc. Rest
    /// positions only; topology, weights and the closed manifold stay.
    ///
    /// This is opt-in rather than part of [`Person::new`]: the external pelvic
    /// layer is a height field grown from the anterior skin, and moving the
    /// skin under it without re-growing the layer violates
    /// `pelvic.rest_positions == pelvic.place(rest_skin)` and the layer's
    /// measured shape gates. The vulva re-registration agent calls this and
    /// then rebuilds its layer on the resurfaced skin. Returns the moved
    /// vertex count.
    pub fn resurface_crotch(&mut self) -> usize {
        let [py, pz] = self.pelvic.pubic_landmark();
        let h = self.rest_height();
        crate::crotch::resurface(&mut self.body.rest_positions, py, pz, h, self.recipe.sex)
    }

    /// Anterior recess for the registered vulva (docs/people/
    /// crotch-resurfacing-pass-2.md): recede the anterior skin block in z so
    /// the height field lands the reference glans / introitus / fourchette
    /// depths after the PCHIP Y registration. Shifts z only, smooth in x and
    /// tapered in y; topology and weights stay. Call `rebuild_pelvic` after it
    /// so the layer is grown from the receded skin. Returns moved vertices.
    pub fn resurface_crotch_front(&mut self) -> usize {
        let [py, pz] = self.pelvic.pubic_landmark();
        let h = self.rest_height();
        crate::crotch::resurface_front(&mut self.body.rest_positions, py, pz, h, self.recipe.sex)
    }

    /// Moves the rest skin (Genny T-pose space, welded vertex order) by
    /// `offsets`; for sculpting tools such as Persona's face sculpt. The
    /// painted outfit regions are recomputed.
    ///
    /// # Panics
    /// If `offsets` is not one per skin vertex.
    pub fn add_rest_offsets(&mut self, offsets: &[[f32; 3]]) {
        assert_eq!(
            offsets.len(),
            self.body.rest_positions.len(),
            "one offset per skin vertex"
        );
        for (p, d) in self.body.rest_positions.iter_mut().zip(offsets) {
            for a in 0..3 {
                p[a] += d[a];
            }
        }
        // The pelvic layer is grown around the pubic landmark, which lives
        // on the skeleton. A body wrap moves the skin, not the skeleton;
        // carry the landmark with the skin the layer rides, or the rebuilt
        // height field samples where the unwrapped vulva used to be (a 44 mm
        // pubic wrap on Vicky lands outside the wrapped skin and the
        // aperture ellipse falls off the grid). Pose-coupling 51efdd44.
        if self.pelvic.vertex_count() > 0 {
            let mut shift = [0.0f32; 3];
            let n = self.pelvic.vertex_count() as f32;
            for i in 0..self.pelvic.vertex_count() {
                let a = self.pelvic.anchor_vertex(i) as usize;
                for k in 0..3 {
                    shift[k] += offsets[a][k] / n;
                }
            }
            self.pelvic.shift_pubic_landmark(shift);
        }
        // Keep the dense skin-bed patch sewn to the moved rest skin.
        if let Some(b) = self.skin_bed.as_mut() {
            b.reflow(&self.body.rest_positions);
        }
        if let Some(b) = self.perineum_bed.as_mut() {
            b.reflow(&self.body.rest_positions);
        }
        self.regions = self.outfit.regions(&self.body.rest_positions);
    }

    /// Rest skin height in Genny space (its units per metre of `height_m`
    /// are `rest_height() / height_m`).
    pub fn rest_height(&self) -> f32 {
        let (lo, hi) = y_range(&self.body.rest_positions);
        hi - lo
    }

    /// Gives them this face at rest and shows it.
    pub fn set_resting_face(&mut self, face: RestingFace) {
        self.resting = face;
        self.set_face(&face.still());
    }

    /// The face `t` seconds in: `meant` over their [`Person::resting`] face,
    /// with blinks, glances and breath. The eyeballs are the drawer's to turn
    /// ([`FaceMuscles::look_side`] of the muscles this returns).
    pub fn live_face(&mut self, meant: &FaceMuscles, t: f32) -> FaceMuscles {
        let m = self.resting.under(meant, t);
        self.set_face(&m);
        m
    }

    /// Set the face from muscle activations. All off
    /// (`FaceMuscles::default()`) is a mask without any tone.
    pub fn set_face(&mut self, m: &FaceMuscles) {
        self.face = face_weights(m, self.recipe.scan_face);
    }

    /// Gives this person their own expression shapes, laid out like
    /// [`Basis::expressions`] (Persona's `face_tissue` makes them); `None`
    /// goes back to the average ones.
    pub fn set_face_shapes(&mut self, shapes: Option<std::sync::Arc<SparseBlock>>) {
        self.face_shapes = shapes;
    }

    /// Length in rest-skin units of a metre on the mean head.
    pub fn head_scale(&self) -> f32 {
        self.head_scale
    }

    /// Sets the weights of the expression shapes themselves.
    pub fn set_face_weights(&mut self, weights: [f32; FACE_SHAPES]) {
        self.face = weights;
    }

    /// Weights of the expression shapes from the last [`Person::set_face`].
    pub fn face_weights(&self) -> &[f32; FACE_SHAPES] {
        &self.face
    }

    /// Set how strongly a scanned expression shows (0 = off, 1 = as scanned).
    /// They add to each other and to [`Person::set_face`].
    pub fn set_scan_expression(&mut self, e: ScanExpression, amount: f32) {
        self.scan_expression[e as usize] = amount;
    }

    /// Rest skin with the current face, Genny T-pose space.
    pub fn rest_skin(&self) -> Vec<[f32; 3]> {
        let mut v = self.body.rest_positions.clone();
        if self.face.iter().any(|&w| w != 0.0) {
            self.face_shapes
                .as_deref()
                .unwrap_or(&Basis::builtin().expressions)
                .add_into(&mut v, &self.face, self.head_scale);
        }
        if self.scan_expression.iter().any(|&w| w != 0.0) {
            ScanFaces::builtin().expressions.add_into(
                &mut v,
                &self.scan_expression,
                self.head_scale,
            );
        }
        v
    }

    /// Bone matrices for a pose (pass to [`Person::skin`]).
    pub fn bone_matrices(&self, pose: &PoseSpec) -> Result<Vec<Affine>, PersonError> {
        let mut mats = skinning_matrices(&self.anatomy, pose)
            .map_err(|e| PersonError::Pose(format!("{e:?}")))?;
        self.body.seat_fingers(&mut mats);
        Ok(mats)
    }

    /// Skin positions for bone matrices.
    pub fn skin(&self, mats: &[Affine]) -> Vec<[f32; 3]> {
        self.body.skin_from(self.rest_skin(), mats)
    }

    /// Skin positions for a pose.
    pub fn pose(&self, pose: &PoseSpec) -> Result<Vec<[f32; 3]>, PersonError> {
        Ok(self.skin(&self.bone_matrices(pose)?))
    }

    /// Skin positions for a motion at time `t` seconds.
    pub fn animate(&self, motion: Motion, t: f32) -> Result<Vec<[f32; 3]>, PersonError> {
        self.pose(&motion.pose(&self.anatomy, t))
    }

    /// Render mesh (split on UV seams, smooth normals) for skin positions.
    pub fn mesh(&self, skin: &[[f32; 3]]) -> PersonMesh {
        let tris = &Basis::builtin().triangles;
        let colors = self.vertex_colors();
        let source = &self.seam.source;
        let mut m = PersonMesh {
            positions: source.iter().map(|&s| skin[s as usize]).collect(),
            normals: vec![[0.0f32; 3]; source.len()],
            uvs: self.seam.uvs.clone(),
            colors: source.iter().map(|&s| colors[s as usize]).collect(),
            indices: Vec::new(),
            source: source.clone(),
        };
        let parts: Vec<_> = extremities::builtin()
            .iter()
            .filter(|e| match e.end {
                LimbEnd::Hand => self.real_hands,
                LimbEnd::Foot => self.outfit.barefoot,
            })
            .collect();
        let mut hidden = vec![false; tris.len()];
        for &t in parts.iter().flat_map(|e| &e.hidden) {
            hidden[t as usize] = true;
        }
        // Introitus aperture: hide the body-skin triangles under the cut so
        // the visible layer's opening is a real hole, not a dimple in front
        // of closed skin. The collar and throat of the layer line the rim.
        // Dense skin-bed patch: the coarse body triangles it replaces are
        // hidden together with the pelvis layer's aperture triangles.
        let bed = if self.real_genitalia {
            self.skin_bed.as_ref()
        } else {
            None
        };
        if let Some(b) = bed {
            for &t in &b.hidden {
                if let Some(h) = hidden.get_mut(t as usize) {
                    *h = true;
                }
            }
        }
        let pbed = if self.real_genitalia {
            self.perineum_bed.as_ref()
        } else {
            None
        };
        if let Some(b) = pbed {
            for &t in &b.hidden {
                if let Some(h) = hidden.get_mut(t as usize) {
                    *h = true;
                }
            }
        }
        if self.real_genitalia {
            for &t in &self.pelvic.aperture_triangles {
                if let Some(h) = hidden.get_mut(t as usize) {
                    *h = true;
                }
            }
        }
        // Duplicate-surface fix: across the pelvic layer's height-field
        // footprint the layer is the only surface that may draw. Whole
        // anterior-bed / coarse-body triangles under the sheet are hidden by
        // the mask; triangles straddling the footprint boundary are clipped
        // exactly at the sheet boundary (see `occlusion_mask`) so the covered
        // part disappears without opening a hole where the sheet has no
        // coverage. Clipped remainders are emitted as render-only barycentric
        // sub-triangles further down; the sheet's introitus cells are not
        // coverage, and `aperture_triangles` above keeps that cut open.
        let mut layer_bed_occluded: Vec<u32> = Vec::new();
        let mut base_clips: Vec<OcclusionClip> = Vec::new();
        let mut bed_clips: Vec<OcclusionClip> = Vec::new();
        if self.real_genitalia {
            let rest = self.rest_skin();
            let base_mask = self.pelvic.occlusion_mask(&rest, tris);
            for t in base_mask.hidden {
                if let Some(h) = hidden.get_mut(t as usize) {
                    *h = true;
                }
            }
            base_clips = base_mask
                .clips
                .into_iter()
                .filter(|c| !hidden[c.triangle as usize])
                .collect();
            if let Some(b) = bed {
                let bed_mask = self.pelvic.occlusion_mask(&b.rest_positions, &b.triangles);
                layer_bed_occluded = bed_mask.hidden;
                bed_clips = bed_mask.clips;
            }
        }
        let clipped_base: std::collections::HashSet<u32> =
            base_clips.iter().map(|c| c.triangle).collect();
        let clipped_bed: std::collections::HashSet<u32> =
            bed_clips.iter().map(|c| c.triangle).collect();
        // Smooth welded normals from the *visible* body triangles only (the
        // hidden bed block would otherwise keep its coarse normal on the
        // boundary ring).
        let mut wn = vec![[0.0f32; 3]; skin.len()];
        for (ti, t) in tris.iter().enumerate() {
            if hidden[ti] {
                continue;
            }
            let f = face_normal(skin[t[0] as usize], skin[t[1] as usize], skin[t[2] as usize]);
            for &i in t {
                for k in 0..3 {
                    wn[i as usize][k] += f[k];
                }
            }
        }
        let mut bed_placed: Option<(Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<bool>)> = None;
        if let Some(b) = bed {
            let (bp, _) = b.place(skin);
            let (cx, cy, rx, ry) = self.pelvic.aperture_ellipse(self.rest_height());
            let mut bh = b.aperture_hidden(cx, cy, rx, ry);
            for &t in &layer_bed_occluded {
                if let Some(h) = bh.get_mut(t as usize) {
                    *h = true;
                }
            }
            // The patch's own smooth normals …
            let mut bn = vec![[0.0f32; 3]; bp.len()];
            for (ti, t) in b.triangles.iter().enumerate() {
                if bh[ti] || clipped_bed.contains(&(ti as u32)) {
                    continue;
                }
                let f = face_normal(bp[t[0] as usize], bp[t[1] as usize], bp[t[2] as usize]);
                for &i in t {
                    for k in 0..3 {
                        bn[i as usize][k] += f[k];
                    }
                }
            }
            // … plus their faces on the seam hosts, so the untessellated
            // boundary body vertices get the same welded smooth normal.
            for (ti, t) in b.triangles.iter().enumerate() {
                if bh[ti] || clipped_bed.contains(&(ti as u32)) {
                    continue;
                }
                let f = face_normal(bp[t[0] as usize], bp[t[1] as usize], bp[t[2] as usize]);
                for &i in t {
                    if b.is_boundary(i as usize) {
                        let a = b.anchor_vertex(i as usize) as usize;
                        for k in 0..3 {
                            wn[a][k] += f[k];
                        }
                    }
                }
            }
            bed_placed = Some((bp, bn, bh));
        }
        let mut perineum_placed: Option<(Vec<[f32; 3]>, Vec<[f32; 3]>)> = None;
        if let Some(b) = pbed {
            let (pp, _) = b.place(skin);
            let mut pn = vec![[0.0f32; 3]; pp.len()];
            for t in b.triangles.iter() {
                let f = face_normal(pp[t[0] as usize], pp[t[1] as usize], pp[t[2] as usize]);
                for &i in t {
                    for k in 0..3 {
                        pn[i as usize][k] += f[k];
                    }
                }
            }
            for t in b.triangles.iter() {
                let f = face_normal(pp[t[0] as usize], pp[t[1] as usize], pp[t[2] as usize]);
                for &i in t {
                    if b.is_boundary(i as usize) {
                        let a = b.anchor_vertex(i as usize) as usize;
                        for k in 0..3 {
                            wn[a][k] += f[k];
                        }
                    }
                }
            }
            perineum_placed = Some((pp, pn));
        }
        for v in &mut wn {
            let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-12);
            *v = [v[0] / l, v[1] / l, v[2] / l];
        }
        for i in 0..source.len() {
            m.normals[i] = wn[source[i] as usize];
        }
        // The seam-split triangle order is NOT always the basis triangle
        // order (the `hidden` flag is indexed by basis triangle). Map each
        // seam triangle back to its basis triangle through the source id
        // triple, otherwise any hidden triangle past the first re-ordered
        // block hides the wrong face (the perineum bed sits there).
        let mut tri_lookup: std::collections::HashMap<[u32; 3], u32> =
            std::collections::HashMap::with_capacity(tris.len());
        for (i, t) in tris.iter().enumerate() {
            let mut k = *t;
            k.sort_unstable();
            tri_lookup.insert(k, i as u32);
        }
        let seam_visible: Vec<bool> = self
            .seam
            .indices
            .chunks_exact(3)
            .map(|t| {
                let mut k = [
                    self.seam.source[t[0] as usize],
                    self.seam.source[t[1] as usize],
                    self.seam.source[t[2] as usize],
                ];
                k.sort_unstable();
                match tri_lookup.get(&k) {
                    Some(&i) => !hidden[i as usize] && !clipped_base.contains(&i),
                    None => true,
                }
            })
            .collect();
        m.indices = self
            .seam
            .indices
            .chunks_exact(3)
            .zip(&seam_visible)
            .filter(|(_, v)| **v)
            .flat_map(|(t, _)| t.iter().copied())
            .collect();
        for e in parts {
            let first = m.positions.len() as u32;
            let (p, n) = e.place(skin);
            m.positions.extend(p);
            m.normals.extend(n);
            for ((&v, &nail), c) in e.nearest.iter().zip(&e.nail).zip(e.blend_colors(&colors)) {
                m.uvs.push(self.seam.uv_of[v as usize]);
                m.source.push(v);
                // Nail plates are a little lighter and pinker than the skin.
                let tint = [1.12, 1.02, 1.06];
                m.colors
                    .push([0, 1, 2].map(|k| c[k] * (1.0 + (tint[k] - 1.0) * nail)));
            }
            m.indices
                .extend(e.triangles.iter().flatten().map(|i| i + first));
        }
        // Dense skin-bed patch vertices, UV/colour anchored on the body vertex
        // they are bound to (same convention as the pelvic layer).
        if let (Some(b), Some((bp, bn, bh))) = (bed, bed_placed.as_ref()) {
            let first = m.positions.len() as u32;
            for i in 0..bp.len() {
                let a = b.anchor_vertex(i) as usize;
                m.positions.push(bp[i]);
                let nrm = if b.is_boundary(i) {
                    wn[a]
                } else {
                    let l = (bn[i][0] * bn[i][0] + bn[i][1] * bn[i][1] + bn[i][2] * bn[i][2])
                        .sqrt()
                        .max(1e-12);
                    [bn[i][0] / l, bn[i][1] / l, bn[i][2] / l]
                };
                m.normals.push(nrm);
                m.uvs.push(self.seam.uv_of[a]);
                m.colors.push(colors[a]);
                m.source.push(a as u32);
            }
            for (ti, t) in b.triangles.iter().enumerate() {
                if bh[ti] || clipped_bed.contains(&(ti as u32)) {
                    continue;
                }
                m.indices.extend(t.iter().map(|&i| i + first));
            }
        }
        // Dense posterior perineum patch (anus + raphe): same colour / UV /
        // source anchor convention as the anterior bed, with smooth radial
        // funnel darkening around `anus_center` so the recessed pore never
        // renders as a flat bright pink disc in `Person::mesh`.
        if let (Some(b), Some((pp, pn))) = (pbed, perineum_placed.as_ref()) {
            let first = m.positions.len() as u32;
            let ac = b.anus_center();
            for i in 0..pp.len() {
                let a = b.anchor_vertex(i) as usize;
                m.positions.push(pp[i]);
                let nrm = if b.is_boundary(i) {
                    wn[a]
                } else {
                    let l = (pn[i][0] * pn[i][0] + pn[i][1] * pn[i][1] + pn[i][2] * pn[i][2])
                        .sqrt()
                        .max(1e-12);
                    [pn[i][0] / l, pn[i][1] / l, pn[i][2] / l]
                };
                let dx = pp[i][0] - ac[0];
                let dz = pp[i][2] - ac[2];
                let r = (dx * dx + dz * dz).sqrt();
                let ao = if r < 0.0055 {
                    let t = ((r - 0.0015) / (0.0055 - 0.0015)).clamp(0.0, 1.0);
                    let s = t * t * (3.0 - 2.0 * t);
                    0.18 + 0.82 * s
                } else {
                    1.0
                };
                m.normals.push(nrm);
                m.uvs.push(self.seam.uv_of[a]);
                m.colors.push([0, 1, 2].map(|k| colors[a][k] * ao));
                m.source.push(a as u32);
            }
            for t in b.triangles.iter() {
                m.indices.extend(t.iter().map(|&i| i + first));
            }
        }
        // Render-only boundary clips: the footprint-straddling coarse-body
        // and anterior-bed triangles were split exactly at the sheet boundary
        // in `occlusion_mask`. The original triangle is no longer drawn; its
        // uncovered remainder is emitted here with new barycentric vertices
        // (position/normal/uv/colour interpolated on the original triangle).
        // `skin`, the bones, weights and the layer data are unchanged.
        for c in &base_clips {
            let t = tris[c.triangle as usize];
            let (i0, i1, i2) = (t[0] as usize, t[1] as usize, t[2] as usize);
            for part in &c.parts {
                let mut idx = [0u32; 3];
                for (k, w) in part.iter().enumerate() {
                    let mut p = [0.0f32; 3];
                    let mut n = [0.0f32; 3];
                    let mut uv = [0.0f32; 2];
                    let mut col = [0.0f32; 3];
                    for d in 0..3 {
                        p[d] = w[0] * skin[i0][d] + w[1] * skin[i1][d] + w[2] * skin[i2][d];
                        n[d] = w[0] * wn[i0][d] + w[1] * wn[i1][d] + w[2] * wn[i2][d];
                        col[d] = w[0] * colors[i0][d] + w[1] * colors[i1][d] + w[2] * colors[i2][d];
                    }
                    for d in 0..2 {
                        uv[d] = w[0] * self.seam.uv_of[i0][d]
                            + w[1] * self.seam.uv_of[i1][d]
                            + w[2] * self.seam.uv_of[i2][d];
                    }
                    let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-20);
                    let src = if w[0] >= w[1] && w[0] >= w[2] {
                        t[0]
                    } else if w[1] >= w[2] {
                        t[1]
                    } else {
                        t[2]
                    };
                    idx[k] = m.positions.len() as u32;
                    m.positions.push(p);
                    m.normals.push([n[0] / l, n[1] / l, n[2] / l]);
                    m.uvs.push(uv);
                    m.colors.push(col);
                    m.source.push(src);
                }
                m.indices.extend_from_slice(&idx);
            }
        }
        if let (Some(b), Some((bp, bn, bh))) = (bed, bed_placed.as_ref()) {
            for c in &bed_clips {
                if bh[c.triangle as usize] {
                    continue;
                }
                let t = b.triangles[c.triangle as usize];
                for part in &c.parts {
                    let mut idx = [0u32; 3];
                    for (k, w) in part.iter().enumerate() {
                        let mut p = [0.0f32; 3];
                        let mut n = [0.0f32; 3];
                        let mut uv = [0.0f32; 2];
                        let mut col = [0.0f32; 3];
                        for j in 0..3 {
                            let vi = t[j] as usize;
                            let a = b.anchor_vertex(vi) as usize;
                            let nv = if b.is_boundary(vi) {
                                wn[a]
                            } else {
                                let l = (bn[vi][0] * bn[vi][0]
                                    + bn[vi][1] * bn[vi][1]
                                    + bn[vi][2] * bn[vi][2])
                                    .sqrt()
                                    .max(1e-20);
                                [bn[vi][0] / l, bn[vi][1] / l, bn[vi][2] / l]
                            };
                            for d in 0..3 {
                                p[d] += w[j] * bp[vi][d];
                                n[d] += w[j] * nv[d];
                                col[d] += w[j] * colors[a][d];
                            }
                            for d in 0..2 {
                                uv[d] += w[j] * self.seam.uv_of[a][d];
                            }
                        }
                        let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-20);
                        let src = if w[0] >= w[1] && w[0] >= w[2] {
                            b.anchor_vertex(t[0] as usize)
                        } else if w[1] >= w[2] {
                            b.anchor_vertex(t[1] as usize)
                        } else {
                            b.anchor_vertex(t[2] as usize)
                        };
                        idx[k] = m.positions.len() as u32;
                        m.positions.push(p);
                        m.normals.push([n[0] / l, n[1] / l, n[2] / l]);
                        m.uvs.push(uv);
                        m.colors.push(col);
                        m.source.push(src);
                    }
                    m.indices.extend_from_slice(&idx);
                }
            }
        }
        if self.real_genitalia {
            let g = &self.pelvic;
            let first = m.positions.len() as u32;
            let (p, n) = g.place(skin);
            m.positions.extend(p);
            m.normals.extend(n);
            for i in 0..g.vertex_count() {
                let a = g.anchor_vertex(i) as usize;
                let t = g.tint(i);
                m.uvs.push(self.seam.uv_of[a]);
                m.colors.push([0, 1, 2].map(|k| colors[a][k] * t[k]));
                m.source.push(a as u32);
            }
            m.indices
                .extend(g.triangles.iter().flatten().map(|i| i + first));
        }
        m
    }

    /// Triangles of the welded skin (same vertex order as [`Person::skin`]).
    pub fn triangles(&self) -> &[[u32; 3]] {
        &Basis::builtin().triangles
    }

    /// A simple linear-sRGB skin albedo for the recipe's tone (stand-in
    /// until the Matsynth skin layer is wired in).
    pub fn skin_albedo(&self) -> [f32; 3] {
        let t = self.recipe.skin_tone.clamp(0.0, 1.0);
        let fair = [0.80, 0.58, 0.48];
        let deep = [0.18, 0.10, 0.065];
        let mid = [0.55, 0.36, 0.25];
        let (a, b, s) = if t < 0.5 {
            (fair, mid, t * 2.0)
        } else {
            (mid, deep, (t - 0.5) * 2.0)
        };
        [
            a[0] + (b[0] - a[0]) * s,
            a[1] + (b[1] - a[1]) * s,
            a[2] + (b[2] - a[2]) * s,
        ]
    }
}
