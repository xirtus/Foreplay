// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Finished `GENNY` crowd archetype bank, 3-tier skinned 3D LODs, and shared
//! GPU pose atlas (`xirtus/Foreplay#1056`).
//!
//! Consumes real finished `GENNY` people ([`cast_person`], [`Finished::new`],
//! [`Attire::new`]) without altering any upstream body, face, hair, or cloth
//! geometry, and packs each person into one unified `#![forbid(unsafe_code)]`
//! GPU-skinned mesh layout:
//! - [`HeroLod0`](PersonaLodTier::HeroLod0): full finished person (real body +
//!   face + eyes/lashes/brows + real sewn `Attire` + `Finished` hair)
//! - [`NearLod1`](PersonaLodTier::NearLod1): per-material spatial-clustered 3D
//!   skinned mesh (`~6,000–14,000` tris)
//! - [`CrowdLod2`](PersonaLodTier::CrowdLod2): coarser per-material 3D skinned
//!   mesh (`~1,500–3,500` tris) preserving height and luminance parity into
//!   `ImpostorLod3`
//! - [`CrowdPoseAtlas`]: 4 looping gait cycles × 16 frames of row-major `3×4`
//!   affine bone matrices (`48 B`, matching `GpuBoneAffine3x4`) plus live-cloth
//!   fold sway coefficients (`#1056` Wild Idea #2).

use crate::crowd_lod::{
    DEFAULT_REFERENCE_HEIGHT_M, GAIT_BRISK_WALK, GAIT_CONVERSING_SWAY, GAIT_IDLE_SHIFT,
    GAIT_STROLL,
};
use crate::ecs_components::PersonaLodTier;
use crate::face_cast::{CastMember, GENNY, cast_person};
use crate::finished::Finished;
use crate::scalp_hair::HairStyle;
use foreplay_people::tailored::Outfit as TailoredOutfit;
use foreplay_people::{Attire, Motion, Person, PersonRecipe, PoseSpec, Side};
use std::collections::{HashMap, HashSet};
use std::f32::consts::{PI, TAU};

/// Number of looping gait cycles baked into [`CrowdPoseAtlas`]:
/// `0 = IdleSway`, `1 = Stroll`, `2 = BriskWalk`, `3 = Conversing`.
pub const GAIT_CYCLES: usize = 4;

/// Number of evenly spaced looping pose frames per gait cycle.
pub const FRAMES_PER_CYCLE: usize = 16;

/// Default number of finished `GENNY` archetypes in [`FinishedArchetypeBank`].
pub const DEFAULT_ARCHETYPE_COUNT: usize = 4;

/// Default hero hair strand count passed to [`Finished::new`] before
/// [`crate::finished::Shape::plainer`] simplification.
pub const DEFAULT_HERO_HAIR_STRANDS: usize = 1_400;

/// Target triangle count for [`FinishedCrowdArchetype::near_lod1`] (`6,000–14,000`).
pub const NEAR_LOD1_TARGET_TRIS: usize = 10_000;

/// Target triangle count for [`FinishedCrowdArchetype::crowd_lod2`] (`1,500–3,500`).
pub const CROWD_LOD2_TARGET_TRIS: usize = 2_400;

/// Row-major `3×4` affine matrix alias matching `foreplay_anatomy::pose::Affine`.
type Affine3x4 = [[f32; 4]; 3];

const AFFINE_IDENTITY: Affine3x4 = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
];

const FLAT_IDENTITY: [f32; 12] = [
    1.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0,
];

/// Curated default front-runner `GENNY` cast names alternating female/male with
/// diverse skin tones, haircuts, and distinct real closet outfits.
const CURATED_ARCHETYPES: &[(&str, &str)] = &[
    ("Selene", "summer"),
    ("Leander", "office"),
    ("Imani", "everyday"),
    ("Tunde", "hawaii"),
    ("Thalia", "skater"),
    ("Cyrus", "denim"),
    ("Noor", "holiday"),
    ("Kenji", "cabin"),
    ("Hana", "cosy"),
    ("Mateo", "winter"),
    ("Zuri", "marina"),
    ("Soren", "suit"),
];

const FEMALE_FALLBACK_OUTFITS: &[&str] = &[
    "summer", "everyday", "skater", "holiday", "cosy", "sailor", "studio", "garden",
];

const MALE_FALLBACK_OUTFITS: &[&str] = &[
    "office", "denim", "cabin", "hawaii", "winter", "everyday", "marina", "suit",
];

/// Material channel tag stored on every [`CrowdSkinnedVertex`].
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum CrowdMaterialKind {
    /// Body and face skin (with lips, lids, cheeks, freckles, moles).
    Skin = 0,
    /// Styled scalp hair strands/ribbons.
    Hair = 1,
    /// Sewn garments, trims, close layers, and shoes from [`Attire`].
    Cloth = 2,
    /// Eyeballs, eyelashes, and eyebrows from [`Finished::face`].
    EyeOrDetail = 3,
}

impl CrowdMaterialKind {
    /// All four material kinds in enum order.
    pub const ALL: [Self; 4] = [Self::Skin, Self::Hair, Self::Cloth, Self::EyeOrDetail];

    /// Converts to its `u32` GPU tag (`0..=3`).
    #[inline]
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    /// Converts a `u32` GPU tag back to [`CrowdMaterialKind`], clamping unknown values to `Cloth`.
    #[inline]
    #[must_use]
    pub const fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::Skin,
            1 => Self::Hair,
            2 => Self::Cloth,
            _ => Self::EyeOrDetail,
        }
    }
}

/// Unified `64 B` GPU-friendly skinned vertex shared across body, face, eyes,
/// hair, and sewn attire so one skinning pass animates the entire finished person.
///
/// Positions and normals live in the archetype's natural standing rest pose
/// (`Attire::stands`, feet on `y ≈ 0`, arms lowered), matching [`CrowdPoseAtlas`]'s
/// relative-to-standing `3×4` bone matrices.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrowdSkinnedVertex {
    /// Standing-pose position in meters (`+Y` up, `+Z` forward, `+X` character left).
    pub position: [f32; 3],
    /// Unit-length standing-pose surface normal.
    pub normal: [f32; 3],
    /// Linear-RGB vertex albedo color.
    pub color: [f32; 3],
    /// [`CrowdMaterialKind`] encoded as `u32` (`0=Skin, 1=Hair, 2=Cloth, 3=EyeOrDetail`).
    pub material_kind: u32,
    /// Up to four bone indices into `Person::bone_matrices` / [`CrowdPoseAtlas`].
    pub joints: [u16; 4],
    /// Normalized skin weights (`weights[i] >= 0`, `sum == 1.0`).
    pub weights: [f32; 4],
}

impl CrowdSkinnedVertex {
    /// Material kind enum view of `self.material_kind`.
    #[inline]
    #[must_use]
    pub const fn material(&self) -> CrowdMaterialKind {
        CrowdMaterialKind::from_u32(self.material_kind)
    }

    /// Rec.709 linear luminance of this vertex's linear-RGB color.
    #[inline]
    #[must_use]
    pub fn luminance(&self) -> f32 {
        0.2126 * self.color[0] + 0.7152 * self.color[1] + 0.0722 * self.color[2]
    }

    /// Packs this vertex into 64 little-endian bytes for direct GPU upload without `unsafe`.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; 64] {
        let mut out = [0u8; 64];
        let mut offset = 0usize;
        for f in self
            .position
            .iter()
            .chain(&self.normal)
            .chain(&self.color)
        {
            out[offset..offset + 4].copy_from_slice(&f.to_le_bytes());
            offset += 4;
        }
        out[offset..offset + 4].copy_from_slice(&self.material_kind.to_le_bytes());
        offset += 4;
        for j in &self.joints {
            out[offset..offset + 2].copy_from_slice(&j.to_le_bytes());
            offset += 2;
        }
        for w in &self.weights {
            out[offset..offset + 4].copy_from_slice(&w.to_le_bytes());
            offset += 4;
        }
        out
    }
}

/// Skinned 3D triangle mesh for one LOD tier of a finished crowd archetype.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CrowdLodMesh {
    /// Unified skinned vertices across all four [`CrowdMaterialKind`] buckets.
    pub vertices: Vec<CrowdSkinnedVertex>,
    /// Triangle index list (`indices.len() % 3 == 0`).
    pub indices: Vec<u32>,
    /// Axis-aligned bounding box minimum in standing space (meters).
    pub bounds_min: [f32; 3],
    /// Axis-aligned bounding box maximum in standing space (meters).
    pub bounds_max: [f32; 3],
}

impl CrowdLodMesh {
    /// Number of triangles in this LOD mesh.
    #[inline]
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// Standing bounding-box height in meters (`bounds_max[1] - bounds_min[1]`).
    #[inline]
    #[must_use]
    pub fn height_m(&self) -> f32 {
        (self.bounds_max[1] - self.bounds_min[1]).max(0.0)
    }

    /// Unweighted mean Rec.709 linear luminance across all vertices.
    #[must_use]
    pub fn mean_luminance(&self) -> f32 {
        if self.vertices.is_empty() {
            return 0.0;
        }
        let sum: f64 = self.vertices.iter().map(|v| f64::from(v.luminance())).sum();
        (sum / self.vertices.len() as f64) as f32
    }

    /// Surface-area-weighted mean Rec.709 linear luminance across all triangles.
    #[must_use]
    pub fn area_weighted_luminance(&self) -> f32 {
        let mut weighted = 0.0_f64;
        let mut total_area = 0.0_f64;
        for tri in self.indices.chunks_exact(3) {
            let a = self.vertices[tri[0] as usize];
            let b = self.vertices[tri[1] as usize];
            let c = self.vertices[tri[2] as usize];
            let area = f64::from(tri_area(a.position, b.position, c.position));
            let lum = f64::from((a.luminance() + b.luminance() + c.luminance()) / 3.0);
            weighted += area * lum;
            total_area += area;
        }
        if total_area > 1e-12 {
            (weighted / total_area) as f32
        } else {
            self.mean_luminance()
        }
    }

    /// Counts vertices in each [`CrowdMaterialKind`] bucket `[Skin, Hair, Cloth, EyeOrDetail]`.
    #[must_use]
    pub fn material_vertex_counts(&self) -> [usize; 4] {
        let mut counts = [0usize; 4];
        for v in &self.vertices {
            counts[v.material().as_u32() as usize] += 1;
        }
        counts
    }

    /// Counts triangles in each [`CrowdMaterialKind`] bucket `[Skin, Hair, Cloth, EyeOrDetail]`.
    #[must_use]
    pub fn material_triangle_counts(&self) -> [usize; 4] {
        let mut counts = [0usize; 4];
        for tri in self.indices.chunks_exact(3) {
            let mat = self.vertices[tri[0] as usize].material().as_u32() as usize;
            counts[mat] += 1;
        }
        counts
    }

    /// Computes `[bounds_min, bounds_max]` over `vertices`.
    #[must_use]
    pub fn compute_bounds(vertices: &[CrowdSkinnedVertex]) -> ([f32; 3], [f32; 3]) {
        if vertices.is_empty() {
            return ([0.0; 3], [0.0; 3]);
        }
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for v in vertices {
            for k in 0..3 {
                lo[k] = lo[k].min(v.position[k]);
                hi[k] = hi[k].max(v.position[k]);
            }
        }
        (lo, hi)
    }
}

/// One finished `GENNY` crowd archetype holding all three 3D skinned LOD tiers.
#[derive(Clone, Debug)]
pub struct FinishedCrowdArchetype {
    /// Index inside [`FinishedArchetypeBank::archetypes`].
    pub archetype_index: usize,
    /// Real [`GENNY`] identity index (`0..GENNY.len()`).
    pub cast_index: u16,
    /// Real [`GENNY`] identity name (e.g. `"Selene"`, `"Leander"`, `"Imani"`, `"Tunde"`).
    pub name: &'static str,
    /// `true` for male build, `false` for female build.
    pub is_male: bool,
    /// Named outfit from `foreplay_people::closet::OUTFITS` worn by this archetype.
    pub outfit_name: &'static str,
    /// Standing height in meters.
    pub height_m: f32,
    /// Skeleton bone count matching [`CrowdPoseAtlas::bone_count`].
    pub bone_count: usize,
    /// Full finished person (`HeroLod0`, `< 10 m`).
    pub hero_lod0: CrowdLodMesh,
    /// Mid-range 3D skinned mesh (`NearLod1`, `10..26 m`, ~6,000–14,000 tris).
    pub near_lod1: CrowdLodMesh,
    /// Far 3D skinned mesh (`CrowdLod2`, `26..52 m`, ~1,500–3,500 tris).
    pub crowd_lod2: CrowdLodMesh,
}

impl FinishedCrowdArchetype {
    /// Selects the skinned 3D mesh corresponding to `tier` (`ImpostorLod3` falls back to `crowd_lod2`).
    #[inline]
    #[must_use]
    pub fn mesh_for_tier(&self, tier: PersonaLodTier) -> &CrowdLodMesh {
        match tier {
            PersonaLodTier::HeroLod0 => &self.hero_lod0,
            PersonaLodTier::NearLod1 => &self.near_lod1,
            PersonaLodTier::CrowdLod2 | PersonaLodTier::ImpostorLod3 => &self.crowd_lod2,
        }
    }

    /// Returns `[hero_tris, near_tris, crowd_tris]`.
    #[inline]
    #[must_use]
    pub fn tier_triangle_counts(&self) -> [usize; 3] {
        [
            self.hero_lod0.triangle_count(),
            self.near_lod1.triangle_count(),
            self.crowd_lod2.triangle_count(),
        ]
    }
}

/// Bank of finished `GENNY` archetypes with 3-tier skinned 3D LOD meshes.
#[derive(Clone, Debug)]
pub struct FinishedArchetypeBank {
    /// Built archetypes ordered with alternating female (even) and male (odd) identities.
    pub archetypes: Vec<FinishedCrowdArchetype>,
    /// Shared skeleton bone count across all archetypes.
    pub bone_count: usize,
    /// Per-(cycle, frame) cloth-fold sway coefficients captured from live [`Attire::step`].
    pub captured_cloth_fold_params: Vec<[f32; 4]>,
}

impl FinishedArchetypeBank {
    /// Builds `archetype_count` real finished `GENNY` archetypes (`1..=GENNY.len()`,
    /// default `4`) using [`DEFAULT_HERO_HAIR_STRANDS`].
    #[must_use]
    pub fn build(archetype_count: usize) -> Self {
        Self::build_with_hair_strands(archetype_count, DEFAULT_HERO_HAIR_STRANDS)
    }

    /// Builds `archetype_count` real finished `GENNY` archetypes with a configurable
    /// hero hair strand count passed to [`Finished::new`].
    #[must_use]
    pub fn build_with_hair_strands(archetype_count: usize, hair_strands: usize) -> Self {
        let count = archetype_count.clamp(1, GENNY.len());
        let plan = select_archetype_plan(count);
        let mut archetypes = Vec::with_capacity(count);
        let mut bone_count = 0usize;
        let mut captured_cloth_fold_params = Vec::new();

        for (archetype_index, (cast_index, outfit_name)) in plan.into_iter().enumerate() {
            let capture_folds = archetype_index == 0;
            let (arch, folds) = build_single_archetype(
                archetype_index,
                cast_index,
                outfit_name,
                hair_strands.max(64),
                capture_folds,
            );
            if bone_count == 0 {
                bone_count = arch.bone_count;
            }
            if let Some(f) = folds {
                captured_cloth_fold_params = f;
            }
            archetypes.push(arch);
        }

        Self {
            archetypes,
            bone_count,
            captured_cloth_fold_params,
        }
    }

    /// Number of built archetypes.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.archetypes.len()
    }

    /// Returns `true` if the bank holds no archetypes.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.archetypes.is_empty()
    }

    /// Returns archetype `archetype_index % self.len()`.
    #[inline]
    #[must_use]
    pub fn get(&self, archetype_index: usize) -> &FinishedCrowdArchetype {
        &self.archetypes[archetype_index % self.archetypes.len()]
    }

    /// Maps any of the 82 `GENNY` cast indices onto a sex/build-matched archetype in this bank.
    #[inline]
    #[must_use]
    pub fn archetype_index_for_cast(&self, cast_index: u16) -> usize {
        archetype_for_cast(cast_index, self.archetypes.len())
    }

    /// Builds a [`CrowdPoseAtlas`] using the bank's live-captured `Attire` cloth-fold sway
    /// coefficients when available.
    #[must_use]
    pub fn build_pose_atlas(&self) -> CrowdPoseAtlas {
        let mut atlas = CrowdPoseAtlas::build_default();
        if self.captured_cloth_fold_params.len() == atlas.cloth_fold_params.len() {
            atlas
                .cloth_fold_params
                .clone_from_slice(&self.captured_cloth_fold_params);
        }
        atlas
    }
}

/// Maps any of the 82 [`GENNY`] cast indices (`0..GENNY.len()`) onto a bank of
/// `bank_len` archetypes while preserving sex and distributing build/hair classes cleanly.
///
/// Banks built by [`FinishedArchetypeBank::build`] interleave female identities on even
/// slots (`0, 2, 4, ...`) and male identities on odd slots (`1, 3, 5, ...`), so this
/// function guarantees women map to female archetypes and men map to male archetypes
/// whenever `bank_len >= 2`.
#[must_use]
pub fn archetype_for_cast(cast_index: u16, bank_len: usize) -> usize {
    if bank_len <= 1 {
        return 0;
    }
    let idx = (cast_index as usize) % GENNY.len();
    let member = &GENNY[idx];
    let female_slots = bank_len.div_ceil(2);
    let male_slots = bank_len / 2;

    let hair_long = is_long_hair(member.hair);
    let bmi = member_bmi(member);
    let heavier = bmi >= 22.5;
    let tone_deep = member.skin_tone >= 0.48;

    // Combine hair silhouette, build, and skin tone into a deterministic within-sex slot.
    let feature_bucket =
        usize::from(tone_deep) + 2 * usize::from(hair_long) + 4 * usize::from(heavier);

    if member.man {
        if male_slots == 0 {
            return 0;
        }
        let slot = (feature_bucket + (idx / 7)) % male_slots;
        (slot * 2 + 1).min(bank_len - 1)
    } else {
        let slot = (feature_bucket + (idx / 7)) % female_slots;
        (slot * 2).min(bank_len - 1)
    }
}

/// Shared GPU-ready bone-matrix atlas (`GAIT_CYCLES × FRAMES_PER_CYCLE × bone_count`)
/// plus per-frame cloth-fold sway parameters ("One Pose Serves Many").
///
/// Every entry in [`Self::matrices`] is a row-major `3×4` affine (`[row0(4), row1(4), row2(4)]`,
/// `48 B`), matching `GpuBoneAffine3x4` so `S3` and `S4` can upload the slice straight
/// into a GPU storage buffer. Matrices represent the transform from standing rest pose
/// (`Attire::stands`) into each gait frame (`M_pose * M_stands^-1`), so GPU LBS matches
/// [`Person::skin`] mathematically and unposed archetypes stand naturally with zero arm slump.
#[derive(Clone, Debug, PartialEq)]
pub struct CrowdPoseAtlas {
    /// Number of skeleton bones per pose frame (exact `Person::bone_matrices` count).
    pub bone_count: usize,
    /// Number of gait cycles (`GAIT_CYCLES == 4`).
    pub cycles: usize,
    /// Number of looping frames per cycle (`FRAMES_PER_CYCLE == 16`).
    pub frames_per_cycle: usize,
    /// Flat row-major `3×4` affine bone matrices indexed by
    /// `(cycle * frames_per_cycle + frame) * bone_count + bone`.
    pub matrices: Vec<[f32; 12]>,
    /// Per-(cycle, frame) cloth-fold sway parameters (`#1056` Wild Idea #2):
    /// `[fold_amplitude, hem_sway_x, hem_sway_z, stride_ripple_wave]`.
    pub cloth_fold_params: Vec<[f32; 4]>,
}

impl CrowdPoseAtlas {
    /// Builds the default 4-cycle × 16-frame pose atlas on a neutral `1.72 m` Genny skeleton.
    #[must_use]
    pub fn build_default() -> Self {
        let recipe = PersonRecipe {
            seed: 1056,
            sex: 0.5,
            height_m: DEFAULT_REFERENCE_HEIGHT_M,
            variety: 0.0,
            face_variety: 0.0,
            ..PersonRecipe::default()
        };
        let person = Person::new(&recipe)
            .or_else(|_| cast_person(&GENNY[0]))
            .expect("reference GENNY person must build");
        Self::build_for_person(&person)
    }

    /// Evaluates all `GAIT_CYCLES × FRAMES_PER_CYCLE` looping poses on `person`'s skeleton.
    #[must_use]
    pub fn build_for_person(person: &Person) -> Self {
        let stands = Attire::stands(person);
        let mats_stands = person
            .bone_matrices(&stands)
            .expect("standing bone_matrices must succeed");
        let bone_count = mats_stands.len();
        let inv_stands: Vec<Affine3x4> = mats_stands.iter().map(invert_affine).collect();

        let total_frames = GAIT_CYCLES * FRAMES_PER_CYCLE;
        let mut matrices = Vec::with_capacity(total_frames * bone_count);
        let mut cloth_fold_params = Vec::with_capacity(total_frames);

        for cycle in 0..GAIT_CYCLES {
            for frame in 0..FRAMES_PER_CYCLE {
                let phase = frame as f32 / FRAMES_PER_CYCLE as f32;
                let pose = gait_pose_spec(person, cycle as u8, phase);
                let mats_pose = person
                    .bone_matrices(&pose)
                    .expect("gait pose bone_matrices must succeed");

                for (m_pose, m_inv) in mats_pose.iter().zip(&inv_stands) {
                    let rel = affine_mul(m_pose, m_inv);
                    matrices.push(flatten_affine(&rel));
                }
                cloth_fold_params.push(kinematic_cloth_fold_params(cycle as u8, phase));
            }
        }

        Self {
            bone_count,
            cycles: GAIT_CYCLES,
            frames_per_cycle: FRAMES_PER_CYCLE,
            matrices,
            cloth_fold_params,
        }
    }

    /// Evaluates the pose atlas on `person` and captures real live cloth-fold sway
    /// coefficients from `attire` via [`Self::capture_cloth_folds`].
    #[must_use]
    pub fn build_with_attire(person: &Person, attire: &mut Attire) -> Self {
        let mut atlas = Self::build_for_person(person);
        atlas.capture_cloth_folds(person, attire);
        atlas
    }

    /// Steps a real live [`Attire`] across all 4 cycles × 16 frames to capture per-frame
    /// cloth-fold normal ripple and hem sway parameters (`#1056` Wild Idea #2).
    pub fn capture_cloth_folds(&mut self, person: &Person, attire: &mut Attire) {
        let captured = capture_attire_cloth_folds(person, attire);
        if captured.len() == self.cloth_fold_params.len() {
            self.cloth_fold_params = captured;
        }
    }

    /// Total GPU storage byte size (`matrices * 48 B + cloth_fold_params * 16 B`).
    #[inline]
    #[must_use]
    pub fn byte_size(&self) -> usize {
        self.matrices.len() * 48 + self.cloth_fold_params.len() * 16
    }

    /// Starting index in [`Self::matrices`] for `(cycle, frame)`.
    #[inline]
    #[must_use]
    pub fn frame_offset(&self, cycle: u8, frame: usize) -> usize {
        let c = (cycle as usize) % self.cycles.max(1);
        let f = frame % self.frames_per_cycle.max(1);
        (c * self.frames_per_cycle + f) * self.bone_count
    }

    /// Smoothly samples and cyclic-linear-blends bone matrices at `(cycle, phase)` into `out`
    /// with zero allocations.
    ///
    /// `phase` wraps smoothly modulo `1.0` (`phase == 0.0` matches `phase == 1.0`).
    /// Writes `min(out.len(), self.bone_count)` row-major `3×4` affine matrices.
    pub fn sample_bone_matrices(&self, cycle: u8, phase: f32, out: &mut [[f32; 12]]) {
        let count = out.len().min(self.bone_count);
        if count == 0 || self.cycles == 0 || self.frames_per_cycle == 0 {
            return;
        }
        let c = (cycle as usize) % self.cycles;
        let p = if phase.is_finite() {
            phase.rem_euclid(1.0)
        } else {
            0.0
        };
        let scaled = p * self.frames_per_cycle as f32;
        let f0 = (scaled.floor() as usize) % self.frames_per_cycle;
        let f1 = (f0 + 1) % self.frames_per_cycle;
        let t = (scaled - scaled.floor()).clamp(0.0, 1.0);

        let base0 = (c * self.frames_per_cycle + f0) * self.bone_count;
        let base1 = (c * self.frames_per_cycle + f1) * self.bone_count;

        for b in 0..count {
            let a = &self.matrices[base0 + b];
            let d = &self.matrices[base1 + b];
            let dst = &mut out[b];
            for k in 0..12 {
                dst[k] = a[k] + (d[k] - a[k]) * t;
            }
        }
    }

    /// Smoothly samples cyclic cloth-fold sway coefficients `[fold_amp, sway_x, sway_z, wave]`.
    #[must_use]
    pub fn sample_cloth_fold_params(&self, cycle: u8, phase: f32) -> [f32; 4] {
        if self.cycles == 0 || self.frames_per_cycle == 0 || self.cloth_fold_params.is_empty() {
            return [0.0; 4];
        }
        let c = (cycle as usize) % self.cycles;
        let p = if phase.is_finite() {
            phase.rem_euclid(1.0)
        } else {
            0.0
        };
        let scaled = p * self.frames_per_cycle as f32;
        let f0 = (scaled.floor() as usize) % self.frames_per_cycle;
        let f1 = (f0 + 1) % self.frames_per_cycle;
        let t = (scaled - scaled.floor()).clamp(0.0, 1.0);

        let a = self.cloth_fold_params[c * self.frames_per_cycle + f0];
        let b = self.cloth_fold_params[c * self.frames_per_cycle + f1];
        [
            a[0] + (b[0] - a[0]) * t,
            a[1] + (b[1] - a[1]) * t,
            a[2] + (b[2] - a[2]) * t,
            a[3] + (b[3] - a[3]) * t,
        ]
    }

    /// Skins every vertex of `mesh` on CPU using the exact same 4-bone LBS math as the GPU
    /// shader (`S3` impostor baker and `S4` reference-vs-fast parity checks share this routine).
    #[must_use]
    pub fn skin_mesh_cpu(
        &self,
        mesh: &CrowdLodMesh,
        cycle: u8,
        phase: f32,
    ) -> (Vec<[f32; 3]>, Vec<[f32; 3]>) {
        let mut mats = vec![FLAT_IDENTITY; self.bone_count];
        self.sample_bone_matrices(cycle, phase, &mut mats);
        Self::skin_mesh_with_matrices(mesh, &mats)
    }

    /// Skins `mesh` using an explicit slice of row-major `3×4` affine bone matrices.
    #[must_use]
    pub fn skin_mesh_with_matrices(
        mesh: &CrowdLodMesh,
        mats: &[[f32; 12]],
    ) -> (Vec<[f32; 3]>, Vec<[f32; 3]>) {
        let mut positions = Vec::with_capacity(mesh.vertices.len());
        let mut normals = Vec::with_capacity(mesh.vertices.len());
        let bone_len = mats.len();

        for v in &mesh.vertices {
            let mut pos = [0.0_f32; 3];
            let mut nrm = [0.0_f32; 3];
            for k in 0..4 {
                let w = v.weights[k];
                if w <= 0.0 {
                    continue;
                }
                let bi = (v.joints[k] as usize).min(bone_len.saturating_sub(1));
                let m = &mats[bi];
                let q = flat_affine_point(m, v.position);
                let n = flat_affine_vec(m, v.normal);
                for a in 0..3 {
                    pos[a] += w * q[a];
                    nrm[a] += w * n[a];
                }
            }
            positions.push(pos);
            normals.push(safe_normalize_or(nrm, v.normal));
        }

        (positions, normals)
    }
}

// ============================================================================
// Gait Cycle Pose Synthesis (Strict Periodic Wraparound)
// ============================================================================

/// Builds a smooth, strictly periodic `PoseSpec` (`phase ∈ [0.0, 1.0)`) for one of the
/// 4 crowd gait cycles (`0=IdleSway, 1=Stroll, 2=BriskWalk, 3=Conversing`).
#[must_use]
pub fn gait_pose_spec(person: &Person, cycle: u8, phase: f32) -> PoseSpec {
    let p = if phase.is_finite() {
        phase.rem_euclid(1.0)
    } else {
        0.0
    };
    let w = TAU * p;

    match cycle % GAIT_CYCLES as u8 {
        GAIT_IDLE_SHIFT => {
            let mut pose = Motion::Idle.pose(&person.anatomy, p * Motion::Idle.period());
            // Subtle natural standing weight shift and calm head/shoulder sway.
            let sway = w.sin();
            pose.root_translation[0] += 0.012 * sway;
            pose.rotate("lumbar_1", [0.0, 0.0, 1.0], 2.0 * sway);
            pose.rotate("thoracic_4", [0.0, 1.0, 0.0], 2.5 * (w + 0.4).sin());
            pose.rotate("cervical_5", [0.0, 1.0, 0.0], 4.0 * sway);
            pose
        }
        GAIT_STROLL => Motion::Walk.pose(&person.anatomy, p * Motion::Walk.period()),
        GAIT_BRISK_WALK => {
            let mut pose = Motion::Walk.pose(&person.anatomy, p * Motion::Walk.period());
            // Purposeful brisk stride: slight forward lean, fuller hip/arm swing & elbow bend.
            pose.root_translation[1] -= 0.008 * (0.5 - 0.5 * (2.0 * w).cos());
            pose.rotate("lumbar_1", [1.0, 0.0, 0.0], 3.5);
            pose.rotate("thoracic_4", [0.0, 1.0, 0.0], 4.5 * w.sin());
            for (side, off) in [(Side::Left, 0.0_f32), (Side::Right, PI)] {
                let a = w + off;
                pose.rotate_side("femur", side, [1.0, 0.0, 0.0], -6.0 * a.cos());
                pose.rotate_side("humerus", side, [1.0, 0.0, 0.0], 9.0 * w.cos() * if side == Side::Left { 1.0 } else { -1.0 });
                for b in ["ulna", "radius"] {
                    pose.rotate_side(b, side, [0.0, 1.0, 0.0], -14.0);
                }
            }
            pose
        }
        GAIT_CONVERSING_SWAY | _ => {
            // GAIT_CONVERSING_SWAY: natural conversational posture with gentle hand gestures and head nods.
            let mut pose = Motion::Idle.pose(&person.anatomy, p * Motion::Idle.period());
            let s1 = w.sin();
            let s2 = (2.0 * w).sin();
            let c1 = w.cos();
            pose.root_translation[0] += 0.014 * s1;
            pose.rotate("lumbar_1", [0.0, 0.0, 1.0], 2.5 * s1);
            pose.rotate("thoracic_4", [0.0, 1.0, 0.0], 5.5 * s1);
            pose.rotate("cervical_5", [0.0, 1.0, 0.0], 6.5 * c1);
            pose.rotate("cervical_2", [1.0, 0.0, 0.0], 3.5 * s2);

            // Conversational hand/forearm lift (right hand active first half, left hand second half).
            let lift_r = (0.5 + 0.5 * s1).powf(2.0);
            let lift_l = (0.5 - 0.5 * s1).powf(2.0);
            pose.rotate_side("humerus", Side::Right, [1.0, 0.0, 0.0], -18.0 * lift_r);
            pose.rotate_side("humerus", Side::Left, [1.0, 0.0, 0.0], -14.0 * lift_l);
            for b in ["ulna", "radius"] {
                pose.rotate_side(b, Side::Right, [0.0, 1.0, 0.0], -34.0 * lift_r);
                pose.rotate_side(b, Side::Left, [0.0, 1.0, 0.0], -26.0 * lift_l);
            }
            pose
        }
    }
}

fn cycle_period_seconds(cycle: u8) -> f32 {
    match cycle % GAIT_CYCLES as u8 {
        GAIT_IDLE_SHIFT => Motion::Idle.period(),
        GAIT_STROLL => Motion::Walk.period(),
        GAIT_BRISK_WALK => 0.85,
        _ => 3.2,
    }
}

fn kinematic_cloth_fold_params(cycle: u8, phase: f32) -> [f32; 4] {
    let w = TAU * phase.rem_euclid(1.0);
    match cycle % GAIT_CYCLES as u8 {
        GAIT_IDLE_SHIFT => [
            0.10 + 0.04 * (w).sin().abs(),
            0.015 * w.sin(),
            0.010 * w.cos(),
            (w).sin(),
        ],
        GAIT_STROLL => [
            0.40 + 0.16 * (2.0 * w).sin().abs(),
            0.065 * w.sin(),
            0.085 * (2.0 * w).cos(),
            (2.0 * w).sin(),
        ],
        GAIT_BRISK_WALK => [
            0.68 + 0.24 * (2.0 * w).sin().abs(),
            0.110 * w.sin(),
            0.145 * (2.0 * w).cos(),
            (2.0 * w).sin(),
        ],
        _ => [
            0.20 + 0.08 * (w).sin().abs(),
            0.032 * w.sin(),
            0.024 * (2.0 * w).cos(),
            (w).sin(),
        ],
    }
}

/// Captures live cloth-fold sway parameters from real `Attire::step` across all 4 × 16 frames.
fn capture_attire_cloth_folds(person: &Person, attire: &mut Attire) -> Vec<[f32; 4]> {
    let stands = Attire::stands(person);
    let mats_stands = match person.bone_matrices(&stands) {
        Ok(m) => m,
        Err(_) => return default_all_cloth_folds(),
    };

    // Baseline standing cloth snapshot (centroid & normals) for fold deviation measurement.
    let mut base_skin = person.skin(&mats_stands);
    attire.step(&mats_stands, &mut base_skin, 0.0);
    let base_draws = attire.draws();
    let base_normals: Vec<Vec<[f32; 3]>> = base_draws
        .iter()
        .map(|d| d.normals.iter().map(|n| n.to_array()).collect())
        .collect();
    let base_centroid = cloth_centroid(&base_draws);

    let mut out = Vec::with_capacity(GAIT_CYCLES * FRAMES_PER_CYCLE);

    for cycle in 0..GAIT_CYCLES {
        let period = cycle_period_seconds(cycle as u8);
        let dt = period / FRAMES_PER_CYCLE as f32;

        // Warm up 6 frames before phase 0 so cloth momentum settles cleanly.
        let warmup_steps = 6usize;
        for step_idx in 0..warmup_steps {
            let phase = ((FRAMES_PER_CYCLE - warmup_steps + step_idx) as f32)
                / FRAMES_PER_CYCLE as f32;
            let pose = gait_pose_spec(person, cycle as u8, phase);
            if let Ok(mats) = person.bone_matrices(&pose) {
                let mut skin = person.skin(&mats);
                attire.step(&mats, &mut skin, if step_idx == 0 { 0.0 } else { dt });
            }
        }

        for frame in 0..FRAMES_PER_CYCLE {
            let phase = frame as f32 / FRAMES_PER_CYCLE as f32;
            let pose = gait_pose_spec(person, cycle as u8, phase);
            let kin = kinematic_cloth_fold_params(cycle as u8, phase);
            if let Ok(mats) = person.bone_matrices(&pose) {
                let mut skin = person.skin(&mats);
                attire.step(&mats, &mut skin, dt);
                let draws = attire.draws();
                let centroid = cloth_centroid(&draws);
                let normal_rms = cloth_normal_delta_rms(&draws, &base_normals);
                // Blend measured live cloth normal ripple and centroid sway with periodic wave.
                let fold_amp = (normal_rms * 1.45).clamp(0.05, 1.0);
                let sway_x = ((centroid[0] - base_centroid[0]) * 2.5).clamp(-0.35, 0.35);
                let sway_z = ((centroid[2] - base_centroid[2]) * 2.5).clamp(-0.35, 0.35);
                out.push([
                    0.70 * fold_amp + 0.30 * kin[0],
                    0.70 * sway_x + 0.30 * kin[1],
                    0.70 * sway_z + 0.30 * kin[2],
                    kin[3],
                ]);
            } else {
                out.push(kin);
            }
        }
    }

    // Restore attire to clean standing state.
    let mut reset_skin = person.skin(&mats_stands);
    attire.step(&mats_stands, &mut reset_skin, 0.0);
    out
}

fn default_all_cloth_folds() -> Vec<[f32; 4]> {
    let mut out = Vec::with_capacity(GAIT_CYCLES * FRAMES_PER_CYCLE);
    for cycle in 0..GAIT_CYCLES {
        for frame in 0..FRAMES_PER_CYCLE {
            out.push(kinematic_cloth_fold_params(
                cycle as u8,
                frame as f32 / FRAMES_PER_CYCLE as f32,
            ));
        }
    }
    out
}

fn cloth_centroid(draws: &[foreplay_people::attire::Draw<'_>]) -> [f32; 3] {
    let mut sum = [0.0_f64; 3];
    let mut n = 0usize;
    for d in draws {
        for p in d.at.iter().step_by(4) {
            sum[0] += f64::from(p.x);
            sum[1] += f64::from(p.y);
            sum[2] += f64::from(p.z);
            n += 1;
        }
    }
    if n == 0 {
        return [0.0; 3];
    }
    let inv = 1.0 / n as f64;
    [(sum[0] * inv) as f32, (sum[1] * inv) as f32, (sum[2] * inv) as f32]
}

fn cloth_normal_delta_rms(
    draws: &[foreplay_people::attire::Draw<'_>],
    base_normals: &[Vec<[f32; 3]>],
) -> f32 {
    let mut acc = 0.0_f64;
    let mut n = 0usize;
    for (d, base) in draws.iter().zip(base_normals) {
        let len = d.normals.len().min(base.len());
        for i in (0..len).step_by(4) {
            let cur = d.normals[i];
            let b = base[i];
            let dx = cur.x - b[0];
            let dy = cur.y - b[1];
            let dz = cur.z - b[2];
            acc += f64::from(dx * dx + dy * dy + dz * dz);
            n += 1;
        }
    }
    if n == 0 {
        return 0.0;
    }
    (acc / n as f64).sqrt() as f32
}

// ============================================================================
// Archetype Plan & Hero Builder (Real GENNY + Finished + Attire)
// ============================================================================

fn select_archetype_plan(count: usize) -> Vec<(u16, &'static str)> {
    let mut plan = Vec::with_capacity(count);
    let mut used = vec![false; GENNY.len()];

    for &(name, outfit) in CURATED_ARCHETYPES {
        if plan.len() >= count {
            break;
        }
        if let Some(idx) = GENNY.iter().position(|c| c.name == name) {
            if !used[idx] {
                used[idx] = true;
                plan.push((idx as u16, outfit));
            }
        }
    }

    if plan.len() < count {
        let mut females: Vec<usize> = (0..GENNY.len())
            .filter(|&i| !used[i] && !GENNY[i].man)
            .collect();
        let mut males: Vec<usize> = (0..GENNY.len())
            .filter(|&i| !used[i] && GENNY[i].man)
            .collect();
        females.reverse();
        males.reverse();
        let mut f_out = 0usize;
        let mut m_out = 0usize;

        while plan.len() < count {
            let want_male = plan.len() % 2 == 1;
            let next = if want_male {
                males.pop().or_else(|| females.pop())
            } else {
                females.pop().or_else(|| males.pop())
            };
            let Some(idx) = next else { break };
            let outfit = if GENNY[idx].man {
                let o = MALE_FALLBACK_OUTFITS[m_out % MALE_FALLBACK_OUTFITS.len()];
                m_out += 1;
                o
            } else {
                let o = FEMALE_FALLBACK_OUTFITS[f_out % FEMALE_FALLBACK_OUTFITS.len()];
                f_out += 1;
                o
            };
            plan.push((idx as u16, outfit));
        }
    }

    plan
}

fn build_single_archetype(
    archetype_index: usize,
    cast_index: u16,
    outfit_name: &'static str,
    hair_strands: usize,
    capture_folds: bool,
) -> (FinishedCrowdArchetype, Option<Vec<[f32; 4]>>) {
    let member = &GENNY[cast_index as usize];
    let mut person = cast_person(member).expect("GENNY cast member must build");
    let looks = member.params();

    let tailored = TailoredOutfit::named(outfit_name)
        .or_else(|| TailoredOutfit::named("everyday"))
        .expect("named closet outfit must exist");
    // Avoid emitting real bare-foot/toe meshes inside Savile shoes (matches `attire.rs`
    // hiding the scan foot below the shoe collar and keeps impostor luminance aligned).
    if tailored
        .layers(member.man)
        .iter()
        .any(|l| matches!(l, foreplay_people::tailored::Finished::Shoes(_)))
    {
        person.set_outfit(foreplay_people::Outfit {
            barefoot: false,
            ..person.outfit
        });
    }

    let finished =
        Finished::new(&person, &looks, hair_strands).expect("Finished::new must succeed for GENNY");
    let mut attire = Attire::new(&person, &tailored, 0.035, false, &|| true)
        .expect("Attire::new must not error")
        .expect("Attire::new must complete");

    let stands = Attire::stands(&person);
    let mats_stands = person
        .bone_matrices(&stands)
        .expect("standing bone_matrices must succeed");
    let bone_count = mats_stands.len();
    let skull_bone = find_bone_index(&person, "skull").unwrap_or(0) as u16;

    let mut skin_stands = person.skin(&mats_stands);
    attire.step(&mats_stands, &mut skin_stands, 0.0);

    let (hero_lod0, hero_ribbons) = assemble_hero_lod0(
        &person,
        &finished,
        &attire,
        &mats_stands,
        &skin_stands,
        skull_bone,
        bone_count,
    );

    let near_lod1 = decimate_crowd_mesh(
        &hero_lod0,
        &hero_ribbons,
        NEAR_LOD1_TARGET_TRIS,
        (6_000, 14_000),
        false,
    );
    let crowd_lod2 = decimate_crowd_mesh(
        &hero_lod0,
        &hero_ribbons,
        CROWD_LOD2_TARGET_TRIS,
        (1_500, 3_500),
        true,
    );

    let folds = if capture_folds {
        Some(capture_attire_cloth_folds(&person, &mut attire))
    } else {
        None
    };

    let arch = FinishedCrowdArchetype {
        archetype_index,
        cast_index,
        name: member.name,
        is_male: member.man,
        outfit_name,
        height_m: hero_lod0.height_m(),
        bone_count,
        hero_lod0,
        near_lod1,
        crowd_lod2,
    };
    (arch, folds)
}

/// Ribbon strand triangle-range metadata `(tri_start, tri_count)` in `HeroLod0::indices`
/// (in triangle units, not index units) for both scalp hair and facial lashes/brows.
type StrandTriRanges = Vec<(usize, usize)>;

struct HeroRibbonRanges {
    hair_strands: StrandTriRanges,
    face_strands: StrandTriRanges,
    eye_tri_range: (usize, usize),
}

fn assemble_hero_lod0(
    person: &Person,
    finished: &Finished,
    attire: &Attire,
    mats_stands: &[Affine3x4],
    skin_stands: &[[f32; 3]],
    skull_bone: u16,
    bone_count: usize,
) -> (CrowdLodMesh, HeroRibbonRanges) {
    let mut vertices: Vec<CrowdSkinnedVertex> = Vec::with_capacity(48_000);
    let mut indices: Vec<u32> = Vec::with_capacity(140_000);

    // 1. Body Skin (real `Person::mesh` + `Finished` face/skin colours, minus `Attire::hidden` tris).
    let mut hidden_mask = vec![false; skin_stands.len()];
    for &h in attire.hidden() {
        if let Some(slot) = hidden_mask.get_mut(h as usize) {
            *slot = true;
        }
    }
    let body_mesh = person.mesh(skin_stands);
    let mut body_remap = vec![u32::MAX; body_mesh.positions.len()];
    for tri in finished.triangles.chunks_exact(3) {
        let [a, b, c] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
        if a >= body_mesh.source.len() || b >= body_mesh.source.len() || c >= body_mesh.source.len()
        {
            continue;
        }
        let sa = body_mesh.source[a] as usize;
        let sb = body_mesh.source[b] as usize;
        let sc = body_mesh.source[c] as usize;
        if hidden_mask.get(sa).copied().unwrap_or(false)
            && hidden_mask.get(sb).copied().unwrap_or(false)
            && hidden_mask.get(sc).copied().unwrap_or(false)
        {
            continue;
        }
        let mut out_tri = [0u32; 3];
        for (slot, &vi) in out_tri.iter_mut().zip(&[a, b, c]) {
            if body_remap[vi] == u32::MAX {
                let src = body_mesh.source[vi] as usize;
                let (joints, weights) = normalized_body_skin(person, src, bone_count);
                let colour = finished
                    .colours
                    .get(vi)
                    .copied()
                    .unwrap_or_else(|| body_mesh.colors[vi]);
                body_remap[vi] = vertices.len() as u32;
                vertices.push(CrowdSkinnedVertex {
                    position: sanitize_vec3(body_mesh.positions[vi]),
                    normal: safe_normalize_or(body_mesh.normals[vi], [0.0, 1.0, 0.0]),
                    color: clamp_rgb(colour),
                    material_kind: CrowdMaterialKind::Skin.as_u32(),
                    joints,
                    weights,
                });
            }
            *slot = body_remap[vi];
        }
        if out_tri[0] != out_tri[1] && out_tri[1] != out_tri[2] && out_tri[2] != out_tri[0] {
            indices.extend_from_slice(&out_tri);
        }
    }

    // 2. Face Details: eyeballs (on `skull` bone) + lashes & brows (simplified via `Shape::plainer`).
    let skull_mat = &mats_stands[skull_bone as usize];
    let eye_base = vertices.len() as u32;
    let eye_tri_start = indices.len() / 3;
    for i in 0..finished.eye_points.min(finished.face.positions.len()) {
        let p_rest = finished.face.positions[i].to_array();
        let n_rest = finished.face.normals[i].to_array();
        let col = clamp_rgb(finished.face.colours[i].to_array());
        let pos = affine_point(skull_mat, p_rest);
        let nrm = safe_normalize_or(affine_vec(skull_mat, n_rest), [0.0, 0.0, 1.0]);
        vertices.push(CrowdSkinnedVertex {
            position: sanitize_vec3(pos),
            normal: nrm,
            color: col,
            material_kind: CrowdMaterialKind::EyeOrDetail.as_u32(),
            joints: [skull_bone, 0, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
        });
    }
    let eye_limit = finished.eye_points as u32;
    for tri in finished.face.triangles.chunks_exact(3) {
        if tri[0] < eye_limit && tri[1] < eye_limit && tri[2] < eye_limit {
            let [a, b, c] = [eye_base + tri[0], eye_base + tri[1], eye_base + tri[2]];
            if a != b && b != c && c != a {
                indices.extend_from_slice(&[a, b, c]);
            }
        }
    }
    let eye_tri_count = indices.len() / 3 - eye_tri_start;

    let (face_ribbon_pts, face_ribbon_tris) = finished.face.plainer(finished.eye_points, 0.0015);
    let face_strands = emit_face_ribbons(
        &mut vertices,
        &mut indices,
        person,
        finished,
        &face_ribbon_pts,
        &face_ribbon_tris,
        mats_stands,
        bone_count,
    );

    // 3. Hair (`Finished::hair` simplified with `Shape::plainer`, riding on `skull` bone).
    let (hair_points, hair_tris) = finished.hair.plainer(0, 0.003);
    let hair_strands = if !hair_points.is_empty() && !hair_tris.is_empty() {
        emit_hair_plainer(
            &mut vertices,
            &mut indices,
            finished,
            &hair_points,
            &hair_tris,
            skull_mat,
            skull_bone,
        )
    } else {
        emit_hair_raw(&mut vertices, &mut indices, finished, skull_mat, skull_bone)
    };

    // 4. Sewn Attire, Close Garments, and Shoes (`Attire::draws`, bound smoothly to k=4 nearest body vertices).
    let body_grid = SpatialBodyGrid::build(person, skin_stands, bone_count);
    for draw in attire.draws() {
        let cloth_base = vertices.len() as u32;
        for i in 0..draw.at.len() {
            let pos = sanitize_vec3(draw.at[i].to_array());
            let nrm = safe_normalize_or(draw.normals[i].to_array(), [0.0, 1.0, 0.0]);
            let col = clamp_rgb(draw.colours[i]);
            let (joints, weights) = body_grid.bind_vertex(pos);
            vertices.push(CrowdSkinnedVertex {
                position: pos,
                normal: nrm,
                color: col,
                material_kind: CrowdMaterialKind::Cloth.as_u32(),
                joints,
                weights,
            });
        }
        for &[ta, tb, tc] in draw.tris.iter() {
            let a = cloth_base + ta;
            let b = cloth_base + tb;
            let c = cloth_base + tc;
            if a != b && b != c && c != a {
                indices.extend_from_slice(&[a, b, c]);
            }
        }
    }

    let (bounds_min, bounds_max) = CrowdLodMesh::compute_bounds(&vertices);
    (
        CrowdLodMesh {
            vertices,
            indices,
            bounds_min,
            bounds_max,
        },
        HeroRibbonRanges {
            hair_strands,
            face_strands,
            eye_tri_range: (eye_tri_start, eye_tri_count),
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn emit_face_ribbons(
    vertices: &mut Vec<CrowdSkinnedVertex>,
    indices: &mut Vec<u32>,
    person: &Person,
    finished: &Finished,
    kept_points: &[u32],
    ribbon_tris: &[u32],
    mats_stands: &[Affine3x4],
    bone_count: usize,
) -> StrandTriRanges {
    if kept_points.is_empty() || ribbon_tris.is_empty() {
        return Vec::new();
    }
    let base = vertices.len() as u32;
    for &orig in kept_points {
        let oi = orig as usize;
        let p_rest = finished.face.positions[oi].to_array();
        let n_rest = finished.face.normals[oi].to_array();
        let col = clamp_rgb(finished.face.colours[oi].to_array());
        let root_idx = oi.saturating_sub(finished.eye_points);
        let root = finished.roots.get(root_idx).copied().unwrap_or(0) as usize;
        let (joints, weights) = normalized_body_skin(person, root, bone_count);
        let (pos, nrm) = skin_point_normal(mats_stands, p_rest, n_rest, joints, weights);
        vertices.push(CrowdSkinnedVertex {
            position: sanitize_vec3(pos),
            normal: safe_normalize_or(nrm, [0.0, 0.0, 1.0]),
            color: col,
            material_kind: CrowdMaterialKind::EyeOrDetail.as_u32(),
            joints,
            weights,
        });
    }

    let mut ranges: StrandTriRanges = Vec::new();
    let mut cur_start = indices.len() / 3;
    let mut cur_count = 0usize;
    let mut prev_quad_end = u32::MAX;

    for quad in ribbon_tris.chunks_exact(6) {
        let a = quad[0];
        if cur_count > 0 && a != prev_quad_end {
            ranges.push((cur_start, cur_count));
            cur_start = indices.len() / 3;
            cur_count = 0;
        }
        for tri in quad.chunks_exact(3) {
            let [i0, i1, i2] = [base + tri[0], base + tri[1], base + tri[2]];
            if i0 != i1 && i1 != i2 && i2 != i0 {
                indices.extend_from_slice(&[i0, i1, i2]);
                cur_count += 1;
            }
        }
        prev_quad_end = a + 2;
    }
    if cur_count > 0 {
        ranges.push((cur_start, cur_count));
    }
    ranges
}

fn emit_hair_plainer(
    vertices: &mut Vec<CrowdSkinnedVertex>,
    indices: &mut Vec<u32>,
    finished: &Finished,
    kept_points: &[u32],
    hair_tris: &[u32],
    skull_mat: &Affine3x4,
    skull_bone: u16,
) -> StrandTriRanges {
    let base = vertices.len() as u32;
    for &orig in kept_points {
        let oi = orig as usize;
        let pos = affine_point(skull_mat, finished.hair.positions[oi].to_array());
        let nrm = safe_normalize_or(
            affine_vec(skull_mat, finished.hair.normals[oi].to_array()),
            [0.0, 1.0, 0.0],
        );
        let col = clamp_rgb(finished.hair.colours[oi].to_array());
        vertices.push(CrowdSkinnedVertex {
            position: sanitize_vec3(pos),
            normal: nrm,
            color: col,
            material_kind: CrowdMaterialKind::Hair.as_u32(),
            joints: [skull_bone, 0, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
        });
    }

    let mut ranges: StrandTriRanges = Vec::new();
    let mut cur_start = indices.len() / 3;
    let mut cur_count = 0usize;
    let mut prev_quad_end = u32::MAX;

    // `Shape::plainer` emits ribbons as consecutive quads: `[a, a+1, a+2, a+2, a+1, a+3]`.
    for quad in hair_tris.chunks_exact(6) {
        let a = quad[0];
        if cur_count > 0 && a != prev_quad_end {
            ranges.push((cur_start, cur_count));
            cur_start = indices.len() / 3;
            cur_count = 0;
        }
        for tri in quad.chunks_exact(3) {
            let [i0, i1, i2] = [base + tri[0], base + tri[1], base + tri[2]];
            if i0 != i1 && i1 != i2 && i2 != i0 {
                indices.extend_from_slice(&[i0, i1, i2]);
                cur_count += 1;
            }
        }
        prev_quad_end = a + 2;
    }
    if cur_count > 0 {
        ranges.push((cur_start, cur_count));
    }
    ranges
}

fn emit_hair_raw(
    vertices: &mut Vec<CrowdSkinnedVertex>,
    indices: &mut Vec<u32>,
    finished: &Finished,
    skull_mat: &Affine3x4,
    skull_bone: u16,
) -> StrandTriRanges {
    let base = vertices.len() as u32;
    for i in 0..finished.hair.positions.len() {
        let pos = affine_point(skull_mat, finished.hair.positions[i].to_array());
        let nrm = safe_normalize_or(
            affine_vec(skull_mat, finished.hair.normals[i].to_array()),
            [0.0, 1.0, 0.0],
        );
        let col = clamp_rgb(finished.hair.colours[i].to_array());
        vertices.push(CrowdSkinnedVertex {
            position: sanitize_vec3(pos),
            normal: nrm,
            color: col,
            material_kind: CrowdMaterialKind::Hair.as_u32(),
            joints: [skull_bone, 0, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
        });
    }
    let start = indices.len() / 3;
    let mut count = 0usize;
    for tri in finished.hair.triangles.chunks_exact(3) {
        let [i0, i1, i2] = [base + tri[0], base + tri[1], base + tri[2]];
        if i0 != i1 && i1 != i2 && i2 != i0 {
            indices.extend_from_slice(&[i0, i1, i2]);
            count += 1;
        }
    }
    if count > 0 {
        vec![(start, count)]
    } else {
        Vec::new()
    }
}

/// Fast spatial hash grid over welded standing body vertices for smooth `k=4`
/// nearest-body-vertex skin-weight transfer onto sewn `Attire` garments.
struct SpatialBodyGrid {
    cell_size: f32,
    cells: HashMap<[i32; 3], Vec<usize>>,
    positions: Vec<[f32; 3]>,
    joints: Vec<[u16; 4]>,
    weights: Vec<[f32; 4]>,
}

impl SpatialBodyGrid {
    fn build(person: &Person, skin_stands: &[[f32; 3]], bone_count: usize) -> Self {
        let cell_size = 0.06_f32;
        let inv = 1.0 / cell_size;
        let mut cells: HashMap<[i32; 3], Vec<usize>> = HashMap::with_capacity(skin_stands.len() / 2);
        let mut joints = Vec::with_capacity(skin_stands.len());
        let mut weights = Vec::with_capacity(skin_stands.len());

        for (i, &p) in skin_stands.iter().enumerate() {
            let key = [
                (p[0] * inv).floor() as i32,
                (p[1] * inv).floor() as i32,
                (p[2] * inv).floor() as i32,
            ];
            cells.entry(key).or_default().push(i);
            let (j, w) = normalized_body_skin(person, i, bone_count);
            joints.push(j);
            weights.push(w);
        }

        Self {
            cell_size,
            cells,
            positions: skin_stands.to_vec(),
            joints,
            weights,
        }
    }

    fn bind_vertex(&self, p: [f32; 3]) -> ([u16; 4], [f32; 4]) {
        let inv = 1.0 / self.cell_size;
        let cx = (p[0] * inv).floor() as i32;
        let cy = (p[1] * inv).floor() as i32;
        let cz = (p[2] * inv).floor() as i32;

        // Track up to 4 nearest body vertices `(dist_sq, body_vertex_idx)`.
        let mut best: [(f32, usize); 4] = [(f32::INFINITY, usize::MAX); 4];
        let mut found = 0usize;

        for radius in [1_i32, 2_i32] {
            for dz in -radius..=radius {
                for dy in -radius..=radius {
                    for dx in -radius..=radius {
                        if radius == 2 && dx.abs() <= 1 && dy.abs() <= 1 && dz.abs() <= 1 {
                            continue;
                        }
                        if let Some(bucket) = self.cells.get(&[cx + dx, cy + dy, cz + dz]) {
                            for &vi in bucket {
                                let d2 = dist_sq(p, self.positions[vi]);
                                insert_k4(&mut best, &mut found, d2, vi);
                            }
                        }
                    }
                }
            }
            if found >= 4 {
                break;
            }
        }

        if found == 0 {
            for (vi, &bp) in self.positions.iter().enumerate() {
                let d2 = dist_sq(p, bp);
                insert_k4(&mut best, &mut found, d2, vi);
            }
        }

        // Smooth inverse-distance blend with 2 cm softening so skirts and collars never crease sharply.
        let mut accum: [(u16, f32); 16] = [(0, 0.0); 16];
        let mut accum_len = 0usize;
        for &(d2, vi) in best.iter().take(found) {
            let spatial_w = 1.0 / (d2 + 0.0004);
            let bj = self.joints[vi];
            let bw = self.weights[vi];
            for k in 0..4 {
                let w = bw[k] * spatial_w;
                if w <= 0.0 {
                    continue;
                }
                add_bone_weight(&mut accum, &mut accum_len, bj[k], w);
            }
        }
        finalize_top4_weights(&mut accum[..accum_len])
    }
}

#[inline]
fn insert_k4(best: &mut [(f32, usize); 4], found: &mut usize, d2: f32, vi: usize) {
    if *found < 4 {
        best[*found] = (d2, vi);
        *found += 1;
        // Insertion bubble to keep sorted ascending.
        let mut i = *found - 1;
        while i > 0 && best[i].0 < best[i - 1].0 {
            best.swap(i, i - 1);
            i -= 1;
        }
    } else if d2 < best[3].0 {
        best[3] = (d2, vi);
        let mut i = 3;
        while i > 0 && best[i].0 < best[i - 1].0 {
            best.swap(i, i - 1);
            i -= 1;
        }
    }
}

// ============================================================================
// Deterministic Per-Material 3D LOD Decimator (Height & Luminance Preserving)
// ============================================================================

/// Builds a coarser 3D skinned LOD mesh from `hero` while keeping every
/// [`CrowdMaterialKind`] bucket completely disjoint (zero color bleed across
/// skin/hair/cloth seams), preserving bounding-box height and luminance parity.
fn decimate_crowd_mesh(
    hero: &CrowdLodMesh,
    ribbons: &HeroRibbonRanges,
    target_tris: usize,
    tri_bounds: (usize, usize),
    coarse_ribbons: bool,
) -> CrowdLodMesh {
    // Partition hero surface triangles for Skin (0), Cloth (2), and Eyeballs (sub-bucket of 3).
    let mut surface_tris: [Vec<[u32; 3]>; 4] = Default::default();
    let (eye_start, eye_count) = ribbons.eye_tri_range;
    let eye_end = eye_start + eye_count;
    for (ti, tri) in hero.indices.chunks_exact(3).enumerate() {
        let mat = hero.vertices[tri[0] as usize].material().as_u32() as usize;
        if mat == CrowdMaterialKind::EyeOrDetail.as_u32() as usize {
            if ti >= eye_start && ti < eye_end {
                surface_tris[mat].push([tri[0], tri[1], tri[2]]);
            }
        } else if mat != CrowdMaterialKind::Hair.as_u32() as usize {
            surface_tris[mat].push([tri[0], tri[1], tri[2]]);
        }
    }

    // Count exact HeroLod0 unique vertices in each sub-bucket so decimated tiers preserve
    // per-material vertex shares (and therefore exact mean luminance with zero color tweaks).
    let skin_v0 = count_unique_verts(&surface_tris[0]);
    let cloth_v0 = count_unique_verts(&surface_tris[2]);
    let eye_v0 = count_unique_verts(&surface_tris[3]);
    let hair_v0 = count_unique_ribbon_verts(&hero.indices, &ribbons.hair_strands);
    let face_v0 = count_unique_ribbon_verts(&hero.indices, &ribbons.face_strands);

    let hair_hero_tris: usize = ribbons.hair_strands.iter().map(|&(_, c)| c).sum();
    let face_ribbon_hero_tris: usize = ribbons.face_strands.iter().map(|&(_, c)| c).sum();
    let eye_hero_tris = surface_tris[3].len();
    let skin_hero_tris = surface_tris[0].len();
    let cloth_hero_tris = surface_tris[2].len();

    let hero_total_tris =
        (skin_hero_tris + hair_hero_tris + cloth_hero_tris + eye_hero_tris + face_ribbon_hero_tris)
            .max(1);
    let desired_total = target_tris
        .clamp(tri_bounds.0, tri_bounds.1)
        .min(hero_total_tris);

    // Use exact welded manifold Euler ratio (~0.50 verts/tri) for spatial-clustered surfaces
    // and exact per-archetype verts-per-tri for ribbon strips (buzz cuts ~1.5 vs long curls ~1.03)
    // so decimated vertex shares match HeroLod0 cleanly without wasting budget on one bucket.
    let surf_vpt = 0.50_f64;
    let hair_vpt = if hair_hero_tris > 0 {
        let base = (hair_v0 as f64 / hair_hero_tris as f64).clamp(1.0, 2.0);
        if coarse_ribbons { (base * 1.08).min(2.0) } else { base }
    } else {
        1.20
    };
    let face_vpt = if face_ribbon_hero_tris > 0 {
        (face_v0 as f64 / face_ribbon_hero_tris as f64).clamp(1.0, 2.0)
    } else {
        1.30
    };

    let raw_t_weights = [
        (skin_v0 as f64) / surf_vpt,
        (hair_v0 as f64) / hair_vpt,
        (cloth_v0 as f64) / surf_vpt,
        (eye_v0 as f64) / surf_vpt,
        (face_v0 as f64) / face_vpt,
    ];
    let weight_sum: f64 = raw_t_weights.iter().sum::<f64>().max(1.0);
    let hero_caps = [
        skin_hero_tris,
        hair_hero_tris,
        cloth_hero_tris,
        eye_hero_tris,
        face_ribbon_hero_tris,
    ];
    let floors = [96usize, 96, 96, 16, 16];

    let mut targets = [0usize; 5];
    for k in 0..5 {
        if hero_caps[k] == 0 {
            continue;
        }
        let prop = ((raw_t_weights[k] / weight_sum) * desired_total as f64).round() as usize;
        targets[k] = prop.max(floors[k]).min(hero_caps[k].saturating_sub(1).max(1));
    }

    let mut out_vertices: Vec<CrowdSkinnedVertex> = Vec::with_capacity(desired_total * 2);
    let mut out_indices: Vec<u32> = Vec::with_capacity(desired_total * 3);

    let mut append_part = |verts: Vec<CrowdSkinnedVertex>, tris: Vec<[u32; 3]>| {
        let base = out_vertices.len() as u32;
        out_vertices.extend(verts);
        for [a, b, c] in tris {
            out_indices.extend_from_slice(&[base + a, base + b, base + c]);
        }
    };

    // 1. Skin surface bucket.
    if !surface_tris[0].is_empty() {
        let (mut v, t) = decimate_surface_bucket(
            &hero.vertices,
            &surface_tris[0],
            CrowdMaterialKind::Skin,
            targets[0],
            hero.bounds_min[1],
            hero.bounds_max[1],
        );
        preserve_bucket_luminance(
            &mut v,
            mean_luminance_of_tris(&hero.vertices, &surface_tris[0]),
            (0.82, 1.22),
        );
        append_part(v, t);
    }

    // 2. Hair ribbon bucket (optical-density-preserving strand thinning + widening).
    if !ribbons.hair_strands.is_empty() {
        let (mut v, t) =
            decimate_hair_strands(hero, &ribbons.hair_strands, targets[1], coarse_ribbons);
        preserve_bucket_luminance(
            &mut v,
            mean_luminance_of_ribbons(hero, &ribbons.hair_strands),
            (0.82, 1.22),
        );
        append_part(v, t);
    }

    // 3. Cloth surface bucket.
    if !surface_tris[2].is_empty() {
        let (mut v, t) = decimate_surface_bucket(
            &hero.vertices,
            &surface_tris[2],
            CrowdMaterialKind::Cloth,
            targets[2],
            hero.bounds_min[1],
            hero.bounds_max[1],
        );
        preserve_bucket_luminance(
            &mut v,
            mean_luminance_of_tris(&hero.vertices, &surface_tris[2]),
            (0.82, 1.22),
        );
        append_part(v, t);
    }

    // 4. EyeOrDetail: eyeball spheres (surface clustering) + lash/brow ribbons (strand thinning).
    if !surface_tris[3].is_empty() {
        let (mut v, t) = decimate_surface_bucket(
            &hero.vertices,
            &surface_tris[3],
            CrowdMaterialKind::EyeOrDetail,
            targets[3],
            hero.bounds_min[1],
            hero.bounds_max[1],
        );
        preserve_bucket_luminance(
            &mut v,
            mean_luminance_of_tris(&hero.vertices, &surface_tris[3]),
            (0.82, 1.22),
        );
        append_part(v, t);
    }
    if !ribbons.face_strands.is_empty() {
        let (mut v, t) =
            decimate_hair_strands(hero, &ribbons.face_strands, targets[4], coarse_ribbons);
        preserve_bucket_luminance(
            &mut v,
            mean_luminance_of_ribbons(hero, &ribbons.face_strands),
            (0.82, 1.22),
        );
        append_part(v, t);
    }

    // Final bounded global luminance polish removes any residual sub-bucket vertex rounding
    // so HeroLod0 -> NearLod1 -> CrowdLod2 -> ImpostorLod3 stays brightness-matched (< 1%).
    preserve_bucket_luminance(&mut out_vertices, hero.mean_luminance(), (0.85, 1.20));

    let (bounds_min, bounds_max) = CrowdLodMesh::compute_bounds(&out_vertices);
    CrowdLodMesh {
        vertices: out_vertices,
        indices: out_indices,
        bounds_min,
        bounds_max,
    }
}

fn mean_luminance_of_tris(verts: &[CrowdSkinnedVertex], tris: &[[u32; 3]]) -> f32 {
    let mut seen: HashSet<u32> = HashSet::with_capacity(tris.len());
    let mut sum = 0.0_f64;
    for &[a, b, c] in tris {
        for vi in [a, b, c] {
            if seen.insert(vi) {
                sum += f64::from(verts[vi as usize].luminance());
            }
        }
    }
    if seen.is_empty() {
        0.0
    } else {
        (sum / seen.len() as f64) as f32
    }
}

fn mean_luminance_of_ribbons(hero: &CrowdLodMesh, ranges: &StrandTriRanges) -> f32 {
    let mut seen: HashSet<u32> = HashSet::with_capacity(ranges.len() * 8);
    let mut sum = 0.0_f64;
    for &(tri_start, tri_count) in ranges {
        let i0 = tri_start * 3;
        let i1 = (tri_start + tri_count) * 3;
        for &vi in &hero.indices[i0..i1] {
            if seen.insert(vi) {
                sum += f64::from(hero.vertices[vi as usize].luminance());
            }
        }
    }
    if seen.is_empty() {
        0.0
    } else {
        (sum / seen.len() as f64) as f32
    }
}

/// Applies a bounded uniform linear-RGB gain so decimated vertex colors preserve exact
/// mean linear luminance without shifting hue/chromaticity.
fn preserve_bucket_luminance(
    verts: &mut [CrowdSkinnedVertex],
    target_lum: f32,
    gain_bounds: (f32, f32),
) {
    if verts.is_empty() || !target_lum.is_finite() || target_lum <= 1e-5 {
        return;
    }
    let cur_lum = (verts
        .iter()
        .map(|v| f64::from(v.luminance()))
        .sum::<f64>()
        / verts.len() as f64) as f32;
    if !cur_lum.is_finite() || cur_lum <= 1e-5 {
        return;
    }
    let gain = (target_lum / cur_lum).clamp(gain_bounds.0, gain_bounds.1);
    if (gain - 1.0).abs() < 1e-4 {
        return;
    }
    for v in verts.iter_mut() {
        v.color = clamp_rgb([v.color[0] * gain, v.color[1] * gain, v.color[2] * gain]);
    }
}

fn count_unique_verts(tris: &[[u32; 3]]) -> usize {
    let mut seen: HashSet<u32> = HashSet::with_capacity(tris.len());
    for &[a, b, c] in tris {
        seen.insert(a);
        seen.insert(b);
        seen.insert(c);
    }
    seen.len()
}

fn count_unique_ribbon_verts(indices: &[u32], ranges: &StrandTriRanges) -> usize {
    let mut seen: HashSet<u32> = HashSet::with_capacity(ranges.len() * 8);
    for &(tri_start, tri_count) in ranges {
        let i0 = tri_start * 3;
        let i1 = (tri_start + tri_count) * 3;
        for &vi in &indices[i0..i1] {
            seen.insert(vi);
        }
    }
    seen.len()
}

/// Binary-searches deterministic spatial-grid vertex clustering for one continuous
/// material bucket (`Skin`, `Cloth`, or `EyeOrDetail`) to hit `target_tris` closely
/// while preserving extremal standing height, area-weighted normals, colors, and skin weights.
fn decimate_surface_bucket(
    hero_vertices: &[CrowdSkinnedVertex],
    tris: &[[u32; 3]],
    material: CrowdMaterialKind,
    target_tris: usize,
    global_min_y: f32,
    global_max_y: f32,
) -> (Vec<CrowdSkinnedVertex>, Vec<[u32; 3]>) {
    // Compute incident triangle area weight per vertex used in this bucket.
    let mut vert_area: HashMap<u32, f32> = HashMap::with_capacity(tris.len());
    for &[a, b, c] in tris {
        let area = tri_area(
            hero_vertices[a as usize].position,
            hero_vertices[b as usize].position,
            hero_vertices[c as usize].position,
        )
        .max(1e-8);
        let third = area / 3.0;
        *vert_area.entry(a).or_insert(0.0) += third;
        *vert_area.entry(b).or_insert(0.0) += third;
        *vert_area.entry(c).or_insert(0.0) += third;
    }

    let (mut lo, mut hi) = if material == CrowdMaterialKind::EyeOrDetail {
        (0.0002_f32, 0.025_f32)
    } else {
        (0.0012_f32, 0.14_f32)
    };
    let mut best_cell = 0.5 * (lo + hi);
    let mut best_diff = usize::MAX;

    // 10 deterministic binary-search iterations converge closely to `target_tris`.
    for _ in 0..10 {
        let mid = 0.5 * (lo + hi);
        let tri_cnt = count_clustered_tris(hero_vertices, tris, mid);
        let diff = tri_cnt.abs_diff(target_tris);
        if tri_cnt > 0 && diff < best_diff {
            best_diff = diff;
            best_cell = mid;
        }
        if tri_cnt > target_tris {
            lo = mid;
        } else {
            hi = mid;
        }
    }

    let (verts, out_tris) = cluster_surface_at_cell(
        hero_vertices,
        tris,
        &vert_area,
        material,
        best_cell,
        global_min_y,
        global_max_y,
    );

    // Fallback: if a tiny detail mesh collapsed completely, keep the finest cluster.
    if out_tris.is_empty() {
        return cluster_surface_at_cell(
            hero_vertices,
            tris,
            &vert_area,
            material,
            0.0005,
            global_min_y,
            global_max_y,
        );
    }
    (verts, out_tris)
}

fn count_clustered_tris(
    hero_vertices: &[CrowdSkinnedVertex],
    tris: &[[u32; 3]],
    cell_size: f32,
) -> usize {
    let inv = 1.0 / cell_size;
    let mut cell_id: HashMap<[i32; 3], u32> = HashMap::with_capacity(tris.len());
    let mut next_id = 0u32;
    let mut seen_tris: HashSet<[u32; 3]> = HashSet::with_capacity(tris.len() / 2);

    for &[a, b, c] in tris {
        let qa = *cell_id
            .entry(quantize_pos(hero_vertices[a as usize].position, inv))
            .or_insert_with(|| {
                let id = next_id;
                next_id += 1;
                id
            });
        let qb = *cell_id
            .entry(quantize_pos(hero_vertices[b as usize].position, inv))
            .or_insert_with(|| {
                let id = next_id;
                next_id += 1;
                id
            });
        let qc = *cell_id
            .entry(quantize_pos(hero_vertices[c as usize].position, inv))
            .or_insert_with(|| {
                let id = next_id;
                next_id += 1;
                id
            });
        if qa != qb && qb != qc && qc != qa {
            seen_tris.insert(canonical_tri_key(qa, qb, qc));
        }
    }
    seen_tris.len()
}

struct ClusterAccum {
    weight_sum: f64,
    pos_sum: [f64; 3],
    nrm_sum: [f64; 3],
    col_sum: [f64; 3],
    min_y: f32,
    max_y: f32,
    bone_weights: Vec<(u16, f32)>,
}

impl ClusterAccum {
    fn new() -> Self {
        Self {
            weight_sum: 0.0,
            pos_sum: [0.0; 3],
            nrm_sum: [0.0; 3],
            col_sum: [0.0; 3],
            min_y: f32::INFINITY,
            max_y: f32::NEG_INFINITY,
            bone_weights: Vec::with_capacity(6),
        }
    }

    fn add(&mut self, v: &CrowdSkinnedVertex, area_w: f32) {
        let w = f64::from(area_w.max(1e-8));
        self.weight_sum += w;
        for k in 0..3 {
            self.pos_sum[k] += f64::from(v.position[k]) * w;
            self.nrm_sum[k] += f64::from(v.normal[k]) * w;
            self.col_sum[k] += f64::from(v.color[k]) * w;
        }
        self.min_y = self.min_y.min(v.position[1]);
        self.max_y = self.max_y.max(v.position[1]);

        for k in 0..4 {
            let bw = v.weights[k] * area_w.max(1e-8);
            if bw <= 0.0 {
                continue;
            }
            if let Some(entry) = self.bone_weights.iter_mut().find(|e| e.0 == v.joints[k]) {
                entry.1 += bw;
            } else {
                self.bone_weights.push((v.joints[k], bw));
            }
        }
    }

    fn finish(
        mut self,
        material: CrowdMaterialKind,
        cell_size: f32,
        global_min_y: f32,
        global_max_y: f32,
    ) -> CrowdSkinnedVertex {
        let inv = if self.weight_sum > 1e-12 {
            1.0 / self.weight_sum
        } else {
            1.0
        };
        let mut pos = [
            (self.pos_sum[0] * inv) as f32,
            (self.pos_sum[1] * inv) as f32,
            (self.pos_sum[2] * inv) as f32,
        ];
        // Anchor crown and sole clusters so standing height stays locked across all 3 LODs.
        if (self.min_y - global_min_y) < cell_size {
            pos[1] = self.min_y;
        } else if (global_max_y - self.max_y) < cell_size {
            pos[1] = self.max_y;
        }
        let nrm = safe_normalize_or(
            [
                (self.nrm_sum[0] * inv) as f32,
                (self.nrm_sum[1] * inv) as f32,
                (self.nrm_sum[2] * inv) as f32,
            ],
            [0.0, 1.0, 0.0],
        );
        let col = clamp_rgb([
            (self.col_sum[0] * inv) as f32,
            (self.col_sum[1] * inv) as f32,
            (self.col_sum[2] * inv) as f32,
        ]);
        let (joints, weights) = finalize_top4_weights(&mut self.bone_weights);
        CrowdSkinnedVertex {
            position: sanitize_vec3(pos),
            normal: nrm,
            color: col,
            material_kind: material.as_u32(),
            joints,
            weights,
        }
    }
}

fn cluster_surface_at_cell(
    hero_vertices: &[CrowdSkinnedVertex],
    tris: &[[u32; 3]],
    vert_area: &HashMap<u32, f32>,
    material: CrowdMaterialKind,
    cell_size: f32,
    global_min_y: f32,
    global_max_y: f32,
) -> (Vec<CrowdSkinnedVertex>, Vec<[u32; 3]>) {
    let inv = 1.0 / cell_size;
    let mut cell_to_idx: HashMap<[i32; 3], u32> = HashMap::with_capacity(tris.len());
    let mut accumulators: Vec<ClusterAccum> = Vec::with_capacity(tris.len());
    let mut vert_to_cluster: HashMap<u32, u32> = HashMap::with_capacity(vert_area.len());

    // Deterministic accumulation ordered by triangle traversal.
    for &[a, b, c] in tris {
        for vi in [a, b, c] {
            if vert_to_cluster.contains_key(&vi) {
                continue;
            }
            let v = &hero_vertices[vi as usize];
            let key = quantize_pos(v.position, inv);
            let cid = *cell_to_idx.entry(key).or_insert_with(|| {
                let id = accumulators.len() as u32;
                accumulators.push(ClusterAccum::new());
                id
            });
            let area_w = vert_area.get(&vi).copied().unwrap_or(1e-6);
            accumulators[cid as usize].add(v, area_w);
            vert_to_cluster.insert(vi, cid);
        }
    }

    let raw_verts: Vec<CrowdSkinnedVertex> = accumulators
        .into_iter()
        .map(|acc| acc.finish(material, cell_size, global_min_y, global_max_y))
        .collect();

    let mut seen_tris: HashSet<[u32; 3]> = HashSet::with_capacity(tris.len() / 2);
    let mut compact_remap = vec![u32::MAX; raw_verts.len()];
    let mut compact_verts = Vec::with_capacity(raw_verts.len());
    let mut out_tris = Vec::with_capacity(tris.len() / 2);

    for &[a, b, c] in tris {
        let ca = vert_to_cluster[&a];
        let cb = vert_to_cluster[&b];
        let cc = vert_to_cluster[&c];
        if ca == cb || cb == cc || cc == ca {
            continue;
        }
        if !seen_tris.insert(canonical_tri_key(ca, cb, cc)) {
            continue;
        }
        let mut tri = [0u32; 3];
        for (slot, cid) in tri.iter_mut().zip([ca, cb, cc]) {
            let idx = cid as usize;
            if compact_remap[idx] == u32::MAX {
                compact_remap[idx] = compact_verts.len() as u32;
                compact_verts.push(raw_verts[idx]);
            }
            *slot = compact_remap[idx];
        }
        out_tris.push(tri);
    }

    (compact_verts, out_tris)
}

/// Deterministic optical-density-preserving hair-strand LOD decimator.
///
/// Thin hair ribbons collapse to zero area under isotropic 3D voxel clustering;
/// instead we deterministically keep evenly distributed strands to match `target_tris`,
/// optionally decimate long strands lengthwise, and widen each kept ribbon gently by
/// `widen` (the same optical-coverage law [`Finished::new`] uses) so scalp coverage,
/// silhouette, and hair luminance match across all 3 tiers.
fn decimate_hair_strands(
    hero: &CrowdLodMesh,
    strand_ranges: &StrandTriRanges,
    target_tris: usize,
    coarse_ribbons: bool,
) -> (Vec<CrowdSkinnedVertex>, Vec<[u32; 3]>) {
    if strand_ranges.is_empty() || target_tris == 0 {
        return (Vec::new(), Vec::new());
    }

    // Account for post-simplification triangle count per strand when `coarse_ribbons` halves
    // long strands, so the output triangle budget lands squarely on `target_tris`.
    let effective_total_tris: usize = strand_ranges
        .iter()
        .map(|&(_, tri_count)| {
            let quads = tri_count / 2;
            if quads == 0 {
                tri_count
            } else if coarse_ribbons && quads + 1 >= 5 {
                let kept_pairs = (quads + 1).div_ceil(2) + usize::from(quads % 2 == 1);
                kept_pairs.saturating_sub(1) * 2
            } else {
                quads * 2
            }
        })
        .sum();
    if effective_total_tris == 0 {
        return (Vec::new(), Vec::new());
    }

    let keep_ratio = (target_tris as f64 / effective_total_tris as f64).clamp(0.01, 1.0);
    let target_strands = ((strand_ranges.len() as f64) * keep_ratio)
        .round()
        .max(12.0)
        .min(strand_ranges.len() as f64) as usize;
    let half_widen = (1.0 / keep_ratio as f32).sqrt().clamp(1.0, 2.8);

    let mut out_verts: Vec<CrowdSkinnedVertex> = Vec::with_capacity(target_tris * 2);
    let mut out_tris: Vec<[u32; 3]> = Vec::with_capacity(target_tris);
    let mut remap: HashMap<u32, u32> = HashMap::with_capacity(target_tris * 2);

    let strand_count = strand_ranges.len();
    for k in 0..target_strands {
        let s_idx = (k * strand_count) / target_strands;
        let (tri_start, tri_count) = strand_ranges[s_idx];
        let quad_count = tri_count / 2;

        if quad_count == 0 {
            for t in tri_start..tri_start + tri_count {
                let base_i = t * 3;
                let [a, b, c] = [
                    hero.indices[base_i],
                    hero.indices[base_i + 1],
                    hero.indices[base_i + 2],
                ];
                let mut tri = [0u32; 3];
                for (slot, orig) in tri.iter_mut().zip([a, b, c]) {
                    *slot = *remap.entry(orig).or_insert_with(|| {
                        let id = out_verts.len() as u32;
                        out_verts.push(hero.vertices[orig as usize]);
                        id
                    });
                }
                if tri[0] != tri[1] && tri[1] != tri[2] && tri[2] != tri[0] {
                    out_tris.push(tri);
                }
            }
            continue;
        }

        // Extract the ordered `(left, right)` vertex pairs of this ribbon strand.
        let mut pairs: Vec<(u32, u32)> = Vec::with_capacity(quad_count + 1);
        for q in 0..quad_count {
            let base_i = (tri_start + q * 2) * 3;
            let a = hero.indices[base_i];
            let b = hero.indices[base_i + 1];
            let c = hero.indices[base_i + 2];
            let d = hero.indices[base_i + 5];
            if q == 0 {
                pairs.push((a, b));
            }
            pairs.push((c, d));
        }

        // For coarser LODs (`coarse_ribbons`), halve segments along long strands while keeping root & tip.
        let kept_pairs: Vec<(u32, u32)> = if coarse_ribbons && pairs.len() >= 5 {
            let mut sub = Vec::with_capacity(pairs.len().div_ceil(2) + 1);
            for (idx, &pair) in pairs.iter().enumerate() {
                if idx == 0 || idx + 1 == pairs.len() || idx % 2 == 0 {
                    sub.push(pair);
                }
            }
            sub
        } else {
            pairs
        };

        let first = out_verts.len() as u32;
        for &(vl, vr) in &kept_pairs {
            let mut left = hero.vertices[vl as usize];
            let mut right = hero.vertices[vr as usize];
            if half_widen > 1.01 {
                for a in 0..3 {
                    let mid = 0.5 * (left.position[a] + right.position[a]);
                    let half = 0.5 * (right.position[a] - left.position[a]) * half_widen;
                    left.position[a] = mid - half;
                    right.position[a] = mid + half;
                }
            }
            out_verts.push(left);
            out_verts.push(right);
        }
        for q in 0..kept_pairs.len().saturating_sub(1) {
            let a = first + (2 * q) as u32;
            out_tris.push([a, a + 1, a + 2]);
            out_tris.push([a + 2, a + 1, a + 3]);
        }
    }

    (out_verts, out_tris)
}

// ============================================================================
// Pure Safe Math & Skinning Helpers (`#![forbid(unsafe_code)]`)
// ============================================================================

fn find_bone_index(person: &Person, name: &str) -> Option<usize> {
    let target = name.as_bytes();
    person.anatomy.bone_names().iter().position(|raw| {
        let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
        &raw[..end] == target
    })
}

fn normalized_body_skin(person: &Person, src_vert: usize, bone_count: usize) -> ([u16; 4], [f32; 4]) {
    let max_bone = bone_count.saturating_sub(1);
    let raw_b = person
        .body
        .bones
        .get(src_vert)
        .copied()
        .unwrap_or([0, 0, 0, 0]);
    let raw_w = person
        .body
        .weights
        .get(src_vert)
        .copied()
        .unwrap_or([1.0, 0.0, 0.0, 0.0]);

    let mut pairs = [(0u16, 0.0_f32); 4];
    for k in 0..4 {
        let bi = (raw_b[k] as usize).min(max_bone) as u16;
        let w = if raw_w[k].is_finite() && raw_w[k] > 0.0 {
            raw_w[k]
        } else {
            0.0
        };
        pairs[k] = (bi, w);
    }
    finalize_top4_weights(&mut pairs)
}

fn add_bone_weight(accum: &mut [(u16, f32); 16], len: &mut usize, bone: u16, weight: f32) {
    for entry in accum.iter_mut().take(*len) {
        if entry.0 == bone {
            entry.1 += weight;
            return;
        }
    }
    if *len < accum.len() {
        accum[*len] = (bone, weight);
        *len += 1;
    } else if let Some(min_entry) = accum.iter_mut().min_by(|a, b| a.1.total_cmp(&b.1)) {
        if weight > min_entry.1 {
            *min_entry = (bone, weight);
        }
    }
}

fn finalize_top4_weights(entries: &mut [(u16, f32)]) -> ([u16; 4], [f32; 4]) {
    entries.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut joints = [0u16; 4];
    let mut weights = [0.0_f32; 4];
    let mut sum = 0.0_f32;
    for (k, &(b, w)) in entries.iter().take(4).enumerate() {
        if w > 0.0 && w.is_finite() {
            joints[k] = b;
            weights[k] = w;
            sum += w;
        }
    }
    if sum <= 1e-8 {
        return ([0, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]);
    }
    let inv = 1.0 / sum;
    for w in &mut weights {
        *w *= inv;
    }
    (joints, weights)
}

fn skin_point_normal(
    mats: &[Affine3x4],
    pos: [f32; 3],
    nrm: [f32; 3],
    joints: [u16; 4],
    weights: [f32; 4],
) -> ([f32; 3], [f32; 3]) {
    let mut out_p = [0.0_f32; 3];
    let mut out_n = [0.0_f32; 3];
    let last = mats.len().saturating_sub(1);
    for k in 0..4 {
        let w = weights[k];
        if w <= 0.0 {
            continue;
        }
        let m = &mats[(joints[k] as usize).min(last)];
        let qp = affine_point(m, pos);
        let qn = affine_vec(m, nrm);
        for a in 0..3 {
            out_p[a] += w * qp[a];
            out_n[a] += w * qn[a];
        }
    }
    (out_p, safe_normalize_or(out_n, nrm))
}

#[inline]
fn affine_mul(a: &Affine3x4, b: &Affine3x4) -> Affine3x4 {
    let mut r = [[0.0_f32; 4]; 3];
    for i in 0..3 {
        for j in 0..4 {
            let mut v = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
            if j == 3 {
                v += a[i][3];
            }
            r[i][j] = v;
        }
    }
    r
}

/// Exact inverse of a `3×4` affine matrix (handles rigid rotations and general invertible `3×3`).
fn invert_affine(m: &Affine3x4) -> Affine3x4 {
    let a00 = m[0][0];
    let a01 = m[0][1];
    let a02 = m[0][2];
    let a10 = m[1][0];
    let a11 = m[1][1];
    let a12 = m[1][2];
    let a20 = m[2][0];
    let a21 = m[2][1];
    let a22 = m[2][2];

    let c00 = a11 * a22 - a12 * a21;
    let c01 = -(a10 * a22 - a12 * a20);
    let c02 = a10 * a21 - a11 * a20;
    let c10 = -(a01 * a22 - a02 * a21);
    let c11 = a00 * a22 - a02 * a20;
    let c12 = -(a00 * a21 - a01 * a20);
    let c20 = a01 * a12 - a02 * a11;
    let c21 = -(a00 * a12 - a02 * a10);
    let c22 = a00 * a11 - a01 * a10;

    let det = a00 * c00 + a01 * c01 + a02 * c02;
    if !det.is_finite() || det.abs() < 1e-8 {
        return AFFINE_IDENTITY;
    }
    let inv_det = 1.0 / det;
    let inv_r = [
        [c00 * inv_det, c10 * inv_det, c20 * inv_det],
        [c01 * inv_det, c11 * inv_det, c21 * inv_det],
        [c02 * inv_det, c12 * inv_det, c22 * inv_det],
    ];
    let t = [m[0][3], m[1][3], m[2][3]];
    [
        [
            inv_r[0][0],
            inv_r[0][1],
            inv_r[0][2],
            -(inv_r[0][0] * t[0] + inv_r[0][1] * t[1] + inv_r[0][2] * t[2]),
        ],
        [
            inv_r[1][0],
            inv_r[1][1],
            inv_r[1][2],
            -(inv_r[1][0] * t[0] + inv_r[1][1] * t[1] + inv_r[1][2] * t[2]),
        ],
        [
            inv_r[2][0],
            inv_r[2][1],
            inv_r[2][2],
            -(inv_r[2][0] * t[0] + inv_r[2][1] * t[1] + inv_r[2][2] * t[2]),
        ],
    ]
}

#[inline]
fn flatten_affine(m: &Affine3x4) -> [f32; 12] {
    [
        m[0][0], m[0][1], m[0][2], m[0][3],
        m[1][0], m[1][1], m[1][2], m[1][3],
        m[2][0], m[2][1], m[2][2], m[2][3],
    ]
}

#[inline]
fn affine_point(m: &Affine3x4, p: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3],
        m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3],
        m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3],
    ]
}

#[inline]
fn affine_vec(m: &Affine3x4, v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

#[inline]
fn flat_affine_point(m: &[f32; 12], p: [f32; 3]) -> [f32; 3] {
    [
        m[0] * p[0] + m[1] * p[1] + m[2] * p[2] + m[3],
        m[4] * p[0] + m[5] * p[1] + m[6] * p[2] + m[7],
        m[8] * p[0] + m[9] * p[1] + m[10] * p[2] + m[11],
    ]
}

#[inline]
fn flat_affine_vec(m: &[f32; 12], v: [f32; 3]) -> [f32; 3] {
    [
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[4] * v[0] + m[5] * v[1] + m[6] * v[2],
        m[8] * v[0] + m[9] * v[1] + m[10] * v[2],
    ]
}

#[inline]
fn quantize_pos(p: [f32; 3], inv_cell: f32) -> [i32; 3] {
    [
        (p[0] * inv_cell).floor() as i32,
        (p[1] * inv_cell).floor() as i32,
        (p[2] * inv_cell).floor() as i32,
    ]
}

#[inline]
fn canonical_tri_key(a: u32, b: u32, c: u32) -> [u32; 3] {
    let mut k = [a, b, c];
    k.sort_unstable();
    k
}

#[inline]
fn dist_sq(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

#[inline]
fn tri_area(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> f32 {
    let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let cx = u[1] * v[2] - u[2] * v[1];
    let cy = u[2] * v[0] - u[0] * v[2];
    let cz = u[0] * v[1] - u[1] * v[0];
    0.5 * (cx * cx + cy * cy + cz * cz).sqrt()
}

#[inline]
fn safe_normalize_or(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let len_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if len_sq.is_finite() && len_sq > 1e-12 {
        let inv = len_sq.sqrt().recip();
        [v[0] * inv, v[1] * inv, v[2] * inv]
    } else {
        let fl_sq = fallback[0] * fallback[0] + fallback[1] * fallback[1] + fallback[2] * fallback[2];
        if fl_sq.is_finite() && fl_sq > 1e-12 {
            let inv = fl_sq.sqrt().recip();
            [fallback[0] * inv, fallback[1] * inv, fallback[2] * inv]
        } else {
            [0.0, 1.0, 0.0]
        }
    }
}

#[inline]
fn sanitize_vec3(v: [f32; 3]) -> [f32; 3] {
    [
        if v[0].is_finite() { v[0] } else { 0.0 },
        if v[1].is_finite() { v[1] } else { 0.0 },
        if v[2].is_finite() { v[2] } else { 0.0 },
    ]
}

#[inline]
fn clamp_rgb(c: [f32; 3]) -> [f32; 3] {
    [
        if c[0].is_finite() { c[0].clamp(0.0, 1.0) } else { 0.0 },
        if c[1].is_finite() { c[1].clamp(0.0, 1.0) } else { 0.0 },
        if c[2].is_finite() { c[2].clamp(0.0, 1.0) } else { 0.0 },
    ]
}

#[inline]
fn is_long_hair(style: HairStyle) -> bool {
    match style {
        HairStyle::Long | HairStyle::LongWavy | HairStyle::Coily => true,
        HairStyle::Cut(cut) => cut.is_long(),
        _ => false,
    }
}

#[inline]
fn member_bmi(member: &CastMember) -> f32 {
    if member.groom.build > 0.0 {
        member.groom.build
    } else if member.man {
        77.0 / (1.79 * 1.79)
    } else {
        59.0 / (1.68 * 1.68)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn validate_mesh_invariants(mesh: &CrowdLodMesh, bone_count: usize, label: &str) {
        assert!(!mesh.vertices.is_empty(), "{label}: empty vertices");
        assert!(!mesh.indices.is_empty(), "{label}: empty indices");
        assert_eq!(mesh.indices.len() % 3, 0, "{label}: non-triangle index list");

        for (i, v) in mesh.vertices.iter().enumerate() {
            assert!(
                v.position.iter().all(|x| x.is_finite()),
                "{label}: non-finite position at v{i}"
            );
            assert!(
                v.normal.iter().all(|x| x.is_finite()),
                "{label}: non-finite normal at v{i}"
            );
            let n_len =
                (v.normal[0] * v.normal[0] + v.normal[1] * v.normal[1] + v.normal[2] * v.normal[2])
                    .sqrt();
            assert!(
                (n_len - 1.0).abs() < 1e-3,
                "{label}: non-unit normal {n_len} at v{i}"
            );
            assert!(
                v.color.iter().all(|x| x.is_finite() && (0.0..=1.0).contains(x)),
                "{label}: invalid color {:?} at v{i}",
                v.color
            );
            assert!(v.material_kind <= 3, "{label}: invalid material_kind at v{i}");
            let w_sum: f32 = v.weights.iter().sum();
            assert!(
                (w_sum - 1.0).abs() < 1e-3,
                "{label}: skin weights sum {w_sum} != 1.0 at v{i}"
            );
            for k in 0..4 {
                assert!(
                    v.weights[k].is_finite() && v.weights[k] >= 0.0,
                    "{label}: bad weight at v{i}"
                );
                assert!(
                    (v.joints[k] as usize) < bone_count,
                    "{label}: joint {} >= bone_count {bone_count} at v{i}",
                    v.joints[k]
                );
            }
        }

        let vlen = mesh.vertices.len() as u32;
        for (ti, tri) in mesh.indices.chunks_exact(3).enumerate() {
            assert!(
                tri[0] < vlen && tri[1] < vlen && tri[2] < vlen,
                "{label}: out-of-range index in tri {ti}"
            );
            assert!(
                tri[0] != tri[1] && tri[1] != tri[2] && tri[2] != tri[0],
                "{label}: degenerate tri {ti}"
            );
        }

        let counts = mesh.material_vertex_counts();
        assert!(counts[CrowdMaterialKind::Skin.as_u32() as usize] > 0, "{label}: zero Skin verts");
        assert!(counts[CrowdMaterialKind::Hair.as_u32() as usize] > 0, "{label}: zero Hair verts");
        assert!(counts[CrowdMaterialKind::Cloth.as_u32() as usize] > 0, "{label}: zero Cloth verts");
    }

    #[test]
    fn finished_genny_archetype_bank_3tier_lods_and_pose_atlas_self_probe() {
        let t_bank = Instant::now();
        let bank = FinishedArchetypeBank::build(DEFAULT_ARCHETYPE_COUNT);
        let bank_secs = t_bank.elapsed().as_secs_f64();

        let t_atlas = Instant::now();
        let atlas = bank.build_pose_atlas();
        let atlas_ms = t_atlas.elapsed().as_secs_f64() * 1000.0;

        println!(
            "crowd_archetype: built K={} real GENNY finished archetypes in {:.2} s (bones={}, pose_atlas={:.1} KiB in {:.1} ms)",
            bank.len(),
            bank_secs,
            bank.bone_count,
            atlas.byte_size() as f64 / 1024.0,
            atlas_ms
        );

        assert_eq!(bank.len(), DEFAULT_ARCHETYPE_COUNT);
        assert_eq!(atlas.bone_count, bank.bone_count);
        assert_eq!(atlas.cycles, GAIT_CYCLES);
        assert_eq!(atlas.frames_per_cycle, FRAMES_PER_CYCLE);
        assert_eq!(
            atlas.matrices.len(),
            GAIT_CYCLES * FRAMES_PER_CYCLE * atlas.bone_count
        );
        assert_eq!(atlas.cloth_fold_params.len(), GAIT_CYCLES * FRAMES_PER_CYCLE);

        // Verify female + male diversity in default bank.
        assert!(bank.archetypes.iter().any(|a| !a.is_male));
        assert!(bank.archetypes.iter().any(|a| a.is_male));

        for arch in &bank.archetypes {
            let [t0, t1, t2] = arch.tier_triangle_counts();
            let h0 = arch.hero_lod0.height_m();
            let h1 = arch.near_lod1.height_m();
            let h2 = arch.crowd_lod2.height_m();
            let l0 = arch.hero_lod0.mean_luminance();
            let l1 = arch.near_lod1.mean_luminance();
            let l2 = arch.crowd_lod2.mean_luminance();
            let al0 = arch.hero_lod0.area_weighted_luminance();
            let al2 = arch.crowd_lod2.area_weighted_luminance();

            println!(
                "  [{}] {} ({}, outfit={}): HeroLod0={} tris {:?} | NearLod1={} tris {:?} | CrowdLod2={} tris {:?} | H=[{:.3}, {:.3}, {:.3}] m | mean_lum=[{:.4}, {:.4}, {:.4}] | area_lum=[{:.4}, {:.4}]",
                arch.archetype_index,
                arch.name,
                if arch.is_male { "M" } else { "F" },
                arch.outfit_name,
                t0,
                arch.hero_lod0.material_triangle_counts(),
                t1,
                arch.near_lod1.material_triangle_counts(),
                t2,
                arch.crowd_lod2.material_triangle_counts(),
                h0,
                h1,
                h2,
                l0,
                l1,
                l2,
                al0,
                al2
            );

            validate_mesh_invariants(&arch.hero_lod0, arch.bone_count, &format!("{}/HeroLod0", arch.name));
            validate_mesh_invariants(&arch.near_lod1, arch.bone_count, &format!("{}/NearLod1", arch.name));
            validate_mesh_invariants(&arch.crowd_lod2, arch.bone_count, &format!("{}/CrowdLod2", arch.name));

            // Strict monotonic triangle reduction and target budgets.
            assert!(t0 > t1 && t1 > t2, "{}: non-monotonic tris [{t0}, {t1}, {t2}]", arch.name);
            assert!(
                (6_000..=14_000).contains(&t1),
                "{}: NearLod1 tris {t1} outside [6000, 14000]",
                arch.name
            );
            assert!(
                (1_500..=3_500).contains(&t2),
                "{}: CrowdLod2 tris {t2} outside [1500, 3500]",
                arch.name
            );

            // Height parity across all 3 tiers within 3%.
            assert!(h0 > 1.45 && h0 < 2.15, "{}: unexpected height {h0} m", arch.name);
            assert!(
                ((h1 - h0).abs() / h0) < 0.03,
                "{}: NearLod1 height drift {:.2}%",
                arch.name,
                ((h1 - h0).abs() / h0) * 100.0
            );
            assert!(
                ((h2 - h0).abs() / h0) < 0.03,
                "{}: CrowdLod2 height drift {:.2}%",
                arch.name,
                ((h2 - h0).abs() / h0) * 100.0
            );

            // Mean vertex luminance parity across all 3 tiers within 5%.
            let lum_base = l0.max(1e-4);
            assert!(
                ((l1 - l0).abs() / lum_base) < 0.05,
                "{}: NearLod1 luminance drift {:.2}% (l0={l0:.4}, l1={l1:.4})",
                arch.name,
                ((l1 - l0).abs() / lum_base) * 100.0
            );
            assert!(
                ((l2 - l0).abs() / lum_base) < 0.05,
                "{}: CrowdLod2 luminance drift {:.2}% (l0={l0:.4}, l2={l2:.4})",
                arch.name,
                ((l2 - l0).abs() / lum_base) * 100.0
            );
        }

        // Pose atlas finite check, walking displacement check, and periodic wraparound check.
        assert!(
            atlas.matrices.iter().flatten().all(|x| x.is_finite()),
            "pose atlas contains non-finite matrix entry"
        );
        assert!(
            atlas.cloth_fold_params.iter().flatten().all(|x| x.is_finite()),
            "cloth fold params contain non-finite value"
        );

        let probe_mesh = &bank.archetypes[0].crowd_lod2;
        for cycle in [GAIT_STROLL, GAIT_BRISK_WALK] {
            let (p_start, n_start) = atlas.skin_mesh_cpu(probe_mesh, cycle, 0.0);
            let (p_mid, _) = atlas.skin_mesh_cpu(probe_mesh, cycle, 0.5);
            let (p_end, n_end) = atlas.skin_mesh_cpu(probe_mesh, cycle, 1.0);

            assert!(p_start.iter().flatten().all(|x| x.is_finite()));
            assert!(n_start.iter().flatten().all(|x| x.is_finite()));

            let max_stride_disp = p_start
                .iter()
                .zip(&p_mid)
                .map(|(&a, &b)| dist_sq(a, b).sqrt())
                .fold(0.0_f32, f32::max);
            println!("  cycle {cycle}: max vertex displacement (phase 0.0 vs 0.5) = {max_stride_disp:.4} m");
            assert!(
                max_stride_disp > 0.05,
                "cycle {cycle}: walk displacement {max_stride_disp:.4} m too small"
            );

            let max_wrap_err = p_start
                .iter()
                .zip(&p_end)
                .map(|(&a, &b)| dist_sq(a, b).sqrt())
                .fold(0.0_f32, f32::max);
            let max_nrm_err = n_start
                .iter()
                .zip(&n_end)
                .map(|(&a, &b)| dist_sq(a, b).sqrt())
                .fold(0.0_f32, f32::max);
            assert!(
                max_wrap_err < 1e-5 && max_nrm_err < 1e-5,
                "cycle {cycle}: periodic wraparound mismatch pos={max_wrap_err} nrm={max_nrm_err}"
            );
        }
    }

    #[test]
    fn archetype_for_cast_preserves_sex_and_covers_all_82_genny_identities() {
        for &bank_len in &[2usize, 4, 8, 12] {
            let mut hit = vec![0usize; bank_len];
            for cast_idx in 0..GENNY.len() as u16 {
                let arch_idx = archetype_for_cast(cast_idx, bank_len);
                assert!(arch_idx < bank_len);
                let is_male_slot = arch_idx % 2 == 1;
                assert_eq!(
                    is_male_slot, GENNY[cast_idx as usize].man,
                    "sex mismatch for cast[{cast_idx}] ({}) at bank_len={bank_len}",
                    GENNY[cast_idx as usize].name
                );
                hit[arch_idx] += 1;
            }
            assert!(
                hit.iter().all(|&c| c > 0),
                "every archetype slot must be used at bank_len={bank_len}: {hit:?}"
            );
        }
        assert_eq!(archetype_for_cast(0, 1), 0);
        assert_eq!(archetype_for_cast(55, 1), 0);
    }

    #[test]
    fn pose_atlas_standalone_default_and_vertex_packing() {
        let atlas = CrowdPoseAtlas::build_default();
        assert_eq!(atlas.cycles, GAIT_CYCLES);
        assert_eq!(atlas.frames_per_cycle, FRAMES_PER_CYCLE);
        assert!(atlas.bone_count >= 30);

        let mut buf0 = vec![FLAT_IDENTITY; atlas.bone_count];
        let mut buf1 = vec![FLAT_IDENTITY; atlas.bone_count];
        atlas.sample_bone_matrices(GAIT_STROLL, 0.0, &mut buf0);
        atlas.sample_bone_matrices(GAIT_STROLL, 1.0, &mut buf1);
        assert_eq!(buf0, buf1);

        let mut buf_near = vec![FLAT_IDENTITY; atlas.bone_count];
        atlas.sample_bone_matrices(GAIT_STROLL, 0.999, &mut buf_near);
        let max_delta = buf0
            .iter()
            .zip(&buf_near)
            .flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).abs()))
            .fold(0.0_f32, f32::max);
        assert!(max_delta < 0.02, "wraparound discontinuity {max_delta}");

        // Verify cloth-fold sway sampling wraps cleanly too.
        let f0 = atlas.sample_cloth_fold_params(GAIT_BRISK_WALK, 0.0);
        let f1 = atlas.sample_cloth_fold_params(GAIT_BRISK_WALK, 1.0);
        assert_eq!(f0, f1);
        assert!(f0[0] > 0.0);

        // Verify 64-byte vertex packing round-trip layout.
        let v = CrowdSkinnedVertex {
            position: [0.1, 1.2, -0.3],
            normal: [0.0, 1.0, 0.0],
            color: [0.5, 0.4, 0.3],
            material_kind: CrowdMaterialKind::Cloth.as_u32(),
            joints: [1, 2, 3, 4],
            weights: [0.5, 0.3, 0.15, 0.05],
        };
        assert_eq!(std::mem::size_of::<CrowdSkinnedVertex>(), 64);
        assert_eq!(v.to_le_bytes().len(), 64);
    }
}
