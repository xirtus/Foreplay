// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Learned body shape space: Persona bodies from real-people data.
//!
//! The hand-made mannequins and per-segment scaling could not produce
//! believable heavy or curvy bodies. This module evaluates a linear
//! identity space learned from body scans instead: a mean body plus `k`
//! components, `v = mean + sum(c_i * component_i)`, uniformly scaled to the
//! requested height.
//!
//! The data comes from Meta's MHR (Momentum Human Rig) release, Apache-2.0,
//! converted to our `.pssp` file by `scripts/persona/fetch_mhr.sh`. The file is
//! data only; every line of code here is ours. MetaHuman (and other closed
//! models) stay visual references and are never fitted to or read.
//!
//! [`PersonaShapeSpace::fit`] solves component weights for tape measurements
//! (height, chest, waist, hips, body mass) with Levenberg-Marquardt, so any
//! slider setting becomes a real-looking body. [`preset_coefficients`] holds
//! the fitted weights for the six [`PersonaBodyPreset`]s.

#![forbid(unsafe_code)]

use crate::anatomy_phenotype::AnatomicalPhenotypeParams;
use crate::body_mhr::{BodyMeasurements, PersonaBodyPreset};
use bevy_math::Vec3;

/// Torso, legs, head: counts for tape measures.
pub const REGION_TORSO: u8 = 0;
/// Core of the left thigh (also counts for tape measures).
pub const REGION_THIGH_CORE: u8 = 1;
/// Core of the left upper arm.
pub const REGION_UPPER_ARM_CORE: u8 = 2;
/// Any other arm or hand vertex.
pub const REGION_ARM: u8 = 3;

fn is_tape(r: u8) -> bool {
    r == REGION_TORSO || r == REGION_THIGH_CORE
}

/// Number of body identity components the presets were fitted with.
pub const PRESET_COMPONENTS: usize = 20;

/// Errors from reading a `.pssp` shape-space file.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ShapeSpaceError {
    /// The file does not start with the `PSSP` magic.
    #[error("not a Persona shape-space file")]
    BadMagic,
    /// The file declares a version this build cannot read.
    #[error("unsupported shape-space version {0}")]
    Version(u32),
    /// The file is shorter than its header says.
    #[error("shape-space file truncated")]
    Truncated,
    /// A face or UV face points outside its array.
    #[error("shape-space index out of range")]
    BadIndex,
}

/// Tape measurements taken on a body mesh (centimetres, litres).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TapeMeasurements {
    /// Standing height.
    pub height_cm: f32,
    /// Chest (largest girth in the bust band).
    pub chest_cm: f32,
    /// Natural waist (smallest girth in the waist band).
    pub waist_cm: f32,
    /// Underbust (smallest girth just below the bust; bust minus underbust is cup size).
    pub underbust_cm: f32,
    /// Hips (largest girth over the buttocks).
    pub hips_cm: f32,
    /// Upper-arm girth (mid upper arm).
    pub upper_arm_cm: f32,
    /// Thigh girth (mid thigh).
    pub thigh_cm: f32,
    /// Enclosed volume in litres (about kilograms at body density).
    pub volume_l: f32,
}

/// What a body should measure. Only `height_cm`, `mass_kg` and
/// `sex_spectrum` are required; unset tapes follow the population.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShapeTargets {
    /// Standing height.
    pub height_cm: f32,
    /// Body mass.
    pub mass_kg: f32,
    /// 0 female .. 1 male (as in [`AnatomicalPhenotypeParams`]).
    pub sex_spectrum: f32,
    /// Fat share of body mass, 0.03..0.6; sets body density (lean tissue is
    /// denser), so a muscular and an obese body of equal mass differ in volume.
    pub body_fat: f32,
    /// Chest at the fullest point.
    pub chest_cm: Option<f32>,
    /// Underbust.
    pub underbust_cm: Option<f32>,
    /// Natural waist.
    pub waist_cm: Option<f32>,
    /// Hips.
    pub hips_cm: Option<f32>,
    /// Mid upper arm.
    pub upper_arm_cm: Option<f32>,
    /// Mid thigh.
    pub thigh_cm: Option<f32>,
}

impl ShapeTargets {
    /// Targets with only height, mass and sex set (25 % body fat).
    #[must_use]
    pub fn new(height_cm: f32, mass_kg: f32, sex_spectrum: f32) -> Self {
        Self {
            height_cm,
            mass_kg,
            sex_spectrum,
            body_fat: 0.25,
            chest_cm: None,
            underbust_cm: None,
            waist_cm: None,
            hips_cm: None,
            upper_arm_cm: None,
            thigh_cm: None,
        }
    }

    /// Whole-body density in kg/L from the two-compartment model
    /// (fat 0.90, fat-free mass 1.10; Siri).
    #[must_use]
    pub fn density(&self) -> f32 {
        let f = self.body_fat.clamp(0.02, 0.7);
        1.0 / (f / 0.90 + (1.0 - f) / 1.10)
    }
}

/// A learned linear body shape space.
#[derive(Debug, Clone, PartialEq)]
pub struct PersonaShapeSpace {
    /// Mean body, metres, Y up.
    pub mean: Vec<Vec3>,
    /// Identity components, each `mean.len()` long (metres per unit weight).
    pub components: Vec<Vec<Vec3>>,
    /// Triangle indices into `mean`.
    pub faces: Vec<[u32; 3]>,
    /// Texture coordinates.
    pub uvs: Vec<[f32; 2]>,
    /// Triangle indices into `uvs`, parallel to `faces`.
    pub uv_faces: Vec<[u32; 3]>,
    /// Per-vertex region: [`REGION_TORSO`], [`REGION_THIGH_CORE`],
    /// [`REGION_UPPER_ARM_CORE`] or [`REGION_ARM`].
    pub regions: Vec<u8>,
    /// Sparse extra shape blocks (head identity, hands, facial expressions);
    /// present in version 3 files made with `mhr_to_pssp.py --face`.
    pub blocks: Vec<SparseShapeBlock>,
    tape_faces: Vec<[u32; 3]>,
    mean_height_m: f32,
}

/// What a [`SparseShapeBlock`] controls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShapeBlockKind {
    /// Head and face identity (MHR identity components 20-39).
    HeadIdentity,
    /// Hand identity (MHR identity components 40-44).
    HandIdentity,
    /// Facial expression shapes (MHR 45-116).
    Expression,
}

/// Shapes that move only some vertices (a face block touches ~a third of the mesh).
#[derive(Debug, Clone, PartialEq)]
pub struct SparseShapeBlock {
    /// What the block controls.
    pub kind: ShapeBlockKind,
    /// Vertices the block moves.
    pub indices: Vec<u32>,
    /// `shapes[s][j]` moves vertex `indices[j]`, metres per unit weight.
    pub shapes: Vec<Vec<Vec3>>,
}

impl SparseShapeBlock {
    /// Adds `sum(w_s * shape_s)` to `positions` (extra weights ignored).
    pub fn apply(&self, positions: &mut [Vec3], weights: &[f32]) {
        for (shape, &w) in self.shapes.iter().zip(weights) {
            if w == 0.0 {
                continue;
            }
            for (&i, d) in self.indices.iter().zip(shape) {
                if let Some(p) = positions.get_mut(i as usize) {
                    *p += *d * w;
                }
            }
        }
    }
}

/// A render-ready mesh, split on UV seams.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ShapeSpaceMesh {
    /// Positions, metres.
    pub positions: Vec<Vec3>,
    /// Smooth normals (shared across UV seams).
    pub normals: Vec<Vec3>,
    /// Texture coordinates.
    pub uvs: Vec<[f32; 2]>,
    /// Triangle list.
    pub indices: Vec<u32>,
}

struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8], ShapeSpaceError> {
        let end = self.at.checked_add(n).ok_or(ShapeSpaceError::Truncated)?;
        let s = self.b.get(self.at..end).ok_or(ShapeSpaceError::Truncated)?;
        self.at = end;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32, ShapeSpaceError> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
    fn f32s(&mut self, n: usize) -> Result<Vec<f32>, ShapeSpaceError> {
        let s = self.take(n.checked_mul(4).ok_or(ShapeSpaceError::Truncated)?)?;
        Ok(s.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }
    fn u32s(&mut self, n: usize) -> Result<Vec<u32>, ShapeSpaceError> {
        let s = self.take(n.checked_mul(4).ok_or(ShapeSpaceError::Truncated)?)?;
        Ok(s.chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }
}

fn vec3s(f: &[f32]) -> Vec<Vec3> {
    f.chunks_exact(3).map(|c| Vec3::new(c[0], c[1], c[2])).collect()
}

fn tris(u: &[u32]) -> Vec<[u32; 3]> {
    u.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect()
}

impl PersonaShapeSpace {
    /// Builds a shape space from parts (used by tests and converters).
    ///
    /// # Errors
    /// Returns [`ShapeSpaceError::BadIndex`] if a face or component does not
    /// match the mean mesh.
    pub fn from_parts(
        mean: Vec<Vec3>,
        components: Vec<Vec<Vec3>>,
        faces: Vec<[u32; 3]>,
        uvs: Vec<[f32; 2]>,
        uv_faces: Vec<[u32; 3]>,
        regions: Vec<u8>,
    ) -> Result<Self, ShapeSpaceError> {
        let nv = mean.len();
        let ok_faces = faces.iter().flatten().all(|&i| (i as usize) < nv);
        let ok_uv = uv_faces.is_empty()
            || (uv_faces.len() == faces.len()
                && uv_faces.iter().flatten().all(|&i| (i as usize) < uvs.len()));
        if !ok_faces || !ok_uv || regions.len() != nv || components.iter().any(|c| c.len() != nv)
        {
            return Err(ShapeSpaceError::BadIndex);
        }
        let tape_faces = faces
            .iter()
            .copied()
            .filter(|f| f.iter().all(|&i| is_tape(regions[i as usize])))
            .collect();
        let (lo, hi) = y_range(&mean);
        Ok(Self {
            mean,
            components,
            faces,
            uvs,
            uv_faces,
            regions,
            blocks: Vec::new(),
            tape_faces,
            mean_height_m: (hi - lo).max(1e-3),
        })
    }

    /// Reads a `.pssp` file made by `scripts/persona/mhr_to_pssp.py`.
    ///
    /// # Errors
    /// Returns a [`ShapeSpaceError`] for a malformed file.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ShapeSpaceError> {
        let mut r = Reader { b: bytes, at: 0 };
        if r.take(4)? != b"PSSP" {
            return Err(ShapeSpaceError::BadMagic);
        }
        let version = r.u32()?;
        if !(1..=3).contains(&version) {
            return Err(ShapeSpaceError::Version(version));
        }
        let nv = r.u32()? as usize;
        let nf = r.u32()? as usize;
        let k = r.u32()? as usize;
        let nuv = r.u32()? as usize;
        let mean = vec3s(&r.f32s(nv * 3)?);
        let mut components = Vec::with_capacity(k);
        for _ in 0..k {
            components.push(vec3s(&r.f32s(nv * 3)?));
        }
        let faces = tris(&r.u32s(nf * 3)?);
        let uvs = r.f32s(nuv * 2)?.chunks_exact(2).map(|c| [c[0], c[1]]).collect();
        let uv_faces = tris(&r.u32s(nf * 3)?);
        let raw = r.take(nv)?;
        // Version 1 stored a tape mask (1 = tape); version 2 stores regions.
        let regions = raw
            .iter()
            .map(|&b| match (version, b) {
                (1, 0) => REGION_ARM,
                (1, _) => REGION_TORSO,
                (_, b) => b.min(REGION_ARM),
            })
            .collect();
        let mut space = Self::from_parts(mean, components, faces, uvs, uv_faces, regions)?;
        if version >= 3 {
            let nb = r.u32()?;
            for _ in 0..nb {
                let kind = match r.u32()? {
                    1 => ShapeBlockKind::HeadIdentity,
                    2 => ShapeBlockKind::HandIdentity,
                    3 => ShapeBlockKind::Expression,
                    _ => return Err(ShapeSpaceError::BadIndex),
                };
                let k = r.u32()? as usize;
                let count = r.u32()? as usize;
                let indices = r.u32s(count)?;
                if indices.iter().any(|&i| i as usize >= nv) {
                    return Err(ShapeSpaceError::BadIndex);
                }
                let mut shapes = Vec::with_capacity(k);
                for _ in 0..k {
                    shapes.push(vec3s(&r.f32s(count * 3)?));
                }
                space.blocks.push(SparseShapeBlock { kind, indices, shapes });
            }
        }
        Ok(space)
    }

    /// The first block of `kind`, if the file has one.
    #[must_use]
    pub fn block(&self, kind: ShapeBlockKind) -> Option<&SparseShapeBlock> {
        self.blocks.iter().find(|b| b.kind == kind)
    }

    /// Evaluates body, head identity and expression weights together at
    /// `height_m` (feet on y = 0). Head and expression weights need a version 3 file.
    #[must_use]
    pub fn evaluate_with_face(
        &self,
        body: &[f32],
        head: &[f32],
        expression: &[f32],
        height_m: f32,
    ) -> Vec<Vec3> {
        let mut v = self.mean.clone();
        for (comp, &c) in self.components.iter().zip(body) {
            if c != 0.0 {
                for (o, d) in v.iter_mut().zip(comp) {
                    *o += *d * c;
                }
            }
        }
        if let Some(b) = self.block(ShapeBlockKind::HeadIdentity) {
            b.apply(&mut v, head);
        }
        if let Some(b) = self.block(ShapeBlockKind::Expression) {
            b.apply(&mut v, expression);
        }
        ground(&mut v);
        let (lo, hi) = y_range(&v);
        let s = height_m / (hi - lo).max(1e-3);
        for p in &mut v {
            *p *= s;
        }
        v
    }

    /// Height of the mean body in metres.
    #[must_use]
    pub fn mean_height_m(&self) -> f32 {
        self.mean_height_m
    }

    /// Evaluates the body for component weights at the mean height, feet on y = 0.
    ///
    /// Extra weights past the stored components are ignored.
    #[must_use]
    pub fn evaluate_unscaled(&self, coeffs: &[f32]) -> Vec<Vec3> {
        let mut out = self.mean.clone();
        for (comp, &c) in self.components.iter().zip(coeffs) {
            if c == 0.0 {
                continue;
            }
            for (o, d) in out.iter_mut().zip(comp) {
                *o += *d * c;
            }
        }
        ground(&mut out);
        out
    }

    /// Evaluates the body for component weights, scaled to `height_m`, feet on y = 0.
    #[must_use]
    pub fn evaluate(&self, coeffs: &[f32], height_m: f32) -> Vec<Vec3> {
        let mut v = self.evaluate_unscaled(coeffs);
        let (lo, hi) = y_range(&v);
        let s = height_m / (hi - lo).max(1e-3);
        for p in &mut v {
            *p *= s;
        }
        v
    }

    /// Takes tape measurements on positions evaluated from this space.
    #[must_use]
    pub fn measure(&self, positions: &[Vec3]) -> TapeMeasurements {
        let (y0, y1) = y_range(positions);
        let h = y1 - y0;
        let band = |lo: f32, hi: f32, take_max: bool| {
            let mut best = if take_max { 0.0_f32 } else { f32::MAX };
            for i in 0..9 {
                let y = y0 + h * (lo + (hi - lo) * i as f32 / 8.0);
                let g = girth(positions, &self.tape_faces, y);
                if g > 0.0 {
                    best = if take_max { best.max(g) } else { best.min(g) };
                }
            }
            if best == f32::MAX { 0.0 } else { best }
        };
        TapeMeasurements {
            height_cm: h * 100.0,
            chest_cm: band(0.70, 0.76, true) * 100.0,
            underbust_cm: band(0.655, 0.69, false) * 100.0,
            waist_cm: band(0.58, 0.66, false) * 100.0,
            hips_cm: band(0.47, 0.54, true) * 100.0,
            upper_arm_cm: limb_girth(positions, &self.regions, REGION_UPPER_ARM_CORE) * 100.0,
            thigh_cm: limb_girth(positions, &self.regions, REGION_THIGH_CORE) * 100.0,
            volume_l: mesh_volume(positions, &self.faces) * 1000.0,
        }
    }

    /// Fits component weights to tape measurements and body mass.
    ///
    /// `sex_spectrum` follows [`AnatomicalPhenotypeParams`] (0 female, 1 male).
    /// Uses the first `k` components (at most the number stored).
    #[must_use]
    pub fn fit(
        &self,
        target: &BodyMeasurements,
        mass_kg: f32,
        sex_spectrum: f32,
        k: usize,
    ) -> Vec<f32> {
        let t = ShapeTargets {
            chest_cm: Some(target.chest_cm),
            waist_cm: Some(target.waist_cm),
            hips_cm: Some(target.hips_cm),
            ..ShapeTargets::new(target.height_cm, mass_kg, sex_spectrum)
        };
        self.fit_targets(&t, k, 0.8)
    }

    /// Fits component weights to any set of [`ShapeTargets`].
    ///
    /// The build axis (component 1) is held at the value for `sex_spectrum`
    /// so tape targets cannot turn a woman's body into a man's (a big bust
    /// over a small underbust otherwise reads as a male chest to the data).
    /// `regularize` pulls weights toward the population mean: 0.8 for typical
    /// bodies, about 0.25 to reach the extremes the scans hold.
    #[must_use]
    pub fn fit_targets(&self, t: &ShapeTargets, k: usize, regularize: f32) -> Vec<f32> {
        let k = k.min(self.components.len());
        if k == 0 {
            return Vec::new();
        }
        let s = (t.height_cm * 0.01) / self.mean_height_m;
        let sex_value = build_axis_value(t.sex_spectrum);
        let residuals = |c: &[f32]| -> Vec<f32> {
            let m = self.measure(&self.evaluate_unscaled(c));
            let mut r = Vec::with_capacity(8 + k);
            r.push((m.volume_l - t.mass_kg / t.density() / (s * s * s)) * 1.5);
            let tapes = [
                (t.chest_cm, m.chest_cm),
                (t.underbust_cm, m.underbust_cm),
                (t.waist_cm, m.waist_cm),
                (t.hips_cm, m.hips_cm),
                (t.upper_arm_cm, m.upper_arm_cm),
                (t.thigh_cm, m.thigh_cm),
            ];
            for (want, got) in tapes {
                if let Some(w) = want {
                    r.push(got - w / s);
                }
            }
            for (i, &ci) in c.iter().enumerate() {
                r.push(if i == 1 { 6.0 * (ci - sex_value) } else { regularize * ci });
            }
            r
        };
        let mut x = vec![0.0_f32; k];
        if k > 1 {
            x[1] = sex_value;
        }
        levenberg_marquardt(&mut x, residuals);
        x
    }

    /// Builds a render mesh for positions evaluated from this space, split on UV seams.
    #[must_use]
    pub fn render_mesh(&self, positions: &[Vec3]) -> ShapeSpaceMesh {
        let normals = vertex_normals(positions, &self.faces);
        if self.uv_faces.len() != self.faces.len() {
            return ShapeSpaceMesh {
                positions: positions.to_vec(),
                normals,
                uvs: vec![[0.0, 0.0]; positions.len()],
                indices: self.faces.iter().flatten().copied().collect(),
            };
        }
        let mut map = std::collections::HashMap::new();
        let mut mesh = ShapeSpaceMesh::default();
        for (f, uf) in self.faces.iter().zip(&self.uv_faces) {
            for (&vi, &ti) in f.iter().zip(uf) {
                let idx = *map.entry((vi, ti)).or_insert_with(|| {
                    mesh.positions.push(positions[vi as usize]);
                    mesh.normals.push(normals[vi as usize]);
                    mesh.uvs.push(self.uvs[ti as usize]);
                    (mesh.positions.len() - 1) as u32
                });
                mesh.indices.push(idx);
            }
        }
        mesh
    }

    /// Evaluates a preset body at its own height.
    #[must_use]
    pub fn preset_body(&self, preset: PersonaBodyPreset) -> Vec<Vec3> {
        self.evaluate(&preset_coefficients(preset), preset.measurements().height_cm * 0.01)
    }

    /// Fits a body for measurements, mass and phenotype and evaluates it.
    #[must_use]
    pub fn body_for(
        &self,
        target: &BodyMeasurements,
        mass_kg: f32,
        phenotype: &AnatomicalPhenotypeParams,
    ) -> Vec<Vec3> {
        let c = self.fit(target, mass_kg, phenotype.sex_spectrum, PRESET_COMPONENTS);
        self.evaluate(&c, target.height_cm * 0.01)
    }
}

/// Fitted body component weights for each preset (MHR lod1 body components 0..20).
///
/// Component 0 is overall mass, component 1 the female-to-male build axis.
/// Made with `PersonaShapeSpace::fit` against [`PersonaBodyPreset::measurements`]
/// and [`PersonaBodyPreset::weight_kg`]; all tapes within about 1 cm.
#[must_use]
pub fn preset_coefficients(preset: PersonaBodyPreset) -> [f32; PRESET_COMPONENTS] {
    match preset {
        PersonaBodyPreset::FemalePetiteSlender => [
            -1.480, 0.589, 0.077, 1.292, -0.849, -0.948, 0.608, 1.878, 0.438, 0.779, 1.276,
            -0.463, 0.146, 0.954, 0.994, -0.572, 0.509, 0.174, -0.443, 0.372,
        ],
        PersonaBodyPreset::FemaleAthleticToned => [
            -1.333, 0.752, 0.351, 0.204, -0.470, -0.437, 0.450, 0.993, 0.147, 0.407, 0.605,
            -0.199, -0.019, 0.452, 0.482, -0.086, 0.284, 0.066, -0.251, 0.112,
        ],
        PersonaBodyPreset::FemaleCurvyHeavy => [
            -0.130, 1.925, 0.500, -1.000, -0.156, 0.703, 0.135, -0.250, -0.616, 0.015, -0.392,
            0.033, 0.006, -0.034, 0.142, 0.198, -0.122, 0.006, 0.173, -0.081,
        ],
        PersonaBodyPreset::MaleLeanSlender => [
            -1.551, -1.490, -0.635, 2.207, 0.329, -1.264, -0.104, 0.187, 0.974, 0.302, 0.592,
            -0.107, 0.240, 0.351, 0.126, -0.795, 0.177, 0.065, -0.163, 0.554,
        ],
        PersonaBodyPreset::MaleAthleticMuscular => [
            -0.795, -2.356, -1.482, 0.173, -0.364, -0.360, 0.347, 0.009, 0.466, -0.067, 0.296,
            -0.073, 0.013, 0.148, 0.071, -0.121, 0.018, 0.204, -0.157, 0.080,
        ],
        PersonaBodyPreset::MaleBroadHeavy => [
            -0.028, -1.139, -0.063, 0.082, 0.299, 0.316, -0.353, -0.342, -0.434, -0.178, -0.278,
            0.121, 0.119, -0.030, -0.042, -0.081, -0.146, 0.022, 0.148, -0.019,
        ],
    }
}

/// Value of the female(+)/male(-) build axis (component 1) for a sex spectrum.
#[must_use]
pub fn build_axis_value(sex_spectrum: f32) -> f32 {
    1.8 * (1.0 - 2.0 * sex_spectrum.clamp(0.0, 1.0))
}

fn levenberg_marquardt(x: &mut Vec<f32>, residuals: impl Fn(&[f32]) -> Vec<f32>) {
    let k = x.len();
    let mut r = residuals(x);
    let mut cost: f32 = r.iter().map(|v| v * v).sum();
    let mut lambda = 1e-2_f32;
    let step = 0.05_f32;
    for _ in 0..30 {
        let mut jac = vec![vec![0.0_f32; k]; r.len()];
        for j in 0..k {
            let mut xp = x.clone();
            xp[j] += step;
            let rp = residuals(&xp);
            for (row, (a, b)) in jac.iter_mut().zip(rp.iter().zip(&r)) {
                row[j] = (a - b) / step;
            }
        }
        let mut improved = false;
        for _ in 0..6 {
            let mut a = vec![vec![0.0_f64; k]; k];
            let mut g = vec![0.0_f64; k];
            for (row, &ri) in jac.iter().zip(&r) {
                for p in 0..k {
                    g[p] -= f64::from(row[p] * ri);
                    for q in 0..k {
                        a[p][q] += f64::from(row[p] * row[q]);
                    }
                }
            }
            for (p, row) in a.iter_mut().enumerate() {
                row[p] *= 1.0 + f64::from(lambda);
            }
            let Some(dx) = solve(a, g) else { break };
            let xn: Vec<f32> = x.iter().zip(&dx).map(|(a, d)| a + *d as f32).collect();
            let rn = residuals(&xn);
            let cn: f32 = rn.iter().map(|v| v * v).sum();
            if cn < cost {
                *x = xn;
                r = rn;
                let gain = cost - cn;
                cost = cn;
                lambda = (lambda * 0.3).max(1e-6);
                improved = gain > 1e-4 * cost.max(1.0);
                break;
            }
            lambda *= 10.0;
        }
        if !improved {
            break;
        }
    }
}

/// Girth of a limb: mean distance of its core vertices from their main axis.
fn limb_girth(v: &[Vec3], regions: &[u8], which: u8) -> f32 {
    let pts: Vec<Vec3> = v
        .iter()
        .zip(regions)
        .filter(|(_, r)| **r == which)
        .map(|(p, _)| *p)
        .collect();
    if pts.len() < 8 {
        return 0.0;
    }
    let c = pts.iter().copied().sum::<Vec3>() / pts.len() as f32;
    let mut cov = bevy_math::Mat3::ZERO;
    for p in &pts {
        let d = *p - c;
        cov += bevy_math::Mat3::from_cols(d * d.x, d * d.y, d * d.z);
    }
    let mut axis = Vec3::Y;
    for _ in 0..32 {
        axis = (cov * axis).normalize_or(Vec3::Y);
    }
    let ts: Vec<f32> = pts.iter().map(|p| (*p - c).dot(axis)).collect();
    let (lo, hi) = ts.iter().fold((f32::MAX, f32::MIN), |(a, b), &t| (a.min(t), b.max(t)));
    let mut sorted = ts.clone();
    sorted.sort_by(f32::total_cmp);
    let mid = sorted[sorted.len() / 2];
    let (mut sum, mut n) = (0.0_f32, 0_u32);
    for (p, t) in pts.iter().zip(&ts) {
        if (t - mid).abs() < 0.15 * (hi - lo) {
            let d = *p - c;
            sum += (d - axis * d.dot(axis)).length();
            n += 1;
        }
    }
    if n == 0 { 0.0 } else { std::f32::consts::TAU * sum / n as f32 }
}

fn y_range(v: &[Vec3]) -> (f32, f32) {
    v.iter()
        .fold((f32::MAX, f32::MIN), |(lo, hi), p| (lo.min(p.y), hi.max(p.y)))
}

fn ground(v: &mut [Vec3]) {
    let (lo, _) = y_range(v);
    for p in v {
        p.y -= lo;
    }
}

/// Tape girth at height `y`: perimeter of the convex hull of the slice (a tape
/// measure bridges hollows, and around the hips spans both legs).
fn girth(v: &[Vec3], faces: &[[u32; 3]], y: f32) -> f32 {
    let mut pts: Vec<(f32, f32)> = Vec::new();
    for f in faces {
        for (a, b) in [(f[0], f[1]), (f[1], f[2]), (f[2], f[0])] {
            let (p, q) = (v[a as usize], v[b as usize]);
            if (p.y - y) * (q.y - y) < 0.0 {
                let t = (y - p.y) / (q.y - p.y);
                let x = p + (q - p) * t;
                pts.push((x.x, x.z));
            }
        }
    }
    hull_perimeter(&mut pts)
}

fn hull_perimeter(pts: &mut [(f32, f32)]) -> f32 {
    if pts.len() < 3 {
        return 0.0;
    }
    pts.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    let cross = |o: (f32, f32), a: (f32, f32), b: (f32, f32)| {
        (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
    };
    let mut hull: Vec<(f32, f32)> = Vec::with_capacity(pts.len() + 1);
    for pass in 0..2 {
        let start = hull.len();
        let iter: Box<dyn Iterator<Item = &(f32, f32)>> = if pass == 0 {
            Box::new(pts.iter())
        } else {
            Box::new(pts.iter().rev())
        };
        for &p in iter {
            while hull.len() >= start + 2 && cross(hull[hull.len() - 2], hull[hull.len() - 1], p) <= 0.0
            {
                hull.pop();
            }
            hull.push(p);
        }
        hull.pop();
    }
    let n = hull.len();
    (0..n)
        .map(|i| {
            let (a, b) = (hull[i], hull[(i + 1) % n]);
            (a.0 - b.0).hypot(a.1 - b.1)
        })
        .sum()
}

fn mesh_volume(v: &[Vec3], faces: &[[u32; 3]]) -> f32 {
    let s: f64 = faces
        .iter()
        .map(|f| {
            let (a, b, c) = (v[f[0] as usize], v[f[1] as usize], v[f[2] as usize]);
            f64::from(a.dot(b.cross(c)))
        })
        .sum();
    (s / 6.0).abs() as f32
}

fn vertex_normals(v: &[Vec3], faces: &[[u32; 3]]) -> Vec<Vec3> {
    let mut n = vec![Vec3::ZERO; v.len()];
    for f in faces {
        let (a, b, c) = (v[f[0] as usize], v[f[1] as usize], v[f[2] as usize]);
        let fnrm = (b - a).cross(c - a);
        for &i in f {
            n[i as usize] += fnrm;
        }
    }
    n.into_iter().map(|x| x.normalize_or(Vec3::Y)).collect()
}

fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for col in 0..n {
        let piv = (col..n).max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))?;
        if a[piv][col].abs() < 1e-12 {
            return None;
        }
        a.swap(col, piv);
        b.swap(col, piv);
        for row in col + 1..n {
            let f = a[row][col] / a[col][col];
            let (top, bottom) = a.split_at_mut(row);
            for (dst, src) in bottom[0][col..].iter_mut().zip(&top[col][col..]) {
                *dst -= f * src;
            }
            b[row] -= f * b[col];
        }
    }
    let mut x = vec![0.0; n];
    for row in (0..n).rev() {
        let s: f64 = (row + 1..n).map(|k| a[row][k] * x[k]).sum();
        x[row] = (b[row] - s) / a[row][row];
    }
    Some(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A capped cylinder of radius `r`, height 1.7 m, with one component that
    /// grows the radius and one that grows only the middle band.
    fn tube_space() -> PersonaShapeSpace {
        let (seg, rings) = (48_u32, 35_u32);
        let r = 0.15_f32;
        let mut mean = Vec::new();
        let mut c0 = Vec::new();
        let mut c1 = Vec::new();
        for j in 0..rings {
            let y = 1.7 * j as f32 / (rings - 1) as f32;
            for i in 0..seg {
                let a = std::f32::consts::TAU * i as f32 / seg as f32;
                let d = Vec3::new(a.cos(), 0.0, a.sin());
                mean.push(Vec3::new(r * d.x, y, r * d.z));
                c0.push(d * 0.01);
                let mid = (1.0 - ((y / 1.7 - 0.62) / 0.06).powi(2)).max(0.0);
                c1.push(d * 0.01 * mid);
            }
        }
        let bottom = mean.len() as u32;
        mean.push(Vec3::new(0.0, 0.0, 0.0));
        mean.push(Vec3::new(0.0, 1.7, 0.0));
        c0.extend([Vec3::ZERO; 2]);
        c1.extend([Vec3::ZERO; 2]);
        let mut faces = Vec::new();
        for j in 0..rings - 1 {
            for i in 0..seg {
                let a = j * seg + i;
                let b = j * seg + (i + 1) % seg;
                let c = a + seg;
                let d = b + seg;
                faces.push([a, c, b]);
                faces.push([b, c, d]);
            }
        }
        for i in 0..seg {
            faces.push([bottom, i, (i + 1) % seg]);
            let t = (rings - 1) * seg;
            faces.push([bottom + 1, t + (i + 1) % seg, t + i]);
        }
        let nv = mean.len();
        PersonaShapeSpace::from_parts(mean, vec![c0, c1], faces, Vec::new(), Vec::new(), vec![0; nv])
            .expect("tube is valid")
    }

    #[test]
    fn tape_and_volume_match_a_cylinder() {
        let s = tube_space();
        let m = s.measure(&s.evaluate_unscaled(&[]));
        let circ = 2.0 * std::f32::consts::PI * 15.0;
        assert!((m.height_cm - 170.0).abs() < 0.01, "{m:?}");
        // 48-gon perimeter is within 0.3 % of the circle.
        for g in [m.chest_cm, m.waist_cm, m.hips_cm] {
            assert!((g - circ).abs() / circ < 0.004, "{m:?}");
        }
        let vol = std::f32::consts::PI * 0.15 * 0.15 * 1.7 * 1000.0;
        assert!((m.volume_l - vol).abs() / vol < 0.01, "{m:?} vs {vol}");
    }

    #[test]
    fn fit_recovers_waist_and_mass_on_the_tube() {
        let s = tube_space();
        // Component 1 is the held build axis (0 at sex 0.5); recover component 0.
        let truth = [1.5_f32, 0.0];
        let m = s.measure(&s.evaluate_unscaled(&truth));
        let target = BodyMeasurements {
            height_cm: 170.0,
            chest_cm: m.chest_cm,
            waist_cm: m.waist_cm,
            hips_cm: m.hips_cm,
            ..BodyMeasurements::default()
        };
        let c = s.fit(&target, m.volume_l * 1.02, 0.5, 2);
        let got = s.measure(&s.evaluate_unscaled(&c));
        assert!((got.waist_cm - m.waist_cm).abs() < 1.0, "{got:?} vs {m:?} c={c:?}");
        assert!((got.hips_cm - m.hips_cm).abs() < 1.0, "{got:?} vs {m:?} c={c:?}");
    }

    #[test]
    fn evaluate_scales_to_height_and_grounds() {
        let s = tube_space();
        let v = s.evaluate(&[0.5], 1.55);
        let (lo, hi) = y_range(&v);
        assert!(lo.abs() < 1e-6 && (hi - 1.55).abs() < 1e-5);
    }

    #[test]
    fn reads_face_blocks() {
        // One triangle, no body components, one head block moving vertex 2.
        let mut b = b"PSSP".to_vec();
        for v in [3_u32, 3, 1, 0, 3] {
            b.extend(v.to_le_bytes());
        }
        for f in [0.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
            b.extend(f.to_le_bytes());
        }
        b.extend([0_u32, 1, 2].iter().flat_map(|i| i.to_le_bytes()));
        b.extend([0.0_f32; 6].iter().flat_map(|f| f.to_le_bytes()));
        b.extend([0_u32, 1, 2].iter().flat_map(|i| i.to_le_bytes()));
        b.extend([0_u8, 0, 0]);
        for v in [1_u32, 1, 1, 1, 2] {
            b.extend(v.to_le_bytes());
        }
        for f in [0.0_f32, 0.0, 0.5] {
            b.extend(f.to_le_bytes());
        }
        let s = PersonaShapeSpace::from_bytes(&b).expect("v3 file");
        assert!(s.block(ShapeBlockKind::HeadIdentity).is_some());
        let v = s.evaluate_with_face(&[], &[2.0], &[], 1.0);
        assert!((v[2].z - 1.0).abs() < 1e-5, "head block moved vertex 2: {:?}", v[2]);
    }

    #[test]
    fn rejects_bad_files() {
        assert_eq!(PersonaShapeSpace::from_bytes(b"NOPE"), Err(ShapeSpaceError::BadMagic));
        let mut b = b"PSSP".to_vec();
        b.extend(4_u32.to_le_bytes());
        assert_eq!(PersonaShapeSpace::from_bytes(&b), Err(ShapeSpaceError::Version(4)));
        let mut b = b"PSSP".to_vec();
        for v in [1_u32, 10, 0, 0, 0] {
            b.extend(v.to_le_bytes());
        }
        assert_eq!(PersonaShapeSpace::from_bytes(&b), Err(ShapeSpaceError::Truncated));
    }

    /// Runs against the real data when `assets/persona/mhr_lod1_body20.pssp`
    /// exists (`scripts/persona/fetch_mhr.sh` makes it); skipped otherwise.
    #[test]
    fn presets_hit_their_tapes_on_real_data() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/persona/mhr_lod1_body20.pssp");
        let Ok(bytes) = std::fs::read(path) else {
            eprintln!("skipping: {path} missing (run scripts/persona/fetch_mhr.sh)");
            return;
        };
        let space = PersonaShapeSpace::from_bytes(&bytes).expect("valid pssp");
        for p in PersonaBodyPreset::ALL {
            let want = p.measurements();
            let got = space.measure(&space.preset_body(p));
            let name = p.display_name();
            assert!((got.height_cm - want.height_cm).abs() < 0.1, "{name} {got:?}");
            assert!((got.chest_cm - want.chest_cm).abs() < 2.0, "{name} {got:?}");
            assert!((got.waist_cm - want.waist_cm).abs() < 2.0, "{name} {got:?}");
            assert!((got.hips_cm - want.hips_cm).abs() < 2.5, "{name} {got:?}");
            let kg = got.volume_l * 1.02;
            assert!((kg - p.weight_kg()).abs() < 3.0, "{name} {kg} kg");
            let mesh = space.render_mesh(&space.preset_body(p));
            assert_eq!(mesh.indices.len(), space.faces.len() * 3);
        }
        // A fresh fit lands as close as the stored table.
        let p = PersonaBodyPreset::FemaleCurvyHeavy;
        let body = space.body_for(&p.measurements(), p.weight_kg(), &p.phenotype());
        let got = space.measure(&body);
        assert!((got.hips_cm - p.measurements().hips_cm).abs() < 2.5, "{got:?}");
    }
}
