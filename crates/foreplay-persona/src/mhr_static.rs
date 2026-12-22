// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Native Rust rest-pose MHR v1.2.2 evaluator (identity + skeleton → vertices).
//!
//! This is the Rust half of the A2 follow-up: [`HumanoitMacroState::mhr_mapping`]
//! produces MHR identity-45 and model-parameter-204 arrays, and this module
//! turns those into the official LOD1 mesh (18,439 vertices, cm assets →
//! metres output) without Python at runtime.
//!
//! The model data is the **official MHR v1.2.2 release** — `rig.npz`
//! (`parameter_transform`, joint offsets/prerotations, FK schedule,
//! `inverse_bind_pose`) and `lod1.npz` (`base_shape`, `shape_vectors`,
//! `skin_indices`, `skin_weights`). Those files are local-only inputs here;
//! this crate does not ship them (`MhrStaticModel::load` takes their paths).
//! The loader is a small self-contained NPZ/NPY reader (using the existing
//! `zip` dependency) for the numeric arrays only; it does not read the 664 MB
//! pose-corrective tensor.
//!
//! Evaluation is a port of `mhr/_torch_rig.py`'s rest path:
//!
//! 1. `rest = base_shape + Σ_i identity_i * shape_vectors[i]` (i in 0..45);
//! 2. `joint_parameters = parameter_transform · model_parameters` (the 117
//!    identity/expression columns of the transform are zero-padded upstream);
//! 3. local joint state = `[t + offset, prerotation * euler_xyz(rx,ry,rz), 2^s]`
//!    with the upstream `exp(ln2 * scale)` parameterisation;
//! 4. fixed-order FK through the release `fk_indices`/`fk_sizes`;
//! 5. linear blend skinning with `inverse_bind_pose` (up to 8 influences,
//!    zeros/skipped weights ≤ 1e-5).
//!
//! Scope: rest pose only. Pose parameters are accepted in the 204-vector (the
//! transform is linear) but pose correctives (the sparse MLP) are not
//! evaluated. The Humanoit mapping leaves the 136 pose parameters zero, which
//! is the supported A2 path.
//!
//! The numeric data stays in the asset's centimetres internally; the public
//! [`MhrStaticEvaluation::vertices_m`] is metres (`×0.01`), Y-up, in official
//! LOD1 vertex order (NOT the 19,455 UV-split GLB order). `joint_states_cm`
//! exposes the joint state for diagnostics. `faces`/`texcoord_faces` from the
//! official NPZ are used to derive the 19,455 GLB/TEXCOORD-order source map;
//! [`MhrStaticModel::expand_vertices_to_uv_split`] expands an evaluation to
//! that order for Studio/OBJ preview use and `triangle_indices()`/
//! `uv_split_triangle_indices()` expose both triangle index buffers.
//!
//! Evidence: the 69 Humanoit-macro fixture cases match the official `mhr`
//! PyTorch runtime to ≤ 4.58e-5 cm (4.58e-7 m) and are pinned in
//! `docs/persona/research/mhr-static-parity-fixture.json`; see
//! `docs/persona/research/mhr-static-evaluator.md`.

#![forbid(unsafe_code)]

use std::fs::File;
use std::io::Read;
use std::path::Path;

use bevy_math::Vec3;
use zip::ZipArchive;

use crate::humanoit_macro::HumanoitMhrMapping;

/// Official MHR v1.2.2 LOD1 vertex count (before the GLB UV split).
pub const MHR_STATIC_VERTEX_COUNT: usize = 18_439;
/// Official MHR v1.2.2 joint count (including `body_world`).
pub const MHR_STATIC_JOINT_COUNT: usize = 127;
/// Identity coefficient count (20 body + 20 head + 5 hand).
pub const MHR_STATIC_IDENTITY_COEFFICIENTS: usize = 45;
/// Model-parameter count (136 pose + 68 skeleton).
pub const MHR_STATIC_MODEL_PARAMETERS: usize = 204;
/// Index of the first skeleton parameter in `model_parameters`.
pub const MHR_STATIC_SKELETON_START: usize = 136;
/// Number of skeleton parameters.
pub const MHR_STATIC_SKELETON_COUNT: usize = 68;
/// Skin influence slots stored in the official lod1 npz (4 are non-zero in LOD1).
pub const MHR_STATIC_SKIN_INFLUENCES: usize = 8;
/// Official LOD1 triangle count (matches the GLB starter's 36,874 triangles).
pub const MHR_STATIC_TRIANGLE_COUNT: usize = 36_874;
/// Number of UV-split (GLB/TEXCOORD) vertex entries (18,439 LOD1 positions
/// plus 1,016 seam copies).
pub const MHR_STATIC_UV_SPLIT_VERTEX_COUNT: usize = 19_455;
const PARAMETERS_PER_JOINT: usize = 7;
const FK_PAIR_COUNT: usize = 266;

/// Loaded official MHR v1.2.2 LOD1 static arrays + rig arrays.
///
/// Construct with [`Self::load`] from local
/// `mhr-assets-v1-common.zip` → `rig.npz` and `mhr-assets-v1-lod1.zip` →
/// `lod1.npz` (both must be unpacked by the caller; their SHA-256 digests are
/// recorded in `docs/persona/research/mhr-identity-parity-probe.json`).
#[derive(Clone, Debug)]
pub struct MhrStaticModel {
    base_shape: Vec<f32>,             // 18_439 * 3, cm
    identity_shape_vectors: Vec<f32>, // 45 * 18_439 * 3, cm deltas per unit
    skin_indices: Vec<u16>,           // 18_439 * 8
    skin_weights: Vec<f32>,           // 18_439 * 8
    joint_offsets: Vec<f32>,          // 127 * 3
    joint_prerotations: Vec<f32>,     // 127 * 4
    fk_children: Vec<u16>,            // 266
    fk_parents: Vec<u16>,             // 266
    fk_sizes: Vec<usize>,             // 4
    parameter_transform: Vec<f32>,    // 889 * 321
    parameter_transform_cols: usize,  // 321
    inverse_bind_pose: Vec<f32>,      // 127 * 8
    faces: Vec<u32>,                  // 36_874 * 3 indices into LOD1 (18,439)
    uv_split_faces: Vec<u32>,         // 36_874 * 3 indices into UV-split (19,455)
    uv_split_source: Vec<u32>,        // 19,455 GLB/TEXCOORD vertex → LOD1 source vertex
}

/// Result of one static evaluation.
#[derive(Clone, Debug)]
pub struct MhrStaticEvaluation {
    /// 18,439 vertices in metres, Y-up, official LOD1 order.
    pub vertices_m: Vec<Vec3>,
    /// 127 joint states `[tx,ty,tz,qx,qy,qz,qw,s]`, in the asset's centimetres
    /// (diagnostic; the transform roots are in cm).
    pub joint_states_cm: Vec<[f32; 8]>,
}

impl MhrStaticEvaluation {
    /// Number of vertices in this evaluation.
    #[must_use]
    pub fn vertex_count(&self) -> usize {
        self.vertices_m.len()
    }
}

#[derive(Debug)]
struct Npy {
    dtype: String,
    shape: Vec<usize>,
    data: Vec<u8>,
}

fn find_quoted_value(header: &str, key: &str) -> Option<String> {
    let key_pos = header.find(key)?;
    let after = &header[key_pos + key.len()..];
    let colon = after.find(':')?;
    let after = &after[colon + 1..];
    let trimmed = after.trim_start();
    let quote = trimmed.chars().next()?;
    if quote != '\'' && quote != '"' {
        return None;
    }
    let rest = &trimmed[quote.len_utf8()..];
    let end = rest.find(quote)?;
    Some(rest[..end].to_owned())
}

fn parse_npy_shape(header: &str) -> Option<Vec<usize>> {
    let at = header.find("shape")?;
    let open = header[at..].find('(')? + at;
    let close = header[open..].find(')')? + open;
    let inner = &header[open + 1..close];
    let mut shape = Vec::new();
    for part in inner.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        shape.push(part.parse::<usize>().ok()?);
    }
    Some(shape)
}

fn parse_npy(bytes: Vec<u8>) -> Result<Npy, String> {
    if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
        return Err("not an NPY file (bad magic)".to_owned());
    }
    let major = bytes[6];
    let (header_len, start): (usize, usize) = match major {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10),
        2 | 3 => {
            if bytes.len() < 12 {
                return Err("short NPY v2 header".to_owned());
            }
            (
                u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
                12,
            )
        }
        other => return Err(format!("unsupported NPY version {other}")),
    };
    let end = start
        .checked_add(header_len)
        .ok_or_else(|| "NPY header length overflow".to_owned())?;
    if end > bytes.len() {
        return Err("NPY header extends past the file".to_owned());
    }
    let header = std::str::from_utf8(&bytes[start..end])
        .map_err(|_| "NPY header is not UTF-8".to_owned())?;
    if header.contains("fortran_order") && header.contains("True") {
        return Err("Fortran-order NPY arrays are not supported".to_owned());
    }
    let dtype = find_quoted_value(header, "descr").ok_or_else(|| "NPY lacks descr".to_owned())?;
    let shape = parse_npy_shape(header).ok_or_else(|| "NPY lacks a shape".to_owned())?;
    Ok(Npy {
        dtype,
        shape,
        data: bytes[end..].to_vec(),
    })
}

fn take_f32(npy: Npy) -> Result<Vec<f32>, String> {
    if !npy.dtype.ends_with("f4") || npy.dtype.starts_with('>') {
        return Err(format!("expected little-endian f4, found {}", npy.dtype));
    }
    let count: usize = npy.shape.iter().product();
    if npy.data.len() != count * 4 {
        return Err(format!(
            "f32 array data length {} does not match shape {:?}",
            npy.data.len(),
            npy.shape
        ));
    }
    Ok(npy
        .data
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn take_i32(npy: Npy) -> Result<Vec<i32>, String> {
    if !npy.dtype.ends_with("i4") || npy.dtype.starts_with('>') {
        return Err(format!("expected little-endian i4, found {}", npy.dtype));
    }
    let count: usize = npy.shape.iter().product();
    if npy.data.len() != count * 4 {
        return Err("i32 array data length does not match shape".to_owned());
    }
    Ok(npy
        .data
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn take_i64(npy: Npy) -> Result<Vec<i64>, String> {
    if !npy.dtype.ends_with("i8") || npy.dtype.starts_with('>') {
        return Err(format!("expected little-endian i8, found {}", npy.dtype));
    }
    let count: usize = npy.shape.iter().product();
    if npy.data.len() != count * 8 {
        return Err("i64 array data length does not match shape".to_owned());
    }
    Ok(npy
        .data
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect())
}

fn read_npy(archive: &mut ZipArchive<File>, name: &str) -> Result<Npy, String> {
    let mut entry = archive
        .by_name(name)
        .map_err(|error| format!("npz entry `{name}`: {error}"))?;
    let mut bytes = Vec::with_capacity(entry.size() as usize);
    entry
        .read_to_end(&mut bytes)
        .map_err(|error| format!("read npz entry `{name}`: {error}"))?;
    parse_npy(bytes).map_err(|error| format!("parse `{name}`: {error}"))
}

fn expect_shape(npy: &Npy, expected: &[usize], name: &str) -> Result<(), String> {
    if npy.shape != expected {
        return Err(format!(
            "{name}: expected shape {expected:?}, found {:?}",
            npy.shape
        ));
    }
    Ok(())
}

fn open_npz(path: &Path) -> Result<ZipArchive<File>, String> {
    let file = File::open(path).map_err(|error| format!("open {}: {error}", path.display()))?;
    ZipArchive::new(file).map_err(|error| format!("read npz {}: {error}", path.display()))
}

impl MhrStaticModel {
    /// Loads the official v1.2.2 rig + LOD1 numeric arrays from local NPZ files.
    ///
    /// The files are not shipped; see the module docs for the source release.
    /// Required entries: `rig.npz` → `parameter_transform`, `joint_offsets`,
    /// `joint_prerotations`, `fk_indices`, `fk_sizes`, `inverse_bind_pose`;
    /// `lod1.npz` → `base_shape`, `shape_vectors`, `skin_indices`,
    /// `skin_weights`. The 664 MB `corrective_blendshapes` entry is not read.
    pub fn load(rig_npz: &Path, lod1_npz: &Path) -> Result<Self, String> {
        let mut rig = open_npz(rig_npz)?;
        let mut lod = open_npz(lod1_npz)?;

        let npy = read_npy(&mut lod, "base_shape.npy")?;
        expect_shape(&npy, &[MHR_STATIC_VERTEX_COUNT, 3], "base_shape")?;
        let base_shape = take_f32(npy)?;

        let npy = read_npy(&mut lod, "shape_vectors.npy")?;
        expect_shape(&npy, &[117, MHR_STATIC_VERTEX_COUNT, 3], "shape_vectors")?;
        let all_shape_vectors = take_f32(npy)?;
        let per_shape = MHR_STATIC_VERTEX_COUNT * 3;
        let identity_shape_vectors =
            all_shape_vectors[..MHR_STATIC_IDENTITY_COEFFICIENTS * per_shape].to_vec();

        let npy = read_npy(&mut lod, "skin_indices.npy")?;
        expect_shape(
            &npy,
            &[MHR_STATIC_VERTEX_COUNT, MHR_STATIC_SKIN_INFLUENCES],
            "skin_indices",
        )?;
        let skin_indices_i32 = take_i32(npy)?;
        let skin_indices: Vec<u16> = skin_indices_i32
            .into_iter()
            .map(|value| {
                u16::try_from(value).map_err(|_| format!("skin index {value} out of range"))
            })
            .collect::<Result<_, _>>()?;

        let npy = read_npy(&mut lod, "skin_weights.npy")?;
        expect_shape(
            &npy,
            &[MHR_STATIC_VERTEX_COUNT, MHR_STATIC_SKIN_INFLUENCES],
            "skin_weights",
        )?;
        let skin_weights = take_f32(npy)?;

        let npy = read_npy(&mut lod, "faces.npy")?;
        expect_shape(&npy, &[MHR_STATIC_TRIANGLE_COUNT, 3], "faces")?;
        let faces_i32 = take_i32(npy)?;
        let mut faces = Vec::with_capacity(faces_i32.len());
        for value in faces_i32 {
            if value < 0 || value as usize >= MHR_STATIC_VERTEX_COUNT {
                return Err(format!("face index {value} out of range"));
            }
            faces.push(value as u32);
        }
        let npy = read_npy(&mut lod, "texcoord_faces.npy")?;
        expect_shape(&npy, &[MHR_STATIC_TRIANGLE_COUNT, 3], "texcoord_faces")?;
        let uv_split_faces_i32 = take_i32(npy)?;
        let mut uv_split_faces = Vec::with_capacity(uv_split_faces_i32.len());
        for value in uv_split_faces_i32 {
            if value < 0 || value as usize >= MHR_STATIC_UV_SPLIT_VERTEX_COUNT {
                return Err(format!("texcoord face index {value} out of range"));
            }
            uv_split_faces.push(value as u32);
        }
        // `texcoord_faces[i][k]` is the texture/GLB-order vertex for the same
        // triangle corner as `faces[i][k]` (LOD1 order). Derive the exact
        // many-to-one UV-split map from those paired corners: a source vertex
        // at a UV seam appears as multiple adjacent GLB vertices.
        let mut uv_split_source = vec![u32::MAX; MHR_STATIC_UV_SPLIT_VERTEX_COUNT];
        for (&source, &glb) in faces.iter().zip(&uv_split_faces) {
            let slot = &mut uv_split_source[glb as usize];
            if *slot == u32::MAX {
                *slot = source;
            } else if *slot != source {
                return Err(format!(
                    "texcoord_faces maps GLB vertex {glb} to two LOD1 sources {slot} and {source}"
                ));
            }
        }
        if uv_split_source.contains(&u32::MAX) {
            return Err("texcoord_faces does not cover every UV-split vertex".to_owned());
        }

        let npy = read_npy(&mut rig, "joint_offsets.npy")?;
        expect_shape(&npy, &[MHR_STATIC_JOINT_COUNT, 3], "joint_offsets")?;
        let joint_offsets = take_f32(npy)?;

        let npy = read_npy(&mut rig, "joint_prerotations.npy")?;
        expect_shape(&npy, &[MHR_STATIC_JOINT_COUNT, 4], "joint_prerotations")?;
        let joint_prerotations = take_f32(npy)?;

        let npy = read_npy(&mut rig, "fk_indices.npy")?;
        expect_shape(&npy, &[2, FK_PAIR_COUNT], "fk_indices")?;
        let fk = take_i64(npy)?;
        let mut fk_children = Vec::with_capacity(FK_PAIR_COUNT);
        let mut fk_parents = Vec::with_capacity(FK_PAIR_COUNT);
        for i in 0..FK_PAIR_COUNT {
            fk_children.push(
                u16::try_from(fk[i])
                    .map_err(|_| format!("fk child index {} out of range", fk[i]))?,
            );
            fk_parents.push(
                u16::try_from(fk[FK_PAIR_COUNT + i])
                    .map_err(|_| format!("fk parent index {} out of range", fk[i]))?,
            );
        }

        let npy = read_npy(&mut rig, "fk_sizes.npy")?;
        expect_shape(&npy, &[4], "fk_sizes")?;
        let fk_sizes_i64 = take_i64(npy)?;
        let fk_sizes: Vec<usize> = fk_sizes_i64
            .into_iter()
            .map(|value| usize::try_from(value).map_err(|_| "negative fk size".to_owned()))
            .collect::<Result<_, _>>()?;
        if fk_sizes.iter().sum::<usize>() != FK_PAIR_COUNT {
            return Err("fk_sizes do not sum to 266".to_owned());
        }

        let npy = read_npy(&mut rig, "parameter_transform.npy")?;
        expect_shape(
            &npy,
            &[MHR_STATIC_JOINT_COUNT * PARAMETERS_PER_JOINT, 321],
            "parameter_transform",
        )?;
        let parameter_transform_cols = 321;
        let parameter_transform = take_f32(npy)?;

        let npy = read_npy(&mut rig, "inverse_bind_pose.npy")?;
        expect_shape(&npy, &[MHR_STATIC_JOINT_COUNT, 8], "inverse_bind_pose")?;
        let inverse_bind_pose = take_f32(npy)?;

        Ok(Self {
            base_shape,
            identity_shape_vectors,
            skin_indices,
            skin_weights,
            joint_offsets,
            joint_prerotations,
            fk_children,
            fk_parents,
            fk_sizes,
            parameter_transform,
            parameter_transform_cols,
            inverse_bind_pose,
            faces,
            uv_split_faces,
            uv_split_source,
        })
    }

    /// Number of vertices in the loaded LOD1 model (18,439).
    #[must_use]
    pub fn vertex_count(&self) -> usize {
        self.base_shape.len() / 3
    }

    /// Number of joints in the loaded rig (127).
    #[must_use]
    pub fn joint_count(&self) -> usize {
        self.joint_offsets.len() / 3
    }

    /// Triangle indices in official LOD1 order (36,874 × 3, indices into the
    /// 18,439 evaluated vertices). Ready for OBJ / preview triangle export.
    #[must_use]
    pub fn triangle_indices(&self) -> &[u32] {
        &self.faces
    }

    /// Triangle indices in UV-split GLB order (36,874 × 3, indices into the
    /// 19,455 `expand_vertices_to_uv_split` vertices).
    #[must_use]
    pub fn uv_split_triangle_indices(&self) -> &[u32] {
        &self.uv_split_faces
    }

    /// For each UV-split (GLB/TEXCOORD_0 order) vertex, the LOD1 source vertex
    /// it copies. Derived from the official `faces` and `texcoord_faces` NPY
    /// arrays at load time; 1,016 seam copies map onto 1,003 source vertices.
    #[must_use]
    pub fn uv_split_source_indices(&self) -> &[u32] {
        &self.uv_split_source
    }

    /// Expands 18,439 LOD1-order vertices to the 19,455 UV-split GLB vertex
    /// order used by the Studio preview's base mesh and `TEXCOORD_0`.
    pub fn expand_vertices_to_uv_split(&self, vertices_m: &[Vec3]) -> Result<Vec<Vec3>, String> {
        if vertices_m.len() != MHR_STATIC_VERTEX_COUNT {
            return Err(format!(
                "expected {MHR_STATIC_VERTEX_COUNT} vertices, got {}",
                vertices_m.len()
            ));
        }
        Ok(self
            .uv_split_source
            .iter()
            .map(|&source| vertices_m[source as usize])
            .collect())
    }

    /// Evaluates MHR's rest path for one identity-45 / model-parameters-204 pair.
    ///
    /// `model_parameters[0..136]` are accepted (the parameter transform is
    /// linear) but pose correctives are not evaluated; the A2 mapping leaves
    /// pose at zero. Returns metres (`×0.01`) and joint states in cm.
    pub fn evaluate(
        &self,
        identity_coefficients: &[f32],
        model_parameters: &[f32],
    ) -> Result<MhrStaticEvaluation, String> {
        if identity_coefficients.len() != MHR_STATIC_IDENTITY_COEFFICIENTS {
            return Err(format!(
                "expected {MHR_STATIC_IDENTITY_COEFFICIENTS} identity coefficients, got {}",
                identity_coefficients.len()
            ));
        }
        if model_parameters.len() != MHR_STATIC_MODEL_PARAMETERS {
            return Err(format!(
                "expected {MHR_STATIC_MODEL_PARAMETERS} model parameters, got {}",
                model_parameters.len()
            ));
        }
        if identity_coefficients.iter().any(|v| !v.is_finite())
            || model_parameters.iter().any(|v| !v.is_finite())
        {
            return Err("non-finite identity or model parameter".to_owned());
        }

        let vertex_count = MHR_STATIC_VERTEX_COUNT;
        let mut rest = self.base_shape.clone();
        for (i, &coefficient) in identity_coefficients.iter().enumerate() {
            if coefficient == 0.0 {
                continue;
            }
            let start = i * vertex_count * 3;
            let vectors = &self.identity_shape_vectors[start..start + vertex_count * 3];
            for (dst, value) in rest.iter_mut().zip(vectors) {
                *dst += coefficient * *value;
            }
        }

        // parameter_transform (889 x 321) * [model_parameters(204), 0; 0; 0].
        // The MHR forward pass zero-pads identity+expression into the transform.
        let rows = MHR_STATIC_JOINT_COUNT * PARAMETERS_PER_JOINT;
        let cols = self.parameter_transform_cols;
        let mut joint_parameters = vec![0.0_f32; rows];
        for (row, out) in joint_parameters.iter_mut().enumerate() {
            let base = row * cols;
            let mut sum = 0.0_f32;
            for (col, parameter) in model_parameters.iter().enumerate() {
                sum += self.parameter_transform[base + col] * *parameter;
            }
            *out = sum;
        }

        let mut states = vec![[0.0_f32; 8]; MHR_STATIC_JOINT_COUNT];
        for (j, state) in states.iter_mut().enumerate() {
            let p = &joint_parameters[j * PARAMETERS_PER_JOINT..j * PARAMETERS_PER_JOINT + 7];
            let off = &self.joint_offsets[j * 3..j * 3 + 3];
            let pre = &self.joint_prerotations[j * 4..j * 4 + 4];
            state[0] = p[0] + off[0];
            state[1] = p[1] + off[1];
            state[2] = p[2] + off[2];
            let euler = euler_xyz_to_quat([p[3], p[4], p[5]]);
            let q = quaternion_multiply([pre[0], pre[1], pre[2], pre[3]], euler);
            state[3] = q[0];
            state[4] = q[1];
            state[5] = q[2];
            state[6] = q[3];
            state[7] = 2.0_f32.powf(p[6]);
        }

        let mut cursor = 0usize;
        for &size in &self.fk_sizes {
            for k in 0..size {
                let child = self.fk_children[cursor + k] as usize;
                let parent = self.fk_parents[cursor + k] as usize;
                if child >= MHR_STATIC_JOINT_COUNT || parent >= MHR_STATIC_JOINT_COUNT {
                    return Err("FK joint index out of range".to_owned());
                }
                let combined = state_multiply(states[parent], states[child]);
                states[child] = combined;
            }
            cursor += size;
        }

        let mut joint_skin = vec![[0.0_f32; 8]; MHR_STATIC_JOINT_COUNT];
        for j in 0..MHR_STATIC_JOINT_COUNT {
            let ibp = &self.inverse_bind_pose[j * 8..j * 8 + 8];
            joint_skin[j] = state_multiply(
                states[j],
                [
                    ibp[0], ibp[1], ibp[2], ibp[3], ibp[4], ibp[5], ibp[6], ibp[7],
                ],
            );
        }

        let mut vertices_m = Vec::with_capacity(vertex_count);
        for v in 0..vertex_count {
            let p = [rest[v * 3], rest[v * 3 + 1], rest[v * 3 + 2]];
            let mut out = [0.0_f32; 3];
            for k in 0..MHR_STATIC_SKIN_INFLUENCES {
                let weight = self.skin_weights[v * MHR_STATIC_SKIN_INFLUENCES + k];
                if weight <= 1.0e-5 {
                    continue;
                }
                let joint = self.skin_indices[v * MHR_STATIC_SKIN_INFLUENCES + k] as usize;
                let transformed = transform_point(joint_skin[joint], p);
                out[0] += weight * transformed[0];
                out[1] += weight * transformed[1];
                out[2] += weight * transformed[2];
            }
            vertices_m.push(Vec3::new(out[0] * 0.01, out[1] * 0.01, out[2] * 0.01));
        }

        Ok(MhrStaticEvaluation {
            vertices_m,
            joint_states_cm: states,
        })
    }

    /// Convenience: identity-45 + the 68 skeleton parameters
    /// (`model_parameters[136..204]`), pose zero.
    pub fn evaluate_identity_skeleton(
        &self,
        identity_coefficients: &[f32],
        skeleton68: &[f32],
    ) -> Result<MhrStaticEvaluation, String> {
        if skeleton68.len() != MHR_STATIC_SKELETON_COUNT {
            return Err(format!(
                "expected {MHR_STATIC_SKELETON_COUNT} skeleton parameters, got {}",
                skeleton68.len()
            ));
        }
        let mut model_parameters = [0.0_f32; MHR_STATIC_MODEL_PARAMETERS];
        model_parameters[MHR_STATIC_SKELETON_START..].copy_from_slice(skeleton68);
        self.evaluate(identity_coefficients, &model_parameters)
    }

    /// Convenience: evaluate a [`HumanoitMhrMapping`] directly.
    pub fn evaluate_mapping(
        &self,
        mapping: &HumanoitMhrMapping,
    ) -> Result<MhrStaticEvaluation, String> {
        self.evaluate(&mapping.identity_coefficients, &mapping.model_parameters)
    }
}

#[inline]
fn quaternion_multiply(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]
}

#[inline]
fn rotate(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    let norm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    let inv = 1.0 / norm.max(1.0e-12);
    let q = [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv];
    let axis = [q[0], q[1], q[2]];
    let c = [
        axis[1] * v[2] - axis[2] * v[1],
        axis[2] * v[0] - axis[0] * v[2],
        axis[0] * v[1] - axis[1] * v[0],
    ];
    let cc = [
        axis[1] * c[2] - axis[2] * c[1],
        axis[2] * c[0] - axis[0] * c[2],
        axis[0] * c[1] - axis[1] * c[0],
    ];
    [
        v[0] + 2.0 * (q[3] * c[0] + cc[0]),
        v[1] + 2.0 * (q[3] * c[1] + cc[1]),
        v[2] + 2.0 * (q[3] * c[2] + cc[2]),
    ]
}

#[inline]
fn euler_xyz_to_quat(e: [f32; 3]) -> [f32; 4] {
    let (roll, pitch, yaw) = (e[0], e[1], e[2]);
    let (cy, sy) = ((yaw * 0.5).cos(), (yaw * 0.5).sin());
    let (cp, sp) = ((pitch * 0.5).cos(), (pitch * 0.5).sin());
    let (cr, sr) = ((roll * 0.5).cos(), (roll * 0.5).sin());
    [
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    ]
}

#[inline]
fn state_multiply(a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
    let rotated = rotate([a[3], a[4], a[5], a[6]], [b[0], b[1], b[2]]);
    let q = quaternion_multiply([a[3], a[4], a[5], a[6]], [b[3], b[4], b[5], b[6]]);
    [
        a[0] + a[7] * rotated[0],
        a[1] + a[7] * rotated[1],
        a[2] + a[7] * rotated[2],
        q[0],
        q[1],
        q[2],
        q[3],
        a[7] * b[7],
    ]
}

#[inline]
fn transform_point(state: [f32; 8], point_cm: [f32; 3]) -> [f32; 3] {
    let scaled = [
        state[7] * point_cm[0],
        state[7] * point_cm[1],
        state[7] * point_cm[2],
    ];
    let rotated = rotate([state[3], state[4], state[5], state[6]], scaled);
    [
        state[0] + rotated[0],
        state[1] + rotated[1],
        state[2] + rotated[2],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn npy_header_parser_reads_shape_and_dtype() {
        let header = "{'descr': '<f4', 'fortran_order': False, 'shape': (18439, 3), }";
        assert_eq!(parse_npy_shape(header).unwrap(), vec![18439, 3]);
        assert_eq!(find_quoted_value(header, "descr").unwrap(), "<f4");
        assert!(parse_npy_shape("{'shape': (7,), }").unwrap() == vec![7]);
    }

    #[test]
    fn quaternion_math_matches_identity_and_a_known_rotation() {
        let id = euler_xyz_to_quat([0.0, 0.0, 0.0]);
        assert_eq!(id, [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(quaternion_multiply(id, id), id);
        // A positive yaw of +90 degrees sends +X to +Y for this XYZ convention.
        let q = euler_xyz_to_quat([0.0, 0.0, std::f32::consts::FRAC_PI_2]);
        let r = rotate(q, [1.0, 0.0, 0.0]);
        assert!(r[0].abs() < 1e-5 && (r[1] - 1.0).abs() < 1e-5 && r[2].abs() < 1e-5);
        let q_inverse = [-q[0], -q[1], -q[2], q[3]];
        let back = rotate(q_inverse, r);
        assert!((back[0] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn state_multiply_composes_translation_scale_rotation() {
        let a = [1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0, 2.0];
        let b = [4.0, 5.0, 6.0, 0.0, 0.0, 0.0, 1.0, 3.0];
        let c = state_multiply(a, b);
        assert_eq!([c[0], c[1], c[2]], [9.0, 12.0, 15.0]);
        assert_eq!(c[7], 6.0);
        let p = transform_point(c, [1.0, 0.0, 0.0]);
        assert_eq!(p, [15.0, 12.0, 15.0]);
    }

    #[test]
    fn take_f32_rejects_wrong_dtype_and_wrong_length() {
        let bad = Npy {
            dtype: "<i4".to_owned(),
            shape: vec![1],
            data: vec![0; 4],
        };
        assert!(take_f32(bad).is_err());
        let short = Npy {
            dtype: "<f4".to_owned(),
            shape: vec![2],
            data: vec![0; 4],
        };
        assert!(take_f32(short).is_err());
    }
}
