// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Canonical `DnaV28Character` evaluate/skin consumer for the Studio preview.
//!
//! This is a bounded production path (not an example): the official MC Tina
//! DNA 2.8 face fixture is loaded into the owned
//! [`foreplay_persona::dna_v28_runtime::DnaV28Character`], evaluated with
//! [`DnaV28Character::evaluate`] and skinned with [`DnaV28Character::skin`],
//! assembled into a render-ready clay mesh in the repository's preview basis,
//! and rendered by the existing `foreplay-render` Persona offscreen path.
//!
//! The older Studio previews evaluate MHR body-controls / Humanoit macro
//! states; this is the DnaV28 v2.8 runtime consumer the G3-3 audit asked for.
//! The legacy 263→808 `PersonaRigSolver` stays separately labelled: its
//! `DnaReader` cannot decode the MC Tina DNA streams (see the docs).

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use bevy_math::{Vec2, Vec3};
use foreplay_persona::dna_v28::DnaV28Document;
use foreplay_persona::dna_v28_eval::{DnaV28Evaluation, DnaV28Evaluator};
use foreplay_persona::dna_v28_runtime::DnaV28Character;
use foreplay_persona::dna_v28_skin::{DnaV28SkinnedGeometry, skin_dna_v28, to_preview_meters};
use foreplay_persona::{PersonaLodTier, SkinComplexionParams};
use foreplay_render::{PersonaGpuFrameDispatch, PersonaMeshInput, WgpuRenderDevice};

/// Environment override for the official MC Tina face DNA 2.8 path.
pub const MC_TINA_FACE_DNA_ENV: &str = "FOREPLAY_MC_TINA_FACE_DNA";
/// Environment override for the official MC Tina body DNA 2.8 path.
pub const MC_TINA_BODY_DNA_ENV: &str = "FOREPLAY_MC_TINA_BODY_DNA";

/// Byte length of the official extracted MC Tina face DNA 2.8 fixture.
pub const MC_TINA_FACE_DNA_BYTES: usize = 11_046_526;
/// Byte length of the official extracted MC Tina body DNA 2.8 fixture.
pub const MC_TINA_BODY_DNA_BYTES: usize = 4_563_067;

/// Official MC Tina face LOD0 position count.
pub const MC_TINA_FACE_LOD0_POSITIONS: usize = 33_845;
/// Official MC Tina face LOD0 mesh count.
pub const MC_TINA_FACE_LOD0_MESHES: usize = 9;
/// Official MC Tina body LOD0 position count.
pub const MC_TINA_BODY_LOD0_POSITIONS: usize = 30_455;

/// The two official extracted MC Tina DNA 2.8 fixture paths.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct McTinaDnaFixture {
    pub face: PathBuf,
    pub body: PathBuf,
}

/// Locates the official extracted MC Tina DNA fixture.
///
/// Order: `FOREPLAY_MC_TINA_FACE_DNA` / `FOREPLAY_MC_TINA_BODY_DNA`, then the
/// workspace-adjacent `port_mounts/persona-mc-tina-dna/`
/// `SKM_Face_DNA.dna` + `SKM_NewMetaHumanCharacter_BodyMesh_DNA.dna` pair.
/// The fixture is git-ignored evidence and is never shipped.
#[must_use]
pub fn locate_mc_tina_dna_fixture() -> Option<McTinaDnaFixture> {
    let fallback = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/persona-mc-tina-dna")
        .join("SKM_Face_DNA.dna");
    let face = std::env::var_os(MC_TINA_FACE_DNA_ENV)
        .map(PathBuf::from)
        .filter(|path| path.is_file())
        .or_else(|| fallback.is_file().then_some(fallback))?;
    let default_body = face
        .parent()
        .map(|parent| parent.join("SKM_NewMetaHumanCharacter_BodyMesh_DNA.dna"))?;
    let body = std::env::var_os(MC_TINA_BODY_DNA_ENV)
        .map(PathBuf::from)
        .filter(|path| path.is_file())
        .or_else(|| default_body.is_file().then_some(default_body))?;
    Some(McTinaDnaFixture { face, body })
}

/// Reads a DNA 2.8 stream into the owned [`DnaV28Character`] runtime adapter.
pub fn load_dna_v28_character(path: impl AsRef<Path>) -> Result<DnaV28Character, String> {
    let path = path.as_ref();
    let bytes =
        fs::read(path).map_err(|error| format!("read DNA '{}': {error}", path.display()))?;
    DnaV28Character::from_bytes(&bytes)
        .map_err(|error| format!("decode DNA 2.8 '{}': {error}", path.display()))
}

/// Reads the official MC Tina face DNA 2.8 into the owned runtime character.
pub fn load_mc_tina_face_character() -> Result<DnaV28Character, String> {
    let fixture = locate_mc_tina_dna_fixture().ok_or_else(|| {
        format!(
            "official MC Tina DNA fixture not found: set {MC_TINA_FACE_DNA_ENV} to \
             SKM_Face_DNA.dna (and optionally {MC_TINA_BODY_DNA_ENV}) or restore \
             port_mounts/persona-mc-tina-dna/SKM_Face_DNA.dna"
        )
    })?;
    load_dna_v28_character(&fixture.face)
}

/// One evaluated and skinned `DnaV28Character` preview frame.
///
/// `positions` / `uvs` / `indices` are in the Studio-renderable layout-vertex
/// order (all LOD meshes concatenated, preview metres, `-X` mirror / ×0.01
/// applied by `to_preview_meters`). `moved_vertices` / `max_displacement_m`
/// compare against the zero-raw evaluation skin.
#[derive(Clone, Debug)]
pub struct DnaV28PreviewFrame {
    pub lod: u16,
    pub mesh_count: usize,
    /// Sum of unique DNA positions across the LOD meshes.
    pub position_count: usize,
    /// Render-layout vertex count (sum of vertex_layouts).
    pub layout_vertex_count: usize,
    pub triangle_count: usize,
    pub raw_control_count: usize,
    pub joint_output_count: usize,
    pub nonzero_joint_outputs: usize,
    pub psd_count: usize,
    pub nonzero_psd_values: usize,
    pub moved_vertices: usize,
    pub max_displacement_m: f32,
    pub bounds_min_m: [f32; 3],
    pub bounds_max_m: [f32; 3],
    pub positions: Vec<Vec3>,
    pub uvs: Vec<Vec2>,
    pub indices: Vec<u32>,
}

impl DnaV28PreviewFrame {
    /// Fraction (0..=1) of layout vertices moved from the zero-raw skin.
    #[must_use]
    pub fn moved_fraction(&self) -> f32 {
        if self.layout_vertex_count == 0 {
            0.0
        } else {
            self.moved_vertices as f32 / self.layout_vertex_count as f32
        }
    }

    /// Bigger per-vertex displacement in millimetres.
    #[must_use]
    pub fn max_displacement_mm(&self) -> f32 {
        self.max_displacement_m * 1000.0
    }
}

/// Evaluates and skins `raw_controls` at `lod` through the owned
/// [`DnaV28Character`] and assembles the render-ready Studio frame.
///
/// The evaluation is read from `character.evaluate(raw, lod)`; geometry comes
/// from `character.skin(raw, lod)`; the movement baseline is the all-zero raw
/// evaluation skinned through `character.skin`. This is the canonical v2.8
/// path, not the legacy 263→808 `PersonaRigSolver`.
pub fn evaluate_dna_v28_preview(
    character: &DnaV28Character,
    raw_controls: &[f32],
    lod: u16,
) -> Result<DnaV28PreviewFrame, String> {
    let document = character.document();
    let evaluation = character
        .evaluate(raw_controls, lod)
        .map_err(|error| format!("DnaV28Character::evaluate: {error}"))?;
    let posed = character
        .skin(raw_controls, lod)
        .map_err(|error| format!("DnaV28Character::skin: {error}"))?;
    let neutral_raw = vec![0.0_f32; raw_controls.len()];
    let neutral = character
        .skin(&neutral_raw, lod)
        .map_err(|error| format!("DnaV28Character::skin neutral: {error}"))?;
    assemble_preview_frame(
        document,
        &evaluation,
        &posed,
        &neutral,
        lod,
        raw_controls.len(),
    )
}

fn assemble_preview_frame(
    document: &DnaV28Document,
    evaluation: &DnaV28Evaluation,
    posed: &DnaV28SkinnedGeometry,
    neutral: &DnaV28SkinnedGeometry,
    lod: u16,
    raw_control_count: usize,
) -> Result<DnaV28PreviewFrame, String> {
    if posed.lod != lod || neutral.lod != lod {
        return Err(format!(
            "DnaV28 skin LOD mismatch: posed {} / neutral {} (requested {lod})",
            posed.lod, neutral.lod
        ));
    }
    let geometry = document
        .geometry
        .as_ref()
        .ok_or_else(|| "DNA 2.8 document has no geometry layer".to_string())?;
    if posed.meshes.len() != neutral.meshes.len() {
        return Err(format!(
            "posed skin has {} meshes, neutral skin has {}",
            posed.meshes.len(),
            neutral.meshes.len()
        ));
    }
    let mut positions: Vec<Vec3> = Vec::new();
    let mut uvs: Vec<Vec2> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    let mut moved_vertices = 0usize;
    let mut max_displacement_m = 0.0f32;
    let mut bounds_min = Vec3::splat(f32::INFINITY);
    let mut bounds_max = Vec3::splat(f32::NEG_INFINITY);
    let mut position_count = 0usize;

    for (posed_mesh, neutral_mesh) in posed.meshes.iter().zip(&neutral.meshes) {
        if posed_mesh.mesh_index != neutral_mesh.mesh_index {
            return Err(format!(
                "skin mesh order mismatch: posed {} vs neutral {}",
                posed_mesh.mesh_index, neutral_mesh.mesh_index
            ));
        }
        let mesh_index = usize::from(posed_mesh.mesh_index);
        let mesh = geometry
            .meshes
            .get(mesh_index)
            .ok_or_else(|| format!("skin references missing LOD mesh {mesh_index}"))?;
        let posed_m = to_preview_meters(document, &posed_mesh.positions);
        let neutral_m = to_preview_meters(document, &neutral_mesh.positions);
        position_count += posed_m.len();
        let base = positions.len();
        for (layout_index, layout) in mesh.vertex_layouts.iter().enumerate() {
            let position_index = layout.position_index as usize;
            let position = *posed_m.get(position_index).ok_or_else(|| {
                format!("mesh {mesh_index} layout {layout_index} position out of range")
            })?;
            let neutral_position = *neutral_m
                .get(position_index)
                .ok_or_else(|| format!("mesh {mesh_index} neutral layout position out of range"))?;
            let vertex = Vec3::from_array(position);
            positions.push(vertex);
            uvs.push(Vec2::new(
                mesh.texture_coordinates
                    .get(layout.texture_coordinate_index as usize)
                    .map_or(0.0, |uv| uv[0]),
                1.0 - mesh
                    .texture_coordinates
                    .get(layout.texture_coordinate_index as usize)
                    .map_or(0.0, |uv| uv[1]),
            ));
            let displacement = vertex.distance(Vec3::from_array(neutral_position));
            if displacement > 1.0e-9 {
                moved_vertices += 1;
            }
            max_displacement_m = max_displacement_m.max(displacement);
            bounds_min = bounds_min.min(vertex);
            bounds_max = bounds_max.max(vertex);
        }
        // Appended after the layout loop so the base offset is known.
        let _ = base;
        for face in &mesh.faces {
            let Some((&first, rest)) = face.layout_indices.split_first() else {
                continue;
            };
            for edge in rest.windows(2) {
                indices.extend([first, edge[0], edge[1]]);
            }
        }
        if !mesh.faces.is_empty() {
            // Global winding alignment exactly like the DCC preview adapter:
            // compare triangle winding with the decoded (rest) vertex normals.
            let mut alignment = 0_i64;
            for face in &mesh.faces {
                let Some((&first, rest)) = face.layout_indices.split_first() else {
                    continue;
                };
                for edge in rest.windows(2) {
                    let triangle = [first, edge[0], edge[1]];
                    let candidates =
                        triangle.map(|index| positions.get(base + index as usize).copied());
                    let (Some(a), Some(b), Some(c)) = (candidates[0], candidates[1], candidates[2])
                    else {
                        continue;
                    };
                    let authored = triangle
                        .iter()
                        .filter_map(|&index| {
                            mesh.normals
                                .get(mesh.vertex_layouts.get(index as usize)?.normal_index as usize)
                        })
                        .map(|normal| Vec3::from_array(*normal))
                        .sum::<Vec3>();
                    let agreement = (b - a).cross(c - a).dot(authored);
                    if agreement.abs() > 1.0e-12 {
                        alignment += if agreement > 0.0 { 1 } else { -1 };
                    }
                }
            }
            if alignment < 0 {
                for triangle in indices.chunks_exact_mut(3) {
                    triangle.swap(1, 2);
                }
            }
        }
    }
    let mesh_count = posed.meshes.len();
    let joint_outputs = evaluation.joint_outputs.as_deref().unwrap_or(&[]);
    let nonzero_joint_outputs = joint_outputs
        .iter()
        .filter(|value| value.abs() > 1.0e-6)
        .count();
    let nonzero_psd_values = evaluation
        .psd_values
        .iter()
        .filter(|value| value.abs() > 1.0e-6)
        .count();
    Ok(DnaV28PreviewFrame {
        lod,
        mesh_count,
        position_count,
        layout_vertex_count: positions.len(),
        triangle_count: indices.len() / 3,
        raw_control_count,
        joint_output_count: joint_outputs.len(),
        nonzero_joint_outputs,
        psd_count: evaluation.psd_values.len(),
        nonzero_psd_values,
        moved_vertices,
        max_displacement_m,
        bounds_min_m: bounds_min.to_array(),
        bounds_max_m: bounds_max.to_array(),
        positions,
        uvs,
        indices,
    })
}

/// Compares the owned-character path with the pre-existing direct
/// `DnaV28Evaluator` + `skin_dna_v28` path on the same document and input.
#[derive(Clone, Debug, PartialEq)]
pub struct DnaV28DirectParity {
    pub joint_output_values: usize,
    pub max_joint_output_delta: f32,
    pub vertex_count: usize,
    pub max_position_delta_m: f32,
    pub mean_position_delta_m: f32,
    pub differing_positions: usize,
}

/// Runs the direct `DnaV28Evaluator` + `skin_dna_v28` path and compares it
/// with `character.evaluate/skin` on the same raw controls and LOD.
pub fn compare_dna_v28_character_to_direct(
    character: &DnaV28Character,
    raw_controls: &[f32],
    lod: u16,
) -> Result<DnaV28DirectParity, String> {
    let evaluation = character
        .evaluate(raw_controls, lod)
        .map_err(|error| format!("DnaV28Character::evaluate: {error}"))?;
    let character_skin = character
        .skin(raw_controls, lod)
        .map_err(|error| format!("DnaV28Character::skin: {error}"))?;
    let evaluator = DnaV28Evaluator::new(character.document())
        .map_err(|error| format!("DnaV28Evaluator::new: {error}"))?;
    let direct_evaluation = evaluator
        .evaluate_lod(raw_controls, lod)
        .map_err(|error| format!("DnaV28Evaluator::evaluate_lod: {error}"))?;
    let direct_skin = skin_dna_v28(character.document(), Some(&direct_evaluation), lod)
        .map_err(|error| format!("skin_dna_v28: {error}"))?;

    let direct_joint = direct_evaluation.joint_outputs.as_deref().unwrap_or(&[]);
    let character_joint = evaluation.joint_outputs.as_deref().unwrap_or(&[]);
    let joint_output_values = character_joint.len().max(direct_joint.len());
    let max_joint_output_delta = character_joint
        .iter()
        .zip(direct_joint)
        .map(|(left, right)| (left - right).abs())
        .fold(0.0_f32, f32::max);
    let mut vertex_count = 0usize;
    let mut max_position_delta_m = 0.0f32;
    let mut sum_position_delta_m = 0.0_f64;
    let mut differing_positions = 0usize;
    for (left_mesh, right_mesh) in character_skin.meshes.iter().zip(&direct_skin.meshes) {
        for (left, right) in left_mesh.positions.iter().zip(&right_mesh.positions) {
            let delta = (Vec3::from_array(*left) - Vec3::from_array(*right)).length();
            vertex_count += 1;
            max_position_delta_m = max_position_delta_m.max(delta);
            sum_position_delta_m += f64::from(delta);
            if delta > 1.0e-9 {
                differing_positions += 1;
            }
        }
    }
    Ok(DnaV28DirectParity {
        joint_output_values,
        max_joint_output_delta,
        vertex_count,
        max_position_delta_m,
        mean_position_delta_m: if vertex_count == 0 {
            0.0
        } else {
            (sum_position_delta_m / vertex_count as f64) as f32
        },
        differing_positions,
    })
}

/// Metrics of the legacy 263→808 `PersonaRigOutput` interop projection of a
/// DnaV28 evaluation (the legacy interchange type, not a legacy evaluation).
#[derive(Clone, Debug, PartialEq)]
pub struct DnaV28LegacyOutputMetrics {
    pub psd_values: usize,
    pub joint_deltas: usize,
    pub blendshape_weights: usize,
    pub nonzero_joint_deltas: usize,
}

/// Projects the DnaV28 evaluation into the legacy `PersonaRigOutput` layout
/// via `DnaV28Character::evaluate_persona_output` and reports its dimensions.
pub fn legacy_output_metrics(
    character: &DnaV28Character,
    raw_controls: &[f32],
    lod: u16,
) -> Result<DnaV28LegacyOutputMetrics, String> {
    let output = character
        .evaluate_persona_output(raw_controls, lod)
        .map_err(|error| format!("DnaV28Character::evaluate_persona_output: {error}"))?;
    let nonzero_joint_deltas = output
        .joint_deltas
        .iter()
        .filter(|delta| {
            delta.tx != 0.0
                || delta.ty != 0.0
                || delta.tz != 0.0
                || delta.rx != 0.0
                || delta.ry != 0.0
                || delta.rz != 0.0
                || delta.sx != 0.0
                || delta.sy != 0.0
                || delta.sz != 0.0
        })
        .count();
    Ok(DnaV28LegacyOutputMetrics {
        psd_values: output.psd_values.len(),
        joint_deltas: output.joint_deltas.len(),
        blendshape_weights: output.blendshape_weights.len(),
        nonzero_joint_deltas,
    })
}

/// Renders a DnaV28 preview frame through the existing Persona offscreen
/// renderer (clay, no textures), returning RGBA8.
pub fn render_dna_v28_preview_rgba(
    frame: &DnaV28PreviewFrame,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 || width > 4096 || height > 4096 {
        return Err(format!(
            "DnaV28 preview render size {width}x{height} is outside 1..=4096"
        ));
    }
    if frame.positions.len() != frame.layout_vertex_count {
        return Err(format!(
            "DnaV28 preview has {} positions for {} layout vertices",
            frame.positions.len(),
            frame.layout_vertex_count
        ));
    }
    let normals = crate::super_persona_preview::recompute_normals(&frame.positions, &frame.indices);
    let dispatch = PersonaGpuFrameDispatch::from_persona(
        &SkinComplexionParams::default(),
        PersonaLodTier::HeroLod0,
        &[],
        &[],
    );
    let mesh = PersonaMeshInput {
        positions: &frame.positions,
        normals: &normals,
        uvs: &frame.uvs,
        indices: &frame.indices,
        albedo_rgba: None,
        normal_rgba: None,
        srmf_rgba: None,
        authored_skin: None,
    };
    static GPU: OnceLock<WgpuRenderDevice> = OnceLock::new();
    let device = GPU.get_or_init(WgpuRenderDevice::new_or_fallback);
    let rgba = device.render_persona_mesh_offscreen_rgba(&dispatch, &mesh, width, height)?;
    let expected = width as usize * height as usize * 4;
    if rgba.len() != expected {
        return Err(format!(
            "DnaV28 preview renderer returned {} RGBA bytes, expected {expected}",
            rgba.len()
        ));
    }
    Ok(rgba)
}

/// Convenience: evaluate the official MC Tina face at LOD0 with neutral raw
/// controls and render a square clay preview.
pub fn render_official_mc_tina_face_acceptance(
    width: u32,
    height: u32,
) -> Result<(DnaV28PreviewFrame, Vec<u8>), String> {
    let character = load_mc_tina_face_character()?;
    let raw = vec![0.0_f32; character.document().definition.raw_control_names.len()];
    let frame = evaluate_dna_v28_preview(&character, &raw, 0)?;
    let rgba = render_dna_v28_preview_rgba(&frame, width, height)?;
    Ok((frame, rgba))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture_or_skip() -> Option<McTinaDnaFixture> {
        match locate_mc_tina_dna_fixture() {
            Some(fixture) => Some(fixture),
            None => {
                eprintln!(
                    "skipping official MC Tina DnaV28 preview test: set {MC_TINA_FACE_DNA_ENV} to \
                     SKM_Face_DNA.dna and {MC_TINA_BODY_DNA_ENV} to the body DNA (or restore \
                     port_mounts/persona-mc-tina-dna/)"
                );
                None
            }
        }
    }

    fn jaw_open_raw(character: &DnaV28Character) -> Vec<f32> {
        let mut raw = vec![0.0; character.document().definition.raw_control_names.len()];
        let index = character
            .document()
            .definition
            .raw_control_names
            .iter()
            .position(|name| name == "CTRL_expressions.jawOpen")
            .expect("jawOpen raw control");
        raw[index] = 1.0;
        raw
    }

    #[test]
    fn official_mc_tina_face_dna_v28_character_evaluate_skin_preview_metrics() {
        let Some(fixture) = fixture_or_skip() else {
            return;
        };
        let face = load_dna_v28_character(&fixture.face).unwrap();
        assert_eq!(face.document().version, [2, 8]);
        assert_eq!(face.document().definition.raw_control_names.len(), 263);
        let raw = vec![0.0_f32; 263];
        let neutral = evaluate_dna_v28_preview(&face, &raw, 0).unwrap();
        assert_eq!(neutral.lod, 0);
        assert_eq!(neutral.mesh_count, MC_TINA_FACE_LOD0_MESHES);
        assert_eq!(neutral.position_count, MC_TINA_FACE_LOD0_POSITIONS);
        assert_eq!(neutral.layout_vertex_count, neutral.positions.len());
        assert_eq!(neutral.layout_vertex_count, neutral.uvs.len());
        assert!(neutral.triangle_count > 0);
        assert_eq!(neutral.joint_output_count, 870 * 9);
        assert_eq!(neutral.moved_vertices, 0);
        assert_eq!(neutral.max_displacement_m, 0.0);
        assert!(neutral.bounds_min_m[1] < neutral.bounds_max_m[1]);

        let raw = jaw_open_raw(&face);
        let jaw = evaluate_dna_v28_preview(&face, &raw, 0).unwrap();
        assert_eq!(jaw.mesh_count, 9);
        assert_eq!(jaw.position_count, 33_845);
        assert!(jaw.moved_vertices > 0, "jawOpen must move the face skin");
        assert!(jaw.max_displacement_m > 0.0);
        assert!(jaw.moved_vertices < jaw.layout_vertex_count);
        assert!(jaw.nonzero_joint_outputs > 0);
    }

    #[test]
    fn dna_v28_character_preview_matches_direct_evaluator_and_legacy_output_shape() {
        let Some(fixture) = fixture_or_skip() else {
            return;
        };
        let face = load_dna_v28_character(&fixture.face).unwrap();
        let raw = jaw_open_raw(&face);
        let parity = compare_dna_v28_character_to_direct(&face, &raw, 0).unwrap();
        assert_eq!(parity.joint_output_values, 870 * 9);
        assert_eq!(parity.max_joint_output_delta, 0.0);
        assert_eq!(parity.vertex_count, 33_845);
        assert_eq!(parity.max_position_delta_m, 0.0);
        assert_eq!(parity.mean_position_delta_m, 0.0);
        assert_eq!(parity.differing_positions, 0);

        let legacy = legacy_output_metrics(&face, &raw, 0).unwrap();
        assert_eq!(legacy.psd_values, 808);
        assert_eq!(legacy.joint_deltas, 870);
        assert_eq!(legacy.blendshape_weights, 0);
        assert!(legacy.nonzero_joint_deltas > 0);

        // The authoring-DNA 2.5 / runtime 2.8 streams are not legacy DnaReader
        // streams: the old 263->808 rig solver cannot be built from either.
        for path in [&fixture.face, &fixture.body] {
            let bytes = fs::read(path).unwrap();
            let mut reader = foreplay_persona::dna_codec::DnaReader::new(&bytes);
            assert!(
                reader.parse_full_layers().is_err(),
                "legacy DnaReader unexpectedly decoded {}",
                path.display()
            );
        }
    }

    #[test]
    fn dna_v28_character_preview_renders_clay_rgba_from_the_owned_character() {
        let Some(fixture) = fixture_or_skip() else {
            return;
        };
        let face = load_dna_v28_character(&fixture.face).unwrap();
        let raw = jaw_open_raw(&face);
        let frame = evaluate_dna_v28_preview(&face, &raw, 0).unwrap();
        match render_dna_v28_preview_rgba(&frame, 384, 384) {
            Ok(rgba) => {
                assert_eq!(rgba.len(), 384 * 384 * 4);
                assert!(rgba.iter().any(|&byte| byte != 0));
            }
            Err(error) => foreplay_persona::fixtures::skip_or_fail(&format!("skipping DnaV28 wgpu render assertion: {error}")),
        }
        let _ = fixture;
    }

    #[test]
    fn official_mc_tina_body_dna_v28_character_preview_metrics() {
        let Some(fixture) = fixture_or_skip() else {
            return;
        };
        let body = load_dna_v28_character(&fixture.body).unwrap();
        assert_eq!(body.document().definition.raw_control_names.len(), 176);
        let raw = vec![0.0_f32; 176];
        let frame = evaluate_dna_v28_preview(&body, &raw, 0).unwrap();
        assert_eq!(frame.position_count, MC_TINA_BODY_LOD0_POSITIONS);
        assert_eq!(frame.joint_output_count, 342 * 9);
        assert_eq!(frame.moved_vertices, 0);
        assert!(frame.triangle_count > 0);
    }
}
