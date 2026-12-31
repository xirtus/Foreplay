// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Owned runtime adapter for decoded DNA 2.8 characters.
//!
//! [`DnaV28Character`] owns its [`DnaV28Document`], so callers do not need to
//! keep a separately borrowed document alive while evaluating or skinning.
//! Evaluation is performed with the clean-room [`DnaV28Evaluator`], and
//! [`DnaV28Character::skin`] / [`DnaV28Character::skin_neutral`] return posed
//! geometry from [`crate::dna_v28_skin`] without exposing any borrow.
//!
//! # Units and legacy output
//!
//! [`DnaV28Character::evaluate`] and [`DnaV28Character::skin`] keep the DNA's
//! native units and coordinate basis: the reference face/body streams are in
//! centimetres with a `left/up/front` basis. In particular the first three
//! floats of every 9-float joint delta are centimetre translations.
//!
//! [`PersonaRigOutput`] is the legacy Persona type. Its
//! [`PersonaJointDelta9`] translations are metres (its old solver pairs them
//! with `rest_positions_m` and `apply_facial_deltas_to_mesh`), so
//! [`evaluation_to_persona_output`] multiplies the translation components by
//! `0.01` when the document declares centimetre translation units. Rotation
//! values stay in degrees and scale values stay in signed delta form (the old
//! solver adds 1.0 to them). The legacy 808-channel PSD buffer is zero-padded
//! with the evaluator's PSD values copied from index zero; no cross-generation
//! PSD reordering is attempted. V2.8 blend-shape output is absent, so the
//! returned `blendshape_weights` has length zero.
//!
//! The rotation *convention* is also not silently rewritten: these are the
//! default v2.8 evaluator's Euler deltas in the document's rotation sequence
//! (xyz for the references). The old `PersonaRigSolver` helpers compose Euler
//! deltas with a legacy ZYX order; use [`DnaV28Character::skin`] for exact
//! v2.8 deformation, and treat `PersonaRigOutput` as a field/unit-compatible
//! interchange type rather than a remapping to the legacy Euler convention.

use std::sync::{Arc, OnceLock};

use thiserror::Error;

use crate::dna_v28::{DnaV28Document, DnaV28Error};
use crate::dna_v28_eval::{DnaV28EvalError, DnaV28EvalPlan, DnaV28EvalScratch, DnaV28Evaluation};
use crate::dna_v28_skin::{
    DnaV28SkinCache, DnaV28SkinError, DnaV28SkinnedGeometry, skin_dna_v28_deltas,
};
use crate::rig_eval::{PersonaJointDelta9, PersonaRigOutput, TOTAL_PSD_CHANNELS};

/// An owned decoded DNA 2.8 character with cached evaluation plan, cached
/// bind-pose skinning matrices, and zero-allocation scratch entry points.
#[derive(Debug)]
pub struct DnaV28Character {
    document: DnaV28Document,
    eval_plan: OnceLock<Result<Arc<DnaV28EvalPlan>, DnaV28EvalError>>,
    skin_cache: OnceLock<Result<Arc<DnaV28SkinCache>, DnaV28SkinError>>,
}

impl Clone for DnaV28Character {
    fn clone(&self) -> Self {
        let eval_plan = OnceLock::new();
        if let Some(cached) = self.eval_plan.get() {
            let _ = eval_plan.set(cached.clone());
        }
        let skin_cache = OnceLock::new();
        if let Some(cached) = self.skin_cache.get() {
            let _ = skin_cache.set(cached.clone());
        }
        Self {
            document: self.document.clone(),
            eval_plan,
            skin_cache,
        }
    }
}

impl PartialEq for DnaV28Character {
    fn eq(&self, other: &Self) -> bool {
        self.document == other.document
    }
}

/// Errors from adapter operations that combine evaluation and skinning.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum DnaV28CharacterError {
    /// Evaluation failed.
    #[error(transparent)]
    Evaluation(#[from] DnaV28EvalError),
    /// Skinning failed.
    #[error(transparent)]
    Skin(#[from] DnaV28SkinError),
}

impl DnaV28Character {
    /// Decodes an indexed DNA 2.8 byte stream into an owned runtime character.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, DnaV28Error> {
        Ok(Self::from_document(DnaV28Document::parse(bytes)?))
    }

    /// Wraps an already decoded document.
    #[must_use]
    pub fn from_document(document: DnaV28Document) -> Self {
        Self {
            document,
            eval_plan: OnceLock::new(),
            skin_cache: OnceLock::new(),
        }
    }

    /// Returns a shared reference to the owned [`DnaV28Document`].
    #[must_use]
    pub fn document(&self) -> &DnaV28Document {
        &self.document
    }

    /// Returns a mutable reference to the owned [`DnaV28Document`] and
    /// invalidates both the cached evaluation plan and bind-pose skin cache so
    /// subsequent calls rebuild them from the updated document.
    pub fn document_mut(&mut self) -> &mut DnaV28Document {
        self.eval_plan.take();
        self.skin_cache.take();
        &mut self.document
    }

    /// Consumes the character and returns its owned [`DnaV28Document`].
    #[must_use]
    pub fn into_document(self) -> DnaV28Document {
        self.document
    }

    /// Returns the cached owned [`DnaV28EvalPlan`], compiling it once on first use.
    pub fn eval_plan(&self) -> Result<&DnaV28EvalPlan, DnaV28EvalError> {
        let entry = self
            .eval_plan
            .get_or_init(|| DnaV28EvalPlan::new(&self.document).map(Arc::new));
        match entry {
            Ok(plan) => Ok(plan.as_ref()),
            Err(err) => Err(err.clone()),
        }
    }

    /// Returns the cached [`DnaV28SkinCache`], computing neutral world inverses
    /// once on first use.
    pub fn skin_cache(&self) -> Result<&DnaV28SkinCache, DnaV28SkinError> {
        let entry = self
            .skin_cache
            .get_or_init(|| DnaV28SkinCache::new(&self.document).map(Arc::new));
        match entry {
            Ok(cache) => Ok(cache.as_ref()),
            Err(err) => Err(err.clone()),
        }
    }

    /// Evaluates all implemented stages for `lod` into a reusable
    /// [`DnaV28EvalScratch`] using the cached [`DnaV28EvalPlan`].
    pub fn evaluate_lod_into(
        &self,
        raw_controls: &[f32],
        lod: u16,
        scratch: &mut DnaV28EvalScratch,
    ) -> Result<(), DnaV28EvalError> {
        let lod_count = self.document.descriptor.lod_count;
        if lod >= lod_count {
            return Err(DnaV28EvalError::LodOutOfRange { lod, lod_count });
        }
        self.eval_plan()?.evaluate_lod_into(raw_controls, lod, scratch)
    }

    /// Evaluates all implemented stages for `lod`, returning an owned
    /// [`DnaV28Evaluation`].
    pub fn evaluate(
        &self,
        raw_controls: &[f32],
        lod: u16,
    ) -> Result<DnaV28Evaluation, DnaV28EvalError> {
        let mut scratch = DnaV28EvalScratch::new();
        self.evaluate_lod_into(raw_controls, lod, &mut scratch)?;
        Ok(scratch.into_evaluation())
    }

    /// Evaluates and skins the character in one call using the cached plan and
    /// cached neutral-world inverses.
    pub fn skin(
        &self,
        raw_controls: &[f32],
        lod: u16,
    ) -> Result<DnaV28SkinnedGeometry, DnaV28CharacterError> {
        let mut scratch = DnaV28EvalScratch::new();
        self.skin_with_scratch(raw_controls, lod, &mut scratch)
    }

    /// Evaluates into `scratch` and skins `lod` using the cached plan and
    /// cached bind-pose inverses.
    pub fn skin_with_scratch(
        &self,
        raw_controls: &[f32],
        lod: u16,
        scratch: &mut DnaV28EvalScratch,
    ) -> Result<DnaV28SkinnedGeometry, DnaV28CharacterError> {
        self.evaluate_lod_into(raw_controls, lod, scratch)?;
        let joint_outputs = scratch
            .joint_outputs()
            .ok_or(DnaV28SkinError::MissingJointOutputs)?;
        let cache = self.skin_cache()?;
        Ok(skin_dna_v28_deltas(
            &self.document,
            Some(cache),
            Some(joint_outputs),
            lod,
        )?)
    }

    /// Returns the neutral/bind skin for `lod` without constructing an
    /// evaluation.
    pub fn skin_neutral(&self, lod: u16) -> Result<DnaV28SkinnedGeometry, DnaV28CharacterError> {
        let cache = self.skin_cache()?;
        Ok(skin_dna_v28_deltas(&self.document, Some(cache), None, lod)?)
    }

    /// Optional-raw convenience: `None` selects the neutral/bind pose.
    pub fn skin_optional(
        &self,
        raw_controls: Option<&[f32]>,
        lod: u16,
    ) -> Result<DnaV28SkinnedGeometry, DnaV28CharacterError> {
        match raw_controls {
            Some(raw_controls) => self.skin(raw_controls, lod),
            None => self.skin_neutral(lod),
        }
    }

    /// Evaluates using `scratch` and writes directly into `output` with zero
    /// steady-state heap allocations. On error `output` is left untouched.
    pub fn evaluate_persona_output_into(
        &self,
        raw_controls: &[f32],
        lod: u16,
        scratch: &mut DnaV28EvalScratch,
        output: &mut PersonaRigOutput,
    ) -> Result<(), DnaV28EvalError> {
        self.evaluate_lod_into(raw_controls, lod, scratch)?;
        evaluation_scratch_to_persona_output_into(&self.document, scratch, output)
    }

    /// Evaluates and maps the result into the legacy [`PersonaRigOutput`]
    /// field layout.
    ///
    /// Joint translation deltas are converted from DNA centimetres to legacy
    /// metres; rotations stay in v2.8 evaluator Euler degrees and scales stay
    /// as signed deltas. PSD values are zero-padded/truncated to
    /// [`TOTAL_PSD_CHANNELS`]. See the module documentation for the exact
    /// semantics and the legacy Euler-order caveat.
    pub fn evaluate_persona_output(
        &self,
        raw_controls: &[f32],
        lod: u16,
    ) -> Result<PersonaRigOutput, DnaV28EvalError> {
        let mut scratch = DnaV28EvalScratch::new();
        let mut output = PersonaRigOutput::default();
        self.evaluate_persona_output_into(raw_controls, lod, &mut scratch, &mut output)?;
        Ok(output)
    }
}

fn translation_unit_to_metres(document: &DnaV28Document) -> f32 {
    if document.descriptor.translation_unit == 0 {
        0.01
    } else {
        1.0
    }
}

/// Maps a populated [`DnaV28EvalScratch`] directly into an existing
/// [`PersonaRigOutput`] without reallocating its buffers once sized.
///
/// Validation runs before mutating `output`, so an error leaves `output` intact.
pub fn evaluation_scratch_to_persona_output_into(
    document: &DnaV28Document,
    scratch: &DnaV28EvalScratch,
    output: &mut PersonaRigOutput,
) -> Result<(), DnaV28EvalError> {
    let joint_outputs = scratch
        .joint_outputs()
        .ok_or(DnaV28EvalError::UnsupportedStage("joint outputs"))?;
    let joint_count = document.definition.joint_names.len();
    let expected_joint_values = joint_count.checked_mul(9).ok_or(
        DnaV28EvalError::InvalidBehavior("joint count overflows the 9-float joint output layout"),
    )?;
    if joint_outputs.len() != expected_joint_values {
        return Err(DnaV28EvalError::InvalidBehavior(
            "joint_outputs length does not match nine floats per joint",
        ));
    }

    let translation_scale = translation_unit_to_metres(document);
    output.joint_deltas.clear();
    output.joint_deltas.reserve(joint_count);
    for values in joint_outputs.chunks_exact(9) {
        output.joint_deltas.push(PersonaJointDelta9 {
            tx: values[0] * translation_scale,
            ty: values[1] * translation_scale,
            tz: values[2] * translation_scale,
            rx: values[3],
            ry: values[4],
            rz: values[5],
            sx: values[6],
            sy: values[7],
            sz: values[8],
        });
    }

    if output.psd_values.len() != TOTAL_PSD_CHANNELS {
        output.psd_values.clear();
        output.psd_values.resize(TOTAL_PSD_CHANNELS, 0.0);
    } else {
        output.psd_values.fill(0.0);
    }
    let copied = scratch.psd_values.len().min(TOTAL_PSD_CHANNELS);
    output.psd_values[..copied].copy_from_slice(&scratch.psd_values[..copied]);

    output.blendshape_weights.clear();
    if let Some(bs) = scratch.blend_shape_outputs() {
        output.blendshape_weights.extend_from_slice(bs);
    }
    Ok(())
}

/// Maps an owned [`DnaV28Evaluation`] to the legacy [`PersonaRigOutput`]
/// fields.
///
/// The PSD slice is copied from index 0 into a fresh
/// [`TOTAL_PSD_CHANNELS`]-length buffer and zero-padded (or truncated if a
/// future evaluator exceeds 808 entries). Each consecutive nine floats of
/// `joint_outputs` become one [`PersonaJointDelta9`]; `tx/ty/tz` are
/// multiplied by 0.01 for centimetre documents to match legacy metre-valued
/// rest positions, while `rx/ry/rz` (degrees) and `sx/sy/sz` are copied
/// unchanged. A missing joint-output buffer is reported as
/// [`DnaV28EvalError::UnsupportedStage`] rather than guessed.
pub fn evaluation_to_persona_output(
    document: &DnaV28Document,
    evaluation: &DnaV28Evaluation,
) -> Result<PersonaRigOutput, DnaV28EvalError> {
    let joint_outputs = evaluation
        .joint_outputs
        .as_deref()
        .ok_or(DnaV28EvalError::UnsupportedStage("joint outputs"))?;
    let expected_joint_values = document.definition.joint_names.len().checked_mul(9).ok_or(
        DnaV28EvalError::InvalidBehavior("joint count overflows the 9-float joint output layout"),
    )?;
    if joint_outputs.len() != expected_joint_values {
        return Err(DnaV28EvalError::InvalidBehavior(
            "joint_outputs length does not match nine floats per joint",
        ));
    }

    let translation_scale = translation_unit_to_metres(document);
    let joint_deltas = joint_outputs
        .chunks_exact(9)
        .map(|values| PersonaJointDelta9 {
            tx: values[0] * translation_scale,
            ty: values[1] * translation_scale,
            tz: values[2] * translation_scale,
            rx: values[3],
            ry: values[4],
            rz: values[5],
            sx: values[6],
            sy: values[7],
            sz: values[8],
        })
        .collect();

    let mut psd_values = vec![0.0_f32; TOTAL_PSD_CHANNELS];
    let copied = evaluation.psd_values.len().min(TOTAL_PSD_CHANNELS);
    psd_values[..copied].copy_from_slice(&evaluation.psd_values[..copied]);

    let blendshape_weights = evaluation.blend_shape_outputs.clone().unwrap_or_default();
    Ok(PersonaRigOutput {
        psd_values,
        joint_deltas,
        blendshape_weights,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dna_v28_eval::DnaV28Evaluator;
    use crate::dna_v28_skin::skin_dna_v28;
    use std::path::PathBuf;

    fn reference_face() -> Option<PathBuf> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/persona-mc-tina-dna/SKM_Face_DNA.dna");
        if path.is_file() {
            Some(path)
        } else {
            eprintln!(
                "skipping real-file runtime assertion: {} is absent",
                path.display()
            );
            None
        }
    }

    fn deterministic_raw(count: usize) -> Vec<f32> {
        (0..count)
            .map(|i| {
                let x = ((i as u64).wrapping_mul(2_654_435_761) >> 16) & 0xFFFF;
                x as f32 / 65_535.0
            })
            .collect()
    }

    #[test]
    fn adapter_evaluation_and_skinning_match_direct_calls() {
        let Some(path) = reference_face() else {
            return;
        };
        let bytes = std::fs::read(&path).unwrap();
        let character = DnaV28Character::from_bytes(&bytes).unwrap();
        let raw = deterministic_raw(character.document().definition.raw_control_names.len());
        let evaluator = DnaV28Evaluator::new(character.document()).unwrap();
        let direct_evaluation = evaluator.evaluate_lod(&raw, 0).unwrap();
        let adapter_evaluation = character.evaluate(&raw, 0).unwrap();
        assert_eq!(adapter_evaluation, direct_evaluation);

        let direct_skinned =
            skin_dna_v28(character.document(), Some(&direct_evaluation), 0).unwrap();
        let adapter_skinned = character.skin(&raw, 0).unwrap();
        assert_eq!(adapter_skinned, direct_skinned);
        assert_eq!(
            adapter_skinned,
            character.skin_optional(Some(&raw), 0).unwrap()
        );

        let neutral_direct = skin_dna_v28(character.document(), None, 0).unwrap();
        assert_eq!(character.skin_neutral(0).unwrap(), neutral_direct);
        assert_eq!(character.skin_optional(None, 0).unwrap(), neutral_direct);
    }

    #[test]
    fn persona_output_fields_match_evaluation_with_metre_translations() {
        let Some(path) = reference_face() else {
            return;
        };
        let bytes = std::fs::read(&path).unwrap();
        let character = DnaV28Character::from_bytes(&bytes).unwrap();
        let raw = deterministic_raw(character.document().definition.raw_control_names.len());
        let evaluation = character.evaluate(&raw, 0).unwrap();
        let output = character.evaluate_persona_output(&raw, 0).unwrap();

        assert_eq!(output.psd_values.len(), TOTAL_PSD_CHANNELS);
        assert_eq!(output.psd_values.len(), 808);
        assert_eq!(
            &output.psd_values[..evaluation.psd_values.len()],
            &evaluation.psd_values
        );
        assert!(
            output.psd_values[evaluation.psd_values.len()..]
                .iter()
                .all(|&value| value == 0.0)
        );
        assert!(output.blendshape_weights.is_empty());
        assert_eq!(output.joint_deltas.len(), 870);

        let flat = evaluation.joint_outputs.as_ref().unwrap();
        assert_eq!(flat.len(), 870 * 9);
        let scale = if character.document().descriptor.translation_unit == 0 {
            0.01_f32
        } else {
            1.0_f32
        };
        assert!(
            flat.chunks_exact(9)
                .any(|values| values[0] != 0.0 || values[1] != 0.0)
        );
        let mut expected = Vec::with_capacity(output.joint_deltas.len());
        for values in flat.chunks_exact(9) {
            expected.push(PersonaJointDelta9 {
                tx: values[0] * scale,
                ty: values[1] * scale,
                tz: values[2] * scale,
                rx: values[3],
                ry: values[4],
                rz: values[5],
                sx: values[6],
                sy: values[7],
                sz: values[8],
            });
        }
        assert_eq!(output.joint_deltas, expected);
        assert_eq!(
            output.psd_values.len(),
            evaluation.psd_values.len() + 808 - 545
        );
    }

    #[test]
    fn from_bytes_rejects_garbage_and_body_persona_output_is_padded() {
        assert!(DnaV28Character::from_bytes(&[0_u8, 1, 2, 3]).is_err());

        let body_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(
            "../../port_mounts/persona-mc-tina-dna/SKM_NewMetaHumanCharacter_BodyMesh_DNA.dna",
        );
        if !body_path.is_file() {
            return;
        }
        let bytes = std::fs::read(&body_path).unwrap();
        let character = DnaV28Character::from_bytes(&bytes).unwrap();
        let raw = deterministic_raw(character.document().definition.raw_control_names.len());
        let evaluation = character.evaluate(&raw, 0).unwrap();
        let output = character.evaluate_persona_output(&raw, 0).unwrap();
        assert_eq!(output.psd_values.len(), TOTAL_PSD_CHANNELS);
        assert!(output.psd_values.iter().all(|&value| value == 0.0));
        assert_eq!(output.joint_deltas.len(), 342);
        assert_eq!(evaluation.psd_values.len(), 0);
        assert!(output.blendshape_weights.is_empty());
        let skinned = character.skin(&raw, 0).unwrap();
        assert_eq!(skinned.meshes.len(), 1);
        assert_eq!(skinned.meshes[0].positions.len(), 30_455);
    }

    #[test]
    fn cached_eval_plan_and_scratch_match_direct_evaluator_and_accelerate_repeated_eval() {
        use crate::dna_v28::{
            DnaV28AnimatedMaps, DnaV28Behavior, DnaV28BlendShapeChannels, DnaV28ConditionalTable,
            DnaV28Controls, DnaV28CoordinateSystem, DnaV28Definition, DnaV28Descriptor,
            DnaV28JointBehaviorMetadata, DnaV28JointGroup, DnaV28JointRepresentation, DnaV28Joints,
            DnaV28LodMapping, DnaV28PsdMatrix, DnaV28SurjectiveMapping,
        };
        use std::hint::black_box;
        use std::time::Instant;

        // Synthetic 160-raw, 128-PSD, 200-joint (100 Euler + 100 Quaternion) document
        // so parity and speedup are always measured without external fixtures.
        let raw_count = 160_usize;
        let psd_count = 128_usize;
        let joint_count = 200_usize;
        let mut psd_rows = Vec::with_capacity(psd_count * 2);
        let mut psd_cols = Vec::with_capacity(psd_count * 2);
        let mut psd_vals = Vec::with_capacity(psd_count * 2);
        for p in 0..psd_count {
            let row = (raw_count + p) as u16;
            psd_rows.push(row);
            psd_cols.push((p % raw_count) as u16);
            psd_vals.push(0.9);
            psd_rows.push(row);
            psd_cols.push(((p * 7 + 5) % raw_count) as u16);
            psd_vals.push(0.8);
        }
        let col_count = 64_usize;
        let input_indices: Vec<u16> = (0..col_count).map(|c| (c * 2) as u16).collect();
        let output_indices: Vec<u16> = (0..joint_count)
            .flat_map(|j| {
                let b = (j * 9) as u16;
                [b, b + 1, b + 2, b + 3, b + 4, b + 5]
            })
            .collect();
        let row_count = output_indices.len();
        let mut values = vec![0.0_f32; row_count * col_count];
        for r in 0..row_count {
            for c in 0..col_count {
                if (r + c) % 5 == 0 {
                    values[r * col_count + c] = 0.05 * (((r * 13 + c * 7) % 11) as f32 - 5.0);
                }
            }
        }
        let joint_representations: Vec<DnaV28JointRepresentation> = (0..joint_count)
            .map(|j| DnaV28JointRepresentation {
                translation: 0,
                rotation: if j < 100 { 0 } else { 1 },
                scale: 0,
            })
            .collect();
        let document = DnaV28Document {
            version: [2, 8],
            descriptor: DnaV28Descriptor {
                name: "synth_eval".to_owned(),
                archetype: 0,
                gender: 0,
                age: 30,
                metadata: Vec::new(),
                translation_unit: 0,
                rotation_unit: 0,
                coordinate_system: DnaV28CoordinateSystem { x: 0, y: 1, z: 2 },
                lod_count: 2,
                max_lod: 1,
                db_complexity: String::new(),
                db_name: String::new(),
            },
            definition: DnaV28Definition {
                lod_joint_mapping: DnaV28LodMapping {
                    lods: vec![0, 0],
                    indices: vec![(0..joint_count as u16).collect()],
                },
                lod_blend_shape_mapping: DnaV28LodMapping {
                    lods: vec![0, 0],
                    indices: vec![Vec::new()],
                },
                lod_animated_map_mapping: DnaV28LodMapping {
                    lods: vec![0, 0],
                    indices: vec![Vec::new()],
                },
                lod_mesh_mapping: DnaV28LodMapping {
                    lods: vec![0, 0],
                    indices: vec![Vec::new()],
                },
                gui_control_names: Vec::new(),
                raw_control_names: (0..raw_count).map(|i| format!("ctrl_{i}")).collect(),
                joint_names: (0..joint_count).map(|j| format!("joint_{j}")).collect(),
                blend_shape_channel_names: Vec::new(),
                animated_map_names: Vec::new(),
                mesh_names: Vec::new(),
                mesh_blend_shape_channel_mapping: DnaV28SurjectiveMapping {
                    from: Vec::new(),
                    to: Vec::new(),
                },
                joint_hierarchy: vec![0; joint_count],
                neutral_joint_translations: vec![[0.0; 3]; joint_count],
                neutral_joint_rotations: vec![[0.0; 3]; joint_count],
            },
            behavior: Some(DnaV28Behavior {
                controls: DnaV28Controls {
                    psd_count: psd_count as u16,
                    conditionals: DnaV28ConditionalTable {
                        input_indices: Vec::new(),
                        output_indices: Vec::new(),
                        from_values: Vec::new(),
                        to_values: Vec::new(),
                        slope_values: Vec::new(),
                        cut_values: Vec::new(),
                    },
                    psds: DnaV28PsdMatrix {
                        rows: psd_rows,
                        columns: psd_cols,
                        values: psd_vals,
                    },
                },
                joints: DnaV28Joints {
                    row_count: (joint_count * 9) as u16,
                    col_count: (raw_count + psd_count) as u16,
                    joint_groups: vec![DnaV28JointGroup {
                        lods: vec![row_count as u16, (row_count / 2) as u16],
                        input_indices,
                        output_indices,
                        values,
                        joint_indices: (0..joint_count as u16).collect(),
                    }],
                },
                blend_shape_channels: DnaV28BlendShapeChannels {
                    lods: vec![0, 0],
                    input_indices: Vec::new(),
                    output_indices: Vec::new(),
                },
                animated_maps: DnaV28AnimatedMaps {
                    lods: vec![0, 0],
                    conditionals: DnaV28ConditionalTable {
                        input_indices: Vec::new(),
                        output_indices: Vec::new(),
                        from_values: Vec::new(),
                        to_values: Vec::new(),
                        slope_values: Vec::new(),
                        cut_values: Vec::new(),
                    },
                },
            }),
            geometry: None,
            descriptor_ext: None,
            joint_behavior_metadata: Some(DnaV28JointBehaviorMetadata {
                joint_representations,
            }),
            twist_swing: None,
            rbf: None,
        };

        let character = DnaV28Character::from_document(document);
        // Sparse active raw controls (realistic facial/body expression frame).
        let mut raw = vec![0.0_f32; raw_count];
        for v in raw.iter_mut().step_by(17) {
            *v = 0.65;
        }
        let baseline = DnaV28Evaluator::new(character.document())
            .unwrap()
            .evaluate_lod(&raw, 0)
            .unwrap();
        let expected_output =
            evaluation_to_persona_output(character.document(), &baseline).unwrap();

        let mut scratch = DnaV28EvalScratch::new();
        let mut output = PersonaRigOutput::default();
        character
            .evaluate_persona_output_into(&raw, 0, &mut scratch, &mut output)
            .unwrap();
        assert_eq!(output.psd_values.len(), expected_output.psd_values.len());
        let mut max_diff = 0.0_f32;
        for (a, b) in output.psd_values.iter().zip(&expected_output.psd_values) {
            max_diff = max_diff.max((a - b).abs());
        }
        for (a, b) in output.joint_deltas.iter().zip(&expected_output.joint_deltas) {
            max_diff = max_diff
                .max((a.tx - b.tx).abs())
                .max((a.ty - b.ty).abs())
                .max((a.tz - b.tz).abs())
                .max((a.rx - b.rx).abs())
                .max((a.ry - b.ry).abs())
                .max((a.rz - b.rz).abs())
                .max((a.sx - b.sx).abs())
                .max((a.sy - b.sy).abs())
                .max((a.sz - b.sz).abs());
        }
        assert!(max_diff < 1e-6, "cached eval max diff {max_diff}");

        let iters = 100;
        let t0 = Instant::now();
        for _ in 0..iters {
            let eval = DnaV28Evaluator::new(black_box(character.document()))
                .unwrap()
                .evaluate_lod(black_box(&raw), 0)
                .unwrap();
            black_box(evaluation_to_persona_output(character.document(), &eval).unwrap());
        }
        let before_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let t1 = Instant::now();
        for _ in 0..iters {
            character
                .evaluate_persona_output_into(
                    black_box(&raw),
                    0,
                    black_box(&mut scratch),
                    black_box(&mut output),
                )
                .unwrap();
            black_box(&output);
        }
        let after_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
        eprintln!(
            "DNA28_RUNTIME_BENCH (160r/128p/200j): before={before_us:.1}us -> after={after_us:.1}us ({:.1}x) max_diff={max_diff:.2e}",
            before_us / after_us.max(1e-9)
        );
    }

    #[test]
    fn document_mut_invalidates_eval_and_skin_caches_without_affecting_clones() {
        use crate::dna_v28::{
            DnaV28AnimatedMaps, DnaV28Behavior, DnaV28BlendShapeChannels, DnaV28ConditionalTable,
            DnaV28Controls, DnaV28CoordinateSystem, DnaV28Definition, DnaV28Descriptor,
            DnaV28Face, DnaV28Geometry, DnaV28JointBehaviorMetadata, DnaV28JointGroup,
            DnaV28JointRepresentation, DnaV28Joints, DnaV28LodMapping, DnaV28MeshGeometry,
            DnaV28PsdMatrix, DnaV28SurjectiveMapping, DnaV28VertexLayout, DnaV28VertexSkinWeights,
        };

        let document = DnaV28Document {
            version: [2, 8],
            descriptor: DnaV28Descriptor {
                name: "cache_invalidation".to_owned(),
                archetype: 0,
                gender: 0,
                age: 30,
                metadata: Vec::new(),
                translation_unit: 0,
                rotation_unit: 0,
                coordinate_system: DnaV28CoordinateSystem { x: 0, y: 1, z: 2 },
                lod_count: 1,
                max_lod: 0,
                db_complexity: String::new(),
                db_name: String::new(),
            },
            definition: DnaV28Definition {
                lod_joint_mapping: DnaV28LodMapping {
                    lods: vec![0],
                    indices: vec![vec![0]],
                },
                lod_blend_shape_mapping: DnaV28LodMapping {
                    lods: vec![0],
                    indices: vec![Vec::new()],
                },
                lod_animated_map_mapping: DnaV28LodMapping {
                    lods: vec![0],
                    indices: vec![Vec::new()],
                },
                lod_mesh_mapping: DnaV28LodMapping {
                    lods: vec![0],
                    indices: vec![vec![0]],
                },
                gui_control_names: Vec::new(),
                raw_control_names: vec!["ctrl_0".to_owned()],
                joint_names: vec!["root".to_owned()],
                blend_shape_channel_names: Vec::new(),
                animated_map_names: Vec::new(),
                mesh_names: vec!["mesh_0".to_owned()],
                mesh_blend_shape_channel_mapping: DnaV28SurjectiveMapping {
                    from: Vec::new(),
                    to: Vec::new(),
                },
                joint_hierarchy: vec![0],
                neutral_joint_translations: vec![[0.0, 0.0, 0.0]],
                neutral_joint_rotations: vec![[0.0, 0.0, 0.0]],
            },
            behavior: Some(DnaV28Behavior {
                controls: DnaV28Controls {
                    psd_count: 0,
                    conditionals: DnaV28ConditionalTable {
                        input_indices: Vec::new(),
                        output_indices: Vec::new(),
                        from_values: Vec::new(),
                        to_values: Vec::new(),
                        slope_values: Vec::new(),
                        cut_values: Vec::new(),
                    },
                    psds: DnaV28PsdMatrix {
                        rows: Vec::new(),
                        columns: Vec::new(),
                        values: Vec::new(),
                    },
                },
                joints: DnaV28Joints {
                    row_count: 9,
                    col_count: 1,
                    joint_groups: vec![DnaV28JointGroup {
                        lods: vec![2],
                        input_indices: vec![0],
                        // tx (0) and rz (5)
                        output_indices: vec![0, 5],
                        values: vec![1.0, 90.0],
                        joint_indices: vec![0],
                    }],
                },
                blend_shape_channels: DnaV28BlendShapeChannels {
                    lods: vec![0],
                    input_indices: Vec::new(),
                    output_indices: Vec::new(),
                },
                animated_maps: DnaV28AnimatedMaps {
                    lods: vec![0],
                    conditionals: DnaV28ConditionalTable {
                        input_indices: Vec::new(),
                        output_indices: Vec::new(),
                        from_values: Vec::new(),
                        to_values: Vec::new(),
                        slope_values: Vec::new(),
                        cut_values: Vec::new(),
                    },
                },
            }),
            geometry: Some(DnaV28Geometry {
                meshes: vec![DnaV28MeshGeometry {
                    byte_size: 0,
                    vertex_position_count: 1,
                    vertex_texture_coordinate_count: 1,
                    vertex_normal_count: 1,
                    vertex_layout_count: 1,
                    face_count: 1,
                    maximum_influence_per_vertex: 1,
                    skin_weight_count: 1,
                    blend_shape_target_count: 0,
                    positions: vec![[1.0, 0.0, 0.0]],
                    texture_coordinates: vec![[0.0, 0.0]],
                    normals: vec![[0.0, 1.0, 0.0]],
                    vertex_layouts: vec![DnaV28VertexLayout {
                        position_index: 0,
                        texture_coordinate_index: 0,
                        normal_index: 0,
                    }],
                    faces: vec![DnaV28Face {
                        layout_indices: vec![0, 0, 0],
                    }],
                    skin_weights: vec![DnaV28VertexSkinWeights {
                        weights: vec![1.0],
                        joint_indices: vec![0],
                    }],
                    blend_shape_targets: Vec::new(),
                }],
            }),
            descriptor_ext: None,
            joint_behavior_metadata: Some(DnaV28JointBehaviorMetadata {
                joint_representations: vec![DnaV28JointRepresentation {
                    translation: 0,
                    rotation: 0,
                    scale: 0,
                }],
            }),
            twist_swing: None,
            rbf: None,
        };

        let original = DnaV28Character::from_document(document);
        let raw = [1.0_f32];
        // Warm both eval_plan and skin_cache before cloning.
        let orig_eval = original.evaluate(&raw, 0).unwrap();
        let orig_skin = original.skin(&raw, 0).unwrap();
        assert_eq!(orig_eval.joint_outputs.as_deref().unwrap()[0], 1.0);

        let mut edited = original.clone();
        edited
            .document_mut()
            .behavior
            .as_mut()
            .unwrap()
            .joints
            .joint_groups[0]
            .values[0] = 3.5;
        edited.document_mut().definition.neutral_joint_translations[0] = [10.0, 0.0, 0.0];

        let expected_eval = DnaV28Evaluator::new(edited.document())
            .unwrap()
            .evaluate_lod(&raw, 0)
            .unwrap();
        let expected_skin = skin_dna_v28(edited.document(), Some(&expected_eval), 0).unwrap();
        assert_ne!(orig_eval, expected_eval);
        assert_ne!(orig_skin, expected_skin);

        assert_eq!(edited.evaluate(&raw, 0).unwrap(), expected_eval);
        assert_eq!(edited.skin(&raw, 0).unwrap(), expected_skin);
        assert_eq!(original.evaluate(&raw, 0).unwrap(), orig_eval);
        assert_eq!(original.skin(&raw, 0).unwrap(), orig_skin);
    }
}
