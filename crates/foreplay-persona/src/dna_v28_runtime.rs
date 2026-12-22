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

use thiserror::Error;

use crate::dna_v28::{DnaV28Document, DnaV28Error};
use crate::dna_v28_eval::{DnaV28EvalError, DnaV28Evaluation, DnaV28Evaluator};
use crate::dna_v28_skin::{DnaV28SkinError, DnaV28SkinnedGeometry, skin_dna_v28};
use crate::rig_eval::{PersonaJointDelta9, PersonaRigOutput, TOTAL_PSD_CHANNELS};

/// An owned decoded DNA 2.8 character with evaluator and skinning entry
/// points.
///
/// The evaluator's compiled plans borrow the document internally and are
/// rebuilt for each call; this keeps the type fully owned (no self-referential
/// unsafe state) while giving callers a single value to move through runtime
/// systems.
#[derive(Clone, Debug, PartialEq)]
pub struct DnaV28Character {
    pub document: DnaV28Document,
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
        Ok(Self {
            document: DnaV28Document::parse(bytes)?,
        })
    }

    /// Wraps an already decoded document.
    #[must_use]
    pub fn from_document(document: DnaV28Document) -> Self {
        Self { document }
    }

    /// Evaluates all implemented stages for `lod`, returning an owned
    /// [`DnaV28Evaluation`].
    pub fn evaluate(
        &self,
        raw_controls: &[f32],
        lod: u16,
    ) -> Result<DnaV28Evaluation, DnaV28EvalError> {
        DnaV28Evaluator::new(&self.document)?.evaluate_lod(raw_controls, lod)
    }

    /// Evaluates and skins the character in one call.
    pub fn skin(
        &self,
        raw_controls: &[f32],
        lod: u16,
    ) -> Result<DnaV28SkinnedGeometry, DnaV28CharacterError> {
        let evaluation = self.evaluate(raw_controls, lod)?;
        Ok(skin_dna_v28(&self.document, Some(&evaluation), lod)?)
    }

    /// Returns the neutral/bind skin for `lod` without constructing an
    /// evaluation.
    pub fn skin_neutral(&self, lod: u16) -> Result<DnaV28SkinnedGeometry, DnaV28CharacterError> {
        Ok(skin_dna_v28(&self.document, None, lod)?)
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
        let evaluation = self.evaluate(raw_controls, lod)?;
        evaluation_to_persona_output(&self.document, &evaluation)
    }
}

fn translation_unit_to_metres(document: &DnaV28Document) -> f32 {
    if document.descriptor.translation_unit == 0 {
        0.01
    } else {
        1.0
    }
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
        let raw = deterministic_raw(character.document.definition.raw_control_names.len());
        let evaluator = DnaV28Evaluator::new(&character.document).unwrap();
        let direct_evaluation = evaluator.evaluate_lod(&raw, 0).unwrap();
        let adapter_evaluation = character.evaluate(&raw, 0).unwrap();
        assert_eq!(adapter_evaluation, direct_evaluation);

        let direct_skinned =
            skin_dna_v28(&character.document, Some(&direct_evaluation), 0).unwrap();
        let adapter_skinned = character.skin(&raw, 0).unwrap();
        assert_eq!(adapter_skinned, direct_skinned);
        assert_eq!(
            adapter_skinned,
            character.skin_optional(Some(&raw), 0).unwrap()
        );

        let neutral_direct = skin_dna_v28(&character.document, None, 0).unwrap();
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
        let raw = deterministic_raw(character.document.definition.raw_control_names.len());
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
        let scale = if character.document.descriptor.translation_unit == 0 {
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
        let raw = deterministic_raw(character.document.definition.raw_control_names.len());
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
}
