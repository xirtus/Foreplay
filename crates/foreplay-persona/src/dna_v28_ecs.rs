// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Bevy ECS runtime for DNA 2.8 characters.
//!
//! Add a [`DnaV28Rig`] (a shared [`Arc<DnaV28Character>`]) plus the existing
//! [`PersonaExpressionState`], [`PersonaLodTier`], [`PersonaDirtyFlags`] and
//! [`PersonaRigOutput`] components to an entity, then add
//! [`evaluate_dirty_dna_v28_personas_system`] to a schedule. Only entities
//! with `expression_dirty == true` are evaluated; a successful evaluation
//! replaces their [`PersonaRigOutput`] and clears `expression_dirty`.
//!
//! The output is field/unit compatible with the legacy `PersonaRigOutput`
//! shape (PSD zero-padded to 808, `PersonaJointDelta9` translations in
//! metres), but it is produced with the v2.8 evaluator: its Euler rotation
//! deltas use the v2.8 document rotation sequence, not the legacy
//! `PersonaRigSolver` ZYX helper convention. Use
//! [`DnaV28Character::skin`] when exact v2.8 deformation is needed.
//!
//! Error convention: if the tier maps to a LOD outside the document, or a
//! document's raw-control count does not fit [`PersonaExpressionState`],
//! the system leaves the entity's previous [`PersonaRigOutput`] untouched and
//! leaves `expression_dirty` set (so it can be retried after the input or
//! configuration is fixed). It never unwraps.
//!
//! The v2.8 body document has 176 raw controls; the legacy
//! [`PersonaExpressionState::raw_expressions`] array has 263 slots. The
//! system passes the leading `definition.raw_control_names.len()` slots in
//! order (no name remapping is possible because the legacy array is untyped).
//! The face document's 263 raw controls fit exactly.

use std::sync::Arc;

use bevy_ecs::prelude::{Component, Query};

use crate::dna_v28_eval::DnaV28EvalError;
use crate::dna_v28_runtime::DnaV28Character;
use crate::ecs_components::{PersonaDirtyFlags, PersonaExpressionState, PersonaLodTier};
use crate::rig_eval::{PersonaRigOutput, RAW_EXPRESSION_COUNT};

/// Shared, typed DNA 2.8 rig component.
///
/// Cloning the component shares the underlying character; prefer
/// `DnaV28Rig::new(character)` or `DnaV28Rig::from_arc(character)`.
#[derive(Clone, Debug, PartialEq, Component)]
pub struct DnaV28Rig {
    pub character: Arc<DnaV28Character>,
}

impl DnaV28Rig {
    /// Wraps an owned character in a new shared Arc.
    #[must_use]
    pub fn new(character: DnaV28Character) -> Self {
        Self {
            character: Arc::new(character),
        }
    }

    /// Reuses an existing shared character.
    #[must_use]
    pub fn from_arc(character: Arc<DnaV28Character>) -> Self {
        Self { character }
    }

    /// Maps a Persona LOD tier to a DNA LOD index (HeroLod0→0,
    /// NearLod1→1, CrowdLod2→2, ImpostorLod3→3).
    pub fn lod_for_tier(&self, tier: PersonaLodTier) -> Result<u16, DnaV28EvalError> {
        let lod = match tier {
            PersonaLodTier::HeroLod0 => 0,
            PersonaLodTier::NearLod1 => 1,
            PersonaLodTier::CrowdLod2 => 2,
            PersonaLodTier::ImpostorLod3 => 3,
        };
        let lod_count = self.character.document.descriptor.lod_count;
        if lod >= lod_count {
            Err(DnaV28EvalError::LodOutOfRange { lod, lod_count })
        } else {
            Ok(lod)
        }
    }

    /// Evaluates this rig for an expression state and LOD tier, returning the
    /// legacy-shaped output.
    ///
    /// This is the same operation the dirty system performs; it is useful for
    /// tools/tests outside a schedule. A document needing more than
    /// [`RAW_EXPRESSION_COUNT`] raw controls, or a tier outside the document's
    /// LOD range, is an explicit error.
    pub fn evaluate_for_tier(
        &self,
        expression: &PersonaExpressionState,
        tier: PersonaLodTier,
    ) -> Result<PersonaRigOutput, DnaV28EvalError> {
        let lod = self.lod_for_tier(tier)?;
        let raw_count = self.character.document.definition.raw_control_names.len();
        let raw = expression.raw_expressions.get(..raw_count).ok_or(
            DnaV28EvalError::RawControlCount {
                expected: raw_count,
                got: RAW_EXPRESSION_COUNT,
            },
        )?;
        self.character.evaluate_persona_output(raw, lod)
    }
}

/// Dirty-only v2.8 evaluation system.
///
/// Queries entities carrying [`DnaV28Rig`], [`PersonaExpressionState`],
/// [`PersonaLodTier`], [`PersonaDirtyFlags`] and [`PersonaRigOutput`].
/// Clean entities are skipped without touching their output. On success the
/// output is replaced and only `expression_dirty` is cleared. On error the
/// previous output is kept and `expression_dirty` remains set.
///
/// Schedule this instead of the legacy [`crate::ecs_components::evaluate_dirty_personas_system`]
/// for v2.8-rig entities; the legacy system is left untouched.
pub fn evaluate_dirty_dna_v28_personas_system(
    mut query: Query<(
        &DnaV28Rig,
        &PersonaExpressionState,
        &PersonaLodTier,
        &mut PersonaDirtyFlags,
        &mut PersonaRigOutput,
    )>,
) {
    for (rig, expression, tier, mut dirty, mut output) in &mut query {
        if !dirty.expression_dirty {
            continue;
        }
        match rig.evaluate_for_tier(expression, *tier) {
            Ok(evaluated) => {
                *output = evaluated;
                dirty.expression_dirty = false;
            }
            Err(_) => {
                // Leave the previous output and expression_dirty set so the
                // evaluation is retried once the tier/input is corrected.
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dna_v28_runtime::DnaV28Character;
    use crate::dna_v28_runtime::evaluation_to_persona_output;
    use bevy_ecs::schedule::Schedule;
    use bevy_ecs::world::World;
    use std::path::PathBuf;

    fn reference_face() -> Option<PathBuf> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/persona-mc-tina-dna/SKM_Face_DNA.dna");
        if path.is_file() {
            Some(path)
        } else {
            eprintln!(
                "skipping real-file v2.8 ECS assertion: {} is absent",
                path.display()
            );
            None
        }
    }

    fn reference_body() -> Option<PathBuf> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(
            "../../port_mounts/persona-mc-tina-dna/SKM_NewMetaHumanCharacter_BodyMesh_DNA.dna",
        );
        if path.is_file() {
            Some(path)
        } else {
            eprintln!(
                "skipping real-file v2.8 ECS assertion: {} is absent",
                path.display()
            );
            None
        }
    }

    fn face_expression() -> PersonaExpressionState {
        let mut expression = PersonaExpressionState::default();
        for (index, value) in expression.raw_expressions.iter_mut().enumerate() {
            let x = ((index as u64).wrapping_mul(2_654_435_761) >> 16) & 0xFFFF;
            *value = x as f32 / 65_535.0;
        }
        expression
    }

    #[test]
    fn dirty_v2_8_entity_evaluates_and_clean_entity_is_skipped() {
        let Some(path) = reference_face() else {
            return;
        };
        let bytes = std::fs::read(&path).unwrap();
        let character = Arc::new(DnaV28Character::from_bytes(&bytes).unwrap());
        let rig = DnaV28Rig::from_arc(character.clone());
        let expression = face_expression();

        let mut world = World::new();
        let mut schedule = Schedule::default();
        schedule.add_systems(evaluate_dirty_dna_v28_personas_system);

        let dirty_entity = world
            .spawn((
                rig.clone(),
                expression.clone(),
                PersonaLodTier::HeroLod0,
                PersonaDirtyFlags {
                    expression_dirty: true,
                    ..PersonaDirtyFlags::clean()
                },
                PersonaRigOutput::default(),
            ))
            .id();

        // Build a non-default sentinel output for the clean entity by
        // evaluating a different expression directly.
        let mut clean_expression = expression.clone();
        clean_expression.raw_expressions.fill(0.0);
        let clean_sentinel = rig
            .evaluate_for_tier(&clean_expression, PersonaLodTier::HeroLod0)
            .unwrap();
        let clean_entity = world
            .spawn((
                rig.clone(),
                clean_expression,
                PersonaLodTier::HeroLod0,
                PersonaDirtyFlags::clean(),
                clean_sentinel.clone(),
            ))
            .id();

        schedule.run(&mut world);

        assert!(
            !world
                .get::<PersonaDirtyFlags>(dirty_entity)
                .unwrap()
                .expression_dirty
        );
        let dirty_output = world.get::<PersonaRigOutput>(dirty_entity).unwrap();
        assert_eq!(dirty_output.psd_values.len(), 808);
        assert_eq!(dirty_output.joint_deltas.len(), 870);
        assert!(dirty_output.psd_values.iter().any(|&value| value != 0.0));
        assert!(dirty_output.joint_deltas.iter().any(|delta| {
            delta.tx != 0.0
                || delta.ty != 0.0
                || delta.tz != 0.0
                || delta.rx != 0.0
                || delta.ry != 0.0
                || delta.rz != 0.0
        }));
        let evaluation = character.evaluate(&expression.raw_expressions, 0).unwrap();
        let expected = evaluation_to_persona_output(&character.document, &evaluation).unwrap();
        assert_eq!(*dirty_output, expected);

        assert_eq!(
            *world.get::<PersonaRigOutput>(clean_entity).unwrap(),
            clean_sentinel,
            "clean entity output must remain untouched"
        );
        assert!(
            !world
                .get::<PersonaDirtyFlags>(clean_entity)
                .unwrap()
                .expression_dirty
        );
    }

    #[test]
    fn body_tier_maps_to_lod_two_and_evaluates_176_raw_controls() {
        let Some(path) = reference_body() else {
            return;
        };
        let bytes = std::fs::read(&path).unwrap();
        let character = Arc::new(DnaV28Character::from_bytes(&bytes).unwrap());
        let rig = DnaV28Rig::from_arc(character.clone());
        let mut expression = PersonaExpressionState::default();
        for (index, value) in expression.raw_expressions.iter_mut().enumerate().take(176) {
            let x = ((index as u64).wrapping_mul(2_654_435_761) >> 16) & 0xFFFF;
            *value = x as f32 / 65_535.0;
        }

        assert_eq!(rig.lod_for_tier(PersonaLodTier::HeroLod0).unwrap(), 0);
        assert_eq!(rig.lod_for_tier(PersonaLodTier::NearLod1).unwrap(), 1);
        assert_eq!(rig.lod_for_tier(PersonaLodTier::CrowdLod2).unwrap(), 2);
        assert_eq!(rig.lod_for_tier(PersonaLodTier::ImpostorLod3).unwrap(), 3);

        let mut world = World::new();
        let mut schedule = Schedule::default();
        schedule.add_systems(evaluate_dirty_dna_v28_personas_system);
        let entity = world
            .spawn((
                rig.clone(),
                expression.clone(),
                PersonaLodTier::CrowdLod2,
                PersonaDirtyFlags {
                    expression_dirty: true,
                    ..PersonaDirtyFlags::clean()
                },
                PersonaRigOutput::default(),
            ))
            .id();
        schedule.run(&mut world);

        let output = world.get::<PersonaRigOutput>(entity).unwrap();
        assert_eq!(output.joint_deltas.len(), 342);
        assert_eq!(output.psd_values.len(), 808);
        assert!(output.psd_values.iter().all(|&value| value == 0.0));
        let direct = character
            .evaluate_persona_output(&expression.raw_expressions[..176], 2)
            .unwrap();
        assert_eq!(*output, direct, "tier CrowdLod2 must evaluate LOD 2");
        assert!(
            !world
                .get::<PersonaDirtyFlags>(entity)
                .unwrap()
                .expression_dirty
        );
    }

    #[test]
    fn out_of_range_tier_leaves_dirty_and_output_untouched() {
        let Some(path) = reference_face() else {
            return;
        };
        let bytes = std::fs::read(&path).unwrap();
        let mut document = DnaV28Character::from_bytes(&bytes).unwrap().document;
        document.descriptor.lod_count = 3; // ImpostorLod3 is now out of range.
        let rig = DnaV28Rig::new(DnaV28Character { document });
        let expression = face_expression();
        let sentinel = PersonaRigOutput::default();

        let mut world = World::new();
        let mut schedule = Schedule::default();
        schedule.add_systems(evaluate_dirty_dna_v28_personas_system);
        let entity = world
            .spawn((
                rig,
                expression,
                PersonaLodTier::ImpostorLod3,
                PersonaDirtyFlags {
                    expression_dirty: true,
                    ..PersonaDirtyFlags::clean()
                },
                sentinel.clone(),
            ))
            .id();
        schedule.run(&mut world);

        assert!(
            world
                .get::<PersonaDirtyFlags>(entity)
                .unwrap()
                .expression_dirty
        );
        assert_eq!(*world.get::<PersonaRigOutput>(entity).unwrap(), sentinel);
    }
}
