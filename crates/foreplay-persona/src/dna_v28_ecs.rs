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

use bevy_ecs::prelude::{Component, Local, Query};

use crate::dna_v28_eval::{DnaV28EvalError, DnaV28EvalScratch};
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
        let lod_count = self.character.document().descriptor.lod_count;
        if lod >= lod_count {
            Err(DnaV28EvalError::LodOutOfRange { lod, lod_count })
        } else {
            Ok(lod)
        }
    }

    /// Evaluates this rig for an expression state and LOD tier into reusable
    /// `scratch` and `output` buffers with zero steady-state allocations.
    ///
    /// On error `output` is left untouched.
    pub fn evaluate_for_tier_into(
        &self,
        expression: &PersonaExpressionState,
        tier: PersonaLodTier,
        scratch: &mut DnaV28EvalScratch,
        output: &mut PersonaRigOutput,
    ) -> Result<(), DnaV28EvalError> {
        let lod = self.lod_for_tier(tier)?;
        let raw_count = self.character.document().definition.raw_control_names.len();
        let raw = expression.raw_expressions.get(..raw_count).ok_or(
            DnaV28EvalError::RawControlCount {
                expected: raw_count,
                got: RAW_EXPRESSION_COUNT,
            },
        )?;
        self.character
            .evaluate_persona_output_into(raw, lod, scratch, output)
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
        let mut scratch = DnaV28EvalScratch::new();
        let mut output = PersonaRigOutput::default();
        self.evaluate_for_tier_into(expression, tier, &mut scratch, &mut output)?;
        Ok(output)
    }
}

/// Dirty-only v2.8 evaluation system.
///
/// Queries entities carrying [`DnaV28Rig`], [`PersonaExpressionState`],
/// [`PersonaLodTier`], [`PersonaDirtyFlags`] and [`PersonaRigOutput`].
/// Clean entities are skipped without touching their output. On success the
/// output is updated in place via the cached [`crate::dna_v28_eval::DnaV28EvalPlan`]
/// and system-local [`DnaV28EvalScratch`], and only `expression_dirty` is
/// cleared. On error the previous output is kept and `expression_dirty`
/// remains set.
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
    mut scratch: Local<DnaV28EvalScratch>,
) {
    for (rig, expression, tier, mut dirty, mut output) in &mut query {
        if !dirty.expression_dirty {
            continue;
        }
        if rig
            .evaluate_for_tier_into(expression, *tier, &mut scratch, &mut output)
            .is_ok()
        {
            dirty.expression_dirty = false;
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
        let expected = evaluation_to_persona_output(character.document(), &evaluation).unwrap();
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
        let mut document = DnaV28Character::from_bytes(&bytes).unwrap().into_document();
        document.descriptor.lod_count = 3; // ImpostorLod3 is now out of range.
        let rig = DnaV28Rig::new(DnaV28Character::from_document(document));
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

    #[test]
    fn ecs_system_reuses_output_buffers_across_dirty_ticks() {
        use crate::dna_v28::{
            DnaV28AnimatedMaps, DnaV28Behavior, DnaV28BlendShapeChannels, DnaV28ConditionalTable,
            DnaV28Controls, DnaV28CoordinateSystem, DnaV28Definition, DnaV28Descriptor,
            DnaV28Document, DnaV28JointBehaviorMetadata, DnaV28JointGroup,
            DnaV28JointRepresentation, DnaV28Joints, DnaV28LodMapping, DnaV28PsdMatrix,
            DnaV28SurjectiveMapping,
        };

        let raw_count = 16_usize;
        let joint_count = 8_usize;
        let document = DnaV28Document {
            version: [2, 8],
            descriptor: DnaV28Descriptor {
                name: "ecs_reuse".to_owned(),
                archetype: 0,
                gender: 0,
                age: 28,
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
                    indices: vec![(0..joint_count as u16).collect()],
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
                    indices: vec![Vec::new()],
                },
                gui_control_names: Vec::new(),
                raw_control_names: (0..raw_count).map(|i| format!("r{i}")).collect(),
                joint_names: (0..joint_count).map(|j| format!("j{j}")).collect(),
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
                    psd_count: 1,
                    conditionals: DnaV28ConditionalTable {
                        input_indices: Vec::new(),
                        output_indices: Vec::new(),
                        from_values: Vec::new(),
                        to_values: Vec::new(),
                        slope_values: Vec::new(),
                        cut_values: Vec::new(),
                    },
                    psds: DnaV28PsdMatrix {
                        rows: vec![16],
                        columns: vec![0],
                        values: vec![1.0],
                    },
                },
                joints: DnaV28Joints {
                    row_count: (joint_count * 9) as u16,
                    col_count: 17,
                    joint_groups: vec![DnaV28JointGroup {
                        lods: vec![2],
                        input_indices: vec![0, 16],
                        output_indices: vec![0, 3],
                        values: vec![10.0, 0.0, 0.0, 15.0],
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
            geometry: None,
            descriptor_ext: None,
            joint_behavior_metadata: Some(DnaV28JointBehaviorMetadata {
                joint_representations: vec![
                    DnaV28JointRepresentation {
                        translation: 0,
                        rotation: 0,
                        scale: 0,
                    };
                    joint_count
                ],
            }),
            twist_swing: None,
            rbf: None,
        };

        let rig = DnaV28Rig::new(DnaV28Character::from_document(document));
        let mut expr = PersonaExpressionState::default();
        expr.raw_expressions[0] = 0.5;

        let mut world = World::new();
        let mut schedule = Schedule::default();
        schedule.add_systems(evaluate_dirty_dna_v28_personas_system);
        let entity = world
            .spawn((
                rig.clone(),
                expr,
                PersonaLodTier::HeroLod0,
                PersonaDirtyFlags {
                    expression_dirty: true,
                    ..PersonaDirtyFlags::clean()
                },
                PersonaRigOutput::default(),
            ))
            .id();

        schedule.run(&mut world);
        let psd_ptr = world
            .get::<PersonaRigOutput>(entity)
            .unwrap()
            .psd_values
            .as_ptr();
        let joints_ptr = world
            .get::<PersonaRigOutput>(entity)
            .unwrap()
            .joint_deltas
            .as_ptr();
        assert!((world.get::<PersonaRigOutput>(entity).unwrap().joint_deltas[0].tx - 0.05).abs() < 1e-6);

        // Second dirty tick must reuse existing PersonaRigOutput allocations.
        world
            .get_mut::<PersonaExpressionState>(entity)
            .unwrap()
            .raw_expressions[0] = 0.8;
        world
            .get_mut::<PersonaDirtyFlags>(entity)
            .unwrap()
            .expression_dirty = true;
        schedule.run(&mut world);

        let out = world.get::<PersonaRigOutput>(entity).unwrap();
        assert_eq!(out.psd_values.as_ptr(), psd_ptr);
        assert_eq!(out.joint_deltas.as_ptr(), joints_ptr);
        assert!((out.joint_deltas[0].tx - 0.08).abs() < 1e-6);
        assert!((out.joint_deltas[0].rx - 12.0).abs() < 1e-6);

        // Out-of-range tier on an error must preserve previous output and dirty flag.
        let prev = out.clone();
        *world.get_mut::<PersonaLodTier>(entity).unwrap() = PersonaLodTier::NearLod1;
        world
            .get_mut::<PersonaDirtyFlags>(entity)
            .unwrap()
            .expression_dirty = true;
        schedule.run(&mut world);
        assert!(world.get::<PersonaDirtyFlags>(entity).unwrap().expression_dirty);
        assert_eq!(*world.get::<PersonaRigOutput>(entity).unwrap(), prev);
    }
}
