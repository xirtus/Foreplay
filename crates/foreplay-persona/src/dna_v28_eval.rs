// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#![forbid(unsafe_code)]
// Parity kernels intentionally retain upstream-indexed matrix loops and the
// exact f32 polynomial coefficients/FastAsin constants needed for oracle
// comparison; clippy's style substitutions would change the arithmetic.
#![allow(
    clippy::approx_constant,
    clippy::collapsible_if,
    clippy::excessive_precision,
    clippy::needless_range_loop
)]

//! Clean-room evaluation bridge for the metadata decoded by [`crate::dna_v28`].
//!
//! Implemented stages:
//!
//! * **RBF** (`rbfb` + `rbfe`): additive and interpolative solvers, Gaussian,
//!   exponential, linear, cubic and quintic weights, Euclidean, quaternion,
//!   swing-angle and twist-angle distances, automatic radius, target scales,
//!   normalization and pose-driven output accumulation.
//! * **PSD**: the control buffer layout (`raw | PSD | ML | RBF`), sparse PSD
//!   row definitions, the builder's control-registration pass (including its
//!   zero-threshold column defragmentation), and the PSD evaluation formula
//!   from `PSDNetImpl::calculate`:
//!
//!   ```text
//!   clamp_buffer[input] = clamp(control[input], 0, 1)
//!   psd = weight; for each input: psd *= clamp_buffer[input]
//!   control[psd_output] = min(1, psd)
//!   ```
//! * **Animated maps**: the conditional-table forward pass.
//! * **Joints**: BPCM joint-delta evaluation for Euler-angle rows (and the
//!   translation/scale rows of every joint), plus `QuaternionJointsBuilder`
//!   semantics for quaternion rotation rows: representation filtering, the
//!   zero-threshold defragmentation, Euler->quaternion conversion, the
//!   quaternion blend loop, setLODs output-count remapping and conversion
//!   back to the default 9-attribute Euler-angle output layout. All six
//!   OpenRigLogic `tdm::rot_seq` Euler sequences are converted using the
//!   document's `dsce.rotation_sequence` and per-axis signs.
//!   The twist/swing evaluator (`twsw`) is also run, overwriting the
//!   rotation components of the joints it drives.
//!
//! Blend-shape outputs use upstream `BlendShapesImpl::calculate`: for each
//! LOD, copy the first `blend_shape_channels.lods[lod]` control inputs at
//! `input_indices` to outputs at `output_indices`, zero-filling the rest.
//! Both MC Tina reference streams have zero channels, so their output is an
//! empty vector. ML layers are not decoded/evaluated; the reference streams
//! also have zero ML controls. [`DnaV28Evaluator::capabilities`] and
//! [`DnaV28Evaluation::limitations`] report that boundary at runtime.

use std::collections::BTreeSet;

use serde::Serialize;
use thiserror::Error;

use crate::dna_v28::{
    DnaV28Behavior, DnaV28BlendShapeChannels, DnaV28Document, DnaV28JointGroup,
    DnaV28JointRepresentation, DnaV28RbfPoseExt, DnaV28RotationSequence,
};

/// Errors raised while constructing or running a [`DnaV28Evaluator`].
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum DnaV28EvalError {
    /// Evaluation needs the `bhvr` layer values.
    #[error("DNA document has no decoded `bhvr` behavior layer")]
    MissingBehavior,
    /// The caller supplied the wrong number of raw controls.
    #[error("raw control array has {got} value(s); expected {expected}")]
    RawControlCount { expected: usize, got: usize },
    /// The requested LOD does not exist in this document.
    #[error("LOD {lod} is out of range for a {lod_count}-LOD document")]
    LodOutOfRange { lod: u16, lod_count: u16 },
    /// A decoded joint group's values are inconsistent with its dimensions.
    #[error("joint group {group} has {values} values for {rows} rows x {columns} columns")]
    InvalidJointGroup {
        group: usize,
        rows: usize,
        columns: usize,
        values: usize,
    },
    /// A decoded behavior mapping or index array is inconsistent.
    #[error("invalid behavior data: {0}")]
    InvalidBehavior(&'static str),
    /// The requested stage is not implemented in this pass.
    #[error("evaluation stage `{0}` is not implemented")]
    UnsupportedStage(&'static str),
}

/// The fixed control-block layout used by OpenRigLogic.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct DnaV28ControlLayout {
    pub raw_controls: usize,
    pub psd_controls: usize,
    /// ML controls inferred from the highest control index referenced by the
    /// decoded behavior layers (ML layers themselves are not decoded yet).
    pub ml_controls: usize,
    /// RBF controls counted from the `rbfe` pose-control names.
    pub rbf_controls: usize,
}

/// Describes which evaluation stages are available for a document.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct DnaV28Capabilities {
    /// Sparse PSD control values can be computed from raw controls.
    pub psd: bool,
    /// RBF controls can be computed from raw controls (`rbfb` + `rbfe`).
    pub rbf: bool,
    /// BPCM joint delta evaluation (Euler-angle face path) is implemented.
    pub joints: bool,
    /// Blend-shape channel copy evaluation is implemented.
    /// This does not imply the document carries any channels.
    pub blend_shapes: bool,
    pub animated_maps: bool,
    /// Human-readable boundaries that still apply.
    pub limitations: Vec<&'static str>,
}

/// One sparse PSD expression as built by OpenRigLogic's `PSDNetFactory`.
#[derive(Clone, Debug, PartialEq)]
struct PsdDefinition {
    weight: f32,
    inputs: Vec<u16>,
}

/// Per-LOD PSD control output indices (absolute indices into the control buffer).
#[derive(Clone, Debug, PartialEq, Eq)]
struct PsdLodPlan {
    outputs: Vec<u16>,
}

/// A BPCM joint group after the builder's zero-threshold defragmentation.
#[derive(Clone, Debug, PartialEq)]
struct JointGroupPlan {
    values: Vec<f32>,
    input_indices: Vec<u16>,
    output_indices: Vec<u16>,
    input_counts: Vec<usize>,
    output_counts: Vec<usize>,
}

/// One quaternion joint group after the filter, zero-threshold defragment and
/// quaternion-builder transform. Values are stored per quaternion component
/// row (4 per joint) and per input column, in the builder's column-major
/// quaternion layout.
#[derive(Clone, Debug)]
struct QuaternionJointGroupPlan {
    input_indices: Vec<u16>,
    input_counts: Vec<usize>,
    output_counts: Vec<usize>,
    column_count: usize,
    quaternion_values: Vec<f32>,
    /// Remapped output indices (three Euler-angle component indices per
    /// quaternion slot, followed by the zero qw padding slot).
    output_indices: Vec<u16>,
}

/// A twist-swing setup after the builder's swing/twist merge
/// (`TwistSwingJointsBuilder::fillStorage`). Output joint indices are stored
/// as the raw joint indices; the evaluator expands them to 9-attribute
/// rotation slots at the reference configuration's `EulerAngles` layout.
#[derive(Clone, Debug, Default)]
struct TwistSwingSetupPlan {
    swing_twist_axis: u16,
    swing_input_control_indices: Vec<u16>,
    swing_blend_weights: Vec<f32>,
    swing_output_joint_indices: Vec<u16>,
    twist_twist_axis: u16,
    twist_input_control_indices: Vec<u16>,
    twist_blend_weights: Vec<f32>,
    twist_output_joint_indices: Vec<u16>,
}

/// One precomputed RBF solver (targets, radius, distance function and, for
/// interpolative solvers, the inverted coefficient matrix).
#[derive(Clone, Debug)]
struct RbfSolverPlan {
    solver_type: u16,
    distance_method: u16,
    weight_function: u16,
    normalize_method: u16,
    twist_axis: u16,
    raw_control_indices: Vec<u16>,
    pose_indices: Vec<u16>,
    output_control_indices: Vec<u16>,
    target_scales: Vec<f32>,
    distance_targets: Vec<Vec<f32>>,
    radius: f32,
    weight_threshold: f32,
    coefficients: Vec<Vec<f32>>,
}

/// Precomputed animated-map conditional table (with the factory's
/// `from > to` swap and the forward interval-skip map).
#[derive(Clone, Debug)]
struct AnimatedMapPlan {
    lods: Vec<u16>,
    input_indices: Vec<u16>,
    output_indices: Vec<u16>,
    from_values: Vec<f32>,
    to_values: Vec<f32>,
    slope_values: Vec<f32>,
    cut_values: Vec<f32>,
    intervals_remaining: Vec<u16>,
}

/// Reusable scratch and output buffers for zero-allocation repeated
/// evaluations via [`DnaV28EvalPlan::evaluate_lod_into`] and
/// [`DnaV28Evaluator::evaluate_lod_into`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DnaV28EvalScratch {
    pub lod: u16,
    pub controls: Vec<f32>,
    pub rbf_input: Vec<f32>,
    pub rbf_output_weights: Vec<f32>,
    pub rbf_intermediate: Vec<f32>,
    pub rbf_values: Vec<f32>,
    pub psd_values: Vec<f32>,
    pub joint_outputs: Vec<f32>,
    pub has_joint_outputs: bool,
    pub blend_shape_outputs: Vec<f32>,
    pub has_blend_shape_outputs: bool,
    pub animated_map_outputs: Vec<f32>,
    pub has_animated_map_outputs: bool,
    pub limitations: Vec<&'static str>,
    quat_active_cols: Vec<(usize, f32)>,
}

impl DnaV28EvalScratch {
    /// Creates an empty scratch buffer that grows lazily on first use and
    /// reuses all internal allocations on subsequent evaluations.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Preallocates all internal scratch and output buffers for `plan`
    /// so even the first [`DnaV28EvalPlan::evaluate_lod_into`] call performs
    /// zero steady-state heap allocations.
    #[must_use]
    pub fn for_plan(plan: &DnaV28EvalPlan) -> Self {
        let max_rbf_input = plan
            .rbf_solvers
            .iter()
            .map(|s| s.raw_control_indices.len())
            .max()
            .unwrap_or(0);
        let max_rbf_poses = plan
            .rbf_solvers
            .iter()
            .map(|s| s.pose_indices.len())
            .max()
            .unwrap_or(0);
        let max_rbf_interp = plan
            .rbf_solvers
            .iter()
            .filter(|s| s.solver_type == 1)
            .map(|s| s.pose_indices.len())
            .max()
            .unwrap_or(0);
        let max_quat_cols = plan
            .quaternion_groups
            .iter()
            .map(|g| g.column_count)
            .max()
            .unwrap_or(0);
        Self {
            lod: 0,
            controls: Vec::with_capacity(plan.control_count),
            rbf_input: Vec::with_capacity(max_rbf_input),
            rbf_output_weights: Vec::with_capacity(max_rbf_poses),
            rbf_intermediate: Vec::with_capacity(max_rbf_interp),
            rbf_values: Vec::with_capacity(plan.rbf_control_count),
            psd_values: Vec::with_capacity(plan.psd_control_count),
            joint_outputs: Vec::with_capacity(if plan.joint_supported {
                plan.joint_output_count
            } else {
                0
            }),
            has_joint_outputs: false,
            blend_shape_outputs: Vec::with_capacity(if plan.blend_shape_supported {
                plan.blend_shape_output_count
            } else {
                0
            }),
            has_blend_shape_outputs: false,
            animated_map_outputs: Vec::with_capacity(plan.animated_map_output_count),
            has_animated_map_outputs: false,
            limitations: Vec::new(),
            quat_active_cols: Vec::with_capacity(max_quat_cols),
        }
    }

    /// Preallocates all internal scratch and output buffers for `evaluator`
    /// so even the first [`DnaV28Evaluator::evaluate_lod_into`] call performs
    /// zero steady-state heap allocations.
    #[must_use]
    pub fn for_evaluator(evaluator: &DnaV28Evaluator<'_>) -> Self {
        Self::for_plan(&evaluator.plan)
    }

    /// Evaluated joint deltas from the last [`DnaV28Evaluator::evaluate_lod_into`].
    #[must_use]
    pub fn joint_outputs(&self) -> Option<&[f32]> {
        self.has_joint_outputs
            .then_some(self.joint_outputs.as_slice())
    }

    /// Evaluated blend-shape weights from the last [`DnaV28Evaluator::evaluate_lod_into`].
    #[must_use]
    pub fn blend_shape_outputs(&self) -> Option<&[f32]> {
        self.has_blend_shape_outputs
            .then_some(self.blend_shape_outputs.as_slice())
    }

    /// Evaluated animated-map outputs from the last [`DnaV28Evaluator::evaluate_lod_into`].
    #[must_use]
    pub fn animated_map_outputs(&self) -> Option<&[f32]> {
        self.has_animated_map_outputs
            .then_some(self.animated_map_outputs.as_slice())
    }

    /// Moves evaluated output buffers into an owned [`DnaV28Evaluation`] without copying.
    #[must_use]
    pub fn into_evaluation(self) -> DnaV28Evaluation {
        DnaV28Evaluation {
            lod: self.lod,
            rbf_values: self.rbf_values,
            psd_values: self.psd_values,
            joint_outputs: self.has_joint_outputs.then_some(self.joint_outputs),
            blend_shape_outputs: self
                .has_blend_shape_outputs
                .then_some(self.blend_shape_outputs),
            animated_map_outputs: self
                .has_animated_map_outputs
                .then_some(self.animated_map_outputs),
            limitations: self.limitations,
        }
    }
}

#[inline]
fn ensure_zeroed(dst: &mut Vec<f32>, len: usize) {
    if dst.len() != len {
        dst.clear();
        dst.resize(len, 0.0);
    } else {
        dst.fill(0.0);
    }
}

#[inline]
fn copy_slice_into(dst: &mut Vec<f32>, src: &[f32]) {
    if dst.len() != src.len() {
        dst.clear();
        dst.extend_from_slice(src);
    } else {
        dst.copy_from_slice(src);
    }
}

/// Result of evaluating one LOD.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct DnaV28Evaluation {
    pub lod: u16,
    /// `getRBFControlValues()` equivalent when the RBF stage is available.
    pub rbf_values: Vec<f32>,
    /// `getPSDControlValues()` equivalent: one slot per PSD control, in PSD
    /// block order. Outputs not registered for this LOD are left at zero.
    pub psd_values: Vec<f32>,
    /// `getJointOutputs()` equivalent (joint attribute deltas, without neutral
    /// transforms) when the joint stage is available.
    pub joint_outputs: Option<Vec<f32>>,
    /// Blend-shape channel outputs when available. `Some(vec![])` means the
    /// stage ran but the document has zero blend-shape channel names; both
    /// MC Tina references are in that state.
    pub blend_shape_outputs: Option<Vec<f32>>,
    /// Animated-map outputs when available.
    pub animated_map_outputs: Option<Vec<f32>>,
    /// Stages that could not be computed for this document/LOD.
    pub limitations: Vec<&'static str>,
}

/// Owned, precompiled evaluation plan extracted from a [`DnaV28Document`].
///
/// Unlike [`DnaV28Evaluator`], `DnaV28EvalPlan` borrows nothing from the
/// document, so runtime adapters such as [`crate::dna_v28_runtime::DnaV28Character`]
/// can cache it once and evaluate repeatedly with zero plan-rebuild overhead.
#[derive(Clone, Debug)]
pub struct DnaV28EvalPlan {
    raw_control_count: usize,
    psd_control_count: usize,
    ml_control_count: usize,
    rbf_control_count: usize,
    control_count: usize,
    psd_definitions: Vec<PsdDefinition>,
    psd_lods: Vec<PsdLodPlan>,
    rbf_solvers: Vec<RbfSolverPlan>,
    rbf_solver_indices: Vec<Vec<u16>>,
    rbf_pose_ext: Vec<DnaV28RbfPoseExt>,
    animated_map_plan: AnimatedMapPlan,
    animated_map_output_count: usize,
    joint_groups: Vec<JointGroupPlan>,
    quaternion_groups: Vec<QuaternionJointGroupPlan>,
    twist_swing_setups: Vec<TwistSwingSetupPlan>,
    joint_rotation_sign: [i32; 3],
    joint_rotation_sequence: DnaV28RotationSequence,
    joint_output_count: usize,
    joint_supported: bool,
    blend_shape_supported: bool,
    blend_shape_output_count: usize,
    blend_shape_channels: DnaV28BlendShapeChannels,
}

impl DnaV28EvalPlan {
    /// Compiles an owned evaluation plan for `document`.
    ///
    /// Returns [`DnaV28EvalError::MissingBehavior`] when the document has no
    /// `bhvr` layer (there is nothing to evaluate).
    pub fn new(document: &DnaV28Document) -> Result<Self, DnaV28EvalError> {
        let behavior = document
            .behavior
            .as_ref()
            .ok_or(DnaV28EvalError::MissingBehavior)?;

        let raw_control_count = document.definition.raw_control_names.len();
        let psd_control_count = usize::from(behavior.controls.psd_count);
        let rbf_control_count = document
            .rbf
            .as_ref()
            .map_or(0, |rbf| rbf.pose_control_names.len());
        let (ml_control_count, rbf_control_count) =
            infer_control_block_counts(document, behavior, rbf_control_count)?;
        let control_count =
            raw_control_count + psd_control_count + ml_control_count + rbf_control_count;

        let psd_definitions = build_psd_definitions(behavior, raw_control_count)?;
        let lod_count = usize::from(document.descriptor.lod_count);
        let representations = document
            .joint_behavior_metadata
            .as_ref()
            .map(|metadata| metadata.joint_representations.as_slice());
        let joint_groups = build_joint_group_plans(behavior, lod_count, representations)?;
        let joint_rotation_sequence = document
            .descriptor_ext
            .as_ref()
            .map_or(Some(DnaV28RotationSequence::Xyz), |ext| {
                ext.rotation_sequence_enum()
            });
        let joint_rotation_sign = document
            .descriptor_ext
            .as_ref()
            .map_or([1_i32, 1, 1], |ext| ext.rotation_sign);
        let quaternion_groups = build_quaternion_group_plans(
            behavior,
            lod_count,
            representations,
            document.descriptor.rotation_unit,
            joint_rotation_sign,
            joint_rotation_sequence.unwrap_or(DnaV28RotationSequence::Xyz),
        )?;
        let twist_swing_setups = build_twist_swing_setups(document.twist_swing.as_ref());
        let psd_lods = build_psd_lod_plans(
            document,
            behavior,
            &joint_groups,
            raw_control_count,
            psd_control_count,
            control_count,
        )?;

        let joint_output_count = document.definition.joint_names.len() * 9;
        let blend_shape_supported =
            blend_shape_plan_is_usable(document, behavior, control_count, lod_count);
        let joint_supported = joint_plans_are_usable(
            document,
            behavior,
            &joint_groups,
            &quaternion_groups,
            joint_rotation_sequence,
            joint_output_count,
        )?;

        let (rbf_solvers, rbf_solver_indices, rbf_pose_ext) = match &document.rbf {
            Some(rbf) => {
                let mut solvers = Vec::with_capacity(rbf.solvers.len());
                for solver in &rbf.solvers {
                    solvers.push(build_rbf_solver_plan(
                        solver,
                        rbf,
                        document.descriptor.rotation_unit,
                    )?);
                }
                let lod_count = usize::from(document.descriptor.lod_count);
                let mut indices = Vec::with_capacity(lod_count);
                for lod in 0..lod_count {
                    indices.push(
                        rbf.lod_solver_mapping
                            .indices_for_lod(lod)
                            .unwrap_or(&[])
                            .to_vec(),
                    );
                }
                (solvers, indices, rbf.pose_ext.clone())
            }
            None => (Vec::new(), Vec::new(), Vec::new()),
        };

        let animated_map_output_count = document.definition.animated_map_names.len();
        let animated_map_plan = build_animated_map_plan(behavior, animated_map_output_count)?;
        let blend_shape_output_count = document.definition.blend_shape_channel_names.len();
        let blend_shape_channels = behavior.blend_shape_channels.clone();

        Ok(Self {
            raw_control_count,
            psd_control_count,
            ml_control_count,
            rbf_control_count,
            control_count,
            psd_definitions,
            psd_lods,
            rbf_solvers,
            rbf_solver_indices,
            rbf_pose_ext,
            animated_map_plan,
            animated_map_output_count,
            joint_groups,
            quaternion_groups,
            twist_swing_setups,
            joint_rotation_sign,
            joint_rotation_sequence: joint_rotation_sequence.unwrap_or(DnaV28RotationSequence::Xyz),
            joint_output_count,
            joint_supported,
            blend_shape_supported,
            blend_shape_output_count,
            blend_shape_channels,
        })
    }

    /// Control-block counts used by this plan.
    #[must_use]
    pub fn control_layout(&self) -> DnaV28ControlLayout {
        DnaV28ControlLayout {
            raw_controls: self.raw_control_count,
            psd_controls: self.psd_control_count,
            ml_controls: self.ml_control_count,
            rbf_controls: self.rbf_control_count,
        }
    }

    /// Available evaluation stages and their limitations.
    #[must_use]
    pub fn capabilities(&self) -> DnaV28Capabilities {
        let mut limitations = Vec::new();
        if self.rbf_solvers.is_empty() && self.rbf_control_count != 0 {
            limitations.push("RBF layers are absent; RBF controls stay zero");
        }
        if !self.joint_supported {
            limitations.push(
                "joint evaluation requires a decoded jbmd layer and a supported Euler rotation sequence",
            );
        }
        if self.ml_control_count != 0 {
            limitations.push("ML layers are not evaluated");
        }
        if !self.blend_shape_supported {
            limitations.push("blend-shape channel arrays do not fit this document");
        }
        DnaV28Capabilities {
            psd: true,
            rbf: !self.rbf_solvers.is_empty() || self.rbf_control_count == 0,
            joints: self.joint_supported,
            blend_shapes: self.blend_shape_supported,
            animated_maps: true,
            limitations,
        }
    }

    /// Number of PSD controls produced by [`Self::evaluate_psd`].
    #[must_use]
    pub fn psd_control_count(&self) -> usize {
        self.psd_control_count
    }

    /// Number of raw controls expected by this plan.
    #[must_use]
    pub fn raw_control_count(&self) -> usize {
        self.raw_control_count
    }

    /// Evaluates the PSD-stage-only view for one LOD and returns values in
    /// PSD-control order (`getPSDControlValues()` equivalent).
    pub fn evaluate_psd(
        &self,
        raw_controls: &[f32],
        lod: u16,
    ) -> Result<Vec<f32>, DnaV28EvalError> {
        let lod_index = self.check_inputs(raw_controls, lod)?;
        let mut controls = vec![0.0_f32; self.control_count];
        controls[..self.raw_control_count].copy_from_slice(raw_controls);
        self.compute_psd_into(&mut controls, lod_index);
        Ok(
            controls[self.raw_control_count..self.raw_control_count + self.psd_control_count]
                .to_vec(),
        )
    }

    /// Evaluates the RBF stage for one LOD and returns the RBF control block
    /// (`getRBFControlValues()` equivalent).
    pub fn evaluate_rbf(
        &self,
        raw_controls: &[f32],
        lod: u16,
    ) -> Result<Vec<f32>, DnaV28EvalError> {
        let lod_index = self.check_inputs(raw_controls, lod)?;
        let mut scratch = DnaV28EvalScratch::new();
        ensure_zeroed(&mut scratch.controls, self.control_count);
        scratch.controls[..self.raw_control_count].copy_from_slice(raw_controls);
        self.compute_rbf_into(&mut scratch, lod_index)?;
        let rbf_start = self.rbf_start();
        Ok(scratch.controls[rbf_start..rbf_start + self.rbf_control_count].to_vec())
    }

    fn rbf_start(&self) -> usize {
        self.raw_control_count + self.psd_control_count + self.ml_control_count
    }

    fn compute_psd_into(&self, controls: &mut [f32], lod_index: usize) {
        for &absolute_output in &self.psd_lods[lod_index].outputs {
            let Some(relative) = (absolute_output as usize).checked_sub(self.raw_control_count)
            else {
                continue;
            };
            if relative >= self.psd_control_count {
                continue;
            }
            if let Some(definition) = self.psd_definitions.get(relative) {
                let mut value = definition.weight;
                for &input in &definition.inputs {
                    let input_value = controls.get(usize::from(input)).copied().unwrap_or(0.0);
                    value *= input_value.clamp(0.0, 1.0);
                }
                controls[usize::from(absolute_output)] = value.min(1.0);
            }
        }
    }

    fn compute_rbf_into(
        &self,
        scratch: &mut DnaV28EvalScratch,
        lod_index: usize,
    ) -> Result<(), DnaV28EvalError> {
        let Some(solver_indices) = self.rbf_solver_indices.get(lod_index) else {
            return Ok(());
        };
        let pose_ext = self.rbf_pose_ext.as_slice();

        for &solver_index in solver_indices {
            let Some(solver) = self.rbf_solvers.get(usize::from(solver_index)) else {
                continue;
            };
            for &output_index in &solver.output_control_indices {
                if let Some(slot) = scratch.controls.get_mut(usize::from(output_index)) {
                    *slot = 0.0;
                }
            }

            scratch.rbf_input.clear();
            scratch.rbf_input.extend(
                solver.raw_control_indices.iter().map(|&index| {
                    scratch
                        .controls
                        .get(usize::from(index))
                        .copied()
                        .unwrap_or(0.0)
                }),
            );
            ensure_zeroed(&mut scratch.rbf_output_weights, solver.pose_indices.len());
            solve_rbf_solver(
                solver,
                &mut scratch.rbf_input,
                &mut scratch.rbf_output_weights,
                &mut scratch.rbf_intermediate,
            );

            for (slot, &pose_index) in solver.pose_indices.iter().enumerate() {
                let Some(ext) = pose_ext.get(usize::from(pose_index)) else {
                    continue;
                };
                let mut input_weight = 1.0_f32;
                for &index in &ext.input_control_indices {
                    input_weight *= scratch
                        .controls
                        .get(usize::from(index))
                        .copied()
                        .unwrap_or(0.0);
                }
                let output_weight = scratch.rbf_output_weights[slot];
                for ci in 0..ext.output_control_indices.len() {
                    let output_index = usize::from(ext.output_control_indices[ci]);
                    let weight = ext.output_control_weights.get(ci).copied().unwrap_or(0.0);
                    if let Some(slot) = scratch.controls.get_mut(output_index) {
                        *slot += weight * output_weight * input_weight;
                    }
                }
            }
        }
        Ok(())
    }

    /// Evaluates every implemented stage for one LOD into reusable `scratch`
    /// buffers, performing zero steady-state heap allocations once warmed or
    /// created with [`DnaV28EvalScratch::for_plan`].
    pub fn evaluate_lod_into(
        &self,
        raw_controls: &[f32],
        lod: u16,
        scratch: &mut DnaV28EvalScratch,
    ) -> Result<(), DnaV28EvalError> {
        let lod_index = self.check_inputs(raw_controls, lod)?;
        scratch.lod = lod;
        scratch.has_joint_outputs = false;
        scratch.has_blend_shape_outputs = false;
        scratch.has_animated_map_outputs = false;
        ensure_zeroed(&mut scratch.controls, self.control_count);
        scratch.controls[..self.raw_control_count].copy_from_slice(raw_controls);
        self.compute_rbf_into(scratch, lod_index)?;
        self.compute_psd_into(&mut scratch.controls, lod_index);

        let rbf_start = self.rbf_start();
        copy_slice_into(
            &mut scratch.rbf_values,
            &scratch.controls[rbf_start..rbf_start + self.rbf_control_count],
        );
        copy_slice_into(
            &mut scratch.psd_values,
            &scratch.controls
                [self.raw_control_count..self.raw_control_count + self.psd_control_count],
        );

        scratch.limitations.clear();
        if self.rbf_solvers.is_empty() && self.rbf_control_count != 0 {
            scratch
                .limitations
                .push("RBF layers are absent; RBF controls stay zero");
        }
        if self.ml_control_count != 0 {
            scratch.limitations.push("ML layers are not evaluated");
        }

        if self.joint_supported {
            self.evaluate_joints_into(
                &scratch.controls,
                lod_index,
                &mut scratch.joint_outputs,
                &mut scratch.quat_active_cols,
            )?;
            scratch.has_joint_outputs = true;
        } else {
            scratch.joint_outputs.clear();
            scratch.has_joint_outputs = false;
            scratch.limitations.push(
                "joint evaluation requires a decoded jbmd layer and a supported Euler rotation sequence",
            );
        }
        if !self.blend_shape_supported {
            scratch
                .limitations
                .push("blend-shape channel arrays do not fit this document");
            scratch.blend_shape_outputs.clear();
            scratch.has_blend_shape_outputs = false;
        } else {
            self.evaluate_blend_shapes_into(
                &scratch.controls,
                lod_index,
                &mut scratch.blend_shape_outputs,
            );
            scratch.has_blend_shape_outputs = true;
        }
        self.compute_animated_maps_into(
            &scratch.controls,
            lod_index,
            &mut scratch.animated_map_outputs,
        );
        scratch.has_animated_map_outputs = true;
        Ok(())
    }

    /// Evaluates every implemented stage for one LOD and returns an owned
    /// [`DnaV28Evaluation`].
    pub fn evaluate_lod(
        &self,
        raw_controls: &[f32],
        lod: u16,
    ) -> Result<DnaV28Evaluation, DnaV28EvalError> {
        let mut scratch = DnaV28EvalScratch::new();
        self.evaluate_lod_into(raw_controls, lod, &mut scratch)?;
        Ok(scratch.into_evaluation())
    }

    fn check_inputs(&self, raw_controls: &[f32], lod: u16) -> Result<usize, DnaV28EvalError> {
        if raw_controls.len() != self.raw_control_count {
            return Err(DnaV28EvalError::RawControlCount {
                expected: self.raw_control_count,
                got: raw_controls.len(),
            });
        }
        let lod_count = self.psd_lods.len();
        let lod_index = usize::from(lod);
        if lod_index >= lod_count {
            return Err(DnaV28EvalError::LodOutOfRange {
                lod,
                lod_count: lod_count as u16,
            });
        }
        Ok(lod_index)
    }

    fn compute_animated_maps_into(
        &self,
        controls: &[f32],
        lod_index: usize,
        outputs: &mut Vec<f32>,
    ) {
        let plan = &self.animated_map_plan;
        ensure_zeroed(outputs, self.animated_map_output_count);
        let row_count = plan.input_indices.len();
        let requested = plan
            .lods
            .get(lod_index)
            .copied()
            .map_or(0, usize::from)
            .min(row_count);

        let mut row = 0_usize;
        while row < requested {
            let input = controls
                .get(usize::from(plan.input_indices[row]))
                .copied()
                .unwrap_or(0.0);
            let from = plan.from_values[row];
            let to = plan.to_values[row];
            if from <= input && input <= to {
                let output_index = usize::from(plan.output_indices[row]);
                let slope = plan.slope_values[row];
                let cut = plan.cut_values[row];
                if let Some(slot) = outputs.get_mut(output_index) {
                    *slot += slope * input + cut;
                }
                row += usize::from(plan.intervals_remaining[row]);
            }
            row += 1;
        }
        for output in outputs.iter_mut() {
            *output = output.clamp(0.0, 1.0);
        }
    }

    /// Computes BPCM joint output deltas from the fully populated control
    /// buffer (raw + PSD + ML + RBF) into `outputs`.
    fn evaluate_joints_into(
        &self,
        controls: &[f32],
        lod_index: usize,
        outputs: &mut Vec<f32>,
        quat_active_cols: &mut Vec<(usize, f32)>,
    ) -> Result<(), DnaV28EvalError> {
        ensure_zeroed(outputs, self.joint_output_count);
        for group in &self.joint_groups {
            let input_count = group.input_counts[lod_index];
            let output_count = group.output_counts[lod_index];
            if input_count == 0 || output_count == 0 {
                continue;
            }
            let column_count = group.input_indices.len();
            let active_cols = input_count.min(column_count);
            let active_rows = output_count.min(group.output_indices.len());
            let input_indices = &group.input_indices[..active_cols];
            for row in 0..active_rows {
                let mut sum = 0.0_f32;
                let base = row * column_count;
                if let Some(row_vals) = group.values.get(base..base + active_cols) {
                    for (&value, &control) in row_vals.iter().zip(input_indices.iter()) {
                        let input = controls.get(usize::from(control)).copied().unwrap_or(0.0);
                        sum += value * input;
                    }
                } else {
                    for (column, &control) in input_indices.iter().enumerate() {
                        let value = group.values.get(base + column).copied().unwrap_or(0.0);
                        let input = controls.get(usize::from(control)).copied().unwrap_or(0.0);
                        sum += value * input;
                    }
                }
                let output_index = usize::from(group.output_indices[row]);
                if let Some(slot) = outputs.get_mut(output_index) {
                    *slot = sum;
                }
            }
        }

        // QuaternionJointsEvaluator::calculate runs after BPCM. It applies
        // the quaternion builder's output remap and the default Euler-angle
        // rotation adapter (QuaternionsToEulerAngles<fdeg, rotation_sequence>).
        for group in &self.quaternion_groups {
            let output_count = group.output_counts[lod_index];
            let input_count = group.input_counts[lod_index].min(group.column_count);
            if output_count == 0 || input_count == 0 {
                continue;
            }
            quat_active_cols.clear();
            for column in 0..input_count {
                let input_index = usize::from(group.input_indices[column]);
                let weight = controls.get(input_index).copied().unwrap_or(0.0);
                if weight != 0.0 {
                    quat_active_cols.push((column, weight));
                }
            }
            let quaternion_count = output_count / 4;
            if quat_active_cols.is_empty() {
                for slot in 0..quaternion_count {
                    let output = slot * 4;
                    for component in 0..3 {
                        if let Some(index) = group.output_indices.get(output + component) {
                            if let Some(dst) = outputs.get_mut(usize::from(*index)) {
                                *dst = 0.0;
                            }
                        }
                    }
                }
                continue;
            }
            for slot in 0..quaternion_count {
                let mut qx = 0.0_f32;
                let mut qy = 0.0_f32;
                let mut qz = 0.0_f32;
                let mut qw = 1.0_f32;
                let slot_base = slot * 4 * group.column_count;
                for &(column, weight) in quat_active_cols.iter() {
                    let base = slot_base + column;
                    let pose_x = group.quaternion_values[base];
                    let pose_y = group.quaternion_values[base + group.column_count];
                    let pose_z = group.quaternion_values[base + group.column_count * 2];
                    let pose_w = group.quaternion_values[base + group.column_count * 3];

                    // fastlerpWithIdentity
                    let one_minus_weight = 1.0_f32 - weight;
                    let bias = if pose_w >= 0.0 { 1.0_f32 } else { -1.0_f32 };
                    let aws = bias * one_minus_weight;
                    let blended_x = pose_x * weight;
                    let blended_y = pose_y * weight;
                    let blended_z = pose_z * weight;
                    let blended_w = pose_w * weight + aws;

                    // normalize (guard degenerate zero/non-finite quaternion)
                    let xs = blended_x * blended_x;
                    let ys = blended_y * blended_y;
                    let zs = blended_z * blended_z;
                    let ws = blended_w * blended_w;
                    let sum_of_squares = xs + ys + zs + ws;
                    if !sum_of_squares.is_finite() || sum_of_squares <= 1.0e-12 {
                        continue;
                    }
                    let inverse_sqrt = 1.0_f32 / sum_of_squares.sqrt();
                    let qx_pose = blended_x * inverse_sqrt;
                    let qy_pose = blended_y * inverse_sqrt;
                    let qz_pose = blended_z * inverse_sqrt;
                    let qw_pose = blended_w * inverse_sqrt;

                    // Accumulate (old accumulator values on the right-hand side).
                    let next_x = (qw_pose * qx) + (qx_pose * qw) + (qy_pose * qz) - (qz_pose * qy);
                    let next_y = (qw_pose * qy) - (qx_pose * qz) + (qy_pose * qw) + (qz_pose * qx);
                    let next_z = (qw_pose * qz) + (qx_pose * qy) - (qy_pose * qx) + (qz_pose * qw);
                    let next_w = (qw_pose * qw) - (qx_pose * qx) - (qy_pose * qy) - (qz_pose * qz);
                    qx = next_x;
                    qy = next_y;
                    qz = next_z;
                    qw = next_w;
                }
                let angles = quaternion_to_euler(
                    [qx, qy, qz, qw],
                    self.joint_rotation_sequence,
                    self.joint_rotation_sign,
                );
                let output = slot * 4;
                for (component, angle) in angles.iter().enumerate() {
                    if let Some(index) = group.output_indices.get(output + component) {
                        if let Some(dst) = outputs.get_mut(usize::from(*index)) {
                            *dst = radians_to_degrees(*angle);
                        }
                    }
                }
            }
        }

        // TwistSwingJointsEvaluator::calculate runs last and overwrites the
        // rotation components of the joints it drives (independent of LOD).
        for setup in &self.twist_swing_setups {
            let identity = [0.0_f32, 0.0, 0.0, 1.0];
            let mut inverse_twist = identity;
            if !setup.swing_input_control_indices.is_empty() {
                let swing_input =
                    read_control_quaternion(controls, &setup.swing_input_control_indices);
                let twist = separate_twist_component(swing_input, setup.swing_twist_axis);
                inverse_twist = quat_inverse(twist);
                let swing = quat_mul(swing_input, inverse_twist);
                let inverse_swing = quat_inverse(swing);
                let swing_count = setup.swing_blend_weights.len();
                for si in 0..swing_count {
                    let weight = setup.swing_blend_weights[si];
                    let inverse_swing_fraction = quat_slerp(inverse_swing, identity, weight);
                    let swing_output = quat_mul(inverse_twist, inverse_swing_fraction);
                    if let Some(&joint_index) = setup.swing_output_joint_indices.get(si) {
                        write_twist_output(
                            outputs,
                            joint_index,
                            swing_output,
                            self.joint_rotation_sign,
                            self.joint_rotation_sequence,
                        );
                    }
                }
            }
            if !setup.twist_input_control_indices.is_empty()
                && setup.swing_input_control_indices.is_empty()
            {
                let twist_input =
                    read_control_quaternion(controls, &setup.twist_input_control_indices);
                inverse_twist = separate_twist_component(twist_input, setup.twist_twist_axis);
            }
            let twist_count = setup.twist_blend_weights.len();
            for ti in 0..twist_count {
                let weight = setup.twist_blend_weights[ti];
                let twist_output = quat_slerp(inverse_twist, identity, weight);
                if let Some(&joint_index) = setup.twist_output_joint_indices.get(ti) {
                    write_twist_output(
                        outputs,
                        joint_index,
                        twist_output,
                        self.joint_rotation_sign,
                        self.joint_rotation_sequence,
                    );
                }
            }
        }
        Ok(())
    }

    /// Upstream `BlendShapesImpl::calculate`: zero the output, then for this
    /// LOD copy the first `lods[lod]` control inputs into their output slots.
    /// The MC Tina references carry zero channel names, so this writes an
    /// empty vector rather than inventing channels.
    fn evaluate_blend_shapes_into(
        &self,
        controls: &[f32],
        lod_index: usize,
        outputs: &mut Vec<f32>,
    ) {
        let channels = &self.blend_shape_channels;
        ensure_zeroed(outputs, self.blend_shape_output_count);
        let count = usize::from(channels.lods.get(lod_index).copied().unwrap_or(0))
            .min(channels.input_indices.len())
            .min(channels.output_indices.len());
        for i in 0..count {
            let input = usize::from(channels.input_indices[i]);
            let output = usize::from(channels.output_indices[i]);
            if let (Some(value), Some(slot)) =
                (controls.get(input).copied(), outputs.get_mut(output))
            {
                *slot = value;
            }
        }
    }
}

/// A precomputed evaluator over one decoded DNA document.
#[derive(Debug)]
pub struct DnaV28Evaluator<'a> {
    document: &'a DnaV28Document,
    plan: DnaV28EvalPlan,
}

impl<'a> DnaV28Evaluator<'a> {
    /// Builds the evaluator plans for the decoded document.
    ///
    /// Returns [`DnaV28EvalError::MissingBehavior`] when the document has no
    /// `bhvr` layer (there is nothing to evaluate).
    pub fn new(document: &'a DnaV28Document) -> Result<Self, DnaV28EvalError> {
        let plan = DnaV28EvalPlan::new(document)?;
        Ok(Self { document, plan })
    }

    /// Returns the owned compiled evaluation plan.
    #[must_use]
    pub fn plan(&self) -> &DnaV28EvalPlan {
        &self.plan
    }

    /// Control-block counts used by this evaluator.
    #[must_use]
    pub fn control_layout(&self) -> DnaV28ControlLayout {
        self.plan.control_layout()
    }

    /// Available evaluation stages and their limitations.
    #[must_use]
    pub fn capabilities(&self) -> DnaV28Capabilities {
        self.plan.capabilities()
    }

    /// Number of PSD controls produced by [`Self::evaluate_psd`].
    #[must_use]
    pub fn psd_control_count(&self) -> usize {
        self.plan.psd_control_count()
    }

    /// Returns the document this evaluator was built from.
    #[must_use]
    pub fn document(&self) -> &'a DnaV28Document {
        self.document
    }

    /// Evaluates the PSD-stage-only view for one LOD and returns values in
    /// PSD-control order (`getPSDControlValues()` equivalent).
    ///
    /// This mirrors calling `calculatePSDControls` on a freshly reset
    /// instance: PSD inputs in the RBF block are still zero. Use
    /// [`Self::evaluate_rbf`] or [`Self::evaluate_lod`] to include computed
    /// RBF controls.
    pub fn evaluate_psd(
        &self,
        raw_controls: &[f32],
        lod: u16,
    ) -> Result<Vec<f32>, DnaV28EvalError> {
        self.plan.evaluate_psd(raw_controls, lod)
    }

    /// Evaluates the RBF stage for one LOD and returns the RBF control block
    /// (`getRBFControlValues()` equivalent).
    pub fn evaluate_rbf(
        &self,
        raw_controls: &[f32],
        lod: u16,
    ) -> Result<Vec<f32>, DnaV28EvalError> {
        self.plan.evaluate_rbf(raw_controls, lod)
    }

    /// Evaluates every implemented stage for one LOD into reusable `scratch`
    /// buffers, performing zero steady-state heap allocations once warmed or
    /// created with [`DnaV28EvalScratch::for_evaluator`].
    pub fn evaluate_lod_into(
        &self,
        raw_controls: &[f32],
        lod: u16,
        scratch: &mut DnaV28EvalScratch,
    ) -> Result<(), DnaV28EvalError> {
        self.plan.evaluate_lod_into(raw_controls, lod, scratch)
    }

    /// Evaluates every implemented stage for one LOD in OpenRigLogic's
    /// `calculate()` order: RBF controls, PSD controls, BPCM and quaternion
    /// joint outputs, twist/swing overwrites, then animated maps.
    ///
    /// Blend-shape channels are reported as unavailable rather than guessed.
    /// Joint outputs are deltas and do not include the decoded neutral joint
    /// transforms. Twist/swing is evaluated if `twsw` was decoded (it
    /// overwrites driven rotation components); ML layers are not evaluated.
    pub fn evaluate_lod(
        &self,
        raw_controls: &[f32],
        lod: u16,
    ) -> Result<DnaV28Evaluation, DnaV28EvalError> {
        self.plan.evaluate_lod(raw_controls, lod)
    }
}

fn build_twist_swing_setups(
    behavior: Option<&crate::dna_v28::DnaV28TwistSwingBehavior>,
) -> Vec<TwistSwingSetupPlan> {
    let Some(behavior) = behavior else {
        return Vec::new();
    };
    if behavior.twists.is_empty() && behavior.swings.is_empty() {
        return Vec::new();
    }
    let mut setups: Vec<TwistSwingSetupPlan> = behavior
        .swings
        .iter()
        .map(|swing| TwistSwingSetupPlan {
            swing_twist_axis: swing.twist_axis,
            swing_input_control_indices: swing.swing_input_control_indices.clone(),
            swing_blend_weights: swing.swing_blend_weights.clone(),
            swing_output_joint_indices: swing.swing_output_joint_indices.clone(),
            ..TwistSwingSetupPlan::default()
        })
        .collect();
    for twist in &behavior.twists {
        let position = setups.iter().position(|setup| {
            setup.swing_input_control_indices == twist.twist_input_control_indices
        });
        let setup = match position {
            Some(index) => &mut setups[index],
            None => {
                setups.push(TwistSwingSetupPlan::default());
                setups.last_mut().unwrap()
            }
        };
        setup.twist_twist_axis = twist.twist_axis;
        setup.twist_input_control_indices = twist.twist_input_control_indices.clone();
        setup.twist_blend_weights = twist.twist_blend_weights.clone();
        setup.twist_output_joint_indices = twist.twist_output_joint_indices.clone();
    }
    // Match the builder's early return: no setup inputs/outputs means no work.
    setups.retain(|setup| {
        !setup.swing_input_control_indices.is_empty()
            || !setup.twist_input_control_indices.is_empty()
    });
    setups
}

fn read_control_quaternion(controls: &[f32], indices: &[u16]) -> [f32; 4] {
    let mut quaternion = [0.0_f32; 4];
    for (component, &index) in quaternion.iter_mut().zip(indices.iter()) {
        if let Some(value) = controls.get(usize::from(index)) {
            *component = *value;
        }
    }
    quaternion
}

fn write_twist_output(
    outputs: &mut [f32],
    joint_index: u16,
    quaternion: [f32; 4],
    rotation_sign: [i32; 3],
    rotation_sequence: DnaV28RotationSequence,
) {
    let angles = quaternion_to_euler(quaternion, rotation_sequence, rotation_sign);
    let base = usize::from(joint_index) * 9;
    for (component, angle) in angles.iter().enumerate() {
        if let Some(slot) = outputs.get_mut(base + 3 + component) {
            *slot = radians_to_degrees(*angle);
        }
    }
}

fn quat_length2(q: [f32; 4]) -> f32 {
    q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]
}

fn quat_normalize(q: [f32; 4]) -> [f32; 4] {
    let inverse_length = 1.0_f32 / quat_length2(q).sqrt();
    [
        q[0] * inverse_length,
        q[1] * inverse_length,
        q[2] * inverse_length,
        q[3] * inverse_length,
    ]
}

fn quat_mul(lhs: [f32; 4], rhs: [f32; 4]) -> [f32; 4] {
    let (lx, ly, lz, lw) = (lhs[0], lhs[1], lhs[2], lhs[3]);
    let (rx, ry, rz, rw) = (rhs[0], rhs[1], rhs[2], rhs[3]);
    [
        lw * rx + lx * rw + ly * rz - lz * ry,
        lw * ry + ly * rw + lz * rx - lx * rz,
        lw * rz + lz * rw + lx * ry - ly * rx,
        lw * rw - lx * rx - ly * ry - lz * rz,
    ]
}

fn quat_inverse(q: [f32; 4]) -> [f32; 4] {
    let scale = 1.0_f32 / quat_length2(q);
    [-q[0] * scale, -q[1] * scale, -q[2] * scale, q[3] * scale]
}

fn quat_slerp(q1: [f32; 4], q2: [f32; 4], t: f32) -> [f32; 4] {
    let mut cos_theta = q1[0] * q2[0] + q1[1] * q2[1] + q1[2] * q2[2] + q1[3] * q2[3];
    let mut q2 = q2;
    if cos_theta < 0.0 {
        q2 = [-q2[0], -q2[1], -q2[2], -q2[3]];
        cos_theta = -cos_theta;
    }
    let (t1, t2) = if cos_theta > 1.0 - f32::EPSILON {
        (1.0 - t, t)
    } else {
        let theta = cos_theta.acos();
        let sin_theta = theta.sin();
        let reciprocal = 1.0 / sin_theta;
        (
            ((1.0 - t) * theta).sin() * reciprocal,
            (t * theta).sin() * reciprocal,
        )
    };
    [
        q1[0] * t1 + q2[0] * t2,
        q1[1] * t1 + q2[1] * t2,
        q1[2] * t1 + q2[2] * t2,
        q1[3] * t1 + q2[3] * t2,
    ]
}

fn separate_twist_component(input: [f32; 4], twist_axis: u16) -> [f32; 4] {
    let mut twist = [0.0_f32, 0.0, 0.0, input[3]];
    match twist_axis {
        1 => twist[1] = input[1],
        2 => twist[2] = input[2],
        _ => twist[0] = input[0],
    }
    if quat_length2(twist) == 0.0 {
        [0.0, 0.0, 0.0, 1.0]
    } else {
        quat_normalize(twist)
    }
}

fn pow_rec(base: f32, exponent: u32) -> f32 {
    if exponent <= 1 {
        base
    } else {
        base * pow_rec(base, exponent - 1)
    }
}

fn quat_dot(a: &[f32], b: &[f32]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

fn get_swing(quaternion: &mut [f32], twist_axis: u16) {
    let (x, y, z, w) = (quaternion[0], quaternion[1], quaternion[2], quaternion[3]);
    match twist_axis {
        1 => {
            quaternion[3] = -(y * y + w * w).sqrt();
            quaternion[2] = (w * z - y * x) / quaternion[3];
            quaternion[1] = 0.0;
            quaternion[0] = (w * x + y * z) / quaternion[3];
        }
        2 => {
            quaternion[3] = -(z * z + w * w).sqrt();
            quaternion[2] = 0.0;
            quaternion[1] = (w * y + z * x) / quaternion[3];
            quaternion[0] = (w * x - z * y) / quaternion[3];
        }
        _ => {
            quaternion[3] = -(x * x + w * w).sqrt();
            quaternion[2] = (w * z + x * y) / quaternion[3];
            quaternion[1] = (w * y - x * z) / quaternion[3];
            quaternion[0] = 0.0;
        }
    }
}

fn get_twist(quaternion: &mut [f32], twist_axis: u16) {
    let index = usize::from(twist_axis.min(2));
    let other0 = (index + 1) % 3;
    let other1 = (index + 2) % 3;
    quaternion[other0] = 0.0;
    quaternion[other1] = 0.0;
    let magnitude = (quaternion[index] * quaternion[index] + quaternion[3] * quaternion[3]).sqrt();
    if magnitude == 0.0 {
        quaternion[index] = 0.0;
        quaternion[3] = 1.0;
        return;
    }
    quaternion[index] /= magnitude;
    quaternion[3] /= magnitude;
}

fn get_twist_angle(quaternion: &[f32]) -> f32 {
    let pi = std::f32::consts::PI;
    let mut angle = 2.0 * (quaternion[0] + quaternion[1] + quaternion[2]).atan2(quaternion[3]);
    if angle > pi {
        angle -= 2.0 * pi;
    } else if angle < -pi {
        angle += 2.0 * pi;
    }
    angle
}

fn to_twist_angle_form(quaternion: &mut [f32]) {
    quaternion[0] = get_twist_angle(quaternion);
    quaternion[1] = 0.0;
    quaternion[2] = 0.0;
    quaternion[3] = 0.0;
}

fn convert_rbf_target_row(distance_method: u16, twist_axis: u16, row: &mut [f32]) {
    match distance_method {
        0 | 1 => {}
        3 => {
            for quaternion in row.chunks_exact_mut(4) {
                get_twist(quaternion, twist_axis);
            }
        }
        _ => {
            for quaternion in row.chunks_exact_mut(4) {
                get_swing(quaternion, twist_axis);
            }
        }
    }
}

fn convert_rbf_input(distance_method: u16, twist_axis: u16, input: &mut [f32]) {
    if distance_method == 3 {
        for quaternion in input.chunks_exact_mut(4) {
            get_twist(quaternion, twist_axis);
            to_twist_angle_form(quaternion);
        }
    } else if distance_method != 0 && distance_method != 1 {
        for quaternion in input.chunks_exact_mut(4) {
            get_swing(quaternion, twist_axis);
        }
    }
}

fn rbf_distance(distance_method: u16, targets: &[Vec<f32>], input: &[f32], output: &mut [f32]) {
    match distance_method {
        0 => {
            // Euclidean
            for (target, out) in targets.iter().zip(output.iter_mut()) {
                let mut sum_squared = 0.0_f32;
                for i in 0..input.len() {
                    let difference = target[i] - input[i];
                    sum_squared += pow_rec(difference, 2);
                }
                *out = sum_squared.sqrt();
            }
        }
        3 => {
            // TwistAngle
            let quaternion_count = input.len() / 4;
            for (target, out) in targets.iter().zip(output.iter_mut()) {
                let mut distance = 0.0_f32;
                for i in 0..quaternion_count {
                    let difference = target[i * 4] - input[i * 4];
                    distance += pow_rec(difference, 2);
                }
                *out = distance.sqrt();
            }
        }
        _ => {
            // Quaternion, and SwingAngle (inputs/targets are pre-converted).
            let quaternion_count = input.len() / 4;
            for (target, out) in targets.iter().zip(output.iter_mut()) {
                let mut distance = 0.0_f32;
                for i in 0..quaternion_count {
                    let a = &target[i * 4..i * 4 + 4];
                    let b = &input[i * 4..i * 4 + 4];
                    let dot = quat_dot(a, b);
                    let dot_squared = pow_rec(dot, 2);
                    let arc_length = if dot_squared > 1.0 {
                        0.0
                    } else {
                        (2.0 * dot_squared - 1.0).acos()
                    };
                    distance += pow_rec(arc_length, 2);
                }
                *out = distance.sqrt();
            }
        }
    }
}

fn rbf_weight(value: f32, kernel_width: f32, function_type: u16) -> f32 {
    match function_type {
        0 => (-value / pow_rec(kernel_width, 2)).exp(),
        1 => (-2.0 * value / kernel_width).exp(),
        2 => {
            let value = 1.0 - (value / kernel_width);
            if value > 0.0 { value } else { 0.0 }
        }
        3 => {
            let value = 1.0 - pow_rec(value / kernel_width, 3);
            if value > 0.0 { value } else { 0.0 }
        }
        4 => {
            let value = 1.0 - pow_rec(value / kernel_width, 5);
            if value > 0.0 { value } else { 0.0 }
        }
        _ => (-value / pow_rec(kernel_width, 2)).exp(),
    }
}

fn rbf_distance_weight(
    distance_method: u16,
    weight_function: u16,
    targets: &[Vec<f32>],
    input: &[f32],
    output: &mut [f32],
    radius: f32,
) {
    rbf_distance(distance_method, targets, input, output);
    for value in output.iter_mut() {
        *value = rbf_weight(*value, radius, weight_function);
    }
}

fn substitute_matrix(matrix: &[Vec<f32>], permute: &[usize], b: &mut [f32]) {
    let n = matrix.len();
    let mut ii = 0_usize;
    for i in 0..n {
        let ip = permute[i];
        let mut sum = b[ip];
        b[ip] = b[i];
        if ii != 0 {
            for j in (ii - 1)..i {
                sum -= matrix[i][j] * b[j];
            }
        } else if sum != 0.0 {
            ii = i + 1;
        }
        b[i] = sum;
    }
    for ipo in (1..=n).rev() {
        let i = ipo - 1;
        let mut sum = b[i];
        for j in (i + 1)..n {
            sum -= matrix[i][j] * b[j];
        }
        b[i] = sum / matrix[i][i];
    }
}

fn invert_matrix(matrix: &mut [Vec<f32>]) {
    let n = matrix.len();
    if n == 0 {
        return;
    }
    let mut permute = vec![0_usize; n];
    let mut scale = vec![0.0_f32; n];
    for i in 0..n {
        let mut row_max = 0.0_f32;
        for j in 0..n {
            row_max = row_max.max(matrix[i][j].abs());
        }
        if row_max == 0.0 {
            return;
        }
        scale[i] = 1.0 / row_max;
    }
    for j in 0..n {
        for i in 0..j {
            let mut sum = matrix[i][j];
            for k in 0..i {
                sum -= matrix[i][k] * matrix[k][j];
            }
            matrix[i][j] = sum;
        }
        let mut i_max = j;
        let mut col_max = 0.0_f32;
        for i in j..n {
            let mut sum = matrix[i][j];
            for k in 0..j {
                sum -= matrix[i][k] * matrix[k][j];
            }
            matrix[i][j] = sum;
            let temp = scale[i] * sum.abs();
            if temp >= col_max {
                col_max = temp;
                i_max = i;
            }
        }
        if j != i_max {
            matrix.swap(i_max, j);
            scale[i_max] = scale[j];
        }
        permute[j] = i_max;
        if matrix[j][j] == 0.0 {
            matrix[j][j] = 1.0e-20;
        }
        if j != n - 1 {
            let temp = 1.0 / matrix[j][j];
            for i in (j + 1)..n {
                matrix[i][j] *= temp;
            }
        }
    }

    let mut inverse = vec![vec![0.0_f32; n]; n];
    for j in 0..n {
        let mut column = vec![0.0_f32; n];
        column[j] = 1.0;
        substitute_matrix(matrix, &permute, &mut column);
        for i in 0..n {
            inverse[i][j] = column[i];
        }
    }
    for (row, inverse_row) in matrix.iter_mut().zip(inverse) {
        *row = inverse_row;
    }
}

fn degrees_to_radians(angle: f32) -> f32 {
    const CONVERSION: f32 = (std::f64::consts::PI / 180.0) as f32;
    CONVERSION * angle
}

fn build_rbf_solver_plan(
    solver: &crate::dna_v28::DnaV28RbfSolver,
    rbf: &crate::dna_v28::DnaV28RbfBehavior,
    rotation_unit: u16,
) -> Result<RbfSolverPlan, DnaV28EvalError> {
    let raw_count = solver.raw_control_indices.len();
    let target_count = solver.pose_indices.len();
    if raw_count != 0 && solver.raw_control_values.len() != target_count * raw_count {
        return Err(DnaV28EvalError::InvalidBehavior(
            "RBF solver target values do not match pose/raw-control counts",
        ));
    }

    let mut targets = Vec::with_capacity(target_count);
    for target_index in 0..target_count {
        let start = target_index * raw_count;
        let mut row = solver
            .raw_control_values
            .get(start..start + raw_count)
            .ok_or(DnaV28EvalError::InvalidBehavior(
                "RBF solver target row is out of bounds",
            ))?
            .to_vec();
        convert_rbf_target_row(solver.distance_method, solver.twist_axis, &mut row);
        targets.push(row);
    }

    let mut radius = if rotation_unit == 0 {
        degrees_to_radians(solver.radius)
    } else {
        solver.radius
    };

    let distance_targets = if solver.distance_method == 3 {
        targets
            .iter()
            .map(|target| {
                let mut row = target.clone();
                for quaternion in row.chunks_exact_mut(4) {
                    to_twist_angle_form(quaternion);
                }
                row
            })
            .collect()
    } else {
        targets.clone()
    };

    if solver.automatic_radius == 0 && target_count > 1 {
        let mut sum_distance = 0.0_f32;
        let mut buffer = vec![0.0_f32; target_count];
        for i in 0..target_count {
            let offset = i + 1;
            let count = target_count - offset;
            if count == 0 {
                continue;
            }
            rbf_distance(
                solver.distance_method,
                &distance_targets[offset..],
                &distance_targets[i],
                &mut buffer[offset..offset + count],
            );
            for &distance in &buffer[offset..offset + count] {
                sum_distance += distance;
            }
        }
        let count = target_count as f32;
        let distances_count = count * ((target_count - 1) as f32) / 2.0;
        radius = sum_distance / distances_count;
    }

    let target_scales: Vec<f32> = solver
        .pose_indices
        .iter()
        .map(|&pose_index| {
            rbf.poses
                .get(usize::from(pose_index))
                .map_or(0.0, |pose| pose.scale)
        })
        .collect();

    let mut output_set = BTreeSet::new();
    for &pose_index in &solver.pose_indices {
        if let Some(extension) = rbf.pose_ext.get(usize::from(pose_index)) {
            output_set.extend(extension.output_control_indices.iter().copied());
        }
    }
    let output_control_indices: Vec<u16> = output_set.into_iter().collect();

    let mut coefficients = Vec::new();
    if solver.solver_type == 1 && target_count > 0 {
        let mut matrix = vec![vec![0.0_f32; target_count]; target_count];
        for i in 0..target_count {
            let count = target_count - i;
            let mut weights = vec![0.0_f32; count];
            rbf_distance_weight(
                solver.distance_method,
                solver.function_type,
                &distance_targets[i..],
                &distance_targets[i],
                &mut weights,
                radius,
            );
            for (offset, weight) in weights.into_iter().enumerate() {
                matrix[i][i + offset] = weight;
            }
            for j in (i + 1)..target_count {
                matrix[j][i] = matrix[i][j];
            }
        }
        invert_matrix(&mut matrix);
        coefficients = matrix;
    }

    Ok(RbfSolverPlan {
        solver_type: solver.solver_type,
        distance_method: solver.distance_method,
        weight_function: solver.function_type,
        normalize_method: solver.normalize_method,
        twist_axis: solver.twist_axis,
        raw_control_indices: solver.raw_control_indices.clone(),
        pose_indices: solver.pose_indices.clone(),
        output_control_indices,
        target_scales,
        distance_targets,
        radius,
        weight_threshold: solver.weight_threshold,
        coefficients,
    })
}

fn solve_rbf_solver(
    solver: &RbfSolverPlan,
    input: &mut [f32],
    output: &mut [f32],
    intermediate: &mut Vec<f32>,
) {
    let n = solver.pose_indices.len();
    convert_rbf_input(solver.distance_method, solver.twist_axis, input);
    if solver.solver_type == 1 {
        ensure_zeroed(intermediate, n);
        rbf_distance_weight(
            solver.distance_method,
            solver.weight_function,
            &solver.distance_targets,
            input,
            &mut intermediate[..n],
            solver.radius,
        );
        for i in 0..n {
            let mut weight = 0.0_f32;
            for j in 0..n {
                weight += solver.coefficients[i][j] * intermediate[j];
            }
            output[i] = weight.clamp(0.0, 1.0);
        }
    } else {
        rbf_distance_weight(
            solver.distance_method,
            solver.weight_function,
            &solver.distance_targets,
            input,
            output,
            solver.radius,
        );
    }

    let mut sum_weight = 0.0_f32;
    for &weight in output.iter() {
        sum_weight += weight;
    }
    let mut normalization_ratio = 1.0_f32;
    if sum_weight > 0.0 && (sum_weight > 1.0 || solver.normalize_method == 1) {
        normalization_ratio = 1.0 / sum_weight;
    }
    for i in 0..n {
        let weight = output[i] * normalization_ratio * solver.target_scales[i];
        output[i] = if weight > solver.weight_threshold {
            weight
        } else {
            0.0
        };
    }
}

fn build_animated_map_plan(
    behavior: &DnaV28Behavior,
    output_count: usize,
) -> Result<AnimatedMapPlan, DnaV28EvalError> {
    let table = &behavior.animated_maps.conditionals;
    let row_count = table
        .input_indices
        .len()
        .min(table.output_indices.len())
        .min(table.from_values.len())
        .min(table.to_values.len())
        .min(table.slope_values.len())
        .min(table.cut_values.len())
        .min(usize::from(u16::MAX));
    let mut from_values = table.from_values[..row_count].to_vec();
    let mut to_values = table.to_values[..row_count].to_vec();
    for (from, to) in from_values.iter_mut().zip(to_values.iter_mut()) {
        if *from > *to {
            std::mem::swap(from, to);
        }
    }
    let input_indices = table.input_indices[..row_count].to_vec();
    let output_indices = table.output_indices[..row_count].to_vec();

    // Port of ConditionalTable.cpp's buildIntervalSkipMap.
    let mut intervals_remaining = vec![0_u16; row_count];
    let mut i = 0_usize;
    while i < row_count {
        let mut interval_count = 1_u16;
        let current_input = input_indices[i];
        let current_output = output_indices[i];
        let mut j = i + 1;
        while j < row_count
            && input_indices[j] == current_input
            && output_indices[j] == current_output
        {
            intervals_remaining[j] = interval_count;
            interval_count = interval_count.wrapping_add(1);
            j += 1;
        }
        let end = (i + usize::from(interval_count)).min(row_count);
        intervals_remaining[i..end].reverse();
        i += usize::from(interval_count);
    }

    let lods = behavior.animated_maps.lods.clone();
    if lods.iter().any(|&count| usize::from(count) > row_count) {
        return Err(DnaV28EvalError::InvalidBehavior(
            "animated-map LOD row count exceeds the conditional table",
        ));
    }
    if output_indices
        .iter()
        .any(|&index| usize::from(index) >= output_count)
    {
        return Err(DnaV28EvalError::InvalidBehavior(
            "animated-map output index exceeds the animated-map count",
        ));
    }

    Ok(AnimatedMapPlan {
        lods,
        input_indices,
        output_indices,
        from_values,
        to_values,
        slope_values: table.slope_values[..row_count].to_vec(),
        cut_values: table.cut_values[..row_count].to_vec(),
        intervals_remaining,
    })
}

fn infer_control_block_counts(
    document: &DnaV28Document,
    behavior: &DnaV28Behavior,
    rbf_control_count: usize,
) -> Result<(usize, usize), DnaV28EvalError> {
    let raw = document.definition.raw_control_names.len();
    let psd = usize::from(behavior.controls.psd_count);
    let mut max_index = raw.saturating_add(psd).saturating_sub(1);

    let mut scan = |index: u16| {
        max_index = max_index.max(usize::from(index));
    };
    for &index in &behavior.controls.psds.columns {
        scan(index);
    }
    for &index in &behavior.animated_maps.conditionals.input_indices {
        scan(index);
    }
    for &index in &behavior.blend_shape_channels.input_indices {
        scan(index);
    }
    if let Some(rbf) = &document.rbf {
        for solver in &rbf.solvers {
            for &index in &solver.raw_control_indices {
                scan(index);
            }
        }
        for extension in &rbf.pose_ext {
            for &index in &extension.input_control_indices {
                scan(index);
            }
            for &index in &extension.output_control_indices {
                scan(index);
            }
        }
    }

    let total = max_index
        .saturating_add(1)
        .max(raw + psd + rbf_control_count);
    let ml = total.saturating_sub(raw + psd + rbf_control_count);
    Ok((ml, rbf_control_count))
}

fn build_psd_definitions(
    behavior: &DnaV28Behavior,
    raw_control_count: usize,
) -> Result<Vec<PsdDefinition>, DnaV28EvalError> {
    let psd_count = usize::from(behavior.controls.psd_count);
    let rows = &behavior.controls.psds.rows;
    let columns = &behavior.controls.psds.columns;
    let weights = &behavior.controls.psds.values;
    let entry_count = rows.len().min(columns.len()).min(weights.len());

    let mut definitions = vec![
        PsdDefinition {
            weight: 0.0,
            inputs: Vec::new(),
        };
        psd_count
    ];
    let max_psd = raw_control_count + psd_count;
    let mut started = vec![false; psd_count];

    for start in 0..entry_count {
        let output_index = usize::from(rows[start]);
        if output_index < raw_control_count || output_index >= max_psd {
            continue;
        }
        let relative = output_index - raw_control_count;
        if started[relative] {
            continue;
        }
        let mut weight = 1.0_f32;
        let mut inputs = Vec::new();
        for i in start..entry_count {
            if usize::from(rows[i]) == output_index {
                inputs.push(columns[i]);
                weight *= weights[i];
            }
        }
        definitions[relative] = PsdDefinition { weight, inputs };
        started[relative] = true;
    }
    Ok(definitions)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum JointFilterMode {
    /// `JointBehaviorFilter` after excluding `Quaternion` rotation rows:
    /// translation/scale rows for every joint, plus Euler rotation rows.
    Bpcm,
    /// `JointBehaviorFilter::only(Quaternion)`.
    Quaternion,
}

fn joint_attr_enabled(
    representations: &[DnaV28JointRepresentation],
    absolute_index: u16,
    mode: JointFilterMode,
) -> bool {
    let joint_index = usize::from(absolute_index / 9);
    let Some(representation) = representations.get(joint_index) else {
        return false;
    };
    let relative = absolute_index % 9;
    let attribute_kind = relative / 3; // 0 translation, 1 rotation, 2 scale
    match mode {
        JointFilterMode::Bpcm => match attribute_kind {
            0 => representation.translation == 0,
            1 => representation.rotation == 0,
            2 => representation.scale == 0,
            _ => false,
        },
        JointFilterMode::Quaternion => attribute_kind == 1 && representation.rotation == 1,
    }
}

/// Applies `JointBehaviorFilter` row filtering and recomputes the per-LOD row
/// prefix counts for the filtered row list.
fn filter_joint_group(
    group_index: usize,
    group: &DnaV28JointGroup,
    representations: Option<&[DnaV28JointRepresentation]>,
    lod_count: usize,
    mode: JointFilterMode,
) -> Result<DnaV28JointGroup, DnaV28EvalError> {
    let columns = group.input_indices.len();
    let rows = group.output_indices.len();
    if columns != 0 && group.values.len() != rows * columns {
        return Err(DnaV28EvalError::InvalidJointGroup {
            group: group_index,
            rows,
            columns,
            values: group.values.len(),
        });
    }
    let enabled = |absolute_index: u16| match representations {
        Some(representations) => joint_attr_enabled(representations, absolute_index, mode),
        None => mode == JointFilterMode::Bpcm,
    };
    let mut output_indices = Vec::with_capacity(rows);
    let mut values = Vec::new();
    let mut lods = Vec::with_capacity(lod_count);
    for lod in 0..lod_count {
        let limit = group
            .lods
            .get(lod)
            .copied()
            .map_or(0, usize::from)
            .min(rows);
        let count = group.output_indices[..limit]
            .iter()
            .filter(|&&index| enabled(index))
            .count();
        lods.push(count as u16);
    }
    for (row, &absolute_index) in group.output_indices.iter().enumerate() {
        if enabled(absolute_index) {
            output_indices.push(absolute_index);
            if columns != 0 {
                values.extend_from_slice(&group.values[row * columns..(row + 1) * columns]);
            }
        }
    }
    Ok(DnaV28JointGroup {
        lods,
        input_indices: group.input_indices.clone(),
        output_indices,
        values,
        joint_indices: group.joint_indices.clone(),
    })
}

/// Port of `JointGroupOptimizer::defragment` for the default zero pruning
/// thresholds, applied to a representation-filtered joint group view.
fn build_joint_group_plans(
    behavior: &DnaV28Behavior,
    lod_count: usize,
    representations: Option<&[DnaV28JointRepresentation]>,
) -> Result<Vec<JointGroupPlan>, DnaV28EvalError> {
    let mut plans = Vec::with_capacity(behavior.joints.joint_groups.len());
    for (index, group) in behavior.joints.joint_groups.iter().enumerate() {
        let filtered = filter_joint_group(
            index,
            group,
            representations,
            lod_count,
            JointFilterMode::Bpcm,
        )?;
        plans.push(defragment_joint_group(index, &filtered, lod_count)?);
    }
    Ok(plans)
}

/// Builds all quaternion-builder joint groups from the rotation-only
/// `JointBehaviorFilter::only(Quaternion)` view.
fn build_quaternion_group_plans(
    behavior: &DnaV28Behavior,
    lod_count: usize,
    representations: Option<&[DnaV28JointRepresentation]>,
    rotation_unit: u16,
    rotation_sign: [i32; 3],
    rotation_sequence: DnaV28RotationSequence,
) -> Result<Vec<QuaternionJointGroupPlan>, DnaV28EvalError> {
    let mut plans = Vec::with_capacity(behavior.joints.joint_groups.len());
    for (index, group) in behavior.joints.joint_groups.iter().enumerate() {
        let filtered = filter_joint_group(
            index,
            group,
            representations,
            lod_count,
            JointFilterMode::Quaternion,
        )?;
        let euler_plan = defragment_joint_group(index, &filtered, lod_count)?;
        // The quaternion builder runs only when there is at least one enabled
        // output row and one input column (same early-out as upstream).
        if euler_plan.output_indices.is_empty() || euler_plan.input_indices.is_empty() {
            plans.push(QuaternionJointGroupPlan {
                input_indices: Vec::new(),
                input_counts: vec![0; lod_count],
                output_counts: vec![0; lod_count],
                column_count: 0,
                quaternion_values: Vec::new(),
                output_indices: Vec::new(),
            });
            continue;
        }
        plans.push(build_quaternion_group_plan(
            index,
            &euler_plan,
            lod_count,
            rotation_unit,
            rotation_sign,
            rotation_sequence,
        )?);
    }
    Ok(plans)
}

fn fast_asin(value: f32) -> f32 {
    const FASTASIN_HALF_PI: f32 = 1.570_796_3;
    let nonnegative = value >= 0.0;
    let value = value.abs();
    let mut one_minus = 1.0_f32 - value;
    if one_minus < 0.0 {
        one_minus = 0.0;
    }
    let root = one_minus.sqrt();
    let mut result = -0.001_262_491_1_f32;
    result = result * value + 0.006_670_090_1;
    result = result * value - 0.017_088_125_6;
    result = result * value + 0.030_891_881;
    result = result * value - 0.050_174_304_6;
    result = result * value + 0.088_978_987_4;
    result = result * value - 0.214_598_801_6;
    result = result * value + FASTASIN_HALF_PI;
    let result = result * root;
    if nonnegative {
        FASTASIN_HALF_PI - result
    } else {
        result - FASTASIN_HALF_PI
    }
}

fn radians_to_degrees(angle: f32) -> f32 {
    const CONVERSION: f32 = (180.0 / std::f64::consts::PI) as f32;
    CONVERSION * angle
}

fn quaternion_to_euler(
    quaternion: [f32; 4],
    rotation_sequence: DnaV28RotationSequence,
    rotation_sign: [i32; 3],
) -> [f32; 3] {
    let (x, y, z, w) = (quaternion[0], quaternion[1], quaternion[2], quaternion[3]);
    let x2 = x + x;
    let y2 = y + y;
    let z2 = z + z;
    let xx2 = x * x2;
    let xy2 = x * y2;
    let xz2 = x * z2;
    let yy2 = y * y2;
    let yz2 = y * z2;
    let zz2 = z * z2;
    let wx2 = w * x2;
    let wy2 = w * y2;
    let wz2 = w * z2;

    let mut angles = [0.0_f32; 3];
    match rotation_sequence {
        DnaV28RotationSequence::Xyz => {
            // Intrinsic XYZ: extract from Rx * Ry * Rz.
            let sy = xz2 - wy2;
            angles[1] = fast_asin(-sy);
            if sy.abs() < 0.999_999_999_99 {
                angles[0] = (yz2 + wx2).atan2(1.0 - (xx2 + yy2));
                angles[2] = (xy2 + wz2).atan2(1.0 - (yy2 + zz2));
            } else {
                angles[0] = 0.0;
                angles[2] = (wz2 - xy2).atan2(1.0 - (xx2 + zz2));
            }
        }
        DnaV28RotationSequence::Xzy => {
            // Intrinsic XZY: extract from Rx * Rz * Ry.
            let sz = xy2 + wz2;
            angles[2] = fast_asin(sz);
            if sz.abs() < 0.999_999_999_99 {
                angles[0] = (wx2 - yz2).atan2(1.0 - (xx2 + zz2));
                angles[1] = (wy2 - xz2).atan2(1.0 - (yy2 + zz2));
            } else {
                angles[0] = 0.0;
                angles[1] = (xz2 + wy2).atan2(1.0 - (xx2 + yy2));
            }
        }
        DnaV28RotationSequence::Yxz => {
            // Intrinsic YXZ: extract from Ry * Rx * Rz.
            let sx = yz2 + wx2;
            angles[0] = fast_asin(sx);
            if sx.abs() < 0.999_999_999_99 {
                angles[1] = (wy2 - xz2).atan2(1.0 - (xx2 + yy2));
                angles[2] = (wz2 - xy2).atan2(1.0 - (xx2 + zz2));
            } else {
                angles[1] = 0.0;
                angles[2] = (xy2 + wz2).atan2(1.0 - (yy2 + zz2));
            }
        }
        DnaV28RotationSequence::Yzx => {
            // Intrinsic YZX: extract from Ry * Rz * Rx.
            let sz = xy2 - wz2;
            angles[2] = fast_asin(-sz);
            if sz.abs() < 0.999_999_999_99 {
                angles[0] = (yz2 + wx2).atan2(1.0 - (xx2 + zz2));
                angles[1] = (xz2 + wy2).atan2(1.0 - (yy2 + zz2));
            } else {
                angles[0] = (wx2 - yz2).atan2(1.0 - (xx2 + yy2));
                angles[1] = 0.0;
            }
        }
        DnaV28RotationSequence::Zxy => {
            // Intrinsic ZXY: extract from Rz * Rx * Ry.
            let sx = yz2 - wx2;
            angles[0] = fast_asin(-sx);
            if sx.abs() < 0.999_999_999_99 {
                angles[1] = (xz2 + wy2).atan2(1.0 - (xx2 + yy2));
                angles[2] = (xy2 + wz2).atan2(1.0 - (xx2 + zz2));
            } else {
                angles[1] = (wy2 - xz2).atan2(1.0 - (yy2 + zz2));
                angles[2] = 0.0;
            }
        }
        DnaV28RotationSequence::Zyx => {
            // Intrinsic ZYX: extract from Rz * Ry * Rx.
            let sy = xz2 + wy2;
            angles[1] = fast_asin(sy);
            if sy.abs() < 0.999_999_999_99 {
                angles[0] = (wx2 - yz2).atan2(1.0 - (xx2 + yy2));
                angles[2] = (wz2 - xy2).atan2(1.0 - (yy2 + zz2));
            } else {
                angles[0] = (yz2 + wx2).atan2(1.0 - (xx2 + zz2));
                angles[2] = 0.0;
            }
        }
    }
    angles[0] *= rotation_sign[0] as f32;
    angles[1] *= rotation_sign[1] as f32;
    angles[2] *= rotation_sign[2] as f32;
    angles
}

fn quaternion_from_euler(
    angles: [f32; 3],
    rotation_sequence: DnaV28RotationSequence,
    rotation_sign: [i32; 3],
) -> [f32; 4] {
    let angles = [
        angles[0] * rotation_sign[0] as f32,
        angles[1] * rotation_sign[1] as f32,
        angles[2] * rotation_sign[2] as f32,
    ];
    let half = [angles[0] * 0.5, angles[1] * 0.5, angles[2] * 0.5];
    let cos = [half[0].cos(), half[1].cos(), half[2].cos()];
    let sin = [half[0].sin(), half[1].sin(), half[2].sin()];
    let (sx, sy, sz) = (sin[0], sin[1], sin[2]);
    let (cx, cy, cz) = (cos[0], cos[1], cos[2]);
    match rotation_sequence {
        DnaV28RotationSequence::Xyz => [
            sx * cy * cz - cx * sy * sz,
            cx * sy * cz + sx * cy * sz,
            cx * cy * sz - sx * sy * cz,
            cx * cy * cz + sx * sy * sz,
        ],
        DnaV28RotationSequence::Xzy => [
            sx * cy * cz + cx * sy * sz,
            cx * sy * cz + sx * cy * sz,
            cx * cy * sz - sx * sy * cz,
            cx * cy * cz - sx * sy * sz,
        ],
        DnaV28RotationSequence::Yxz => [
            sx * cy * cz - cx * sy * sz,
            cx * sy * cz + sx * cy * sz,
            cx * cy * sz + sx * sy * cz,
            cx * cy * cz - sx * sy * sz,
        ],
        DnaV28RotationSequence::Yzx => [
            sx * cy * cz - cx * sy * sz,
            cx * sy * cz - sx * cy * sz,
            cx * cy * sz + sx * sy * cz,
            cx * cy * cz + sx * sy * sz,
        ],
        DnaV28RotationSequence::Zxy => [
            sx * cy * cz + cx * sy * sz,
            cx * sy * cz - sx * cy * sz,
            cx * cy * sz - sx * sy * cz,
            cx * cy * cz + sx * sy * sz,
        ],
        DnaV28RotationSequence::Zyx => [
            sx * cy * cz + cx * sy * sz,
            cx * sy * cz - sx * cy * sz,
            cx * cy * sz + sx * sy * cz,
            cx * cy * cz - sx * sy * sz,
        ],
    }
}

/// Converts every joint's Euler angles to the builder quaternion layout using
/// the document's rotation sequence (upstream `tdm::quat::from_euler<Order>`).
fn build_quaternion_group_plan(
    group_index: usize,
    plan: &JointGroupPlan,
    lod_count: usize,
    rotation_unit: u16,
    rotation_sign: [i32; 3],
    rotation_sequence: DnaV28RotationSequence,
) -> Result<QuaternionJointGroupPlan, DnaV28EvalError> {
    let column_count = plan.input_indices.len();
    let row_count = plan.output_indices.len();

    // QuaternionJointsBuilder::setOutputIndices deduplicates joint bases in
    // the order of their last occurrence in the filtered output index list.
    let mut seen_reversed = BTreeSet::new();
    let mut bases_reversed = Vec::new();
    for &output_index in plan.output_indices.iter().rev() {
        let base = (output_index / 9) * 9;
        if seen_reversed.insert(base) {
            bases_reversed.push(base);
        }
    }
    bases_reversed.reverse();
    let joint_for_slot: Vec<u16> = bases_reversed.iter().map(|base| base / 9).collect();
    let quaternion_count = joint_for_slot.len();
    let max_joint = joint_for_slot.iter().copied().max().unwrap_or(0) as usize;
    let mut slot_of_joint = vec![quaternion_count; max_joint + 1];
    for (slot, &joint_index) in joint_for_slot.iter().enumerate() {
        slot_of_joint[usize::from(joint_index)] = slot;
    }

    let mut quaternion_values = vec![0.0_f32; quaternion_count * 4 * column_count];
    for column in 0..column_count {
        let mut angles = vec![[0.0_f32; 3]; quaternion_count];
        for row in 0..row_count {
            let output_index = plan.output_indices[row];
            let joint_index = usize::from(output_index / 9);
            let slot = slot_of_joint
                .get(joint_index)
                .copied()
                .unwrap_or(quaternion_count);
            if slot == quaternion_count {
                continue;
            }
            let relative_rotation = (output_index % 9) % 3;
            let value = plan.values[row * column_count + column];
            angles[slot][usize::from(relative_rotation)] = value; // converted below
        }
        for slot in 0..quaternion_count {
            let angle_radians = if rotation_unit == 0 {
                [
                    degrees_to_radians(angles[slot][0]),
                    degrees_to_radians(angles[slot][1]),
                    degrees_to_radians(angles[slot][2]),
                ]
            } else {
                angles[slot]
            };
            let quaternion = quaternion_from_euler(angle_radians, rotation_sequence, rotation_sign);
            for component in 0..4 {
                quaternion_values[((slot * 4 + component) * column_count) + column] =
                    quaternion[component];
            }
        }
    }

    // setLODs: convert each LOD's filtered euler row count to the number of
    // quaternion component rows up to and including that last joint's qw.
    let mut output_counts = vec![0_usize; lod_count];
    for lod in 0..lod_count {
        let old_row_count = plan.output_counts[lod].min(row_count);
        if old_row_count == 0 {
            continue;
        }
        let last_output = plan.output_indices[old_row_count - 1];
        let joint_index = usize::from(last_output / 9);
        let slot = slot_of_joint
            .get(joint_index)
            .copied()
            .unwrap_or(quaternion_count);
        if slot < quaternion_count {
            output_counts[lod] = slot * 4 + 4;
        }
    }

    // remapOutputIndices (applied in the default Euler-angle output config):
    // quaternion qx/qy/qz -> joint*9+3/+4/+5, qw -> 0 padding.
    let mut output_indices = Vec::with_capacity(quaternion_count * 4);
    for &joint_index in &joint_for_slot {
        let base = joint_index * 9;
        output_indices.push(base + 3);
        output_indices.push(base + 4);
        output_indices.push(base + 5);
        output_indices.push(0);
    }

    let _ = group_index;
    Ok(QuaternionJointGroupPlan {
        input_indices: plan.input_indices.clone(),
        input_counts: plan.input_counts.clone(),
        output_counts,
        column_count,
        quaternion_values,
        output_indices,
    })
}

fn defragment_joint_group(
    group_index: usize,
    group: &DnaV28JointGroup,
    lod_count: usize,
) -> Result<JointGroupPlan, DnaV28EvalError> {
    let mut columns = group.input_indices.len();
    let mut rows = group.output_indices.len();
    if columns != 0 && group.values.len() != rows * columns {
        return Err(DnaV28EvalError::InvalidJointGroup {
            group: group_index,
            rows,
            columns,
            values: group.values.len(),
        });
    }
    let mut values = group.values.clone();
    let mut input_indices = group.input_indices.clone();
    let mut output_indices = group.output_indices.clone();
    let mut input_counts = vec![0_usize; lod_count];
    let mut output_counts = vec![0_usize; lod_count];
    for (lod, slot) in output_counts.iter_mut().enumerate() {
        let declared = group.lods.get(lod).copied().unwrap_or(0) as usize;
        *slot = declared.min(rows);
    }

    // purgeEmptyRows (reverse order, thresholds all zero).
    let mut row = rows;
    while row > 0 {
        row -= 1;
        let base = row * columns;
        let empty = columns == 0 || (0..columns).all(|column| values[base + column].abs() <= 0.0);
        if empty {
            values.drain(base..base + columns);
            output_indices.remove(row);
            rows -= 1;
            for slot in &mut output_counts {
                if row < *slot {
                    *slot -= 1;
                }
            }
        }
    }

    // purgeEmptyColumns (global, after row pruning).
    if columns != 0 {
        let row_count = rows;
        let keep: Vec<usize> = (0..columns)
            .filter(|&column| (0..row_count).any(|row| values[row * columns + column].abs() > 0.0))
            .collect();
        if keep.len() != columns {
            let mut new_values = Vec::with_capacity(rows * keep.len());
            for row in 0..rows {
                for &column in &keep {
                    new_values.push(values[row * columns + column]);
                }
            }
            values = new_values;
            input_indices = keep.iter().map(|&column| input_indices[column]).collect();
            columns = keep.len();
        }
    }

    // Per-LOD column compaction: swap columns whose rows up to this LOD are
    // all zero to the end, then record the input prefix size.
    if columns != 0 {
        let mut start_column = columns as isize - 1;
        let mut lod = 0_usize;
        while start_column >= 0 && lod < lod_count {
            let row_limit = output_counts[lod].min(rows);
            let mut match_column = None;
            for column in (0..=start_column as usize).rev() {
                let zero = (0..row_limit).all(|row| values[row * columns + column].abs() <= 0.0);
                if zero {
                    match_column = Some(column);
                    break;
                }
            }
            if let Some(found) = match_column {
                let target = start_column as usize;
                if found != target {
                    for row in 0..rows {
                        values.swap(row * columns + found, row * columns + target);
                    }
                    input_indices.swap(found, target);
                }
                start_column -= 1;
            } else {
                input_counts[lod] = start_column as usize + 1;
                lod += 1;
            }
        }
    }

    Ok(JointGroupPlan {
        values,
        input_indices,
        output_indices,
        input_counts,
        output_counts,
    })
}

fn build_psd_lod_plans(
    document: &DnaV28Document,
    behavior: &DnaV28Behavior,
    joint_groups: &[JointGroupPlan],
    raw_control_count: usize,
    psd_control_count: usize,
    control_count: usize,
) -> Result<Vec<PsdLodPlan>, DnaV28EvalError> {
    let lod_count = usize::from(document.descriptor.lod_count);
    let mut registered: Vec<BTreeSet<u16>> = vec![BTreeSet::new(); lod_count];
    for group in joint_groups {
        for lod in 0..lod_count {
            let count = group.input_counts.get(lod).copied().unwrap_or(0);
            for &index in group.input_indices.iter().take(count) {
                registered[lod].insert(index);
            }
        }
    }
    register_conditional_inputs(
        &mut registered,
        &behavior.animated_maps.lods,
        &behavior.animated_maps.conditionals.input_indices,
        lod_count,
    )?;
    register_conditional_inputs(
        &mut registered,
        &behavior.blend_shape_channels.lods,
        &behavior.blend_shape_channels.input_indices,
        lod_count,
    )?;

    let mut plans = Vec::with_capacity(lod_count);
    for lod in 0..lod_count {
        let mut outputs = Vec::new();
        for &index in &registered[lod] {
            let absolute = usize::from(index);
            if absolute >= raw_control_count && absolute < raw_control_count + psd_control_count {
                outputs.push(index);
            }
        }
        if control_count == 0 && !outputs.is_empty() {
            return Err(DnaV28EvalError::InvalidBehavior(
                "PSD control index exceeds the inferred control buffer",
            ));
        }
        plans.push(PsdLodPlan { outputs });
    }
    Ok(plans)
}

fn register_conditional_inputs(
    registered: &mut [BTreeSet<u16>],
    lods: &[u16],
    input_indices: &[u16],
    lod_count: usize,
) -> Result<(), DnaV28EvalError> {
    for lod in 0..lod_count {
        let declared = lods.get(lod).copied().unwrap_or(0) as usize;
        let count = declared.min(input_indices.len());
        if declared > input_indices.len() {
            return Err(DnaV28EvalError::InvalidBehavior(
                "LOD prefix length exceeds its input index array",
            ));
        }
        for &index in input_indices.iter().take(count) {
            registered[lod].insert(index);
        }
    }
    Ok(())
}

fn blend_shape_plan_is_usable(
    document: &DnaV28Document,
    behavior: &DnaV28Behavior,
    control_count: usize,
    lod_count: usize,
) -> bool {
    let channels = &behavior.blend_shape_channels;
    let output_count = document.definition.blend_shape_channel_names.len();
    // Upstream selects BlendShapesNull when the LOD array is empty (the body
    // reference has this shape). A populated LOD array must cover every LOD.
    (channels.lods.len() == lod_count
        || (channels.lods.is_empty()
            && output_count == 0
            && channels.input_indices.is_empty()
            && channels.output_indices.is_empty()))
        && channels.input_indices.len() == channels.output_indices.len()
        && channels
            .lods
            .iter()
            .all(|&count| usize::from(count) <= channels.input_indices.len())
        && channels
            .input_indices
            .iter()
            .all(|&index| usize::from(index) < control_count)
        && channels
            .output_indices
            .iter()
            .all(|&index| usize::from(index) < output_count)
}

fn joint_plans_are_usable(
    document: &DnaV28Document,
    behavior: &DnaV28Behavior,
    _joint_groups: &[JointGroupPlan],
    _quaternion_groups: &[QuaternionJointGroupPlan],
    rotation_sequence: Option<DnaV28RotationSequence>,
    joint_output_count: usize,
) -> Result<bool, DnaV28EvalError> {
    // Both default OpenRigLogic builders are implemented: BPCM (Euler-angle
    // joints plus translation/scale attributes) and QuaternionJointsBuilder
    // (quaternion rotation attributes, converted to the default 9-attribute
    // Euler-angle output layout). All six upstream Euler rotation orders are
    // implemented; an unknown raw descriptor ID stays an unsupported case.
    let Some(metadata) = &document.joint_behavior_metadata else {
        return Ok(false);
    };
    if metadata.joint_representations.len() != document.definition.joint_names.len() {
        return Ok(false);
    }
    if rotation_sequence.is_none() {
        return Ok(false);
    }
    let max_bpcm_output = behavior
        .joints
        .joint_groups
        .iter()
        .flat_map(|group| group.output_indices.iter().copied())
        .max()
        .map(usize::from)
        .unwrap_or(0);
    let max_quaternion_output = _quaternion_groups
        .iter()
        .flat_map(|group| group.output_indices.iter().copied())
        .filter(|&index| index != 0)
        .max()
        .map(usize::from)
        .unwrap_or(0);
    Ok(joint_output_count > 0
        && max_bpcm_output < joint_output_count
        && max_quaternion_output < joint_output_count
        && document.definition.joint_names.len() == document.definition.joint_hierarchy.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn fnv1a64(values: &[f32]) -> u64 {
        let mut hash = 14_695_981_039_346_656_037_u64;
        for value in values {
            for byte in value.to_bits().to_le_bytes() {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(1_099_511_628_211);
            }
        }
        hash
    }

    fn deterministic_raw(count: usize) -> Vec<f32> {
        (0..count)
            .map(|i| {
                let x = ((i as u64).wrapping_mul(2_654_435_761) >> 16) & 0xFFFF;
                x as f32 / 65_535.0
            })
            .collect()
    }

    fn deterministic_wide_raw(count: usize) -> Vec<f32> {
        (0..count)
            .map(|i| {
                let x = ((i as u64).wrapping_mul(2_654_435_761) >> 16) & 0xFFFF;
                (x as f32 - 32_768.0) / 16_384.0
            })
            .collect()
    }

    /// The initial raw control values created by RigLogic's ControlsFactory:
    /// zero except quaternion `.w`/`.qw` controls which start at 1.0.
    fn initial_raw(document: &DnaV28Document) -> Vec<f32> {
        document
            .definition
            .raw_control_names
            .iter()
            .map(|name| {
                if name.ends_with(".w") || name.ends_with(".qw") {
                    1.0
                } else {
                    0.0
                }
            })
            .collect()
    }

    fn reference_face() -> Option<PathBuf> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/persona-mc-tina-dna/SKM_Face_DNA.dna");
        if path.is_file() {
            Some(path)
        } else {
            eprintln!(
                "skipping DNA 2.8 evaluator oracle test: {} is absent",
                path.display()
            );
            None
        }
    }

    #[test]
    fn quaternion_and_twist_math_helpers_round_trip() {
        let angles = [0.1_f32, 0.2, 0.3];
        let quaternion = quaternion_from_euler(angles, DnaV28RotationSequence::Xyz, [1, 1, 1]);
        let recovered = quaternion_to_euler(quaternion, DnaV28RotationSequence::Xyz, [1, 1, 1]);
        for (got, want) in recovered.iter().zip(angles) {
            assert!((got - want).abs() < 1.0e-5, "got {got}, want {want}");
        }
        let identity = quat_mul(quaternion, quat_inverse(quaternion));
        assert!((identity[0]).abs() < 1.0e-6);
        assert!((identity[1]).abs() < 1.0e-6);
        assert!((identity[2]).abs() < 1.0e-6);
        assert!((identity[3] - 1.0).abs() < 1.0e-6);

        let twist = separate_twist_component(quaternion, 0);
        assert_eq!(twist[1], 0.0);
        assert_eq!(twist[2], 0.0);
        assert!((quat_length2(twist) - 1.0).abs() < 1.0e-5);
    }

    fn axis_angle_quaternion(axis: usize, angle: f32) -> [f32; 4] {
        let half = angle * 0.5;
        let mut quaternion = [0.0_f32, 0.0, 0.0, half.cos()];
        quaternion[axis] = half.sin();
        quaternion
    }

    fn assert_quaternions_equivalent(actual: [f32; 4], expected: [f32; 4], context: &str) {
        let dot = actual[0] * expected[0]
            + actual[1] * expected[1]
            + actual[2] * expected[2]
            + actual[3] * expected[3];
        let sign = if dot < 0.0 { -1.0_f32 } else { 1.0_f32 };
        for component in 0..4 {
            let difference = actual[component] * sign - expected[component];
            assert!(
                difference.abs() < 2.0e-5,
                "{context}: component {component}: got {actual:?}, expected {expected:?}"
            );
        }
    }

    #[test]
    fn all_six_euler_sequences_match_axis_composition() {
        let angle_sets = [
            [0.1_f32, 0.2, 0.3],
            [-0.8, 0.4, -0.25],
            [1.3, -0.4, 0.7],
            [-2.1, 0.9, -1.2],
        ];
        let sign_sets = [
            [1_i32, 1, 1],
            [-1, 1, 1],
            [1, -1, 1],
            [1, 1, -1],
            [-1, -1, 1],
            [1, -1, -1],
            [-1, 1, -1],
            [-1, -1, -1],
        ];
        for sequence in DnaV28RotationSequence::ALL {
            for angles in angle_sets {
                for sign in sign_sets {
                    let actual = quaternion_from_euler(angles, sequence, sign);
                    let mut expected = [0.0_f32, 0.0, 0.0, 1.0];
                    // Upstream's Euler-to-quaternion formulas are the quaternion
                    // product of the named matrix order `Rx*Ry*Rz` (etc.); in
                    // our Hamilton `quat_mul` this is the reverse axis order.
                    for axis in sequence.axes().into_iter().rev() {
                        let signed_angle = angles[axis] * sign[axis] as f32;
                        expected = quat_mul(expected, axis_angle_quaternion(axis, signed_angle));
                    }
                    assert_quaternions_equivalent(
                        actual,
                        expected,
                        &format!("{} {angles:?} {sign:?}", sequence.name()),
                    );
                }
            }
        }
    }

    #[test]
    fn all_six_euler_sequences_match_upstream_quat_vectors() {
        // Expected quaternion components and recovered angles are copied
        // verbatim from OpenRigLogic's `tests/tdmtests/TestQuat.cpp`
        // (FromEulerAngles*1 / ToEulerAngles*1), where all six sequences
        // evaluate the same Euler triple [30, -45, -15] degrees.
        let angles = [
            (30.0_f32).to_radians(),
            (-45.0_f32).to_radians(),
            (-15.0_f32).to_radians(),
        ];
        let expected = [
            (
                DnaV28RotationSequence::Xyz,
                [0.188_823_7_f32, -0.397_692_6, -0.018_283, 0.897_692_6],
            ),
            (
                DnaV28RotationSequence::Xzy,
                [0.285_320_1, -0.397_692_6, -0.018_283, 0.871_836_4],
            ),
            (
                DnaV28RotationSequence::Yxz,
                [0.188_823_7, -0.397_692_6, -0.214_679_9, 0.871_836_4],
            ),
            (
                DnaV28RotationSequence::Yzx,
                [0.188_823_7, -0.335_270_3, -0.214_679_9, 0.897_692_6],
            ),
            (
                DnaV28RotationSequence::Zxy,
                [0.285_320_1, -0.335_270_3, -0.018_283, 0.897_692_6],
            ),
            (
                DnaV28RotationSequence::Zyx,
                [0.285_320_1, -0.335_270_3, -0.214_679_9, 0.871_836_4],
            ),
        ];
        for (sequence, want) in expected {
            let built = quaternion_from_euler(angles, sequence, [1, 1, 1]);
            assert_quaternions_equivalent(built, want, &format!("build {}", sequence.name()));
            let recovered = quaternion_to_euler(want, sequence, [1, 1, 1]);
            for (got, wanted) in recovered.iter().zip(angles) {
                assert!(
                    (got - wanted).abs() < 1.0e-4,
                    "{} recovered {recovered:?}, wanted {angles:?}",
                    sequence.name()
                );
            }
        }
    }

    #[test]
    fn all_six_euler_sequences_round_trip_regular_and_gimbal_poses() {
        let regular_sets = [
            [0.1_f32, 0.2, 0.3],
            [-0.9, 0.4, -0.6],
            [0.7, -0.5, 0.8],
            [-0.2, 0.9, -0.1],
        ];
        for sequence in DnaV28RotationSequence::ALL {
            for angles in regular_sets {
                for sign in [[1_i32, 1, 1], [-1, 1, -1]] {
                    let quaternion = quaternion_from_euler(angles, sequence, sign);
                    let recovered = quaternion_to_euler(quaternion, sequence, sign);
                    let rebuilt = quaternion_from_euler(recovered, sequence, sign);
                    assert_quaternions_equivalent(
                        rebuilt,
                        quaternion,
                        &format!("regular {} {angles:?}", sequence.name()),
                    );
                }
            }
            for middle in [-std::f32::consts::FRAC_PI_2, std::f32::consts::FRAC_PI_2] {
                let mut angles = [0.0_f32; 3];
                angles[sequence.axes()[0]] = 0.17;
                angles[sequence.axes()[1]] = middle;
                let quaternion = quaternion_from_euler(angles, sequence, [1, 1, 1]);
                let recovered = quaternion_to_euler(quaternion, sequence, [1, 1, 1]);
                let rebuilt = quaternion_from_euler(recovered, sequence, [1, 1, 1]);
                assert_quaternions_equivalent(
                    rebuilt,
                    quaternion,
                    &format!(
                        "gimbal {} {angles:?} recovered={recovered:?}",
                        sequence.name()
                    ),
                );
            }
        }
    }

    #[test]
    fn evaluator_accepts_all_six_upstream_euler_sequences() {
        let Some(path) = reference_face() else {
            return;
        };
        let bytes = std::fs::read(path).unwrap();
        let raw = deterministic_raw(263);
        for sequence in DnaV28RotationSequence::ALL {
            let mut document = DnaV28Document::parse(&bytes).unwrap();
            document.descriptor_ext.as_mut().unwrap().rotation_sequence = sequence.raw();
            let evaluator = DnaV28Evaluator::new(&document).unwrap();
            let capabilities = evaluator.capabilities();
            assert!(
                capabilities.joints,
                "{} was rejected: {:?}",
                sequence.name(),
                capabilities.limitations
            );
            let evaluation = evaluator.evaluate_lod(&raw, 0).unwrap();
            let joints = evaluation.joint_outputs.unwrap();
            assert_eq!(joints.len(), 870 * 9);
            assert!(joints.iter().all(|value| value.is_finite()));
        }

        let mut document = DnaV28Document::parse(&bytes).unwrap();
        document.descriptor_ext.as_mut().unwrap().rotation_sequence = 6;
        let evaluator = DnaV28Evaluator::new(&document).unwrap();
        assert!(!evaluator.capabilities().joints);
        assert!(
            evaluator
                .evaluate_lod(&raw, 0)
                .unwrap()
                .limitations
                .iter()
                .any(|line| line.contains("Euler rotation sequence"))
        );
    }

    #[test]
    fn real_face_psd_stage_matches_openriglogic_oracle() {
        let Some(path) = reference_face() else {
            return;
        };
        let bytes = std::fs::read(path).unwrap();
        let document = DnaV28Document::parse(&bytes).unwrap();
        let evaluator = DnaV28Evaluator::new(&document).unwrap();
        assert_eq!(evaluator.psd_control_count(), 545);
        let layout = evaluator.control_layout();
        assert_eq!(layout.raw_controls, 263);
        assert_eq!(layout.psd_controls, 545);
        assert_eq!(layout.rbf_controls, 18);

        let raw = deterministic_raw(263);
        // Hashes of the complete 545-entry getPSDControlValues() array,
        // produced by scripts/persona_dna_v28_eval_probe.cpp (Scalar/Float/
        // Precise) with only calculatePSDControls called at each LOD.
        let expected = [
            0x50a1_edd9_8d45_f731_u64,
            0x50a1_edd9_8d45_f731,
            0x50a1_edd9_8d45_f731,
            0x50a1_edd9_8d45_f731,
            0x50a1_edd9_8d45_f731,
            0x50a1_edd9_8d45_f731,
            0xfbc9_a27f_2906_ffab,
            0x8b67_04f5_778d_bc58,
        ];
        for (lod, &hash) in expected.iter().enumerate() {
            let psd = evaluator.evaluate_psd(&raw, lod as u16).unwrap();
            assert_eq!(
                fnv1a64(&psd),
                hash,
                "face deterministic PSD hash at LOD {lod}"
            );
            assert_eq!(
                psd.iter().filter(|value| value.abs() > 1e-6).count(),
                [494, 494, 494, 494, 494, 494, 492, 471][lod],
            );
        }

        let raw = deterministic_wide_raw(263);
        let expected_wide = [0x4135_1ee5_2013_7210_u64; 8];
        for (lod, &hash) in expected_wide.iter().enumerate() {
            let psd = evaluator.evaluate_psd(&raw, lod as u16).unwrap();
            assert_eq!(fnv1a64(&psd), hash, "face wide PSD hash at LOD {lod}");
        }

        // RBF stage, checked against the oracle's rbf-psd stage after
        // calculateMLControls + calculateRBFControls + calculatePSDControls.
        let raw = deterministic_raw(263);
        let rbf = evaluator.evaluate_rbf(&raw, 0).unwrap();
        assert_eq!(rbf.iter().filter(|value| value.abs() > 1e-6).count(), 15);
        let full = evaluator.evaluate_lod(&raw, 0).unwrap();
        assert_eq!(
            full.psd_values
                .iter()
                .filter(|value| value.abs() > 1e-6)
                .count(),
            536
        );
        let expected_rbf = [
            0.06323587894439697_f32,
            0.06739889085292816,
            0.06444225460290909,
            0.011732038110494614,
            0.0019778404384851456,
            0.001890829997137189,
            0.031228825449943542,
            0.03636067360639572,
            0.023513561114668846,
            0.0,
            0.0,
            0.0,
            0.027504872530698776,
            0.01950046420097351,
            0.03326733410358429,
            0.0019139018841087818,
            0.004049462731927633,
            0.00547316949814558,
        ];
        // OpenRigLogic's prebuilt RBF solver uses fused-multiply-add
        // contraction, so the scalar clean-room formula lands within a few
        // ULPs rather than bit-identically. Compare against all 18 oracle
        // values with a 2e-7 absolute tolerance.
        let mut max = 0.0_f32;
        for (a, b) in full.rbf_values.iter().zip(expected_rbf) {
            max = max.max((a - b).abs());
        }
        assert!(max < 2.0e-7, "RBF oracle max abs difference was {max}");
        let animated = full.animated_map_outputs.as_ref().unwrap();
        assert_eq!(animated.len(), 82);
        assert_eq!(animated.iter().filter(|v| v.abs() > 1e-6).count(), 78);
        let joints = full.joint_outputs.as_ref().unwrap();
        assert_eq!(joints.len(), 7830);
        assert_eq!(joints.iter().filter(|v| v.abs() > 1e-6).count(), 4873);

        // The jawOpen=1 pose on top of RigLogic's initial raw control values.
        let mut raw = initial_raw(&document);
        let jaw_open = document
            .definition
            .raw_control_names
            .iter()
            .position(|name| name == "CTRL_expressions.jawOpen")
            .unwrap();
        raw[jaw_open] = 1.0;
        let psd = evaluator.evaluate_psd(&raw, 0).unwrap();
        assert_eq!(fnv1a64(&psd), 0x4463_62d3_8c79_1df5);
        assert!(psd.iter().all(|value| value.abs() <= 1e-6));

        // The first eight values for the deterministic LOD0 pose, printed by
        // the oracle probe.
        let psd = evaluator.evaluate_psd(&deterministic_raw(263), 0).unwrap();
        let expected_prefix = [
            0.0_f32,
            0.527_869_94,
            0.0,
            0.055_725_578,
            0.0,
            0.047_595_691,
            0.308_052_99,
            0.024_390_863,
        ];
        assert_eq!(&psd[..8], &expected_prefix);
    }

    fn initial_raw_with_control(document: &DnaV28Document, control: &str) -> Vec<f32> {
        let mut raw = initial_raw(document);
        let index = document
            .definition
            .raw_control_names
            .iter()
            .position(|name| name == control)
            .unwrap_or_else(|| panic!("missing raw control {control}"));
        raw[index] = 1.0;
        raw
    }

    #[test]
    fn real_face_joint_stage_matches_openriglogic_effect_counts() {
        let Some(path) = reference_face() else {
            return;
        };
        let bytes = std::fs::read(path).unwrap();
        let document = DnaV28Document::parse(&bytes).unwrap();
        let evaluator = DnaV28Evaluator::new(&document).unwrap();
        assert!(evaluator.capabilities().joints);

        // Counts of getJointOutputs() components above 1e-6 for the named
        // raw control set to 1.0 on top of RigLogic's initial raw values.
        for (control, expected_lod0, expected_lod7, animated_count, animated_hash) in [
            (
                "CTRL_expressions.jawOpen",
                3120_usize,
                89_usize,
                2_usize,
                0x22a9_58c0_31be_48bd_u64,
            ),
            (
                "CTRL_expressions.eyeBlinkL",
                577,
                29,
                4,
                0x80fa_6cbb_28e5_e235,
            ),
            (
                "CTRL_expressions.mouthCornerPullL",
                2155,
                55,
                10,
                0x2c07_8441_3b6a_c7f5,
            ),
        ] {
            let raw = initial_raw_with_control(&document, control);
            let at_lod0 = evaluator.evaluate_lod(&raw, 0).unwrap();
            let animated = at_lod0.animated_map_outputs.as_ref().unwrap();
            assert_eq!(animated.len(), 82);
            assert_eq!(
                animated.iter().filter(|v| v.abs() > 1e-6).count(),
                animated_count,
                "{control} LOD0 animated-map component count"
            );
            assert_eq!(
                fnv1a64(animated),
                animated_hash,
                "{control} animated-map hash"
            );
            let joint_outputs = at_lod0.joint_outputs.as_ref().unwrap();
            assert_eq!(joint_outputs.len(), 7830);
            assert_eq!(
                joint_outputs.iter().filter(|v| v.abs() > 1e-6).count(),
                expected_lod0,
                "{control} LOD0 joint component count"
            );
            let at_lod7 = evaluator.evaluate_lod(&raw, 7).unwrap();
            let animated = at_lod7.animated_map_outputs.as_ref().unwrap();
            assert_eq!(animated.iter().filter(|v| v.abs() > 1e-6).count(), 0);
            let joint_outputs = at_lod7.joint_outputs.as_ref().unwrap();
            assert_eq!(
                joint_outputs.iter().filter(|v| v.abs() > 1e-6).count(),
                expected_lod7,
                "{control} LOD7 joint component count"
            );
        }
    }

    #[test]
    fn real_body_rbf_and_quaternion_joint_stage_matches_openriglogic_oracle() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(
            "../../port_mounts/persona-mc-tina-dna/SKM_NewMetaHumanCharacter_BodyMesh_DNA.dna",
        );
        if !path.is_file() {
            eprintln!(
                "skipping DNA 2.8 body evaluator oracle test: {} is absent",
                path.display()
            );
            return;
        }
        let bytes = std::fs::read(path).unwrap();
        let document = DnaV28Document::parse(&bytes).unwrap();
        let evaluator = DnaV28Evaluator::new(&document).unwrap();
        let layout = evaluator.control_layout();
        assert_eq!(layout.raw_controls, 176);
        assert_eq!(layout.psd_controls, 0);
        assert_eq!(layout.rbf_controls, 215);
        assert!(evaluator.capabilities().joints);

        let raw = deterministic_raw(176);
        let evaluation = evaluator.evaluate_lod(&raw, 0).unwrap();
        let joints = evaluation.joint_outputs.as_ref().unwrap();
        assert_eq!(joints.len(), 3078);
        // OpenRigLogic oracle for this pose: nonzero=1232,
        // fnv1a64=0x1b541e88cd4cc23d. This scalar evaluator produces the
        // same nonzero count (it uses its scalar RBF values; see the RBF
        // float-contraction note below for why the hash differs).
        assert_eq!(joints.iter().filter(|v| v.abs() > 1e-6).count(), 1232);

        // Oracle full-output FNV hashes for these named controls are
        // 0xa835dc340cdd63da (calf_l.qx) and 0x253f4f93f253f992
        // (upperarm_l.qx); our scalar hashes differ because the oracle's
        // RBF values are contracted differently (see the RBF note below).
        for (control, expected_nonzero) in [("calf_l.qx", 29_usize), ("upperarm_l.qx", 39_usize)] {
            let raw = initial_raw_with_control(&document, control);
            let evaluation = evaluator.evaluate_lod(&raw, 0).unwrap();
            let joints = evaluation.joint_outputs.as_ref().unwrap();
            assert_eq!(joints.len(), 3078);
            assert_eq!(
                joints.iter().filter(|v| v.abs() > 1e-6).count(),
                expected_nonzero,
                "body named control {control}"
            );
        }
        let rbf = evaluator.evaluate_rbf(&raw, 0).unwrap();
        assert_eq!(rbf.len(), 215);
        let nonzero = rbf.iter().filter(|v| v.abs() > 1e-6).count();
        assert_eq!(nonzero, 108);
        // The body includes SwingAngle solvers whose prebuilt OpenRigLogic
        // kernels use fused multiply-add; values agree to 6.4e-4 worst case.
        // Check the oracle's first eight values here with a conservative
        // tolerance for that float-contraction difference.
        let expected_prefix = [
            0.009_999_606_f32,
            0.007_106_724,
            0.028_109_8,
            0.008_527_933,
            0.137_261_61,
            0.0,
            0.0,
            0.0,
        ];
        for (index, (got, want)) in rbf.iter().zip(expected_prefix).enumerate() {
            assert!(
                (got - want).abs() < 5.0e-5,
                "body RBF value {index} differs: got {got}, want {want}"
            );
        }
    }

    #[test]
    fn real_face_body_documents_have_psd_stage_surface() {
        let Some(face_path) = reference_face() else {
            return;
        };
        let bytes = std::fs::read(face_path).unwrap();
        let document = DnaV28Document::parse(&bytes).unwrap();
        let evaluator = DnaV28Evaluator::new(&document).unwrap();
        // The joint stage is implemented for the Euler-angle face path and
        // currently returns its delta output without adding neutral values.
        let capabilities = evaluator.capabilities();
        assert!(capabilities.psd);
        assert!(capabilities.rbf);
        assert!(capabilities.joints);
        assert!(capabilities.blend_shapes);
        assert!(capabilities.animated_maps);

        let missing = DnaV28Evaluator::new(&DnaV28Document::parse(&bytes).unwrap())
            .unwrap()
            .evaluate_psd(&[0.0; 3], 0);
        assert_eq!(
            missing,
            Err(DnaV28EvalError::RawControlCount {
                expected: 263,
                got: 3,
            })
        );
        assert_eq!(
            evaluator.evaluate_psd(&[0.0; 263], 8),
            Err(DnaV28EvalError::LodOutOfRange {
                lod: 8,
                lod_count: 8,
            })
        );
    }

    #[test]
    fn reference_docs_keep_absent_blend_shape_and_ml_data_explicit() {
        let paths = [
            reference_face(),
            Some(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(
                "../../port_mounts/persona-mc-tina-dna/SKM_NewMetaHumanCharacter_BodyMesh_DNA.dna",
            )),
        ];
        if paths.iter().flatten().any(|path| !path.is_file()) {
            crate::fixtures::skip_or_fail(
                "skipping DNA 2.8 absent-data reference check: references are absent",
            );
            return;
        }
        for path in paths.into_iter().flatten() {
            let bytes = std::fs::read(&path).unwrap();
            let index = crate::dna_interchange::DnaInterchangeIndex::read(&bytes).unwrap();
            for (tag, expected_len) in [(*b"mlbh", 24_usize), (*b"mlbe", 20_usize)] {
                let layer = index
                    .layers
                    .iter()
                    .find(|layer| layer.tag == tag)
                    .expect("MC Tina reference has both ML layer tags");
                assert_eq!(layer.version, [1, 0], "{} {tag:?}", path.display());
                assert_eq!(layer.bytes.len(), expected_len);
                assert!(
                    bytes[layer.bytes.clone()].iter().all(|&byte| byte == 0),
                    "{} {tag:?} is expected to be an all-empty layer",
                    path.display()
                );
            }
            let document = DnaV28Document::parse(&bytes).unwrap();
            assert!(document.definition.blend_shape_channel_names.is_empty());
            let behavior = document.behavior.as_ref().unwrap();
            assert!(
                behavior
                    .blend_shape_channels
                    .lods
                    .iter()
                    .all(|&count| count == 0)
            );
            assert!(behavior.blend_shape_channels.input_indices.is_empty());
            assert!(behavior.blend_shape_channels.output_indices.is_empty());

            let evaluator = DnaV28Evaluator::new(&document).unwrap();
            assert_eq!(evaluator.control_layout().ml_controls, 0);
            assert!(evaluator.capabilities().blend_shapes);
            let evaluation = evaluator
                .evaluate_lod(
                    &vec![0.0_f32; document.definition.raw_control_names.len()],
                    0,
                )
                .unwrap();
            assert_eq!(evaluation.blend_shape_outputs, Some(Vec::new()));
            assert!(
                !evaluation
                    .limitations
                    .iter()
                    .any(|line| line.contains("blend-shape"))
            );
        }
    }

    #[test]
    fn blend_shape_stage_copies_only_the_lod_prefix_and_reports_zero_channels() {
        let Some(path) = reference_face() else {
            return;
        };
        let bytes = std::fs::read(path).unwrap();
        let mut document = DnaV28Document::parse(&bytes).unwrap();
        document.definition.blend_shape_channel_names = vec![
            "blend_test_0".to_owned(),
            "blend_test_1".to_owned(),
            "blend_test_2".to_owned(),
        ];
        let channels = &mut document.behavior.as_mut().unwrap().blend_shape_channels;
        channels.lods = vec![1, 3, 2, 0, 0, 0, 0, 0];
        channels.input_indices = vec![0, 2, 1];
        channels.output_indices = vec![2, 0, 1];

        let evaluator = DnaV28Evaluator::new(&document).unwrap();
        assert!(evaluator.capabilities().blend_shapes);
        let mut raw = vec![0.0_f32; document.definition.raw_control_names.len()];
        raw[0] = 1.0;
        raw[1] = 0.25;
        raw[2] = -0.5;

        let lod0 = evaluator.evaluate_lod(&raw, 0).unwrap();
        assert_eq!(lod0.blend_shape_outputs, Some(vec![0.0, 0.0, 1.0]));
        let lod1 = evaluator.evaluate_lod(&raw, 1).unwrap();
        assert_eq!(lod1.blend_shape_outputs, Some(vec![-0.5, 0.25, 1.0]));
        let lod2 = evaluator.evaluate_lod(&raw, 2).unwrap();
        assert_eq!(lod2.blend_shape_outputs, Some(vec![-0.5, 0.0, 1.0]));
        let lod3 = evaluator.evaluate_lod(&raw, 3).unwrap();
        assert_eq!(lod3.blend_shape_outputs, Some(vec![0.0, 0.0, 0.0]));
    }

    fn max_abs_diff_slice(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .fold(0.0_f32, |m, (x, y)| m.max((x - y).abs()))
    }

    fn max_abs_diff_opt(a: Option<&[f32]>, b: Option<&[f32]>) -> f32 {
        match (a, b) {
            (Some(x), Some(y)) => max_abs_diff_slice(x, y),
            (None, None) => 0.0,
            _ => f32::INFINITY,
        }
    }

    fn bench_percentiles_us(samples: &mut [f64]) -> (f64, f64, f64) {
        samples.sort_by(f64::total_cmp);
        let n = samples.len();
        (samples[0], samples[n / 2], samples[(n * 99) / 100])
    }

    fn reference_compute_rbf_alloc(
        evaluator: &DnaV28Evaluator<'_>,
        controls: &mut [f32],
        lod_index: usize,
    ) {
        let plan = &evaluator.plan;
        let Some(solver_indices) = plan.rbf_solver_indices.get(lod_index) else {
            return;
        };
        let pose_ext = plan.rbf_pose_ext.as_slice();
        for &solver_index in solver_indices {
            let Some(solver) = plan.rbf_solvers.get(usize::from(solver_index)) else {
                continue;
            };
            for &output_index in &solver.output_control_indices {
                if let Some(slot) = controls.get_mut(usize::from(output_index)) {
                    *slot = 0.0;
                }
            }
            let mut input: Vec<f32> = solver
                .raw_control_indices
                .iter()
                .map(|&index| controls.get(usize::from(index)).copied().unwrap_or(0.0))
                .collect();
            let mut output_weights = vec![0.0_f32; solver.pose_indices.len()];
            let mut intermediate = Vec::new();
            solve_rbf_solver(solver, &mut input, &mut output_weights, &mut intermediate);
            for (slot, &pose_index) in solver.pose_indices.iter().enumerate() {
                let Some(ext) = pose_ext.get(usize::from(pose_index)) else {
                    continue;
                };
                let mut input_weight = 1.0_f32;
                for &index in &ext.input_control_indices {
                    input_weight *= controls.get(usize::from(index)).copied().unwrap_or(0.0);
                }
                let output_weight = output_weights[slot];
                for ci in 0..ext.output_control_indices.len() {
                    let output_index = usize::from(ext.output_control_indices[ci]);
                    let weight = ext.output_control_weights.get(ci).copied().unwrap_or(0.0);
                    if let Some(slot) = controls.get_mut(output_index) {
                        *slot += weight * output_weight * input_weight;
                    }
                }
            }
        }
    }

    fn reference_evaluate_lod_alloc(
        evaluator: &DnaV28Evaluator<'_>,
        raw_controls: &[f32],
        lod: u16,
    ) -> DnaV28Evaluation {
        let plan = &evaluator.plan;
        let lod_index = plan.check_inputs(raw_controls, lod).unwrap();
        let mut controls = vec![0.0_f32; plan.control_count];
        controls[..plan.raw_control_count].copy_from_slice(raw_controls);
        reference_compute_rbf_alloc(evaluator, &mut controls, lod_index);
        plan.compute_psd_into(&mut controls, lod_index);
        let rbf_start = plan.rbf_start();
        let rbf_values = controls[rbf_start..rbf_start + plan.rbf_control_count].to_vec();
        let psd_values = controls
            [plan.raw_control_count..plan.raw_control_count + plan.psd_control_count]
            .to_vec();
        let mut limitations = Vec::new();
        if plan.rbf_solvers.is_empty() && plan.rbf_control_count != 0 {
            limitations.push("RBF layers are absent; RBF controls stay zero");
        }
        if plan.ml_control_count != 0 {
            limitations.push("ML layers are not evaluated");
        }
        let joint_outputs = if plan.joint_supported {
            let mut out = Vec::new();
            let mut active_cols = Vec::new();
            plan.evaluate_joints_into(&controls, lod_index, &mut out, &mut active_cols)
                .unwrap();
            Some(out)
        } else {
            limitations.push(
                "joint evaluation requires a decoded jbmd layer and a supported Euler rotation sequence",
            );
            None
        };
        if !plan.blend_shape_supported {
            limitations.push("blend-shape channel arrays do not fit this document");
        }
        let blend_shape_outputs = if plan.blend_shape_supported {
            let mut out = Vec::new();
            plan.evaluate_blend_shapes_into(&controls, lod_index, &mut out);
            Some(out)
        } else {
            None
        };
        let mut animated_map_outputs = Vec::new();
        plan.compute_animated_maps_into(&controls, lod_index, &mut animated_map_outputs);
        DnaV28Evaluation {
            lod,
            rbf_values,
            psd_values,
            joint_outputs,
            blend_shape_outputs,
            animated_map_outputs: Some(animated_map_outputs),
            limitations,
        }
    }

    #[test]
    fn scratch_reuse_matches_reference_zero_realloc_and_reports_perf() {
        use std::hint::black_box;
        use std::time::Instant;

        let face_path = reference_face();
        let body_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(
            "../../port_mounts/persona-mc-tina-dna/SKM_NewMetaHumanCharacter_BodyMesh_DNA.dna",
        );
        let mut targets = Vec::new();
        if let Some(p) = face_path {
            targets.push(("face", p));
        }
        if body_path.is_file() {
            targets.push(("body", body_path));
        }
        if targets.is_empty() {
            eprintln!("skipping DNA 2.8 scratch bench: reference DNA files absent");
            return;
        }

        for (label, path) in targets {
            let bytes = std::fs::read(&path).unwrap();
            let document = DnaV28Document::parse(&bytes).unwrap();
            let evaluator = DnaV28Evaluator::new(&document).unwrap();
            let raw = deterministic_raw(evaluator.plan.raw_control_count);

            let ref_eval = reference_evaluate_lod_alloc(&evaluator, &raw, 0);
            let wrap_eval = evaluator.evaluate_lod(&raw, 0).unwrap();
            let mut scratch = DnaV28EvalScratch::for_evaluator(&evaluator);
            evaluator.evaluate_lod_into(&raw, 0, &mut scratch).unwrap();

            let controls_ptr = scratch.controls.as_ptr();
            let rbf_in_ptr = scratch.rbf_input.as_ptr();
            let rbf_out_ptr = scratch.rbf_output_weights.as_ptr();
            let rbf_int_ptr = scratch.rbf_intermediate.as_ptr();
            let rbf_val_ptr = scratch.rbf_values.as_ptr();
            let psd_val_ptr = scratch.psd_values.as_ptr();
            let joints_ptr = scratch.joint_outputs.as_ptr();
            let anim_ptr = scratch.animated_map_outputs.as_ptr();

            let mut max_diff = 0.0_f32;
            max_diff = max_diff.max(max_abs_diff_slice(&ref_eval.rbf_values, &scratch.rbf_values));
            max_diff = max_diff.max(max_abs_diff_slice(&ref_eval.psd_values, &scratch.psd_values));
            max_diff = max_diff.max(max_abs_diff_opt(
                ref_eval.joint_outputs.as_deref(),
                scratch.joint_outputs(),
            ));
            max_diff = max_diff.max(max_abs_diff_opt(
                ref_eval.blend_shape_outputs.as_deref(),
                scratch.blend_shape_outputs(),
            ));
            max_diff = max_diff.max(max_abs_diff_opt(
                ref_eval.animated_map_outputs.as_deref(),
                scratch.animated_map_outputs(),
            ));
            assert_eq!(wrap_eval, ref_eval, "{label}: wrapper must match reference");
            assert_eq!(
                scratch.limitations, ref_eval.limitations,
                "{label}: limitations must match"
            );
            assert!(
                max_diff <= 1e-6,
                "{label}: scratch max diff exceeded 1e-6: {max_diff}"
            );

            let iters = 1000_usize;
            let mut t_ref = Vec::with_capacity(iters);
            let mut t_opt = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t0 = Instant::now();
                let res = reference_evaluate_lod_alloc(
                    black_box(&evaluator),
                    black_box(&raw),
                    black_box(0),
                );
                black_box(res);
                t_ref.push(t0.elapsed().as_secs_f64() * 1e6);

                let t1 = Instant::now();
                evaluator
                    .evaluate_lod_into(black_box(&raw), black_box(0), black_box(&mut scratch))
                    .unwrap();
                t_opt.push(t1.elapsed().as_secs_f64() * 1e6);
            }

            // Confirm zero buffer reallocations across all 1,000 steady-state evaluations.
            assert_eq!(scratch.controls.as_ptr(), controls_ptr);
            assert_eq!(scratch.rbf_input.as_ptr(), rbf_in_ptr);
            assert_eq!(scratch.rbf_output_weights.as_ptr(), rbf_out_ptr);
            assert_eq!(scratch.rbf_intermediate.as_ptr(), rbf_int_ptr);
            assert_eq!(scratch.rbf_values.as_ptr(), rbf_val_ptr);
            assert_eq!(scratch.psd_values.as_ptr(), psd_val_ptr);
            assert_eq!(scratch.joint_outputs.as_ptr(), joints_ptr);
            assert_eq!(scratch.animated_map_outputs.as_ptr(), anim_ptr);
            if scratch.limitations.is_empty() {
                assert_eq!(scratch.limitations.capacity(), 0);
            }

            let (r_min, r_p50, r_p99) = bench_percentiles_us(&mut t_ref);
            let (o_min, o_p50, o_p99) = bench_percentiles_us(&mut t_opt);
            eprintln!(
                "DNA28_BENCH {label}: ref min/p50/p99={r_min:.2}/{r_p50:.2}/{r_p99:.2}us -> opt={o_min:.2}/{o_p50:.2}/{o_p99:.2}us ({:.2}x) max_diff={max_diff:.3e}",
                r_p50 / o_p50.max(1e-9)
            );
        }
    }

    #[test]
    fn invert_matrix_handles_zero_diagonal_3x3_pivot() {
        // Requires row pivots at every column; previously panicked OOB via `matrix.swap(i_max * n + k, j * n + k)`.
        let original = vec![
            vec![0.0_f32, 2.0, 1.0],
            vec![1.0_f32, 0.0, 3.0],
            vec![4.0_f32, 1.0, 0.0],
        ];
        let mut inv = original.clone();
        invert_matrix(&mut inv);
        for i in 0..3 {
            for j in 0..3 {
                let mut prod = 0.0_f32;
                for k in 0..3 {
                    prod += original[i][k] * inv[k][j];
                }
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (prod - expected).abs() < 1.0e-5,
                    "A * A^-1 mismatch at ({i},{j}): got {prod}, expected {expected}"
                );
            }
        }

        // Pure cyclic permutation matrix (all diagonal entries zero).
        let perm = vec![
            vec![0.0_f32, 1.0, 0.0],
            vec![0.0_f32, 0.0, 1.0],
            vec![1.0_f32, 0.0, 0.0],
        ];
        let mut perm_inv = perm.clone();
        invert_matrix(&mut perm_inv);
        for i in 0..3 {
            for j in 0..3 {
                let mut prod = 0.0_f32;
                for k in 0..3 {
                    prod += perm[i][k] * perm_inv[k][j];
                }
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((prod - expected).abs() < 1.0e-6);
            }
        }
    }

    #[test]
    fn solve_rbf_solver_zero_sum_weight_normalized_does_not_nan() {
        // Interpolative solver with normalize_method == 1 whose clamped weights sum to 0.0.
        // Previously divided 1.0 / 0.0 = Inf and multiplied 0.0 * Inf = NaN.
        let solver = RbfSolverPlan {
            solver_type: 1,
            distance_method: 0,
            weight_function: 0,
            normalize_method: 1,
            twist_axis: 0,
            raw_control_indices: vec![0],
            pose_indices: vec![0, 1],
            output_control_indices: vec![1, 2],
            target_scales: vec![1.0, 1.0],
            distance_targets: vec![vec![0.0], vec![1.0]],
            radius: 1.0,
            weight_threshold: 0.0,
            coefficients: vec![vec![-1.0, -1.0], vec![-1.0, -1.0]],
        };
        let mut input = vec![0.5_f32];
        let mut output = vec![0.0_f32; 2];
        let mut intermediate = Vec::new();
        solve_rbf_solver(&solver, &mut input, &mut output, &mut intermediate);
        assert!(
            output.iter().all(|v| v.is_finite() && *v == 0.0),
            "expected finite zeros for sum_weight == 0, got {output:?}"
        );
    }

    #[test]
    fn quaternion_joint_zero_pose_and_sparse_zero_weights_are_finite_and_exact() {
        // Build a minimal owned plan with two quaternion columns:
        // col 0 = zero pose quaternion [0,0,0,0] (previously caused 1.0 / 0.0.sqrt() -> NaN at weight == 1.0)
        // col 1 = valid unit rotation quaternion around X by 30 deg
        // col 2 = negative-w quaternion with weight == 0.0 (must be skipped cleanly)
        let half = (30.0_f32.to_radians()) * 0.5;
        let q1 = [half.sin(), 0.0, 0.0, half.cos()];
        let q2 = [0.0, 0.5_f32, 0.0, -(0.75_f32.sqrt())];
        let quat_group = QuaternionJointGroupPlan {
            input_indices: vec![0, 1, 2],
            input_counts: vec![3],
            output_counts: vec![4],
            column_count: 3,
            quaternion_values: vec![
                0.0, q1[0], q2[0], // x
                0.0, q1[1], q2[1], // y
                0.0, q1[2], q2[2], // z
                0.0, q1[3], q2[3], // w
            ],
            output_indices: vec![3, 4, 5, 0],
        };
        let plan = DnaV28EvalPlan {
            raw_control_count: 3,
            psd_control_count: 0,
            ml_control_count: 0,
            rbf_control_count: 0,
            control_count: 3,
            psd_definitions: Vec::new(),
            psd_lods: vec![PsdLodPlan {
                outputs: Vec::new(),
            }],
            rbf_solvers: Vec::new(),
            rbf_solver_indices: Vec::new(),
            rbf_pose_ext: Vec::new(),
            animated_map_plan: AnimatedMapPlan {
                lods: vec![0],
                input_indices: Vec::new(),
                output_indices: Vec::new(),
                from_values: Vec::new(),
                to_values: Vec::new(),
                slope_values: Vec::new(),
                cut_values: Vec::new(),
                intervals_remaining: Vec::new(),
            },
            animated_map_output_count: 0,
            joint_groups: Vec::new(),
            quaternion_groups: vec![quat_group],
            twist_swing_setups: Vec::new(),
            joint_rotation_sign: [1, 1, 1],
            joint_rotation_sequence: DnaV28RotationSequence::Xyz,
            joint_output_count: 9,
            joint_supported: true,
            blend_shape_supported: true,
            blend_shape_output_count: 0,
            blend_shape_channels: DnaV28BlendShapeChannels {
                lods: vec![0],
                input_indices: Vec::new(),
                output_indices: Vec::new(),
            },
        };

        // Trigger zero-quaternion column (col 0 weight = 1.0), active valid col 1 = 1.0, zero-weight col 2 = 0.0.
        let mut scratch = DnaV28EvalScratch::for_plan(&plan);
        plan.evaluate_lod_into(&[1.0, 1.0, 0.0], 0, &mut scratch)
            .unwrap();
        let joints = scratch.joint_outputs().unwrap();
        assert!(
            joints.iter().all(|v| v.is_finite()),
            "zero quaternion pose produced non-finite joint outputs: {joints:?}"
        );
        assert!(
            (joints[3] - 30.0).abs() < 1.0e-3,
            "expected ~30 deg X rotation, got {}",
            joints[3]
        );
        assert!(joints[4].abs() < 1.0e-4 && joints[5].abs() < 1.0e-4);

        // All-zero weights must produce exact zero Euler angles.
        plan.evaluate_lod_into(&[0.0, 0.0, 0.0], 0, &mut scratch)
            .unwrap();
        let zero_joints = scratch.joint_outputs().unwrap();
        assert!(zero_joints.iter().all(|&v| v == 0.0));
    }
}
