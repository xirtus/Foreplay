//! Zero-allocation 263->808 RigLogic PSD and sparse CSR joint/blendshape
//! evaluator for `foreplay-persona`.

#![forbid(unsafe_code)]

use crate::anatomy_phenotype::StarSparsePoseCorrective;
use crate::dna_codec::{DnaBehaviorData, DnaDefinitionData};
use bevy_math::{EulerRot, Mat3, Quat, Vec3};
use foreplay_core::metahuman_contextual::{
    BlendshapeDriveEntry, FACS_CHANNEL_COUNT, FacsControl, JointDriveEntry, PsdCorrectiveRule,
    RigControlSource, RigLogicDnaBuilder, RigLogicDnaRig,
};
use serde::{Deserialize, Serialize};

/// Number of raw GUI/FACS expression controls in reference-character DNA Gen 2 v5.
pub const RAW_EXPRESSION_COUNT: usize = 263;

/// Total number of Pose-Space Deformation (PSD) channels (raw + corrective).
pub const TOTAL_PSD_CHANNELS: usize = 808;

/// 9-DOF per-joint delta transform `(translation, rotation_euler_deg, scale)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PersonaJointDelta9 {
    pub tx: f32,
    pub ty: f32,
    pub tz: f32,
    pub rx: f32,
    pub ry: f32,
    pub rz: f32,
    pub sx: f32,
    pub sy: f32,
    pub sz: f32,
}

impl PersonaJointDelta9 {
    /// Accumulates `other * weight` into `self`.
    #[inline]
    pub fn add_scaled(&mut self, other: &Self, weight: f32) {
        self.tx += other.tx * weight;
        self.ty += other.ty * weight;
        self.tz += other.tz * weight;
        self.rx += other.rx * weight;
        self.ry += other.ry * weight;
        self.rz += other.rz * weight;
        self.sx += other.sx * weight;
        self.sy += other.sy * weight;
        self.sz += other.sz * weight;
    }

    /// Translation delta as a [`Vec3`].
    #[inline]
    #[must_use]
    pub const fn translation(self) -> Vec3 {
        Vec3::new(self.tx, self.ty, self.tz)
    }

    /// Rotation Euler delta (XYZ degrees) as a [`Vec3`].
    #[inline]
    #[must_use]
    pub const fn rotation_deg(self) -> Vec3 {
        Vec3::new(self.rx, self.ry, self.rz)
    }
}

/// Sparse multiplicative PSD entry mapping a raw expression column into a PSD row.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PersonaPsdEntry {
    pub psd_row: u16,
    pub raw_col: u16,
    pub weight: f32,
}

/// Preallocated output buffers for [`PersonaRigSolver::evaluate_into`].
#[derive(
    Clone, Debug, Default, PartialEq, Serialize, Deserialize, bevy_ecs::prelude::Component,
)]
pub struct PersonaRigOutput {
    pub psd_values: Vec<f32>,
    pub joint_deltas: Vec<PersonaJointDelta9>,
    pub blendshape_weights: Vec<f32>,
}

impl PersonaRigOutput {
    /// Allocates output buffers sized to `solver` for zero-allocation evaluation.
    #[must_use]
    pub fn preallocated_for(solver: &PersonaRigSolver) -> Self {
        Self {
            psd_values: vec![0.0; TOTAL_PSD_CHANNELS],
            joint_deltas: vec![PersonaJointDelta9::default(); solver.joint_count()],
            blendshape_weights: vec![0.0; solver.blendshape_count],
        }
    }
}

/// Cache-friendly CSR RigLogic solver for 263 raw expressions -> 808 PSD channels
/// -> sparse 9-DOF joint deltas and blendshape weights.
#[derive(
    Clone, Debug, Default, PartialEq, Serialize, Deserialize, bevy_ecs::prelude::Resource,
)]
pub struct PersonaRigSolver {
    /// Sparse multiplicative PSD entries (`psd_row < TOTAL_PSD_CHANNELS`, `raw_col < RAW_EXPRESSION_COUNT`).
    pub psd_entries: Vec<PersonaPsdEntry>,
    /// CSR row offsets per joint (`len == joint_count + 1`).
    pub joint_control_offsets: Vec<u32>,
    /// Control channel index per sparse joint drive (`0..RAW_EXPRESSION_COUNT` = raw,
    /// `RAW_EXPRESSION_COUNT..RAW_EXPRESSION_COUNT + TOTAL_PSD_CHANNELS` = PSD row).
    pub joint_channels: Vec<u16>,
    /// 9-DOF delta values parallel to `joint_channels`.
    pub joint_values: Vec<PersonaJointDelta9>,
    /// CSR row offsets per blendshape (`len == blendshape_count + 1`, optional).
    pub bs_offsets: Vec<u32>,
    /// Control channel index per sparse blendshape drive.
    pub bs_channels: Vec<u16>,
    /// Linear weight per sparse blendshape drive.
    pub bs_weights: Vec<f32>,
    /// Number of blendshape outputs.
    pub blendshape_count: usize,
    /// Neutral rest-pose joint positions in metres (local space).
    pub rest_positions_m: Vec<Vec3>,
    /// Neutral rest-pose joint rotations (local space).
    pub rest_rotations: Vec<Quat>,
}

impl PersonaRigSolver {
    /// Builds a cache-friendly CSR [`PersonaRigSolver`] directly from decoded DNA
    /// Definition and Behavior layers.
    #[must_use]
    pub fn from_dna_layers(def: &DnaDefinitionData, behv: &DnaBehaviorData) -> Self {
        let joint_count = def
            .parent_indices
            .len()
            .max(def.joint_names.len())
            .max(def.rest_positions_m.len())
            .max(def.rest_rotations.len());

        let psd_entries = behv
            .psd_entries
            .iter()
            .map(|e| PersonaPsdEntry {
                psd_row: e.psd_row,
                raw_col: e.raw_col,
                weight: e.weight,
            })
            .collect();

        let (joint_control_offsets, mut joint_cursor) = build_csr_offsets(
            joint_count,
            behv.joint_drives.iter().map(|d| d.joint_index as usize),
        );
        let total_joint_drives = *joint_control_offsets.last().unwrap_or(&0) as usize;
        let mut joint_channels = vec![0u16; total_joint_drives];
        let mut joint_values = vec![PersonaJointDelta9::default(); total_joint_drives];

        for drive in &behv.joint_drives {
            let j = drive.joint_index as usize;
            if j < joint_count {
                let slot = joint_cursor[j] as usize;
                joint_cursor[j] += 1;
                joint_channels[slot] = drive.control_channel;
                joint_values[slot] = PersonaJointDelta9 {
                    tx: drive.translation_m[0],
                    ty: drive.translation_m[1],
                    tz: drive.translation_m[2],
                    rx: drive.rotation_deg[0],
                    ry: drive.rotation_deg[1],
                    rz: drive.rotation_deg[2],
                    sx: drive.scale[0],
                    sy: drive.scale[1],
                    sz: drive.scale[2],
                };
            }
        }

        let blendshape_count = behv.blendshape_count.max(
            behv.blendshape_drives
                .iter()
                .map(|d| d.blendshape_index as usize + 1)
                .max()
                .unwrap_or(0),
        );
        let (bs_offsets, mut bs_cursor) = build_csr_offsets(
            blendshape_count,
            behv.blendshape_drives
                .iter()
                .map(|d| d.blendshape_index as usize),
        );
        let total_bs_drives = *bs_offsets.last().unwrap_or(&0) as usize;
        let mut bs_channels = vec![0u16; total_bs_drives];
        let mut bs_weights = vec![0.0_f32; total_bs_drives];

        for drive in &behv.blendshape_drives {
            let b = drive.blendshape_index as usize;
            if b < blendshape_count {
                let slot = bs_cursor[b] as usize;
                bs_cursor[b] += 1;
                bs_channels[slot] = drive.control_channel;
                bs_weights[slot] = drive.weight;
            }
        }

        let mut rest_positions_m = def.rest_positions_m.clone();
        rest_positions_m.resize(joint_count, Vec3::ZERO);

        let mut rest_rotations = def.rest_rotations.clone();
        rest_rotations.resize(joint_count, Quat::IDENTITY);

        Self {
            psd_entries,
            joint_control_offsets,
            joint_channels,
            joint_values,
            bs_offsets,
            bs_channels,
            bs_weights,
            blendshape_count,
            rest_positions_m,
            rest_rotations,
        }
    }

    /// Number of joints governed by this solver.
    #[must_use]
    pub fn joint_count(&self) -> usize {
        self.joint_control_offsets.len().saturating_sub(1)
    }

    /// Convenience allocation-returning evaluation wrapper around [`Self::evaluate_into`].
    #[must_use]
    pub fn evaluate(&self, raw_expressions: &[f32; RAW_EXPRESSION_COUNT]) -> PersonaRigOutput {
        let mut output = PersonaRigOutput::preallocated_for(self);
        self.evaluate_into(raw_expressions, &mut output);
        output
    }

    /// Evaluates `raw_expressions` into `output` with zero heap allocations when
    /// `output` was created via [`PersonaRigOutput::preallocated_for`].
    pub fn evaluate_into(
        &self,
        raw_expressions: &[f32; RAW_EXPRESSION_COUNT],
        output: &mut PersonaRigOutput,
    ) {
        if output.psd_values.len() != TOTAL_PSD_CHANNELS {
            output.psd_values.clear();
            output.psd_values.resize(TOTAL_PSD_CHANNELS, 0.0);
        } else {
            output.psd_values.fill(0.0);
        }

        // Single pass: track touched PSD rows on the stack so each active row is
        // initialized once (preserving 1.0 for out-of-range raw_col entries)
        // and multiplied immediately without scanning `psd_entries` twice.
        let mut touched = [0u64; TOTAL_PSD_CHANNELS.div_ceil(64)];
        for entry in &self.psd_entries {
            let row = entry.psd_row as usize;
            if row >= TOTAL_PSD_CHANNELS {
                continue;
            }
            let word = row >> 6;
            let bit = 1u64 << (row & 63);
            let is_first = (touched[word] & bit) == 0;
            let col = entry.raw_col as usize;
            if is_first {
                touched[word] |= bit;
                output.psd_values[row] = if col < RAW_EXPRESSION_COUNT {
                    raw_expressions[col].clamp(0.0, 1.0) * entry.weight
                } else {
                    1.0
                };
            } else if col < RAW_EXPRESSION_COUNT {
                output.psd_values[row] *= raw_expressions[col].clamp(0.0, 1.0) * entry.weight;
            }
        }
        for (word_idx, &bits) in touched.iter().enumerate() {
            let mut remaining = bits;
            let base = word_idx << 6;
            while remaining != 0 {
                let tz = remaining.trailing_zeros() as usize;
                let row = base + tz;
                if row < TOTAL_PSD_CHANNELS {
                    output.psd_values[row] = output.psd_values[row].clamp(0.0, 1.0);
                }
                remaining &= remaining - 1;
            }
        }

        let joint_count = self.joint_count();
        if output.joint_deltas.len() != joint_count {
            output.joint_deltas.clear();
            output
                .joint_deltas
                .resize(joint_count, PersonaJointDelta9::default());
        } else {
            output.joint_deltas.fill(PersonaJointDelta9::default());
        }

        for joint_idx in 0..joint_count {
            let start = self.joint_control_offsets[joint_idx] as usize;
            let end = self.joint_control_offsets[joint_idx + 1] as usize;
            let acc = &mut output.joint_deltas[joint_idx];
            for k in start..end {
                let ch = self.joint_channels[k] as usize;
                let w = self.resolve_channel(ch, raw_expressions, &output.psd_values);
                if w != 0.0 {
                    acc.add_scaled(&self.joint_values[k], w);
                }
            }
        }

        if output.blendshape_weights.len() != self.blendshape_count {
            output.blendshape_weights.clear();
            output.blendshape_weights.resize(self.blendshape_count, 0.0);
        } else {
            output.blendshape_weights.fill(0.0);
        }

        if self.bs_offsets.len() == self.blendshape_count + 1 {
            for bs_idx in 0..self.blendshape_count {
                let start = self.bs_offsets[bs_idx] as usize;
                let end = self.bs_offsets[bs_idx + 1] as usize;
                let mut sum = 0.0f32;
                for k in start..end {
                    let ch = self.bs_channels[k] as usize;
                    let w = self.resolve_channel(ch, raw_expressions, &output.psd_values);
                    sum += w * self.bs_weights[k];
                }
                output.blendshape_weights[bs_idx] = sum.clamp(0.0, 1.0);
            }
        }
    }

    #[inline]
    fn resolve_channel(
        &self,
        channel: usize,
        raw_expressions: &[f32; RAW_EXPRESSION_COUNT],
        psd_values: &[f32],
    ) -> f32 {
        if channel < RAW_EXPRESSION_COUNT {
            raw_expressions[channel].clamp(0.0, 1.0)
        } else {
            let psd_idx = channel - RAW_EXPRESSION_COUNT;
            psd_values.get(psd_idx).copied().unwrap_or(0.0)
        }
    }

    /// Reconstructs local-space joint transforms `(positions_m, rotations)` by
    /// applying evaluated `deltas` onto `rest_positions_m` and `rest_rotations`.
    #[must_use]
    pub fn fitted_bind(&self, deltas: &[PersonaJointDelta9]) -> (Vec<Vec3>, Vec<Quat>) {
        let count = deltas.len();
        let mut positions = Vec::with_capacity(count);
        let mut rotations = Vec::with_capacity(count);

        for (i, d) in deltas.iter().enumerate() {
            let rest_pos = self.rest_positions_m.get(i).copied().unwrap_or(Vec3::ZERO);
            let rest_rot = self
                .rest_rotations
                .get(i)
                .copied()
                .unwrap_or(Quat::IDENTITY);

            let delta_rot = Quat::from_euler(
                EulerRot::ZYX,
                d.rz.to_radians(),
                d.ry.to_radians(),
                d.rx.to_radians(),
            );
            positions.push(rest_pos + d.translation());
            rotations.push((rest_rot * delta_rot).normalize());
        }

        (positions, rotations)
    }

    /// Converts evaluated 9-DOF joint deltas into normalized local delta [`Quat`]s
    /// for feeding directly into [`StarSparsePoseCorrective`].
    #[must_use]
    pub fn delta_rotations(&self, deltas: &[PersonaJointDelta9]) -> Vec<Quat> {
        deltas.iter().copied().map(joint_delta_quat).collect()
    }

    /// Applies evaluated 9-DOF RigLogic facial joint deltas (`output.joint_deltas`)
    /// to a skinned mesh using 4-joint Linear Blend Skinning around each joint's
    /// rest pivot (`rest_positions_m`).
    ///
    /// Partial skinning weights (`sum < 1.0`) smoothly blend with `rest_positions[i]`
    /// so unskinned skull vertices remain anchored without origin shrinkage; weights
    /// summing above `1.0` are normalized. Non-finite inputs degrade safely.
    pub fn apply_facial_deltas_to_mesh(
        &self,
        output: &PersonaRigOutput,
        skinning_joints: &[[u16; 4]],
        skinning_weights: &[[f32; 4]],
        rest_positions: &[Vec3],
        out_positions: &mut [Vec3],
    ) {
        let count = rest_positions.len().min(out_positions.len());
        if count == 0 {
            return;
        }

        // Hoist per-joint Euler->Quat->Mat3*scale and pivot sanitization out of
        // the per-vertex loop. Rigs up to STACK_JOINT_CACHE_LEN use a stack
        // buffer (zero heap allocations); larger rigs allocate once per call.
        let joint_count = output.joint_deltas.len();
        if joint_count <= STACK_JOINT_CACHE_LEN {
            let mut stack_cache = [PrecomputedJointDelta::default(); STACK_JOINT_CACHE_LEN];
            fill_precomputed_joint_deltas(
                &self.rest_positions_m,
                &output.joint_deltas,
                &mut stack_cache[..joint_count],
            );
            apply_precomputed_facial_deltas(
                &stack_cache[..joint_count],
                skinning_joints,
                skinning_weights,
                rest_positions,
                out_positions,
                count,
            );
        } else {
            let mut heap_cache = vec![PrecomputedJointDelta::default(); joint_count];
            fill_precomputed_joint_deltas(
                &self.rest_positions_m,
                &output.joint_deltas,
                &mut heap_cache,
            );
            apply_precomputed_facial_deltas(
                &heap_cache,
                skinning_joints,
                skinning_weights,
                rest_positions,
                out_positions,
                count,
            );
        }
    }

    /// Composes [`Self::apply_facial_deltas_to_mesh`] with sparse joint-driven
    /// [`StarSparsePoseCorrective`] local vertex correctives in a single pass.
    pub fn apply_facial_deltas_with_correctives(
        &self,
        output: &PersonaRigOutput,
        correctives: &StarSparsePoseCorrective,
        skinning_joints: &[[u16; 4]],
        skinning_weights: &[[f32; 4]],
        rest_positions: &[Vec3],
        out_positions: &mut [Vec3],
    ) {
        self.apply_facial_deltas_to_mesh(
            output,
            skinning_joints,
            skinning_weights,
            rest_positions,
            out_positions,
        );
        if correctives.rules.is_empty() || output.joint_deltas.is_empty() {
            return;
        }
        let rots = self.delta_rotations(&output.joint_deltas);
        correctives.accumulate_into(&rots, out_positions);
    }

    /// Bridges this 263->808 solver into a 52-channel [`RigLogicDnaRig`] in `foreplay-core`.
    #[must_use]
    pub fn to_core_riglogic_52(&self) -> RigLogicDnaRig {
        let mut builder = RigLogicDnaBuilder::new();
        for ctrl in FacsControl::ALL {
            let bs = builder.add_blendshape(ctrl.name());
            builder.add_blendshape_drive(BlendshapeDriveEntry {
                blendshape_index: bs,
                source: RigControlSource::Raw(ctrl),
                weight: 1.0,
            });
        }

        // Group PSD entries by row and bridge rows whose raw inputs fit within the 52 FACS channels.
        let mut row_inputs: Vec<(u16, Vec<FacsControl>, f32)> = Vec::new();
        for entry in &self.psd_entries {
            if (entry.raw_col as usize) >= FACS_CHANNEL_COUNT {
                continue;
            }
            let ctrl = FacsControl::ALL[entry.raw_col as usize];
            if let Some((_, inputs, w)) =
                row_inputs.iter_mut().find(|(r, _, _)| *r == entry.psd_row)
            {
                inputs.push(ctrl);
                *w *= entry.weight;
            } else {
                row_inputs.push((entry.psd_row, vec![ctrl], entry.weight));
            }
        }

        let mut psd_map: Vec<(u16, u16)> = Vec::with_capacity(row_inputs.len());
        for (psd_row, inputs, weight) in row_inputs {
            let mut rule = PsdCorrectiveRule::new(format!("persona_psd_{psd_row}"), inputs);
            rule.weight = weight;
            let core_psd_idx = builder.add_psd_rule(rule);
            psd_map.push((psd_row, core_psd_idx));
        }

        let joint_count = self.joint_count();
        for joint_idx in 0..joint_count {
            let start = self.joint_control_offsets[joint_idx] as usize;
            let end = self.joint_control_offsets[joint_idx + 1] as usize;
            for k in start..end {
                let ch = self.joint_channels[k] as usize;
                let source = if ch < FACS_CHANNEL_COUNT {
                    Some(RigControlSource::Raw(FacsControl::ALL[ch]))
                } else if ch >= RAW_EXPRESSION_COUNT {
                    let psd_row = (ch - RAW_EXPRESSION_COUNT) as u16;
                    psd_map
                        .iter()
                        .find(|(r, _)| *r == psd_row)
                        .map(|(_, core_idx)| RigControlSource::Psd(*core_idx))
                } else {
                    None
                };

                if let Some(src) = source {
                    let d = self.joint_values[k];
                    builder.add_joint_drive(JointDriveEntry {
                        joint_index: joint_idx as u16,
                        source: src,
                        translation_delta: d.translation(),
                        rotation_euler_delta: d.rotation_deg(),
                    });
                }
            }
        }

        builder.build()
    }
}

fn build_csr_offsets<I>(len: usize, indices: I) -> (Vec<u32>, Vec<u32>)
where
    I: Iterator<Item = usize>,
{
    let mut counts = vec![0u32; len];
    for idx in indices {
        if idx < len {
            counts[idx] += 1;
        }
    }

    let mut offsets = Vec::with_capacity(len + 1);
    let mut running = 0u32;
    offsets.push(0);
    for &count in &counts {
        running += count;
        offsets.push(running);
    }

    let cursor = offsets[..len].to_vec();
    (offsets, cursor)
}

#[inline]
fn joint_delta_quat(d: PersonaJointDelta9) -> Quat {
    let rx = if d.rx.is_finite() {
        d.rx.to_radians()
    } else {
        0.0
    };
    let ry = if d.ry.is_finite() {
        d.ry.to_radians()
    } else {
        0.0
    };
    let rz = if d.rz.is_finite() {
        d.rz.to_radians()
    } else {
        0.0
    };
    let q = Quat::from_euler(EulerRot::ZYX, rz, ry, rx);
    if q.is_finite() && q.length_squared() > 1e-8 {
        q.normalize()
    } else {
        Quat::IDENTITY
    }
}

const STACK_JOINT_CACHE_LEN: usize = 256;

#[derive(Clone, Copy, Default)]
struct PrecomputedJointDelta {
    pivot: Vec3,
    target: Vec3,
    linear: Mat3,
}

impl PrecomputedJointDelta {
    #[inline]
    fn from_joint(pivot_raw: Vec3, d: PersonaJointDelta9) -> Self {
        let pivot = if pivot_raw.is_finite() {
            pivot_raw
        } else {
            Vec3::ZERO
        };
        let tx = if d.tx.is_finite() { d.tx } else { 0.0 };
        let ty = if d.ty.is_finite() { d.ty } else { 0.0 };
        let tz = if d.tz.is_finite() { d.tz } else { 0.0 };
        let sx = if d.sx.is_finite() {
            (1.0 + d.sx).clamp(0.1, 4.0)
        } else {
            1.0
        };
        let sy = if d.sy.is_finite() {
            (1.0 + d.sy).clamp(0.1, 4.0)
        } else {
            1.0
        };
        let sz = if d.sz.is_finite() {
            (1.0 + d.sz).clamp(0.1, 4.0)
        } else {
            1.0
        };
        let dq = if (d.rx == 0.0 || !d.rx.is_finite())
            && (d.ry == 0.0 || !d.ry.is_finite())
            && (d.rz == 0.0 || !d.rz.is_finite())
        {
            Quat::IDENTITY
        } else {
            joint_delta_quat(d)
        };
        let mut linear = Mat3::from_quat(dq);
        linear.x_axis *= sx;
        linear.y_axis *= sy;
        linear.z_axis *= sz;
        Self {
            pivot,
            target: pivot + Vec3::new(tx, ty, tz),
            linear,
        }
    }

    #[inline]
    fn apply(self, rest_p: Vec3) -> Vec3 {
        self.target + self.linear * (rest_p - self.pivot)
    }
}

#[inline]
fn fill_precomputed_joint_deltas(
    rest_positions_m: &[Vec3],
    joint_deltas: &[PersonaJointDelta9],
    cache: &mut [PrecomputedJointDelta],
) {
    for (j_idx, (slot, &delta)) in cache.iter_mut().zip(joint_deltas.iter()).enumerate() {
        let pivot = rest_positions_m.get(j_idx).copied().unwrap_or(Vec3::ZERO);
        *slot = PrecomputedJointDelta::from_joint(pivot, delta);
    }
}

fn apply_precomputed_facial_deltas(
    cache: &[PrecomputedJointDelta],
    skinning_joints: &[[u16; 4]],
    skinning_weights: &[[f32; 4]],
    rest_positions: &[Vec3],
    out_positions: &mut [Vec3],
    count: usize,
) {
    for i in 0..count {
        let rest_p = if rest_positions[i].is_finite() {
            rest_positions[i]
        } else {
            Vec3::ZERO
        };

        let (Some(&joints), Some(&weights)) = (skinning_joints.get(i), skinning_weights.get(i))
        else {
            out_positions[i] = rest_p;
            continue;
        };

        let mut w_sum = 0.0_f32;
        for &w in &weights {
            if w.is_finite() && w > 0.0 {
                w_sum += w;
            }
        }
        if w_sum <= 1e-7 {
            out_positions[i] = rest_p;
            continue;
        }

        let inv_scale = if w_sum > 1.0 { 1.0 / w_sum } else { 1.0 };
        let mut accum = Vec3::ZERO;
        let mut used_w = 0.0_f32;

        for k in 0..4 {
            let w_raw = weights[k];
            if !w_raw.is_finite() || w_raw <= 0.0 {
                continue;
            }
            let Some(&pre) = cache.get(joints[k] as usize) else {
                continue;
            };
            let w = w_raw * inv_scale;
            accum += pre.apply(rest_p) * w;
            used_w += w;
        }

        let remainder = (1.0 - used_w).max(0.0);
        let result = accum + rest_p * remainder;
        out_positions[i] = if result.is_finite() { result } else { rest_p };
    }
}

#[cfg(test)]
#[inline]
fn apply_joint_delta_to_point(rest_p: Vec3, pivot: Vec3, d: PersonaJointDelta9) -> Vec3 {
    let tx = if d.tx.is_finite() { d.tx } else { 0.0 };
    let ty = if d.ty.is_finite() { d.ty } else { 0.0 };
    let tz = if d.tz.is_finite() { d.tz } else { 0.0 };
    let sx = if d.sx.is_finite() {
        (1.0 + d.sx).clamp(0.1, 4.0)
    } else {
        1.0
    };
    let sy = if d.sy.is_finite() {
        (1.0 + d.sy).clamp(0.1, 4.0)
    } else {
        1.0
    };
    let sz = if d.sz.is_finite() {
        (1.0 + d.sz).clamp(0.1, 4.0)
    } else {
        1.0
    };
    let dt = Vec3::new(tx, ty, tz);
    let ds = Vec3::new(sx, sy, sz);
    let dq = joint_delta_quat(d);
    let local = (rest_p - pivot) * ds;
    pivot + dt + dq * local
}

/// Landmark anchors (in the target head mesh's own Y-up, `+Z` forward space,
/// `-X` = anatomical left, `+X` = anatomical right) used by
/// [`apply_facs_expressions_procedural_with_landmarks`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProceduralFaceLandmarks {
    pub head_center: Vec3,
    pub face_width: f32,
    pub face_height: f32,
    pub face_front_z: f32,
    pub jaw_pivot: Vec3,
    pub mouth_center: Vec3,
    pub mouth_half_width: f32,
    pub eye_left: Vec3,
    pub eye_right: Vec3,
    pub eye_radius: f32,
    pub brow_left: Vec3,
    pub brow_right: Vec3,
}

impl ProceduralFaceLandmarks {
    /// Estimates canonical facial landmark anchors from an arbitrary unrigged head
    /// mesh (works for both SI-meter heads like `ElizaCassan_head_lod0_mesh` and
    /// unscaled bust scans like `LeePerrySmith.glb`).
    #[must_use]
    pub fn estimate_from_positions(rest_positions: &[Vec3]) -> Option<Self> {
        let mut min_v = Vec3::splat(f32::INFINITY);
        let mut max_v = Vec3::splat(f32::NEG_INFINITY);
        let mut any_finite = false;

        for &p in rest_positions {
            if p.is_finite() {
                min_v = min_v.min(p);
                max_v = max_v.max(p);
                any_finite = true;
            }
        }
        if !any_finite {
            return None;
        }
        let extent = max_v - min_v;
        if extent.y <= 1e-5 || extent.x <= 1e-5 || extent.z <= 1e-5 {
            return None;
        }

        let center = 0.5 * (min_v + max_v);
        let front_thresh = max_v.z - 0.38 * extent.z;

        // Focus vertically on the anterior face plane so neck stubs / cranial backs
        // do not bias chin, mouth, eye, or brow elevations.
        let mut front_min_y = f32::INFINITY;
        let mut front_max_y = f32::NEG_INFINITY;
        let mut front_sum_x = 0.0_f32;
        let mut front_abs_dx_sum = 0.0_f32;
        let mut front_count = 0usize;

        for &p in rest_positions {
            if p.is_finite() && p.z >= front_thresh {
                front_min_y = front_min_y.min(p.y);
                front_max_y = front_max_y.max(p.y);
                front_sum_x += p.x;
                front_abs_dx_sum += (p.x - center.x).abs();
                front_count += 1;
            }
        }

        let (cx, face_bottom_y, face_top_y, face_width) = if front_count >= 8 {
            let mean_x = front_sum_x / (front_count as f32);
            let mean_abs_dx = front_abs_dx_sum / (front_count as f32);
            let est_w = (mean_abs_dx * 3.4).clamp(0.45 * extent.x, 0.92 * extent.x);
            (mean_x, front_min_y, front_max_y, est_w)
        } else {
            (center.x, min_v.y, max_v.y, 0.72 * extent.x)
        };

        let face_height = (face_top_y - face_bottom_y).max(0.45 * extent.y);
        let mouth_y = face_bottom_y + 0.26 * face_height;
        let eye_y = face_bottom_y + 0.56 * face_height;
        let brow_y = face_bottom_y + 0.68 * face_height;
        let eye_dx = 0.165 * face_width;
        let mouth_half_width = 0.21 * face_width;
        let eye_radius = (0.095 * face_width).max(0.06 * face_height);
        let face_front_z = max_v.z - 0.10 * extent.z;

        Some(Self {
            head_center: Vec3::new(cx, face_bottom_y + 0.50 * face_height, center.z),
            face_width,
            face_height,
            face_front_z,
            jaw_pivot: Vec3::new(cx, eye_y - 0.08 * face_height, center.z - 0.04 * extent.z),
            mouth_center: Vec3::new(cx, mouth_y, face_front_z),
            mouth_half_width,
            eye_left: Vec3::new(cx - eye_dx, eye_y, face_front_z),
            eye_right: Vec3::new(cx + eye_dx, eye_y, face_front_z),
            eye_radius,
            brow_left: Vec3::new(cx - 0.11 * face_width, brow_y, face_front_z),
            brow_right: Vec3::new(cx + 0.11 * face_width, brow_y, face_front_z),
        })
    }
}

#[inline]
fn raw_facs(raw: &[f32; RAW_EXPRESSION_COUNT], ctrl: FacsControl) -> f32 {
    let v = raw[ctrl.index()];
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
fn gauss_sq(dist_sq: f32, sigma: f32) -> f32 {
    let inv_two_s2 = 0.5 / (sigma * sigma).max(1e-8);
    (-dist_sq * inv_two_s2).exp()
}

#[inline]
fn smooth_unit(t: f32) -> f32 {
    let u = t.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

/// Landmark-guided procedural FACS deformation fallback for unrigged head meshes
/// (such as `ElizaCassan_head_lod0_mesh` or `LeePerrySmith.glb`).
///
/// Auto-estimates anatomical facial anchors via
/// [`ProceduralFaceLandmarks::estimate_from_positions`] and visibly drives
/// `JawOpen`/`JawForward`/`JawLeft`/`JawRight`, `MouthSmileLeft`/`Right`,
/// `MouthFrownLeft`/`Right`, `MouthPucker`, `MouthFunnel`,
/// `BrowInnerUp`/`BrowDown`/`BrowOuterUp`, and `EyeBlinkLeft`/`Right` / `EyeWide`.
pub fn apply_facs_expressions_procedural(
    raw_expressions: &[f32; RAW_EXPRESSION_COUNT],
    rest_positions: &[Vec3],
    out_positions: &mut [Vec3],
) {
    let count = rest_positions.len().min(out_positions.len());
    if count == 0 {
        return;
    }
    let Some(landmarks) = ProceduralFaceLandmarks::estimate_from_positions(rest_positions) else {
        for i in 0..count {
            out_positions[i] = if rest_positions[i].is_finite() {
                rest_positions[i]
            } else {
                Vec3::ZERO
            };
        }
        return;
    };
    apply_facs_expressions_procedural_with_landmarks(
        raw_expressions,
        &landmarks,
        rest_positions,
        out_positions,
    );
}

/// Applies procedural FACS facial expressions using caller-provided
/// [`ProceduralFaceLandmarks`]. Performs zero heap allocations.
pub fn apply_facs_expressions_procedural_with_landmarks(
    raw_expressions: &[f32; RAW_EXPRESSION_COUNT],
    lm: &ProceduralFaceLandmarks,
    rest_positions: &[Vec3],
    out_positions: &mut [Vec3],
) {
    let count = rest_positions.len().min(out_positions.len());
    if count == 0 {
        return;
    }

    let h = lm.face_height.max(1e-4);
    let w = lm.face_width.max(1e-4);

    let jaw_open = raw_facs(raw_expressions, FacsControl::JawOpen);
    let jaw_fwd = raw_facs(raw_expressions, FacsControl::JawForward);
    let jaw_left = raw_facs(raw_expressions, FacsControl::JawLeft);
    let jaw_right = raw_facs(raw_expressions, FacsControl::JawRight);

    let smile_l = raw_facs(raw_expressions, FacsControl::MouthSmileLeft);
    let smile_r = raw_facs(raw_expressions, FacsControl::MouthSmileRight);
    let frown_l = raw_facs(raw_expressions, FacsControl::MouthFrownLeft);
    let frown_r = raw_facs(raw_expressions, FacsControl::MouthFrownRight);
    let pucker = raw_facs(raw_expressions, FacsControl::MouthPucker);
    let funnel = raw_facs(raw_expressions, FacsControl::MouthFunnel);

    let brow_inner_up = raw_facs(raw_expressions, FacsControl::BrowInnerUp);
    let brow_down_l = raw_facs(raw_expressions, FacsControl::BrowDownLeft);
    let brow_down_r = raw_facs(raw_expressions, FacsControl::BrowDownRight);
    let brow_outer_l = raw_facs(raw_expressions, FacsControl::BrowOuterUpLeft);
    let brow_outer_r = raw_facs(raw_expressions, FacsControl::BrowOuterUpRight);

    let blink_l = raw_facs(raw_expressions, FacsControl::EyeBlinkLeft);
    let blink_r = raw_facs(raw_expressions, FacsControl::EyeBlinkRight);
    let wide_l = raw_facs(raw_expressions, FacsControl::EyeWideLeft);
    let wide_r = raw_facs(raw_expressions, FacsControl::EyeWideRight);

    let mouth_l = Vec3::new(
        lm.mouth_center.x - lm.mouth_half_width,
        lm.mouth_center.y,
        lm.mouth_center.z,
    );
    let mouth_r = Vec3::new(
        lm.mouth_center.x + lm.mouth_half_width,
        lm.mouth_center.y,
        lm.mouth_center.z,
    );
    let glabella = Vec3::new(
        lm.head_center.x,
        0.5 * (lm.brow_left.y + lm.brow_right.y),
        lm.face_front_z,
    );

    // Positive X rotation swings anterior chin (+Z, below pivot) downward (-Y) and slightly back (-Z).
    let jaw_rot = Quat::from_rotation_x(jaw_open * 18.0_f32.to_radians());
    let has_jaw = (jaw_open + jaw_fwd + jaw_left + jaw_right) > 1e-6;
    let has_smile = (smile_l + smile_r + frown_l + frown_r + pucker + funnel) > 1e-6;
    let has_brow = (brow_inner_up + brow_down_l + brow_down_r + brow_outer_l + brow_outer_r) > 1e-6;
    let has_eye = (blink_l + blink_r + wide_l + wide_r) > 1e-6;

    let z_back = lm.head_center.z - 0.15 * h;
    let z_span = (lm.face_front_z - z_back).max(1e-4);

    for i in 0..count {
        let p = if rest_positions[i].is_finite() {
            rest_positions[i]
        } else {
            Vec3::ZERO
        };

        // Smooth anterior gate prevents expressions from pulling the back of the cranium.
        let ant_gate = smooth_unit((p.z - z_back) / z_span);
        if ant_gate <= 1e-5 {
            out_positions[i] = p;
            continue;
        }

        let mut out_p = p;

        // 1. Jaw hinge rotation + lateral/forward mandible translation.
        if has_jaw {
            let below_mouth = smooth_unit((lm.mouth_center.y + 0.025 * h - p.y) / (0.14 * h));
            let lat_jaw =
                1.0 - smooth_unit(((p.x - lm.head_center.x).abs() - 0.28 * w) / (0.28 * w));
            let jaw_w = below_mouth * lat_jaw * ant_gate;
            if jaw_w > 1e-5 {
                let rel = p - lm.jaw_pivot;
                let rot_disp = (jaw_rot * rel) - rel;
                let trans_disp = Vec3::new(
                    (jaw_right - jaw_left) * 0.032 * w,
                    -jaw_open * 0.028 * h,
                    jaw_fwd * 0.035 * h,
                );
                out_p += (rot_disp + trans_disp) * jaw_w;
            }
        }

        // 2. Mouth smile/frown/pucker/funnel around bilateral mouth corners & lip center.
        if has_smile {
            let corner_sigma = (0.17 * w).max(0.11 * h);
            let wl = gauss_sq((p - mouth_l).length_squared(), corner_sigma) * ant_gate;
            let wr = gauss_sq((p - mouth_r).length_squared(), corner_sigma) * ant_gate;

            // Left corner (-X) lifts upward (+Y), outward (-X), and slightly back (-Z).
            let smile_disp_l = Vec3::new(
                -smile_l * 0.044 * w,
                (smile_l * 0.056 - frown_l * 0.040) * h,
                -smile_l * 0.020 * h,
            );
            let smile_disp_r = Vec3::new(
                smile_r * 0.044 * w,
                (smile_r * 0.056 - frown_r * 0.040) * h,
                -smile_r * 0.020 * h,
            );
            out_p += smile_disp_l * wl + smile_disp_r * wr;

            if pucker + funnel > 1e-6 {
                let lip_sigma = (0.16 * w).max(0.10 * h);
                let wm = gauss_sq((p - lm.mouth_center).length_squared(), lip_sigma) * ant_gate;
                let dx = p.x - lm.mouth_center.x;
                let dy = p.y - lm.mouth_center.y;
                out_p += Vec3::new(
                    -dx * (0.28 * pucker + 0.14 * funnel) * wm,
                    -dy * (0.12 * pucker - 0.14 * funnel) * wm,
                    (0.032 * pucker + 0.024 * funnel) * h * wm,
                );
            }
        }

        // 3. Brow inner raise / outer raise / corrugator frown.
        if has_brow {
            let inner_sigma = (0.16 * w).max(0.095 * h);
            let brow_sigma = (0.14 * w).max(0.085 * h);
            let w_inner = gauss_sq((p - glabella).length_squared(), inner_sigma) * ant_gate;
            let w_bl = gauss_sq((p - lm.brow_left).length_squared(), brow_sigma) * ant_gate;
            let w_br = gauss_sq((p - lm.brow_right).length_squared(), brow_sigma) * ant_gate;

            out_p.y += brow_inner_up * 0.045 * h * w_inner;
            out_p.y += (brow_outer_l - brow_down_l) * 0.036 * h * w_bl;
            out_p.y += (brow_outer_r - brow_down_r) * 0.036 * h * w_br;
        }

        // 4. Eye blinks and wide-eye lid retraction.
        if has_eye {
            let sigma_eye = lm.eye_radius.max(0.05 * h);
            let apply_eye = |eye: Vec3, blink: f32, wide: f32| -> f32 {
                if blink + wide <= 1e-6 {
                    return 0.0;
                }
                let dx = (p.x - eye.x) / (1.35 * sigma_eye);
                let dy = (p.y - eye.y) / (0.85 * sigma_eye);
                let dz = (p.z - eye.z) / (1.50 * sigma_eye);
                let w_eye = (-(0.5 * (dx * dx + dy * dy + dz * dz))).exp() * ant_gate;
                let upper_mask =
                    smooth_unit((p.y - (eye.y - 0.15 * sigma_eye)) / (0.45 * sigma_eye));
                let lower_mask =
                    smooth_unit(((eye.y + 0.10 * sigma_eye) - p.y) / (0.45 * sigma_eye));
                (-blink * 0.62 * sigma_eye * upper_mask
                    + blink * 0.18 * sigma_eye * lower_mask
                    + wide * 0.34 * sigma_eye * upper_mask)
                    * w_eye
            };
            out_p.y += apply_eye(lm.eye_left, blink_l, wide_l);
            out_p.y += apply_eye(lm.eye_right, blink_r, wide_r);
        }

        out_positions[i] = if out_p.is_finite() { out_p } else { p };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_solver() -> PersonaRigSolver {
        PersonaRigSolver {
            psd_entries: vec![
                PersonaPsdEntry {
                    psd_row: 0,
                    raw_col: 17, // JawOpen
                    weight: 1.0,
                },
                PersonaPsdEntry {
                    psd_row: 0,
                    raw_col: 23, // MouthSmileLeft
                    weight: 1.5, // tests >1.0 clamping after multiplication
                },
            ],
            joint_control_offsets: vec![0, 2, 2],
            joint_channels: vec![17, RAW_EXPRESSION_COUNT as u16],
            joint_values: vec![
                PersonaJointDelta9 {
                    ty: -0.02,
                    rx: 15.0,
                    ..Default::default()
                },
                PersonaJointDelta9 {
                    tx: 0.01,
                    rz: 5.0,
                    ..Default::default()
                },
            ],
            bs_offsets: vec![0, 1],
            bs_channels: vec![RAW_EXPRESSION_COUNT as u16],
            bs_weights: vec![0.8],
            blendshape_count: 1,
            rest_positions_m: vec![Vec3::new(0.0, 1.5, 0.0), Vec3::new(0.0, 0.1, 0.0)],
            rest_rotations: vec![Quat::IDENTITY, Quat::IDENTITY],
        }
    }

    #[test]
    fn psd_multiplicative_clamping_and_zero_alloc_eval() {
        let solver = sample_solver();
        let mut output = PersonaRigOutput::preallocated_for(&solver);
        let psd_cap = output.psd_values.capacity();
        let joint_cap = output.joint_deltas.capacity();
        let bs_cap = output.blendshape_weights.capacity();
        let psd_ptr = output.psd_values.as_ptr();
        let joint_ptr = output.joint_deltas.as_ptr();
        let bs_ptr = output.blendshape_weights.as_ptr();

        let mut raw = [0.0f32; RAW_EXPRESSION_COUNT];
        raw[17] = 1.5; // should clamp to 1.0
        raw[23] = 0.8; // 1.0 * 0.8 * 1.5 = 1.2 -> clamps to 1.0

        solver.evaluate_into(&raw, &mut output);

        assert!((output.psd_values[0] - 1.0).abs() < 1e-6);
        assert_eq!(output.psd_values[1], 0.0);
        assert!((output.joint_deltas[0].ty - (-0.02)).abs() < 1e-6);
        assert!((output.joint_deltas[0].tx - 0.01).abs() < 1e-6);
        assert!((output.blendshape_weights[0] - 0.8).abs() < 1e-6);

        // Verify no buffer reallocations occurred
        assert_eq!(output.psd_values.capacity(), psd_cap);
        assert_eq!(output.joint_deltas.capacity(), joint_cap);
        assert_eq!(output.blendshape_weights.capacity(), bs_cap);
        assert_eq!(output.psd_values.as_ptr(), psd_ptr);
        assert_eq!(output.joint_deltas.as_ptr(), joint_ptr);
        assert_eq!(output.blendshape_weights.as_ptr(), bs_ptr);
    }

    #[test]
    fn fitted_bind_reconstructs_local_transforms() {
        let solver = sample_solver();
        let mut output = PersonaRigOutput::preallocated_for(&solver);
        let mut raw = [0.0f32; RAW_EXPRESSION_COUNT];
        raw[17] = 0.5;
        raw[23] = 0.5; // psd[0] = 0.5 * 0.5 * 1.5 = 0.375

        solver.evaluate_into(&raw, &mut output);
        let (positions, rotations) = solver.fitted_bind(&output.joint_deltas);

        assert_eq!(positions.len(), 2);
        assert!((positions[0] - Vec3::new(0.00375, 1.49, 0.0)).length() < 1e-5);
        assert_eq!(positions[1], Vec3::new(0.0, 0.1, 0.0));
        assert!(rotations[0].is_normalized());
        assert!(rotations[1].dot(Quat::IDENTITY).abs() > 1.0 - 1e-6);
    }

    #[test]
    fn bridges_to_core_riglogic_52() {
        let solver = sample_solver();
        let core_rig = solver.to_core_riglogic_52();
        let mut facs = [0.0f32; FACS_CHANNEL_COUNT];
        facs[FacsControl::JawOpen.index()] = 1.0;
        facs[FacsControl::MouthSmileLeft.index()] = 0.5;

        let out = core_rig.evaluate(&facs);
        assert!(!out.facial_joint_deltas.is_empty());
        assert!((out.facial_joint_deltas[0].translation.y - (-0.02)).abs() < 1e-6);
    }

    #[test]
    fn full_layer_dna_roundtrips_into_rig_solver_and_evaluates() {
        use crate::dna_codec::{
            DnaBlendshapeDrive, DnaBlendshapeVertexDelta, DnaGeometryData, DnaJointDrive,
            DnaPsdEntry, DnaReader, DnaWrinkleCurveMapping, DnaWriter,
        };

        let def = DnaDefinitionData {
            joint_names: vec!["skull".into(), "jaw".into(), "lip_l".into()],
            mesh_names: vec!["face_lod0".into()],
            parent_indices: vec![-1, 0, 0],
            rest_positions_m: vec![
                Vec3::new(0.0, 1.65, 0.0),
                Vec3::new(0.0, -0.05, 0.04),
                Vec3::new(0.03, -0.03, 0.07),
            ],
            rest_rotations: vec![Quat::IDENTITY, Quat::IDENTITY, Quat::IDENTITY],
        };

        let behv = DnaBehaviorData {
            psd_entries: vec![
                DnaPsdEntry {
                    psd_row: 0,
                    raw_col: 17, // JawOpen
                    weight: 1.0,
                },
                DnaPsdEntry {
                    psd_row: 0,
                    raw_col: 23, // MouthSmileLeft
                    weight: 1.5,
                },
            ],
            joint_drives: vec![
                DnaJointDrive {
                    joint_index: 1,
                    control_channel: 17,
                    translation_m: [0.0, -0.02, 0.0],
                    rotation_deg: [15.0, 0.0, 0.0],
                    scale: [0.0, 0.0, 0.0],
                },
                DnaJointDrive {
                    joint_index: 2,
                    control_channel: RAW_EXPRESSION_COUNT as u16, // PSD row 0
                    translation_m: [0.01, 0.005, 0.0],
                    rotation_deg: [0.0, 0.0, 6.0],
                    scale: [0.0, 0.0, 0.0],
                },
            ],
            blendshape_count: 2,
            blendshape_drives: vec![
                DnaBlendshapeDrive {
                    blendshape_index: 0,
                    control_channel: 17,
                    weight: 0.9,
                },
                DnaBlendshapeDrive {
                    blendshape_index: 1,
                    control_channel: RAW_EXPRESSION_COUNT as u16,
                    weight: 0.8,
                },
            ],
            wrinkle_mappings: vec![DnaWrinkleCurveMapping {
                curve_name: "nasolabial_l".into(),
                wrinkle_map_index: 0,
                control_channel: RAW_EXPRESSION_COUNT as u16,
                from_value: 0.05,
                to_value: 1.0,
                slope: 1.0,
                cut: 0.0,
            }],
        };

        let geom = DnaGeometryData {
            mesh_vertex_counts: vec![500],
            blendshape_deltas: vec![DnaBlendshapeVertexDelta {
                mesh_index: 0,
                blendshape_index: 1,
                vertex_index: 12,
                delta_m: Vec3::new(0.003, 0.004, 0.0),
            }],
        };

        let dna_bytes = DnaWriter::write_synthetic_full_dna(&def, &behv, &geom);
        let mut reader = DnaReader::new(&dna_bytes);
        let (_parsed, decoded_def, decoded_behv, decoded_geom) =
            reader.parse_full_layers().expect("full DNA must parse");

        assert_eq!(decoded_geom.mesh_vertex_counts, vec![500]);
        assert_eq!(decoded_geom.blendshape_deltas.len(), 1);

        let solver = PersonaRigSolver::from_dna_layers(&decoded_def, &decoded_behv);
        assert_eq!(solver.joint_count(), 3);
        assert_eq!(solver.blendshape_count, 2);

        let mut raw = [0.0_f32; RAW_EXPRESSION_COUNT];
        raw[17] = 0.5;
        raw[23] = 0.5; // PSD[0] = 0.5 * 0.5 * 1.5 = 0.375

        let out = solver.evaluate(&raw);
        assert!((out.psd_values[0] - 0.375).abs() < 1e-5);
        assert!((out.joint_deltas[1].ty - (-0.01)).abs() < 1e-5);
        assert!((out.joint_deltas[1].rx - 7.5).abs() < 1e-4);
        assert!((out.joint_deltas[2].tx - 0.00375).abs() < 1e-5);
        assert!((out.blendshape_weights[0] - 0.45).abs() < 1e-5);
        assert!((out.blendshape_weights[1] - 0.30).abs() < 1e-5);

        let (positions, rotations) = solver.fitted_bind(&out.joint_deltas);
        assert!((positions[1] - Vec3::new(0.0, -0.06, 0.04)).length() < 1e-5);
        assert!((positions[2] - Vec3::new(0.03375, -0.028125, 0.07)).length() < 1e-5);
        assert!(rotations.iter().all(|q| q.is_normalized()));

        let wrinkles = decoded_behv.evaluate_wrinkle_curves(&raw, &out.psd_values);
        assert!((wrinkles[0] - 0.375).abs() < 1e-5);
    }

    #[test]
    fn rig_solver_applies_facial_deltas_and_star_correctives_to_mesh() {
        use crate::anatomy_phenotype::StarSparseCorrectiveRule;

        let solver = PersonaRigSolver {
            psd_entries: vec![
                PersonaPsdEntry {
                    psd_row: 0,
                    raw_col: FacsControl::JawOpen.index() as u16,
                    weight: 1.0,
                },
                PersonaPsdEntry {
                    psd_row: 0,
                    raw_col: FacsControl::MouthSmileLeft.index() as u16,
                    weight: 1.0,
                },
            ],
            joint_control_offsets: vec![0, 1, 3],
            joint_channels: vec![
                FacsControl::JawOpen.index() as u16,
                FacsControl::MouthSmileLeft.index() as u16,
                RAW_EXPRESSION_COUNT as u16, // PSD row 0
            ],
            joint_values: vec![
                // Joint 0: jaw opens downward (`+rx` swings anterior `+Z` chin down `-Y`).
                PersonaJointDelta9 {
                    ty: -0.008,
                    rx: 18.0,
                    ..Default::default()
                },
                // Joint 1: left lip corner lifts upward and outward (`-X`).
                PersonaJointDelta9 {
                    tx: -0.006,
                    ty: 0.010,
                    ..Default::default()
                },
                PersonaJointDelta9 {
                    tz: -0.004,
                    ..Default::default()
                },
            ],
            bs_offsets: vec![0],
            bs_channels: Vec::new(),
            bs_weights: Vec::new(),
            blendshape_count: 0,
            rest_positions_m: vec![
                Vec3::new(0.0, 1.59, 0.01),    // jaw pivot
                Vec3::new(-0.028, 1.54, 0.09), // mouth corner left pivot
            ],
            rest_rotations: vec![Quat::IDENTITY, Quat::IDENTITY],
        };

        let mut raw = [0.0_f32; RAW_EXPRESSION_COUNT];
        raw[FacsControl::JawOpen.index()] = 1.0;
        raw[FacsControl::MouthSmileLeft.index()] = 1.0;
        let out = solver.evaluate(&raw);

        let rest_positions = [
            Vec3::new(0.0, 1.50, 0.09),    // v0: chin (100% jaw)
            Vec3::new(-0.028, 1.54, 0.09), // v1: mouth corner L (100% lip_l)
            Vec3::new(0.0, 1.70, -0.02),   // v2: skull crown (0% weight)
            Vec3::new(0.0, 1.56, 0.08),    // v3: partial cheek (0.4 lip_l, remainder rest)
            Vec3::new(0.0, 1.52, 0.085),   // v4: over-normalized weights (1.0 + 1.0)
        ];
        let joints = [
            [0, 0, 0, 0],
            [1, 0, 0, 0],
            [0, 0, 0, 0],
            [1, 99, 0, 0], // tests out-of-range joint slot skip
            [0, 1, 0, 0],
        ];
        let weights = [
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.4, 0.2, 0.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
        ];

        let mut posed = vec![Vec3::ZERO; rest_positions.len()];
        solver.apply_facial_deltas_to_mesh(&out, &joints, &weights, &rest_positions, &mut posed);

        assert!(posed.iter().all(|v| v.is_finite()));
        assert!(
            posed[0].y < rest_positions[0].y - 0.02,
            "jaw open must drop chin"
        );
        assert!(
            posed[1].y > rest_positions[1].y + 0.009,
            "smile must lift mouth corner Y"
        );
        assert!(
            posed[1].x < rest_positions[1].x - 0.005,
            "left smile must pull corner outward (-X)"
        );
        assert!(
            posed[1].z < rest_positions[1].z - 0.003,
            "PSD row 0 corrective must pull corner back"
        );
        assert_eq!(
            posed[2], rest_positions[2],
            "unskinned skull must remain anchored"
        );
        assert!(
            (posed[3].y - (rest_positions[3].y + 0.004)).abs() < 1e-4,
            "partial skin weight must blend against rest position without origin shrinkage"
        );
        assert!(
            posed[4].distance(rest_positions[4]) < 0.05,
            "over-normalized weights (>1.0) must normalize safely"
        );

        // Compose with StarSparsePoseCorrective driven by jaw joint X rotation.
        let correctives = StarSparsePoseCorrective::new(vec![StarSparseCorrectiveRule {
            joint_index: 0,
            axis_local: Vec3::X,
            trigger_angle_rad: 18.0_f32.to_radians(),
            affected_vertices: vec![0],
            sparse_deltas: vec![Vec3::new(0.0, -0.005, 0.007)],
        }]);
        let mut posed_corr = vec![Vec3::ZERO; rest_positions.len()];
        solver.apply_facial_deltas_with_correctives(
            &out,
            &correctives,
            &joints,
            &weights,
            &rest_positions,
            &mut posed_corr,
        );
        assert!((posed_corr[0] - (posed[0] + Vec3::new(0.0, -0.005, 0.007))).length() < 1e-5);
        assert_eq!(
            posed_corr[1], posed[1],
            "sparse corrective must leave unaffected vertices intact"
        );
    }

    #[test]
    fn procedural_facs_deforms_smile_jaw_brow_and_blink_across_scales() {
        // Test on a synthetic SI-meter head matching ElizaCassan scale (`~0.22m` tall, `y=1.50..1.72`).
        let mut rest = Vec::new();
        for iy in 0..=16 {
            let phi = -std::f32::consts::FRAC_PI_2 + std::f32::consts::PI * (iy as f32) / 16.0;
            let (sp, cp) = phi.sin_cos();
            for ix in 0..24 {
                let theta = std::f32::consts::TAU * (ix as f32) / 24.0;
                let (st, ct) = theta.sin_cos();
                rest.push(Vec3::new(
                    0.075 * cp * st,
                    1.61 + 0.11 * sp,
                    0.095 * cp * ct,
                ));
            }
        }
        let lm = ProceduralFaceLandmarks::estimate_from_positions(&rest)
            .expect("head mesh must produce valid landmarks");

        let nearest_idx = |target: Vec3| -> usize {
            rest.iter()
                .enumerate()
                .min_by(|a, b| {
                    a.1.distance_squared(target)
                        .total_cmp(&b.1.distance_squared(target))
                })
                .unwrap()
                .0
        };
        let chin_i = nearest_idx(Vec3::new(0.0, 1.515, 0.055));
        let corner_l_i = nearest_idx(Vec3::new(
            lm.mouth_center.x - lm.mouth_half_width,
            lm.mouth_center.y,
            lm.face_front_z,
        ));
        let corner_r_i = nearest_idx(Vec3::new(
            lm.mouth_center.x + lm.mouth_half_width,
            lm.mouth_center.y,
            lm.face_front_z,
        ));
        let glabella_i = nearest_idx(Vec3::new(lm.head_center.x, lm.brow_left.y, lm.face_front_z));
        let upper_lid_l_i = nearest_idx(Vec3::new(
            lm.eye_left.x,
            lm.eye_left.y + 0.45 * lm.eye_radius,
            lm.face_front_z,
        ));
        let back_skull_i = nearest_idx(Vec3::new(0.0, 1.61, -0.095));

        let mut out = vec![Vec3::ZERO; rest.len()];

        // Smile lifts left and right mouth corners upward and outward.
        let mut smile = [0.0_f32; RAW_EXPRESSION_COUNT];
        smile[FacsControl::MouthSmileLeft.index()] = 1.0;
        smile[FacsControl::MouthSmileRight.index()] = 1.0;
        apply_facs_expressions_procedural(&smile, &rest, &mut out);
        assert!(
            out[corner_l_i].y > rest[corner_l_i].y + 0.005,
            "left mouth corner must lift on smile"
        );
        assert!(
            out[corner_r_i].y > rest[corner_r_i].y + 0.005,
            "right mouth corner must lift on smile"
        );
        assert!(
            out[corner_l_i].x < rest[corner_l_i].x,
            "left corner pulls toward -X on smile"
        );
        assert!(
            out[corner_r_i].x > rest[corner_r_i].x,
            "right corner pulls toward +X on smile"
        );
        assert_eq!(
            out[back_skull_i], rest[back_skull_i],
            "back of skull must stay anchored"
        );

        // JawOpen visibly drops the chin downward.
        let mut jaw = [0.0_f32; RAW_EXPRESSION_COUNT];
        jaw[FacsControl::JawOpen.index()] = 1.0;
        apply_facs_expressions_procedural(&jaw, &rest, &mut out);
        assert!(
            out[chin_i].y < rest[chin_i].y - 0.015,
            "JawOpen must lower chin visibly"
        );

        // BrowInnerUp lifts the inner brow / glabella upward.
        let mut brow = [0.0_f32; RAW_EXPRESSION_COUNT];
        brow[FacsControl::BrowInnerUp.index()] = 1.0;
        apply_facs_expressions_procedural(&brow, &rest, &mut out);
        assert!(
            out[glabella_i].y > rest[glabella_i].y + 0.004,
            "BrowInnerUp must raise inner brow"
        );

        // EyeBlinkLeft lowers the left upper eyelid cleanly.
        let mut blink = [0.0_f32; RAW_EXPRESSION_COUNT];
        blink[FacsControl::EyeBlinkLeft.index()] = 1.0;
        apply_facs_expressions_procedural(&blink, &rest, &mut out);
        assert!(
            out[upper_lid_l_i].y < rest[upper_lid_l_i].y - 0.002,
            "EyeBlinkLeft must drop upper lid"
        );
        assert!(out.iter().all(|v| v.is_finite()));
    }

    fn reference_evaluate_psd_dual_pass(
        solver: &PersonaRigSolver,
        raw_expressions: &[f32; RAW_EXPRESSION_COUNT],
        out: &mut [f32],
    ) {
        out.fill(0.0);
        for entry in &solver.psd_entries {
            let row = entry.psd_row as usize;
            if row < TOTAL_PSD_CHANNELS {
                out[row] = 1.0;
            }
        }
        for entry in &solver.psd_entries {
            let row = entry.psd_row as usize;
            let col = entry.raw_col as usize;
            if row < TOTAL_PSD_CHANNELS && col < RAW_EXPRESSION_COUNT {
                let raw_val = raw_expressions[col].clamp(0.0, 1.0);
                out[row] *= raw_val * entry.weight;
            }
        }
        for v in out.iter_mut() {
            *v = v.clamp(0.0, 1.0);
        }
    }

    fn reference_apply_facial_deltas(
        solver: &PersonaRigSolver,
        output: &PersonaRigOutput,
        skinning_joints: &[[u16; 4]],
        skinning_weights: &[[f32; 4]],
        rest_positions: &[Vec3],
        out_positions: &mut [Vec3],
    ) {
        let count = rest_positions.len().min(out_positions.len());
        for i in 0..count {
            let rest_p = if rest_positions[i].is_finite() {
                rest_positions[i]
            } else {
                Vec3::ZERO
            };
            let (Some(&joints), Some(&weights)) = (skinning_joints.get(i), skinning_weights.get(i))
            else {
                out_positions[i] = rest_p;
                continue;
            };
            let mut w_sum = 0.0_f32;
            for &w in &weights {
                if w.is_finite() && w > 0.0 {
                    w_sum += w;
                }
            }
            if w_sum <= 1e-7 {
                out_positions[i] = rest_p;
                continue;
            }
            let inv_scale = if w_sum > 1.0 { 1.0 / w_sum } else { 1.0 };
            let mut accum = Vec3::ZERO;
            let mut used_w = 0.0_f32;
            for k in 0..4 {
                let w_raw = weights[k];
                if !w_raw.is_finite() || w_raw <= 0.0 {
                    continue;
                }
                let j_idx = joints[k] as usize;
                let Some(&delta) = output.joint_deltas.get(j_idx) else {
                    continue;
                };
                let pivot = solver
                    .rest_positions_m
                    .get(j_idx)
                    .copied()
                    .filter(|p| p.is_finite())
                    .unwrap_or(Vec3::ZERO);
                let posed = apply_joint_delta_to_point(rest_p, pivot, delta);
                let w = w_raw * inv_scale;
                accum += posed * w;
                used_w += w;
            }
            let remainder = (1.0 - used_w).max(0.0);
            let result = accum + rest_p * remainder;
            out_positions[i] = if result.is_finite() { result } else { rest_p };
        }
    }

    fn build_bench_rig(joint_count: usize) -> PersonaRigSolver {
        let mut psd_entries = Vec::with_capacity(545 * 3);
        for row in 0..545u16 {
            psd_entries.push(PersonaPsdEntry {
                psd_row: row,
                raw_col: (row as usize % RAW_EXPRESSION_COUNT) as u16,
                weight: 0.95,
            });
            psd_entries.push(PersonaPsdEntry {
                psd_row: row,
                raw_col: ((row as usize * 7 + 13) % RAW_EXPRESSION_COUNT) as u16,
                weight: 1.15,
            });
            psd_entries.push(PersonaPsdEntry {
                psd_row: row,
                raw_col: ((row as usize * 13 + 37) % RAW_EXPRESSION_COUNT) as u16,
                weight: 0.85,
            });
        }
        // Edge case: valid row with out-of-range raw_col must stay 1.0.
        psd_entries.push(PersonaPsdEntry {
            psd_row: 800,
            raw_col: RAW_EXPRESSION_COUNT as u16 + 5,
            weight: 0.5,
        });

        let mut joint_control_offsets = Vec::with_capacity(joint_count + 1);
        let mut joint_channels = Vec::with_capacity(joint_count * 2);
        let mut joint_values = Vec::with_capacity(joint_count * 2);
        let mut rest_positions_m = Vec::with_capacity(joint_count);
        let mut rest_rotations = Vec::with_capacity(joint_count);
        joint_control_offsets.push(0);
        for j in 0..joint_count {
            joint_channels.push((j % RAW_EXPRESSION_COUNT) as u16);
            joint_channels.push((RAW_EXPRESSION_COUNT + (j % 545)) as u16);
            let f = (j as f32) * 0.01;
            joint_values.push(PersonaJointDelta9 {
                tx: 0.002 * f.sin(),
                ty: -0.004 * f.cos(),
                tz: 0.001 * (2.0 * f).sin(),
                rx: 8.0 * f.sin(),
                ry: 5.0 * f.cos(),
                rz: 3.0 * (3.0 * f).sin(),
                sx: 0.05 * f.sin(),
                sy: -0.03 * f.cos(),
                sz: 0.02 * f.sin(),
            });
            joint_values.push(PersonaJointDelta9 {
                tx: 0.001,
                ty: 0.002,
                tz: -0.001,
                rx: -4.0,
                ry: 2.5,
                rz: 1.5,
                sx: 0.01,
                sy: 0.01,
                sz: -0.01,
            });
            joint_control_offsets.push(joint_channels.len() as u32);
            rest_positions_m.push(Vec3::new(0.05 * f.sin(), 1.55 + 0.08 * f.cos(), 0.04));
            rest_rotations.push(Quat::IDENTITY);
        }
        PersonaRigSolver {
            psd_entries,
            joint_control_offsets,
            joint_channels,
            joint_values,
            bs_offsets: vec![0],
            bs_channels: Vec::new(),
            bs_weights: Vec::new(),
            blendshape_count: 0,
            rest_positions_m,
            rest_rotations,
        }
    }

    fn percentiles_us(samples: &mut [f64]) -> (f64, f64, f64) {
        samples.sort_by(f64::total_cmp);
        let n = samples.len();
        (samples[0], samples[n / 2], samples[(n * 99) / 100])
    }

    #[test]
    fn optimized_rig_eval_matches_reference_and_reports_perf() {
        use std::hint::black_box;
        use std::time::Instant;

        let mut raw = [0.0_f32; RAW_EXPRESSION_COUNT];
        for (i, slot) in raw.iter_mut().enumerate() {
            *slot = ((i * 37 + 11) % 100) as f32 / 100.0;
        }
        // Exercise stack path (<=256 joints) and heap path (>256 joints).
        for joint_count in [120_usize, 320_usize] {
            let solver = build_bench_rig(joint_count);
            let mut output = PersonaRigOutput::preallocated_for(&solver);
            solver.evaluate_into(&raw, &mut output);

            let mut ref_psd = vec![0.0_f32; TOTAL_PSD_CHANNELS];
            reference_evaluate_psd_dual_pass(&solver, &raw, &mut ref_psd);
            let mut max_psd_diff = 0.0_f32;
            for (a, b) in output.psd_values.iter().zip(ref_psd.iter()) {
                max_psd_diff = max_psd_diff.max((a - b).abs());
            }
            assert!(
                max_psd_diff <= 1e-6,
                "PSD max diff exceeded 1e-6: {max_psd_diff}"
            );
            assert_eq!(output.psd_values[800], 1.0, "out-of-range raw_col row must stay 1.0");

            let vert_count = 2048_usize;
            let rest: Vec<Vec3> = (0..vert_count)
                .map(|i| {
                    let t = i as f32 * 0.013;
                    Vec3::new(0.08 * t.sin(), 1.50 + 0.22 * (i as f32 / vert_count as f32), 0.08 * t.cos())
                })
                .collect();
            let joints: Vec<[u16; 4]> = (0..vert_count)
                .map(|i| [
                    (i % joint_count) as u16,
                    ((i + 1) % joint_count) as u16,
                    ((i + 2) % joint_count) as u16,
                    ((i + 3) % joint_count) as u16,
                ])
                .collect();
            let weights: Vec<[f32; 4]> = vec![[0.4, 0.3, 0.2, 0.1]; vert_count];
            let mut out_ref = vec![Vec3::ZERO; vert_count];
            let mut out_opt = vec![Vec3::ZERO; vert_count];
            reference_apply_facial_deltas(&solver, &output, &joints, &weights, &rest, &mut out_ref);
            solver.apply_facial_deltas_to_mesh(&output, &joints, &weights, &rest, &mut out_opt);

            let mut max_mesh_diff = 0.0_f32;
            for (a, b) in out_ref.iter().zip(out_opt.iter()) {
                max_mesh_diff = max_mesh_diff.max((a.x - b.x).abs());
                max_mesh_diff = max_mesh_diff.max((a.y - b.y).abs());
                max_mesh_diff = max_mesh_diff.max((a.z - b.z).abs());
            }
            assert!(
                max_mesh_diff <= 1e-6,
                "joint_count={joint_count} mesh max diff exceeded 1e-6: {max_mesh_diff}"
            );

            if joint_count == 120 {
                let iters = 1000_usize;
                let mut t_ref_mesh = Vec::with_capacity(iters);
                let mut t_opt_mesh = Vec::with_capacity(iters);
                let mut t_ref_psd = Vec::with_capacity(iters);
                let mut t_opt_psd = Vec::with_capacity(iters);

                for _ in 0..iters {
                    let t0 = Instant::now();
                    reference_apply_facial_deltas(
                        black_box(&solver),
                        black_box(&output),
                        black_box(&joints),
                        black_box(&weights),
                        black_box(&rest),
                        black_box(&mut out_ref),
                    );
                    t_ref_mesh.push(t0.elapsed().as_secs_f64() * 1e6);

                    let t1 = Instant::now();
                    solver.apply_facial_deltas_to_mesh(
                        black_box(&output),
                        black_box(&joints),
                        black_box(&weights),
                        black_box(&rest),
                        black_box(&mut out_opt),
                    );
                    t_opt_mesh.push(t1.elapsed().as_secs_f64() * 1e6);

                    let t2 = Instant::now();
                    reference_evaluate_psd_dual_pass(
                        black_box(&solver),
                        black_box(&raw),
                        black_box(&mut ref_psd),
                    );
                    t_ref_psd.push(t2.elapsed().as_secs_f64() * 1e6);

                    let t3 = Instant::now();
                    solver.evaluate_into(black_box(&raw), black_box(&mut output));
                    t_opt_psd.push(t3.elapsed().as_secs_f64() * 1e6);
                }

                let (mr_min, mr_p50, mr_p99) = percentiles_us(&mut t_ref_mesh);
                let (mo_min, mo_p50, mo_p99) = percentiles_us(&mut t_opt_mesh);
                let (pr_min, pr_p50, pr_p99) = percentiles_us(&mut t_ref_psd);
                let (po_min, po_p50, po_p99) = percentiles_us(&mut t_opt_psd);
                eprintln!(
                    "RIG_BENCH mesh(120j,2048v): ref min/p50/p99={mr_min:.2}/{mr_p50:.2}/{mr_p99:.2}us -> opt={mo_min:.2}/{mo_p50:.2}/{mo_p99:.2}us ({:.2}x) max_diff={max_mesh_diff:.3e}",
                    mr_p50 / mo_p50.max(1e-9)
                );
                eprintln!(
                    "RIG_BENCH psd(1636 entries): ref_psd_only={pr_min:.2}/{pr_p50:.2}/{pr_p99:.2}us opt_full_eval={po_min:.2}/{po_p50:.2}/{po_p99:.2}us max_psd_diff={max_psd_diff:.3e}"
                );
            }
        }
    }
}
