// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Zero-readback GPU pass converting [`InstinctCrowdGpuRunner::output_buffer`] SoA
//! `ortho6d` poses directly into `GpuBoneAffine3x4` (`48 B`) skinning palettes.
//!
//! Strictly portable WGSL (`Capabilities::empty()`, zero `enable f16;`, `#![forbid(unsafe_code)]`).
//!
//! ## Compact `32`-Slot `GENNY` Representation (`6.94×` VRAM Cut)
//! Wave 15 PR `#1201` verified that the real `222`-bone `foreplay_anatomy` `GENNY`
//! skeleton has only **`32` unique linked bone slots** and `190` bit-identical
//! ancestor followers (`M_b == M_slot[bone_to_slot[b]]`). Storing only unique slots
//! in [`InstinctSkinPalettePass::palette_buffer`] shrinks GPU VRAM and write traffic by
//! `6.94×`:
//! - `1,024` live 3D agents × `32` slots × `48 B` = **`1,572,864 B` (`1.57 MB` / `1.50 MiB`)**
//! - `10,000` agents × `32` slots × `48 B` = **`15,360,000 B` (`15.36 MB` / `14.65 MiB`)**
//!
//! ## PR B Seam (`crowd_renderer.rs` `@group(0)` — keeps `CrowdSkinnedInstanceGpu` at `48 B`)
//! `crowd_renderer.rs` wires [`InstinctSkinPalettePass::palette_buffer`] directly (PR `#1244`):
//! 1. `@group(0) @binding(1) var<storage, read> b_live_palette: array<GpuBoneAffine3x4>;`
//!    bound directly to `palette_pass.palette_buffer()` (zero readback, zero copies).
//! 2. `@group(0) @binding(2) var<storage, read> b_bone_to_slot: array<u32>;`
//!    bound to the packed LUT from [`InstinctSkinPalettePass::bone_to_slot_u32`] (computed once at
//!    construction; `224 B` for `GENNY`, zero `generate_anatomy()` rebuilds per bind).
//! 3. `@group(0) @binding(3) var<uniform> u_live_pose: vec4<u32>;`
//!    (`x = slot_stride`, `y = max_live_agents`, `z = lut_bones`, `w = enabled`).
//! 4. `@group(1) @binding(4) var<storage, read> b_inst_pose_slot: array<u32>;`
//!    (`4 B`/instance side buffer copied in `cs_scatter_3d` from the free
//!    `CrowdPersonGpu.arch_cycle_tier_flags.w`, keeping `CrowdSkinnedInstanceGpu` at `48 B`;
//!    `@group(1) @binding(3)` is occupied by `b_bucket_offsets`).
//! 5. In `vs_skinned_3d::skin_bone_single`, when `live_tag != 0u`, resolve
//!    `slot = (b_bone_to_slot[b_idx >> 2u] >> ((b_idx & 3u) * 8u)) & 0xFFu` and read
//!    `b_live_palette[(live_tag - 1u) * slot_stride + slot]`; when `live_tag == 0u`,
//!    fall through to the existing baked `b_pose_bones` atlas unchanged.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::sync::mpsc;

use bytemuck::{Pod, Zeroable};
use foreplay_anatomy::soa::{NO_PARENT, fixed_name_str};
use foreplay_anatomy::{AnatomyAsset, AnatomyDna, generate_anatomy};

use crate::instinct_crowd_gpu::{
    INSTINCT_BODY_JOINTS, INSTINCT_OUT_DIM, InstinctCrowdGpuRunner,
};

/// Compute workgroup width for `cs_ortho6d_to_skin_palette`.
pub const PALETTE_WORKGROUP_SIZE: u32 = 64;
/// Maximum unique linked bone slots allowed per archetype in [`PaletteBoneMap`].
pub const MAX_PALETTE_SLOTS: usize = 64;
/// Maximum expanded bone count allowed in [`PaletteBoneMap::bone_to_slot`] (`Uint8x4` skin indices).
pub const MAX_PALETTE_BONES: usize = 255;
/// Unique linked bone slots in the `foreplay_anatomy` `GENNY` skeleton.
pub const GENNY_UNIQUE_SLOTS: usize = 32;
/// Total bones in the `foreplay_anatomy` `GENNY` skeleton.
pub const GENNY_BONE_COUNT: usize = 222;
/// Expected SoA output channel count for `FPINST03` pose buffers (`22 * 6`).
pub const INSTINCT_POSE_DIM_FPINST03: usize = INSTINCT_OUT_DIM;
/// Expected SoA output channel count for `FPINST04` pose+aux buffers (`132` pose + `4` aux).
pub const INSTINCT_POSE_DIM_FPINST04: usize = INSTINCT_OUT_DIM + 4;

/// Exact `48 B` row-major `3×4` affine bone matrix matching `CROWD_SKINNED_3D_WGSL::GpuBoneAffine3x4`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuBoneAffine3x4 {
    /// Row 0: `[R00, R01, R02, tx]`.
    pub row0: [f32; 4],
    /// Row 1: `[R10, R11, R12, ty]`.
    pub row1: [f32; 4],
    /// Row 2: `[R20, R21, R22, tz]`.
    pub row2: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuBoneAffine3x4>() == 48);

impl GpuBoneAffine3x4 {
    /// Identity `3×4` affine matrix.
    pub const IDENTITY: Self = Self {
        row0: [1.0, 0.0, 0.0, 0.0],
        row1: [0.0, 1.0, 0.0, 0.0],
        row2: [0.0, 0.0, 1.0, 0.0],
    };

    /// Build from column-major `3×3` rotation and translation vector.
    #[inline]
    #[must_use]
    pub const fn from_col_major(r: &[[f32; 3]; 3], t: [f32; 3]) -> Self {
        Self {
            row0: [r[0][0], r[1][0], r[2][0], t[0]],
            row1: [r[0][1], r[1][1], r[2][1], t[1]],
            row2: [r[0][2], r[1][2], r[2][2], t[2]],
        }
    }

    /// Maximum elementwise absolute difference between two affine matrices.
    #[inline]
    #[must_use]
    pub fn max_abs_diff(self, other: Self) -> f32 {
        let mut m = 0.0_f32;
        for (a, b) in [
            (self.row0, other.row0),
            (self.row1, other.row1),
            (self.row2, other.row2),
        ] {
            for k in 0..4 {
                m = m.max((a[k] - b[k]).abs());
            }
        }
        m
    }

    /// Whether all 12 floats are finite.
    #[inline]
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.row0
            .iter()
            .chain(self.row1.iter())
            .chain(self.row2.iter())
            .all(|v| v.is_finite())
    }
}

/// One unique linked output bone slot driven by 1 or 2 `instinct::JOINTS` via shortest-arc
/// quaternion slerp and a proper-rotation (`SO(3)`) rest-frame conjugator `C * W_src * C^T`.
#[derive(Clone, Copy, Debug)]
pub struct PaletteBoneSlot {
    /// Parent slot index (`-1` for root; otherwise strictly `< slot_index`).
    pub parent_slot: i32,
    /// First Instinct joint index (`-1` for Hips identity, or `0..22`).
    pub joint_a: i32,
    /// Second Instinct joint index (`-1` for Hips identity, or `0..22`).
    pub joint_b: i32,
    /// Shortest-arc blend weight in `[0.0, 1.0]` (`0.0` = `joint_a`, `1.0` = `joint_b`).
    pub blend_t: f32,
    /// Slot head position in skeleton rest space.
    pub rest_head: [f32; 3],
    /// Rest-space offset from parent slot head to this slot head (`[0; 3]` for root).
    pub rest_offset: [f32; 3],
    /// Orthonormal column-major `3×3` proper rotation (`det == +1`) rest-frame conjugator.
    pub conj_col_major: [[f32; 3]; 3],
}

/// Validated per-archetype mapping from `22` Instinct body joints to `<= 64` unique
/// linked skeleton slots, plus a compact `bone_to_slot` expansion LUT (`<= 255` bones).
#[derive(Clone, Debug)]
pub struct PaletteBoneMap {
    /// Topological parent indices for each of the `22` Instinct joints (`-1` = Hips, else `< j`).
    pub instinct_parents: [i32; INSTINCT_BODY_JOINTS],
    /// Rest-space head positions for each of the `22` Instinct joints.
    pub instinct_rest_heads: [[f32; 3]; INSTINCT_BODY_JOINTS],
    /// Rest-space offsets from parent Instinct joint head (or hips head) to joint head.
    pub instinct_rest_offsets: [[f32; 3]; INSTINCT_BODY_JOINTS],
    /// Unique linked output slots in strict topological order (`1..=MAX_PALETTE_SLOTS`).
    pub slots: Vec<PaletteBoneSlot>,
    /// Compact `bone -> unique_slot` expansion table (`len <= MAX_PALETTE_BONES`).
    pub bone_to_slot: Vec<u8>,
}

// Exact topological parent indices matching `foreplay-motion/src/instinct.rs::JOINTS`.
const INSTINCT_PARENT: [i32; INSTINCT_BODY_JOINTS] = [
    -1, 0, 1, 2, 3, 4, // Spine1, Spine2, Chest, Neck1, Neck2, Head
    2, 6, 7, 8, // LeftShoulder, LeftArm, LeftForeArm, LeftHand
    2, 10, 11, 12, // RightShoulder, RightArm, RightForeArm, RightHand
    -1, 14, 15, 16, // LeftLeg, LeftShin, LeftFoot, LeftToeBase
    -1, 18, 19, 20, // RightLeg, RightShin, RightFoot, RightToeBase
];

const INSTINCT_HEAD_BONE: [&str; INSTINCT_BODY_JOINTS] = [
    "lumbar_3",
    "thoracic_12",
    "thoracic_9",
    "cervical_7",
    "cervical_5",
    "skull",
    "clavicle.L",
    "humerus.L",
    "ulna.L",
    "carpal_proximal.L",
    "clavicle.R",
    "humerus.R",
    "ulna.R",
    "carpal_proximal.R",
    "femur.L",
    "tibia.L",
    "talus.L",
    "toe_phalanx_proximal_3.L",
    "femur.R",
    "tibia.R",
    "talus.R",
    "toe_phalanx_proximal_3.R",
];

const GENNY_SPINE_LINKS: [(&str, i32, i32, f32); 14] = [
    ("sacrum", -1, -1, 0.0),
    ("lumbar_5", -1, 0, 0.4),
    ("lumbar_4", -1, 0, 0.8),
    ("lumbar_3", 0, 1, 0.2),
    ("lumbar_2", 0, 1, 0.5),
    ("lumbar_1", 0, 1, 0.8),
    ("thoracic_12", 1, 2, 0.2),
    ("thoracic_11", 1, 2, 0.4),
    ("thoracic_10", 1, 2, 0.7),
    ("thoracic_9", 2, 2, 0.0),
    ("cervical_7", 2, 3, 0.5),
    ("cervical_5", 3, 4, 0.5),
    ("cervical_3", 4, 5, 0.5),
    ("skull", 5, 5, 0.0),
];

const GENNY_LIMB_LINKS: [(&str, i32, i32, [f32; 3]); 9] = [
    ("clavicle", 6, 10, [1.0, 0.0, 0.0]),
    ("humerus", 7, 11, [1.0, 0.0, 0.0]),
    ("ulna", 8, 12, [1.0, 0.0, 0.0]),
    ("radius", 8, 12, [1.0, 0.0, 0.0]),
    ("carpal_proximal", 9, 13, [1.0, 0.0, 0.0]),
    ("femur", 14, 18, [0.0, -1.0, 0.0]),
    ("tibia", 15, 19, [0.0, -1.0, 0.0]),
    ("talus", 16, 20, [0.0, 0.0, 1.0]),
    ("toe_phalanx_proximal_3", 17, 21, [0.0, 0.0, 1.0]),
];

impl PaletteBoneMap {
    /// Derive the default `22 -> 32` unique-slot `GENNY` map (with `222`-bone LUT) from
    /// `foreplay_anatomy::generate_anatomy(&AnatomyDna::default())`.
    pub fn genny_default() -> Result<Self, String> {
        let asset = generate_anatomy(&AnatomyDna::default())
            .map_err(|e| format!("generate_anatomy failed: {e}"))?;
        Self::from_genny_anatomy(&asset)
    }

    /// Derive the `22 -> 32` unique-slot map and `222`-bone expansion LUT from a
    /// `foreplay_anatomy` `GENNY` [`AnatomyAsset`].
    pub fn from_genny_anatomy(asset: &AnatomyAsset) -> Result<Self, String> {
        let bones = asset.bones();
        let names = asset.bone_names();
        if bones.len() != GENNY_BONE_COUNT {
            return Err(format!(
                "expected {GENNY_BONE_COUNT} GENNY bones, got {}",
                bones.len()
            ));
        }

        let mut name_to_idx: HashMap<String, usize> = HashMap::with_capacity(GENNY_BONE_COUNT);
        let mut heads = Vec::with_capacity(GENNY_BONE_COUNT);
        let mut tails = Vec::with_capacity(GENNY_BONE_COUNT);
        let mut parents = Vec::with_capacity(GENNY_BONE_COUNT);
        for (i, (b, n)) in bones.iter().zip(names).enumerate() {
            let s = fixed_name_str(n)
                .ok_or_else(|| format!("invalid bone name at index {i}"))?
                .to_string();
            let p = if b.parent == NO_PARENT {
                None
            } else {
                let pi = b.parent as usize;
                if pi >= i {
                    return Err(format!("non-topological GENNY bone {s} ({i}) -> parent {pi}"));
                }
                Some(pi)
            };
            name_to_idx.insert(s, i);
            heads.push([b.head[0], b.head[1], b.head[2]]);
            tails.push([b.tail[0], b.tail[1], b.tail[2]]);
            parents.push(p);
        }

        let root_idx = *name_to_idx
            .get("root")
            .ok_or_else(|| "missing GENNY root bone".to_string())?;
        let hips_head = heads[root_idx];

        let mut instinct_rest_heads = [[0.0_f32; 3]; INSTINCT_BODY_JOINTS];
        let mut instinct_rest_offsets = [[0.0_f32; 3]; INSTINCT_BODY_JOINTS];
        for j in 0..INSTINCT_BODY_JOINTS {
            let bi = *name_to_idx
                .get(INSTINCT_HEAD_BONE[j])
                .ok_or_else(|| format!("missing GENNY bone {}", INSTINCT_HEAD_BONE[j]))?;
            let h = heads[bi];
            instinct_rest_heads[j] = h;
            let p = INSTINCT_PARENT[j];
            let hp = if p < 0 {
                hips_head
            } else {
                instinct_rest_heads[p as usize]
            };
            instinct_rest_offsets[j] = sub3(h, hp);
        }

        struct RawSlot {
            bone_idx: usize,
            ja: i32,
            jb: i32,
            t: f32,
            conj: [[f32; 3]; 3],
        }
        let mut raw_slots = Vec::with_capacity(GENNY_UNIQUE_SLOTS);
        for &(bname, ja, jb, t) in &GENNY_SPINE_LINKS {
            let bi = *name_to_idx
                .get(bname)
                .ok_or_else(|| format!("missing GENNY spine bone {bname}"))?;
            raw_slots.push(RawSlot {
                bone_idx: bi,
                ja,
                jb,
                t,
                conj: mat3_id(),
            });
        }
        for &(suffix, is_left) in &[("L", true), ("R", false)] {
            for &(stem, jl, jr, axis_l) in &GENNY_LIMB_LINKS {
                let bname = format!("{stem}.{suffix}");
                let bi = *name_to_idx
                    .get(&bname)
                    .ok_or_else(|| format!("missing GENNY limb bone {bname}"))?;
                let dir = sub3(tails[bi], heads[bi]);
                let canonical = if is_left {
                    axis_l
                } else {
                    [-axis_l[0], axis_l[1], axis_l[2]]
                };
                raw_slots.push(RawSlot {
                    bone_idx: bi,
                    ja: if is_left { jl } else { jr },
                    jb: if is_left { jl } else { jr },
                    t: 0.0,
                    conj: rotation_arc_mat3(canonical, dir),
                });
            }
        }
        if raw_slots.len() != GENNY_UNIQUE_SLOTS {
            return Err(format!(
                "expected {GENNY_UNIQUE_SLOTS} unique GENNY slots, got {}",
                raw_slots.len()
            ));
        }
        raw_slots.sort_by_key(|s| s.bone_idx);

        let mut bone_direct_slot = [None::<u8>; GENNY_BONE_COUNT];
        for (s, rs) in raw_slots.iter().enumerate() {
            if bone_direct_slot[rs.bone_idx].is_some() {
                return Err(format!("duplicate slot assignment on bone {}", rs.bone_idx));
            }
            bone_direct_slot[rs.bone_idx] = Some(s as u8);
        }

        let mut bone_to_slot = vec![0u8; GENNY_BONE_COUNT];
        for b in 0..GENNY_BONE_COUNT {
            if let Some(s) = bone_direct_slot[b] {
                bone_to_slot[b] = s;
            } else if let Some(p) = parents[b] {
                bone_to_slot[b] = bone_to_slot[p];
            } else {
                bone_to_slot[b] = 0;
            }
        }

        let mut slots = Vec::with_capacity(GENNY_UNIQUE_SLOTS);
        for (s, rs) in raw_slots.iter().enumerate() {
            let h = heads[rs.bone_idx];
            let sp = if s == 0 {
                -1
            } else {
                let p_bone = parents[rs.bone_idx]
                    .ok_or_else(|| format!("non-root slot {s} has no parent"))?;
                bone_to_slot[p_bone] as i32
            };
            let rest_offset = if sp >= 0 {
                sub3(h, heads[raw_slots[sp as usize].bone_idx])
            } else {
                [0.0, 0.0, 0.0]
            };
            slots.push(PaletteBoneSlot {
                parent_slot: sp,
                joint_a: rs.ja,
                joint_b: rs.jb,
                blend_t: rs.t,
                rest_head: h,
                rest_offset,
                conj_col_major: rs.conj,
            });
        }

        let map = Self {
            instinct_parents: INSTINCT_PARENT,
            instinct_rest_heads,
            instinct_rest_offsets,
            slots,
            bone_to_slot,
        };
        map.validate()?;
        Ok(map)
    }

    /// Strictly validate topological parent order (guarantees zero cycles), index bounds,
    /// finiteness, and proper-rotation (`SO(3)`) conjugators.
    pub fn validate(&self) -> Result<(), String> {
        let slot_count = self.slots.len();
        if slot_count == 0 || slot_count > MAX_PALETTE_SLOTS {
            return Err(format!(
                "unique slot count {slot_count} out of range (1..={MAX_PALETTE_SLOTS})"
            ));
        }
        if self.bone_to_slot.is_empty() || self.bone_to_slot.len() > MAX_PALETTE_BONES {
            return Err(format!(
                "bone_to_slot length {} out of range (1..={MAX_PALETTE_BONES})",
                self.bone_to_slot.len()
            ));
        }

        for j in 0..INSTINCT_BODY_JOINTS {
            let p = self.instinct_parents[j];
            if p < -1 || p >= j as i32 {
                return Err(format!(
                    "instinct_parents[{j}] = {p} violates strict topological order (expected -1 or < {j})"
                ));
            }
            if !all_finite3(self.instinct_rest_heads[j])
                || !all_finite3(self.instinct_rest_offsets[j])
            {
                return Err(format!("non-finite rest vector at instinct joint {j}"));
            }
        }

        for (s, slot) in self.slots.iter().enumerate() {
            if slot.parent_slot < -1 || slot.parent_slot >= s as i32 {
                return Err(format!(
                    "slot[{s}].parent_slot = {} violates strict topological order (expected -1 or < {s})",
                    slot.parent_slot
                ));
            }
            let max_j = (INSTINCT_BODY_JOINTS - 1) as i32;
            if !(-1..=max_j).contains(&slot.joint_a) || !(-1..=max_j).contains(&slot.joint_b) {
                return Err(format!(
                    "slot[{s}] references out-of-range instinct joint ({}, {})",
                    slot.joint_a, slot.joint_b
                ));
            }
            if !slot.blend_t.is_finite() || !(0.0..=1.0).contains(&slot.blend_t) {
                return Err(format!(
                    "slot[{s}].blend_t = {} out of [0, 1]",
                    slot.blend_t
                ));
            }
            if !all_finite3(slot.rest_head) || !all_finite3(slot.rest_offset) {
                return Err(format!("non-finite rest vector at slot[{s}]"));
            }
            validate_so3(&slot.conj_col_major, s)?;
        }

        // Enforce unique slot definitions so no redundant duplicate slots occupy the compact palette.
        for i in 0..slot_count {
            let si = slot_key(&self.slots[i]);
            for j in (i + 1)..slot_count {
                if si == slot_key(&self.slots[j]) {
                    return Err(format!("duplicate PaletteBoneSlot definition at indices {i} and {j}"));
                }
            }
        }

        for (b, &slot_idx) in self.bone_to_slot.iter().enumerate() {
            if (slot_idx as usize) >= slot_count {
                return Err(format!(
                    "bone_to_slot[{b}] = {slot_idx} exceeds unique slot count {slot_count}"
                ));
            }
        }
        Ok(())
    }

    /// Pack [`Self::bone_to_slot`] into little-endian `u32` words (`4 × u8` per word) ready
    /// for direct upload as a shader LUT in `vs_skinned_3d` (`222` bones -> `56` words = `224 B`).
    #[must_use]
    pub fn pack_bone_to_slot_u32(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.bone_to_slot.len().div_ceil(4));
        for chunk in self.bone_to_slot.chunks(4) {
            let mut b = [0u8; 4];
            b[..chunk.len()].copy_from_slice(chunk);
            out.push(u32::from_le_bytes(b));
        }
        out
    }

    /// Evaluate the exact CPU reference unique-slot skinning palette for one `[f32; 132]`
    /// `ortho6d` Instinct pose using quaternion FK + shortest-arc slerp + `SO(3)` conjugation.
    #[must_use]
    pub fn eval_slot_palette_cpu(&self, pose132: &[f32; INSTINCT_OUT_DIM]) -> Vec<GpuBoneAffine3x4> {
        let mut q22 = [[0.0_f32, 0.0, 0.0, 1.0]; INSTINCT_BODY_JOINTS];
        let mut p22 = [[0.0_f32; 3]; INSTINCT_BODY_JOINTS];

        for j in 0..INSTINCT_BODY_JOINTS {
            let l_mat = ortho6d_to_mat3(&pose132[j * 6..j * 6 + 6]);
            let l_q = mat3_to_quat(&l_mat);
            let p = self.instinct_parents[j];
            if p < 0 {
                q22[j] = l_q;
                p22[j] = self.instinct_rest_heads[j];
            } else {
                let pi = p as usize;
                q22[j] = quat_norm(quat_mul(q22[pi], l_q));
                p22[j] = add3(p22[pi], quat_rotate(q22[pi], self.instinct_rest_offsets[j]));
            }
        }

        let mut q_slots = Vec::with_capacity(self.slots.len());
        let mut p_slots = Vec::with_capacity(self.slots.len());
        let mut out = Vec::with_capacity(self.slots.len());

        for slot in &self.slots {
            let qa = if slot.joint_a < 0 {
                [0.0, 0.0, 0.0, 1.0]
            } else {
                q22[slot.joint_a as usize]
            };
            let qb = if slot.joint_b < 0 {
                [0.0, 0.0, 0.0, 1.0]
            } else {
                q22[slot.joint_b as usize]
            };
            let q_src = if slot.joint_a == slot.joint_b || slot.blend_t <= 0.0 {
                qa
            } else if slot.blend_t >= 1.0 {
                qb
            } else {
                quat_slerp(qa, qb, slot.blend_t)
            };

            let q_c = mat3_to_quat(&slot.conj_col_major);
            let q_c_inv = [-q_c[0], -q_c[1], -q_c[2], q_c[3]];
            let q_r = quat_norm(quat_mul(quat_mul(q_c, q_src), q_c_inv));

            let p_s = if slot.parent_slot < 0 {
                slot.rest_head
            } else {
                let spi = slot.parent_slot as usize;
                add3(p_slots[spi], quat_rotate(q_slots[spi], slot.rest_offset))
            };
            let r_mat = quat_to_mat3(q_r);
            let trans = sub3(p_s, quat_rotate(q_r, slot.rest_head));

            q_slots.push(q_r);
            p_slots.push(p_s);
            out.push(GpuBoneAffine3x4::from_col_major(&r_mat, trans));
        }

        out
    }

    /// Expand a unique-slot palette (`slots.len()`) into the full bone palette
    /// (`bone_to_slot.len()`, e.g., `32 -> 222` `GENNY` bones).
    pub fn expand_to_bones(
        &self,
        slot_palette: &[GpuBoneAffine3x4],
    ) -> Result<Vec<GpuBoneAffine3x4>, String> {
        if slot_palette.len() < self.slots.len() {
            return Err(format!(
                "slot_palette too short: got {}, expected >= {}",
                slot_palette.len(),
                self.slots.len()
            ));
        }
        let mut out = Vec::with_capacity(self.bone_to_slot.len());
        for &s in &self.bone_to_slot {
            out.push(slot_palette[s as usize]);
        }
        Ok(out)
    }
}

/// GPU compute pass converting SoA `[132|136][agent_stride]` `ortho6d` poses into a
/// contiguous GPU-resident [`GpuBoneAffine3x4`] unique-slot palette buffer.
///
/// Supports both `FPINST03` (`132`-dim) and `FPINST04` (`136`-dim) SoA buffers, reading
/// pose channels `[0..132]` and ignoring `FPINST04` aux channels `[132..136]` with zero copies.
#[derive(Debug)]
pub struct InstinctSkinPalettePass {
    max_agents: usize,
    agent_stride: usize,
    input_out_dim: usize,
    slot_stride: usize,
    archetype_count: usize,
    bone_map: PaletteBoneMap,
    bone_to_slot_u32: Vec<u32>,
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    uniform_buffer: wgpu::Buffer,
    arch_ids_buffer: wgpu::Buffer,
    palette_buffer: wgpu::Buffer,
    _maps_buffer: wgpu::Buffer,
    _slots_buffer: wgpu::Buffer,
}

impl InstinctSkinPalettePass {
    /// Construct a palette pass directly from an [`InstinctCrowdGpuRunner`], binding its
    /// [`InstinctCrowdGpuRunner::output_buffer`] with zero copies and zero readbacks.
    ///
    /// Automatically matches `runner.output_dim()`, supporting both `FPINST03` (`132`-dim)
    /// and `FPINST04` (`136`-dim) pose buffers seamlessly.
    pub fn from_runner(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        runner: &InstinctCrowdGpuRunner,
        maps: &[PaletteBoneMap],
    ) -> Result<Self, String> {
        Self::new_with_pose_dim(
            device,
            queue,
            runner.output_buffer(),
            runner.agent_stride(),
            runner.max_agents(),
            runner.output_dim(),
            maps,
        )
    }

    /// Allocate persistent GPU descriptor and palette buffers and bind a `132`-dim (`FPINST03`)
    /// `ortho6d_soa_buffer` (`[132][agent_stride]` `f32`, `STORAGE` usage) directly for
    /// zero-readback dispatch.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ortho6d_soa_buffer: &wgpu::Buffer,
        agent_stride: usize,
        max_agents: usize,
        maps: &[PaletteBoneMap],
    ) -> Result<Self, String> {
        Self::new_with_pose_dim(
            device,
            queue,
            ortho6d_soa_buffer,
            agent_stride,
            max_agents,
            INSTINCT_POSE_DIM_FPINST03,
            maps,
        )
    }

    /// Construct a palette pass for a single custom [`PaletteBoneMap`] (for example a
    /// non-`GENNY` compact rig) and an explicit SoA `pose_out_dim` (`132` or `136`).
    pub fn new_with_bone_map(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ortho6d_soa_buffer: &wgpu::Buffer,
        agent_stride: usize,
        max_agents: usize,
        pose_out_dim: usize,
        bone_map: &PaletteBoneMap,
    ) -> Result<Self, String> {
        Self::new_with_pose_dim(
            device,
            queue,
            ortho6d_soa_buffer,
            agent_stride,
            max_agents,
            pose_out_dim,
            std::slice::from_ref(bone_map),
        )
    }

    /// Allocate persistent GPU descriptor and palette buffers and bind a `132`-dim (`FPINST03`)
    /// or `136`-dim (`FPINST04`) `ortho6d_soa_buffer` (`[pose_out_dim][agent_stride]` `f32`,
    /// `STORAGE` usage) directly for zero-readback dispatch.
    ///
    /// Reads only pose channels `[0..132]` and ignores `FPINST04` aux channels `[132..136]`
    /// with zero extra copies.
    pub fn new_with_pose_dim(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ortho6d_soa_buffer: &wgpu::Buffer,
        agent_stride: usize,
        max_agents: usize,
        pose_out_dim: usize,
        maps: &[PaletteBoneMap],
    ) -> Result<Self, String> {
        let input_out_dim = validate_pose_out_dim(pose_out_dim)?;
        if max_agents == 0 {
            return Err("max_agents must be >= 1".to_string());
        }
        if agent_stride < max_agents {
            return Err(format!(
                "agent_stride ({agent_stride}) must be >= max_agents ({max_agents})"
            ));
        }
        if maps.is_empty() {
            return Err("at least one PaletteBoneMap is required".to_string());
        }
        let max_agents_u32 = u32::try_from(max_agents)
            .map_err(|_| format!("max_agents ({max_agents}) exceeds u32::MAX"))?;
        let agent_stride_u32 = u32::try_from(agent_stride)
            .map_err(|_| format!("agent_stride ({agent_stride}) exceeds u32::MAX"))?;
        let archetype_count_u32 = u32::try_from(maps.len())
            .map_err(|_| format!("archetype count ({}) exceeds u32::MAX", maps.len()))?;
        if !ortho6d_soa_buffer.usage().contains(wgpu::BufferUsages::STORAGE) {
            return Err("ortho6d_soa_buffer must include wgpu::BufferUsages::STORAGE".to_string());
        }

        let min_input_bytes = (input_out_dim as u64)
            .checked_mul(agent_stride as u64)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| "ortho6d input size overflow".to_string())?;
        if ortho6d_soa_buffer.size() < min_input_bytes {
            return Err(format!(
                "ortho6d_soa_buffer too small for pose_out_dim={input_out_dim}: got {} B, expected >= {min_input_bytes} B",
                ortho6d_soa_buffer.size()
            ));
        }

        let mut gpu_maps = Vec::with_capacity(maps.len());
        let mut gpu_slots = Vec::new();
        let mut slot_stride = 0usize;

        for (arch_idx, map) in maps.iter().enumerate() {
            map.validate()
                .map_err(|e| format!("invalid PaletteBoneMap[{arch_idx}]: {e}"))?;
            let slot_offset = u32::try_from(gpu_slots.len())
                .map_err(|_| format!("total palette slots ({}) exceeds u32::MAX", gpu_slots.len()))?;
            slot_stride = slot_stride.max(map.slots.len());

            let mut parent22 = [-1i32; 24];
            parent22[..INSTINCT_BODY_JOINTS].copy_from_slice(&map.instinct_parents);
            let mut rest_head22 = [[0.0_f32; 4]; INSTINCT_BODY_JOINTS];
            let mut rest_off22 = [[0.0_f32; 4]; INSTINCT_BODY_JOINTS];
            for j in 0..INSTINCT_BODY_JOINTS {
                let h = map.instinct_rest_heads[j];
                let o = map.instinct_rest_offsets[j];
                rest_head22[j] = [h[0], h[1], h[2], 0.0];
                rest_off22[j] = [o[0], o[1], o[2], 0.0];
            }
            gpu_maps.push(GpuPaletteMap {
                header: [
                    map.slots.len() as u32,
                    map.bone_to_slot.len() as u32,
                    slot_offset,
                    0,
                ],
                parent22,
                rest_head22,
                rest_off22,
            });

            for slot in &map.slots {
                let q_c = mat3_to_quat(&slot.conj_col_major);
                gpu_slots.push(GpuPaletteSlot {
                    links: [
                        slot.parent_slot,
                        slot.joint_a,
                        slot.joint_b,
                        slot.blend_t.to_bits() as i32,
                    ],
                    rest_head: [slot.rest_head[0], slot.rest_head[1], slot.rest_head[2], 0.0],
                    rest_offset: [
                        slot.rest_offset[0],
                        slot.rest_offset[1],
                        slot.rest_offset[2],
                        0.0,
                    ],
                    conj_quat: q_c,
                });
            }
        }

        let palette_bytes = (max_agents as u64)
            .checked_mul(slot_stride as u64)
            .and_then(|n| n.checked_mul(std::mem::size_of::<GpuBoneAffine3x4>() as u64))
            .ok_or_else(|| "palette buffer byte size overflow".to_string())?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("instinct_skin_palette_wgsl"),
            source: wgpu::ShaderSource::Wgsl(INSTINCT_SKIN_PALETTE_WGSL.into()),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("instinct_skin_palette_bgl"),
            entries: &[
                bgl_entry(0, wgpu::BufferBindingType::Uniform),
                bgl_entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(2, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(3, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(4, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(5, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });

        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("instinct_skin_palette_pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("instinct_skin_palette_pipeline"),
            layout: Some(&pl),
            module: &shader,
            entry_point: Some("cs_ortho6d_to_skin_palette"),
            compilation_options: Default::default(),
            cache: None,
        });

        let slot_stride_u32 = u32::try_from(slot_stride)
            .map_err(|_| format!("slot_stride ({slot_stride}) exceeds u32::MAX"))?;
        let bone_map = maps[0].clone();
        let bone_to_slot_u32 = bone_map.pack_bone_to_slot_u32();

        let uniforms = PaletteUniforms {
            agent_count: max_agents_u32,
            agent_stride: agent_stride_u32,
            slot_stride: slot_stride_u32,
            archetype_count: archetype_count_u32,
        };
        let uniform_buffer = create_buf_init(
            device,
            queue,
            "instinct_palette_uniforms",
            bytemuck::bytes_of(&uniforms),
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let maps_buffer = create_buf_init(
            device,
            queue,
            "instinct_palette_maps",
            bytemuck::cast_slice(&gpu_maps),
            wgpu::BufferUsages::STORAGE,
        );
        let slots_buffer = create_buf_init(
            device,
            queue,
            "instinct_palette_slots",
            bytemuck::cast_slice(&gpu_slots),
            wgpu::BufferUsages::STORAGE,
        );
        let arch_ids_init = vec![0u32; max_agents];
        let arch_ids_buffer = create_buf_init(
            device,
            queue,
            "instinct_palette_arch_ids",
            bytemuck::cast_slice(&arch_ids_init),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let palette_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("instinct_skin_palette_out"),
            size: palette_bytes.max(48),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("instinct_skin_palette_bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: ortho6d_soa_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: maps_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: slots_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: arch_ids_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: palette_buffer.as_entire_binding(),
                },
            ],
        });

        Ok(Self {
            max_agents,
            agent_stride,
            input_out_dim,
            slot_stride,
            archetype_count: maps.len(),
            bone_map,
            bone_to_slot_u32,
            pipeline,
            bind_group,
            uniform_buffer,
            arch_ids_buffer,
            palette_buffer,
            _maps_buffer: maps_buffer,
            _slots_buffer: slots_buffer,
        })
    }

    /// GPU-resident unique-slot skinning palette buffer (`[max_agents * slot_stride]`
    /// [`GpuBoneAffine3x4`] elements, `48 B` each; `STORAGE | COPY_SRC`).
    #[inline]
    #[must_use]
    pub fn palette_buffer(&self) -> &wgpu::Buffer {
        &self.palette_buffer
    }

    /// Allocated byte size of [`Self::palette_buffer`] (`1,572,864 B` for `1,024 × 32`).
    #[inline]
    #[must_use]
    pub fn palette_buffer_bytes(&self) -> u64 {
        self.palette_buffer.size()
    }

    /// Maximum live agent slots allocated in [`Self::palette_buffer`].
    #[inline]
    #[must_use]
    pub const fn max_agents(&self) -> usize {
        self.max_agents
    }

    /// Stride in [`GpuBoneAffine3x4`] elements between consecutive agents (`32` for `GENNY`).
    #[inline]
    #[must_use]
    pub const fn slot_stride(&self) -> usize {
        self.slot_stride
    }

    /// Validated SoA output channel count of the bound pose buffer (`132` or `136`).
    #[inline]
    #[must_use]
    pub const fn input_out_dim(&self) -> usize {
        self.input_out_dim
    }

    /// Primary (`archetype 0`) validated [`PaletteBoneMap`] bound by this pass.
    #[inline]
    #[must_use]
    pub fn bone_map(&self) -> &PaletteBoneMap {
        &self.bone_map
    }

    /// Pre-packed little-endian `u32` `bone_to_slot` LUT (`4 × u8` per word) computed once
    /// at construction for direct upload to `vs_skinned_3d` (`b_bone_to_slot`).
    #[inline]
    #[must_use]
    pub fn bone_to_slot_u32(&self) -> &[u32] {
        &self.bone_to_slot_u32
    }

    /// Number of archetype maps uploaded.
    #[inline]
    #[must_use]
    pub const fn archetype_count(&self) -> usize {
        self.archetype_count
    }

    /// Upload per-agent archetype indices (clamped to `0..archetype_count` in the shader).
    /// Returns `Err` if any index exceeds `archetype_count - 1`.
    pub fn upload_agent_archetypes(
        &self,
        queue: &wgpu::Queue,
        arch_ids: &[u32],
    ) -> Result<(), String> {
        let count = arch_ids.len().min(self.max_agents);
        if count == 0 {
            return Ok(());
        }
        if let Some((i, &id)) = arch_ids
            .iter()
            .take(count)
            .enumerate()
            .find(|&(_, &id)| (id as usize) >= self.archetype_count)
        {
            return Err(format!(
                "arch_ids[{i}] = {id} out of range (0..{})",
                self.archetype_count
            ));
        }
        queue.write_buffer(
            &self.arch_ids_buffer,
            0,
            bytemuck::cast_slice(&arch_ids[..count]),
        );
        Ok(())
    }

    /// Update the active `agent_count` uniform prior to [`Self::dispatch`].
    pub fn set_agent_count(&self, queue: &wgpu::Queue, agent_count: usize) {
        let count = agent_count.min(self.max_agents);
        let uniforms = PaletteUniforms {
            agent_count: count as u32,
            agent_stride: self.agent_stride as u32,
            slot_stride: self.slot_stride as u32,
            archetype_count: self.archetype_count as u32,
        };
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));
    }

    /// Encode `cs_ortho6d_to_skin_palette` into `encoder` after updating `agent_count`.
    pub fn encode(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        agent_count: usize,
    ) {
        let count = agent_count.min(self.max_agents);
        if count == 0 {
            return;
        }
        self.set_agent_count(queue, count);
        self.dispatch(encoder, count);
    }

    /// Encode `cs_ortho6d_to_skin_palette` into `encoder` using the currently uploaded
    /// `agent_count` uniform (zero readbacks, zero copies).
    pub fn dispatch(&self, encoder: &mut wgpu::CommandEncoder, agent_count: usize) {
        let count = agent_count.min(self.max_agents);
        if count == 0 {
            return;
        }
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("instinct_skin_palette_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.dispatch_workgroups((count as u32).div_ceil(PALETTE_WORKGROUP_SIZE), 1, 1);
    }

    /// Read back the first `agent_count` agents' unique-slot palettes (for tests/diagnostics;
    /// production frames keep [`Self::palette_buffer`] strictly GPU-resident).
    pub fn read_palette(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        agent_count: usize,
    ) -> Result<Vec<GpuBoneAffine3x4>, String> {
        let count = agent_count.min(self.max_agents);
        if count == 0 {
            return Ok(Vec::new());
        }
        let total_elems = count * self.slot_stride;
        let total_bytes = (total_elems * std::mem::size_of::<GpuBoneAffine3x4>()) as u64;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("instinct_palette_readback_tmp"),
            size: total_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("instinct_palette_readback_enc"),
        });
        enc.copy_buffer_to_buffer(&self.palette_buffer, 0, &staging, 0, total_bytes);
        queue.submit(Some(enc.finish()));

        let slice = staging.slice(0..total_bytes);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .map_err(|e| format!("device.poll failed: {e:?}"))?;
        rx.recv()
            .map_err(|_| "palette readback channel closed".to_string())?
            .map_err(|e| format!("palette map_async failed: {e:?}"))?;

        let view = slice
            .get_mapped_range()
            .map_err(|e| format!("get_mapped_range failed: {e}"))?;
        let out: Vec<GpuBoneAffine3x4> = bytemuck::cast_slice(&view).to_vec();
        drop(view);
        staging.unmap();
        Ok(out)
    }
}

/// Strictly portable WGSL compute shader (`Capabilities::empty()`, zero `enable f16;`).
pub const INSTINCT_SKIN_PALETTE_WGSL: &str = r#"
struct PaletteUniforms {
    agent_count: u32,
    agent_stride: u32,
    slot_stride: u32,
    archetype_count: u32,
};

struct GpuBoneAffine3x4 {
    row0: vec4<f32>,
    row1: vec4<f32>,
    row2: vec4<f32>,
};

struct GpuPaletteMap {
    header: vec4<u32>,
    parent22: array<i32, 24>,
    rest_head22: array<vec4<f32>, 22>,
    rest_off22: array<vec4<f32>, 22>,
};

struct GpuPaletteSlot {
    links: vec4<i32>,
    rest_head: vec4<f32>,
    rest_offset: vec4<f32>,
    conj_quat: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_params: PaletteUniforms;
@group(0) @binding(1) var<storage, read> b_ortho6d_soa: array<f32>;
@group(0) @binding(2) var<storage, read> b_maps: array<GpuPaletteMap>;
@group(0) @binding(3) var<storage, read> b_slots: array<GpuPaletteSlot>;
@group(0) @binding(4) var<storage, read> b_arch_ids: array<u32>;
@group(0) @binding(5) var<storage, read_write> b_palette_out: array<GpuBoneAffine3x4>;

fn norm3_or(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let len2 = dot(v, v);
    if (len2 > 1e-12) {
        return v * inverseSqrt(len2);
    }
    return fallback;
}

fn quat_norm(q: vec4<f32>) -> vec4<f32> {
    let len2 = dot(q, q);
    if (len2 > 1e-12) {
        return q * inverseSqrt(len2);
    }
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
}

fn quat_mul(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz),
        a.w * b.w - dot(a.xyz, b.xyz),
    );
}

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn mat3_to_quat(c0: vec3<f32>, c1: vec3<f32>, c2: vec3<f32>) -> vec4<f32> {
    let m00 = c0.x;
    let m10 = c0.y;
    let m20 = c0.z;
    let m01 = c1.x;
    let m11 = c1.y;
    let m21 = c1.z;
    let m02 = c2.x;
    let m12 = c2.y;
    let m22 = c2.z;
    let trace = m00 + m11 + m22;
    var q: vec4<f32>;
    if (trace > 0.0) {
        let s = sqrt(trace + 1.0) * 2.0;
        let inv = 1.0 / s;
        q = vec4<f32>((m21 - m12) * inv, (m02 - m20) * inv, (m10 - m01) * inv, 0.25 * s);
    } else if (m00 > m11 && m00 > m22) {
        let s = sqrt(max(1.0 + m00 - m11 - m22, 1e-12)) * 2.0;
        let inv = 1.0 / s;
        q = vec4<f32>(0.25 * s, (m01 + m10) * inv, (m02 + m20) * inv, (m21 - m12) * inv);
    } else if (m11 > m22) {
        let s = sqrt(max(1.0 + m11 - m00 - m22, 1e-12)) * 2.0;
        let inv = 1.0 / s;
        q = vec4<f32>((m01 + m10) * inv, 0.25 * s, (m12 + m21) * inv, (m02 - m20) * inv);
    } else {
        let s = sqrt(max(1.0 + m22 - m00 - m11, 1e-12)) * 2.0;
        let inv = 1.0 / s;
        q = vec4<f32>((m02 + m20) * inv, (m12 + m21) * inv, 0.25 * s, (m10 - m01) * inv);
    }
    return quat_norm(q);
}

fn quat_slerp(qa: vec4<f32>, qb_in: vec4<f32>, t: f32) -> vec4<f32> {
    var qb = qb_in;
    var d = dot(qa, qb);
    if (d < 0.0) {
        qb = -qb;
        d = -d;
    }
    d = clamp(d, -1.0, 1.0);
    if (d > 0.9995) {
        return quat_norm(qa + (qb - qa) * t);
    }
    let theta = acos(d);
    let s = max(sin(theta), 1e-8);
    let wa = sin((1.0 - t) * theta) / s;
    let wb = sin(t * theta) / s;
    return quat_norm(qa * wa + qb * wb);
}

fn quat_to_affine(q: vec4<f32>, t: vec3<f32>) -> GpuBoneAffine3x4 {
    let x2 = q.x + q.x;
    let y2 = q.y + q.y;
    let z2 = q.z + q.z;
    let xx = q.x * x2;
    let xy = q.x * y2;
    let xz = q.x * z2;
    let yy = q.y * y2;
    let yz = q.y * z2;
    let zz = q.z * z2;
    let wx = q.w * x2;
    let wy = q.w * y2;
    let wz = q.w * z2;
    return GpuBoneAffine3x4(
        vec4<f32>(1.0 - (yy + zz), xy - wz, xz + wy, t.x),
        vec4<f32>(xy + wz, 1.0 - (xx + zz), yz - wx, t.y),
        vec4<f32>(xz - wy, yz + wx, 1.0 - (xx + yy), t.z),
    );
}

@compute @workgroup_size(64, 1, 1)
fn cs_ortho6d_to_skin_palette(@builtin(global_invocation_id) gid: vec3<u32>) {
    let agent = gid.x;
    if (agent >= u_params.agent_count) {
        return;
    }

    let stride = u_params.agent_stride;
    let raw_arch = b_arch_ids[agent];
    let arch = select(0u, raw_arch, raw_arch < u_params.archetype_count);
    let slot_count = b_maps[arch].header.x;
    let slot_base = b_maps[arch].header.z;

    var q22: array<vec4<f32>, 22>;
    var p22: array<vec3<f32>, 22>;

    for (var j = 0u; j < 22u; j += 1u) {
        let f = j * 6u;
        let a_raw = vec3<f32>(
            b_ortho6d_soa[(f + 0u) * stride + agent],
            b_ortho6d_soa[(f + 1u) * stride + agent],
            b_ortho6d_soa[(f + 2u) * stride + agent],
        );
        let b_raw = vec3<f32>(
            b_ortho6d_soa[(f + 3u) * stride + agent],
            b_ortho6d_soa[(f + 4u) * stride + agent],
            b_ortho6d_soa[(f + 5u) * stride + agent],
        );
        let c0 = norm3_or(a_raw, vec3<f32>(1.0, 0.0, 0.0));
        let c2 = norm3_or(cross(c0, b_raw), vec3<f32>(0.0, 0.0, 1.0));
        let c1 = cross(c2, c0);
        let l_q = mat3_to_quat(c0, c1, c2);

        let p = b_maps[arch].parent22[j];
        if (p < 0) {
            q22[j] = l_q;
            p22[j] = b_maps[arch].rest_head22[j].xyz;
        } else {
            let pi = u32(p);
            let qp = q22[pi];
            q22[j] = quat_norm(quat_mul(qp, l_q));
            p22[j] = p22[pi] + quat_rotate(qp, b_maps[arch].rest_off22[j].xyz);
        }
    }

    var q_slots: array<vec4<f32>, 64>;
    var p_slots: array<vec3<f32>, 64>;
    let out_base = agent * u_params.slot_stride;

    for (var s = 0u; s < slot_count; s += 1u) {
        let slot = b_slots[slot_base + s];
        let ja = slot.links.y;
        let jb = slot.links.z;
        let t = bitcast<f32>(slot.links.w);

        var qa = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        if (ja >= 0) {
            qa = q22[u32(ja)];
        }
        var qb = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        if (jb >= 0) {
            qb = q22[u32(jb)];
        }

        var q_src = qa;
        if (ja != jb && t > 0.0) {
            if (t >= 1.0) {
                q_src = qb;
            } else {
                q_src = quat_slerp(qa, qb, t);
            }
        }

        let qc = slot.conj_quat;
        let qc_inv = vec4<f32>(-qc.x, -qc.y, -qc.z, qc.w);
        let q_r = quat_norm(quat_mul(quat_mul(qc, q_src), qc_inv));

        let sp = slot.links.x;
        var p_s = slot.rest_head.xyz;
        if (sp >= 0) {
            let spi = u32(sp);
            p_s = p_slots[spi] + quat_rotate(q_slots[spi], slot.rest_offset.xyz);
        }

        q_slots[s] = q_r;
        p_slots[s] = p_s;

        let trans = p_s - quat_rotate(q_r, slot.rest_head.xyz);
        b_palette_out[out_base + s] = quat_to_affine(q_r, trans);
    }
}
"#;

// ---------------------------------------------------------------------------
// Internal GPU structs & helpers (zero `unsafe`, zero panics)
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PaletteUniforms {
    agent_count: u32,
    agent_stride: u32,
    slot_stride: u32,
    archetype_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuPaletteMap {
    header: [u32; 4],
    parent22: [i32; 24],
    rest_head22: [[f32; 4]; INSTINCT_BODY_JOINTS],
    rest_off22: [[f32; 4]; INSTINCT_BODY_JOINTS],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuPaletteSlot {
    links: [i32; 4],
    rest_head: [f32; 4],
    rest_offset: [f32; 4],
    conj_quat: [f32; 4],
}

fn bgl_entry(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn create_buf_init(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    data: &[u8],
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    let size = (data.len() as u64).div_ceil(4).max(4) * 4;
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16),
        usage: usage | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    if !data.is_empty() {
        queue.write_buffer(&buf, 0, data);
    }
    buf
}

fn validate_pose_out_dim(pose_out_dim: usize) -> Result<usize, String> {
    match pose_out_dim {
        INSTINCT_POSE_DIM_FPINST03 | INSTINCT_POSE_DIM_FPINST04 => Ok(pose_out_dim),
        other => Err(format!(
            "unsupported pose_out_dim {other} (expected {INSTINCT_POSE_DIM_FPINST03} for FPINST03 or {INSTINCT_POSE_DIM_FPINST04} for FPINST04)"
        )),
    }
}

#[inline]
fn f32_canon_bits(v: f32) -> u32 {
    if v == 0.0 {
        0.0_f32.to_bits()
    } else {
        v.to_bits()
    }
}

#[inline]
fn vec3_canon_bits(v: [f32; 3]) -> [u32; 3] {
    [f32_canon_bits(v[0]), f32_canon_bits(v[1]), f32_canon_bits(v[2])]
}

fn slot_key(slot: &PaletteBoneSlot) -> (i32, i32, i32, u32, [u32; 3], [u32; 3], [[u32; 3]; 3]) {
    (
        slot.parent_slot,
        slot.joint_a,
        slot.joint_b,
        f32_canon_bits(slot.blend_t),
        vec3_canon_bits(slot.rest_head),
        vec3_canon_bits(slot.rest_offset),
        [
            vec3_canon_bits(slot.conj_col_major[0]),
            vec3_canon_bits(slot.conj_col_major[1]),
            vec3_canon_bits(slot.conj_col_major[2]),
        ],
    )
}

#[inline]
fn all_finite3(v: [f32; 3]) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}

#[inline]
fn mat3_id() -> [[f32; 3]; 3] {
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn norm3_or(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let len2 = dot3(v, v);
    if len2 > 1e-12 && len2.is_finite() {
        let inv = 1.0 / len2.sqrt();
        [v[0] * inv, v[1] * inv, v[2] * inv]
    } else {
        fallback
    }
}

fn validate_so3(m: &[[f32; 3]; 3], slot_idx: usize) -> Result<(), String> {
    for (c, col) in m.iter().enumerate() {
        if !all_finite3(*col) {
            return Err(format!("non-finite conjugator column {c} at slot[{slot_idx}]"));
        }
        let len = dot3(*col, *col).sqrt();
        if (len - 1.0).abs() > 1e-3 {
            return Err(format!(
                "slot[{slot_idx}] conjugator column {c} not unit length ({len})"
            ));
        }
    }
    if dot3(m[0], m[1]).abs() > 1e-3
        || dot3(m[0], m[2]).abs() > 1e-3
        || dot3(m[1], m[2]).abs() > 1e-3
    {
        return Err(format!("slot[{slot_idx}] conjugator columns not orthogonal"));
    }
    let det = dot3(m[0], cross3(m[1], m[2]));
    if (det - 1.0).abs() > 1e-3 {
        return Err(format!(
            "slot[{slot_idx}] conjugator determinant must be +1 (got {det})"
        ));
    }
    Ok(())
}

fn ortho6d_to_mat3(v: &[f32]) -> [[f32; 3]; 3] {
    let c0 = norm3_or([v[0], v[1], v[2]], [1.0, 0.0, 0.0]);
    let c2 = norm3_or(cross3(c0, [v[3], v[4], v[5]]), [0.0, 0.0, 1.0]);
    let c1 = cross3(c2, c0);
    [c0, c1, c2]
}

fn mat3_to_quat(m: &[[f32; 3]; 3]) -> [f32; 4] {
    let (m00, m10, m20) = (m[0][0], m[0][1], m[0][2]);
    let (m01, m11, m21) = (m[1][0], m[1][1], m[1][2]);
    let (m02, m12, m22) = (m[2][0], m[2][1], m[2][2]);
    let trace = m00 + m11 + m22;
    let q = if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        let inv = 1.0 / s;
        [(m21 - m12) * inv, (m02 - m20) * inv, (m10 - m01) * inv, 0.25 * s]
    } else if m00 > m11 && m00 > m22 {
        let s = (1.0 + m00 - m11 - m22).max(1e-12).sqrt() * 2.0;
        let inv = 1.0 / s;
        [0.25 * s, (m01 + m10) * inv, (m02 + m20) * inv, (m21 - m12) * inv]
    } else if m11 > m22 {
        let s = (1.0 + m11 - m00 - m22).max(1e-12).sqrt() * 2.0;
        let inv = 1.0 / s;
        [(m01 + m10) * inv, 0.25 * s, (m12 + m21) * inv, (m02 - m20) * inv]
    } else {
        let s = (1.0 + m22 - m00 - m11).max(1e-12).sqrt() * 2.0;
        let inv = 1.0 / s;
        [(m02 + m20) * inv, (m12 + m21) * inv, 0.25 * s, (m10 - m01) * inv]
    };
    quat_norm(q)
}

#[inline]
fn quat_norm(q: [f32; 4]) -> [f32; 4] {
    let len2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if len2 > 1e-12 && len2.is_finite() {
        let inv = 1.0 / len2.sqrt();
        [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

#[inline]
fn quat_mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    let c = cross3([a[0], a[1], a[2]], [b[0], b[1], b[2]]);
    let d = dot3([a[0], a[1], a[2]], [b[0], b[1], b[2]]);
    [
        a[3] * b[0] + b[3] * a[0] + c[0],
        a[3] * b[1] + b[3] * a[1] + c[1],
        a[3] * b[2] + b[3] * a[2] + c[2],
        a[3] * b[3] - d,
    ]
}

#[inline]
fn quat_rotate(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    let qv = [q[0], q[1], q[2]];
    let c1 = cross3(qv, v);
    let t = [2.0 * c1[0], 2.0 * c1[1], 2.0 * c1[2]];
    let c2 = cross3(qv, t);
    [
        v[0] + q[3] * t[0] + c2[0],
        v[1] + q[3] * t[1] + c2[1],
        v[2] + q[3] * t[2] + c2[2],
    ]
}

fn quat_slerp(qa: [f32; 4], mut qb: [f32; 4], t: f32) -> [f32; 4] {
    let mut d = qa[0] * qb[0] + qa[1] * qb[1] + qa[2] * qb[2] + qa[3] * qb[3];
    if d < 0.0 {
        qb = [-qb[0], -qb[1], -qb[2], -qb[3]];
        d = -d;
    }
    d = d.clamp(-1.0, 1.0);
    if d > 0.9995 {
        return quat_norm([
            qa[0] + (qb[0] - qa[0]) * t,
            qa[1] + (qb[1] - qa[1]) * t,
            qa[2] + (qb[2] - qa[2]) * t,
            qa[3] + (qb[3] - qa[3]) * t,
        ]);
    }
    let theta = d.acos();
    let s = theta.sin().max(1e-8);
    let wa = ((1.0 - t) * theta).sin() / s;
    let wb = (t * theta).sin() / s;
    quat_norm([
        qa[0] * wa + qb[0] * wb,
        qa[1] * wa + qb[1] * wb,
        qa[2] * wa + qb[2] * wb,
        qa[3] * wa + qb[3] * wb,
    ])
}

fn quat_to_mat3(q: [f32; 4]) -> [[f32; 3]; 3] {
    let (x, y, z, w) = (q[0], q[1], q[2], q[3]);
    let (x2, y2, z2) = (x + x, y + y, z + z);
    let (xx, xy, xz) = (x * x2, x * y2, x * z2);
    let (yy, yz, zz) = (y * y2, y * z2, z * z2);
    let (wx, wy, wz) = (w * x2, w * y2, w * z2);
    [
        [1.0 - (yy + zz), xy + wz, xz - wy],
        [xy - wz, 1.0 - (xx + zz), yz + wx],
        [xz + wy, yz - wx, 1.0 - (xx + yy)],
    ]
}

fn rotation_arc_mat3(from_raw: [f32; 3], to_raw: [f32; 3]) -> [[f32; 3]; 3] {
    let f = norm3_or(from_raw, [1.0, 0.0, 0.0]);
    let t = norm3_or(to_raw, [1.0, 0.0, 0.0]);
    let d = dot3(f, t).clamp(-1.0, 1.0);
    if d > 1.0 - 1e-6 {
        return mat3_id();
    }
    if d < -1.0 + 1e-6 {
        let ortho = if f[0].abs() < 0.9 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let axis = norm3_or(cross3(f, ortho), [0.0, 0.0, 1.0]);
        return quat_to_mat3([axis[0], axis[1], axis[2], 0.0]);
    }
    let v = cross3(f, t);
    let q = quat_norm([v[0], v[1], v[2], 1.0 + d]);
    quat_to_mat3(q)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::instinct_crowd_gpu::{
        FPINST03_MAGIC, FPINST03_VERSION, INSTINCT_IN_DIM, InstinctGpuNetwork, WeightFormat,
    };

    fn identity_pose132() -> [f32; INSTINCT_OUT_DIM] {
        let mut v = [0.0_f32; INSTINCT_OUT_DIM];
        for j in 0..INSTINCT_BODY_JOINTS {
            v[j * 6] = 1.0;
            v[j * 6 + 4] = 1.0;
        }
        v
    }

    fn build_test_fpinst03() -> Vec<u8> {
        let dims = [INSTINCT_IN_DIM, 64, 64, INSTINCT_OUT_DIM];
        let mut bytes = FPINST03_MAGIC.to_vec();
        for n in [FPINST03_VERSION, 0, dims.len() as u32]
            .into_iter()
            .chain(dims.map(|d| d as u32))
            .chain([0])
        {
            bytes.extend(n.to_le_bytes());
        }
        let mean = (0..INSTINCT_IN_DIM).map(|i| (i as f32 - 8.0) / 16.0);
        let scale = std::iter::repeat_n(0.5_f32, INSTINCT_IN_DIM);
        bytes.extend(mean.chain(scale).flat_map(f32::to_le_bytes));
        for (l, pair) in dims.windows(2).enumerate() {
            let (li, lo) = (pair[0], pair[1]);
            for row in 0..lo {
                for col in 0..li {
                    let v: f32 = if col == (row * 5 + l * 3 + 1) % li {
                        0.35
                    } else if col == (row * 11 + 7) % li {
                        -0.25
                    } else {
                        0.0
                    };
                    bytes.extend(v.to_le_bytes());
                }
            }
            for row in 0..lo {
                let b = if l == 2 {
                    // Bias near identity ortho6d so poses stay well-conditioned and articulated.
                    let c = row % 6;
                    let base = if c == 0 || c == 4 { 1.0 } else { 0.0 };
                    base + ((row as f32 * 0.17).sin() * 0.35)
                } else {
                    (row as f32 - 32.0) / 96.0
                };
                bytes.extend(b.to_le_bytes());
            }
        }
        bytes
    }

    #[test]
    fn instinct_genny_palette_map_validates_and_tpose_is_identity() {
        let map = PaletteBoneMap::genny_default().expect("GENNY default map");
        assert_eq!(map.slots.len(), GENNY_UNIQUE_SLOTS);
        assert_eq!(map.bone_to_slot.len(), GENNY_BONE_COUNT);

        // Verify strict topological parent order (no cycles possible).
        for (s, slot) in map.slots.iter().enumerate() {
            assert!(slot.parent_slot < s as i32);
        }

        let packed_lut = map.pack_bone_to_slot_u32();
        assert_eq!(packed_lut.len(), 56);
        for (b, &slot) in map.bone_to_slot.iter().enumerate() {
            let unpacked = ((packed_lut[b / 4] >> ((b % 4) * 8)) & 0xFF) as u8;
            assert_eq!(unpacked, slot);
        }

        let slots_id = map.eval_slot_palette_cpu(&identity_pose132());
        assert_eq!(slots_id.len(), GENNY_UNIQUE_SLOTS);
        let mut max_err = 0.0_f32;
        for m in &slots_id {
            assert!(m.is_finite());
            max_err = max_err.max(m.max_abs_diff(GpuBoneAffine3x4::IDENTITY));
        }
        assert!(max_err < 1e-5, "T-pose err {max_err}");

        let expanded = map.expand_to_bones(&slots_id).expect("expand 32 -> 222");
        assert_eq!(expanded.len(), GENNY_BONE_COUNT);
        for (b, aff) in expanded.iter().enumerate() {
            assert_eq!(*aff, slots_id[map.bone_to_slot[b] as usize]);
        }
    }

    #[test]
    fn instinct_palette_map_rejects_cycles_oob_and_bad_conjugator() {
        let base = PaletteBoneMap::genny_default().expect("GENNY default map");

        // Self-cycle / forward parent.
        let mut bad_parent = base.clone();
        bad_parent.slots[2].parent_slot = 2;
        assert!(bad_parent.validate().is_err());

        let mut forward_parent = base.clone();
        forward_parent.slots[1].parent_slot = 3;
        assert!(forward_parent.validate().is_err());

        // Instinct joint cycle.
        let mut bad_j_parent = base.clone();
        bad_j_parent.instinct_parents[0] = 1;
        assert!(bad_j_parent.validate().is_err());

        // Improper rotation (reflection, det = -1).
        let mut bad_conj = base.clone();
        bad_conj.slots[0].conj_col_major[0][0] = -1.0;
        assert!(bad_conj.validate().is_err());

        // Too many unique slots (> 64).
        let mut too_many = base.clone();
        let template = too_many.slots[0];
        while too_many.slots.len() <= MAX_PALETTE_SLOTS {
            too_many.slots.push(PaletteBoneSlot {
                parent_slot: 0,
                ..template
            });
        }
        assert!(too_many.validate().is_err());

        // bone_to_slot out of range.
        let mut bad_lut = base.clone();
        bad_lut.bone_to_slot[5] = GENNY_UNIQUE_SLOTS as u8;
        assert!(bad_lut.validate().is_err());

        // Empty slots and empty bone_to_slot.
        let mut empty_slots = base.clone();
        empty_slots.slots.clear();
        assert!(empty_slots.validate().is_err());

        let mut empty_lut = base.clone();
        empty_lut.bone_to_slot.clear();
        assert!(empty_lut.validate().is_err());

        // bone_to_slot longer than MAX_PALETTE_BONES (255).
        let mut long_lut = base.clone();
        long_lut.bone_to_slot = vec![0u8; MAX_PALETTE_BONES + 1];
        assert!(long_lut.validate().is_err());

        // Out-of-range joint index.
        let mut bad_ja = base.clone();
        bad_ja.slots[0].joint_a = -2;
        assert!(bad_ja.validate().is_err());

        let mut bad_jb = base.clone();
        bad_jb.slots[0].joint_b = INSTINCT_BODY_JOINTS as i32;
        assert!(bad_jb.validate().is_err());

        // Out-of-range / NaN blend_t.
        for bad_t in [-0.01_f32, 1.01_f32, f32::NAN] {
            let mut m = base.clone();
            m.slots[1].blend_t = bad_t;
            assert!(m.validate().is_err(), "blend_t={bad_t} must fail validation");
        }

        // Exact duplicate slot (including -0.0 vs +0.0 normalization).
        let mut dup_slot = base.clone();
        let mut cloned = dup_slot.slots[0];
        cloned.blend_t = -0.0;
        cloned.rest_offset = [-0.0, 0.0, -0.0];
        dup_slot.slots.push(cloned);
        assert!(dup_slot.validate().is_err());
    }

    #[test]
    fn instinct_palette_vram_budget_matches_32_slot_spec() {
        assert_eq!(1_024 * GENNY_UNIQUE_SLOTS * size_of::<GpuBoneAffine3x4>(), 1_572_864);
        assert_eq!(10_000 * GENNY_UNIQUE_SLOTS * size_of::<GpuBoneAffine3x4>(), 15_360_000);
    }

    #[test]
    fn instinct_gpu_skin_palette_matches_cpu_reference() {
        let instance = wgpu::Instance::default();
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
            eprintln!("No GPU adapter available for skin palette parity");
            return;
        };
        let backend = adapter.get_info().backend;
        let (device, queue) = pollster::block_on(adapter.request_device(&Default::default()))
            .expect("skin palette parity device");

        let net =
            InstinctGpuNetwork::from_fpinst03_bytes(&build_test_fpinst03(), WeightFormat::Fp16Packed)
                .expect("test FPINST03");
        let agent_count = 65usize; // partial second workgroup (64 + 1)
        let mut runner =
            InstinctCrowdGpuRunner::new(&device, &queue, &net, agent_count).expect("crowd runner");
        let map = PaletteBoneMap::genny_default().expect("GENNY map");
        let pass = InstinctSkinPalettePass::from_runner(&device, &queue, &runner, &[map.clone()])
            .expect("palette pass");

        let inputs: Vec<[f32; INSTINCT_IN_DIM]> = (0..agent_count)
            .map(|a| std::array::from_fn(|i| ((a * 13 + i * 19) % 97) as f32 / 48.0 - 1.0))
            .collect();

        // Exercise zero-alloc upload_inputs_reuse + single-encoder zero-readback GPU chaining.
        runner.upload_inputs_reuse(&queue, &inputs);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("g7_zero_readback_chain"),
        });
        runner.dispatch(&mut encoder, agent_count);
        pass.encode(&queue, &mut encoder, agent_count);
        queue.submit(Some(encoder.finish()));

        let gpu_slots = pass
            .read_palette(&device, &queue, agent_count)
            .expect("read GPU palette");
        assert_eq!(gpu_slots.len(), agent_count * GENNY_UNIQUE_SLOTS);

        let mut max_abs_err = 0.0_f32;
        let mut max_from_identity = 0.0_f32;
        let mut non_finite = 0usize;
        for (a, inp) in inputs.iter().enumerate() {
            let cpu_pose = net.eval_cpu_reference_f32(inp);
            let cpu_slots = map.eval_slot_palette_cpu(&cpu_pose);
            let gpu_slice = &gpu_slots[a * GENNY_UNIQUE_SLOTS..(a + 1) * GENNY_UNIQUE_SLOTS];
            for (c, g) in cpu_slots.iter().zip(gpu_slice.iter()) {
                if !g.is_finite() {
                    non_finite += 1;
                }
                max_abs_err = max_abs_err.max(c.max_abs_diff(*g));
                max_from_identity = max_from_identity.max(g.max_abs_diff(GpuBoneAffine3x4::IDENTITY));
            }
            // Verify 32 -> 222 expansion matches identically on GPU output.
            let expanded = map.expand_to_bones(gpu_slice).expect("expand GPU 32 -> 222");
            assert_eq!(expanded.len(), GENNY_BONE_COUNT);
            for (b, aff) in expanded.iter().enumerate() {
                assert_eq!(*aff, gpu_slice[map.bone_to_slot[b] as usize]);
            }
        }
        eprintln!(
            "instinct_skin_palette parity backend={backend:?} agents={agent_count} max_abs_err={max_abs_err:.3e} max_from_id={max_from_identity:.3} non_finite={non_finite} palette_bytes={}",
            pass.palette_buffer_bytes()
        );
        assert!(
            max_from_identity > 0.05,
            "test poses did not articulate away from identity (max_from_id={max_from_identity})"
        );
        assert_eq!(non_finite, 0, "GPU palette contained non-finite entries");
        assert!(
            max_abs_err <= 1e-3,
            "GPU/CPU skin palette max_abs_err={max_abs_err} exceeded 1e-3"
        );

        // Second frame via upload_inputs_reuse with smaller batch (verify zero stale uniform/tail).
        let inputs2: Vec<[f32; INSTINCT_IN_DIM]> = (0..17)
            .map(|a| std::array::from_fn(|i| -(((a * 7 + i * 23) % 89) as f32) / 44.0 + 0.5))
            .collect();
        runner.upload_inputs_reuse(&queue, &inputs2);
        let mut encoder2 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("g7_zero_readback_chain_frame2"),
        });
        runner.dispatch(&mut encoder2, inputs2.len());
        pass.encode(&queue, &mut encoder2, inputs2.len());
        queue.submit(Some(encoder2.finish()));
        let gpu_slots2 = pass
            .read_palette(&device, &queue, inputs2.len())
            .expect("read GPU palette frame 2");
        let mut max_err2 = 0.0_f32;
        for (a, inp) in inputs2.iter().enumerate() {
            let cpu_slots = map.eval_slot_palette_cpu(&net.eval_cpu_reference_f32(inp));
            let gpu_slice = &gpu_slots2[a * GENNY_UNIQUE_SLOTS..(a + 1) * GENNY_UNIQUE_SLOTS];
            for (c, g) in cpu_slots.iter().zip(gpu_slice.iter()) {
                assert!(g.is_finite());
                max_err2 = max_err2.max(c.max_abs_diff(*g));
            }
        }
        assert!(max_err2 <= 1e-3, "frame 2 max_abs_err={max_err2} exceeded 1e-3");
        // Verify buffer matches exact 1.57 MB (1024 x 32 x 48 B) budget formula.
        assert_eq!(pass.palette_buffer_bytes(), (agent_count * GENNY_UNIQUE_SLOTS * 48) as u64);
    }

    #[test]
    fn non_canonical_limb_conjugator_twists_around_target_bone_dir() {
        // Canonical axis +Y, target limb direction tilted ~60 deg toward +X.
        let canonical = [0.0_f32, 1.0, 0.0];
        let dir = norm3_or([0.866, 0.5, 0.0], canonical);
        let c = rotation_arc_mat3(canonical, dir);
        let q_c = mat3_to_quat(&c);
        let q_c_inv = [-q_c[0], -q_c[1], -q_c[2], q_c[3]];
        // Pure 90-degree twist around canonical +Y axis.
        let s = std::f32::consts::FRAC_1_SQRT_2;
        let q_src = [0.0_f32, s, 0.0, s];
        let q_r = quat_norm(quat_mul(quat_mul(q_c, q_src), q_c_inv));
        let moved = quat_rotate(q_r, dir);
        let err = dot3(moved, dir).clamp(-1.0, 1.0).acos().to_degrees();
        assert!(
            err < 1e-2,
            "conjugator must map canonical twist onto target bone dir (err={err:.4}°)"
        );
    }

    fn build_custom_compact_map() -> PaletteBoneMap {
        let mut instinct_rest_heads = [[0.0_f32; 3]; INSTINCT_BODY_JOINTS];
        for j in 0..INSTINCT_BODY_JOINTS {
            instinct_rest_heads[j] = [
                (j as f32) * 0.05,
                0.8 + (j as f32) * 0.07,
                ((j % 3) as f32) * 0.03,
            ];
        }
        let mut instinct_rest_offsets = [[0.0_f32; 3]; INSTINCT_BODY_JOINTS];
        for j in 0..INSTINCT_BODY_JOINTS {
            let p = INSTINCT_PARENT[j];
            let hp = if p < 0 {
                [0.0, 0.85, 0.0]
            } else {
                instinct_rest_heads[p as usize]
            };
            instinct_rest_offsets[j] = sub3(instinct_rest_heads[j], hp);
        }

        let conj_limb = rotation_arc_mat3([0.0, 1.0, 0.0], [0.7, 0.5, -0.5]);
        let conj_arm = rotation_arc_mat3([1.0, 0.0, 0.0], [0.3, -0.8, 0.5]);

        let h0 = [0.0, 0.85, 0.0];
        let h1 = [0.0, 1.10, 0.02];
        let h2 = [0.0, 1.45, 0.0];
        let h3 = [0.22, 1.38, -0.04];
        let h4 = [-0.14, 0.42, 0.05];

        let slots = vec![
            PaletteBoneSlot {
                parent_slot: -1,
                joint_a: -1,
                joint_b: -1,
                blend_t: 0.0,
                rest_head: h0,
                rest_offset: [0.0, 0.0, 0.0],
                conj_col_major: mat3_id(),
            },
            PaletteBoneSlot {
                parent_slot: 0,
                joint_a: 0,
                joint_b: 2,
                blend_t: 0.5,
                rest_head: h1,
                rest_offset: sub3(h1, h0),
                conj_col_major: mat3_id(),
            },
            PaletteBoneSlot {
                parent_slot: 1,
                joint_a: 4,
                joint_b: 5,
                blend_t: 0.35,
                rest_head: h2,
                rest_offset: sub3(h2, h1),
                conj_col_major: mat3_id(),
            },
            PaletteBoneSlot {
                parent_slot: 1,
                joint_a: 7,
                joint_b: 8,
                blend_t: 0.5,
                rest_head: h3,
                rest_offset: sub3(h3, h1),
                conj_col_major: conj_arm,
            },
            PaletteBoneSlot {
                parent_slot: 0,
                joint_a: 14,
                joint_b: 15,
                blend_t: 0.6,
                rest_head: h4,
                rest_offset: sub3(h4, h0),
                conj_col_major: conj_limb,
            },
        ];

        // 9 bones referencing the 5 unique slots with repeated ancestor followers.
        let bone_to_slot = vec![0, 0, 1, 2, 2, 3, 3, 4, 4];
        let map = PaletteBoneMap {
            instinct_parents: INSTINCT_PARENT,
            instinct_rest_heads,
            instinct_rest_offsets,
            slots,
            bone_to_slot,
        };
        map.validate().expect("custom compact map must validate");
        map
    }

    fn upload_soa_poses(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        poses: &[[f32; INSTINCT_OUT_DIM]],
        agent_stride: usize,
        pose_out_dim: usize,
        aux_fill: [f32; 4],
    ) -> wgpu::Buffer {
        let mut soa = vec![0.0_f32; pose_out_dim * agent_stride];
        for (a, pose) in poses.iter().enumerate() {
            for (feat, &val) in pose.iter().enumerate() {
                soa[feat * agent_stride + a] = val;
            }
        }
        if pose_out_dim == INSTINCT_POSE_DIM_FPINST04 {
            for aux in 0..4 {
                let ch = INSTINCT_OUT_DIM + aux;
                for a in 0..agent_stride {
                    soa[ch * agent_stride + a] = aux_fill[aux];
                }
            }
        }
        create_buf_init(
            device,
            queue,
            "test_ortho6d_soa_pose_buf",
            bytemuck::cast_slice(&soa),
            wgpu::BufferUsages::STORAGE,
        )
    }

    #[test]
    fn instinct_skin_palette_validates_pose_dim_buffer_and_bounds_on_metal() {
        let instance = wgpu::Instance::default();
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
            eprintln!("No GPU adapter available for skin palette validation test");
            return;
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&Default::default()))
            .expect("skin palette validation device");
        let error_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);

        let genny = PaletteBoneMap::genny_default().expect("GENNY map");
        let agent_stride = 16usize;
        let max_agents = 12usize;
        let bytes_132 = (INSTINCT_POSE_DIM_FPINST03 * agent_stride * 4) as u64;
        let bytes_136 = (INSTINCT_POSE_DIM_FPINST04 * agent_stride * 4) as u64;

        let buf_132 = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("val_buf_132"),
            size: bytes_132,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let buf_132_short = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("val_buf_132_short"),
            size: bytes_132 - 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let buf_136_short = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("val_buf_136_short"),
            size: bytes_136 - 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let buf_uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("val_buf_uniform"),
            size: bytes_136,
            usage: wgpu::BufferUsages::UNIFORM,
            mapped_at_creation: false,
        });

        // Wrong pose_out_dim values rejected without panicking.
        for bad_dim in [0usize, 128, 131, 133, 135, 137, 144, 256] {
            let err = InstinctSkinPalettePass::new_with_pose_dim(
                &device,
                &queue,
                &buf_uniform,
                agent_stride,
                max_agents,
                bad_dim,
                std::slice::from_ref(&genny),
            )
            .expect_err("bad pose_out_dim must error");
            assert!(err.contains("unsupported pose_out_dim"), "unexpected err: {err}");
        }

        // max_agents == 0, agent_stride < max_agents, empty maps slice.
        assert!(InstinctSkinPalettePass::new(&device, &queue, &buf_132, agent_stride, 0, &[genny.clone()]).is_err());
        assert!(InstinctSkinPalettePass::new(&device, &queue, &buf_132, 8, 12, &[genny.clone()]).is_err());
        assert!(InstinctSkinPalettePass::new(&device, &queue, &buf_132, agent_stride, max_agents, &[]).is_err());

        // Short buffers for 132 and 136 rejected without panicking.
        assert!(
            InstinctSkinPalettePass::new(
                &device,
                &queue,
                &buf_132_short,
                agent_stride,
                max_agents,
                std::slice::from_ref(&genny),
            )
            .is_err()
        );
        assert!(
            InstinctSkinPalettePass::new_with_pose_dim(
                &device,
                &queue,
                &buf_132,
                agent_stride,
                max_agents,
                INSTINCT_POSE_DIM_FPINST04,
                std::slice::from_ref(&genny),
            )
            .is_err()
        );
        assert!(
            InstinctSkinPalettePass::new_with_pose_dim(
                &device,
                &queue,
                &buf_136_short,
                agent_stride,
                max_agents,
                INSTINCT_POSE_DIM_FPINST04,
                std::slice::from_ref(&genny),
            )
            .is_err()
        );

        // Non-STORAGE buffer rejected cleanly before bind group creation.
        assert!(
            InstinctSkinPalettePass::new_with_bone_map(
                &device,
                &queue,
                &buf_uniform,
                agent_stride,
                max_agents,
                INSTINCT_POSE_DIM_FPINST04,
                &genny,
            )
            .is_err()
        );

        // Invalid bone maps rejected via new_with_bone_map.
        let mut empty_map = genny.clone();
        empty_map.slots.clear();
        assert!(
            InstinctSkinPalettePass::new_with_bone_map(
                &device,
                &queue,
                &buf_132,
                agent_stride,
                max_agents,
                INSTINCT_POSE_DIM_FPINST03,
                &empty_map,
            )
            .is_err()
        );
        let mut dup_map = genny.clone();
        let dup = dup_map.slots[0];
        dup_map.slots.push(dup);
        assert!(
            InstinctSkinPalettePass::new_with_bone_map(
                &device,
                &queue,
                &buf_132,
                agent_stride,
                max_agents,
                INSTINCT_POSE_DIM_FPINST03,
                &dup_map,
            )
            .is_err()
        );
        let mut oob_map = genny;
        oob_map.bone_to_slot[0] = GENNY_UNIQUE_SLOTS as u8;
        assert!(
            InstinctSkinPalettePass::new_with_bone_map(
                &device,
                &queue,
                &buf_132,
                agent_stride,
                max_agents,
                INSTINCT_POSE_DIM_FPINST03,
                &oob_map,
            )
            .is_err()
        );

        assert!(
            pollster::block_on(error_scope.pop()).is_none(),
            "expected zero wgpu validation errors"
        );
    }

    #[test]
    fn instinct_skin_palette_fp04_136_parity_and_custom_bone_map_on_metal() {
        let instance = wgpu::Instance::default();
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
            eprintln!("No GPU adapter available for FPINST04 / custom bone map parity");
            return;
        };
        let backend = adapter.get_info().backend;
        let (device, queue) = pollster::block_on(adapter.request_device(&Default::default()))
            .expect("FPINST04 parity device");
        let error_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);

        let net =
            InstinctGpuNetwork::from_fpinst03_bytes(&build_test_fpinst03(), WeightFormat::Fp16Packed)
                .expect("test FPINST03");
        let agent_count = 65usize; // partial second workgroup (64 + 1)
        let agent_stride = 80usize; // non-trivial stride padding > agent_count
        let poses: Vec<[f32; INSTINCT_OUT_DIM]> = (0..agent_count)
            .map(|a| {
                let inp: [f32; INSTINCT_IN_DIM] =
                    std::array::from_fn(|i| ((a * 17 + i * 29) % 97) as f32 / 48.0 - 1.0);
                net.eval_cpu_reference_f32(&inp)
            })
            .collect();

        let buf_132 = upload_soa_poses(
            &device,
            &queue,
            &poses,
            agent_stride,
            INSTINCT_POSE_DIM_FPINST03,
            [0.0; 4],
        );
        // Fill FPINST04 aux channels [132..136] with poison non-finite/extreme values to prove
        // the shader strictly ignores them with zero extra copies.
        let buf_136 = upload_soa_poses(
            &device,
            &queue,
            &poses,
            agent_stride,
            INSTINCT_POSE_DIM_FPINST04,
            [f32::NAN, f32::INFINITY, -1.0e9, 1.0e9],
        );

        let genny = PaletteBoneMap::genny_default().expect("GENNY map");
        let pass_132 = InstinctSkinPalettePass::new(
            &device,
            &queue,
            &buf_132,
            agent_stride,
            agent_count,
            std::slice::from_ref(&genny),
        )
        .expect("132-dim pass");
        let pass_136 = InstinctSkinPalettePass::new_with_pose_dim(
            &device,
            &queue,
            &buf_136,
            agent_stride,
            agent_count,
            INSTINCT_POSE_DIM_FPINST04,
            std::slice::from_ref(&genny),
        )
        .expect("136-dim pass");

        assert_eq!(pass_132.input_out_dim(), INSTINCT_POSE_DIM_FPINST03);
        assert_eq!(pass_136.input_out_dim(), INSTINCT_POSE_DIM_FPINST04);
        assert_eq!(pass_136.bone_map().slots.len(), GENNY_UNIQUE_SLOTS);
        assert_eq!(pass_136.bone_map().bone_to_slot, genny.bone_to_slot);
        assert_eq!(pass_136.bone_to_slot_u32(), genny.pack_bone_to_slot_u32().as_slice());

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("fp03_vs_fp04_skin_palette"),
        });
        pass_132.encode(&queue, &mut enc, agent_count);
        pass_136.encode(&queue, &mut enc, agent_count);
        queue.submit(Some(enc.finish()));

        let out_132 = pass_132
            .read_palette(&device, &queue, agent_count)
            .expect("read 132 palette");
        let out_136 = pass_136
            .read_palette(&device, &queue, agent_count)
            .expect("read 136 palette");
        assert_eq!(out_132.len(), out_136.len());

        let mut max_132_136_diff = 0.0_f32;
        let mut bit_mismatches = 0usize;
        for (a, b) in out_132.iter().zip(out_136.iter()) {
            assert!(a.is_finite() && b.is_finite());
            max_132_136_diff = max_132_136_diff.max(a.max_abs_diff(*b));
            for (ra, rb) in [a.row0, a.row1, a.row2].into_iter().zip([b.row0, b.row1, b.row2]) {
                for k in 0..4 {
                    if ra[k].to_bits() != rb[k].to_bits() {
                        bit_mismatches += 1;
                    }
                }
            }
        }
        assert_eq!(bit_mismatches, 0, "132 vs 136 must be bit-exact (max_diff={max_132_136_diff})");
        assert!(max_132_136_diff < 1e-4);

        let mut max_genny_cpu_err = 0.0_f32;
        for (a, pose) in poses.iter().enumerate() {
            let cpu = genny.eval_slot_palette_cpu(pose);
            let gpu = &out_136[a * GENNY_UNIQUE_SLOTS..(a + 1) * GENNY_UNIQUE_SLOTS];
            for (c, g) in cpu.iter().zip(gpu.iter()) {
                max_genny_cpu_err = max_genny_cpu_err.max(c.max_abs_diff(*g));
            }
        }
        assert!(max_genny_cpu_err <= 1e-3, "GENNY 136 cpu err {max_genny_cpu_err}");

        // Non-GENNY compact custom bone map (5 unique slots, 9 bones) on 136-dim FPINST04 buffer.
        let custom = build_custom_compact_map();
        let custom_pass = InstinctSkinPalettePass::new_with_bone_map(
            &device,
            &queue,
            &buf_136,
            agent_stride,
            agent_count,
            INSTINCT_POSE_DIM_FPINST04,
            &custom,
        )
        .expect("custom compact bone map pass");

        assert_eq!(custom_pass.input_out_dim(), INSTINCT_POSE_DIM_FPINST04);
        assert_eq!(custom_pass.slot_stride(), 5);
        assert_eq!(custom_pass.palette_buffer_bytes(), (agent_count * 5 * 48) as u64);
        assert_eq!(custom_pass.bone_map().slots.len(), 5);
        assert_eq!(custom_pass.bone_map().bone_to_slot, custom.bone_to_slot);
        let packed = custom_pass.bone_to_slot_u32();
        assert_eq!(packed, custom.pack_bone_to_slot_u32().as_slice());
        assert_eq!(packed.len(), 3); // 9 bones packed 4 per u32
        for (b, &expected_slot) in custom.bone_to_slot.iter().enumerate() {
            let unpacked = ((packed[b >> 2] >> ((b & 3) * 8)) & 0xFF) as u8;
            assert_eq!(unpacked, expected_slot);
        }

        let mut enc_custom = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("custom_compact_bone_map_fp04"),
        });
        custom_pass.encode(&queue, &mut enc_custom, agent_count);
        queue.submit(Some(enc_custom.finish()));

        let custom_out = custom_pass
            .read_palette(&device, &queue, agent_count)
            .expect("read custom palette");
        assert_eq!(custom_out.len(), agent_count * 5);

        let mut max_custom_err = 0.0_f32;
        let mut max_custom_from_id = 0.0_f32;
        for (a, pose) in poses.iter().enumerate() {
            let cpu = custom.eval_slot_palette_cpu(pose);
            let gpu = &custom_out[a * 5..(a + 1) * 5];
            for (c, g) in cpu.iter().zip(gpu.iter()) {
                assert!(g.is_finite());
                max_custom_err = max_custom_err.max(c.max_abs_diff(*g));
                max_custom_from_id = max_custom_from_id.max(g.max_abs_diff(GpuBoneAffine3x4::IDENTITY));
            }
            let expanded = custom_pass
                .bone_map()
                .expand_to_bones(gpu)
                .expect("expand 5 -> 9 custom bones");
            assert_eq!(expanded.len(), 9);
            for (b, aff) in expanded.iter().enumerate() {
                assert_eq!(*aff, gpu[custom.bone_to_slot[b] as usize]);
            }
        }
        assert!(max_custom_from_id > 0.05, "custom map did not articulate");
        assert!(max_custom_err <= 1e-3, "custom map cpu err {max_custom_err}");

        assert!(
            pollster::block_on(error_scope.pop()).is_none(),
            "expected zero wgpu validation errors"
        );
        eprintln!(
            "instinct_skin_palette fp04+custom backend={backend:?} agents={agent_count} stride={agent_stride} bit_mismatches={bit_mismatches} max_132_136_diff={max_132_136_diff:.3e} genny_cpu_err={max_genny_cpu_err:.3e} custom_cpu_err={max_custom_err:.3e} custom_max_from_id={max_custom_from_id:.3} validation_errors=0"
        );
    }

    #[test]
    fn instinct_skin_palette_from_runner_supports_fpinst03_and_fpinst04_on_metal() {
        use crate::instinct_crowd_gpu::{
            FPINST04_FLAG_PHASE_CONTACT_AUX, FPINST04_MAGIC, FPINST04_VERSION,
        };

        let instance = wgpu::Instance::default();
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
            eprintln!("No GPU adapter available for from_runner test");
            return;
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&Default::default()))
            .expect("from_runner test device");
        let error_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);

        let build_fp04_bytes = || -> Vec<u8> {
            let dims = [INSTINCT_IN_DIM, 64, 64, INSTINCT_POSE_DIM_FPINST04];
            let mut bytes = FPINST04_MAGIC.to_vec();
            bytes.extend(FPINST04_VERSION.to_le_bytes());
            bytes.extend(FPINST04_FLAG_PHASE_CONTACT_AUX.to_le_bytes());
            bytes.extend((dims.len() as u32).to_le_bytes());
            for d in dims {
                bytes.extend((d as u32).to_le_bytes());
            }
            bytes.extend((INSTINCT_OUT_DIM as u32).to_le_bytes());
            bytes.extend(4u32.to_le_bytes());
            bytes.extend(144u32.to_le_bytes());
            let src = b"from-runner-fp04-test";
            bytes.extend((src.len() as u32).to_le_bytes());
            bytes.extend(src);
            let meta = br#"{"phase_contact_aux":true}"#;
            bytes.extend((meta.len() as u32).to_le_bytes());
            bytes.extend(meta);
            let mean = std::iter::repeat_n(0.0_f32, INSTINCT_IN_DIM);
            let scale = std::iter::repeat_n(1.0_f32, INSTINCT_IN_DIM);
            bytes.extend(mean.chain(scale).flat_map(f32::to_le_bytes));
            for (li, pair) in dims.windows(2).enumerate() {
                let (li_dim, lo_dim) = (pair[0], pair[1]);
                for row in 0..lo_dim {
                    for col in 0..li_dim {
                        let w: f32 = if col == (row * 5 + li * 3 + 1) % li_dim {
                            0.4
                        } else if col == (row * 7 + li * 2) % li_dim {
                            -0.25
                        } else {
                            0.0
                        };
                        bytes.extend(w.to_le_bytes());
                    }
                }
                for row in 0..lo_dim {
                    let b: f32 = if li == 2 && row < INSTINCT_OUT_DIM {
                        let j = row / 6;
                        let c = row % 6;
                        let ang = (j as f32 * 0.41 + 0.3).sin() * 0.85;
                        match c {
                            0 => ang.cos(),
                            2 => ang.sin(),
                            4 => 1.0,
                            _ => 0.0,
                        }
                    } else if li == 2 {
                        // Extreme aux values must be ignored by the skin palette shader.
                        1.0e5_f32
                    } else {
                        0.0
                    };
                    bytes.extend(b.to_le_bytes());
                }
            }
            bytes
        };

        let genny = PaletteBoneMap::genny_default().expect("GENNY map");
        let agent_count = 8usize;
        let inputs: Vec<[f32; INSTINCT_IN_DIM]> = (0..agent_count)
            .map(|a| std::array::from_fn(|i| ((a * 5 + i * 11) as f32 * 0.17).sin() * 1.4))
            .collect();

        // 1. FPINST03 (132-dim) via from_runner.
        let net_03 =
            InstinctGpuNetwork::from_fpinst03_bytes(&build_test_fpinst03(), WeightFormat::Fp16Packed)
                .expect("test FPINST03");
        let runner_03 =
            InstinctCrowdGpuRunner::new(&device, &queue, &net_03, agent_count).expect("runner 03");
        let pass_03 = InstinctSkinPalettePass::from_runner(
            &device,
            &queue,
            &runner_03,
            std::slice::from_ref(&genny),
        )
        .expect("from_runner FPINST03");
        assert_eq!(runner_03.output_dim(), INSTINCT_POSE_DIM_FPINST03);
        assert_eq!(pass_03.input_out_dim(), INSTINCT_POSE_DIM_FPINST03);

        // 2. FPINST04 (136-dim) via from_runner (single-encoder dispatch -> palette).
        let net_04 =
            InstinctGpuNetwork::from_bytes(&build_fp04_bytes(), WeightFormat::Fp16Packed)
                .expect("test FPINST04");
        let runner_04 =
            InstinctCrowdGpuRunner::new(&device, &queue, &net_04, agent_count).expect("runner 04");
        let pass_04 = InstinctSkinPalettePass::from_runner(
            &device,
            &queue,
            &runner_04,
            std::slice::from_ref(&genny),
        )
        .expect("from_runner FPINST04");
        assert_eq!(runner_04.output_dim(), INSTINCT_POSE_DIM_FPINST04);
        assert_eq!(pass_04.input_out_dim(), INSTINCT_POSE_DIM_FPINST04);

        runner_04.upload_inputs(&queue, &inputs);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("from_runner_fp04_chain"),
        });
        runner_04.dispatch(&mut enc, agent_count);
        pass_04.encode(&queue, &mut enc, agent_count);
        queue.submit(Some(enc.finish()));

        let pal = pass_04
            .read_palette(&device, &queue, agent_count)
            .expect("read FPINST04 palette");
        assert_eq!(pal.len(), agent_count * GENNY_UNIQUE_SLOTS);
        let mut max_err = 0.0_f32;
        let mut max_from_id = 0.0_f32;
        for (a, inp) in inputs.iter().enumerate() {
            let pose = net_04.eval_cpu_reference_f32(inp);
            let cpu = genny.eval_slot_palette_cpu(&pose);
            let gpu = &pal[a * GENNY_UNIQUE_SLOTS..(a + 1) * GENNY_UNIQUE_SLOTS];
            for (c, g) in cpu.iter().zip(gpu.iter()) {
                assert!(g.is_finite());
                max_err = max_err.max(c.max_abs_diff(*g));
                max_from_id = max_from_id.max(g.max_abs_diff(GpuBoneAffine3x4::IDENTITY));
            }
        }
        assert!(max_from_id > 0.1, "FPINST04 pose must articulate (max_from_id={max_from_id})");
        assert!(max_err <= 2e-3, "FPINST04 from_runner CPU err too high: {max_err}");
        assert!(
            pollster::block_on(error_scope.pop()).is_none(),
            "from_runner FPINST03/FPINST04 test must produce zero validation errors"
        );
        eprintln!(
            "instinct_skin_palette from_runner fp03=132 fp04=136 max_err={max_err:.3e} max_from_id={max_from_id:.3} validation_errors=0"
        );
    }
}
