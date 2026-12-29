// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Anatomical [`LayerMask`] presets and zero-alloc masked pose blending for Instinct FLOW.
//!
//! Provides both skeleton-driven mask builders (working with [`crate::own::skeleton`],
//! Mixamo, and Genny/SOMA naming conventions via parent-chain traversal) and
//! zero-alloc constant masks for Foreplay's standard 28-joint `own::skeleton()`.

use crate::flow_engine::pose::{ContactFlags, ContactPoint, LayerMask, MAX_JOINTS, PhaseState, PoseFrame};
use crate::skeleton::{Skeleton, wrap_pi};
use bevy_math::Quat;
use std::f32::consts::TAU;

/// Contact bits governed by the lower body / root locomotion layer.
const LOWER_CONTACT_BITS: ContactFlags = ContactFlags(
    ContactFlags::LEFT_FOOT.0
        | ContactFlags::RIGHT_FOOT.0
        | ContactFlags::LEFT_EDGE.0
        | ContactFlags::RIGHT_EDGE.0
        | ContactFlags::PELVIS_SEAT.0
        | ContactFlags::AIRBORNE.0,
);

/// Standard `own::skeleton()` joint indices (28 joints).
pub mod own_joints {
    pub const HIPS: usize = 0;
    pub const SPINE1: usize = 1;
    pub const SPINE2: usize = 2;
    pub const CHEST: usize = 3;
    pub const NECK1: usize = 4;
    pub const NECK2: usize = 5;
    pub const HEAD: usize = 6;
    pub const HEAD_END: usize = 7;

    pub const LEFT_SHOULDER: usize = 8;
    pub const LEFT_ARM: usize = 9;
    pub const LEFT_FOREARM: usize = 10;
    pub const LEFT_HAND: usize = 11;
    pub const LEFT_HAND_END: usize = 12;

    pub const LEFT_LEG: usize = 13;
    pub const LEFT_SHIN: usize = 14;
    pub const LEFT_FOOT: usize = 15;
    pub const LEFT_TOE_BASE: usize = 16;
    pub const LEFT_TOE_END: usize = 17;

    pub const RIGHT_SHOULDER: usize = 18;
    pub const RIGHT_ARM: usize = 19;
    pub const RIGHT_FOREARM: usize = 20;
    pub const RIGHT_HAND: usize = 21;
    pub const RIGHT_HAND_END: usize = 22;

    pub const RIGHT_LEG: usize = 23;
    pub const RIGHT_SHIN: usize = 24;
    pub const RIGHT_FOOT: usize = 25;
    pub const RIGHT_TOE_BASE: usize = 26;
    pub const RIGHT_TOE_END: usize = 27;

    pub const COUNT: usize = 28;
}

/// Complete set of anatomical [`LayerMask`] presets precomputed for a skeleton.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnatomicalMasks {
    pub full_body: LayerMask,
    pub lower_body: LayerMask,
    pub upper_body: LayerMask,
    pub left_arm: LayerMask,
    pub right_arm: LayerMask,
    pub head_neck: LayerMask,
    pub spine_only: LayerMask,
}

impl AnatomicalMasks {
    /// Build all anatomical presets for an arbitrary [`Skeleton`] (zero heap allocations).
    #[must_use]
    pub fn from_skeleton(sk: &Skeleton) -> Self {
        Self {
            full_body: full_body(sk),
            lower_body: lower_body(sk),
            upper_body: upper_body(sk),
            left_arm: left_arm(sk),
            right_arm: right_arm(sk),
            head_neck: head_neck(sk),
            spine_only: spine_only(sk),
        }
    }

    /// Zero-alloc presets for the standard 28-joint [`crate::own::skeleton`] rig.
    #[must_use]
    pub const fn own_standard() -> Self {
        Self {
            full_body: full_body_own(),
            lower_body: lower_body_own(),
            upper_body: upper_body_own(),
            left_arm: left_arm_own(),
            right_arm: right_arm_own(),
            head_neck: head_neck_own(),
            spine_only: spine_only_own(),
        }
    }
}

const fn const_mask_from_slice(indices: &[usize], root_weight: f32) -> LayerMask {
    let mut weights = [0.0f32; MAX_JOINTS];
    let mut i = 0;
    while i < indices.len() {
        let j = indices[i];
        if j < MAX_JOINTS {
            weights[j] = 1.0;
        }
        i += 1;
    }
    LayerMask { weights, root_weight }
}

/// Full-body mask for [`crate::own::skeleton`] (28 joints, `root_weight = 1.0`).
#[inline]
#[must_use]
pub const fn full_body_own() -> LayerMask {
    let mut weights = [0.0f32; MAX_JOINTS];
    let mut j = 0;
    while j < own_joints::COUNT {
        weights[j] = 1.0;
        j += 1;
    }
    LayerMask { weights, root_weight: 1.0 }
}

/// Lower-body mask (hips + both legs) for [`crate::own::skeleton`] (`root_weight = 1.0`).
#[inline]
#[must_use]
pub const fn lower_body_own() -> LayerMask {
    const_mask_from_slice(
        &[
            own_joints::HIPS,
            own_joints::LEFT_LEG,
            own_joints::LEFT_SHIN,
            own_joints::LEFT_FOOT,
            own_joints::LEFT_TOE_BASE,
            own_joints::LEFT_TOE_END,
            own_joints::RIGHT_LEG,
            own_joints::RIGHT_SHIN,
            own_joints::RIGHT_FOOT,
            own_joints::RIGHT_TOE_BASE,
            own_joints::RIGHT_TOE_END,
        ],
        1.0,
    )
}

/// Upper-body mask (spine, chest, neck, head, both arms; excludes hips/legs) for [`crate::own::skeleton`].
#[inline]
#[must_use]
pub const fn upper_body_own() -> LayerMask {
    const_mask_from_slice(
        &[
            own_joints::SPINE1,
            own_joints::SPINE2,
            own_joints::CHEST,
            own_joints::NECK1,
            own_joints::NECK2,
            own_joints::HEAD,
            own_joints::HEAD_END,
            own_joints::LEFT_SHOULDER,
            own_joints::LEFT_ARM,
            own_joints::LEFT_FOREARM,
            own_joints::LEFT_HAND,
            own_joints::LEFT_HAND_END,
            own_joints::RIGHT_SHOULDER,
            own_joints::RIGHT_ARM,
            own_joints::RIGHT_FOREARM,
            own_joints::RIGHT_HAND,
            own_joints::RIGHT_HAND_END,
        ],
        0.0,
    )
}

/// Left arm mask (shoulder through hand end) for [`crate::own::skeleton`].
#[inline]
#[must_use]
pub const fn left_arm_own() -> LayerMask {
    const_mask_from_slice(
        &[
            own_joints::LEFT_SHOULDER,
            own_joints::LEFT_ARM,
            own_joints::LEFT_FOREARM,
            own_joints::LEFT_HAND,
            own_joints::LEFT_HAND_END,
        ],
        0.0,
    )
}

/// Right arm mask (shoulder through hand end) for [`crate::own::skeleton`].
#[inline]
#[must_use]
pub const fn right_arm_own() -> LayerMask {
    const_mask_from_slice(
        &[
            own_joints::RIGHT_SHOULDER,
            own_joints::RIGHT_ARM,
            own_joints::RIGHT_FOREARM,
            own_joints::RIGHT_HAND,
            own_joints::RIGHT_HAND_END,
        ],
        0.0,
    )
}

/// Head and neck mask for [`crate::own::skeleton`].
#[inline]
#[must_use]
pub const fn head_neck_own() -> LayerMask {
    const_mask_from_slice(
        &[own_joints::NECK1, own_joints::NECK2, own_joints::HEAD, own_joints::HEAD_END],
        0.0,
    )
}

/// Spine and chest only (excludes hips, legs, arms, neck, head) for [`crate::own::skeleton`].
#[inline]
#[must_use]
pub const fn spine_only_own() -> LayerMask {
    const_mask_from_slice(&[own_joints::SPINE1, own_joints::SPINE2, own_joints::CHEST], 0.0)
}

/// Mark `root` and all of its descendants in `sk` (zero heap allocations).
/// Relies on topological parent-before-child ordering of [`Skeleton`], with a
/// fallback sweep if any joint appears before its parent.
fn mark_subtree(sk: &Skeleton, root: usize, mask: &mut LayerMask) {
    let n = sk.len().min(MAX_JOINTS);
    if root >= n {
        return;
    }
    let mut marked = [false; MAX_JOINTS];
    marked[root] = true;
    // Two passes handle both standard topological skeletons and any out-of-order parent indices.
    for _ in 0..2 {
        let mut changed = false;
        for j in 0..n {
            if !marked[j]
                && let Some(p) = sk.parents[j]
                && p < n
                && marked[p]
            {
                marked[j] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    for j in 0..n {
        if marked[j] {
            mask.weights[j] = 1.0;
        }
    }
}

/// Full-body mask covering every joint in `sk` (`root_weight = 1.0`).
#[must_use]
pub fn full_body(sk: &Skeleton) -> LayerMask {
    let mut mask = LayerMask::EMPTY;
    let n = sk.len().min(MAX_JOINTS);
    for j in 0..n {
        mask.weights[j] = 1.0;
    }
    mask.root_weight = 1.0;
    mask
}

/// Lower-body mask (hips + left/right leg chains, `root_weight = 1.0`).
#[must_use]
pub fn lower_body(sk: &Skeleton) -> LayerMask {
    let mut mask = LayerMask::EMPTY;
    mask.root_weight = 1.0;
    if let Some(hips) = sk.find(&["Hips", "Pelvis", "Root"]).or((!sk.is_empty()).then_some(0))
        && hips < MAX_JOINTS
    {
        mask.weights[hips] = 1.0;
    }
    if let Some(l_leg) = sk.find(&["LeftLeg", "LeftUpLeg", "LeftThigh", "femur.L", "thigh_l"]) {
        mark_subtree(sk, l_leg, &mut mask);
    }
    if let Some(r_leg) = sk.find(&["RightLeg", "RightUpLeg", "RightThigh", "femur.R", "thigh_r"]) {
        mark_subtree(sk, r_leg, &mut mask);
    }
    mask
}

/// Upper-body mask (spine, chest, neck, head, both arms; `root_weight = 0.0`).
/// Completely disjoint from [`lower_body`] so upper-body overlays cause zero foot drift.
#[must_use]
pub fn upper_body(sk: &Skeleton) -> LayerMask {
    let mut mask = LayerMask::EMPTY;
    if let Some(spine_root) =
        sk.find(&["Spine1", "Spine", "LowerSpine", "Abdomen", "Spine2", "Chest"])
    {
        mark_subtree(sk, spine_root, &mut mask);
    } else {
        // Fallback: complement of lower_body over skeleton joints.
        let lower = lower_body(sk);
        let n = sk.len().min(MAX_JOINTS);
        for j in 0..n {
            if lower.weights[j] <= 0.0 {
                mask.weights[j] = 1.0;
            }
        }
    }
    mask.root_weight = 0.0;
    mask
}

/// Left arm mask (shoulder/clavicle through fingertips, `root_weight = 0.0`).
#[must_use]
pub fn left_arm(sk: &Skeleton) -> LayerMask {
    let mut mask = LayerMask::EMPTY;
    if let Some(root) = sk.find(&[
        "LeftShoulder",
        "LeftClavicle",
        "clavicle_l",
        "LeftArm",
        "LeftUpperArm",
        "upperarm_l",
    ]) {
        mark_subtree(sk, root, &mut mask);
    }
    mask
}

/// Right arm mask (shoulder/clavicle through fingertips, `root_weight = 0.0`).
#[must_use]
pub fn right_arm(sk: &Skeleton) -> LayerMask {
    let mut mask = LayerMask::EMPTY;
    if let Some(root) = sk.find(&[
        "RightShoulder",
        "RightClavicle",
        "clavicle_r",
        "RightArm",
        "RightUpperArm",
        "upperarm_r",
    ]) {
        mark_subtree(sk, root, &mut mask);
    }
    mask
}

/// Head and neck mask (`root_weight = 0.0`).
#[must_use]
pub fn head_neck(sk: &Skeleton) -> LayerMask {
    let mut mask = LayerMask::EMPTY;
    if let Some(root) = sk.find(&["Neck1", "Neck", "neck_01", "Head", "head"]) {
        mark_subtree(sk, root, &mut mask);
    }
    mask
}

/// Spine and chest mask only (excludes hips, legs, arms, neck, head; `root_weight = 0.0`).
#[must_use]
pub fn spine_only(sk: &Skeleton) -> LayerMask {
    let mut mask = LayerMask::EMPTY;
    let candidates = [
        "Spine",
        "Spine1",
        "Spine2",
        "Spine3",
        "Chest",
        "UpperChest",
        "Torso",
        "Abdomen",
        "spine_01",
        "spine_02",
        "spine_03",
    ];
    let n = sk.len().min(MAX_JOINTS);
    for j in 0..n {
        if candidates.iter().any(|c| sk.names[j].eq_ignore_ascii_case(c)) {
            mask.weights[j] = 1.0;
        }
    }
    mask
}

/// Element-wise complement of a mask (`1.0 - w`).
#[inline]
#[must_use]
pub fn invert_mask(mask: &LayerMask) -> LayerMask {
    let mut out = LayerMask::EMPTY;
    for j in 0..MAX_JOINTS {
        out.weights[j] = (1.0 - mask.weights[j]).clamp(0.0, 1.0);
    }
    out.root_weight = (1.0 - mask.root_weight).clamp(0.0, 1.0);
    out
}

/// Element-wise max union of two masks.
#[inline]
#[must_use]
pub fn union_mask(a: &LayerMask, b: &LayerMask) -> LayerMask {
    let mut out = LayerMask::EMPTY;
    for j in 0..MAX_JOINTS {
        out.weights[j] = a.weights[j].max(b.weights[j]).clamp(0.0, 1.0);
    }
    out.root_weight = a.root_weight.max(b.root_weight).clamp(0.0, 1.0);
    out
}

/// Blend two periodic [`PhaseState`] values smoothly along the unit circle.
#[inline]
fn blend_phase(base: PhaseState, layer: PhaseState, t: f32) -> PhaseState {
    let a = base.cycle * TAU;
    let b = layer.cycle * TAU;
    let cx = a.cos() * (1.0 - t) + b.cos() * t;
    let sy = a.sin() * (1.0 - t) + b.sin() * t;
    let cycle = if cx * cx + sy * sy > 1e-8 {
        sy.atan2(cx).rem_euclid(TAU) / TAU
    } else if t >= 0.5 {
        layer.cycle
    } else {
        base.cycle
    };
    let mut manifold = [[0.0f32; 2]; 5];
    for c in 0..5 {
        manifold[c][0] = base.manifold[c][0] + (layer.manifold[c][0] - base.manifold[c][0]) * t;
        manifold[c][1] = base.manifold[c][1] + (layer.manifold[c][1] - base.manifold[c][1]) * t;
    }
    PhaseState {
        cycle,
        freq_hz: base.freq_hz + (layer.freq_hz - base.freq_hz) * t,
        manifold,
    }
}

/// Select/inherit a contact anchor with priority given to the owning layer.
#[inline]
fn merge_anchor(base: ContactPoint, layer: ContactPoint, layer_owns: bool, w: f32) -> ContactPoint {
    if layer_owns {
        if layer.active {
            layer
        } else if base.active && w < 0.99 {
            ContactPoint { confidence: base.confidence * (1.0 - w), ..base }
        } else {
            layer
        }
    } else if layer.active && (!base.active || layer.confidence > base.confidence) {
        layer
    } else {
        base
    }
}

/// Zero-alloc masked pose blending using shortest-arc quaternion slerp,
/// angular-velocity blending, contact-flag priority, and anchor inheritance.
///
/// * When `additive == false` (override/overlay), joints with `mask.weights[j] == 0.0`
///   copy `base` bit-for-bit, guaranteeing zero lower-body drift or foot skate during
///   upper-body overlays.
/// * When `additive == true`, `layer.rot[j]` is treated as a delta quaternion around
///   `Quat::IDENTITY`, scaled by `mask.weights[j]` along the shortest arc and left-multiplied
///   onto `base.rot[j]`.
pub fn blend_pose_masked(
    base: &PoseFrame,
    layer: &PoseFrame,
    mask: &LayerMask,
    additive: bool,
    out: &mut PoseFrame,
) {
    let n = base.count().max(layer.count()).min(MAX_JOINTS);
    out.joint_count = n as u8;

    let rw = mask.root_weight.clamp(0.0, 1.0);
    if additive {
        if rw <= 1e-6 {
            out.world_pos = base.world_pos;
            out.world_yaw = base.world_yaw;
            out.hips = base.hips;
            out.hips_vel = base.hips_vel;
        } else {
            out.world_pos = base.world_pos + layer.world_pos * rw;
            out.world_yaw = wrap_pi(base.world_yaw + layer.world_yaw * rw);
            out.hips = base.hips + layer.hips * rw;
            out.hips_vel = base.hips_vel + layer.hips_vel * rw;
        }
        out.phase = base.phase;
    } else if rw <= 1e-6 {
        out.world_pos = base.world_pos;
        out.world_yaw = base.world_yaw;
        out.hips = base.hips;
        out.hips_vel = base.hips_vel;
        out.phase = base.phase;
    } else if rw >= 1.0 - 1e-6 {
        out.world_pos = layer.world_pos;
        out.world_yaw = layer.world_yaw;
        out.hips = layer.hips;
        out.hips_vel = layer.hips_vel;
        out.phase = layer.phase;
    } else {
        out.world_pos = base.world_pos.lerp(layer.world_pos, rw);
        out.world_yaw = wrap_pi(base.world_yaw + wrap_pi(layer.world_yaw - base.world_yaw) * rw);
        out.hips = base.hips.lerp(layer.hips, rw);
        out.hips_vel = base.hips_vel.lerp(layer.hips_vel, rw);
        out.phase = blend_phase(base.phase, layer.phase, rw);
    }

    for j in 0..n {
        let w = mask.weights[j].clamp(0.0, 1.0);
        if w <= 1e-6 {
            out.rot[j] = base.rot[j];
            out.ang_vel[j] = base.ang_vel[j];
        } else if additive {
            let dq = if layer.rot[j].w < 0.0 { -layer.rot[j] } else { layer.rot[j] };
            let scaled = Quat::IDENTITY.slerp(dq, w);
            out.rot[j] = (scaled * base.rot[j]).normalize();
            out.ang_vel[j] = base.ang_vel[j] + layer.ang_vel[j] * w;
        } else if w >= 1.0 - 1e-6 {
            out.rot[j] = layer.rot[j].normalize();
            out.ang_vel[j] = layer.ang_vel[j];
        } else {
            let b = base.rot[j];
            let l = if b.dot(layer.rot[j]) < 0.0 { -layer.rot[j] } else { layer.rot[j] };
            out.rot[j] = b.slerp(l, w).normalize();
            out.ang_vel[j] = base.ang_vel[j].lerp(layer.ang_vel[j], w);
        }
    }

    // Contact-flag priority and anchor inheritance.
    let layer_owns_lower = !additive && rw >= 0.5;
    let lower_flags = if layer_owns_lower {
        ContactFlags(layer.contact.0 & LOWER_CONTACT_BITS.0)
    } else {
        ContactFlags(base.contact.0 & LOWER_CONTACT_BITS.0)
    };

    if layer_owns_lower {
        out.foot_anchors[0] = merge_anchor(base.foot_anchors[0], layer.foot_anchors[0], true, rw);
        out.foot_anchors[1] = merge_anchor(base.foot_anchors[1], layer.foot_anchors[1], true, rw);
    } else {
        // Strict lower-body invariance: overlays and additives never disturb planted foot anchors.
        out.foot_anchors = base.foot_anchors;
    }

    // Hand contacts and anchors: partial upper-body layers can claim hand anchors without
    // overriding uninvolved hands; full-body layers own both hands.
    let mut hand_flags = ContactFlags::NONE;
    for (idx, flag) in [(0usize, ContactFlags::LEFT_HAND), (1usize, ContactFlags::RIGHT_HAND)] {
        let layer_claims = !additive && (layer_owns_lower || layer.contact.contains(flag) || layer.hand_anchors[idx].active);
        if layer_owns_lower {
            if layer.contact.contains(flag) {
                hand_flags = hand_flags.union(flag);
            }
            out.hand_anchors[idx] =
                merge_anchor(base.hand_anchors[idx], layer.hand_anchors[idx], true, rw);
        } else if layer_claims {
            if layer.contact.contains(flag) || layer.hand_anchors[idx].active {
                hand_flags = hand_flags.union(flag);
            } else if base.contact.contains(flag) {
                hand_flags = hand_flags.union(flag);
            }
            out.hand_anchors[idx] =
                merge_anchor(base.hand_anchors[idx], layer.hand_anchors[idx], false, 1.0);
        } else {
            if base.contact.contains(flag) {
                hand_flags = hand_flags.union(flag);
            }
            out.hand_anchors[idx] = base.hand_anchors[idx];
        }
    }

    out.contact = lower_flags.union(hand_flags);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::own;
    use bevy_math::Vec3;

    #[test]
    fn anatomical_masks_partition_own_skeleton_cleanly() {
        let sk = own::skeleton();
        let m = AnatomicalMasks::from_skeleton(&sk);
        let std_m = AnatomicalMasks::own_standard();
        assert_eq!(m, std_m);

        // Lower body and upper body must be strictly disjoint and cover all 28 joints.
        for j in 0..sk.len() {
            let sum = m.lower_body.weights[j] + m.upper_body.weights[j];
            assert!((sum - 1.0).abs() < 1e-6, "joint {j} ({}) sum={sum}", sk.names[j]);
        }
        assert_eq!(m.lower_body.root_weight, 1.0);
        assert_eq!(m.upper_body.root_weight, 0.0);

        // Arms and head/neck are subsets of upper body and mutually disjoint.
        for j in 0..sk.len() {
            if m.left_arm.weights[j] > 0.0 {
                assert_eq!(m.upper_body.weights[j], 1.0);
                assert_eq!(m.right_arm.weights[j], 0.0);
                assert_eq!(m.head_neck.weights[j], 0.0);
                assert_eq!(m.spine_only.weights[j], 0.0);
            }
        }
    }

    #[test]
    fn upper_body_overlay_preserves_lower_body_and_foot_anchors_bit_exact() {
        let sk = own::skeleton();
        let mask = upper_body(&sk);

        let mut base = PoseFrame::new(sk.len());
        base.world_pos = Vec3::new(3.5, 0.0, -1.2);
        base.world_yaw = 0.7;
        base.hips = Vec3::new(0.02, 0.94, 0.01);
        base.hips_vel = Vec3::new(0.1, 0.2, 1.4);
        base.contact = ContactFlags::LEFT_FOOT;
        base.foot_anchors[0] = ContactPoint::at(Vec3::new(3.4, 0.0, -1.1), Vec3::Y, 1.0);
        for j in 0..sk.len() {
            base.rot[j] = Quat::from_rotation_x(0.15 * (j as f32 + 1.0)).normalize();
            base.ang_vel[j] = Vec3::new(0.0, 0.3, 0.0);
        }

        let mut overlay = PoseFrame::new(sk.len());
        overlay.world_pos = Vec3::new(99.0, 5.0, 99.0);
        overlay.hips = Vec3::new(0.0, 2.5, 0.0);
        overlay.contact = ContactFlags::AIRBORNE.union(ContactFlags::RIGHT_HAND);
        overlay.foot_anchors[0] = ContactPoint::at(Vec3::new(50.0, 10.0, 50.0), Vec3::Y, 1.0);
        overlay.hand_anchors[1] = ContactPoint::at(Vec3::new(3.8, 1.4, -0.8), Vec3::Z, 0.9);
        for j in 0..sk.len() {
            // Deliberately use negated shortest-arc hemisphere on upper joints.
            overlay.rot[j] = -Quat::from_rotation_y(0.8).normalize();
            overlay.ang_vel[j] = Vec3::new(0.0, 2.0, 0.0);
        }

        let mut out = PoseFrame::new(sk.len());
        blend_pose_masked(&base, &overlay, &mask, false, &mut out);

        // Lower body + root + foot anchor are bit-exact unchanged.
        assert_eq!(out.world_pos, base.world_pos);
        assert_eq!(out.world_yaw, base.world_yaw);
        assert_eq!(out.hips, base.hips);
        assert_eq!(out.hips_vel, base.hips_vel);
        assert_eq!(out.foot_anchors, base.foot_anchors);
        assert!(out.contact.contains(ContactFlags::LEFT_FOOT));
        assert!(!out.contact.contains(ContactFlags::AIRBORNE));
        assert!(out.contact.contains(ContactFlags::RIGHT_HAND));
        assert!(out.hand_anchors[1].active);

        for j in [0, 13, 14, 15, 16, 17, 23, 24, 25, 26, 27] {
            assert_eq!(out.rot[j], base.rot[j]);
            assert_eq!(out.ang_vel[j], base.ang_vel[j]);
        }
        // Upper body took overlay.
        let expected_chest = Quat::from_rotation_y(0.8).normalize();
        assert!(out.rot[own_joints::CHEST].dot(expected_chest).abs() > 0.9999);
        assert_eq!(out.ang_vel[own_joints::CHEST], Vec3::new(0.0, 2.0, 0.0));
    }

    #[test]
    fn shortest_arc_slerp_avoids_long_way_around() {
        let mut base = PoseFrame::new(4);
        let mut layer = PoseFrame::new(4);
        base.rot[1] = Quat::from_rotation_y(0.1);
        // Same rotation in opposite quaternion hemisphere (-q represents identical 3D rotation).
        layer.rot[1] = -Quat::from_rotation_y(0.3);
        let mut mask = LayerMask::EMPTY;
        mask.weights[1] = 0.5;

        let mut out = PoseFrame::new(4);
        blend_pose_masked(&base, &layer, &mask, false, &mut out);

        let expected = Quat::from_rotation_y(0.2);
        assert!(out.rot[1].dot(expected).abs() > 0.9999);
    }
}
