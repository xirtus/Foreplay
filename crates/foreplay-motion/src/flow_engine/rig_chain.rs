// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Load-time compiled, branchless, zero-allocation physics kernels for any
//! articulated [`Skeleton`] across species (biped, quadruped, avian, marine,
//! arachnid, and custom rigs).
//!
//! [`RigCompiledChain::compile`] resolves joint names **once at load time**
//! into fixed [`CompiledSpan`] arrays of `u16` indices, precomputed rest
//! segment lengths, and normalized proximal-to-distal inverse-mass weights.
//! Runtime kernels ([`RigCompiledChain::step_impulse_chain`] and
//! [`RigCompiledChain::step_carve_lean`]) perform zero string lookups and zero
//! heap allocations per tick.
//!
//! Coordinate convention matches Foreplay (`+Z` forward, `+Y` up, `+X` left).

use crate::rig_instinct::RigClass;
use crate::skeleton::Skeleton;
use bevy_math::{Quat, Vec3};

/// Maximum number of joints packed into a single [`CompiledSpan`].
pub const MAX_SPAN: usize = 16;

/// Maximum angular velocity magnitude (rad/s) enforced by impulse kernels.
const MAX_ANG_VEL: f32 = 40.0;
/// Maximum clamped per-step delta time (s) for unconditional stability.
const MAX_DT: f32 = 0.1;
/// Standard gravitational acceleration (m/s^2) for coordinated bank curves.
const GRAVITY: f32 = 9.806_65;
/// Maximum clamped coordinated bank angle (rad, ~66 deg).
const MAX_BANK_RAD: f32 = 1.15;

/// Fixed-capacity flat span of joint indices ordered proximal to distal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompiledSpan {
    pub joints: [u16; MAX_SPAN],
    pub len: u8,
    pub rest_len_m: [f32; MAX_SPAN],
    pub inv_mass_w: [f32; MAX_SPAN],
}

impl CompiledSpan {
    /// Empty span constant.
    pub const EMPTY: Self = Self {
        joints: [0; MAX_SPAN],
        len: 0,
        rest_len_m: [0.0; MAX_SPAN],
        inv_mass_w: [0.0; MAX_SPAN],
    };

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    pub fn as_slice(&self) -> &[u16] {
        &self.joints[..self.len as usize]
    }

    #[inline]
    fn push(&mut self, joint: u16) -> Result<(), &'static str> {
        let idx = self.len as usize;
        let slot = self.joints.get_mut(idx).ok_or("joint span exceeds MAX_SPAN")?;
        *slot = joint;
        self.len += 1;
        Ok(())
    }

    fn finalize(&mut self, offsets: &[Vec3]) {
        let n = self.len as usize;
        if n == 0 {
            return;
        }
        let mut sum = 0.0f32;
        for k in 0..n {
            let j = self.joints[k] as usize;
            let raw_len = offsets[j].length();
            self.rest_len_m[k] = if raw_len.is_finite() && raw_len > 0.0 {
                raw_len
            } else {
                0.0
            };
            // Monotonic proximal -> distal inverse-mass ramp for natural tip lag.
            let w = 1.0 + 0.5 * (k as f32);
            self.inv_mass_w[k] = w;
            sum += w;
        }
        let inv_sum = if sum > 0.0 { 1.0 / sum } else { 1.0 };
        for k in 0..n {
            self.inv_mass_w[k] *= inv_sum;
        }
    }
}

impl Default for CompiledSpan {
    fn default() -> Self {
        Self::EMPTY
    }
}

/// Precomputed per-class bank and counter-angulation gains (zero runtime branching).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CarveProfile {
    pub spine_bank: f32,
    pub spine_yaw: f32,
    pub head_counter: f32,
    pub limb_upper_bank: f32,
    pub limb_lower_bank: f32,
    pub tail_follow: f32,
}

impl CarveProfile {
    /// Resolve the carve profile once at load time from [`RigClass`].
    #[must_use]
    pub fn for_class(class: &RigClass) -> Self {
        match class {
            RigClass::BipedCore
            | RigClass::BipedAnatomy
            | RigClass::BipedAux
            | RigClass::BipedFace => Self {
                spine_bank: 0.55,
                spine_yaw: 0.25,
                head_counter: -0.65,
                limb_upper_bank: 0.25,
                limb_lower_bank: 0.45,
                tail_follow: 0.0,
            },
            RigClass::Quadruped => Self {
                spine_bank: 0.65,
                spine_yaw: 0.55,
                head_counter: -0.55,
                limb_upper_bank: 0.30,
                limb_lower_bank: 0.35,
                tail_follow: 0.70,
            },
            RigClass::Avian => Self {
                spine_bank: 1.00,
                spine_yaw: 0.15,
                head_counter: -0.85,
                limb_upper_bank: 0.18,
                limb_lower_bank: 0.0,
                tail_follow: 0.55,
            },
            RigClass::Arachnid => Self {
                spine_bank: 0.35,
                spine_yaw: 0.30,
                head_counter: -0.20,
                limb_upper_bank: 0.15,
                limb_lower_bank: 0.15,
                tail_follow: 0.20,
            },
            RigClass::Custom(slug) => {
                if contains_any_icase(
                    slug,
                    &["marine", "dolphin", "whale", "orca", "shark", "fish", "aquatic"],
                ) {
                    Self {
                        spine_bank: 0.85,
                        spine_yaw: 0.60,
                        head_counter: -0.25,
                        limb_upper_bank: 0.40,
                        limb_lower_bank: 0.20,
                        tail_follow: 0.80,
                    }
                } else {
                    Self {
                        spine_bank: 0.60,
                        spine_yaw: 0.35,
                        head_counter: -0.45,
                        limb_upper_bank: 0.25,
                        limb_lower_bank: 0.25,
                        tail_follow: 0.50,
                    }
                }
            }
        }
    }
}

/// Flat, load-time-compiled joint spans for branchless physics updates.
#[derive(Clone, Debug, PartialEq)]
pub struct RigCompiledChain {
    pub class: RigClass,
    pub joint_count: u16,
    pub root: u16,
    pub spine: CompiledSpan,
    pub head_neck: CompiledSpan,
    pub limb_a: CompiledSpan,
    pub limb_b: CompiledSpan,
    pub limb_c: CompiledSpan,
    pub limb_d: CompiledSpan,
    pub tail: CompiledSpan,
    pub carve: CarveProfile,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SpanRole {
    Unknown,
    Spine,
    HeadNeck,
    Tail,
    LeftUpper,
    RightUpper,
    LeftLower,
    RightLower,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Side {
    None,
    Left,
    Right,
}

#[inline]
fn contains_ascii_icase(haystack: &str, needle: &str) -> bool {
    let h = haystack.as_bytes();
    let n = needle.as_bytes();
    if n.is_empty() || n.len() > h.len() {
        return false;
    }
    h.windows(n.len()).any(|w| {
        w.iter()
            .zip(n.iter())
            .all(|(a, b)| a.to_ascii_lowercase() == b.to_ascii_lowercase())
    })
}

#[inline]
fn contains_any_icase(haystack: &str, needles: &[&str]) -> bool {
    needles.iter().any(|n| contains_ascii_icase(haystack, n))
}

#[inline]
fn detect_side(name: &str) -> Side {
    if contains_ascii_icase(name, "left") {
        return Side::Left;
    }
    if contains_ascii_icase(name, "right") {
        return Side::Right;
    }
    let b = name.as_bytes();
    if b.len() >= 2 {
        let (p0, p1) = (b[0].to_ascii_lowercase(), b[1]);
        let (s0, s1) = (b[b.len() - 2], b[b.len() - 1].to_ascii_lowercase());
        if (p0 == b'l' && matches!(p1, b'_' | b'.' | b'-'))
            || (matches!(s0, b'_' | b'.' | b'-') && s1 == b'l')
        {
            return Side::Left;
        }
        if (p0 == b'r' && matches!(p1, b'_' | b'.' | b'-'))
            || (matches!(s0, b'_' | b'.' | b'-') && s1 == b'r')
        {
            return Side::Right;
        }
    }
    Side::None
}

fn classify_joint_name(name: &str) -> SpanRole {
    let side = detect_side(name);

    // Sided fluke blades map to lower paired fins; unsided tail/peduncle/fluke go to tail.
    if contains_any_icase(name, &["tail", "peduncle", "caudal", "coccyx"]) {
        return SpanRole::Tail;
    }
    if contains_ascii_icase(name, "fluke") {
        return match side {
            Side::Left => SpanRole::LeftLower,
            Side::Right => SpanRole::RightLower,
            Side::None => SpanRole::Tail,
        };
    }

    if contains_any_icase(
        name,
        &[
            "neck", "head", "skull", "snout", "rostrum", "beak", "jaw", "cervical",
        ],
    ) {
        return SpanRole::HeadNeck;
    }

    // Match unsided pelvis/hips before checking sided "hip" (quadruped hind leg).
    if side == Side::None
        && contains_any_icase(
            name,
            &[
                "hips", "pelvis", "root", "spine", "chest", "thorax", "torso", "lumbar",
                "sternum", "keel", "body", "trunk", "abdomen",
            ],
        )
    {
        return SpanRole::Spine;
    }

    match side {
        Side::Left | Side::Right => {
            // Check quadruped fore/front vs hind/back/rear prefixes before generic limb words.
            if contains_any_icase(
                name,
                &[
                    "fore", "front", "shoulder", "clavicle", "scapula", "wing", "arm", "elbow",
                    "wrist", "hand", "flipper", "pectoral", "pec",
                ],
            ) {
                return if side == Side::Left {
                    SpanRole::LeftUpper
                } else {
                    SpanRole::RightUpper
                };
            }
            if contains_any_icase(
                name,
                &[
                    "hind", "back", "rear", "leg", "thigh", "femur", "hip", "knee", "shin",
                    "calf", "tibia", "ankle", "foot", "toe", "ball", "hoof",
                ],
            ) {
                return if side == Side::Left {
                    SpanRole::LeftLower
                } else {
                    SpanRole::RightLower
                };
            }
            SpanRole::Unknown
        }
        Side::None => SpanRole::Unknown,
    }
}

#[inline(always)]
fn clamp_vec3_len(v: Vec3, max_len: f32) -> Vec3 {
    let len_sq = v.length_squared();
    let len = len_sq.sqrt();
    let scale = (max_len / len.max(1e-6)).min(1.0);
    v * scale
}

/// Branchless, NaN-safe shortest-arc log map (`Quat` -> axis-angle vector).
#[inline(always)]
fn quat_error_vec(q: Quat) -> Vec3 {
    let sign = f32::copysign(1.0, q.w);
    let v = Vec3::new(q.x * sign, q.y * sign, q.z * sign);
    let v_len = v.length_squared().sqrt();
    let angle = 2.0 * v_len.atan2(q.w.abs());
    let scale = angle / v_len.max(1e-6);
    v * scale
}

/// Branchless, NaN-safe exponential map (axis-angle vector -> unit `Quat`).
#[inline(always)]
fn quat_exp_safe(rot_vec: Vec3) -> Quat {
    let angle = rot_vec.length_squared().sqrt();
    let half = 0.5 * angle;
    let (s, c) = half.sin_cos();
    let tiny = u8::from(angle < 1e-4) as f32;
    let scale = (s / angle.max(1e-6)) * (1.0 - tiny) + 0.5 * tiny;
    Quat::from_xyzw(
        rot_vec.x * scale,
        rot_vec.y * scale,
        rot_vec.z * scale,
        c,
    )
}

#[inline(always)]
fn quat_normalize_safe(q: Quat) -> Quat {
    let len = q.length_squared().sqrt();
    if len > 1e-6 && len.is_finite() {
        let inv = 1.0 / len;
        Quat::from_xyzw(q.x * inv, q.y * inv, q.z * inv, q.w * inv)
    } else {
        Quat::IDENTITY
    }
}

/// Branchless shortest-arc normalized linear interpolation between two quaternions.
#[inline(always)]
fn quat_nlerp_safe(a: Quat, b: Quat, t: f32) -> Quat {
    let sign = f32::copysign(1.0, a.dot(b));
    let q = Quat::from_xyzw(
        a.x + (b.x * sign - a.x) * t,
        a.y + (b.y * sign - a.y) * t,
        a.z + (b.z * sign - a.z) * t,
        a.w + (b.w * sign - a.w) * t,
    );
    quat_normalize_safe(q)
}

#[inline]
fn step_span_impulse(
    span: &CompiledSpan,
    rot: &mut [Quat],
    ang_vel: &mut [Vec3],
    initial_carry: Vec3,
    base_omega: f32,
    dt: f32,
) -> Vec3 {
    let n = span.len as usize;
    let inv_n = 1.0 / (n.max(1) as f32);
    let mut carry = initial_carry;
    let mut prev_v = Vec3::ZERO;

    for k in 0..n {
        let j = span.joints[k] as usize;
        let (Some(q_slot), Some(v_slot)) = (rot.get_mut(j), ang_vel.get_mut(j)) else {
            continue;
        };
        let w = span.inv_mass_w[k];
        let t_frac = (k as f32) * inv_n;
        // Distal joints soften slightly so impulses create organic root -> tip lag.
        let omega = base_omega * (1.0 - 0.30 * t_frac);
        let damp = (-2.0 * omega * dt).exp();
        let q_cur = quat_normalize_safe(*q_slot);
        let v_cur = if v_slot.is_finite() {
            *v_slot
        } else {
            Vec3::ZERO
        };

        let err = quat_error_vec(q_cur);
        let accel = err * -(omega * omega) + carry * w;
        let v_next = clamp_vec3_len((v_cur + accel * dt) * damp, MAX_ANG_VEL);
        *v_slot = v_next;
        *q_slot = quat_normalize_safe(quat_exp_safe(v_next * dt) * q_cur);

        carry = carry * 0.85 + (v_next - prev_v) * 0.35;
        prev_v = v_next;
    }

    prev_v
}

#[inline]
fn apply_span_carve(
    span: &CompiledSpan,
    rot: &mut [Quat],
    total_roll: f32,
    total_yaw: f32,
    alpha: f32,
) {
    let n = span.len as usize;
    for k in 0..n {
        let j = span.joints[k] as usize;
        let Some(q_slot) = rot.get_mut(j) else {
            continue;
        };
        let w = span.inv_mass_w[k];
        let target = Quat::from_rotation_y(total_yaw * w) * Quat::from_rotation_z(total_roll * w);
        *q_slot = quat_nlerp_safe(quat_normalize_safe(*q_slot), target, alpha);
    }
}

impl RigCompiledChain {
    /// Compile any [`Skeleton`] once at load time into flat `u16` joint spans.
    ///
    /// Preserves `class` verbatim so downstream buses can enforce strict
    /// [`RigClass`] isolation. Returns an error if a span exceeds [`MAX_SPAN`].
    pub fn compile(sk: &Skeleton, class: RigClass) -> Result<Self, &'static str> {
        let n = sk.len();
        if n == 0 {
            return Err("skeleton is empty");
        }
        if n > u16::MAX as usize {
            return Err("skeleton exceeds u16::MAX joints");
        }
        if sk.parents.len() != n || sk.offsets.len() != n {
            return Err("skeleton array lengths do not match");
        }

        // Validate parent indices and build an O(n) CSR-style child list.
        let mut first_child = vec![u32::MAX; n];
        let mut next_sibling = vec![u32::MAX; n];
        let mut root_idx: Option<usize> = None;

        for (j, parent) in sk.parents.iter().enumerate() {
            match parent {
                None => {
                    if root_idx.is_none() {
                        root_idx = Some(j);
                    }
                }
                Some(p) => {
                    if *p >= n || *p == j {
                        return Err("skeleton contains invalid parent index");
                    }
                    next_sibling[j] = first_child[*p];
                    first_child[*p] = j as u32;
                }
            }
        }
        let root = root_idx.unwrap_or(0);

        // Reverse each sibling list? Wait: prepend reversed order, which is fine
        // structurally, and BFS keeps every chain ordered proximal -> distal.
        let mut queue = Vec::with_capacity(n);
        let mut visited = vec![false; n];
        queue.push(root);
        visited[root] = true;
        // Include any disconnected roots so no valid joint is silently skipped.
        for (j, p) in sk.parents.iter().enumerate() {
            if p.is_none() && !visited[j] {
                visited[j] = true;
                queue.push(j);
            }
        }

        let mut roles = vec![SpanRole::Unknown; n];
        let mut spine = CompiledSpan::EMPTY;
        let mut head_neck = CompiledSpan::EMPTY;
        let mut limb_a = CompiledSpan::EMPTY;
        let mut limb_b = CompiledSpan::EMPTY;
        let mut limb_c = CompiledSpan::EMPTY;
        let mut limb_d = CompiledSpan::EMPTY;
        let mut tail = CompiledSpan::EMPTY;

        let mut head_q = 0usize;
        while head_q < queue.len() {
            let j = queue[head_q];
            head_q += 1;

            let mut role = classify_joint_name(&sk.names[j]);
            if role == SpanRole::Unknown {
                if j == root {
                    role = SpanRole::Spine;
                } else if let Some(p) = sk.parents[j] {
                    role = match roles[p] {
                        SpanRole::HeadNeck
                        | SpanRole::Tail
                        | SpanRole::LeftUpper
                        | SpanRole::RightUpper
                        | SpanRole::LeftLower
                        | SpanRole::RightLower => roles[p],
                        _ => SpanRole::Unknown,
                    };
                }
            }
            roles[j] = role;

            match role {
                SpanRole::Spine => spine.push(j as u16),
                SpanRole::HeadNeck => head_neck.push(j as u16),
                SpanRole::LeftUpper => limb_a.push(j as u16),
                SpanRole::RightUpper => limb_b.push(j as u16),
                SpanRole::LeftLower => limb_c.push(j as u16),
                SpanRole::RightLower => limb_d.push(j as u16),
                SpanRole::Tail => tail.push(j as u16),
                SpanRole::Unknown => Ok(()),
            }?;

            let mut child = first_child[j];
            while child != u32::MAX {
                let ci = child as usize;
                if !visited[ci] {
                    visited[ci] = true;
                    queue.push(ci);
                }
                child = next_sibling[ci];
            }
        }

        // Guarantee at least the root joint participates in the spine span.
        if spine.is_empty() {
            spine.push(root as u16)?;
        }

        // Fallback: attach any still-unclassified joints (e.g. generic custom rigs)
        // to the first empty limb span so custom topologies remain active.
        if limb_a.is_empty() && limb_b.is_empty() && limb_c.is_empty() && limb_d.is_empty() {
            for &j in &queue {
                if roles[j] == SpanRole::Unknown {
                    limb_a.push(j as u16)?;
                }
            }
        }

        spine.finalize(&sk.offsets);
        head_neck.finalize(&sk.offsets);
        limb_a.finalize(&sk.offsets);
        limb_b.finalize(&sk.offsets);
        limb_c.finalize(&sk.offsets);
        limb_d.finalize(&sk.offsets);
        tail.finalize(&sk.offsets);

        let carve = CarveProfile::for_class(&class);

        Ok(Self {
            class,
            joint_count: n as u16,
            root: root as u16,
            spine,
            head_neck,
            limb_a,
            limb_b,
            limb_c,
            limb_d,
            tail,
            carve,
        })
    }

    /// The strict [`RigClass`] isolation tag preserved from [`Self::compile`].
    #[inline]
    #[must_use]
    pub fn rig_class(&self) -> &RigClass {
        &self.class
    }

    /// All 7 compiled spans in traversal order.
    #[inline]
    #[must_use]
    pub fn spans(&self) -> [&CompiledSpan; 7] {
        [
            &self.spine,
            &self.head_neck,
            &self.limb_a,
            &self.limb_b,
            &self.limb_c,
            &self.limb_d,
            &self.tail,
        ]
    }

    /// Total number of joints indexed across all compiled spans.
    #[inline]
    #[must_use]
    pub fn active_joint_count(&self) -> usize {
        self.spine.len()
            + self.head_neck.len()
            + self.limb_a.len()
            + self.limb_b.len()
            + self.limb_c.len()
            + self.limb_d.len()
            + self.tail.len()
    }

    /// Branchless, zero-allocation angular impulse propagation and spring-damper
    /// recovery across the compiled rig (root -> spine -> distal tip lag).
    pub fn step_impulse_chain(
        &self,
        rot: &mut [Quat],
        ang_vel: &mut [Vec3],
        impulse_world: Vec3,
        dt: f32,
    ) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let needed = self.joint_count as usize;
        if rot.len() < needed || ang_vel.len() < needed {
            return;
        }
        let dt = dt.min(MAX_DT);
        let imp = if impulse_world.is_finite() {
            clamp_vec3_len(impulse_world, 250.0)
        } else {
            Vec3::ZERO
        };

        // Root -> spine runs first; its distal velocity feeds child chains for real tip lag.
        let spine_tip_v = step_span_impulse(&self.spine, rot, ang_vel, imp * 4.0, 12.0, dt);
        let child_carry = imp * 2.5 + spine_tip_v * 3.5;

        // Terminal child spans have no downstream chain consuming distal tip velocity.
        step_span_impulse(&self.head_neck, rot, ang_vel, child_carry * 0.9, 14.0, dt);
        step_span_impulse(&self.limb_a, rot, ang_vel, child_carry * 1.1, 10.0, dt);
        step_span_impulse(&self.limb_b, rot, ang_vel, child_carry * 1.1, 10.0, dt);
        step_span_impulse(&self.limb_c, rot, ang_vel, child_carry * 0.85, 11.0, dt);
        step_span_impulse(&self.limb_d, rot, ang_vel, child_carry * 0.85, 11.0, dt);
        step_span_impulse(&self.tail, rot, ang_vel, child_carry * 1.3, 8.5, dt);
    }

    /// Unified, branchless bank and counter-angulation curve applicable to
    /// skiers/skaters, banking birds, carving dolphins, and turning quadrupeds.
    ///
    /// Positive `lateral_accel` (leftward, `+X`) banks inward via negative roll
    /// about `+Z` while `head_neck` counter-rolls to stabilize gaze/horizon.
    pub fn step_carve_lean(&self, rot: &mut [Quat], lateral_accel: f32, speed: f32, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let needed = self.joint_count as usize;
        if rot.len() < needed {
            return;
        }
        let dt = dt.min(MAX_DT);
        let a_lat = if lateral_accel.is_finite() {
            lateral_accel.clamp(-60.0, 60.0)
        } else {
            0.0
        };
        let spd = if speed.is_finite() {
            speed.abs().clamp(0.0, 80.0)
        } else {
            0.0
        };

        let bank = -(a_lat / GRAVITY).atan().clamp(-MAX_BANK_RAD, MAX_BANK_RAD);
        let speed_factor = (spd / (spd + 1.5)).clamp(0.0, 1.0);
        let yaw_bend = (a_lat / (spd.max(1.0) * 6.0)).clamp(-0.55, 0.55) * speed_factor;
        let alpha = 1.0 - (-10.0 * dt).exp();
        let p = self.carve;

        apply_span_carve(&self.spine, rot, bank * p.spine_bank, yaw_bend * p.spine_yaw, alpha);
        apply_span_carve(
            &self.head_neck,
            rot,
            bank * p.head_counter,
            yaw_bend * 0.20,
            alpha,
        );
        // Differential upper-limb roll (wings, arms, pectoral hydrofoils).
        apply_span_carve(
            &self.limb_a,
            rot,
            bank * p.limb_upper_bank,
            yaw_bend * 0.10,
            alpha,
        );
        apply_span_carve(
            &self.limb_b,
            rot,
            -bank * p.limb_upper_bank,
            yaw_bend * 0.10,
            alpha,
        );
        // Coordinated lower-limb angulation (skier legs, hind legs).
        apply_span_carve(
            &self.limb_c,
            rot,
            bank * p.limb_lower_bank,
            0.0,
            alpha,
        );
        apply_span_carve(
            &self.limb_d,
            rot,
            bank * p.limb_lower_bank,
            0.0,
            alpha,
        );
        apply_span_carve(
            &self.tail,
            rot,
            bank * p.tail_follow * 0.45,
            -yaw_bend * p.tail_follow,
            alpha,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::own;

    fn make_sk(specs: &[(&str, Option<usize>, [f32; 3])]) -> Skeleton {
        let mut names = Vec::with_capacity(specs.len());
        let mut parents = Vec::with_capacity(specs.len());
        let mut offsets = Vec::with_capacity(specs.len());
        for &(name, parent, off) in specs {
            names.push(name.to_string());
            parents.push(parent);
            offsets.push(Vec3::from_array(off));
        }
        Skeleton {
            names,
            parents,
            offsets,
        }
    }

    fn puma_skeleton() -> Skeleton {
        make_sk(&[
            ("Pelvis", None, [0.0, 0.55, 0.0]),
            ("Spine1", Some(0), [0.0, 0.02, 0.25]),
            ("Spine2", Some(1), [0.0, 0.02, 0.25]),
            ("Chest", Some(2), [0.0, 0.02, 0.22]),
            ("Neck1", Some(3), [0.0, 0.08, 0.18]),
            ("Head", Some(4), [0.0, 0.04, 0.16]),
            ("Snout", Some(5), [0.0, -0.02, 0.10]),
            ("LeftForeLeg", Some(3), [0.12, -0.08, 0.05]),
            ("LeftForeShin", Some(7), [0.0, -0.25, 0.0]),
            ("LeftForePaw", Some(8), [0.0, -0.22, 0.04]),
            ("RightForeLeg", Some(3), [-0.12, -0.08, 0.05]),
            ("RightForeShin", Some(10), [0.0, -0.25, 0.0]),
            ("RightForePaw", Some(11), [0.0, -0.22, 0.04]),
            ("LeftHindLeg", Some(0), [0.11, -0.06, -0.02]),
            ("LeftHindShin", Some(13), [0.0, -0.27, 0.0]),
            ("LeftHindPaw", Some(14), [0.0, -0.22, 0.04]),
            ("RightHindLeg", Some(0), [-0.11, -0.06, -0.02]),
            ("RightHindShin", Some(16), [0.0, -0.27, 0.0]),
            ("RightHindPaw", Some(17), [0.0, -0.22, 0.04]),
            ("Tail1", Some(0), [0.0, 0.02, -0.20]),
            ("Tail2", Some(19), [0.0, -0.02, -0.22]),
            ("Tail3", Some(20), [0.0, -0.02, -0.20]),
            ("TailTip", Some(21), [0.0, -0.01, -0.16]),
        ])
    }

    fn gull_skeleton() -> Skeleton {
        make_sk(&[
            ("Pelvis", None, [0.0, 0.0, 0.0]),
            ("Spine", Some(0), [0.0, 0.02, 0.14]),
            ("Chest", Some(1), [0.0, 0.02, 0.12]),
            ("Neck1", Some(2), [0.0, 0.04, 0.09]),
            ("Head", Some(3), [0.0, 0.03, 0.08]),
            ("Beak", Some(4), [0.0, -0.01, 0.06]),
            ("LeftWingRoot", Some(2), [0.08, 0.02, 0.02]),
            ("LeftWingMid", Some(6), [0.28, 0.0, -0.04]),
            ("LeftWingTip", Some(7), [0.30, 0.0, -0.08]),
            ("RightWingRoot", Some(2), [-0.08, 0.02, 0.02]),
            ("RightWingMid", Some(9), [-0.28, 0.0, -0.04]),
            ("RightWingTip", Some(10), [-0.30, 0.0, -0.08]),
            ("LeftLeg", Some(0), [0.05, -0.08, -0.02]),
            ("LeftFoot", Some(12), [0.0, -0.10, 0.03]),
            ("RightLeg", Some(0), [-0.05, -0.08, -0.02]),
            ("RightFoot", Some(14), [0.0, -0.10, 0.03]),
            ("TailBase", Some(0), [0.0, 0.01, -0.14]),
            ("TailFan", Some(16), [0.0, 0.0, -0.14]),
        ])
    }

    fn dolphin_skeleton() -> Skeleton {
        make_sk(&[
            ("Root", None, [0.0, 0.0, 0.0]),
            ("Spine1", Some(0), [0.0, 0.0, 0.35]),
            ("Spine2", Some(1), [0.0, 0.0, 0.35]),
            ("Chest", Some(2), [0.0, 0.0, 0.30]),
            ("Head", Some(3), [0.0, -0.02, 0.35]),
            ("Rostrum", Some(4), [0.0, -0.03, 0.25]),
            ("LeftFlipper", Some(3), [0.18, -0.10, -0.05]),
            ("LeftFlipperTip", Some(6), [0.22, -0.08, -0.16]),
            ("RightFlipper", Some(3), [-0.18, -0.10, -0.05]),
            ("RightFlipperTip", Some(8), [-0.22, -0.08, -0.16]),
            ("Peduncle1", Some(0), [0.0, 0.0, -0.35]),
            ("Peduncle2", Some(10), [0.0, 0.0, -0.30]),
            ("TailBase", Some(11), [0.0, 0.0, -0.25]),
            ("Fluke", Some(12), [0.0, 0.0, -0.22]),
        ])
    }

    fn assert_weights_normalized(span: &CompiledSpan) {
        if span.is_empty() {
            return;
        }
        let sum: f32 = span.inv_mass_w[..span.len()].iter().sum();
        assert!((sum - 1.0).abs() < 1e-4, "expected unit weight sum, got {sum}");
    }

    #[test]
    fn compiles_human_quadruped_avian_and_marine_cleanly() {
        let cases = [
            (own::skeleton(), RigClass::BipedCore, false),
            (puma_skeleton(), RigClass::Quadruped, true),
            (gull_skeleton(), RigClass::Avian, true),
            (dolphin_skeleton(), RigClass::Custom("marine-dolphin".into()), true),
        ];

        for (sk, class, expect_tail) in cases {
            let compiled = RigCompiledChain::compile(&sk, class.clone()).unwrap();
            assert_eq!(compiled.rig_class(), &class);
            assert_eq!(compiled.joint_count as usize, sk.len());
            assert!(!compiled.spine.is_empty());
            assert!(!compiled.head_neck.is_empty());
            assert!(!compiled.limb_a.is_empty());
            assert!(!compiled.limb_b.is_empty());
            if expect_tail {
                assert!(!compiled.tail.is_empty(), "missing tail span for {class}");
            } else {
                assert!(compiled.tail.is_empty());
                assert!(!compiled.limb_c.is_empty());
                assert!(!compiled.limb_d.is_empty());
            }
            for span in compiled.spans() {
                assert_weights_normalized(span);
                for &j in span.as_slice() {
                    assert!((j as usize) < sk.len());
                }
            }
        }
    }

    #[test]
    fn zero_nan_across_1000_steps_all_species() {
        let rigs = [
            RigCompiledChain::compile(&own::skeleton(), RigClass::BipedCore).unwrap(),
            RigCompiledChain::compile(&puma_skeleton(), RigClass::Quadruped).unwrap(),
            RigCompiledChain::compile(&gull_skeleton(), RigClass::Avian).unwrap(),
            RigCompiledChain::compile(&dolphin_skeleton(), RigClass::Custom("dolphin".into()))
                .unwrap(),
        ];

        for rig in &rigs {
            let n = rig.joint_count as usize;
            let mut rot = vec![Quat::IDENTITY; n];
            let mut ang_vel = vec![Vec3::ZERO; n];

            for step in 0..1000 {
                let imp = if step % 90 == 0 {
                    Vec3::new(3.5, -1.2, 6.0)
                } else {
                    Vec3::ZERO
                };
                let lat = 12.0 * (step as f32 * 0.04).sin();
                let spd = 8.0 + 4.0 * (step as f32 * 0.02).cos();
                rig.step_impulse_chain(&mut rot, &mut ang_vel, imp, 1.0 / 60.0);
                rig.step_carve_lean(&mut rot, lat, spd, 1.0 / 60.0);

                for q in &rot {
                    assert!(q.is_finite(), "non-finite quat in {}", rig.class);
                    assert!((q.length() - 1.0).abs() < 1e-3);
                }
                for v in &ang_vel {
                    assert!(v.is_finite(), "non-finite ang_vel in {}", rig.class);
                }
            }

            // Inject NaN / Inf edge cases and verify clean containment.
            rig.step_impulse_chain(&mut rot, &mut ang_vel, Vec3::NAN, 1.0 / 60.0);
            rig.step_carve_lean(&mut rot, f32::INFINITY, f32::NAN, 1.0 / 60.0);
            rig.step_carve_lean(&mut rot, 10.0, 5.0, f32::NAN);
            for q in &rot {
                assert!(q.is_finite());
            }
        }
    }

    #[test]
    fn preserves_rig_class_tags_and_rejects_invalid_skeletons() {
        let sk = own::skeleton();
        let classes = [
            RigClass::BipedCore,
            RigClass::BipedAnatomy,
            RigClass::BipedAux,
            RigClass::BipedFace,
            RigClass::Quadruped,
            RigClass::Arachnid,
            RigClass::Avian,
            RigClass::Custom("my-dragon".into()),
        ];
        for class in classes {
            let compiled = RigCompiledChain::compile(&sk, class.clone()).unwrap();
            assert_eq!(compiled.class, class);
        }

        // Empty skeleton rejected cleanly.
        let empty = Skeleton {
            names: vec![],
            parents: vec![],
            offsets: vec![],
        };
        assert!(RigCompiledChain::compile(&empty, RigClass::BipedCore).is_err());

        // Oversized (> u16::MAX) skeleton rejected cleanly.
        let oversized_len = u16::MAX as usize + 1;
        let oversized = Skeleton {
            names: vec!["J".into(); oversized_len],
            parents: (0..oversized_len)
                .map(|i| if i == 0 { None } else { Some(i - 1) })
                .collect(),
            offsets: vec![Vec3::Y * 0.01; oversized_len],
        };
        assert!(RigCompiledChain::compile(&oversized, RigClass::Custom("huge".into())).is_err());

        // Invalid parent index rejected cleanly.
        let bad_parent = Skeleton {
            names: vec!["Root".into(), "Child".into()],
            parents: vec![None, Some(9)],
            offsets: vec![Vec3::ZERO, Vec3::Y],
        };
        assert!(RigCompiledChain::compile(&bad_parent, RigClass::BipedCore).is_err());
    }

    #[test]
    fn rejects_spans_that_cannot_represent_all_their_joints() {
        for prefix in ["Tail", "Custom"] {
            let mut sk = Skeleton {
                names: std::iter::once("Root".to_owned())
                    .chain((0..MAX_SPAN).map(|i| format!("{prefix}{i}")))
                    .collect(),
                parents: std::iter::once(None).chain((0..MAX_SPAN).map(Some)).collect(),
                offsets: vec![Vec3::Z; MAX_SPAN + 1],
            };
            let class = RigClass::Custom("long-rig".into());
            let rig = RigCompiledChain::compile(&sk, class.clone()).unwrap();
            let span = if prefix == "Tail" { rig.tail } else { rig.limb_a };
            assert_eq!(span.as_slice().last(), Some(&(MAX_SPAN as u16)));

            sk.names.push(format!("{prefix}extra"));
            sk.parents.push(Some(MAX_SPAN));
            sk.offsets.push(Vec3::Z);
            assert_eq!(
                RigCompiledChain::compile(&sk, class).unwrap_err(),
                "joint span exceeds MAX_SPAN",
            );
        }
    }

    #[test]
    fn carve_lean_counter_angulates_head_and_impulse_propagates() {
        let sk = gull_skeleton();
        let rig = RigCompiledChain::compile(&sk, RigClass::Avian).unwrap();
        let mut rot = vec![Quat::IDENTITY; sk.len()];
        let mut ang_vel = vec![Vec3::ZERO; sk.len()];

        for _ in 0..30 {
            rig.step_carve_lean(&mut rot, 14.0, 12.0, 1.0 / 60.0);
        }
        let spine_z = quat_error_vec(rot[rig.spine.joints[0] as usize]).z;
        let head_z = quat_error_vec(rot[rig.head_neck.joints[0] as usize]).z;
        assert!(spine_z < -0.05, "expected inward bank, got {spine_z}");
        assert!(head_z > 0.02, "expected head counter-roll, got {head_z}");

        // Impulse propagates into nonzero velocities on spine and distal tail.
        rot.fill(Quat::IDENTITY);
        ang_vel.fill(Vec3::ZERO);
        rig.step_impulse_chain(&mut rot, &mut ang_vel, Vec3::new(0.0, 0.0, 12.0), 1.0 / 60.0);
        assert!(ang_vel[rig.spine.joints[0] as usize].z.abs() > 0.01);
        assert!(ang_vel[rig.tail.joints[0] as usize].z.abs() > 0.001);
    }
}
