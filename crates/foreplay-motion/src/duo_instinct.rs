// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Two-character synchronized contact instinct: mutual Kuramoto phase coupling,
//! mass- and height-weighted shared world contacts, torso separation, breakaway
//! hysteresis, and two-bone arm IK binding for paired interactions.

#![forbid(unsafe_code)]

use crate::ik;
use crate::skeleton::{Globals, Skeleton, wrap_pi, yaw_quat};
use bevy_math::{Quat, Vec3};
use std::f32::consts::PI;

/// Nominal standing stature for the reference skeleton, metres.
const REF_HEIGHT_M: f32 = 1.75;
/// Reference combined stature for two nominal adults, metres.
const REF_COMBINED_HEIGHT_M: f32 = 2.0 * REF_HEIGHT_M;
/// Vertical offset from hips root to shoulder joint as a fraction of stature.
const SHOULDER_FROM_HIPS_RATIO: f32 = 0.28;
/// Lateral offset from midline to shoulder joint as a fraction of stature.
const SHOULDER_SIDE_RATIO: f32 = 0.10;
/// Half-width separating left and right handle grips during `SharedCarry`, metres.
const SHARED_CARRY_HANDLE_HALF_WIDTH_M: f32 = 0.18;
/// Maximum sane stature clamp, metres.
const MIN_HEIGHT_M: f32 = 0.4;
const MAX_HEIGHT_M: f32 = 3.0;
/// Minimum positive mass clamp, kilograms.
const MIN_MASS_KG: f32 = 1.0;
const MAX_MASS_KG: f32 = 500.0;
/// Effective stretch spring stiffness for pull-force estimation, N/m.
const STRETCH_STIFFNESS_N_M: f32 = 400.0;
/// Effective separating-velocity damping for pull-force estimation, N/(m/s).
const VEL_SEPARATION_DAMPING_N_S_M: f32 = 60.0;

/// Supported two-character synchronized contact interactions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DuoInteractionKind {
    Handshake,
    ObjectHandoff,
    SharedCarry,
    HelpUp,
    PartnerDance,
    Grapple,
}

impl DuoInteractionKind {
    pub const ALL: [Self; 6] = [
        Self::Handshake,
        Self::ObjectHandoff,
        Self::SharedCarry,
        Self::HelpUp,
        Self::PartnerDance,
        Self::Grapple,
    ];

    /// Expected number of active shared contact points for this interaction.
    #[must_use]
    pub const fn contact_count(self) -> usize {
        match self {
            Self::Handshake | Self::HelpUp => 1,
            Self::ObjectHandoff | Self::SharedCarry | Self::PartnerDance | Self::Grapple => 2,
        }
    }
}

/// Instantaneous kinematic and physical state of one participating agent.
///
/// `root_pos` matches the hips/root origin expected by [`Skeleton::fk`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DuoAgentState {
    pub root_pos: Vec3,
    pub root_yaw: f32,
    pub velocity: Vec3,
    pub phase_rad: f32,
    pub height_m: f32,
    pub mass_kg: f32,
    pub requesting_release: bool,
}

impl Default for DuoAgentState {
    fn default() -> Self {
        Self {
            root_pos: Vec3::ZERO,
            root_yaw: 0.0,
            velocity: Vec3::ZERO,
            phase_rad: 0.0,
            height_m: REF_HEIGHT_M,
            mass_kg: 75.0,
            requesting_release: false,
        }
    }
}

/// One shared world-space contact point between the two agents.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DuoContactPoint {
    pub world_pos: Vec3,
    pub a_pull_n: f32,
    pub b_pull_n: f32,
    pub separation_m: f32,
    pub locked: bool,
}

/// Output produced by [`DuoInstinctChannel::step`] for one simulation tick.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DuoSyncOutput {
    pub a_phase_rad: f32,
    pub b_phase_rad: f32,
    pub phase_error_rad: f32,
    pub a_root_correction: Vec3,
    pub b_root_correction: Vec3,
    pub contacts: [Option<DuoContactPoint>; 2],
    pub active: bool,
    pub blend_weight: f32,
}

/// Tuning parameters for a [`DuoInstinctChannel`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DuoChannelConfig {
    pub coupling_k: f32,
    pub natural_omega_rad_s: f32,
    pub min_torso_separation_m: f32,
    pub breakaway_force_n: f32,
    pub breakaway_hysteresis: f32,
    pub fade_rate_per_s: f32,
    pub carry_beam_len_m: f32,
}

impl Default for DuoChannelConfig {
    fn default() -> Self {
        Self {
            coupling_k: 4.0,
            natural_omega_rad_s: PI,
            min_torso_separation_m: 0.48,
            breakaway_force_n: 120.0,
            breakaway_hysteresis: 0.6,
            fade_rate_per_s: 5.0,
            carry_beam_len_m: 0.90,
        }
    }
}

impl DuoChannelConfig {
    fn sanitized(self) -> Self {
        Self {
            coupling_k: sanitize_finite_clamped(self.coupling_k, 4.0, 0.0, 64.0),
            natural_omega_rad_s: sanitize_finite_clamped(
                self.natural_omega_rad_s,
                PI,
                -32.0,
                32.0,
            ),
            min_torso_separation_m: sanitize_finite_clamped(
                self.min_torso_separation_m,
                0.48,
                0.15,
                1.5,
            ),
            breakaway_force_n: sanitize_finite_clamped(
                self.breakaway_force_n,
                120.0,
                1.0,
                5000.0,
            ),
            breakaway_hysteresis: sanitize_finite_clamped(
                self.breakaway_hysteresis,
                0.6,
                0.05,
                0.99,
            ),
            fade_rate_per_s: sanitize_finite_clamped(self.fade_rate_per_s, 5.0, 0.1, 60.0),
            carry_beam_len_m: sanitize_finite_clamped(self.carry_beam_len_m, 0.90, 0.2, 3.0),
        }
    }
}

/// Stateful channel synchronizing phase, contacts, torso separation, and
/// breakaway hysteresis between two characters.
#[derive(Clone, Debug)]
pub struct DuoInstinctChannel {
    kind: DuoInteractionKind,
    config: DuoChannelConfig,
    initialized: bool,
    phase_a: f32,
    phase_b: f32,
    last_in_phase_a: f32,
    last_in_phase_b: f32,
    broken_away: bool,
    blend_weight: f32,
    active: bool,
}

impl DuoInstinctChannel {
    /// Creates a new channel with the given interaction kind and configuration.
    #[must_use]
    pub fn new(kind: DuoInteractionKind, config: DuoChannelConfig) -> Self {
        Self {
            kind,
            config: config.sanitized(),
            initialized: false,
            phase_a: 0.0,
            phase_b: 0.0,
            last_in_phase_a: 0.0,
            last_in_phase_b: 0.0,
            broken_away: false,
            blend_weight: 1.0,
            active: true,
        }
    }

    /// Creates a channel configured with sensible defaults for `kind`.
    #[must_use]
    pub fn for_kind(kind: DuoInteractionKind) -> Self {
        let cfg = match kind {
            DuoInteractionKind::Handshake => DuoChannelConfig {
                coupling_k: 4.0,
                breakaway_force_n: 110.0,
                min_torso_separation_m: 0.48,
                ..DuoChannelConfig::default()
            },
            DuoInteractionKind::ObjectHandoff => DuoChannelConfig {
                coupling_k: 4.5,
                breakaway_force_n: 100.0,
                min_torso_separation_m: 0.50,
                ..DuoChannelConfig::default()
            },
            DuoInteractionKind::SharedCarry => DuoChannelConfig {
                coupling_k: 6.0,
                breakaway_force_n: 220.0,
                min_torso_separation_m: 0.55,
                carry_beam_len_m: 0.90,
                ..DuoChannelConfig::default()
            },
            DuoInteractionKind::HelpUp => DuoChannelConfig {
                coupling_k: 5.0,
                breakaway_force_n: 240.0,
                min_torso_separation_m: 0.46,
                ..DuoChannelConfig::default()
            },
            DuoInteractionKind::PartnerDance => DuoChannelConfig {
                coupling_k: 6.5,
                breakaway_force_n: 130.0,
                min_torso_separation_m: 0.42,
                ..DuoChannelConfig::default()
            },
            DuoInteractionKind::Grapple => DuoChannelConfig {
                coupling_k: 8.5,
                breakaway_force_n: 280.0,
                min_torso_separation_m: 0.36,
                ..DuoChannelConfig::default()
            },
        };
        Self::new(kind, cfg)
    }

    #[must_use]
    pub const fn kind(&self) -> DuoInteractionKind {
        self.kind
    }

    #[must_use]
    pub const fn is_active(&self) -> bool {
        self.active
    }

    /// Resets internal oscillator and breakaway state for a new interaction.
    pub fn reset(&mut self, kind: DuoInteractionKind) {
        self.kind = kind;
        self.initialized = false;
        self.phase_a = 0.0;
        self.phase_b = 0.0;
        self.last_in_phase_a = 0.0;
        self.last_in_phase_b = 0.0;
        self.broken_away = false;
        self.blend_weight = 1.0;
        self.active = true;
    }

    /// Advances the coupled oscillator, contact solver, torso separation, and
    /// breakaway state machine by `dt_s` seconds with zero heap allocation.
    pub fn step(&mut self, a: &DuoAgentState, b: &DuoAgentState, dt_s: f32) -> DuoSyncOutput {
        let dt = sanitize_finite_clamped(dt_s, 0.0, 0.0, 0.1);
        let a_pos = sanitize_vec3(a.root_pos, Vec3::ZERO);
        let b_pos = sanitize_vec3(b.root_pos, Vec3::Z);
        let a_vel = sanitize_vec3(a.velocity, Vec3::ZERO);
        let b_vel = sanitize_vec3(b.velocity, Vec3::ZERO);
        let a_yaw = sanitize_finite(a.root_yaw, 0.0);
        let b_yaw = sanitize_finite(b.root_yaw, PI);
        let in_phase_a = wrap_neg_pi_to_pi(a.phase_rad);
        let in_phase_b = wrap_neg_pi_to_pi(b.phase_rad);
        let h_a = sanitize_finite_clamped(a.height_m, REF_HEIGHT_M, MIN_HEIGHT_M, MAX_HEIGHT_M);
        let h_b = sanitize_finite_clamped(b.height_m, REF_HEIGHT_M, MIN_HEIGHT_M, MAX_HEIGHT_M);
        let m_a = sanitize_finite_clamped(a.mass_kg, 75.0, MIN_MASS_KG, MAX_MASS_KG);
        let m_b = sanitize_finite_clamped(b.mass_kg, 75.0, MIN_MASS_KG, MAX_MASS_KG);

        // --- 1. Kuramoto mutual phase-coupling oscillator ---
        if !self.initialized {
            self.phase_a = in_phase_a;
            self.phase_b = in_phase_b;
            self.initialized = true;
        } else {
            if wrap_neg_pi_to_pi(in_phase_a - self.last_in_phase_a).abs() > 0.5 {
                self.phase_a = in_phase_a;
            }
            if wrap_neg_pi_to_pi(in_phase_b - self.last_in_phase_b).abs() > 0.5 {
                self.phase_b = in_phase_b;
            }
        }
        self.last_in_phase_a = in_phase_a;
        self.last_in_phase_b = in_phase_b;

        let omega = self.config.natural_omega_rad_s;
        let k = self.config.coupling_k;
        if dt > 0.0 {
            let diff = wrap_neg_pi_to_pi(self.phase_b - self.phase_a);
            let abs_diff = diff.abs();
            // Break the exact antipodal saddle (diff == PI) where sin(PI) == 0.
            let sin_term = if abs_diff > PI - 0.05 {
                diff.signum() * diff.sin().abs().max(0.15)
            } else {
                diff.sin()
            };
            // Clamp the pairwise correction so discrete steps never overshoot zero.
            let max_half_step = abs_diff / (2.0 * dt);
            let coupling = (k * sin_term).clamp(-max_half_step, max_half_step);
            self.phase_a = wrap_neg_pi_to_pi(self.phase_a + (omega + coupling) * dt);
            self.phase_b = wrap_neg_pi_to_pi(self.phase_b + (omega - coupling) * dt);
        }
        let phase_error_rad = wrap_neg_pi_to_pi(self.phase_b - self.phase_a).abs();

        // --- 2. Horizontal axis & mass/height-weighted torso separation ---
        let delta_xz = (b_pos - a_pos).with_y(0.0);
        let horiz_dist = delta_xz.length();
        let fallback_fwd = (yaw_quat(a_yaw) * Vec3::Z).with_y(0.0).normalize_or(Vec3::Z);
        let axis = if horiz_dist > 1e-4 {
            delta_xz / horiz_dist
        } else {
            fallback_fwd
        };
        // In Y-up (+X left, +Z forward): Y x forward = left, forward x Y = right.
        let left_axis = Vec3::Y.cross(axis).normalize_or(Vec3::X);
        let right_axis = -left_axis;

        let h_sum = h_a + h_b;
        let avg_h = 0.5 * h_sum;
        let m_sum = m_a + m_b;
        let a_inv_mass_share = m_b / m_sum;
        let b_inv_mass_share = m_a / m_sum;

        let min_sep = self.config.min_torso_separation_m * (h_sum / REF_COMBINED_HEIGHT_M);
        let (a_root_correction, b_root_correction) = if horiz_dist < min_sep {
            let pen = min_sep - horiz_dist;
            (
                -axis * (pen * a_inv_mass_share),
                axis * (pen * b_inv_mass_share),
            )
        } else {
            (Vec3::ZERO, Vec3::ZERO)
        };

        // --- 3. Pull force estimation & graceful breakaway hysteresis ---
        let max_comfort_dist = match self.kind {
            DuoInteractionKind::SharedCarry => self.config.carry_beam_len_m + 0.05,
            _ => 0.55 * avg_h,
        };
        let stretch_m = (horiz_dist - max_comfort_dist).max(0.0);
        let vel_sep = (b_vel - a_vel).dot(axis).max(0.0);
        let stiffness = if self.kind == DuoInteractionKind::Grapple {
            1.5
        } else {
            1.0
        };
        let total_pull_n =
            (stretch_m * STRETCH_STIFFNESS_N_M + vel_sep * VEL_SEPARATION_DAMPING_N_S_M) * stiffness;

        let release_requested = a.requesting_release || b.requesting_release;
        let relock_threshold = self.config.breakaway_force_n * self.config.breakaway_hysteresis;

        if release_requested || total_pull_n > self.config.breakaway_force_n {
            self.broken_away = true;
        } else if self.broken_away && total_pull_n < relock_threshold {
            self.broken_away = false;
        }

        let fade_delta = self.config.fade_rate_per_s * dt;
        if self.broken_away {
            self.blend_weight = (self.blend_weight - fade_delta).max(0.0);
            if self.blend_weight <= 1e-4 {
                self.blend_weight = 0.0;
            }
        } else {
            self.blend_weight = (self.blend_weight + fade_delta).min(1.0);
        }
        self.active = self.blend_weight > 0.0;
        let locked = !self.broken_away;
        let separation_m = if locked { 0.0 } else { stretch_m };

        // --- 4. Mass- & height-weighted shared world contacts ---
        let a_shoulder_y = a_pos.y + SHOULDER_FROM_HIPS_RATIO * h_a;
        let b_shoulder_y = b_pos.y + SHOULDER_FROM_HIPS_RATIO * h_b;
        let mid_xz = a_pos.lerp(b_pos, 0.5).with_y(0.0);
        let avg_shoulder_y = 0.5 * (a_shoulder_y + b_shoulder_y);
        let _ = b_yaw; // Reserved for orientation-sensitive extensions; sanitized above.

        let make_contact = |world_pos: Vec3| DuoContactPoint {
            world_pos,
            a_pull_n: total_pull_n,
            b_pull_n: total_pull_n,
            separation_m,
            locked,
        };

        let mean_phase =
            wrap_neg_pi_to_pi(self.phase_a + 0.5 * wrap_neg_pi_to_pi(self.phase_b - self.phase_a));
        let contacts = match self.kind {
            DuoInteractionKind::Handshake => {
                let y = avg_shoulder_y - 0.10 * avg_h + 0.025 * avg_h * mean_phase.sin();
                let pos = mid_xz + Vec3::Y * y;
                [Some(make_contact(pos)), None]
            }
            DuoInteractionKind::ObjectHandoff => {
                let y = avg_shoulder_y - 0.12 * avg_h;
                let lat = 0.065 * avg_h;
                let c0 = mid_xz + left_axis * lat + Vec3::Y * y;
                let c1 = mid_xz + right_axis * lat + Vec3::Y * y;
                [Some(make_contact(c0)), Some(make_contact(c1))]
            }
            DuoInteractionKind::SharedCarry => {
                let beam_y = avg_shoulder_y - 0.18 * avg_h;
                let half_beam = 0.5 * self.config.carry_beam_len_m;
                let center = mid_xz + Vec3::Y * beam_y;
                let c0 = center - axis * half_beam;
                let c1 = center + axis * half_beam;
                [Some(make_contact(c0)), Some(make_contact(c1))]
            }
            DuoInteractionKind::HelpUp => {
                // Pull arc biased toward the heavier agent along the body axis.
                let a_weight = m_a / m_sum;
                let b_weight = m_b / m_sum;
                let anchor_xz = (a_pos * a_weight + b_pos * b_weight).with_y(0.0);
                let base_y = a_shoulder_y * a_weight + b_shoulder_y * b_weight;
                let arc_lift = 0.05 * avg_h * (0.5 + 0.5 * mean_phase.sin());
                let pos = anchor_xz + Vec3::Y * (base_y - 0.08 * avg_h + arc_lift);
                [Some(make_contact(pos)), None]
            }
            DuoInteractionKind::PartnerDance => {
                let lat_clasp = SHOULDER_SIDE_RATIO * avg_h + 0.06 * avg_h;
                let lat_frame = SHOULDER_SIDE_RATIO * avg_h * 0.75;
                let c0 = mid_xz + left_axis * lat_clasp + Vec3::Y * (avg_shoulder_y - 0.04 * avg_h);
                let c1 = mid_xz
                    + right_axis * lat_frame
                    + Vec3::Y * (avg_shoulder_y - 0.02 * avg_h);
                [Some(make_contact(c0)), Some(make_contact(c1))]
            }
            DuoInteractionKind::Grapple => {
                let lat = SHOULDER_SIDE_RATIO * avg_h * 0.90;
                let y = avg_shoulder_y - 0.05 * avg_h;
                let c0 = mid_xz + left_axis * lat + Vec3::Y * y;
                let c1 = mid_xz + right_axis * lat + Vec3::Y * y;
                [Some(make_contact(c0)), Some(make_contact(c1))]
            }
        };

        DuoSyncOutput {
            a_phase_rad: self.phase_a,
            b_phase_rad: self.phase_b,
            phase_error_rad,
            a_root_correction,
            b_root_correction,
            contacts,
            active: self.active,
            blend_weight: self.blend_weight,
        }
    }
}

/// Applies two-bone arm IK on both skeletons to meet the synchronized world
/// contacts emitted in `sync`.
///
/// Missing arm joints or degenerate/inactive states are skipped safely without
/// panicking. Returns `[a_max_err_m, b_max_err_m]` measured after re-running
/// forward kinematics on each character.
#[allow(clippy::too_many_arguments)]
pub fn apply_duo_arm_ik(
    sk_a: &Skeleton,
    rot_a: &mut [Quat],
    g_a: &mut Globals,
    root_a: Vec3,
    sk_b: &Skeleton,
    rot_b: &mut [Quat],
    g_b: &mut Globals,
    root_b: Vec3,
    kind: DuoInteractionKind,
    sync: &DuoSyncOutput,
) -> [f32; 2] {
    if !sync.active || sync.blend_weight <= 0.0 {
        return [0.0, 0.0];
    }
    let w = sanitize_finite_clamped(sync.blend_weight, 0.0, 0.0, 1.0);
    if w <= 0.0 {
        return [0.0, 0.0];
    }

    let safe_root_a = sanitize_vec3(root_a, Vec3::ZERO);
    let safe_root_b = sanitize_vec3(root_b, Vec3::ZERO);

    let (a_left_goal, a_right_goal, b_left_goal, b_right_goal) = match kind {
        DuoInteractionKind::Handshake | DuoInteractionKind::HelpUp => {
            let c0 = sync.contacts[0].map(|c| c.world_pos);
            (None, c0, None, c0)
        }
        DuoInteractionKind::ObjectHandoff
        | DuoInteractionKind::PartnerDance
        | DuoInteractionKind::Grapple => {
            let c0 = sync.contacts[0].map(|c| c.world_pos);
            let c1 = sync.contacts[1].map(|c| c.world_pos);
            (c0, c1, c1, c0)
        }
        DuoInteractionKind::SharedCarry => {
            let c0 = sync.contacts[0].map(|c| c.world_pos);
            let c1 = sync.contacts[1].map(|c| c.world_pos);
            let carry_axis = c0
                .zip(c1)
                .map(|(p0, p1)| (p1 - p0).with_y(0.0))
                .filter(|d| d.length_squared() > 1e-8)
                .unwrap_or_else(|| (safe_root_b - safe_root_a).with_y(0.0))
                .normalize_or(Vec3::Z);
            // In Y-up (+X left, +Z forward): Y x forward = left; B faces opposite A.
            let left_offset =
                Vec3::Y.cross(carry_axis).normalize_or(Vec3::X) * SHARED_CARRY_HANDLE_HALF_WIDTH_M;
            (
                c0.map(|p| p + left_offset),
                c0.map(|p| p - left_offset),
                c1.map(|p| p - left_offset),
                c1.map(|p| p + left_offset),
            )
        }
    };

    let err_a = solve_agent_arms(
        sk_a,
        rot_a,
        g_a,
        safe_root_a,
        a_left_goal,
        a_right_goal,
        w,
    );
    let err_b = solve_agent_arms(
        sk_b,
        rot_b,
        g_b,
        safe_root_b,
        b_left_goal,
        b_right_goal,
        w,
    );
    [err_a, err_b]
}

const LEFT_ARM: [&str; 3] = ["LeftArm", "LeftUpperArm", "humerus.L"];
const LEFT_FORE: [&str; 4] = ["LeftForeArm", "LeftForearm", "LeftLowerArm", "radius.L"];
const LEFT_HAND: [&str; 3] = ["LeftHand", "LeftWrist", "hand.L"];

const RIGHT_ARM: [&str; 3] = ["RightArm", "RightUpperArm", "humerus.R"];
const RIGHT_FORE: [&str; 4] = ["RightForeArm", "RightForearm", "RightLowerArm", "radius.R"];
const RIGHT_HAND: [&str; 3] = ["RightHand", "RightWrist", "hand.R"];

fn solve_agent_arms(
    sk: &Skeleton,
    rot: &mut [Quat],
    g: &mut Globals,
    root: Vec3,
    left_goal: Option<Vec3>,
    right_goal: Option<Vec3>,
    weight: f32,
) -> f32 {
    if sk.is_empty() || rot.len() < sk.len() {
        return 0.0;
    }
    sk.fk(root, rot, g);

    let mut targets: [(Option<[usize; 3]>, Option<Vec3>, f32); 2] = [
        (None, None, 1.0),
        (None, None, -1.0),
    ];

    if let Some(goal) = left_goal.filter(|v| v.is_finite())
        && let (Some(a), Some(b), Some(c)) = (
            sk.find(&LEFT_ARM),
            sk.find(&LEFT_FORE),
            sk.find(&LEFT_HAND),
        )
    {
        targets[0].0 = Some([a, b, c]);
        targets[0].1 = Some(g.pos[c].lerp(goal, weight));
    }
    if let Some(goal) = right_goal.filter(|v| v.is_finite())
        && let (Some(a), Some(b), Some(c)) = (
            sk.find(&RIGHT_ARM),
            sk.find(&RIGHT_FORE),
            sk.find(&RIGHT_HAND),
        )
    {
        targets[1].0 = Some([a, b, c]);
        targets[1].1 = Some(g.pos[c].lerp(goal, weight));
    }

    let mut solved_any = false;
    for (joints_opt, target_opt, side_sign) in targets {
        let (Some([a, b, c]), Some(target)) = (joints_opt, target_opt) else {
            continue;
        };
        if a >= sk.len() || b >= sk.len() || c >= sk.len() {
            continue;
        }
        if sk.offsets[b].length() < 1e-4 || sk.offsets[c].length() < 1e-4 {
            continue;
        }
        let ref_rot = sk.parents[a]
            .and_then(|p| g.rot.get(p).copied())
            .unwrap_or_else(|| g.rot.first().copied().unwrap_or(Quat::IDENTITY));
        let pole = ref_rot * Vec3::new(0.45 * side_sign, -0.55, -0.70);

        ik::limb(sk, g, [a, b, c], target, pole);
        write_back_local(sk, rot, g, a);
        write_back_local(sk, rot, g, b);
        solved_any = true;
    }

    if !solved_any {
        return 0.0;
    }

    sk.fk(root, rot, g);
    let mut max_err = 0.0_f32;
    for (joints_opt, target_opt, _) in targets {
        if let (Some([_, _, c]), Some(target)) = (joints_opt, target_opt)
            && c < g.pos.len()
        {
            max_err = max_err.max((g.pos[c] - target).length());
        }
    }
    max_err
}

fn write_back_local(sk: &Skeleton, rot: &mut [Quat], g: &Globals, j: usize) {
    let local = match sk.parents[j] {
        Some(p) if p < g.rot.len() => g.rot[p].inverse() * g.rot[j],
        _ => g.rot[j],
    };
    rot[j] = if local.length_squared() > 1e-12 && local.is_finite() {
        local.normalize()
    } else {
        Quat::IDENTITY
    };
}

fn wrap_neg_pi_to_pi(a: f32) -> f32 {
    if !a.is_finite() {
        return 0.0;
    }
    let w = wrap_pi(a);
    if w <= -PI { PI } else { w }
}

fn sanitize_finite(v: f32, fallback: f32) -> f32 {
    if v.is_finite() { v } else { fallback }
}

fn sanitize_finite_clamped(v: f32, fallback: f32, min: f32, max: f32) -> f32 {
    sanitize_finite(v, fallback).clamp(min, max)
}

fn sanitize_vec3(v: Vec3, fallback: Vec3) -> Vec3 {
    if v.is_finite() { v } else { fallback }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::own;

    fn facing_pair(dist_m: f32, h_a: f32, h_b: f32, m_a: f32, m_b: f32) -> (DuoAgentState, DuoAgentState) {
        let half = 0.5 * dist_m;
        let a = DuoAgentState {
            root_pos: Vec3::new(0.0, 0.96 * (h_a / REF_HEIGHT_M), -half),
            root_yaw: 0.0,
            velocity: Vec3::ZERO,
            phase_rad: 0.0,
            height_m: h_a,
            mass_kg: m_a,
            requesting_release: false,
        };
        let b = DuoAgentState {
            root_pos: Vec3::new(0.0, 0.96 * (h_b / REF_HEIGHT_M), half),
            root_yaw: PI,
            velocity: Vec3::ZERO,
            phase_rad: 0.0,
            height_m: h_b,
            mass_kg: m_b,
            requesting_release: false,
        };
        (a, b)
    }

    fn posed_skeleton(height_m: f32, yaw: f32) -> (Skeleton, Vec<Quat>, Globals) {
        let sk = own::skeleton().scaled(height_m / REF_HEIGHT_M);
        let mut rot = vec![Quat::IDENTITY; sk.len()];
        rot[0] = yaw_quat(yaw);
        let g = Globals::default();
        (sk, rot, g)
    }

    #[test]
    fn all_kinds_produce_valid_finite_contacts_and_expected_counts() {
        let (a, b) = facing_pair(0.75, 1.75, 1.75, 75.0, 75.0);
        for kind in DuoInteractionKind::ALL {
            let mut ch = DuoInstinctChannel::for_kind(kind);
            let out = ch.step(&a, &b, 1.0 / 60.0);
            assert!(out.active, "{kind:?} should start active");
            assert!(out.phase_error_rad.is_finite());
            assert!(out.a_root_correction.is_finite());
            assert!(out.b_root_correction.is_finite());
            let count = out.contacts.iter().filter(|c| c.is_some()).count();
            assert_eq!(count, kind.contact_count(), "contact count mismatch for {kind:?}");
            for c in out.contacts.into_iter().flatten() {
                assert!(c.world_pos.is_finite());
                assert!(c.a_pull_n.is_finite() && c.a_pull_n >= 0.0);
                assert!(c.b_pull_n.is_finite() && c.b_pull_n >= 0.0);
                assert!(c.separation_m.is_finite() && c.separation_m >= 0.0);
                assert!(c.locked);
            }
        }
    }

    #[test]
    fn shared_carry_contacts_match_beam_length() {
        let beam_len = 1.10;
        let mut ch = DuoInstinctChannel::new(
            DuoInteractionKind::SharedCarry,
            DuoChannelConfig {
                carry_beam_len_m: beam_len,
                ..DuoChannelConfig::default()
            },
        );
        let (a, b) = facing_pair(1.10, 1.75, 1.75, 75.0, 75.0);
        let out = ch.step(&a, &b, 1.0 / 60.0);
        let c0 = out.contacts[0].expect("carry contact 0");
        let c1 = out.contacts[1].expect("carry contact 1");
        assert!((c0.world_pos.distance(c1.world_pos) - beam_len).abs() < 1e-4);
    }

    #[test]
    fn shared_carry_arm_ik_separates_left_and_right_handles() {
        let (a, b) = facing_pair(1.10, 1.75, 1.75, 75.0, 75.0);
        let (sk_a, mut rot_a, mut g_a) = posed_skeleton(1.75, a.root_yaw);
        let (sk_b, mut rot_b, mut g_b) = posed_skeleton(1.75, b.root_yaw);

        let mut ch = DuoInstinctChannel::for_kind(DuoInteractionKind::SharedCarry);
        let sync = ch.step(&a, &b, 1.0 / 60.0);
        let c0 = sync.contacts[0].expect("carry contact 0").world_pos;
        let c1 = sync.contacts[1].expect("carry contact 1").world_pos;

        let [err_a, err_b] = apply_duo_arm_ik(
            &sk_a,
            &mut rot_a,
            &mut g_a,
            a.root_pos,
            &sk_b,
            &mut rot_b,
            &mut g_b,
            b.root_pos,
            DuoInteractionKind::SharedCarry,
            &sync,
        );
        assert!(err_a < 0.003, "agent A carry IK residual too large: {err_a}");
        assert!(err_b < 0.003, "agent B carry IK residual too large: {err_b}");

        let left_a = sk_a.find(&["LeftHand"]).expect("LeftHand A");
        let right_a = sk_a.find(&["RightHand"]).expect("RightHand A");
        let left_b = sk_b.find(&["LeftHand"]).expect("LeftHand B");
        let right_b = sk_b.find(&["RightHand"]).expect("RightHand B");
        let expected_span = 2.0 * SHARED_CARRY_HANDLE_HALF_WIDTH_M;
        assert!((g_a.pos[left_a].distance(g_a.pos[right_a]) - expected_span).abs() < 0.003);
        assert!((g_b.pos[left_b].distance(g_b.pos[right_b]) - expected_span).abs() < 0.003);
        assert!(g_a.pos[left_a].x > g_a.pos[right_a].x, "A arms crossed");
        assert!(g_b.pos[left_b].x < g_b.pos[right_b].x, "B arms crossed");
        assert!(g_a.pos[left_a].lerp(g_a.pos[right_a], 0.5).distance(c0) < 0.003);
        assert!(g_b.pos[left_b].lerp(g_b.pos[right_b], 0.5).distance(c1) < 0.003);
    }

    #[test]
    fn kuramoto_mean_phase_has_zero_discontinuity_across_pi() {
        let (mut a, mut b) = facing_pair(0.75, 1.75, 1.75, 75.0, 75.0);
        let avg_h = 1.75_f32;
        let base_y = a.root_pos.y + SHOULDER_FROM_HIPS_RATIO * avg_h - 0.10 * avg_h;

        // Symmetric straddle around ±PI: circular mean is PI (sin = 0), not 0.
        a.phase_rad = PI - 0.05;
        b.phase_rad = -PI + 0.05;
        let mut ch_sym = DuoInstinctChannel::for_kind(DuoInteractionKind::Handshake);
        let s_sym = ch_sym.step(&a, &b, 0.0);
        let y_sym = s_sym.contacts[0].expect("c0").world_pos.y;
        assert!((y_sym - base_y).abs() < 1e-5, "unexpected midpoint height: {y_sym} vs {base_y}");

        // Asymmetric straddle: circular mean is -PI + 0.03 (sin < 0), not +0.03 (sin > 0).
        a.phase_rad = PI - 0.02;
        b.phase_rad = -PI + 0.08;
        let mut ch_asym = DuoInstinctChannel::for_kind(DuoInteractionKind::Handshake);
        let y_asym = ch_asym.step(&a, &b, 0.0).contacts[0].expect("c0").world_pos.y;

        let mut a_ref = a;
        let mut b_ref = b;
        a_ref.phase_rad = -PI + 0.03;
        b_ref.phase_rad = -PI + 0.03;
        let mut ch_ref = DuoInstinctChannel::for_kind(DuoInteractionKind::Handshake);
        let y_ref = ch_ref.step(&a_ref, &b_ref, 0.0).contacts[0].expect("c0").world_pos.y;
        assert!((y_asym - y_ref).abs() < 1e-4, "circular mean mismatch: {y_asym} vs {y_ref}");

        // Same check for HelpUp arc lift across the ±PI seam.
        let mut ch_help = DuoInstinctChannel::for_kind(DuoInteractionKind::HelpUp);
        let y_help_asym = ch_help.step(&a, &b, 0.0).contacts[0].expect("c0").world_pos.y;
        let mut ch_help_ref = DuoInstinctChannel::for_kind(DuoInteractionKind::HelpUp);
        let y_help_ref = ch_help_ref
            .step(&a_ref, &b_ref, 0.0)
            .contacts[0]
            .expect("c0")
            .world_pos
            .y;
        assert!(
            (y_help_asym - y_help_ref).abs() < 1e-4,
            "HelpUp circular mean mismatch: {y_help_asym} vs {y_help_ref}"
        );

        // Smooth evolution while stepping a locked pair across ±PI.
        a.phase_rad = PI - 0.05;
        b.phase_rad = -PI + 0.05;
        let dt = 1.0 / 60.0;
        let max_dy = 0.025 * avg_h * DuoChannelConfig::default().natural_omega_rad_s * dt + 1e-4;
        let mut prev_y = y_sym;
        for _ in 0..20 {
            let y = ch_sym.step(&a, &b, dt).contacts[0].expect("c0").world_pos.y;
            assert!((y - prev_y).abs() <= max_dy, "phase jump across ±PI: {prev_y} -> {y}");
            prev_y = y;
        }
    }

    #[test]
    fn kuramoto_converges_monotonically_from_pi() {
        let (mut a, mut b) = facing_pair(0.75, 1.75, 1.75, 75.0, 75.0);
        a.phase_rad = 0.0;
        b.phase_rad = PI;

        let mut ch = DuoInstinctChannel::new(
            DuoInteractionKind::PartnerDance,
            DuoChannelConfig {
                coupling_k: 5.0,
                natural_omega_rad_s: PI,
                ..DuoChannelConfig::default()
            },
        );

        let mut prev_err = PI + 1e-4;
        let mut final_err = PI;
        for _ in 0..120 {
            let out = ch.step(&a, &b, 1.0 / 60.0);
            assert!(out.a_phase_rad > -PI && out.a_phase_rad <= PI);
            assert!(out.b_phase_rad > -PI && out.b_phase_rad <= PI);
            assert!(
                out.phase_error_rad <= prev_err + 1e-5,
                "phase error increased: {} > {}",
                out.phase_error_rad,
                prev_err
            );
            prev_err = out.phase_error_rad;
            final_err = out.phase_error_rad;
        }
        assert!(final_err < 0.05, "expected convergence < 0.05 rad, got {final_err}");
    }

    #[test]
    fn mismatched_heights_achieve_sub_3mm_ik_lock_and_zero_penetration() {
        let h_a = 1.58;
        let h_b = 1.92;
        let (a, b) = facing_pair(0.68, h_a, h_b, 58.0, 92.0);
        let (sk_a, mut rot_a, mut g_a) = posed_skeleton(h_a, a.root_yaw);
        let (sk_b, mut rot_b, mut g_b) = posed_skeleton(h_b, b.root_yaw);

        let mut ch = DuoInstinctChannel::for_kind(DuoInteractionKind::Handshake);
        let sync = ch.step(&a, &b, 1.0 / 60.0);
        assert_eq!(sync.a_root_correction, Vec3::ZERO);
        assert_eq!(sync.b_root_correction, Vec3::ZERO);

        let [err_a, err_b] = apply_duo_arm_ik(
            &sk_a,
            &mut rot_a,
            &mut g_a,
            a.root_pos,
            &sk_b,
            &mut rot_b,
            &mut g_b,
            b.root_pos,
            DuoInteractionKind::Handshake,
            &sync,
        );
        assert!(err_a < 0.003, "agent A hand residual too large: {err_a}");
        assert!(err_b < 0.003, "agent B hand residual too large: {err_b}");

        let right_a = sk_a.find(&["RightHand"]).expect("RightHand A");
        let right_b = sk_b.find(&["RightHand"]).expect("RightHand B");
        let contact_gap = g_a.pos[right_a].distance(g_b.pos[right_b]);
        assert!(contact_gap < 0.003, "hand-to-hand gap too large: {contact_gap}");

        // Force penetration and verify combined torso separation is fully resolved.
        let (close_a, close_b) = facing_pair(0.18, h_a, h_b, 58.0, 92.0);
        let close_sync = ch.step(&close_a, &close_b, 1.0 / 60.0);
        let resolved_dist = ((close_b.root_pos + close_sync.b_root_correction)
            - (close_a.root_pos + close_sync.a_root_correction))
            .with_y(0.0)
            .length();
        assert!(resolved_dist >= 0.48 - 1e-4, "torso penetration remained: {resolved_dist}");
    }

    #[test]
    fn mass_weighted_root_correction_shifts_lighter_agent_more() {
        let (a, b) = facing_pair(0.20, 1.75, 1.75, 50.0, 100.0);
        let mut ch = DuoInstinctChannel::for_kind(DuoInteractionKind::Handshake);
        let out = ch.step(&a, &b, 1.0 / 60.0);
        let mag_a = out.a_root_correction.length();
        let mag_b = out.b_root_correction.length();
        assert!(mag_a > mag_b * 1.9 && mag_a < mag_b * 2.1, "mag_a={mag_a}, mag_b={mag_b}");
    }

    #[test]
    fn breakaway_hysteresis_prevents_chatter() {
        let cfg = DuoChannelConfig {
            breakaway_force_n: 100.0,
            breakaway_hysteresis: 0.6, // Re-lock below 60 N.
            fade_rate_per_s: 10.0,
            ..DuoChannelConfig::default()
        };
        let mut ch = DuoInstinctChannel::new(DuoInteractionKind::Handshake, cfg);

        // Engage normally.
        let (mut a, mut b) = facing_pair(0.75, 1.75, 1.75, 75.0, 75.0);
        let s0 = ch.step(&a, &b, 1.0 / 60.0);
        assert!(s0.active && s0.contacts[0].expect("c0").locked);

        // Exceed breakaway threshold via separating velocity (2.5 * 60 = 150 N).
        b.velocity = Vec3::Z * 2.5;
        let s1 = ch.step(&a, &b, 1.0 / 60.0);
        assert!(!s1.contacts[0].expect("c0").locked);
        assert!(s1.blend_weight < s0.blend_weight);

        // Drop force into the hysteresis dead-band (~78 N, between 60 N and 100 N).
        b.velocity = Vec3::Z * 1.3;
        let s2 = ch.step(&a, &b, 1.0 / 60.0);
        assert!(!s2.contacts[0].expect("c0").locked, "should not chatter back on in dead-band");
        assert!(s2.blend_weight < s1.blend_weight);

        // Drop force well below re-lock threshold (~0 N).
        a.velocity = Vec3::ZERO;
        b.velocity = Vec3::ZERO;
        let s3 = ch.step(&a, &b, 1.0 / 60.0);
        assert!(s3.contacts[0].expect("c0").locked, "should re-lock below hysteresis threshold");
        assert!(s3.blend_weight > s2.blend_weight);
        assert!(s3.active);
    }

    #[test]
    fn requesting_release_fades_smoothly_to_inactive() {
        let mut ch = DuoInstinctChannel::for_kind(DuoInteractionKind::ObjectHandoff);
        let (mut a, b) = facing_pair(0.72, 1.75, 1.75, 75.0, 75.0);
        let s0 = ch.step(&a, &b, 1.0 / 60.0);
        assert!(s0.active && s0.blend_weight == 1.0);

        a.requesting_release = true;
        let mut prev = s0.blend_weight;
        let mut saw_mid_fade = false;
        for _ in 0..30 {
            let s = ch.step(&a, &b, 1.0 / 60.0);
            assert!(s.blend_weight <= prev + 1e-6);
            if s.blend_weight > 0.0 && s.blend_weight < 1.0 {
                saw_mid_fade = true;
            }
            prev = s.blend_weight;
        }
        assert!(saw_mid_fade, "release should fade smoothly rather than snap");
        assert!(!ch.is_active());
        assert_eq!(prev, 0.0);
    }

    #[test]
    fn deterministic_repeatability_across_identical_runs() {
        let run = || {
            let mut ch = DuoInstinctChannel::for_kind(DuoInteractionKind::Grapple);
            let (mut a, mut b) = facing_pair(0.65, 1.68, 1.84, 68.0, 86.0);
            a.phase_rad = 0.25;
            b.phase_rad = -1.7;
            let mut last = ch.step(&a, &b, 1.0 / 60.0);
            for i in 0..45 {
                b.velocity = Vec3::Z * (0.2 * (i as f32 * 0.2).sin());
                last = ch.step(&a, &b, 1.0 / 60.0);
            }
            last
        };
        assert_eq!(run(), run());
    }

    #[test]
    fn non_finite_and_zero_mass_inputs_sanitize_cleanly() {
        let mut ch = DuoInstinctChannel::new(
            DuoInteractionKind::Handshake,
            DuoChannelConfig {
                coupling_k: f32::NAN,
                natural_omega_rad_s: f32::INFINITY,
                min_torso_separation_m: f32::NEG_INFINITY,
                breakaway_force_n: f32::NAN,
                breakaway_hysteresis: 5.0,
                fade_rate_per_s: -3.0,
                carry_beam_len_m: f32::NAN,
            },
        );
        let a = DuoAgentState {
            root_pos: Vec3::new(f32::NAN, f32::INFINITY, 0.0),
            root_yaw: f32::NAN,
            velocity: Vec3::splat(f32::INFINITY),
            phase_rad: f32::NAN,
            height_m: f32::NAN,
            mass_kg: 0.0,
            requesting_release: false,
        };
        let b = DuoAgentState {
            root_pos: Vec3::new(0.0, 0.0, f32::NEG_INFINITY),
            root_yaw: f32::INFINITY,
            velocity: Vec3::splat(f32::NAN),
            phase_rad: f32::INFINITY,
            height_m: 0.0,
            mass_kg: -10.0,
            requesting_release: false,
        };
        let out = ch.step(&a, &b, f32::NAN);
        assert!(out.a_phase_rad.is_finite());
        assert!(out.b_phase_rad.is_finite());
        assert!(out.phase_error_rad.is_finite());
        assert!(out.a_root_correction.is_finite());
        assert!(out.b_root_correction.is_finite());
        assert!(out.blend_weight.is_finite());
        for c in out.contacts.into_iter().flatten() {
            assert!(c.world_pos.is_finite());
            assert!(c.a_pull_n.is_finite());
            assert!(c.b_pull_n.is_finite());
            assert!(c.separation_m.is_finite());
        }
    }

    #[test]
    fn apply_duo_arm_ik_handles_missing_joints_without_panicking() {
        let empty = Skeleton {
            names: vec!["Hips".into()],
            parents: vec![None],
            offsets: vec![Vec3::ZERO],
        };
        let mut rot_a = vec![Quat::IDENTITY];
        let mut rot_b = vec![Quat::IDENTITY];
        let mut g_a = Globals::default();
        let mut g_b = Globals::default();
        let (a, b) = facing_pair(0.75, 1.75, 1.75, 75.0, 75.0);
        let mut ch = DuoInstinctChannel::for_kind(DuoInteractionKind::Handshake);
        let sync = ch.step(&a, &b, 1.0 / 60.0);
        let errs = apply_duo_arm_ik(
            &empty,
            &mut rot_a,
            &mut g_a,
            Vec3::ZERO,
            &empty,
            &mut rot_b,
            &mut g_b,
            Vec3::Z,
            DuoInteractionKind::Handshake,
            &sync,
        );
        assert_eq!(errs, [0.0, 0.0]);
    }
}
