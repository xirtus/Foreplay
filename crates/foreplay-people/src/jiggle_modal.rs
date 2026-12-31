// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Reduced-order anatomical modal `Jiggle` (`K = 24` soft modes + `2` `Hang` breast springs).
//!
//! Instead of stepping `18,439` coupled vertices 4 times per frame (~2 GB DRAM/frame for 100
//! people), every soft region (left/right `Neck`, `Shoulders`, `Chest`, `Belly`, `UpperBack`,
//! `LowerBack`, `UpperArms`, `Forearms`, `Hips`, `Thighs`, `Calves`, `Face`) is integrated as
//! one 3-DoF nonlinear damped spring using the EXACT same constants and `1/240 s` substepping
//! as [`crate::Jiggle`], derived directly from each person's `fat`, `muscle`, `loose`, `support`,
//! and `tension` fields. Breasts reuse the exact same 2 `Hang` springs.
//!
//! - Modal state per person: `24 × 64 B + 2 × 48 B ≈ 1.6 KB` (`160 KB` for 100 people — fits in L2!).
//! - Reconstruct per vertex (GPU or CPU): top-2 smooth blended modes + scalar amplitude weight
//!   + `breath_field` + breast `Hang::swing` (`48 B/v` total GPU DRAM — ~25× less than full-vertex!).

use crate::basis::Basis;
use crate::body_layers::SoftTissueProfile;
use crate::jiggle::{
    CREEP, CREEP_TIME, DAMPING, FAT, FAT_REACH, GRAVITY, HANG_DAMPING, HARDEST, Hang, Jiggle,
    JiggleControls, JiggleDrive, MUSCLE, MUSCLE_REACH, PRESS, SKIN_STOP, SLACK_REACH, SLACK_SOFT,
    SLIDE, TENSED, TENSED_AT, TENSED_DAMPING, TICK, TRAIL_STIFF,
};
use crate::living::regions;
use crate::person::Person;
use crate::soft_tissue_gpu::vertex_soft_tissue_scales;
use bevy_math::{Mat3A, Quat, Vec3A};
use foreplay_anatomy::pose::Affine;
use foreplay_skin::SkinRegion;

/// Number of anatomical soft modes per person (12 regions × Left/Right).
pub const MODAL_COUNT: usize = 24;

/// Maps `(SkinRegion, left_side)` to one of `0..MODAL_COUNT`, or `None` for rigid parts.
pub(crate) fn region_to_mode(r: SkinRegion, left: bool) -> Option<usize> {
    let base = match r {
        SkinRegion::Scalp | SkinRegion::Forehead | SkinRegion::Hands | SkinRegion::Feet => return None,
        SkinRegion::Face => 0,
        SkinRegion::Neck => 1,
        SkinRegion::Shoulders => 2,
        SkinRegion::Chest => 3,
        SkinRegion::Belly => 4,
        SkinRegion::UpperBack => 5,
        SkinRegion::LowerBack => 6,
        SkinRegion::UpperArms => 7,
        SkinRegion::Forearms => 8,
        SkinRegion::Hips => 9,
        SkinRegion::Thighs | SkinRegion::Knees => 10,
        SkinRegion::Calves => 11,
    };
    Some(base * 2 + usize::from(!left))
}

fn turn(m: &Affine) -> Mat3A {
    let c = |k: usize| Vec3A::new(m[0][k], m[1][k], m[2][k]);
    Mat3A::from_cols(c(0), c(1), c(2))
}

fn held(v: Vec3A, most: f32) -> Vec3A {
    v.clamp_length_max(most.max(1e-6))
}

#[derive(Clone, Debug)]
pub(crate) struct SoftMode {
    /// Representative anchor vertex (thickest vertex inside the mode — e.g. navel for belly).
    pub(crate) anchor: u32,
    /// Fat-weighted average material properties of this mode.
    pub(crate) fat: f32,
    pub(crate) muscle: f32,
    pub(crate) loose: f32,
    pub(crate) support: f32,
    pub(crate) active: bool,
    /// Soft-tissue regional multipliers projected onto this mode (`1.0` = neutral).
    pub(crate) freq_scale: f32,
    pub(crate) damp_scale: f32,
    pub(crate) hang_scale: f32,
    /// Vertices belonging to this mode (for fast weighted `support`/`tension` reduction).
    pub(crate) members: Vec<(u32, f32)>,
    /// Persistent spring state.
    pub(crate) off: Vec3A,
    pub(crate) vel: Vec3A,
    pub(crate) pace: Vec3A,
    pub(crate) creep: Vec3A,
    pub(crate) last: Vec3A,
    pub(crate) speed: Vec3A,
}

impl Default for SoftMode {
    fn default() -> Self {
        Self {
            anchor: 0,
            fat: 0.0,
            muscle: 0.0,
            loose: 0.0,
            support: 0.0,
            active: false,
            freq_scale: 1.0,
            damp_scale: 1.0,
            hang_scale: 1.0,
            members: Vec::new(),
            off: Vec3A::ZERO,
            vel: Vec3A::ZERO,
            pace: Vec3A::ZERO,
            creep: Vec3A::ZERO,
            last: Vec3A::ZERO,
            speed: Vec3A::ZERO,
        }
    }
}

impl SoftMode {
    fn stiffness(&self, slack_ctrl: f32, firmness: f32, tension: f32, support: f32) -> f32 {
        let slack = slack_ctrl * self.loose;
        let give = self.fat * self.fat / FAT
            + self.muscle * self.muscle / (MUSCLE * (1.0 + TENSED * tension.clamp(0.0, 1.0)));
        let own = std::f32::consts::FRAC_PI_2.powi(2) / give.max(1e-6);
        let fs = if self.freq_scale.is_finite() {
            self.freq_scale.clamp(0.45, 2.2)
        } else {
            1.0
        };
        own * (1.0 + support) / (1.0 + SLACK_SOFT * slack) * firmness.max(0.05).powi(2) * (fs * fs)
    }

    fn damping(&self, tension: f32) -> f32 {
        let f = self.fat * self.fat / FAT;
        let m = self.muscle * self.muscle / MUSCLE;
        let base = DAMPING
            + (TENSED_DAMPING - DAMPING) * (tension / TENSED_AT).clamp(0.0, 1.0) * m
                / (f + m).max(1e-9);
        let ds = if self.damp_scale.is_finite() {
            self.damp_scale.clamp(0.35, 2.5)
        } else {
            1.0
        };
        (base * ds).clamp(0.05, 2.5)
    }

    fn reach(&self, slack_ctrl: f32, tension: f32) -> f32 {
        let slack = slack_ctrl * self.loose;
        let muscle = MUSCLE_REACH * self.muscle * (1.0 - 0.8 * tension.clamp(0.0, 1.0));
        let hs = if self.hang_scale.is_finite() {
            self.hang_scale.clamp(0.35, 2.5)
        } else {
            1.0
        };
        ((FAT_REACH * self.fat + muscle) * (1.0 + SLACK_REACH * slack) + 1e-4) * hs
    }
}

/// Top-2 mode binding per vertex, precomputed once per person.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct VertBind {
    pub(crate) m0: u8,
    pub(crate) m1: u8,
    /// Weight of `m0` (weight of `m1` is `1.0 - w0`), normalized.
    pub(crate) w0: f32,
    /// Local compliance scale relative to the mode's representative give, so thin bony spots
    /// stay near zero while thick belly/hips/thighs hit full `Jiggle` amplitude.
    pub(crate) amp: f32,
}

/// Reduced-order modal `Jiggle` solver (`24` anatomical soft modes + `2` `Hang` breast springs).
#[derive(Clone, Debug)]
pub struct ModalJiggle {
    pub controls: JiggleControls,
    pub(crate) modes: [SoftMode; MODAL_COUNT],
    pub(crate) hangs: [Hang; 2],
    pub(crate) hang_freq_scale: [f32; 2],
    pub(crate) hang_damp_scale: [f32; 2],
    pub(crate) hang_sag_scale: [f32; 2],
    pub(crate) binds: Vec<VertBind>,
    pub(crate) normals: Vec<Vec3A>,
    pub(crate) breath: Vec<f32>,
    pub(crate) rides: Vec<([u16; 4], [f32; 4])>,
    pub(crate) stand: Vec<Vec3A>,
    pub(crate) support: Vec<f32>,
    pub(crate) fat: Vec<f32>,
    pub(crate) left: f32,
    pub(crate) started: bool,
    pub(crate) hang_pace: [Vec3A; 2],
    pub(crate) hang_speed: [Vec3A; 2],
    pub(crate) hang_last: [Vec3A; 2],
    last_out: Vec<[f32; 3]>,
    last_skin: Vec<Vec3A>,
}

impl ModalJiggle {
    /// Derives the `24` anatomical soft modes directly from an existing [`Jiggle`] on `person`.
    /// Zero extra lean-body build required!
    #[must_use]
    pub fn from_jiggle(person: &Person, j: &Jiggle) -> Self {
        let basis = Basis::builtin();
        let rest = &person.body.rest_positions;
        let n = rest.len();
        let place = regions(basis);

        // Build smooth 24-channel mode membership over the mesh graph (rigid parts stay 0).
        let mut weights = vec![[0.0f32; MODAL_COUNT]; n];
        let mut rigid = vec![false; n];
        for i in 0..n {
            let left = rest[i][0] >= 0.0;
            if let Some(m) = region_to_mode(place[i], left) {
                weights[i][m] = 1.0;
            } else {
                rigid[i] = true;
            }
        }
        // Smooth across 1-ring neighbours to eliminate seams between anatomical zones.
        let mut next_w = vec![[0.0f32; MODAL_COUNT]; n];
        for _ in 0..4 {
            for i in 0..n {
                if rigid[i] {
                    next_w[i] = [0.0; MODAL_COUNT];
                    continue;
                }
                let near = &j.beside[j.from[i] as usize..j.from[i + 1] as usize];
                let inv_deg = 1.0 / near.len().max(1) as f32;
                let mut acc = [0.0f32; MODAL_COUNT];
                for &(nb, _) in near {
                    let nw = &weights[nb as usize];
                    for m in 0..MODAL_COUNT {
                        acc[m] += nw[m];
                    }
                }
                for m in 0..MODAL_COUNT {
                    next_w[i][m] = 0.5 * weights[i][m] + 0.5 * acc[m] * inv_deg;
                }
            }
            std::mem::swap(&mut weights, &mut next_w);
        }

        // Build each mode's material properties weighted by `give(v) = f^2/FAT + m^2/MUSCLE`.
        let give_of = |i: usize| j.fat[i] * j.fat[i] / FAT + j.muscle[i] * j.muscle[i] / MUSCLE;
        let mut modes: [SoftMode; MODAL_COUNT] = std::array::from_fn(|_| SoftMode::default());
        for m in 0..MODAL_COUNT {
            let mut wsum = 0.0f32;
            let mut fsum = 0.0f32;
            let mut msum = 0.0f32;
            let mut lsum = 0.0f32;
            let mut ssum = 0.0f32;
            let mut best_score = -1.0f32;
            let mut anchor = 0u32;
            let mut members = Vec::new();
            for i in 0..n {
                let wm = weights[i][m];
                if wm < 0.05 {
                    continue;
                }
                let g = give_of(i).max(1e-8);
                let pw = wm * g;
                wsum += pw;
                fsum += j.fat[i] * pw;
                msum += j.muscle[i] * pw;
                lsum += j.loose[i] * pw;
                ssum += j.support[i] * pw;
                if pw > best_score {
                    best_score = pw;
                    anchor = i as u32;
                }
                members.push((i as u32, wm));
            }
            if wsum > 1e-8 {
                modes[m] = SoftMode {
                    anchor,
                    fat: fsum / wsum,
                    muscle: msum / wsum,
                    loose: lsum / wsum,
                    support: ssum / wsum,
                    active: true,
                    members,
                    ..SoftMode::default()
                };
            }
        }

        // Precompute top-2 vertex bindings & local compliance amplitude scale.
        let mode_give: [f32; MODAL_COUNT] = std::array::from_fn(|m| {
            let md = &modes[m];
            (md.fat * md.fat / FAT + md.muscle * md.muscle / MUSCLE).max(1e-7)
        });
        let mut binds = vec![VertBind::default(); n];
        for i in 0..n {
            if rigid[i] {
                continue;
            }
            let w = &weights[i];
            let (mut m0, mut v0) = (0usize, 0.0f32);
            let (mut m1, mut v1) = (0usize, 0.0f32);
            for m in 0..MODAL_COUNT {
                if !modes[m].active {
                    continue;
                }
                let wm = w[m];
                if wm > v0 {
                    m1 = m0;
                    v1 = v0;
                    m0 = m;
                    v0 = wm;
                } else if wm > v1 {
                    m1 = m;
                    v1 = wm;
                }
            }
            let sum = v0 + v1;
            if sum > 1e-5 {
                let w0 = v0 / sum;
                let g_eff = (w0 * mode_give[m0] + (1.0 - w0) * mode_give[m1]).max(1e-7);
                let g_v = give_of(i);
                // Ratio of local static compliance to mode representative compliance.
                // Clamped to 1.65 so thin boundary vertices don't blow up and fat cores hit full amplitude.
                let amp = (g_v / g_eff).clamp(0.0, 1.65) * sum.min(1.0);
                binds[i] = VertBind { m0: m0 as u8, m1: m1 as u8, w0, amp };
            }
        }

        Self {
            controls: j.controls,
            modes,
            hangs: j.hangs.clone(),
            hang_freq_scale: [1.0; 2],
            hang_damp_scale: [1.0; 2],
            hang_sag_scale: [1.0; 2],
            binds,
            normals: j.normals.clone(),
            breath: j.breath.clone(),
            rides: j.rides.clone(),
            stand: j.stand.clone(),
            support: j.support.clone(),
            fat: j.fat.clone(),
            left: j.left,
            started: false,
            hang_pace: [Vec3A::ZERO; 2],
            hang_speed: [Vec3A::ZERO; 2],
            hang_last: [Vec3A::ZERO; 2],
            last_out: vec![[0.0; 3]; n],
            last_skin: vec![Vec3A::ZERO; n],
        }
    }

    /// Fat under each vertex, metres (same as [`Jiggle::fat`]).
    #[must_use]
    pub fn fat(&self) -> &[f32] {
        &self.fat
    }

    /// Dominant mode's natural frequency at `vertex`, Hz.
    #[must_use]
    pub fn frequency(&self, vertex: usize) -> f32 {
        let b = self.binds[vertex];
        let m = &self.modes[b.m0 as usize];
        if !m.active {
            return 0.0;
        }
        let s = m.stiffness(self.controls.slack.clamp(0.0, 2.0), self.controls.firmness, 0.0, m.support);
        s.sqrt() / std::f32::consts::TAU
    }

    /// Natural frequency (Hz) of all `MODAL_COUNT` modes at rest tension (`0.0` for inactive modes).
    #[must_use]
    pub fn modal_frequencies_hz(&self) -> Vec<f32> {
        let slack_ctrl = self.controls.slack.clamp(0.0, 2.0);
        let firm = self.controls.firmness;
        self.modes
            .iter()
            .map(|m| {
                if !m.active {
                    0.0
                } else {
                    m.stiffness(slack_ctrl, firm, 0.0, m.support).sqrt() / std::f32::consts::TAU
                }
            })
            .collect()
    }

    /// Damping ratio of all `MODAL_COUNT` modes at rest tension (`0.0` for inactive modes).
    #[must_use]
    pub fn modal_damping_ratios(&self) -> Vec<f32> {
        self.modes
            .iter()
            .map(|m| if !m.active { 0.0 } else { m.damping(0.0) })
            .collect()
    }

    /// Applies regional soft-tissue biomechanics to every active anatomical mode
    /// and breast `Hang` spring via energy-weighted projections of
    /// [`vertex_soft_tissue_scales`].
    ///
    /// Idempotent: calling again replaces the previous multipliers cleanly.
    /// [`ModalJiggle::from_jiggle`] retains exact `1.0` defaults unless called.
    pub fn apply_soft_tissue_profile(&mut self, profile: &SoftTissueProfile) {
        let scales = vertex_soft_tissue_scales(profile);
        for m in &mut self.modes {
            if !m.active || m.members.is_empty() {
                m.freq_scale = 1.0;
                m.damp_scale = 1.0;
                m.hang_scale = 1.0;
                continue;
            }
            let (mut fsum, mut dsum, mut hsum, mut wsum) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for &(vi, wm) in &m.members {
                let i = vi as usize;
                if i >= scales.freq_scale.len() {
                    continue;
                }
                let energy = wm * self.binds[i].amp.max(1e-4);
                fsum += energy * scales.freq_scale[i];
                dsum += energy * scales.damp_scale[i];
                hsum += energy * scales.hang_scale[i];
                wsum += energy;
            }
            if wsum > 1e-8 {
                m.freq_scale = (fsum / wsum).clamp(0.45, 2.2);
                m.damp_scale = (dsum / wsum).clamp(0.35, 2.5);
                m.hang_scale = (hsum / wsum).clamp(0.25, 2.5);
            } else {
                m.freq_scale = 1.0;
                m.damp_scale = 1.0;
                m.hang_scale = 1.0;
            }
        }
        for (hi, h) in self.hangs.iter().enumerate() {
            if h.share.is_empty() {
                self.hang_freq_scale[hi] = 1.0;
                self.hang_damp_scale[hi] = 1.0;
                self.hang_sag_scale[hi] = 1.0;
                continue;
            }
            let (mut fsum, mut dsum, mut hsum, mut wsum) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for &(vi, w) in &h.share {
                let i = vi as usize;
                if i >= scales.freq_scale.len() {
                    continue;
                }
                let energy = w.max(0.0);
                fsum += energy * scales.freq_scale[i];
                dsum += energy * scales.damp_scale[i];
                hsum += energy * scales.hang_scale[i];
                wsum += energy;
            }
            if wsum > 1e-8 {
                self.hang_freq_scale[hi] = (fsum / wsum).clamp(0.45, 2.2);
                self.hang_damp_scale[hi] = (dsum / wsum).clamp(0.35, 2.5);
                self.hang_sag_scale[hi] = (hsum / wsum).clamp(0.25, 2.5);
            } else {
                self.hang_freq_scale[hi] = 1.0;
                self.hang_damp_scale[hi] = 1.0;
                self.hang_sag_scale[hi] = 1.0;
            }
        }
    }

    /// Tight clothes support (equivalent to [`Jiggle::wear`]).
    pub fn wear(&mut self, cover: &[f32], hold: f32) {
        let h = hold.max(0.0);
        for (s, c) in self.support.iter_mut().zip(cover) {
            *s = if *c > 0.0 { h } else { 0.0 };
        }
        for m in &mut self.modes {
            if !m.active {
                continue;
            }
            let (mut sw, mut wt) = (0.0f32, 0.0f32);
            for &(vi, w) in &m.members {
                sw += self.support[vi as usize] * w;
                wt += w;
            }
            m.support = sw / wt.max(1e-6);
        }
    }

    /// Starts over settled (equivalent to [`Jiggle::reset`]).
    pub fn reset(&mut self) {
        self.started = false;
    }

    /// Synchronizes full-solver positional history from reduced-rate LOD frames
    /// so returning to `Hero240Hz` never mistakes ordinary motion for a teleport
    /// or computes stale breast velocity.
    pub(crate) fn sync_lod_history(&mut self, last_skin: &[Vec3A]) {
        if self.last_skin.len() != last_skin.len() {
            self.last_skin.resize(last_skin.len(), Vec3A::ZERO);
        }
        self.last_skin.copy_from_slice(last_skin);
        for (hi, h) in self.hangs.iter().enumerate() {
            if h.share.is_empty() {
                continue;
            }
            let (mut at, mut wt) = (Vec3A::ZERO, 0.0f32);
            for &(vi, k) in &h.share {
                at += last_skin[vi as usize] * k;
                wt += k;
            }
            self.hang_last[hi] = at / wt.max(1e-6);
            self.hang_speed[hi] = Vec3A::ZERO;
            self.hang_pace[hi] = Vec3A::ZERO;
        }
    }

    /// Steps the `24` soft modes + `2` `Hang` springs at exact `240 Hz` and reconstructs all vertices.
    pub fn step(&mut self, mats: &[Affine], skin: &[[f32; 3]], drive: &JiggleDrive, dt: f32) -> &[[f32; 3]] {
        let n = self.fat.len();
        assert_eq!(skin.len(), n, "skin of another body");
        let turns: Vec<Mat3A> = mats.iter().map(turn).collect();
        let tilt: Vec<Vec3A> = turns.iter().zip(&self.stand).map(|(t, s)| GRAVITY - *t * *s).collect();
        let air = self.controls.breath * drive.motion.breath;
        let slack_ctrl = self.controls.slack.clamp(0.0, 2.0);
        let firm = self.controls.firmness.max(0.05);
        let even = 1.0 - (-TICK / self.controls.even.max(1e-6)).exp();
        let back = 1.0 - (-dt / CREEP_TIME).exp();

        let ride_out_pull = |vi: usize| {
            let (bs, ws) = self.rides[vi];
            let (mut o, mut p, mut u) = (Vec3A::ZERO, Vec3A::ZERO, Vec3A::ZERO);
            for k in 0..4 {
                let w = ws[k];
                if w > 0.0 {
                    let b = bs[k] as usize;
                    o += turns[b] * self.normals[vi] * w;
                    u += turns[b] * Vec3A::Y * w;
                    p += tilt[b] * w;
                }
            }
            (o.normalize_or(Vec3A::Y), p, u.normalize_or(Vec3A::Y))
        };

        // Check cut using Belly/Chest anchors (same 60 m/s threshold as full Jiggle).
        let a0 = self.modes[8].anchor as usize; // Belly L
        let a1 = self.modes[20].anchor as usize; // Thigh L
        let far0 = (Vec3A::from_array(skin[a0]) - self.last_skin[a0]).length();
        let far1 = (Vec3A::from_array(skin[a1]) - self.last_skin[a1]).length();
        let cut = !self.started || !(1e-6..=0.25).contains(&dt) || far0.min(far1) > 60.0 * dt;

        // Per-mode anchor kinematics + tension average (O(N) only when `tension` is `Some`).
        let mut mode_goal = [Vec3A::ZERO; MODAL_COUNT];
        let mut mode_out = [Vec3A::Y; MODAL_COUNT];
        let mut mode_pull = [Vec3A::ZERO; MODAL_COUNT];
        let mut mode_tense = [0.0f32; MODAL_COUNT];
        for (mi, m) in self.modes.iter().enumerate() {
            if !m.active {
                continue;
            }
            let vi = m.anchor as usize;
            let (on, pl, _) = ride_out_pull(vi);
            let hs = if m.hang_scale.is_finite() {
                m.hang_scale.clamp(0.25, 2.5)
            } else {
                1.0
            };
            mode_goal[mi] = Vec3A::from_array(skin[vi]) + on * (self.breath[vi] * air);
            mode_out[mi] = on;
            mode_pull[mi] = pl * hs;
            if let Some(t) = drive.tension {
                let (mut ts, mut wt) = (0.0f32, 0.0f32);
                for &(idx, w) in &m.members {
                    ts += t.get(idx as usize).copied().unwrap_or(0.0) * w;
                    wt += w;
                }
                mode_tense[mi] = ts / wt.max(1e-6);
            }
        }

        // Collect exact breast mean kinematics from ONLY the ~300 share vertices per breast.
        let hang_firm = (firm * firm) / (1.0 + 0.5 * SLACK_SOFT * slack_ctrl);
        let hang_kin = self.hangs.each_ref().map(|h| {
            if h.share.is_empty() {
                return (Vec3A::ZERO, Vec3A::ZERO, Vec3A::Y, Vec3A::Z, hang_firm);
            }
            let (mut at, mut pl, mut up, mut ou, mut sup, mut wt) =
                (Vec3A::ZERO, Vec3A::ZERO, Vec3A::ZERO, Vec3A::ZERO, 0.0f32, 0.0f32);
            for &(vi, k) in &h.share {
                let i = vi as usize;
                let (on, p, u) = ride_out_pull(i);
                let g = Vec3A::from_array(skin[i]) + on * (self.breath[i] * air);
                at += g * k;
                pl += p * k;
                up += u * k;
                ou += on * k;
                sup += self.support[i] * k;
                wt += k;
            }
            let inv = 1.0 / wt.max(1e-6);
            (at * inv, pl * inv, (up * inv).normalize_or(Vec3A::Y), (ou * inv).normalize_or(Vec3A::Z), hang_firm * (1.0 + sup * inv))
        });

        if cut {
            if !self.started || dt != 0.0 {
                for (mi, m) in self.modes.iter_mut().enumerate() {
                    if !m.active {
                        continue;
                    }
                    let k = m.stiffness(slack_ctrl, firm, mode_tense[mi], m.support);
                    let r = m.reach(slack_ctrl, mode_tense[mi]);
                    m.off = held(mode_pull[mi] / k, r);
                    m.creep = m.off * (CREEP * slack_ctrl * m.loose);
                    (m.vel, m.speed, m.pace) = (Vec3A::ZERO, Vec3A::ZERO, Vec3A::ZERO);
                    m.last = mode_goal[mi];
                }
                for (hi, h) in self.hangs.iter_mut().enumerate() {
                    if !h.share.is_empty() {
                        let (at, pl, _, _, _) = hang_kin[hi];
                        let h_fs = self.hang_freq_scale[hi].clamp(0.45, 2.2);
                        let h_hs = self.hang_sag_scale[hi].clamp(0.25, 2.5);
                        let k = h.stiffness() * h_fs * h_fs;
                        h.off = held(pl * h_hs / k, h.depth * h_hs.clamp(0.35, 2.5));
                        h.vel = Vec3A::ZERO;
                        (h.trail, h.trail_vel) = (Vec3A::ZERO, Vec3A::ZERO);
                        (self.hang_pace[hi], self.hang_speed[hi], self.hang_last[hi]) = (Vec3A::ZERO, Vec3A::ZERO, at);
                    }
                }
                (self.left, self.started) = (0.0, true);
            }
        } else {
            let mut mode_speed = [Vec3A::ZERO; MODAL_COUNT];
            for (mi, m) in self.modes.iter().enumerate() {
                if m.active {
                    mode_speed[mi] = (mode_goal[mi] - m.last) / dt;
                }
            }
            let h_s0 = self.hang_speed;
            let h_s1 = [0, 1].map(|hi| {
                if self.hangs[hi].share.is_empty() {
                    Vec3A::ZERO
                } else {
                    (hang_kin[hi].0 - self.hang_last[hi]) / dt
                }
            });
            // Exact 240 Hz modal substep loop (entirely in registers — ZERO DRAM spills!).
            let mut at = TICK - self.left;
            while at <= dt + 1e-7 {
                let s = (at / dt).min(1.0);
                for hi in 0..2 {
                    let h = &mut self.hangs[hi];
                    if !h.share.is_empty() {
                        let (_, pl, up, out, hf) = hang_kin[hi];
                        let h_fs = self.hang_freq_scale[hi].clamp(0.45, 2.2);
                        let h_ds = self.hang_damp_scale[hi].clamp(0.35, 2.5);
                        let h_hs = self.hang_sag_scale[hi].clamp(0.25, 2.5);
                        let scaled_pl = pl * h_hs;
                        let pace = self.hang_pace[hi]
                            + held((h_s0[hi].lerp(h_s1[hi], s) - self.hang_pace[hi]) * even, HARDEST * TICK);
                        let kick = self.hang_pace[hi] - pace;
                        self.hang_pace[hi] = pace;
                        let k = h.stiffness() * hf * h_fs * h_fs;
                        let reach = 1.4 * h.depth * h_hs.clamp(0.35, 2.5);
                        let u = h.off;
                        let tight = k * (0.8 + 2.0 * (u.length() / reach).powi(2));
                        let low = u.dot(up).min(0.0) * (SKIN_STOP - 1.0) * tight;
                        let inward = u.dot(out).min(0.0) * (PRESS - 1.0) * tight;
                        let hd = (HANG_DAMPING * h_ds).clamp(0.05, 2.5);
                        let c = 2.0 * hd * k.sqrt();
                        let force = scaled_pl - u * tight - up * low - out * inward;
                        let was = h.vel;
                        h.vel = (h.vel + kick + force * TICK) / (1.0 + c * TICK + PRESS * tight * TICK * TICK);
                        h.off = held(u + h.vel * TICK, reach);
                        let kt = k * TRAIL_STIFF;
                        let ct = 2.0 * hd * kt.sqrt();
                        let ftr = scaled_pl - h.trail * kt;
                        h.trail_vel = (h.trail_vel + kick - (h.vel - was) + ftr * TICK)
                            / (1.0 + ct * TICK + kt * TICK * TICK);
                        h.trail = held(h.trail + h.trail_vel * TICK, 0.4 * reach);
                    }
                }
                for (mi, m) in self.modes.iter_mut().enumerate() {
                    if !m.active {
                        continue;
                    }
                    let pace = m.pace + held((m.speed.lerp(mode_speed[mi], s) - m.pace) * even, HARDEST * TICK);
                    let kick = m.pace - pace;
                    m.pace = pace;
                    let k0 = m.stiffness(slack_ctrl, firm, mode_tense[mi], m.support);
                    let d = m.damping(mode_tense[mi]);
                    let reach = m.reach(slack_ctrl, mode_tense[mi]);
                    let u = m.off;
                    let k = k0 * (1.0 + 2.0 * (u.length() / reach).powi(2));
                    let c = 2.0 * d * k0.sqrt();
                    let out_n = mode_out[mi];
                    let lift = out_n * out_n.dot(u) * (PRESS - 1.0) * k;
                    let force = mode_pull[mi] - u * k - lift;
                    let mut v = (m.vel + kick + force * TICK) / (1.0 + c * TICK + PRESS * k * TICK * TICK);
                    let mut next_u = u + v * TICK;
                    let kept = held(next_u, reach);
                    if kept != next_u {
                        v = (kept - u) / TICK;
                        next_u = kept;
                    }
                    m.vel = v;
                    m.off = next_u;
                }
                at += TICK;
            }
            self.left = dt - (at - TICK);
            for hi in 0..2 {
                if !self.hangs[hi].share.is_empty() {
                    self.hang_speed[hi] = h_s1[hi];
                    self.hang_last[hi] = hang_kin[hi].0;
                }
            }
            for (mi, m) in self.modes.iter_mut().enumerate() {
                if !m.active {
                    continue;
                }
                m.speed = mode_speed[mi];
                m.last = mode_goal[mi];
                m.creep = m.creep.lerp(m.off * (CREEP * slack_ctrl * m.loose), back);
            }
        }

        // Precompute each mode's instantaneous extrapolated offset once (24 Vec3As!).
        let mode_disp: [Vec3A; MODAL_COUNT] = std::array::from_fn(|mi| {
            let m = &self.modes[mi];
            if m.active {
                m.off + m.creep + m.vel * self.left
            } else {
                Vec3A::ZERO
            }
        });

        // Reconstruct all vertices in ONE linear pass (zero CSR neighbour gathers!).
        for i in 0..n {
            let (out_n, _, _) = ride_out_pull(i);
            let g = Vec3A::from_array(skin[i]) + out_n * (self.breath[i] * air);
            self.last_skin[i] = g;
            let b = self.binds[i];
            let d = (mode_disp[b.m0 as usize] * b.w0 + mode_disp[b.m1 as usize] * (1.0 - b.w0)) * b.amp;
            self.last_out[i] = (g + d * self.controls.amount).to_array();
        }

        // Apply exact breast Hang::swing only to the ~4% breast vertices.
        for h in &self.hangs {
            if h.share.is_empty() {
                continue;
            }
            let (mut o_sum, mut a_sum, mut wt) = (Vec3A::ZERO, Vec3A::ZERO, 0.0f32);
            for &(vi, k) in &h.share {
                let i = vi as usize;
                let (on, _, _) = ride_out_pull(i);
                o_sum += on * k;
                a_sum += self.last_skin[i] * k;
                wt += k;
            }
            let inv = 1.0 / wt.max(1e-6);
            let long = h.depth + 0.03;
            let axis = (o_sum * inv).normalize_or(Vec3A::Z);
            let root = a_sum * inv - axis * long;
            let off = h.off + h.vel * self.left;
            let slide = off * SLIDE;
            let tip = axis * long + off - slide;
            let trail = h.trail + h.trail_vel * self.left;
            let stretch = (tip.length() / long).clamp(0.6, 1.6);
            let turn = Quat::from_rotation_arc(axis.into(), tip.normalize_or(axis).into());
            for &(vi, k) in &h.share {
                let i = vi as usize;
                let r = self.last_skin[i] - root;
                let along = axis * axis.dot(r);
                let front = (axis.dot(r) / long).clamp(0.0, 1.0);
                let swing = turn * (along * stretch + (r - along) / stretch.sqrt()) - r;
                let add = (slide + swing + trail * (front * front)) * k * self.controls.amount;
                let p = Vec3A::from_array(self.last_out[i]) + add;
                self.last_out[i] = p.to_array();
            }
        }
        &self.last_out
    }

    /// How far each vertex is from the skin on the bones, metres.
    #[must_use]
    pub fn offsets(&self) -> Vec<[f32; 3]> {
        self.last_out
            .iter()
            .zip(&self.last_skin)
            .map(|(o, l)| (Vec3A::from_array(*o) - *l).to_array())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::body_layers::{BodyArchetype, BodyLayers};
    use crate::motion::Motion;
    use crate::muscles::VoluntaryFlex;
    use crate::person::PersonRecipe;

    #[test]
    fn soft_tissue_profile_scales_modal_hz_and_hang_monotonically() {
        let person = Person::new(&PersonRecipe::woman(9, 1.68, 66.0)).expect("person");
        let jiggle = Jiggle::new(&person).expect("jiggle");

        let raw = ModalJiggle::from_jiggle(&person, &jiggle);
        let relaxed_p =
            SoftTissueProfile::compute(&BodyLayers::NONE, &VoluntaryFlex::RELAXED, 0.22);
        let sprinter_p = SoftTissueProfile::compute(
            &BodyArchetype::AthleticSprinter.layers(),
            &VoluntaryFlex::DOUBLE_BICEPS,
            0.12,
        );
        let curvy_p = SoftTissueProfile::compute(
            &BodyArchetype::PlusCurvy.layers(),
            &VoluntaryFlex::RELAXED,
            0.36,
        );

        let mut m_rel = ModalJiggle::from_jiggle(&person, &jiggle);
        let mut m_spr = ModalJiggle::from_jiggle(&person, &jiggle);
        let mut m_curvy = ModalJiggle::from_jiggle(&person, &jiggle);
        m_rel.apply_soft_tissue_profile(&relaxed_p);
        m_spr.apply_soft_tissue_profile(&sprinter_p);
        m_curvy.apply_soft_tissue_profile(&curvy_p);

        let f_raw = raw.modal_frequencies_hz();
        let f_rel = m_rel.modal_frequencies_hz();
        let f_spr = m_spr.modal_frequencies_hz();
        let f_curvy = m_curvy.modal_frequencies_hz();
        let d_spr = m_spr.modal_damping_ratios();
        let d_curvy = m_curvy.modal_damping_ratios();
        assert_eq!(f_rel.len(), MODAL_COUNT);
        assert_eq!(d_spr.len(), MODAL_COUNT);

        for mi in 0..MODAL_COUNT {
            if !raw.modes[mi].active {
                assert_eq!(f_rel[mi], 0.0);
                continue;
            }
            assert!(
                (f_raw[mi] - f_rel[mi]).abs() < 1e-4,
                "mode {mi} neutral profile drifted from from_jiggle: {} vs {}",
                f_raw[mi],
                f_rel[mi]
            );
            assert!(d_spr[mi].is_finite() && d_spr[mi] > 0.0);
            assert!(d_curvy[mi].is_finite() && d_curvy[mi] > 0.0);
            assert!(f_spr[mi] >= f_rel[mi], "mode {mi}: sprinter Hz < relaxed");
            assert!(f_curvy[mi] <= f_spr[mi], "mode {mi}: curvy Hz > sprinter");
        }

        // Tilt by 90 degrees around X so gravity produces strong static hang offsets.
        let pose = Motion::Idle.pose(&person.anatomy, 0.0);
        let idle_mats = person.bone_matrices(&pose).expect("bone matrices");
        let tilted_mats: Vec<Affine> = idle_mats
            .iter()
            .map(|m| [m[0], [-m[2][0], -m[2][1], -m[2][2], -m[2][3]], m[1]])
            .collect();
        let tilted_skin = person.skin(&tilted_mats);
        m_rel.step(&tilted_mats, &tilted_skin, &JiggleDrive::default(), 0.0);
        m_spr.step(&tilted_mats, &tilted_skin, &JiggleDrive::default(), 0.0);
        m_curvy.step(&tilted_mats, &tilted_skin, &JiggleDrive::default(), 0.0);

        // Chest, Belly, UpperArms, Hips, Thighs, Calves (L and R).
        for mi in [6, 7, 8, 9, 14, 15, 18, 19, 20, 21, 22, 23] {
            assert!(m_rel.modes[mi].active, "expected mode {mi} active");
            assert!(
                f_spr[mi] > f_rel[mi],
                "mode {mi}: sprinter+DOUBLE_BICEPS Hz {} <= relaxed {}",
                f_spr[mi],
                f_rel[mi]
            );
            assert!(
                f_curvy[mi] < f_spr[mi],
                "mode {mi}: curvy Hz {} >= sprinter {}",
                f_curvy[mi],
                f_spr[mi]
            );
            assert!(
                m_spr.modes[mi].hang_scale < m_rel.modes[mi].hang_scale,
                "mode {mi}: sprinter hang_scale {} >= relaxed {}",
                m_spr.modes[mi].hang_scale,
                m_rel.modes[mi].hang_scale
            );
            assert!(
                m_curvy.modes[mi].hang_scale > m_spr.modes[mi].hang_scale,
                "mode {mi}: curvy hang_scale {} <= sprinter {}",
                m_curvy.modes[mi].hang_scale,
                m_spr.modes[mi].hang_scale
            );
            let off_spr = m_spr.modes[mi].off.length();
            let off_rel = m_rel.modes[mi].off.length();
            let off_curvy = m_curvy.modes[mi].off.length();
            assert!(
                off_spr < off_rel && off_curvy > off_spr,
                "mode {mi}: hang offsets spr={off_spr:.5} rel={off_rel:.5} curvy={off_curvy:.5}"
            );
        }
    }
}
