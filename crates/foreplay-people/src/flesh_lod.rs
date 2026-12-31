// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Distance & velocity LOD scheduler and reduced-rate stepper for crowd [`ModalJiggle`] (Moonshot M4).
//!
//! Tiers:
//! - [`LodTier::Hero240Hz`]: `< 15 m` and active (`|v| >= 0.05 m/s`) — exact `240 Hz` + `Hang` breast springs.
//! - [`LodTier::Mid60HzNoHang`]: `15..=25 m` or slow (`|v| < 0.05 m/s`) — `60 Hz` single implicit step,
//!   no per-frame `Hang` spring ticks (cached static gravity sag preserves silhouette without pop).
//! - [`LodTier::SleepSkip`]: `> 25 m` and slow (`|v| < 0.05 m/s`) sleeps after settling; `> 40 m` updates
//!   every 2nd frame staggered across the crowd (`30 Hz`, no `Hang`).
//!
//! Hysteresis bands and a frame cooldown prevent popping when a person hovers near a boundary.

use crate::jiggle::{
    CREEP, CREEP_TIME, DAMPING, FAT, FAT_REACH, GRAVITY, HARDEST, JiggleDrive, MUSCLE,
    MUSCLE_REACH, PRESS, SLACK_REACH, SLACK_SOFT, SLIDE, TENSED, TENSED_AT, TENSED_DAMPING, TICK,
};
use crate::jiggle_modal::{MODAL_COUNT, ModalJiggle, SoftMode};
use bevy_math::{Mat3A, Quat, Vec3A};
use foreplay_anatomy::pose::Affine;

/// Simulation tier assigned to one crowd member for the current frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LodTier {
    /// Full `240 Hz` substepping plus `Hang` breast springs.
    Hero240Hz,
    /// Single `60 Hz` implicit modal step without per-frame `Hang` spring stepping.
    Mid60HzNoHang,
    /// Settled slow people sleep (`0 Hz`); people beyond `far_dist_m` step every 2nd frame (`30 Hz`).
    SleepSkip,
}

/// Thresholds, hysteresis margins, and cooldown controlling LOD transitions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FleshLodConfig {
    /// Distance below which an active person uses [`LodTier::Hero240Hz`], metres.
    pub hero_dist_m: f32,
    /// Distance beyond which a slow person enters [`LodTier::SleepSkip`], metres.
    pub mid_dist_m: f32,
    /// Distance beyond which any person updates only every 2nd frame, metres.
    pub far_dist_m: f32,
    /// Speed threshold separating slow/idle from active, m/s.
    pub slow_speed_mps: f32,
    /// Inward hysteresis margin when upgrading tiers, metres.
    pub dist_hysteresis_m: f32,
    /// Upward speed hysteresis margin when waking/upgrading, m/s.
    pub speed_hysteresis_mps: f32,
    /// Minimum frames spent in a tier before switching tiers again.
    pub cooldown_frames: u32,
}

impl Default for FleshLodConfig {
    fn default() -> Self {
        Self {
            hero_dist_m: 15.0,
            mid_dist_m: 25.0,
            far_dist_m: 40.0,
            slow_speed_mps: 0.05,
            dist_hysteresis_m: 1.5,
            speed_hysteresis_mps: 0.02,
            cooldown_frames: 6,
        }
    }
}

/// Per-person camera distance and horizontal/root speed for LOD scheduling.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FleshLodInput {
    pub distance_m: f32,
    pub speed_mps: f32,
}

/// Persistent hysteresis state for one crowd member.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FleshLodState {
    pub tier: LodTier,
    pub frames_in_tier: u32,
    pub settled_sleep: bool,
}

impl Default for FleshLodState {
    fn default() -> Self {
        Self::new(LodTier::Hero240Hz)
    }
}

impl FleshLodState {
    #[must_use]
    pub const fn new(tier: LodTier) -> Self {
        Self { tier, frames_in_tier: 0, settled_sleep: false }
    }
}

/// Per-frame execution plan produced by [`plan_person`] or [`plan_crowd`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FleshLodPlan {
    pub tier: LodTier,
    pub tick_hz: f32,
    pub run_hang: bool,
    pub step_this_frame: bool,
}

/// Computes the LOD plan for one crowd member, updating hysteresis/cooldown state in place.
///
/// Guarantees `run_hang == false` unconditionally whenever `input.distance_m >= cfg.hero_dist_m`.
pub fn plan_person(
    person_index: usize,
    frame_index: u64,
    input: FleshLodInput,
    state: &mut FleshLodState,
    cfg: &FleshLodConfig,
) -> FleshLodPlan {
    let d = input.distance_m;
    let v = input.speed_mps;
    let hero_up_d = (cfg.hero_dist_m - cfg.dist_hysteresis_m).max(0.0);
    let mid_up_d = (cfg.mid_dist_m - cfg.dist_hysteresis_m).max(hero_up_d);
    let far_up_d = (cfg.far_dist_m - cfg.dist_hysteresis_m).max(mid_up_d);
    let wake_v = cfg.slow_speed_mps + cfg.speed_hysteresis_mps;

    let desired = match state.tier {
        LodTier::Hero240Hz => {
            if d > cfg.far_dist_m || (d > cfg.mid_dist_m && v < cfg.slow_speed_mps) {
                LodTier::SleepSkip
            } else if d >= cfg.hero_dist_m || v < cfg.slow_speed_mps {
                LodTier::Mid60HzNoHang
            } else {
                LodTier::Hero240Hz
            }
        }
        LodTier::Mid60HzNoHang => {
            if d < hero_up_d && v >= wake_v {
                LodTier::Hero240Hz
            } else if d > cfg.far_dist_m || (d > cfg.mid_dist_m && v < cfg.slow_speed_mps) {
                LodTier::SleepSkip
            } else {
                LodTier::Mid60HzNoHang
            }
        }
        LodTier::SleepSkip => {
            if d < hero_up_d && v >= wake_v {
                LodTier::Hero240Hz
            } else if d <= far_up_d && (d <= mid_up_d || v >= wake_v) {
                LodTier::Mid60HzNoHang
            } else {
                LodTier::SleepSkip
            }
        }
    };

    if desired != state.tier && state.frames_in_tier >= cfg.cooldown_frames {
        state.tier = desired;
        state.frames_in_tier = 0;
        state.settled_sleep = false;
    } else {
        state.frames_in_tier = state.frames_in_tier.saturating_add(1);
    }

    match state.tier {
        LodTier::Hero240Hz => FleshLodPlan {
            tier: LodTier::Hero240Hz,
            tick_hz: 240.0,
            // Hard invariant: never run Hang beyond hero_dist_m even during cooldown hold.
            run_hang: d < cfg.hero_dist_m,
            step_this_frame: true,
        },
        LodTier::Mid60HzNoHang => FleshLodPlan {
            tier: LodTier::Mid60HzNoHang,
            tick_hz: 60.0,
            run_hang: false,
            step_this_frame: true,
        },
        LodTier::SleepSkip => {
            if d > cfg.far_dist_m || v >= cfg.slow_speed_mps {
                state.settled_sleep = false;
                let step_this_frame = (frame_index.wrapping_add(person_index as u64)).is_multiple_of(2);
                FleshLodPlan {
                    tier: LodTier::SleepSkip,
                    tick_hz: 30.0,
                    run_hang: false,
                    step_this_frame,
                }
            } else {
                let step_this_frame = !state.settled_sleep;
                state.settled_sleep = true;
                FleshLodPlan {
                    tier: LodTier::SleepSkip,
                    tick_hz: if step_this_frame { 60.0 } else { 0.0 },
                    run_hang: false,
                    step_this_frame,
                }
            }
        }
    }
}

/// Plans all members of a crowd for `frame_index`.
#[must_use]
pub fn plan_crowd(
    frame_index: u64,
    inputs: &[FleshLodInput],
    states: &mut [FleshLodState],
    cfg: &FleshLodConfig,
) -> Vec<FleshLodPlan> {
    assert_eq!(inputs.len(), states.len(), "inputs and states length mismatch");
    inputs
        .iter()
        .zip(states.iter_mut())
        .enumerate()
        .map(|(i, (&input, state))| plan_person(i, frame_index, input, state, cfg))
        .collect()
}

/// Cached vertex output and static `Hang` sag offsets for reduced-rate/sleeping LOD tiers.
#[derive(Clone, Debug, Default)]
pub struct ModalLodCache {
    pub last_out: Vec<[f32; 3]>,
    pub last_disp: Vec<Vec3A>,
    pub last_skin: Vec<Vec3A>,
    cached_hang: [Vec<(u32, Vec3A)>; 2],
    hang_cached: bool,
    dt_accum: f32,
    initialized: bool,
}

fn turn(m: &Affine) -> Mat3A {
    let c = |k: usize| Vec3A::new(m[0][k], m[1][k], m[2][k]);
    Mat3A::from_cols(c(0), c(1), c(2))
}

fn held(v: Vec3A, most: f32) -> Vec3A {
    v.clamp_length_max(most.max(1e-6))
}

fn mode_stiffness(m: &SoftMode, slack_ctrl: f32, firmness: f32, tension: f32, support: f32) -> f32 {
    let slack = slack_ctrl * m.loose;
    let give = m.fat * m.fat / FAT
        + m.muscle * m.muscle / (MUSCLE * (1.0 + TENSED * tension.clamp(0.0, 1.0)));
    let own = std::f32::consts::FRAC_PI_2.powi(2) / give.max(1e-6);
    let fs = if m.freq_scale.is_finite() {
        m.freq_scale.clamp(0.45, 2.2)
    } else {
        1.0
    };
    own * (1.0 + support) / (1.0 + SLACK_SOFT * slack) * firmness.max(0.05).powi(2) * (fs * fs)
}

fn mode_damping(m: &SoftMode, tension: f32) -> f32 {
    let f = m.fat * m.fat / FAT;
    let mus = m.muscle * m.muscle / MUSCLE;
    let base = DAMPING
        + (TENSED_DAMPING - DAMPING) * (tension / TENSED_AT).clamp(0.0, 1.0) * mus / (f + mus).max(1e-9);
    let ds = if m.damp_scale.is_finite() {
        m.damp_scale.clamp(0.35, 2.5)
    } else {
        1.0
    };
    (base * ds).clamp(0.05, 2.5)
}

fn mode_reach(m: &SoftMode, slack_ctrl: f32, tension: f32) -> f32 {
    let slack = slack_ctrl * m.loose;
    let mus = MUSCLE_REACH * m.muscle * (1.0 - 0.8 * tension.clamp(0.0, 1.0));
    let hs = if m.hang_scale.is_finite() {
        m.hang_scale.clamp(0.35, 2.5)
    } else {
        1.0
    };
    ((FAT_REACH * m.fat + mus) * (1.0 + SLACK_REACH * slack) + 1e-4) * hs
}

fn count_240hz_subticks(mj: &ModalJiggle, dt: f32) -> usize {
    if !mj.started || !(1e-6..=0.25).contains(&dt) {
        return 0;
    }
    let mut n = 0usize;
    let mut at = TICK - mj.left;
    while at <= dt + 1e-7 {
        n += 1;
        at += TICK;
    }
    n
}

fn cache_static_hang(
    mj: &ModalJiggle,
    cache: &mut ModalLodCache,
    turns: &[Mat3A],
    last_skin: &[Vec3A],
) {
    for (hi, h) in mj.hangs.iter().enumerate() {
        cache.cached_hang[hi].clear();
        if h.share.is_empty() {
            continue;
        }
        let (mut o_sum, mut a_sum, mut wt) = (Vec3A::ZERO, Vec3A::ZERO, 0.0f32);
        for &(vi, k) in &h.share {
            let i = vi as usize;
            let (bs, ws) = mj.rides[i];
            let mut on = Vec3A::ZERO;
            for j in 0..4 {
                let w = ws[j];
                if w > 0.0 {
                    on += turns[bs[j] as usize] * mj.normals[i] * w;
                }
            }
            o_sum += on.normalize_or(Vec3A::Y) * k;
            a_sum += last_skin[i] * k;
            wt += k;
        }
        let inv = 1.0 / wt.max(1e-6);
        let long = h.depth + 0.03;
        let axis = (o_sum * inv).normalize_or(Vec3A::Z);
        let root = a_sum * inv - axis * long;
        let off = h.off;
        let slide = off * SLIDE;
        let tip = axis * long + off - slide;
        let stretch = (tip.length() / long).clamp(0.6, 1.6);
        let rot = Quat::from_rotation_arc(axis.into(), tip.normalize_or(axis).into());
        for &(vi, k) in &h.share {
            let i = vi as usize;
            let r = last_skin[i] - root;
            let along = axis * axis.dot(r);
            let front = (axis.dot(r) / long).clamp(0.0, 1.0);
            let swing = rot * (along * stretch + (r - along) / stretch.sqrt()) - r;
            // Cache unscaled hang offsets so changes to `mj.controls.amount` take effect immediately.
            let add = (slide + swing + h.trail * (front * front)) * k;
            cache.cached_hang[hi].push((vi, add));
        }
    }
    cache.hang_cached = true;
}

/// Executes one frame of [`ModalJiggle`] according to `plan`.
///
/// Returns `(positions, modal_subticks_executed)`.
/// - On [`LodTier::Hero240Hz`] with `run_hang`, delegates directly to [`ModalJiggle::step`] for
///   bit-exact `240 Hz` + `Hang` parity (`0.000 mm` error).
/// - On [`LodTier::Mid60HzNoHang`] and active [`LodTier::SleepSkip`] frames, executes one implicit
///   modal substep with no per-frame `Hang` spring stepping (reusing cached static gravity sag).
/// - On skipped [`LodTier::SleepSkip`] frames, executes `0` modal subticks while re-anchoring
///   cached flesh displacement onto the current `skin` so moving sleepers never freeze in world space.
pub fn step_modal_lod<'a>(
    mj: &'a mut ModalJiggle,
    cache: &'a mut ModalLodCache,
    mats: &[Affine],
    skin: &[[f32; 3]],
    drive: &JiggleDrive,
    dt: f32,
    plan: FleshLodPlan,
) -> (&'a [[f32; 3]], usize) {
    if plan.tier == LodTier::Hero240Hz && plan.run_hang && plan.step_this_frame {
        let subticks = count_240hz_subticks(mj, dt);
        cache.hang_cached = false;
        cache.dt_accum = 0.0;
        let out = mj.step(mats, skin, drive, dt);
        return (out, subticks);
    }

    let n = mj.fat.len();
    assert_eq!(skin.len(), n, "skin of another body");

    // Skipped sleep/far frame: zero modal subticks, keep cached displacement glued to current skin.
    if !plan.step_this_frame && cache.initialized && mj.started {
        cache.dt_accum += dt;
        for (out, (&sk, &disp)) in cache.last_out.iter_mut().zip(skin.iter().zip(&cache.last_disp)) {
            *out = (Vec3A::from_array(sk) + disp).to_array();
        }
        return (&cache.last_out, 0);
    }

    let eff_dt = dt + cache.dt_accum;
    cache.dt_accum = 0.0;
    if cache.last_out.len() != n {
        cache.last_out.resize(n, [0.0; 3]);
        cache.last_disp.resize(n, Vec3A::ZERO);
        cache.last_skin.resize(n, Vec3A::ZERO);
    }

    let turns: Vec<Mat3A> = mats.iter().map(turn).collect();
    let tilt: Vec<Vec3A> = turns.iter().zip(&mj.stand).map(|(t, s)| GRAVITY - *t * *s).collect();
    let air = mj.controls.breath * drive.motion.breath;
    let slack_ctrl = mj.controls.slack.clamp(0.0, 2.0);
    let firm = mj.controls.firmness.max(0.05);
    let even = 1.0 - (-eff_dt / mj.controls.even.max(1e-6)).exp();
    let back = 1.0 - (-eff_dt / CREEP_TIME).exp();

    let a0 = mj.modes[8].anchor as usize;
    let a1 = mj.modes[20].anchor as usize;
    let far0 = (Vec3A::from_array(skin[a0]) - cache.last_skin[a0]).length();
    let far1 = (Vec3A::from_array(skin[a1]) - cache.last_skin[a1]).length();
    let cut = !mj.started
        || !cache.initialized
        || !(1e-6..=0.25).contains(&eff_dt)
        || far0.min(far1) > 60.0 * eff_dt;

    let mut mode_goal = [Vec3A::ZERO; MODAL_COUNT];
    let mut mode_out = [Vec3A::Y; MODAL_COUNT];
    let mut mode_pull = [Vec3A::ZERO; MODAL_COUNT];
    let mut mode_tense = [0.0f32; MODAL_COUNT];
    for (mi, m) in mj.modes.iter().enumerate() {
        if !m.active {
            continue;
        }
        let vi = m.anchor as usize;
        let (bs, ws) = mj.rides[vi];
        let (mut o, mut p) = (Vec3A::ZERO, Vec3A::ZERO);
        for k in 0..4 {
            let w = ws[k];
            if w > 0.0 {
                let b = bs[k] as usize;
                o += turns[b] * mj.normals[vi] * w;
                p += tilt[b] * w;
            }
        }
        let on = o.normalize_or(Vec3A::Y);
        let hs = if m.hang_scale.is_finite() {
            m.hang_scale.clamp(0.25, 2.5)
        } else {
            1.0
        };
        mode_goal[mi] = Vec3A::from_array(skin[vi]) + on * (mj.breath[vi] * air);
        mode_out[mi] = on;
        mode_pull[mi] = p * hs;
        if let Some(t) = drive.tension {
            let (mut ts, mut wt) = (0.0f32, 0.0f32);
            for &(idx, w) in &m.members {
                ts += t.get(idx as usize).copied().unwrap_or(0.0) * w;
                wt += w;
            }
            mode_tense[mi] = ts / wt.max(1e-6);
        }
    }

    let subticks = if cut {
        for (mi, m) in mj.modes.iter_mut().enumerate() {
            if !m.active {
                continue;
            }
            let k = mode_stiffness(m, slack_ctrl, firm, mode_tense[mi], m.support);
            let r = mode_reach(m, slack_ctrl, mode_tense[mi]);
            m.off = held(mode_pull[mi] / k, r);
            m.creep = m.off * (CREEP * slack_ctrl * m.loose);
            (m.vel, m.speed, m.pace) = (Vec3A::ZERO, Vec3A::ZERO, Vec3A::ZERO);
            m.last = mode_goal[mi];
        }
        // Settle breast static gravity sag once on cut so skipping Hang never pops upward.
        for hi in 0..2 {
            let h = &mut mj.hangs[hi];
            if !h.share.is_empty() {
                let (mut pl, mut wt) = (Vec3A::ZERO, 0.0f32);
                for &(vi, k) in &h.share {
                    let (bs, ws) = mj.rides[vi as usize];
                    let mut p = Vec3A::ZERO;
                    for j in 0..4 {
                        let w = ws[j];
                        if w > 0.0 {
                            p += tilt[bs[j] as usize] * w;
                        }
                    }
                    pl += p * k;
                    wt += k;
                }
                let h_fs = if mj.hang_freq_scale[hi].is_finite() {
                    mj.hang_freq_scale[hi].clamp(0.45, 2.2)
                } else {
                    1.0
                };
                let h_hs = if mj.hang_sag_scale[hi].is_finite() {
                    mj.hang_sag_scale[hi].clamp(0.25, 2.5)
                } else {
                    1.0
                };
                let k = h.stiffness() * h_fs * h_fs;
                h.off = held((pl / wt.max(1e-6)) * h_hs / k, h.depth * h_hs.clamp(0.35, 2.5));
                h.vel = Vec3A::ZERO;
                (h.trail, h.trail_vel) = (Vec3A::ZERO, Vec3A::ZERO);
                (mj.hang_pace[hi], mj.hang_speed[hi]) = (Vec3A::ZERO, Vec3A::ZERO);
            }
        }
        mj.left = 0.0;
        mj.started = true;
        cache.hang_cached = false;
        0
    } else {
        // One implicit modal substep at eff_dt (60 Hz mid / 30 Hz far). Zero Hang spring ticks!
        for (mi, m) in mj.modes.iter_mut().enumerate() {
            if !m.active {
                continue;
            }
            let mode_speed = (mode_goal[mi] - m.last) / eff_dt;
            let pace = m.pace + held((mode_speed - m.pace) * even, HARDEST * eff_dt);
            let kick = m.pace - pace;
            m.pace = pace;
            let k0 = mode_stiffness(m, slack_ctrl, firm, mode_tense[mi], m.support);
            let d = mode_damping(m, mode_tense[mi]);
            let reach = mode_reach(m, slack_ctrl, mode_tense[mi]);
            let u = m.off;
            let k = k0 * (1.0 + 2.0 * (u.length() / reach).powi(2));
            let c = 2.0 * d * k0.sqrt();
            let out_n = mode_out[mi];
            let lift = out_n * out_n.dot(u) * (PRESS - 1.0) * k;
            let force = mode_pull[mi] - u * k - lift;
            let mut v =
                (m.vel + kick + force * eff_dt) / (1.0 + c * eff_dt + PRESS * k * eff_dt * eff_dt);
            let mut next_u = u + v * eff_dt;
            let kept = held(next_u, reach);
            if kept != next_u {
                v = (kept - u) / eff_dt;
                next_u = kept;
            }
            m.vel = v;
            m.off = next_u;
            m.speed = mode_speed;
            m.last = mode_goal[mi];
            m.creep = m.creep.lerp(m.off * (CREEP * slack_ctrl * m.loose), back);
        }
        mj.left = 0.0;
        1
    };

    let mode_disp: [Vec3A; MODAL_COUNT] = std::array::from_fn(|mi| {
        let m = &mj.modes[mi];
        if m.active { m.off + m.creep } else { Vec3A::ZERO }
    });
    let amount = mj.controls.amount;

    for i in 0..n {
        let (bs, ws) = mj.rides[i];
        let mut o = Vec3A::ZERO;
        for k in 0..4 {
            let w = ws[k];
            if w > 0.0 {
                o += turns[bs[k] as usize] * mj.normals[i] * w;
            }
        }
        let b_off = o.normalize_or(Vec3A::Y) * (mj.breath[i] * air);
        let sk = Vec3A::from_array(skin[i]);
        let g = sk + b_off;
        cache.last_skin[i] = g;
        let bind = mj.binds[i];
        let d = (mode_disp[bind.m0 as usize] * bind.w0
            + mode_disp[bind.m1 as usize] * (1.0 - bind.w0))
            * bind.amp;
        let disp = b_off + d * amount;
        cache.last_disp[i] = disp;
        cache.last_out[i] = (sk + disp).to_array();
    }

    if !cache.hang_cached {
        cache_static_hang(mj, cache, &turns, &cache.last_skin.clone());
    }
    for hi in 0..2 {
        for &(vi, add) in &cache.cached_hang[hi] {
            let i = vi as usize;
            let disp = cache.last_disp[i] + add * amount;
            cache.last_disp[i] = disp;
            cache.last_out[i] = (Vec3A::from_array(skin[i]) + disp).to_array();
        }
    }

    // Keep full-solver history synchronized so returning to `Hero240Hz` never treats
    // ordinary reduced-rate motion as a teleport or computes stale breast velocity.
    mj.sync_lod_history(&cache.last_skin);
    cache.initialized = true;
    (&cache.last_out, subticks)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn near_active_hero_runs_exact_240hz_with_hang() {
        let cfg = FleshLodConfig::default();
        let mut state = FleshLodState::new(LodTier::Hero240Hz);
        let plan = plan_person(
            0,
            0,
            FleshLodInput { distance_m: 8.0, speed_mps: 3.0 },
            &mut state,
            &cfg,
        );
        assert_eq!(plan.tier, LodTier::Hero240Hz);
        assert_eq!(plan.tick_hz, 240.0);
        assert!(plan.run_hang);
        assert!(plan.step_this_frame);
    }

    #[test]
    fn zero_hang_beyond_15m_even_during_cooldown() {
        let cfg = FleshLodConfig::default();
        let mut state = FleshLodState::new(LodTier::Hero240Hz);
        for frame in 0..10 {
            let plan = plan_person(
                0,
                frame,
                FleshLodInput { distance_m: 15.0, speed_mps: 2.0 },
                &mut state,
                &cfg,
            );
            assert!(!plan.run_hang, "Hang must be disabled at >= 15 m on frame {frame}");
        }
        assert_eq!(state.tier, LodTier::Mid60HzNoHang);
        assert_eq!(state.tick_hz_expected(), 60.0);
    }

    #[test]
    fn hysteresis_and_cooldown_prevent_boundary_popping() {
        let cfg = FleshLodConfig::default();
        let mut state = FleshLodState::new(LodTier::Mid60HzNoHang);
        // Hovering at 14.5 m (inside 1.5 m hysteresis band) must stay Mid60HzNoHang.
        for frame in 0..20 {
            let plan = plan_person(
                0,
                frame,
                FleshLodInput { distance_m: 14.5, speed_mps: 1.5 },
                &mut state,
                &cfg,
            );
            assert_eq!(plan.tier, LodTier::Mid60HzNoHang);
            assert!(!plan.run_hang);
        }
        // Step inside 13.0 m fast: cooldown holds Mid60HzNoHang until frames_in_tier >= 6, then upgrades.
        state.frames_in_tier = 0;
        let held = plan_person(
            0,
            21,
            FleshLodInput { distance_m: 13.0, speed_mps: 1.5 },
            &mut state,
            &cfg,
        );
        assert_eq!(held.tier, LodTier::Mid60HzNoHang);
        state.frames_in_tier = cfg.cooldown_frames;
        let upgraded = plan_person(
            0,
            22,
            FleshLodInput { distance_m: 13.0, speed_mps: 1.5 },
            &mut state,
            &cfg,
        );
        assert_eq!(upgraded.tier, LodTier::Hero240Hz);
        assert_eq!(upgraded.tick_hz, 240.0);
        assert!(upgraded.run_hang);
    }

    #[test]
    fn sleep_skip_staggers_far_and_halts_settled_slow_crowd() {
        let cfg = FleshLodConfig::default();
        let inputs = vec![
            FleshLodInput { distance_m: 32.0, speed_mps: 0.01 },
            FleshLodInput { distance_m: 45.0, speed_mps: 1.2 },
            FleshLodInput { distance_m: 45.0, speed_mps: 1.2 },
        ];
        let mut states = vec![FleshLodState::new(LodTier::SleepSkip); 3];
        let p0 = plan_crowd(0, &inputs, &mut states, &cfg);
        assert!(p0[0].step_this_frame); // settles once
        assert!(!p0[0].run_hang);
        assert!(p0[1].step_this_frame != p0[2].step_this_frame); // staggered 2nd-frame updates
        let p1 = plan_crowd(1, &inputs, &mut states, &cfg);
        assert!(!p1[0].step_this_frame); // sleeping: 0 Hz
        assert_eq!(p1[0].tick_hz, 0.0);
        assert_eq!(p1[1].step_this_frame, !p0[1].step_this_frame);
        assert_eq!(p1[2].step_this_frame, !p0[2].step_this_frame);
    }

    #[test]
    fn sleeping_mover_tracks_current_skin_with_cached_disp() {
        use crate::{Jiggle, Motion, Person, PersonRecipe};
        use foreplay_skin::BodyMotion;

        let person = Person::new(&PersonRecipe::woman(1, 1.68, 62.0)).unwrap();
        let jiggle = Jiggle::new(&person).unwrap();
        let mut mj = ModalJiggle::from_jiggle(&person, &jiggle);
        let mut cache = ModalLodCache::default();
        let cfg = FleshLodConfig::default();
        let mut state = FleshLodState::new(LodTier::SleepSkip);
        let dt = 1.0 / 60.0;
        let drive = JiggleDrive {
            tension: None,
            motion: BodyMotion { breath: 0.65, ..BodyMotion::default() },
        };

        // Frame 0: settle once inside SleepSkip at 30 m moving slowly (0.02 m/s).
        let input = FleshLodInput { distance_m: 30.0, speed_mps: 0.02 };
        let plan0 = plan_person(0, 0, input, &mut state, &cfg);
        assert!(plan0.step_this_frame);
        let pose0 = Motion::Idle.pose(&person.anatomy, 0.0);
        let mats0 = person.bone_matrices(&pose0).unwrap();
        let skin0 = person.skin(&mats0);
        let _ = step_modal_lod(&mut mj, &mut cache, &mats0, &skin0, &drive, dt, plan0);
        let settled_disp = cache.last_disp.clone();

        // Advance 60 sleeping frames (1.0 s at 0.02 m/s => +0.02 m root translation along +Z).
        let shift_z = 0.02_f32;
        let mut pose1 = Motion::Idle.pose(&person.anatomy, 1.0);
        pose1.root_translation[2] += shift_z;
        let mats1 = person.bone_matrices(&pose1).unwrap();
        let skin1 = person.skin(&mats1);
        let plan1 = plan_person(0, 1, input, &mut state, &cfg);
        assert!(!plan1.step_this_frame);
        let (out1, ticks) =
            step_modal_lod(&mut mj, &mut cache, &mats1, &skin1, &drive, dt, plan1);
        assert_eq!(ticks, 0);
        assert_eq!(out1.len(), skin1.len());

        let mut max_err = 0.0_f32;
        for ((&got, &sk), &disp) in out1.iter().zip(skin1.iter()).zip(&settled_disp) {
            let want = (Vec3A::from_array(sk) + disp).to_array();
            for k in 0..3 {
                max_err = max_err.max((got[k] - want[k]).abs());
            }
        }
        assert!(max_err < 1e-6, "sleeping mover deviated from skin + cached disp: {max_err}");

        // Confirm output moved forward in world space instead of freezing at frame 0.
        let mean_z0: f32 = skin0.iter().map(|p| p[2]).sum::<f32>() / skin0.len() as f32;
        let mean_z1: f32 = out1.iter().map(|p| p[2]).sum::<f32>() / out1.len() as f32;
        assert!(
            mean_z1 - mean_z0 > 0.015,
            "sleeping mover froze in world space: mean_z0={mean_z0}, mean_z1={mean_z1}"
        );
    }

    #[test]
    fn active_person_in_far_hysteresis_band_keeps_ticking_30hz() {
        let cfg = FleshLodConfig::default();
        let mut state = FleshLodState::new(LodTier::SleepSkip);
        let p0 = plan_person(
            0,
            0,
            FleshLodInput { distance_m: 41.0, speed_mps: 1.4 },
            &mut state,
            &cfg,
        );
        assert_eq!(p0.tier, LodTier::SleepSkip);
        assert_eq!(p0.tick_hz, 30.0);
        // Move inward to 39 m (> 38.5 m hysteresis threshold) while still moving 1.4 m/s.
        let mut stepped = 0usize;
        for frame in 1..=4 {
            let p = plan_person(
                0,
                frame,
                FleshLodInput { distance_m: 39.0, speed_mps: 1.4 },
                &mut state,
                &cfg,
            );
            assert_eq!(p.tier, LodTier::SleepSkip);
            assert_eq!(p.tick_hz, 30.0, "active mover in far hysteresis band must not freeze at 0 Hz");
            stepped += usize::from(p.step_this_frame);
        }
        assert_eq!(stepped, 2);
    }

    #[test]
    fn cached_hang_respects_updated_amount_immediately() {
        use crate::{Jiggle, Motion, Person, PersonRecipe};
        use foreplay_skin::BodyMotion;

        let person = Person::new(&PersonRecipe::woman(1, 1.68, 62.0)).unwrap();
        let jiggle = Jiggle::new(&person).unwrap();
        let mut mj = ModalJiggle::from_jiggle(&person, &jiggle);
        let mut cache = ModalLodCache::default();
        let pose = Motion::Idle.pose(&person.anatomy, 0.0);
        let mut mats = person.bone_matrices(&pose).unwrap();
        // Pitch the whole body forward so gravity `tilt = GRAVITY - turn * stand` is nonzero
        // (upright Idle is the zero-tilt reference pose).
        let tilt_rot = Mat3A::from_rotation_x(0.6);
        for m in &mut mats {
            for k in 0..4 {
                let col = tilt_rot * Vec3A::new(m[0][k], m[1][k], m[2][k]);
                (m[0][k], m[1][k], m[2][k]) = (col.x, col.y, col.z);
            }
        }
        let skin = person.skin(&mats);
        let drive = JiggleDrive {
            tension: None,
            motion: BodyMotion { breath: 0.0, ..BodyMotion::default() },
        };
        let mid_plan = FleshLodPlan {
            tier: LodTier::Mid60HzNoHang,
            tick_hz: 60.0,
            run_hang: false,
            step_this_frame: true,
        };
        mj.controls.amount = 1.0;
        let _ = step_modal_lod(&mut mj, &mut cache, &mats, &skin, &drive, 1.0 / 60.0, mid_plan);
        assert!(cache.hang_cached);
        let max_hang_before = cache
            .cached_hang
            .iter()
            .flatten()
            .map(|&(_, v)| v.length())
            .fold(0.0_f32, f32::max);
        assert!(max_hang_before > 1e-5, "expected nonzero cached hang offset");

        mj.controls.amount = 0.0;
        let (out, _) =
            step_modal_lod(&mut mj, &mut cache, &mats, &skin, &drive, 1.0 / 60.0, mid_plan);
        let max_err = out
            .iter()
            .zip(&skin)
            .map(|(a, b)| (Vec3A::from_array(*a) - Vec3A::from_array(*b)).length())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err < 1e-6,
            "setting amount=0 must eliminate cached hang immediately, got max_err={max_err}"
        );
    }

    #[test]
    fn reduced_rate_syncs_modal_jiggle_history_before_hero_return() {
        use crate::{Jiggle, Motion, Person, PersonRecipe};
        use foreplay_skin::BodyMotion;

        let person = Person::new(&PersonRecipe::woman(1, 1.68, 62.0)).unwrap();
        let jiggle = Jiggle::new(&person).unwrap();
        let mut mj = ModalJiggle::from_jiggle(&person, &jiggle);
        let mut cache = ModalLodCache::default();
        let drive = JiggleDrive {
            tension: None,
            motion: BodyMotion { breath: 0.0, ..BodyMotion::default() },
        };
        let mid_plan = FleshLodPlan {
            tier: LodTier::Mid60HzNoHang,
            tick_hz: 60.0,
            run_hang: false,
            step_this_frame: true,
        };
        let mut pose0 = Motion::Idle.pose(&person.anatomy, 0.0);
        let mats0 = person.bone_matrices(&pose0).unwrap();
        let skin0 = person.skin(&mats0);
        let _ = step_modal_lod(&mut mj, &mut cache, &mats0, &skin0, &drive, 1.0 / 60.0, mid_plan);
        let hang0 = mj.hang_last;

        pose0.root_translation[2] += 0.25;
        let mats1 = person.bone_matrices(&pose0).unwrap();
        let skin1 = person.skin(&mats1);
        let _ = step_modal_lod(&mut mj, &mut cache, &mats1, &skin1, &drive, 1.0 / 60.0, mid_plan);
        for (hi, h) in mj.hangs.iter().enumerate() {
            if !h.share.is_empty() {
                assert!(
                    (mj.hang_last[hi].z - hang0[hi].z - 0.25).abs() < 1e-4,
                    "hang_last[{hi}] did not sync with reduced-rate motion: {} -> {}",
                    hang0[hi].z,
                    mj.hang_last[hi].z
                );
            }
        }
    }

    #[test]
    fn lod_mode_helpers_and_stepping_match_soft_mode_scales() {
        use crate::body_layers::{BodyArchetype, SoftTissueProfile};
        use crate::muscles::VoluntaryFlex;
        use crate::{Jiggle, Motion, Person, PersonRecipe};
        use foreplay_skin::BodyMotion;

        // Neutral scales match baseline identically.
        let mut m = SoftMode {
            fat: 0.45,
            muscle: 0.35,
            loose: 0.25,
            support: 0.20,
            active: true,
            ..SoftMode::default()
        };
        let k_base = mode_stiffness(&m, 0.5, 1.0, 0.3, m.support);
        let d_base = mode_damping(&m, 0.3);
        let r_base = mode_reach(&m, 0.5, 0.3);

        m.freq_scale = 1.4;
        m.damp_scale = 1.6;
        m.hang_scale = 1.3;
        let k_scaled = mode_stiffness(&m, 0.5, 1.0, 0.3, m.support);
        let d_scaled = mode_damping(&m, 0.3);
        let r_scaled = mode_reach(&m, 0.5, 0.3);
        assert!((k_scaled / k_base - 1.4 * 1.4).abs() < 1e-5);
        assert!((d_scaled - (d_base * 1.6).clamp(0.05, 2.5)).abs() < 1e-6);
        assert!((r_scaled / r_base - 1.3).abs() < 1e-5);

        // NaN/negative scales safely fall back to 1.0 / lower clamp.
        m.freq_scale = f32::NAN;
        m.damp_scale = f32::INFINITY;
        m.hang_scale = f32::NAN;
        assert!((mode_stiffness(&m, 0.5, 1.0, 0.3, m.support) - k_base).abs() < 1e-6);
        assert!((mode_damping(&m, 0.3) - d_base).abs() < 1e-6);
        assert!((mode_reach(&m, 0.5, 0.3) - r_base).abs() < 1e-6);

        // End-to-end Mid60HzNoHang stepping inherits SoftTissueProfile regional scaling.
        let woman = Person::new(&PersonRecipe::woman(3, 1.66, 68.0)).unwrap();
        let jiggle = Jiggle::new(&woman).unwrap();
        let mut mj_unprofiled = ModalJiggle::from_jiggle(&woman, &jiggle);
        let mut mj_profiled = ModalJiggle::from_jiggle(&woman, &jiggle);
        let curvy = SoftTissueProfile::compute(
            &BodyArchetype::PlusCurvy.layers(),
            &VoluntaryFlex::RELAXED,
            0.36,
        );
        mj_profiled.apply_soft_tissue_profile(&curvy);

        let mut cache_u = ModalLodCache::default();
        let mut cache_p = ModalLodCache::default();
        let pose = Motion::Idle.pose(&woman.anatomy, 0.0);
        let mut mats = woman.bone_matrices(&pose).unwrap();
        let tilt_rot = Mat3A::from_rotation_x(0.6);
        for m in &mut mats {
            for k in 0..4 {
                let col = tilt_rot * Vec3A::new(m[0][k], m[1][k], m[2][k]);
                (m[0][k], m[1][k], m[2][k]) = (col.x, col.y, col.z);
            }
        }
        let skin = woman.skin(&mats);
        let drive = JiggleDrive { tension: None, motion: BodyMotion::default() };
        let mid_plan = FleshLodPlan {
            tier: LodTier::Mid60HzNoHang,
            tick_hz: 60.0,
            run_hang: false,
            step_this_frame: true,
        };
        let (out_u, _) = step_modal_lod(&mut mj_unprofiled, &mut cache_u, &mats, &skin, &drive, 1.0 / 60.0, mid_plan);
        let (out_p, _) = step_modal_lod(&mut mj_profiled, &mut cache_p, &mats, &skin, &drive, 1.0 / 60.0, mid_plan);
        let max_diff = out_u
            .iter()
            .zip(out_p.iter())
            .flat_map(|(a, b)| (0..3).map(move |k| (a[k] - b[k]).abs()))
            .fold(0.0f32, f32::max);
        assert!(max_diff > 1e-4, "expected Mid60HzNoHang LOD step to reflect SoftTissueProfile, got {max_diff}");
    }

    impl FleshLodState {
        fn tick_hz_expected(&self) -> f32 {
            match self.tier {
                LodTier::Hero240Hz => 240.0,
                LodTier::Mid60HzNoHang => 60.0,
                LodTier::SleepSkip => 0.0,
            }
        }
    }
}
