// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Live bridge converting `FPINST04` [`PhaseContactAux`] predictions into
//! [`ContactFlags`], `[bool; 2]` foot locks, and [`PhaseState`] on a
//! [`PoseFrame`].
//!
//! Zero heap allocations, panic-free, and strictly finite under noisy or
//! non-finite neural outputs.

use crate::flow_engine::flat_mlp::PhaseContactAux;
use crate::flow_engine::phase::PhaseChannel;
use crate::flow_engine::pose::{ContactFlags, PhaseState, PoseFrame};
use core::f32::consts::TAU;

/// Default contact-lock entry probability threshold (`>= 0.65` plants foot).
pub const DEFAULT_CONTACT_ENTER: f32 = 0.65;

/// Default contact-lock exit probability threshold (`<= 0.35` releases foot).
pub const DEFAULT_CONTACT_EXIT: f32 = 0.35;

/// Dual-threshold hysteresis filter converting continuous `FPINST04` foot-contact
/// probabilities into chatter-free `[bool; 2]` lock states (`[left, right]`) and
/// [`ContactFlags`] foot bits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactHysteresis {
    enter: f32,
    exit: f32,
    state: [bool; 2],
}

impl Default for ContactHysteresis {
    #[inline]
    fn default() -> Self {
        Self {
            enter: DEFAULT_CONTACT_ENTER,
            exit: DEFAULT_CONTACT_EXIT,
            state: [false, false],
        }
    }
}

impl ContactHysteresis {
    /// Creates a hysteresis filter after validating `0.0 <= exit < enter <= 1.0`.
    ///
    /// Returns `None` if either threshold is non-finite or out of order.
    #[inline]
    #[must_use]
    pub fn new(enter: f32, exit: f32) -> Option<Self> {
        if !enter.is_finite()
            || !exit.is_finite()
            || exit < 0.0
            || enter > 1.0
            || exit >= enter
        {
            return None;
        }
        Some(Self {
            enter,
            exit,
            state: [false, false],
        })
    }

    #[inline]
    #[must_use]
    pub const fn enter(&self) -> f32 {
        self.enter
    }

    #[inline]
    #[must_use]
    pub const fn exit(&self) -> f32 {
        self.exit
    }

    /// Current `[left, right]` contact lock state.
    #[inline]
    #[must_use]
    pub const fn state(&self) -> [bool; 2] {
        self.state
    }

    /// Resets both feet to unlocked (`[false, false]`).
    #[inline]
    pub fn reset(&mut self) {
        self.state = [false, false];
    }

    /// Advances hysteresis from raw `(left_prob, right_prob)` probabilities.
    ///
    /// Non-finite inputs hold the prior state for that foot without mutation.
    #[inline]
    pub fn update(&mut self, left_prob: f32, right_prob: f32) -> [bool; 2] {
        for (slot, prob) in self.state.iter_mut().zip([left_prob, right_prob]) {
            if !prob.is_finite() {
                continue;
            }
            let p = prob.clamp(0.0, 1.0);
            if *slot {
                if p <= self.exit {
                    *slot = false;
                }
            } else if p >= self.enter {
                *slot = true;
            }
        }
        self.state
    }

    /// Advances hysteresis directly from an `FPINST04` [`PhaseContactAux`].
    #[inline]
    pub fn update_aux(&mut self, aux: &PhaseContactAux) -> [bool; 2] {
        self.update(aux.left_foot_contact, aux.right_foot_contact)
    }

    /// Returns [`ContactFlags`] containing only the active foot bits.
    #[inline]
    #[must_use]
    pub const fn flags(&self) -> ContactFlags {
        let mut bits = 0u16;
        if self.state[0] {
            bits |= ContactFlags::LEFT_FOOT.0;
        }
        if self.state[1] {
            bits |= ContactFlags::RIGHT_FOOT.0;
        }
        ContactFlags(bits)
    }

    /// Replaces only `LEFT_FOOT | RIGHT_FOOT` bits in `existing`, preserving
    /// all other contact flags (hands, pelvis seat, edges, airborne).
    #[inline]
    #[must_use]
    pub const fn apply_to_flags(&self, existing: ContactFlags) -> ContactFlags {
        ContactFlags((existing.0 & !ContactFlags::BOTH_FEET.0) | self.flags().0)
    }
}

/// Converts an `FPINST04` [`PhaseContactAux`] and cycle frequency into a
/// normalized [`PhaseState`].
///
/// NOTE: [`PhaseContactAux`] stores `(sin_phase, cos_phase)` whereas
/// [`PhaseChannel::from_vec2`] expects `[cos_phase, sin_phase]`; this helper
/// swaps components explicitly, sanitizes non-finite / zero-norm inputs, and
/// clamps negative or non-finite `freq_hz` to `0.0`.
#[inline]
#[must_use]
pub fn aux_to_phase_state(aux: &PhaseContactAux, freq_hz: f32) -> PhaseState {
    let freq = if freq_hz.is_finite() {
        freq_hz.max(0.0)
    } else {
        0.0
    };
    let ch = PhaseChannel::from_vec2([aux.cos_phase, aux.sin_phase], freq);
    let mut manifold = [[0.0f32; 2]; 5];
    let cycle = if ch.amplitude > 1e-6 && ch.phase_rad.is_finite() {
        let unit = PhaseChannel::new(1.0, ch.phase_rad, freq);
        manifold[0] = unit.to_vec2();
        let c = ch.phase_rad.rem_euclid(TAU) / TAU;
        if c >= 1.0 || !c.is_finite() { 0.0 } else { c }
    } else {
        0.0
    };
    PhaseState {
        cycle,
        freq_hz: freq,
        manifold,
    }
}

/// Applies `FPINST04` auxiliary phase and foot-contact predictions onto `frame`,
/// updating only foot bits of `frame.contact` (non-foot bits preserved) and
/// `frame.phase`.
///
/// Returns the chatter-filtered `[left, right]` contact lock array suitable for
/// `FootLocks::solve`.
#[inline]
pub fn apply_aux_to_pose_frame(
    hysteresis: &mut ContactHysteresis,
    aux: &PhaseContactAux,
    freq_hz: f32,
    frame: &mut PoseFrame,
) -> [bool; 2] {
    let contacts = hysteresis.update_aux(aux);
    frame.contact = hysteresis.apply_to_flags(frame.contact);
    frame.phase = aux_to_phase_state(aux, freq_hz);
    contacts
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flow_engine::bus::{EventSink, FlowBus};
    use crate::flow_engine::engine::FlowEngine;
    use crate::flow_engine::transition::{FlowSource, FlowTransition, LayerTier};
    use bevy_math::Vec3;

    struct StaticAuxSource {
        frame: PoseFrame,
    }

    impl FlowSource for StaticAuxSource {
        fn tier(&self) -> LayerTier {
            LayerTier::Base
        }

        fn evaluate(&mut self, _bus: &FlowBus, _dt: f32, out: &mut PoseFrame, _events: &mut EventSink) {
            *out = self.frame;
        }
    }

    #[test]
    fn hysteresis_validates_thresholds_and_suppresses_chatter() {
        assert!(ContactHysteresis::new(0.5, 0.5).is_none());
        assert!(ContactHysteresis::new(0.3, 0.7).is_none());
        assert!(ContactHysteresis::new(-0.1, -0.2).is_none());
        assert!(ContactHysteresis::new(1.1, 0.5).is_none());
        assert!(ContactHysteresis::new(f32::NAN, 0.3).is_none());
        assert!(ContactHysteresis::new(0.7, f32::INFINITY).is_none());

        let mut h = ContactHysteresis::new(0.65, 0.35).unwrap();
        assert_eq!(h.enter(), 0.65);
        assert_eq!(h.exit(), 0.35);
        assert_eq!(h.state(), [false, false]);

        // Enter left foot at 0.70; right stays unlocked.
        assert_eq!(h.update(0.70, 0.55), [true, false]);
        // Chatter inside deadband must hold prior state without flipping.
        for (l, r) in [(0.60, 0.40), (0.40, 0.62), (0.62, 0.38), (0.38, 0.64)] {
            assert_eq!(h.update(l, r), [true, false], "chatter l={l} r={r}");
        }
        // Non-finite values hold prior state cleanly.
        assert_eq!(h.update(f32::NAN, f32::INFINITY), [true, false]);
        assert_eq!(h.update(f32::NEG_INFINITY, f32::NAN), [true, false]);

        // Exit left at 0.30 and enter right at 0.72.
        assert_eq!(h.update(0.30, 0.72), [false, true]);
        assert_eq!(h.flags(), ContactFlags::RIGHT_FOOT);

        // Reset unlocks both feet.
        h.reset();
        assert_eq!(h.state(), [false, false]);
        assert_eq!(h.flags(), ContactFlags::NONE);
    }

    #[test]
    fn aux_to_phase_state_swaps_sin_cos_and_roundtrips_quadrants() {
        let cases = [
            (0.0_f32, 1.0_f32, 0.0_f32, [1.0, 0.0]),      // 0 deg
            (1.0_f32, 0.0_f32, 0.25_f32, [0.0, 1.0]),     // 90 deg
            (0.0_f32, -1.0_f32, 0.50_f32, [-1.0, 0.0]),   // 180 deg
            (-1.0_f32, 0.0_f32, 0.75_f32, [0.0, -1.0]),   // 270 deg
        ];
        for (sin_phase, cos_phase, expected_cycle, expected_xy) in cases {
            let aux = PhaseContactAux {
                sin_phase,
                cos_phase,
                left_foot_contact: 0.0,
                right_foot_contact: 0.0,
            };
            let st = aux_to_phase_state(&aux, 1.8);
            assert!(
                (st.cycle - expected_cycle).abs() < 1e-5,
                "sin={sin_phase} cos={cos_phase}: got cycle={}, expected={expected_cycle}",
                st.cycle
            );
            assert!(
                (st.manifold[0][0] - expected_xy[0]).abs() < 1e-5
                    && (st.manifold[0][1] - expected_xy[1]).abs() < 1e-5,
                "sin={sin_phase} cos={cos_phase}: got manifold={:?}, expected={expected_xy:?}",
                st.manifold[0]
            );
            assert_eq!(st.freq_hz, 1.8);
            for ch in &st.manifold[1..] {
                assert_eq!(*ch, [0.0, 0.0]);
            }
        }
    }

    #[test]
    fn aux_guards_non_finite_zero_norm_and_negative_freq() {
        let bad_aux = [
            PhaseContactAux {
                sin_phase: f32::NAN,
                cos_phase: f32::INFINITY,
                left_foot_contact: f32::NAN,
                right_foot_contact: f32::NEG_INFINITY,
            },
            PhaseContactAux {
                sin_phase: 0.0,
                cos_phase: 0.0,
                left_foot_contact: -1.0,
                right_foot_contact: 2.0,
            },
            PhaseContactAux {
                sin_phase: 1e-9,
                cos_phase: 1e-9,
                left_foot_contact: 0.8,
                right_foot_contact: 0.1,
            },
        ];
        for freq in [-2.0, f32::NAN, f32::INFINITY, 0.0, 1.5] {
            for aux in bad_aux {
                let st = aux_to_phase_state(&aux, freq);
                assert!(st.cycle.is_finite() && (0.0..1.0).contains(&st.cycle));
                assert!(st.freq_hz.is_finite() && st.freq_hz >= 0.0);
                assert!(st.manifold.iter().flatten().all(|v| v.is_finite()));
            }
        }

        let mut h = ContactHysteresis::default();
        let mut frame = PoseFrame::new(28);
        frame.contact = ContactFlags::LEFT_HAND;
        let _ = apply_aux_to_pose_frame(&mut h, &bad_aux[0], f32::NAN, &mut frame);
        assert_eq!(frame.contact, ContactFlags::LEFT_HAND);
        assert_eq!(frame.phase.freq_hz, 0.0);
        assert_eq!(frame.phase.cycle, 0.0);
    }

    #[test]
    fn apply_aux_preserves_non_foot_bits_and_feeds_flow_engine_phase() {
        let mut h = ContactHysteresis::default();
        let mut frame = PoseFrame::new(28);
        let non_foot = ContactFlags(
            ContactFlags::LEFT_HAND.0
                | ContactFlags::PELVIS_SEAT.0
                | ContactFlags::LEFT_EDGE.0
                | ContactFlags::RIGHT_FOOT.0, // stale foot bit should be cleared
        );
        frame.contact = non_foot;

        let aux = PhaseContactAux {
            sin_phase: 1.0,
            cos_phase: 0.0,
            left_foot_contact: 0.92,
            right_foot_contact: 0.12,
        };
        let locks = apply_aux_to_pose_frame(&mut h, &aux, 2.0, &mut frame);
        assert_eq!(locks, [true, false]);
        assert!(frame.contact.contains(ContactFlags::LEFT_FOOT));
        assert!(!frame.contact.contains(ContactFlags::RIGHT_FOOT));
        assert!(frame.contact.contains(ContactFlags::LEFT_HAND));
        assert!(frame.contact.contains(ContactFlags::PELVIS_SEAT));
        assert!(frame.contact.contains(ContactFlags::LEFT_EDGE));
        assert!((frame.phase.cycle - 0.25).abs() < 1e-5);

        // Verify the populated PoseFrame phase composes cleanly inside FlowEngine transitions
        // (which invoke preserve_contact_phase internally).
        let bus = FlowBus::default();
        let mut events = EventSink::default();
        let mut engine = FlowEngine::new(28);
        engine.set_layer(Box::new(StaticAuxSource { frame }));
        let mut out_a = PoseFrame::new(28);
        engine.step(&bus, 1.0 / 60.0, &mut out_a, &mut events);
        assert!((out_a.phase.cycle - 0.25).abs() < 1e-5);
        assert!(out_a.contact.contains(ContactFlags::LEFT_FOOT));

        let mut dst_frame = PoseFrame::new(28);
        dst_frame.hips = Vec3::new(0.0, 0.95, 0.0);
        dst_frame.phase.freq_hz = 2.0;
        engine.swap_base(Box::new(StaticAuxSource { frame: dst_frame }), FlowTransition::default());
        let mut out_b = PoseFrame::new(28);
        engine.step(&bus, 1.0 / 60.0, &mut out_b, &mut events);
        let expected_cycle = (0.25 + 2.0 / 60.0_f32).rem_euclid(1.0);
        assert!(
            (out_b.phase.cycle - expected_cycle).abs() < 1e-4,
            "got cycle={}, expected={expected_cycle}",
            out_b.phase.cycle
        );
        // Non-zero manifold energy preserved from source into destination.
        let energy = out_b.phase.manifold[0][0].powi(2) + out_b.phase.manifold[0][1].powi(2);
        assert!((energy - 1.0).abs() < 1e-4, "expected unit manifold energy, got {energy}");
    }
}
