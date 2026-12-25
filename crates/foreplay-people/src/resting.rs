// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The face someone has when they are doing nothing in particular.
//!
//! A face with every muscle off reads as a mask. A living one keeps a little
//! tone, more on one side than the other, and is never quite still: it blinks,
//! the eyes hop from spot to spot, the nostrils follow the breath.
//! [`RestingFace`] gives one person's own, the same every time for a seed:
//!
//! ```
//! use foreplay_people::{Expression, RestingFace};
//! let rest = RestingFace::of(7);
//! let picture = rest.still();                                  // for a still
//! let frame = rest.at(12.5);                                   // for a game
//! let smiling = rest.under(&Expression::Smile.muscles(), 12.5); // with a meaning
//! ```
//!
//! Only muscles move. The shape of the face stays as it is.

use crate::face::FaceMuscles;
use crate::person::Rng;

/// Seconds between the starts of two blinks, on average.
const BLINK_EVERY: f32 = 4.2;
/// Seconds the eyes stay on one spot, on average.
const LOOK_EVERY: f32 = 1.7;
/// Seconds of one breath.
const BREATH: f32 = 4.0;

/// Kind of transient micro-expression pulse layered onto [`RestingFace`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MicroPulseKind {
    FlashSmile,
    BrowFlash,
    SubtleTension,
    ContemptSmirk,
}

/// Zero-allocation timed micro-expression pulse evaluated smoothly over
/// `[start_s, start_s + duration_s]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MicroPulse {
    pub kind: MicroPulseKind,
    pub start_s: f32,
    pub duration_s: f32,
    pub peak: f32,
}

/// One person's face at rest.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RestingFace {
    /// The muscles that never quite let go.
    pub tone: FaceMuscles,
    /// How much it moves by itself: 0 holds still, 1 is natural.
    pub liveliness: f32,
    seed: u64,
}

impl RestingFace {
    /// Someone's own resting face, the same every time for a `seed`.
    #[must_use]
    pub fn of(seed: u64) -> Self {
        let mut r = Rng::new(seed ^ 0x4E57_FACE);
        // Both sides between `lo` and `hi`, one up to `lopsided` ahead.
        let mut pair = |lo: f32, hi: f32, lopsided: f32| {
            let both = lo + (hi - lo) * r.uniform();
            let side = 0.5 * lopsided * (2.0 * r.uniform() - 1.0);
            [(both + side).max(0.0), (both - side).max(0.0)]
        };
        let mut tone = FaceMuscles {
            // Corners of the mouth just up, eyes a little warm.
            zygomaticus_major: pair(0.13, 0.25, 0.10),
            orbicularis_oculi: pair(0.02, 0.09, 0.04),
            buccinator: pair(0.0, 0.12, 0.10),
            frontalis_inner: pair(0.0, 0.14, 0.06),
            frontalis_outer: pair(0.04, 0.20, 0.10),
            corrugator: pair(0.0, 0.04, 0.02),
            // Awake; one lid always hangs a touch lower.
            levator_palpebrae: pair(0.02, 0.09, 0.04),
            blink: pair(0.0, 0.02, 0.03),
            ..FaceMuscles::default()
        };
        tone.mouth_side = 0.08 * (2.0 * r.uniform() - 1.0);
        Self { tone, liveliness: 1.0, seed }
    }

    /// The best moment for a picture: eyes open, looking straight at whoever
    /// they are turned to.
    #[must_use]
    pub fn still(&self) -> FaceMuscles {
        self.tone
    }

    /// The face `t` seconds in, with blinks, small eye movements, subtle
    /// physiological gaze-to-lid follow, and breath. It starts out as
    /// [`RestingFace::still`].
    #[must_use]
    pub fn at(&self, t: f32) -> FaceMuscles {
        let live = if self.liveliness.is_finite() {
            self.liveliness.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let t = if t.is_finite() { t.max(0.0) } else { 0.0 };
        let mut m = self.tone;
        // Slow drift, each part at its own pace; 0 at the start.
        let drift = |salt: u32, seconds: f32| {
            let turn = std::f32::consts::TAU * (t / (seconds * (0.8 + 0.4 * self.random(salt, 0))));
            live * 0.5 * (turn.sin() + (1.0 - (0.37 * turn).cos()))
        };
        let brow = drift(1, 11.0);
        let mouth = drift(2, 14.0);
        for k in 0..2 {
            let more = |v: f32, by: f32| (v + by).max(0.0);
            m.frontalis_inner[k] = more(m.frontalis_inner[k], 0.05 * brow);
            m.frontalis_outer[k] = more(m.frontalis_outer[k], 0.05 * brow);
            m.zygomaticus_major[k] = more(m.zygomaticus_major[k], 0.04 * mouth);
            m.lip_press[k] = more(0.0, 0.08 * drift(3, 9.0));
        }
        // In through the nose: quick in, slow out.
        let phase = (t / BREATH).fract();
        let breath = if phase < 0.4 { smooth(phase / 0.4) } else { 1.0 - smooth((phase - 0.4) / 0.6) };
        m.nostril_flare = [0.22 * live * breath; 2];

        let [side, up] = self.gaze(t).map(|v| v * live);
        m.look_side = [side; 2];
        m.look_up = [up; 2];

        // Single unified blink layer + subtle physiological gaze-to-lid follow:
        // upward glances lift the upper lid slightly (gated off during an active blink);
        // downward glances gently drape the lid without stacking on top of a blink.
        let shut = (self.blink(t) * live).clamp(0.0, 1.0);
        let gaze_lift = up.max(0.0) * 0.28 * (1.0 - shut);
        let gaze_drape = (-up).max(0.0) * 0.24;
        let lid_shut = shut.max(gaze_drape).clamp(0.0, 1.0);
        for k in 0..2 {
            m.levator_palpebrae[k] = (m.levator_palpebrae[k] + gaze_lift).clamp(0.0, 1.0);
            let base_blink = m.blink[k].clamp(0.0, 1.0);
            m.blink[k] = (base_blink + (1.0 - base_blink) * lid_shut).clamp(0.0, 1.0);
        }
        m
    }

    /// Like [`RestingFace::at`], with an optional zero-allocation [`MicroPulse`]
    /// smoothly layered over `[start_s, start_s + duration_s]`.
    #[must_use]
    pub fn at_with_pulse(&self, t: f32, pulse: Option<MicroPulse>) -> FaceMuscles {
        let mut m = self.at(t);
        if let Some(p) = pulse {
            self.apply_pulse(t, p, &mut m);
        }
        m
    }

    /// `meant` on top of this face: the stronger the expression, the less of
    /// the resting tone is left. Blinks, glances and breath go on underneath,
    /// except where `meant` moves the eyes itself.
    #[must_use]
    pub fn under(&self, meant: &FaceMuscles, t: f32) -> FaceMuscles {
        let meant = &sanitize_muscles(meant);
        let nothing = FaceMuscles::default();
        if *meant == nothing {
            return self.at(t);
        }
        let mut live = self.at(t);
        let (still, own_look) = (self.still(), meant.look_side != [0.0; 2] || meant.look_up != [0.0; 2]);
        let blink_only = (self.blink(if t.is_finite() { t.max(0.0) } else { 0.0 })
            * if self.liveliness.is_finite() {
                self.liveliness.clamp(0.0, 1.0)
            } else {
                0.0
            })
        .clamp(0.0, 1.0);
        let shut = [0, 1].map(|k| {
            if own_look {
                blink_only
            } else {
                let denom = (1.0 - still.blink[k]).max(1e-6);
                ((live.blink[k] - still.blink[k]) / denom).clamp(0.0, 1.0)
            }
        });
        let (side, up) = (live.look_side, live.look_up);
        live.blink = still.blink;
        live.look_side = [0.0; 2];
        live.look_up = [0.0; 2];
        let left = 1.0 - smooth(effort(meant) / 0.6);
        // The sum of the two, without a list of every muscle.
        let mut m = nothing.lerp(&meant.lerp(&nothing.lerp(&live, left), 0.5), 2.0);
        for k in 0..2 {
            m.blink[k] = m.blink[k].max(shut[k]).clamp(0.0, 1.0);
            if !own_look {
                m.look_side[k] = side[k];
                m.look_up[k] = up[k];
            }
        }
        m
    }

    /// Like [`RestingFace::under`], with an optional zero-allocation [`MicroPulse`]
    /// smoothly layered over `[start_s, start_s + duration_s]`.
    #[must_use]
    pub fn under_with_pulse(
        &self,
        expr: &FaceMuscles,
        t: f32,
        pulse: Option<MicroPulse>,
    ) -> FaceMuscles {
        let mut m = self.under(expr, t);
        if let Some(p) = pulse {
            self.apply_pulse(t, p, &mut m);
        }
        m
    }

    fn apply_pulse(&self, t: f32, pulse: MicroPulse, m: &mut FaceMuscles) {
        if !t.is_finite()
            || !pulse.start_s.is_finite()
            || !pulse.duration_s.is_finite()
            || !pulse.peak.is_finite()
            || pulse.duration_s <= 0.0
            || pulse.peak <= 0.0
        {
            return;
        }
        let u = (t - pulse.start_s) / pulse.duration_s;
        if u <= 0.0 || u >= 1.0 {
            return;
        }
        // Organic C1-smooth bell: quick rise to peak at 30%, softer release to 0.
        let env = if u < 0.30 {
            smooth(u / 0.30)
        } else {
            1.0 - smooth((u - 0.30) / 0.70)
        };
        let w = (env * pulse.peak.clamp(0.0, 1.0)).clamp(0.0, 1.0);
        if w <= 1e-6 {
            return;
        }

        let left_dom = self.random(30, 0) < 0.5;
        let asym = 0.78 + 0.16 * self.random(31, 0);
        let (wl, wr) = if left_dom { (w, w * asym) } else { (w * asym, w) };
        let add01 = |v: &mut f32, delta: f32| {
            *v = (*v + delta).clamp(0.0, 1.0);
        };

        match pulse.kind {
            MicroPulseKind::FlashSmile => {
                add01(&mut m.zygomaticus_major[0], 0.55 * wl);
                add01(&mut m.zygomaticus_major[1], 0.55 * wr);
                add01(&mut m.orbicularis_oculi[0], 0.22 * wl);
                add01(&mut m.orbicularis_oculi[1], 0.22 * wr);
                add01(&mut m.cheek_raiser[0], 0.26 * wl);
                add01(&mut m.cheek_raiser[1], 0.26 * wr);
            }
            MicroPulseKind::BrowFlash => {
                add01(&mut m.frontalis_inner[0], 0.60 * wl);
                add01(&mut m.frontalis_inner[1], 0.60 * wr);
                add01(&mut m.frontalis_outer[0], 0.55 * wl);
                add01(&mut m.frontalis_outer[1], 0.55 * wr);
                add01(&mut m.levator_palpebrae[0], 0.24 * wl * (1.0 - m.blink[0].clamp(0.0, 1.0)));
                add01(&mut m.levator_palpebrae[1], 0.24 * wr * (1.0 - m.blink[1].clamp(0.0, 1.0)));
            }
            MicroPulseKind::SubtleTension => {
                add01(&mut m.corrugator[0], 0.48 * wl);
                add01(&mut m.corrugator[1], 0.48 * wr);
                add01(&mut m.lip_press[0], 0.36 * wl);
                add01(&mut m.lip_press[1], 0.36 * wr);
                add01(&mut m.lip_tighten[0], 0.24 * wl);
                add01(&mut m.lip_tighten[1], 0.24 * wr);
                add01(&mut m.mentalis, 0.20 * w);
            }
            MicroPulseKind::ContemptSmirk => {
                let side = usize::from(!left_dom);
                add01(&mut m.zygomaticus_major[side], 0.62 * w);
                add01(&mut m.buccinator[side], 0.35 * w);
                add01(&mut m.lip_tighten[side], 0.25 * w);
                let sign = if left_dom { 1.0 } else { -1.0 };
                m.mouth_side = (m.mouth_side + sign * 0.22 * w).clamp(-1.0, 1.0);
            }
        }
    }

    /// How shut the lids are, 0..1.
    fn blink(&self, t: f32) -> f32 {
        let slot = (t / BLINK_EVERY) as u32;
        // Late enough in its slot that the first picture has open eyes.
        let start = |s: u32| (s as f32 + 0.25 + 0.6 * self.random(10, s)) * BLINK_EVERY;
        let one = |since: f32| {
            // Shuts in a tenth of a second, opens in twice that.
            if since < 0.0 {
                0.0
            } else if since < 0.09 {
                smooth(since / 0.09)
            } else if since < 0.13 {
                1.0
            } else {
                1.0 - smooth((since - 0.13) / 0.2)
            }
        };
        let since = t - start(slot);
        // Now and then two in a row.
        let twice = if self.random(11, slot) < 0.15 { one(since - 0.38) } else { 0.0 };
        one(since).max(twice)
    }

    /// Where the eyes are, sideways and up, in the units of
    /// [`FaceMuscles::look_side`] and [`FaceMuscles::look_up`].
    fn gaze(&self, t: f32) -> [f32; 2] {
        let t = if t.is_finite() {
            t.clamp(0.0, 1.0e7)
        } else {
            0.0
        };
        let start = |s: u32| if s == 0 { 0.0 } else { (s as f32 + 0.7 * (self.random(20, s) - 0.5)) * LOOK_EVERY };
        let mut slot = (t / LOOK_EVERY) as u32;
        if t >= start(slot.saturating_add(1)) {
            slot = slot.saturating_add(1);
        } else if t < start(slot) {
            slot = slot.saturating_sub(1);
        }
        let spot = |s: u32| {
            if s == 0 {
                return [0.0; 2];
            }
            // Mostly from eye to eye and to the mouth of whoever is in front;
            // sometimes away, and back again.
            let away = s % 2 == 1 && self.random(21, s) < 0.3;
            let (wide, tall) = if away { (0.42, 0.22) } else { (0.045, 0.05) };
            [wide * (2.0 * self.random(22, s) - 1.0), tall * (2.0 * self.random(23, s) - 1.2)]
        };
        let (to, from) = (spot(slot), spot(slot.saturating_sub(1)));
        // The eyes jump; they do not glide.
        let k = smooth((t - start(slot)) / 0.05);
        [0, 1].map(|i| from[i] + (to[i] - from[i]) * k)
    }

    /// 0..1, the same every time for a person, a use and a moment.
    fn random(&self, salt: u32, n: u32) -> f32 {
        let key = u64::from(salt) << 32 | u64::from(n);
        Rng::new(self.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ key.wrapping_mul(0xD1B5_4A32_D192_ED03)).uniform()
    }
}

fn smooth(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

fn sanitize_muscles(m: &FaceMuscles) -> FaceMuscles {
    let u = |v: f32| if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
    let b = |v: f32| if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 };
    let u2 = |a: [f32; 2]| [u(a[0]), u(a[1])];
    let b2 = |a: [f32; 2]| [b(a[0]), b(a[1])];
    FaceMuscles {
        frontalis_inner: u2(m.frontalis_inner),
        frontalis_outer: u2(m.frontalis_outer),
        corrugator: u2(m.corrugator),
        levator_palpebrae: u2(m.levator_palpebrae),
        orbicularis_oculi: u2(m.orbicularis_oculi),
        blink: u2(m.blink),
        levator_labii_alaeque_nasi: u2(m.levator_labii_alaeque_nasi),
        levator_labii: u2(m.levator_labii),
        zygomaticus_major: u2(m.zygomaticus_major),
        buccinator: u2(m.buccinator),
        depressor_anguli_oris: u2(m.depressor_anguli_oris),
        depressor_labii: u2(m.depressor_labii),
        risorius: u2(m.risorius),
        orbicularis_oris: u2(m.orbicularis_oris),
        cheek_raiser: u2(m.cheek_raiser),
        cheek_puff: u2(m.cheek_puff),
        cheek_suck: u2(m.cheek_suck),
        funnel: u2(m.funnel),
        roll_upper_lip: u2(m.roll_upper_lip),
        roll_lower_lip: u2(m.roll_lower_lip),
        lip_press: u2(m.lip_press),
        lip_tighten: u2(m.lip_tighten),
        lips_together: u2(m.lips_together),
        zygomaticus_minor: u2(m.zygomaticus_minor),
        nostril_flare: u2(m.nostril_flare),
        nostril_press: u2(m.nostril_press),
        look_side: b2(m.look_side),
        look_up: b2(m.look_up),
        mentalis: u(m.mentalis),
        jaw_open: u(m.jaw_open),
        upper_lip_shrug: u(m.upper_lip_shrug),
        jaw_side: b(m.jaw_side),
        jaw_forward: u(m.jaw_forward),
        mouth_side: b(m.mouth_side),
        tongue_out: u(m.tongue_out),
        tongue_side: b(m.tongue_side),
        tongue_up: b(m.tongue_up),
    }
}

/// The strongest muscle of an expression, leaving out where the eyes look.
fn effort(m: &FaceMuscles) -> f32 {
    let pairs = [
        m.frontalis_inner, m.frontalis_outer, m.corrugator, m.levator_palpebrae, m.orbicularis_oculi,
        m.levator_labii_alaeque_nasi, m.levator_labii, m.zygomaticus_major, m.buccinator,
        m.depressor_anguli_oris, m.depressor_labii, m.risorius, m.orbicularis_oris, m.cheek_raiser,
        m.cheek_puff, m.cheek_suck, m.funnel, m.roll_upper_lip, m.roll_lower_lip, m.lip_press,
        m.lip_tighten, m.lips_together, m.zygomaticus_minor, m.nostril_flare, m.nostril_press,
    ];
    let single = [m.mentalis, m.jaw_open, m.upper_lip_shrug, m.jaw_side, m.jaw_forward, m.mouth_side, m.tongue_out.max(0.0)];
    pairs.into_iter().flatten().chain(single).fold(0.0, |a, v| a.max(v.abs()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::face::Expression;

    #[test]
    fn everyone_rests_their_own_way_and_a_little_unevenly() {
        let all: Vec<_> = (0..40).map(RestingFace::of).collect();
        assert_eq!(all[3], RestingFace::of(3));
        for (i, a) in all.iter().enumerate() {
            let m = a.still();
            assert!(all[..i].iter().all(|b| b.tone != a.tone));
            assert_ne!(m.zygomaticus_major[0], m.zygomaticus_major[1]);
            assert!(effort(&m) < 0.35, "{m:?} is an expression, not a rest");
            // Not sleepy, not staring off, and the lips stay together.
            assert!(m.blink.iter().all(|v| *v < 0.1) && m.look_side == [0.0; 2] && m.jaw_open == 0.0);
        }
    }

    #[test]
    fn it_blinks_glances_and_breathes_without_jumps() {
        for seed in 0..12 {
            let face = RestingFace::of(seed);
            let start = face.at(0.0);
            assert!((start.zygomaticus_major[0] - face.tone.zygomaticus_major[0]).abs() < 1e-6 && start.blink == face.tone.blink);
            let (mut blinks, mut shut, mut looks, mut flare) = (0, false, 0.0_f32, 0.0_f32);
            let mut before = start;
            for i in 1..=60 * 240 {
                let m = face.at(i as f32 / 240.0);
                assert!((m.blink[0] - before.blink[0]).abs() < 0.12, "the lids jump at {i}");
                assert!((m.look_side[0] - before.look_side[0]).abs() < 0.13, "the eyes jump at {i}");
                blinks += i32::from(m.blink[0] > 0.95 && !shut);
                shut = m.blink[0] > 0.95;
                looks = looks.max(m.look_side[0].abs());
                flare = flare.max(m.nostril_flare[0]);
                before = m;
            }
            assert!((10..=25).contains(&blinks), "{blinks} blinks a minute");
            assert!(looks > 0.02 && looks < 0.45 && flare > 0.2, "{looks} {flare}");
            assert_eq!(RestingFace { liveliness: 0.0, ..face }.at(7.3).look_side, [0.0; 2]);
        }
    }

    #[test]
    fn a_strong_expression_takes_over_and_the_eyes_live_on() {
        let face = RestingFace::of(5);
        let smile = Expression::BigSmile.muscles();
        let m = face.under(&smile, 0.0);
        assert!((m.zygomaticus_major[0] - smile.zygomaticus_major[0]).abs() < 1e-5);
        assert!(m.corrugator[0] < 1e-6);
        let shuts = (0..6000).any(|i| face.under(&smile, i as f32 * 0.01).blink[1] > 0.99);
        assert!(shuts, "nobody smiles for a minute without blinking");
        let aside = FaceMuscles { look_side: [0.5; 2], ..FaceMuscles::default() };
        assert_eq!(face.under(&aside, 9.0).look_side, [0.5; 2]);
    }

    #[test]
    fn micro_pulse_flash_smile_blends_smoothly_and_returns_to_baseline() {
        let face = RestingFace::of(11);
        let neutral = FaceMuscles::default();
        let pulse = MicroPulse {
            kind: MicroPulseKind::FlashSmile,
            start_s: 2.0,
            duration_s: 0.40,
            peak: 0.85,
        };

        // Strictly identical to baseline before and after `[start_s, start_s + duration_s]`.
        assert_eq!(face.under_with_pulse(&neutral, 1.99, Some(pulse)), face.under(&neutral, 1.99));
        assert_eq!(face.under_with_pulse(&neutral, 2.00, Some(pulse)), face.under(&neutral, 2.00));
        assert_eq!(face.under_with_pulse(&neutral, 2.40, Some(pulse)), face.under(&neutral, 2.40));
        assert_eq!(face.under_with_pulse(&neutral, 2.41, Some(pulse)), face.under(&neutral, 2.41));

        // Smooth rise and decay inside window with clear smile peak.
        let mut prev_delta = 0.0f32;
        let mut max_delta = 0.0f32;
        let mut max_step = 0.0f32;
        for i in 0..=80 {
            let t = 2.0 + i as f32 * 0.005;
            let base = face.under(&neutral, t);
            let with_p = face.under_with_pulse(&neutral, t, Some(pulse));
            let delta = (with_p.zygomaticus_major[0] - base.zygomaticus_major[0])
                .max(with_p.zygomaticus_major[1] - base.zygomaticus_major[1]);
            assert!(delta >= -1e-6, "pulse should not subtract smile: {delta}");
            max_delta = max_delta.max(delta);
            max_step = max_step.max((delta - prev_delta).abs());
            prev_delta = delta;
        }
        assert!(max_delta > 0.35, "expected clear FlashSmile lift: {max_delta}");
        assert!(max_step < 0.08, "expected smooth pulse transitions: {max_step}");

        // Exercise all pulse variants through `at_with_pulse` without panics or out-of-range values.
        for kind in [
            MicroPulseKind::FlashSmile,
            MicroPulseKind::BrowFlash,
            MicroPulseKind::SubtleTension,
            MicroPulseKind::ContemptSmirk,
        ] {
            let p = MicroPulse { kind, start_s: 1.0, duration_s: 0.30, peak: 1.0 };
            let m = face.at_with_pulse(1.09, Some(p));
            assert!(m.blink[0].is_finite() && m.blink[0] <= 1.0);
            assert!(m.blink[1].is_finite() && m.blink[1] <= 1.0);
        }
    }

    #[test]
    fn unified_blink_layer_never_double_blinks_exceeds_one_or_produces_nan() {
        let face = RestingFace::of(23);
        let expr_blink = Expression::Blink.muscles();
        let expr_smile = Expression::Smile.muscles();
        let pulse = MicroPulse {
            kind: MicroPulseKind::BrowFlash,
            start_s: 1.5,
            duration_s: 0.35,
            peak: 0.9,
        };

        let mut saw_up_lift = false;
        let mut saw_down_drape = false;
        for i in 0..=8000 {
            let t = i as f32 * 0.01;
            let at = face.at(t);
            let under_smile = face.under(&expr_smile, t);
            let under_pulse = face.under_with_pulse(&expr_smile, t, Some(pulse));
            let under_blink = face.under(&expr_blink, t);

            // Micro-pulse must never inject a second blink layer.
            assert_eq!(under_pulse.blink, under_smile.blink);

            // Gaze-to-lid follow: verify upward lift and downward drape occur when not blinking.
            if at.blink[0] < 0.25 && at.look_up[0] > 0.02 && at.levator_palpebrae[0] > face.tone.levator_palpebrae[0] + 0.005 {
                saw_up_lift = true;
            }
            if at.blink[0] < 0.25 && at.look_up[0] < -0.02 && at.blink[0] > face.tone.blink[0] + 0.004 {
                saw_down_drape = true;
            }

            for m in [at, under_smile, under_pulse, under_blink] {
                for k in 0..2 {
                    assert!(
                        m.blink[k].is_finite() && (0.0..=1.0).contains(&m.blink[k]),
                        "blink out of bounds at t={t}: {:?}",
                        m.blink
                    );
                    assert!(m.levator_palpebrae[k].is_finite() && (0.0..=1.0).contains(&m.levator_palpebrae[k]));
                }
            }
        }
        assert!(saw_up_lift, "expected upward gaze to lift upper lids subtly");
        assert!(saw_down_drape, "expected downward gaze to drape upper lids subtly");

        // Non-finite inputs stay strictly finite and bounded.
        let wild_pulse = MicroPulse {
            kind: MicroPulseKind::FlashSmile,
            start_s: f32::NAN,
            duration_s: f32::INFINITY,
            peak: f32::NAN,
        };
        let wild_face = RestingFace { liveliness: f32::NAN, ..face };
        for t in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -5.0] {
            let m = wild_face.under_with_pulse(&expr_blink, t, Some(wild_pulse));
            assert!(m.blink[0].is_finite() && (0.0..=1.0).contains(&m.blink[0]));
            assert!(m.blink[1].is_finite() && (0.0..=1.0).contains(&m.blink[1]));
        }
    }
}
