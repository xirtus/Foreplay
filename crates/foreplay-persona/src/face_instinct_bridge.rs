// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Lossless 65-channel bridge connecting `foreplay-motion`'s isolated
//! `/rig/biped/face` [`FaceInstinct`], [`SpeechVisemeDriver`], and
//! [`FaceMicroLife`] directly onto `foreplay-persona`'s newest face set
//! ([`latest_cast`] / [`default_cast_member`]) and [`FaceMuscles`].

use foreplay_motion::{
    FaceContext, FaceInstinct, FaceMicroLife, FaceMuscleState, MicroExpressionKind, RigClass,
    SpeechVisemeDriver,
};
use foreplay_people::FaceMuscles;

use crate::face_cast::{CastMember, default_cast_member};

#[inline]
fn clean_unit(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
fn clean_bipolar(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

/// Converts the frozen 65-channel `foreplay-motion` [`FaceMuscleState`]
/// losslessly into `foreplay-people`'s [`FaceMuscles`].
#[must_use]
pub fn instinct_to_face_muscles(state: &FaceMuscleState) -> FaceMuscles {
    let v = &state.values;
    FaceMuscles {
        frontalis_inner: [clean_unit(v[0]), clean_unit(v[1])],
        frontalis_outer: [clean_unit(v[2]), clean_unit(v[3])],
        corrugator: [clean_unit(v[4]), clean_unit(v[5])],
        levator_palpebrae: [clean_unit(v[6]), clean_unit(v[7])],
        orbicularis_oculi: [clean_unit(v[8]), clean_unit(v[9])],
        blink: [clean_unit(v[10]), clean_unit(v[11])],
        levator_labii_alaeque_nasi: [clean_unit(v[12]), clean_unit(v[13])],
        levator_labii: [clean_unit(v[14]), clean_unit(v[15])],
        zygomaticus_major: [clean_unit(v[16]), clean_unit(v[17])],
        buccinator: [clean_unit(v[18]), clean_unit(v[19])],
        depressor_anguli_oris: [clean_unit(v[20]), clean_unit(v[21])],
        depressor_labii: [clean_unit(v[22]), clean_unit(v[23])],
        risorius: [clean_unit(v[24]), clean_unit(v[25])],
        orbicularis_oris: [clean_unit(v[26]), clean_unit(v[27])],
        cheek_raiser: [clean_unit(v[28]), clean_unit(v[29])],
        cheek_puff: [clean_unit(v[30]), clean_unit(v[31])],
        cheek_suck: [clean_unit(v[32]), clean_unit(v[33])],
        funnel: [clean_unit(v[34]), clean_unit(v[35])],
        roll_upper_lip: [clean_unit(v[36]), clean_unit(v[37])],
        roll_lower_lip: [clean_unit(v[38]), clean_unit(v[39])],
        lip_press: [clean_unit(v[40]), clean_unit(v[41])],
        lip_tighten: [clean_unit(v[42]), clean_unit(v[43])],
        lips_together: [clean_unit(v[44]), clean_unit(v[45])],
        zygomaticus_minor: [clean_unit(v[46]), clean_unit(v[47])],
        nostril_flare: [clean_unit(v[48]), clean_unit(v[49])],
        nostril_press: [clean_unit(v[50]), clean_unit(v[51])],
        look_side: [clean_bipolar(v[52]), clean_bipolar(v[53])],
        look_up: [clean_bipolar(v[54]), clean_bipolar(v[55])],
        mentalis: clean_unit(v[56]),
        jaw_open: clean_unit(v[57]),
        upper_lip_shrug: clean_unit(v[58]),
        jaw_side: clean_bipolar(v[59]),
        jaw_forward: clean_unit(v[60]),
        mouth_side: clean_bipolar(v[61]),
        tongue_out: clean_bipolar(v[62]),
        tongue_side: clean_bipolar(v[63]),
        tongue_up: clean_bipolar(v[64]),
    }
}

/// Converts `foreplay-people`'s [`FaceMuscles`] losslessly back into the
/// frozen 65-channel `foreplay-motion` [`FaceMuscleState`].
#[must_use]
pub fn face_muscles_to_instinct(m: &FaceMuscles) -> FaceMuscleState {
    let mut state = FaceMuscleState::neutral();
    state.values = [
        m.frontalis_inner[0],
        m.frontalis_inner[1],
        m.frontalis_outer[0],
        m.frontalis_outer[1],
        m.corrugator[0],
        m.corrugator[1],
        m.levator_palpebrae[0],
        m.levator_palpebrae[1],
        m.orbicularis_oculi[0],
        m.orbicularis_oculi[1],
        m.blink[0],
        m.blink[1],
        m.levator_labii_alaeque_nasi[0],
        m.levator_labii_alaeque_nasi[1],
        m.levator_labii[0],
        m.levator_labii[1],
        m.zygomaticus_major[0],
        m.zygomaticus_major[1],
        m.buccinator[0],
        m.buccinator[1],
        m.depressor_anguli_oris[0],
        m.depressor_anguli_oris[1],
        m.depressor_labii[0],
        m.depressor_labii[1],
        m.risorius[0],
        m.risorius[1],
        m.orbicularis_oris[0],
        m.orbicularis_oris[1],
        m.cheek_raiser[0],
        m.cheek_raiser[1],
        m.cheek_puff[0],
        m.cheek_puff[1],
        m.cheek_suck[0],
        m.cheek_suck[1],
        m.funnel[0],
        m.funnel[1],
        m.roll_upper_lip[0],
        m.roll_upper_lip[1],
        m.roll_lower_lip[0],
        m.roll_lower_lip[1],
        m.lip_press[0],
        m.lip_press[1],
        m.lip_tighten[0],
        m.lip_tighten[1],
        m.lips_together[0],
        m.lips_together[1],
        m.zygomaticus_minor[0],
        m.zygomaticus_minor[1],
        m.nostril_flare[0],
        m.nostril_flare[1],
        m.nostril_press[0],
        m.nostril_press[1],
        m.look_side[0],
        m.look_side[1],
        m.look_up[0],
        m.look_up[1],
        m.mentalis,
        m.jaw_open,
        m.upper_lip_shrug,
        m.jaw_side,
        m.jaw_forward,
        m.mouth_side,
        m.tongue_out,
        m.tongue_side,
        m.tongue_up,
    ];
    state.sanitized();
    state
}

/// Live neural facial controller bound to a Persona cast member (defaulting to
/// [`default_cast_member`] from the newest face set).
#[derive(Clone, Debug)]
pub struct LivingPersonaFace {
    pub cast: &'static CastMember,
    pub instinct: FaceInstinct,
    pub micro: FaceMicroLife,
    pub state: FaceMuscleState,
}

impl Default for LivingPersonaFace {
    fn default() -> Self {
        Self::new(default_cast_member(), FaceInstinct::train_default_starter(), 0x5F1E_2036)
    }
}

impl LivingPersonaFace {
    /// Creates a living facial controller for `cast` with an isolated
    /// `/rig/biped/face` [`FaceInstinct`] model and deterministic micro-life RNG.
    #[must_use]
    pub fn new(cast: &'static CastMember, instinct: FaceInstinct, seed: u64) -> Self {
        Self {
            cast,
            instinct,
            micro: FaceMicroLife::new(seed),
            state: FaceMuscleState::neutral(),
        }
    }

    /// Triggers a brief involuntary micro-expression (e.g. flash smile or tension).
    pub fn trigger_micro(&mut self, kind: MicroExpressionKind, peak: f32, duration_s: f32) {
        self.micro.trigger_micro(kind, peak, duration_s);
    }

    /// Advances the neural facial controller + micro-life by `dt_s` and returns
    /// Persona's [`FaceMuscles`] ready for `FaceStudio`, `FaceRig`, or `Person::set_face`.
    #[must_use]
    pub fn step(
        &mut self,
        ctx: &FaceContext,
        dt_s: f32,
        breath_phase: f32,
        arousal: f32,
    ) -> FaceMuscles {
        let _ = self
            .instinct
            .step_checked(&RigClass::BipedFace, ctx, &mut self.state, dt_s);
        self.micro
            .apply(dt_s, breath_phase, arousal, [ctx.gaze_x, ctx.gaze_y], &mut self.state);
        instinct_to_face_muscles(&self.state)
    }

    /// Synthesizes a co-articulated speech timeline with live micro-life overlaid
    /// directly as Persona [`FaceMuscles`] frames.
    #[must_use]
    pub fn speak_frames(&mut self, text: &str, duration_s: f32, fps: f32) -> Vec<FaceMuscles> {
        let mut raw = SpeechVisemeDriver::from_text(text, duration_s, fps);
        let safe_fps = if fps.is_finite() && fps > 0.0 { fps } else { 30.0 };
        let dt = 1.0 / safe_fps;
        for (i, st) in raw.iter_mut().enumerate() {
            let t = i as f32 * dt;
            let breath = (t * 0.28).rem_euclid(1.0);
            let gaze = [0.22 * (t * 1.4).sin(), 0.08 * (t * 0.9).cos()];
            self.micro.apply(dt, breath, 0.42, gaze, st);
        }
        raw.iter().map(instinct_to_face_muscles).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::face_cast::latest_cast;
    use foreplay_motion::FACE_MUSCLE_CHANNELS;

    #[test]
    fn all_65_channels_round_trip_losslessly() {
        let mut src = FaceMuscleState::neutral();
        for (i, slot) in src.values.iter_mut().enumerate() {
            let bipolar = matches!(i, 52..=55 | 59 | 61 | 63 | 64);
            *slot = if bipolar {
                -0.85 + 1.7 * (i as f32 / FACE_MUSCLE_CHANNELS as f32)
            } else {
                0.05 + 0.90 * (i as f32 / FACE_MUSCLE_CHANNELS as f32)
            };
        }
        let muscles = instinct_to_face_muscles(&src);
        let back = face_muscles_to_instinct(&muscles);
        for i in 0..FACE_MUSCLE_CHANNELS {
            assert!(
                (src.values[i] - back.values[i]).abs() < 1e-6,
                "channel {i} mismatch: {} vs {}",
                src.values[i],
                back.values[i]
            );
        }
    }

    #[test]
    fn living_persona_face_defaults_to_latest_cast_and_speaks() {
        let mut living = LivingPersonaFace::default();
        assert!(
            latest_cast().iter().any(|m| m.name == living.cast.name),
            "LivingPersonaFace::default() must use latest_cast()"
        );
        living.trigger_micro(MicroExpressionKind::FlashSmile, 0.7, 0.3);
        let frames = living.speak_frames("Hello world! Amazing to meet you.", 1.5, 30.0);
        assert!(frames.len() >= 40);
        assert!(frames.iter().any(|f| f.jaw_open > 0.15));
    }
}
