// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! What a feeling does to a talking face, learned from filmed actors.
//!
//! [`Mood::colour`] takes a face that talks ([`crate::speech::Talk`]) and adds
//! the feeling it talks with: brows, lids, cheeks, nose and mouth from a little
//! before the first word until after the last, how far the mouth opens, and
//! how the head is held and moves.
//!
//! Measured on 1,440 clips of 24 actors who each say the same two sentences in
//! eight ways, normally and strongly, against the same actor saying them
//! without feeling (face tracking of RAVDESS,
//! <https://zenodo.org/records/3255102>). Only averages are here, and the three
//! main ways in which the actors differ, so that no two people are angry alike.
//! With one actor left out, the averages of the others name that actor's
//! feeling right in 69 of 100 cases; guessing gives 14. Single clips that those
//! averages take for another feeling were left out of what is here.

use std::f32::consts::PI;
use std::sync::OnceLock;

use crate::face_instinct::FaceMuscleState;

/// A feeling someone talks with.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Feeling {
    Calm,
    Happy,
    Sad,
    Angry,
    Afraid,
    Disgusted,
    Surprised,
}

impl Feeling {
    pub const ALL: [Self; 7] =
        [Self::Calm, Self::Happy, Self::Sad, Self::Angry, Self::Afraid, Self::Disgusted, Self::Surprised];

    #[must_use]
    pub fn name(self) -> &'static str {
        ["calm", "happy", "sad", "angry", "afraid", "disgusted", "surprised"][self as usize]
    }
}

/// A feeling, how strong, and whose.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mood {
    pub feeling: Feeling,
    /// 0 none, 0.5 as people normally show it, 1 strong.
    pub strength: f32,
    /// The same number feels the same way every time.
    pub person: u64,
}

/// A moment of someone talking with a feeling.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Felt {
    pub face: FaceMuscleState,
    /// How the head is turned from where it rests, degrees: down, to the
    /// person's left, and leaning to the person's left.
    pub head: [f32; 3],
}

const FEELINGS: usize = 7;
/// Moments: 0.6, 0.4 and 0.2 s before the first word, five over the words, and
/// 0.2, 0.4 and 0.6 s after the last.
const KNOTS: usize = 11;
const MUSCLES: usize = 14;
const STYLES: usize = 3;
/// Mouth, then head: mean, spread, speed; then how much each muscle varies.
const LIFE: usize = 1 + 9 + MUSCLES;
/// Muscle channels (left; right is the next, unless alone) of what was tracked.
const TO: [(usize, bool); MUSCLES] = [
    (0, true),   // AU1 frontalis_inner
    (2, true),   // AU2 frontalis_outer
    (4, true),   // AU4 corrugator
    (6, true),   // AU5 levator_palpebrae
    (28, true),  // AU6 cheek_raiser
    (8, true),   // AU7 orbicularis_oculi
    (12, true),  // AU9 levator_labii_alaeque_nasi
    (14, true),  // AU10 levator_labii
    (16, true),  // AU12 zygomaticus_major
    (18, true),  // AU14 buccinator
    (20, true),  // AU15 depressor_anguli_oris
    (56, false), // AU17 mentalis
    (24, true),  // AU20 risorius
    (42, true),  // AU23 lip_tighten
];

/// In muscle strength, 0 to 1. GUESS: what the actors reached in 1 of 50
/// moments of strong feeling is 0.85, for each muscle.
struct Learned {
    /// `[feeling][normal, strong][knot][muscle]`
    face: Vec<f32>,
    /// `[feeling][style][muscle]`
    styles: Vec<f32>,
    /// `[feeling][normal, strong][LIFE]`
    life: Vec<f32>,
}

fn learned() -> &'static Learned {
    static LEARNED: OnceLock<Learned> = OnceLock::new();
    LEARNED.get_or_init(|| {
        let body = include_bytes!("feeling.bin").strip_prefix(b"FPFEEL01").expect("feeling.bin");
        let mut all = body.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        let mut take = |n: usize| all.by_ref().take(n).collect::<Vec<_>>();
        let l = Learned {
            face: take(FEELINGS * 2 * KNOTS * MUSCLES),
            styles: take(FEELINGS * STYLES * MUSCLES),
            life: take(FEELINGS * 2 * LIFE),
        };
        assert!(l.life.len() == FEELINGS * 2 * LIFE && all.next().is_none(), "feeling.bin");
        l
    })
}

fn random(seed: u64, k: u64) -> f32 {
    let mut z = seed.wrapping_add((k + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) >> 40) as f32 / (1_u64 << 24) as f32
}

/// Smooth movement without a pattern; mean 0, spread about 1, `per_s` swings a
/// second.
fn sway(seed: u64, t: f32, per_s: f32) -> f32 {
    (0..4_u64)
        .map(|k| {
            let pace = per_s * (0.5 + 0.33 * k as f32 + 0.3 * random(seed, 2 * k));
            (2.0 * PI * (pace * t + random(seed, 2 * k + 1))).sin()
        })
        .sum::<f32>()
        / 2.0_f32.sqrt()
}

fn smooth01(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// First and last moment the mouth is at work, seconds.
fn words(talk: &[FaceMuscleState], fps: f32) -> Option<(f32, f32)> {
    let busy = |f: &FaceMuscleState| [57, 14, 22, 26, 34].iter().any(|&k| f.values[k] > 0.06);
    let first = talk.iter().position(busy)?;
    let last = talk.iter().rposition(busy)?;
    Some((first as f32 / fps, (last + 1) as f32 / fps))
}

impl Mood {
    /// `talk`, `fps` frames a second, said with this feeling. A face that says
    /// nothing gets the feeling as it is around words.
    #[must_use]
    pub fn colour(&self, talk: &[FaceMuscleState], fps: f32) -> Vec<Felt> {
        let strength = if self.strength.is_finite() { self.strength.clamp(0.0, 1.0) } else { 0.0 };
        if !(fps.is_finite() && fps > 0.0) || strength == 0.0 {
            return talk.iter().map(|f| Felt { face: *f, head: [0.0; 3] }).collect();
        }
        let l = learned();
        let which = self.feeling as usize;
        // From nothing to normal, then from normal to strong.
        let [normal, strong] = [(2.0 * strength).min(2.0 - 2.0 * strength), (2.0 * strength - 1.0).max(0.0)];
        let two = |all: &[f32], n: usize, i: usize| {
            normal * all[2 * n * which + i] + strong * all[2 * n * which + n + i]
        };
        let own: [f32; MUSCLES] = std::array::from_fn(|m| {
            let part = |s: usize| {
                // Box-Muller, within what the actors did.
                let [a, b] = [0, 1].map(|k| random(self.person ^ 0xFEE1, (2 * s + k) as u64));
                let z = (-2.0 * a.max(1e-6).ln()).sqrt() * (2.0 * PI * b).cos();
                z.clamp(-1.5, 1.5) * l.styles[(which * STYLES + s) * MUSCLES + m]
            };
            strength * (0..STYLES).map(part).sum::<f32>()
        });
        let life = |i: usize| two(&l.life, LIFE, i);
        let mouth = 1.0 + (life(0) - normal - strong).clamp(-0.3, 0.7);
        let end = talk.len() as f32 / fps;
        let (from, to) = words(talk, fps).unwrap_or((0.0, end));
        let to = to.max(from + 0.3);
        let seed = self.person ^ ((which as u64) << 32);
        talk.iter()
            .enumerate()
            .map(|(i, f)| {
                let t = (i as f32 + 0.5) / fps;
                let knot = if t < from {
                    3.0 - (from - t) / 0.2
                } else if t > to {
                    7.0 + (t - to) / 0.2
                } else {
                    3.0 + 4.0 * (t - from) / (to - from)
                };
                let knot = knot.clamp(0.0, (KNOTS - 1) as f32);
                let (a, b) = (knot as usize, (knot as usize + 1).min(KNOTS - 1));
                let mut face = *f;
                // Lips that press together for m, b and p stay together.
                let met = f.values[44].clamp(0.0, 1.0);
                for k in [57, 14, 15, 34, 35] {
                    face.values[k] *= mouth;
                }
                for (m, &(to, both)) in TO.iter().enumerate() {
                    let at = |k: usize| two(&l.face, KNOTS * MUSCLES, k * MUSCLES + m);
                    let mean = at(a) + (at(b) - at(a)) * smooth01(knot.fract());
                    let wobble = 0.6 * life(10 + m) * sway(seed ^ (m as u64 * 7919), t, 0.7);
                    // Nobody is without the feeling because of how they are.
                    let own = own[m].clamp(-0.1 - 0.3 * mean.abs(), 0.1 + 0.5 * mean.abs());
                    let v = mean + own + wobble.clamp(-0.3 * mean.abs(), 0.5 * mean.abs());
                    // Narrowed eyes still see whom they talk to.
                    let v = if to == 8 { v.min(0.3) } else { v };
                    let v = if matches!(to, 12 | 14) { v * (1.0 - 0.7 * met) } else { v };
                    face.values[to] = (face.values[to] + v).clamp(0.0, 1.0);
                    if both {
                        face.values[to + 1] = (face.values[to + 1] + v).clamp(0.0, 1.0);
                    }
                }
                face.sanitized();
                let on = smooth01((t - from + 0.4) / 0.6);
                let head = std::array::from_fn(|k| {
                    let [mean, spread, speed] = [life(1 + k), life(4 + k), life(7 + k)];
                    // A swing of this spread is this fast at so many a second.
                    let per_s = (speed / (spread.max(0.05) * 5.7)).clamp(0.2, 1.6);
                    on * (mean + spread * sway(seed ^ (k as u64 + 101), t, per_s).clamp(-1.6, 1.6))
                });
                Felt { face, head }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::speech::{Phone, Talk, spell};

    const TEXT: &str = "Maybe we should show Bob the moon";

    fn talk() -> Vec<FaceMuscleState> {
        Talk::builtin().say(&spell(TEXT, 2.4), 2.4, 60.0)
    }

    fn mean(mood: Mood, k: usize) -> f32 {
        let all = mood.colour(&talk(), 60.0);
        all.iter().map(|f| f.face.values[k]).sum::<f32>() / all.len() as f32
    }

    fn average(feeling: Feeling, strength: f32, k: usize) -> f32 {
        (0..12).map(|person| mean(Mood { feeling, strength, person }, k)).sum::<f32>() / 12.0
    }

    #[test]
    fn feelings_show_where_they_should() {
        use Feeling as F;
        let strongest = |k: usize| {
            let of = |f: &F| average(*f, 1.0, k);
            *F::ALL.iter().max_by(|a, b| of(a).total_cmp(&of(b))).unwrap()
        };
        assert_eq!(strongest(16), F::Happy, "smile");
        assert_eq!(strongest(28), F::Happy, "cheeks");
        assert_eq!(strongest(4), F::Disgusted, "frown");
        assert_eq!(strongest(12), F::Disgusted, "nose");
        assert!([F::Surprised, F::Afraid].contains(&strongest(6)), "wide eyes");
        assert_eq!(strongest(0), F::Afraid, "inner brows");
        assert!(average(F::Happy, 1.0, 16) > average(F::Happy, 0.5, 16));
        assert!(average(F::Angry, 1.0, 57) > 1.3 * average(F::Calm, 0.0, 57), "an angry mouth opens wider");
    }

    #[test]
    fn lips_still_meet_and_nothing_jumps() {
        let sounds = spell(TEXT, 2.4);
        let plain = talk();
        for feeling in Feeling::ALL {
            for person in 0..4 {
                let all = Mood { feeling, strength: 1.0, person }.colour(&plain, 60.0);
                assert_eq!(all, Mood { feeling, strength: 1.0, person }.colour(&plain, 60.0));
                for s in sounds.iter().filter(|s| matches!(s.phone, Phone::M | Phone::B | Phone::P)) {
                    let f = &all[((s.start + s.end) * 30.0) as usize + 1].face.values;
                    assert!(f[44] > 0.9 && f[14] < 0.35 && f[22] < 0.1, "{feeling:?} {} {}", f[14], f[22]);
                }
                for w in all.windows(2) {
                    assert!((0..3).all(|k| (w[1].head[k] - w[0].head[k]).abs() < 1.0));
                    assert!((0..12).all(|k| (w[1].face.values[k] - w[0].face.values[k]).abs() < 0.05));
                }
                assert!(all.iter().all(|f| f.head.iter().all(|d| d.abs() < 20.0)));
            }
        }
    }

    #[test]
    fn no_feeling_and_nonsense() {
        let plain = talk();
        let mood = |strength| Mood { feeling: Feeling::Sad, strength, person: 1 };
        assert!(mood(0.0).colour(&plain, 60.0).iter().zip(&plain).all(|(a, b)| a.face == *b && a.head == [0.0; 3]));
        assert_eq!(mood(f32::NAN).colour(&plain, 60.0).len(), plain.len());
        assert_eq!(mood(1.0).colour(&plain, f32::NAN).len(), plain.len());
        assert!(mood(1.0).colour(&[], 60.0).is_empty());
        let quiet = mood(1.0).colour(&[FaceMuscleState::neutral(); 60], 30.0);
        assert!(quiet[30].face.values[4] > 0.05);
    }
}
