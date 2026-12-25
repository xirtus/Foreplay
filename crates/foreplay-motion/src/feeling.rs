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

/// One feeling at one strength in one person.
struct Way {
    which: usize,
    normal: f32,
    strong: f32,
    /// What only this person does, muscle by muscle.
    own: [f32; MUSCLES],
    seed: u64,
}

impl Way {
    fn new(feeling: Feeling, strength: f32, person: u64) -> Self {
        let l = learned();
        let which = feeling as usize;
        let own = std::array::from_fn(|m| {
            let part = |s: usize| {
                // Box-Muller, within what the actors did.
                let [a, b] = [0, 1].map(|k| random(person ^ 0xFEE1, (2 * s + k) as u64));
                let z = (-2.0 * a.max(1e-6).ln()).sqrt() * (2.0 * PI * b).cos();
                z.clamp(-1.5, 1.5) * l.styles[(which * STYLES + s) * MUSCLES + m]
            };
            strength * (0..STYLES).map(part).sum::<f32>()
        });
        // From nothing to normal, then from normal to strong.
        Self {
            which,
            normal: (2.0 * strength).min(2.0 - 2.0 * strength),
            strong: (2.0 * strength - 1.0).max(0.0),
            own,
            seed: person ^ ((which as u64) << 32),
        }
    }

    fn two(&self, all: &[f32], n: usize, i: usize) -> f32 {
        self.normal * all[2 * n * self.which + i] + self.strong * all[2 * n * self.which + n + i]
    }

    fn life(&self, i: usize) -> f32 {
        self.two(&learned().life, LIFE, i)
    }

    /// How much wider the mouth opens.
    fn mouth(&self) -> f32 {
        1.0 + (self.life(0) - self.normal - self.strong).clamp(-0.3, 0.7)
    }

    /// Muscle `m` around `knot` at time `t`; `life` is 1 while talking and 0
    /// for a face that holds what it shows.
    fn muscle(&self, m: usize, knot: f32, t: f32, life: f32) -> f32 {
        let knot = knot.clamp(0.0, (KNOTS - 1) as f32);
        let (a, b) = (knot as usize, (knot as usize + 1).min(KNOTS - 1));
        let at = |k: usize| self.two(&learned().face, KNOTS * MUSCLES, k * MUSCLES + m);
        let mean = at(a) + (at(b) - at(a)) * smooth01(knot.fract());
        let wobble = life * 0.6 * self.life(10 + m) * sway(self.seed ^ (m as u64 * 7919), t, 0.7);
        // Nobody is without the feeling because of how they are.
        let own = self.own[m].clamp(-0.1 - 0.3 * mean.abs(), 0.1 + 0.5 * mean.abs());
        mean + own + wobble.clamp(-0.3 * mean.abs(), 0.5 * mean.abs())
    }

    /// Swings of the head a second.
    fn pace(&self) -> [f32; 3] {
        std::array::from_fn(|k| {
            let [spread, speed] = [self.life(4 + k), self.life(7 + k)];
            // A swing of this spread is this fast at so many a second.
            (speed / (spread.max(0.05) * 5.7)).clamp(0.2, 1.6)
        })
    }

    fn head(&self, t: f32, pace: [f32; 3]) -> [f32; 3] {
        std::array::from_fn(|k| {
            let [mean, spread, per_s] = [self.life(1 + k), self.life(4 + k), pace[k]];
            mean + spread * sway(self.seed ^ (k as u64 + 101), t, per_s).clamp(-1.6, 1.6)
        })
    }
}

/// `talk` with the mouth opened `mouth` times as far and `add` on the muscles.
fn put(talk: &FaceMuscleState, mouth: f32, add: impl Fn(usize) -> f32) -> FaceMuscleState {
    let mut face = *talk;
    // Lips that press together for m, b and p stay together.
    let met = talk.values[44].clamp(0.0, 1.0);
    for k in [57, 14, 15, 34, 35] {
        face.values[k] *= mouth;
    }
    for (m, &(to, both)) in TO.iter().enumerate() {
        let v = add(m);
        // Narrowed eyes still see whom they talk to.
        let v = if to == 8 { v.min(0.3) } else { v };
        let v = if matches!(to, 12 | 14) { v * (1.0 - 0.7 * met) } else { v };
        face.values[to] = (face.values[to] + v).clamp(0.0, 1.0);
        if both {
            face.values[to + 1] = (face.values[to + 1] + v).clamp(0.0, 1.0);
        }
    }
    face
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
        let way = Way::new(self.feeling, strength, self.person);
        let (mouth, pace) = (way.mouth(), way.pace());
        let end = talk.len() as f32 / fps;
        let (from, to) = words(talk, fps).unwrap_or((0.0, end));
        let to = to.max(from + 0.3);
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
                let mut face = put(f, mouth, |m| way.muscle(m, knot, t, 1.0));
                face.sanitized();
                let on = smooth01((t - from + 0.4) / 0.6);
                Felt { face, head: way.head(t, pace).map(|h| on * h) }
            })
            .collect()
    }
}

/// How strongly somebody feels: happy, sad, angry, afraid, disgusted and
/// surprised (as [`Feeling::ALL`] without calm), then pain, each from 0 to 1.
pub type Feels = [f32; FEELINGS];
const SURPRISED: usize = Feeling::Surprised as usize - 1;
const PAIN: usize = FEELINGS - 1;

/// How somebody shows what they feel, whoever they are: the same news lights
/// up one face, and barely moves another.
///
/// GUESS, all of it: that outgoing people show more, quick-tempered ones
/// sooner, and that people smile over small troubles is well described, how
/// much is not.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Manner {
    /// How much of what they feel is to be seen: 0.45 deadpan, 1 as the filmed
    /// actors, 1.5 all of it and more.
    pub open: f32,
    /// How far they smile over fear, sadness and pain, 0 to 1. What is strong
    /// shows all the same.
    pub brave: f32,
    /// What the face does with nothing on it: 1 is a hint of a smile, -1 a
    /// hint of a frown.
    pub warm: f32,
    /// How fast feelings come and go: 1 as most people, 1.5 quickly.
    pub quick: f32,
}

impl Default for Manner {
    fn default() -> Self {
        Self::PLAIN
    }
}

impl Manner {
    pub const PLAIN: Self = Self { open: 1.0, brave: 0.0, warm: 0.0, quick: 1.0 };
    pub const WARM: Self = Self { open: 1.2, brave: 0.35, warm: 1.0, quick: 1.1 };
    pub const DEADPAN: Self = Self { open: 0.45, brave: 0.0, warm: -0.2, quick: 0.8 };
    pub const LIVELY: Self = Self { open: 1.45, brave: 0.0, warm: 0.4, quick: 1.4 };
    pub const STERN: Self = Self { open: 0.75, brave: 0.0, warm: -1.0, quick: 0.9 };
    pub const BRAVE: Self = Self { open: 0.9, brave: 1.0, warm: 0.3, quick: 1.0 };

    /// From a character's traits, 0 to 1 each, 0.5 being most people.
    #[must_use]
    pub fn of(social: f32, kind: f32, hot: f32, bold: f32, honest: f32) -> Self {
        let from = |x: f32| if x.is_finite() { x.clamp(0.0, 1.0) - 0.5 } else { 0.0 };
        let (social, kind, hot, bold, honest) = (from(social), from(kind), from(hot), from(bold), from(honest));
        Self {
            open: (1.0 + 0.8 * social + 0.4 * hot).clamp(0.45, 1.5),
            brave: (0.8 * bold - 0.8 * honest + 0.2).clamp(0.0, 1.0),
            warm: (1.4 * kind + 0.6 * social - 0.6 * hot).clamp(-1.0, 1.0),
            quick: 1.0 + 0.7 * hot + 0.2 * social,
        }
    }

    /// Somebody's own, always the same for the same number.
    #[must_use]
    pub fn own(person: u64) -> Self {
        // Few are at the ends.
        let trait_ = |k: u64| (random(person, 20 + k) + random(person, 30 + k)) * 0.5;
        Self::of(trait_(0), trait_(1), trait_(2), trait_(3), trait_(4))
    }

    /// What of `feels` gets as far as the face.
    fn lets(&self, feels: &Feels) -> Feels {
        let mut out = *feels;
        let mut over = 0.0f32;
        for (k, w) in out.iter_mut().enumerate() {
            if matches!(k, 1 | 3 | PAIN) {
                let kept = self.brave.clamp(0.0, 1.0) * (1.0 - smooth01((*w - 0.45) / 0.4));
                over = over.max(0.6 * kept * *w);
                *w *= 1.0 - 0.7 * kept;
            }
            *w = (*w * self.open.clamp(0.0, 2.0)).min(1.0);
        }
        out[0] = out[0].max(over);
        out
    }

    /// The face at rest, on top of `face`.
    fn rests(&self, face: &mut FaceMuscleState, much: f32) {
        let on: &[(usize, f32)] = if self.warm > 0.0 { &[(16, 0.22), (28, 0.1)] } else { &[(4, 0.28), (40, 0.14), (20, 0.12)] };
        for &(k, by) in on {
            for v in &mut face.values[k..k + 2] {
                *v = (*v + by * self.warm.abs().min(1.0) * much).min(1.0);
            }
        }
    }
}

/// A face that follows what is felt, moment by moment, silent or talking.
///
/// Tell it what is felt now with [`Heart::step`]; the face takes it on in a
/// fraction of a second and lets go of it slowly, several feelings at once.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Heart {
    /// The same number feels the same way every time.
    pub person: u64,
    /// How they show it.
    pub manner: Manner,
    /// On its way to the face, and there.
    rising: Feels,
    shown: Feels,
    t: f32,
    /// How much they are in the middle of saying something, 0 to 1.
    saying: f32,
    /// What they felt last.
    was: Feels,
    /// How the head is held, and how fast that changes a second.
    held: [f32; 3],
    turning: [f32; 3],
    /// What they were last caught out by.
    slip: Option<Slip>,
    /// Where the eyes are because of it, degrees down and to their left.
    eyes: [f32; 2],
    /// How much of the smile over it, or the scowl, is on the face.
    wry: f32,
}

/// Something that went wrong for everybody to see, `ago` seconds back.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Slip {
    ago: f32,
    strength: f32,
    toward: [f32; 2],
}

/// Seconds from a slip until they look back at what did it, by when they are
/// on their feet again, for how long, and until it is off the face. The order
/// (eyes down, a smile that the lips hold back, the head a little away) is
/// that of Keltner 1995, "Signs of appeasement"; the times are a GUESS.
const GLANCE: [f32; 3] = [1.2, 2.1, 3.6];
/// How far eyes turn in the head at 1, degrees down and to the side.
const EYES: [f32; 2] = [24.0, 33.0];

/// How each feeling holds the head, degrees as in [`Felt::head`]; to which
/// side is everybody's own. GUESS, from how postures are usually described:
/// sadness and pain hang it, anger lowers the brow at you, fear and disgust
/// draw back and away.
const HOLDS: [[f32; 3]; FEELINGS] =
    [[-3.0, 0.0, 3.0], [10.0, 0.0, 4.0], [6.0, 0.0, 0.0], [-4.0, 6.0, 0.0], [-3.0, 8.0, 3.0], [-4.0, 0.0, 0.0], [8.0, 5.0, 5.0]];
/// How far a start and a blow throw the head, in a tenth of a second; it comes
/// back once, within the next half. GUESS.
const JOLTS: [(usize, [f32; 3]); 2] = [(SURPRISED, [-3.5, 0.0, 0.0]), (PAIN, [2.0, 6.0, 2.0])];

/// What a silent face adds to a talking one: whose place in [`Feels`], then
/// first channel, both sides, how much.
type Adds = (usize, &'static [(usize, bool, f32)]);
const SILENT: &[Adds] = &[
    // Brows down and together over a hard look, nostrils wide, lips pressed.
    (2, &[(4, true, 0.55), (6, true, 0.15), (8, true, 0.15), (48, true, 0.4), (40, true, 0.4), (42, true, 0.4)]),
    // Brows up and together, eyes wide, mouth pulled back and a little open.
    (3, &[(0, true, 0.35), (2, true, 0.1), (4, true, 0.3), (6, true, 0.45), (24, true, 0.45), (22, true, 0.15), (57, false, 0.2)]),
    (1, &[(0, true, 0.2), (4, true, 0.1), (20, true, 0.2)]),
    (SURPRISED, &[(57, false, 0.3)]),
    // Pain, all of it from here: brows down, cheeks up, eyes squeezed, nose and
    // upper lip drawn up, teeth bared (the muscles Prkachin and Solomon score).
    (PAIN, &[(4, true, 0.8), (28, true, 0.7), (8, true, 0.6), (10, true, 0.45), (12, true, 0.5), (14, true, 0.45), (24, true, 0.5), (16, true, 0.15), (57, false, 0.22)]),
];

impl Heart {
    #[must_use]
    pub fn new(person: u64) -> Self {
        // Nobody sways with their neighbour.
        Self { person, manner: Manner::PLAIN, rising: [0.0; FEELINGS], shown: [0.0; FEELINGS], t: 60.0 * random(person, 9), saying: 0.0, was: [0.0; FEELINGS], held: [0.0; 3], turning: [0.0; 3], slip: None, eyes: [0.0; 2], wry: 0.0 }
    }

    /// The same person, showing it like this.
    #[must_use]
    pub fn with(self, manner: Manner) -> Self {
        Self { manner, ..self }
    }

    /// What the face shows now.
    #[must_use]
    pub fn shown(&self) -> Feels {
        self.shown
    }

    /// They have just stumbled, dropped something or bumped into somebody, as
    /// hard as `strength` from 0 to 1. Once it is over they glance `toward`
    /// what did it, degrees down and to their left of straight ahead, and look
    /// sheepish or cross, as they are. The fright itself is for `feels`.
    pub fn caught(&mut self, strength: f32, toward: [f32; 2]) {
        let strength = if strength.is_finite() { strength.clamp(0.0, 1.0) } else { 0.0 };
        // What hardly happened is not worth a look, least of all to the calm.
        if strength * self.manner.open.clamp(0.0, 2.0) < 0.2 || self.slip.is_some_and(|s| s.ago < 0.5 && s.strength > strength) {
            return;
        }
        let toward = toward.map(|d| if d.is_finite() { d.clamp(-120.0, 120.0) } else { 0.0 });
        self.slip = Some(Slip { ago: 0.0, strength, toward });
    }

    /// The time after a slip goes on. Where the head goes for it, degrees.
    fn after(&mut self, dt: f32) -> [f32; 3] {
        let (mut eyes, mut wry, mut head) = ([0.0; 2], 0.0, [0.0; 3]);
        if let Some(s) = &mut self.slip {
            s.ago += dt;
            let [from, back, over] = GLANCE;
            let much = 0.4 + 0.6 * s.strength;
            if (from..back).contains(&s.ago) {
                // The eyes first and most of the way, the head after them.
                eyes = [0, 1].map(|k| (0.65 * s.toward[k]).clamp(-0.8 * EYES[k], 0.8 * EYES[k]));
                if s.ago > from + 0.08 {
                    head = [(0.35 * s.toward[0]).clamp(-18.0, 18.0), (0.35 * s.toward[1]).clamp(-25.0, 25.0), 0.0].map(|d| d * much);
                }
            }
            if (from + 0.35..over).contains(&s.ago) {
                wry = much;
            }
            if s.ago > over {
                self.slip = None;
            }
        }
        let ease = |from: f32, to: f32, pace: f32| from + (to - from) * (1.0 - (-dt / pace).exp());
        for (e, to) in self.eyes.iter_mut().zip(eyes) {
            // Eyes jump.
            *e = ease(*e, to, 0.03);
            if to == 0.0 && e.abs() < 0.5 {
                *e = 0.0;
            }
        }
        self.wry = ease(self.wry, wry, if wry > self.wry { 0.2 } else { 0.5 });
        if wry == 0.0 && self.wry < 0.002 {
            self.wry = 0.0;
        }
        head
    }

    /// The look after a slip, on top of `face`.
    fn wry(&self, face: &mut FaceMuscleState) {
        if self.eyes != [0.0; 2] {
            for k in 0..2 {
                face.values[52 + k] = (face.values[52 + k] + self.eyes[1] / EYES[1]).clamp(-1.0, 1.0);
                face.values[54 + k] = (face.values[54 + k] - self.eyes[0] / EYES[0]).clamp(-1.0, 1.0);
            }
        }
        // Whoever is in pain or afraid has other things to show.
        let calm = 1.0 - self.shown.iter().copied().fold(0.0, f32::max);
        let much = self.wry * calm * self.manner.open.clamp(0.0, 2.0);
        if much <= 0.0 {
            return;
        }
        let smile = smooth01((self.manner.warm + 0.7) / 0.8);
        let own = usize::from(random(self.person, 13) < 0.5);
        let silent = 1.0 - self.saying;
        for (k, by) in [(16, 0.5 * smile), (20, 0.16 * smile), (40, 0.3 * smile * silent), (0, 0.18 * smile), (4, 0.5 * (1.0 - smile)), (42, 0.4 * (1.0 - smile) * silent), (18, 0.25 * (1.0 - smile))] {
            for side in 0..2 {
                // More of it on one side.
                let by = if side == own { by } else { 0.6 * by };
                face.values[k + side] = (face.values[k + side] + much * by).min(1.0);
            }
        }
    }

    /// `dt` seconds later they feel `feels`, and their mouth says `talk`
    /// (neutral when silent).
    pub fn step(&mut self, feels: &Feels, talk: &FaceMuscleState, dt: f32) -> Felt {
        let dt = if dt.is_finite() { dt.clamp(0.0, 10.0) } else { 0.0 };
        self.t = (self.t + dt) % 3600.0;
        // GUESS: about 0.4 s up (a start twice as fast) and 1 to 2 s down, as
        // spontaneous expressions are timed; every person at their own pace.
        let own = (0.8 + 0.4 * random(self.person, 10)) / self.manner.quick.clamp(0.5, 2.0);
        let feels = self.manner.lets(&feels.map(|w| if w.is_finite() { w.clamp(0.0, 1.0) } else { 0.0 }));
        for (k, &want) in feels.iter().enumerate() {
            // Those two are over soon, and what comes after them waits.
            let paces = if matches!(k, SURPRISED | PAIN) { [0.0715, 0.18] } else { [0.13, 0.55] };
            let pace = |up: bool| own * paces[usize::from(!up)];
            let ease = |from: f32, to: f32| from + (to - from) * (1.0 - (-dt / pace(to > from)).exp());
            self.rising[k] = ease(self.rising[k], want);
            self.shown[k] = ease(self.shown[k], self.rising[k]);
        }
        let busy = [57, 14, 22, 26, 34].iter().any(|&k| talk.values[k] > 0.06);
        self.saying += (f32::from(u8::from(busy)) - self.saying) * (1.0 - (-dt / 0.25).exp());
        // The head goes to where the feelings hold it, comes to rest there
        // without swinging past, and stays.
        let (felt, share) = self.shares();
        let side = self.side();
        let pull = 9.0 / own;
        for (k, jolt) in JOLTS {
            let more = (feels[k] - self.was[k]).max(0.0);
            for ((v, j), s) in self.turning.iter_mut().zip(jolt).zip(side) {
                // So fast it gets that far before it is caught.
                *v += more * j * s * pull * std::f32::consts::E;
            }
        }
        self.was = feels;
        let back = self.after(dt);
        for k in 0..3 {
            let to = back[k] + felt.iter().zip(HOLDS).map(|(f, h)| f * share * h[k] * side[k]).sum::<f32>();
            let (off, on) = (self.held[k] - to, (-pull * dt).exp());
            let push = self.turning[k] + pull * off;
            self.held[k] = to + (off + push * dt) * on;
            self.turning[k] = (self.turning[k] - pull * push * dt) * on;
        }
        let mut felt = self.look(talk);
        self.wry(&mut felt.face);
        felt
    }

    /// Feelings share a face, but the strongest has most of it: brows that
    /// anger lowers and fear lifts equally would say nothing.
    fn shares(&self) -> (Feels, f32) {
        // A fresh blow or start takes the face from whatever was on it, and
        // gives it back as it fades.
        let taken = [SURPRISED, PAIN].map(|k| 1.0 - 0.9 * self.shown[k] * self.shown[k]);
        let left: Feels = std::array::from_fn(|k| {
            self.shown[k] * if k == PAIN { 1.0 } else { taken[1] } * if k == SURPRISED || k == PAIN { 1.0 } else { taken[0] }
        });
        let most = left.iter().copied().fold(1e-6, f32::max);
        let felt = left.map(|s| s * s / most);
        (felt, 1.0 / felt.iter().sum::<f32>().max(1.0))
    }

    /// The side they turn and lean to.
    fn side(&self) -> [f32; 3] {
        let way = |k| if random(self.person, k) < 0.5 { -1.0 } else { 1.0 };
        [1.0, way(11), way(12)]
    }

    fn look(&self, talk: &FaceMuscleState) -> Felt {
        let (felt, share) = self.shares();
        let ways: Vec<Way> = Feeling::ALL[1..]
            .iter()
            .zip(felt)
            .filter(|(_, s)| *s > 0.004)
            .map(|(f, s)| Way::new(*f, s * share, self.person))
            .collect();
        let mut head = self.held;
        // A strong feeling leaves nothing of the resting face.
        let calm = 1.0 - self.shown.iter().copied().fold(0.0, f32::max);
        if ways.is_empty() {
            let mut face = *talk;
            self.manner.rests(&mut face, calm);
            return Felt { face, head };
        }
        let mouth = 1.0 + ways.iter().map(|w| w.mouth() - 1.0).sum::<f32>();
        let mut face = put(talk, mouth, |m| {
            // Silent: between how it is said and how it is left after the words.
            let at = |w: &Way| {
                let said = w.muscle(m, 5.0, self.t, self.saying);
                said + (0.5 - 0.5 * self.saying) * (w.muscle(m, 9.0, self.t, self.saying) - said)
            };
            ways.iter().map(at).sum()
        });
        // GUESS, from the usual description of silent faces (FACS): the actors
        // were filmed talking, and much of what they felt was in the voice.
        let silent = share * (1.0 - 0.7 * self.saying);
        for (feeling, muscles) in SILENT {
            let much = silent * felt[*feeling];
            for &(k, both, by) in *muscles {
                // The jaw is the words' own.
                let by = if k == 57 { by * (1.0 - self.saying) } else { by };
                for v in &mut face.values[k..=k + usize::from(both)] {
                    *v = (*v + much * by).min(1.0);
                }
            }
        }
        self.manner.rests(&mut face, calm);
        face.sanitized();
        for w in &ways {
            // Only words move the head by themselves. The pace may not change
            // with the strength, or it would jump.
            let pace = Way::new(Feeling::ALL[w.which], 1.0, self.person).pace();
            for (k, (h, x)) in head.iter_mut().zip(w.head(self.t, pace)).enumerate() {
                *h += self.saying * (x - w.life(1 + k));
            }
        }
        Felt { face, head }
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

    fn after(feels: Feels, seconds: f32, heart: &mut Heart) -> Felt {
        let mut last = heart.look(&FaceMuscleState::neutral());
        for _ in 0..(seconds * 60.0) as usize {
            let now = heart.step(&feels, &FaceMuscleState::neutral(), 1.0 / 60.0);
            let most = (0..65).map(|k| (now.face.values[k] - last.face.values[k]).abs()).fold(0.0, f32::max);
            assert!(most < 0.15, "a muscle jumps {most}");
            assert!((0..3).all(|k| (now.head[k] - last.head[k]).abs() < 4.0));
            last = now;
        }
        last
    }

    #[test]
    fn a_heart_shows_quickly_and_lets_go_slowly() {
        for person in 0..20 {
            let mut h = Heart::new(person);
            assert_eq!(after([0.0; 7], 0.5, &mut h).face, FaceMuscleState::neutral());
            let smile = after([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 0.8, &mut h);
            assert!(smile.face.values[16] > 0.4 && smile.face.values[28] > 0.3, "{:?}", &smile.face.values[..32]);
            let still = after([0.0; 7], 0.5, &mut h);
            assert!(still.face.values[16] > 0.5 * smile.face.values[16]);
            assert!(after([0.0; 7], 6.0, &mut h).face.values[16] < 0.02);
            let start = after([0.0, 0.0, 0.0, 0.3, 0.0, 1.0, 0.0], 0.4, &mut h);
            assert!(start.face.values[6] > 0.35 && start.face.values[57] > 0.1, "wide eyes, open mouth");
            let glare = after([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0], 8.0, &mut h);
            let ouch = after([0.0, 0.0, 0.3, 0.0, 0.0, 0.0, 1.0], 0.5, &mut h);
            assert!(ouch.face.values[10] > 0.25 && ouch.face.values[28] > 0.4, "squeezed eyes");
            assert!(glare.face.values[40] > 0.3 && glare.face.values[4] > 0.05);
        }
    }

    #[test]
    fn a_silent_head_moves_only_for_a_reason() {
        let quiet = FaceMuscleState::neutral();
        for person in 0..20 {
            for which in 0..FEELINGS {
                let mut h = Heart::new(person);
                let feels: Feels = std::array::from_fn(|k| f32::from(u8::from(k == which)));
                let on = after(feels, 4.0, &mut h);
                let later = after(feels, 5.0, &mut h);
                let off = |a: &Felt, b: &Felt| (0..3).map(|k| (a.head[k] - b.head[k]).abs()).fold(0.0, f32::max);
                assert!(off(&on, &later) < 0.05, "a held head drifts");
                assert!((0..65).all(|k| (on.face.values[k] - later.face.values[k]).abs() < 0.01), "a held face flickers");
                assert!(off(&later, &Felt { face: quiet, head: [0.0; 3] }) > 2.5, "nothing to see");
                assert!(after([0.0; FEELINGS], 9.0, &mut h).head.iter().all(|d| d.abs() < 0.1));
            }
        }
    }

    #[test]
    fn pain_shows_through_anger() {
        let quiet = FaceMuscleState::neutral();
        for person in 0..20 {
            let mut h = Heart::new(person);
            let glare = after([0.0, 0.0, 0.9, 0.3, 0.0, 0.0, 0.0], 3.0, &mut h);
            let hit = after([0.0, 0.0, 0.9, 0.3, 0.0, 0.2, 0.8], 0.4, &mut h);
            let mut only = Heart::new(person);
            let hurt = after([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.8], 0.4, &mut only);
            assert_ne!(hit.face, quiet);
            for k in [10, 28, 24] {
                let (was, now, full) = (glare.face.values[k], hit.face.values[k], hurt.face.values[k]);
                assert!(now > was + 0.6 * (full - was), "channel {k}: {was} {now} {full}");
            }
            // It hands the face over again: to fear, when she runs.
            let runs = after([0.0, 0.3, 0.4, 1.0, 0.0, 0.0, 0.4], 0.4, &mut h);
            assert!(runs.face.values[6] > runs.face.values[10], "eyes wide, not shut");
        }
    }

    #[test]
    fn a_blow_jolts_the_head_once() {
        let mut h = Heart::new(5);
        let mut turns = Vec::new();
        for i in 0..180 {
            let pain = if i < 20 { 1.0 } else { 0.0 };
            turns.push(h.step(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, pain], &FaceMuscleState::neutral(), 1.0 / 60.0).head[1].abs());
        }
        let ways: Vec<bool> = turns.windows(2).filter(|w| (w[1] - w[0]).abs() > 0.02).map(|w| w[1] > w[0]).collect();
        let back = ways.windows(2).filter(|w| w[0] != w[1]).count();
        assert!(turns.iter().copied().fold(0.0, f32::max) > 5.0 && back <= 1, "{back} turns back, {turns:?}");
    }

    #[test]
    fn everybody_shows_it_their_own_way() {
        let with = |manner: Manner, feels: Feels, person: u64| after(feels, 3.0, &mut Heart { manner, ..Heart::new(person) }).face.values;
        let (glad, sad) = ([0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0]);
        for person in 0..10 {
            let smile = |m| with(m, glad, person)[16];
            assert!(smile(Manner::DEADPAN) < 0.65 * smile(Manner::PLAIN) && smile(Manner::PLAIN) < 0.95 * smile(Manner::LIVELY));
            // The brave smile over it, until it is too much.
            assert!(with(Manner::BRAVE, sad, person)[16] > with(Manner::PLAIN, sad, person)[16] + 0.05);
            let [grief, plain] = [Manner::BRAVE, Manner::PLAIN].map(|m| with(m, [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], person));
            assert!(grief[20] > 0.8 * plain[20] && grief[16] < plain[16] + 0.05, "{} {}", grief[20], grief[16]);
            let rest = |m| with(m, [0.0; 7], person);
            assert!(rest(Manner::WARM)[16] > 0.08 && rest(Manner::STERN)[4] > 0.08 && rest(Manner::PLAIN).iter().all(|v| *v == 0.0));
        }
        let all: Vec<Manner> = (0..1000).map(Manner::own).collect();
        let share = |f: &dyn Fn(&Manner) -> bool| all.iter().filter(|m| f(m)).count();
        assert!((60..350).contains(&share(&|m| m.open < 0.85)) && (60..350).contains(&share(&|m| m.open > 1.15)));
        assert_eq!(Manner::of(0.5, 0.5, 0.5, 0.5, 0.5), Manner { brave: 0.2, ..Manner::PLAIN });
    }

    #[test]
    fn after_a_slip_they_look_back_and_make_light_of_it() {
        let run = |manner, strength, toward| {
            let mut h = Heart::new(4).with(manner);
            h.caught(strength, toward);
            (0..360).map(|_| h.step(&[0.0; 7], &FaceMuscleState::neutral(), 1.0 / 60.0)).collect::<Vec<_>>()
        };
        let all = run(Manner::PLAIN, 0.8, [50.0, -40.0]);
        let at = |s: f32| &all[(s * 60.0) as usize];
        assert_eq!(at(1.0).face, FaceMuscleState::neutral(), "not while they still catch themselves");
        assert!(at(1.7).face.values[52] < -0.6 && at(1.7).face.values[54] < -0.6, "eyes on the curb");
        assert!(at(1.7).head[0] > 6.0 && at(1.7).head[1] < -6.0 && at(1.25).head[0].abs() < 1.0, "the head after the eyes");
        assert!(at(2.4).face.values[52] == 0.0 && at(3.0).face.values[16] + at(3.0).face.values[17] > 0.3, "and a smile");
        assert_eq!(all[330].face.values[52], 0.0);
        assert!(all[359].face.values.iter().all(|v| *v < 0.02) && all[359].head.iter().all(|h| h.abs() < 0.1));
        for w in all.windows(2) {
            assert!((0..52).all(|k| (w[1].face.values[k] - w[0].face.values[k]).abs() < 0.06));
            assert!((0..3).all(|k| (w[1].head[k] - w[0].head[k]).abs() < 1.5));
        }
        let stern = run(Manner::STERN, 0.8, [50.0, -40.0]);
        assert!(stern[180].face.values[4] > at(3.0).face.values[4] + 0.1 && stern[180].face.values[16] < 0.15, "the stern scowl");
        // The calm do not even look for a scuff, and nobody minds nonsense.
        assert!(run(Manner::DEADPAN, 0.3, [50.0, 0.0]).iter().all(|f| f.face.values[54] == 0.0));
        assert!(run(Manner::PLAIN, f32::NAN, [f32::NAN; 2]).iter().chain(&run(Manner::PLAIN, 9.0, [f32::NAN, 1e9])).all(|f| f.face.values.iter().chain(&f.head).all(|v| v.is_finite())));
    }

    #[test]
    fn a_heart_talks_and_survives_nonsense() {
        let mut h = Heart::new(3);
        let sounds = spell(TEXT, 2.4);
        let all: Vec<_> = talk().iter().map(|f| h.step(&[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0], f, 1.0 / 60.0)).collect();
        for s in sounds.iter().filter(|s| matches!(s.phone, Phone::M | Phone::B | Phone::P)) {
            assert!(all[((s.start + s.end) * 30.0) as usize + 1].face.values[44] > 0.9);
        }
        let odd = h.step(&[f32::NAN, 9.0, -3.0, f32::INFINITY, 0.0, 0.0, 0.0], &FaceMuscleState::neutral(), f32::NAN);
        assert!(odd.face.values.iter().chain(&odd.head).all(|v| v.is_finite()));
    }
}
