// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A talking mouth, learned from filmed people.
//!
//! [`Talk`] knows how lips and jaw move for each sound of speech and how each
//! sound is coloured by those before and after it. It was fitted to AI-SPEAK
//! (<https://zenodo.org/records/20310208>, CC BY 4.0): five people saying 808
//! Serbian sentences in front of a face-tracking phone, 60 frames a second.
//! None of the recordings are here, only what was learned from them.
//!
//! The tongue comes from two French speakers with sensors glued to theirs:
//! PB2007 (<https://zenodo.org/records/6390598>) for sounds, that and BY2014
//! (<https://zenodo.org/records/154083>) for voices, both CC BY-SA 4.0. In
//! sentences left out of the fit the height of its tip correlates by 0.85 with
//! the measured one; from the voice of the other speaker by 0.62. English
//! `th` and `r` were in neither and are set by hand.
//!
//! Three ways in: [`Talk::say`] from sounds with their times ([`spell`] makes
//! them from English text), [`Talk::hear`] from a recorded voice, and
//! [`Mouth::face`] from a voice that is itself made by a mouth (Vox), where
//! nothing is guessed: the lips on the face are as far apart as those the
//! sound came out of.
//!
//! On people left out of the fit (mean of all five, eight main mouth channels)
//! the movement correlates with the filmed one by 0.67 from sounds and 0.57
//! from the voice alone; the hand-written poses used before reached 0.38 and
//! moved the jaw more than twice as much as people do.

use std::f32::consts::PI;
use std::sync::OnceLock;

use crate::face_instinct::FaceMuscleState;

/// A sound of speech, as the mouth makes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
#[rustfmt::skip]
pub enum Phone {
    A, B, Ts, D,
    /// As in *j*udge.
    Dzh,
    E, F, G, H, I,
    /// As in *y*es.
    Y,
    K, L,
    /// As in mi*lli*on.
    Ly,
    M, N,
    /// As in ca*ny*on.
    Ny,
    O, P, R, S,
    /// Nobody speaks.
    Rest,
    T, U, V, Z,
    /// A soft *ch*.
    Chy,
    /// As in *ch*urch.
    Ch,
    /// A soft *j*.
    Dzhy,
    /// As in *sh*e.
    Sh,
    /// As in mea*s*ure.
    Zh,
    /// As in *th*is and *th*in. Not among the learned sounds: lips as for `D`,
    /// tongue between the teeth.
    Th,
}

impl Phone {
    /// Its place among the learned sounds.
    fn learned(self) -> usize {
        if self == Self::Th { Self::D as usize } else { self as usize }
    }
}

/// A sound and when it is made, seconds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sound {
    pub phone: Phone,
    pub start: f32,
    pub end: f32,
}

const PHONES: usize = 31;
/// Learned outputs: 18 muscles, then how far the lips are shut.
const OUT: usize = 19;
/// Frames a second of the learned movement.
const RATE: f32 = 60.0;
/// Neighbouring moments that a frame looks at: every 3 frames, 0.3 s each way.
const LAGS: usize = 13;
const BANDS: usize = 24;
const HEAR_LAGS: [isize; 10] = [-12, -8, -5, -3, -1, 1, 3, 5, 8, 12];
const HEARD: usize = BANDS * HEAR_LAGS.len();
const HIDDEN: usize = 48;
/// Tongue outputs: height of its tip, from where it lies on the jaw (0) to the
/// ridge behind the upper teeth (1), and how far forward it is, cm.
const TONGUE: usize = 2;
const TONGUE_HIDDEN: usize = 16;

/// Muscle channels (left; right is the next one, unless alone) of the outputs.
const TO: [(usize, bool); 18] = [
    (57, false), // jaw_open
    (34, true),  // funnel
    (26, true),  // orbicularis_oris
    (36, true),  // roll_upper_lip
    (38, true),  // roll_lower_lip
    (58, false), // upper_lip_shrug
    (56, false), // mentalis
    (44, true),  // lips_together
    (16, true),  // zygomaticus_major
    (20, true),  // depressor_anguli_oris
    (18, true),  // buccinator
    (14, true),  // levator_labii
    (22, true),  // depressor_labii
    (40, true),  // lip_press
    (24, true),  // risorius
    (28, true),  // cheek_raiser
    (12, true),  // levator_labii_alaeque_nasi
    (60, false), // jaw_forward
];

type Frame = [f32; OUT];
type Tongue = [f32; TONGUE];

/// How mouths move when people talk. See the module's text.
#[derive(Debug)]
pub struct Talk {
    /// Usual length of each sound, seconds.
    lengths: Vec<f32>,
    /// `[lag][phone][out]`, then what is always there.
    words: Vec<f32>,
    words_base: Vec<f32>,
    mean: Vec<f32>,
    scale: Vec<f32>,
    first: Vec<f32>,
    first_base: Vec<f32>,
    second: Vec<f32>,
    second_base: Vec<f32>,
    tongue: HeardTongue,
}

#[derive(Debug)]
struct HeardTongue {
    /// As `words`, for the tongue.
    words: Vec<f32>,
    words_base: Vec<f32>,
    mean: Vec<f32>,
    scale: Vec<f32>,
    first: Vec<f32>,
    first_base: Vec<f32>,
    second: Vec<f32>,
    second_base: Vec<f32>,
}

fn smooth01(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// 1 while a sound that needs shut lips (m, b, p) is made. Lips arrive just
/// after the sound begins and leave just after it ends.
fn contact(sounds: &[Sound], t: f32) -> f32 {
    held(sounds, t, |p| matches!(p, Phone::M | Phone::B | Phone::P))
}

/// 1 while a sound that `is` one of some is made, with quick ways in and out.
fn held(sounds: &[Sound], t: f32, is: impl Fn(Phone) -> bool) -> f32 {
    sounds
        .iter()
        .filter(|s| is(s.phone))
        .map(|s| {
            let (from, to) = (s.start + 0.02, (s.end + 0.02).max(s.start + 0.06));
            smooth01((t - from + 0.045) / 0.045) * smooth01((to + 0.045 - t) / 0.045)
        })
        .fold(0.0, f32::max)
}

/// `inputs` through one hidden layer.
fn layers<const H: usize, const N: usize>(
    inputs: impl Iterator<Item = f32>,
    [mean, scale, first, first_base, second, second_base]: [&[f32]; 6],
) -> [f32; N] {
    let mut hidden: [f32; H] = std::array::from_fn(|k| first_base[k]);
    for (j, x) in inputs.enumerate() {
        let x = (x - mean[j]) * scale[j];
        hidden.iter_mut().zip(&first[j * H..(j + 1) * H]).for_each(|(h, w)| *h += w * x);
    }
    let mut out: [f32; N] = std::array::from_fn(|k| second_base[k]);
    for (h, row) in hidden.iter().zip(second.chunks_exact(N)) {
        out.iter_mut().zip(row).for_each(|(o, w)| *o += w * h.tanh());
    }
    out
}

/// How much of each frame each sound fills, a little blurred, at a lag, times
/// what was learned for it.
fn from_sounds<const N: usize>(share: &[[f32; PHONES]], i: usize, words: &[f32], base: &[f32]) -> [f32; N] {
    let mut out: [f32; N] = std::array::from_fn(|k| base[k]);
    for (lag, by_phone) in words.chunks_exact(PHONES * N).enumerate() {
        let at = i + PAD + 3 * lag - 3 * (LAGS / 2);
        for (p, by_out) in by_phone.chunks_exact(N).enumerate() {
            let x = 0.25 * share[at - 1][p] + 0.5 * share[at][p] + 0.25 * share[at + 1][p];
            if x != 0.0 {
                out.iter_mut().zip(by_out).for_each(|(o, w)| *o += w * x);
            }
        }
    }
    out
}

/// Frames before and after the first and last that lags may reach.
const PAD: usize = 40;

impl Talk {
    /// The one that comes with Foreplay.
    #[must_use]
    pub fn builtin() -> &'static Self {
        static TALK: OnceLock<Talk> = OnceLock::new();
        TALK.get_or_init(|| Self::from_bytes(include_bytes!("speech.bin")).expect("speech.bin"))
    }

    fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let body = bytes.strip_prefix(b"FPTALK02")?;
        let all: Vec<f32> =
            body.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let mut rest = all.as_slice();
        let mut take = |n: usize| {
            let (a, b) = rest.split_at_checked(n)?;
            rest = b;
            a.iter().all(|v| v.is_finite()).then(|| a.to_vec())
        };
        let talk = Self {
            lengths: take(PHONES)?,
            words: take(LAGS * PHONES * OUT)?,
            words_base: take(OUT)?,
            mean: take(HEARD)?,
            scale: take(HEARD)?,
            first: take(HEARD * HIDDEN)?,
            first_base: take(HIDDEN)?,
            second: take(HIDDEN * OUT)?,
            second_base: take(OUT)?,
            tongue: HeardTongue {
                words: take(LAGS * PHONES * TONGUE)?,
                words_base: take(TONGUE)?,
                mean: take(HEARD)?,
                scale: take(HEARD)?,
                first: take(HEARD * TONGUE_HIDDEN)?,
                first_base: take(TONGUE_HIDDEN)?,
                second: take(TONGUE_HIDDEN * TONGUE)?,
                second_base: take(TONGUE)?,
            },
        };
        rest.is_empty().then_some(talk)
    }

    /// Usual length of a sound, seconds.
    #[must_use]
    pub fn length(&self, phone: Phone) -> f32 {
        self.lengths[phone.learned()]
    }

    /// The face while `sounds` are said, `fps` frames a second for
    /// `duration_s`. Where no sound is given the mouth rests.
    #[must_use]
    pub fn say(&self, sounds: &[Sound], duration_s: f32, fps: f32) -> Vec<FaceMuscleState> {
        let Some(n) = frames(duration_s, RATE) else { return Vec::new() };
        let raw = self.say_raw(sounds, n);
        resample(&raw, duration_s, fps, |t, f, tongue| {
            // Lips that must meet do; elsewhere they may just as well.
            let met = contact(sounds, t).max(shut(f, 0.72));
            face(f, met, tongue, held(sounds, t, |p| p == Phone::Th))
        })
    }

    /// The face while `sounds` are sung, as [`Talk::say`]. The mouth was learned
    /// from talking people; singers differ: they open wider on vowels they hold,
    /// and their lips are done with a consonant when the vowel lands on the beat.
    #[must_use]
    pub fn sing(&self, sounds: &[Sound], duration_s: f32, fps: f32) -> Vec<FaceMuscleState> {
        /// How much wider than when talking, judged by eye on a drawn face.
        const WIDER: f32 = 0.7;
        /// A *w* is a short *oo*, seconds at most.
        const W: f32 = 0.12;
        let Some(n) = frames(duration_s, RATE) else { return Vec::new() };
        let early: Vec<Sound> =
            sounds.iter().map(|s| Sound { start: s.start - 0.04, end: s.end - 0.04, ..*s }).collect();
        let w: Vec<Sound> = early.iter().copied().filter(|s| s.phone == Phone::U && s.end - s.start < W).collect();
        let w: Vec<Sound> = w
            .into_iter()
            .filter(|w| !early.iter().any(|s| s.phone == Phone::O && (s.end - w.start).abs() < 1e-3))
            .collect();
        let raw = self.say_raw(sounds, n);
        resample(&raw, duration_s, fps, |t, f, tongue| {
            let met = contact(&early, t).max(shut(f, 0.72));
            let mut s = face(f, met, tongue, held(&early, t, |p| p == Phone::Th));
            let long = sounds
                .iter()
                .filter(|s| matches!(s.phone, Phone::A | Phone::E | Phone::I | Phone::O | Phone::U))
                .map(|s| {
                    let hold = smooth01((s.end - s.start - 0.1) / 0.25);
                    hold * smooth01((t - s.start + 0.02) / 0.12) * smooth01((s.end + 0.02 - t) / 0.12)
                })
                .fold(0.0, f32::max);
            s.values[57] = (s.values[57] * (1.0 + WIDER * long * (1.0 - met))).clamp(0.0, 1.0);
            let round = held(&w, t, |_| true) * (1.0 - met);
            for (k, to) in [(26, 0.7), (27, 0.7), (34, 0.35), (35, 0.35)] {
                s.values[k] += (f32::max(s.values[k], to) - s.values[k]) * round;
            }
            s
        })
    }

    fn say_raw(&self, sounds: &[Sound], n: usize) -> Vec<(Frame, Tongue)> {
        // Share of each frame that each sound fills; what is left is rest.
        let mut share = vec![[0.0_f32; PHONES]; n + 2 * PAD];
        for s in sounds.iter().filter(|s| s.start.is_finite() && s.end.is_finite()) {
            let (a, b) = (s.start * RATE + PAD as f32, s.end * RATE + PAD as f32);
            let last = (b.ceil().max(0.0) as usize).min(share.len());
            for (i, row) in share.iter_mut().enumerate().take(last).skip(a.max(0.0) as usize) {
                row[s.phone.learned()] += (b.min(i as f32 + 1.0) - a.max(i as f32)).max(0.0);
            }
        }
        for row in &mut share {
            if row.iter().sum::<f32>() < 0.5 {
                row[Phone::Rest as usize] = 1.0;
            }
        }
        let t = &self.tongue;
        (0..n)
            .map(|i| {
                let lips = from_sounds(&share, i, &self.words, &self.words_base);
                (lips, from_sounds(&share, i, &t.words, &t.words_base))
            })
            .collect()
    }

    /// The face of someone whose voice is `samples` (mono), in any language.
    /// Looks 0.2 s ahead, so give it the whole recording.
    #[must_use]
    pub fn hear(&self, samples: &[f32], sample_rate: u32, fps: f32) -> Vec<FaceMuscleState> {
        if samples.is_empty() || !(8_000..=192_000).contains(&sample_rate) {
            return Vec::new();
        }
        let duration = samples.len() as f32 / sample_rate as f32;
        let Some(n) = frames(duration, RATE) else { return Vec::new() };
        let Some(bands) = loudness(samples, sample_rate, n) else {
            // Nothing to hear: the mouth rests.
            return resample(&vec![([0.0; OUT], [0.0; TONGUE]); n], duration, fps, |_, _, _| FaceMuscleState::neutral());
        };
        let raw = self.hear_raw(&bands);
        resample(&raw, duration, fps, |_, f, tongue| {
            face(f, shut(f, 0.45), tongue, 0.0)
        })
    }

    fn hear_raw(&self, bands: &[[f32; BANDS]]) -> Vec<(Frame, Tongue)> {
        let n = bands.len();
        let near = |i: isize| i.clamp(0, n as isize - 1) as usize;
        let lips = [&self.mean, &self.scale, &self.first, &self.first_base, &self.second, &self.second_base]
            .map(Vec::as_slice);
        let t = &self.tongue;
        let tongue =
            [&t.mean, &t.scale, &t.first, &t.first_base, &t.second, &t.second_base].map(Vec::as_slice);
        let sharp: Vec<(Frame, Tongue)> = (0..n as isize)
            .map(|i| {
                let heard = || HEAR_LAGS.iter().flat_map(|l| bands[near(i + l)]);
                (layers::<HIDDEN, OUT>(heard(), lips), layers::<TONGUE_HIDDEN, TONGUE>(heard(), tongue))
            })
            .collect();
        // Lips have weight: a bell of 0.15 s. The tip of the tongue is light.
        let bell: [f32; 9] = std::array::from_fn(|k| 0.1 * (1.0 - (2.0 * PI * (k as f32 + 1.0) / 10.0).cos()));
        (0..n as isize)
            .map(|i| {
                let at = |j: usize| &sharp[near(i + j as isize)];
                let lips = std::array::from_fn(|k| {
                    bell.iter().enumerate().map(|(j, w)| w * sharp[near(i + j as isize - 4)].0[k]).sum()
                });
                let tongue = std::array::from_fn(|k| 0.25 * sharp[near(i - 1)].1[k] + 0.5 * at(0).1[k] + 0.25 * at(1).1[k]);
                (lips, tongue)
            })
            .collect()
    }
}

/// The mouth that is making a voice, at one moment. Vox's simulated singer
/// writes these (`vox-sing body ... --mouth FILE`); [`Mouth::read`] takes them in.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Mouth {
    /// Seconds from the start of the recording.
    pub at: f32,
    /// Between the lips at their middle, mm.
    pub open_mm: f32,
    /// From one corner of the opening to the other, mm.
    pub wide_mm: f32,
    /// Narrowest place under the ridge behind the upper teeth, mm².
    pub tip_mm2: f32,
    /// Narrowest place under the back of the palate, mm².
    pub back_mm2: f32,
    /// 1 while singing or speaking, 0 at rest.
    pub busy: f32,
}

/// How far the jaw alone moves the lips of a face apart, mm. Genny heads
/// differ by less than a tenth.
const JAW_MM: f32 = 31.0;
/// How much of that goes by before lips that lie on each other let go: spread
/// ones, and what round ones need on top. Judged on pictures of a drawn head.
const LET_GO_MM: [f32; 2] = [3.5, 1.5];

impl Mouth {
    /// Reads the file that Vox writes. `None` when it is not one.
    #[must_use]
    pub fn read(text: &str) -> Option<Vec<Self>> {
        let mut lines = text.lines();
        (lines.next()?.trim() == "at,open_mm,wide_mm,tip_mm2,back_mm2,busy").then_some(())?;
        lines
            .filter(|l| !l.trim().is_empty())
            .map(|l| {
                let mut n = l.split(',').map(|x| x.trim().parse::<f32>().ok().filter(|x| x.is_finite()));
                let mut next = || n.next().flatten();
                Some(Self {
                    at: next()?,
                    open_mm: next()?,
                    wide_mm: next()?,
                    tip_mm2: next()?,
                    back_mm2: next()?,
                    busy: next()?,
                })
            })
            .collect()
    }

    /// The face around this mouth.
    #[must_use]
    pub fn face(&self) -> FaceMuscleState {
        let busy = self.busy.clamp(0.0, 1.0);
        let open = self.open_mm.clamp(0.0, 30.0) * busy;
        // Spread lips are 45 mm across, those of an "oo" 15.
        let round = smooth01((44.0 - self.wide_mm) / 28.0) * busy;
        let ring = 0.6 * round;
        // Lips pushed forward also part, so not while they should be shut.
        let funnel = (0.3 * round).min(0.04 * open);
        let mut s = FaceMuscleState::neutral();
        let let_go = LET_GO_MM[0] + LET_GO_MM[1] * round;
        s.values[57] = ((open + let_go * smooth01(open)) / JAW_MM).clamp(0.0, 1.0);
        let shut = busy * (1.0 - smooth01(open / 1.5));
        for (to, v) in [(26, ring), (34, funnel), (44, shut)] {
            s.values[to] = v;
            s.values[to + 1] = v;
        }
        // The tip of the tongue: on the ridge when nothing is left there.
        let up = 1.0 - smooth01(self.tip_mm2 / 300.0);
        s.values[64] = up * busy;
        // Bunched up at the back, it leaves the teeth.
        s.values[62] = -0.7 * (1.0 - smooth01((self.back_mm2 - 40.0) / 160.0)) * (1.0 - up) * busy;
        s
    }

    /// The face for each of `fps` frames a second, from `mouths` in order of time.
    #[must_use]
    pub fn faces(mouths: &[Self], fps: f32) -> Vec<FaceMuscleState> {
        let Some(n) = mouths.last().and_then(|m| frames(m.at, fps)) else { return Vec::new() };
        let mut k = 0;
        (0..n)
            .map(|i| {
                let t = (i as f32 + 0.5) / fps;
                while k + 2 < mouths.len() && mouths[k + 1].at < t {
                    k += 1;
                }
                let (a, b) = (&mouths[k], &mouths[(k + 1).min(mouths.len() - 1)]);
                let x = if b.at > a.at { ((t - a.at) / (b.at - a.at)).clamp(0.0, 1.0) } else { 0.0 };
                let mix = |p: f32, q: f32| p + (q - p) * x;
                Self {
                    at: t,
                    open_mm: mix(a.open_mm, b.open_mm),
                    wide_mm: mix(a.wide_mm, b.wide_mm),
                    tip_mm2: mix(a.tip_mm2, b.tip_mm2),
                    back_mm2: mix(a.back_mm2, b.back_mm2),
                    busy: mix(a.busy, b.busy),
                }
                .face()
            })
            .collect()
    }
}

/// How far a learned frame has the lips shut, from `at` on; not when they are
/// round.
fn shut(f: &Frame, at: f32) -> f32 {
    smooth01((f[OUT - 1] - at) / 0.35) * (1.0 - smooth01((f[2] - 0.35) / 0.3))
}

/// Muscles of a learned frame; `met` 1 shuts the lips, `th` 1 has the tongue
/// between the teeth.
fn face(f: &Frame, met: f32, [up, forward]: Tongue, th: f32) -> FaceMuscleState {
    let mut s = FaceMuscleState::neutral();
    for (k, &(to, both)) in TO.iter().enumerate() {
        let part = match to {
            // Shut lips lie on each other whatever pulls at them.
            12 | 14 | 22 => 1.0 - met,
            34 => 1.0 - 0.7 * met,
            _ => 1.0,
        };
        let v = if to == 44 { f[k].max(met) } else { f[k] * part }.clamp(0.0, 1.0);
        s.values[to] = v;
        if both {
            s.values[to + 1] = v;
        }
    }
    // Round lips look shut to the camera that filmed them; air still comes out.
    let round = smooth01((f[2] - 0.35) / 0.3) * (1.0 - met);
    s.values[57] = s.values[57].max(0.16 * th).max(0.15 * round);
    s.values[34] = s.values[34].max(0.55 * round);
    s.values[35] = s.values[34];
    s.values[44] *= 1.0 - round;
    s.values[45] = s.values[44];
    let th_at = |rest: f32, there: f32| rest + (there - rest) * th;
    s.values[64] = th_at(up.clamp(-1.0, 1.0), 0.3);
    // Drawn back by up to a centimetre; forward it stops at the teeth.
    s.values[62] = th_at(forward.clamp(-1.0, 0.0), 0.28);
    s
}

fn frames(duration_s: f32, fps: f32) -> Option<usize> {
    let sound = duration_s.is_finite() && duration_s > 0.0 && fps.is_finite() && fps > 0.0;
    sound.then(|| (duration_s * fps).round().clamp(1.0, 1_000_000.0) as usize)
}

/// `raw` at [`RATE`] as faces at `fps`.
fn resample(
    raw: &[(Frame, Tongue)],
    duration_s: f32,
    fps: f32,
    mut face: impl FnMut(f32, &Frame, Tongue) -> FaceMuscleState,
) -> Vec<FaceMuscleState> {
    fn mix<const N: usize>(a: &[f32; N], b: &[f32; N], t: f32) -> [f32; N] {
        std::array::from_fn(|k| a[k] + (b[k] - a[k]) * t)
    }
    let n = frames(duration_s, fps).unwrap_or(0);
    (0..n)
        .map(|i| {
            let t = (i as f32 + 0.5) / fps;
            let x = (t * RATE - 0.5).clamp(0.0, (raw.len() - 1) as f32);
            let (a, b) = (&raw[x as usize], &raw[(x as usize + 1).min(raw.len() - 1)]);
            face(t, &mix(&a.0, &b.0, x.fract()), mix(&a.1, &b.1, x.fract()))
        })
        .collect()
}

/// Loudness in [`BANDS`] bands of pitch for `n` frames, against the loud parts
/// of the recording; `None` when it is silent.
fn loudness(samples: &[f32], sample_rate: u32, n: usize) -> Option<Vec<[f32; BANDS]>> {
    let sr = sample_rate as f32;
    let wide = (sr * 0.025).round() as usize;
    let size = (wide.max((sr * 0.04).ceil() as usize)).next_power_of_two();
    let window: Vec<f32> =
        (0..wide).map(|i| 0.5 - 0.5 * (2.0 * PI * (i as f32 + 0.5) / wide as f32).cos()).collect();
    let total: f32 = window.iter().sum();
    let mel = |f: f32| 2595.0 * (1.0 + f / 700.0).log10();
    let (low, high) = (mel(80.0), mel(7600.0));
    let step = (high - low) / (BANDS as f32 + 1.0);
    // Each band is a triangle over pitch whose weights sum to 1.
    let mut parts: Vec<Vec<(usize, f32)>> = vec![Vec::new(); BANDS];
    for bin in 0..=size / 2 {
        let x = (mel(bin as f32 * sr / size as f32) - low) / step;
        for (b, part) in parts.iter_mut().enumerate() {
            let w = 1.0 - (x - b as f32 - 1.0).abs();
            if w > 0.0 {
                part.push((bin, w));
            }
        }
    }
    for part in &mut parts {
        let sum: f32 = part.iter().map(|p| p.1).sum();
        part.iter_mut().for_each(|p| p.1 /= sum);
    }
    let clean = |i: isize| usize::try_from(i).ok().and_then(|i| samples.get(i)).filter(|v| v.is_finite());
    let mut any = false;
    let mut re = vec![0.0_f32; size];
    let mut im = vec![0.0_f32; size];
    let mut all: Vec<[f32; BANDS]> = (0..n)
        .map(|i| {
            let from = ((i as f32 + 0.5) / RATE * sr).round() as isize - (wide / 2) as isize;
            re.fill(0.0);
            im.fill(0.0);
            for (k, w) in window.iter().enumerate() {
                let v = clean(from + k as isize).map_or(0.0, |v| v.clamp(-1.0, 1.0));
                any |= v.abs() > 1e-3;
                re[k] = v * w / total;
            }
            fft(&mut re, &mut im);
            std::array::from_fn(|b| {
                let power: f32 = parts[b].iter().map(|&(k, w)| (re[k] * re[k] + im[k] * im[k]) * w).sum();
                (power + 1e-10).ln()
            })
        })
        .collect();
    if !any {
        return None;
    }
    let mut level: Vec<f32> = all.iter().map(|b| b.iter().sum::<f32>() / BANDS as f32).collect();
    level.sort_by(f32::total_cmp);
    let loud = level[(0.95 * (n - 1) as f32) as usize];
    all.iter_mut().flatten().for_each(|v| *v = ((*v - loud) / 4.0).clamp(-3.0, 1.5));
    Some(all)
}

/// In-place Fourier transform; the length is a power of two.
fn fft(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut half = 1;
    while half < n {
        for k in 0..half {
            let (s, c) = (-PI * k as f32 / half as f32).sin_cos();
            for a in (k..n).step_by(2 * half) {
                let b = a + half;
                let (x, y) = (re[b] * c - im[b] * s, re[b] * s + im[b] * c);
                (re[b], im[b]) = (re[a] - x, im[a] - y);
                re[a] += x;
                im[a] += y;
            }
        }
        half *= 2;
    }
}

/// Sounds with their true times as a singing or speaking voice gives them: a line
/// each, `sound,start_s,end_s`, in ARPABET (`sil` for silence). `None` when a line
/// can't be read. The end of a gliding vowel is short however long it is held, as
/// singers do it.
#[must_use]
pub fn timed(text: &str) -> Option<Vec<Sound>> {
    /// The longest a glide lasts, seconds, and its share of a short vowel.
    const GLIDE: (f32, f32) = (0.16, 0.4);
    let mut said = Vec::new();
    for l in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with("sound,")) {
        let mut n = l.split(',').map(str::trim);
        let (name, start, end) = (n.next()?, n.next()?.parse::<f32>().ok()?, n.next()?.parse::<f32>().ok()?);
        if !(start.is_finite() && end.is_finite() && end >= start) {
            return None;
        }
        let (first, then) = arpabet(name)?;
        let turn = then.map_or(end, |_| end - GLIDE.0.min(GLIDE.1 * (end - start)));
        said.push(Sound { phone: first, start, end: turn });
        said.extend(then.map(|phone| Sound { phone, start: turn, end }));
    }
    Some(said)
}

/// The sound, and the one it glides to.
fn arpabet(name: &str) -> Option<(Phone, Option<Phone>)> {
    use Phone as P;
    let lower = name.to_ascii_lowercase();
    Some(match lower.trim_end_matches(|c: char| c.is_ascii_digit()) {
        "aa" | "ae" | "ah" | "ax" => (P::A, None),
        "ao" => (P::O, None),
        "eh" => (P::E, None),
        "er" | "r" => (P::R, None),
        "ih" | "iy" => (P::I, None),
        "uh" | "uw" | "w" => (P::U, None),
        "aw" => (P::A, Some(P::U)),
        "ay" => (P::A, Some(P::I)),
        "ey" => (P::E, Some(P::I)),
        "ow" => (P::O, Some(P::U)),
        "oy" => (P::O, Some(P::I)),
        "b" => (P::B, None),
        "ch" => (P::Ch, None),
        "d" | "dx" => (P::D, None),
        "dh" | "th" => (P::Th, None),
        "f" => (P::F, None),
        "g" => (P::G, None),
        "hh" => (P::H, None),
        "jh" => (P::Dzh, None),
        "k" | "ng" => (P::K, None),
        "l" => (P::L, None),
        "m" => (P::M, None),
        "n" => (P::N, None),
        "p" => (P::P, None),
        "s" => (P::S, None),
        "sh" => (P::Sh, None),
        "t" => (P::T, None),
        "v" => (P::V, None),
        "y" => (P::Y, None),
        "z" => (P::Z, None),
        "zh" => (P::Zh, None),
        "sil" | "sp" | "br" | "pau" => (P::Rest, None),
        _ => return None,
    })
}

/// English text as sounds that fill `duration_s`, by simple spelling rules:
/// good enough for lips, not for a voice. With a voice at hand use
/// [`Talk::hear`], or sounds with their true times.
#[must_use]
pub fn spell(text: &str, duration_s: f32) -> Vec<Sound> {
    let talk = Talk::builtin();
    let mut said: Vec<(Phone, f32)> = vec![(Phone::Rest, 0.08)];
    let lower = text.to_lowercase();
    let mut word = Vec::new();
    for c in lower.chars().chain([' ']) {
        if c.is_ascii_alphabetic() {
            word.push(c);
            continue;
        }
        if c == '\'' {
            continue;
        }
        said.extend(word_phones(&word).into_iter().map(|p| (p, talk.length(p))));
        word.clear();
        match c {
            ',' | ';' | ':' => said.push((Phone::Rest, 0.22)),
            '.' | '!' | '?' => said.push((Phone::Rest, 0.35)),
            _ => {}
        }
    }
    if said.iter().all(|s| s.0 == Phone::Rest) || !(duration_s.is_finite() && duration_s > 0.0) {
        return Vec::new();
    }
    if said.last().is_some_and(|s| s.0 != Phone::Rest) {
        said.push((Phone::Rest, 0.1));
    }
    let k = duration_s / said.iter().map(|s| s.1).sum::<f32>();
    let mut start = 0.0;
    said.into_iter()
        .map(|(phone, length)| {
            let end = start + length * k;
            let sound = Sound { phone, start, end };
            start = end;
            sound
        })
        .collect()
}

fn word_phones(w: &[char]) -> Vec<Phone> {
    use Phone as P;
    let vowel = |c: char| "aeiouy".contains(c);
    let mut out = Vec::new();
    let mut i = 0;
    while i < w.len() {
        let c = w[i];
        let next = w.get(i + 1).copied().unwrap_or(' ');
        let after = w.get(i + 2).copied().unwrap_or(' ');
        // "time", "make": the last e is silent and makes the vowel long.
        let long = i + 3 == w.len() && after == 'e' && !vowel(next);
        let last = i + 1 == w.len();
        let (sounds, used): (&[P], usize) = match (c, next) {
            ('s', 'h') => (&[P::Sh], 2),
            ('c', 'h') => (&[P::Ch], 2),
            ('t', 'h') => (&[P::Th], 2),
            ('p', 'h') => (&[P::F], 2),
            ('w', 'h') => (&[P::U], 2),
            ('c', 'k') => (&[P::K], 2),
            ('q', 'u') => (&[P::K, P::U], 2),
            ('k', 'n') if i == 0 => (&[P::N], 2),
            ('w', 'r') if i == 0 => (&[P::R], 2),
            ('g', 'h') if i > 0 => (&[], 2),
            ('o', 'o') => (&[P::U], 2),
            ('o', 'u' | 'w') => (&[P::A, P::U], 2),
            ('o', 'i' | 'y') => (&[P::O, P::I], 2),
            ('e', 'e' | 'a') => (&[P::I], 2),
            ('a', 'i' | 'y') | ('e', 'y') => (&[P::E, P::I], 2),
            ('a', 'u' | 'w') => (&[P::O], 2),
            _ if c == next && !vowel(c) => (&[], 1),
            ('a', _) if long => (&[P::E, P::I], 1),
            ('i', _) if long => (&[P::A, P::I], 1),
            ('o', _) if long || last => (&[P::O, P::U], 1),
            ('i', _) if w.len() == 1 => (&[P::A, P::I], 1),
            ('e', _) if last && w.len() <= 3 => (&[P::I], 1),
            ('e', _) if last => (&[], 1),
            ('a', _) => (&[P::A], 1),
            ('e', _) => (&[P::E], 1),
            ('i', _) => (&[P::I], 1),
            ('o', _) => (&[P::O], 1),
            ('u', _) if long || last => (&[P::U], 1),
            ('u', _) => (&[P::A], 1),
            ('y', _) if i == 0 => (&[P::Y], 1),
            ('y', _) if w.len() <= 3 => (&[P::A, P::I], 1),
            ('y', _) => (&[P::I], 1),
            ('c', 'e' | 'i' | 'y') => (&[P::S], 1),
            ('b', _) => (&[P::B], 1),
            ('c' | 'k' | 'q', _) => (&[P::K], 1),
            ('d', _) => (&[P::D], 1),
            ('f', _) => (&[P::F], 1),
            ('g', _) => (&[P::G], 1),
            ('h', _) => (&[P::H], 1),
            ('j', _) => (&[P::Dzh], 1),
            ('l', _) => (&[P::L], 1),
            ('m', _) => (&[P::M], 1),
            ('n', _) => (&[P::N], 1),
            ('p', _) => (&[P::P], 1),
            ('r', _) => (&[P::R], 1),
            ('s', _) => (&[P::S], 1),
            ('t', _) => (&[P::T], 1),
            ('v', _) => (&[P::V], 1),
            ('w', _) => (&[P::U], 1),
            ('x', _) => (&[P::K, P::S], 1),
            ('z', _) => (&[P::Z], 1),
            _ => (&[], 1),
        };
        out.extend_from_slice(sounds);
        i += used;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: &Frame, want: [f32; 6]) {
        for (k, w) in [0, 1, 2, 7, 12, 18].into_iter().zip(want) {
            assert!((a[k] - w).abs() < 3e-3, "output {k}: {} for {w}", a[k]);
        }
    }

    /// Numbers from the script that fitted it.
    #[test]
    fn it_says_what_was_learned() {
        let s = |phone, start, end| Sound { phone, start, end };
        let sounds = [
            s(Phone::Rest, 0.0, 0.2),
            s(Phone::M, 0.2, 0.3),
            s(Phone::A, 0.3, 0.45),
            s(Phone::P, 0.45, 0.52),
            s(Phone::U, 0.52, 0.7),
        ];
        let raw = Talk::builtin().say_raw(&sounds, 42);
        close(&raw[16].0, [0.0451, -0.0287, 0.0163, 0.0487, 0.0031, 1.0227]);
        close(&raw[24].0, [0.2136, 0.1775, 0.1094, 0.0767, 0.2749, 0.2452]);
        close(&raw[36].0, [0.0291, 0.1748, 0.7055, 0.1261, -0.1289, 1.5025]);
    }

    #[test]
    fn the_tongue_moves_as_measured() {
        let s = |phone, start, end| Sound { phone, start, end };
        let sounds = [
            s(Phone::Rest, 0.0, 0.2),
            s(Phone::T, 0.2, 0.3),
            s(Phone::A, 0.3, 0.45),
            s(Phone::L, 0.45, 0.52),
            s(Phone::U, 0.52, 0.7),
        ];
        let raw = Talk::builtin().say_raw(&sounds, 42);
        // Numbers from the script that fitted it.
        for (i, want) in [(15, [0.7197, 0.0365]), (24, [0.0205, -0.6444]), (30, [0.4017, -0.7678])] {
            let got = raw[i].1;
            assert!((got[0] - want[0]).abs() < 3e-3 && (got[1] - want[1]).abs() < 3e-3, "{i}: {got:?}");
        }
    }

    #[test]
    fn th_puts_the_tongue_between_the_teeth() {
        let sounds = spell("the other three", 1.2);
        let ths: Vec<_> = sounds.iter().filter(|s| s.phone == Phone::Th).collect();
        assert_eq!(ths.len(), 3);
        let all = Talk::builtin().say(&sounds, 1.2, 60.0);
        for s in ths {
            let f = &all[((s.start + s.end) * 30.0) as usize + 1];
            assert!(f.values[62] > 0.2 && f.values[57] > 0.12, "{s:?}");
        }
        assert!(all.iter().all(|f| f.values[62] < 0.3));
    }

    #[test]
    fn it_hears_what_was_learned() {
        let sr = 24_000;
        let voice: Vec<f32> = (0..sr)
            .map(|i| {
                let t = f64::from(i) / f64::from(sr);
                let tau = std::f64::consts::TAU;
                let v = 0.3 * (tau * (200.0 * t + 900.0 * t * t)).sin() * (0.5 + 0.5 * (tau * 3.0 * t).sin());
                v as f32
            })
            .collect();
        let bands = loudness(&voice, sr, 60).unwrap();
        let raw = Talk::builtin().hear_raw(&bands);
        close(&raw[10].0, [0.1664, 0.252, 0.211, 0.0817, 0.2477, 0.2788]);
        close(&raw[30].0, [0.1766, 0.1987, -0.0811, 0.0407, 0.2426, 0.2109]);
        close(&raw[50].0, [0.0884, 0.1049, -0.1957, -0.0126, 0.3653, 0.2154]);
    }

    #[test]
    fn lips_meet_on_every_m_b_and_p() {
        for (text, seconds) in [("Maybe Bob made a map", 1.6), ("Pam, buy me a big pump", 1.4)] {
            let sounds = spell(text, seconds);
            let shut: Vec<_> =
                sounds.iter().filter(|s| matches!(s.phone, Phone::M | Phone::B | Phone::P)).collect();
            assert!(shut.len() >= 5);
            for fps in [24.0, 60.0] {
                let all = Talk::builtin().say(&sounds, seconds, fps);
                for s in &shut {
                    let from = ((s.start - 0.02) * fps).max(0.0) as usize;
                    let to = (((s.end + 0.06) * fps) as usize).min(all.len() - 1);
                    let best = all[from..=to].iter().map(|f| f.values[44]).fold(0.0, f32::max);
                    assert!(best > 0.9, "{text} at {fps}: {s:?} {best}");
                }
            }
        }
    }

    #[test]
    fn spelling() {
        use Phone as P;
        let word = |w: &str| word_phones(&w.chars().collect::<Vec<_>>());
        assert_eq!(word("time"), [P::T, P::A, P::I, P::M]);
        assert_eq!(word("hello"), [P::H, P::E, P::L, P::O, P::U]);
        assert_eq!(word("she"), [P::Sh, P::I]);
        assert_eq!(word("people").iter().filter(|p| **p == P::P).count(), 2);
        let s = spell("Hello world.", 2.0);
        assert!((s.last().unwrap().end - 2.0).abs() < 1e-4);
        assert!(s.windows(2).all(|w| w[0].end == w[1].start));
        assert!(spell("... !", 1.0).is_empty() && spell("hi", f32::NAN).is_empty());
    }

    #[test]
    fn nothing_breaks_it() {
        let t = Talk::builtin();
        assert!(t.hear(&[], 16_000, 30.0).is_empty() && t.hear(&[0.1; 100], 0, 30.0).is_empty());
        assert!(t.say(&[], -1.0, 30.0).is_empty() && t.say(&[], 1.0, f32::NAN).is_empty());
        let odd = [f32::NAN, f32::INFINITY, 0.3, -9.0].repeat(4_000);
        let all = t.hear(&odd, 16_000, 30.0);
        assert_eq!(all.len(), 30);
        assert!(all.iter().flat_map(|f| f.values).all(|v| v.is_finite()));
    }

    #[test]
    fn a_sung_line_with_times() {
        assert!(timed("sound,start_s,end_s\nqq,0,1").is_none());
        let text = "sound,start_s,end_s\nsil,0,0.1\nm,0.1,0.2\niy,0.2,0.8\nw,0.8,0.86\ney1,0.86,1.6\nsil,1.6,1.8\n";
        let sounds = timed(text).unwrap();
        let glide = sounds.iter().rev().nth(1).unwrap();
        assert!(glide.phone == Phone::I && (glide.end - glide.start - 0.16).abs() < 1e-5);
        let fps = 100.0;
        let (sung, said) = (Talk::builtin().sing(&sounds, 1.8, fps), Talk::builtin().say(&sounds, 1.8, fps));
        let at = |f: &[FaceMuscleState], t: f32, k: usize| f[(t * fps) as usize].values[k];
        assert!(at(&sung, 0.15, 44) > 0.95, "lips meet on the m");
        assert!(at(&sung, 0.24, 44) < 0.5, "and are open early in the vowel: {}", at(&sung, 0.24, 44));
        assert!(at(&sung, 0.83, 26) > 0.6, "round on the w");
        assert!(at(&sung, 1.2, 26) < 0.15, "and not on the ay");
        assert!(at(&sung, 1.2, 57) > 1.4 * at(&said, 1.2, 57), "wider than talking");
        for (a, b) in sung.iter().zip(&sung[1..]) {
            assert!(a.values.iter().zip(&b.values).all(|(a, b)| (a - b).abs() < 0.5));
        }
    }

    #[test]
    fn a_mouth_that_sings_moves_the_face() {
        let text = "at,open_mm,wide_mm,tip_mm2,back_mm2,busy\n0,0,45,400,300,1\n1,12,45,400,300,1\n2,5.6,15,900,80,1\n3,2,45,0,300,1\n4,6,45,400,300,0\n";
        let mouths = Mouth::read(text).unwrap();
        assert_eq!(mouths.len(), 5);
        assert!(Mouth::read("0,1,2,3,4,5").is_none() && Mouth::read("").is_none());
        let [m, a, u, t, rest] = [0, 1, 2, 3, 4].map(|i| mouths[i].face().values);
        assert!(m[44] == 1.0 && m[57] == 0.0);
        assert!(a[44] == 0.0 && (a[57] * JAW_MM - 15.5).abs() < 0.1);
        assert!(u[26] > 0.4 && u[62] < -0.4 && u[57] < 0.4);
        assert!(t[64] == 1.0 && a[64] == 0.0);
        assert_eq!(rest, FaceMuscleState::neutral().values);
        let faces = Mouth::faces(&mouths, 24.0);
        assert_eq!(faces.len(), 96);
        assert!(faces.windows(2).all(|w| (w[1].values[57] - w[0].values[57]).abs() < 0.12));
        assert!(Mouth::faces(&[], 24.0).is_empty());
    }
}
