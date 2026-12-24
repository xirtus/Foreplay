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
//! Two ways in: [`Talk::say`] from sounds with their times ([`spell`] makes
//! them from English text), and [`Talk::hear`] from a recorded voice.
//!
//! On people left out of the fit (mean of all five, eight main mouth channels)
//! the movement correlates with the filmed one by 0.67 from sounds and 0.57
//! from the voice alone; the hand-written poses used before reached 0.38 and
//! moved the jaw more than twice as much as people do.

use std::f32::consts::PI;
use std::sync::OnceLock;

use crate::face_instinct::FaceMuscleState;

/// A sound of speech, as the mouth makes it. Voiced English `th` and the like
/// are spelled with the nearest of these.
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
}

fn smooth01(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// 1 while a sound that needs shut lips (m, b, p) is made. Lips arrive just
/// after the sound begins and leave just after it ends.
fn contact(sounds: &[Sound], t: f32) -> f32 {
    let shut = sounds.iter().filter(|s| matches!(s.phone, Phone::M | Phone::B | Phone::P));
    shut.map(|s| {
        let (from, to) = (s.start + 0.02, (s.end + 0.02).max(s.start + 0.06));
        smooth01((t - from + 0.045) / 0.045) * smooth01((to + 0.045 - t) / 0.045)
    })
    .fold(0.0, f32::max)
}

impl Talk {
    /// The one that comes with Foreplay.
    #[must_use]
    pub fn builtin() -> &'static Self {
        static TALK: OnceLock<Talk> = OnceLock::new();
        TALK.get_or_init(|| Self::from_bytes(include_bytes!("speech.bin")).expect("speech.bin"))
    }

    fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let body = bytes.strip_prefix(b"FPTALK01")?;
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
        };
        rest.is_empty().then_some(talk)
    }

    /// Usual length of a sound, seconds.
    #[must_use]
    pub fn length(&self, phone: Phone) -> f32 {
        self.lengths[phone as usize]
    }

    /// The face while `sounds` are said, `fps` frames a second for
    /// `duration_s`. Where no sound is given the mouth rests.
    #[must_use]
    pub fn say(&self, sounds: &[Sound], duration_s: f32, fps: f32) -> Vec<FaceMuscleState> {
        let Some(n) = frames(duration_s, RATE) else { return Vec::new() };
        let raw = self.say_raw(sounds, n);
        resample(&raw, duration_s, fps, |t, f| {
            // Lips that must meet do; elsewhere they may just as well.
            let met = contact(sounds, t).max(smooth01((f[OUT - 1] - 0.72) / 0.35));
            let tongue = sounds.iter().filter(|s| matches!(s.phone, Phone::T | Phone::D | Phone::N | Phone::L));
            let up = tongue
                .map(|s| smooth01((t - s.start + 0.04) / 0.05) * smooth01((s.end + 0.04 - t) / 0.05))
                .fold(0.0, f32::max);
            face(f, met, up)
        })
    }

    fn say_raw(&self, sounds: &[Sound], n: usize) -> Vec<Frame> {
        // Share of each frame that each sound fills; what is left is rest.
        const PAD: usize = 40;
        let mut share = vec![[0.0_f32; PHONES]; n + 2 * PAD];
        for s in sounds.iter().filter(|s| s.start.is_finite() && s.end.is_finite()) {
            let (a, b) = (s.start * RATE + PAD as f32, s.end * RATE + PAD as f32);
            let last = (b.ceil().max(0.0) as usize).min(share.len());
            for (i, row) in share.iter_mut().enumerate().take(last).skip(a.max(0.0) as usize) {
                row[s.phone as usize] += (b.min(i as f32 + 1.0) - a.max(i as f32)).max(0.0);
            }
        }
        for row in &mut share {
            if row.iter().sum::<f32>() < 0.5 {
                row[Phone::Rest as usize] = 1.0;
            }
        }
        (0..n)
            .map(|i| {
                let mut out: Frame = std::array::from_fn(|k| self.words_base[k]);
                for (lag, by_phone) in self.words.chunks_exact(PHONES * OUT).enumerate() {
                    let at = i + PAD + 3 * lag - 3 * (LAGS / 2);
                    for (p, by_out) in by_phone.chunks_exact(OUT).enumerate() {
                        let x = 0.25 * share[at - 1][p] + 0.5 * share[at][p] + 0.25 * share[at + 1][p];
                        if x != 0.0 {
                            out.iter_mut().zip(by_out).for_each(|(o, w)| *o += w * x);
                        }
                    }
                }
                out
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
            return resample(&vec![[0.0; OUT]; n], duration, fps, |_, _| FaceMuscleState::neutral());
        };
        let raw = self.hear_raw(&bands);
        resample(&raw, duration, fps, |_, f| face(f, smooth01((f[OUT - 1] - 0.45) / 0.35), 0.0))
    }

    fn hear_raw(&self, bands: &[[f32; BANDS]]) -> Vec<Frame> {
        let n = bands.len();
        let near = |i: isize| i.clamp(0, n as isize - 1) as usize;
        let sharp: Vec<Frame> = (0..n as isize)
            .map(|i| {
                let mut hidden: [f32; HIDDEN] = std::array::from_fn(|k| self.first_base[k]);
                let heard = HEAR_LAGS.iter().flat_map(|l| &bands[near(i + l)]);
                for (j, x) in heard.enumerate() {
                    let x = (x - self.mean[j]) * self.scale[j];
                    let row = &self.first[j * HIDDEN..(j + 1) * HIDDEN];
                    hidden.iter_mut().zip(row).for_each(|(h, w)| *h += w * x);
                }
                let mut out: Frame = std::array::from_fn(|k| self.second_base[k]);
                for (h, row) in hidden.iter().zip(self.second.chunks_exact(OUT)) {
                    out.iter_mut().zip(row).for_each(|(o, w)| *o += w * h.tanh());
                }
                out
            })
            .collect();
        // Lips have weight: a bell of 0.15 s.
        let bell: [f32; 9] = std::array::from_fn(|k| 0.1 * (1.0 - (2.0 * PI * (k as f32 + 1.0) / 10.0).cos()));
        (0..n as isize)
            .map(|i| {
                std::array::from_fn(|k| {
                    bell.iter().enumerate().map(|(j, w)| w * sharp[near(i + j as isize - 4)][k]).sum()
                })
            })
            .collect()
    }
}

/// Muscles of a learned frame; `met` 1 shuts the lips.
fn face(f: &Frame, met: f32, tongue_up: f32) -> FaceMuscleState {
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
    s.values[64] = 0.35 * tongue_up;
    s
}

fn frames(duration_s: f32, fps: f32) -> Option<usize> {
    let sound = duration_s.is_finite() && duration_s > 0.0 && fps.is_finite() && fps > 0.0;
    sound.then(|| (duration_s * fps).round().clamp(1.0, 1_000_000.0) as usize)
}

/// `raw` at [`RATE`] as faces at `fps`.
fn resample(
    raw: &[Frame],
    duration_s: f32,
    fps: f32,
    mut face: impl FnMut(f32, &Frame) -> FaceMuscleState,
) -> Vec<FaceMuscleState> {
    let n = frames(duration_s, fps).unwrap_or(0);
    (0..n)
        .map(|i| {
            let t = (i as f32 + 0.5) / fps;
            let x = (t * RATE - 0.5).clamp(0.0, (raw.len() - 1) as f32);
            let (a, b) = (x as usize, (x as usize + 1).min(raw.len() - 1));
            let mid: Frame = std::array::from_fn(|k| raw[a][k] + (raw[b][k] - raw[a][k]) * x.fract());
            face(t, &mid)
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
            ('t', 'h') => (&[P::D], 2),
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
        close(&raw[16], [0.0451, -0.0287, 0.0163, 0.0487, 0.0031, 1.0227]);
        close(&raw[24], [0.2136, 0.1775, 0.1094, 0.0767, 0.2749, 0.2452]);
        close(&raw[36], [0.0291, 0.1748, 0.7055, 0.1261, -0.1289, 1.5025]);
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
        close(&raw[10], [0.1664, 0.252, 0.211, 0.0817, 0.2477, 0.2788]);
        close(&raw[30], [0.1766, 0.1987, -0.0811, 0.0407, 0.2426, 0.2109]);
        close(&raw[50], [0.0884, 0.1049, -0.1957, -0.0126, 0.3653, 0.2154]);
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
}
