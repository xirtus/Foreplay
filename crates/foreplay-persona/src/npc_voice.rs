// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A voice for somebody in a game: what they say or sing, and the face that
//! goes with it.
//!
//! [`SpokenLine`] is the face of one line, made once from the sounds of a voice
//! and their times (`sound,start_s,end_s`, as Ursula writes them). [`NpcVoice`]
//! says lines one after the other. It has no clock of its own: the game asks
//! what is said at a time and gives the *same* time to the sound
//! (`IslandSoundscape::set_voice` in `foreplay-audio`), so lips and voice
//! can't drift apart. Who made the recording doesn't matter here, and nothing
//! here depends on it.

use std::collections::VecDeque;
use std::sync::Arc;

use bevy_ecs::component::Component;
use foreplay_motion::feeling::Felt;
use foreplay_motion::performer::perform;
use foreplay_motion::speech::{Phone, Sound, Talk, timed};
use foreplay_motion::{FACE_MUSCLE_CHANNELS, FaceMuscleState};

/// A timed `0..=14` viseme span matching [`crate::PersonaSpeechAudioBridge::phoneme_from_id`],
/// Ursula's `voice_dna.rs` viseme table, and `sound,start_s,end_s` sidecar CSVs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VisemeSpan {
    pub start_s: f32,
    pub end_s: f32,
    /// `0=Sil, 1=PP, 2=FF, 3=TH, 4=DD, 5=KK, 6=CH, 7=SS, 8=NN, 9=RR, 10=AA, 11=EE, 12=IH, 13=OH, 14=OU`.
    pub phoneme_id: u8,
}

/// Optional 9-column viseme weights (`jaw,funnel,pucker,smile,press`), each in `[0.0, 1.0]`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VisemeWeights {
    pub jaw: f32,
    pub funnel: f32,
    pub pucker: f32,
    pub smile: f32,
    pub press: f32,
}

impl VisemeWeights {
    /// Conservative neutral articulation preset for 3-column CSVs without explicit weights.
    #[must_use]
    pub const fn for_viseme_id(id: u8) -> Self {
        match id {
            1 => Self { jaw: 0.0, funnel: 0.0, pucker: 0.0, smile: 0.0, press: 0.85 },
            2 => Self { jaw: 0.1, funnel: 0.0, pucker: 0.0, smile: 0.0, press: 0.45 },
            3 => Self { jaw: 0.15, funnel: 0.0, pucker: 0.0, smile: 0.1, press: 0.0 },
            4 => Self { jaw: 0.25, funnel: 0.0, pucker: 0.0, smile: 0.0, press: 0.0 },
            5 => Self { jaw: 0.30, funnel: 0.0, pucker: 0.0, smile: 0.0, press: 0.0 },
            6 => Self { jaw: 0.20, funnel: 0.35, pucker: 0.2, smile: 0.0, press: 0.0 },
            7 => Self { jaw: 0.12, funnel: 0.0, pucker: 0.0, smile: 0.25, press: 0.0 },
            8 => Self { jaw: 0.18, funnel: 0.0, pucker: 0.0, smile: 0.0, press: 0.0 },
            9 => Self { jaw: 0.20, funnel: 0.30, pucker: 0.25, smile: 0.0, press: 0.0 },
            10 => Self { jaw: 0.72, funnel: 0.05, pucker: 0.0, smile: 0.0, press: 0.0 },
            11 => Self { jaw: 0.22, funnel: 0.0, pucker: 0.0, smile: 0.60, press: 0.0 },
            12 => Self { jaw: 0.28, funnel: 0.0, pucker: 0.0, smile: 0.25, press: 0.0 },
            13 => Self { jaw: 0.42, funnel: 0.68, pucker: 0.55, smile: 0.0, press: 0.0 },
            14 => Self { jaw: 0.22, funnel: 0.58, pucker: 0.85, smile: 0.0, press: 0.0 },
            _ => Self { jaw: 0.0, funnel: 0.0, pucker: 0.0, smile: 0.0, press: 0.0 },
        }
    }
}

/// Computes a normalized `[0.0, 1.0]` RMS amplitude envelope from mono PCM samples.
#[must_use]
pub fn compute_rms_envelope(samples: &[f32], sample_rate: f32, hop_s: f32) -> Vec<f32> {
    if samples.is_empty() || !sample_rate.is_finite() || sample_rate <= 0.0 || !hop_s.is_finite() || hop_s <= 0.0 {
        return Vec::new();
    }
    let hop = ((sample_rate * hop_s).round() as usize).max(1);
    let mut out = Vec::with_capacity(samples.len().div_ceil(hop));
    let mut peak = 0.0_f32;
    for chunk in samples.chunks(hop) {
        let mut sum = 0.0_f32;
        for &s in chunk {
            if s.is_finite() {
                sum += s * s;
            }
        }
        let rms = (sum / chunk.len() as f32).sqrt();
        if rms > peak {
            peak = rms;
        }
        out.push(rms);
    }
    if peak > 1e-6 {
        let inv = 1.0 / peak;
        for v in &mut out {
            *v = (*v * inv).clamp(0.0, 1.0);
        }
    }
    out
}

#[derive(Clone, Debug)]
struct RmsEnvelope {
    hop_s: f32,
    values: Vec<f32>,
}

impl RmsEnvelope {
    fn at(&self, t: f32) -> f32 {
        if !t.is_finite() || self.values.is_empty() || self.hop_s <= 0.0 {
            return 0.0;
        }
        let x = (t / self.hop_s).max(0.0);
        let last = self.values.len() - 1;
        let i = (x as usize).min(last);
        let j = (i + 1).min(last);
        let f = if i == last { 0.0 } else { x.fract() };
        (self.values[i] + (self.values[j] - self.values[i]) * f).clamp(0.0, 1.0)
    }
}

const fn class_gain(id: u8) -> f32 {
    match id {
        0 => 0.0,
        10..=14 => 1.0,
        8 | 9 => 0.72,
        2 | 3 | 6 | 7 => 0.55,
        _ => 0.40,
    }
}

/// Maps an ARPAbet phoneme label (case-insensitive, optional trailing stress
/// digits `0`/`1`/`2`) to the canonical `0..=14` Foreplay viseme ID.
#[must_use]
pub fn arpabet_to_viseme_id(ph: &str) -> u8 {
    let base = ph.trim().trim_end_matches(|c: char| c.is_ascii_digit());
    let bytes = base.as_bytes();
    if bytes.is_empty() || bytes.len() > 8 {
        return 0;
    }
    let mut lower = [0u8; 8];
    for (dst, &src) in lower.iter_mut().zip(bytes) {
        *dst = src.to_ascii_lowercase();
    }
    match &lower[..bytes.len()] {
        b"sil" | b"sp" | b"spn" | b"pau" | b"br" | b"ap" => 0,
        b"p" | b"b" | b"m" | b"pp" => 1,
        b"f" | b"v" | b"ff" => 2,
        b"th" | b"dh" => 3,
        b"t" | b"d" | b"l" | b"dd" | b"dx" => 4,
        b"k" | b"g" | b"hh" | b"h" | b"kk" => 5,
        b"ch" | b"jh" | b"sh" | b"zh" => 6,
        b"s" | b"z" | b"ss" => 7,
        b"n" | b"ng" | b"nn" => 8,
        b"r" | b"er" | b"w" | b"rr" => 9,
        b"aa" | b"ae" | b"ah" | b"ao" | b"aw" | b"ay" | b"ax" => 10,
        b"iy" | b"ey" | b"y" | b"ee" => 11,
        b"ih" | b"eh" => 12,
        b"ow" | b"oy" | b"oh" => 13,
        b"uw" | b"uh" | b"ou" => 14,
        _ => 0,
    }
}

/// Maps a [`Phone`] value to the canonical `0..=14` Foreplay viseme ID.
#[must_use]
pub const fn phone_to_viseme_id(phone: Phone) -> u8 {
    match phone {
        Phone::Rest => 0,
        Phone::P | Phone::B | Phone::M => 1,
        Phone::F | Phone::V => 2,
        Phone::Th => 3,
        Phone::T | Phone::D | Phone::L | Phone::Ly => 4,
        Phone::K | Phone::G | Phone::H => 5,
        Phone::Ch | Phone::Chy | Phone::Dzh | Phone::Dzhy | Phone::Sh | Phone::Zh => 6,
        Phone::S | Phone::Z | Phone::Ts => 7,
        Phone::N | Phone::Ny => 8,
        Phone::R => 9,
        Phone::A => 10,
        Phone::Y => 11,
        Phone::E | Phone::I => 12,
        Phone::O => 13,
        Phone::U => 14,
    }
}

/// Parses `sound,start_s,end_s` (and optional trailing columns such as 9-column
/// viseme CSVs) directly into sorted `0..=14` [`VisemeSpan`] entries without
/// losing `IY`/`IH`/`NG`/`W`/`AO` distinctions.
#[must_use]
pub fn parse_sound_csv_visemes(csv: &str) -> Option<Vec<VisemeSpan>> {
    parse_sound_csv_with_weights(csv).map(|(spans, _)| spans)
}

fn parse_sound_csv_with_weights(csv: &str) -> Option<(Vec<VisemeSpan>, Vec<VisemeWeights>)> {
    let mut rows = Vec::new();
    for line in csv.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with("sound,")) {
        let mut cols = line.split(',').map(str::trim);
        let (label, start_s, end_s) = (
            cols.next()?,
            cols.next()?.parse::<f32>().ok()?,
            cols.next()?.parse::<f32>().ok()?,
        );
        if !(start_s.is_finite() && end_s.is_finite() && end_s >= start_s) {
            return None;
        }
        let default_id = arpabet_to_viseme_id(label);
        let (phoneme_id, weights) = match cols.next() {
            Some(vis_str) => {
                let id = vis_str.parse::<u8>().ok().filter(|&v| v <= 14)?;
                let mut vals = [0.0_f32; 5];
                let mut got = 0usize;
                for dst in &mut vals {
                    if let Some(tok) = cols.next() {
                        let v = tok.parse::<f32>().ok()?;
                        if !v.is_finite() {
                            return None;
                        }
                        *dst = v.clamp(0.0, 1.0);
                        got += 1;
                    }
                }
                let w = match got {
                    0 => VisemeWeights::for_viseme_id(id),
                    5 => VisemeWeights {
                        jaw: vals[0],
                        funnel: vals[1],
                        pucker: vals[2],
                        smile: vals[3],
                        press: vals[4],
                    },
                    _ => return None,
                };
                // Prefer ARPAbet label mapping when consistent; accept valid explicit 0..=14 ID.
                (if default_id != 0 { default_id } else { id }, w)
            }
            None => (default_id, VisemeWeights::for_viseme_id(default_id)),
        };
        rows.push((
            VisemeSpan {
                start_s: start_s.max(0.0),
                end_s: end_s.max(0.0),
                phoneme_id,
            },
            weights,
        ));
    }
    rows.sort_by(|a, b| a.0.start_s.total_cmp(&b.0.start_s).then_with(|| a.0.end_s.total_cmp(&b.0.end_s)));
    let (spans, weights) = rows.into_iter().unzip();
    Some((spans, weights))
}

/// Faces a second in a [`SpokenLine`]; in between they are mixed.
const FPS: f32 = 60.0;
/// The face comes to rest this long after the last sound (s).
const REST: f32 = 0.35;
/// From the face of a line that was cut short into the next (s).
const TURN: f64 = 0.12;

/// How a line is given.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Delivery {
    #[default]
    Said,
    /// Wider on long notes.
    Sung,
}

/// The face of somebody who says or sings one line: mouth, eyes, brows, head,
/// plus exact `0..=14` viseme spans locked to the same timeline clock.
#[derive(Clone, Debug)]
pub struct SpokenLine {
    faces: Vec<Felt>,
    spans: Vec<VisemeSpan>,
    weights: Vec<VisemeWeights>,
    prefix_max_end: Vec<f32>,
    rms: Option<RmsEnvelope>,
    delivery: Delivery,
    seconds: f32,
}

impl SpokenLine {
    /// `person`: whose way of looking around it is, such as their recipe's seed.
    #[must_use]
    pub fn new(sounds: &[Sound], how: Delivery, person: u64) -> Self {
        let mut spans: Vec<VisemeSpan> = sounds
            .iter()
            .filter(|s| s.start.is_finite() && s.end.is_finite() && s.end >= s.start)
            .map(|s| VisemeSpan {
                start_s: s.start.max(0.0),
                end_s: s.end.max(0.0),
                phoneme_id: phone_to_viseme_id(s.phone),
            })
            .collect();
        spans.sort_by(|a, b| a.start_s.total_cmp(&b.start_s).then_with(|| a.end_s.total_cmp(&b.end_s)));
        let weights = spans.iter().map(|s| VisemeWeights::for_viseme_id(s.phoneme_id)).collect();
        Self::build(sounds, spans, weights, how, person)
    }

    fn build(
        sounds: &[Sound],
        spans: Vec<VisemeSpan>,
        weights: Vec<VisemeWeights>,
        how: Delivery,
        person: u64,
    ) -> Self {
        let last = sounds.iter().map(|s| s.end).filter(|e| e.is_finite()).fold(0.0, f32::max);
        let seconds = last + REST;
        let talk = Talk::builtin();
        let mouth = match how {
            Delivery::Said => talk.say(sounds, seconds, FPS),
            Delivery::Sung => talk.sing(sounds, seconds, FPS),
        };
        let mut prefix_max_end = Vec::with_capacity(spans.len());
        let mut run = 0.0_f32;
        for s in &spans {
            run = run.max(s.end_s);
            prefix_max_end.push(run);
        }
        Self {
            faces: perform(&mouth, sounds, FPS, person),
            spans,
            weights,
            prefix_max_end,
            rms: None,
            delivery: how,
            seconds,
        }
    }

    /// From lines of `sound,start_s,end_s` (or 9-column viseme CSVs with
    /// `viseme_id,jaw,funnel,pucker,smile,press`). `None` when they can't be read.
    #[must_use]
    pub fn read(sounds: &str, how: Delivery, person: u64) -> Option<Self> {
        let parsed = timed(sounds)?;
        let (spans, weights) = parse_sound_csv_with_weights(sounds)?;
        Some(Self::build(&parsed, spans, weights, how, person))
    }

    /// Attaches a precomputed normalized `[0.0, 1.0]` RMS envelope sampled every `hop_s`.
    #[must_use]
    pub fn with_rms_envelope(mut self, hop_s: f32, values: Vec<f32>) -> Self {
        if hop_s.is_finite() && hop_s > 0.0 && !values.is_empty() {
            let clamped = values.into_iter().map(|v| if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }).collect();
            self.rms = Some(RmsEnvelope { hop_s, values: clamped });
        }
        self
    }

    /// How this line is delivered (`Said` vs `Sung`).
    #[must_use]
    pub const fn delivery(&self) -> Delivery {
        self.delivery
    }

    /// Whether this line is sung (e.g. from a `.sung.csv` sidecar).
    #[must_use]
    pub const fn is_sung(&self) -> bool {
        matches!(self.delivery, Delivery::Sung)
    }

    /// Until the face is at rest again.
    #[must_use]
    pub fn seconds(&self) -> f32 {
        self.seconds
    }

    /// All sorted `0..=14` viseme spans in this line.
    #[must_use]
    pub fn viseme_spans(&self) -> &[VisemeSpan] {
        &self.spans
    }

    fn span_index_at(&self, t: f32) -> Option<usize> {
        if !t.is_finite() || self.spans.is_empty() {
            return None;
        }
        let mut i = self.spans.partition_point(|s| s.start_s <= t);
        while let Some(prev) = i.checked_sub(1) {
            if self.prefix_max_end[prev] <= t {
                return None;
            }
            if t < self.spans[prev].end_s {
                return Some(prev);
            }
            i = prev;
        }
        None
    }

    /// Active `0..=14` viseme ID at `t` seconds into the line (`0` for silence).
    /// Handles both disjoint and overlapping forced-aligned spans deterministically.
    #[must_use]
    pub fn viseme_at(&self, t: f32) -> u8 {
        self.span_index_at(t).map_or(0, |i| self.spans[i].phoneme_id)
    }

    /// Explicit 9-column viseme weights (or class defaults for 3-column CSVs) at `t` seconds.
    #[must_use]
    pub fn viseme_weights_at(&self, t: f32) -> VisemeWeights {
        self.span_index_at(t).map_or_else(VisemeWeights::default, |i| self.weights[i])
    }

    /// Amplitude envelope in `[0.0, 1.0]` at `t` seconds: uses the attached RMS
    /// envelope when present, otherwise a smooth raised-cosine/trapezoid fallback
    /// scaled by phoneme class (never a hard binary `0/1` snap).
    #[must_use]
    pub fn amplitude_at(&self, t: f32) -> f32 {
        if let Some(env) = &self.rms {
            return env.at(t);
        }
        let Some(i) = self.span_index_at(t) else {
            return 0.0;
        };
        let s = self.spans[i];
        let peak = class_gain(s.phoneme_id);
        if peak <= 0.0 {
            return 0.0;
        }
        let dur = (s.end_s - s.start_s).max(1e-6);
        let ramp = (dur * 0.25).min(0.025);
        let into = (t - s.start_s).max(0.0);
        let left = (s.end_s - t).max(0.0);
        let edge = into.min(left);
        let shape = if edge >= ramp {
            1.0
        } else {
            let u = (edge / ramp).clamp(0.0, 1.0);
            0.5 - 0.5 * (std::f32::consts::PI * u).cos()
        };
        peak * shape
    }

    /// Writes boundary-clipped `0..=14` viseme spans overlapping `[start_s, end_s]`
    /// into `out` (reusing allocation for zero-alloc streaming chunk emission).
    pub fn clip_spans_for_window(&self, start_s: f32, end_s: f32, out: &mut Vec<VisemeSpan>) {
        out.clear();
        if !start_s.is_finite() || !end_s.is_finite() || end_s <= start_s {
            return;
        }
        for s in &self.spans {
            if s.end_s <= start_s {
                continue;
            }
            if s.start_s >= end_s {
                break;
            }
            out.push(VisemeSpan {
                start_s: s.start_s.max(start_s),
                end_s: s.end_s.min(end_s),
                phoneme_id: s.phoneme_id,
            });
        }
    }

    /// The face `t` seconds into the line.
    #[must_use]
    pub fn at(&self, t: f32) -> Felt {
        let (Some(last), true) = (self.faces.len().checked_sub(1), t.is_finite()) else { return calm() };
        // Each face is that of the middle of its stretch.
        let x = (t * FPS - 0.5).clamp(0.0, last as f32);
        let i = x as usize;
        mix(&self.faces[i], &self.faces[(i + 1).min(last)], x.fract())
    }
}

fn calm() -> Felt {
    Felt { face: FaceMuscleState::neutral(), head: [0.0; 3] }
}

fn mix(a: &Felt, b: &Felt, by: f32) -> Felt {
    let mut m = *a;
    for i in 0..FACE_MUSCLE_CHANNELS {
        m.face.values[i] += (b.face.values[i] - a.face.values[i]) * by;
    }
    for i in 0..3 {
        m.head[i] += (b.head[i] - a.head[i]) * by;
    }
    m
}

/// When a line is said.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum When {
    /// Cutting short whatever they say.
    #[default]
    Now,
    /// After everything they have to say already.
    Next,
    /// Only if they say nothing.
    IfQuiet,
}

/// A line and what is heard of it: `S` is whatever the game plays sound with.
#[derive(Clone, Debug)]
pub struct Utterance<S> {
    pub line: Arc<SpokenLine>,
    pub sound: S,
}

#[derive(Clone, Debug)]
struct Speaking<S> {
    what: Utterance<S>,
    began: f64,
    /// The face they had when this began.
    from: Option<Felt>,
}

/// What somebody says, on the game's clock (seconds).
#[derive(Clone, Debug, Component)]
pub struct NpcVoice<S: Send + Sync + 'static> {
    now: Option<Speaking<S>>,
    next: VecDeque<Utterance<S>>,
}

impl<S: Send + Sync + 'static> Default for NpcVoice<S> {
    fn default() -> Self {
        Self { now: None, next: VecDeque::new() }
    }
}

impl<S: Send + Sync + 'static> NpcVoice<S> {
    /// Has them say something. `false` when they were asked to say it only if quiet, and aren't.
    pub fn say(&mut self, what: Utterance<S>, when: When, clock: f64) -> bool {
        self.step(clock);
        match when {
            When::IfQuiet if self.now.is_some() => return false,
            When::Next if self.now.is_some() => self.next.push_back(what),
            _ => {
                let from = self.face(clock);
                self.next.clear();
                self.now = Some(Speaking { what, began: clock, from });
            }
        }
        true
    }

    /// Stops them, with what they still wanted to say.
    pub fn hush(&mut self) {
        self.now = None;
        self.next.clear();
    }

    /// Goes on to what they say at `clock`.
    pub fn step(&mut self, clock: f64) {
        while let Some(n) = &self.now {
            let end = n.began + f64::from(n.what.line.seconds());
            if clock < end {
                return;
            }
            self.now = self.next.pop_front().map(|what| Speaking { what, began: end, from: None });
        }
    }

    #[must_use]
    pub fn talks(&self) -> bool {
        self.now.is_some()
    }

    /// What is heard, and how far into it they are at `clock` (s).
    #[must_use]
    pub fn sound(&self, clock: f64) -> Option<(&S, f32)> {
        self.now.as_ref().map(|n| (&n.what.sound, (clock - n.began) as f32))
    }

    /// Delivery mode (`Said` or `Sung`) of the line currently being spoken.
    #[must_use]
    pub fn delivery(&self) -> Option<Delivery> {
        self.now.as_ref().map(|n| n.what.line.delivery())
    }

    /// Their active `0..=14` viseme ID and smooth RMS/coarticulation amplitude
    /// `(phoneme_id, amplitude)` at `clock`, ready for
    /// [`crate::PersonaSpeechAudioBridge::apply_phoneme`].
    #[must_use]
    pub fn viseme(&self, clock: f64) -> Option<(u8, f32)> {
        let n = self.now.as_ref()?;
        let t = (clock - n.began) as f32;
        Some((n.what.line.viseme_at(t), n.what.line.amplitude_at(t)))
    }

    /// Active `0..=14` viseme ID, amplitude, and explicit/default 9-column weights at `clock`.
    #[must_use]
    pub fn viseme_weights(&self, clock: f64) -> Option<(u8, f32, VisemeWeights)> {
        let n = self.now.as_ref()?;
        let t = (clock - n.began) as f32;
        Some((
            n.what.line.viseme_at(t),
            n.what.line.amplitude_at(t),
            n.what.line.viseme_weights_at(t),
        ))
    }

    /// Their face at `clock`, or `None` while they are quiet.
    #[must_use]
    pub fn face(&self, clock: f64) -> Option<Felt> {
        let n = self.now.as_ref()?;
        let t = clock - n.began;
        let face = n.what.line.at(t as f32);
        Some(match &n.from {
            Some(from) if t < TURN => mix(from, &face, (t / TURN).clamp(0.0, 1.0) as f32),
            _ => face,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LINE: &str = "sound,start_s,end_s\nsil,0,0.3\nm,0.3,0.42\naa,0.42,0.9\np,0.9,1.0\nah,1.0,1.4\nsil,1.4,1.5\n";
    const JAW: usize = 57;
    const EYES: usize = 52;

    fn line() -> Arc<SpokenLine> {
        Arc::new(SpokenLine::read(LINE, Delivery::Said, 7).unwrap())
    }

    fn says(sound: u8) -> Utterance<u8> {
        Utterance { line: line(), sound }
    }

    /// The jaw is open on the vowels and up for the *m* and the *p*, when the
    /// sounds say so; the eyes don't stand still.
    #[test]
    fn the_face_keeps_the_times_of_the_voice() {
        for how in [Delivery::Said, Delivery::Sung] {
            let l = SpokenLine::read(LINE, how, 7).unwrap();
            let jaw = |t: f32| l.at(t).face.values[JAW];
            assert!(jaw(0.65) > jaw(0.36) + 0.05 && jaw(0.65) > jaw(0.95) + 0.05, "{how:?}: {} {} {}", jaw(0.36), jaw(0.65), jaw(0.95));
            assert!((l.seconds() - 1.85).abs() < 1e-3);
            let looks: Vec<f32> = (0..150).map(|i| l.at(i as f32 * 0.01).face.values[EYES]).collect();
            let (low, high) = looks.iter().fold((1.0f32, -1.0f32), |(a, b), x| (a.min(*x), b.max(*x)));
            assert!(high - low > 0.03, "{how:?}: eyes stand still");
        }
    }

    #[test]
    fn no_jump_between_two_pictures() {
        let l = line();
        for i in 0..1850 {
            let (a, b) = (l.at(i as f32 * 1e-3), l.at((i + 1) as f32 * 1e-3));
            assert!((a.face.values[JAW] - b.face.values[JAW]).abs() < 0.03);
        }
        for t in [-5.0, 99.0, f32::NAN] {
            assert!(l.at(t).face.values.iter().all(|v| v.is_finite()));
        }
        assert!(SpokenLine::new(&[], Delivery::Said, 1).at(0.1).face.values.iter().all(|v| v.is_finite()));
        assert!(SpokenLine::read("aa,zero,1", Delivery::Said, 1).is_none());
    }

    #[test]
    fn one_line_after_the_other() {
        let mut v = NpcVoice::default();
        assert!(v.face(0.0).is_none() && v.sound(0.0).is_none());
        assert!(v.say(says(1), When::Now, 100.0));
        assert!(v.say(says(2), When::Next, 100.5));
        assert!(!v.say(says(3), When::IfQuiet, 100.6));
        assert_eq!(v.sound(101.0), Some((&1, 1.0)));
        // The second begins where the first ends, whenever somebody looks.
        v.step(102.2);
        let (s, t) = v.sound(102.2).unwrap();
        assert!(*s == 2 && (t - 0.35).abs() < 1e-3, "{s} {t}");
        v.step(110.0);
        assert!(!v.talks());
        assert!(v.say(says(3), When::IfQuiet, 110.0));
    }

    /// Cut short: the new line is heard at once, and the face goes over to it.
    #[test]
    fn cut_short_without_a_jump() {
        let mut v = NpcVoice::default();
        v.say(says(1), When::Now, 0.0);
        v.say(says(9), When::Next, 0.1);
        let before = v.face(0.65).unwrap();
        v.say(says(2), When::Now, 0.65);
        assert_eq!(v.sound(0.65), Some((&2, 0.0)));
        let after = v.face(0.65).unwrap();
        assert!((before.face.values[JAW] - after.face.values[JAW]).abs() < 1e-4);
        v.step(3.0);
        assert!(!v.talks(), "what they wanted to say before is forgotten");
        v.say(says(1), When::Now, 5.0);
        v.hush();
        assert!(!v.talks());
    }

    #[test]
    fn arpabet_to_viseme_id_matches_0_to_14_and_preserves_csv_detail() {
        let cases = [
            ("sil", 0), ("sp", 0), ("spn", 0), ("pau", 0), ("br", 0), ("ap", 0), ("???", 0),
            ("P", 1), ("b", 1), ("M", 1),
            ("F", 2), ("v", 2),
            ("TH", 3), ("dh", 3),
            ("T", 4), ("D", 4), ("L", 4), ("DX", 4),
            ("K", 5), ("G", 5), ("HH", 5), ("H", 5),
            ("CH", 6), ("JH", 6), ("SH", 6), ("ZH", 6),
            ("S", 7), ("Z", 7),
            ("N", 8), ("NG", 8),
            ("R", 9), ("ER0", 9), ("W", 9),
            ("AA1", 10), ("AE1", 10), ("AH0", 10), ("AO2", 10), ("AW1", 10), ("AY1", 10),
            ("IY1", 11), ("EY1", 11), ("Y", 11),
            ("IH1", 12), ("EH1", 12),
            ("OW1", 13), ("OY1", 13),
            ("UW1", 14), ("UH1", 14),
        ];
        for (label, expected) in cases {
            assert_eq!(arpabet_to_viseme_id(label), expected, "label={label}");
        }
        // 9-column viseme CSV preserves IY(11), IH(12), NG(8), W(9), AO(10), OW(13), UW(14).
        let csv = "sound,start_s,end_s,viseme_id,jaw,funnel,pucker,smile,press\n\
                   IY1,0.0,0.05,11,0.1,0.0,0.0,0.6,0.0\n\
                   IH1,0.05,0.10,12,0.2,0.0,0.0,0.2,0.0\n\
                   NG,0.10,0.14,8,0.1,0.0,0.0,0.0,0.0\n\
                   W,0.14,0.19,9,0.2,0.5,0.3,0.0,0.0\n\
                   AO1,0.19,0.26,10,0.7,0.1,0.0,0.0,0.0\n\
                   OW1,0.26,0.34,13,0.4,0.7,0.6,0.0,0.0\n\
                   UW1,0.34,0.42,14,0.2,0.6,0.9,0.0,0.0\n";
        let l = SpokenLine::read(csv, Delivery::Said, 42).unwrap();
        assert_eq!(l.viseme_at(0.02), 11);
        assert_eq!(l.viseme_at(0.07), 12);
        assert_eq!(l.viseme_at(0.12), 8);
        assert_eq!(l.viseme_at(0.16), 9);
        assert_eq!(l.viseme_at(0.22), 10);
        assert_eq!(l.viseme_at(0.30), 13);
        assert_eq!(l.viseme_at(0.38), 14);
        assert_eq!(l.viseme_at(0.50), 0);
        assert_eq!(l.viseme_at(f32::NAN), 0);
    }

    #[test]
    fn viseme_window_clipping_20ms_zero_drift() {
        let l = line();
        let mut buf = Vec::new();
        let mut total = 0.0_f32;
        let mut t = 0.0_f32;
        while t < 1.5 {
            let next = (t + 0.02).min(1.5);
            l.clip_spans_for_window(t, next, &mut buf);
            for s in &buf {
                assert!(s.start_s >= t - 1e-6 && s.end_s <= next + 1e-6);
                total += s.end_s - s.start_s;
            }
            t = next;
        }
        assert!((total - 1.5).abs() < 1e-4, "total={total}");
    }

    #[test]
    fn npc_voice_viseme_syncs_and_hushes() {
        let mut v = NpcVoice::default();
        assert!(v.viseme(0.0).is_none());
        assert!(v.delivery().is_none());
        v.say(says(1), When::Now, 10.0);
        assert_eq!(v.delivery(), Some(Delivery::Said));
        assert_eq!(v.viseme(10.1), Some((0, 0.0)));
        let (m_id, m_amp) = v.viseme(10.36).unwrap();
        assert_eq!(m_id, 1); // m
        assert!((m_amp - 0.40).abs() < 1e-2, "m mid-span amp={m_amp}");
        let (aa_id, aa_amp) = v.viseme(10.65).unwrap();
        assert_eq!(aa_id, 10); // aa
        assert!((aa_amp - 1.0).abs() < 1e-4, "aa mid-span amp={aa_amp}");
        // Edge ramp-in is smooth rather than binary 0/1 snap.
        let (_, aa_edge) = v.viseme(10.425).unwrap();
        assert!(aa_edge > 0.0 && aa_edge < 0.5, "aa edge amp={aa_edge}");
        let (p_id, p_amp) = v.viseme(10.95).unwrap();
        assert_eq!(p_id, 1); // p
        assert!((p_amp - 0.40).abs() < 1e-2, "p mid-span amp={p_amp}");
        v.hush();
        assert!(v.viseme(10.95).is_none());
    }

    #[test]
    fn overlapping_spans_and_rms_envelope_and_9col_weights() {
        // Overlapping forced-aligned spans: AA [0.0, 0.8] contains short P [0.2, 0.4].
        let overlap_csv = "sound,start_s,end_s,viseme_id,jaw,funnel,pucker,smile,press\n\
                           AA1,0.0,0.8,10,0.8,0.1,0.0,0.0,0.0\n\
                           P,0.2,0.4,1,0.0,0.0,0.0,0.0,0.9\n";
        let l = SpokenLine::read(overlap_csv, Delivery::Sung, 9).unwrap();
        assert!(l.is_sung());
        assert_eq!(l.delivery(), Delivery::Sung);
        assert_eq!(l.viseme_at(0.1), 10);
        assert_eq!(l.viseme_at(0.3), 1);
        assert_eq!(l.viseme_at(0.5), 10, "must resume outer overlapping span instead of silence");
        assert!((l.viseme_weights_at(0.3).press - 0.9).abs() < 1e-6);
        assert!((l.viseme_weights_at(0.5).jaw - 0.8).abs() < 1e-6);
        // Malformed 9-col weight returns None rather than silently coercing.
        assert!(SpokenLine::read("AA1,0.0,0.5,10,NaN,0,0,0,0\n", Delivery::Said, 1).is_none());

        // Real PCM RMS envelope drives NpcVoice::viseme amplitude continuously.
        let sr = 48_000.0;
        let pcm: Vec<f32> = (0..48_000)
            .map(|i| {
                let t = i as f32 / sr;
                let gain = if t < 0.5 { 0.25 } else { 1.0 };
                gain * (t * 2.0 * std::f32::consts::PI * 220.0).sin()
            })
            .collect();
        let env = compute_rms_envelope(&pcm, sr, 0.01);
        assert_eq!(env.len(), 100);
        let l_env = l.with_rms_envelope(0.01, env);
        let mut v = NpcVoice::default();
        v.say(Utterance { line: Arc::new(l_env), sound: 0u8 }, When::Now, 0.0);
        let (_, quiet_amp, w_quiet) = v.viseme_weights(0.1).unwrap();
        let (_, loud_amp, _) = v.viseme_weights(0.6).unwrap();
        assert!((quiet_amp - 0.25).abs() < 0.03, "quiet_amp={quiet_amp}");
        assert!(loud_amp > 0.95, "loud_amp={loud_amp}");
        assert!((w_quiet.jaw - 0.8).abs() < 1e-6);
    }

    #[test]
    fn bench_16_npc_voice_updates_under_budget() {
        use std::hint::black_box;
        use std::time::Instant;

        let shared = line();
        let mut npcs: Vec<NpcVoice<u8>> = (0..16)
            .map(|i| {
                let mut v = NpcVoice::default();
                v.say(Utterance { line: shared.clone(), sound: i }, When::Now, -(i as f64) * 0.07);
                v
            })
            .collect();
        let mut times_us = Vec::with_capacity(1000);
        for frame in 0..1000usize {
            let clock = frame as f64 * (1.0 / 120.0);
            let t0 = Instant::now();
            for (idx, npc) in npcs.iter_mut().enumerate() {
                npc.step(clock);
                if !npc.talks() {
                    npc.say(Utterance { line: shared.clone(), sound: idx as u8 }, When::Now, clock);
                }
                black_box(npc.sound(clock));
                black_box(npc.viseme(clock));
                black_box(npc.face(clock));
            }
            times_us.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        times_us.sort_by(f64::total_cmp);
        let p50 = times_us[times_us.len() / 2];
        let p99 = times_us[(times_us.len() * 99) / 100];
        println!("16-NPC persona update: min={:.2}us p50={:.2}us p99={:.2}us max={:.2}us",
            times_us[0], p50, p99, times_us[times_us.len() - 1]);
        if cfg!(not(debug_assertions)) {
            assert!(p99 < 4_500.0, "16-NPC persona p99={p99:.2}us exceeded 4500us");
        }
    }
}
