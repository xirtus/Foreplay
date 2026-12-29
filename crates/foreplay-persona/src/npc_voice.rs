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

    #[inline]
    fn scaled(self, gain: f32) -> Self {
        Self {
            jaw: (self.jaw * gain).clamp(0.0, 1.0),
            funnel: (self.funnel * gain).clamp(0.0, 1.0),
            pucker: (self.pucker * gain).clamp(0.0, 1.0),
            smile: (self.smile * gain).clamp(0.0, 1.0),
            press: (self.press * gain).clamp(0.0, 1.0),
        }
    }

    #[inline]
    fn max_component(self) -> f32 {
        self.jaw
            .max(self.funnel)
            .max(self.pucker)
            .max(self.smile)
            .max(self.press)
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
    person: u64,
    faces: Arc<[Felt]>,
    mouth: Arc<[FaceMuscleState]>,
    sounds: Arc<[Sound]>,
    spans: Arc<[VisemeSpan]>,
    weights: Arc<[VisemeWeights]>,
    prefix_max_end: Arc<[f32]>,
    rms: Option<Arc<RmsEnvelope>>,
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
        let faces = perform(&mouth, sounds, FPS, person);
        Self {
            person,
            faces: Arc::from(faces),
            mouth: Arc::from(mouth),
            sounds: Arc::from(sounds),
            spans: Arc::from(spans),
            weights: Arc::from(weights),
            prefix_max_end: Arc::from(prefix_max_end),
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

    /// Re-instantiates this parsed line (including cached viseme spans, weights,
    /// mouth track, and attached RMS envelope) for another `person` seed without
    /// re-parsing CSV text or re-evaluating the speech mouth model.
    #[must_use]
    pub fn with_person(&self, person: u64) -> Self {
        if person == self.person {
            return self.clone();
        }
        let faces = perform(&self.mouth, &self.sounds, FPS, person);
        Self {
            person,
            faces: Arc::from(faces),
            mouth: Arc::clone(&self.mouth),
            sounds: Arc::clone(&self.sounds),
            spans: Arc::clone(&self.spans),
            weights: Arc::clone(&self.weights),
            prefix_max_end: Arc::clone(&self.prefix_max_end),
            rms: self.rms.as_ref().map(Arc::clone),
            delivery: self.delivery,
            seconds: self.seconds,
        }
    }

    /// Attaches a precomputed normalized `[0.0, 1.0]` RMS envelope sampled every `hop_s`.
    #[must_use]
    pub fn with_rms_envelope(mut self, hop_s: f32, values: Vec<f32>) -> Self {
        if hop_s.is_finite() && hop_s > 0.0 && !values.is_empty() {
            let clamped = values.into_iter().map(|v| if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }).collect();
            self.rms = Some(Arc::new(RmsEnvelope { hop_s, values: clamped }));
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
        for s in self.spans.iter() {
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

/// Default fast attack time constant (s) for crisply opening on plosives/vowels.
const STREAM_ATTACK_TAU_S: f32 = 0.028;
/// Default natural release time constant (s) for closing without popping.
const STREAM_RELEASE_TAU_S: f32 = 0.065;
/// Automatic silence decay timeout (s) when no live viseme tick arrives.
const STREAM_IDLE_TIMEOUT_S: f32 = 0.12;
/// Activity floor above which a streaming voice counts as actively talking.
const STREAM_SILENCE_EPS: f32 = 0.01;
/// Sub-epsilon floor snapped to zero to eliminate denormal decay tails.
const STREAM_SNAP_EPS: f32 = 1e-4;

#[inline]
fn asym_step(cur: f32, target: f32, alpha_atk: f32, alpha_rel: f32) -> f32 {
    let alpha = if target > cur { alpha_atk } else { alpha_rel };
    let next = (cur + (target - cur) * alpha).clamp(0.0, 1.0);
    if target == 0.0 && next < STREAM_SNAP_EPS {
        0.0
    } else {
        next
    }
}

/// Zero-allocation real-time streaming lip-sync consumer (`#954`).
///
/// Consumes sample-locked `(epoch, phoneme_id, amp)` ticks compatible with
/// `foreplay_audio::voice_stream::StreamViseme` without coupling `foreplay-persona`
/// to `foreplay-audio`, applying asymmetric coarticulation (`28 ms` attack /
/// `65 ms` release), monotonic wrapping-epoch barge-in reset (dropping stale
/// pre-barge-in ticks), idle silence decay, and subtle brow/cheek prosody lift
/// on loud vowels (`amp > 0.55`).
#[derive(Clone, Debug, Component)]
pub struct StreamingNpcVoice {
    last_epoch: u64,
    has_epoch: bool,
    target_viseme: u8,
    active_viseme: u8,
    target_amp: f32,
    current_amp: f32,
    target_weights: VisemeWeights,
    current_weights: VisemeWeights,
    target_prosody: f32,
    current_prosody: f32,
    last_push_s: f64,
    since_last_viseme_s: f32,
    attack_tau_s: f32,
    release_tau_s: f32,
    idle_timeout_s: f32,
}

impl Default for StreamingNpcVoice {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamingNpcVoice {
    /// Creates a new idle streaming lip-sync consumer with zero heap allocations.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            last_epoch: 0,
            has_epoch: false,
            target_viseme: 0,
            active_viseme: 0,
            target_amp: 0.0,
            current_amp: 0.0,
            target_weights: VisemeWeights {
                jaw: 0.0,
                funnel: 0.0,
                pucker: 0.0,
                smile: 0.0,
                press: 0.0,
            },
            current_weights: VisemeWeights {
                jaw: 0.0,
                funnel: 0.0,
                pucker: 0.0,
                smile: 0.0,
                press: 0.0,
            },
            target_prosody: 0.0,
            current_prosody: 0.0,
            last_push_s: 0.0,
            since_last_viseme_s: STREAM_IDLE_TIMEOUT_S,
            attack_tau_s: STREAM_ATTACK_TAU_S,
            release_tau_s: STREAM_RELEASE_TAU_S,
            idle_timeout_s: STREAM_IDLE_TIMEOUT_S,
        }
    }

    /// Returns `true` when `epoch` lags behind `self.last_epoch` in wrapping
    /// `u64` order (matching `foreplay_audio::voice_stream`'s `fetch_add(1)`
    /// epoch counter), indicating a stale pre-barge-in tick or cancellation.
    #[inline]
    const fn is_stale_epoch(&self, epoch: u64) -> bool {
        self.has_epoch
            && epoch != self.last_epoch
            && epoch.wrapping_sub(self.last_epoch) > (u64::MAX / 2)
    }

    /// Immediately cancels any active utterance and clears stale viseme state
    /// for `new_epoch` so lips never exhibit ghost movement after interruption.
    ///
    /// Ignores stale `new_epoch` values behind `self.last_epoch` in wrapping
    /// `u64` order so late cancellations cannot rewind the active epoch.
    pub fn barge_in(&mut self, new_epoch: u64) {
        if self.is_stale_epoch(new_epoch) {
            return;
        }
        self.last_epoch = new_epoch;
        self.has_epoch = true;
        self.target_viseme = 0;
        self.active_viseme = 0;
        self.target_amp = 0.0;
        self.current_amp = 0.0;
        self.target_weights = VisemeWeights::default();
        self.current_weights = VisemeWeights::default();
        self.target_prosody = 0.0;
        self.current_prosody = 0.0;
        self.since_last_viseme_s = self.idle_timeout_s;
    }

    /// Feeds one live viseme tick `(epoch, phoneme_id, amp)` at `now_s`.
    ///
    /// Ignores non-finite `amp`/`now_s` cleanly, ignores stale pre-barge-in
    /// epochs in wrapping `u64` order without touching state, clamps
    /// `phoneme_id <= 14` and `amp` to `[0.0, 1.0]`, and triggers an instant
    /// [`Self::barge_in`] reset whenever a genuinely newer epoch arrives.
    /// Zero heap allocations.
    pub fn push_viseme(&mut self, epoch: u64, phoneme_id: u8, amp: f32, now_s: f64) {
        if !amp.is_finite() || !now_s.is_finite() || self.is_stale_epoch(epoch) {
            return;
        }
        if self.has_epoch && epoch != self.last_epoch {
            self.barge_in(epoch);
        } else {
            self.last_epoch = epoch;
            self.has_epoch = true;
        }
        let id = phoneme_id.min(14);
        let clean_amp = if id == 0 { 0.0 } else { amp.clamp(0.0, 1.0) };
        self.target_viseme = id;
        self.target_amp = clean_amp;
        self.target_weights = VisemeWeights::for_viseme_id(id).scaled(clean_amp);
        self.target_prosody = if (10..=14).contains(&id) && clean_amp > 0.55 {
            ((clean_amp - 0.55) / 0.45).clamp(0.0, 1.0)
        } else {
            0.0
        };
        if id > 0 && clean_amp > STREAM_SILENCE_EPS {
            self.active_viseme = id;
        }
        self.last_push_s = now_s;
        self.since_last_viseme_s = 0.0;
    }

    /// Advances the asymmetric coarticulation smoother by `dt_s` seconds and
    /// returns the resulting `FACE_MUSCLE_CHANNELS` facial muscle state.
    /// Zero heap allocations.
    #[must_use]
    pub fn step(&mut self, dt_s: f32) -> FaceMuscleState {
        let mut face = FaceMuscleState::neutral();
        if dt_s.is_finite() && dt_s > 0.0 {
            let dt = dt_s.min(1.0);
            let alpha_atk = 1.0 - (-dt / self.attack_tau_s).exp();
            let alpha_rel = 1.0 - (-dt / self.release_tau_s).exp();
            self.step_precomputed(dt, alpha_atk, alpha_rel);
        }
        self.write_face_muscle_state(&mut face);
        face
    }

    /// Advances up to `voices.len().min(out.len())` streaming lip-sync voices in
    /// one cache-friendly zero-allocation pass, writing each resulting
    /// [`FaceMuscleState`] into `out` and returning the active talking count.
    pub fn step_batch(
        voices: &mut [StreamingNpcVoice],
        dt_s: f32,
        out: &mut [FaceMuscleState],
    ) -> usize {
        let n = voices.len().min(out.len());
        if n == 0 {
            return 0;
        }
        let valid_dt = dt_s.is_finite() && dt_s > 0.0;
        let dt = if valid_dt { dt_s.min(1.0) } else { 0.0 };
        let (def_atk, def_rel) = if valid_dt {
            (
                1.0 - (-dt / STREAM_ATTACK_TAU_S).exp(),
                1.0 - (-dt / STREAM_RELEASE_TAU_S).exp(),
            )
        } else {
            (0.0, 0.0)
        };
        let mut active = 0usize;
        for (voice, dst) in voices[..n].iter_mut().zip(out[..n].iter_mut()) {
            if valid_dt {
                let (alpha_atk, alpha_rel) = if voice.attack_tau_s == STREAM_ATTACK_TAU_S
                    && voice.release_tau_s == STREAM_RELEASE_TAU_S
                {
                    (def_atk, def_rel)
                } else {
                    (
                        1.0 - (-dt / voice.attack_tau_s).exp(),
                        1.0 - (-dt / voice.release_tau_s).exp(),
                    )
                };
                voice.step_precomputed(dt, alpha_atk, alpha_rel);
            }
            *dst = FaceMuscleState::neutral();
            voice.write_face_muscle_state(dst);
            if voice.is_talking() {
                active += 1;
            }
        }
        active
    }

    #[inline]
    fn step_precomputed(&mut self, dt: f32, alpha_atk: f32, alpha_rel: f32) {
        self.since_last_viseme_s = (self.since_last_viseme_s + dt).min(10.0);
        if self.since_last_viseme_s >= self.idle_timeout_s {
            self.target_viseme = 0;
            self.target_amp = 0.0;
            self.target_weights = VisemeWeights::default();
            self.target_prosody = 0.0;
        }
        if self.target_amp == 0.0
            && self.current_amp == 0.0
            && self.target_prosody == 0.0
            && self.current_prosody == 0.0
            && self.target_weights == VisemeWeights::default()
            && self.current_weights == VisemeWeights::default()
        {
            self.active_viseme = 0;
            return;
        }
        self.current_weights = VisemeWeights {
            jaw: asym_step(self.current_weights.jaw, self.target_weights.jaw, alpha_atk, alpha_rel),
            funnel: asym_step(self.current_weights.funnel, self.target_weights.funnel, alpha_atk, alpha_rel),
            pucker: asym_step(self.current_weights.pucker, self.target_weights.pucker, alpha_atk, alpha_rel),
            smile: asym_step(self.current_weights.smile, self.target_weights.smile, alpha_atk, alpha_rel),
            press: asym_step(self.current_weights.press, self.target_weights.press, alpha_atk, alpha_rel),
        };
        self.current_amp = asym_step(self.current_amp, self.target_amp, alpha_atk, alpha_rel);
        self.current_prosody = asym_step(
            self.current_prosody,
            self.target_prosody,
            (alpha_atk * 0.7).clamp(0.0, 1.0),
            (alpha_rel * 0.7).clamp(0.0, 1.0),
        );
        if self.target_viseme != 0 && self.target_amp > STREAM_SILENCE_EPS {
            self.active_viseme = self.target_viseme;
        } else if !self.is_talking() {
            self.active_viseme = 0;
        }
    }

    #[inline]
    fn write_face_muscle_state(&self, face: &mut FaceMuscleState) {
        let w = self.current_weights;
        let p = self.current_prosody;
        if p == 0.0 && w.jaw == 0.0 && w.funnel == 0.0 && w.pucker == 0.0 && w.smile == 0.0 && w.press == 0.0 {
            return;
        }
        let v = &mut face.values;
        let inner_brow = (p * 0.22).clamp(0.0, 1.0);
        let outer_brow = (p * 0.14).clamp(0.0, 1.0);
        v[0] = inner_brow; // frontalis_inner_l
        v[1] = inner_brow; // frontalis_inner_r
        v[2] = outer_brow; // frontalis_outer_l
        v[3] = outer_brow; // frontalis_outer_r
        v[16] = w.smile; // zygomaticus_major_l
        v[17] = w.smile; // zygomaticus_major_r
        let risorius = (w.smile * 0.45).clamp(0.0, 1.0);
        v[24] = risorius; // risorius_l
        v[25] = risorius; // risorius_r
        v[26] = w.pucker; // orbicularis_oris_l
        v[27] = w.pucker; // orbicularis_oris_r
        let cheek = (w.smile * 0.25 + p * 0.18).clamp(0.0, 1.0);
        v[28] = cheek; // cheek_raiser_l
        v[29] = cheek; // cheek_raiser_r
        v[34] = w.funnel; // funnel_l
        v[35] = w.funnel; // funnel_r
        v[40] = w.press; // lip_press_l
        v[41] = w.press; // lip_press_r
        let seal = (w.press * 0.85).clamp(0.0, 1.0);
        v[44] = seal; // lips_together_l
        v[45] = seal; // lips_together_r
        v[57] = w.jaw; // jaw_open
    }

    /// `true` while an active viseme or audible release tail is driving the face.
    #[must_use]
    pub fn is_talking(&self) -> bool {
        self.target_amp > STREAM_SILENCE_EPS
            || self.current_amp > STREAM_SILENCE_EPS
            || self.current_weights.max_component() > STREAM_SILENCE_EPS
    }

    /// Currently active `0..=14` viseme ID (`0` when quiet).
    #[must_use]
    pub fn current_viseme(&self) -> u8 {
        if self.is_talking() {
            self.active_viseme
        } else {
            0
        }
    }

    /// Current smoothed viseme articulation weights.
    #[must_use]
    pub const fn current_weights(&self) -> VisemeWeights {
        self.current_weights
    }

    /// Most recent utterance epoch observed by this consumer.
    #[must_use]
    pub const fn last_epoch(&self) -> u64 {
        self.last_epoch
    }

    /// Timestamp (s) of the most recent valid viseme tick received.
    #[must_use]
    pub const fn last_push_s(&self) -> f64 {
        self.last_push_s
    }
}

#[inline]
fn sanitize_unit(v: f32) -> f32 {
    if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }
}

/// Decoupled crowd mood accumulator whose finalized shares feed directly into
/// `foreplay_audio::CrowdMoodHistogram` without coupling `foreplay-persona` to
/// `foreplay-audio`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CrowdMoodSample {
    pub total_people: u32,
    pub happy: f32,
    pub angry: f32,
    pub panic: f32,
    pub mourn: f32,
}

impl CrowdMoodSample {
    /// Accumulates one person's emotion channels into this sample.
    ///
    /// Non-finite inputs are treated as `0.0` and finite inputs are clamped to
    /// `[0.0, 1.0]`. `panic` records the peak of `afraid`, acute `pain`, and
    /// `surprised * 0.5` so each person contributes at most `1.0` per channel.
    pub fn accumulate(
        &mut self,
        happy: f32,
        sad: f32,
        angry: f32,
        afraid: f32,
        surprised: f32,
        pain: f32,
    ) {
        self.total_people = self.total_people.saturating_add(1);
        self.happy += sanitize_unit(happy);
        self.angry += sanitize_unit(angry);
        let p = sanitize_unit(afraid)
            .max(sanitize_unit(pain))
            .max(sanitize_unit(surprised) * 0.5);
        self.panic += p;
        self.mourn += sanitize_unit(sad);
    }

    /// Normalizes accumulated mood totals into `[0.0, 1.0]` crowd shares.
    ///
    /// Returns [`Self::default`] when `total_people == 0`.
    #[must_use]
    pub fn finalize(self) -> Self {
        if self.total_people == 0 {
            return Self::default();
        }
        let inv = 1.0 / self.total_people as f32;
        Self {
            total_people: self.total_people,
            happy: sanitize_unit(self.happy * inv),
            angry: sanitize_unit(self.angry * inv),
            panic: sanitize_unit(self.panic * inv),
            mourn: sanitize_unit(self.mourn * inv),
        }
    }
}

/// Grounded living-town speech cue categories for zero-LLM real-time dialogue.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VoiceCue {
    Greet,
    Hurt,
    Help,
    Warn,
    Gossip,
    Mourn,
    Sing,
}

impl VoiceCue {
    /// Maps finite-sanitized emotion channels in `[0.0, 1.0]` to the
    /// highest-priority living-town [`VoiceCue`].
    ///
    /// Precedence: `pain > 0.45 -> Hurt`, `afraid > 0.55 -> Help`,
    /// `angry > 0.5 -> Warn`, `sad > 0.5 -> Mourn`, `surprised > 0.5 -> Warn`,
    /// `happy > 0.6 -> Greet`, default `Gossip`.
    #[must_use]
    pub fn from_mood(
        happy: f32,
        sad: f32,
        angry: f32,
        afraid: f32,
        surprised: f32,
        pain: f32,
    ) -> Self {
        if sanitize_unit(pain) > 0.45 {
            Self::Hurt
        } else if sanitize_unit(afraid) > 0.55 {
            Self::Help
        } else if sanitize_unit(angry) > 0.5 {
            Self::Warn
        } else if sanitize_unit(sad) > 0.5 {
            Self::Mourn
        } else if sanitize_unit(surprised) > 0.5 {
            Self::Warn
        } else if sanitize_unit(happy) > 0.6 {
            Self::Greet
        } else {
            Self::Gossip
        }
    }

    /// Vocal effort tier matching `foreplay_audio::VoiceEffort` without
    /// coupling crates (`0=Whisper, 1=Conversational, 2=Shouting, 3=Sung`).
    #[must_use]
    pub const fn effort_hint(self) -> u8 {
        match self {
            Self::Mourn => 0,
            Self::Greet | Self::Gossip => 1,
            Self::Hurt | Self::Help | Self::Warn => 2,
            Self::Sing => 3,
        }
    }

    /// Returns `true` when this cue denotes sung delivery ([`Self::Sing`]).
    #[must_use]
    pub const fn is_sung(self) -> bool {
        matches!(self, Self::Sing)
    }
}

#[inline]
fn fold_latin(c: char) -> char {
    match c {
        'A'..='Z' => c.to_ascii_lowercase(),
        'á' | 'à' | 'â' | 'ä' | 'ã' | 'å' | 'Á' | 'À' | 'Â' | 'Ä' | 'Ã' | 'Å' => 'a',
        'é' | 'è' | 'ê' | 'ë' | 'É' | 'È' | 'Ê' | 'Ë' => 'e',
        'í' | 'ì' | 'î' | 'ï' | 'Í' | 'Ì' | 'Î' | 'Ï' => 'i',
        'ó' | 'ò' | 'ô' | 'ö' | 'õ' | 'Ó' | 'Ò' | 'Ô' | 'Ö' | 'Õ' => 'o',
        'ú' | 'ù' | 'û' | 'ü' | 'Ú' | 'Ù' | 'Û' | 'Ü' => 'u',
        'ñ' | 'Ñ' => 'n',
        'ç' | 'Ç' => 's',
        'ý' | 'ÿ' | 'Ý' | 'Ÿ' => 'y',
        other => other,
    }
}

/// Fast, zero-dependency English grapheme-digraph to canonical `0..=14`
/// [`VisemeSpan`] timeline realizer.
///
/// Recognizes English digraphs (`th`, `sh`, `ch`, `ph`, `oo`, `ee`, `ou`, `ow`,
/// `ai`, `ea`, plus `ng`/`ck`/`wh`/`aw`/`ay`), single letters, and punctuation
/// pauses. Deterministic, finite, strictly monotonic (`start_s < end_s`), and
/// clamps `words_per_sec` to `[1.0, 6.0]`.
#[must_use]
pub fn text_to_viseme_timeline(text: &str, words_per_sec: f32) -> Vec<VisemeSpan> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let wps = if words_per_sec.is_finite() {
        f64::from(words_per_sec.clamp(1.0, 6.0))
    } else {
        3.0_f64
    };
    let base_s = (1.0 / (wps * 4.5)).max(0.02);
    let mut spans: Vec<VisemeSpan> = Vec::with_capacity(trimmed.len().min(256));
    let mut cursor = 0.0_f64;
    let mut last_span_start = 0.0_f64;
    let mut chars = trimmed.chars().map(fold_latin).peekable();

    let push_span = |spans: &mut Vec<VisemeSpan>,
                     cursor: &mut f64,
                     last_span_start: &mut f64,
                     dur: f64,
                     phoneme_id: u8|
     -> bool {
        let next_cursor = *cursor + dur;
        let start_s = *cursor as f32;
        let end_s = next_cursor as f32;
        if !start_s.is_finite() || !end_s.is_finite() || end_s <= start_s {
            return false;
        }
        spans.push(VisemeSpan { start_s, end_s, phoneme_id });
        *last_span_start = *cursor;
        *cursor = next_cursor;
        true
    };

    while let Some(c) = chars.next() {
        let next = chars.peek().copied();
        let digraph_id = match (c, next) {
            ('t', Some('h')) => Some(3),
            ('s', Some('h')) | ('c', Some('h')) => Some(6),
            ('p', Some('h')) => Some(2),
            ('o', Some('o')) | ('o', Some('u')) => Some(14),
            ('e', Some('e')) | ('a', Some('i')) | ('e', Some('a')) | ('a', Some('y')) => Some(11),
            ('o', Some('w')) => Some(13),
            ('a', Some('w')) => Some(10),
            ('n', Some('g')) => Some(8),
            ('c', Some('k')) => Some(5),
            ('w', Some('h')) => Some(9),
            _ => None,
        };
        if let Some(id) = digraph_id {
            chars.next();
            let dur = if (10..=14).contains(&id) { base_s * 1.25 } else { base_s * 0.90 };
            if !push_span(&mut spans, &mut cursor, &mut last_span_start, dur, id) {
                break;
            }
            continue;
        }

        if c.is_ascii_lowercase() {
            // Collapse doubled identical consonants (e.g. "ll", "tt", "ss").
            let is_vowel = matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'y');
            if !is_vowel && next == Some(c) {
                chars.next();
            }
            let id = match c {
                'a' => 10,
                'b' | 'm' | 'p' => 1,
                'c' => if matches!(chars.peek(), Some('e' | 'i' | 'y')) { 7 } else { 5 },
                'd' | 'l' | 't' => 4,
                'e' | 'i' => 12,
                'f' | 'v' => 2,
                'g' | 'h' | 'k' | 'q' | 'x' => 5,
                'j' => 6,
                'n' => 8,
                'o' => 13,
                'r' | 'w' => 9,
                's' | 'z' => 7,
                'u' => 14,
                'y' => 11,
                _ => 0,
            };
            let dur = if (10..=14).contains(&id) { base_s * 1.15 } else { base_s * 0.80 };
            if !push_span(&mut spans, &mut cursor, &mut last_span_start, dur, id) {
                break;
            }
            continue;
        }

        let pause_mult = match c {
            '.' | '!' | '?' => 3.0_f64,
            ',' | ';' | ':' | '—' => 1.8_f64,
            '-' => 0.45_f64,
            ch if ch.is_whitespace() => 0.45_f64,
            _ => 0.0_f64,
        };
        if pause_mult > 0.0 && !spans.is_empty() {
            let dur = base_s * pause_mult;
            if let Some(last) = spans.last_mut()
                && last.phoneme_id == 0
            {
                let cur_dur = cursor - last_span_start;
                let merged_cursor = last_span_start + cur_dur.max(dur);
                let merged_end = merged_cursor as f32;
                if !merged_end.is_finite() || merged_end <= last.start_s {
                    break;
                }
                last.end_s = merged_end;
                cursor = merged_cursor;
            } else if !push_span(&mut spans, &mut cursor, &mut last_span_start, dur, 0) {
                break;
            }
        }
    }

    spans
}

/// Returns a grounded living-town line and its matching `0..=14` [`VisemeSpan`]
/// timeline for `cue` and deterministic `seed`, ready to stream directly into
/// a live contour synthesizer or out-of-process TTS sidecar.
#[must_use]
pub fn cue_phrase_and_timeline(cue: VoiceCue, seed: u64) -> (&'static str, Vec<VisemeSpan>) {
    const GREET: [&str; 4] = [
        "Good morning, neighbor.",
        "Fair winds to you today.",
        "Well met at the market.",
        "Glad to see you back in town.",
    ];
    const HURT: [&str; 4] = [
        "Ah, that stung!",
        "Watch it, my ribs!",
        "Ugh, I took a bad hit.",
        "Ow, steady now, I'm bleeding.",
    ];
    const HELP: [&str; 4] = [
        "Please, lend a hand here!",
        "Someone help, right now!",
        "Over here, I need a healer!",
        "Hold on, pull me up!",
    ];
    const WARN: [&str; 4] = [
        "Look out, step back!",
        "Trouble down by the docks!",
        "Careful, the bridge is slick.",
        "Keep your guard up, stay sharp!",
    ];
    const GOSSIP: [&str; 4] = [
        "Did you hear what the baker said?",
        "Word is the ship arrived before dawn.",
        "Keep it quiet, the mayor is furious.",
        "They say the old mill ran all night.",
    ];
    const MOURN: [&str; 4] = [
        "May they rest in quiet peace.",
        "The hearth feels cold without them.",
        "We will remember their kindness.",
        "Gone too soon, fare thee well.",
    ];
    const SING: [&str; 4] = [
        "Row the boat home through the silver tide.",
        "Ooh, la la, the evening bells ring low.",
        "Sail away, sail away, over the deep blue sea.",
        "Moonlight shines upon the harbor stone.",
    ];

    let (pool, wps): (&[&'static str; 4], f32) = match cue {
        VoiceCue::Greet => (&GREET, 3.0),
        VoiceCue::Hurt => (&HURT, 3.5),
        VoiceCue::Help => (&HELP, 3.4),
        VoiceCue::Warn => (&WARN, 3.6),
        VoiceCue::Gossip => (&GOSSIP, 3.1),
        VoiceCue::Mourn => (&MOURN, 2.1),
        VoiceCue::Sing => (&SING, 2.0),
    };
    let idx = (seed as usize) % pool.len();
    let phrase = pool[idx];
    (phrase, text_to_viseme_timeline(phrase, wps))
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

    #[test]
    fn streaming_npc_voice_coarticulation_barge_in_sanitize_and_idle() {
        let mut v = StreamingNpcVoice::new();
        assert!(!v.is_talking());
        assert_eq!(v.current_viseme(), 0);
        assert_eq!(v.current_weights(), VisemeWeights::default());

        // Loud open vowel AA (10): fast attack (~28ms) + brow/cheek prosody lift (amp > 0.55).
        v.push_viseme(1, 10, 0.90, 0.0);
        assert!(v.is_talking());
        assert_eq!(v.current_viseme(), 10);
        let after_atk = v.step(0.030);
        let jaw_after_atk = after_atk.values[JAW];
        let target_jaw = VisemeWeights::for_viseme_id(10).jaw * 0.90;
        assert!(jaw_after_atk > target_jaw * 0.55, "attack too slow: jaw={jaw_after_atk}");
        assert!(after_atk.values[0] > 0.02 && after_atk.values[28] > 0.01, "loud vowel should lift brow/cheek");
        assert!(after_atk.values.iter().all(|x| x.is_finite()));

        // NaN / Inf inputs are ignored cleanly without corrupting state; out-of-range clamps cleanly.
        v.push_viseme(1, 10, f32::NAN, 0.03);
        v.push_viseme(1, 10, 0.8, f64::NAN);
        v.push_viseme(1, 10, f32::INFINITY, 0.04);
        assert!(v.step(f32::NAN).values.iter().all(|x| x.is_finite()));
        assert!(v.step(-0.1).values.iter().all(|x| x.is_finite()));
        assert!((v.current_weights().jaw - jaw_after_atk).abs() < 1e-6);

        // Out-of-range phoneme_id clamps to 14 (OU) and amp clamps to [0.0, 1.0].
        v.push_viseme(1, 99, 3.5, 0.05);
        assert_eq!(v.current_viseme(), 14);
        let _ = v.step(0.08);
        assert!(v.current_weights().pucker > 0.5);

        // Measure release asymmetry: decay from peak toward silence is slower (~65ms) than attack (~28ms).
        let mut atk_probe = StreamingNpcVoice::new();
        atk_probe.push_viseme(1, 10, 1.0, 0.0);
        let atk_frac = atk_probe.step(0.030).values[JAW] / VisemeWeights::for_viseme_id(10).jaw;

        let mut rel_probe = StreamingNpcVoice::new();
        rel_probe.push_viseme(1, 10, 1.0, 0.0);
        for _ in 0..8 {
            rel_probe.push_viseme(1, 10, 1.0, 0.0);
            let _ = rel_probe.step(0.030);
        }
        let peak_jaw = rel_probe.current_weights().jaw;
        rel_probe.push_viseme(1, 0, 0.0, 0.25);
        let decayed_jaw = rel_probe.step(0.030).values[JAW];
        let rel_frac = (peak_jaw - decayed_jaw) / peak_jaw;
        assert!(atk_frac > rel_frac + 0.15, "expected fast attack ({atk_frac:.3}) > slower release ({rel_frac:.3})");

        // Explicit barge_in resets stale viseme state immediately with zero ghost movement.
        v.barge_in(2);
        assert!(!v.is_talking());
        assert_eq!(v.current_viseme(), 0);
        assert_eq!(v.current_weights(), VisemeWeights::default());
        assert_eq!(v.last_epoch(), 2);
        assert_eq!(v.step(0.016), FaceMuscleState::neutral());

        // Implicit epoch mismatch inside push_viseme clears prior AA jaw immediately before new PP press.
        v.push_viseme(2, 10, 1.0, 0.30);
        for _ in 0..5 {
            v.push_viseme(2, 10, 1.0, 0.30);
            let _ = v.step(0.020);
        }
        assert!(v.current_weights().jaw > 0.55);
        v.push_viseme(3, 1, 0.8, 0.40);
        let after_epoch_switch = v.step(0.016);
        assert_eq!(after_epoch_switch.values[JAW], 0.0, "stale AA jaw must not ghost across epoch change");
        assert!(after_epoch_switch.values[40] > 0.15, "new PP lip_press must engage immediately");

        // Automatic idle timeout decay (0.12s without new viseme) settles to full silence.
        for _ in 0..50 {
            let f = v.step(0.020);
            assert!(f.values.iter().all(|x| x.is_finite()));
        }
        assert!(!v.is_talking(), "voice must decay to silence after idle_timeout_s");
        assert_eq!(v.current_viseme(), 0);
        assert_eq!(v.step(0.020), FaceMuscleState::neutral());
    }

    #[test]
    fn streaming_npc_voice_ignores_stale_pre_barge_in_epochs() {
        let mut v = StreamingNpcVoice::new();
        v.push_viseme(1, 10, 0.9, 0.0);
        let opened = v.step(0.030);
        assert!(v.is_talking());
        assert!(opened.values[JAW] > 0.3);

        // Barge in to epoch 2, then deliver a late in-flight viseme from epoch 1.
        v.barge_in(2);
        assert_eq!(v.last_epoch(), 2);
        assert!(!v.is_talking());

        v.push_viseme(1, 10, 0.9, 0.05);
        assert_eq!(v.last_epoch(), 2, "stale epoch 1 must not rewind last_epoch");
        assert!(!v.is_talking(), "stale epoch 1 must not re-activate talking");
        assert_eq!(v.current_viseme(), 0);
        assert_eq!(v.current_weights(), VisemeWeights::default());
        assert_eq!(v.last_push_s(), 0.0, "stale epoch 1 must not touch last_push_s");
        assert_eq!(v.step(0.016).values[JAW], 0.0, "stale epoch 1 must produce zero ghost jaw opening");

        // Active viseme on epoch 2 succeeds; stale barge_in(1) must be ignored.
        v.push_viseme(2, 11, 0.8, 0.10);
        assert_eq!(v.last_epoch(), 2);
        assert!(v.is_talking());
        assert_eq!(v.current_viseme(), 11);
        let smiling = v.step(0.030);
        assert!(smiling.values[16] > 0.2, "epoch 2 EE viseme must drive smile");

        v.barge_in(1);
        assert_eq!(v.last_epoch(), 2, "stale barge_in(1) must not rewind epoch");
        assert!(v.is_talking(), "stale barge_in(1) must not cancel epoch 2");
        assert_eq!(v.current_viseme(), 11);

        // Wrap-around across u64::MAX -> 0 -> 1 matches voice_stream's fetch_add(1).
        let mut wrap = StreamingNpcVoice::new();
        wrap.push_viseme(u64::MAX, 10, 0.9, 1.0);
        assert_eq!(wrap.last_epoch(), u64::MAX);
        assert!(wrap.is_talking());
        assert_eq!(wrap.current_viseme(), 10);

        // Stale u64::MAX - 1 is ignored.
        wrap.push_viseme(u64::MAX - 1, 1, 0.8, 1.02);
        assert_eq!(wrap.last_epoch(), u64::MAX);
        assert_eq!(wrap.current_viseme(), 10);

        // Wrapping barge-in u64::MAX -> 0 succeeds; late u64::MAX is ignored.
        wrap.barge_in(0);
        assert_eq!(wrap.last_epoch(), 0);
        assert!(!wrap.is_talking());
        wrap.push_viseme(u64::MAX, 10, 0.9, 1.05);
        assert_eq!(wrap.last_epoch(), 0, "late u64::MAX must not rewind wrapped epoch 0");
        assert!(!wrap.is_talking());
        assert_eq!(wrap.step(0.016).values[JAW], 0.0);

        // Live viseme on wrapped epoch 0 succeeds, then advances cleanly 0 -> 1.
        wrap.push_viseme(0, 11, 0.8, 1.10);
        assert_eq!(wrap.last_epoch(), 0);
        assert!(wrap.is_talking());
        assert_eq!(wrap.current_viseme(), 11);

        wrap.push_viseme(1, 13, 0.85, 1.15);
        assert_eq!(wrap.last_epoch(), 1);
        assert!(wrap.is_talking());
        assert_eq!(wrap.current_viseme(), 13);

        // Stale 0 and u64::MAX after advancing to 1 are both ignored.
        wrap.push_viseme(0, 10, 0.9, 1.20);
        wrap.push_viseme(u64::MAX, 10, 0.9, 1.21);
        wrap.barge_in(0);
        assert_eq!(wrap.last_epoch(), 1);
        assert!(wrap.is_talking());
        assert_eq!(wrap.current_viseme(), 13);
    }

    #[test]
    fn text_to_viseme_timeline_long_string_strict_monotonic_and_valid_ids() {
        let long_text = "The quick brown fox jumps over the lazy dog, shouting loudly! ".repeat(500);
        assert!(long_text.len() > 30_000);
        let spans = text_to_viseme_timeline(&long_text, 6.0);
        assert!(spans.len() > 10_000, "expected >10k spans, got {}", spans.len());
        let mut prev_end = 0.0_f32;
        for (i, s) in spans.iter().enumerate() {
            assert!(s.start_s.is_finite() && s.end_s.is_finite(), "span {i} non-finite: {s:?}");
            assert!(s.end_s > s.start_s, "span {i} not strictly positive: {s:?}");
            assert!(s.start_s >= prev_end, "span {i} regressed: start={} prev_end={prev_end}", s.start_s);
            assert!(s.phoneme_id <= 14, "span {i} invalid viseme_id={}", s.phoneme_id);
            prev_end = s.end_s;
        }
        assert!(prev_end > 500.0, "expected long timeline >500s, got {prev_end}");
    }

    #[test]
    fn text_to_viseme_timeline_digraphs_pauses_and_edge_cases() {
        assert!(text_to_viseme_timeline("", 3.0).is_empty());
        assert!(text_to_viseme_timeline("   ...  ", 3.0).is_empty());

        let cases = [
            ("th", 3u8),
            ("sh", 6),
            ("ch", 6),
            ("ph", 2),
            ("oo", 14),
            ("ee", 11),
            ("ou", 14),
            ("ow", 13),
            ("ai", 11),
            ("ea", 11),
        ];
        for (digraph, expected) in cases {
            let spans = text_to_viseme_timeline(digraph, 3.0);
            assert_eq!(spans.len(), 1, "digraph={digraph} spans={spans:?}");
            assert_eq!(spans[0].phoneme_id, expected, "digraph={digraph}");
            assert!(spans[0].start_s < spans[0].end_s);
        }

        // Punctuation pauses, non-ASCII folding, emoji resilience, and strict monotonic bounds.
        let spans = text_to_viseme_timeline("Hello, café! 🌊", f32::NAN);
        assert!(!spans.is_empty());
        let mut prev_end = 0.0_f32;
        let mut comma_pause = 0.0_f32;
        let mut end_pause = 0.0_f32;
        for (i, s) in spans.iter().enumerate() {
            assert!(s.start_s.is_finite() && s.end_s.is_finite());
            assert!(s.start_s < s.end_s, "span {i} non-positive: {s:?}");
            assert!(s.start_s >= prev_end - 1e-6, "span {i} non-monotonic");
            assert!(s.phoneme_id <= 14);
            if s.phoneme_id == 0 {
                if i + 1 == spans.len() {
                    end_pause = s.end_s - s.start_s;
                } else {
                    comma_pause = comma_pause.max(s.end_s - s.start_s);
                }
            }
            prev_end = s.end_s;
        }
        assert!(comma_pause > 0.0 && end_pause > comma_pause, "comma={comma_pause} end={end_pause}");

        // words_per_sec clamps safely to [1.0, 6.0].
        let slow = text_to_viseme_timeline("Good morning", 0.01);
        let clamped_slow = text_to_viseme_timeline("Good morning", 1.0);
        let fast = text_to_viseme_timeline("Good morning", 99.0);
        let clamped_fast = text_to_viseme_timeline("Good morning", 6.0);
        assert_eq!(slow, clamped_slow);
        assert_eq!(fast, clamped_fast);
        assert!(clamped_slow.last().unwrap().end_s > clamped_fast.last().unwrap().end_s * 5.0);
    }

    #[test]
    fn cue_phrase_and_timeline_covers_all_seven_cues() {
        let cues = [
            VoiceCue::Greet,
            VoiceCue::Hurt,
            VoiceCue::Help,
            VoiceCue::Warn,
            VoiceCue::Gossip,
            VoiceCue::Mourn,
            VoiceCue::Sing,
        ];
        for cue in cues {
            for seed in 0..4u64 {
                let (phrase, spans) = cue_phrase_and_timeline(cue, seed);
                assert!(!phrase.is_empty(), "{cue:?} seed={seed}");
                assert!(!spans.is_empty(), "{cue:?} seed={seed} phrase={phrase}");
                let mut prev = 0.0_f32;
                for s in &spans {
                    assert!(s.start_s.is_finite() && s.end_s.is_finite());
                    assert!(s.start_s < s.end_s && s.start_s >= prev - 1e-6);
                    assert!(s.phoneme_id <= 14);
                    prev = s.end_s;
                }
            }
        }
    }

    #[test]
    fn spoken_line_with_person_matches_fresh_parse_without_reparse() {
        let csv = "sound,start_s,end_s,viseme_id,jaw,funnel,pucker,smile,press\n\
                   sil,0.0,0.2,0,0.0,0.0,0.0,0.0,0.0\n\
                   M,0.2,0.35,1,0.0,0.0,0.0,0.0,0.85\n\
                   AA1,0.35,0.85,10,0.75,0.1,0.0,0.0,0.0\n\
                   OW1,0.85,1.25,13,0.4,0.7,0.6,0.0,0.0\n";
        let env: Vec<f32> = (0..125).map(|i| (i as f32 / 124.0).clamp(0.0, 1.0)).collect();
        let template = SpokenLine::read(csv, Delivery::Said, 7)
            .unwrap()
            .with_rms_envelope(0.01, env.clone());
        let cloned_same = template.with_person(7);
        let instantiated = template.with_person(42);
        let fresh = SpokenLine::read(csv, Delivery::Said, 42)
            .unwrap()
            .with_rms_envelope(0.01, env);

        assert_eq!(instantiated.delivery(), fresh.delivery());
        assert_eq!(instantiated.seconds(), fresh.seconds());
        assert_eq!(instantiated.viseme_spans(), fresh.viseme_spans());
        assert_eq!(cloned_same.at(0.5).face.values, template.at(0.5).face.values);

        let mut gaze_diff = 0.0_f32;
        for step in 0..140 {
            let t = step as f32 * 0.01;
            assert_eq!(instantiated.viseme_at(t), fresh.viseme_at(t));
            assert_eq!(instantiated.viseme_weights_at(t), fresh.viseme_weights_at(t));
            assert!((instantiated.amplitude_at(t) - fresh.amplitude_at(t)).abs() < 1e-6);
            let a = instantiated.at(t);
            let b = fresh.at(t);
            assert_eq!(a.face.values, b.face.values, "face mismatch at t={t}");
            assert_eq!(a.head, b.head, "head mismatch at t={t}");
            gaze_diff = gaze_diff.max((a.face.values[EYES] - template.at(t).face.values[EYES]).abs());
        }
        assert!(gaze_diff > 1e-3, "different person seeds should produce distinct eye gaze");
    }

    #[test]
    fn bench_16_streaming_npc_voices_under_2us_p50() {
        use std::hint::black_box;
        use std::time::Instant;

        let mut npcs: Vec<StreamingNpcVoice> = (0..16).map(|_| StreamingNpcVoice::new()).collect();
        let dt = 1.0_f32 / 120.0;
        // Warmup caches & branch predictors.
        for frame in 0..200usize {
            let now_s = frame as f64 * f64::from(dt);
            for (idx, npc) in npcs.iter_mut().enumerate() {
                if frame % 3 == 0 {
                    let id = ((frame + idx) % 15) as u8;
                    npc.push_viseme(1, id, 0.75, now_s);
                }
                black_box(npc.step(dt));
            }
        }
        let mut times_us = Vec::with_capacity(2000);
        for frame in 0..2000usize {
            let now_s = (frame + 200) as f64 * f64::from(dt);
            let t0 = Instant::now();
            for (idx, npc) in npcs.iter_mut().enumerate() {
                if frame % 3 == 0 {
                    let id = ((frame + idx) % 15) as u8;
                    let amp = 0.2 + 0.75 * (((frame + idx) % 7) as f32 / 6.0);
                    npc.push_viseme(1, id, amp, now_s);
                }
                black_box(npc.step(dt));
            }
            times_us.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        times_us.sort_by(f64::total_cmp);
        let min = times_us[0];
        let p50 = times_us[times_us.len() / 2];
        let p99 = times_us[(times_us.len() * 99) / 100];
        println!(
            "16-NPC StreamingNpcVoice update: min={min:.3}us p50={p50:.3}us p99={p99:.3}us"
        );
        if cfg!(not(debug_assertions)) {
            assert!(p50 < 2.0, "16-NPC StreamingNpcVoice p50={p50:.3}us exceeded 2.0us");
        }
    }

    #[test]
    fn crowd_mood_sample_accumulates_finalizes_and_sanitizes() {
        // Zero-people sample finalizes cleanly to all zeros.
        let empty = CrowdMoodSample::default().finalize();
        assert_eq!(empty, CrowdMoodSample::default());

        // Normal multi-person accumulation normalizes cleanly to [0.0, 1.0].
        let mut s = CrowdMoodSample::default();
        s.accumulate(0.8, 0.0, 0.0, 0.0, 0.0, 0.0);
        s.accumulate(0.4, 0.6, 0.2, 0.9, 0.4, 0.3);
        let fin = s.finalize();
        assert_eq!(fin.total_people, 2);
        assert!((fin.happy - 0.6).abs() < 1e-6);
        assert!((fin.angry - 0.1).abs() < 1e-6);
        assert!((fin.panic - 0.45).abs() < 1e-6);
        assert!((fin.mourn - 0.3).abs() < 1e-6);

        // Non-finite and out-of-range inputs are sanitized without polluting state.
        let mut dirty = CrowdMoodSample::default();
        dirty.accumulate(f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -2.0, 1.5, 5.0);
        let dirty_fin = dirty.finalize();
        assert_eq!(dirty_fin.total_people, 1);
        assert_eq!(dirty_fin.happy, 0.0);
        assert_eq!(dirty_fin.mourn, 0.0);
        assert_eq!(dirty_fin.angry, 0.0);
        assert_eq!(dirty_fin.panic, 1.0);

        // Manual non-finite field corruption still finalizes to finite [0.0, 1.0].
        let corrupted = CrowdMoodSample {
            total_people: 3,
            happy: f32::NAN,
            angry: 99.0,
            panic: -5.0,
            mourn: f32::INFINITY,
        }
        .finalize();
        assert_eq!(corrupted.happy, 0.0);
        assert_eq!(corrupted.angry, 1.0);
        assert_eq!(corrupted.panic, 0.0);
        assert_eq!(corrupted.mourn, 0.0);
    }

    #[test]
    fn voice_cue_from_mood_effort_hint_and_is_sung() {
        // Default neutral and non-finite inputs fall back to Gossip.
        assert_eq!(VoiceCue::from_mood(0.0, 0.0, 0.0, 0.0, 0.0, 0.0), VoiceCue::Gossip);
        assert_eq!(
            VoiceCue::from_mood(f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, f32::NAN, f32::NAN),
            VoiceCue::Gossip
        );

        // Individual threshold triggers.
        assert_eq!(VoiceCue::from_mood(0.0, 0.0, 0.0, 0.0, 0.0, 0.46), VoiceCue::Hurt);
        assert_eq!(VoiceCue::from_mood(0.0, 0.0, 0.0, 0.0, 0.0, 0.45), VoiceCue::Gossip);
        assert_eq!(VoiceCue::from_mood(0.0, 0.0, 0.0, 0.56, 0.0, 0.0), VoiceCue::Help);
        assert_eq!(VoiceCue::from_mood(0.0, 0.0, 0.0, 0.55, 0.0, 0.0), VoiceCue::Gossip);
        assert_eq!(VoiceCue::from_mood(0.0, 0.0, 0.51, 0.0, 0.0, 0.0), VoiceCue::Warn);
        assert_eq!(VoiceCue::from_mood(0.0, 0.0, 0.50, 0.0, 0.0, 0.0), VoiceCue::Gossip);
        assert_eq!(VoiceCue::from_mood(0.0, 0.51, 0.0, 0.0, 0.0, 0.0), VoiceCue::Mourn);
        assert_eq!(VoiceCue::from_mood(0.0, 0.50, 0.0, 0.0, 0.0, 0.0), VoiceCue::Gossip);
        assert_eq!(VoiceCue::from_mood(0.0, 0.0, 0.0, 0.0, 0.51, 0.0), VoiceCue::Warn);
        assert_eq!(VoiceCue::from_mood(0.0, 0.0, 0.0, 0.0, 0.50, 0.0), VoiceCue::Gossip);
        assert_eq!(VoiceCue::from_mood(0.61, 0.0, 0.0, 0.0, 0.0, 0.0), VoiceCue::Greet);
        assert_eq!(VoiceCue::from_mood(0.60, 0.0, 0.0, 0.0, 0.0, 0.0), VoiceCue::Gossip);

        // Precedence: pain > afraid > angry > sad > surprised > happy > Gossip.
        assert_eq!(VoiceCue::from_mood(1.0, 1.0, 1.0, 1.0, 1.0, 0.9), VoiceCue::Hurt);
        assert_eq!(VoiceCue::from_mood(1.0, 1.0, 1.0, 0.9, 1.0, 0.0), VoiceCue::Help);
        assert_eq!(VoiceCue::from_mood(1.0, 1.0, 0.9, 0.0, 1.0, 0.0), VoiceCue::Warn);
        assert_eq!(VoiceCue::from_mood(1.0, 0.9, 0.0, 0.0, 1.0, 0.0), VoiceCue::Mourn);
        assert_eq!(VoiceCue::from_mood(1.0, 0.0, 0.0, 0.0, 0.9, 0.0), VoiceCue::Warn);
        assert_eq!(VoiceCue::from_mood(0.9, 0.0, 0.0, 0.0, 0.0, 0.0), VoiceCue::Greet);

        // Effort hints match foreplay_audio::VoiceEffort (0=Whisper, 1=Conv, 2=Shout, 3=Sung).
        assert_eq!(VoiceCue::Mourn.effort_hint(), 0);
        assert_eq!(VoiceCue::Greet.effort_hint(), 1);
        assert_eq!(VoiceCue::Gossip.effort_hint(), 1);
        assert_eq!(VoiceCue::Hurt.effort_hint(), 2);
        assert_eq!(VoiceCue::Help.effort_hint(), 2);
        assert_eq!(VoiceCue::Warn.effort_hint(), 2);
        assert_eq!(VoiceCue::Sing.effort_hint(), 3);

        // is_sung true only for VoiceCue::Sing.
        for cue in [
            VoiceCue::Greet,
            VoiceCue::Hurt,
            VoiceCue::Help,
            VoiceCue::Warn,
            VoiceCue::Gossip,
            VoiceCue::Mourn,
        ] {
            assert!(!cue.is_sung(), "{cue:?} should not be sung");
        }
        assert!(VoiceCue::Sing.is_sung());
    }

    #[test]
    fn streaming_npc_voice_step_batch_matches_scalar_and_handles_mismatched_lens() {
        let mut batch_voices: Vec<StreamingNpcVoice> =
            (0..6).map(|_| StreamingNpcVoice::new()).collect();
        let mut scalar_voices = batch_voices.clone();
        for (i, (bv, sv)) in batch_voices.iter_mut().zip(scalar_voices.iter_mut()).enumerate() {
            if i % 2 == 0 {
                bv.push_viseme(1, (10 + i / 2) as u8, 0.75, 0.0);
                sv.push_viseme(1, (10 + i / 2) as u8, 0.75, 0.0);
            }
        }
        let mut batch_out = vec![FaceMuscleState::neutral(); 4];
        let active = StreamingNpcVoice::step_batch(&mut batch_voices, 1.0 / 60.0, &mut batch_out);
        assert_eq!(active, 2, "only indices 0 and 2 of first 4 are talking");
        for i in 0..4 {
            let expected = scalar_voices[i].step(1.0 / 60.0);
            for ch in 0..FACE_MUSCLE_CHANNELS {
                assert!(
                    (batch_out[i].values[ch] - expected.values[ch]).abs() < 1e-6,
                    "voice {i} ch {ch}: batch={} scalar={}",
                    batch_out[i].values[ch],
                    expected.values[ch]
                );
            }
        }
        // Voices beyond min(len) remain untouched.
        assert_eq!(batch_voices[4].current_weights(), VisemeWeights::default());
        assert_eq!(StreamingNpcVoice::step_batch(&mut [], 0.016, &mut batch_out), 0);
        assert_eq!(StreamingNpcVoice::step_batch(&mut batch_voices, 0.016, &mut []), 0);
        // Non-finite dt leaves state valid without NaN.
        let active_nan = StreamingNpcVoice::step_batch(&mut batch_voices, f32::NAN, &mut batch_out);
        assert_eq!(active_nan, 2);
        assert!(batch_out.iter().all(|f| f.values.iter().all(|v| v.is_finite())));
    }

    #[test]
    fn bench_16_streaming_npc_step_batch_under_half_us_p50() {
        use std::hint::black_box;
        use std::time::Instant;

        let mut voices: Vec<StreamingNpcVoice> =
            (0..16).map(|_| StreamingNpcVoice::new()).collect();
        let mut out = vec![FaceMuscleState::neutral(); 16];
        let dt = 1.0_f32 / 120.0;
        for (idx, v) in voices.iter_mut().enumerate() {
            v.push_viseme(1, ((idx % 14) + 1) as u8, 0.75, 0.0);
        }
        // Warmup.
        for frame in 0..500usize {
            let now_s = frame as f64 * f64::from(dt);
            if frame % 3 == 0 {
                for (idx, v) in voices.iter_mut().enumerate() {
                    let id = (((frame + idx) % 14) + 1) as u8;
                    v.push_viseme(1, id, 0.65, now_s);
                }
            }
            black_box(StreamingNpcVoice::step_batch(&mut voices, dt, &mut out));
            black_box(&out);
        }
        let mut times_us = Vec::with_capacity(4000);
        for frame in 0..4000usize {
            let now_s = (frame + 500) as f64 * f64::from(dt);
            if frame % 3 == 0 {
                for (idx, v) in voices.iter_mut().enumerate() {
                    let id = (((frame + idx) % 14) + 1) as u8;
                    let amp = 0.25 + 0.70 * (((frame + idx) % 7) as f32 / 6.0);
                    v.push_viseme(1, id, amp, now_s);
                }
            }
            let t0 = Instant::now();
            black_box(StreamingNpcVoice::step_batch(&mut voices, dt, &mut out));
            black_box(&out);
            times_us.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        times_us.sort_by(f64::total_cmp);
        let min = times_us[0];
        let p50 = times_us[times_us.len() / 2];
        let p99 = times_us[(times_us.len() * 99) / 100];
        println!(
            "16-NPC StreamingNpcVoice::step_batch: min={min:.3}us p50={p50:.3}us p99={p99:.3}us"
        );
        if cfg!(not(debug_assertions)) {
            assert!(
                p50 < 0.5,
                "16-NPC StreamingNpcVoice::step_batch p50={p50:.3}us exceeded 0.5us"
            );
        }
    }
}
