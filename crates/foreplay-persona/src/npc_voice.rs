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
    let mut spans = Vec::new();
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
        spans.push(VisemeSpan {
            start_s: start_s.max(0.0),
            end_s: end_s.max(0.0),
            phoneme_id: arpabet_to_viseme_id(label),
        });
    }
    spans.sort_by(|a, b| a.start_s.total_cmp(&b.start_s).then_with(|| a.end_s.total_cmp(&b.end_s)));
    Some(spans)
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
        Self::build(sounds, spans, how, person)
    }

    fn build(sounds: &[Sound], spans: Vec<VisemeSpan>, how: Delivery, person: u64) -> Self {
        let last = sounds.iter().map(|s| s.end).filter(|e| e.is_finite()).fold(0.0, f32::max);
        let seconds = last + REST;
        let talk = Talk::builtin();
        let mouth = match how {
            Delivery::Said => talk.say(sounds, seconds, FPS),
            Delivery::Sung => talk.sing(sounds, seconds, FPS),
        };
        Self { faces: perform(&mouth, sounds, FPS, person), spans, seconds }
    }

    /// From lines of `sound,start_s,end_s` (trailing columns ignored).
    /// `None` when they can't be read.
    #[must_use]
    pub fn read(sounds: &str, how: Delivery, person: u64) -> Option<Self> {
        let parsed = timed(sounds)?;
        let spans = parse_sound_csv_visemes(sounds)?;
        Some(Self::build(&parsed, spans, how, person))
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

    /// Active `0..=14` viseme ID at `t` seconds into the line (`0` for silence).
    #[must_use]
    pub fn viseme_at(&self, t: f32) -> u8 {
        if !t.is_finite() || self.spans.is_empty() {
            return 0;
        }
        let idx = self.spans.partition_point(|s| s.start_s <= t);
        if let Some(prev) = idx.checked_sub(1).and_then(|i| self.spans.get(i)) {
            if t < prev.end_s {
                return prev.phoneme_id;
            }
        }
        0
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

    /// Their active `0..=14` viseme ID and energy proxy `(phoneme_id, amplitude)`
    /// at `clock`, ready for [`crate::PersonaSpeechAudioBridge::apply_phoneme`].
    #[must_use]
    pub fn viseme(&self, clock: f64) -> Option<(u8, f32)> {
        let n = self.now.as_ref()?;
        let t = (clock - n.began) as f32;
        let id = n.what.line.viseme_at(t);
        let amp = if id == 0 { 0.0 } else { 1.0 };
        Some((id, amp))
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
        v.say(says(1), When::Now, 10.0);
        assert_eq!(v.viseme(10.1), Some((0, 0.0)));
        assert_eq!(v.viseme(10.35), Some((1, 1.0))); // m
        assert_eq!(v.viseme(10.6), Some((10, 1.0))); // aa
        assert_eq!(v.viseme(10.95), Some((1, 1.0))); // p
        v.hush();
        assert!(v.viseme(10.95).is_none());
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
