// SPDX-License-Identifier: MPL-2.0
#![forbid(unsafe_code)]
//! Eris ↔ Ursula live speech contract, markup emitter, and 3-tier audio budget (W2-A).
//!
//! Bridges Eris's backend-agnostic [`SpeakLine`] directly onto Ursula's
//! `SpeechProsodyConfig`, `NpcTelemetry`, `npc_markup` script grammar, and
//! 22-anchor acoustic voice manifold (`0..22`) with zero new dependencies
//! and zero heap-heavy audio work for distant speakers.

use crate::living::voice::{Register, SpeakLine, SpeechAct, VoiceId};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::Write as _;

/// Number of core acoustic voice anchors in Ursula's manifold (`0..=21`).
pub const URSULA_ANCHOR_COUNT: usize = 22;

/// Total voice slots exposed in Ursula's roster (`0..=28`).
pub const URSULA_VOICE_ROSTER_COUNT: usize = 29;

/// Bounded LRU ring capacity for `QuoteCached` clips per voice bucket.
pub const MAX_QUOTE_CACHE: usize = 64;

/// Maximum concurrent `LiveStream` utterances synthesized for a 1-CPU-core city.
pub const MAX_LIVE_STREAMS: usize = 2;

/// Unobstructed low-pass cutoff matching `foreplay-audio::acoustic_raytrace`.
pub const MAX_OCCLUSION_LOWPASS_HZ: f32 = 18_000.0;

/// Fully occluded low-pass cutoff matching `foreplay-audio::acoustic_raytrace`.
pub const MIN_OCCLUSION_LOWPASS_HZ: f32 = 600.0;

/// Typical singing center MIDI register for Ursula's 22 anchors
/// (`ursula-engine/src/shell.rs::VOICE_ANCHORS_22`, indices `0..=21`).
const ANCHOR_REGISTER_MIDI: [f32; URSULA_ANCHOR_COUNT] = [
    64.0, // 0: natalie_2
    57.0, // 1: hayden_2
    55.0, // 2: ritchy_2
    67.0, // 3: sheena_2
    66.0, // 4: mo_xu
    59.0, // 5: kevin
    64.0, // 6: nyl_ii
    69.0, // 7: solaria
    65.0, // 8: nus48e_ADIZ
    62.0, // 9: nus48e_JLEE
    58.0, // 10: nus48e_JTAN
    51.0, // 11: nus48e_KENN
    62.0, // 12: nus48e_MCUR
    57.0, // 13: nus48e_MPOL
    54.0, // 14: nus48e_MPUR
    61.0, // 15: nus48e_NJAT
    52.0, // 16: nus48e_PMAR
    68.0, // 17: nus48e_SAMF
    63.0, // 18: nus48e_VKOW
    68.0, // 19: nus48e_ZHIY
    62.0, // 20: gtsinger_EN-Alto-1
    60.0, // 21: gtsinger_EN-Tenor-1
];

/// High-level conversational sentence intonation class emitted on the Eris ↔ Ursula wire.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SentenceKind {
    #[default]
    Statement,
    Question,
    Exclamation,
    Command,
    TrailOff,
}

impl SentenceKind {
    /// Canonical lowercase label for this wire contract.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Statement => "statement",
            Self::Question => "question",
            Self::Exclamation => "exclamation",
            Self::Command => "command",
            Self::TrailOff => "trail_off",
        }
    }

    /// Classify raw dialogue text into [`SentenceKind`].
    pub fn classify(text: &str) -> Self {
        let trimmed = trim_closing_wrappers(text);
        if trimmed.is_empty() {
            return Self::Statement;
        }
        if trimmed.ends_with("...")
            || trimmed.ends_with('\u{2026}')
            || trimmed.ends_with('\u{2014}')
            || trimmed.ends_with('\u{2013}')
            || trimmed.ends_with("--")
        {
            return Self::TrailOff;
        }
        if trimmed.ends_with('?') {
            return Self::Question;
        }
        if trimmed.ends_with('!') {
            return if starts_with_command_verb(trimmed) {
                Self::Command
            } else {
                Self::Exclamation
            };
        }
        Self::Statement
    }

    /// Classify a full [`SpeakLine`], promoting urgent danger callouts with `!` to `Command`.
    pub fn from_line(line: &SpeakLine) -> Self {
        let base = Self::classify(&line.text);
        if matches!(base, Self::Exclamation)
            && matches!(line.act, SpeechAct::CallOutDanger { .. })
        {
            Self::Command
        } else {
            base
        }
    }

    /// Exact string tag matching Ursula's `speech_prosody::SentenceKind::as_str`.
    pub fn ursula_prosody_kind(self, text: &str) -> &'static str {
        let trimmed = trim_closing_wrappers(text);
        match self {
            Self::Statement => "declarative",
            Self::Question => {
                if starts_with_wh_word(trimmed) {
                    "wh_question"
                } else {
                    "yes_no_question"
                }
            }
            Self::Exclamation | Self::Command => "exclamation",
            Self::TrailOff => {
                if trimmed.ends_with('\u{2014}')
                    || trimmed.ends_with('\u{2013}')
                    || trimmed.ends_with("--")
                {
                    "interruption"
                } else {
                    "trailing_ellipsis"
                }
            }
        }
    }
}

/// Field-aligned mirror of Ursula's `SpeechProsodyConfig` and `NpcTelemetry`,
/// enriched with continuous 22-anchor voice blending and inline non-verbal cues.
#[derive(Clone, Debug, PartialEq)]
pub struct UrsulaProsodyPayload {
    pub voice_id: u32,
    pub register: Register,
    pub sentence_kind: SentenceKind,
    /// Primary voice anchor in `0..URSULA_ANCHOR_COUNT`.
    pub voice_anchor_idx: u8,
    /// Distinct secondary voice anchor in `0..URSULA_ANCHOR_COUNT` mixed with the primary.
    pub blend_secondary_idx: u8,
    /// Continuous weight (`0.02..=0.48`) applied to `blend_secondary_idx`; primary gets `1.0 - w`.
    pub blend_weight: f32,
    /// Baseline conversational fundamental frequency in Hz (`65.0..=500.0`).
    pub base_f0_hz: f32,
    /// Natural speaking pitch excursion in semitones (`0.5..=16.0`).
    pub pitch_range_st: f32,
    /// Relative speaking tempo multiplier (`0.4..=2.2`).
    pub speaking_rate: f32,
    /// Aspiration/airiness (`0.0..=1.0`).
    pub breathiness: f32,
    /// Vocal cord tension/strain (`0.0..=1.0`).
    pub tension: f32,
    /// Pitch shift in semitones (`-12.0..=12.0`) matching `NpcTelemetry::pitch_shift_st`.
    pub pitch_shift_st: f32,
    /// Overall vocal energy (`0.0..=1.5`) matching `NpcTelemetry::energy`.
    pub energy: f32,
    /// Whisper intensity (`0.0..=1.0`; `> 0.75` unvoiced in Ursula).
    pub whisper: f32,
    /// Lombard shout intensity (`0.0..=1.0`).
    pub shout: f32,
    /// Fatigue/exhaustion droop (`0.0..=1.0`).
    pub fatigue: f32,
    /// Intoxication timing & pitch slur (`0.0..=1.0`).
    pub intoxication: f32,
    /// Sadness prosodic flattening & slowing (`0.0..=1.0`).
    pub sadness: f32,
    /// Anger accent sharpening & slight speedup (`0.0..=1.0`).
    pub anger: f32,
    /// Joy range widening (`0.0..=1.0`).
    pub joy: f32,
    /// Deterministic PRNG seed matching `SpeechProsodyConfig::seed`.
    pub seed: u64,
    /// Optional Ursula-compatible leading non-verbal / delivery cue (e.g. `[sigh]`, `[gasp]`).
    pub nonverbal_prefix: Option<&'static str>,
    /// Optional Ursula-compatible trailing non-verbal cue (e.g. `[sigh]`, `[cough]`).
    pub nonverbal_suffix: Option<&'static str>,
}

impl UrsulaProsodyPayload {
    /// Derive a sanitized, field-aligned Ursula prosody & telemetry payload from [`SpeakLine`].
    pub fn from_line(line: &SpeakLine) -> Self {
        let [happy, sad, angry, afraid, disgusted, surprised, pain] = [
            clamp_unit(line.feels[0]),
            clamp_unit(line.feels[1]),
            clamp_unit(line.feels[2]),
            clamp_unit(line.feels[3]),
            clamp_unit(line.feels[4]),
            clamp_unit(line.feels[5]),
            clamp_unit(line.feels[6]),
        ];

        let speaking_rate = clamp_finite(line.pace, 1.0, 0.4, 2.2);
        let pitch_mul = clamp_finite(line.pitch, 1.0, 0.5, 2.0);
        let slurry = clamp_unit(line.slurry);
        let raw_breath = clamp_unit(line.breath);
        let volume = clamp_finite(line.volume, 1.0, 0.1, 1.8);

        let (voice_anchor_idx, blend_secondary_idx, blend_weight) = voice_mix(line.voice);
        let f0_primary = anchor_speaking_f0_hz(voice_anchor_idx);
        let f0_secondary = anchor_speaking_f0_hz(blend_secondary_idx);
        let mixed_f0 = f0_primary * (1.0 - blend_weight) + f0_secondary * blend_weight;
        let base_f0_hz = clamp_finite(mixed_f0 * pitch_mul, 150.0, 65.0, 500.0);
        let pitch_shift_st = clamp_finite(12.0 * pitch_mul.log2(), 0.0, -12.0, 12.0);

        let whisper = if volume < 0.65 {
            ((0.65 - volume) / 0.30).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let shout = if volume > 1.15 {
            ((volume - 1.15) / 0.25).clamp(0.0, 1.0)
        } else {
            0.0
        };

        let slow_droop = ((0.90 - speaking_rate) / 0.22).clamp(0.0, 1.0);
        let fatigue = (slow_droop * 0.75 + slurry * 0.45 + pain * 0.50).clamp(0.0, 1.0);
        let intoxication = slurry;

        let (reg_tension_floor, reg_tension_scale, reg_range_delta) = match line.register {
            Register::CloseFriend => (0.0, 0.85, 0.6),
            Register::Neutral => (0.0, 1.0, 0.0),
            Register::Stranger => (0.18, 1.0, -0.2),
            Register::Distrustful => (0.28, 1.05, -0.4),
            Register::Rival => (0.34, 1.1, 0.4),
            Register::Authority => (0.32, 1.05, -0.5),
        };

        let raw_tension = (0.15
            + 0.55 * angry
            + 0.50 * afraid
            + 0.45 * pain
            + 0.25 * disgusted
            + 0.15 * surprised
            + 0.25 * shout
            - 0.10 * happy
            - 0.15 * slurry)
            * reg_tension_scale;
        let tension = raw_tension.max(reg_tension_floor).clamp(0.0, 1.0);

        let breathiness = (raw_breath
            + 0.35 * whisper
            + 0.20 * afraid
            + 0.18 * fatigue
            + 0.12 * sad
            + 0.15 * pain)
            .clamp(0.0, 1.0);

        let pitch_range_st = (6.5
            + 3.5 * happy
            + 2.8 * surprised
            + 2.2 * angry
            + 1.5 * afraid
            - 2.6 * sad
            - 2.0 * fatigue
            - 1.2 * whisper
            + reg_range_delta)
            .clamp(0.5, 16.0);

        let energy = (volume
            * (0.80 + 0.25 * angry + 0.18 * happy + 0.15 * surprised - 0.18 * sad
                - 0.12 * fatigue))
            .clamp(0.0, 1.5);

        let sentence_kind = SentenceKind::from_line(line);
        let (nonverbal_prefix, nonverbal_suffix) = select_nonverbal_cues(
            happy,
            sad,
            angry,
            afraid,
            surprised,
            pain,
            fatigue,
            whisper,
            raw_breath,
            speaking_rate,
        );

        let seed = splitmix64(
            u64::from(line.speaker)
                ^ (u64::from(line.voice.0) << 32)
                ^ fnv1a_64(line.text.as_bytes()),
        );

        Self {
            voice_id: line.voice.0,
            register: line.register,
            sentence_kind,
            voice_anchor_idx,
            blend_secondary_idx,
            blend_weight,
            base_f0_hz,
            pitch_range_st,
            speaking_rate,
            breathiness,
            tension,
            pitch_shift_st,
            energy,
            whisper,
            shout,
            fatigue,
            intoxication,
            sadness: sad,
            anger: angry,
            joy: happy,
            seed,
            nonverbal_prefix,
            nonverbal_suffix,
        }
    }
}

/// Deterministic two-anchor simplex mix across all [`URSULA_ANCHOR_COUNT`] anchors.
///
/// Guarantees `secondary != primary` and continuous secondary weight in `0.02..=0.48`
/// so thousands of citizens remain distinct while anchored to their primary singer.
pub fn voice_mix(voice: VoiceId) -> (u8, u8, f32) {
    let h = splitmix64(u64::from(voice.0).wrapping_add(0x9E37_79B9_7F4A_7C15));
    let primary = (h % URSULA_ANCHOR_COUNT as u64) as usize;
    let step = 1 + ((h >> 16) % (URSULA_ANCHOR_COUNT as u64 - 1)) as usize;
    let secondary = (primary + step) % URSULA_ANCHOR_COUNT;
    let u = (((h >> 32) & 0x00FF_FFFF) as f32) / ((1u32 << 24) as f32);
    let weight = 0.02 + u * 0.46;
    (primary as u8, secondary as u8, weight)
}

/// Emit clean Ursula `npc_markup`-compatible script text for `line`.
///
/// Emits only active acting/delivery tags recognized by `ursula-engine::npc_markup`
/// (`[whisper]`, `[shout]`, `[tired=..]`, `[injured=..]`, `[drunk=..]`, `[angry=..]`,
/// `[sad=..]`, `[happy=..]`, `[scared=..]`, `[sigh]`, `[gasp]`, `[laugh]`, `[cough]`).
/// Calm neutral lines emit zero tags.
pub fn to_npc_markup(line: &SpeakLine) -> String {
    let payload = UrsulaProsodyPayload::from_line(line);
    to_npc_markup_with_payload(line, &payload)
}

/// Strip/neutralize control delimiters so arbitrary text cannot inject Ursula markup or singing.
fn sanitize_markup_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '[' => out.push('('),
            ']' => out.push(')'),
            '♪' | '♫' => {}
            _ => out.push(ch),
        }
    }
    out.replace("<sing>", "")
        .replace("</sing>", "")
        .replace("<SING>", "")
        .replace("</SING>", "")
}

/// Emit clean Ursula `npc_markup`-compatible script text using a precomputed payload.
pub fn to_npc_markup_with_payload(line: &SpeakLine, payload: &UrsulaProsodyPayload) -> String {
    let text = sanitize_markup_text(line.text.trim());
    let text = text.trim();
    let mut tags: Vec<String> = Vec::new();

    if payload.whisper >= 0.55 && payload.nonverbal_prefix != Some("[whisper]") {
        tags.push("[whisper]".to_string());
    } else if payload.shout >= 0.55 {
        tags.push(format!("[shout={:.2}]", payload.shout));
    }

    let pain = clamp_unit(line.feels[6]);
    let afraid = clamp_unit(line.feels[3]);
    if pain >= 0.45 {
        tags.push(format!("[injured={pain:.2}]"));
    } else if payload.fatigue >= 0.55 {
        tags.push(format!("[tired={:.2}]", payload.fatigue));
    }

    if payload.intoxication >= 0.45 {
        tags.push(format!("[drunk={:.2}]", payload.intoxication));
    }
    if payload.anger >= 0.45 {
        tags.push(format!("[angry={:.2}]", payload.anger));
    }
    if payload.sadness >= 0.45 {
        tags.push(format!("[sad={:.2}]", payload.sadness));
    }
    if payload.joy >= 0.55 {
        tags.push(format!("[happy={:.2}]", payload.joy));
    }
    if afraid >= 0.45 {
        tags.push(format!("[scared={afraid:.2}]"));
    }

    if (payload.speaking_rate - 1.0).abs() > 0.15 && payload.fatigue < 0.55 && pain < 0.45 {
        tags.push(format!("[pace={:.2}]", payload.speaking_rate));
    }
    if payload.pitch_shift_st.abs() > 1.5 {
        tags.push(format!("[pitch_shift_st={:.2}]", payload.pitch_shift_st));
    }

    if let Some(prefix) = payload.nonverbal_prefix {
        tags.push(prefix.to_string());
    }

    let cap = text.len() + tags.len() * 14 + 16;
    let mut out = String::with_capacity(cap);
    for tag in &tags {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(tag);
    }
    if !text.is_empty() {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(text);
    }
    if let Some(suffix) = payload.nonverbal_suffix {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(suffix);
    }
    out
}

/// Zero-dependency JSON serializer ready to pipe over stdin/CLI/FFI/IPC to Ursula.
pub fn to_ursula_json(line: &SpeakLine, payload: &UrsulaProsodyPayload) -> String {
    let markup = to_npc_markup_with_payload(line, payload);
    let primary_w = (1.0 - payload.blend_weight).clamp(0.0, 1.0);
    let secondary_w = payload.blend_weight.clamp(0.0, 1.0);
    let duration_s = finite_or(line.duration_s, 0.0).max(0.0);

    let mut out = String::with_capacity(640 + line.text.len() + markup.len());
    out.push_str("{\"speaker\":");
    let _ = write!(out, "{}", line.speaker);
    out.push_str(",\"listener\":");
    match line.listener {
        Some(id) => {
            let _ = write!(out, "{id}");
        }
        None => out.push_str("null"),
    }
    let _ = write!(out, ",\"voice_id\":{}", payload.voice_id);
    out.push_str(",\"register\":\"");
    out.push_str(register_str(payload.register));
    out.push_str("\",\"sentence_kind\":\"");
    out.push_str(payload.sentence_kind.as_str());
    out.push_str("\",\"ursula_sentence_kind\":\"");
    out.push_str(payload.sentence_kind.ursula_prosody_kind(&line.text));
    out.push_str("\",\"text\":\"");
    push_json_escaped(&mut out, &line.text);
    out.push_str("\",\"markup\":\"");
    push_json_escaped(&mut out, &markup);
    let _ = write!(
        out,
        "\",\"duration_s\":{duration_s:.4},\"cacheable\":{}",
        if line.is_cacheable() { "true" } else { "false" }
    );

    // 22-anchor simplex voice blend (mirrors Ursula `singer_blend`).
    let _ = write!(
        out,
        ",\"voice_blend\":{{\"anchor_idx\":{},\"secondary_idx\":{},\"weight\":{secondary_w:.4},\"anchors\":[{{\"id\":{},\"weight\":{primary_w:.4}}},{{\"id\":{},\"weight\":{secondary_w:.4}}}]}}",
        payload.voice_anchor_idx,
        payload.blend_secondary_idx,
        payload.voice_anchor_idx,
        payload.blend_secondary_idx,
    );

    // Exact mirror of Ursula `SpeechProsodyConfig`.
    let _ = write!(
        out,
        ",\"prosody\":{{\"base_f0_hz\":{:.2},\"pitch_range_st\":{:.2},\"speaking_rate\":{:.4},\"breathiness\":{:.4},\"tension\":{:.4},\"whisper\":{:.4},\"shout\":{:.4},\"fatigue\":{:.4},\"intoxication\":{:.4},\"sadness\":{:.4},\"anger\":{:.4},\"joy\":{:.4},\"seed\":{}}}",
        finite_or(payload.base_f0_hz, 150.0),
        finite_or(payload.pitch_range_st, 6.5),
        finite_or(payload.speaking_rate, 1.0),
        finite_or(payload.breathiness, 0.0),
        finite_or(payload.tension, 0.15),
        finite_or(payload.whisper, 0.0),
        finite_or(payload.shout, 0.0),
        finite_or(payload.fatigue, 0.0),
        finite_or(payload.intoxication, 0.0),
        finite_or(payload.sadness, 0.0),
        finite_or(payload.anger, 0.0),
        finite_or(payload.joy, 0.0),
        payload.seed,
    );

    // Exact mirror of Ursula `NpcTelemetry`.
    let _ = write!(
        out,
        ",\"telemetry\":{{\"breathiness\":{:.4},\"tension\":{:.4},\"pace\":{:.4},\"pitch_shift_st\":{:.4},\"energy\":{:.4},\"whisper\":{:.4},\"shout\":{:.4},\"fatigue\":{:.4},\"intoxication\":{:.4},\"sadness\":{:.4},\"anger\":{:.4},\"joy\":{:.4}}}",
        finite_or(payload.breathiness, 0.0),
        finite_or(payload.tension, 0.15),
        finite_or(payload.speaking_rate, 1.0),
        finite_or(payload.pitch_shift_st, 0.0),
        finite_or(payload.energy, 0.8),
        finite_or(payload.whisper, 0.0),
        finite_or(payload.shout, 0.0),
        finite_or(payload.fatigue, 0.0),
        finite_or(payload.intoxication, 0.0),
        finite_or(payload.sadness, 0.0),
        finite_or(payload.anger, 0.0),
        finite_or(payload.joy, 0.0),
    );

    out.push_str(",\"nonverbal\":{\"prefix\":");
    push_optional_json_str(&mut out, payload.nonverbal_prefix);
    out.push_str(",\"suffix\":");
    push_optional_json_str(&mut out, payload.nonverbal_suffix);
    out.push_str("}}");
    out
}

/// 3-tier speech synthesis budget tier (plus graceful subtitle fallback).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SpeechAudioTier {
    /// Broadcast news/ads: rendered once, unlimited zero-CPU replay.
    BroadcastCached,
    /// Reusable memes/small talk/mood barks: bounded LRU ring per voice bucket.
    QuoteCached,
    /// Unique emergent line: live synthesis slot (`<= MAX_LIVE_STREAMS`).
    LiveStream,
    /// Graceful degradation beyond the live slot cap (Tier-0 timing + subtitle).
    SubtitleOnly,
}

/// Routing decision returned by [`SpeechAudioBudget`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpeechRoute {
    pub tier: SpeechAudioTier,
    pub cache_key: u64,
    pub priority: f32,
    pub occlusion_lowpass_hz: f32,
    pub gain: f32,
}

/// Input utterance descriptor for batch frame routing via [`SpeechAudioBudget::route_frame`].
#[derive(Clone, Copy, Debug)]
pub struct SpeechRequest<'a> {
    pub line: &'a SpeakLine,
    pub distance_m: f32,
    pub occlusion_factor: f32,
    pub direct_occluded: bool,
    pub is_player_listener: bool,
}

impl<'a> SpeechRequest<'a> {
    #[inline]
    pub const fn new(line: &'a SpeakLine, distance_m: f32, occlusion_factor: f32) -> Self {
        Self {
            line,
            distance_m,
            occlusion_factor,
            direct_occluded: occlusion_factor >= 0.5,
            is_player_listener: false,
        }
    }
}

/// Cumulative counters tracking cache effectiveness and live-stream degradation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpeechBudgetStats {
    pub broadcast_renders: u64,
    pub broadcast_hits: u64,
    pub quote_misses: u64,
    pub quote_hits: u64,
    pub quote_evictions: u64,
    pub live_streams: u64,
    pub subtitle_fallbacks: u64,
}

/// Deterministic 3-tier speech audio budget enforcing `MAX_LIVE_STREAMS = 2` and
/// bounded `MAX_QUOTE_CACHE = 64` LRU rings per voice bucket.
#[derive(Clone, Debug, Default)]
pub struct SpeechAudioBudget {
    broadcasts: BTreeSet<u64>,
    quote_buckets: BTreeMap<u32, VecDeque<u64>>,
    active_live_streams: usize,
    stats: SpeechBudgetStats,
}

impl SpeechAudioBudget {
    pub fn new() -> Self {
        Self::default()
    }

    /// Reset the per-frame active live stream counter before incremental [`Self::route`] calls.
    #[inline]
    pub fn begin_frame(&mut self) {
        self.active_live_streams = 0;
    }

    /// Active `LiveStream` slots consumed in the current frame (`<= MAX_LIVE_STREAMS`).
    #[inline]
    pub fn active_live_streams(&self) -> usize {
        self.active_live_streams
    }

    /// Number of unique broadcasts retained for zero-CPU replay.
    #[inline]
    pub fn broadcast_cache_len(&self) -> usize {
        self.broadcasts.len()
    }

    /// Number of entries currently cached in `voice`'s bounded quote LRU ring (`<= MAX_QUOTE_CACHE`).
    #[inline]
    pub fn quote_cache_len(&self, voice: VoiceId) -> usize {
        self.quote_buckets.get(&voice.0).map_or(0, VecDeque::len)
    }

    /// Whether `cache_key` is currently hot in the broadcast registry.
    #[inline]
    pub fn has_broadcast(&self, cache_key: u64) -> bool {
        self.broadcasts.contains(&cache_key)
    }

    /// Whether `cache_key` is currently hot in `voice`'s quote LRU ring.
    #[inline]
    pub fn has_quote(&self, voice: VoiceId, cache_key: u64) -> bool {
        self.quote_buckets
            .get(&voice.0)
            .is_some_and(|ring| ring.contains(&cache_key))
    }

    #[inline]
    pub fn stats(&self) -> &SpeechBudgetStats {
        &self.stats
    }

    /// Route one utterance immediately, enforcing `MAX_LIVE_STREAMS` incrementally.
    ///
    /// For multiple simultaneous speakers, prefer [`Self::route_frame`] so the globally
    /// closest / highest-priority speakers win the 2 live slots.
    pub fn route(
        &mut self,
        line: &SpeakLine,
        distance_m: f32,
        occlusion_factor: f32,
        direct_occluded: bool,
    ) -> SpeechRoute {
        let req = SpeechRequest {
            line,
            distance_m,
            occlusion_factor,
            direct_occluded,
            is_player_listener: false,
        };
        let (lowpass_hz, gain) =
            acoustic_attenuation(req.distance_m, req.occlusion_factor, req.direct_occluded);
        let priority = request_priority(&req, gain);
        let cache_key = speech_cache_key(line);

        let tier = match classify_base_tier(line.act) {
            BaseTier::Broadcast => {
                self.record_broadcast(cache_key);
                SpeechAudioTier::BroadcastCached
            }
            BaseTier::Quote => {
                self.touch_quote(line.voice, cache_key);
                SpeechAudioTier::QuoteCached
            }
            BaseTier::Live => {
                if self.active_live_streams < MAX_LIVE_STREAMS {
                    self.active_live_streams += 1;
                    self.stats.live_streams += 1;
                    SpeechAudioTier::LiveStream
                } else {
                    self.stats.subtitle_fallbacks += 1;
                    SpeechAudioTier::SubtitleOnly
                }
            }
        };

        SpeechRoute {
            tier,
            cache_key,
            priority,
            occlusion_lowpass_hz: lowpass_hz,
            gain,
        }
    }

    /// Route all simultaneous utterances in one frame, granting `LiveStream` to the
    /// top [`MAX_LIVE_STREAMS`] unique lines ordered by priority, distance, and `cache_key`.
    pub fn route_frame(&mut self, requests: &[SpeechRequest<'_>]) -> Vec<SpeechRoute> {
        self.active_live_streams = 0;
        let mut routes = Vec::with_capacity(requests.len());
        let mut live_candidates: Vec<(usize, f32, f32, u64)> = Vec::new();

        for (idx, req) in requests.iter().enumerate() {
            let (lowpass_hz, gain) =
                acoustic_attenuation(req.distance_m, req.occlusion_factor, req.direct_occluded);
            let priority = request_priority(req, gain);
            let cache_key = speech_cache_key(req.line);
            let tier = match classify_base_tier(req.line.act) {
                BaseTier::Broadcast => {
                    self.record_broadcast(cache_key);
                    SpeechAudioTier::BroadcastCached
                }
                BaseTier::Quote => {
                    self.touch_quote(req.line.voice, cache_key);
                    SpeechAudioTier::QuoteCached
                }
                BaseTier::Live => {
                    let dist = finite_or(req.distance_m, 1_000.0).max(0.0);
                    live_candidates.push((idx, priority, dist, cache_key));
                    SpeechAudioTier::SubtitleOnly
                }
            };
            routes.push(SpeechRoute {
                tier,
                cache_key,
                priority,
                occlusion_lowpass_hz: lowpass_hz,
                gain,
            });
        }

        // Highest priority wins; closer distance and lower cache_key break ties deterministically.
        live_candidates.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| a.2.total_cmp(&b.2))
                .then_with(|| a.3.cmp(&b.3))
        });

        for (rank, (idx, _, _, _)) in live_candidates.into_iter().enumerate() {
            if rank < MAX_LIVE_STREAMS {
                routes[idx].tier = SpeechAudioTier::LiveStream;
                self.active_live_streams += 1;
                self.stats.live_streams += 1;
            } else {
                self.stats.subtitle_fallbacks += 1;
            }
        }

        routes
    }

    fn record_broadcast(&mut self, cache_key: u64) {
        if self.broadcasts.insert(cache_key) {
            self.stats.broadcast_renders += 1;
        } else {
            self.stats.broadcast_hits += 1;
        }
    }

    fn touch_quote(&mut self, voice: VoiceId, cache_key: u64) {
        let ring = self.quote_buckets.entry(voice.0).or_default();
        if let Some(pos) = ring.iter().position(|&k| k == cache_key) {
            ring.remove(pos);
            ring.push_back(cache_key);
            self.stats.quote_hits += 1;
        } else {
            if ring.len() >= MAX_QUOTE_CACHE {
                ring.pop_front();
                self.stats.quote_evictions += 1;
            }
            ring.push_back(cache_key);
            self.stats.quote_misses += 1;
        }
    }
}

/// Acoustic low-pass cutoff (Hz) and linear gain matching `foreplay-audio::acoustic_raytrace`.
pub fn acoustic_attenuation(
    distance_m: f32,
    occlusion_factor: f32,
    direct_occluded: bool,
) -> (f32, f32) {
    let dist = finite_or(distance_m, 1_000.0).max(0.0);
    let raw_occ = clamp_unit(occlusion_factor);
    let eff_occ = if direct_occluded {
        raw_occ.max(0.25)
    } else {
        raw_occ
    };
    let lowpass_hz = MAX_OCCLUSION_LOWPASS_HZ
        * (MIN_OCCLUSION_LOWPASS_HZ / MAX_OCCLUSION_LOWPASS_HZ).powf(eff_occ);
    let dist_gain = 1.0 / (1.0 + dist / 6.0);
    let occ_gain = (1.0 - 0.65 * eff_occ).clamp(0.1, 1.0);
    (lowpass_hz, (dist_gain * occ_gain).clamp(0.0, 1.0))
}

/// Deterministic 64-bit cache key for broadcast deduplication and quote LRU lookup.
pub fn speech_cache_key(line: &SpeakLine) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    let base = classify_base_tier(line.act);
    match base {
        BaseTier::Broadcast => {
            h = fnv_u8(h, 1);
            if let SpeechAct::NewsHeadline { meme, outlet } = line.act {
                h = fnv_u32(h, meme.0);
                h = fnv_u32(h, u32::from(outlet.0));
            }
            h = fnv_bytes(h, line.text.as_bytes());
        }
        BaseTier::Quote => {
            h = fnv_u8(h, 2);
            h = fnv_u32(h, line.voice.0);
            match line.act {
                SpeechAct::MemeQuote { meme, ironic } => {
                    h = fnv_u8(h, 1);
                    h = fnv_u32(h, meme.0);
                    h = fnv_u8(h, u8::from(ironic));
                }
                SpeechAct::SmallTalk => {
                    h = fnv_u8(h, 2);
                }
                SpeechAct::ReactMood => {
                    h = fnv_u8(h, 3);
                }
                _ => {}
            }
            h = fnv_u8(h, dominant_feel_bucket(line.feels));
            h = fnv_bytes(h, line.text.as_bytes());
        }
        BaseTier::Live => {
            h = fnv_u8(h, 3);
            h = fnv_u32(h, line.speaker);
            h = fnv_u32(h, line.voice.0);
            h = fnv_bytes(h, line.text.as_bytes());
        }
    }
    h
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BaseTier {
    Broadcast,
    Quote,
    Live,
}

#[inline]
fn classify_base_tier(act: SpeechAct) -> BaseTier {
    match act {
        SpeechAct::NewsHeadline { .. } => BaseTier::Broadcast,
        SpeechAct::MemeQuote { .. } | SpeechAct::SmallTalk | SpeechAct::ReactMood => {
            BaseTier::Quote
        }
        _ => BaseTier::Live,
    }
}

fn request_priority(req: &SpeechRequest<'_>, gain: f32) -> f32 {
    let urgency = match req.line.act {
        SpeechAct::CallOutDanger { .. } => 1.45,
        SpeechAct::Accuse { .. } | SpeechAct::BreakUp => 1.25,
        SpeechAct::WarnPlaceHour { .. } => 1.15,
        SpeechAct::NewsHeadline { .. } => 0.70,
        SpeechAct::SmallTalk | SpeechAct::ReactMood => 0.85,
        _ => 1.0,
    };
    let vol_bonus = 0.15 * clamp_finite(req.line.volume, 1.0, 0.4, 1.4);
    let listener_bonus = if req.is_player_listener { 0.35 } else { 0.0 };
    let distress_bonus = 0.15 * clamp_unit(req.line.feels[3]).max(clamp_unit(req.line.feels[6]));
    (gain * (urgency + vol_bonus + listener_bonus + distress_bonus)).max(0.0)
}

#[allow(clippy::too_many_arguments)]
fn select_nonverbal_cues(
    happy: f32,
    sad: f32,
    angry: f32,
    afraid: f32,
    surprised: f32,
    pain: f32,
    fatigue: f32,
    whisper: f32,
    raw_breath: f32,
    speaking_rate: f32,
) -> (Option<&'static str>, Option<&'static str>) {
    if pain >= 0.45 {
        let suffix = (pain >= 0.75 && raw_breath >= 0.55).then_some("[cough]");
        return (Some("[sigh]"), suffix);
    }
    if afraid >= 0.45 || (surprised >= 0.65 && afraid >= 0.25) {
        return (Some("[gasp]"), None);
    }
    if happy >= 0.55 && angry < 0.30 && sad < 0.30 {
        return (Some("[laugh]"), None);
    }
    if whisper >= 0.55 {
        return (Some("[whisper]"), None);
    }
    if sad >= 0.55 {
        return (None, Some("[sigh]"));
    }
    if fatigue >= 0.55 && angry < 0.40 && speaking_rate <= 0.86 {
        return (Some("[sigh]"), None);
    }
    if raw_breath >= 0.68 {
        return (Some("[cough]"), None);
    }
    (None, None)
}

#[inline]
fn anchor_speaking_f0_hz(anchor_idx: u8) -> f32 {
    let idx = (anchor_idx as usize).min(URSULA_ANCHOR_COUNT - 1);
    let speech_midi = ANCHOR_REGISTER_MIDI[idx] - 9.0;
    440.0 * 2.0_f32.powf((speech_midi - 69.0) / 12.0)
}

#[inline]
const fn register_str(r: Register) -> &'static str {
    match r {
        Register::CloseFriend => "close_friend",
        Register::Neutral => "neutral",
        Register::Stranger => "stranger",
        Register::Distrustful => "distrustful",
        Register::Rival => "rival",
        Register::Authority => "authority",
    }
}

fn dominant_feel_bucket(feels: [f32; 7]) -> u8 {
    let mut best_idx = 0u8;
    let mut best_val = 0.25_f32;
    for (i, &v) in feels.iter().enumerate() {
        let c = clamp_unit(v);
        if c > best_val {
            best_val = c;
            best_idx = (i + 1) as u8;
        }
    }
    best_idx
}

fn trim_closing_wrappers(text: &str) -> &str {
    text.trim()
        .trim_end_matches(|c: char| matches!(c, '"' | '\'' | ')' | ']' | '}' | '\u{201D}' | '\u{2019}'))
}

fn first_word_stem(text: &str) -> String {
    let first = text
        .trim_start_matches(|c: char| !c.is_alphabetic())
        .split(|c: char| c.is_whitespace() || c == ',' || c == ';' || c == ':' || c == '-')
        .next()
        .unwrap_or("");
    let lower = first.to_ascii_lowercase();
    lower.split('\'').next().unwrap_or("").to_string()
}

fn starts_with_wh_word(text: &str) -> bool {
    matches!(
        first_word_stem(text).as_str(),
        "who" | "whom" | "whose" | "what" | "which" | "when" | "where" | "why" | "how"
    )
}

fn starts_with_command_verb(text: &str) -> bool {
    matches!(
        first_word_stem(text).as_str(),
        "stop"
            | "run"
            | "move"
            | "drop"
            | "hold"
            | "wait"
            | "come"
            | "go"
            | "back"
            | "get"
            | "leave"
            | "stay"
            | "watch"
            | "look"
            | "hide"
            | "listen"
            | "quiet"
            | "shut"
            | "open"
            | "close"
            | "give"
            | "hand"
            | "step"
            | "freeze"
            | "duck"
            | "clear"
    )
}

fn push_optional_json_str(out: &mut String, val: Option<&str>) {
    match val {
        Some(s) => {
            out.push('"');
            push_json_escaped(out, s);
            out.push('"');
        }
        None => out.push_str("null"),
    }
}

/// RFC 8259 JSON string escaping without external crates.
/// Passes valid non-ASCII UTF-8 characters verbatim and escapes control bytes `0x00..=0x1F`.
pub(crate) fn push_json_escaped(out: &mut String, s: &str) {
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
}

#[inline]
fn finite_or(v: f32, fallback: f32) -> f32 {
    if v.is_finite() { v } else { fallback }
}

#[inline]
fn clamp_finite(v: f32, fallback: f32, min: f32, max: f32) -> f32 {
    if v.is_nan() {
        fallback
    } else if v.is_infinite() {
        if v.is_sign_positive() { max } else { min }
    } else {
        v.clamp(min, max)
    }
}

#[inline]
fn clamp_unit(v: f32) -> f32 {
    clamp_finite(v, 0.0, 0.0, 1.0)
}

#[inline]
fn splitmix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn fnv1a_64(bytes: &[u8]) -> u64 {
    fnv_bytes(0xCBF2_9CE4_8422_2325, bytes)
}

#[inline]
fn fnv_bytes(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

#[inline]
fn fnv_u8(h: u64, b: u8) -> u64 {
    (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01B3)
}

#[inline]
fn fnv_u32(h: u64, v: u32) -> u64 {
    fnv_bytes(h, &v.to_le_bytes())
}

// ---- Foreplay `#937` (`people-voices`) CSV & CLI bridge (no GPL Ursula link) ----

/// Public voice roster names from Foreplay `#954` / `#937` (never private singer/product names).
pub const PUBLIC_VOICE_NAMES: [&str; 8] = [
    "laura", "owen", "marcus", "nina", "theo", "henry", "ivy", "grace",
];

/// Full-volume radius in metres matching `docs/people/voices.md` (`#937`).
pub const PEOPLE_VOICES_FULL_M: f32 = 1.5;

/// Silence radius in metres matching `docs/people/voices.md` (`#937`).
pub const PEOPLE_VOICES_MAX_M: f32 = 45.0;

/// Map any [`VoiceId`] deterministically onto one of the 8 public `#954` voice names.
#[inline]
pub fn public_voice_name(voice: VoiceId) -> &'static str {
    PUBLIC_VOICE_NAMES[(voice.0 as usize) % PUBLIC_VOICE_NAMES.len()]
}

/// Linear distance attenuation matching `docs/people/voices.md` (`1.5 m` full, `45 m` silent).
#[inline]
pub fn people_voices_gain(dist_m: f32) -> f32 {
    if !dist_m.is_finite() || dist_m <= PEOPLE_VOICES_FULL_M {
        return 1.0;
    }
    if dist_m >= PEOPLE_VOICES_MAX_M {
        return 0.0;
    }
    1.0 - (dist_m - PEOPLE_VOICES_FULL_M) / (PEOPLE_VOICES_MAX_M - PEOPLE_VOICES_FULL_M)
}

/// Lightweight deterministic English grapheme→ARPAbet mapper producing tokens strictly inside
/// `foreplay_motion::speech::timed`'s accepted alphabet (`SIL`, vowels, consonants).
fn word_to_arpabet(word: &str) -> Vec<&'static str> {
    let lower: String = word
        .chars()
        .filter(|c| c.is_ascii_alphabetic())
        .map(|c| c.to_ascii_lowercase())
        .collect();
    if lower.is_empty() {
        return Vec::new();
    }
    let bytes = lower.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if i + 1 < bytes.len() {
            let dig = &bytes[i..i + 2];
            let tok = match dig {
                b"sh" => Some("SH"),
                b"ch" => Some("CH"),
                b"th" => Some("TH"),
                b"ng" => Some("NG"),
                b"ee" | b"ea" => Some("IY"),
                b"oo" => Some("UW"),
                b"ou" | b"ow" => Some("OW"),
                b"ai" | b"ay" | b"ey" => Some("EY"),
                b"oi" | b"oy" => Some("OY"),
                b"au" | b"aw" => Some("AW"),
                b"er" | b"ir" | b"ur" => Some("ER"),
                _ => None,
            };
            if let Some(t) = tok {
                out.push(t);
                i += 2;
                continue;
            }
        }
        let tok = match bytes[i] {
            b'a' => "AE",
            b'b' => "B",
            b'c' | b'k' => "K",
            b'd' => "D",
            b'e' => "EH",
            b'f' => "F",
            b'g' => "G",
            b'h' => "HH",
            b'i' => "IH",
            b'j' => "JH",
            b'l' => "L",
            b'm' => "M",
            b'n' => "N",
            b'o' => "AA",
            b'p' => "P",
            b'q' => "K",
            b'r' => "R",
            b's' => "S",
            b't' => "T",
            b'u' => "UH",
            b'v' => "V",
            b'w' => "W",
            b'x' => "K",
            b'y' => "Y",
            b'z' => "Z",
            _ => "SIL",
        };
        if out.last().copied() != Some(tok) {
            out.push(tok);
        }
        i += 1;
    }
    out
}

/// Emit a `#937` `people-voices` compatible `sound,start_s,end_s` ARPAbet CSV timeline.
///
/// Consumed directly by `foreplay_motion::speech::timed` and `FP_VOICES` without linking Ursula.
/// Duration respects `line.pace`, and `line.slurry` gently stretches vowels vs consonants.
pub fn to_people_voices_csv(line: &SpeakLine) -> String {
    let clean = sanitize_markup_text(line.text.trim());
    let pace = if line.pace.is_finite() {
        line.pace.clamp(0.5, 2.0)
    } else {
        1.0
    };
    let slurry = clamp_unit(line.slurry);
    let mut seq: Vec<(&'static str, f32)> = Vec::new();
    seq.push(("SIL", 0.04));
    for raw_word in clean.split_whitespace() {
        let phones = word_to_arpabet(raw_word);
        for ph in phones {
            let is_vowel = matches!(
                ph,
                "AA" | "AE" | "EH" | "ER" | "IH" | "IY" | "UH" | "UW" | "AW" | "AY" | "EY" | "OW" | "OY"
            );
            let base = if is_vowel {
                0.085 * (1.0 + 0.35 * slurry)
            } else {
                0.055 * (1.0 - 0.15 * slurry)
            };
            seq.push((ph, (base / pace).clamp(0.025, 0.35)));
        }
        if raw_word.ends_with(['.', '!', '?', '—']) {
            seq.push(("SIL", (0.14 / pace).clamp(0.05, 0.40)));
        } else if raw_word.ends_with([',', ';', ':']) {
            seq.push(("SIL", (0.08 / pace).clamp(0.03, 0.25)));
        }
    }
    seq.push(("SIL", 0.05));

    let mut out = String::with_capacity(seq.len() * 20 + 20);
    out.push_str("sound,start_s,end_s\n");
    let mut t = 0.0f32;
    for (ph, dur) in seq {
        let end = t + dur;
        let _ = writeln!(out, "{ph},{t:.3},{end:.3}");
        t = end;
    }
    out
}

/// Build the exact `ursula sing ... --sounds <out_csv>` CLI argument list for `#937` offline baking
/// using strictly public `#954` voice names (zero GPL link inside Foreplay runtime crates).
pub fn to_ursula_sing_cli_args(
    line: &SpeakLine,
    flow_bin: &str,
    vocoder_bin: &str,
    out_wav: &str,
    out_csv: &str,
) -> Vec<String> {
    let voice = public_voice_name(line.voice);
    let text = sanitize_markup_text(line.text.trim());
    let words = text.split_whitespace().count().clamp(1, 32);
    let base_midi = (60 + ((line.voice.0 % 7) as i32) - 3).clamp(48, 74);
    let notes: String = (0..words)
        .map(|i| {
            let step = match i % 4 {
                0 => 0,
                1 => 2,
                2 => 0,
                _ => -1,
            };
            (base_midi + step).to_string()
        })
        .collect::<Vec<_>>()
        .join(",");
    vec![
        "sing".to_string(),
        flow_bin.to_string(),
        vocoder_bin.to_string(),
        voice.to_string(),
        text,
        notes,
        out_wav.to_string(),
        "--sounds".to_string(),
        out_csv.to_string(),
    ]
}

// ---- 4-tier `AcousticLod` + Foreplay `0..=14` timed viseme spans (`vox-eris` parity) ----

/// Four-tier acoustic distance LOD matching `vox-eris` and `#937` (`45 m` silence cutoff).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AcousticLod {
    /// `0..=8 m`: full live/cached voice + full lip/eye sync.
    Hero,
    /// `8..=22 m`: reduced/cached voice + lightweight mouth sync.
    Mid,
    /// `22..=45 m`: ambient crowd bed (no individual live stream slot consumed).
    CrowdBed,
    /// `>45 m` (or non-finite): culled silently.
    Culled,
}

/// Map listener distance in metres onto [`AcousticLod`].
#[inline]
pub fn acoustic_lod_for_distance(dist_m: f32) -> AcousticLod {
    if !dist_m.is_finite() || dist_m < 0.0 {
        return AcousticLod::Culled;
    }
    if dist_m <= 8.0 {
        AcousticLod::Hero
    } else if dist_m <= 22.0 {
        AcousticLod::Mid
    } else if dist_m <= PEOPLE_VOICES_MAX_M {
        AcousticLod::CrowdBed
    } else {
        AcousticLod::Culled
    }
}

/// Single timed Foreplay viseme span (`0..=14`, matching `foreplay-persona` & `vox-eris`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VisemeSpan {
    pub viseme: u8,
    pub start_s: f32,
    pub end_s: f32,
}

/// Map ARPAbet token (from [`to_people_voices_csv`]) onto Foreplay's 15-viseme ID (`0..=14`).
#[inline]
pub fn arpabet_token_to_viseme_id(ph: &str) -> u8 {
    match ph {
        "SIL" | "SP" | "BR" | "PAU" => 0,
        "P" | "B" | "M" => 1,
        "F" | "V" => 2,
        "TH" | "DH" => 3,
        "D" | "T" | "L" => 4,
        "K" | "G" | "NG" => 5,
        "CH" | "JH" | "SH" | "ZH" => 6,
        "S" | "Z" => 7,
        "N" => 8,
        "R" | "ER" => 9,
        "AA" | "AE" | "AW" | "AY" => 10,
        "EH" | "EY" => 11,
        "IH" | "IY" | "Y" => 12,
        "OW" | "OY" => 13,
        "UH" | "UW" | "W" => 14,
        "HH" => 10,
        _ => 0,
    }
}

/// Generate timed Foreplay `0..=14` [`VisemeSpan`] entries directly from [`to_people_voices_csv`].
pub fn to_viseme_spans(line: &SpeakLine) -> Vec<VisemeSpan> {
    let csv = to_people_voices_csv(line);
    let mut out = Vec::new();
    for row in csv.lines().skip(1) {
        let mut parts = row.split(',');
        let (Some(ph), Some(st), Some(en)) = (parts.next(), parts.next(), parts.next()) else {
            continue;
        };
        let (Ok(start_s), Ok(end_s)) = (st.parse::<f32>(), en.parse::<f32>()) else {
            continue;
        };
        if start_s.is_finite() && end_s.is_finite() && end_s > start_s {
            out.push(VisemeSpan {
                viseme: arpabet_token_to_viseme_id(ph),
                start_s,
                end_s,
            });
        }
    }
    out
}
