// SPDX-License-Identifier: MPL-2.0
use foreplay_eris::living::ursula_wire::{
    MAX_LIVE_STREAMS, MAX_OCCLUSION_LOWPASS_HZ, MAX_QUOTE_CACHE, MIN_OCCLUSION_LOWPASS_HZ,
    SentenceKind, SpeechAudioBudget, SpeechAudioTier, SpeechRequest, URSULA_ANCHOR_COUNT,
    UrsulaProsodyPayload, acoustic_attenuation, to_npc_markup, to_ursula_json, voice_mix,
};
use foreplay_eris::living::voice::{
    ClaimSource, MemeId, OutletId, Register, SpeakLine, SpeechAct, VoiceId,
};
use std::collections::BTreeSet;

fn make_line(speaker: u32, act: SpeechAct, text: &str) -> SpeakLine {
    SpeakLine {
        speaker,
        listener: None,
        voice: VoiceId::for_being(42, speaker),
        text: text.to_string(),
        act,
        register: Register::Neutral,
        source: ClaimSource::AmbientState,
        feels: [0.0; 7],
        pace: 1.0,
        pitch: 1.0,
        slurry: 0.0,
        breath: 0.05,
        volume: 1.0,
        duration_s: SpeakLine::estimate_duration_s(text, 1.0),
    }
}

/// Minimal zero-dep RFC 8259 syntax verifier confirming `to_ursula_json` emits strict JSON.
fn validate_json_syntax(input: &str) -> Result<(), String> {
    struct Parser<'a> {
        bytes: &'a [u8],
        pos: usize,
    }
    impl<'a> Parser<'a> {
        fn peek(&self) -> Option<u8> {
            self.bytes.get(self.pos).copied()
        }
        fn bump(&mut self) -> Option<u8> {
            let b = self.peek()?;
            self.pos += 1;
            Some(b)
        }
        fn ws(&mut self) {
            while matches!(self.peek(), Some(b' ' | b'\n' | b'\r' | b'\t')) {
                self.pos += 1;
            }
        }
        fn parse_value(&mut self) -> Result<(), String> {
            self.ws();
            match self.peek() {
                Some(b'{') => self.parse_object(),
                Some(b'[') => self.parse_array(),
                Some(b'"') => self.parse_string(),
                Some(b't') => self.expect_lit(b"true"),
                Some(b'f') => self.expect_lit(b"false"),
                Some(b'n') => self.expect_lit(b"null"),
                Some(b'-' | b'0'..=b'9') => self.parse_number(),
                other => Err(format!("unexpected byte {:?} at {}", other, self.pos)),
            }
        }
        fn expect_lit(&mut self, lit: &[u8]) -> Result<(), String> {
            if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
                self.pos += lit.len();
                Ok(())
            } else {
                Err(format!("expected literal at {}", self.pos))
            }
        }
        fn parse_string(&mut self) -> Result<(), String> {
            if self.bump() != Some(b'"') {
                return Err("expected quote".into());
            }
            while let Some(b) = self.bump() {
                match b {
                    b'"' => return Ok(()),
                    0x00..=0x1F => return Err(format!("unescaped control byte 0x{b:02x}")),
                    b'\\' => match self.bump() {
                        Some(b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') => {}
                        Some(b'u') => {
                            for _ in 0..4 {
                                let h = self.bump().ok_or("short \\u escape")?;
                                if !h.is_ascii_hexdigit() {
                                    return Err(format!("bad hex digit {h}"));
                                }
                            }
                        }
                        other => return Err(format!("bad escape {:?}", other)),
                    },
                    _ => {}
                }
            }
            Err("unterminated string".into())
        }
        fn parse_number(&mut self) -> Result<(), String> {
            if self.peek() == Some(b'-') {
                self.pos += 1;
            }
            let start = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == start {
                return Err("expected digit".into());
            }
            if self.peek() == Some(b'.') {
                self.pos += 1;
                let frac = self.pos;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
                if self.pos == frac {
                    return Err("expected fractional digit".into());
                }
            }
            Ok(())
        }
        fn parse_array(&mut self) -> Result<(), String> {
            self.pos += 1;
            self.ws();
            if self.peek() == Some(b']') {
                self.pos += 1;
                return Ok(());
            }
            loop {
                self.parse_value()?;
                self.ws();
                match self.bump() {
                    Some(b',') => continue,
                    Some(b']') => return Ok(()),
                    other => return Err(format!("array expected , or ] got {:?}", other)),
                }
            }
        }
        fn parse_object(&mut self) -> Result<(), String> {
            self.pos += 1;
            self.ws();
            if self.peek() == Some(b'}') {
                self.pos += 1;
                return Ok(());
            }
            loop {
                self.ws();
                self.parse_string()?;
                self.ws();
                if self.bump() != Some(b':') {
                    return Err(format!("expected : at {}", self.pos));
                }
                self.parse_value()?;
                self.ws();
                match self.bump() {
                    Some(b',') => continue,
                    Some(b'}') => return Ok(()),
                    other => return Err(format!("object expected , or }} got {:?}", other)),
                }
            }
        }
    }

    let mut p = Parser {
        bytes: input.as_bytes(),
        pos: 0,
    };
    p.parse_value()?;
    p.ws();
    if p.pos != p.bytes.len() {
        return Err(format!("trailing bytes at {}", p.pos));
    }
    Ok(())
}

#[test]
fn json_escaping_handles_quotes_backslashes_controls_unicode_and_nan() {
    let tricky = "Björk said: \"Watch C:\\bridge\\north\"\nline2\t\r\u{0007}—山田 café";
    let mut line = make_line(7, SpeechAct::SmallTalk, tricky);
    line.listener = Some(19);
    line.pace = f32::NAN;
    line.pitch = f32::INFINITY;
    line.breath = f32::NEG_INFINITY;
    line.feels[0] = f32::NAN;

    let payload = UrsulaProsodyPayload::from_line(&line);
    let json = to_ursula_json(&line, &payload);
    validate_json_syntax(&json).unwrap_or_else(|e| panic!("invalid JSON: {e}\n{json}"));

    assert!(json.contains("Björk"), "unicode name preserved: {json}");
    assert!(json.contains("山田 café"), "CJK/accent preserved: {json}");
    assert!(json.contains("\\\"Watch C:\\\\bridge\\\\north\\\""), "quotes/backslashes escaped");
    assert!(json.contains("\\nline2\\t\\r\\u0007"), "controls escaped");
    assert!(!json.contains("NaN") && !json.contains("inf"), "non-finite floats sanitized");
    assert!(json.contains("\"listener\":19"));
    assert!(json.contains("\"prosody\":{") && json.contains("\"telemetry\":{"));
}

#[test]
fn nonverbal_cue_routing_and_clean_calm_markup() {
    // Calm line emits zero inline tags.
    let calm = make_line(1, SpeechAct::SmallTalk, "Bread is two coins today.");
    let calm_p = UrsulaProsodyPayload::from_line(&calm);
    assert_eq!(calm_p.nonverbal_prefix, None);
    assert_eq!(calm_p.nonverbal_suffix, None);
    assert_eq!(calm_p.sentence_kind, SentenceKind::Statement);
    assert_eq!(to_npc_markup(&calm), "Bread is two coins today.");

    // Tired line emits [sigh] + [tired=...].
    let mut tired = make_line(2, SpeechAct::ReactMood, "Long shift at the mill...");
    tired.pace = 0.72;
    tired.breath = 0.35;
    tired.slurry = 0.15;
    let tired_p = UrsulaProsodyPayload::from_line(&tired);
    assert_eq!(tired_p.sentence_kind, SentenceKind::TrailOff);
    assert_eq!(tired_p.nonverbal_prefix, Some("[sigh]"));
    let tired_markup = to_npc_markup(&tired);
    assert!(tired_markup.contains("[tired=") && tired_markup.contains("[sigh]"), "{tired_markup}");

    // Afraid line emits [gasp] + [scared=...].
    let mut afraid = make_line(3, SpeechAct::CallOutDanger { place: 4 }, "Run!");
    afraid.feels[3] = 0.85;
    let afraid_p = UrsulaProsodyPayload::from_line(&afraid);
    assert_eq!(afraid_p.sentence_kind, SentenceKind::Command);
    assert_eq!(afraid_p.nonverbal_prefix, Some("[gasp]"));
    let afraid_markup = to_npc_markup(&afraid);
    assert!(afraid_markup.contains("[scared=") && afraid_markup.contains("[gasp]"), "{afraid_markup}");

    // Happy line emits [laugh] + [happy=...].
    let mut happy = make_line(4, SpeechAct::PraisePlace { place: 2 }, "Best harbor in the bay!");
    happy.feels[0] = 0.82;
    let happy_p = UrsulaProsodyPayload::from_line(&happy);
    assert_eq!(happy_p.sentence_kind, SentenceKind::Exclamation);
    assert_eq!(happy_p.nonverbal_prefix, Some("[laugh]"));
    let happy_markup = to_npc_markup(&happy);
    assert!(happy_markup.contains("[happy=") && happy_markup.contains("[laugh]"), "{happy_markup}");

    // Pain/injured line emits [sigh] + [injured=...].
    let mut injured = make_line(5, SpeechAct::ReactMood, "My ribs are cracked.");
    injured.feels[6] = 0.75;
    let injured_p = UrsulaProsodyPayload::from_line(&injured);
    assert_eq!(injured_p.nonverbal_prefix, Some("[sigh]"));
    let injured_markup = to_npc_markup(&injured);
    assert!(
        injured_markup.contains("[injured=") && injured_markup.contains("[sigh]"),
        "{injured_markup}"
    );

    // Whisper line emits [whisper] exactly once and keeps whisper > 0.75 at hushed volume.
    let mut whisper = make_line(6, SpeechAct::Deflect, "Meet me behind the chapel?");
    whisper.volume = 0.40;
    let whisper_p = UrsulaProsodyPayload::from_line(&whisper);
    assert_eq!(whisper_p.sentence_kind, SentenceKind::Question);
    assert!(whisper_p.whisper > 0.75, "got {}", whisper_p.whisper);
    assert_eq!(whisper_p.nonverbal_prefix, Some("[whisper]"));
    let whisper_markup = to_npc_markup(&whisper);
    assert_eq!(whisper_markup.matches("[whisper]").count(), 1, "{whisper_markup}");

    // Heavy winded breath routes to [cough].
    let mut cough = make_line(7, SpeechAct::SmallTalk, "Dusty road today.");
    cough.breath = 0.80;
    assert_eq!(UrsulaProsodyPayload::from_line(&cough).nonverbal_prefix, Some("[cough]"));
}

#[test]
fn speech_audio_budget_routes_20_simultaneous_speakers_with_strict_live_cap() {
    let mut budget = SpeechAudioBudget::new();

    // 4 broadcasts, 6 memes/quotes, 10 unique emergent lines (ordered worst-distance first).
    let mut lines: Vec<(SpeakLine, f32, f32)> = Vec::new();
    for i in 0..4u32 {
        lines.push((
            make_line(
                100 + i,
                SpeechAct::NewsHeadline {
                    meme: MemeId(10 + i % 2), // 2 repeated bulletins
                    outlet: OutletId(1),
                },
                if i % 2 == 0 {
                    "Market opens early at dawn."
                } else {
                    "Harbor ferry delayed by fog."
                },
            ),
            15.0 + i as f32,
            0.0,
        ));
    }
    for i in 0..6u32 {
        let mut l = make_line(
            200 + i % 2, // repeats same voice/meme for cache hits
            SpeechAct::MemeQuote {
                meme: MemeId(50 + i % 2),
                ironic: false,
            },
            if i % 2 == 0 { "Classic dock talk." } else { "Rain again, huh." },
        );
        l.voice = VoiceId(900 + (i % 2));
        lines.push((l, 4.0 + i as f32, 0.1));
    }
    // Unique lines placed at distances 30, 27, ..., 6, 3 (closest two are idx 18 & 19!).
    for i in 0..10u32 {
        let dist = 30.0 - (i as f32) * 3.0;
        let act = SpeechAct::ComplainPrice { town: 1 };
        let l = make_line(
            300 + i,
            act,
            &format!("Fish hit {} cents at pier {i}!", 400 + i * 10),
        );
        lines.push((l, dist, 0.0));
    }
    assert_eq!(lines.len(), 20);

    let reqs: Vec<SpeechRequest<'_>> = lines
        .iter()
        .map(|(l, d, occ)| SpeechRequest::new(l, *d, *occ))
        .collect();
    let routes = budget.route_frame(&reqs);
    assert_eq!(routes.len(), 20);

    // Broadcasts: all 4 are BroadcastCached, only 2 unique renders, 2 hits.
    for r in &routes[0..4] {
        assert_eq!(r.tier, SpeechAudioTier::BroadcastCached);
    }
    assert_eq!(budget.stats().broadcast_renders, 2);
    assert_eq!(budget.stats().broadcast_hits, 2);

    // Quotes: all 6 are QuoteCached, 2 misses and 4 cache hits on repeats.
    for r in &routes[4..10] {
        assert_eq!(r.tier, SpeechAudioTier::QuoteCached);
    }
    assert_eq!(budget.stats().quote_misses, 2);
    assert_eq!(budget.stats().quote_hits, 4);

    // Unique lines: strictly 2 LiveStream slots granted to the closest two speakers (3 m & 6 m).
    let live_indices: Vec<usize> = (10..20)
        .filter(|&i| routes[i].tier == SpeechAudioTier::LiveStream)
        .collect();
    let sub_indices: Vec<usize> = (10..20)
        .filter(|&i| routes[i].tier == SpeechAudioTier::SubtitleOnly)
        .collect();
    assert_eq!(live_indices.len(), MAX_LIVE_STREAMS);
    assert_eq!(live_indices, vec![18, 19]);
    assert_eq!(sub_indices.len(), 8);
    assert_eq!(budget.active_live_streams(), MAX_LIVE_STREAMS);

    // Occlusion low-pass bounds match foreplay-audio::acoustic_raytrace.
    let (open_hz, open_gain) = acoustic_attenuation(0.0, 0.0, false);
    let (wall_hz, wall_gain) = acoustic_attenuation(0.0, 1.0, true);
    assert!((open_hz - MAX_OCCLUSION_LOWPASS_HZ).abs() < 1.0);
    assert!((wall_hz - MIN_OCCLUSION_LOWPASS_HZ).abs() < 1.0);
    assert!(open_gain > wall_gain);

    // Bounded LRU ring evicts strictly at MAX_QUOTE_CACHE (64) per voice bucket.
    let v = VoiceId(777);
    for i in 0..(MAX_QUOTE_CACHE + 20) {
        let mut q = make_line(777, SpeechAct::SmallTalk, &format!("Quote #{i}"));
        q.voice = v;
        let r = budget.route(&q, 2.0, 0.0, false);
        assert_eq!(r.tier, SpeechAudioTier::QuoteCached);
    }
    assert_eq!(budget.quote_cache_len(v), MAX_QUOTE_CACHE);
    assert_eq!(budget.stats().quote_evictions, 20);

    // Incremental single-line routing also refuses to exceed MAX_LIVE_STREAMS.
    budget.begin_frame();
    let u0 = make_line(801, SpeechAct::AskLoan, "Need ten coins till Friday.");
    let u1 = make_line(802, SpeechAct::PayBack, "Here is the ten I owe.");
    let u2 = make_line(803, SpeechAct::Flirt, "Walking by the lighthouse?");
    assert_eq!(budget.route(&u0, 2.0, 0.0, false).tier, SpeechAudioTier::LiveStream);
    assert_eq!(budget.route(&u1, 3.0, 0.0, false).tier, SpeechAudioTier::LiveStream);
    assert_eq!(budget.route(&u2, 1.0, 0.0, false).tier, SpeechAudioTier::SubtitleOnly);
    assert_eq!(budget.active_live_streams(), MAX_LIVE_STREAMS);
}

#[test]
fn voice_anchor_distribution_covers_all_22_anchors_with_continuous_secondary_blend() {
    let mut primaries = BTreeSet::new();
    let mut secondaries = BTreeSet::new();
    let mut distinct_pairs_and_weights = BTreeSet::new();
    let mut min_w = f32::INFINITY;
    let mut max_w = f32::NEG_INFINITY;

    for citizen in 0..1_000u32 {
        let voice = VoiceId::for_being(2026, citizen);
        let (p, s, w) = voice_mix(voice);
        assert!((p as usize) < URSULA_ANCHOR_COUNT);
        assert!((s as usize) < URSULA_ANCHOR_COUNT);
        assert_ne!(p, s, "secondary must differ from primary for citizen {citizen}");
        assert!(w > 0.0 && w < 0.5, "weight out of range: {w}");
        min_w = min_w.min(w);
        max_w = max_w.max(w);
        primaries.insert(p);
        secondaries.insert(s);
        distinct_pairs_and_weights.insert((p, s, (w * 10_000.0) as u32));
    }

    assert_eq!(primaries.len(), URSULA_ANCHOR_COUNT, "all 22 primary anchors hit");
    assert_eq!(secondaries.len(), URSULA_ANCHOR_COUNT, "all 22 secondary anchors hit");
    assert!(distinct_pairs_and_weights.len() >= 990, "continuous blend diversity");
    assert!(min_w < 0.05 && max_w > 0.43, "blend spans range: [{min_w}, {max_w}]");
}

#[test]
fn markup_sanitizes_untrusted_tags_and_singing_delimiters() {
    let mut line = make_line(
        1,
        SpeechAct::CallOutDanger { place: 0 },
        "Watch out [whisper] ♪la la♪ <sing>boom</sing>!",
    );
    line.feels = [0.0; 7];
    let out = to_npc_markup(&line);
    assert!(!out.contains("[whisper]"), "must neutralize injected tag: {out}");
    assert!(!out.contains('♪') && !out.contains('♫'), "must strip singing notes: {out}");
    assert!(!out.contains("<sing>") && !out.contains("</sing>"), "must strip sing tags: {out}");
    assert!(out.contains("Watch out (whisper)"), "keeps readable text: {out}");
}

#[test]
fn people_voices_csv_and_cli_use_valid_arpabet_and_public_names() {
    use foreplay_eris::living::ursula_wire::{
        PUBLIC_VOICE_NAMES, people_voices_gain, to_people_voices_csv, to_ursula_sing_cli_args,
    };

    const VALID: &[&str] = &[
        "SIL", "AA", "AE", "EH", "ER", "IH", "IY", "UH", "UW", "AW", "AY", "EY", "OW", "OY", "B",
        "CH", "D", "DH", "F", "G", "HH", "JH", "K", "L", "M", "N", "NG", "P", "R", "S", "SH", "T",
        "TH", "V", "W", "Y", "Z", "ZH",
    ];
    let mut line = make_line(
        3,
        SpeechAct::SmallTalk,
        "Hello there, watch the wet road tonight.",
    );
    line.pace = 1.1;
    line.slurry = 0.25;
    let csv = to_people_voices_csv(&line);
    let mut lines = csv.lines();
    assert_eq!(lines.next(), Some("sound,start_s,end_s"));
    let mut prev_end = 0.0f32;
    let mut rows = 0usize;
    for row in lines {
        let parts: Vec<&str> = row.split(',').collect();
        assert_eq!(parts.len(), 3, "bad row: {row}");
        assert!(VALID.contains(&parts[0]), "invalid ARPAbet token: {}", parts[0]);
        let start: f32 = parts[1].parse().expect("start_s float");
        let end: f32 = parts[2].parse().expect("end_s float");
        assert!(start.is_finite() && end.is_finite() && end > start);
        assert!((start - prev_end).abs() < 0.002, "non-contiguous CSV: {start} vs {prev_end}");
        prev_end = end;
        rows += 1;
    }
    assert!(rows >= 10, "expected full phoneme schedule, got {rows}");

    assert_eq!(people_voices_gain(1.0), 1.0);
    assert_eq!(people_voices_gain(50.0), 0.0);
    let mid = people_voices_gain(23.25);
    assert!(mid > 0.45 && mid < 0.55);

    let args = to_ursula_sing_cli_args(&line, "flow.bin", "voc.bin", "out.wav", "out.csv");
    assert_eq!(args[0], "sing");
    assert!(PUBLIC_VOICE_NAMES.contains(&args[3].as_str()));
    assert_eq!(args[args.len() - 2], "--sounds");
}

#[test]
fn acoustic_lod_four_tiers_and_viseme_spans_cover_0_to_14() {
    use foreplay_eris::living::ursula_wire::{
        AcousticLod, acoustic_lod_for_distance, arpabet_token_to_viseme_id, to_viseme_spans,
    };

    assert_eq!(acoustic_lod_for_distance(0.0), AcousticLod::Hero);
    assert_eq!(acoustic_lod_for_distance(8.0), AcousticLod::Hero);
    assert_eq!(acoustic_lod_for_distance(15.0), AcousticLod::Mid);
    assert_eq!(acoustic_lod_for_distance(30.0), AcousticLod::CrowdBed);
    assert_eq!(acoustic_lod_for_distance(45.0), AcousticLod::CrowdBed);
    assert_eq!(acoustic_lod_for_distance(45.1), AcousticLod::Culled);
    assert_eq!(acoustic_lod_for_distance(f32::NAN), AcousticLod::Culled);

    let line = make_line(
        5,
        SpeechAct::SmallTalk,
        "She saw the red ship zoom past our noisy town park.",
    );
    let spans = to_viseme_spans(&line);
    assert!(spans.len() >= 10);
    let mut prev = 0.0f32;
    let mut seen = std::collections::BTreeSet::new();
    for s in &spans {
        assert!(s.viseme <= 14, "viseme out of 0..=14: {}", s.viseme);
        assert!(s.end_s > s.start_s && (s.start_s - prev).abs() < 0.002);
        prev = s.end_s;
        seen.insert(s.viseme);
    }
    assert!(seen.len() >= 6, "expected varied visemes, got {seen:?}");
    assert_eq!(arpabet_token_to_viseme_id("SIL"), 0);
    assert_eq!(arpabet_token_to_viseme_id("UW"), 14);
}
