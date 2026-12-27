//! Emergent speech-act realizer, multi-turn [`TalkSession`], and physical eavesdropping.
//!
//! Zero LLM, zero GPU, zero heap bloat on background NPCs: [`TopicRing`] lives only on
//! active conversation pairs or speakers near the player, and every spoken [`SpeakLine`]
//! keeps its exact [`ClaimSource`] provenance tied to real [`World`] state.

use crate::inner::{Source, Twist, Word};
use crate::living::land::PlaceId;
use crate::living::life::{Act, Id, Trade};
use crate::living::story::{EventId, What, dollars};
use crate::living::voice::{
    BAD_HOUR_BINS, ClaimSource, MemeId, OutletId, Register, SpeakLine, SpeechAct, VoiceId,
};
use crate::living::world::World;

/// Deterministic SplitMix64 mixing helper (stateless, zero global RNG).
#[inline]
fn mix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn pick<'a, T>(items: &'a [T], seed: u64) -> &'a T {
    &items[(mix64(seed) as usize) % items.len()]
}

#[inline]
fn unit_signed(seed: u64) -> f32 {
    let u = ((mix64(seed) >> 40) as f32) / ((1u32 << 24) as f32);
    u * 2.0 - 1.0
}

#[inline]
fn hash_str(s: &str) -> u32 {
    let mut h: u32 = 0x811C_9DC5;
    for b in s.bytes() {
        h ^= u32::from(b);
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

/// Compact fixed-size ring tracking recent topic tags so consecutive lines never repeat.
///
/// Kept off background [`Being`](crate::living::life::Being) structs — instantiate only for
/// active speakers or player-adjacent pairs (`<= 28` bytes, `Copy`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TopicRing {
    slots: [u32; Self::CAP],
    next: u8,
    len: u8,
}

const _: () = assert!(std::mem::size_of::<TopicRing>() <= 28);

impl TopicRing {
    pub const CAP: usize = 6;

    #[inline]
    pub const fn new() -> Self {
        Self {
            slots: [0; Self::CAP],
            next: 0,
            len: 0,
        }
    }

    #[inline]
    pub fn contains(&self, tag: u32) -> bool {
        self.slots[..self.len as usize].contains(&tag)
    }

    #[inline]
    pub fn push(&mut self, tag: u32) {
        let idx = self.next as usize % Self::CAP;
        self.slots[idx] = tag;
        self.next = ((idx + 1) % Self::CAP) as u8;
        if (self.len as usize) < Self::CAP {
            self.len += 1;
        }
    }

    #[inline]
    pub fn recent(&self) -> &[u32] {
        &self.slots[..self.len as usize]
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn clear(&mut self) {
        *self = Self::new();
    }
}

/// Compute a stable compact ring tag for a `(SpeechAct, ClaimSource)` pair.
pub fn topic_tag(act: SpeechAct, source: ClaimSource) -> u32 {
    let mut z = match act {
        SpeechAct::Gossip { event, twisted } => 0x01u64 | (u64::from(event) << 8) | (u64::from(twisted) << 40),
        SpeechAct::WarnPlaceHour { place, hour_bin } => {
            0x02u64 | (u64::from(place) << 8) | (u64::from(hour_bin) << 40)
        }
        SpeechAct::AskLoan => 0x03,
        SpeechAct::PayBack => 0x04,
        SpeechAct::Accuse { about, event } => 0x05u64 | (u64::from(event) << 8) | (u64::from(about) << 40),
        SpeechAct::Deflect => 0x06,
        SpeechAct::ComplainPrice { town } => 0x07u64 | (u64::from(town) << 8),
        SpeechAct::PraisePlace { place } => 0x08u64 | (u64::from(place) << 8),
        SpeechAct::Flirt => 0x09,
        SpeechAct::BreakUp => 0x0A,
        SpeechAct::Apologize => 0x0B,
        SpeechAct::CallOutDanger { place } => 0x0Cu64 | (u64::from(place) << 8),
        SpeechAct::MemeQuote { meme, ironic } => 0x0Du64 | (u64::from(meme.0) << 8) | (u64::from(ironic) << 40),
        SpeechAct::SharePost { meme } => 0x0Eu64 | (u64::from(meme.0) << 8),
        SpeechAct::NewsHeadline { meme, outlet } => {
            0x0Fu64 | (u64::from(meme.0) << 8) | (u64::from(outlet.0) << 40)
        }
        SpeechAct::SmallTalk => 0x10,
        SpeechAct::AskAboutEvent { event } => 0x11u64 | (u64::from(event) << 8),
        SpeechAct::ReactMood => 0x12,
    };
    let src_tag = match source {
        ClaimSource::Event(e) => 0xA1u64 | (u64::from(e) << 8),
        ClaimSource::Hearsay {
            event,
            passed,
            twisted,
        } => 0xA2u64 | (u64::from(event) << 8) | (u64::from(passed) << 40) | (u64::from(twisted) << 48),
        ClaimSource::BadHour { place, hour_bin } => {
            0xA3u64 | (u64::from(place) << 8) | (u64::from(hour_bin) << 40)
        }
        ClaimSource::MarketPrice { town, price_cents } => {
            0xA4u64 | (u64::from(town) << 8) ^ (price_cents as u64).rotate_left(17)
        }
        ClaimSource::Meme(m) => 0xA5u64 | (u64::from(m.0) << 8),
        ClaimSource::PlaceState(p) => 0xA6u64 | (u64::from(p) << 8),
        ClaimSource::AmbientState => 0xA7,
    };
    z = mix64(z ^ src_tag.rotate_left(13));
    let folded = (z ^ (z >> 32)) as u32;
    if folded == 0 { 1 } else { folded }
}

/// Vocal delivery parameters derived from speaker state, feelings, register, and voice timbre.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProsodyParams {
    /// `[happy, sad, angry, afraid, disgusted, surprised, pain]`.
    pub feels: [f32; 7],
    /// Relative speech rate (`0.70` tired .. `1.35` panicked).
    pub pace: f32,
    /// Pitch shift multiplier (`0.80` .. `1.25`).
    pub pitch: f32,
    /// Articulation slur (`0.0` .. `1.0`).
    pub slurry: f32,
    /// Breathiness / stress noise (`0.0` .. `1.0`).
    pub breath: f32,
    /// Volume multiplier (`0.40` .. `1.40`).
    pub volume: f32,
}

/// External context strings passed into [`realize_line`] (e.g. from `hours` or `media`).
#[derive(Clone, Copy, Debug, Default)]
pub struct LineContext<'a> {
    pub bad_hour: Option<(PlaceId, u8)>,
    pub meme_text: Option<&'a str>,
    pub outlet_name: Option<&'a str>,
    pub recent_event_text: Option<&'a str>,
}

/// Context passed into [`pick_topic`] so emergent topics rank hearsay, warnings, memes, prices, and events.
#[derive(Clone, Copy, Debug, Default)]
pub struct TopicContext<'a> {
    pub bad_hour: Option<(PlaceId, u8)>,
    /// Optional active meme `(id, text, ironic)`.
    pub meme: Option<(MemeId, &'a str, bool)>,
    /// Optional active media outlet `(id, name)` for `NewsHeadline`.
    pub outlet: Option<(OutletId, &'a str)>,
    /// Optional explicit recent event `(id, rendered_text)`.
    pub recent_event: Option<(EventId, &'a str)>,
    /// Optional featured place (defaults to speaker's current place).
    pub place: Option<PlaceId>,
}

impl<'a> TopicContext<'a> {
    pub fn as_line_context(&self) -> LineContext<'a> {
        LineContext {
            bad_hour: self.bad_hour,
            meme_text: self.meme.map(|(_, text, _)| text),
            outlet_name: self.outlet.map(|(_, name)| name),
            recent_event_text: self.recent_event.map(|(_, text)| text),
        }
    }
}

#[inline]
fn is_valid_person(world: &World, id: Id) -> bool {
    (id as usize) < world.beings.len() && world.is_person(id)
}

#[inline]
fn is_officer(world: &World, id: Id) -> bool {
    is_valid_person(world, id)
        && world.beings[id as usize].alive
        && world
            .who(id)
            .job
            .and_then(|j| world.jobs.get(j as usize))
            .is_some_and(|j| j.trade == Trade::Officer)
}

#[inline]
fn is_boss_of(world: &World, worker: Id, other: Id) -> bool {
    if worker == other || !is_valid_person(world, worker) || !is_valid_person(world, other) {
        return false;
    }
    world
        .who(worker)
        .job
        .and_then(|j| world.jobs.get(j as usize))
        .and_then(|j| world.firm(j.place))
        .is_some_and(|f| f.boss == Some(other))
}

#[inline]
fn is_mayor(world: &World, id: Id) -> bool {
    if !is_valid_person(world, id) {
        return false;
    }
    let town = world.beings[id as usize].town as usize;
    world
        .mayors
        .get(town)
        .and_then(|m| m.as_ref())
        .is_some_and(|m| m.who == id)
}

#[inline]
fn valid_event(world: &World, event: EventId) -> bool {
    event != 0 && world.book.events[event as usize].what != What::Nothing
}

/// Derive the social [`Register`] from `speaker`'s real ties, familiarity, and authority roles.
pub fn register_between(world: &World, speaker: Id, listener: Id) -> Register {
    if !is_valid_person(world, speaker) || !is_valid_person(world, listener) {
        return Register::Stranger;
    }
    if speaker == listener {
        return Register::Neutral;
    }

    let listener_authority =
        is_officer(world, listener) || is_boss_of(world, speaker, listener) || is_mayor(world, listener);
    let speaker_on_duty_officer = is_officer(world, speaker)
        && (matches!(world.beings[speaker as usize].act, Act::Patrol | Act::Answer(_))
            || world.who(listener).record > 0);

    let Some(tie) = world.who(speaker).tie(listener) else {
        return if listener_authority || speaker_on_duty_officer {
            Register::Authority
        } else {
            Register::Stranger
        };
    };

    if tie.foes || tie.like <= -0.35 {
        return Register::Rival;
    }
    if (listener_authority || speaker_on_duty_officer)
        && !(tie.friends && tie.like > 0.60 && tie.trust > 0.65)
    {
        return Register::Authority;
    }
    if tie.known < 0.14 {
        return Register::Stranger;
    }
    if tie.trust < 0.28 || tie.like < -0.10 || tie.sore != 0 || tie.irked > 0.55 {
        return Register::Distrustful;
    }
    if tie.friends || (tie.like >= 0.45 && tie.trust >= 0.45 && tie.known >= 0.35) {
        return Register::CloseFriend;
    }
    if tie.known < 0.24 {
        return Register::Stranger;
    }
    Register::Neutral
}

/// Compute vocal prosody from Eris `Feels`, `drunk`, `tired`, `strain`, `age`, `health`,
/// social register, and deterministic per-voice timbre jitter.
pub fn prosody_for(world: &World, speaker: Id, register: Register, seed: u64) -> ProsodyParams {
    let voice = VoiceId::for_being(world.seed, speaker);
    let timbre_seed = u64::from(voice.0) ^ 0x517C_C1B7_2722_0A95;
    let timbre_pace = unit_signed(timbre_seed) * 0.04;
    let timbre_pitch = unit_signed(timbre_seed ^ 0xA24B_AED4_963E_E407) * 0.08;
    let utter_pace = unit_signed(seed ^ 0x9FB2_1C65_1E98_DF25) * 0.015;
    let utter_pitch = unit_signed(seed ^ 0xC2B2_AE3D_27D4_EB4F) * 0.015;

    let (feels_arr, drunk, tired, strain, age, health) = if is_valid_person(world, speaker) {
        let b = &world.beings[speaker as usize];
        let p = world.who(speaker);
        (
            world.feels(speaker).all(),
            p.drunk.clamp(0.0, 1.0),
            b.tired.clamp(0.0, 1.0),
            p.strain.0.clamp(0.0, 1.0),
            p.age,
            b.health.clamp(0.0, 1.0),
        )
    } else {
        ([0.0; 7], 0.0, 0.0, 0.0, 35, 1.0)
    };

    let [happy, sad, angry, afraid, disgusted, surprised, pain] = feels_arr;
    let age_pace = ((35.0 - age as f32) * 0.0012).clamp(-0.07, 0.04);
    let age_pitch = ((35.0 - age as f32) * 0.0018).clamp(-0.08, 0.06);

    let (reg_pace, reg_pitch, reg_vol) = match register {
        Register::CloseFriend => (0.03, 0.01, 0.02),
        Register::Neutral => (0.0, 0.0, 0.0),
        Register::Stranger => (-0.02, 0.01, -0.04),
        Register::Distrustful => (-0.03, -0.02, -0.14),
        Register::Rival => (0.04, 0.0, 0.12),
        Register::Authority => (-0.02, -0.03, 0.06),
    };

    let pace = (1.0
        + timbre_pace
        + utter_pace
        + age_pace
        + reg_pace
        + afraid * 0.24
        + angry * 0.14
        + surprised * 0.12
        + happy * 0.06
        - tired * 0.24
        - sad * 0.16
        - drunk * 0.14
        - pain * 0.14
        - strain * 0.08
        - (1.0 - health) * 0.12)
        .clamp(0.70, 1.35);

    let pitch = (1.0
        + timbre_pitch
        + utter_pitch
        + age_pitch
        + reg_pitch
        + afraid * 0.12
        + surprised * 0.14
        + happy * 0.05
        + angry * 0.04
        - sad * 0.07
        - tired * 0.06
        - drunk * 0.04
        - disgusted * 0.04
        - pain * 0.05)
        .clamp(0.80, 1.25);

    let slurry = (drunk * 0.78
        + (tired - 0.55).max(0.0) * 0.28
        + (1.0 - health) * 0.14
        + strain * 0.10
        + pain * 0.12)
        .clamp(0.0, 1.0);

    let breath = (0.08
        + afraid * 0.42
        + pain * 0.35
        + (1.0 - health) * 0.30
        + tired * 0.22
        + strain * 0.16
        + surprised * 0.14
        + drunk * 0.08)
        .clamp(0.0, 1.0);

    let volume = (0.95
        + reg_vol
        + angry * 0.28
        + afraid * 0.10
        + surprised * 0.12
        + happy * 0.06
        + drunk * 0.10
        - sad * 0.18
        - tired * 0.16
        - (1.0 - health) * 0.18
        - pain * 0.08)
        .clamp(0.40, 1.40);

    ProsodyParams {
        feels: feels_arr,
        pace,
        pitch,
        slurry,
        breath,
        volume,
    }
}

/// Apply tasteful, legible text cues for drunk/slurred, tired, and afraid delivery.
///
/// Preserves core nouns, numbers, and event text so grounded lines remain readable.
pub fn warp_text_for_state(
    text: &str,
    drunk: f32,
    tired: f32,
    afraid: f32,
    slurry: f32,
    seed: u64,
) -> String {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let drunk = drunk.clamp(0.0, 1.0);
    let tired = tired.clamp(0.0, 1.0);
    let afraid = afraid.clamp(0.0, 1.0);
    let slurry = slurry.clamp(0.0, 1.0);
    let mut out = trimmed.to_string();

    // Subtle drunk/slurred elisions (max 2 lexical tweaks so output stays clean and legible).
    if drunk >= 0.35 || slurry >= 0.40 {
        const SWAPS: [(&str, &str); 10] = [
            (" going to ", " gonna "),
            (" want to ", " wanna "),
            (" kind of ", " kinda "),
            (" out of ", " outta "),
            (" something ", " somethin' "),
            (" nothing ", " nothin' "),
            (" telling ", " tellin' "),
            (" talking ", " talkin' "),
            (" just ", " jush' "),
            (" this ", " thish "),
        ];
        let mut edits = 0usize;
        let limit = if drunk >= 0.65 || slurry >= 0.65 { 2 } else { 1 };
        let start = (mix64(seed ^ 0xD1B5_4A32_D192_ED03) as usize) % SWAPS.len();
        for off in 0..SWAPS.len() {
            if edits >= limit {
                break;
            }
            let (from, to) = SWAPS[(start + off) % SWAPS.len()];
            // Only apply s->sh lisp when actually quite drunk.
            if (from == " just " || from == " this ") && drunk < 0.60 {
                continue;
            }
            if let Some(pos) = out.find(from) {
                out.replace_range(pos..pos + from.len(), to);
                edits += 1;
            }
        }
        if drunk >= 0.68 {
            let tag = *pick(
                &[", y'know", ", man", " — honest", ", swear it"],
                seed ^ 0x94D0_49BB_1331_11EB,
            );
            if let Some(stripped) = out.strip_suffix(['.', '!', '?']) {
                out = format!("{stripped}{tag}...");
            } else if !out.ends_with("...") {
                out.push_str(tag);
                out.push_str("...");
            }
        }
    }

    // Afraid: breathless short break near opening word or first clause.
    if afraid >= 0.45 {
        let mut done = false;
        for opener in ["I ", "We ", "Look", "Wait", "No,", "They ", "Listen"] {
            if out.starts_with(opener) {
                let stem = opener.trim_end_matches([' ', ',']);
                if afraid >= 0.72 && (stem == "I" || stem == "We") {
                    out = format!("{stem}— {out}");
                } else {
                    out = format!("{stem} — {}", out[opener.len()..].trim_start());
                }
                done = true;
                break;
            }
        }
        if !done && let Some(pos) = out.find(", ") {
            out.replace_range(pos..pos + 2, " — ");
        }
    }

    // Tired: soft trail-off rather than crisp punctuation.
    if tired >= 0.60 {
        if let Some(stripped) = out.strip_suffix('.')
            && !stripped.ends_with("..")
        {
            out = format!("{stripped}...");
        } else if !out.ends_with("...") && !out.ends_with('?') && !out.ends_with('!') {
            out.push_str("...");
        }
    }

    out
}

fn hour_bin_phrase(bin: u8, seed: u64) -> &'static str {
    const PAIR: [[&str; 2]; BAD_HOUR_BINS] = [
        ["past midnight", "between midnight and three"],
        ["before dawn", "between three and six"],
        ["early morning", "between six and nine"],
        ["late morning", "between nine and noon"],
        ["midday", "between noon and three"],
        ["late afternoon", "between three and six"],
        ["after dusk", "between six and nine at night"],
        ["late at night", "between nine and midnight"],
    ];
    let b = (bin as usize).min(BAD_HOUR_BINS - 1);
    PAIR[b][(mix64(seed) as usize) & 1]
}

fn lowercase_first(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        Some(c) if c.is_ascii_uppercase() => {
            // Keep proper names capitalized in world.say sentences — caller picks case intentionally.
            format!("{}{}", c.to_ascii_lowercase(), chars.as_str())
        }
        _ => s.to_string(),
    }
}

fn event_clause(world: &World, event: EventId, ctx: &LineContext<'_>) -> Option<String> {
    if let Some(s) = ctx.recent_event_text.filter(|t| !t.trim().is_empty()) {
        return Some(s.trim().trim_end_matches('.').to_string());
    }
    if valid_event(world, event) {
        let s = world.say(event);
        if !s.is_empty() {
            return Some(s.trim_end_matches('.').to_string());
        }
    }
    None
}

fn register_opening(register: Register, seed: u64) -> &'static str {
    match register {
        Register::CloseFriend => *pick(
            &[
                "Hey, real quick —",
                "Between us,",
                "Man, listen —",
                "You won't believe this:",
                "No kidding,",
                "Wait till you hear:",
            ],
            seed,
        ),
        Register::Neutral => *pick(
            &[
                "So,",
                "Thing is,",
                "Just so you know,",
                "By the way,",
                "Turns out,",
                "Funny enough,",
            ],
            seed,
        ),
        Register::Stranger => *pick(
            &[
                "Excuse me,",
                "Sorry to bother you,",
                "I don't mean to pry, but",
                "Pardon me —",
                "Just passing along,",
                "Not to keep you, but",
            ],
            seed,
        ),
        Register::Distrustful => *pick(
            &[
                "Look,",
                "Don't ask me why, but",
                "I'll only say this once:",
                "Take it however you want:",
                "Not that you'd trust me, but",
                "Watch yourself —",
            ],
            seed,
        ),
        Register::Rival => *pick(
            &[
                "Oh, spare me —",
                "Listen here,",
                "Don't act surprised:",
                "Let's cut the act:",
                "Funny seeing you, because",
                "Read the room —",
            ],
            seed,
        ),
        Register::Authority => *pick(
            &[
                "For the record,",
                "I should report,",
                "With respect,",
                "To be straight with you,",
                "You ought to know,",
                "Just keeping you informed:",
            ],
            seed,
        ),
    }
}

fn register_closing(register: Register, seed: u64) -> &'static str {
    match register {
        Register::CloseFriend => *pick(
            &[
                "you know how it goes.",
                "just keep it under your hat.",
                "we'll laugh about it later.",
                "don't say I didn't warn you.",
                "wild week, huh.",
                "glad I caught you.",
            ],
            seed,
        ),
        Register::Neutral => *pick(
            &[
                "that's how it stands.",
                "make of it what you will.",
                "figures, doesn't it.",
                "hard to miss lately.",
                "worth keeping in mind.",
                "just thought I'd mention it.",
            ],
            seed,
        ),
        Register::Stranger => *pick(
            &[
                "if that helps any.",
                "hope I'm not wrong about that.",
                "anyway, have a good one.",
                "safe travels.",
                "just something I picked up.",
                "do what you think is best.",
            ],
            seed,
        ),
        Register::Distrustful => *pick(
            &[
                "don't drag my name into it.",
                "leave me out of the rest.",
                "you didn't hear it from me.",
                "keep your distance if you're smart.",
                "believe it or don't.",
                "I'm done talking about it.",
            ],
            seed,
        ),
        Register::Rival => *pick(
            &[
                "try spinning that one.",
                "remember I said it first.",
                "not like you'd admit it.",
                "sleep on that.",
                "don't push your luck.",
                "we're not even close to done.",
            ],
            seed,
        ),
        Register::Authority => *pick(
            &[
                "figured that belongs on your radar.",
                "let me know if you need more.",
                "that's everything I have.",
                "I'll stay clear until it settles.",
                "no trouble from me.",
                "appreciate your time.",
            ],
            seed,
        ),
    }
}

fn core_phrase(
    world: &World,
    speaker: Id,
    listener: Option<Id>,
    act: SpeechAct,
    register: Register,
    source: ClaimSource,
    ctx: &LineContext<'_>,
    seed: u64,
) -> String {
    let listener_name = listener
        .filter(|&l| (l as usize) < world.beings.len())
        .map(|l| world.name(l))
        .unwrap_or_else(|| "friend".to_string());
    let here_name = if (speaker as usize) < world.beings.len() {
        let p = world.place_name(Some(world.beings[speaker as usize].at));
        if p.is_empty() { "town".to_string() } else { p }
    } else {
        "town".to_string()
    };
    let town_idx = if (speaker as usize) < world.beings.len() {
        world.beings[speaker as usize].town
    } else {
        0
    };
    let town_name = world
        .land
        .towns
        .get(town_idx as usize)
        .map(|t| t.name.as_str())
        .unwrap_or("town");

    let reg_idx = match register {
        Register::CloseFriend => 0,
        Register::Neutral => 1,
        Register::Stranger => 2,
        Register::Distrustful => 3,
        Register::Rival => 4,
        Register::Authority => 5,
    };

    match act {
        SpeechAct::Gossip { event, twisted } => {
            let base = event_clause(world, event, ctx)
                .unwrap_or_else(|| "something stirred down the street".to_string());
            let hearsay_word = is_valid_person(world, speaker)
                .then(|| world.who(speaker).hearsay.knows(event).copied())
                .flatten();
            let ev_actor = valid_event(world, event).then(|| {
                let e = world.book.events[event as usize];
                e.what.judged(e.who, e.other).map_or(e.who, |(a, _)| a)
            });
            let blamed_name = hearsay_word
                .filter(|w| twisted && ev_actor.is_some_and(|real| w.about != real))
                .map(|w| world.name(w.about));
            let passed = match source {
                ClaimSource::Hearsay { passed, .. } => passed,
                _ => hearsay_word.map_or(0, |w| w.passed),
            };
            if let Some(blamed) = blamed_name {
                let variants = [
                    format!("word is {blamed} was really behind it — {base}"),
                    format!("half the block swears {blamed} did it, though the tale says {base}"),
                    format!("people are pinning it on {blamed} now ({base})"),
                    format!("I heard {blamed} got the blame after {base}"),
                ];
                let _ = (reg_idx, passed);
                return pick(&variants, seed).clone();
            }
            if twisted {
                let verbs = [
                    [
                        format!("it got way bigger than folks think — {base}"),
                        format!("every retelling makes it worse: {base}"),
                        format!("swear they doubled the drama around {base}"),
                    ],
                    [
                        format!("the story's grown legs since {base}"),
                        format!("people keep exaggerating how {base}"),
                        format!("heard a wilder version of this: {base}"),
                    ],
                    [
                        format!("folks are saying it was far worse — {base}"),
                        format!("take the details lightly, but {base}"),
                        format!("rumor's already stretching it: {base}"),
                    ],
                    [
                        format!("everybody's twisting the story — {base}"),
                        format!("don't buy the loud version: {base}"),
                        format!("the rumor mill chewed up {base}"),
                    ],
                    [
                        format!("nice try spinning it, word says {base}"),
                        format!("story sounds uglier every hour: {base}"),
                        format!("even warped twice, {base}"),
                    ],
                    [
                        format!("accounts keep shifting, originally {base}"),
                        format!("unverified version going around: {base}"),
                        format!("reports are blown up past {base}"),
                    ],
                ];
                return pick(&verbs[reg_idx], seed).clone();
            }
            let frames = [
                [
                    format!("I just heard {base}"),
                    format!("did you catch that {base}"),
                    format!("word came through that {base}"),
                ],
                [
                    format!("people are talking about how {base}"),
                    format!("I heard {base}"),
                    format!("apparently {base}"),
                ],
                [
                    format!("word around {town_name} is {base}"),
                    format!("someone mentioned that {base}"),
                    format!("I picked up that {base}"),
                ],
                [
                    format!("keep it quiet, {base}"),
                    format!("saw enough to believe {base}"),
                    format!("not just chatter — {base}"),
                ],
                [
                    format!("funny how nobody's shocked that {base}"),
                    format!("even your side knows {base}"),
                    format!("no hiding that {base}"),
                ],
                [
                    format!("witnesses mentioned {base}"),
                    format!("I heard a report that {base}"),
                    format!("it's going around that {base}"),
                ],
            ];
            let _ = passed;
            pick(&frames[reg_idx], seed).clone()
        }
        SpeechAct::WarnPlaceHour { place, hour_bin } => {
            let pname = world.place_name(Some(place));
            let pname = if pname.is_empty() { here_name } else { pname };
            let when = hour_bin_phrase(hour_bin, seed ^ 0x33);
            let frames = [
                [
                    format!("steer clear of {pname} {when}"),
                    format!("don't cut through {pname} {when}"),
                    format!("seriously, skip {pname} {when}"),
                ],
                [
                    format!("I'd avoid {pname} {when}"),
                    format!("{pname} gets rough {when}"),
                    format!("bad stretch to visit {pname}: {when}"),
                ],
                [
                    format!("be careful near {pname} {when}"),
                    format!("folks usually avoid {pname} {when}"),
                    format!("you might skip {pname} {when}"),
                ],
                [
                    format!("only fools linger at {pname} {when}"),
                    format!("stay away from {pname} {when}"),
                    format!("trouble waits at {pname} {when}"),
                ],
                [
                    format!("go ahead and try {pname} {when} if you're brave"),
                    format!("even you won't like {pname} {when}"),
                    format!("I dare you to stroll {pname} {when}"),
                ],
                [
                    format!("there's been trouble at {pname} {when}"),
                    format!("might want eyes on {pname} {when}"),
                    format!("{pname} hasn't felt safe {when}"),
                ],
            ];
            pick(&frames[reg_idx], seed).clone()
        }
        SpeechAct::AskLoan => {
            let frames = [
                [
                    "could you spot me a few bucks till Friday?",
                    "I'm tapped out — any chance of a small loan?",
                    "hate asking, buddy, but can you float me till payday?",
                ],
                [
                    "could I borrow enough for groceries until payday?",
                    "I'm a bit short this week — able to lend a little?",
                    "would you be willing to front me a small loan?",
                ],
                [
                    "I know we barely know each other, but I'm short on cash",
                    "it's awkward asking, though could you spare a small loan?",
                    "any chance of help bridging rent this week?",
                ],
                [
                    "I wouldn't ask if I had another option — need a small loan",
                    "front me enough to get by and I'll pay every cent",
                    "name your terms, I just need a little cash right now",
                ],
                [
                    "yeah, laugh it up — I still need you to float me a little",
                    "call it a truce for a week and lend me some cash",
                    "don't gloat, just tell me if you can spot me or not",
                ],
                [
                    "I'm running behind on bills and asking for a short loan",
                    "strictly temporary — I'd log every dollar owed",
                    "is there any way to cover a small emergency loan?",
                ],
            ];
            (*pick(&frames[reg_idx], seed)).to_string()
        }
        SpeechAct::PayBack => {
            let owed = if is_valid_person(world, speaker) {
                listener
                    .and_then(|l| world.who(speaker).tie(l))
                    .map_or(0, |t| t.owes)
            } else {
                0
            };
            let amt = if owed > 0 {
                dollars(owed)
            } else {
                "what I owe".to_string()
            };
            let frames = [
                [
                    format!("here's {amt} — I didn't forget you"),
                    format!("finally square! Here's {amt}"),
                    format!("putting {amt} right back in your hand"),
                ],
                [
                    format!("I brought {amt} to settle up"),
                    format!("here's {amt}, as promised"),
                    format!("wanted to pay back {amt} today"),
                ],
                [
                    format!("I'm here to return {amt} with thanks"),
                    format!("making good on {amt} right away"),
                    format!("wanted to clear {amt} before it slipped"),
                ],
                [
                    format!("count it — {amt}, we're even"),
                    format!("here's {amt}; don't say I stiff people"),
                    format!("take {amt} and cross my name off"),
                ],
                [
                    format!("here's your precious {amt} — choke on the relief"),
                    format!("settled: {amt}, so quit holding it over me"),
                    format!("{amt}, right there, now stop talking about it"),
                ],
                [
                    format!("repaying {amt} in full, on the books"),
                    format!("here is {amt} to close out the balance"),
                    format!("settling the {amt} debt cleanly"),
                ],
            ];
            pick(&frames[reg_idx], seed).clone()
        }
        SpeechAct::Accuse { about, event } => {
            let accused = if (about as usize) < world.beings.len() {
                world.name(about)
            } else {
                "someone".to_string()
            };
            let detail = event_clause(world, event, ctx)
                .unwrap_or_else(|| "what happened back there".to_string());
            let frames = [
                [
                    format!("I hate saying it, but {accused} caused it: {detail}"),
                    format!("tell me honestly — wasn't {accused} behind {detail}"),
                    format!("we can't cover for {accused} after {detail}"),
                ],
                [
                    format!("it looks like {accused} is to blame for {detail}"),
                    format!("I think {accused} did it — {detail}"),
                    format!("everything points at {accused}: {detail}"),
                ],
                [
                    format!("folks say {accused} was responsible when {detail}"),
                    format!("my bet's on {accused} over {detail}"),
                    format!("I'd look straight at {accused}: {detail}"),
                ],
                [
                    format!("I know it was {accused} — {detail}"),
                    format!("stop dodging, {accused} set up {detail}"),
                    format!("you can't wash {accused} clean of {detail}"),
                ],
                [
                    format!("quit playing innocent, {accused} owns {detail}"),
                    format!("{accused} did it and everybody sees {detail}"),
                    format!("put it on {accused}'s head: {detail}"),
                ],
                [
                    format!("I'm naming {accused} regarding {detail}"),
                    format!("you need to look at {accused} for {detail}"),
                    format!("the evidence points straight at {accused}: {detail}"),
                ],
            ];
            pick(&frames[reg_idx], seed).clone()
        }
        SpeechAct::Deflect => {
            let frames = [
                [
                    "eh, let's not get stuck on that right now",
                    "honestly I barely noticed any of it",
                    "nah, you're barking up the wrong tree",
                ],
                [
                    "I wouldn't know much about that",
                    "hard to say — I wasn't paying attention",
                    "could be anyone, really",
                ],
                [
                    "I just keep to myself around here",
                    "I'm probably the wrong person to ask",
                    "can't help you there, sorry",
                ],
                [
                    "why are you grilling me about it?",
                    "nothing to do with me, drop it",
                    "I wasn't even near there",
                ],
                [
                    "yeah, sure, blame the easiest face in sight",
                    "find someone else to pin your guesses on",
                    "nice reach — got anything real?",
                ],
                [
                    "I have nothing to add on that matter",
                    "I wasn't present and can't speak to it",
                    "no comment — I stayed out of it",
                ],
            ];
            (*pick(&frames[reg_idx], seed)).to_string()
        }
        SpeechAct::ComplainPrice { town } => {
            let (tname, food_c, ratio) = if let Some(m) = world.markets.get(town as usize) {
                let tn = world
                    .land
                    .towns
                    .get(town as usize)
                    .map(|t| t.name.as_str())
                    .unwrap_or(town_name);
                let cents = match source {
                    ClaimSource::MarketPrice { price_cents, .. } => price_cents,
                    _ => world.food_price(town),
                };
                (tn, cents, m.price)
            } else {
                (town_name, 0, 1.0)
            };
            let price_s = dollars(food_c);
            let tone_adj = if ratio >= 1.5 {
                "highway robbery"
            } else if ratio >= 1.15 {
                "climbing too fast"
            } else {
                "harder to stretch"
            };
            let frames = [
                [
                    format!("groceries in {tname} are {price_s} a meal now — {tone_adj}"),
                    format!("I paid {price_s} in {tname} and nearly choked"),
                    format!("can't believe {tname} wants {price_s} for basic food"),
                ],
                [
                    format!("food in {tname} is up to {price_s} now ({tone_adj})"),
                    format!("{price_s} for groceries in {tname} is getting steep"),
                    format!("prices in {tname} hit {price_s} a meal today"),
                ],
                [
                    format!("haven't prices in {tname} jumped to {price_s}?"),
                    format!("seems food in {tname} costs {price_s} lately"),
                    format!("even basic groceries in {tname} run {price_s}"),
                ],
                [
                    format!("{tname} gouges us at {price_s} a pop"),
                    format!("{price_s} in {tname} — somebody's pocketing the rest"),
                    format!("getting fleeced for {price_s} at the {tname} shelves"),
                ],
                [
                    format!("bet you don't sweat {price_s} groceries in {tname}"),
                    format!("{price_s} in {tname} is fine for your kind, not mine"),
                    format!("still defending {price_s} food prices in {tname}?"),
                ],
                [
                    format!("residents in {tname} are paying {price_s} for food now"),
                    format!("{price_s} per meal in {tname} is squeezing households"),
                    format!("market rate in {tname} hit {price_s} — people notice"),
                ],
            ];
            pick(&frames[reg_idx], seed).clone()
        }
        SpeechAct::PraisePlace { place } => {
            let pname = world.place_name(Some(place));
            let pname = if pname.is_empty() { here_name } else { pname };
            let frames = [
                [
                    format!("{pname} never lets me down"),
                    format!("honestly love hanging around {pname}"),
                    format!("{pname} is the best spot in {town_name}"),
                ],
                [
                    format!("{pname} has been pleasant lately"),
                    format!("I always enjoy dropping by {pname}"),
                    format!("{pname} is looking good this week"),
                ],
                [
                    format!("if you haven't stopped at {pname}, it's worth a look"),
                    format!("{pname} is pretty welcoming"),
                    format!("people seem happy around {pname}"),
                ],
                [
                    format!("{pname} is one of the few spots I still trust"),
                    format!("at least {pname} hasn't turned sour yet"),
                    format!("I stick to {pname} — fewer headaches"),
                ],
                [
                    format!("{pname} is actually decent, don't ruin it"),
                    format!("surprising you didn't scare folks off {pname}"),
                    format!("{pname} stays quiet when you're not around"),
                ],
                [
                    format!("{pname} has been calm and orderly lately"),
                    format!("good crowd keeping {pname} clean"),
                    format!("no complaints about {pname} on my end"),
                ],
            ];
            pick(&frames[reg_idx], seed).clone()
        }
        SpeechAct::Flirt => {
            let frames = [
                [
                    format!("always makes my day running into you, {listener_name}"),
                    "keep smiling like that and I'll forget where I'm headed".to_string(),
                    "we ought to grab a real drink just the two of us".to_string(),
                ],
                [
                    "you're pretty easy to talk to, you know".to_string(),
                    format!("didn't expect to feel this cheerful seeing {listener_name}"),
                    "care to linger a few more minutes?".to_string(),
                ],
                [
                    "I don't usually stop strangers, yet here I am".to_string(),
                    "nice voice — you live right around here?".to_string(),
                    "guess I picked the right street today".to_string(),
                ],
                [
                    "you're trouble, aren't you — still kind of charming".to_string(),
                    "not sure I should trust that grin, but it works".to_string(),
                    "funny how I stop scowling when you walk up".to_string(),
                ],
                [
                    "hate admitting it, but you clean up dangerously well".to_string(),
                    "stop staring like that unless you mean it".to_string(),
                    "we'd either wreck this room or kiss in it".to_string(),
                ],
                [
                    "hope I'm not distracting you from your post".to_string(),
                    "you carry that uniform a little too well".to_string(),
                    "off the clock, I'd love to buy you coffee".to_string(),
                ],
            ];
            pick(&frames[reg_idx], seed).clone()
        }
        SpeechAct::BreakUp => {
            let frames = [
                [
                    "I still care about you, but we can't keep doing this",
                    "we've stretched this past breaking — I need to let go",
                    "I'm sorry, I just don't have it in me to stay together",
                ],
                [
                    "this isn't working for either of us anymore",
                    "I think it's time we went our separate ways",
                    "we tried, and it's better to stop cleanly now",
                ],
                [
                    "I have to be honest — I can't keep seeing you",
                    "we're pulling in opposite directions, so I'm stepping back",
                    "better we call it off before it gets colder",
                ],
                [
                    "I can't trust where this is going, so we're done",
                    "there's nothing left to hold onto between us",
                    "I'm done pretending this feels right",
                ],
                [
                    "save the speech — we're finished",
                    "I should've walked away weeks ago, so I'm doing it now",
                    "pack your excuses, I'm out",
                ],
                [
                    "to be plain and fair, I'm ending our relationship",
                    "I want a clean break with no lingering drama",
                    "we should part ways properly starting today",
                ],
            ];
            (*pick(&frames[reg_idx], seed)).to_string()
        }
        SpeechAct::Apologize => {
            let frames = [
                [
                    "I messed up bad, and I'm really sorry",
                    "I owe you a real apology — I let you down",
                    "my fault completely, forgive me if you can",
                ],
                [
                    "I'm sorry about how I handled that",
                    "I wanted to say I regret my part in it",
                    "that wasn't fair of me, and I apologize",
                ],
                [
                    "sorry for getting off on the wrong foot",
                    "I apologize — I didn't mean to cause trouble",
                    "my mistake, sorry to put you out",
                ],
                [
                    "I know words are cheap, still — I'm sorry",
                    "I crossed a line and I own it",
                    "you don't have to forgive me yet, just hear I'm sorry",
                ],
                [
                    "yeah, fine — I went too far and I'm sorry",
                    "don't frame this, I screwed up and I'm saying sorry",
                    "credit where due, I was wrong that time",
                ],
                [
                    "I take full responsibility and apologize",
                    "my conduct was out of line; it won't happen again",
                    "I'm offering a plain apology for the incident",
                ],
            ];
            (*pick(&frames[reg_idx], seed)).to_string()
        }
        SpeechAct::CallOutDanger { place } => {
            let pname = world.place_name(Some(place));
            let pname = if pname.is_empty() { here_name } else { pname };
            let frames = [
                [
                    format!("heads up — something's wrong at {pname}, stay close"),
                    format!("don't walk alone near {pname} right now!"),
                    format!("get back from {pname}, it's not safe"),
                ],
                [
                    format!("watch out around {pname}, there's danger there"),
                    format!("better move away from {pname} for now"),
                    format!("keep your guard up near {pname}"),
                ],
                [
                    format!("warning you, {pname} looks risky right now"),
                    format!("stay clear of {pname} if you can"),
                    format!("I just saw trouble brewing at {pname}"),
                ],
                [
                    format!("don't set foot in {pname} unless you want a fight"),
                    format!("{pname}'s a trap right now"),
                    format!("turn around before {pname}"),
                ],
                [
                    format!("even you don't want what's waiting at {pname}"),
                    format!("run straight into {pname} if you've got a death wish"),
                    format!("{pname}'s heating up — move"),
                ],
                [
                    format!("alert — there's active danger near {pname}"),
                    format!("clear the area around {pname} immediately"),
                    format!("do not enter {pname} until it's cleared"),
                ],
            ];
            pick(&frames[reg_idx], seed).clone()
        }
        SpeechAct::MemeQuote { meme, ironic } => {
            let fallback = format!("that trend #{}", meme.0);
            let quote = ctx
                .meme_text
                .filter(|t| !t.trim().is_empty())
                .unwrap_or(&fallback);
            if ironic {
                let frames = [
                    [
                        format!("oh sure, \"{quote}\" — peak wisdom"),
                        format!("yeah, because \"{quote}\" fixed everything"),
                        format!("cue the violin: \"{quote}\""),
                    ],
                    [
                        format!("everybody's chanting \"{quote}\" like it's clever"),
                        format!("\"{quote}\" — heard that ten times already"),
                        format!("funny how people still parrot \"{quote}\""),
                    ],
                    [
                        format!("suppose everyone's saying \"{quote}\" ironically now"),
                        format!("ah yes, the old \"{quote}\" line"),
                        format!("\"{quote}\", as the feed insists"),
                    ],
                    [
                        format!("spare me the \"{quote}\" nonsense"),
                        format!("only sheep keep repeating \"{quote}\""),
                        format!("sick of hearing \"{quote}\" plastered everywhere"),
                    ],
                    [
                        format!("fitting that you'd buy into \"{quote}\""),
                        format!("\"{quote}\" — right up your alley"),
                        format!("laughable hearing \"{quote}\" out loud"),
                    ],
                    [
                        format!("even the station kept pushing \"{quote}\""),
                        format!("that \"{quote}\" slogan's wearing thin"),
                        format!("seems \"{quote}\" is all anyone quotes now"),
                    ],
                ];
                pick(&frames[reg_idx], seed).clone()
            } else {
                let frames = [
                    [
                        format!("honestly? \"{quote}\""),
                        format!("can't stop saying it: \"{quote}\""),
                        format!("all day in my head — \"{quote}\""),
                    ],
                    [
                        format!("like people keep saying, \"{quote}\""),
                        format!("\"{quote}\" sums up this week"),
                        format!("fits right now: \"{quote}\""),
                    ],
                    [
                        format!("have you heard \"{quote}\" going around?"),
                        format!("folks in {town_name} love \"{quote}\""),
                        format!("guess the phrase of the week is \"{quote}\""),
                    ],
                    [
                        format!("hate admitting it, \"{quote}\" hits home"),
                        format!("\"{quote}\" — weirdly true"),
                        format!("even I muttered \"{quote}\" today"),
                    ],
                    [
                        format!("yeah, well, \"{quote}\" — deal with it"),
                        format!("\"{quote}\", end of story"),
                        format!("say what you want, \"{quote}\""),
                    ],
                    [
                        format!("people around here keep quoting \"{quote}\""),
                        format!("\"{quote}\" is everywhere on the block"),
                        format!("catchy line going around: \"{quote}\""),
                    ],
                ];
                pick(&frames[reg_idx], seed).clone()
            }
        }
        SpeechAct::SharePost { meme } => {
            let fallback = format!("clip #{}", meme.0);
            let txt = ctx
                .meme_text
                .filter(|t| !t.trim().is_empty())
                .unwrap_or(&fallback);
            let frames = [
                [
                    format!("you gotta see this post — \"{txt}\""),
                    format!("sending you this one right now: \"{txt}\""),
                    format!("I'm crying laughing at \"{txt}\""),
                ],
                [
                    format!("saw a post making the rounds: \"{txt}\""),
                    format!("everyone's sharing \"{txt}\" on the feed"),
                    format!("caught \"{txt}\" scrolling earlier"),
                ],
                [
                    format!("not sure if you saw \"{txt}\" online yet"),
                    format!("there's a post blowing up locally: \"{txt}\""),
                    format!("folks kept reposting \"{txt}\""),
                ],
                [
                    format!("someone actually posted \"{txt}\" — bold move"),
                    format!("look what popped up before it gets scrubbed: \"{txt}\""),
                    format!("feed's noisy with \"{txt}\""),
                ],
                [
                    format!("half the town's laughing over \"{txt}\" — thought of you"),
                    format!("check \"{txt}\" before you embarrass yourself"),
                    format!("yeah, \"{txt}\" is already trending without you"),
                ],
                [
                    format!("there's a local post circulating: \"{txt}\""),
                    format!("heads up, \"{txt}\" is getting shared widely"),
                    format!("people are flagging \"{txt}\" on the feed"),
                ],
            ];
            pick(&frames[reg_idx], seed).clone()
        }
        SpeechAct::NewsHeadline { meme, outlet } => {
            let outlet_fb = format!("Channel {}", outlet.0);
            let oname = ctx
                .outlet_name
                .filter(|t| !t.trim().is_empty())
                .unwrap_or(&outlet_fb);
            let headline_fb = format!("bulletin #{}", meme.0);
            let head = ctx
                .meme_text
                .filter(|t| !t.trim().is_empty())
                .unwrap_or(&headline_fb);
            let frames = [
                [
                    format!("did you hear {oname}? \"{head}\""),
                    format!("{oname} won't shut up about \"{head}\""),
                    format!("catch that on {oname}? \"{head}\""),
                ],
                [
                    format!("{oname} just ran \"{head}\""),
                    format!("breaking on {oname}: \"{head}\""),
                    format!("saw {oname} lead with \"{head}\""),
                ],
                [
                    format!("according to {oname}, \"{head}\""),
                    format!("on {oname} just now: \"{head}\""),
                    format!("they announced on {oname}: \"{head}\""),
                ],
                [
                    format!("{oname} wants us swallowing \"{head}\""),
                    format!("funny timing for {oname} to run \"{head}\""),
                    format!("don't know if I buy {oname} saying \"{head}\""),
                ],
                [
                    format!("even {oname} called it: \"{head}\""),
                    format!("read {oname} and weep: \"{head}\""),
                    format!("{oname} practically wrote that for you: \"{head}\""),
                ],
                [
                    format!("{oname} broadcast \"{head}\""),
                    format!("for awareness, {oname} is reporting \"{head}\""),
                    format!("official wire from {oname}: \"{head}\""),
                ],
            ];
            pick(&frames[reg_idx], seed).clone()
        }
        SpeechAct::SmallTalk => {
            let frames = [
                [
                    format!("long day around {here_name}, huh"),
                    format!("quiet stretch in {town_name} today"),
                    format!("been ages since we caught a breather at {here_name}"),
                ],
                [
                    format!("busy day around {here_name}"),
                    format!("weather's holding steady in {town_name}"),
                    format!("another day keeping pace at {here_name}"),
                ],
                [
                    format!("nice enough day in {town_name}"),
                    format!("seems calm around {here_name}"),
                    format!("you live near {town_name} long?"),
                ],
                [
                    format!("same old noise around {here_name}"),
                    format!("too quiet at {here_name} for my taste"),
                    format!("everyone in {town_name} acts busy today"),
                ],
                [
                    format!("surprised {here_name} hasn't run out of patience for you"),
                    format!("thought {town_name} was small enough to miss you"),
                    format!("still loitering near {here_name}?"),
                ],
                [
                    format!("all quiet over by {here_name}"),
                    format!("normal foot traffic across {town_name} today"),
                    format!("nothing unusual to note at {here_name}"),
                ],
            ];
            pick(&frames[reg_idx], seed).clone()
        }
        SpeechAct::AskAboutEvent { event } => {
            let detail = event_clause(world, event, ctx)
                .unwrap_or_else(|| "what went down over there".to_string());
            let frames = [
                [
                    format!("wait, what's the real story with {detail}?"),
                    format!("you were close by — tell me about {detail}"),
                    format!("spill it, what happened when {detail}?"),
                ],
                [
                    format!("did you hear anything about {detail}?"),
                    format!("do you know more about how {detail}?"),
                    format!("I'm curious about {detail}"),
                ],
                [
                    format!("sorry, do you happen to know about {detail}?"),
                    format!("I heard mention of {detail} — is that right?"),
                    format!("could you fill me in on {detail}?"),
                ],
                [
                    format!("how much do you really know about {detail}?"),
                    format!("funny how quiet you got after {detail}"),
                    format!("give me the straight version on {detail}"),
                ],
                [
                    format!("care to explain {detail}?"),
                    format!("wonder what excuse you have for {detail}"),
                    format!("let's hear your spin on {detail}"),
                ],
                [
                    format!("what can you tell me about {detail}?"),
                    format!("I need a straight account of {detail}"),
                    format!("walk me through what you saw regarding {detail}"),
                ],
            ];
            pick(&frames[reg_idx], seed).clone()
        }
        SpeechAct::ReactMood => {
            let f = if is_valid_person(world, speaker) {
                world.feels(speaker)
            } else {
                crate::inner::Feels::CALM
            };
            let mood_word = if f.pain > 0.35 {
                "aching all over"
            } else if f.afraid > 0.35 {
                "on edge"
            } else if f.angry > 0.35 {
                "fed up"
            } else if f.sad > 0.35 {
                "worn thin"
            } else if f.disgusted > 0.35 {
                "sick of it"
            } else if f.surprised > 0.35 {
                "still rattled"
            } else if f.happy > 0.30 {
                "feeling decent for once"
            } else {
                "holding steady"
            };
            let frames = [
                [
                    format!("honestly I'm {mood_word} today"),
                    format!("no filter — I'm {mood_word}"),
                    format!("can't hide it, I'm {mood_word}"),
                ],
                [
                    format!("I've been {mood_word} lately"),
                    format!("feeling pretty {mood_word} today"),
                    format!("just {mood_word} right now"),
                ],
                [
                    format!("bit {mood_word} today, honestly"),
                    format!("long week — feeling {mood_word}"),
                    format!("sorry if I seem {mood_word}"),
                ],
                [
                    format!("if I look {mood_word}, leave it alone"),
                    format!("yeah, I'm {mood_word} — deal with it"),
                    format!("been {mood_word} since morning"),
                ],
                [
                    format!("yeah, I'm {mood_word}, and you're not helping"),
                    format!("already {mood_word} before seeing you"),
                    format!("save it, I'm {mood_word}"),
                ],
                [
                    format!("I'm {mood_word} today, just being plain"),
                    format!("rough shift — feeling {mood_word}"),
                    format!("little {mood_word}, still keeping up"),
                ],
            ];
            pick(&frames[reg_idx], seed).clone()
        }
    }
}

/// Realize a single grounded [`SpeakLine`] across all 18 [`SpeechAct`] × 6 [`Register`] combinations.
#[allow(clippy::too_many_arguments)]
pub fn realize_line(
    world: &World,
    speaker: Id,
    listener: Option<Id>,
    act: SpeechAct,
    register: Register,
    source: ClaimSource,
    ctx: &LineContext<'_>,
    seed: u64,
) -> SpeakLine {
    let prosody = prosody_for(world, speaker, register, seed);
    let act_tag = u64::from(topic_tag(act, source));
    let base_seed = seed ^ (u64::from(speaker) << 16) ^ act_tag.rotate_left(7);

    let opener = register_opening(register, base_seed ^ 0x1111_AAAA);
    let core = core_phrase(
        world,
        speaker,
        listener,
        act,
        register,
        source,
        ctx,
        base_seed ^ 0x2222_BBBB,
    );
    let closer = register_closing(register, base_seed ^ 0x3333_CCCC);

    let core_clean = core.trim();
    let core_joined = if opener.ends_with(':') || opener.ends_with('—') || opener.ends_with(',') {
        format!("{opener} {core_clean}")
    } else {
        format!("{opener} {}", lowercase_first(core_clean))
    };

    let raw = if core_joined.ends_with('?') || core_joined.ends_with('!') {
        core_joined
    } else {
        let sep = if (mix64(base_seed ^ 0x4444_DDDD) & 3) == 0 {
            " — "
        } else {
            "; "
        };
        format!("{core_joined}{sep}{closer}")
    };

    let (drunk, tired, afraid) = if is_valid_person(world, speaker) {
        let b = &world.beings[speaker as usize];
        let p = world.who(speaker);
        (p.drunk, b.tired, prosody.feels[3])
    } else {
        (0.0, 0.0, prosody.feels[3])
    };
    let text = warp_text_for_state(&raw, drunk, tired, afraid, prosody.slurry, base_seed ^ 0x5555);
    let duration_s = SpeakLine::estimate_duration_s(&text, prosody.pace);

    SpeakLine {
        speaker,
        listener,
        voice: VoiceId::for_being(world.seed, speaker),
        text,
        act,
        register,
        source,
        feels: prosody.feels,
        pace: prosody.pace,
        pitch: prosody.pitch,
        slurry: prosody.slurry,
        breath: prosody.breath,
        volume: prosody.volume,
        duration_s,
    }
}

/// Choose the highest-value real topic not already in `ring`.
///
/// Priority: unshared `Hearsay` > `bad_hour` warning > active `meme`/headline >
/// market price complaint > recent event > personal tie/place/mood/small talk.
pub fn pick_topic(
    world: &World,
    speaker: Id,
    listener: Id,
    ctx: &TopicContext<'_>,
    ring: &mut TopicRing,
    seed: u64,
) -> (SpeechAct, ClaimSource, Option<String>) {
    if !is_valid_person(world, speaker) {
        let act = SpeechAct::SmallTalk;
        let src = ClaimSource::AmbientState;
        ring.push(topic_tag(act, src));
        return (act, src, None);
    }

    let sp = world.who(speaker);
    let town = world.beings[speaker as usize].town;
    let now_f = f64::from(world.now);

    let try_push = |ring: &mut TopicRing, act: SpeechAct, src: ClaimSource| -> bool {
        let tag = topic_tag(act, src);
        if ring.contains(tag) {
            return false;
        }
        ring.push(tag);
        true
    };

    // 1. Unshared Hearsay (real world event that listener doesn't know yet).
    if is_valid_person(world, listener) {
        let known = &world.who(listener).hearsay;
        let mut best: Option<Word> = sp.hearsay.worth_telling(speaker, listener, now_f, known);
        if best.is_none() {
            // Fall back to any real hearsay item not yet in ring.
            best = sp
                .hearsay
                .list
                .iter()
                .copied()
                .filter(|w| {
                    valid_event(world, w.event) && {
                        let ev = world.book.events[w.event as usize];
                        let real_actor = ev.what.judged(ev.who, ev.other).map_or(ev.who, |(a, _)| a);
                        let twisted = w.about != real_actor;
                        let act = SpeechAct::Gossip {
                            event: w.event,
                            twisted,
                        };
                        let src = ClaimSource::Hearsay {
                            event: w.event,
                            passed: w.passed,
                            twisted,
                        };
                        !ring.contains(topic_tag(act, src))
                    }
                })
                .max_by(|a, b| a.worth.abs().total_cmp(&b.worth.abs()));
        }
        if let Some(w) = best
            && valid_event(world, w.event)
        {
            let ev = world.book.events[w.event as usize];
            let real_actor = ev.what.judged(ev.who, ev.other).map_or(ev.who, |(a, _)| a);
            let twisted = w.about != real_actor;
            let act = SpeechAct::Gossip {
                event: w.event,
                twisted,
            };
            let src = ClaimSource::Hearsay {
                event: w.event,
                passed: w.passed,
                twisted,
            };
            if try_push(ring, act, src) {
                return (act, src, Some(world.say(w.event)));
            }
        }
    }

    // 2. Bad-hour warning from context.
    if let Some((place, bin)) = ctx.bad_hour {
        let bin = bin.min((BAD_HOUR_BINS - 1) as u8);
        let act = SpeechAct::WarnPlaceHour {
            place,
            hour_bin: bin,
        };
        let src = ClaimSource::BadHour {
            place,
            hour_bin: bin,
        };
        if try_push(ring, act, src) {
            return (act, src, Some(world.place_name(Some(place))));
        }
    }

    // 3. Active meme quote / share / outlet headline.
    if let Some((meme, text, ironic)) = ctx.meme {
        let options: [(SpeechAct, ClaimSource); 3] = [
            (SpeechAct::MemeQuote { meme, ironic }, ClaimSource::Meme(meme)),
            (SpeechAct::SharePost { meme }, ClaimSource::Meme(meme)),
            match ctx.outlet {
                Some((outlet, _)) => (
                    SpeechAct::NewsHeadline { meme, outlet },
                    ClaimSource::Meme(meme),
                ),
                None => (SpeechAct::MemeQuote { meme, ironic: !ironic }, ClaimSource::Meme(meme)),
            },
        ];
        let start = (mix64(seed ^ 0x7777) as usize) % options.len();
        for off in 0..options.len() {
            let (act, src) = options[(start + off) % options.len()];
            if try_push(ring, act, src) {
                return (act, src, Some(text.to_string()));
            }
        }
    }

    // 4. Market price complaint.
    if let Some(m) = world.markets.get(town as usize)
        && m.price >= 1.05
    {
        let act = SpeechAct::ComplainPrice { town };
        let src = ClaimSource::MarketPrice {
            town,
            price_cents: world.food_price(town),
        };
        if try_push(ring, act, src) {
            return (act, src, Some(dollars(world.food_price(town))));
        }
    }

    // 5. Explicit recent event mention or real chronicle event.
    if let Some((ev, text)) = ctx.recent_event
        && valid_event(world, ev)
    {
        let act = SpeechAct::AskAboutEvent { event: ev };
        let src = ClaimSource::Event(ev);
        if try_push(ring, act, src) {
            return (act, src, Some(text.to_string()));
        }
    }

    // Scan recent real events (speaker's place, known actors, or notable town events).
    let speaker_place = world.beings[speaker as usize].at;
    let mut ranked: Vec<(u8, EventId)> = Vec::new();
    for (ev_id, e) in world.book.events.numbered().rev().take(120) {
        if e.what == What::Nothing || e.what.weight() < 1.0 {
            continue;
        }
        let tier = if e.who == speaker || e.other == Some(speaker) {
            0
        } else if e.place == Some(speaker_place) {
            1
        } else {
            2
        };
        ranked.push((tier, ev_id));
        if ranked.len() >= 24 {
            break;
        }
    }
    ranked.sort_by_key(|&(tier, id)| (tier, std::cmp::Reverse(id)));
    for (_, ev_id) in ranked {
        let e = world.book.events[ev_id as usize];
        let act = if (mix64(seed ^ u64::from(ev_id)) & 1) == 0 {
            SpeechAct::Gossip {
                event: ev_id,
                twisted: false,
            }
        } else {
            SpeechAct::AskAboutEvent { event: ev_id }
        };
        let src = ClaimSource::Event(ev_id);
        if try_push(ring, act, src) {
            return (act, src, Some(world.say(ev_id)));
        }
        // Also allow Accuse if it has a negative blame target not equal to listener/speaker.
        if let Some((about, worth)) = e.what.judged(e.who, e.other)
            && worth < -0.2
            && about != speaker
        {
            let act2 = SpeechAct::Accuse {
                about,
                event: ev_id,
            };
            if try_push(ring, act2, src) {
                return (act2, src, Some(world.say(ev_id)));
            }
        }
    }

    // 6. Personal tie / place / mood / small talk fallbacks.
    let place = ctx.place.unwrap_or(speaker_place);
    if let Some(tie) = sp.tie(listener) {
        if tie.owes > 0 {
            let act = SpeechAct::PayBack;
            let src = ClaimSource::AmbientState;
            if try_push(ring, act, src) {
                return (act, src, Some(dollars(tie.owes)));
            }
        }
        if sp.poor() > 0.72 && tie.like > 0.2 {
            let act = SpeechAct::AskLoan;
            let src = ClaimSource::AmbientState;
            if try_push(ring, act, src) {
                return (act, src, None);
            }
        }
        if tie.sore != 0 && valid_event(world, tie.sore) {
            let act = SpeechAct::Apologize;
            let src = ClaimSource::Event(tie.sore);
            if try_push(ring, act, src) {
                return (act, src, Some(world.say(tie.sore)));
            }
        }
        if tie.spark > 0.30 {
            let act = SpeechAct::Flirt;
            let src = ClaimSource::AmbientState;
            if try_push(ring, act, src) {
                return (act, src, None);
            }
        }
    }

    let fallbacks = [
        (SpeechAct::PraisePlace { place }, ClaimSource::PlaceState(place)),
        (SpeechAct::ReactMood, ClaimSource::AmbientState),
        (SpeechAct::SmallTalk, ClaimSource::AmbientState),
        (SpeechAct::Deflect, ClaimSource::AmbientState),
        (SpeechAct::ComplainPrice { town }, ClaimSource::MarketPrice {
            town,
            price_cents: world.food_price(town),
        }),
    ];
    let start = (mix64(seed ^ 0xBEEF) as usize) % fallbacks.len();
    for off in 0..fallbacks.len() {
        let (act, src) = fallbacks[(start + off) % fallbacks.len()];
        if try_push(ring, act, src) {
            let hint = match src {
                ClaimSource::PlaceState(p) => Some(world.place_name(Some(p))),
                ClaimSource::MarketPrice { price_cents, .. } => Some(dollars(price_cents)),
                _ => None,
            };
            return (act, src, hint);
        }
    }

    // Ring completely saturated with fallbacks — emit SmallTalk and rotate ring.
    let act = SpeechAct::SmallTalk;
    let src = ClaimSource::AmbientState;
    ring.push(topic_tag(act, src));
    (act, src, None)
}

/// Conversational beat inside a multi-turn [`TalkSession`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TalkBeat {
    Hook,
    Deliver,
    React,
    FollowUp,
    Exit,
}

/// Intent behind a player interruption option.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum InterruptIntent {
    AskDetails,
    Doubt,
    Agree,
    ChangeSubject,
    Leave,
}

/// Player reply option tied to the live [`TalkSession`] topic.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InterruptChoice {
    pub intent: InterruptIntent,
    pub label: String,
    pub prompt: String,
}

/// Stateful 3–6 beat two-party conversation emitting turn-taking [`SpeakLine`]s.
///
/// Tracks `lounge_turn()` as `(speaker, listener)` so body/head gaze matches
/// `foreplay-motion::lounge::Waits`.
#[derive(Clone, Debug)]
pub struct TalkSession {
    speaker_a: Id,
    speaker_b: Id,
    beats: [TalkBeat; 6],
    turns: [Id; 6],
    beat_count: u8,
    beat_idx: u8,
    topic_act: SpeechAct,
    topic_source: ClaimSource,
    topic_hint: Option<String>,
    register_ab: Register,
    register_ba: Register,
    last_speaker: Id,
    last_listener: Id,
    ring: TopicRing,
    closed: bool,
}

impl TalkSession {
    /// Start a multi-turn session with 3–6 beats (`Hook → Deliver → React → FollowUp → Exit`).
    pub fn new(
        world: &World,
        a: Id,
        b: Id,
        act: SpeechAct,
        source: ClaimSource,
        topic_hint: Option<String>,
        seed: u64,
    ) -> Self {
        let register_ab = register_between(world, a, b);
        let register_ba = register_between(world, b, a);
        let beat_count: usize = match register_ab {
            Register::Stranger | Register::Distrustful => 3 + ((mix64(seed) as usize) & 1),
            Register::Neutral | Register::Authority => 4 + ((mix64(seed) as usize) & 1),
            Register::CloseFriend | Register::Rival => 5 + ((mix64(seed) as usize) & 1),
        };
        let (beats, turns) = match beat_count {
            3 => (
                [
                    TalkBeat::Hook,
                    TalkBeat::Deliver,
                    TalkBeat::Exit,
                    TalkBeat::Exit,
                    TalkBeat::Exit,
                    TalkBeat::Exit,
                ],
                [a, a, b, b, a, b],
            ),
            4 => (
                [
                    TalkBeat::Hook,
                    TalkBeat::Deliver,
                    TalkBeat::React,
                    TalkBeat::Exit,
                    TalkBeat::Exit,
                    TalkBeat::Exit,
                ],
                [a, a, b, a, b, a],
            ),
            5 => (
                [
                    TalkBeat::Hook,
                    TalkBeat::Deliver,
                    TalkBeat::React,
                    TalkBeat::FollowUp,
                    TalkBeat::Exit,
                    TalkBeat::Exit,
                ],
                [a, a, b, a, b, a],
            ),
            _ => (
                [
                    TalkBeat::Hook,
                    TalkBeat::Deliver,
                    TalkBeat::React,
                    TalkBeat::FollowUp,
                    TalkBeat::FollowUp,
                    TalkBeat::Exit,
                ],
                [a, a, b, a, b, a],
            ),
        };
        let mut ring = TopicRing::new();
        ring.push(topic_tag(act, source));

        Self {
            speaker_a: a,
            speaker_b: b,
            beats,
            turns,
            beat_count: beat_count as u8,
            beat_idx: 0,
            topic_act: act,
            topic_source: source,
            topic_hint,
            register_ab,
            register_ba,
            last_speaker: a,
            last_listener: b,
            ring,
            closed: false,
        }
    }

    /// Convenience constructor choosing the initial topic with [`pick_topic`].
    pub fn start_auto(
        world: &World,
        a: Id,
        b: Id,
        ctx: &TopicContext<'_>,
        ring: &mut TopicRing,
        seed: u64,
    ) -> Self {
        let (act, src, hint) = pick_topic(world, a, b, ctx, ring, seed);
        Self::new(world, a, b, act, src, hint, seed ^ 0xA110_C0DE)
    }

    #[inline]
    pub fn is_done(&self) -> bool {
        self.closed || self.beat_idx >= self.beat_count
    }

    #[inline]
    pub fn beat_count(&self) -> usize {
        self.beat_count as usize
    }

    #[inline]
    pub fn current_beat(&self) -> Option<TalkBeat> {
        (!self.is_done()).then(|| self.beats[self.beat_idx as usize])
    }

    #[inline]
    pub fn current_speaker(&self) -> Id {
        if self.is_done() {
            self.last_speaker
        } else {
            self.turns[self.beat_idx as usize]
        }
    }

    /// `(speaker, listener)` gaze pair matching `foreplay-motion::lounge::Waits`:
    /// listeners orient toward the first element (current/last speaker).
    #[inline]
    pub fn lounge_turn(&self) -> (Id, Id) {
        (self.last_speaker, self.last_listener)
    }

    #[inline]
    pub fn topic_act(&self) -> SpeechAct {
        self.topic_act
    }

    #[inline]
    pub fn topic_source(&self) -> ClaimSource {
        self.topic_source
    }

    /// Emit the next turn's [`SpeakLine`], advancing the session beat and `lounge_turn`.
    pub fn next_line(
        &mut self,
        world: &World,
        ctx: &LineContext<'_>,
        seed: u64,
    ) -> Option<SpeakLine> {
        let beat = self.current_beat()?;
        let idx = self.beat_idx as usize;
        let speaker = self.turns[idx];
        let listener = if speaker == self.speaker_a {
            self.speaker_b
        } else {
            self.speaker_a
        };
        let register = if speaker == self.speaker_a {
            self.register_ab
        } else {
            self.register_ba
        };

        let (act, source) = match beat {
            TalkBeat::Hook => (SpeechAct::SmallTalk, ClaimSource::AmbientState),
            TalkBeat::Deliver => (self.topic_act, self.topic_source),
            TalkBeat::React => match self.topic_act {
                SpeechAct::Gossip { event, .. } | SpeechAct::AskAboutEvent { event }
                    if valid_event(world, event) =>
                {
                    if register == Register::Distrustful || register == Register::Rival {
                        (SpeechAct::Deflect, ClaimSource::AmbientState)
                    } else {
                        (SpeechAct::AskAboutEvent { event }, ClaimSource::Event(event))
                    }
                }
                SpeechAct::WarnPlaceHour { place, .. } | SpeechAct::CallOutDanger { place } => {
                    (SpeechAct::ReactMood, ClaimSource::PlaceState(place))
                }
                SpeechAct::Apologize => (SpeechAct::ReactMood, ClaimSource::AmbientState),
                _ => (SpeechAct::ReactMood, ClaimSource::AmbientState),
            },
            TalkBeat::FollowUp => {
                if speaker == self.speaker_a {
                    match self.topic_source {
                        ClaimSource::Event(ev) | ClaimSource::Hearsay { event: ev, .. }
                            if valid_event(world, ev) =>
                        {
                            (SpeechAct::AskAboutEvent { event: ev }, ClaimSource::Event(ev))
                        }
                        _ => (self.topic_act, self.topic_source),
                    }
                } else {
                    (SpeechAct::ReactMood, ClaimSource::AmbientState)
                }
            }
            TalkBeat::Exit => (SpeechAct::SmallTalk, ClaimSource::AmbientState),
        };

        let beat_seed = seed ^ (idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mut line = realize_line(world, speaker, Some(listener), act, register, source, ctx, beat_seed);

        // Give Hook and Exit crisp conversational framing tied to the active beat.
        match beat {
            TalkBeat::Hook => {
                let hooks: [&str; 4] = match register {
                    Register::CloseFriend => [
                        "Hey — got a minute?",
                        "Hold up, quick thing.",
                        "Glad I ran into you.",
                        "Before I forget —",
                    ],
                    Register::Authority => [
                        "Excuse me, a quick word.",
                        "One moment, if you please.",
                        "Could I ask you something?",
                        "Good time for a brief check-in?",
                    ],
                    Register::Rival => [
                        "Hold on — we need to talk.",
                        "Don't walk off yet.",
                        "We've got something to settle.",
                        "Since you're right here —",
                    ],
                    Register::Distrustful => [
                        "Keep your voice down a second.",
                        "Make this quick.",
                        "Nobody else listening, right?",
                        "Say what you mean.",
                    ],
                    Register::Stranger => [
                        "Sorry to stop you for a second.",
                        "Hey, quick question.",
                        "Mind if I catch you a moment?",
                        "Not trying to hold you up —",
                    ],
                    Register::Neutral => [
                        "Got a second?",
                        "Hey there.",
                        "Funny running into you.",
                        "Quick thought —",
                    ],
                };
                let lead = hooks[(mix64(seed ^ 0x484F_4F4B) as usize) % hooks.len()];
                line.text = format!("{lead} {}", line.text);
                line.duration_s = SpeakLine::estimate_duration_s(&line.text, line.pace);
            }
            TalkBeat::Exit => {
                let bye = match register {
                    Register::CloseFriend => "Catch you later.",
                    Register::Authority => "I'll leave you to it.",
                    Register::Rival => "We're done here.",
                    Register::Distrustful => "I'm heading off.",
                    Register::Stranger => "Take care.",
                    Register::Neutral => "See you around.",
                };
                line.text = format!("{} {bye}", line.text);
                line.duration_s = SpeakLine::estimate_duration_s(&line.text, line.pace);
            }
            _ => {}
        }

        self.ring.push(topic_tag(act, source));
        self.last_speaker = speaker;
        self.last_listener = listener;
        self.beat_idx += 1;
        if self.beat_idx >= self.beat_count {
            self.closed = true;
        }
        Some(line)
    }

    /// Steer the live session after a player chooses one of [`Self::player_interrupt_choices`].
    pub fn apply_interrupt(&mut self, intent: InterruptIntent) {
        match intent {
            InterruptIntent::Leave => {
                self.closed = true;
            }
            InterruptIntent::ChangeSubject => {
                self.topic_act = SpeechAct::SmallTalk;
                self.topic_source = ClaimSource::AmbientState;
                self.topic_hint = None;
            }
            InterruptIntent::AskDetails | InterruptIntent::Doubt | InterruptIntent::Agree => {
                if !self.is_done() && self.beat_idx + 1 < self.beat_count {
                    self.beats[(self.beat_idx) as usize] = TalkBeat::FollowUp;
                }
            }
        }
    }

    /// Topic-tied player reply choices for interrupting or steering this conversation.
    pub fn player_interrupt_choices(&self) -> Vec<InterruptChoice> {
        let about = self
            .topic_hint
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or("that");
        let short_about: String = about.chars().take(48).collect();
        let (ask_prompt, doubt_prompt, agree_prompt) = match self.topic_act {
            SpeechAct::Gossip { .. } => (
                format!("Who else saw \"{short_about}\"?"),
                "Sounds stretched — are you sure?".to_string(),
                "Yeah, that lines up with what I heard.".to_string(),
            ),
            SpeechAct::WarnPlaceHour { .. } | SpeechAct::CallOutDanger { .. } => (
                format!("What goes wrong around {short_about}?"),
                "Are you sure it's really that bad?".to_string(),
                "Good tip — I'll steer clear.".to_string(),
            ),
            SpeechAct::ComplainPrice { .. } => (
                "Which shop is still charging fair?".to_string(),
                "Didn't prices drop last week?".to_string(),
                "Tell me about it — it's brutal.".to_string(),
            ),
            SpeechAct::MemeQuote { .. }
            | SpeechAct::SharePost { .. }
            | SpeechAct::NewsHeadline { .. } => (
                "Where did you hear that first?".to_string(),
                "Sounds like hype to me.".to_string(),
                "I've been seeing it everywhere too.".to_string(),
            ),
            SpeechAct::Accuse { .. } => (
                "What proof do you actually have?".to_string(),
                "Careful blaming people without witnesses.".to_string(),
                "If that's true, someone needs to know.".to_string(),
            ),
            _ => (
                "Tell me more about that.".to_string(),
                "I'm not sure I buy that.".to_string(),
                "Fair enough, I hear you.".to_string(),
            ),
        };
        vec![
            InterruptChoice {
                intent: InterruptIntent::AskDetails,
                label: "Ask details".to_string(),
                prompt: ask_prompt,
            },
            InterruptChoice {
                intent: InterruptIntent::Doubt,
                label: "Doubt".to_string(),
                prompt: doubt_prompt,
            },
            InterruptChoice {
                intent: InterruptIntent::Agree,
                label: "Agree".to_string(),
                prompt: agree_prompt,
            },
            InterruptChoice {
                intent: InterruptIntent::ChangeSubject,
                label: "Change subject".to_string(),
                prompt: "Let's talk about something else.".to_string(),
            },
            InterruptChoice {
                intent: InterruptIntent::Leave,
                label: "Leave".to_string(),
                prompt: "I should get going. Later.".to_string(),
            },
        ]
    }
}

/// Result of physically overhearing an event-backed [`SpeakLine`].
#[derive(Clone, Debug, PartialEq)]
pub struct Overheard {
    pub listener: Id,
    pub speaker: Id,
    pub event: EventId,
    pub word: Word,
    pub twist: Twist,
    pub blamed: Option<Id>,
    pub dist_m: f32,
    pub clarity: f32,
    pub heard_text: String,
}

fn find_misheard_target(world: &World, listener: Id, speaker: Id, exclude_about: Id, seed: u64) -> Option<Id> {
    let mut candidates: Vec<Id> = Vec::new();
    let here = world.beings[listener as usize].at;
    for &id in &world.land.places[here as usize].here {
        if id != listener && id != speaker && id != exclude_about && is_valid_person(world, id) && world.beings[id as usize].alive {
            candidates.push(id);
        }
    }
    if candidates.is_empty() {
        for t in &world.who(listener).ties {
            if t.who != listener
                && t.who != speaker
                && t.who != exclude_about
                && t.known > 0.1
                && is_valid_person(world, t.who)
                && world.beings[t.who as usize].alive
            {
                candidates.push(t.who);
            }
        }
    }
    if candidates.is_empty() {
        let town = world.beings[listener as usize].town;
        for id in 0..world.beings.len() as Id {
            if id != listener
                && id != speaker
                && id != exclude_about
                && is_valid_person(world, id)
                && world.beings[id as usize].alive
                && world.beings[id as usize].town == town
            {
                candidates.push(id);
            }
        }
    }
    if candidates.is_empty() {
        None
    } else {
        Some(*pick(&candidates, seed))
    }
}

/// Physical eavesdropping with distance-based clarity and marginal-range rumor twisting.
///
/// - `< 0.55 * max_hear_m`: clean `Word` (`Twist::None`) if event-backed.
/// - `0.55..=1.0 * max_hear_m`: misheard twist (`Twist::Size` or `Twist::Blame`).
/// - `> max_hear_m` or non-event-backed line: `None`.
pub fn overhear(
    world: &World,
    listener: Id,
    line: &SpeakLine,
    dist_m: f32,
    max_hear_m: f32,
    seed: u64,
) -> Option<Overheard> {
    if !dist_m.is_finite()
        || !max_hear_m.is_finite()
        || dist_m < 0.0
        || max_hear_m <= 0.0
        || dist_m > max_hear_m
    {
        return None;
    }
    if !is_valid_person(world, listener) || !world.beings[listener as usize].alive || listener == line.speaker {
        return None;
    }

    let (event, base_passed) = match line.source {
        ClaimSource::Event(e) => (e, 0u8),
        ClaimSource::Hearsay { event, passed, .. } => (event, passed),
        _ => return None,
    };
    if !valid_event(world, event) {
        return None;
    }

    let ev = world.book.events[event as usize];
    let base_word = is_valid_person(world, line.speaker)
        .then(|| world.who(line.speaker).hearsay.knows(event).copied())
        .flatten()
        .unwrap_or_else(|| {
            let (about, worth) = ev.what.judged(ev.who, ev.other).unwrap_or_else(|| {
                let (m, t) = ev.what.felt();
                let w = if m.abs() >= t.abs() { m } else { t };
                (ev.who, if w.abs() < 0.1 { -0.35 } else { w })
            });
            Word {
                event,
                about,
                worth: worth.clamp(-1.0, 1.0),
                source: Source::Told(line.speaker),
                passed: base_passed,
                when: f64::from(world.now),
            }
        });

    let ratio = dist_m / max_hear_m;
    if ratio < 0.55 {
        let word = Word {
            source: Source::Told(line.speaker),
            passed: base_word.passed.saturating_add(1),
            ..base_word
        };
        return Some(Overheard {
            listener,
            speaker: line.speaker,
            event,
            word,
            twist: Twist::None,
            blamed: None,
            dist_m,
            clarity: (1.0 - ratio * 0.45).clamp(0.55, 1.0),
            heard_text: line.text.clone(),
        });
    }

    // Marginal distance: force mishearing through Word::retold (Twist::Blame or Twist::Size).
    let alt = find_misheard_target(world, listener, line.speaker, base_word.about, seed ^ 0xA17);
    let want_blame = (mix64(seed ^ u64::from(hash_str(&line.text))) & 1) == 0 && alt.is_some();
    let (mut word, twist) = if want_blame {
        base_word.retold(line.speaker, 0.0, 0.2, 1.0, alt)
    } else {
        // Ensure Twist::Size actually alters magnitude clearly even when worth starts at ±1.0.
        let how = if base_word.worth.abs() >= 0.9 { 0.05 } else { 0.9 };
        base_word.retold(line.speaker, 0.0, how, 1.0, None)
    };
    if twist == Twist::Size && (word.worth - base_word.worth).abs() < 0.01 {
        word.worth = (base_word.worth * 0.65).clamp(-1.0, 1.0);
    }

    let blamed = (twist == Twist::Blame).then_some(word.about);
    let words: Vec<&str> = line.text.split_whitespace().collect();
    let mut masked = String::new();
    for (i, w) in words.iter().enumerate() {
        if i > 0 {
            masked.push(' ');
        }
        if i > 0 && i + 1 < words.len() && (mix64(seed ^ (i as u64).wrapping_mul(0x9E37)) % 3 == 0) {
            masked.push_str("...");
        } else {
            masked.push_str(w);
        }
    }
    let heard_text = if let Some(b_id) = blamed {
        format!("{masked} (sounded like {})", world.name(b_id))
    } else {
        format!("{masked} (muffled)")
    };

    Some(Overheard {
        listener,
        speaker: line.speaker,
        event,
        word,
        twist,
        blamed,
        dist_m,
        clarity: (1.0 - ratio).clamp(0.05, 0.45),
        heard_text,
    })
}
