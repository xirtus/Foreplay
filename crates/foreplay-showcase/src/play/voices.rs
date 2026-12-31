//! Lines that people in town can say or sing, from a folder of recordings.
//!
//! A line is a sound file and the times of its sounds beside it: `hello.wav`
//! (or `.ogg`) with `hello.csv`, whose rows are `sound,start_s,end_s`. Ursula
//! writes both (`ursula sing ... hello.wav --sounds hello.csv`); any other voice
//! will do. A line that is sung has `hello.sung.csv` instead. The folder is
//! named by `FP_VOICES`; without it nobody has anything to say.
//!
//! The folder can also hold a voice for each of many people ([`VoiceCast`]), as Ursula's
//! `npc_voices.py say` writes it: `voices.json` with their pitch, `lines.json` with what is said,
//! and a folder for each voice with line `n` as `n.wav` and `n.csv`.

use foreplay_audio::BandStem;
use foreplay_motion::speech::timed;
use foreplay_persona::{Delivery, NpcVoice, SpokenLine, Utterance, compute_rms_envelope, parse_sound_csv_visemes};
use std::f32::consts::TAU;
use foreplay_eris::living::lines::in_sentences;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Communicative intent for selecting recorded lines or synthesized fallback cries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpeechIntent {
    Greet,
    Hurt,
    Help,
    Warn,
    Mourn,
}

/// Sample rate for zero-asset synthesized vocalizations.
const SYNTH_RATE: f32 = 48_000.0;

/// What is heard of a line.
pub type Heard = Arc<[BandStem]>;
/// Somebody in town with a voice.
pub type Voice = NpcVoice<Heard>;

#[derive(Debug)]
struct Line {
    name: String,
    how: Delivery,
    raw_csv: String,
    rms: Vec<f32>,
    heard: Heard,
}

/// Every line there is.
#[derive(Debug, Default)]
pub struct Lines(Vec<Line>);

impl Lines {
    pub fn from_env() -> Self {
        std::env::var_os("FP_VOICES").map_or_else(Self::default, |d| Self::read(Path::new(&d)))
    }

    /// The lines in `folder`, by name. What can't be read is left out, with a word about it.
    pub fn read(folder: &Path) -> Self {
        let files = std::fs::read_dir(folder).map(|d| d.flatten().map(|f| f.path()).collect::<Vec<_>>());
        let mut lines: Vec<Line> = files
            .inspect_err(|e| eprintln!("[voices] {}: {e}", folder.display()))
            .unwrap_or_default()
            .iter()
            .filter(|p| p.extension().is_some_and(|e| e == "csv"))
            .filter_map(|p| one(p).inspect_err(|e| eprintln!("[voices] {}: {e}", p.display())).ok())
            .collect();
        lines.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| (a.how != Delivery::Sung).cmp(&(b.how != Delivery::Sung))));
        lines.dedup_by(|a, b| a.name == b.name);
        Self(lines)
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// The line of that name, for `person`.
    pub fn named(&self, name: &str, person: u64) -> Option<Utterance<Heard>> {
        self.0.iter().find(|l| l.name == name).map(|l| l.by(person))
    }

    /// The `n`th line, round and round.
    pub fn nth(&self, n: usize, person: u64) -> Option<Utterance<Heard>> {
        self.0.get(n % self.0.len().max(1)).map(|l| l.by(person))
    }

    /// Selects a line whose stem matches `intent` (e.g. `hurt*`/`ouch*`/`groan*` for `Hurt`,
    /// `help*`/`medic*` for `Help`), falling back cleanly to [`Self::nth`] for [`SpeechIntent::Greet`].
    pub fn for_intent(&self, intent: SpeechIntent, n: usize, person: u64) -> Option<Utterance<Heard>> {
        let prefixes: &[&str] = match intent {
            SpeechIntent::Greet => &["hello", "hi", "greet", "morning", "evening"],
            SpeechIntent::Hurt => &["hurt", "ouch", "groan", "pain", "agh", "cry"],
            SpeechIntent::Help => &["help", "medic", "call", "aid", "stop"],
            SpeechIntent::Warn => &["watch", "hey", "warn", "lookout", "careful"],
            SpeechIntent::Mourn => &["sorry", "mourn", "grief", "condolence"],
        };
        let matching: Vec<&Line> = self
            .0
            .iter()
            .filter(|l| {
                let lower = l.name.to_ascii_lowercase();
                prefixes.iter().any(|p| lower.starts_with(p))
            })
            .collect();
        if let Some(line) = matching.get(n % matching.len().max(1)) {
            return Some(line.by(person));
        }
        if intent == SpeechIntent::Greet {
            return self.nth(n, person);
        }
        None
    }
}

/// Breath between two sentences, seconds.
const BREATH: f32 = 0.14;

/// Voices of many people, who all can say the same sentences.
#[derive(Debug)]
pub struct VoiceCast {
    folder: PathBuf,
    /// The folder of each, and how high it speaks (Hz).
    voices: Vec<(String, f32)>,
    sentences: HashMap<String, usize>,
    /// What has been read so far, and what could not be.
    ready: HashMap<(usize, usize), Option<Line>>,
}

impl VoiceCast {
    pub fn from_env() -> Option<Self> {
        Self::read(Path::new(&std::env::var_os("FP_VOICES")?))
    }

    /// The voices in `folder`; none when it is a plain folder of lines.
    pub fn read(folder: &Path) -> Option<Self> {
        let json = |name: &str| -> Option<serde_json::Value> { serde_json::from_slice(&std::fs::read(folder.join(name)).ok()?).inspect_err(|e| eprintln!("[voices] {name}: {e}")).ok() };
        let voices = json("voices.json")?;
        let voices: Vec<_> = voices.as_array()?.iter().filter_map(|v| Some((v["slug"].as_str().filter(|s| is_plain(s))?.to_string(), v["f0_hz"].as_f64()? as f32))).collect();
        let lines = json("lines.json")?;
        let sentences = lines.as_array()?.iter().enumerate().filter_map(|(n, l)| Some((l.as_str()?.trim().to_string(), n))).collect();
        (!voices.is_empty()).then(|| Self { folder: folder.into(), voices, sentences, ready: HashMap::new() })
    }

    /// The voice nearest to `hz` that is not `taken` yet, if there is one left.
    pub fn suits(&self, hz: f32, taken: &[usize]) -> usize {
        let off = |v: usize| (self.voices[v].1.max(1.0) / hz).log2().abs();
        let all = 0..self.voices.len();
        let free = all.clone().filter(|v| !taken.contains(v)).min_by(|a, b| off(*a).total_cmp(&off(*b)));
        free.or_else(|| all.min_by(|a, b| off(*a).total_cmp(&off(*b)))).unwrap_or(0)
    }

    /// `words` in that voice, for `person`: its sentences one after the other. `None` when one of
    /// them was never recorded, because somebody's name is in it, say.
    pub fn speaks(&mut self, voice: usize, words: &str, person: u64) -> Option<Utterance<Heard>> {
        let all: Vec<usize> = in_sentences(words).map(|s| self.sentences.get(s).copied()).collect::<Option<_>>()?;
        for &n in &all {
            let file = self.folder.join(&self.voices.get(voice)?.0).join(format!("{n:02}.csv"));
            self.ready.entry((voice, n)).or_insert_with(|| one(&file).inspect_err(|e| eprintln!("[voices] {}: {e}", file.display())).ok());
        }
        let lines: Vec<&Line> = all.iter().map(|n| self.ready.get(&(voice, *n))?.as_ref()).collect::<Option<_>>()?;
        match lines[..] {
            [] => None,
            [one] => Some(one.by(person)),
            _ => Some(Line::in_a_row(&lines).by(person)),
        }
    }
}

/// The name of a folder in here, and not of one somewhere else.
fn is_plain(name: &str) -> bool {
    !name.is_empty() && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

fn hash_u64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn unit_f32(seed: u64) -> f32 {
    (hash_u64(seed) >> 40) as f32 / 16_777_216.0
}

/// Synthesizes a short, finite, damped formant-and-breath vocalization with zero disk I/O.
fn synth_formant_cry(
    person: u64,
    dur_s: f32,
    f0_start: f32,
    f0_end: f32,
    formants: [(f32, f32, f32); 3],
    breath_gain: f32,
    syllable_gap: Option<(f32, f32)>,
) -> BandStem {
    let n = ((dur_s * SYNTH_RATE).round() as usize).max(1);
    let mut samples = Vec::with_capacity(n);
    let mut phase = 0.0f32;
    let mut rng = hash_u64(person ^ 0xA5A5_5A5A_1357_2468) | 1;
    let mut breath_lp = 0.0f32;
    let mut dc_x = 0.0f32;
    let mut dc_y = 0.0f32;
    let pitch_shift = 0.82 + 0.36 * unit_f32(person.wrapping_mul(31).wrapping_add(7));
    let formant_shift = 0.92 + 0.16 * unit_f32(person.wrapping_mul(131).wrapping_add(19));

    for i in 0..n {
        let t = i as f32 / SYNTH_RATE;
        let u = (t / dur_s).clamp(0.0, 1.0);
        let f0 = (f0_start + (f0_end - f0_start) * u) * pitch_shift;
        phase = (phase + f0 / SYNTH_RATE).fract();

        // Smooth attack and exponential decay envelope with optional two-syllable dip.
        let atk = (t / 0.032).clamp(0.0, 1.0);
        let rel = ((dur_s - t) / 0.075).clamp(0.0, 1.0);
        let decay = (-2.6 * u).exp();
        let mut env = atk * atk * (3.0 - 2.0 * atk) * rel * rel * (3.0 - 2.0 * rel) * (0.28 + 0.72 * decay);
        if let Some((g0, g1)) = syllable_gap {
            if t > g0 && t < g1 {
                let mid = 0.5 * (g0 + g1);
                let half = (0.5 * (g1 - g0)).max(1e-4);
                let d = ((t - mid).abs() / half).clamp(0.0, 1.0);
                env *= 0.15 + 0.85 * d * d;
            }
        }

        // Sum bandlimited harmonics weighted by 3 vocal-tract formant resonances.
        let mut voiced = 0.0f32;
        for h in 1..=16 {
            let freq = f0 * h as f32;
            if freq >= 0.42 * SYNTH_RATE {
                break;
            }
            let mut gain = 0.0f32;
            for (fc, bw, amp) in formants {
                let fc = fc * formant_shift;
                let df = (freq - fc) / bw;
                gain += amp / (1.0 + df * df);
            }
            voiced += (gain / (h as f32).powf(0.65)) * (TAU * phase * h as f32).sin();
        }

        // Deterministic filtered aspiration noise for breathy onset/release.
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        let white = (rng >> 40) as f32 / 8_388_608.0 - 1.0;
        breath_lp += 0.14 * (white - breath_lp);
        let breath_env = ((1.0 - u) * 0.75 + 0.25) * (1.0 - (u - 0.12).abs().min(1.0) * 0.4);
        let raw = (0.24 * voiced + breath_gain * breath_lp * breath_env) * env;

        // Gentle DC blocker + soft clip so PCM stays clean and bounded.
        let y = raw - dc_x + 0.995 * dc_y;
        dc_x = raw;
        dc_y = y;
        let out = (y * 1.1).tanh() * 0.78;
        samples.push(if out.is_finite() { out } else { 0.0 });
    }
    BandStem { rate: SYNTH_RATE, samples }
}

/// Zero-asset synthesized pain cry (`hh -> aa -> sil`) with matching mouth-opening speech timeline.
pub fn pain_cry(person: u64, severe: bool) -> Utterance<Heard> {
    let dur = if severe {
        0.68 + 0.14 * unit_f32(person ^ 0x517C_C1B7)
    } else {
        0.38 + 0.10 * unit_f32(person ^ 0x517C_C1B7)
    };
    let (f0_start, f0_end) = if severe { (215.0, 128.0) } else { (185.0, 132.0) };
    // Open /aa/ vowel formants (F1 ~ 740 Hz, F2 ~ 1180 Hz, F3 ~ 2600 Hz).
    let formants = [(740.0, 110.0, 1.0), (1180.0, 150.0, 0.72), (2600.0, 260.0, 0.30)];
    let stem = synth_formant_cry(person, dur, f0_start, f0_end, formants, if severe { 0.16 } else { 0.12 }, None);
    let h_end = (dur * 0.14).clamp(0.04, 0.10);
    let a_end = (dur * 0.80).max(h_end + 0.12);
    let csv = format!("sound,start_s,end_s\nhh,0.0,{h_end:.3}\naa,{h_end:.3},{a_end:.3}\nsil,{a_end:.3},{dur:.3}\n");
    let sounds = timed(&csv).unwrap_or_default();
    Utterance {
        line: Arc::new(SpokenLine::new(&sounds, Delivery::Said, person)),
        sound: vec![stem].into(),
    }
}

/// Zero-asset synthesized urgent help/shock cry (`hh -> eh -> aa -> sil`) for witnesses.
pub fn help_cry(person: u64) -> Utterance<Heard> {
    let dur = 0.64 + 0.12 * unit_f32(person ^ 0x94D0_49BB);
    // Higher urgent projection with two-syllable contour ("Hey! Help!").
    let formants = [(620.0, 105.0, 1.0), (1560.0, 175.0, 0.78), (2650.0, 260.0, 0.34)];
    let stem = synth_formant_cry(person, dur, 225.0, 168.0, formants, 0.14, Some((dur * 0.36, dur * 0.48)));
    let h_end = 0.06;
    let e_end = dur * 0.38;
    let a_end = dur * 0.84;
    let csv = format!(
        "sound,start_s,end_s\nhh,0.0,{h_end:.3}\neh,{h_end:.3},{e_end:.3}\naa,{e_end:.3},{a_end:.3}\nsil,{a_end:.3},{dur:.3}\n"
    );
    let sounds = timed(&csv).unwrap_or_default();
    Utterance {
        line: Arc::new(SpokenLine::new(&sounds, Delivery::Said, person)),
        sound: vec![stem].into(),
    }
}

impl Line {
    /// One after the other, with a breath in between.
    fn in_a_row(lines: &[&Self]) -> Self {
        let rate = lines[0].heard[0].rate;
        let (mut samples, mut csv) = (Vec::new(), String::from("sound,start_s,end_s\n"));
        for (k, l) in lines.iter().enumerate() {
            if k > 0 {
                samples.resize(samples.len() + (BREATH * rate) as usize, 0.0);
            }
            let from = samples.len() as f32 / rate;
            for row in l.raw_csv.lines().filter(|r| !r.trim().is_empty() && !r.starts_with("sound,")) {
                let mut cells = row.split(',').map(str::trim);
                let (Some(name), Some(a), Some(b)) = (cells.next(), cells.next().and_then(|x| x.parse::<f32>().ok()), cells.next().and_then(|x| x.parse::<f32>().ok())) else { continue };
                csv.push_str(&format!("{name},{:.3},{:.3}\n", from + a, from + b));
            }
            samples.extend_from_slice(&l.heard[0].samples);
        }
        let rms = compute_rms_envelope(&samples, rate, 0.01);
        Self { name: String::new(), how: Delivery::Said, raw_csv: csv, rms, heard: vec![BandStem { rate, samples }].into() }
    }

    fn by(&self, person: u64) -> Utterance<Heard> {
        let line = SpokenLine::read(&self.raw_csv, self.how, person)
            .expect("validated CSV sidecar")
            .with_rms_envelope(0.01, self.rms.clone());
        Utterance { line: Arc::new(line), sound: self.heard.clone() }
    }
}

fn one(times: &Path) -> Result<Line, String> {
    let stem = times.file_stem().and_then(|s| s.to_str()).ok_or("a name I can't read")?;
    let (name, how) = stem.strip_suffix(".sung").map_or((stem, Delivery::Said), |n| (n, Delivery::Sung));
    let text = std::fs::read_to_string(times).map_err(|e| e.to_string())?;
    if timed(&text).is_none() || parse_sound_csv_visemes(&text).is_none() {
        return Err("not lines of sound,start_s,end_s".into());
    }
    let bytes = ["wav", "ogg"].iter().find_map(|e| std::fs::read(times.with_file_name(format!("{name}.{e}"))).ok()).ok_or("no recording beside it")?;
    let heard = BandStem::decode(&bytes).map_err(|e| e.to_string())?;
    if !heard.rate.is_finite() || heard.rate <= 0.0 {
        return Err("invalid sample rate".into());
    }
    let rms = compute_rms_envelope(&heard.samples, heard.rate, 0.01);
    Ok(Line { name: name.into(), how, raw_csv: text, rms, heard: vec![heard].into() })
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// A folder with a line that is said, one that is sung, and two that are broken.
    pub fn folder(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("fp-voices-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let tone: Vec<[f32; 2]> = (0..48_000).map(|i| [0.3 * (i as f32 * 0.03).sin(); 2]).collect();
        let wav = foreplay_audio::encode_pcm_wav_i16(&tone, 48_000);
        let times = "sound,start_s,end_s\nm,0,0.2\naa,0.2,0.8\nsil,0.8,1\n";
        for (file, bytes) in [("hello.wav", &wav[..]), ("hello.csv", times.as_bytes()), ("la.wav", &wav), ("la.sung.csv", times.as_bytes()), ("mute.csv", times.as_bytes()), ("odd.wav", &wav), ("odd.csv", b"qq,0,1")] {
            std::fs::write(dir.join(file), bytes).unwrap();
        }
        dir
    }

    #[test]
    fn a_folder_of_lines() {
        let dir = folder("read");
        let l = Lines::read(&dir);
        assert_eq!(l.0.iter().map(|l| (l.name.as_str(), l.how)).collect::<Vec<_>>(), [("hello", Delivery::Said), ("la", Delivery::Sung)]);
        let u = l.nth(3, 1).unwrap();
        assert!((u.sound[0].samples.len() as f32 / u.sound[0].rate - 1.0).abs() < 0.01 && u.line.seconds() > 1.0);
        assert!(u.line.is_sung(), "la.sung.csv must carry Delivery::Sung");
        assert!(u.line.amplitude_at(0.5) > 0.5, "RMS envelope must be populated from decoded audio");
        assert!(l.named("mute", 1).is_none());
        assert!(Lines::read(&dir.join("nowhere")).is_empty() && Lines::default().nth(0, 1).is_none());
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// Two voices with three sentences, a deep one and a high one.
    pub fn cast_folder(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("fp-cast-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("voices.json"), r#"[{"slug":"npc-01","f0_hz":101.0},{"slug":"npc-02","f0_hz":214.5},{"slug":"../else","f0_hz":90}]"#).unwrap();
        std::fs::write(dir.join("lines.json"), r#"["Good morning.","Get out!","I need my bed."]"#).unwrap();
        for (v, hz) in [("npc-01", 0.013), ("npc-02", 0.028)] {
            std::fs::create_dir_all(dir.join(v)).unwrap();
            for n in 0..3 {
                let tone: Vec<[f32; 2]> = (0..24_000 + 4_800 * n).map(|i| [0.3 * (i as f32 * hz).sin(); 2]).collect();
                std::fs::write(dir.join(v).join(format!("{n:02}.wav")), foreplay_audio::encode_pcm_wav_i16(&tone, 48_000)).unwrap();
                std::fs::write(dir.join(v).join(format!("{n:02}.csv")), "sound,start_s,end_s\nsil,0,0.05\ng,0.05,0.1\naa,0.1,0.4\nsil,0.4,0.5\n").unwrap();
            }
        }
        dir
    }

    #[test]
    fn everybody_has_a_voice_of_their_own_and_says_sentences_in_a_row() {
        let dir = cast_folder("own");
        let mut c = VoiceCast::read(&dir).unwrap();
        assert_eq!(c.voices.len(), 2, "no folder outside of this one");
        assert_eq!((c.suits(110.0, &[]), c.suits(200.0, &[]), c.suits(200.0, &[1]), c.suits(200.0, &[0, 1])), (0, 1, 0, 1));
        let secs = |u: &Utterance<Heard>| u.sound[0].samples.len() as f32 / u.sound[0].rate;
        let one = c.speaks(0, "Get out!", 1).unwrap();
        let two = c.speaks(0, "Good morning. I need my bed.", 1).unwrap();
        assert!((secs(&one) - 0.6).abs() < 0.01 && (secs(&two) - (0.5 + BREATH + 0.7)).abs() < 0.01, "{} {}", secs(&one), secs(&two));
        // The mouth opens in both sentences, and shuts in between.
        assert!(two.line.amplitude_at(0.25) > 0.5 && two.line.amplitude_at(0.9) > 0.5 && two.line.amplitude_at(0.57) < 0.1);
        assert_ne!(c.speaks(1, "Get out!", 1).unwrap().sound[0].samples, one.sound[0].samples);
        assert!(c.speaks(0, "You held up Dot's Diner. Get out!", 1).is_none(), "a name nobody has recorded");
        assert!(VoiceCast::read(&folder("own")).is_none() && Lines::read(&dir).is_empty());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn intent_lookup_matches_prefixes_and_greet_falls_back() {
        let dir = std::env::temp_dir().join(format!("fp-voices-intent-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let tone: Vec<[f32; 2]> = (0..24_000).map(|i| [0.25 * (i as f32 * 0.03).sin(); 2]).collect();
        let wav = foreplay_audio::encode_pcm_wav_i16(&tone, 48_000);
        let times = "sound,start_s,end_s\nhh,0,0.1\naa,0.1,0.4\nsil,0.4,0.5\n";
        for stem in ["ambient_chat", "hurt_groan", "help_medic", "watch_out", "sorry_loss"] {
            std::fs::write(dir.join(format!("{stem}.wav")), &wav).unwrap();
            std::fs::write(dir.join(format!("{stem}.csv")), times.as_bytes()).unwrap();
        }
        let l = Lines::read(&dir);
        assert!(l.for_intent(SpeechIntent::Hurt, 0, 7).is_some());
        assert!(l.for_intent(SpeechIntent::Help, 0, 7).is_some());
        assert!(l.for_intent(SpeechIntent::Warn, 0, 7).is_some());
        assert!(l.for_intent(SpeechIntent::Mourn, 0, 7).is_some());
        // Greet falls back cleanly to nth even when no hello/hi stem exists.
        assert!(l.for_intent(SpeechIntent::Greet, 0, 7).is_some());
        assert!(Lines::default().for_intent(SpeechIntent::Hurt, 0, 7).is_none());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn synthesized_pain_and_help_cries_are_finite_deterministic_and_open_mouth() {
        let p_a = pain_cry(42, false);
        let p_a2 = pain_cry(42, false);
        let p_sev = pain_cry(42, true);
        let p_other = pain_cry(99, true);
        let h_a = help_cry(42);
        assert_eq!(p_a.sound[0].samples, p_a2.sound[0].samples, "deterministic per person");
        assert_ne!(p_sev.sound[0].samples, p_other.sound[0].samples, "distinct across people");
        assert!(p_sev.sound[0].samples.len() > p_a.sound[0].samples.len(), "severe cry lasts longer");
        for u in [&p_a, &p_sev, &h_a] {
            let s = &u.sound[0];
            assert_eq!(s.rate, 48_000.0);
            assert!(s.samples.len() > 10_000);
            assert!(s.samples.iter().all(|x| x.is_finite() && x.abs() <= 1.0));
            let peak = s.samples.iter().fold(0.0f32, |a, b| a.max(b.abs()));
            assert!(peak > 0.05, "synthesized cry must be audible, peak={peak}");
            let max_jaw = (0..30).map(|k| u.line.at(k as f32 * 0.025).face.values[57]).fold(0.0f32, f32::max);
            assert!(max_jaw > 0.08, "mouth must open on cry vowel, max_jaw={max_jaw}");
        }
    }
}
