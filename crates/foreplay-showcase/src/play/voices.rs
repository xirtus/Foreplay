//! Lines that people in town can say or sing, from a folder of recordings.
//!
//! A line is a sound file and the times of its sounds beside it: `hello.wav`
//! (or `.ogg`) with `hello.csv`, whose rows are `sound,start_s,end_s`. Ursula
//! writes both (`ursula sing ... hello.wav --sounds hello.csv`); any other voice
//! will do. A line that is sung has `hello.sung.csv` instead. The folder is
//! named by `FP_VOICES`; without it nobody has anything to say.

use foreplay_audio::BandStem;
use foreplay_motion::speech::timed;
use foreplay_persona::{Delivery, NpcVoice, SpokenLine, Utterance, compute_rms_envelope, parse_sound_csv_visemes};
use std::path::Path;
use std::sync::Arc;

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
}

impl Line {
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
}
