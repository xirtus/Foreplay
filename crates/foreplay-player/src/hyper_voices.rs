// SPDX-License-Identifier: MPL-2.0
//! Mirrors WorldSentences and CustomSentence (PDA_Predefined_Sentences,
//! DT_Dialogues) plus the active parts of USoundNodeRandom and
//! USoundNodeModulator (SoundNodeRandom.cpp and SoundNodeModulator.cpp).
//! The page, line and visit select an eligible take deterministically.
//! Keep only the current spoken wave in memory. Background levels and
//! weather synthesis are original presentation choices.
use super::*;
use serde::Deserialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
};

#[derive(Deserialize)]
struct Index {
    schema: String,
    pages: BTreeMap<String, Vec<Vec<u32>>>,
    cues: BTreeMap<u32, Cue>,
    waves: BTreeMap<u32, Wave>,
    environment: BTreeMap<String, u32>,
}
#[derive(Deserialize)]
struct Cue {
    waves: Vec<u32>,
    modulate: bool,
}
#[derive(Deserialize)]
struct Wave {
    rate: u32,
    frames: usize,
    channels: u32,
}
const FX: [&str; 11] = [
    "birds",
    "underwater",
    "splash",
    "thunder",
    "stroke0",
    "stroke1",
    "stroke2",
    "stroke3",
    "stroke4",
    "stroke5",
    "stroke6",
];

impl Index {
    fn load(bytes: &[u8]) -> Result<Self, String> {
        let index: Self = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
        if index.schema != "foreplay.hyper_voices/1"
            || index.pages.len() > 2048
            || index.pages.is_empty()
            || index.cues.len() > 4096
            || index.waves.len() > 4096
            || index.waves.is_empty()
            || index.environment.len() != FX.len()
            || FX.iter().any(|&k| !index.environment.contains_key(k))
        {
            return Err("Invalid dialogue bank".into());
        }
        let mut used = BTreeSet::new();
        for (id, lines) in &index.pages {
            if id.len() != 24
                || !id.bytes().all(|b| b.is_ascii_hexdigit())
                || lines.is_empty()
                || lines.len() > 128
            {
                return Err("Invalid voice page".into());
            }
            for line in lines {
                if line.len() > 16 {
                    return Err("Too many speaking roles".into());
                }
                used.extend(line.iter().copied());
            }
        }
        let mut references = index.environment.values().copied().collect::<BTreeSet<_>>();
        for cue in index.cues.values() {
            if cue.waves.is_empty() || cue.waves.len() > 16 {
                return Err("Invalid voice takes".into());
            }
            references.extend(cue.waves.iter().copied());
        }
        if !index.cues.keys().copied().eq(used)
            || !index.waves.keys().copied().eq(references)
            || index.waves.iter().any(|(&i, s)| {
                i == 0
                    || i > 100_000
                    || !(8000..=96000).contains(&s.rate)
                    || !(1..=2).contains(&s.channels)
                    || s.frames == 0
                    || s.frames > 2_097_152
            })
        {
            return Err("Incomplete voice bindings".into());
        }
        Ok(index)
    }
    fn read(&self, root: &Path, id: u32) -> Result<DecodedAudioAsset, String> {
        let spec = self.waves.get(&id).ok_or("Unknown local wave")?;
        let wave = read_clip(&root.join(format!("{id}.wav")), "mounted", 8 << 20)?;
        if wave.sample_rate != spec.rate || wave.frames.len() != spec.frames {
            return Err("Changed voice recording".into());
        }
        Ok(wave)
    }
}
struct Take {
    clip: DecodedAudioAsset,
    pos: f64,
    pitch: f64,
    volume: f32,
}
/// Only four short effects can overlap. The two atmosphere loops never
/// allocate, restart a voice, or invoke the decoder from the audio callback.
#[derive(Default)]
struct Playback {
    active: Option<(String, usize, u32)>,
    line: Option<Take>,
    one_shots: [Voice; 4],
    loops: [f64; 2],
    weather: [f32; 4], // rain, wind, thunder, daylight
    below: bool,
    levels: [f32; 4],
    filter: [f32; 2],
    random: u32,
    stroke: f32,
    variation: usize,
    next_thunder: u32,
}
pub(super) struct SceneSound {
    root: PathBuf,
    index: Index,
    effects: Vec<DecodedAudioAsset>,
    state: Playback,
}
fn scramble(mut n: u32) -> u32 {
    n ^= n << 13;
    n ^= n >> 17;
    n ^= n << 5;
    n
}
impl SceneSound {
    pub(super) fn load(root: &Path) -> Result<Self, String> {
        let root = root.join("scene/audio/voices");
        let index = Index::load(&crate::hyper_widgets::read(
            &root.join("index.json"),
            1 << 20,
        )?)?;
        let effects = FX
            .iter()
            .map(|&name| index.read(&root, index.environment[name]))
            .collect::<Result<Vec<_>, _>>()?;
        let mut s = Self {
            root,
            index,
            effects,
            state: Playback::default(),
        };
        s.reset();
        Ok(s)
    }
    pub(super) fn reset(&mut self) {
        self.state = Playback {
            random: 0x0156dfab,
            ..Default::default()
        };
    }
    fn speak(&mut self, say: Option<(&str, usize, u32)>) -> Result<(), String> {
        let previous = self
            .state
            .active
            .as_ref()
            .map(|(p, i, v)| (p.as_str(), *i, *v));
        if previous == say {
            return Ok(());
        }
        self.state.active = say.map(|(k, i, v)| (k.to_string(), i, v));
        self.state.line = None;
        let Some((page, line, visit)) = say else {
            return Ok(());
        };
        let Some(page) = self.index.pages.get(page) else {
            return Ok(());
        };
        let choices = page
            .get(line)
            .ok_or("Mounted voice line is out of bounds")?;
        if choices.is_empty() {
            return Ok(());
        }
        let cycle = visit as usize / page.len();
        let key = choices[cycle % choices.len()];
        let cue = &self.index.cues[&key];
        let take = cue.waves[(cycle / choices.len()) % cue.waves.len()];
        let vary = |salt| {
            if cue.modulate {
                0.95 + 0.10
                    * (scramble(visit.wrapping_mul(163381) ^ key ^ salt) as f32 / u32::MAX as f32)
            } else {
                1.
            }
        };
        self.state.line = Some(Take {
            clip: self.index.read(&self.root, take)?,
            pos: 0.,
            pitch: vary(1477) as f64,
            volume: vary(87322) * 0.92,
        });
        Ok(())
    }
    pub(super) fn step(
        &mut self,
        game: &Campaign,
        previous: Option<Motion>,
        sky: &crate::hyper_draw::climate::Atmosphere,
    ) -> Result<(), String> {
        let continuous = previous.filter(|s| {
            s.tick.checked_add(1) == Some(game.tick)
                && s.position.distance_squared(game.player.position) <= 1.
        });
        if continuous.is_none() {
            self.reset();
        }
        self.speak(game.play.narrative_line())?;
        let state = &mut self.state;
        if continuous.is_none() || game.tick % 6 == 0 {
            state.weather = sky.acoustics(game.tick as f64 / 120.);
        }
        state.below = game.player.mode == Mode::Swimming
            && game
                .water_surface_at(game.player.position)
                .is_some_and(|h| {
                    let feel = foreplay_physics::parkour_climb::SwimFeelSpec::default();
                    h > game.player.position.y + feel.half_height + feel.eye_offset_y
                });
        if state.weather[2] > 0.55 && game.tick >= state.next_thunder {
            state.start(3, game.tick, 0.32);
            state.next_thunder = game.tick.saturating_add(2420 + scramble(game.tick) % 1750);
        }
        if let Some(s) = continuous {
            if game.player.mode == Mode::Swimming {
                if s.mode != Mode::Swimming {
                    state.start(2, game.tick, 0.6);
                    state.stroke = 0.;
                } else {
                    state.stroke += s.position.distance(game.player.position);
                    if state.stroke >= 2.4 {
                        state.start(4 + state.variation % 7, game.tick, 0.44);
                        state.variation = state.variation.wrapping_add(1);
                        state.stroke -= 2.4;
                    }
                }
            }
        }
        Ok(())
    }
    pub(super) fn mix(&mut self, rate: u32, volume: f32, speech: f32) -> [f32; 2] {
        let p = &mut self.state;
        let [rain, wind, _, day] = p.weather;
        let wet = f32::from(p.below);
        let dry = 1. - wet;
        let step = 1. / rate as f32;
        let goals = [
            dry * day * (1. - rain) * 0.085,
            wet * 0.22,
            dry * rain * 0.065,
            dry * wind * 0.35,
        ];
        for (v, goal) in p.levels.iter_mut().zip(goals) {
            *v += (goal - *v).clamp(-step, step);
        }
        let mut pair = [0.; 2];
        for (j, loop_pos) in p.loops.iter_mut().enumerate() {
            if p.levels[j] > 0. {
                let clip = &self.effects[j];
                let sample = sample(clip, loop_pos, rate, 1., p.levels[j]);
                if *loop_pos >= clip.frames.len() as f64 {
                    *loop_pos %= clip.frames.len() as f64;
                }
                for i in 0..2 {
                    pair[i] += sample[i];
                }
            }
        }
        if p.levels[2] + p.levels[3] > 0. {
            for (i, v) in pair.iter_mut().enumerate() {
                p.random = scramble(p.random);
                let x = p.random as i32 as f32 / (i32::MAX as f32);
                p.filter[i] += (x - p.filter[i]) * (493. * step).min(1.);
                *v += x * p.levels[2] + p.filter[i] * p.levels[3];
            }
        }
        for v in &mut p.one_shots {
            if v.born == 0 {
                continue;
            }
            let clip = &self.effects[v.clip];
            let source = sample(clip, &mut v.offset, rate, v.pitch, v.gain);
            for i in 0..2 {
                pair[i] += source[i];
            }
            if v.offset >= clip.frames.len() as f64 {
                v.born = 0;
            }
        }
        let mut pair = pair.map(|v| v * volume);
        if let Some(line) = &mut p.line {
            let a = sample(&line.clip, &mut line.pos, rate, line.pitch, line.volume);
            for i in 0..2 {
                pair[i] = pair[i] * (1. - speech * 0.54) + a[i] * speech;
            }
            if line.pos >= line.clip.frames.len() as f64 {
                p.line = None;
            }
        }
        pair
    }
}
impl Playback {
    fn start(&mut self, clip: usize, tick: u32, gain: f32) {
        let slot = self.one_shots.iter_mut().min_by_key(|v| v.born).unwrap();
        *slot = Voice {
            clip,
            offset: 0.,
            gain,
            pitch: 1.,
            born: 1 + u64::from(tick),
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn empty_and_broken_indices_rejected() {
        assert!(Index::load(b"{}").is_err());
        assert!(Index::load(br#"{"schema":"foreplay.hyper_voices/1","pages":{},"environment":{},"cues":{},"waves":{}}"#).is_err());
    }
    fn archive() -> PathBuf {
        std::env::var_os("FOREPLAY_HYPER_ARCHIVE")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("../../port_mounts/port-archives/hyper-gamedev-suite")
            })
    }
    #[test]
    #[ignore = "requires project-local voice bank"]
    fn all_recordings_and_all_caption_slots() {
        let mut scene = SceneSound::load(&archive()).unwrap();
        let mut frames = 0;
        let mut voiced = 0;
        let mut silent = 0;
        for &id in scene.index.waves.keys() {
            let wave = scene.index.read(&scene.root, id).unwrap();
            assert!(
                wave.frames
                    .iter()
                    .all(|p| p[0].is_finite() && p[1].is_finite())
            );
            assert!(
                wave.frames
                    .iter()
                    .any(|p| p[0].abs().max(p[1].abs()) > 0.001)
            );
            frames += wave.frames.len();
        }
        assert_eq!((scene.index.waves.len(), frames), (271, 22_948_016));
        for (page, slots) in scene.index.pages.clone() {
            for (i, cues) in slots.iter().enumerate() {
                let say = Some((page.as_str(), i, i as u32));
                scene.speak(say).unwrap();
                assert_eq!(scene.state.line.is_some(), !cues.is_empty());
                if cues.is_empty() {
                    silent += 1;
                    continue;
                }
                voiced += 1;
                for _ in 0..128 {
                    assert_eq!(scene.mix(48000, 0., 0.), [0.; 2]);
                }
                let pos = scene.state.line.as_ref().unwrap().pos;
                scene.speak(say).unwrap();
                assert_eq!(scene.state.line.as_ref().unwrap().pos, pos);
                assert!(
                    (0..960_000).any(|_| scene.mix(48000, 0., 1.).iter().any(|v| v.abs() > 0.0005))
                );
                scene.speak(None).unwrap();
                assert_eq!(scene.mix(48000, 0., 1.), [0.; 2]);
            }
        }
        assert_eq!((voiced, silent), (205, 50));
        eprintln!("{voiced} spoken lines, {silent} caption only, {frames} PCM frames checked");
        let (key, _, _) = scene
            .index
            .pages
            .iter()
            .find_map(|(p, lines)| {
                lines
                    .iter()
                    .enumerate()
                    .find_map(|(i, ids)| (!ids.is_empty()).then_some((p.clone(), i, ids[0])))
            })
            .unwrap();
        assert!(scene.speak(Some((&key, usize::MAX, 0))).is_err());
    }
    #[test]
    #[ignore = "requires project-local voice bank"]
    fn storms_loops_and_muting_are_repeatable() {
        let mut scene = SceneSound::load(&archive()).unwrap();
        let mut test = || {
            scene.reset();
            scene.state.weather = [0.8, 0.9, 1., 1.];
            scene.state.start(3, 1, 0.5);
            let mut hash = 0u64;
            let mut max = 0f32;
            for i in 0..220_000 {
                if i == 160_000 {
                    scene.state.below = true;
                    scene.state.start(2, 2, 0.55);
                }
                let p = scene.mix(11025, 1., 0.);
                max = max.max(p[0].abs());
                for x in p {
                    assert!(x.is_finite());
                    hash = hash.rotate_left(7) ^ u64::from(x.to_bits());
                }
            }
            assert!(max > 0.035);
            assert_eq!(scene.mix(11025, 0., 1.), [0.; 2]);
            hash
        };
        assert_eq!(test(), test());
    }
}
