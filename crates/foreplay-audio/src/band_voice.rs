// SPDX-License-Identifier: MPL-2.0
//! People who play together somewhere in the world: one recording for each,
//! all on the same clock, each heard from where its player sits. Someone who
//! talks or sings alone is the same thing with one recording.

use crate::codecs::{decode_audio_bytes, AudioCodecError};
use crate::island_soundscape::{place, Svf};
use crate::spatial3d::AudioListener3D;
use bevy_math::Vec3;
use std::sync::Arc;

/// Further away than this nobody hears them (m).
const REACH: f32 = 120.0;
/// As loud as recorded up to this far (m).
const CLOSE: f32 = 5.0;
/// The same for one voice.
pub(crate) const VOICE: [f32; 2] = [1.5, 45.0];
/// Not told for this many blocks, it falls silent.
const LATE: u32 = 8;
/// How far sound and game may be apart before the sound jumps (s).
const APART: f64 = 0.15;

/// What one of them plays, from the first bar on.
#[derive(Clone, Debug, Default)]
pub struct BandStem {
    pub rate: f32,
    pub samples: Vec<f32>,
}

impl BandStem {
    /// From an encoded file (Ogg Vorbis, WAV, FLAC, MP3), mixed to one channel.
    ///
    /// # Errors
    /// When it can't be read.
    pub fn decode(file: &[u8]) -> Result<Self, AudioCodecError> {
        let a = decode_audio_bytes(file, None)?;
        Ok(Self { rate: a.sample_rate as f32, samples: a.frames.iter().map(|f| 0.5 * (f[0] + f[1])).collect() })
    }

    fn at(&self, seconds: f64) -> f32 {
        let x = seconds * f64::from(self.rate);
        if !(x >= 0.0) {
            return 0.0;
        }
        let s = &self.samples;
        let (i, f) = (x as usize, x.fract() as f32);
        // Four points, so that high notes stay clean.
        let [a, b, c, d] = if i >= 1 && i + 2 < s.len() {
            [s[i - 1], s[i], s[i + 1], s[i + 2]]
        } else {
            let get = |k: usize| s.get(k).copied().unwrap_or(0.0);
            [if i > 0 { get(i - 1) } else { 0.0 }, get(i), get(i + 1), get(i + 2)]
        };
        b + 0.5 * f * (c - a + f * (2.0 * a - 5.0 * b + 4.0 * c - d + f * (3.0 * (b - c) + d - a)))
    }
}

/// Stems that sound now.
#[derive(Clone, Debug)]
pub(crate) struct BandVoice {
    stems: Arc<[BandStem]>,
    places: Vec<Vec3>,
    /// As loud as recorded up to here, and not heard from there on (m).
    range: [f32; 2],
    /// Where the game says they are in the piece, and where the sound is (s).
    told: f64,
    played: f64,
    /// Left, right and what the air leaves, per stem.
    gains: Vec<[f32; 2]>,
    air: Vec<Svf>,
    /// 0 while jumping or gone.
    level: f32,
    pub(crate) stale: u32,
}

impl BandVoice {
    pub(crate) fn new(stems: &Arc<[BandStem]>, t: f32) -> Self {
        let n = stems.len();
        Self { stems: stems.clone(), places: vec![Vec3::ZERO; n], range: [CLOSE, REACH], told: t.into(), played: t.into(), gains: vec![[0.0; 2]; n], air: vec![Svf::default(); n], level: 0.0, stale: 0 }
    }

    /// One person who talks or sings.
    pub(crate) fn alone(stem: &Arc<[BandStem]>, t: f32) -> Self {
        Self { range: VOICE, ..Self::new(stem, t) }
    }

    pub(crate) fn with_range(mut self, range: [f32; 2]) -> Self {
        self.range = range;
        self
    }

    pub(crate) fn set_range(&mut self, range: [f32; 2]) {
        self.range = range;
    }

    pub(crate) fn is_leaving(&self) -> bool {
        self.stale > LATE
    }

    pub(crate) fn pos(&self) -> Vec3 {
        self.places.first().copied().unwrap_or(Vec3::ZERO)
    }

    pub(crate) fn plays(&self, stems: &Arc<[BandStem]>) -> bool {
        Arc::ptr_eq(stems, &self.stems)
    }

    /// Nobody will tell it anything any more: fade now.
    pub(crate) fn leave(&mut self) {
        self.stale = self.stale.max(LATE + 1);
    }

    pub(crate) fn gone(&self) -> bool {
        self.stale > LATE && self.silent()
    }

    pub(crate) fn tell(&mut self, stems: &Arc<[BandStem]>, places: &[Vec3], t: f32) {
        if !Arc::ptr_eq(stems, &self.stems) {
            let range = self.range;
            *self = Self { range, ..Self::new(stems, t) };
        }
        for (to, p) in self.places.iter_mut().zip(places) {
            *to = *p;
        }
        (self.told, self.stale) = (t.into(), 0);
    }

    pub(crate) fn silent(&self) -> bool {
        self.level < 1e-3
    }

    pub(crate) fn render(&mut self, listener: &AudioListener3D, sr: f32, out: &mut [[f32; 2]]) {
        let step = 1.0 / f64::from(sr);
        let apart = (self.told - self.played).abs() > APART;
        if apart && self.silent() {
            self.played = self.told;
        }
        let on = if apart && !self.silent() || self.stale > LATE { 0.0 } else { 1.0 };
        // Small differences are made up for without anybody hearing it.
        let pace = if apart { 1.0 } else { 1.0 + (self.told - self.played).clamp(-0.02, 0.02) * 0.05 };
        let n_len = out.len();
        let n = n_len.max(1) as f32;
        let block_dt = step * f64::from(n_len as u32);
        // Fast path: already faded silent and staying silent (skip DSP, keep clocks locked).
        if self.silent() && on == 0.0 {
            self.played += block_dt * pace;
            self.told += block_dt;
            return;
        }
        let alpha = (90.0 / sr).clamp(0.0, 1.0);
        let (from, level) = (self.played, self.level);
        for (k, stem) in self.stems.iter().enumerate() {
            let p = place(listener, self.places[k], self.range[0], self.range[1]);
            let (was, now) = (self.gains[k], [p.l, p.r]);
            (self.played, self.level) = (from, level);
            // Culled distant voice: skip cubic interpolation and SVF while keeping clock sample-locked.
            if was == [0.0, 0.0] && now == [0.0, 0.0] {
                if on == 0.0 {
                    self.level *= (1.0 - alpha).powi(n_len as i32);
                } else {
                    self.level = on - (on - self.level) * (1.0 - alpha).powi(n_len as i32);
                }
                self.played += block_dt * pace;
                self.gains[k] = now;
                continue;
            }
            let (g, svf_k, a1) = Svf::coeffs(p.air_hz, 0.7, sr);
            for (i, o) in out.iter_mut().enumerate() {
                self.level += (on - self.level) * alpha;
                let (s, _, _) = self.air[k].run_coeffs(stem.at(self.played), g, svf_k, a1);
                let u = (i + 1) as f32 / n;
                let lvl = s * self.level;
                o[0] += lvl * (was[0] + (now[0] - was[0]) * u);
                o[1] += lvl * (was[1] + (now[1] - was[1]) * u);
                self.played += step * pace;
            }
            self.gains[k] = now;
        }
        self.told += block_dt;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::IslandSoundscape;

    fn loud(b: &[[f32; 2]], c: usize) -> f32 {
        (b.iter().map(|s| s[c] * s[c]).sum::<f32>() / b.len() as f32).sqrt()
    }

    /// Clicks half a second apart are heard when the game says so, on the
    /// side where they are made, and softer from far away.
    #[test]
    fn heard_when_and_where_it_is_played() {
        let rate = 32_000.0;
        let mut samples = vec![0.0; 32_000 * 4];
        for k in 0..8 {
            for i in 0..320 {
                samples[k * 16_000 + i] = 0.5 * (i as f32 * 0.2).sin();
            }
        }
        let stems: Arc<[BandStem]> = vec![BandStem { rate, samples }].into();
        let run = |away: f32| {
            let mut mix = IslandSoundscape::new(48_000.0);
            mix.set_listener(Vec3::ZERO, Vec3::NEG_Z, Vec3::ZERO);
            let mut all = Vec::new();
            let mut block = [[0.0; 2]; 400];
            // It begins a while after the voice is there.
            for i in 0..360 {
                mix.set_band(&stems, &[Vec3::X * away], i as f32 / 120.0 - 0.5);
                mix.render(&mut block);
                all.extend(block);
            }
            all
        };
        let near = run(4.0);
        for k in 0..4 {
            let at = 24_000 + 24_000 * k;
            let (on, before) = (&near[at..at + 480], &near[at - 960..at - 240]);
            assert!(loud(on, 1) > 0.05, "click {k}: {}", loud(on, 1));
            assert!(loud(on, 1) > 2.0 * loud(on, 0), "from the right");
            assert!(loud(before, 1) < 0.1 * loud(on, 1), "too early");
        }
        let far = run(60.0);
        assert!(loud(&far[48_000..48_480], 1) < 0.25 * loud(&near[48_000..48_480], 1));
    }

    /// The game skips a few seconds: the sound goes there without a crack.
    #[test]
    fn it_follows_a_jump_softly() {
        let samples = (0..32_000 * 20).map(|i| 0.4 * (i as f32 * 0.05).sin()).collect();
        let stems: Arc<[BandStem]> = vec![BandStem { rate: 32_000.0, samples }].into();
        let mut v = BandVoice::new(&stems, 1.0);
        let ears = AudioListener3D::default();
        let (mut last, mut most) = (0.0f32, 0.0f32);
        for i in 0..480 {
            let t = i as f32 / 120.0 + if i < 240 { 1.0 } else { 9.0 };
            v.tell(&stems, &[Vec3::X], t);
            let mut out = [[0.0; 2]; 400];
            v.render(&ears, 48_000.0, &mut out);
            for o in out {
                most = most.max((o[1] - last).abs());
                last = o[1];
            }
        }
        assert!((v.played - v.told).abs() < 0.01, "{} {}", v.played, v.told);
        assert!(most < 0.04, "a step of {most}");
    }

    /// Two people talk at once; one is cut short by a new line of their own.
    #[test]
    fn everybody_has_a_voice_of_their_own() {
        let tone = |step: f32| -> Arc<[BandStem]> {
            vec![BandStem { rate: 48_000.0, samples: (0..96_000).map(|i| 0.3 * (i as f32 * step).sin()).collect() }].into()
        };
        let (one, other, next) = (tone(0.05), tone(0.05), tone(0.05));
        let mut mix = IslandSoundscape::new(48_000.0);
        mix.set_listener(Vec3::ZERO, Vec3::NEG_Z, Vec3::ZERO);
        let mut block = [[0.0; 2]; 400];
        let mut last = 0.0f32;
        for i in 0..120 {
            let t = i as f32 / 120.0;
            // Somebody too far off costs nothing.
            mix.set_voice(9, &other, Vec3::X * 90.0, t);
            if i < 40 {
                mix.set_voice(1, &one, Vec3::X, t);
            } else {
                mix.set_voice(1, &next, Vec3::X, t - 40.0 / 120.0);
            }
            if i < 80 {
                mix.set_voice(2, &other, Vec3::NEG_X, t);
            }
            mix.render(&mut block);
            if i == 30 {
                assert!(loud(&block, 0) > 0.1 && loud(&block, 1) > 0.1, "both are heard");
                assert_eq!(mix.voices(), 2);
            }
            if i > 5 {
                for o in &block {
                    assert!((o[1] - last).abs() < 0.05, "a crack of {} in block {i}", o[1] - last);
                    last = o[1];
                }
            }
            last = block[399][1];
        }
        assert!(loud(&block, 1) > 4.0 * loud(&block, 0), "only the one on the right still talks");
        assert_eq!(mix.voices(), 1, "who has nothing more to say is gone");
    }

    #[test]
    fn tell_preserves_voice_range() {
        let s1: Arc<[BandStem]> = vec![BandStem { rate: 48_000.0, samples: vec![0.2; 4_800] }].into();
        let s2: Arc<[BandStem]> = vec![BandStem { rate: 48_000.0, samples: vec![0.2; 4_800] }].into();
        let mut v = BandVoice::alone(&s1, 0.0);
        assert_eq!(v.range, VOICE);
        v.tell(&s2, &[Vec3::X * 2.0], 0.0);
        assert_eq!(v.range, VOICE, "swapping stems must preserve NPC voice range");
        let mut shout = BandVoice::alone(&s1, 0.0).with_range([3.0, 90.0]);
        shout.tell(&s2, &[Vec3::X * 2.0], 0.0);
        assert_eq!(shout.range, [3.0, 90.0]);
    }

    #[test]
    fn culled_distant_voice_stays_sample_locked_and_silent() {
        let samples = (0..48_000).map(|i| 0.5 * (i as f32 * 0.05).sin()).collect();
        let stem: Arc<[BandStem]> = vec![BandStem { rate: 48_000.0, samples }].into();
        let mut v = BandVoice::alone(&stem, 0.0);
        let ears = AudioListener3D::default();
        let mut out = [[0.0; 2]; 400];
        for i in 0..24 {
            v.tell(&stem, &[Vec3::X * 80.0], i as f32 * (400.0 / 48_000.0));
            v.render(&ears, 48_000.0, &mut out);
        }
        assert!(out.iter().all(|f| f[0] == 0.0 && f[1] == 0.0));
        let expected = 24.0 * (400.0 / 48_000.0);
        assert!((v.played - expected).abs() < 1e-3, "played={} expected={expected}", v.played);
    }

    #[test]
    fn max_active_voices_steals_farthest_gracefully() {
        use crate::island_soundscape::MAX_ACTIVE_VOICES;
        let stem: Arc<[BandStem]> = vec![BandStem { rate: 48_000.0, samples: vec![0.2; 48_000] }].into();
        let mut mix = IslandSoundscape::new(48_000.0);
        mix.set_listener(Vec3::ZERO, Vec3::NEG_Z, Vec3::ZERO);
        for i in 0..(MAX_ACTIVE_VOICES as u32) {
            mix.set_voice(i, &stem, Vec3::X * (5.0 + i as f32), 0.0);
        }
        assert_eq!(mix.voices(), MAX_ACTIVE_VOICES);
        // Farther newcomer than every active speaker is dropped without stealing.
        mix.set_voice(99, &stem, Vec3::X * 40.0, 0.0);
        assert_eq!(mix.voices(), MAX_ACTIVE_VOICES);
        // Closer newcomer steals the farthest active speaker via graceful fade.
        mix.set_voice(100, &stem, Vec3::X * 1.0, 0.0);
        assert_eq!(mix.active_voices(), MAX_ACTIVE_VOICES);
        let mut block = [[0.0; 2]; 400];
        for _ in 0..16 {
            mix.render(&mut block);
        }
        assert!(mix.voices() <= MAX_ACTIVE_VOICES);
    }

    #[test]
    fn stolen_voice_stays_capped_across_per_tick_updates() {
        use crate::island_soundscape::MAX_ACTIVE_VOICES;
        let stem: Arc<[BandStem]> = vec![BandStem { rate: 48_000.0, samples: vec![0.2; 48_000] }].into();
        let mut mix = IslandSoundscape::new(48_000.0);
        mix.set_listener(Vec3::ZERO, Vec3::NEG_Z, Vec3::ZERO);
        let mut block = [[0.0; 2]; 400];
        // 20 speakers keep calling set_voice every tick (matching Crowd::sounds).
        // Speaker 19 is farthest (21 m), speaker 0 is closest (2 m).
        for tick in 0..30u32 {
            let t = tick as f32 * (400.0 / 48_000.0);
            for i in 0..20u32 {
                mix.set_voice(i, &stem, Vec3::X * (2.0 + i as f32), t);
            }
            assert!(
                mix.active_voices() <= MAX_ACTIVE_VOICES,
                "tick {tick}: active_voices={} exceeded cap {MAX_ACTIVE_VOICES}",
                mix.active_voices()
            );
            mix.render(&mut block);
        }
        // Moving speaker 0 beyond range frees its active slot for speaker 18.
        let t = 30.0 * (400.0 / 48_000.0);
        mix.set_voice(0, &stem, Vec3::X * 80.0, t);
        assert_eq!(mix.active_voices(), MAX_ACTIVE_VOICES - 1);
        mix.set_voice(18, &stem, Vec3::X * 20.0, t);
        assert_eq!(mix.active_voices(), MAX_ACTIVE_VOICES);
    }

    #[test]
    fn band_stem_at_rejects_nan_and_matches_edges() {
        let stem = BandStem { rate: 48_000.0, samples: vec![0.1, 0.4, 0.9, 0.2] };
        assert_eq!(stem.at(f64::NAN), 0.0);
        assert_eq!(stem.at(-0.01), 0.0);
        assert!((stem.at(1.0 / 48_000.0) - 0.4).abs() < 1e-6);
        assert!((stem.at(2.0 / 48_000.0) - 0.9).abs() < 1e-6);
        assert_eq!(stem.at(10.0), 0.0);
    }

    #[test]
    fn voice_effort_scales_audible_reach() {
        use crate::island_soundscape::VoiceEffort;
        let samples = (0..48_000).map(|i| 0.4 * (i as f32 * 0.05).sin()).collect();
        let stem: Arc<[BandStem]> = vec![BandStem { rate: 48_000.0, samples }].into();
        let run = |effort: VoiceEffort, dist: f32| {
            let mut mix = IslandSoundscape::new(48_000.0);
            mix.set_listener(Vec3::ZERO, Vec3::NEG_Z, Vec3::ZERO);
            let mut block = [[0.0; 2]; 400];
            for i in 0..30 {
                mix.set_voice_with_effort(1, &stem, Vec3::X * dist, i as f32 * (400.0 / 48_000.0), effort);
                mix.render(&mut block);
            }
            loud(&block, 1)
        };
        assert_eq!(run(VoiceEffort::Whisper, 20.0), 0.0);
        assert!(run(VoiceEffort::Conversational, 20.0) > 0.01);
        assert_eq!(run(VoiceEffort::Conversational, 60.0), 0.0);
        assert!(run(VoiceEffort::Shouting, 60.0) > 0.01);
        assert!(run(VoiceEffort::Sung, 60.0) > 0.01);
    }
}
