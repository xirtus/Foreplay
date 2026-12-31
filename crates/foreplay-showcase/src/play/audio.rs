//! Game audio: the island's procedural soundscape
//! (foreplay-audio [`IslandSoundscape`]) on a real output device.
//!
//! Scripted / headless runs never open a device: they render the mix on the
//! fixed 120 Hz clock and, with `FP_AUDIO_WAV=path.wav`, write it to a WAV
//! file when the game ends. The live window loop (first
//! [`crate::play::Game::frame_stats`] call) opens the default output through
//! foreplay-audio's [`CpalAudioDriver`] (falls back to a virtual device when
//! none is present) and keeps ~60 ms queued.

use foreplay_audio::{CpalAudioDriver, CrowdMoodHistogram, IslandSoundscape};
use std::path::PathBuf;

pub const SAMPLE_RATE: u32 = 48_000;
/// Audio queued ahead of the device in live play (s).
const LIVE_LEAD_S: f32 = 0.06;

pub struct GameAudio {
    pub mix: IslandSoundscape,
    driver: Option<CpalAudioDriver>,
    capture: Option<(PathBuf, Vec<[f32; 2]>)>,
    block: Vec<[f32; 2]>,
    frac: f32,
}

impl std::fmt::Debug for GameAudio {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GameAudio").field("live", &self.driver.is_some()).field("capturing", &self.capture.is_some()).finish()
    }
}

impl Default for GameAudio {
    fn default() -> Self {
        Self::new()
    }
}

impl GameAudio {
    pub fn new() -> Self {
        let capture = std::env::var_os("FP_AUDIO_WAV").map(|p| (PathBuf::from(p), Vec::new()));
        Self { mix: IslandSoundscape::new(SAMPLE_RATE as f32), driver: None, capture, block: Vec::new(), frac: 0.0 }
    }

    /// Open the default output device (live play). Idempotent; `FP_NO_AUDIO`
    /// keeps it closed.
    pub fn start_device(&mut self) {
        if self.driver.is_some() || std::env::var_os("FP_NO_AUDIO").is_some() {
            return;
        }
        let d = CpalAudioDriver::try_start_default_output(SAMPLE_RATE);
        if d.is_hardware() && (d.sample_rate() as f32 - self.mix.sample_rate()).abs() > 1.0 {
            // the device runs at its own rate: synthesise at that rate
            self.mix = IslandSoundscape::new(d.sample_rate() as f32);
        }
        eprintln!("[audio] output {:?} at {} Hz", d.backend(), d.sample_rate());
        self.driver = Some(d);
    }

    /// Embedded hosts: queue sound on a virtual device for [`Self::drain`]
    /// instead of opening the machine's output (the host owns the mixer).
    pub fn use_virtual(&mut self) {
        self.driver = Some(CpalAudioDriver::new_virtual(self.mix.sample_rate() as u32));
    }

    /// How long after the game makes a sound it reaches the device (s).
    pub fn lag(&self) -> f32 {
        if self.driver.is_some() { LIVE_LEAD_S } else { 0.0 }
    }

    pub fn is_live(&self) -> bool {
        self.driver.as_ref().is_some_and(CpalAudioDriver::is_hardware)
    }

    /// One fixed 120 Hz tick: headless runs render `dt` of audio (kept only
    /// when capturing to a WAV).
    pub fn tick(&mut self, dt: f32) {
        if self.driver.is_some() || self.capture.is_none() {
            return;
        }
        let want = dt * self.mix.sample_rate() + self.frac;
        let n = want.floor() as usize;
        self.frac = want - n as f32;
        self.block.resize(n, [0.0; 2]);
        self.mix.render(&mut self.block);
        if let Some((_, buf)) = self.capture.as_mut() {
            buf.extend_from_slice(&self.block);
        }
    }

    /// Live play: top the device queue up to [`LIVE_LEAD_S`].
    pub fn pump(&mut self) {
        let Some(d) = self.driver.as_ref() else { return };
        let rb = d.ring_buffer();
        let lead = (LIVE_LEAD_S * self.mix.sample_rate()) as usize;
        let queued = rb.available_read();
        if queued >= lead {
            return;
        }
        let n = (lead - queued).min(rb.available_write());
        self.block.resize(n, [0.0; 2]);
        self.mix.render(&mut self.block);
        d.push_frames(&self.block);
    }

    /// Embedded hosts (SexOS, see [`super::host`]) that play the sound
    /// themselves: take up to `out.len()` mixed stereo frames from the virtual
    /// device queue that [`Self::pump`] keeps topped up. Returns frames written.
    pub fn drain(&mut self, out: &mut [[f32; 2]]) -> usize {
        match self.driver.as_ref() {
            Some(d) if !d.is_hardware() => d.ring_buffer().pop_slice(out),
            _ => 0,
        }
    }

    /// Sample rate of the mix (Hz).
    pub fn sample_rate(&self) -> u32 {
        self.mix.sample_rate() as u32
    }

    /// Forward a society-derived crowd mood histogram into the soundscape's
    /// unified crowd murmur bed. Safe and allocation-free in headless or
    /// silent runs (no output device required).
    pub fn apply_society_acoustics(&mut self, histogram: CrowdMoodHistogram) {
        self.mix.set_crowd_murmur(histogram);
    }

    /// Write the captured mix now (also done on drop).
    pub fn flush_capture(&mut self) {
        if let Some((path, buf)) = self.capture.take() {
            if buf.is_empty() {
                return;
            }
            let bytes = foreplay_audio::encode_pcm_wav_i16(&buf, self.mix.sample_rate() as u32);
            match std::fs::write(&path, bytes) {
                Ok(()) => eprintln!("[audio] wrote {} ({:.1} s)", path.display(), buf.len() as f32 / self.mix.sample_rate()),
                Err(e) => eprintln!("[audio] {}: {e}", path.display()),
            }
        }
    }
}

impl Drop for GameAudio {
    fn drop(&mut self) {
        self.flush_capture();
    }
}
