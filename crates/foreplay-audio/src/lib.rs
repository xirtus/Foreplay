pub mod acoustic_raytrace;
pub mod causal_chirplet;
pub mod codecs;
pub mod crowd_murmur;
pub mod effects;
pub mod fernbank_soundscape;
pub mod fluid_flux_audio;
pub mod hardware_io;
pub mod harmonix_gameplay_volumes;
pub mod imuse;
pub mod interactive;
pub mod klank_canopy;
pub mod band_voice;
pub mod island_soundscape;
pub mod modal_graph;
pub mod modal_studio;
pub mod concert_grand_vocal;
pub mod physical_metasound;
pub mod procedural_synth;
pub mod spatial3d;
pub mod train_voice;
pub mod timeline;
pub mod voice_daemon;
pub mod voice_stream;
pub mod voice_wire;

/// Fast rational `tanh(x)` (`[7/6]` Padé on `[-3, 3]`, max abs error `< 1.5e-6`, exact at `±Inf`/`NaN`).
#[inline]
pub(crate) fn fast_tanh_f32(x: f32) -> f32 {
    if !x.is_finite() {
        return if x.is_nan() { x } else { x.signum() };
    }
    let ax = x.abs();
    if ax <= 3.0 {
        let x2 = x * x;
        let num = x * (((x2 + 378.0) * x2 + 17_325.0) * x2 + 135_135.0);
        let den = ((28.0 * x2 + 3_150.0) * x2 + 62_370.0) * x2 + 135_135.0;
        num / den
    } else if ax >= 9.0 {
        x.signum()
    } else {
        x.tanh()
    }
}

/// Fast rational `tan(PI * u)` for normalized filter cutoff `u = fc / sr` in `(0, 0.45]`
/// (`[5/4]` Padé with single half-angle reduction for `u > 0.25`, max abs error `< 2e-6`).
#[inline]
pub(crate) fn fast_tan_pi_f32(u: f32) -> f32 {
    #[inline]
    fn pade54(x: f32) -> f32 {
        let x2 = x * x;
        let x4 = x2 * x2;
        x * (945.0 - 105.0 * x2 + x4) / (945.0 - 420.0 * x2 + 15.0 * x4)
    }
    let x = std::f32::consts::PI * u;
    if u <= 0.25 {
        pade54(x)
    } else {
        let t = pade54(0.5 * x);
        (2.0 * t) / (1.0 - t * t)
    }
}

/// Fast `(sin(p), cos(p))` for `p` in `[0, TAU)` (octant-reduced minimax, max error `< 1e-6`).
#[inline]
pub(crate) fn fast_sin_cos_tau(p: f32) -> (f32, f32) {
    use std::f32::consts::{FRAC_2_PI, FRAC_PI_2};
    let q = (p * FRAC_2_PI + 0.5).floor();
    let r = p - q * FRAC_PI_2;
    let r2 = r * r;
    let s = r * (1.0 + r2 * (-0.166_666_57 + r2 * (0.008_332_16 - 0.000_195_15 * r2)));
    let c = 1.0 + r2 * (-0.5 + r2 * (0.041_666_46 + r2 * (-0.001_388_73 + 0.000_024_43 * r2)));
    match (q as i32) & 3 {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}

/// Fast `atan2(y, x)` (rational minimax, max error `< 1e-4 rad`, safe at `(0, 0)`).
#[inline]
pub(crate) fn fast_atan2_f32(y: f32, x: f32) -> f32 {
    use std::f32::consts::{FRAC_PI_2, PI};
    let ax = x.abs();
    let ay = y.abs();
    if ax == 0.0 && ay == 0.0 {
        return 0.0;
    }
    let swap = ay > ax;
    let z = if swap { ax / ay } else { ay / ax };
    let z2 = z * z;
    let mut a = z * (0.999_866 + z2 * (-0.330_299_5 + z2 * (0.180_141 + z2 * (-0.085_133 + 0.020_835_1 * z2))));
    if swap {
        a = FRAC_PI_2 - a;
    }
    if x < 0.0 {
        a = PI - a;
    }
    if y < 0.0 { -a } else { a }
}

pub use acoustic_raytrace::{
    AcousticEnvironmentSample, AcousticFilterParams, AcousticRaytraceMixer,
};
pub use codecs::{
    AudioCodecError, DecodedAudioAsset, ResampleQuality, decode_audio_bytes, decode_raw_pcm_i16,
    encode_pcm_wav_i16, resample_interleaved_stereo, resample_interleaved_stereo_with_quality,
};
pub use crowd_murmur::{CROWD_MURMUR_MAX_GAIN, CrowdMoodHistogram, CrowdMurmurBed};
pub use effects::{
    AudioEffect, AudioEffectAmplify, AudioEffectBandPassFilter, AudioEffectCapture,
    AudioEffectChorus, AudioEffectCompressor, AudioEffectDelay, AudioEffectEq3Band,
    AudioEffectHighPassFilter, AudioEffectLimiter, AudioEffectLowPassFilter, AudioEffectPhaser,
    AudioEffectPitchShift, AudioEffectReverb, AudioEffectSpectrumAnalyzer,
    AudioEffectStereoEnhance, CompressorDetectionMode, PitchShiftFftSize, SpectrumFftSize,
    SpectrumMagnitudeMode,
};
pub use fluid_flux_audio::{
    FLUID_AUDIO_GRID_DIVISIONS, FLUID_AUDIO_GRID_WIDTH_M, FLUID_AUDIO_SNAP_DISTANCE_M,
    FluidAudioCellSample, FluidAudioConfig, FluidFluxAudioBank, FluidFluxSpatialAudio,
    FluidFluxWavKind,
};
pub use hardware_io::{AudioOutputBackend, AudioRingBuffer, CpalAudioDriver};
pub use harmonix_gameplay_volumes::*;
pub use imuse::{
    ImuseDirector, ImuseError, ImuseEvent, MusicCue, MusicStem, MusicalPosition, StemMixRule,
    StemRole, StingerClip, StingerQuantize, TransitionQuantize,
};
pub use interactive::{
    AudioStreamInteractive, AudioStreamSynchronized, AutoAdvanceMode, ClipSelector, FadeCurveShape,
    FadeMode, InteractiveClip, InteractiveClipSource, InteractiveMusicError, InteractiveMusicEvent,
    MAX_INTERACTIVE_CLIPS, MAX_SYNCHRONIZED_STREAMS, SyncLengthMode, SynchronizedStem,
    TransitionFromTime, TransitionRule, TransitionSchedule, TransitionToTime,
};
pub use band_voice::BandStem;
pub use train_voice::TrainTelemetry;
pub use island_soundscape::{
    AcousticPulse, EngineTelemetry, IslandAmbience, IslandSound, IslandSoundscape,
    MAX_ACTIVE_VOICES, PULSE_SOURCE_RECORDED, PULSE_SOURCE_STREAMING, StepSurface, VoiceEffort,
};
pub use physical_metasound::*;
pub use procedural_synth::{SkateFoleySynth, SpatialPanner3D, SpectrumAnalyzer32};
pub use spatial3d::{
    AcousticReverbZone, AcousticReverbZoneBlender, AcousticZoneBlendState, AcousticZoneShape,
    AttenuationModel, AudioListener3D, AudioStreamPlayer3D, ReverbBusSend, SpatialAudioFrame,
};
pub use timeline::{AudioClip, AudioTimeline, AudioTimelineTrack, SAMPLE_RATE};
pub use voice_daemon::{
    DAEMON_FRAME_HEADER_BYTES, DAEMON_PROTO_MAGIC, DEFAULT_MAX_PREWARM_JOBS, DaemonError,
    DaemonFrameHeader, DaemonMessage, MAX_DAEMON_PAYLOAD_BYTES, MSG_AUDIO, MSG_CANCEL, MSG_DONE,
    MSG_PING, MSG_PONG, MSG_SHUTDOWN, MSG_SYNTH, PrewarmJob, ResidentVoiceDaemon, SHM_CACHE_LINE,
    SHM_DATA_OFFSET, SHM_FRAME_HEADER_BYTES, SHM_FRAME_STRIDE_BYTES, SHM_MAGIC, SHM_RING_FRAMES,
    SHM_SLOT_COUNT, SHM_SLOT_TABLE_OFFSET, SHM_TOTAL_BYTES, SHM_USED_BYTES, SHM_VERSION,
    ShmHeader, ShmPoolLayout, ShmSlotOffsets, VoiceDaemonClient, VoicePrewarmer, read_daemon_msg,
    write_daemon_msg,
};
pub use voice_stream::{
    DEFAULT_RING_FRAMES, MAX_FRAME_VISEMES, PoppedVoiceFrame, StreamViseme, VOICE_FRAME_SAMPLES,
    VoiceStreamConsumer, VoiceStreamPool, VoiceStreamProducer, voice_stream_channel,
};
pub use voice_wire::{
    LiveContourCursor, LiveContourStreamer, SidecarVoiceConfig, SidecarVoiceRequest,
    SidecarVoiceTransport, VOICE_WIRE_CHECKSUM_BYTES, VOICE_WIRE_HEADER_BYTES, VOICE_WIRE_MAGIC,
    VOICE_WIRE_VERSION, VOICE_WIRE_VISEME_BYTES, VoiceStreamCache, VoiceWireCodec, VoiceWireError,
    decode_frame_from_reader, encode_frame, stream_wire_into_producer, voice_cache_key,
};

use std::collections::BTreeMap;
use std::fmt;

/// Positional 3D audio source routed to a specific [`AudioBusKind`] inside [`AudioServer::mix_spatial_scene`].
#[derive(Debug)]
pub struct SpatialSceneSource<'a> {
    pub player: &'a mut AudioStreamPlayer3D,
    pub bus: AudioBusKind,
    pub input_frames: &'a [[f32; 2]],
}

/// Output metering and `Area3D` reverb zone summary returned by [`AudioServer::mix_spatial_scene`].
#[derive(Clone, PartialEq, Debug)]
pub struct SpatialSceneMixReport {
    pub master_vu: BusVuMeter,
    pub reverb_state: AcousticZoneBlendState,
    pub frames_mixed: usize,
}

/// Real-time stereo VU peak and RMS metering results for an audio bus.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct BusVuMeter {
    pub peak_left_db: f32,
    pub peak_right_db: f32,
    pub rms_left_db: f32,
    pub rms_right_db: f32,
}

/// Pluggable audio decoder contract for standard formats and `rustports` codecs (e.g., XMA).
pub trait AudioStreamDecoder: Send + Sync + fmt::Debug {
    fn format_name(&self) -> &'static str;
    fn sample_rate(&self) -> u32;
    fn channels(&self) -> u16;
}

/// Convert a decibel value to a linear gain factor ($10^{\text{db}/20}$).
#[must_use]
pub fn db_to_linear(db: f32) -> f32 {
    if !db.is_finite() || db <= -120.0 {
        0.0
    } else {
        10.0_f32.powf(db / 20.0)
    }
}

/// Convert a linear gain factor to decibels ($20 \log_{10}(\text{gain})$).
#[must_use]
pub fn linear_to_db(linear: f32) -> f32 {
    if !linear.is_finite() || linear <= 1e-6 {
        -120.0
    } else {
        20.0 * linear.log10()
    }
}

/// Core audio bus channels in the engine hierarchy.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum AudioBusKind {
    Master,
    Music,
    Sfx,
    Voice,
}

/// State of an individual audio bus channel.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct AudioBus {
    pub kind: AudioBusKind,
    pub volume_db: f32,
    pub mute: bool,
    pub solo: bool,
    pub parent: Option<AudioBusKind>,
    pub peak_l: f32,
    pub peak_r: f32,
}

impl AudioBus {
    /// Create a bus routed to a parent with unity gain (0.0 dB).
    #[must_use]
    pub const fn new(kind: AudioBusKind, parent: Option<AudioBusKind>) -> Self {
        Self {
            kind,
            volume_db: 0.0,
            mute: false,
            solo: false,
            parent,
            peak_l: 0.0,
            peak_r: 0.0,
        }
    }

    /// Linear gain factor of this bus alone.
    #[must_use]
    pub fn linear_gain(&self) -> f32 {
        if self.mute {
            0.0
        } else {
            db_to_linear(self.volume_db)
        }
    }
}

/// Central audio server managing buses, routing, metering, DSP effects, and codec decoders.
#[derive(Debug)]
pub struct AudioServer {
    /// Preserved Phase 0 field: master volume in dB.
    pub master_volume_db: f32,
    buses: BTreeMap<AudioBusKind, AudioBus>,
    bus_effects: BTreeMap<AudioBusKind, Vec<Box<dyn AudioEffect>>>,
    codecs: CodecRegistry,
    mix_scratch: [Vec<[f32; 2]>; 4],
}

impl Default for AudioServer {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioServer {
    /// Initialize audio server with default `Master`, `Music`, `Sfx`, and `Voice` bus hierarchy.
    #[must_use]
    pub fn new() -> Self {
        let mut buses = BTreeMap::new();
        buses.insert(
            AudioBusKind::Master,
            AudioBus::new(AudioBusKind::Master, None),
        );
        buses.insert(
            AudioBusKind::Music,
            AudioBus::new(AudioBusKind::Music, Some(AudioBusKind::Master)),
        );
        buses.insert(
            AudioBusKind::Sfx,
            AudioBus::new(AudioBusKind::Sfx, Some(AudioBusKind::Master)),
        );
        buses.insert(
            AudioBusKind::Voice,
            AudioBus::new(AudioBusKind::Voice, Some(AudioBusKind::Master)),
        );

        let mut bus_effects = BTreeMap::new();
        bus_effects.insert(AudioBusKind::Master, Vec::new());
        bus_effects.insert(AudioBusKind::Music, Vec::new());
        bus_effects.insert(AudioBusKind::Sfx, Vec::new());
        bus_effects.insert(AudioBusKind::Voice, Vec::new());

        Self {
            master_volume_db: 0.0,
            buses,
            bus_effects,
            codecs: CodecRegistry::new(),
            mix_scratch: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
        }
    }

    /// Add a DSP effect to an audio bus.
    pub fn add_bus_effect(&mut self, kind: AudioBusKind, effect: Box<dyn AudioEffect>) {
        self.bus_effects.entry(kind).or_default().push(effect);
    }

    /// Instantiate a Godot `ClassDB`-named [`AudioEffect`] processor by class name.
    ///
    /// Supports all 15 Godot 4 `AudioEffect*` classes (`AudioEffectReverb`, `AudioEffectEQ`,
    /// `AudioEffectCompressor`, `AudioEffectDelay`, `AudioEffectPitchShift`, `AudioEffectPhaser`,
    /// `AudioEffectLowPassFilter`, `AudioEffectBandPassFilter`, `AudioEffectHighPassFilter`,
    /// `AudioEffectChorus`, `AudioEffectAmplify`, `AudioEffectCapture`, `AudioEffectStereoEnhance`,
    /// `AudioEffectLimiter`, and `AudioEffectSpectrumAnalyzer`, plus `AudioEffectFilter` /
    /// `AudioEffectEq3Band` aliases).
    #[must_use]
    pub fn create_effect_by_class_name(class_name: &str) -> Option<Box<dyn AudioEffect>> {
        match class_name {
            "AudioEffectReverb" => Some(Box::new(AudioEffectReverb::default())),
            "AudioEffectEQ" | "AudioEffectEq3Band" | "AudioEffectEQ6" | "AudioEffectEQ10"
            | "AudioEffectEQ21" => Some(Box::new(AudioEffectEq3Band::default())),
            "AudioEffectCompressor" => Some(Box::new(AudioEffectCompressor::default())),
            "AudioEffectDelay" => Some(Box::new(AudioEffectDelay::default())),
            "AudioEffectPitchShift" => Some(Box::new(AudioEffectPitchShift::default())),
            "AudioEffectPhaser" => Some(Box::new(AudioEffectPhaser::default())),
            "AudioEffectLowPassFilter" | "AudioEffectFilter" => {
                Some(Box::new(AudioEffectLowPassFilter::default()))
            }
            "AudioEffectBandPassFilter" => Some(Box::new(AudioEffectBandPassFilter::default())),
            "AudioEffectHighPassFilter" => Some(Box::new(AudioEffectHighPassFilter::default())),
            "AudioEffectChorus" => Some(Box::new(AudioEffectChorus::default())),
            "AudioEffectAmplify" => Some(Box::new(AudioEffectAmplify::default())),
            "AudioEffectCapture" => Some(Box::new(AudioEffectCapture::default())),
            "AudioEffectStereoEnhance" => Some(Box::new(AudioEffectStereoEnhance::default())),
            "AudioEffectLimiter" => Some(Box::new(AudioEffectLimiter::default())),
            "AudioEffectSpectrumAnalyzer" => Some(Box::new(AudioEffectSpectrumAnalyzer::default())),
            _ => None,
        }
    }

    /// Instantiate and append a Godot `ClassDB`-named [`AudioEffect`] onto `kind`.
    pub fn add_bus_effect_by_class_name(&mut self, kind: AudioBusKind, class_name: &str) -> bool {
        if let Some(eff) = Self::create_effect_by_class_name(class_name) {
            self.add_bus_effect(kind, eff);
            true
        } else {
            false
        }
    }

    /// Number of DSP effects currently attached to `kind`.
    #[must_use]
    pub fn bus_effect_count(&self, kind: AudioBusKind) -> usize {
        self.bus_effects.get(&kind).map_or(0, Vec::len)
    }

    /// Remove a DSP effect from an audio bus by index.
    pub fn remove_bus_effect(&mut self, kind: AudioBusKind, index: usize) -> bool {
        match self.bus_effects.get_mut(&kind) {
            Some(effects) if index < effects.len() => {
                effects.remove(index);
                true
            }
            _ => false,
        }
    }

    /// Process audio frames through bus DSP effects, apply gain, and calculate real-time stereo VU meter.
    pub fn process_bus_frames(
        &mut self,
        kind: AudioBusKind,
        frames: &mut [[f32; 2]],
    ) -> BusVuMeter {
        let gain = self.effective_bus_gain(kind);
        let (max_l, max_r, rms_l, rms_r) = run_bus_chain(
            self.bus_effects.get_mut(&kind).map(Vec::as_mut_slice),
            frames,
            gain,
        );

        self.update_bus_metering(kind, max_l, max_r);

        BusVuMeter {
            peak_left_db: linear_to_db(max_l),
            peak_right_db: linear_to_db(max_r),
            rms_left_db: linear_to_db(rms_l),
            rms_right_db: linear_to_db(rms_r),
        }
    }

    /// Mix 3D spatial sources (Doppler + binaural ITD + head-shadow + air-absorption) across
    /// child buses, apply each bus's DSP chain & local mix gain, blend `Area3D` reverb zone
    /// bus sends, and render through the `Master` bus DSP chain into `out_master`.
    ///
    /// Steady-state calls reuse `self.mix_scratch` with zero heap allocations.
    pub fn mix_spatial_scene(
        &mut self,
        listener: &AudioListener3D,
        sources: &mut [SpatialSceneSource<'_>],
        reverb_zones: &mut AcousticReverbZoneBlender,
        sample_rate: f32,
        out_master: &mut [[f32; 2]],
    ) -> SpatialSceneMixReport {
        let n = out_master.len();
        if n == 0 {
            return SpatialSceneMixReport {
                master_vu: BusVuMeter {
                    peak_left_db: -120.0,
                    peak_right_db: -120.0,
                    rms_left_db: -120.0,
                    rms_right_db: -120.0,
                },
                reverb_state: reverb_zones.evaluate_at(listener.position),
                frames_mixed: 0,
            };
        }

        let sr = if sample_rate.is_finite() {
            sample_rate.clamp(8_000.0, 192_000.0)
        } else {
            48_000.0
        };
        let dt_frame = 1.0 / sr;

        for buf in &mut self.mix_scratch {
            buf.clear();
            buf.resize(n, [0.0_f32; 2]);
        }

        for src in sources.iter_mut() {
            let dst = &mut self.mix_scratch[bus_kind_slot(src.bus)];
            for (i, frame_out) in dst.iter_mut().enumerate() {
                let frame_in = src.input_frames.get(i).copied().unwrap_or([0.0, 0.0]);
                let sf = src.player.process_spatial_frame(listener, frame_in);
                frame_out[0] += sf.left;
                frame_out[1] += sf.right;
            }
        }

        // Process child buses (Music, Sfx, Voice) with their local gain + solo/mute state and sum into Master
        let (master_slice, child_slices) = self.mix_scratch.split_at_mut(1);
        for kind in [AudioBusKind::Music, AudioBusKind::Sfx, AudioBusKind::Voice] {
            let child_buf = &mut child_slices[bus_kind_slot(kind) - 1];
            let local_gain = if is_bus_solo_active_in(&self.buses, kind) {
                self.buses.get(&kind).map_or(1.0, AudioBus::linear_gain)
            } else {
                0.0
            };
            let (max_l, max_r, _, _) = run_bus_chain(
                self.bus_effects.get_mut(&kind).map(Vec::as_mut_slice),
                child_buf,
                local_gain,
            );
            if let Some(bus) = self.buses.get_mut(&kind) {
                bus.peak_l = max_l.clamp(0.0, 1.0);
                bus.peak_r = max_r.clamp(0.0, 1.0);
            }

            for (m_frame, c_frame) in master_slice[0].iter_mut().zip(child_buf.iter()) {
                m_frame[0] += c_frame[0];
                m_frame[1] += c_frame[1];
            }
        }

        // Blend Area3D acoustic reverb zone bus sends onto the pre-Master spatial sum in one zero-alloc pass
        reverb_zones.process_block(
            listener.position,
            dt_frame,
            &self.mix_scratch[0],
            out_master,
        );

        // Apply Master bus DSP effects, master gain/mute, and VU metering
        let master_vu = self.process_bus_frames(AudioBusKind::Master, out_master);
        SpatialSceneMixReport {
            master_vu,
            reverb_state: reverb_zones.last_state().clone(),
            frames_mixed: n,
        }
    }

    /// Read bus properties.
    #[must_use]
    pub fn get_bus(&self, kind: AudioBusKind) -> Option<&AudioBus> {
        self.buses.get(&kind)
    }

    /// Set volume in decibels for a given bus.
    pub fn set_bus_volume_db(&mut self, kind: AudioBusKind, db: f32) {
        if let Some(bus) = self.buses.get_mut(&kind) {
            bus.volume_db = db;
            if kind == AudioBusKind::Master {
                self.master_volume_db = db;
            }
        }
    }

    /// Set mute status for a bus.
    pub fn set_bus_mute(&mut self, kind: AudioBusKind, mute: bool) {
        if let Some(bus) = self.buses.get_mut(&kind) {
            bus.mute = mute;
        }
    }

    /// Set solo status for a bus.
    pub fn set_bus_solo(&mut self, kind: AudioBusKind, solo: bool) {
        if let Some(bus) = self.buses.get_mut(&kind) {
            bus.solo = solo;
        }
    }

    /// Update peak metering levels for a bus (clamped to 0.0..=1.0).
    pub fn update_bus_metering(&mut self, kind: AudioBusKind, peak_l: f32, peak_r: f32) {
        if let Some(bus) = self.buses.get_mut(&kind) {
            bus.peak_l = peak_l.clamp(0.0, 1.0);
            bus.peak_r = peak_r.clamp(0.0, 1.0);
        }
    }

    /// Compute cumulative effective linear gain from this bus through all parents to Master.
    ///
    /// Respects mute, solo isolation, and cumulative parent gains.
    #[must_use]
    pub fn effective_bus_gain(&self, kind: AudioBusKind) -> f32 {
        if !is_bus_solo_active_in(&self.buses, kind) {
            return 0.0;
        }

        let mut gain = 1.0;
        let mut curr = Some(kind);
        while let Some(k) = curr {
            if let Some(bus) = self.buses.get(&k) {
                if bus.mute {
                    return 0.0;
                }
                gain *= db_to_linear(bus.volume_db);
                curr = bus.parent;
            } else {
                break;
            }
        }
        gain
    }

    /// Access the registered audio stream codecs.
    #[must_use]
    pub const fn codecs(&self) -> &CodecRegistry {
        &self.codecs
    }

    /// Mutable access to audio codecs registry.
    pub fn codecs_mut(&mut self) -> &mut CodecRegistry {
        &mut self.codecs
    }
}

fn is_bus_solo_active_in(buses: &BTreeMap<AudioBusKind, AudioBus>, kind: AudioBusKind) -> bool {
    if !buses.values().any(|b| b.solo) {
        return true;
    }
    let mut check_bus = Some(kind);
    while let Some(k) = check_bus {
        if let Some(bus) = buses.get(&k) {
            if bus.solo {
                return true;
            }
            check_bus = bus.parent;
        } else {
            break;
        }
    }
    false
}

const fn bus_kind_slot(kind: AudioBusKind) -> usize {
    match kind {
        AudioBusKind::Master => 0,
        AudioBusKind::Music => 1,
        AudioBusKind::Sfx => 2,
        AudioBusKind::Voice => 3,
    }
}

fn run_bus_chain(
    effects: Option<&mut [Box<dyn AudioEffect>]>,
    frames: &mut [[f32; 2]],
    gain: f32,
) -> (f32, f32, f32, f32) {
    if let Some(effect_list) = effects {
        for eff in effect_list.iter_mut() {
            eff.process_block(frames);
        }
    }

    let mut max_l = 0.0_f32;
    let mut max_r = 0.0_f32;
    let mut sum_sq_l = 0.0_f32;
    let mut sum_sq_r = 0.0_f32;

    for frame in frames.iter_mut() {
        let l = frame[0] * gain;
        let r = frame[1] * gain;
        frame[0] = l;
        frame[1] = r;

        let abs_l = l.abs();
        let abs_r = r.abs();
        if abs_l > max_l {
            max_l = abs_l;
        }
        if abs_r > max_r {
            max_r = abs_r;
        }
        sum_sq_l += l * l;
        sum_sq_r += r * r;
    }

    let n = frames.len().max(1) as f32;
    (max_l, max_r, (sum_sq_l / n).sqrt(), (sum_sq_r / n).sqrt())
}

/// Registry of pluggable audio stream decoders.
#[derive(Debug, Default)]
pub struct CodecRegistry {
    decoders: Vec<Box<dyn AudioStreamDecoder>>,
}

impl CodecRegistry {
    /// Create an empty codec registry.
    #[must_use]
    pub fn new() -> Self {
        Self {
            decoders: Vec::new(),
        }
    }

    /// Register a stream decoder.
    pub fn register_decoder(&mut self, decoder: Box<dyn AudioStreamDecoder>) {
        self.decoders
            .retain(|d| d.format_name() != decoder.format_name());
        self.decoders.push(decoder);
    }

    /// Find a registered decoder by format name (e.g. "WAV_PCM", "XMA2").
    #[must_use]
    pub fn get_decoder(&self, format_name: &str) -> Option<&dyn AudioStreamDecoder> {
        self.decoders
            .iter()
            .find(|d| d.format_name() == format_name)
            .map(AsRef::as_ref)
    }

    /// List all registered codec format names.
    #[must_use]
    pub fn supported_formats(&self) -> Vec<&'static str> {
        self.decoders.iter().map(|d| d.format_name()).collect()
    }
}

/// Errors encountered while parsing WAV/RIFF audio container headers.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum WavParseError {
    BufferTooSmall,
    InvalidRiffHeader,
    InvalidWaveFormat,
    MissingFmtChunk,
    MissingDataChunk,
    UnsupportedAudioFormat(u16),
    InvalidChannelCount(u16),
    InvalidSampleRate(u32),
}

impl fmt::Display for WavParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BufferTooSmall => write!(f, "WAV buffer is smaller than minimum 44-byte header"),
            Self::InvalidRiffHeader => write!(f, "Missing RIFF magic header"),
            Self::InvalidWaveFormat => write!(f, "Missing WAVE format identifier"),
            Self::MissingFmtChunk => write!(f, "Missing required 'fmt ' chunk in WAV file"),
            Self::MissingDataChunk => write!(f, "Missing required 'data' chunk in WAV file"),
            Self::UnsupportedAudioFormat(code) => write!(
                f,
                "Unsupported WAV audio format code: {code} (expected 1 for PCM or 3 for IEEE float)"
            ),
            Self::InvalidChannelCount(ch) => write!(f, "Invalid channel count: {ch}"),
            Self::InvalidSampleRate(rate) => write!(f, "Invalid sample rate: {rate}"),
        }
    }
}

impl std::error::Error for WavParseError {}

/// Parsed clean-room WAV/PCM audio stream header.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct WavHeader {
    pub audio_format: u16,
    pub channels: u16,
    pub sample_rate: u32,
    pub byte_rate: u32,
    pub block_align: u16,
    pub bits_per_sample: u16,
    pub data_offset: usize,
    pub data_size: usize,
}

impl WavHeader {
    /// Safe, zero-panic clean-room WAV/RIFF header parser.
    pub fn parse(bytes: &[u8]) -> Result<Self, WavParseError> {
        if bytes.len() < 44 {
            return Err(WavParseError::BufferTooSmall);
        }

        // Check "RIFF"
        if &bytes[0..4] != b"RIFF" {
            return Err(WavParseError::InvalidRiffHeader);
        }

        // Check "WAVE"
        if &bytes[8..12] != b"WAVE" {
            return Err(WavParseError::InvalidWaveFormat);
        }

        let mut offset = 12;
        let mut fmt_info: Option<(u16, u16, u32, u32, u16, u16)> = None;
        let mut data_info: Option<(usize, usize)> = None;

        while offset + 8 <= bytes.len() {
            let chunk_id = &bytes[offset..offset + 4];
            let chunk_size = u32::from_le_bytes([
                bytes[offset + 4],
                bytes[offset + 5],
                bytes[offset + 6],
                bytes[offset + 7],
            ]) as usize;

            let data_start = offset + 8;
            if chunk_id == b"fmt " {
                if chunk_size < 16 || data_start + 16 > bytes.len() {
                    return Err(WavParseError::BufferTooSmall);
                }
                let audio_format = u16::from_le_bytes([bytes[data_start], bytes[data_start + 1]]);
                if audio_format != 1 && audio_format != 3 {
                    return Err(WavParseError::UnsupportedAudioFormat(audio_format));
                }
                let channels = u16::from_le_bytes([bytes[data_start + 2], bytes[data_start + 3]]);
                if channels == 0 || channels > 8 {
                    return Err(WavParseError::InvalidChannelCount(channels));
                }
                let sample_rate = u32::from_le_bytes([
                    bytes[data_start + 4],
                    bytes[data_start + 5],
                    bytes[data_start + 6],
                    bytes[data_start + 7],
                ]);
                if sample_rate == 0 || sample_rate > 192_000 {
                    return Err(WavParseError::InvalidSampleRate(sample_rate));
                }
                let byte_rate = u32::from_le_bytes([
                    bytes[data_start + 8],
                    bytes[data_start + 9],
                    bytes[data_start + 10],
                    bytes[data_start + 11],
                ]);
                let block_align =
                    u16::from_le_bytes([bytes[data_start + 12], bytes[data_start + 13]]);
                let bits_per_sample =
                    u16::from_le_bytes([bytes[data_start + 14], bytes[data_start + 15]]);

                fmt_info = Some((
                    audio_format,
                    channels,
                    sample_rate,
                    byte_rate,
                    block_align,
                    bits_per_sample,
                ));
            } else if chunk_id == b"data" {
                let actual_size = chunk_size.min(bytes.len().saturating_sub(data_start));
                data_info = Some((data_start, actual_size));
                break;
            }

            // Word-aligned chunk advancing
            let padded_size = (chunk_size + 1) & !1;
            offset = data_start.saturating_add(padded_size);
        }

        let (audio_format, channels, sample_rate, byte_rate, block_align, bits_per_sample) =
            fmt_info.ok_or(WavParseError::MissingFmtChunk)?;
        let (data_offset, data_size) = data_info.ok_or(WavParseError::MissingDataChunk)?;

        Ok(Self {
            audio_format,
            channels,
            sample_rate,
            byte_rate,
            block_align,
            bits_per_sample,
            data_offset,
            data_size,
        })
    }

    /// Compute total sound duration in seconds.
    #[must_use]
    pub fn duration_seconds(&self) -> f32 {
        if self.byte_rate > 0 {
            (self.data_size as f32) / (self.byte_rate as f32)
        } else {
            0.0
        }
    }
}

impl AudioStreamDecoder for WavHeader {
    fn format_name(&self) -> &'static str {
        "WAV_PCM"
    }

    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn channels(&self) -> u16 {
        self.channels
    }
}

/// Pluggable adapter and metadata descriptor for Xbox 360 / Retail Game Archive ported audio (XMA2).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct XmaStreamAdapter {
    pub channels: u16,
    pub sample_rate: u32,
    pub block_size_bytes: u32,
    pub packet_count: u32,
    pub loop_start_sample: u32,
    pub loop_end_sample: u32,
}

impl XmaStreamAdapter {
    /// Create an XMA2 stream adapter descriptor.
    #[must_use]
    pub const fn new(
        channels: u16,
        sample_rate: u32,
        block_size_bytes: u32,
        packet_count: u32,
    ) -> Self {
        Self {
            channels,
            sample_rate,
            block_size_bytes,
            packet_count,
            loop_start_sample: 0,
            loop_end_sample: 0,
        }
    }
}

impl AudioStreamDecoder for XmaStreamAdapter {
    fn format_name(&self) -> &'static str {
        "XMA2"
    }

    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn channels(&self) -> u16 {
        self.channels
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn db_linear_roundtrip() {
        assert_eq!(db_to_linear(0.0), 1.0);
        assert!((db_to_linear(-6.0206) - 0.5).abs() < 1e-4);
        assert!((db_to_linear(6.0206) - 2.0).abs() < 1e-4);
        assert_eq!(db_to_linear(-140.0), 0.0);

        assert!((linear_to_db(1.0) - 0.0).abs() < 1e-5);
        assert!((linear_to_db(0.5) - (-6.0206)).abs() < 1e-3);
    }

    #[test]
    fn bus_routing_and_effective_gain() {
        let mut server = AudioServer::new();
        assert_eq!(server.effective_bus_gain(AudioBusKind::Sfx), 1.0);

        // Lower master by -6 dB (~0.5 gain)
        server.set_bus_volume_db(AudioBusKind::Master, -6.0206);
        assert_eq!(server.master_volume_db, -6.0206);

        // Lower SFX by -6 dB (~0.5 gain)
        server.set_bus_volume_db(AudioBusKind::Sfx, -6.0206);

        // Combined effective SFX gain should be ~0.25 (0.5 * 0.5)
        let eff_sfx = server.effective_bus_gain(AudioBusKind::Sfx);
        assert!((eff_sfx - 0.25).abs() < 1e-3);

        // Mute master -> all children silenced
        server.set_bus_mute(AudioBusKind::Master, true);
        assert_eq!(server.effective_bus_gain(AudioBusKind::Sfx), 0.0);
        assert_eq!(server.effective_bus_gain(AudioBusKind::Music), 0.0);

        // Unmute master, solo Music -> SFX should be silenced
        server.set_bus_mute(AudioBusKind::Master, false);
        server.set_bus_solo(AudioBusKind::Music, true);
        assert_eq!(server.effective_bus_gain(AudioBusKind::Sfx), 0.0);
        assert!(server.effective_bus_gain(AudioBusKind::Music) > 0.0);
    }

    #[test]
    fn wav_header_cleanroom_parser() {
        // Construct a synthetic 44-byte standard 16-bit 44.1kHz Stereo PCM WAV file
        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36u32 + 100u32).to_le_bytes()); // File size - 8
        wav.extend_from_slice(b"WAVE");

        // fmt chunk
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&16u32.to_le_bytes()); // fmt chunk size
        wav.extend_from_slice(&1u16.to_le_bytes()); // PCM format
        wav.extend_from_slice(&2u16.to_le_bytes()); // 2 channels
        wav.extend_from_slice(&44100u32.to_le_bytes()); // Sample rate
        wav.extend_from_slice(&(44100u32 * 4).to_le_bytes()); // Byte rate
        wav.extend_from_slice(&4u16.to_le_bytes()); // Block align
        wav.extend_from_slice(&16u16.to_le_bytes()); // Bits per sample

        // data chunk
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&100u32.to_le_bytes()); // Data size
        wav.resize(wav.len() + 100, 0); // 100 sample bytes

        let parsed = WavHeader::parse(&wav).expect("WAV parsing must succeed");
        assert_eq!(parsed.audio_format, 1);
        assert_eq!(parsed.channels, 2);
        assert_eq!(parsed.sample_rate, 44100);
        assert_eq!(parsed.bits_per_sample, 16);
        assert_eq!(parsed.data_size, 100);
        assert_eq!(parsed.data_offset, 44);
        assert!(parsed.duration_seconds() > 0.0);
    }

    #[test]
    fn codec_registry_and_xma_adapter() {
        let mut registry = CodecRegistry::new();
        let xma = XmaStreamAdapter::new(6, 48000, 2048, 120);
        registry.register_decoder(Box::new(xma));

        assert_eq!(registry.supported_formats(), vec!["XMA2"]);
        let dec = registry.get_decoder("XMA2").expect("decoder found");
        assert_eq!(dec.format_name(), "XMA2");
        assert_eq!(dec.channels(), 6);
        assert_eq!(dec.sample_rate(), 48000);
    }

    #[test]
    fn dsp_effects_processing_and_limiter() {
        let mut limiter = AudioEffectLimiter::new(-6.0); // -6 dB threshold (~0.5 linear)
        // High amplitude input
        let mut out_l = 0.0;
        let mut out_r = 0.0;
        for _ in 0..100 {
            let (l, r) = limiter.process_stereo(2.0, -2.0);
            out_l = l;
            out_r = r;
        }

        // Limiter must have clamped signal below ceiling
        assert!(out_l <= 0.6);
        assert!(out_r.abs() <= 0.6);
    }

    #[test]
    fn bus_dsp_frames_processing_and_vu_metering() {
        let mut server = AudioServer::new();
        server.add_bus_effect(AudioBusKind::Sfx, Box::new(AudioEffectLimiter::new(0.0)));

        let mut frames = vec![[0.8, 0.6]; 128];
        let vu = server.process_bus_frames(AudioBusKind::Sfx, &mut frames);

        assert!(vu.peak_left_db <= 0.1);
        assert!(vu.peak_right_db <= 0.1);
        assert!(vu.rms_left_db > -10.0);
    }

    #[test]
    fn bus_full_godot_effect_suite_integration() {
        let mut server = AudioServer::new();
        let capture = AudioEffectCapture::new(0.25, 48_000.0);
        let capture_reader = capture.ring_buffer();

        server.add_bus_effect(
            AudioBusKind::Master,
            Box::new(AudioEffectHighPassFilter::new(40.0)),
        );
        server.add_bus_effect(
            AudioBusKind::Master,
            Box::new(AudioEffectCompressor::new(-10.0, 3.0)),
        );
        server.add_bus_effect(
            AudioBusKind::Master,
            Box::new(AudioEffectStereoEnhance::new(1.2, 4.0, 0.2)),
        );
        server.add_bus_effect(
            AudioBusKind::Master,
            Box::new(AudioEffectDelay::new(1.0, 120.0)),
        );
        server.add_bus_effect(AudioBusKind::Master, Box::new(AudioEffectAmplify::new(1.5)));
        server.add_bus_effect(
            AudioBusKind::Master,
            Box::new(AudioEffectSpectrumAnalyzer::default()),
        );
        server.add_bus_effect(AudioBusKind::Master, Box::new(capture));
        server.add_bus_effect(
            AudioBusKind::Master,
            Box::new(AudioEffectLimiter::new(-0.5)),
        );

        let mut frames: Vec<[f32; 2]> = (0..512)
            .map(|i| {
                let s = (std::f32::consts::TAU * 440.0 * (i as f32) / 48_000.0).sin() * 0.7;
                [s, s]
            })
            .collect();
        let vu = server.process_bus_frames(AudioBusKind::Master, &mut frames);

        assert!(vu.peak_left_db <= 0.0 && vu.peak_right_db <= 0.0);
        assert!(frames.iter().all(|f| f[0].is_finite() && f[1].is_finite()));
        assert_eq!(capture_reader.available_read(), 512);
    }

    #[test]
    fn audio_server_classdb_effect_factory_and_spatial_scene_mix() {
        let mut server = AudioServer::new();
        let class_names = [
            "AudioEffectReverb",
            "AudioEffectEQ",
            "AudioEffectCompressor",
            "AudioEffectDelay",
            "AudioEffectPitchShift",
            "AudioEffectPhaser",
            "AudioEffectLowPassFilter",
            "AudioEffectBandPassFilter",
            "AudioEffectHighPassFilter",
            "AudioEffectChorus",
            "AudioEffectAmplify",
            "AudioEffectCapture",
            "AudioEffectStereoEnhance",
            "AudioEffectLimiter",
            "AudioEffectSpectrumAnalyzer",
        ];

        for name in class_names {
            assert!(
                server.add_bus_effect_by_class_name(AudioBusKind::Sfx, name),
                "Factory must instantiate {name}"
            );
        }
        assert_eq!(server.bus_effect_count(AudioBusKind::Sfx), 15);
        assert!(AudioServer::create_effect_by_class_name("UnknownAudioEffect").is_none());

        // Spatial scene mixing: 3D emitter with Doppler + binaural ITD + Area3D reverb zone + Master limiter
        let mut mix_server = AudioServer::new();
        assert!(
            mix_server.add_bus_effect_by_class_name(AudioBusKind::Master, "AudioEffectLimiter")
        );

        let listener = AudioListener3D::default();
        let mut sfx_player = AudioStreamPlayer3D::new();
        sfx_player.position = bevy_math::Vec3::new(3.0, 0.0, 0.0); // Right side
        sfx_player.doppler_tracking = true;
        sfx_player.velocity = bevy_math::Vec3::new(-30.0, 0.0, 0.0);

        let mut zones = AcousticReverbZoneBlender::new(48_000.0);
        zones.smoothing_time_secs = 0.0;
        zones.add_zone(
            AcousticReverbZone::sphere("Arena", "ReverbArena", bevy_math::Vec3::ZERO, 10.0, 2.0)
                .with_reverb_params(1, 0.5, 0.8, 0.4),
        );

        let sfx_input: Vec<[f32; 2]> = (0..1024)
            .map(|i| {
                let s = (std::f32::consts::TAU * 500.0 * (i as f32) / 48_000.0).sin() * 0.6;
                [s, s]
            })
            .collect();

        let mut out_master = vec![[0.0; 2]; 1024];
        let mut sources = [SpatialSceneSource {
            player: &mut sfx_player,
            bus: AudioBusKind::Sfx,
            input_frames: &sfx_input,
        }];
        let report = mix_server.mix_spatial_scene(
            &listener,
            &mut sources,
            &mut zones,
            48_000.0,
            &mut out_master,
        );

        assert_eq!(report.frames_mixed, 1024);
        assert_eq!(
            report.reverb_state.primary_bus.as_deref(),
            Some("ReverbArena")
        );
        assert!(report.master_vu.peak_left_db <= 0.0 && report.master_vu.peak_right_db <= 0.0);
        assert!(report.master_vu.rms_right_db > report.master_vu.rms_left_db);
        assert!(
            out_master
                .iter()
                .all(|f| f[0].is_finite() && f[1].is_finite())
        );

        // Steady-state zero-reallocation proof over 32 consecutive blocks
        let scratch_ptrs: [(*const [f32; 2], usize); 4] = std::array::from_fn(|i| {
            (
                mix_server.mix_scratch[i].as_ptr(),
                mix_server.mix_scratch[i].capacity(),
            )
        });
        let sends_ptr = zones.last_state().sends.as_ptr();
        let sends_cap = zones.last_state().sends.capacity();
        for _ in 0..32 {
            let mut sources_step = [SpatialSceneSource {
                player: &mut sfx_player,
                bus: AudioBusKind::Sfx,
                input_frames: &sfx_input,
            }];
            let rep = mix_server.mix_spatial_scene(
                &listener,
                &mut sources_step,
                &mut zones,
                48_000.0,
                &mut out_master,
            );
            assert_eq!(rep.frames_mixed, 1024);
        }
        for (i, &(ptr, cap)) in scratch_ptrs.iter().enumerate() {
            assert_eq!(mix_server.mix_scratch[i].as_ptr(), ptr);
            assert_eq!(mix_server.mix_scratch[i].capacity(), cap);
        }
        assert_eq!(zones.last_state().sends.as_ptr(), sends_ptr);
        assert_eq!(zones.last_state().sends.capacity(), sends_cap);
    }

    #[test]
    fn fast_dsp_transcendentals_match_libm_within_tight_bounds() {
        // fast_tanh_f32: exact at NaN/Inf, < 2e-6 on [-10, 10]
        assert!(fast_tanh_f32(f32::NAN).is_nan());
        assert_eq!(fast_tanh_f32(f32::INFINITY), 1.0);
        assert_eq!(fast_tanh_f32(f32::NEG_INFINITY), -1.0);
        let mut max_tanh_err = 0.0_f32;
        for i in -1000..=1000 {
            let x = (i as f32) * 0.01;
            max_tanh_err = max_tanh_err.max((fast_tanh_f32(x) - x.tanh()).abs());
        }
        assert!(max_tanh_err < 2e-6, "max_tanh_err={max_tanh_err:.3e}");

        // fast_tan_pi_f32: < 1e-6 relative error (near 6.31 at u=0.45) across u in (0, 0.45]
        let mut max_tan_rel_err = 0.0_f32;
        for i in 1..=450 {
            let u = (i as f32) * 0.001;
            let want = (std::f32::consts::PI * u).tan();
            let rel = (fast_tan_pi_f32(u) - want).abs() / want.abs().max(1.0);
            max_tan_rel_err = max_tan_rel_err.max(rel);
        }
        assert!(max_tan_rel_err < 1e-6, "max_tan_rel_err={max_tan_rel_err:.3e}");

        // fast_sin_cos_tau: < 2e-6 across [0, TAU)
        let mut max_sc_err = 0.0_f32;
        for i in 0..1024 {
            let p = std::f32::consts::TAU * (i as f32) / 1024.0;
            let (s, c) = fast_sin_cos_tau(p);
            let (ws, wc) = p.sin_cos();
            max_sc_err = max_sc_err.max((s - ws).abs()).max((c - wc).abs());
        }
        assert!(max_sc_err < 2e-6, "max_sc_err={max_sc_err:.3e}");

        // fast_atan2_f32: < 1e-4 rad across all quadrants + (0, 0)
        assert_eq!(fast_atan2_f32(0.0, 0.0), 0.0);
        let mut max_at_err = 0.0_f32;
        for i in 0..1024 {
            let a = std::f32::consts::TAU * (i as f32) / 1024.0;
            let (y, x) = a.sin_cos();
            let err = (fast_atan2_f32(y, x) - y.atan2(x)).abs();
            max_at_err = max_at_err.max(err);
        }
        assert!(max_at_err < 1e-4, "max_at_err={max_at_err:.3e}");
    }
}
