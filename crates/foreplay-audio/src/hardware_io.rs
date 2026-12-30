//! Lock-free real-time audio output engine via `cpal 0.18.2` and lock-free SPSC ringbuffer.
//!
//! Provides `CpalAudioDriver` which connects to the platform default audio output device
//! or transparently falls back to `AudioOutputBackend::HeadlessVirtual` for headless test/CI
//! execution without failing.

#[cfg(not(target_os = "hermit"))]
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
#[cfg(not(target_os = "hermit"))]
use cpal::{SampleFormat, StreamConfig};

/// The stream handle the driver keeps alive. SexOS (`hermit` std target) has no cpal
/// backend: the host program drains [`AudioRingBuffer`] into its own sound ring.
#[cfg(not(target_os = "hermit"))]
type OutputStream = cpal::Stream;
#[cfg(target_os = "hermit")]
#[derive(Debug)]
enum OutputStream {}
use std::fmt;
#[cfg(any(not(target_os = "hermit"), test))]
use std::ffi::OsStr;
#[cfg(any(target_os = "linux", test))]
use std::path::Path;
use std::sync::Arc;
#[cfg(not(target_os = "hermit"))]
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// Pack an interleaved stereo sample `[f32; 2]` into an atomic 64-bit integer.
#[inline]
fn pack_stereo(sample: [f32; 2]) -> u64 {
    let l_bits = sample[0].to_bits() as u64;
    let r_bits = (sample[1].to_bits() as u64) << 32;
    l_bits | r_bits
}

/// Unpack an atomic 64-bit integer into an interleaved stereo sample `[f32; 2]`.
#[inline]
fn unpack_stereo(packed: u64) -> [f32; 2] {
    let l = f32::from_bits(packed as u32);
    let r = f32::from_bits((packed >> 32) as u32);
    [l, r]
}

/// Lock-free Single-Producer Single-Consumer (SPSC) stereo audio ringbuffer.
///
/// Implements lock-free atomic transfers between game loop threads and hardware
/// real-time audio callback threads without lock contention or allocations.
pub struct AudioRingBuffer {
    buffer: Box<[AtomicU64]>,
    capacity: usize,
    head: AtomicUsize,
    tail: AtomicUsize,
}

impl fmt::Debug for AudioRingBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AudioRingBuffer")
            .field("capacity", &self.capacity)
            .field("available_read", &self.available_read())
            .field("available_write", &self.available_write())
            .finish()
    }
}

impl AudioRingBuffer {
    /// Create a new SPSC ringbuffer with the given frame capacity.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(16);
        let mut v = Vec::with_capacity(cap);
        for _ in 0..cap {
            v.push(AtomicU64::new(0));
        }

        Self {
            buffer: v.into_boxed_slice(),
            capacity: cap,
            head: AtomicUsize::new(0),
            tail: AtomicUsize::new(0),
        }
    }

    /// Buffer capacity in stereo frames.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Number of available frames ready to be read.
    #[must_use]
    pub fn available_read(&self) -> usize {
        let head = self.head.load(Ordering::Acquire);
        let tail = self.tail.load(Ordering::Acquire);
        head.saturating_sub(tail)
    }

    /// Number of free frame slots available for writing.
    #[must_use]
    pub fn available_write(&self) -> usize {
        self.capacity.saturating_sub(self.available_read())
    }

    /// Whether the ringbuffer is currently empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.available_read() == 0
    }

    /// Whether the ringbuffer is full.
    #[must_use]
    pub fn is_full(&self) -> bool {
        self.available_write() == 0
    }

    /// Push a single stereo sample frame. Returns `false` if buffer is full.
    pub fn push(&self, sample: [f32; 2]) -> bool {
        let head = self.head.load(Ordering::Acquire);
        let tail = self.tail.load(Ordering::Acquire);

        if head.saturating_sub(tail) >= self.capacity {
            return false;
        }

        let idx = head % self.capacity;
        self.buffer[idx].store(pack_stereo(sample), Ordering::Release);
        self.head.store(head + 1, Ordering::Release);
        true
    }

    /// Pop a single stereo sample frame. Returns `None` if buffer is empty.
    pub fn pop(&self) -> Option<[f32; 2]> {
        let tail = self.tail.load(Ordering::Acquire);
        let head = self.head.load(Ordering::Acquire);

        if tail >= head {
            return None;
        }

        let idx = tail % self.capacity;
        let packed = self.buffer[idx].load(Ordering::Acquire);
        self.tail.store(tail + 1, Ordering::Release);
        Some(unpack_stereo(packed))
    }

    /// Batch push slice of stereo frames. Returns count of frames actually pushed.
    pub fn push_slice(&self, samples: &[[f32; 2]]) -> usize {
        let mut count = 0;
        for &s in samples {
            if !self.push(s) {
                break;
            }
            count += 1;
        }
        count
    }

    /// Batch pop stereo frames into destination buffer. Fills missing samples with silence `[0.0, 0.0]`.
    pub fn pop_slice(&self, out: &mut [[f32; 2]]) -> usize {
        let mut popped = 0;
        for slot in out.iter_mut() {
            if let Some(s) = self.pop() {
                *slot = s;
                popped += 1;
            } else {
                *slot = [0.0, 0.0];
            }
        }
        popped
    }

    /// Clear all pending frames in the buffer.
    pub fn clear(&self) {
        let head = self.head.load(Ordering::Acquire);
        self.tail.store(head, Ordering::Release);
    }
}

/// Active audio backend mode.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AudioOutputBackend {
    /// Live hardware audio output via CPAL.
    CpalHardware,
    /// Headless virtual audio backend (used in CI, automated tests, or headless servers).
    HeadlessVirtual,
}

/// Real-time audio driver managing hardware device streams and ringbuffer synchronization.
pub struct CpalAudioDriver {
    backend: AudioOutputBackend,
    sample_rate: u32,
    channels: u16,
    ring_buffer: Arc<AudioRingBuffer>,
    #[allow(dead_code)]
    stream: Option<OutputStream>,
}

impl fmt::Debug for CpalAudioDriver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CpalAudioDriver")
            .field("backend", &self.backend)
            .field("sample_rate", &self.sample_rate)
            .field("channels", &self.channels)
            .field("has_active_stream", &self.stream.is_some())
            .field("ring_buffer", &self.ring_buffer)
            .finish()
    }
}

#[cfg(not(target_os = "hermit"))]
static CPAL_INIT_MUTEX: Mutex<()> = Mutex::new(());

#[cfg(any(not(target_os = "hermit"), test))]
fn headless_audio_env_disabled(val: Option<&OsStr>) -> bool {
    let Some(s) = val.and_then(OsStr::to_str) else {
        return false;
    };
    matches!(
        s.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

#[cfg(any(target_os = "linux", test))]
fn dir_has_alsa_playback_pcm(snd_dir: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(snd_dir) else {
        return false;
    };
    entries.flatten().any(|entry| {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            return false;
        };
        name_str.starts_with("pcmC") && name_str.ends_with('p')
    })
}

#[cfg(any(target_os = "linux", test))]
fn non_empty_env_set(val: Option<&OsStr>) -> bool {
    val.and_then(OsStr::to_str)
        .is_some_and(|s| !s.trim().is_empty())
}

#[cfg(any(target_os = "linux", test))]
fn linux_has_playback_endpoint_with(
    snd_dir: &Path,
    etc_asound_conf: &Path,
    home_dir: Option<&Path>,
    alsa_config_path: Option<&OsStr>,
    pulse_server: Option<&OsStr>,
    pipewire_remote: Option<&OsStr>,
    xdg_runtime_dir: Option<&Path>,
) -> bool {
    if non_empty_env_set(pulse_server) || non_empty_env_set(pipewire_remote) {
        return true;
    }
    if let Some(cfg) = alsa_config_path.filter(|v| !v.is_empty())
        && Path::new(cfg).is_file()
    {
        return true;
    }
    if etc_asound_conf.is_file() {
        return true;
    }
    if let Some(home) = home_dir
        && home.join(".asoundrc").is_file()
    {
        return true;
    }
    if let Some(runtime_dir) = xdg_runtime_dir
        && (runtime_dir.join("pulse").join("native").exists()
            || runtime_dir.join("pipewire-0").exists())
    {
        return true;
    }
    dir_has_alsa_playback_pcm(snd_dir)
}

#[cfg(target_os = "linux")]
fn linux_has_playback_endpoint() -> bool {
    let home = std::env::var_os("HOME").map(std::path::PathBuf::from);
    let xdg = std::env::var_os("XDG_RUNTIME_DIR").map(std::path::PathBuf::from);
    let alsa_cfg = std::env::var_os("ALSA_CONFIG_PATH");
    let pulse = std::env::var_os("PULSE_SERVER");
    let pipewire = std::env::var_os("PIPEWIRE_REMOTE");
    linux_has_playback_endpoint_with(
        Path::new("/dev/snd"),
        Path::new("/etc/asound.conf"),
        home.as_deref(),
        alsa_cfg.as_deref(),
        pulse.as_deref(),
        pipewire.as_deref(),
        xdg.as_deref(),
    )
}

impl CpalAudioDriver {
    /// Buffer frame capacity (approx 100ms at 48kHz).
    pub const DEFAULT_BUFFER_FRAMES: usize = 4800;

    /// Attempt to initialize the default OS audio output device via CPAL.
    ///
    /// If an audio device is unavailable, unpermitted, or fails to initialize,
    /// transparently falls back to `AudioOutputBackend::HeadlessVirtual`.
    #[must_use]
    pub fn try_start_default_output(target_sample_rate: u32) -> Self {
        let ring_buffer = Arc::new(AudioRingBuffer::new(Self::DEFAULT_BUFFER_FRAMES));

        // Attempt CPAL hardware stream setup
        if let Some(driver) =
            Self::try_init_cpal_hardware(target_sample_rate, Arc::clone(&ring_buffer))
        {
            return driver;
        }

        // Fallback to HeadlessVirtual backend
        Self {
            backend: AudioOutputBackend::HeadlessVirtual,
            sample_rate: target_sample_rate,
            channels: 2,
            ring_buffer,
            stream: None,
        }
    }

    /// Explicitly initialize a headless virtual audio driver for tests and benchmarking.
    #[must_use]
    pub fn new_virtual(sample_rate: u32) -> Self {
        Self {
            backend: AudioOutputBackend::HeadlessVirtual,
            sample_rate,
            channels: 2,
            ring_buffer: Arc::new(AudioRingBuffer::new(Self::DEFAULT_BUFFER_FRAMES)),
            stream: None,
        }
    }

    #[cfg(target_os = "hermit")]
    fn try_init_cpal_hardware(
        _target_sample_rate: u32,
        _ring_buffer: Arc<AudioRingBuffer>,
    ) -> Option<Self> {
        None
    }

    #[cfg(not(target_os = "hermit"))]
    fn try_init_cpal_hardware(
        target_sample_rate: u32,
        ring_buffer: Arc<AudioRingBuffer>,
    ) -> Option<Self> {
        // Explicit opt-out for headless runs on any OS (`FOREPLAY_HEADLESS_AUDIO=1|true|yes|on`).
        if headless_audio_env_disabled(std::env::var_os("FOREPLAY_HEADLESS_AUDIO").as_deref()) {
            return None;
        }
        // On headless Linux (e.g. CI runners without /dev/snd/pcmC*p, PipeWire, PulseAudio, or
        // ALSA config), skip libasound completely so cpal 0.18.2 never cycles AlsaContext 0->1->0
        // and calls non-thread-safe snd_config_update_free_global() (SIGSEGV).
        #[cfg(target_os = "linux")]
        if !linux_has_playback_endpoint() {
            return None;
        }
        // Serialize CPAL/ALSA context creation + teardown across threads so concurrent callers
        // cannot race AlsaContext::new()/drop() (`snd_config_update_free_global()`).
        let _guard = CPAL_INIT_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        let host = cpal::default_host();
        let device = host.default_output_device()?;
        let default_config = device.default_output_config().ok()?;

        let sample_rate = if default_config.sample_rate() > 0 {
            default_config.sample_rate()
        } else {
            target_sample_rate
        };

        let config = StreamConfig {
            channels: 2,
            sample_rate,
            buffer_size: cpal::BufferSize::Default,
        };

        let err_fn = |err| {
            eprintln!("Audio stream error: {err}");
        };

        let rb_clone = Arc::clone(&ring_buffer);
        let sample_format = default_config.sample_format();

        let stream_result = match sample_format {
            SampleFormat::F32 => device.build_output_stream(
                config,
                move |data: &mut [f32], _: &cpal::OutputCallbackInfo| {
                    for chunk in data.chunks_exact_mut(2) {
                        let frame = rb_clone.pop().unwrap_or([0.0, 0.0]);
                        chunk[0] = frame[0];
                        chunk[1] = frame[1];
                    }
                },
                err_fn,
                None,
            ),
            SampleFormat::I16 => device.build_output_stream(
                config,
                move |data: &mut [i16], _: &cpal::OutputCallbackInfo| {
                    for chunk in data.chunks_exact_mut(2) {
                        let frame = rb_clone.pop().unwrap_or([0.0, 0.0]);
                        chunk[0] = (frame[0].clamp(-1.0, 1.0) * 32767.0).round() as i16;
                        chunk[1] = (frame[1].clamp(-1.0, 1.0) * 32767.0).round() as i16;
                    }
                },
                err_fn,
                None,
            ),
            SampleFormat::U16 => device.build_output_stream(
                config,
                move |data: &mut [u16], _: &cpal::OutputCallbackInfo| {
                    for chunk in data.chunks_exact_mut(2) {
                        let frame = rb_clone.pop().unwrap_or([0.0, 0.0]);
                        let l_u16 =
                            (((frame[0].clamp(-1.0, 1.0) + 1.0) * 0.5) * 65535.0).round() as u16;
                        let r_u16 =
                            (((frame[1].clamp(-1.0, 1.0) + 1.0) * 0.5) * 65535.0).round() as u16;
                        chunk[0] = l_u16;
                        chunk[1] = r_u16;
                    }
                },
                err_fn,
                None,
            ),
            _ => return None,
        };

        if let Ok(stream) = stream_result
            && stream.play().is_ok()
        {
            return Some(Self {
                backend: AudioOutputBackend::CpalHardware,
                sample_rate,
                channels: 2,
                ring_buffer,
                stream: Some(stream),
            });
        }

        None
    }

    /// Active audio backend (Hardware or Virtual).
    #[must_use]
    pub const fn backend(&self) -> AudioOutputBackend {
        self.backend
    }

    /// Active hardware or virtual sample rate.
    #[must_use]
    pub const fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Number of output channels (always stereo = 2).
    #[must_use]
    pub const fn channels(&self) -> u16 {
        self.channels
    }

    /// Reference to the internal lock-free ringbuffer.
    #[must_use]
    pub fn ring_buffer(&self) -> &Arc<AudioRingBuffer> {
        &self.ring_buffer
    }

    /// Whether this driver is in headless virtual mode.
    #[must_use]
    pub fn is_virtual(&self) -> bool {
        matches!(self.backend, AudioOutputBackend::HeadlessVirtual)
    }

    /// Whether this driver is connected to live hardware output.
    #[must_use]
    pub fn is_hardware(&self) -> bool {
        matches!(self.backend, AudioOutputBackend::CpalHardware)
    }

    /// Push stereo audio frames into the output stream queue.
    pub fn push_frames(&self, frames: &[[f32; 2]]) -> usize {
        self.ring_buffer.push_slice(frames)
    }

    /// Drain a specified number of frames from the ringbuffer in headless virtual mode.
    pub fn pump_virtual(&self, num_frames: usize) -> Vec<[f32; 2]> {
        let mut out = vec![[0.0, 0.0]; num_frames];
        self.ring_buffer.pop_slice(&mut out);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ring_buffer_push_pop_order() {
        let rb = AudioRingBuffer::new(64);
        assert!(rb.is_empty());
        assert_eq!(rb.available_read(), 0);
        assert_eq!(rb.available_write(), 64);

        let s1 = [0.1, -0.1];
        let s2 = [0.5, -0.5];
        assert!(rb.push(s1));
        assert!(rb.push(s2));

        assert_eq!(rb.available_read(), 2);
        assert!(!rb.is_empty());

        let p1 = rb.pop().expect("pop s1");
        assert_eq!(p1, s1);
        let p2 = rb.pop().expect("pop s2");
        assert_eq!(p2, s2);

        assert!(rb.is_empty());
        assert_eq!(rb.pop(), None);
    }

    #[test]
    fn test_ring_buffer_capacity_and_overflow() {
        let cap = 16;
        let rb = AudioRingBuffer::new(cap);

        for i in 0..cap {
            let sample = [(i as f32) * 0.1, -(i as f32) * 0.1];
            assert!(rb.push(sample));
        }

        assert!(rb.is_full());
        assert_eq!(rb.available_write(), 0);
        assert_eq!(rb.available_read(), cap);

        // Attempting to push when full returns false and does not corrupt data
        assert!(!rb.push([9.9, 9.9]));

        // Pop one, now write slot available
        assert!(rb.pop().is_some());
        assert!(!rb.is_full());
        assert_eq!(rb.available_write(), 1);
        assert!(rb.push([1.0, 1.0]));
    }

    #[test]
    fn test_ring_buffer_slice_batch_operations() {
        let rb = AudioRingBuffer::new(32);
        let input = vec![[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]];

        let pushed = rb.push_slice(&input);
        assert_eq!(pushed, 3);
        assert_eq!(rb.available_read(), 3);

        let mut output = vec![[0.0, 0.0]; 5];
        let popped = rb.pop_slice(&mut output);
        assert_eq!(popped, 3);

        assert_eq!(output[0], [0.1, 0.2]);
        assert_eq!(output[1], [0.3, 0.4]);
        assert_eq!(output[2], [0.5, 0.6]);
        // Underflow samples must be filled with silence
        assert_eq!(output[3], [0.0, 0.0]);
        assert_eq!(output[4], [0.0, 0.0]);
    }

    #[test]
    fn test_ring_buffer_clear() {
        let rb = AudioRingBuffer::new(32);
        rb.push([0.5, 0.5]);
        rb.push([0.8, 0.8]);
        assert_eq!(rb.available_read(), 2);

        rb.clear();
        assert!(rb.is_empty());
        assert_eq!(rb.available_read(), 0);
        assert_eq!(rb.pop(), None);
    }

    #[test]
    fn test_cpal_driver_virtual_pipeline() {
        let driver = CpalAudioDriver::new_virtual(48000);
        assert!(driver.is_virtual());
        assert!(!driver.is_hardware());
        assert_eq!(driver.sample_rate(), 48000);
        assert_eq!(driver.channels(), 2);
        assert_eq!(driver.backend(), AudioOutputBackend::HeadlessVirtual);

        let frames = vec![[0.25, -0.25]; 128];
        let pushed = driver.push_frames(&frames);
        assert_eq!(pushed, 128);

        let pumped = driver.pump_virtual(128);
        assert_eq!(pumped.len(), 128);
        assert_eq!(pumped[0], [0.25, -0.25]);
    }

    #[test]
    fn test_cpal_driver_try_start_default_output() {
        // Must succeed without panic on any platform, falling back to HeadlessVirtual if no OS device
        let driver = CpalAudioDriver::try_start_default_output(48000);
        assert!(driver.sample_rate() > 0);
        assert_eq!(driver.channels(), 2);
    }

    #[test]
    fn test_headless_audio_probe_skips_cpal_without_linux_endpoints() {
        assert!(headless_audio_env_disabled(Some(OsStr::new("1"))));
        assert!(headless_audio_env_disabled(Some(OsStr::new("TRUE"))));
        assert!(!headless_audio_env_disabled(Some(OsStr::new("0"))));
        assert!(!headless_audio_env_disabled(None));

        let dir = std::env::temp_dir().join(format!(
            "fp_audio_probe_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let snd_dir = dir.join("snd");
        let missing_asound = dir.join("missing_asound.conf");
        std::fs::create_dir_all(&snd_dir).expect("create temp snd dir");

        // Headless container: only seq/timer, no pcmC*p, no Pulse/PipeWire/asound config.
        std::fs::write(snd_dir.join("seq"), b"").expect("write seq");
        std::fs::write(snd_dir.join("timer"), b"").expect("write timer");
        assert!(!linux_has_playback_endpoint_with(
            &snd_dir,
            &missing_asound,
            Some(&dir),
            None,
            None,
            None,
            Some(&dir),
        ));

        // Capture-only PCM does not advertise playback.
        std::fs::write(snd_dir.join("pcmC0D0c"), b"").expect("write capture pcm");
        assert!(!dir_has_alsa_playback_pcm(&snd_dir));

        // Playback PCM or Pulse/PipeWire daemon enables hardware probing.
        std::fs::write(snd_dir.join("pcmC0D0p"), b"").expect("write playback pcm");
        assert!(linux_has_playback_endpoint_with(
            &snd_dir,
            &missing_asound,
            Some(&dir),
            None,
            None,
            None,
            Some(&dir),
        ));
        std::fs::remove_file(snd_dir.join("pcmC0D0p")).expect("remove playback pcm");
        assert!(linux_has_playback_endpoint_with(
            &snd_dir,
            &missing_asound,
            Some(&dir),
            None,
            Some(OsStr::new("unix:/run/pulse")),
            None,
            None,
        ));
        let pipewire_sock = dir.join("pipewire-0");
        std::fs::write(&pipewire_sock, b"").expect("write pipewire-0");
        assert!(linux_has_playback_endpoint_with(
            &snd_dir,
            &missing_asound,
            Some(&dir),
            None,
            None,
            None,
            Some(&dir),
        ));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
