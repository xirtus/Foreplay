// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Zero-GPL `FPVS1` binary voice wire protocol, content-addressed LRU/disk
//! cache, out-of-process sidecar transport, and zero-asset formant contour
//! streamer (`#954`).
//!
//! Designed for strict `MPL-2.0` licensing, zero `unsafe` code, zero heap
//! allocations on the decode hot path, and instant atomic barge-in across
//! process boundaries.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::f32::consts::TAU;
use std::io::{ErrorKind, Read, Write};
#[cfg(unix)]
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::island_soundscape::{Svf, VoiceEffort};
use crate::voice_stream::{
    MAX_FRAME_VISEMES, PoppedVoiceFrame, StreamViseme, VOICE_FRAME_SAMPLES, VoiceStreamProducer,
    validate_frame,
};

/// 5-byte magic prefix for every `FPVS1` frame.
pub const VOICE_WIRE_MAGIC: &[u8; 5] = b"FPVS1";
/// Current `FPVS1` wire format version.
pub const VOICE_WIRE_VERSION: u8 = 1;
/// Fixed header size in bytes (`5 magic + 1 ver + 1 codec + 4 sr + 2 len + 1 vlen + 8 epoch`).
pub const VOICE_WIRE_HEADER_BYTES: usize = 22;
/// Serialized byte size of one inline [`StreamViseme`] record (`u16 + u8 + u16`).
pub const VOICE_WIRE_VISEME_BYTES: usize = 5;
/// Trailing 32-bit FNV-1a checksum size in bytes.
pub const VOICE_WIRE_CHECKSUM_BYTES: usize = 4;
/// Maximum time a producer waits for a stalled consumer to drain ring space.
pub const MAX_BACKPRESSURE_WAIT: Duration = Duration::from_secs(2);

const FNV1A_32_OFFSET: u32 = 0x811c_9dc5;
const FNV1A_32_PRIME: u32 = 0x0100_0193;
const FNV1A_64_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_64_PRIME: u64 = 0x0000_0100_0000_01b3;

static TEMP_FILE_SEQ: AtomicU64 = AtomicU64::new(1);

/// PCM sample encoding carried inside an `FPVS1` wire frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum VoiceWireCodec {
    /// Signed 16-bit little-endian PCM (`1,920 B` per `20 ms` @ `48 kHz` frame).
    Pcm16 = 0,
    /// IEEE-754 32-bit little-endian PCM (`3,840 B` per `20 ms` @ `48 kHz` frame).
    F32 = 1,
}

impl VoiceWireCodec {
    #[inline]
    fn from_byte(b: u8) -> Result<Self, VoiceWireError> {
        match b {
            0 => Ok(Self::Pcm16),
            1 => Ok(Self::F32),
            _ => Err(VoiceWireError::UnsupportedVersion),
        }
    }

    #[inline]
    const fn bytes_per_sample(self) -> usize {
        match self {
            Self::Pcm16 => 2,
            Self::F32 => 4,
        }
    }

    #[inline]
    const fn as_str(self) -> &'static str {
        match self {
            Self::Pcm16 => "pcm16",
            Self::F32 => "f32",
        }
    }
}

/// Errors produced while encoding, decoding, caching, or piping `FPVS1` frames.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum VoiceWireError {
    #[error("invalid FPVS1 magic header")]
    InvalidMagic,
    #[error("unsupported FPVS1 version or codec flag")]
    UnsupportedVersion,
    #[error("invalid zero sample rate")]
    InvalidSampleRate,
    #[error("frame exceeds VOICE_FRAME_SAMPLES")]
    FrameTooLarge,
    #[error("viseme count exceeds MAX_FRAME_VISEMES")]
    TooManyVisemes,
    #[error("viseme sample offset out of bounds for frame length")]
    VisemeOutOfBounds,
    #[error("viseme sample offsets are not monotonically non-decreasing")]
    UnsortedVisemes,
    #[error("FPVS1 FNV-1a checksum mismatch")]
    ChecksumMismatch,
    #[error("unexpected end of FPVS1 stream")]
    UnexpectedEof,
    #[error("timed out waiting for audio consumer ring space")]
    BackpressureTimeout,
    #[error("I/O error: {0}")]
    Io(String),
}

#[inline]
fn fnv1a_32_update(hash: &mut u32, bytes: &[u8]) {
    let mut h = *hash;
    for &b in bytes {
        h ^= u32::from(b);
        h = h.wrapping_mul(FNV1A_32_PRIME);
    }
    *hash = h;
}

#[inline]
fn fnv1a_64_update(hash: &mut u64, bytes: &[u8]) {
    let mut h = *hash;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV1A_64_PRIME);
    }
    *hash = h;
}

#[inline]
fn sanitize_sample(s: f32) -> f32 {
    if s.is_finite() {
        s.clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
fn pack_amp_u16(amp: f32) -> u16 {
    if amp.is_finite() {
        (amp.clamp(0.0, 1.0) * 65_535.0).round() as u16
    } else {
        0
    }
}

/// Appends one `FPVS1` frame (header, inline visemes, PCM payload, trailing
/// 32-bit FNV-1a checksum) to `dst`.
///
/// Non-finite PCM samples are sanitized to `0.0` and clamped to `[-1.0, 1.0]`.
pub fn encode_frame(
    dst: &mut Vec<u8>,
    codec: VoiceWireCodec,
    sample_rate: u32,
    epoch: u64,
    pcm: &[f32],
    visemes: &[StreamViseme],
) -> Result<(), VoiceWireError> {
    if sample_rate == 0 {
        return Err(VoiceWireError::InvalidSampleRate);
    }
    if pcm.len() > VOICE_FRAME_SAMPLES {
        return Err(VoiceWireError::FrameTooLarge);
    }
    if visemes.len() > MAX_FRAME_VISEMES {
        return Err(VoiceWireError::TooManyVisemes);
    }
    let frame_len = pcm.len();
    let mut prev_offset = 0u16;
    for (i, v) in visemes.iter().enumerate() {
        if usize::from(v.offset_samples) >= frame_len {
            return Err(VoiceWireError::VisemeOutOfBounds);
        }
        if i > 0 && v.offset_samples < prev_offset {
            return Err(VoiceWireError::UnsortedVisemes);
        }
        prev_offset = v.offset_samples;
    }

    let payload_bytes = frame_len * codec.bytes_per_sample();
    let total_bytes = VOICE_WIRE_HEADER_BYTES
        + visemes.len() * VOICE_WIRE_VISEME_BYTES
        + payload_bytes
        + VOICE_WIRE_CHECKSUM_BYTES;
    dst.reserve(total_bytes);
    let start = dst.len();

    dst.extend_from_slice(VOICE_WIRE_MAGIC);
    dst.push(VOICE_WIRE_VERSION);
    dst.push(codec as u8);
    dst.extend_from_slice(&sample_rate.to_le_bytes());
    dst.extend_from_slice(&(frame_len as u16).to_le_bytes());
    dst.push(visemes.len() as u8);
    dst.extend_from_slice(&epoch.to_le_bytes());

    for &v in visemes {
        dst.extend_from_slice(&v.offset_samples.to_le_bytes());
        dst.push(v.phoneme_id.min(14));
        dst.extend_from_slice(&pack_amp_u16(v.amp).to_le_bytes());
    }

    match codec {
        VoiceWireCodec::Pcm16 => {
            for &s in pcm {
                let q = (sanitize_sample(s) * 32_767.0).round() as i16;
                dst.extend_from_slice(&q.to_le_bytes());
            }
        }
        VoiceWireCodec::F32 => {
            for &s in pcm {
                dst.extend_from_slice(&sanitize_sample(s).to_le_bytes());
            }
        }
    }

    let mut hash = FNV1A_32_OFFSET;
    fnv1a_32_update(&mut hash, &dst[start..]);
    dst.extend_from_slice(&hash.to_le_bytes());
    Ok(())
}

fn read_exact_or_clean_eof<R: Read>(r: &mut R, buf: &mut [u8]) -> Result<bool, VoiceWireError> {
    let mut read = 0usize;
    while read < buf.len() {
        match r.read(&mut buf[read..]) {
            Ok(0) => {
                if read == 0 {
                    return Ok(false);
                }
                return Err(VoiceWireError::UnexpectedEof);
            }
            Ok(n) => read += n,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(VoiceWireError::Io(e.to_string())),
        }
    }
    Ok(true)
}

fn read_exact_checked<R: Read>(r: &mut R, buf: &mut [u8]) -> Result<(), VoiceWireError> {
    let mut read = 0usize;
    while read < buf.len() {
        match r.read(&mut buf[read..]) {
            Ok(0) => return Err(VoiceWireError::UnexpectedEof),
            Ok(n) => read += n,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(VoiceWireError::Io(e.to_string())),
        }
    }
    Ok(())
}

/// Decodes one `FPVS1` frame from `r` into `out` with zero heap allocations.
///
/// Returns `Ok(None)` on a clean EOF before the 5-byte magic header, or
/// `Ok(Some(sample_rate))` when a validated frame has been written to `out`.
/// On error, `out` is left untouched.
pub fn decode_frame_from_reader<R: Read>(
    r: &mut R,
    out: &mut PoppedVoiceFrame,
) -> Result<Option<u32>, VoiceWireError> {
    let mut magic = [0u8; 5];
    if !read_exact_or_clean_eof(r, &mut magic)? {
        return Ok(None);
    }
    if &magic != VOICE_WIRE_MAGIC {
        return Err(VoiceWireError::InvalidMagic);
    }

    let mut hdr = [0u8; VOICE_WIRE_HEADER_BYTES - 5];
    read_exact_checked(r, &mut hdr)?;

    let version = hdr[0];
    if version != VOICE_WIRE_VERSION {
        return Err(VoiceWireError::UnsupportedVersion);
    }
    let codec = VoiceWireCodec::from_byte(hdr[1])?;
    let sample_rate = u32::from_le_bytes([hdr[2], hdr[3], hdr[4], hdr[5]]);
    if sample_rate == 0 {
        return Err(VoiceWireError::InvalidSampleRate);
    }
    let frame_len = usize::from(u16::from_le_bytes([hdr[6], hdr[7]]));
    if frame_len > VOICE_FRAME_SAMPLES {
        return Err(VoiceWireError::FrameTooLarge);
    }
    let viseme_len = usize::from(hdr[8]);
    if viseme_len > MAX_FRAME_VISEMES {
        return Err(VoiceWireError::TooManyVisemes);
    }
    let epoch = u64::from_le_bytes([
        hdr[9], hdr[10], hdr[11], hdr[12], hdr[13], hdr[14], hdr[15], hdr[16],
    ]);

    let mut vis_buf = [0u8; MAX_FRAME_VISEMES * VOICE_WIRE_VISEME_BYTES];
    let vis_bytes = viseme_len * VOICE_WIRE_VISEME_BYTES;
    read_exact_checked(r, &mut vis_buf[..vis_bytes])?;

    let mut pcm_buf = [0u8; VOICE_FRAME_SAMPLES * 4];
    let pcm_bytes = frame_len * codec.bytes_per_sample();
    read_exact_checked(r, &mut pcm_buf[..pcm_bytes])?;

    let mut crc_buf = [0u8; VOICE_WIRE_CHECKSUM_BYTES];
    read_exact_checked(r, &mut crc_buf)?;
    let expected_crc = u32::from_le_bytes(crc_buf);

    let mut hash = FNV1A_32_OFFSET;
    fnv1a_32_update(&mut hash, &magic);
    fnv1a_32_update(&mut hash, &hdr);
    fnv1a_32_update(&mut hash, &vis_buf[..vis_bytes]);
    fnv1a_32_update(&mut hash, &pcm_buf[..pcm_bytes]);
    if hash != expected_crc {
        return Err(VoiceWireError::ChecksumMismatch);
    }

    let mut parsed_visemes = [StreamViseme {
        offset_samples: 0,
        phoneme_id: 0,
        amp: 0.0,
    }; MAX_FRAME_VISEMES];
    let mut prev_offset = 0u16;
    for i in 0..viseme_len {
        let base = i * VOICE_WIRE_VISEME_BYTES;
        let offset_samples = u16::from_le_bytes([vis_buf[base], vis_buf[base + 1]]);
        if usize::from(offset_samples) >= frame_len {
            return Err(VoiceWireError::VisemeOutOfBounds);
        }
        if i > 0 && offset_samples < prev_offset {
            return Err(VoiceWireError::UnsortedVisemes);
        }
        prev_offset = offset_samples;
        let phoneme_id = vis_buf[base + 2].min(14);
        let amp_u16 = u16::from_le_bytes([vis_buf[base + 3], vis_buf[base + 4]]);
        parsed_visemes[i] = StreamViseme {
            offset_samples,
            phoneme_id,
            amp: f32::from(amp_u16) / 65_535.0,
        };
    }

    match codec {
        VoiceWireCodec::Pcm16 => {
            const INV_I16_MAX: f32 = 1.0 / 32_767.0;
            for (dst, chunk) in out.samples[..frame_len]
                .iter_mut()
                .zip(pcm_buf[..pcm_bytes].chunks_exact(2))
            {
                let q = i16::from_le_bytes([chunk[0], chunk[1]]);
                *dst = (f32::from(q) * INV_I16_MAX).clamp(-1.0, 1.0);
            }
        }
        VoiceWireCodec::F32 => {
            for (dst, chunk) in out.samples[..frame_len]
                .iter_mut()
                .zip(pcm_buf[..pcm_bytes].chunks_exact(4))
            {
                let raw = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                *dst = sanitize_sample(raw);
            }
        }
    }

    out.len = frame_len;
    out.sample_rate = sample_rate;
    out.epoch = epoch;
    out.visemes[..viseme_len].copy_from_slice(&parsed_visemes[..viseme_len]);
    out.viseme_len = viseme_len;
    Ok(Some(sample_rate))
}

/// Validates an entire encoded `FPVS1` byte buffer (headers, viseme bounds/order,
/// payloads, and trailing FNV-1a checksums) without pushing any frames.
///
/// Requires at least one valid frame (`0`-byte or truncated buffers return
/// [`VoiceWireError::UnexpectedEof`]). Returns the validated frame count.
pub fn validate_wire_stream(bytes: &[u8]) -> Result<usize, VoiceWireError> {
    if bytes.is_empty() {
        return Err(VoiceWireError::UnexpectedEof);
    }
    let mut cursor = std::io::Cursor::new(bytes);
    let mut scratch = PoppedVoiceFrame::default();
    let mut frames = 0usize;
    while decode_frame_from_reader(&mut cursor, &mut scratch)?.is_some() {
        frames += 1;
    }
    if frames == 0 {
        return Err(VoiceWireError::UnexpectedEof);
    }
    Ok(frames)
}

fn push_with_backpressure_timeout(
    producer: &mut VoiceStreamProducer,
    expected_epoch: u64,
    sample_rate: u32,
    pcm: &[f32],
    visemes: &[StreamViseme],
    timeout: Duration,
) -> Result<bool, VoiceWireError> {
    if sample_rate == 0 {
        return Err(VoiceWireError::InvalidSampleRate);
    }
    if pcm.len() > VOICE_FRAME_SAMPLES {
        return Err(VoiceWireError::FrameTooLarge);
    }
    if visemes.len() > MAX_FRAME_VISEMES {
        return Err(VoiceWireError::TooManyVisemes);
    }
    if !validate_frame(pcm, visemes) {
        return Err(VoiceWireError::VisemeOutOfBounds);
    }

    let deadline = Instant::now() + timeout;
    let mut spins = 0u32;
    loop {
        if producer.epoch() != expected_epoch || producer.is_disconnected() {
            return Ok(false);
        }
        if producer.push_frame_with_rate(expected_epoch, sample_rate, pcm, visemes) {
            return Ok(true);
        }
        if producer.epoch() != expected_epoch || producer.is_disconnected() {
            return Ok(false);
        }
        if Instant::now() >= deadline {
            return Err(VoiceWireError::BackpressureTimeout);
        }
        spins = spins.saturating_add(1);
        if spins < 32 {
            std::thread::yield_now();
        } else {
            std::thread::sleep(Duration::from_micros(200));
        }
    }
}

fn push_with_backpressure(
    producer: &mut VoiceStreamProducer,
    expected_epoch: u64,
    sample_rate: u32,
    pcm: &[f32],
    visemes: &[StreamViseme],
) -> Result<bool, VoiceWireError> {
    push_with_backpressure_timeout(
        producer,
        expected_epoch,
        sample_rate,
        pcm,
        visemes,
        MAX_BACKPRESSURE_WAIT,
    )
}

/// Streams `FPVS1` frames sequentially from any [`Read`] source into `producer`.
///
/// Stops cleanly on EOF, disconnect, or immediately when `producer.epoch() != expected_epoch`
/// (atomic barge-in). Returns the number of frames pushed.
pub fn stream_wire_into_producer<R: Read>(
    r: &mut R,
    producer: &mut VoiceStreamProducer,
    expected_epoch: u64,
) -> Result<usize, VoiceWireError> {
    let mut frame = PoppedVoiceFrame::default();
    let mut pushed = 0usize;
    while producer.epoch() == expected_epoch && !producer.is_disconnected() {
        let Some(sr) = decode_frame_from_reader(r, &mut frame)? else {
            break;
        };
        if !push_with_backpressure(
            producer,
            expected_epoch,
            sr,
            &frame.samples[..frame.len],
            &frame.visemes[..frame.viseme_len],
        )? {
            break;
        }
        pushed += 1;
    }
    Ok(pushed)
}

/// Deterministic 64-bit FNV-1a content-addressed key for cached voice utterances,
/// including `sample_rate` so multi-rate caches never collide.
#[must_use]
pub fn voice_cache_key_with_rate(
    speaker_id: u64,
    text: &str,
    effort: VoiceEffort,
    sung: bool,
    sample_rate: u32,
) -> u64 {
    let effort_tag: u8 = match effort {
        VoiceEffort::Whisper => 0,
        VoiceEffort::Conversational => 1,
        VoiceEffort::Shouting => 2,
        VoiceEffort::Sung => 3,
    };
    let mut h = FNV1A_64_OFFSET;
    fnv1a_64_update(&mut h, b"FPVS1-KEY-V2");
    fnv1a_64_update(&mut h, &speaker_id.to_le_bytes());
    fnv1a_64_update(&mut h, &[effort_tag, u8::from(sung)]);
    fnv1a_64_update(&mut h, &sample_rate.to_le_bytes());
    fnv1a_64_update(&mut h, &(text.len() as u64).to_le_bytes());
    fnv1a_64_update(&mut h, text.as_bytes());
    h
}

/// Deterministic 64-bit FNV-1a content-addressed key for `48 kHz` cached voice utterances.
#[must_use]
pub fn voice_cache_key(speaker_id: u64, text: &str, effort: VoiceEffort, sung: bool) -> u64 {
    voice_cache_key_with_rate(speaker_id, text, effort, sung, 48_000)
}

/// Bounded deterministic LRU cache of encoded `FPVS1` streams with optional
/// atomic on-disk persistence (`<dir>/<key_hex>.fpvs1`).
#[derive(Debug)]
pub struct VoiceStreamCache {
    max_entries: usize,
    entries: BTreeMap<u64, (Arc<[u8]>, u64)>,
    lru_order: BTreeMap<u64, u64>,
    next_seq: u64,
    disk_dir: Option<PathBuf>,
}

impl VoiceStreamCache {
    /// Creates an in-memory LRU cache bounded to `max_entries` streams.
    #[must_use]
    pub fn new(max_entries: usize) -> Self {
        Self {
            max_entries,
            entries: BTreeMap::new(),
            lru_order: BTreeMap::new(),
            next_seq: 1,
            disk_dir: None,
        }
    }

    /// Enables atomic temp-file + rename persistence under `dir`.
    #[must_use]
    pub fn with_disk_dir(mut self, dir: PathBuf) -> Self {
        self.disk_dir = Some(dir);
        self
    }

    /// Number of streams currently resident in memory.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the in-memory cache has zero entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Whether `key` is currently resident in memory (without touching LRU order).
    #[must_use]
    pub fn contains_in_memory(&self, key: u64) -> bool {
        self.entries.contains_key(&key)
    }

    fn disk_path(&self, key: u64) -> Option<PathBuf> {
        self.disk_dir
            .as_ref()
            .map(|dir| dir.join(format!("{key:016x}.fpvs1")))
    }

    fn insert_memory(&mut self, key: u64, bytes: Arc<[u8]>) {
        if self.max_entries == 0 {
            return;
        }
        if let Some((_, old_seq)) = self.entries.remove(&key) {
            self.lru_order.remove(&old_seq);
        } else {
            while self.entries.len() >= self.max_entries {
                let Some((_, evict_key)) = self.lru_order.pop_first() else {
                    break;
                };
                self.entries.remove(&evict_key);
            }
        }
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        self.entries.insert(key, (bytes, seq));
        self.lru_order.insert(seq, key);
    }

    fn write_disk_atomic(&self, key: u64, bytes: &[u8]) -> Result<(), VoiceWireError> {
        let Some(final_path) = self.disk_path(key) else {
            return Ok(());
        };
        let Some(dir) = final_path.parent() else {
            return Ok(());
        };
        std::fs::create_dir_all(dir).map_err(|e| VoiceWireError::Io(e.to_string()))?;
        let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_path = dir.join(format!(
            ".tmp-{key:016x}-{}-{seq}.fpvs1",
            std::process::id()
        ));
        let write_res = (|| -> std::io::Result<()> {
            let mut file = std::fs::File::create(&tmp_path)?;
            file.write_all(bytes)?;
            file.flush()?;
            Ok(())
        })();
        if let Err(e) = write_res {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(VoiceWireError::Io(e.to_string()));
        }
        if let Err(e) = std::fs::rename(&tmp_path, &final_path) {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(VoiceWireError::Io(e.to_string()));
        }
        Ok(())
    }

    fn evict_and_unlink(&mut self, key: u64) {
        if let Some((_, old_seq)) = self.entries.remove(&key) {
            self.lru_order.remove(&old_seq);
        }
        if let Some(path) = self.disk_path(key) {
            let _ = std::fs::remove_file(path);
        }
    }

    /// Looks up `key` in memory (promoting LRU recency) and falls back to disk
    /// when a disk directory is configured.
    ///
    /// Disk hits are validated via [`validate_wire_stream`] before entering the
    /// memory LRU; corrupt or empty files are unlinked cleanly (`None`).
    pub fn get(&mut self, key: u64) -> Option<Arc<[u8]>> {
        if let Some((bytes, seq)) = self.entries.get_mut(&key) {
            let old_seq = *seq;
            let new_seq = self.next_seq;
            self.next_seq = self.next_seq.wrapping_add(1);
            *seq = new_seq;
            let cloned = Arc::clone(bytes);
            self.lru_order.remove(&old_seq);
            self.lru_order.insert(new_seq, key);
            return Some(cloned);
        }
        let path = self.disk_path(key)?;
        let raw = std::fs::read(&path).ok()?;
        if validate_wire_stream(&raw).is_err() {
            let _ = std::fs::remove_file(&path);
            return None;
        }
        let arc: Arc<[u8]> = Arc::from(raw);
        self.insert_memory(key, Arc::clone(&arc));
        Some(arc)
    }

    /// Stores encoded `FPVS1` bytes under `key`, updating both memory LRU and
    /// atomic disk persistence (if configured).
    pub fn put(&mut self, key: u64, bytes: Vec<u8>) {
        let _ = self.write_disk_atomic(key, &bytes);
        let arc: Arc<[u8]> = Arc::from(bytes);
        self.insert_memory(key, arc);
    }

    /// Streams cached `FPVS1` bytes for `key` directly into `producer` under `epoch`.
    /// Returns `Ok(None)` on cache miss (or after self-healing a corrupt entry),
    /// or `Ok(Some(frames_pushed))` on validated cache hit.
    pub fn stream_cached(
        &mut self,
        key: u64,
        producer: &mut VoiceStreamProducer,
        epoch: u64,
    ) -> Result<Option<usize>, VoiceWireError> {
        let Some(bytes) = self.get(key) else {
            return Ok(None);
        };
        if validate_wire_stream(&bytes).is_err() {
            self.evict_and_unlink(key);
            return Ok(None);
        }
        let mut cursor = std::io::Cursor::new(&*bytes);
        let pushed = stream_wire_into_producer(&mut cursor, producer, epoch)?;
        Ok(Some(pushed))
    }
}

/// Configuration for an out-of-process zero-GPL `FPVS1` voice sidecar.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SidecarVoiceConfig {
    pub program: PathBuf,
    pub args: Vec<String>,
}

/// Compact request sent to an out-of-process `FPVS1` voice sidecar on stdin.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SidecarVoiceRequest {
    pub speaker_id: u64,
    pub text: String,
    pub effort: VoiceEffort,
    pub sung: bool,
    pub sample_rate: u32,
    pub codec: VoiceWireCodec,
}

impl SidecarVoiceRequest {
    /// Encodes this request as a single compact JSON line terminated with `\n`.
    #[must_use]
    pub fn to_json_line(&self) -> String {
        let effort = match self.effort {
            VoiceEffort::Whisper => "whisper",
            VoiceEffort::Conversational => "conversational",
            VoiceEffort::Shouting => "shouting",
            VoiceEffort::Sung => "sung",
        };
        let mut escaped = String::with_capacity(self.text.len());
        for ch in self.text.chars() {
            match ch {
                '"' => escaped.push_str("\\\""),
                '\\' => escaped.push_str("\\\\"),
                '\n' => escaped.push_str("\\n"),
                '\r' => escaped.push_str("\\r"),
                '\t' => escaped.push_str("\\t"),
                c if c.is_control() => {
                    let _ = std::fmt::Write::write_fmt(&mut escaped, format_args!("\\u{:04x}", c as u32));
                }
                c => escaped.push(c),
            }
        }
        format!(
            "{{\"speaker_id\":{},\"effort\":\"{}\",\"sung\":{},\"sample_rate\":{},\"codec\":\"{}\",\"text\":\"{}\"}}\n",
            self.speaker_id,
            effort,
            self.sung,
            self.sample_rate,
            self.codec.as_str(),
            escaped,
        )
    }
}

fn terminate_child_tree(child: &mut Child) {
    #[cfg(unix)]
    {
        // Spawned with `process_group(0)`, so the child PID is also its PGID.
        // Signaling `-pgid` tears down descendants holding inherited stdout/stdin pipes
        // before `child.wait()` can let the OS recycle the PID.
        let pgid = format!("-{}", child.id());
        let _ = Command::new("kill")
            .args(["-9", "--", &pgid])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    #[cfg(windows)]
    {
        let pid = child.id().to_string();
        let _ = Command::new("taskkill")
            .args(["/T", "/F", "/PID", &pid])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    let _ = child.kill();
}

struct SharedChild {
    child: Mutex<Option<Child>>,
}

impl SharedChild {
    fn new(child: Child) -> Arc<Self> {
        Arc::new(Self {
            child: Mutex::new(Some(child)),
        })
    }

    fn kill_only(&self) {
        if let Ok(mut guard) = self.child.lock() {
            if let Some(child) = guard.as_mut() {
                terminate_child_tree(child);
            }
        }
    }

    fn kill_and_wait(&self) {
        let taken = self.child.lock().ok().and_then(|mut g| g.take());
        if let Some(mut child) = taken {
            terminate_child_tree(&mut child);
            let _ = child.wait();
        }
    }

    fn wait_clean(&self) -> std::io::Result<std::process::ExitStatus> {
        // Poll without holding the mutex across blocking wait so the cancellation
        // watcher can always call `kill_only()` until the process actually exits.
        loop {
            {
                let mut guard = self
                    .child
                    .lock()
                    .map_err(|_| std::io::Error::other("sidecar child lock poisoned"))?;
                let Some(child) = guard.as_mut() else {
                    return Err(std::io::Error::other("child already reaped"));
                };
                if let Some(status) = child.try_wait()? {
                    let _ = guard.take();
                    return Ok(status);
                }
            }
            std::thread::sleep(Duration::from_millis(2));
        }
    }
}

struct ChildReaper(Arc<SharedChild>);

impl Drop for ChildReaper {
    fn drop(&mut self) {
        self.0.kill_and_wait();
    }
}

/// Out-of-process sidecar transport piping `FPVS1` stdout directly into a
/// [`VoiceStreamProducer`] with atomic barge-in termination (zero zombie leaks).
#[derive(Clone, Debug)]
pub struct SidecarVoiceTransport {
    config: SidecarVoiceConfig,
}

impl SidecarVoiceTransport {
    #[must_use]
    pub fn new(config: SidecarVoiceConfig) -> Self {
        Self { config }
    }

    /// Streams a [`SidecarVoiceRequest`] (encoded as a 1-line JSON stdin payload)
    /// and pipes `FPVS1` stdout frames into `producer`.
    pub fn stream_request(
        &self,
        req: &SidecarVoiceRequest,
        producer: &mut VoiceStreamProducer,
        expected_epoch: u64,
    ) -> Result<usize, VoiceWireError> {
        let line = req.to_json_line();
        self.stream_stdin_bytes(line.as_bytes(), producer, expected_epoch)
    }

    /// Spawns the configured sidecar, writes `stdin_payload` asynchronously to
    /// its stdin, and pipes `FPVS1` frames from stdout into `producer`.
    ///
    /// Immediately kills and reaps the child if `producer.epoch() != expected_epoch`
    /// or the consumer disconnects — even while `stdout.read()` is blocked.
    pub fn stream_stdin_bytes(
        &self,
        stdin_payload: &[u8],
        producer: &mut VoiceStreamProducer,
        expected_epoch: u64,
    ) -> Result<usize, VoiceWireError> {
        if producer.epoch() != expected_epoch || producer.is_disconnected() {
            return Ok(0);
        }

        let mut cmd = Command::new(&self.config.program);
        cmd.args(&self.config.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        #[cfg(unix)]
        cmd.process_group(0);
        let child = cmd
            .spawn()
            .map_err(|e| VoiceWireError::Io(e.to_string()))?;

        // Guard the child immediately upon spawn so any subsequent error or panic reaps it.
        let shared_child = SharedChild::new(child);
        let reaper = ChildReaper(Arc::clone(&shared_child));

        let (mut child_stdin, mut child_stdout) = {
            let mut guard = shared_child
                .child
                .lock()
                .map_err(|_| VoiceWireError::Io("sidecar child lock poisoned".into()))?;
            let c = guard
                .as_mut()
                .ok_or_else(|| VoiceWireError::Io("sidecar child missing".into()))?;
            let stdin = c.stdin.take();
            let stdout = c
                .stdout
                .take()
                .ok_or_else(|| VoiceWireError::Io("failed to capture sidecar stdout".into()))?;
            (stdin, stdout)
        };

        let stop_watcher = Arc::new(AtomicBool::new(false));
        let killed_by_watcher = Arc::new(AtomicBool::new(false));
        let observer = producer.epoch_observer();
        let watcher_stop = Arc::clone(&stop_watcher);
        let watcher_killed = Arc::clone(&killed_by_watcher);
        let watcher_child = Arc::clone(&shared_child);
        let watcher_handle = std::thread::spawn(move || {
            while !watcher_stop.load(Ordering::Acquire) {
                if observer.should_cancel(expected_epoch) {
                    watcher_killed.store(true, Ordering::Release);
                    watcher_child.kill_only();
                    break;
                }
                std::thread::sleep(Duration::from_millis(2));
            }
        });

        let payload_owned = stdin_payload.to_vec();
        let writer_handle = std::thread::spawn(move || {
            if let Some(mut stdin) = child_stdin.take() {
                let _ = stdin.write_all(&payload_owned);
                let _ = stdin.flush();
            }
        });

        let stream_res = stream_wire_into_producer(&mut child_stdout, producer, expected_epoch);
        drop(child_stdout);

        let early_barge_in = killed_by_watcher.load(Ordering::Acquire)
            || producer.epoch() != expected_epoch
            || producer.is_disconnected();

        if early_barge_in {
            reaper.0.kill_and_wait();
            stop_watcher.store(true, Ordering::Release);
            let _ = watcher_handle.join();
            let _ = writer_handle.join();
            return match stream_res {
                Ok(pushed) => Ok(pushed),
                Err(VoiceWireError::UnexpectedEof | VoiceWireError::Io(_)) => Ok(0),
                Err(other) => Err(other),
            };
        }

        if stream_res.is_err() {
            reaper.0.kill_and_wait();
            stop_watcher.store(true, Ordering::Release);
            let _ = watcher_handle.join();
            let _ = writer_handle.join();
            return stream_res;
        }

        // Keep the cancellation watcher live through exit wait so a child that closes
        // stdout early can still be killed on barge-in or consumer disconnect.
        let status_res = reaper.0.wait_clean();
        stop_watcher.store(true, Ordering::Release);
        let _ = watcher_handle.join();

        let barged_in = killed_by_watcher.load(Ordering::Acquire)
            || producer.epoch() != expected_epoch
            || producer.is_disconnected();
        if barged_in {
            reaper.0.kill_and_wait();
            let _ = writer_handle.join();
            return stream_res;
        }

        let status = status_res.map_err(|e| VoiceWireError::Io(e.to_string()))?;
        let _ = writer_handle.join();

        let pushed = stream_res?;
        if !status.success() {
            return Err(VoiceWireError::Io(format!(
                "sidecar exited with status {status}"
            )));
        }
        Ok(pushed)
    }
}

/// Deterministic, zero-GPL, zero-disk-asset formant-contour voice streamer.
///
/// Converts canonical `0..=14` `(phoneme_id, duration_s)` spans directly into
/// `20 ms` (`960`-sample @ `48 kHz`) mono PCM frames with sample-locked
/// [`StreamViseme`] markers, per-speaker pitch/formant identity, and effort/sung
/// projection shaping.
#[derive(Clone, Debug)]
pub struct LiveContourStreamer {
    speaker_id: u64,
    effort: VoiceEffort,
    sung: bool,
    sample_rate: u32,
}

impl LiveContourStreamer {
    #[must_use]
    pub const fn new(speaker_id: u64, effort: VoiceEffort, sung: bool) -> Self {
        Self {
            speaker_id,
            effort,
            sung,
            sample_rate: 48_000,
        }
    }

    #[must_use]
    pub const fn with_sample_rate(mut self, sample_rate: u32) -> Self {
        self.sample_rate = if sample_rate < 8_000 {
            8_000
        } else if sample_rate > 192_000 {
            192_000
        } else {
            sample_rate
        };
        self
    }

    #[must_use]
    pub const fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Creates a zero-allocation streaming cursor over `spans` for pull-based
    /// `20 ms` frame synthesis (ideal for TTFA measurement and direct streaming).
    #[must_use]
    pub fn cursor<'a>(&self, spans: &'a [(u8, f32)]) -> LiveContourCursor<'a> {
        LiveContourCursor::new(self, spans)
    }

    /// Encodes all synthesized `20 ms` frames directly into `dst` using `FPVS1`.
    /// Returns the number of frames encoded.
    pub fn encode_to_wire(
        &self,
        spans: &[(u8, f32)],
        codec: VoiceWireCodec,
        epoch: u64,
        dst: &mut Vec<u8>,
    ) -> Result<usize, VoiceWireError> {
        let mut cursor = self.cursor(spans);
        let mut frame = PoppedVoiceFrame::default();
        let mut count = 0usize;
        while cursor.next_frame(epoch, &mut frame) {
            encode_frame(
                dst,
                codec,
                self.sample_rate,
                epoch,
                &frame.samples[..frame.len],
                &frame.visemes[..frame.viseme_len],
            )?;
            count += 1;
        }
        Ok(count)
    }

    /// Synthesizes `20 ms` frames and pushes them directly into `producer`,
    /// stopping immediately on atomic barge-in (`producer.epoch() != expected_epoch`).
    pub fn stream_into_producer(
        &self,
        spans: &[(u8, f32)],
        producer: &mut VoiceStreamProducer,
        expected_epoch: u64,
    ) -> usize {
        let mut cursor = self.cursor(spans);
        let mut frame = PoppedVoiceFrame::default();
        let mut pushed = 0usize;
        while producer.epoch() == expected_epoch
            && !producer.is_disconnected()
            && cursor.next_frame(expected_epoch, &mut frame)
        {
            match push_with_backpressure(
                producer,
                expected_epoch,
                self.sample_rate,
                &frame.samples[..frame.len],
                &frame.visemes[..frame.viseme_len],
            ) {
                Ok(true) => pushed += 1,
                Ok(false) | Err(_) => break,
            }
        }
        pushed
    }
}

#[derive(Clone, Copy, Debug)]
struct PhonemeTarget {
    f1: f32,
    f2: f32,
    f3: f32,
    voiced: f32,
    noise: f32,
    noise_hz: f32,
    gain: f32,
}

#[inline]
const fn phoneme_target(id: u8) -> PhonemeTarget {
    match id {
        0 => PhonemeTarget { f1: 400.0, f2: 1200.0, f3: 2400.0, voiced: 0.0, noise: 0.0, noise_hz: 2000.0, gain: 0.0 },
        1 => PhonemeTarget { f1: 300.0, f2: 950.0, f3: 2200.0, voiced: 0.55, noise: 0.18, noise_hz: 1600.0, gain: 0.55 },
        2 => PhonemeTarget { f1: 360.0, f2: 1350.0, f3: 2500.0, voiced: 0.15, noise: 0.72, noise_hz: 4400.0, gain: 0.58 },
        3 => PhonemeTarget { f1: 380.0, f2: 1550.0, f3: 2550.0, voiced: 0.20, noise: 0.65, noise_hz: 3800.0, gain: 0.56 },
        4 => PhonemeTarget { f1: 400.0, f2: 1700.0, f3: 2600.0, voiced: 0.65, noise: 0.28, noise_hz: 3200.0, gain: 0.70 },
        5 => PhonemeTarget { f1: 450.0, f2: 1350.0, f3: 2400.0, voiced: 0.45, noise: 0.40, noise_hz: 2400.0, gain: 0.66 },
        6 => PhonemeTarget { f1: 380.0, f2: 1850.0, f3: 2700.0, voiced: 0.12, noise: 0.85, noise_hz: 2800.0, gain: 0.68 },
        7 => PhonemeTarget { f1: 350.0, f2: 1750.0, f3: 2750.0, voiced: 0.10, noise: 0.90, noise_hz: 5400.0, gain: 0.66 },
        8 => PhonemeTarget { f1: 280.0, f2: 1450.0, f3: 2450.0, voiced: 0.85, noise: 0.06, noise_hz: 1800.0, gain: 0.72 },
        9 => PhonemeTarget { f1: 420.0, f2: 1200.0, f3: 1650.0, voiced: 0.92, noise: 0.08, noise_hz: 1900.0, gain: 0.80 },
        10 => PhonemeTarget { f1: 730.0, f2: 1090.0, f3: 2440.0, voiced: 1.0, noise: 0.06, noise_hz: 2400.0, gain: 1.00 },
        11 => PhonemeTarget { f1: 270.0, f2: 2290.0, f3: 3010.0, voiced: 1.0, noise: 0.06, noise_hz: 3000.0, gain: 0.94 },
        12 => PhonemeTarget { f1: 390.0, f2: 1990.0, f3: 2550.0, voiced: 1.0, noise: 0.06, noise_hz: 2600.0, gain: 0.96 },
        13 => PhonemeTarget { f1: 570.0, f2: 840.0, f3: 2410.0, voiced: 1.0, noise: 0.06, noise_hz: 2200.0, gain: 0.98 },
        _ => PhonemeTarget { f1: 300.0, f2: 870.0, f3: 2240.0, voiced: 1.0, noise: 0.06, noise_hz: 2000.0, gain: 0.92 },
    }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Zero-allocation pull cursor for [`LiveContourStreamer`].
#[derive(Clone, Debug)]
pub struct LiveContourCursor<'a> {
    spans: &'a [(u8, f32)],
    span_idx: usize,
    span_rem: usize,
    span_len: usize,
    span_id: u8,
    sample_rate: f32,
    base_f0: f32,
    formant_scale: f32,
    bright_tilt: f32,
    effort_gain: f32,
    breathiness: f32,
    sung: bool,
    total_samples: u64,
    phase: f32,
    vib_phase: f32,
    rng: u64,
    f1: Svf,
    f2: Svf,
    f3: Svf,
    fric: Svf,
    cur_f1: f32,
    cur_f2: f32,
    cur_f3: f32,
    cur_gain: f32,
}

impl<'a> LiveContourCursor<'a> {
    fn new(cfg: &LiveContourStreamer, spans: &'a [(u8, f32)]) -> Self {
        let h1 = splitmix64(cfg.speaker_id ^ 0x517c_c1b7_2722_0a95);
        let h2 = splitmix64(h1);
        let h3 = splitmix64(h2);
        let u1 = (h1 >> 40) as f32 / 16_777_216.0;
        let u2 = (h2 >> 40) as f32 / 16_777_216.0;
        let u3 = (h3 >> 40) as f32 / 16_777_216.0;

        let sung = cfg.sung || cfg.effort == VoiceEffort::Sung;
        let base_f0 = (98.0 + u1 * 155.0)
            * match cfg.effort {
                VoiceEffort::Whisper => 0.96,
                VoiceEffort::Conversational => 1.0,
                VoiceEffort::Shouting => 1.28,
                VoiceEffort::Sung => 1.12,
            };
        let formant_scale = 0.86 + u2 * 0.30;
        let bright_tilt = (0.35 + u3 * 0.30)
            + match cfg.effort {
                VoiceEffort::Whisper => 0.20,
                VoiceEffort::Conversational => 0.0,
                VoiceEffort::Shouting => 0.35,
                VoiceEffort::Sung => 0.25,
            };
        let effort_gain = match cfg.effort {
            VoiceEffort::Whisper => 0.28,
            VoiceEffort::Conversational => 0.56,
            VoiceEffort::Shouting => 0.80,
            VoiceEffort::Sung => 0.74,
        };
        let breathiness = match cfg.effort {
            VoiceEffort::Whisper => 0.92,
            VoiceEffort::Conversational => 0.08,
            VoiceEffort::Shouting => 0.14,
            VoiceEffort::Sung => 0.05,
        };

        let mut cursor = Self {
            spans,
            span_idx: 0,
            span_rem: 0,
            span_len: 0,
            span_id: 0,
            sample_rate: cfg.sample_rate as f32,
            base_f0,
            formant_scale,
            bright_tilt,
            effort_gain,
            breathiness,
            sung,
            total_samples: 0,
            phase: 0.0,
            vib_phase: 0.0,
            rng: (h3 | 1),
            f1: Svf::default(),
            f2: Svf::default(),
            f3: Svf::default(),
            fric: Svf::default(),
            cur_f1: 500.0 * formant_scale,
            cur_f2: 1400.0 * formant_scale,
            cur_f3: 2500.0 * formant_scale,
            cur_gain: 0.0,
        };
        cursor.advance_span();
        cursor
    }

    fn advance_span(&mut self) -> bool {
        while self.span_idx < self.spans.len() {
            let (raw_id, dur_s) = self.spans[self.span_idx];
            self.span_idx += 1;
            if !dur_s.is_finite() || dur_s <= 0.0 {
                continue;
            }
            let samples = (dur_s.min(60.0) * self.sample_rate).round() as usize;
            if samples == 0 {
                continue;
            }
            self.span_id = raw_id.min(14);
            self.span_len = samples;
            self.span_rem = samples;
            return true;
        }
        self.span_rem = 0;
        self.span_len = 0;
        false
    }

    #[inline]
    fn next_noise(&mut self) -> f32 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        ((self.rng >> 40) as f32 / 8_388_608.0) - 1.0
    }

    /// Synthesizes the next up-to-`VOICE_FRAME_SAMPLES` (`20 ms` @ `48 kHz`)
    /// mono frame into `out`. Returns `false` when all spans are exhausted.
    pub fn next_frame(&mut self, epoch: u64, out: &mut PoppedVoiceFrame) -> bool {
        if self.span_rem == 0 && !self.advance_span() {
            return false;
        }

        let mut written = 0usize;
        let mut vlen = 0usize;
        let sr = self.sample_rate;
        let inv_sr = 1.0 / sr;

        // Always record the active viseme at frame offset 0.
        let mut push_viseme = |vlen: &mut usize, offset: usize, id: u8, amp: f32| {
            if *vlen < MAX_FRAME_VISEMES {
                out.visemes[*vlen] = StreamViseme {
                    offset_samples: offset as u16,
                    phoneme_id: id.min(14),
                    amp: amp.clamp(0.0, 1.0),
                };
                *vlen += 1;
            }
        };

        let init_target = phoneme_target(self.span_id);
        push_viseme(
            &mut vlen,
            0,
            self.span_id,
            init_target.gain * self.effort_gain,
        );

        const SUB_BLOCK: usize = 32;
        while written < VOICE_FRAME_SAMPLES {
            if self.span_rem == 0 {
                if !self.advance_span() {
                    break;
                }
                let t = phoneme_target(self.span_id);
                push_viseme(&mut vlen, written, self.span_id, t.gain * self.effort_gain);
            }

            let step_n = (VOICE_FRAME_SAMPLES - written)
                .min(self.span_rem)
                .min(SUB_BLOCK);
            let target = phoneme_target(self.span_id);
            let tf1 = (target.f1 * self.formant_scale).clamp(180.0, 1400.0);
            let tf2 = (target.f2 * self.formant_scale).clamp(550.0, 3400.0);
            let tf3 = (target.f3 * self.formant_scale).clamp(1300.0, 4600.0);
            let t_gain = target.gain * self.effort_gain;

            // Smooth formant trajectory per 32-sample (~0.67 ms) sub-block.
            let smooth = 0.25;
            self.cur_f1 += (tf1 - self.cur_f1) * smooth;
            self.cur_f2 += (tf2 - self.cur_f2) * smooth;
            self.cur_f3 += (tf3 - self.cur_f3) * smooth;
            self.cur_gain += (t_gain - self.cur_gain) * 0.30;

            let (g1, k1, a1_1) = Svf::coeffs(self.cur_f1, 6.0, sr);
            let (g2, k2, a1_2) = Svf::coeffs(self.cur_f2, 8.0, sr);
            let (g3, k3, a1_3) = Svf::coeffs(self.cur_f3, 9.0, sr);
            let (gf, kf, a1_f) = Svf::coeffs(target.noise_hz, 3.5, sr);

            let t_sec = self.total_samples as f32 * inv_sr;
            let f0 = if self.sung {
                self.vib_phase = (self.vib_phase + TAU * 5.5 * (step_n as f32) * inv_sr) % TAU;
                self.base_f0 * (1.0 + 0.015 * self.vib_phase.sin())
            } else {
                // Gentle natural prosodic inflection curve.
                self.base_f0 * (1.0 + 0.06 * (t_sec * 3.1).sin() - 0.03 * (t_sec * 1.3).min(1.0))
            };
            let phase_inc = f0 * inv_sr;

            let voiced_mix = target.voiced * (1.0 - self.breathiness * 0.90);
            let whisper_noise = target.voiced * self.breathiness * 0.75;
            let fric_mix = target.noise;
            let f2_weight = 0.55 + 0.35 * self.bright_tilt;
            let f3_weight = 0.28 + 0.30 * self.bright_tilt;
            let span_len_f = self.span_len.max(1) as f32;

            for i in 0..step_n {
                let pos_in_span = (self.span_len - self.span_rem + i) as f32;
                let fade_in = (pos_in_span / (0.004 * sr).max(1.0)).min(1.0);
                let fade_out = ((span_len_f - pos_in_span) / (0.004 * sr).max(1.0)).clamp(0.0, 1.0);
                let env = fade_in * fade_out;

                self.phase += phase_inc;
                if self.phase >= 1.0 {
                    self.phase -= 1.0;
                }
                // Soft glottal pulse (fundamental + upper harmonics, low aliasing).
                let ph = self.phase * TAU;
                let glottal = 0.55 * ph.sin()
                    + 0.30 * (2.0 * ph).sin()
                    + 0.18 * (3.0 * ph).sin()
                    + 0.10 * (4.0 * ph).sin();

                let noise = self.next_noise();
                let exc = glottal * voiced_mix + noise * whisper_noise;

                let (_, b1, _) = self.f1.run_coeffs(exc, g1, k1, a1_1);
                let (_, b2, _) = self.f2.run_coeffs(exc, g2, k2, a1_2);
                let (_, b3, _) = self.f3.run_coeffs(exc, g3, k3, a1_3);
                let (_, bf, _) = self.fric.run_coeffs(noise, gf, kf, a1_f);

                let formant_sum = b1 * 0.85 + b2 * f2_weight + b3 * f3_weight;
                let raw = (formant_sum + bf * fric_mix * 0.55) * self.cur_gain * env;
                let safe = if raw.is_finite() {
                    raw.clamp(-0.85, 0.85)
                } else {
                    0.0
                };
                out.samples[written + i] = safe;
            }

            written += step_n;
            self.span_rem -= step_n;
            self.total_samples += step_n as u64;
        }

        out.len = written;
        out.sample_rate = self.sample_rate as u32;
        out.epoch = epoch;
        out.viseme_len = vlen;
        written > 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voice_stream::voice_stream_channel;
    use std::io::Cursor;

    #[test]
    fn fpvs1_pcm16_and_f32_roundtrip_and_checksum_rejection() {
        let mut pcm = [0.0_f32; VOICE_FRAME_SAMPLES];
        for (i, s) in pcm.iter_mut().enumerate() {
            *s = 0.65 * (i as f32 * 0.07).sin();
        }
        let vis = [
            StreamViseme { offset_samples: 0, phoneme_id: 10, amp: 0.9 },
            StreamViseme { offset_samples: 480, phoneme_id: 11, amp: 0.5 },
        ];

        // PCM16 round-trip & compact size check.
        let mut buf16 = Vec::new();
        encode_frame(&mut buf16, VoiceWireCodec::Pcm16, 48_000, 7, &pcm, &vis).unwrap();
        assert_eq!(
            buf16.len(),
            VOICE_WIRE_HEADER_BYTES + 2 * VOICE_WIRE_VISEME_BYTES + VOICE_FRAME_SAMPLES * 2 + 4
        );
        let mut out = PoppedVoiceFrame::default();
        let mut cur = Cursor::new(&buf16);
        assert_eq!(decode_frame_from_reader(&mut cur, &mut out).unwrap(), Some(48_000));
        assert_eq!(out.len, VOICE_FRAME_SAMPLES);
        assert_eq!(out.epoch, 7);
        assert_eq!(out.viseme_len, 2);
        assert_eq!(out.visemes[1].phoneme_id, 11);
        for (&a, &b) in pcm.iter().zip(&out.samples[..out.len]) {
            assert!((a - b).abs() < 1e-4);
        }
        // Clean EOF returns Ok(None).
        assert_eq!(decode_frame_from_reader(&mut cur, &mut out).unwrap(), None);

        // 1-bit flip in payload rejected as ChecksumMismatch.
        let mut corrupted = buf16.clone();
        corrupted[VOICE_WIRE_HEADER_BYTES + 20] ^= 0x01;
        let mut ccur = Cursor::new(&corrupted);
        assert_eq!(
            decode_frame_from_reader(&mut ccur, &mut out),
            Err(VoiceWireError::ChecksumMismatch)
        );

        // F32 round-trip with NaN sanitized cleanly.
        let mut pcm_nan = pcm;
        pcm_nan[12] = f32::NAN;
        let mut buf32 = Vec::new();
        encode_frame(&mut buf32, VoiceWireCodec::F32, 48_000, 9, &pcm_nan, &vis).unwrap();
        let mut cur32 = Cursor::new(&buf32);
        assert_eq!(decode_frame_from_reader(&mut cur32, &mut out).unwrap(), Some(48_000));
        assert_eq!(out.samples[12], 0.0);
        assert!((out.samples[13] - pcm[13]).abs() < 1e-6);
    }

    #[test]
    fn fpvs1_rejects_invalid_bounds_and_wire_nan_sanitized() {
        let mut buf = Vec::new();
        assert_eq!(
            encode_frame(&mut buf, VoiceWireCodec::Pcm16, 0, 1, &[0.0; 8], &[]),
            Err(VoiceWireError::InvalidSampleRate)
        );
        assert_eq!(
            encode_frame(
                &mut buf,
                VoiceWireCodec::Pcm16,
                48_000,
                1,
                &[0.0; VOICE_FRAME_SAMPLES + 1],
                &[]
            ),
            Err(VoiceWireError::FrameTooLarge)
        );
        assert_eq!(
            encode_frame(
                &mut buf,
                VoiceWireCodec::Pcm16,
                48_000,
                1,
                &[0.0; 8],
                &[StreamViseme { offset_samples: 8, phoneme_id: 10, amp: 0.5 }]
            ),
            Err(VoiceWireError::VisemeOutOfBounds)
        );

        // Hand-craft a valid-checksum F32 frame containing raw wire NaN; decode must sanitize to 0.0.
        let mut raw = Vec::new();
        raw.extend_from_slice(VOICE_WIRE_MAGIC);
        raw.push(VOICE_WIRE_VERSION);
        raw.push(VoiceWireCodec::F32 as u8);
        raw.extend_from_slice(&48_000u32.to_le_bytes());
        raw.extend_from_slice(&2u16.to_le_bytes());
        raw.push(0u8);
        raw.extend_from_slice(&1u64.to_le_bytes());
        raw.extend_from_slice(&f32::NAN.to_le_bytes());
        raw.extend_from_slice(&0.5f32.to_le_bytes());
        let mut h = FNV1A_32_OFFSET;
        fnv1a_32_update(&mut h, &raw);
        raw.extend_from_slice(&h.to_le_bytes());

        let mut out = PoppedVoiceFrame::default();
        let mut cur = Cursor::new(&raw);
        assert_eq!(decode_frame_from_reader(&mut cur, &mut out).unwrap(), Some(48_000));
        assert_eq!(out.samples[0], 0.0);
        assert_eq!(out.samples[1], 0.5);
    }

    #[test]
    fn cache_lru_and_atomic_disk_persistence() {
        let dir = std::env::temp_dir().join(format!("fpvs1-cache-unit-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);

        let k1 = voice_cache_key(1, "hello", VoiceEffort::Conversational, false);
        let k2 = voice_cache_key(2, "world", VoiceEffort::Shouting, false);
        let k3 = voice_cache_key(3, "sing", VoiceEffort::Sung, true);
        assert_ne!(k1, k2);
        assert_ne!(k2, k3);

        let mut frame1 = Vec::new();
        encode_frame(&mut frame1, VoiceWireCodec::Pcm16, 48_000, 1, &[0.25; 64], &[]).unwrap();

        let mut cache = VoiceStreamCache::new(2).with_disk_dir(dir.clone());
        cache.put(k1, frame1.clone());
        cache.put(k2, frame1.clone());
        // Touch k1 so k2 is LRU.
        assert!(cache.get(k1).is_some());
        cache.put(k3, frame1.clone());
        assert_eq!(cache.len(), 2);
        assert!(cache.contains_in_memory(k1));
        assert!(!cache.contains_in_memory(k2));
        assert!(cache.contains_in_memory(k3));

        // Disk reload recovers evicted k2 and streams into producer.
        let (mut prod, mut cons) = voice_stream_channel(4);
        let ep = prod.epoch();
        let pushed = cache.stream_cached(k2, &mut prod, ep).unwrap();
        assert_eq!(pushed, Some(1));
        let mut popped = PoppedVoiceFrame::default();
        assert!(cons.pop_live_frame(&mut popped));
        assert_eq!(popped.len, 64);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn live_contour_streamer_is_finite_and_speaker_unique() {
        let spans = [(10u8, 0.05), (11, 0.05), (7, 0.03), (0, 0.02)];
        let s1 = LiveContourStreamer::new(101, VoiceEffort::Conversational, false);
        let s2 = LiveContourStreamer::new(202, VoiceEffort::Conversational, false);
        let mut b1 = Vec::new();
        let mut b2 = Vec::new();
        let n1 = s1.encode_to_wire(&spans, VoiceWireCodec::Pcm16, 1, &mut b1).unwrap();
        let n2 = s2.encode_to_wire(&spans, VoiceWireCodec::Pcm16, 1, &mut b2).unwrap();
        assert!(n1 >= 7 && n1 == n2);
        assert_ne!(b1, b2, "distinct speakers must synthesize unique contours");

        let mut cur = Cursor::new(&b1);
        let mut out = PoppedVoiceFrame::default();
        let mut peak = 0.0_f32;
        while let Some(sr) = decode_frame_from_reader(&mut cur, &mut out).unwrap() {
            assert_eq!(sr, 48_000);
            for &s in &out.samples[..out.len] {
                assert!(s.is_finite() && s.abs() <= 0.86);
                peak = peak.max(s.abs());
            }
        }
        assert!(peak > 0.02, "synthesized speech must be audible");
    }

    #[test]
    fn unsorted_visemes_rejected_rate_clamped_and_cache_key_rate_distinct() {
        let mut buf = Vec::new();
        let unsorted = [
            StreamViseme { offset_samples: 20, phoneme_id: 10, amp: 0.8 },
            StreamViseme { offset_samples: 10, phoneme_id: 11, amp: 0.8 },
        ];
        assert_eq!(
            encode_frame(&mut buf, VoiceWireCodec::Pcm16, 48_000, 1, &[0.1; 32], &unsorted),
            Err(VoiceWireError::UnsortedVisemes)
        );

        // Forge valid-checksum wire frame with unsorted viseme offsets; decode must reject.
        let mut forged = Vec::new();
        forged.extend_from_slice(VOICE_WIRE_MAGIC);
        forged.push(VOICE_WIRE_VERSION);
        forged.push(VoiceWireCodec::Pcm16 as u8);
        forged.extend_from_slice(&48_000u32.to_le_bytes());
        forged.extend_from_slice(&32u16.to_le_bytes());
        forged.push(2u8);
        forged.extend_from_slice(&1u64.to_le_bytes());
        // viseme 0 at offset 20, viseme 1 at offset 10
        forged.extend_from_slice(&20u16.to_le_bytes());
        forged.push(10u8);
        forged.extend_from_slice(&40_000u16.to_le_bytes());
        forged.extend_from_slice(&10u16.to_le_bytes());
        forged.push(11u8);
        forged.extend_from_slice(&40_000u16.to_le_bytes());
        forged.extend_from_slice(&[0u8; 64]);
        let mut h = FNV1A_32_OFFSET;
        fnv1a_32_update(&mut h, &forged);
        forged.extend_from_slice(&h.to_le_bytes());

        let mut out = PoppedVoiceFrame::default();
        let mut cur = Cursor::new(&forged);
        assert_eq!(
            decode_frame_from_reader(&mut cur, &mut out),
            Err(VoiceWireError::UnsortedVisemes)
        );

        // LiveContourStreamer sample rate clamped to 8_000..=192_000.
        assert_eq!(
            LiveContourStreamer::new(1, VoiceEffort::Conversational, false)
                .with_sample_rate(0)
                .sample_rate(),
            8_000
        );
        assert_eq!(
            LiveContourStreamer::new(1, VoiceEffort::Conversational, false)
                .with_sample_rate(4_000)
                .sample_rate(),
            8_000
        );
        assert_eq!(
            LiveContourStreamer::new(1, VoiceEffort::Conversational, false)
                .with_sample_rate(500_000)
                .sample_rate(),
            192_000
        );
        assert_eq!(
            LiveContourStreamer::new(1, VoiceEffort::Conversational, false)
                .with_sample_rate(24_000)
                .sample_rate(),
            24_000
        );

        // Cache keys incorporate sample rate cleanly.
        let k24 = voice_cache_key_with_rate(7, "hello", VoiceEffort::Conversational, false, 24_000);
        let k48 = voice_cache_key_with_rate(7, "hello", VoiceEffort::Conversational, false, 48_000);
        assert_ne!(k24, k48);
        assert_eq!(k48, voice_cache_key(7, "hello", VoiceEffort::Conversational, false));
    }

    #[test]
    fn backpressure_detects_disconnect_and_bounded_timeout() {
        // 1. Disconnected consumer exits immediately without spinning or hanging.
        let (mut prod, cons) = voice_stream_channel(2);
        let ep = prod.epoch();
        assert!(prod.push_frame(ep, &[0.1; 16], &[]));
        assert!(prod.push_frame(ep, &[0.1; 16], &[]));
        drop(cons);
        let t0 = Instant::now();
        let res = push_with_backpressure_timeout(
            &mut prod,
            ep,
            48_000,
            &[0.1; 16],
            &[],
            Duration::from_secs(2),
        );
        assert_eq!(res, Ok(false));
        assert!(t0.elapsed() < Duration::from_millis(50));

        // 2. Stalled consumer hits bounded BackpressureTimeout instead of infinite hang.
        let (mut prod2, _cons2) = voice_stream_channel(2);
        let ep2 = prod2.epoch();
        assert!(prod2.push_frame(ep2, &[0.2; 16], &[]));
        assert!(prod2.push_frame(ep2, &[0.2; 16], &[]));
        let t1 = Instant::now();
        let res2 = push_with_backpressure_timeout(
            &mut prod2,
            ep2,
            48_000,
            &[0.2; 16],
            &[],
            Duration::from_millis(25),
        );
        assert_eq!(res2, Err(VoiceWireError::BackpressureTimeout));
        assert!(t1.elapsed() >= Duration::from_millis(20));
        assert!(t1.elapsed() < Duration::from_millis(250));
    }

    #[cfg(unix)]
    #[test]
    fn sidecar_barge_in_kills_descendants_holding_stdout() {
        let transport = SidecarVoiceTransport::new(SidecarVoiceConfig {
            program: PathBuf::from("/bin/sh"),
            args: vec!["-c".into(), "sleep 5 & wait".into()],
        });
        let (mut prod, mut cons) = voice_stream_channel(8);
        let ep = prod.epoch();
        let cancel = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(40));
            cons.barge_in();
            cons
        });
        let t0 = Instant::now();
        let res = transport.stream_stdin_bytes(b"", &mut prod, ep);
        let _cons = cancel.join().expect("cancel thread");
        assert_eq!(res, Ok(0));
        assert!(
            t0.elapsed() < Duration::from_secs(2),
            "barge-in should kill descendant holding stdout, took {:?}",
            t0.elapsed()
        );
    }

    #[cfg(unix)]
    #[test]
    fn sidecar_barge_in_cancels_after_clean_stdout_eof() {
        let transport = SidecarVoiceTransport::new(SidecarVoiceConfig {
            program: PathBuf::from("/bin/sh"),
            args: vec!["-c".into(), "exec 1>&-; sleep 5".into()],
        });
        let (mut prod, mut cons) = voice_stream_channel(8);
        let ep = prod.epoch();
        let cancel = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(60));
            cons.barge_in();
            cons
        });
        let t0 = Instant::now();
        let res = transport.stream_stdin_bytes(b"", &mut prod, ep);
        let _cons = cancel.join().expect("cancel thread");
        assert_eq!(res, Ok(0));
        assert!(
            t0.elapsed() < Duration::from_secs(2),
            "barge-in should still terminate sidecar after stdout EOF, took {:?}",
            t0.elapsed()
        );
    }
}
