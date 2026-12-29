// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Multiplexed resident `FPVD1` voice daemon protocol, exact `256 KiB`
//! shared-memory ring specification, and causal negative-latency
//! [`VoicePrewarmer`] (`#954` Moonshots #1 & #2).
//!
//! Zero `unsafe`, zero GPL dependencies, zero per-utterance `fork/exec`.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::io::{Cursor, ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, mpsc};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

#[cfg(unix)]
use std::os::unix::net::{UnixListener, UnixStream};

use crate::island_soundscape::{MAX_ACTIVE_VOICES, VoiceEffort};
use crate::voice_stream::{
    DEFAULT_RING_FRAMES, MAX_FRAME_VISEMES, PoppedVoiceFrame, VOICE_FRAME_SAMPLES,
    VoiceStreamProducer,
};
use crate::voice_wire::{
    LiveContourStreamer, VOICE_WIRE_VISEME_BYTES, VoiceStreamCache, VoiceWireCodec, VoiceWireError,
    decode_frame_from_reader, encode_frame, voice_cache_key_with_rate,
};

/// 5-byte magic identifying the multiplexed resident voice daemon protocol (`FPVD1`).
pub const DAEMON_PROTO_MAGIC: &[u8; 5] = b"FPVD1";
/// Strict cap on any single daemon frame payload (`64 KiB`) so malformed input never OOMs.
pub const MAX_DAEMON_PAYLOAD_BYTES: usize = 65_536;
/// Fixed header size on the wire: `1-byte tag + 4-byte LE payload length`.
pub const DAEMON_FRAME_HEADER_BYTES: usize = 5;
/// Read/write timeout used by resident Unix socket threads to poll shutdown promptly.
const DAEMON_POLL_TIMEOUT: Duration = Duration::from_millis(50);
/// Bounded client-side pending `MSG_AUDIO` frame cap when a playback ring is full.
pub const MAX_PENDING_AUDIO_FRAMES: usize = 2048;
/// Maximum time client backpressure waits for a live consumer to drain ring space.
const DAEMON_BACKPRESSURE_WAIT: Duration = Duration::from_secs(2);

/// Client -> daemon: synthesize an utterance into `(slot, epoch)`.
pub const MSG_SYNTH: u8 = 1;
/// Client -> daemon: instant atomic barge-in cancellation on `(slot, new_epoch)`.
pub const MSG_CANCEL: u8 = 2;
/// Daemon -> client: one encoded `FPVS1` frame tagged with `(slot, epoch)`.
pub const MSG_AUDIO: u8 = 3;
/// Daemon -> client: utterance synthesis complete for `(slot, epoch)`.
pub const MSG_DONE: u8 = 4;
/// Client -> daemon: request clean daemon shutdown.
pub const MSG_SHUTDOWN: u8 = 5;
/// Client -> daemon: health/RTT ping.
pub const MSG_PING: u8 = 6;
/// Daemon -> client: health/RTT pong echoing ping nonce.
pub const MSG_PONG: u8 = 7;

// ---------------------------------------------------------------------------
// 256 KiB Shared-Memory Ring Layout Specification (`FPSHM001`)
// ---------------------------------------------------------------------------

/// 8-byte magic header for the `256 KiB` shared-memory voice ring contract.
pub const SHM_MAGIC: [u8; 8] = *b"FPSHM001";
/// Shared-memory layout format version.
pub const SHM_VERSION: u32 = 1;
/// Exact total size of the shared-memory pool (`256 KiB`).
pub const SHM_TOTAL_BYTES: usize = 262_144;
/// Cache-line alignment separating atomic slot descriptors and frame payloads.
pub const SHM_CACHE_LINE: usize = 64;
/// Number of voice slots in the shared-memory pool.
pub const SHM_SLOT_COUNT: usize = MAX_ACTIVE_VOICES;
/// Frames per slot ring (`8 × 20 ms = 160 ms` jitter buffer).
pub const SHM_RING_FRAMES: usize = DEFAULT_RING_FRAMES;
/// Per-frame metadata header bytes (`epoch: u64, sr: u32, len: u16, vlen: u8, pad: u8`).
pub const SHM_FRAME_HEADER_BYTES: usize = 16;
/// Unpadded bytes for one `20 ms` `i16` PCM + viseme frame.
const SHM_FRAME_RAW_BYTES: usize =
    SHM_FRAME_HEADER_BYTES + MAX_FRAME_VISEMES * VOICE_WIRE_VISEME_BYTES + VOICE_FRAME_SAMPLES * 2;
/// Cache-line-aligned stride per frame slot in bytes (`1,984 B`).
pub const SHM_FRAME_STRIDE_BYTES: usize =
    ((SHM_FRAME_RAW_BYTES + SHM_CACHE_LINE - 1) / SHM_CACHE_LINE) * SHM_CACHE_LINE;
/// Byte offset of the 16 cache-line-aligned slot descriptors.
pub const SHM_SLOT_TABLE_OFFSET: usize = SHM_CACHE_LINE;
/// Byte offset where the ring frame data arena begins.
pub const SHM_DATA_OFFSET: usize = SHM_SLOT_TABLE_OFFSET + SHM_SLOT_COUNT * SHM_CACHE_LINE;
/// Total bytes consumed by header + slot descriptors + all ring frames (`255,040 B`).
pub const SHM_USED_BYTES: usize =
    SHM_DATA_OFFSET + SHM_SLOT_COUNT * SHM_RING_FRAMES * SHM_FRAME_STRIDE_BYTES;

// Compile-time proofs that the entire 16×8×20ms PCM+viseme pool fits in exact 256 KiB.
const _: () = {
    assert!(SHM_TOTAL_BYTES == 262_144);
    assert!(SHM_SLOT_TABLE_OFFSET % SHM_CACHE_LINE == 0);
    assert!(SHM_DATA_OFFSET % SHM_CACHE_LINE == 0);
    assert!(SHM_FRAME_STRIDE_BYTES % SHM_CACHE_LINE == 0);
    assert!(SHM_USED_BYTES <= SHM_TOTAL_BYTES);
};

/// Parsed global header from a `256 KiB` `FPSHM001` shared-memory pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShmHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub total_bytes: u32,
    pub slot_count: u16,
    pub ring_frames: u16,
    pub frame_samples: u16,
    pub max_visemes: u16,
    pub frame_stride: u32,
    pub slot_table_offset: u32,
    pub data_offset: u32,
    pub daemon_heartbeat: u64,
}

/// Byte offsets describing one cache-line-isolated slot inside [`ShmPoolLayout`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShmSlotOffsets {
    pub slot: usize,
    /// Offset of this slot's 64-byte atomic descriptor (`head, tail, epoch, state, sr, ...`).
    pub descriptor_offset: usize,
    pub head_offset: usize,
    pub tail_offset: usize,
    pub epoch_offset: usize,
    pub state_offset: usize,
    pub sample_rate_offset: usize,
    /// Start offset of this slot's 8-frame ring arena.
    pub ring_data_offset: usize,
    /// Total bytes assigned to this slot's frame ring.
    pub ring_data_bytes: usize,
    /// Stride in bytes between consecutive frames in this slot.
    pub frame_stride_bytes: usize,
}

/// Pure safe layout contract for an external `shm_open`/`mmap` GPL `ursula-daemon`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShmPoolLayout;

impl ShmPoolLayout {
    /// Returns the cache-line-aligned offsets for `slot` (`0..SHM_SLOT_COUNT`).
    #[must_use]
    pub const fn slot_offsets(slot: usize) -> Option<ShmSlotOffsets> {
        if slot >= SHM_SLOT_COUNT {
            return None;
        }
        let desc = SHM_SLOT_TABLE_OFFSET + slot * SHM_CACHE_LINE;
        let ring_bytes = SHM_RING_FRAMES * SHM_FRAME_STRIDE_BYTES;
        let ring_data = SHM_DATA_OFFSET + slot * ring_bytes;
        Some(ShmSlotOffsets {
            slot,
            descriptor_offset: desc,
            head_offset: desc,
            tail_offset: desc + 4,
            epoch_offset: desc + 8,
            state_offset: desc + 16,
            sample_rate_offset: desc + 20,
            ring_data_offset: ring_data,
            ring_data_bytes: ring_bytes,
            frame_stride_bytes: SHM_FRAME_STRIDE_BYTES,
        })
    }

    /// Returns the byte offset of frame `frame_idx % SHM_RING_FRAMES` inside `slot`.
    #[must_use]
    pub const fn frame_offset(slot: usize, frame_idx: usize) -> Option<usize> {
        if slot >= SHM_SLOT_COUNT {
            return None;
        }
        let idx = frame_idx % SHM_RING_FRAMES;
        let ring_bytes = SHM_RING_FRAMES * SHM_FRAME_STRIDE_BYTES;
        Some(SHM_DATA_OFFSET + slot * ring_bytes + idx * SHM_FRAME_STRIDE_BYTES)
    }

    /// Initializes the 64-byte global header and all 16 slot descriptor offsets into `dst`.
    pub fn write_header(dst: &mut [u8]) -> Result<(), DaemonError> {
        if dst.len() < SHM_DATA_OFFSET {
            return Err(DaemonError::ShmBufferTooSmall(dst.len()));
        }
        dst[..SHM_DATA_OFFSET].fill(0);
        dst[0..8].copy_from_slice(&SHM_MAGIC);
        dst[8..12].copy_from_slice(&SHM_VERSION.to_le_bytes());
        dst[12..16].copy_from_slice(&(SHM_TOTAL_BYTES as u32).to_le_bytes());
        dst[16..18].copy_from_slice(&(SHM_SLOT_COUNT as u16).to_le_bytes());
        dst[18..20].copy_from_slice(&(SHM_RING_FRAMES as u16).to_le_bytes());
        dst[20..22].copy_from_slice(&(VOICE_FRAME_SAMPLES as u16).to_le_bytes());
        dst[22..24].copy_from_slice(&(MAX_FRAME_VISEMES as u16).to_le_bytes());
        dst[24..28].copy_from_slice(&(SHM_FRAME_STRIDE_BYTES as u32).to_le_bytes());
        dst[28..32].copy_from_slice(&(SHM_SLOT_TABLE_OFFSET as u32).to_le_bytes());
        dst[32..36].copy_from_slice(&(SHM_DATA_OFFSET as u32).to_le_bytes());
        for slot in 0..SHM_SLOT_COUNT {
            if let Some(off) = Self::slot_offsets(slot) {
                let d = off.descriptor_offset;
                dst[d + 24..d + 28].copy_from_slice(&(off.ring_data_offset as u32).to_le_bytes());
                dst[d + 28..d + 32].copy_from_slice(&(off.ring_data_bytes as u32).to_le_bytes());
            }
        }
        Ok(())
    }

    /// Validates an `FPSHM001` header buffer (at least 64 bytes) against the exact layout spec.
    pub fn validate_header(bytes: &[u8]) -> Result<ShmHeader, DaemonError> {
        if bytes.len() < SHM_CACHE_LINE {
            return Err(DaemonError::ShmBufferTooSmall(bytes.len()));
        }
        let mut magic = [0u8; 8];
        magic.copy_from_slice(&bytes[0..8]);
        if magic != SHM_MAGIC {
            return Err(DaemonError::ShmInvalidMagic);
        }
        let version = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        if version != SHM_VERSION {
            return Err(DaemonError::ShmUnsupportedVersion(version));
        }
        let total_bytes = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        let slot_count = u16::from_le_bytes([bytes[16], bytes[17]]);
        let ring_frames = u16::from_le_bytes([bytes[18], bytes[19]]);
        let frame_samples = u16::from_le_bytes([bytes[20], bytes[21]]);
        let max_visemes = u16::from_le_bytes([bytes[22], bytes[23]]);
        let frame_stride = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);
        let slot_table_offset = u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]);
        let data_offset = u32::from_le_bytes([bytes[32], bytes[33], bytes[34], bytes[35]]);
        let daemon_heartbeat = u64::from_le_bytes([
            bytes[36], bytes[37], bytes[38], bytes[39], bytes[40], bytes[41], bytes[42], bytes[43],
        ]);

        if total_bytes as usize != SHM_TOTAL_BYTES {
            return Err(DaemonError::ShmInvalidLayout("total_bytes mismatch"));
        }
        if usize::from(slot_count) != SHM_SLOT_COUNT {
            return Err(DaemonError::ShmInvalidLayout("slot_count mismatch"));
        }
        if usize::from(ring_frames) != SHM_RING_FRAMES {
            return Err(DaemonError::ShmInvalidLayout("ring_frames mismatch"));
        }
        if usize::from(frame_samples) != VOICE_FRAME_SAMPLES {
            return Err(DaemonError::ShmInvalidLayout("frame_samples mismatch"));
        }
        if usize::from(max_visemes) != MAX_FRAME_VISEMES {
            return Err(DaemonError::ShmInvalidLayout("max_visemes mismatch"));
        }
        if frame_stride as usize != SHM_FRAME_STRIDE_BYTES {
            return Err(DaemonError::ShmInvalidLayout("frame_stride mismatch"));
        }
        if slot_table_offset as usize != SHM_SLOT_TABLE_OFFSET {
            return Err(DaemonError::ShmInvalidLayout("slot_table_offset mismatch"));
        }
        if data_offset as usize != SHM_DATA_OFFSET {
            return Err(DaemonError::ShmInvalidLayout("data_offset mismatch"));
        }
        let end = (data_offset as usize)
            .checked_add(
                usize::from(slot_count)
                    .saturating_mul(usize::from(ring_frames))
                    .saturating_mul(frame_stride as usize),
            )
            .ok_or(DaemonError::ShmInvalidLayout("layout overflow"))?;
        if end > total_bytes as usize {
            return Err(DaemonError::ShmInvalidLayout("arena exceeds total_bytes"));
        }

        Ok(ShmHeader {
            magic,
            version,
            total_bytes,
            slot_count,
            ring_frames,
            frame_samples,
            max_visemes,
            frame_stride,
            slot_table_offset,
            data_offset,
            daemon_heartbeat,
        })
    }
}

// ---------------------------------------------------------------------------
// Multiplexed Wire Framing (`FPVD1`)
// ---------------------------------------------------------------------------

/// Typed errors for `FPVD1` daemon framing, resident transport, and `FPSHM001` validation.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum DaemonError {
    #[error("daemon payload length {0} exceeds MAX_DAEMON_PAYLOAD_BYTES")]
    PayloadTooLarge(u32),
    #[error("unknown daemon message tag {0}")]
    UnknownTag(u8),
    #[error("malformed payload for daemon message tag {0}")]
    MalformedPayload(u8),
    #[error("invalid UTF-8 text in MSG_SYNTH")]
    InvalidUtf8,
    #[error("invalid voice slot {0} (must be < MAX_ACTIVE_VOICES)")]
    InvalidSlot(u8),
    #[error("invalid effort tag {0}")]
    InvalidEffort(u8),
    #[error("invalid sample rate {0}")]
    InvalidSampleRate(u32),
    #[error("unexpected EOF in daemon stream")]
    UnexpectedEof,
    #[error("FPVS1 wire error: {0}")]
    Wire(#[from] VoiceWireError),
    #[error("invalid FPSHM001 magic header")]
    ShmInvalidMagic,
    #[error("unsupported FPSHM001 version {0}")]
    ShmUnsupportedVersion(u32),
    #[error("shared-memory buffer too small ({0} bytes)")]
    ShmBufferTooSmall(usize),
    #[error("invalid FPSHM001 layout: {0}")]
    ShmInvalidLayout(&'static str),
    #[error("I/O error: {0}")]
    Io(String),
}

/// 5-byte binary frame header (`tag: u8`, `len: u32 LE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DaemonFrameHeader {
    pub tag: u8,
    pub len: u32,
}

/// Multiplexed message carried over a persistent `FPVD1` duplex byte stream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DaemonMessage {
    Synth {
        slot: u8,
        epoch: u64,
        speaker_id: u64,
        sample_rate: u32,
        effort: VoiceEffort,
        sung: bool,
        text: String,
    },
    Cancel {
        slot: u8,
        new_epoch: u64,
    },
    Audio {
        slot: u8,
        epoch: u64,
        frame: Vec<u8>,
    },
    Done {
        slot: u8,
        epoch: u64,
        frame_count: u32,
    },
    Shutdown,
    Ping {
        nonce: u64,
    },
    Pong {
        nonce: u64,
    },
}

#[inline]
fn effort_to_byte(effort: VoiceEffort) -> u8 {
    match effort {
        VoiceEffort::Whisper => 0,
        VoiceEffort::Conversational => 1,
        VoiceEffort::Shouting => 2,
        VoiceEffort::Sung => 3,
    }
}

#[inline]
fn effort_from_byte(b: u8) -> Result<VoiceEffort, DaemonError> {
    match b {
        0 => Ok(VoiceEffort::Whisper),
        1 => Ok(VoiceEffort::Conversational),
        2 => Ok(VoiceEffort::Shouting),
        3 => Ok(VoiceEffort::Sung),
        other => Err(DaemonError::InvalidEffort(other)),
    }
}

#[inline]
fn check_slot(slot: u8) -> Result<(), DaemonError> {
    if usize::from(slot) >= MAX_ACTIVE_VOICES {
        return Err(DaemonError::InvalidSlot(slot));
    }
    Ok(())
}

fn encode_daemon_msg(msg: &DaemonMessage) -> Result<(u8, Vec<u8>), DaemonError> {
    match msg {
        DaemonMessage::Synth {
            slot,
            epoch,
            speaker_id,
            sample_rate,
            effort,
            sung,
            text,
        } => {
            check_slot(*slot)?;
            if *sample_rate == 0 {
                return Err(DaemonError::InvalidSampleRate(0));
            }
            let total = 23 + text.len();
            if total > MAX_DAEMON_PAYLOAD_BYTES {
                return Err(DaemonError::PayloadTooLarge(total as u32));
            }
            let mut payload = Vec::with_capacity(total);
            payload.push(*slot);
            payload.extend_from_slice(&epoch.to_le_bytes());
            payload.extend_from_slice(&speaker_id.to_le_bytes());
            payload.extend_from_slice(&sample_rate.to_le_bytes());
            payload.push(effort_to_byte(*effort));
            payload.push(u8::from(*sung));
            payload.extend_from_slice(text.as_bytes());
            Ok((MSG_SYNTH, payload))
        }
        DaemonMessage::Cancel { slot, new_epoch } => {
            check_slot(*slot)?;
            let mut payload = Vec::with_capacity(9);
            payload.push(*slot);
            payload.extend_from_slice(&new_epoch.to_le_bytes());
            Ok((MSG_CANCEL, payload))
        }
        DaemonMessage::Audio { slot, epoch, frame } => {
            check_slot(*slot)?;
            let total = 9 + frame.len();
            if total > MAX_DAEMON_PAYLOAD_BYTES {
                return Err(DaemonError::PayloadTooLarge(total as u32));
            }
            let mut payload = Vec::with_capacity(total);
            payload.push(*slot);
            payload.extend_from_slice(&epoch.to_le_bytes());
            payload.extend_from_slice(frame);
            Ok((MSG_AUDIO, payload))
        }
        DaemonMessage::Done {
            slot,
            epoch,
            frame_count,
        } => {
            check_slot(*slot)?;
            let mut payload = Vec::with_capacity(13);
            payload.push(*slot);
            payload.extend_from_slice(&epoch.to_le_bytes());
            payload.extend_from_slice(&frame_count.to_le_bytes());
            Ok((MSG_DONE, payload))
        }
        DaemonMessage::Shutdown => Ok((MSG_SHUTDOWN, Vec::new())),
        DaemonMessage::Ping { nonce } => Ok((MSG_PING, nonce.to_le_bytes().to_vec())),
        DaemonMessage::Pong { nonce } => Ok((MSG_PONG, nonce.to_le_bytes().to_vec())),
    }
}

fn frame_daemon_msg(msg: &DaemonMessage) -> Result<Vec<u8>, DaemonError> {
    let (tag, payload) = encode_daemon_msg(msg)?;
    if payload.len() > MAX_DAEMON_PAYLOAD_BYTES {
        return Err(DaemonError::PayloadTooLarge(payload.len() as u32));
    }
    let mut out = Vec::with_capacity(DAEMON_FRAME_HEADER_BYTES + payload.len());
    out.push(tag);
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(&payload);
    Ok(out)
}

#[inline]
fn should_stop(global_shutdown: Option<&AtomicBool>, conn_stop: Option<&AtomicBool>) -> bool {
    global_shutdown.is_some_and(|s| s.load(Ordering::Acquire))
        || conn_stop.is_some_and(|s| s.load(Ordering::Acquire))
}

fn write_daemon_msg_pollable<W: Write>(
    w: &mut W,
    msg: &DaemonMessage,
    global_shutdown: Option<&AtomicBool>,
    conn_stop: Option<&AtomicBool>,
) -> Result<(), DaemonError> {
    let bytes = frame_daemon_msg(msg)?;
    let cancellable = global_shutdown.is_some() || conn_stop.is_some();
    let mut off = 0usize;
    while off < bytes.len() {
        if should_stop(global_shutdown, conn_stop) {
            return Err(DaemonError::Io("daemon shutting down".into()));
        }
        match w.write(&bytes[off..]) {
            Ok(0) => return Err(DaemonError::UnexpectedEof),
            Ok(n) => off += n,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e)
                if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut)
                    && cancellable =>
            {
                continue;
            }
            Err(e) => return Err(DaemonError::Io(e.to_string())),
        }
    }
    loop {
        if should_stop(global_shutdown, conn_stop) {
            return Err(DaemonError::Io("daemon shutting down".into()));
        }
        match w.flush() {
            Ok(()) => return Ok(()),
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e)
                if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut)
                    && cancellable =>
            {
                continue;
            }
            Err(e) => return Err(DaemonError::Io(e.to_string())),
        }
    }
}

/// Encodes and writes one [`DaemonMessage`] with a strict `<= 64 KiB` payload cap.
pub fn write_daemon_msg<W: Write>(w: &mut W, msg: &DaemonMessage) -> Result<(), DaemonError> {
    write_daemon_msg_pollable(w, msg, None, None)
}

/// Returns `true` if `candidate` is strictly newer than `current` in wrapping
/// `u64` half-space arithmetic (prevents stale out-of-order frames from rolling
/// back a slot epoch).
#[inline]
fn is_newer_epoch(candidate: u64, current: u64) -> bool {
    candidate != current && candidate.wrapping_sub(current) < (1u64 << 63)
}

/// Atomically advances `slot_epoch` to `candidate` iff `candidate >= current`
/// in wrapping half-space. Returns `false` if `candidate` is stale.
#[inline]
fn advance_slot_epoch(slot_epoch: &AtomicU64, candidate: u64) -> bool {
    let mut cur = slot_epoch.load(Ordering::Acquire);
    loop {
        if candidate == cur {
            return true;
        }
        if !is_newer_epoch(candidate, cur) {
            return false;
        }
        match slot_epoch.compare_exchange_weak(
            cur,
            candidate,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => return true,
            Err(actual) => cur = actual,
        }
    }
}

fn read_exact_with_shutdown<R: Read>(
    r: &mut R,
    buf: &mut [u8],
    allow_clean_eof: bool,
    shutdown: Option<&AtomicBool>,
) -> Result<bool, DaemonError> {
    let mut off = 0usize;
    while off < buf.len() {
        match r.read(&mut buf[off..]) {
            Ok(0) => {
                if allow_clean_eof && off == 0 {
                    return Ok(false);
                }
                return Err(DaemonError::UnexpectedEof);
            }
            Ok(n) => off += n,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e)
                if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut)
                    && shutdown.is_some() =>
            {
                if shutdown.is_some_and(|s| s.load(Ordering::Acquire)) {
                    return Ok(false);
                }
                continue;
            }
            Err(e) => return Err(DaemonError::Io(e.to_string())),
        }
    }
    Ok(true)
}

fn read_daemon_msg_pollable<R: Read>(
    r: &mut R,
    shutdown: Option<&AtomicBool>,
) -> Result<Option<DaemonMessage>, DaemonError> {
    let mut hdr = [0u8; DAEMON_FRAME_HEADER_BYTES];
    if !read_exact_with_shutdown(r, &mut hdr, true, shutdown)? {
        return Ok(None);
    }
    let header = DaemonFrameHeader {
        tag: hdr[0],
        len: u32::from_le_bytes([hdr[1], hdr[2], hdr[3], hdr[4]]),
    };
    if header.len as usize > MAX_DAEMON_PAYLOAD_BYTES {
        return Err(DaemonError::PayloadTooLarge(header.len));
    }

    let mut payload = vec![0u8; header.len as usize];
    if !payload.is_empty() && !read_exact_with_shutdown(r, &mut payload, false, shutdown)? {
        return Ok(None);
    }

    match header.tag {
        MSG_SYNTH => {
            if payload.len() < 23 {
                return Err(DaemonError::MalformedPayload(MSG_SYNTH));
            }
            let slot = payload[0];
            check_slot(slot)?;
            let epoch = u64::from_le_bytes(payload[1..9].try_into().unwrap());
            let speaker_id = u64::from_le_bytes(payload[9..17].try_into().unwrap());
            let sample_rate = u32::from_le_bytes(payload[17..21].try_into().unwrap());
            if sample_rate == 0 {
                return Err(DaemonError::InvalidSampleRate(0));
            }
            let effort = effort_from_byte(payload[21])?;
            let sung = payload[22] != 0;
            let text = String::from_utf8(payload[23..].to_vec())
                .map_err(|_| DaemonError::InvalidUtf8)?;
            Ok(Some(DaemonMessage::Synth {
                slot,
                epoch,
                speaker_id,
                sample_rate,
                effort,
                sung,
                text,
            }))
        }
        MSG_CANCEL => {
            if payload.len() != 9 {
                return Err(DaemonError::MalformedPayload(MSG_CANCEL));
            }
            let slot = payload[0];
            check_slot(slot)?;
            let new_epoch = u64::from_le_bytes(payload[1..9].try_into().unwrap());
            Ok(Some(DaemonMessage::Cancel { slot, new_epoch }))
        }
        MSG_AUDIO => {
            if payload.len() < 10 {
                return Err(DaemonError::MalformedPayload(MSG_AUDIO));
            }
            let slot = payload[0];
            check_slot(slot)?;
            let epoch = u64::from_le_bytes(payload[1..9].try_into().unwrap());
            Ok(Some(DaemonMessage::Audio {
                slot,
                epoch,
                frame: payload[9..].to_vec(),
            }))
        }
        MSG_DONE => {
            if payload.len() != 13 {
                return Err(DaemonError::MalformedPayload(MSG_DONE));
            }
            let slot = payload[0];
            check_slot(slot)?;
            let epoch = u64::from_le_bytes(payload[1..9].try_into().unwrap());
            let frame_count = u32::from_le_bytes(payload[9..13].try_into().unwrap());
            Ok(Some(DaemonMessage::Done {
                slot,
                epoch,
                frame_count,
            }))
        }
        MSG_SHUTDOWN => {
            if !payload.is_empty() {
                return Err(DaemonError::MalformedPayload(MSG_SHUTDOWN));
            }
            Ok(Some(DaemonMessage::Shutdown))
        }
        MSG_PING => {
            if payload.len() != 8 {
                return Err(DaemonError::MalformedPayload(MSG_PING));
            }
            let nonce = u64::from_le_bytes(payload[0..8].try_into().unwrap());
            Ok(Some(DaemonMessage::Ping { nonce }))
        }
        MSG_PONG => {
            if payload.len() != 8 {
                return Err(DaemonError::MalformedPayload(MSG_PONG));
            }
            let nonce = u64::from_le_bytes(payload[0..8].try_into().unwrap());
            Ok(Some(DaemonMessage::Pong { nonce }))
        }
        other => Err(DaemonError::UnknownTag(other)),
    }
}

/// Reads and validates one [`DaemonMessage`] from `r`.
///
/// Returns `Ok(None)` on clean EOF before the 5-byte frame header, and rejects
/// oversized payloads (`> MAX_DAEMON_PAYLOAD_BYTES`) before allocating.
pub fn read_daemon_msg<R: Read>(r: &mut R) -> Result<Option<DaemonMessage>, DaemonError> {
    read_daemon_msg_pollable(r, None)
}

// ---------------------------------------------------------------------------
// Deterministic text -> viseme span mapper for ResidentVoiceDaemon
// ---------------------------------------------------------------------------

fn text_to_spans(text: &str) -> Vec<(u8, f32)> {
    let mut spans = Vec::with_capacity(text.len().max(1));
    for ch in text.bytes() {
        let (id, dur) = match ch.to_ascii_lowercase() {
            b'a' => (10, 0.065),
            b'e' => (12, 0.060),
            b'i' | b'y' => (11, 0.058),
            b'o' => (13, 0.068),
            b'u' => (14, 0.065),
            b'p' | b'b' | b'm' => (1, 0.042),
            b'f' | b'v' => (2, 0.045),
            b't' | b'd' | b'l' => (4, 0.038),
            b'k' | b'g' | b'h' | b'q' | b'c' => (5, 0.040),
            b's' | b'z' | b'x' => (7, 0.048),
            b'n' => (8, 0.042),
            b'r' | b'w' => (9, 0.045),
            b'j' => (6, 0.046),
            b' ' | b',' | b'.' | b'!' | b'?' | b'-' => (0, 0.035),
            _ => continue,
        };
        spans.push((id, dur));
    }
    if spans.is_empty() {
        spans.push((10, 0.08));
        spans.push((0, 0.04));
    }
    spans
}

struct ActiveSynthJob {
    slot: u8,
    epoch: u64,
    cache_key: u64,
    frames: Vec<Vec<u8>>,
    cursor: usize,
    from_cache: bool,
}

struct SynthJobRequest {
    slot: u8,
    epoch: u64,
    speaker_id: u64,
    sample_rate: u32,
    effort: VoiceEffort,
    sung: bool,
    text: String,
}

enum SynthWorkerCmd {
    Start(SynthJobRequest),
    Stop,
}

fn enqueue_prepared_job(
    active: &mut Vec<ActiveSynthJob>,
    req: SynthJobRequest,
    slot_epochs: &[AtomicU64; MAX_ACTIVE_VOICES],
    cache: &Arc<Mutex<VoiceStreamCache>>,
) -> Result<(), DaemonError> {
    let cur_epoch = slot_epochs[usize::from(req.slot)].load(Ordering::Acquire);
    if cur_epoch != req.epoch {
        // Cancelled before synthesis even started: skip wasted CPU.
        return Ok(());
    }
    let job = prepare_synth_job(
        cache,
        req.slot,
        req.epoch,
        req.speaker_id,
        req.sample_rate,
        req.effort,
        req.sung,
        &req.text,
    )?;
    // Re-check epoch in case a barge-in cancel arrived during synthesis.
    if slot_epochs[usize::from(job.slot)].load(Ordering::Acquire) != job.epoch {
        return Ok(());
    }
    active.retain(|j| j.slot != job.slot);
    active.push(job);
    Ok(())
}

fn run_synth_multiplexer<W: Write + Send + 'static>(
    rx: mpsc::Receiver<SynthWorkerCmd>,
    writer: Arc<Mutex<W>>,
    slot_epochs: Arc<[AtomicU64; MAX_ACTIVE_VOICES]>,
    cache: Arc<Mutex<VoiceStreamCache>>,
    global_shutdown: Option<Arc<AtomicBool>>,
    conn_stop: Arc<AtomicBool>,
) {
    let mut active: Vec<ActiveSynthJob> = Vec::with_capacity(MAX_ACTIVE_VOICES);

    loop {
        if should_stop(global_shutdown.as_deref(), Some(&conn_stop)) {
            return;
        }
        // Drain any newly queued synth jobs without blocking when active jobs exist.
        if active.is_empty() {
            match rx.recv() {
                Ok(SynthWorkerCmd::Start(req)) => {
                    if enqueue_prepared_job(&mut active, req, &slot_epochs, &cache).is_err() {
                        return;
                    }
                }
                Ok(SynthWorkerCmd::Stop) | Err(_) => break,
            }
        }
        loop {
            match rx.try_recv() {
                Ok(SynthWorkerCmd::Start(req)) => {
                    if enqueue_prepared_job(&mut active, req, &slot_epochs, &cache).is_err() {
                        return;
                    }
                }
                Ok(SynthWorkerCmd::Stop) => return,
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => return,
            }
        }

        // Round-robin: emit exactly one frame per active slot per pass (zero head-of-line blocking).
        let mut i = 0usize;
        while i < active.len() {
            if should_stop(global_shutdown.as_deref(), Some(&conn_stop)) {
                return;
            }
            let job = &mut active[i];
            let cur_epoch = slot_epochs[usize::from(job.slot)].load(Ordering::Acquire);
            if cur_epoch != job.epoch {
                active.swap_remove(i);
                continue;
            }
            if job.cursor < job.frames.len() {
                let frame_bytes = job.frames[job.cursor].clone();
                job.cursor += 1;
                let msg = DaemonMessage::Audio {
                    slot: job.slot,
                    epoch: job.epoch,
                    frame: frame_bytes,
                };
                if let Ok(mut w) = writer.lock() {
                    if write_daemon_msg_pollable(
                        &mut *w,
                        &msg,
                        global_shutdown.as_deref(),
                        Some(&conn_stop),
                    )
                    .is_err()
                    {
                        return;
                    }
                } else {
                    return;
                }
                i += 1;
            } else {
                let finished = active.swap_remove(i);
                let frame_count = finished.frames.len() as u32;
                if !finished.from_cache && frame_count > 0 {
                    let mut combined = Vec::new();
                    for f in &finished.frames {
                        combined.extend_from_slice(f);
                    }
                    if let Ok(mut c) = cache.lock() {
                        c.put(finished.cache_key, combined);
                    }
                }
                let done = DaemonMessage::Done {
                    slot: finished.slot,
                    epoch: finished.epoch,
                    frame_count,
                };
                if let Ok(mut w) = writer.lock() {
                    if write_daemon_msg_pollable(
                        &mut *w,
                        &done,
                        global_shutdown.as_deref(),
                        Some(&conn_stop),
                    )
                    .is_err()
                    {
                        return;
                    }
                } else {
                    return;
                }
            }
        }
    }
}

fn prepare_synth_job(
    cache: &Arc<Mutex<VoiceStreamCache>>,
    slot: u8,
    epoch: u64,
    speaker_id: u64,
    sample_rate: u32,
    effort: VoiceEffort,
    sung: bool,
    text: &str,
) -> Result<ActiveSynthJob, DaemonError> {
    let key = voice_cache_key_with_rate(speaker_id, text, effort, sung, sample_rate);
    let mut from_cache = false;
    let mut frames = Vec::new();

    if let Ok(mut c) = cache.lock() {
        if let Some(cached) = c.get(key) {
            let mut cur = Cursor::new(&*cached);
            let mut scratch = PoppedVoiceFrame::default();
            while let Some(sr) = decode_frame_from_reader(&mut cur, &mut scratch)? {
                let mut reencoded = Vec::new();
                encode_frame(
                    &mut reencoded,
                    VoiceWireCodec::Pcm16,
                    sr,
                    epoch,
                    &scratch.samples[..scratch.len],
                    &scratch.visemes[..scratch.viseme_len],
                )?;
                frames.push(reencoded);
            }
            from_cache = !frames.is_empty();
        }
    }

    if !from_cache {
        let spans = text_to_spans(text);
        let streamer = LiveContourStreamer::new(speaker_id, effort, sung)
            .with_sample_rate(sample_rate);
        let mut cursor = streamer.cursor(&spans);
        let mut scratch = PoppedVoiceFrame::default();
        while cursor.next_frame(epoch, &mut scratch) {
            let mut enc = Vec::new();
            encode_frame(
                &mut enc,
                VoiceWireCodec::Pcm16,
                streamer.sample_rate(),
                epoch,
                &scratch.samples[..scratch.len],
                &scratch.visemes[..scratch.viseme_len],
            )?;
            frames.push(enc);
        }
    }

    Ok(ActiveSynthJob {
        slot,
        epoch,
        cache_key: key,
        frames,
        cursor: 0,
        from_cache,
    })
}

/// Threaded multiplexed resident voice daemon backed by [`VoiceStreamCache`] and
/// [`LiveContourStreamer`]. Serves all 16 slots concurrently over a single socket.
pub struct ResidentVoiceDaemon {
    #[cfg(unix)]
    socket_path: Option<PathBuf>,
    shutdown: Arc<AtomicBool>,
    handle: Option<JoinHandle<Result<(), DaemonError>>>,
}

impl std::fmt::Debug for ResidentVoiceDaemon {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ResidentVoiceDaemon")
            .field("running", &self.handle.is_some())
            .finish()
    }
}

impl ResidentVoiceDaemon {
    /// Runs the multiplexed `FPVD1` protocol loop over any `(Read, Write)` duplex pair.
    pub fn serve_stream<R: Read + Send + 'static, W: Write + Send + 'static>(
        reader: R,
        writer: W,
        cache: Arc<Mutex<VoiceStreamCache>>,
    ) -> JoinHandle<Result<(), DaemonError>> {
        std::thread::spawn(move || Self::run_connection(reader, writer, cache, None))
    }

    fn run_connection<R: Read, W: Write + Send + 'static>(
        mut reader: R,
        writer: W,
        cache: Arc<Mutex<VoiceStreamCache>>,
        global_shutdown: Option<Arc<AtomicBool>>,
    ) -> Result<(), DaemonError> {
        let writer = Arc::new(Mutex::new(writer));
        let slot_epochs: Arc<[AtomicU64; MAX_ACTIVE_VOICES]> =
            Arc::new(std::array::from_fn(|_| AtomicU64::new(0)));
        let (tx, rx) = mpsc::channel::<SynthWorkerCmd>();

        let conn_stop = Arc::new(AtomicBool::new(false));
        let worker_writer = Arc::clone(&writer);
        let worker_epochs = Arc::clone(&slot_epochs);
        let worker_cache = Arc::clone(&cache);
        let worker_shutdown = global_shutdown.clone();
        let worker_conn_stop = Arc::clone(&conn_stop);
        let worker = std::thread::spawn(move || {
            run_synth_multiplexer(
                rx,
                worker_writer,
                worker_epochs,
                worker_cache,
                worker_shutdown,
                worker_conn_stop,
            );
        });

        let mut res = Ok(());
        loop {
            if global_shutdown
                .as_ref()
                .is_some_and(|s| s.load(Ordering::Acquire))
            {
                break;
            }
            let msg = match read_daemon_msg_pollable(&mut reader, global_shutdown.as_deref()) {
                Ok(Some(m)) => m,
                Ok(None) => break,
                Err(e) => {
                    res = Err(e);
                    break;
                }
            };
            match msg {
                DaemonMessage::Synth {
                    slot,
                    epoch,
                    speaker_id,
                    sample_rate,
                    effort,
                    sung,
                    text,
                } => {
                    if !advance_slot_epoch(&slot_epochs[usize::from(slot)], epoch) {
                        continue;
                    }
                    let req = SynthJobRequest {
                        slot,
                        epoch,
                        speaker_id,
                        sample_rate,
                        effort,
                        sung,
                        text,
                    };
                    if tx.send(SynthWorkerCmd::Start(req)).is_err() {
                        break;
                    }
                }
                DaemonMessage::Cancel { slot, new_epoch } => {
                    let _ = advance_slot_epoch(&slot_epochs[usize::from(slot)], new_epoch);
                }
                DaemonMessage::Ping { nonce } => {
                    if let Ok(mut w) = writer.lock() {
                        if let Err(e) = write_daemon_msg_pollable(
                            &mut *w,
                            &DaemonMessage::Pong { nonce },
                            global_shutdown.as_deref(),
                            Some(&conn_stop),
                        ) {
                            res = Err(e);
                            break;
                        }
                    }
                }
                DaemonMessage::Shutdown => break,
                DaemonMessage::Audio { .. } | DaemonMessage::Done { .. } | DaemonMessage::Pong { .. } => {}
            }
        }

        conn_stop.store(true, Ordering::Release);
        let _ = tx.send(SynthWorkerCmd::Stop);
        let _ = worker.join();
        res
    }

    /// Binds a Unix domain socket at `path` and serves multiplexed `FPVD1` connections
    /// on a background thread until dropped or sent `MSG_SHUTDOWN`.
    #[cfg(unix)]
    pub fn spawn_unix(
        path: impl AsRef<Path>,
        cache: Arc<Mutex<VoiceStreamCache>>,
    ) -> Result<Self, DaemonError> {
        let sock_path: PathBuf = path.as_ref().to_path_buf();
        let _ = std::fs::remove_file(&sock_path);
        let listener =
            UnixListener::bind(&sock_path).map_err(|e| DaemonError::Io(e.to_string()))?;
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop_flag = Arc::clone(&shutdown);

        let handle = std::thread::spawn(move || -> Result<(), DaemonError> {
            let mut conn_handles: Vec<JoinHandle<Result<(), DaemonError>>> = Vec::new();
            for incoming in listener.incoming() {
                // Reap finished connection threads so long-lived daemons never leak handles.
                let mut i = 0usize;
                while i < conn_handles.len() {
                    if conn_handles[i].is_finished() {
                        let _ = conn_handles.swap_remove(i).join();
                    } else {
                        i += 1;
                    }
                }
                if stop_flag.load(Ordering::Acquire) {
                    break;
                }
                let stream = match incoming {
                    Ok(s) => s,
                    Err(e)
                        if matches!(
                            e.kind(),
                            ErrorKind::Interrupted
                                | ErrorKind::WouldBlock
                                | ErrorKind::ConnectionAborted
                                | ErrorKind::ConnectionReset
                        ) =>
                    {
                        continue;
                    }
                    Err(e) => return Err(DaemonError::Io(e.to_string())),
                };
                if stop_flag.load(Ordering::Acquire) {
                    break;
                }
                // A client that disconnects before accept() can fail setsockopt/try_clone on BSD/macOS;
                // drop that single client cleanly instead of tearing down the daemon accept loop.
                if stream.set_read_timeout(Some(DAEMON_POLL_TIMEOUT)).is_err()
                    || stream.set_write_timeout(Some(DAEMON_POLL_TIMEOUT)).is_err()
                {
                    continue;
                }
                let Ok(mut reader) = stream.try_clone() else {
                    continue;
                };
                let c = Arc::clone(&cache);
                let s = Arc::clone(&stop_flag);
                conn_handles.push(std::thread::spawn(move || {
                    let mut magic = [0u8; 5];
                    if !read_exact_with_shutdown(&mut reader, &mut magic, true, Some(&s))? {
                        return Ok(());
                    }
                    if &magic != DAEMON_PROTO_MAGIC {
                        return Err(DaemonError::Io("invalid FPVD1 protocol magic".to_string()));
                    }
                    Self::run_connection(reader, stream, c, Some(s))
                }));
            }
            for h in conn_handles {
                let _ = h.join();
            }
            Ok(())
        });

        Ok(Self {
            socket_path: Some(sock_path),
            shutdown,
            handle: Some(handle),
        })
    }

    /// Socket filesystem path (Unix only).
    #[cfg(unix)]
    #[must_use]
    pub fn socket_path(&self) -> Option<&Path> {
        self.socket_path.as_deref()
    }

    /// Stops the daemon thread cleanly and removes its Unix socket file.
    pub fn stop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        #[cfg(unix)]
        if let Some(ref p) = self.socket_path {
            // Wake blocking accept().
            let _ = UnixStream::connect(p);
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        #[cfg(unix)]
        if let Some(p) = self.socket_path.take() {
            let _ = std::fs::remove_file(p);
        }
    }
}

impl Drop for ResidentVoiceDaemon {
    fn drop(&mut self) {
        self.stop();
    }
}

struct PendingAudioFrame {
    slot: u8,
    epoch: u64,
    frame: Vec<u8>,
}

/// Client handle for a persistent multiplexed `FPVD1` resident voice daemon.
pub struct VoiceDaemonClient<R, W> {
    reader: R,
    writer: W,
    scratch: PoppedVoiceFrame,
    pending_audio: VecDeque<PendingAudioFrame>,
}

impl<R, W> std::fmt::Debug for VoiceDaemonClient<R, W> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VoiceDaemonClient").finish()
    }
}

#[cfg(unix)]
impl VoiceDaemonClient<UnixStream, UnixStream> {
    /// Connects to a resident `FPVD1` daemon listening on Unix socket `path`.
    pub fn connect_unix(path: impl AsRef<Path>) -> Result<Self, DaemonError> {
        let mut stream = UnixStream::connect(path).map_err(|e| DaemonError::Io(e.to_string()))?;
        stream
            .write_all(DAEMON_PROTO_MAGIC)
            .map_err(|e| DaemonError::Io(e.to_string()))?;
        stream.flush().map_err(|e| DaemonError::Io(e.to_string()))?;
        let reader = stream.try_clone().map_err(|e| DaemonError::Io(e.to_string()))?;
        Ok(Self::new(reader, stream))
    }
}

impl<R: Read, W: Write> VoiceDaemonClient<R, W> {
    /// Wraps any duplex `(Read, Write)` byte stream pair.
    #[must_use]
    pub fn new(reader: R, writer: W) -> Self {
        Self {
            reader,
            writer,
            scratch: PoppedVoiceFrame::default(),
            pending_audio: VecDeque::new(),
        }
    }

    /// Number of decoded-pending `MSG_AUDIO` frames retained waiting for ring space.
    #[must_use]
    pub fn pending_audio_len(&self) -> usize {
        self.pending_audio.len()
    }

    /// Flushes retained `MSG_AUDIO` frames into `producers` while preserving per-slot
    /// FIFO order and dropping stale epochs or disconnected slots.
    pub fn flush_pending(
        &mut self,
        producers: &mut [Option<VoiceStreamProducer>],
    ) -> Result<usize, DaemonError> {
        let n = self.pending_audio.len();
        if n == 0 {
            return Ok(0);
        }
        let mut blocked = [false; MAX_ACTIVE_VOICES];
        let mut flushed = 0usize;
        for _ in 0..n {
            let Some(item) = self.pending_audio.pop_front() else {
                break;
            };
            let slot_idx = usize::from(item.slot);
            let Some(Some(prod)) = producers.get_mut(slot_idx) else {
                continue;
            };
            if prod.epoch() != item.epoch || prod.is_disconnected() {
                continue;
            }
            if slot_idx < blocked.len() && blocked[slot_idx] {
                self.pending_audio.push_back(item);
                continue;
            }
            let mut cur = Cursor::new(&item.frame);
            let Some(sr) = decode_frame_from_reader(&mut cur, &mut self.scratch)? else {
                continue;
            };
            if prod.push_frame_with_rate(
                item.epoch,
                sr,
                &self.scratch.samples[..self.scratch.len],
                &self.scratch.visemes[..self.scratch.viseme_len],
            ) {
                flushed += 1;
            } else if prod.epoch() == item.epoch && !prod.is_disconnected() && sr != 0 {
                if slot_idx < blocked.len() {
                    blocked[slot_idx] = true;
                }
                self.pending_audio.push_back(item);
            }
        }
        Ok(flushed)
    }

    fn enqueue_pending(
        &mut self,
        producers: &mut [Option<VoiceStreamProducer>],
        slot: u8,
        epoch: u64,
        frame: &[u8],
    ) -> Result<(), DaemonError> {
        let deadline = Instant::now() + DAEMON_BACKPRESSURE_WAIT;
        while self.pending_audio.len() >= MAX_PENDING_AUDIO_FRAMES {
            let slot_cancelled = match producers.get(usize::from(slot)) {
                Some(Some(prod)) => prod.epoch() != epoch || prod.is_disconnected(),
                _ => true,
            };
            if slot_cancelled {
                return Ok(());
            }
            let _ = self.flush_pending(producers)?;
            if self.pending_audio.len() < MAX_PENDING_AUDIO_FRAMES {
                break;
            }
            if Instant::now() >= deadline {
                return Err(DaemonError::Io(
                    "daemon client pending audio buffer full".into(),
                ));
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        self.pending_audio.push_back(PendingAudioFrame {
            slot,
            epoch,
            frame: frame.to_vec(),
        });
        Ok(())
    }

    /// Submits a synthesis job onto `(slot, epoch)` over the persistent connection.
    #[allow(clippy::too_many_arguments)]
    pub fn submit_synth(
        &mut self,
        slot: u8,
        epoch: u64,
        speaker_id: u64,
        sample_rate: u32,
        effort: VoiceEffort,
        sung: bool,
        text: &str,
    ) -> Result<(), DaemonError> {
        write_daemon_msg(
            &mut self.writer,
            &DaemonMessage::Synth {
                slot,
                epoch,
                speaker_id,
                sample_rate,
                effort,
                sung,
                text: text.to_string(),
            },
        )
    }

    /// Sends an instant atomic barge-in cancellation for `slot`.
    pub fn cancel_slot(&mut self, slot: u8, new_epoch: u64) -> Result<(), DaemonError> {
        write_daemon_msg(&mut self.writer, &DaemonMessage::Cancel { slot, new_epoch })
    }

    /// Sends a health/RTT ping frame.
    pub fn ping(&mut self, nonce: u64) -> Result<(), DaemonError> {
        write_daemon_msg(&mut self.writer, &DaemonMessage::Ping { nonce })
    }

    /// Requests a clean daemon exit.
    pub fn shutdown(&mut self) -> Result<(), DaemonError> {
        write_daemon_msg(&mut self.writer, &DaemonMessage::Shutdown)
    }

    /// Reads one message from the daemon, routing decoded `MSG_AUDIO` frames directly
    /// into `producers[slot]`, retaining frames in strict per-slot FIFO order when a
    /// ring is full, and dropping stale epochs automatically.
    pub fn poll_one(
        &mut self,
        producers: &mut [Option<VoiceStreamProducer>],
    ) -> Result<Option<DaemonMessage>, DaemonError> {
        let _ = self.flush_pending(producers)?;
        let Some(msg) = read_daemon_msg(&mut self.reader)? else {
            return Ok(None);
        };
        if let DaemonMessage::Audio {
            slot,
            epoch,
            ref frame,
        } = msg
        {
            let active = matches!(
                producers.get(usize::from(slot)),
                Some(Some(prod)) if prod.epoch() == epoch && !prod.is_disconnected()
            );
            if active {
                let has_pending = self
                    .pending_audio
                    .iter()
                    .any(|p| p.slot == slot && p.epoch == epoch);
                if has_pending {
                    self.enqueue_pending(producers, slot, epoch, frame)?;
                } else {
                    let mut cur = Cursor::new(frame);
                    if let Some(sr) = decode_frame_from_reader(&mut cur, &mut self.scratch)? {
                        let pushed = match producers.get_mut(usize::from(slot)) {
                            Some(Some(prod)) => prod.push_frame_with_rate(
                                epoch,
                                sr,
                                &self.scratch.samples[..self.scratch.len],
                                &self.scratch.visemes[..self.scratch.viseme_len],
                            ),
                            _ => false,
                        };
                        if !pushed {
                            let still_active = matches!(
                                producers.get(usize::from(slot)),
                                Some(Some(prod)) if prod.epoch() == epoch && !prod.is_disconnected()
                            );
                            if still_active && sr != 0 {
                                self.enqueue_pending(producers, slot, epoch, frame)?;
                            }
                        }
                    }
                }
            }
        }
        Ok(Some(msg))
    }

    /// Pumps daemon messages until EOF or `stop_when(msg)` returns `true`.
    pub fn poll_or_run_reader(
        &mut self,
        producers: &mut [Option<VoiceStreamProducer>],
        mut stop_when: impl FnMut(&DaemonMessage) -> bool,
    ) -> Result<usize, DaemonError> {
        let mut count = 0usize;
        while let Some(msg) = self.poll_one(producers)? {
            count += 1;
            if stop_when(&msg) {
                break;
            }
        }
        Ok(count)
    }

    /// Measures round-trip ping/pong latency while continuing to route incoming audio.
    pub fn ping_rtt(
        &mut self,
        nonce: u64,
        producers: &mut [Option<VoiceStreamProducer>],
    ) -> Result<Duration, DaemonError> {
        let t0 = Instant::now();
        self.ping(nonce)?;
        let mut got_pong = false;
        self.poll_or_run_reader(producers, |m| {
            if *m == (DaemonMessage::Pong { nonce }) {
                got_pong = true;
                true
            } else {
                false
            }
        })?;
        if got_pong {
            Ok(t0.elapsed())
        } else {
            Err(DaemonError::UnexpectedEof)
        }
    }
}

// ---------------------------------------------------------------------------
// Causal Negative-Latency Voice Pre-Warmer (`#954` Moonshot #2)
// ---------------------------------------------------------------------------

/// Default maximum pending pre-warm jobs held by [`VoicePrewarmer`].
pub const DEFAULT_MAX_PREWARM_JOBS: usize = 64;

/// Pending speculative synthesis job scheduled as an NPC approaches a listener/partner.
#[derive(Clone, Debug, PartialEq)]
pub struct PrewarmJob {
    pub key: u64,
    pub speaker_id: u64,
    pub text: String,
    pub effort: VoiceEffort,
    pub sung: bool,
    pub sample_rate: u32,
    pub eta_s: f32,
}

/// Bounded scheduler that pre-warms imminent NPC greetings into [`VoiceStreamCache`]
/// so arrival triggers an instant `0.0 ms` cache hit.
#[derive(Clone, Debug)]
pub struct VoicePrewarmer {
    max_pending: usize,
    pending: BTreeMap<u64, PrewarmJob>,
    warmed: BTreeSet<u64>,
    warmed_order: VecDeque<u64>,
    max_warmed: usize,
}

impl Default for VoicePrewarmer {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_PREWARM_JOBS)
    }
}

impl VoicePrewarmer {
    /// Creates a pre-warmer bounded to `max_pending` queued jobs.
    #[must_use]
    pub fn new(max_pending: usize) -> Self {
        let cap = max_pending.max(1);
        let max_warmed = cap.saturating_mul(4);
        Self {
            max_pending: cap,
            pending: BTreeMap::new(),
            warmed: BTreeSet::new(),
            warmed_order: VecDeque::with_capacity(max_warmed.min(256)),
            max_warmed,
        }
    }

    /// Number of pending pre-warm jobs waiting to be synthesized.
    #[must_use]
    pub fn len(&self) -> usize {
        self.pending.len()
    }

    /// Whether no pre-warm jobs are queued.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }

    /// Maximum queued jobs permitted before farthest-ETA eviction kicks in.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.max_pending
    }

    /// Schedules an approaching NPC line for pre-warming.
    ///
    /// Returns `false` if already warmed, already pending (updates ETA if closer),
    /// non-finite ETA, or farther than every existing entry when at capacity.
    #[allow(clippy::too_many_arguments)]
    pub fn schedule_approach(
        &mut self,
        key: u64,
        speaker_id: u64,
        text: &str,
        effort: VoiceEffort,
        sung: bool,
        sample_rate: u32,
        eta_s: f32,
    ) -> bool {
        if self.warmed.contains(&key) {
            return false;
        }
        self.schedule_approach_inner(key, speaker_id, text, effort, sung, sample_rate, eta_s)
    }

    /// Like [`Self::schedule_approach`], but consults `cache` directly so keys
    /// evicted from `cache` are pruned from the local warmed tracker and can be
    /// re-scheduled cleanly without drift.
    #[allow(clippy::too_many_arguments)]
    pub fn schedule_approach_with_cache(
        &mut self,
        cache: &VoiceStreamCache,
        key: u64,
        speaker_id: u64,
        text: &str,
        effort: VoiceEffort,
        sung: bool,
        sample_rate: u32,
        eta_s: f32,
    ) -> bool {
        if cache.contains_in_memory(key) {
            self.record_warmed(key);
            return false;
        }
        if self.warmed.remove(&key) {
            self.warmed_order.retain(|&k| k != key);
        }
        self.schedule_approach_inner(key, speaker_id, text, effort, sung, sample_rate, eta_s)
    }

    #[allow(clippy::too_many_arguments)]
    fn schedule_approach_inner(
        &mut self,
        key: u64,
        speaker_id: u64,
        text: &str,
        effort: VoiceEffort,
        sung: bool,
        sample_rate: u32,
        eta_s: f32,
    ) -> bool {
        if !eta_s.is_finite() || sample_rate == 0 {
            return false;
        }
        let clean_eta = eta_s.max(0.0);
        if let Some(existing) = self.pending.get_mut(&key) {
            if clean_eta < existing.eta_s {
                existing.eta_s = clean_eta;
            }
            return false;
        }
        if self.pending.len() >= self.max_pending {
            let farthest = self
                .pending
                .iter()
                .max_by(|(ka, a), (kb, b)| a.eta_s.total_cmp(&b.eta_s).then_with(|| kb.cmp(ka)))
                .map(|(&k, j)| (k, j.eta_s));
            match farthest {
                Some((evict_k, evict_eta)) if clean_eta < evict_eta => {
                    self.pending.remove(&evict_k);
                }
                _ => return false,
            }
        }
        self.pending.insert(
            key,
            PrewarmJob {
                key,
                speaker_id,
                text: text.to_string(),
                effort,
                sung,
                sample_rate,
                eta_s: clean_eta,
            },
        );
        true
    }

    /// Cancels a pending approach job cleanly.
    pub fn cancel_approach(&mut self, key: u64) {
        self.pending.remove(&key);
    }

    /// Drains up to `max_jobs` pending jobs sorted earliest `eta_s` first.
    pub fn drain_ready(&mut self, max_jobs: usize) -> Vec<PrewarmJob> {
        if max_jobs == 0 || self.pending.is_empty() {
            return Vec::new();
        }
        let mut keys: Vec<(f32, u64)> = self
            .pending
            .iter()
            .map(|(&k, j)| (j.eta_s, k))
            .collect();
        keys.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let take = max_jobs.min(keys.len());
        let mut out = Vec::with_capacity(take);
        for (_, k) in keys.into_iter().take(take) {
            if let Some(job) = self.pending.remove(&k) {
                out.push(job);
            }
        }
        out
    }

    fn record_warmed(&mut self, key: u64) {
        if self.warmed.contains(&key) {
            return;
        }
        while self.warmed.len() >= self.max_warmed {
            let Some(oldest) = self.warmed_order.pop_front() else {
                self.warmed.clear();
                break;
            };
            self.warmed.remove(&oldest);
        }
        if self.warmed.insert(key) {
            self.warmed_order.push_back(key);
        }
    }

    fn prune_warmed(&mut self, cache: &VoiceStreamCache) {
        let before = self.warmed.len();
        self.warmed.retain(|k| cache.contains_in_memory(*k));
        if self.warmed.len() != before {
            self.warmed_order.retain(|k| self.warmed.contains(k));
        }
    }

    /// Warms up to `max_jobs` imminent jobs into `cache`, skipping any already cached.
    /// Returns the number of newly synthesized lines placed into `cache`.
    pub fn warm_into_cache(
        &mut self,
        cache: &mut VoiceStreamCache,
        max_jobs: usize,
        mut synthesize: impl FnMut(&PrewarmJob) -> Vec<u8>,
    ) -> usize {
        self.prune_warmed(cache);
        let jobs = self.drain_ready(max_jobs);
        let mut warmed_count = 0usize;
        for job in jobs {
            if cache.get(job.key).is_some() {
                self.record_warmed(job.key);
                continue;
            }
            let bytes = synthesize(&job);
            if !bytes.is_empty() {
                cache.put(job.key, bytes);
                self.record_warmed(job.key);
                warmed_count += 1;
            }
        }
        warmed_count
    }

    /// Returns `true` if `key` is already warm inside `cache`.
    #[must_use]
    pub fn has_warmed(&self, cache: &mut VoiceStreamCache, key: u64) -> bool {
        cache.get(key).is_some()
    }
}
