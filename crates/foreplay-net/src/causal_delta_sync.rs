// SPDX-License-Identifier: MPL-2.0
//! Moonshot 8: `1/60th`-Bandwidth Deterministic Causal State-Delta Replication
//! (`foreplay-net::causal_delta_sync`, `MPL-2.0`, zero `unsafe`).
//!
//! Bridges `foreplay_core::causal_field` (`WorldField`, `WorldFieldCompactDiffPacket`,
//! `WorldFieldDeltaPacket`, `PhysTalkCommand`) with [`ReplicationGraphGrid2D`] spatial
//! dormancy culling and [`IrisSpatialPrioritizer`] / [`BitPackWriter`] bit-level codecs:
//!
//! - **Zero visual Gaussian replication:** Only coarse `32 B` `WorldFieldCell32` sparse
//!   word diffs, bounded [`PhysTalkCommand`] / [`CausalShockwaveEvent`] events, and a
//!   deterministic `tick_seed` cross the wire.
//! - **Prefix/bitpack + delta-RLE byte compression (`compress_causal_frame` / `decompress_causal_frame`):**
//!   Chunk-grouped 256-bit occupancy bitmaps / delta-indices, `flags_epoch` prediction,
//!   per-`u16`-lane wrapping delta prefix bitpacking, and PackBits byte-RLE achieving
//!   **`< 40 KB/s` at `20 Hz`** for `~500` active cells/tick (`> 1,500x` savings vs `64 MB/s`
//!   raw splat replication).
//! - **Bit-exact reconstruction (`digest_fnv1a` parity):** Reordering guards, bounded
//!   out-of-order frame buffering, baseline ACK epoch tracking, and AOI eviction/re-entry.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;

use bevy_math::Vec3;
use foreplay_core::causal_field::{
    CausalFieldError, CompactCellWordDiff, FIELD_CHUNK_X, FIELD_CHUNK_Y, FIELD_CHUNK_Z,
    FieldCellCoord, FieldChunk3D, FieldChunkCoord, PhysTalkCommand, WorldField, WorldFieldCell32,
    WorldFieldCompactDiffPacket,
};

use crate::iris_quantized::{
    BitPackReader, BitPackWriter, IrisNetError, IrisSpatialPrioritizer,
    IrisSpatialPrioritizerConfig, PrioritizedEntityCandidate, ReplicationCameraView,
};
use crate::repgraph_netprediction::ReplicationGraphGrid2D;

/// Wire magic for compressed Moonshot 8 causal replication frames (`"CFZ2"`).
pub const CAUSAL_SYNC_MAGIC: [u8; 4] = *b"CFZ2";
/// Current wire format version for [`compress_causal_frame`].
pub const CAUSAL_SYNC_VERSION: u8 = 1;
/// Default causal replication cadence (`20 Hz`).
pub const DEFAULT_CAUSAL_HZ: f32 = 20.0;
/// Strict `40 KB/s` bandwidth ceiling (`40,000 B/s`).
pub const DEFAULT_MAX_BYTES_PER_SEC: usize = 40_000;
/// Default per-tick byte budget at `20 Hz` (`2,000 B/tick`).
pub const DEFAULT_MAX_BYTES_PER_TICK: usize = 2_000;
/// Reference raw Gaussian splat replication rate (`64 MB/s`) for bandwidth savings telemetry.
pub const RAW_SPLAT_BASELINE_BYTES_PER_SEC: usize = 64_000_000;
/// Maximum allowed decompressed bitpacked buffer size (`16 MiB`) to guard against RLE bombs.
const MAX_DECOMPRESSED_BYTES: usize = 16 * 1024 * 1024;
/// Maximum `WorldFieldCompactDiffPacket` entry count accepted from untrusted packets.
const MAX_DIFF_ENTRIES: usize = 262_144;

/// Errors returned during causal delta frame compression, decompression, or replication.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum CausalSyncError {
    InvalidMagic,
    UnsupportedVersion(u8),
    TruncatedFrame,
    CorruptedPayload(&'static str),
    NonFiniteFloat,
    IrisCodec(IrisNetError),
    FieldError(CausalFieldError),
    UnknownClient(u64),
    ClientAlreadyRegistered(u64),
}

impl From<IrisNetError> for CausalSyncError {
    fn from(err: IrisNetError) -> Self {
        Self::IrisCodec(err)
    }
}

impl From<CausalFieldError> for CausalSyncError {
    fn from(err: CausalFieldError) -> Self {
        Self::FieldError(err)
    }
}

impl fmt::Display for CausalSyncError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMagic => write!(f, "invalid causal sync frame magic"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported causal sync version {v}"),
            Self::TruncatedFrame => write!(f, "truncated causal sync frame"),
            Self::CorruptedPayload(msg) => write!(f, "corrupted causal sync payload: {msg}"),
            Self::NonFiniteFloat => write!(f, "rejected non-finite float in causal sync payload"),
            Self::IrisCodec(e) => write!(f, "iris bitpack error: {e}"),
            Self::FieldError(e) => write!(f, "causal field error: {e}"),
            Self::UnknownClient(id) => write!(f, "unknown causal sync client {id}"),
            Self::ClientAlreadyRegistered(id) => {
                write!(f, "causal sync client {id} is already registered")
            }
        }
    }
}

impl std::error::Error for CausalSyncError {}

/// Network-replicated radial shockwave / wake impulse event (`24 B` semantic event, zero splats).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CausalShockwaveEvent {
    pub center: [f32; 3],
    pub base_radius_m: f32,
    pub impulse_strength: f32,
    pub shell_width_m: f32,
    pub wave_speed_mps: f32,
    pub elapsed_time_s: f32,
}

impl CausalShockwaveEvent {
    /// Constructs a new shockwave event centered at `center`.
    #[must_use]
    pub const fn new(
        center: [f32; 3],
        base_radius_m: f32,
        impulse_strength: f32,
        shell_width_m: f32,
        wave_speed_mps: f32,
        elapsed_time_s: f32,
    ) -> Self {
        Self {
            center,
            base_radius_m,
            impulse_strength,
            shell_width_m,
            wave_speed_mps,
            elapsed_time_s,
        }
    }

    /// World-space center as [`Vec3`].
    #[must_use]
    pub const fn center_vec3(&self) -> Vec3 {
        Vec3::new(self.center[0], self.center[1], self.center[2])
    }

    /// Conservative bounding radius in meters for spatial AOI intersection.
    #[must_use]
    pub fn max_reach_m(&self) -> f32 {
        (self.base_radius_m.max(0.0)
            + self.wave_speed_mps.max(0.0) * self.elapsed_time_s.max(0.0)
            + self.shell_width_m.max(0.0))
        .max(0.1)
    }
}

/// Complete per-tick replication payload for one client's AOI.
#[derive(Clone, Debug, PartialEq)]
pub struct CausalReplicationFrame {
    pub tick: u64,
    pub tick_seed: u64,
    pub diff: WorldFieldCompactDiffPacket,
    pub commands: Vec<PhysTalkCommand>,
    pub shockwaves: Vec<CausalShockwaveEvent>,
    pub evicted_chunks: Vec<FieldChunkCoord>,
}

/// Wire output and telemetry produced for one client tick by [`CausalNetReplicator`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplicatedFrameWire {
    pub tick: u64,
    pub base_epoch: u16,
    pub target_epoch: u16,
    pub wire_bytes: Vec<u8>,
    pub raw_compact_bytes: usize,
    pub cell_diff_count: usize,
    pub command_count: usize,
    pub shockwave_count: usize,
    pub evicted_count: usize,
}

/// Cumulative bandwidth and compression metrics for [`CausalNetReplicator`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CausalBandwidthStats {
    pub frames_sent: u64,
    pub raw_compact_bytes_total: u64,
    pub compressed_bytes_total: u64,
    pub cells_replicated_total: u64,
    pub commands_replicated_total: u64,
    pub shockwaves_replicated_total: u64,
    pub evictions_sent_total: u64,
    pub budget_deferred_chunks: u64,
}

impl CausalBandwidthStats {
    /// Average compressed wire bytes per second at `tick_rate_hz`.
    #[must_use]
    pub fn estimated_bytes_per_sec(&self, tick_rate_hz: f32) -> f64 {
        if self.frames_sent == 0 || !tick_rate_hz.is_finite() || tick_rate_hz <= 0.0 {
            return 0.0;
        }
        (self.compressed_bytes_total as f64 / self.frames_sent as f64) * f64::from(tick_rate_hz)
    }

    /// Multiplicative bandwidth savings factor compared to `64 MB/s` raw splat replication.
    #[must_use]
    pub fn savings_vs_raw_splats(&self, tick_rate_hz: f32) -> f64 {
        let bps = self.estimated_bytes_per_sec(tick_rate_hz);
        if bps <= 0.0 {
            return 0.0;
        }
        RAW_SPLAT_BASELINE_BYTES_PER_SEC as f64 / bps
    }

    /// Compression ratio relative to uncompressed [`WorldFieldCompactDiffPacket::encode_bytes`].
    #[must_use]
    pub fn compression_ratio(&self) -> f64 {
        if self.compressed_bytes_total == 0 {
            return 0.0;
        }
        self.raw_compact_bytes_total as f64 / self.compressed_bytes_total as f64
    }
}

/// Configuration for [`CausalNetReplicator`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CausalSyncConfig {
    pub tick_rate_hz: f32,
    pub max_bytes_per_tick: usize,
    pub default_aoi_radius_m: f32,
    pub repgraph_cell_size_m: f32,
    pub world_seed: u64,
    pub max_reorder_buffer: usize,
    pub prioritizer_config: IrisSpatialPrioritizerConfig,
}

impl Default for CausalSyncConfig {
    fn default() -> Self {
        Self {
            tick_rate_hz: DEFAULT_CAUSAL_HZ,
            max_bytes_per_tick: DEFAULT_MAX_BYTES_PER_TICK,
            default_aoi_radius_m: 128.0,
            repgraph_cell_size_m: 32.0,
            world_seed: 0x4650_4353_4155_5345,
            max_reorder_buffer: 32,
            prioritizer_config: IrisSpatialPrioritizerConfig::default(),
        }
    }
}

/// Deterministic `SplitMix64` tick seed derived from `(world_seed, tick)`.
#[inline]
#[must_use]
pub const fn deterministic_tick_seed(world_seed: u64, tick: u64) -> u64 {
    let mut x = world_seed ^ tick.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

// ============================================================================
// 1. Deterministic Prefix/Bitpack + Delta-RLE Compression Codec
// ============================================================================

/// Wire header metadata peeked in `O(1)` without decompressing the cell payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CausalFrameWireHeader {
    pub tick: u64,
    pub base_epoch: u16,
    pub target_epoch: u16,
    pub uses_baseline: bool,
    pub uses_rle: bool,
}

/// Peeks the wire header of a compressed causal frame in `O(1)` without decompressing payloads.
pub fn peek_causal_frame_header(bytes: &[u8]) -> Result<CausalFrameWireHeader, CausalSyncError> {
    if bytes.len() < 12 {
        return Err(CausalSyncError::TruncatedFrame);
    }
    if bytes[0..4] != CAUSAL_SYNC_MAGIC {
        return Err(CausalSyncError::InvalidMagic);
    }
    let version = bytes[4];
    if version != CAUSAL_SYNC_VERSION {
        return Err(CausalSyncError::UnsupportedVersion(version));
    }
    let flags = bytes[5];
    if (flags & !0b11) != 0 {
        return Err(CausalSyncError::CorruptedPayload(
            "unknown frame header flags",
        ));
    }
    let base_epoch = u16::from_le_bytes([bytes[6], bytes[7]]);
    let target_epoch = u16::from_le_bytes([bytes[8], bytes[9]]);
    let mut cursor = 10usize;
    let tick = decode_varint_u64(bytes, &mut cursor)?;
    Ok(CausalFrameWireHeader {
        tick,
        base_epoch,
        target_epoch,
        uses_rle: (flags & 0b01) != 0,
        uses_baseline: (flags & 0b10) != 0,
    })
}

/// Compresses a [`CausalReplicationFrame`] statelessly using spatial delta prefix bitpacking + RLE.
pub fn compress_causal_frame(frame: &CausalReplicationFrame) -> Result<Vec<u8>, CausalSyncError> {
    compress_causal_frame_with_baseline(frame, None)
}

/// Compresses a [`CausalReplicationFrame`] using optional temporal baseline prediction against
/// `baseline_field` (achieving `< 40 KB/s` even across heterogeneous multi-material fields).
pub fn compress_causal_frame_with_baseline(
    frame: &CausalReplicationFrame,
    baseline_field: Option<&WorldField>,
) -> Result<Vec<u8>, CausalSyncError> {
    compress_causal_frame_with_lookup(frame, baseline_field)
}

fn compress_causal_frame_with_lookup<B: CellBaseline>(
    frame: &CausalReplicationFrame,
    baseline_field: Option<&B>,
) -> Result<Vec<u8>, CausalSyncError> {
    if !frame.diff.cell_size_m.is_finite() || frame.diff.cell_size_m <= 0.0 {
        return Err(CausalSyncError::NonFiniteFloat);
    }
    if frame.diff.diffs.len() > MAX_DIFF_ENTRIES {
        return Err(CausalSyncError::CorruptedPayload(
            "diff count exceeds limit",
        ));
    }

    let mut writer = BitPackWriter::new();
    write_u64_bits(&mut writer, frame.tick_seed)?;

    if frame.diff.cell_size_m == 1.0 {
        writer.write_bool(true)?;
    } else {
        writer.write_bool(false)?;
        writer.write_bits(frame.diff.cell_size_m.to_bits(), 32)?;
    }

    // PhysTalkCommand events
    if frame.commands.is_empty() {
        writer.write_bool(false)?;
    } else {
        writer.write_bool(true)?;
        writer.write_compact_u32(frame.commands.len() as u32)?;
        for cmd in &frame.commands {
            write_phystalk_command(&mut writer, cmd)?;
        }
    }

    // CausalShockwaveEvent events
    if frame.shockwaves.is_empty() {
        writer.write_bool(false)?;
    } else {
        writer.write_bool(true)?;
        writer.write_compact_u32(frame.shockwaves.len() as u32)?;
        for sw in &frame.shockwaves {
            write_shockwave_event(&mut writer, sw)?;
        }
    }

    // Evicted chunks
    if frame.evicted_chunks.is_empty() {
        writer.write_bool(false)?;
    } else {
        writer.write_bool(true)?;
        writer.write_compact_u32(frame.evicted_chunks.len() as u32)?;
        let mut prev = FieldChunkCoord::default();
        for &c in &frame.evicted_chunks {
            write_chunk_delta(&mut writer, prev, c)?;
            prev = c;
        }
    }

    // Coordinates + payloads
    let diffs = &frame.diff.diffs;
    if diffs.is_empty() {
        writer.write_bool(false)?;
    } else {
        writer.write_bool(true)?;
        if is_chunk_sorted(diffs) {
            writer.write_bool(true)?; // chunk-grouped coordinate mode
            write_chunk_grouped_coords(&mut writer, diffs)?;
        } else {
            writer.write_bool(false)?; // sequential zigzag fallback mode
            writer.write_compact_u32(diffs.len() as u32)?;
            let mut prev = FieldCellCoord::default();
            for d in diffs {
                write_zigzag_i32(&mut writer, d.coord.x.wrapping_sub(prev.x))?;
                write_zigzag_i32(&mut writer, d.coord.y.wrapping_sub(prev.y))?;
                write_zigzag_i32(&mut writer, d.coord.z.wrapping_sub(prev.z))?;
                prev = d.coord;
            }
        }
        write_cell_word_payloads(&mut writer, diffs, frame.diff.target_epoch, baseline_field)?;
    }

    let bit_len = writer.bit_pos();
    let bitpacked = writer.into_bytes();
    let rle = encode_packbits_rle(&bitpacked);
    let use_rle = rle.len() < bitpacked.len();
    let uses_baseline = baseline_field.is_some();
    let flags = u8::from(use_rle) | (u8::from(uses_baseline) << 1);
    let payload = if use_rle { &rle } else { &bitpacked };

    let mut out = Vec::with_capacity(16 + payload.len());
    out.extend_from_slice(&CAUSAL_SYNC_MAGIC);
    out.push(CAUSAL_SYNC_VERSION);
    out.push(flags);
    out.extend_from_slice(&frame.diff.base_epoch.to_le_bytes());
    out.extend_from_slice(&frame.diff.target_epoch.to_le_bytes());
    encode_varint_u64(frame.tick, &mut out);
    encode_varint_usize(bit_len, &mut out);
    out.extend_from_slice(payload);
    Ok(out)
}

/// Decompresses a stateless wire packet produced by [`compress_causal_frame`], rejecting
/// corrupted or truncated payloads cleanly with zero panics.
pub fn decompress_causal_frame(bytes: &[u8]) -> Result<CausalReplicationFrame, CausalSyncError> {
    decompress_causal_frame_with_baseline(bytes, None)
}

/// Decompresses a wire packet produced by [`compress_causal_frame_with_baseline`].
pub fn decompress_causal_frame_with_baseline(
    bytes: &[u8],
    baseline_field: Option<&WorldField>,
) -> Result<CausalReplicationFrame, CausalSyncError> {
    if bytes.len() < 12 {
        return Err(CausalSyncError::TruncatedFrame);
    }
    if bytes[0..4] != CAUSAL_SYNC_MAGIC {
        return Err(CausalSyncError::InvalidMagic);
    }
    let version = bytes[4];
    if version != CAUSAL_SYNC_VERSION {
        return Err(CausalSyncError::UnsupportedVersion(version));
    }
    let flags = bytes[5];
    if (flags & !0b11) != 0 {
        return Err(CausalSyncError::CorruptedPayload(
            "unknown compression flags",
        ));
    }
    let use_rle = (flags & 0b01) != 0;
    let uses_baseline = (flags & 0b10) != 0;
    if uses_baseline && baseline_field.is_none() {
        return Err(CausalSyncError::CorruptedPayload(
            "baseline-encoded causal frame requires baseline WorldField",
        ));
    }

    let base_epoch = u16::from_le_bytes([bytes[6], bytes[7]]);
    let target_epoch = u16::from_le_bytes([bytes[8], bytes[9]]);

    let mut cursor = 10usize;
    let tick = decode_varint_u64(bytes, &mut cursor)?;
    let bit_len = decode_varint_usize(bytes, &mut cursor)?;
    let expected_raw_len = bit_len.div_ceil(8);
    if expected_raw_len > MAX_DECOMPRESSED_BYTES {
        return Err(CausalSyncError::CorruptedPayload(
            "bit length exceeds maximum",
        ));
    }

    let raw_storage: Vec<u8>;
    let bit_bytes: &[u8] = if use_rle {
        raw_storage = decode_packbits_rle(&bytes[cursor..], expected_raw_len)?;
        &raw_storage
    } else {
        &bytes[cursor..]
    };

    if bit_bytes.len() != expected_raw_len {
        return Err(CausalSyncError::TruncatedFrame);
    }

    let mut reader = BitPackReader::with_bit_len(bit_bytes, bit_len)?;
    let tick_seed = read_u64_bits(&mut reader)?;
    let cell_size_m = if reader.read_bool()? {
        1.0
    } else {
        let bits = reader.read_bits(32)?;
        let val = f32::from_bits(bits);
        if !val.is_finite() || val <= 0.0 {
            return Err(CausalSyncError::NonFiniteFloat);
        }
        val
    };

    let mut commands = Vec::new();
    if reader.read_bool()? {
        let cmd_count = reader.read_compact_u32()? as usize;
        if cmd_count > 16_384 {
            return Err(CausalSyncError::CorruptedPayload(
                "command count exceeds limit",
            ));
        }
        commands.reserve(cmd_count.min(reader.bits_remaining() / 8));
        for _ in 0..cmd_count {
            commands.push(read_phystalk_command(&mut reader)?);
        }
    }

    let mut shockwaves = Vec::new();
    if reader.read_bool()? {
        let sw_count = reader.read_compact_u32()? as usize;
        if sw_count > 16_384 {
            return Err(CausalSyncError::CorruptedPayload(
                "shockwave count exceeds limit",
            ));
        }
        shockwaves.reserve(sw_count.min(reader.bits_remaining() / 8));
        for _ in 0..sw_count {
            shockwaves.push(read_shockwave_event(&mut reader)?);
        }
    }

    let mut evicted_chunks = Vec::new();
    if reader.read_bool()? {
        let ev_count = reader.read_compact_u32()? as usize;
        if ev_count > MAX_DIFF_ENTRIES {
            return Err(CausalSyncError::CorruptedPayload(
                "evicted count exceeds limit",
            ));
        }
        evicted_chunks.reserve(ev_count.min(4096));
        let mut prev = FieldChunkCoord::default();
        for _ in 0..ev_count {
            prev = read_chunk_delta(&mut reader, prev)?;
            evicted_chunks.push(prev);
        }
    }

    let diffs = if reader.read_bool()? {
        let coords = if reader.read_bool()? {
            read_chunk_grouped_coords(&mut reader)?
        } else {
            let count = reader.read_compact_u32()? as usize;
            if count > MAX_DIFF_ENTRIES {
                return Err(CausalSyncError::CorruptedPayload(
                    "diff count exceeds limit",
                ));
            }
            let mut list = Vec::with_capacity(count.min(4096));
            let mut prev = FieldCellCoord::default();
            for _ in 0..count {
                let dx = read_zigzag_i32(&mut reader)?;
                let dy = read_zigzag_i32(&mut reader)?;
                let dz = read_zigzag_i32(&mut reader)?;
                prev = FieldCellCoord {
                    x: prev.x.wrapping_add(dx),
                    y: prev.y.wrapping_add(dy),
                    z: prev.z.wrapping_add(dz),
                };
                list.push(prev);
            }
            list
        };
        read_cell_word_payloads(
            &mut reader,
            coords,
            target_epoch,
            if uses_baseline { baseline_field } else { None },
        )?
    } else {
        Vec::new()
    };

    if reader.bits_remaining() != 0 {
        return Err(CausalSyncError::CorruptedPayload(
            "unexpected trailing bits",
        ));
    }

    Ok(CausalReplicationFrame {
        tick,
        tick_seed,
        diff: WorldFieldCompactDiffPacket {
            base_epoch,
            target_epoch,
            cell_size_m,
            diffs,
        },
        commands,
        shockwaves,
        evicted_chunks,
    })
}

fn is_chunk_sorted(diffs: &[CompactCellWordDiff]) -> bool {
    let mut prev_key: Option<(FieldChunkCoord, usize)> = None;
    for d in diffs {
        let (chunk, [lx, ly, lz]) = d.coord.to_chunk_and_local();
        let idx = FieldChunk3D::local_index(lx, ly, lz);
        let key = (chunk, idx);
        if let Some(prev) = prev_key
            && key <= prev
        {
            return false;
        }
        prev_key = Some(key);
    }
    true
}

fn write_chunk_grouped_coords(
    writer: &mut BitPackWriter,
    diffs: &[CompactCellWordDiff],
) -> Result<(), CausalSyncError> {
    let mut groups: Vec<(FieldChunkCoord, Vec<usize>)> = Vec::new();
    for d in diffs {
        let (chunk, [lx, ly, lz]) = d.coord.to_chunk_and_local();
        let idx = FieldChunk3D::local_index(lx, ly, lz);
        match groups.last_mut() {
            Some((last_c, indices)) if *last_c == chunk => indices.push(idx),
            _ => groups.push((chunk, vec![idx])),
        }
    }

    writer.write_compact_u32(groups.len() as u32)?;
    let mut prev_chunk = FieldChunkCoord::default();
    for (chunk, indices) in groups {
        write_chunk_delta(writer, prev_chunk, chunk)?;
        prev_chunk = chunk;

        if indices.len() >= 10 {
            writer.write_bool(true)?; // Y-layer 64-bit occupancy bitmap mode
            let mut layer_masks = [0u64; FIELD_CHUNK_Y];
            for &idx in &indices {
                let [lx, ly, lz] = FieldChunk3D::index_to_local(idx);
                let bit = lz * FIELD_CHUNK_X + lx;
                layer_masks[ly] |= 1u64 << bit;
            }
            let mut y_active = 0u32;
            for (ly, &m) in layer_masks.iter().enumerate() {
                if m != 0 {
                    y_active |= 1u32 << ly;
                }
            }
            writer.write_bits(y_active, 4)?;
            for &m in &layer_masks {
                if m != 0 {
                    write_u64_bits(writer, m)?;
                }
            }
        } else {
            writer.write_bool(false)?; // sparse delta-index mode (1..=9 cells)
            writer.write_bits((indices.len() - 1) as u32, 4)?;
            let mut prev_idx = 0usize;
            for (i, &idx) in indices.iter().enumerate() {
                if i == 0 {
                    writer.write_bits(idx as u32, 8)?;
                } else {
                    let delta = idx - prev_idx;
                    if delta == 1 {
                        writer.write_bool(true)?;
                    } else {
                        writer.write_bool(false)?;
                        if delta <= 15 {
                            writer.write_bool(true)?;
                            writer.write_bits(delta as u32, 4)?;
                        } else {
                            writer.write_bool(false)?;
                            writer.write_bits(idx as u32, 8)?;
                        }
                    }
                }
                prev_idx = idx;
            }
        }
    }
    Ok(())
}

fn read_chunk_grouped_coords(
    reader: &mut BitPackReader<'_>,
) -> Result<Vec<FieldCellCoord>, CausalSyncError> {
    let chunk_count = reader.read_compact_u32()? as usize;
    if chunk_count > MAX_DIFF_ENTRIES {
        return Err(CausalSyncError::CorruptedPayload(
            "chunk count exceeds limit",
        ));
    }
    let mut coords = Vec::with_capacity((chunk_count * 16).min(4096));
    let mut prev_chunk = FieldChunkCoord::default();

    for _ in 0..chunk_count {
        let chunk = read_chunk_delta(reader, prev_chunk)?;
        prev_chunk = chunk;

        let base_x = chunk.x.saturating_mul(FIELD_CHUNK_X as i32);
        let base_y = chunk.y.saturating_mul(FIELD_CHUNK_Y as i32);
        let base_z = chunk.z.saturating_mul(FIELD_CHUNK_Z as i32);

        if reader.read_bool()? {
            let y_active = reader.read_bits(4)?;
            for ly in 0..FIELD_CHUNK_Y {
                if (y_active & (1u32 << ly)) == 0 {
                    continue;
                }
                let mut mask = read_u64_bits(reader)?;
                while mask != 0 {
                    let bit = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let lx = bit % FIELD_CHUNK_X;
                    let lz = bit / FIELD_CHUNK_X;
                    coords.push(FieldCellCoord {
                        x: base_x + lx as i32,
                        y: base_y + ly as i32,
                        z: base_z + lz as i32,
                    });
                    if coords.len() > MAX_DIFF_ENTRIES {
                        return Err(CausalSyncError::CorruptedPayload(
                            "coord count exceeds limit",
                        ));
                    }
                }
            }
        } else {
            let count = reader.read_bits(4)? as usize + 1;
            let mut prev_idx = 0usize;
            for i in 0..count {
                let idx = if i == 0 {
                    reader.read_bits(8)? as usize
                } else if reader.read_bool()? {
                    prev_idx + 1
                } else if reader.read_bool()? {
                    prev_idx + reader.read_bits(4)? as usize
                } else {
                    reader.read_bits(8)? as usize
                };
                if idx >= 256 || (i > 0 && idx <= prev_idx) {
                    return Err(CausalSyncError::CorruptedPayload(
                        "invalid chunk local index",
                    ));
                }
                prev_idx = idx;
                let [lx, ly, lz] = FieldChunk3D::index_to_local(idx);
                coords.push(FieldCellCoord {
                    x: base_x + lx as i32,
                    y: base_y + ly as i32,
                    z: base_z + lz as i32,
                });
                if coords.len() > MAX_DIFF_ENTRIES {
                    return Err(CausalSyncError::CorruptedPayload(
                        "coord count exceeds limit",
                    ));
                }
            }
        }
    }
    Ok(coords)
}

fn write_cell_word_payloads<B: CellBaseline>(
    writer: &mut BitPackWriter,
    diffs: &[CompactCellWordDiff],
    target_epoch: u16,
    baseline_field: Option<&B>,
) -> Result<(), CausalSyncError> {
    let mut prev_word_mask = 0u8;
    let mut prev_w7_lo16 = 0u16;
    let mut prev_lanes = [0u16; 14];
    let mut prev_deltas = [0i16; 14];
    let mut prev_low_words = [0u32; 7];
    let mut has_prev_cell = false;

    for d in diffs {
        let expected_words = d.word_mask.count_ones() as usize;
        if d.words.len() != expected_words {
            return Err(CausalSyncError::CorruptedPayload(
                "word_mask popcount mismatches words length",
            ));
        }

        if has_prev_cell && d.word_mask == prev_word_mask {
            writer.write_bool(true)?;
        } else {
            writer.write_bool(false)?;
            writer.write_bits(u32::from(d.word_mask), 8)?;
        }

        let base_words = baseline_field
            .and_then(|f| f.get_cell(d.coord))
            .map(cell_to_words);

        let low_mask = d.word_mask & 0x7F;
        let low_count = low_mask.count_ones() as usize;
        let mut cursor = 0usize;

        if low_mask != 0 {
            let mut exact_repeat = has_prev_cell && d.word_mask == prev_word_mask;
            if exact_repeat {
                let mut check_idx = 0usize;
                for (w, &prev_w) in prev_low_words.iter().enumerate() {
                    if (low_mask & (1u8 << w)) != 0 {
                        if d.words[check_idx] != prev_w {
                            exact_repeat = false;
                            break;
                        }
                        check_idx += 1;
                    }
                }
            }

            if exact_repeat {
                writer.write_bool(true)?;
                cursor = low_count;
            } else {
                writer.write_bool(false)?;
                for (w, prev_w_slot) in prev_low_words.iter_mut().enumerate() {
                    if (low_mask & (1u8 << w)) != 0 {
                        let word = d.words[cursor];
                        cursor += 1;
                        *prev_w_slot = word;

                        let lo = (word & 0xFFFF) as u16;
                        let hi = (word >> 16) as u16;
                        let ref_lo = base_words
                            .map(|bw| (bw[w] & 0xFFFF) as u16)
                            .unwrap_or(prev_lanes[w * 2]);
                        let ref_hi = base_words
                            .map(|bw| (bw[w] >> 16) as u16)
                            .unwrap_or(prev_lanes[w * 2 + 1]);

                        let lo_idx = w * 2;
                        if lo == ref_lo {
                            writer.write_bool(false)?;
                        } else {
                            writer.write_bool(true)?;
                            let d1 = (lo as i16).wrapping_sub(ref_lo as i16);
                            if d1 == prev_deltas[lo_idx] {
                                writer.write_bool(true)?;
                            } else {
                                writer.write_bool(false)?;
                                write_signed_delta(writer, d1.wrapping_sub(prev_deltas[lo_idx]))?;
                                prev_deltas[lo_idx] = d1;
                            }
                        }
                        prev_lanes[lo_idx] = lo;

                        let hi_idx = w * 2 + 1;
                        if hi == ref_hi {
                            writer.write_bool(false)?;
                        } else {
                            writer.write_bool(true)?;
                            let d1 = (hi as i16).wrapping_sub(ref_hi as i16);
                            if d1 == prev_deltas[hi_idx] {
                                writer.write_bool(true)?;
                            } else {
                                writer.write_bool(false)?;
                                write_signed_delta(writer, d1.wrapping_sub(prev_deltas[hi_idx]))?;
                                prev_deltas[hi_idx] = d1;
                            }
                        }
                        prev_lanes[hi_idx] = hi;
                    }
                }
            }
        }

        if (d.word_mask & 0x80) != 0 {
            let w7 = d.words[cursor];
            let lo16 = (w7 & 0xFFFF) as u16;
            let hi16 = (w7 >> 16) as u16;
            if hi16 == target_epoch {
                writer.write_bool(true)?;
                if has_prev_cell && lo16 == prev_w7_lo16 {
                    writer.write_bool(true)?;
                } else {
                    writer.write_bool(false)?;
                    writer.write_bits(u32::from(lo16), 16)?;
                    prev_w7_lo16 = lo16;
                }
            } else {
                writer.write_bool(false)?;
                writer.write_bits(u32::from(lo16), 16)?;
                writer.write_bits(u32::from(hi16), 16)?;
                prev_w7_lo16 = lo16;
            }
        }

        prev_word_mask = d.word_mask;
        has_prev_cell = true;
    }

    Ok(())
}

fn read_cell_word_payloads(
    reader: &mut BitPackReader<'_>,
    coords: Vec<FieldCellCoord>,
    target_epoch: u16,
    baseline_field: Option<&WorldField>,
) -> Result<Vec<CompactCellWordDiff>, CausalSyncError> {
    let mut diffs = Vec::with_capacity(coords.len());
    let mut prev_word_mask = 0u8;
    let mut prev_w7_lo16 = 0u16;
    let mut prev_lanes = [0u16; 14];
    let mut prev_deltas = [0i16; 14];
    let mut prev_low_words = [0u32; 7];
    let mut has_prev_cell = false;

    for coord in coords {
        let word_mask = if reader.read_bool()? {
            if !has_prev_cell {
                return Err(CausalSyncError::CorruptedPayload(
                    "first cell cannot reuse previous word_mask",
                ));
            }
            prev_word_mask
        } else {
            reader.read_bits(8)? as u8
        };

        let base_words = baseline_field
            .and_then(|f| f.get_cell(coord))
            .map(cell_to_words);

        let mut words = Vec::with_capacity(word_mask.count_ones() as usize);
        let low_mask = word_mask & 0x7F;
        if low_mask != 0 {
            if reader.read_bool()? {
                if !has_prev_cell || word_mask != prev_word_mask {
                    return Err(CausalSyncError::CorruptedPayload(
                        "invalid exact-repeat cell state",
                    ));
                }
                for (w, &prev_w) in prev_low_words.iter().enumerate() {
                    if (low_mask & (1u8 << w)) != 0 {
                        words.push(prev_w);
                    }
                }
            } else {
                for (w, prev_w_slot) in prev_low_words.iter_mut().enumerate() {
                    if (low_mask & (1u8 << w)) != 0 {
                        let lo_idx = w * 2;
                        let ref_lo = base_words
                            .map(|bw| (bw[w] & 0xFFFF) as u16)
                            .unwrap_or(prev_lanes[lo_idx]);
                        let lo = if reader.read_bool()? {
                            let d1 = if reader.read_bool()? {
                                prev_deltas[lo_idx]
                            } else {
                                let d2 = read_signed_delta(reader)?;
                                let combined = prev_deltas[lo_idx].wrapping_add(d2);
                                prev_deltas[lo_idx] = combined;
                                combined
                            };
                            ref_lo.wrapping_add(d1 as u16)
                        } else {
                            ref_lo
                        };
                        prev_lanes[lo_idx] = lo;

                        let hi_idx = w * 2 + 1;
                        let ref_hi = base_words
                            .map(|bw| (bw[w] >> 16) as u16)
                            .unwrap_or(prev_lanes[hi_idx]);
                        let hi = if reader.read_bool()? {
                            let d1 = if reader.read_bool()? {
                                prev_deltas[hi_idx]
                            } else {
                                let d2 = read_signed_delta(reader)?;
                                let combined = prev_deltas[hi_idx].wrapping_add(d2);
                                prev_deltas[hi_idx] = combined;
                                combined
                            };
                            ref_hi.wrapping_add(d1 as u16)
                        } else {
                            ref_hi
                        };
                        prev_lanes[hi_idx] = hi;

                        let word = u32::from(lo) | (u32::from(hi) << 16);
                        *prev_w_slot = word;
                        words.push(word);
                    }
                }
            }
        }

        if (word_mask & 0x80) != 0 {
            let (lo16, hi16) = if reader.read_bool()? {
                let lo = if reader.read_bool()? {
                    if !has_prev_cell {
                        return Err(CausalSyncError::CorruptedPayload(
                            "first cell cannot reuse previous flags",
                        ));
                    }
                    prev_w7_lo16
                } else {
                    let v = reader.read_bits(16)? as u16;
                    prev_w7_lo16 = v;
                    v
                };
                (lo, target_epoch)
            } else {
                let lo = reader.read_bits(16)? as u16;
                let hi = reader.read_bits(16)? as u16;
                prev_w7_lo16 = lo;
                (lo, hi)
            };
            words.push(u32::from(lo16) | (u32::from(hi16) << 16));
        }

        prev_word_mask = word_mask;
        has_prev_cell = true;
        diffs.push(CompactCellWordDiff {
            coord,
            word_mask,
            words,
        });
    }

    Ok(diffs)
}

#[inline]
fn write_signed_delta(writer: &mut BitPackWriter, delta: i16) -> Result<(), CausalSyncError> {
    if (-8..=7).contains(&delta) {
        writer.write_bits(0, 2)?;
        writer.write_signed_bits(i32::from(delta), 4)?;
    } else if (-32..=31).contains(&delta) {
        writer.write_bits(1, 2)?;
        writer.write_signed_bits(i32::from(delta), 6)?;
    } else if (-512..=511).contains(&delta) {
        writer.write_bits(2, 2)?;
        writer.write_signed_bits(i32::from(delta), 10)?;
    } else {
        writer.write_bits(3, 2)?;
        writer.write_bits(u32::from(delta as u16), 16)?;
    }
    Ok(())
}

#[inline]
fn read_signed_delta(reader: &mut BitPackReader<'_>) -> Result<i16, CausalSyncError> {
    let tag = reader.read_bits(2)?;
    match tag {
        0 => Ok(reader.read_signed_bits(4)? as i16),
        1 => Ok(reader.read_signed_bits(6)? as i16),
        2 => Ok(reader.read_signed_bits(10)? as i16),
        _ => Ok(reader.read_bits(16)? as u16 as i16),
    }
}

fn write_chunk_delta(
    writer: &mut BitPackWriter,
    prev: FieldChunkCoord,
    cur: FieldChunkCoord,
) -> Result<(), CausalSyncError> {
    write_zigzag_i32(writer, cur.x.wrapping_sub(prev.x))?;
    write_zigzag_i32(writer, cur.y.wrapping_sub(prev.y))?;
    write_zigzag_i32(writer, cur.z.wrapping_sub(prev.z))?;
    Ok(())
}

fn read_chunk_delta(
    reader: &mut BitPackReader<'_>,
    prev: FieldChunkCoord,
) -> Result<FieldChunkCoord, CausalSyncError> {
    let dx = read_zigzag_i32(reader)?;
    let dy = read_zigzag_i32(reader)?;
    let dz = read_zigzag_i32(reader)?;
    Ok(FieldChunkCoord {
        x: prev.x.wrapping_add(dx),
        y: prev.y.wrapping_add(dy),
        z: prev.z.wrapping_add(dz),
    })
}

fn write_zigzag_i32(writer: &mut BitPackWriter, v: i32) -> Result<(), CausalSyncError> {
    let zz = ((v << 1) ^ (v >> 31)) as u32;
    writer.write_compact_u32(zz)?;
    Ok(())
}

fn read_zigzag_i32(reader: &mut BitPackReader<'_>) -> Result<i32, CausalSyncError> {
    let zz = reader.read_compact_u32()?;
    Ok(((zz >> 1) as i32) ^ (-((zz & 1) as i32)))
}

fn write_u64_bits(writer: &mut BitPackWriter, v: u64) -> Result<(), CausalSyncError> {
    writer.write_bits(v as u32, 32)?;
    writer.write_bits((v >> 32) as u32, 32)?;
    Ok(())
}

fn read_u64_bits(reader: &mut BitPackReader<'_>) -> Result<u64, CausalSyncError> {
    let lo = u64::from(reader.read_bits(32)?);
    let hi = u64::from(reader.read_bits(32)?);
    Ok(lo | (hi << 32))
}

fn write_vec3_exact(writer: &mut BitPackWriter, v: Vec3) -> Result<(), CausalSyncError> {
    if !v.x.is_finite() || !v.y.is_finite() || !v.z.is_finite() {
        return Err(CausalSyncError::NonFiniteFloat);
    }
    writer.write_bits(v.x.to_bits(), 32)?;
    writer.write_bits(v.y.to_bits(), 32)?;
    writer.write_bits(v.z.to_bits(), 32)?;
    Ok(())
}

fn read_vec3_exact(reader: &mut BitPackReader<'_>) -> Result<Vec3, CausalSyncError> {
    let x = f32::from_bits(reader.read_bits(32)?);
    let y = f32::from_bits(reader.read_bits(32)?);
    let z = f32::from_bits(reader.read_bits(32)?);
    if !x.is_finite() || !y.is_finite() || !z.is_finite() {
        return Err(CausalSyncError::NonFiniteFloat);
    }
    Ok(Vec3::new(x, y, z))
}

fn write_f32_exact(writer: &mut BitPackWriter, val: f32) -> Result<(), CausalSyncError> {
    if !val.is_finite() {
        return Err(CausalSyncError::NonFiniteFloat);
    }
    writer.write_bits(val.to_bits(), 32)?;
    Ok(())
}

fn read_f32_exact(reader: &mut BitPackReader<'_>) -> Result<f32, CausalSyncError> {
    let val = f32::from_bits(reader.read_bits(32)?);
    if !val.is_finite() {
        return Err(CausalSyncError::NonFiniteFloat);
    }
    Ok(val)
}

fn write_phystalk_command(
    writer: &mut BitPackWriter,
    cmd: &PhysTalkCommand,
) -> Result<(), CausalSyncError> {
    match *cmd {
        PhysTalkCommand::InjectHeat {
            center,
            radius_m,
            delta_temp_c,
            max_temp_c,
        } => {
            writer.write_bits(0, 3)?;
            write_vec3_exact(writer, center)?;
            write_f32_exact(writer, radius_m)?;
            write_f32_exact(writer, delta_temp_c)?;
            write_f32_exact(writer, max_temp_c)?;
        }
        PhysTalkCommand::InjectMoisture {
            center,
            radius_m,
            delta_moisture,
            delta_water_depth_m,
        } => {
            writer.write_bits(1, 3)?;
            write_vec3_exact(writer, center)?;
            write_f32_exact(writer, radius_m)?;
            write_f32_exact(writer, delta_moisture)?;
            write_f32_exact(writer, delta_water_depth_m)?;
        }
        PhysTalkCommand::ApplyImpulse {
            center,
            radius_m,
            impulse_dir,
            magnitude,
            rut_depth_m,
        } => {
            writer.write_bits(2, 3)?;
            write_vec3_exact(writer, center)?;
            write_f32_exact(writer, radius_m)?;
            write_vec3_exact(writer, impulse_dir)?;
            write_f32_exact(writer, magnitude)?;
            write_f32_exact(writer, rut_depth_m)?;
        }
        PhysTalkCommand::PaintResponseCard {
            center,
            radius_m,
            card_id,
            semantic_dict_id,
        } => {
            writer.write_bits(3, 3)?;
            write_vec3_exact(writer, center)?;
            write_f32_exact(writer, radius_m)?;
            writer.write_bits(u32::from(card_id), 16)?;
            writer.write_bits(u32::from(semantic_dict_id), 16)?;
        }
        PhysTalkCommand::IgniteStimulus {
            center,
            radius_m,
            temperature_c,
            fuel_boost,
        } => {
            writer.write_bits(4, 3)?;
            write_vec3_exact(writer, center)?;
            write_f32_exact(writer, radius_m)?;
            write_f32_exact(writer, temperature_c)?;
            write_f32_exact(writer, fuel_boost)?;
        }
        PhysTalkCommand::CarveTrench {
            start,
            end,
            half_width_m,
            depth_m,
            looseness_boost,
        } => {
            writer.write_bits(5, 3)?;
            write_vec3_exact(writer, start)?;
            write_vec3_exact(writer, end)?;
            write_f32_exact(writer, half_width_m)?;
            write_f32_exact(writer, depth_m)?;
            write_f32_exact(writer, looseness_boost)?;
        }
    }
    Ok(())
}

fn read_phystalk_command(
    reader: &mut BitPackReader<'_>,
) -> Result<PhysTalkCommand, CausalSyncError> {
    let tag = reader.read_bits(3)?;
    match tag {
        0 => Ok(PhysTalkCommand::InjectHeat {
            center: read_vec3_exact(reader)?,
            radius_m: read_f32_exact(reader)?,
            delta_temp_c: read_f32_exact(reader)?,
            max_temp_c: read_f32_exact(reader)?,
        }),
        1 => Ok(PhysTalkCommand::InjectMoisture {
            center: read_vec3_exact(reader)?,
            radius_m: read_f32_exact(reader)?,
            delta_moisture: read_f32_exact(reader)?,
            delta_water_depth_m: read_f32_exact(reader)?,
        }),
        2 => Ok(PhysTalkCommand::ApplyImpulse {
            center: read_vec3_exact(reader)?,
            radius_m: read_f32_exact(reader)?,
            impulse_dir: read_vec3_exact(reader)?,
            magnitude: read_f32_exact(reader)?,
            rut_depth_m: read_f32_exact(reader)?,
        }),
        3 => Ok(PhysTalkCommand::PaintResponseCard {
            center: read_vec3_exact(reader)?,
            radius_m: read_f32_exact(reader)?,
            card_id: reader.read_bits(16)? as u16,
            semantic_dict_id: reader.read_bits(16)? as u16,
        }),
        4 => Ok(PhysTalkCommand::IgniteStimulus {
            center: read_vec3_exact(reader)?,
            radius_m: read_f32_exact(reader)?,
            temperature_c: read_f32_exact(reader)?,
            fuel_boost: read_f32_exact(reader)?,
        }),
        5 => Ok(PhysTalkCommand::CarveTrench {
            start: read_vec3_exact(reader)?,
            end: read_vec3_exact(reader)?,
            half_width_m: read_f32_exact(reader)?,
            depth_m: read_f32_exact(reader)?,
            looseness_boost: read_f32_exact(reader)?,
        }),
        _ => Err(CausalSyncError::CorruptedPayload(
            "invalid PhysTalkCommand tag",
        )),
    }
}

fn write_shockwave_event(
    writer: &mut BitPackWriter,
    sw: &CausalShockwaveEvent,
) -> Result<(), CausalSyncError> {
    for &c in &sw.center {
        write_f32_exact(writer, c)?;
    }
    write_f32_exact(writer, sw.base_radius_m)?;
    write_f32_exact(writer, sw.impulse_strength)?;
    write_f32_exact(writer, sw.shell_width_m)?;
    write_f32_exact(writer, sw.wave_speed_mps)?;
    write_f32_exact(writer, sw.elapsed_time_s)?;
    Ok(())
}

fn read_shockwave_event(
    reader: &mut BitPackReader<'_>,
) -> Result<CausalShockwaveEvent, CausalSyncError> {
    Ok(CausalShockwaveEvent {
        center: [
            read_f32_exact(reader)?,
            read_f32_exact(reader)?,
            read_f32_exact(reader)?,
        ],
        base_radius_m: read_f32_exact(reader)?,
        impulse_strength: read_f32_exact(reader)?,
        shell_width_m: read_f32_exact(reader)?,
        wave_speed_mps: read_f32_exact(reader)?,
        elapsed_time_s: read_f32_exact(reader)?,
    })
}

fn encode_varint_u64(mut v: u64, out: &mut Vec<u8>) {
    while v >= 0x80 {
        out.push(((v & 0x7F) as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn decode_varint_u64(bytes: &[u8], cursor: &mut usize) -> Result<u64, CausalSyncError> {
    let mut result = 0u64;
    let mut shift = 0u32;
    loop {
        if *cursor >= bytes.len() || shift >= 64 {
            return Err(CausalSyncError::TruncatedFrame);
        }
        let b = bytes[*cursor];
        *cursor += 1;
        result |= u64::from(b & 0x7F) << shift;
        if (b & 0x80) == 0 {
            return Ok(result);
        }
        shift += 7;
    }
}

fn encode_varint_usize(mut v: usize, out: &mut Vec<u8>) {
    while v >= 0x80 {
        out.push(((v & 0x7F) as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn decode_varint_usize(bytes: &[u8], cursor: &mut usize) -> Result<usize, CausalSyncError> {
    let mut result = 0usize;
    let mut shift = 0u32;
    loop {
        if *cursor >= bytes.len() || shift >= 63 {
            return Err(CausalSyncError::TruncatedFrame);
        }
        let b = bytes[*cursor];
        *cursor += 1;
        result |= usize::from(b & 0x7F) << shift;
        if (b & 0x80) == 0 {
            return Ok(result);
        }
        shift += 7;
    }
}

/// Deterministic PackBits byte-RLE encoder.
fn encode_packbits_rle(input: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(input.len());
    let mut i = 0usize;
    while i < input.len() {
        if i + 2 < input.len() && input[i] == input[i + 1] && input[i] == input[i + 2] {
            let b = input[i];
            let mut run = 3usize;
            while i + run < input.len() && run < 130 && input[i + run] == b {
                run += 1;
            }
            out.push(0x80 | ((run - 3) as u8));
            out.push(b);
            i += run;
        } else {
            let mut lit_len = 1usize;
            while i + lit_len < input.len() && lit_len < 128 {
                if i + lit_len + 2 < input.len()
                    && input[i + lit_len] == input[i + lit_len + 1]
                    && input[i + lit_len] == input[i + lit_len + 2]
                {
                    break;
                }
                lit_len += 1;
            }
            out.push((lit_len - 1) as u8);
            out.extend_from_slice(&input[i..i + lit_len]);
            i += lit_len;
        }
    }
    out
}

/// Zero-panic PackBits byte-RLE decoder bounded by `expected_len`.
fn decode_packbits_rle(src: &[u8], expected_len: usize) -> Result<Vec<u8>, CausalSyncError> {
    let cap = expected_len.min(src.len().saturating_mul(65)).min(65_536);
    let mut out = Vec::with_capacity(cap);
    let mut pos = 0usize;
    while pos < src.len() {
        let ctrl = src[pos];
        pos += 1;
        if (ctrl & 0x80) != 0 {
            let run = usize::from(ctrl & 0x7F) + 3;
            if pos >= src.len() {
                return Err(CausalSyncError::TruncatedFrame);
            }
            let b = src[pos];
            pos += 1;
            if out.len().saturating_add(run) > expected_len {
                return Err(CausalSyncError::CorruptedPayload(
                    "RLE output exceeds bit length",
                ));
            }
            out.resize(out.len() + run, b);
        } else {
            let lit = usize::from(ctrl) + 1;
            if pos.saturating_add(lit) > src.len() {
                return Err(CausalSyncError::TruncatedFrame);
            }
            if out.len().saturating_add(lit) > expected_len {
                return Err(CausalSyncError::CorruptedPayload(
                    "RLE literal exceeds bit length",
                ));
            }
            out.extend_from_slice(&src[pos..pos + lit]);
            pos += lit;
        }
    }
    Ok(out)
}

// ============================================================================
// 2. Spatial AOI & WorldField Helpers
// ============================================================================

#[inline]
fn chunk_world_aabb(coord: FieldChunkCoord, cell_size_m: f32) -> ([f32; 3], [f32; 3]) {
    let sx = FIELD_CHUNK_X as f32 * cell_size_m;
    let sy = FIELD_CHUNK_Y as f32 * cell_size_m;
    let sz = FIELD_CHUNK_Z as f32 * cell_size_m;
    let min = [
        coord.x as f32 * sx,
        coord.y as f32 * sy,
        coord.z as f32 * sz,
    ];
    let max = [min[0] + sx, min[1] + sy, min[2] + sz];
    (min, max)
}

#[inline]
fn chunk_world_center(coord: FieldChunkCoord, cell_size_m: f32) -> [f32; 3] {
    let (min, max) = chunk_world_aabb(coord, cell_size_m);
    [
        0.5 * (min[0] + max[0]),
        0.5 * (min[1] + max[1]),
        0.5 * (min[2] + max[2]),
    ]
}

#[inline]
fn chunk_intersects_sphere(
    coord: FieldChunkCoord,
    cell_size_m: f32,
    center: [f32; 3],
    radius_m: f32,
) -> bool {
    let (min, max) = chunk_world_aabb(coord, cell_size_m);
    let mut dist_sq = 0.0_f32;
    for axis in 0..3 {
        let p = center[axis];
        if p < min[axis] {
            let d = min[axis] - p;
            dist_sq += d * d;
        } else if p > max[axis] {
            let d = p - max[axis];
            dist_sq += d * d;
        }
    }
    dist_sq <= radius_m * radius_m
}

#[inline]
fn sphere_intersects_sphere(a: [f32; 3], ra: f32, b: [f32; 3], rb: f32) -> bool {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    let r = ra.max(0.0) + rb.max(0.0);
    dx * dx + dy * dy + dz * dz <= r * r
}

fn command_intersects_aoi(cmd: &PhysTalkCommand, view_pos: [f32; 3], aoi_radius_m: f32) -> bool {
    match *cmd {
        PhysTalkCommand::InjectHeat {
            center, radius_m, ..
        }
        | PhysTalkCommand::InjectMoisture {
            center, radius_m, ..
        }
        | PhysTalkCommand::ApplyImpulse {
            center, radius_m, ..
        }
        | PhysTalkCommand::PaintResponseCard {
            center, radius_m, ..
        }
        | PhysTalkCommand::IgniteStimulus {
            center, radius_m, ..
        } => sphere_intersects_sphere(
            [center.x, center.y, center.z],
            radius_m,
            view_pos,
            aoi_radius_m,
        ),
        PhysTalkCommand::CarveTrench {
            start,
            end,
            half_width_m,
            ..
        } => {
            let p = Vec3::new(view_pos[0], view_pos[1], view_pos[2]);
            let ab = end - start;
            let len_sq = ab.length_squared();
            let closest = if len_sq > 1e-6 {
                let t = ((p - start).dot(ab) / len_sq).clamp(0.0, 1.0);
                start + ab * t
            } else {
                start
            };
            let reach = half_width_m.max(0.0) + aoi_radius_m.max(0.0);
            closest.distance_squared(p) <= reach * reach
        }
    }
}

#[inline]
fn cell_to_words(c: &WorldFieldCell32) -> [u32; 8] {
    [
        c.temp_moist_liq_comp_fp16[0],
        c.temp_moist_liq_comp_fp16[1],
        c.fuel_char_loose_rut_fp16[0],
        c.fuel_char_loose_rut_fp16[1],
        c.water_depth_flow_fp16[0],
        c.water_depth_flow_fp16[1],
        c.response_semantic_ids,
        c.flags_epoch,
    ]
}

trait CellBaseline {
    fn get_cell(&self, coord: FieldCellCoord) -> Option<&WorldFieldCell32>;
}

impl CellBaseline for WorldField {
    #[inline]
    fn get_cell(&self, coord: FieldCellCoord) -> Option<&WorldFieldCell32> {
        WorldField::get_cell(self, coord)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct InlineCellWordDiff {
    coord: FieldCellCoord,
    word_mask: u8,
    words: [u32; 8],
    word_len: u8,
}

impl InlineCellWordDiff {
    #[inline]
    fn as_slice(&self) -> &[u32] {
        &self.words[..usize::from(self.word_len)]
    }

    #[inline]
    fn to_compact(self) -> CompactCellWordDiff {
        CompactCellWordDiff {
            coord: self.coord,
            word_mask: self.word_mask,
            words: self.as_slice().to_vec(),
        }
    }
}

#[inline]
fn mark_chunk_populated(chunk: &mut FieldChunk3D, idx: usize) {
    chunk.populated_mask[idx >> 6] |= 1_u64 << (idx & 63);
}

#[inline]
fn words_to_cell(w: [u32; 8]) -> WorldFieldCell32 {
    WorldFieldCell32 {
        temp_moist_liq_comp_fp16: [w[0], w[1]],
        fuel_char_loose_rut_fp16: [w[2], w[3]],
        water_depth_flow_fp16: [w[4], w[5]],
        response_semantic_ids: w[6],
        flags_epoch: w[7],
    }
}

/// Copy-on-write [`WorldField`] backing server baselines with `Arc<FieldChunk3D>` sharing.
#[derive(Clone, Debug, PartialEq)]
struct CowWorldField {
    cell_size_m: f32,
    epoch: u16,
    tick_count: u64,
    chunks: Arc<BTreeMap<FieldChunkCoord, Arc<FieldChunk3D>>>,
}

impl CowWorldField {
    fn from_world_field(field: WorldField) -> Self {
        let chunks = field
            .chunks
            .into_iter()
            .map(|(coord, chunk)| (coord, Arc::new(chunk)))
            .collect();
        Self {
            cell_size_m: field.cell_size_m,
            epoch: field.epoch,
            tick_count: field.tick_count,
            chunks: Arc::new(chunks),
        }
    }

    #[inline]
    fn get_cell(&self, coord: FieldCellCoord) -> Option<&WorldFieldCell32> {
        let (chunk_coord, [lx, ly, lz]) = coord.to_chunk_and_local();
        let chunk = self.chunks.get(&chunk_coord)?;
        let idx = FieldChunk3D::local_index(lx, ly, lz);
        chunk.is_populated(idx).then(|| &chunk.cells[idx])
    }
}

impl CellBaseline for CowWorldField {
    #[inline]
    fn get_cell(&self, coord: FieldCellCoord) -> Option<&WorldFieldCell32> {
        CowWorldField::get_cell(self, coord)
    }
}

fn extract_chunk_diffs(
    server_chunk: &FieldChunk3D,
    baseline_chunk: Option<&FieldChunk3D>,
    chunk_coord: FieldChunkCoord,
) -> Vec<InlineCellWordDiff> {
    let mut out = Vec::new();
    let base_x = chunk_coord.x * FIELD_CHUNK_X as i32;
    let base_y = chunk_coord.y * FIELD_CHUNK_Y as i32;
    let base_z = chunk_coord.z * FIELD_CHUNK_Z as i32;

    for (word_idx, &pop_mask) in server_chunk.populated_mask.iter().enumerate() {
        let mut mask = pop_mask;
        let base_idx = word_idx << 6;
        while mask != 0 {
            let bit = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let idx = base_idx + bit;
            let cur_words = cell_to_words(&server_chunk.cells[idx]);
            let prev_cell = baseline_chunk
                .filter(|c| c.is_populated(idx))
                .map(|c| &c.cells[idx]);

            let (word_mask, words, word_len) = match prev_cell {
                None => (0xFFu8, cur_words, 8u8),
                Some(prev) => {
                    let prev_words = cell_to_words(prev);
                    let mut wm = 0u8;
                    let mut buf = [0u32; 8];
                    let mut len = 0usize;
                    for w in 0..8usize {
                        if cur_words[w] != prev_words[w] {
                            wm |= 1u8 << w;
                            buf[len] = cur_words[w];
                            len += 1;
                        }
                    }
                    if wm == 0 {
                        continue;
                    }
                    (wm, buf, len as u8)
                }
            };

            let [lx, ly, lz] = FieldChunk3D::index_to_local(idx);
            out.push(InlineCellWordDiff {
                coord: FieldCellCoord {
                    x: base_x + lx as i32,
                    y: base_y + ly as i32,
                    z: base_z + lz as i32,
                },
                word_mask,
                words,
                word_len,
            });
        }
    }
    out
}

fn estimate_chunk_wire_bytes(diffs: &[InlineCellWordDiff]) -> usize {
    // Calibrated estimate for Y-layer bitmap + 2nd-order delta-packed lane words (~10 B/chunk + ~1.5 B/cell).
    let mut word_bits = 0usize;
    for d in diffs {
        let low_words = (d.word_mask & 0x7F).count_ones() as usize;
        word_bits += 3 + low_words * 9;
    }
    10 + word_bits.div_ceil(8)
}

// ============================================================================
// 3. Server-Side CausalNetReplicator
// ============================================================================

#[derive(Clone, Debug)]
struct PendingBaselineSnapshot {
    ack_epoch: u16,
    cell_size_m: f32,
    tick_count: u64,
    base_chunks: Arc<BTreeMap<FieldChunkCoord, Arc<FieldChunk3D>>>,
    dirty_chunks: Vec<(FieldChunkCoord, Arc<FieldChunk3D>)>,
    evicted_chunks: Vec<FieldChunkCoord>,
    aoi_chunks: Arc<BTreeSet<FieldChunkCoord>>,
}

impl PendingBaselineSnapshot {
    /// Applies this snapshot into `target` and returns its `aoi_chunks`.
    ///
    /// Mutates `base_chunks` in place when this snapshot (and optionally `target`)
    /// are the sole owners; otherwise clones only the pointer map spine while
    /// continuing to share all clean `Arc<FieldChunk3D>` buffers.
    fn apply_into(self, target: &mut CowWorldField) -> Arc<BTreeSet<FieldChunkCoord>> {
        if Arc::ptr_eq(&self.base_chunks, &target.chunks) {
            drop(self.base_chunks);
        } else {
            target.chunks = self.base_chunks;
        }
        let map = Arc::make_mut(&mut target.chunks);
        for ev in self.evicted_chunks {
            map.remove(&ev);
        }
        for (coord, chunk_arc) in self.dirty_chunks {
            map.insert(coord, chunk_arc);
        }
        target.cell_size_m = self.cell_size_m;
        target.epoch = self.ack_epoch;
        target.tick_count = self.tick_count;
        self.aoi_chunks
    }
}

#[derive(Clone, Debug)]
struct ClientCausalSyncState {
    view: ReplicationCameraView,
    aoi_radius_m: f32,
    acked_epoch: u16,
    acked_tick: u64,
    acked_field: CowWorldField,
    active_aoi_chunks: Arc<BTreeSet<FieldChunkCoord>>,
    pending_snapshots: BTreeMap<u64, PendingBaselineSnapshot>,
    chunk_starvation_ticks: BTreeMap<FieldChunkCoord, u32>,
}

/// Spatial-relevance, dormancy-culled, and bandwidth-budgeted CausalField replication coordinator.
///
/// Integrates [`ReplicationGraphGrid2D`] (`SpatialDormant` chunk culling) with
/// [`IrisSpatialPrioritizer`] (FOV + distance + starvation budgeting) and produces
/// bit-exact compressed [`CausalReplicationFrame`] wire packets (`< 40 KB/s` at `20 Hz`).
#[derive(Clone, Debug)]
pub struct CausalNetReplicator {
    config: CausalSyncConfig,
    rep_graph: ReplicationGraphGrid2D,
    prioritizer: IrisSpatialPrioritizer,
    chunk_last_epoch: BTreeMap<FieldChunkCoord, u16>,
    clients: BTreeMap<u64, ClientCausalSyncState>,
    queued_commands: Vec<PhysTalkCommand>,
    queued_shockwaves: Vec<CausalShockwaveEvent>,
    stats: CausalBandwidthStats,
}

impl CausalNetReplicator {
    /// Creates a new server-side [`CausalNetReplicator`] with `config`.
    #[must_use]
    pub fn new(config: CausalSyncConfig) -> Self {
        Self {
            config,
            rep_graph: ReplicationGraphGrid2D::new(config.repgraph_cell_size_m.max(4.0)),
            prioritizer: IrisSpatialPrioritizer::new(config.prioritizer_config),
            chunk_last_epoch: BTreeMap::new(),
            clients: BTreeMap::new(),
            queued_commands: Vec::new(),
            queued_shockwaves: Vec::new(),
            stats: CausalBandwidthStats::default(),
        }
    }

    /// Registers a client starting from an empty baseline (`epoch = 0`).
    pub fn register_client(
        &mut self,
        client_id: u64,
        view: ReplicationCameraView,
        aoi_radius_m: Option<f32>,
    ) -> Result<(), CausalSyncError> {
        self.register_client_with_baseline(client_id, view, aoi_radius_m, WorldField::default())
    }

    /// Registers a client starting with an explicit baseline [`WorldField`].
    pub fn register_client_with_baseline(
        &mut self,
        client_id: u64,
        view: ReplicationCameraView,
        aoi_radius_m: Option<f32>,
        baseline: WorldField,
    ) -> Result<(), CausalSyncError> {
        if self.clients.contains_key(&client_id) {
            return Err(CausalSyncError::ClientAlreadyRegistered(client_id));
        }
        let radius = aoi_radius_m
            .filter(|r| r.is_finite() && *r > 0.0)
            .unwrap_or(self.config.default_aoi_radius_m.max(1.0));
        let active_aoi_chunks: Arc<BTreeSet<FieldChunkCoord>> =
            Arc::new(baseline.chunks.keys().copied().collect());
        let acked_epoch = baseline.epoch;
        let acked_field = CowWorldField::from_world_field(baseline);

        self.clients.insert(
            client_id,
            ClientCausalSyncState {
                view,
                aoi_radius_m: radius,
                acked_epoch,
                acked_tick: 0,
                acked_field,
                active_aoi_chunks,
                pending_snapshots: BTreeMap::new(),
                chunk_starvation_ticks: BTreeMap::new(),
            },
        );
        Ok(())
    }

    /// Removes a client and clears its spatial dormancy tracking from [`ReplicationGraphGrid2D`].
    pub fn unregister_client(&mut self, client_id: u64) -> bool {
        self.rep_graph.unregister_client(client_id);
        self.clients.remove(&client_id).is_some()
    }

    /// Updates a registered client's camera/AOI view.
    pub fn update_client_view(
        &mut self,
        client_id: u64,
        view: ReplicationCameraView,
        aoi_radius_m: Option<f32>,
    ) -> Result<(), CausalSyncError> {
        let client = self
            .clients
            .get_mut(&client_id)
            .ok_or(CausalSyncError::UnknownClient(client_id))?;
        client.view = view;
        if let Some(r) = aoi_radius_m.filter(|v| v.is_finite() && *v > 0.0) {
            client.aoi_radius_m = r;
        }
        Ok(())
    }

    /// Queues a [`PhysTalkCommand`] event for spatially relevant distribution on the next tick.
    pub fn queue_command(&mut self, cmd: PhysTalkCommand) {
        self.queued_commands.push(cmd);
    }

    /// Queues a [`CausalShockwaveEvent`] for spatially relevant distribution on the next tick.
    pub fn queue_shockwave(&mut self, event: CausalShockwaveEvent) {
        self.queued_shockwaves.push(event);
    }

    /// Deterministic per-tick RNG seed shared with clients.
    #[must_use]
    pub const fn deterministic_tick_seed(&self, tick: u64) -> u64 {
        deterministic_tick_seed(self.config.world_seed, tick)
    }

    /// Synchronizes populated [`WorldField`] chunks with the internal [`ReplicationGraphGrid2D`],
    /// waking only chunks whose `last_touched_epoch` changed since the last sync.
    pub fn sync_chunks_with_repgraph(&mut self, field: &WorldField) {
        for (&coord, chunk) in &field.chunks {
            if chunk.populated_count() == 0 {
                continue;
            }
            match self.chunk_last_epoch.get(&coord).copied() {
                None => {
                    let center = chunk_world_center(coord, field.cell_size_m);
                    self.rep_graph.register_causal_chunk(coord, center);
                    self.rep_graph.flush_causal_chunk(coord);
                    self.chunk_last_epoch
                        .insert(coord, chunk.last_touched_epoch);
                }
                Some(prev_epoch) if prev_epoch != chunk.last_touched_epoch => {
                    self.rep_graph.flush_causal_chunk(coord);
                    self.chunk_last_epoch
                        .insert(coord, chunk.last_touched_epoch);
                }
                Some(_) => {}
            }
        }
    }

    /// Extracts, prioritizes, and compresses the next [`CausalReplicationFrame`] for `client_id`.
    pub fn replicate_tick_for_client(
        &mut self,
        client_id: u64,
        field: &WorldField,
        tick: u64,
    ) -> Result<ReplicatedFrameWire, CausalSyncError> {
        self.sync_chunks_with_repgraph(field);

        let (view, aoi_radius_m) = {
            let c = self
                .clients
                .get(&client_id)
                .ok_or(CausalSyncError::UnknownClient(client_id))?;
            (c.view, c.aoi_radius_m)
        };

        // Query ReplicationGraphGrid2D for O(k) flushed/dirty chunks within expanded chunk-center radius.
        let chunk_half_diag = 0.5
            * field.cell_size_m
            * ((FIELD_CHUNK_X * FIELD_CHUNK_X
                + FIELD_CHUNK_Y * FIELD_CHUNK_Y
                + FIELD_CHUNK_Z * FIELD_CHUNK_Z) as f32)
                .sqrt();
        let flushed_in_aoi: BTreeSet<FieldChunkCoord> = self
            .rep_graph
            .gather_relevant_causal_chunks_for_client(
                client_id,
                view.position,
                aoi_radius_m + chunk_half_diag,
            )
            .into_iter()
            .collect();

        // Compute exact AOI chunk membership for eviction & re-entry tracking, reusing
        // the existing `Arc<BTreeSet<_>>` with zero allocation when AOI is unchanged.
        let (new_aoi_chunks, evicted_chunks) = {
            let client = self
                .clients
                .get(&client_id)
                .ok_or(CausalSyncError::UnknownClient(client_id))?;
            let mut aoi_mismatch = false;
            let mut matched = 0usize;
            for (&coord, chunk) in &field.chunks {
                if chunk.populated_count() > 0
                    && chunk_intersects_sphere(coord, field.cell_size_m, view.position, aoi_radius_m)
                {
                    if client.active_aoi_chunks.contains(&coord) {
                        matched += 1;
                    } else {
                        aoi_mismatch = true;
                        break;
                    }
                }
            }
            if !aoi_mismatch && matched == client.active_aoi_chunks.len() {
                (Arc::clone(&client.active_aoi_chunks), Vec::new())
            } else {
                let mut new_set = BTreeSet::new();
                for (&coord, chunk) in &field.chunks {
                    if chunk.populated_count() > 0
                        && chunk_intersects_sphere(
                            coord,
                            field.cell_size_m,
                            view.position,
                            aoi_radius_m,
                        )
                    {
                        new_set.insert(coord);
                    }
                }
                let evicted: Vec<FieldChunkCoord> = client
                    .active_aoi_chunks
                    .difference(&new_set)
                    .copied()
                    .collect();
                (Arc::new(new_set), evicted)
            }
        };

        let tick_seed = self.deterministic_tick_seed(tick);
        let client = self
            .clients
            .get_mut(&client_id)
            .ok_or(CausalSyncError::UnknownClient(client_id))?;

        for &ev in &evicted_chunks {
            client.chunk_starvation_ticks.remove(&ev);
        }

        // Gather dirty diffs for every chunk inside new_aoi_chunks that:
        // (a) newly entered / re-entered AOI,
        // (b) was flushed by ReplicationGraphGrid2D,
        // (c) had deferred starvation backlog, or
        // (d) differs in last_touched_epoch from acked_field (e.g. due to dropped prior packets).
        let mut dirty_chunk_diffs: Vec<(FieldChunkCoord, Vec<InlineCellWordDiff>)> = Vec::new();
        let mut epoch_only_sync: Vec<(FieldChunkCoord, u16)> = Vec::new();
        for &coord in new_aoi_chunks.iter() {
            let Some(server_chunk) = field.chunks.get(&coord) else {
                continue;
            };
            let base_chunk = client.acked_field.chunks.get(&coord).map(Arc::as_ref);
            let is_entered = base_chunk.is_none();
            let is_flushed = flushed_in_aoi.contains(&coord);
            let is_starving = client.chunk_starvation_ticks.contains_key(&coord);
            let epoch_differs = base_chunk
                .is_some_and(|bc| bc.last_touched_epoch != server_chunk.last_touched_epoch);

            if is_entered || is_flushed || is_starving || epoch_differs {
                let diffs = extract_chunk_diffs(server_chunk, base_chunk, coord);
                if !diffs.is_empty() {
                    dirty_chunk_diffs.push((coord, diffs));
                } else {
                    client.chunk_starvation_ticks.remove(&coord);
                    if epoch_differs {
                        epoch_only_sync.push((coord, server_chunk.last_touched_epoch));
                    }
                }
            }
        }

        // Filter spatially relevant events for this client's AOI.
        let relevant_commands: Vec<PhysTalkCommand> = self
            .queued_commands
            .iter()
            .copied()
            .filter(|cmd| command_intersects_aoi(cmd, view.position, aoi_radius_m))
            .collect();
        let relevant_shockwaves: Vec<CausalShockwaveEvent> = self
            .queued_shockwaves
            .iter()
            .copied()
            .filter(|sw| {
                sphere_intersects_sphere(sw.center, sw.max_reach_m(), view.position, aoi_radius_m)
            })
            .collect();

        // Enforce per-tick byte budget using IrisSpatialPrioritizer.
        let event_overhead = 32
            + relevant_commands.len() * 24
            + relevant_shockwaves.len() * 32
            + evicted_chunks.len() * 4;
        let max_tick_bytes = self.config.max_bytes_per_tick.max(128);
        let diff_budget = max_tick_bytes.saturating_sub(event_overhead).max(64);

        let selected_chunk_indices: Vec<usize> = if dirty_chunk_diffs.is_empty() {
            Vec::new()
        } else {
            let candidates: Vec<PrioritizedEntityCandidate> = dirty_chunk_diffs
                .iter()
                .enumerate()
                .map(|(idx, (coord, diffs))| {
                    let est = estimate_chunk_wire_bytes(diffs);
                    let starve = client
                        .chunk_starvation_ticks
                        .get(coord)
                        .copied()
                        .unwrap_or(0);
                    PrioritizedEntityCandidate {
                        entity_id: idx as u32,
                        position: chunk_world_center(*coord, field.cell_size_m),
                        velocity: [0.0; 3],
                        prev_velocity: [0.0; 3],
                        ticks_since_last_sent: starve,
                        estimated_bytes: est,
                        dirty: true,
                    }
                })
                .collect();

            let total_est: usize = candidates.iter().map(|c| c.estimated_bytes).sum();
            if total_est <= diff_budget {
                (0..dirty_chunk_diffs.len()).collect()
            } else {
                let mut chosen =
                    self.prioritizer
                        .select_within_budget(&view, &candidates, diff_budget);
                if chosen.is_empty() {
                    // Guarantee forward progress even if a single newly-entered 256-cell chunk exceeds diff_budget.
                    let all_chosen =
                        self.prioritizer
                            .select_within_budget(&view, &candidates, usize::MAX / 2);
                    if let Some(first) = all_chosen.into_iter().next() {
                        chosen.push(first);
                    }
                }
                chosen.into_iter().map(|s| s.entity_id as usize).collect()
            }
        };

        let selected_set: BTreeSet<usize> = selected_chunk_indices.iter().copied().collect();
        let deferred_count = dirty_chunk_diffs.len().saturating_sub(selected_set.len());

        // Update starvation counters, build sparse CoW dirty chunks, and assemble wire diffs
        // in canonical chunk-sorted order.
        let mut selected_diffs = Vec::new();
        let mut dirty_chunks: Vec<(FieldChunkCoord, Arc<FieldChunk3D>)> =
            Vec::with_capacity(selected_set.len() + epoch_only_sync.len());
        let base_chunks = Arc::clone(&client.acked_field.chunks);

        for (idx, (coord, diffs)) in dirty_chunk_diffs.into_iter().enumerate() {
            if selected_set.contains(&idx) {
                client.chunk_starvation_ticks.remove(&coord);

                let mut chunk_arc = base_chunks
                    .get(&coord)
                    .map(Arc::clone)
                    .unwrap_or_else(|| Arc::new(FieldChunk3D::new(coord)));
                let chunk_mut = Arc::make_mut(&mut chunk_arc);
                for diff in &diffs {
                    let (_, [lx, ly, lz]) = diff.coord.to_chunk_and_local();
                    let local_idx = FieldChunk3D::local_index(lx, ly, lz);
                    let base_cell = if chunk_mut.is_populated(local_idx) {
                        chunk_mut.cells[local_idx]
                    } else {
                        WorldFieldCell32::default()
                    };
                    let mut words = cell_to_words(&base_cell);
                    let mut cursor = 0usize;
                    for (w, word_slot) in words.iter_mut().enumerate() {
                        if (diff.word_mask & (1_u8 << w)) != 0
                            && let Some(&val) = diff.as_slice().get(cursor)
                        {
                            *word_slot = val;
                            cursor += 1;
                        }
                    }
                    let updated = words_to_cell(words);
                    let tier = updated.active_tier();
                    chunk_mut.cells[local_idx] = updated;
                    mark_chunk_populated(chunk_mut, local_idx);
                    if tier > chunk_mut.max_tier {
                        chunk_mut.max_tier = tier;
                    }
                    chunk_mut.last_touched_epoch = field.epoch;
                }
                if let Some(srv_chunk) = field.chunks.get(&coord) {
                    chunk_mut.last_touched_epoch = srv_chunk.last_touched_epoch;
                }
                dirty_chunks.push((coord, chunk_arc));

                selected_diffs.extend(diffs.into_iter().map(InlineCellWordDiff::to_compact));
            } else {
                let entry = client.chunk_starvation_ticks.entry(coord).or_insert(0);
                *entry = entry.saturating_add(1);
            }
        }

        // Preserve exact chunk last_touched_epoch from server for clean chunks whose
        // cell payloads matched baseline so subsequent ticks do not rescan them.
        for (coord, srv_epoch) in epoch_only_sync {
            if let Some(base_chunk) = base_chunks.get(&coord)
                && base_chunk.last_touched_epoch != srv_epoch
            {
                let mut chunk_arc = Arc::clone(base_chunk);
                Arc::make_mut(&mut chunk_arc).last_touched_epoch = srv_epoch;
                dirty_chunks.push((coord, chunk_arc));
            }
        }

        let diff_packet = WorldFieldCompactDiffPacket {
            base_epoch: client.acked_epoch,
            target_epoch: field.epoch,
            cell_size_m: field.cell_size_m,
            diffs: selected_diffs,
        };
        let raw_compact_bytes = diff_packet.encode_bytes().len();
        let cell_diff_count = diff_packet.diffs.len();

        let snap_evicted = evicted_chunks.clone();
        client.pending_snapshots.insert(
            tick,
            PendingBaselineSnapshot {
                ack_epoch: field.epoch,
                cell_size_m: field.cell_size_m,
                tick_count: client.acked_field.tick_count,
                base_chunks,
                dirty_chunks,
                evicted_chunks: snap_evicted,
                aoi_chunks: new_aoi_chunks,
            },
        );
        while client.pending_snapshots.len() > 64 {
            if let Some(&oldest_tick) = client.pending_snapshots.keys().next() {
                client.pending_snapshots.remove(&oldest_tick);
            }
        }

        let frame = CausalReplicationFrame {
            tick,
            tick_seed,
            diff: diff_packet,
            commands: relevant_commands,
            shockwaves: relevant_shockwaves,
            evicted_chunks,
        };
        let wire_bytes = compress_causal_frame_with_lookup(&frame, Some(&client.acked_field))?;

        self.stats.frames_sent += 1;
        self.stats.raw_compact_bytes_total += raw_compact_bytes as u64;
        self.stats.compressed_bytes_total += wire_bytes.len() as u64;
        self.stats.cells_replicated_total += cell_diff_count as u64;
        self.stats.commands_replicated_total += frame.commands.len() as u64;
        self.stats.shockwaves_replicated_total += frame.shockwaves.len() as u64;
        self.stats.evictions_sent_total += frame.evicted_chunks.len() as u64;
        self.stats.budget_deferred_chunks += deferred_count as u64;

        Ok(ReplicatedFrameWire {
            tick,
            base_epoch: frame.diff.base_epoch,
            target_epoch: frame.diff.target_epoch,
            wire_bytes,
            raw_compact_bytes,
            cell_diff_count,
            command_count: frame.commands.len(),
            shockwave_count: frame.shockwaves.len(),
            evicted_count: frame.evicted_chunks.len(),
        })
    }

    /// Promotes the client's ACKed snapshot to its active baseline and prunes older snapshots.
    pub fn acknowledge_client_epoch(
        &mut self,
        client_id: u64,
        ack_tick: u64,
        ack_epoch: u16,
    ) -> Result<bool, CausalSyncError> {
        let client = self
            .clients
            .get_mut(&client_id)
            .ok_or(CausalSyncError::UnknownClient(client_id))?;

        if client
            .pending_snapshots
            .get(&ack_tick)
            .is_none_or(|snap| snap.ack_epoch != ack_epoch)
        {
            return Ok(false);
        }
        let Some(snap) = client.pending_snapshots.remove(&ack_tick) else {
            return Ok(false);
        };
        // Drop older snapshots before applying so `base_chunks` refcount drops to
        // sole ownership whenever no newer pending snapshot shares it.
        client.pending_snapshots.retain(|&t, _| t > ack_tick);
        let next_aoi = snap.apply_into(&mut client.acked_field);
        client.acked_tick = ack_tick;
        client.acked_epoch = ack_epoch;
        client.active_aoi_chunks = next_aoi;
        Ok(true)
    }

    /// Clears per-tick queued events and drains [`ReplicationGraphGrid2D`]'s dirty dormant queue.
    pub fn end_tick(&mut self) {
        self.queued_commands.clear();
        self.queued_shockwaves.clear();
        self.rep_graph.end_replication_frame();
    }

    /// Computes the exact FNV-1a digest of `server_field` restricted to chunks inside `client_id`'s AOI
    /// without cloning any AOI chunks.
    #[must_use]
    pub fn server_aoi_digest(&self, client_id: u64, server_field: &WorldField) -> Option<u64> {
        let client = self.clients.get(&client_id)?;
        const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
        const FNV_PRIME: u64 = 0x0000_0100_0000_01B3;

        #[inline]
        fn mix_bytes(mut h: u64, bytes: &[u8]) -> u64 {
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(FNV_PRIME);
            }
            h
        }

        let mut h = FNV_OFFSET;
        h = mix_bytes(h, &server_field.cell_size_m.to_bits().to_le_bytes());
        h = mix_bytes(h, &server_field.epoch.to_le_bytes());

        for (&coord, chunk) in &server_field.chunks {
            if chunk.populated_count() == 0
                || !chunk_intersects_sphere(
                    coord,
                    server_field.cell_size_m,
                    client.view.position,
                    client.aoi_radius_m,
                )
            {
                continue;
            }
            h = mix_bytes(h, &coord.x.to_le_bytes());
            h = mix_bytes(h, &coord.y.to_le_bytes());
            h = mix_bytes(h, &coord.z.to_le_bytes());
            for (word_idx, &pop_mask) in chunk.populated_mask.iter().enumerate() {
                let mut mask = pop_mask;
                let base_idx = word_idx << 6;
                while mask != 0 {
                    let bit = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let idx = base_idx + bit;
                    h = mix_bytes(h, &(idx as u16).to_le_bytes());
                    for w in cell_to_words(&chunk.cells[idx]) {
                        h = mix_bytes(h, &w.to_ne_bytes());
                    }
                }
            }
        }
        Some(h)
    }

    /// Read-only access to the underlying [`ReplicationGraphGrid2D`].
    #[must_use]
    pub const fn rep_graph(&self) -> &ReplicationGraphGrid2D {
        &self.rep_graph
    }

    /// Cumulative replication bandwidth statistics.
    #[must_use]
    pub const fn stats(&self) -> CausalBandwidthStats {
        self.stats
    }
}

// ============================================================================
// 4. Client-Side CausalClientReplicator (Reordering Guards & Reconstruction)
// ============================================================================

/// Outcome returned when a client processes an incoming causal replication frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CausalReceiveOutcome {
    /// Frame matched current baseline epoch and was applied (plus `reordered_drained` buffered frames).
    Applied {
        tick: u64,
        epoch: u16,
        reordered_drained: usize,
    },
    /// Frame arrived out of order ahead of a missing predecessor and was buffered.
    BufferedOutOfOrder {
        tick: u64,
        expected_base_epoch: u16,
        got_base_epoch: u16,
    },
    /// Frame was older than or equal to `last_applied_tick` (stale/duplicate packet dropped).
    IgnoredStaleOrDuplicate {
        frame_tick: u64,
        last_applied_tick: u64,
    },
}

/// Client-side telemetry for [`CausalClientReplicator`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CausalClientStats {
    pub frames_applied: u64,
    pub stale_or_duplicate_dropped: u64,
    pub buffered_out_of_order: u64,
    pub reorder_flushes: u64,
    pub evicted_chunks_total: u64,
}

/// Client-side deterministic causal state reconstructor with packet-reordering guards,
/// bounded out-of-order buffering, AOI chunk eviction, and FNV-1a digest verification.
#[derive(Clone, Debug)]
pub struct CausalClientReplicator {
    field: WorldField,
    last_applied_tick: Option<u64>,
    last_tick_seed: u64,
    max_reorder_buffer: usize,
    reorder_buffer: BTreeMap<u64, CausalReplicationFrame>,
    reorder_raw_buffer: BTreeMap<u64, Vec<u8>>,
    recent_commands: Vec<PhysTalkCommand>,
    recent_shockwaves: Vec<CausalShockwaveEvent>,
    stats: CausalClientStats,
}

impl CausalClientReplicator {
    /// Creates a client replicator initialized with `initial_field`.
    #[must_use]
    pub fn new(initial_field: WorldField, max_reorder_buffer: usize) -> Self {
        Self {
            field: initial_field,
            last_applied_tick: None,
            last_tick_seed: 0,
            max_reorder_buffer: max_reorder_buffer.max(4),
            reorder_buffer: BTreeMap::new(),
            reorder_raw_buffer: BTreeMap::new(),
            recent_commands: Vec::new(),
            recent_shockwaves: Vec::new(),
            stats: CausalClientStats::default(),
        }
    }

    /// Creates an empty client replicator (`epoch = 0`) with voxel scale `cell_size_m`.
    #[must_use]
    pub fn from_empty(cell_size_m: f32) -> Self {
        Self::new(WorldField::new(cell_size_m), 32)
    }

    /// Decompresses and applies (or buffers/drops) a compressed causal frame wire packet.
    pub fn receive_compressed_frame(
        &mut self,
        wire_bytes: &[u8],
    ) -> Result<CausalReceiveOutcome, CausalSyncError> {
        let hdr = peek_causal_frame_header(wire_bytes)?;
        if let Some(last) = self.last_applied_tick
            && hdr.tick <= last
        {
            self.stats.stale_or_duplicate_dropped += 1;
            return Ok(CausalReceiveOutcome::IgnoredStaleOrDuplicate {
                frame_tick: hdr.tick,
                last_applied_tick: last,
            });
        }

        if hdr.base_epoch != self.field.epoch {
            if self.reorder_raw_buffer.len() >= self.max_reorder_buffer
                && let Some(&oldest_t) = self.reorder_raw_buffer.keys().next()
            {
                self.reorder_raw_buffer.remove(&oldest_t);
            }
            self.reorder_raw_buffer
                .insert(hdr.tick, wire_bytes.to_vec());
            self.stats.buffered_out_of_order += 1;
            return Ok(CausalReceiveOutcome::BufferedOutOfOrder {
                tick: hdr.tick,
                expected_base_epoch: self.field.epoch,
                got_base_epoch: hdr.base_epoch,
            });
        }

        let baseline = if hdr.uses_baseline {
            Some(&self.field)
        } else {
            None
        };
        let frame = decompress_causal_frame_with_baseline(wire_bytes, baseline)?;
        self.apply_frame_exact(frame)?;
        let drained = self.drain_reordered_frames()?;

        Ok(CausalReceiveOutcome::Applied {
            tick: self.last_applied_tick.unwrap_or(0),
            epoch: self.field.epoch,
            reordered_drained: drained,
        })
    }

    /// Applies a decoded [`CausalReplicationFrame`] with monotonic tick & baseline epoch guards.
    pub fn receive_frame(
        &mut self,
        frame: CausalReplicationFrame,
    ) -> Result<CausalReceiveOutcome, CausalSyncError> {
        if let Some(last) = self.last_applied_tick
            && frame.tick <= last
        {
            self.stats.stale_or_duplicate_dropped += 1;
            return Ok(CausalReceiveOutcome::IgnoredStaleOrDuplicate {
                frame_tick: frame.tick,
                last_applied_tick: last,
            });
        }

        if frame.diff.base_epoch != self.field.epoch {
            let expected = self.field.epoch;
            let got = frame.diff.base_epoch;
            let tick = frame.tick;
            if self.reorder_buffer.len() >= self.max_reorder_buffer
                && let Some(&oldest_t) = self.reorder_buffer.keys().next()
            {
                self.reorder_buffer.remove(&oldest_t);
            }
            self.reorder_buffer.insert(tick, frame);
            self.stats.buffered_out_of_order += 1;
            return Ok(CausalReceiveOutcome::BufferedOutOfOrder {
                tick,
                expected_base_epoch: expected,
                got_base_epoch: got,
            });
        }

        self.apply_frame_exact(frame)?;
        let drained = self.drain_reordered_frames()?;

        Ok(CausalReceiveOutcome::Applied {
            tick: self.last_applied_tick.unwrap_or(0),
            epoch: self.field.epoch,
            reordered_drained: drained,
        })
    }

    fn drain_reordered_frames(&mut self) -> Result<usize, CausalSyncError> {
        let mut drained = 0usize;
        loop {
            if let Some(last) = self.last_applied_tick {
                self.reorder_buffer.retain(|&t, _| t > last);
                self.reorder_raw_buffer.retain(|&t, _| t > last);
            }
            let next_decoded = self
                .reorder_buffer
                .iter()
                .find(|(_, f)| f.diff.base_epoch == self.field.epoch)
                .map(|(&t, _)| t);
            if let Some(t) = next_decoded
                && let Some(buffered) = self.reorder_buffer.remove(&t)
            {
                self.apply_frame_exact(buffered)?;
                drained += 1;
                self.stats.reorder_flushes += 1;
                continue;
            }

            let next_raw = self.reorder_raw_buffer.iter().find_map(|(&t, bytes)| {
                peek_causal_frame_header(bytes)
                    .ok()
                    .filter(|h| h.base_epoch == self.field.epoch)
                    .map(|h| (t, h.uses_baseline))
            });
            if let Some((t, uses_baseline)) = next_raw
                && let Some(raw_bytes) = self.reorder_raw_buffer.remove(&t)
            {
                let frame = decompress_causal_frame_with_baseline(
                    &raw_bytes,
                    if uses_baseline {
                        Some(&self.field)
                    } else {
                        None
                    },
                )?;
                self.apply_frame_exact(frame)?;
                drained += 1;
                self.stats.reorder_flushes += 1;
                continue;
            }
            break;
        }
        Ok(drained)
    }

    fn apply_frame_exact(&mut self, frame: CausalReplicationFrame) -> Result<(), CausalSyncError> {
        for &evicted in &frame.evicted_chunks {
            if self.field.chunks.remove(&evicted).is_some() {
                self.stats.evicted_chunks_total += 1;
            }
        }
        self.field.apply_compact_diff(&frame.diff)?;
        self.last_applied_tick = Some(frame.tick);
        self.last_tick_seed = frame.tick_seed;
        self.recent_commands.extend(frame.commands);
        self.recent_shockwaves.extend(frame.shockwaves);
        self.stats.frames_applied += 1;
        Ok(())
    }

    /// Returns `(last_applied_tick, current_epoch)` for server ACK tracking.
    #[must_use]
    pub const fn ack_tuple(&self) -> (u64, u16) {
        let tick = match self.last_applied_tick {
            Some(t) => t,
            None => 0,
        };
        (tick, self.field.epoch)
    }

    /// Borrow the reconstructed client [`WorldField`].
    #[must_use]
    pub const fn field(&self) -> &WorldField {
        &self.field
    }

    /// Current deterministic FNV-1a digest of the client's reconstructed [`WorldField`].
    #[must_use]
    pub fn digest_fnv1a(&self) -> u64 {
        self.field.digest_fnv1a()
    }

    /// Latest deterministic tick seed received from the server.
    #[must_use]
    pub const fn last_tick_seed(&self) -> u64 {
        self.last_tick_seed
    }

    /// Drains replicated [`PhysTalkCommand`] and [`CausalShockwaveEvent`] events accumulated since last drain.
    pub fn drain_events(&mut self) -> (Vec<PhysTalkCommand>, Vec<CausalShockwaveEvent>) {
        (
            std::mem::take(&mut self.recent_commands),
            std::mem::take(&mut self.recent_shockwaves),
        )
    }

    /// Client replication statistics.
    #[must_use]
    pub const fn stats(&self) -> CausalClientStats {
        self.stats
    }
}

// ============================================================================
// 5. Verification Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_core::causal_field::{ActiveTier, ResponseCardId, ResponseEnv, ResponsePalette};

    fn make_active_500_cell_field() -> WorldField {
        let mut field = WorldField::new(1.0);
        // 500 active cells arranged across 2 contiguous 8x4x8 chunks (25x1x20 = 500 cells)
        for x in 0..25 {
            for z in 0..20 {
                let card = if (x + z) % 3 == 0 {
                    ResponseCardId::DryPineNeedles
                } else {
                    ResponseCardId::MuddyLoam
                };
                let mut cell = WorldFieldCell32::with_card(card, 20.0 + (x as f32) * 0.25);
                cell.set_active_tier(ActiveTier::Hz30);
                field.set_cell(FieldCellCoord { x, y: 0, z }, cell);
            }
        }
        assert_eq!(field.populated_cell_count(), 500);
        field
    }

    #[test]
    fn moonshot8_500_active_cells_20hz_under_40kbps_and_bit_exact_digest() {
        let palette = ResponsePalette::curated_default();
        let env = ResponseEnv {
            ambient_temp_c: 140.0,
            wind_speed_mps: 12.0,
            precip_rate: 4.0,
            ..Default::default()
        };
        let mut server_field = make_active_500_cell_field();

        let cfg = CausalSyncConfig {
            tick_rate_hz: 20.0,
            max_bytes_per_tick: 2_000,
            default_aoi_radius_m: 128.0,
            ..Default::default()
        };
        let mut replicator = CausalNetReplicator::new(cfg);
        let view = ReplicationCameraView {
            position: [12.0, 0.0, 10.0],
            forward: [0.0, 0.0, 1.0],
        };
        // Initial full sync baseline shared with client
        replicator
            .register_client_with_baseline(1, view, Some(128.0), server_field.clone())
            .unwrap();
        let mut client = CausalClientReplicator::new(server_field.clone(), 32);
        assert_eq!(client.digest_fnv1a(), server_field.digest_fnv1a());

        // Ignite a localized campfire (radius 1.4 m) so combustion + thermal diffusion + moisture evolve
        let ignite = PhysTalkCommand::IgniteStimulus {
            center: Vec3::new(12.5, 0.5, 10.5),
            radius_m: 1.4,
            temperature_c: 420.0,
            fuel_boost: 0.15,
        };
        server_field.apply_command(&ignite);
        replicator.queue_command(ignite);
        replicator.queue_shockwave(CausalShockwaveEvent::new(
            [12.5, 0.5, 10.5],
            1.0,
            85.0,
            0.5,
            18.0,
            0.05,
        ));

        let init_wire = replicator
            .replicate_tick_for_client(1, &server_field, 1)
            .unwrap();
        let outcome = client
            .receive_compressed_frame(&init_wire.wire_bytes)
            .unwrap();
        assert!(matches!(outcome, CausalReceiveOutcome::Applied { .. }));
        let (ack_t, ack_e) = client.ack_tuple();
        assert!(
            replicator
                .acknowledge_client_epoch(1, ack_t, ack_e)
                .unwrap()
        );
        replicator.end_tick();
        assert_eq!(client.digest_fnv1a(), server_field.digest_fnv1a());

        // Run 20 ticks (1 full second @ 20 Hz) with ~500 active cells evolving every tick
        let active_cells = server_field.populated_cell_count();
        assert!(
            (490..=540).contains(&active_cells),
            "expected ~500 active cells, got {active_cells}"
        );
        let mut steady_state_bytes_sec = 0usize;
        let mut total_cells_replicated = 0usize;
        for tick in 2..=21u64 {
            server_field.step(1.0 / 20.0, &palette, &env);
            let wire = replicator
                .replicate_tick_for_client(1, &server_field, tick)
                .unwrap();
            total_cells_replicated += wire.cell_diff_count;
            steady_state_bytes_sec += wire.wire_bytes.len();
            eprintln!(
                "  tick={tick} diffs={} raw={}B compressed={}B",
                wire.cell_diff_count,
                wire.raw_compact_bytes,
                wire.wire_bytes.len()
            );

            let recv = client.receive_compressed_frame(&wire.wire_bytes).unwrap();
            assert!(matches!(recv, CausalReceiveOutcome::Applied { .. }));
            let (at, ae) = client.ack_tuple();
            assert!(replicator.acknowledge_client_epoch(1, at, ae).unwrap());
            replicator.end_tick();

            assert_eq!(
                client.digest_fnv1a(),
                server_field.digest_fnv1a(),
                "bit-exact digest mismatch at tick {tick}"
            );
            assert_eq!(
                client.last_tick_seed(),
                replicator.deterministic_tick_seed(tick)
            );
        }

        let savings = RAW_SPLAT_BASELINE_BYTES_PER_SEC as f64 / steady_state_bytes_sec as f64;
        eprintln!(
            "[Moonshot 8] active_cells={active_cells}, cells_replicated_20ticks={total_cells_replicated}, \
             bandwidth={steady_state_bytes_sec} B/s, savings={savings:.1}x, ratio={:.2}x",
            replicator.stats().compression_ratio()
        );
        assert!(
            steady_state_bytes_sec < 40_000,
            "steady-state 20 Hz bandwidth {steady_state_bytes_sec} B/s exceeded 40,000 B/s ceiling"
        );
        assert!(
            savings > 1_500.0,
            "bandwidth savings {savings:.1}x did not exceed 1,500x vs 64 MB/s raw splats"
        );
        assert!(replicator.stats().compression_ratio() > 2.0);
    }

    #[test]
    fn codec_roundtrip_all_commands_shockwaves_evictions_and_malformed_rejection() {
        let mut diffs = Vec::new();
        for x in 0..40 {
            let mut c =
                WorldFieldCell32::with_card(ResponseCardId::PowderSnow, 0.5 + x as f32 * 0.1);
            c.set_sim_epoch(77);
            diffs.push(CompactCellWordDiff {
                coord: FieldCellCoord { x, y: 1, z: 2 },
                word_mask: 0xFF,
                words: cell_to_words(&c).to_vec(),
            });
        }
        let frame = CausalReplicationFrame {
            tick: 999_999,
            tick_seed: 0xDEAD_BEEF_CAFE_BABE,
            diff: WorldFieldCompactDiffPacket {
                base_epoch: 42,
                target_epoch: 77,
                cell_size_m: 0.5,
                diffs,
            },
            commands: vec![
                PhysTalkCommand::InjectHeat {
                    center: Vec3::new(1.0, 2.0, 3.0),
                    radius_m: 4.5,
                    delta_temp_c: 120.0,
                    max_temp_c: 800.0,
                },
                PhysTalkCommand::InjectMoisture {
                    center: Vec3::new(-3.0, 0.0, 5.0),
                    radius_m: 3.0,
                    delta_moisture: 0.4,
                    delta_water_depth_m: 0.25,
                },
                PhysTalkCommand::ApplyImpulse {
                    center: Vec3::new(0.0, 1.0, 0.0),
                    radius_m: 6.0,
                    impulse_dir: Vec3::new(0.0, 0.0, 1.0),
                    magnitude: 22.0,
                    rut_depth_m: 0.15,
                },
                PhysTalkCommand::PaintResponseCard {
                    center: Vec3::new(2.0, 0.0, 2.0),
                    radius_m: 2.5,
                    card_id: ResponseCardId::WetSlush.as_u16(),
                    semantic_dict_id: 19,
                },
                PhysTalkCommand::IgniteStimulus {
                    center: Vec3::new(4.0, 0.0, 4.0),
                    radius_m: 2.0,
                    temperature_c: 550.0,
                    fuel_boost: 0.2,
                },
                PhysTalkCommand::CarveTrench {
                    start: Vec3::new(0.0, 0.0, 0.0),
                    end: Vec3::new(10.0, 0.0, 4.0),
                    half_width_m: 1.25,
                    depth_m: 0.5,
                    looseness_boost: 0.6,
                },
            ],
            shockwaves: vec![CausalShockwaveEvent::new(
                [5.0, 1.0, -2.0],
                0.5,
                140.0,
                0.8,
                32.0,
                0.125,
            )],
            evicted_chunks: vec![
                FieldChunkCoord { x: -3, y: 0, z: 4 },
                FieldChunkCoord { x: 10, y: 2, z: -7 },
            ],
        };

        let wire = compress_causal_frame(&frame).unwrap();
        let decoded = decompress_causal_frame(&wire).unwrap();
        assert_eq!(decoded, frame);

        // Unsorted fallback roundtrip
        let mut unsorted = frame.clone();
        unsorted.diff.diffs.reverse();
        let wire_unsorted = compress_causal_frame(&unsorted).unwrap();
        let decoded_unsorted = decompress_causal_frame(&wire_unsorted).unwrap();
        assert_eq!(decoded_unsorted, unsorted);

        // Zero-panic truncated & corrupted rejection
        for cut in 0..wire.len() {
            assert!(decompress_causal_frame(&wire[..cut]).is_err());
        }
        let mut bad_magic = wire.clone();
        bad_magic[0] = b'X';
        assert_eq!(
            decompress_causal_frame(&bad_magic),
            Err(CausalSyncError::InvalidMagic)
        );
    }

    #[test]
    fn packet_loss_and_reordering_guards_maintain_exact_digest_parity() {
        let palette = ResponsePalette::curated_default();
        let env = ResponseEnv::default();
        let mut server = WorldField::new(1.0);
        for x in 0..8 {
            for z in 0..8 {
                let mut cell = WorldFieldCell32::with_card(ResponseCardId::DryTimber, 25.0);
                cell.set_active_tier(ActiveTier::Hz30);
                server.set_cell(FieldCellCoord { x, y: 0, z }, cell);
            }
        }

        let mut replicator = CausalNetReplicator::new(CausalSyncConfig::default());
        let view = ReplicationCameraView {
            position: [4.0, 0.0, 4.0],
            forward: [0.0, 0.0, 1.0],
        };
        replicator.register_client(1, view, Some(64.0)).unwrap();
        let mut client = CausalClientReplicator::from_empty(1.0);

        // Tick 1: initial sync arrives & ACKs
        let w1 = replicator.replicate_tick_for_client(1, &server, 1).unwrap();
        assert!(matches!(
            client.receive_compressed_frame(&w1.wire_bytes).unwrap(),
            CausalReceiveOutcome::Applied { .. }
        ));
        let (t1, e1) = client.ack_tuple();
        replicator.acknowledge_client_epoch(1, t1, e1).unwrap();
        replicator.end_tick();
        assert_eq!(client.digest_fnv1a(), server.digest_fnv1a());

        // Tick 2: packet DROPPED on the wire! (No ACK sent)
        server.apply_command(&PhysTalkCommand::IgniteStimulus {
            center: Vec3::new(3.5, 0.5, 3.5),
            radius_m: 3.0,
            temperature_c: 450.0,
            fuel_boost: 0.1,
        });
        let w2_dropped = replicator.replicate_tick_for_client(1, &server, 2).unwrap();
        replicator.end_tick();

        // Tick 3: server still diffs from ACKed epoch e1, so w3 leaps cleanly over dropped w2!
        server.step(1.0 / 20.0, &palette, &env);
        let w3 = replicator.replicate_tick_for_client(1, &server, 3).unwrap();
        replicator.end_tick();
        assert_eq!(w3.base_epoch, e1);

        assert!(matches!(
            client.receive_compressed_frame(&w3.wire_bytes).unwrap(),
            CausalReceiveOutcome::Applied { .. }
        ));
        let (t3, e3) = client.ack_tuple();
        replicator.acknowledge_client_epoch(1, t3, e3).unwrap();
        assert_eq!(client.digest_fnv1a(), server.digest_fnv1a());

        // Late arrival of w2_dropped MUST be rejected by the reordering guard without corrupting state!
        let stale = client
            .receive_compressed_frame(&w2_dropped.wire_bytes)
            .unwrap();
        assert_eq!(
            stale,
            CausalReceiveOutcome::IgnoredStaleOrDuplicate {
                frame_tick: 2,
                last_applied_tick: 3,
            }
        );
        assert_eq!(client.digest_fnv1a(), server.digest_fnv1a());

        // Out-of-order pipelined chain: tick 4 (e3->e4) and tick 5 (e4->e5) arrive reversed (5 then 4)
        server.step(1.0 / 20.0, &palette, &env);
        let w4 = replicator.replicate_tick_for_client(1, &server, 4).unwrap();
        // Simulate server advancing baseline via ACK before tick 5 is generated
        replicator
            .acknowledge_client_epoch(1, 4, w4.target_epoch)
            .unwrap();
        replicator.end_tick();

        server.step(1.0 / 20.0, &palette, &env);
        let w5 = replicator.replicate_tick_for_client(1, &server, 5).unwrap();
        replicator.end_tick();

        // Deliver w5 FIRST -> buffered out-of-order!
        let o5 = client.receive_compressed_frame(&w5.wire_bytes).unwrap();
        assert!(matches!(
            o5,
            CausalReceiveOutcome::BufferedOutOfOrder { tick: 5, .. }
        ));
        // Deliver w4 -> applies w4 AND automatically drains w5 in causal order!
        let o4 = client.receive_compressed_frame(&w4.wire_bytes).unwrap();
        assert_eq!(
            o4,
            CausalReceiveOutcome::Applied {
                tick: 5,
                epoch: w5.target_epoch,
                reordered_drained: 1,
            }
        );
        assert_eq!(client.digest_fnv1a(), server.digest_fnv1a());
        assert_eq!(client.stats().stale_or_duplicate_dropped, 1);
        assert_eq!(client.stats().reorder_flushes, 1);
    }

    #[test]
    fn spatial_aoi_culling_eviction_and_reentry_reconstruct_exact_digest() {
        let mut server = WorldField::new(1.0);
        // Cluster A near origin (chunk (0,0,0)), Cluster B far away at x=200 (chunk (25,0,0))
        for x in 0..4 {
            for z in 0..4 {
                server.set_cell(
                    FieldCellCoord { x, y: 0, z },
                    WorldFieldCell32::with_card(ResponseCardId::Granite, 15.0),
                );
                server.set_cell(
                    FieldCellCoord {
                        x: 200 + x,
                        y: 0,
                        z,
                    },
                    WorldFieldCell32::with_card(ResponseCardId::PowderSnow, -4.0),
                );
            }
        }

        let mut replicator = CausalNetReplicator::new(CausalSyncConfig::default());
        let near_view = ReplicationCameraView {
            position: [2.0, 0.0, 2.0],
            forward: [1.0, 0.0, 0.0],
        };
        replicator
            .register_client(1, near_view, Some(24.0))
            .unwrap();
        let mut client = CausalClientReplicator::from_empty(1.0);

        // Queue one near event and one out-of-AOI event
        replicator.queue_command(PhysTalkCommand::InjectHeat {
            center: Vec3::new(1.0, 0.0, 1.0),
            radius_m: 2.0,
            delta_temp_c: 5.0,
            max_temp_c: 50.0,
        });
        replicator.queue_command(PhysTalkCommand::InjectHeat {
            center: Vec3::new(201.0, 0.0, 1.0),
            radius_m: 2.0,
            delta_temp_c: 5.0,
            max_temp_c: 50.0,
        });

        // Tick 1: Only Cluster A (16 cells) and near command replicate; Cluster B is culled!
        let w1 = replicator.replicate_tick_for_client(1, &server, 1).unwrap();
        assert_eq!(w1.cell_diff_count, 16);
        assert_eq!(w1.command_count, 1);
        client.receive_compressed_frame(&w1.wire_bytes).unwrap();
        let (t1, e1) = client.ack_tuple();
        replicator.acknowledge_client_epoch(1, t1, e1).unwrap();
        replicator.end_tick();
        assert_eq!(
            client.digest_fnv1a(),
            replicator.server_aoi_digest(1, &server).unwrap()
        );

        // Move client far away to Cluster B -> Cluster A is EVICTED and Cluster B ENTERS!
        let far_view = ReplicationCameraView {
            position: [202.0, 0.0, 2.0],
            forward: [1.0, 0.0, 0.0],
        };
        replicator
            .update_client_view(1, far_view, Some(24.0))
            .unwrap();
        let w2 = replicator.replicate_tick_for_client(1, &server, 2).unwrap();
        assert_eq!(w2.evicted_count, 1);
        assert_eq!(w2.cell_diff_count, 16);
        client.receive_compressed_frame(&w2.wire_bytes).unwrap();
        let (t2, e2) = client.ack_tuple();
        replicator.acknowledge_client_epoch(1, t2, e2).unwrap();
        replicator.end_tick();
        assert!(
            !client
                .field()
                .chunks
                .contains_key(&FieldChunkCoord { x: 0, y: 0, z: 0 })
        );
        assert_eq!(
            client.digest_fnv1a(),
            replicator.server_aoi_digest(1, &server).unwrap()
        );

        // Mutate Cluster A on server WHILE client is far away!
        server.apply_command(&PhysTalkCommand::CarveTrench {
            start: Vec3::new(0.0, 0.5, 1.5),
            end: Vec3::new(3.5, 0.5, 1.5),
            half_width_m: 1.5,
            depth_m: 0.4,
            looseness_boost: 0.5,
        });

        // Client returns to Cluster A -> Cluster B evicts, mutated Cluster A re-enters bit-exact!
        replicator
            .update_client_view(1, near_view, Some(24.0))
            .unwrap();
        let w3 = replicator.replicate_tick_for_client(1, &server, 3).unwrap();
        assert_eq!(w3.evicted_count, 1);
        let expected_aoi_cells: usize = server
            .chunks
            .iter()
            .filter(|(coord, _)| {
                chunk_intersects_sphere(**coord, server.cell_size_m, near_view.position, 24.0)
            })
            .map(|(_, chunk)| chunk.populated_count())
            .sum();
        assert!(expected_aoi_cells > 16);
        assert_eq!(w3.cell_diff_count, expected_aoi_cells);
        client.receive_compressed_frame(&w3.wire_bytes).unwrap();
        let (t3, e3) = client.ack_tuple();
        replicator.acknowledge_client_epoch(1, t3, e3).unwrap();
        replicator.end_tick();

        assert_eq!(
            client.digest_fnv1a(),
            replicator.server_aoi_digest(1, &server).unwrap()
        );
        // Expand AOI to cover both clusters -> full world digest matches server_field.digest_fnv1a()!
        replicator
            .update_client_view(1, near_view, Some(300.0))
            .unwrap();
        let w4 = replicator.replicate_tick_for_client(1, &server, 4).unwrap();
        client.receive_compressed_frame(&w4.wire_bytes).unwrap();
        assert_eq!(client.digest_fnv1a(), server.digest_fnv1a());
    }

    #[test]
    fn iris_budget_prioritizes_fov_chunks_and_starvation_boost_catches_up() {
        let mut server = WorldField::new(1.0);
        // 4 separate chunks around player: chunk in front (+Z) and 3 behind/distant
        let chunk_offsets = [(0, 0), (0, -32), (32, 0), (-32, 0)];
        for (ox, oz) in chunk_offsets {
            for x in 0..8 {
                for z in 0..8 {
                    let mut c = WorldFieldCell32::with_card(ResponseCardId::DryPineNeedles, 24.0);
                    c.set_active_tier(ActiveTier::Hz30);
                    server.set_cell(
                        FieldCellCoord {
                            x: ox + x,
                            y: 0,
                            z: oz + z,
                        },
                        c,
                    );
                }
            }
        }

        // Tight budget allows ~1-2 chunks per tick so IrisSpatialPrioritizer must schedule across ticks
        let cfg = CausalSyncConfig {
            max_bytes_per_tick: 280,
            default_aoi_radius_m: 120.0,
            ..Default::default()
        };
        let mut replicator = CausalNetReplicator::new(cfg);
        let view = ReplicationCameraView {
            position: [4.0, 0.0, 4.0],
            forward: [0.0, 0.0, 1.0],
        };
        replicator.register_client(1, view, Some(120.0)).unwrap();
        let mut client = CausalClientReplicator::from_empty(1.0);

        for tick in 1..=10u64 {
            let wire = replicator
                .replicate_tick_for_client(1, &server, tick)
                .unwrap();
            client.receive_compressed_frame(&wire.wire_bytes).unwrap();
            let (at, ae) = client.ack_tuple();
            replicator.acknowledge_client_epoch(1, at, ae).unwrap();
            replicator.end_tick();
            if client.digest_fnv1a() == server.digest_fnv1a() {
                break;
            }
        }

        assert_eq!(client.digest_fnv1a(), server.digest_fnv1a());
        assert!(replicator.stats().budget_deferred_chunks > 0);
    }

    fn make_large_benchmark_world() -> WorldField {
        // 16 x 1 x 16 = 256 chunks, each with 64 populated cells (16,384 total cells, ~2 MiB chunks).
        let mut field = WorldField::new(1.0);
        for cx in 0..16 {
            for cz in 0..16 {
                for lx in 0..8 {
                    for lz in 0..8 {
                        let card = if (cx + cz + lx + lz) % 2 == 0 {
                            ResponseCardId::DryTimber
                        } else {
                            ResponseCardId::Granite
                        };
                        let cell = WorldFieldCell32::with_card(card, 18.0 + (lx as f32) * 0.1);
                        field.set_cell(
                            FieldCellCoord {
                                x: cx * FIELD_CHUNK_X as i32 + lx,
                                y: 0,
                                z: cz * FIELD_CHUNK_Z as i32 + lz,
                            },
                            cell,
                        );
                    }
                }
            }
        }
        assert_eq!(field.chunks.len(), 256);
        assert_eq!(field.populated_cell_count(), 16_384);
        field
    }

    #[test]
    fn bench_causal_delta_sync_hot_paths() {
        use std::hint::black_box;
        use std::time::Instant;

        // 1. replicate_tick_for_client: 4 clients, 256 chunks, 2 sparse dirty chunks/tick
        let mut server = make_large_benchmark_world();
        let cfg = CausalSyncConfig {
            max_bytes_per_tick: 8_192,
            default_aoi_radius_m: 256.0,
            ..Default::default()
        };
        let mut rep = CausalNetReplicator::new(cfg);
        let view = ReplicationCameraView {
            position: [64.0, 0.0, 64.0],
            forward: [0.0, 0.0, 1.0],
        };
        for cid in 1..=4u64 {
            rep.register_client_with_baseline(cid, view, Some(256.0), server.clone())
                .unwrap();
        }
        // Prime repgraph tracking once
        rep.sync_chunks_with_repgraph(&server);
        rep.end_tick();

        let t0 = Instant::now();
        let mut acked_bytes = 0usize;
        for tick in 1..=20u64 {
            server.epoch = server.epoch.wrapping_add(1);
            // Mutate 2 sparse dirty chunks (4 cells total out of 16,384)
            for &(x, z) in &[(4, 4), (5, 4), (100, 100), (101, 100)] {
                let mut c = WorldFieldCell32::with_card(
                    ResponseCardId::DryTimber,
                    20.0 + tick as f32 * 0.5,
                );
                c.set_sim_epoch(server.epoch);
                server.set_cell(FieldCellCoord { x, y: 0, z }, c);
            }
            for cid in 1..=4u64 {
                let w = rep.replicate_tick_for_client(cid, &server, tick).unwrap();
                acked_bytes += w.wire_bytes.len();
                rep.acknowledge_client_epoch(cid, tick, w.target_epoch)
                    .unwrap();
            }
            rep.end_tick();
        }
        let rep_acked_elapsed = t0.elapsed();
        black_box(acked_bytes);

        // 2. replicate_tick_for_client unacked snapshot ring fill (64 ticks, 1 client, 256 chunks)
        let mut server_ring = make_large_benchmark_world();
        let mut rep_ring = CausalNetReplicator::new(cfg);
        rep_ring
            .register_client_with_baseline(1, view, Some(256.0), server_ring.clone())
            .unwrap();
        rep_ring.sync_chunks_with_repgraph(&server_ring);
        rep_ring.end_tick();

        let t1 = Instant::now();
        let mut ring_bytes = 0usize;
        for tick in 1..=64u64 {
            server_ring.epoch = server_ring.epoch.wrapping_add(1);
            let mut c =
                WorldFieldCell32::with_card(ResponseCardId::DryTimber, 22.0 + tick as f32 * 0.25);
            c.set_sim_epoch(server_ring.epoch);
            server_ring.set_cell(FieldCellCoord { x: 4, y: 0, z: 4 }, c);
            let w = rep_ring
                .replicate_tick_for_client(1, &server_ring, tick)
                .unwrap();
            ring_bytes += w.wire_bytes.len();
            rep_ring.end_tick();
        }
        let rep_ring_elapsed = t1.elapsed();
        black_box(ring_bytes);

        // 3. extract_chunk_diffs: 256-cell full chunk, all 256 cells modified (2 words changed)
        let coord = FieldChunkCoord { x: 0, y: 0, z: 0 };
        let mut base_chunk = FieldChunk3D::new(coord);
        let mut srv_chunk = FieldChunk3D::new(coord);
        for idx in 0..256 {
            let mut c0 = WorldFieldCell32::with_card(ResponseCardId::DryTimber, 20.0);
            c0.set_sim_epoch(1);
            let mut c1 =
                WorldFieldCell32::with_card(ResponseCardId::DryTimber, 21.0 + idx as f32 * 0.05);
            c1.set_sim_epoch(2);
            base_chunk.cells[idx] = c0;
            base_chunk.populated_mask[idx >> 6] |= 1_u64 << (idx & 63);
            srv_chunk.cells[idx] = c1;
            srv_chunk.populated_mask[idx >> 6] |= 1_u64 << (idx & 63);
        }
        let t2 = Instant::now();
        let mut total_diffs = 0usize;
        for _ in 0..500 {
            let d = extract_chunk_diffs(black_box(&srv_chunk), Some(black_box(&base_chunk)), coord);
            total_diffs += d.len();
            black_box(&d);
        }
        let extract_elapsed = t2.elapsed();
        assert_eq!(total_diffs, 500 * 256);

        // 4. server_aoi_digest: 256 chunks in AOI, 200 iterations
        let t3 = Instant::now();
        let mut digest_acc = 0u64;
        for _ in 0..200 {
            digest_acc ^= rep.server_aoi_digest(1, black_box(&server)).unwrap_or(0);
        }
        let digest_elapsed = t3.elapsed();
        black_box(digest_acc);

        eprintln!(
            "[bench] replicate_4clients_20ticks={:.3}ms ({:.2}us/client-tick) | \
             replicate_ring64={:.3}ms ({:.2}us/tick) | \
             extract_chunk_diffs_500x256={:.3}ms ({:.2}us/call) | \
             server_aoi_digest_200x256chunks={:.3}ms ({:.2}us/call)",
            rep_acked_elapsed.as_secs_f64() * 1e3,
            rep_acked_elapsed.as_secs_f64() * 1e6 / 80.0,
            rep_ring_elapsed.as_secs_f64() * 1e3,
            rep_ring_elapsed.as_secs_f64() * 1e6 / 64.0,
            extract_elapsed.as_secs_f64() * 1e3,
            extract_elapsed.as_secs_f64() * 1e6 / 500.0,
            digest_elapsed.as_secs_f64() * 1e3,
            digest_elapsed.as_secs_f64() * 1e6 / 200.0,
        );
    }

    fn reference_aoi_digest(
        server_field: &WorldField,
        view_pos: [f32; 3],
        aoi_radius_m: f32,
    ) -> u64 {
        let mut aoi_view = WorldField::new(server_field.cell_size_m);
        aoi_view.epoch = server_field.epoch;
        aoi_view.tick_count = server_field.tick_count;
        for (&coord, chunk) in &server_field.chunks {
            if chunk.populated_count() > 0
                && chunk_intersects_sphere(coord, server_field.cell_size_m, view_pos, aoi_radius_m)
            {
                aoi_view.chunks.insert(coord, chunk.clone());
            }
        }
        aoi_view.digest_fnv1a()
    }

    fn cow_to_world_field(cow: &CowWorldField) -> WorldField {
        let mut wf = WorldField::new(cow.cell_size_m);
        wf.epoch = cow.epoch;
        wf.tick_count = cow.tick_count;
        for (&coord, chunk) in cow.chunks.iter() {
            wf.chunks.insert(coord, (**chunk).clone());
        }
        wf
    }

    #[test]
    fn cow_dirty_chunk_isolation_and_arc_sharing() {
        let mut base = WorldField::new(1.0);
        for cx in 0..8 {
            let coord = FieldCellCoord {
                x: cx * FIELD_CHUNK_X as i32 + 1,
                y: 0,
                z: 1,
            };
            base.set_cell(
                coord,
                WorldFieldCell32::with_card(ResponseCardId::Granite, 15.0 + cx as f32),
            );
        }
        let orig_digest = base.digest_fnv1a();
        let cow_base = CowWorldField::from_world_field(base);

        // Two independent snapshots sharing cow_base's chunk map and Arc<FieldChunk3D> buffers.
        let mut snap1 = cow_base.clone();
        let mut snap2 = cow_base.clone();

        let c0 = FieldChunkCoord { x: 0, y: 0, z: 0 };
        let c1 = FieldChunkCoord { x: 1, y: 0, z: 0 };

        // Mutate chunk 0 in snap1 via Arc::make_mut.
        let mut c0_s1 = Arc::clone(snap1.chunks.get(&c0).unwrap());
        Arc::make_mut(&mut c0_s1).cells[FieldChunk3D::local_index(1, 0, 1)] =
            WorldFieldCell32::with_card(ResponseCardId::DryTimber, 120.0);
        Arc::make_mut(&mut snap1.chunks).insert(c0, c0_s1);

        // Mutate chunk 1 in snap2 via Arc::make_mut.
        let mut c1_s2 = Arc::clone(snap2.chunks.get(&c1).unwrap());
        Arc::make_mut(&mut c1_s2).cells[FieldChunk3D::local_index(1, 0, 1)] =
            WorldFieldCell32::with_card(ResponseCardId::PowderSnow, -12.0);
        Arc::make_mut(&mut snap2.chunks).insert(c1, c1_s2);

        // Base digest must be completely untouched.
        assert_eq!(cow_to_world_field(&cow_base).digest_fnv1a(), orig_digest);

        // Dirty chunks are isolated; untouched chunks remain pointer-shared.
        assert!(!Arc::ptr_eq(
            cow_base.chunks.get(&c0).unwrap(),
            snap1.chunks.get(&c0).unwrap()
        ));
        assert!(Arc::ptr_eq(
            cow_base.chunks.get(&c0).unwrap(),
            snap2.chunks.get(&c0).unwrap()
        ));
        assert!(!Arc::ptr_eq(
            cow_base.chunks.get(&c1).unwrap(),
            snap2.chunks.get(&c1).unwrap()
        ));
        assert!(Arc::ptr_eq(
            cow_base.chunks.get(&c1).unwrap(),
            snap1.chunks.get(&c1).unwrap()
        ));
        for cx in 2..8 {
            let coord = FieldChunkCoord { x: cx, y: 0, z: 0 };
            assert!(Arc::ptr_eq(
                cow_base.chunks.get(&coord).unwrap(),
                snap1.chunks.get(&coord).unwrap()
            ));
            assert!(Arc::ptr_eq(
                cow_base.chunks.get(&coord).unwrap(),
                snap2.chunks.get(&coord).unwrap()
            ));
        }
    }

    #[test]
    fn out_of_order_ack_and_wrong_epoch_ack_preserve_exact_baseline() {
        let mut f0 = WorldField::new(1.0);
        let ca = FieldCellCoord { x: 1, y: 0, z: 1 };
        let cb = FieldCellCoord { x: 17, y: 0, z: 1 };
        let cc = FieldCellCoord { x: 33, y: 0, z: 1 };
        f0.set_cell(
            ca,
            WorldFieldCell32::with_card(ResponseCardId::Granite, 10.0),
        );
        f0.set_cell(
            cb,
            WorldFieldCell32::with_card(ResponseCardId::Granite, 10.0),
        );
        f0.set_cell(
            cc,
            WorldFieldCell32::with_card(ResponseCardId::Granite, 10.0),
        );

        let mut rep = CausalNetReplicator::new(CausalSyncConfig::default());
        let view = ReplicationCameraView {
            position: [16.0, 0.0, 1.0],
            forward: [1.0, 0.0, 0.0],
        };
        rep.register_client_with_baseline(1, view, Some(128.0), f0.clone())
            .unwrap();

        // Snapshot 1: only ca mutated (epoch 1)
        let mut s1 = f0.clone();
        s1.epoch = 1;
        s1.set_cell(
            ca,
            WorldFieldCell32::with_card(ResponseCardId::DryTimber, 111.0),
        );
        let w1 = rep.replicate_tick_for_client(1, &s1, 1).unwrap();
        rep.end_tick();

        // Snapshot 2: only cb mutated relative to f0 (epoch 2)
        let mut s2 = f0.clone();
        s2.epoch = 2;
        s2.set_cell(
            cb,
            WorldFieldCell32::with_card(ResponseCardId::DryTimber, 222.0),
        );
        let w2 = rep.replicate_tick_for_client(1, &s2, 2).unwrap();
        rep.end_tick();

        // Snapshot 3: only cc mutated relative to f0 (epoch 3)
        let mut s3 = f0.clone();
        s3.epoch = 3;
        s3.set_cell(
            cc,
            WorldFieldCell32::with_card(ResponseCardId::DryTimber, 333.0),
        );
        let w3 = rep.replicate_tick_for_client(1, &s3, 3).unwrap();
        rep.end_tick();

        // Wrong epoch ACK must be rejected and leave state intact.
        assert!(
            !rep.acknowledge_client_epoch(1, 2, w2.target_epoch.wrapping_add(1))
                .unwrap()
        );
        assert_eq!(rep.clients.get(&1).unwrap().pending_snapshots.len(), 3);
        assert_eq!(rep.clients.get(&1).unwrap().acked_epoch, 0);

        // Out-of-order ACK for tick 2 drops tick 1 and retains tick 3 untouched.
        assert!(rep.acknowledge_client_epoch(1, 2, w2.target_epoch).unwrap());
        assert_eq!(
            cow_to_world_field(&rep.clients.get(&1).unwrap().acked_field).digest_fnv1a(),
            s2.digest_fnv1a()
        );
        // Tick 1 was pruned.
        assert!(!rep.acknowledge_client_epoch(1, 1, w1.target_epoch).unwrap());
        // Tick 3 still exists and its baseline must be f0 (NOT s2!), so applying it matches s3 exactly.
        assert!(rep.acknowledge_client_epoch(1, 3, w3.target_epoch).unwrap());
        assert_eq!(
            cow_to_world_field(&rep.clients.get(&1).unwrap().acked_field).digest_fnv1a(),
            s3.digest_fnv1a()
        );
        assert!(rep.clients.get(&1).unwrap().pending_snapshots.is_empty());
    }

    #[test]
    fn snapshot_ring_eviction_64_plus_and_dropped_packets() {
        let mut server = WorldField::new(1.0);
        for x in 0..8 {
            for z in 0..8 {
                server.set_cell(
                    FieldCellCoord { x, y: 0, z },
                    WorldFieldCell32::with_card(ResponseCardId::Granite, 14.0),
                );
            }
        }
        let mut rep = CausalNetReplicator::new(CausalSyncConfig::default());
        let view = ReplicationCameraView {
            position: [4.0, 0.0, 4.0],
            forward: [0.0, 0.0, 1.0],
        };
        rep.register_client(1, view, Some(64.0)).unwrap();
        let mut client = CausalClientReplicator::from_empty(1.0);

        // Emit 70 un-ACKed ticks (simulating severe packet loss / delayed ACKs).
        let mut last_wire = None;
        let mut tick7_epoch = 0u16;
        for tick in 1..=70u64 {
            server.epoch = server.epoch.wrapping_add(1);
            let mut c =
                WorldFieldCell32::with_card(ResponseCardId::DryTimber, 18.0 + tick as f32 * 0.5);
            c.set_sim_epoch(server.epoch);
            server.set_cell(FieldCellCoord { x: 2, y: 0, z: 2 }, c);
            let w = rep.replicate_tick_for_client(1, &server, tick).unwrap();
            if tick == 7 {
                tick7_epoch = w.target_epoch;
            }
            last_wire = Some(w);
            rep.end_tick();
        }

        // Ring buffer must cap strictly at 64 entries (ticks 7..=70).
        assert_eq!(rep.clients.get(&1).unwrap().pending_snapshots.len(), 64);
        for evicted_tick in 1..=6u64 {
            assert!(
                !rep.acknowledge_client_epoch(1, evicted_tick, evicted_tick as u16)
                    .unwrap()
            );
        }

        // Oldest surviving tick (7) is still valid and ACKable.
        assert!(rep.acknowledge_client_epoch(1, 7, tick7_epoch).unwrap());
        assert_eq!(rep.clients.get(&1).unwrap().pending_snapshots.len(), 63);

        // Newest packet (70) still leaps over dropped packets (base_epoch = 0) and reconstructs bit-exact.
        let w70 = last_wire.unwrap();
        assert_eq!(w70.base_epoch, 0);
        assert!(matches!(
            client.receive_compressed_frame(&w70.wire_bytes).unwrap(),
            CausalReceiveOutcome::Applied { tick: 70, .. }
        ));
        assert_eq!(client.digest_fnv1a(), server.digest_fnv1a());
        assert!(
            rep.acknowledge_client_epoch(1, 70, w70.target_epoch)
                .unwrap()
        );
        assert_eq!(
            cow_to_world_field(&rep.clients.get(&1).unwrap().acked_field).digest_fnv1a(),
            server.digest_fnv1a()
        );
    }

    #[test]
    fn clean_chunk_epoch_only_bump_updates_baseline_without_diffs() {
        let mut server = WorldField::new(1.0);
        let coord = FieldCellCoord { x: 2, y: 0, z: 2 };
        let chunk_coord = FieldChunkCoord { x: 0, y: 0, z: 0 };
        let mut cell = WorldFieldCell32::with_card(ResponseCardId::Granite, 18.0);
        cell.set_sim_epoch(1);
        server.epoch = 1;
        server.set_cell(coord, cell);

        let mut rep = CausalNetReplicator::new(CausalSyncConfig::default());
        let view = ReplicationCameraView {
            position: [2.0, 0.0, 2.0],
            forward: [0.0, 0.0, 1.0],
        };
        rep.register_client_with_baseline(1, view, Some(64.0), server.clone())
            .unwrap();

        // Bump chunk.last_touched_epoch with NO cell payload changes.
        server.epoch = 5;
        server.chunks.get_mut(&chunk_coord).unwrap().last_touched_epoch = 5;

        let w1 = rep.replicate_tick_for_client(1, &server, 1).unwrap();
        assert_eq!(w1.cell_diff_count, 0);
        rep.end_tick();

        // Before ACK, baseline chunk still sees epoch 1.
        assert_eq!(
            rep.clients
                .get(&1)
                .unwrap()
                .acked_field
                .chunks
                .get(&chunk_coord)
                .unwrap()
                .last_touched_epoch,
            1
        );
        // After ACK, baseline chunk updates to epoch 5 so subsequent ticks don't rescan.
        assert!(rep.acknowledge_client_epoch(1, 1, w1.target_epoch).unwrap());
        assert_eq!(
            rep.clients
                .get(&1)
                .unwrap()
                .acked_field
                .chunks
                .get(&chunk_coord)
                .unwrap()
                .last_touched_epoch,
            5
        );
    }

    #[test]
    fn server_aoi_digest_bit_exact_parity_across_layouts() {
        let mut server = WorldField::new(1.5);
        server.epoch = 37;
        for &(x, y, z, card, temp) in &[
            (-20, 0, -15, ResponseCardId::PowderSnow, -6.0),
            (-2, 1, 3, ResponseCardId::WetBasalt, 11.0),
            (0, 0, 0, ResponseCardId::DryTimber, 24.0),
            (15, 2, 12, ResponseCardId::Granite, 19.0),
            (180, 0, -90, ResponseCardId::CharredWood, 55.0),
        ] {
            server.set_cell(
                FieldCellCoord { x, y, z },
                WorldFieldCell32::with_card(card, temp),
            );
        }

        let cases = [
            ([0.0, 0.0, 0.0], 20.0),    // partial AOI around origin + negative chunk
            ([500.0, 0.0, 500.0], 5.0), // empty AOI
            ([0.0, 0.0, 0.0], 1000.0),  // full AOI
            ([-25.0, 0.0, -20.0], 18.0), // negative quadrant only
        ];
        for (i, (pos, radius)) in cases.into_iter().enumerate() {
            let mut rep = CausalNetReplicator::new(CausalSyncConfig::default());
            let view = ReplicationCameraView {
                position: pos,
                forward: [0.0, 0.0, 1.0],
            };
            rep.register_client(i as u64 + 1, view, Some(radius))
                .unwrap();
            assert_eq!(
                rep.server_aoi_digest(i as u64 + 1, &server),
                Some(reference_aoi_digest(&server, pos, radius)),
                "AOI digest mismatch for case {i}"
            );
        }
        // Unknown client returns None.
        let rep = CausalNetReplicator::new(CausalSyncConfig::default());
        assert_eq!(rep.server_aoi_digest(999, &server), None);
    }

    #[test]
    fn extract_chunk_diffs_inline_word_masks_parity() {
        let coord = FieldChunkCoord { x: -1, y: 0, z: 2 };
        let mut base = FieldChunk3D::new(coord);
        let mut srv = FieldChunk3D::new(coord);

        // Cell 0: unchanged
        let idx0 = FieldChunk3D::local_index(0, 0, 0);
        let c0 = WorldFieldCell32::with_card(ResponseCardId::Granite, 12.0);
        base.cells[idx0] = c0;
        mark_chunk_populated(&mut base, idx0);
        srv.cells[idx0] = c0;
        mark_chunk_populated(&mut srv, idx0);

        // Cell 1: newly populated (baseline unpopulated -> 0xFF, 8 words)
        let idx1 = FieldChunk3D::local_index(1, 0, 0);
        let c1 = WorldFieldCell32::with_card(ResponseCardId::DryTimber, 33.0);
        srv.cells[idx1] = c1;
        mark_chunk_populated(&mut srv, idx1);

        // Cell 2: single word changed (word 7 -> 0x80)
        let idx2 = FieldChunk3D::local_index(2, 0, 0);
        let mut c2_base = WorldFieldCell32::with_card(ResponseCardId::PowderSnow, -4.0);
        c2_base.set_sim_epoch(1);
        let mut c2_srv = c2_base;
        c2_srv.set_sim_epoch(9);
        base.cells[idx2] = c2_base;
        mark_chunk_populated(&mut base, idx2);
        srv.cells[idx2] = c2_srv;
        mark_chunk_populated(&mut srv, idx2);

        // Cell 3: alternating words changed (0x55 = bits 0,2,4,6)
        let idx3 = FieldChunk3D::local_index(3, 0, 0);
        let c3_base = WorldFieldCell32 {
            temp_moist_liq_comp_fp16: [1, 2],
            fuel_char_loose_rut_fp16: [3, 4],
            water_depth_flow_fp16: [5, 6],
            response_semantic_ids: 7,
            flags_epoch: 8,
        };
        let c3_srv = WorldFieldCell32 {
            temp_moist_liq_comp_fp16: [11, 2],
            fuel_char_loose_rut_fp16: [13, 4],
            water_depth_flow_fp16: [15, 6],
            response_semantic_ids: 17,
            flags_epoch: 8,
        };
        base.cells[idx3] = c3_base;
        mark_chunk_populated(&mut base, idx3);
        srv.cells[idx3] = c3_srv;
        mark_chunk_populated(&mut srv, idx3);

        // Cell 4: complementary alternating words changed (0xAA = bits 1,3,5,7)
        let idx4 = FieldChunk3D::local_index(4, 0, 0);
        let c4_srv = WorldFieldCell32 {
            temp_moist_liq_comp_fp16: [1, 22],
            fuel_char_loose_rut_fp16: [3, 24],
            water_depth_flow_fp16: [5, 26],
            response_semantic_ids: 7,
            flags_epoch: 28,
        };
        base.cells[idx4] = c3_base;
        mark_chunk_populated(&mut base, idx4);
        srv.cells[idx4] = c4_srv;
        mark_chunk_populated(&mut srv, idx4);

        let diffs = extract_chunk_diffs(&srv, Some(&base), coord);
        assert_eq!(diffs.len(), 4);

        assert_eq!(diffs[0].word_mask, 0xFF);
        assert_eq!(diffs[0].word_len, 8);
        assert_eq!(diffs[0].to_compact().words, cell_to_words(&c1).to_vec());

        assert_eq!(diffs[1].word_mask, 0x80);
        assert_eq!(diffs[1].word_len, 1);
        assert_eq!(diffs[1].to_compact().words, vec![c2_srv.flags_epoch]);

        assert_eq!(diffs[2].word_mask, 0x55);
        assert_eq!(diffs[2].word_len, 4);
        assert_eq!(diffs[2].to_compact().words, vec![11, 13, 15, 17]);

        assert_eq!(diffs[3].word_mask, 0xAA);
        assert_eq!(diffs[3].word_len, 4);
        assert_eq!(diffs[3].to_compact().words, vec![22, 24, 26, 28]);

        // Unpopulated baseline -> all 5 populated cells emitted with 0xFF mask.
        let full = extract_chunk_diffs(&srv, None, coord);
        assert_eq!(full.len(), 5);
        assert!(full.iter().all(|d| d.word_mask == 0xFF && d.word_len == 8));
    }
}
