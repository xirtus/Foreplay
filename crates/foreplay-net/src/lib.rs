//! Compact replay-frame streaming (`skate2-rust-port` desync-proof lobby model),
//! lockstep netcode, zero-panic binary serialization, jitter buffer interpolation,
//! and zero-port-forwarding invite relay + spatial interest filtering.

#![forbid(unsafe_code)]

pub mod causal_delta_sync;
pub mod godot_multiplayer;
pub mod harbor_match;
pub mod iris_quantized;
pub mod relay;
pub mod repgraph_netprediction;
pub mod shard_handoff;
pub mod survival_server;
pub mod udp_transport;

pub use causal_delta_sync::*;

pub use godot_multiplayer::{
    MAX_RPC_ARGS, MAX_SYNC_PROPERTIES, MultiplayerError, MultiplayerSpawner,
    MultiplayerSynchronizer, NetObjectId, PropertyQuantization, ReplicatedPropertyConfig,
    ReplicationMode, RpcConfig, RpcDelivery, RpcMode, RpcObjectEntry, RpcPacket, RpcRouter,
    RpcTransferMode, RpcValidator, SERVER_PEER_ID, SceneMultiplayer, SceneReplicationConfig,
    SpawnLifecycleHook, SpawnableSceneEntry, SpawnedNetEntity, SpawnerEvent, SyncApplyReceipt,
    SyncTransmission, TARGET_PEER_BROADCAST, VisibilityFilter,
};
pub use iris_quantized::*;
pub use relay::{
    BitsetIndexIter, BitsetSpatialInterest, BitsetVisibilityDelta, ChunkCoord, INVITE_CODE_LEN,
    InviteRelayDirectory, RelayEnvelope, RelayError, RelaySession, SpatialInterestFilter,
    VisibilityDelta,
};
pub use repgraph_netprediction::*;
pub use survival_server::{
    SURVIVAL_FLAG_ENTERED, SURVIVAL_FLAG_PROJECTILE, SurvivalServerConfig, SurvivalTickReceipt,
    SurvivalTickServer,
};
pub use udp_transport::{
    UdpConnectionStatus, UdpMultiplayerPeer, UdpPeerEvent, UdpPeerRole, UdpPeerStats,
    UdpPollSummary, UdpReceivedPacket, UdpScenePollReport, UdpTransportConfig, UdpTransportError,
    call_and_send_rpc,
};

use foreplay_ir::NodeId;
use std::collections::{BTreeMap, VecDeque};
use std::fmt;

/// Maximum simultaneous player limit in a classic lobby session.
pub const MAX_PLAYERS: usize = 8;
/// Maximum simultaneous player limit in a 1,000 Hz survival server session.
pub const MAX_SURVIVAL_PLAYERS: usize = 2048;
/// Maximum message history in the lobby chat ring.
pub const MAX_CHAT_MESSAGES: usize = 64;
/// Fixed wire size in bytes of [`CompactReplayFrameV2`].
pub const COMPACT_FRAME_V2_BYTES: usize = 18;
/// Quantization step in meters for [`CompactReplayFrameV2::pos_delta_q16`] (2 mm -> ±65.534 m).
pub const POS_DELTA_Q16_SCALE: f32 = 0.002;
/// Quantization step in m/s for 10-bit signed velocity components (±127.75 m/s).
pub const VEL_Q10_SCALE: f32 = 0.25;

/// Compact per-entity state/replay frame streamed across jittery links without global sim desync.
#[derive(Clone, PartialEq, Debug)]
pub struct CompactReplayFrame {
    pub tick: u64,
    pub entity: NodeId,
    pub position: [f32; 3],
    pub rotation_quat: [f32; 4],
    pub linear_velocity: [f32; 3],
}

/// Errors occurring during binary replay frame wire decoding or lobby operations.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum ReplayNetError {
    BufferTooShort,
    InvalidMagic,
    UnsupportedVersion(u16),
    InvalidNodeGeneration,
    NonFiniteFloat,
    InvalidRotationQuaternion,
}

impl fmt::Display for ReplayNetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BufferTooShort => write!(f, "Wire buffer too short for replay frame"),
            Self::InvalidMagic => write!(f, "Invalid replay frame header magic"),
            Self::UnsupportedVersion(v) => write!(f, "Unsupported replay protocol version: {v}"),
            Self::InvalidNodeGeneration => write!(f, "NodeId generation must be non-zero"),
            Self::NonFiniteFloat => {
                write!(f, "Replay frame rejected non-finite float (NaN or Inf)")
            }
            Self::InvalidRotationQuaternion => {
                write!(f, "Replay quaternion is degenerate or zero-length")
            }
        }
    }
}

impl std::error::Error for ReplayNetError {}

impl CompactReplayFrame {
    /// Zero-panic binary wire encoding:
    /// Magic (4B) + Version (2B) + Tick (8B) + NodeIndex (4B) + NodeGen (4B) + Pos (12B) + Quat (16B) + Vel (12B) = 62 Bytes.
    #[must_use]
    pub fn encode_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(62);
        // Magic
        bytes.extend_from_slice(b"FPRF");
        // Version 1 LE
        bytes.extend_from_slice(&1u16.to_le_bytes());
        // Tick LE
        bytes.extend_from_slice(&self.tick.to_le_bytes());
        // Entity NodeId
        bytes.extend_from_slice(&self.entity.index.to_le_bytes());
        bytes.extend_from_slice(&self.entity.generation.get().to_le_bytes());
        // Position
        for c in self.position {
            bytes.extend_from_slice(&c.to_le_bytes());
        }
        // Rotation Quaternion
        for c in self.rotation_quat {
            bytes.extend_from_slice(&c.to_le_bytes());
        }
        // Linear Velocity
        for c in self.linear_velocity {
            bytes.extend_from_slice(&c.to_le_bytes());
        }
        bytes
    }

    /// Zero-panic binary wire decoding with endian safety, non-zero generation validation,
    /// and strict rejection of NaN / Inf coordinates.
    pub fn decode_bytes(bytes: &[u8]) -> Result<Self, ReplayNetError> {
        if bytes.len() < 62 {
            return Err(ReplayNetError::BufferTooShort);
        }

        if &bytes[0..4] != b"FPRF" {
            return Err(ReplayNetError::InvalidMagic);
        }

        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != 1 {
            return Err(ReplayNetError::UnsupportedVersion(version));
        }

        let tick = u64::from_le_bytes([
            bytes[6], bytes[7], bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13],
        ]);

        let node_index = u32::from_le_bytes([bytes[14], bytes[15], bytes[16], bytes[17]]);
        let node_gen = u32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]);
        let entity =
            NodeId::new(node_index, node_gen).ok_or(ReplayNetError::InvalidNodeGeneration)?;

        let mut offset = 22;
        let mut read_f32 = || {
            let f = f32::from_le_bytes([
                bytes[offset],
                bytes[offset + 1],
                bytes[offset + 2],
                bytes[offset + 3],
            ]);
            offset += 4;
            if f.is_finite() {
                Ok(f)
            } else {
                Err(ReplayNetError::NonFiniteFloat)
            }
        };

        let pos = [read_f32()?, read_f32()?, read_f32()?];
        let quat = [read_f32()?, read_f32()?, read_f32()?, read_f32()?];
        let vel = [read_f32()?, read_f32()?, read_f32()?];

        let quat_len_sq =
            quat[0] * quat[0] + quat[1] * quat[1] + quat[2] * quat[2] + quat[3] * quat[3];
        if quat_len_sq <= 1e-7 {
            return Err(ReplayNetError::InvalidRotationQuaternion);
        }

        Ok(Self {
            tick,
            entity,
            position: pos,
            rotation_quat: quat,
            linear_velocity: vel,
        })
    }
}

/// Pack a signed 10-bit integer in `-511..=511` into the low 10 bits of a `u32`.
#[inline]
fn pack_i10(val: i32) -> u32 {
    (val.clamp(-511, 511) as u32) & 0x3FF
}

/// Unpack a signed 10-bit two's-complement integer from the low 10 bits of a `u32`.
#[inline]
const fn unpack_i10(bits: u32) -> i32 {
    let raw = (bits & 0x3FF) as i32;
    if raw >= 512 { raw - 1024 } else { raw }
}

/// 18-byte bitpacked delta wire frame for 1,000 Hz high-concurrency survival replication.
///
/// Wire layout (18 bytes, little-endian, zero heap allocation):
/// - `peer_slot: u16` (2 B): supports up to [`MAX_SURVIVAL_PLAYERS`] (2,048) players / entities.
/// - `pos_delta_q16: [i16; 3]` (6 B): 2 mm quantized delta from cell/anchor origin (±65.534 m).
/// - `vel_q12_packed: u32` (4 B): 3 × 10-bit signed quantized velocity (`±127.75 m/s` at `0.25 m/s` step)
///   in bits `0..30`, plus 2-bit largest-quaternion-component index (`0..=3`) in bits `30..32`.
/// - `quat_smallest3_packed: u32` (4 B): 3 × 10-bit signed quantized smallest-3 unit quaternion
///   components (`[-1/sqrt(2), +1/sqrt(2)]`) in bits `0..30`, plus 2 flag bits in bits `30..32`.
/// - `tick_seq: u16` (2 B): wrapping 16-bit tick sequence number.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct CompactReplayFrameV2 {
    pub peer_slot: u16,
    pub pos_delta_q16: [i16; 3],
    pub vel_q12_packed: u32,
    pub quat_smallest3_packed: u32,
    pub tick_seq: u16,
}

impl CompactReplayFrameV2 {
    /// Quantizes floating-point entity state into an 18-byte [`CompactReplayFrameV2`].
    ///
    /// Rejects non-finite (`NaN`/`Inf`) coordinates or degenerate/zero-length quaternions.
    pub fn from_state(
        peer_slot: u16,
        tick_seq: u16,
        pos_delta: [f32; 3],
        linear_velocity: [f32; 3],
        rotation_quat: [f32; 4],
        flags: u8,
    ) -> Result<Self, ReplayNetError> {
        if !pos_delta.iter().all(|c| c.is_finite())
            || !linear_velocity.iter().all(|c| c.is_finite())
            || !rotation_quat.iter().all(|c| c.is_finite())
        {
            return Err(ReplayNetError::NonFiniteFloat);
        }

        let len_sq = rotation_quat[0] * rotation_quat[0]
            + rotation_quat[1] * rotation_quat[1]
            + rotation_quat[2] * rotation_quat[2]
            + rotation_quat[3] * rotation_quat[3];
        if len_sq <= 1e-7 {
            return Err(ReplayNetError::InvalidRotationQuaternion);
        }
        let inv_len = 1.0 / len_sq.sqrt();
        let mut q = [
            rotation_quat[0] * inv_len,
            rotation_quat[1] * inv_len,
            rotation_quat[2] * inv_len,
            rotation_quat[3] * inv_len,
        ];

        // Smallest-3 quaternion encoding: find largest |q[i]| and ensure q[largest] >= 0.
        let mut largest_idx: usize = 0;
        let mut largest_abs = q[0].abs();
        for (i, &c) in q.iter().enumerate().skip(1) {
            let a = c.abs();
            if a > largest_abs {
                largest_abs = a;
                largest_idx = i;
            }
        }
        if q[largest_idx] < 0.0 {
            for c in &mut q {
                *c = -*c;
            }
        }

        let mut smallest = [0.0f32; 3];
        let mut s_idx = 0;
        for (i, &c) in q.iter().enumerate() {
            if i != largest_idx {
                smallest[s_idx] = c;
                s_idx += 1;
            }
        }

        let quat_scale = std::f32::consts::SQRT_2 * 511.0;
        let q0 = pack_i10((smallest[0] * quat_scale).round() as i32);
        let q1 = pack_i10((smallest[1] * quat_scale).round() as i32);
        let q2 = pack_i10((smallest[2] * quat_scale).round() as i32);
        let flag_bits = u32::from(flags & 0x03) << 30;
        let quat_smallest3_packed = q0 | (q1 << 10) | (q2 << 20) | flag_bits;

        let inv_pos_scale = 1.0 / POS_DELTA_Q16_SCALE;
        let pos_delta_q16 = [
            (pos_delta[0] * inv_pos_scale)
                .round()
                .clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16,
            (pos_delta[1] * inv_pos_scale)
                .round()
                .clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16,
            (pos_delta[2] * inv_pos_scale)
                .round()
                .clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16,
        ];

        let inv_vel_scale = 1.0 / VEL_Q10_SCALE;
        let vx = pack_i10((linear_velocity[0] * inv_vel_scale).round() as i32);
        let vy = pack_i10((linear_velocity[1] * inv_vel_scale).round() as i32);
        let vz = pack_i10((linear_velocity[2] * inv_vel_scale).round() as i32);
        let vel_q12_packed = vx | (vy << 10) | (vz << 20) | ((largest_idx as u32 & 0x03) << 30);

        Ok(Self {
            peer_slot,
            pos_delta_q16,
            vel_q12_packed,
            quat_smallest3_packed,
            tick_seq,
        })
    }

    /// Encodes this frame into a fixed 18-byte array with **zero heap allocation**.
    #[inline]
    pub fn encode_into(&self, out: &mut [u8; COMPACT_FRAME_V2_BYTES]) {
        out[0..2].copy_from_slice(&self.peer_slot.to_le_bytes());
        out[2..4].copy_from_slice(&self.pos_delta_q16[0].to_le_bytes());
        out[4..6].copy_from_slice(&self.pos_delta_q16[1].to_le_bytes());
        out[6..8].copy_from_slice(&self.pos_delta_q16[2].to_le_bytes());
        out[8..12].copy_from_slice(&self.vel_q12_packed.to_le_bytes());
        out[12..16].copy_from_slice(&self.quat_smallest3_packed.to_le_bytes());
        out[16..18].copy_from_slice(&self.tick_seq.to_le_bytes());
    }

    /// Zero-panic wire decoder. Returns `Err(ReplayNetError::BufferTooShort)` if `buf.len() < 18`.
    #[inline]
    pub fn decode_bytes(buf: &[u8]) -> Result<Self, ReplayNetError> {
        if buf.len() < COMPACT_FRAME_V2_BYTES {
            return Err(ReplayNetError::BufferTooShort);
        }
        Ok(Self {
            peer_slot: u16::from_le_bytes([buf[0], buf[1]]),
            pos_delta_q16: [
                i16::from_le_bytes([buf[2], buf[3]]),
                i16::from_le_bytes([buf[4], buf[5]]),
                i16::from_le_bytes([buf[6], buf[7]]),
            ],
            vel_q12_packed: u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]),
            quat_smallest3_packed: u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]),
            tick_seq: u16::from_le_bytes([buf[16], buf[17]]),
        })
    }

    /// Reconstructs the 3D position delta in meters from the 2 mm quantized fields.
    #[inline]
    #[must_use]
    pub fn position_delta(&self) -> [f32; 3] {
        [
            f32::from(self.pos_delta_q16[0]) * POS_DELTA_Q16_SCALE,
            f32::from(self.pos_delta_q16[1]) * POS_DELTA_Q16_SCALE,
            f32::from(self.pos_delta_q16[2]) * POS_DELTA_Q16_SCALE,
        ]
    }

    /// Reconstructs the 3D linear velocity in m/s from the packed 10-bit components.
    #[inline]
    #[must_use]
    pub fn linear_velocity(&self) -> [f32; 3] {
        let vx = unpack_i10(self.vel_q12_packed) as f32 * VEL_Q10_SCALE;
        let vy = unpack_i10(self.vel_q12_packed >> 10) as f32 * VEL_Q10_SCALE;
        let vz = unpack_i10(self.vel_q12_packed >> 20) as f32 * VEL_Q10_SCALE;
        [vx, vy, vz]
    }

    /// Index (`0..=3`) of the omitted largest quaternion component.
    #[inline]
    #[must_use]
    pub const fn largest_quat_index(&self) -> u8 {
        ((self.vel_q12_packed >> 30) & 0x03) as u8
    }

    /// 2-bit entity/frame flags stored in the upper 2 bits of `quat_smallest3_packed`.
    #[inline]
    #[must_use]
    pub const fn flags(&self) -> u8 {
        ((self.quat_smallest3_packed >> 30) & 0x03) as u8
    }

    /// Reconstructs the normalized unit quaternion `[x, y, z, w]` from smallest-3 packing.
    #[inline]
    #[must_use]
    pub fn rotation_quat(&self) -> [f32; 4] {
        let inv_scale = std::f32::consts::FRAC_1_SQRT_2 / 511.0;
        let c0 = unpack_i10(self.quat_smallest3_packed) as f32 * inv_scale;
        let c1 = unpack_i10(self.quat_smallest3_packed >> 10) as f32 * inv_scale;
        let c2 = unpack_i10(self.quat_smallest3_packed >> 20) as f32 * inv_scale;
        let sum_sq = c0 * c0 + c1 * c1 + c2 * c2;
        let largest = (1.0 - sum_sq).max(0.0).sqrt();

        let raw = match self.largest_quat_index() {
            0 => [largest, c0, c1, c2],
            1 => [c0, largest, c1, c2],
            2 => [c0, c1, largest, c2],
            _ => [c0, c1, c2, largest],
        };
        normalize4(raw)
    }
}

/// Jitter buffer storing recent `CompactReplayFrame` snapshots per entity,
/// performing smooth position Lerp and normalized Quaternion Slerp across packet loss.
#[derive(Clone, Debug, Default)]
pub struct ReplayInterpolationBuffer {
    history: BTreeMap<NodeId, Vec<CompactReplayFrame>>,
    max_history_frames: usize,
}

impl ReplayInterpolationBuffer {
    /// Create a replay buffer retaining up to `max_history_frames` per entity.
    #[must_use]
    pub fn new(max_history_frames: usize) -> Self {
        Self {
            history: BTreeMap::new(),
            max_history_frames: max_history_frames.max(4),
        }
    }

    /// Record an incoming replay frame, keeping frames ordered by tick.
    pub fn push_frame(&mut self, frame: CompactReplayFrame) {
        let entry = self.history.entry(frame.entity).or_default();
        if let Some(pos) = entry.iter().position(|f| f.tick == frame.tick) {
            entry[pos] = frame;
        } else {
            let idx = entry
                .binary_search_by_key(&frame.tick, |f| f.tick)
                .unwrap_or_else(|i| i);
            entry.insert(idx, frame);
        }

        if entry.len() > self.max_history_frames {
            entry.remove(0);
        }
    }

    /// Sample interpolated entity state at a continuous floating-point render tick.
    ///
    /// Performs linear position/velocity interpolation and spherical quaternion slerp.
    /// Bridges packet drops and tick jitter smoothly.
    #[must_use]
    pub fn sample_at_tick(&self, entity: NodeId, render_tick: f64) -> Option<CompactReplayFrame> {
        if !render_tick.is_finite() {
            return None;
        }
        let frames = self.history.get(&entity)?;
        if frames.is_empty() {
            return None;
        }

        if frames.len() == 1 || render_tick <= frames[0].tick as f64 {
            return Some(frames[0].clone());
        }

        if render_tick >= frames[frames.len() - 1].tick as f64 {
            return Some(frames[frames.len() - 1].clone());
        }

        // Find surrounding interval
        let mut idx = 0;
        while idx + 1 < frames.len() && (frames[idx + 1].tick as f64) < render_tick {
            idx += 1;
        }

        let f0 = &frames[idx];
        let f1 = &frames[idx + 1];

        let dt = (f1.tick - f0.tick) as f64;
        let t = if dt > 0.0 {
            ((render_tick - f0.tick as f64) / dt).clamp(0.0, 1.0) as f32
        } else {
            0.0
        };

        let pos = [
            f0.position[0] + (f1.position[0] - f0.position[0]) * t,
            f0.position[1] + (f1.position[1] - f0.position[1]) * t,
            f0.position[2] + (f1.position[2] - f0.position[2]) * t,
        ];

        let vel = [
            f0.linear_velocity[0] + (f1.linear_velocity[0] - f0.linear_velocity[0]) * t,
            f0.linear_velocity[1] + (f1.linear_velocity[1] - f0.linear_velocity[1]) * t,
            f0.linear_velocity[2] + (f1.linear_velocity[2] - f0.linear_velocity[2]) * t,
        ];

        let quat = slerp4(f0.rotation_quat, f1.rotation_quat, t);

        Some(CompactReplayFrame {
            tick: render_tick.round() as u64,
            entity,
            position: pos,
            rotation_quat: quat,
            linear_velocity: vel,
        })
    }

    /// Prune all frames older than `min_tick`.
    pub fn prune_older_than(&mut self, min_tick: u64) {
        for frames in self.history.values_mut() {
            frames.retain(|f| f.tick >= min_tick);
        }
    }
}

/// Deterministic frame-indexed input ring with rollback and resimulation hooks.
#[derive(Clone, Debug)]
pub struct DeterministicLockstepBuffer<I> {
    inputs: BTreeMap<u64, BTreeMap<u8, I>>,
    confirmed_tick: u64,
    current_tick: u64,
    max_history: usize,
}

impl<I: Clone + fmt::Debug> DeterministicLockstepBuffer<I> {
    /// Create a lockstep buffer with given max history ticks.
    #[must_use]
    pub fn new(max_history: usize) -> Self {
        Self {
            inputs: BTreeMap::new(),
            confirmed_tick: 0,
            current_tick: 0,
            max_history: max_history.max(32),
        }
    }

    /// Record a player's input command for a frame tick.
    pub fn record_input(&mut self, tick: u64, player_id: u8, input: I) {
        self.inputs
            .entry(tick)
            .or_default()
            .insert(player_id, input);

        if let Some(cutoff) = self.confirmed_tick.checked_sub(self.max_history as u64) {
            self.inputs.retain(|&t, _| t >= cutoff);
        }
    }

    /// Read recorded input for a player at a specific tick.
    #[must_use]
    pub fn get_input(&self, tick: u64, player_id: u8) -> Option<&I> {
        self.inputs.get(&tick).and_then(|m| m.get(&player_id))
    }

    /// Check if all expected players have submitted inputs for a tick.
    #[must_use]
    pub fn is_tick_complete(&self, tick: u64, expected_players: &[u8]) -> bool {
        if let Some(tick_inputs) = self.inputs.get(&tick) {
            expected_players
                .iter()
                .all(|id| tick_inputs.contains_key(id))
        } else {
            false
        }
    }

    /// Try to advance the confirmed tick as far as possible.
    pub fn advance_confirmed_tick(&mut self, expected_players: &[u8]) -> Option<u64> {
        let mut next = self.confirmed_tick + 1;
        let mut advanced = false;
        while self.is_tick_complete(next, expected_players) {
            self.confirmed_tick = next;
            next += 1;
            advanced = true;
        }
        if advanced {
            Some(self.confirmed_tick)
        } else {
            None
        }
    }

    /// Check whether a received input tick is in the past relative to current speculative tick,
    /// indicating that simulation must roll back to `received_tick`.
    #[must_use]
    pub const fn rollback_target(&self, received_tick: u64) -> Option<u64> {
        if received_tick < self.current_tick {
            Some(received_tick)
        } else {
            None
        }
    }

    #[must_use]
    pub const fn confirmed_tick(&self) -> u64 {
        self.confirmed_tick
    }

    #[must_use]
    pub const fn current_tick(&self) -> u64 {
        self.current_tick
    }

    pub fn advance_current_tick(&mut self) {
        self.current_tick += 1;
    }

    pub fn set_current_tick(&mut self, tick: u64) {
        self.current_tick = tick;
    }
}

/// Normalized spherical linear quaternion interpolation.
fn slerp4(q0: [f32; 4], mut q1: [f32; 4], t: f32) -> [f32; 4] {
    let mut dot = q0[0] * q1[0] + q0[1] * q1[1] + q0[2] * q1[2] + q0[3] * q1[3];
    if dot < 0.0 {
        q1[0] = -q1[0];
        q1[1] = -q1[1];
        q1[2] = -q1[2];
        q1[3] = -q1[3];
        dot = -dot;
    }

    if dot > 0.9995 {
        let out = [
            q0[0] + (q1[0] - q0[0]) * t,
            q0[1] + (q1[1] - q0[1]) * t,
            q0[2] + (q1[2] - q0[2]) * t,
            q0[3] + (q1[3] - q0[3]) * t,
        ];
        normalize4(out)
    } else {
        let theta = dot.clamp(-1.0, 1.0).acos();
        let sin_theta = theta.sin();
        let w0 = ((1.0 - t) * theta).sin() / sin_theta;
        let w1 = (t * theta).sin() / sin_theta;
        let out = [
            q0[0] * w0 + q1[0] * w1,
            q0[1] * w0 + q1[1] * w1,
            q0[2] * w0 + q1[2] * w1,
            q0[3] * w0 + q1[3] * w1,
        ];
        normalize4(out)
    }
}

fn normalize4(q: [f32; 4]) -> [f32; 4] {
    let len_sq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if len_sq > 1e-8 {
        let inv = 1.0 / len_sq.sqrt();
        [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

/// Participation role of a connected client in the lobby.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PlayerRole {
    ActiveSkater,
    SpectatorGhost,
}

/// Connected lobby player metadata.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct LobbyPlayer {
    pub peer_id: u8,
    pub username: String,
    pub role: PlayerRole,
    pub ping_ms: u32,
}

/// Chat ring entry.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ChatMessage {
    pub sender_id: u8,
    pub sender_name: String,
    pub text: String,
    pub timestamp_ms: u64,
}

/// Headless server match lifecycle state.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LobbyState {
    WaitingForPlayers,
    Warmup { ticks_remaining: u32 },
    MatchInProgress { tick: u64 },
    MatchOver { winner_peer_id: Option<u8> },
}

/// Multiplayer session manager for up to 8 players with spectator ghosts,
/// chat ring buffer, and dedicated headless `--server` tick state machine.
#[derive(Debug)]
pub struct LobbySession {
    pub server_name: String,
    pub tick_rate_hz: u32,
    players: Vec<LobbyPlayer>,
    chat_ring: VecDeque<ChatMessage>,
    state: LobbyState,
}

impl LobbySession {
    /// Create a new lobby session.
    #[must_use]
    pub fn new(server_name: String, tick_rate_hz: u32) -> Self {
        Self {
            server_name,
            tick_rate_hz: tick_rate_hz.max(1),
            players: Vec::new(),
            chat_ring: VecDeque::with_capacity(MAX_CHAT_MESSAGES),
            state: LobbyState::WaitingForPlayers,
        }
    }

    /// Add a player to the session (up to `MAX_PLAYERS = 8`).
    pub fn add_player(&mut self, username: String, role: PlayerRole) -> Result<u8, &'static str> {
        if self.players.len() >= MAX_PLAYERS {
            return Err("Lobby is full (maximum 8 players)");
        }

        // Find lowest free peer_id
        let mut id = 0u8;
        while self.players.iter().any(|p| p.peer_id == id) {
            id += 1;
        }

        self.players.push(LobbyPlayer {
            peer_id: id,
            username,
            role,
            ping_ms: 0,
        });

        Ok(id)
    }

    /// Remove a player by peer ID.
    pub fn remove_player(&mut self, peer_id: u8) -> bool {
        let len_before = self.players.len();
        self.players.retain(|p| p.peer_id != peer_id);
        self.players.len() < len_before
    }

    /// Update player role (e.g. switch to SpectatorGhost).
    pub fn set_player_role(&mut self, peer_id: u8, role: PlayerRole) -> bool {
        if let Some(p) = self.players.iter_mut().find(|p| p.peer_id == peer_id) {
            p.role = role;
            true
        } else {
            false
        }
    }

    /// Number of active skaters (non-spectators).
    #[must_use]
    pub fn active_skater_count(&self) -> usize {
        self.players
            .iter()
            .filter(|p| p.role == PlayerRole::ActiveSkater)
            .count()
    }

    /// Total connected players and spectators.
    #[must_use]
    pub fn total_players(&self) -> usize {
        self.players.len()
    }

    /// Broadcast a chat message to the lobby ring buffer.
    pub fn send_chat(&mut self, sender_id: u8, text: String, timestamp_ms: u64) -> bool {
        let sender_name = match self.players.iter().find(|p| p.peer_id == sender_id) {
            Some(p) => p.username.clone(),
            None => return false,
        };

        if self.chat_ring.len() >= MAX_CHAT_MESSAGES {
            self.chat_ring.pop_front();
        }

        self.chat_ring.push_back(ChatMessage {
            sender_id,
            sender_name,
            text,
            timestamp_ms,
        });

        true
    }

    /// Access chat history.
    #[must_use]
    pub fn chat_messages(&self) -> &VecDeque<ChatMessage> {
        &self.chat_ring
    }

    /// Current server lifecycle state.
    #[must_use]
    pub const fn state(&self) -> LobbyState {
        self.state
    }

    /// Advance server tick state machine.
    pub fn tick(&mut self) {
        match self.state {
            LobbyState::WaitingForPlayers => {
                if self.active_skater_count() >= 2 {
                    self.state = LobbyState::Warmup {
                        ticks_remaining: self.tick_rate_hz * 3, // 3-second warmup
                    };
                }
            }
            LobbyState::Warmup { ticks_remaining } => {
                if ticks_remaining <= 1 {
                    self.state = LobbyState::MatchInProgress { tick: 0 };
                } else {
                    self.state = LobbyState::Warmup {
                        ticks_remaining: ticks_remaining - 1,
                    };
                }
            }
            LobbyState::MatchInProgress { tick } => {
                self.state = LobbyState::MatchInProgress { tick: tick + 1 };
            }
            LobbyState::MatchOver { .. } => {}
        }
    }

    /// Forcefully conclude the match and declare a winner.
    pub fn finish_match(&mut self, winner_peer_id: Option<u8>) {
        self.state = LobbyState::MatchOver { winner_peer_id };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_frame_binary_roundtrip() {
        let frame = CompactReplayFrame {
            tick: 1337,
            entity: NodeId::new(42, 3).unwrap(),
            position: [1.25, -2.5, 3.75],
            rotation_quat: [
                0.0,
                std::f32::consts::FRAC_1_SQRT_2,
                0.0,
                std::f32::consts::FRAC_1_SQRT_2,
            ],
            linear_velocity: [10.0, 0.0, -5.0],
        };

        let encoded = frame.encode_bytes();
        assert_eq!(encoded.len(), 62);

        let decoded = CompactReplayFrame::decode_bytes(&encoded).expect("decode succeeds");
        assert_eq!(decoded.tick, frame.tick);
        assert_eq!(decoded.entity, frame.entity);
        assert_eq!(decoded.position, frame.position);
        assert_eq!(decoded.rotation_quat, frame.rotation_quat);
        assert_eq!(decoded.linear_velocity, frame.linear_velocity);
    }

    #[test]
    fn replay_frame_nan_and_degenerate_rejection() {
        let mut frame = CompactReplayFrame {
            tick: 1,
            entity: NodeId::new(1, 1).unwrap(),
            position: [f32::NAN, 0.0, 0.0],
            rotation_quat: [0.0, 0.0, 0.0, 1.0],
            linear_velocity: [0.0, 0.0, 0.0],
        };

        let encoded = frame.encode_bytes();
        assert_eq!(
            CompactReplayFrame::decode_bytes(&encoded),
            Err(ReplayNetError::NonFiniteFloat)
        );

        // Zero-length quaternion
        frame.position = [0.0, 0.0, 0.0];
        frame.rotation_quat = [0.0, 0.0, 0.0, 0.0];
        let enc2 = frame.encode_bytes();
        assert_eq!(
            CompactReplayFrame::decode_bytes(&enc2),
            Err(ReplayNetError::InvalidRotationQuaternion)
        );
    }

    #[test]
    fn jitter_buffer_interpolation_and_packet_loss() {
        let mut buffer = ReplayInterpolationBuffer::new(32);
        let id = NodeId::new(10, 1).unwrap();

        // Frame at tick 10: position (0, 0, 0), quat identity
        buffer.push_frame(CompactReplayFrame {
            tick: 10,
            entity: id,
            position: [0.0, 0.0, 0.0],
            rotation_quat: [0.0, 0.0, 0.0, 1.0],
            linear_velocity: [10.0, 0.0, 0.0],
        });

        // Frame at tick 20 (packet loss across ticks 11..19!): position (10, 0, 0)
        buffer.push_frame(CompactReplayFrame {
            tick: 20,
            entity: id,
            position: [10.0, 0.0, 0.0],
            rotation_quat: [0.0, 0.0, 0.0, 1.0],
            linear_velocity: [10.0, 0.0, 0.0],
        });

        // Sample at halfway tick 15.0
        let sample = buffer
            .sample_at_tick(id, 15.0)
            .expect("interpolated sample");
        assert_eq!(sample.tick, 15);
        assert!((sample.position[0] - 5.0).abs() < 1e-4);
        assert!((sample.position[1] - 0.0).abs() < 1e-4);
        assert!((sample.linear_velocity[0] - 10.0).abs() < 1e-4);
    }

    #[test]
    fn lobby_session_lifecycle_and_spectator() {
        let mut lobby = LobbySession::new("SanVanelonaPark".into(), 60);
        assert_eq!(lobby.state(), LobbyState::WaitingForPlayers);

        let p1 = lobby
            .add_player("SkaterOne".into(), PlayerRole::ActiveSkater)
            .unwrap();
        let _p2 = lobby
            .add_player("SkaterTwo".into(), PlayerRole::ActiveSkater)
            .unwrap();
        let p3 = lobby
            .add_player("GhostCam".into(), PlayerRole::SpectatorGhost)
            .unwrap();

        assert_eq!(lobby.total_players(), 3);
        assert_eq!(lobby.active_skater_count(), 2);

        // Chat ring
        assert!(lobby.send_chat(p1, "Kickflip the gap!".into(), 1000));
        assert_eq!(lobby.chat_messages().len(), 1);
        assert_eq!(lobby.chat_messages()[0].sender_name, "SkaterOne");

        // Tick: with 2 active skaters, transitions to Warmup
        lobby.tick();
        assert!(matches!(lobby.state(), LobbyState::Warmup { .. }));

        // Removing a player
        assert!(lobby.remove_player(p3));
        assert_eq!(lobby.total_players(), 2);
    }

    #[test]
    fn deterministic_lockstep_buffer_advance_and_rollback() {
        let mut buffer: DeterministicLockstepBuffer<String> = DeterministicLockstepBuffer::new(64);
        buffer.set_current_tick(10);

        // Record inputs for tick 1
        buffer.record_input(1, 0, "jump".into());
        buffer.record_input(1, 1, "crouch".into());

        assert!(buffer.is_tick_complete(1, &[0, 1]));
        assert_eq!(buffer.advance_confirmed_tick(&[0, 1]), Some(1));
        assert_eq!(buffer.confirmed_tick(), 1);

        // Tick 2 only has player 0
        buffer.record_input(2, 0, "ollie".into());
        assert!(!buffer.is_tick_complete(2, &[0, 1]));
        assert_eq!(buffer.advance_confirmed_tick(&[0, 1]), None);

        // Late packet for tick 5 while current speculative tick is 10
        assert_eq!(buffer.rollback_target(5), Some(5));
        // Future packet does not trigger rollback
        assert_eq!(buffer.rollback_target(12), None);
    }

    #[test]
    fn compact_replay_frame_v2_roundtrip_all_four_quat_axes() {
        // Test rotations whose largest component is each of x (0), y (1), z (2), w (3),
        // including negative largest component (double-cover sign flip).
        let test_quats: [[f32; 4]; 5] = [
            [0.85, 0.25, -0.30, 0.35],  // largest = x (0)
            [-0.20, -0.90, 0.25, 0.29], // largest = y (1), negative sign
            [0.15, -0.25, 0.92, -0.26], // largest = z (2)
            [0.10, -0.20, 0.30, 0.93],  // largest = w (3)
            [0.0, 0.0, 0.0, -1.0],      // negative identity
        ];

        let mut wire = [0u8; COMPACT_FRAME_V2_BYTES];
        for (i, &raw_q) in test_quats.iter().enumerate() {
            let expected_q = normalize4(raw_q);
            let pos = [12.346, -45.678, 0.124];
            let vel = [-42.5, 18.25, 100.0];
            let flags = (i as u8) & 0x03;

            let frame = CompactReplayFrameV2::from_state(
                1024 + i as u16,
                60_000 + i as u16,
                pos,
                vel,
                raw_q,
                flags,
            )
            .expect("valid v2 state");

            frame.encode_into(&mut wire);
            assert_eq!(wire.len(), 18);

            let decoded = CompactReplayFrameV2::decode_bytes(&wire).expect("decode v2");
            assert_eq!(decoded, frame);
            assert_eq!(decoded.peer_slot, 1024 + i as u16);
            assert_eq!(decoded.tick_seq, 60_000 + i as u16);
            assert_eq!(decoded.flags(), flags);

            // Position delta accuracy within 1 LSB (2 mm)
            let dec_pos = decoded.position_delta();
            for axis in 0..3 {
                assert!(
                    (dec_pos[axis] - pos[axis]).abs() <= POS_DELTA_Q16_SCALE,
                    "pos axis {axis} drift: {} vs {}",
                    dec_pos[axis],
                    pos[axis]
                );
            }

            // Velocity accuracy within 1 LSB (0.25 m/s)
            let dec_vel = decoded.linear_velocity();
            for axis in 0..3 {
                assert!(
                    (dec_vel[axis] - vel[axis]).abs() <= VEL_Q10_SCALE,
                    "vel axis {axis} drift: {} vs {}",
                    dec_vel[axis],
                    vel[axis]
                );
            }

            // Quaternion angular equivalence (|dot(q, q_dec)| close to 1.0, < 0.15 deg error)
            let dec_q = decoded.rotation_quat();
            let dot = (expected_q[0] * dec_q[0]
                + expected_q[1] * dec_q[1]
                + expected_q[2] * dec_q[2]
                + expected_q[3] * dec_q[3])
                .abs();
            assert!(
                dot > 0.99999,
                "quat case {i} dot={dot} expected={expected_q:?} got={dec_q:?}"
            );
        }
    }

    #[test]
    fn compact_replay_frame_v2_rejects_short_buffers_and_non_finite() {
        // Zero-panic short buffer rejection for every length 0..18
        for len in 0..COMPACT_FRAME_V2_BYTES {
            let short = vec![0u8; len];
            assert_eq!(
                CompactReplayFrameV2::decode_bytes(&short),
                Err(ReplayNetError::BufferTooShort)
            );
        }

        // Reject NaN/Inf in position, velocity, or quaternion
        assert_eq!(
            CompactReplayFrameV2::from_state(
                0,
                1,
                [f32::NAN, 0.0, 0.0],
                [0.0; 3],
                [0.0, 0.0, 0.0, 1.0],
                0
            ),
            Err(ReplayNetError::NonFiniteFloat)
        );
        assert_eq!(
            CompactReplayFrameV2::from_state(
                0,
                1,
                [0.0; 3],
                [0.0, f32::INFINITY, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                0
            ),
            Err(ReplayNetError::NonFiniteFloat)
        );
        assert_eq!(
            CompactReplayFrameV2::from_state(
                0,
                1,
                [0.0; 3],
                [0.0; 3],
                [0.0, 0.0, 0.0, f32::NEG_INFINITY],
                0
            ),
            Err(ReplayNetError::NonFiniteFloat)
        );

        // Reject zero-length quaternion
        assert_eq!(
            CompactReplayFrameV2::from_state(0, 1, [0.0; 3], [0.0; 3], [0.0; 4], 0),
            Err(ReplayNetError::InvalidRotationQuaternion)
        );
    }

    #[test]
    fn replay_interpolation_buffer_rejects_non_finite_render_tick() {
        let mut buf = ReplayInterpolationBuffer::new(8);
        let entity = NodeId::new(1, 1).unwrap();
        buf.push_frame(CompactReplayFrame {
            tick: 1,
            entity,
            position: [0.0, 0.0, 0.0],
            rotation_quat: [0.0, 0.0, 0.0, 1.0],
            linear_velocity: [1.0, 0.0, 0.0],
        });
        buf.push_frame(CompactReplayFrame {
            tick: 3,
            entity,
            position: [2.0, 0.0, 0.0],
            rotation_quat: [0.0, 0.0, 0.0, 1.0],
            linear_velocity: [1.0, 0.0, 0.0],
        });
        assert!(buf.sample_at_tick(entity, f64::NAN).is_none());
        assert!(buf.sample_at_tick(entity, f64::INFINITY).is_none());
        assert!(buf.sample_at_tick(entity, f64::NEG_INFINITY).is_none());
        assert!(buf.sample_at_tick(entity, 2.0).is_some());
    }
}
