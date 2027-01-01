// SPDX-License-Identifier: MPL-2.0
//! Godot 4 Parity High-Level Multiplayer (`SceneMultiplayer`, `RpcRouter`, `MultiplayerSynchronizer`, `MultiplayerSpawner`).
//!
//! Clean-room `MPL-2.0` Rust netcode mirroring Godot's `modules/multiplayer/` architecture
//! (`SceneMultiplayer`, `SceneRPCInterface`, `SceneReplicationInterface`, `MultiplayerSynchronizer`,
//! and `MultiplayerSpawner`) while improving wire efficiency and determinism:
//! - **`@rpc` Config & Authority Router (`RpcRouter`, `RpcConfig`, `RpcMode`, `RpcTransferMode`):**
//!   Enforces `AnyPeer` / `Authority` / `Disabled` permissions, `call_local`, channel + transfer mode
//!   metadata, peer routing (`0` = broadcast, `>0` = direct peer, `<0` = broadcast excluding `-peer`),
//!   anti-spoofing sender checks, payload ceiling enforcement, and pluggable validation hooks.
//! - **`MultiplayerSynchronizer` (`SceneReplicationConfig`, `ReplicationMode`):**
//!   Bitpacked property bitmask delta encoding over scratch bit-packers / [`BitPackReader`] and
//!   48-bit smallest-three quaternion packing from `crate::iris_quantized`, honoring
//!   `replication_interval` (`Always`), `delta_interval` (`OnChange`), deadband quantization-aware
//!   diffing, rollback-safe snapshot restore, and per-peer visibility filtering with catchup resync.
//! - **`MultiplayerSpawner`:**
//!   Allowlisted scene spawning, deterministic monotonic [`NetObjectId`] allocation, custom
//!   spawn/despawn lifecycle hooks, and atomic late-joiner catchup snapshots filtered per peer.
//!
//! Mirrors `SceneMultiplayer` (`modules/multiplayer/scene_multiplayer.cpp`),
//! `SceneRPCInterface` (`modules/multiplayer/scene_rpc_interface.cpp`),
//! `SceneReplicationInterface` (`modules/multiplayer/scene_replication_interface.cpp`),
//! `MultiplayerSynchronizer` (`modules/multiplayer/multiplayer_synchronizer.cpp`), and
//! `MultiplayerSpawner` (`modules/multiplayer/multiplayer_spawner.cpp`).

use crate::iris_quantized::{
    BitPackReader, IrisNetError, pack_quat_smallest_three_48, unpack_quat_smallest_three_48,
};
use foreplay_ir::IrValue;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::sync::Arc;

/// Canonical Godot server peer ID (`MultiplayerPeer::TARGET_PEER_SERVER = 1`).
pub const SERVER_PEER_ID: i32 = 1;

/// Broadcast target peer ID (`MultiplayerPeer::TARGET_PEER_BROADCAST = 0`).
pub const TARGET_PEER_BROADCAST: i32 = 0;

/// Maximum synchronized properties per [`MultiplayerSynchronizer`] (`u64` bitmask width).
pub const MAX_SYNC_PROPERTIES: usize = 64;

/// Maximum arguments permitted in a single `@rpc` invocation.
pub const MAX_RPC_ARGS: usize = 16;

/// Maximum nested container depth permitted when decoding [`IrValue`] payloads.
const MAX_VARIANT_DEPTH: usize = 8;

/// Maximum length in bytes for encoded strings / node paths inside multiplayer packets.
const MAX_WIRE_STRING_BYTES: usize = 4096;

/// Maximum entities permitted in a single decoded late-joiner snapshot.
const MAX_SNAPSHOT_ENTITIES: usize = 65_536;

/// Maximum initial properties permitted per entity in a decoded late-joiner snapshot.
const MAX_SPAWN_PROPS: usize = 256;

/// Minimum wire bit size of one encoded [`IrValue`] (4-bit tag).
const MIN_IR_VALUE_BITS: usize = 4;

/// Minimum wire bit size of one encoded late-joiner entity record
/// (64-bit object_id + 10-bit scene_path len + 10-bit spawn_path len + 32-bit authority
/// + 4-bit IrValue tag + 10-bit prop_count).
const MIN_SNAPSHOT_ENTITY_BITS: usize = 130;

/// Minimum wire bit size of one encoded initial property entry (10-bit name len + 4-bit IrValue tag).
const MIN_SNAPSHOT_PROPERTY_BITS: usize = 14;

/// Deterministic network object identifier allocated by [`MultiplayerSpawner`].
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct NetObjectId(pub u64);

/// Errors emitted by [`RpcRouter`], [`MultiplayerSynchronizer`], [`MultiplayerSpawner`],
/// and [`SceneMultiplayer`].
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum MultiplayerError {
    PeerNotConnected(i32),
    InvalidPeerId(i32),
    UnknownObject(NetObjectId),
    UnknownRpcMethod {
        object: NetObjectId,
        method: String,
    },
    RpcDisabled {
        object: NetObjectId,
        method: String,
    },
    UnauthorizedRpc {
        sender_peer: i32,
        required_authority: i32,
        method: String,
    },
    UnauthorizedReplication {
        sender_peer: i32,
        authority_peer: i32,
        object: NetObjectId,
    },
    UnauthorizedSpawn {
        sender_peer: i32,
        authority_peer: i32,
    },
    ValidationFailed(String),
    PayloadTooLarge {
        size: usize,
        max: usize,
    },
    TooManyArguments {
        count: usize,
        max: usize,
    },
    TooManyProperties {
        max: usize,
    },
    PropertyNotFound(String),
    SceneNotAllowlisted(String),
    SpawnLimitReached {
        limit: usize,
    },
    EntityAlreadySpawned(NetObjectId),
    EntityNotFound(NetObjectId),
    NoRollbackSnapshot(u64),
    CodecError(IrisNetError),
    InvalidPacket(String),
}

impl fmt::Display for MultiplayerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PeerNotConnected(p) => write!(f, "peer {p} is not connected"),
            Self::InvalidPeerId(p) => write!(f, "invalid peer id {p}"),
            Self::UnknownObject(id) => write!(f, "unknown network object {id:?}"),
            Self::UnknownRpcMethod { object, method } => {
                write!(f, "unknown RPC method '{method}' on {object:?}")
            }
            Self::RpcDisabled { object, method } => {
                write!(f, "RPC method '{method}' is disabled on {object:?}")
            }
            Self::UnauthorizedRpc {
                sender_peer,
                required_authority,
                method,
            } => write!(
                f,
                "peer {sender_peer} lacks authority {required_authority} for RPC '{method}'"
            ),
            Self::UnauthorizedReplication {
                sender_peer,
                authority_peer,
                object,
            } => write!(
                f,
                "peer {sender_peer} lacks replication authority {authority_peer} for {object:?}"
            ),
            Self::UnauthorizedSpawn {
                sender_peer,
                authority_peer,
            } => write!(
                f,
                "peer {sender_peer} lacks spawn authority {authority_peer}"
            ),
            Self::ValidationFailed(msg) => write!(f, "validation failed: {msg}"),
            Self::PayloadTooLarge { size, max } => {
                write!(f, "packet payload {size} bytes exceeds ceiling {max} bytes")
            }
            Self::TooManyArguments { count, max } => {
                write!(f, "RPC argument count {count} exceeds max {max}")
            }
            Self::TooManyProperties { max } => {
                write!(f, "synchronizer property limit {max} exceeded")
            }
            Self::PropertyNotFound(name) => write!(f, "synchronized property '{name}' not found"),
            Self::SceneNotAllowlisted(path) => {
                write!(f, "scene '{path}' is not on MultiplayerSpawner allowlist")
            }
            Self::SpawnLimitReached { limit } => {
                write!(f, "MultiplayerSpawner limit {limit} reached")
            }
            Self::EntityAlreadySpawned(id) => write!(f, "network entity {id:?} already spawned"),
            Self::EntityNotFound(id) => write!(f, "network entity {id:?} not found"),
            Self::NoRollbackSnapshot(tick) => {
                write!(f, "no rollback snapshot recorded for tick {tick}")
            }
            Self::CodecError(e) => write!(f, "wire codec error: {e}"),
            Self::InvalidPacket(msg) => write!(f, "invalid multiplayer packet: {msg}"),
        }
    }
}

impl std::error::Error for MultiplayerError {}

impl From<IrisNetError> for MultiplayerError {
    fn from(value: IrisNetError) -> Self {
        Self::CodecError(value)
    }
}

// ---------------------------------------------------------------------------
// Bitpacked Variant & Property Quantization Codec (Scratch Buffer BitPacker)
// ---------------------------------------------------------------------------

/// Reusable LSB-first bit packer writing into a caller-owned `Vec<u8>` scratch buffer.
///
/// Wire format is bit-exact with `iris_quantized::BitPackWriter` / [`BitPackReader`].
struct ScratchBitWriter<'a> {
    buf: &'a mut Vec<u8>,
    bit_pos: usize,
}

impl<'a> ScratchBitWriter<'a> {
    #[inline]
    fn new(buf: &'a mut Vec<u8>) -> Self {
        buf.clear();
        Self { buf, bit_pos: 0 }
    }

    #[inline]
    fn write_bits(&mut self, val: u32, bit_count: u8) -> Result<(), MultiplayerError> {
        if bit_count == 0 || bit_count > 32 {
            return Err(MultiplayerError::CodecError(IrisNetError::InvalidBitCount(
                bit_count,
            )));
        }
        let mut remaining = usize::from(bit_count);
        let mut shift = 0usize;
        while remaining > 0 {
            let byte_idx = self.bit_pos >> 3;
            if byte_idx >= self.buf.len() {
                self.buf.push(0);
            }
            let bit_in_byte = self.bit_pos & 7;
            let avail = 8 - bit_in_byte;
            let take = remaining.min(avail);
            let mask = if take == 8 { 0xFF } else { (1u32 << take) - 1 };
            let bits = ((val >> shift) & mask) as u8;
            self.buf[byte_idx] |= bits << bit_in_byte;
            self.bit_pos += take;
            shift += take;
            remaining -= take;
        }
        Ok(())
    }

    #[inline]
    fn write_bool(&mut self, val: bool) -> Result<(), MultiplayerError> {
        self.write_bits(u32::from(val), 1)
    }

    #[inline]
    fn write_signed_bits(&mut self, val: i32, bit_count: u8) -> Result<(), MultiplayerError> {
        self.write_bits(val as u32, bit_count)
    }

    #[inline]
    fn write_compact_u32(&mut self, val: u32) -> Result<(), MultiplayerError> {
        if val <= 0xFF {
            self.write_bits(0, 2)?;
            self.write_bits(val, 8)
        } else if val <= 0xFFFF {
            self.write_bits(1, 2)?;
            self.write_bits(val, 16)
        } else if val <= 0xFF_FFFF {
            self.write_bits(2, 2)?;
            self.write_bits(val, 24)
        } else {
            self.write_bits(3, 2)?;
            self.write_bits(val, 32)
        }
    }
}

#[inline]
fn write_magic_version(
    w: &mut ScratchBitWriter<'_>,
    magic: [u8; 4],
    version: u8,
) -> Result<(), MultiplayerError> {
    for b in magic {
        w.write_bits(u32::from(b), 8)?;
    }
    w.write_bits(u32::from(version), 8)
}

fn read_magic_version(
    r: &mut BitPackReader<'_>,
    expected_magic: [u8; 4],
    expected_version: u8,
    bad_magic_msg: &str,
    version_prefix: &str,
) -> Result<(), MultiplayerError> {
    let magic = [
        r.read_bits(8)? as u8,
        r.read_bits(8)? as u8,
        r.read_bits(8)? as u8,
        r.read_bits(8)? as u8,
    ];
    if magic != expected_magic {
        return Err(MultiplayerError::InvalidPacket(bad_magic_msg.into()));
    }
    let version = r.read_bits(8)? as u8;
    if version != expected_version {
        return Err(MultiplayerError::InvalidPacket(format!(
            "{version_prefix} {version}"
        )));
    }
    Ok(())
}

fn write_string_bits(w: &mut ScratchBitWriter<'_>, s: &str) -> Result<(), MultiplayerError> {
    let bytes = s.as_bytes();
    if bytes.len() > MAX_WIRE_STRING_BYTES {
        return Err(MultiplayerError::PayloadTooLarge {
            size: bytes.len(),
            max: MAX_WIRE_STRING_BYTES,
        });
    }
    w.write_compact_u32(bytes.len() as u32)?;
    for &b in bytes {
        w.write_bits(u32::from(b), 8)?;
    }
    Ok(())
}

fn read_string_bits(r: &mut BitPackReader<'_>) -> Result<String, MultiplayerError> {
    let len = r.read_compact_u32()? as usize;
    if len > MAX_WIRE_STRING_BYTES {
        return Err(MultiplayerError::PayloadTooLarge {
            size: len,
            max: MAX_WIRE_STRING_BYTES,
        });
    }
    if len.saturating_mul(8) > r.bits_remaining() {
        return Err(MultiplayerError::CodecError(
            IrisNetError::UnexpectedEndOfStream,
        ));
    }
    let mut bytes = Vec::with_capacity(len);
    for _ in 0..len {
        bytes.push(r.read_bits(8)? as u8);
    }
    String::from_utf8(bytes).map_err(|_| MultiplayerError::InvalidPacket("invalid UTF-8".into()))
}

fn write_f32_bits(w: &mut ScratchBitWriter<'_>, val: f32) -> Result<(), MultiplayerError> {
    if !val.is_finite() {
        return Err(MultiplayerError::CodecError(IrisNetError::NonFiniteFloat));
    }
    w.write_bits(val.to_bits(), 32)?;
    Ok(())
}

fn read_f32_bits(r: &mut BitPackReader<'_>) -> Result<f32, MultiplayerError> {
    let val = f32::from_bits(r.read_bits(32)?);
    if !val.is_finite() {
        return Err(MultiplayerError::CodecError(IrisNetError::NonFiniteFloat));
    }
    Ok(val)
}

fn write_u64_bits(w: &mut ScratchBitWriter<'_>, val: u64) -> Result<(), MultiplayerError> {
    w.write_bits(val as u32, 32)?;
    w.write_bits((val >> 32) as u32, 32)?;
    Ok(())
}

fn read_u64_bits(r: &mut BitPackReader<'_>) -> Result<u64, MultiplayerError> {
    let lo = u64::from(r.read_bits(32)?);
    let hi = u64::from(r.read_bits(32)?);
    Ok(lo | (hi << 32))
}

/// Bitpacked lossless encoder for [`IrValue`] (Godot `Variant` equivalent).
fn encode_ir_value(w: &mut ScratchBitWriter<'_>, val: &IrValue) -> Result<(), MultiplayerError> {
    match val {
        IrValue::Nil => w.write_bits(0, 4)?,
        IrValue::Bool(b) => {
            w.write_bits(1, 4)?;
            w.write_bool(*b)?;
        }
        IrValue::I64(v) => {
            w.write_bits(2, 4)?;
            write_u64_bits(w, *v as u64)?;
        }
        IrValue::F64(v) => {
            if !v.is_finite() {
                return Err(MultiplayerError::CodecError(IrisNetError::NonFiniteFloat));
            }
            w.write_bits(3, 4)?;
            write_u64_bits(w, v.to_bits())?;
        }
        IrValue::String(s) => {
            w.write_bits(4, 4)?;
            write_string_bits(w, s)?;
        }
        IrValue::Vec2(v) => {
            w.write_bits(5, 4)?;
            write_f32_bits(w, v[0])?;
            write_f32_bits(w, v[1])?;
        }
        IrValue::Vec3(v) => {
            w.write_bits(6, 4)?;
            write_f32_bits(w, v[0])?;
            write_f32_bits(w, v[1])?;
            write_f32_bits(w, v[2])?;
        }
        IrValue::Quat(q) => {
            w.write_bits(7, 4)?;
            for &c in q {
                write_f32_bits(w, c)?;
            }
        }
        IrValue::Color(c) => {
            w.write_bits(8, 4)?;
            for &ch in c {
                write_f32_bits(w, ch)?;
            }
        }
        IrValue::NodePath(p) => {
            w.write_bits(9, 4)?;
            write_string_bits(w, p)?;
        }
        IrValue::ResourcePath(p) => {
            w.write_bits(10, 4)?;
            write_string_bits(w, p)?;
        }
        IrValue::Array(items) => {
            if items.len() > 256 {
                return Err(MultiplayerError::PayloadTooLarge {
                    size: items.len(),
                    max: 256,
                });
            }
            w.write_bits(11, 4)?;
            w.write_compact_u32(items.len() as u32)?;
            for item in items {
                encode_ir_value(w, item)?;
            }
        }
        IrValue::Map(map) => {
            if map.len() > 256 {
                return Err(MultiplayerError::PayloadTooLarge {
                    size: map.len(),
                    max: 256,
                });
            }
            w.write_bits(12, 4)?;
            w.write_compact_u32(map.len() as u32)?;
            for (k, v) in map {
                write_string_bits(w, k)?;
                encode_ir_value(w, v)?;
            }
        }
    }
    Ok(())
}

fn decode_ir_value(r: &mut BitPackReader<'_>, depth: usize) -> Result<IrValue, MultiplayerError> {
    if depth > MAX_VARIANT_DEPTH {
        return Err(MultiplayerError::InvalidPacket(
            "variant nesting depth exceeded".into(),
        ));
    }
    let tag = r.read_bits(4)?;
    match tag {
        0 => Ok(IrValue::Nil),
        1 => Ok(IrValue::Bool(r.read_bool()?)),
        2 => Ok(IrValue::I64(read_u64_bits(r)? as i64)),
        3 => {
            let v = f64::from_bits(read_u64_bits(r)?);
            if !v.is_finite() {
                return Err(MultiplayerError::CodecError(IrisNetError::NonFiniteFloat));
            }
            Ok(IrValue::F64(v))
        }
        4 => Ok(IrValue::String(read_string_bits(r)?)),
        5 => Ok(IrValue::Vec2([read_f32_bits(r)?, read_f32_bits(r)?])),
        6 => Ok(IrValue::Vec3([
            read_f32_bits(r)?,
            read_f32_bits(r)?,
            read_f32_bits(r)?,
        ])),
        7 => Ok(IrValue::Quat([
            read_f32_bits(r)?,
            read_f32_bits(r)?,
            read_f32_bits(r)?,
            read_f32_bits(r)?,
        ])),
        8 => Ok(IrValue::Color([
            read_f32_bits(r)?,
            read_f32_bits(r)?,
            read_f32_bits(r)?,
            read_f32_bits(r)?,
        ])),
        9 => Ok(IrValue::NodePath(read_string_bits(r)?)),
        10 => Ok(IrValue::ResourcePath(read_string_bits(r)?)),
        11 => {
            let len = r.read_compact_u32()? as usize;
            if len > 256 {
                return Err(MultiplayerError::PayloadTooLarge {
                    size: len,
                    max: 256,
                });
            }
            let max_by_bits = r.bits_remaining() / MIN_IR_VALUE_BITS;
            if len > max_by_bits {
                return Err(MultiplayerError::CodecError(
                    IrisNetError::UnexpectedEndOfStream,
                ));
            }
            let mut out = Vec::with_capacity(len.min(max_by_bits));
            for _ in 0..len {
                out.push(decode_ir_value(r, depth + 1)?);
            }
            Ok(IrValue::Array(out))
        }
        12 => {
            let len = r.read_compact_u32()? as usize;
            if len > 256 {
                return Err(MultiplayerError::PayloadTooLarge {
                    size: len,
                    max: 256,
                });
            }
            if len > r.bits_remaining() / MIN_SNAPSHOT_PROPERTY_BITS {
                return Err(MultiplayerError::CodecError(
                    IrisNetError::UnexpectedEndOfStream,
                ));
            }
            let mut map = BTreeMap::new();
            for _ in 0..len {
                let k = read_string_bits(r)?;
                let v = decode_ir_value(r, depth + 1)?;
                map.insert(k, v);
            }
            Ok(IrValue::Map(map))
        }
        other => Err(MultiplayerError::InvalidPacket(format!(
            "unknown variant tag {other}"
        ))),
    }
}

// ---------------------------------------------------------------------------
// 1. @rpc Config & Authority Router
// ---------------------------------------------------------------------------

/// `@rpc` invocation authorization policy.
///
/// Mirrors `MultiplayerAPI::RPCMode` (`core/object/object.h` / `modules/multiplayer/`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum RpcMode {
    #[default]
    Disabled,
    /// Any connected peer may invoke this RPC.
    AnyPeer,
    /// Only the target node's multiplayer authority peer may invoke this RPC.
    Authority,
}

/// Network transport reliability mode for `@rpc` packets.
///
/// Mirrors `MultiplayerPeer::TransferMode`.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum RpcTransferMode {
    Unreliable,
    UnreliableOrdered,
    #[default]
    Reliable,
}

/// Metadata descriptor for a registered `@rpc` method (`@rpc(mode, transfer_mode, call_local, channel)`).
///
/// Mirrors `MultiplayerAPI::RPCConfig` (`modules/multiplayer/scene_rpc_interface.cpp`).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct RpcConfig {
    pub method: String,
    pub mode: RpcMode,
    pub transfer_mode: RpcTransferMode,
    pub call_local: bool,
    pub channel: u8,
    pub max_payload_bytes: usize,
}

impl RpcConfig {
    /// Construct a new `@rpc` configuration with a default 16 KiB payload ceiling.
    #[must_use]
    pub fn new(
        method: impl Into<String>,
        mode: RpcMode,
        transfer_mode: RpcTransferMode,
        call_local: bool,
        channel: u8,
    ) -> Self {
        Self {
            method: method.into(),
            mode,
            transfer_mode,
            call_local,
            channel,
            max_payload_bytes: 16_384,
        }
    }

    /// Builder restricting maximum accepted wire payload length in bytes.
    #[must_use]
    pub const fn with_max_payload_bytes(mut self, max_bytes: usize) -> Self {
        self.max_payload_bytes = max_bytes;
        self
    }
}

type RpcValidatorFn = Arc<dyn Fn(&RpcPacket) -> Result<(), MultiplayerError> + Send + Sync>;

/// Pluggable validation hook invoked before dispatching or accepting an [`RpcPacket`].
#[derive(Clone)]
pub struct RpcValidator {
    func: RpcValidatorFn,
}

impl fmt::Debug for RpcValidator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RpcValidator").finish_non_exhaustive()
    }
}

impl RpcValidator {
    /// Wrap a stateless/thread-safe validation closure.
    #[must_use]
    pub fn new<F>(f: F) -> Self
    where
        F: Fn(&RpcPacket) -> Result<(), MultiplayerError> + Send + Sync + 'static,
    {
        Self { func: Arc::new(f) }
    }

    /// Validate `packet`.
    pub fn validate(&self, packet: &RpcPacket) -> Result<(), MultiplayerError> {
        (self.func)(packet)
    }
}

/// Registered networked node entry inside [`RpcRouter`].
#[derive(Clone, Debug)]
pub struct RpcObjectEntry {
    pub object_id: NetObjectId,
    pub node_path: String,
    pub authority_peer: i32,
    pub methods: BTreeMap<String, RpcConfig>,
    pub validators: BTreeMap<String, RpcValidator>,
}

/// Decoded `@rpc` wire invocation packet.
#[derive(Clone, PartialEq, Debug)]
pub struct RpcPacket {
    pub object_id: NetObjectId,
    pub method: String,
    pub sender_peer: i32,
    pub target_peer: i32,
    pub transfer_mode: RpcTransferMode,
    pub channel: u8,
    pub sequence: u32,
    pub args: Vec<IrValue>,
}

impl RpcPacket {
    const MAGIC: [u8; 4] = *b"FPRC";
    const VERSION: u8 = 1;

    /// Encode this RPC packet into a caller-supplied scratch buffer (cleared first).
    pub fn encode_bytes_into(&self, out: &mut Vec<u8>) -> Result<(), MultiplayerError> {
        if self.args.len() > MAX_RPC_ARGS {
            return Err(MultiplayerError::TooManyArguments {
                count: self.args.len(),
                max: MAX_RPC_ARGS,
            });
        }
        let mut w = ScratchBitWriter::new(out);
        write_magic_version(&mut w, Self::MAGIC, Self::VERSION)?;
        write_u64_bits(&mut w, self.object_id.0)?;
        write_string_bits(&mut w, &self.method)?;
        w.write_signed_bits(self.sender_peer, 32)?;
        w.write_signed_bits(self.target_peer, 32)?;
        let tm_bits = match self.transfer_mode {
            RpcTransferMode::Unreliable => 0u32,
            RpcTransferMode::UnreliableOrdered => 1u32,
            RpcTransferMode::Reliable => 2u32,
        };
        w.write_bits(tm_bits, 2)?;
        w.write_bits(u32::from(self.channel), 8)?;
        w.write_compact_u32(self.sequence)?;
        w.write_bits(self.args.len() as u32, 5)?;
        for arg in &self.args {
            encode_ir_value(&mut w, arg)?;
        }
        Ok(())
    }

    /// Encode this RPC packet into a compact bitpacked byte buffer.
    pub fn encode_bytes(&self) -> Result<Vec<u8>, MultiplayerError> {
        let mut buf = Vec::with_capacity(64);
        self.encode_bytes_into(&mut buf)?;
        Ok(buf)
    }

    /// Decode an [`RpcPacket`] from bitpacked wire bytes.
    pub fn decode_bytes(bytes: &[u8]) -> Result<Self, MultiplayerError> {
        let mut r = BitPackReader::new(bytes);
        read_magic_version(
            &mut r,
            Self::MAGIC,
            Self::VERSION,
            "bad RPC packet magic",
            "unsupported RPC version",
        )?;
        let object_id = NetObjectId(read_u64_bits(&mut r)?);
        let method = read_string_bits(&mut r)?;
        let sender_peer = r.read_signed_bits(32)?;
        let target_peer = r.read_signed_bits(32)?;
        let transfer_mode = match r.read_bits(2)? {
            0 => RpcTransferMode::Unreliable,
            1 => RpcTransferMode::UnreliableOrdered,
            2 => RpcTransferMode::Reliable,
            other => {
                return Err(MultiplayerError::InvalidPacket(format!(
                    "invalid transfer mode {other}"
                )));
            }
        };
        let channel = r.read_bits(8)? as u8;
        let sequence = r.read_compact_u32()?;
        let arg_count = r.read_bits(5)? as usize;
        if arg_count > MAX_RPC_ARGS {
            return Err(MultiplayerError::TooManyArguments {
                count: arg_count,
                max: MAX_RPC_ARGS,
            });
        }
        let max_args_by_bits = r.bits_remaining() / MIN_IR_VALUE_BITS;
        if arg_count > max_args_by_bits {
            return Err(MultiplayerError::CodecError(
                IrisNetError::UnexpectedEndOfStream,
            ));
        }
        let mut args = Vec::with_capacity(arg_count.min(max_args_by_bits));
        for _ in 0..arg_count {
            args.push(decode_ir_value(&mut r, 0)?);
        }
        Ok(Self {
            object_id,
            method,
            sender_peer,
            target_peer,
            transfer_mode,
            channel,
            sequence,
            args,
        })
    }
}

/// Routed delivery directive emitted by [`RpcRouter::call_rpc`].
#[derive(Clone, PartialEq, Debug)]
pub struct RpcDelivery {
    pub recipient_peer: i32,
    pub is_local: bool,
    pub packet: RpcPacket,
    pub wire_bytes: Vec<u8>,
}

/// Authority-enforcing `@rpc` router and inbound validator (`SceneRPCInterface`).
///
/// Mirrors `SceneRPCInterface` (`modules/multiplayer/scene_rpc_interface.cpp`).
#[derive(Clone, Debug)]
pub struct RpcRouter {
    local_peer_id: i32,
    connected_peers: BTreeSet<i32>,
    objects: BTreeMap<NetObjectId, RpcObjectEntry>,
    global_validator: Option<RpcValidator>,
    next_sequence: u32,
    local_inbox: VecDeque<RpcPacket>,
    wire_scratch: Vec<u8>,
}

impl Default for RpcRouter {
    fn default() -> Self {
        Self::new(SERVER_PEER_ID)
    }
}

impl RpcRouter {
    /// Create a router for `local_peer_id` (typically `SERVER_PEER_ID = 1` on host).
    #[must_use]
    pub fn new(local_peer_id: i32) -> Self {
        Self {
            local_peer_id,
            connected_peers: BTreeSet::new(),
            objects: BTreeMap::new(),
            global_validator: None,
            next_sequence: 1,
            local_inbox: VecDeque::new(),
            wire_scratch: Vec::with_capacity(128),
        }
    }

    /// Local peer ID.
    #[must_use]
    pub const fn local_peer_id(&self) -> i32 {
        self.local_peer_id
    }

    /// Record a remote peer connection.
    pub fn add_peer(&mut self, peer_id: i32) -> Result<(), MultiplayerError> {
        if peer_id <= 0 || peer_id == self.local_peer_id {
            return Err(MultiplayerError::InvalidPeerId(peer_id));
        }
        self.connected_peers.insert(peer_id);
        Ok(())
    }

    /// Remove a disconnected peer.
    pub fn remove_peer(&mut self, peer_id: i32) {
        self.connected_peers.remove(&peer_id);
    }

    /// Register a networked object with its `node_path` and `authority_peer`.
    pub fn register_object(
        &mut self,
        object_id: NetObjectId,
        node_path: impl Into<String>,
        authority_peer: i32,
    ) {
        let path = node_path.into();
        let entry = self
            .objects
            .entry(object_id)
            .or_insert_with(|| RpcObjectEntry {
                object_id,
                node_path: path.clone(),
                authority_peer,
                methods: BTreeMap::new(),
                validators: BTreeMap::new(),
            });
        entry.node_path = path;
        entry.authority_peer = authority_peer;
    }

    /// Update multiplayer authority peer for an existing object.
    pub fn set_object_authority(
        &mut self,
        object_id: NetObjectId,
        authority_peer: i32,
    ) -> Result<(), MultiplayerError> {
        let obj = self
            .objects
            .get_mut(&object_id)
            .ok_or(MultiplayerError::UnknownObject(object_id))?;
        obj.authority_peer = authority_peer;
        Ok(())
    }

    /// Register an `@rpc` method configuration on `object_id`.
    pub fn register_rpc(
        &mut self,
        object_id: NetObjectId,
        config: RpcConfig,
    ) -> Result<(), MultiplayerError> {
        let obj = self
            .objects
            .get_mut(&object_id)
            .ok_or(MultiplayerError::UnknownObject(object_id))?;
        obj.methods.insert(config.method.clone(), config);
        Ok(())
    }

    /// Attach a validation hook to a specific `@rpc` method on `object_id`.
    pub fn set_method_validator(
        &mut self,
        object_id: NetObjectId,
        method: &str,
        validator: RpcValidator,
    ) -> Result<(), MultiplayerError> {
        let obj = self
            .objects
            .get_mut(&object_id)
            .ok_or(MultiplayerError::UnknownObject(object_id))?;
        if !obj.methods.contains_key(method) {
            return Err(MultiplayerError::UnknownRpcMethod {
                object: object_id,
                method: method.to_string(),
            });
        }
        obj.validators.insert(method.to_string(), validator);
        Ok(())
    }

    /// Attach a global validation hook invoked for all incoming and outgoing RPCs.
    pub fn set_global_validator(&mut self, validator: Option<RpcValidator>) {
        self.global_validator = validator;
    }

    /// Drain validated local RPC invocations into a caller-owned buffer (cleared first).
    pub fn drain_local_inbox_into(&mut self, out: &mut Vec<RpcPacket>) {
        out.clear();
        out.extend(self.local_inbox.drain(..));
    }

    /// Drain validated local RPC invocations queued via `call_local` or `receive_rpc`.
    pub fn drain_local_inbox(&mut self) -> Vec<RpcPacket> {
        let mut out = Vec::with_capacity(self.local_inbox.len());
        self.drain_local_inbox_into(&mut out);
        out
    }

    fn prepare_rpc_packet(
        &mut self,
        object_id: NetObjectId,
        target_peer: i32,
        method: &str,
        args: Vec<IrValue>,
    ) -> Result<(RpcPacket, bool), MultiplayerError> {
        let obj = self
            .objects
            .get(&object_id)
            .ok_or(MultiplayerError::UnknownObject(object_id))?;
        let cfg = obj
            .methods
            .get(method)
            .ok_or_else(|| MultiplayerError::UnknownRpcMethod {
                object: object_id,
                method: method.to_string(),
            })?;

        match cfg.mode {
            RpcMode::Disabled => {
                return Err(MultiplayerError::RpcDisabled {
                    object: object_id,
                    method: method.to_string(),
                });
            }
            RpcMode::Authority if self.local_peer_id != obj.authority_peer => {
                return Err(MultiplayerError::UnauthorizedRpc {
                    sender_peer: self.local_peer_id,
                    required_authority: obj.authority_peer,
                    method: method.to_string(),
                });
            }
            RpcMode::Authority | RpcMode::AnyPeer => {}
        }

        let transfer_mode = cfg.transfer_mode;
        let channel = cfg.channel;
        let max_payload_bytes = cfg.max_payload_bytes;
        let call_local = cfg.call_local;

        let seq = self.next_sequence;
        self.next_sequence = self.next_sequence.wrapping_add(1).max(1);

        let packet = RpcPacket {
            object_id,
            method: cfg.method.clone(),
            sender_peer: self.local_peer_id,
            target_peer,
            transfer_mode,
            channel,
            sequence: seq,
            args,
        };

        if let Some(val) = obj.validators.get(method) {
            val.validate(&packet)?;
        }
        if let Some(gv) = &self.global_validator {
            gv.validate(&packet)?;
        }

        packet.encode_bytes_into(&mut self.wire_scratch)?;
        if self.wire_scratch.len() > max_payload_bytes {
            return Err(MultiplayerError::PayloadTooLarge {
                size: self.wire_scratch.len(),
                max: max_payload_bytes,
            });
        }
        Ok((packet, call_local))
    }

    fn dispatch_rpc<F>(
        &mut self,
        object_id: NetObjectId,
        target_peer: i32,
        method: &str,
        args: Vec<IrValue>,
        with_packets: bool,
        mut on_delivery: F,
    ) -> Result<usize, MultiplayerError>
    where
        F: FnMut(
            i32,
            bool,
            RpcTransferMode,
            u8,
            Option<RpcPacket>,
            &[u8],
        ) -> Result<(), MultiplayerError>,
    {
        if target_peer > 0
            && target_peer != self.local_peer_id
            && !self.connected_peers.contains(&target_peer)
        {
            return Err(MultiplayerError::PeerNotConnected(target_peer));
        }

        let (packet, call_local) = self.prepare_rpc_packet(object_id, target_peer, method, args)?;
        let transfer_mode = packet.transfer_mode;
        let channel = packet.channel;

        let (do_local, single_remote, excluded) = if target_peer == TARGET_PEER_BROADCAST {
            (call_local, None, None)
        } else if target_peer > 0 {
            if target_peer == self.local_peer_id {
                (call_local, Some(None), None)
            } else {
                (false, Some(Some(target_peer)), None)
            }
        } else {
            let ex = -target_peer;
            (call_local && ex != self.local_peer_id, None, Some(ex))
        };

        let remote_count = match single_remote {
            Some(Some(_)) => 1,
            Some(None) => 0,
            None => self
                .connected_peers
                .iter()
                .filter(|&&p| excluded != Some(p))
                .count(),
        };

        let mut routed = 0usize;
        let mut packet_opt = if !with_packets {
            if do_local {
                self.local_inbox.push_back(packet);
                routed += 1;
            }
            None
        } else {
            if do_local {
                self.local_inbox.push_back(packet.clone());
                if remote_count == 0 {
                    on_delivery(
                        self.local_peer_id,
                        true,
                        transfer_mode,
                        channel,
                        Some(packet),
                        &self.wire_scratch,
                    )?;
                    return Ok(routed + 1);
                }
                on_delivery(
                    self.local_peer_id,
                    true,
                    transfer_mode,
                    channel,
                    Some(packet.clone()),
                    &self.wire_scratch,
                )?;
                routed += 1;
            }
            Some(packet)
        };

        let mut emit_remote = |peer: i32, is_last: bool| -> Result<(), MultiplayerError> {
            let pkt = if with_packets {
                Some(if is_last {
                    packet_opt.take().expect("last delivery owns packet")
                } else {
                    packet_opt.as_ref().expect("packet present").clone()
                })
            } else {
                None
            };
            routed += 1;
            on_delivery(peer, false, transfer_mode, channel, pkt, &self.wire_scratch)
        };

        if let Some(Some(peer)) = single_remote {
            emit_remote(peer, true)?;
        } else if single_remote.is_none() {
            let mut emitted = 0usize;
            for &peer in &self.connected_peers {
                if excluded == Some(peer) {
                    continue;
                }
                emitted += 1;
                emit_remote(peer, emitted == remote_count)?;
            }
        }
        Ok(routed)
    }

    /// Invoke an `@rpc` method, validating and encoding once into the router's internal scratch
    /// buffer and passing borrowed wire bytes to `on_remote_delivery` for each remote recipient.
    ///
    /// Local invocations (`call_local`) are still queued in `local_inbox` with zero wire clones.
    pub fn call_rpc_wire<F>(
        &mut self,
        object_id: NetObjectId,
        target_peer: i32,
        method: &str,
        args: Vec<IrValue>,
        mut on_remote_delivery: F,
    ) -> Result<usize, MultiplayerError>
    where
        F: FnMut(i32, RpcTransferMode, u8, &[u8]) -> Result<(), MultiplayerError>,
    {
        self.dispatch_rpc(
            object_id,
            target_peer,
            method,
            args,
            false,
            |peer, is_local, tm, ch, _, bytes| {
                if !is_local {
                    on_remote_delivery(peer, tm, ch, bytes)?;
                }
                Ok(())
            },
        )
    }

    /// Invoke an `@rpc` method and write its deliveries into `out` (cleared first).
    pub fn call_rpc_into(
        &mut self,
        object_id: NetObjectId,
        target_peer: i32,
        method: &str,
        args: Vec<IrValue>,
        out: &mut Vec<RpcDelivery>,
    ) -> Result<(), MultiplayerError> {
        out.clear();
        self.dispatch_rpc(
            object_id,
            target_peer,
            method,
            args,
            true,
            |recipient_peer, is_local, _, _, pkt, bytes| {
                out.push(RpcDelivery {
                    recipient_peer,
                    is_local,
                    packet: pkt.expect("packet requested"),
                    wire_bytes: bytes.to_vec(),
                });
                Ok(())
            },
        )
        .map(|_| ())
    }

    /// Invoke an `@rpc` method targeting `target_peer` (`0` = broadcast, `>0` = peer, `<0` = exclude `-peer`).
    pub fn call_rpc(
        &mut self,
        object_id: NetObjectId,
        target_peer: i32,
        method: &str,
        args: Vec<IrValue>,
    ) -> Result<Vec<RpcDelivery>, MultiplayerError> {
        let mut deliveries = Vec::new();
        self.call_rpc_into(object_id, target_peer, method, args, &mut deliveries)?;
        Ok(deliveries)
    }

    /// Decode, authenticate, validate, and enqueue an inbound remote RPC packet from `sender_peer`.
    pub fn receive_rpc(
        &mut self,
        sender_peer: i32,
        wire_bytes: &[u8],
    ) -> Result<RpcPacket, MultiplayerError> {
        let packet = RpcPacket::decode_bytes(wire_bytes)?;
        if packet.sender_peer != sender_peer {
            return Err(MultiplayerError::UnauthorizedRpc {
                sender_peer,
                required_authority: packet.sender_peer,
                method: packet.method,
            });
        }

        let obj = self
            .objects
            .get(&packet.object_id)
            .ok_or(MultiplayerError::UnknownObject(packet.object_id))?;
        let cfg =
            obj.methods
                .get(&packet.method)
                .ok_or_else(|| MultiplayerError::UnknownRpcMethod {
                    object: packet.object_id,
                    method: packet.method.clone(),
                })?;

        if wire_bytes.len() > cfg.max_payload_bytes {
            return Err(MultiplayerError::PayloadTooLarge {
                size: wire_bytes.len(),
                max: cfg.max_payload_bytes,
            });
        }

        match cfg.mode {
            RpcMode::Disabled => {
                return Err(MultiplayerError::RpcDisabled {
                    object: packet.object_id,
                    method: packet.method,
                });
            }
            RpcMode::Authority if sender_peer != obj.authority_peer => {
                return Err(MultiplayerError::UnauthorizedRpc {
                    sender_peer,
                    required_authority: obj.authority_peer,
                    method: packet.method,
                });
            }
            RpcMode::Authority | RpcMode::AnyPeer => {}
        }

        if let Some(val) = obj.validators.get(&packet.method) {
            val.validate(&packet)?;
        }
        if let Some(gv) = &self.global_validator {
            gv.validate(&packet)?;
        }

        self.local_inbox.push_back(packet.clone());
        Ok(packet)
    }
}

// ---------------------------------------------------------------------------
// 2. MultiplayerSynchronizer (SceneReplicationConfig + Bitmask Delta + Rollback)
// ---------------------------------------------------------------------------

/// Property synchronization cadence mode (`SceneReplicationConfig::ReplicationMode`).
///
/// Mirrors `SceneReplicationConfig::ReplicationMode` (`modules/multiplayer/scene_replication_config.h`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum ReplicationMode {
    Never,
    /// Replicate periodically at `replication_interval` regardless of value change.
    #[default]
    Always,
    /// Replicate at `delta_interval` only when quantized value differs from baseline.
    OnChange,
}

/// Bit-level compression strategy for an individual synchronized property.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub enum PropertyQuantization {
    #[default]
    Exact,
    /// Quantize `IrValue::F64` into `bits` (`1..=24`) across `[min, max]`.
    QuantizedFloat { min: f32, max: f32, bits: u8 },
    /// Quantize `IrValue::Vec3` into `3 * bits_per_axis` bits across `[min, max]`.
    QuantizedVec3 {
        min: [f32; 3],
        max: [f32; 3],
        bits_per_axis: u8,
    },
    /// Quantize `IrValue::Quat` into 48 bits using Iris smallest-three packing.
    Smallest3Quat48,
}

#[inline]
fn quantize_to_u32(val: f64, min: f32, max: f32, bits: u8) -> Result<u32, MultiplayerError> {
    if !val.is_finite() {
        return Err(MultiplayerError::CodecError(IrisNetError::NonFiniteFloat));
    }
    let b = bits.clamp(1, 24);
    let max_q = (1u32 << b) - 1;
    let lo = f64::from(min);
    let hi = f64::from(max).max(lo + 1e-6);
    let t = ((val - lo) / (hi - lo)).clamp(0.0, 1.0);
    Ok((t * f64::from(max_q)).round() as u32)
}

#[inline]
fn dequantize_from_u32(q: u32, min: f32, max: f32, bits: u8) -> f64 {
    let b = bits.clamp(1, 24);
    let max_q = (1u32 << b) - 1;
    let lo = f64::from(min);
    let hi = f64::from(max).max(lo + 1e-6);
    lo + (f64::from(q) / f64::from(max_q)) * (hi - lo)
}

fn encode_quantized_property(
    w: &mut ScratchBitWriter<'_>,
    quant: PropertyQuantization,
    val: &IrValue,
) -> Result<(), MultiplayerError> {
    match (quant, val) {
        (PropertyQuantization::QuantizedFloat { min, max, bits }, IrValue::F64(f)) => {
            let b = bits.clamp(1, 24);
            let q = quantize_to_u32(*f, min, max, b)?;
            w.write_bits(q, b)?;
            Ok(())
        }
        (
            PropertyQuantization::QuantizedVec3 {
                min,
                max,
                bits_per_axis,
            },
            IrValue::Vec3(v),
        ) => {
            let b = bits_per_axis.clamp(1, 24);
            for axis in 0..3 {
                let q = quantize_to_u32(f64::from(v[axis]), min[axis], max[axis], b)?;
                w.write_bits(q, b)?;
            }
            Ok(())
        }
        (PropertyQuantization::Smallest3Quat48, IrValue::Quat(q)) => {
            let packed = pack_quat_smallest_three_48(*q)?;
            for byte in packed {
                w.write_bits(u32::from(byte), 8)?;
            }
            Ok(())
        }
        _ => encode_ir_value(w, val),
    }
}

fn decode_quantized_property(
    r: &mut BitPackReader<'_>,
    quant: PropertyQuantization,
) -> Result<IrValue, MultiplayerError> {
    match quant {
        PropertyQuantization::QuantizedFloat { min, max, bits } => {
            let b = bits.clamp(1, 24);
            let q = r.read_bits(b)?;
            Ok(IrValue::F64(dequantize_from_u32(q, min, max, b)))
        }
        PropertyQuantization::QuantizedVec3 {
            min,
            max,
            bits_per_axis,
        } => {
            let b = bits_per_axis.clamp(1, 24);
            let x = dequantize_from_u32(r.read_bits(b)?, min[0], max[0], b) as f32;
            let y = dequantize_from_u32(r.read_bits(b)?, min[1], max[1], b) as f32;
            let z = dequantize_from_u32(r.read_bits(b)?, min[2], max[2], b) as f32;
            Ok(IrValue::Vec3([x, y, z]))
        }
        PropertyQuantization::Smallest3Quat48 => {
            let mut packed = [0u8; 6];
            for slot in &mut packed {
                *slot = r.read_bits(8)? as u8;
            }
            Ok(IrValue::Quat(unpack_quat_smallest_three_48(packed)))
        }
        PropertyQuantization::Exact => decode_ir_value(r, 0),
    }
}

fn quantized_values_equal(quant: PropertyQuantization, a: &IrValue, b: &IrValue) -> bool {
    match (quant, a, b) {
        (
            PropertyQuantization::QuantizedFloat { min, max, bits },
            IrValue::F64(fa),
            IrValue::F64(fb),
        ) => quantize_to_u32(*fa, min, max, bits).ok() == quantize_to_u32(*fb, min, max, bits).ok(),
        (
            PropertyQuantization::QuantizedVec3 {
                min,
                max,
                bits_per_axis,
            },
            IrValue::Vec3(va),
            IrValue::Vec3(vb),
        ) => (0..3).all(|i| {
            quantize_to_u32(f64::from(va[i]), min[i], max[i], bits_per_axis).ok()
                == quantize_to_u32(f64::from(vb[i]), min[i], max[i], bits_per_axis).ok()
        }),
        (PropertyQuantization::Smallest3Quat48, IrValue::Quat(qa), IrValue::Quat(qb)) => {
            pack_quat_smallest_three_48(*qa).ok() == pack_quat_smallest_three_48(*qb).ok()
        }
        _ => a == b,
    }
}

/// Property entry inside [`SceneReplicationConfig`].
#[derive(Clone, PartialEq, Debug)]
pub struct ReplicatedPropertyConfig {
    pub path: String,
    pub spawn: bool,
    pub replication_mode: ReplicationMode,
    pub quantization: PropertyQuantization,
}

impl ReplicatedPropertyConfig {
    /// Construct a replicated property descriptor.
    #[must_use]
    pub fn new(
        path: impl Into<String>,
        spawn: bool,
        replication_mode: ReplicationMode,
        quantization: PropertyQuantization,
    ) -> Self {
        Self {
            path: path.into(),
            spawn,
            replication_mode,
            quantization,
        }
    }
}

/// Schema defining watched properties, spawn inclusion, replication cadence, and quantization.
///
/// Mirrors `SceneReplicationConfig` (`modules/multiplayer/scene_replication_config.h`).
#[derive(Clone, PartialEq, Debug, Default)]
pub struct SceneReplicationConfig {
    properties: Vec<ReplicatedPropertyConfig>,
}

impl SceneReplicationConfig {
    /// Construct an empty replication config.
    #[must_use]
    pub fn new() -> Self {
        Self {
            properties: Vec::new(),
        }
    }

    /// Append a property to watch and return its bitmask index (`0..MAX_SYNC_PROPERTIES`).
    pub fn add_property(
        &mut self,
        config: ReplicatedPropertyConfig,
    ) -> Result<usize, MultiplayerError> {
        if let Some(existing) = self.property_index(&config.path) {
            self.properties[existing] = config;
            return Ok(existing);
        }
        if self.properties.len() >= MAX_SYNC_PROPERTIES {
            return Err(MultiplayerError::TooManyProperties {
                max: MAX_SYNC_PROPERTIES,
            });
        }
        let idx = self.properties.len();
        self.properties.push(config);
        Ok(idx)
    }

    /// Lookup property index by path.
    #[must_use]
    pub fn property_index(&self, path: &str) -> Option<usize> {
        self.properties.iter().position(|p| p.path == path)
    }

    /// Immutable slice of configured properties.
    #[must_use]
    pub fn properties(&self) -> &[ReplicatedPropertyConfig] {
        &self.properties
    }

    /// Update replication mode for an existing property (`property_set_replication_mode`).
    pub fn set_property_replication_mode(
        &mut self,
        path: &str,
        mode: ReplicationMode,
    ) -> Result<(), MultiplayerError> {
        let idx = self
            .property_index(path)
            .ok_or_else(|| MultiplayerError::PropertyNotFound(path.to_string()))?;
        self.properties[idx].replication_mode = mode;
        Ok(())
    }

    /// Toggle whether `path` is included in initial spawn snapshots (`property_set_spawn`).
    pub fn set_property_spawn(&mut self, path: &str, spawn: bool) -> Result<(), MultiplayerError> {
        let idx = self
            .property_index(path)
            .ok_or_else(|| MultiplayerError::PropertyNotFound(path.to_string()))?;
        self.properties[idx].spawn = spawn;
        Ok(())
    }
}

/// Custom per-peer visibility predicate attached to [`MultiplayerSynchronizer`].
#[derive(Clone)]
pub struct VisibilityFilter {
    func: Arc<dyn Fn(i32, NetObjectId) -> bool + Send + Sync>,
}

impl fmt::Debug for VisibilityFilter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VisibilityFilter").finish_non_exhaustive()
    }
}

impl VisibilityFilter {
    /// Wrap a visibility predicate `(peer_id, object_id) -> visible`.
    #[must_use]
    pub fn new<F>(f: F) -> Self
    where
        F: Fn(i32, NetObjectId) -> bool + Send + Sync + 'static,
    {
        Self { func: Arc::new(f) }
    }

    /// Evaluate visibility for `peer_id` on `object_id`.
    #[must_use]
    pub fn is_visible(&self, peer_id: i32, object_id: NetObjectId) -> bool {
        (self.func)(peer_id, object_id)
    }
}

#[derive(Clone, Debug)]
struct PeerSyncBaseline {
    last_sent: Vec<IrValue>,
    acked_tick: Option<u64>,
    needs_full_sync: bool,
}

/// Encoded state/delta synchronization packet generated by [`MultiplayerSynchronizer::step_sync`].
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct SyncTransmission {
    pub recipient_peer: i32,
    pub object_id: NetObjectId,
    pub tick: u64,
    pub is_full_sync: bool,
    pub changed_mask: u64,
    pub wire_bytes: Vec<u8>,
}

/// Result returned when applying a received synchronization packet.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct SyncApplyReceipt {
    pub object_id: NetObjectId,
    pub tick: u64,
    pub is_full_sync: bool,
    pub changed_mask: u64,
    pub changed_paths: Vec<String>,
}

/// Quantized bitmask delta state synchronizer with rollback safety and per-peer visibility.
///
/// Mirrors `MultiplayerSynchronizer` (`modules/multiplayer/multiplayer_synchronizer.cpp`).
#[derive(Clone, Debug)]
pub struct MultiplayerSynchronizer {
    pub object_id: NetObjectId,
    pub root_path: String,
    pub authority_peer: i32,
    /// Interval in seconds for `ReplicationMode::Always` broadcasts (`0.0` = every step).
    pub replication_interval: f64,
    /// Interval in seconds for `ReplicationMode::OnChange` delta broadcasts (`0.0` = every step).
    pub delta_interval: f64,
    /// Default visibility when no per-peer override or filter rejects a peer.
    pub public_visibility: bool,
    pub config: SceneReplicationConfig,
    values: Vec<IrValue>,
    rep_accum: f64,
    delta_accum: f64,
    visibility_overrides: BTreeMap<i32, bool>,
    visibility_filter: Option<VisibilityFilter>,
    peer_baselines: BTreeMap<i32, PeerSyncBaseline>,
    rollback_history: VecDeque<(u64, Vec<IrValue>)>,
    max_rollback_snapshots: usize,
    wire_scratch: Vec<u8>,
}

impl MultiplayerSynchronizer {
    const MAGIC: [u8; 4] = *b"FPSY";
    const VERSION: u8 = 1;

    /// Construct a new [`MultiplayerSynchronizer`] bound to `object_id` and `config`.
    #[must_use]
    pub fn new(
        object_id: NetObjectId,
        root_path: impl Into<String>,
        authority_peer: i32,
        config: SceneReplicationConfig,
    ) -> Self {
        let count = config.properties().len();
        Self {
            object_id,
            root_path: root_path.into(),
            authority_peer,
            replication_interval: 0.0,
            delta_interval: 0.0,
            public_visibility: true,
            config,
            values: vec![IrValue::Nil; count],
            rep_accum: 0.0,
            delta_accum: 0.0,
            visibility_overrides: BTreeMap::new(),
            visibility_filter: None,
            peer_baselines: BTreeMap::new(),
            rollback_history: VecDeque::with_capacity(64),
            max_rollback_snapshots: 64,
            wire_scratch: Vec::with_capacity(64),
        }
    }

    /// Set a watched property's current value by path.
    pub fn set_property(&mut self, path: &str, value: IrValue) -> Result<(), MultiplayerError> {
        let idx = self
            .config
            .property_index(path)
            .ok_or_else(|| MultiplayerError::PropertyNotFound(path.to_string()))?;
        if self.values.len() < self.config.properties().len() {
            self.values
                .resize(self.config.properties().len(), IrValue::Nil);
        }
        self.values[idx] = value;
        Ok(())
    }

    /// Read a watched property's current value by path.
    #[must_use]
    pub fn get_property(&self, path: &str) -> Option<&IrValue> {
        let idx = self.config.property_index(path)?;
        self.values.get(idx)
    }

    /// Collect all `(path, value)` pairs marked `spawn == true` for initial entity hydration.
    #[must_use]
    pub fn spawn_properties_snapshot(&self) -> Vec<(String, IrValue)> {
        self.config
            .properties()
            .iter()
            .enumerate()
            .filter(|(_, p)| p.spawn)
            .map(|(i, p)| {
                (
                    p.path.clone(),
                    self.values.get(i).cloned().unwrap_or(IrValue::Nil),
                )
            })
            .collect()
    }

    /// Set explicit per-peer visibility override (`set_visibility_for`).
    pub fn set_visibility_for(&mut self, peer_id: i32, visible: bool) {
        self.visibility_overrides.insert(peer_id, visible);
        if !visible && let Some(b) = self.peer_baselines.get_mut(&peer_id) {
            b.needs_full_sync = true;
        }
    }

    /// Clear per-peer visibility override, reverting to `public_visibility` and filter hook.
    pub fn clear_visibility_override(&mut self, peer_id: i32) {
        self.visibility_overrides.remove(&peer_id);
    }

    /// Attach a dynamic per-peer visibility predicate (`set_visibility_filter`).
    pub fn set_visibility_filter(&mut self, filter: Option<VisibilityFilter>) {
        self.visibility_filter = filter;
    }

    /// Query whether `peer_id` is currently allowed to receive replication updates for this object.
    #[must_use]
    pub fn is_visible_for(&self, peer_id: i32) -> bool {
        if let Some(&ov) = self.visibility_overrides.get(&peer_id) {
            return ov;
        }
        if !self.public_visibility {
            return false;
        }
        if let Some(filter) = &self.visibility_filter {
            return filter.is_visible(peer_id, self.object_id);
        }
        true
    }

    /// Record a rollback-safe property snapshot at `tick`, recycling expired ring buffers.
    pub fn record_rollback_snapshot(&mut self, tick: u64) {
        if self.values.len() < self.config.properties().len() {
            self.values
                .resize(self.config.properties().len(), IrValue::Nil);
        }
        if self.max_rollback_snapshots == 0 {
            return;
        }
        if let Some(back) = self.rollback_history.back_mut()
            && back.0 == tick
        {
            back.1.clone_from(&self.values);
            return;
        }
        let mut slot = if self.rollback_history.len() >= self.max_rollback_snapshots {
            self.rollback_history
                .pop_front()
                .map(|(_, v)| v)
                .unwrap_or_default()
        } else {
            Vec::with_capacity(self.values.len())
        };
        slot.clone_from(&self.values);
        self.rollback_history.push_back((tick, slot));
    }

    /// Rewind watched properties to the snapshot recorded at `tick`, preserving peer baselines
    /// while invalidating post-rollback ACKs so diverged fields automatically re-sync cleanly.
    pub fn rollback_to_tick(&mut self, tick: u64) -> Result<(), MultiplayerError> {
        let Some(idx) = self.rollback_history.iter().rposition(|(t, _)| *t == tick) else {
            return Err(MultiplayerError::NoRollbackSnapshot(tick));
        };
        self.values.clone_from(&self.rollback_history[idx].1);
        while self.rollback_history.back().is_some_and(|(t, _)| *t > tick) {
            self.rollback_history.pop_back();
        }
        for baseline in self.peer_baselines.values_mut() {
            if baseline.acked_tick.is_some_and(|at| at > tick) {
                baseline.acked_tick = None;
                baseline.needs_full_sync = true;
            }
        }
        Ok(())
    }

    /// Record that `peer_id` acknowledged synchronization up to `tick`.
    pub fn ack_peer_tick(&mut self, peer_id: i32, tick: u64) {
        if let Some(b) = self.peer_baselines.get_mut(&peer_id) {
            b.acked_tick = Some(tick);
        }
    }

    /// Advance interval timers, diff quantized properties against per-peer baselines,
    /// and pass each encoded packet slice straight to `emit` without intermediate `Vec` allocations.
    pub fn step_sync_with<F>(
        &mut self,
        tick: u64,
        dt: f64,
        connected_peers: &[i32],
        mut emit: F,
    ) -> Result<(), MultiplayerError>
    where
        F: FnMut(i32, NetObjectId, u64, bool, u64, &[u8]) -> Result<(), MultiplayerError>,
    {
        let prop_count = self.config.properties().len();
        if prop_count == 0 {
            return Ok(());
        }
        if self.values.len() < prop_count {
            self.values.resize(prop_count, IrValue::Nil);
        }

        let dt_safe = if dt.is_finite() && dt > 0.0 { dt } else { 0.0 };
        self.rep_accum += dt_safe;
        self.delta_accum += dt_safe;

        let rep_due = if self.replication_interval <= 0.0 {
            true
        } else if self.rep_accum + 1e-9 >= self.replication_interval {
            self.rep_accum = (self.rep_accum - self.replication_interval).max(0.0);
            true
        } else {
            false
        };

        let delta_due = if self.delta_interval <= 0.0 {
            true
        } else if self.delta_accum + 1e-9 >= self.delta_interval {
            self.delta_accum = (self.delta_accum - self.delta_interval).max(0.0);
            true
        } else {
            false
        };

        self.record_rollback_snapshot(tick);

        for &peer in connected_peers {
            if peer == self.authority_peer {
                continue;
            }
            if !self.is_visible_for(peer) {
                if let Some(b) = self.peer_baselines.get_mut(&peer) {
                    b.needs_full_sync = true;
                }
                continue;
            }

            let baseline = self
                .peer_baselines
                .entry(peer)
                .or_insert_with(|| PeerSyncBaseline {
                    last_sent: vec![IrValue::Nil; prop_count],
                    acked_tick: None,
                    needs_full_sync: true,
                });
            if baseline.last_sent.len() != prop_count {
                baseline.last_sent.resize(prop_count, IrValue::Nil);
                baseline.needs_full_sync = true;
            }

            let is_full_sync = baseline.needs_full_sync;
            let mut mask = 0u64;

            for (i, prop) in self.config.properties().iter().enumerate() {
                if prop.replication_mode == ReplicationMode::Never {
                    continue;
                }
                if is_full_sync {
                    mask |= 1u64 << i;
                } else {
                    match prop.replication_mode {
                        ReplicationMode::Never => {}
                        ReplicationMode::Always => {
                            if rep_due {
                                mask |= 1u64 << i;
                            }
                        }
                        ReplicationMode::OnChange => {
                            if delta_due
                                && !quantized_values_equal(
                                    prop.quantization,
                                    &self.values[i],
                                    &baseline.last_sent[i],
                                )
                            {
                                mask |= 1u64 << i;
                            }
                        }
                    }
                }
            }

            if mask == 0 {
                continue;
            }

            {
                let mut w = ScratchBitWriter::new(&mut self.wire_scratch);
                write_magic_version(&mut w, Self::MAGIC, Self::VERSION)?;
                write_u64_bits(&mut w, self.object_id.0)?;
                write_u64_bits(&mut w, tick)?;
                w.write_bool(is_full_sync)?;
                w.write_bits(prop_count as u32, 7)?;
                write_u64_bits(&mut w, mask)?;

                for (i, prop) in self.config.properties().iter().enumerate() {
                    if (mask & (1u64 << i)) != 0 {
                        encode_quantized_property(&mut w, prop.quantization, &self.values[i])?;
                        baseline.last_sent[i].clone_from(&self.values[i]);
                    }
                }
            }
            baseline.needs_full_sync = false;

            emit(
                peer,
                self.object_id,
                tick,
                is_full_sync,
                mask,
                &self.wire_scratch,
            )?;
        }

        Ok(())
    }

    /// Advance interval timers and append encoded synchronization transmissions into `out`
    /// (without clearing `out` first, so callers can accumulate across synchronizers).
    pub fn step_sync_into(
        &mut self,
        tick: u64,
        dt: f64,
        connected_peers: &[i32],
        out: &mut Vec<SyncTransmission>,
    ) -> Result<(), MultiplayerError> {
        self.step_sync_with(
            tick,
            dt,
            connected_peers,
            |recipient_peer, object_id, tick, is_full_sync, changed_mask, wire_bytes| {
                out.push(SyncTransmission {
                    recipient_peer,
                    object_id,
                    tick,
                    is_full_sync,
                    changed_mask,
                    wire_bytes: wire_bytes.to_vec(),
                });
                Ok(())
            },
        )
    }

    /// Clear `out` and populate delta synchronization transmissions for this synchronizer.
    pub fn capture_delta_into(
        &mut self,
        tick: u64,
        dt: f64,
        connected_peers: &[i32],
        out: &mut Vec<SyncTransmission>,
    ) -> Result<(), MultiplayerError> {
        out.clear();
        self.step_sync_into(tick, dt, connected_peers, out)
    }

    /// Advance interval timers, diff quantized properties against per-peer baselines,
    /// and emit compact bitmask-encoded synchronization packets for visible peers.
    pub fn step_sync(
        &mut self,
        tick: u64,
        dt: f64,
        connected_peers: &[i32],
    ) -> Result<Vec<SyncTransmission>, MultiplayerError> {
        let mut transmissions = Vec::with_capacity(connected_peers.len());
        self.step_sync_into(tick, dt, connected_peers, &mut transmissions)?;
        Ok(transmissions)
    }

    fn apply_sync_packet_core(
        &mut self,
        sender_peer: i32,
        wire_bytes: &[u8],
        changed_paths: &mut Vec<String>,
    ) -> Result<(NetObjectId, u64, bool, u64), MultiplayerError> {
        if sender_peer != self.authority_peer {
            return Err(MultiplayerError::UnauthorizedReplication {
                sender_peer,
                authority_peer: self.authority_peer,
                object: self.object_id,
            });
        }

        let mut r = BitPackReader::new(wire_bytes);
        read_magic_version(
            &mut r,
            Self::MAGIC,
            Self::VERSION,
            "bad sync packet magic",
            "unsupported sync version",
        )?;
        let object_id = NetObjectId(read_u64_bits(&mut r)?);
        if object_id != self.object_id {
            return Err(MultiplayerError::InvalidPacket(
                "synchronizer packet object_id mismatch".into(),
            ));
        }
        let tick = read_u64_bits(&mut r)?;
        let is_full_sync = r.read_bool()?;
        let prop_count = r.read_bits(7)? as usize;
        if prop_count != self.config.properties().len() {
            return Err(MultiplayerError::InvalidPacket(
                "synchronizer property schema length mismatch".into(),
            ));
        }
        let mask = read_u64_bits(&mut r)?;

        if self.values.len() < prop_count {
            self.values.resize(prop_count, IrValue::Nil);
        }

        let mut reused = 0usize;
        for (i, prop) in self.config.properties().iter().enumerate() {
            if (mask & (1u64 << i)) != 0 {
                let decoded = decode_quantized_property(&mut r, prop.quantization)?;
                self.values[i] = decoded;
                if reused < changed_paths.len() {
                    changed_paths[reused].clear();
                    changed_paths[reused].push_str(&prop.path);
                } else {
                    changed_paths.push(prop.path.clone());
                }
                reused += 1;
            }
        }
        changed_paths.truncate(reused);
        self.record_rollback_snapshot(tick);

        Ok((object_id, tick, is_full_sync, mask))
    }

    /// Decode and apply an incoming [`SyncTransmission`] wire payload into a reusable receipt,
    /// reusing `receipt.changed_paths` string capacities across steady-state ticks.
    pub fn apply_sync_packet_into(
        &mut self,
        sender_peer: i32,
        wire_bytes: &[u8],
        receipt: &mut SyncApplyReceipt,
    ) -> Result<(), MultiplayerError> {
        let (object_id, tick, is_full_sync, changed_mask) =
            self.apply_sync_packet_core(sender_peer, wire_bytes, &mut receipt.changed_paths)?;
        receipt.object_id = object_id;
        receipt.tick = tick;
        receipt.is_full_sync = is_full_sync;
        receipt.changed_mask = changed_mask;
        Ok(())
    }

    /// Decode and apply an incoming [`SyncTransmission`] wire payload on a non-authority peer.
    pub fn apply_sync_packet(
        &mut self,
        sender_peer: i32,
        wire_bytes: &[u8],
    ) -> Result<SyncApplyReceipt, MultiplayerError> {
        let mut changed_paths = Vec::new();
        let (object_id, tick, is_full_sync, changed_mask) =
            self.apply_sync_packet_core(sender_peer, wire_bytes, &mut changed_paths)?;
        Ok(SyncApplyReceipt {
            object_id,
            tick,
            is_full_sync,
            changed_mask,
            changed_paths,
        })
    }
}

// ---------------------------------------------------------------------------
// 3. MultiplayerSpawner (Allowlist, Monotonic IDs, Lifecycle Hooks & Catchup)
// ---------------------------------------------------------------------------

/// Entry in [`MultiplayerSpawner`]'s spawnable scene allowlist.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct SpawnableSceneEntry {
    pub scene_path: String,
    pub max_instances: Option<usize>,
}

/// Active spawned network entity record managed by [`MultiplayerSpawner`].
#[derive(Clone, PartialEq, Debug)]
pub struct SpawnedNetEntity {
    pub object_id: NetObjectId,
    pub scene_path: String,
    pub spawn_path: String,
    pub authority_peer: i32,
    pub custom_spawn_arg: IrValue,
    pub initial_properties: Vec<(String, IrValue)>,
}

/// Lifecycle event emitted when a network entity is spawned or despawned.
#[derive(Clone, PartialEq, Debug)]
pub enum SpawnerEvent {
    Spawned(SpawnedNetEntity),
    Despawned(SpawnedNetEntity),
}

/// Custom lifecycle callback invoked synchronously on entity spawn or despawn.
#[derive(Clone)]
pub struct SpawnLifecycleHook {
    func: Arc<dyn Fn(&SpawnedNetEntity) + Send + Sync>,
}

impl fmt::Debug for SpawnLifecycleHook {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SpawnLifecycleHook").finish_non_exhaustive()
    }
}

impl SpawnLifecycleHook {
    /// Wrap a lifecycle hook closure.
    #[must_use]
    pub fn new<F>(f: F) -> Self
    where
        F: Fn(&SpawnedNetEntity) + Send + Sync + 'static,
    {
        Self { func: Arc::new(f) }
    }

    /// Invoke the hook on `entity`.
    pub fn call(&self, entity: &SpawnedNetEntity) {
        (self.func)(entity);
    }
}

/// Allowlisted network entity spawner with deterministic IDs and late-joiner catchup.
///
/// Mirrors `MultiplayerSpawner` (`modules/multiplayer/multiplayer_spawner.cpp`).
#[derive(Clone, Debug)]
pub struct MultiplayerSpawner {
    pub spawn_path: String,
    pub authority_peer: i32,
    /// Maximum total simultaneous spawned entities (`0` = unlimited).
    pub spawn_limit: usize,
    spawnable_scenes: BTreeMap<String, SpawnableSceneEntry>,
    entities: BTreeMap<NetObjectId, SpawnedNetEntity>,
    next_object_id: u64,
    on_spawn: Option<SpawnLifecycleHook>,
    on_despawn: Option<SpawnLifecycleHook>,
    events: VecDeque<SpawnerEvent>,
}

impl Default for MultiplayerSpawner {
    fn default() -> Self {
        Self::new("/root/World", SERVER_PEER_ID)
    }
}

impl MultiplayerSpawner {
    const SNAPSHOT_MAGIC: [u8; 4] = *b"FPSP";
    const SNAPSHOT_VERSION: u8 = 1;

    /// Construct a [`MultiplayerSpawner`] rooted at `spawn_path` owned by `authority_peer`.
    #[must_use]
    pub fn new(spawn_path: impl Into<String>, authority_peer: i32) -> Self {
        Self {
            spawn_path: spawn_path.into(),
            authority_peer,
            spawn_limit: 0,
            spawnable_scenes: BTreeMap::new(),
            entities: BTreeMap::new(),
            next_object_id: 1,
            on_spawn: None,
            on_despawn: None,
            events: VecDeque::new(),
        }
    }

    /// Add a scene path to the spawn allowlist (`add_spawnable_scene`).
    pub fn add_spawnable_scene(
        &mut self,
        scene_path: impl Into<String>,
        max_instances: Option<usize>,
    ) {
        let path = scene_path.into();
        self.spawnable_scenes.insert(
            path.clone(),
            SpawnableSceneEntry {
                scene_path: path,
                max_instances,
            },
        );
    }

    /// Check whether `scene_path` is in the spawn allowlist.
    #[must_use]
    pub fn is_scene_allowlisted(&self, scene_path: &str) -> bool {
        self.spawnable_scenes.contains_key(scene_path)
    }

    /// Configure custom spawn/despawn lifecycle hooks (`spawn_function` / `despawned`).
    pub fn set_lifecycle_hooks(
        &mut self,
        on_spawn: Option<SpawnLifecycleHook>,
        on_despawn: Option<SpawnLifecycleHook>,
    ) {
        self.on_spawn = on_spawn;
        self.on_despawn = on_despawn;
    }

    /// Number of currently live spawned entities.
    #[must_use]
    pub fn spawned_count(&self) -> usize {
        self.entities.len()
    }

    /// Lookup a spawned entity by [`NetObjectId`].
    #[must_use]
    pub fn get_entity(&self, id: NetObjectId) -> Option<&SpawnedNetEntity> {
        self.entities.get(&id)
    }

    /// Deterministic slice/map of all active spawned entities.
    #[must_use]
    pub const fn entities(&self) -> &BTreeMap<NetObjectId, SpawnedNetEntity> {
        &self.entities
    }

    /// Drain emitted [`SpawnerEvent`]s into `out` (cleared first).
    pub fn drain_events_into(&mut self, out: &mut Vec<SpawnerEvent>) {
        out.clear();
        out.extend(self.events.drain(..));
    }

    /// Drain emitted [`SpawnerEvent`]s.
    pub fn drain_events(&mut self) -> Vec<SpawnerEvent> {
        let mut out = Vec::with_capacity(self.events.len());
        self.drain_events_into(&mut out);
        out
    }

    /// Spawn an allowlisted scene with deterministic [`NetObjectId`] allocation.
    pub fn spawn(
        &mut self,
        scene_path: &str,
        entity_authority_peer: i32,
        custom_spawn_arg: IrValue,
        initial_properties: Vec<(String, IrValue)>,
    ) -> Result<SpawnedNetEntity, MultiplayerError> {
        let entry = self
            .spawnable_scenes
            .get(scene_path)
            .ok_or_else(|| MultiplayerError::SceneNotAllowlisted(scene_path.to_string()))?;

        if self.spawn_limit > 0 && self.entities.len() >= self.spawn_limit {
            return Err(MultiplayerError::SpawnLimitReached {
                limit: self.spawn_limit,
            });
        }

        if let Some(max_inst) = entry.max_instances {
            let current = self
                .entities
                .values()
                .filter(|e| e.scene_path == scene_path)
                .count();
            if current >= max_inst {
                return Err(MultiplayerError::SpawnLimitReached { limit: max_inst });
            }
        }

        let object_id = NetObjectId(self.next_object_id);
        self.next_object_id = self.next_object_id.saturating_add(1);

        let entity = SpawnedNetEntity {
            object_id,
            scene_path: scene_path.to_string(),
            spawn_path: self.spawn_path.clone(),
            authority_peer: entity_authority_peer,
            custom_spawn_arg,
            initial_properties,
        };
        self.entities.insert(object_id, entity.clone());
        if let Some(hook) = &self.on_spawn {
            hook.call(&entity);
        }
        self.events.push_back(SpawnerEvent::Spawned(entity.clone()));
        Ok(entity)
    }

    /// Despawn a network entity by [`NetObjectId`] and invoke the despawn hook.
    pub fn despawn(
        &mut self,
        object_id: NetObjectId,
    ) -> Result<SpawnedNetEntity, MultiplayerError> {
        let entity = self
            .entities
            .remove(&object_id)
            .ok_or(MultiplayerError::EntityNotFound(object_id))?;
        if let Some(hook) = &self.on_despawn {
            hook.call(&entity);
        }
        self.events
            .push_back(SpawnerEvent::Despawned(entity.clone()));
        Ok(entity)
    }

    /// Build a bitpacked late-joiner catchup snapshot into `out` (cleared first).
    pub fn encode_late_joiner_snapshot_into(
        &self,
        peer_id: i32,
        synchronizers: &BTreeMap<NetObjectId, MultiplayerSynchronizer>,
        out: &mut Vec<u8>,
    ) -> Result<(), MultiplayerError> {
        let visible_count = self
            .entities
            .values()
            .filter(|e| {
                synchronizers
                    .get(&e.object_id)
                    .is_none_or(|sync| sync.is_visible_for(peer_id))
            })
            .count();

        let mut w = ScratchBitWriter::new(out);
        write_magic_version(&mut w, Self::SNAPSHOT_MAGIC, Self::SNAPSHOT_VERSION)?;
        w.write_signed_bits(self.authority_peer, 32)?;
        write_u64_bits(&mut w, self.next_object_id)?;
        w.write_compact_u32(visible_count as u32)?;

        for entity in self.entities.values() {
            let sync_opt = synchronizers.get(&entity.object_id);
            if sync_opt.is_some_and(|sync| !sync.is_visible_for(peer_id)) {
                continue;
            }
            write_u64_bits(&mut w, entity.object_id.0)?;
            write_string_bits(&mut w, &entity.scene_path)?;
            write_string_bits(&mut w, &entity.spawn_path)?;
            w.write_signed_bits(entity.authority_peer, 32)?;
            encode_ir_value(&mut w, &entity.custom_spawn_arg)?;

            if let Some(sync) = sync_opt {
                let props = sync.config.properties();
                let spawn_count = props.iter().filter(|p| p.spawn).count();
                w.write_compact_u32(spawn_count as u32)?;
                for (i, prop) in props.iter().enumerate() {
                    if prop.spawn {
                        write_string_bits(&mut w, &prop.path)?;
                        let val = sync.values.get(i).unwrap_or(&IrValue::Nil);
                        encode_ir_value(&mut w, val)?;
                    }
                }
            } else {
                w.write_compact_u32(entity.initial_properties.len() as u32)?;
                for (name, val) in &entity.initial_properties {
                    write_string_bits(&mut w, name)?;
                    encode_ir_value(&mut w, val)?;
                }
            }
        }

        Ok(())
    }

    /// Build a bitpacked late-joiner catchup snapshot for `peer_id` containing every
    /// visible active spawned entity and its `spawn == true` synchronizer state.
    pub fn encode_late_joiner_snapshot(
        &self,
        peer_id: i32,
        synchronizers: &BTreeMap<NetObjectId, MultiplayerSynchronizer>,
    ) -> Result<Vec<u8>, MultiplayerError> {
        let mut buf = Vec::with_capacity(256);
        self.encode_late_joiner_snapshot_into(peer_id, synchronizers, &mut buf)?;
        Ok(buf)
    }

    /// Apply a late-joiner catchup snapshot received from `sender_peer` on a joining client.
    pub fn apply_late_joiner_snapshot(
        &mut self,
        sender_peer: i32,
        snapshot_bytes: &[u8],
    ) -> Result<Vec<SpawnedNetEntity>, MultiplayerError> {
        if sender_peer != self.authority_peer {
            return Err(MultiplayerError::UnauthorizedSpawn {
                sender_peer,
                authority_peer: self.authority_peer,
            });
        }

        let mut r = BitPackReader::new(snapshot_bytes);
        read_magic_version(
            &mut r,
            Self::SNAPSHOT_MAGIC,
            Self::SNAPSHOT_VERSION,
            "bad late-joiner snapshot magic",
            "unsupported snapshot version",
        )?;
        let snap_auth = r.read_signed_bits(32)?;
        if snap_auth != self.authority_peer {
            return Err(MultiplayerError::UnauthorizedSpawn {
                sender_peer: snap_auth,
                authority_peer: self.authority_peer,
            });
        }
        let next_id = read_u64_bits(&mut r)?;
        let count = r.read_compact_u32()? as usize;
        if count > MAX_SNAPSHOT_ENTITIES {
            return Err(MultiplayerError::PayloadTooLarge {
                size: count,
                max: MAX_SNAPSHOT_ENTITIES,
            });
        }
        let max_entities_by_bits = r.bits_remaining() / MIN_SNAPSHOT_ENTITY_BITS;
        if count > max_entities_by_bits {
            return Err(MultiplayerError::CodecError(
                IrisNetError::UnexpectedEndOfStream,
            ));
        }

        // Decode and validate the entire snapshot before mutating spawner state, hooks, or events.
        let mut staged = Vec::with_capacity(count.min(max_entities_by_bits));
        for _ in 0..count {
            let object_id = NetObjectId(read_u64_bits(&mut r)?);
            let scene_path = read_string_bits(&mut r)?;
            if !self.is_scene_allowlisted(&scene_path) {
                return Err(MultiplayerError::SceneNotAllowlisted(scene_path));
            }
            let spawn_path = read_string_bits(&mut r)?;
            let authority_peer = r.read_signed_bits(32)?;
            let custom_spawn_arg = decode_ir_value(&mut r, 0)?;

            let prop_count = r.read_compact_u32()? as usize;
            if prop_count > MAX_SPAWN_PROPS {
                return Err(MultiplayerError::TooManyProperties {
                    max: MAX_SPAWN_PROPS,
                });
            }
            let max_props_by_bits = r.bits_remaining() / MIN_SNAPSHOT_PROPERTY_BITS;
            if prop_count > max_props_by_bits {
                return Err(MultiplayerError::CodecError(
                    IrisNetError::UnexpectedEndOfStream,
                ));
            }
            let mut initial_properties = Vec::with_capacity(prop_count.min(max_props_by_bits));
            for _ in 0..prop_count {
                let name = read_string_bits(&mut r)?;
                let val = decode_ir_value(&mut r, 0)?;
                initial_properties.push((name, val));
            }

            staged.push(SpawnedNetEntity {
                object_id,
                scene_path,
                spawn_path,
                authority_peer,
                custom_spawn_arg,
                initial_properties,
            });
        }

        // Exact EOF check: disallow extra trailing bytes or non-zero padding bits in final byte.
        let trailing_bits = r.bits_remaining();
        if trailing_bits >= 8 {
            return Err(MultiplayerError::InvalidPacket(
                "unexpected trailing bytes in late-joiner snapshot".into(),
            ));
        }
        if trailing_bits > 0 && r.read_bits(trailing_bits as u8)? != 0 {
            return Err(MultiplayerError::InvalidPacket(
                "non-zero trailing padding bits in late-joiner snapshot".into(),
            ));
        }

        // Atomic commit: every entity, allowlist check, property, and EOF check succeeded.
        for entity in &staged {
            self.entities.insert(entity.object_id, entity.clone());
            if let Some(hook) = &self.on_spawn {
                hook.call(entity);
            }
            self.events.push_back(SpawnerEvent::Spawned(entity.clone()));
        }

        self.next_object_id = self.next_object_id.max(next_id);
        Ok(staged)
    }
}

// ---------------------------------------------------------------------------
// 4. SceneMultiplayer Coordinator
// ---------------------------------------------------------------------------

/// High-level Godot `SceneMultiplayer` coordinator uniting [`RpcRouter`],
/// [`MultiplayerSpawner`], and per-entity [`MultiplayerSynchronizer`]s.
///
/// Mirrors `SceneMultiplayer` (`modules/multiplayer/scene_multiplayer.cpp`).
#[derive(Clone, Debug)]
pub struct SceneMultiplayer {
    pub rpc: RpcRouter,
    pub spawner: MultiplayerSpawner,
    pub synchronizers: BTreeMap<NetObjectId, MultiplayerSynchronizer>,
    connected_peers: BTreeSet<i32>,
    scratch_peers: Vec<i32>,
}

impl Default for SceneMultiplayer {
    fn default() -> Self {
        Self::new(SERVER_PEER_ID, "/root/World")
    }
}

impl SceneMultiplayer {
    /// Construct a [`SceneMultiplayer`] instance for `local_peer_id`.
    #[must_use]
    pub fn new(local_peer_id: i32, root_spawn_path: impl Into<String>) -> Self {
        Self {
            rpc: RpcRouter::new(local_peer_id),
            spawner: MultiplayerSpawner::new(root_spawn_path, SERVER_PEER_ID),
            synchronizers: BTreeMap::new(),
            connected_peers: BTreeSet::new(),
            scratch_peers: Vec::with_capacity(8),
        }
    }

    /// Connect a remote peer ID and register it with [`RpcRouter`].
    pub fn connect_peer(&mut self, peer_id: i32) -> Result<(), MultiplayerError> {
        self.rpc.add_peer(peer_id)?;
        self.connected_peers.insert(peer_id);
        Ok(())
    }

    /// Disconnect a remote peer ID.
    pub fn disconnect_peer(&mut self, peer_id: i32) {
        self.rpc.remove_peer(peer_id);
        self.connected_peers.remove(&peer_id);
    }

    /// Spawn an entity via [`MultiplayerSpawner`] and attach an optional [`SceneReplicationConfig`]
    /// synchronizer + RPC object entry atomically.
    pub fn spawn_synchronized_entity(
        &mut self,
        scene_path: &str,
        entity_authority_peer: i32,
        custom_spawn_arg: IrValue,
        initial_properties: Vec<(String, IrValue)>,
        sync_config: Option<SceneReplicationConfig>,
    ) -> Result<SpawnedNetEntity, MultiplayerError> {
        let entity = self.spawner.spawn(
            scene_path,
            entity_authority_peer,
            custom_spawn_arg,
            initial_properties.clone(),
        )?;
        let node_path = format!("{}/{}", self.spawner.spawn_path, entity.object_id.0);
        self.rpc
            .register_object(entity.object_id, &node_path, entity_authority_peer);

        if let Some(cfg) = sync_config {
            let mut sync = MultiplayerSynchronizer::new(
                entity.object_id,
                &node_path,
                entity_authority_peer,
                cfg,
            );
            for (k, v) in &initial_properties {
                let _ = sync.set_property(k, v.clone());
            }
            self.synchronizers.insert(entity.object_id, sync);
        }
        Ok(entity)
    }

    /// Despawn an entity and remove its synchronizer.
    pub fn despawn_entity(
        &mut self,
        object_id: NetObjectId,
    ) -> Result<SpawnedNetEntity, MultiplayerError> {
        self.synchronizers.remove(&object_id);
        self.spawner.despawn(object_id)
    }

    /// Poll all locally-authored [`MultiplayerSynchronizer`]s, passing borrowed packet slices
    /// directly to `emit` without allocating intermediate `Vec<SyncTransmission>` or `wire_bytes`.
    pub fn poll_synchronizers_with<F>(
        &mut self,
        tick: u64,
        dt: f64,
        mut emit: F,
    ) -> Result<(), MultiplayerError>
    where
        F: FnMut(i32, NetObjectId, u64, bool, u64, &[u8]) -> Result<(), MultiplayerError>,
    {
        self.scratch_peers.clear();
        self.scratch_peers
            .extend(self.connected_peers.iter().copied());
        let local = self.rpc.local_peer_id();
        for sync in self.synchronizers.values_mut() {
            if sync.authority_peer == local {
                sync.step_sync_with(tick, dt, &self.scratch_peers, &mut emit)?;
            }
        }
        Ok(())
    }

    /// Poll all [`MultiplayerSynchronizer`]s owned by `local_peer_id` into `out` (cleared first).
    pub fn poll_synchronizers_into(
        &mut self,
        tick: u64,
        dt: f64,
        out: &mut Vec<SyncTransmission>,
    ) -> Result<(), MultiplayerError> {
        out.clear();
        self.poll_synchronizers_with(
            tick,
            dt,
            |recipient_peer, object_id, tick, is_full_sync, changed_mask, wire_bytes| {
                out.push(SyncTransmission {
                    recipient_peer,
                    object_id,
                    tick,
                    is_full_sync,
                    changed_mask,
                    wire_bytes: wire_bytes.to_vec(),
                });
                Ok(())
            },
        )
    }

    /// Poll all [`MultiplayerSynchronizer`]s owned by `local_peer_id` for tick `tick`.
    pub fn poll_synchronizers(
        &mut self,
        tick: u64,
        dt: f64,
    ) -> Result<Vec<SyncTransmission>, MultiplayerError> {
        let mut all = Vec::new();
        self.poll_synchronizers_into(tick, dt, &mut all)?;
        Ok(all)
    }

    /// Hydrate a late-joining client from a server snapshot and attach local synchronizers.
    pub fn join_from_snapshot(
        &mut self,
        sender_peer: i32,
        snapshot_bytes: &[u8],
        template_config: &SceneReplicationConfig,
    ) -> Result<Vec<SpawnedNetEntity>, MultiplayerError> {
        let entities = self
            .spawner
            .apply_late_joiner_snapshot(sender_peer, snapshot_bytes)?;
        for entity in &entities {
            let node_path = format!("{}/{}", entity.spawn_path, entity.object_id.0);
            self.rpc
                .register_object(entity.object_id, &node_path, entity.authority_peer);
            let mut sync = MultiplayerSynchronizer::new(
                entity.object_id,
                &node_path,
                entity.authority_peer,
                template_config.clone(),
            );
            for (k, v) in &entity.initial_properties {
                let _ = sync.set_property(k, v.clone());
            }
            self.synchronizers.insert(entity.object_id, sync);
        }
        Ok(entities)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn rpc_authority_routing_call_local_and_validation_hooks() {
        let mut server = RpcRouter::new(SERVER_PEER_ID);
        server.add_peer(2).unwrap();
        server.add_peer(3).unwrap();

        let mut client2 = RpcRouter::new(2);
        client2.add_peer(SERVER_PEER_ID).unwrap();

        let obj_id = NetObjectId(42);
        server.register_object(obj_id, "/root/Player2", 2);
        client2.register_object(obj_id, "/root/Player2", 2);

        // Authority-only RPC on object owned by peer 2
        let auth_cfg = RpcConfig::new(
            "apply_damage",
            RpcMode::Authority,
            RpcTransferMode::Reliable,
            true,
            1,
        );
        // AnyPeer RPC with validation hook & no call_local
        let input_cfg = RpcConfig::new(
            "chat_emote",
            RpcMode::AnyPeer,
            RpcTransferMode::UnreliableOrdered,
            false,
            2,
        )
        .with_max_payload_bytes(128);

        server.register_rpc(obj_id, auth_cfg.clone()).unwrap();
        server.register_rpc(obj_id, input_cfg.clone()).unwrap();
        client2.register_rpc(obj_id, auth_cfg).unwrap();
        client2.register_rpc(obj_id, input_cfg).unwrap();

        // Validator rejects negative damage
        let damage_validator = RpcValidator::new(|pkt| {
            if let Some(IrValue::I64(dmg)) = pkt.args.first()
                && *dmg < 0
            {
                return Err(MultiplayerError::ValidationFailed("negative damage".into()));
            }
            Ok(())
        });
        server
            .set_method_validator(obj_id, "apply_damage", damage_validator)
            .unwrap();

        // Server (peer 1) cannot invoke Authority RPC owned by peer 2
        let err = server
            .call_rpc(
                obj_id,
                TARGET_PEER_BROADCAST,
                "apply_damage",
                vec![IrValue::I64(10)],
            )
            .unwrap_err();
        assert!(matches!(err, MultiplayerError::UnauthorizedRpc { .. }));

        // Peer 2 (authority) broadcasts apply_damage -> call_local queues locally + delivers to peer 1
        let deliveries = client2
            .call_rpc(
                obj_id,
                TARGET_PEER_BROADCAST,
                "apply_damage",
                vec![IrValue::I64(25)],
            )
            .unwrap();
        assert_eq!(deliveries.len(), 2);
        assert_eq!(client2.drain_local_inbox().len(), 1);

        let remote_pkt = deliveries.iter().find(|d| !d.is_local).unwrap();
        let recv = server
            .receive_rpc(2, &remote_pkt.wire_bytes)
            .expect("valid authority RPC accepted");
        assert_eq!(recv.args, vec![IrValue::I64(25)]);
        assert_eq!(recv.channel, 1);
        assert_eq!(recv.transfer_mode, RpcTransferMode::Reliable);

        // Spoofed sender peer rejected
        let spoof_err = server.receive_rpc(3, &remote_pkt.wire_bytes).unwrap_err();
        assert!(matches!(
            spoof_err,
            MultiplayerError::UnauthorizedRpc { .. }
        ));

        // Negative damage rejected by validator
        let bad_deliv = client2
            .call_rpc(
                obj_id,
                SERVER_PEER_ID,
                "apply_damage",
                vec![IrValue::I64(-5)],
            )
            .unwrap();
        let val_err = server.receive_rpc(2, &bad_deliv[0].wire_bytes).unwrap_err();
        assert!(matches!(val_err, MultiplayerError::ValidationFailed(_)));

        // Exclude peer routing (-2 excludes peer 2 from server broadcast)
        server
            .register_rpc(
                obj_id,
                RpcConfig::new(
                    "world_announce",
                    RpcMode::AnyPeer,
                    RpcTransferMode::Reliable,
                    false,
                    0,
                ),
            )
            .unwrap();
        let excl = server
            .call_rpc(
                obj_id,
                -2,
                "world_announce",
                vec![IrValue::String("go".into())],
            )
            .unwrap();
        assert_eq!(excl.len(), 1);
        assert_eq!(excl[0].recipient_peer, 3);
    }

    #[test]
    fn synchronizer_bitmask_delta_quantization_visibility_and_rollback() {
        let mut cfg = SceneReplicationConfig::new();
        cfg.add_property(ReplicatedPropertyConfig::new(
            "position",
            true,
            ReplicationMode::OnChange,
            PropertyQuantization::QuantizedVec3 {
                min: [-100.0, -100.0, -100.0],
                max: [100.0, 100.0, 100.0],
                bits_per_axis: 16,
            },
        ))
        .unwrap();
        cfg.add_property(ReplicatedPropertyConfig::new(
            "rotation",
            true,
            ReplicationMode::OnChange,
            PropertyQuantization::Smallest3Quat48,
        ))
        .unwrap();
        cfg.add_property(ReplicatedPropertyConfig::new(
            "heartbeat",
            false,
            ReplicationMode::Always,
            PropertyQuantization::Exact,
        ))
        .unwrap();
        cfg.add_property(ReplicatedPropertyConfig::new(
            "local_only",
            false,
            ReplicationMode::Never,
            PropertyQuantization::Exact,
        ))
        .unwrap();

        let obj_id = NetObjectId(7);
        let mut server_sync =
            MultiplayerSynchronizer::new(obj_id, "/root/Avatar", SERVER_PEER_ID, cfg.clone());
        server_sync.replication_interval = 0.1; // 10 Hz Always cadence
        server_sync.delta_interval = 0.0; // Every tick OnChange
        server_sync
            .set_property("position", IrValue::Vec3([1.5, 2.0, -3.5]))
            .unwrap();
        server_sync
            .set_property("rotation", IrValue::Quat([0.0, 0.0, 0.0, 1.0]))
            .unwrap();
        server_sync
            .set_property("heartbeat", IrValue::I64(1))
            .unwrap();

        let mut client2_sync =
            MultiplayerSynchronizer::new(obj_id, "/root/Avatar", SERVER_PEER_ID, cfg.clone());
        let mut client3_sync =
            MultiplayerSynchronizer::new(obj_id, "/root/Avatar", SERVER_PEER_ID, cfg);

        // Hide entity from peer 3 initially
        server_sync.set_visibility_for(3, false);

        // Tick 1 (dt = 0.02): Peer 2 gets full sync (bits 0, 1, 2; bit 3 is Never); Peer 3 gets nothing
        let tx1 = server_sync.step_sync(1, 0.02, &[2, 3]).unwrap();
        assert_eq!(tx1.len(), 1);
        assert_eq!(tx1[0].recipient_peer, 2);
        assert!(tx1[0].is_full_sync);
        assert_eq!(tx1[0].changed_mask, 0b0111);

        let rec1 = client2_sync
            .apply_sync_packet(SERVER_PEER_ID, &tx1[0].wire_bytes)
            .unwrap();
        assert_eq!(
            rec1.changed_paths,
            vec!["position", "rotation", "heartbeat"]
        );
        server_sync.ack_peer_tick(2, 1);

        // Tick 2 (dt = 0.02, rep_accum < 0.1): only position changes -> bitmask 0b0001 only!
        server_sync
            .set_property("position", IrValue::Vec3([4.25, 2.0, -3.5]))
            .unwrap();
        let tx2 = server_sync.step_sync(2, 0.02, &[2, 3]).unwrap();
        assert_eq!(tx2.len(), 1);
        assert!(!tx2[0].is_full_sync);
        assert_eq!(tx2[0].changed_mask, 0b0001);
        assert!(tx2[0].wire_bytes.len() < tx1[0].wire_bytes.len());

        let rec2 = client2_sync
            .apply_sync_packet(SERVER_PEER_ID, &tx2[0].wire_bytes)
            .unwrap();
        assert_eq!(rec2.changed_paths, vec!["position"]);
        server_sync.ack_peer_tick(2, 2);

        // Tick 3 (dt = 0.02): zero changes & Always not due -> zero bytes transmitted!
        let tx3 = server_sync.step_sync(3, 0.02, &[2, 3]).unwrap();
        assert!(tx3.is_empty());

        // Rollback to tick 1: restores position to [1.5, 2.0, -3.5], invalidates peer 2's tick-2 ACK,
        // and makes peer 3 visible -> both peers get synchronized cleanly at tick 4!
        server_sync.rollback_to_tick(1).unwrap();
        server_sync.set_visibility_for(3, true);
        let tx4 = server_sync.step_sync(4, 0.02, &[2, 3]).unwrap();
        assert_eq!(tx4.len(), 2);

        for tx in &tx4 {
            if tx.recipient_peer == 2 {
                client2_sync
                    .apply_sync_packet(SERVER_PEER_ID, &tx.wire_bytes)
                    .unwrap();
            } else {
                client3_sync
                    .apply_sync_packet(SERVER_PEER_ID, &tx.wire_bytes)
                    .unwrap();
            }
        }
        if let Some(IrValue::Vec3(p2)) = client2_sync.get_property("position") {
            assert!((p2[0] - 1.5).abs() < 0.01);
        } else {
            panic!("missing client2 position");
        }
        if let Some(IrValue::Vec3(p3)) = client3_sync.get_property("position") {
            assert!((p3[0] - 1.5).abs() < 0.01);
        } else {
            panic!("missing client3 position");
        }
    }

    #[test]
    fn spawner_allowlist_hooks_and_late_joiner_catchup() {
        let spawn_calls = Arc::new(AtomicUsize::new(0));
        let despawn_calls = Arc::new(AtomicUsize::new(0));
        let sc = Arc::clone(&spawn_calls);
        let dc = Arc::clone(&despawn_calls);

        let mut host = SceneMultiplayer::new(SERVER_PEER_ID, "/root/Entities");
        host.spawner.spawn_limit = 4;
        host.spawner
            .add_spawnable_scene("res://prefabs/enemy.tscn", Some(2));
        host.spawner
            .add_spawnable_scene("res://prefabs/crate.tscn", None);
        host.spawner.set_lifecycle_hooks(
            Some(SpawnLifecycleHook::new(move |_| {
                sc.fetch_add(1, Ordering::Relaxed);
            })),
            Some(SpawnLifecycleHook::new(move |_| {
                dc.fetch_add(1, Ordering::Relaxed);
            })),
        );

        // Unlisted scene rejected
        let unlisted = host.spawn_synchronized_entity(
            "res://prefabs/hacked.tscn",
            SERVER_PEER_ID,
            IrValue::Nil,
            vec![],
            None,
        );
        assert!(matches!(
            unlisted,
            Err(MultiplayerError::SceneNotAllowlisted(_))
        ));

        let mut sync_cfg = SceneReplicationConfig::new();
        sync_cfg
            .add_property(ReplicatedPropertyConfig::new(
                "hp",
                true,
                ReplicationMode::OnChange,
                PropertyQuantization::Exact,
            ))
            .unwrap();
        sync_cfg
            .add_property(ReplicatedPropertyConfig::new(
                "secret_ai_state",
                false, // Excluded from initial spawn snapshot
                ReplicationMode::Never,
                PropertyQuantization::Exact,
            ))
            .unwrap();

        let e1 = host
            .spawn_synchronized_entity(
                "res://prefabs/enemy.tscn",
                SERVER_PEER_ID,
                IrValue::String("goblin".into()),
                vec![
                    ("hp".into(), IrValue::I64(80)),
                    ("secret_ai_state".into(), IrValue::I64(99)),
                ],
                Some(sync_cfg.clone()),
            )
            .unwrap();
        let e2 = host
            .spawn_synchronized_entity(
                "res://prefabs/enemy.tscn",
                SERVER_PEER_ID,
                IrValue::String("orc".into()),
                vec![("hp".into(), IrValue::I64(150))],
                Some(sync_cfg.clone()),
            )
            .unwrap();
        assert_eq!(e1.object_id, NetObjectId(1));
        assert_eq!(e2.object_id, NetObjectId(2));
        assert_eq!(spawn_calls.load(Ordering::Relaxed), 2);

        // Third enemy exceeds per-scene max_instances = 2
        let cap_err = host.spawn_synchronized_entity(
            "res://prefabs/enemy.tscn",
            SERVER_PEER_ID,
            IrValue::Nil,
            vec![],
            None,
        );
        assert!(matches!(
            cap_err,
            Err(MultiplayerError::SpawnLimitReached { limit: 2 })
        ));

        // Hide e2 from late joiner peer 5 -> snapshot must contain e1 only with hp=80 (no secret_ai_state)
        host.synchronizers
            .get_mut(&e2.object_id)
            .unwrap()
            .set_visibility_for(5, false);
        let snap = host
            .spawner
            .encode_late_joiner_snapshot(5, &host.synchronizers)
            .unwrap();

        let mut late_client = SceneMultiplayer::new(5, "/root/Entities");
        late_client
            .spawner
            .add_spawnable_scene("res://prefabs/enemy.tscn", Some(2));
        let hydrated = late_client
            .join_from_snapshot(SERVER_PEER_ID, &snap, &sync_cfg)
            .unwrap();
        assert_eq!(hydrated.len(), 1);
        assert_eq!(hydrated[0].object_id, e1.object_id);
        assert_eq!(
            late_client
                .synchronizers
                .get(&e1.object_id)
                .unwrap()
                .get_property("hp"),
            Some(&IrValue::I64(80))
        );
        assert_eq!(
            late_client
                .synchronizers
                .get(&e1.object_id)
                .unwrap()
                .get_property("secret_ai_state"),
            Some(&IrValue::Nil)
        );

        // Despawn e1 invokes despawn hook and removes entity + synchronizer
        host.despawn_entity(e1.object_id).unwrap();
        assert_eq!(despawn_calls.load(Ordering::Relaxed), 1);
        assert_eq!(host.spawner.spawned_count(), 1);
        assert!(!host.synchronizers.contains_key(&e1.object_id));
    }

    #[test]
    fn synchronizer_quantization_deadband_quat48_and_visibility_filter() {
        let mut cfg = SceneReplicationConfig::new();
        cfg.add_property(ReplicatedPropertyConfig::new(
            "energy",
            true,
            ReplicationMode::OnChange,
            PropertyQuantization::QuantizedFloat {
                min: 0.0,
                max: 100.0,
                bits: 10, // step ~0.0977
            },
        ))
        .unwrap();
        cfg.add_property(ReplicatedPropertyConfig::new(
            "orient",
            true,
            ReplicationMode::OnChange,
            PropertyQuantization::Smallest3Quat48,
        ))
        .unwrap();

        let obj_id = NetObjectId(99);
        let mut auth =
            MultiplayerSynchronizer::new(obj_id, "/root/Drone", SERVER_PEER_ID, cfg.clone());
        let mut peer2 = MultiplayerSynchronizer::new(obj_id, "/root/Drone", SERVER_PEER_ID, cfg);

        // Dynamic visibility filter permits only even peer IDs
        auth.set_visibility_filter(Some(VisibilityFilter::new(|peer, _| peer % 2 == 0)));

        let rot = [0.0_f32, 0.70710677, 0.0, 0.70710677];
        auth.set_property("energy", IrValue::F64(50.0)).unwrap();
        auth.set_property("orient", IrValue::Quat(rot)).unwrap();

        // Tick 1: peer 2 receives full sync; peer 3 filtered out
        let tx1 = auth.step_sync(1, 0.016, &[2, 3]).unwrap();
        assert_eq!(tx1.len(), 1);
        assert_eq!(tx1[0].recipient_peer, 2);
        peer2
            .apply_sync_packet(SERVER_PEER_ID, &tx1[0].wire_bytes)
            .unwrap();

        if let Some(IrValue::Quat(q_out)) = peer2.get_property("orient") {
            let dot =
                (rot[0] * q_out[0] + rot[1] * q_out[1] + rot[2] * q_out[2] + rot[3] * q_out[3])
                    .abs();
            assert!(dot > 0.9999, "Smallest3Quat48 geodesic accuracy dot={dot}");
        } else {
            panic!("missing orient property");
        }

        // Sub-quantization noise (0.005 << 0.0977 LSB) must NOT trigger OnChange packet
        auth.set_property("energy", IrValue::F64(50.005)).unwrap();
        let tx2 = auth.step_sync(2, 0.016, &[2, 3]).unwrap();
        assert!(
            tx2.is_empty(),
            "Sub-LSB float jitter must be suppressed by quantization deadband"
        );

        // Significant change (> 1 LSB) triggers delta mask 0b01 only
        auth.set_property("energy", IrValue::F64(75.0)).unwrap();
        let tx3 = auth.step_sync(3, 0.016, &[2, 3]).unwrap();
        assert_eq!(tx3.len(), 1);
        assert_eq!(tx3[0].changed_mask, 0b01);
        peer2
            .apply_sync_packet(SERVER_PEER_ID, &tx3[0].wire_bytes)
            .unwrap();
        if let Some(IrValue::F64(e)) = peer2.get_property("energy") {
            assert!((*e - 75.0).abs() < 0.2);
        } else {
            panic!("missing energy property");
        }
    }

    #[test]
    fn steady_state_sync_rollback_and_rpc_scratch_reuse_zero_reallocation() {
        let mut cfg = SceneReplicationConfig::new();
        cfg.add_property(ReplicatedPropertyConfig::new(
            "pos",
            true,
            ReplicationMode::Always,
            PropertyQuantization::Exact,
        ))
        .unwrap();

        let obj_id = NetObjectId(77);
        let mut auth =
            MultiplayerSynchronizer::new(obj_id, "/root/Hero", SERVER_PEER_ID, cfg.clone());
        let mut client = MultiplayerSynchronizer::new(obj_id, "/root/Hero", SERVER_PEER_ID, cfg);
        auth.set_property("pos", IrValue::Vec3([1.0, 2.0, 3.0]))
            .unwrap();

        // Warmup past max_rollback_snapshots (64) + receipt String capacity.
        let mut receipt = SyncApplyReceipt {
            object_id: obj_id,
            tick: 0,
            is_full_sync: false,
            changed_mask: 0,
            changed_paths: Vec::new(),
        };
        for tick in 1..=70u64 {
            auth.set_property("pos", IrValue::Vec3([tick as f32, 0.0, 0.0]))
                .unwrap();
            auth.step_sync_with(tick, 0.016, &[2], |_, _, _, _, _, wire| {
                client.apply_sync_packet_into(SERVER_PEER_ID, wire, &mut receipt)
            })
            .unwrap();
        }

        let wire_ptr = auth.wire_scratch.as_ptr();
        let wire_cap = auth.wire_scratch.capacity();
        let oldest_slot_ptr = auth.rollback_history[0].1.as_ptr();
        let receipt_vec_ptr = receipt.changed_paths.as_ptr();
        let receipt_str_ptr = receipt.changed_paths[0].as_ptr();
        let mut saw_recycled_slot = false;

        for tick in 71..=200u64 {
            auth.set_property("pos", IrValue::Vec3([tick as f32, 1.0, 2.0]))
                .unwrap();
            auth.step_sync_with(tick, 0.016, &[2], |_, _, _, _, _, wire| {
                client.apply_sync_packet_into(SERVER_PEER_ID, wire, &mut receipt)
            })
            .unwrap();
            assert_eq!(auth.wire_scratch.as_ptr(), wire_ptr);
            assert_eq!(auth.wire_scratch.capacity(), wire_cap);
            assert_eq!(receipt.changed_paths.as_ptr(), receipt_vec_ptr);
            assert_eq!(receipt.changed_paths[0].as_ptr(), receipt_str_ptr);
            if auth.rollback_history.back().unwrap().1.as_ptr() == oldest_slot_ptr {
                saw_recycled_slot = true;
            }
        }
        assert!(
            saw_recycled_slot,
            "rollback ring must recycle popped Vec<IrValue>"
        );

        // Verify ScratchBitWriter RPC scratch reuse matches BitPackReader decoding cleanly.
        let mut router = RpcRouter::new(SERVER_PEER_ID);
        router.add_peer(2).unwrap();
        router.register_object(obj_id, "/root/Hero", SERVER_PEER_ID);
        router
            .register_rpc(
                obj_id,
                RpcConfig::new(
                    "move_to",
                    RpcMode::Authority,
                    RpcTransferMode::Unreliable,
                    false,
                    0,
                ),
            )
            .unwrap();
        router
            .call_rpc_wire(obj_id, 2, "move_to", vec![IrValue::I64(1)], |_, _, _, _| {
                Ok(())
            })
            .unwrap();
        let rpc_ptr = router.wire_scratch.as_ptr();
        let rpc_cap = router.wire_scratch.capacity();
        for i in 2..=64i64 {
            let mut decoded = None;
            router
                .call_rpc_wire(
                    obj_id,
                    2,
                    "move_to",
                    vec![IrValue::I64(i)],
                    |_, _, _, wire| {
                        decoded = Some(RpcPacket::decode_bytes(wire)?);
                        Ok(())
                    },
                )
                .unwrap();
            assert_eq!(decoded.unwrap().args, vec![IrValue::I64(i)]);
            assert_eq!(router.wire_scratch.as_ptr(), rpc_ptr);
            assert_eq!(router.wire_scratch.capacity(), rpc_cap);
        }
    }

    #[test]
    fn late_joiner_snapshot_rejects_hostile_entity_and_property_counts_without_oom() {
        let mut spawner = MultiplayerSpawner::new("/root/World", SERVER_PEER_ID);
        spawner.add_spawnable_scene("res://hero.fscn", None);

        // 1. Huge declared entity count (u32::MAX) in a tiny buffer must fail cleanly before Vec::with_capacity.
        let mut hostile_count = Vec::new();
        {
            let mut w = ScratchBitWriter::new(&mut hostile_count);
            write_magic_version(
                &mut w,
                MultiplayerSpawner::SNAPSHOT_MAGIC,
                MultiplayerSpawner::SNAPSHOT_VERSION,
            )
            .unwrap();
            w.write_signed_bits(SERVER_PEER_ID, 32).unwrap();
            write_u64_bits(&mut w, 10).unwrap();
            w.write_compact_u32(u32::MAX).unwrap();
        }
        assert!(matches!(
            spawner.apply_late_joiner_snapshot(SERVER_PEER_ID, &hostile_count),
            Err(MultiplayerError::PayloadTooLarge { .. })
        ));

        // 2. Declared entity count within ceiling (1000) but exceeding remaining bits fails with EOF before alloc.
        let mut truncated_entities = Vec::new();
        {
            let mut w = ScratchBitWriter::new(&mut truncated_entities);
            write_magic_version(
                &mut w,
                MultiplayerSpawner::SNAPSHOT_MAGIC,
                MultiplayerSpawner::SNAPSHOT_VERSION,
            )
            .unwrap();
            w.write_signed_bits(SERVER_PEER_ID, 32).unwrap();
            write_u64_bits(&mut w, 10).unwrap();
            w.write_compact_u32(1000).unwrap();
        }
        assert!(matches!(
            spawner.apply_late_joiner_snapshot(SERVER_PEER_ID, &truncated_entities),
            Err(MultiplayerError::CodecError(
                IrisNetError::UnexpectedEndOfStream
            ))
        ));

        // 3. Huge declared initial_properties count (u32::MAX) fails cleanly before Vec::with_capacity.
        let mut hostile_props = Vec::new();
        {
            let mut w = ScratchBitWriter::new(&mut hostile_props);
            write_magic_version(
                &mut w,
                MultiplayerSpawner::SNAPSHOT_MAGIC,
                MultiplayerSpawner::SNAPSHOT_VERSION,
            )
            .unwrap();
            w.write_signed_bits(SERVER_PEER_ID, 32).unwrap();
            write_u64_bits(&mut w, 10).unwrap();
            w.write_compact_u32(1).unwrap();
            write_u64_bits(&mut w, 1).unwrap();
            write_string_bits(&mut w, "res://hero.fscn").unwrap();
            write_string_bits(&mut w, "/root/World").unwrap();
            w.write_signed_bits(SERVER_PEER_ID, 32).unwrap();
            encode_ir_value(&mut w, &IrValue::Nil).unwrap();
            w.write_compact_u32(u32::MAX).unwrap();
        }
        assert!(matches!(
            spawner.apply_late_joiner_snapshot(SERVER_PEER_ID, &hostile_props),
            Err(MultiplayerError::TooManyProperties { .. })
        ));
    }

    #[test]
    fn late_joiner_snapshot_enforces_payload_authority_atomicity_and_exact_eof() {
        let spawn_hooks = Arc::new(AtomicUsize::new(0));
        let sh = Arc::clone(&spawn_hooks);

        let mut spawner = MultiplayerSpawner::new("/root/World", SERVER_PEER_ID);
        spawner.add_spawnable_scene("res://hero.fscn", None);
        spawner.set_lifecycle_hooks(
            Some(SpawnLifecycleHook::new(move |_| {
                sh.fetch_add(1, Ordering::Relaxed);
            })),
            None,
        );

        // 1. Spoofed snap_auth inside payload rejected even if outer sender_peer matches authority.
        let mut spoofed_auth = Vec::new();
        {
            let mut w = ScratchBitWriter::new(&mut spoofed_auth);
            write_magic_version(
                &mut w,
                MultiplayerSpawner::SNAPSHOT_MAGIC,
                MultiplayerSpawner::SNAPSHOT_VERSION,
            )
            .unwrap();
            w.write_signed_bits(99, 32).unwrap(); // Forged authority peer
            write_u64_bits(&mut w, 5).unwrap();
            w.write_compact_u32(0).unwrap();
        }
        assert!(matches!(
            spawner.apply_late_joiner_snapshot(SERVER_PEER_ID, &spoofed_auth),
            Err(MultiplayerError::UnauthorizedSpawn {
                sender_peer: 99,
                authority_peer: SERVER_PEER_ID,
            })
        ));
        assert_eq!(spawner.spawned_count(), 0);
        assert_eq!(spawn_hooks.load(Ordering::Relaxed), 0);
        assert!(spawner.drain_events().is_empty());

        // 2. Mid-packet invalid entity (entity #1 valid, entity #2 not allowlisted):
        //    must reject atomically leaving entities, next_object_id, hooks, and events untouched.
        let mut mid_invalid = Vec::new();
        {
            let mut w = ScratchBitWriter::new(&mut mid_invalid);
            write_magic_version(
                &mut w,
                MultiplayerSpawner::SNAPSHOT_MAGIC,
                MultiplayerSpawner::SNAPSHOT_VERSION,
            )
            .unwrap();
            w.write_signed_bits(SERVER_PEER_ID, 32).unwrap();
            write_u64_bits(&mut w, 42).unwrap();
            w.write_compact_u32(2).unwrap();

            // Entity 1: completely valid
            write_u64_bits(&mut w, 1).unwrap();
            write_string_bits(&mut w, "res://hero.fscn").unwrap();
            write_string_bits(&mut w, "/root/World").unwrap();
            w.write_signed_bits(SERVER_PEER_ID, 32).unwrap();
            encode_ir_value(&mut w, &IrValue::I64(7)).unwrap();
            w.write_compact_u32(1).unwrap();
            write_string_bits(&mut w, "hp").unwrap();
            encode_ir_value(&mut w, &IrValue::I64(100)).unwrap();

            // Entity 2: unlisted scene!
            write_u64_bits(&mut w, 2).unwrap();
            write_string_bits(&mut w, "res://evil.fscn").unwrap();
            write_string_bits(&mut w, "/root/World").unwrap();
            w.write_signed_bits(SERVER_PEER_ID, 32).unwrap();
            encode_ir_value(&mut w, &IrValue::Nil).unwrap();
            w.write_compact_u32(0).unwrap();
        }
        assert!(matches!(
            spawner.apply_late_joiner_snapshot(SERVER_PEER_ID, &mid_invalid),
            Err(MultiplayerError::SceneNotAllowlisted(ref s)) if s == "res://evil.fscn"
        ));
        assert_eq!(spawner.spawned_count(), 0);
        assert_eq!(spawner.next_object_id, 1);
        assert_eq!(spawn_hooks.load(Ordering::Relaxed), 0);
        assert!(spawner.drain_events().is_empty());

        // 3. Valid single-entity snapshot with trailing garbage byte must reject atomically.
        let mut host = MultiplayerSpawner::new("/root/World", SERVER_PEER_ID);
        host.add_spawnable_scene("res://hero.fscn", None);
        host.spawn(
            "res://hero.fscn",
            SERVER_PEER_ID,
            IrValue::Nil,
            vec![("hp".into(), IrValue::I64(100))],
        )
        .unwrap();
        let valid_snap = host
            .encode_late_joiner_snapshot(2, &BTreeMap::new())
            .unwrap();
        let mut trailing_byte = valid_snap.clone();
        trailing_byte.push(0x00);
        assert!(matches!(
            spawner.apply_late_joiner_snapshot(SERVER_PEER_ID, &trailing_byte),
            Err(MultiplayerError::InvalidPacket(_))
        ));
        assert_eq!(spawner.spawned_count(), 0);
        assert_eq!(spawn_hooks.load(Ordering::Relaxed), 0);
        assert!(spawner.drain_events().is_empty());

        // 4. Clean valid snapshot applies atomically and fires hook/event once.
        let applied = spawner
            .apply_late_joiner_snapshot(SERVER_PEER_ID, &valid_snap)
            .unwrap();
        assert_eq!(applied.len(), 1);
        assert_eq!(spawner.spawned_count(), 1);
        assert_eq!(spawn_hooks.load(Ordering::Relaxed), 1);
        assert_eq!(spawner.drain_events().len(), 1);

        // 5. Twin check: truncated RpcPacket declaring 16 args in tiny buffer fails fast with EOF.
        let mut trunc_rpc = Vec::new();
        {
            let mut w = ScratchBitWriter::new(&mut trunc_rpc);
            write_magic_version(&mut w, RpcPacket::MAGIC, RpcPacket::VERSION).unwrap();
            write_u64_bits(&mut w, 1).unwrap();
            write_string_bits(&mut w, "ping").unwrap();
            w.write_signed_bits(1, 32).unwrap();
            w.write_signed_bits(0, 32).unwrap();
            w.write_bits(2, 2).unwrap();
            w.write_bits(0, 8).unwrap();
            w.write_compact_u32(1).unwrap();
            w.write_bits(16, 5).unwrap(); // 16 args declared, 0 payload bits left
        }
        assert!(matches!(
            RpcPacket::decode_bytes(&trunc_rpc),
            Err(MultiplayerError::CodecError(
                IrisNetError::UnexpectedEndOfStream
            ))
        ));
    }
}
