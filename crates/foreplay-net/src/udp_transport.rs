// SPDX-License-Identifier: MPL-2.0
//! Clean-room ENet-style UDP Reliability, Fragmentation & Channel Transport (`foreplay-net`).
//!
//! Mirrors `ENetMultiplayerPeer` (`modules/enet/enet_multiplayer_peer.cpp`) and ENet protocol
//! reliability framing using pure Rust `std::net::UdpSocket` with zero `unsafe`:
//! - Non-blocking `UdpSocket` server/client endpoints with cryptographic-nonce handshake
//!   (`ConnectSyn` -> `Challenge` -> `ConnectAck` -> `ConnectedConfirm`) and keepalive RTT/RTO estimation.
//! - Multi-channel transport matching [`RpcTransferMode`]:
//!   - [`RpcTransferMode::Unreliable`]: sequenced datagram delivery with stale window drop-old.
//!   - [`RpcTransferMode::UnreliableOrdered`]: latest-per-channel ordering dropping stale/out-of-order frames.
//!   - [`RpcTransferMode::Reliable`]: 32-bit ACK/SACK bitfield, RFC 6298-style RTT + RTO exponential
//!     backoff retransmission, sliding send window, duplicate suppression, and strictly ordered delivery.
//! - Automatic MTU fragmentation & per-channel reassembly for payloads exceeding `mtu_payload_bytes`.
//! - Direct [`UdpMultiplayerPeer::poll_into_scene_multiplayer`] bridge pumping `@rpc` calls and
//!   [`MultiplayerSynchronizer`] quantized deltas across real OS sockets.

use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::io::ErrorKind;
use std::net::{IpAddr, SocketAddr, SocketAddrV4, SocketAddrV6, UdpSocket};
use std::time::{Duration, Instant};

use crate::godot_multiplayer::{
    MultiplayerError, NetObjectId, RpcDelivery, RpcPacket, RpcTransferMode, SERVER_PEER_ID,
    SceneMultiplayer, SyncApplyReceipt, SyncTransmission, TARGET_PEER_BROADCAST,
};
use crate::iris_quantized::BitPackReader;
use foreplay_ir::IrValue;

const WIRE_MAGIC: [u8; 4] = *b"FPU1";
const MAX_DATAGRAM_BYTES: usize = 2048;
const MAX_UNRELIABLE_REORDER_LAG: u32 = 16;
const MAX_REASSEMBLY_PENDING_MESSAGES: usize = 32;
const HANDSHAKE_RETRY_INTERVAL: Duration = Duration::from_millis(40);
const HANDSHAKE_MAX_RETRIES: u32 = 25;
const MAX_PENDING_CHALLENGES: usize = 4096;
const MAX_PENDING_CHALLENGES_PER_IP: usize = 32;
const PENDING_CHALLENGE_TTL: Duration = Duration::from_secs(10);
const MAX_PENDING_PINGS_PER_PEER: usize = 16;

/// Wire packet opcodes for [`UdpMultiplayerPeer`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
enum WireKind {
    ConnectSyn = 1,
    Challenge = 2,
    ConnectAck = 3,
    ConnectedConfirm = 4,
    Disconnect = 5,
    Ping = 6,
    Pong = 7,
    AckOnly = 8,
    Data = 9,
}

impl WireKind {
    const fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::ConnectSyn),
            2 => Some(Self::Challenge),
            3 => Some(Self::ConnectAck),
            4 => Some(Self::ConnectedConfirm),
            5 => Some(Self::Disconnect),
            6 => Some(Self::Ping),
            7 => Some(Self::Pong),
            8 => Some(Self::AckOnly),
            9 => Some(Self::Data),
            _ => None,
        }
    }
}

/// Role of a [`UdpMultiplayerPeer`] endpoint.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum UdpPeerRole {
    Server,
    Client,
}

/// Connection lifecycle state exposed for diagnostics and handshake checks.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum UdpConnectionStatus {
    Connecting,
    Connected,
    Disconnected,
}

/// Errors produced by [`UdpMultiplayerPeer`] configuration, socket I/O, or protocol framing.
#[derive(Debug)]
pub enum UdpTransportError {
    Io(std::io::Error),
    Multiplayer(MultiplayerError),
    InvalidConfig(&'static str),
    InvalidPacket(String),
    NotConnected,
    PeerNotFound(i32),
    TooManyPeers { max: usize },
    PayloadTooLarge { size: usize, max: usize },
}

impl fmt::Display for UdpTransportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "UDP socket I/O error: {e}"),
            Self::Multiplayer(e) => write!(f, "multiplayer codec error: {e}"),
            Self::InvalidConfig(msg) => write!(f, "invalid UDP transport config: {msg}"),
            Self::InvalidPacket(msg) => write!(f, "malformed UDP datagram: {msg}"),
            Self::NotConnected => write!(f, "UDP endpoint is not yet connected"),
            Self::PeerNotFound(id) => write!(f, "peer {id} is not connected"),
            Self::TooManyPeers { max } => write!(f, "server reached max peer capacity ({max})"),
            Self::PayloadTooLarge { size, max } => {
                write!(
                    f,
                    "payload {size} bytes exceeds max message ceiling {max} bytes"
                )
            }
        }
    }
}

impl std::error::Error for UdpTransportError {}

impl From<std::io::Error> for UdpTransportError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}

impl From<MultiplayerError> for UdpTransportError {
    fn from(value: MultiplayerError) -> Self {
        Self::Multiplayer(value)
    }
}

/// Tunable configuration parameters for [`UdpMultiplayerPeer`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct UdpTransportConfig {
    /// Maximum fragment payload size in bytes per UDP datagram (header overhead added on top).
    pub mtu_payload_bytes: usize,
    /// Maximum total bytes permitted per logical fragmented message.
    pub max_message_bytes: usize,
    /// Maximum reliable frames simultaneously in flight per `(peer, channel)`.
    pub max_send_window: usize,
    /// Initial retransmission timeout before first RTT measurement.
    pub initial_rto: Duration,
    /// Minimum clamped RTO.
    pub min_rto: Duration,
    /// Maximum exponential-backoff RTO ceiling.
    pub max_rto: Duration,
    /// Interval between keepalive pings.
    pub keepalive_interval: Duration,
    /// Inactivity duration after which a silent peer is timed out.
    pub peer_timeout: Duration,
    /// Maximum connected remote peers on a server.
    pub max_clients: usize,
    /// Number of independent transport channels (`0..channel_count`).
    pub channel_count: u8,
}

impl Default for UdpTransportConfig {
    fn default() -> Self {
        Self {
            mtu_payload_bytes: 1200,
            max_message_bytes: 256 * 1024,
            max_send_window: 64,
            initial_rto: Duration::from_millis(60),
            min_rto: Duration::from_millis(15),
            max_rto: Duration::from_millis(1000),
            keepalive_interval: Duration::from_millis(250),
            peer_timeout: Duration::from_millis(5000),
            max_clients: 64,
            channel_count: 8,
        }
    }
}

impl UdpTransportConfig {
    fn validate(&self) -> Result<(), UdpTransportError> {
        if self.mtu_payload_bytes < 64 || self.mtu_payload_bytes > 1400 {
            return Err(UdpTransportError::InvalidConfig(
                "mtu_payload_bytes must be within 64..=1400",
            ));
        }
        if self.max_send_window == 0 {
            return Err(UdpTransportError::InvalidConfig(
                "max_send_window must be >= 1",
            ));
        }
        if self.channel_count == 0 {
            return Err(UdpTransportError::InvalidConfig(
                "channel_count must be >= 1",
            ));
        }
        if self.min_rto > self.max_rto {
            return Err(UdpTransportError::InvalidConfig(
                "min_rto cannot exceed max_rto",
            ));
        }
        Ok(())
    }
}

/// Lifecycle events emitted by [`UdpMultiplayerPeer::poll`] / [`UdpMultiplayerPeer::drain_events`].
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum UdpPeerEvent {
    PeerConnected { peer_id: i32, addr: SocketAddr },
    PeerDisconnected { peer_id: i32, reason: &'static str },
}

/// Delivered inbound logical message assembled by [`UdpMultiplayerPeer`].
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct UdpReceivedPacket {
    pub sender_peer: i32,
    pub channel: u8,
    pub transfer_mode: RpcTransferMode,
    pub payload: Vec<u8>,
}

/// Live link telemetry for a connected remote peer.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct UdpPeerStats {
    pub peer_id: i32,
    pub addr: SocketAddr,
    pub srtt_ms: f64,
    pub rttvar_ms: f64,
    pub current_rto_ms: f64,
    pub packets_sent: u64,
    pub packets_received: u64,
    pub packets_retransmitted: u64,
    pub fragments_sent: u64,
    pub fragments_reassembled: u64,
    pub stale_dropped: u64,
    pub reliable_in_flight: usize,
    pub reliable_queued: usize,
}

/// Per-poll low-level summary returned by [`UdpMultiplayerPeer::poll`].
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct UdpPollSummary {
    pub datagrams_received: usize,
    pub datagrams_sent: usize,
    pub packets_retransmitted: usize,
    pub messages_delivered: usize,
    pub events_emitted: usize,
}

/// Outcome returned by [`UdpMultiplayerPeer::poll_into_scene_multiplayer`].
#[derive(Clone, Debug, Default)]
pub struct UdpScenePollReport {
    pub poll: UdpPollSummary,
    pub connected_peers: Vec<i32>,
    pub disconnected_peers: Vec<i32>,
    pub received_rpcs: Vec<RpcPacket>,
    pub applied_syncs: Vec<SyncApplyReceipt>,
    pub custom_packets: Vec<UdpReceivedPacket>,
    pub multiplayer_errors: Vec<MultiplayerError>,
}

impl UdpScenePollReport {
    /// Clears all vectors while preserving allocated capacities for zero-allocation steady-state polling.
    pub fn clear(&mut self) {
        self.poll = UdpPollSummary::default();
        self.connected_peers.clear();
        self.disconnected_peers.clear();
        self.received_rpcs.clear();
        self.applied_syncs.clear();
        self.custom_packets.clear();
        self.multiplayer_errors.clear();
    }
}

// =========================================================================
// Internal Channel & Reliability State
// =========================================================================

struct WireDataFrameRef<'a> {
    sender_peer: i32,
    channel: u8,
    transfer_mode: RpcTransferMode,
    ack_seq: u32,
    ack_bitfield: u32,
    seq: u32,
    msg_id: u32,
    frag_index: u16,
    frag_count: u16,
    payload: &'a [u8],
}

#[derive(Clone, Debug, Default)]
struct SeqBitWindow {
    highest: u32,
    bits: u128,
}

impl SeqBitWindow {
    /// Record `seq`, sliding the window; returns `false` if stale (`diff > max_lag`) or duplicate.
    fn check_and_insert(&mut self, seq: u32, max_lag: u32) -> bool {
        if seq == 0 {
            return false;
        }
        if self.highest == 0 {
            self.highest = seq;
            self.bits = 1;
            return true;
        }
        if seq > self.highest {
            let shift = seq - self.highest;
            self.bits = if shift >= 128 {
                1
            } else {
                (self.bits << shift) | 1
            };
            self.highest = seq;
            return true;
        }
        let diff = self.highest - seq;
        if diff > max_lag || diff >= 128 {
            return false;
        }
        let mask = 1u128 << diff;
        if (self.bits & mask) != 0 {
            return false;
        }
        self.bits |= mask;
        true
    }
}

#[derive(Clone, Debug)]
struct QueuedReliableFrame {
    seq: u32,
    msg_id: u32,
    frag_index: u16,
    frag_count: u16,
    payload: Vec<u8>,
}

#[derive(Clone, Debug)]
struct InFlightFrame {
    frame: QueuedReliableFrame,
    first_sent_at: Instant,
    last_sent_at: Instant,
    current_rto: Duration,
    retransmit_count: u32,
}

#[derive(Clone, Debug)]
struct PartialFragmentBuffer {
    frag_count: u16,
    chunks: BTreeMap<u16, Vec<u8>>,
    received_bytes: usize,
}

impl PartialFragmentBuffer {
    fn new(frag_count: u16) -> Self {
        Self {
            frag_count,
            chunks: BTreeMap::new(),
            received_bytes: 0,
        }
    }

    fn insert(
        &mut self,
        idx: u16,
        bytes: Vec<u8>,
        max_msg_bytes: usize,
    ) -> Result<Option<Vec<u8>>, ()> {
        if idx >= self.frag_count {
            return Ok(None);
        }
        if !self.chunks.contains_key(&idx) {
            let new_total = self.received_bytes.saturating_add(bytes.len());
            if new_total > max_msg_bytes {
                return Err(());
            }
            self.received_bytes = new_total;
            self.chunks.insert(idx, bytes);
        }
        if self.chunks.len() == usize::from(self.frag_count) {
            let mut joined = Vec::with_capacity(self.received_bytes);
            for (_, chunk) in std::mem::take(&mut self.chunks) {
                joined.extend_from_slice(&chunk);
            }
            self.received_bytes = 0;
            Ok(Some(joined))
        } else {
            Ok(None)
        }
    }
}

#[derive(Clone, Debug)]
struct ChannelState {
    // Outbound sequencing & reliable window
    next_reliable_seq: u32,
    next_unreliable_seq: u32,
    next_unreliable_ordered_seq: u32,
    next_msg_id: u32,
    pending_reliable: VecDeque<QueuedReliableFrame>,
    in_flight: BTreeMap<u32, InFlightFrame>,

    // Inbound reliable ordering & 32-bit ACK/SACK tracking
    next_deliver_reliable_seq: u32,
    reliable_rx: SeqBitWindow,
    reliable_reorder: BTreeMap<u32, QueuedReliableFrame>,
    reliable_fragments: Option<(u32, PartialFragmentBuffer)>,
    ack_dirty: bool,

    // Inbound unreliable tracking
    unreliable_rx: SeqBitWindow,
    last_unreliable_ordered_seq: u32,
    unreliable_reassembly: BTreeMap<(u8, u32), PartialFragmentBuffer>,
}

impl Default for ChannelState {
    fn default() -> Self {
        Self {
            next_reliable_seq: 1,
            next_unreliable_seq: 1,
            next_unreliable_ordered_seq: 1,
            next_msg_id: 1,
            pending_reliable: VecDeque::new(),
            in_flight: BTreeMap::new(),
            next_deliver_reliable_seq: 1,
            reliable_rx: SeqBitWindow::default(),
            reliable_reorder: BTreeMap::new(),
            reliable_fragments: None,
            ack_dirty: false,
            unreliable_rx: SeqBitWindow::default(),
            last_unreliable_ordered_seq: 0,
            unreliable_reassembly: BTreeMap::new(),
        }
    }
}

impl ChannelState {
    #[inline]
    fn ack_pair(&self) -> (u32, u32) {
        if self.reliable_rx.highest == 0 {
            (0, 0)
        } else {
            (
                self.reliable_rx.highest,
                (self.reliable_rx.bits >> 1) as u32,
            )
        }
    }

    #[inline]
    fn record_reliable_seq_seen(&mut self, seq: u32) {
        if seq == 0 {
            return;
        }
        let _ = self.reliable_rx.check_and_insert(seq, 127);
        self.ack_dirty = true;
    }

    fn process_ack_pair(
        &mut self,
        ack_seq: u32,
        ack_bitfield: u32,
        now: Instant,
        scratch_remove: &mut Vec<u32>,
        scratch_rtt: &mut Vec<Duration>,
    ) {
        scratch_remove.clear();
        scratch_rtt.clear();
        if ack_seq == 0 || self.in_flight.is_empty() {
            return;
        }

        for (&seq, inflight) in &self.in_flight {
            let acked = if seq == ack_seq {
                true
            } else if seq < ack_seq {
                let diff = ack_seq - seq;
                diff <= 32 && ((ack_bitfield >> (diff - 1)) & 1) != 0
            } else {
                false
            };
            if acked {
                if inflight.retransmit_count == 0 {
                    scratch_rtt.push(now.saturating_duration_since(inflight.first_sent_at));
                }
                scratch_remove.push(seq);
            }
        }
        for &seq in scratch_remove.iter() {
            self.in_flight.remove(&seq);
        }
    }
}

#[derive(Clone, Debug)]
struct RemotePeerState {
    peer_id: i32,
    addr: SocketAddr,
    channels: BTreeMap<u8, ChannelState>,
    srtt_ms: f64,
    rttvar_ms: f64,
    current_rto: Duration,
    last_recv_at: Instant,
    last_ping_sent_at: Instant,
    next_ping_seq: u32,
    pending_pings: VecDeque<(u32, Instant)>,
    packets_sent: u64,
    packets_received: u64,
    packets_retransmitted: u64,
    fragments_sent: u64,
    fragments_reassembled: u64,
    stale_dropped: u64,
}

impl RemotePeerState {
    fn new(peer_id: i32, addr: SocketAddr, now: Instant, initial_rto: Duration) -> Self {
        Self {
            peer_id,
            addr,
            channels: BTreeMap::new(),
            srtt_ms: initial_rto.as_secs_f64() * 1000.0,
            rttvar_ms: initial_rto.as_secs_f64() * 500.0,
            current_rto: initial_rto,
            last_recv_at: now,
            last_ping_sent_at: now,
            next_ping_seq: 1,
            pending_pings: VecDeque::with_capacity(MAX_PENDING_PINGS_PER_PEER),
            packets_sent: 0,
            packets_received: 0,
            packets_retransmitted: 0,
            fragments_sent: 0,
            fragments_reassembled: 0,
            stale_dropped: 0,
        }
    }

    fn record_ping(&mut self, ping_seq: u32, now: Instant) {
        if self.pending_pings.len() >= MAX_PENDING_PINGS_PER_PEER {
            self.pending_pings.pop_front();
        }
        self.pending_pings.push_back((ping_seq, now));
    }

    fn take_ping(&mut self, ping_seq: u32) -> Option<Instant> {
        let pos = self
            .pending_pings
            .iter()
            .position(|&(seq, _)| seq == ping_seq)?;
        self.pending_pings.remove(pos).map(|(_, sent_at)| sent_at)
    }

    fn record_rtt_sample(&mut self, sample: Duration, min_rto: Duration, max_rto: Duration) {
        let r_ms = sample.as_secs_f64() * 1000.0;
        if !r_ms.is_finite() || r_ms < 0.0 {
            return;
        }
        // RFC 6298 smoothed RTT & variance estimator
        let err = (self.srtt_ms - r_ms).abs();
        self.rttvar_ms = 0.75 * self.rttvar_ms + 0.25 * err;
        self.srtt_ms = 0.875 * self.srtt_ms + 0.125 * r_ms;
        let rto_ms = self.srtt_ms + (4.0 * self.rttvar_ms).max(1.0);
        let clamped_ms = rto_ms.clamp(
            min_rto.as_secs_f64() * 1000.0,
            max_rto.as_secs_f64() * 1000.0,
        );
        self.current_rto = Duration::from_secs_f64(clamped_ms / 1000.0);
    }

    fn stats(&self) -> UdpPeerStats {
        let reliable_in_flight = self.channels.values().map(|c| c.in_flight.len()).sum();
        let reliable_queued = self
            .channels
            .values()
            .map(|c| c.pending_reliable.len())
            .sum();
        UdpPeerStats {
            peer_id: self.peer_id,
            addr: self.addr,
            srtt_ms: self.srtt_ms,
            rttvar_ms: self.rttvar_ms,
            current_rto_ms: self.current_rto.as_secs_f64() * 1000.0,
            packets_sent: self.packets_sent,
            packets_received: self.packets_received,
            packets_retransmitted: self.packets_retransmitted,
            fragments_sent: self.fragments_sent,
            fragments_reassembled: self.fragments_reassembled,
            stale_dropped: self.stale_dropped,
            reliable_in_flight,
            reliable_queued,
        }
    }
}

#[derive(Clone, Debug)]
struct PendingChallenge {
    client_nonce: u64,
    cookie: u64,
    assigned_peer_id: i32,
    created_at: Instant,
}

#[derive(Clone, Copy, Debug)]
struct IpChallengeQuota {
    count: usize,
    min_created_at: Instant,
}

/// Single-owner pending handshake challenge table enforcing both global
/// (`MAX_PENDING_CHALLENGES`) and per-`IpAddr` (`MAX_PENDING_CHALLENGES_PER_IP`)
/// quotas so a single spoofed IP can never starve legitimate handshakes.
#[derive(Clone, Debug, Default)]
struct PendingChallengeTable {
    entries: BTreeMap<(SocketAddr, u64), PendingChallenge>,
    per_ip: BTreeMap<IpAddr, IpChallengeQuota>,
    global_min_created_at: Option<Instant>,
}

impl PendingChallengeTable {
    #[inline]
    fn ip_key_bounds(ip: IpAddr) -> ((SocketAddr, u64), (SocketAddr, u64)) {
        match ip {
            IpAddr::V4(v4) => (
                (SocketAddr::V4(SocketAddrV4::new(v4, 0)), 0),
                (SocketAddr::V4(SocketAddrV4::new(v4, u16::MAX)), u64::MAX),
            ),
            IpAddr::V6(v6) => (
                (SocketAddr::V6(SocketAddrV6::new(v6, 0, 0, 0)), 0),
                (
                    SocketAddr::V6(SocketAddrV6::new(v6, u16::MAX, u32::MAX, u32::MAX)),
                    u64::MAX,
                ),
            ),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg(test)]
    #[inline]
    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    fn ip_count(&self, ip: IpAddr) -> usize {
        self.per_ip.get(&ip).map_or(0, |q| q.count)
    }

    #[inline]
    fn get(&self, key: &(SocketAddr, u64)) -> Option<&PendingChallenge> {
        self.entries.get(key)
    }

    fn insert(&mut self, key: (SocketAddr, u64), value: PendingChallenge) {
        let created_at = value.created_at;
        let ip = key.0.ip();
        if self.entries.insert(key, value).is_none() {
            self.per_ip
                .entry(ip)
                .and_modify(|q| {
                    q.count += 1;
                    if created_at < q.min_created_at {
                        q.min_created_at = created_at;
                    }
                })
                .or_insert(IpChallengeQuota {
                    count: 1,
                    min_created_at: created_at,
                });
        }
        self.global_min_created_at = Some(match self.global_min_created_at {
            Some(prev) => prev.min(created_at),
            None => created_at,
        });
    }

    fn remove(&mut self, key: &(SocketAddr, u64)) -> Option<PendingChallenge> {
        let removed = self.entries.remove(key)?;
        let ip = key.0.ip();
        if let Some(q) = self.per_ip.get_mut(&ip) {
            q.count = q.count.saturating_sub(1);
            if q.count == 0 {
                self.per_ip.remove(&ip);
            }
        }
        if self.entries.is_empty() {
            self.global_min_created_at = None;
        }
        Some(removed)
    }

    /// Prunes expired challenges for a single IP in O(log N + MAX_PENDING_CHALLENGES_PER_IP),
    /// skipping the scan completely if the IP's oldest entry has not yet reached TTL.
    fn prune_expired_for_ip(&mut self, ip: IpAddr, now: Instant) {
        let Some(quota) = self.per_ip.get(&ip).copied() else {
            return;
        };
        if now.saturating_duration_since(quota.min_created_at) < PENDING_CHALLENGE_TTL {
            return;
        }
        let (lo, hi) = Self::ip_key_bounds(ip);
        let mut expired = Vec::new();
        let mut new_min: Option<Instant> = None;
        for (&key, ch) in self.entries.range(lo..=hi) {
            if now.saturating_duration_since(ch.created_at) >= PENDING_CHALLENGE_TTL {
                expired.push(key);
            } else {
                new_min = Some(match new_min {
                    Some(prev) => prev.min(ch.created_at),
                    None => ch.created_at,
                });
            }
        }
        for key in expired {
            self.entries.remove(&key);
        }
        if let Some(min_ts) = new_min {
            let remaining = self.entries.range(lo..=hi).count();
            self.per_ip.insert(
                ip,
                IpChallengeQuota {
                    count: remaining,
                    min_created_at: min_ts,
                },
            );
        } else {
            self.per_ip.remove(&ip);
        }
        if self.entries.is_empty() {
            self.global_min_created_at = None;
        }
    }

    /// Prunes all expired challenges across the table, skipping the scan if the
    /// oldest tracked entry has not yet reached `PENDING_CHALLENGE_TTL`.
    fn prune_expired(&mut self, now: Instant) {
        let Some(oldest) = self.global_min_created_at else {
            return;
        };
        if now.saturating_duration_since(oldest) < PENDING_CHALLENGE_TTL {
            return;
        }
        self.entries
            .retain(|_, ch| now.saturating_duration_since(ch.created_at) < PENDING_CHALLENGE_TTL);
        self.per_ip.clear();
        let mut new_global_min: Option<Instant> = None;
        for (&(addr, _), ch) in &self.entries {
            let created_at = ch.created_at;
            self.per_ip
                .entry(addr.ip())
                .and_modify(|q| {
                    q.count += 1;
                    if created_at < q.min_created_at {
                        q.min_created_at = created_at;
                    }
                })
                .or_insert(IpChallengeQuota {
                    count: 1,
                    min_created_at: created_at,
                });
            new_global_min = Some(match new_global_min {
                Some(prev) => prev.min(created_at),
                None => created_at,
            });
        }
        self.global_min_created_at = new_global_min;
    }
}

#[derive(Clone, Debug)]
struct ClientHandshake {
    server_addr: SocketAddr,
    client_nonce: u64,
    challenge_cookie: Option<u64>,
    last_tx_at: Instant,
    retries: u32,
    confirmed: bool,
}

/// Non-blocking ENet-style UDP multiplayer peer over real `std::net::UdpSocket`.
///
/// Mirrors `ENetMultiplayerPeer` (`modules/enet/enet_multiplayer_peer.cpp`).
#[derive(Debug)]
pub struct UdpMultiplayerPeer {
    role: UdpPeerRole,
    socket: UdpSocket,
    config: UdpTransportConfig,
    local_peer_id: i32,
    next_client_peer_id: i32,
    server_secret: u64,
    start_instant: Instant,
    peers: BTreeMap<i32, RemotePeerState>,
    addr_to_peer: BTreeMap<SocketAddr, i32>,
    pending_challenges: PendingChallengeTable,
    client_handshake: Option<ClientHandshake>,
    inbound_messages: VecDeque<UdpReceivedPacket>,
    events: VecDeque<UdpPeerEvent>,
    disconnected: bool,
    tx_scratch: Vec<u8>,
    tx_spans: Vec<(SocketAddr, usize, usize)>,
    scratch_peer_ids: Vec<i32>,
    scratch_timed_out: Vec<i32>,
    scratch_channel_ids: Vec<u8>,
    scratch_ack_remove: Vec<u32>,
    scratch_rtt_samples: Vec<Duration>,
    scratch_delivered: Vec<(RpcTransferMode, Vec<u8>)>,
}

impl UdpMultiplayerPeer {
    /// Creates a UDP server bound to `bind_addr` (pass `127.0.0.1:0` for ephemeral test ports).
    pub fn create_server(
        bind_addr: SocketAddr,
        config: UdpTransportConfig,
    ) -> Result<Self, UdpTransportError> {
        config.validate()?;
        let socket = UdpSocket::bind(bind_addr)?;
        socket.set_nonblocking(true)?;
        let local_port = socket.local_addr().map_or(0, |a| a.port());
        let now = Instant::now();
        let secret =
            0x9e37_79b9_7f4a_7c15_u64 ^ u64::from(local_port) ^ (now.elapsed().as_nanos() as u64);

        Ok(Self {
            role: UdpPeerRole::Server,
            socket,
            config,
            local_peer_id: SERVER_PEER_ID,
            next_client_peer_id: SERVER_PEER_ID + 1,
            server_secret: secret,
            start_instant: now,
            peers: BTreeMap::new(),
            addr_to_peer: BTreeMap::new(),
            pending_challenges: PendingChallengeTable::default(),
            client_handshake: None,
            inbound_messages: VecDeque::new(),
            events: VecDeque::new(),
            disconnected: false,
            tx_scratch: Vec::with_capacity(MAX_DATAGRAM_BYTES),
            tx_spans: Vec::with_capacity(32),
            scratch_peer_ids: Vec::with_capacity(16),
            scratch_timed_out: Vec::with_capacity(8),
            scratch_channel_ids: Vec::with_capacity(8),
            scratch_ack_remove: Vec::with_capacity(32),
            scratch_rtt_samples: Vec::with_capacity(32),
            scratch_delivered: Vec::with_capacity(16),
        })
    }

    /// Creates a UDP client bound to `bind_addr` and immediately initiates handshake with `server_addr`.
    pub fn create_client(
        bind_addr: SocketAddr,
        server_addr: SocketAddr,
        config: UdpTransportConfig,
    ) -> Result<Self, UdpTransportError> {
        config.validate()?;
        let socket = UdpSocket::bind(bind_addr)?;
        socket.set_nonblocking(true)?;
        let local_port = socket.local_addr().map_or(0, |a| a.port());
        let now = Instant::now();
        let client_nonce = 0xd6e8_feb8_6659_fd93_u64
            ^ (u64::from(local_port) << 16)
            ^ u64::from(server_addr.port());

        let mut peer = Self {
            role: UdpPeerRole::Client,
            socket,
            config,
            local_peer_id: 0,
            next_client_peer_id: 0,
            server_secret: 0,
            start_instant: now,
            peers: BTreeMap::new(),
            addr_to_peer: BTreeMap::new(),
            pending_challenges: PendingChallengeTable::default(),
            client_handshake: Some(ClientHandshake {
                server_addr,
                client_nonce,
                challenge_cookie: None,
                last_tx_at: now - HANDSHAKE_RETRY_INTERVAL,
                retries: 0,
                confirmed: false,
            }),
            inbound_messages: VecDeque::new(),
            events: VecDeque::new(),
            disconnected: false,
            tx_scratch: Vec::with_capacity(MAX_DATAGRAM_BYTES),
            tx_spans: Vec::with_capacity(16),
            scratch_peer_ids: Vec::with_capacity(4),
            scratch_timed_out: Vec::with_capacity(4),
            scratch_channel_ids: Vec::with_capacity(8),
            scratch_ack_remove: Vec::with_capacity(32),
            scratch_rtt_samples: Vec::with_capacity(32),
            scratch_delivered: Vec::with_capacity(16),
        };
        peer.drive_client_handshake(now)?;
        Ok(peer)
    }

    /// Returns the local bound socket address (useful after binding `127.0.0.1:0`).
    pub fn local_addr(&self) -> Result<SocketAddr, UdpTransportError> {
        Ok(self.socket.local_addr()?)
    }

    #[must_use]
    pub const fn role(&self) -> UdpPeerRole {
        self.role
    }

    #[must_use]
    pub const fn local_peer_id(&self) -> i32 {
        self.local_peer_id
    }

    #[must_use]
    pub fn connection_status(&self) -> UdpConnectionStatus {
        if self.disconnected {
            return UdpConnectionStatus::Disconnected;
        }
        match self.role {
            UdpPeerRole::Server => UdpConnectionStatus::Connected,
            UdpPeerRole::Client => {
                if self.local_peer_id > 0 && self.peers.contains_key(&SERVER_PEER_ID) {
                    UdpConnectionStatus::Connected
                } else {
                    UdpConnectionStatus::Connecting
                }
            }
        }
    }

    #[must_use]
    pub fn connected_peers(&self) -> Vec<i32> {
        self.peers.keys().copied().collect()
    }

    #[must_use]
    pub fn peer_stats(&self, peer_id: i32) -> Option<UdpPeerStats> {
        self.peers.get(&peer_id).map(RemotePeerState::stats)
    }

    pub fn drain_events(&mut self) -> Vec<UdpPeerEvent> {
        self.events.drain(..).collect()
    }

    pub fn drain_inbound_packets(&mut self) -> Vec<UdpReceivedPacket> {
        self.inbound_messages.drain(..).collect()
    }

    /// Gracefully disconnects all peers (or the server link for a client) by sending `Disconnect`.
    pub fn close(&mut self) -> Result<(), UdpTransportError> {
        let sender = self.local_peer_id;
        self.tx_scratch.clear();
        write_disconnect(&mut self.tx_scratch, sender);
        self.scratch_peer_ids.clear();
        self.scratch_peer_ids.extend(self.peers.keys().copied());
        for idx in 0..self.scratch_peer_ids.len() {
            let pid = self.scratch_peer_ids[idx];
            if let Some(peer) = self.peers.remove(&pid) {
                self.addr_to_peer.remove(&peer.addr);
                let _ = send_socket_datagram(&self.socket, peer.addr, &self.tx_scratch);
                self.events.push_back(UdpPeerEvent::PeerDisconnected {
                    peer_id: pid,
                    reason: "local_close",
                });
            }
        }
        self.disconnected = true;
        Ok(())
    }

    /// Disconnects a specific peer by ID on the server.
    pub fn disconnect_peer(&mut self, peer_id: i32) -> Result<(), UdpTransportError> {
        let Some(peer) = self.peers.remove(&peer_id) else {
            return Err(UdpTransportError::PeerNotFound(peer_id));
        };
        self.addr_to_peer.remove(&peer.addr);
        let local_id = self.local_peer_id;
        let _ = send_scratch_datagram(&self.socket, &mut self.tx_scratch, peer.addr, |buf| {
            write_disconnect(buf, local_id);
        });
        self.events.push_back(UdpPeerEvent::PeerDisconnected {
            peer_id,
            reason: "kicked",
        });
        Ok(())
    }

    /// Queues and transmits an application payload to `target_peer` using Godot targeting semantics:
    /// - `0` ([`TARGET_PEER_BROADCAST`]): all connected remote peers.
    /// - `> 0`: specific remote peer ID.
    /// - `< 0`: all connected remote peers except `-target_peer`.
    ///
    /// Returns the number of target peers sent to.
    pub fn send_packet(
        &mut self,
        target_peer: i32,
        channel: u8,
        transfer_mode: RpcTransferMode,
        payload: &[u8],
    ) -> Result<usize, UdpTransportError> {
        self.send_packet_at(target_peer, channel, transfer_mode, payload, Instant::now())
    }

    /// Timestamp-explicit variant of [`Self::send_packet`] (useful for deterministic RTO tests).
    pub fn send_packet_at(
        &mut self,
        target_peer: i32,
        channel: u8,
        transfer_mode: RpcTransferMode,
        payload: &[u8],
        now: Instant,
    ) -> Result<usize, UdpTransportError> {
        if self.connection_status() != UdpConnectionStatus::Connected {
            return Err(UdpTransportError::NotConnected);
        }
        if payload.len() > self.config.max_message_bytes {
            return Err(UdpTransportError::PayloadTooLarge {
                size: payload.len(),
                max: self.config.max_message_bytes,
            });
        }
        let ch = channel % self.config.channel_count;
        if target_peer > 0 {
            if !self.peers.contains_key(&target_peer) {
                return Err(UdpTransportError::PeerNotFound(target_peer));
            }
            self.queue_message_to_peer(target_peer, ch, transfer_mode, payload, now)?;
            return Ok(1);
        }

        self.scratch_peer_ids.clear();
        if target_peer == TARGET_PEER_BROADCAST {
            self.scratch_peer_ids.extend(self.peers.keys().copied());
        } else {
            let exclude = -target_peer;
            self.scratch_peer_ids
                .extend(self.peers.keys().copied().filter(|&pid| pid != exclude));
        }

        let count = self.scratch_peer_ids.len();
        for idx in 0..count {
            let pid = self.scratch_peer_ids[idx];
            self.queue_message_to_peer(pid, ch, transfer_mode, payload, now)?;
        }
        Ok(count)
    }

    /// Sends remote [`RpcDelivery`] entries emitted by [`crate::RpcRouter::call_rpc`].
    pub fn send_rpc_deliveries(
        &mut self,
        deliveries: &[RpcDelivery],
    ) -> Result<usize, UdpTransportError> {
        let now = Instant::now();
        let mut sent = 0usize;
        for delivery in deliveries {
            if delivery.is_local {
                continue;
            }
            self.send_packet_at(
                delivery.recipient_peer,
                delivery.packet.channel,
                delivery.packet.transfer_mode,
                &delivery.wire_bytes,
                now,
            )?;
            sent += 1;
        }
        Ok(sent)
    }

    /// Sends [`SyncTransmission`] deltas emitted by [`SceneMultiplayer::poll_synchronizers`].
    /// Full baselines travel over [`RpcTransferMode::Reliable`]; delta updates travel over
    /// [`RpcTransferMode::UnreliableOrdered`].
    pub fn send_sync_transmissions(
        &mut self,
        transmissions: &[SyncTransmission],
        channel: u8,
    ) -> Result<usize, UdpTransportError> {
        let now = Instant::now();
        let mut sent = 0usize;
        for tx in transmissions {
            let mode = if tx.is_full_sync {
                RpcTransferMode::Reliable
            } else {
                RpcTransferMode::UnreliableOrdered
            };
            self.send_packet_at(tx.recipient_peer, channel, mode, &tx.wire_bytes, now)?;
            sent += 1;
        }
        Ok(sent)
    }

    /// Polls all locally-authored [`MultiplayerSynchronizer`]s in `scene` and queues/transmits
    /// deltas over UDP directly from borrowed wire slices (zero `SyncTransmission` or wire `Vec` allocations).
    pub fn poll_and_send_scene_synchronizers(
        &mut self,
        scene: &mut SceneMultiplayer,
        tick: u64,
        dt: f64,
        channel: u8,
    ) -> Result<usize, UdpTransportError> {
        let now = Instant::now();
        let mut sent = 0usize;
        let mut tx_err: Option<UdpTransportError> = None;
        let res = scene.poll_synchronizers_with(
            tick,
            dt,
            |recipient_peer, _object_id, _tick, is_full_sync, _mask, wire_bytes| {
                let mode = if is_full_sync {
                    RpcTransferMode::Reliable
                } else {
                    RpcTransferMode::UnreliableOrdered
                };
                match self.send_packet_at(recipient_peer, channel, mode, wire_bytes, now) {
                    Ok(n) => {
                        sent += n;
                        Ok(())
                    }
                    Err(e) => {
                        tx_err = Some(e);
                        Err(MultiplayerError::InvalidPacket("udp send failed".into()))
                    }
                }
            },
        );
        if let Some(e) = tx_err {
            return Err(e);
        }
        res?;
        Ok(sent)
    }

    /// Invokes an `@rpc` method via `scene.rpc` and immediately sends remote deliveries over UDP
    /// using zero intermediate `RpcDelivery` or wire `Vec` clones.
    pub fn call_and_send_rpc_wire(
        &mut self,
        scene: &mut SceneMultiplayer,
        object_id: NetObjectId,
        target_peer: i32,
        method: &str,
        args: Vec<IrValue>,
    ) -> Result<usize, UdpTransportError> {
        let now = Instant::now();
        let mut sent = 0usize;
        let mut tx_err: Option<UdpTransportError> = None;
        let res = scene.rpc.call_rpc_wire(
            object_id,
            target_peer,
            method,
            args,
            |recipient_peer, transfer_mode, channel, wire_bytes| match self.send_packet_at(
                recipient_peer,
                channel,
                transfer_mode,
                wire_bytes,
                now,
            ) {
                Ok(n) => {
                    sent += n;
                    Ok(())
                }
                Err(e) => {
                    tx_err = Some(e);
                    Err(MultiplayerError::InvalidPacket("udp send failed".into()))
                }
            },
        );
        if let Some(e) = tx_err {
            return Err(e);
        }
        res?;
        Ok(sent)
    }

    /// Drives socket reads, handshakes, ACK flushes, RTO exponential backoff retransmissions,
    /// and keepalive RTT pings using [`Instant::now`].
    pub fn poll(&mut self) -> Result<UdpPollSummary, UdpTransportError> {
        self.poll_at(Instant::now())
    }

    /// Timestamp-explicit poll loop for deterministic timeout & RTO backoff verification.
    pub fn poll_at(&mut self, now: Instant) -> Result<UdpPollSummary, UdpTransportError> {
        let mut summary = UdpPollSummary::default();

        if self.disconnected {
            return Ok(summary);
        }

        if self.role == UdpPeerRole::Client {
            summary.datagrams_sent += self.drive_client_handshake(now)?;
        }

        // 1. Drain all currently available non-blocking UDP datagrams
        let mut buf = [0u8; MAX_DATAGRAM_BYTES];
        loop {
            match self.socket.recv_from(&mut buf) {
                Ok((len, src_addr)) => {
                    summary.datagrams_received += 1;
                    self.handle_datagram(&buf[..len], src_addr, now, &mut summary)?;
                }
                Err(e) if e.kind() == ErrorKind::WouldBlock => break,
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) if e.kind() == ErrorKind::ConnectionReset => continue,
                Err(e) => return Err(UdpTransportError::Io(e)),
            }
        }

        // 2. Clean stale pending handshake challenges on server
        if self.role == UdpPeerRole::Server {
            self.prune_expired_challenges(now);
        }

        // 3. Process per-peer RTO retransmissions, send window promotion, dirty ACKs, keepalives & timeouts
        self.scratch_timed_out.clear();
        self.tx_scratch.clear();
        self.tx_spans.clear();
        self.scratch_peer_ids.clear();
        self.scratch_peer_ids.extend(self.peers.keys().copied());

        {
            let local_id = self.local_peer_id;
            let start_instant = self.start_instant;
            let cfg = &self.config;
            let peers = &mut self.peers;
            let scratch_peer_ids = &self.scratch_peer_ids;
            let scratch_timed_out = &mut self.scratch_timed_out;
            let scratch_channel_ids = &mut self.scratch_channel_ids;
            let tx_scratch = &mut self.tx_scratch;
            let tx_spans = &mut self.tx_spans;

            for &pid in scratch_peer_ids {
                let Some(peer) = peers.get_mut(&pid) else {
                    continue;
                };
                if now.saturating_duration_since(peer.last_recv_at) > cfg.peer_timeout {
                    scratch_timed_out.push(pid);
                    continue;
                }

                let addr = peer.addr;
                let peer_rto = peer.current_rto;
                scratch_channel_ids.clear();
                scratch_channel_ids.extend(peer.channels.keys().copied());

                for &ch_id in &*scratch_channel_ids {
                    let Some(ch) = peer.channels.get_mut(&ch_id) else {
                        continue;
                    };
                    let (ack_s, ack_b) = ch.ack_pair();
                    let mut sent_data = false;

                    // Retransmit timed-out reliable frames with exponential backoff
                    for inflight in ch.in_flight.values_mut() {
                        if now.saturating_duration_since(inflight.last_sent_at)
                            >= inflight.current_rto
                        {
                            inflight.last_sent_at = now;
                            inflight.retransmit_count = inflight.retransmit_count.saturating_add(1);
                            inflight.current_rto = (inflight.current_rto * 2).min(cfg.max_rto);
                            peer.packets_retransmitted += 1;
                            peer.packets_sent += 1;
                            summary.packets_retransmitted += 1;
                            sent_data = true;
                            push_tx_span(tx_scratch, tx_spans, addr, |buf| {
                                write_data_frame(
                                    buf,
                                    local_id,
                                    ch_id,
                                    RpcTransferMode::Reliable,
                                    ack_s,
                                    ack_b,
                                    inflight.frame.seq,
                                    inflight.frame.msg_id,
                                    inflight.frame.frag_index,
                                    inflight.frame.frag_count,
                                    &inflight.frame.payload,
                                );
                            });
                        }
                    }

                    // Promote queued frames if sliding window opened
                    while ch.in_flight.len() < cfg.max_send_window {
                        let min_unacked = ch.in_flight.keys().next().copied();
                        let Some(next_q) = ch.pending_reliable.front() else {
                            break;
                        };
                        if let Some(low) = min_unacked
                            && (next_q.seq.saturating_sub(low)) as usize >= cfg.max_send_window
                        {
                            break;
                        }
                        if let Some(q) = ch.pending_reliable.pop_front() {
                            peer.packets_sent += 1;
                            sent_data = true;
                            push_tx_span(tx_scratch, tx_spans, addr, |buf| {
                                write_data_frame(
                                    buf,
                                    local_id,
                                    ch_id,
                                    RpcTransferMode::Reliable,
                                    ack_s,
                                    ack_b,
                                    q.seq,
                                    q.msg_id,
                                    q.frag_index,
                                    q.frag_count,
                                    &q.payload,
                                );
                            });
                            ch.in_flight.insert(
                                q.seq,
                                InFlightFrame {
                                    frame: q,
                                    first_sent_at: now,
                                    last_sent_at: now,
                                    current_rto: peer_rto,
                                    retransmit_count: 0,
                                },
                            );
                        }
                    }

                    if ch.ack_dirty {
                        ch.ack_dirty = false;
                        if !sent_data {
                            push_tx_span(tx_scratch, tx_spans, addr, |buf| {
                                write_ack_only(buf, local_id, ch_id, ack_s, ack_b);
                            });
                        }
                    }
                }

                if now.saturating_duration_since(peer.last_ping_sent_at) >= cfg.keepalive_interval {
                    let ping_seq = peer.next_ping_seq;
                    peer.next_ping_seq = peer.next_ping_seq.wrapping_add(1).max(1);
                    peer.last_ping_sent_at = now;
                    let elapsed_us =
                        now.saturating_duration_since(start_instant).as_micros() as u64;
                    peer.record_ping(ping_seq, now);
                    push_tx_span(tx_scratch, tx_spans, addr, |buf| {
                        write_ping(buf, local_id, ping_seq, elapsed_us);
                    });
                }
            }
        }

        for idx in 0..self.scratch_timed_out.len() {
            let pid = self.scratch_timed_out[idx];
            if let Some(peer) = self.peers.remove(&pid) {
                self.addr_to_peer.remove(&peer.addr);
                self.events.push_back(UdpPeerEvent::PeerDisconnected {
                    peer_id: pid,
                    reason: "timeout",
                });
                summary.events_emitted += 1;
            }
        }

        for &(addr, start, end) in &self.tx_spans {
            if send_socket_datagram(&self.socket, addr, &self.tx_scratch[start..end])? {
                summary.datagrams_sent += 1;
            }
        }

        summary.messages_delivered = self.inbound_messages.len();
        Ok(summary)
    }

    /// Pumps socket I/O, syncs peer lifecycle into `scene`, and writes outcomes into `report`
    /// (clearing `report` first while retaining its vector capacities across steady-state polls).
    pub fn poll_into_scene_multiplayer_into(
        &mut self,
        scene: &mut SceneMultiplayer,
        report: &mut UdpScenePollReport,
    ) -> Result<(), UdpTransportError> {
        report.clear();
        report.poll = self.poll()?;

        while let Some(ev) = self.events.pop_front() {
            match ev {
                UdpPeerEvent::PeerConnected { peer_id, .. } => match scene.connect_peer(peer_id) {
                    Ok(()) => report.connected_peers.push(peer_id),
                    Err(err) => report.multiplayer_errors.push(err),
                },
                UdpPeerEvent::PeerDisconnected { peer_id, .. } => {
                    scene.disconnect_peer(peer_id);
                    report.disconnected_peers.push(peer_id);
                }
            }
        }

        while let Some(pkt) = self.inbound_messages.pop_front() {
            if pkt.payload.starts_with(b"FPRC") {
                match scene.rpc.receive_rpc(pkt.sender_peer, &pkt.payload) {
                    Ok(rpc) => report.received_rpcs.push(rpc),
                    Err(err) => report.multiplayer_errors.push(err),
                }
            } else if pkt.payload.starts_with(b"FPSY") {
                match peek_sync_object_id(&pkt.payload) {
                    Ok(obj_id) => {
                        if let Some(sync) = scene.synchronizers.get_mut(&obj_id) {
                            match sync.apply_sync_packet(pkt.sender_peer, &pkt.payload) {
                                Ok(receipt) => report.applied_syncs.push(receipt),
                                Err(err) => report.multiplayer_errors.push(err),
                            }
                        } else {
                            report
                                .multiplayer_errors
                                .push(MultiplayerError::UnknownObject(obj_id));
                        }
                    }
                    Err(err) => report.multiplayer_errors.push(err),
                }
            } else {
                report.custom_packets.push(pkt);
            }
        }

        Ok(())
    }

    /// Pumps socket I/O, syncs peer connect/disconnect lifecycle into `scene`, and routes incoming
    /// `@rpc` (`FPRC`) and [`MultiplayerSynchronizer`] (`FPSY`) payloads into `scene`.
    pub fn poll_into_scene_multiplayer(
        &mut self,
        scene: &mut SceneMultiplayer,
    ) -> Result<UdpScenePollReport, UdpTransportError> {
        let mut report = UdpScenePollReport::default();
        self.poll_into_scene_multiplayer_into(scene, &mut report)?;
        Ok(report)
    }

    // ---------------------------------------------------------------------
    // Internal Protocol Mechanics
    // ---------------------------------------------------------------------

    fn prune_expired_challenges(&mut self, now: Instant) {
        self.pending_challenges.prune_expired(now);
    }

    fn drive_client_handshake(&mut self, now: Instant) -> Result<usize, UdpTransportError> {
        let Some(hs) = self.client_handshake.as_mut() else {
            return Ok(0);
        };
        if hs.confirmed || hs.retries >= HANDSHAKE_MAX_RETRIES {
            return Ok(0);
        }
        if now.saturating_duration_since(hs.last_tx_at) < HANDSHAKE_RETRY_INTERVAL {
            return Ok(0);
        }
        let server_addr = hs.server_addr;
        let client_nonce = hs.client_nonce;
        let challenge_cookie = hs.challenge_cookie;
        hs.last_tx_at = now;
        hs.retries = hs.retries.saturating_add(1);
        let sent = send_scratch_datagram(&self.socket, &mut self.tx_scratch, server_addr, |buf| {
            if let Some(cookie) = challenge_cookie {
                write_connect_ack(buf, client_nonce, cookie);
            } else {
                write_connect_syn(buf, client_nonce);
            }
        })?;
        Ok(usize::from(sent))
    }

    fn queue_message_to_peer(
        &mut self,
        peer_id: i32,
        channel: u8,
        transfer_mode: RpcTransferMode,
        payload: &[u8],
        now: Instant,
    ) -> Result<(), UdpTransportError> {
        let mtu = self.config.mtu_payload_bytes;
        let max_win = self.config.max_send_window;
        let local_id = self.local_peer_id;
        let frag_total = if payload.is_empty() {
            1usize
        } else {
            payload.len().div_ceil(mtu)
        };
        if frag_total > usize::from(u16::MAX) {
            return Err(UdpTransportError::PayloadTooLarge {
                size: payload.len(),
                max: mtu * usize::from(u16::MAX),
            });
        }
        let frag_count = frag_total as u16;

        {
            let Some(peer) = self.peers.get_mut(&peer_id) else {
                return Err(UdpTransportError::PeerNotFound(peer_id));
            };
            let addr = peer.addr;
            let peer_rto = peer.current_rto;
            let ch = peer.channels.entry(channel).or_default();

            let msg_id = ch.next_msg_id;
            ch.next_msg_id = ch.next_msg_id.wrapping_add(1).max(1);
            let (ack_seq, ack_bitfield) = ch.ack_pair();

            self.tx_scratch.clear();
            self.tx_spans.clear();
            let tx_scratch = &mut self.tx_scratch;
            let tx_spans = &mut self.tx_spans;

            for idx in 0..frag_total {
                let frag_index = idx as u16;
                let chunk = if payload.is_empty() {
                    &[][..]
                } else {
                    let start = idx * mtu;
                    let end = (start + mtu).min(payload.len());
                    &payload[start..end]
                };
                match transfer_mode {
                    RpcTransferMode::Reliable => {
                        let seq = ch.next_reliable_seq;
                        ch.next_reliable_seq = ch.next_reliable_seq.wrapping_add(1).max(1);
                        let qf = QueuedReliableFrame {
                            seq,
                            msg_id,
                            frag_index,
                            frag_count,
                            payload: chunk.to_vec(),
                        };
                        let min_unacked = ch.in_flight.keys().next().copied();
                        let span_ok = min_unacked
                            .is_none_or(|low| (seq.saturating_sub(low)) as usize <= max_win);
                        if ch.in_flight.len() < max_win && span_ok && ch.pending_reliable.is_empty()
                        {
                            ch.in_flight.insert(
                                seq,
                                InFlightFrame {
                                    frame: qf,
                                    first_sent_at: now,
                                    last_sent_at: now,
                                    current_rto: peer_rto,
                                    retransmit_count: 0,
                                },
                            );
                            ch.ack_dirty = false;
                            push_tx_span(tx_scratch, tx_spans, addr, |buf| {
                                write_data_frame(
                                    buf,
                                    local_id,
                                    channel,
                                    transfer_mode,
                                    ack_seq,
                                    ack_bitfield,
                                    seq,
                                    msg_id,
                                    frag_index,
                                    frag_count,
                                    chunk,
                                );
                            });
                        } else {
                            ch.pending_reliable.push_back(qf);
                        }
                    }
                    RpcTransferMode::Unreliable | RpcTransferMode::UnreliableOrdered => {
                        let counter = if matches!(transfer_mode, RpcTransferMode::Unreliable) {
                            &mut ch.next_unreliable_seq
                        } else {
                            &mut ch.next_unreliable_ordered_seq
                        };
                        let seq = *counter;
                        *counter = counter.wrapping_add(1).max(1);
                        ch.ack_dirty = false;
                        push_tx_span(tx_scratch, tx_spans, addr, |buf| {
                            write_data_frame(
                                buf,
                                local_id,
                                channel,
                                transfer_mode,
                                ack_seq,
                                ack_bitfield,
                                seq,
                                msg_id,
                                frag_index,
                                frag_count,
                                chunk,
                            );
                        });
                    }
                }
            }

            let immediate_count = tx_spans.len() as u64;
            peer.fragments_sent += immediate_count;
            peer.packets_sent += immediate_count;
        }

        for &(dest, start, end) in &self.tx_spans {
            let _ = send_socket_datagram(&self.socket, dest, &self.tx_scratch[start..end])?;
        }
        Ok(())
    }

    fn handle_datagram(
        &mut self,
        datagram: &[u8],
        src_addr: SocketAddr,
        now: Instant,
        summary: &mut UdpPollSummary,
    ) -> Result<(), UdpTransportError> {
        if datagram.len() < 5 || datagram[..4] != WIRE_MAGIC {
            return Ok(());
        }
        let Some(kind) = WireKind::from_u8(datagram[4]) else {
            return Ok(());
        };
        let rest = &datagram[5..];

        match kind {
            WireKind::ConnectSyn => {
                if self.role == UdpPeerRole::Server
                    && let Some(client_nonce) = decode_connect_syn(rest)
                {
                    if let Some(&existing_pid) = self.addr_to_peer.get(&src_addr) {
                        let cookie = self.challenge_cookie(src_addr, client_nonce);
                        if send_scratch_datagram(
                            &self.socket,
                            &mut self.tx_scratch,
                            src_addr,
                            |buf| write_challenge(buf, client_nonce, cookie, existing_pid),
                        )? {
                            summary.datagrams_sent += 1;
                        }
                        return Ok(());
                    }
                    if self.peers.len() >= self.config.max_clients {
                        return Ok(());
                    }
                    let (n, c, pid) = if let Some(entry) =
                        self.pending_challenges.get(&(src_addr, client_nonce))
                    {
                        (entry.client_nonce, entry.cookie, entry.assigned_peer_id)
                    } else {
                        let src_ip = src_addr.ip();
                        if self.pending_challenges.ip_count(src_ip) >= MAX_PENDING_CHALLENGES_PER_IP
                        {
                            self.pending_challenges.prune_expired_for_ip(src_ip, now);
                            if self.pending_challenges.ip_count(src_ip)
                                >= MAX_PENDING_CHALLENGES_PER_IP
                            {
                                // Enforce per-IP pending challenge quota so a single spoofed IP
                                // can never fill the global table or trigger reflection packets.
                                return Ok(());
                            }
                        }
                        if self.pending_challenges.len() >= MAX_PENDING_CHALLENGES {
                            self.prune_expired_challenges(now);
                            if self.pending_challenges.len() >= MAX_PENDING_CHALLENGES {
                                // Drop new unauthenticated challenge cleanly to bound memory
                                // without evicting existing pending or established sessions.
                                return Ok(());
                            }
                        }
                        let cookie = self.challenge_cookie(src_addr, client_nonce);
                        let pid = self.next_client_peer_id;
                        self.next_client_peer_id = self.next_client_peer_id.saturating_add(1);
                        self.pending_challenges.insert(
                            (src_addr, client_nonce),
                            PendingChallenge {
                                client_nonce,
                                cookie,
                                assigned_peer_id: pid,
                                created_at: now,
                            },
                        );
                        (client_nonce, cookie, pid)
                    };
                    if send_scratch_datagram(&self.socket, &mut self.tx_scratch, src_addr, |buf| {
                        write_challenge(buf, n, c, pid);
                    })? {
                        summary.datagrams_sent += 1;
                    }
                }
            }
            WireKind::Challenge => {
                if self.role == UdpPeerRole::Client
                    && let Some((nonce, cookie, assigned_pid)) = decode_challenge(rest)
                    && let Some(hs) = self.client_handshake.as_mut()
                    && src_addr == hs.server_addr
                    && nonce == hs.client_nonce
                {
                    hs.challenge_cookie = Some(cookie);
                    hs.last_tx_at = now;
                    if self.local_peer_id == 0 {
                        self.local_peer_id = assigned_pid;
                    }
                    if send_scratch_datagram(&self.socket, &mut self.tx_scratch, src_addr, |buf| {
                        write_connect_ack(buf, nonce, cookie);
                    })? {
                        summary.datagrams_sent += 1;
                    }
                }
            }
            WireKind::ConnectAck => {
                if self.role == UdpPeerRole::Server
                    && let Some((nonce, cookie)) = decode_connect_ack(rest)
                {
                    if let Some(&existing_pid) = self.addr_to_peer.get(&src_addr) {
                        if send_scratch_datagram(
                            &self.socket,
                            &mut self.tx_scratch,
                            src_addr,
                            |buf| write_connected_confirm(buf, existing_pid),
                        )? {
                            summary.datagrams_sent += 1;
                        }
                        return Ok(());
                    }
                    let valid_pid = self
                        .pending_challenges
                        .get(&(src_addr, nonce))
                        .filter(|c| c.cookie == cookie)
                        .map(|c| c.assigned_peer_id);
                    if let Some(pid) = valid_pid {
                        self.pending_challenges.remove(&(src_addr, nonce));
                        if self.peers.len() >= self.config.max_clients {
                            return Ok(());
                        }
                        self.addr_to_peer.insert(src_addr, pid);
                        self.peers.insert(
                            pid,
                            RemotePeerState::new(pid, src_addr, now, self.config.initial_rto),
                        );
                        self.events.push_back(UdpPeerEvent::PeerConnected {
                            peer_id: pid,
                            addr: src_addr,
                        });
                        summary.events_emitted += 1;
                        if send_scratch_datagram(
                            &self.socket,
                            &mut self.tx_scratch,
                            src_addr,
                            |buf| write_connected_confirm(buf, pid),
                        )? {
                            summary.datagrams_sent += 1;
                        }
                    }
                }
            }
            WireKind::ConnectedConfirm => {
                if self.role == UdpPeerRole::Client
                    && let Some(assigned_pid) = decode_connected_confirm(rest)
                    && let Some(hs) = self.client_handshake.as_mut()
                    && src_addr == hs.server_addr
                {
                    self.local_peer_id = assigned_pid;
                    if !hs.confirmed {
                        hs.confirmed = true;
                        self.addr_to_peer.insert(src_addr, SERVER_PEER_ID);
                        self.peers.insert(
                            SERVER_PEER_ID,
                            RemotePeerState::new(
                                SERVER_PEER_ID,
                                src_addr,
                                now,
                                self.config.initial_rto,
                            ),
                        );
                        self.events.push_back(UdpPeerEvent::PeerConnected {
                            peer_id: SERVER_PEER_ID,
                            addr: src_addr,
                        });
                        summary.events_emitted += 1;
                    }
                }
            }
            WireKind::Disconnect => {
                if let Some(sender_pid) = decode_disconnect(rest)
                    && self.addr_to_peer.get(&src_addr).copied() == Some(sender_pid)
                {
                    self.addr_to_peer.remove(&src_addr);
                    self.peers.remove(&sender_pid);
                    self.events.push_back(UdpPeerEvent::PeerDisconnected {
                        peer_id: sender_pid,
                        reason: "remote_disconnect",
                    });
                    summary.events_emitted += 1;
                }
            }
            WireKind::Ping => {
                if let Some((sender_pid, ping_seq, ts_us)) = decode_ping(rest)
                    && self.addr_to_peer.get(&src_addr).copied() == Some(sender_pid)
                {
                    if let Some(peer) = self.peers.get_mut(&sender_pid) {
                        peer.last_recv_at = now;
                        peer.packets_received += 1;
                    }
                    let local_id = self.local_peer_id;
                    if send_scratch_datagram(&self.socket, &mut self.tx_scratch, src_addr, |buf| {
                        write_pong(buf, local_id, ping_seq, ts_us);
                    })? {
                        summary.datagrams_sent += 1;
                    }
                }
            }
            WireKind::Pong => {
                if let Some((sender_pid, ping_seq, _ts_us)) = decode_pong(rest)
                    && self.addr_to_peer.get(&src_addr).copied() == Some(sender_pid)
                {
                    let min_rto = self.config.min_rto;
                    let max_rto = self.config.max_rto;
                    if let Some(peer) = self.peers.get_mut(&sender_pid)
                        && let Some(sent_at) = peer.take_ping(ping_seq)
                    {
                        peer.last_recv_at = now;
                        peer.packets_received += 1;
                        peer.record_rtt_sample(
                            now.saturating_duration_since(sent_at),
                            min_rto,
                            max_rto,
                        );
                    }
                }
            }
            WireKind::AckOnly => {
                if let Some((sender_pid, channel, ack_seq, ack_bitfield)) = decode_ack_only(rest)
                    && self.addr_to_peer.get(&src_addr).copied() == Some(sender_pid)
                {
                    let min_rto = self.config.min_rto;
                    let max_rto = self.config.max_rto;
                    let ch_id = channel % self.config.channel_count;
                    let scratch_remove = &mut self.scratch_ack_remove;
                    let scratch_rtt = &mut self.scratch_rtt_samples;
                    if let Some(peer) = self.peers.get_mut(&sender_pid) {
                        peer.last_recv_at = now;
                        peer.packets_received += 1;
                        if let Some(ch) = peer.channels.get_mut(&ch_id) {
                            ch.process_ack_pair(
                                ack_seq,
                                ack_bitfield,
                                now,
                                scratch_remove,
                                scratch_rtt,
                            );
                            for &sample in scratch_rtt.iter() {
                                peer.record_rtt_sample(sample, min_rto, max_rto);
                            }
                        }
                    }
                }
            }
            WireKind::Data => {
                if let Some(frame) = decode_data_frame_ref(rest) {
                    self.handle_inbound_data(&frame, src_addr, now, summary)?;
                }
            }
        }
        Ok(())
    }

    fn handle_inbound_data(
        &mut self,
        frame: &WireDataFrameRef<'_>,
        src_addr: SocketAddr,
        now: Instant,
        summary: &mut UdpPollSummary,
    ) -> Result<(), UdpTransportError> {
        let sender_pid = frame.sender_peer;
        if self.addr_to_peer.get(&src_addr).copied() != Some(sender_pid) {
            return Ok(());
        }
        if frame.frag_count == 0 || frame.frag_index >= frame.frag_count {
            return Ok(());
        }

        let min_rto = self.config.min_rto;
        let max_rto = self.config.max_rto;
        let max_msg_bytes = self.config.max_message_bytes;
        let max_frags = max_msg_bytes.div_ceil(64).clamp(1, usize::from(u16::MAX));
        if usize::from(frame.frag_count) > max_frags {
            return Ok(());
        }
        let max_reorder_window = self.config.max_send_window.clamp(128, 4096) as u32;
        let ch_id = frame.channel % self.config.channel_count;
        self.scratch_delivered.clear();
        let mut immediate_ack: Option<(u32, u32)> = None;

        {
            let peers = &mut self.peers;
            let scratch_remove = &mut self.scratch_ack_remove;
            let scratch_rtt = &mut self.scratch_rtt_samples;
            let delivered = &mut self.scratch_delivered;

            let Some(peer) = peers.get_mut(&sender_pid) else {
                return Ok(());
            };
            peer.last_recv_at = now;
            peer.packets_received += 1;

            peer.channels.entry(ch_id).or_default().process_ack_pair(
                frame.ack_seq,
                frame.ack_bitfield,
                now,
                scratch_remove,
                scratch_rtt,
            );
            for &sample in scratch_rtt.iter() {
                peer.record_rtt_sample(sample, min_rto, max_rto);
            }

            let ch = peer.channels.entry(ch_id).or_default();
            match frame.transfer_mode {
                RpcTransferMode::Reliable => {
                    let seq = frame.seq;
                    if seq == 0 {
                        peer.stale_dropped += 1;
                    } else if seq > ch.next_deliver_reliable_seq
                        && (seq - ch.next_deliver_reliable_seq >= max_reorder_window
                            || ch.reliable_reorder.len() >= max_reorder_window as usize)
                    {
                        // Drop far-future reliable frames before recording in the SACK window
                        // so a peer cannot wipe ACK tracking or OOM `reliable_reorder`.
                        peer.stale_dropped += 1;
                    } else {
                        ch.record_reliable_seq_seen(seq);
                        if seq == ch.next_deliver_reliable_seq {
                            ch.next_deliver_reliable_seq =
                                ch.next_deliver_reliable_seq.wrapping_add(1).max(1);
                            deliver_reliable_payload(
                                ch,
                                &mut peer.fragments_reassembled,
                                max_msg_bytes,
                                delivered,
                                frame.msg_id,
                                frame.frag_index,
                                frame.frag_count,
                                frame.payload.to_vec(),
                            );
                        } else if seq > ch.next_deliver_reliable_seq
                            && !ch.reliable_reorder.contains_key(&seq)
                        {
                            ch.reliable_reorder.insert(
                                seq,
                                QueuedReliableFrame {
                                    seq,
                                    msg_id: frame.msg_id,
                                    frag_index: frame.frag_index,
                                    frag_count: frame.frag_count,
                                    payload: frame.payload.to_vec(),
                                },
                            );
                        } else if seq < ch.next_deliver_reliable_seq {
                            // Duplicate/already-delivered retransmits immediately ACK so sender clears in_flight
                            immediate_ack = Some(ch.ack_pair());
                            ch.ack_dirty = false;
                        }

                        // Drain contiguous in-order frames and feed fragment assembler
                        while let Some(next_frame) =
                            ch.reliable_reorder.remove(&ch.next_deliver_reliable_seq)
                        {
                            ch.next_deliver_reliable_seq =
                                ch.next_deliver_reliable_seq.wrapping_add(1).max(1);
                            deliver_reliable_payload(
                                ch,
                                &mut peer.fragments_reassembled,
                                max_msg_bytes,
                                delivered,
                                next_frame.msg_id,
                                next_frame.frag_index,
                                next_frame.frag_count,
                                next_frame.payload,
                            );
                        }
                    }
                }
                RpcTransferMode::Unreliable => {
                    if !ch
                        .unreliable_rx
                        .check_and_insert(frame.seq, MAX_UNRELIABLE_REORDER_LAG)
                    {
                        peer.stale_dropped += 1;
                    } else if frame.frag_count == 1 {
                        delivered.push((RpcTransferMode::Unreliable, frame.payload.to_vec()));
                    } else if let Some(full) = reassemble_unreliable(
                        ch,
                        0,
                        frame.msg_id,
                        frame.frag_index,
                        frame.frag_count,
                        frame.payload.to_vec(),
                        max_msg_bytes,
                    ) {
                        peer.fragments_reassembled += 1;
                        delivered.push((RpcTransferMode::Unreliable, full));
                    }
                }
                RpcTransferMode::UnreliableOrdered => {
                    let seq = frame.seq;
                    if frame.frag_count == 1 {
                        if seq <= ch.last_unreliable_ordered_seq {
                            peer.stale_dropped += 1;
                        } else {
                            ch.last_unreliable_ordered_seq = seq;
                            delivered
                                .push((RpcTransferMode::UnreliableOrdered, frame.payload.to_vec()));
                        }
                    } else if seq
                        <= ch
                            .last_unreliable_ordered_seq
                            .saturating_sub(u32::from(frame.frag_count))
                    {
                        peer.stale_dropped += 1;
                    } else if let Some(full) = reassemble_unreliable(
                        ch,
                        1,
                        frame.msg_id,
                        frame.frag_index,
                        frame.frag_count,
                        frame.payload.to_vec(),
                        max_msg_bytes,
                    ) {
                        ch.last_unreliable_ordered_seq = seq;
                        peer.fragments_reassembled += 1;
                        delivered.push((RpcTransferMode::UnreliableOrdered, full));
                    }
                }
            }
        }

        if let Some((ack_s, ack_b)) = immediate_ack {
            let local_id = self.local_peer_id;
            if send_scratch_datagram(&self.socket, &mut self.tx_scratch, src_addr, |buf| {
                write_ack_only(buf, local_id, ch_id, ack_s, ack_b);
            })? {
                summary.datagrams_sent += 1;
            }
        }

        for (mode, payload) in self.scratch_delivered.drain(..) {
            self.inbound_messages.push_back(UdpReceivedPacket {
                sender_peer: sender_pid,
                channel: ch_id,
                transfer_mode: mode,
                payload,
            });
        }
        Ok(())
    }

    fn challenge_cookie(&self, addr: SocketAddr, client_nonce: u64) -> u64 {
        let mut h = self.server_secret ^ client_nonce ^ u64::from(addr.port());
        match addr.ip() {
            std::net::IpAddr::V4(v4) => {
                h ^= u64::from(u32::from_le_bytes(v4.octets()));
            }
            std::net::IpAddr::V6(v6) => {
                for seg in v6.segments() {
                    h = h.rotate_left(11) ^ u64::from(seg);
                }
            }
        }
        h = h.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        h ^ (h >> 30)
    }
}

#[allow(clippy::too_many_arguments)]
fn deliver_reliable_payload(
    ch: &mut ChannelState,
    fragments_reassembled: &mut u64,
    max_msg_bytes: usize,
    delivered: &mut Vec<(RpcTransferMode, Vec<u8>)>,
    msg_id: u32,
    frag_index: u16,
    frag_count: u16,
    payload: Vec<u8>,
) {
    if frag_count == 1 {
        ch.reliable_fragments = None;
        if payload.len() <= max_msg_bytes {
            delivered.push((RpcTransferMode::Reliable, payload));
        }
    } else {
        let mut active = match ch.reliable_fragments.take() {
            Some((existing_msg, buf)) if existing_msg == msg_id => buf,
            _ => PartialFragmentBuffer::new(frag_count),
        };
        match active.insert(frag_index, payload, max_msg_bytes) {
            Ok(Some(full)) => {
                *fragments_reassembled += 1;
                delivered.push((RpcTransferMode::Reliable, full));
            }
            Ok(None) => {
                ch.reliable_fragments = Some((msg_id, active));
            }
            Err(()) => {
                ch.reliable_fragments = None;
            }
        }
    }
}

#[inline]
fn is_unroutable_loopback_mismatch(local: SocketAddr, dest: SocketAddr) -> bool {
    local.is_ipv4() == dest.is_ipv4()
        && !local.ip().is_unspecified()
        && !dest.ip().is_unspecified()
        && local.ip().is_loopback() != dest.ip().is_loopback()
        && dest.port() != 0
}

#[inline]
fn send_socket_datagram(
    socket: &UdpSocket,
    addr: SocketAddr,
    bytes: &[u8],
) -> Result<bool, UdpTransportError> {
    match socket.send_to(bytes, addr) {
        Ok(_) => Ok(true),
        Err(e)
            if matches!(
                e.kind(),
                ErrorKind::WouldBlock
                    | ErrorKind::Interrupted
                    | ErrorKind::ConnectionReset
                    | ErrorKind::ConnectionRefused
                    | ErrorKind::AddrNotAvailable
                    | ErrorKind::NetworkUnreachable
                    | ErrorKind::HostUnreachable
            ) =>
        {
            Ok(false)
        }
        // Linux returns EINVAL (InvalidInput) rather than macOS's EADDRNOTAVAIL
        // when sending between a loopback-bound socket and a non-loopback peer
        // address of the same IP family. Drop only that per-destination routing
        // failure without masking real EINVAL bugs (family mismatch, port 0,
        // unspecified address, invalid fd, etc.).
        Err(e)
            if e.kind() == ErrorKind::InvalidInput
                && socket
                    .local_addr()
                    .is_ok_and(|local| is_unroutable_loopback_mismatch(local, addr)) =>
        {
            Ok(false)
        }
        Err(e) => Err(UdpTransportError::Io(e)),
    }
}

#[inline]
fn send_scratch_datagram(
    socket: &UdpSocket,
    tx_scratch: &mut Vec<u8>,
    addr: SocketAddr,
    encode: impl FnOnce(&mut Vec<u8>),
) -> Result<bool, UdpTransportError> {
    tx_scratch.clear();
    encode(tx_scratch);
    send_socket_datagram(socket, addr, tx_scratch)
}

#[inline]
fn push_tx_span(
    tx_scratch: &mut Vec<u8>,
    tx_spans: &mut Vec<(SocketAddr, usize, usize)>,
    addr: SocketAddr,
    encode: impl FnOnce(&mut Vec<u8>),
) {
    let start = tx_scratch.len();
    encode(tx_scratch);
    tx_spans.push((addr, start, tx_scratch.len()));
}

fn reassemble_unreliable(
    ch: &mut ChannelState,
    mode_tag: u8,
    msg_id: u32,
    frag_index: u16,
    frag_count: u16,
    payload: Vec<u8>,
    max_msg_bytes: usize,
) -> Option<Vec<u8>> {
    if !ch.unreliable_reassembly.contains_key(&(mode_tag, msg_id))
        && ch.unreliable_reassembly.len() >= MAX_REASSEMBLY_PENDING_MESSAGES
        && let Some(&oldest_key) = ch.unreliable_reassembly.keys().next()
    {
        ch.unreliable_reassembly.remove(&oldest_key);
    }
    let buf = ch
        .unreliable_reassembly
        .entry((mode_tag, msg_id))
        .or_insert_with(|| PartialFragmentBuffer::new(frag_count));
    if buf.frag_count != frag_count {
        return None;
    }
    match buf.insert(frag_index, payload, max_msg_bytes) {
        Ok(Some(full)) => {
            ch.unreliable_reassembly.remove(&(mode_tag, msg_id));
            return Some(full);
        }
        Ok(None) => {}
        Err(()) => {
            ch.unreliable_reassembly.remove(&(mode_tag, msg_id));
        }
    }
    None
}

/// Peeks the [`NetObjectId`] from an `FPSY` [`MultiplayerSynchronizer`] wire payload.
fn peek_sync_object_id(bytes: &[u8]) -> Result<NetObjectId, MultiplayerError> {
    let mut r = BitPackReader::new(bytes);
    let magic = [
        r.read_bits(8)? as u8,
        r.read_bits(8)? as u8,
        r.read_bits(8)? as u8,
        r.read_bits(8)? as u8,
    ];
    if magic != *b"FPSY" {
        return Err(MultiplayerError::InvalidPacket(
            "bad sync packet magic".into(),
        ));
    }
    let version = r.read_bits(8)? as u8;
    if version != 1 {
        return Err(MultiplayerError::InvalidPacket(format!(
            "unsupported sync version {version}"
        )));
    }
    let lo = u64::from(r.read_bits(32)?);
    let hi = u64::from(r.read_bits(32)?);
    Ok(NetObjectId(lo | (hi << 32)))
}

// =========================================================================
// Wire Encoding / Decoding Helpers (zero-alloc scratch writers, zero unsafe)
// =========================================================================

struct WireReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> WireReader<'a> {
    #[inline]
    const fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    #[inline]
    fn take<const N: usize>(&mut self) -> Option<[u8; N]> {
        let end = self.pos.checked_add(N)?;
        let slice = self.buf.get(self.pos..end)?;
        self.pos = end;
        slice.try_into().ok()
    }

    #[inline]
    fn read_u8(&mut self) -> Option<u8> {
        let b = *self.buf.get(self.pos)?;
        self.pos += 1;
        Some(b)
    }

    #[inline]
    fn read_u16(&mut self) -> Option<u16> {
        Some(u16::from_le_bytes(self.take()?))
    }

    #[inline]
    fn read_u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take()?))
    }

    #[inline]
    fn read_i32(&mut self) -> Option<i32> {
        Some(i32::from_le_bytes(self.take()?))
    }

    #[inline]
    fn read_u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take()?))
    }

    #[inline]
    fn read_slice(&mut self, len: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(len)?;
        let slice = self.buf.get(self.pos..end)?;
        self.pos = end;
        Some(slice)
    }
}

#[inline]
fn write_wire_header(out: &mut Vec<u8>, kind: WireKind) {
    out.extend_from_slice(&WIRE_MAGIC);
    out.push(kind as u8);
}

#[inline]
fn write_connect_syn(out: &mut Vec<u8>, client_nonce: u64) {
    write_wire_header(out, WireKind::ConnectSyn);
    out.extend_from_slice(&client_nonce.to_le_bytes());
}

#[inline]
fn decode_connect_syn(rest: &[u8]) -> Option<u64> {
    WireReader::new(rest).read_u64()
}

#[inline]
fn write_challenge(out: &mut Vec<u8>, nonce: u64, cookie: u64, assigned_peer_id: i32) {
    write_wire_header(out, WireKind::Challenge);
    out.extend_from_slice(&nonce.to_le_bytes());
    out.extend_from_slice(&cookie.to_le_bytes());
    out.extend_from_slice(&assigned_peer_id.to_le_bytes());
}

#[inline]
fn decode_challenge(rest: &[u8]) -> Option<(u64, u64, i32)> {
    let mut r = WireReader::new(rest);
    Some((r.read_u64()?, r.read_u64()?, r.read_i32()?))
}

#[inline]
fn write_connect_ack(out: &mut Vec<u8>, nonce: u64, cookie: u64) {
    write_wire_header(out, WireKind::ConnectAck);
    out.extend_from_slice(&nonce.to_le_bytes());
    out.extend_from_slice(&cookie.to_le_bytes());
}

#[inline]
fn decode_connect_ack(rest: &[u8]) -> Option<(u64, u64)> {
    let mut r = WireReader::new(rest);
    Some((r.read_u64()?, r.read_u64()?))
}

#[inline]
fn write_connected_confirm(out: &mut Vec<u8>, assigned_peer_id: i32) {
    write_wire_header(out, WireKind::ConnectedConfirm);
    out.extend_from_slice(&assigned_peer_id.to_le_bytes());
}

#[inline]
fn decode_connected_confirm(rest: &[u8]) -> Option<i32> {
    WireReader::new(rest).read_i32()
}

#[inline]
fn write_disconnect(out: &mut Vec<u8>, peer_id: i32) {
    write_wire_header(out, WireKind::Disconnect);
    out.extend_from_slice(&peer_id.to_le_bytes());
}

#[inline]
fn decode_disconnect(rest: &[u8]) -> Option<i32> {
    decode_connected_confirm(rest)
}

#[inline]
fn write_ping(out: &mut Vec<u8>, sender_peer: i32, ping_seq: u32, ts_us: u64) {
    write_wire_header(out, WireKind::Ping);
    out.extend_from_slice(&sender_peer.to_le_bytes());
    out.extend_from_slice(&ping_seq.to_le_bytes());
    out.extend_from_slice(&ts_us.to_le_bytes());
}

#[inline]
fn decode_ping(rest: &[u8]) -> Option<(i32, u32, u64)> {
    let mut r = WireReader::new(rest);
    Some((r.read_i32()?, r.read_u32()?, r.read_u64()?))
}

#[inline]
fn write_pong(out: &mut Vec<u8>, sender_peer: i32, ping_seq: u32, ts_us: u64) {
    write_wire_header(out, WireKind::Pong);
    out.extend_from_slice(&sender_peer.to_le_bytes());
    out.extend_from_slice(&ping_seq.to_le_bytes());
    out.extend_from_slice(&ts_us.to_le_bytes());
}

#[inline]
fn decode_pong(rest: &[u8]) -> Option<(i32, u32, u64)> {
    decode_ping(rest)
}

#[inline]
fn write_ack_only(
    out: &mut Vec<u8>,
    sender_peer: i32,
    channel: u8,
    ack_seq: u32,
    ack_bitfield: u32,
) {
    write_wire_header(out, WireKind::AckOnly);
    out.extend_from_slice(&sender_peer.to_le_bytes());
    out.push(channel);
    out.extend_from_slice(&ack_seq.to_le_bytes());
    out.extend_from_slice(&ack_bitfield.to_le_bytes());
}

#[inline]
fn decode_ack_only(rest: &[u8]) -> Option<(i32, u8, u32, u32)> {
    let mut r = WireReader::new(rest);
    Some((r.read_i32()?, r.read_u8()?, r.read_u32()?, r.read_u32()?))
}

#[allow(clippy::too_many_arguments)]
fn write_data_frame(
    out: &mut Vec<u8>,
    sender_peer: i32,
    channel: u8,
    transfer_mode: RpcTransferMode,
    ack_seq: u32,
    ack_bitfield: u32,
    seq: u32,
    msg_id: u32,
    frag_index: u16,
    frag_count: u16,
    payload: &[u8],
) {
    write_wire_header(out, WireKind::Data);
    out.extend_from_slice(&sender_peer.to_le_bytes());
    out.push(channel);
    out.push(match transfer_mode {
        RpcTransferMode::Unreliable => 0,
        RpcTransferMode::UnreliableOrdered => 1,
        RpcTransferMode::Reliable => 2,
    });
    out.extend_from_slice(&ack_seq.to_le_bytes());
    out.extend_from_slice(&ack_bitfield.to_le_bytes());
    out.extend_from_slice(&seq.to_le_bytes());
    out.extend_from_slice(&msg_id.to_le_bytes());
    out.extend_from_slice(&frag_index.to_le_bytes());
    out.extend_from_slice(&frag_count.to_le_bytes());
    let len = payload.len().min(usize::from(u16::MAX)) as u16;
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(&payload[..usize::from(len)]);
}

fn decode_data_frame_ref(rest: &[u8]) -> Option<WireDataFrameRef<'_>> {
    let mut r = WireReader::new(rest);
    let sender_peer = r.read_i32()?;
    let channel = r.read_u8()?;
    let transfer_mode = match r.read_u8()? {
        0 => RpcTransferMode::Unreliable,
        1 => RpcTransferMode::UnreliableOrdered,
        2 => RpcTransferMode::Reliable,
        _ => return None,
    };
    let ack_seq = r.read_u32()?;
    let ack_bitfield = r.read_u32()?;
    let seq = r.read_u32()?;
    let msg_id = r.read_u32()?;
    let frag_index = r.read_u16()?;
    let frag_count = r.read_u16()?;
    let payload_len = usize::from(r.read_u16()?);
    let payload = r.read_slice(payload_len)?;
    Some(WireDataFrameRef {
        sender_peer,
        channel,
        transfer_mode,
        ack_seq,
        ack_bitfield,
        seq,
        msg_id,
        frag_index,
        frag_count,
        payload,
    })
}

/// Convenience helper dispatching an RPC through `scene.rpc.call_rpc` and sending remote
/// deliveries over `peer`.
pub fn call_and_send_rpc(
    peer: &mut UdpMultiplayerPeer,
    scene: &mut SceneMultiplayer,
    object_id: NetObjectId,
    target_peer: i32,
    method: &str,
    args: Vec<IrValue>,
) -> Result<Vec<RpcDelivery>, UdpTransportError> {
    let deliveries = scene.rpc.call_rpc(object_id, target_peer, method, args)?;
    peer.send_rpc_deliveries(&deliveries)?;
    Ok(deliveries)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::godot_multiplayer::{
        MultiplayerSynchronizer, PropertyQuantization, ReplicatedPropertyConfig, ReplicationMode,
        RpcConfig, RpcMode, SceneReplicationConfig,
    };
    use std::net::{IpAddr, Ipv4Addr};
    use std::thread;

    fn loopback_ephemeral() -> SocketAddr {
        SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0)
    }

    fn connect_pair(
        server: &mut UdpMultiplayerPeer,
        clients: &mut [&mut UdpMultiplayerPeer],
        server_scene: Option<&mut SceneMultiplayer>,
        client_scenes: Option<&mut [SceneMultiplayer]>,
    ) {
        let mut s_scene = server_scene;
        let mut c_scenes = client_scenes;
        for _ in 0..40 {
            if let Some(sc) = s_scene.as_deref_mut() {
                server.poll_into_scene_multiplayer(sc).unwrap();
            } else {
                server.poll().unwrap();
            }
            for (idx, cl) in clients.iter_mut().enumerate() {
                if let Some(scenes) = c_scenes.as_deref_mut() {
                    cl.poll_into_scene_multiplayer(&mut scenes[idx]).unwrap();
                } else {
                    cl.poll().unwrap();
                }
            }
            let all_connected = clients
                .iter()
                .all(|c| c.connection_status() == UdpConnectionStatus::Connected)
                && server.connected_peers().len() == clients.len();
            if all_connected {
                return;
            }
            thread::sleep(Duration::from_millis(5));
        }
        panic!(
            "UDP handshake did not converge (server peers: {:?})",
            server.connected_peers()
        );
    }

    #[test]
    fn live_loopback_handshake_multi_peer_rpc_and_synchronizer_deltas() {
        let cfg = UdpTransportConfig::default();
        let mut server = UdpMultiplayerPeer::create_server(loopback_ephemeral(), cfg).unwrap();
        let server_addr = server.local_addr().unwrap();

        let mut client_a =
            UdpMultiplayerPeer::create_client(loopback_ephemeral(), server_addr, cfg).unwrap();
        let mut client_b =
            UdpMultiplayerPeer::create_client(loopback_ephemeral(), server_addr, cfg).unwrap();

        let mut srv_scene = SceneMultiplayer::new(SERVER_PEER_ID, "/root/Arena");
        let mut cl_scenes = [
            SceneMultiplayer::new(2, "/root/Arena"),
            SceneMultiplayer::new(3, "/root/Arena"),
        ];

        connect_pair(
            &mut server,
            &mut [&mut client_a, &mut client_b],
            Some(&mut srv_scene),
            Some(&mut cl_scenes),
        );

        let peer_a_id = client_a.local_peer_id();
        let peer_b_id = client_b.local_peer_id();
        assert_ne!(peer_a_id, peer_b_id);
        assert!(peer_a_id >= 2 && peer_b_id >= 2);
        // Re-align client scene local IDs to assigned peer IDs if needed
        if peer_a_id != 2 || peer_b_id != 3 {
            cl_scenes = [
                SceneMultiplayer::new(peer_a_id, "/root/Arena"),
                SceneMultiplayer::new(peer_b_id, "/root/Arena"),
            ];
            cl_scenes[0].connect_peer(SERVER_PEER_ID).unwrap();
            cl_scenes[1].connect_peer(SERVER_PEER_ID).unwrap();
        }

        // Spawn a synchronized server entity + register allowlist on all peers
        srv_scene
            .spawner
            .add_spawnable_scene("res://player.fscn", None);
        cl_scenes[0]
            .spawner
            .add_spawnable_scene("res://player.fscn", None);
        cl_scenes[1]
            .spawner
            .add_spawnable_scene("res://player.fscn", None);
        let mut rep_cfg = SceneReplicationConfig::new();
        rep_cfg
            .add_property(ReplicatedPropertyConfig::new(
                "position",
                true,
                ReplicationMode::OnChange,
                PropertyQuantization::QuantizedVec3 {
                    min: [-50.0, -50.0, -50.0],
                    max: [50.0, 50.0, 50.0],
                    bits_per_axis: 16,
                },
            ))
            .unwrap();

        let spawned = srv_scene
            .spawn_synchronized_entity(
                "res://player.fscn",
                SERVER_PEER_ID,
                IrValue::String("Boss".into()),
                vec![("position".into(), IrValue::Vec3([1.0, 2.0, 3.0]))],
                Some(rep_cfg.clone()),
            )
            .unwrap();

        // Hydrate clients via server spawner snapshot sent as a real UDP packet
        let snap_a = srv_scene
            .spawner
            .encode_late_joiner_snapshot(peer_a_id, &srv_scene.synchronizers)
            .unwrap();
        let snap_b = srv_scene
            .spawner
            .encode_late_joiner_snapshot(peer_b_id, &srv_scene.synchronizers)
            .unwrap();
        server
            .send_packet(peer_a_id, 0, RpcTransferMode::Reliable, &snap_a)
            .unwrap();
        server
            .send_packet(peer_b_id, 0, RpcTransferMode::Reliable, &snap_b)
            .unwrap();
        thread::sleep(Duration::from_millis(5));
        let rep_a = client_a
            .poll_into_scene_multiplayer(&mut cl_scenes[0])
            .unwrap();
        let rep_b = client_b
            .poll_into_scene_multiplayer(&mut cl_scenes[1])
            .unwrap();
        assert_eq!(rep_a.custom_packets.len(), 1);
        assert_eq!(rep_b.custom_packets.len(), 1);
        cl_scenes[0]
            .join_from_snapshot(SERVER_PEER_ID, &rep_a.custom_packets[0].payload, &rep_cfg)
            .unwrap();
        cl_scenes[1]
            .join_from_snapshot(SERVER_PEER_ID, &rep_b.custom_packets[0].payload, &rep_cfg)
            .unwrap();

        // Register bidirectional @rpc on server and clients
        let rpc_cfg = RpcConfig::new(
            "hit_confirm",
            RpcMode::AnyPeer,
            RpcTransferMode::Reliable,
            false,
            1,
        );
        srv_scene
            .rpc
            .register_rpc(spawned.object_id, rpc_cfg.clone())
            .unwrap();
        cl_scenes[0]
            .rpc
            .register_rpc(spawned.object_id, rpc_cfg.clone())
            .unwrap();
        cl_scenes[1]
            .rpc
            .register_rpc(spawned.object_id, rpc_cfg)
            .unwrap();

        // Client A invokes @rpc -> Server over real UDP
        call_and_send_rpc(
            &mut client_a,
            &mut cl_scenes[0],
            spawned.object_id,
            SERVER_PEER_ID,
            "hit_confirm",
            vec![IrValue::I64(42), IrValue::String("crit".into())],
        )
        .unwrap();

        // Server updates synchronizer position & broadcasts delta -> both clients
        srv_scene
            .synchronizers
            .get_mut(&spawned.object_id)
            .unwrap()
            .set_property("position", IrValue::Vec3([12.5, 4.0, -7.25]))
            .unwrap();
        let txs = srv_scene.poll_synchronizers(10, 0.016).unwrap();
        server.send_sync_transmissions(&txs, 2).unwrap();

        thread::sleep(Duration::from_millis(8));
        let srv_rep = server.poll_into_scene_multiplayer(&mut srv_scene).unwrap();
        let cl_a_rep = client_a
            .poll_into_scene_multiplayer(&mut cl_scenes[0])
            .unwrap();
        let cl_b_rep = client_b
            .poll_into_scene_multiplayer(&mut cl_scenes[1])
            .unwrap();

        assert_eq!(srv_rep.received_rpcs.len(), 1);
        assert_eq!(srv_rep.received_rpcs[0].method, "hit_confirm");
        assert_eq!(srv_rep.received_rpcs[0].args[0], IrValue::I64(42));
        assert_eq!(cl_a_rep.applied_syncs.len(), 1);
        assert_eq!(cl_b_rep.applied_syncs.len(), 1);

        let pos_b = cl_scenes[1]
            .synchronizers
            .get(&spawned.object_id)
            .unwrap()
            .get_property("position")
            .cloned()
            .unwrap();
        if let IrValue::Vec3(p) = pos_b {
            assert!((p[0] - 12.5).abs() < 0.02);
            assert!((p[1] - 4.0).abs() < 0.02);
            assert!((p[2] - (-7.25)).abs() < 0.02);
        } else {
            panic!("expected Vec3 position, got {pos_b:?}");
        }
    }

    #[test]
    fn mtu_fragmentation_reassembly_and_unreliable_channel_modes_over_loopback() {
        let cfg = UdpTransportConfig {
            mtu_payload_bytes: 256,
            max_send_window: 32,
            ..UdpTransportConfig::default()
        };
        let mut server = UdpMultiplayerPeer::create_server(loopback_ephemeral(), cfg).unwrap();
        let srv_addr = server.local_addr().unwrap();
        let mut client =
            UdpMultiplayerPeer::create_client(loopback_ephemeral(), srv_addr, cfg).unwrap();
        connect_pair(&mut server, &mut [&mut client], None, None);

        // Send a 3,500-byte payload (> 13 MTU fragments) reliably from client to server
        let big_payload: Vec<u8> = (0..3500).map(|i| ((i * 37 + 11) % 251) as u8).collect();
        client
            .send_packet(SERVER_PEER_ID, 0, RpcTransferMode::Reliable, &big_payload)
            .unwrap();

        let mut received = Vec::new();
        for _ in 0..20 {
            server.poll().unwrap();
            client.poll().unwrap();
            received.extend(server.drain_inbound_packets());
            if !received.is_empty() {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(received.len(), 1);
        assert_eq!(received[0].payload, big_payload);
        assert!(
            server
                .peer_stats(client.local_peer_id())
                .unwrap()
                .fragments_reassembled
                >= 1
        );

        // Verify UnreliableOrdered drops stale out-of-order datagrams and Unreliable drops old seqs
        let cid = client.local_peer_id();
        let make_frame = |ch: u8, mode: RpcTransferMode, seq: u32, msg_id: u32, payload: &[u8]| {
            let mut buf = Vec::with_capacity(64);
            write_data_frame(&mut buf, cid, ch, mode, 0, 0, seq, msg_id, 0, 1, payload);
            buf
        };
        client
            .socket
            .send_to(
                &make_frame(3, RpcTransferMode::UnreliableOrdered, 5, 1, b"newer"),
                srv_addr,
            )
            .unwrap();
        client
            .socket
            .send_to(
                &make_frame(3, RpcTransferMode::UnreliableOrdered, 3, 2, b"older"),
                srv_addr,
            )
            .unwrap();
        client
            .socket
            .send_to(
                &make_frame(4, RpcTransferMode::Unreliable, 30, 1, b"u30"),
                srv_addr,
            )
            .unwrap();
        client
            .socket
            .send_to(
                &make_frame(4, RpcTransferMode::Unreliable, 5, 2, b"u5"),
                srv_addr,
            )
            .unwrap();
        thread::sleep(Duration::from_millis(5));
        server.poll().unwrap();
        let mixed_pkts = server.drain_inbound_packets();
        assert_eq!(mixed_pkts.len(), 2);
        assert_eq!(mixed_pkts[0].payload, b"newer");
        assert_eq!(mixed_pkts[1].payload, b"u30");
        assert!(server.peer_stats(cid).unwrap().stale_dropped >= 2);
    }

    #[test]
    fn real_udp_loss_and_out_of_order_recovery_with_rto_exponential_backoff() {
        // Real 127.0.0.1:0 middlebox proxy socket that deterministically:
        // 1) Drops the 2nd Reliable data datagram once (simulating real UDP packet loss)
        // 2) Reorders datagrams #3 and #4 out of order over genuine OS UDP sockets!
        let cfg = UdpTransportConfig {
            initial_rto: Duration::from_millis(25),
            min_rto: Duration::from_millis(15),
            max_rto: Duration::from_millis(400),
            max_send_window: 16,
            ..UdpTransportConfig::default()
        };
        let mut server = UdpMultiplayerPeer::create_server(loopback_ephemeral(), cfg).unwrap();
        let srv_addr = server.local_addr().unwrap();

        let proxy = UdpSocket::bind(loopback_ephemeral()).unwrap();
        proxy.set_nonblocking(true).unwrap();
        let proxy_addr = proxy.local_addr().unwrap();

        let mut client =
            UdpMultiplayerPeer::create_client(loopback_ephemeral(), proxy_addr, cfg).unwrap();
        let client_addr = client.local_addr().unwrap();

        // Pump proxy helper routing packets both directions with optional drop/reorder once connected
        let mut data_from_client_idx = 0usize;
        let mut held_reorder: Option<Vec<u8>> = None;

        let pump_proxy = |data_idx: &mut usize, held: &mut Option<Vec<u8>>| {
            let mut buf = [0u8; MAX_DATAGRAM_BYTES];
            loop {
                match proxy.recv_from(&mut buf) {
                    Ok((len, src)) => {
                        let pkt = buf[..len].to_vec();
                        if src == client_addr {
                            // Data frame opcode is 9
                            if pkt.len() >= 5
                                && pkt[..4] == WIRE_MAGIC
                                && pkt[4] == WireKind::Data as u8
                            {
                                *data_idx += 1;
                                if *data_idx == 2 {
                                    // Drop packet #2 completely! RTO backoff must recover it.
                                    continue;
                                }
                                if *data_idx == 3 {
                                    // Hold packet #3 so #4 arrives before #3 (out-of-order!)
                                    *held = Some(pkt);
                                    continue;
                                }
                                proxy.send_to(&pkt, srv_addr).unwrap();
                                if let Some(delayed) = held.take() {
                                    proxy.send_to(&delayed, srv_addr).unwrap();
                                }
                            } else {
                                proxy.send_to(&pkt, srv_addr).unwrap();
                            }
                        } else if src == srv_addr {
                            proxy.send_to(&pkt, client_addr).unwrap();
                        }
                    }
                    Err(e) if e.kind() == ErrorKind::WouldBlock => break,
                    Err(e) => panic!("proxy error: {e}"),
                }
            }
        };

        // Handshake through live UDP proxy
        let mut t = Instant::now();
        for _ in 0..30 {
            client.poll_at(t).unwrap();
            pump_proxy(&mut data_from_client_idx, &mut held_reorder);
            server.poll_at(t).unwrap();
            pump_proxy(&mut data_from_client_idx, &mut held_reorder);
            client.poll_at(t).unwrap();
            if client.connection_status() == UdpConnectionStatus::Connected
                && server.connected_peers().len() == 1
            {
                break;
            }
            thread::sleep(Duration::from_millis(2));
            t += Duration::from_millis(10);
        }
        assert_eq!(client.connection_status(), UdpConnectionStatus::Connected);

        // Send 5 Reliable messages (seq 1..=5). Proxy drops #2 and reverses #3/#4.
        for i in 1..=5u32 {
            let msg = format!("msg-{i}").into_bytes();
            client
                .send_packet_at(SERVER_PEER_ID, 0, RpcTransferMode::Reliable, &msg, t)
                .unwrap();
        }
        // Pump proxy <-> server <-> client until all 5 outbound datagrams cleared proxy and server ACKed 1,3,4,5
        for _ in 0..20 {
            pump_proxy(&mut data_from_client_idx, &mut held_reorder);
            server.poll_at(t).unwrap();
            pump_proxy(&mut data_from_client_idx, &mut held_reorder);
            client.poll_at(t).unwrap();
            if data_from_client_idx >= 5
                && client
                    .peer_stats(SERVER_PEER_ID)
                    .unwrap()
                    .reliable_in_flight
                    == 1
            {
                break;
            }
            thread::sleep(Duration::from_millis(2));
        }
        // Selective ACK bitfield acknowledged 1, 3, 4, 5 -> ONLY seq 2 remains in_flight!
        assert_eq!(
            client
                .peer_stats(SERVER_PEER_ID)
                .unwrap()
                .reliable_in_flight,
            1
        );
        // Before retransmission of #2, ONLY seq 1 should be delivered (3, 4, 5 held in reorder queue!)
        let before_rto = server.drain_inbound_packets();
        assert_eq!(before_rto.len(), 1);
        assert_eq!(before_rto[0].payload, b"msg-1");

        // Advance virtual clock beyond initial_rto (25ms) -> client retransmits ONLY #2, doubling its RTO to 50ms
        t += Duration::from_millis(30);
        let c_poll = client.poll_at(t).unwrap();
        assert_eq!(c_poll.packets_retransmitted, 1);

        // Verify exponential backoff: 30ms later is < 50ms doubled RTO -> no immediate second retransmit!
        t += Duration::from_millis(30);
        let c_poll_wait = client.poll_at(t).unwrap();
        assert_eq!(c_poll_wait.packets_retransmitted, 0);

        // Pump proxy -> server -> client to deliver #2 and ACK it
        let mut after_rto = Vec::new();
        for _ in 0..20 {
            pump_proxy(&mut data_from_client_idx, &mut held_reorder);
            server.poll_at(t).unwrap();
            pump_proxy(&mut data_from_client_idx, &mut held_reorder);
            client.poll_at(t).unwrap();
            after_rto.extend(server.drain_inbound_packets());
            if after_rto.len() == 4
                && client
                    .peer_stats(SERVER_PEER_ID)
                    .unwrap()
                    .reliable_in_flight
                    == 0
            {
                break;
            }
            thread::sleep(Duration::from_millis(2));
        }

        let payloads: Vec<String> = after_rto
            .into_iter()
            .map(|p| String::from_utf8(p.payload).unwrap())
            .collect();
        assert_eq!(payloads, vec!["msg-2", "msg-3", "msg-4", "msg-5"]);

        // Client sliding window should now be completely clear (all 5 ACKed!)
        let cid = client.local_peer_id();
        assert_eq!(
            client
                .peer_stats(SERVER_PEER_ID)
                .unwrap()
                .reliable_in_flight,
            0
        );
        assert_eq!(
            client
                .peer_stats(SERVER_PEER_ID)
                .unwrap()
                .packets_retransmitted,
            1
        );
        assert!(server.peer_stats(cid).unwrap().packets_received >= 5);
    }

    #[test]
    fn sliding_window_backpressure_and_keepalive_rtt_and_ack_bitfield() {
        let cfg = UdpTransportConfig {
            max_send_window: 4,
            keepalive_interval: Duration::from_millis(20),
            initial_rto: Duration::from_millis(30),
            ..UdpTransportConfig::default()
        };
        let mut server = UdpMultiplayerPeer::create_server(loopback_ephemeral(), cfg).unwrap();
        let srv_addr = server.local_addr().unwrap();
        let mut client =
            UdpMultiplayerPeer::create_client(loopback_ephemeral(), srv_addr, cfg).unwrap();
        connect_pair(&mut server, &mut [&mut client], None, None);

        // Queue 10 Reliable packets while max_send_window == 4
        let mut t = Instant::now();
        for i in 1..=10u32 {
            client
                .send_packet_at(
                    SERVER_PEER_ID,
                    0,
                    RpcTransferMode::Reliable,
                    format!("win-{i}").as_bytes(),
                    t,
                )
                .unwrap();
        }
        let c_stats = client.peer_stats(SERVER_PEER_ID).unwrap();
        assert_eq!(c_stats.reliable_in_flight, 4);
        assert_eq!(c_stats.reliable_queued, 6);

        // Pump exchanges until all 10 messages arrive in exact order and keepalive RTT updates
        let mut received = Vec::new();
        for _ in 0..16 {
            t += Duration::from_millis(25);
            server.poll_at(t).unwrap();
            client.poll_at(t).unwrap();
            for p in server.drain_inbound_packets() {
                received.push(String::from_utf8(p.payload).unwrap());
            }
            if received.len() == 10
                && client
                    .peer_stats(SERVER_PEER_ID)
                    .unwrap()
                    .reliable_in_flight
                    == 0
            {
                break;
            }
            thread::sleep(Duration::from_millis(2));
        }

        let expected: Vec<String> = (1..=10).map(|i| format!("win-{i}")).collect();
        assert_eq!(received, expected);
        let final_stats = client.peer_stats(SERVER_PEER_ID).unwrap();
        assert_eq!(final_stats.reliable_in_flight, 0);
        assert_eq!(final_stats.reliable_queued, 0);
        assert!(final_stats.srtt_ms >= 0.0 && final_stats.srtt_ms.is_finite());

        // Disconnect propagation cleans connected peer list
        client.close().unwrap();
        thread::sleep(Duration::from_millis(4));
        let mut srv_scene = SceneMultiplayer::new(SERVER_PEER_ID, "/root");
        srv_scene.connect_peer(client.local_peer_id()).unwrap();
        let rep = server.poll_into_scene_multiplayer(&mut srv_scene).unwrap();
        assert_eq!(rep.disconnected_peers, vec![client.local_peer_id()]);
        assert!(server.connected_peers().is_empty());
    }

    #[test]
    fn steady_state_udp_loopback_scratch_and_report_reuse_zero_reallocation() {
        let cfg = UdpTransportConfig::default();
        let mut server = UdpMultiplayerPeer::create_server(loopback_ephemeral(), cfg).unwrap();
        let srv_addr = server.local_addr().unwrap();
        let mut client =
            UdpMultiplayerPeer::create_client(loopback_ephemeral(), srv_addr, cfg).unwrap();

        let mut srv_scene = SceneMultiplayer::new(SERVER_PEER_ID, "/root/World");
        let mut cli_scenes = [SceneMultiplayer::new(2, "/root/World")];
        connect_pair(
            &mut server,
            &mut [&mut client],
            Some(&mut srv_scene),
            Some(&mut cli_scenes),
        );
        let cli_scene = &mut cli_scenes[0];

        let mut sync_cfg = SceneReplicationConfig::new();
        sync_cfg
            .add_property(ReplicatedPropertyConfig::new(
                "pos",
                true,
                ReplicationMode::Always,
                PropertyQuantization::Exact,
            ))
            .unwrap();
        let obj_id = NetObjectId(55);
        let mut srv_sync =
            MultiplayerSynchronizer::new(obj_id, "/root/Player", SERVER_PEER_ID, sync_cfg.clone());
        let cli_sync =
            MultiplayerSynchronizer::new(obj_id, "/root/Player", SERVER_PEER_ID, sync_cfg);
        srv_sync
            .set_property("pos", IrValue::Vec3([0.0, 1.0, 0.0]))
            .unwrap();
        srv_scene.synchronizers.insert(obj_id, srv_sync);
        cli_scene.synchronizers.insert(obj_id, cli_sync);
        srv_scene
            .rpc
            .register_object(obj_id, "/root/Player", SERVER_PEER_ID);
        cli_scene
            .rpc
            .register_object(obj_id, "/root/Player", SERVER_PEER_ID);
        let rpc_cfg = RpcConfig::new(
            "ping_state",
            RpcMode::Authority,
            RpcTransferMode::Unreliable,
            false,
            0,
        );
        srv_scene.rpc.register_rpc(obj_id, rpc_cfg.clone()).unwrap();
        cli_scene.rpc.register_rpc(obj_id, rpc_cfg).unwrap();

        let mut srv_report = UdpScenePollReport::default();
        let mut cli_report = UdpScenePollReport::default();
        cli_report.received_rpcs.reserve(64);
        cli_report.applied_syncs.reserve(64);

        // Warmup ticks to size UDP scratch arenas + confirm pipeline delivery
        for tick in 1..=6u64 {
            srv_scene
                .synchronizers
                .get_mut(&obj_id)
                .unwrap()
                .set_property("pos", IrValue::Vec3([tick as f32, 1.0, 0.0]))
                .unwrap();
            server
                .poll_and_send_scene_synchronizers(&mut srv_scene, tick, 0.016, 0)
                .unwrap();
            server
                .call_and_send_rpc_wire(
                    &mut srv_scene,
                    obj_id,
                    0,
                    "ping_state",
                    vec![IrValue::I64(tick as i64)],
                )
                .unwrap();
            thread::sleep(Duration::from_millis(1));
            server
                .poll_into_scene_multiplayer_into(&mut srv_scene, &mut srv_report)
                .unwrap();
            client
                .poll_into_scene_multiplayer_into(cli_scene, &mut cli_report)
                .unwrap();
        }

        let srv_tx_ptr = server.tx_scratch.as_ptr();
        let srv_tx_cap = server.tx_scratch.capacity();
        let srv_spans_ptr = server.tx_spans.as_ptr();
        let srv_spans_cap = server.tx_spans.capacity();
        let cli_rpc_ptr = cli_report.received_rpcs.as_ptr();
        let cli_rpc_cap = cli_report.received_rpcs.capacity();
        let cli_sync_ptr = cli_report.applied_syncs.as_ptr();
        let cli_sync_cap = cli_report.applied_syncs.capacity();

        for tick in 7..=36u64 {
            srv_scene
                .synchronizers
                .get_mut(&obj_id)
                .unwrap()
                .set_property("pos", IrValue::Vec3([tick as f32, 2.0, 0.0]))
                .unwrap();
            server
                .poll_and_send_scene_synchronizers(&mut srv_scene, tick, 0.016, 0)
                .unwrap();
            server
                .call_and_send_rpc_wire(
                    &mut srv_scene,
                    obj_id,
                    0,
                    "ping_state",
                    vec![IrValue::I64(tick as i64)],
                )
                .unwrap();
            thread::sleep(Duration::from_millis(1));
            server
                .poll_into_scene_multiplayer_into(&mut srv_scene, &mut srv_report)
                .unwrap();
            client
                .poll_into_scene_multiplayer_into(cli_scene, &mut cli_report)
                .unwrap();
            assert_eq!(server.tx_scratch.as_ptr(), srv_tx_ptr);
            assert_eq!(server.tx_scratch.capacity(), srv_tx_cap);
            assert_eq!(server.tx_spans.as_ptr(), srv_spans_ptr);
            assert_eq!(server.tx_spans.capacity(), srv_spans_cap);
            assert_eq!(cli_report.received_rpcs.as_ptr(), cli_rpc_ptr);
            assert_eq!(cli_report.received_rpcs.capacity(), cli_rpc_cap);
            assert_eq!(cli_report.applied_syncs.as_ptr(), cli_sync_ptr);
            assert_eq!(cli_report.applied_syncs.capacity(), cli_sync_cap);
        }

        assert!(
            cli_scene
                .synchronizers
                .get(&obj_id)
                .unwrap()
                .get_property("pos")
                .is_some()
        );
    }

    #[test]
    fn pending_challenges_are_capped_per_ip_and_globally_and_valid_handshakes_succeed() {
        let cfg = UdpTransportConfig::default();
        let mut server = UdpMultiplayerPeer::create_server(loopback_ephemeral(), cfg).unwrap();
        let t0 = Instant::now();
        let mut summary = UdpPollSummary::default();
        let mut pkt = Vec::with_capacity(32);

        // 1. Single-IP flood across many nonces AND ephemeral ports must cap at MAX_PENDING_CHALLENGES_PER_IP
        //    and NEVER starve the global 4096-slot table.
        let attacker_ip = IpAddr::V4(Ipv4Addr::new(198, 51, 100, 10));
        let mut first_attacker_addr = SocketAddr::new(attacker_ip, 40_000);
        for i in 0..(MAX_PENDING_CHALLENGES as u64 + 128) {
            let port = 40_000u16.wrapping_add((i % 512) as u16);
            let addr = SocketAddr::new(attacker_ip, port);
            if i == 0 {
                first_attacker_addr = addr;
            }
            pkt.clear();
            write_connect_syn(&mut pkt, i + 1);
            server
                .handle_datagram(&pkt, addr, t0, &mut summary)
                .unwrap();
        }
        assert_eq!(
            server.pending_challenges.ip_count(attacker_ip),
            MAX_PENDING_CHALLENGES_PER_IP
        );
        assert_eq!(
            server.pending_challenges.len(),
            MAX_PENDING_CHALLENGES_PER_IP
        );

        // 2. A second legitimate IP (real loopback client over OS UDP sockets) completes its
        //    full 4-way handshake IMMEDIATELY despite the ongoing single-IP flood!
        let srv_addr = server.local_addr().unwrap();
        let mut legit_client =
            UdpMultiplayerPeer::create_client(loopback_ephemeral(), srv_addr, cfg).unwrap();
        connect_pair(&mut server, &mut [&mut legit_client], None, None);
        assert_eq!(server.connected_peers().len(), 1);
        let established_pid = server.connected_peers()[0];
        assert_eq!(
            server
                .pending_challenges
                .ip_count(IpAddr::V4(Ipv4Addr::LOCALHOST)),
            0
        );

        // Also verify a synthetic second external IP completes immediately while attacker_ip is saturated.
        let legit_ip = IpAddr::V4(Ipv4Addr::new(203, 0, 113, 42));
        let legit_addr = SocketAddr::new(legit_ip, 51_234);
        let legit_nonce = 777_u64;
        pkt.clear();
        write_connect_syn(&mut pkt, legit_nonce);
        server
            .handle_datagram(&pkt, legit_addr, t0, &mut summary)
            .unwrap();
        assert_eq!(server.pending_challenges.ip_count(legit_ip), 1);
        let legit_cookie = server.challenge_cookie(legit_addr, legit_nonce);
        pkt.clear();
        write_connect_ack(&mut pkt, legit_nonce, legit_cookie);
        server
            .handle_datagram(&pkt, legit_addr, t0, &mut summary)
            .unwrap();
        assert_eq!(server.connected_peers().len(), 2);
        assert_eq!(server.pending_challenges.ip_count(legit_ip), 0);

        // 3. Existing pending challenge from the flooded IP (nonce 1) was NOT evicted and still completes.
        let valid_cookie = server.challenge_cookie(first_attacker_addr, 1);
        pkt.clear();
        write_connect_ack(&mut pkt, 1, valid_cookie);
        server
            .handle_datagram(&pkt, first_attacker_addr, t0, &mut summary)
            .unwrap();
        assert_eq!(server.connected_peers().len(), 3);
        assert_eq!(
            server.pending_challenges.ip_count(attacker_ip),
            MAX_PENDING_CHALLENGES_PER_IP - 1
        );

        // 4. Multi-IP distributed flood fills up to global MAX_PENDING_CHALLENGES and caps cleanly
        //    without evicting established peers.
        for ip_idx in 0..((MAX_PENDING_CHALLENGES / MAX_PENDING_CHALLENGES_PER_IP) + 8) {
            let ip = IpAddr::V4(Ipv4Addr::new(
                10,
                ((ip_idx >> 8) & 0xFF) as u8,
                (ip_idx & 0xFF) as u8,
                1,
            ));
            let addr = SocketAddr::new(ip, 50_000);
            for nonce in 1..=(MAX_PENDING_CHALLENGES_PER_IP as u64 + 4) {
                pkt.clear();
                write_connect_syn(&mut pkt, nonce);
                server
                    .handle_datagram(&pkt, addr, t0, &mut summary)
                    .unwrap();
            }
        }
        assert_eq!(server.pending_challenges.len(), MAX_PENDING_CHALLENGES);
        assert!(server.peers.contains_key(&established_pid));

        // 5. After TTL expiry, inserting a new challenge prunes stale entries (both per-IP and globally)
        //    and succeeds cleanly.
        let t1 = t0 + PENDING_CHALLENGE_TTL + Duration::from_millis(1);
        let fresh_addr = SocketAddr::new(attacker_ip, 49_999);
        let fresh_nonce = 99_999_u64;
        pkt.clear();
        write_connect_syn(&mut pkt, fresh_nonce);
        server
            .handle_datagram(&pkt, fresh_addr, t1, &mut summary)
            .unwrap();
        assert_eq!(server.pending_challenges.len(), 1);
        assert_eq!(server.pending_challenges.ip_count(attacker_ip), 1);
        let fresh_cookie = server.challenge_cookie(fresh_addr, fresh_nonce);
        pkt.clear();
        write_connect_ack(&mut pkt, fresh_nonce, fresh_cookie);
        server
            .handle_datagram(&pkt, fresh_addr, t1, &mut summary)
            .unwrap();
        assert_eq!(server.connected_peers().len(), 4);
        assert!(server.pending_challenges.is_empty());
        assert!(server.peers.contains_key(&established_pid));
    }

    #[test]
    fn transport_bounds_reorder_window_fragments_pings_ack_channels_and_max_clients() {
        let cfg = UdpTransportConfig {
            max_clients: 1,
            max_send_window: 8,
            max_message_bytes: 256,
            channel_count: 2,
            keepalive_interval: Duration::from_millis(10),
            peer_timeout: Duration::from_secs(60),
            ..UdpTransportConfig::default()
        };
        let mut server = UdpMultiplayerPeer::create_server(loopback_ephemeral(), cfg).unwrap();
        let t0 = Instant::now();
        let mut summary = UdpPollSummary::default();
        let mut pkt = Vec::with_capacity(64);

        // Concurrent ConnectSyn race against max_clients == 1: both get challenges, only first ConnectAck connects.
        let addr_a = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(203, 0, 113, 1)), 41_000);
        let addr_b = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(203, 0, 113, 2)), 41_001);
        for (addr, nonce) in [(addr_a, 11u64), (addr_b, 22u64)] {
            pkt.clear();
            write_connect_syn(&mut pkt, nonce);
            server
                .handle_datagram(&pkt, addr, t0, &mut summary)
                .unwrap();
        }
        let cookie_a = server.challenge_cookie(addr_a, 11);
        let cookie_b = server.challenge_cookie(addr_b, 22);
        pkt.clear();
        write_connect_ack(&mut pkt, 11, cookie_a);
        server
            .handle_datagram(&pkt, addr_a, t0, &mut summary)
            .unwrap();
        pkt.clear();
        write_connect_ack(&mut pkt, 22, cookie_b);
        server
            .handle_datagram(&pkt, addr_b, t0, &mut summary)
            .unwrap();
        assert_eq!(server.connected_peers().len(), 1);
        let pid_a = server.connected_peers()[0];

        // Far-future reliable seq (1_000_000) is dropped without polluting reliable_reorder or SACK window.
        pkt.clear();
        write_data_frame(
            &mut pkt,
            pid_a,
            0,
            RpcTransferMode::Reliable,
            0,
            0,
            1_000_000,
            1,
            0,
            1,
            b"dos-future",
        );
        server
            .handle_datagram(&pkt, addr_a, t0, &mut summary)
            .unwrap();
        assert!(
            server.peers[&pid_a].channels[&0]
                .reliable_reorder
                .is_empty()
        );
        assert_eq!(server.peers[&pid_a].channels[&0].reliable_rx.highest, 0);
        assert!(server.peers[&pid_a].stale_dropped >= 1);

        // Normal seq == 1 still delivers cleanly immediately afterward.
        pkt.clear();
        write_data_frame(
            &mut pkt,
            pid_a,
            0,
            RpcTransferMode::Reliable,
            0,
            0,
            1,
            2,
            0,
            1,
            b"ok-1",
        );
        server
            .handle_datagram(&pkt, addr_a, t0, &mut summary)
            .unwrap();
        let delivered = server.drain_inbound_packets();
        assert_eq!(delivered.len(), 1);
        assert_eq!(delivered[0].payload, b"ok-1");

        // Spoofed frag_count == u16::MAX (exceeds max_message_bytes / 64) is rejected with zero reassembly state.
        pkt.clear();
        write_data_frame(
            &mut pkt,
            pid_a,
            0,
            RpcTransferMode::Unreliable,
            0,
            0,
            1,
            99,
            0,
            u16::MAX,
            b"x",
        );
        server
            .handle_datagram(&pkt, addr_a, t0, &mut summary)
            .unwrap();
        assert!(
            server.peers[&pid_a].channels[&0]
                .unreliable_reassembly
                .is_empty()
        );

        // Multi-fragment payload exceeding max_message_bytes (256B) is rejected incrementally before completion.
        let big_chunk = [0xABu8; 200];
        pkt.clear();
        write_data_frame(
            &mut pkt,
            pid_a,
            0,
            RpcTransferMode::Unreliable,
            0,
            0,
            2,
            100,
            0,
            3,
            &big_chunk,
        );
        server
            .handle_datagram(&pkt, addr_a, t0, &mut summary)
            .unwrap();
        assert_eq!(
            server.peers[&pid_a].channels[&0]
                .unreliable_reassembly
                .len(),
            1
        );
        pkt.clear();
        write_data_frame(
            &mut pkt,
            pid_a,
            0,
            RpcTransferMode::Unreliable,
            0,
            0,
            3,
            100,
            1,
            3,
            &big_chunk,
        );
        server
            .handle_datagram(&pkt, addr_a, t0, &mut summary)
            .unwrap();
        assert!(
            server.peers[&pid_a].channels[&0]
                .unreliable_reassembly
                .is_empty()
        );

        // AckOnly for out-of-range channel 200 does not allocate channel 200.
        pkt.clear();
        write_ack_only(&mut pkt, pid_a, 200, 1, 0);
        server
            .handle_datagram(&pkt, addr_a, t0, &mut summary)
            .unwrap();
        assert!(!server.peers[&pid_a].channels.contains_key(&200));

        // Lost keepalive pings stay bounded to MAX_PENDING_PINGS_PER_PEER.
        let mut t = t0;
        for _ in 0..40 {
            t += Duration::from_millis(15);
            server.poll_at(t).unwrap();
        }
        assert!(server.peers[&pid_a].pending_pings.len() <= MAX_PENDING_PINGS_PER_PEER);
    }

    #[test]
    fn unroutable_loopback_mismatch_classifies_only_same_family_nonzero_pairs() {
        let v4_lo = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 40_000);
        let v4_ext = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(198, 51, 100, 10)), 40_001);
        let v4_unspec = SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 40_002);
        let v4_ext_p0 = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(198, 51, 100, 10)), 0);
        let v6_lo = SocketAddr::new(IpAddr::V6(std::net::Ipv6Addr::LOCALHOST), 40_000);
        let v6_ext = SocketAddr::new(
            IpAddr::V6(std::net::Ipv6Addr::new(0x2001, 0x0db8, 0, 0, 0, 0, 0, 1)),
            40_001,
        );

        assert!(is_unroutable_loopback_mismatch(v4_lo, v4_ext));
        assert!(is_unroutable_loopback_mismatch(v4_ext, v4_lo));
        assert!(is_unroutable_loopback_mismatch(v6_lo, v6_ext));
        assert!(!is_unroutable_loopback_mismatch(v4_lo, v4_lo));
        assert!(!is_unroutable_loopback_mismatch(v4_ext, v4_ext));
        assert!(!is_unroutable_loopback_mismatch(v4_lo, v6_ext));
        assert!(!is_unroutable_loopback_mismatch(v4_lo, v6_lo));
        assert!(!is_unroutable_loopback_mismatch(v4_lo, v4_ext_p0));
        assert!(!is_unroutable_loopback_mismatch(v4_lo, v4_unspec));
        assert!(!is_unroutable_loopback_mismatch(v4_unspec, v4_ext));

        let sock = UdpSocket::bind(loopback_ephemeral()).unwrap();
        assert!(!send_socket_datagram(&sock, v4_ext, b"x").unwrap());
    }
}
