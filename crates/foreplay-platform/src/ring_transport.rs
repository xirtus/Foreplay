//! Zero-copy packet ring and zero-syscall SexOS Satin GPU doorbell host abstractions.
//!
//! All OS-specific transport boundaries live here in `foreplay-platform` so runtime crates
//! (`foreplay-net`, `foreplay-render`) remain 100% portable across macOS, Linux, Windows,
//! WebGPU, and SexOS (`HostTarget::SexOsSilkUserspace`) with zero raw syscalls outside this crate.

use crate::HostTarget;
use thiserror::Error;

/// Maximum inline datagram payload for a pre-allocated zero-copy ring slot (fits standard MTU).
pub const PACKET_RING_SLOT_BYTES: usize = 1280;

/// Maximum pre-allocated ring capacity (power of two) guarding against `.next_power_of_two()`
/// overflow and unbounded OOM allocations.
pub const MAX_RING_CAPACITY: usize = 16_384;

#[inline]
fn clamp_ring_capacity(capacity: usize) -> usize {
    capacity
        .clamp(8, MAX_RING_CAPACITY)
        .checked_next_power_of_two()
        .unwrap_or(MAX_RING_CAPACITY)
}

/// Execution mode separating deterministic host-model transports from live hardware drivers.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum TransportExecutionMode {
    /// Deterministic in-process host model: TX flushes drain into an inspectable loopback/sink
    /// queue and doorbell submissions record into the shadow GPFIFO ring.
    #[default]
    DeterministicHostModel,
    /// Live NIC/GPU hardware mode: fails closed with [`TransportError::UnboundHardwareDriver`]
    /// until a real OS/hardware ring driver is bound.
    LiveHardware,
}

/// Typed error returned by fallible ring and doorbell transport operations.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Error)]
pub enum TransportError {
    #[error("live hardware transport operation requested without a bound hardware driver")]
    UnboundHardwareDriver,
}

/// 4-byte magic prefix for framed ring transport wire packets (`FPRG`).
pub const RING_FRAME_MAGIC: [u8; 4] = *b"FPRG";

/// Current wire framing version for [`PacketSlot::encode_framed_into`] / [`PacketSlot::decode_framed`].
pub const RING_FRAME_VERSION: u8 = 1;

/// Fixed 16-byte wire header: magic (4), version (1), reserved (1), peer_id (2),
/// payload_len (2), reserved2 (2), CRC-32 (4).
pub const RING_FRAME_HEADER_BYTES: usize = 16;

/// Maximum encoded wire frame size (`RING_FRAME_HEADER_BYTES + PACKET_RING_SLOT_BYTES`).
pub const MAX_RING_FRAME_BYTES: usize = RING_FRAME_HEADER_BYTES + PACKET_RING_SLOT_BYTES;

const FRAME_CRC_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut bit = 0;
        while bit < 8 {
            c = if c & 1 == 0 {
                c >> 1
            } else {
                (c >> 1) ^ 0xedb8_8320
            };
            bit += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
};

fn ring_frame_crc32(header_prefix: &[u8], payload: &[u8]) -> u32 {
    let mut state = !0u32;
    for &b in header_prefix.iter().chain(payload) {
        state = FRAME_CRC_TABLE[((state as u8) ^ b) as usize] ^ (state >> 8);
    }
    !state
}

/// Errors returned when encoding, decoding, or ingesting framed ring packets.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Error)]
pub enum RingFrameError {
    #[error("ring frame truncated header: got {actual} bytes, need {required}")]
    TruncatedHeader { actual: usize, required: usize },
    #[error("ring frame invalid magic: {0:?}")]
    InvalidMagic([u8; 4]),
    #[error("ring frame unsupported version: {0}")]
    UnsupportedVersion(u8),
    #[error("ring frame payload length {len} exceeds slot max {max}")]
    PayloadTooLarge { len: usize, max: usize },
    #[error("ring frame truncated payload: declared {declared} bytes, got {actual}")]
    TruncatedPayload { declared: usize, actual: usize },
    #[error("ring frame has trailing bytes: declared {declared} bytes, got {actual}")]
    TrailingBytes { declared: usize, actual: usize },
    #[error("ring frame CRC-32 mismatch: expected {expected:#010x}, got {actual:#010x}")]
    ChecksumMismatch { expected: u32, actual: u32 },
    #[error("output buffer too small: need {required} bytes, got {actual}")]
    OutputBufferTooSmall { required: usize, actual: usize },
    #[error("ring buffer full (backpressure)")]
    RingFull,
}

/// Fixed-capacity pre-allocated datagram slot (zero heap allocations on hot TX/RX paths).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PacketSlot {
    /// Destination or source peer slot id.
    pub peer_id: u16,
    /// Valid byte count inside `payload` (`<= PACKET_RING_SLOT_BYTES`).
    pub len: u16,
    /// Inline payload buffer.
    pub payload: [u8; PACKET_RING_SLOT_BYTES],
}

impl Default for PacketSlot {
    fn default() -> Self {
        Self {
            peer_id: 0,
            len: 0,
            payload: [0u8; PACKET_RING_SLOT_BYTES],
        }
    }
}

impl PacketSlot {
    /// Returns the active slice of bytes in this slot.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        let end = usize::from(self.len).min(PACKET_RING_SLOT_BYTES);
        &self.payload[..end]
    }

    /// Writes `bytes` into the pre-allocated slot without allocating. Returns `false` if too large.
    #[inline]
    pub fn write_from_slice(&mut self, peer_id: u16, bytes: &[u8]) -> bool {
        if bytes.len() > PACKET_RING_SLOT_BYTES {
            return false;
        }
        self.peer_id = peer_id;
        self.len = bytes.len() as u16;
        self.payload[..bytes.len()].copy_from_slice(bytes);
        true
    }

    /// Copies only the active header and payload prefix from `src` into `self` with zero allocation.
    #[inline]
    pub fn copy_active_from(&mut self, src: &Self) {
        let len = usize::from(src.len).min(PACKET_RING_SLOT_BYTES);
        self.peer_id = src.peer_id;
        self.len = len as u16;
        self.payload[..len].copy_from_slice(&src.payload[..len]);
    }

    /// Encode this slot into a caller-provided wire buffer with a 16-byte integrity header
    /// (`RING_FRAME_MAGIC` + version + peer_id + length + CRC-32) with zero heap allocation.
    pub fn encode_framed_into(&self, out: &mut [u8]) -> Result<usize, RingFrameError> {
        let payload = self.as_slice();
        let total = RING_FRAME_HEADER_BYTES + payload.len();
        if out.len() < total {
            return Err(RingFrameError::OutputBufferTooSmall {
                required: total,
                actual: out.len(),
            });
        }
        out[0..4].copy_from_slice(&RING_FRAME_MAGIC);
        out[4] = RING_FRAME_VERSION;
        out[5] = 0;
        out[6..8].copy_from_slice(&self.peer_id.to_le_bytes());
        out[8..10].copy_from_slice(&(payload.len() as u16).to_le_bytes());
        out[10..12].copy_from_slice(&0u16.to_le_bytes());
        let crc = ring_frame_crc32(&out[0..12], payload);
        out[12..16].copy_from_slice(&crc.to_le_bytes());
        out[RING_FRAME_HEADER_BYTES..total].copy_from_slice(payload);
        Ok(total)
    }

    /// Decode and validate a wire-framed packet into a [`PacketSlot`] with zero heap allocation
    /// and zero panics on truncated, oversized, or corrupted headers/payloads.
    pub fn decode_framed(frame: &[u8]) -> Result<Self, RingFrameError> {
        if frame.len() < RING_FRAME_HEADER_BYTES {
            return Err(RingFrameError::TruncatedHeader {
                actual: frame.len(),
                required: RING_FRAME_HEADER_BYTES,
            });
        }
        let magic: [u8; 4] = [frame[0], frame[1], frame[2], frame[3]];
        if magic != RING_FRAME_MAGIC {
            return Err(RingFrameError::InvalidMagic(magic));
        }
        let version = frame[4];
        if version != RING_FRAME_VERSION {
            return Err(RingFrameError::UnsupportedVersion(version));
        }
        let peer_id = u16::from_le_bytes([frame[6], frame[7]]);
        let declared = usize::from(u16::from_le_bytes([frame[8], frame[9]]));
        if declared > PACKET_RING_SLOT_BYTES {
            return Err(RingFrameError::PayloadTooLarge {
                len: declared,
                max: PACKET_RING_SLOT_BYTES,
            });
        }
        let actual_payload = frame.len() - RING_FRAME_HEADER_BYTES;
        if actual_payload < declared {
            return Err(RingFrameError::TruncatedPayload {
                declared,
                actual: actual_payload,
            });
        }
        if actual_payload > declared {
            return Err(RingFrameError::TrailingBytes {
                declared,
                actual: actual_payload,
            });
        }
        let expected_crc = u32::from_le_bytes([frame[12], frame[13], frame[14], frame[15]]);
        let payload = &frame[RING_FRAME_HEADER_BYTES..];
        let actual_crc = ring_frame_crc32(&frame[0..12], payload);
        if expected_crc != actual_crc {
            return Err(RingFrameError::ChecksumMismatch {
                expected: expected_crc,
                actual: actual_crc,
            });
        }
        let mut slot = Self::default();
        slot.write_from_slice(peer_id, payload);
        Ok(slot)
    }
}

/// Telemetry reported by a [`ZeroCopyPacketRing`].
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct PacketRingStats {
    pub tx_packets: u64,
    pub tx_bytes: u64,
    pub rx_packets: u64,
    pub rx_bytes: u64,
    pub dropped_full: u64,
    /// Packets rejected because payload exceeded [`PACKET_RING_SLOT_BYTES`].
    pub dropped_oversized: u64,
    /// Framed packets rejected due to truncated/malformed header or CRC-32 mismatch.
    pub dropped_corrupt_header: u64,
    /// Explicit backpressure rejections when TX or RX ring was at capacity.
    pub backpressure_events: u64,
    /// Kernel syscalls invoked during flush/poll (`0` on SexOS user-mode NIC rings).
    pub syscalls_invoked: u64,
}

/// Host abstraction for zero-allocation, ring-buffered packet I/O.
///
/// On `HostTarget::SexOsSilkUserspace`, this maps to user-mode NIC TX/RX descriptor rings
/// with zero kernel syscalls per flush. On desktop hosts, it wraps a pre-allocated ring
/// suitable for `io_uring`/batched UDP or deterministic loopback simulation.
pub trait ZeroCopyPacketRing {
    /// Target host backing this ring.
    fn host_target(&self) -> HostTarget;

    /// Enqueue a packet into the TX ring without heap allocation.
    /// Returns `false` if the ring is full or payload exceeds `PACKET_RING_SLOT_BYTES`.
    fn enqueue_tx(&mut self, peer_id: u16, payload: &[u8]) -> bool;

    /// Flush all queued TX packets to the NIC / loopback peer. Returns number of packets flushed.
    fn flush_tx(&mut self) -> usize;

    /// Pop the next received packet into `out` without heap allocation.
    fn pop_rx(&mut self, out: &mut PacketSlot) -> bool;

    /// Current ring telemetry.
    fn stats(&self) -> PacketRingStats;
}

/// Pre-allocated power-of-two ring buffer implementing [`ZeroCopyPacketRing`] with zero
/// per-tick heap allocations.
#[derive(Clone, Debug)]
pub struct PreallocatedPacketRing {
    host: HostTarget,
    mode: TransportExecutionMode,
    tx_ring: Vec<PacketSlot>,
    tx_head: usize,
    tx_tail: usize,
    tx_sink_ring: Vec<PacketSlot>,
    tx_sink_head: usize,
    tx_sink_tail: usize,
    rx_ring: Vec<PacketSlot>,
    rx_head: usize,
    rx_tail: usize,
    mask: usize,
    stats: PacketRingStats,
}

impl PreallocatedPacketRing {
    /// Create a pre-allocated deterministic host-model ring with `capacity` rounded up to a power
    /// of two (clamped to `8..=MAX_RING_CAPACITY`).
    #[must_use]
    pub fn new(host: HostTarget, capacity: usize) -> Self {
        Self::new_with_mode(host, capacity, TransportExecutionMode::DeterministicHostModel)
    }

    /// Create a pre-allocated ring with an explicit [`TransportExecutionMode`].
    #[must_use]
    pub fn new_with_mode(
        host: HostTarget,
        capacity: usize,
        mode: TransportExecutionMode,
    ) -> Self {
        let cap = clamp_ring_capacity(capacity);
        Self {
            host,
            mode,
            tx_ring: vec![PacketSlot::default(); cap],
            tx_head: 0,
            tx_tail: 0,
            tx_sink_ring: vec![PacketSlot::default(); cap],
            tx_sink_head: 0,
            tx_sink_tail: 0,
            rx_ring: vec![PacketSlot::default(); cap],
            rx_head: 0,
            rx_tail: 0,
            mask: cap - 1,
            stats: PacketRingStats::default(),
        }
    }

    /// Active execution mode for this ring.
    #[inline]
    #[must_use]
    pub const fn execution_mode(&self) -> TransportExecutionMode {
        self.mode
    }

    /// Ring capacity (number of slots).
    #[inline]
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.tx_ring.len()
    }

    /// Number of pending TX packets awaiting flush.
    #[inline]
    #[must_use]
    pub fn pending_tx(&self) -> usize {
        self.tx_tail.wrapping_sub(self.tx_head)
    }

    /// Number of flushed TX packets currently queued in the inspectable host-model sink.
    #[inline]
    #[must_use]
    pub fn pending_tx_sink(&self) -> usize {
        self.tx_sink_tail.wrapping_sub(self.tx_sink_head)
    }

    /// Pop the next packet drained by [`Self::flush_tx`] / [`Self::flush_tx_checked`] from the
    /// inspectable host-model TX sink without heap allocation.
    #[inline]
    pub fn pop_flushed_tx(&mut self, out: &mut PacketSlot) -> bool {
        if self.pending_tx_sink() == 0 {
            return false;
        }
        let idx = self.tx_sink_head & self.mask;
        out.copy_active_from(&self.tx_sink_ring[idx]);
        self.tx_sink_head = self.tx_sink_head.wrapping_add(1);
        true
    }

    /// Consume all flushed packets waiting in the inspectable host-model TX sink in O(1) without
    /// allocating or copying payloads. Returns the number of packets drained.
    #[inline]
    pub fn drain_flushed_tx(&mut self) -> usize {
        let count = self.pending_tx_sink();
        self.tx_sink_head = self.tx_sink_tail;
        count
    }

    /// Fallible TX flush that fails closed with [`TransportError::UnboundHardwareDriver`] in
    /// [`TransportExecutionMode::LiveHardware`] mode instead of silently discarding packets.
    ///
    /// In [`TransportExecutionMode::DeterministicHostModel`] mode, drains queued TX packets into
    /// the inspectable loopback/sink ring until either the TX ring is empty or the sink is full.
    /// When the sink is full, draining stops (backpressure), remaining packets stay pending in
    /// the TX ring, `backpressure_events` is incremented, and no undelivered sink packet is
    /// overwritten. Returns the exact number of packets moved into the sink.
    pub fn flush_tx_checked(&mut self) -> Result<usize, TransportError> {
        if self.mode == TransportExecutionMode::LiveHardware {
            return Err(TransportError::UnboundHardwareDriver);
        }
        if self.pending_tx() == 0 {
            return Ok(0);
        }
        let cap = self.tx_sink_ring.len();
        let mut flushed = 0usize;
        while self.tx_head != self.tx_tail {
            if self.pending_tx_sink() >= cap {
                self.stats.backpressure_events += 1;
                break;
            }
            let src_idx = self.tx_head & self.mask;
            let dst_idx = self.tx_sink_tail & self.mask;
            self.tx_sink_ring[dst_idx].copy_active_from(&self.tx_ring[src_idx]);
            self.tx_sink_tail = self.tx_sink_tail.wrapping_add(1);
            self.tx_head = self.tx_head.wrapping_add(1);
            flushed += 1;
        }
        if flushed > 0 && !self.host.is_sexos() {
            self.stats.syscalls_invoked += 1;
        }
        Ok(flushed)
    }

    /// Flush queued TX packets and loop them back into the RX ring in deterministic host-model
    /// mode (failing closed in live hardware mode). Returns the number of packets delivered to RX.
    /// Leaves undelivered sink packets untouched when the RX ring is full.
    pub fn loopback_tx_to_rx(&mut self) -> Result<usize, TransportError> {
        let _ = self.flush_tx_checked()?;
        let mut delivered = 0usize;
        let mut slot = PacketSlot::default();
        while self.pending_rx() < self.rx_ring.len() && self.pop_flushed_tx(&mut slot) {
            if self.push_rx_loopback(slot.peer_id, slot.as_slice()) {
                delivered += 1;
            }
        }
        Ok(delivered)
    }

    /// Whether the host-model TX sink ring is currently full (backpressured).
    #[inline]
    #[must_use]
    pub fn is_tx_sink_backpressured(&self) -> bool {
        self.pending_tx_sink() >= self.tx_sink_ring.len()
    }

    /// Number of pending RX packets awaiting consumption.
    #[inline]
    #[must_use]
    pub fn pending_rx(&self) -> usize {
        self.rx_tail.wrapping_sub(self.rx_head)
    }

    /// Whether the TX ring is currently full (backpressured).
    #[inline]
    #[must_use]
    pub fn is_tx_backpressured(&self) -> bool {
        self.pending_tx() >= self.tx_ring.len()
    }

    /// Whether the RX ring is currently full (backpressured).
    #[inline]
    #[must_use]
    pub fn is_rx_backpressured(&self) -> bool {
        self.pending_rx() >= self.rx_ring.len()
    }

    /// Inject a packet directly into the RX ring (for loopback / deterministic simulation).
    pub fn push_rx_loopback(&mut self, peer_id: u16, payload: &[u8]) -> bool {
        if payload.len() > PACKET_RING_SLOT_BYTES {
            self.stats.dropped_oversized += 1;
            return false;
        }
        if self.pending_rx() >= self.rx_ring.len() {
            self.stats.dropped_full += 1;
            self.stats.backpressure_events += 1;
            return false;
        }
        let idx = self.rx_tail & self.mask;
        if !self.rx_ring[idx].write_from_slice(peer_id, payload) {
            self.stats.dropped_oversized += 1;
            return false;
        }
        self.rx_tail = self.rx_tail.wrapping_add(1);
        self.stats.rx_packets += 1;
        self.stats.rx_bytes += payload.len() as u64;
        true
    }

    /// Validate and ingest a wire-framed packet into the RX ring with zero heap allocation.
    ///
    /// Rejects truncated/corrupt headers, bad magic/version, CRC-32 mismatches, oversized
    /// payloads, and full-ring backpressure with explicit telemetry accounting.
    pub fn push_rx_framed(&mut self, frame: &[u8]) -> Result<(), RingFrameError> {
        let slot = match PacketSlot::decode_framed(frame) {
            Ok(slot) => slot,
            Err(err) => {
                match err {
                    RingFrameError::PayloadTooLarge { .. } => self.stats.dropped_oversized += 1,
                    _ => self.stats.dropped_corrupt_header += 1,
                }
                return Err(err);
            }
        };
        if self.pending_rx() >= self.rx_ring.len() {
            self.stats.dropped_full += 1;
            self.stats.backpressure_events += 1;
            return Err(RingFrameError::RingFull);
        }
        let idx = self.rx_tail & self.mask;
        self.rx_ring[idx] = slot;
        self.rx_tail = self.rx_tail.wrapping_add(1);
        self.stats.rx_packets += 1;
        self.stats.rx_bytes += u64::from(slot.len);
        Ok(())
    }
}

impl ZeroCopyPacketRing for PreallocatedPacketRing {
    #[inline]
    fn host_target(&self) -> HostTarget {
        self.host
    }

    #[inline]
    fn enqueue_tx(&mut self, peer_id: u16, payload: &[u8]) -> bool {
        if payload.len() > PACKET_RING_SLOT_BYTES {
            self.stats.dropped_oversized += 1;
            return false;
        }
        if self.pending_tx() >= self.tx_ring.len() {
            self.stats.dropped_full += 1;
            self.stats.backpressure_events += 1;
            return false;
        }
        let idx = self.tx_tail & self.mask;
        if !self.tx_ring[idx].write_from_slice(peer_id, payload) {
            self.stats.dropped_oversized += 1;
            return false;
        }
        self.tx_tail = self.tx_tail.wrapping_add(1);
        self.stats.tx_packets += 1;
        self.stats.tx_bytes += payload.len() as u64;
        true
    }

    fn flush_tx(&mut self) -> usize {
        self.flush_tx_checked().unwrap_or(0)
    }

    #[inline]
    fn pop_rx(&mut self, out: &mut PacketSlot) -> bool {
        if self.pending_rx() == 0 {
            return false;
        }
        let idx = self.rx_head & self.mask;
        *out = self.rx_ring[idx];
        self.rx_head = self.rx_head.wrapping_add(1);
        true
    }

    #[inline]
    fn stats(&self) -> PacketRingStats {
        self.stats
    }
}

/// Receipt returned by a [`SatinDoorbellTransport`] submission.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct DoorbellSubmitReceipt {
    /// Updated `USERD.GPPut` ring index.
    pub gp_put: u32,
    /// `VOLTA_USERMODE_A` work-submit token rung on the MMIO doorbell.
    pub doorbell_token: u32,
    /// 64-bit GPFIFO entry written to the ring.
    pub gpfifo_entry: u64,
    /// Kernel syscalls invoked for this submit (`0` on SexOS Satin user-mode submit).
    pub syscalls_invoked: u64,
    /// Host target that executed the submission.
    pub host: HostTarget,
}

/// Platform transport for zero-syscall SexOS Satin GPFIFO + `VOLTA_USERMODE_A` doorbell
/// submission, with a deterministic host-parity mirror for non-SexOS CI and desktop builds.
pub trait SatinDoorbellTransport {
    /// Host target backing this doorbell transport.
    fn host_target(&self) -> HostTarget;

    /// Write a GPFIFO entry at `slot_index`, advance `USERD.GPPut` to `next_gp_put`, and ring
    /// `VOLTA_USERMODE_A` with `work_submit_token`.
    fn ring_doorbell(
        &mut self,
        slot_index: u32,
        next_gp_put: u32,
        gpfifo_entry: u64,
        work_submit_token: u32,
    ) -> DoorbellSubmitReceipt;

    /// Total submissions executed across the lifetime of this transport.
    fn total_submits(&self) -> u64;

    /// Total kernel syscalls invoked across the lifetime of this transport.
    fn total_syscalls(&self) -> u64;
}

/// Deterministic user-mode Satin doorbell transport.
///
/// When created with `HostTarget::SexOsSilkUserspace`, every submission completes with
/// `syscalls_invoked == 0` (modeling direct `USERD.GPPut` + `VOLTA_USERMODE_A` MMIO store).
/// On non-SexOS targets, records the exact same GPFIFO entries for deterministic CI parity
/// while tracking the equivalent kernel-submit boundary.
#[derive(Clone, Debug)]
pub struct HostSatinDoorbell {
    host: HostTarget,
    mode: TransportExecutionMode,
    gpfifo_shadow: Vec<u64>,
    last_gp_put: u32,
    last_doorbell_token: u32,
    total_submits: u64,
    total_syscalls: u64,
}

impl HostSatinDoorbell {
    /// Create a deterministic host-model Satin doorbell transport with `ring_entries` power-of-two
    /// GPFIFO slots (clamped to `8..=MAX_RING_CAPACITY`).
    #[must_use]
    pub fn new(host: HostTarget, ring_entries: usize) -> Self {
        Self::new_with_mode(
            host,
            ring_entries,
            TransportExecutionMode::DeterministicHostModel,
        )
    }

    /// Create a Satin doorbell transport with an explicit [`TransportExecutionMode`].
    #[must_use]
    pub fn new_with_mode(
        host: HostTarget,
        ring_entries: usize,
        mode: TransportExecutionMode,
    ) -> Self {
        let cap = clamp_ring_capacity(ring_entries);
        Self {
            host,
            mode,
            gpfifo_shadow: vec![0u64; cap],
            last_gp_put: 0,
            last_doorbell_token: 0,
            total_submits: 0,
            total_syscalls: 0,
        }
    }

    /// Active execution mode for this doorbell transport.
    #[inline]
    #[must_use]
    pub const fn execution_mode(&self) -> TransportExecutionMode {
        self.mode
    }

    /// Number of GPFIFO shadow slots allocated for this doorbell transport.
    #[inline]
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.gpfifo_shadow.len()
    }

    /// Fallible doorbell submission that fails closed with
    /// [`TransportError::UnboundHardwareDriver`] in [`TransportExecutionMode::LiveHardware`] mode.
    pub fn try_ring_doorbell(
        &mut self,
        slot_index: u32,
        next_gp_put: u32,
        gpfifo_entry: u64,
        work_submit_token: u32,
    ) -> Result<DoorbellSubmitReceipt, TransportError> {
        if self.mode == TransportExecutionMode::LiveHardware {
            return Err(TransportError::UnboundHardwareDriver);
        }
        let idx = (slot_index as usize) & (self.gpfifo_shadow.len() - 1);
        self.gpfifo_shadow[idx] = gpfifo_entry;
        self.last_gp_put = next_gp_put;
        self.last_doorbell_token = work_submit_token;
        self.total_submits += 1;
        let syscalls = if self.host.is_sexos() { 0 } else { 1 };
        self.total_syscalls += syscalls;
        Ok(DoorbellSubmitReceipt {
            gp_put: next_gp_put,
            doorbell_token: work_submit_token,
            gpfifo_entry,
            syscalls_invoked: syscalls,
            host: self.host,
        })
    }

    /// Inspect the shadow GPFIFO entry written at `slot_index`.
    #[must_use]
    pub fn shadow_entry(&self, slot_index: usize) -> Option<u64> {
        self.gpfifo_shadow.get(slot_index).copied()
    }

    /// Most recent `USERD.GPPut` index written.
    #[inline]
    #[must_use]
    pub const fn last_gp_put(&self) -> u32 {
        self.last_gp_put
    }

    /// Most recent `VOLTA_USERMODE_A` doorbell token rung.
    #[inline]
    #[must_use]
    pub const fn last_doorbell_token(&self) -> u32 {
        self.last_doorbell_token
    }
}

impl SatinDoorbellTransport for HostSatinDoorbell {
    #[inline]
    fn host_target(&self) -> HostTarget {
        self.host
    }

    fn ring_doorbell(
        &mut self,
        slot_index: u32,
        next_gp_put: u32,
        gpfifo_entry: u64,
        work_submit_token: u32,
    ) -> DoorbellSubmitReceipt {
        match self.try_ring_doorbell(slot_index, next_gp_put, gpfifo_entry, work_submit_token) {
            Ok(receipt) => receipt,
            Err(_) => DoorbellSubmitReceipt {
                gp_put: self.last_gp_put,
                doorbell_token: self.last_doorbell_token,
                gpfifo_entry: 0,
                syscalls_invoked: 0,
                host: self.host,
            },
        }
    }

    #[inline]
    fn total_submits(&self) -> u64 {
        self.total_submits
    }

    #[inline]
    fn total_syscalls(&self) -> u64 {
        self.total_syscalls
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sexos_packet_ring_flushes_with_zero_syscalls() {
        let mut ring = PreallocatedPacketRing::new(HostTarget::SexOsSilkUserspace, 32);
        assert!(ring.enqueue_tx(7, b"foreplay-v2"));
        assert!(ring.enqueue_tx(8, b"1000hz"));
        assert_eq!(ring.pending_tx(), 2);
        let flushed = ring.flush_tx();
        assert_eq!(flushed, 2);
        assert_eq!(ring.stats().syscalls_invoked, 0);
        assert_eq!(ring.stats().tx_packets, 2);
    }

    #[test]
    fn sexos_satin_doorbell_rings_with_zero_syscalls() {
        let mut doorbell = HostSatinDoorbell::new(HostTarget::SexOsSilkUserspace, 64);
        let receipt = doorbell.ring_doorbell(0, 1, 0xCAFE_BABE_0000_0040, 0x1337);
        assert_eq!(receipt.syscalls_invoked, 0);
        assert_eq!(doorbell.total_syscalls(), 0);
        assert_eq!(doorbell.shadow_entry(0), Some(0xCAFE_BABE_0000_0040));
        assert_eq!(doorbell.last_gp_put(), 1);
        assert_eq!(doorbell.last_doorbell_token(), 0x1337);
    }

    #[test]
    fn ring_transport_rejects_corrupt_truncated_and_oversized_frames_zero_panics() {
        let mut ring = PreallocatedPacketRing::new(HostTarget::SexOsSilkUserspace, 8);
        let mut src = PacketSlot::default();
        assert!(src.write_from_slice(42, b"deterministic-frame"));

        let mut wire = [0u8; MAX_RING_FRAME_BYTES];
        let encoded_len = src.encode_framed_into(&mut wire).expect("encode fits");
        let valid_frame = &wire[..encoded_len];

        // 1. Truncated headers (0..15 bytes) must never panic
        for cut in 0..RING_FRAME_HEADER_BYTES {
            assert_eq!(
                ring.push_rx_framed(&valid_frame[..cut]),
                Err(RingFrameError::TruncatedHeader {
                    actual: cut,
                    required: RING_FRAME_HEADER_BYTES,
                })
            );
        }

        // 2. Bad magic
        let mut bad_magic = valid_frame.to_vec();
        bad_magic[0] ^= 0xFF;
        assert!(matches!(
            ring.push_rx_framed(&bad_magic),
            Err(RingFrameError::InvalidMagic(_))
        ));

        // 3. Unsupported version
        let mut bad_ver = valid_frame.to_vec();
        bad_ver[4] = 99;
        assert_eq!(
            ring.push_rx_framed(&bad_ver),
            Err(RingFrameError::UnsupportedVersion(99))
        );

        // 4. Declared payload > PACKET_RING_SLOT_BYTES
        let mut oversized_hdr = valid_frame.to_vec();
        oversized_hdr[8..10].copy_from_slice(&((PACKET_RING_SLOT_BYTES as u16) + 1).to_le_bytes());
        assert_eq!(
            ring.push_rx_framed(&oversized_hdr),
            Err(RingFrameError::PayloadTooLarge {
                len: PACKET_RING_SLOT_BYTES + 1,
                max: PACKET_RING_SLOT_BYTES,
            })
        );

        // 5. Truncated payload & trailing garbage
        assert_eq!(
            ring.push_rx_framed(&valid_frame[..encoded_len - 1]),
            Err(RingFrameError::TruncatedPayload {
                declared: src.as_slice().len(),
                actual: src.as_slice().len() - 1,
            })
        );
        let mut trailing = valid_frame.to_vec();
        trailing.push(0xAA);
        assert_eq!(
            ring.push_rx_framed(&trailing),
            Err(RingFrameError::TrailingBytes {
                declared: src.as_slice().len(),
                actual: src.as_slice().len() + 1,
            })
        );

        // 6. Bit-flip in payload rejected by CRC-32
        let mut flipped = valid_frame.to_vec();
        flipped[RING_FRAME_HEADER_BYTES] ^= 0x01;
        assert!(matches!(
            ring.push_rx_framed(&flipped),
            Err(RingFrameError::ChecksumMismatch { .. })
        ));

        // 7. Oversized raw TX/RX rejected with explicit stat
        let too_big = [0x5Au8; PACKET_RING_SLOT_BYTES + 1];
        assert!(!ring.enqueue_tx(1, &too_big));
        assert!(!ring.push_rx_loopback(1, &too_big));

        let stats = ring.stats();
        assert_eq!(stats.dropped_corrupt_header, 21);
        assert_eq!(stats.dropped_oversized, 3);
        assert_eq!(stats.rx_packets, 0);

        // 8. Valid frame round-trips intact
        ring.push_rx_framed(valid_frame).expect("valid frame accepted");
        let mut out = PacketSlot::default();
        assert!(ring.pop_rx(&mut out));
        assert_eq!(out.peer_id, 42);
        assert_eq!(out.as_slice(), b"deterministic-frame");
    }

    #[test]
    fn ring_transport_backpressure_and_deterministic_replay() {
        let run_scenario = || {
            let mut ring = PreallocatedPacketRing::new(HostTarget::SexOsSilkUserspace, 8);
            let mut wire = [0u8; MAX_RING_FRAME_BYTES];
            let mut rx_trace = Vec::new();

            // Fill TX ring to capacity (8), then trigger 3 backpressure rejections
            for i in 0..11u16 {
                let payload = [i as u8; 16];
                let ok = ring.enqueue_tx(i, &payload);
                assert_eq!(ok, i < 8);
            }
            assert!(ring.is_tx_backpressured());
            assert_eq!(ring.flush_tx(), 8);
            assert!(!ring.is_tx_backpressured());

            // Fill RX ring via framed packets (8 accepted, 2 rejected with RingFull)
            for i in 0..10u16 {
                let mut slot = PacketSlot::default();
                assert!(slot.write_from_slice(i + 100, &[i as u8, 0xCC, (i * 3) as u8]));
                let len = slot.encode_framed_into(&mut wire).unwrap();
                let res = ring.push_rx_framed(&wire[..len]);
                if i < 8 {
                    assert!(res.is_ok());
                } else {
                    assert_eq!(res, Err(RingFrameError::RingFull));
                }
            }
            assert!(ring.is_rx_backpressured());

            let mut out = PacketSlot::default();
            while ring.pop_rx(&mut out) {
                rx_trace.push((out.peer_id, out.as_slice().to_vec()));
            }
            (rx_trace, ring.stats())
        };

        let (trace_a, stats_a) = run_scenario();
        let (trace_b, stats_b) = run_scenario();
        assert_eq!(trace_a, trace_b, "deterministic replay must be bit-identical");
        assert_eq!(stats_a, stats_b);
        assert_eq!(stats_a.dropped_full, 5);
        assert_eq!(stats_a.backpressure_events, 5);
        assert_eq!(stats_a.tx_packets, 8);
        assert_eq!(stats_a.rx_packets, 8);
        assert_eq!(stats_a.syscalls_invoked, 0);
    }

    #[test]
    fn ring_transport_adversarial_capacities_guard_overflow_and_oom() {
        let caps: [usize; 6] = [0, 1, 7, 65_536, 1 << 31, usize::MAX];
        for &cap in &caps {
            let ring = PreallocatedPacketRing::new(HostTarget::SexOsSilkUserspace, cap);
            assert!(ring.capacity().is_power_of_two());
            assert!((8..=MAX_RING_CAPACITY).contains(&ring.capacity()));

            let doorbell = HostSatinDoorbell::new(HostTarget::SexOsSilkUserspace, cap);
            assert!(doorbell.capacity().is_power_of_two());
            assert!((8..=MAX_RING_CAPACITY).contains(&doorbell.capacity()));
        }
    }

    #[test]
    fn ring_transport_host_model_delivers_100_percent_tx_bytes_and_live_mode_fails_closed() {
        // 1. DeterministicHostModel: flush_tx delivers 100% of bytes into inspectable sink
        let mut ring = PreallocatedPacketRing::new(HostTarget::SexOsSilkUserspace, 16);
        assert_eq!(
            ring.execution_mode(),
            TransportExecutionMode::DeterministicHostModel
        );
        let max_payload = vec![0x5Au8; PACKET_RING_SLOT_BYTES];
        let payloads: [(u16, &[u8]); 4] = [
            (1, b""),
            (7, b"foreplay-ring-delivery"),
            (42, &[0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x02]),
            (99, &max_payload),
        ];
        for &(peer, bytes) in &payloads {
            assert!(ring.enqueue_tx(peer, bytes));
        }
        assert_eq!(ring.pending_tx(), 4);
        assert_eq!(ring.flush_tx_checked(), Ok(4));
        assert_eq!(ring.pending_tx(), 0);
        assert_eq!(ring.pending_tx_sink(), 4);

        let mut out = PacketSlot::default();
        for &(expected_peer, expected_bytes) in &payloads {
            assert!(ring.pop_flushed_tx(&mut out));
            assert_eq!(out.peer_id, expected_peer);
            assert_eq!(out.as_slice(), expected_bytes);
        }
        assert!(!ring.pop_flushed_tx(&mut out));

        // Loopback helper delivers TX straight through to RX intact
        assert!(ring.enqueue_tx(11, b"loopback-roundtrip"));
        assert_eq!(ring.loopback_tx_to_rx(), Ok(1));
        assert!(ring.pop_rx(&mut out));
        assert_eq!(out.peer_id, 11);
        assert_eq!(out.as_slice(), b"loopback-roundtrip");

        // 2. LiveHardware mode: fails closed without discarding queued TX packets
        let mut live_ring = PreallocatedPacketRing::new_with_mode(
            HostTarget::SexOsSilkUserspace,
            16,
            TransportExecutionMode::LiveHardware,
        );
        assert_eq!(
            live_ring.execution_mode(),
            TransportExecutionMode::LiveHardware
        );
        assert!(live_ring.enqueue_tx(5, b"must-not-vanish"));
        assert_eq!(
            live_ring.flush_tx_checked(),
            Err(TransportError::UnboundHardwareDriver)
        );
        assert_eq!(live_ring.flush_tx(), 0);
        assert_eq!(
            live_ring.pending_tx(),
            1,
            "live mode must not silently discard queued TX packets"
        );
        assert_eq!(live_ring.pending_tx_sink(), 0);
        assert_eq!(
            live_ring.loopback_tx_to_rx(),
            Err(TransportError::UnboundHardwareDriver)
        );

        // 3. HostSatinDoorbell LiveHardware mode fails closed without mutating shadow state
        let mut live_doorbell = HostSatinDoorbell::new_with_mode(
            HostTarget::SexOsSilkUserspace,
            32,
            TransportExecutionMode::LiveHardware,
        );
        assert_eq!(
            live_doorbell.execution_mode(),
            TransportExecutionMode::LiveHardware
        );
        assert_eq!(
            live_doorbell.try_ring_doorbell(0, 1, 0xABCD_1234, 0x42),
            Err(TransportError::UnboundHardwareDriver)
        );
        assert_eq!(live_doorbell.total_submits(), 0);
        assert_eq!(live_doorbell.shadow_entry(0), Some(0));
    }

    #[test]
    fn ring_transport_applies_backpressure_instead_of_overwriting_undelivered_tx() {
        let mut ring = PreallocatedPacketRing::new(HostTarget::SexOsSilkUserspace, 8);
        assert_eq!(ring.capacity(), 8);

        for peer in 0u16..8 {
            let payload = [peer as u8; 4];
            assert!(ring.enqueue_tx(peer, &payload));
        }
        assert_eq!(ring.flush_tx_checked(), Ok(8));
        assert_eq!(ring.pending_tx(), 0);
        assert_eq!(ring.pending_tx_sink(), 8);
        assert!(ring.is_tx_sink_backpressured());

        // Flush peer 8 before draining the sink: must apply backpressure with zero overwrite.
        assert!(ring.enqueue_tx(8, &[8u8; 4]));
        assert_eq!(ring.flush_tx_checked(), Ok(0));
        assert_eq!(
            ring.pending_tx(),
            1,
            "peer 8 must stay pending when the sink is full"
        );
        assert_eq!(ring.pending_tx_sink(), 8);
        assert_eq!(ring.stats().backpressure_events, 1);

        // Drain the sink: peers 0..8 must arrive intact in FIFO order.
        let mut out = PacketSlot::default();
        for expected_peer in 0u16..8 {
            assert!(ring.pop_flushed_tx(&mut out));
            assert_eq!(out.peer_id, expected_peer);
            assert_eq!(out.as_slice(), &[expected_peer as u8; 4]);
        }
        assert!(!ring.pop_flushed_tx(&mut out));
        assert!(!ring.is_tx_sink_backpressured());

        // Now flushing succeeds and delivers peer 8 without loss.
        assert_eq!(ring.flush_tx_checked(), Ok(1));
        assert_eq!(ring.pending_tx(), 0);
        assert!(ring.pop_flushed_tx(&mut out));
        assert_eq!(out.peer_id, 8);
        assert_eq!(out.as_slice(), &[8u8; 4]);

        // Partial flush: sink holds 6, TX holds 4 -> drains exactly 2, leaves 2 pending.
        for peer in 10u16..16 {
            assert!(ring.enqueue_tx(peer, &[peer as u8]));
        }
        assert_eq!(ring.flush_tx_checked(), Ok(6));
        for peer in 16u16..20 {
            assert!(ring.enqueue_tx(peer, &[peer as u8]));
        }
        assert_eq!(ring.flush_tx_checked(), Ok(2));
        assert_eq!(ring.pending_tx(), 2);
        assert_eq!(ring.pending_tx_sink(), 8);
        assert_eq!(ring.stats().backpressure_events, 2);

        for expected_peer in 10u16..18 {
            assert!(ring.pop_flushed_tx(&mut out));
            assert_eq!(out.peer_id, expected_peer);
            assert_eq!(out.as_slice(), &[expected_peer as u8]);
        }
        assert_eq!(ring.flush_tx_checked(), Ok(2));
        for expected_peer in 18u16..20 {
            assert!(ring.pop_flushed_tx(&mut out));
            assert_eq!(out.peer_id, expected_peer);
            assert_eq!(out.as_slice(), &[expected_peer as u8]);
        }
    }
}
