//! Zero-copy packet ring and zero-syscall SexOS Satin GPU doorbell host abstractions.
//!
//! All OS-specific transport boundaries live here in `foreplay-platform` so runtime crates
//! (`foreplay-net`, `foreplay-render`) remain 100% portable across macOS, Linux, Windows,
//! WebGPU, and SexOS (`HostTarget::SexOsSilkUserspace`) with zero raw syscalls outside this crate.

use crate::HostTarget;
use thiserror::Error;

/// Maximum inline datagram payload for a pre-allocated zero-copy ring slot (fits standard MTU).
pub const PACKET_RING_SLOT_BYTES: usize = 1280;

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
    tx_ring: Vec<PacketSlot>,
    tx_head: usize,
    tx_tail: usize,
    rx_ring: Vec<PacketSlot>,
    rx_head: usize,
    rx_tail: usize,
    mask: usize,
    stats: PacketRingStats,
}

impl PreallocatedPacketRing {
    /// Create a pre-allocated ring with `capacity` rounded up to a power of two (min 8).
    #[must_use]
    pub fn new(host: HostTarget, capacity: usize) -> Self {
        let cap = capacity.max(8).next_power_of_two();
        Self {
            host,
            tx_ring: vec![PacketSlot::default(); cap],
            tx_head: 0,
            tx_tail: 0,
            rx_ring: vec![PacketSlot::default(); cap],
            rx_head: 0,
            rx_tail: 0,
            mask: cap - 1,
            stats: PacketRingStats::default(),
        }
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
        let count = self.pending_tx();
        if count == 0 {
            return 0;
        }
        // Advance consumer head in O(1); on SexOS user-mode NIC ring this is a single
        // MMIO tail-register write (0 kernel syscalls). On desktop hosts, batched sendmmsg
        // counts as 1 syscall per flush batch.
        self.tx_head = self.tx_tail;
        if !self.host.is_sexos() {
            self.stats.syscalls_invoked += 1;
        }
        count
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
    gpfifo_shadow: Vec<u64>,
    last_gp_put: u32,
    last_doorbell_token: u32,
    total_submits: u64,
    total_syscalls: u64,
}

impl HostSatinDoorbell {
    /// Create a Satin doorbell transport with `ring_entries` power-of-two GPFIFO slots.
    #[must_use]
    pub fn new(host: HostTarget, ring_entries: usize) -> Self {
        let cap = ring_entries.max(8).next_power_of_two();
        Self {
            host,
            gpfifo_shadow: vec![0u64; cap],
            last_gp_put: 0,
            last_doorbell_token: 0,
            total_submits: 0,
            total_syscalls: 0,
        }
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
        let idx = (slot_index as usize) & (self.gpfifo_shadow.len() - 1);
        self.gpfifo_shadow[idx] = gpfifo_entry;
        self.last_gp_put = next_gp_put;
        self.last_doorbell_token = work_submit_token;
        self.total_submits += 1;
        let syscalls = if self.host.is_sexos() { 0 } else { 1 };
        self.total_syscalls += syscalls;
        DoorbellSubmitReceipt {
            gp_put: next_gp_put,
            doorbell_token: work_submit_token,
            gpfifo_entry,
            syscalls_invoked: syscalls,
            host: self.host,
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
}
