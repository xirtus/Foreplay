//! Zero-copy packet ring and zero-syscall SexOS Satin GPU doorbell host abstractions.
//!
//! All OS-specific transport boundaries live here in `foreplay-platform` so runtime crates
//! (`foreplay-net`, `foreplay-render`) remain 100% portable across macOS, Linux, Windows,
//! WebGPU, and SexOS (`HostTarget::SexOsSilkUserspace`) with zero raw syscalls outside this crate.

use crate::HostTarget;

/// Maximum inline datagram payload for a pre-allocated zero-copy ring slot (fits standard MTU).
pub const PACKET_RING_SLOT_BYTES: usize = 1280;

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
}

/// Telemetry reported by a [`ZeroCopyPacketRing`].
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct PacketRingStats {
    pub tx_packets: u64,
    pub tx_bytes: u64,
    pub rx_packets: u64,
    pub rx_bytes: u64,
    pub dropped_full: u64,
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

    /// Inject a packet directly into the RX ring (for loopback / deterministic simulation).
    pub fn push_rx_loopback(&mut self, peer_id: u16, payload: &[u8]) -> bool {
        if self.pending_rx() >= self.rx_ring.len() {
            self.stats.dropped_full += 1;
            return false;
        }
        let idx = self.rx_tail & self.mask;
        if !self.rx_ring[idx].write_from_slice(peer_id, payload) {
            return false;
        }
        self.rx_tail = self.rx_tail.wrapping_add(1);
        self.stats.rx_packets += 1;
        self.stats.rx_bytes += payload.len() as u64;
        true
    }
}

impl ZeroCopyPacketRing for PreallocatedPacketRing {
    #[inline]
    fn host_target(&self) -> HostTarget {
        self.host
    }

    #[inline]
    fn enqueue_tx(&mut self, peer_id: u16, payload: &[u8]) -> bool {
        if self.pending_tx() >= self.tx_ring.len() {
            self.stats.dropped_full += 1;
            return false;
        }
        let idx = self.tx_tail & self.mask;
        if !self.tx_ring[idx].write_from_slice(peer_id, payload) {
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
}
