//! 1,000 Hz Zero-Allocation Survival Server Engine (`foreplay-net::survival_server`).
//!
//! Pre-allocates Structure-of-Arrays (SoA) player & projectile state, a dense 64-bit
//! [`BitsetSpatialInterest`] grid, reusable scratch packet buffers, and a
//! [`PreallocatedPacketRing`] so every 1 ms server tick advances kinematics, computes
//! per-player visibility deltas, packs 18-byte [`CompactReplayFrameV2`] datagrams, and
//! flushes the TX ring with **zero heap allocations** (and **zero kernel syscalls** on
//! [`HostTarget::SexOsSilkUserspace`]).
//!
//! Licensed under `MPL-2.0`.

use std::time::Instant;

use foreplay_platform::{
    HostTarget, PACKET_RING_SLOT_BYTES, PacketRingStats, PacketSlot, PreallocatedPacketRing,
    ZeroCopyPacketRing,
};

use crate::relay::BitsetSpatialInterest;
use crate::{COMPACT_FRAME_V2_BYTES, CompactReplayFrameV2, MAX_SURVIVAL_PLAYERS};

/// Frame flag bit 0: entity newly entered this observer's visibility set on this tick.
pub const SURVIVAL_FLAG_ENTERED: u8 = 0b01;
/// Frame flag bit 1: entity is a projectile rather than a player.
pub const SURVIVAL_FLAG_PROJECTILE: u8 = 0b10;

/// Configuration for [`SurvivalTickServer`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurvivalServerConfig {
    /// Target host platform controlling zero-syscall SexOS NIC ring vs. desktop flush accounting.
    pub host: HostTarget,
    /// Maximum concurrent players (clamped to `1..=MAX_SURVIVAL_PLAYERS`).
    pub max_players: usize,
    /// Maximum total tracked entities (`>= max_players + max_projectiles`).
    pub max_entities: usize,
    /// Maximum simultaneous in-flight projectiles.
    pub max_projectiles: usize,
    /// Spatial hash grid cell size in meters.
    pub cell_size_meters: f32,
    /// Chebyshev cell radius for spatial interest queries.
    pub view_distance_cells: i32,
    /// Euclidean view distance radius in meters (should stay within `±65.5 m` for 2 mm delta precision).
    pub max_view_distance_meters: f32,
    /// Pre-allocated TX/RX packet ring slot capacity (rounded up to a power of two).
    pub tx_ring_capacity: usize,
    /// Vertical gravitational acceleration for projectiles in `m/s^2`.
    pub gravity_y: f32,
}

impl Default for SurvivalServerConfig {
    fn default() -> Self {
        Self {
            host: HostTarget::SexOsSilkUserspace,
            max_players: 1024,
            max_entities: 4096,
            max_projectiles: 2048,
            cell_size_meters: 32.0,
            view_distance_cells: 1,
            max_view_distance_meters: 60.0,
            tx_ring_capacity: 4096,
            gravity_y: -9.81,
        }
    }
}

/// Telemetry receipt returned by [`SurvivalTickServer::tick_1000hz`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SurvivalTickReceipt {
    /// Monotonically increasing server tick number.
    pub tick: u64,
    /// Wall-clock microseconds elapsed during this tick.
    pub elapsed_us: u64,
    /// Number of datagrams enqueued and flushed during this tick.
    pub tx_packets: usize,
    /// Total wire bytes transmitted during this tick (`== frames_encoded * 18`).
    pub tx_bytes: usize,
    /// Total 18-byte [`CompactReplayFrameV2`] frames packed during this tick.
    pub frames_encoded: usize,
    /// Kernel syscalls invoked during this tick (`0` on [`HostTarget::SexOsSilkUserspace`]).
    pub syscalls_invoked: u64,
    /// Number of active players simulated on this tick.
    pub active_players: usize,
    /// Number of active projectiles simulated on this tick.
    pub active_projectiles: usize,
}

/// 1,000 Hz zero-allocation survival server with SoA kinematics, 64-bit bitset spatial
/// interest, 18-byte [`CompactReplayFrameV2`] batching, and pre-allocated TX ring I/O.
#[derive(Debug)]
pub struct SurvivalTickServer {
    tick: u64,
    max_players: usize,
    max_projectiles: usize,
    gravity_y: f32,
    // Pre-allocated SoA player state
    player_active: Vec<bool>,
    player_pos: Vec<[f32; 3]>,
    player_vel: Vec<[f32; 3]>,
    player_rot: Vec<[f32; 4]>,
    active_player_count: usize,
    // Pre-allocated SoA projectile state (entity indices `max_players..max_players+max_projectiles`)
    proj_active: Vec<bool>,
    proj_owner: Vec<u16>,
    proj_pos: Vec<[f32; 3]>,
    proj_vel: Vec<[f32; 3]>,
    proj_ttl: Vec<f32>,
    active_projectile_count: usize,
    // Spatial interest + pre-allocated packet ring + scratch buffers
    interest: BitsetSpatialInterest,
    packet_ring: PreallocatedPacketRing,
    scratch_packet: [u8; PACKET_RING_SLOT_BYTES],
    scratch_frame: [u8; COMPACT_FRAME_V2_BYTES],
}

impl SurvivalTickServer {
    /// Constructs a new [`SurvivalTickServer`] and pre-allocates all SoA buffers,
    /// spatial bitsets, and zero-copy packet ring slots upfront.
    #[must_use]
    pub fn new(config: SurvivalServerConfig) -> Self {
        let max_players = config.max_players.clamp(1, MAX_SURVIVAL_PLAYERS);
        let max_projectiles = config.max_projectiles;
        let max_entities = config.max_entities.max(max_players + max_projectiles);

        let mut interest = BitsetSpatialInterest::new(
            max_players,
            max_entities,
            config.cell_size_meters,
            config.view_distance_cells,
        );
        if config.max_view_distance_meters.is_finite() && config.max_view_distance_meters > 0.0 {
            interest = interest.with_max_view_distance(config.max_view_distance_meters);
        }

        let ring_cap = config.tx_ring_capacity.max(max_players.next_power_of_two());
        let packet_ring = PreallocatedPacketRing::new(config.host, ring_cap);

        Self {
            tick: 0,
            max_players,
            max_projectiles,
            gravity_y: if config.gravity_y.is_finite() {
                config.gravity_y
            } else {
                -9.81
            },
            player_active: vec![false; max_players],
            player_pos: vec![[0.0; 3]; max_players],
            player_vel: vec![[0.0; 3]; max_players],
            player_rot: vec![[0.0, 0.0, 0.0, 1.0]; max_players],
            active_player_count: 0,
            proj_active: vec![false; max_projectiles],
            proj_owner: vec![0; max_projectiles],
            proj_pos: vec![[0.0; 3]; max_projectiles],
            proj_vel: vec![[0.0; 3]; max_projectiles],
            proj_ttl: vec![0.0; max_projectiles],
            active_projectile_count: 0,
            interest,
            packet_ring,
            scratch_packet: [0u8; PACKET_RING_SLOT_BYTES],
            scratch_frame: [0u8; COMPACT_FRAME_V2_BYTES],
        }
    }

    /// Spawns or resets a player at `slot` with initial kinematics.
    /// Returns `false` if `slot >= max_players` or any input float is non-finite.
    pub fn spawn_player(
        &mut self,
        slot: usize,
        pos: [f32; 3],
        vel: [f32; 3],
        rot: [f32; 4],
    ) -> bool {
        if slot >= self.max_players
            || !pos.iter().all(|c| c.is_finite())
            || !vel.iter().all(|c| c.is_finite())
            || !rot.iter().all(|c| c.is_finite())
        {
            return false;
        }
        let len_sq = rot[0] * rot[0] + rot[1] * rot[1] + rot[2] * rot[2] + rot[3] * rot[3];
        if len_sq <= 1e-7 {
            return false;
        }
        let inv = 1.0 / len_sq.sqrt();
        if !self.player_active[slot] {
            self.player_active[slot] = true;
            self.active_player_count += 1;
        }
        self.player_pos[slot] = pos;
        self.player_vel[slot] = vel;
        self.player_rot[slot] = [rot[0] * inv, rot[1] * inv, rot[2] * inv, rot[3] * inv];
        self.interest.update_entity(slot, pos);
        true
    }

    /// Despawns a player from `slot` and clears their spatial interest state.
    pub fn despawn_player(&mut self, slot: usize) -> bool {
        if slot >= self.max_players || !self.player_active[slot] {
            return false;
        }
        self.player_active[slot] = false;
        self.active_player_count = self.active_player_count.saturating_sub(1);
        self.interest.remove_entity(slot);
        self.interest.clear_observer(slot);
        true
    }

    /// Updates an active player's linear velocity.
    pub fn set_player_velocity(&mut self, slot: usize, vel: [f32; 3]) -> bool {
        if slot >= self.max_players
            || !self.player_active[slot]
            || !vel.iter().all(|c| c.is_finite())
        {
            return false;
        }
        self.player_vel[slot] = vel;
        true
    }

    /// Spawns a projectile in the first free SoA slot with zero heap allocation.
    pub fn spawn_projectile(
        &mut self,
        owner_slot: u16,
        pos: [f32; 3],
        vel: [f32; 3],
        ttl_secs: f32,
    ) -> Option<usize> {
        if !pos.iter().all(|c| c.is_finite())
            || !vel.iter().all(|c| c.is_finite())
            || !ttl_secs.is_finite()
            || ttl_secs <= 0.0
        {
            return None;
        }
        let slot = self.proj_active.iter().position(|&active| !active)?;
        self.proj_active[slot] = true;
        self.proj_owner[slot] = owner_slot;
        self.proj_pos[slot] = pos;
        self.proj_vel[slot] = vel;
        self.proj_ttl[slot] = ttl_secs;
        self.active_projectile_count += 1;
        self.interest.update_entity(self.max_players + slot, pos);
        Some(slot)
    }

    /// Executes one deterministic 1,000 Hz server tick with **zero heap allocations**:
    ///
    /// 1. Advances player and projectile SoA kinematics.
    /// 2. Updates the intrusive spatial hash grid.
    /// 3. Computes 64-bit bitset spatial interest deltas per active player.
    /// 4. Packs 18-byte [`CompactReplayFrameV2`] batches into pre-allocated TX ring slots.
    /// 5. Flushes the TX ring (0 syscalls on [`HostTarget::SexOsSilkUserspace`]).
    pub fn tick_1000hz(&mut self, dt_secs: f32) -> SurvivalTickReceipt {
        let start = Instant::now();
        let dt = if dt_secs.is_finite() && dt_secs > 0.0 {
            dt_secs
        } else {
            0.001
        };

        self.tick = self.tick.wrapping_add(1);
        let tick_seq = (self.tick & 0xFFFF) as u16;

        // 1. Advance active players (SoA) and update spatial grid
        for i in 0..self.max_players {
            if !self.player_active[i] {
                continue;
            }
            let vel = self.player_vel[i];
            let pos = &mut self.player_pos[i];
            pos[0] += vel[0] * dt;
            pos[1] += vel[1] * dt;
            pos[2] += vel[2] * dt;
            self.interest.update_entity(i, *pos);
        }

        // 2. Advance active projectiles (SoA), expire TTLs, and update spatial grid
        for j in 0..self.max_projectiles {
            if !self.proj_active[j] {
                continue;
            }
            self.proj_ttl[j] -= dt;
            let entity_idx = self.max_players + j;
            if self.proj_ttl[j] <= 0.0 {
                self.proj_active[j] = false;
                self.active_projectile_count = self.active_projectile_count.saturating_sub(1);
                self.interest.remove_entity(entity_idx);
                continue;
            }
            self.proj_vel[j][1] += self.gravity_y * dt;
            let vel = self.proj_vel[j];
            let pos = &mut self.proj_pos[j];
            pos[0] += vel[0] * dt;
            pos[1] += vel[1] * dt;
            pos[2] += vel[2] * dt;
            self.interest.update_entity(entity_idx, *pos);
        }

        // 3. Bitset spatial interest & 18-byte CompactReplayFrameV2 batching into TX ring
        let stats_before = self.packet_ring.stats();
        let mut frames_encoded = 0usize;

        for observer in 0..self.max_players {
            if !self.player_active[observer] {
                continue;
            }
            let obs_pos = self.player_pos[observer];
            let delta = self.interest.update_observer(observer, obs_pos);
            let mut write_len = 0usize;

            for entity_idx in delta.visible_iter() {
                if entity_idx == observer {
                    continue;
                }

                let (ent_pos, ent_vel, ent_rot, is_proj) = if entity_idx < self.max_players {
                    (
                        self.player_pos[entity_idx],
                        self.player_vel[entity_idx],
                        self.player_rot[entity_idx],
                        false,
                    )
                } else {
                    let p_idx = entity_idx - self.max_players;
                    if p_idx >= self.max_projectiles {
                        continue;
                    }
                    (
                        self.proj_pos[p_idx],
                        self.proj_vel[p_idx],
                        [0.0, 0.0, 0.0, 1.0],
                        true,
                    )
                };

                let pos_delta = [
                    ent_pos[0] - obs_pos[0],
                    ent_pos[1] - obs_pos[1],
                    ent_pos[2] - obs_pos[2],
                ];
                let mut flags = 0u8;
                if delta.is_entered(entity_idx) {
                    flags |= SURVIVAL_FLAG_ENTERED;
                }
                if is_proj {
                    flags |= SURVIVAL_FLAG_PROJECTILE;
                }

                if let Ok(frame) = CompactReplayFrameV2::from_state(
                    entity_idx as u16,
                    tick_seq,
                    pos_delta,
                    ent_vel,
                    ent_rot,
                    flags,
                ) {
                    if write_len + COMPACT_FRAME_V2_BYTES > PACKET_RING_SLOT_BYTES {
                        if self.packet_ring.pending_tx() >= self.packet_ring.capacity() {
                            self.packet_ring.flush_tx();
                        }
                        self.packet_ring
                            .enqueue_tx(observer as u16, &self.scratch_packet[..write_len]);
                        write_len = 0;
                    }
                    frame.encode_into(&mut self.scratch_frame);
                    self.scratch_packet[write_len..write_len + COMPACT_FRAME_V2_BYTES]
                        .copy_from_slice(&self.scratch_frame);
                    write_len += COMPACT_FRAME_V2_BYTES;
                    frames_encoded += 1;
                }
            }

            if write_len > 0 {
                if self.packet_ring.pending_tx() >= self.packet_ring.capacity() {
                    self.packet_ring.flush_tx();
                }
                self.packet_ring
                    .enqueue_tx(observer as u16, &self.scratch_packet[..write_len]);
            }
        }

        // 4. Flush remaining TX packets to NIC ring
        self.packet_ring.flush_tx();

        let stats_after = self.packet_ring.stats();
        let elapsed_us = start.elapsed().as_micros() as u64;

        SurvivalTickReceipt {
            tick: self.tick,
            elapsed_us,
            tx_packets: (stats_after.tx_packets - stats_before.tx_packets) as usize,
            tx_bytes: (stats_after.tx_bytes - stats_before.tx_bytes) as usize,
            frames_encoded,
            syscalls_invoked: stats_after.syscalls_invoked - stats_before.syscalls_invoked,
            active_players: self.active_player_count,
            active_projectiles: self.active_projectile_count,
        }
    }

    /// Current monotonically increasing server tick.
    #[inline]
    #[must_use]
    pub const fn tick_count(&self) -> u64 {
        self.tick
    }

    /// Number of currently active players.
    #[inline]
    #[must_use]
    pub const fn active_players(&self) -> usize {
        self.active_player_count
    }

    /// Number of currently active projectiles.
    #[inline]
    #[must_use]
    pub const fn active_projectiles(&self) -> usize {
        self.active_projectile_count
    }

    /// Current world position of an active player slot.
    #[must_use]
    pub fn player_position(&self, slot: usize) -> Option<[f32; 3]> {
        if slot < self.max_players && self.player_active[slot] {
            Some(self.player_pos[slot])
        } else {
            None
        }
    }

    /// Current world position of an active projectile slot.
    #[must_use]
    pub fn projectile_position(&self, slot: usize) -> Option<[f32; 3]> {
        if slot < self.max_projectiles && self.proj_active[slot] {
            Some(self.proj_pos[slot])
        } else {
            None
        }
    }

    /// Pop the next flushed packet from the host-model TX sink without heap allocation.
    #[inline]
    pub fn pop_flushed_tx(&mut self, out: &mut PacketSlot) -> bool {
        self.packet_ring.pop_flushed_tx(out)
    }

    /// Consume all flushed packets waiting in the host-model TX sink in O(1) without allocating
    /// or copying payloads. Returns the number of packets drained.
    #[inline]
    pub fn drain_flushed_tx(&mut self) -> usize {
        self.packet_ring.drain_flushed_tx()
    }

    /// Cumulative packet ring telemetry.
    #[inline]
    #[must_use]
    pub fn ring_stats(&self) -> PacketRingStats {
        self.packet_ring.stats()
    }

    /// Target host backing this server's packet ring.
    #[inline]
    #[must_use]
    pub fn host_target(&self) -> HostTarget {
        self.packet_ring.host_target()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn survival_server_1000_player_stress_zero_syscall_18b_density() {
        let config = SurvivalServerConfig {
            host: HostTarget::SexOsSilkUserspace,
            max_players: 1024,
            max_entities: 2048,
            max_projectiles: 512,
            cell_size_meters: 32.0,
            view_distance_cells: 1,
            max_view_distance_meters: 48.0,
            tx_ring_capacity: 4096,
            gravity_y: -9.81,
        };
        let mut server = SurvivalTickServer::new(config);
        assert_eq!(server.host_target(), HostTarget::SexOsSilkUserspace);

        // Spawn 1,000 players distributed across a 10x10x10 grid (20 m spacing -> local clusters)
        for i in 0..1000 {
            let gx = (i % 10) as f32 * 20.0;
            let gy = ((i / 10) % 10) as f32 * 20.0;
            let gz = (i / 100) as f32 * 20.0;
            let vx = ((i % 7) as f32 - 3.0) * 1.5;
            let vz = ((i % 5) as f32 - 2.0) * 1.5;
            assert!(server.spawn_player(i, [gx, gy, gz], [vx, 0.0, vz], [0.0, 0.0, 0.0, 1.0]));
        }

        // Spawn 100 projectiles in flight
        for p in 0..100 {
            let px = (p % 10) as f32 * 20.0 + 2.0;
            let pz = (p / 10) as f32 * 20.0 + 2.0;
            assert!(
                server
                    .spawn_projectile(p as u16, [px, 2.0, pz], [25.0, 5.0, 0.0], 2.0)
                    .is_some()
            );
        }

        assert_eq!(server.active_players(), 1000);
        assert_eq!(server.active_projectiles(), 100);

        // Run 10 ticks at 1,000 Hz (dt = 1 ms)
        let mut total_frames = 0usize;
        let mut total_bytes = 0usize;
        for step in 1..=10u64 {
            let receipt = server.tick_1000hz(0.001);
            assert_eq!(receipt.tick, step);
            assert_eq!(receipt.active_players, 1000);
            assert_eq!(receipt.active_projectiles, 100);
            // Zero kernel syscalls on SexOS userspace NIC ring
            assert_eq!(receipt.syscalls_invoked, 0);
            // Exact 18 bytes per entity wire density
            assert!(receipt.frames_encoded > 0);
            assert_eq!(
                receipt.tx_bytes,
                receipt.frames_encoded * COMPACT_FRAME_V2_BYTES
            );
            assert!(receipt.tx_packets > 0);
            // Drain the host-model TX sink each tick so backpressure never stalls delivery.
            assert_eq!(server.drain_flushed_tx(), receipt.tx_packets);

            total_frames += receipt.frames_encoded;
            total_bytes += receipt.tx_bytes;
        }

        assert_eq!(total_bytes, total_frames * 18);
        assert_eq!(server.ring_stats().syscalls_invoked, 0);
        assert_eq!(server.ring_stats().dropped_full, 0);
        assert_eq!(server.ring_stats().backpressure_events, 0);
    }

    #[test]
    fn survival_server_kinematics_projectile_expiry_and_desktop_syscall_parity() {
        let config = SurvivalServerConfig {
            host: HostTarget::LinuxDesktop,
            max_players: 16,
            max_entities: 32,
            max_projectiles: 16,
            cell_size_meters: 16.0,
            view_distance_cells: 1,
            max_view_distance_meters: 32.0,
            tx_ring_capacity: 64,
            gravity_y: -10.0,
        };
        let mut server = SurvivalTickServer::new(config);

        assert!(server.spawn_player(0, [0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]));
        assert!(server.spawn_player(1, [5.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]));
        let proj_slot = server
            .spawn_projectile(0, [1.0, 10.0, 0.0], [0.0, 0.0, 0.0], 0.0025)
            .expect("spawn projectile");

        // Tick 1: player 0 advances +0.01 m on X, projectile falls under gravity
        let r1 = server.tick_1000hz(0.001);
        assert_eq!(
            r1.syscalls_invoked, 1,
            "desktop host batches 1 flush syscall"
        );
        assert_eq!(r1.active_projectiles, 1);
        assert_eq!(r1.tx_bytes, r1.frames_encoded * COMPACT_FRAME_V2_BYTES);

        let p0 = server.player_position(0).expect("player 0 active");
        assert!((p0[0] - 0.01).abs() < 1e-5);
        let pr = server.projectile_position(proj_slot).expect("proj active");
        assert!(pr[1] < 10.0);

        // Tick 2 & 3: projectile TTL (0.0025s) expires on tick 3
        let r2 = server.tick_1000hz(0.001);
        assert_eq!(r2.active_projectiles, 1);
        let r3 = server.tick_1000hz(0.001);
        assert_eq!(r3.active_projectiles, 0);
        assert_eq!(server.projectile_position(proj_slot), None);

        // Despawning player 1 reduces active_players
        assert!(server.despawn_player(1));
        assert_eq!(server.active_players(), 1);
    }
}
