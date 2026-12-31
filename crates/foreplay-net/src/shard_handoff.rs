//! Spatial Shard Authority Handoff & Living World M5 Late-Join / Versioned Save Migration.
//!
//! Implements:
//! - **Spatial Shard Grid & Seamless Authority Handoff** (`PLAN.md` §13 RAGE-pillar):
//!   2D world partitioning with overlapping hysteresis zones (`ghost_margin_m`) so entities
//!   approaching a shard boundary enter [`HandoffPhase::GhostMirroring`] *before* crossing,
//!   commit authoritative ownership transfer in `<= 1` tick with zero position/velocity
//!   discontinuity, and prevent split-brain dual ownership via monotonic `authority_epoch`
//!   fencing tokens.
//! - **Living World M5 Late-Join Delta Snapshot & Versioned Save Migration** (`PLAN.md` §14):
//!   Deterministic RLE-compressed wire snapshots with FNV-1a integrity verification, late-join
//!   delta catch-up with bit-exact state digest parity, and lossless `V1 -> V2 -> V3` forward
//!   save migration with strict hostile-input rejection.
//!
//! Licensed under `MPL-2.0`. Zero `unsafe` code.

use std::collections::BTreeMap;
use std::fmt;

/// Magic header for compressed [`LivingWorldWireSnapshot`] wire packets.
pub const WIRE_SNAPSHOT_MAGIC: [u8; 4] = *b"FPLW";
/// Magic header for versioned binary Living World save payloads.
pub const SAVE_PAYLOAD_MAGIC: [u8; 4] = *b"FPSV";
/// Maximum allowed uncompressed snapshot payload size (16 MiB) to defeat zip-bomb payloads.
pub const MAX_UNCOMPRESSED_SNAPSHOT_BYTES: usize = 16 * 1024 * 1024;
/// Maximum entity records permitted in a single snapshot or save payload.
pub const MAX_SNAPSHOT_ENTITIES: usize = 100_000;
/// Maximum sparse diff records permitted in a single snapshot or save payload.
pub const MAX_SNAPSHOT_DIFFS: usize = 250_000;
/// Default milli-unit value (`1.000`) used when migrating V1 entities to V2+ extended vitals.
pub const DEFAULT_MIGRATED_VITAL_MILLI: i32 = 1_000;

const FNV1A_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_PRIME: u64 = 0x0000_0100_0000_01b3;
const COMPRESSION_RLE: u8 = 1;

// ============================================================================
// Part 1: Spatial Shard Grid & Seamless Authority Handoff
// ============================================================================

/// Unique identifier for a spatial simulation shard.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
pub struct ShardId(pub u32);

impl ShardId {
    /// Creates a new [`ShardId`].
    #[must_use]
    pub const fn new(id: u32) -> Self {
        Self(id)
    }

    /// Returns the raw numeric shard identifier.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Axis-aligned 2D world bounds (XZ plane, in meters) owned by a spatial shard.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct ShardBounds2D {
    pub min_x: f32,
    pub max_x: f32,
    pub min_z: f32,
    pub max_z: f32,
}

impl ShardBounds2D {
    /// Constructs validated 2D shard bounds.
    ///
    /// Rejects non-finite coordinates or degenerate/inverted extents (`min >= max`).
    pub fn new(min_x: f32, max_x: f32, min_z: f32, max_z: f32) -> Result<Self, ShardError> {
        if !min_x.is_finite()
            || !max_x.is_finite()
            || !min_z.is_finite()
            || !max_z.is_finite()
            || min_x >= max_x
            || min_z >= max_z
        {
            return Err(ShardError::InvalidBounds);
        }
        Ok(Self {
            min_x,
            max_x,
            min_z,
            max_z,
        })
    }

    /// Returns `true` if `(x, z)` lies within this shard's half-open authoritative region
    /// `[min_x, max_x) x [min_z, max_z)`.
    #[must_use]
    pub fn contains(&self, x: f32, z: f32) -> bool {
        x >= self.min_x && x < self.max_x && z >= self.min_z && z < self.max_z
    }

    /// Returns `true` if `(x, z)` lies within this shard's region expanded by `margin_m`
    /// on all four sides (inclusive), forming the overlapping hysteresis ghost zone.
    #[must_use]
    pub fn contains_with_margin(&self, x: f32, z: f32, margin_m: f32) -> bool {
        x >= self.min_x - margin_m
            && x <= self.max_x + margin_m
            && z >= self.min_z - margin_m
            && z <= self.max_z + margin_m
    }

    /// Returns the minimum signed distance from `(x, z)` to the nearest shard edge.
    /// Positive inside, negative outside.
    #[must_use]
    pub fn signed_distance_to_border(&self, x: f32, z: f32) -> f32 {
        let dx_min = x - self.min_x;
        let dx_max = self.max_x - x;
        let dz_min = z - self.min_z;
        let dz_max = self.max_z - z;
        dx_min.min(dx_max).min(dz_min).min(dz_max)
    }

    /// Euclidean squared distance from `(x, z)` to the closest point inside these bounds.
    /// Returns `0.0` when `(x, z)` is inside or on the boundary.
    #[must_use]
    pub fn distance_sq_to_point(&self, x: f32, z: f32) -> f32 {
        let cx = x.clamp(self.min_x, self.max_x);
        let cz = z.clamp(self.min_z, self.max_z);
        let dx = x - cx;
        let dz = z - cz;
        dx * dx + dz * dz
    }
}

/// Authority handoff lifecycle phase for a replicated entity crossing shard boundaries.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum HandoffPhase {
    /// Entity is wholly inside its authoritative shard's core region.
    Owned,
    /// Entity entered the overlapping hysteresis margin (`ghost_margin_m`) before crossing
    /// a border; the target neighbor shard is actively mirroring live kinematics.
    GhostMirroring,
    /// Entity crossed the shard border; authoritative ownership transfer is staged for
    /// immediate commit (`<= 1` tick) with a monotonic fencing epoch increment.
    CommitPending,
    /// Authoritative ownership transferred to the target shard at the new `authority_epoch`.
    Transferred,
}

/// Authoritative ownership and kinematic state for a single entity tracked by [`ShardAuthorityRouter`].
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct EntityAuthorityState {
    pub entity_id: u64,
    pub owner_shard: ShardId,
    pub target_shard: Option<ShardId>,
    pub phase: HandoffPhase,
    /// Monotonic fencing token incremented on every authority transfer to prevent split-brain.
    pub authority_epoch: u64,
    pub position: [f32; 3],
    pub velocity: [f32; 3],
    pub last_authoritative_tick: u64,
    pub handoff_started_tick: Option<u64>,
    pub handoff_completed_tick: Option<u64>,
}

/// Receipt emitted whenever an entity's authoritative ownership commits to a new shard.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct HandoffCommitReceipt {
    pub entity_id: u64,
    pub from_shard: ShardId,
    pub to_shard: ShardId,
    pub previous_epoch: u64,
    pub new_epoch: u64,
    pub started_tick: u64,
    pub committed_tick: u64,
    pub handoff_latency_ticks: u64,
    pub position: [f32; 3],
    pub velocity: [f32; 3],
}

/// Errors returned by spatial shard registration, authority updates, and handoff routing.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum ShardError {
    InvalidBounds,
    InvalidMargin,
    DuplicateShard(ShardId),
    UnknownShard(ShardId),
    UnknownEntity(u64),
    DuplicateEntity(u64),
    NonFiniteState,
    OutOfWorldBounds,
    StaleAuthorityEpoch {
        entity_id: u64,
        expected_epoch: u64,
        received_epoch: u64,
    },
    UnauthorizedShard {
        entity_id: u64,
        expected_owner: ShardId,
        received_shard: ShardId,
    },
}

impl fmt::Display for ShardError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidBounds => write!(f, "ShardBounds2D requires finite min < max extents"),
            Self::InvalidMargin => write!(f, "ghost_margin_m must be finite and >= 0.0"),
            Self::DuplicateShard(id) => write!(f, "Shard {} is already registered", id.0),
            Self::UnknownShard(id) => write!(f, "Shard {} is not registered", id.0),
            Self::UnknownEntity(id) => write!(f, "Entity {id} is not registered in shard router"),
            Self::DuplicateEntity(id) => write!(f, "Entity {id} is already registered"),
            Self::NonFiniteState => write!(f, "Rejected non-finite position or velocity (NaN/Inf)"),
            Self::OutOfWorldBounds => {
                write!(f, "Entity position falls outside all registered shards")
            }
            Self::StaleAuthorityEpoch {
                entity_id,
                expected_epoch,
                received_epoch,
            } => write!(
                f,
                "Split-brain rejected for entity {entity_id}: stale authority_epoch {received_epoch} (expected {expected_epoch})"
            ),
            Self::UnauthorizedShard {
                entity_id,
                expected_owner,
                received_shard,
            } => write!(
                f,
                "Split-brain rejected for entity {entity_id}: shard {} attempted write owned by shard {}",
                received_shard.0, expected_owner.0
            ),
        }
    }
}

impl std::error::Error for ShardError {}

/// Spatial shard router managing 2D shard bounds, hysteresis ghost-mirroring zones,
/// `<= 1` tick seamless authority handoffs, and fencing-token split-brain protection.
#[derive(Clone, Debug)]
pub struct ShardAuthorityRouter {
    ghost_margin_m: f32,
    shards: BTreeMap<ShardId, ShardBounds2D>,
    entities: BTreeMap<u64, EntityAuthorityState>,
    /// Read-only ghost mirrors keyed by `(mirror_shard, entity_id)`.
    ghost_mirrors: BTreeMap<(ShardId, u64), EntityAuthorityState>,
}

impl ShardAuthorityRouter {
    /// Creates an empty shard router with the specified overlapping hysteresis margin in meters.
    pub fn new(ghost_margin_m: f32) -> Result<Self, ShardError> {
        if !ghost_margin_m.is_finite() || ghost_margin_m < 0.0 {
            return Err(ShardError::InvalidMargin);
        }
        Ok(Self {
            ghost_margin_m,
            shards: BTreeMap::new(),
            entities: BTreeMap::new(),
            ghost_mirrors: BTreeMap::new(),
        })
    }

    /// Convenience constructor building a regular `cols x rows` 2D shard grid.
    pub fn new_grid(
        cols: u32,
        rows: u32,
        shard_width_m: f32,
        shard_depth_m: f32,
        origin_x: f32,
        origin_z: f32,
        ghost_margin_m: f32,
    ) -> Result<Self, ShardError> {
        if cols == 0
            || rows == 0
            || !shard_width_m.is_finite()
            || !shard_depth_m.is_finite()
            || !origin_x.is_finite()
            || !origin_z.is_finite()
            || shard_width_m <= 0.0
            || shard_depth_m <= 0.0
        {
            return Err(ShardError::InvalidBounds);
        }

        let mut router = Self::new(ghost_margin_m)?;
        let mut next_id = 0u32;
        for r in 0..rows {
            for c in 0..cols {
                let min_x = origin_x + (c as f32) * shard_width_m;
                let max_x = min_x + shard_width_m;
                let min_z = origin_z + (r as f32) * shard_depth_m;
                let max_z = min_z + shard_depth_m;
                router.register_shard(
                    ShardId(next_id),
                    ShardBounds2D::new(min_x, max_x, min_z, max_z)?,
                )?;
                next_id += 1;
            }
        }
        Ok(router)
    }

    /// Returns the configured overlapping hysteresis margin in meters.
    #[must_use]
    pub const fn ghost_margin_m(&self) -> f32 {
        self.ghost_margin_m
    }

    /// Registers a spatial shard with its 2D authoritative bounds.
    pub fn register_shard(
        &mut self,
        shard_id: ShardId,
        bounds: ShardBounds2D,
    ) -> Result<(), ShardError> {
        if self.shards.contains_key(&shard_id) {
            return Err(ShardError::DuplicateShard(shard_id));
        }
        self.shards.insert(shard_id, bounds);
        Ok(())
    }

    /// Looks up the authoritative shard containing `(x, z)`.
    #[must_use]
    pub fn shard_for_position(&self, x: f32, z: f32) -> Option<ShardId> {
        self.shards
            .iter()
            .find(|(_, b)| b.contains(x, z))
            .map(|(&id, _)| id)
    }

    /// Spawns a new entity into the shard containing its initial `(position[0], position[2])`
    /// with initial fencing token `authority_epoch = 1`.
    pub fn register_entity(
        &mut self,
        entity_id: u64,
        position: [f32; 3],
        velocity: [f32; 3],
        tick: u64,
    ) -> Result<EntityAuthorityState, ShardError> {
        if !vec3_is_finite(position) || !vec3_is_finite(velocity) {
            return Err(ShardError::NonFiniteState);
        }
        if self.entities.contains_key(&entity_id) {
            return Err(ShardError::DuplicateEntity(entity_id));
        }
        let owner_shard = self
            .shard_for_position(position[0], position[2])
            .ok_or(ShardError::OutOfWorldBounds)?;

        let mut state = EntityAuthorityState {
            entity_id,
            owner_shard,
            target_shard: None,
            phase: HandoffPhase::Owned,
            authority_epoch: 1,
            position,
            velocity,
            last_authoritative_tick: tick,
            handoff_started_tick: None,
            handoff_completed_tick: None,
        };

        // If spawned inside a border hysteresis band, immediately warm the neighbor ghost mirror.
        if let Some(neighbor) = self.nearest_ghost_neighbor(owner_shard, position[0], position[2]) {
            state.phase = HandoffPhase::GhostMirroring;
            state.target_shard = Some(neighbor);
            self.ghost_mirrors.insert((neighbor, entity_id), state);
        }

        self.entities.insert(entity_id, state);
        Ok(state)
    }

    /// Submits an authoritative kinematic update from `sender_shard` carrying its fencing token
    /// `authority_epoch`.
    ///
    /// Enforces strict single-owner fencing:
    /// - Rejects stale or mismatched `authority_epoch` with [`ShardError::StaleAuthorityEpoch`].
    /// - Rejects writes from non-owner shards with [`ShardError::UnauthorizedShard`].
    /// - Transitions `Owned <-> GhostMirroring` when entering/leaving the `ghost_margin_m` band
    ///   before crossing a border, and stages `CommitPending` as soon as the border is crossed.
    pub fn submit_authoritative_update(
        &mut self,
        entity_id: u64,
        sender_shard: ShardId,
        authority_epoch: u64,
        tick: u64,
        position: [f32; 3],
        velocity: [f32; 3],
    ) -> Result<EntityAuthorityState, ShardError> {
        if !vec3_is_finite(position) || !vec3_is_finite(velocity) {
            return Err(ShardError::NonFiniteState);
        }
        if !self.shards.contains_key(&sender_shard) {
            return Err(ShardError::UnknownShard(sender_shard));
        }

        let current = self
            .entities
            .get(&entity_id)
            .copied()
            .ok_or(ShardError::UnknownEntity(entity_id))?;

        // Monotonic fencing token check first: defeats stale-owner split-brain immediately.
        if authority_epoch != current.authority_epoch {
            return Err(ShardError::StaleAuthorityEpoch {
                entity_id,
                expected_epoch: current.authority_epoch,
                received_epoch: authority_epoch,
            });
        }
        if sender_shard != current.owner_shard {
            return Err(ShardError::UnauthorizedShard {
                entity_id,
                expected_owner: current.owner_shard,
                received_shard: sender_shard,
            });
        }

        let mut next = current;
        // Preserve exact kinematics with zero rubber-banding or clamping.
        next.position = position;
        next.velocity = velocity;
        next.last_authoritative_tick = tick;

        let owner_bounds = self
            .shards
            .get(&next.owner_shard)
            .copied()
            .ok_or(ShardError::UnknownShard(next.owner_shard))?;

        // Clear any stale ghost mirrors for this entity before re-evaluating active neighbor zones.
        self.clear_ghost_mirrors(entity_id);

        if owner_bounds.contains(position[0], position[2]) {
            if let Some(neighbor) =
                self.nearest_ghost_neighbor(next.owner_shard, position[0], position[2])
            {
                next.phase = HandoffPhase::GhostMirroring;
                next.target_shard = Some(neighbor);
                self.ghost_mirrors.insert((neighbor, entity_id), next);
            } else {
                next.phase = HandoffPhase::Owned;
                next.target_shard = None;
            }
        } else if let Some(dest_shard) = self.shard_for_position(position[0], position[2]) {
            next.target_shard = Some(dest_shard);
            next.phase = HandoffPhase::CommitPending;
            next.handoff_started_tick = Some(tick);
            // Warm/sync the exact latest state into the destination shard mirror prior to commit.
            self.ghost_mirrors.insert((dest_shard, entity_id), next);
        } else {
            return Err(ShardError::OutOfWorldBounds);
        }

        self.entities.insert(entity_id, next);
        Ok(next)
    }

    /// Commits all [`HandoffPhase::CommitPending`] entities on `tick`, atomically transferring
    /// `owner_shard` to `target_shard`, incrementing `authority_epoch` by `1`, and setting
    /// [`HandoffPhase::Transferred`] with zero position/velocity discontinuity.
    pub fn commit_pending_handoffs(&mut self, tick: u64) -> Vec<HandoffCommitReceipt> {
        let pending_ids: Vec<u64> = self
            .entities
            .values()
            .filter(|e| e.phase == HandoffPhase::CommitPending && e.target_shard.is_some())
            .map(|e| e.entity_id)
            .collect();

        let mut receipts = Vec::with_capacity(pending_ids.len());

        for entity_id in pending_ids {
            if let Some(state) = self.entities.get_mut(&entity_id)
                && let Some(new_owner) = state.target_shard
            {
                let old_owner = state.owner_shard;
                let prev_epoch = state.authority_epoch;
                let new_epoch = prev_epoch.saturating_add(1);
                let started_tick = state.handoff_started_tick.unwrap_or(tick);

                state.owner_shard = new_owner;
                state.target_shard = None;
                state.authority_epoch = new_epoch;
                state.phase = HandoffPhase::Transferred;
                state.handoff_completed_tick = Some(tick);
                let transferred = *state;

                // Remove the mirror on the new authoritative owner (it is now authoritative).
                self.ghost_mirrors.remove(&(new_owner, entity_id));

                // Maintain a read-only ghost mirror on the previous shard while still inside its margin.
                if let Some(old_bounds) = self.shards.get(&old_owner)
                    && old_bounds.contains_with_margin(
                        transferred.position[0],
                        transferred.position[2],
                        self.ghost_margin_m,
                    )
                {
                    self.ghost_mirrors
                        .insert((old_owner, entity_id), transferred);
                }

                receipts.push(HandoffCommitReceipt {
                    entity_id,
                    from_shard: old_owner,
                    to_shard: new_owner,
                    previous_epoch: prev_epoch,
                    new_epoch,
                    started_tick,
                    committed_tick: tick,
                    handoff_latency_ticks: tick.saturating_sub(started_tick),
                    position: transferred.position,
                    velocity: transferred.velocity,
                });
            }
        }

        receipts
    }

    /// Returns the authoritative state of an entity by ID.
    #[must_use]
    pub fn entity_state(&self, entity_id: u64) -> Option<&EntityAuthorityState> {
        self.entities.get(&entity_id)
    }

    /// Returns the read-only ghost mirror of `entity_id` currently held by `shard`, if any.
    #[must_use]
    pub fn ghost_mirror(&self, shard: ShardId, entity_id: u64) -> Option<&EntityAuthorityState> {
        self.ghost_mirrors.get(&(shard, entity_id))
    }

    /// Lists all entities authoritatively owned by `shard`.
    #[must_use]
    pub fn owned_entities(&self, shard: ShardId) -> Vec<&EntityAuthorityState> {
        self.entities
            .values()
            .filter(|e| e.owner_shard == shard)
            .collect()
    }

    /// Returns the total number of registered entities.
    #[must_use]
    pub fn entity_count(&self) -> usize {
        self.entities.len()
    }

    fn clear_ghost_mirrors(&mut self, entity_id: u64) {
        self.ghost_mirrors.retain(|&(_, eid), _| eid != entity_id);
    }

    fn nearest_ghost_neighbor(&self, owner: ShardId, x: f32, z: f32) -> Option<ShardId> {
        let mut best: Option<(ShardId, f32)> = None;
        for (&shard_id, bounds) in &self.shards {
            if shard_id == owner {
                continue;
            }
            if bounds.contains_with_margin(x, z, self.ghost_margin_m) {
                let d2 = bounds.distance_sq_to_point(x, z);
                let replace = match best {
                    None => true,
                    Some((best_id, best_d2)) => {
                        d2 < best_d2 || ((d2 - best_d2).abs() <= f32::EPSILON && shard_id < best_id)
                    }
                };
                if replace {
                    best = Some((shard_id, d2));
                }
            }
        }
        best.map(|(id, _)| id)
    }
}

// ============================================================================
// Part 2: Living World M5 Late-Join Delta Snapshot & Versioned Save Migration
// ============================================================================

/// Schema version for Living World persistent saves and wire snapshots.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
#[repr(u16)]
pub enum SaveSchemaVersion {
    /// Legacy V1: basic entity kinematics + single `health_milli` vital, no epoch or sparse diffs.
    V1 = 1,
    /// V2: adds `authority_epoch`, 4-channel fixed-point `vitals_milli`, and `sparse_diffs`.
    V2 = 2,
    /// V3 (current): adds `base_tick` delta anchor and per-entity `state_flags`.
    V3 = 3,
}

impl SaveSchemaVersion {
    /// Current latest schema version.
    pub const CURRENT: Self = Self::V3;

    /// Parses a numeric `u16` schema version, rejecting unknown or future versions.
    pub const fn from_u16(raw: u16) -> Result<Self, SnapshotError> {
        match raw {
            1 => Ok(Self::V1),
            2 => Ok(Self::V2),
            3 => Ok(Self::V3),
            other => Err(SnapshotError::UnsupportedSchemaVersion(other)),
        }
    }

    /// Returns the numeric wire representation of this schema version.
    #[must_use]
    pub const fn as_u16(self) -> u16 {
        self as u16
    }
}

/// Deterministic Living World entity snapshot record.
#[derive(Clone, PartialEq, Debug)]
pub struct LivingEntitySnapshot {
    pub entity_id: u64,
    pub owner_shard: ShardId,
    pub authority_epoch: u64,
    pub position: [f32; 3],
    pub velocity: [f32; 3],
    /// Fixed-point milli-units (e.g., health, stamina, hunger, morale) for cross-arch determinism.
    pub vitals_milli: [i32; 4],
    /// Packed routine / biome / faction state flags (introduced in V3).
    pub state_flags: u32,
}

/// Sparse world-state mutation log entry for Living World macro/meso persistence and late-join.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SparseDiffEntry {
    pub tick: u64,
    pub region_id: u32,
    pub key_hash: u64,
    pub delta_value: i64,
}

/// Report detailing a forward save migration executed by [`migrate_save_payload_with_report`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SaveMigrationReport {
    pub source_version: SaveSchemaVersion,
    pub target_version: SaveSchemaVersion,
    pub steps_applied: u8,
    pub entities_migrated: usize,
    pub diffs_migrated: usize,
}

/// Errors returned during wire snapshot encoding/decoding, delta application, or save migration.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum SnapshotError {
    BufferTooShort,
    InvalidMagic,
    UnsupportedSchemaVersion(u16),
    UnsupportedCompression(u8),
    InvalidReservedHeaderByte(u8),
    ChecksumMismatch {
        expected: u64,
        computed: u64,
    },
    PayloadLengthMismatch {
        expected: usize,
        actual: usize,
    },
    DecompressedSizeLimitExceeded {
        declared: usize,
        max: usize,
    },
    CorruptedCompressedStream,
    EntityCountLimitExceeded {
        count: usize,
        max: usize,
    },
    DiffCountLimitExceeded {
        count: usize,
        max: usize,
    },
    NonFiniteFloat,
    TrailingBytes(usize),
    DeltaBaseTickMismatch {
        client_tick: u64,
        delta_base_tick: u64,
    },
    WorldSeedMismatch {
        expected: u64,
        received: u64,
    },
}

impl fmt::Display for SnapshotError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BufferTooShort => write!(f, "Buffer too short for snapshot or save payload"),
            Self::InvalidMagic => write!(f, "Invalid snapshot or save payload magic header"),
            Self::UnsupportedSchemaVersion(v) => write!(f, "Unsupported schema version: {v}"),
            Self::UnsupportedCompression(c) => write!(f, "Unsupported compression mode: {c}"),
            Self::InvalidReservedHeaderByte(b) => {
                write!(f, "Non-zero reserved header byte: 0x{b:02x}")
            }
            Self::ChecksumMismatch { expected, computed } => write!(
                f,
                "FNV-1a integrity checksum mismatch (expected 0x{expected:016x}, computed 0x{computed:016x})"
            ),
            Self::PayloadLengthMismatch { expected, actual } => write!(
                f,
                "Payload length mismatch (expected {expected} bytes, got {actual} bytes)"
            ),
            Self::DecompressedSizeLimitExceeded { declared, max } => write!(
                f,
                "Declared uncompressed size {declared} exceeds limit {max}"
            ),
            Self::CorruptedCompressedStream => {
                write!(f, "Corrupted RLE compressed stream in wire snapshot")
            }
            Self::EntityCountLimitExceeded { count, max } => {
                write!(f, "Entity count {count} exceeds maximum {max}")
            }
            Self::DiffCountLimitExceeded { count, max } => {
                write!(f, "Sparse diff count {count} exceeds maximum {max}")
            }
            Self::NonFiniteFloat => write!(f, "Rejected non-finite float (NaN or Inf) in payload"),
            Self::TrailingBytes(n) => {
                write!(f, "Rejected {n} unexpected trailing bytes in payload")
            }
            Self::DeltaBaseTickMismatch {
                client_tick,
                delta_base_tick,
            } => write!(
                f,
                "Late-join delta base_tick {delta_base_tick} does not match client tick {client_tick}"
            ),
            Self::WorldSeedMismatch { expected, received } => write!(
                f,
                "World seed mismatch (expected 0x{expected:016x}, received 0x{received:016x})"
            ),
        }
    }
}

impl std::error::Error for SnapshotError {}

/// Compressed, integrity-checked Living World wire snapshot supporting late-join delta catch-up
/// and deterministic cross-platform state digests.
#[derive(Clone, PartialEq, Debug)]
pub struct LivingWorldWireSnapshot {
    pub schema_version: SaveSchemaVersion,
    pub base_tick: u64,
    pub snapshot_tick: u64,
    pub world_seed: u64,
    pub entities: Vec<LivingEntitySnapshot>,
    pub sparse_diffs: Vec<SparseDiffEntry>,
}

impl LivingWorldWireSnapshot {
    /// Builds a canonical late-join delta snapshot containing all entity states and all sparse
    /// diffs in `(base_tick, snapshot_tick]`, canonically sorted for bit-exact determinism.
    #[must_use]
    pub fn build_late_join_delta(
        base_tick: u64,
        snapshot_tick: u64,
        world_seed: u64,
        mut entities: Vec<LivingEntitySnapshot>,
        all_diffs: &[SparseDiffEntry],
    ) -> Self {
        entities.sort_by_key(|e| e.entity_id);
        let mut sparse_diffs: Vec<SparseDiffEntry> = all_diffs
            .iter()
            .copied()
            .filter(|d| d.tick > base_tick && d.tick <= snapshot_tick)
            .collect();
        sparse_diffs.sort_by_key(|d| (d.tick, d.region_id, d.key_hash, d.delta_value));

        Self {
            schema_version: SaveSchemaVersion::CURRENT,
            base_tick,
            snapshot_tick,
            world_seed,
            entities,
            sparse_diffs,
        }
    }

    /// Applies a late-join delta snapshot onto this baseline snapshot, updating/inserting
    /// entities and appending new sparse diffs so the resulting state matches the authoritative
    /// server bit-for-bit.
    pub fn apply_delta(&mut self, delta: &Self) -> Result<(), SnapshotError> {
        if self.world_seed != delta.world_seed {
            return Err(SnapshotError::WorldSeedMismatch {
                expected: self.world_seed,
                received: delta.world_seed,
            });
        }
        if delta.base_tick != self.snapshot_tick {
            return Err(SnapshotError::DeltaBaseTickMismatch {
                client_tick: self.snapshot_tick,
                delta_base_tick: delta.base_tick,
            });
        }

        let mut entity_map: BTreeMap<u64, LivingEntitySnapshot> =
            self.entities.drain(..).map(|e| (e.entity_id, e)).collect();
        for ent in &delta.entities {
            entity_map.insert(ent.entity_id, ent.clone());
        }
        self.entities = entity_map.into_values().collect();

        self.sparse_diffs.extend_from_slice(&delta.sparse_diffs);
        self.sparse_diffs
            .sort_by_key(|d| (d.tick, d.region_id, d.key_hash, d.delta_value));
        self.snapshot_tick = delta.snapshot_tick;
        self.schema_version = SaveSchemaVersion::CURRENT;
        Ok(())
    }

    /// Computes a deterministic 64-bit FNV-1a digest over the canonicalized world state
    /// (`snapshot_tick`, `world_seed`, sorted entities, and sorted sparse diffs).
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = FNV1A_OFFSET_BASIS;
        fnv1a_update(&mut h, &self.snapshot_tick.to_le_bytes());
        fnv1a_update(&mut h, &self.world_seed.to_le_bytes());

        let mut entities = self.entities.clone();
        entities.sort_by_key(|e| e.entity_id);
        fnv1a_update(&mut h, &(entities.len() as u64).to_le_bytes());
        for ent in &entities {
            fnv1a_update(&mut h, &ent.entity_id.to_le_bytes());
            fnv1a_update(&mut h, &ent.owner_shard.0.to_le_bytes());
            fnv1a_update(&mut h, &ent.authority_epoch.to_le_bytes());
            for c in ent.position {
                fnv1a_update(&mut h, &canonical_f32_bits(c).to_le_bytes());
            }
            for c in ent.velocity {
                fnv1a_update(&mut h, &canonical_f32_bits(c).to_le_bytes());
            }
            for v in ent.vitals_milli {
                fnv1a_update(&mut h, &v.to_le_bytes());
            }
            fnv1a_update(&mut h, &ent.state_flags.to_le_bytes());
        }

        let mut diffs = self.sparse_diffs.clone();
        diffs.sort_by_key(|d| (d.tick, d.region_id, d.key_hash, d.delta_value));
        fnv1a_update(&mut h, &(diffs.len() as u64).to_le_bytes());
        for d in &diffs {
            fnv1a_update(&mut h, &d.tick.to_le_bytes());
            fnv1a_update(&mut h, &d.region_id.to_le_bytes());
            fnv1a_update(&mut h, &d.key_hash.to_le_bytes());
            fnv1a_update(&mut h, &d.delta_value.to_le_bytes());
        }

        h
    }

    /// Serializes and RLE-compresses this snapshot into a deterministic wire packet with
    /// an FNV-1a 64-bit integrity checksum.
    pub fn encode_wire_packet(&self) -> Result<Vec<u8>, SnapshotError> {
        self.validate_fields()?;

        let raw = self.encode_v3_body();
        if raw.len() > MAX_UNCOMPRESSED_SNAPSHOT_BYTES {
            return Err(SnapshotError::DecompressedSizeLimitExceeded {
                declared: raw.len(),
                max: MAX_UNCOMPRESSED_SNAPSHOT_BYTES,
            });
        }

        let compressed = rle_compress(&raw);

        // Header: Magic (4) + Version (2) + Compression (1) + Reserved (1)
        //       + UncompressedLen (4) + CompressedLen (4) + Checksum (8) = 24 bytes.
        let mut packet = Vec::with_capacity(24 + compressed.len());
        packet.extend_from_slice(&WIRE_SNAPSHOT_MAGIC);
        packet.extend_from_slice(&self.schema_version.as_u16().to_le_bytes());
        packet.push(COMPRESSION_RLE);
        packet.push(0u8);
        packet.extend_from_slice(&(raw.len() as u32).to_le_bytes());
        packet.extend_from_slice(&(compressed.len() as u32).to_le_bytes());

        let mut checksum = FNV1A_OFFSET_BASIS;
        fnv1a_update(&mut checksum, &packet);
        fnv1a_update(&mut checksum, &compressed);
        packet.extend_from_slice(&checksum.to_le_bytes());
        packet.extend_from_slice(&compressed);

        Ok(packet)
    }

    /// Verifies FNV-1a integrity, decompresses, and decodes a wire packet with strict
    /// bounds checking and hostile-input rejection.
    pub fn decode_wire_packet(bytes: &[u8]) -> Result<Self, SnapshotError> {
        if bytes.len() < 24 {
            return Err(SnapshotError::BufferTooShort);
        }
        if bytes[0..4] != WIRE_SNAPSHOT_MAGIC {
            return Err(SnapshotError::InvalidMagic);
        }

        let schema_version = SaveSchemaVersion::from_u16(u16::from_le_bytes([bytes[4], bytes[5]]))?;
        let compression = bytes[6];
        if compression != COMPRESSION_RLE {
            return Err(SnapshotError::UnsupportedCompression(compression));
        }
        let reserved = bytes[7];
        if reserved != 0 {
            return Err(SnapshotError::InvalidReservedHeaderByte(reserved));
        }

        let uncompressed_len =
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        if uncompressed_len > MAX_UNCOMPRESSED_SNAPSHOT_BYTES {
            return Err(SnapshotError::DecompressedSizeLimitExceeded {
                declared: uncompressed_len,
                max: MAX_UNCOMPRESSED_SNAPSHOT_BYTES,
            });
        }

        let compressed_len =
            u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
        let expected_checksum = u64::from_le_bytes([
            bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
        ]);

        let payload = &bytes[24..];
        if payload.len() != compressed_len {
            return Err(SnapshotError::PayloadLengthMismatch {
                expected: compressed_len,
                actual: payload.len(),
            });
        }

        let mut computed_checksum = FNV1A_OFFSET_BASIS;
        fnv1a_update(&mut computed_checksum, &bytes[0..16]);
        fnv1a_update(&mut computed_checksum, payload);
        if computed_checksum != expected_checksum {
            return Err(SnapshotError::ChecksumMismatch {
                expected: expected_checksum,
                computed: computed_checksum,
            });
        }

        let raw = rle_decompress(payload, uncompressed_len)?;
        let mut snap = Self::decode_v3_body(&raw)?;
        snap.schema_version = schema_version;
        Ok(snap)
    }

    /// Encodes this snapshot as a current-schema (`V3`) versioned binary save payload.
    pub fn encode_save_payload(&self) -> Result<Vec<u8>, SnapshotError> {
        self.validate_fields()?;
        let body = self.encode_v3_body();
        Ok(wrap_save_envelope(SaveSchemaVersion::V3, &body))
    }

    fn validate_fields(&self) -> Result<(), SnapshotError> {
        if self.entities.len() > MAX_SNAPSHOT_ENTITIES {
            return Err(SnapshotError::EntityCountLimitExceeded {
                count: self.entities.len(),
                max: MAX_SNAPSHOT_ENTITIES,
            });
        }
        if self.sparse_diffs.len() > MAX_SNAPSHOT_DIFFS {
            return Err(SnapshotError::DiffCountLimitExceeded {
                count: self.sparse_diffs.len(),
                max: MAX_SNAPSHOT_DIFFS,
            });
        }
        for ent in &self.entities {
            if !vec3_is_finite(ent.position) || !vec3_is_finite(ent.velocity) {
                return Err(SnapshotError::NonFiniteFloat);
            }
        }
        Ok(())
    }

    fn encode_v3_body(&self) -> Vec<u8> {
        let mut entities = self.entities.clone();
        entities.sort_by_key(|e| e.entity_id);
        let mut diffs = self.sparse_diffs.clone();
        diffs.sort_by_key(|d| (d.tick, d.region_id, d.key_hash, d.delta_value));

        let mut out = Vec::with_capacity(32 + entities.len() * 64 + diffs.len() * 28);
        out.extend_from_slice(&self.base_tick.to_le_bytes());
        out.extend_from_slice(&self.snapshot_tick.to_le_bytes());
        out.extend_from_slice(&self.world_seed.to_le_bytes());
        out.extend_from_slice(&(entities.len() as u32).to_le_bytes());
        out.extend_from_slice(&(diffs.len() as u32).to_le_bytes());

        for ent in &entities {
            out.extend_from_slice(&ent.entity_id.to_le_bytes());
            out.extend_from_slice(&ent.owner_shard.0.to_le_bytes());
            out.extend_from_slice(&ent.authority_epoch.to_le_bytes());
            for c in ent.position {
                out.extend_from_slice(&canonical_f32_bits(c).to_le_bytes());
            }
            for c in ent.velocity {
                out.extend_from_slice(&canonical_f32_bits(c).to_le_bytes());
            }
            for v in ent.vitals_milli {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out.extend_from_slice(&ent.state_flags.to_le_bytes());
        }

        for d in &diffs {
            out.extend_from_slice(&d.tick.to_le_bytes());
            out.extend_from_slice(&d.region_id.to_le_bytes());
            out.extend_from_slice(&d.key_hash.to_le_bytes());
            out.extend_from_slice(&d.delta_value.to_le_bytes());
        }

        out
    }

    fn decode_v3_body(raw: &[u8]) -> Result<Self, SnapshotError> {
        let mut r = ByteReader::new(raw);
        let base_tick = r.read_u64()?;
        let snapshot_tick = r.read_u64()?;
        let world_seed = r.read_u64()?;
        let entity_count = r.read_u32()? as usize;
        let diff_count = r.read_u32()? as usize;

        if entity_count > MAX_SNAPSHOT_ENTITIES {
            return Err(SnapshotError::EntityCountLimitExceeded {
                count: entity_count,
                max: MAX_SNAPSHOT_ENTITIES,
            });
        }
        if diff_count > MAX_SNAPSHOT_DIFFS {
            return Err(SnapshotError::DiffCountLimitExceeded {
                count: diff_count,
                max: MAX_SNAPSHOT_DIFFS,
            });
        }
        // Pre-validate remaining byte count before allocating Vec capacity.
        let required_bytes = entity_count
            .checked_mul(64)
            .and_then(|e| diff_count.checked_mul(28).and_then(|d| e.checked_add(d)))
            .ok_or(SnapshotError::BufferTooShort)?;
        if r.remaining() < required_bytes {
            return Err(SnapshotError::BufferTooShort);
        }

        let mut entities = Vec::with_capacity(entity_count);
        for _ in 0..entity_count {
            let entity_id = r.read_u64()?;
            let owner_shard = ShardId(r.read_u32()?);
            let authority_epoch = r.read_u64()?;
            let position = [
                r.read_finite_f32()?,
                r.read_finite_f32()?,
                r.read_finite_f32()?,
            ];
            let velocity = [
                r.read_finite_f32()?,
                r.read_finite_f32()?,
                r.read_finite_f32()?,
            ];
            let vitals_milli = [r.read_i32()?, r.read_i32()?, r.read_i32()?, r.read_i32()?];
            let state_flags = r.read_u32()?;
            entities.push(LivingEntitySnapshot {
                entity_id,
                owner_shard,
                authority_epoch,
                position,
                velocity,
                vitals_milli,
                state_flags,
            });
        }

        let mut sparse_diffs = Vec::with_capacity(diff_count);
        for _ in 0..diff_count {
            sparse_diffs.push(SparseDiffEntry {
                tick: r.read_u64()?,
                region_id: r.read_u32()?,
                key_hash: r.read_u64()?,
                delta_value: r.read_i64()?,
            });
        }

        if r.remaining() != 0 {
            return Err(SnapshotError::TrailingBytes(r.remaining()));
        }

        Ok(Self {
            schema_version: SaveSchemaVersion::V3,
            base_tick,
            snapshot_tick,
            world_seed,
            entities,
            sparse_diffs,
        })
    }
}

/// Legacy V1 entity record for save-format encoding and forward migration testing.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct LegacySaveEntityV1 {
    pub entity_id: u64,
    pub owner_shard: ShardId,
    pub position: [f32; 3],
    pub velocity: [f32; 3],
    pub health_milli: i32,
}

/// Encodes a legacy `V1` save payload with FNV-1a integrity checksum.
pub fn encode_save_payload_v1(
    snapshot_tick: u64,
    world_seed: u64,
    entities: &[LegacySaveEntityV1],
) -> Result<Vec<u8>, SnapshotError> {
    if entities.len() > MAX_SNAPSHOT_ENTITIES {
        return Err(SnapshotError::EntityCountLimitExceeded {
            count: entities.len(),
            max: MAX_SNAPSHOT_ENTITIES,
        });
    }
    let mut body = Vec::with_capacity(20 + entities.len() * 40);
    body.extend_from_slice(&snapshot_tick.to_le_bytes());
    body.extend_from_slice(&world_seed.to_le_bytes());
    body.extend_from_slice(&(entities.len() as u32).to_le_bytes());
    for ent in entities {
        if !vec3_is_finite(ent.position) || !vec3_is_finite(ent.velocity) {
            return Err(SnapshotError::NonFiniteFloat);
        }
        body.extend_from_slice(&ent.entity_id.to_le_bytes());
        body.extend_from_slice(&ent.owner_shard.0.to_le_bytes());
        for c in ent.position {
            body.extend_from_slice(&canonical_f32_bits(c).to_le_bytes());
        }
        for c in ent.velocity {
            body.extend_from_slice(&canonical_f32_bits(c).to_le_bytes());
        }
        body.extend_from_slice(&ent.health_milli.to_le_bytes());
    }
    Ok(wrap_save_envelope(SaveSchemaVersion::V1, &body))
}

/// Encodes a `V2` save payload (includes `authority_epoch`, 4-channel `vitals_milli`,
/// and `sparse_diffs`, but omits V3's `base_tick` and `state_flags`) with FNV-1a checksum.
pub fn encode_save_payload_v2(
    snapshot_tick: u64,
    world_seed: u64,
    entities: &[LivingEntitySnapshot],
    sparse_diffs: &[SparseDiffEntry],
) -> Result<Vec<u8>, SnapshotError> {
    if entities.len() > MAX_SNAPSHOT_ENTITIES {
        return Err(SnapshotError::EntityCountLimitExceeded {
            count: entities.len(),
            max: MAX_SNAPSHOT_ENTITIES,
        });
    }
    if sparse_diffs.len() > MAX_SNAPSHOT_DIFFS {
        return Err(SnapshotError::DiffCountLimitExceeded {
            count: sparse_diffs.len(),
            max: MAX_SNAPSHOT_DIFFS,
        });
    }
    let mut body = Vec::with_capacity(24 + entities.len() * 60 + sparse_diffs.len() * 28);
    body.extend_from_slice(&snapshot_tick.to_le_bytes());
    body.extend_from_slice(&world_seed.to_le_bytes());
    body.extend_from_slice(&(entities.len() as u32).to_le_bytes());
    body.extend_from_slice(&(sparse_diffs.len() as u32).to_le_bytes());
    for ent in entities {
        if !vec3_is_finite(ent.position) || !vec3_is_finite(ent.velocity) {
            return Err(SnapshotError::NonFiniteFloat);
        }
        body.extend_from_slice(&ent.entity_id.to_le_bytes());
        body.extend_from_slice(&ent.owner_shard.0.to_le_bytes());
        body.extend_from_slice(&ent.authority_epoch.to_le_bytes());
        for c in ent.position {
            body.extend_from_slice(&canonical_f32_bits(c).to_le_bytes());
        }
        for c in ent.velocity {
            body.extend_from_slice(&canonical_f32_bits(c).to_le_bytes());
        }
        for v in ent.vitals_milli {
            body.extend_from_slice(&v.to_le_bytes());
        }
    }
    for d in sparse_diffs {
        body.extend_from_slice(&d.tick.to_le_bytes());
        body.extend_from_slice(&d.region_id.to_le_bytes());
        body.extend_from_slice(&d.key_hash.to_le_bytes());
        body.extend_from_slice(&d.delta_value.to_le_bytes());
    }
    Ok(wrap_save_envelope(SaveSchemaVersion::V2, &body))
}

/// Validates and forward-migrates a versioned save payload (`V1 -> V2 -> V3`) into the
/// current [`LivingWorldWireSnapshot`] representation with zero data loss and strict
/// hostile-input rejection.
pub fn migrate_save_payload(bytes: &[u8]) -> Result<LivingWorldWireSnapshot, SnapshotError> {
    migrate_save_payload_with_report(bytes).map(|(snap, _)| snap)
}

/// Same as [`migrate_save_payload`], additionally returning a [`SaveMigrationReport`]
/// detailing the source version and number of migration steps applied.
pub fn migrate_save_payload_with_report(
    bytes: &[u8],
) -> Result<(LivingWorldWireSnapshot, SaveMigrationReport), SnapshotError> {
    // Save envelope: Magic (4) + Version (2) + BodyLen (4) + Checksum (8) = 18 bytes.
    if bytes.len() < 18 {
        return Err(SnapshotError::BufferTooShort);
    }
    if bytes[0..4] != SAVE_PAYLOAD_MAGIC {
        return Err(SnapshotError::InvalidMagic);
    }

    let source_version = SaveSchemaVersion::from_u16(u16::from_le_bytes([bytes[4], bytes[5]]))?;
    let body_len = u32::from_le_bytes([bytes[6], bytes[7], bytes[8], bytes[9]]) as usize;
    let expected_checksum = u64::from_le_bytes([
        bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15], bytes[16], bytes[17],
    ]);

    let body = &bytes[18..];
    if body.len() != body_len {
        return Err(SnapshotError::PayloadLengthMismatch {
            expected: body_len,
            actual: body.len(),
        });
    }

    let mut computed_checksum = FNV1A_OFFSET_BASIS;
    fnv1a_update(&mut computed_checksum, &bytes[0..10]);
    fnv1a_update(&mut computed_checksum, body);
    if computed_checksum != expected_checksum {
        return Err(SnapshotError::ChecksumMismatch {
            expected: expected_checksum,
            computed: computed_checksum,
        });
    }

    let (snapshot, steps_applied) = match source_version {
        SaveSchemaVersion::V1 => {
            let v2_body = migrate_v1_body_to_v2(body)?;
            let v3_snap = migrate_v2_body_to_v3(&v2_body)?;
            (v3_snap, 2)
        }
        SaveSchemaVersion::V2 => {
            let v3_snap = migrate_v2_body_to_v3(body)?;
            (v3_snap, 1)
        }
        SaveSchemaVersion::V3 => {
            let v3_snap = LivingWorldWireSnapshot::decode_v3_body(body)?;
            (v3_snap, 0)
        }
    };

    let report = SaveMigrationReport {
        source_version,
        target_version: SaveSchemaVersion::V3,
        steps_applied,
        entities_migrated: snapshot.entities.len(),
        diffs_migrated: snapshot.sparse_diffs.len(),
    };

    Ok((snapshot, report))
}

fn wrap_save_envelope(version: SaveSchemaVersion, body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(18 + body.len());
    out.extend_from_slice(&SAVE_PAYLOAD_MAGIC);
    out.extend_from_slice(&version.as_u16().to_le_bytes());
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());

    let mut checksum = FNV1A_OFFSET_BASIS;
    fnv1a_update(&mut checksum, &out);
    fnv1a_update(&mut checksum, body);
    out.extend_from_slice(&checksum.to_le_bytes());
    out.extend_from_slice(body);
    out
}

fn migrate_v1_body_to_v2(v1_body: &[u8]) -> Result<Vec<u8>, SnapshotError> {
    let mut r = ByteReader::new(v1_body);
    let snapshot_tick = r.read_u64()?;
    let world_seed = r.read_u64()?;
    let entity_count = r.read_u32()? as usize;

    if entity_count > MAX_SNAPSHOT_ENTITIES {
        return Err(SnapshotError::EntityCountLimitExceeded {
            count: entity_count,
            max: MAX_SNAPSHOT_ENTITIES,
        });
    }
    let required = entity_count
        .checked_mul(40)
        .ok_or(SnapshotError::BufferTooShort)?;
    if r.remaining() < required {
        return Err(SnapshotError::BufferTooShort);
    }

    let mut v2 = Vec::with_capacity(24 + entity_count * 60);
    v2.extend_from_slice(&snapshot_tick.to_le_bytes());
    v2.extend_from_slice(&world_seed.to_le_bytes());
    v2.extend_from_slice(&(entity_count as u32).to_le_bytes());
    // V1 had no sparse diffs -> 0 diffs in V2.
    v2.extend_from_slice(&0u32.to_le_bytes());

    for _ in 0..entity_count {
        let entity_id = r.read_u64()?;
        let owner_shard = r.read_u32()?;
        let pos = [
            r.read_finite_f32()?,
            r.read_finite_f32()?,
            r.read_finite_f32()?,
        ];
        let vel = [
            r.read_finite_f32()?,
            r.read_finite_f32()?,
            r.read_finite_f32()?,
        ];
        let health_milli = r.read_i32()?;

        v2.extend_from_slice(&entity_id.to_le_bytes());
        v2.extend_from_slice(&owner_shard.to_le_bytes());
        // Initial fencing epoch = 1 when migrating from V1.
        v2.extend_from_slice(&1u64.to_le_bytes());
        for c in pos {
            v2.extend_from_slice(&canonical_f32_bits(c).to_le_bytes());
        }
        for c in vel {
            v2.extend_from_slice(&canonical_f32_bits(c).to_le_bytes());
        }
        // Preserve V1 health in channel 0; initialize extended vitals deterministically.
        v2.extend_from_slice(&health_milli.to_le_bytes());
        v2.extend_from_slice(&DEFAULT_MIGRATED_VITAL_MILLI.to_le_bytes());
        v2.extend_from_slice(&DEFAULT_MIGRATED_VITAL_MILLI.to_le_bytes());
        v2.extend_from_slice(&DEFAULT_MIGRATED_VITAL_MILLI.to_le_bytes());
    }

    if r.remaining() != 0 {
        return Err(SnapshotError::TrailingBytes(r.remaining()));
    }

    Ok(v2)
}

fn migrate_v2_body_to_v3(v2_body: &[u8]) -> Result<LivingWorldWireSnapshot, SnapshotError> {
    let mut r = ByteReader::new(v2_body);
    let snapshot_tick = r.read_u64()?;
    let world_seed = r.read_u64()?;
    let entity_count = r.read_u32()? as usize;
    let diff_count = r.read_u32()? as usize;

    if entity_count > MAX_SNAPSHOT_ENTITIES {
        return Err(SnapshotError::EntityCountLimitExceeded {
            count: entity_count,
            max: MAX_SNAPSHOT_ENTITIES,
        });
    }
    if diff_count > MAX_SNAPSHOT_DIFFS {
        return Err(SnapshotError::DiffCountLimitExceeded {
            count: diff_count,
            max: MAX_SNAPSHOT_DIFFS,
        });
    }
    let required = entity_count
        .checked_mul(60)
        .and_then(|e| diff_count.checked_mul(28).and_then(|d| e.checked_add(d)))
        .ok_or(SnapshotError::BufferTooShort)?;
    if r.remaining() < required {
        return Err(SnapshotError::BufferTooShort);
    }

    let mut entities = Vec::with_capacity(entity_count);
    for _ in 0..entity_count {
        let entity_id = r.read_u64()?;
        let owner_shard = ShardId(r.read_u32()?);
        let authority_epoch = r.read_u64()?;
        let position = [
            r.read_finite_f32()?,
            r.read_finite_f32()?,
            r.read_finite_f32()?,
        ];
        let velocity = [
            r.read_finite_f32()?,
            r.read_finite_f32()?,
            r.read_finite_f32()?,
        ];
        let vitals_milli = [r.read_i32()?, r.read_i32()?, r.read_i32()?, r.read_i32()?];
        entities.push(LivingEntitySnapshot {
            entity_id,
            owner_shard,
            authority_epoch,
            position,
            velocity,
            vitals_milli,
            state_flags: 0,
        });
    }

    let mut sparse_diffs = Vec::with_capacity(diff_count);
    for _ in 0..diff_count {
        sparse_diffs.push(SparseDiffEntry {
            tick: r.read_u64()?,
            region_id: r.read_u32()?,
            key_hash: r.read_u64()?,
            delta_value: r.read_i64()?,
        });
    }

    if r.remaining() != 0 {
        return Err(SnapshotError::TrailingBytes(r.remaining()));
    }

    entities.sort_by_key(|e| e.entity_id);
    sparse_diffs.sort_by_key(|d| (d.tick, d.region_id, d.key_hash, d.delta_value));

    Ok(LivingWorldWireSnapshot {
        schema_version: SaveSchemaVersion::V3,
        base_tick: 0,
        snapshot_tick,
        world_seed,
        entities,
        sparse_diffs,
    })
}

// ============================================================================
// Internal Helpers: FNV-1a, PackBits RLE Compression, Safe ByteReader
// ============================================================================

#[inline]
fn vec3_is_finite(v: [f32; 3]) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}

#[inline]
fn canonical_f32_bits(v: f32) -> u32 {
    if v == 0.0 {
        0.0f32.to_bits()
    } else {
        v.to_bits()
    }
}

#[inline]
fn fnv1a_update(hash: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *hash ^= u64::from(b);
        *hash = hash.wrapping_mul(FNV1A_PRIME);
    }
}

/// Deterministic PackBits-style RLE compressor:
/// - Control byte `0x00..=0x7F`: literal run of `(ctrl + 1)` bytes follow.
/// - Control byte `0x80..=0xFF`: repeat run of `(ctrl - 0x80 + 3)` copies of the next byte.
fn rle_compress(input: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(input.len());
    let mut i = 0;
    while i < input.len() {
        // Count run of identical bytes starting at `i`.
        let b = input[i];
        let mut run = 1usize;
        while i + run < input.len() && input[i + run] == b && run < 130 {
            run += 1;
        }
        if run >= 3 {
            out.push(0x80u8 + (run - 3) as u8);
            out.push(b);
            i += run;
        } else {
            // Accumulate literal run until a >=3 repeat run or 128 literals.
            let lit_start = i;
            let mut lit_len = 0usize;
            while i < input.len() && lit_len < 128 {
                if i + 2 < input.len() && input[i] == input[i + 1] && input[i] == input[i + 2] {
                    break;
                }
                i += 1;
                lit_len += 1;
            }
            out.push((lit_len - 1) as u8);
            out.extend_from_slice(&input[lit_start..lit_start + lit_len]);
        }
    }
    out
}

/// Zero-panic PackBits-style RLE decompressor bounded by `expected_len`.
fn rle_decompress(input: &[u8], expected_len: usize) -> Result<Vec<u8>, SnapshotError> {
    // PackBits repeat tokens emit at most 130 bytes per 2 input bytes (65x max expansion).
    if expected_len > input.len().saturating_mul(65) {
        return Err(SnapshotError::CorruptedCompressedStream);
    }
    let mut out = Vec::with_capacity(expected_len);
    let mut i = 0usize;

    while i < input.len() {
        let ctrl = input[i];
        i += 1;
        if ctrl < 0x80 {
            let count = usize::from(ctrl) + 1;
            if i + count > input.len() || out.len() + count > expected_len {
                return Err(SnapshotError::CorruptedCompressedStream);
            }
            out.extend_from_slice(&input[i..i + count]);
            i += count;
        } else {
            let count = usize::from(ctrl - 0x80) + 3;
            if i >= input.len() || out.len() + count > expected_len {
                return Err(SnapshotError::CorruptedCompressedStream);
            }
            let val = input[i];
            i += 1;
            out.resize(out.len() + count, val);
        }
    }

    if out.len() != expected_len {
        return Err(SnapshotError::CorruptedCompressedStream);
    }
    Ok(out)
}

struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    const fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn take<const N: usize>(&mut self) -> Result<[u8; N], SnapshotError> {
        if self.remaining() < N {
            return Err(SnapshotError::BufferTooShort);
        }
        let mut buf = [0u8; N];
        buf.copy_from_slice(&self.data[self.pos..self.pos + N]);
        self.pos += N;
        Ok(buf)
    }

    fn read_u32(&mut self) -> Result<u32, SnapshotError> {
        Ok(u32::from_le_bytes(self.take::<4>()?))
    }

    fn read_i32(&mut self) -> Result<i32, SnapshotError> {
        Ok(i32::from_le_bytes(self.take::<4>()?))
    }

    fn read_u64(&mut self) -> Result<u64, SnapshotError> {
        Ok(u64::from_le_bytes(self.take::<8>()?))
    }

    fn read_i64(&mut self) -> Result<i64, SnapshotError> {
        Ok(i64::from_le_bytes(self.take::<8>()?))
    }

    fn read_finite_f32(&mut self) -> Result<f32, SnapshotError> {
        let v = f32::from_le_bytes(self.take::<4>()?);
        if v.is_finite() {
            Ok(v)
        } else {
            Err(SnapshotError::NonFiniteFloat)
        }
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn two_shard_router(margin_m: f32) -> ShardAuthorityRouter {
        ShardAuthorityRouter::new_grid(2, 1, 100.0, 100.0, 0.0, 0.0, margin_m)
            .expect("valid 2x1 shard grid")
    }

    #[test]
    fn hysteresis_ghost_mirroring_before_border_crossing() {
        // Shard 0: [0, 100) x [0, 100), Shard 1: [100, 200) x [0, 100), margin = 10 m.
        let mut router = two_shard_router(10.0);

        let spawned = router
            .register_entity(42, [50.0, 1.0, 50.0], [5.0, 0.0, 0.0], 1)
            .expect("spawn inside shard 0 core");
        assert_eq!(spawned.owner_shard, ShardId(0));
        assert_eq!(spawned.phase, HandoffPhase::Owned);
        assert_eq!(spawned.target_shard, None);
        assert!(router.ghost_mirror(ShardId(1), 42).is_none());

        // Advance to x = 92.0 (still inside shard 0, but within 10 m of shard 1's border).
        let mirrored = router
            .submit_authoritative_update(42, ShardId(0), 1, 2, [92.0, 1.0, 50.0], [5.0, 0.0, 0.0])
            .expect("enter ghost hysteresis zone");
        assert_eq!(mirrored.owner_shard, ShardId(0));
        assert_eq!(mirrored.phase, HandoffPhase::GhostMirroring);
        assert_eq!(mirrored.target_shard, Some(ShardId(1)));
        assert_eq!(mirrored.authority_epoch, 1);

        // Shard 1 must hold a warm live ghost mirror BEFORE the entity crosses x = 100.
        let ghost = router
            .ghost_mirror(ShardId(1), 42)
            .expect("shard 1 must mirror entity before crossing");
        assert_eq!(ghost.position, [92.0, 1.0, 50.0]);
        assert_eq!(ghost.velocity, [5.0, 0.0, 0.0]);

        // Retreat back into shard 0 core -> ghost mirror drops cleanly.
        let retreated = router
            .submit_authoritative_update(42, ShardId(0), 1, 3, [85.0, 1.0, 50.0], [-5.0, 0.0, 0.0])
            .expect("retreat to core");
        assert_eq!(retreated.phase, HandoffPhase::Owned);
        assert_eq!(retreated.target_shard, None);
        assert!(router.ghost_mirror(ShardId(1), 42).is_none());
    }

    #[test]
    fn seamless_authority_handoff_within_one_tick_zero_discontinuity() {
        let mut router = two_shard_router(12.0);
        router
            .register_entity(7, [80.0, 2.5, 40.0], [10.0, 0.0, -1.5], 10)
            .expect("spawn entity");

        // Tick 11: enter ghost zone before border.
        let s11 = router
            .submit_authoritative_update(7, ShardId(0), 1, 11, [94.0, 2.5, 38.5], [10.0, 0.0, -1.5])
            .expect("enter ghost zone");
        assert_eq!(s11.phase, HandoffPhase::GhostMirroring);

        // Tick 12: cross border x = 100.0 -> CommitPending.
        let cross_pos = [101.25, 2.5, 37.0];
        let cross_vel = [10.0, 0.0, -1.5];
        let s12 = router
            .submit_authoritative_update(7, ShardId(0), 1, 12, cross_pos, cross_vel)
            .expect("cross border");
        assert_eq!(s12.phase, HandoffPhase::CommitPending);
        assert_eq!(s12.target_shard, Some(ShardId(1)));

        // Commit on tick 12 (0-tick latency) or tick 13 (1-tick latency); verify <= 1 tick.
        let receipts = router.commit_pending_handoffs(13);
        assert_eq!(receipts.len(), 1);
        let receipt = receipts[0];
        assert_eq!(receipt.entity_id, 7);
        assert_eq!(receipt.from_shard, ShardId(0));
        assert_eq!(receipt.to_shard, ShardId(1));
        assert_eq!(receipt.previous_epoch, 1);
        assert_eq!(receipt.new_epoch, 2);
        assert!(
            receipt.handoff_latency_ticks <= 1,
            "handoff must complete in <= 1 tick"
        );
        // Zero rubber-banding / position or velocity discontinuity.
        assert_eq!(receipt.position, cross_pos);
        assert_eq!(receipt.velocity, cross_vel);

        let after = router.entity_state(7).expect("entity exists");
        assert_eq!(after.owner_shard, ShardId(1));
        assert_eq!(after.phase, HandoffPhase::Transferred);
        assert_eq!(after.authority_epoch, 2);
        assert_eq!(after.position, cross_pos);
        assert_eq!(after.velocity, cross_vel);
        assert_eq!(router.owned_entities(ShardId(0)).len(), 0);
        assert_eq!(router.owned_entities(ShardId(1)).len(), 1);
    }

    #[test]
    fn stale_fencing_token_rejects_split_brain_dual_ownership() {
        let mut router = two_shard_router(10.0);
        router
            .register_entity(99, [95.0, 0.0, 50.0], [8.0, 0.0, 0.0], 1)
            .expect("spawn");

        // Cross into shard 1 and commit -> epoch increments 1 -> 2.
        router
            .submit_authoritative_update(99, ShardId(0), 1, 2, [102.0, 0.0, 50.0], [8.0, 0.0, 0.0])
            .expect("cross border");
        let receipts = router.commit_pending_handoffs(2);
        assert_eq!(receipts.len(), 1);
        assert_eq!(receipts[0].new_epoch, 2);

        // Stale shard 0 tries to write using old epoch 1 -> rejected as split-brain!
        let stale_err = router
            .submit_authoritative_update(99, ShardId(0), 1, 3, [99.0, 0.0, 50.0], [-1.0, 0.0, 0.0])
            .expect_err("stale epoch must be rejected");
        assert_eq!(
            stale_err,
            ShardError::StaleAuthorityEpoch {
                entity_id: 99,
                expected_epoch: 2,
                received_epoch: 1,
            }
        );

        // Even if shard 0 spoofs epoch 2, unauthorized owner check rejects it!
        let spoof_err = router
            .submit_authoritative_update(99, ShardId(0), 2, 3, [99.0, 0.0, 50.0], [-1.0, 0.0, 0.0])
            .expect_err("non-owner shard must be rejected");
        assert_eq!(
            spoof_err,
            ShardError::UnauthorizedShard {
                entity_id: 99,
                expected_owner: ShardId(1),
                received_shard: ShardId(0),
            }
        );

        // New authoritative owner (shard 1, epoch 2) succeeds cleanly.
        let ok = router
            .submit_authoritative_update(99, ShardId(1), 2, 3, [115.0, 0.0, 50.0], [8.0, 0.0, 0.0])
            .expect("new owner with current epoch succeeds");
        assert_eq!(ok.owner_shard, ShardId(1));
        assert_eq!(ok.phase, HandoffPhase::Owned);
        assert_eq!(ok.position, [115.0, 0.0, 50.0]);
    }

    #[test]
    fn late_join_delta_catch_up_matches_server_digest_parity() {
        let seed = 0x5EED_CAFE_1234_5678;
        let initial_entities = vec![
            LivingEntitySnapshot {
                entity_id: 1,
                owner_shard: ShardId(0),
                authority_epoch: 1,
                position: [10.0, 0.0, 20.0],
                velocity: [1.0, 0.0, 0.0],
                vitals_milli: [1000, 950, 900, 850],
                state_flags: 0x01,
            },
            LivingEntitySnapshot {
                entity_id: 2,
                owner_shard: ShardId(1),
                authority_epoch: 1,
                position: [120.0, 0.0, 45.0],
                velocity: [0.0, 0.0, -2.0],
                vitals_milli: [1000, 1000, 1000, 1000],
                state_flags: 0x02,
            },
        ];
        let initial_diffs = vec![SparseDiffEntry {
            tick: 5,
            region_id: 1,
            key_hash: 0xAAAA_0001,
            delta_value: 25,
        }];

        // Client joins with baseline snapshot at tick 10.
        let mut late_client = LivingWorldWireSnapshot {
            schema_version: SaveSchemaVersion::V3,
            base_tick: 0,
            snapshot_tick: 10,
            world_seed: seed,
            entities: initial_entities,
            sparse_diffs: initial_diffs.clone(),
        };

        // Server advances to tick 25: entity 1 moves & changes shard, entity 3 spawns, new diffs log.
        let server_entities = vec![
            LivingEntitySnapshot {
                entity_id: 1,
                owner_shard: ShardId(1),
                authority_epoch: 2,
                position: [105.0, 0.0, 20.0],
                velocity: [1.0, 0.0, 0.0],
                vitals_milli: [980, 910, 880, 850],
                state_flags: 0x05,
            },
            LivingEntitySnapshot {
                entity_id: 2,
                owner_shard: ShardId(1),
                authority_epoch: 1,
                position: [120.0, 0.0, 45.0],
                velocity: [0.0, 0.0, -2.0],
                vitals_milli: [1000, 1000, 1000, 1000],
                state_flags: 0x02,
            },
            LivingEntitySnapshot {
                entity_id: 3,
                owner_shard: ShardId(0),
                authority_epoch: 1,
                position: [32.0, 0.0, 12.0],
                velocity: [0.0, 0.0, 0.0],
                vitals_milli: [1000, 1000, 1000, 1000],
                state_flags: 0x10,
            },
        ];
        let mut all_diffs = initial_diffs;
        all_diffs.push(SparseDiffEntry {
            tick: 14,
            region_id: 2,
            key_hash: 0xBBBB_0002,
            delta_value: -12,
        });
        all_diffs.push(SparseDiffEntry {
            tick: 22,
            region_id: 1,
            key_hash: 0xCCCC_0003,
            delta_value: 400,
        });

        let server_full = LivingWorldWireSnapshot {
            schema_version: SaveSchemaVersion::V3,
            base_tick: 0,
            snapshot_tick: 25,
            world_seed: seed,
            entities: server_entities.clone(),
            sparse_diffs: all_diffs.clone(),
        };

        // Server builds delta (10 -> 25), compresses to wire bytes, transmits to late-joining client.
        let delta = LivingWorldWireSnapshot::build_late_join_delta(
            10,
            25,
            seed,
            vec![server_entities[0].clone(), server_entities[2].clone()],
            &all_diffs,
        );
        let wire_bytes = delta.encode_wire_packet().expect("encode wire delta");
        let decoded_delta =
            LivingWorldWireSnapshot::decode_wire_packet(&wire_bytes).expect("decode wire delta");
        assert_eq!(decoded_delta.sparse_diffs.len(), 2);

        late_client
            .apply_delta(&decoded_delta)
            .expect("apply late-join delta");

        // Bit-exact digest parity between server and caught-up late-join client.
        assert_eq!(late_client.snapshot_tick, server_full.snapshot_tick);
        assert_eq!(late_client.state_digest(), server_full.state_digest());
        assert_eq!(late_client.entities, server_full.entities);
        assert_eq!(late_client.sparse_diffs, server_full.sparse_diffs);
    }

    #[test]
    fn save_migration_v1_to_v3_preserves_all_data_without_loss() {
        let v1_entities = vec![
            LegacySaveEntityV1 {
                entity_id: 101,
                owner_shard: ShardId(0),
                position: [12.5, 1.0, -4.25],
                velocity: [0.5, 0.0, 2.0],
                health_milli: 775,
            },
            LegacySaveEntityV1 {
                entity_id: 202,
                owner_shard: ShardId(3),
                position: [250.0, 4.0, 18.0],
                velocity: [-3.0, 0.25, 0.0],
                health_milli: 1000,
            },
        ];

        let v1_bytes = encode_save_payload_v1(4200, 0xDEAD_BEEF_F00D_1234, &v1_entities)
            .expect("encode v1 save");

        let (migrated, report) =
            migrate_save_payload_with_report(&v1_bytes).expect("migrate v1 -> v2 -> v3");

        assert_eq!(report.source_version, SaveSchemaVersion::V1);
        assert_eq!(report.target_version, SaveSchemaVersion::V3);
        assert_eq!(report.steps_applied, 2);
        assert_eq!(report.entities_migrated, 2);
        assert_eq!(report.diffs_migrated, 0);

        assert_eq!(migrated.schema_version, SaveSchemaVersion::V3);
        assert_eq!(migrated.snapshot_tick, 4200);
        assert_eq!(migrated.world_seed, 0xDEAD_BEEF_F00D_1234);
        assert_eq!(migrated.entities.len(), 2);

        assert_eq!(migrated.entities[0].entity_id, 101);
        assert_eq!(migrated.entities[0].owner_shard, ShardId(0));
        assert_eq!(migrated.entities[0].authority_epoch, 1);
        assert_eq!(migrated.entities[0].position, [12.5, 1.0, -4.25]);
        assert_eq!(migrated.entities[0].velocity, [0.5, 0.0, 2.0]);
        assert_eq!(
            migrated.entities[0].vitals_milli,
            [
                775,
                DEFAULT_MIGRATED_VITAL_MILLI,
                DEFAULT_MIGRATED_VITAL_MILLI,
                DEFAULT_MIGRATED_VITAL_MILLI
            ]
        );
        assert_eq!(migrated.entities[0].state_flags, 0);

        // Re-encoding migrated V3 save and running migrate_save_payload is idempotent (0 steps).
        let v3_bytes = migrated.encode_save_payload().expect("encode v3 save");
        let (reloaded, v3_report) =
            migrate_save_payload_with_report(&v3_bytes).expect("reload v3 save");
        assert_eq!(v3_report.steps_applied, 0);
        assert_eq!(reloaded.state_digest(), migrated.state_digest());
    }

    #[test]
    fn corrupted_wire_packet_and_hostile_save_payloads_are_rejected() {
        let snap = LivingWorldWireSnapshot {
            schema_version: SaveSchemaVersion::V3,
            base_tick: 0,
            snapshot_tick: 50,
            world_seed: 99,
            entities: vec![LivingEntitySnapshot {
                entity_id: 1,
                owner_shard: ShardId(0),
                authority_epoch: 1,
                position: [0.0, 0.0, 0.0],
                velocity: [0.0, 0.0, 0.0],
                vitals_milli: [1000, 1000, 1000, 1000],
                state_flags: 0,
            }],
            sparse_diffs: vec![],
        };

        // 1. Single bit-flip in compressed wire packet payload triggers FNV-1a mismatch.
        let mut wire = snap.encode_wire_packet().expect("encode wire");
        let last = wire.len() - 1;
        wire[last] ^= 0x01;
        assert!(matches!(
            LivingWorldWireSnapshot::decode_wire_packet(&wire),
            Err(SnapshotError::ChecksumMismatch { .. })
        ));

        // 2. Truncated wire packet rejected cleanly without panic.
        assert_eq!(
            LivingWorldWireSnapshot::decode_wire_packet(&wire[..10]),
            Err(SnapshotError::BufferTooShort)
        );

        // 3. Zip-bomb header declaring uncompressed size > MAX_UNCOMPRESSED_SNAPSHOT_BYTES rejected.
        let mut bomb = snap.encode_wire_packet().expect("encode wire");
        let huge = (MAX_UNCOMPRESSED_SNAPSHOT_BYTES as u32) + 1;
        bomb[8..12].copy_from_slice(&huge.to_le_bytes());
        assert!(matches!(
            LivingWorldWireSnapshot::decode_wire_packet(&bomb),
            Err(SnapshotError::DecompressedSizeLimitExceeded { .. })
        ));

        // 4. Hostile save payload with unknown schema version 99 rejected.
        let mut bad_save = snap.encode_save_payload().expect("encode save");
        bad_save[4..6].copy_from_slice(&99u16.to_le_bytes());
        assert_eq!(
            migrate_save_payload(&bad_save),
            Err(SnapshotError::UnsupportedSchemaVersion(99))
        );

        // 5. Corrupted save payload checksum rejected.
        let mut flipped_save = snap.encode_save_payload().expect("encode save");
        let tail = flipped_save.len() - 1;
        flipped_save[tail] ^= 0x80;
        assert!(matches!(
            migrate_save_payload(&flipped_save),
            Err(SnapshotError::ChecksumMismatch { .. })
        ));
    }

    #[test]
    fn v2_to_v3_migration_preserves_epochs_and_sparse_diffs() {
        let v2_entities = vec![LivingEntitySnapshot {
            entity_id: 55,
            owner_shard: ShardId(2),
            authority_epoch: 9,
            position: [15.0, 2.0, 30.0],
            velocity: [0.0, 1.0, 0.0],
            vitals_milli: [900, 800, 700, 600],
            state_flags: 0xDEAD, // ignored in V2 encoding, resets to 0 on V2 -> V3 migration
        }];
        let v2_diffs = vec![SparseDiffEntry {
            tick: 120,
            region_id: 4,
            key_hash: 0x1122_3344_5566_7788,
            delta_value: -50,
        }];

        let v2_bytes =
            encode_save_payload_v2(200, 777, &v2_entities, &v2_diffs).expect("encode v2 save");
        let (migrated, report) =
            migrate_save_payload_with_report(&v2_bytes).expect("migrate v2 -> v3");

        assert_eq!(report.source_version, SaveSchemaVersion::V2);
        assert_eq!(report.steps_applied, 1);
        assert_eq!(migrated.entities[0].authority_epoch, 9);
        assert_eq!(migrated.entities[0].vitals_milli, [900, 800, 700, 600]);
        assert_eq!(migrated.entities[0].state_flags, 0);
        assert_eq!(migrated.sparse_diffs, v2_diffs);
    }

    #[test]
    fn rle_decompress_rejects_impossible_expansion_without_large_allocation() {
        assert_eq!(
            rle_decompress(&[], MAX_UNCOMPRESSED_SNAPSHOT_BYTES),
            Err(SnapshotError::CorruptedCompressedStream)
        );
        assert_eq!(
            rle_decompress(&[0xFF, 0x00], 131),
            Err(SnapshotError::CorruptedCompressedStream)
        );
    }
}
