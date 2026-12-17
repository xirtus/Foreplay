//! Localized Spatial-Bubble Rollback (`foreplay-core::spatial_bubble_rollback`).
//!
//! Partitions large multiplayer worlds (1,000+ players) into 64 m × 64 m spatial bubbles
//! and maintains an independent ring buffer of deterministic snapshots **per active bubble**.
//! When a late remote input triggers a rollback in one firefight bubble, only that bubble is
//! rewound and re-simulated while all other world bubbles remain completely untouched.
//!
//! Licensed under `MPL-2.0`.

use std::collections::{BTreeMap, VecDeque};
use std::time::Instant;

use bevy_math::Vec3;

use crate::rollback::DeterministicStateHasher;

/// Edge length of a single spatial rollback bubble cell in meters (`64 m × 64 m`).
pub const BUBBLE_CELL_METERS: f32 = 64.0;

/// Default number of historic tick snapshots retained per bubble ring buffer.
pub const DEFAULT_BUBBLE_HISTORY_CAPACITY: usize = 64;

/// Actor flag bit 0: actor fired a weapon during the current tick.
pub const ACTOR_FLAG_FIRING: u32 = 1 << 0;

/// Actor flag bit 1: actor reached `0` HP and is downed.
pub const ACTOR_FLAG_DOWNED: u32 = 1 << 1;

/// Discrete 2D horizontal coordinate identifying a `64 m × 64 m` spatial rollback bubble.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BubbleCoord {
    pub x: i32,
    pub z: i32,
}

impl BubbleCoord {
    /// Constructs a bubble coordinate directly from cell indices.
    #[inline]
    #[must_use]
    pub const fn new(x: i32, z: i32) -> Self {
        Self { x, z }
    }

    /// Maps a 3D world position onto its containing `64 m × 64 m` spatial bubble.
    ///
    /// Non-finite coordinates are canonicalized to `0` so hostile inputs never produce UB.
    #[inline]
    #[must_use]
    pub fn from_world_pos(pos: Vec3) -> Self {
        let cx = if pos.x.is_finite() {
            (pos.x / BUBBLE_CELL_METERS).floor() as i32
        } else {
            0
        };
        let cz = if pos.z.is_finite() {
            (pos.z / BUBBLE_CELL_METERS).floor() as i32
        } else {
            0
        };
        Self { x: cx, z: cz }
    }
}

/// Deterministic actor state stored inside a spatial rollback bubble.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BubbleActorState {
    pub id: u32,
    pub position: Vec3,
    pub velocity: Vec3,
    pub hp: i32,
    pub flags: u32,
}

/// Per-tick player/actor input command applied during bubble simulation or re-simulation.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BubbleInput {
    pub actor_id: u32,
    pub move_dir: Vec3,
    pub fire: bool,
}

/// Deterministic snapshot of a single spatial bubble at a specific simulation tick.
#[derive(Clone, Debug, PartialEq)]
pub struct SpatialBubbleSnapshot {
    pub bubble: BubbleCoord,
    pub tick: u64,
    pub actors: Vec<BubbleActorState>,
    pub state_hash: u64,
}

/// Telemetry receipt returned by [`SpatialBubbleRollbackManager::rollback_and_resimulate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BubbleRollbackReceipt {
    pub bubble: BubbleCoord,
    pub ticks_resimulated: u64,
    pub actors_resimulated: usize,
    pub untouched_bubbles: usize,
    pub elapsed_us: u64,
    pub final_state_hash: u64,
}

/// Computes a bit-exact FNV-1a 64-bit state hash for a bubble's actors at `tick`.
#[must_use]
pub fn hash_bubble_state(bubble: BubbleCoord, tick: u64, actors: &[BubbleActorState]) -> u64 {
    let mut hasher = DeterministicStateHasher::new();
    hasher.write_u64(bubble.x as i64 as u64);
    hasher.write_u64(bubble.z as i64 as u64);
    hasher.write_u64(tick);
    hasher.write_u64(actors.len() as u64);

    for actor in actors {
        hasher.write_u64(u64::from(actor.id));
        hasher.write_f64(f64::from(actor.position.x));
        hasher.write_f64(f64::from(actor.position.y));
        hasher.write_f64(f64::from(actor.position.z));
        hasher.write_f64(f64::from(actor.velocity.x));
        hasher.write_f64(f64::from(actor.velocity.y));
        hasher.write_f64(f64::from(actor.velocity.z));
        hasher.write_u64(actor.hp as i64 as u64);
        hasher.write_u64(u64::from(actor.flags));
    }

    hasher.finish()
}

/// Deterministic single-tick simulation kernel for one spatial bubble.
///
/// Actors must be sorted by `id` prior to calling this function so all interactions
/// (movement integration and firefight hit resolution) are bit-exact across server and clients.
fn simulate_bubble_tick(actors: &mut [BubbleActorState], inputs: &[BubbleInput], dt: f32) {
    const MOVE_SPEED: f32 = 8.0;
    const VELOCITY_DAMPING: f32 = 0.85;
    const FIRE_RANGE_SQ: f32 = 24.0 * 24.0;
    const FIRE_DAMAGE: i32 = 10;

    let safe_dt = if dt.is_finite() && dt > 0.0 { dt } else { 0.0 };

    // Pass 1: integrate movement and record which actors fired this tick.
    let mut shooters: Vec<usize> = Vec::new();
    for (idx, actor) in actors.iter_mut().enumerate() {
        let input = inputs.iter().find(|inp| inp.actor_id == actor.id);

        if actor.hp <= 0 {
            actor.hp = 0;
            actor.velocity = Vec3::ZERO;
            actor.flags = (actor.flags & !ACTOR_FLAG_FIRING) | ACTOR_FLAG_DOWNED;
            continue;
        }

        if let Some(inp) = input {
            let dir = if inp.move_dir.is_finite() {
                let len_sq = inp.move_dir.length_squared();
                if len_sq > 1e-8 {
                    inp.move_dir / len_sq.sqrt()
                } else {
                    Vec3::ZERO
                }
            } else {
                Vec3::ZERO
            };

            actor.velocity = dir * MOVE_SPEED;
            if inp.fire {
                actor.flags |= ACTOR_FLAG_FIRING;
                shooters.push(idx);
            } else {
                actor.flags &= !ACTOR_FLAG_FIRING;
            }
        } else {
            actor.velocity *= VELOCITY_DAMPING;
            actor.flags &= !ACTOR_FLAG_FIRING;
        }

        actor.position += actor.velocity * safe_dt;
    }

    // Pass 2: deterministic firefight hit resolution in sorted actor-id order.
    for shooter_idx in shooters {
        let shooter_pos = actors[shooter_idx].position;
        let mut best_target: Option<(usize, f32)> = None;

        for (target_idx, target) in actors.iter().enumerate() {
            if target_idx == shooter_idx || target.hp <= 0 {
                continue;
            }
            let dist_sq = shooter_pos.distance_squared(target.position);
            if dist_sq <= FIRE_RANGE_SQ {
                let is_better = match best_target {
                    None => true,
                    Some((prev_idx, prev_dist_sq)) => {
                        dist_sq < prev_dist_sq
                            || (dist_sq == prev_dist_sq
                                && target.id < actors[prev_idx].id)
                    }
                };
                if is_better {
                    best_target = Some((target_idx, dist_sq));
                }
            }
        }

        if let Some((target_idx, _)) = best_target {
            let target = &mut actors[target_idx];
            target.hp = (target.hp - FIRE_DAMAGE).max(0);
            if target.hp == 0 {
                target.flags |= ACTOR_FLAG_DOWNED;
            }
        }
    }
}

/// Internal per-bubble state and bounded snapshot ring buffer.
#[derive(Clone, Debug)]
struct BubbleLedger {
    current_tick: u64,
    actors: Vec<BubbleActorState>,
    snapshots: VecDeque<SpatialBubbleSnapshot>,
    input_history: BTreeMap<u64, Vec<BubbleInput>>,
}

impl BubbleLedger {
    fn new(bubble: BubbleCoord, mut actors: Vec<BubbleActorState>) -> Self {
        actors.sort_by_key(|a| a.id);
        let state_hash = hash_bubble_state(bubble, 0, &actors);
        let mut snapshots = VecDeque::new();
        snapshots.push_back(SpatialBubbleSnapshot {
            bubble,
            tick: 0,
            actors: actors.clone(),
            state_hash,
        });
        Self {
            current_tick: 0,
            actors,
            snapshots,
            input_history: BTreeMap::new(),
        }
    }

    fn push_snapshot(&mut self, snapshot: SpatialBubbleSnapshot, max_history: usize) {
        self.snapshots.push_back(snapshot);
        while self.snapshots.len() > max_history {
            self.snapshots.pop_front();
        }
    }

    fn record_inputs(&mut self, tick: u64, inputs: Vec<BubbleInput>, max_history: usize) {
        self.input_history.insert(tick, inputs);
        while self.input_history.len() > max_history {
            if let Some(oldest) = self.input_history.keys().next().copied() {
                self.input_history.remove(&oldest);
            } else {
                break;
            }
        }
    }
}

/// Manages localized rollback snapshot ring buffers per active `64 m × 64 m` spatial bubble.
///
/// Stepping or rolling back one bubble never snapshots, mutates, or touches any other bubble
/// in the world.
#[derive(Clone, Debug)]
pub struct SpatialBubbleRollbackManager {
    bubbles: BTreeMap<BubbleCoord, BubbleLedger>,
    max_history: usize,
}

impl Default for SpatialBubbleRollbackManager {
    fn default() -> Self {
        Self::new(DEFAULT_BUBBLE_HISTORY_CAPACITY)
    }
}

impl SpatialBubbleRollbackManager {
    /// Creates a new rollback manager with a bounded per-bubble snapshot ring buffer capacity.
    #[must_use]
    pub fn new(max_history: usize) -> Self {
        Self {
            bubbles: BTreeMap::new(),
            max_history: max_history.max(2),
        }
    }

    /// Maximum number of snapshots retained per active bubble.
    #[inline]
    #[must_use]
    pub const fn max_history(&self) -> usize {
        self.max_history
    }

    /// Number of currently active spatial bubbles tracked by this manager.
    #[inline]
    #[must_use]
    pub fn bubble_count(&self) -> usize {
        self.bubbles.len()
    }

    /// Registers a bubble with an initial set of actors at tick `0` and returns its initial hash.
    pub fn register_bubble(
        &mut self,
        bubble: BubbleCoord,
        actors: Vec<BubbleActorState>,
    ) -> u64 {
        let ledger = BubbleLedger::new(bubble, actors);
        let hash = ledger.snapshots.back().map_or(0, |s| s.state_hash);
        self.bubbles.insert(bubble, ledger);
        hash
    }

    /// Spawns or updates an actor into the spatial bubble corresponding to `actor.position`.
    ///
    /// Updates the bubble's latest snapshot in place at its current tick.
    pub fn spawn_actor(&mut self, actor: BubbleActorState) -> BubbleCoord {
        let bubble = BubbleCoord::from_world_pos(actor.position);
        let ledger = self
            .bubbles
            .entry(bubble)
            .or_insert_with(|| BubbleLedger::new(bubble, Vec::new()));

        if let Some(existing) = ledger.actors.iter_mut().find(|a| a.id == actor.id) {
            *existing = actor;
        } else {
            ledger.actors.push(actor);
            ledger.actors.sort_by_key(|a| a.id);
        }

        let tick = ledger.current_tick;
        let state_hash = hash_bubble_state(bubble, tick, &ledger.actors);
        let updated_snap = SpatialBubbleSnapshot {
            bubble,
            tick,
            actors: ledger.actors.clone(),
            state_hash,
        };
        if let Some(back) = ledger.snapshots.back_mut()
            && back.tick == tick
        {
            *back = updated_snap;
        } else {
            ledger.push_snapshot(updated_snap, self.max_history);
        }

        bubble
    }

    /// Returns the current simulation tick of `bubble`, if registered.
    #[inline]
    #[must_use]
    pub fn bubble_tick(&self, bubble: BubbleCoord) -> Option<u64> {
        self.bubbles.get(&bubble).map(|b| b.current_tick)
    }

    /// Returns the latest deterministic state hash of `bubble`, if registered.
    #[inline]
    #[must_use]
    pub fn bubble_state_hash(&self, bubble: BubbleCoord) -> Option<u64> {
        self.bubbles
            .get(&bubble)
            .and_then(|b| b.snapshots.back().map(|s| s.state_hash))
    }

    /// Returns the number of snapshots currently stored in `bubble`'s ring buffer.
    #[inline]
    #[must_use]
    pub fn bubble_snapshot_count(&self, bubble: BubbleCoord) -> usize {
        self.bubbles.get(&bubble).map_or(0, |b| b.snapshots.len())
    }

    /// Borrows the current sorted actor slice for `bubble`, if registered.
    #[inline]
    #[must_use]
    pub fn bubble_actors(&self, bubble: BubbleCoord) -> Option<&[BubbleActorState]> {
        self.bubbles.get(&bubble).map(|b| b.actors.as_slice())
    }

    /// Retrieves a stored snapshot for `bubble` at `tick`, if still within the ring buffer.
    #[must_use]
    pub fn snapshot_at(&self, bubble: BubbleCoord, tick: u64) -> Option<&SpatialBubbleSnapshot> {
        self.bubbles
            .get(&bubble)
            .and_then(|b| b.snapshots.iter().find(|s| s.tick == tick))
    }

    /// Deterministically advances a single spatial bubble by one tick and records its snapshot.
    ///
    /// No other bubble is stepped or snapshotted. Returns the new bit-exact `state_hash`.
    pub fn step_bubble(
        &mut self,
        bubble: BubbleCoord,
        inputs: &[BubbleInput],
        dt: f32,
    ) -> u64 {
        let max_history = self.max_history;
        let ledger = self
            .bubbles
            .entry(bubble)
            .or_insert_with(|| BubbleLedger::new(bubble, Vec::new()));

        simulate_bubble_tick(&mut ledger.actors, inputs, dt);
        ledger.current_tick += 1;
        let tick = ledger.current_tick;

        ledger.record_inputs(tick, inputs.to_vec(), max_history);
        let state_hash = hash_bubble_state(bubble, tick, &ledger.actors);
        ledger.push_snapshot(
            SpatialBubbleSnapshot {
                bubble,
                tick,
                actors: ledger.actors.clone(),
                state_hash,
            },
            max_history,
        );

        state_hash
    }

    /// Rewinds **only** `bubble` to `rewind_to_tick`, applies `corrected_inputs` for any
    /// overridden ticks (falling back to originally recorded inputs for non-overridden ticks),
    /// and deterministically re-simulates forward to the bubble's pre-rollback tick.
    pub fn rollback_and_resimulate(
        &mut self,
        bubble: BubbleCoord,
        rewind_to_tick: u64,
        corrected_inputs: &[(u64, Vec<BubbleInput>)],
        dt: f32,
    ) -> Result<BubbleRollbackReceipt, &'static str> {
        let start = Instant::now();
        let untouched_bubbles = self.bubbles.len().saturating_sub(1);
        let max_history = self.max_history;

        let ledger = self
            .bubbles
            .get_mut(&bubble)
            .ok_or("spatial bubble not found")?;

        let target_tick = ledger.current_tick;
        if rewind_to_tick > target_tick {
            return Err("rewind tick exceeds bubble current tick");
        }

        let snap_pos = ledger
            .snapshots
            .iter()
            .position(|s| s.tick == rewind_to_tick)
            .ok_or("snapshot for rewind tick not found in bubble ring buffer")?;

        let restored_actors = ledger.snapshots[snap_pos].actors.clone();
        let mut final_state_hash = ledger.snapshots[snap_pos].state_hash;

        // Purge invalidated future snapshots strictly after `rewind_to_tick`.
        ledger.snapshots.truncate(snap_pos + 1);
        ledger.actors = restored_actors;
        ledger.current_tick = rewind_to_tick;

        // Index corrected inputs by tick for O(log N) lookup during re-simulation.
        let mut overrides: BTreeMap<u64, &[BubbleInput]> = BTreeMap::new();
        for (tick, batch) in corrected_inputs {
            overrides.insert(*tick, batch.as_slice());
        }

        let mut ticks_resimulated = 0u64;
        for sim_tick in (rewind_to_tick + 1)..=target_tick {
            let tick_inputs: Vec<BubbleInput> = if let Some(&corrected) = overrides.get(&sim_tick) {
                let owned = corrected.to_vec();
                ledger.record_inputs(sim_tick, owned.clone(), max_history);
                owned
            } else {
                ledger
                    .input_history
                    .get(&sim_tick)
                    .cloned()
                    .unwrap_or_default()
            };

            simulate_bubble_tick(&mut ledger.actors, &tick_inputs, dt);
            ledger.current_tick = sim_tick;
            final_state_hash = hash_bubble_state(bubble, sim_tick, &ledger.actors);
            ledger.push_snapshot(
                SpatialBubbleSnapshot {
                    bubble,
                    tick: sim_tick,
                    actors: ledger.actors.clone(),
                    state_hash: final_state_hash,
                },
                max_history,
            );
            ticks_resimulated += 1;
        }

        Ok(BubbleRollbackReceipt {
            bubble,
            ticks_resimulated,
            actors_resimulated: ledger.actors.len(),
            untouched_bubbles,
            elapsed_us: start.elapsed().as_micros() as u64,
            final_state_hash,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bubble_coord_maps_world_positions_in_64m_cells() {
        assert_eq!(
            BubbleCoord::from_world_pos(Vec3::new(0.0, 10.0, 0.0)),
            BubbleCoord::new(0, 0)
        );
        assert_eq!(
            BubbleCoord::from_world_pos(Vec3::new(63.9, 0.0, 64.0)),
            BubbleCoord::new(0, 1)
        );
        assert_eq!(
            BubbleCoord::from_world_pos(Vec3::new(-0.1, 0.0, -64.1)),
            BubbleCoord::new(-1, -2)
        );
        assert_eq!(
            BubbleCoord::from_world_pos(Vec3::new(f32::NAN, 0.0, f32::INFINITY)),
            BubbleCoord::new(0, 0)
        );
    }

    #[test]
    fn firefight_16_player_bubble_rollback_8_ticks_bit_exact_convergence() {
        const DT: f32 = 0.015; // ~66.7 Hz -> 8 ticks = 120 ms RTT
        const FIREFIGHT_ACTORS: u32 = 16;
        const BACKGROUND_BUBBLES: i32 = 64; // 8x8 grid of unaffected world bubbles

        let mut server = SpatialBubbleRollbackManager::new(64);
        let mut client = SpatialBubbleRollbackManager::new(64);

        let firefight_bubble = BubbleCoord::new(0, 0);

        // 1. Spawn 16 players into the central firefight bubble (0, 0).
        for id in 0..FIREFIGHT_ACTORS {
            let angle = (id as f32) * std::f32::consts::TAU / (FIREFIGHT_ACTORS as f32);
            let actor = BubbleActorState {
                id,
                position: Vec3::new(32.0 + angle.cos() * 10.0, 0.0, 32.0 + angle.sin() * 10.0),
                velocity: Vec3::ZERO,
                hp: 100,
                flags: 0,
            };
            assert_eq!(server.spawn_actor(actor), firefight_bubble);
            assert_eq!(client.spawn_actor(actor), firefight_bubble);
        }

        // 2. Populate 64 other world bubbles (1..=8, 1..=8) with ambient actors.
        let mut background_coords = Vec::with_capacity(BACKGROUND_BUBBLES as usize);
        let mut next_id = 1_000u32;
        for gx in 1..=8 {
            for gz in 1..=8 {
                let coord = BubbleCoord::new(gx, gz);
                background_coords.push(coord);
                for local in 0..2u32 {
                    let actor = BubbleActorState {
                        id: next_id,
                        position: Vec3::new(
                            (gx as f32) * BUBBLE_CELL_METERS + 8.0 + (local as f32) * 4.0,
                            0.0,
                            (gz as f32) * BUBBLE_CELL_METERS + 8.0,
                        ),
                        velocity: Vec3::ZERO,
                        hp: 100,
                        flags: 0,
                    };
                    next_id += 1;
                    assert_eq!(server.spawn_actor(actor), coord);
                    assert_eq!(client.spawn_actor(actor), coord);
                }
            }
        }
        assert_eq!(client.bubble_count(), 65);
        assert_eq!(server.bubble_count(), 65);

        // Record pre-rollback state of all 64 background bubbles.
        let bg_before: Vec<(BubbleCoord, Option<u64>, usize, Option<u64>)> = background_coords
            .iter()
            .map(|&c| {
                (
                    c,
                    client.bubble_tick(c),
                    client.bubble_snapshot_count(c),
                    client.bubble_state_hash(c),
                )
            })
            .collect();

        // 3. Run 12 synchronized ticks (ticks 1..=12) on the firefight bubble.
        for tick in 1..=12u64 {
            let inputs: Vec<BubbleInput> = (0..FIREFIGHT_ACTORS)
                .map(|id| BubbleInput {
                    actor_id: id,
                    move_dir: Vec3::new(((id + tick as u32) % 3) as f32 - 1.0, 0.0, 1.0),
                    fire: (id + tick as u32).is_multiple_of(5),
                })
                .collect();
            let s_hash = server.step_bubble(firefight_bubble, &inputs, DT);
            let c_hash = client.step_bubble(firefight_bubble, &inputs, DT);
            assert_eq!(s_hash, c_hash, "synchronized tick {tick} must match");
        }

        // 4. Simulate 8 ticks (ticks 13..=20, 120 ms RTT) where remote players diverge.
        let mut authoritative_window: Vec<(u64, Vec<BubbleInput>)> = Vec::new();
        let mut server_final_hash = 0u64;
        let mut client_predicted_hash = 0u64;

        for tick in 13..=20u64 {
            let auth_inputs: Vec<BubbleInput> = (0..FIREFIGHT_ACTORS)
                .map(|id| BubbleInput {
                    actor_id: id,
                    move_dir: Vec3::new(
                        if (id + tick as u32).is_multiple_of(2) {
                            1.0
                        } else {
                            -1.0
                        },
                        0.0,
                        if id < 8 { -0.5 } else { 0.75 },
                    ),
                    fire: (id + tick as u32).is_multiple_of(3),
                })
                .collect();

            // Client only knows local player 0's true input; remote players 1..16 are mispredicted.
            let predicted_inputs: Vec<BubbleInput> = (0..FIREFIGHT_ACTORS)
                .map(|id| {
                    if id == 0 {
                        auth_inputs[0]
                    } else {
                        BubbleInput {
                            actor_id: id,
                            move_dir: Vec3::ZERO,
                            fire: false,
                        }
                    }
                })
                .collect();

            server_final_hash = server.step_bubble(firefight_bubble, &auth_inputs, DT);
            client_predicted_hash = client.step_bubble(firefight_bubble, &predicted_inputs, DT);
            authoritative_window.push((tick, auth_inputs));
        }

        assert_ne!(
            client_predicted_hash, server_final_hash,
            "client prediction must diverge before rollback correction"
        );

        // 5. Roll back ONLY the firefight bubble to tick 12 and re-simulate ticks 13..=20.
        let receipt = client
            .rollback_and_resimulate(firefight_bubble, 12, &authoritative_window, DT)
            .expect("rollback must succeed");

        assert_eq!(receipt.bubble, firefight_bubble);
        assert_eq!(receipt.ticks_resimulated, 8);
        assert_eq!(receipt.actors_resimulated, FIREFIGHT_ACTORS as usize);
        assert_eq!(receipt.untouched_bubbles, BACKGROUND_BUBBLES as usize);
        assert_eq!(
            receipt.final_state_hash, server_final_hash,
            "16-player firefight bubble must achieve 100% bit-exact state_hash convergence"
        );
        assert_eq!(
            client.bubble_state_hash(firefight_bubble),
            Some(server_final_hash)
        );
        assert_eq!(
            client.bubble_actors(firefight_bubble),
            server.bubble_actors(firefight_bubble)
        );

        // 6. Verify all 64 background bubbles were completely untouched.
        for (coord, tick_before, snaps_before, hash_before) in bg_before {
            assert_eq!(client.bubble_tick(coord), tick_before);
            assert_eq!(client.bubble_snapshot_count(coord), snaps_before);
            assert_eq!(client.bubble_state_hash(coord), hash_before);
        }
    }

    #[test]
    fn rollback_rejects_missing_bubble_and_invalid_ticks() {
        let mut mgr = SpatialBubbleRollbackManager::new(4);
        let missing = BubbleCoord::new(99, 99);
        assert!(mgr.rollback_and_resimulate(missing, 0, &[], 0.016).is_err());

        let b = BubbleCoord::new(0, 0);
        mgr.register_bubble(b, Vec::new());
        for _ in 0..6 {
            mgr.step_bubble(b, &[], 0.016);
        }
        // Future tick rejected
        assert!(mgr.rollback_and_resimulate(b, 99, &[], 0.016).is_err());
        // Evicted tick (ring capacity 4 retains ticks 3, 4, 5, 6) rejected
        assert!(mgr.rollback_and_resimulate(b, 1, &[], 0.016).is_err());
        // Valid retained tick succeeds
        let receipt = mgr.rollback_and_resimulate(b, 4, &[], 0.016).expect("valid");
        assert_eq!(receipt.ticks_resimulated, 2);
    }
}
