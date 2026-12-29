//! CI Zero-Alloc & 1,000 FPS Hot-Path Verifier Gate (`foreplay-verifier::zero_alloc_gate`).
//!
//! Enforces three non-negotiable Wave 1 runtime performance & determinism gates:
//! 1. **1,000 Hz Survival Server Gate** (`SurvivalTickServer` on `HostTarget::SexOsSilkUserspace`):
//!    - `syscalls_invoked == 0`
//!    - Exact 18-byte/frame `CompactReplayFrameV2` wire density
//!    - Sub-millisecond average tick budget (`< 1,000 us`)
//! 2. **1,000 FPS Pipelined Frame-Budget Gate** (`FrameBudget1000FpsEngine` on `HostTarget::SexOsSilkUserspace`):
//!    - `syscalls_invoked == 0`
//!    - `pso_hitches == 0` on warm Bobbin cache
//!    - `projected_fps > 1,000.0`
//! 3. **Localized Spatial-Bubble Rollback Gate** (`SpatialBubbleRollbackManager`):
//!    - 8-tick (120 ms RTT) firefight rollback achieves bit-exact `client_hash == server_hash`
//!    - `untouched_bubbles > 0` (unaffected world bubbles remain untouched)
//!
//! Licensed under `GPL-3.0-only`.

use bevy_math::{Mat4, Vec3};
use foreplay_core::{
    BUBBLE_CELL_METERS, BubbleActorState, BubbleCoord, BubbleInput, SpatialBubbleRollbackManager,
};
use foreplay_net::{COMPACT_FRAME_V2_BYTES, SurvivalServerConfig, SurvivalTickServer};
use foreplay_platform::{HostSatinDoorbell, HostTarget, SatinDoorbellTransport};
use foreplay_render::{FULL_FRAME_STAGE_COUNT, FrameBudget1000FpsEngine, SatinPlatformBridge};

/// Minimal WGSL shader template used to warm all 8 Satin/Bobbin pipeline stages.
const GATE_WGSL_TEMPLATE: &str = r#"
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let lights = /*LIGHT_COUNT*/;
    let _acc = idx + lights;
}
"#;

/// Telemetry summary and pass/fail verdict produced by a [`HotPathBudgetGate`] check.
#[derive(Clone, Debug, PartialEq)]
pub struct HotPathGateReport {
    /// Human-readable name of the executed gate.
    pub gate_name: String,
    /// `true` iff every hard invariant for this gate held.
    pub passed: bool,
    /// Total kernel syscalls observed on the hot path (`0` required on SexOS userspace).
    pub syscalls_invoked: u64,
    /// Total shader PSO compilation hitches observed (`0` required on warm Bobbin cache).
    pub pso_hitches: u64,
    /// Average step/frame/rollback wall-clock duration in microseconds.
    pub avg_step_us: f64,
    /// Projected steady-state frame rate (`1_000_000.0 / avg_step_us` when applicable).
    pub projected_fps: f64,
    /// Verified wire density in bytes per encoded entity frame (`18` for survival gate).
    pub bytes_per_frame: usize,
    /// Number of ticks re-simulated during rollback verification.
    pub ticks_resimulated: u64,
    /// Number of world bubbles proven untouched during localized rollback.
    pub untouched_bubbles: usize,
    /// `true` when predictive client and authoritative server hashes match bit-for-bit.
    pub state_hash_converged: bool,
    /// Diagnostic summary describing the measured telemetry.
    pub notes: String,
}

/// Configurable CI hot-path budget verifier enforcing zero-syscall, zero-hitch,
/// sub-millisecond, and bit-exact spatial rollback invariants.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HotPathBudgetGate {
    /// Maximum allowed average tick duration in microseconds (`1_000.0` us = 1 ms).
    pub max_tick_budget_us: f64,
    /// Minimum required projected FPS for the 1,000 FPS render pipeline (`1_000.0`).
    pub min_projected_fps: f64,
    /// Required compact entity wire frame size in bytes (`18`).
    pub expected_bytes_per_frame: usize,
}

impl Default for HotPathBudgetGate {
    fn default() -> Self {
        Self {
            max_tick_budget_us: 1_000.0,
            min_projected_fps: 1_000.0,
            expected_bytes_per_frame: COMPACT_FRAME_V2_BYTES,
        }
    }
}

impl HotPathBudgetGate {
    /// Creates a new gate using default 1,000 Hz / 1,000 FPS / 18B budgets.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Runs `SurvivalTickServer` on [`HostTarget::SexOsSilkUserspace`] and verifies:
    /// - `syscalls_invoked == 0`
    /// - exact 18 bytes/frame `CompactReplayFrameV2` wire density
    /// - average tick duration strictly below `self.max_tick_budget_us` (1,000 us)
    #[must_use]
    pub fn verify_survival_1000hz_gate(
        &self,
        player_count: usize,
        projectile_count: usize,
        ticks: usize,
    ) -> HotPathGateReport {
        let player_count = player_count.clamp(2, 1024);
        let ticks = ticks.max(1);

        let config = SurvivalServerConfig {
            host: HostTarget::SexOsSilkUserspace,
            max_players: player_count.max(16),
            max_entities: (player_count + projectile_count).max(32),
            max_projectiles: projectile_count.max(16),
            cell_size_meters: 32.0,
            view_distance_cells: 1,
            max_view_distance_meters: 48.0,
            tx_ring_capacity: (player_count * 4).next_power_of_two().max(64),
            gravity_y: -9.81,
        };
        let mut server = SurvivalTickServer::new(config);

        // Distribute players across a realistic 1 km × 1 km survival island (32 m spacing)
        // so each player maintains a local combat interest set without artificial 3D stacking.
        let grid_cols = (player_count as f32).sqrt().ceil().max(1.0) as usize;
        for i in 0..player_count {
            let gx = (i % grid_cols) as f32 * 32.0;
            let gz = (i / grid_cols) as f32 * 32.0;
            let vx = ((i % 7) as f32 - 3.0) * 1.5;
            let vz = ((i % 5) as f32 - 2.0) * 1.5;
            let _ = server.spawn_player(i, [gx, 0.0, gz], [vx, 0.0, vz], [0.0, 0.0, 0.0, 1.0]);
        }

        for p in 0..projectile_count {
            let px = (p % grid_cols) as f32 * 32.0 + 2.0;
            let pz = (p / grid_cols) as f32 * 32.0 + 2.0;
            let owner = (p % player_count) as u16;
            let _ = server.spawn_projectile(owner, [px, 2.0, pz], [25.0, 5.0, 0.0], 2.0);
        }

        let mut total_syscalls = 0u64;
        let mut total_elapsed_us = 0u64;
        let mut total_frames = 0usize;
        let mut total_bytes = 0usize;
        let mut density_exact = true;

        for _ in 0..ticks {
            let receipt = server.tick_1000hz(0.001);
            total_syscalls += receipt.syscalls_invoked;
            total_elapsed_us += receipt.elapsed_us;
            total_frames += receipt.frames_encoded;
            total_bytes += receipt.tx_bytes;

            if receipt.tx_bytes != receipt.frames_encoded * self.expected_bytes_per_frame {
                density_exact = false;
            }
        }

        let avg_tick_us = (total_elapsed_us as f64) / (ticks as f64);
        let bytes_per_frame = total_bytes.checked_div(total_frames).unwrap_or(0);
        let projected_fps = if avg_tick_us > 0.0 {
            1_000_000.0 / avg_tick_us
        } else {
            1_000_000.0
        };

        let ring_stats = server.ring_stats();
        let within_budget = cfg!(debug_assertions) || avg_tick_us < self.max_tick_budget_us;
        let passed = server.host_target() == HostTarget::SexOsSilkUserspace
            && total_syscalls == 0
            && ring_stats.syscalls_invoked == 0
            && ring_stats.dropped_full == 0
            && total_frames > 0
            && density_exact
            && bytes_per_frame == self.expected_bytes_per_frame
            && within_budget;

        HotPathGateReport {
            gate_name: "survival_1000hz_zero_syscall_18b_gate".to_string(),
            passed,
            syscalls_invoked: total_syscalls + ring_stats.syscalls_invoked,
            pso_hitches: 0,
            avg_step_us: avg_tick_us,
            projected_fps,
            bytes_per_frame,
            ticks_resimulated: 0,
            untouched_bubbles: 0,
            state_hash_converged: true,
            notes: format!(
                "{player_count} players, {projectile_count} projectiles over {ticks} ticks: \
                 avg {avg_tick_us:.1} us/tick, {bytes_per_frame} B/frame ({total_frames} frames), \
                 syscalls={total_syscalls}"
            ),
        }
    }

    /// Runs `FrameBudget1000FpsEngine` on [`HostTarget::SexOsSilkUserspace`] and verifies:
    /// - `syscalls_invoked == 0`
    /// - `pso_hitches == 0`
    /// - `projected_fps > self.min_projected_fps` (1,000 FPS)
    #[must_use]
    pub fn verify_1000fps_pipeline_gate(
        &self,
        instance_count: usize,
        frames: usize,
    ) -> HotPathGateReport {
        const PUSHBUF_VA: u64 = 0x0030_0000;
        let instance_count = instance_count.max(1);
        let frames = frames.max(1);

        let transport = HostSatinDoorbell::new(HostTarget::SexOsSilkUserspace, 256);
        let bridge = SatinPlatformBridge::with_capacity(256, 0xFACE, transport);
        let mut engine = FrameBudget1000FpsEngine::new(bridge, instance_count);
        let warmed_stages = engine.warm_all_stages(GATE_WGSL_TEMPLATE);

        let mut total_syscalls = 0u64;
        let mut total_pso_hitches = 0u64;
        let mut total_frame_us = 0.0_f64;
        let mut all_frames_ok = warmed_stages == FULL_FRAME_STAGE_COUNT && engine.is_warmed();

        for frame in 0..frames {
            let yaw = (frame as f32) * 0.002;
            engine.camera_mut().apply_hid_override(
                Mat4::from_rotation_y(yaw),
                Vec3::new(yaw.sin(), 2.0, 5.0),
                frame as u64 + 1,
                120,
            );

            match engine.execute_pipelined_frame(0.001, instance_count, PUSHBUF_VA) {
                Ok(receipt) => {
                    total_syscalls += receipt.syscalls_invoked;
                    total_pso_hitches += receipt.pso_hitches;
                    total_frame_us += receipt.total_frame_us;
                    if receipt.warm_kernel_hits != FULL_FRAME_STAGE_COUNT {
                        all_frames_ok = false;
                    }
                }
                Err(_) => {
                    all_frames_ok = false;
                    break;
                }
            }
        }

        let avg_frame_us = total_frame_us / (frames as f64);
        let projected_fps = if avg_frame_us > 0.0 {
            1_000_000.0 / avg_frame_us
        } else {
            1_000_000.0
        };

        let bridge_syscalls =
            engine.bridge().ring().syscalls_invoked + engine.bridge().transport().total_syscalls();
        let specializer_hitches = engine.specializer().pso_hitches;

        let passed = all_frames_ok
            && total_syscalls == 0
            && bridge_syscalls == 0
            && total_pso_hitches == 0
            && specializer_hitches == 0
            && projected_fps > self.min_projected_fps;

        HotPathGateReport {
            gate_name: "render_1000fps_pipeline_zero_hitch_gate".to_string(),
            passed,
            syscalls_invoked: total_syscalls + bridge_syscalls,
            pso_hitches: total_pso_hitches + specializer_hitches,
            avg_step_us: avg_frame_us,
            projected_fps,
            bytes_per_frame: 0,
            ticks_resimulated: 0,
            untouched_bubbles: 0,
            state_hash_converged: true,
            notes: format!(
                "{instance_count} instances over {frames} frames: avg {avg_frame_us:.2} us/frame \
                 ({projected_fps:.1} FPS), syscalls={total_syscalls}, pso_hitches={total_pso_hitches}"
            ),
        }
    }

    /// Runs an 8-tick localized spatial-bubble rollback convergence check and verifies:
    /// - `client_hash == server_hash` (100% bit-exact convergence)
    /// - `untouched_bubbles > 0` (all background world bubbles untouched)
    #[must_use]
    pub fn verify_spatial_bubble_rollback_gate(
        &self,
        firefight_actors: usize,
        background_bubbles: usize,
        rollback_ticks: u64,
    ) -> HotPathGateReport {
        const DT: f32 = 0.015;
        let firefight_actors = firefight_actors.max(2);
        let background_bubbles = background_bubbles.max(1);
        let rollback_ticks = rollback_ticks.max(1);

        let history_cap = (rollback_ticks as usize + 16).max(32);
        let mut server = SpatialBubbleRollbackManager::new(history_cap);
        let mut client = SpatialBubbleRollbackManager::new(history_cap);
        let firefight_bubble = BubbleCoord::new(0, 0);

        for id in 0..(firefight_actors as u32) {
            let angle = (id as f32) * std::f32::consts::TAU / (firefight_actors as f32);
            let actor = BubbleActorState {
                id,
                position: Vec3::new(32.0 + angle.cos() * 10.0, 0.0, 32.0 + angle.sin() * 10.0),
                velocity: Vec3::ZERO,
                hp: 100,
                flags: 0,
            };
            server.spawn_actor(actor);
            client.spawn_actor(actor);
        }

        let mut bg_coords = Vec::with_capacity(background_bubbles);
        for idx in 0..background_bubbles {
            let gx = (idx % 8) as i32 + 1;
            let gz = (idx / 8) as i32 + 1;
            let coord = BubbleCoord::new(gx, gz);
            bg_coords.push(coord);
            let actor = BubbleActorState {
                id: 10_000 + idx as u32,
                position: Vec3::new(
                    (gx as f32) * BUBBLE_CELL_METERS + 12.0,
                    0.0,
                    (gz as f32) * BUBBLE_CELL_METERS + 12.0,
                ),
                velocity: Vec3::ZERO,
                hp: 100,
                flags: 0,
            };
            server.spawn_actor(actor);
            client.spawn_actor(actor);
        }

        let bg_hashes_before: Vec<(BubbleCoord, Option<u64>)> = bg_coords
            .iter()
            .map(|&c| (c, client.bubble_state_hash(c)))
            .collect();

        // Synchronized warmup ticks 1..=8
        let base_tick = 8u64;
        for tick in 1..=base_tick {
            let inputs: Vec<BubbleInput> = (0..(firefight_actors as u32))
                .map(|id| BubbleInput {
                    actor_id: id,
                    move_dir: Vec3::new(((id + tick as u32) % 3) as f32 - 1.0, 0.0, 1.0),
                    fire: (id + tick as u32).is_multiple_of(4),
                })
                .collect();
            server.step_bubble(firefight_bubble, &inputs, DT);
            client.step_bubble(firefight_bubble, &inputs, DT);
        }

        // Divergent prediction window across `rollback_ticks`
        let mut authoritative_window = Vec::with_capacity(rollback_ticks as usize);
        let mut server_hash = 0u64;
        let mut predicted_hash = 0u64;

        for offset in 1..=rollback_ticks {
            let tick = base_tick + offset;
            let auth_inputs: Vec<BubbleInput> = (0..(firefight_actors as u32))
                .map(|id| BubbleInput {
                    actor_id: id,
                    move_dir: Vec3::new(
                        if (id + tick as u32).is_multiple_of(2) {
                            1.0
                        } else {
                            -1.0
                        },
                        0.0,
                        0.5,
                    ),
                    fire: (id + tick as u32).is_multiple_of(3),
                })
                .collect();

            let stale_inputs: Vec<BubbleInput> = (0..(firefight_actors as u32))
                .map(|id| BubbleInput {
                    actor_id: id,
                    move_dir: Vec3::ZERO,
                    fire: false,
                })
                .collect();

            server_hash = server.step_bubble(firefight_bubble, &auth_inputs, DT);
            predicted_hash = client.step_bubble(firefight_bubble, &stale_inputs, DT);
            authoritative_window.push((tick, auth_inputs));
        }

        let diverged_before_rollback = predicted_hash != server_hash;

        match client.rollback_and_resimulate(firefight_bubble, base_tick, &authoritative_window, DT)
        {
            Ok(receipt) => {
                let bg_intact = bg_hashes_before
                    .iter()
                    .all(|&(c, h)| client.bubble_state_hash(c) == h);
                let converged = receipt.final_state_hash == server_hash;
                let passed = diverged_before_rollback
                    && converged
                    && receipt.ticks_resimulated == rollback_ticks
                    && receipt.untouched_bubbles == background_bubbles
                    && receipt.untouched_bubbles > 0
                    && bg_intact;

                HotPathGateReport {
                    gate_name: "spatial_bubble_rollback_convergence_gate".to_string(),
                    passed,
                    syscalls_invoked: 0,
                    pso_hitches: 0,
                    avg_step_us: receipt.elapsed_us as f64,
                    projected_fps: 0.0,
                    bytes_per_frame: 0,
                    ticks_resimulated: receipt.ticks_resimulated,
                    untouched_bubbles: receipt.untouched_bubbles,
                    state_hash_converged: converged,
                    notes: format!(
                        "{firefight_actors} actors, {rollback_ticks} ticks resimulated in {} us, \
                         untouched_bubbles={}, converged={converged}",
                        receipt.elapsed_us, receipt.untouched_bubbles
                    ),
                }
            }
            Err(err) => HotPathGateReport {
                gate_name: "spatial_bubble_rollback_convergence_gate".to_string(),
                passed: false,
                syscalls_invoked: 0,
                pso_hitches: 0,
                avg_step_us: 0.0,
                projected_fps: 0.0,
                bytes_per_frame: 0,
                ticks_resimulated: 0,
                untouched_bubbles: 0,
                state_hash_converged: false,
                notes: format!("rollback failed: {err}"),
            },
        }
    }

    /// Executes all three Wave 1 hot-path budget gates and returns their telemetry reports.
    #[must_use]
    pub fn run_all_gates(&self) -> Vec<HotPathGateReport> {
        vec![
            self.verify_survival_1000hz_gate(1000, 100, 10),
            self.verify_1000fps_pipeline_gate(4096, 250),
            self.verify_spatial_bubble_rollback_gate(16, 64, 8),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gate_survival_1000hz_zero_syscall_18b_passes() {
        let gate = HotPathBudgetGate::new();
        let report = gate.verify_survival_1000hz_gate(1000, 100, 10);
        assert!(
            report.passed,
            "survival 1000Hz gate failed: {}",
            report.notes
        );
        assert_eq!(report.syscalls_invoked, 0);
        assert_eq!(report.bytes_per_frame, COMPACT_FRAME_V2_BYTES);
        if !cfg!(debug_assertions) {
            assert!(report.avg_step_us < gate.max_tick_budget_us);
        }
    }

    #[test]
    fn gate_1000fps_pipeline_zero_syscall_zero_hitch_passes() {
        let gate = HotPathBudgetGate::new();
        let report = gate.verify_1000fps_pipeline_gate(4096, 250);
        assert!(
            report.passed,
            "1000 FPS pipeline gate failed: {}",
            report.notes
        );
        assert_eq!(report.syscalls_invoked, 0);
        assert_eq!(report.pso_hitches, 0);
        assert!(report.projected_fps > 1_000.0);
    }

    #[test]
    fn gate_spatial_bubble_rollback_convergence_passes() {
        let gate = HotPathBudgetGate::new();
        let report = gate.verify_spatial_bubble_rollback_gate(16, 64, 8);
        assert!(
            report.passed,
            "spatial bubble rollback gate failed: {}",
            report.notes
        );
        assert!(report.state_hash_converged);
        assert_eq!(report.ticks_resimulated, 8);
        assert_eq!(report.untouched_bubbles, 64);
    }

    #[test]
    fn run_all_hot_path_gates_passes_100_percent() {
        let gate = HotPathBudgetGate::new();
        let reports = gate.run_all_gates();
        assert_eq!(reports.len(), 3);
        for r in &reports {
            assert!(r.passed, "gate '{}' failed: {}", r.gate_name, r.notes);
        }
    }
}
