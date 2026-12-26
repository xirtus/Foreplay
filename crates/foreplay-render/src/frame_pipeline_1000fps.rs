// SPDX-License-Identifier: MPL-2.0
//! 1,000 FPS Pipelined Frame-Budget & Zero-Alloc Harness for Foreplay on SexOS Satin.
//!
//! Wires together:
//! - [`LateLatchCamera`]: patches the freshest user-mode HID camera pose directly into
//!   the inline `0x280`-byte [`SatinRootTable`] right before GPFIFO submit so 3-stage
//!   pipelining adds zero perceived input lag.
//! - [`PipelinedFrameArena`]: triple-buffered (`PIPELINE_STAGES = 3`) frame ring
//!   (`[Sim N+2] || [Cull/VisBuf N+1] || [Shade/Present N]`) with fixed-capacity SoA
//!   instance transform buffers, pre-allocated 8-stage `Vec<SatinStageDispatch>`,
//!   pre-allocated Ampere pushbuffer storage, and reusable `SatinRootTable` — **zero
//!   heap allocations per steady-state frame**.
//! - [`FrameBudget1000FpsEngine`]: combines [`SatinPlatformBridge`], [`BobbinLiveSpecializer`],
//!   [`PipelinedFrameArena`], and [`LateLatchCamera`] to execute 8-stage full frames with
//!   0 kernel syscalls (on [`HostTarget::SexOsSilkUserspace`]), 0 warm PSO hitches, and
//!   sub-millisecond (`< 1,000 µs`) CPU+submit frame budgets.

use std::time::Instant;

use bevy_math::{Mat4, Vec3};
use foreplay_platform::SatinDoorbellTransport;

use crate::bobbin_jit::{BobbinLiveSpecializer, ShaderSpecializationKey};
use crate::sexos_gpu::{
    ForeplaySatinStage, SUBC_COMPUTE, SatinFrameBatch, SatinPlatformBridge, SatinRootTable,
    SatinStageDispatch,
};

/// Number of pipelined frame stages in the triple-buffered ring:
/// `[Sim N+2] || [Cull/VisBuf N+1] || [Shade/Present N]`.
pub const PIPELINE_STAGES: usize = 3;

/// Number of canonical Satin GPU compute stages per full frame.
pub const FULL_FRAME_STAGE_COUNT: usize = ForeplaySatinStage::FULL_FRAME.len();

/// Pre-allocated Ampere pushbuffer capacity (in `u32` words) for an 8-stage batch.
pub const PUSHBUF_CAPACITY_WORDS: usize = FULL_FRAME_STAGE_COUNT * 180 + 16;

/// Starting `u32` word offset inside `SatinRootTable::words` for the late-latched camera block.
///
/// Layout (22 `u32` words inside the `words[36..64]` ABI region, preserving `words[0..3]`
/// workgroups, `words[4..36]` stage push constants, `words[64..128]` 64-bit buffer VAs,
/// and `words[128..160]` buffer byte lengths):
/// - `words[36..52]`: column-major `view_proj: Mat4` (`16 x f32` bits)
/// - `words[52..55]`: camera world `position: Vec3` (`3 x f32` bits)
/// - `words[55]`: `late_latch_delta_us: u32`
/// - `words[56]`: `sample_seq` low 32 bits
/// - `words[57]`: `sample_seq` high 32 bits
pub const LATE_LATCH_ROOT_WORD_OFFSET: usize = 36;

/// Default fallback WGSL template used only if a caller invokes `execute_pipelined_frame`
/// without calling `warm_all_stages` first.
const FALLBACK_STAGE_WGSL: &str = r#"
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lights: u32 = ACTIVE_LIGHT_COUNT;
    let mat_mask: u32 = MATERIAL_CLASS_MASK;
    if (ENABLE_RESTIR) { }
    if (ENABLE_FNTC_INLINE) { }
}
"#;

mod nv_push {
    pub const LINE_LENGTH_IN: u32 = 0x0180;
    pub const LAUNCH_DMA: u32 = 0x01b0;
    pub const LOAD_INLINE_DATA: u32 = 0x01b4;
    pub const SEND_PCAS_A: u32 = 0x02b4;
    pub const SEND_SIGNALING_PCAS2_B: u32 = 0x02c0;
    pub const INVALIDATE_SHADER_CACHES_NO_WFI: u32 = 0x1698;
    pub const SET_REPORT_SEMAPHORE_A: u32 = 0x1b00;

    pub const SEC_OP_INC_METHOD: u32 = 1;
    pub const SEC_OP_NON_INC_METHOD: u32 = 3;
    pub const PCAS_ACTION_INVALIDATE_COPY_SCHEDULE: u32 = 3;
    pub const INVALIDATE_NO_WFI_ALL: u32 = 0x1011;
    pub const LAUNCH_DMA_PITCH_ONE_WORD: u32 = 0x1 | (1 << 12);
    pub const REPORT_SEMAPHORE_D_ONE_WORD: u32 = 1 << 28;

    #[inline]
    pub const fn header(sec_op: u32, subc: u32, method: u32, count: u32) -> u32 {
        (sec_op << 29) | ((count & 0x1fff) << 16) | ((subc & 0x7) << 13) | ((method >> 2) & 0x0fff)
    }
}

/// Encode `batch.dispatches` into `batch.pushbuf_words` in place without reallocating,
/// matching [`SatinFrameBatch::build`] bit-for-bit when `shader_cache_dirty` is set.
///
/// Only emits `INVALIDATE_SHADER_CACHES_NO_WFI` when `shader_cache_dirty` is `true`
/// (program change / warm-up / explicit invalidation) so steady-state frames avoid
/// flushing GPU shader caches unconditionally.
fn encode_batch_in_place(
    batch: &mut SatinFrameBatch,
    semaphore_gpu_va: u64,
    fence_value: u32,
    shader_cache_dirty: bool,
) {
    batch.semaphore_gpu_va = semaphore_gpu_va;
    batch.fence_value = fence_value;

    let words = &mut batch.pushbuf_words;
    words.clear();

    if shader_cache_dirty {
        // Invalidate shader caches only when programs or specialization keys changed.
        words.push(nv_push::header(
            nv_push::SEC_OP_INC_METHOD,
            SUBC_COMPUTE,
            nv_push::INVALIDATE_SHADER_CACHES_NO_WFI,
            1,
        ));
        words.push(nv_push::INVALIDATE_NO_WFI_ALL);
    }

    for d in &batch.dispatches {
        // Upload 0x280-byte SatinRootTable inline to `d.root_gpu_va`
        words.push(nv_push::header(
            nv_push::SEC_OP_INC_METHOD,
            SUBC_COMPUTE,
            nv_push::LINE_LENGTH_IN,
            4,
        ));
        words.push(0x280);
        words.push(1);
        words.push((d.root_gpu_va >> 32) as u32);
        words.push(d.root_gpu_va as u32);

        words.push(nv_push::header(
            nv_push::SEC_OP_INC_METHOD,
            SUBC_COMPUTE,
            nv_push::LAUNCH_DMA,
            1,
        ));
        words.push(nv_push::LAUNCH_DMA_PITCH_ONE_WORD);

        words.push(nv_push::header(
            nv_push::SEC_OP_NON_INC_METHOD,
            SUBC_COMPUTE,
            nv_push::LOAD_INLINE_DATA,
            160,
        ));
        words.extend_from_slice(&d.root_table.words);

        // Schedule QMD via SEND_PCAS_A + SEND_SIGNALING_PCAS2_B
        words.push(nv_push::header(
            nv_push::SEC_OP_INC_METHOD,
            SUBC_COMPUTE,
            nv_push::SEND_PCAS_A,
            1,
        ));
        words.push((d.qmd_gpu_va >> 8) as u32);

        words.push(nv_push::header(
            nv_push::SEC_OP_INC_METHOD,
            SUBC_COMPUTE,
            nv_push::SEND_SIGNALING_PCAS2_B,
            1,
        ));
        words.push(nv_push::PCAS_ACTION_INVALIDATE_COPY_SCHEDULE);
    }

    // End-of-frame GPU report semaphore release
    words.push(nv_push::header(
        nv_push::SEC_OP_INC_METHOD,
        SUBC_COMPUTE,
        nv_push::SET_REPORT_SEMAPHORE_A,
        4,
    ));
    words.push((semaphore_gpu_va >> 32) as u32);
    words.push(semaphore_gpu_va as u32);
    words.push(fence_value);
    words.push(nv_push::REPORT_SEMAPHORE_D_ONE_WORD);
}

// ============================================================================
// 1. Late-Latch Camera (Zero Perceived Input Lag Under 3-Stage Pipelining)
// ============================================================================

/// Camera state supporting pre-sim pose capture plus late-latch user-mode HID overrides
/// patched directly into the inline `0x280`-byte [`SatinRootTable`] right before GPFIFO submit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LateLatchCamera {
    /// Pre-simulation view-projection matrix captured at frame start.
    pub pre_sim_view_proj: Mat4,
    /// Pre-simulation camera world position captured at frame start.
    pub pre_sim_position: Vec3,
    /// Freshest view-projection matrix (pre-sim or latest user-mode HID override).
    pub view_proj: Mat4,
    /// Freshest camera world position (pre-sim or latest user-mode HID override).
    pub position: Vec3,
    /// Monotonic HID sample sequence number.
    pub sample_seq: u64,
    /// Microseconds elapsed between pre-sim pose capture and the latest HID override.
    pub late_latch_delta_us: u32,
}

impl Default for LateLatchCamera {
    fn default() -> Self {
        Self::new(Mat4::IDENTITY, Vec3::new(0.0, 2.0, 5.0))
    }
}

impl LateLatchCamera {
    /// Construct a camera initialized with its pre-simulation pose.
    #[must_use]
    pub const fn new(view_proj: Mat4, position: Vec3) -> Self {
        Self {
            pre_sim_view_proj: view_proj,
            pre_sim_position: position,
            view_proj,
            position,
            sample_seq: 0,
            late_latch_delta_us: 0,
        }
    }

    /// Record the pre-simulation camera pose at the start of a frame.
    #[inline]
    pub fn set_pre_sim_pose(&mut self, view_proj: Mat4, position: Vec3) {
        self.pre_sim_view_proj = view_proj;
        self.pre_sim_position = position;
        self.view_proj = view_proj;
        self.position = position;
        self.late_latch_delta_us = 0;
    }

    /// Apply a fresh user-mode HID pose override right before GPFIFO doorbell submit.
    #[inline]
    pub fn apply_hid_override(
        &mut self,
        view_proj: Mat4,
        position: Vec3,
        sample_seq: u64,
        late_latch_delta_us: u32,
    ) {
        self.view_proj = view_proj;
        self.position = position;
        self.sample_seq = sample_seq;
        self.late_latch_delta_us = late_latch_delta_us;
    }

    /// Write the freshest `view_proj`, `position`, `late_latch_delta_us`, and `sample_seq`
    /// straight into `SatinRootTable` (`0x280` B inline DMA) right before GPFIFO submit.
    #[inline]
    pub fn patch_root_table(&self, root: &mut SatinRootTable) {
        let cols = self.view_proj.to_cols_array();
        let base = LATE_LATCH_ROOT_WORD_OFFSET;
        for (i, &f) in cols.iter().enumerate() {
            root.words[base + i] = f.to_bits();
        }
        root.words[base + 16] = self.position.x.to_bits();
        root.words[base + 17] = self.position.y.to_bits();
        root.words[base + 18] = self.position.z.to_bits();
        root.words[base + 19] = self.late_latch_delta_us;
        root.words[base + 20] = self.sample_seq as u32;
        root.words[base + 21] = (self.sample_seq >> 32) as u32;
    }

    /// Decode the late-latched camera payload previously patched into a [`SatinRootTable`].
    #[must_use]
    pub fn read_from_root_table(root: &SatinRootTable) -> (Mat4, Vec3, u64, u32) {
        let base = LATE_LATCH_ROOT_WORD_OFFSET;
        let mut cols = [0.0_f32; 16];
        for (i, slot) in cols.iter_mut().enumerate() {
            *slot = f32::from_bits(root.words[base + i]);
        }
        let view_proj = Mat4::from_cols_array(&cols);
        let position = Vec3::new(
            f32::from_bits(root.words[base + 16]),
            f32::from_bits(root.words[base + 17]),
            f32::from_bits(root.words[base + 18]),
        );
        let late_latch_delta_us = root.words[base + 19];
        let sample_seq =
            u64::from(root.words[base + 20]) | (u64::from(root.words[base + 21]) << 32);
        (view_proj, position, sample_seq, late_latch_delta_us)
    }
}

// ============================================================================
// 2. Triple-Buffered 3-Stage Pipelined Frame Arena (Zero Steady-State Alloc)
// ============================================================================

/// Logical stage role occupied by each slot in the 3-stage pipeline ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PipelineStageRole {
    /// Frame `N + 2`: SoA entity simulation & transform integration.
    Sim,
    /// Frame `N + 1`: Meshlet culling & visibility buffer generation.
    CullVisBuf,
    /// Frame `N`: Shading, ReSTIR DI, SVGF, and AgX scanout present.
    ShadePresent,
}

/// Fixed-capacity Structure-of-Arrays (SoA) entity transform buffer owned by one frame slot.
#[derive(Clone, Debug)]
pub struct SoaTransformBuffer {
    pub pos_x: Vec<f32>,
    pub pos_y: Vec<f32>,
    pub pos_z: Vec<f32>,
    pub vel_x: Vec<f32>,
    pub vel_y: Vec<f32>,
    pub vel_z: Vec<f32>,
    pub yaw: Vec<f32>,
    pub scale: Vec<f32>,
}

impl SoaTransformBuffer {
    /// Pre-allocate fixed-capacity SoA buffers with deterministic initial poses/velocities.
    #[must_use]
    pub fn with_capacity(max_instances: usize) -> Self {
        let mut pos_x = Vec::with_capacity(max_instances);
        let mut pos_y = Vec::with_capacity(max_instances);
        let mut pos_z = Vec::with_capacity(max_instances);
        let mut vel_x = Vec::with_capacity(max_instances);
        let mut vel_y = Vec::with_capacity(max_instances);
        let mut vel_z = Vec::with_capacity(max_instances);
        let mut yaw = Vec::with_capacity(max_instances);
        let mut scale = Vec::with_capacity(max_instances);

        for i in 0..max_instances {
            let fi = i as f32;
            pos_x.push((i % 64) as f32 * 2.0 - 64.0);
            pos_y.push(((i / 64) % 8) as f32 * 1.5);
            pos_z.push(-((i / 512) as f32 * 4.0 + 4.0));
            vel_x.push(((i % 7) as f32 - 3.0) * 0.25);
            vel_y.push(0.0);
            vel_z.push(((i % 5) as f32 - 2.0) * 0.25);
            yaw.push(fi * 0.01);
            scale.push(1.0);
        }

        Self {
            pos_x,
            pos_y,
            pos_z,
            vel_x,
            vel_y,
            vel_z,
            yaw,
            scale,
        }
    }

    /// Maximum pre-allocated instance count.
    #[inline]
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.pos_x.len()
    }

    /// Advance `count` instances in-place with zero heap allocations.
    #[inline]
    pub fn step_in_place(&mut self, count: usize, dt_secs: f32) -> usize {
        let n = count.min(self.pos_x.len());
        let px = &mut self.pos_x[..n];
        let py = &mut self.pos_y[..n];
        let pz = &mut self.pos_z[..n];
        let vx = &self.vel_x[..n];
        let vy = &self.vel_y[..n];
        let vz = &self.vel_z[..n];
        let yaw = &mut self.yaw[..n];

        for i in 0..n {
            px[i] += vx[i] * dt_secs;
            py[i] += vy[i] * dt_secs;
            pz[i] += vz[i] * dt_secs;
            yaw[i] += 0.25 * dt_secs;
        }
        n
    }
}

/// One pre-allocated slot inside [`PipelinedFrameArena`].
#[derive(Clone, Debug)]
pub struct PipelinedFrameSlot {
    /// Fixed-capacity SoA entity transform buffers.
    pub transforms: SoaTransformBuffer,
    /// Pre-allocated Satin frame batch (`dispatches` capacity 8, `pushbuf_words` pre-sized).
    pub batch: SatinFrameBatch,
    /// Reusable `0x280`-byte Satin root table patched in-place before submit.
    pub root_table: SatinRootTable,
    /// Last frame index executed in this slot.
    pub frame_index: u64,
    /// Number of active instances updated during the last frame in this slot.
    pub active_instances: usize,
}

impl PipelinedFrameSlot {
    /// Pre-allocate all per-slot buffers so steady-state execution allocates 0 bytes.
    #[must_use]
    pub fn new(max_instances: usize) -> Self {
        Self {
            transforms: SoaTransformBuffer::with_capacity(max_instances),
            batch: SatinFrameBatch {
                dispatches: Vec::with_capacity(FULL_FRAME_STAGE_COUNT),
                pushbuf_words: Vec::with_capacity(PUSHBUF_CAPACITY_WORDS),
                semaphore_gpu_va: 0,
                fence_value: 0,
            },
            root_table: SatinRootTable {
                words: [0u32; 160],
                workgroups: [1, 1, 1],
            },
            frame_index: 0,
            active_instances: 0,
        }
    }

    /// Borrow the pre-allocated dispatch slice (capacity >= 8, cleared without deallocating).
    #[inline]
    #[must_use]
    pub fn dispatches(&self) -> &[SatinStageDispatch] {
        &self.batch.dispatches
    }
}

/// Triple-buffered 3-stage pipelined frame ring (`[Sim N+2] || [Cull/VisBuf N+1] || [Shade/Present N]`).
///
/// Pre-allocates all 3 frame slots upfront so steady-state frames perform **zero heap allocations**.
#[derive(Clone, Debug)]
pub struct PipelinedFrameArena {
    slots: [PipelinedFrameSlot; PIPELINE_STAGES],
    max_instances: usize,
    current_slot: usize,
    frame_counter: u64,
}

impl PipelinedFrameArena {
    /// Pre-allocate all `PIPELINE_STAGES` (3) frame slots for up to `max_instances` entities.
    #[must_use]
    pub fn new(max_instances: usize) -> Self {
        let slots = std::array::from_fn(|_| PipelinedFrameSlot::new(max_instances));
        Self {
            slots,
            max_instances,
            current_slot: 0,
            frame_counter: 0,
        }
    }

    /// Maximum fixed-capacity instance count per slot.
    #[inline]
    #[must_use]
    pub const fn max_instances(&self) -> usize {
        self.max_instances
    }

    /// Active slot index in `0..PIPELINE_STAGES`.
    #[inline]
    #[must_use]
    pub const fn current_slot_index(&self) -> usize {
        self.current_slot
    }

    /// Total frames completed through this arena.
    #[inline]
    #[must_use]
    pub const fn frame_counter(&self) -> u64 {
        self.frame_counter
    }

    /// Slot indices currently assigned to `(Sim N+2, Cull/VisBuf N+1, Shade/Present N)`.
    #[inline]
    #[must_use]
    pub const fn stage_slot_indices(&self) -> (usize, usize, usize) {
        let sim = self.current_slot;
        let cull = (self.current_slot + PIPELINE_STAGES - 1) % PIPELINE_STAGES;
        let shade = (self.current_slot + PIPELINE_STAGES - 2) % PIPELINE_STAGES;
        (sim, cull, shade)
    }

    /// Role currently assigned to `slot_idx` (`0..PIPELINE_STAGES`).
    #[inline]
    #[must_use]
    pub const fn role_for_slot(&self, slot_idx: usize) -> PipelineStageRole {
        let (sim, cull, _) = self.stage_slot_indices();
        if slot_idx == sim {
            PipelineStageRole::Sim
        } else if slot_idx == cull {
            PipelineStageRole::CullVisBuf
        } else {
            PipelineStageRole::ShadePresent
        }
    }

    /// Borrow a specific ring slot by index (`0..PIPELINE_STAGES`).
    #[inline]
    #[must_use]
    pub fn slot(&self, idx: usize) -> &PipelinedFrameSlot {
        &self.slots[idx % PIPELINE_STAGES]
    }

    /// Mutably borrow the currently active ring slot.
    #[inline]
    pub fn current_slot_mut(&mut self) -> &mut PipelinedFrameSlot {
        &mut self.slots[self.current_slot]
    }

    /// Rotate the triple-buffered ring to the next slot and increment `frame_counter`.
    /// Returns `(next_slot_index, new_frame_counter)`.
    #[inline]
    pub fn advance_slot(&mut self) -> (usize, u64) {
        self.current_slot = (self.current_slot + 1) % PIPELINE_STAGES;
        self.frame_counter += 1;
        (self.current_slot, self.frame_counter)
    }
}

// ============================================================================
// 3. 1,000 FPS Pipelined Frame-Budget Engine
// ============================================================================

/// Per-frame telemetry receipt returned by [`FrameBudget1000FpsEngine::execute_pipelined_frame`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameBudgetReceipt {
    /// Monotonic frame index (`0, 1, 2, ...`).
    pub frame_index: u64,
    /// Triple-buffered arena slot index (`0..PIPELINE_STAGES`) used for this frame.
    pub pipeline_slot: usize,
    /// Number of SoA entity transforms updated in place.
    pub instances_updated: usize,
    /// CPU simulation + late-latch + 8-stage pushbuffer encode time in microseconds.
    pub cpu_prep_us: f64,
    /// Satin GPFIFO doorbell submission time in microseconds.
    pub submit_us: f64,
    /// Total end-to-end CPU+submit frame time in microseconds.
    pub total_frame_us: f64,
    /// Kernel syscalls invoked by the doorbell transport (`0` on SexOS Silk userspace).
    pub syscalls_invoked: u64,
    /// New PSO compilation hitches incurred during this frame (`0` on warm Bobbin cache).
    pub pso_hitches: u64,
    /// Number of stages served from warm Bobbin `sm_86` kernel cache (`8` on warm path).
    pub warm_kernel_hits: usize,
    /// Projected frame rate (`1_000_000.0 / total_frame_us`).
    pub projected_fps: f64,
    /// Encoded 64-bit Ampere GPFIFO entry written to the user-mode submit ring.
    pub gpfifo_entry: u64,
    /// Updated `USERD.GPPut` ring index after doorbell ring.
    pub gp_put: u32,
}

/// 1,000 FPS pipelined frame-budget harness uniting [`SatinPlatformBridge`],
/// [`BobbinLiveSpecializer`], [`PipelinedFrameArena`], and [`LateLatchCamera`].
#[derive(Clone, Debug)]
pub struct FrameBudget1000FpsEngine<T: SatinDoorbellTransport> {
    bridge: SatinPlatformBridge<T>,
    specializer: BobbinLiveSpecializer,
    arena: PipelinedFrameArena,
    camera: LateLatchCamera,
    stage_keys: [ShaderSpecializationKey; FULL_FRAME_STAGE_COUNT],
    last_kernel_hashes: [u64; FULL_FRAME_STAGE_COUNT],
    shader_cache_dirty: bool,
    warmed: bool,
    viewport_width: u32,
    viewport_height: u32,
    base_qmd_gpu_va: u64,
    base_root_gpu_va: u64,
    semaphore_gpu_va: u64,
    instance_buffer_gpu_va: u64,
}

impl<T: SatinDoorbellTransport> FrameBudget1000FpsEngine<T> {
    /// Create a new 1,000 FPS engine with a pre-allocated triple-buffered arena for
    /// `max_instances` entities and default specialization keys for all 8 Satin stages.
    #[must_use]
    pub fn new(bridge: SatinPlatformBridge<T>, max_instances: usize) -> Self {
        let stage_keys = std::array::from_fn(|i| {
            let stage = ForeplaySatinStage::FULL_FRAME[i];
            ShaderSpecializationKey {
                stage,
                active_light_count: 16,
                material_class_mask: 0x0000_000f,
                cull_mode_bits: 1,
                enable_restir: matches!(
                    stage,
                    ForeplaySatinStage::WavefrontRayGen
                        | ForeplaySatinStage::CwbvhIntersect
                        | ForeplaySatinStage::RestirDi
                ),
                enable_fntc_inline: matches!(
                    stage,
                    ForeplaySatinStage::ClusteredForwardPlus | ForeplaySatinStage::AgxPresent
                ),
            }
        });

        Self {
            bridge,
            specializer: BobbinLiveSpecializer::new(),
            arena: PipelinedFrameArena::new(max_instances),
            camera: LateLatchCamera::default(),
            stage_keys,
            last_kernel_hashes: [0; FULL_FRAME_STAGE_COUNT],
            shader_cache_dirty: true,
            warmed: false,
            viewport_width: 1920,
            viewport_height: 1080,
            base_qmd_gpu_va: 0x0010_0000,
            base_root_gpu_va: 0x0020_0000,
            semaphore_gpu_va: 0x0080_0000,
            instance_buffer_gpu_va: 0x0040_0000,
        }
    }

    /// Borrow the Satin GPFIFO platform bridge.
    #[inline]
    #[must_use]
    pub const fn bridge(&self) -> &SatinPlatformBridge<T> {
        &self.bridge
    }

    /// Borrow the Bobbin live-JIT shader specializer.
    #[inline]
    #[must_use]
    pub const fn specializer(&self) -> &BobbinLiveSpecializer {
        &self.specializer
    }

    /// Borrow the triple-buffered pipelined frame arena.
    #[inline]
    #[must_use]
    pub const fn arena(&self) -> &PipelinedFrameArena {
        &self.arena
    }

    /// Borrow the late-latch camera.
    #[inline]
    #[must_use]
    pub const fn camera(&self) -> &LateLatchCamera {
        &self.camera
    }

    /// Mutably borrow the late-latch camera so callers can inject pre-sim poses or HID overrides.
    #[inline]
    pub fn camera_mut(&mut self) -> &mut LateLatchCamera {
        &mut self.camera
    }

    /// Whether [`Self::warm_all_stages`] has pre-specialized all 8 pipeline stages.
    #[inline]
    #[must_use]
    pub const fn is_warmed(&self) -> bool {
        self.warmed
    }

    /// Override the specialization keys for the 8 canonical stages (marks cache as unwarmed
    /// until [`Self::warm_all_stages`] is called again).
    pub fn set_stage_keys(&mut self, keys: [ShaderSpecializationKey; FULL_FRAME_STAGE_COUNT]) {
        self.stage_keys = keys;
        self.shader_cache_dirty = true;
        self.warmed = false;
    }

    /// Pre-specialize all 8 `ForeplaySatinStage::FULL_FRAME` stages via [`BobbinLiveSpecializer`]
    /// so steady-state frames hit warm `sm_86` kernels with **0 PSO hitches**.
    pub fn warm_all_stages(&mut self, base_wgsl: &str) -> usize {
        for key in self.stage_keys {
            let _ = self.specializer.specialize_or_get(key, base_wgsl);
        }
        self.shader_cache_dirty = true;
        self.warmed = true;
        FULL_FRAME_STAGE_COUNT
    }

    /// Execute one pipelined 8-stage frame with zero steady-state heap allocations:
    /// 1. Advances SoA instance transforms in the current triple-buffered arena slot.
    /// 2. Looks up all 8 warm `sm_86` kernels from [`BobbinLiveSpecializer`].
    /// 3. Patches the freshest [`LateLatchCamera`] pose into the inline `0x280` B [`SatinRootTable`].
    /// 4. Encodes the 8-stage [`SatinFrameBatch`] in place and rings the Satin doorbell via
    ///    [`SatinPlatformBridge::submit_full_frame`].
    pub fn execute_pipelined_frame(
        &mut self,
        dt_secs: f32,
        active_instances: usize,
        pushbuf_gpu_va: u64,
    ) -> Result<FrameBudgetReceipt, &'static str> {
        if !dt_secs.is_finite() || dt_secs < 0.0 {
            return Err("dt_secs must be finite and non-negative");
        }
        if pushbuf_gpu_va == 0 || (pushbuf_gpu_va & 3) != 0 {
            return Err("pushbuf_gpu_va must be non-zero and 4-byte aligned");
        }

        let frame_start = Instant::now();
        let frame_index = self.arena.frame_counter();
        let pipeline_slot = self.arena.current_slot_index();
        let fence_value = (frame_index as u32).wrapping_add(1);

        // 1. Look up all 8 warm sm_86 kernels (zero allocation on warm cache hit).
        let pso_hitches_before = self.specializer.pso_hitches;
        let mut warm_kernel_hits = 0usize;
        let mut kernel_hashes = [0u64; FULL_FRAME_STAGE_COUNT];
        for (i, &key) in self.stage_keys.iter().enumerate() {
            let (kernel, hit) = self.specializer.specialize_or_get(key, FALLBACK_STAGE_WGSL);
            if hit {
                warm_kernel_hits += 1;
            }
            kernel_hashes[i] = kernel.const_folded_ir_hash;
        }
        let pso_hitches = self.specializer.pso_hitches - pso_hitches_before;
        if pso_hitches > 0 || kernel_hashes != self.last_kernel_hashes {
            self.shader_cache_dirty = true;
            self.last_kernel_hashes = kernel_hashes;
        }

        // 2. Advance SoA instance transforms in the current triple-buffered slot (0 heap allocs).
        let slot = self.arena.current_slot_mut();
        let instances_updated = slot.transforms.step_in_place(active_instances, dt_secs);
        slot.frame_index = frame_index;
        slot.active_instances = instances_updated;

        // 3. Populate / dirty-patch reusable per-stage dispatches in place without cloning
        //    the 640-byte SatinRootTable 8x per frame (0 heap allocs, 0 full-struct copies).
        let wg_x = self.viewport_width.div_ceil(8);
        let wg_y = self.viewport_height.div_ceil(8);
        let inst_bytes = (instances_updated * 32) as u32;
        let slot_va_stride = (pipeline_slot as u64) * 0x4000;
        let inst_va = self.instance_buffer_gpu_va + slot_va_stride;

        if slot.batch.dispatches.len() != FULL_FRAME_STAGE_COUNT {
            slot.batch.dispatches.clear();
            for (i, &stage) in ForeplaySatinStage::FULL_FRAME.iter().enumerate() {
                slot.batch.dispatches.push(SatinStageDispatch {
                    stage,
                    qmd_gpu_va: self.base_qmd_gpu_va + (i as u64) * 0x100,
                    root_gpu_va: self.base_root_gpu_va + slot_va_stride + (i as u64) * 0x400,
                    root_table: SatinRootTable {
                        workgroups: [0, 0, 1],
                        words: [0; 160],
                    },
                    qmd: None,
                });
            }
        }

        for (i, dispatch) in slot.batch.dispatches.iter_mut().enumerate() {
            let root = &mut dispatch.root_table;
            root.workgroups = [wg_x, wg_y, 1];
            root.words[0] = wg_x;
            root.words[1] = wg_y;
            root.words[2] = 1;
            root.words[4] = self.viewport_width;
            root.words[5] = self.viewport_height;
            root.words[6] = i as u32;
            root.words[7] = fence_value;
            root.words[8] = instances_updated as u32;
            root.words[9] = kernel_hashes[i] as u32;
            root.words[10] = (kernel_hashes[i] >> 32) as u32;

            // Bind per-slot SoA instance buffer GPU VA at buffer slot 0
            root.words[64] = inst_va as u32;
            root.words[65] = (inst_va >> 32) as u32;
            root.words[128] = inst_bytes;

            // Late-latch the freshest HID camera pose right into the inline 0x280 B root table.
            self.camera.patch_root_table(root);
        }

        // Encode Ampere pushbuffer directly into the pre-allocated Vec<u32> (0 heap allocs).
        let flush_shader_caches = self.shader_cache_dirty;
        encode_batch_in_place(
            &mut slot.batch,
            self.semaphore_gpu_va,
            fence_value,
            flush_shader_caches,
        );
        self.shader_cache_dirty = false;
        let cpu_prep_us = frame_start.elapsed().as_secs_f64() * 1_000_000.0;

        // 4. Submit 8-stage frame batch via SatinPlatformBridge (0 syscalls on SexOS).
        let submit_start = Instant::now();
        let doorbell_receipt = self.bridge.submit_full_frame(pushbuf_gpu_va, &slot.batch)?;
        let submit_us = submit_start.elapsed().as_secs_f64() * 1_000_000.0;
        let total_frame_us = frame_start.elapsed().as_secs_f64() * 1_000_000.0;

        let projected_fps = if total_frame_us > 0.0 {
            1_000_000.0 / total_frame_us
        } else {
            1_000_000.0
        };

        self.arena.advance_slot();

        Ok(FrameBudgetReceipt {
            frame_index,
            pipeline_slot,
            instances_updated,
            cpu_prep_us,
            submit_us,
            total_frame_us,
            syscalls_invoked: doorbell_receipt.syscalls_invoked,
            pso_hitches,
            warm_kernel_hits,
            projected_fps,
            gpfifo_entry: doorbell_receipt.gpfifo_entry,
            gp_put: doorbell_receipt.gp_put,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_platform::{HostSatinDoorbell, HostTarget};

    const TEST_WGSL_TEMPLATE: &str = r#"
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lights: u32 = ACTIVE_LIGHT_COUNT;
    let mat_mask: u32 = MATERIAL_CLASS_MASK;
    let cull: u32 = CULL_MODE_BITS;
    if (ENABLE_RESTIR) {
        // ReSTIR DI reservoir resampling
    }
    if (ENABLE_FNTC_INLINE) {
        // FNTC inline neural texture decode
    }
}
"#;

    #[test]
    fn late_latch_camera_patches_root_table_preserving_abi_regions() {
        let mut root = SatinRootTable::encode(
            [240, 135, 1],
            &[1920, 1080, 7, 42],
            &[(0x0040_0000_u64, 262_144)],
        );

        let pre_sim_vp = Mat4::from_translation(Vec3::new(0.0, 0.0, -5.0));
        let mut cam = LateLatchCamera::new(pre_sim_vp, Vec3::new(0.0, 2.0, 5.0));

        // Simulate a fresh user-mode HID mouse/headset sample arriving right before doorbell submit.
        let hid_vp =
            Mat4::from_rotation_y(0.15) * Mat4::from_translation(Vec3::new(1.25, -0.5, -5.2));
        let hid_pos = Vec3::new(1.25, 2.5, 4.8);
        cam.apply_hid_override(hid_vp, hid_pos, 987_654_321_012, 180);
        cam.patch_root_table(&mut root);

        // Verify exact round-trip of the late-latched camera payload.
        let (decoded_vp, decoded_pos, decoded_seq, decoded_delta_us) =
            LateLatchCamera::read_from_root_table(&root);
        assert_eq!(decoded_vp, hid_vp);
        assert_eq!(decoded_pos, hid_pos);
        assert_eq!(decoded_seq, 987_654_321_012);
        assert_eq!(decoded_delta_us, 180);

        // Verify workgroups, push constants, and buffer VA/size slots were untouched.
        assert_eq!(root.words[0], 240);
        assert_eq!(root.words[1], 135);
        assert_eq!(root.words[2], 1);
        assert_eq!(root.words[4], 1920);
        assert_eq!(root.words[5], 1080);
        assert_eq!(root.words[6], 7);
        assert_eq!(root.words[7], 42);
        assert_eq!(root.buffer_va(0), 0x0040_0000);
        assert_eq!(root.buffer_size(0), 262_144);
    }

    #[test]
    fn pipelined_frame_arena_rotates_three_slots_without_reallocating() {
        let mut arena = PipelinedFrameArena::new(1024);
        assert_eq!(PIPELINE_STAGES, 3);
        assert_eq!(arena.max_instances(), 1024);
        assert_eq!(arena.current_slot_index(), 0);
        assert_eq!(arena.stage_slot_indices(), (0, 2, 1));
        assert_eq!(arena.role_for_slot(0), PipelineStageRole::Sim);
        assert_eq!(arena.role_for_slot(2), PipelineStageRole::CullVisBuf);
        assert_eq!(arena.role_for_slot(1), PipelineStageRole::ShadePresent);

        // Record initial heap buffer capacities/pointers across all 3 slots.
        let initial_caps: [(usize, usize); PIPELINE_STAGES] = std::array::from_fn(|i| {
            let s = arena.slot(i);
            (
                s.batch.dispatches.capacity(),
                s.batch.pushbuf_words.capacity(),
            )
        });
        for (disp_cap, push_cap) in initial_caps {
            assert!(disp_cap >= FULL_FRAME_STAGE_COUNT);
            assert!(push_cap >= PUSHBUF_CAPACITY_WORDS);
        }

        // Rotate through 9 frames (3 full triple-buffer cycles).
        for step in 0..9u64 {
            let expected_slot = (step as usize) % PIPELINE_STAGES;
            assert_eq!(arena.current_slot_index(), expected_slot);
            let slot = arena.current_slot_mut();
            let updated = slot.transforms.step_in_place(512, 0.001);
            assert_eq!(updated, 512);
            let (next_slot, counter) = arena.advance_slot();
            assert_eq!(next_slot, ((step as usize) + 1) % PIPELINE_STAGES);
            assert_eq!(counter, step + 1);
        }

        // Capacities must remain identical (zero steady-state reallocation).
        for (i, (disp_cap, push_cap)) in initial_caps.iter().enumerate() {
            let s = arena.slot(i);
            assert_eq!(s.batch.dispatches.capacity(), *disp_cap);
            assert_eq!(s.batch.pushbuf_words.capacity(), *push_cap);
        }
    }

    #[test]
    fn in_place_pushbuffer_encoding_matches_satin_frame_batch_build_bit_for_bit() {
        let sexos_transport = HostSatinDoorbell::new(HostTarget::SexOsSilkUserspace, 64);
        let bridge = SatinPlatformBridge::with_capacity(64, 0xCAFE, sexos_transport);
        let mut engine = FrameBudget1000FpsEngine::new(bridge, 128);
        engine.warm_all_stages(TEST_WGSL_TEMPLATE);

        let _ = engine
            .execute_pipelined_frame(0.001, 128, 0x0030_0000)
            .expect("frame 0 must succeed");

        let slot0 = engine.arena().slot(0);
        let reference = SatinFrameBatch::build(
            slot0.batch.dispatches.clone(),
            slot0.batch.semaphore_gpu_va,
            slot0.batch.fence_value,
        );
        assert_eq!(slot0.batch.pushbuf_words, reference.pushbuf_words);
    }

    #[test]
    fn benchmark_1000_frames_4096_instances_sexos_zero_syscall_and_desktop_parity() {
        const FRAMES: usize = 1_000;
        const INSTANCES: usize = 4_096;
        const PUSHBUF_VA: u64 = 0x0030_0000;

        let sexos_transport = HostSatinDoorbell::new(HostTarget::SexOsSilkUserspace, 256);
        let sexos_bridge = SatinPlatformBridge::with_capacity(256, 0xFACE, sexos_transport);
        let mut sexos_engine = FrameBudget1000FpsEngine::new(sexos_bridge, INSTANCES);
        assert_eq!(sexos_engine.warm_all_stages(TEST_WGSL_TEMPLATE), 8);
        assert!(sexos_engine.is_warmed());

        // Capture pre-loop buffer pointers/capacities across all 3 slots to prove 0 reallocs.
        let slot_ptrs: [(*const SatinStageDispatch, *const u32, usize, usize); PIPELINE_STAGES] =
            std::array::from_fn(|i| {
                let s = sexos_engine.arena().slot(i);
                (
                    s.batch.dispatches.as_ptr(),
                    s.batch.pushbuf_words.as_ptr(),
                    s.batch.dispatches.capacity(),
                    s.batch.pushbuf_words.capacity(),
                )
            });

        let mut total_syscalls = 0u64;
        let mut total_pso_hitches = 0u64;
        let mut total_frame_us = 0.0_f64;
        let mut first_sexos_entry = 0u64;
        let mut first_sexos_gp_put = 0u32;

        for frame in 0..FRAMES {
            // Inject fresh late-latch HID camera pose every frame.
            let yaw = (frame as f32) * 0.002;
            sexos_engine.camera_mut().apply_hid_override(
                Mat4::from_rotation_y(yaw),
                Vec3::new(yaw.sin(), 2.0, 5.0),
                frame as u64 + 1,
                120,
            );

            let receipt = sexos_engine
                .execute_pipelined_frame(0.001, INSTANCES, PUSHBUF_VA)
                .expect("1000 FPS SexOS frame must succeed");

            assert_eq!(receipt.frame_index, frame as u64);
            assert_eq!(receipt.pipeline_slot, frame % PIPELINE_STAGES);
            assert_eq!(receipt.instances_updated, INSTANCES);
            assert_eq!(receipt.warm_kernel_hits, FULL_FRAME_STAGE_COUNT);
            assert_eq!(receipt.syscalls_invoked, 0);
            assert_eq!(receipt.pso_hitches, 0);

            if frame == 0 {
                first_sexos_entry = receipt.gpfifo_entry;
                first_sexos_gp_put = receipt.gp_put;
            }

            total_syscalls += receipt.syscalls_invoked;
            total_pso_hitches += receipt.pso_hitches;
            total_frame_us += receipt.total_frame_us;
        }

        // Verify zero reallocations across all 1,000 frames in all 3 ring slots.
        for (i, &(disp_ptr, push_ptr, disp_cap, push_cap)) in slot_ptrs.iter().enumerate() {
            let s = sexos_engine.arena().slot(i);
            assert_eq!(s.batch.dispatches.as_ptr(), disp_ptr);
            assert_eq!(s.batch.pushbuf_words.as_ptr(), push_ptr);
            assert_eq!(s.batch.dispatches.capacity(), disp_cap);
            assert_eq!(s.batch.pushbuf_words.capacity(), push_cap);
        }

        let avg_frame_us = total_frame_us / (FRAMES as f64);
        let avg_projected_fps = 1_000_000.0 / avg_frame_us;

        assert_eq!(total_syscalls, 0);
        assert_eq!(sexos_engine.bridge().ring().syscalls_invoked, 0);
        assert_eq!(sexos_engine.bridge().transport().total_syscalls(), 0);
        assert_eq!(
            sexos_engine.bridge().transport().total_submits(),
            FRAMES as u64
        );
        assert_eq!(total_pso_hitches, 0);
        assert_eq!(sexos_engine.specializer().pso_hitches, 0);
        assert!(
            avg_frame_us < 1_000.0,
            "average CPU+submit frame time must stay well under 1,000 us (got {avg_frame_us:.2} us)"
        );
        assert!(
            avg_projected_fps > 1_000.0,
            "projected FPS must exceed 1,000 FPS (got {avg_projected_fps:.1} FPS)"
        );

        // Desktop host GPFIFO parity test: identical GPFIFO entry and gp_put on LinuxDesktop.
        let desktop_transport = HostSatinDoorbell::new(HostTarget::LinuxDesktop, 256);
        let desktop_bridge = SatinPlatformBridge::with_capacity(256, 0xFACE, desktop_transport);
        let mut desktop_engine = FrameBudget1000FpsEngine::new(desktop_bridge, INSTANCES);
        desktop_engine.warm_all_stages(TEST_WGSL_TEMPLATE);
        desktop_engine.camera_mut().apply_hid_override(
            Mat4::from_rotation_y(0.0),
            Vec3::new(0.0, 2.0, 5.0),
            1,
            120,
        );

        let desktop_receipt = desktop_engine
            .execute_pipelined_frame(0.001, INSTANCES, PUSHBUF_VA)
            .expect("desktop parity frame must succeed");

        assert_eq!(desktop_receipt.gpfifo_entry, first_sexos_entry);
        assert_eq!(desktop_receipt.gp_put, first_sexos_gp_put);
        assert_eq!(desktop_receipt.syscalls_invoked, 1);
        assert_eq!(desktop_receipt.pso_hitches, 0);
        assert_eq!(desktop_receipt.warm_kernel_hits, FULL_FRAME_STAGE_COUNT);
    }
}
