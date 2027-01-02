// SPDX-License-Identifier: MPL-2.0
//! Zero-readback `wgpu` compute pass wrapper for the Arbor Nanite-2 WorkGraph pipeline (`MPL-2.0`).
//!
//! Wraps the verified WGSL shaders and GPU data layouts defined in
//! [`crate::arbor_nanite_gpu`]:
//! - Stage 1 (`cs_arbor_cull_stands` -> `cs_arbor_finalize_cull_indirect`) using
//!   [`WGSL_WORKGRAPH_ARBOR_CULL`].
//! - Stage 2 (`cs_arbor_expand_portable` -> `cs_arbor_finalize_expand_indirect_portable`) using
//!   [`WGSL_WORKGRAPH_ARBOR_EXPAND_PORTABLE`] over ping-pong node queues `[A, B]` and
//!   `dispatch_workgroups_indirect` for depths `0..=max_depth`.
//!
//! Zero per-frame allocations inside [`ArborWorkGraphPass::encode`], zero GPU->CPU readbacks on
//! the live encode path, zero `unsafe` code, and zero new dependencies.

use std::mem::{offset_of, size_of};
use std::sync::atomic::{AtomicU32, Ordering};

use wgpu::util::DeviceExt;

use crate::arbor_nanite_gpu::{
    ARBOR_MAX_WORKGRAPH_DEPTH, ArborDispatchIndirectArgs, ArborWorkGraphUniforms,
    ArborWorkQueueItemGpu, CanopyGaussianSplat48, CubicHermiteSegmentGpu, SeedToStandInstance,
    StandCrownEnvelopeGpu, WGSL_ARBOR_SHARED_LIB, WGSL_WORKGRAPH_ARBOR_CULL,
    WGSL_WORKGRAPH_ARBOR_EXPAND_PORTABLE,
};

/// Byte offset of `ArborWorkGraphUniforms::counts_depth_ring` (`[stand_count, depth, ring_cap, q_cap]`).
const UNIFORM_COUNTS_OFFSET: usize = offset_of!(ArborWorkGraphUniforms, counts_depth_ring);
/// Byte offset of `ArborWorkGraphUniforms::counts_depth_ring[1]` (`current_depth`).
const UNIFORM_DEPTH_OFFSET: u64 = (UNIFORM_COUNTS_OFFSET + 4) as u64;
/// Byte size of `ArborQueueCounter` (`count`, `ring_cursor`, `_pad0`, `_pad1`).
const QUEUE_COUNTER_BYTES: u64 = 16;

// Compile-time layout invariants matching `arbor_nanite_gpu.rs` WGSL structs.
const _: () = assert!(size_of::<SeedToStandInstance>() == 32);
const _: () = assert!(size_of::<StandCrownEnvelopeGpu>() == 32);
const _: () = assert!(size_of::<ArborWorkQueueItemGpu>() == 32);
const _: () = assert!(size_of::<CubicHermiteSegmentGpu>() == 64);
const _: () = assert!(size_of::<CanopyGaussianSplat48>() == 48);
const _: () = assert!(size_of::<CubicHermiteSegmentGpu>() >= size_of::<CanopyGaussianSplat48>());
const _: () = assert!(size_of::<ArborDispatchIndirectArgs>() == 16);
const _: () = assert!(size_of::<ArborWorkGraphUniforms>() == 144);
const _: () = assert!(UNIFORM_COUNTS_OFFSET == 112);

/// Capacity and depth bounds for [`ArborWorkGraphPass`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArborWorkGraphConfig {
    /// Maximum number of `SeedToStandInstance` / `StandCrownEnvelopeGpu` entries allocated.
    pub max_stands: u32,
    /// Maximum number of `ArborWorkQueueItemGpu` entries per ping-pong queue (`[A, B]`).
    pub max_nodes_per_queue: u32,
    /// Maximum inclusive WorkGraph expansion depth (`0..=max_depth`, clamped to `ARBOR_MAX_WORKGRAPH_DEPTH`).
    pub max_depth: u32,
    /// Maximum number of output elements allocated in the ring/splat buffer (`CubicHermiteSegmentGpu` stride).
    pub max_splats: u32,
}

impl Default for ArborWorkGraphConfig {
    fn default() -> Self {
        Self {
            max_stands: 65_536,
            max_nodes_per_queue: 262_144,
            max_depth: ARBOR_MAX_WORKGRAPH_DEPTH,
            max_splats: 262_144,
        }
    }
}

impl ArborWorkGraphConfig {
    /// Returns a validated copy with non-zero buffer capacities and `max_depth <= ARBOR_MAX_WORKGRAPH_DEPTH`.
    #[inline]
    #[must_use]
    pub const fn normalized(self) -> Self {
        let max_stands = if self.max_stands == 0 {
            1
        } else {
            self.max_stands
        };
        let max_nodes_per_queue = if self.max_nodes_per_queue == 0 {
            1
        } else {
            self.max_nodes_per_queue
        };
        let max_depth = if self.max_depth > ARBOR_MAX_WORKGRAPH_DEPTH {
            ARBOR_MAX_WORKGRAPH_DEPTH
        } else {
            self.max_depth
        };
        let max_splats = if self.max_splats == 0 {
            1
        } else {
            self.max_splats
        };
        Self {
            max_stands,
            max_nodes_per_queue,
            max_depth,
            max_splats,
        }
    }

    /// Computes persistent buffer footprint statistics for this configuration (portable path).
    #[inline]
    #[must_use]
    pub const fn compute_stats(self, uses_subgroup_fastpath: bool) -> ArborWorkGraphStats {
        let cfg = self.normalized();
        let queue_bytes = (cfg.max_nodes_per_queue as u64)
            * (size_of::<ArborWorkQueueItemGpu>() as u64)
            * 2;
        let splat_bytes = (cfg.max_splats as u64) * (size_of::<CubicHermiteSegmentGpu>() as u64);
        ArborWorkGraphStats {
            max_stands: cfg.max_stands,
            max_depth: cfg.max_depth,
            queue_bytes,
            splat_bytes,
            uses_subgroup_fastpath,
        }
    }
}

/// Memory and dispatch telemetry for [`ArborWorkGraphPass`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArborWorkGraphStats {
    pub max_stands: u32,
    pub max_depth: u32,
    /// Combined byte size of both ping-pong node queues (`queue_a + queue_b`).
    pub queue_bytes: u64,
    /// Byte size of the output ring/splat buffer (`max_splats * size_of::<CubicHermiteSegmentGpu>()`).
    pub splat_bytes: u64,
    /// `true` when the active expansion pipeline uses `enable subgroups;` wave compaction.
    /// [`ArborWorkGraphPass::new`] currently binds the portable Blelloch workgroup prefix-sum pipeline.
    pub uses_subgroup_fastpath: bool,
}

/// Persistent GPU compute pass driving the Arbor Nanite-2 depth-bounded WorkGraph with zero readback.
#[derive(Debug)]
pub struct ArborWorkGraphPass {
    config: ArborWorkGraphConfig,
    cull_bgl: wgpu::BindGroupLayout,
    expand_bgl: wgpu::BindGroupLayout,
    cull_pipe: wgpu::ComputePipeline,
    cull_finalize_pipe: wgpu::ComputePipeline,
    expand_pipe: wgpu::ComputePipeline,
    expand_finalize_pipe: wgpu::ComputePipeline,
    uniform_buf: wgpu::Buffer,
    depth_constants_buf: wgpu::Buffer,
    zero_meta_buf: wgpu::Buffer,
    init_indirect_buf: wgpu::Buffer,
    stands_buf: wgpu::Buffer,
    envelopes_buf: wgpu::Buffer,
    node_queues: [wgpu::Buffer; 2],
    queue_metas: [wgpu::Buffer; 2],
    indirect_args: [wgpu::Buffer; 2],
    ring_segments_buf: wgpu::Buffer,
    bg_cull: wgpu::BindGroup,
    bg_expand_ab: wgpu::BindGroup,
    bg_expand_ba: wgpu::BindGroup,
    stand_count: AtomicU32,
}

impl ArborWorkGraphPass {
    /// Explicit `@group(0)` bind group layout entries for `WGSL_WORKGRAPH_ARBOR_CULL`.
    ///
    /// Mirrors `arbor_nanite_gpu.rs` bindings verbatim:
    /// - `0`: `uniform` `ArborWorkGraphUniforms` (`u_wg`)
    /// - `1`: `storage (read)` `array<SeedToStandInstance>` (`stands`)
    /// - `2`: `storage (read)` `array<StandCrownEnvelopeGpu>` (`envelopes`)
    /// - `3`: `storage (read_write)` `array<ArborWorkQueueItemGpu>` (`queue_a`)
    /// - `4`: `storage (read_write)` `ArborQueueCounter` (`queue_a_meta`)
    /// - `5`: `storage (read_write)` `ArborDispatchIndirectArgs` (`indirect_a`)
    #[must_use]
    pub fn cull_bgl_entries() -> Vec<wgpu::BindGroupLayoutEntry> {
        vec![
            buffer_bgl_entry(0, wgpu::BufferBindingType::Uniform),
            buffer_bgl_entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
            buffer_bgl_entry(2, wgpu::BufferBindingType::Storage { read_only: true }),
            buffer_bgl_entry(3, wgpu::BufferBindingType::Storage { read_only: false }),
            buffer_bgl_entry(4, wgpu::BufferBindingType::Storage { read_only: false }),
            buffer_bgl_entry(5, wgpu::BufferBindingType::Storage { read_only: false }),
        ]
    }

    /// Explicit `@group(0)` bind group layout entries for `WGSL_WORKGRAPH_ARBOR_EXPAND_PORTABLE`
    /// (and the binding-compatible subgroup fastpath `WGSL_WORKGRAPH_ARBOR_EXPAND`).
    ///
    /// Mirrors `arbor_nanite_gpu.rs` bindings verbatim:
    /// - `0`: `uniform` `ArborWorkGraphUniforms` (`u_wg`)
    /// - `1`: `storage (read)` `array<ArborWorkQueueItemGpu>` (`in_queue`)
    /// - `2`: `storage (read)` `ArborQueueCounter` (`in_meta`)
    /// - `3`: `storage (read_write)` `array<ArborWorkQueueItemGpu>` (`out_queue`)
    /// - `4`: `storage (read_write)` `ArborQueueCounter` (`out_meta`)
    /// - `5`: `storage (read_write)` `array<CubicHermiteSegmentGpu>` (`ring_segments`)
    /// - `6`: `storage (read_write)` `ArborDispatchIndirectArgs` (`out_indirect`)
    #[must_use]
    pub fn expand_bgl_entries() -> Vec<wgpu::BindGroupLayoutEntry> {
        vec![
            buffer_bgl_entry(0, wgpu::BufferBindingType::Uniform),
            buffer_bgl_entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
            buffer_bgl_entry(2, wgpu::BufferBindingType::Storage { read_only: true }),
            buffer_bgl_entry(3, wgpu::BufferBindingType::Storage { read_only: false }),
            buffer_bgl_entry(4, wgpu::BufferBindingType::Storage { read_only: false }),
            buffer_bgl_entry(5, wgpu::BufferBindingType::Storage { read_only: false }),
            buffer_bgl_entry(6, wgpu::BufferBindingType::Storage { read_only: false }),
        ]
    }

    /// Allocates persistent buffers, explicit bind group layouts, bind groups, and compute pipelines.
    #[must_use]
    pub fn new(device: &wgpu::Device, config: ArborWorkGraphConfig) -> Self {
        let config = config.normalized();

        let cull_entries = Self::cull_bgl_entries();
        let expand_entries = Self::expand_bgl_entries();

        let cull_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("arbor_wg_cull_bgl"),
            entries: &cull_entries,
        });
        let expand_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("arbor_wg_expand_bgl"),
            entries: &expand_entries,
        });

        let cull_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("arbor_wg_cull_pl"),
            bind_group_layouts: &[Some(&cull_bgl)],
            immediate_size: 0,
        });
        let expand_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("arbor_wg_expand_pl"),
            bind_group_layouts: &[Some(&expand_bgl)],
            immediate_size: 0,
        });

        let cull_src = format!("{WGSL_ARBOR_SHARED_LIB}\n{WGSL_WORKGRAPH_ARBOR_CULL}");
        let expand_src = format!("{WGSL_ARBOR_SHARED_LIB}\n{WGSL_WORKGRAPH_ARBOR_EXPAND_PORTABLE}");

        let sm_cull = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("arbor_wg_cull_wgsl"),
            source: wgpu::ShaderSource::Wgsl(cull_src.into()),
        });
        let sm_expand = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("arbor_wg_expand_portable_wgsl"),
            source: wgpu::ShaderSource::Wgsl(expand_src.into()),
        });

        let cull_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_arbor_cull_stands"),
            layout: Some(&cull_pl),
            module: &sm_cull,
            entry_point: Some("cs_arbor_cull_stands"),
            compilation_options: Default::default(),
            cache: None,
        });
        let cull_finalize_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_arbor_finalize_cull_indirect"),
            layout: Some(&cull_pl),
            module: &sm_cull,
            entry_point: Some("cs_arbor_finalize_cull_indirect"),
            compilation_options: Default::default(),
            cache: None,
        });
        let expand_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_arbor_expand_portable"),
            layout: Some(&expand_pl),
            module: &sm_expand,
            entry_point: Some("cs_arbor_expand_portable"),
            compilation_options: Default::default(),
            cache: None,
        });
        let expand_finalize_pipe =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("cs_arbor_finalize_expand_indirect_portable"),
                layout: Some(&expand_pl),
                module: &sm_expand,
                entry_point: Some("cs_arbor_finalize_expand_indirect_portable"),
                compilation_options: Default::default(),
                cache: None,
            });

        let default_uniforms = ArborWorkGraphUniforms {
            frustum_planes: [[0.0; 4]; 6],
            cam_pos_max_dist: [0.0, 0.0, 0.0, 0.0],
            counts_depth_ring: [0, 0, config.max_splats, config.max_nodes_per_queue],
            wind_time: [0.0; 4],
        };
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("arbor_wg_uniforms"),
            contents: bytemuck::bytes_of(&default_uniforms),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let depth_words: Vec<u32> = (0..=config.max_depth).collect();
        let depth_constants_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("arbor_wg_depth_constants"),
            contents: bytemuck::cast_slice(&depth_words),
            usage: wgpu::BufferUsages::COPY_SRC,
        });

        let zero_meta = [0u32; 4];
        let zero_meta_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("arbor_wg_zero_meta"),
            contents: bytemuck::cast_slice(&zero_meta),
            usage: wgpu::BufferUsages::COPY_SRC,
        });

        let init_indirect = ArborDispatchIndirectArgs {
            x: 1,
            y: 1,
            z: 1,
            _pad: 0,
        };
        let init_indirect_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("arbor_wg_init_indirect"),
            contents: bytemuck::bytes_of(&init_indirect),
            usage: wgpu::BufferUsages::COPY_SRC,
        });

        let stands_bytes = u64::from(config.max_stands) * (size_of::<SeedToStandInstance>() as u64);
        let envelopes_bytes =
            u64::from(config.max_stands) * (size_of::<StandCrownEnvelopeGpu>() as u64);
        let single_queue_bytes =
            u64::from(config.max_nodes_per_queue) * (size_of::<ArborWorkQueueItemGpu>() as u64);
        let ring_bytes =
            u64::from(config.max_splats) * (size_of::<CubicHermiteSegmentGpu>() as u64);

        let stands_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("arbor_wg_stands"),
            size: stands_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let envelopes_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("arbor_wg_envelopes"),
            size: envelopes_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let queue_a = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("arbor_wg_queue_a"),
            size: single_queue_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let queue_b = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("arbor_wg_queue_b"),
            size: single_queue_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let meta_a = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("arbor_wg_meta_a"),
            contents: bytemuck::cast_slice(&zero_meta),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        });
        let meta_b = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("arbor_wg_meta_b"),
            contents: bytemuck::cast_slice(&zero_meta),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        });

        let ind_a = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("arbor_wg_indirect_a"),
            contents: bytemuck::bytes_of(&init_indirect),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST,
        });
        let ind_b = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("arbor_wg_indirect_b"),
            contents: bytemuck::bytes_of(&init_indirect),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST,
        });

        let ring_segments_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("arbor_wg_ring_segments"),
            size: ring_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let bg_cull = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("arbor_wg_bg_cull"),
            layout: &cull_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: stands_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: envelopes_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: queue_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: meta_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: ind_a.as_entire_binding(),
                },
            ],
        });

        let make_expand_bg = |label: &str,
                              in_q: &wgpu::Buffer,
                              in_m: &wgpu::Buffer,
                              out_q: &wgpu::Buffer,
                              out_m: &wgpu::Buffer,
                              out_ind: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &expand_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: in_q.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: in_m.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: out_q.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: out_m.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: ring_segments_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: out_ind.as_entire_binding(),
                    },
                ],
            })
        };

        let bg_expand_ab = make_expand_bg(
            "arbor_wg_bg_expand_ab",
            &queue_a,
            &meta_a,
            &queue_b,
            &meta_b,
            &ind_b,
        );
        let bg_expand_ba = make_expand_bg(
            "arbor_wg_bg_expand_ba",
            &queue_b,
            &meta_b,
            &queue_a,
            &meta_a,
            &ind_a,
        );

        Self {
            config,
            cull_bgl,
            expand_bgl,
            cull_pipe,
            cull_finalize_pipe,
            expand_pipe,
            expand_finalize_pipe,
            uniform_buf,
            depth_constants_buf,
            zero_meta_buf,
            init_indirect_buf,
            stands_buf,
            envelopes_buf,
            node_queues: [queue_a, queue_b],
            queue_metas: [meta_a, meta_b],
            indirect_args: [ind_a, ind_b],
            ring_segments_buf,
            bg_cull,
            bg_expand_ab,
            bg_expand_ba,
            stand_count: AtomicU32::new(0),
        }
    }

    /// Uploads stand instances and crown envelopes, clamped safely to `config.max_stands`.
    pub fn upload_stands(
        &self,
        queue: &wgpu::Queue,
        stands: &[SeedToStandInstance],
        envelopes: &[StandCrownEnvelopeGpu],
    ) {
        let cap = self.config.max_stands as usize;
        let stand_count = stands.len().min(cap);
        let env_count = envelopes.len().min(cap);
        if stand_count > 0 {
            queue.write_buffer(
                &self.stands_buf,
                0,
                bytemuck::cast_slice(&stands[..stand_count]),
            );
        }
        if env_count > 0 {
            queue.write_buffer(
                &self.envelopes_buf,
                0,
                bytemuck::cast_slice(&envelopes[..env_count]),
            );
        }
        self.stand_count
            .store(stand_count.min(env_count) as u32, Ordering::Relaxed);
    }

    /// Uploads `ArborWorkGraphUniforms` bytes prior to [`Self::encode`] with capacity clamping.
    ///
    /// Keeps [`Self::encode`] pure command encoding with zero queue writes or per-frame allocations.
    pub fn update_params(&self, queue: &wgpu::Queue, frame_params_bytes: &[u8]) {
        if frame_params_bytes.is_empty() {
            return;
        }
        let mut staged = [0u8; size_of::<ArborWorkGraphUniforms>()];
        let copy_len = frame_params_bytes.len().min(staged.len());
        staged[..copy_len].copy_from_slice(&frame_params_bytes[..copy_len]);

        // Sanitize non-finite f32 lanes in frustum_planes (0..96), cam_pos_max_dist (96..112),
        // and wind_time (128..144) so NaN/Inf uniforms never corrupt GPU culling or expansion.
        sanitize_f32_lanes_le(&mut staged, 0, 96);
        sanitize_f32_lanes_le(&mut staged, 96, 112);
        sanitize_f32_lanes_le(&mut staged, 128, 144);
        let max_dist = f32::from_le_bytes([staged[108], staged[109], staged[110], staged[111]]);
        if !max_dist.is_finite() || max_dist < 0.0 {
            staged[108..112].copy_from_slice(&0.0f32.to_le_bytes());
        }

        if copy_len >= UNIFORM_COUNTS_OFFSET + 16 {
            let stand_count = read_u32_le(&staged, UNIFORM_COUNTS_OFFSET).min(self.config.max_stands);
            let raw_ring_cap = read_u32_le(&staged, UNIFORM_COUNTS_OFFSET + 8);
            let raw_q_cap = read_u32_le(&staged, UNIFORM_COUNTS_OFFSET + 12);
            let ring_cap = if raw_ring_cap == 0 {
                self.config.max_splats
            } else {
                raw_ring_cap.min(self.config.max_splats)
            };
            let q_cap = if raw_q_cap == 0 {
                self.config.max_nodes_per_queue
            } else {
                raw_q_cap.min(self.config.max_nodes_per_queue)
            };

            write_u32_le(&mut staged, UNIFORM_COUNTS_OFFSET, stand_count);
            write_u32_le(&mut staged, UNIFORM_COUNTS_OFFSET + 8, ring_cap);
            write_u32_le(&mut staged, UNIFORM_COUNTS_OFFSET + 12, q_cap);
            self.stand_count.store(stand_count, Ordering::Relaxed);
        }

        queue.write_buffer(&self.uniform_buf, 0, &staged);
    }

    /// Encodes the full cull -> finalize -> depth `0..=max_depth` ping-pong
    /// `dispatch_workgroups_indirect` -> finalize WorkGraph loop with zero CPU readback.
    ///
    /// Call [`Self::update_params`] beforehand to upload `frame_params_bytes` into the uniform
    /// buffer; if `frame_params_bytes` contains at least `counts_depth_ring.x` (`>= 116` bytes),
    /// its clamped stand count is used directly for sizing the cull dispatch.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder, frame_params_bytes: &[u8]) {
        let stand_count = if frame_params_bytes.len() >= UNIFORM_COUNTS_OFFSET + 4 {
            read_u32_le(frame_params_bytes, UNIFORM_COUNTS_OFFSET).min(self.config.max_stands)
        } else {
            self.stand_count
                .load(Ordering::Relaxed)
                .min(self.config.max_stands)
        };
        let cull_groups = stand_count.div_ceil(64).max(1);

        // Reset both queue counters and indirect dispatch args on the GPU timeline.
        encoder.copy_buffer_to_buffer(
            &self.zero_meta_buf,
            0,
            &self.queue_metas[0],
            0,
            QUEUE_COUNTER_BYTES,
        );
        encoder.copy_buffer_to_buffer(
            &self.zero_meta_buf,
            0,
            &self.queue_metas[1],
            0,
            QUEUE_COUNTER_BYTES,
        );
        encoder.copy_buffer_to_buffer(&self.init_indirect_buf, 0, &self.indirect_args[0], 0, 16);
        encoder.copy_buffer_to_buffer(&self.init_indirect_buf, 0, &self.indirect_args[1], 0, 16);

        // Stage 1: cull stands -> queue_a, then finalize indirect_a.
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("arbor_wg_cull"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.cull_pipe);
            pass.set_bind_group(0, &self.bg_cull, &[]);
            pass.dispatch_workgroups(cull_groups, 1, 1);

            pass.set_pipeline(&self.cull_finalize_pipe);
            pass.set_bind_group(0, &self.bg_cull, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }

        // Stage 2: depth 0..=max_depth ping-pong expansion with GPU-timeline cursor handoff.
        for depth in 0..=self.config.max_depth {
            let (use_ab, _, _) = ping_pong_step(depth);
            let (src_meta, dst_meta, src_indirect, expand_bg) = if use_ab {
                (
                    &self.queue_metas[0],
                    &self.queue_metas[1],
                    &self.indirect_args[0],
                    &self.bg_expand_ab,
                )
            } else {
                (
                    &self.queue_metas[1],
                    &self.queue_metas[0],
                    &self.indirect_args[1],
                    &self.bg_expand_ba,
                )
            };

            // Reset destination queue count to 0 while carrying ring_cursor forward.
            encoder.copy_buffer_to_buffer(&self.zero_meta_buf, 0, dst_meta, 0, 4);
            encoder.copy_buffer_to_buffer(src_meta, 4, dst_meta, 4, 4);
            // Update `u_wg.counts_depth_ring.y` (`current_depth`) on the GPU timeline.
            encoder.copy_buffer_to_buffer(
                &self.depth_constants_buf,
                u64::from(depth) * 4,
                &self.uniform_buf,
                UNIFORM_DEPTH_OFFSET,
                4,
            );

            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("arbor_wg_expand"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.expand_pipe);
            pass.set_bind_group(0, expand_bg, &[]);
            pass.dispatch_workgroups_indirect(src_indirect, 0);

            pass.set_pipeline(&self.expand_finalize_pipe);
            pass.set_bind_group(0, expand_bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
    }

    /// Output ring buffer populated at binding 5 (`array<CubicHermiteSegmentGpu>`, sized for `max_splats`).
    #[inline]
    #[must_use]
    pub fn output_splats_buffer(&self) -> &wgpu::Buffer {
        &self.ring_segments_buf
    }

    /// Returns memory footprint and backend flags for this pass.
    #[inline]
    #[must_use]
    pub fn stats(&self) -> ArborWorkGraphStats {
        self.config.compute_stats(false)
    }

    /// Explicit `@group(0)` bind group layout for the cull stage.
    #[inline]
    #[must_use]
    pub fn cull_bgl(&self) -> &wgpu::BindGroupLayout {
        &self.cull_bgl
    }

    /// Explicit `@group(0)` bind group layout for the expand stage.
    #[inline]
    #[must_use]
    pub fn expand_bgl(&self) -> &wgpu::BindGroupLayout {
        &self.expand_bgl
    }

    /// Persistent ping-pong node queue buffers `[queue_a, queue_b]`.
    #[inline]
    #[must_use]
    pub fn node_queue_buffers(&self) -> &[wgpu::Buffer; 2] {
        &self.node_queues
    }

    /// Persistent indirect dispatch argument buffers `[indirect_a, indirect_b]`.
    #[inline]
    #[must_use]
    pub fn indirect_arg_buffers(&self) -> &[wgpu::Buffer; 2] {
        &self.indirect_args
    }

    /// Queue metadata buffer holding the final `ring_cursor` after `0..=max_depth`.
    #[inline]
    #[must_use]
    pub fn final_meta_buffer(&self) -> &wgpu::Buffer {
        let (_, _, dst_idx) = ping_pong_step(self.config.max_depth);
        &self.queue_metas[dst_idx]
    }
}

/// Pure helper returning `(use_ab, src_queue_idx, dst_queue_idx)` for a WorkGraph depth step.
#[inline]
#[must_use]
const fn ping_pong_step(depth: u32) -> (bool, usize, usize) {
    let use_ab = (depth % 2) == 0;
    if use_ab {
        (true, 0, 1)
    } else {
        (false, 1, 0)
    }
}

#[inline]
const fn buffer_bgl_entry(
    binding: u32,
    ty: wgpu::BufferBindingType,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

#[inline]
fn read_u32_le(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

#[inline]
fn write_u32_le(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

#[inline]
fn sanitize_f32_lanes_le(bytes: &mut [u8], start: usize, end: usize) {
    let mut off = start;
    while off + 4 <= end {
        let v = f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
        if !v.is_finite() {
            bytes[off..off + 4].copy_from_slice(&0.0f32.to_le_bytes());
        }
        off += 4;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arbor_nanite_gpu::{SpeciesParamPool, expand_arbor_workgraph_cpu};
    use crate::pipeline::Frustum;
    use crate::{PerspectiveCamera3D, WgpuRenderDevice};
    use bevy_math::Vec3;

    #[test]
    fn workgraph_bgl_entries_are_compute_visible_and_contiguous() {
        let cull = ArborWorkGraphPass::cull_bgl_entries();
        assert_eq!(cull.len(), 6);
        let expected_cull = [
            wgpu::BufferBindingType::Uniform,
            wgpu::BufferBindingType::Storage { read_only: true },
            wgpu::BufferBindingType::Storage { read_only: true },
            wgpu::BufferBindingType::Storage { read_only: false },
            wgpu::BufferBindingType::Storage { read_only: false },
            wgpu::BufferBindingType::Storage { read_only: false },
        ];
        for (idx, (entry, expected_ty)) in cull.iter().zip(expected_cull).enumerate() {
            assert_eq!(entry.binding, idx as u32);
            assert_eq!(entry.visibility, wgpu::ShaderStages::COMPUTE);
            assert!(entry.count.is_none());
            assert_eq!(
                entry.ty,
                wgpu::BindingType::Buffer {
                    ty: expected_ty,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                }
            );
        }

        let expand = ArborWorkGraphPass::expand_bgl_entries();
        assert_eq!(expand.len(), 7);
        let expected_expand = [
            wgpu::BufferBindingType::Uniform,
            wgpu::BufferBindingType::Storage { read_only: true },
            wgpu::BufferBindingType::Storage { read_only: true },
            wgpu::BufferBindingType::Storage { read_only: false },
            wgpu::BufferBindingType::Storage { read_only: false },
            wgpu::BufferBindingType::Storage { read_only: false },
            wgpu::BufferBindingType::Storage { read_only: false },
        ];
        for (idx, (entry, expected_ty)) in expand.iter().zip(expected_expand).enumerate() {
            assert_eq!(entry.binding, idx as u32);
            assert_eq!(entry.visibility, wgpu::ShaderStages::COMPUTE);
            assert!(entry.count.is_none());
            assert_eq!(
                entry.ty,
                wgpu::BindingType::Buffer {
                    ty: expected_ty,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                }
            );
        }
    }

    #[test]
    fn workgraph_config_stats_and_ping_pong_depth_parity() {
        let default_cfg = ArborWorkGraphConfig::default();
        assert_eq!(default_cfg.max_stands, 65_536);
        assert_eq!(default_cfg.max_nodes_per_queue, 262_144);
        assert_eq!(default_cfg.max_depth, ARBOR_MAX_WORKGRAPH_DEPTH);
        assert_eq!(default_cfg.max_splats, 262_144);

        let stats = default_cfg.compute_stats(false);
        assert_eq!(stats.max_stands, 65_536);
        assert_eq!(stats.max_depth, 5);
        assert_eq!(stats.queue_bytes, 2 * 262_144 * 32);
        assert_eq!(stats.splat_bytes, 262_144 * 64);
        assert!(!stats.uses_subgroup_fastpath);

        let clamped = ArborWorkGraphConfig {
            max_stands: 0,
            max_nodes_per_queue: 0,
            max_depth: 99,
            max_splats: 0,
        }
        .normalized();
        assert_eq!(clamped.max_stands, 1);
        assert_eq!(clamped.max_nodes_per_queue, 1);
        assert_eq!(clamped.max_depth, ARBOR_MAX_WORKGRAPH_DEPTH);
        assert_eq!(clamped.max_splats, 1);

        let expected_schedule = [
            (true, 0, 1),
            (false, 1, 0),
            (true, 0, 1),
            (false, 1, 0),
            (true, 0, 1),
            (false, 1, 0),
        ];
        for (depth, expected) in expected_schedule.into_iter().enumerate() {
            assert_eq!(ping_pong_step(depth as u32), expected);
        }
    }

    #[test]
    fn workgraph_wgsl_validates_with_naga() {
        // `naga` is not a direct dev-dependency of `foreplay-render`; validate entry points
        // unconditionally and run full WGSL validation through `wgpu` when an adapter exists.
        assert!(WGSL_WORKGRAPH_ARBOR_CULL.contains("fn cs_arbor_cull_stands("));
        assert!(WGSL_WORKGRAPH_ARBOR_CULL.contains("fn cs_arbor_finalize_cull_indirect("));
        assert!(WGSL_WORKGRAPH_ARBOR_EXPAND_PORTABLE.contains("fn cs_arbor_expand_portable("));
        assert!(
            WGSL_WORKGRAPH_ARBOR_EXPAND_PORTABLE
                .contains("fn cs_arbor_finalize_expand_indirect_portable(")
        );

        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, _queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            return;
        };

        let cull_src = format!("{WGSL_ARBOR_SHARED_LIB}\n{WGSL_WORKGRAPH_ARBOR_CULL}");
        let expand_src = format!("{WGSL_ARBOR_SHARED_LIB}\n{WGSL_WORKGRAPH_ARBOR_EXPAND_PORTABLE}");

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let _sm_cull = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("arbor_wg_cull_validate"),
            source: wgpu::ShaderSource::Wgsl(cull_src.into()),
        });
        let _sm_expand = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("arbor_wg_expand_portable_validate"),
            source: wgpu::ShaderSource::Wgsl(expand_src.into()),
        });
        let err = pollster::block_on(scope.pop());
        assert!(
            err.is_none(),
            "Arbor WorkGraph WGSL validation failed: {err:?}"
        );
    }

    #[test]
    fn workgraph_pass_validates_explicit_bgl_if_adapter_available() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            return;
        };

        let cfg = ArborWorkGraphConfig {
            max_stands: 16,
            max_nodes_per_queue: 256,
            max_depth: ARBOR_MAX_WORKGRAPH_DEPTH,
            max_splats: 2048,
        };

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let wg_pass = ArborWorkGraphPass::new(device, cfg);
        let stats = wg_pass.stats();
        assert_eq!(stats.max_stands, 16);
        assert_eq!(stats.max_depth, ARBOR_MAX_WORKGRAPH_DEPTH);
        assert_eq!(stats.queue_bytes, 2 * 256 * 32);
        assert_eq!(stats.splat_bytes, 2048 * 64);
        assert!(!stats.uses_subgroup_fastpath);
        assert_eq!(wg_pass.output_splats_buffer().size(), stats.splat_bytes);

        // Bounds-checked upload edge cases (zero panics).
        wg_pass.upload_stands(queue, &[], &[]);
        wg_pass.update_params(queue, &[]);
        wg_pass.update_params(queue, &[0u8; 8]);
        let oversized = vec![StandCrownEnvelopeGpu::default(); 32];
        wg_pass.upload_stands(queue, &[], &oversized);

        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 4.0, 12.0), 65.0, 16.0 / 9.0);
        cam.near = 0.2;
        cam.far = 400.0;
        cam.look_at(Vec3::new(0.0, 2.0, -20.0), Vec3::Y);
        let frustum = Frustum::from_view_projection(&cam.view_projection_matrix());
        let mut planes = [[0.0_f32; 4]; 6];
        for (i, p) in frustum.planes.iter().enumerate() {
            planes[i] = [p.normal.x, p.normal.y, p.normal.z, p.distance];
        }

        let stands = vec![
            SeedToStandInstance {
                pos_scale: [0.0, 0.0, -10.0, 1.0],
                species_seed_yaw_flags: [0, 101, 0, 0],
            },
            SeedToStandInstance {
                pos_scale: [3.0, 0.0, -18.0, 1.1],
                species_seed_yaw_flags: [1, 202, 0, 0],
            },
            SeedToStandInstance {
                pos_scale: [0.0, 0.0, 40.0, 1.0],
                species_seed_yaw_flags: [0, 303, 0, 0],
            },
        ];
        let envelopes = vec![
            StandCrownEnvelopeGpu {
                center_radius: [0.0, 5.0, -10.0, 4.0],
                axis_density: [0.0, 1.0, 0.0, 1.0],
            },
            StandCrownEnvelopeGpu {
                center_radius: [3.0, 5.0, -18.0, 4.0],
                axis_density: [0.0, 1.0, 0.0, 1.0],
            },
            StandCrownEnvelopeGpu {
                center_radius: [0.0, 5.0, 40.0, 4.0],
                axis_density: [0.0, 1.0, 0.0, 1.0],
            },
        ];

        let uniforms = ArborWorkGraphUniforms {
            frustum_planes: planes,
            cam_pos_max_dist: [cam.position.x, cam.position.y, cam.position.z, 200.0],
            counts_depth_ring: [stands.len() as u32, 0, cfg.max_splats, cfg.max_nodes_per_queue],
            wind_time: [1.0, 0.1, 1.0, 0.0],
        };
        let cpu = expand_arbor_workgraph_cpu(
            &stands,
            &envelopes,
            &SpeciesParamPool::default(),
            &uniforms,
        );
        assert_eq!(cpu.surviving_stands, 2);
        assert_eq!(cpu.emitted_segments.len(), 126);

        wg_pass.upload_stands(queue, &stands, &envelopes);
        wg_pass.update_params(queue, bytemuck::bytes_of(&uniforms));

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("arbor_wg_test_enc"),
        });
        wg_pass.encode(&mut enc, bytemuck::bytes_of(&uniforms));

        // Test-only staging readback to verify GPU ring cursor matches CPU depth 0..=5 parity.
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("arbor_wg_test_meta_read"),
            size: QUEUE_COUNTER_BYTES,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        enc.copy_buffer_to_buffer(wg_pass.final_meta_buffer(), 0, &staging, 0, QUEUE_COUNTER_BYTES);
        queue.submit(Some(enc.finish()));

        let err = pollster::block_on(scope.pop());
        assert!(err.is_none(), "ArborWorkGraphPass validation failed: {err:?}");

        let words: [u32; 4] = crate::arbor_nanite_gpu::readback_pod_from_staging_buffer(
            device, &staging,
        )
        .expect("Idle-safe ArborWorkGraphPass meta readback must succeed");
        assert_eq!(
            words[1] as usize,
            cpu.emitted_segments.len(),
            "GPU ArborWorkGraphPass ring_cursor must match CPU depth 0..=5 expansion"
        );
    }

    #[test]
    fn workgraph_pass_strict_webgpu_limits_default_and_non_finite_guard() {
        let instance = wgpu::Instance::default();
        let Ok(adapter) =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
        else {
            return;
        };
        let Ok((device, queue)) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("arbor_wg_pass_strict_limits_dev"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                ..Default::default()
            }))
        else {
            return;
        };

        let cfg = ArborWorkGraphConfig {
            max_stands: 16,
            max_nodes_per_queue: 256,
            max_depth: ARBOR_MAX_WORKGRAPH_DEPTH,
            max_splats: 512,
        };

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let wg_pass = ArborWorkGraphPass::new(&device, cfg);

        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 4.0, 12.0), 65.0, 16.0 / 9.0);
        cam.near = 0.2;
        cam.far = 400.0;
        cam.look_at(Vec3::new(0.0, 2.0, -20.0), Vec3::Y);
        let frustum = Frustum::from_view_projection(&cam.view_projection_matrix());
        let mut planes = [[0.0_f32; 4]; 6];
        for (i, p) in frustum.planes.iter().enumerate() {
            planes[i] = [p.normal.x, p.normal.y, p.normal.z, p.distance];
        }

        let stands = vec![
            SeedToStandInstance {
                pos_scale: [0.0, 0.0, -10.0, 1.0],
                species_seed_yaw_flags: [0, 101, 0, 0],
            },
            SeedToStandInstance {
                pos_scale: [3.0, 0.0, -18.0, 1.1],
                species_seed_yaw_flags: [1, 202, 0, 0],
            },
            // Poisoned stands: NaN position & Inf scale must be culled cleanly
            SeedToStandInstance {
                pos_scale: [f32::NAN, 0.0, -10.0, 1.0],
                species_seed_yaw_flags: [0, 303, 0, 0],
            },
            SeedToStandInstance {
                pos_scale: [0.0, 0.0, -10.0, f32::INFINITY],
                species_seed_yaw_flags: [0, 404, 0, 0],
            },
        ];
        let envelopes = vec![
            StandCrownEnvelopeGpu {
                center_radius: [0.0, 5.0, -10.0, 4.0],
                axis_density: [0.0, 1.0, 0.0, 1.0],
            },
            StandCrownEnvelopeGpu {
                center_radius: [3.0, 5.0, -18.0, 4.0],
                axis_density: [0.0, 1.0, 0.0, 1.0],
            },
            StandCrownEnvelopeGpu {
                center_radius: [0.0, 5.0, -10.0, 4.0],
                axis_density: [0.0, 1.0, 0.0, 1.0],
            },
            StandCrownEnvelopeGpu {
                center_radius: [0.0, 5.0, -10.0, 4.0],
                axis_density: [0.0, 1.0, 0.0, 1.0],
            },
        ];

        let uniforms = ArborWorkGraphUniforms {
            frustum_planes: planes,
            cam_pos_max_dist: [cam.position.x, cam.position.y, cam.position.z, 200.0],
            counts_depth_ring: [stands.len() as u32, 0, cfg.max_splats, cfg.max_nodes_per_queue],
            wind_time: [1.0, 0.1, 1.0, 0.0],
        };
        let cpu = expand_arbor_workgraph_cpu(
            &stands,
            &envelopes,
            &SpeciesParamPool::default(),
            &uniforms,
        );
        assert_eq!(cpu.emitted_segments.len(), 126);

        wg_pass.upload_stands(&queue, &stands, &envelopes);
        wg_pass.update_params(&queue, bytemuck::bytes_of(&uniforms));

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("arbor_wg_strict_enc"),
        });
        wg_pass.encode(&mut enc, bytemuck::bytes_of(&uniforms));

        let meta_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("arbor_wg_strict_meta_read"),
            size: QUEUE_COUNTER_BYTES,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let seg_bytes = (cpu.emitted_segments.len() * size_of::<CubicHermiteSegmentGpu>()) as u64;
        let seg_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("arbor_wg_strict_seg_read"),
            size: seg_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        enc.copy_buffer_to_buffer(
            wg_pass.final_meta_buffer(),
            0,
            &meta_staging,
            0,
            QUEUE_COUNTER_BYTES,
        );
        enc.copy_buffer_to_buffer(
            wg_pass.output_splats_buffer(),
            0,
            &seg_staging,
            0,
            seg_bytes,
        );
        queue.submit(Some(enc.finish()));

        let words: [u32; 4] = crate::arbor_nanite_gpu::readback_pod_from_staging_buffer(
            &device,
            &meta_staging,
        )
        .expect("strict WebGPU Limits::default pass meta readback must succeed");
        assert_eq!(words[1] as usize, 126);

        let gpu_segments: Vec<CubicHermiteSegmentGpu> =
            crate::arbor_nanite_gpu::readback_pod_vec_from_staging_buffer(
                &device,
                &seg_staging,
                words[1] as usize,
            )
            .expect("strict WebGPU Limits::default pass segment readback must succeed");
        assert_eq!(gpu_segments.len(), 126);
        assert_eq!(
            crate::arbor_nanite_gpu::count_non_finite_segments(&gpu_segments),
            0
        );

        // NaN max_dist uniform must be sanitized to 0.0 and emit 0 segments cleanly.
        let mut nan_uniforms = uniforms;
        nan_uniforms.cam_pos_max_dist[3] = f32::NAN;
        wg_pass.update_params(&queue, bytemuck::bytes_of(&nan_uniforms));
        let mut nan_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("arbor_wg_nan_enc"),
        });
        wg_pass.encode(&mut nan_enc, bytemuck::bytes_of(&nan_uniforms));
        nan_enc.copy_buffer_to_buffer(
            wg_pass.final_meta_buffer(),
            0,
            &meta_staging,
            0,
            QUEUE_COUNTER_BYTES,
        );
        queue.submit(Some(nan_enc.finish()));

        let err = pollster::block_on(scope.pop());
        assert!(
            err.is_none(),
            "Strict wgpu::Limits::default ArborWorkGraphPass validation failed: {err:?}"
        );

        let nan_words: [u32; 4] = crate::arbor_nanite_gpu::readback_pod_from_staging_buffer(
            &device,
            &meta_staging,
        )
        .expect("Idle-safe NaN-uniform meta readback must succeed");
        assert_eq!(nan_words[1], 0);
    }
}
