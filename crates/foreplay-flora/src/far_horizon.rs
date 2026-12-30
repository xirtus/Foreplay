// SPDX-License-Identifier: MPL-2.0
//! Far-horizon Flora compute pass wrapping `splat.wgsl`:
//! - `cs_eval_flora_splats_and_kan`: relights 48 B `RelightableFloraSplat48` canopy splats and
//!   transitions across blue-noise LOD bands into 2 KiB `LightFieldKan2KiB` + `FarCanopyAggregate64`.
//! - `cs_trace_flora_splats`: evaluates `SoftwareOmm64` alpha skips and ray-intersects splats.

use crate::dynamics::FloraDynamicState;
use crate::omm::LeafQuadOmmGpu;
use crate::render::{FloraGpuPack, FrameU};
use crate::splat::{FarCanopyAggregate64, LightFieldKan2KiB, RelightableFloraSplat48};
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

/// Compute workgroup X dimension matching `@workgroup_size(64, 1, 1)` in `splat.wgsl`.
const WORKGROUP_SIZE_X: u32 = 64;
/// WebGPU guaranteed maximum workgroups dispatched per dimension.
const MAX_DISPATCH_WORKGROUPS: u32 = 65_535;
/// Minimum byte length of dummy buffers substituted for empty slices so `wgpu` never rejects
/// zero-sized storage bindings.
const MIN_DUMMY_BUFFER_BYTES: usize = 64;

/// Ray query payload matching `splat.wgsl::SplatRayQuery` verbatim (`48 B`, `align(16)`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct SplatRayQueryGpu {
    /// `xyz` = ray origin (m), `w` = `t_max` (m).
    pub origin_dist: [f32; 4],
    /// `xyz` = ray direction, `w` = `f32::from_bits(species_id)`.
    pub dir_species: [f32; 4],
    /// `xyz` = barycentric coordinates for `SoftwareOmm64` alpha skip, `w` = unused.
    pub bary_uv: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<SplatRayQueryGpu>() == 48);
const _: () = assert!(std::mem::align_of::<SplatRayQueryGpu>() == 16);

fn uniform_entry(binding: u32, size_bytes: usize) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: wgpu::BufferSize::new(size_bytes as u64),
        },
        count: None,
    }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// Bind group layout entries matching `splat.wgsl` `@group(0) @binding(0..=7)` exactly.
#[must_use]
pub fn far_horizon_bgl_entries() -> [wgpu::BindGroupLayoutEntry; 8] {
    [
        // 0: var<uniform> frame: Frame
        uniform_entry(0, std::mem::size_of::<FrameU>()),
        // 1: var<uniform> flora_dyn: FloraDynamicState
        uniform_entry(1, std::mem::size_of::<FloraDynamicState>()),
        // 2: var<storage, read> splats: array<RelightableFloraSplat48>
        storage_entry(2, true),
        // 3: var<storage, read> kan_tables: array<LightFieldKan2KiB>
        storage_entry(3, true),
        // 4: var<storage, read> far_aggregates: array<FarCanopyAggregate64>
        storage_entry(4, true),
        // 5: var<storage, read> leaf_omms: array<LeafQuadOmm>
        storage_entry(5, true),
        // 6: var<storage, read_write> out_radiance: array<vec4<f32>>
        storage_entry(6, false),
        // 7: var<storage, read> ray_queries: array<SplatRayQuery>
        storage_entry(7, true),
    ]
}

/// Concatenates `WIND_WGSL`, `common.wgsl`, and `splat.wgsl` in the exact order expected by
/// Flora's shader validation suite (`tests/shaders.rs`).
fn far_horizon_wgsl() -> String {
    format!(
        "{}\n{}\n{}",
        foreplay_ground::WIND_WGSL,
        include_str!("shaders/common.wgsl"),
        include_str!("shaders/splat.wgsl"),
    )
}

/// Upload `slice` to a `STORAGE | COPY_DST` buffer, or allocate a zeroed dummy buffer of at least
/// `max(64, size_of::<T>())` bytes when empty so `arrayLength` is non-zero and `wgpu` never
/// rejects zero-sized or undersized runtime-array bindings.
fn upload_or_dummy<T: Pod>(device: &wgpu::Device, label: &str, slice: &[T]) -> wgpu::Buffer {
    let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
    if slice.is_empty() {
        let dummy_len = MIN_DUMMY_BUFFER_BYTES.max(std::mem::size_of::<T>());
        let zeros = vec![0u8; dummy_len];
        return device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: &zeros,
            usage,
        });
    }
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(slice),
        usage,
    })
}

/// Explicit-BGL GPU compute pass for far-horizon Flora splat/KAN evaluation and ray tracing.
pub struct FloraFarHorizonPass {
    bgl: wgpu::BindGroupLayout,
    eval_pipe: wgpu::ComputePipeline,
    trace_pipe: wgpu::ComputePipeline,
    max_splats: u32,
    max_rays: u32,
}

impl std::fmt::Debug for FloraFarHorizonPass {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FloraFarHorizonPass")
            .field("max_splats", &self.max_splats)
            .field("max_rays", &self.max_rays)
            .finish_non_exhaustive()
    }
}

impl FloraFarHorizonPass {
    /// Compile both `splat.wgsl` compute pipelines against the explicit 8-binding layout.
    #[must_use]
    pub fn new(device: &wgpu::Device, max_splats: u32, max_rays: u32) -> Self {
        let entries = far_horizon_bgl_entries();
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("flora far horizon bgl"),
            entries: &entries,
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("flora far horizon layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let wgsl = far_horizon_wgsl();
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("flora far horizon"),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });
        let eval_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("flora far horizon eval pipe"),
            layout: Some(&layout),
            module: &module,
            entry_point: Some("cs_eval_flora_splats_and_kan"),
            compilation_options: Default::default(),
            cache: None,
        });
        let trace_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("flora far horizon trace pipe"),
            layout: Some(&layout),
            module: &module,
            entry_point: Some("cs_trace_flora_splats"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self {
            bgl,
            eval_pipe,
            trace_pipe,
            max_splats,
            max_rays,
        }
    }

    /// Create a bind group matching `@group(0) @binding(0..=7)` in `splat.wgsl`.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn create_bind_group(
        &self,
        device: &wgpu::Device,
        frame_buf: &wgpu::Buffer,
        dyn_buf: &wgpu::Buffer,
        splats_buf: &wgpu::Buffer,
        kan_buf: &wgpu::Buffer,
        far_agg_buf: &wgpu::Buffer,
        omm_buf: &wgpu::Buffer,
        out_radiance_buf: &wgpu::Buffer,
        ray_queries_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("flora far horizon bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: frame_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: dyn_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: splats_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: kan_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: far_agg_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: omm_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: out_radiance_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: ray_queries_buf.as_entire_binding(),
                },
            ],
        })
    }

    /// Encode `cs_eval_flora_splats_and_kan` clamped to `self.max_splats` with zero readbacks.
    pub fn encode_eval(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        bind_group: &wgpu::BindGroup,
        splat_count: u32,
    ) {
        let count = splat_count.min(self.max_splats);
        if count == 0 {
            return;
        }
        let groups = count.div_ceil(WORKGROUP_SIZE_X).min(MAX_DISPATCH_WORKGROUPS);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("flora far horizon eval"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.eval_pipe);
        pass.set_bind_group(0, bind_group, &[]);
        pass.dispatch_workgroups(groups, 1, 1);
    }

    /// Encode `cs_trace_flora_splats` clamped to `self.max_rays` with zero readbacks.
    pub fn encode_trace(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        bind_group: &wgpu::BindGroup,
        ray_count: u32,
    ) {
        let count = ray_count.min(self.max_rays);
        if count == 0 {
            return;
        }
        let groups = count.div_ceil(WORKGROUP_SIZE_X).min(MAX_DISPATCH_WORKGROUPS);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("flora far horizon trace"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.trace_pipe);
        pass.set_bind_group(0, bind_group, &[]);
        pass.dispatch_workgroups(groups, 1, 1);
    }

    /// Upload `pack`'s `(splats, kan, far_aggregates, leaf_omms)` slices into GPU storage buffers,
    /// substituting non-empty zeroed dummy buffers for any empty slice.
    #[must_use]
    pub fn upload_pack_buffers(
        device: &wgpu::Device,
        pack: &FloraGpuPack,
    ) -> (wgpu::Buffer, wgpu::Buffer, wgpu::Buffer, wgpu::Buffer) {
        let splats_buf = upload_or_dummy::<RelightableFloraSplat48>(
            device,
            "flora far splats",
            &pack.archetype_splats,
        );
        let kan_buf =
            upload_or_dummy::<LightFieldKan2KiB>(device, "flora far kan", &pack.species_kan);
        let far_agg_buf = upload_or_dummy::<FarCanopyAggregate64>(
            device,
            "flora far aggregates",
            &pack.far_hierarchy.fine,
        );
        let omm_buf =
            upload_or_dummy::<LeafQuadOmmGpu>(device, "flora far leaf omms", &pack.species_omm);
        (splats_buf, kan_buf, far_agg_buf, omm_buf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::FloraRenderer;

    #[test]
    fn splat_ray_query_abi_is_48_bytes() {
        assert_eq!(std::mem::size_of::<SplatRayQueryGpu>(), 48);
        assert_eq!(std::mem::align_of::<SplatRayQueryGpu>(), 16);
        assert_eq!(std::mem::offset_of!(SplatRayQueryGpu, origin_dist), 0);
        assert_eq!(std::mem::offset_of!(SplatRayQueryGpu, dir_species), 16);
        assert_eq!(std::mem::offset_of!(SplatRayQueryGpu, bary_uv), 32);

        let q = SplatRayQueryGpu {
            origin_dist: [1.0, 2.0, 3.0, 100.0],
            dir_species: [0.0, 0.0, -1.0, f32::from_bits(3)],
            bary_uv: [0.25, 0.25, 0.5, 0.0],
        };
        assert_eq!(bytemuck::bytes_of(&q).len(), 48);
    }

    #[test]
    fn far_horizon_bgl_matches_splat_wgsl_bindings() {
        let entries = far_horizon_bgl_entries();
        assert_eq!(entries.len(), 8);
        for (i, entry) in entries.iter().enumerate() {
            assert_eq!(entry.binding, i as u32);
            assert_eq!(
                entry.visibility,
                wgpu::ShaderStages::COMPUTE,
                "binding {i} must be COMPUTE-visible"
            );
        }
        assert!(matches!(
            entries[0].ty,
            wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: Some(sz),
            } if sz.get() == std::mem::size_of::<FrameU>() as u64
        ));
        assert!(matches!(
            entries[1].ty,
            wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: Some(sz),
            } if sz.get() == std::mem::size_of::<FloraDynamicState>() as u64
        ));
        for ro_idx in [2usize, 3, 4, 5, 7] {
            assert!(
                matches!(
                    entries[ro_idx].ty,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    }
                ),
                "binding {ro_idx} must be read-only storage"
            );
        }
        assert!(matches!(
            entries[6].ty,
            wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            }
        ));

        let src = far_horizon_wgsl();
        let module = naga::front::wgsl::parse_str(&src)
            .unwrap_or_else(|e| panic!("splat.wgsl parse failed: {}", e.emit_to_string(&src)));
        let mut seen = [false; 8];
        for (_, var) in module.global_variables.iter() {
            let Some(binding) = var.binding else {
                continue;
            };
            assert_eq!(binding.group, 0, "unexpected group {}", binding.group);
            let idx = binding.binding as usize;
            assert!(idx < entries.len(), "unexpected binding {idx}");
            seen[idx] = true;
            match (entries[idx].ty, var.space) {
                (
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        ..
                    },
                    naga::AddressSpace::Uniform,
                ) => {}
                (
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only },
                        ..
                    },
                    naga::AddressSpace::Storage { access },
                ) => {
                    let wgsl_ro = !access.contains(naga::StorageAccess::STORE);
                    assert_eq!(
                        read_only, wgsl_ro,
                        "binding {idx} read_only mismatch between BGL and WGSL"
                    );
                }
                (bgl_ty, wgsl_space) => {
                    panic!("binding {idx} type mismatch: BGL={bgl_ty:?}, WGSL={wgsl_space:?}");
                }
            }
        }
        assert_eq!(
            seen, [true; 8],
            "not all bindings 0..=7 were declared in splat.wgsl"
        );
    }

    #[test]
    fn far_horizon_wgsl_validates_with_naga() {
        let src = far_horizon_wgsl();
        let module = naga::front::wgsl::parse_str(&src)
            .unwrap_or_else(|e| panic!("far_horizon_wgsl parse failed: {}", e.emit_to_string(&src)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| {
            panic!(
                "far_horizon_wgsl validation failed: {}",
                e.emit_to_string(&src)
            )
        });

        for ep_name in ["cs_eval_flora_splats_and_kan", "cs_trace_flora_splats"] {
            let ep = module
                .entry_points
                .iter()
                .find(|ep| ep.name == ep_name)
                .unwrap_or_else(|| panic!("missing compute entry point {ep_name}"));
            assert_eq!(ep.stage, naga::ShaderStage::Compute);
            assert_eq!(ep.workgroup_size, [WORKGROUP_SIZE_X, 1, 1]);
        }
    }

    #[test]
    fn far_horizon_pipeline_validates_explicit_bgl_if_adapter_available() {
        let Ok((device, _queue)) = FloraRenderer::headless() else {
            eprintln!("[flora] skipping GPU far-horizon BGL check: no headless adapter");
            return;
        };
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let pass = FloraFarHorizonPass::new(&device, 128, 64);
        let (splats_buf, kan_buf, far_agg_buf, omm_buf) =
            FloraFarHorizonPass::upload_pack_buffers(&device, &FloraGpuPack::default());
        assert!(splats_buf.size() >= MIN_DUMMY_BUFFER_BYTES as u64);
        assert!(kan_buf.size() >= std::mem::size_of::<LightFieldKan2KiB>() as u64);
        assert!(far_agg_buf.size() >= MIN_DUMMY_BUFFER_BYTES as u64);
        assert!(omm_buf.size() >= MIN_DUMMY_BUFFER_BYTES as u64);

        let frame_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("far horizon test frame"),
            size: std::mem::size_of::<FrameU>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dyn_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("far horizon test dyn"),
            size: std::mem::size_of::<FloraDynamicState>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let out_radiance_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("far horizon test out"),
            size: 128 * 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let ray_queries_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("far horizon test rays"),
            size: 64 * std::mem::size_of::<SplatRayQueryGpu>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bg = pass.create_bind_group(
            &device,
            &frame_buf,
            &dyn_buf,
            &splats_buf,
            &kan_buf,
            &far_agg_buf,
            &omm_buf,
            &out_radiance_buf,
            &ray_queries_buf,
        );
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("far horizon test enc"),
        });
        pass.encode_eval(&mut encoder, &bg, 64);
        pass.encode_trace(&mut encoder, &bg, 16);
        let _ = encoder.finish();

        let err = pollster::block_on(scope.pop());
        assert!(
            err.is_none(),
            "far-horizon compute pipeline failed wgpu validation: {err:?}"
        );
    }
}
