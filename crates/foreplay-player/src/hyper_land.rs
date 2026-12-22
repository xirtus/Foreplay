// SPDX-License-Identifier: MPL-2.0
//! Procedural material over the actual combined height field. GPU memory is
//! two bytes per sample. No duplicated vertex streams between LODs.
use crate::hyper_draw::climate::{Sky, WORDS};
use bevy_math::{Mat4, Vec3, Vec4};
use foreplay_player::hyper::ground::Heightfield;
use foreplay_render::fluid_flux_gpu::{
    CoastalWaveForcing, FloodSource, FluidFluxGpu, FluidFluxGpuConfig, GpuFluxCell, GpuFluxImpulse,
    MAX_BATCHED_FLUX_IMPULSES, WaterfallSpillway,
};
use foreplay_render::ifft_ocean::{IfftCascadeParams, IfftGridSize, IfftOceanConfig, IfftOceanGpu};
use foreplay_render::pbr_material_atlas::{ProceduralPbrAtlas, UploadedPbrAtlasTextures};
use wgpu::{util::DeviceExt, *};
const CLIMATE_END: usize = 52 + WORDS;
const POOL_START: usize = CLIMATE_END + 4;
const POOL_LIMIT: usize = 4;
const LAND_FLOATS: usize = POOL_START + POOL_LIMIT * 16;
const FLUX_GRID_DIM: u32 = 64;
const FLUX_REST_DEPTH: f32 = 1.2;
const FLUX_CELL_SIZE: f32 = 0.25;
const FLUX_GRAVITY: f32 = 9.81;
const FLUX_COAST_SPAN: f32 = 24.0;
const MAX_QUEUED_IMPULSES: usize = 32;

#[derive(Clone, Copy)]
struct FrustumPlanes([Vec4; 6]);
impl FrustumPlanes {
    #[inline]
    fn new(clip: Mat4) -> Self {
        let [x, y, z, w] = [0, 1, 2, 3].map(|i| clip.row(i));
        // WebGPU clip-space volume: -w <= x, y <= w and 0 <= z <= w.
        Self([w + x, w - x, w + y, w - y, z, w - z])
    }
    #[inline]
    fn intersects_aabb(&self, min: [f32; 3], max: [f32; 3]) -> bool {
        for plane in &self.0 {
            let px = if plane.x >= 0.0 { max[0] } else { min[0] };
            let py = if plane.y >= 0.0 { max[1] } else { min[1] };
            let pz = if plane.z >= 0.0 { max[2] } else { min[2] };
            if plane.x * px + plane.y * py + plane.z * pz + plane.w < 0.0 {
                return false;
            }
        }
        true
    }
}

#[derive(Clone, Copy)]
struct TileBound {
    instance: u32,
    center_x: f32,
    center_z: f32,
    min: [f32; 3],
    max: [f32; 3],
}

#[derive(Clone, Copy)]
struct TileCommand {
    dist_sq: f32,
    instance: u32,
    vertices: u32,
}

#[derive(Clone, Copy, Debug)]
enum QueuedFluxEvent {
    Impulse(GpuFluxImpulse),
    WaterfallPlunge {
        source: FloodSource,
        spillway: WaterfallSpillway,
        discharge_m3_s: f32,
    },
}
const SCENE_BLIT_WGSL: &str = r#"
@group(0) @binding(0) var src_tex: texture_2d<f32>;

@vertex fn vs_blit(@builtin(vertex_index) v: u32) -> @builtin(position) vec4<f32> {
    let xy = vec2<f32>(f32((v << 1u) & 2u), f32(v & 2u)) * 2.0 - 1.0;
    return vec4<f32>(xy, 0.0, 1.0);
}

@fragment fn fs_blit(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    return textureLoad(src_tex, vec2<i32>(pos.xy), 0);
}
"#;
struct RefractTarget {
    size: [u32; 2],
    _tex: Texture,
    view: TextureView,
    blit_bg: BindGroup,
}
const DEPTH_BLIT_WGSL: &str = r#"
@group(0) @binding(0) var src_depth: texture_depth_2d;

@vertex fn vs_depth_blit(@builtin(vertex_index) v: u32) -> @builtin(position) vec4<f32> {
    let xy = vec2<f32>(f32((v << 1u) & 2u), f32(v & 2u)) * 2.0 - 1.0;
    return vec4<f32>(xy, 0.0, 1.0);
}

@fragment fn fs_depth_blit(@builtin(position) pos: vec4<f32>) -> @builtin(frag_depth) f32 {
    return textureLoad(src_depth, vec2<i32>(pos.xy), 0);
}
"#;
struct RefractDepthTarget {
    size: [u32; 2],
    _tex: Texture,
    view: TextureView,
    blit_bg: BindGroup,
}
const FLUX_BLIT_WGSL: &str = r#"
struct FluxCell {
    terrain_height: f32,
    water_depth: f32,
    vel_x: f32,
    vel_z: f32,
    foam_density: f32,
    wetness_mask: f32,
    obstacle_mask: f32,
    breaking_crest: f32,
};
@group(0) @binding(0) var<storage, read> cells: array<FluxCell>;
@group(0) @binding(1) var flux_out: texture_storage_2d<rgba16float, write>;

const GRID_DIM: u32 = 64u;
const MAX_VEL_INV: f32 = 0.125;

@compute @workgroup_size(8, 8, 1)
fn cs_flux_blit(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= GRID_DIM || gid.y >= GRID_DIM) {
        return;
    }
    let x = gid.x;
    let z = gid.y;
    let idx = z * GRID_DIM + x;
    let c = cells[idx];
    let vel_x = clamp(c.vel_x * MAX_VEL_INV, -1.0, 1.0);
    let vel_z = clamp(c.vel_z * MAX_VEL_INV, -1.0, 1.0);
    let foam = clamp(c.foam_density + c.breaking_crest * 0.45, 0.0, 1.0);
    let wetness = clamp(c.wetness_mask, 0.0, 1.0);
    textureStore(flux_out, vec2<u32>(x, z), vec4<f32>(vel_x, vel_z, foam, wetness));
}
"#;
struct FluxBlit {
    pipe: ComputePipeline,
    bgs: [BindGroup; 2],
    active_parity: usize,
    _tex: Texture,
    view: TextureView,
}
impl FluxBlit {
    fn encode(&self, encoder: &mut CommandEncoder) {
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some("FluidFlux blit pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipe);
        pass.set_bind_group(0, &self.bgs[self.active_parity], &[]);
        pass.dispatch_workgroups(FLUX_GRID_DIM.div_ceil(8), FLUX_GRID_DIM.div_ceil(8), 1);
    }
    fn dispatch(&self, d: &Device, q: &Queue) {
        let mut encoder = d.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("FluidFlux blit encoder"),
        });
        self.encode(&mut encoder);
        q.submit(Some(encoder.finish()));
    }
}
// Golden concentrates a regular patch under the lens. The vertex shader
// stretches the outer columns towards the same four authored ocean edges.
const HALF: u32 = 80;
const SIDE: u32 = HALF * 2;
const COUNT: u32 = SIDE * SIDE * 6;
fn grid() -> Vec<u16> {
    let stride = (SIDE + 1) as u16;
    let mut ids = Vec::with_capacity(COUNT as usize);
    for j in 0..SIDE as u16 {
        for i in 0..SIDE as u16 {
            let k = j * stride + i;
            ids.extend_from_slice(&[k, k + 1, k + 1 + stride, k, k + 1 + stride, k + stride]);
        }
    }
    ids
}
pub(crate) struct Land {
    sky: RenderPipeline,
    tiles: RenderPipeline,
    sea: RenderPipeline,
    device: Device,
    format: TextureFormat,
    ocean_grid: Option<Buffer>,
    group: BindGroup,
    _pbr_atlas: UploadedPbrAtlasTextures,
    pbr_atlas_bg: BindGroup,
    ifft_ocean: Option<IfftOceanGpu>,
    fluid_flux: Option<FluidFluxGpu>,
    flux_blit: Option<FluxBlit>,
    ifft_layout: BindGroupLayout,
    ifft_sampler: Sampler,
    fallback_disp: Option<TextureView>,
    fallback_nf: Option<TextureView>,
    fallback_flux: Option<TextureView>,
    fallback_scene: TextureView,
    fallback_depth: TextureView,
    ifft_bind_group: BindGroup,
    scene_blit_pipe: RenderPipeline,
    scene_blit_bgl: BindGroupLayout,
    refract_target: Option<RefractTarget>,
    depth_blit_pipe: RenderPipeline,
    depth_blit_bgl: BindGroupLayout,
    refract_depth_target: Option<RefractDepthTarget>,
    last_ifft_time: Option<f32>,
    last_flux_time: Option<f32>,
    pending_splash_speed: f32,
    queued_flux_events: Vec<QueuedFluxEvent>,
    impulse_scratch: Vec<GpuFluxImpulse>,
    coastal_wave_forcing: Option<CoastalWaveForcing>,
    pool_inverses: [Mat4; POOL_LIMIT],
    pool_ys: [f32; POOL_LIMIT],
    pool_bounds: [([f32; 3], [f32; 3]); POOL_LIMIT],
    uniform: Buffer,
    frame: [f32; LAND_FLOATS],
    uploaded_frame: [f32; LAND_FLOATS],
    uniform_uploaded: bool,
    has_inv_clip: bool,
    cached_cull_key: Option<([f32; 16], [f32; 3], bool)>,
    nx: u32,
    ny: u32,
    tile_bounds: Vec<TileBound>,
    commands: Vec<TileCommand>,
    water: bool,
    ocean_visible: bool,
    pools: u32,
    visible_pool_mask: u8,
}
impl Land {
    fn coastal_ifft_config() -> IfftOceanConfig {
        IfftOceanConfig {
            grid_size: IfftGridSize::Size128,
            wind_speed_mps: 8.0,
            choppiness: 0.72,
            foam_threshold: 0.58,
            depth_m: 45.0,
            cascades: IfftCascadeParams::default_three_cascades(),
            ..IfftOceanConfig::default()
        }
    }

    fn fallback_ifft_array_view(
        d: &Device,
        q: &Queue,
        label: &str,
        rgba_f16: [u16; 4],
    ) -> TextureView {
        let size = Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 3,
        };
        let tex = d.create_texture(&TextureDescriptor {
            label: Some(label),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba16Float,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let mut all_layers = [0u16; 12];
        for chunk in all_layers.chunks_exact_mut(4) {
            chunk.copy_from_slice(&rgba_f16);
        }
        q.write_texture(
            tex.as_image_copy(),
            bytemuck::cast_slice(&all_layers),
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(8),
                rows_per_image: Some(1),
            },
            size,
        );
        tex.create_view(&TextureViewDescriptor {
            label: Some(label),
            format: Some(TextureFormat::Rgba16Float),
            dimension: Some(TextureViewDimension::D2Array),
            aspect: TextureAspect::All,
            base_mip_level: 0,
            mip_level_count: Some(1),
            base_array_layer: 0,
            array_layer_count: Some(3),
            usage: None,
        })
    }

    fn pool_flux_config() -> FluidFluxGpuConfig {
        FluidFluxGpuConfig {
            width: FLUX_GRID_DIM,
            height: FLUX_GRID_DIM,
            cell_size: FLUX_CELL_SIZE,
            gravity: 9.81,
            flux_damping: 0.35,
            max_velocity: 8.0,
            wet_depth_threshold: 0.005,
            wetness_dry_rate: 0.12,
            breaking_steepness_threshold: 0.20,
            shoreline_foam_depth: 0.45,
            foam_wave_generate: 2.6,
            foam_shallow_generate: 1.8,
            foam_decay: 0.55,
        }
    }

    fn fallback_flux_view(d: &Device, q: &Queue) -> TextureView {
        let size = Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        };
        let tex = d.create_texture(&TextureDescriptor {
            label: Some("FluidFlux fallback texture"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba16Float,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let zero: [u16; 4] = [0x0000; 4];
        q.write_texture(
            tex.as_image_copy(),
            bytemuck::cast_slice(&zero),
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(8),
                rows_per_image: Some(1),
            },
            size,
        );
        tex.create_view(&TextureViewDescriptor {
            label: Some("FluidFlux fallback view"),
            format: Some(TextureFormat::Rgba16Float),
            dimension: Some(TextureViewDimension::D2),
            ..Default::default()
        })
    }

    fn fallback_scene_color_view(d: &Device, q: &Queue) -> TextureView {
        let size = Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        };
        let tex = d.create_texture(&TextureDescriptor {
            label: Some("Water refraction fallback scene texture"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let zero: [u8; 4] = [0, 0, 0, 255];
        q.write_texture(
            tex.as_image_copy(),
            &zero,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4),
                rows_per_image: Some(1),
            },
            size,
        );
        tex.create_view(&TextureViewDescriptor {
            label: Some("Water refraction fallback scene view"),
            format: Some(TextureFormat::Rgba8Unorm),
            dimension: Some(TextureViewDimension::D2),
            ..Default::default()
        })
    }

    fn fallback_scene_depth_view(d: &Device, q: &Queue) -> TextureView {
        let size = Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        };
        let tex = d.create_texture(&TextureDescriptor {
            label: Some("Water refraction fallback depth texture"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Depth32Float,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = tex.create_view(&TextureViewDescriptor {
            label: Some("Water refraction fallback depth view"),
            format: Some(TextureFormat::Depth32Float),
            dimension: Some(TextureViewDimension::D2),
            ..Default::default()
        });
        let mut encoder = d.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("Water fallback depth clear"),
        });
        {
            let _pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("Water fallback depth clear pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: &view,
                    depth_ops: Some(Operations {
                        load: LoadOp::Clear(1.0),
                        store: StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
        }
        q.submit(Some(encoder.finish()));
        view
    }

    #[allow(clippy::too_many_arguments)]
    fn make_sea_bind_group(
        d: &Device,
        layout: &BindGroupLayout,
        disp_view: &TextureView,
        nf_view: &TextureView,
        sampler: &Sampler,
        flux_view: &TextureView,
        scene_color_view: &TextureView,
        scene_depth_view: &TextureView,
    ) -> BindGroup {
        d.create_bind_group(&BindGroupDescriptor {
            label: Some("IFFT ocean + refraction bind group"),
            layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::TextureView(disp_view),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::TextureView(nf_view),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::Sampler(sampler),
                },
                BindGroupEntry {
                    binding: 3,
                    resource: BindingResource::TextureView(flux_view),
                },
                BindGroupEntry {
                    binding: 4,
                    resource: BindingResource::TextureView(scene_color_view),
                },
                BindGroupEntry {
                    binding: 5,
                    resource: BindingResource::TextureView(scene_depth_view),
                },
            ],
        })
    }

    fn init_fluid_flux(d: &Device, q: &Queue) -> Option<(FluidFluxGpu, FluxBlit)> {
        let flux_guard = d.push_error_scope(ErrorFilter::Validation);
        let cfg = Self::pool_flux_config();
        let init_cells = vec![
            GpuFluxCell {
                terrain_height: 0.0,
                water_depth: FLUX_REST_DEPTH,
                wetness_mask: 1.0,
                ..GpuFluxCell::default()
            };
            cfg.cell_count()
        ];
        let mut solver = FluidFluxGpu::new(d, cfg, Some(&init_cells));
        let tex_size = Extent3d {
            width: FLUX_GRID_DIM,
            height: FLUX_GRID_DIM,
            depth_or_array_layers: 1,
        };
        let tex = d.create_texture(&TextureDescriptor {
            label: Some("FluidFlux live wave texture"),
            size: tex_size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba16Float,
            usage: TextureUsages::TEXTURE_BINDING
                | TextureUsages::STORAGE_BINDING
                | TextureUsages::COPY_DST
                | TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = tex.create_view(&TextureViewDescriptor {
            label: Some("FluidFlux live wave view"),
            format: Some(TextureFormat::Rgba16Float),
            dimension: Some(TextureViewDimension::D2),
            ..Default::default()
        });
        let bgl = d.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("FluidFlux blit bgl"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::StorageTexture {
                        access: StorageTextureAccess::WriteOnly,
                        format: TextureFormat::Rgba16Float,
                        view_dimension: TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });
        let pl = d.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("FluidFlux blit pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let sm = d.create_shader_module(ShaderModuleDescriptor {
            label: Some("FluidFlux blit wgsl"),
            source: ShaderSource::Wgsl(FLUX_BLIT_WGSL.into()),
        });
        let pipe = d.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("cs_flux_blit"),
            layout: Some(&pl),
            module: &sm,
            entry_point: Some("cs_flux_blit"),
            compilation_options: Default::default(),
            cache: None,
        });
        let make_bg = |buf: &Buffer| {
            d.create_bind_group(&BindGroupDescriptor {
                label: Some("FluidFlux blit bg"),
                layout: &bgl,
                entries: &[
                    BindGroupEntry {
                        binding: 0,
                        resource: buf.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::TextureView(&view),
                    },
                ],
            })
        };
        let bg0 = make_bg(solver.active_cell_buffer());
        solver.step_gpu(d, q, 1.0 / 120.0);
        let bg1 = make_bg(solver.active_cell_buffer());
        solver.step_gpu(d, q, 1.0 / 120.0);
        let blit = FluxBlit {
            pipe,
            bgs: [bg0, bg1],
            active_parity: 0,
            _tex: tex,
            view,
        };
        blit.dispatch(d, q);
        if pollster::block_on(flux_guard.pop()).is_none() {
            Some((solver, blit))
        } else {
            None
        }
    }

    pub(crate) fn new(
        d: &Device,
        q: &Queue,
        fmt: TextureFormat,
        samples: u32,
        field: Option<&Heightfield>,
        ocean: Option<(f32, f32)>,
        pools: impl Iterator<Item = Mat4>,
        details: &BindGroupLayout,
    ) -> Result<Self, String> {
        let mut frame = [0.; LAND_FLOATS];
        let mut pool_inverses = [Mat4::IDENTITY; POOL_LIMIT];
        let mut pool_ys = [0.0f32; POOL_LIMIT];
        let mut pool_bounds = [([0.0f32; 3], [0.0f32; 3]); POOL_LIMIT];
        let mut count = 0u32;
        for (i, pool) in pools.enumerate() {
            let inv = pool.inverse();
            if i >= POOL_LIMIT || !pool.is_finite() || !inv.is_finite() {
                return Err("Unsupported pool count or invalid surface transform".into());
            }
            let offset = POOL_START + i * 16;
            frame[offset..offset + 16].copy_from_slice(&pool.to_cols_array());
            pool_inverses[i] = inv;
            pool_ys[i] = pool.w_axis.y;
            let mut bmin = Vec3::splat(f32::INFINITY);
            let mut bmax = Vec3::splat(f32::NEG_INFINITY);
            for sx in [-1.0_f32, 1.0_f32] {
                for sz in [-1.0_f32, 1.0_f32] {
                    let corner = pool.transform_point3(Vec3::new(sx, 0.0, sz));
                    bmin = bmin.min(corner);
                    bmax = bmax.max(corner);
                }
            }
            let pad = Vec3::new(0.05, 0.65, 0.05);
            pool_bounds[i] = ((bmin - pad).to_array(), (bmax + pad).to_array());
            count += 1;
        }
        let guard = d.push_error_scope(ErrorFilter::Validation);
        let uniform = d.create_buffer(&BufferDescriptor {
            label: Some("Coastal light"),
            size: (LAND_FLOATS * 4) as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let (w, h) = field.map_or((1, 1), |s| (s.width as u32, s.height as u32));
        let size = Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        };
        let tex = d.create_texture(&TextureDescriptor {
            label: Some("Authored heightfield"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::R16Uint,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let (origin, spacing, data) =
            field.map_or((Vec3::ZERO, Vec3::ONE, &[0u16][..]), Heightfield::grid);
        q.write_texture(
            tex.as_image_copy(),
            bytemuck::cast_slice(data),
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 2),
                rows_per_image: Some(h),
            },
            size,
        );
        let layout = d.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Landscape inputs"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::VERTEX_FRAGMENT,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::VERTEX_FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Uint,
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let group = d.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::TextureView(&tex.create_view(&Default::default())),
                },
            ],
        });
        let ifft_ocean = if ocean.is_some() {
            let ifft_guard = d.push_error_scope(ErrorFilter::Validation);
            let solver = IfftOceanGpu::new(d, q, Self::coastal_ifft_config());
            solver.step_gpu(d, q, 0.0, 1.0 / 60.0);
            if pollster::block_on(ifft_guard.pop()).is_none() {
                Some(solver)
            } else {
                None
            }
        } else {
            None
        };
        let (fluid_flux, flux_blit) = if count > 0 || ocean.is_some() {
            match Self::init_fluid_flux(d, q) {
                Some((solver, blit)) => (Some(solver), Some(blit)),
                None => (None, None),
            }
        } else {
            (None, None)
        };
        let ifft_layout = d.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("IFFT ocean textures"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::VERTEX_FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::VERTEX_FRAGMENT,
                    ty: BindingType::Sampler(SamplerBindingType::Filtering),
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 3,
                    visibility: ShaderStages::VERTEX_FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 4,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 5,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Depth,
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let ifft_sampler = d.create_sampler(&SamplerDescriptor {
            label: Some("IFFT ocean sampler"),
            address_mode_u: AddressMode::Repeat,
            address_mode_v: AddressMode::Repeat,
            address_mode_w: AddressMode::ClampToEdge,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: MipmapFilterMode::Linear,
            ..Default::default()
        });
        // IEEE-754 binary16: 0.0 = 0x0000, 1.0 = 0x3C00
        let (fallback_disp, fallback_nf) = if ifft_ocean.is_some() {
            (None, None)
        } else {
            (
                Some(Self::fallback_ifft_array_view(
                    d,
                    q,
                    "IFFT fallback displacement",
                    [0x0000, 0x0000, 0x0000, 0x3C00],
                )),
                Some(Self::fallback_ifft_array_view(
                    d,
                    q,
                    "IFFT fallback normal foam",
                    [0x0000, 0x3C00, 0x0000, 0x0000],
                )),
            )
        };
        let fallback_flux = if flux_blit.is_some() {
            None
        } else {
            Some(Self::fallback_flux_view(d, q))
        };
        let fallback_scene = Self::fallback_scene_color_view(d, q);
        let fallback_depth = Self::fallback_scene_depth_view(d, q);
        let disp_view = ifft_ocean
            .as_ref()
            .map(IfftOceanGpu::displacement_view)
            .unwrap_or_else(|| fallback_disp.as_ref().unwrap());
        let nf_view = ifft_ocean
            .as_ref()
            .map(IfftOceanGpu::normal_foam_view)
            .unwrap_or_else(|| fallback_nf.as_ref().unwrap());
        let flux_view = flux_blit
            .as_ref()
            .map(|b| &b.view)
            .unwrap_or_else(|| fallback_flux.as_ref().unwrap());
        let ifft_bind_group = Self::make_sea_bind_group(
            d,
            &ifft_layout,
            disp_view,
            nf_view,
            &ifft_sampler,
            flux_view,
            &fallback_scene,
            &fallback_depth,
        );
        let scene_blit_bgl = d.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Water scene copy bgl"),
            entries: &[BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Texture {
                    sample_type: TextureSampleType::Float { filterable: false },
                    view_dimension: TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let scene_blit_pl = d.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("Water scene copy pl"),
            bind_group_layouts: &[Some(&scene_blit_bgl)],
            immediate_size: 0,
        });
        let scene_blit_sm = d.create_shader_module(ShaderModuleDescriptor {
            label: Some("Water scene copy wgsl"),
            source: ShaderSource::Wgsl(SCENE_BLIT_WGSL.into()),
        });
        let scene_blit_pipe = d.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Water scene copy"),
            layout: Some(&scene_blit_pl),
            vertex: VertexState {
                module: &scene_blit_sm,
                entry_point: Some("vs_blit"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(FragmentState {
                module: &scene_blit_sm,
                entry_point: Some("fs_blit"),
                compilation_options: Default::default(),
                targets: &[Some(ColorTargetState {
                    format: fmt,
                    blend: None,
                    write_mask: ColorWrites::ALL,
                })],
            }),
            primitive: PrimitiveState::default(),
            depth_stencil: None,
            multisample: MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let depth_blit_bgl = d.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Water scene depth copy bgl"),
            entries: &[BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Texture {
                    sample_type: TextureSampleType::Depth,
                    view_dimension: TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let depth_blit_pl = d.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("Water scene depth copy pl"),
            bind_group_layouts: &[Some(&depth_blit_bgl)],
            immediate_size: 0,
        });
        let depth_blit_sm = d.create_shader_module(ShaderModuleDescriptor {
            label: Some("Water scene depth copy wgsl"),
            source: ShaderSource::Wgsl(DEPTH_BLIT_WGSL.into()),
        });
        let depth_blit_pipe = d.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Water scene depth copy"),
            layout: Some(&depth_blit_pl),
            vertex: VertexState {
                module: &depth_blit_sm,
                entry_point: Some("vs_depth_blit"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(FragmentState {
                module: &depth_blit_sm,
                entry_point: Some("fs_depth_blit"),
                compilation_options: Default::default(),
                targets: &[],
            }),
            primitive: PrimitiveState::default(),
            depth_stencil: Some(DepthStencilState {
                format: TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let pbr_atlas = ProceduralPbrAtlas::generate(128, 0xFE4B_A01C).upload_to_wgpu(d, q);
        let pbr_atlas_layout = d.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Procedural PBR material atlas layout"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 3,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Sampler(SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let pbr_atlas_bg = d.create_bind_group(&BindGroupDescriptor {
            label: Some("Procedural PBR material atlas bind group"),
            layout: &pbr_atlas_layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::TextureView(&pbr_atlas.albedo_view),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::TextureView(&pbr_atlas.normal_view),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::TextureView(&pbr_atlas.rma_view),
                },
                BindGroupEntry {
                    binding: 3,
                    resource: BindingResource::Sampler(&pbr_atlas.sampler),
                },
            ],
        });
        let pipes = d.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&layout), Some(details)],
            immediate_size: 0,
        });
        let land_pipes = d.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("Land PBR pipeline layout"),
            bind_group_layouts: &[
                Some(&layout),
                Some(details),
                Some(&ifft_layout),
                Some(&pbr_atlas_layout),
            ],
            immediate_size: 0,
        });
        let sea_pipes = d.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("Sea pipeline layout"),
            bind_group_layouts: &[Some(&layout), Some(details), Some(&ifft_layout)],
            immediate_size: 0,
        });
        let shader = d.create_shader_module(include_wgsl!("hyper_land.wgsl"));
        let pipe = |name: &str, pipe_layout: &PipelineLayout| {
            d.create_render_pipeline(&RenderPipelineDescriptor {
                label: Some(name),
                layout: Some(pipe_layout),
                vertex: VertexState {
                    module: &shader,
                    entry_point: Some(&format!("{name}_vs")),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(FragmentState {
                    module: &shader,
                    entry_point: Some(&format!("{name}_fs")),
                    compilation_options: Default::default(),
                    targets: &[Some(ColorTargetState {
                        format: fmt,
                        blend: if name == "sea" {
                            Some(BlendState::ALPHA_BLENDING)
                        } else {
                            None
                        },
                        write_mask: ColorWrites::ALL,
                    })],
                }),
                primitive: PrimitiveState::default(),
                depth_stencil: Some(DepthStencilState {
                    format: TextureFormat::Depth32Float,
                    depth_write_enabled: Some(name != "sky"),
                    depth_compare: Some(CompareFunction::LessEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: MultisampleState {
                    count: samples,
                    ..Default::default()
                },
                multiview_mask: None,
                cache: None,
            })
        };
        let (sky, tiles, sea) = (
            pipe("sky", &pipes),
            pipe("land", &land_pipes),
            pipe("sea", &sea_pipes),
        );
        if let Some(error) = pollster::block_on(guard.pop()) {
            return Err(error.to_string());
        }
        let (nx, ny) = ((w - 1) / 126, (h - 1) / 126);
        if nx * 126 != w - 1 || ny * 126 != h - 1 || nx * ny >= 65535 {
            return Err("Unexpected terrain patch topology".into());
        }
        frame[36..40].copy_from_slice(&origin.extend(ocean.map_or(-100., |o| o.0)).to_array());
        frame[40..44].copy_from_slice(
            &spacing
                .extend(if fmt.is_srgb() { 1. } else { 0. })
                .to_array(),
        );
        frame[44..48].copy_from_slice(&[w as f32, h as f32, nx as f32, ocean.map_or(0., |o| o.1)]);
        let mut tile_bounds = Vec::with_capacity((nx * ny) as usize);
        for j in 0..ny {
            let y0 = (j * 126) as usize;
            let y1 = ((j + 1) * 126) as usize;
            let min_x = origin.x + y0 as f32 * spacing.y - 0.05;
            let max_x = origin.x + y1 as f32 * spacing.y + 0.05;
            let center_x = origin.x + (j as f32 + 0.5) * 126.0 * spacing.y;
            for i in 0..nx {
                let x0 = (i * 126) as usize;
                let x1 = ((i + 1) * 126) as usize;
                let mut min_raw = u16::MAX;
                let mut max_raw = u16::MIN;
                for y in y0..=y1 {
                    let row = &data[y * w as usize + x0..=y * w as usize + x1];
                    for &sample in row {
                        min_raw = min_raw.min(sample);
                        max_raw = max_raw.max(sample);
                    }
                }
                let min_y = origin.y + (min_raw as f32 - 32768.0) * spacing.z - 0.05;
                let max_y = origin.y + (max_raw as f32 - 32768.0) * spacing.z + 0.05;
                let min_z = origin.z - x1 as f32 * spacing.x - 0.05;
                let max_z = origin.z - x0 as f32 * spacing.x + 0.05;
                let center_z = origin.z - (i as f32 + 0.5) * 126.0 * spacing.x;
                tile_bounds.push(TileBound {
                    instance: i + j * nx,
                    center_x,
                    center_z,
                    min: [min_x, min_y, min_z],
                    max: [max_x, max_y, max_z],
                });
            }
        }
        Ok(Self {
            sky,
            tiles,
            sea,
            device: d.clone(),
            format: fmt,
            ocean_grid: None,
            group,
            _pbr_atlas: pbr_atlas,
            pbr_atlas_bg,
            ifft_ocean,
            fluid_flux,
            flux_blit,
            ifft_layout,
            ifft_sampler,
            fallback_disp,
            fallback_nf,
            fallback_flux,
            fallback_scene,
            fallback_depth,
            ifft_bind_group,
            scene_blit_pipe,
            scene_blit_bgl,
            refract_target: None,
            depth_blit_pipe,
            depth_blit_bgl,
            refract_depth_target: None,
            last_ifft_time: None,
            last_flux_time: None,
            pending_splash_speed: 0.0,
            queued_flux_events: Vec::with_capacity(MAX_QUEUED_IMPULSES),
            impulse_scratch: Vec::with_capacity(MAX_QUEUED_IMPULSES * 2 + 2),
            coastal_wave_forcing: None,
            pool_inverses,
            pool_ys,
            pool_bounds,
            uniform,
            frame,
            uploaded_frame: frame,
            uniform_uploaded: false,
            has_inv_clip: false,
            cached_cull_key: None,
            nx,
            ny,
            tile_bounds,
            commands: Vec::with_capacity((nx * ny) as usize),
            water: ocean.is_some(),
            ocean_visible: ocean.is_some(),
            pools: count,
            visible_pool_mask: if count == 0 { 0 } else { (1u8 << count) - 1 },
        })
    }
    pub(crate) fn style(&mut self, golden: bool) {
        self.frame[51] = f32::from(golden);
        if golden && self.water && self.ocean_grid.is_none() {
            self.ocean_grid = Some(self.device.create_buffer_init(&util::BufferInitDescriptor {
                label: Some("Ocean grid"),
                contents: bytemuck::cast_slice(&grid()),
                usage: BufferUsages::INDEX,
            }));
        }
    }
    pub(crate) fn water_motion(&mut self, velocity: Vec3, width: u32, horizontal: f32) {
        let planar = velocity.with_y(0.);
        let heading = planar.normalize_or(Vec3::NEG_Z);
        let speed = if planar.is_finite() {
            planar.length().min(7.)
        } else {
            0.
        };
        let vertical = if velocity.y.is_finite() {
            velocity.y.abs() * 0.6
        } else {
            0.
        };
        self.pending_splash_speed = (speed + vertical).min(8.0);
        self.frame[CLIMATE_END..POOL_START].copy_from_slice(&[
            heading.x,
            heading.z,
            speed,
            2. * (0.5 * horizontal.to_radians()).tan() / width.max(1) as f32,
        ]);
    }

    fn world_xz_to_flux_cell(&self, world_xz: [f32; 2]) -> (f32, f32) {
        let max_cell = FLUX_GRID_DIM as f32 - 1.0;
        for i in 0..self.pools as usize {
            let local = self.pool_inverses[i].transform_point3(Vec3::new(
                world_xz[0],
                self.pool_ys[i],
                world_xz[1],
            ));
            if local.x.abs() <= 1.05 && local.z.abs() <= 1.05 {
                let u = (local.x * 0.5 + 0.5).clamp(0.03, 0.97);
                let v = (local.z * 0.5 + 0.5).clamp(0.03, 0.97);
                return (u * max_cell, v * max_cell);
            }
        }
        let u = (world_xz[0] / FLUX_COAST_SPAN).rem_euclid(1.0);
        let v = (world_xz[1] / FLUX_COAST_SPAN).rem_euclid(1.0);
        (u * max_cell, v * max_cell)
    }

    fn push_flux_event(&mut self, event: QueuedFluxEvent) {
        if self.fluid_flux.is_some() && self.queued_flux_events.len() < MAX_QUEUED_IMPULSES {
            self.queued_flux_events.push(event);
        }
    }

    #[allow(dead_code)]
    pub(crate) fn inject_player_wake(
        &mut self,
        world_xz: [f32; 2],
        radius_m: f32,
        velocity_xz: [f32; 2],
        splash_strength: f32,
    ) {
        if !world_xz[0].is_finite()
            || !world_xz[1].is_finite()
            || !radius_m.is_finite()
            || !velocity_xz[0].is_finite()
            || !velocity_xz[1].is_finite()
            || !splash_strength.is_finite()
        {
            return;
        }
        let speed = velocity_xz[0].hypot(velocity_xz[1]).min(12.0);
        let strength = splash_strength.max(0.0).min(4.0);
        if strength <= 1e-4 && speed <= 0.05 {
            return;
        }
        let (cx, cz) = self.world_xz_to_flux_cell(world_xz);
        let radius_cells = (radius_m.max(0.125) / FLUX_CELL_SIZE).clamp(0.5, 16.0);
        let depth_delta = (0.04 + 0.12 * strength).min(0.45);
        let radial_velocity = (0.8 + 1.4 * strength + 0.35 * speed).min(6.0);
        let foam_boost = (0.15 + 0.35 * strength).clamp(0.0, 0.9);
        self.push_flux_event(QueuedFluxEvent::Impulse(GpuFluxImpulse::radial_splash(
            cx,
            cz,
            radius_cells,
            depth_delta,
            radial_velocity,
            foam_boost,
        )));
        if speed > 0.05 {
            self.push_flux_event(QueuedFluxEvent::Impulse(GpuFluxImpulse::waterfall(
                cx,
                cz,
                (radius_cells * 0.85).max(0.5),
                (0.02 * strength).min(0.15),
                velocity_xz[0].clamp(-8.0, 8.0),
                velocity_xz[1].clamp(-8.0, 8.0),
                (0.10 * strength).clamp(0.0, 0.5),
            )));
        }
    }

    #[allow(dead_code)]
    pub(crate) fn inject_waterfall_plunge(
        &mut self,
        plunge_xz: [f32; 2],
        cliff_lip_xz: [f32; 2],
        discharge_m3_s: f32,
        flood_surge: f32,
    ) {
        if !plunge_xz[0].is_finite()
            || !plunge_xz[1].is_finite()
            || !cliff_lip_xz[0].is_finite()
            || !cliff_lip_xz[1].is_finite()
            || !discharge_m3_s.is_finite()
            || !flood_surge.is_finite()
        {
            return;
        }
        let surge = flood_surge.clamp(0.0, 4.0);
        let effective_discharge = discharge_m3_s.max(0.0) * (1.0 + surge);
        if effective_discharge <= 1e-4 {
            return;
        }
        let (plunge_x, plunge_z) = self.world_xz_to_flux_cell(plunge_xz);
        let (lip_x, lip_z) = self.world_xz_to_flux_cell(cliff_lip_xz);
        let mut dir_x = plunge_x - lip_x;
        let mut dir_z = plunge_z - lip_z;
        let len = dir_x.hypot(dir_z);
        if len > 1e-4 {
            dir_x /= len;
            dir_z /= len;
        } else {
            dir_x = 1.0;
            dir_z = 0.0;
        }
        let source = FloodSource {
            source_x: lip_x,
            source_z: lip_z,
            radius_cells: 3.5,
            discharge_rate_m3_s: effective_discharge,
            surge_pulse_duration_s: 0.0,
            flow_dir_x: dir_x,
            flow_dir_z: dir_z,
            exit_speed_mps: (2.0 + 3.0 * surge).min(8.0),
            foam_boost: (0.20 + 0.35 * surge).clamp(0.0, 0.85),
        };
        let spillway = WaterfallSpillway {
            lip_x,
            lip_z,
            cliff_drop_elevation_m: (6.0 + len * FLUX_CELL_SIZE * 2.0).clamp(6.0, 32.0),
            spillway_width_cells: 4.0,
            plunge_x,
            plunge_z,
            plunge_radius_cells: 4.5,
        };
        self.push_flux_event(QueuedFluxEvent::WaterfallPlunge {
            source,
            spillway,
            discharge_m3_s: effective_discharge,
        });
    }

    #[allow(dead_code)]
    pub(crate) fn enable_coastal_shoaling_waves(
        &mut self,
        enabled: bool,
        wave_height_m: f32,
        period_s: f32,
    ) {
        if enabled
            && wave_height_m.is_finite()
            && period_s.is_finite()
            && wave_height_m > 0.0
            && period_s > 0.0
        {
            self.coastal_wave_forcing = Some(CoastalWaveForcing {
                wave_height_m: wave_height_m.clamp(0.01, 4.0),
                period_s: period_s.clamp(0.25, 25.0),
                ..CoastalWaveForcing::default()
            });
        } else {
            self.coastal_wave_forcing = None;
        }
    }
    fn upload_dirty_frame(&mut self, q: &Queue) {
        if !self.uniform_uploaded {
            q.write_buffer(&self.uniform, 0, bytemuck::cast_slice(&self.frame));
            self.uploaded_frame = self.frame;
            self.uniform_uploaded = true;
            return;
        }
        let cur: &[u32; LAND_FLOATS] = bytemuck::cast_ref(&self.frame);
        let prev: &[u32; LAND_FLOATS] = bytemuck::cast_ref(&self.uploaded_frame);
        let Some(first) = cur.iter().zip(prev).position(|(a, b)| a != b) else {
            return;
        };
        let last = cur
            .iter()
            .zip(prev)
            .rposition(|(a, b)| a != b)
            .expect("non-empty diff")
            + 1;
        q.write_buffer(
            &self.uniform,
            (first * 4) as u64,
            bytemuck::cast_slice(&self.frame[first..last]),
        );
        self.uploaded_frame[first..last].copy_from_slice(&self.frame[first..last]);
    }
    fn cull_and_schedule(&mut self, clip: Mat4, eye: Vec3) {
        let clip_cols = clip.to_cols_array();
        let golden = self.frame[51] > 0.5;
        let cull_key = (clip_cols, eye.to_array(), golden);
        if self.cached_cull_key.as_ref() == Some(&cull_key) {
            return;
        }
        self.cached_cull_key = Some(cull_key);
        let frustum = FrustumPlanes::new(clip);

        if self.water {
            let sea_y = self.frame[39];
            let extent = if eye.y - sea_y > 28.0 {
                self.frame[47].max(3450.0)
            } else {
                self.frame[47]
            };
            self.ocean_visible = frustum.intersects_aabb(
                [-extent, sea_y - 8.0, -extent],
                [extent, sea_y + 8.0, extent],
            );
        } else {
            self.ocean_visible = false;
        }

        let mut pool_mask = 0u8;
        if golden {
            for i in 0..self.pools as usize {
                let (bmin, bmax) = self.pool_bounds[i];
                if frustum.intersects_aabb(bmin, bmax) {
                    pool_mask |= 1u8 << i;
                }
            }
        }
        self.visible_pool_mask = pool_mask;

        self.commands.clear();
        for bound in &self.tile_bounds {
            if !frustum.intersects_aabb(bound.min, bound.max) {
                continue;
            }
            let dx = eye.x - bound.center_x;
            let dz = eye.z - bound.center_z;
            let dist_sq = dx * dx + dz * dz;
            let dense = golden && dist_sq < 96.0 * 96.0;
            let near = dist_sq < 169.0 * 169.0;
            let (instance, vertices) = if dense {
                (bound.instance + 131072, 126 * 126 * 6)
            } else if near {
                (bound.instance, 63 * 63 * 6)
            } else {
                (bound.instance + 65536, 21 * 21 * 6)
            };
            self.commands.push(TileCommand {
                dist_sq,
                instance,
                vertices,
            });
        }
        self.commands
            .sort_unstable_by(|a, b| a.dist_sq.total_cmp(&b.dist_sq));
    }
    pub(crate) fn prepare(
        &mut self,
        q: &Queue,
        clip: Mat4,
        eye: Vec3,
        hero: Vec3,
        t: f32,
        sky: Sky,
    ) {
        let clip_cols = clip.to_cols_array();
        if !self.has_inv_clip || self.frame[..16] != clip_cols {
            self.frame[..16].copy_from_slice(&clip_cols);
            self.frame[16..32].copy_from_slice(&clip.inverse().to_cols_array());
            self.has_inv_clip = true;
        }
        self.frame[32..36].copy_from_slice(&eye.extend(t).to_array());
        sky.write(&mut self.frame[52..CLIMATE_END]);
        self.frame[48..51].copy_from_slice(&hero.to_array());
        self.upload_dirty_frame(q);

        let step_ifft = if self.water && self.ifft_ocean.is_some() {
            match self.last_ifft_time {
                Some(prev) if prev == t => None,
                Some(prev) => {
                    self.last_ifft_time = Some(t);
                    Some((t - prev).clamp(0.0, 0.1))
                }
                None => {
                    self.last_ifft_time = Some(t);
                    Some(1.0 / 60.0)
                }
            }
        } else {
            None
        };
        let has_flux = self.fluid_flux.is_some() && self.flux_blit.is_some();
        let flux_idle = has_flux
            && self.last_flux_time == Some(t)
            && self.queued_flux_events.is_empty()
            && self.pending_splash_speed <= 0.12
            && self.coastal_wave_forcing.is_none();

        if step_ifft.is_some() || (has_flux && !flux_idle) {
            let mut encoder = self
                .device
                .create_command_encoder(&CommandEncoderDescriptor {
                    label: Some("hyper_land water simulation encoder"),
                });
            if let (Some(dt), Some(ifft)) = (step_ifft, &self.ifft_ocean) {
                ifft.encode_step(&mut encoder, q, t, dt);
            }
            if has_flux && !flux_idle {
                self.flush_and_step_fluid_flux_into(&mut encoder, q, hero, t);
            }
            q.submit(Some(encoder.finish()));
        }

        self.cull_and_schedule(clip, eye);
    }
    pub(crate) fn has_water(&self) -> bool {
        (self.water && self.ocean_visible)
            || (self.pools > 0 && self.frame[51] > 0.5 && self.visible_pool_mask != 0)
    }

    fn rebuild_sea_bind_group(&mut self) {
        let disp_view = self
            .ifft_ocean
            .as_ref()
            .map(IfftOceanGpu::displacement_view)
            .unwrap_or_else(|| self.fallback_disp.as_ref().unwrap());
        let nf_view = self
            .ifft_ocean
            .as_ref()
            .map(IfftOceanGpu::normal_foam_view)
            .unwrap_or_else(|| self.fallback_nf.as_ref().unwrap());
        let flux_view = self
            .flux_blit
            .as_ref()
            .map(|b| &b.view)
            .unwrap_or_else(|| self.fallback_flux.as_ref().unwrap());
        let color_view = self
            .refract_target
            .as_ref()
            .map(|t| &t.view)
            .unwrap_or(&self.fallback_scene);
        let depth_view = self
            .refract_depth_target
            .as_ref()
            .map(|t| &t.view)
            .unwrap_or(&self.fallback_depth);
        self.ifft_bind_group = Self::make_sea_bind_group(
            &self.device,
            &self.ifft_layout,
            disp_view,
            nf_view,
            &self.ifft_sampler,
            flux_view,
            color_view,
            depth_view,
        );
    }

    /// Snapshot the rendered opaque scene color into a reusable texture for
    /// water refraction and screen-space reflections. Reallocates only on resize.
    pub(crate) fn capture_scene_color(
        &mut self,
        encoder: &mut CommandEncoder,
        src_color: &TextureView,
        size: [u32; 2],
    ) {
        let [w, h] = size;
        if w == 0 || h == 0 {
            return;
        }
        if self.refract_target.as_ref().is_none_or(|t| t.size != size) {
            let tex = self.device.create_texture(&TextureDescriptor {
                label: Some("Water refraction scene color"),
                size: Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: self.format,
                usage: TextureUsages::RENDER_ATTACHMENT
                    | TextureUsages::TEXTURE_BINDING
                    | TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let view = tex.create_view(&Default::default());
            let blit_bg = self.device.create_bind_group(&BindGroupDescriptor {
                label: Some("Water scene copy bg"),
                layout: &self.scene_blit_bgl,
                entries: &[BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::TextureView(src_color),
                }],
            });
            self.refract_target = Some(RefractTarget {
                size,
                _tex: tex,
                view,
                blit_bg,
            });
            self.rebuild_sea_bind_group();
        }
        let target = self.refract_target.as_ref().unwrap();
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("Water scene color copy"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: &target.view,
                depth_slice: None,
                resolve_target: None,
                ops: Operations {
                    load: LoadOp::Clear(Color::BLACK),
                    store: StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            ..Default::default()
        });
        pass.set_pipeline(&self.scene_blit_pipe);
        pass.set_bind_group(0, &target.blit_bg, &[]);
        pass.draw(0..3, 0..1);
    }

    /// Snapshot the rendered opaque scene depth into a reusable `Depth32Float`
    /// texture (`refract_depth_tex`, `@group(2) @binding(5)`) for true per-pixel
    /// object-contact water thickness and Beer-Lambert attenuation around docks,
    /// rocks, piers, and wading legs. Reallocates only on resize.
    pub(crate) fn capture_scene_depth(
        &mut self,
        encoder: &mut CommandEncoder,
        src_depth: &TextureView,
        size: [u32; 2],
    ) {
        let [w, h] = size;
        if w == 0 || h == 0 {
            return;
        }
        if self
            .refract_depth_target
            .as_ref()
            .is_none_or(|t| t.size != size)
        {
            let tex = self.device.create_texture(&TextureDescriptor {
                label: Some("Water refraction scene depth"),
                size: Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Depth32Float,
                usage: TextureUsages::RENDER_ATTACHMENT
                    | TextureUsages::TEXTURE_BINDING
                    | TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let view = tex.create_view(&Default::default());
            let blit_bg = self.device.create_bind_group(&BindGroupDescriptor {
                label: Some("Water scene depth copy bg"),
                layout: &self.depth_blit_bgl,
                entries: &[BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::TextureView(src_depth),
                }],
            });
            self.refract_depth_target = Some(RefractDepthTarget {
                size,
                _tex: tex,
                view,
                blit_bg,
            });
            self.rebuild_sea_bind_group();
        }
        let target = self.refract_depth_target.as_ref().unwrap();
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("Water scene depth copy"),
            color_attachments: &[],
            depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                view: &target.view,
                depth_ops: Some(Operations {
                    load: LoadOp::Clear(1.0),
                    store: StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        pass.set_pipeline(&self.depth_blit_pipe);
        pass.set_bind_group(0, &target.blit_bg, &[]);
        pass.draw(0..3, 0..1);
    }

    pub(crate) fn draw_opaque(&self, p: &mut RenderPass<'_>, details: &BindGroup) {
        p.set_pipeline(&self.sky);
        p.set_bind_group(0, &self.group, &[]);
        p.set_bind_group(1, details, &[]);
        p.draw(0..3, 0..1);
        if !self.commands.is_empty() {
            p.set_pipeline(&self.tiles);
            p.set_bind_group(2, &self.ifft_bind_group, &[]);
            p.set_bind_group(3, &self.pbr_atlas_bg, &[]);
            for cmd in &self.commands {
                p.draw(0..cmd.vertices, cmd.instance..cmd.instance + 1);
            }
        }
    }

    fn draw_sea_inner(&self, p: &mut RenderPass<'_>, details: &BindGroup, rebind_shared: bool) {
        let draw_ocean = self.water && self.ocean_visible;
        let draw_pools = self.pools > 0 && self.frame[51] > 0.5 && self.visible_pool_mask != 0;
        if !draw_ocean && !draw_pools {
            return;
        }
        p.set_pipeline(&self.sea);
        if rebind_shared {
            p.set_bind_group(0, &self.group, &[]);
            p.set_bind_group(1, details, &[]);
            p.set_bind_group(2, &self.ifft_bind_group, &[]);
        } else if self.commands.is_empty() {
            // Groups 0 and 1 were already bound by sky; group 2 was skipped when no terrain tiles drew.
            p.set_bind_group(2, &self.ifft_bind_group, &[]);
        }
        if draw_ocean {
            if let Some(indices) = &self.ocean_grid
                && self.frame[51] > 0.5
            {
                p.set_index_buffer(indices.slice(..), IndexFormat::Uint16);
                p.draw_indexed(0..COUNT, 0, 0..1);
            } else {
                p.draw(0..6, 0..1);
            }
        }
        if draw_pools {
            // The active swimming volume has no render mesh. Instance zero
            // stays reserved for the open sea, including in pool-only maps.
            let mut i = 0u32;
            while i < self.pools {
                if (self.visible_pool_mask & (1u8 << i)) == 0 {
                    i += 1;
                    continue;
                }
                let start = i;
                while i < self.pools && (self.visible_pool_mask & (1u8 << i)) != 0 {
                    i += 1;
                }
                p.draw(0..40 * 40 * 6, (1 + start)..(1 + i));
            }
        }
    }

    pub(crate) fn draw_sea(&self, p: &mut RenderPass<'_>, details: &BindGroup) {
        self.draw_sea_inner(p, details, true);
    }

    #[allow(dead_code)]
    pub(crate) fn draw(&self, p: &mut RenderPass<'_>, details: &BindGroup) {
        self.draw_opaque(p, details);
        self.draw_sea_inner(p, details, false);
    }

    fn flush_and_step_fluid_flux_into(
        &mut self,
        encoder: &mut CommandEncoder,
        q: &Queue,
        hero: Vec3,
        t: f32,
    ) -> bool {
        let Some((flux, blit)) = self.fluid_flux.as_mut().zip(self.flux_blit.as_mut()) else {
            self.queued_flux_events.clear();
            return false;
        };
        let dt = match self.last_flux_time {
            Some(prev) => (t - prev).clamp(0.0, 0.05),
            None => 1.0 / 60.0,
        };
        self.last_flux_time = Some(t);
        let mut splash_cell: Option<(f32, f32)> = None;
        for i in 0..self.pools as usize {
            let local = self.pool_inverses[i].transform_point3(hero);
            if local.x.abs() <= 1.05 && local.z.abs() <= 1.05 && local.y >= -2.4 && local.y <= 0.85
            {
                let u = (local.x * 0.5 + 0.5).clamp(0.03, 0.97);
                let v = (local.z * 0.5 + 0.5).clamp(0.03, 0.97);
                splash_cell = Some((
                    u * (FLUX_GRID_DIM as f32 - 1.0),
                    v * (FLUX_GRID_DIM as f32 - 1.0),
                ));
                break;
            }
        }
        if splash_cell.is_none() && self.water {
            let sea_y = self.frame[39];
            let sub = sea_y - hero.y;
            if (-0.55..=2.2).contains(&sub) {
                let u = (hero.x / FLUX_COAST_SPAN).rem_euclid(1.0);
                let v = (hero.z / FLUX_COAST_SPAN).rem_euclid(1.0);
                splash_cell = Some((
                    u * (FLUX_GRID_DIM as f32 - 1.0),
                    v * (FLUX_GRID_DIM as f32 - 1.0),
                ));
            }
        }

        self.impulse_scratch.clear();
        if let Some((cx, cz)) = splash_cell
            && self.pending_splash_speed > 0.12
        {
            let s = (self.pending_splash_speed / 5.0).clamp(0.15, 1.0);
            let cadence = (t * 10.0).cos();
            let depth_delta = cadence * (0.08 + 0.14 * s);
            let radius_cells = 2.2 + 1.8 * s;
            let radial_velocity = 1.4 + 2.8 * s;
            let foam_boost = 0.22 + 0.45 * s;
            self.impulse_scratch.push(GpuFluxImpulse::radial_splash(
                cx,
                cz,
                radius_cells,
                depth_delta,
                radial_velocity,
                foam_boost,
            ));
        }
        let event_dt = dt.max(1.0 / 60.0);
        for event in self.queued_flux_events.drain(..) {
            match event {
                QueuedFluxEvent::Impulse(impulse) => {
                    self.impulse_scratch.push(impulse);
                }
                QueuedFluxEvent::WaterfallPlunge {
                    source,
                    spillway,
                    discharge_m3_s,
                } => {
                    let surge_impulse = source.to_impulse(event_dt, FLUX_CELL_SIZE, 0.0);
                    if surge_impulse.shape[3] > 0.0 || surge_impulse.motion[2] > 0.0 {
                        self.impulse_scratch.push(surge_impulse);
                    }
                    if discharge_m3_s > 0.0 && event_dt > 0.0 {
                        self.impulse_scratch.push(spillway.plunge_impulse(
                            discharge_m3_s,
                            event_dt,
                            FLUX_CELL_SIZE,
                            FLUX_GRAVITY,
                        ));
                    }
                }
            }
        }
        if let Some(forcing) = self.coastal_wave_forcing
            && event_dt > 0.0
            && forcing.wave_height_m > 0.0
        {
            self.impulse_scratch.push(forcing.to_impulse(t, event_dt));
        }

        let mut encoded_any = false;
        if !self.impulse_scratch.is_empty() {
            encoded_any = true;
            let mut chunks = self
                .impulse_scratch
                .chunks(MAX_BATCHED_FLUX_IMPULSES)
                .peekable();
            while let Some(chunk) = chunks.next() {
                flux.encode_impulses(q, encoder, chunk);
                if chunks.peek().is_some() {
                    // Each `encode_impulses` writes `impulse_batch_buf`; submit before next write.
                    let finished = std::mem::replace(
                        encoder,
                        self.device
                            .create_command_encoder(&CommandEncoderDescriptor {
                                label: Some("FluidFlux batch encoder"),
                            }),
                    );
                    q.submit(Some(finished.finish()));
                }
            }
        }
        if dt > 0.0 {
            encoded_any = true;
            let substeps = 2u32;
            let sub_dt = (dt * 0.5).clamp(0.002, 0.02);
            flux.upload_uniforms(q, sub_dt);
            for _ in 0..substeps {
                flux.encode_substep(encoder);
            }
            blit.active_parity = (blit.active_parity + substeps as usize) & 1;
            blit.encode(encoder);
        }
        self.pending_splash_speed *= 0.85;
        encoded_any
    }

    fn flush_and_step_fluid_flux(&mut self, q: &Queue, hero: Vec3, t: f32) {
        if self.fluid_flux.is_none() || self.flux_blit.is_none() {
            self.queued_flux_events.clear();
            return;
        }
        let mut encoder = self
            .device
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some("FluidFlux frame encoder"),
            });
        if self.flush_and_step_fluid_flux_into(&mut encoder, q, hero, t) {
            q.submit(Some(encoder.finish()));
        }
    }
}

#[cfg(test)]
#[path = "hyper_tide_test.rs"]
mod tests;

#[cfg(test)]
#[test]
fn hyper_land_wgsl_validates_on_wgpu_device() {
    let gpu = foreplay_render::WgpuRenderDevice::new_or_fallback();
    let d = gpu
        .device()
        .expect("WgpuRenderDevice must expose a wgpu::Device on Apple Silicon");
    let q = gpu
        .queue()
        .expect("WgpuRenderDevice must expose a wgpu::Queue");
    let details = d.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some("hyper_land_wgsl_test_details"),
        entries: &[
            BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Texture {
                    sample_type: TextureSampleType::Float { filterable: true },
                    view_dimension: TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            BindGroupLayoutEntry {
                binding: 1,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Texture {
                    sample_type: TextureSampleType::Float { filterable: true },
                    view_dimension: TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            BindGroupLayoutEntry {
                binding: 2,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Sampler(SamplerBindingType::Filtering),
                count: None,
            },
        ],
    });
    let mut land = Land::new(
        d,
        q,
        TextureFormat::Rgba8UnormSrgb,
        1,
        None,
        Some((0.0, 1300.0)),
        std::iter::once(Mat4::IDENTITY),
        &details,
    )
    .expect("hyper_land.wgsl failed naga/wgpu validation or pipeline compilation");
    land.style(true);
    land.water_motion(Vec3::new(0.0, 0.0, -2.5), 1280, 60.0);
    assert!(land.ocean_grid.is_some());
    assert!(
        land.ifft_ocean.is_some(),
        "IfftOceanGpu must initialize cleanly on Apple Silicon Metal"
    );
    assert!(
        land.fluid_flux.is_some() && land.flux_blit.is_some(),
        "FluidFluxGpu 64x64 solver and GPU blit pipeline must initialize cleanly on Apple Silicon Metal"
    );
    assert_eq!(land.pools, 1);
    assert_eq!(land._pbr_atlas.resolution, 128);
    assert_eq!(land._pbr_atlas.layer_count, 6);

    // Validate live IFFT step + FluidFlux splash injection/stepping/blit + all 3 render pipelines
    // (sky, land, sea with @group(2) bindings 0..3) on live Apple Silicon Metal.
    let guard = d.push_error_scope(ErrorFilter::Validation);
    if let Some(ifft) = &land.ifft_ocean {
        ifft.step_gpu(d, q, 1.25, 1.0 / 60.0);
    }
    if let (Some(flux), Some(blit)) = (&mut land.fluid_flux, &mut land.flux_blit) {
        flux.inject_impulse(
            d,
            q,
            GpuFluxImpulse::radial_splash(32.0, 32.0, 4.0, 0.28, 2.2, 0.5),
        );
        flux.step_substeps(d, q, 0.012, 4);
        blit.active_parity = (blit.active_parity + 4) & 1;
        blit.dispatch(d, q);
        let snap = flux
            .readback_cells(d, q)
            .expect("FluidFluxGpu readback must succeed on Metal");
        let center_foam = snap.cell(32, 32).foam_density;
        let max_ring_delta = (34..=40)
            .map(|x| (snap.cell(x, 32).water_depth - FLUX_REST_DEPTH).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            center_foam > 0.05 && max_ring_delta > 0.005,
            "FluidFluxGpu must propagate splash wave & foam in pool (center_foam={center_foam}, max_ring_delta={max_ring_delta})"
        );
    }
    let dummy_tex_size = Extent3d {
        width: 1,
        height: 1,
        depth_or_array_layers: 2,
    };
    let dummy_tex = d.create_texture(&TextureDescriptor {
        label: Some("hyper_land_test_details_tex"),
        size: dummy_tex_size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let dummy_view = dummy_tex.create_view(&TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2Array),
        array_layer_count: Some(2),
        ..Default::default()
    });
    let dummy_sampler = d.create_sampler(&SamplerDescriptor::default());
    let details_bg = d.create_bind_group(&BindGroupDescriptor {
        label: Some("hyper_land_test_details_bg"),
        layout: &details,
        entries: &[
            BindGroupEntry {
                binding: 0,
                resource: BindingResource::TextureView(&dummy_view),
            },
            BindGroupEntry {
                binding: 1,
                resource: BindingResource::TextureView(&dummy_view),
            },
            BindGroupEntry {
                binding: 2,
                resource: BindingResource::Sampler(&dummy_sampler),
            },
        ],
    });
    let target_size = Extent3d {
        width: 16,
        height: 16,
        depth_or_array_layers: 1,
    };
    let color_tex = d.create_texture(&TextureDescriptor {
        label: Some("hyper_land_test_color"),
        size: target_size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8UnormSrgb,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let depth_tex = d.create_texture(&TextureDescriptor {
        label: Some("hyper_land_test_depth"),
        size: target_size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Depth32Float,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let color_view = color_tex.create_view(&Default::default());
    let depth_view = depth_tex.create_view(&Default::default());
    let mut encoder = d.create_command_encoder(&CommandEncoderDescriptor {
        label: Some("hyper_land_test_render_pass"),
    });
    // Pass 1: Opaque sky + terrain (also validates 1x1 fallback before capture).
    {
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("hyper_land_test_opaque_pass"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: &color_view,
                depth_slice: None,
                resolve_target: None,
                ops: Operations {
                    load: LoadOp::Clear(Color::BLACK),
                    store: StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                view: &depth_view,
                depth_ops: Some(Operations {
                    load: LoadOp::Clear(1.0),
                    store: StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        land.draw_opaque(&mut pass, &details_bg);
    }
    // Capture pre-water scene color + depth into reusable refract targets and bind @group(2) @binding(4..5).
    land.capture_scene_color(&mut encoder, &color_view, [16, 16]);
    land.capture_scene_depth(&mut encoder, &depth_view, [16, 16]);
    assert_eq!(
        land.refract_target.as_ref().map(|t| t.size),
        Some([16, 16]),
        "refract_color_tex must match captured viewport size"
    );
    assert_eq!(
        land.refract_depth_target.as_ref().map(|t| t.size),
        Some([16, 16]),
        "refract_depth_tex must match captured viewport size"
    );
    // Pass 2: Water refraction + SSR pass with LoadOp::Load on color and depth.
    {
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("hyper_land_test_sea_pass"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: &color_view,
                depth_slice: None,
                resolve_target: None,
                ops: Operations {
                    load: LoadOp::Load,
                    store: StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                view: &depth_view,
                depth_ops: Some(Operations {
                    load: LoadOp::Load,
                    store: StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        land.draw_sea(&mut pass, &details_bg);
    }
    q.submit(Some(encoder.finish()));
    let _ = d.poll(PollType::wait_indefinitely());
    if let Some(err) = pollster::block_on(guard.pop()) {
        panic!(
            "hyper_land live Metal IFFT + refraction/SSR ocean render pass failed validation: {err}"
        );
    }

    // Validate Rgba16Float HDR target compatibility for Fernbank.
    let hdr_land = Land::new(
        d,
        q,
        TextureFormat::Rgba16Float,
        1,
        None,
        Some((0.0, 1300.0)),
        std::iter::once(Mat4::IDENTITY),
        &details,
    )
    .expect("hyper_land pipelines must compile cleanly for Rgba16Float HDR targets");
    assert!(hdr_land.has_water());
}

#[cfg(test)]
#[test]
fn hyper_land_fluid_flux_wake_plunge_and_shoaling_on_metal() {
    let gpu = foreplay_render::WgpuRenderDevice::new_or_fallback();
    let d = gpu
        .device()
        .expect("WgpuRenderDevice must expose a wgpu::Device on Apple Silicon");
    let q = gpu
        .queue()
        .expect("WgpuRenderDevice must expose a wgpu::Queue");
    let details = d.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some("hyper_land_flux_test_details"),
        entries: &[
            BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Texture {
                    sample_type: TextureSampleType::Float { filterable: true },
                    view_dimension: TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            BindGroupLayoutEntry {
                binding: 1,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Texture {
                    sample_type: TextureSampleType::Float { filterable: true },
                    view_dimension: TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            BindGroupLayoutEntry {
                binding: 2,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Sampler(SamplerBindingType::Filtering),
                count: None,
            },
        ],
    });
    let mut land = Land::new(
        d,
        q,
        TextureFormat::Rgba8UnormSrgb,
        1,
        None,
        Some((0.0, 1300.0)),
        std::iter::once(Mat4::IDENTITY),
        &details,
    )
    .expect("Land::new must succeed on Metal");

    let guard = d.push_error_scope(ErrorFilter::Validation);
    land.enable_coastal_shoaling_waves(true, 0.65, 5.0);
    assert!(land.coastal_wave_forcing.is_some());

    // Queue player wake + waterfall plunge and verify MAX_QUEUED_IMPULSES bound holds.
    land.inject_player_wake([0.0, 0.0], 0.9, [2.5, 1.2], 1.5);
    land.inject_waterfall_plunge([0.5, 0.5], [-0.5, -0.5], 28.0, 1.2);
    for i in 0..40 {
        land.inject_player_wake([0.1 * (i as f32 % 4.0), 0.0], 0.6, [1.5, 0.0], 0.8);
    }
    assert_eq!(
        land.queued_flux_events.len(),
        MAX_QUEUED_IMPULSES,
        "queued_flux_events must be bounded by MAX_QUEUED_IMPULSES"
    );

    land.flush_and_step_fluid_flux(q, Vec3::ZERO, 0.016);
    assert!(
        land.queued_flux_events.is_empty(),
        "flush_and_step_fluid_flux must drain all queued impulses"
    );

    let _ = d.poll(PollType::wait_indefinitely());
    if let Some(err) = pollster::block_on(guard.pop()) {
        panic!("FluidFluxGpu wake/plunge/shoaling failed Metal validation: {err}");
    }

    let snap = land
        .fluid_flux
        .as_ref()
        .expect("fluid_flux must be initialized")
        .readback_cells(d, q)
        .expect("FluidFluxGpu readback must succeed on Metal");
    let max_foam = (0..FLUX_GRID_DIM)
        .flat_map(|z| (0..FLUX_GRID_DIM).map(move |x| (x, z)))
        .map(|(x, z)| snap.cell(x, z).foam_density)
        .fold(0.0_f32, f32::max);
    let max_depth_delta = (0..FLUX_GRID_DIM)
        .flat_map(|z| (0..FLUX_GRID_DIM).map(move |x| (x, z)))
        .map(|(x, z)| (snap.cell(x, z).water_depth - FLUX_REST_DEPTH).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_foam > 0.02 && max_depth_delta > 0.005,
        "FluidFluxGpu must show live wake/plunge/shoaling response on Metal (max_foam={max_foam}, max_depth_delta={max_depth_delta})"
    );

    // Verify cs_flux_blit packs (vel_x, vel_z, foam, wetness_mask) into Rgba16Float flux_tex
    // and that rendering land + sea right inside the Underwater Meniscus Band (eye.y near water_level)
    // validates cleanly on Apple Silicon Metal.
    fn f16_bits_to_f32(bits: u16) -> f32 {
        let sign = ((bits & 0x8000) as u32) << 16;
        let exp = ((bits >> 10) & 0x1f) as u32;
        let mant = (bits & 0x03ff) as u32;
        let out = if exp == 0 {
            if mant == 0 {
                sign
            } else {
                let mut m = mant;
                let mut e = 127 - 14;
                while (m & 0x0400) == 0 {
                    m <<= 1;
                    e -= 1;
                }
                sign | (e << 23) | ((m & 0x03ff) << 13)
            }
        } else if exp == 31 {
            sign | 0x7f80_0000 | (mant << 13)
        } else {
            sign | ((exp + (127 - 15)) << 23) | (mant << 13)
        };
        f32::from_bits(out)
    }

    let blit_tex = &land.flux_blit.as_ref().expect("flux_blit present")._tex;
    let row_bytes = 64u32 * 8;
    let readback_buf = d.create_buffer(&BufferDescriptor {
        label: Some("flux_tex readback"),
        size: (row_bytes * 64) as u64,
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = d.create_command_encoder(&CommandEncoderDescriptor {
        label: Some("flux_tex copy + meniscus render"),
    });
    enc.copy_texture_to_buffer(
        TexelCopyTextureInfo {
            texture: blit_tex,
            mip_level: 0,
            origin: Origin3d::ZERO,
            aspect: TextureAspect::All,
        },
        TexelCopyBufferInfo {
            buffer: &readback_buf,
            layout: TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row_bytes),
                rows_per_image: Some(64),
            },
        },
        Extent3d {
            width: 64,
            height: 64,
            depth_or_array_layers: 1,
        },
    );
    q.submit([enc.finish()]);
    let slice = readback_buf.slice(..);
    slice.map_async(MapMode::Read, |r| r.expect("flux_tex map"));
    let _ = d.poll(PollType::wait_indefinitely());
    let mapped = slice.get_mapped_range().expect("flux_tex mapped range");
    let words: &[u16] = bytemuck::cast_slice(&mapped);
    let mut max_abs_vx = 0.0_f32;
    let mut max_abs_vz = 0.0_f32;
    let mut max_tex_foam = 0.0_f32;
    let mut max_tex_wet = 0.0_f32;
    for px in words.chunks_exact(4) {
        let vx = f16_bits_to_f32(px[0]);
        let vz = f16_bits_to_f32(px[1]);
        let fm = f16_bits_to_f32(px[2]);
        let wt = f16_bits_to_f32(px[3]);
        assert!(vx.is_finite() && vz.is_finite() && fm.is_finite() && wt.is_finite());
        max_abs_vx = max_abs_vx.max(vx.abs());
        max_abs_vz = max_abs_vz.max(vz.abs());
        max_tex_foam = max_tex_foam.max(fm);
        max_tex_wet = max_tex_wet.max(wt);
    }
    drop(mapped);
    readback_buf.unmap();
    assert!(
        max_abs_vx > 0.005 && max_abs_vz > 0.005 && max_tex_foam > 0.02 && max_tex_wet > 0.5,
        "flux_tex must pack non-zero (vel_x, vel_z, foam, wetness_mask): vx={max_abs_vx}, vz={max_abs_vz}, foam={max_tex_foam}, wet={max_tex_wet}"
    );

    // Render land + sea right inside the Underwater Meniscus Band (eye.y near water_level = 0.0).
    land.style(true);
    land.frame[48..52].copy_from_slice(&[0.0, -0.2, -1.0, 1.0]);
    land.frame[52..56].copy_from_slice(&[0.45, 0.75, 0.48, 1.0]); // sun
    land.frame[56..60].copy_from_slice(&[1.0, 0.96, 0.90, 0.001]); // key
    land.frame[60..64].copy_from_slice(&[0.42, 0.56, 0.78, 0.25]); // ambient
    land.frame[64..68].copy_from_slice(&[0.3, 0.2, 0.0, 0.0]); // wind
    land.frame[68..72].copy_from_slice(&[0.0; 4]); // storm
    land.frame[72..76].copy_from_slice(&[0.6, 0.75, 0.9, 0.0]); // haze
    land.water_motion(Vec3::new(0.4, 0.0, -1.8), 64, 60.0);
    let dummy_tex = d.create_texture(&TextureDescriptor {
        label: Some("meniscus_test_details_tex"),
        size: Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 2,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let dummy_view = dummy_tex.create_view(&TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2Array),
        array_layer_count: Some(2),
        ..Default::default()
    });
    let dummy_sampler = d.create_sampler(&SamplerDescriptor::default());
    let details_bg = d.create_bind_group(&BindGroupDescriptor {
        label: Some("meniscus_test_details_bg"),
        layout: &details,
        entries: &[
            BindGroupEntry {
                binding: 0,
                resource: BindingResource::TextureView(&dummy_view),
            },
            BindGroupEntry {
                binding: 1,
                resource: BindingResource::TextureView(&dummy_view),
            },
            BindGroupEntry {
                binding: 2,
                resource: BindingResource::Sampler(&dummy_sampler),
            },
        ],
    });
    let color_view = d
        .create_texture(&TextureDescriptor {
            label: Some("meniscus_test_color"),
            size: Extent3d {
                width: 32,
                height: 32,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8UnormSrgb,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&Default::default());
    let depth_view = d
        .create_texture(&TextureDescriptor {
            label: Some("meniscus_test_depth"),
            size: Extent3d {
                width: 32,
                height: 32,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Depth32Float,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&Default::default());
    let meniscus_guard = d.push_error_scope(ErrorFilter::Validation);
    for eye_y in [-0.05_f32, 0.05_f32] {
        let eye = Vec3::new(0.0, eye_y, 2.0);
        let clip = bevy_math::proj::perspective(60.0_f32.to_radians(), 1.0, 0.065, 2250.0)
            * Mat4::from_translation(-eye);
        land.frame[..16].copy_from_slice(&clip.to_cols_array());
        land.frame[16..32].copy_from_slice(&clip.inverse().to_cols_array());
        land.frame[32..36].copy_from_slice(&eye.extend(1.5 + eye_y).to_array());
        q.write_buffer(&land.uniform, 0, bytemuck::cast_slice(&land.frame));
        land.flush_and_step_fluid_flux(q, Vec3::new(0.0, -0.2, -1.0), 1.5 + eye_y);
        let mut render_enc = d.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("meniscus_band_render_pass"),
        });
        {
            let mut pass = render_enc.begin_render_pass(&RenderPassDescriptor {
                label: Some("meniscus_opaque"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Clear(Color::BLACK),
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(Operations {
                        load: LoadOp::Clear(1.0),
                        store: StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            land.draw_opaque(&mut pass, &details_bg);
        }
        land.capture_scene_color(&mut render_enc, &color_view, [32, 32]);
        land.capture_scene_depth(&mut render_enc, &depth_view, [32, 32]);
        {
            let mut pass = render_enc.begin_render_pass(&RenderPassDescriptor {
                label: Some("meniscus_sea"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Load,
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(Operations {
                        load: LoadOp::Load,
                        store: StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            land.draw_sea(&mut pass, &details_bg);
        }
        q.submit(Some(render_enc.finish()));
    }
    let _ = d.poll(PollType::wait_indefinitely());
    if let Some(err) = pollster::block_on(meniscus_guard.pop()) {
        panic!("Underwater meniscus band render failed Metal validation: {err}");
    }
}

#[cfg(test)]
#[test]
fn frustum_culling_dirty_uniform_and_pool_visibility_preserve_parity() {
    let gpu = foreplay_render::WgpuRenderDevice::new_or_fallback();
    let d = gpu
        .device()
        .expect("WgpuRenderDevice must expose a wgpu::Device on Apple Silicon");
    let q = gpu
        .queue()
        .expect("WgpuRenderDevice must expose a wgpu::Queue");
    let details = d.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some("hyper_land_cull_test_details"),
        entries: &[
            BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Texture {
                    sample_type: TextureSampleType::Float { filterable: true },
                    view_dimension: TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            BindGroupLayoutEntry {
                binding: 1,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Texture {
                    sample_type: TextureSampleType::Float { filterable: true },
                    view_dimension: TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            BindGroupLayoutEntry {
                binding: 2,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Sampler(SamplerBindingType::Filtering),
                count: None,
            },
        ],
    });
    let w = 253u32;
    let h = 253u32;
    let mut raw = Vec::with_capacity(64 + (w * h * 2) as usize);
    raw.extend_from_slice(b"FPUE5LND");
    for val in [0.0_f64, 0.0, 0.0, 100.0, 100.0, 12800.0] {
        raw.extend_from_slice(&val.to_le_bytes());
    }
    raw.extend_from_slice(&w.to_le_bytes());
    raw.extend_from_slice(&h.to_le_bytes());
    for y in 0..h {
        for x in 0..w {
            let sample = 32768u16 + ((x + y) % 10) as u16;
            raw.extend_from_slice(&sample.to_le_bytes());
        }
    }
    let hf = Heightfield::parse(&raw).expect("synthetic 2x2 tile Heightfield must parse");
    let pool_front = Mat4::from_scale_rotation_translation(
        Vec3::new(8.0, 1.0, 8.0),
        bevy_math::Quat::IDENTITY,
        Vec3::new(40.0, 2.0, -40.0),
    );
    let pool_behind = Mat4::from_scale_rotation_translation(
        Vec3::new(8.0, 1.0, 8.0),
        bevy_math::Quat::IDENTITY,
        Vec3::new(-40.0, 2.0, 200.0),
    );
    let mut land = Land::new(
        d,
        q,
        TextureFormat::Rgba8UnormSrgb,
        1,
        Some(&hf),
        Some((0.0, 1300.0)),
        [pool_front, pool_behind].into_iter(),
        &details,
    )
    .expect("Land::new with Heightfield and 2 pools must succeed");
    assert_eq!(land.tile_bounds.len(), 4);
    assert_eq!(land.visible_pool_mask, 0b11);
    land.style(true);
    let look_rh = |eye: Vec3, focus: Vec3, up_ref: Vec3| {
        let back = (eye - focus).normalize();
        let right = up_ref.cross(back).normalize();
        let up = back.cross(right);
        Mat4::from_cols(
            right.extend(0.),
            up.extend(0.),
            back.extend(0.),
            eye.extend(1.),
        )
        .inverse()
    };
    let eye = Vec3::new(40.0, 12.0, 20.0);
    let look_front = look_rh(eye, Vec3::new(40.0, 2.0, -40.0), Vec3::Y);
    let clip_front =
        bevy_math::proj::perspective(60.0_f32.to_radians(), 1.0, 0.065, 2250.0) * look_front;
    land.frame[..16].copy_from_slice(&clip_front.to_cols_array());
    land.frame[16..32].copy_from_slice(&clip_front.inverse().to_cols_array());
    land.frame[32..36].copy_from_slice(&eye.extend(1.0).to_array());
    land.upload_dirty_frame(q);
    land.cull_and_schedule(clip_front, eye);
    assert!(land.uniform_uploaded);
    assert!(land.ocean_visible);
    assert!(land.has_water());
    assert_eq!(
        land.visible_pool_mask, 0b01,
        "only the front pool should survive frustum culling"
    );
    assert!(
        !land.commands.is_empty(),
        "visible terrain tiles must be scheduled"
    );
    for pair in land.commands.windows(2) {
        assert!(pair[0].dist_sq <= pair[1].dist_sq);
    }

    // Re-running with identical camera/time should hit cached cull key cleanly and skip dirty upload.
    let saved_cmds = land.commands.len();
    land.upload_dirty_frame(q);
    land.cull_and_schedule(clip_front, eye);
    assert_eq!(land.commands.len(), saved_cmds);

    // Exercise combined IFFT + batched FluidFlux encoding + single submit + draw paths on Metal.
    let flux_guard = d.push_error_scope(ErrorFilter::Validation);
    {
        let mut encoder = d.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("combined_water_sim_test"),
        });
        if let Some(ifft) = &land.ifft_ocean {
            ifft.encode_step(&mut encoder, q, 1.0, 1.0 / 60.0);
        }
        land.inject_player_wake([40.0, -40.0], 1.2, [2.0, 0.5], 1.5);
        assert!(land.flush_and_step_fluid_flux_into(
            &mut encoder,
            q,
            Vec3::new(40.0, 2.0, -40.0),
            1.0,
        ));
        q.submit(Some(encoder.finish()));
    }
    let dummy_tex = d.create_texture(&TextureDescriptor {
        label: Some("cull_test_details_tex"),
        size: Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 2,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let dummy_view = dummy_tex.create_view(&TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2Array),
        array_layer_count: Some(2),
        ..Default::default()
    });
    let dummy_sampler = d.create_sampler(&SamplerDescriptor::default());
    let details_bg = d.create_bind_group(&BindGroupDescriptor {
        label: Some("cull_test_details_bg"),
        layout: &details,
        entries: &[
            BindGroupEntry {
                binding: 0,
                resource: BindingResource::TextureView(&dummy_view),
            },
            BindGroupEntry {
                binding: 1,
                resource: BindingResource::TextureView(&dummy_view),
            },
            BindGroupEntry {
                binding: 2,
                resource: BindingResource::Sampler(&dummy_sampler),
            },
        ],
    });
    let color_view = d
        .create_texture(&TextureDescriptor {
            label: Some("cull_test_color"),
            size: Extent3d {
                width: 16,
                height: 16,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8UnormSrgb,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&Default::default());
    let depth_view = d
        .create_texture(&TextureDescriptor {
            label: Some("cull_test_depth"),
            size: Extent3d {
                width: 16,
                height: 16,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Depth32Float,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&Default::default());
    {
        let mut encoder = d.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("cull_test_draw_combined"),
        });
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("cull_test_pass"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Clear(Color::BLACK),
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(Operations {
                        load: LoadOp::Clear(1.0),
                        store: StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            land.draw(&mut pass, &details_bg);
        }
        q.submit(Some(encoder.finish()));
    }
    let _ = d.poll(PollType::wait_indefinitely());
    if let Some(err) = pollster::block_on(flux_guard.pop()) {
        panic!("Combined water sim + culled draw failed Metal validation: {err}");
    }

    // Looking straight up at the sky above the terrain/water horizon culls tiles, ocean, and pools.
    let eye_high = Vec3::new(40.0, 80.0, 20.0);
    let look_sky = look_rh(eye_high, Vec3::new(40.0, 180.0, 20.0), Vec3::Z);
    let clip_sky =
        bevy_math::proj::perspective(45.0_f32.to_radians(), 1.0, 0.065, 2250.0) * look_sky;
    land.frame[..16].copy_from_slice(&clip_sky.to_cols_array());
    land.frame[16..32].copy_from_slice(&clip_sky.inverse().to_cols_array());
    land.frame[32..36].copy_from_slice(&eye_high.extend(1.032).to_array());
    land.upload_dirty_frame(q);
    land.cull_and_schedule(clip_sky, eye_high);
    assert!(land.commands.is_empty());
    assert!(!land.ocean_visible);
    assert_eq!(land.visible_pool_mask, 0);
    assert!(!land.has_water());
}
