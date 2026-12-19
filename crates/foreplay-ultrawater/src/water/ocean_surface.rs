//! Port of `src/water/OceanSurface.js`: the camera-centred polar grid
//! (384 / 192 angular steps with height hysteresis), the shaded ocean surface
//! pipelines (back / front / no culling, each with and without the jet wake)
//! and the sector-culled draw. The WGSL is the upstream text
//! (`shaders/ocean_surface.wgsl`, see [`crate::water::water_wgsl`]).
//!
//! Inputs owned by other systems are plain views: the shore map (texture,
//! travel, surf, coastal history, rock field), the sky cube, the foam texture
//! and the two shadow depth maps. Group 1 (opaque scene colour, resolved scene
//! depth, planar reflection) is passed to [`OceanSurface::draw`] every frame.

use crate::water::ocean_sim::OceanSim;
pub use crate::water::water_shared::GridParams;
use crate::water::water_wgsl::OCEAN_SURFACE_WGSL;
use std::f64::consts::PI;

/// `ANGULAR`: angular resolution of the fine grid.
pub const ANGULAR: u32 = 384;
/// `HIGH_CAMERA`: above this eye height (with hysteresis) the coarse grid is used.
pub const HIGH_CAMERA: f32 = 60.0;
const INNER: f64 = 1.0;
const OUTER: f64 = 3000.0;
const SKIRT: f64 = 60000.0;
const SECTORS: usize = 8;
/// Metres in the unscaled grid.
const NEAR_GUARD: f64 = 6.0;

/// One outer sector: a contiguous index range drawn only when in view.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sector {
    pub first_index: u32,
    pub count: u32,
    /// Leading part of the sector (near rings) drawn even when out of view near the water.
    pub guard_count: u32,
    pub mid_angle: f64,
    pub half_span: f64,
}

/// `buildPolarGrid` output.
#[derive(Clone, Debug)]
pub struct PolarGrid {
    /// xz pairs; vertex 0 is the centre.
    pub verts: Vec<f32>,
    pub indices: Vec<u32>,
    /// Fan + core rings, always drawn.
    pub core_count: u32,
    pub sectors: Vec<Sector>,
}

/// `buildPolarGrid(angular)`.
pub fn build_polar_grid(angular: u32) -> PolarGrid {
    let ang = angular as usize;
    let q = 1.0 + (2.0 * PI) / angular as f64;
    let mut radii = Vec::new();
    let mut r = INNER / 16.0;
    while r < INNER * 0.99 {
        radii.push(r);
        r *= 1.12;
    }
    let inner_ring_end = radii.len();
    // Exact uniform geometric progression matching upstream Ultra-Water.
    let mut r = INNER;
    while r < OUTER {
        radii.push(r);
        r *= q;
    }
    radii.push(SKIRT);
    let mut verts = vec![0.0f32; (1 + radii.len() * ang) * 2];
    let mut v = 2; // vertex 0 = (0, 0)
    for &r in &radii {
        for a in 0..ang {
            let t = (a as f64 / angular as f64) * PI * 2.0;
            verts[v] = (t.cos() * r) as f32;
            verts[v + 1] = (t.sin() * r) as f32;
            v += 2;
        }
    }

    // Keep adjacent rings close in the index stream so the GPU can reuse
    // displaced vertices. Visit radial bands near to far within each draw.
    let tile = 8usize;
    let mut indices: Vec<u32> = Vec::with_capacity(ang * (3 + 6 * (radii.len() - 1)));
    let write_tiles = |indices: &mut Vec<u32>, first_ring: usize, end_ring: usize, first_angle: usize, end_angle: usize| {
        let mut r = first_ring;
        while r < end_ring {
            let r_end = (r + tile).min(end_ring);
            let mut col = first_angle;
            while col < end_angle {
                let col_end = (col + tile).min(end_angle);
                for ring in r..r_end {
                    let i0 = (1 + ring * ang) as u32;
                    let i1 = i0 + angular;
                    for a in col..col_end {
                        let b = ((a + 1) % ang) as u32;
                        let a = a as u32;
                        indices.extend_from_slice(&[i0 + a, i0 + b, i1 + a, i0 + b, i1 + b, i1 + a]);
                    }
                }
                col += tile;
            }
            r += tile;
        }
    };

    // The fan and core always draw. Each outer sector remains one contiguous range.
    let core_rings = (radii.len() - 1).min(inner_ring_end + 24);
    for a in 0..ang {
        indices.extend_from_slice(&[0, (1 + (a + 1) % ang) as u32, (1 + a) as u32]);
    }
    write_tiles(&mut indices, 0, core_rings, 0, ang);
    let core_count = indices.len() as u32;

    // Horizontal wave motion can carry vertices from behind the eye
    // through the near plane. A whole number of radial tiles is a contiguous
    // prefix of every sector, so guard that region without drawing it twice.
    let mut guard_end = core_rings;
    while guard_end < radii.len() - 1 && radii[guard_end] < NEAR_GUARD {
        guard_end = (guard_end + tile).min(radii.len() - 1);
    }
    let sec_width = angular as f64 / SECTORS as f64;
    let mut sectors = Vec::with_capacity(SECTORS);
    for s in 0..SECTORS {
        let first_index = indices.len() as u32;
        let a0 = (s as f64 * sec_width).floor() as usize;
        let a1 = ((s + 1) as f64 * sec_width).floor() as usize;
        write_tiles(&mut indices, core_rings, radii.len() - 1, a0, a1);
        let mid_angle = ((s as f64 + 0.5) / SECTORS as f64) * PI * 2.0;
        let half_span = PI / SECTORS as f64;
        let guard_count = ((guard_end - core_rings) * (a1 - a0) * 6) as u32;
        sectors.push(Sector { first_index, count: indices.len() as u32 - first_index, guard_count, mid_angle, half_span });
    }
    debug_assert_eq!(indices.len(), ang * (3 + 6 * (radii.len() - 1)));
    PolarGrid { verts, indices, core_count, sectors }
}

/// The three shared samplers of main.js; one definition lives in [`crate::engine::samplers`].
pub use crate::engine::samplers::Samplers;

/// Textures OceanSurface reads that other systems own (constructor arguments
/// `shore`, `sky`, `foamView`, `shadows` upstream).
#[derive(Clone, Copy, Debug)]
pub struct SurfaceTextures<'a> {
    /// `shore.texture`: rgba16float 2D, (bed height, distance to coast, gradient xz).
    pub shore_texture: &'a wgpu::TextureView,
    /// `shore.travel`: rgba16float 2D, (travel time, travel direction xz, -).
    pub shore_travel: &'a wgpu::TextureView,
    /// `shore.surf`: r16float 2D, surf depth.
    pub shore_surf: &'a wgpu::TextureView,
    /// `shore.history` (CoastalMemory): rgba16float 2D array, 2 layers.
    pub shore_history: &'a wgpu::TextureView,
    /// `shore.rockField`: rgba16float 2D array (rock SDF layers 0..1, wave paths 2..3).
    pub shore_rock_field: &'a wgpu::TextureView,
    /// `sky.cube`: filterable float cube with mips (maxLod packed in the shared block).
    pub sky_cube: &'a wgpu::TextureView,
    /// `tex.foam`: repeating foam / wind detail texture.
    pub foam: &'a wgpu::TextureView,
    /// `shadows.sunDepthView`, `shadows.floatDepthView`: depth32float 2D.
    pub sun_shadow_depth: &'a wgpu::TextureView,
    pub float_shadow_depth: &'a wgpu::TextureView,
}

struct GpuGrid {
    vb: wgpu::Buffer,
    ib: wgpu::Buffer,
    count: u32,
    core_count: u32,
    sectors: Vec<Sector>,
}

/// The three raster states: above water (back culled), underside (front culled), crossing.
#[derive(Debug)]
pub struct SurfacePipelines {
    pub pipeline: wgpu::RenderPipeline,
    pub underside: wgpu::RenderPipeline,
    pub crossing: wgpu::RenderPipeline,
}

struct RaySurface {
    regular: SurfacePipelines,
    no_wake: SurfacePipelines,
    group: wgpu::BindGroup,
}

fn surface_source(live: bool) -> &'static str {
    if live { include_str!("../../shaders/live/ocean_surface.wgsl") } else { OCEAN_SURFACE_WGSL }
}

fn ray_surface_source(live: bool) -> Result<String, String> {
    let (shadow, traced_shadow, reflect, traced_reflect) = if live {
        (
            "let coastShadow = sampleSunShadowOnly(i.worldPos);",
            "let coastShadow = triton_rt_sun(i.worldPos,sunDir,sampleSunShadowOnly(i.worldPos),dist,sh.y,depthBelow);",
            "refl = mix(body,incoming,skyView);",
            "incoming = triton_rt_reflect(i.worldPos,R,cone,dist,sh.y,depthBelow,incoming,planar.a,ambient,sunDir,sunColor);
    refl = mix(body,incoming,skyView);",
        )
    } else {
        (
            "let shadow = sampleCombinedShadow(i.worldPos);",
            "let shadow = triton_rt_sun(i.worldPos,sunDir,sampleCombinedShadow(i.worldPos),dist,sh.y,depthBelow);",
            "refl = mix(body, refl, skyView);",
            "refl = triton_rt_reflect(i.worldPos,R,alpha,dist,sh.y,depthBelow,refl,planar.a,ambient,sunDir,sunColor);
  refl = mix(body, refl, skyView);",
        )
    };
    let source = surface_source(live);
    if source.matches(shadow).count() != 1 || source.matches(reflect).count() != 1 {
        return Err("missing or ambiguous native ocean ray-query hooks".into());
    }
    let patched = source.replacen(shadow, traced_shadow, 1).replacen(reflect, traced_reflect, 1);
    Ok(format!("enable wgpu_ray_query;
{patched}
{}", include_str!("../../shaders/triton_rt.wgsl")))
}

/// `OceanSurface`.
pub struct OceanSurface {
    device: wgpu::Device,
    /// Height hysteresis state: 1 = coarse (192) grid.
    pub coarse: usize,
    /// uw4-beyond: angular steps of the fine grid (`ANGULAR` upstream).
    pub angular: u32,
    /// Set by `getGridParams`: |eye y| < 1.8.
    pub near_water: bool,
    /// `noWake`: main.js sets `!wake.active` every frame.
    pub no_wake: bool,
    /// `params.camSide`: -1 above, 1 below, 0 crossing. Keep in sync with
    /// [`crate::water::water_shared::SurfaceParams::cam_side`].
    pub cam_side: f32,
    /// `params.debug` (0 = off). Debug views need the pipelines with debug compiled in.
    pub debug: f32,
    grids: [GpuGrid; 2],
    bgl0: wgpu::BindGroupLayout,
    bgl1: wgpu::BindGroupLayout,
    ray_surface: Option<RaySurface>,
    pub pipelines: SurfacePipelines,
    pub no_wake_pipelines: SurfacePipelines,
    bg0: [wgpu::BindGroup; 2],
    bg1: Option<(wgpu::BindGroup, [wgpu::TextureView; 4])>,
    /// uw4-live: live build (bindings 16/17 `foamPhoto`/`foamBubbles`, group 1
    /// binding 3 `reflectedDepth`, live WGSL).
    pub live: bool,
    /// uw5-surf: the live plunging-breaker curl sheets (`cs_curl`/`vs_curl`/`fs_curl`).
    pub curl: Option<Curl>,
    /// uw4-live: `reflection.depthView` for the next draw (resolved depth if `None`).
    pub refl_depth: Option<wgpu::TextureView>,
}

fn entry(binding: u32, visibility: wgpu::ShaderStages, ty: wgpu::BindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding, visibility, ty, count: None }
}
fn tex(dim: wgpu::TextureViewDimension) -> wgpu::BindingType {
    wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: dim, multisampled: false }
}
fn depth_tex() -> wgpu::BindingType {
    wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }
}

fn make_surface_pipelines(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    live: bool,
) -> (SurfacePipelines, SurfacePipelines) {
        let make_surface = |cull: Option<wgpu::Face>, no_wake_or_debug: f64| {
            let face_mode = match cull {
                Some(wgpu::Face::Back) => -1.0,
                Some(wgpu::Face::Front) => 1.0,
                None => 0.0,
            };
            let vs_constants = [("SKIP_WAKE", no_wake_or_debug)];
            let fs_constants = [("FACE_MODE", face_mode), ("SKIP_WAKE", no_wake_or_debug), ("SKIP_DEBUG", if live { 1.0 } else { no_wake_or_debug })]; // uw4-live: makeSurface(cull, noWake, skipDebug = 1)
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("uw-ocean-surface"),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module,
                    entry_point: Some("vs_ocean"),
                    compilation_options: wgpu::PipelineCompilationOptions { constants: &vs_constants, ..Default::default() },
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: 8,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &[wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 0, shader_location: 0 }],
                    })],
                },
                fragment: Some(wgpu::FragmentState {
                    module,
                    entry_point: Some("fs_ocean"),
                    compilation_options: wgpu::PipelineCompilationOptions { constants: &fs_constants, ..Default::default() },
                    targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba16Float, blend: None, write_mask: wgpu::ColorWrites::ALL })],
                }),
                primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: cull, ..Default::default() },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState { count: 1, ..Default::default() },
                multiview_mask: None,
                cache: None,
            })
        };
        // Remove hidden folds before executing the fragment shader. During
        // crossings both sides are visible and Snell's window needs the back.
        let pipelines = SurfacePipelines { pipeline: make_surface(Some(wgpu::Face::Back), 0.0), underside: make_surface(Some(wgpu::Face::Front), 0.0), crossing: make_surface(None, 0.0) };
        // Build all variants at startup, never on a dive or a wake cut.
        let no_wake_pipelines = SurfacePipelines { pipeline: make_surface(Some(wgpu::Face::Back), 1.0), underside: make_surface(Some(wgpu::Face::Front), 1.0), crossing: make_surface(None, 1.0) };

    (pipelines, no_wake_pipelines)
}

impl OceanSurface {
    /// `new OceanSurface(device, sharedBuf, ocean, shore, sky, foamView, shadows, samplers)`.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, shared: &wgpu::Buffer, ocean: &OceanSim, textures: SurfaceTextures<'_>, samplers: &Samplers) -> Self {
        Self::with_photo_angular(device, queue, shared, ocean, textures, samplers, None, ANGULAR)
    }

    /// uw4-live: `new OceanSurface(...)` of the live build when `photo` holds
    /// `(shore.foamPhoto, shore.foamBubbles)`; `None` is the src surface.
    pub fn with_photo(device: &wgpu::Device, queue: &wgpu::Queue, shared: &wgpu::Buffer, ocean: &OceanSim, textures: SurfaceTextures<'_>, samplers: &Samplers, photo: Option<(&wgpu::TextureView, &wgpu::TextureView)>) -> Self {
        Self::with_photo_angular(device, queue, shared, ocean, textures, samplers, photo, ANGULAR)
    }

    // uw4-beyond: the Ultra tier builds the same polar grid with more angular
    // (and so radial) steps; `ANGULAR` is upstream's.
    pub fn with_angular(device: &wgpu::Device, queue: &wgpu::Queue, shared: &wgpu::Buffer, ocean: &OceanSim, textures: SurfaceTextures<'_>, samplers: &Samplers, angular: u32) -> Self {
        Self::with_photo_angular(device, queue, shared, ocean, textures, samplers, None, angular)
    }

    /// uw4-live + uw4-beyond: live photo foam and Ultra grid density together.
    #[allow(clippy::too_many_arguments)]
    pub fn with_photo_angular(device: &wgpu::Device, queue: &wgpu::Queue, shared: &wgpu::Buffer, ocean: &OceanSim, textures: SurfaceTextures<'_>, samplers: &Samplers, photo: Option<(&wgpu::TextureView, &wgpu::TextureView)>, angular: u32) -> Self {
        let live = photo.is_some();
        use wgpu::util::DeviceExt;
        let upload = |g: PolarGrid, label: &str| {
            let _ = queue;
            let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents: bytemuck::cast_slice(&g.verts), usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST });
            let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents: bytemuck::cast_slice(&g.indices), usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST });
            GpuGrid { vb, ib, count: g.indices.len() as u32, core_count: g.core_count, sectors: g.sectors }
        };
        let grids = [upload(build_polar_grid(angular), "uw-ocean-grid-384"), upload(build_polar_grid(angular / 2), "uw-ocean-grid-192")];

        use wgpu::ShaderStages as S;
        use wgpu::TextureViewDimension as D;
        // uw5-surf: the live layout adds COMPUTE (cs_curl reads group 0).
        let c = if live { S::COMPUTE } else { S::NONE };
        let vf = S::VERTEX | S::FRAGMENT | c;
        let filtering = wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering);
        let bgl0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("uw-ocean-surface-g0"),
            entries: &[
                entry(0, vf, wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }),
                entry(1, vf, filtering),
                entry(2, vf, filtering),
                entry(3, S::FRAGMENT, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison)),
                entry(4, vf, tex(D::D2Array)),
                entry(5, vf, tex(D::D2Array)),
                entry(6, vf, tex(D::D2)),
                entry(7, vf, tex(D::D2)),
                entry(8, vf, tex(D::D2)),
                entry(9, S::FRAGMENT, tex(D::Cube)),
                entry(10, S::FRAGMENT, tex(D::D2)),
                entry(11, S::FRAGMENT, depth_tex()),
                entry(12, S::FRAGMENT, depth_tex()),
                entry(13, S::FRAGMENT, wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }),
                entry(14, S::FRAGMENT, tex(D::D2Array)),
                entry(15, S::VERTEX | c, tex(D::D2Array)),
            ][..]
                .iter()
                .cloned()
                .chain(if live { vec![entry(16, S::FRAGMENT, tex(D::D2)), entry(17, S::FRAGMENT, tex(D::D2))] } else { Vec::new() })
                .collect::<Vec<_>>(),
        });
        let bgl1 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("uw-ocean-surface-g1"),
            entries: &[entry(0, S::FRAGMENT, tex(D::D2)), entry(1, S::FRAGMENT, depth_tex()), entry(2, S::FRAGMENT, tex(D::D2)), entry(3, S::FRAGMENT, depth_tex())][..if live { 4 } else { 3 }],
        });

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("uw-ocean-surface"), source: wgpu::ShaderSource::Wgsl(surface_source(live).into()) });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("uw-ocean-surface"), bind_group_layouts: &[Some(&bgl0), Some(&bgl1)], immediate_size: 0 });
        let (pipelines, no_wake_pipelines) = make_surface_pipelines(device, &layout, &module, live);

        let t = textures;
        let bg0 = [0usize, 1].map(|p| {
            let res: [(u32, wgpu::BindingResource<'_>); 16] = [
                (0, shared.as_entire_binding()),
                (1, wgpu::BindingResource::Sampler(&samplers.lin_rep)),
                (2, wgpu::BindingResource::Sampler(&samplers.lin_clamp)),
                (3, wgpu::BindingResource::Sampler(&samplers.cmp)),
                (4, wgpu::BindingResource::TextureView(ocean.disp_view(p))),
                (5, wgpu::BindingResource::TextureView(ocean.slope_view())),
                (6, wgpu::BindingResource::TextureView(t.shore_texture)),
                (7, wgpu::BindingResource::TextureView(t.shore_travel)),
                (8, wgpu::BindingResource::TextureView(t.shore_surf)),
                (9, wgpu::BindingResource::TextureView(t.sky_cube)),
                (10, wgpu::BindingResource::TextureView(t.foam)),
                (11, wgpu::BindingResource::TextureView(t.sun_shadow_depth)),
                (12, wgpu::BindingResource::TextureView(t.float_shadow_depth)),
                (13, ocean.slope_var.as_entire_binding()),
                (14, wgpu::BindingResource::TextureView(t.shore_history)),
                (15, wgpu::BindingResource::TextureView(t.shore_rock_field)),
            ];
            let mut entries: Vec<_> = res.into_iter().map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource }).collect();
            if let Some((foam_photo, bubbles)) = photo {
                entries.push(wgpu::BindGroupEntry { binding: 16, resource: wgpu::BindingResource::TextureView(foam_photo) });
                entries.push(wgpu::BindGroupEntry { binding: 17, resource: wgpu::BindingResource::TextureView(bubbles) });
            }
            device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("uw-ocean-surface-g0"), layout: &bgl0, entries: &entries })
        });

        let curl = live.then(|| Curl::new(device, &bgl0, &bgl1, &module, None));
        Self { device: device.clone(), angular, coarse: 0, near_water: false, no_wake: false, cam_side: -1.0, debug: 0.0, grids, bgl0, bgl1, ray_surface: None, pipelines, no_wake_pipelines, bg0, bg1: None, live, refl_depth: None, curl }
    }

    pub(crate) fn enable_ray_tracing(&mut self, scene: &crate::app::neptune_ocean::RayScene) -> Result<(), String> {
        use wgpu::util::DeviceExt;

        let source = ray_surface_source(self.live)?;
        let device = &self.device;
        let ray_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Triton ocean ray scene layout"),
            entries: &[
                entry(0, wgpu::ShaderStages::FRAGMENT, wgpu::BindingType::AccelerationStructure { vertex_return: false }),
                entry(1, wgpu::ShaderStages::FRAGMENT, wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                }),
            ],
        });
        let colors = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Triton ocean ray albedos"),
            contents: bytemuck::cast_slice(&scene.palette),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Triton ocean ray scene"),
            layout: &ray_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::AccelerationStructure(&scene.tlas) },
                wgpu::BindGroupEntry { binding: 1, resource: colors.as_entire_binding() },
            ],
        });
        // Group 2 belongs to Live's curl sheet. Keep its existing shader/pipelines unchanged.
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Triton ocean ray surface"),
            bind_group_layouts: &[Some(&self.bgl0), Some(&self.bgl1), None, Some(&ray_layout)],
            immediate_size: 0,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Triton ocean ray surface"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let (regular, no_wake) = make_surface_pipelines(device, &layout, &module, self.live);
        self.ray_surface = Some(RaySurface { regular, no_wake, group });
        Ok(())
    }

    /// `getGridParams(camY)`: grid scale and angular cell size; also updates the
    /// coarse-grid hysteresis and `nearWater`. Call once per frame.
    pub fn get_grid_params(&mut self, cam_y: f32) -> GridParams {
        let abs_y = cam_y.abs();
        self.near_water = abs_y < 1.8;
        let k = if self.coarse == 1 { 0.85 } else { 1.15 };
        self.coarse = if abs_y as f64 > HIGH_CAMERA as f64 * k { 1 } else { 0 };
        GridParams { grid_scale: (abs_y / 2.0).max(1.0), cell_step: ((2.0 * PI) / (self.angular >> self.coarse) as f64) as f32 }
    }

    /// `draw(renderPass, opaqueColorView, resolvedDepthView, reflView, camFwd, fovY, aspect)`.
    /// `ocean_parity` is `ocean.parity` (see [`OceanSim::parity`]). With `cam_fwd = None`
    /// (or a steep pitch) every sector is drawn. Returns the number of indices drawn.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(
        &mut self,
        pass: &mut wgpu::RenderPass<'_>,
        ocean_parity: usize,
        opaque_color: &wgpu::TextureView,
        resolved_depth: &wgpu::TextureView,
        refl: &wgpu::TextureView,
        cam_fwd: Option<[f64; 3]>,
        fov_y: f64,
        aspect: f64,
    ) -> u32 {
        let refl_depth = self.refl_depth.clone().unwrap_or_else(|| resolved_depth.clone());
        let key = [opaque_color.clone(), resolved_depth.clone(), refl.clone(), refl_depth];
        if self.bg1.as_ref().is_none_or(|(_, k)| *k != key) {
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("uw-ocean-surface-g1"),
                layout: &self.bgl1,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(opaque_color) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(resolved_depth) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(refl) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&key[3]) },
                ][..if self.live { 4 } else { 3 }],
            });
            self.bg1 = Some((bg, key));
        }
        let grid = &self.grids[self.coarse];
        let side = self.cam_side;
        let skip_wake = self.no_wake && self.debug == 0.0;
        let p = match (&self.ray_surface, skip_wake) {
            (Some(ray), true) => &ray.no_wake,
            (Some(ray), false) => &ray.regular,
            (None, true) => &self.no_wake_pipelines,
            (None, false) => &self.pipelines,
        };
        pass.set_pipeline(if side < -0.5 { &p.pipeline } else if side > 0.5 { &p.underside } else { &p.crossing });
        pass.set_bind_group(0, &self.bg0[ocean_parity], &[]);
        pass.set_bind_group(1, &self.bg1.as_ref().expect("bg1").0, &[]);
        if let Some(ray) = &self.ray_surface {
            pass.set_bind_group(3, &ray.group, &[]);
        }
        pass.set_vertex_buffer(0, grid.vb.slice(..));
        pass.set_index_buffer(grid.ib.slice(..), wgpu::IndexFormat::Uint32);

        // A steep pitch needs every sector. Otherwise only sectors in view
        // extend to the horizon, even when the lens crosses a wave.
        let fwd = match cam_fwd {
            Some(f) if f[1].abs() <= 0.72 => f,
            _ => {
                pass.draw_indexed(0..grid.count, 0, 0..1);
                if let Some(c) = &self.curl {
                    c.draw(pass); // uw5-surf
                }
                return grid.count;
            }
        };
        let mut drawn = grid.core_count;
        pass.draw_indexed(0..grid.core_count, 0, 0..1);
        let yaw = fwd[2].atan2(fwd[0]);
        let half_h = ((fov_y * 0.5).tan() * aspect.max(1.0)).atan() + 0.45;
        for s in &grid.sectors {
            let mut d = s.mid_angle - yaw;
            while d > PI { d -= PI * 2.0; }
            while d < -PI { d += PI * 2.0; }
            let visible = d.abs() <= half_h + s.half_span;
            let count = if visible { s.count } else if self.near_water || side == 0.0 { s.guard_count } else { 0 };
            if count > 0 {
                pass.draw_indexed(s.first_index..s.first_index + count, 0, 0..1);
                drawn += count;
            }
        }
        if let Some(c) = &self.curl {
            c.draw(pass); // uw5-surf: drawCurl(renderPass)
        }
        drawn
    }

    /// uw5-surf: live `updateCurl(cp, eye, fwd, time)` in the ocean compute
    /// pass (main.js: after `ocean.encode`, only outside the gorge). Needs this
    /// frame's `WaterShared` (camera, view/proj, time) and `ocean_parity`.
    /// `shore_wave` is `params.shoreWave`.
    pub fn update_curl(&mut self, cp: &mut wgpu::ComputePass<'_>, ocean_parity: usize, eye: [f64; 3], fwd: [f64; 3], time: f64, shore_wave: [f32; 4]) {
        let debug = self.debug;
        let Some(c) = &mut self.curl else { return };
        c.active = !c.disabled && shore_wave[0] > 0.2 && debug == 0.0 && eye[0].abs() < 101.0 && eye[2] > 82.0 && eye[2] < 285.0 && eye[1].abs() < 46.0;
        if c.active {
            let (first, end) = select_curl_range(c.tiles.as_ref(), eye, Some(fwd), time, shore_wave, 8);
            c.sheet.first = first;
            c.sheet.end = end;
            c.active = c.sheet.end > c.sheet.first;
        }
        c.sheet.enabled = c.active;
        if !c.active {
            return;
        }
        cp.set_pipeline(&c.solve);
        cp.set_bind_group(0, &self.bg0[ocean_parity], &[]);
        cp.set_bind_group(1, &c.write_group, &[]);
        cp.dispatch_workgroups(6, c.sheet.end as u32, 1);
    }

    /// uw5-surf: hands the CPU shore arrays to `curlTiles` (constructor's `shore`).
    pub fn set_curl_shore(&mut self, shore: ShoreCpu<'_>) {
        if let Some(c) = &mut self.curl {
            c.tiles = curl_tiles(shore);
        }
    }

    /// uw5-surf: `shore.breakerSheet` for Spray's `vs_spray_sheet` (live only).
    pub fn breaker_sheet(&self) -> Option<BreakerSheet> {
        self.curl.as_ref().map(|c| c.sheet.clone())
    }
}

// ---- uw5-surf: plunging-breaker curl sheets (live OceanSurface.js) ----

/// `CurlStation` stride (3 vec4f) and the 8 x 384 station buffer (147456 B).
const CURL_STATION_BYTES: u64 = 48;
const CURL_COLUMNS: usize = 384;
const CURL_CYCLES: usize = 8;

/// `shore.breakerSheet = { read, group, enabled, first, end }`: the stations
/// solved this frame, read by Spray's `vs_spray_sheet` at group 2.
#[derive(Clone)]
pub struct BreakerSheet {
    pub read_layout: wgpu::BindGroupLayout,
    pub group: wgpu::BindGroup,
    pub enabled: bool,
    pub first: usize,
    pub end: usize,
}

/// `curlTiles(shore)` output: `(x, z, travel lo, travel hi)` per 2x2-texel tile
/// of the south cove surf band, and the tile radius.
#[derive(Clone, Debug, PartialEq)]
pub struct CurlTiles {
    pub bounds: Vec<f32>,
    pub radius: f64,
}

/// The CPU shore arrays `curlTiles` reads (`shore.{size, extent, data, travelData}`).
#[derive(Clone, Copy)]
pub struct ShoreCpu<'a> {
    pub size: usize,
    pub extent: f64,
    pub data: &'a [f32],
    pub travel_data: &'a [f32],
}

/// `curlTiles({size, extent, data, travelData})`.
pub fn curl_tiles(shore: ShoreCpu<'_>) -> Option<CurlTiles> {
    let ShoreCpu { size, extent, data, travel_data } = shore;
    if data.is_empty() || travel_data.is_empty() || size == 0 || extent == 0.0 {
        return None;
    }
    let texel = extent / size as f64;
    let step = 2;
    let mut tiles: Vec<f32> = vec![];
    let origin = texel * 0.5 - extent * 0.5;
    for j in (0..size - 1).step_by(step) {
        for i in (0..size - 1).step_by(step) {
            let x = origin + (i + 1) as f64 * texel;
            let z = origin + (j + 1) as f64 * texel;
            if x.abs() > 52.1 + texel || z < 127.9 - texel || z > 239.1 + texel {
                continue;
            }
            let (mut lo, mut hi, mut d_min, mut d_max) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
            for v in j..=(j + step).min(size - 1) {
                for u in i..=(i + step).min(size - 1) {
                    let k = 4 * (u + v * size);
                    let (time, depth) = (travel_data[k] as f64, -(data[k] as f64));
                    lo = lo.min(time);
                    hi = hi.max(time);
                    d_min = d_min.min(depth);
                    d_max = d_max.max(depth);
                }
            }
            if d_max >= 0.43 && d_min <= 5.88 {
                tiles.extend([x as f32, z as f32, lo as f32, hi as f32]);
            }
        }
    }
    Some(CurlTiles { bounds: tiles, radius: texel * std::f64::consts::SQRT_2 + 0.1 })
}

/// `selectCurlRange(sheet, tiles, eye, fwd, time, waves, cycles)` -> `(first, end)`:
/// the wave cycles whose crests can fold within 44 m in front of the eye.
pub fn select_curl_range(tiles: Option<&CurlTiles>, eye: [f64; 3], fwd: Option<[f64; 3]>, time: f64, waves: [f32; 4], cycles: usize) -> (usize, usize) {
    let (Some(tiles), Some(fwd)) = (tiles, fwd) else { return (0, cycles) };
    if !time.is_finite() {
        return (0, cycles);
    }
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    let (b, r) = (&tiles.bounds, tiles.radius);
    let reach = (44.0 + r) * (44.0 + r);
    for t in b.chunks_exact(4) {
        let (x, z) = (t[0] as f64 - eye[0], t[1] as f64 - eye[2]);
        if x * x + z * z > reach || x * fwd[0] + z * fwd[2] < -7.0 - r {
            continue;
        }
        lo = lo.min(t[2] as f64);
        hi = hi.max(t[3] as f64);
    }
    if hi < lo {
        return (0, 0);
    }
    let tau = 2.0 * PI;
    let omega = (9.81 * tau / waves[1] as f64).sqrt() * waves[2] as f64;
    let t = ((time % 3600.0) as f32) as f64;
    let frame = (omega * (t + 10.0) + 5.0) / tau;
    // shoreNoisePhase lives in [-1.31,11.99]. The six-metre cap in
    // bakeWavePaths delays it by at most 6/sqrt(9.81*.65) seconds.
    let q_min = omega * (lo - 2.5) - 1.71;
    let q_max = omega * (hi + 0.1) + 12.39;
    let first = 0f64.max(((q_min + omega * t) / tau).ceil() - (frame + 0.01).floor() + 3.0);
    let end = (cycles as f64).min(((q_max + omega * t) / tau).floor() - (frame - 0.01).floor() + 4.0);
    // JS keeps these as numbers; `end > first` gates the draw, so clamp negatives to 0.
    (first.max(0.0) as usize, end.max(0.0) as usize)
}

/// `foldIndices(cols, steps)`: both faces of every column strip of the
/// plunging tongue, a continuous band from the submerged root outwards.
pub fn fold_indices(cols: usize, steps: usize) -> Vec<u16> {
    let rows = 2 * (steps + 1);
    let mut index = Vec::with_capacity((cols - 1) * steps * 2 * 6);
    for i in 0..steps {
        for face in 0..2 {
            for c in 0..cols - 1 {
                let a = rows * c + face * (steps + 1) + i;
                let b = a + rows;
                let f = face == 1;
                index.extend([a, if f { a + 1 } else { b }, if f { b } else { a + 1 }, a + 1, if f { b + 1 } else { b }, if f { b } else { b + 1 }].map(|v| v as u16));
            }
        }
    }
    index
}

/// The curl system of the live `OceanSurface` constructor.
pub struct Curl {
    /// The `CurlStation` buffer (STORAGE, plus COPY_SRC for tests).
    pub buffer: wgpu::Buffer,
    write_group: wgpu::BindGroup,
    solve: wgpu::ComputePipeline,
    scene: wgpu::RenderPipeline,
    index: wgpu::Buffer,
    count: u32,
    pub tiles: Option<CurlTiles>,
    pub sheet: BreakerSheet,
    /// `curlActive`.
    pub active: bool,
    /// Not upstream: switches the sheets (and their spray) off for A/B runs.
    pub disabled: bool,
}

impl Curl {
    fn new(device: &wgpu::Device, bgl0: &wgpu::BindGroupLayout, bgl1: &wgpu::BindGroupLayout, module: &wgpu::ShaderModule, shore: Option<ShoreCpu<'_>>) -> Self {
        use wgpu::util::DeviceExt;
        let storage = |read_only: bool| wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None };
        let write = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("uw-curl-write"), entries: &[entry(12, wgpu::ShaderStages::COMPUTE, storage(false))] });
        let read = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("uw-curl-read"), entries: &[entry(0, wgpu::ShaderStages::VERTEX, storage(true))] });
        let buffer = device.create_buffer(&wgpu::BufferDescriptor { label: Some("Plunging breaker stations"), size: CURL_STATION_BYTES * (CURL_COLUMNS * CURL_CYCLES) as u64, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
        let write_group = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("uw-curl-write"), layout: &write, entries: &[wgpu::BindGroupEntry { binding: 12, resource: buffer.as_entire_binding() }] });
        let read_group = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("uw-curl-read"), layout: &read, entries: &[wgpu::BindGroupEntry { binding: 0, resource: buffer.as_entire_binding() }] });
        let solve = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("uw-curl-solve"),
            layout: Some(&device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("uw-curl-solve"), bind_group_layouts: &[Some(bgl0), Some(&write)], immediate_size: 0 })),
            module,
            entry_point: Some("cs_curl"),
            compilation_options: Default::default(),
            cache: None,
        });
        let blend = wgpu::BlendState {
            color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::SrcAlpha, dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha, operation: wgpu::BlendOperation::Add },
            alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Zero, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
        };
        let scene = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("uw-curl-scene"),
            layout: Some(&device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("uw-curl-scene"), bind_group_layouts: &[Some(bgl0), Some(bgl1), Some(&read)], immediate_size: 0 })),
            vertex: wgpu::VertexState { module, entry_point: Some("vs_curl"), compilation_options: Default::default(), buffers: &[] },
            fragment: Some(wgpu::FragmentState {
                module,
                entry_point: Some("fs_curl"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba16Float, blend: Some(blend), write_mask: wgpu::ColorWrites::ALL })],
            }),
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: Some(wgpu::Face::Back), ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState { count: 1, ..Default::default() },
            multiview_mask: None,
            cache: None,
        });
        let indices = fold_indices(CURL_COLUMNS, 10);
        let index = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("Plunging breaker fold"), contents: bytemuck::cast_slice(&indices), usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST });
        Self {
            buffer,
            write_group,
            solve,
            scene,
            index,
            count: indices.len() as u32,
            tiles: shore.and_then(curl_tiles),
            sheet: BreakerSheet { read_layout: read, group: read_group, enabled: false, first: 0, end: 0 },
            active: false,
            disabled: false,
        }
    }

    /// `drawCurl(pass)` (group 0/1 already bound by the surface draw).
    fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        if !self.active {
            return;
        }
        pass.set_pipeline(&self.scene);
        pass.set_bind_group(2, &self.sheet.group, &[]);
        pass.set_index_buffer(self.index.slice(..), wgpu::IndexFormat::Uint16);
        pass.draw_indexed(0..self.count, 0, self.sheet.first as u32..self.sheet.end as u32);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fnv(bytes: &[u8]) -> u32 {
        bytes.iter().fold(0x811c_9dc5u32, |h, &b| (h ^ b as u32).wrapping_mul(0x0100_0193))
    }

    // Reference values printed by node from upstream `buildPolarGrid`.
    #[test]
    fn polar_grid_matches_upstream_384() {
        let g = build_polar_grid(384);
        assert_eq!((g.verts.len(), g.indices.len(), g.core_count), (399_362, 1_196_928, 114_048));
        for (k, s) in g.sectors.iter().enumerate() {
            assert_eq!((s.first_index, s.count, s.guard_count), (114_048 + 135_360 * k as u32, 135_360, 25_344));
        }
        assert_eq!(fnv(bytemuck::cast_slice(&g.indices)), 0x6e70_5b18);
        for (i, v) in [(2, 0.0625), (3, 0.0), (772, 0.069_990_63), (23049, 0.053_215_55), (399_360, 59_991.97), (399_361, -981.703_9), (76916, 2.012_210_1)] {
            assert!((g.verts[i] - v).abs() <= v.abs() * 1e-6, "vert {i}: {} vs {v}", g.verts[i]);
        }
        // Bit-exact positions too (f64 maths, f32 storage, like the Float32Array).
        assert_eq!(fnv(bytemuck::cast_slice(&g.verts)), 0x9ea5_f1a9);
    }

    #[test]
    fn polar_grid_matches_upstream_192() {
        let g = build_polar_grid(192);
        assert_eq!((g.verts.len(), g.indices.len(), g.core_count), (105_602, 316_224, 57_024));
        assert_eq!((g.sectors[7].first_index, g.sectors[7].count, g.sectors[7].guard_count), (283_824, 32_400, 4_608));
        assert_eq!(fnv(bytemuck::cast_slice(&g.indices)), 0x6f26_9630);
        assert_eq!(fnv(bytemuck::cast_slice(&g.verts)), 0x5618_1847);
    }
}
