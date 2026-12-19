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
    bgl1: wgpu::BindGroupLayout,
    pub pipelines: SurfacePipelines,
    pub no_wake_pipelines: SurfacePipelines,
    bg0: [wgpu::BindGroup; 2],
    bg1: Option<(wgpu::BindGroup, [wgpu::TextureView; 4])>,
    /// uw4-live: live build (bindings 16/17 `foamPhoto`/`foamBubbles`, group 1
    /// binding 3 `reflectedDepth`, live WGSL). Plunging-breaker curl sheets
    /// (`cs_curl`/`vs_curl`) are not ported.
    pub live: bool,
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
        let vf = S::VERTEX | S::FRAGMENT;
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
                entry(15, S::VERTEX, tex(D::D2Array)),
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

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("uw-ocean-surface"), source: wgpu::ShaderSource::Wgsl(if live { include_str!("../../shaders/live/ocean_surface.wgsl") } else { OCEAN_SURFACE_WGSL }.into()) });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("uw-ocean-surface"), bind_group_layouts: &[Some(&bgl0), Some(&bgl1)], immediate_size: 0 });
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
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_ocean"),
                    compilation_options: wgpu::PipelineCompilationOptions { constants: &vs_constants, ..Default::default() },
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: 8,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &[wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 0, shader_location: 0 }],
                    })],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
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

        Self { device: device.clone(), angular, coarse: 0, near_water: false, no_wake: false, cam_side: -1.0, debug: 0.0, grids, bgl1, pipelines, no_wake_pipelines, bg0, bg1: None, live, refl_depth: None }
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
        let p = if self.no_wake && self.debug == 0.0 { &self.no_wake_pipelines } else { &self.pipelines };
        pass.set_pipeline(if side < -0.5 { &p.pipeline } else if side > 0.5 { &p.underside } else { &p.crossing });
        pass.set_bind_group(0, &self.bg0[ocean_parity], &[]);
        pass.set_bind_group(1, &self.bg1.as_ref().expect("bg1").0, &[]);
        pass.set_vertex_buffer(0, grid.vb.slice(..));
        pass.set_index_buffer(grid.ib.slice(..), wgpu::IndexFormat::Uint32);

        // A steep pitch needs every sector. Otherwise only sectors in view
        // extend to the horizon, even when the lens crosses a wave.
        let fwd = match cam_fwd {
            Some(f) if f[1].abs() <= 0.72 => f,
            _ => {
                pass.draw_indexed(0..grid.count, 0, 0..1);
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
        drawn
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
