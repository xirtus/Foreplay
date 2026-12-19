//! The frame host: the Rust stand-in for Gelatin's `mountViewer` render graph
//! plus the setup, `registerFrameGraphPasses`, `selectView` and `renderFrame`
//! of `src/main.js` (Ultra Water, MIT, (c) 2026 Humpalumps; Gelatin viewer
//! conventions from `@gelatin/engine` `src/gpu/hdr-frame.mjs`, MIT, (c) 2026 Ian Cadle).
//!
//! One frame is one command encoder, in upstream order:
//! 1. `uw_pre_shadow` (compute): `ocean.encode`, `coastMemory.encode`.
//! 2. `uw_pre_opaque`: sky rebake + static sun shadow when the sun moved (or a
//!    staged tour sky band), floater shadow, planar reflection,
//!    `packSharedUniforms` + `wake.pack`, the shared mip pass.
//! 3. Gelatin `hdr-opaque` (rgba16float, MSAA `quality.msaa`, clear 0, reversed-Z
//!    depth32float cleared to 0): `uw_opaque` ([`OpaqueScene::draw_main`]), then
//!    `uw_sky_bg` (depth `equal` at z = 0). With MSAA the colour resolves into the
//!    opaque-colour target and is copied into the 1x HDR target.
//! 4. Gelatin `depth-resolve` (`dRes`: reversed-Z min of the samples) into the
//!    resolved depth; the transparent pass gets its own copy (depthWrite).
//! 5. Gelatin `hdr-transparent` (1x, load): `uw_transparent` = ocean surface,
//!    then [`OpaqueScene::draw_transparent`] (spray, marine snow).
//! 6. `uw_post_compute` (`post.encodeCompute`) and `uw_post_comp` (composite to
//!    the swap target).
//!
//! Not ported yet (each is an explicit hook or placeholder, never a silent stub):
//! WaveCaustics (black caustic targets), WaterQuery (camera water height = 0),
//! Floaters / JetPilot (no impacts, wake inactive), Spray / MarineSnow
//! (transparent hooks), terrain / props / jet ski ([`OpaqueScene`]), river and
//! falls (inland views draw no water).

use crate::app::views::{self, Pose, ViewSetup, Waterline};
use crate::engine::mat4::{CameraState, Mat4};
use crate::engine::planar_reflection::{PlanarReflection, ReflectionCamera};
use crate::engine::post_fx::PostFx;
use crate::engine::samplers::Samplers;
use crate::gpu::mipgen::MipGenerator;
use crate::scene::floater_shadow::{FloaterBody, ShadowMaps};
use crate::scene::island_height;
use crate::scene::sky::SkySystem;
use crate::water::bake_textures::{bake_water_textures, WaterTextures};
use crate::water::coastal_memory::{CoastalCamera, CoastalMemory, Footprint};
use crate::water::ocean_sim::{OceanParams, OceanSim, CASCADE_LENGTHS};
use crate::water::ocean_surface::{OceanSurface, SurfaceTextures};
use crate::water::shore_map::{bake_island_shore_map, ShoreMap};
use crate::water::underwater_pass::{ShoreViews, UnderwaterPass};
use crate::water::water_shared::{new_slab, pack_shared_uniforms, Impact, JetWake, SharedInputs, SharedSlab, SprayParams, SurfaceParams, WATER_SHARED_BYTES};
use std::cell::RefCell;

/// Gelatin's HDR scene format.
pub const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Gelatin's depth format (reversed-Z, cleared to 0).
pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// main.js `quality`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quality {
    pub resolution: f32,
    pub msaa: u32,
    pub reflections: bool,
    pub reflection_scale: f32,
    pub auto_resolution: bool,
    /// `mobile`: 2048 sun shadow, no staged tour sky, no bloom.
    pub mobile: bool,
}

impl Quality {
    /// Desktop: `{ resolution: 1.0, msaa: 4, reflections: true, reflectionScale: 0.5 }`.
    pub fn desktop() -> Self {
        Self { resolution: 1.0, msaa: 4, reflections: true, reflection_scale: 0.5, auto_resolution: false, mobile: false }
    }
    /// Mobile: `{ resolution: 0.6, msaa: 1, reflections: true, reflectionScale: 0.35, autoResolution: true }`.
    pub fn mobile() -> Self {
        Self { resolution: 0.6, msaa: 1, reflections: true, reflection_scale: 0.35, auto_resolution: true, mobile: true }
    }
    /// `?speed`: `{ resolution: 1, msaa: 1, reflections: true, reflectionScale: .33 }`.
    pub fn speed() -> Self {
        Self { resolution: 1.0, msaa: 1, reflections: true, reflection_scale: 0.33, auto_resolution: false, mobile: false }
    }
}

/// What the systems built before the scene hand to [`OpaqueScene`]
/// constructors (upstream: `new TerrainSystem(device, sharedBuf, shore, sky,
/// caustics, shadows, samplers, quality.msaa, tex.sand, tex.strata, tex.shingle)`).
/// A terrain sets `shore.rock_field` here (its `uw-rock-boundaries` texture)
/// before CoastalMemory and OceanSurface bind it.
pub struct SceneContext<'a> {
    pub device: &'a wgpu::Device,
    pub queue: &'a wgpu::Queue,
    pub shared_buf: &'a wgpu::Buffer,
    pub shore: &'a mut ShoreMap,
    pub sky: &'a SkySystem,
    pub shadows: &'a ShadowMaps,
    pub samplers: &'a Samplers,
    pub textures: &'a WaterTextures,
    pub mipgen: &'a mut MipGenerator,
    /// `caustics.nearView` / `caustics.deepView` (placeholders until WaveCaustics is ported).
    pub caustics_near: &'a wgpu::TextureView,
    pub caustics_deep: &'a wgpu::TextureView,
    pub msaa: u32,
    pub hdr_format: wgpu::TextureFormat,
    pub depth_format: wgpu::TextureFormat,
}

/// Arguments of `terrain.drawMain(pass, ctx.msaa, viewProj, curH, eye, reflection.colorView)`
/// (+ what `shoal.draw` reads: `elapsed`).
pub struct MainDraw<'a> {
    pub msaa: u32,
    pub view_proj: &'a Mat4,
    /// `curH`.
    pub height: u32,
    pub eye: [f64; 3],
    /// `reflection.colorView` (`mirror`).
    pub mirror: &'a wgpu::TextureView,
    pub elapsed: f64,
    pub cam: &'a CameraState,
}

/// Arguments of `terrain.drawReflection(pass, reflCamBuf, reflVP, reflection.height, seaClip, reflection.reflEye)`.
pub struct ReflectionDraw<'a> {
    /// 144 B: oblique viewProj, view, eye (PlanarReflection `camBuf`).
    pub cam_buf: &'a wgpu::Buffer,
    /// Un-oblique reflected viewProj (culling).
    pub view_proj: Mat4,
    /// `reflection.height`.
    pub height: u32,
    pub sea_clip: bool,
    pub eye: [f32; 3],
}

/// What the transparent-pass hooks read (`spray.draw(pass, ctx.resolvedDepthView,
/// eye, viewProj, frameHasImpacts, wake.spraying)`, `snow.draw(pass)`).
pub struct TransparentDraw<'a> {
    pub opaque_color: &'a wgpu::TextureView,
    pub resolved_depth: &'a wgpu::TextureView,
    pub reflection: &'a wgpu::TextureView,
    pub view_proj: &'a Mat4,
    pub eye: [f64; 3],
    pub elapsed: f64,
    pub has_impacts: bool,
    pub wake_spraying: bool,
    /// `snow.visible = frameNearSurface`.
    pub near_surface: bool,
}

/// Per-frame CPU state handed to [`OpaqueScene::update`] (`terrain.syncFloaters`, ...).
pub struct FrameInfo<'a> {
    pub elapsed: f64,
    pub dt: f64,
    pub cam: &'a CameraState,
    pub sun_dir: [f32; 3],
    pub view: &'a ViewSetup,
}

/// The opaque world plugged into the frame (terrain, props, jet ski, ...).
/// Every method mirrors one upstream call site; all default to "nothing", so
/// the open sea renders with an empty scene list. The host calls every
/// registered scene in order at each site.
#[allow(unused_variables)]
pub trait OpaqueScene {
    /// `terrain.setInland(inland)` (selectView).
    fn set_inland(&mut self, inland: bool) {}
    /// `selectView` hook for view-specific state (coveProps, JetPilot, track bounds).
    fn select_view(&mut self, view: &ViewSetup) {}
    /// `terrain.heightAt(x, z)` (clampCamera); the first scene that answers wins.
    fn height_at(&self, x: f64, z: f64) -> Option<f64> {
        None
    }
    /// `terrain.causticStrength` (first scene that answers; default 1).
    fn caustic_strength(&self) -> Option<f32> {
        None
    }
    /// `terrain.shoreRocks` (CoastalMemory and Spray footprints); concatenated.
    fn shore_rocks(&self) -> Vec<Footprint> {
        Vec::new()
    }
    /// CPU step after the floaters (`terrain.syncFloaters(floaters.bodies)`).
    fn update(&mut self, info: &FrameInfo<'_>) {}
    /// `floaters.bodies` for the floater shadow fit; concatenated.
    fn floater_bodies(&self) -> Vec<FloaterBody> {
        Vec::new()
    }
    /// `terrain.drawStaticShadow(pass)` (sun moved). `sun_cam_buf` = `shadows.sunMatrix`.
    fn draw_static_shadow(&mut self, pass: &mut wgpu::RenderPass<'_>, sun_cam_buf: &wgpu::Buffer) {}
    /// `terrain.drawFloatersShadow(pass)`. `float_cam_buf` = `shadows.floatMatrix`.
    fn draw_floaters_shadow(&mut self, pass: &mut wgpu::RenderPass<'_>, float_cam_buf: &wgpu::Buffer) {}
    /// `waterVisibility.reflects(planes)`: anything above water in the reflected frustum.
    fn reflects(&self, planes: &[f32; 24]) -> bool {
        false
    }
    /// `terrain.drawReflection(...)` into the 1x planar reflection pass.
    fn draw_reflection(&mut self, pass: &mut wgpu::RenderPass<'_>, ctx: &ReflectionDraw<'_>) {}
    /// `terrain.drawMain(...)` and `shoal.draw(...)` in the MSAA opaque pass (before the sky).
    fn draw_main(&mut self, pass: &mut wgpu::RenderPass<'_>, ctx: &MainDraw<'_>) {}
    /// After the ocean surface in the 1x transparent pass (`spray.draw`, `snow.draw`).
    fn draw_transparent(&mut self, pass: &mut wgpu::RenderPass<'_>, ctx: &TransparentDraw<'_>) {}
}

/// Gelatin's render targets at one size and sample count (`rt.*` in hdr-frame.mjs).
pub struct RenderTargets {
    pub width: u32,
    pub height: u32,
    pub msaa: u32,
    /// `rt.hm`: MSAA HDR colour (only with msaa > 1).
    pub hdr_msaa: Option<wgpu::TextureView>,
    /// `rt.h`: 1x HDR colour (transparent pass target, post input).
    pub hdr: wgpu::Texture,
    pub hdr_view: wgpu::TextureView,
    /// `rt.oc`: resolved opaque colour (`ctx.opaqueColorView`).
    pub opaque_color: wgpu::Texture,
    pub opaque_color_view: wgpu::TextureView,
    /// `rt.d`: main depth (msaa samples).
    pub depth: wgpu::Texture,
    pub depth_view: wgpu::TextureView,
    /// `rt.od`: 1x resolved opaque depth (`ctx.resolvedDepthView`).
    pub resolved_depth: wgpu::Texture,
    pub resolved_depth_view: wgpu::TextureView,
    /// `rt.td`: 1x depth the transparent pass writes (copy of `rt.od`).
    pub trans_depth: wgpu::Texture,
    pub trans_depth_view: wgpu::TextureView,
    depth_resolve_bg: Option<wgpu::BindGroup>,
}

fn target(device: &wgpu::Device, label: &str, w: u32, h: u32, samples: u32, format: wgpu::TextureFormat, usage: wgpu::TextureUsages) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: samples,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    })
}

/// A 1x1 (x layers) rgba16float texture filled with one texel (placeholders).
fn placeholder(device: &wgpu::Device, queue: &wgpu::Queue, label: &str, layers: &[[f32; 4]], dim: wgpu::TextureViewDimension) -> (wgpu::Texture, wgpu::TextureView) {
    use crate::water::shore_map::float_to_half;
    let t = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: layers.len() as u32 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: HDR_FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let data: Vec<u16> = layers.iter().flat_map(|p| p.map(float_to_half)).collect();
    queue.write_texture(
        wgpu::TexelCopyTextureInfo { texture: &t, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
        bytemuck::cast_slice(&data),
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(8), rows_per_image: Some(1) },
        wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: layers.len() as u32 },
    );
    let v = t.create_view(&wgpu::TextureViewDescriptor { dimension: Some(dim), ..Default::default() });
    (t, v)
}

/// `trackPose(name, elapsed, pilot, aspect)` as a hook: (view name, elapsed, aspect) -> pose.
pub type TrackFn = Box<dyn FnMut(&str, f64, f64) -> Option<Pose>>;

/// The frame host (main.js state + the Gelatin viewer).
pub struct Frame {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pub quality: Quality,
    /// Swap-chain format the composite writes (`renderer.swapFormat`).
    pub swap_format: wgpu::TextureFormat,
    pub samplers: Samplers,
    pub shared_buf: wgpu::Buffer,
    /// `sharedF32`.
    pub slab: Box<SharedSlab>,
    pub mipgen: MipGenerator,
    pub sky: SkySystem,
    pub tex: WaterTextures,
    pub ocean: OceanSim,
    pub shadows: ShadowMaps,
    pub shore: ShoreMap,
    pub coast_memory: CoastalMemory,
    pub wake: JetWake,
    pub surface: OceanSurface,
    /// `surface.params`.
    pub surface_params: SurfaceParams,
    pub reflection: PlanarReflection,
    pub underwater: UnderwaterPass,
    pub post: PostFx,
    /// `spray.params` (packed into WaterShared; the Spray draw is a transparent hook).
    pub spray_params: SprayParams,
    /// The opaque world: terrain, props, jet ski (empty = open sea).
    pub scenes: Vec<Box<dyn OpaqueScene>>,
    /// Track camera hook (`trackPose(name, elapsed, pilot, aspect)`): until the
    /// routes port provides it, track views hold their first-frame pose.
    pub track: Option<TrackFn>,
    _rock_placeholder: Option<wgpu::Texture>,
    _caustics: [wgpu::Texture; 2],
    caustic_views: [wgpu::TextureView; 2],
    depth_resolve_bgl: wgpu::BindGroupLayout,
    depth_resolve_pipe: wgpu::RenderPipeline,
    pub targets: Option<RenderTargets>,
    // --- main.js frame state ---
    pub elapsed: f64,
    pub frame_dt: f64,
    pub sun_dirty: bool,
    /// `camWater`: water height at the eye (WaterQuery; 0 until it is ported).
    pub cam_water: f64,
    pub waterline: Waterline,
    pub tracking: bool,
    pub touring: bool,
    pub tour_index: usize,
    pub repeat_tour: bool,
    pub composed: bool,
    pub uw_comp: f64,
    pub frame_near_surface: bool,
    pub frame_full_submerged: bool,
    pub frame_submerged: bool,
    pub frame_has_impacts: bool,
    /// `look.underwater`.
    pub look_underwater: f64,
    /// `ui.exposure` (exposure compensation).
    pub exposure: f32,
    /// `absorptionBase` (preset absorption before clarity) and `w.clarity`.
    pub absorption_base: [f32; 3],
    pub clarity: f32,
    pub view: ViewSetup,
    /// The camera pose (`controls`); the frame derives `CameraState` from it.
    pub pose: Pose,
    pub camera: CameraState,
    pub width: u32,
    pub height: u32,
    /// The hero rock (terrain.js `heroRock`).
    pub hero_rock: (f64, f64),
}

impl Frame {
    /// main.js setup ("World subsystems") with an opaque scene builder in the
    /// place of `new TerrainSystem(...)` / `createShoal(...)`. `width`/`height`
    /// are the render size (`curW`/`curH`, already scaled by `quality.resolution`).
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        quality: Quality,
        swap_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        build_scenes: impl FnOnce(&mut SceneContext<'_>) -> Vec<Box<dyn OpaqueScene>>,
    ) -> Self {
        let samplers = Samplers::new(device);
        let shared_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("uw-water-shared"),
            size: WATER_SHARED_BYTES as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // const shoreBake = bakeShoreMapAsync(device, islandHeight, 1800, 512, heroRock);
        let mut shore = bake_island_shore_map(device, queue);
        let mut mipgen = MipGenerator::new(device, queue);
        let sky = SkySystem::new(device, queue, &mut mipgen, &shared_buf, &samplers, quality.msaa, !quality.mobile);
        let tex = bake_water_textures(device, queue, &mut mipgen, 512);
        let ocean = OceanSim::new(device, queue, &mut mipgen, OceanParams::default());
        // TODO(caustics): WaveCaustics targets; black until src/water/Caustics.js is ported.
        let (c0, cv0) = placeholder(device, queue, "uw-caustics-near (placeholder)", &[[0.0; 4]], wgpu::TextureViewDimension::D2);
        let (c1, cv1) = placeholder(device, queue, "uw-caustics-deep (placeholder)", &[[0.0; 4]], wgpu::TextureViewDimension::D2);
        let shadows = ShadowMaps::new(device, queue, if quality.mobile { 2048 } else { 4096 }, 1024);

        let scenes = {
            let mut ctx = SceneContext {
                device,
                queue,
                shared_buf: &shared_buf,
                shore: &mut shore,
                sky: &sky,
                shadows: &shadows,
                samplers: &samplers,
                textures: &tex,
                mipgen: &mut mipgen,
                caustics_near: &cv0,
                caustics_deep: &cv1,
                msaa: quality.msaa,
                hdr_format: HDR_FORMAT,
                depth_format: DEPTH_FORMAT,
            };
            build_scenes(&mut ctx)
        };
        // Without a terrain, the rock field says "no rock anywhere" (sampleRockField's
        // (0, 0, 64, 0) far-field value; detour layers zero).
        let rock_placeholder = if shore.rock_field.is_none() {
            let far = [0.0, 0.0, 64.0, 0.0];
            let (t, v) = placeholder(device, queue, "uw-rock-boundaries (no terrain)", &[far, far, [0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4]], wgpu::TextureViewDimension::D2Array);
            shore.rock_field = Some(v);
            Some(t)
        } else {
            None
        };
        let footprints: Vec<Footprint> = scenes.iter().flat_map(|s| s.shore_rocks()).collect();
        let coast_memory = CoastalMemory::new(device, queue, &shared_buf, &shore, &samplers.lin_clamp, &island_height::island_height, &footprints);
        let rock_field = shore.rock_field.as_ref().expect("rock field");
        let surface = OceanSurface::new(
            device,
            queue,
            &shared_buf,
            &ocean,
            SurfaceTextures {
                shore_texture: &shore.texture,
                shore_travel: &shore.travel,
                shore_surf: &shore.surf,
                shore_history: &shore.history,
                shore_rock_field: rock_field,
                sky_cube: &sky.cube,
                foam: &tex.foam,
                sun_shadow_depth: &shadows.sun_depth_view,
                float_shadow_depth: &shadows.float_depth_view,
            },
            &samplers,
        );
        let hero_rock = island_height::hero_rock();
        // surface.params.rock = [heroRock.x, heroRock.z, 8.5, 0];
        let surface_params = SurfaceParams { rock: [hero_rock.0 as f32, hero_rock.1 as f32, 8.5, 0.0], ..Default::default() };
        let reflection = PlanarReflection::new(device, queue, quality.reflection_scale);
        let underwater = UnderwaterPass::new(
            device,
            &shared_buf,
            ShoreViews { texture: &shore.texture, travel: &shore.travel, surf: &shore.surf, rock_field },
            &cv0,
            &cv1,
            &shadows.sun_depth_view,
            &shadows.float_depth_view,
            &samplers,
        );
        let mut post = PostFx::new(device, queue, &shared_buf, &sky.cube, &samplers, swap_format);
        post.params.bloom_strength = if quality.mobile { 0.0 } else { 0.05 };
        post.params.bloom_threshold = 1.5;

        // Gelatin's 'dRes' pipeline (DEPTH_RESOLVE_WGSL, exact text).
        let depth_resolve_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gelatin-dres"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: true },
                count: None,
            }],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("gelatin-dres"), source: wgpu::ShaderSource::Wgsl(include_str!("../../shaders/gelatin_depth_resolve.wgsl").into()) });
        let depth_resolve_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("gelatin-dres"),
            layout: Some(&device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&depth_resolve_bgl)], immediate_size: 0 })),
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs_resolve_depth"), compilation_options: Default::default(), buffers: &[] },
            fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs_resolve_depth"), compilation_options: Default::default(), targets: &[] }),
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let view = views::select_view("Open ocean", width as f64, height as f64, &island_height::island_height, hero_rock).expect("Open ocean");
        let pose = view.pose;
        let camera = CameraState::look_at(pose.eye, pose.target, CameraState::FOV_Y, width as f64 / height.max(1) as f64, CameraState::NEAR, CameraState::FAR);
        let mut f = Self {
            device: device.clone(),
            queue: queue.clone(),
            quality,
            swap_format,
            samplers,
            shared_buf,
            slab: new_slab(),
            mipgen,
            sky,
            tex,
            ocean,
            shadows,
            shore,
            coast_memory,
            wake: JetWake::new(),
            surface,
            surface_params,
            reflection,
            underwater,
            post,
            spray_params: SprayParams::default(),
            scenes,
            track: None,
            _rock_placeholder: rock_placeholder,
            _caustics: [c0, c1],
            caustic_views: [cv0, cv1],
            depth_resolve_bgl,
            depth_resolve_pipe,
            targets: None,
            elapsed: 0.0,
            frame_dt: 1.0 / 60.0,
            sun_dirty: true,
            cam_water: 0.0,
            waterline: Waterline::default(),
            tracking: false,
            touring: false,
            tour_index: 0,
            repeat_tour: false,
            composed: false,
            uw_comp: 1.0,
            frame_near_surface: false,
            frame_full_submerged: false,
            frame_submerged: false,
            frame_has_impacts: false,
            look_underwater: 0.55,
            exposure: 1.0,
            absorption_base: SurfaceParams::default().absorption,
            clarity: 1.0,
            view,
            pose,
            camera,
            width: 0,
            height: 0,
            hero_rock,
        };
        f.sync_target_sizes(width, height);
        f
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }
    /// Placeholder caustic views (`caustics.nearView`, `caustics.deepView`).
    pub fn caustic_views(&self) -> &[wgpu::TextureView; 2] {
        &self.caustic_views
    }

    /// `syncTargetSizes(w, h)` + Gelatin's render-target allocation.
    pub fn sync_target_sizes(&mut self, w: u32, h: u32) {
        let (w, h) = (w.max(1), h.max(1));
        if w == self.width && h == self.height && self.targets.as_ref().is_some_and(|t| t.msaa == self.quality.msaa) {
            return;
        }
        self.width = w;
        self.height = h;
        if self.composed {
            // views[ui.view]() re-frames aspect-dependent shots.
            if let Some(p) = views::view_pose(&self.view.name, self.sky.params.azimuth as f64, w as f64, h as f64, &island_height::island_height, self.hero_rock) {
                self.pose = p;
            }
        }
        self.reflection.scale = self.quality.reflection_scale;
        self.reflection.set_size(w, h, &mut self.mipgen);
        self.post.set_size(w, h);
        self.underwater.set_size(w, h);
        self.targets = Some(self.make_targets(w, h, self.quality.msaa));
    }

    fn make_targets(&self, w: u32, h: u32, msaa: u32) -> RenderTargets {
        use wgpu::TextureUsages as U;
        let d = &self.device;
        let hdr_msaa = (msaa > 1).then(|| target(d, "gelatin-hdr-msaa", w, h, msaa, HDR_FORMAT, U::RENDER_ATTACHMENT).create_view(&Default::default()));
        let hdr = target(d, "gelatin-hdr", w, h, 1, HDR_FORMAT, U::RENDER_ATTACHMENT | U::TEXTURE_BINDING | U::COPY_DST | U::COPY_SRC);
        let opaque_color = target(d, "gelatin-opaque-color", w, h, 1, HDR_FORMAT, U::RENDER_ATTACHMENT | U::TEXTURE_BINDING | U::COPY_DST | U::COPY_SRC);
        let depth = target(d, "gelatin-depth", w, h, msaa, DEPTH_FORMAT, U::RENDER_ATTACHMENT | U::TEXTURE_BINDING | U::COPY_SRC);
        let resolved_depth = target(d, "gelatin-resolved-depth", w, h, 1, DEPTH_FORMAT, U::RENDER_ATTACHMENT | U::TEXTURE_BINDING | U::COPY_SRC | U::COPY_DST);
        let trans_depth = target(d, "gelatin-trans-depth", w, h, 1, DEPTH_FORMAT, U::RENDER_ATTACHMENT | U::COPY_DST);
        let depth_view = depth.create_view(&Default::default());
        let depth_resolve_bg = (msaa > 1).then(|| {
            d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gelatin-dres"),
                layout: &self.depth_resolve_bgl,
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&depth_view) }],
            })
        });
        RenderTargets {
            width: w,
            height: h,
            msaa,
            hdr_msaa,
            hdr_view: hdr.create_view(&Default::default()),
            hdr,
            opaque_color_view: opaque_color.create_view(&Default::default()),
            opaque_color,
            depth_view,
            depth,
            resolved_depth_view: resolved_depth.create_view(&Default::default()),
            resolved_depth,
            trans_depth_view: trans_depth.create_view(&Default::default()),
            trans_depth,
            depth_resolve_bg,
        }
    }

    /// `setSun(elevation, azimuth, cloudCoverage = .36)`.
    pub fn set_sun(&mut self, elevation: f32, azimuth: f32, cloud_coverage: f32) {
        let p = &mut self.sky.params;
        if p.elevation != elevation || p.azimuth != azimuth || p.cloud_coverage != cloud_coverage {
            p.elevation = elevation;
            p.azimuth = azimuth;
            p.cloud_coverage = cloud_coverage;
            self.sun_dirty = true;
        }
    }

    /// `applyPreset()` + `setWater()` (main.js) for a `WATER_PRESETS` name.
    pub fn apply_preset(&mut self, name: &str) {
        let Some(p) = views::water_preset(name) else { return };
        self.absorption_base = p.absorption;
        let sp = &mut self.surface_params;
        sp.foam_tint = p.foam;
        self.underwater.params.scattering = p.turbidity;
        // setWater: scatter goes through the GUI's 8-bit sRGB hex colour.
        sp.scatter_color = views::scatter_round_trip(p.scatter);
        let inv_c = 1.0 / self.clarity as f64;
        for k in 0..3 {
            sp.absorption[k] = (self.absorption_base[k] as f64 * inv_c) as f32;
        }
    }

    /// `selectView(name)`. Returns false for an unknown view.
    pub fn select_view(&mut self, name: &str, tour_cut: bool) -> bool {
        let Some(v) = views::select_view(name, self.width as f64, self.height as f64, &island_height::island_height, self.hero_rock) else { return false };
        self.composed = v.composed;
        if !tour_cut {
            self.touring = false;
        }
        self.elapsed = 0.0;
        self.cam_water = 0.0;
        self.tracking = v.tracking;
        self.wake.clear();
        self.coast_memory.reset();
        self.ocean.reset();
        self.post.reset();
        self.underwater.frame_mod64 = 0;
        self.waterline = Waterline { submerged: v.submerged, droplets: 0.0 };
        self.uw_comp = if v.submerged { self.look_underwater } else { 1.0 };
        if self.view.inland != v.inland {
            self.sun_dirty = true;
        }
        for s in &mut self.scenes {
            s.set_inland(v.inland);
        }
        if self.ocean.params.swell_direction != v.swell_direction {
            self.ocean.params.swell_direction = v.swell_direction;
            self.ocean.dirty = true;
        }
        let sp = &mut self.surface_params;
        sp.wave_damp[1] = v.chop_damp;
        sp.optics[3] = v.mist;
        sp.shore_wave[0] = v.shore_amplitude;
        self.set_sun(v.sun.0, v.sun.1, v.sun.2);
        self.pose = v.pose;
        for s in &mut self.scenes {
            s.select_view(&v);
        }
        self.apply_preset(v.preset);
        self.view = v;
        if self.tracking {
            self.follow_track();
        }
        true
    }

    /// `followTrack()`: the routes hook, if any.
    fn follow_track(&mut self) {
        let aspect = self.width as f64 / self.height.max(1) as f64;
        if let Some(track) = self.track.as_mut()
            && let Some(p) = track(&self.view.name, self.elapsed, aspect)
        {
            self.pose = p;
        }
    }

    /// Free camera: set the pose directly (`freeCamera()` + `controls.lookAt`).
    pub fn set_camera_pose(&mut self, pose: Pose) {
        self.composed = false;
        self.tracking = false;
        self.touring = false;
        self.pose = pose;
    }

    /// `clampCamera()`: keep the eye 0.8 m above the ground.
    fn clamp_camera(&mut self) {
        let e = self.pose.eye;
        // TODO(inland): channel(-z).level and valley.heightAt for the gorge views.
        let ground = self.scenes.iter().find_map(|s| s.height_at(e[0], e[2])).unwrap_or_else(|| island_height::island_height(e[0], e[2]));
        let floor = ground + 0.8;
        if e[1] < floor {
            let t = self.pose.target;
            self.pose.target = if self.tracking { t } else { [t[0], t[1] + floor - e[1], t[2]] };
            self.pose.eye = [e[0], floor, e[2]];
        }
    }

    /// `renderFrame(dt)`: advance the frame state and encode + submit one frame,
    /// composited into `swap_view` (format [`Self::swap_format`]).
    pub fn render_frame(&mut self, mut dt: f64, swap_view: &wgpu::TextureView) {
        if self.touring && self.elapsed + dt >= views::RELEASE_TOUR[self.tour_index].1 {
            match views::next_tour_index(self.tour_index, self.repeat_tour) {
                None => self.touring = false,
                Some(next) => {
                    self.tour_index = next;
                    self.select_view(views::RELEASE_TOUR[next].0, true);
                    // Start the incoming camera, hull, waves and lens at the same instant.
                    dt = 0.0;
                }
            }
        }
        self.frame_dt = dt;
        self.elapsed += dt;
        // TODO(water-query): camWater = query.result[0]; floaters.ingest/step; wake.update(pilot).
        if self.view.inland {
            self.cam_water = 0.0;
        }
        if self.tracking {
            self.follow_track();
        }
        self.clamp_camera();
        let aspect = self.width as f64 / self.height.max(1) as f64;
        self.camera = CameraState::look_at(self.pose.eye, self.pose.target, CameraState::FOV_Y, aspect, CameraState::NEAR, CameraState::FAR);
        let cam = self.camera.clone();
        {
            let info = FrameInfo { elapsed: self.elapsed, dt, cam: &cam, sun_dir: self.sky.sun_dir, view: &self.view };
            for s in &mut self.scenes {
                s.update(&info);
            }
        }

        let cam_y = cam.eye[1];
        self.waterline = views::waterline_state(self.waterline, cam_y - self.cam_water, dt);
        self.frame_submerged = self.waterline.submerged;
        self.frame_near_surface = cam_y < self.cam_water + 1.2;
        self.frame_full_submerged = cam_y < self.cam_water - 0.8;
        let side = if cam_y > self.cam_water + 0.5 { -1.0 } else if cam_y < self.cam_water - 0.5 { 1.0 } else { 0.0 };
        self.surface_params.cam_side = side;
        self.surface.cam_side = side;
        let goal = if self.frame_submerged { self.look_underwater } else { 1.0 };
        self.uw_comp += (goal - self.uw_comp) * (1.0 - (-dt * 3.0).exp());
        self.post.params.exposure = (self.exposure as f64 * self.uw_comp * self.view.exposure_scale as f64) as f32;
        self.post.params.droplets = self.waterline.droplets as f32;

        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("uw-frame") });
        self.encode_pre_shadow(&mut enc, &cam);
        self.encode_pre_opaque(&mut enc, &cam);
        self.encode_scene_passes(&mut enc, &cam, swap_view);
        self.queue.submit([enc.finish()]);
    }

    /// 1. `uw_pre_shadow`: fused ocean FFT + mips, coastal memory.
    fn encode_pre_shadow(&mut self, enc: &mut wgpu::CommandEncoder, cam: &CameraState) {
        let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("uw_pre_shadow"), timestamp_writes: None });
        self.ocean.encode(&mut cp, self.frame_dt as f32);
        if !self.view.inland {
            let cc = CoastalCamera { eye: cam.eye, view_proj_reversed_z: cam.view_proj_reversed_z };
            self.coast_memory.encode(&mut cp, self.elapsed, Some(&cc));
            // TODO(water-query): query.encodeDispatch(cp) / encodeCopy.
        }
    }

    /// 2. `uw_pre_opaque`: sky, shadows, reflection, WaterShared, shared mips.
    fn encode_pre_opaque(&mut self, enc: &mut wgpu::CommandEncoder, cam: &CameraState) {
        let inland = self.view.inland;
        if self.sun_dirty {
            self.sky.update(Some(enc));
            let scenes = &mut self.scenes;
            self.shadows.encode_sun_shadow(enc, self.sky.sun_dir, |pass, buf| scenes.iter_mut().for_each(|s| s.draw_static_shadow(pass, buf)), inland);
            self.sun_dirty = false;
        } else if self.touring
            && !self.quality.mobile
            && let Some(next) = views::next_tour_index(self.tour_index, self.repeat_tour)
            && let Some((e, a, c)) = views::scene_sun(views::RELEASE_TOUR[next].0)
        {
            self.sky.prepare_tour(enc, e, a, Some(c));
        }
        let bodies: Vec<FloaterBody> = self.scenes.iter().flat_map(|s| s.floater_bodies()).collect();
        {
            let scenes = &mut self.scenes;
            self.shadows.encode_floater_shadow(enc, &bodies, self.sky.sun_dir, |pass, buf| scenes.iter_mut().for_each(|s| s.draw_floaters_shadow(pass, buf)));
        }
        // TODO(caustics): caustics.encodeRender(encoder, sky.sunDir, waterVisibility.caustics(...)).
        let rc = ReflectionCamera {
            eye: cam.eye.map(|v| v as f32),
            target: cam.target.map(|v| v as f32),
            up: Some(cam.up.map(|v| v as f32)),
            aspect: Some(cam.aspect as f32),
            fov_y: Some(cam.fov_y as f32),
            near: Some(cam.near as f32),
            far: Some(cam.far as f32),
        };
        let enabled = self.quality.reflections && !self.frame_submerged;
        let refl_height = self.reflection.height;
        let scenes = RefCell::new(&mut self.scenes);
        let visible = |planes: &[f32; 24]| scenes.borrow().iter().any(|s| s.reflects(planes));
        self.reflection.encode_render(
            enc,
            &rc,
            enabled,
            |pass, cam_buf, vp, sea_clip| {
                // reflEye is written by encodeRender before the draw: the mirrored eye.
                let eye = [rc.eye[0], -rc.eye[1], rc.eye[2]];
                let ctx = ReflectionDraw { cam_buf, view_proj: vp, height: refl_height, sea_clip, eye };
                scenes.borrow_mut().iter_mut().for_each(|s| s.draw_reflection(pass, &ctx));
            },
            if inland { None } else { Some(&visible) },
        );
        // The queue sees this write before the one shared command buffer is submitted.
        self.pack_shared_uniforms(cam);
        if self.reflection.needs_mips() {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("uw-mips"), timestamp_writes: None });
            self.reflection.encode_mips(&mut cp);
        }
    }

    /// `packSharedUniforms(cam)` + `wake.pack(f)` + upload.
    pub fn pack_shared_uniforms(&mut self, cam: &CameraState) {
        let grid = self.surface.get_grid_params(cam.eye[1] as f32);
        let caustic = self.scenes.iter().find_map(|s| s.caustic_strength()).unwrap_or(1.0);
        let impacts: [Option<Impact>; 8] = [None; 8]; // TODO(floaters): floaters.impacts / floaters.time
        let inputs = SharedInputs {
            cam,
            width: self.width as f32,
            height: self.height as f32,
            elapsed: self.elapsed,
            sun_dir: self.sky.sun_dir,
            sun_color: self.sky.sun_color,
            sky_max_lod: self.sky.max_lod,
            sun_shadow_matrix: self.shadows.sun_matrix,
            float_shadow_matrix: self.shadows.float_matrix,
            sun_bias: self.shadows.sun_bias,
            float_bias: self.shadows.float_bias,
            refl_matrix: self.reflection.texture_matrix,
            reflection_active: self.reflection.active,
            ocean_lengths: CASCADE_LENGTHS,
            wind_speed: self.ocean.params.wind_speed,
            swell_direction_deg: self.ocean.params.swell_direction,
            surface: &self.surface_params,
            grid,
            shore_extent: self.shore.extent() as f32,
            caustic_strength: caustic,
            lagoon_or_inland: self.view.parent == "Lagoon" || self.view.inland,
            inland: self.view.inland,
            spray: self.spray_params,
            underwater: self.underwater.params,
            full_submerged_depth: if self.frame_full_submerged { (self.cam_water - cam.eye[1]) as f32 } else { 0.0 },
            frame_mod64: self.underwater.frame_mod64 as f32,
            near_surface: self.frame_near_surface,
            impacts,
            impact_time: 0.0,
        };
        self.frame_has_impacts = pack_shared_uniforms(&mut self.slab, &inputs);
        self.wake.pack(&mut self.slab);
        self.surface.no_wake = !self.wake.active;
        self.queue.write_buffer(&self.shared_buf, 0, bytemuck::cast_slice(&self.slab[..]));
    }

    /// 3-6: Gelatin's opaque / depth resolve / transparent / post passes.
    fn encode_scene_passes(&mut self, enc: &mut wgpu::CommandEncoder, cam: &CameraState, swap_view: &wgpu::TextureView) {
        let t = self.targets.as_ref().expect("sync_target_sizes");
        let msaa = t.msaa;
        let size = wgpu::Extent3d { width: t.width, height: t.height, depth_or_array_layers: 1 };
        let clear = wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a: 0.0 };
        {
            // hdr-opaque: TBDR storeOp 'discard' on the transient MSAA colour.
            let color = match &t.hdr_msaa {
                Some(m) => wgpu::RenderPassColorAttachment { view: m, depth_slice: None, resolve_target: Some(&t.opaque_color_view), ops: wgpu::Operations { load: wgpu::LoadOp::Clear(clear), store: wgpu::StoreOp::Discard } },
                None => wgpu::RenderPassColorAttachment { view: &t.hdr_view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(clear), store: wgpu::StoreOp::Store } },
            };
            let mut solid = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("hdr-opaque"),
                color_attachments: &[Some(color)],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &t.depth_view, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }), stencil_ops: None }),
                ..Default::default()
            });
            // uw_opaque
            let ctx = MainDraw { msaa, view_proj: &cam.view_proj_reversed_z, height: self.height, eye: cam.eye, mirror: self.reflection.color_view(), elapsed: self.elapsed, cam };
            for s in &mut self.scenes {
                s.draw_main(&mut solid, &ctx);
            }
            // uw_sky_bg: zero-overdraw sky at reversed-Z z = 0 ('equal').
            self.sky.draw_background(&mut solid, msaa);
        }
        if let Some(bg) = &t.depth_resolve_bg {
            let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("depth-resolve"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &t.resolved_depth_view, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }), stencil_ops: None }),
                ..Default::default()
            });
            p.set_pipeline(&self.depth_resolve_pipe);
            p.set_bind_group(0, bg, &[]);
            p.draw(0..3, 0..1);
        } else {
            enc.copy_texture_to_texture(t.depth.as_image_copy(), t.resolved_depth.as_image_copy(), size);
        }
        // needsOpaqueColor: with MSAA the resolve landed in rt.oc -> copy to rt.h; 1x copies rt.h -> rt.oc.
        if msaa > 1 {
            enc.copy_texture_to_texture(t.opaque_color.as_image_copy(), t.hdr.as_image_copy(), size);
        } else {
            enc.copy_texture_to_texture(t.hdr.as_image_copy(), t.opaque_color.as_image_copy(), size);
        }
        // The transparent pass writes depth: 1x copy rt.od -> rt.td (MSAA), or rt.d itself (1x).
        let trans_depth = if msaa > 1 {
            enc.copy_texture_to_texture(t.resolved_depth.as_image_copy(), t.trans_depth.as_image_copy(), size);
            &t.trans_depth_view
        } else {
            &t.depth_view
        };
        {
            let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("hdr-transparent"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &t.hdr_view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store } })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: trans_depth, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Discard }), stencil_ops: None }),
                ..Default::default()
            });
            if self.view.inland {
                // TODO(river): river.draw(...) and falls.draw(pass) (RiverSurface.js, Falls.js).
            } else {
                // underFlags.w gates sampling. Keep the previous binding through dive and frustum transitions.
                self.surface.draw(&mut p, self.ocean.parity(), &t.opaque_color_view, &t.resolved_depth_view, self.reflection.color_view(), Some(cam.forward), cam.fov_y, cam.aspect);
                let ctx = TransparentDraw {
                    opaque_color: &t.opaque_color_view,
                    resolved_depth: &t.resolved_depth_view,
                    reflection: self.reflection.color_view(),
                    view_proj: &cam.view_proj_reversed_z,
                    eye: cam.eye,
                    elapsed: self.elapsed,
                    has_impacts: self.frame_has_impacts,
                    wake_spraying: self.wake.spraying,
                    near_surface: self.frame_near_surface,
                };
                for s in &mut self.scenes {
                    s.draw_transparent(&mut p, &ctx);
                }
            }
        }
        // uw_post_compute: underwater lens + shafts, metering, auto exposure, bloom.
        self.post.encode_compute(enc, &t.hdr_view, &t.resolved_depth_view, self.frame_dt as f32, self.frame_near_surface, self.frame_full_submerged, &mut self.underwater, self.ocean.current_disp_view());
        // uw_post_comp: composite directly to the swap chain.
        let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("uw_post_comp"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: swap_view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })],
            ..Default::default()
        });
        self.post.draw_composite(&mut p);
    }
}

/// Read an 8-bit RGBA(-ordered) texture back (mip 0), rows unpadded.
pub fn read_rgba8(device: &wgpu::Device, queue: &wgpu::Queue, tex: &wgpu::Texture) -> Vec<u8> {
    let (w, h) = (tex.width(), tex.height());
    let row = (w * 4).div_ceil(256) * 256;
    let buf = device.create_buffer(&wgpu::BufferDescriptor { label: Some("uw-capture"), size: (row * h) as u64, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
    let mut enc = device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        tex.as_image_copy(),
        wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(h) } },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    queue.submit([enc.finish()]);
    buf.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
    let data = buf.slice(..).get_mapped_range().expect("map capture");
    let mut out = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        out.extend_from_slice(&data[(y * row) as usize..(y * row + w * 4) as usize]);
    }
    out
}

/// Offscreen capture: select `view`, run `frames` fixed 1/60 s frames (the
/// first one with dt = 0 like the boot `renderFrame(0)`), return RGBA8 pixels
/// of the last composite.
pub fn capture_view(frame: &mut Frame, view: &str, frames: u32) -> Option<Vec<u8>> {
    let (w, h) = (frame.width, frame.height);
    let tex = frame.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("uw-capture-target"),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: frame.swap_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let v = tex.create_view(&Default::default());
    if !frame.select_view(view, false) {
        return None;
    }
    frame.render_frame(0.0, &v);
    for _ in 1..frames.max(1) {
        frame.render_frame(1.0 / 60.0, &v);
    }
    let mut px = read_rgba8(&frame.device, &frame.queue, &tex);
    if frame.swap_format == wgpu::TextureFormat::Bgra8Unorm {
        px.chunks_exact_mut(4).for_each(|p| p.swap(0, 2));
    }
    Some(px)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quality_defaults_match_main_js() {
        let q = Quality::desktop();
        assert_eq!((q.msaa, q.reflections, q.reflection_scale, q.resolution), (4, true, 0.5, 1.0));
        assert_eq!(Quality::mobile().msaa, 1);
    }
}
