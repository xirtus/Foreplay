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
//! The frame owns main.js's water-side systems: WaveCaustics, WaterQuery
//! (camera water height + floater buoyancy readback), Floaters with the
//! JetPilot, JetWake, Spray and MarineSnow. The opaque world (terrain, props,
//! shoal, gulls: [`crate::app::island::IslandScene`]) plugs in through
//! [`OpaqueScene`]. Inland views draw `RiverSurface` + `Falls` instead (uw4-river).
//!
//! CPU order per frame (`renderFrame`): `query.poll` -> `camWater` ->
//! `floaters.ingest(query, 1)` -> `floaters.step(dt)` -> `wake.update(pilot)` ->
//! `terrain.syncFloaters` -> `followTrack` -> `clampCamera` ->
//! `query.prepare(floaters.collectPoints([eye]))` -> waterline / exposure ->
//! encode + submit -> `query.notifySubmitted`.

use crate::app::views::{self, Pose, ViewSetup, Waterline};
use crate::engine::mat4::{CameraState, Mat4};
use crate::engine::planar_reflection::{PlanarReflection, ReflectionCamera};
use crate::engine::post_fx::PostFx;
use crate::engine::samplers::Samplers;
use crate::gpu::mipgen::MipGenerator;
use crate::engine::frustum::extract_frustum_planes_rz;
use crate::scene::floater_shadow::{FloaterBody as ShadowBody, ShadowMaps};
use crate::scene::floaters::{FloaterBody, Floaters, HeightField};
use crate::scene::island_height;
use crate::scene::navigation::{NavEvent, NavKey, Navigation, PilotSlot};
use crate::scene::routes::{self, follow_orbit, JetPilot, OrbitControls};
use crate::water::caustics::{WaveCaustics, BOTH};
use crate::water::marine_snow::MarineSnow;
use crate::water::spray::{Spray, SprayInputs, SprayRock};
use crate::water::water_query::{ShoreViews as QueryShoreViews, WaterQuery};
use crate::scene::sky::SkySystem;
use crate::water::bake_textures::WaterTextures;
use crate::water::coastal_memory::{CoastalCamera, CoastalMemory, Footprint};
use crate::water::ocean_sim::{OceanParams, OceanSim, CASCADE_LENGTHS};
use crate::water::ocean_surface::{OceanSurface, SurfaceTextures};
use crate::water::shore_map::{bake_island_shore_map, ShoreMap};
use crate::water::underwater_pass::{ShoreViews, UnderwaterPass};
use crate::water::water_shared::{new_slab, pack_shared_uniforms, JetWake, SharedInputs, SharedSlab, SurfaceParams, WATER_SHARED_BYTES};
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
    /// uw4-live: which upstream build to reproduce (`Src` by default).
    pub build: crate::build::Build,
    /// Use the built-in foam textures for Live coast when the local photo package is absent.
    pub procedural_live_coast: bool,
    /// uw4-beyond: the native-only Ultra tier (`None` on every upstream tier).
    pub ultra: Option<crate::ultra::Ultra>,
}

impl Quality {
    /// Desktop: `{ resolution: 1.0, msaa: 4, reflections: true, reflectionScale: 0.5 }`.
    pub fn desktop() -> Self {
        Self { resolution: 1.0, msaa: 4, reflections: true, reflection_scale: 0.5, auto_resolution: false, mobile: false, ultra: None, procedural_live_coast: false, build: crate::build::Build::Src }
    }
    /// Mobile: `{ resolution: 0.6, msaa: 1, reflections: true, reflectionScale: 0.35, autoResolution: true }`.
    pub fn mobile() -> Self {
        Self { resolution: 0.6, msaa: 1, reflections: true, reflection_scale: 0.35, auto_resolution: true, mobile: true, ultra: None, procedural_live_coast: false, build: crate::build::Build::Src }
    }
    /// `?speed`: `{ resolution: 1, msaa: 1, reflections: true, reflectionScale: .33 }`.
    pub fn speed() -> Self {
        Self { resolution: 1.0, msaa: 1, reflections: true, reflection_scale: 0.33, auto_resolution: false, mobile: false, ultra: None, procedural_live_coast: false, build: crate::build::Build::Src }
    }
    /// uw4-beyond: desktop plus [`crate::ultra::Ultra::standard`] (not upstream).
    pub fn ultra() -> Self {
        let u = crate::ultra::Ultra::standard();
        Self { reflection_scale: u.reflection_scale, ultra: Some(u), ..Self::desktop() }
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
    /// `caustics.nearView` / `caustics.deepView`.
    pub caustics_near: &'a wgpu::TextureView,
    pub caustics_deep: &'a wgpu::TextureView,
    pub msaa: u32,
    pub hdr_format: wgpu::TextureFormat,
    pub depth_format: wgpu::TextureFormat,
    /// uw4-live: `quality.build`.
    pub build: crate::build::Build,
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
    /// `reflection.reflViewProj` (oblique near plane at y = 0).
    pub refl_view_proj: &'a Mat4,
    pub elapsed: f64,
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
    /// `floaters.bodies` after this frame's step.
    pub bodies: &'a [FloaterBody],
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
    /// `terrain.heightAt(x, z)`; the first scene that answers wins.
    fn height_at(&self, x: f64, z: f64) -> Option<f64> {
        None
    }
    /// `clampCamera()`'s floor under the eye (default `heightAt + 0.8`; the
    /// inland gorge also keeps the eye 1.3 m above the upper river).
    fn camera_floor(&self, x: f64, z: f64) -> Option<f64> {
        self.height_at(x, z).map(|h| h + 0.8)
    }
    /// `floaters.heightAt` (`terrain.heightAt` with its `upperBound`), owned.
    fn height_field(&self) -> Option<Box<dyn HeightField>> {
        None
    }
    /// `terrain.setTrackBounds(bounds)` (`updateTrackBounds`).
    fn set_track_bounds(&mut self, bounds: Option<[f64; 4]>) {}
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
    /// `waterVisibility.sync(floaters.bodies)` (+ the gulls' `sample(elapsed)`),
    /// before the caustics and the reflection.
    fn sync_visibility(&mut self, bodies: &[FloaterBody], elapsed: f64) {}
    /// `waterVisibility.caustics(planes, shafts)`: caustic targets with a receiver in view.
    fn caustics_mask(&self, planes: &[f32; 24], shafts: bool) -> Option<u32> {
        None
    }
    /// `terrain.drawStaticShadow(pass)` (sun moved). `sun_cam_buf` = `shadows.sunMatrix`.
    fn draw_static_shadow(&mut self, pass: &mut wgpu::RenderPass<'_>, sun_cam_buf: &wgpu::Buffer) {}
    /// `terrain.drawFloatersShadow(pass)`. `float_cam_buf` = `shadows.floatMatrix`.
    fn draw_floaters_shadow(&mut self, pass: &mut wgpu::RenderPass<'_>, float_cam_buf: &wgpu::Buffer) {}
    /// `waterVisibility.reflects(planes)`: anything above water in the reflected frustum.
    fn reflects(&mut self, planes: &[f32; 24]) -> bool {
        false
    }
    /// `terrain.drawReflection(...)` into the 1x planar reflection pass.
    fn draw_reflection(&mut self, pass: &mut wgpu::RenderPass<'_>, ctx: &ReflectionDraw<'_>) {}
    /// `terrain.drawMain(...)` and `shoal.draw(...)` in the MSAA opaque pass (before the sky).
    fn draw_main(&mut self, pass: &mut wgpu::RenderPass<'_>, ctx: &MainDraw<'_>) {}
    /// After the ocean surface, spray and marine snow in the 1x transparent pass.
    fn draw_transparent(&mut self, pass: &mut wgpu::RenderPass<'_>, ctx: &TransparentDraw<'_>) {}
    /// World-space opaque triangles available to Neptune's static ray scene.
    fn neptune_ray_meshes(&self) -> Vec<crate::app::neptune_ocean::RayMesh<'_>> {
        Vec::new()
    }
    // uw4-river: the `valley` that `terrain.setInland(true)` returns, for
    // `new RiverSurface(..., valley)` (heightAt, rocks, headwaters).
    fn river_valley(&self) -> Option<RiverValley<'_>> {
        None
    }
}

// uw4-river
/// The parts of the inland `valley` that RiverSurface reads.
pub struct RiverValley<'a> {
    pub height: &'a crate::scene::terrain::valley::ValleyHeight,
    pub rocks: &'a [crate::scene::terrain::rocks::ShoreRock],
    pub headwaters: &'a crate::scene::terrain::headwaters::Headwaters,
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
    /// uw5-surf: the live `jetWater` tail of `sharedF32` (after the src slab).
    pub slab_jet_water: [f32; crate::water::water_shared::LIVE_WATER_FLOATS],
    pub mipgen: MipGenerator,
    pub sky: SkySystem,
    pub tex: WaterTextures,
    pub ocean: OceanSim,
    neptune_ocean: Option<crate::app::neptune_ocean::NeptuneOcean>,
    pub shadows: ShadowMaps,
    pub shore: ShoreMap,
    pub coast_memory: CoastalMemory,
    pub wake: JetWake,
    pub surface: OceanSurface,
    procedural_live_coast: bool,
    /// `surface.params`.
    pub surface_params: SurfaceParams,
    pub reflection: PlanarReflection,
    pub underwater: UnderwaterPass,
    pub post: PostFx,
    pub caustics: WaveCaustics,
    /// `query`: camera + floater water heights, 1-2 frames late.
    pub query: WaterQuery,
    pub floaters: Floaters,
    /// main.js `pilot !== null`: the view's jet ski (it lives in its body's
    /// `pilot` slot, [`Floaters::pilot_body`]).
    pub pilot: bool,
    pub spray: Spray,
    pub snow: MarineSnow,
    // uw4-river: `river`, `falls` (built on the first inland view).
    pub river: Option<crate::water::river_surface::RiverSurface>,
    pub falls: Option<crate::water::falls::Falls>,
    neptune_falls: Option<crate::water::neptune_falls::NeptuneFalls>,
    /// Gelatin's orbit controller state that `followOrbit` writes.
    pub controls: OrbitControls,
    /// `mountNavigation` (WASD steers the followed jet ski).
    pub navigation: Navigation,
    /// The opaque world: terrain, props, jet ski (empty = open sea).
    pub scenes: Vec<Box<dyn OpaqueScene>>,
    _rock_placeholder: Option<wgpu::Texture>,
    depth_resolve_bgl: wgpu::BindGroupLayout,
    depth_resolve_pipe: wgpu::RenderPipeline,
    pub targets: Option<RenderTargets>,
    /// uw4-beyond: Ultra supersampling (the frame renders at k x the output).
    pub supersample: Option<crate::ultra::supersample::Supersample>,
    /// uw4-beyond: Ultra whitecap calibration (sets `surface_params.foam[0]`).
    pub whitecaps: Option<crate::ultra::whitecaps::Whitecaps>,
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
    neptune_clarity: bool,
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
        crate::build::set_current(quality.build); // uw4-live: systems pick their live WGSL (uw_wgsl!)
        let samplers = Samplers::new(device);
        let hero_rock = island_height::hero_rock();
        let shared_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("uw-water-shared"),
            size: (WATER_SHARED_BYTES + crate::build::LIVE_SHARED_EXTRA_BYTES) as u64, // uw4-live: room for the live `jetWater`
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // const shoreBake = bakeShoreMapAsync(device, islandHeight, 1800, 512, heroRock);
        let mut shore = bake_island_shore_map(device, queue);
        let mut mipgen = MipGenerator::new(device, queue);
        // uw4-live: the live sky bakes the photo package's cloud plate (if `tools/live/materials.mjs` made it).
        let photo = if quality.build.is_live() { crate::build::PhotoMaterials::load() } else { None };
        if quality.build.is_live() && photo.is_none() {
            eprintln!("ultra water: no photo materials at {} (run tools/live/materials.mjs); live sky falls back to src", crate::build::PhotoMaterials::path().display());
        }
        let photo_sky = photo.as_ref().map(|p| p.upload_sky(device, queue));
        let sky = SkySystem::with_photo(device, queue, &mut mipgen, &shared_buf, &samplers, quality.msaa, !quality.mobile, photo_sky.as_ref());
        // uw4-live: photo layers in the sand array, `photoFoam`, `tex.bubbles`.
        let tex = crate::water::bake_textures::bake_water_textures_for(device, queue, &mut mipgen, 512, photo.as_ref().map(|p| p.layers()));
        let photo_foam = photo.as_ref().map(|p| p.upload_foam(device, queue, &mut mipgen));
        let procedural_live_coast = quality.build.is_live() && quality.procedural_live_coast && photo.is_none();
        // The native foam bake carries coverage, film height and two slopes.
        // Reuse those channels in Live's two material samplers without a photo package.
        let coast_foam = photo_foam.as_ref().zip(tex.bubbles.as_ref())
            .or_else(|| procedural_live_coast.then_some((&tex.foam, &tex.foam)));
        let ocean = OceanSim::new(device, queue, &mut mipgen, if quality.build.is_live() { OceanParams { capillary_fade: 0.009, ..OceanParams::default() } } else { OceanParams::default() }) /* uw4-live: photo stage 'sea' */;
        let caustics = WaveCaustics::new(device, queue, &ocean, &mut mipgen, &samplers.lin_rep);
        let shadows = match quality.ultra {
            Some(u) => ShadowMaps::new(device, queue, u.sun_shadow, u.float_shadow), // uw4-beyond
            None => ShadowMaps::new(device, queue, if quality.mobile { 2048 } else { 4096 }, 1024),
        };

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
                caustics_near: caustics.near_view(),
                caustics_deep: caustics.deep_view(),
                msaa: quality.msaa,
                hdr_format: HDR_FORMAT,
                depth_format: DEPTH_FORMAT,
                build: quality.build, // uw4-live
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
        let mut surface = OceanSurface::with_photo_angular(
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
            coast_foam,
            quality.ultra.map_or(crate::water::ocean_surface::ANGULAR, |u| u.ocean_angular), // uw4-beyond
        );
        // uw5-surf: live curlTiles(shore).
        surface.set_curl_shore(crate::water::ocean_surface::ShoreCpu { size: shore.cpu.size, extent: shore.cpu.extent, data: &shore.cpu.data, travel_data: &shore.cpu.travel_data });
        // surface.params.rock = [heroRock.x, heroRock.z, 8.5, 0];
        let surface_params = SurfaceParams { rock: [hero_rock.0 as f32, hero_rock.1 as f32, 8.5, 0.0], ..Default::default() };
        let reflection = PlanarReflection::new(device, queue, quality.reflection_scale);
        let underwater = UnderwaterPass::new(
            device,
            &shared_buf,
            ShoreViews { texture: &shore.texture, travel: &shore.travel, surf: &shore.surf, rock_field },
            caustics.near_view(),
            caustics.deep_view(),
            &shadows.sun_depth_view,
            &shadows.float_depth_view,
            &samplers,
        );
        // const query = new WaterQuery(device, sharedBuf, ocean, shore, samplers, 512, mobile ? 3 : 6);
        let query = WaterQuery::new(
            device,
            queue,
            &shared_buf,
            &ocean,
            QueryShoreViews { texture: &shore.texture, travel: &shore.travel, surf: &shore.surf, rock_field },
            &samplers.lin_rep,
            &samplers.lin_clamp,
            512,
            if quality.mobile { 3 } else { 6 },
        );
        // const floaters = new Floaters({ heightAt: terrain.heightAt });
        let height_field: Box<dyn HeightField> = scenes.iter().find_map(|s| s.height_field()).unwrap_or_else(|| Box::new(island_height::island_height));
        let floaters = Floaters::new(height_field);
        // new Spray(..., [...terrain.shoreRocks, { x: heroRock.x, z: heroRock.z, r: 8.5, hero: true }]);
        let mut spray_rocks: Vec<SprayRock> = footprints.iter().map(|f| SprayRock { x: f.x, z: f.z, r: f.r, hero: false }).collect();
        spray_rocks.push(SprayRock { x: hero_rock.0, z: hero_rock.1, r: 8.5, hero: true });
        let mut spray = Spray::with_live(
            device,
            &shared_buf,
            &ocean,
            &shore.cpu.data,
            shore.cpu.size,
            shore.cpu.extent,
            SprayInputs {
                shore: &shore.texture,
                travel: &shore.travel,
                surf: &shore.surf,
                history: &shore.history,
                rock_field,
                sky_cube: &sky.cube,
                lin_rep: &samplers.lin_rep,
                lin_clamp: &samplers.lin_clamp,
            },
            &spray_rocks,
            quality.ultra.map_or(150_000, |u| u.spray_emitters), // uw4-beyond
            // uw5-surf: live Spray (shore.foamPhoto, shore.spraySun = shadows.sunDepthView, samplers.cmp).
            coast_foam.map(|(f, _)| crate::water::spray::SprayLive { foam_photo: f, sun_depth: &shadows.sun_depth_view, cmp: &samplers.cmp }),
        );
        if let Some(sheet) = surface.breaker_sheet() {
            spray.set_sheet(sheet); // uw5-surf: this.sheet = shore.breakerSheet
        }
        let snow = MarineSnow::new(device, &shared_buf, 6000);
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
            slab_jet_water: [0.0; crate::water::water_shared::LIVE_WATER_FLOATS], // uw5-surf
            mipgen,
            sky,
            tex,
            ocean,
            neptune_ocean: None,
            shadows,
            shore,
            coast_memory,
            wake: JetWake::new(),
            surface,
            procedural_live_coast,
            surface_params,
            reflection,
            underwater,
            post,
            caustics,
            query,
            floaters,
            pilot: false,
            spray,
            snow,
            river: None, // uw4-river
            falls: None,
            neptune_falls: None,
            controls: OrbitControls::default(),
            navigation: Navigation::new(),
            scenes,
            _rock_placeholder: rock_placeholder,
            depth_resolve_bgl,
            depth_resolve_pipe,
            targets: None,
            supersample: quality.ultra.filter(|u| u.supersample > 1).map(|u| crate::ultra::supersample::Supersample::new(device, queue, swap_format, width.max(1), height.max(1), u.supersample)), // uw4-beyond
            whitecaps: quality.ultra.filter(|u| u.whitecaps).map(|_| crate::ultra::whitecaps::Whitecaps::new(device)), // uw4-beyond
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
            neptune_clarity: false,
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

    /// uw4-beyond: the output size (`width`/`height` are the render size,
    /// k x larger under Ultra supersampling).
    pub fn output_size(&self) -> (u32, u32) {
        self.supersample.as_ref().map_or((self.width, self.height), |s| (s.width, s.height))
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }
    /// `caustics.nearView`, `caustics.deepView`.
    pub fn caustic_views(&self) -> [&wgpu::TextureView; 2] {
        [self.caustics.near_view(), self.caustics.deep_view()]
    }

    /// The view's jet ski and its body, if it has one (`pilot`).
    pub fn pilot_body(&self) -> Option<(&JetPilot, &FloaterBody)> {
        if !self.pilot {
            return None;
        }
        let b = self.floaters.pilot_body()?;
        Some((b.pilot.as_deref()?, b))
    }

    /// The pilot the navigation may drive: `getPilot()` = `tracking ? pilot : null`.
    fn pilot_slot(&mut self) -> PilotSlot<'_> {
        let pilot = if self.pilot { self.floaters.pilot_mut() } else { None };
        PilotSlot { pilot, tracking: self.tracking }
    }

    /// `updateTrackBounds()`.
    pub fn update_track_bounds(&mut self) {
        let aspect = self.width as f64 / self.height.max(1) as f64;
        let bounds = if self.tracking { routes::track_bounds(&self.view.name, self.pilot_body().map(|(p, _)| p), aspect) } else { None };
        for s in &mut self.scenes {
            s.set_track_bounds(bounds);
        }
    }

    fn nav_events(&mut self, events: Vec<NavEvent>) {
        for e in events {
            match e {
                NavEvent::FreeCamera => self.free_camera(),
                NavEvent::StopTour => {
                    self.touring = false;
                    self.update_track_bounds();
                }
            }
        }
    }

    /// The `keydown` listener of navigation.js for W / A / S / D.
    pub fn key_down(&mut self, key: NavKey, shift: bool) {
        let mut events = Vec::new();
        let mut nav = std::mem::take(&mut self.navigation);
        nav.key_down(Some(key), shift, false, &mut self.pilot_slot(), &mut events);
        self.navigation = nav;
        self.nav_events(events);
    }

    /// The `keyup` listener of navigation.js.
    pub fn key_up(&mut self, key: NavKey, shift: bool) {
        let mut events = Vec::new();
        let mut nav = std::mem::take(&mut self.navigation);
        nav.key_up(Some(key), shift, &mut self.pilot_slot(), &mut events);
        self.navigation = nav;
        self.nav_events(events);
    }

    /// `navigation.reset()` (blur, view change).
    pub fn reset_navigation(&mut self) {
        let mut nav = std::mem::take(&mut self.navigation);
        nav.reset(&mut self.pilot_slot());
        self.navigation = nav;
    }

    /// `freeCamera()`: the player took the camera.
    pub fn free_camera(&mut self) {
        self.composed = false;
        if self.tracking || self.touring {
            self.tracking = false;
            self.touring = false;
            self.update_track_bounds();
        }
    }

    /// `toggleTracking()` (the showcase's track button).
    pub fn toggle_tracking(&mut self) {
        if !routes::is_track(&self.view.name) {
            return;
        }
        self.reset_navigation();
        if !self.pilot && (self.view.name == "Jet ski chase" || self.view.name == "Surf run") {
            let name = self.view.name.clone();
            self.select_view(&name, false);
            return;
        }
        self.touring = false;
        self.tracking = !self.tracking;
        self.update_track_bounds();
    }

    /// True while the camera chases a jet ski the keys steer.
    pub fn riding(&self) -> bool {
        self.tracking && self.pilot
    }

    /// Host key J (not upstream: the demo's track button): ride a jet ski.
    /// Outside a jet ski view it selects 'Jet ski chase' (which spawns its
    /// `JetPilot`); on one it toggles the chase camera (`toggleTracking`).
    pub fn toggle_ride(&mut self) {
        let jet_view = self.view.name == "Jet ski chase" || self.view.name == "Surf run";
        if !jet_view {
            self.select_view("Jet ski chase", false);
        } else {
            self.toggle_tracking();
        }
    }

    /// Host key Esc while riding: stop following the jet ski (it keeps the pilot).
    pub fn leave_ride(&mut self) -> bool {
        if !self.riding() {
            return false;
        }
        self.toggle_tracking();
        true
    }

    /// `syncTargetSizes(w, h)` + Gelatin's render-target allocation.
    pub fn sync_target_sizes(&mut self, w: u32, h: u32) {
        let (w, h) = (w.max(1), h.max(1));
        // uw4-beyond: `w`/`h` are the output size; supersampling renders k x larger.
        let (w, h) = match &mut self.supersample {
            Some(ss) => {
                ss.set_size(&self.device, w, h);
                (w * ss.k, h * ss.k)
            }
            None => (w, h),
        };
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
        self.surface_params.foam_tint = p.foam;
        self.apply_preset_optics(p);
    }

    /// Opt in to clearer coastal optics on the native Triton surface.
    pub fn enable_neptune_clarity(&mut self) {
        self.neptune_clarity = true;
        if !self.view.inland && let Some(preset) = views::water_preset(self.view.preset) {
            self.apply_preset_optics(preset);
        }
    }

    fn apply_preset_optics(&mut self, p: views::WaterPreset) {
        let p = if self.neptune_clarity && !self.view.inland {
            super::neptune_clarity::coastal_preset(p)
        } else {
            p
        };
        self.absorption_base = p.absorption;
        let sp = &mut self.surface_params;
        self.underwater.params.scattering = p.turbidity;
        // setWater: scatter goes through the GUI's 8-bit sRGB hex colour.
        sp.scatter_color = views::scatter_round_trip(p.scatter);
        let inv_c = 1.0 / self.clarity as f64;
        for k in 0..3 {
            sp.absorption[k] = (self.absorption_base[k] as f64 * inv_c) as f32;
        }
    }

    /// Whether the Live coastal surface is using the built-in foam material fallback.
    pub fn uses_procedural_live_coast(&self) -> bool {
        self.procedural_live_coast
    }

    /// Keep the native Triton wave/foam/wake path and trace static coast optics on its surface.
    pub fn enable_triton_rt(&mut self) -> Result<u64, String> {
        if !self.device.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY) {
            return Err("Triton ray tracing was requested, but EXPERIMENTAL_RAY_QUERY is unavailable".into());
        }
        let ray_scene = crate::app::neptune_ocean::RayScene::build(
            &self.device,
            &self.queue,
            self.scenes.iter().flat_map(|scene| scene.neptune_ray_meshes()),
        )?;
        self.surface.enable_ray_tracing(&ray_scene)?;
        self.neptune_ocean = None;
        Ok(ray_scene.triangles)
    }

    /// Switch the coastal surface to Neptune, with explicit optional ray-query shadows/reflections.
    pub fn enable_neptune_ocean(&mut self, ray_traced: bool) -> Result<(), String> {
        let ocean = crate::app::neptune_ocean::NeptuneOcean::new(&self.device, &self.queue, &self.scenes, ray_traced)?;
        self.neptune_ocean = Some(ocean);
        Ok(())
    }

    /// Actual Neptune render path, if enabled.
    pub fn neptune_ocean_status(&self) -> Option<crate::app::neptune_ocean::NeptuneOceanStatus> {
        self.neptune_ocean.as_ref().map(|ocean| ocean.status())
    }

    /// Neptune resource sizes. Driver overhead and acceleration structures are outside these counters.
    pub fn neptune_ocean_allocations(&self) -> Option<crate::app::neptune_ocean::NeptuneOceanAllocations> {
        self.neptune_ocean.as_ref().map(|ocean| ocean.allocations())
    }

    /// `selectView(name)`. Returns false for an unknown view.
    pub fn select_view(&mut self, name: &str, tour_cut: bool) -> bool {
        let Some(v) = views::select_view(name, self.width as f64, self.height as f64, &island_height::island_height, self.hero_rock) else { return false };
        self.reset_navigation();
        self.composed = v.composed;
        if !tour_cut {
            self.touring = false;
        }
        self.elapsed = 0.0;
        self.cam_water = 0.0;
        self.pilot = false;
        self.tracking = v.tracking;
        self.floaters.clear(None);
        self.query.reset();
        self.wake.clear();
        self.coast_memory.reset();
        self.ocean.reset();
        if let Some(ocean) = &mut self.neptune_ocean {
            ocean.reset();
        }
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
        if v.inland {
            self.ensure_river(); // uw4-river
        }
        if self.ocean.params.swell_direction != v.swell_direction {
            self.ocean.params.swell_direction = v.swell_direction;
            self.ocean.dirty = true;
        }
        let sp = &mut self.surface_params;
        sp.wave_damp[1] = v.chop_damp;
        sp.optics[3] = v.mist;
        sp.shore_wave[0] = v.shore_amplitude;
        // uw4-live: the live selectView raises the Beach walk swash (amplitude .88, steepness 1.13).
        if self.quality.build.is_live() {
            let beach = v.parent == "Beach walk";
            if beach {
                sp.shore_wave[0] = 0.88;
            }
            sp.shore_wave[3] = if beach { 1.13 } else { 1.0 };
        }
        self.set_sun(v.sun.0, v.sun.1, v.sun.2);
        // views[name]()
        self.pose = v.pose;
        match v.parent.as_str() {
            "Jet ski chase" => {
                JetPilot::spawn(&mut self.floaters, false);
                self.pilot = true;
            }
            "Beach walk" | "Pier dive" => routes::cove_props(&mut self.floaters),
            "Surf run" => {
                JetPilot::spawn(&mut self.floaters, true);
                self.pilot = true;
                routes::cove_props(&mut self.floaters);
            }
            "Flotsam" => {
                let (e, t) = (v.pose.eye, v.pose.target);
                self.floaters.spawn(e, [t[0] - e[0], t[1] - e[1], t[2] - e[2]]);
            }
            _ => {}
        }
        for s in &mut self.scenes {
            s.select_view(&v);
        }
        self.view = v;
        if self.tracking {
            self.follow_track();
        }
        self.apply_preset(self.view.preset);
        self.update_track_bounds();
        true
    }

    /// Replace the reference waterfall while keeping the benchmark valley,
    /// river and plunge-pool surface, camera and compositor.
    pub fn enable_neptune_falls(&mut self) -> Result<(), String> {
        if self.neptune_falls.is_none() {
            if self.device.limits().max_storage_buffers_per_shader_stage < 10 {
                return Err("Neptune waterfall compute requires 10 storage buffers per shader stage".into());
            }
            self.neptune_falls = Some(crate::water::neptune_falls::NeptuneFalls::new(
                &self.device, &self.queue,
            )?);
            self.falls = None;
        }
        Ok(())
    }

    /// Read back benchmarks' live waterfall particle state on demand only.
    pub fn neptune_falls_stats(
        &self,
    ) -> Result<Option<neptune::particles::FluidParticlesStats>, String> {
        self.neptune_falls
            .as_ref()
            .map(|falls| falls.stats(&self.device, &self.queue))
            .transpose()
    }

    /// Persistent simulation/ribbon buffers, excluding screen-sized depth textures.
    pub fn neptune_falls_allocated_simulation_bytes(&self) -> Option<usize> {
        self.neptune_falls.as_ref().map(|falls| falls.allocated_simulation_bytes())
    }

    // uw4-river
    /// selectView: `river ??= new RiverSurface(device, sharedBuf, ocean, sky,
    /// tex.foam, shadows, samplers, valley)`; `falls ??= new Falls(device,
    /// sharedBuf, tex.foam, samplers, sky, shadows, river)`.
    fn ensure_river(&mut self) {
        use crate::water::{falls, river_surface};
        if self.river.is_none() {
            let Some(v) = self.scenes.iter().find_map(|s| s.river_valley()) else { return };
            let height_at = |x: f64, z: f64| v.height.height_at(x, z);
            let inp = river_surface::RiverInputs {
                shared_buf: &self.shared_buf,
                ocean_slope: self.ocean.slope_view(),
                sky_cube: &self.sky.cube,
                foam: &self.tex.foam,
                sun_depth: &self.shadows.sun_depth_view,
                float_depth: &self.shadows.float_depth_view,
                samplers: &self.samplers,
                height_at: &height_at,
                rocks: v.rocks,
                headwaters: v.headwaters,
            };
            self.river = Some(river_surface::RiverSurface::new(&self.device, &self.queue, &inp));
        }
        if self.falls.is_none() && self.neptune_falls.is_none()
            && let Some(river) = &self.river
        {
            let inp = falls::FallsInputs { shared_buf: &self.shared_buf, foam: &self.tex.foam, samplers: &self.samplers, sky_cube: &self.sky.cube, sun_depth: &self.shadows.sun_depth_view };
            self.falls = Some(falls::Falls::new(&self.device, &inp, river));
        }
    }

    /// `followTrack()`: `trackPose(ui.view, elapsed, pilot, aspect)` then
    /// `followOrbit(controls, eye, target)` (or `controls.lookAt`).
    fn follow_track(&mut self) {
        let aspect = self.width as f64 / self.height.max(1) as f64;
        if let Some(p) = routes::track_pose(&self.view.name, self.elapsed, self.pilot_body(), aspect) {
            // Applied or LookAt: either way the camera now sits on the pose.
            let _ = follow_orbit(&mut self.controls, p.eye, p.target);
            self.pose = p;
        }
    }

    /// Free camera: set the pose directly (`freeCamera()` + `controls.lookAt`).
    pub fn set_camera_pose(&mut self, pose: Pose) {
        self.free_camera();
        self.pose = pose;
    }

    /// `clampCamera()`: keep the eye 0.8 m above the ground.
    fn clamp_camera(&mut self) {
        let e = self.pose.eye;
        let floor = self.scenes.iter().find_map(|s| s.camera_floor(e[0], e[2])).unwrap_or_else(|| island_height::island_height(e[0], e[2]) + 0.8);
        if e[1] < floor {
            let t = self.pose.target;
            self.pose.target = if self.tracking { t } else { [t[0], t[1] + floor - e[1], t[2]] };
            self.pose.eye = [e[0], floor, e[2]];
        }
    }

    /// `renderFrame(dt)`: advance the frame state and encode + submit one frame,
    /// composited into `swap_view` (format [`Self::swap_format`]).
    pub fn render_frame(&mut self, dt: f64, swap_view: &wgpu::TextureView) {
        self.render_frame_with_timestamps(dt, swap_view, None);
    }

    /// Optionally record start and end timestamps in two consecutive slots
    /// of a query set on a device enabled for timestamp queries.
    pub fn render_frame_with_timestamps(
        &mut self,
        mut dt: f64,
        swap_view: &wgpu::TextureView,
        timestamps: Option<(&wgpu::QuerySet, u32)>,
    ) {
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
        self.step_world(dt);
        // uw4-beyond: wind-calibrated whitecap bias from the last readback.
        if let Some(w) = &mut self.whitecaps
            && let Some(b) = w.poll(self.ocean.params.wind_speed, self.surface_params.foam[1])
        {
            self.surface_params.foam[0] = b;
        }
        let aspect = self.width as f64 / self.height.max(1) as f64;
        self.camera = CameraState::look_at(self.pose.eye, self.pose.target, CameraState::FOV_Y, aspect, CameraState::NEAR, CameraState::FAR);
        let cam = self.camera.clone();
        // Stage next water query (slot 0 = camera, rest = floater sample cells)
        if !self.view.inland {
            let pts = self.floaters.collect_points(&[cam.eye]).to_vec();
            self.query.prepare(&pts, self.floaters.count, self.floaters.layout, self.elapsed);
        }

        let cam_y = cam.eye[1];
        self.waterline = views::waterline_state(self.waterline, cam_y - self.cam_water, dt);
        self.frame_submerged = self.waterline.submerged;
        self.frame_near_surface = cam_y < self.cam_water + 1.2;
        self.frame_full_submerged = cam_y < self.cam_water - 0.8;
        let side = if cam_y > self.cam_water + 0.5 { -1.0 } else if cam_y < self.cam_water - 0.5 { 1.0 } else { 0.0 };
        self.surface_params.cam_side = side;
        self.surface.cam_side = side;
        self.snow.visible = self.frame_near_surface;
        let goal = if self.frame_submerged { self.look_underwater } else { 1.0 };
        self.uw_comp += (goal - self.uw_comp) * (1.0 - (-dt * 3.0).exp());
        self.post.params.exposure = (self.exposure as f64 * self.uw_comp * self.view.exposure_scale as f64) as f32;
        self.post.params.droplets = self.waterline.droplets as f32;

        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("uw-frame") });
        self.encode_pre_shadow(&mut enc, &cam, timestamps);
        let end_timestamp = timestamps.map(|(queries, first)| wgpu::RenderPassTimestampWrites {
            query_set: queries,
            beginning_of_pass_write_index: None,
            end_of_pass_write_index: Some(first + 1),
        });
        if let Some(w) = &mut self.whitecaps {
            w.encode_copy(&mut enc, &self.ocean); // uw4-beyond
        }
        self.encode_pre_opaque(&mut enc, &cam);
        // uw4-beyond: composite into the supersampled target, then average down.
        match self.supersample.take() {
            Some(ss) => {
                self.encode_scene_passes(&mut enc, &cam, ss.target_view(), None);
                ss.resolve_with_timestamp(&mut enc, swap_view, end_timestamp);
                self.supersample = Some(ss);
            }
            None => self.encode_scene_passes(&mut enc, &cam, swap_view, end_timestamp),
        }
        self.queue.submit([enc.finish()]);
        if let Some(w) = &mut self.whitecaps {
            w.after_submit(); // uw4-beyond
        }
        self.query.notify_submitted();
    }

    /// The CPU half of `renderFrame` between the clock and the camera: water
    /// query readback, buoyancy, jet ski, wake, `terrain.syncFloaters`, the
    /// track camera and `clampCamera`. GPU-free apart from the non-blocking
    /// readback poll.
    pub fn step_world(&mut self, dt: f64) {
        // Pull latest non-blocking GPU water query results (1-2 frames behind, 0 stalls)
        let _ = self.device.poll(wgpu::PollType::Poll);
        self.query.poll();
        if self.view.inland {
            self.cam_water = 0.0;
        } else if self.query.result_count > 0 && self.query.result_tag == self.floaters.layout {
            self.cam_water = self.query.result[0] as f64;
        }
        self.floaters.ingest(self.query.result(), 1);
        self.floaters.step(dt);
        if self.pilot
            && let Some(b) = self.floaters.pilot_body()
            && let Some(p) = b.pilot.as_deref()
        {
            // uw5-surf: the live build passes `pilot.body` as the hull.
            let hull = self.quality.build.is_live().then_some(crate::water::water_shared::HullWater { samples: &b.desc.samples, water: &b.water, vel_y: b.vel[1] });
            self.wake.update_hull(self.elapsed, b.pos, &b.matrix, p.water_speed, p.contact, p.throttle, hull);
        }
        let aspect = self.width as f64 / self.height.max(1) as f64;
        let cam = CameraState::look_at(self.pose.eye, self.pose.target, CameraState::FOV_Y, aspect, CameraState::NEAR, CameraState::FAR);
        {
            let info = FrameInfo { bodies: &self.floaters.bodies, elapsed: self.elapsed, dt, cam: &cam, sun_dir: self.sky.sun_dir, view: &self.view };
            for s in &mut self.scenes {
                s.update(&info);
            }
        }
        if self.tracking {
            self.follow_track();
        }
        self.clamp_camera();
    }

    /// 1. `uw_pre_shadow`: fused ocean FFT + mips, coastal memory.
    fn encode_pre_shadow(
        &mut self,
        enc: &mut wgpu::CommandEncoder,
        cam: &CameraState,
        timestamps: Option<(&wgpu::QuerySet, u32)>,
    ) {
        let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("uw_pre_shadow"),
            timestamp_writes: timestamps.map(|(queries, first)| wgpu::ComputePassTimestampWrites {
                query_set: queries,
                beginning_of_pass_write_index: Some(first),
                end_of_pass_write_index: None,
            }),
        });
        self.ocean.encode(&mut cp, self.frame_dt as f32);
        if !self.view.inland {
            let cc = CoastalCamera { eye: cam.eye, view_proj_reversed_z: cam.view_proj_reversed_z };
            self.coast_memory.encode(&mut cp, self.elapsed, Some(&cc));
            self.query.encode_dispatch(&mut cp, self.ocean.parity());
            // uw5-surf: live surface.updateCurl(cp, _activeCam.eye, _activeCam.forward, elapsed).
            self.surface.update_curl(&mut cp, self.ocean.parity(), cam.eye, cam.forward, self.elapsed, self.surface_params.shore_wave);
        } else if let Some(c) = &mut self.surface.curl {
            c.active = false; // uw5-surf: the gorge skips updateCurl; the stale sheet stays hidden
            c.sheet.enabled = false;
        }
        if let Some(c) = &self.surface.curl {
            self.spray.sync_sheet(c.sheet.enabled, c.sheet.first, c.sheet.end);
        }
        drop(cp);
        if !self.view.inland {
            self.query.encode_copy(enc);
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
        let bodies: Vec<ShadowBody> = self.floaters.bodies.iter().map(|b| ShadowBody { pos: b.pos.map(|v| v as f32), radius: b.radius as f32 }).collect();
        {
            let scenes = &mut self.scenes;
            self.shadows.encode_floater_shadow(enc, &bodies, self.sky.sun_dir, |pass, buf| scenes.iter_mut().for_each(|s| s.draw_floaters_shadow(pass, buf)));
        }
        // Clip receivers to the depths sampled by each caustic target.
        let planes = extract_frustum_planes_rz(&cam.view_proj_reversed_z);
        for s in &mut self.scenes {
            s.sync_visibility(&self.floaters.bodies, self.elapsed);
        }
        let mask = if inland { BOTH } else { self.scenes.iter().find_map(|s| s.caustics_mask(&planes, self.frame_near_surface)).unwrap_or(BOTH) };
        self.caustics.encode_render(enc, self.sky.sun_dir, mask);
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
        let elapsed = self.elapsed;
        let scenes = RefCell::new(&mut self.scenes);
        let visible = |planes: &[f32; 24]| scenes.borrow_mut().iter_mut().any(|s| s.reflects(planes));
        self.reflection.encode_render(
            enc,
            &rc,
            enabled,
            |pass, cam_buf, vp, sea_clip, refl_view_proj| {
                // reflEye is written by encodeRender before the draw: the mirrored eye.
                let eye = [rc.eye[0], -rc.eye[1], rc.eye[2]];
                let ctx = ReflectionDraw { cam_buf, view_proj: vp, refl_view_proj, elapsed, height: refl_height, sea_clip, eye };
                scenes.borrow_mut().iter_mut().for_each(|s| s.draw_reflection(pass, &ctx));
            },
            if inland { None } else { Some(&visible) },
        );
        // The queue sees this write before the one shared command buffer is submitted.
        self.pack_shared_uniforms(cam);
        // 1 shared compute pass for caustics + planar reflection mipmaps
        if self.caustics.needs_mipgen != 0 || self.reflection.needs_mips() {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("uw-mips"), timestamp_writes: None });
            self.caustics.encode_mips(&mut cp);
            self.reflection.encode_mips(&mut cp);
        }
    }

    /// `packSharedUniforms(cam)` + `wake.pack(f)` + upload.
    pub fn pack_shared_uniforms(&mut self, cam: &CameraState) {
        let grid = self.surface.get_grid_params(cam.eye[1] as f32);
        let caustic = self.scenes.iter().find_map(|s| s.caustic_strength()).unwrap_or(1.0);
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
            spray: self.spray.params,
            underwater: self.underwater.params,
            full_submerged_depth: if self.frame_full_submerged { (self.cam_water - cam.eye[1]) as f32 } else { 0.0 },
            frame_mod64: self.underwater.frame_mod64 as f32,
            near_surface: self.frame_near_surface,
            impacts: self.floaters.shared_impacts(),
            impact_time: self.floaters.time,
        };
        self.frame_has_impacts = pack_shared_uniforms(&mut self.slab, &inputs);
        self.wake.pack(&mut self.slab);
        self.surface.no_wake = !self.wake.active;
        self.queue.write_buffer(&self.shared_buf, 0, bytemuck::cast_slice(&self.slab[..]));
        if self.quality.build.is_live() {
            // uw5-surf: live `wake.pack` also writes `jetWater`.
            self.wake.pack_water(&mut self.slab_jet_water);
            self.queue.write_buffer(&self.shared_buf, WATER_SHARED_BYTES as u64, bytemuck::cast_slice(&self.slab_jet_water[..]));
        }
    }

    /// 3-6: Gelatin's opaque / depth resolve / transparent / post passes.
    fn encode_scene_passes(
        &mut self,
        enc: &mut wgpu::CommandEncoder,
        cam: &CameraState,
        swap_view: &wgpu::TextureView,
        end_timestamp: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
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
        if !self.view.inland && let Some(ocean) = &mut self.neptune_ocean {
            ocean.draw(&self.device, &self.queue, enc, t, cam, &self.sky, self.ocean.params, self.elapsed, self.frame_dt);
        }
        // The transparent pass writes depth: 1x copy rt.od -> rt.td (MSAA), or rt.d itself (1x).
        let trans_depth = if msaa > 1 {
            enc.copy_texture_to_texture(t.resolved_depth.as_image_copy(), t.trans_depth.as_image_copy(), size);
            &t.trans_depth_view
        } else {
            &t.depth_view
        };
        let visible_falls = if self.view.inland {
            let planes = extract_frustum_planes_rz(&cam.view_proj_reversed_z);
            Some((planes, crate::engine::frustum::aabb_in_frustum(
                &planes, -12.0, -1.0, -14.0, 12.0, 24.0, 14.0,
            )))
        } else {
            None
        };
        {
            let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("hdr-transparent"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &t.hdr_view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store } })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: trans_depth, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Discard }), stencil_ops: None }),
                ..Default::default()
            });
            if let Some((planes, falls_in_frame)) = &visible_falls {
                // uw4-river: river.draw(pass, opaqueColor, resolvedDepth, reflection, _mainPlanes);
                // if (aabbInFrustum(_mainPlanes, -12, -1, -14, 12, 24, 14)) falls.draw(pass);
                if let Some(river) = &mut self.river {
                    river.draw(&mut p, &t.opaque_color_view, &t.resolved_depth_view, self.reflection.color_view(), Some(planes));
                    if let (Some(falls), Some(g)) = (&self.falls, river.frame_group())
                        && *falls_in_frame
                    {
                        falls.draw(&mut p, g);
                    }
                }
            } else {
                if self.neptune_ocean.is_none() {
                    // underFlags.w gates sampling. Keep the previous binding through dive and frustum transitions.
                    self.surface.refl_depth = self.reflection.depth_view.clone(); // uw4-live: reflection.depthView
                    self.surface.draw(&mut p, self.ocean.parity(), &t.opaque_color_view, &t.resolved_depth_view, self.reflection.color_view(), Some(cam.forward), cam.fov_y, cam.aspect);
                }
                let eye = cam.eye.map(|v| v as f32);
                self.spray.draw(&mut p, &t.resolved_depth_view, self.ocean.parity(), Some(eye), Some(&cam.view_proj_reversed_z), self.frame_has_impacts, self.wake.spraying);
                self.snow.draw(&mut p);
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
        if let (Some((_, falls_in_frame)), Some(falls)) = (visible_falls, &mut self.neptune_falls) {
            falls.encode_step(&self.queue, enc, self.frame_dt as f32);
            if falls_in_frame {
                falls.encode_draw(
                    &self.device,
                    &self.queue,
                    enc,
                    crate::water::neptune_falls::FallsFrame {
                        camera: cam,
                        sun_direction: self.sky.sun_dir,
                        elapsed_s: self.elapsed as f32,
                        width: t.width,
                        height: t.height,
                        opaque_color: &t.opaque_color_view,
                        reverse_depth: &t.resolved_depth_view,
                        hdr: &t.hdr_view,
                    },
                );
            }
        }
        // uw_post_compute: underwater lens + shafts, metering, auto exposure, bloom.
        self.post.encode_compute(enc, &t.hdr_view, &t.resolved_depth_view, self.frame_dt as f32, self.frame_near_surface, self.frame_full_submerged, &mut self.underwater, self.ocean.current_disp_view());
        // uw_post_comp: composite directly to the swap chain.
        let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("uw_post_comp"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: swap_view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })],
            timestamp_writes: end_timestamp,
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

pub(super) fn capture_target(frame: &Frame) -> wgpu::Texture {
    let (w, h) = frame.output_size();
    frame.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("uw-capture-target"),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: frame.swap_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

pub(super) fn capture_pixels(frame: &Frame, tex: &wgpu::Texture) -> Vec<u8> {
    let mut pixels = read_rgba8(&frame.device, &frame.queue, tex);
    if frame.swap_format == wgpu::TextureFormat::Bgra8Unorm {
        pixels.chunks_exact_mut(4).for_each(|p| p.swap(0, 2));
    }
    pixels
}

/// Offscreen capture of the last fixed-step frame.
pub fn capture_view(frame: &mut Frame, view: &str, frames: u32) -> Option<Vec<u8>> {
    let tex = capture_target(frame);
    let v = tex.create_view(&Default::default());
    if !frame.select_view(view, false) {
        return None;
    }
    frame.render_frame(0.0, &v);
    for _ in 1..frames.max(1) {
        frame.render_frame(1.0 / 60.0, &v);
    }
    Some(capture_pixels(frame, &tex))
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
