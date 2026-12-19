//! The whole Ultra Water island as one [`OpaqueScene`], in `src/main.js`
//! setup order (Ultra Water, MIT, (c) 2026 Humpalumps):
//!
//! `new TerrainSystem(...)` (terrain, groves, pebbles, wrack, intertidal,
//! reef, pier, rocks, floater meshes; publishes `shore.rockField`), then
//! `createShoal(...)`, `new WaterVisibility(terrain)` and the live build's
//! gulls (`scripts/island/gulls.mjs`, injected into main.js after the sky).
//!
//! Per frame it carries main.js's call sites: `terrain.syncFloaters`,
//! `waterVisibility.sync` + `gulls.sample`, `waterVisibility.caustics`,
//! `reflectCoast` (`gulls.mirror.select || waterVisibility.reflects`),
//! `terrain.drawReflection` + `gulls.mirror.draw`, and in the opaque pass
//! `terrain.drawMain`, `gulls.main.select/draw`, `shoal.draw`.

use crate::app::frame::{FrameInfo, MainDraw, OpaqueScene, ReflectionDraw, RiverValley, SceneContext};
use crate::engine::frustum::extract_frustum_planes_rz;
use crate::scene::floaters::{FloaterBody, HeightField};
use crate::scene::gulls::Gulls;
use crate::scene::shoal::Shoal;
use crate::scene::terrain::headwaters::channel;
use crate::scene::terrain::{FloaterBodyRef, TerrainInputs, TerrainSystem};
use crate::scene::water_visibility::{body_water_bounds, WaterVisibility};
use crate::water::coastal_memory::Footprint;

/// Terrain + shoal + gulls + water visibility.
pub struct IslandScene {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pub terrain: TerrainSystem,
    pub shoal: Shoal,
    pub gulls: Gulls,
    pub visibility: WaterVisibility,
}

impl IslandScene {
    /// main.js: `new TerrainSystem(device, sharedBuf, shore, sky, caustics,
    /// shadows, samplers, quality.msaa, tex.sand, tex.strata, tex.shingle)`,
    /// `createShoal(device, sharedBuf, quality.msaa, caustics, samplers)`,
    /// `createGulls(device, sharedBuf, sky, samplers, ...)`,
    /// `new WaterVisibility(terrain)`.
    pub fn new(ctx: &mut SceneContext<'_>) -> Self {
        let gulls = Gulls::new(ctx.device, ctx.queue, ctx.shared_buf, &ctx.sky.cube, &ctx.sky.irr_cube, ctx.samplers);
        let terrain = TerrainSystem::new(
            ctx.device,
            ctx.queue,
            TerrainInputs {
                shared_buf: ctx.shared_buf,
                shore: ctx.shore,
                sky_cube: &ctx.sky.cube,
                sky_irr_cube: &ctx.sky.irr_cube,
                sky_pref_cube: &ctx.sky.pref_cube,
                caustics_near: ctx.caustics_near,
                caustics_deep: ctx.caustics_deep,
                sun_depth: &ctx.shadows.sun_depth_view,
                float_depth: &ctx.shadows.float_depth_view,
                sun_cam_buf: &ctx.shadows.sun_cam_buf,
                float_cam_buf: &ctx.shadows.float_cam_buf,
                samplers: ctx.samplers,
                msaa: ctx.msaa,
                sand: &ctx.textures.sand,
                strata: &ctx.textures.strata,
                shingle: &ctx.textures.shingle,
                build: ctx.build, // uw4-live
                sand_array: ctx.textures.sand_array.as_ref(), // uw5-canopy
            },
        );
        // uw4-live: the live build passes `shadows` and adds the reef species and squid.
        let shoal = Shoal::with_build(ctx.device, ctx.queue, ctx.shared_buf, ctx.msaa, ctx.caustics_near, ctx.caustics_deep, ctx.samplers, ctx.build, Some((&ctx.shadows.sun_depth_view, &ctx.shadows.float_depth_view)));
        let visibility = WaterVisibility::new(&terrain);
        Self { device: ctx.device.clone(), queue: ctx.queue.clone(), terrain, shoal, gulls, visibility }
    }

    /// The scene list the `ultra_water` binary registers by default.
    pub fn build(ctx: &mut SceneContext<'_>) -> Vec<Box<dyn OpaqueScene>> {
        vec![Box::new(Self::new(ctx))]
    }
}

impl OpaqueScene for IslandScene {
    fn set_inland(&mut self, inland: bool) {
        self.terrain.set_inland(&self.device, &self.queue, inland);
    }

    fn height_at(&self, x: f64, z: f64) -> Option<f64> {
        Some(self.terrain.height_at(x, z))
    }

    /// `clampCamera()`: inland, stay 1.3 m above the upper river and 0.8 m
    /// above the gorge floor; on the coast 0.8 m above `terrain.heightAt`.
    fn camera_floor(&self, x: f64, z: f64) -> Option<f64> {
        if self.terrain.inland
            && let Some(valley) = &self.terrain.valley
        {
            let water = if z < 0.0 { channel(-z).level } else { 0.0 };
            return Some((water + 1.3).max(valley.height.height_at(x, z) + 0.8));
        }
        Some(self.terrain.height_at(x, z) + 0.8)
    }

    fn height_field(&self) -> Option<Box<dyn HeightField>> {
        Some(Box::new(self.terrain.height.clone()))
    }

    fn caustic_strength(&self) -> Option<f32> {
        Some(self.terrain.caustic_strength as f32)
    }

    fn neptune_ray_meshes(&self) -> Vec<crate::app::neptune_ocean::RayMesh<'_>> {
        use crate::app::neptune_ocean::RayMesh;
        let (positions, indices) = self.terrain.height.ray_geometry();
        let pier = crate::scene::terrain::pier::build_pier(&|x, z| self.terrain.height.height_at(x, z), false);
        vec![
            RayMesh { positions: positions.into(), indices: indices.into(), albedo: [0.25, 0.22, 0.15, 1.0] },
            RayMesh { positions: pier.positions.into(), indices: pier.indices.into(), albedo: [0.28, 0.19, 0.10, 1.0] },
        ]
    }

    fn shore_rocks(&self) -> Vec<Footprint> {
        self.terrain.shore_rocks.iter().map(|r| Footprint { x: r.x, z: r.z, r: r.r }).collect()
    }

    fn set_track_bounds(&mut self, bounds: Option<[f64; 4]>) {
        self.terrain.set_track_bounds(bounds);
    }

    /// `terrain.syncFloaters(floaters.bodies)`. Upstream the terrain keeps the
    /// bodies by reference and reads `waterBounds` (written by
    /// `waterVisibility.sync` later in the frame, from the same transforms).
    fn update(&mut self, info: &FrameInfo<'_>) {
        let refs: Vec<FloaterBodyRef> = info.bodies.iter().map(|b| FloaterBodyRef { kind: b.kind, matrix: b.matrix, water_bounds: Some(body_water_bounds(b)) }).collect();
        self.terrain.sync_floaters(&self.queue, &refs);
    }

    fn draw_static_shadow(&mut self, pass: &mut wgpu::RenderPass<'_>, _sun_cam_buf: &wgpu::Buffer) {
        self.terrain.draw_static_shadow(pass);
    }

    fn draw_floaters_shadow(&mut self, pass: &mut wgpu::RenderPass<'_>, _float_cam_buf: &wgpu::Buffer) {
        self.terrain.draw_floaters_shadow(pass);
    }

    fn sync_visibility(&mut self, bodies: &[FloaterBody], elapsed: f64) {
        self.visibility.sync(bodies);
        if !self.terrain.inland {
            self.gulls.sample(elapsed);
        }
    }

    fn caustics_mask(&self, planes: &[f32; 24], shafts: bool) -> Option<u32> {
        Some(self.visibility.caustics(planes, shafts))
    }

    /// `reflectCoast(planes)`.
    fn reflects(&mut self, planes: &[f32; 24]) -> bool {
        self.gulls.select(true, planes, false) || self.visibility.reflects(planes)
    }

    fn draw_reflection(&mut self, pass: &mut wgpu::RenderPass<'_>, ctx: &ReflectionDraw<'_>) {
        let eye = ctx.eye.map(|v| v as f64);
        self.terrain.draw_reflection(&self.device, pass, ctx.cam_buf, Some(&ctx.view_proj), ctx.height as f64, ctx.sea_clip, Some(eye));
        if !self.terrain.inland {
            self.gulls.draw(true, &self.queue, pass, ctx.refl_view_proj, eye, ctx.elapsed, 1);
        }
    }

    // uw4-river: `terrain.setInland(true)`'s valley for RiverSurface.
    fn river_valley(&self) -> Option<RiverValley<'_>> {
        let v = self.terrain.valley.as_ref()?;
        Some(RiverValley { height: &v.height, rocks: &v.rocks, headwaters: &v.headwaters })
    }

    fn draw_main(&mut self, pass: &mut wgpu::RenderPass<'_>, ctx: &MainDraw<'_>) {
        self.terrain.draw_main(&self.device, pass, ctx.msaa, Some(ctx.view_proj), ctx.height as f64, Some(ctx.eye), Some(ctx.mirror));
        if !self.terrain.inland {
            let planes = extract_frustum_planes_rz(ctx.view_proj);
            if self.gulls.select(false, &planes, false) {
                self.gulls.draw(false, &self.queue, pass, ctx.view_proj, ctx.eye, ctx.elapsed, ctx.msaa);
            }
            self.shoal.draw(&self.queue, pass, ctx.view_proj, ctx.eye, ctx.msaa, ctx.elapsed);
        }
    }
}
