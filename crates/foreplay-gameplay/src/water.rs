// SPDX-License-Identifier: MPL-2.0
//! World composition for renderer-independent water samples.

use crate::{ContactPatch, Surface, SurfaceResponse, WaterSample, WorldQuery};
use bevy_math::{Vec2, Vec3};

mod analytic_ocean;
pub use analytic_ocean::AnalyticOcean;

/// Sample additional water over a level's terrain. Positions and bed elevation
/// are in Y-up metres. Time is simulation time in seconds, supplied by the caller.
pub trait WaterProvider {
    /// Return `None` for dry columns or positions outside this provider's domain.
    fn sample(&self, x: f32, z: f32, time: f32, bed: f32) -> Option<WaterSample>;
}

/// A world that fills otherwise dry columns with a selected water provider.
///
/// Level-authored water keeps priority. The underlying world remains the
/// authority for terrain, collisions, and its existing surface responses.
#[derive(Debug)]
pub struct WaterWorld<'a, W: ?Sized, P: ?Sized> {
    pub world: &'a W,
    pub water: &'a P,
}

impl<'a, W: WorldQuery + ?Sized, P: WaterProvider + ?Sized> WaterWorld<'a, W, P> {
    #[must_use]
    pub fn new(world: &'a W, water: &'a P) -> Self {
        Self { world, water }
    }

    fn additional_water_at(&self, p: Vec3, time: f32) -> Option<WaterSample> {
        let bed = self.world.height(p.x, p.z);
        // Preserve the clearance used by the original Neptune world adapter.
        if p.y < bed - 0.5 {
            return None;
        }
        self.water.sample(p.x, p.z, time, bed)
    }
}

impl<W: WorldQuery + ?Sized, P: WaterProvider + ?Sized> WorldQuery for WaterWorld<'_, W, P> {
    fn height(&self, x: f32, z: f32) -> f32 {
        self.world.height(x, z)
    }

    fn normal(&self, x: f32, z: f32) -> Vec3 {
        self.world.normal(x, z)
    }

    fn blocked(&self, p: Vec3, r: f32) -> bool {
        self.world.blocked(p, r)
    }

    fn push_out(&self, p: Vec3, r: f32) -> Vec2 {
        self.world.push_out(p, r)
    }

    fn blocked_span(&self, p: Vec3, r: f32, h: f32) -> bool {
        self.world.blocked_span(p, r, h)
    }

    fn push_out_span(&self, p: Vec3, r: f32, h: f32) -> Vec2 {
        self.world.push_out_span(p, r, h)
    }

    fn surface(&self, x: f32, z: f32) -> Surface {
        self.world.surface(x, z)
    }

    fn ground_below(&self, p: Vec3) -> f32 {
        self.world.ground_below(p)
    }

    fn water(&self, x: f32, z: f32, t: f32) -> Option<WaterSample> {
        self.world
            .water(x, z, t)
            .or_else(|| self.water.sample(x, z, t, self.world.height(x, z)))
    }

    fn water_at(&self, p: Vec3, t: f32) -> Option<WaterSample> {
        self.world
            .water_at(p, t)
            .or_else(|| self.additional_water_at(p, t))
    }

    fn surface_response(&self, patch: &ContactPatch, t: f32) -> SurfaceResponse {
        let p = patch.center;
        if self.world.water_at(p, t).is_none()
            && let Some(water) = self.additional_water_at(p, t)
        {
            return SurfaceResponse::from_legacy(self.surface(p.x, p.z), Some(water), patch);
        }
        self.world.surface_response(patch, t)
    }

    fn solid(&self, p: Vec3) -> bool {
        self.world.solid(p)
    }
}
