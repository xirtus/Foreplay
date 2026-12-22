//! Neptune water for any level.
//!
//! Wrap a level's [`WorldQuery`] in [`NeptuneWater`] with any Neptune fluid
//! sampler (`neptune::surface::UnifiedFluidWorld` = ocean + rivers + flux
//! basins, or a bare `OceanCascade6`) and every rig (swim, dive, wade, surf,
//! boats, cars fording, buoyancy) gets Neptune's water through the one seam
//! it already uses, `WorldQuery::water`. Uses Neptune's own
//! `sample_water_over_bed` with the level's terrain as the bed.
//!
//! Water the level already has (pools, a hand-made river) wins where it
//! exists, so wrapping never takes water away.

use crate::surface::{ContactPatch, SurfaceResponse};
use crate::{Surface, WaterSample, WorldQuery};
use bevy_math::{Vec2, Vec3};
pub use neptune::surface::{sample_water_over_bed, CoastalWaterSample, OceanCascade6, SampleFluidSurface, UnifiedFluidWorld};

/// A level with Neptune water added.
#[derive(Debug)]
pub struct NeptuneWater<'a, W: ?Sized, S: ?Sized> {
    pub world: &'a W,
    pub water: &'a S,
}

impl<'a, W: WorldQuery + ?Sized, S: SampleFluidSurface + ?Sized> NeptuneWater<'a, W, S> {
    #[must_use]
    pub fn new(world: &'a W, water: &'a S) -> Self {
        Self { world, water }
    }

    /// Neptune's own column sample over the level's terrain at (x, z).
    #[must_use]
    pub fn neptune_sample(&self, x: f32, z: f32, t: f32) -> Option<CoastalWaterSample> {
        sample_water_over_bed(self.water, x, z, t, self.world.height(x, z))
    }
}

/// Neptune's column sample as the rigs' [`WaterSample`].
#[must_use]
pub fn to_water_sample(s: &CoastalWaterSample) -> WaterSample {
    let n = Vec3::from_array(s.normal);
    WaterSample {
        height: s.surface_height,
        normal: n.try_normalize().unwrap_or(Vec3::Y),
        flow: Vec2::new(s.flow_velocity[0], s.flow_velocity[2]),
        breaking: s.breaking_intensity.clamp(0.0, 1.0),
    }
}

impl<W: WorldQuery + ?Sized, S: SampleFluidSurface + ?Sized> WorldQuery for NeptuneWater<'_, W, S> {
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
    fn water(&self, x: f32, z: f32, t: f32) -> Option<WaterSample> {
        self.world.water(x, z, t).or_else(|| self.neptune_sample(x, z, t).map(|s| to_water_sample(&s)))
    }
    fn ground_below(&self, p: Vec3) -> f32 {
        self.world.ground_below(p)
    }
    fn water_at(&self, p: Vec3, t: f32) -> Option<WaterSample> {
        self.world.water_at(p, t).or_else(|| {
            // dry spaces under the terrain (tunnels) stay dry
            if p.y < self.world.height(p.x, p.z) - 0.5 {
                return None;
            }
            self.neptune_sample(p.x, p.z, t).map(|s| to_water_sample(&s))
        })
    }
    fn surface_response(&self, patch: &ContactPatch, t: f32) -> SurfaceResponse {
        if self.world.water_at(patch.center, t).is_none() {
            if let Some(w) = self.water_at(patch.center, t) {
                return SurfaceResponse::from_legacy(self.surface(patch.center.x, patch.center.z), Some(w), patch);
            }
        }
        self.world.surface_response(patch, t)
    }
    fn solid(&self, p: Vec3) -> bool {
        self.world.solid(p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::avatar::{Avatar, AvatarInput};
    use crate::testworld::TestWorld;
    use crate::{AvatarMode, SIM_DT};

    #[test]
    fn flat_neptune_sea_over_a_sloping_beach() {
        // beach rising out of the sea: z < 0 under water
        let land = TestWorld::with_ground(|_, z| 0.08 * z - 0.0);
        let sea = OceanCascade6::flat(0.0);
        let w = NeptuneWater::new(&land, &sea);
        assert!(w.water(0.0, 10.0, 0.0).is_none(), "dry beach");
        let s = w.water(0.0, -30.0, 0.0).expect("sea offshore");
        assert!(s.height.abs() < 1e-3 && (s.normal - Vec3::Y).length() < 1e-3);
    }

    #[test]
    fn hero_swims_in_neptune_ocean_and_waves_move_the_surface() {
        let land = TestWorld::with_ground(|_, _| -6.0);
        let sea = OceanCascade6::calm_coastal(0.0);
        let w = NeptuneWater::new(&land, &sea);
        let a = w.water(3.0, 4.0, 0.0).unwrap().height;
        let b = w.water(3.0, 4.0, 2.5).unwrap().height;
        assert!((a - b).abs() > 1e-3, "swell moves: {a} vs {b}");
        let mut hero = Avatar::new(Vec3::new(0.0, -0.5, 0.0), 0.0);
        hero.mode = AvatarMode::Air;
        hero.grounded = false;
        let mut t = 0.0;
        for _ in 0..(3 * 120) {
            hero.step_120hz(&AvatarInput::default(), &w, t);
            t += SIM_DT;
        }
        assert_eq!(hero.mode, AvatarMode::Swim, "{:?}", hero.pos);
        let surface = w.water(hero.pos.x, hero.pos.z, t).unwrap().height;
        assert!((hero.pos.y + 1.3 - surface).abs() < 0.6, "floats at the surface: feet {} surface {surface}", hero.pos.y);
    }
}
