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

use crate::water::{WaterProvider, WaterWorld};
use crate::{WaterSample, WorldQuery};
use bevy_math::{Vec2, Vec3};
pub use neptune::surface::{sample_water_over_bed, CoastalWaterSample, OceanCascade6, SampleFluidSurface, UnifiedFluidWorld};

/// A level with Neptune water added through the shared water adapter.
pub type NeptuneWater<'a, W, S> = WaterWorld<'a, W, S>;

impl<S: SampleFluidSurface + ?Sized> WaterProvider for S {
    fn sample(&self, x: f32, z: f32, time: f32, bed: f32) -> Option<WaterSample> {
        sample_water_over_bed(self, x, z, time, bed).as_ref().map(to_water_sample)
    }
}

impl<W: WorldQuery + ?Sized, S: SampleFluidSurface + ?Sized> WaterWorld<'_, W, S> {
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
