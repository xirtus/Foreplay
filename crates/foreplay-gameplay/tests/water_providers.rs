// SPDX-License-Identifier: MPL-2.0
#![cfg(feature = "neptune")]

use bevy_math::{Vec2, Vec3};
use foreplay_gameplay::neptune_water::{NeptuneWater, OceanCascade6, SampleFluidSurface};
use foreplay_gameplay::testworld::{Pool, TestWorld};
use foreplay_gameplay::water::{AnalyticOcean, WaterProvider, WaterWorld};
use foreplay_gameplay::{Avatar, AvatarInput, AvatarMode, SIM_DT, SeaState, WorldQuery};

fn swim_trace(world: &dyn WorldQuery) -> Vec<f32> {
    let mut avatar = Avatar::new(Vec3::new(3.0, -0.5, -60.0), 0.0);
    avatar.mode = AvatarMode::Air;
    avatar.grounded = false;
    let mut samples = Vec::new();
    for tick in 0..360 {
        let time = tick as f32 * SIM_DT;
        avatar.step_120hz(&AvatarInput::default(), world, time);
        let water = world
            .water(avatar.pos.x, avatar.pos.z, time)
            .expect("offshore water");
        assert!(water.height.is_finite() && water.flow.is_finite());
        assert!((water.normal.length() - 1.0).abs() < 1e-4);
        samples.push(water.height);
    }
    assert_eq!(avatar.mode, AvatarMode::Swim);
    assert!((avatar.pos.y + 1.3 - samples[359]).abs() < 0.6);
    samples
}

#[test]
fn same_gameplay_accepts_either_water_provider() {
    let mut beach = TestWorld::with_ground(|_, z| 0.1 * z);
    beach.pools.push(Pool {
        min: Vec2::new(10.0, -5.0),
        max: Vec2::new(14.0, -2.0),
        level: 0.8,
        flow: Vec2::X,
    });
    let analytic = AnalyticOcean {
        sea_level: 0.0,
        swell: SeaState::new(8.5, 2.35, 1.0),
    };
    let neptune = OceanCascade6::calm_coastal(0.0);

    let providers: [&dyn WaterProvider; 2] = [&analytic, &neptune];
    let traces = providers.map(|provider| {
        let world = WaterWorld::new(&beach, provider);
        assert!(world.water(0.0, 10.0, 0.0).is_none(), "dry shore");
        assert!(
            world.water_at(Vec3::new(0.0, -8.0, -60.0), 0.0).is_none(),
            "the overlay stays above the bed"
        );
        let pool = world.water(12.0, -3.0, 0.0).expect("authored pool");
        assert_eq!((pool.height, pool.flow), (0.8, Vec2::X));
        let trace = swim_trace(&world);
        assert_eq!(trace, swim_trace(&world), "repeatable at fixed ticks");
        trace
    });
    assert_ne!(traces[0], traces[1], "the swap changes the sampled surface");
    let legacy: NeptuneWater<'_, dyn WorldQuery, dyn SampleFluidSurface> =
        NeptuneWater::new(&beach, &neptune);
    assert_eq!(traces[1], swim_trace(&legacy));
}
