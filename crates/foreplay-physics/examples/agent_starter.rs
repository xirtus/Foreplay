// SPDX-License-Identifier: MPL-2.0
//! Headless starter contract for a new Foreplay game.
//!
//! Run with:
//! `cargo run --locked -p foreplay-physics --example agent_starter`
//!
//! This deliberately contains no renderer and no fake character. It wires one
//! `WorldQuery` to the shared causal field, lets a `SnowpackField` drive its
//! snow state, and moves the public `Avatar` rig at 120 Hz. A real game binds
//! its approved character asset and renderer to these authorities.

use bevy_math::{Vec2, Vec3};
use foreplay_core::causal_field::{ResponseEnv, WorldField};
use foreplay_gameplay::testworld::{CausalFieldWorld, Pool, TestWorld};
use foreplay_gameplay::{Avatar, AvatarInput, SIM_DT, WorldQuery};
use foreplay_physics::xtricky_snow::SnowpackField;

fn main() {
    // One surface authority. SnowpackField is a local producer for this tiny
    // world; a real game uses whichever owner its scene already declares.
    let mut snow = SnowpackField::new(32, 32, 0.5, 0.08);
    let mut base = TestWorld::with_ground(|_, _| 0.0);
    base.pools.push(Pool {
        min: Vec2::new(-3.0, 2.0),
        max: Vec2::new(3.0, 8.0),
        level: 0.35,
        flow: Vec2::new(0.0, 0.5),
    });

    let environment = ResponseEnv {
        ambient_temp_c: -3.0,
        humidity: 0.55,
        wind_speed_mps: 4.0,
        precip_rate: 0.002,
    };
    let mut world = CausalFieldWorld::new(base, WorldField::new(1.0));

    // The avatar and world query are the only movement seam. The backend is a
    // test helper here, not a suggested production implementation.
    let mut hero = Avatar::new(Vec3::new(0.0, 0.0, -6.0), 0.0);
    let input = AvatarInput {
        mv: Vec2::Y,
        sprint: true,
        ..Default::default()
    };
    let mut time_s = 0.0_f32;

    for tick in 0..360_u32 {
        // The field runs at 30 Hz in the starter; the avatar still steps at
        // 120 Hz. Advance the shared field once, then run the consumer that
        // reads it. Do not step either owner from rendering.
        if tick % 4 == 0 {
            snow.step_weather(
                4.0 * SIM_DT,
                0.0002,
                Vec2::new(0.4, 0.8),
                environment.ambient_temp_c,
            );
            let CausalFieldWorld { field, palette, .. } = &mut world;
            snow.sync_to_world_field(field, 0.10);
            field.step(4.0 * SIM_DT, palette, &environment);
        }
        hero.step_120hz(&input, &world, time_s);
        time_s += SIM_DT;
    }

    // A game's HUD/camera/audio would consume the same values.
    let water_depth = world
        .water(0.0, 5.0, time_s)
        .map(|water| (water.height - world.height(0.0, 5.0)).max(0.0));
    let snow_sample = snow.sample_snow(hero.pos.x, hero.pos.z);

    println!(
        "tick=360 rate={}Hz hero=({:.2},{:.2},{:.2}) mode={:?} digest={}",
        (1.0 / SIM_DT).round() as u32,
        hero.pos.x,
        hero.pos.y,
        hero.pos.z,
        hero.mode,
        hero.digest()
    );
    println!(
        "pool_depth={:.3}m local_snow={:.3}m compaction={:.2}",
        water_depth.unwrap_or(0.0),
        snow_sample.snow_depth_m,
        snow_sample.compaction
    );
}
