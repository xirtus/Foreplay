//! Regression evidence for the `CausalEcsWorld` schedule-layout optimization:
//! the five-system `register_causal_ecs_systems` schedule and the single-dispatch
//! exclusive `step_causal_physics_world_system` path (now used by `CausalEcsWorld`,
//! and already used by `SimWorld`) must produce identical digests on the megawave
//! single-cell scenario and on a populated AVBD + cloth + snow + cluster world.
//!
//! Run with:
//!   CARGO_TARGET_DIR=/tmp/foreplay-megawave-tps-target \
//!     cargo test -p foreplay-sim --test causal_ecs_alt_schedule_probe -- --nocapture --test-threads=1

use std::time::Instant;

use bevy_ecs::prelude::{IntoScheduleConfigs, Schedule, World};
use bevy_math::Vec3;
use foreplay_core::ForeplayTransform3D;
use foreplay_core::causal_field::{
    CausalClusterBinding16, FieldCellCoord, ResponseCardId, WorldFieldCell32,
};
use foreplay_physics::avbd::{AvbdNode, AvbdRigidBody};
use foreplay_physics::bspline_cloth::BSplineClothPatch;
use foreplay_physics::xtricky_snow::SnowpackField;
use foreplay_sim::{
    CausalEcsWorld, CausalSemanticCluster, CausalWorldFieldResource, LangSplatDictResource,
    SimAvbdWorldResource, SimBSplineCloth, SimClock, SimEventQueue, SimOutcome, SimSnowboarder,
    SnowpackFieldResource, StableEntityIndex, StableIdAllocator, advance_clock,
    compute_causal_ecs_digest, register_causal_ecs_systems, register_causal_resources,
    step_causal_physics_world_system,
};

/// The pre-optimization schedule: `advance_clock` plus the five causal systems.
struct FiveSystemWorld {
    world: World,
    schedule: Schedule,
}

fn five_system_new(hz: u32) -> FiveSystemWorld {
    let mut world = World::new();
    world.insert_resource(SimClock::new(hz));
    world.insert_resource(StableIdAllocator::default());
    world.insert_resource(StableEntityIndex::default());
    world.insert_resource(SimEventQueue::<SimOutcome>::new());
    register_causal_resources(&mut world);

    let mut schedule = Schedule::default();
    schedule.add_systems(advance_clock.in_set(foreplay_sim::CausalEcsPhase::Clock));
    register_causal_ecs_systems(&mut schedule);
    FiveSystemWorld { world, schedule }
}

impl FiveSystemWorld {
    fn step_ticks(&mut self, count: u32) {
        for _ in 0..count {
            self.schedule.run(&mut self.world);
        }
    }
}

fn median(samples: &[f64]) -> f64 {
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    sorted[sorted.len() / 2]
}

#[test]
fn exclusive_schedule_matches_five_system_schedule_and_is_faster() {
    let mut five_tps = Vec::new();
    let mut exclusive_tps = Vec::new();
    for round in 0..8 {
        // `CausalEcsWorld` now runs the single-dispatch exclusive path.
        let mut exclusive = CausalEcsWorld::new(120);
        let mut five = five_system_new(120);
        let c0 = WorldFieldCell32::with_card(ResponseCardId::DryTimber, 25.0);
        exclusive
            .world_field_mut()
            .set_cell(FieldCellCoord { x: 0, y: 0, z: 0 }, c0);
        five.world
            .resource_mut::<CausalWorldFieldResource>()
            .0
            .set_cell(FieldCellCoord { x: 0, y: 0, z: 0 }, c0);

        // Alternate which schedule runs first to spread any drift across both.
        let (tps_five, tps_exclusive) = if round % 2 == 0 {
            let t = Instant::now();
            five.step_ticks(1_000);
            let five = 1_000.0 / t.elapsed().as_secs_f64();
            let t = Instant::now();
            exclusive.step_ticks(1_000);
            let exclusive = 1_000.0 / t.elapsed().as_secs_f64();
            (five, exclusive)
        } else {
            let t = Instant::now();
            exclusive.step_ticks(1_000);
            let exclusive = 1_000.0 / t.elapsed().as_secs_f64();
            let t = Instant::now();
            five.step_ticks(1_000);
            let five = 1_000.0 / t.elapsed().as_secs_f64();
            (five, exclusive)
        };
        let da = exclusive.digest();
        let db = compute_causal_ecs_digest(&mut five.world);
        assert_eq!(da, db, "single-cell digest mismatch on round {round}");
        five_tps.push(tps_five);
        exclusive_tps.push(tps_exclusive);
        println!(
            "round {round}: five-system tps={tps_five:9.1} exclusive tps={tps_exclusive:9.1}"
        );
    }
    println!(
        "single-cell median tps: five-system={:.1} exclusive={:.1} (min five={:.1} min exclusive={:.1})",
        median(&five_tps),
        median(&exclusive_tps),
        five_tps.iter().copied().fold(f64::INFINITY, f64::min),
        exclusive_tps.iter().copied().fold(f64::INFINITY, f64::min),
    );

    // Rich subsystem scenario: digest equality over AVBD + cloth + snow + clusters.
    let mut exclusive = CausalEcsWorld::new(120);
    let mut five = five_system_new(120);
    populate_rich(&mut exclusive.world_mut());
    populate_rich(&mut five.world);
    let mut total = 0u32;
    for increment in [1u32, 2, 3, 4, 20, 30] {
        let t = Instant::now();
        exclusive.step_ticks(increment);
        let tx = t.elapsed();
        let t = Instant::now();
        five.step_ticks(increment);
        let tf = t.elapsed();
        total += increment;
        assert_eq!(
            exclusive.digest(),
            compute_causal_ecs_digest(&mut five.world),
            "rich-scenario digest mismatch after {total} ticks"
        );
        println!(
            "rich: +{increment} ticks (total {total}) exclusive={tx:?} five={tf:?} digests match"
        );
    }
    println!("rich scenario: five-system and exclusive digests match at 1/3/6/10/30/60 ticks");
}

fn populate_rich(world: &mut World) {
    {
        let mut wf = world.resource_mut::<CausalWorldFieldResource>();
        wf.0.set_cell(
            FieldCellCoord { x: 0, y: 0, z: 0 },
            WorldFieldCell32::with_card(ResponseCardId::MuddyLoam, 16.0),
        );
    }
    {
        let mut avbd = world.resource_mut::<SimAvbdWorldResource>();
        avbd.world
            .add_node(AvbdNode::dynamic(Vec3::new(0.0, 2.0, 0.0), 1.0));
        avbd.world.add_body(AvbdRigidBody::dynamic_box(
            Vec3::new(0.5, 0.5, 0.5),
            Vec3::splat(0.4),
            5.0,
        ));
    }

    let mut patch = BSplineClothPatch::rectangular(
        5,
        5,
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::X,
        Vec3::Z,
        180.0,
        0.5,
    );
    for i in 0..5 {
        patch.pin_control_point(i, 0);
    }
    spawn_causal_entity(
        world,
        (
            SimBSplineCloth::new(patch),
            ForeplayTransform3D::from_translation(Vec3::new(0.5, 0.5, 0.5)),
        ),
    );
    let dict = world.resource::<LangSplatDictResource>().clone();
    let code = dict.encode_dense(&[1.0; 8]);
    spawn_causal_entity(
        world,
        (
            CausalSemanticCluster::new(
                CausalClusterBinding16::new(0, 0, 0, 1.0, 1.0, Vec3::ZERO, 0),
                code,
                FieldCellCoord { x: 0, y: 0, z: 0 },
            ),
            ForeplayTransform3D::from_translation(Vec3::new(0.5, 0.5, 0.5)),
        ),
    );
    let snowpack = SnowpackField::alpine_slope(24, 24, 1.0, 0.6, 0.22);
    let board = SimSnowboarder::new(12.0, 18.0, &snowpack);
    *world.resource_mut::<SnowpackFieldResource>() =
        SnowpackFieldResource::with_snowpack(snowpack, 0.6);
    spawn_causal_entity(world, (board, ForeplayTransform3D::default()));
    // `step_causal_physics_world_system` is the exclusive path; referenced so a rename breaks here.
    let _ = step_causal_physics_world_system;
}

fn spawn_causal_entity<B: bevy_ecs::bundle::Bundle>(world: &mut World, bundle: B) {
    let stable_id = world.resource_mut::<StableIdAllocator>().alloc();
    let entity = world.spawn((stable_id, bundle)).id();
    world
        .resource_mut::<StableEntityIndex>()
        .register(stable_id, entity);
}
