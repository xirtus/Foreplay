// SPDX-License-Identifier: MPL-2.0
//! Release benchmark and bit-exact determinism regression check for
//! `step_causal_physics_world_system` resource-borrowing and query overhead.
//!
//! Run with:
//!   unset CARGO_TARGET_DIR
//!   cargo test --release -p foreplay-sim --test causal_ecs_resource_scope_bench -- --nocapture --test-threads=1

use std::hint::black_box;
use std::time::Instant;

use bevy_ecs::change_detection::DetectChanges;
use bevy_math::Vec3;
use foreplay_core::ForeplayTransform3D;
use foreplay_core::causal_field::{
    ActiveTier, CausalClusterBinding16, FieldCellCoord, GaussianWaterDeposit, PhysTalkCommand,
    ResponseCardId, WorldFieldCell32,
};
use foreplay_physics::avbd::{AvbdNode, AvbdRigidBody};
use foreplay_physics::bspline_cloth::BSplineClothPatch;
use foreplay_physics::xtricky_snow::SnowpackField;
use foreplay_sim::causal_ecs::{CausalWaterTransfers, ScheduledWaterTransfer, WaterTransferKey};
use foreplay_sim::{
    CausalEcsWorld, CausalSemanticCluster, CausalWorldFieldResource, LangSplatDictResource,
    ResponsePaletteResource, SimAvbdWorldResource, SimBSplineCloth, SimEventQueue, SimSnowboarder,
    SnowpackFieldResource,
};

const TICKS: u32 = 10_000;
const WARMUP_TICKS: u32 = 100;
const SAMPLES: usize = 3;

// Bit-exact FNV-1a digests captured BEFORE refactoring `step_causal_physics_world_system`.
const EXPECTED_SINGLE_DIGEST: u64 = 0xe112_5a57_7d13_021d;
const EXPECTED_CHURN_DIGEST: u64 = 0x58d7_0cc1_9652_275d;
const EXPECTED_RICH_DIGEST: u64 = 0x066e_e6e8_6bac_58ff;

fn median_ms(samples: &[f64]) -> f64 {
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    sorted[sorted.len() / 2]
}

fn build_single_cell_world() -> CausalEcsWorld {
    let mut ecs = CausalEcsWorld::new(120);
    let mut cell = WorldFieldCell32::with_card(ResponseCardId::DryTimber, 25.0);
    cell.set_active_tier(ActiveTier::Hz30);
    ecs.world_field_mut()
        .set_cell(FieldCellCoord { x: 0, y: 0, z: 0 }, cell);
    ecs
}

fn build_rich_causal_world(snow_dim: usize) -> CausalEcsWorld {
    let mut ecs = CausalEcsWorld::new(120);
    {
        let wf = ecs.world_field_mut();
        for x in 0..4 {
            for z in 0..4 {
                let mut cell = if (x + z) % 3 == 0 {
                    WorldFieldCell32::with_card(ResponseCardId::MuddyLoam, 16.0)
                } else if (x + z) % 3 == 1 {
                    WorldFieldCell32::with_card(ResponseCardId::DryTimber, 25.0)
                } else {
                    WorldFieldCell32::with_card(ResponseCardId::PowderSnow, 2.0)
                };
                cell.set_active_tier(match (x + z) % 4 {
                    0 => ActiveTier::Hz30,
                    1 => ActiveTier::Hz15,
                    2 => ActiveTier::Hz5,
                    _ => ActiveTier::Hz1,
                });
                wf.set_cell(FieldCellCoord { x, y: 0, z }, cell);
            }
        }
    }
    {
        let mut transfers = CausalWaterTransfers::default();
        let bank = FieldCellCoord { x: 0, y: 0, z: 0 };
        let center = ecs.world_field().cell_center(bank);
        transfers.schedule(
            WaterTransferKey {
                tick: 600,
                source_id: 1,
                sequence: 0,
            },
            ScheduledWaterTransfer {
                deposit: GaussianWaterDeposit {
                    center,
                    sigma_m: Vec3::ONE,
                    yaw_rad: 0.0,
                    volume_m3: 0.005,
                    max_depth_m: 0.01,
                },
                receivers: vec![bank],
            },
        );
        ecs.world_mut().insert_resource(transfers);
    }
    {
        let mut avbd = ecs.world_mut().resource_mut::<SimAvbdWorldResource>();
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
    ecs.spawn_sim_entity((
        SimBSplineCloth::new(patch),
        ForeplayTransform3D::from_translation(Vec3::new(0.5, 0.5, 0.5)),
    ));

    let dict = ecs.world().resource::<LangSplatDictResource>().clone();
    let code = dict.encode_dense(&[1.0; 8]);
    ecs.spawn_sim_entity((
        CausalSemanticCluster::new(
            CausalClusterBinding16::new(0, 0, 0, 1.0, 1.0, Vec3::ZERO, 0),
            code,
            FieldCellCoord { x: 0, y: 0, z: 0 },
        ),
        ForeplayTransform3D::from_translation(Vec3::new(0.5, 0.5, 0.5)),
    ));

    let snowpack = SnowpackField::alpine_slope(snow_dim, snow_dim, 1.0, 0.6, 0.0);
    let mut board = SimSnowboarder::new(0.0, 0.0, &snowpack);
    // Keep the entity spawned so `step_causal_physics_world_system` still executes the
    // `SimSnowboarder` query + `SnowpackField` weather/pull/sync + all resource borrows,
    // without triggering the unrelated signed->usize wraparound hang in
    // `foreplay-physics/src/xtricky_snow.rs:590-594` when riding past grid bounds.
    board.active = false;
    *ecs.world_mut().resource_mut::<SnowpackFieldResource>() =
        SnowpackFieldResource::with_snowpack(snowpack, 0.6);
    ecs.spawn_sim_entity((board, ForeplayTransform3D::default()));

    ecs
}

fn step_rich_scenario(ecs: &mut CausalEcsWorld, ticks: u32) {
    for t in 0..ticks {
        if t % 50 == 0 {
            ecs.push_phys_talk_cmd(PhysTalkCommand::InjectHeat {
                center: Vec3::new(1.5, 0.5, 1.5),
                radius_m: 1.0,
                delta_temp_c: 0.25,
                max_temp_c: 120.0,
            });
        }
        ecs.tick();
    }
    black_box(ecs.world().resource::<CausalWorldFieldResource>().0.epoch);
}

#[test]
fn steady_ticks_preserve_resource_added_ticks_without_reinsert() {
    let mut ecs = build_rich_causal_world(4);
    ecs.step_ticks(4);
    ecs.world_mut().clear_trackers();
    ecs.push_phys_talk_cmd(PhysTalkCommand::InjectHeat {
        center: Vec3::new(1.5, 0.5, 1.5),
        radius_m: 1.0,
        delta_temp_c: 0.25,
        max_temp_c: 120.0,
    });
    // 4 ticks guarantees `PhysTalkCommand`, `WorldField::step`, AVBD, BS-Cloth, Snowpack,
    // and SemanticCluster all execute in `step_causal_physics_world_system`.
    ecs.step_ticks(4);

    let world = ecs.world();
    assert!(
        !world
            .get_resource_ref::<SimEventQueue<PhysTalkCommand>>()
            .unwrap()
            .is_added(),
        "PhysTalkCommand queue must not be removed/reinserted"
    );
    assert!(
        !world
            .get_resource_ref::<CausalWorldFieldResource>()
            .unwrap()
            .is_added(),
        "CausalWorldFieldResource must not be removed/reinserted"
    );
    let pal = world.get_resource_ref::<ResponsePaletteResource>().unwrap();
    assert!(
        !pal.is_added() && !pal.is_changed(),
        "ResponsePaletteResource must stay untouched (no remove/reinsert)"
    );
    assert!(
        !world
            .get_resource_ref::<SimAvbdWorldResource>()
            .unwrap()
            .is_added(),
        "SimAvbdWorldResource must not be removed/reinserted"
    );
    assert!(
        !world
            .get_resource_ref::<SnowpackFieldResource>()
            .unwrap()
            .is_added(),
        "SnowpackFieldResource must not be removed/reinserted"
    );
}

#[test]
fn bench_causal_ecs_10k_ticks_single_and_rich() {
    let mut single_ms = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        let mut ecs = build_single_cell_world();
        ecs.step_ticks(WARMUP_TICKS);
        let t0 = Instant::now();
        ecs.step_ticks(black_box(TICKS));
        let dt = t0.elapsed().as_secs_f64() * 1_000.0;
        let digest = black_box(ecs.digest());
        assert_eq!(digest, EXPECTED_SINGLE_DIGEST, "single-cell digest drifted");
        single_ms.push(dt);
    }

    // Small rich world (4x4 snowpack) fires every resource borrow & query each tick with low math cost.
    let mut churn_ms = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        let mut ecs = build_rich_causal_world(4);
        ecs.step_ticks(WARMUP_TICKS);
        let t0 = Instant::now();
        step_rich_scenario(&mut ecs, black_box(TICKS));
        let dt = t0.elapsed().as_secs_f64() * 1_000.0;
        let digest = black_box(ecs.digest());
        assert_eq!(digest, EXPECTED_CHURN_DIGEST, "churn-world digest drifted");
        churn_ms.push(dt);
    }

    let mut rich_ms = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        let mut ecs = build_rich_causal_world(24);
        ecs.step_ticks(WARMUP_TICKS);
        let t0 = Instant::now();
        step_rich_scenario(&mut ecs, black_box(TICKS));
        let dt = t0.elapsed().as_secs_f64() * 1_000.0;
        let digest = black_box(ecs.digest());
        assert_eq!(digest, EXPECTED_RICH_DIGEST, "rich-world digest drifted");
        rich_ms.push(dt);
    }

    let smed = median_ms(&single_ms);
    let cmed = median_ms(&churn_ms);
    let rmed = median_ms(&rich_ms);
    println!(
        "single_10k: median={smed:.3} ms ({:.1} TPS) samples={single_ms:?} digest=0x{EXPECTED_SINGLE_DIGEST:016x}",
        f64::from(TICKS) * 1_000.0 / smed
    );
    println!(
        "churn_10k:  median={cmed:.3} ms ({:.1} TPS) samples={churn_ms:?} digest=0x{EXPECTED_CHURN_DIGEST:016x}",
        f64::from(TICKS) * 1_000.0 / cmed
    );
    println!(
        "rich_10k:   median={rmed:.3} ms ({:.1} TPS) samples={rich_ms:?} digest=0x{EXPECTED_RICH_DIGEST:016x}",
        f64::from(TICKS) * 1_000.0 / rmed
    );
}
