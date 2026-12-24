// SPDX-License-Identifier: MPL-2.0
//! Headless Neptune-to-WorldField transfer followed by near/open canopy exposure.

use bevy_math::{Vec2, Vec3};
use foreplay_core::causal_field::{
    GaussianWaterDeposit, ResponseCardId, ResponseEnv, ResponsePalette, WorldFieldCell32,
    WorldFieldDeltaPacket,
};
use foreplay_flora::{
    grow_all, species,
    world::{ArchInfo, Forest, Life, WorldConfig},
};
use foreplay_player::arbor_showcase::{
    CanopySolarDrying, CanopySolarFrame, CanopySolarReceiver, GaussianCanopyField,
};
use foreplay_sim::causal_ecs::{
    CausalEcsWorld, CausalWaterTransfers, ScheduledWaterTransfer, WaterTransferKey,
};
use neptune::water::ShallowWaterGrid;

#[derive(Debug, PartialEq)]
struct WatershedReceipt {
    flume_budget_error_m3: f64,
    outlet_flux_m2_s: f32,
    withdrawn_m3: f64,
    deposited_m3: f64,
    outlet_remainder_m3: f64,
    exposed_depth_m: f32,
    shaded_depth_m: f32,
    evaporation_m3: f64,
    digest: u64,
}

fn flume_volume(flume: &ShallowWaterGrid) -> f64 {
    flume
        .water_depth
        .iter()
        .copied()
        .map(f64::from)
        .sum::<f64>()
        * f64::from(flume.cell_size).powi(2)
}

fn replay() -> WatershedReceipt {
    let seed = 71;
    let models = grow_all(seed);
    let species = species::VARIANTS
        .iter()
        .enumerate()
        .flat_map(|(index, count)| std::iter::repeat_n(index as u8, *count));
    let archetypes = species
        .zip(&models)
        .map(|(id, model)| ArchInfo::of(id, model))
        .collect();
    let forest = Forest::new(
        WorldConfig {
            seed,
            size: 192.0,
            grid: 33,
            trees: 72,
            understory: 0,
        },
        archetypes,
    );
    let canopy = GaussianCanopyField::from_forest(
        &forest,
        &models,
        Vec2::splat(-96.0),
        Vec2::splat(96.0),
        0.5,
    )
    .expect("valid generated stand");

    let mut sim = CausalEcsWorld::new(120);
    let field = sim.world_field_mut();
    let shaded = forest
        .plants
        .iter()
        .filter(|plant| matches!(plant.life, Life::Growing))
        .map(|plant| field.world_to_cell(plant.pos))
        .map(|coord| {
            let center = field.cell_center(coord);
            let transmission = canopy
                .sample_segment(center, center + 55.0 * Vec3::Y, 0.30)
                .expect("finite canopy sample")
                .transmittance;
            (transmission, coord)
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .expect("shade from generated stand")
        .1;
    let open = field.world_to_cell(Vec3::splat(-130.0));
    let bank = WorldFieldCell32::with_card(ResponseCardId::WetBasalt, 24.0);
    field.set_cell(shaded, bank);
    field.set_cell(open, bank);

    let mut flume = ShallowWaterGrid::new(24, 4, 0.25, Vec2::ZERO, 0.08);
    for z in 0..flume.height {
        for x in 0..flume.width {
            flume.set_bed_height(x, z, -0.035 * x as f32);
        }
    }
    let initial_volume = flume_volume(&flume);
    for _ in 0..60 {
        flume.step(1.0 / 120.0);
    }
    let volume_before_withdrawal = flume_volume(&flume);
    let outlet_x = 17;
    let outlet_z = 1;
    let point = flume.cell_world_center(outlet_x, outlet_z);
    let flow = flume.sample_flux_world(point.x, point.y).unwrap();
    let outlet_id = outlet_z * flume.width + outlet_x;
    let previous_depth = flume.water_depth[outlet_id];
    let withdrawal_depth_m = (0.00036 / flume.cell_size.powi(2)).min(0.5 * previous_depth);
    flume.set_water_depth(outlet_x, outlet_z, previous_depth - withdrawal_depth_m);
    let withdrawn_m3 = volume_before_withdrawal - flume_volume(&flume);
    let mut sources = CausalWaterTransfers::default();
    for (index, cell) in [shaded, open].into_iter().enumerate() {
        let transfer = ScheduledWaterTransfer {
            deposit: GaussianWaterDeposit {
                center: field.cell_center(cell),
                sigma_m: Vec3::new(0.6, 0.25, 0.35),
                yaw_rad: -flow.y.atan2(flow.x),
                volume_m3: withdrawn_m3 * 0.5,
                max_depth_m: 0.001,
            },
            receivers: vec![cell],
        };
        assert!(sources.schedule(
            WaterTransferKey {
                tick: 1,
                source_id: 1,
                sequence: index as u32
            },
            transfer
        ));
    }
    let mut replica = field.clone();
    sim.world_mut().insert_resource(sources);
    sim.step_ticks(1);
    let mut deposited_m3 = 0.0;
    let mut outlet_remainder_m3 = 0.0;
    for outcome in sim
        .world_mut()
        .resource_mut::<CausalWaterTransfers>()
        .drain_outcomes()
    {
        let receipt = outcome.receipt.expect("valid spray deposit");
        deposited_m3 += receipt.deposited_m3;
        outlet_remainder_m3 += receipt.remaining_m3;
    }
    let field = sim.world_field_mut();
    let refresh_replica =
        |replica: &mut foreplay_core::causal_field::WorldField,
         field: &foreplay_core::causal_field::WorldField| {
            let packet = field.extract_delta_since(replica.epoch).encode_bytes();
            replica
                .apply_delta(&WorldFieldDeltaPacket::decode_bytes(&packet).unwrap())
                .unwrap();
            assert_eq!(replica.digest_fnv1a(), field.digest_fnv1a());
        };
    refresh_replica(&mut replica, field);

    let receivers = [shaded, open].map(|cell| CanopySolarReceiver {
        cell,
        surface_normal: Vec3::Y,
        dry_albedo: 0.36,
    });
    let sunlight = CanopySolarFrame {
        direction_to_sun: Vec3::Y,
        direct_normal_irradiance_w_m2: 850.0,
        sun_segment_length_m: 55.0,
        year_phase: 0.30,
    };
    let mut drying = CanopySolarDrying::new(10.0, 0.60).unwrap();
    let palette = ResponsePalette::curated_default();
    let env = ResponseEnv::default();
    let mut evaporation_m3 = 0.0;
    // Isolate radiative drying after the flume transfer, keeping other evaporation terms out of this budget.
    for tick in 1..=25 {
        let receipts = drying
            .apply_tick(tick, &canopy, field, &palette, &env, sunlight, &receivers)
            .unwrap();
        evaporation_m3 += receipts.iter().map(|row| row.evaporated_m3).sum::<f64>();
        refresh_replica(&mut replica, field);
    }
    WatershedReceipt {
        flume_budget_error_m3: volume_before_withdrawal - initial_volume,
        outlet_flux_m2_s: flow.length(),
        withdrawn_m3,
        deposited_m3,
        outlet_remainder_m3,
        evaporation_m3,
        exposed_depth_m: field.get_cell(open).unwrap().water_depth_m(),
        shaded_depth_m: field.get_cell(shaded).unwrap().water_depth_m(),
        digest: field.digest_fnv1a(),
    }
}

fn main() {
    let run = replay();
    println!(
        "flume_budget_error_m3,outlet_flux_m2_s,withdrawn_m3,deposited_m3,outlet_remainder_m3,exposed_depth_m,shaded_depth_m,evaporation_m3,field_digest"
    );
    println!(
        "{:.9},{:.8},{:.9},{:.9},{:.9},{:.9},{:.9},{:.9},{:016x}",
        run.flume_budget_error_m3,
        run.outlet_flux_m2_s,
        run.withdrawn_m3,
        run.deposited_m3,
        run.outlet_remainder_m3,
        run.exposed_depth_m,
        run.shaded_depth_m,
        run.evaporation_m3,
        run.digest
    );
}

#[test]
fn neptune_transfer_then_flora_drying_closes_the_watershed_budget() {
    let run = replay();
    assert_eq!(run, replay());
    assert!(run.flume_budget_error_m3.abs() < 2e-5);
    assert!(run.outlet_flux_m2_s > 0.01);
    assert!((run.deposited_m3 + run.outlet_remainder_m3 - run.withdrawn_m3).abs() < 1e-12);
    let final_water = f64::from(run.exposed_depth_m) + f64::from(run.shaded_depth_m);
    assert!((final_water + run.evaporation_m3 - run.deposited_m3).abs() < 1e-12);
    assert!(run.exposed_depth_m < run.shaded_depth_m);
}
