// SPDX-License-Identifier: MPL-2.0

use foreplay_audio::{CROWD_MURMUR_MAX_GAIN, IslandSoundscape};
use foreplay_core::city_sample_benchmark::{MetropolisConfig, MetropolisWorld};
use foreplay_eris::society::{HostIncident, RoadGraph, SupplyLedger};
use foreplay_player::society_runtime::{
    MAX_SOCIETY_STEP_SECONDS, MetropolisRoadGraph, SocietyRuntime,
};
use foreplay_sim::npc_society::{
    ReputationLedger, ReputationTier, ReputationTierChanged, SocietyWorldEnv,
};
use foreplay_sim::social_economy::{
    FactionId, FactionMatrix, ResaleRounding, VendorCatalog, VendorId, VendorInventory,
    VendorStockEntry, Wallet, execute_buy,
};
use foreplay_sim::{
    ItemId, SimConfig, SimEventQueue, SimInventory, SimItemCatalog, SimItemDef, SimWorld,
};

fn assert_clean_non_neg_zero(v: f32, label: &str) {
    assert!(v.is_finite(), "{label} must be finite, got {v}");
    assert!(v >= 0.0, "{label} must be >= 0.0, got {v}");
    assert!(!v.is_sign_negative(), "{label} must not be -0.0, got {v:?}");
}

#[test]
fn closed_loop_society_sim_audio_bridge() {
    let ledger = SupplyLedger::new(100_000, 50_000, 50_000, 100);
    let mut rt = SocietyRuntime::new(16, 4, ledger, 0x50C1_E771);

    let mut sim_world = SimWorld::with_advanced_systems(SimConfig::default());
    let civic_actor = sim_world.alloc_stable_id();
    let town_faction = FactionId(10);
    let civic_faction = FactionId(1);

    let mut item_catalog = SimItemCatalog::new();
    item_catalog.register(SimItemDef {
        id: ItemId(1),
        max_stack: 20,
        weight: 1.0,
        equip_slot: None,
    });
    item_catalog.register(SimItemDef {
        id: ItemId(2),
        max_stack: 20,
        weight: 2.0,
        equip_slot: None,
    });

    let mut vendor = VendorInventory::new(VendorId(1), 10_000, 5_000, ResaleRounding::HalfUp);
    vendor.faction = Some(town_faction);
    vendor.add_stock_entry(VendorStockEntry {
        item: ItemId(1),
        unit_buy_price: 100,
        quantity: 20,
        max_stock: 20,
        restock_amount: 5,
        restock_interval_ticks: 120,
        ticks_until_restock: 0,
    });
    vendor.add_stock_entry(VendorStockEntry {
        item: ItemId(2),
        unit_buy_price: 250,
        quantity: 10,
        max_stock: 10,
        restock_amount: 2,
        restock_interval_ticks: 120,
        ticks_until_restock: 0,
    });
    let mut vendor_catalog = VendorCatalog::new();
    vendor_catalog.set_base_price(ItemId(1), 100);
    vendor_catalog.set_base_price(ItemId(2), 250);
    vendor_catalog.register_vendor(vendor);

    // 1. Calm baseline before any incidents.
    let base_receipt = rt.receipt(0, 600, 25.0);
    assert_eq!(base_receipt.active_memes, 0);
    assert_eq!(base_receipt.barge_in_count, 0);
    assert_eq!(base_receipt.active_dispatches, 0);
    assert_eq!(base_receipt.ledger_delta_cents, 0);
    assert_eq!(base_receipt.sim_price_multiplier, 1.0);

    let base_sync = rt.sync_to_sim(
        0,
        civic_actor,
        town_faction,
        civic_faction,
        &mut sim_world,
        Some(&mut vendor_catalog),
    );
    assert_eq!(base_sync.price_multiplier, 1.0);
    assert_eq!(base_sync.reputation_tier, ReputationTier::Neutral);
    assert_eq!(base_sync.updated_vendor_items, 2);
    assert!(base_sync.world_env_synced);
    assert_eq!(
        vendor_catalog.vendors[&VendorId(1)].stock[&ItemId(1)].unit_buy_price,
        100
    );

    // 2. Seed deterministic commuters and report physical crash + supply shortage in town 0.
    assert_eq!(rt.seed_commuters(12), 12);

    let crash = rt.report_incident(HostIncident::Crash {
        edge: 0,
        driver: 1,
        severity_u8: 5,
    });
    assert!(matches!(crash, Some((_, Some(_)))));

    let shortage = rt.report_incident(HostIncident::SupplyShortage {
        town: 0,
        depot_edge: 4,
        deficit_units: 40,
    });
    assert!(matches!(shortage, Some((_, Some(_)))));

    // Non-empty zero-alloc AcousticRing packets staged immediately.
    assert!(
        rt.acoustic_ring().len() >= 2,
        "expected >= 2 staged acoustic packets, got {}",
        rt.acoustic_ring().len()
    );
    assert!(rt.acoustic_ring().has_barge_in());
    for pkt in rt.acoustic_ring().as_slice() {
        assert!(!pkt.headline().is_empty());
        for &viseme in &pkt.viseme_hints {
            assert!(viseme <= 14, "viseme hint {viseme} out of 0..=14 range");
        }
    }

    // 3. Step 60s: dispatches en route, ledger conserved, audio bed active, sim reacts.
    rt.step(60.0);

    let hist = rt.crowd_histogram(0, 600, 25.0);
    assert_eq!(hist.total_people, 600);
    assert_clean_non_neg_zero(hist.happy, "hist.happy");
    assert_clean_non_neg_zero(hist.angry, "hist.angry");
    assert_clean_non_neg_zero(hist.panic, "hist.panic");
    assert_clean_non_neg_zero(hist.mourn, "hist.mourn");
    assert_clean_non_neg_zero(hist.density, "hist.density");
    assert_clean_non_neg_zero(hist.distance_m, "hist.distance_m");
    assert!(hist.panic > 0.0, "expected panic > 0 during civic crisis");
    assert!(hist.angry > 0.0, "expected angry > 0 under road congestion");
    assert!(hist.density > 0.0, "expected density > 0 for 600 people");

    let mut soundscape = IslandSoundscape::new(48_000.0);
    let synced_hist = rt.sync_island_soundscape(&mut soundscape, 0, 600, 25.0);
    assert_eq!(synced_hist, hist);

    let mut stereo_frames = vec![[0.0_f32; 2]; 512];
    let rms = rt.render_crowd_murmur(0, 600, 25.0, &mut stereo_frames);
    assert!(rms.is_finite() && rms > 0.0, "expected finite RMS > 0, got {rms}");
    for frame in &stereo_frames {
        assert!(frame[0].is_finite() && frame[1].is_finite());
        assert!(frame[0].abs() <= CROWD_MURMUR_MAX_GAIN + 1e-6);
        assert!(frame[1].abs() <= CROWD_MURMUR_MAX_GAIN + 1e-6);
    }

    let crisis_receipt = rt.receipt(0, 600, 25.0);
    assert_eq!(crisis_receipt.ledger_delta_cents, 0);
    assert!(crisis_receipt.active_memes >= 2);
    assert!(crisis_receipt.barge_in_count >= 2);
    assert!(crisis_receipt.mean_congestion > 0.0);
    assert!(crisis_receipt.active_dispatches >= 4);
    assert!(crisis_receipt.ambient_db_spl.is_finite());
    assert_eq!(crisis_receipt.crowd_murmur_rms, rms);
    assert!(crisis_receipt.sim_price_multiplier > 1.0);

    // 4. Push live crisis state into foreplay-sim economy, reputation, factions, and world env.
    let crisis_sync = rt.sync_to_sim(
        0,
        civic_actor,
        town_faction,
        civic_faction,
        &mut sim_world,
        Some(&mut vendor_catalog),
    );
    assert!(crisis_sync.price_multiplier > 1.0);
    assert_eq!(crisis_sync.updated_vendor_items, 2);
    assert!(crisis_sync.world_env_synced);
    assert!(crisis_sync.reputation_score < 0);
    assert_ne!(crisis_sync.reputation_tier, ReputationTier::Neutral);
    assert!(crisis_sync.faction_standing_score < 0);

    let crisis_price_1 = vendor_catalog.vendors[&VendorId(1)].stock[&ItemId(1)].unit_buy_price;
    let crisis_price_2 = vendor_catalog.vendors[&VendorId(1)].stock[&ItemId(2)].unit_buy_price;
    assert!(
        crisis_price_1 > 100,
        "expected item 1 crisis price > 100, got {crisis_price_1}"
    );
    assert!(
        crisis_price_2 > 250,
        "expected item 2 crisis price > 250, got {crisis_price_2}"
    );

    // Repeated sync on unchanged state must be strictly idempotent (no runaway inflation).
    let repeat_sync = rt.sync_to_sim(
        0,
        civic_actor,
        town_faction,
        civic_faction,
        &mut sim_world,
        Some(&mut vendor_catalog),
    );
    assert_eq!(repeat_sync, crisis_sync);
    assert_eq!(
        vendor_catalog.vendors[&VendorId(1)].stock[&ItemId(1)].unit_buy_price,
        crisis_price_1
    );

    // Verify live SimWorld resources reacted.
    {
        let rep = sim_world.world().resource::<ReputationLedger>();
        assert_eq!(rep.score(civic_actor, town_faction), crisis_sync.reputation_score);
        assert!(rep.vendor_price_multiplier_bps(civic_actor, town_faction) > 10_000);

        let factions = sim_world.world().resource::<FactionMatrix>();
        assert_eq!(
            factions.score(civic_faction, town_faction),
            crisis_sync.faction_standing_score
        );

        let env = sim_world.world().resource::<SocietyWorldEnv>();
        assert_eq!(env.day, 1);
        assert!(env.hour_of_day > 8.0);

        let tier_events = sim_world
            .world()
            .resource::<SimEventQueue<ReputationTierChanged>>();
        assert!(!tier_events.is_empty());
    }

    // Real vendor purchase executes at the live repriced crisis cost.
    let mut wallet = Wallet::new(1_000);
    let mut buyer_inv = SimInventory::new(8, 50.0);
    let trade = execute_buy(
        vendor_catalog.vendors.get_mut(&VendorId(1)).unwrap(),
        &mut wallet,
        &mut buyer_inv,
        &item_catalog,
        ItemId(1),
        2,
    )
    .expect("crisis buy should succeed");
    assert_eq!(trade.unit_price, crisis_price_1);
    assert_eq!(trade.total_price, crisis_price_1 * 2);

    // 5. Draining acoustics marks memes seen so re-collecting does not spam duplicates.
    let mut aired = 0usize;
    let drained = rt.drain_acoustics(8, |pkt| {
        assert!(pkt.barge_in);
        aired += 1;
    });
    assert!(drained >= 2);
    assert_eq!(aired, drained);
    assert_eq!(rt.collect_acoustics(0), 0);

    // 6. Step well past dispatch ETAs (2400s): traffic clears, stock restores, prices ease.
    rt.step(2_400.0);
    let recovered_receipt = rt.receipt(0, 600, 25.0);
    assert_eq!(recovered_receipt.ledger_delta_cents, 0);
    assert_eq!(recovered_receipt.active_dispatches, 0);
    assert_eq!(rt.state().ledger.delayed_units, 0);
    assert_eq!(rt.state().ledger.depot_stock_units, 100);
    assert!(recovered_receipt.mean_congestion < crisis_receipt.mean_congestion);

    let recovered_sync = rt.sync_to_sim(
        0,
        civic_actor,
        town_faction,
        civic_faction,
        &mut sim_world,
        Some(&mut vendor_catalog),
    );
    assert!(recovered_sync.price_multiplier < crisis_sync.price_multiplier);
    let recovered_price_1 =
        vendor_catalog.vendors[&VendorId(1)].stock[&ItemId(1)].unit_buy_price;
    assert!(recovered_price_1 < crisis_price_1);

    // Also verify VendorCatalog-as-SimWorld-resource & standalone sync_sim_components paths.
    sim_world.world_mut().insert_resource(vendor_catalog.clone());
    let resource_sync = rt.sync_to_sim(
        0,
        civic_actor,
        town_faction,
        civic_faction,
        &mut sim_world,
        None,
    );
    assert_eq!(resource_sync.updated_vendor_items, 2);

    let mut standalone_rep = ReputationLedger::new();
    let mut standalone_factions = FactionMatrix::new();
    let mut standalone_env = SocietyWorldEnv::default();
    let comp_sync = rt.sync_sim_components(
        0,
        civic_actor,
        town_faction,
        civic_faction,
        42,
        Some(&mut standalone_rep),
        Some(&mut standalone_factions),
        Some(&mut vendor_catalog),
        Some(&mut standalone_env),
    );
    assert!(comp_sync.world_env_synced);
    assert_eq!(comp_sync.updated_vendor_items, 2);
    assert_eq!(standalone_env.day, 1);

    // 7. Full-day rollover advances day counter cleanly while preserving zero-sum ledger.
    rt.step(86_400.0);
    let next_day_receipt = rt.receipt(0, 600, 25.0);
    assert_eq!(next_day_receipt.day, 1);
    assert_eq!(next_day_receipt.ledger_delta_cents, 0);
}

#[test]
fn metropolis_world_and_grid_road_graph_bridge() {
    let metro_world = MetropolisWorld::generate(MetropolisConfig::district_1km(0xCAFE_BEEF));
    let ledger = SupplyLedger::new(250_000, 120_000, 80_000, 500);
    let mut rt = SocietyRuntime::from_metropolis_world(&metro_world, ledger, 77);

    assert_eq!(rt.graph().edge_count(), metro_world.roads.segments.len());
    assert!(rt.graph().edge_count() > 0);
    assert!(rt.graph().town_count() >= 1);

    let mut edges_with_neighbors = 0usize;
    for edge in 0..(rt.graph().edge_count() as u32) {
        let len = rt.graph().edge_length_m(edge);
        let spd = rt.graph().edge_speed_mps(edge);
        assert!(len.is_finite() && len > 0.0);
        assert!(spd.is_finite() && spd > 0.0);
        assert!(rt.graph().edge_capacity(edge) >= 1);
        if !rt.graph().edge_neighbors(edge).is_empty() {
            edges_with_neighbors += 1;
        }
    }
    assert!(edges_with_neighbors > 0);

    let town0 = rt.graph().edge_town(0);
    assert!(
        rt.report_incident(HostIncident::Crash {
            edge: 0,
            driver: 42,
            severity_u8: 3,
        })
        .is_some()
    );
    rt.step(120.0);
    let receipt = rt.receipt(town0, 800, 35.0);
    assert_eq!(receipt.ledger_delta_cents, 0);
    assert!(receipt.active_memes >= 1);
    assert!(receipt.active_dispatches >= 1);

    // Also verify rectangular arterial/collector city grid constructor.
    let grid = MetropolisRoadGraph::from_grid(4, 4, 120.0, 4);
    assert_eq!(grid.edge_count(), 40);
    assert_eq!(grid.town_count(), 4);
    for edge in 0..(grid.edge_count() as u32) {
        assert!(!grid.edge_neighbors(edge).is_empty());
    }
}

#[test]
fn reexport_smoke_test_downstream_access() {
    use foreplay_player::foreplay_eris::society::{
        HostIncident as ReHostIncident, SimpleRoadGraph, SocietyState,
        SupplyLedger as ReSupplyLedger,
    };

    let graph = SimpleRoadGraph::ring(8, 2);
    let ledger = ReSupplyLedger::new(10_000, 5_000, 5_000, 50);
    let mut state = SocietyState::new(&graph, ledger);
    let inc = state.report_incident(
        &graph,
        ReHostIncident::RoadBlock {
            edge: 2,
            severity_u8: 4,
        },
        None,
    );
    assert!(inc.is_some());
    state.step_hour(&graph);
    assert_eq!(state.ledger.delta_cents(), 0);
    assert_ne!(state.state_checksum(), 0);
}

#[test]
fn determinism_and_degenerate_input_safety() {
    let ledger = SupplyLedger::new(80_000, 40_000, 30_000, 75);
    let mut a = SocietyRuntime::new(12, 3, ledger, 1337);
    let mut b = SocietyRuntime::new(12, 3, ledger, 1337);

    a.seed_commuters(10);
    b.seed_commuters(10);
    for rt in [&mut a, &mut b] {
        rt.report_incident(HostIncident::Crash {
            edge: 0,
            driver: 3,
            severity_u8: 4,
        });
        rt.report_incident(HostIncident::SupplyShortage {
            town: 0,
            depot_edge: 3,
            deficit_units: 25,
        });
        rt.step(0.5);
        rt.step(0.5);
        rt.step(119.0);
    }

    let mut frames_a = vec![[0.0_f32; 2]; 256];
    let mut frames_b = vec![[0.0_f32; 2]; 256];
    let rms_a = a.render_crowd_murmur(0, 400, 30.0, &mut frames_a);
    let rms_b = b.render_crowd_murmur(0, 400, 30.0, &mut frames_b);
    assert_eq!(rms_a, rms_b);
    assert_eq!(frames_a, frames_b);
    assert_eq!(a.receipt(0, 400, 30.0), b.receipt(0, 400, 30.0));

    // Non-finite and negative dt_s must be complete no-ops.
    let before = a.receipt(0, 400, 30.0);
    for bad_dt in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.0, -0.0, 0.0] {
        a.step(bad_dt);
    }
    assert_eq!(a.receipt(0, 400, 30.0).checksum, before.checksum);

    // Out-of-bounds incidents return None without mutating ledger conservation.
    assert!(
        a.report_incident(HostIncident::Crash {
            edge: 99_999,
            driver: 1,
            severity_u8: 5,
        })
        .is_none()
    );
    assert!(
        a.report_incident(HostIncident::SupplyShortage {
            town: 999,
            depot_edge: 99_999,
            deficit_units: 50,
        })
        .is_none()
    );
    assert_eq!(a.state().ledger.delta_cents(), 0);

    // Degenerate crowd histograms & audio renders (NaN/inf/negative distance, 0 pop, OOB town).
    for (town, pop, dist) in [
        (999_u16, 0_u32, f32::NAN),
        (999, 0, f32::INFINITY),
        (999, 0, f32::NEG_INFINITY),
        (999, 0, -50.0),
        (0, 0, -0.0),
        (0, 500, f32::NAN),
        (0, 500, -10.0),
    ] {
        let h = a.crowd_histogram(town, pop, dist);
        assert_clean_non_neg_zero(h.happy, "degenerate happy");
        assert_clean_non_neg_zero(h.angry, "degenerate angry");
        assert_clean_non_neg_zero(h.panic, "degenerate panic");
        assert_clean_non_neg_zero(h.mourn, "degenerate mourn");
        assert_clean_non_neg_zero(h.density, "degenerate density");
        assert_clean_non_neg_zero(h.distance_m, "degenerate distance_m");
    }

    let mut silent_rt = SocietyRuntime::new(4, 2, ledger, 9);
    let mut silent_frames = vec![[1.0_f32; 2]; 128];
    let silent_rms = silent_rt.render_crowd_murmur(999, 0, f32::NAN, &mut silent_frames);
    assert_clean_non_neg_zero(silent_rms, "silent_rms");
    assert_eq!(silent_rms, 0.0);
    for frame in &silent_frames {
        assert_eq!(*frame, [0.0, 0.0]);
    }
    assert_eq!(silent_rt.render_crowd_murmur(0, 500, 20.0, &mut []), 0.0);

    // Huge dt_s is cleanly capped at MAX_SOCIETY_STEP_SECONDS (31 days = 744 hours).
    let mut capped = SocietyRuntime::new(4, 2, ledger, 99);
    capped.step(1.0e12);
    let capped_receipt = capped.receipt(0, 100, 40.0);
    assert!(capped_receipt.day <= (MAX_SOCIETY_STEP_SECONDS as u32 / 86_400) + 1);
    assert!(capped_receipt.hour < 24);
    assert_eq!(capped_receipt.ledger_delta_cents, 0);

    // Empty 0-edge road graph stays panic-free and finite.
    let mut empty_rt = SocietyRuntime::new(0, 0, ledger, 0);
    empty_rt.step(3_600.0);
    let empty_receipt = empty_rt.receipt(0, 0, 10.0);
    assert_eq!(empty_receipt.ledger_delta_cents, 0);
    assert_clean_non_neg_zero(empty_receipt.mean_congestion, "empty mean_congestion");
    assert_eq!(empty_receipt.sim_price_multiplier, 1.0);
}
