// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Bidirectional closed-loop integration tests uniting `living::World` and
//! `society::SocietyState` (`Traffic -> Market::open_road -> FoodDear -> SupplyAlert
//! -> Dispatch clear -> reopen`) plus multi-town `wage_day()` determinism checks.

use bevy_math::Vec2;
use foreplay_eris::living::land::{Land, PlaceKind};
use foreplay_eris::living::life::{DAY, HOUR, Id, Trade};
use foreplay_eris::living::story::{Event, What};
use foreplay_eris::living::world::World;
use foreplay_eris::society::living_adapter::{
    LivingCouplerReport, LivingSyncCursor, ledger_from_world_with_markets,
};
use foreplay_eris::society::{
    HostIncident, LivingLandRoadGraph, MemeKind, RoadGraph, SocietyState,
};

/// Builds a single urban quarter (no local farm — depends on open road delivery lorries)
/// and guarantees its grocery firm has a boss so `market_day()` emits `What::FoodDear`.
fn urban_quarter_world(seed: u64) -> World {
    let land = Land::quarter(seed, 0, 30, Vec2::ZERO, false);
    let mut world = World::empty(land, seed);
    world.found(0);
    let boss = (0..world.beings.len() as Id).find(|&id| world.is_person(id));
    if let Some(grocery) = world.land.in_town(0, PlaceKind::Grocery).next()
        && let Some(firm) = world.firms.iter_mut().find(|f| f.place == grocery)
        && firm.boss.is_none()
    {
        firm.boss = boss;
    }
    world
}

#[test]
fn closed_loop_roadblock_starvation_supply_alert_and_reopen() {
    let mut world = urban_quarter_world(7);
    assert!(world.markets[0].is_road_open());
    assert!(world.markets[0].food > 50.0);

    let graph = LivingLandRoadGraph::from_world(&world);
    assert!(graph.edge_count() > 0);

    let ledger = ledger_from_world_with_markets(&world);
    assert_eq!(ledger.delta_cents(), 0);
    assert_eq!(
        ledger.depot_stock_units,
        world.markets[0].food.floor() as u32,
        "ledger_from_world_with_markets must seed real meal reserves"
    );

    let mut society = SocietyState::new(&graph, ledger);
    let mut cursor = LivingSyncCursor::default();

    // 1. Block all town 0 road edges via HostIncident::RoadBlock.
    let town0_edges: Vec<u32> = (0..graph.edge_count() as u32)
        .filter(|&e| graph.edge_town(e) == 0)
        .collect();
    assert!(!town0_edges.is_empty());
    for &edge in &town0_edges {
        society
            .report_incident(
                &graph,
                HostIncident::RoadBlock {
                    edge,
                    severity_u8: 3,
                },
                None,
            )
            .expect("valid town 0 road edge");
    }

    // 2. Society -> World: sync_bidirectional flips town 0's open_road to false
    //    and mirrors breaking TrafficAlert interrupts into world.rumor_board.
    let r_block = graph.sync_bidirectional(&mut world, &mut society, &mut cursor);
    assert!(!world.markets[0].open_road);
    assert_eq!(r_block.towns_closed, 1);
    assert_eq!(r_block.towns_reopened, 0);
    assert!(
        r_block.venue_rumors_injected > 0,
        "breaking TrafficAlert interrupts must mirror into world.rumor_board"
    );
    assert_eq!(society.ledger.delta_cents(), 0);

    // 3. Advance World while road is closed so lorry deliveries stop, price surges,
    //    and What::FoodDear fires.
    let price_before = world.markets[0].price;
    for _ in 0..25 {
        world.advance(DAY);
        if world.markets[0].dear != 0 {
            break;
        }
    }
    assert!(
        world.markets[0].price > price_before && world.markets[0].price > 1.35,
        "expected closed road to push food price above 1.35, got {}",
        world.markets[0].price
    );
    assert_ne!(
        world.markets[0].dear, 0,
        "expected FoodDear active on isolated quarter"
    );
    assert!(
        world
            .book
            .events
            .iter()
            .any(|e| e.what == What::FoodDear),
        "expected What::FoodDear chronicle entry"
    );

    // 4. World -> Society: next sync_bidirectional broadcasts MemeKind::SupplyAlert
    //    and dispatches a bounded zero-drift HostIncident::SupplyShortage.
    let r_dear = graph.sync_bidirectional(&mut world, &mut society, &mut cursor);
    assert_eq!(r_dear.towns_closed, 0);
    assert_eq!(r_dear.towns_reopened, 0);
    assert!(r_dear.chronicle_broadcasts >= 1);
    assert_eq!(r_dear.shortage_incidents, 1);
    assert!(r_dear.venue_rumors_injected > 0);
    assert!(
        society
            .media
            .active_in(0)
            .iter()
            .any(|m| m.kind == MemeKind::SupplyAlert),
        "expected active MemeKind::SupplyAlert in town 0 media"
    );
    assert!(society.ledger.delayed_units > 0);
    assert_eq!(society.ledger.delta_cents(), 0);

    // 5. Idempotent re-sync with no new events emits zero duplicates and preserves checksum.
    let chk_before = society.state_checksum();
    let media_before = society.media.total_active();
    let r_idem = graph.sync_bidirectional(&mut world, &mut society, &mut cursor);
    assert_eq!(
        r_idem,
        LivingCouplerReport::default(),
        "idempotent re-sync must emit zero duplicate broadcasts, incidents, or rumors"
    );
    assert_eq!(society.state_checksum(), chk_before);
    assert_eq!(society.media.total_active(), media_before);

    // 6. Step society so Police and Freight dispatches clear roadblocks and delayed stock.
    society.step_hour(&graph);
    assert!(
        society.traffic.edges.iter().all(|e| e.blocked_vehicles == 0),
        "expected Police dispatches to clear all roadblocks within 1 hour"
    );
    assert_eq!(
        society.ledger.delayed_units, 0,
        "expected Freight dispatch to clear delayed depot stock within 1 hour"
    );
    assert_eq!(society.ledger.delta_cents(), 0);

    // 7. Society -> World: sync_bidirectional restores Market::open_road == true.
    let r_reopen = graph.sync_bidirectional(&mut world, &mut society, &mut cursor);
    assert!(world.markets[0].open_road);
    assert_eq!(r_reopen.towns_closed, 0);
    assert_eq!(r_reopen.towns_reopened, 1);
    assert_eq!(society.ledger.delta_cents(), 0);

    // 8. Advancing past the next 04:00 market_day (before shops open at 07:00) lets
    //    delivery lorries replenish town 0's stores.
    let food_before_reopen = world.markets[0].food;
    world.advance(5 * HOUR);
    assert!(
        world.markets[0].food > food_before_reopen && world.markets[0].food > 10.0,
        "reopened quarter should be restocked by nightly lorries (before={food_before_reopen}, after={})",
        world.markets[0].food
    );
}

#[test]
fn multi_town_roadblock_isolates_only_blocked_town() {
    let mut world = World::county(11, 2, 16);
    let graph = LivingLandRoadGraph::from_world(&world);
    let mut society = SocietyState::new(&graph, ledger_from_world_with_markets(&world));
    let mut cursor = LivingSyncCursor::default();

    let town0_edges: Vec<u32> = (0..graph.edge_count() as u32)
        .filter(|&e| graph.edge_town(e) == 0)
        .collect();
    assert!(!town0_edges.is_empty());

    for &edge in &town0_edges {
        society
            .report_incident(
                &graph,
                HostIncident::RoadBlock {
                    edge,
                    severity_u8: 2,
                },
                None,
            )
            .expect("valid edge");
    }

    let r1 = graph.sync_bidirectional(&mut world, &mut society, &mut cursor);
    assert!(!world.markets[0].open_road, "town 0 should be closed");
    assert!(world.markets[1].open_road, "unblocked town 1 must remain open");
    assert_eq!(r1.towns_closed, 1);
    assert_eq!(r1.towns_reopened, 0);
    assert_eq!(society.ledger.delta_cents(), 0);

    society.step_hour(&graph);
    let r2 = graph.sync_bidirectional(&mut world, &mut society, &mut cursor);
    assert!(world.markets[0].open_road, "town 0 should reopen after dispatch");
    assert!(world.markets[1].open_road, "town 1 stays open");
    assert_eq!(r2.towns_reopened, 1);
    assert_eq!(society.ledger.delta_cents(), 0);
}

#[test]
fn chronicle_major_events_broadcast_and_oversized_cursor_never_panics() {
    let mut world = World::small(13);
    let graph = LivingLandRoadGraph::from_world(&world);
    let mut society = SocietyState::new(&graph, ledger_from_world_with_markets(&world));
    let mut cursor = LivingSyncCursor {
        last_event: world.book.events.len(),
        last_media_id: 0,
    };

    let shop = world.land.in_town(0, PlaceKind::Diner).next();
    let who = (0..world.beings.len() as Id)
        .find(|&id| world.is_person(id))
        .unwrap_or(0);
    for what in [What::Crashed, What::Strike, What::WentUnder, What::Mugged] {
        world.book.add(Event {
            when: world.now,
            what,
            who,
            other: None,
            place: shop,
            cause: 0,
            n: 0,
        });
    }

    let r = graph.sync_bidirectional(&mut world, &mut society, &mut cursor);
    assert_eq!(r.chronicle_broadcasts, 4);
    assert!(r.venue_rumors_injected > 0);
    let active = society.media.active_in(0);
    assert!(active.iter().any(|m| m.kind == MemeKind::TrafficAlert));
    assert!(active.iter().any(|m| m.kind == MemeKind::News));
    assert!(active.iter().any(|m| m.kind == MemeKind::Rumor));
    assert_eq!(society.ledger.delta_cents(), 0);

    // Oversized cursor (as after truncation/reset) clamps safely without panicking.
    let mut huge_cursor = LivingSyncCursor {
        last_event: usize::MAX,
        last_media_id: u32::MAX,
    };
    let _ = graph.sync_bidirectional(&mut world, &mut society, &mut huge_cursor);
    assert_eq!(huge_cursor.last_event, world.book.events.len());
    assert_eq!(huge_cursor.last_media_id, society.media.next_id().saturating_sub(1));

    // Empty world never panics.
    let mut empty_world = World::empty(Land::default(), 1);
    let empty_graph = LivingLandRoadGraph::from_world(&empty_world);
    let empty_ledger = ledger_from_world_with_markets(&empty_world);
    assert_eq!(empty_ledger.depot_stock_units, 0);
    assert_eq!(empty_ledger.delta_cents(), 0);
    let mut empty_society = SocietyState::new(&empty_graph, empty_ledger);
    let mut empty_cursor = LivingSyncCursor::default();
    let empty_report =
        empty_graph.sync_bidirectional(&mut empty_world, &mut empty_society, &mut empty_cursor);
    assert_eq!(empty_report, LivingCouplerReport::default());
}

#[test]
fn wage_day_multi_town_deterministic_and_bounded() {
    let make_county = || {
        let mut w = World::county(19, 3, 18);
        for (i, p) in w.folk.iter_mut().enumerate() {
            if p.job.is_none() && i % 2 == 0 {
                p.skill = [0.0; Trade::COUNT];
            }
        }
        w.advance(22 * DAY);
        w
    };

    let a = make_county();
    let b = make_county();

    assert_eq!(a.markets.len(), 3);
    assert_eq!(a.markets.len(), b.markets.len());
    for town in 0..a.markets.len() {
        for trade in Trade::ALL {
            let ti = trade as usize;
            let wa = a.markets[town].wage[ti];
            let wb = b.markets[town].wage[ti];
            assert_eq!(
                wa.to_bits(),
                wb.to_bits(),
                "town {town} trade {trade:?} wage must be deterministic across identical runs"
            );
            assert!(
                wa.is_finite() && (0.75..=1.5).contains(&wa),
                "town {town} trade {trade:?} wage multiplier out of bounds: {wa}"
            );
            let cents = a.wage(town as u16, trade);
            assert!(cents > 0, "town {town} trade {trade:?} wage must be positive: {cents}");
        }
    }

    let pays_a: Vec<_> = a
        .book
        .events
        .iter()
        .filter(|e| e.what == What::PaysMore)
        .copied()
        .collect();
    let pays_b: Vec<_> = b
        .book
        .events
        .iter()
        .filter(|e| e.what == What::PaysMore)
        .copied()
        .collect();
    assert_eq!(pays_a, pays_b, "PaysMore chronicle events must be bit-identical");

    // Zero-town world advances past weekly rent_day/wage_day with zero panics.
    let mut zero_town = World::empty(Land::default(), 5);
    zero_town.advance(8 * DAY);
    assert!(zero_town.markets.is_empty());
}
