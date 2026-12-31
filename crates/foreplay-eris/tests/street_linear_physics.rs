// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Linear-time watched street physics verification: deterministic bit-exact
//! repeatability, zero NaN/non-finite motion invariants, `iter_car_roads`
//! consistency, and dense multi-town coverage across passing, junctions,
//! staged brake-checks, and collisions.

use bevy_math::Vec2;
use foreplay_eris::living::{World, land::PlaceKind, life::*, story::What};

#[derive(Clone, Debug, PartialEq, Eq)]
struct CarSnapshot {
    id: Id,
    pos_x: u32,
    pos_y: u32,
    heading_x: u32,
    heading_y: u32,
    speed: u32,
    road: Option<u32>,
    horn: bool,
    throttle: u32,
    brake: u32,
    steer: u32,
    brake_lights: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct StreetSnapshot {
    street_time_bits: u32,
    chronicle_len: usize,
    crashes: usize,
    went_round: usize,
    peak_cars: usize,
    cars: Vec<CarSnapshot>,
}

fn town_centre(w: &World, town: u16) -> Vec2 {
    let p = w
        .land
        .in_town(town, PlaceKind::Bar)
        .next()
        .expect("town should have a bar");
    w.land.places[p as usize].pos
}

fn assert_street_invariants(w: &World) {
    let road_count = w.land.roads.len();
    let car_roads: Vec<(Id, u32)> = w.street.iter_car_roads().collect();
    assert_eq!(
        car_roads.len(),
        w.street.cars.len(),
        "every watched car must expose a valid current_road"
    );
    for (car, &(id, road)) in w.street.cars.iter().zip(&car_roads) {
        assert_eq!(id, car.id);
        assert_eq!(car.current_road(), Some(road));
        assert!(
            (road as usize) < road_count,
            "car {id} road edge {road} out of bounds ({road_count})"
        );
        assert!(
            car.speed.is_finite() && car.speed >= 0.0,
            "car {id} has invalid speed {}",
            car.speed
        );
        let Some((pos, heading)) = w.street.place_of(id, &w.land) else {
            panic!("place_of returned None for active car {id}");
        };
        assert!(
            pos.x.is_finite() && pos.y.is_finite(),
            "car {id} has non-finite position {pos:?}"
        );
        assert!(
            heading.x.is_finite() && heading.y.is_finite(),
            "car {id} has non-finite heading {heading:?}"
        );
        let ctrl = car.controls();
        assert!(
            ctrl.throttle.is_finite() && (0.0..=1.0).contains(&ctrl.throttle),
            "car {id} invalid throttle {}",
            ctrl.throttle
        );
        assert!(
            ctrl.brake.is_finite() && (0.0..=1.0).contains(&ctrl.brake),
            "car {id} invalid brake {}",
            ctrl.brake
        );
        assert!(
            ctrl.steer.is_finite() && (-1.0..=1.0).contains(&ctrl.steer),
            "car {id} invalid steer {}",
            ctrl.steer
        );
        assert_eq!(ctrl.horn, car.horn);
    }
}

fn snapshot_street(w: &World, peak_cars: usize) -> StreetSnapshot {
    let crashes = w
        .book
        .events
        .iter()
        .filter(|e| matches!(e.what, What::Crashed | What::CrashedAlone))
        .count();
    let went_round = w
        .book
        .events
        .iter()
        .filter(|e| e.what == What::WentRound)
        .count();
    let cars = w
        .street
        .cars
        .iter()
        .map(|car| {
            let (pos, heading) = w
                .street
                .place_of(car.id, &w.land)
                .expect("active car must have place");
            let ctrl = car.controls();
            CarSnapshot {
                id: car.id,
                pos_x: pos.x.to_bits(),
                pos_y: pos.y.to_bits(),
                heading_x: heading.x.to_bits(),
                heading_y: heading.y.to_bits(),
                speed: car.speed.to_bits(),
                road: car.current_road(),
                horn: car.horn,
                throttle: ctrl.throttle.to_bits(),
                brake: ctrl.brake.to_bits(),
                steer: ctrl.steer.to_bits(),
                brake_lights: ctrl.brake_lights,
            }
        })
        .collect();
    StreetSnapshot {
        street_time_bits: w.street.time.to_bits(),
        chronicle_len: w.book.events.len(),
        crashes,
        went_round,
        peak_cars,
        cars,
    }
}

fn run_small_watched_30s(seed: u64) -> StreetSnapshot {
    let mut w = World::small(seed);
    let spot = town_centre(&w, 0);
    w.advance(6 * HOUR + 45 * MINUTE);
    w.watch(Some((spot, 700.0)));
    for _ in 0..3600 {
        w.advance(1);
        if !w.street.cars.is_empty() {
            break;
        }
    }
    assert!(
        !w.street.cars.is_empty(),
        "expected watched World::small({seed}) to spawn active cars"
    );

    let t0 = w.street.time;
    let mut peak_cars = w.street.cars.len();
    // 30 game seconds at pace = 1.0 executes 30 * 8 = 240 drive_step ticks.
    for _ in 0..30 {
        w.advance(1);
        assert_street_invariants(&w);
        peak_cars = peak_cars.max(w.street.cars.len());
    }
    assert!(
        (w.street.time - t0 - 30.0).abs() < 1e-4,
        "expected 30.0s (240 steps) of watched street time, got {}",
        w.street.time - t0
    );
    snapshot_street(&w, peak_cars)
}

#[test]
fn small_town_watched_240_steps_is_bit_exact_and_finite() {
    let first = run_small_watched_30s(7);
    let second = run_small_watched_30s(7);
    assert_eq!(first, second, "watched World::small(7) must be bit-exact");
    assert!(first.peak_cars > 0);
}

fn run_multi_town_heavy_traffic_30s(seed: u64) -> StreetSnapshot {
    // Three towns of 90 homes never have more than 4 cars on the road at once in these hours.
    let mut w = World::county(seed, 3, 300);
    w.rules.mishaps = 8.0;
    w.advance(6 * HOUR + 45 * MINUTE);
    w.watch(Some((Vec2::ZERO, 1.0e5)));
    for _ in 0..3600 {
        w.advance(1);
        if w.street.cars.len() >= 10 {
            break;
        }
    }
    assert!(
        w.street.cars.len() >= 10,
        "expected dense multi-town traffic (>= 10 cars), got {}",
        w.street.cars.len()
    );

    let t0 = w.street.time;
    let mut peak_cars = w.street.cars.len();
    // 30 game seconds at pace = 1.0 executes 240 drive_step ticks under dense load.
    for _ in 0..30 {
        w.advance(1);
        assert_street_invariants(&w);
        peak_cars = peak_cars.max(w.street.cars.len());
    }
    assert!(
        (w.street.time - t0 - 30.0).abs() < 1e-4,
        "expected 30.0s (240 steps) of multi-town watched street time, got {}",
        w.street.time - t0
    );
    snapshot_street(&w, peak_cars)
}

#[test]
fn multi_town_heavy_traffic_240_steps_is_bit_exact_and_consistent() {
    let first = run_multi_town_heavy_traffic_30s(17);
    let second = run_multi_town_heavy_traffic_30s(17);
    assert_eq!(
        first, second,
        "multi-town heavy-traffic watched run must be bit-exact"
    );
    assert!(first.peak_cars >= 10);
}

fn run_passing_and_obstruction_scenario(seed: u64) -> StreetSnapshot {
    let mut w = World::small(seed);
    w.rules.mishaps = 0.0;
    let spot = town_centre(&w, 0);
    w.advance(7 * HOUR + 15 * MINUTE);
    w.watch(Some((spot, 700.0)));

    let mut peak_cars = 0usize;
    let mut event_cursor = w.book.events.len();
    let mut went_round = false;
    for second in 0..3 * 3600 {
        w.advance(1);
        if second % 180 == 0 && !w.street.cars.iter().any(|c| c.speed < 0.5) {
            w.street.player = None;
        }
        if w.street.player.is_none()
            && let Some(c) = w.street.cars.iter().find(|c| c.speed > 6.0)
            && let Some((p, h)) = w.street.place_of(c.id, &w.land)
        {
            w.street.player = Some(p + h * 45.0);
        }
        if second % 15 == 0 {
            assert_street_invariants(&w);
        }
        peak_cars = peak_cars.max(w.street.cars.len());
        for ev in &w.book.events[event_cursor..] {
            if ev.what == What::WentRound {
                went_round = true;
            }
        }
        event_cursor = w.book.events.len();
        if went_round {
            assert_street_invariants(&w);
            break;
        }
    }
    assert!(went_round, "expected active passing around blocked lane");
    snapshot_street(&w, peak_cars)
}

#[test]
fn active_passing_around_obstruction_is_deterministic() {
    let first = run_passing_and_obstruction_scenario(7);
    let second = run_passing_and_obstruction_scenario(7);
    assert_eq!(first, second, "passing scenario must be bit-exact");
    assert!(first.went_round > 0);
}

fn run_dense_junctions_and_bumps_scenario(seed: u64) -> StreetSnapshot {
    let mut w = World::county(seed, 2, 120);
    w.rules.pace = 24.0;
    w.rules.mishaps = 20.0;
    w.advance(6 * HOUR + 45 * MINUTE);
    // Prime half the drivers for brake-check behavior to exercise wants_a_bump
    // follower scans alongside normal distracted collisions and junctions.
    for (idx, p) in w.folk.iter_mut().enumerate() {
        if idx % 2 == 0 {
            (p.nature.honest, p.nature.kind, p.nature.bold) = (0.1, 0.2, 0.7);
            (p.staged, p.car_broken) = (0, false);
            p.money = p.money.min(3_000);
        }
    }
    w.watch(Some((Vec2::ZERO, 1.0e5)));

    let mut peak_cars = 0usize;
    let mut steps = 0usize;
    let mut event_cursor = w.book.events.len();
    let mut crashes = 0usize;
    for second in 0..3 * DAY {
        w.advance(1);
        steps += 1;
        peak_cars = peak_cars.max(w.street.cars.len());
        if second % 60 == 0 {
            assert_street_invariants(&w);
        }
        for ev in &w.book.events[event_cursor..] {
            if matches!(ev.what, What::Crashed | What::CrashedAlone) {
                crashes += 1;
            }
        }
        event_cursor = w.book.events.len();
        if crashes > 0 && steps >= 240 && peak_cars >= 10 {
            assert_street_invariants(&w);
            break;
        }
    }
    assert!(
        crashes > 0,
        "expected dense multi-town scenario to produce collisions (peak_cars={peak_cars})"
    );
    snapshot_street(&w, peak_cars)
}

#[test]
fn dense_junctions_and_bumps_are_bit_exact() {
    let first = run_dense_junctions_and_bumps_scenario(7);
    let second = run_dense_junctions_and_bumps_scenario(7);
    assert_eq!(
        first, second,
        "dense multi-town junctions and bumps scenario must be bit-exact"
    );
    assert!(first.crashes > 0);
    assert!(first.peak_cars >= 10);
}
