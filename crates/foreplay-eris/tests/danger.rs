//! Places people are afraid of, and living off the land.

use foreplay_eris::living::{
    World,
    land::{Leg, PlaceKind},
    life::*,
    story::What,
};

fn count(w: &World, k: What) -> usize {
    w.book
        .events
        .numbered()
        .filter(|(_, e)| e.what == k)
        .count()
}

/// Whether the ends of a way are joined without `bad`.
fn there_is_another(w: &World, way: &[Leg], bad: u32) -> bool {
    let (first, last) = (way[0].road, way[way.len() - 1].road);
    let ends = |r: u32| [w.land.roads[r as usize].a, w.land.roads[r as usize].b];
    let mut seen = ends(first).to_vec();
    let mut i = 0;
    while let Some(&n) = seen.get(i) {
        for &r in &w.land.joins[n as usize] {
            let next = w.land.far_end(r, n);
            if ![first, last, bad].contains(&r) && !seen.contains(&next) {
                seen.push(next);
            }
        }
        i += 1;
    }
    ends(last).iter().any(|n| seen.contains(n))
}

/// The way round is a real way: it starts and ends where it should, holds together,
/// and keeps off the street in question.
#[test]
fn the_way_round_keeps_off_the_street() {
    let mut w = World::small(4);
    let places: Vec<u32> = (0..w.land.places.len() as u32).step_by(7).collect();
    let (mut round, mut same) = (0, 0);
    for &a in &places {
        for &b in &places {
            let straight = w.land.route(a, b);
            if straight.len() < 4 {
                continue;
            }
            let bad = straight[1].road;
            let legs = w
                .land
                .route_round(a, b, |r| if r == bad { 1000.0 } else { 1.0 });
            assert_eq!(legs.first().map(|l| l.s0), straight.first().map(|l| l.s0));
            assert_eq!(legs.last().map(|l| l.s1), straight.last().map(|l| l.s1));
            for two in legs.windows(2) {
                let end = w.land.on_road(two[0].road, two[0].s1);
                let start = w.land.on_road(two[1].road, two[1].s0);
                assert!(end.distance(start) < 0.5, "{a} to {b} has a gap");
            }
            if legs.iter().any(|l| l.road == bad) {
                assert!(!there_is_another(&w, &straight, bad), "{a} to {b}");
                same += 1;
            } else {
                round += 1;
            }
        }
    }
    assert!(round > 30, "{round} round, {same} had no other way");
}

/// Somebody who was robbed at the bar goes there less than before.
#[test]
fn fear_keeps_people_away() {
    let evenings = |afraid: bool| {
        let mut nights = 0;
        for seed in [2, 5, 8] {
            let mut w = World::small(seed);
            w.advance(5 * DAY);
            let bar = (0..w.land.places.len() as u32)
                .find(|&p| w.land.places[p as usize].kind == PlaceKind::Bar)
                .unwrap();
            for _ in 0..10 * 24 {
                for b in &mut w.beings {
                    if afraid && matches!(b.soul, Soul::Person(_)) {
                        b.fear = vec![(bar, 1.0)];
                    }
                    nights += u32::from(b.alive && b.act == Act::Bar && b.trip.is_none());
                }
                w.advance(HOUR);
            }
        }
        nights
    };
    let (calm, afraid) = (evenings(false), evenings(true));
    assert!(afraid * 2 < calm, "{afraid} instead of {calm}");
}

/// Danger, berries and game change what people do, and bears are part of it.
#[test]
fn people_live_with_danger_and_off_the_land() {
    let (mut walked, mut toll, mut berries, mut game, mut bears) = (0, 0, 0, 0, 0);
    let mut winter = 0;
    for seed in [1, 3, 7, 11] {
        let mut w = World::small(seed);
        w.advance(100 * DAY);
        walked += count(&w, What::WalkedHome);
        toll += count(&w, What::Threatened);
        berries += count(&w, What::Gathered);
        game += count(&w, What::ShotGame);
        bears += count(&w, What::Scared) + count(&w, What::Mauled);
        winter += w
            .book
            .events
            .numbered()
            .filter(|(_, e)| e.what == What::Gathered && e.when / DAY % 48 > 44)
            .count();
    }
    assert!(
        walked > 10 && toll > 5,
        "{walked} walked home, {toll} tolls"
    );
    assert!(
        berries > 100 && game > 10 && bears > 5,
        "{berries} {game} {bears}"
    );
    assert_eq!(winter, 0, "no berries under the snow");
}

/// Where something happened in the afternoon, people come at other hours instead of not at all.
#[test]
fn people_learn_the_hour() {
    // Visits to parks from 15 to 18 o'clock, and at all other hours.
    let visits = |hours: Option<[u8; 8]>| {
        let mut n = [0u32; 2];
        for seed in [2, 5, 8, 11] {
            let mut w = World::small(seed);
            w.advance(5 * DAY);
            let parks: Vec<u32> = (0..w.land.places.len() as u32)
                .filter(|&p| w.land.places[p as usize].kind == PlaceKind::Park)
                .collect();
            for _ in 0..10 * 24 {
                for b in &mut w.beings {
                    if !matches!(b.soul, Soul::Person(_)) {
                        continue;
                    }
                    if let Some(h) = hours {
                        b.fear = parks.iter().map(|&p| (p, 0.9)).collect();
                        b.bad_hours = parks.iter().map(|&p| (p, h)).collect();
                    }
                    let there = b.alive && b.trip.is_none() && parks.contains(&b.at);
                    let bad = (15.0..18.0).contains(&hour(w.now));
                    n[usize::from(!bad)] += u32::from(there);
                }
                w.advance(HOUR);
            }
        }
        n
    };
    let calm = visits(None);
    let learned = visits(Some([0, 0, 0, 0, 0, 255, 0, 0]));
    println!("calm {calm:?}, learned {learned:?}");
    let left = [0, 1].map(|k| f64::from(learned[k]) / f64::from(calm[k]));
    assert!(left[0] < 0.6, "{left:?} of the visits left");
    assert!(left[1] > 0.7, "{left:?} of the visits left");
}
