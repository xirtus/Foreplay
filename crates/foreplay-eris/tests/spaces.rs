//! Many spaces under one roof, each with its own reason.

use foreplay_eris::living::{World, land::PlaceKind, life::*, player::Do, story::What};

fn count(w: &World, what: What) -> usize {
    w.book.events.iter().filter(|e| e.what == what).count()
}

#[test]
fn one_building_holds_many_lives() {
    let mut w = World::small(1);
    let house = w.land.houses[0].clone();
    let spot = w.land.places[house.places.start as usize].pos;
    let mut kinds = Vec::new();
    for p in house.places.clone() {
        let place = &w.land.places[p as usize];
        assert_eq!((place.pos, place.house), (spot, Some(0)));
        assert!(w.estate(p).is_some(), "{} has no owner", place.name);
        if !kinds.contains(&place.kind) {
            kinds.push(place.kind);
        }
    }
    assert!(kinds.len() >= 5, "{kinds:?}");
    // On a weekday morning people work there; at night the hotel has guests.
    let (mut busy, mut slept) = (0, 0);
    for _ in 0..30 {
        w.advance(11 * HOUR);
        busy += house
            .places
            .clone()
            .flat_map(|p| w.land.places[p as usize].here.clone())
            .filter(|&i| w.beings[i as usize].act == Act::Work)
            .count();
        w.advance(9 * HOUR);
        slept += u32::from(w.guests(house.places.start));
        w.advance(4 * HOUR);
    }
    assert!(busy > 60 && slept > 60, "{busy} at work, {slept} guests");
}

#[test]
fn ideas_become_things_or_do_not() {
    let (mut took, mut done, mut left) = (0, 0, 0);
    for seed in 1..=4 {
        let mut w = World::small(seed);
        let all = w.all_money();
        w.advance(240 * DAY);
        assert_eq!(w.all_money(), all);
        took += count(&w, What::TookStudio);
        done += count(&w, What::Finished);
        left += count(&w, What::GaveUp);
        for p in &w.projects {
            assert!(w.project(p.who).is_some());
        }
    }
    assert!(
        took > 8 && done > 4 && done + left <= took,
        "{took} {done} {left}"
    );
}

#[test]
fn the_player_can_have_an_idea_too() {
    let mut w = World::small(1);
    w.advance(10 * HOUR);
    let id = w.join(0, "Robin Vale", 40);
    let studio = w
        .land
        .in_town(0, PlaceKind::Studio)
        .find(|&s| w.projects.iter().all(|p| p.place != s))
        .unwrap();
    w.player_enters(studio);
    assert!(w.choose(Do::Studio(studio)));
    assert!(w.choose(Do::Act(Act::Make, 3 * HOUR)));
    w.advance(4 * HOUR);
    assert!(w.project(id).unwrap().done > 2.0);
}
