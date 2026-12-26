//! Nature is an economy: what one eats, another misses.

use bevy_math::Vec2;
use foreplay_eris::living::nature::{Season, YEAR};
use foreplay_eris::living::{
    World,
    land::{Land, PlaceKind, Spot},
    life::*,
    story::What,
};

fn count(w: &World, what: What) -> usize {
    w.book.events.iter().filter(|e| e.what == what).count()
}

fn waters(w: &World) -> Vec<usize> {
    (0..w.land.places.len())
        .filter(|&p| w.land.places[p].kind == PlaceKind::Waterhole)
        .collect()
}

#[test]
fn nature_keeps_its_balance_for_years() {
    let mut w = World::small(1);
    w.advance(3 * YEAR * DAY);
    for s in [Species::Deer, Species::Rabbit, Species::Owl, Species::Bear] {
        assert!(w.count(0, s) > 0, "no {s:?} left");
    }
    for p in waters(&w) {
        let s = &w.land.places[p].small;
        assert!(s.fish > s.fish_max * 0.4, "{} fish left", s.fish);
        assert!(s.run > s.fish_max * 0.3, "{} salmon come back", s.run);
    }
    for k in [
        What::CaughtMice,
        What::CaughtFish,
        What::StoodGround,
        What::Clashed,
        What::Bonded,
        What::Born,
    ] {
        assert!(count(&w, k) > 0, "never {k:?}");
    }
}

#[test]
fn bears_fish_when_the_salmon_run_and_sleep_through_the_winter() {
    let (mut run, mut other) = (0, 0);
    let (mut asleep, mut up) = (0, 0);
    for seed in 1..13 {
        let mut w = World::small(seed);
        for _ in 0..YEAR * 24 {
            w.advance(HOUR);
            if w.season() == Season::Winter {
                for b in &w.beings {
                    if b.alive && b.soul == Soul::Animal(Species::Bear) {
                        if b.act == Act::Rest {
                            asleep += 1;
                        } else {
                            up += 1;
                        }
                    }
                }
            }
        }
        for e in w.book.events.iter().filter(|e| e.what == What::CaughtFish) {
            if Season::at(e.when) == Season::Autumn {
                run += 1;
            } else {
                other += 1;
            }
        }
    }
    // Autumn is a quarter of the year, so this is at least twice as often a day. Over 60
    // worlds half of all the catches are in autumn; 12 worlds stray a few percent from that.
    assert!(run * 3 > other * 2, "{run} in autumn, {other} in the rest");
    assert!(asleep > up * 9, "asleep {asleep}, up {up}");
}

#[test]
fn no_mice_no_owls() {
    let owls = |mice: bool| {
        let mut w = World::small(4);
        for _ in 0..40 {
            if !mice {
                for p in &mut w.land.places {
                    p.small.mice = 0.0;
                    p.small.mice_max = 0.0;
                }
            }
            w.advance(DAY);
        }
        let dead = w
            .beings
            .iter()
            .filter(|b| !b.alive && b.soul == Soul::Animal(Species::Owl));
        dead.count()
    };
    assert_eq!(owls(true), 0);
    assert!(owls(false) > 0);
}

#[test]
fn an_empty_lake_is_noticed_and_a_plane_brings_young_fish() {
    let mut w = World::small(3);
    for p in waters(&w) {
        let s = &mut w.land.places[p].small;
        s.fish = 5.0;
        s.run = 0.0;
    }
    w.advance((YEAR + 5) * DAY);
    assert!(count(&w, What::FishedOut) > 0);
    let e = w
        .book
        .events
        .iter()
        .find(|e| e.what == What::Restocked)
        .expect("no plane came");
    assert_eq!(w.book.events[e.cause as usize].what, What::FishedOut);
}

#[test]
fn the_one_that_lost_remembers_who_won() {
    let mut w = World::small(2);
    w.advance(20 * DAY);
    let e = w
        .book
        .events
        .iter()
        .rfind(|e| {
            e.what == What::StoodGround && e.other.is_some_and(|o| w.beings[o as usize].alive)
        })
        .expect("nobody stood their ground");
    assert!(w.regard(e.other.unwrap(), e.who) < 0.0);
}

fn ravine() -> World {
    let spot = |kind, name, x, y| Spot {
        kind,
        name,
        pos: Vec2::new(x, y),
        size: 12.0,
    };
    World::country(
        Land::country(
            "the ravine",
            &[
                spot(PlaceKind::Waterhole, "the plunge pool", 0.0, -20.0),
                spot(PlaceKind::Woods, "the beeches", 60.0, 10.0),
                spot(PlaceKind::Woods, "the hornbeams", -70.0, 0.0),
                spot(PlaceKind::Meadow, "the clearing", 40.0, 120.0),
                spot(PlaceKind::Ridge, "the crag", -20.0, -160.0),
            ],
        ),
        5,
    )
}

#[test]
fn a_game_brings_its_own_country() {
    let mut w = ravine();
    w.advance(YEAR * DAY);
    assert!(w.folk.is_empty());
    for s in [Species::Deer, Species::Rabbit, Species::Owl] {
        assert!(w.count(0, s) > 0, "no {s:?} left");
    }
    assert!(count(&w, What::Killed) > 0);
}

#[test]
fn animals_run_from_the_player_and_remember_the_place() {
    let mut w = ravine();
    let ran = loop {
        w.advance(10 * MINUTE);
        assert!(w.now < 5 * DAY, "nobody was ever at the pool");
        let ran = w.startle(Vec2::new(0.0, -20.0), 14.0);
        if !ran.is_empty() {
            break ran;
        }
    };
    for i in ran {
        let b = &w.beings[i as usize];
        assert!(b.trip.is_some() || b.at != 0);
        assert!(b.fear.iter().any(|f| f.0 == 0));
    }
}
