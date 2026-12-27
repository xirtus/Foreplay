//! A food web has to be able to feed itself, on paper and alive.

use bevy_math::Vec2;
use foreplay_eris::living::{
    World,
    land::{Land, PlaceKind, Spot},
    life::*,
    nature::YEAR,
    story::What,
    web::{FOREST, Food, MONTEREY, SAVANNA, SWAMP, Web},
};

/// Everybody of every country.
fn all() -> impl Iterator<Item = (&'static Web, &'static foreplay_eris::living::web::Member)> {
    [&FOREST, &SWAMP, &SAVANNA, &MONTEREY]
        .into_iter()
        .flat_map(|w| w.members.iter().map(move |m| (w, m)))
}

#[test]
fn shares_add_up_and_name_only_who_is_there() {
    for (web, m) in all() {
        let sum: f32 = m.eats.iter().map(|e| e.1).sum();
        assert!((sum - 1.0).abs() < 1e-3, "{:?} eats {sum}", m.species);
        for (food, _) in m.eats {
            if let Food::Of(s) = *food {
                assert!(web.member(s).is_some(), "{:?} eats {s:?}", m.species);
            }
        }
    }
}

#[test]
fn hunters_ask_for_no_more_than_grows_back() {
    // The bay is open: its hunters pass through and eat elsewhere for the rest of the time.
    for a in [&FOREST, &SWAMP, &SAVANNA].iter().flat_map(|w| w.ledger()) {
        let part = a.asked / a.there;
        println!(
            "{:?}: {:.0} of {:.0} kg, {part:.2}",
            a.food, a.asked, a.there
        );
        assert!(part < 1.0, "{:?} is eaten up: {part}", a.food);
    }
    // Without hares, their hunters would have to live on deer, and could not.
    let ledger = FOREST.ledger();
    let of = |s| ledger.iter().find(|a| a.food == Food::Of(s)).unwrap();
    let (deer, hares) = (of(Species::Deer), of(Species::Rabbit));
    assert!(deer.asked + hares.asked > deer.there);
}

#[test]
fn what_the_web_says_the_animals_do() {
    // Whoever lives on a kind also hunts it, or cleans up after others.
    for (_, m) in all() {
        for (food, part) in m.eats {
            if let Food::Of(s) = *food {
                let hunts = m.species.nature().prey.iter().any(|p| p.0 == s);
                assert!(
                    hunts || m.cleans,
                    "{:?} never gets {s:?} ({part})",
                    m.species
                );
            }
        }
        assert_eq!(m.cleans, m.species.nature().scavenges, "{:?}", m.species);
    }
}

fn forest(seed: u64) -> World {
    country("the forest", &FOREST, seed)
}

fn country(name: &'static str, web: &'static Web, seed: u64) -> World {
    let mut spots = Vec::new();
    let mut add = |kind, name, x: f32, y: f32| {
        spots.push(Spot {
            kind,
            name,
            pos: Vec2::new(x, y),
            size: 40.0,
        });
    };
    for i in 0..4 {
        let x = i as f32 * 1000.0;
        add(PlaceKind::Woods, "the spruces", x, 0.0);
        add(PlaceKind::Woods, "the birches", x + 400.0, 900.0);
        add(PlaceKind::Woods, "the old wood", x + 200.0, 2600.0);
        add(PlaceKind::Meadow, "the clearing", x + 500.0, 300.0);
        add(PlaceKind::Meadow, "the burn", x + 100.0, 1800.0);
        add(PlaceKind::Meadow, "the river flat", x + 600.0, 2200.0);
    }
    add(PlaceKind::Waterhole, "the beaver pond", 900.0, 1300.0);
    add(PlaceKind::Waterhole, "the creek", 2600.0, 1200.0);
    add(PlaceKind::Ridge, "the crag", 1500.0, 3200.0);
    add(PlaceKind::Ridge, "the scree", 3300.0, 3100.0);
    World::inhabit(Land::country(name, &spots), web, 16.0, seed)
}

#[test]
fn the_forest_lives_for_years() {
    lives_for_years("the forest", &FOREST);
}

#[test]
fn the_swamp_lives_for_years() {
    lives_for_years("the swamp", &SWAMP);
}

#[test]
fn the_savanna_lives_for_years() {
    lives_for_years("the savanna", &SAVANNA);
}

fn lives_for_years(name: &'static str, web: &'static Web) {
    const SEEDS: u64 = 6;
    let mut lost = [0; Species::ALL.len()];
    for seed in 1..=SEEDS {
        let mut w = country(name, web, seed);
        w.advance(3 * YEAR * DAY);
        let mut line = String::new();
        for m in web.members {
            let (s, n) = (m.species, w.count(0, m.species));
            line += &format!("{} {n}/{} ", s.nature().name, w.carries(0, s));
            lost[s as usize] += usize::from(n == 0);
            assert!(n <= w.carries(0, s) * 2 + 4, "{s:?}: {n}");
        }
        let starved = w.book.events.iter().filter(|e| e.what == What::Starved);
        let killed = w.book.events.iter().filter(|e| e.what == What::Killed);
        println!(
            "{line} starved {} killed {}",
            starved.count(),
            killed.count()
        );
    }
    for m in web.members {
        let n = lost[m.species as usize];
        assert!(
            n * 2 < SEEDS as usize,
            "{:?} is gone from {n} of them",
            m.species
        );
    }
}

#[test]
fn a_folded_forest_still_knows_what_it_carries() {
    let w = forest(3);
    let carries = w.carries(0, Species::Elk);
    let land = w.land.clone();
    let back = World::unfold(land, &w.fold());
    assert!(carries > 0);
    assert_eq!(back.carries(0, Species::Elk), carries);
}
