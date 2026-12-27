//! Monterey Bay, for years: who eats whom, in which month, and who gets out of whose way.

use bevy_math::Vec2;
use foreplay_eris::living::{
    World,
    land::{Land, PlaceKind, Spot},
    life::*,
    nature::YEAR,
    sea::month,
    story::What,
    web::MONTEREY,
};
use std::collections::BTreeMap;

fn bay(seed: u64) -> World {
    let mut spots = Vec::new();
    let mut add = |kind, name, x: f32, y: f32| {
        spots.push(Spot {
            kind,
            name,
            pos: Vec2::new(x, y),
            size: 60.0,
        });
    };
    add(PlaceKind::Rocks, "the point", 0.0, 0.0);
    add(PlaceKind::Rocks, "the breakwater", 2600.0, 400.0);
    add(PlaceKind::Rocks, "the long beach", 5200.0, 0.0);
    add(PlaceKind::Kelp, "the kelp forest", 500.0, 700.0);
    add(PlaceKind::Kelp, "the cove", 3300.0, 600.0);
    add(PlaceKind::Shallows, "the sandbar", 1500.0, 1300.0);
    add(PlaceKind::Shallows, "the river mouth", 4300.0, 1200.0);
    add(PlaceKind::Deep, "the canyon's edge", 2000.0, 3000.0);
    add(PlaceKind::Deep, "the canyon", 3500.0, 4200.0);
    add(PlaceKind::Offshore, "the open ocean", 3000.0, 12_000.0);
    World::inhabit(Land::country("the bay", &spots), &MONTEREY, 16.0, seed)
}

#[test]
fn the_bay_lives_by_its_calendar() {
    const YEARS: Time = 3;
    let mut kills: BTreeMap<(usize, usize), u32> = BTreeMap::new();
    let mut calves = [0; 13];
    let mut orca = 0;
    let (mut cleared, mut between, mut bitten) = (0, 0, 0);
    let mut lost = BTreeMap::new();
    for seed in 1..=6 {
        let mut w = bay(seed);
        w.advance(YEARS * YEAR * DAY);
        let of = |i: Id| match w.beings[i as usize].soul {
            Soul::Animal(s) => s,
            Soul::Person(_) => unreachable!(),
        };
        for e in &w.book.events {
            let Some(o) = e.other else { continue };
            match (e.what, of(e.who), of(o)) {
                (What::Killed, h, p) => {
                    *kills.entry((h as usize, p as usize)).or_default() += 1;
                    if h == Species::Orca {
                        orca += 1;
                    }
                    if p == Species::GreyWhale {
                        calves[month(e.when)] += 1;
                    }
                    bitten += u32::from((h, p) == (Species::WhiteShark, Species::SeaOtter));
                }
                (What::StoodGround, Species::Orca, Species::WhiteShark) => cleared += 1,
                (What::StoodGround, Species::Humpback, Species::Orca) => between += 1,
                _ => {}
            }
        }
        let line: Vec<_> = MONTEREY
            .members
            .iter()
            .map(|m| {
                let n = w.count(0, m.species);
                *lost.entry(m.species).or_insert(0) += usize::from(n == 0);
                format!(
                    "{} {n}/{}",
                    m.species.nature().name,
                    w.carries(0, m.species)
                )
            })
            .collect();
        println!("{}", line.join(", "));
    }
    for (&(h, p), n) in &kills {
        println!("{:?} killed {:?}: {n}", Species::ALL[h], Species::ALL[p]);
    }
    println!(
        "calves by month {:?}; {cleared} sharks driven out, {between} times a humpback came between, {bitten} otters bitten",
        &calves[1..]
    );
    // Measured: 48 of 100 are sea lions, 22 grey whale calves.
    let share = |p: Species| {
        let n = kills
            .get(&(Species::Orca as usize, p as usize))
            .copied()
            .unwrap_or(0);
        n as f32 / orca as f32
    };
    println!(
        "orcas: {orca} kills, sea lions {:.2}, calves {:.2}, elephant seals {:.2}, harbour seals {:.2}, dolphins {:.2}",
        share(Species::SeaLion),
        share(Species::GreyWhale),
        share(Species::ElephantSeal),
        share(Species::HarborSeal),
        share(Species::Dolphin)
    );
    assert!((0.3..0.7).contains(&share(Species::SeaLion)));
    assert!((0.08..0.4).contains(&share(Species::GreyWhale)));
    assert_eq!(
        calves.iter().sum::<u32>(),
        calves[3] + calves[4] + calves[5]
    );
    assert!(cleared > 0 && between > 0);
    for (s, n) in lost {
        assert!(n < 3, "{s:?} is gone from {n} of 6");
    }
}
