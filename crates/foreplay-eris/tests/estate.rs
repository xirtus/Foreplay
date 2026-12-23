//! Buildings with owners: who pays whom, and what happens to those who cannot.

use foreplay_eris::living::{World, estate::*, land::PlaceKind, life::*, story::What};

fn count(w: &World, what: What) -> usize {
    w.book.events.iter().filter(|e| e.what == what).count()
}

fn people(w: &World) -> impl Iterator<Item = Id> + '_ {
    (0..w.beings.len() as Id).filter(|&i| w.is_person(i) && w.beings[i as usize].alive)
}

#[test]
fn every_building_has_an_owner_and_a_price() {
    let w = World::small(1);
    let mut kinds = [0; 4];
    for p in w.land.in_town(0, PlaceKind::Home) {
        let e = w.estate(p).expect("a deed");
        // Real money: a house of three rooms.
        assert!((10_000_000..60_000_000).contains(&e.value()));
        assert!(e.loan < e.value());
        kinds[match e.owner {
            Owner::Person(i) if w.who(i).home == Some(p) => 0,
            Owner::Person(_) => 1,
            Owner::Away(_) => 2,
            Owner::Town(_) => 3,
        }] += 1;
    }
    assert!(kinds[..3].iter().all(|&k| k > 0), "{kinds:?}");
    assert!(kinds[0] >= 8, "too few own where they live: {kinds:?}");
}

#[test]
fn a_town_buys_loses_and_pays() {
    let mut all = [0; 6];
    for seed in [1, 3, 7] {
        let mut w = World::small(seed);
        let money = w.all_money();
        w.advance(240 * DAY);
        assert_eq!(w.all_money(), money);
        for (n, what) in all.iter_mut().zip([
            What::RentRaised,
            What::BoughtHouse,
            What::Foreclosed,
            What::WentUnder,
            What::Reopened,
            What::Graduated,
        ]) {
            *n += count(&w, what);
        }
        // Nobody dead owns anything, and most have a roof.
        for e in w.estates.iter().flatten() {
            if let Owner::Person(i) = e.owner {
                assert!(w.beings[i as usize].alive);
            }
        }
        let (n, out) = people(&w).fold((0, 0), |(n, out), i| {
            (n + 1, out + usize::from(w.who(i).home.is_none()))
        });
        assert!(out * 8 < n, "seed {seed}: {out} of {n} without a home");
    }
    assert!(all.iter().all(|&n| n > 0), "{all:?}");
}

#[test]
fn students_live_round_the_college() {
    let w = World::small(7);
    let college = w.land.in_town(0, PlaceKind::College).next().unwrap();
    let far = |p| {
        let at = |p: u32| w.land.places[p as usize].pos;
        at(p).distance(at(college))
    };
    let mean = |study: bool| {
        let all: Vec<f32> = people(&w)
            .filter(|&i| w.who(i).student.is_some() == study)
            .filter_map(|i| w.who(i).home.map(far))
            .collect();
        assert!(!all.is_empty());
        all.iter().sum::<f32>() / all.len() as f32
    };
    assert!(mean(true) < mean(false) * 0.6);
    assert!(people(&w).all(|i| w.who(i).student.is_none() || w.who(i).age >= 18));
}

#[test]
fn a_shop_that_cannot_pay_its_rent_goes_under() {
    let mut w = World::small(1);
    let bar = w.land.in_town(0, PlaceKind::Bar).next().unwrap();
    // Somebody from the city buys it and wants 20,000 dollars a month.
    let e = w.estates[bar as usize].as_mut().unwrap();
    (e.owner, e.rent) = (Owner::Away(0), 500_000);
    w.advance(120 * DAY);
    let under = w
        .book
        .events
        .iter()
        .position(|e| e.what == What::WentUnder && e.place == Some(bar));
    let under = under.expect("a small bar cannot pay that") as u32;
    // Whoever worked there knows why they lost the job.
    assert!(
        w.book
            .events
            .iter()
            .any(|e| e.what == What::LaidOff && e.cause == under)
    );
    // Standing empty, it gets cheaper.
    assert!(w.estate(bar).unwrap().rent < 500_000);
}
