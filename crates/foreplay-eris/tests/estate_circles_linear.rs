//! Deterministic parity and degenerate-town resilience for linear-time
//! estate and circles passes across single-town and multi-town worlds.

use foreplay_eris::living::{
    World,
    circles::CircleKind,
    estate::Owner,
    land::{Land, PlaceKind, Town},
    life::{DAY, Id},
    story::What,
};

fn count(w: &World, what: What) -> usize {
    w.book.events.iter().filter(|e| e.what == what).count()
}

fn world_digest(w: &World) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mix = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x0100_0000_01b3);
    };
    mix(&mut h, w.all_money() as u64);
    mix(&mut h, w.book.events.len() as u64);
    for e in w.book.events.iter() {
        mix(&mut h, u64::from(e.when));
        mix(&mut h, e.what as u64);
        mix(&mut h, u64::from(e.who));
        mix(&mut h, e.other.map_or(u64::MAX, u64::from));
        mix(&mut h, e.place.map_or(u64::MAX, u64::from));
        mix(&mut h, u64::from(e.cause));
        mix(&mut h, e.n as u64);
    }
    mix(&mut h, w.circles.len() as u64);
    for c in &w.circles {
        mix(&mut h, u64::from(c.town));
        mix(&mut h, u64::from(c.place));
        mix(&mut h, c.leader.map_or(u64::MAX, u64::from));
        mix(&mut h, c.cash as u64);
        mix(&mut h, u64::from(c.over));
        mix(&mut h, c.members.len() as u64);
        for &m in &c.members {
            mix(&mut h, u64::from(m));
        }
    }
    mix(&mut h, w.estates.len() as u64);
    for e in &w.estates {
        match e {
            None => mix(&mut h, 0),
            Some(e) => {
                mix(&mut h, 1);
                match e.owner {
                    Owner::Person(id) => {
                        mix(&mut h, 1);
                        mix(&mut h, u64::from(id));
                    }
                    Owner::Town(t) => {
                        mix(&mut h, 2);
                        mix(&mut h, u64::from(t));
                    }
                    Owner::Away(a) => {
                        mix(&mut h, 3);
                        mix(&mut h, u64::from(a));
                    }
                }
                mix(&mut h, u64::from(e.rooms));
                mix(&mut h, e.rent as u64);
                mix(&mut h, e.loan as u64);
                mix(&mut h, u64::from(e.behind));
                mix(&mut h, u64::from(e.owed));
                mix(&mut h, u64::from(e.guests));
            }
        }
    }
    h
}

#[test]
fn multi_town_estate_and_circles_are_bit_exact_and_conserve_money() {
    let mut a = World::county(17, 3, 28);
    let mut b = World::county(17, 3, 28);
    let initial_money = a.all_money();
    assert_eq!(initial_money, b.all_money());

    a.advance(120 * DAY);
    b.advance(120 * DAY);

    assert_eq!(a.all_money(), initial_money);
    assert_eq!(world_digest(&a), world_digest(&b));

    // Every town maintains valid deeds, circle membership symmetry, and elections.
    for town in 0..a.land.towns.len() as u16 {
        let homes: usize = a.land.in_town(town, PlaceKind::Home).count();
        assert!(homes > 0);
        for h in a.land.in_town(town, PlaceKind::Home) {
            let e = a.estate(h).expect("every home has a deed");
            assert!(e.rent > 0 && e.rooms > 0);
            if let Owner::Person(owner) = e.owner {
                assert!(a.beings[owner as usize].alive);
            }
        }
    }
    for (ci, c) in a.circles.iter().enumerate() {
        assert!(c.cash >= 0);
        if c.over {
            assert!(c.members.is_empty());
        } else {
            for &m in &c.members {
                assert!(a.who(m).circles.contains(&(ci as u32)));
            }
        }
        if let Some(leader) = c.leader {
            assert!(c.members.contains(&leader) || c.over);
        }
    }

    assert!(count(&a, What::Elected) >= 3);
    assert!(count(&a, What::Alms) > 0);
    assert!(count(&a, What::RentRaised) > 0 || count(&a, What::BoughtHouse) > 0);
}

#[test]
fn multi_town_larger_county_runs_cleanly_with_valid_invariants() {
    let mut w = World::county(23, 4, 36);
    let money = w.all_money();
    w.advance(75 * DAY);
    assert_eq!(w.all_money(), money);

    let clubs: usize = w
        .circles
        .iter()
        .filter(|c| !c.over && matches!(c.kind, CircleKind::Club(_)))
        .count();
    let faiths: usize = w
        .circles
        .iter()
        .filter(|c| !c.over && c.kind == CircleKind::Faith)
        .count();
    assert_eq!(faiths, 8);
    assert!(clubs > 0);

    for id in 0..w.beings.len() as Id {
        if w.is_person(id) && w.beings[id as usize].alive {
            let p = w.who(id);
            assert!(p.values.0.iter().all(|v| (-1.0..=1.0).contains(v)));
            assert!(p.circles.len() <= 5);
            if let Some(home) = p.home {
                let rent = w.rent_of(id);
                assert!(rent >= 0);
                assert!(w.estate(home).is_some());
            }
        }
    }
}

#[test]
fn empty_and_degenerate_towns_advance_without_panic() {
    let mut empty = World::empty(Land::default(), 42);
    let m0 = empty.all_money();
    empty.advance(21 * DAY);
    assert_eq!(empty.all_money(), m0);
    assert!(empty.circles.is_empty());
    assert!(empty.estates.is_empty());

    let mut land = Land::default();
    land.towns.push(Town {
        name: "Hollow".into(),
        worth: 1.0,
        places: 0..0,
    });
    let mut hollow = World::empty(land, 99);
    let m1 = hollow.all_money();
    hollow.advance(21 * DAY);
    assert_eq!(hollow.all_money(), m1);
    assert!(hollow.circles.is_empty());
    assert!(hollow.estates.is_empty());
}
