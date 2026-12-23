//! Prices and wages move for reasons.

use foreplay_eris::living::nature::{Season, YEAR};
use foreplay_eris::living::{World, land::PlaceKind, life::*, story::What};

fn count(w: &World, what: What) -> usize {
    w.book.events.iter().filter(|e| e.what == what).count()
}

/// Nobody works on the farm for `days` days, with or without a road for the traders.
fn no_harvest(open_road: bool, days: Time) -> World {
    let mut w = World::small(3);
    w.markets[0].open_road = open_road;
    w.jobs
        .retain(|j| w.land.places[j.place as usize].kind != PlaceKind::Farm);
    let place = |w: &World, id: Id| w.who(id).job;
    // The posts moved up in the list, so everybody keeps the one that names them.
    for id in 0..w.beings.len() as Id {
        if w.is_person(id) && place(&w, id).is_some() {
            let now = w.jobs.iter().position(|j| j.holder == Some(id));
            if let Soul::Person(p) = w.beings[id as usize].soul {
                w.folk[p as usize].job = now.map(|j| j as u32);
            }
        }
    }
    w.advance(days * DAY);
    w
}

#[test]
fn food_is_dear_at_the_end_of_winter_and_cheap_in_summer() {
    // One year may have a bad harvest or a mild winter, so several towns.
    let (mut summer, mut winter) = (0.0, 0.0);
    for seed in 1..=4 {
        let mut w = World::small(seed);
        w.advance(YEAR * DAY);
        for _ in 0..YEAR {
            w.advance(DAY);
            match w.season() {
                Season::Summer => summer += w.markets[0].price,
                Season::Winter => winter += w.markets[0].price,
                _ => {}
            }
        }
    }
    assert!(winter > summer * 1.15, "winter {winter}, summer {summer}");
}

#[test]
fn a_farm_without_hands_makes_food_dear_and_traders_come() {
    let w = no_harvest(true, 30);
    assert!(w.markets[0].price > 1.35, "{}", w.markets[0].price);
    assert!(count(&w, What::FoodDear) > 0);
    let cut_off = no_harvest(false, 30);
    assert!(cut_off.markets[0].price > w.markets[0].price);
    assert!(cut_off.markets[0].food < 1.0);
    assert!(count(&cut_off, What::WentHungry) > count(&w, What::WentHungry));
}

#[test]
fn work_that_nobody_can_do_pays_more() {
    let mut w = World::small(2);
    for p in &mut w.folk {
        if p.job.is_none() {
            p.skill = [0.0; Trade::COUNT];
        }
    }
    w.advance(40 * DAY);
    assert!(w.markets[0].wage.iter().any(|&x| x > 1.0));
    for t in Trade::ALL {
        assert!(w.wage(0, t) >= t.wage() * 3 / 4 - 1);
    }
}
