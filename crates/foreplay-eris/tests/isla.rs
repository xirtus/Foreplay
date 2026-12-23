//! People move onto the shared island. Run with `--features isla`.
#![cfg(feature = "isla")]

use foreplay_eris::living::{city::City, isla, life::*};
use std::collections::BTreeSet;

#[test]
fn people_live_in_the_buildings_of_the_island() {
    let plan = isla::plan();
    let cuts = plan.cut(150);
    let lots: BTreeSet<u32> = cuts
        .iter()
        .flat_map(|c| c.places.iter().flatten().copied())
        .collect();
    assert_eq!(lots.len(), plan.lots.len(), "every building is in use");
    let mut c = City::on(1, &cuts);
    let (people, money) = (c.people(), c.all_money());
    assert!(people > 20_000, "{people} people");
    c.advance(3 * DAY);
    assert_eq!(c.all_money(), money);
    assert!(c.people() * 100 > people * 99);
    for i in 0..cuts.len() {
        let w = c.read(i);
        assert!(w.tally.meals as usize > w.folk.len(), "{i} goes hungry");
    }
}
