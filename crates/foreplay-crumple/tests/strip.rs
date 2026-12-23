// SPDX-License-Identifier: MPL-2.0
//! Every vehicle comes apart into all its parts, in an order that works, and goes back together.
//! `CAR=NAME` tries only that car.

use foreplay_crumple::cycles::CYCLES;
use foreplay_crumple::kit::Car;
use foreplay_crumple::strip::{Hold, Job, Place, Strip, Stuck};

fn names(s: &Strip, l: &[u32]) -> String {
    l.iter().map(|&k| s.cards[k as usize].name.as_str()).collect::<Vec<_>>().join(", ")
}

/// What goes wrong when this one is taken apart and put back.
fn wrong(car: &Car) -> Vec<String> {
    let s = Strip::of(car);
    let mut bad = vec![];
    let mut job = Job::new(&s);
    for &i in &s.order {
        if let Err(Stuck::First(l)) = job.take(i) {
            bad.push(format!("{} will not come off before {}", s.cards[i as usize].name, names(&s, &l)));
        }
    }
    for (i, p) in job.place.iter().enumerate() {
        if *p != Place::Off {
            bad.push(format!("{} never came off", s.cards[i].name));
        }
    }
    for &i in s.order.iter().rev() {
        if let Err(Stuck::First(l)) = job.refit(i) {
            bad.push(format!("{} will not go back on before {}", s.cards[i as usize].name, names(&s, &l)));
        }
    }
    for (i, p) in job.place.iter().enumerate() {
        if *p != Place::Car {
            bad.push(format!("{} is not back on the car", s.cards[i].name));
        }
    }
    let mut numbers: Vec<&str> = s.cards.iter().map(|c| c.number.as_str()).collect();
    numbers.sort_unstable();
    bad.extend(numbers.windows(2).filter(|w| w[0] == w[1]).map(|w| format!("two parts are number {}", w[0])));
    bad.into_iter().map(|b| format!("{}: {b}", car.name)).collect()
}

#[test]
fn every_car_comes_apart_and_goes_back_together() {
    let one = std::env::var("CAR").ok();
    let bad: Vec<String> = foreplay_crumple::CARS.iter().filter(|c| one.as_ref().is_none_or(|n| c.name == n)).flat_map(wrong).collect();
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

#[test]
fn every_cycle_comes_apart_and_goes_back_together() {
    let bad: Vec<String> = CYCLES.iter().flat_map(|c| wrong(&c.car)).collect();
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

#[test]
fn a_saloon_comes_apart_the_way_a_mechanic_would_do_it() {
    let car = foreplay_crumple::CARS.iter().find(|c| c.name == "poplin").expect("the saloon");
    let s = Strip::of(car);
    let part = |n: &str| s.find(n).unwrap_or_else(|| panic!("no {n}"));
    let turn = |n: &str| s.order.iter().position(|&i| i == part(n)).expect("in the order");
    for (first, then) in [
        ("battery", "engine block"),
        ("front bumper cover", "front bumper beam"),
        ("front bumper beam", "radiator"),
        ("radiator", "engine block"),
        ("front door casing left", "front door left"),
        ("front wing left", "apron left"),
        ("engine block", "front rail left"),
        ("rear bumper cover", "rear bumper beam"),
    ] {
        assert!(turn(first) < turn(then), "{first} comes off after {then}");
    }
    // a wing is bolted on, the body side is welded
    assert!(s.undo(part("front wing left")).iter().any(|h| matches!(h.0, Hold::Bolt(_))));
    assert!(s.undo(part("body side left")).iter().any(|h| h.0 == Hold::SpotWeld));
    // a door that comes off brings its glass
    let mut job = Job::new(&s);
    let door = part("front door left");
    while let Err(Stuck::First(l)) = job.take(door) {
        l.iter().for_each(|&k| drop(job.take(k)));
    }
    assert_eq!(job.place[part("front door glass left") as usize], Place::With(door));
}
