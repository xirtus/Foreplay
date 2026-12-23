//! What lies about, and what comes of it.

use foreplay_eris::hunt::Area;
use foreplay_eris::living::stuff::{Smear, Spot, Stuff};
use foreplay_eris::living::{World, life::*, story::What};
use std::collections::BTreeSet;

fn pet(w: &World, s: Species) -> Id {
    (0..w.beings.len() as Id)
        .find(|&i| w.beings[i as usize].alive && w.beings[i as usize].soul == Soul::Animal(s))
        .unwrap()
}

/// The same few grams on the paws: a cat dies of them, a dog four times its size
/// does not.
#[test]
fn size_sets_the_dose() {
    for (s, dies) in [(Species::Cat, true), (Species::Dog, false)] {
        let mut w = World::small(5);
        w.advance(DAY);
        let id = pet(&w, s);
        // Nobody who could pay for help.
        w.beings[id as usize].owner = None;
        let why = w.note(What::Spilled, 0, None, None, 0, Stuff::Coolant as i64);
        w.beings[id as usize].on = vec![Smear {
            stuff: Stuff::Coolant,
            much: 10.0,
            event: why,
        }];
        w.advance(2 * DAY);
        assert_eq!(!w.beings[id as usize].alive, dies, "{s:?}");
        let ill = w
            .book
            .of(id)
            .find(|&e| w.book.events[e as usize].what == What::Poisoned);
        let ill = ill.map(|e| w.book.events[e as usize].cause);
        assert_eq!(ill, dies.then_some(why), "{s:?} knows what it came from");
    }
}

/// People and animals act on each other through things, and every step says why.
#[test]
fn things_tie_the_town_together() {
    let mut links = BTreeSet::new();
    let (mut spread, mut by_animals, mut free) = (0, 0, 0);
    for seed in [1, 3, 7] {
        let mut w = World::small(seed);
        w.advance(100 * DAY);
        for (_, e) in w.book.events.numbered() {
            let from = w.book.events[e.cause as usize];
            let (a, b) = (Area::of(from.what), Area::of(e.what));
            let through = matches!(
                e.what,
                What::Slipped
                    | What::Cut
                    | What::LostPurse
                    | What::GaveBack
                    | What::KeptFind
                    | What::Poisoned
                    | What::PetDied
                    | What::CameForSmell
                    | What::Scared
                    | What::LaidBait
            );
            if through && e.cause != 0 {
                spread += 1;
                if a != b {
                    links.insert((a, b));
                }
            }
            if e.cause != 0 && w.is_person(e.who) && !w.is_person(from.who) {
                by_animals += 1;
            }
            if e.what == What::FellOut && e.cause == 0 {
                free += 1;
            }
        }
    }
    assert!(spread > 300, "{spread}");
    assert!(links.len() >= 5, "{links:?}");
    assert!(by_animals > 5, "{by_animals}");
    assert!(free < 10, "{free} quarrels came from nowhere");
}

/// Money that was lost is somewhere, and is found once.
#[test]
fn a_lost_purse_is_found_once() {
    let mut w = World::small(9);
    w.advance(60 * DAY);
    let count = |k: What| {
        w.book
            .events
            .numbered()
            .filter(|(_, e)| e.what == k)
            .count()
    };
    let lying = w
        .lying
        .iter()
        .flat_map(|(s, l)| l.iter().map(move |p| (s, p)))
        .filter(|(s, p)| p.stuff == Stuff::Purse && matches!(s, Spot::Road(_)))
        .count();
    let (lost, found) = (
        count(What::LostPurse),
        count(What::GaveBack) + count(What::KeptFind),
    );
    assert!(lost > 0 && lost >= found + lying, "{lost} {found} {lying}");
}

#[test]
fn what_is_on_the_paws_is_packed_too() {
    let mut w = World::small(5);
    w.advance(20 * DAY);
    let id = pet(&w, Species::Cat);
    let smear = Smear {
        stuff: Stuff::Oil,
        much: 7.0,
        event: 3,
    };
    w.beings[id as usize].on = vec![smear];
    w.beings[id as usize].dose = Some(smear);
    let (packed, owner) = (w.pack(id), w.beings[id as usize].owner);
    w.beings[id as usize].on.clear();
    (w.beings[id as usize].dose, w.beings[id as usize].owner) = (None, None);
    w.unpack(id, &packed);
    let b = &w.beings[id as usize];
    assert_eq!((b.owner, b.on.len()), (owner, 1));
    assert_eq!((b.on[0].stuff, b.on[0].event), (Stuff::Oil, 3));
    assert!((b.on[0].much - 7.0).abs() < 0.5 && b.dose.is_some());
}
