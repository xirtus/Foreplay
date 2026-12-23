//! Trust, promises, jealousy, strain and what is never forgotten.

use foreplay_eris::living::{World, life::*, player::Do, story::What, trust::Pledge};

fn count(w: &World, what: What) -> usize {
    w.book.events.iter().filter(|e| e.what == what).count()
}

#[test]
fn a_town_keeps_and_breaks_its_word() {
    let mut all = [0; 9];
    for seed in [1, 3, 7] {
        let mut w = World::small(seed);
        w.advance(150 * DAY);
        let kinds = [
            What::Promised,
            What::KeptWord,
            What::BrokeWord,
            What::Flirted,
            What::Jealous,
            What::Apologised,
            What::Comforted,
            What::Snapped,
            What::Changed,
        ];
        let n = kinds.map(|k| count(&w, k));
        for (a, n) in all.iter_mut().zip(n) {
            *a += n;
        }
        assert!(
            count(&w, What::KeptWord) > count(&w, What::BrokeWord),
            "seed {seed}: nobody can be relied on"
        );
        for id in (0..w.beings.len() as Id).filter(|&i| w.is_person(i)) {
            let p = w.who(id);
            assert!(p.vows.len() <= 8 && p.memories.marks.len() <= 6);
            for t in &p.ties {
                assert!((0.0..=1.0).contains(&t.trust) && (0.0..=1.0).contains(&t.irked));
            }
            for v in &p.vows {
                assert!(v.what != Pledge::PayBack || p.tie(v.to).is_some());
            }
        }
    }
    assert!(all.iter().all(|&n| n > 0), "{all:?}");
}

#[test]
fn jealousy_is_only_of_the_one_they_love_and_has_a_cause() {
    for seed in [1, 3, 7] {
        let mut w = World::small(seed);
        w.advance(120 * DAY);
        for e in w.book.events.iter().filter(|e| e.what == What::Jealous) {
            let why = w.book.events[e.cause as usize];
            assert_eq!(why.what, What::Flirted);
            assert!(why.when <= e.when);
            assert!(e.n as Id != e.who && Some(e.n as Id) != e.other);
        }
        for e in w.book.events.iter().filter(|e| e.what == What::Changed) {
            assert!(e.cause != 0, "nobody changes for no reason");
        }
    }
}

#[test]
fn trust_grows_slowly_and_falls_fast() {
    let mut w = World::small(3);
    let me = w.join(0, "Andreas", 30);
    let other = (0..w.beings.len() as Id)
        .find(|&i| i != me && w.is_person(i))
        .unwrap();
    assert_eq!(w.trust(other, me), STRANGER);
    let mut p = w.who(other).clone();
    let t = p.tie_mut(me);
    let mut words = 0;
    while t.trust < 0.7 {
        t.kept(1.0);
        words += 1;
    }
    t.failed(0.9, 1);
    assert!(words >= 4 && t.trust < STRANGER, "{words} {}", t.trust);
}

#[test]
fn the_player_can_owe_be_sorry_and_listen() {
    let mut w = World::small(3);
    let me = w.join(0, "Andreas", 30);
    let at = w.beings[me as usize].at;
    // Somebody stands here who lent money, was let down, and has a hard time.
    let other = (0..w.beings.len() as Id)
        .find(|&i| i != me && w.is_person(i) && w.beings[i as usize].trip.is_none())
        .unwrap();
    let old = w.beings[other as usize].at as usize;
    w.land.places[old].here.retain(|&o| o != other);
    w.beings[other as usize].at = at;
    w.beings[other as usize].act = Act::Idle;
    w.land.places[at as usize].here.push(other);
    w.who_mut(me).tie_mut(other).owes = 5_000;
    let t = w.who_mut(other).tie_mut(me);
    t.failed(0.9, 1);
    let (low, purse) = (t.trust, w.who(other).money);
    w.who_mut(other).strain.0 = 0.8;

    for what in [Do::PayBack(other), Do::Sorry(other), Do::Listen(other)] {
        assert!(w.choices().contains(&what), "{}", w.choice_says(what));
        assert!(w.choose(what));
        assert!(!w.choices().contains(&what), "done once is done");
    }
    assert_eq!(w.who(other).money, purse + 5_000);
    assert_eq!(w.who(me).tie(other).unwrap().owes, 0);
    assert!(w.trust(other, me) > low + 0.1);
    assert!(w.who(other).strain.0 < 0.75);
}
