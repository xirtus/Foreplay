//! A million people have to fit in a gigabyte.

use foreplay_eris::living::{World, life::*, story::What};

/// People alive, the bytes of all of them, and the most for one.
fn people(w: &World) -> (usize, usize, usize) {
    let all: Vec<usize> = (0..w.beings.len() as Id)
        .filter(|&i| w.is_person(i) && w.beings[i as usize].alive)
        .map(|i| w.pack(i).len())
        .collect();
    let most = all.iter().max().copied().unwrap_or(0);
    (all.len(), all.iter().sum(), most)
}

/// When this fails, a new feature made people too big: write it down only for those
/// it happens to, or make room somewhere else.
#[test]
fn a_person_and_their_past_stay_under_a_thousand_bytes() {
    for seed in [1, 3, 7] {
        let mut w = World::small(seed);
        w.rules.keeps = Some(5);
        for days in [31, 150, 304] {
            w.advance(days * DAY - w.now);
            let (n, all, most) = people(&w);
            let book = w.pack_book().len();
            println!(
                "seed {seed} day {days}: {} for a person, at most {most}, and {} of history",
                all / n,
                book / n
            );
            assert!(all + book < 1000 * n, "{} each", (all + book) / n);
        }
    }
}

#[test]
fn the_book_reads_as_it_was_written() {
    let mut w = World::small(3);
    w.rules.keeps = Some(10);
    w.advance(60 * DAY);
    let was = w.book.events.clone();
    let packed = w.pack_book();
    w.unpack_book(&packed);
    assert_eq!(was.len(), w.book.events.len());
    assert!(was.numbered().eq(w.book.events.numbered()));
}

#[test]
fn life_goes_on_from_what_was_packed() {
    let kinds = [
        What::Friends,
        What::FellOut,
        What::Hired,
        What::Dating,
        What::Fought,
    ];
    let (mut packed, mut not) = ([0; 5], [0; 5]);
    for seed in 1..9 {
        let (mut w, mut same) = (World::small(seed), World::small(seed));
        same.advance(100 * DAY);
        // Everybody is packed and unpacked every day.
        for _ in 0..100 {
            w.advance(DAY);
            for id in 0..w.beings.len() as Id {
                let before = w.beings[id as usize].clone();
                let bytes = w.pack(id);
                w.unpack(id, &bytes);
                let b = &w.beings[id as usize];
                assert_eq!(
                    (&b.name, b.at, b.act),
                    (&before.name, before.at, before.act)
                );
                assert_eq!((b.since, b.until), (before.since, before.until));
                assert_eq!(b.why, before.why);
                assert!((b.hunger - before.hunger).abs() < 0.014);
            }
        }
        for (i, k) in kinds.into_iter().enumerate() {
            let count = |w: &World| w.book.events.iter().filter(|e| e.what == k).count();
            packed[i] += count(&w);
            not[i] += count(&same);
        }
    }
    println!("{kinds:?}: {packed:?} packed, {not:?} not");
    // One town differs a lot from the next: over 48 of them the means agree to 2 in 100.
    for (a, b) in packed.into_iter().zip(not) {
        assert!(a < b * 2 && b < a * 2, "{packed:?} and {not:?}");
    }
}

#[test]
fn small_things_are_forgotten_and_big_ones_are_not() {
    for seed in [1, 3, 7] {
        let (mut w, mut all) = (World::small(seed), World::small(seed));
        w.rules.keeps = Some(30);
        w.advance(300 * DAY);
        all.advance(300 * DAY);
        // Nobody does anything else because the book is thinner.
        assert_eq!(w.book.events.len(), all.book.events.len());
        for (id, e) in all.book.events.numbered() {
            let k = w.book.events[id as usize];
            if e.what.weight() >= 5.0 || e.when + 30 * DAY > w.now {
                assert_eq!((k.what, k.who, k.when), (e.what, e.who, e.when), "{id}");
            }
        }
        for (id, e) in w.book.events.numbered() {
            assert!(e.cause < id);
            assert!(e.cause == 0 || w.book.events[e.cause as usize].what != What::Nothing);
            assert!(!w.say(id).is_empty());
        }
        let (known, had) = (w.book.events.known(), all.book.events.known());
        println!("seed {seed}: {known} of {had} events kept");
        assert!(known * 2 < had, "{known} of {had}");
    }
}
