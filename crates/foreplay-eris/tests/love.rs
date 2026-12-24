//! Love and family: nobody is written for anybody, and nobody is hurt by it
//! who should not be.

use foreplay_eris::living::{World, life::*, love::*, story::What};

fn count(w: &World, what: What) -> usize {
    w.book.events.iter().filter(|e| e.what == what).count()
}

fn people(w: &World) -> impl Iterator<Item = Id> + '_ {
    (0..w.beings.len() as Id).filter(|&i| w.is_person(i))
}

#[test]
fn people_find_each_other_and_lose_each_other() {
    for seed in [1, 3, 7] {
        let mut w = World::small(seed);
        w.advance(150 * DAY);
        for what in [
            What::FellInLove,
            What::TurnedDown,
            What::Dating,
            What::FirstKiss,
            What::Argued,
            What::MadeUp,
            What::BrokeUp,
            What::Married,
            What::ChildBorn,
        ] {
            assert!(count(&w, what) > 0, "seed {seed}: no {what:?}");
        }
        assert!(count(&w, What::MadeUp) <= count(&w, What::Argued));
    }
}

#[test]
fn love_is_between_two_grown_people_who_are_not_family() {
    let mut w = World::small(7);
    for _ in 0..200 {
        w.advance(DAY);
        for a in people(&w) {
            let Some(b) = w.partner(a) else { continue };
            assert_eq!(w.partner(b), Some(a));
            assert!(w.beings[a as usize].alive);
            assert!(w.who(a).age >= 18 && !w.kin(a, b));
        }
        for a in people(&w) {
            for t in &w.who(a).ties {
                assert!(t.spark == 0.0 || w.who(a).age >= 18 && w.who(t.who).age >= 18);
            }
        }
    }
    // Those who grew up here came out of a home, at eighteen.
    assert!(count(&w, What::GrewUp) > 0);
    for k in &w.kids {
        assert!(
            k.gone || k.age(w.now) < 18,
            "{} is {}",
            k.name,
            k.age(w.now)
        );
    }
}

#[test]
fn a_kiss_comes_after_a_yes_and_each_break_has_its_reason() {
    let mut w = World::small(3);
    w.advance(150 * DAY);
    let pair = |e: &foreplay_eris::living::story::Event| {
        let o = e.other.unwrap();
        (e.who.min(o), e.who.max(o))
    };
    let all = &w.book.events[0..];
    for (i, e) in all.iter().enumerate() {
        match e.what {
            What::FirstKiss => assert!(
                all[..i]
                    .iter()
                    .any(|b| b.what == What::Dating && pair(b) == pair(e))
            ),
            What::BrokeUp => {
                assert!(e.cause > 0 && e.n % 100 > 0, "{}", w.say(i as u32));
            }
            _ => {}
        }
    }
}

#[test]
fn the_dead_are_mourned_and_leave_what_they_had() {
    let mut w = World::small(1);
    let all = w.all_money();
    let (a, b) = w.couples()[0];
    let had = w.who(a).money + w.who(b).money;
    w.die(a, None, 0);
    assert_eq!(w.partner(b), None);
    assert_eq!(w.who(b).money, had);
    assert_eq!(w.all_money(), all);
    w.advance(3 * DAY);
    let buried = w.book.events.iter().find(|e| e.what == What::Buried);
    let came = buried.expect("a funeral").n;
    assert!(came > 0, "nobody came");
    // No child is left alone.
    assert!(w.kids.iter().all(|k| k.gone || k.with != Some(a)));
}

#[test]
fn a_game_can_see_who_is_close() {
    let mut w = World::small(1);
    let mut seen = Vec::new();
    for _ in 0..30 * 24 * 3 {
        w.advance(20 * MINUTE);
        for a in people(&w) {
            if let Some((how, b)) = w.closeness(a) {
                assert_eq!(w.closeness(b), Some((how, a)));
                if !seen.contains(&how) {
                    seen.push(how);
                }
            }
        }
    }
    for how in [
        Close::Dance,
        Close::Kiss,
        Close::Cuddle,
        Close::Asleep,
        Close::Argue,
    ] {
        assert!(seen.contains(&how), "{how:?} never seen");
    }
}
