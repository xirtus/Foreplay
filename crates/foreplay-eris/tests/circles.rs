//! Values, clubs, faiths, guilds, gangs, elections, feasts and secrets.

use foreplay_eris::living::{World, circles::*, life::*, player::Do, story::What};

fn count(w: &World, what: What) -> usize {
    w.book.events.iter().filter(|e| e.what == what).count()
}

#[test]
fn people_belong_together() {
    let (mut guilds, mut gangs, mut told) = (0, 0, 0);
    for seed in [1, 3, 7] {
        let mut w = World::small(seed);
        w.advance(150 * DAY);
        for (i, c) in w.circles.iter().enumerate() {
            for &m in &c.members {
                assert!(w.who(m).circles.contains(&(i as u32)), "{}", c.name);
            }
            assert!(c.cash >= 0 && (!c.over || c.members.is_empty()));
            guilds += usize::from(c.kind == CircleKind::Guild);
            gangs += usize::from(c.kind == CircleKind::Gang);
        }
        let of = |f: fn(&CircleKind) -> bool| {
            w.circles
                .iter()
                .filter(|c| f(&c.kind))
                .map(|c| c.members.len())
                .sum::<usize>()
        };
        assert!(of(|k| matches!(k, CircleKind::Club(_))) > 20);
        assert!(of(|k| *k == CircleKind::Faith) > 20);
        assert_eq!(count(&w, What::Elected), 3);
        assert_eq!(count(&w, What::Feast), 12);
        assert!(count(&w, What::Alms) > 5 && count(&w, What::Confided) > 5);
        told += count(&w, What::Exposed);
        for p in &w.folk {
            assert!(p.values.0.iter().all(|v| (-1.0..=1.0).contains(v)));
            assert!(p.secrets.len() <= 8 && p.circles.len() <= 5);
        }
        // Every one of these can be told in words.
        for e in 1..w.book.events.len() as u32 {
            assert!(!w.say(e).is_empty());
        }
    }
    assert!(
        guilds > 0 && gangs > 0 && told > 0,
        "{guilds} {gangs} {told}"
    );
}

#[test]
fn whoever_strikes_keeps_the_job() {
    let mut out = 0;
    for seed in [1, 3, 7] {
        let mut w = World::small(seed);
        for _ in 0..150 * 4 {
            w.advance(6 * HOUR);
            for id in (0..w.beings.len() as Id).filter(|&i| w.is_person(i)) {
                if w.beings[id as usize].alive && w.on_strike(id).is_some() {
                    out += 1;
                    assert!(w.who(id).job.is_some());
                }
            }
        }
        for f in &w.firms {
            assert!((0.0..0.32).contains(&f.raise), "{}", f.raise);
        }
    }
    assert!(out > 0);
}

#[test]
fn the_player_can_become_mayor() {
    let mut w = World::small(5);
    w.advance(8 * DAY + 12 * HOUR);
    let me = w.join(0, "Ada Vale", 34);
    assert!(w.races[0].is_some());
    // Everybody's friend.
    for id in 0..w.beings.len() as Id {
        if id != me && w.is_person(id) {
            let t = w.who_mut(id).tie_mut(me);
            (t.like, t.known) = (1.0, 1.0);
            let t = w.who_mut(me).tie_mut(id);
            (t.like, t.known, t.friends) = (1.0, 1.0, true);
        }
    }
    assert!(w.choose(Do::Run(Value::Family)));
    assert!(
        w.races[0]
            .as_ref()
            .unwrap()
            .runners
            .iter()
            .any(|r| r.who == me)
    );
    w.advance(6 * DAY + 10 * HOUR);
    assert_eq!(w.mayors[0].map(|m| m.who), Some(me));
}
