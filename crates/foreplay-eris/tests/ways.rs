//! Keeping clean, vices, injuries, parties, and company for the player.

use foreplay_eris::living::{World, land::PlaceKind, life::*, player::Do, story::What, ways::*};

fn count(w: &World, what: What) -> usize {
    w.book.events.iter().filter(|e| e.what == what).count()
}

#[test]
fn people_keep_clean_and_some_cannot_stop() {
    let mut w = World::small(1);
    let (mut washed, mut dirty, mut seen) = (0, 0, 0);
    for _ in 0..150 * 4 {
        w.advance(6 * HOUR);
        for id in (0..w.beings.len() as Id).filter(|&i| w.is_person(i)) {
            if !w.beings[id as usize].alive {
                continue;
            }
            let p = w.who(id);
            seen += 1;
            dirty += usize::from(p.grime > 0.95);
            washed += usize::from(p.grime < 0.2);
            for c in &p.cravings {
                assert!((0.0..=1.0).contains(&c.hooked) && (0.0..=1.0).contains(&c.want));
            }
            for i in &p.injuries {
                assert!(i.bad > 0.0 && i.bad <= 1.0 && i.stays <= i.bad);
            }
        }
    }
    assert!(
        washed * 3 > seen && dirty * 10 < seen,
        "{washed} {dirty} {seen}"
    );
    for what in [
        What::Hooked,
        What::SworeOff,
        What::Relapsed,
        What::Injured,
        What::Maimed,
        What::Partied,
    ] {
        assert!(count(&w, what) > 0, "no {what:?}");
    }
    // Most people have a drink now and then and leave it at that.
    let people = (0..w.beings.len() as Id)
        .filter(|&i| w.is_person(i))
        .count();
    assert!(count(&w, What::Hooked) * 3 < people);
    for e in w.book.events.iter().filter(|e| e.what == What::SworeOff) {
        assert!(e.cause != 0, "nobody stops for no reason");
    }
}

#[test]
fn a_bad_leg_makes_a_long_way() {
    let walk = |hurt: bool| {
        let mut w = World::small(5);
        let id = w.join(0, "Andreas", 30);
        if hurt {
            w.who_mut(id).injuries.push(Injury {
                part: Part::Leg,
                bad: 0.8,
                stays: 0.4,
                event: 0,
            });
        }
        let park = w.land.in_town(0, PlaceKind::Park).next().unwrap();
        assert!(w.choose(Do::Go(park)));
        let t = w.beings[id as usize].trip.as_ref().unwrap();
        t.arrive - t.left
    };
    assert!(walk(true) as f32 > walk(false) as f32 * 1.4);
}

#[test]
fn a_friend_comes_along_with_the_player() {
    let mut w = World::small(5);
    let me = w.join(0, "Andreas", 30);
    w.advance(12 * HOUR);
    let at = w.beings[me as usize].at;
    let friend = (0..w.beings.len() as Id)
        .find(|&i| i != me && w.is_person(i) && w.who(i).job.is_none())
        .unwrap();
    // They stand next to each other, and get along.
    if w.beings[friend as usize].trip.take().is_none() {
        let old = w.beings[friend as usize].at as usize;
        w.land.places[old].here.retain(|&o| o != friend);
    }
    let b = &mut w.beings[friend as usize];
    (b.at, b.act, b.tired, b.health, b.hunger) = (at, Act::Idle, 0.1, 1.0, 0.1);
    w.land.places[at as usize].here.push(friend);
    for (x, y) in [(me, friend), (friend, me)] {
        let t = w.who_mut(x).tie_mut(y);
        (t.like, t.trust) = (0.6, 0.7);
    }
    assert!(w.choose(Do::Along(friend)));
    assert_eq!(w.with_player(), Some(friend));
    let park = w.land.in_town(0, PlaceKind::Park).next().unwrap();
    assert!(w.choose(Do::Go(park)));
    w.advance(HOUR);
    assert_eq!(w.beings[me as usize].at, park);
    assert_eq!(w.beings[friend as usize].at, park);
    let before = w.who(friend).likes(me);
    assert!(w.choose(Do::PartWays));
    assert_eq!(w.with_player(), None);
    assert!(w.who(friend).likes(me) > before);
    w.advance(3 * HOUR);
    assert!(w.beings[friend as usize].act != Act::Along(me));
}
