//! The player is one more person: same rent, same bosses, same hearts.

use foreplay_eris::living::{World, land::PlaceKind, life::*, player::*, story::What};

/// Goes there and waits until the way is behind them.
fn go(w: &mut World, id: Id, place: u32) {
    assert!(w.choose(Do::Go(place)));
    for _ in 0..200 {
        if w.beings[id as usize].trip.is_none() {
            break;
        }
        w.advance(MINUTE);
    }
    assert_eq!(w.beings[id as usize].at, place);
}

fn act(w: &World, want: fn(&Act) -> bool) -> Option<Do> {
    w.choices()
        .into_iter()
        .find(|d| matches!(d, Do::Act(a, _) if want(a)))
}

fn happened(w: &World, what: What, id: Id) -> bool {
    w.book
        .events
        .iter()
        .any(|e| e.what == what && (e.who == id || e.other == Some(id)))
}

/// Eats when hungry and sleeps when tired, like a careful player.
fn live_a_day(w: &mut World, id: Id) {
    let end = w.now + DAY;
    while w.now < end {
        let b = &w.beings[id as usize];
        let (hungry, tired) = (b.hunger > 0.6, b.tired > 0.7);
        let job = w.who(id).job.map(|j| w.jobs[j as usize].clone());
        let shift = job.as_ref().map(|j| (j.place, j.shift(w.now)));
        let due = shift.filter(|s| s.1.0 <= w.now + HOUR / 2);
        if let Some((place, (_, to))) = due {
            go(w, id, place);
            if let Some(d) = act(w, |a| matches!(a, Act::Work | Act::Patrol)) {
                w.choose(d);
                w.advance(to.saturating_sub(w.now).max(MINUTE));
                continue;
            }
        }
        if hungry {
            let diner = w
                .land
                .in_town(0, PlaceKind::Diner)
                .find(|&p| w.open(p))
                .or(w.land.in_town(0, PlaceKind::Chapel).next())
                .unwrap();
            go(w, id, diner);
            if let Some(d) = act(w, |a| matches!(a, Act::EatOut | Act::Soup)) {
                w.choose(d);
            }
        } else if tired {
            let bed = w.who(id).home;
            let bed = bed.or(w.land.in_town(0, PlaceKind::Chapel).next()).unwrap();
            go(w, id, bed);
            if let Some(d) = act(w, |a| *a == Act::Sleep) {
                w.choose(d);
                w.advance(6 * HOUR);
            }
        }
        w.advance(HOUR);
    }
}

#[test]
fn the_player_finds_a_room_and_work_and_lives_on() {
    let mut w = World::small(1);
    let all = w.all_money();
    w.advance(10 * DAY + 9 * HOUR);
    let id = w.join(0, "Robin Vale", 27);
    // A room somewhere.
    let homes: Vec<u32> = w.land.in_town(0, PlaceKind::Home).collect();
    for h in homes {
        go(&mut w, id, h);
        if let Some(d) = act(&w, |a| *a == Act::FindHome) {
            w.choose(d);
            w.advance(HOUR);
            break;
        }
    }
    assert!(w.who(id).home.is_some());
    // Then ask everywhere for work until somebody says yes.
    for day in 0..20 {
        let firms: Vec<u32> = w.firms.iter().map(|f| f.place).collect();
        for p in firms.into_iter().skip(day % 3).step_by(3) {
            if w.who(id).job.is_some() {
                break;
            }
            go(&mut w, id, p);
            if let Some(d) = act(&w, |a| *a == Act::SeekWork) {
                w.choose(d);
                w.advance(30 * MINUTE);
            }
        }
        live_a_day(&mut w, id);
    }
    assert!(happened(&w, What::Hired, id), "no work in twenty days");
    for _ in 0..20 {
        live_a_day(&mut w, id);
    }
    assert!(w.beings[id as usize].alive);
    assert!(w.who(id).money > 0);
    assert_eq!(w.all_money(), all);
}

#[test]
fn the_player_can_love_and_be_refused() {
    let (mut yes, mut no) = (0, 0);
    for seed in 1..=4 {
        let mut w = World::small(seed);
        w.advance(9 * HOUR);
        let id = w.join(0, "Robin Vale", 30);
        for o in 0..id {
            if !w.is_person(o) || !w.beings[o as usize].alive || w.partner(o).is_some() {
                continue;
            }
            let at = w.beings[o as usize].at;
            w.player_enters(at);
            if w.choose(Do::Talk(o)) && w.choose(Do::Ask(o, Wish::GoOut)) {
                if w.partner(id) == Some(o) {
                    yes += 1;
                    // It is the player's to end.
                    assert!(w.choose(Do::BreakUp));
                    assert_eq!(w.partner(id), None);
                } else {
                    no += 1;
                }
            }
            // Nobody can be asked who is a child or old enough to be a parent twice.
            for d in w.choices() {
                if let Do::Ask(o, Wish::GoOut) = d {
                    let age = w.who(o).age;
                    assert!((18..=60).contains(&age));
                }
            }
        }
    }
    assert!(yes >= 3 && no > yes, "{yes} said yes, {no} said no");
}

#[test]
fn nobody_decides_for_the_player() {
    let mut w = World::small(3);
    w.advance(8 * HOUR);
    let id = w.join(0, "Robin Vale", 25);
    w.advance(5 * DAY);
    for what in [What::Hired, What::FoundHome, What::Dating, What::Stole] {
        assert!(!happened(&w, what, id), "{what:?} by itself");
    }
    // But hunger does not wait.
    assert!(w.beings[id as usize].hunger > 0.9);
}
