//! People whom the game walks itself.

use foreplay_eris::living::{World, life::*};

/// A walk ends when the body is there, not when the world thinks so.
#[test]
fn a_walk_ends_when_the_body_is_there() {
    let mut w = World::small(5);
    for id in 0..4 {
        w.embody(id);
    }
    let (mut walks, mut late) = (0, 0);
    let mut since = [None; 4];
    for _ in 0..3 * DAY / MINUTE {
        w.advance(MINUTE);
        for id in 0..4u32 {
            let i = id as usize;
            let Some(place) = w.walks_to(id) else {
                since[i] = None;
                continue;
            };
            let from = *since[i].get_or_insert(w.now);
            let due = w.beings[i].trip.as_ref().map(|t| t.arrive).unwrap_or(0);
            late += u32::from(w.now > due);
            // Everybody dawdles for a quarter of an hour more than reckoned.
            if w.now > due + 15 * MINUTE && w.now > from {
                w.there(id);
                assert_eq!(w.beings[i].at, place);
                walks += 1;
                since[i] = None;
            }
        }
    }
    assert!(
        walks > 15 && late > walks * 10,
        "{walks} walks, {late} minutes late"
    );
}

/// A body that is stuck somewhere does not stop a life.
#[test]
fn a_stuck_body_does_not_stop_a_life() {
    let mut w = World::small(5);
    w.embody(0);
    let (mut asleep, mut awake) = (0, 0);
    for _ in 0..5 * DAY / MINUTE {
        w.advance(MINUTE);
        if w.beings[0].trip.is_none() {
            match w.beings[0].act {
                Act::Sleep => asleep += 1,
                _ => awake += 1,
            }
        }
    }
    assert!(
        asleep > 20 * 60 && awake > 20 * 60,
        "{asleep} and {awake} minutes"
    );
}
