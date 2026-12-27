//! A whole quarter folded up and opened again, and a city of them.

use foreplay_eris::living::{
    World,
    city::{City, How, Seen},
    land::Land,
    life::*,
    story::What,
};
use std::collections::HashMap;

fn fresh(seed: u64) -> Land {
    Land::grow(seed, 1, 42)
}

#[test]
fn a_town_comes_back_as_it_was() {
    let mut w = World::small(3);
    w.rules.keeps = Some(10);
    for days in [0, 1, 30] {
        w.advance(days * DAY + 7 * HOUR);
        let folded = w.clone().fold();
        let b = World::unfold(fresh(3), &folded);
        println!("{} people, {} bytes", w.folk.len(), folded.len());
        assert_eq!((w.now, w.beings.len()), (b.now, b.beings.len()));
        assert_eq!(w.all_money(), b.all_money());
        assert_eq!(w.book.events.len(), b.book.events.len());
        for (i, (x, y)) in w.beings.iter().zip(&b.beings).enumerate() {
            assert_eq!((&x.name, x.alive, x.soul), (&y.name, y.alive, y.soul));
            if x.alive {
                assert_eq!((x.at, x.act, x.until), (y.at, y.act, y.until), "{i}");
                if w.is_person(i as Id) {
                    let (p, q) = (w.who(i as Id), b.who(i as Id));
                    assert_eq!(
                        (p.home, p.job, p.money, p.age),
                        (q.home, q.job, q.money, q.age)
                    );
                }
            }
        }
        let friends = |w: &World| {
            w.book
                .events
                .iter()
                .filter(|e| e.what == What::Friends)
                .count()
        };
        assert_eq!(friends(&w), friends(&b));
        // And it goes on living.
        let (mut x, mut y) = (w.clone(), b);
        let was = w.tally.decisions;
        x.advance(4 * DAY);
        y.advance(4 * DAY);
        let (x, y) = (x.tally.decisions - was, y.tally.decisions - was);
        assert!(x.abs_diff(y) * 10 < x, "{x} and {y} decisions");
    }
}

/// The player is still the same person after their quarter was put away.
#[test]
fn the_player_comes_back_too() {
    let mut w = World::small(3);
    let me = w.join(0, "Robin", 30);
    w.advance(2 * DAY);
    let b = World::unfold(fresh(3), &w.clone().fold());
    assert_eq!((b.player, b.who(me).money), (Some(me), w.who(me).money));
}

/// People, their money and their children move between quarters, and nothing is lost.
#[test]
fn a_city_lives_and_nothing_gets_lost() {
    let mut c = City::new(1, 9, 60);
    let (people, money) = (c.people(), c.all_money());
    c.advance(60 * DAY);
    println!(
        "{people} people, then {}, {} moves, {} bytes each",
        c.people(),
        c.moves,
        c.bytes() / c.people()
    );
    // 5 to 13 with other seeds.
    assert!(c.moves > 3, "{}", c.moves);
    assert!(c.people() > people * 9 / 10 && c.people() < people * 6 / 5);
    // What movers carry is on the road for a day at most.
    c.advance(0);
    assert_eq!(c.all_money(), money);
    assert!(
        c.bytes() < 1000 * c.people(),
        "a million people in a gigabyte"
    );
    // Every quarter keeps up, and dear ones cost more.
    for q in &c.quarters {
        assert!(q.now + 2 * DAY >= c.now, "{} is at {}", q.name, q.now);
    }
    let dear = |up: bool| {
        let mut r: Vec<_> = c.quarters.iter().map(|q| q.report).collect();
        r.sort_by(|a, b| a.worth.total_cmp(&b.worth));
        if up { r[8].rent } else { r[0].rent }
    };
    assert!(dear(true) * 2 > dear(false) * 3);
}

/// It does not matter how many cores there are, or how long a frame is.
#[test]
fn the_same_city_comes_out_every_time() {
    let [one, four] = [(1, 24 * HOUR), (4, 7 * HOUR + 123)].map(|(cores, step)| {
        let mut c = City::new(5, 6, 42);
        c.cores = cores;
        while c.now < 10 * DAY {
            c.advance(step.min(10 * DAY - c.now));
        }
        (
            c.moves,
            (0..6)
                .map(|i| c.read(i).tally.decisions)
                .collect::<Vec<_>>(),
        )
    });
    assert_eq!(one, four);
}

/// Whoever comes to a quarter finds it at the right time, and it is folded again
/// when they have gone.
#[test]
fn the_quarter_of_the_player_is_open() {
    let mut c = City::new(2, 9, 42);
    c.advance(3 * DAY + 5 * HOUR);
    let at = c.quarters[4].centre;
    c.watch(Some((at, 0.0)));
    let now = c.now;
    let w = c.open(4).expect("it is open");
    assert_eq!(w.now, now);
    let inside = w
        .land
        .places
        .iter()
        .filter(|p| p.pos.distance(at) < 600.0)
        .count();
    assert!(inside > 40, "{inside}");
    c.advance(HOUR + 5);
    assert_eq!(c.open(4).unwrap().now, now + HOUR + 5);
    assert!(c.open(8).is_none());
    c.watch(None);
    assert!(c.open(4).is_none());
    // It waits for its next turn, and goes on.
    c.advance(3 * DAY);
    assert!(c.quarters[4].now + 2 * DAY >= c.now);
}

/// A game shows whoever is out of doors near the player. They move on smoothly, at the
/// pace of real walkers and cars.
#[test]
fn a_game_sees_who_is_on_the_street() {
    let mut c = City::new(2, 9, 42);
    c.rules.pace = 24.0;
    c.advance(2 * DAY + 7 * HOUR + 30 * MINUTE);
    let at = c.quarters[4].centre;
    c.watch(Some((at, 200.0)));
    let mut last = HashMap::new();
    let (mut walked, mut drove, mut jumps, mut halts) = (0, 0, 0, 0);
    let (mut women, mut men, mut all) = (0, 0, 0);
    // Two real minutes at 30 pictures a second.
    for _ in 0..3600 {
        c.frame(24.0 / 30.0);
        let seen = c.seen(at, 200.0);
        let now: HashMap<_, _> = seen.iter().map(|s| ((s.quarter, s.id), *s)).collect();
        for (who, s) in &now {
            assert!(s.at.distance(at) <= 200.0);
            let person = matches!(s.soul, Soul::Person(_));
            assert!(person || s.made_up == [None; 2]);
            all += i32::from(person);
            women += i32::from(s.made_up[0].is_some());
            men += i32::from(s.made_up[1].is_some());
            let Some(before) = last.get(who).map(|b: &Seen| b.at) else {
                continue;
            };
            let speed = s.at.distance(before) * 30.0;
            match s.how {
                How::Walking => {
                    walked += 1;
                    let walks = matches!(s.soul, Soul::Person(_));
                    halts += i32::from(walks && speed < 0.3);
                }
                How::Driving => drove += 1,
                _ => continue,
            }
            jumps += i32::from(speed > 40.0);
        }
        last = now;
    }
    assert!(walked > 3000 && drove > 1000, "{walked} {drove}");
    // Their makeup comes along: on many of them as women, on hardly any as men.
    assert!(women * 8 > all && men * 30 < all, "{women} {men} of {all}");
    assert!(jumps * 200 < walked + drove, "{jumps} jumps");
    assert!(halts * 100 < walked, "{halts} halts in {walked}");
}
