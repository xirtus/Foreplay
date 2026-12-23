//! Who finds whom in a town, and what becomes of it.
//! `cargo run --release -p foreplay-eris --example love -- [seed] [days]`

use foreplay_eris::living::{World, life::*, story::What::*};

fn main() {
    let mut args = std::env::args()
        .skip(1)
        .filter_map(|a| a.parse::<u64>().ok());
    let (seed, days) = (args.next().unwrap_or(1), args.next().unwrap_or(192));
    let mut w = World::small(seed);
    let couples = w.couples().len();
    let mut close = std::collections::BTreeMap::new();
    for h in 0..days * 24 {
        w.advance(HOUR);
        if h % 24 > 14 {
            for (a, _) in w.couples() {
                if let Some((how, _)) = w.closeness(a) {
                    *close.entry(format!("{how:?}")).or_insert(0) += 1;
                }
            }
        }
    }
    let alive = (0..w.beings.len() as Id)
        .filter(|&i| w.is_person(i) && w.beings[i as usize].alive)
        .count();
    println!(
        "{} people, {couples} couples at first, {} now",
        alive,
        w.couples().len()
    );
    for what in [
        FellInLove, TurnedDown, Dating, FirstKiss, StoodUp, Argued, MadeUp, BrokeUp, MovedIn,
        Married, Expecting, ChildBorn, GrewUp, Died, Buried, Inherited, Adopted,
    ] {
        let n = w.book.events.iter().filter(|e| e.what == what).count();
        let mut kinds = std::collections::BTreeMap::new();
        if matches!(what, StoodUp | Argued | BrokeUp) {
            for e in w.book.events.iter().filter(|e| e.what == what) {
                *kinds.entry(e.n).or_insert(0) += 1;
            }
        }
        println!("{n:5} {what:?} {kinds:?}");
    }
    println!("seen together in the evening: {close:?}");
    // The two with the most to tell.
    let ours = |a: Id, b: Id| {
        w.book.events.iter().enumerate().filter(move |(_, e)| {
            (e.who, e.other) == (a, Some(b)) || (e.who, e.other) == (b, Some(a))
        })
    };
    let pair = w
        .book
        .events
        .iter()
        .filter(|e| e.what == Dating)
        .filter_map(|e| Some((e.who, e.other?)))
        .max_by_key(|&(a, b)| ours(a, b).count());
    if let Some((a, b)) = pair {
        for (i, e) in ours(a, b) {
            println!("day {:3}: {}", e.when / DAY + 1, w.say(i as u32));
        }
    }
}
