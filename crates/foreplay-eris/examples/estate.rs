//! Who owns a town, what the rents do, and which shops last.
//! `cargo run --release -p foreplay-eris --example estate -- [seed] [days]`

use foreplay_eris::living::{World, estate::*, land::PlaceKind, life::*, story::What::*};

fn show(w: &World) {
    let (mut own, mut landlords, mut away, mut town, mut rooms, mut rent, mut n) =
        (0, 0, 0, 0, 0, 0, 0);
    for p in w.land.in_town(0, PlaceKind::Home) {
        let e = w.estate(p).expect("a house");
        match e.owner {
            Owner::Person(i) if w.who(i).home == Some(p) => own += 1,
            Owner::Person(_) => landlords += 1,
            Owner::Town(_) => town += 1,
            Owner::Away(_) => away += 1,
        }
        n += 1;
        rooms += e.rooms;
        rent += e.rent;
    }
    let alive = |i: &Id| w.is_person(*i) && w.beings[*i as usize].alive;
    let all: Vec<Id> = (0..w.beings.len() as Id).filter(alive).collect();
    let work = all.iter().filter(|&&i| w.who(i).job.is_some()).count();
    let can = all.iter().filter(|&&i| w.who(i).can_work()).count();
    let none = all.iter().filter(|&&i| w.who(i).home.is_none()).count();
    println!(
        "day {:3}: {} people, {work} of {can} work, {none} without a home | {n} houses, {rooms} rooms, ${} a week each | {own} lived in by the owner, {landlords} let by people here, {away} by people far away, {town} by the town",
        w.now / DAY,
        all.len(),
        rent / n / 100
    );
    for f in w.firms.iter().filter(|f| !f.public) {
        let e = w.estate(f.place).expect("a shop");
        println!(
            "    {:18} till ${:6}  rent ${:5}  {}  owner {}",
            w.land.places[f.place as usize].name,
            f.cash / 100,
            e.rent / 100,
            if f.boss.is_some() { "open " } else { "empty" },
            w.owner_name(f.place)
        );
    }
}

fn main() {
    let mut args = std::env::args()
        .skip(1)
        .filter_map(|a| a.parse::<u32>().ok());
    let (seed, days) = (args.next().unwrap_or(1), args.next().unwrap_or(240));
    let mut w = World::small(u64::from(seed));
    show(&w);
    for _ in 0..3 {
        w.advance(days / 3 * DAY);
        show(&w);
    }
    for what in [
        RentRaised,
        Evicted,
        FoundHome,
        BoughtHouse,
        BoughtToLet,
        Foreclosed,
        WentUnder,
        Reopened,
        CameToStudy,
        Graduated,
        LeftTown,
        TookStudio,
        Finished,
        GaveUp,
        Died,
    ] {
        let all: Vec<u32> = (1..w.book.events.len() as u32)
            .filter(|&i| w.book.events[i as usize].what == what)
            .collect();
        println!(
            "{:4} {what:?}  {}",
            all.len(),
            all.last().map_or(String::new(), |&i| w.say(i))
        );
    }
}
