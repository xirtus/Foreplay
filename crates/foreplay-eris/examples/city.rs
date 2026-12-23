//! A whole city: how fast it lives, how big it is, and how its quarters fare.
//! Usage: city [QUARTERS] [HOMES] [DAYS]
use foreplay_eris::living::{city::City, life::*, story::What};
use std::time::Instant;

fn main() {
    let mut args = std::env::args().skip(1).filter_map(|a| a.parse().ok());
    let (quarters, homes) = (args.next().unwrap_or(16), args.next().unwrap_or(150));
    let days = args.next().unwrap_or(60);
    let t = Instant::now();
    let mut c = City::new(1, quarters, homes);
    println!("{} people, founded in {:.1?}", c.people(), t.elapsed());
    for _ in 0..4 {
        let t = Instant::now();
        c.advance(days as Time * DAY / 4);
        let spent = t.elapsed().as_secs_f32() / (days as f32 / 4.0);
        let n = c.people();
        println!(
            "day {}: {n} people, {} bytes each, {spent:.2} s for a day",
            c.now / DAY,
            c.bytes() / n
        );
    }
    let (mut house, mut away, mut here) = (0, 0, 0);
    for (i, q) in c.quarters.iter().enumerate().take(24) {
        let w = c.read(i);
        let count = |k: What| w.book.events.iter().filter(|e| e.what == k).count();
        let r = q.report;
        println!(
            "{:<18} worth {:.2} rough {:.2}  rent ${:<4} free {:<3} idle {:<3} people {:<4} moved in it {} away {} here {}",
            q.name,
            r.worth,
            r.rough,
            r.rent / 100,
            r.rooms,
            r.idle,
            r.people,
            count(What::MovedHouse),
            count(What::MovedAway),
            count(What::MovedHere)
        );
        house += count(What::MovedHouse);
        away += count(What::MovedAway);
        here += count(What::MovedHere);
        if i < 4 {
            for (id, e) in w
                .book
                .events
                .numbered()
                .filter(|e| {
                    matches!(
                        e.1.what,
                        What::MovedAway | What::MovedHouse | What::MovedHere
                    )
                })
                .take(3)
            {
                let because = w.say(e.cause);
                println!(
                    "    {}{}",
                    w.say(id),
                    if because.is_empty() {
                        String::new()
                    } else {
                        format!(", because {because}")
                    }
                );
            }
        }
    }
    println!(
        "{house} moved within, {away} away, {here} here, that anybody remembers; {} to another quarter in all",
        c.moves
    );
}
