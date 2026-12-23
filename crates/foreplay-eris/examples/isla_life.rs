//! The people of the shared island: who lives where, and how they fare.
//! Usage: isla_life [DAYS]
use foreplay_eris::living::{city::City, isla, land::PlaceKind, life::*};
use std::collections::BTreeMap;
use std::time::Instant;

fn main() {
    let days: Time = std::env::args()
        .nth(1)
        .and_then(|a| a.parse().ok())
        .unwrap_or(30);
    let t = Instant::now();
    let cuts = isla::plan().cut(150);
    println!("{} quarters cut in {:.1?}", cuts.len(), t.elapsed());
    let t = Instant::now();
    let mut c = City::on(1, &cuts);
    let money = c.all_money();
    println!("{} people came in {:.1?}", c.people(), t.elapsed());
    let t = Instant::now();
    c.advance(days * DAY);
    let n = c.people();
    println!(
        "day {days}: {n} people, {} bytes each, {:.2} s for a day, money kept: {}",
        c.bytes() / n,
        t.elapsed().as_secs_f32() / days as f32,
        money == c.all_money()
    );
    // By district: quarters, homes, people, out of work, meals a person a day.
    let mut all = BTreeMap::<String, [f64; 6]>::new();
    for (i, q) in c.quarters.iter().enumerate() {
        let w = c.read(i);
        let homes = cuts[i].land.in_town(0, PlaceKind::Home).count();
        let row = all.entry(q.name.clone()).or_default();
        let of = [
            1.0,
            homes as f64,
            q.report.people as f64,
            q.report.idle as f64,
            w.tally.meals as f64,
            w.tally.trips as f64,
        ];
        for (a, b) in row.iter_mut().zip(of) {
            *a += b;
        }
    }
    for (name, [quarters, homes, people, idle, meals, trips]) in all {
        println!(
            "{name:<14} {quarters:>3} quarters {homes:>6} homes {people:>6} people {:>3.0}% without work, a day {:.1} meals and {:.1} ways each",
            100.0 * idle / people,
            meals / people / days as f64,
            trips / people / days as f64
        );
    }
}
