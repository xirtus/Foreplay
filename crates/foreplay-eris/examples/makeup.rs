//! What some people of a town wear on their faces through a week, and why:
//! `cargo run --release -p foreplay-eris --example makeup -- [SEED] [PEOPLE]`
//!
//! The world does not know who is a man, so everybody here is taken for a woman.

use foreplay_eris::living::{World, life::*};

fn main() {
    let mut n = std::env::args()
        .skip(1)
        .filter_map(|a| a.parse::<u64>().ok());
    let (seed, people) = (n.next().unwrap_or(7), n.next().unwrap_or(5) as usize);
    let mut w = World::small(seed);
    w.advance(7 * DAY);
    let mut log: Vec<(Id, Vec<String>)> = (0..w.beings.len() as Id)
        .filter(|&i| w.is_person(i))
        .map(|i| (i, Vec::new()))
        .collect();
    for _ in 0..7 * 24 * 2 {
        w.advance(HOUR / 2);
        for (id, lines) in &mut log {
            let Some(m) = w.made_up(*id, false) else {
                continue;
            };
            let what = format!("{}: {}", m.style, w.made_up_for(&m));
            if lines.last().is_none_or(|l| !l.ends_with(&what)) {
                let day =
                    ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][(w.now / DAY % 7) as usize];
                lines.push(format!(
                    "{day} {:02}:{:02}  {what}",
                    hour(w.now) as u32,
                    w.now / 60 % 60
                ));
            }
        }
    }
    // Those with the most different days first.
    log.sort_by_key(|(_, l)| std::cmp::Reverse(l.len()));
    for (id, lines) in log.iter().take(people) {
        let p = w.who(*id);
        let work = p.job.map_or("no job", |j| w.jobs[j as usize].trade.name());
        println!("{}, {}, {work}", w.beings[*id as usize].name, p.age);
        lines.iter().for_each(|l| println!("  {l}"));
    }
    println!(
        "{} of {} wore none all week",
        log.iter().filter(|l| l.1.is_empty()).count(),
        log.len()
    );
}
