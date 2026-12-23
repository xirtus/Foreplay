//! Prints how many of each animal a country has through the years.
use foreplay_eris::living::{World, life::*, story::What};

fn main() {
    for seed in 1..=std::env::args().nth(1).map_or(3, |a| a.parse().unwrap()) {
        let mut w = World::small(seed);
        println!("seed {seed}");
        for _ in 0..16 {
            w.advance(12 * DAY);
            let n: Vec<String> = Species::ALL
                .iter()
                .map(|&s| format!("{} {}", s.nature().name, w.count(0, s)))
                .collect();
            let sum = |f: fn(&foreplay_eris::living::nature::Small) -> f32| {
                w.land.places.iter().map(|p| f(&p.small)).sum::<f32>() as i32
            };
            println!(
                "{:4} {} mice {} fish {} run {}",
                w.now / DAY,
                n.join(" "),
                sum(|s| s.mice),
                sum(|s| s.fish),
                sum(|s| s.run)
            );
        }
        use What::*;
        for k in [
            Bonded,
            StoodGround,
            Clashed,
            CaughtFish,
            CaughtMice,
            Fish,
            FishedOut,
            Restocked,
            DiedOut,
            CameBack,
            Born,
            Killed,
            Starved,
            Wandered,
        ] {
            print!(
                "{k:?} {} ",
                w.book.events.iter().filter(|e| e.what == k).count()
            );
        }
        println!();
    }
}
