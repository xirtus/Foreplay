//! Lets a town live and tells what trust, promises, jealousy, strain, vices,
//! injuries and parties did.
//!
//! `cargo run --release -p foreplay-eris --example trust -- [seed] [days]`

use foreplay_eris::living::{World, life::DAY, story::What::*};

fn main() {
    let mut args = std::env::args()
        .skip(1)
        .filter_map(|a| a.parse::<u32>().ok());
    let (seed, days) = (args.next().unwrap_or(7), args.next().unwrap_or(60));
    let mut w = World::small(seed.into());
    w.advance(days * DAY);
    for what in [
        KeptWord, BrokeWord, Flirted, Jealous, Apologised, Comforted, Snapped, Changed, Relived,
        Hooked, SworeOff, Relapsed, CameOff, LostBig, Maimed, Partied, NobodyCame, LeftOut,
    ] {
        let all: Vec<u32> = (1..w.book.events.len() as u32)
            .filter(|&e| w.book.events[e as usize].what == what)
            .collect();
        println!("{what:?}: {}", all.len());
        if let Some(&last) = all.last() {
            for line in w.tell_story(&w.book.back(last)) {
                println!("    {line}");
            }
        }
    }
}
