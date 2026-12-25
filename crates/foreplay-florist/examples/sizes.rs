// SPDX-License-Identifier: MPL-2.0
//! Grows one of every kind on the shelf with its usual settings, and says how long it took and
//! how large it is. `sizes [WORDS]` takes only those that match.

use foreplay_bouquet::{Ask, Settings};
use std::time::Instant;

fn main() {
    let words: Vec<String> = std::env::args().skip(1).collect();
    let shelf = foreplay_florist::stock::shelf();
    let set = Settings::default();
    for k in shelf.find(&words.join(" ")) {
        for draft in [false, true] {
            let t = Instant::now();
            let ask = Ask { draft, water_m: k.habits(&set).fits_water.map(|_| 8.0), ..Ask::new(&set, 7) };
            match k.grow(&ask) {
                Ok(g) => {
                    let tris = |l: usize| -> usize { g.parts.iter().map(|p| p.lods.get(l).or(p.lods.last()).map_or(0, |l| l.indices.len() / 3) * p.seats.len()).sum() };
                    println!(
                        "{:28} {:5} {:6} ms  {:9} triangles, last level {:7}, {:4} parts, {:6} seats, foot {:.2}, height {:.2}, reach {:.2} m",
                        k.card().id,
                        if draft { "draft" } else { "" },
                        t.elapsed().as_millis(),
                        tris(0),
                        tris(9),
                        g.parts.len(),
                        g.parts.iter().map(|p| p.seats.len()).sum::<usize>(),
                        g.foot,
                        g.height,
                        g.reach
                    );
                }
                Err(e) => println!("{:28} {e}", k.card().id),
            }
        }
    }
}
