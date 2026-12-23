// SPDX-License-Identifier: MPL-2.0
//! Which landmarks can be demolished, and what is wrong with the others:
//! `cargo run --release -p foreplay-polyamour --example demolish_check -- [--solid] [id ...]`
//! `--solid` looks at them after [`Landmark::build_solid`], which mends what it can.

use foreplay_polyamour::demolish::Findings;
use foreplay_polyamour::landmark_set::{Landmark, SETS};

fn check(l: &Landmark, solid: bool) -> (bool, String) {
    let t = std::time::Instant::now();
    match if solid { l.build_solid() } else { (l.build)() } {
        Err(e) => (false, format!("{}: does not build: {e}", l.id)),
        Ok(m) => {
            let f = Findings::of(&m);
            let faults = f.faults();
            let head = format!("{}: {} pieces, {} bearing, {:.1} s", l.id, f.pieces, f.bearing, t.elapsed().as_secs_f32());
            let head = f.hints().iter().fold(head, |h, x| format!("{h}\n    hint: {x}"));
            (faults.is_empty(), if faults.is_empty() { format!("{head}\n    ready") } else { format!("{head}\n    {}", faults.join("\n    ")) })
        }
    }
}

fn main() {
    let (flags, want): (Vec<String>, Vec<String>) = std::env::args().skip(1).partition(|a| a.starts_with("--"));
    let solid = flags.iter().any(|f| f == "--solid");
    let (mut ready, mut all) = (0, 0);
    for (set, list) in SETS {
        let list: Vec<&Landmark> = list.iter().filter(|l| want.is_empty() || want.iter().any(|w| w == l.id)).collect();
        // each landmark on its own core
        let found: Vec<(bool, String)> = std::thread::scope(|s| {
            let run: Vec<_> = list.iter().map(|l| s.spawn(move || check(l, solid))).collect();
            run.into_iter().zip(&list).map(|(r, l)| r.join().unwrap_or_else(|_| (false, format!("{}: stopped with an error", l.id)))).collect()
        });
        if !found.is_empty() {
            println!("{set}");
        }
        for (ok, text) in found {
            println!("  {text}");
            ready += usize::from(ok);
            all += 1;
        }
    }
    println!("{ready} of {all} can be demolished");
}
