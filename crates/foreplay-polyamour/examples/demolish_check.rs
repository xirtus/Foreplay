// SPDX-License-Identifier: MPL-2.0
//! Which landmarks can be demolished, and what is wrong with the others:
//! `cargo run --release -p foreplay-polyamour --example demolish_check -- [--solid] [--where] [id ...]`
//! `--solid` looks at them after [`Landmark::build_solid`], which mends what it can;
//! `--where` says where the pieces at fault are.

use foreplay_polyamour::demolish::Findings;
use foreplay_polyamour::landmark_set::{Landmark, SETS};

fn check(l: &Landmark, solid: bool, places: bool) -> (bool, String) {
    let t = std::time::Instant::now();
    match if solid { l.build_solid() } else { (l.build)() } {
        Err(e) => (false, format!("{}: does not build: {e}", l.id)),
        Ok(m) => {
            let f = Findings::of(&m);
            let faults = f.faults();
            let head = format!(
                "{}: {} pieces, {} bearing, {:.1} s",
                l.id,
                f.pieces,
                f.bearing,
                t.elapsed().as_secs_f32()
            );
            let hints: String = f
                .hints()
                .iter()
                .map(|x| format!("\n    hint: {x}"))
                .collect();
            let boxes = m.boxes();
            let show = |v: &[u32]| -> Vec<String> {
                let mut last = String::new();
                let mut out = Vec::new();
                for i in v {
                    let b = &boxes[*i as usize];
                    let line = format!("{:?} storey {} half {:.1}", b.stuff, b.storey, b.half);
                    if line != last && out.len() < 14 {
                        out.push(format!("  {line} at {:.2}", b.center));
                    }
                    last = line;
                }
                out
            };
            let faults: Vec<String> = if places {
                faults
                    .into_iter()
                    .chain(show(&f.lumps))
                    .chain(show(&f.floating))
                    .chain(show(&f.adrift))
                    .collect()
            } else {
                faults
            };
            (
                f.faults().is_empty(),
                if faults.is_empty() {
                    format!("{head}: ready{hints}")
                } else {
                    format!("{head}\n    {}{hints}", faults.join("\n    "))
                },
            )
        }
    }
}

fn main() {
    let (flags, want): (Vec<String>, Vec<String>) =
        std::env::args().skip(1).partition(|a| a.starts_with("--"));
    let solid = flags.iter().any(|f| f == "--solid");
    let places = flags.iter().any(|f| f == "--where");
    let (mut ready, mut all) = (0, 0);
    for (set, list) in SETS {
        let list: Vec<&Landmark> = list
            .iter()
            .filter(|l| want.is_empty() || want.iter().any(|w| w == l.id))
            .collect();
        // each landmark on its own core
        let found: Vec<(bool, String)> = std::thread::scope(|s| {
            let run: Vec<_> = list
                .iter()
                .map(|l| s.spawn(move || check(l, solid, places)))
                .collect();
            run.into_iter()
                .zip(&list)
                .map(|(r, l)| {
                    r.join()
                        .unwrap_or_else(|_| (false, format!("{}: stopped with an error", l.id)))
                })
                .collect()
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
