// SPDX-License-Identifier: MPL-2.0
//! What is still ruler-straight in the landmarks, before and after the never-flat step:
//! `cargo run --release -p foreplay-polyamour --example flat_check -- [id ...]`

use foreplay_polyamour::demolish::Findings;
use foreplay_polyamour::landmark_set::landmarks;

fn main() {
    let want: Vec<String> = std::env::args().skip(1).collect();
    let list: Vec<_> = landmarks()
        .filter(|l| want.is_empty() || want.iter().any(|w| w == l.id))
        .collect();
    let bad: usize = list
        .iter()
        .map(|l| {
            let Ok(drawn) = (l.build)() else {
                println!("{}: does not build", l.id);
                return 1;
            };
            let mut m = drawn.clone();
            let t = std::time::Instant::now();
            m.never_flat(l.id, l.year);
            let s = t.elapsed().as_secs_f32();
            let faults = m.flat_faults();
            let (a, b) = (Findings::of(&drawn), Findings::of(&m));
            println!(
                "{}: ruler-flat {:.0}% -> {:.1}%, triangles {:.2} -> {:.2} M, shapes {} -> {}, loose pieces {} -> {}, {s:.2} s{}",
                l.id,
                drawn.flatness().flat * 100.0,
                m.flatness().flat * 100.0,
                drawn.triangles(0) as f64 / 1e6,
                m.triangles(0) as f64 / 1e6,
                drawn.shapes.len(),
                m.shapes.len(),
                a.floating.len() + a.adrift.len(),
                b.floating.len() + b.adrift.len(),
                faults.iter().map(|f| format!("\n    {f}")).collect::<String>()
            );
            usize::from(!faults.is_empty())
        })
        .sum();
    println!("{bad} of {} are still too flat", list.len());
}
