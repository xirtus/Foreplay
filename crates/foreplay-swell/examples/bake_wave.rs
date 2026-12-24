// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Solves the wave that ships with the crate and writes its table:
//! `cargo run --release -p foreplay-swell --example bake_wave -- crates/foreplay-swell/assets/hollow.swell [sheet.svg]`
use foreplay_swell::sheet::{AGES, RUNGS, Sheet};
use foreplay_swell::tank::Reef;
use std::fmt::Write;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let sheet = Sheet::solve(Reef::HOLLOW, 0.02).expect("this reef throws a lip");
    println!("ages {:.2} to {:.2}, lands {:.2}, pace {:.2}", sheet.from, sheet.to, sheet.lands, sheet.pace);
    std::fs::write(&args[0], sheet.to_bytes()).expect("the table is written");
    let Some(out) = args.get(1) else { return };
    let mut svg = String::from("<svg xmlns='http://www.w3.org/2000/svg' viewBox='-250 -70 550 900' width='2200' style='background:#fff'>");
    for a in (40..AGES).step_by(5) {
        let row = &sheet.rungs[a * RUNGS..(a + 1) * RUNGS];
        let dy = (a - 40) as f32 * 15.0;
        let pts: String = row.iter().map(|r| format!("{:.2},{:.2} ", r.x * 100.0, -r.y * 100.0 + dy)).collect();
        write!(svg, "<polyline points='{pts}' fill='none' stroke='#06c' stroke-width='0.6'/>").unwrap();
        for r in row {
            write!(svg, "<circle cx='{:.2}' cy='{:.2}' r='{:.2}' fill='#d40'/>", r.x * 100.0, -r.y * 100.0 + dy, 0.25 + r.white).unwrap();
        }
    }
    svg.push_str("</svg>");
    std::fs::write(out, svg).expect("the picture is written");
}
