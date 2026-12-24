// SPDX-License-Identifier: MPL-2.0
//! Draws the city's street plan as an SVG map: `cargo run -p foreplay-isla --example street_plan -- plan.svg`

use std::fmt::Write as _;

use foreplay_isla::streets::{Streets, Use};
use foreplay_isla::{DISTRICTS, Quarter};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let to = std::env::args().nth(1).unwrap_or_else(|| "plan.svg".into());
    let s = Streets::plan();
    let mut svg = String::from("<svg xmlns='http://www.w3.org/2000/svg' viewBox='-1450 -2080 2900 3900' width='1450' height='1950'><rect x='-1450' y='-2080' width='2900' height='3900' fill='#b9c49a'/>");
    let path = |p: &[bevy_math::DVec2]| p.iter().map(|p| format!("{:.1},{:.1}", p.x, p.y)).collect::<Vec<_>>().join(" ");
    for w in &s.ways {
        write!(svg, "<polyline points='{}' fill='none' stroke='#fff' stroke-width='{:.1}' stroke-linecap='round'/>", path(&w.line), w.half * 2.0 + w.walk * 2.0)?;
    }
    for b in &s.blocks {
        let fill = match (b.what, DISTRICTS[b.district].quarter) {
            (Use::Park, _) => "#7fae62",
            (Use::Landmark(_), _) => "#c2543d",
            (_, Quarter::NewYork) => "#8d93a3",
            (_, Quarter::SanFrancisco) => "#c9a27e",
            (_, Quarter::OldEurope) => "#b58f6c",
            (_, Quarter::Medina | Quarter::Mosques) => "#c47f5a",
            (_, Quarter::MainStreet) => "#a8866f",
            _ => "#a9b182",
        };
        write!(svg, "<polygon points='{}' fill='{fill}'/>", path(&b.kerb))?;
    }
    svg.push_str("</svg>");
    std::fs::write(&to, svg)?;
    println!("{} streets, {} blocks, {} junctions, {} landmarks: {to}", s.ways.len(), s.blocks.len(), s.junctions.len(), s.plots.len());
    Ok(())
}
