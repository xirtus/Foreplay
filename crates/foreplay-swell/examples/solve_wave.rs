// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Runs the wave tank and prints what came out: `solve_wave OUT.svg [fine]`.
use foreplay_swell::tank::{Reef, Tank};
use std::fmt::Write;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let g = |i: usize, d: f64| args.get(i).and_then(|v| v.parse().ok()).unwrap_or(d);
    let fine = g(1, 0.02);
    let reef = Reef { height: g(2, 0.52), length: g(3, 1.0), trough: g(4, 0.1), shelf: g(5, 0.3), ramp: g(6, 2.6) };
    let clock = std::time::Instant::now();
    let mut tank = Tank::new(reef, fine);
    println!("start {:?} points {}", tank.start, tank.skin.len());
    let mut svg = String::from("<svg xmlns='http://www.w3.org/2000/svg' viewBox='{} -80 600 185' width='2200' style='background:#fff'>");
    let mut bed = String::new();
    for i in -30..=160 {
        let x = f64::from(i) * 0.1;
        write!(bed, "{:.1},{:.1} ", x * 100.0, -tank.bed_at(x) * 100.0).unwrap();
    }
    write!(svg, "<polyline points='{bed}' fill='none' stroke='#964' stroke-width='1.5'/>").unwrap();
    let mut next = 0.0;
    let mut steps = 0;
    while clock.elapsed().as_secs() < 50 {
        let before = tank.clone();
        tank.step();
        let e = tank.books().1;
        if !(e / tank.start.1 - 1.0).abs().lt(&0.05) || tank.skin.len() > 900 {
            println!("the sum broke at {:.3} n {}", before.time, before.skin.len());
            tank = before;
            break;
        }
        steps += 1;
        let over = tank.lip().is_some();
        if tank.time >= next {
            next = tank.time + if over { 0.06 } else { 0.4 };
            let pts: String = tank.skin.iter().map(|d| format!("{:.2},{:.2} ", d.x * 100.0, -d.y * 100.0)).collect();
            write!(svg, "<polyline points='{pts}' fill='none' stroke='{}' stroke-width='0.5'/>", if over { "#06c" } else { "#9ab" }).unwrap();
        }
        if steps % 40 == 0 {
            let (v, e) = tank.books();
            let top = tank.skin.iter().fold(0.0f64, |a, d| a.max(d.y));
            let fast = tank.skin.iter().fold(0.0f64, |a, d| a.max(d.u.hypot(d.v)));
            println!("t {:.3} n {} vol {:+.4} energy {:+.3}% top {:.3} fastest {:.2} over {} ({:.0}s)", tank.time, tank.skin.len(), v - tank.start.0, (e / tank.start.1 - 1.0) * 100.0, top, fast, over, clock.elapsed().as_secs_f32());
        }
        if tank.landed() {
            println!("landed at {:.3} after {steps} steps", tank.time);
            break;
        }
    }
    let pts: String = tank.skin.iter().map(|d| format!("{:.2},{:.2} ", d.x * 100.0, -d.y * 100.0)).collect();
    write!(svg, "<polyline points='{pts}' fill='none' stroke='#d00' stroke-width='0.8'/></svg>").unwrap();
    let at = tank.lip().map_or(0.0, |l| tank.skin[l].x);
    std::fs::write(&args[0], svg.replacen("{}", &format!("{:.0}", at * 100.0 - 400.0), 1)).unwrap();
}
