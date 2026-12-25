// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Lets the pilot ride and prints how it goes: `try_ride [play 0..1] [seconds] [fly] [paddle] [start]`.
use foreplay_swell::ride::{Pilot, Ride, STEP};
use foreplay_swell::wave::Wave;

fn main() {
    let a: Vec<f32> = std::env::args().skip(1).filter_map(|v| v.parse().ok()).collect();
    let (play, long) = (a.first().copied().unwrap_or(0.0), a.get(1).copied().unwrap_or(20.0));
    let w = Wave::default();
    let mut t = a.get(4).copied().unwrap_or(10.0);
    let mut r = if a.len() > 3 { Ride::paddle(&w, t) } else { Ride::start(&w, t, 9.0) };
    for i in 0..(long / STEP) as usize {
        let c = Pilot { play, fly: a.get(2).is_some_and(|f| *f > 0.0) }.steer(&r, &w, t);
        r.step(&w, t, &c, |e| println!("{t:.2} {e:?}"));
        t += STEP;
        if i % 36 == 0 {
            println!("{t:.1} {:?} ahead {:+.1} y {:.2} z {:.2} rung {:.0} vel ({:.1} {:.1} {:.1}) rise {:.2} up {:.2} steer {:+.2} stall {:.2} tube {:.1} white {:.2} bite {:.0}", r.state, r.ahead(&w, t), r.at.y, r.at.z, r.rung, r.vel.x, r.vel.y, r.vel.z, r.rise, r.up.y, c.steer, c.stall, r.tube, r.spot.white, r.push);
        }
    }
}
