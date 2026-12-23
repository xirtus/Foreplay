// SPDX-License-Identifier: MPL-2.0
//! Brings a tower down with timed charges and says how fast that runs.
//!
//! `cargo run --release -p foreplay-hometown --features landmark,collapse --example demolition --
//!  [--id LANDMARK | --storeys N] [--seconds S] [--stand S] [--levels M,M,...] [--spread S] [--rate STEPS] [--out DIR] [--fps N]`
//!
//! `--levels` are the heights of the cuts in metres, `--spread` the seconds from the middle of the
//! house to its corners. `--out` writes where every piece is in each frame, see `foreplay_hometown::record`; the view
//! `rockefeller_fall` of Tessera's `skyline` example draws that.
//!
//! Without a landmark it is a plain steel frame, 98 x 31 m, with a stone skin.

use bevy_math::Vec3;
use foreplay_hometown::charges::Plan;
use foreplay_hometown::ground::Ground;
use foreplay_hometown::landmark::{Landmark, steel_frame};
use foreplay_hometown::record::Recorder;
use foreplay_hometown::wreck::Wreck;
use foreplay_polyamour::demolish::Findings;

fn main() {
    let (mut id, mut storeys, mut seconds, mut stand) = (None, 66usize, 6.0f32, 1.0f32);
    let (mut levels, mut spread, mut rate) = (None, None, 60.0f32);
    let (mut out, mut fps) = (None::<std::path::PathBuf>, 24u32);
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        let v = it.next().expect("a value");
        match k.as_str() {
            "--id" => id = Some(v),
            "--storeys" => storeys = v.parse().expect("number"),
            "--seconds" => seconds = v.parse().expect("number"),
            "--stand" => stand = v.parse().expect("number"),
            "--levels" => levels = Some(v.split(',').map(|z| z.parse().expect("metres")).collect()),
            "--spread" => spread = Some(v.parse().expect("number")),
            "--rate" => rate = v.parse().expect("number"),
            "--out" => out = Some(v.into()),
            "--fps" => fps = v.parse().expect("number"),
            _ => panic!("unknown option {k}"),
        }
    }
    let m = match &id {
        Some(id) => (foreplay_polyamour::landmark_set::landmark(id).expect("a landmark").build)().expect("it builds"),
        None => steel_frame(storeys),
    };
    for f in Findings::of(&m).faults() {
        println!("not ready: {f}");
    }
    let t = std::time::Instant::now();
    let l = Landmark::of(&m);
    let mass = l.frame.mass();
    println!("{} parts, {} bear, {} left out, {} joints, {:.0} t, {:.1} s", l.frame.parts.len(), l.bearing, l.left_out.len(), l.frame.joints.len(), mass / 1000.0, t.elapsed().as_secs_f32());
    let (lo, hi) = l.frame.parts.iter().fold((Vec3::MAX, Vec3::MIN), |(a, b), p| (a.min(p.center - p.reach()), b.max(p.center + p.reach())));
    let ground = Ground { lo: lo.truncate(), hi: hi.truncate(), seed: 1, shape: Some(|_, _| 0.0) };
    let mut plan = Plan::for_height(hi.z);
    if let Some(l) = levels {
        plan.levels = l;
    }
    plan.spread = spread.unwrap_or(plan.spread);
    let mut charges = plan.charges(&l.frame);
    println!("{} charges at {:.0?} m, the last after {:.1} s", charges.len(), plan.levels, charges.last().map_or(0.0, |c| c.second));
    let mut film = out.map(|o| Recorder::new(&o, l.frame.parts.clone(), l.from.clone(), m.pieces.len()).expect("a folder to write to"));
    let t = std::time::Instant::now();
    let mut w = Wreck::new(l.frame, ground, 1.0 / rate);
    println!("carries itself after {:.1} s, {} joints had to be made stronger", t.elapsed().as_secs_f32(), w.reinforced);
    let steps = (seconds * rate) as usize;
    let (mut took, mut worst) = (0.0f32, 0.0f32);
    for n in 0..steps {
        let now = n as f32 / rate;
        let fire: Vec<(u32, Vec3)> = charges.iter().take_while(|c| stand + c.second <= now).map(|c| (c.part, c.kick)).collect();
        charges.drain(..fire.len());
        if !fire.is_empty() {
            w.blow(&fire, plan.gap);
        }
        if let Some(f) = &mut film
            && f.frames as f32 <= now * fps as f32
        {
            f.frame(&w).expect("room on the disk");
        }
        let t = std::time::Instant::now();
        w.step(Vec3::ZERO);
        let ms = t.elapsed().as_secs_f32() * 1000.0;
        if let Some(f) = &mut film {
            f.hear(&w, now).expect("room on the disk");
        }
        took += ms;
        worst = worst.max(ms);
        if n % (rate * 0.5) as usize == 0 && n > 0 {
            let top = w.parts.iter().zip(&w.gone).filter(|p| !p.1).map(|p| p.0.center.z).fold(0.0, f32::max);
            println!("{:5.1} s: top {top:6.1} m, {:.0} ms a step ({:.0} standing, {:.0} pieces), {} stand, {} loose, {} awake, strain {:.2}", now + 1.0 / rate, took / (rate * 0.5), w.tally.structure_ms, w.tally.pieces_ms, w.tally.standing_parts, w.tally.loose_bodies, w.tally.awake, w.tally.strain);
            took = 0.0;
        }
    }
    println!("worst step {worst:.0} ms");
}
