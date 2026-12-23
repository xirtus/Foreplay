// SPDX-License-Identifier: MPL-2.0
//! Brings a tower down with timed charges and says how fast that runs.
//!
//! `cargo run --release -p foreplay-hometown --features landmark,collapse --example demolition --
//!  [--id LANDMARK | --storeys N] [--seconds S] [--stand S] [--out DIR] [--fps N]`
//!
//! `--out` writes where every piece is in each frame, see `foreplay_hometown::record`; the view
//! `rockefeller_fall` of Tessera's `skyline` example draws that.
//!
//! Without a landmark it is a plain steel frame, 98 x 31 m, with a stone skin.

use bevy_math::{Vec2, Vec3};
use foreplay_hometown::ground::Ground;
use foreplay_hometown::landmark::{Landmark, steel_frame};
use foreplay_hometown::parts::PartKind;
use foreplay_hometown::record::Recorder;
use foreplay_hometown::wreck::Wreck;
use foreplay_polyamour::demolish::Findings;

fn main() {
    let (mut id, mut storeys, mut seconds, mut stand) = (None, 66usize, 6.0f32, 1.0f32);
    let (mut out, mut fps) = (None::<std::path::PathBuf>, 24u32);
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        let v = it.next().expect("a value");
        match k.as_str() {
            "--id" => id = Some(v),
            "--storeys" => storeys = v.parse().expect("number"),
            "--seconds" => seconds = v.parse().expect("number"),
            "--stand" => stand = v.parse().expect("number"),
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
    // the lowest columns, the middle rows first
    let mid = (lo + hi) * 0.5;
    let low: Vec<u32> = (0..l.bearing).filter(|&i| l.frame.parts[i].kind == PartKind::Column && l.frame.parts[i].center.z - l.frame.parts[i].reach().z < lo.z.max(0.0) + 0.05 * (hi.z - lo.z)).map(|i| i as u32).collect();
    let when = |p: Vec3| 0.6 * (Vec2::new(p.x - mid.x, p.y - mid.y).length() / (hi - lo).truncate().length()) * 2.0;
    let mut charges: Vec<(f32, u32)> = low.iter().map(|&i| (stand + when(l.frame.parts[i as usize].center), i)).collect();
    charges.sort_by(|a, b| a.0.total_cmp(&b.0));
    println!("{} charges", charges.len());
    const RATE: f32 = 60.0;
    let mut film = out.map(|o| Recorder::new(&o, l.frame.parts.clone(), l.from.clone(), m.pieces.len()).expect("a folder to write to"));
    let t = std::time::Instant::now();
    let mut w = Wreck::new(l.frame, ground, 1.0 / RATE);
    println!("carries itself after {:.1} s, {} joints had to be made stronger", t.elapsed().as_secs_f32(), w.reinforced);
    let steps = (seconds * RATE) as usize;
    let (mut took, mut worst) = (0.0f32, 0.0f32);
    for n in 0..steps {
        let now = n as f32 / RATE;
        let fire: Vec<(u32, Vec3)> = charges
            .iter()
            .take_while(|c| c.0 <= now)
            // out of the way, towards the middle of the house
            .map(|c| (c.1, (mid - w.parts[c.1 as usize].center).with_z(0.0).normalize_or(Vec3::X) * 9.0))
            .collect();
        charges.drain(..fire.len());
        if !fire.is_empty() {
            w.blow(&fire, 1.2);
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
        if n % 30 == 29 {
            let top = w.parts.iter().zip(&w.gone).filter(|p| !p.1).map(|p| p.0.center.z).fold(0.0, f32::max);
            println!("{:5.1} s: top {top:6.1} m, {:.0} ms a step ({:.0} standing, {:.0} pieces), {} stand, {} loose, {} awake, strain {:.2}", now + 1.0 / RATE, took / 30.0, w.tally.structure_ms, w.tally.pieces_ms, w.tally.standing_parts, w.tally.loose_bodies, w.tally.awake, w.tally.strain);
            took = 0.0;
        }
    }
    println!("worst step {worst:.0} ms");
}
