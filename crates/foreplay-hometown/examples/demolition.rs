// SPDX-License-Identifier: MPL-2.0
//! Brings a tower down with timed charges and says how fast that runs.
//!
//! `cargo run --release -p foreplay-hometown --features landmark,collapse --example demolition --
//!  [--id LANDMARK | --storeys N] [--seconds S] [--stand S]`
//!
//! Without a landmark it is a plain steel frame, 98 x 31 m, with a stone skin.

use bevy_math::{DVec2, DVec3, Vec2, Vec3};
use foreplay_hometown::ground::Ground;
use foreplay_hometown::landmark::Landmark;
use foreplay_hometown::parts::PartKind;
use foreplay_hometown::wreck::Wreck;
use foreplay_polyamour::building_model::{BuildingModel, Storey, Stuff};
use foreplay_polyamour::demolish::Findings;
use foreplay_polyamour::roman_arch::prism;
use bevy_math::DMat3;

const BAY: f64 = 8.0;
const RISE: f64 = 3.9;

/// Columns every two storeys, beams, a slab a bay and a wall panel a bay.
fn plain(storeys: usize) -> BuildingModel {
    let mut m = BuildingModel { bears: true, ..Default::default() };
    let i_shape = |d: f64, w: f64, web: f64, flange: f64| {
        let (x, y) = (w / 2.0, d / 2.0);
        let half = [(-x, -y), (x, -y), (x, flange - y), (web / 2.0, flange - y), (web / 2.0, y - flange), (x, y - flange), (x, y), (-x, y), (-x, y - flange), (-web / 2.0, y - flange), (-web / 2.0, flange - y), (-x, flange - y)];
        half.map(|(a, b)| DVec2::new(a, b))
    };
    let col = m.shape(prism(&i_shape(0.46, 0.42, 0.05, 0.08), 0.0, RISE * 2.0, 0.0), Stuff::Steel);
    let beam = m.shape(prism(&i_shape(0.60, 0.30, 0.014, 0.024), 0.23, BAY - 0.23, 0.0), Stuff::Steel);
    let (nx, nz) = (12usize, 4usize);
    let at = |i: usize, k: usize, y: f64| DVec3::new(i as f64 * BAY, y, k as f64 * BAY);
    for s in 0..storeys {
        let y = s as f64 * RISE;
        m.storey = s as u16;
        m.storeys.push(Storey { outline: vec![], holes: vec![], elevation: y, height: RISE });
        for i in 0..=nx {
            for k in 0..=nz {
                m.bears = true;
                if s % 2 == 0 {
                    // the prism's Z stands up
                    let up = DMat3::from_cols(DVec3::X, DVec3::NEG_Z, DVec3::Y);
                    m.place(col, at(i, k, y), up, DVec3::ONE);
                }
                let top = y + RISE - 0.16 - 0.30;
                if i < nx {
                    m.place(beam, at(i, k, top), DMat3::from_cols(DVec3::NEG_Z, DVec3::Y, DVec3::X), DVec3::ONE);
                }
                if k < nz {
                    m.place(beam, at(i, k, top), DMat3::IDENTITY, DVec3::ONE);
                }
                if i < nx && k < nz {
                    let (a, b) = (at(i, k, y + RISE - 0.16), at(i + 1, k + 1, y + RISE));
                    m.block(a, b, 0.01, Stuff::Concrete);
                }
                m.bears = false;
                if i < nx && (k == 0 || k == nz) {
                    let out = if k == 0 { -0.45 } else { 0.25 };
                    m.block(at(i, k, y) + DVec3::new(0.0, 0.0, out), at(i + 1, k, y + RISE) + DVec3::new(-0.01, -0.01, out + 0.2), 0.01, Stuff::Limestone);
                }
            }
        }
    }
    m
}

fn main() {
    let (mut id, mut storeys, mut seconds, mut stand) = (None, 66usize, 6.0f32, 1.0f32);
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        let v = it.next().expect("a value");
        match k.as_str() {
            "--id" => id = Some(v),
            "--storeys" => storeys = v.parse().expect("number"),
            "--seconds" => seconds = v.parse().expect("number"),
            "--stand" => stand = v.parse().expect("number"),
            _ => panic!("unknown option {k}"),
        }
    }
    let m = match &id {
        Some(id) if id == "rock" => foreplay_polyamour::skyline_rockefeller::rockefeller_plaza().expect("it builds"),
        Some(id) => (foreplay_polyamour::landmark_set::landmark(id).expect("a landmark").build)().expect("it builds"),
        None => plain(storeys),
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
    let rec = std::env::var("REC").ok();
    let mut out = rec.map(|p| std::io::BufWriter::new(std::fs::File::create(p).unwrap()));
    let halves: Vec<Vec3> = l.frame.parts.iter().map(|p| p.half).collect();
    let kinds: Vec<f32> = l.frame.parts.iter().enumerate().map(|(i, p)| p.kind as u32 as f32 + if i < l.bearing { 100.0 } else { 0.0 }).collect();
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
        let t = std::time::Instant::now();
        w.step(Vec3::ZERO);
        w.events.clear();
        if let (Some(o), 0) = (&mut out, n % 6) {
            use std::io::Write;
            for (i, p) in w.parts.iter().enumerate() {
                let (c, q, h) = (if w.gone[i] { Vec3::splat(-999.0) } else { p.center }, p.rotation, halves[i]);
                for f in [c.x, c.y, c.z, q.x, q.y, q.z, q.w, h.x, h.y, h.z, kinds[i], f32::from(u8::from(w.stands(i as u32)))] { o.write_all(&f.to_le_bytes()).unwrap(); }
            }
        }
        let ms = t.elapsed().as_secs_f32() * 1000.0;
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
