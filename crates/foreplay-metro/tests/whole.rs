// SPDX-License-Identifier: MPL-2.0
//! A house made whole has to come apart into real things: closed solids of one material.

use bevy_math::DVec3;
use foreplay_metro::building::{BuildingSpec, building, whole};
use foreplay_metro::solid::closed;
use foreplay_metro::works::{Finish, Works};
use std::collections::HashMap;

/// Kinds of finish whose shapes are open, with how many shapes and pieces.
fn open_ones(w: &Works) -> HashMap<Finish, (usize, usize)> {
    let mut used: HashMap<u32, (Finish, usize)> = HashMap::new();
    for (p, c) in w.model.pieces.iter().zip(&w.coats) {
        used.entry(p.shape).or_insert((c.finish, 0)).1 += 1;
    }
    let mut out: HashMap<Finish, (usize, usize)> = HashMap::new();
    for (s, (f, n)) in used {
        if !closed(&w.model.shapes[s as usize].lods[0].mesh) {
            let e = out.entry(f).or_default();
            *e = (e.0 + 1, e.1 + n);
        }
    }
    out
}

/// How many pieces bear, and which of them do not reach the lowest through others they touch.
fn standing(w: &Works, gap: f64) -> (usize, Vec<usize>) {
    let boxes = w.model.boxes();
    let ends: Vec<(DVec3, DVec3)> = boxes.iter().map(|b| {
        let r = (0..3).map(|k| b.axes[k].abs() * [b.half.x, b.half.y, b.half.z][k]).sum::<DVec3>();
        (b.center - r - gap * 0.5, b.center + r + gap * 0.5)
    }).collect();
    let bears: Vec<usize> = (0..boxes.len()).filter(|i| boxes[*i].bears).collect();
    let foot = bears.iter().map(|i| ends[*i].0.y).fold(f64::MAX, f64::min) + 0.05;
    let mut grid: HashMap<[i32; 3], Vec<usize>> = HashMap::new();
    let cells = |i: usize| {
        let (a, b) = (ends[i].0.floor().as_ivec3(), ends[i].1.floor().as_ivec3());
        (a.x..=b.x).flat_map(move |x| (a.y..=b.y).flat_map(move |y| (a.z..=b.z).map(move |z| [x, y, z])))
    };
    for i in &bears {
        cells(*i).for_each(|c| grid.entry(c).or_default().push(*i));
    }
    let mut seen = vec![false; boxes.len()];
    let mut next: Vec<usize> = bears.iter().copied().filter(|i| ends[*i].0.y < foot).collect();
    next.iter().for_each(|i| seen[*i] = true);
    while let Some(i) = next.pop() {
        for c in cells(i) {
            for k in &grid[&c] {
                if !seen[*k] && ends[i].0.cmple(ends[*k].1).all() && ends[*k].0.cmple(ends[i].1).all() {
                    seen[*k] = true;
                    next.push(*k);
                }
            }
        }
    }
    let adrift = bears.iter().copied().filter(|i| !seen[*i]).collect();
    (bears.len(), adrift)
}

#[test]
fn a_whole_house_is_made_of_closed_solids_that_stand() {
    for (seed, wide) in [(1, 7.6), (4, 11.0), (9, 9.0)] {
        let s = BuildingSpec::pick(seed, wide, 20.0);
        let (light, full) = (building(&s), whole(&s));
        let (bears, adrift) = standing(&full, 0.004);
        println!("{:?}, {} floors: {} pieces in the street, {} whole, {bears} bear, {} of them adrift", s.style, s.storeys, light.model.pieces.len(), full.model.pieces.len(), adrift.len());
        let boxes = full.model.boxes();
        for i in adrift.iter().take(12) {
            println!("  adrift {:?} at {:.2} half {:.2}", full.coats[*i].finish, boxes[*i].center, boxes[*i].half);
        }
        assert_eq!(full.model.pieces.len(), full.coats.len());
        let mut lumps: HashMap<Finish, (usize, f64)> = HashMap::new();
        let mut count: HashMap<Finish, usize> = HashMap::new();
        for (p, c) in full.model.pieces.iter().zip(&full.coats) {
            *count.entry(c.finish).or_default() += 1;
            let q = &full.model.shapes[p.shape as usize];
            let v = (q.hi - q.lo).to_array().iter().product::<f64>();
            if v > 0.6 {
                let e = lumps.entry(c.finish).or_default();
                *e = (e.0 + 1, e.1.max(v));
            }
        }
        println!("  {count:?}\n  big: {lumps:?}\n  open: {:?}", open_ones(&full));
        assert!(full.model.pieces.len() < 60_000 && bears < 20_000);
        assert!(adrift.is_empty());
        assert!(open_ones(&full).is_empty());
    }
}
