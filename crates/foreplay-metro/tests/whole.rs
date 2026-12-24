// SPDX-License-Identifier: MPL-2.0
//! A house made whole has to come apart into real things: closed solids of one material.

use foreplay_metro::building::{BuildingSpec, building, whole};
use foreplay_metro::solid::{closed, standing};
use foreplay_metro::station::{StationSpec, station, station_whole};
use foreplay_metro::tunnel::tunnel_whole;
use foreplay_metro::works::{Finish, Works};
use foreplay_polyamour::demolish::{Findings, demolishable};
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
        let found = Findings::of(&full.model);
        for i in found.adrift.iter().chain(&found.floating).take(12) {
            let (i, b) = (*i as usize, &boxes[*i as usize]);
            println!("  hangs {:?} at {:.2} half {:.2}", full.coats[i].finish, b.center, b.half);
        }
        demolishable(&full.model).unwrap();
    }
}

#[test]
fn station_and_tunnel_come_apart_too() {
    let spec = StationSpec::default();
    let light = station(&spec);
    let sum = |w: &Works, f: Finish| w.model.boxes().iter().zip(&w.coats).filter(|b| b.1.finish == f).map(|b| b.0.half.x * b.0.half.y * b.0.half.z * 8.0).sum::<f64>();
    for (name, full) in [("station", station_whole(&spec)), ("tunnel", tunnel_whole(16))] {
        let (bears, adrift) = standing(&full, 0.004);
        let boxes = full.model.boxes();
        let long = boxes.iter().map(|b| b.half.max_element() * 2.0).fold(0.0, f64::max);
        let mut count: HashMap<Finish, (usize, usize)> = HashMap::new();
        for (p, c) in full.model.pieces.iter().zip(&full.coats) {
            let e = count.entry(c.finish).or_default();
            *e = (e.0 + 1, e.1 + usize::from(p.bears));
        }
        println!("{name}: {} pieces, {bears} bear, longest {long:.2} m, open {:?}\n  {count:?}", full.model.pieces.len(), open_ones(&full));
        assert!(adrift.is_empty() && bears > 100 && bears < 20_000);
        assert!(open_ones(&full).is_empty());
        demolishable(&full.model).unwrap();
        assert!(long < 4.95);
        // the roof must stand on the columns, not hang in the air
        let roof = boxes.iter().filter(|b| b.center.y > 4.0 && b.half.x * b.half.z > 0.8);
        assert!(roof.clone().count() > 4 && roof.clone().all(|b| b.bears), "{:?}", roof.filter(|b| !b.bears).map(|b| (b.stuff, b.center)).take(5).collect::<Vec<_>>());
        if name == "station" {
            // cutting loses nothing
            let (a, b) = (sum(&light, Finish::Grout), sum(&full, Finish::Grout));
            assert!((a - b).abs() < a * 0.01, "{a} {b}");
        }
    }
}

#[test]
fn the_grand_station_comes_apart() {
    let full = foreplay_metro::grand::grand_whole(foreplay_metro::grand::NAME);
    let (bears, adrift) = standing(&full, 0.004);
    let boxes = full.model.boxes();
    println!("{} pieces of {} shapes, {bears} bear, {} adrift, open {:?}", full.model.pieces.len(), full.model.shapes.len(), adrift.len(), open_ones(&full));
    for (p, (c, b)) in full.model.pieces.iter().zip(full.coats.iter().zip(&boxes)) {
        if !closed(&full.model.shapes[p.shape as usize].lods[0].mesh) {
            println!("  open {:?} at {:.2} half {:.3}", c.finish, b.center, b.half);
        }
    }
    let found = Findings::of(&full.model);
    for i in found.adrift.iter().chain(&found.floating).take(16) {
        let (i, b) = (*i as usize, &boxes[*i as usize]);
        println!("  hangs {:?} at {:.2} half {:.2}", full.coats[i].finish, b.center, b.half);
    }
    assert!(adrift.is_empty() && bears > 800 && bears < 20_000);
    assert!(open_ones(&full).is_empty());
    assert!(full.model.pieces.len() < 75_000);
    demolishable(&full.model).unwrap();
    // the vault over the platform is part of what stands
    let crown = boxes.iter().filter(|b| b.stuff == foreplay_polyamour::building_model::Stuff::Concrete && b.center.y > 5.5 && b.center.z < 6.0);
    assert!(crown.clone().count() > 60 && crown.clone().all(|b| b.bears));
}
