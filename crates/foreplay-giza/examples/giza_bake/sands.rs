// SPDX-License-Identifier: MPL-2.0
//! The sand of every age: blown in from the western desert by the solver of the dunes, round and
//! over everything that stands, and dug away again when history says so.

use super::land::{Land, ease};
use foreplay_giza::history::{self, SANDS};
use foreplay_giza::pack::Age;
use foreplay_giza::drift::rock;
use foreplay_giza::{CORNER, FIELD};
use foreplay_sand::dunes::{Blow, Dunes};

/// The hollow round the Sphinx: middle, half sides, floor.
const HOLLOW: ([f32; 2], [f32; 2], f32) = ([330.0, 434.0], [48.0, 27.0], -39.65);

/// Years kept in the file.
const YEARS: &[f32] = &[-2620.0, -2500.0, -2180.0, -1900.0, -1402.0, -1399.0, -600.0, 48.0, 56.0, 300.0, 700.0, 1816.0, 1818.0, 1857.0, 1859.0, 1925.0, 1936.0, 2026.0];

fn spot(i: usize) -> [f32; 2] {
    [CORNER[0] + ((i % FIELD.0) as f32 + 0.5) * FIELD.1, CORNER[1] + ((i / FIELD.0) as f32 + 0.5) * FIELD.1]
}

/// How far a place lies from a box, metres.
fn off(p: [f32; 2], at: [f32; 2], half: [f32; 2]) -> f32 {
    let d = [(p[0] - at[0]).abs() - half[0], (p[1] - at[1]).abs() - half[1]];
    d[0].max(0.0).hypot(d[1].max(0.0)) + d[0].max(d[1]).min(0.0)
}

pub fn ages(land: &Land, tops: &[f32], quick: bool) -> Vec<Age> {
    let n = FIELD.0;
    let all = n * n;
    let place: Vec<[f32; 2]> = (0..all).map(spot).collect();
    // where people built and kept clear, 0 to 1; the open desert south and west of it keeps its dunes
    let necropolis: Vec<f32> = place
        .iter()
        .map(|&p| {
            let a = off(p, [-60.0, 60.0], [440.0, 250.0]);
            let b = off(p, [-560.0, 780.0], [150.0, 110.0]);
            let c = off(p, [330.0, 470.0], [130.0, 90.0]);
            ease(150.0, 10.0, a.min(b).min(c))
        })
        .collect();
    let plain = |i: usize, year: f32| ease(3.0, 0.5, land.field[i] - history::river(year).plain);
    let mut d = Dunes::new(n, FIELD.1);
    // the desert is older than the tombs: its dunes have formed before the first of them
    let mean = |i: usize| (1.0 - necropolis[i]) * (2.6 + 2.2 * ease(500.0, 1100.0, place[i][1]) + 1.6 * ease(-500.0, -1100.0, place[i][0]));
    d.rock = rock(&land.field, tops, YEARS[0]);
    d.sand = (0..all).map(mean).collect();
    d.lumps(2.4, 70.0, 5);
    d.lumps(1.2, 28.0, 6);
    let mut turn = 0u32;
    let mut wind = move || {
        turn += 1;
        // mostly from the north-west; the hot winds of spring come from the south-west
        let a = turn as f32 * 2.399;
        let hot = turn.is_multiple_of(7);
        Blow { toward: if hot { -0.75 } else { 0.98 } + 0.30 * a.sin(), speed: if hot { 0.50 } else { 0.42 + 0.06 * (a * 0.7).cos() } }
    };
    let go = |d: &mut Dunes, steps: usize, year: f32, wind: &mut dyn FnMut() -> Blow| {
        for _ in 0..steps {
            let w = wind();
            let dt = d.longest_step(w);
            d.blow(w, dt * 0.98);
            for i in 0..all {
                d.sand[i] *= 1.0 - plain(i, year);
            }
        }
    };
    go(&mut d, if quick { 30 } else { 130 }, YEARS[0], &mut wind);
    let t = std::time::Instant::now();
    let built: Vec<usize> = (0..all).filter(|&i| tops[i] > 0.05 && tops[i] < 14.0).collect();
    let near: Vec<usize> = (0..all).filter(|&i| necropolis[i] > 0.6 && plain(i, 0.0) < 0.5).collect();
    let mut out = Vec::new();
    for (k, &year) in YEARS.iter().enumerate() {
        let want = history::sand(year);
        d.rock = rock(&land.field, tops, year);
        // metres of sand among the tombs at their deepest
        let deep = 3.1 * want.tombs;
        let has = near.iter().map(|&i| d.sand[i]).sum::<f32>() / near.len() as f32;
        let digs = k > 0 && want.tombs < history::sand(YEARS[k - 1]).tombs - 0.02;
        let steps = if quick { 6 } else if digs { 4 } else { (((year - YEARS[k.saturating_sub(1)]) / 14.0) as usize).clamp(8, 46) };
        if digs || has > deep {
            // men with baskets take it from where it lies deepest beside the walls
            let share = (deep / has.max(1e-3)).min(1.0);
            for &i in &near {
                d.sand[i] *= share;
            }
            go(&mut d, steps, year, &mut wind);
        } else {
            for s in 0..steps {
                let now = near.iter().map(|&i| d.sand[i]).sum::<f32>() / near.len() as f32;
                let add = (deep - now).max(0.0) / (steps - s) as f32;
                for (i, &necro) in necropolis.iter().enumerate() {
                    d.sand[i] += add * necro * (1.0 - plain(i, year));
                }
                // what wandered off over the cliff comes in again from the west
                let lost = (0..all).map(|i| mean(i) - d.sand[i] * (1.0 - necropolis[i])).sum::<f32>() / all as f32;
                for (sand, &[x, _]) in d.sand.iter_mut().zip(&place) {
                    *sand = (*sand + lost.max(0.0) * ease(-900.0, -1300.0, x) * 2.0).max(0.0);
                }
                go(&mut d, 1, year, &mut wind);
            }
        }
        // the hollow of the Sphinx is told by history, metre by metre
        let hollow: Vec<(usize, f32)> = (0..all).map(|i| (i, ease(9.0, -2.0, off(place[i], HOLLOW.0, HOLLOW.1)))).filter(|a| a.1 > 0.0).collect();
        let inner: Vec<f32> = hollow.iter().filter(|a| a.1 > 0.99).map(|a| land.field[a.0] + d.sand[a.0]).collect();
        let level = inner.iter().sum::<f32>() / inner.len().max(1) as f32;
        for &(i, w) in &hollow {
            let h = HOLLOW.2 + want.sphinx + (land.field[i] + d.sand[i] - level).clamp(-1.5, 1.5) * (want.sphinx * 0.3).min(0.8);
            d.sand[i] += ((h - (d.rock[i] - 100.0)).max(0.0) - d.sand[i]) * w;
        }
        d.slide(24);
        let over = built.iter().filter(|&&i| d.sand[i] > 0.4).count() as f32 / built.len() as f32;
        println!("  {year}: {:.2} m of {deep:.2} among the tombs, {:.0} % of the roofs under sand, Sphinx {:.1}, {:.0} s", near.iter().map(|&i| d.sand[i]).sum::<f32>() / near.len() as f32, over * 100.0, want.sphinx, t.elapsed().as_secs_f32());
        out.push(Age { year, sand: d.sand.clone() });
    }
    debug_assert!(SANDS.len() >= 2);
    out
}
