// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Reproducible benchmark CLI for `Hanger::hang` (target: < 1 s for a new outfit).
//!
//! Usage:
//!   cargo run --release --offline -p foreplay-people --example hanger_bench [-- --json]

use foreplay_people::closet::garment;
use foreplay_people::hanger::{Hanger, finish};
use foreplay_people::{Motion, Person, PersonRecipe};
use std::time::Instant;

fn main() {
    let emit_json = std::env::args().any(|a| a == "--json");
    let p = Person::new(&PersonRecipe::woman(1, 1.70, 60.0)).expect("person");
    let pose = Motion::Idle.pose(&p.anatomy, 0.0);
    let skirt = *garment("skater skirt").expect("skirt");
    let top = *garment("tank top").expect("top");
    let tee = *garment("t-shirt").expect("tee");
    let edge = 0.03;

    let mut h = Hanger::default();
    let t0 = Instant::now();
    let d1 = h.hang(&p, &pose, &[skirt, top], 0.0, edge, &mut |_| true).unwrap().unwrap();
    let first_ms = t0.elapsed().as_secs_f32() * 1000.0;
    let c1 = d1.cloth.crossings();

    let t1 = Instant::now();
    let d2 = h.hang(&p, &pose, &[skirt.dyed([0.9, 0.0, 0.3]), top], 0.0, edge, &mut |_| true).unwrap().unwrap();
    let dyed_ms = t1.elapsed().as_secs_f32() * 1000.0;
    let c2 = d2.cloth.crossings();

    let t2 = Instant::now();
    let d3 = h.hang(&p, &pose, &[skirt, tee], 0.0, edge, &mut |_| true).unwrap().unwrap();
    let swap_top_ms = t2.elapsed().as_secs_f32() * 1000.0;
    let c3 = d3.cloth.crossings();

    let t3 = Instant::now();
    let d4 = finish(d3, &p, &pose, &mut || true).unwrap().unwrap();
    let finish_ms = t3.elapsed().as_secs_f32() * 1000.0;
    let c4 = d4.cloth.crossings();

    let mut mg = Hanger::default();
    let t4 = Instant::now();
    let m1 = mg.hang_multigrid(&p, &pose, &[skirt, top], 0.0, edge, &mut |_| true).unwrap().unwrap();
    let mg_first_ms = t4.elapsed().as_secs_f32() * 1000.0;
    let mc1 = m1.cloth.crossings();

    let t5 = Instant::now();
    let m2 = mg.hang_multigrid(&p, &pose, &[skirt.dyed([0.9, 0.0, 0.3]), top], 0.0, edge, &mut |_| true).unwrap().unwrap();
    let mg_dyed_ms = t5.elapsed().as_secs_f32() * 1000.0;
    let mc2 = m2.cloth.crossings();

    let t6 = Instant::now();
    let m3 = mg.hang_multigrid(&p, &pose, &[skirt, tee], 0.0, edge, &mut |_| true).unwrap().unwrap();
    let mg_swap_top_ms = t6.elapsed().as_secs_f32() * 1000.0;
    let mc3 = m3.cloth.crossings();
    let mg_verts = m3.cloth.at.len();
    let mg_tris = m3.cloth.tris.len();
    let mg_first_speedup_x = first_ms / mg_first_ms.max(1e-6);
    let mg_swap_speedup_x = swap_top_ms / mg_swap_top_ms.max(1e-6);

    if emit_json {
        println!(
            "{{\"edge_m\": {edge:.3}, \"first_outfit_ms\": {first_ms:.1}, \"first_crossings\": {c1}, \"dyed_ms\": {dyed_ms:.1}, \"dyed_crossings\": {c2}, \"swap_top_ms\": {swap_top_ms:.1}, \"swap_top_crossings\": {c3}, \"finish_ms\": {finish_ms:.1}, \"finish_crossings\": {c4}, \"multigrid\": {{\"first_outfit_ms\": {mg_first_ms:.1}, \"first_crossings\": {mc1}, \"dyed_ms\": {mg_dyed_ms:.1}, \"dyed_crossings\": {mc2}, \"swap_top_ms\": {mg_swap_top_ms:.1}, \"swap_top_crossings\": {mc3}, \"verts\": {mg_verts}, \"tris\": {mg_tris}, \"first_speedup_x\": {mg_first_speedup_x:.2}, \"swap_speedup_x\": {mg_swap_speedup_x:.2}}}}}"
        );
    } else {
        println!("Hanger bench (edge={edge} m, savile c9202781):");
        println!("  first outfit (skirt+top): {first_ms:7.1} ms  (crossings={c1})");
        println!("  re-dye (cache hit):       {dyed_ms:7.1} ms  (crossings={c2})");
        println!("  swap top (skirt cached):  {swap_top_ms:7.1} ms  (crossings={c3})");
        println!("  finish (finer + 8 step):  {finish_ms:7.1} ms  (crossings={c4})");
        println!("Multigrid Hanger::hang_multigrid (target_edge={edge} m):");
        println!("  first outfit (skirt+top): {mg_first_ms:7.1} ms  (crossings={mc1}, {mg_first_speedup_x:.2}x)");
        println!("  re-dye (cache hit):       {mg_dyed_ms:7.1} ms  (crossings={mc2})");
        println!("  swap top (skirt cached):  {mg_swap_top_ms:7.1} ms  (crossings={mc3}, {mg_swap_speedup_x:.2}x, {mg_verts}v/{mg_tris}t)");
    }
}
