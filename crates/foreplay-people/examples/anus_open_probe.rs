// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Pass-6 open-anus probe: bed counts, the 8-vertex aperture ring, the
//! two-loop boundary census and collar normal signs. The pre-implementation
//! cut/radius sweep table is in docs/people/anus-open-pass-6.md §3.
//! `cargo run --release -p foreplay-people --example anus_open_probe`

use foreplay_people::{Person, PersonRecipe};
use std::collections::{HashMap, HashSet};

fn main() {
    let p = Person::new(&PersonRecipe::woman(12, 1.66, 60.0)).unwrap();
    let b = p.perineum_bed.as_ref().unwrap();
    let h = p.rest_height();
    let c = b.anus_center();
    let rim: Vec<usize> = (0..b.vertex_count()).filter(|&i| b.is_open_rim(i)).collect();
    let rr = foreplay_anatomy::pelvic_system::ANAL_CANAL_INTRO_RADIUS * h;
    let mouth = foreplay_anatomy::pelvic_system::anal_canal_mouth(h, p.pelvic.pubic_landmark()[0], p.pelvic.pubic_landmark()[1]);
    let mut rc = [0.0f32; 3];
    for &i in &rim {
        for k in 0..3 {
            rc[k] += b.rest_positions[i][k] / rim.len() as f32;
        }
    }
    println!(
        "h {h:.5} anus {c:?}\nverts {} tris {} open_rim {} ring r {:.3} mm mouth {mouth:?} rim centroid {rc:?}",
        b.vertex_count(), b.triangles.len(), rim.len(), rr * 1000.0
    );
    let mut und: HashMap<(u32, u32), u32> = HashMap::new();
    let mut dir: HashSet<(u32, u32)> = HashSet::new();
    for t in &b.triangles {
        for k in 0..3 {
            let (x, y) = (t[k], t[(k + 1) % 3]);
            *und.entry(if x < y { (x, y) } else { (y, x) }).or_insert(0) += 1;
            dir.insert((x, y));
        }
    }
    let bedges: Vec<(u32, u32)> = und.iter().filter(|(_, n)| **n == 1).map(|(&e, _)| e).collect();
    let flagged: HashSet<u32> = (0..b.vertex_count() as u32)
        .filter(|&i| b.is_boundary(i as usize) || b.is_open_rim(i as usize))
        .collect();
    let bv: HashSet<u32> = bedges.iter().flat_map(|&(a, c)| [a, c]).collect();
    println!(
        "topology: dup_directed {} over2 {} boundary_edges {} flags_match {}",
        dir.len() < b.triangles.len() * 3,
        und.values().filter(|&&n| n > 2).count(),
        bedges.len(),
        flagged == bv
    );
    let (mut down, mut up) = (0, 0);
    for t in &b.triangles {
        if !t.iter().any(|&i| b.is_open_rim(i as usize)) {
            continue;
        }
        let a = b.rest_positions[t[0] as usize];
        let bb = b.rest_positions[t[1] as usize];
        let cc = b.rest_positions[t[2] as usize];
        let u = [bb[0] - a[0], bb[1] - a[1], bb[2] - a[2]];
        let v = [cc[0] - a[0], cc[1] - a[1], cc[2] - a[2]];
        let ny = u[2] * v[0] - u[0] * v[2];
        if ny < 0.0 { down += 1 } else { up += 1 }
    }
    println!("ring-adjacent collar triangles: down {down} up {up}");
}
