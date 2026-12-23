// SPDX-License-Identifier: MPL-2.0
//! What the triangles of the kept level are spent on: `heavy LEVEL-FILE`.
use foreplay_metro::pack::Pack;
use foreplay_metro::works::Finish;
use std::collections::HashMap;
fn main() {
    let file = std::env::args().nth(1).unwrap_or_else(|| "level-12-32-4".into());
    let Some(p) = Pack::load(&foreplay_metro::pack::keep().join(file), 1) else { return println!("no such level") };
    let tris = |l: [u32; 2]| p.runs[l[0] as usize..(l[0] + l[1]) as usize].iter().map(|r| r[1] as usize).sum::<usize>();
    let mut used: Vec<(u32, u32)> = vec![(0, 0); p.shapes.len()];
    for q in &p.pieces {
        used[q.shape as usize].0 += 1;
        used[q.shape as usize].1 = q.coat & 0x3f_ffff;
    }
    let mut by: HashMap<u32, [usize; 4]> = HashMap::new();
    let mut size = [[0usize; 2]; 8];
    for (s, u) in p.shapes.iter().zip(&used) {
        let n = tris(s.lods[0]);
        let e = by.entry(p.coats[u.1 as usize][3] as u32).or_default();
        *e = [e[0] + 1, e[1] + u.0 as usize, e[2] + n, e[3] + n * u.0 as usize];
        let k = (n.max(1).ilog10() as usize).min(7);
        size[k] = [size[k][0] + 1, size[k][1] + n];
    }
    let mut all: Vec<_> = by.into_iter().collect();
    all.sort_by_key(|a| std::cmp::Reverse(a.1[2]));
    println!("finish number, shapes, pieces, triangles kept, triangles if all were drawn ({} = lacquer, {} = brick)", Finish::Lacquer as u8, Finish::Brick as u8);
    all.iter().for_each(|a| println!("{:3} {:?}", a.0, a.1));
    println!("by size of shape (powers of ten): shapes, triangles {size:?}");
}
