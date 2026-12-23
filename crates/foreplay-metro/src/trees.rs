// SPDX-License-Identifier: MPL-2.0
//! Street trees grown by Flora.

use bevy_math::{DMat3, DVec2, DVec3, Vec3};
use foreplay_flora::grow::{TreeModel, grow};
use foreplay_flora::species::{MAPLE, OAK, Species};
use foreplay_flora::splat::oct_decode_cpu;
use crate::works::{Coat, Finish, Works, coat, face, vert};
use foreplay_polyamour::building_pieces::PieceMesh;

/// Half of a blade, base to tip: along, across.
const HALF: [[f32; 2]; 7] = [[0.0, 0.03], [0.12, 0.45], [0.32, 0.62], [0.52, 1.0], [0.72, 0.62], [0.86, 0.28], [1.0, 0.02]];

/// Two young trees, their crowns kept clear of heads and lorries.
#[must_use]
pub fn street_trees() -> Vec<Works> {
    // pruned for a street: trunk bare to over head height, crown narrow and loose
    let street = |sp: Species| Species { crown_base: 0.40, crown_radius: 0.25, points: sp.points / 2, leaf_density: sp.leaf_density * 0.6, ..sp };
    [(&street(MAPLE), 3, 9.4), (&street(OAK), 9, 8.3)].into_iter().map(|(sp, seed, high)| tree(&grow(sp, seed), sp, high)).collect()
}

fn tree(t: &TreeModel, sp: &Species, high: f32) -> Works {
    let k = high / t.height;
    let mut w = Works::default();
    let mut bark = PieceMesh::default();
    for v in &t.bark {
        vert(&mut bark, (Vec3::from(v.pos) * k).as_dvec3(), oct_decode_cpu(v.normal).as_dvec3(), DVec2::ZERO);
    }
    for i in t.bark_index[..t.bark_counts[0] as usize].chunks_exact(3) {
        face(&mut bark, [i[0], i[1], i[2]]);
    }
    let shade = Vec3::from(sp.bark);
    w.add(bark, Coat { finish: Finish::Bark, color: shade });
    let most = 42_000;
    let share = 1.0f32.min(most as f32 / t.leaves.len() as f32);
    let grown = k.powf(0.35) * share.powf(-0.42).min(1.5);
    // a few tints of leaf, each its own mesh
    let mut leaves = vec![PieceMesh::default(); 6];
    for l in &t.leaves[..(t.leaves.len() as f32 * share) as usize] {
        let (n, a) = (oct_decode_cpu(l.normal), oct_decode_cpu(l.axis));
        let side = n.cross(a).normalize_or(Vec3::X);
        let base = Vec3::from(l.pos) * k;
        let size = l.size * grown;
        let wide = size * ((l.wind >> 16) & 0xff) as f32 / 127.0 * 0.5;
        let m = &mut leaves[((l.rank_ao >> 24) as usize * 6 / 256).min(5)];
        let mut last = [0; 3];
        for (j, h) in HALF.iter().enumerate() {
            let mid = base + a * h[0] * size - n * (h[0] * h[0] * 0.14 * size);
            let row = [-1.0f32, 0.0, 1.0].map(|s| {
                let q = mid + side * s * h[1] * wide + n * s.abs() * 0.10 * wide;
                vert(m, q.as_dvec3(), (n - side * s * 0.25).normalize().as_dvec3(), DVec2::ZERO)
            });
            if j > 0 {
                for s in 0..2 {
                    face(m, [last[s], row[s], row[s + 1]]);
                    face(m, [last[s], row[s + 1], last[s + 1]]);
                }
            }
            last = row;
        }
    }
    for (i, m) in leaves.into_iter().enumerate() {
        let c = Vec3::from(sp.leaf_summer) * (0.75 + 0.1 * i as f32);
        w.add(m, Coat { finish: Finish::Leaf, color: c });
    }
    // the pit: earth, an iron grate in two halves, a guard round the trunk
    let v = DVec3::new;
    w.block(v(-0.62, -0.30, -0.62), v(0.62, 0.012, 0.62), 0.02, coat(Finish::Earth, 0.07, 0.05, 0.035));
    let iron = coat(Finish::CastIron, 0.05, 0.045, 0.042);
    for i in 0..18 {
        let x = -0.60 + 1.2 * f64::from(i) / 17.0;
        for s in [-1.0, 1.0] {
            let from = if x.abs() < 0.24 { 0.24 } else { 0.012 };
            w.block_turned(v(x, 0.022, s * (from + 0.62) * 0.5), v(0.036, 0.022, 0.62 - from), 0.003, iron, DMat3::IDENTITY);
        }
    }
    for s in [-1.0, 1.0] {
        w.block(v(-0.64, 0.008, s * 0.63 - 0.02), v(0.64, 0.034, s * 0.63 + 0.02), 0.003, iron);
        w.block(v(s * 0.63 - 0.02, 0.008, -0.64), v(s * 0.63 + 0.02, 0.034, 0.64), 0.003, iron);
    }
    w
}
