// SPDX-License-Identifier: MPL-2.0
//! Fills the plant spots of a house with Flora's trees, ferns and flowers.

use bevy_math::{Quat, Vec3};
use foreplay_flora::flowers::{FlowerLod, FlowerRecipe, FlowerSpecies, FlowerWind, grow_flower};
use foreplay_flora::grow::grow;
use foreplay_flora::species::{BEECH, BIRCH, MAPLE, OAK, Species};
use foreplay_flora::splat::oct_decode_cpu;
use foreplay_flora::understory::{
    UnderstoryLod, UnderstoryPlant, UnderstorySpecies, UnderstoryWind,
};
use foreplay_homestead::look::Look;
use foreplay_homestead::mesh::{HouseMesh, Pen, PlantKind, PlantSpot};
use foreplay_homestead::yard::simple_plant;

pub fn plant(m: &mut HouseMesh) {
    let trees = [
        grow(&BEECH, 5),
        grow(&OAK, 9),
        grow(&MAPLE, 3),
        grow(&BIRCH, 4),
    ];
    for s in m.plants.clone() {
        let mut p = Pen::new(m, s.at, s.yaw, s.owner, s.seed);
        match s.kind {
            PlantKind::StreetTree => tree(&mut p, &trees[3], &BIRCH, s.height, 40_000),
            PlantKind::GardenTree => tree(&mut p, &trees[1], &OAK, s.height, 9_000),
            PlantKind::Flowers => {
                const BED: [FlowerSpecies; 4] = [
                    FlowerSpecies::WildGeranium,
                    FlowerSpecies::OxeyeDaisy,
                    FlowerSpecies::DogRose,
                    FlowerSpecies::BeardedIris,
                ];
                let k = (s.seed / 7 % 6) as usize;
                if k < 4 {
                    for j in 0..5u32 {
                        let a = j as f32 * 2.4;
                        let r = 0.05 * (j as f32).sqrt();
                        let mut q = p.within(
                            Vec3::new(a.cos() * r, a.sin() * r, -0.01),
                            Quat::from_rotation_z(a),
                        );
                        flower(
                            &mut q,
                            BED[k],
                            s.seed + j,
                            s.height * (0.75 + 0.1 * j as f32),
                        );
                    }
                } else {
                    fern(&mut p, UnderstorySpecies::LadyFern, &s);
                }
            }
            PlantKind::Potted if s.height < 0.55 => {
                if s.seed % 2 == 0 {
                    flower(&mut p, FlowerSpecies::MothOrchid, s.seed, s.height);
                } else {
                    fern(&mut p, UnderstorySpecies::SwordFern, &s);
                }
            }
            _ => simple_plant(m, &s),
        }
    }
    // woods behind the gardens and along the far side of the street
    let kinds = [BEECH, OAK, MAPLE, BIRCH];
    let spots = (0..76u32).map(|k| {
        let r = |j: u32| ((k * 7 + j).wrapping_mul(0x9e37_79b1) >> 8) as f32 / 16_777_216.0;
        let x = -95.0 + 4.6 * k as f32 + 3.0 * r(1);
        let at = if k < 46 {
            Vec3::new(x, if k % 3 == 2 { 62.0 } else { 46.0 } + 9.0 * r(2), 0.0)
        } else {
            // both ends of the street
            let side = if k % 2 == 0 { -1.0 } else { 1.0 };
            Vec3::new(
                side * (72.0 + 16.0 * r(1)),
                -34.0 + 2.8 * (k - 46) as f32,
                0.0,
            )
        };
        (k, at, 11.0 + 8.0 * r(3))
    });
    for (k, at, h) in spots {
        let i = (k * 5 % 7 % 4) as usize;
        let mut p = Pen::new(
            m,
            at,
            k as f32 * 2.1,
            foreplay_hometown::parts::Owner::default(),
            k + 77,
        );
        tree(&mut p, &trees[i], &kinds[i], h, 7_000);
    }
}

fn z_up(p: [f32; 3]) -> Vec3 {
    Vec3::new(p[0], -p[2], p[1])
}

fn tree(p: &mut Pen, t: &foreplay_flora::grow::TreeModel, sp: &Species, height: f32, most: usize) {
    let k = height / t.height;
    let piece = p.begin(Look::Soil, sp.bark.map(|c| c * 1.3));
    let first = p.mesh.positions.len() as u32;
    for v in &t.bark {
        let q = z_up(v.pos) * k;
        p.vertex(q, z_up(oct_decode_cpu(v.normal).to_array()), q);
    }
    for i in t.bark_index[..t.bark_counts[if most < 10_000 {
        t.bark_counts.len() / 2
    } else {
        0
    }] as usize]
        .chunks_exact(3)
    {
        p.tri(piece, [first + i[0], first + i[1], first + i[2]]);
    }
    // half of each blade, base to tip: (along, across)
    const HALF: [[f32; 2]; 9] = [
        [0.0, 0.03],
        [0.10, 0.45],
        [0.30, 0.62],
        [0.36, 0.42],
        [0.52, 1.0],
        [0.60, 0.52],
        [0.74, 0.62],
        [0.80, 0.30],
        [1.0, 0.02],
    ];
    // leaves are sorted so that any number from the front fills the crown evenly; fewer are larger
    let share = 1.0f32.min(most as f32 / t.leaves.len() as f32);
    let grown = k.powf(0.35) * share.powf(-0.42).min(3.5);
    let far = most < 10_000;
    for l in &t.leaves[..(t.leaves.len() as f32 * share) as usize] {
        let (n, a) = (
            z_up(oct_decode_cpu(l.normal).to_array()),
            z_up(oct_decode_cpu(l.axis).to_array()),
        );
        let side = n.cross(a).normalize_or(Vec3::X);
        let base = z_up(l.pos) * k;
        let size = l.size * grown;
        let wide = size * ((l.wind >> 16) & 0xff) as f32 / 127.0 * 0.5;
        let tint = (l.rank_ao >> 24) as f32 / 255.0;
        let c: Vec<f32> = (0..3)
            .map(|i| sp.leaf_summer[i] * (0.75 + 0.5 * tint))
            .collect();
        let piece = p.begin(Look::Leaf, [c[0], c[1], c[2]]);
        let first = p.mesh.positions.len() as u32;
        let outline: &[[f32; 2]] = if far {
            &[[0.0, 0.1], [0.5, 0.9], [1.0, 0.1]]
        } else {
            &HALF
        };
        for h in outline {
            let mid = base + a * h[0] * size - n * (h[0] * h[0] * 0.14 * size);
            for s in [-1.0f32, 0.0, 1.0] {
                let q = mid + side * s * h[1] * wide + n * s.abs() * 0.10 * wide;
                p.vertex(
                    q,
                    (n - side * s * 0.25).normalize(),
                    Vec3::new(h[0] * size, s * h[1] * wide, 0.0),
                );
            }
        }
        for i in 0..outline.len() as u32 - 1 {
            for s in 0..2 {
                let v = first + i * 3 + s;
                p.quad(piece, [v, v + 3, v + 4, v + 1]);
            }
        }
    }
}

/// Draws triangles whose colour comes with the vertices: neighbouring ones of about the same
/// colour become one piece.
fn painted(p: &mut Pen, v: &[(Vec3, Vec3, [f32; 3])], index: &[u32], k: f32) {
    let first = p.mesh.positions.len() as u32;
    for q in v {
        p.vertex(q.0 * k, q.1, q.0 * k);
    }
    let mut now = ([9.0f32; 3], 0);
    for t in index.chunks_exact(3) {
        let c: [f32; 3] =
            std::array::from_fn(|i| t.iter().map(|&j| v[j as usize].2[i]).sum::<f32>() / 3.0);
        if (0..3).any(|i| (c[i] - now.0[i]).abs() > 0.02) {
            now = (c, p.begin(Look::Plastic, c));
        }
        p.tri(now.1, [first + t[0], first + t[1], first + t[2]]);
    }
}

fn flower(p: &mut Pen, s: FlowerSpecies, seed: u32, height: f32) {
    let m = grow_flower(&FlowerRecipe::new(s, u64::from(seed))).mesh(
        if s == FlowerSpecies::MothOrchid {
            FlowerLod::Close
        } else {
            FlowerLod::Mid
        },
        FlowerWind::still(),
    );
    let v: Vec<_> = m
        .vertices
        .iter()
        .map(|v| {
            (
                z_up(v.position.to_array()),
                z_up(v.normal.to_array()),
                v.color,
            )
        })
        .collect();
    let top = v.iter().map(|q| q.0.z).fold(0.01, f32::max);
    painted(p, &v, &m.indices, height / top);
}

fn fern(p: &mut Pen, s: UnderstorySpecies, spot: &PlantSpot) {
    let m = UnderstoryPlant::grow(s, u64::from(spot.seed))
        .mesh(UnderstoryLod::Medium, UnderstoryWind::default());
    let v: Vec<_> = m
        .vertices
        .iter()
        .map(|v| (z_up(v.position), z_up(v.normal), v.color))
        .collect();
    let top = v.iter().map(|q| q.0.z).fold(0.01, f32::max);
    painted(p, &v, &m.indices, spot.height / top);
}
