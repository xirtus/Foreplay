// SPDX-License-Identifier: MPL-2.0
//! `cargo run --release -p foreplay-polyamour --example eiffel_bake -- OUT.bin` writes the Eiffel
//! Tower and a row of Paris houses as small meshes for `foreplay-flame`'s scene of them, which has
//! to load in a browser.
//!
//! The file, little endian, holds two meshes one after the other. Each: vertices, indices (u32
//! each), low corner and size of the box round it (3 x f32 each), then a vertex as 4 x u16 (place
//! in the box, and a mark), then the indices as u32. The mark of the tower is the number of the
//! piece; that of the houses is 8 times it plus 0 stone, 1 roof, 2 window, 3 iron, 4 wood.

use bevy_math::Vec3;
use foreplay_polyamour::building_model::{BuildingModel, Stuff};
use foreplay_polyamour::city_eiffel::{EiffelSpec, eiffel_tower};
use foreplay_polyamour::city_paris::{RowSpec, haussmann_row};
use std::collections::HashMap;

/// `level` is the detail level, triangles smaller than `least` m² are left out, `mark` gives the fourth number of a vertex.
fn bake(
    m: &BuildingModel,
    level: usize,
    least: f32,
    mark: impl Fn(usize, Stuff) -> u16,
    file: &mut Vec<u8>,
) {
    let (mut all, mut corners) = (Vec::new(), Vec::new());
    for (i, p) in m.pieces.iter().enumerate() {
        let shape = &m.shapes[p.shape as usize];
        let mesh = &shape.lods[level.min(shape.lods.len() - 1)].mesh;
        let place = |v: u32| {
            let q = mesh.vertices[v as usize].pos;
            Vec3::from_array(p.m.map(|r| (0..3).map(|k| r[k] * q[k] as f32).sum::<f32>() + r[3]))
        };
        for t in mesh.indices.chunks_exact(3) {
            let t = [place(t[0]), place(t[1]), place(t[2])];
            if (t[1] - t[0]).cross(t[2] - t[0]).length() > 2.0 * least {
                corners.extend(t.map(|q| (q, mark(i, shape.stuff))));
            }
        }
    }
    let low = corners.iter().fold(Vec3::MAX, |a, c| a.min(c.0));
    let size = corners.iter().fold(Vec3::MIN, |a, c| a.max(c.0)) - low;
    let mut known: HashMap<[u16; 4], u32> = HashMap::new();
    let indices: Vec<u32> = corners
        .iter()
        .map(|(q, mark)| {
            let k = ((*q - low) / size * 65535.0).round();
            let v = [k.x as u16, k.y as u16, k.z as u16, *mark];
            *known.entry(v).or_insert_with(|| {
                all.push(v);
                all.len() as u32 - 1
            })
        })
        .collect();
    let before = file.len();
    file.extend((all.len() as u32).to_le_bytes());
    file.extend((indices.len() as u32).to_le_bytes());
    file.extend(
        low.to_array()
            .iter()
            .chain(&size.to_array())
            .flat_map(|f| f.to_le_bytes()),
    );
    file.extend(all.iter().flatten().flat_map(|v| v.to_le_bytes()));
    file.extend(indices.iter().flat_map(|i| i.to_le_bytes()));
    println!(
        "{} vertices, {} triangles, {} bytes, from {low} over {size}",
        all.len(),
        indices.len() / 3,
        file.len() - before
    );
}

fn main() {
    let out = std::env::args().nth(1).expect("OUT.bin");
    let mut file = Vec::new();
    bake(
        &eiffel_tower(&EiffelSpec::default()).expect("the tower as it stands"),
        1,
        5e-7,
        |i, _| i as u16,
        &mut file,
    );
    let kind = |stuff| match stuff {
        Stuff::Zinc | Stuff::Slate | Stuff::Lead => 1,
        Stuff::Glass | Stuff::Dark => 2,
        Stuff::WroughtIron | Stuff::CastIron | Stuff::Steel | Stuff::PaintedSteel => 3,
        Stuff::PaintedWood | Stuff::Timber => 4,
        _ => 0,
    };
    // seen from a hundred metres and more: bevels, bars and brackets are thinner than a pixel
    let least = std::env::args()
        .nth(2)
        .map_or(0.1, |a| a.parse().expect("m²"));
    bake(
        &haussmann_row(&RowSpec::default()).expect("a row of houses"),
        2,
        least,
        |i, stuff| (i % 8192) as u16 * 8 + kind(stuff),
        &mut file,
    );
    std::fs::write(out, file).expect("OUT.bin");
}
