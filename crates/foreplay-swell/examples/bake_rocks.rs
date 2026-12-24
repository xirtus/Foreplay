// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Breaks the rocks of the bay with RockForge and writes them small:
//! `cargo run --release -p foreplay-swell --example bake_rocks -- crates/foreplay-swell/assets/rocks.swell`
use bevy_math::Vec3;
use foreplay_quarry::{Lithology, StoneSpec, quarry};

fn main() {
    let out = std::env::args().nth(1).expect("where to write");
    // two stacks the sea has cut loose from the headland, three boulders
    let specs = [(Vec3::new(13.0, 30.0, 10.0), 41u64, 0.35), (Vec3::new(19.0, 21.0, 12.0), 57, 0.45), (Vec3::new(7.5, 5.0, 6.0), 5, 0.6), (Vec3::new(5.0, 4.6, 4.4), 23, 0.5), (Vec3::new(9.0, 4.2, 5.4), 90, 0.7)];
    let mut bytes = b"ROCKS01\0".to_vec();
    bytes.extend((specs.len() as u32).to_le_bytes());
    for (size, seed, wear) in specs {
        let mut spec = StoneSpec::new(Lithology::Basalt, size, seed);
        (spec.wear, spec.buried, spec.steps, spec.chips, spec.cells) = (wear, 0.16, 4, 12, 128);
        let rock = quarry(&spec).expect("a rock");
        let lod = rock.lods.iter().find(|l| l.indices.len() / 3 < 9000).expect("a light one");
        println!("{} corners, {} triangles, {:.1} m", lod.vertices.len(), lod.indices.len() / 3, rock.reach);
        assert!(lod.vertices.len() < 65536);
        for v in [lod.vertices.len() as u32, lod.indices.len() as u32] {
            bytes.extend(v.to_le_bytes());
        }
        bytes.extend(rock.reach.to_le_bytes());
        for v in &lod.vertices {
            bytes.extend(v.pos.iter().flat_map(|p| ((p / rock.reach * 32767.0) as i16).to_le_bytes()));
            bytes.extend(v.normal.iter().map(|n| (n * 127.0) as i8 as u8));
            bytes.extend([v.uv[0], v.uv[1], v.aux].map(|s| (s * 255.0) as u8));
        }
        bytes.extend(lod.indices.iter().flat_map(|i| (*i as u16).to_le_bytes()));
    }
    std::fs::write(&out, &bytes).expect("the rocks are written");
    println!("{} bytes", bytes.len());
}
