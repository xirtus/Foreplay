// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Has RockForge grow the rocks of the reef and writes them small:
//! `cargo run --release -p foreplay-swell --example bake_stones -- crates/foreplay-swell/assets/stones.swell`
use bevy_math::Vec3;
use foreplay_reef::{Form, ReefSpec, reef_rock};

fn main() {
    let out = std::env::args().nth(1).expect("where to write");
    // the order is known to `dive/garden.rs`
    let specs = [
        (Form::Block, Vec3::new(3.0, 2.2, 2.6), 7u64),
        (Form::Block, Vec3::new(2.2, 2.6, 2.0), 19),
        (Form::Ledge, Vec3::new(5.0, 3.0, 2.4), 3),
        (Form::Ledge, Vec3::new(4.2, 2.4, 2.2), 28),
        (Form::Arch, Vec3::new(4.4, 3.2, 2.2), 11),
        (Form::Rubble, Vec3::new(2.0, 0.3, 1.7), 5),
        (Form::Rubble, Vec3::new(1.6, 0.3, 1.8), 31),
    ];
    let mut bytes = b"STONES1\0".to_vec();
    let word = |b: &mut Vec<u8>, v: u32| b.extend(v.to_le_bytes());
    word(&mut bytes, specs.len() as u32);
    for (form, size, seed) in specs {
        let mut spec = ReefSpec::new(form, size, seed);
        spec.triangles = if form == Form::Rubble { [12_000, 4_000, 900, 160] } else { [26_000, 7_000, 1_400, 220] };
        let p = reef_rock(&spec).expect("a rock");
        word(&mut bytes, p.kind);
        bytes.extend(p.reach.to_le_bytes());
        word(&mut bytes, p.lods.len() as u32);
        for l in &p.lods {
            assert!(l.vertices.len() < 65536);
            println!("{form:?}: {} corners, {} triangles", l.vertices.len(), l.indices.len() / 3);
            word(&mut bytes, l.vertices.len() as u32);
            word(&mut bytes, l.indices.len() as u32);
            for v in &l.vertices {
                bytes.extend(v.pos.iter().flat_map(|q| ((q / p.reach * 32767.0) as i16).to_le_bytes()));
                bytes.extend(v.normal.iter().map(|n| (n * 127.0) as i8 as u8));
                bytes.extend([v.uv[0], v.uv[1], v.aux].map(|s| (s.clamp(0.0, 1.0) * 255.0) as u8));
            }
            bytes.extend(l.indices.iter().flat_map(|i| (*i as u16).to_le_bytes()));
        }
        // what stops a swimmer: distances on a coarse grid
        let (lo, hi) = p.solid.bounds();
        let h = (hi - lo).max_element() / 23.0;
        let n = ((hi - lo) / h).ceil().as_uvec3() + 1;
        for v in [n.x, n.y, n.z] {
            word(&mut bytes, v);
        }
        for v in [lo.x, lo.y, lo.z, h] {
            bytes.extend(v.to_le_bytes());
        }
        for z in 0..n.z {
            for y in 0..n.y {
                for x in 0..n.x {
                    let d = p.solid.sample((lo + Vec3::new(x as f32, y as f32, z as f32) * h).min(hi));
                    bytes.push((d * 50.0).clamp(-127.0, 127.0) as i8 as u8);
                }
            }
        }
    }
    std::fs::write(&out, &bytes).expect("the rocks are written");
    println!("{} bytes", bytes.len());
}
