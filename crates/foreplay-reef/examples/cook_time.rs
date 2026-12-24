// SPDX-License-Identifier: MPL-2.0
//! How long each piece takes to cook, and its triangles.
use bevy_math::Vec3;
use foreplay_reef::{Form, ReefSpec, reef_rock};

fn main() {
    for (form, size) in [
        (Form::Block, Vec3::new(3.0, 2.2, 2.6)),
        (Form::Ledge, Vec3::new(5.0, 3.0, 2.4)),
        (Form::Arch, Vec3::new(4.0, 3.0, 2.0)),
        (Form::Rubble, Vec3::new(1.6, 0.4, 1.4)),
    ] {
        let t = std::time::Instant::now();
        let p = reef_rock(&ReefSpec::new(form, size, 5)).expect("cook");
        let tris: Vec<_> = p.lods.iter().map(|l| l.indices.len() / 3).collect();
        println!("{form:?} {tris:?} {:.1} s", t.elapsed().as_secs_f32());
    }
}
