// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! First step of cooking the real hands and feet of `foreplay-people`: grows
//! our own left hand and foot anatomy on the mean body and writes the skins.
//! `scripts/people/cook_hands_feet.py` softens, decimates and binds them.
//!
//! `scripts/persona/fetch_mhr.sh lod0`, then `cargo run --release -p foreplay-persona
//!  --example cook_hands_feet -- mhr_lod0_body20.pssp mhr_lod0.psrig OUT_DIR [VOXEL_M]`

use bevy_math::Vec3;
use foreplay_people::basis::Basis;
use foreplay_persona::PersonaShapeSpace;
use foreplay_persona::anatomy::{
    ExtremitySkin, FootAnatomy, HandAnatomy, PersonaRig, Side, TissueParams,
};
use std::path::Path;

/// `u32` vertex count, positions, per-vertex value, then triangle indices.
fn dump(path: &Path, pos: &[Vec3], value: &[f32], tris: &[u32]) {
    let mut b = (pos.len() as u32).to_le_bytes().to_vec();
    b.extend(
        pos.iter()
            .flat_map(|p| p.to_array())
            .flat_map(f32::to_le_bytes),
    );
    b.extend(value.iter().flat_map(|v| v.to_le_bytes()));
    b.extend(tris.iter().flat_map(|t| t.to_le_bytes()));
    std::fs::write(path, b).expect("write");
    println!("wrote {} ({} vertices)", path.display(), pos.len());
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let space =
        PersonaShapeSpace::from_bytes(&std::fs::read(&a[1]).expect("pssp")).expect("valid pssp");
    let mut rig =
        PersonaRig::from_bytes(&std::fs::read(&a[2]).expect("psrig")).expect("valid psrig");
    let out = Path::new(&a[3]);
    std::fs::create_dir_all(out).expect("out dir");
    let voxel: f32 = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(0.0005);
    let params = TissueParams {
        body_fat: 0.26,
        muscle: 1.0,
    };
    let body = &space.mean;
    let mut joints = rig.fit_joints(body, body);
    let write = |name: &str, s: &ExtremitySkin| {
        dump(&out.join(name), &s.positions, &s.nail, &s.indices);
    };

    let hand = HandAnatomy::new(&rig, body, &space.faces, &joints, Side::Left, params);
    write(
        "hand.bin",
        &hand.build_skin(&rig, &joints, body, &space.faces, voxel),
    );
    let foot = FootAnatomy::new(
        &mut rig,
        body,
        &space.faces,
        &mut joints,
        Side::Left,
        params,
    );
    write(
        "foot.bin",
        &foot.build_skin(&rig, &joints, body, &space.faces, voxel),
    );

    let zeros = vec![0.0; body.len()];
    let faces: Vec<u32> = space.faces.iter().flatten().copied().collect();
    dump(&out.join("lod0.bin"), body, &zeros, &faces);
    let b = Basis::builtin();
    let base: Vec<Vec3> = b.base.iter().map(|p| Vec3::from(*p)).collect();
    let faces: Vec<u32> = b.triangles.iter().flatten().copied().collect();
    dump(&out.join("lod1.bin"), &base, &vec![0.0; base.len()], &faces);
    let f = &hand.frame;
    let row = |v: Vec3| format!("[{}, {}, {}]", v.x, v.y, v.z);
    std::fs::write(
        out.join("frames.json"),
        format!(
            "{{\"wrist\": {}, \"along\": {}, \"dorsal\": {}, \"radial\": {}, \"hand_length\": {}, \"hand_cut\": {}, \"foot_cut\": {}}}",
            row(f.wrist), row(f.along), row(f.dorsal), row(f.radial), f.length, hand.cut, foot.cut
        ),
    )
    .expect("write");
}
