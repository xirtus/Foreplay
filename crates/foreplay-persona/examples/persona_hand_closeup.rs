// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Close-up renders of Persona's hand anatomy: the learned body's hand as it
//! was (a smooth glove), the skin grown over knuckles, tendons, veins, pads
//! and nails, an x-ray of the tissue, and posed hands (fist, fingers
//! stretched back) meshed from the posed tissue.
//!
//! `cargo run --release -p foreplay-persona --example persona_hand_closeup -- \
//!     BODY.pssp BODY.psrig OUT_DIR [PRESET 0..5] [BODY_FAT] [VOXEL] [TAG]`
//!
//! Make the data files with `scripts/persona/fetch_mhr.sh lod0`. Writes PPM
//! images; convert with any image tool.

#[path = "common/closeup_raster.rs"]
mod raster;

use bevy_math::{Quat, Vec3};
use foreplay_persona::anatomy::{HandAnatomy, PersonaRig, Side, TissueKind, TissueParams};
use foreplay_persona::{PersonaBodyPreset, PersonaShapeSpace};
use raster::{write_ppm, Camera, Frame, Look, Mesh};

const W: usize = 1200;
const H: usize = 1000;

fn tissue_colour(k: TissueKind) -> Vec3 {
    match k {
        TissueKind::Bone => Vec3::new(0.86, 0.80, 0.66),
        TissueKind::Muscle => Vec3::new(0.62, 0.16, 0.14),
        TissueKind::Tendon => Vec3::new(0.92, 0.90, 0.84),
        TissueKind::Fat => Vec3::new(0.95, 0.78, 0.35),
        TissueKind::Nail => Vec3::new(0.95, 0.85, 0.80),
        TissueKind::Vein => Vec3::new(0.25, 0.32, 0.70),
    }
}

fn tissue_mesh(t: &foreplay_persona::anatomy::PosedTissue, voxel: f32) -> (Vec<Vec3>, Vec<u32>) {
    use foreplay_persona::anatomy::{surface_nets, Grid};
    let c = t.bound_center;
    let r = t.bound_radius + 0.002;
    let mut g = Grid::new(c, bevy_math::Mat3::IDENTITY, Vec3::splat(-r), Vec3::splat(r), voxel, 0.0);
    g.fill_with(&|p| t.sdf(p));
    surface_nets(&g)
}

struct Shot {
    eye: Vec3,
    target: Vec3,
    fov: f32,
}

fn render(path: &str, shot: &Shot, meshes: &[(&[Vec3], &[u32], Look<'_>)], xray: bool) {
    let mut fr = Frame::new(W, H, Camera::look(shot.eye, shot.target, shot.fov), shot.target, 0.2);
    fr.xray = xray;
    for (p, i, l) in meshes {
        fr.add(&Mesh { pos: p, idx: i, look: *l });
    }
    write_ppm(path, W, H, &fr.resolve());
    println!("wrote {path}");
}

#[allow(clippy::too_many_lines)]
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let space = PersonaShapeSpace::from_bytes(&std::fs::read(&a[1]).expect("pssp")).expect("valid pssp");
    let rig = PersonaRig::from_bytes(&std::fs::read(&a[2]).expect("psrig")).expect("valid psrig");
    let out = std::path::Path::new(&a[3]);
    std::fs::create_dir_all(out).expect("out dir");
    let preset = PersonaBodyPreset::ALL[a.get(4).and_then(|s| s.parse().ok()).unwrap_or(1)];
    let fat: f32 = a.get(5).and_then(|s| s.parse().ok()).unwrap_or(0.20);
    let voxel: f32 = a.get(6).and_then(|s| s.parse().ok()).unwrap_or(0.0006);
    let tag = a.get(7).cloned().unwrap_or_default();
    let o = |n: &str| out.join(format!("{tag}{n}.ppm")).to_string_lossy().into_owned();

    let body = space.preset_body(preset);
    let faces = &space.faces;
    let joints = rig.fit_joints(&space.mean, &body);
    let params = TissueParams { body_fat: fat, muscle: 1.0 };
    let t0 = std::time::Instant::now();
    let hand = HandAnatomy::new(&rig, &body, faces, &joints, Side::Left, params);
    let skin = hand.build_skin(&rig, &joints, &body, faces, voxel);
    println!(
        "hand: length {:.1} cm, {} tissues, skin {} verts / {} tris in {:.1} s",
        hand.frame.length * 100.0,
        hand.tissues.len(),
        skin.positions.len(),
        skin.indices.len() / 3,
        t0.elapsed().as_secs_f32()
    );
    let f = &hand.frame;
    let near = |p: Vec3| (p - f.wrist).length() < 0.36;
    let before_idx: Vec<u32> = faces.iter().filter(|t| t.iter().all(|&i| near(body[i as usize]))).flatten().copied().collect();
    let kept_idx: Vec<u32> = faces
        .iter()
        .filter(|t| t.iter().all(|&i| near(body[i as usize])) && hand.keep_body_face(&body, **t))
        .flatten()
        .copied()
        .collect();
    let (al, n, r) = (f.along, f.dorsal, f.radial);
    let c = f.wrist + al * (0.075 * f.scale());
    let shots = [
        ("back", Shot { eye: c + n * 0.30 + al * 0.02 + r * 0.06, target: c, fov: 34.0 }),
        ("palm", Shot { eye: c - n * 0.30 + al * 0.02 + r * 0.04, target: c, fov: 34.0 }),
        ("thumb", Shot { eye: c + r * 0.26 + n * 0.16 + al * 0.05, target: c, fov: 34.0 }),
        ("knuckles", Shot { eye: c + al * 0.10 + n * 0.12 + r * 0.03, target: c + al * 0.005, fov: 36.0 }),
    ];
    for (name, shot) in &shots {
        render(&o(&format!("hand_{name}_before")), shot, &[(&body, &before_idx, Look::Skin)], false);
        render(&o(&format!("hand_{name}_after")), shot, &[(&body, &kept_idx, Look::Skin), (&skin.positions, &skin.indices, Look::SkinNails(&skin.nail))], false);
    }
    if std::env::var_os("SKIN_ONLY").is_some() {
        return;
    }
    let world = rig.world_transforms(&joints, &[]);
    let meshes: Vec<(Vec<Vec3>, Vec<u32>, TissueKind)> = hand
        .tissues
        .iter()
        .map(|t| t.pose(&world, None))
        .filter(|t| t.kind != TissueKind::Nail)
        .map(|t| {
            let (p, i) = tissue_mesh(&t, 0.0005);
            (p, i, t.kind)
        })
        .collect();
    let mut list: Vec<(&[Vec3], &[u32], Look<'_>)> = meshes.iter().map(|(p, i, k)| (p.as_slice(), i.as_slice(), Look::Tissue(tissue_colour(*k)))).collect();
    list.push((&skin.positions, &skin.indices, Look::Skin));
    list.push((&body, &kept_idx, Look::Skin));
    render(&o("hand_back_xray"), &shots[0].1, &list, true);
    render(&o("hand_palm_xray"), &shots[1].1, &list, true);

    // Poses. Each joint turns about its own flexion axis in the rest pose
    // (positive curls toward the palm).
    let hj = &hand.joints;
    let pose = |mcp: f32, pip: f32, dip: f32, thumb: [f32; 3]| {
        let mut local = vec![Quat::IDENTITY; rig.names.len()];
        for (i, fj) in hj.fingers.iter().enumerate() {
            let angles = if i == 0 { thumb } else { [mcp, pip, dip] };
            for s in 0..3 {
                let seg = (joints[fj[s + 1]] - joints[fj[s]]).normalize();
                let up = if i == 0 { (n * 0.55 + r * 0.45).normalize() } else { n };
                let axis = up.cross(seg).normalize();
                local[fj[s]] = Quat::from_axis_angle(axis, angles[s].to_radians());
            }
        }
        local
    };
    let poses = [("fist", pose(85.0, 100.0, 55.0, [25.0, 40.0, 35.0])), ("stretch", pose(-22.0, -4.0, -4.0, [-10.0, -15.0, -20.0]))];
    for (name, local) in &poses {
        let world = rig.world_transforms(&joints, local);
        let posed_body = rig.skin(&body, &world);
        let (pm, pi, pn) = hand.posed_mesh(&world, &posed_body, faces, voxel);
        for (sname, shot) in shots.iter().filter(|s| s.0 != "palm") {
            render(&o(&format!("hand_{name}_{sname}_skinning_only")), shot, &[(&posed_body, &before_idx, Look::Skin)], false);
            render(&o(&format!("hand_{name}_{sname}_anatomy")), shot, &[(&posed_body, &kept_idx, Look::Skin), (&pm, &pi, Look::SkinNails(&pn))], false);
        }
    }
}
