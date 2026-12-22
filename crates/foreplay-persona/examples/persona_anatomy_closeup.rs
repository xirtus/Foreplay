// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Close-up renders of Persona's anatomy layer: the learned body's foot as it
//! was, the skin grown over bones, muscles, tendons and fat, an x-ray of the
//! tissue, and posed feet (toes raised, toes curled) with the skin settled on
//! the posed tissue.
//!
//! `cargo run --release -p foreplay-persona --example persona_anatomy_closeup -- \
//!     BODY.pssp BODY.psrig OUT_DIR [PRESET 0..5] [BODY_FAT]`
//!
//! Make the data files with `scripts/persona/fetch_mhr.sh` (lod0 for close-ups).
//! Writes PPM images; convert with any image tool.

#[path = "common/closeup_raster.rs"]
mod raster;

use bevy_math::{Quat, Vec3};
use foreplay_persona::anatomy::{FootAnatomy, PersonaRig, Side, TissueKind, TissueParams};
use foreplay_persona::{PersonaBodyPreset, PersonaShapeSpace};
use raster::{write_ppm, Camera, Frame, Look, Mesh};

const W: usize = 1400;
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

/// Meshes one posed tissue alone (for the x-ray view).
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

#[allow(clippy::too_many_arguments)]
fn render(
    path: &str,
    shot: &Shot,
    floor: f32,
    meshes: &[(&[Vec3], &[u32], Look<'_>)],
    xray: bool,
) {
    let mut fr = Frame::new(W, H, Camera::look(shot.eye, shot.target, shot.fov), shot.target, 0.22);
    fr.xray = xray;
    fr.floor(floor, shot.target, 0.7);
    for (p, i, l) in meshes {
        fr.add(&Mesh { pos: p, idx: i, look: *l });
    }
    write_ppm(path, W, H, &fr.resolve());
    println!("wrote {path}");
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let space = PersonaShapeSpace::from_bytes(&std::fs::read(&a[1]).expect("pssp")).expect("valid pssp");
    let mut rig = PersonaRig::from_bytes(&std::fs::read(&a[2]).expect("psrig")).expect("valid psrig");
    let out = std::path::Path::new(&a[3]);
    std::fs::create_dir_all(out).expect("out dir");
    let preset = PersonaBodyPreset::ALL[a.get(4).and_then(|s| s.parse().ok()).unwrap_or(1)];
    let fat: f32 = a.get(5).and_then(|s| s.parse().ok()).unwrap_or(0.20);
    let voxel: f32 = a.get(6).and_then(|s| s.parse().ok()).unwrap_or(0.0008);
    let tag = a.get(7).cloned().unwrap_or_default();
    let o = |n: &str| out.join(format!("{tag}{n}.ppm")).to_string_lossy().into_owned();

    let body = space.preset_body(preset);
    let faces = &space.faces;
    let mut joints = rig.fit_joints(&space.mean, &body);
    let params = TissueParams { body_fat: fat, muscle: 1.0 };
    let t0 = std::time::Instant::now();
    let foot = FootAnatomy::new(&mut rig, &body, faces, &mut joints, Side::Left, params);
    let skin = foot.build_skin(&rig, &joints, &body, faces, voxel);
    println!(
        "foot: length {:.1} cm, width {:.1} cm, {} tissues, skin {} verts / {} tris in {:.1} s",
        foot.frame.length * 100.0,
        foot.frame.width * 100.0,
        foot.tissues.len(),
        skin.positions.len(),
        skin.indices.len() / 3,
        t0.elapsed().as_secs_f32()
    );
    let floor = foot.frame.origin.y;
    let body_idx: Vec<u32> = faces.iter().flatten().copied().collect();
    // Body faces near the foot (both renders), and the ones the new skin keeps.
    let near = |p: Vec3| (p - foot.frame.ankle).length() < 0.42 && p.x * Side::Left.sign() > 0.05;
    let before_idx: Vec<u32> = faces
        .iter()
        .filter(|f| f.iter().all(|&i| near(body[i as usize])))
        .flatten()
        .copied()
        .collect();
    let kept_idx: Vec<u32> = faces
        .iter()
        .filter(|f| f.iter().all(|&i| near(body[i as usize])) && foot.keep_body_face(&body, **f))
        .flatten()
        .copied()
        .collect();
    let _ = body_idx;

    let f = &foot.frame;
    let c = f.origin + f.fwd * (f.length * 0.55) + Vec3::Y * 0.035;
    let shots = [
        ("front34", Shot { eye: c + f.fwd * 0.30 + f.lat * 0.20 + Vec3::Y * 0.17, target: c, fov: 34.0 }),
        ("inner", Shot { eye: c - f.lat * 0.36 + f.fwd * 0.04 + Vec3::Y * 0.07, target: c - f.fwd * 0.02, fov: 36.0 }),
        ("top", Shot { eye: c + f.fwd * 0.20 + Vec3::Y * 0.34 + f.lat * 0.04, target: c + f.fwd * 0.02, fov: 36.0 }),
    ];
    for (name, shot) in &shots {
        render(&o(&format!("foot_{name}_before")), shot, floor, &[(&body, &before_idx, Look::Skin)], false);
        render(
            &o(&format!("foot_{name}_after")),
            shot,
            floor,
            &[(&body, &kept_idx, Look::Skin), (&skin.positions, &skin.indices, Look::SkinNails(&skin.nail))],
            false,
        );
    }
    if std::env::var_os("SKIN_ONLY").is_some() {
        render(&o("foot_inner_skinonly"), &shots[1].1, floor, &[(&skin.positions, &skin.indices, Look::Skin)], false);
        render(&o("foot_inner_keptonly"), &shots[1].1, floor, &[(&body, &kept_idx, Look::Skin)], false);
        return;
    }
    // X-ray: tissue inside a ghosted skin.
    let world = rig.world_transforms(&joints, &[]);
    let posed: Vec<_> = foot.tissues.iter().map(|t| t.pose(&world, None)).collect();
    let meshes: Vec<(Vec<Vec3>, Vec<u32>, TissueKind)> = posed
        .iter()
        .filter(|t| t.kind != TissueKind::Nail)
        .map(|t| {
            let (p, i) = tissue_mesh(t, 0.0007);
            (p, i, t.kind)
        })
        .collect();
    let mut list: Vec<(&[Vec3], &[u32], Look<'_>)> = meshes
        .iter()
        .map(|(p, i, k)| (p.as_slice(), i.as_slice(), Look::Tissue(tissue_colour(*k))))
        .collect();
    list.push((&skin.positions, &skin.indices, Look::Skin));
    list.push((&body, &kept_idx, Look::Skin));
    render(&o("foot_front34_xray"), &shots[0].1, floor, &list, true);
    render(&o("foot_inner_xray"), &shots[1].1, floor, &list, true);

    // Poses: rotations about the foot's lateral axis (toes up = positive).
    let axis = f.lat * Side::Left.sign();
    let pose = |toe_mtp: f32, toe_pip: f32, ankle: f32| {
        let mut local = vec![Quat::IDENTITY; rig.names.len()];
        for t in foot.joints.toes {
            local[t[0]] = Quat::from_axis_angle(axis, -toe_mtp.to_radians());
            local[t[1]] = Quat::from_axis_angle(axis, -toe_pip.to_radians());
            local[t[2]] = Quat::from_axis_angle(axis, -toe_pip.to_radians() * 0.6);
        }
        local[foot.joints.talocrural] = Quat::from_axis_angle(axis, -ankle.to_radians());
        local
    };
    // (name, local rotations, floor drop: a curled foot is lifted off the floor)
    let poses = [("toes_up", pose(35.0, 0.0, 12.0), 0.0), ("toes_curled", pose(-14.0, -45.0, -18.0), 0.045)];
    for (name, local, drop) in &poses {
        let floor = floor - drop;
        let world = rig.world_transforms(&joints, local);
        let posed_body = rig.skin(&body, &world);
        let lbs_only: Vec<Vec3> = skin
            .positions
            .iter()
            .zip(skin.joints.iter().zip(&skin.weights))
            .map(|(p, (js, ws))| (0..4).map(|s| world[js[s] as usize].transform_point3(*p) * ws[s]).sum())
            .collect();
        // Fresh mesh of the posed tissue (the field's own sampling grid is
        // in the rest frame, so it must cover the posed foot).
        let (settled, settled_idx, settled_nail) = foot.posed_mesh(&world, &posed_body, faces, None, voxel);
        let shot = &shots[1].1;
        render(&o(&format!("foot_{name}_skinning_only")), shot, floor, &[(&posed_body, &kept_idx, Look::Skin), (&lbs_only, &skin.indices, Look::SkinNails(&skin.nail))], false);
        render(&o(&format!("foot_{name}_anatomy")), shot, floor, &[(&posed_body, &kept_idx, Look::Skin), (&settled, &settled_idx, Look::SkinNails(&settled_nail))], false);
        render(&o(&format!("foot_{name}_front")), &shots[0].1, floor, &[(&posed_body, &kept_idx, Look::Skin), (&settled, &settled_idx, Look::SkinNails(&settled_nail))], false);
    }
}
