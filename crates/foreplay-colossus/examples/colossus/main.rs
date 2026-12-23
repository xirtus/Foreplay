// SPDX-License-Identifier: MPL-2.0
//! Draws a giant on bare ground, for judging its shape and hide.
//!
//! `cargo run --release -p foreplay-colossus --example colossus -- [--view undertow|undertow_head|undertow_side|undertow_front] [--size WxH] [--samples S] [--out DIR]`

#[allow(dead_code)]
#[path = "../../../foreplay-tessera-scatter/examples/townhouse/house.rs"]
mod house;
#[allow(dead_code)]
#[path = "../../../foreplay-tessera-scatter/examples/townhouse/render.rs"]
mod render;

use bevy_math::{DVec3, Quat, Vec3};
use foreplay_colossus::flesh::Hide;
use foreplay_colossus::mesh::Skinned;
use foreplay_colossus::skeleton::Pose;
use foreplay_colossus::undertow::Undertow;
use foreplay_colossus::walk::{Mood, Walk};
use foreplay_tessera_scatter::{ScatterLod, ScatterPrototype, ScatterVertex};
use render::{Options, Quality, Renderer, Res, Sun, View, look};
use std::time::Instant;

/// The rest position goes with every point, so that the hide moves with the body.
fn proto(m: &Skinned, at: &(Vec<Vec3>, Vec<Vec3>)) -> ScatterPrototype {
    let vertices = m.rest.iter().zip(at.0.iter().zip(&at.1)).map(|(r, (p, n))| ScatterVertex { pos: p.to_array(), normal: n.to_array(), uv: [r.x, r.y], aux: r.z }).collect();
    let material = match m.hide {
        Hide::Skin => 0,
        Hide::Horn => 1,
        Hide::Eye => 2,
        Hide::Mouth => 3,
        Hide::Glow => 4,
        Hide::Fin => 5,
    };
    ScatterPrototype { lods: vec![ScatterLod { vertices, indices: m.indices.clone(), min_px: 0.0 }], material, two_sided: false }
}

fn main() -> Res<()> {
    let opt = Options::from_args("colossus")?;
    let fine = std::env::var("CELL").ok().and_then(|c| c.parse().ok()).unwrap_or(0.35);
    let t = Instant::now();
    let u = Undertow::grow(fine);
    let faces: usize = u.parts.iter().map(|p| p.indices.len() / 3).sum();
    println!("undertow: {} joints, {faces} triangles, sculpted in {:.1} s", u.skeleton.joints.len(), t.elapsed().as_secs_f32());
    let mut pose = Pose::rest(&u.skeleton);
    if std::env::var("REST").is_err() {
        // threat: head up, jaw wide
        pose.turn[u.joints.jaw] = Quat::from_rotation_z(-0.42);
        pose.turn[u.joints.head] = Quat::from_rotation_z(0.10);
        pose.turn[u.joints.neck[0]] = Quat::from_rotation_z(0.12);
    }
    if let Some(t) = std::env::var("WALK").ok().and_then(|t| t.parse::<f32>().ok()) {
        pose = Walk::default().pose(&u, t, Mood { roar: 0.1, ..Mood::default() }, |_, _| 0.0);
        pose.at.x -= Walk::default().speed * t;
    }
    let moves = pose.moves(&u.skeleton);
    let t = Instant::now();
    let posed: Vec<_> = u.parts.iter().map(|p| p.posed(&moves)).collect();
    println!("posed in {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
    let mut s = house::Scene::default();
    for (m, at) in u.parts.iter().zip(&posed) {
        s.protos.push(proto(m, at));
        s.put((s.protos.len() - 1) as u32, DVec3::ZERO, 0.0, DVec3::ONE, 0.0);
    }
    s.block(DVec3::new(-900.0, -2.0, -900.0), DVec3::new(900.0, 0.0, 900.0), 0.0, 9, 0.0);
    let views: [(&'static str, [f32; 3], [f32; 3], f32); 5] = [
        ("undertow", [150.0, 22.0, 110.0], [28.0, 28.0, 0.0], 48.0),
        ("undertow_side", [0.0, 34.0, 230.0], [-8.0, 24.0, 0.0], 48.0),
        ("undertow_front", [190.0, 14.0, 24.0], [40.0, 30.0, 0.0], 34.0),
        ("undertow_head", [138.0, 40.0, 44.0], [84.0, 40.0, 0.0], 38.0),
        ("undertow_top", [70.0, 170.0, 120.0], [0.0, 20.0, 0.0], 55.0),
    ];
    let mut r = Renderer::new(&s.protos, &s.instances, &[], include_str!("material.wgsl"), Quality::still(opt.size, opt.samples))?;
    r.distance_haze(0.0005);
    let dir = Vec3::new(0.45, 0.55, 0.62).normalize().to_array();
    std::fs::create_dir_all(&opt.out)?;
    for (name, eye, at, fov) in views {
        if opt.view != "all" && !opt.view.split(',').any(|w| w == name) {
            continue;
        }
        let v = View { name, cam: look(opt.size, eye, at, fov, 0.0, 1.0, 3000.0), sun: ([0.0, 25.0, 0.0], 135.0), reach: 400.0, exposure: 0.50 };
        let (img, ms) = r.frame(&v, &Sun { dir, ..Default::default() }, &[], &s.instances, |_| true)?;
        img.save(opt.out.join(format!("{name}.png")))?;
        println!("{name}: {ms:.0?} ms");
    }
    Ok(())
}
