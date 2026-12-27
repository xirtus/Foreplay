// SPDX-License-Identifier: MPL-2.0
//! Traced pictures of the snowcat: `duffel_stills OUT.png EYE AT FOV WIDTHxHEIGHT SAMPLES [LIFT]`,
//! places as `x,y,z`.

// the program's own files; it uses more of them
#[allow(dead_code)]
#[path = "../src/bin/crumple/desk.rs"]
mod desk;
#[allow(dead_code)]
#[path = "../src/bin/crumple/paint.rs"]
mod paint;

use bevy_math::Vec3;
use foreplay_crumple::duffel::{Duffel, Group, Pose, stand};
use foreplay_crumple::kit::{Finish, Trim};
use foreplay_crumple::trace::{Camera, Look, Scene, Sky};
use std::error::Error;
use std::f32::consts::{PI, TAU};

fn main() -> Result<(), Box<dyn Error>> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let [out, eye, at, fov, size, samples, lift @ ..] = &a[..] else { return Err("say OUT.png EYE AT FOV WxH SAMPLES [LIFT]".into()) };
    let place = |t: &str| -> Result<Vec3, Box<dyn Error>> {
        let v: Vec<f32> = t.split(',').map(str::parse).collect::<Result<_, _>>()?;
        Ok(Vec3::new(v[0], v[1], v[2]))
    };
    let (w, h) = size.split_once('x').ok_or("size is WxH")?;
    let lift: f32 = lift.first().map_or(Ok(0.0), |t| t.parse())?;
    // a clear winter sky with a low sun
    let (sw, sh) = (512, 256);
    let sun = Vec3::new(0.55, 0.50, 0.67).normalize();
    let px = (0..sw * sh).map(|i| {
        let (u, v) = (((i % sw) as f32 + 0.5) / sw as f32 * TAU, ((i / sw) as f32 + 0.5) / sh as f32 * PI);
        let d = Vec3::new(u.cos() * v.sin(), v.cos(), u.sin() * v.sin());
        let up = d.y.max(0.0);
        Vec3::new(0.62, 0.74, 0.90).lerp(Vec3::new(0.16, 0.32, 0.72), up.sqrt()) + Vec3::new(1.0, 0.92, 0.80) * if d.dot(sun) > 0.9992 { 900.0 } else { 0.0 }
    }).collect();
    let sky = Sky::new(sw, sh, px, 0.0, 1.0);
    let trim = Trim { paint: [0.62, 0.025, 0.018], second: [0.86, 0.87, 0.86], metal: 0.0, seats: [0.02, 0.16, 0.20], carpet: [0.05, 0.052, 0.056] };
    // the blade's colour, which cars use for their carpet and trim
    let blade = Trim { carpet: [0.88, 0.42, 0.02], ..trim };
    let cat = Duffel::new();
    let mut scene = Scene::default();
    let all = stand(&Pose { blade: 0.02 + 0.5 * lift, travel: [0.03, 0.03], ..Pose::default() });
    for g in Group::ALL {
        for p in cat.group(g) {
            for (_, to) in all.iter().filter(|(k, _)| *k == g) {
                let points: Vec<Vec3> = p.mesh.points.iter().map(|q| to.transform_point3(*q)).collect();
                paint::part(&mut scene, &p.name, &points, &p.mesh.points, &p.mesh.tris, &[], p.finish, if p.finish == Finish::Third { &blade } else { &trim });
            }
        }
    }
    eprintln!("{} triangles", scene.tris.len());
    let cam = Camera { eye: place(eye)?, look_at: place(at)?, fov: fov.parse()?, lens: 0.0 };
    let snow = Look { base: Vec3::splat(0.82), rough: 0.9, ..Look::default() };
    desk::picture_on(&scene, Some(snow), &sky, &cam, (w.parse()?, h.parse()?), samples.parse()?, out.as_ref())
}
