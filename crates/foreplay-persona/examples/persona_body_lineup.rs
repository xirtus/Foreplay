// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Headless CPU lineup of all six Persona body presets on Foreplay's own
//! base bodies. Needs no GPU and no outside assets, so it runs anywhere
//! (CI, cloud, SexOS) and shows body-shape changes before and after.
//!
//! `cargo run --release -p foreplay-persona --example persona_body_lineup -- OUT.ppm [legacy]`
//!
//! With `legacy` it uses the old per-segment radial scaling, for before/after.

use std::io::Write as _;

use bevy_math::{Mat3, Vec3};
use foreplay_persona::{
    BaseBodyOptions, BaseBodySex, BodyMeasurements, PersonaBaseBody, PersonaBodyPreset,
    anatomy_phenotype::SoftTissueModel,
};

struct Image {
    w: usize,
    h: usize,
    rgb: Vec<Vec3>,
    depth: Vec<f32>,
}

struct Camera {
    eye: Vec3,
    basis: Mat3, // columns: right, up, back
    focal: f32,
}

impl Camera {
    fn look(eye: Vec3, target: Vec3, focal: f32) -> Self {
        let back = (eye - target).normalize();
        let right = Vec3::Y.cross(back).normalize();
        let up = back.cross(right);
        Self {
            eye,
            basis: Mat3::from_cols(right, up, back),
            focal,
        }
    }
    fn project(&self, p: Vec3, w: usize, h: usize) -> Option<(f32, f32, f32)> {
        let v = self.basis.transpose() * (p - self.eye);
        let z = -v.z;
        if z < 0.05 {
            return None;
        }
        let s = self.focal * h as f32;
        Some((w as f32 * 0.5 + v.x / z * s, h as f32 * 0.5 - v.y / z * s, z))
    }
}

fn shade(n: Vec3, p: Vec3, cam: &Camera) -> Vec3 {
    let albedo = Vec3::new(0.78, 0.55, 0.45);
    let key = Vec3::new(-0.45, 0.65, 0.62).normalize();
    let fill = Vec3::new(0.7, 0.25, 0.55).normalize();
    let rim = Vec3::new(0.3, 0.4, -0.85).normalize();
    let v = (cam.eye - p).normalize();
    // Wrapped diffuse with a warm subsurface tint where light wraps past the terminator.
    let nk = n.dot(key);
    let wrap = ((nk + 0.35) / 1.35).max(0.0);
    let sss = (wrap - nk.max(0.0)).max(0.0) * Vec3::new(0.55, 0.18, 0.10);
    let diffuse = albedo * wrap * 1.15 + sss;
    let fl = albedo * ((n.dot(fill) + 0.2) / 1.2).max(0.0) * 0.35;
    let sky = albedo * (0.5 + 0.5 * n.y) * Vec3::new(0.22, 0.24, 0.28);
    let r = (n.dot(rim)).max(0.0) * (1.0 - n.dot(v).max(0.0)).powi(2) * 0.9;
    let h = (key + v).normalize();
    let spec = n.dot(h).max(0.0).powf(40.0) * 0.12;
    diffuse + fl + sky + Vec3::splat(r * 0.55 + spec)
}

fn render(img: &mut Image, cam: &Camera, pos: &[Vec3], nrm: &[Vec3], idx: &[u32]) {
    let proj: Vec<Option<(f32, f32, f32)>> =
        pos.iter().map(|&p| cam.project(p, img.w, img.h)).collect();
    for t in idx.chunks_exact(3) {
        let (a, b, c) = (t[0] as usize, t[1] as usize, t[2] as usize);
        let (Some(pa), Some(pb), Some(pc)) = (proj[a], proj[b], proj[c]) else {
            continue;
        };
        let area = (pb.0 - pa.0) * (pc.1 - pa.1) - (pb.1 - pa.1) * (pc.0 - pa.0);
        if area.abs() < 1e-9 {
            continue;
        }
        let minx = pa.0.min(pb.0).min(pc.0).floor().max(0.0) as usize;
        let maxx = (pa.0.max(pb.0).max(pc.0).ceil() as usize).min(img.w - 1);
        let miny = pa.1.min(pb.1).min(pc.1).floor().max(0.0) as usize;
        let maxy = (pa.1.max(pb.1).max(pc.1).ceil() as usize).min(img.h - 1);
        for y in miny..=maxy {
            for x in minx..=maxx {
                let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                let w0 = ((pb.0 - px) * (pc.1 - py) - (pb.1 - py) * (pc.0 - px)) / area;
                let w1 = ((pc.0 - px) * (pa.1 - py) - (pc.1 - py) * (pa.0 - px)) / area;
                let w2 = 1.0 - w0 - w1;
                if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                    continue;
                }
                let z = w0 * pa.2 + w1 * pb.2 + w2 * pc.2;
                let i = y * img.w + x;
                if z >= img.depth[i] {
                    continue;
                }
                img.depth[i] = z;
                let mut n = (nrm[a] * w0 + nrm[b] * w1 + nrm[c] * w2).normalize_or(Vec3::Y);
                let p = pos[a] * w0 + pos[b] * w1 + pos[c] * w2;
                if n.dot(cam.eye - p) < 0.0 {
                    n = -n;
                }
                img.rgb[i] = shade(n, p, cam);
            }
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let out = args.get(1).cloned().unwrap_or_else(|| "persona_lineup.ppm".into());
    let legacy = args.iter().any(|a| a == "legacy");
    let model = if legacy {
        SoftTissueModel::LegacyRadialScale
    } else {
        SoftTissueModel::SurfaceLayer
    };

    let female = PersonaBaseBody::generate(&BaseBodyOptions {
        sex: BaseBodySex::Female,
        voxel_m: 0.006,
        arm_drop_deg: 35.0,
    });
    let male = PersonaBaseBody::generate(&BaseBodyOptions {
        sex: BaseBodySex::Male,
        voxel_m: 0.006,
        arm_drop_deg: 35.0,
    });

    let (w, h) = (2400usize, 1500usize);
    let ss = 2usize;
    let mut img = Image {
        w: w * ss,
        h: h * ss,
        rgb: vec![Vec3::ZERO; w * h * ss * ss],
        depth: vec![f32::INFINITY; w * h * ss * ss],
    };
    // Background: soft studio gradient.
    for y in 0..img.h {
        let t = y as f32 / img.h as f32;
        let c = Vec3::new(0.20, 0.21, 0.24) * (1.0 - t) + Vec3::new(0.09, 0.09, 0.11) * t;
        for x in 0..img.w {
            img.rgb[y * img.w + x] = c;
        }
    }

    let heavy = args.iter().any(|a| a == "heavy");
    let presets: Vec<PersonaBodyPreset> = if heavy {
        vec![
            PersonaBodyPreset::FemaleCurvyHeavy,
            PersonaBodyPreset::FemaleCurvyHeavy,
            PersonaBodyPreset::MaleBroadHeavy,
            PersonaBodyPreset::MaleBroadHeavy,
        ]
    } else {
        PersonaBodyPreset::ALL.to_vec()
    };
    let spacing = if heavy { 1.45_f32 } else { 1.12 };
    let focal = if heavy { 3.0 } else { 4.0 };
    let x0 = -spacing * (presets.len() as f32 - 1.0) * 0.5;
    for (row, row_yaw) in [(0usize, 0.0_f32), (1, 40.0)] {
        // Two rows rendered as two separate half-height viewports.
        let mut sub = Image {
            w: img.w,
            h: img.h / 2,
            rgb: vec![Vec3::ZERO; img.w * img.h / 2],
            depth: vec![f32::INFINITY; img.w * img.h / 2],
        };
        let cam = Camera::look(Vec3::new(0.0, 1.0, 9.0), Vec3::new(0.0, 0.95, 0.0), focal);
        for (i, preset) in presets.iter().enumerate() {
            let base = if preset.phenotype().sex_spectrum >= 0.5 {
                &male
            } else {
                &female
            };
            let deformer = base.matching_deformer();
            let meas: BodyMeasurements = preset.measurements();
            let (p, n) = deformer.deform_indexed_mesh_with_model(
                &base.positions,
                &base.indices,
                &preset.phenotype(),
                &meas,
                model,
            );
            // In the heavy close-up, odd columns show the side (90 deg) view.
            let yaw_deg = if heavy { if i % 2 == 1 { 90.0 } else { row_yaw } } else { row_yaw };
            let rot = Mat3::from_rotation_y(yaw_deg.to_radians());
            let off = Vec3::new(x0 + spacing * i as f32, 0.0, 0.0);
            let p: Vec<Vec3> = p.iter().map(|&v| rot * v + off).collect();
            let n: Vec<Vec3> = n.iter().map(|&v| rot * v).collect();
            render(&mut sub, &cam, &p, &n, &base.indices);
        }
        for y in 0..sub.h {
            for x in 0..sub.w {
                let i = y * sub.w + x;
                if sub.depth[i].is_finite() {
                    img.rgb[(y + row * sub.h) * img.w + x] = sub.rgb[i];
                }
            }
        }
    }

    // Downsample, tone map, write PPM.
    let mut f = std::io::BufWriter::new(std::fs::File::create(&out).expect("create output"));
    write!(f, "P6\n{w} {h}\n255\n").expect("write");
    let mut bytes = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            let mut acc = Vec3::ZERO;
            for sy in 0..ss {
                for sx in 0..ss {
                    acc += img.rgb[(y * ss + sy) * img.w + x * ss + sx];
                }
            }
            let c = acc / (ss * ss) as f32;
            let c = c / (c + Vec3::splat(0.85)) * 1.55;
            for ch in [c.x, c.y, c.z] {
                bytes.push((ch.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0 + 0.5) as u8);
            }
        }
    }
    f.write_all(&bytes).expect("write");
    println!(
        "wrote {out} ({} model; female base {} verts, male base {} verts)",
        if legacy { "legacy" } else { "surface-layer" },
        female.positions.len(),
        male.positions.len()
    );
}
