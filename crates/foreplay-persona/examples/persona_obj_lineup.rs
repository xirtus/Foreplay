// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Headless CPU lineup of body meshes (Y-up), for comparing body shapes side by
//! side. Needs no GPU, so it runs anywhere (CI, cloud, SexOS).
//!
//! `cargo run --release -p foreplay-persona --example persona_obj_lineup -- \
//!     OUT.ppm [--views 0,90] [--spacing M] [--pssp FILE] ITEM...`
//!
//! An ITEM is an OBJ path (metres or centimetres), or with `--pssp` a learned
//! shape-space body: `presets` (all six builds) or `preset:N` (index 0..5).

use std::io::Write as _;

use bevy_math::{Mat3, Vec3};
use foreplay_persona::{PersonaBodyPreset, PersonaShapeSpace};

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

fn load_obj(path: &str) -> (Vec<Vec3>, Vec<u32>) {
    let text = std::fs::read_to_string(path).expect("read obj");
    let mut v = Vec::new();
    let mut f = Vec::new();
    for line in text.lines() {
        let mut it = line.split_whitespace();
        match it.next() {
            Some("v") => {
                let c: Vec<f32> = it.take(3).map(|x| x.parse().unwrap_or(0.0)).collect();
                v.push(Vec3::new(c[0], c[1], c[2]));
            }
            Some("f") => {
                let idx: Vec<u32> = it
                    .map(|t| t.split('/').next().unwrap_or("1").parse::<u32>().unwrap_or(1) - 1)
                    .collect();
                for k in 1..idx.len().saturating_sub(1) {
                    f.extend_from_slice(&[idx[0], idx[k], idx[k + 1]]);
                }
            }
            _ => {}
        }
    }
    let max_y = v.iter().map(|p| p.y).fold(0.0_f32, f32::max);
    if max_y > 10.0 {
        for p in &mut v {
            *p *= 0.01;
        }
    }
    (v, f)
}

fn normals(p: &[Vec3], f: &[u32]) -> Vec<Vec3> {
    let mut n = vec![Vec3::ZERO; p.len()];
    for t in f.chunks_exact(3) {
        let (a, b, c) = (t[0] as usize, t[1] as usize, t[2] as usize);
        let fnrm = (p[b] - p[a]).cross(p[c] - p[a]);
        n[a] += fnrm;
        n[b] += fnrm;
        n[c] += fnrm;
    }
    n.into_iter().map(|x| x.normalize_or(Vec3::Y)).collect()
}

fn main() {
    // usage: OUT.ppm [--views front,side,34] [--spacing M] a.obj b.obj ...
    let args: Vec<String> = std::env::args().collect();
    let out = args[1].clone();
    let mut objs = Vec::new();
    let mut spacing = 0.9_f32;
    let mut views = vec![0.0_f32, 90.0];
    let mut space: Option<PersonaShapeSpace> = None;
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--spacing" => {
                spacing = args[i + 1].parse().unwrap_or(0.9);
                i += 2;
            }
            "--views" => {
                views = args[i + 1].split(',').map(|x| x.parse().unwrap_or(0.0)).collect();
                i += 2;
            }
            "--pssp" => {
                let bytes = std::fs::read(&args[i + 1]).expect("read shape space");
                space = Some(PersonaShapeSpace::from_bytes(&bytes).expect("valid shape space"));
                i += 2;
            }
            "presets" | "preset:0" | "preset:1" | "preset:2" | "preset:3" | "preset:4"
            | "preset:5" => {
                let sp = space.as_ref().expect("--pssp FILE must come before presets");
                let pick: Vec<PersonaBodyPreset> = match args[i].strip_prefix("preset:") {
                    Some(n) => vec![PersonaBodyPreset::ALL[n.parse::<usize>().unwrap_or(0)]],
                    None => PersonaBodyPreset::ALL.to_vec(),
                };
                for p in pick {
                    let v = sp.preset_body(p);
                    objs.push((v, sp.faces.iter().flatten().copied().collect()));
                }
                i += 1;
            }
            p => {
                objs.push(load_obj(p));
                i += 1;
            }
        }
    }
    let rows = views.len();
    let (w, h) = (2400usize, 800 * rows);
    let ss = 2usize;
    let mut img = Image {
        w: w * ss,
        h: h * ss,
        rgb: vec![Vec3::ZERO; w * h * ss * ss],
        depth: vec![f32::INFINITY; w * h * ss * ss],
    };
    for y in 0..img.h {
        let t = (y % (img.h / rows)) as f32 / (img.h / rows) as f32;
        let c = Vec3::new(0.20, 0.21, 0.24) * (1.0 - t) + Vec3::new(0.09, 0.09, 0.11) * t;
        for x in 0..img.w {
            img.rgb[y * img.w + x] = c;
        }
    }
    let n = objs.len().max(1) as f32;
    let x0 = -spacing * (n - 1.0) * 0.5;
    let span = spacing * n + 0.4;
    let focal = (9.0 / span) * (img.w as f32 / (img.h / rows) as f32) / 1.0;
    let focal = focal.min(4.2);
    for (row, yaw) in views.iter().enumerate() {
        let mut sub = Image {
            w: img.w,
            h: img.h / rows,
            rgb: vec![Vec3::ZERO; img.w * img.h / rows],
            depth: vec![f32::INFINITY; img.w * img.h / rows],
        };
        let cam = Camera::look(Vec3::new(0.0, 0.95, 9.0), Vec3::new(0.0, 0.88, 0.0), focal);
        for (k, (p, f)) in objs.iter().enumerate() {
            let rot = Mat3::from_rotation_y(yaw.to_radians());
            let off = Vec3::new(x0 + spacing * k as f32, 0.0, 0.0);
            let min_y = p.iter().map(|v| v.y).fold(f32::INFINITY, f32::min);
            let pp: Vec<Vec3> = p.iter().map(|&v| rot * (v - Vec3::Y * min_y) + off).collect();
            let nn = normals(&pp, f);
            render(&mut sub, &cam, &pp, &nn, f);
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
    let mut fo = std::io::BufWriter::new(std::fs::File::create(&out).expect("create output"));
    write!(fo, "P6\n{w} {h}\n255\n").expect("write");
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
    fo.write_all(&bytes).expect("write");
    println!("wrote {out} ({} meshes)", objs.len());
}
