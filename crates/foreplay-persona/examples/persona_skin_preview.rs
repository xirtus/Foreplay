// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Studio skin preview of Persona bodies on the CPU (no GPU needed).
//!
//! Shading, all our own: a melanin/hemoglobin skin albedo with regional
//! tints (soles, heels, toe and finger tips, knees, knuckles), per-channel
//! wrapped diffuse so the shadow terminator glows red like light scattered
//! under skin, shadow-mapped softbox key + fill + rim, ambient occlusion
//! from 64 depth maps, thin-part back-light translucency, a two-lobe GGX
//! specular (skin + oil) on a micro-pore normal, ACES tone mapping.
//!
//! `cargo run --release -p foreplay-persona --example persona_skin_preview -- \
//!     FILE.pssp OUT.ppm [full|feet|hands|torso] [preset 0..5] [W H] [DETAIL.psdm]`
//!
//! With a detail mesh the body is carried onto it (real toes and fingers).

use std::io::Write as _;

use bevy_math::{Mat3, Vec3};
use foreplay_persona::{PersonaBodyPreset, PersonaDetailMesh, PersonaShapeSpace};

// ---------- small math ----------

fn hash3(p: [i32; 3]) -> f32 {
    let mut h = (p[0] as u32).wrapping_mul(0x8da6_b343)
        ^ (p[1] as u32).wrapping_mul(0xd816_3841)
        ^ (p[2] as u32).wrapping_mul(0xcb1a_b31f);
    h ^= h >> 13;
    h = h.wrapping_mul(0x5bd1_e995);
    h ^= h >> 15;
    (h & 0xffff) as f32 / 65535.0
}

fn value_noise(p: Vec3) -> f32 {
    let f = p.floor();
    let t = p - f;
    let s = t * t * (Vec3::splat(3.0) - 2.0 * t);
    let i = [f.x as i32, f.y as i32, f.z as i32];
    let mut acc = 0.0;
    for dz in 0..2 {
        for dy in 0..2 {
            for dx in 0..2 {
                let w = (if dx == 1 { s.x } else { 1.0 - s.x })
                    * (if dy == 1 { s.y } else { 1.0 - s.y })
                    * (if dz == 1 { s.z } else { 1.0 - s.z });
                acc += w * hash3([i[0] + dx, i[1] + dy, i[2] + dz]);
            }
        }
    }
    acc
}

fn fbm(p: Vec3, oct: u32) -> f32 {
    let (mut a, mut f, mut sum, mut norm) = (1.0, 1.0, 0.0, 0.0);
    for _ in 0..oct {
        sum += a * value_noise(p * f);
        norm += a;
        a *= 0.5;
        f *= 2.03;
    }
    sum / norm
}

fn smooth01(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

// ---------- depth maps (shadows and AO) ----------

struct DepthMap {
    basis: Mat3, // rows: right, up, forward (toward light)
    min: [f32; 2],
    scale: f32,
    res: usize,
    depth: Vec<f32>, // depth along forward (bigger = nearer the light)
}

impl DepthMap {
    fn build(pos: &[Vec3], tris: &[[u32; 3]], dir: Vec3, res: usize) -> Self {
        let f = dir.normalize();
        let up0 = if f.y.abs() > 0.9 { Vec3::X } else { Vec3::Y };
        let r = up0.cross(f).normalize();
        let u = f.cross(r);
        let basis = Mat3::from_cols(r, u, f).transpose();
        let proj: Vec<Vec3> = pos.iter().map(|p| basis * *p).collect();
        let (mut lo, mut hi) = ([f32::MAX; 2], [f32::MIN; 2]);
        for p in &proj {
            lo = [lo[0].min(p.x), lo[1].min(p.y)];
            hi = [hi[0].max(p.x), hi[1].max(p.y)];
        }
        let ext = (hi[0] - lo[0]).max(hi[1] - lo[1]) * 1.02;
        let min = [lo[0] - ext * 0.01, lo[1] - ext * 0.01];
        let scale = res as f32 / ext;
        let mut depth = vec![f32::MIN; res * res];
        for t in tris {
            let v = [proj[t[0] as usize], proj[t[1] as usize], proj[t[2] as usize]];
            let s: Vec<(f32, f32, f32)> = v
                .iter()
                .map(|p| ((p.x - min[0]) * scale, (p.y - min[1]) * scale, p.z))
                .collect();
            raster(&s, res, res, |x, y, b| {
                let z = b[0] * s[0].2 + b[1] * s[1].2 + b[2] * s[2].2;
                let i = y * res + x;
                if z > depth[i] {
                    depth[i] = z;
                }
            });
        }
        Self { basis, min, scale, res, depth }
    }

    /// 1 = lit, 0 = in shadow; `taps` = PCF kernel half width.
    fn visibility(&self, p: Vec3, bias: f32, taps: i32) -> f32 {
        let q = self.basis * p;
        let fx = (q.x - self.min[0]) * self.scale;
        let fy = (q.y - self.min[1]) * self.scale;
        let (mut lit, mut n) = (0.0, 0.0);
        for dy in -taps..=taps {
            for dx in -taps..=taps {
                let x = (fx as i32 + dx).clamp(0, self.res as i32 - 1) as usize;
                let y = (fy as i32 + dy).clamp(0, self.res as i32 - 1) as usize;
                let d = self.depth[y * self.res + x];
                lit += if q.z + bias >= d { 1.0 } else { 0.0 };
                n += 1.0;
            }
        }
        lit / n
    }
}

fn raster(s: &[(f32, f32, f32)], w: usize, h: usize, mut f: impl FnMut(usize, usize, [f32; 3])) {
    let (a, b, c) = (s[0], s[1], s[2]);
    let area = (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0);
    if area.abs() < 1e-12 {
        return;
    }
    let x0 = a.0.min(b.0).min(c.0).floor().max(0.0) as usize;
    let x1 = (a.0.max(b.0).max(c.0).ceil() as usize).min(w.saturating_sub(1));
    let y0 = a.1.min(b.1).min(c.1).floor().max(0.0) as usize;
    let y1 = (a.1.max(b.1).max(c.1).ceil() as usize).min(h.saturating_sub(1));
    if x0 > x1 || y0 > y1 {
        return;
    }
    for y in y0..=y1 {
        for x in x0..=x1 {
            let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
            let w0 = ((b.0 - px) * (c.1 - py) - (b.1 - py) * (c.0 - px)) / area;
            let w1 = ((c.0 - px) * (a.1 - py) - (c.1 - py) * (a.0 - px)) / area;
            let w2 = 1.0 - w0 - w1;
            if w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0 {
                f(x, y, [w0, w1, w2]);
            }
        }
    }
}

// ---------- skin ----------

/// Linear albedo from melanin (0..1) and blood (0..1): a two-chromophore
/// fit, eumelanin absorbs strongly toward blue, hemoglobin in green.
fn skin_albedo(melanin: f32, blood: f32) -> Vec3 {
    let base = Vec3::new(0.95, 0.75, 0.66);
    let mel = Vec3::new(0.9, 1.4, 2.0) * melanin;
    let hb = Vec3::new(0.02, 0.55, 0.45) * blood;
    Vec3::new(
        base.x * (-(mel.x + hb.x)).exp(),
        base.y * (-(mel.y + hb.y)).exp(),
        base.z * (-(mel.z + hb.z)).exp(),
    )
}

struct Light {
    dir: Vec3, // toward the light
    color: Vec3,
    shadow: Option<DepthMap>,
    soft: i32,
}

fn aces(x: Vec3) -> Vec3 {
    let f = |v: f32| ((v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14)).clamp(0.0, 1.0);
    Vec3::new(f(x.x), f(x.y), f(x.z))
}

fn ggx(n: Vec3, v: Vec3, l: Vec3, rough: f32, f0: f32) -> f32 {
    let h = (v + l).normalize_or(n);
    let nh = n.dot(h).max(0.0);
    let nl = n.dot(l).max(0.0);
    let nv = n.dot(v).max(1e-3);
    let a2 = (rough * rough).powi(2);
    let d = a2 / (std::f32::consts::PI * (nh * nh * (a2 - 1.0) + 1.0).powi(2));
    let k = (rough + 1.0).powi(2) / 8.0;
    let g = (nl / (nl * (1.0 - k) + k)) * (nv / (nv * (1.0 - k) + k));
    let f = f0 + (1.0 - f0) * (1.0 - v.dot(h).max(0.0)).powi(5);
    d * g * f / (4.0 * nv * nl.max(1e-3))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let space = PersonaShapeSpace::from_bytes(&std::fs::read(&args[1]).expect("read pssp")).expect("pssp");
    let out = &args[2];
    let shot = args.get(3).map_or("full", String::as_str);
    let preset = PersonaBodyPreset::ALL[args.get(4).and_then(|s| s.parse().ok()).unwrap_or(1)];
    let w: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(1600);
    let h: usize = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(1200);

    let body = space.preset_body(preset);
    let detail = args
        .get(7)
        .map(|f| PersonaDetailMesh::from_bytes(&std::fs::read(f).expect("read psdm")).expect("psdm"));
    let (pos, tris, regions) = match &detail {
        Some(d) => (d.transfer(&space, &body), &d.faces, &d.regions),
        None => (body, &space.faces, &space.regions),
    };
    let mut nrm = vec![Vec3::ZERO; pos.len()];
    for t in tris {
        let (a, b, c) = (pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]);
        let n = (b - a).cross(c - a);
        for &i in t {
            nrm[i as usize] += n;
        }
    }
    for n in &mut nrm {
        *n = n.normalize_or(Vec3::Y);
    }
    let height = pos.iter().map(|p| p.y).fold(0.0_f32, f32::max);

    // Floor plane geometry (for shadows onto it).
    let floor_y = 0.0;
    let mut all_pos = pos.clone();
    let mut all_tris = tris.clone();
    let fb = all_pos.len() as u32;
    for (x, z) in [(-2.0, -2.0), (2.0, -2.0), (2.0, 2.0), (-2.0, 2.0)] {
        all_pos.push(Vec3::new(x, floor_y - 0.0005, z));
    }
    all_tris.push([fb, fb + 2, fb + 1]);
    all_tris.push([fb, fb + 3, fb + 2]);

    // Studio: large soft key from front-left-above, cool fill, warm rim from behind.
    let mut lights = vec![
        Light { dir: Vec3::new(-0.55, 0.75, 0.62).normalize(), color: Vec3::new(1.0, 0.96, 0.9) * 2.3, shadow: None, soft: 3 },
        Light { dir: Vec3::new(0.8, 0.25, 0.45).normalize(), color: Vec3::new(0.75, 0.82, 1.0) * 0.55, shadow: None, soft: 4 },
        Light { dir: Vec3::new(0.35, 0.55, -0.85).normalize(), color: Vec3::new(1.0, 0.9, 0.8) * 1.4, shadow: None, soft: 2 },
    ];
    for l in &mut lights {
        l.shadow = Some(DepthMap::build(&pos, tris, l.dir, 3072));
    }

    // Ambient occlusion: 64 directions on the sphere, cosine-weighted per vertex.
    let dirs: Vec<Vec3> = (0..64)
        .map(|i| {
            let k = i as f32 + 0.5;
            let y = 1.0 - 2.0 * k / 64.0;
            let r = (1.0 - y * y).sqrt();
            let phi = k * 2.399_963;
            Vec3::new(r * phi.cos(), y, r * phi.sin())
        })
        .collect();
    let mut ao = vec![0.0_f32; pos.len()];
    let mut ao_w = vec![1e-6_f32; pos.len()];
    for d in &dirs {
        // Ground blocks everything below the horizon.
        let map = DepthMap::build(&all_pos, &all_tris, *d, 768);
        for (i, p) in pos.iter().enumerate() {
            let c = nrm[i].dot(*d);
            if c <= 0.0 {
                continue;
            }
            ao[i] += c * map.visibility(*p + nrm[i] * 0.002, 0.004, 0);
            ao_w[i] += c;
        }
    }
    for (a, w) in ao.iter_mut().zip(&ao_w) {
        *a = (*a / *w).clamp(0.0, 1.0);
    }

    // Regional skin tint.
    let albedo: Vec<Vec3> = pos
        .iter()
        .zip(&nrm)
        .zip(regions)
        .map(|((p, n), &reg)| {
            let yt = p.y / height;
            let mut mel = 0.20 + 0.04 * (fbm(*p * 9.0, 3) - 0.5);
            let mut blood = 0.30 + 0.10 * (fbm(*p * 4.0 + Vec3::splat(7.0), 3) - 0.5);
            // Soles and palms: little melanin, more blood.
            let sole = smooth01((-n.y - 0.4) * 3.0) * smooth01((0.03 - p.y) * 60.0);
            mel -= 0.12 * sole;
            blood += 0.22 * sole;
            // Feet and hands run warmer (thin skin over bone and vessels).
            let foot = smooth01((0.09 - yt) * 25.0);
            blood += 0.18 * foot;
            if reg == 3 {
                let hand = smooth01((0.50 - yt) * 12.0);
                blood += 0.16 * hand;
            }
            // Knees, elbows: a little redder and darker.
            let knee = smooth01(1.0 - ((yt - 0.28) / 0.025).abs()) * smooth01(n.z * 2.0);
            blood += 0.10 * knee;
            mel += 0.03 * knee;
            skin_albedo(mel.clamp(0.0, 1.0), blood.clamp(0.0, 1.0))
        })
        .collect();

    // Per-vertex diffuse with per-channel wrap (red scatters furthest).
    let wrap = Vec3::new(0.34, 0.17, 0.11);
    let sky = Vec3::new(0.16, 0.17, 0.2);
    let diffuse: Vec<Vec3> = (0..pos.len())
        .map(|i| {
            let (p, n) = (pos[i], nrm[i]);
            let mut e = Vec3::ZERO;
            for l in &lights {
                let ndl = n.dot(l.dir);
                let vis = l.shadow.as_ref().map_or(1.0, |m| m.visibility(p + n * 0.003, 0.006, l.soft));
                // Shadow edges soften per channel too.
                let vis3 = Vec3::new(vis.powf(0.6), vis.powf(0.9), vis);
                let wr = Vec3::new(
                    ((ndl + wrap.x) / (1.0 + wrap.x)).max(0.0),
                    ((ndl + wrap.y) / (1.0 + wrap.y)).max(0.0),
                    ((ndl + wrap.z) / (1.0 + wrap.z)).max(0.0),
                );
                e += l.color * wr * vis3;
                // Translucency of thin parts lit from behind (toes, fingers, ears).
                let thin = (1.0 - ao[i]).max(0.0) * 0.0 + 0.25;
                let back = (-ndl).max(0.0) * vis * thin;
                e += l.color * Vec3::new(0.30, 0.06, 0.02) * back;
            }
            let a = ao[i];
            e += sky * Vec3::new(a.powf(0.7), a.powf(1.0), a.powf(1.2)) * 2.4;
            albedo[i] * e
        })
        .collect();

    // Camera.
    let feet_c = Vec3::new(0.0, 0.06, 0.05);
    let (eye, target, fov) = match shot {
        "feet" => (feet_c + Vec3::new(0.32, 0.30, 0.62), feet_c + Vec3::new(0.0, 0.0, 0.0), 30.0_f32),
        "hands" => {
            let hand = pos
                .iter()
                .zip(regions)
                .filter(|(p, r)| **r == 3 && p.x > 0.0)
                .map(|(p, _)| *p)
                .fold(Vec3::new(0.0, 0.0, 0.0), |a, p| if p.x > a.x { p } else { a });
            let c = hand - Vec3::new(0.06, 0.0, 0.0);
            (c + Vec3::new(0.15, 0.10, 0.42), c, 30.0)
        }
        "torso" => (Vec3::new(0.55, height * 0.68, 1.55), Vec3::new(0.0, height * 0.62, 0.0), 30.0),
        _ => (Vec3::new(1.2, height * 0.62, 4.3), Vec3::new(0.0, height * 0.5, 0.0), 28.0),
    };
    let fwd = (target - eye).normalize();
    let right = fwd.cross(Vec3::Y).normalize();
    let up = right.cross(fwd);
    let ss = 2usize;
    let (sw, sh) = (w * ss, h * ss);
    let foc = 0.5 * sh as f32 / (fov.to_radians() * 0.5).tan();
    let project = |p: Vec3| {
        let d = p - eye;
        let z = d.dot(fwd);
        (sw as f32 * 0.5 + d.dot(right) / z * foc, sh as f32 * 0.5 - d.dot(up) / z * foc, z)
    };

    // Background + floor.
    let floor_shadow = lights[0].shadow.as_ref().expect("key shadow");
    let mut img = vec![Vec3::ZERO; sw * sh];
    let mut zbuf = vec![f32::INFINITY; sw * sh];
    for y in 0..sh {
        for x in 0..sw {
            let dir = (fwd * foc + right * (x as f32 - sw as f32 * 0.5) - up * (y as f32 - sh as f32 * 0.5)).normalize();
            let c = if dir.y < -1e-4 {
                let t = (floor_y - eye.y) / dir.y;
                let p = eye + dir * t;
                let lit = floor_shadow.visibility(p + Vec3::Y * 0.001, 0.004, 4);
                let falloff = (-(p.x * p.x + (p.z - 0.1) * (p.z - 0.1)) * 0.9).exp();
                let grain = 0.85 + 0.3 * fbm(p * 40.0, 3);
                // Contact darkening from AO toward the body.
                let fade = (-(t - 1.0).max(0.0) * 0.35).exp();
                Vec3::new(0.06, 0.055, 0.05) * grain * (0.35 + 0.65 * lit) * (0.25 + 0.75 * falloff) * fade
                    + Vec3::splat(0.006) * (1.0 - fade)
            } else {
                Vec3::splat(0.006)
            };
            img[y * sw + x] = c;
        }
    }
    let view_tris = tris;
    for t in view_tris {
        let idx = [t[0] as usize, t[1] as usize, t[2] as usize];
        let s: Vec<(f32, f32, f32)> = idx.iter().map(|&i| project(pos[i])).collect();
        if s.iter().any(|v| v.2 <= 0.01) {
            continue;
        }
        // Back-face cull.
        let area = (s[1].0 - s[0].0) * (s[2].1 - s[0].1) - (s[1].1 - s[0].1) * (s[2].0 - s[0].0);
        if area >= 0.0 {
            continue;
        }
        raster(&s, sw, sh, |x, y, b| {
            let z = b[0] * s[0].2 + b[1] * s[1].2 + b[2] * s[2].2;
            let i = y * sw + x;
            if z >= zbuf[i] {
                return;
            }
            zbuf[i] = z;
            let p = pos[idx[0]] * b[0] + pos[idx[1]] * b[1] + pos[idx[2]] * b[2];
            let mut n = (nrm[idx[0]] * b[0] + nrm[idx[1]] * b[1] + nrm[idx[2]] * b[2]).normalize_or(Vec3::Y);
            let dif = diffuse[idx[0]] * b[0] + diffuse[idx[1]] * b[1] + diffuse[idx[2]] * b[2];
            let a = ao[idx[0]] * b[0] + ao[idx[1]] * b[1] + ao[idx[2]] * b[2];
            // Micro-pores and fine wrinkles: a bumped normal from 3D noise (mm scale).
            let e = 0.0004;
            let bump = |q: Vec3| 0.6 * fbm(q * 900.0, 2) + 0.4 * fbm(q * 260.0, 2);
            let g = Vec3::new(
                bump(p + Vec3::X * e) - bump(p - Vec3::X * e),
                bump(p + Vec3::Y * e) - bump(p - Vec3::Y * e),
                bump(p + Vec3::Z * e) - bump(p - Vec3::Z * e),
            ) / (2.0 * e);
            let gt = g - n * g.dot(n);
            n = (n - gt * 0.00035).normalize_or(n);
            let pore = bump(p);
            let v = (eye - p).normalize();
            let mut spec = Vec3::ZERO;
            for l in &lights {
                let vis = l.shadow.as_ref().map_or(1.0, |m| m.visibility(p + n * 0.003, 0.006, 1));
                if n.dot(l.dir) <= 0.0 {
                    continue;
                }
                let lobe = 0.55 * ggx(n, v, l.dir, 0.48, 0.028) + 0.45 * ggx(n, v, l.dir, 0.30, 0.028);
                spec += l.color * lobe * n.dot(l.dir) * vis * (0.65 + 0.7 * pore);
            }
            let cavity = 0.82 + 0.18 * pore;
            img[i] = dif * cavity + spec * a.powf(0.5) * 0.9;
        });
    }

    // Downsample, tone map, write.
    let mut f = std::io::BufWriter::new(std::fs::File::create(out).expect("out"));
    write!(f, "P6\n{w} {h}\n255\n").expect("write");
    let mut bytes = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            let mut acc = Vec3::ZERO;
            for sy in 0..ss {
                for sx in 0..ss {
                    acc += img[(y * ss + sy) * sw + x * ss + sx];
                }
            }
            let c = aces(acc / (ss * ss) as f32 * 1.1);
            for ch in [c.x, c.y, c.z] {
                bytes.push((ch.max(0.0).powf(1.0 / 2.2) * 255.0 + 0.5) as u8);
            }
        }
    }
    f.write_all(&bytes).expect("write");
    println!("wrote {out}: {shot}, {}", preset.display_name());
}
