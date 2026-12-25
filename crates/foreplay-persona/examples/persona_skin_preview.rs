// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Studio skin preview of Persona bodies on the CPU (no GPU needed).
//!
//! Shading comes from the shared `skin_shading` module (chromophore albedo,
//! per-channel wrap, shadow maps, AO, two-lobe GGX, ACES). This example adds
//! body framing, regional skin tints (soles, feet, hands, knees), toenails
//! and fingernails, a pore bump and a studio floor.
//!
//! `cargo run --release -p foreplay-persona --example persona_skin_preview -- \
//!     FILE.pssp OUT.ppm [full|feet|hands|torso] [preset 0..5|statue_m|statue_f|statue_a] [W H] [DETAIL.psdm]`
//!
//! With a detail mesh the body is carried onto it (real toes and fingers).

use std::io::Write as _;

use bevy_math::Vec3;
use foreplay_persona::skin_shading::{
    aces, ambient_occlusion, chromophore_albedo, encode_srgb, shade_skin, studio_sky, DepthMap,
    SkinLight, SkinPoint,
};
use foreplay_persona::{BodyRecipe, PersonaBodyPreset, PersonaDetailMesh, PersonaShapeSpace};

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

/// One step of Loop subdivision (Loop 1987): new edge points 3/8-3/8-1/8-1/8,
/// old points re-weighted by valence; boundary edges use midpoints.
fn loop_subdivide(v: &[Vec3], f: &[[u32; 3]], reg: &[u8]) -> (Vec<Vec3>, Vec<[u32; 3]>, Vec<u8>) {
    use std::collections::HashMap;
    let mut edge_opp: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
    let mut nbr: Vec<Vec<u32>> = vec![Vec::new(); v.len()];
    for t in f {
        for k in 0..3 {
            let (a, b, c) = (t[k], t[(k + 1) % 3], t[(k + 2) % 3]);
            edge_opp.entry((a.min(b), a.max(b))).or_default().push(c);
            if !nbr[a as usize].contains(&b) {
                nbr[a as usize].push(b);
            }
            if !nbr[b as usize].contains(&a) {
                nbr[b as usize].push(a);
            }
        }
    }
    let mut out: Vec<Vec3> = v
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let n = nbr[i].len() as f32;
            if n < 3.0 {
                return *p;
            }
            let beta = if n == 3.0 { 3.0 / 16.0 } else { 3.0 / (8.0 * n) };
            *p * (1.0 - n * beta) + nbr[i].iter().map(|&j| v[j as usize]).sum::<Vec3>() * beta
        })
        .collect();
    let mut out_reg = reg.to_vec();
    let mut mid: HashMap<(u32, u32), u32> = HashMap::new();
    for (&(a, b), opp) in &edge_opp {
        let (pa, pb) = (v[a as usize], v[b as usize]);
        let p = if opp.len() == 2 {
            (pa + pb) * 0.375 + (v[opp[0] as usize] + v[opp[1] as usize]) * 0.125
        } else {
            (pa + pb) * 0.5
        };
        mid.insert((a, b), out.len() as u32);
        out.push(p);
        out_reg.push(reg[a as usize]);
    }
    let m = |a: u32, b: u32| mid[&(a.min(b), a.max(b))];
    let mut nf = Vec::with_capacity(f.len() * 4);
    for t in f {
        let (a, b, c) = (t[0], t[1], t[2]);
        let (ab, bc, ca) = (m(a, b), m(b, c), m(c, a));
        nf.extend([[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]);
    }
    (out, nf, out_reg)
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

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let space = PersonaShapeSpace::from_bytes(&std::fs::read(&args[1]).expect("read pssp")).expect("pssp");
    let out = &args[2];
    let shot = args.get(3).map_or("full", String::as_str);
    let pick = args.get(4).map_or("1", String::as_str);
    let preset = PersonaBodyPreset::ALL[pick.parse::<usize>().unwrap_or(1).min(5)];
    let recipe = match pick {
        "statue_m" => Some(BodyRecipe::statuesque_male()),
        "statue_f" => Some(BodyRecipe::statuesque_female()),
        "statue_a" => Some(BodyRecipe::statuesque_athletic_female()),
        _ => None,
    };
    let w: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(1600);
    let h: usize = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(1200);

    let body = recipe.map_or_else(|| space.preset_body(preset), |r| space.make_body(&r));
    let detail = args
        .get(7)
        .map(|f| PersonaDetailMesh::from_bytes(&std::fs::read(f).expect("read psdm")).expect("psdm"));
    let (pos, tris, regions) = match &detail {
        Some(d) => (d.transfer(&space, &body), d.faces.clone(), d.regions.clone()),
        None => (body, space.faces.clone(), space.regions.clone()),
    };
    // Close-ups: one Loop subdivision so toes and fingers stay round.
    let (pos, tris, regions) = if shot == "feet" || shot == "hands" {
        loop_subdivide(&pos, &tris, &regions)
    } else {
        (pos, tris, regions)
    };
    let (tris, regions) = (&tris, &regions);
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
    let centre = Vec3::new(0.0, height * 0.5, 0.0);
    let half = height * 0.62;
    let mut lights = vec![
        SkinLight { dir: Vec3::new(-0.55, 0.75, 0.62).normalize(), colour: Vec3::new(1.0, 0.96, 0.9) * 1.7, soft: 2, shadow: None },
        SkinLight { dir: Vec3::new(0.8, 0.25, 0.45).normalize(), colour: Vec3::new(0.75, 0.82, 1.0) * 0.35, soft: 3, shadow: None },
        SkinLight { dir: Vec3::new(0.35, 0.55, -0.85).normalize(), colour: Vec3::new(1.0, 0.9, 0.8) * 0.8, soft: 2, shadow: None },
    ];
    for l in &mut lights {
        l.shadow = Some(DepthMap::build(&pos, tris, l.dir, centre, half, 4096));
    }

    // Ambient occlusion with the floor in the scene.
    let mut all_nrm = nrm.clone();
    all_nrm.extend([Vec3::Y; 4]);
    let mut active = vec![true; pos.len()];
    active.extend([false; 4]);
    let mut ao = ambient_occlusion(&all_pos, &all_nrm, &all_tris, centre, half, &active, 64, 768);
    ao.truncate(pos.len());

    // Toenails: the top of each toe's tip (forward-most skin in its own
    // neighbourhood, facing up, off the floor).
    let foot_idx: Vec<usize> = (0..pos.len()).filter(|&i| pos[i].y < 0.05 * height).collect();
    let mut nail = vec![0.0_f32; pos.len()];
    for &i in &foot_idx {
        let (p, n) = (pos[i], nrm[i]);
        if n.y < 0.25 || p.y < 0.006 || p.y > 0.035 {
            continue;
        }
        let (mut near, mut ahead) = (0u32, 0u32);
        for &j in &foot_idx {
            let q = pos[j];
            let dx = q.x - p.x;
            if dx.abs() < 0.006 && (q.z - p.z).abs() < 0.03 {
                near += 1;
                if q.z > p.z + 0.004 {
                    ahead += 1;
                }
            }
        }
        if near > 4 {
            let tip = 1.0 - ahead as f32 / near as f32;
            nail[i] = smooth01((tip - 0.80) / 0.1) * smooth01((n.y - 0.4) * 4.0);
        }
    }

    // Regional skin tint.
    let albedo: Vec<Vec3> = pos
        .iter()
        .zip(&nrm)
        .zip(regions)
        .enumerate()
        .map(|(i, ((p, n), &reg))| {
            let yt = p.y / height;
            let mut mel = 0.20 + 0.04 * (fbm(*p * 9.0, 3) - 0.5);
            let mut blood = 0.30 + 0.10 * (fbm(*p * 4.0 + Vec3::splat(7.0), 3) - 0.5);
            // Soles and palms: little melanin, more blood.
            let sole = smooth01((-n.y - 0.4) * 3.0) * smooth01((0.03 - p.y) * 60.0);
            mel -= 0.12 * sole;
            blood += 0.25 * sole;
            // Feet and hands run warmer (thin skin over bone and vessels).
            let foot = smooth01((0.09 - yt) * 25.0);
            blood += 0.25 * foot;
            if reg == 3 {
                blood += 0.2 * smooth01((0.50 - yt) * 12.0);
            }
            // Knees: a little redder and darker.
            let knee = smooth01(1.0 - ((yt - 0.28) / 0.025).abs()) * smooth01(n.z * 2.0);
            blood += 0.12 * knee;
            mel += 0.03 * knee;
            // Cuticle fold: a thin redder rim around the nail.
            let rim = smooth01(1.0 - ((nail[i] - 0.3) / 0.2).abs());
            blood += 0.35 * rim;
            let skin = chromophore_albedo(mel.max(0.0), blood.clamp(0.0, 1.0));
            skin.lerp(Vec3::new(0.84, 0.6, 0.58), smooth01((nail[i] - 0.45) / 0.3))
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
        "side" => (Vec3::new(1.9, height * 0.62, 0.35), Vec3::new(0.0, height * 0.58, 0.05), 32.0),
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
                let lit = floor_shadow.visibility(p + Vec3::Y * 0.001, 0.002, 4);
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
            let n = (nrm[idx[0]] * b[0] + nrm[idx[1]] * b[1] + nrm[idx[2]] * b[2]).normalize_or(Vec3::Y);
            let alb = albedo[idx[0]] * b[0] + albedo[idx[1]] * b[1] + albedo[idx[2]] * b[2];
            let nl = nail[idx[0]] * b[0] + nail[idx[1]] * b[1] + nail[idx[2]] * b[2];
            let a = ao[idx[0]] * b[0] + ao[idx[1]] * b[1] + ao[idx[2]] * b[2];
            // Micro-pores and fine wrinkles: a bumped normal from 3D noise (mm scale);
            // nails are smooth.
            let e = 0.0004;
            let bump = |q: Vec3| 0.6 * fbm(q * 900.0, 2) + 0.4 * fbm(q * 260.0, 2);
            let g = Vec3::new(
                bump(p + Vec3::X * e) - bump(p - Vec3::X * e),
                bump(p + Vec3::Y * e) - bump(p - Vec3::Y * e),
                bump(p + Vec3::Z * e) - bump(p - Vec3::Z * e),
            ) / (2.0 * e);
            let gt = g - n * g.dot(n);
            let nd = (n - gt * 0.00035 * (1.0 - nl)).normalize_or(n);
            let pore = bump(p);
            let sp = SkinPoint {
                p,
                n,
                nd,
                albedo: alb * (0.9 + 0.1 * pore),
                roughness: 0.46 - 0.32 * smooth01((nl - 0.45) / 0.3),
                ao: a,
                cavity: (0.5 - pore).max(0.0) * 0.2 * (1.0 - nl),
                thin: 0.25 * smooth01((0.04 * height - p.y) / (0.02 * height)),
                pearl: Vec3::ZERO,
                tilt: Vec3::ZERO,
            };
            img[i] = shade_skin(&sp, (eye - p).normalize(), &lights, studio_sky);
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
            bytes.extend([encode_srgb(c.x), encode_srgb(c.y), encode_srgb(c.z)]);
        }
    }
    f.write_all(&bytes).expect("write");
    println!("wrote {out}: {shot}, {}", if recipe.is_some() { pick } else { preset.display_name() });
}
