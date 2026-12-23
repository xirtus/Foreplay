// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Small headless CPU renderer for close-ups (feet, hands): perspective
//! camera, key-light shadow map, skin shading with a subsurface tint, a floor,
//! and an x-ray mode that shows tissue through a ghosted skin.

#![allow(dead_code)]

use bevy_math::{Mat3, Vec3};

/// Surface look.
#[derive(Clone, Copy, PartialEq)]
pub enum Look<'a> {
    Skin,
    /// Skin with a per-vertex nail mask (0 skin .. 1 nail plate).
    SkinNails(&'a [f32]),
    /// Skin in fitted sportswear: cloth of this colour where the per-vertex
    /// value is above 0 (the edge is cut per pixel).
    Sportswear(&'a [f32], Vec3),
    /// Plain matte shop-mannequin surface of this colour with the mesh drawn
    /// over it, for judging shape.
    Mannequin(Vec3),
    /// Opaque tissue with a base colour (x-ray inner layers).
    Tissue(Vec3),
}

#[derive(Clone, Copy, PartialEq)]
enum Mat {
    Cloth(Vec3),
    Skin(f32),
    Tissue(Vec3),
    Floor,
}

pub struct Camera {
    pub eye: Vec3,
    pub basis: Mat3,
    pub focal: f32,
}

impl Camera {
    pub fn look(eye: Vec3, target: Vec3, fov_deg: f32) -> Self {
        let back = (eye - target).normalize();
        let right = Vec3::Y.cross(back).normalize();
        let up = back.cross(right);
        Self {
            eye,
            basis: Mat3::from_cols(right, up, back),
            focal: 0.5 / (fov_deg.to_radians() * 0.5).tan(),
        }
    }
    fn project(&self, p: Vec3, w: usize, h: usize) -> Option<(f32, f32, f32)> {
        let v = self.basis.transpose() * (p - self.eye);
        let z = -v.z;
        if z < 0.01 {
            return None;
        }
        let s = self.focal * h as f32;
        Some((
            w as f32 * 0.5 + v.x / z * s,
            h as f32 * 0.5 - v.y / z * s,
            z,
        ))
    }
}

pub struct Mesh<'a> {
    pub pos: &'a [Vec3],
    pub idx: &'a [u32],
    pub look: Look<'a>,
}

pub fn normals(p: &[Vec3], f: &[u32]) -> Vec<Vec3> {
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

struct Shadow {
    basis: Mat3,
    origin: Vec3,
    scale: f32,
    n: usize,
    depth: Vec<f32>,
}

impl Shadow {
    fn new(light: Vec3, center: Vec3, radius: f32, n: usize) -> Self {
        let back = light.normalize();
        let right = Vec3::Y.cross(back).normalize_or(Vec3::X);
        let up = back.cross(right);
        Self {
            basis: Mat3::from_cols(right, up, back),
            origin: center,
            scale: n as f32 / (2.0 * radius),
            n,
            depth: vec![f32::INFINITY; n * n],
        }
    }
    fn uvz(&self, p: Vec3) -> (f32, f32, f32) {
        let v = self.basis.transpose() * (p - self.origin);
        (
            v.x * self.scale + self.n as f32 * 0.5,
            -v.y * self.scale + self.n as f32 * 0.5,
            -v.z,
        )
    }
    fn draw(&mut self, pos: &[Vec3], idx: &[u32]) {
        let pr: Vec<(f32, f32, f32)> = pos.iter().map(|&p| self.uvz(p)).collect();
        let n = self.n;
        for t in idx.chunks_exact(3) {
            let (a, b, c) = (pr[t[0] as usize], pr[t[1] as usize], pr[t[2] as usize]);
            raster(a, b, c, n, n, |x, y, w0, w1, w2| {
                let z = w0 * a.2 + w1 * b.2 + w2 * c.2;
                let i = y * n + x;
                if z < self.depth[i] {
                    self.depth[i] = z;
                }
            });
        }
    }
    /// 0 = fully shadowed, 1 = lit (5x5 PCF).
    fn lit(&self, p: Vec3, bias: f32) -> f32 {
        let (u, v, z) = self.uvz(p);
        let mut lit = 0.0;
        for dy in -2..=2 {
            for dx in -2..=2 {
                let x = (u as i32 + dx).clamp(0, self.n as i32 - 1) as usize;
                let y = (v as i32 + dy).clamp(0, self.n as i32 - 1) as usize;
                if z <= self.depth[y * self.n + x] + bias {
                    lit += 1.0;
                }
            }
        }
        lit / 25.0
    }
}

fn raster(
    a: (f32, f32, f32),
    b: (f32, f32, f32),
    c: (f32, f32, f32),
    w: usize,
    h: usize,
    mut f: impl FnMut(usize, usize, f32, f32, f32),
) {
    let area = (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0);
    if area.abs() < 1e-12 {
        return;
    }
    let minx = a.0.min(b.0).min(c.0).floor().max(0.0) as usize;
    let maxx = (a.0.max(b.0).max(c.0).ceil().max(0.0) as usize).min(w - 1);
    let miny = a.1.min(b.1).min(c.1).floor().max(0.0) as usize;
    let maxy = (a.1.max(b.1).max(c.1).ceil().max(0.0) as usize).min(h - 1);
    if minx > maxx || miny > maxy {
        return;
    }
    for y in miny..=maxy {
        for x in minx..=maxx {
            let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
            let w0 = ((b.0 - px) * (c.1 - py) - (b.1 - py) * (c.0 - px)) / area;
            let w1 = ((c.0 - px) * (a.1 - py) - (c.1 - py) * (a.0 - px)) / area;
            let w2 = 1.0 - w0 - w1;
            if w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0 {
                f(x, y, w0, w1, w2);
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Frag {
    z: f32,
    p: Vec3,
    n: Vec3,
    look: Mat,
}

pub struct Frame {
    pub w: usize,
    pub h: usize,
    ss: usize,
    pub cam: Camera,
    key: Vec3,
    shadow: Shadow,
    solid: Vec<Option<Frag>>,
    skin: Vec<Option<Frag>>,
    pub xray: bool,
    pub floor_y: f32,
    /// Multiplies the light before the tone curve.
    pub exposure: f32,
}

impl Frame {
    pub fn new(w: usize, h: usize, cam: Camera, center: Vec3, radius: f32) -> Self {
        let ss = 2;
        let key = Vec3::new(-0.55, 0.75, 0.45).normalize();
        Self {
            w,
            h,
            ss,
            cam,
            key,
            shadow: Shadow::new(key, center, radius, 2048),
            solid: vec![None; w * h * ss * ss],
            skin: vec![None; w * h * ss * ss],
            xray: false,
            floor_y: f32::NAN,
            exposure: 1.0,
        }
    }

    pub fn add(&mut self, m: &Mesh<'_>) {
        self.shadow.draw(m.pos, m.idx);
        let nrm = normals(m.pos, m.idx);
        let (w, h) = (self.w * self.ss, self.h * self.ss);
        let pr: Vec<Option<(f32, f32, f32)>> =
            m.pos.iter().map(|&p| self.cam.project(p, w, h)).collect();
        let is_skin = !matches!(m.look, Look::Tissue(_));
        let target = if self.xray && is_skin {
            &mut self.skin
        } else {
            &mut self.solid
        };
        for t in m.idx.chunks_exact(3) {
            let (ia, ib, ic) = (t[0] as usize, t[1] as usize, t[2] as usize);
            let (Some(a), Some(b), Some(c)) = (pr[ia], pr[ib], pr[ic]) else {
                continue;
            };
            // Pixels from each corner to the edge across from it. The longest
            // edge is a quad's diagonal and gets no line.
            let across = if matches!(m.look, Look::Mannequin(..)) {
                let area = ((b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)).abs();
                let side = |p: usize, q: usize| m.pos[p].distance(m.pos[q]);
                let long = [side(ib, ic), side(ic, ia), side(ia, ib)];
                let max = long[0].max(long[1]).max(long[2]);
                let px = |p: (f32, f32, f32), q: (f32, f32, f32)| {
                    area / (p.0 - q.0).hypot(p.1 - q.1).max(1e-6)
                };
                let d = [px(b, c), px(c, a), px(a, b)];
                std::array::from_fn(|i| if long[i] == max { f32::INFINITY } else { d[i] })
            } else {
                [f32::INFINITY; 3]
            };
            raster(a, b, c, w, h, |x, y, w0, w1, w2| {
                let z = w0 * a.2 + w1 * b.2 + w2 * c.2;
                let i = y * w + x;
                if target[i].is_some_and(|f| f.z <= z) {
                    return;
                }
                let p = m.pos[ia] * w0 + m.pos[ib] * w1 + m.pos[ic] * w2;
                let n = (nrm[ia] * w0 + nrm[ib] * w1 + nrm[ic] * w2).normalize_or(Vec3::Y);
                let look = match m.look {
                    Look::Skin => Mat::Skin(0.0),
                    Look::SkinNails(nm) => Mat::Skin(nm[ia] * w0 + nm[ib] * w1 + nm[ic] * w2),
                    Look::Sportswear(cover, c) => {
                        if cover[ia] * w0 + cover[ib] * w1 + cover[ic] * w2 > 0.0 {
                            Mat::Cloth(c)
                        } else {
                            Mat::Skin(0.0)
                        }
                    }
                    Look::Tissue(c) => Mat::Tissue(c),
                    Look::Mannequin(c) => {
                        let line = [w0, w1, w2]
                            .iter()
                            .zip(across)
                            .any(|(w, d)| d.is_finite() && w * d < 0.8);
                        Mat::Cloth(if line { c * 0.25 } else { c })
                    }
                };
                target[i] = Some(Frag { z, p, n, look });
            });
        }
    }

    /// Adds a floor quad at `y` (also a shadow receiver).
    pub fn floor(&mut self, y: f32, center: Vec3, half: f32) {
        self.floor_y = y;
        let c = Vec3::new(center.x, y, center.z);
        let p = [
            c + Vec3::new(-half, 0.0, -half),
            c + Vec3::new(half, 0.0, -half),
            c + Vec3::new(half, 0.0, half),
            c + Vec3::new(-half, 0.0, half),
        ];
        // Fine grid so per-pixel positions interpolate well.
        let n = 64;
        let mut pos = Vec::new();
        let mut idx = Vec::new();
        for j in 0..=n {
            for i in 0..=n {
                let (u, v) = (i as f32 / n as f32, j as f32 / n as f32);
                pos.push(p[0].lerp(p[1], u).lerp(p[3].lerp(p[2], u), v));
            }
        }
        for j in 0..n {
            for i in 0..n {
                let a = (j * (n + 1) + i) as u32;
                let b = a + 1;
                let c = a + (n + 1) as u32;
                let d = c + 1;
                idx.extend_from_slice(&[a, c, b, b, c, d]);
            }
        }
        let save = self.xray;
        self.xray = false;
        let (w, h) = (self.w * self.ss, self.h * self.ss);
        let pr: Vec<Option<(f32, f32, f32)>> =
            pos.iter().map(|&q| self.cam.project(q, w, h)).collect();
        for t in idx.chunks_exact(3) {
            let (ia, ib, ic) = (t[0] as usize, t[1] as usize, t[2] as usize);
            let (Some(a), Some(b), Some(cc)) = (pr[ia], pr[ib], pr[ic]) else {
                continue;
            };
            raster(a, b, cc, w, h, |x, y, w0, w1, w2| {
                let z = w0 * a.2 + w1 * b.2 + w2 * cc.2;
                let i = y * w + x;
                if self.solid[i].is_some_and(|f| f.z <= z) {
                    return;
                }
                let p = pos[ia] * w0 + pos[ib] * w1 + pos[ic] * w2;
                self.solid[i] = Some(Frag {
                    z,
                    p,
                    n: Vec3::Y,
                    look: Mat::Floor,
                });
            });
        }
        self.xray = save;
    }

    fn shade(&self, f: &Frag, ghost: bool) -> Vec3 {
        let v = (self.cam.eye - f.p).normalize();
        let mut n = f.n;
        if n.dot(v) < 0.0 && !ghost {
            n = -n;
        }
        let slope = 1.0 - n.dot(self.key).abs();
        let lit = self.shadow.lit(f.p, 0.0012 + 0.004 * slope);
        let fill = Vec3::new(0.75, 0.25, 0.4).normalize();
        let rim = Vec3::new(0.35, 0.45, -0.85).normalize();
        match f.look {
            Mat::Floor => {
                // Floor: warm grey concrete, contact shadow from the map.
                let d = (f.p - self.shadow.origin).length();
                let base = Vec3::new(0.16, 0.145, 0.13) * (1.0 - (d * 1.6).min(0.7));
                base * (0.35 + 0.75 * lit)
            }
            Mat::Skin(nail) => {
                let albedo = Vec3::new(0.80, 0.56, 0.47).lerp(Vec3::new(0.82, 0.58, 0.54), nail);
                let nk = n.dot(self.key);
                let wrap = ((nk + 0.4) / 1.4).max(0.0);
                let sss = (wrap - nk.max(0.0)).max(0.0) * Vec3::new(0.60, 0.17, 0.09);
                let diffuse = (albedo * wrap + sss) * (0.25 + 0.75 * lit) * 1.15;
                let fl = albedo * ((n.dot(fill) + 0.25) / 1.25).max(0.0) * 0.28;
                let sky = albedo * (0.5 + 0.5 * n.y) * Vec3::new(0.16, 0.17, 0.2);
                let r = n.dot(rim).max(0.0) * (1.0 - n.dot(v).max(0.0)).powi(3) * 0.6;
                let h = (self.key + v).normalize();
                let ndh = n.dot(h).max(0.0);
                let fres = 0.028 + 0.972 * (1.0 - v.dot(h).max(0.0)).powi(5);
                let spec = (ndh.powf(28.0) * 0.10 + ndh.powf(180.0) * (0.30 + nail * 0.7))
                    * fres
                    * 6.0
                    * lit;
                diffuse + fl + sky + Vec3::splat(r * 0.5 + spec)
            }
            Mat::Cloth(c) => {
                let nk = n.dot(self.key);
                let wrap = ((nk + 0.25) / 1.25).max(0.0);
                let fl = ((n.dot(fill) + 0.25) / 1.25).max(0.0) * 0.28;
                let sheen = (1.0 - n.dot(v).max(0.0)).powi(3) * 0.06;
                c * (wrap * (0.25 + 0.75 * lit) * 1.15 + fl + 0.10 * (1.0 + n.y))
                    + Vec3::splat(sheen)
            }
            Mat::Tissue(c) => {
                let nk = n.dot(self.key);
                let wrap = ((nk + 0.3) / 1.3).max(0.0);
                let h = (self.key + v).normalize();
                let spec = n.dot(h).max(0.0).powf(50.0) * 0.25 * lit;
                c * (wrap * (0.35 + 0.65 * lit) + 0.18 * (0.5 + 0.5 * n.y)) + Vec3::splat(spec)
            }
        }
    }

    /// Resolves to 8-bit RGB with a dark studio background.
    pub fn resolve(&self) -> Vec<u8> {
        let (w, h, ss) = (self.w, self.h, self.ss);
        let mut out = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                let mut acc = Vec3::ZERO;
                for sy in 0..ss {
                    for sx in 0..ss {
                        let i = (y * ss + sy) * w * ss + x * ss + sx;
                        let t = y as f32 / h as f32;
                        let bg = Vec3::new(0.035, 0.034, 0.038) * (1.2 - 0.5 * t);
                        let mut c = self.solid[i].map_or(bg, |f| self.shade(&f, false));
                        if let Some(s) = self.skin[i]
                            && self.solid[i].is_none_or(|f| s.z < f.z)
                        {
                            {
                                let v = (self.cam.eye - s.p).normalize();
                                let facing = s.n.dot(v).abs();
                                let alpha = 0.10 + 0.55 * (1.0 - facing).powi(2);
                                c = c * (1.0 - alpha) + self.shade(&s, true) * alpha;
                            }
                        }
                        acc += c;
                    }
                }
                let c = acc * self.exposure / (ss * ss) as f32;
                let c = c / (c + Vec3::splat(0.9)) * 1.6;
                for ch in [c.x, c.y, c.z] {
                    out.push((ch.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0 + 0.5) as u8);
                }
            }
        }
        out
    }
}

pub fn write_ppm(path: &str, w: usize, h: usize, rgb: &[u8]) {
    use std::io::Write as _;
    let mut f = std::io::BufWriter::new(std::fs::File::create(path).expect("create image"));
    write!(f, "P6\n{w} {h}\n255\n").expect("write");
    f.write_all(rgb).expect("write");
}
