// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Tiny CPU ray caster for motion studies: a capsule mannequin, a tiled
//! floor with footprints, soft sun shadow. Not a game renderer; it shows
//! the motion and nothing else.

use bevy_math::Vec3;

pub struct Capsule {
    pub a: Vec3,
    pub b: Vec3,
    pub r: f32,
    pub color: Vec3,
}

pub struct Mark {
    pub p: Vec3,
    pub color: Vec3,
    pub alpha: f32,
}

pub struct Camera {
    pub eye: Vec3,
    pub target: Vec3,
    pub fov_y: f32,
}

fn hit_capsule(ro: Vec3, rd: Vec3, c: &Capsule) -> Option<(f32, Vec3)> {
    // Inigo Quilez's ray-capsule.
    let ba = c.b - c.a;
    let oa = ro - c.a;
    let baba = ba.dot(ba);
    let bard = ba.dot(rd);
    let baoa = ba.dot(oa);
    let rdoa = rd.dot(oa);
    let oaoa = oa.dot(oa);
    let a = baba - bard * bard;
    let b = baba * rdoa - baoa * bard;
    let cc = baba * oaoa - baoa * baoa - c.r * c.r * baba;
    let h = b * b - a * cc;
    if h >= 0.0 && a.abs() > 1e-9 {
        let t = (-b - h.sqrt()) / a;
        let y = baoa + t * bard;
        if y > 0.0 && y < baba && t > 0.0 {
            let p = ro + rd * t;
            let pa = p - c.a;
            let hh = (pa.dot(ba) / baba).clamp(0.0, 1.0);
            return Some((t, (pa - ba * hh) / c.r));
        }
        let oc = if y <= 0.0 { oa } else { ro - c.b };
        let b2 = rd.dot(oc);
        let c2 = oc.dot(oc) - c.r * c.r;
        let h2 = b2 * b2 - c2;
        if h2 > 0.0 {
            let t = -b2 - h2.sqrt();
            if t > 0.0 {
                let p = ro + rd * t;
                let cen = if y <= 0.0 { c.a } else { c.b };
                return Some((t, (p - cen) / c.r));
            }
        }
    }
    None
}

/// Distance from point to capsule surface (for soft shadows).
fn sd_capsule(p: Vec3, c: &Capsule) -> f32 {
    let pa = p - c.a;
    let ba = c.b - c.a;
    let h = (pa.dot(ba) / ba.dot(ba).max(1e-9)).clamp(0.0, 1.0);
    (pa - ba * h).length() - c.r
}

fn soft_shadow(p: Vec3, l: Vec3, caps: &[Capsule]) -> f32 {
    let mut res: f32 = 1.0;
    let mut t = 0.02;
    for _ in 0..28 {
        let q = p + l * t;
        let d = caps.iter().map(|c| sd_capsule(q, c)).fold(f32::INFINITY, f32::min);
        res = res.min(8.0 * d / t);
        if d < 0.002 || t > 3.0 {
            break;
        }
        t += d.clamp(0.01, 0.2);
    }
    res.clamp(0.0, 1.0)
}

/// Render into `rgb` (w*h*3 bytes). `ground` = floor height.
pub fn render(rgb: &mut [u8], w: usize, h: usize, cam: &Camera, caps: &[Capsule], marks: &[Mark], ground: f32, focus: Vec3) {
    let fwd = (cam.target - cam.eye).normalize();
    let right = fwd.cross(Vec3::Y).normalize();
    let up = right.cross(fwd);
    let th = (cam.fov_y * 0.5).tan();
    let aspect = w as f32 / h as f32;
    // Screen box of the figure: rows/columns outside it skip capsule tests.
    let (mut x0, mut x1, mut y0, mut y1) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
    for c in caps {
        for p in [c.a, c.b] {
            let d = p - cam.eye;
            let z = d.dot(fwd).max(0.1);
            let sx = (d.dot(right) / z / (th * aspect) + 1.0) * 0.5 * w as f32;
            let sy = (1.0 - d.dot(up) / z / th) * 0.5 * h as f32;
            let r = c.r / z / th * 0.5 * h as f32 + 2.0;
            x0 = x0.min(sx - r);
            x1 = x1.max(sx + r);
            y0 = y0.min(sy - r);
            y1 = y1.max(sy + r);
        }
    }
    let marks: Vec<&Mark> = marks.iter().collect();
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let rows_per = h.div_ceil(threads);
    std::thread::scope(|s| {
        for (ti, chunk) in rgb.chunks_mut(rows_per * w * 3).enumerate() {
            let marks = &marks;
            s.spawn(move || {
                let ystart = ti * rows_per;
                let rows = chunk.len() / (w * 3);
                for yy in 0..rows {
                    let y = ystart + yy;
                    for x in 0..w {
                        let inside = (x as f32) >= x0 && (x as f32) <= x1 && (y as f32) >= y0 && (y as f32) <= y1;
                        let col = shade(x, y, w, h, cam.eye, fwd, right, up, th, aspect, if inside { caps } else { &[] }, caps, marks, ground, focus);
                        let i = (yy * w + x) * 3;
                        let g = |c: f32| (c.clamp(0.0, 1.0).powf(1.0 / 1.6) * 255.0) as u8;
                        chunk[i] = g(col.x);
                        chunk[i + 1] = g(col.y);
                        chunk[i + 2] = g(col.z);
                    }
                }
            });
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn shade(x: usize, y: usize, w: usize, h: usize, eye: Vec3, fwd: Vec3, right: Vec3, up: Vec3, th: f32, aspect: f32, hit_caps: &[Capsule], caps: &[Capsule], marks: &[&Mark], ground: f32, focus: Vec3) -> Vec3 {
    let sun = Vec3::new(-0.45, 0.8, -0.35).normalize();
    let cam = Camera { eye, target: eye + fwd, fov_y: 0.0 };
    let caps_all = caps;
    let caps = hit_caps;
    {
        {
            let u = ((x as f32 + 0.5) / w as f32 * 2.0 - 1.0) * th * aspect;
            let v = (1.0 - (y as f32 + 0.5) / h as f32 * 2.0) * th;
            let rd = (fwd + right * u + up * v).normalize();
            let ro = cam.eye;
            let mut best: Option<(f32, Vec3, Vec3)> = None;
            for c in caps {
                if let Some((t, n)) = hit_capsule(ro, rd, c) {
                    if best.is_none_or(|b| t < b.0) {
                        best = Some((t, n.normalize(), c.color));
                    }
                }
            }
            let tg = if rd.y < -1e-4 { (ground - ro.y) / rd.y } else { f32::INFINITY };
            let col = match best {
                Some((t, n, base)) if t < tg => {
                    let p = ro + rd * t;
                    let dif = n.dot(sun).max(0.0) * soft_shadow(p + n * 0.01, sun, caps_all).max(0.25);
                    let sky = 0.5 + 0.5 * n.y;
                    let rim = (1.0 - n.dot(-rd).max(0.0)).powi(3) * 0.25;
                    base * (0.95 * dif + 0.32 * sky) + Vec3::splat(rim)
                }
                _ if tg.is_finite() => {
                    let p = ro + rd * tg;
                    let tile = ((p.x / 0.5).floor() as i32 + (p.z / 0.5).floor() as i32).rem_euclid(2);
                    let mut c = if tile == 0 { Vec3::new(0.80, 0.78, 0.74) } else { Vec3::new(0.72, 0.70, 0.67) };
                    // metre lines
                    let fx = (p.x - p.x.round()).abs();
                    let fz = (p.z - p.z.round()).abs();
                    if fx.min(fz) < 0.006 {
                        c *= 0.85;
                    }
                    for m in marks {
                        let d = Vec3::new(p.x - m.p.x, 0.0, p.z - m.p.z).length();
                        if d < 0.035 {
                            let k = m.alpha * (1.0 - (d / 0.035).powi(4));
                            c = c.lerp(m.color, k);
                        }
                    }
                    let near = Vec3::new(p.x - focus.x, 0.0, p.z - focus.z).length() < 1.6;
                    let sh = if near { soft_shadow(Vec3::new(p.x, ground + 0.001, p.z), sun, caps_all) } else { 1.0 };
                    let fog = (-(tg / 25.0).powi(2)).exp();
                    let lit = c * (0.55 + 0.45 * sh);
                    lit * fog + Vec3::new(0.86, 0.88, 0.92) * (1.0 - fog)
                }
                _ => {
                    let k = rd.y.max(0.0);
                    Vec3::new(0.86, 0.88, 0.92).lerp(Vec3::new(0.55, 0.66, 0.82), k.sqrt())
                }
            };
            col
        }
    }
}
