// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Macro lookdev of the procedural eye in the stand-in socket (CPU).
//!
//! ```text
//! cargo run --release -p foreplay-eyes --example eye_macro -- OUT.png [preset|all] [width] [view]
//! ```
//! `preset`: blue grey green hazel amber light_brown brown dark_brown, or
//! `all` for a grid of every colour. `view`: front | side | up | dilated.

use bevy_math::Vec3;
use foreplay_eyes::noise::{Rng, smoothstep};
use foreplay_eyes::{Eye, EyeLight, EyeRecipe, IrisPreset, LidShape, Shell, Socket, Surroundings};

fn preset(name: &str) -> IrisPreset {
    match name {
        "blue" => IrisPreset::Blue,
        "grey" => IrisPreset::Grey,
        "green" => IrisPreset::Green,
        "hazel" => IrisPreset::Hazel,
        "amber" => IrisPreset::Amber,
        "light_brown" => IrisPreset::LightBrown,
        "dark_brown" => IrisPreset::DarkBrown,
        _ => IrisPreset::Brown,
    }
}

struct Scene {
    eye: Eye,
    socket: Socket,
    lights: Vec<EyeLight>,
    lashes: Vec<Vec<Vec3>>,
}

fn aces(x: Vec3) -> Vec3 {
    let f = |v: f32| ((v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14)).clamp(0.0, 1.0);
    Vec3::new(f(x.x), f(x.y), f(x.z))
}

fn ggx_spec(n: Vec3, v: Vec3, l: Vec3, rough: f32) -> f32 {
    let h = (v + l).normalize_or_zero();
    let (nl, nv, nh) = (n.dot(l), n.dot(v), n.dot(h).max(0.0));
    if nl <= 0.0 || nv <= 0.0 {
        return 0.0;
    }
    let a2 = (rough * rough).powi(2);
    let d = a2 / (std::f32::consts::PI * (nh * nh * (a2 - 1.0) + 1.0).powi(2));
    d * nl / (4.0 * nv.max(0.2) * nl.max(0.2))
}

impl Scene {
    fn new(colour: IrisPreset, seed: u32, pupil: f32) -> Self {
        let mut recipe = EyeRecipe::preset(colour, seed);
        recipe.anatomy.pupil_radius = pupil;
        let (eye, _) = recipe.build_pair();
        let socket = Socket::new(eye.anatomy.globe_radius, LidShape::default());
        let lights = vec![
            EyeLight {
                dir: Vec3::new(-0.4, 0.72, 0.57).normalize(),
                colour: Vec3::new(3.6, 3.45, 3.3),
                size: 0.12,
            },
            EyeLight {
                dir: Vec3::new(0.7, 0.05, 0.71).normalize(),
                colour: Vec3::new(0.5, 0.55, 0.62),
                size: 0.3,
            },
        ];
        let lashes = Self::grow_lashes(&socket, seed);
        Self {
            eye,
            socket,
            lights,
            lashes,
        }
    }

    /// Lash curves rooted along the lid margins, curling away from the eye.
    fn grow_lashes(s: &Socket, seed: u32) -> Vec<Vec<Vec3>> {
        let mut rng = Rng::new(seed ^ 0x1a5);
        let mut out = Vec::new();
        let hw = s.lids.half_width;
        for (upper, count, len) in [(true, 110usize, 8.0f32), (false, 55, 4.2)] {
            for _ in 0..count {
                let u = rng.range(-0.92, 0.95);
                let ax = u * hw;
                let (lo, up) = s.lids.edges(ax);
                let ay = if upper { up + 0.035 } else { lo - 0.03 };
                let dir0 = Vec3::new(ax.tan(), ay.tan(), 1.0).normalize();
                let root = dir0 * (s.skin_radius(ax, ay) - 0.1);
                // Longest in the middle-outer part, short at the inner corner.
                let l = len
                    * (0.55 + 0.45 * smoothstep(-1.0, -0.2, u))
                    * (0.8 + 0.25 * smoothstep(0.95, 0.2, u))
                    * rng.range(0.75, 1.1);
                let sign = if upper { 1.0 } else { -1.0 };
                let out_dir = (dir0 * 1.4 + Vec3::Y * sign * 0.25 + Vec3::X * u * 0.3).normalize();
                let curl = Vec3::Y * sign;
                let mut pts = Vec::new();
                for k in 0..=10 {
                    let t = k as f32 / 10.0;
                    let p = root
                        + out_dir * (l * t)
                        + curl * (l * 0.55 * t * t)
                        + Vec3::new(rng.normal(), rng.normal(), 0.0) * 0.03;
                    pts.push(p);
                }
                out.push(pts);
            }
        }
        out
    }

    fn skin_shade(&self, p: Vec3, d: Vec3) -> Vec3 {
        let s = &self.socket;
        let n = s.skin_normal(p);
        let v = -d;
        let ax = p.x.atan2(p.z);
        let ay = p.y.atan2(p.z);
        let edge_mm = s.outside(ax, ay).max(0.0) * s.globe;
        let caruncle = s.outside(ax, ay) < 0.0;
        // Waterline (wet pink lid margin) and the caruncle at the inner corner.
        let wet = smoothstep(1.0, 0.25, edge_mm).max(if caruncle { 1.0 } else { 0.0 });
        let alb = s.skin.lerp(Vec3::new(0.62, 0.28, 0.27), wet * 0.8);
        let mut c = Vec3::ZERO;
        for l in &self.lights {
            let ndl = n.dot(l.dir);
            let w = Vec3::new(0.5, 0.3, 0.25);
            let wrap = Vec3::new(
                ((ndl + w.x) / (1.0 + w.x)).max(0.0),
                ((ndl + w.y) / (1.0 + w.y)).max(0.0),
                ((ndl + w.z) / (1.0 + w.z)).max(0.0),
            );
            let vis = s.visibility(p + n * 0.05, l.dir);
            c += alb * l.colour * wrap * vis / std::f32::consts::PI;
            let rough = 0.45 - 0.37 * wet;
            c += l.colour * ggx_spec(n, v, l.dir, rough) * (0.03 + 0.03 * wet) * vis;
        }
        c + alb * s.irradiance(p, n) * 0.9
    }

    fn radiance(&self, o: Vec3, d: Vec3) -> Vec3 {
        let s = &self.socket;
        // Enter the region around the eye.
        let reach = 26.0;
        let b = o.dot(d);
        let disc = b * b - (o.length_squared() - reach * reach);
        if disc < 0.0 {
            return s.sky(d) * 0.15;
        }
        let t0 = (-b - disc.sqrt()).max(0.0);
        let start = o + d * t0;
        let skin_t = march(s, start, d, 2.0 * reach);
        let eye = self.eye.trace(start, d, s, &self.lights);
        match (skin_t, eye) {
            (Some(ts), Some(e)) if ts < e.t => self.skin_shade(start + d * ts, d),
            (_, Some(e)) => {
                let mut c = e.radiance;
                // Tear meniscus: a bright wet strip along the lower lid.
                let p = start + d * e.t;
                let (ax, ay) = (p.x.atan2(p.z), p.y.atan2(p.z));
                let (lo, _) = s.lids.edges(ax);
                if e.shell == Shell::Sclera || e.shell == Shell::Cornea {
                    let m = smoothstep(0.035, 0.0, ay - lo) * smoothstep(-0.03, 0.0, ay - lo);
                    c = c.lerp(s.sky(Vec3::new(0.0, 0.6, 0.8).normalize()) * 0.55, m * 0.6);
                }
                c
            }
            (Some(ts), None) => self.skin_shade(start + d * ts, d),
            (None, None) => s.sky(d) * 0.15,
        }
    }
}

fn march(s: &Socket, o: Vec3, d: Vec3, max_t: f32) -> Option<f32> {
    let step = 0.2;
    let mut t = 0.0;
    let mut was = s.in_skin(o);
    if was {
        return Some(0.0);
    }
    while t < max_t {
        t += step;
        let now = s.in_skin(o + d * t);
        if now && !was {
            let (mut a, mut b) = (t - step, t);
            for _ in 0..10 {
                let m = 0.5 * (a + b);
                if s.in_skin(o + d * m) { b = m } else { a = m }
            }
            return Some(b);
        }
        was = now;
    }
    None
}

struct View {
    eye: Vec3,
    look: Vec3,
    fov_mm: f32,
}

fn render(scene: &Scene, view: &View, w: usize, h: usize, ss: usize) -> Vec<Vec3> {
    let fwd = (view.look - view.eye).normalize();
    let right = fwd.cross(Vec3::Y).normalize();
    let up = right.cross(fwd);
    let dist = (view.look - view.eye).length();
    let half = view.fov_mm * 0.5 / dist;
    let mut img = vec![Vec3::ZERO; w * h];
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let rows: Vec<(usize, Vec<Vec3>)> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..threads)
            .map(|tid| {
                sc.spawn(move || {
                    let mut out = Vec::new();
                    let mut y = tid;
                    while y < h {
                        let mut row = vec![Vec3::ZERO; w];
                        for (x, px) in row.iter_mut().enumerate() {
                            let mut acc = Vec3::ZERO;
                            for sy in 0..ss {
                                for sx in 0..ss {
                                    let fx = (x as f32 + (sx as f32 + 0.5) / ss as f32) / w as f32
                                        * 2.0
                                        - 1.0;
                                    let fy = 1.0
                                        - (y as f32 + (sy as f32 + 0.5) / ss as f32) / h as f32
                                            * 2.0;
                                    let d = (fwd
                                        + right * fx * half
                                        + up * fy * half * h as f32 / w as f32)
                                        .normalize();
                                    acc += scene.radiance(view.eye, d);
                                }
                            }
                            *px = acc / (ss * ss) as f32;
                        }
                        out.push((y, row));
                        y += threads;
                    }
                    out
                })
            })
            .collect();
        hs.into_iter()
            .flat_map(|h| h.join().expect("render thread"))
            .collect()
    });
    for (y, row) in rows {
        img[y * w..(y + 1) * w].copy_from_slice(&row);
    }
    // Lashes, drawn as anti-aliased dark strands over the picture.
    let project = |p: Vec3| -> Option<(f32, f32)> {
        let q = p - view.eye;
        let z = q.dot(fwd);
        if z <= 0.0 {
            return None;
        }
        let x = q.dot(right) / z / half;
        let y = q.dot(up) / z / half / (h as f32 / w as f32);
        Some(((x + 1.0) * 0.5 * w as f32, (1.0 - y) * 0.5 * h as f32))
    };
    let px_per_mm = w as f32 / view.fov_mm;
    for lash in &scene.lashes {
        for (k, seg) in lash.windows(2).enumerate() {
            let (Some(a), Some(b)) = (project(seg[0]), project(seg[1])) else {
                continue;
            };
            let t = k as f32 / (lash.len() - 1) as f32;
            let width = (0.075 * (1.0 - 0.85 * t) * px_per_mm).max(0.5);
            let alpha = 0.92 * (1.0 - 0.5 * t);
            draw_segment(
                &mut img,
                w,
                h,
                a,
                b,
                width,
                Vec3::new(0.012, 0.009, 0.008),
                alpha,
            );
        }
    }
    img
}

#[allow(clippy::too_many_arguments)]
fn draw_segment(
    img: &mut [Vec3],
    w: usize,
    h: usize,
    a: (f32, f32),
    b: (f32, f32),
    width: f32,
    col: Vec3,
    alpha: f32,
) {
    let (x0, x1) = (a.0.min(b.0) - width - 1.0, a.0.max(b.0) + width + 1.0);
    let (y0, y1) = (a.1.min(b.1) - width - 1.0, a.1.max(b.1) + width + 1.0);
    let ab = (b.0 - a.0, b.1 - a.1);
    let len2 = (ab.0 * ab.0 + ab.1 * ab.1).max(1e-6);
    for y in (y0.max(0.0) as usize)..(y1.min(h as f32 - 1.0).max(0.0) as usize + 1) {
        for x in (x0.max(0.0) as usize)..(x1.min(w as f32 - 1.0).max(0.0) as usize + 1) {
            let p = (x as f32 + 0.5 - a.0, y as f32 + 0.5 - a.1);
            let t = ((p.0 * ab.0 + p.1 * ab.1) / len2).clamp(0.0, 1.0);
            let d = ((p.0 - ab.0 * t).powi(2) + (p.1 - ab.1 * t).powi(2)).sqrt();
            let cov = (width * 0.5 + 0.5 - d).clamp(0.0, 1.0) * alpha;
            if cov > 0.0 {
                let k = y * w + x;
                img[k] = img[k].lerp(col, cov);
            }
        }
    }
}

fn to_rgb8(img: &[Vec3], exposure: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(img.len() * 3);
    for c in img {
        let m = aces(*c * exposure);
        for v in [m.x, m.y, m.z] {
            out.push(foreplay_eyes::bake::srgb8(v));
        }
    }
    out
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let out = args.get(1).cloned().unwrap_or_else(|| "eye.png".into());
    let which = args.get(2).cloned().unwrap_or_else(|| "hazel".into());
    let width: usize = args.get(3).and_then(|v| v.parse().ok()).unwrap_or(1600);
    let view_name = args.get(4).cloned().unwrap_or_else(|| "front".into());
    let pupil = if view_name == "dilated" { 3.0 } else { 1.65 };
    let view = match view_name.as_str() {
        "side" => View {
            eye: Vec3::new(42.0, 4.0, 48.0),
            look: Vec3::new(0.0, 0.5, 11.0),
            fov_mm: 26.0,
        },
        "up" => View {
            eye: Vec3::new(-6.0, -30.0, 55.0),
            look: Vec3::new(0.0, 0.5, 11.0),
            fov_mm: 30.0,
        },
        _ => View {
            eye: Vec3::new(-8.0, 6.0, 70.0),
            look: Vec3::new(0.0, 0.5, 11.0),
            fov_mm: 24.0,
        },
    };
    let exposure = 1.25;
    if which == "all" {
        let (cw, ch) = (width / 4, width / 4 * 2 / 3);
        let mut grid = vec![Vec3::ZERO; cw * 4 * ch * 2];
        for (i, p) in IrisPreset::ALL.iter().enumerate() {
            let scene = Scene::new(*p, 11 + i as u32 * 7, pupil);
            let img = render(&scene, &view, cw, ch, 1);
            let (gx, gy) = (i % 4, i / 4);
            for y in 0..ch {
                let dst = (gy * ch + y) * cw * 4 + gx * cw;
                grid[dst..dst + cw].copy_from_slice(&img[y * cw..(y + 1) * cw]);
            }
            eprintln!("{} done", p.name());
        }
        image::save_buffer(
            &out,
            &to_rgb8(&grid, exposure),
            (cw * 4) as u32,
            (ch * 2) as u32,
            image::ColorType::Rgb8,
        )
        .expect("save");
    } else {
        let h = width * 2 / 3;
        let scene = Scene::new(preset(&which), 5, pupil);
        let img = render(&scene, &view, width, h, 2);
        image::save_buffer(
            &out,
            &to_rgb8(&img, exposure),
            width as u32,
            h as u32,
            image::ColorType::Rgb8,
        )
        .expect("save");
    }
}
