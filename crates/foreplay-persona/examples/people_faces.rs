// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Face sheet for `foreplay-people` crowds with Persona's eyes, lashes and
//! brows (`people_bridge`): three women and three men through six
//! expressions. CPU only.
//!
//! `cargo run --release -p foreplay-persona --example people_faces -- OUT.png [SEED]`

use foreplay_people::{Expression, Motion, Person, PersonRecipe};
use foreplay_persona::people_bridge::{people_face, people_hair, persona_person, shapely_person};
use foreplay_persona::scalp_hair::{brow_colour, scalp_weight, shade_hair};
use bevy_math::Vec3;
use foreplay_people::Region;
use foreplay_persona::face_space::IrisColour;
use foreplay_persona::skin_shading::{SkinLight, eye_lid_distances, shade_eye_grown};

/// The People recipe's iris RGB as one of Persona's iris colours.
fn iris_class(c: [f32; 3]) -> IrisColour {
    let [r, g, b] = c;
    if b > r * 0.95 {
        IrisColour::Blue
    } else if g > r * 0.9 {
        IrisColour::Green
    } else if r + g + b > 0.3 {
        IrisColour::Hazel
    } else {
        IrisColour::Brown
    }
}

type V = [f32; 3];
fn sub(a: V, b: V) -> V {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: V, b: V) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V, b: V) -> V {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn norm(a: V) -> V {
    let l = dot(a, a).sqrt().max(1e-12);
    [a[0] / l, a[1] / l, a[2] / l]
}

struct Cam {
    right: V,
    up: V,
    fwd: V,
    target: V,
    scale: f32,
    cx: f32,
    cy: f32,
}
impl Cam {
    fn proj(&self, p: V) -> V {
        let d = sub(p, self.target);
        [
            self.cx + dot(d, self.right) * self.scale,
            self.cy - dot(d, self.up) * self.scale,
            dot(d, self.fwd),
        ]
    }
}

struct Canvas {
    w: usize,
    h: usize,
    z: Vec<f32>,
    rgb: Vec<V>,
}

impl Canvas {
    fn new(w: usize, h: usize) -> Self {
        Canvas {
            w,
            h,
            z: vec![f32::INFINITY; w * h],
            rgb: vec![[0.11, 0.115, 0.13]; w * h],
        }
    }
    /// Triangle mesh shaded per pixel by `shade(world point)` (the eyes).
    fn shaded_mesh(&mut self, cam: &Cam, pos: &[V], tris: &[[u32; 3]], shade: &dyn Fn(V) -> V) {
        let pr: Vec<V> = pos.iter().map(|&p| cam.proj(p)).collect();
        for t in tris {
            let (i0, i1, i2) = (t[0] as usize, t[1] as usize, t[2] as usize);
            let (p0, p1, p2) = (pr[i0], pr[i1], pr[i2]);
            let area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]);
            if area.abs() < 1e-9 {
                continue;
            }
            let x0 = p0[0].min(p1[0]).min(p2[0]).floor().max(0.0) as isize;
            let x1 = (p0[0].max(p1[0]).max(p2[0]).ceil() as isize).min(self.w as isize - 1);
            let y0 = p0[1].min(p1[1]).min(p2[1]).floor().max(0.0) as isize;
            let y1 = (p0[1].max(p1[1]).max(p2[1]).ceil() as isize).min(self.h as isize - 1);
            for y in y0..=y1 {
                for x in x0..=x1 {
                    let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                    let w0 = ((p1[0] - px) * (p2[1] - py) - (p1[1] - py) * (p2[0] - px)) / area;
                    let w1 = ((p2[0] - px) * (p0[1] - py) - (p2[1] - py) * (p0[0] - px)) / area;
                    let w2 = 1.0 - w0 - w1;
                    if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                        continue;
                    }
                    let z = w0 * p0[2] + w1 * p1[2] + w2 * p2[2];
                    let idx = y as usize * self.w + x as usize;
                    if z >= self.z[idx] {
                        continue;
                    }
                    self.z[idx] = z;
                    let mut q = [0.0; 3];
                    for k in 0..3 {
                        q[k] = w0 * pos[i0][k] + w1 * pos[i1][k] + w2 * pos[i2][k];
                    }
                    self.rgb[idx] = shade(q);
                }
            }
        }
    }
    /// Lit triangle mesh with per-vertex colours; `wet` adds a sharp highlight.
    fn mesh(&mut self, cam: &Cam, pos: &[V], tris: &[[u32; 3]], col: &[V], wet: f32) {
        let mut nrm = vec![[0.0f32; 3]; pos.len()];
        for t in tris {
            let n = cross(
                sub(pos[t[1] as usize], pos[t[0] as usize]),
                sub(pos[t[2] as usize], pos[t[0] as usize]),
            );
            for &i in t {
                for k in 0..3 {
                    nrm[i as usize][k] += n[k];
                }
            }
        }
        let pr: Vec<V> = pos.iter().map(|&p| cam.proj(p)).collect();
        let key = norm([0.5, 0.6, 0.65]);
        let fill = norm([-0.6, 0.1, 0.5]);
        let eye = [-cam.fwd[0], -cam.fwd[1], -cam.fwd[2]];
        for t in tris {
            let (i0, i1, i2) = (t[0] as usize, t[1] as usize, t[2] as usize);
            let (p0, p1, p2) = (pr[i0], pr[i1], pr[i2]);
            let area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]);
            if area.abs() < 1e-9 {
                continue;
            }
            let x0 = p0[0].min(p1[0]).min(p2[0]).floor().max(0.0) as isize;
            let x1 = (p0[0].max(p1[0]).max(p2[0]).ceil() as isize).min(self.w as isize - 1);
            let y0 = p0[1].min(p1[1]).min(p2[1]).floor().max(0.0) as isize;
            let y1 = (p0[1].max(p1[1]).max(p2[1]).ceil() as isize).min(self.h as isize - 1);
            for y in y0..=y1 {
                for x in x0..=x1 {
                    let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                    let w0 = ((p1[0] - px) * (p2[1] - py) - (p1[1] - py) * (p2[0] - px)) / area;
                    let w1 = ((p2[0] - px) * (p0[1] - py) - (p2[1] - py) * (p0[0] - px)) / area;
                    let w2 = 1.0 - w0 - w1;
                    if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                        continue;
                    }
                    let z = w0 * p0[2] + w1 * p1[2] + w2 * p2[2];
                    let idx = y as usize * self.w + x as usize;
                    if z >= self.z[idx] {
                        continue;
                    }
                    self.z[idx] = z;
                    let mut n = [0.0; 3];
                    let mut a = [0.0; 3];
                    for k in 0..3 {
                        n[k] = w0 * nrm[i0][k] + w1 * nrm[i1][k] + w2 * nrm[i2][k];
                        a[k] = w0 * col[i0][k] + w1 * col[i1][k] + w2 * col[i2][k];
                    }
                    let mut n = norm(n);
                    if dot(n, eye) < 0.0 {
                        n = [-n[0], -n[1], -n[2]];
                    }
                    let wrap = |l: V| ((dot(n, l) + 0.3) / 1.3).max(0.0);
                    let k = wrap(key);
                    let f = wrap(fill) * 0.3;
                    let h = norm([key[0] + eye[0], key[1] + eye[1], key[2] + eye[2]]);
                    let spec = dot(n, h).max(0.0).powf(30.0 + 600.0 * wet) * (0.05 + 1.2 * wet);
                    let sss: V = [1.0, 0.8, 0.72];
                    let mut c = [0.0; 3];
                    for ch in 0..3 {
                        c[ch] = a[ch] * (0.1 + 1.15 * k * sss[ch].powf(1.0 - k) + f) + spec;
                    }
                    self.rgb[idx] = c;
                }
            }
        }
    }
    /// A hair strand as a thin, tapered, depth-tested line; sub-pixel
    /// strands blend by coverage instead of filling whole pixels.
    fn strand(&mut self, cam: &Cam, pts: &[V], width_m: f32, col: V) {
        let wpx = width_m * cam.scale;
        let segs = pts.len().saturating_sub(1).max(1) as f32;
        for (k, s) in pts.windows(2).enumerate() {
            let (a, b) = (cam.proj(s[0]), cam.proj(s[1]));
            let len = ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt();
            let n = (len * 1.5).ceil().max(1.0) as usize;
            for i in 0..n {
                let t = i as f32 / n as f32;
                let along = (k as f32 + t) / segs;
                let w = wpx * (1.0 - 0.8 * along);
                let alpha = (w.min(1.0) * 0.85 / (len / n as f32).max(1.0)).min(0.9);
                let p = [
                    a[0] + (b[0] - a[0]) * t,
                    a[1] + (b[1] - a[1]) * t,
                    a[2] + (b[2] - a[2]) * t - 0.0005,
                ];
                let (x, y) = (p[0].round() as isize, p[1].round() as isize);
                if x < 0 || y < 0 || x >= self.w as isize || y >= self.h as isize {
                    continue;
                }
                let idx = y as usize * self.w + x as usize;
                if p[2] < self.z[idx] + 0.001 {
                    let c = &mut self.rgb[idx];
                    for a in 0..3 {
                        c[a] += (col[a] - c[a]) * alpha;
                    }
                }
            }
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let out = args
        .get(1)
        .cloned()
        .unwrap_or_else(|| "people_faces.png".into());
    let seed: u64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(107);
    let sculpt = !args.iter().any(|a| a == "--scan");
    let real_hair = !args.iter().any(|a| a == "--painted-hair");
    // `--classic-eyes`: the old flat per-vertex eyes, for before/after sheets.
    let classic_eyes = args.iter().any(|a| a == "--classic-eyes");
    if args.iter().any(|a| a == "--bodies") {
        bodies(&out, seed);
        return;
    }
    let exprs = [
        Expression::Neutral,
        Expression::Smile,
        Expression::BigSmile,
        Expression::Surprised,
        Expression::Sad,
        Expression::TalkAh,
    ];
    let cell = 420usize;
    let mut sheet = Canvas::new(cell * exprs.len(), cell * 6);
    for row in 0..6u64 {
        let mut r = PersonRecipe::random(seed + row);
        r.sex = if row < 3 { 0.0 } else { 1.0 };
        r.height_m = if row < 3 { 1.65 } else { 1.78 };
        let mut p = if sculpt {
            shapely_person(&r, 1.0)
        } else {
            Person::new(&r)
        }
        .expect("person");
        for (col, e) in exprs.iter().enumerate() {
            p.set_face(&e.muscles());
            let skin = p.animate(Motion::Idle, 0.0).expect("pose");
            let face = people_face(&p, &skin, [0.4, 1.6, 2.5]).expect("face rig");
            let mid = [
                (face.eyes[0].centre[0] + face.eyes[1].centre[0]) * 0.5,
                (face.eyes[0].centre[1] + face.eyes[1].centre[1]) * 0.5 - 0.035,
                face.eyes[0].centre[2],
            ];
            let (s, c) = 22f32.to_radians().sin_cos();
            let fwd = norm([-s, -0.05, -c]);
            let right = norm(cross(fwd, [0.0, 1.0, 0.0]));
            let cam = Cam {
                right,
                up: cross(right, fwd),
                fwd,
                target: mid,
                scale: cell as f32 / 0.24,
                cx: cell as f32 * 0.5,
                cy: cell as f32 * 0.5,
            };
            let mut cv = Canvas::new(cell, cell);
            let hair_strands = if real_hair { people_hair(&p, &skin, 40_000) } else { Vec::new() };
            let mut cols = p.vertex_colors();
            if real_hair {
                // Under real hair the scalp shows skin, darkened by the hair roots.
                // Only the real scalp (Persona's hairline) is tinted; ears, face
                // and neck that the painted cap covered go back to skin.
                let sk = p.skin_albedo();
                let base = &foreplay_people::basis::Basis::builtin().base;
                for ((c, r), b) in cols.iter_mut().zip(p.regions()).zip(base) {
                    if *r == Region::Hair {
                        let w = 0.5 * scalp_weight(Vec3::from(*b) * 100.0);
                        for k in 0..3 {
                            c[k] = sk[k] * (1.0 - w) + p.outfit.hair_color[k] * w;
                        }
                    }
                }
            }
            cv.mesh(&cam, &skin, &face.skin_triangles, &cols, 0.0);
            for g in &face.eyes {
                let gaze = [g.gaze.x, g.gaze.y, g.gaze.z];
                let ctr = [g.centre.x, g.centre.y, g.centre.z];
                // Sit the globe 0.7 mm inside the lid margin so the lids overlap it
                // cleanly (no torn sclera edge at the margin).
                let pos: Vec<V> = g.positions.iter().map(|v| {
                    let q = *v - (*v - g.centre).normalize_or(g.gaze) * 0.0007;
                    [q.x, q.y, q.z]
                }).collect();
                let tris: Vec<[u32; 3]> = g
                    .indices
                    .chunks_exact(3)
                    .map(|t| [t[0], t[1], t[2]])
                    .collect();
                if classic_eyes {
                    let up = [0.0f32, 1.0, 0.0];
                    let cols: Vec<V> = pos
                        .iter()
                        .map(|&q| {
                            let d = dot(norm(sub(q, ctr)), gaze).clamp(-1.0, 1.0);
                            let s = g.radius * d.acos();
                            if s < g.pupil_radius {
                                [0.01, 0.01, 0.012]
                            } else if s < g.iris_radius {
                                let t = (s - g.pupil_radius) / (g.iris_radius - g.pupil_radius);
                                let ring = if t > 0.85 { 0.45 } else { 1.0 };
                                face.iris.map(|v| v * ring * (0.8 + 0.5 * (1.0 - t)))
                            } else {
                                let corner = ((s - g.iris_radius) / (g.radius * 0.9)).clamp(0.0, 1.0);
                                let high = (dot(sub(q, ctr), up) / g.radius).clamp(-1.0, 1.0);
                                let shade = (1.0 - 0.45 * corner) * (1.0 - 0.35 * high.max(0.0));
                                [0.40 * shade, 0.37 * shade, 0.35 * shade]
                            }
                        })
                        .collect();
                    cv.mesh(&cam, &pos, &tris, &cols, 1.0);
                    continue;
                }
                // The shared procedural eye (foreplay-eyes), lit like the skin:
                // key, weak fill, dim studio ambient.
                let lights = [
                    SkinLight { dir: Vec3::new(0.5, 0.6, 0.65).normalize(), colour: Vec3::splat(1.15 * 3.14), soft: 1, shadow: None },
                    SkinLight { dir: Vec3::new(-0.6, 0.1, 0.5).normalize(), colour: Vec3::splat(0.3 * 3.14), soft: 1, shadow: None },
                ];
                let view = -Vec3::from(cam.fwd);
                let iris = iris_class(face.iris);
                let seed = (seed + row) as u32;
                let shade = |q: V| -> V {
                    let p = Vec3::from(q);
                    // Undo the 0.7 mm inset: shade on the true globe.
                    let p = g.centre + (p - g.centre).normalize_or(g.gaze) * g.radius;
                    let lids = eye_lid_distances(g, p);
                    let c = shade_eye_grown(g, p, view, &lids, &lights, |_| Vec3::splat(0.14), iris, seed);
                    [c.x, c.y, c.z]
                };
                cv.shaded_mesh(&cam, &pos, &tris, &shade);
            }
            let hair = brow_colour(Vec3::from(p.outfit.hair_color)).to_array();
            for (k, h) in face.hairs.iter().enumerate() {
                let pts: Vec<V> = h.points.iter().map(|v| [v.x, v.y, v.z]).collect();
                let col = if k < face.lash_count { [0.012, 0.009, 0.007] } else { hair };
                cv.strand(&cam, &pts, h.root_width, col);
            }
            let key = Vec3::new(0.5, 0.6, 0.65).normalize();
            let view = -Vec3::from(cam.fwd);
            for g in &hair_strands {
                let pts: Vec<V> = g.strand.points.iter().map(|v| [v.x, v.y, v.z]).collect();
                if pts.len() < 2 {
                    continue;
                }
                let m = pts.len() / 2;
                let t = (g.strand.points[m] - g.strand.points[m - 1]).normalize_or(Vec3::Y);
                let c = shade_hair(t, view, key, Vec3::splat(2.2), 1.0, g.colour) + g.colour * 0.35;
                cv.strand(&cam, &pts, g.strand.root_width.max(1.2e-4), [c.x, c.y, c.z]);
            }
            for y in 0..cell {
                for x in 0..cell {
                    sheet.rgb[(row as usize * cell + y) * sheet.w + col * cell + x] =
                        cv.rgb[y * cell + x];
                }
            }
        }
    }
    save(&sheet, &out);
}

/// Front and side views: scan-average bodies (top) and the same people
/// shaped toward the CC0 sculpt proportions (bottom).
fn bodies(out: &str, seed: u64) {
    let (cw, ch) = (300usize, 620usize);
    let n = 6usize;
    let mut sheet = Canvas::new(cw * n * 2, ch * 2);
    for i in 0..n as u64 {
        let mut r = PersonRecipe::random(seed + i);
        r.sex = if i < 3 { 0.0 } else { 1.0 };
        r.height_m = if i < 3 { 1.65 } else { 1.78 };
        let bmi = [21.0, 24.0, 28.0][i as usize % 3];
        r.mass_kg = Some(bmi * r.height_m * r.height_m);
        r.body_fat = if i < 3 {
            0.2 + (bmi - 18.5) * 0.013
        } else {
            0.1 + (bmi - 18.5) * 0.012
        };
        for (row, shapely) in [false, true].into_iter().enumerate() {
            let p = if shapely {
                shapely_person(&r, 1.0)
            } else {
                persona_person(&r)
            }
            .expect("person");
            let skin = p.animate(Motion::Idle, 0.0).expect("pose");
            let tris: Vec<[u32; 3]> = p.triangles().to_vec();
            let (lo, hi) = skin
                .iter()
                .fold((f32::MAX, f32::MIN), |a, v| (a.0.min(v[1]), a.1.max(v[1])));
            for (view, ang) in [0f32, 90.0].into_iter().enumerate() {
                let (s, c) = ang.to_radians().sin_cos();
                let fwd = norm([-s, 0.0, -c]);
                let right = norm(cross(fwd, [0.0, 1.0, 0.0]));
                let cam = Cam {
                    right,
                    up: [0.0, 1.0, 0.0],
                    fwd,
                    target: [0.0, (lo + hi) * 0.5, 0.0],
                    scale: ch as f32 / 2.0,
                    cx: cw as f32 * 0.5,
                    cy: ch as f32 * 0.5,
                };
                let mut cv = Canvas::new(cw, ch);
                cv.mesh(&cam, &skin, &tris, &p.vertex_colors(), 0.0);
                let x0 = (i as usize * 2 + view) * cw;
                for y in 0..ch {
                    for x in 0..cw {
                        sheet.rgb[(row * ch + y) * sheet.w + x0 + x] = cv.rgb[y * cw + x];
                    }
                }
            }
            if shapely {
                println!("person {i}: bmi {bmi} mass {:.1} kg", p.mass_kg);
            }
        }
    }
    save(&sheet, out);
}

fn save(sheet: &Canvas, out: &str) {
    let mut img = image::RgbImage::new(sheet.w as u32, sheet.h as u32);
    for (i, c) in sheet.rgb.iter().enumerate() {
        let f = |v: f32| {
            ((v.max(0.0) / (1.0 + v.max(0.0) * 0.15)).powf(1.0 / 2.2) * 255.0).min(255.0) as u8
        };
        img.put_pixel(
            (i % sheet.w) as u32,
            (i / sheet.w) as u32,
            image::Rgb([f(c[0]), f(c[1]), f(c[2])]),
        );
    }
    img.save(out).expect("save");
    println!("wrote {out}");
}
