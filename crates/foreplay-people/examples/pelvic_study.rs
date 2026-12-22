// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Close-up proof sheet for the adult external pelvic anatomy layer, on the
//! CPU (no GPU, no texture). Front, three-quarter and side views of the same
//! woman and man, with the painted outfit turned to bare skin tones.
//!
//! `cargo run --release -p foreplay-people --example pelvic_study -- OUT_DIR`

use foreplay_people::{Hair, Motion, Person, PersonRecipe, Sleeves};

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn norm(a: [f32; 3]) -> [f32; 3] {
    let l = dot(a, a).sqrt().max(1e-12);
    [a[0] / l, a[1] / l, a[2] / l]
}
fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

struct Cam {
    right: [f32; 3],
    up: [f32; 3],
    fwd: [f32; 3],
}

fn cam(azimuth_deg: f32, elev_deg: f32) -> Cam {
    let (s, c) = azimuth_deg.to_radians().sin_cos();
    let (se, ce) = elev_deg.to_radians().sin_cos();
    let pos = [s * ce, se, c * ce];
    let fwd = [-pos[0], -pos[1], -pos[2]];
    let right = norm(cross(fwd, [0.0, 1.0, 0.0]));
    let up = cross(right, fwd);
    Cam { right, up, fwd }
}

struct Canvas {
    w: usize,
    h: usize,
    z: Vec<f32>,
    rgb: Vec<[f32; 3]>,
}

impl Canvas {
    fn new(w: usize, h: usize) -> Self {
        let mut rgb = vec![[0.0; 3]; w * h];
        for y in 0..h {
            let t = y as f32 / h as f32;
            for x in 0..w {
                rgb[y * w + x] = [0.17 - 0.07 * t, 0.18 - 0.07 * t, 0.21 - 0.07 * t];
            }
        }
        Canvas {
            w,
            h,
            z: vec![f32::INFINITY; w * h],
            rgb,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw(
        &mut self,
        pos: &[[f32; 3]],
        tris: &[[u32; 3]],
        c: &Cam,
        target: [f32; 3],
        origin: [f32; 2],
        scale: f32,
        colors: &[[f32; 3]],
    ) {
        let mut nrm = vec![[0.0f32; 3]; pos.len()];
        for t in tris {
            let (a, b, cc) = (pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]);
            let n = cross(sub(b, a), sub(cc, a));
            for &i in t {
                for k in 0..3 {
                    nrm[i as usize][k] += n[k];
                }
            }
        }
        let proj: Vec<[f32; 3]> = pos
            .iter()
            .map(|p| {
                let d = sub(*p, target);
                [
                    origin[0] + dot(d, c.right) * scale,
                    origin[1] - dot(d, c.up) * scale,
                    dot(d, c.fwd),
                ]
            })
            .collect();
        let key = norm([0.45, 0.65, 0.6]);
        let fill = norm([-0.6, 0.2, 0.5]);
        let eye = [-c.fwd[0], -c.fwd[1], -c.fwd[2]];
        let (w, h) = (self.w, self.h);
        for t in tris {
            let (i0, i1, i2) = (t[0] as usize, t[1] as usize, t[2] as usize);
            let (p0, p1, p2) = (proj[i0], proj[i1], proj[i2]);
            let area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]);
            if area.abs() < 1e-9 {
                continue;
            }
            let minx = p0[0].min(p1[0]).min(p2[0]).floor().max(0.0) as isize;
            let maxx = (p0[0].max(p1[0]).max(p2[0]).ceil() as isize).min(w as isize - 1);
            let miny = p0[1].min(p1[1]).min(p2[1]).floor().max(0.0) as isize;
            let maxy = (p0[1].max(p1[1]).max(p2[1]).ceil() as isize).min(h as isize - 1);
            for y in miny..=maxy {
                for x in minx..=maxx {
                    let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                    let w0 = ((p1[0] - px) * (p2[1] - py) - (p1[1] - py) * (p2[0] - px)) / area;
                    let w1 = ((p2[0] - px) * (p0[1] - py) - (p2[1] - py) * (p0[0] - px)) / area;
                    let w2 = 1.0 - w0 - w1;
                    if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                        continue;
                    }
                    let z = w0 * p0[2] + w1 * p1[2] + w2 * p2[2];
                    let idx = y as usize * w + x as usize;
                    if z >= self.z[idx] {
                        continue;
                    }
                    self.z[idx] = z;
                    let mut n = [0.0; 3];
                    for k in 0..3 {
                        n[k] = w0 * nrm[i0][k] + w1 * nrm[i1][k] + w2 * nrm[i2][k];
                    }
                    let mut albedo = [0.0f32; 3];
                    for k in 0..3 {
                        albedo[k] = w0 * colors[i0][k] + w1 * colors[i1][k] + w2 * colors[i2][k];
                    }
                    let mut n = norm(n);
                    if dot(n, eye) < 0.0 {
                        n = [-n[0], -n[1], -n[2]];
                    }
                    let wrap = |l: [f32; 3]| ((dot(n, l) + 0.35) / 1.35).max(0.0);
                    let k = wrap(key);
                    let f = wrap(fill) * 0.35;
                    let hv = norm([key[0] + eye[0], key[1] + eye[1], key[2] + eye[2]]);
                    let spec = dot(n, hv).max(0.0).powf(40.0) * 0.06;
                    let rim = (1.0 - dot(n, eye).max(0.0)).powf(4.0) * 0.12;
                    let sss: [f32; 3] = [1.0, 0.82, 0.75];
                    let mut col = [0.0; 3];
                    for ch in 0..3 {
                        col[ch] = albedo[ch] * (0.12 + 1.1 * k * sss[ch].powf(1.0 - k) + f)
                            + spec
                            + rim * albedo[ch];
                    }
                    self.rgb[idx] = col;
                }
            }
        }
    }

    fn save(&self, path: &std::path::Path) {
        let mut img = image::RgbImage::new(self.w as u32, self.h as u32);
        for (i, c) in self.rgb.iter().enumerate() {
            let f = |v: f32| {
                ((v.max(0.0) / (1.0 + v.max(0.0) * 0.15)).powf(1.0 / 2.2) * 255.0).min(255.0) as u8
            };
            img.put_pixel(
                (i % self.w) as u32,
                (i / self.w) as u32,
                image::Rgb([f(c[0]), f(c[1]), f(c[2])]),
            );
        }
        img.save(path).expect("save png");
        println!("wrote {}", path.display());
    }
}

fn nude(p: &mut Person) {
    let skin = p.skin_albedo();
    let mut o = p.outfit.clone();
    o.top = skin;
    o.bottom = skin;
    o.shoes = skin;
    o.hair_color = [0.05, 0.035, 0.025];
    o.hair = Hair::Shaved;
    o.sleeves = Sleeves::Short;
    o.barefoot = true;
    p.set_outfit(o);
    p.real_hands = false;
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let out = std::path::PathBuf::from(args.get(1).cloned().unwrap_or_else(|| "pelvic-out".into()));
    std::fs::create_dir_all(&out).expect("out dir");
    let people: Vec<(&str, PersonRecipe)> = vec![
        ("woman", PersonRecipe::woman(12, 1.66, 60.0)),
        ("man", PersonRecipe::man(12, 1.78, 78.0)),
    ];
    let (cell_w, cell_h) = (520usize, 620usize);
    let views = [("front", 0.0f32), ("three_quarter", 32.0), ("side", 90.0)];
    for (name, recipe) in people {
        let mut p = Person::new(&recipe).unwrap();
        nude(&mut p);
        let skin = p.animate(Motion::Idle, 0.0).unwrap();
        let mesh = p.mesh(&skin);
        let all_tris: Vec<[u32; 3]> = mesh
            .indices
            .chunks_exact(3)
            .map(|t| [t[0], t[1], t[2]])
            .collect();
        let hgt = p.rest_height();
        let clip = |t: &[u32; 3]| -> bool {
            let mut c = [0.0f32; 3];
            for &i in t {
                for k in 0..3 {
                    c[k] += mesh.positions[i as usize][k] / 3.0;
                }
            }
            c[0].abs() < 0.10 && c[1] > 0.38 * hgt && c[1] < 0.62 * hgt
        };
        let tris: Vec<[u32; 3]> = all_tris.iter().filter(|t| clip(t)).copied().collect();
        let g = &p.pelvic;
        let (mut lo, mut hi) = (f32::MAX, f32::MIN);
        for q in &g.rest_positions {
            lo = lo.min(q[1]);
            hi = hi.max(q[1]);
        }
        let target = [0.0, 0.5 * (lo + hi), 0.07];
        for (vname, az) in views {
            let mut cv = Canvas::new(cell_w, cell_h);
            let c = cam(az, 2.0);
            cv.draw(
                &mesh.positions,
                &tris,
                &c,
                target,
                [cell_w as f32 * 0.5, cell_h as f32 * 0.51],
                3300.0,
                &mesh.colors,
            );
            cv.save(&out.join(format!("{name}_{vname}.png")));
        }
        if name == "woman" {
            // Tighter view of the vulva itself.
            let mut cv = Canvas::new(cell_w, cell_h);
            let c = cam(0.0, 2.0);
            let tgt = [0.0, 0.5 * (lo + hi) - 0.011, 0.09];
            cv.draw(
                &mesh.positions,
                &tris,
                &c,
                tgt,
                [cell_w as f32 * 0.5, cell_h as f32 * 0.5],
                6900.0,
                &mesh.colors,
            );
            cv.save(&out.join("woman_vulva_closeup.png"));
            let mut base = p.clone();
            base.real_genitalia = false;
            let bm = base.mesh(&skin);
            let btris: Vec<[u32; 3]> = bm
                .indices
                .chunks_exact(3)
                .map(|t| [t[0], t[1], t[2]])
                .filter(|t| {
                    let mut ctr = [0.0f32; 3];
                    for &i in t {
                        for k in 0..3 {
                            ctr[k] += bm.positions[i as usize][k] / 3.0;
                        }
                    }
                    ctr[0].abs() < 0.10 && ctr[1] > 0.38 * hgt && ctr[1] < 0.62 * hgt
                })
                .collect();
            let mut cvb = Canvas::new(cell_w, cell_h);
            cvb.draw(
                &bm.positions,
                &btris,
                &c,
                tgt,
                [cell_w as f32 * 0.5, cell_h as f32 * 0.5],
                6900.0,
                &bm.colors,
            );
            cvb.save(&out.join("woman_vulva_base.png"));
            let mut cvl = Canvas::new(cell_w, cell_h);
            let lc: Vec<[f32; 3]> = (0..g.vertex_count())
                .map(|i| {
                    let t = g.tint(i);
                    let a = p.skin_albedo();
                    [a[0] * t[0], a[1] * t[1], a[2] * t[2]]
                })
                .collect();
            let (lp, _) = g.place(&skin);
            cvl.draw(
                &lp,
                &g.triangles,
                &c,
                tgt,
                [cell_w as f32 * 0.5, cell_h as f32 * 0.5],
                6900.0,
                &lc,
            );
            cvl.save(&out.join("woman_vulva_layer.png"));
            let mut cvz = Canvas::new(cell_w, cell_h);
            let tz = [0.0, tgt[1] - 0.002, 0.08];
            cvz.draw(
                &mesh.positions,
                &tris,
                &c,
                tz,
                [cell_w as f32 * 0.5, cell_h as f32 * 0.5],
                13500.0,
                &mesh.colors,
            );
            cvz.save(&out.join("woman_vulva_zoom.png"));
        }
    }
}
