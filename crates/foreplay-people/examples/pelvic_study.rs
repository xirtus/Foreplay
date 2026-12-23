// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Close-up proof sheet for the adult external pelvic anatomy layer, on the
//! CPU (no GPU, no texture). Front, three-quarter and side views of the same
//! woman and man, with the painted outfit turned to bare skin tones.
//!
//! Rendered at 2x supersampling with a depth-based contact darkening pass,
//! so the folds read instead of being washed out by flat fill light. The
//! geometry is the real `Person::mesh` output (layer on); only the camera,
//! lighting and background are the proof's own.
//!
//! `cargo run --release -p foreplay-people --example pelvic_study -- OUT_DIR`

use foreplay_people::{Hair, Motion, PelvicState, Person, PersonRecipe, Sleeves};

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

fn smooth_normals(pos: &[[f32; 3]], tris: &[[u32; 3]]) -> Vec<[f32; 3]> {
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
    for n in &mut nrm {
        *n = norm(*n);
    }
    // Some meshes keep position-duplicate vertices at seams; give the copies
    // the same normal so the proof does not show seam facets.
    let key = |p: [f32; 3]| -> (i64, i64, i64) {
        (
            (p[0] * 20000.0).round() as i64,
            (p[1] * 20000.0).round() as i64,
            (p[2] * 20000.0).round() as i64,
        )
    };
    let mut order: Vec<usize> = (0..pos.len()).collect();
    order.sort_by_key(|&i| key(pos[i]));
    let mut a = 0;
    while a < order.len() {
        let mut b = a + 1;
        while b < order.len() && key(pos[order[b]]) == key(pos[order[a]]) {
            b += 1;
        }
        if b - a > 1 {
            let mut sum = [0.0f32; 3];
            for &i in &order[a..b] {
                for k in 0..3 {
                    sum[k] += nrm[i][k];
                }
            }
            let n = norm(sum);
            for &i in &order[a..b] {
                nrm[i] = n;
            }
        }
        a = b;
    }
    nrm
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
        normals: Option<&[[f32; 3]]>,
        focus: Option<&[f32]>,
    ) {
        // Normals are accumulated over the WHOLE mesh before any view
        // clipping; otherwise the cut rim would lose triangle contributions
        // and show faceted shading inside the crop.
        let nrm: Vec<[f32; 3]> = match normals {
            Some(n) => n.to_vec(),
            None => smooth_normals(pos, tris),
        };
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
                    // A directional clay-style key + weak fill + ambient.
                    // Less wrap than the first proof: the shape's slopes have
                    // to cast readable value breaks on a soft surface.
                    // Broad body skin gets a soft wrap light (its own large
                    // triangles must not read as facets); the layer gets the
                    // sharper directional key so its folds are defined.
                    let m = match focus {
                        Some(f) => w0 * f[i0] + w1 * f[i1] + w2 * f[i2],
                        None => 1.0,
                    };
                    let k_soft = ((dot(n, key) + 0.55) / 1.55).clamp(0.0, 1.0).powf(0.95);
                    let k_sharp = dot(n, key).max(0.0).powf(1.15);
                    let k = k_soft * (1.0 - m) + k_sharp * m;
                    let f = dot(n, fill).max(0.0) * 0.28 * m + 0.25 * (1.0 - m);
                    let hv = norm([key[0] + eye[0], key[1] + eye[1], key[2] + eye[2]]);
                    let spec = dot(n, hv).max(0.0).powf(70.0) * 0.12;
                    let rim = (1.0 - dot(n, eye).max(0.0)).powf(5.0) * 0.10;
                    let sss: [f32; 3] = [1.0, 0.84, 0.76];
                    let mut col = [0.0; 3];
                    for ch in 0..3 {
                        col[ch] =
                            albedo[ch] * (0.11 + 0.92 * k * sss[ch] + f) + spec + rim * albedo[ch];
                    }
                    self.rgb[idx] = col;
                }
            }
        }
    }

    /// Cheap contact darkening: pixels that sit behind nearer neighbouring
    /// depths (concavities) lose a little light. It is a depth-buffer cue, not
    /// a screen-space fake of the relief; flat areas are unaffected.
    fn apply_contact_ao(&mut self, radius: usize) {
        let (w, h) = (self.w, self.h);
        let src = self.z.clone();
        let mut occ = vec![0.0f32; w * h];
        for y in radius..h.saturating_sub(radius) {
            for x in radius..w.saturating_sub(radius) {
                let i = y * w + x;
                if !src[i].is_finite() {
                    continue;
                }
                let zo = src[i];
                let mut sum = 0.0f32;
                let r = radius as isize;
                for &(dx, dy) in &[
                    (r, 0),
                    (-r, 0),
                    (0, r),
                    (0, -r),
                    (r, r),
                    (-r, r),
                    (r, -r),
                    (-r, -r),
                ] {
                    let j = (y as isize + dy) as usize * w + (x as isize + dx) as usize;
                    let dz = zo - src[j];
                    if dz.is_finite() && dz > 0.0012 && dz < 0.03 {
                        sum += (1.0 - dz / 0.03).max(0.0);
                    }
                }
                occ[i] = (sum / 8.0).min(1.0);
            }
        }
        for (c, o) in self.rgb.iter_mut().zip(&occ) {
            let k = 1.0 - 0.55 * o;
            *c = [c[0] * k, c[1] * k, c[2] * k];
        }
    }

    /// Box-filter down by `ss` (the supersampling factor) and tone-map.
    fn save_aa(&self, path: &std::path::Path, ss: usize) {
        let (ow, oh) = (self.w / ss, self.h / ss);
        let mut img = image::RgbImage::new(ow as u32, oh as u32);
        let f = |v: f32| {
            ((v.max(0.0) / (1.0 + v.max(0.0) * 0.15)).powf(1.0 / 2.2) * 255.0).min(255.0) as u8
        };
        for y in 0..oh {
            for x in 0..ow {
                let mut acc = [0.0f32; 3];
                for dy in 0..ss {
                    for dx in 0..ss {
                        let i = (y * ss + dy) * self.w + x * ss + dx;
                        for k in 0..3 {
                            acc[k] += self.rgb[i][k];
                        }
                    }
                }
                let n = (ss * ss) as f32;
                img.put_pixel(
                    x as u32,
                    y as u32,
                    image::Rgb([f(acc[0] / n), f(acc[1] / n), f(acc[2] / n)]),
                );
            }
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

#[allow(clippy::too_many_arguments)]
fn shot(
    path: &std::path::Path,
    pos: &[[f32; 3]],
    tris: &[[u32; 3]],
    colors: &[[f32; 3]],
    az: f32,
    elev: f32,
    tgt: [f32; 3],
    scale: f32,
    w: usize,
    h: usize,
    ss: usize,
    ao: usize,
    normals: Option<&[[f32; 3]]>,
    focus: Option<&[f32]>,
) {
    let mut cv = Canvas::new(w, h);
    let c = cam(az, elev);
    cv.draw(
        pos,
        tris,
        &c,
        tgt,
        [w as f32 * 0.5, h as f32 * 0.5],
        scale,
        colors,
        normals,
        focus,
    );
    if ao > 0 {
        cv.apply_contact_ao(ao);
    }
    cv.save_aa(path, ss);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let out = std::path::PathBuf::from(args.get(1).cloned().unwrap_or_else(|| "pelvic-out".into()));
    std::fs::create_dir_all(&out).expect("out dir");
    let people: Vec<(&str, PersonRecipe)> = vec![
        ("woman", PersonRecipe::woman(12, 1.66, 60.0)),
        ("man", PersonRecipe::man(12, 1.78, 78.0)),
    ];
    // 2x supersampling; the saved sheets are 1200 x 1400 px per view.
    const SS: usize = 2;
    const AO_R: usize = 4;
    let (cell_w, cell_h) = (1200usize * SS, 1400usize * SS);
    let zf = cell_w as f32 / 520.0; // same framing as the first proof sheet
    let views = [
        ("front", 0.0f32, 2.0f32),
        ("three_quarter", 32.0, 2.0),
        ("side", 90.0, 2.0),
    ];
    for (name, recipe) in people {
        let mut p = Person::new(&recipe).unwrap();
        nude(&mut p);
        let skin = p.animate(Motion::Idle, 0.0).unwrap();
        let g = &p.pelvic;
        // Draw the WELDED skin (not the UV-seam-split render mesh) so the
        // proof's smooth normals are not broken at texture seams, then append
        // the layer's own vertices with their anchor colours.
        let base_positions = skin.clone();
        let base_colors = p.vertex_colors();
        let base_tris: Vec<[u32; 3]> = p.triangles().to_vec();
        let (gp, _) = g.place(&skin);
        let n_layer = g.vertex_count();
        let mut layer_colors = Vec::with_capacity(n_layer);
        for i in 0..n_layer {
            let a = g.anchor_vertex(i) as usize;
            let t = g.tint(i);
            layer_colors.push([0, 1, 2].map(|k| base_colors[a][k] * t[k]));
        }
        let mut positions = base_positions.clone();
        positions.extend_from_slice(&gp);
        let mut colors = base_colors.clone();
        colors.extend_from_slice(&layer_colors);
        // Same aperture cut as Person::mesh: hide the body triangles under
        // the introitus so the proof shows the real through-hole.
        let cut: std::collections::HashSet<u32> =
            p.pelvic.aperture_triangles.iter().copied().collect();
        let base_visible: Vec<[u32; 3]> = base_tris
            .iter()
            .enumerate()
            .filter(|(i, _)| !cut.contains(&(*i as u32)))
            .map(|(_, t)| *t)
            .collect();
        let mut tris: Vec<[u32; 3]> = base_visible.clone();
        for t in &g.triangles {
            tris.push([
                t[0] + skin.len() as u32,
                t[1] + skin.len() as u32,
                t[2] + skin.len() as u32,
            ]);
        }
        let hgt = p.rest_height();
        let clip_on = |pos: &[[f32; 3]], t: &[u32; 3]| -> bool {
            let mut c = [0.0f32; 3];
            for &i in t {
                for k in 0..3 {
                    c[k] += pos[i as usize][k] / 3.0;
                }
            }
            c[0].abs() < 0.10 && c[1] > 0.38 * hgt && c[1] < 0.62 * hgt
        };
        let all_tris = tris.clone();
        let all_normals = smooth_normals(&positions, &all_tris);
        let tris: Vec<[u32; 3]> = tris
            .iter()
            .filter(|t| clip_on(&positions, t))
            .copied()
            .collect();
        let base_normals = smooth_normals(&base_positions, &base_tris);
        let (mut lo, mut hi) = (f32::MAX, f32::MIN);
        for q in &g.rest_positions {
            lo = lo.min(q[1]);
            hi = hi.max(q[1]);
        }
        let target = [0.0, 0.5 * (lo + hi), 0.07];
        for (vname, az, el) in views {
            shot(
                &out.join(format!("{name}_{vname}.png")),
                &positions,
                &tris,
                &colors,
                az,
                el,
                target,
                3300.0 * zf,
                cell_w,
                cell_h,
                SS,
                AO_R,
                Some(&all_normals),
                None,
            );
        }
        if name == "woman" {
            // Tighter view of the vulva itself.
            let c_az = 0.0f32;
            let c_el = 2.0f32;
            let tgt = [0.0, 0.5 * (lo + hi) - 0.011, 0.09];
            shot(
                &out.join("woman_vulva_closeup.png"),
                &positions,
                &tris,
                &colors,
                c_az,
                c_el,
                tgt,
                6900.0 * zf,
                cell_w,
                cell_h,
                SS,
                AO_R,
                Some(&all_normals),
                None,
            );
            let btris: Vec<[u32; 3]> = base_tris
                .iter()
                .filter(|t| clip_on(&base_positions, t))
                .copied()
                .collect();
            shot(
                &out.join("woman_vulva_base.png"),
                &base_positions,
                &btris,
                &base_colors,
                c_az,
                c_el,
                tgt,
                6900.0 * zf,
                cell_w,
                cell_h,
                SS,
                AO_R,
                Some(&base_normals),
                None,
            );
            shot(
                &out.join("woman_vulva_layer.png"),
                &gp,
                &g.triangles,
                &layer_colors,
                c_az,
                c_el,
                tgt,
                6900.0 * zf,
                cell_w,
                cell_h,
                SS,
                AO_R,
                None,
                None,
            );
            let tz = [0.0, tgt[1] - 0.002, 0.08];
            shot(
                &out.join("woman_vulva_zoom.png"),
                &positions,
                &tris,
                &colors,
                c_az,
                c_el,
                tz,
                13500.0 * zf,
                cell_w,
                cell_h,
                SS,
                AO_R,
                Some(&all_normals),
                None,
            );
            // Under view: the same layer seen from below the cleft.
            shot(
                &out.join("woman_vulva_under.png"),
                &positions,
                &tris,
                &colors,
                24.0,
                -32.0,
                tgt,
                6900.0 * zf,
                cell_w,
                cell_h,
                SS,
                AO_R,
                Some(&all_normals),
                None,
            );
            // Opened state: rebuild a fresh person's visible layer with
            // labial spread + vestibule open, same cameras. Neutral above is
            // the closed state (the state fields default to zero).
            let st = PelvicState {
                labial_spread: 1.0,
                vestibule_open: 1.0,
                ..Default::default()
            };
            let mut q = Person::new(&recipe).unwrap();
            nude(&mut q);
            q.set_pelvic_state(st);
            let skin_q = q.animate(Motion::Idle, 0.0).unwrap();
            let gq = &q.pelvic;
            let (gp_q, _) = gq.place(&skin_q);
            let bcol_q = q.vertex_colors();
            let mut lcol_q = Vec::with_capacity(gq.vertex_count());
            for i in 0..gq.vertex_count() {
                let a = gq.anchor_vertex(i) as usize;
                let t = gq.tint(i);
                lcol_q.push([0, 1, 2].map(|k| bcol_q[a][k] * t[k]));
            }
            let mut pos_q = skin_q.clone();
            pos_q.extend_from_slice(&gp_q);
            let mut col_q = bcol_q.clone();
            col_q.extend_from_slice(&lcol_q);
            let mut tri_q: Vec<[u32; 3]> = base_visible.clone();
            for t in &gq.triangles {
                tri_q.push([
                    t[0] + skin_q.len() as u32,
                    t[1] + skin_q.len() as u32,
                    t[2] + skin_q.len() as u32,
                ]);
            }
            let normals_q = smooth_normals(&pos_q, &tri_q);
            let tris_q: Vec<[u32; 3]> = tri_q
                .iter()
                .filter(|t| clip_on(&pos_q, t))
                .copied()
                .collect();
            shot(
                &out.join("woman_vulva_open_closeup.png"),
                &pos_q,
                &tris_q,
                &col_q,
                c_az,
                c_el,
                tgt,
                6900.0 * zf,
                cell_w,
                cell_h,
                SS,
                AO_R,
                Some(&normals_q),
                None,
            );
            shot(
                &out.join("woman_vulva_open_three_quarter.png"),
                &pos_q,
                &tris_q,
                &col_q,
                32.0,
                2.0,
                tgt,
                6900.0 * zf,
                cell_w,
                cell_h,
                SS,
                AO_R,
                Some(&normals_q),
                None,
            );
        }
        if name == "man" {
            // Three-quarter side closeup: shaft profile, corona, scrotal folds.
            let mid = [0.0, 0.5 * (lo + hi), 0.06];
            shot(
                &out.join("man_side_closeup.png"),
                &positions,
                &tris,
                &colors,
                90.0,
                2.0,
                mid,
                6900.0 * zf,
                cell_w,
                cell_h,
                SS,
                AO_R,
                Some(&all_normals),
                None,
            );
            // Underside: the meatus slit at the glans tip and the scrotum.
            let under = [0.0, lo + 0.030, 0.10];
            shot(
                &out.join("man_underside.png"),
                &positions,
                &tris,
                &colors,
                15.0,
                -46.0,
                under,
                10000.0 * zf,
                cell_w,
                cell_h,
                SS,
                AO_R,
                Some(&all_normals),
                None,
            );
            // Tight glans/meatus closeup from below-front.
            shot(
                &out.join("man_glans_closeup.png"),
                &positions,
                &tris,
                &colors,
                25.0,
                -30.0,
                under,
                13500.0 * zf,
                cell_w,
                cell_h,
                SS,
                AO_R,
                Some(&all_normals),
                None,
            );
        }
    }
}
