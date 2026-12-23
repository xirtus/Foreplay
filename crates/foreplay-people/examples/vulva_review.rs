// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Vulva snapshot review (pass-14 visual audit): matched-view renders and
//! built-mesh measurements of the accepted external pelvic layer.
//!
//! Same CPU rasteriser and light rig as `pelvic_study` (the source of the
//! p12 gallery), but the cameras here are the review set: the reference
//! pelvis framing (0.56 m), a 0.06 H six-per-cent tight view from the front,
//! three-quarter, pure lateral and underside, the open/spread state, an
//! extreme clitoral zoom and a posterior perineum view.
//!
//! `cargo run --release -p foreplay-people --example vulva_review -- OUT_DIR`
//!
//! Prints the numerical review table to stdout (glass/box residuals, row
//! peaks, boundary loops, aperture extents, hood normal census).

use foreplay_anatomy::pose::bone_index;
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
    flat: bool,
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
            flat: std::env::var_os("VR_FLAT").is_some(),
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
        normals: &[[f32; 3]],
    ) {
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
                    if self.flat {
                        let fn_ = norm(cross(sub(pos[i1], pos[i0]), sub(pos[i2], pos[i0])));
                        n = fn_;
                    } else {
                        for k in 0..3 {
                            n[k] = w0 * normals[i0][k] + w1 * normals[i1][k] + w2 * normals[i2][k];
                        }
                    }
                    let mut albedo = [0.0f32; 3];
                    for k in 0..3 {
                        albedo[k] = w0 * colors[i0][k] + w1 * colors[i1][k] + w2 * colors[i2][k];
                    }
                    let mut n = norm(n);
                    if dot(n, eye) < 0.0 {
                        n = [-n[0], -n[1], -n[2]];
                    }
                    let k_soft = ((dot(n, key) + 0.55) / 1.55).clamp(0.0, 1.0).powf(0.95);
                    let k_sharp = (dot(n, key).max(0.0) * 1.0).powf(1.15);
                    // The layer gets the sharper key; the body keeps the
                    // soft wrap. Both are the pelvic_study light model.
                    let k = k_sharp;
                    let f = dot(n, fill).max(0.0) * 0.28;
                    let _ = k_soft;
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

struct Scene {
    pos: Vec<[f32; 3]>,
    tris: Vec<[u32; 3]>,
    colors: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    h: f32,
    y_pubis: f32,
    z_pubis: f32,
    y_min: f32,
    y_max: f32,
    x_half: f32,
}

#[allow(clippy::too_many_arguments)]
fn shot(
    path: &std::path::Path,
    pos: &[[f32; 3]],
    tris: &[[u32; 3]],
    colors: &[[f32; 3]],
    normals: &[[f32; 3]],
    az: f32,
    elev: f32,
    tgt: [f32; 3],
    span_m: f32,
    w: usize,
    h: usize,
    ss: usize,
    ao: usize,
) {
    if let Ok(f) = std::env::var("VR_SHOT") {
        if !path.to_string_lossy().contains(&f) {
            return;
        }
    }
    let mut cv = Canvas::new(w * ss, h * ss);
    let c = cam(az, elev);
    let scale = (h * ss) as f32 / span_m;
    cv.draw(
        pos,
        tris,
        &c,
        tgt,
        [(w * ss) as f32 * 0.5, (h * ss) as f32 * 0.5],
        scale,
        colors,
        normals,
    );
    if ao > 0 && std::env::var_os("VR_NO_AO").is_none() {
        cv.apply_contact_ao(ao * ss);
    }
    cv.save_aa(path, ss);
}

fn build(p: &mut Person) -> Scene {
    let skin = p.animate(Motion::Idle, 0.0).unwrap();
    let g = &p.pelvic;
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
    // Dense skin-bed patch (same owned triangles Person::mesh appends): its
    // coarse host triangles are hidden, its own triangles follow the layer's
    // component. Positions are placed from the same posed skin as the body.
    let bed = p.skin_bed.as_ref();
    let bed_placed = bed.map(|b| {
        let (bp, _) = b.place(&skin);
        let (cx, cy, rx, ry) = g.aperture_ellipse(p.rest_height());
        let bh = b.aperture_hidden(cx, cy, rx, ry);
        (bp, bh)
    });
    let mut positions = base_positions.clone();
    let mut colors = base_colors.clone();
    if let (Some(b), Some((bp, _))) = (bed, bed_placed.as_ref()) {
        positions.extend_from_slice(bp);
        let red = std::env::var_os("VR_BED_RED").is_some();
        for i in 0..bp.len() {
            colors.push(if red {
                [0.85, 0.18, 0.12]
            } else {
                base_colors[b.anchor_vertex(i) as usize]
            });
        }
    }
    // Posterior/underside perineum bed: external anus + raphe (same append
    // convention as Person::mesh). Skin-toned: colour anchored on the host.
    let pbed = p.perineum_bed.as_ref();
    let pbed_placed = pbed.map(|b| b.place(&skin).0);
    let perineum_first = positions.len() as u32;
    if let (Some(b), Some(pp)) = (pbed, pbed_placed.as_ref()) {
        positions.extend_from_slice(pp);
        let red = std::env::var_os("VR_PBED_RED").is_some();
        let ac = b.anus_center();
        for i in 0..pp.len() {
            if red {
                colors.push([0.15, 0.55, 0.85]);
            } else {
                let mut c = base_colors[b.anchor_vertex(i) as usize];
                let dx = pp[i][0] - ac[0];
                let dz = pp[i][2] - ac[2];
                let r = (dx * dx + dz * dz).sqrt();
                let ao = if r < 0.0055 {
                    let t = ((r - 0.0015) / (0.0055 - 0.0015)).clamp(0.0, 1.0);
                    let s = t * t * (3.0 - 2.0 * t);
                    0.18 + 0.82 * s
                } else {
                    1.0
                };
                for k in 0..3 {
                    c[k] *= ao;
                }
                colors.push(c);
            }
        }
    }
    let layer_first = positions.len() as u32;
    let skip_layer = std::env::var_os("VR_NO_LAYER").is_some();
    // Diagnostic switches (bind-continuity pass 1, docs/people/
    // vulva-bind-continuity-pass-1.md): VR_MONO_COLOR paints every layer
    // vertex one colour, VR_LAYER_ONLY keeps only the layer's triangles
    // (removes the coarse base body and both beds).
    if std::env::var_os("VR_MONO_COLOR").is_some() {
        layer_colors.fill([0.86, 0.72, 0.62]);
    }
    if !skip_layer {
        positions.extend_from_slice(&gp);
        colors.extend_from_slice(&layer_colors);
    }
    let mut cut: std::collections::HashSet<u32> =
        p.pelvic.aperture_triangles.iter().copied().collect();
    if let Some(b) = bed {
        cut.extend(b.hidden.iter().copied());
    }
    if let Some(b) = pbed {
        cut.extend(b.hidden.iter().copied());
    }
    // Layer occlusion (same contract as Person::mesh): whole anterior-bed
    // and coarse-body triangles under the pelvic height-field sheet are
    // hidden; triangles straddling the footprint boundary are clipped at the
    // sheet boundary and their uncovered remainder emitted as render-only
    // barycentric sub-triangles (same split `Person::mesh` applies).
    let rest = p.rest_skin();
    let base_mask = p.pelvic.occlusion_mask(&rest, &base_tris);
    let base_clips: Vec<_> = base_mask
        .clips
        .iter()
        .filter(|c| !cut.contains(&c.triangle))
        .collect();
    let clipped_base: std::collections::HashSet<u32> =
        base_clips.iter().map(|c| c.triangle).collect();
    cut.extend(base_mask.hidden.iter().copied());
    let bed_mask = bed.map(|b| p.pelvic.occlusion_mask(&b.rest_positions, &b.triangles));
    let bed_occ: std::collections::HashSet<u32> = bed_mask
        .as_ref()
        .map(|m| m.hidden.iter().copied().collect())
        .unwrap_or_default();
    let bed_clips: Vec<_> = match (&bed_mask, &bed_placed) {
        (Some(m), Some((_, bh))) => m
            .clips
            .iter()
            .filter(|c| !bh[c.triangle as usize] && !bed_occ.contains(&c.triangle))
            .collect(),
        _ => Vec::new(),
    };
    let clipped_bed: std::collections::HashSet<u32> =
        bed_clips.iter().map(|c| c.triangle).collect();
    let base_visible: Vec<[u32; 3]> = base_tris
        .iter()
        .enumerate()
        .filter(|(i, _)| {
            !cut.contains(&(*i as u32)) && !clipped_base.contains(&(*i as u32))
        })
        .map(|(_, t)| *t)
        .collect();
    let mut tris: Vec<[u32; 3]> = base_visible.clone();
    if let (Some(b), Some((_, bh))) = (bed, bed_placed.as_ref()) {
        let first = skin.len() as u32;
        for (ti, t) in b.triangles.iter().enumerate() {
            if !bh[ti] && !bed_occ.contains(&(ti as u32)) && !clipped_bed.contains(&(ti as u32)) {
                tris.push([t[0] + first, t[1] + first, t[2] + first]);
            }
        }
    }
    if let Some(b) = pbed {
        for t in &b.triangles {
            tris.push([t[0] + perineum_first, t[1] + perineum_first, t[2] + perineum_first]);
        }
    }
    if !skip_layer {
        for t in &g.triangles {
            tris.push([t[0] + layer_first, t[1] + layer_first, t[2] + layer_first]);
        }
    }
    // Pass 6: draw the tet anal canal lumen skin so the open pore reads as a
    // dark channel instead of a hole into the hidden coarse body.
    // `with_pelvic_system` appends 40 female-canal verts then 32 anal-lumen
    // verts (4 rings x 8); only the latter and their appended triangles are
    // added here (rest pose, so no solver is needed).
    let (pelvic_asset, _) = foreplay_anatomy::pelvic_system::with_pelvic_system(
        &p.anatomy,
        foreplay_anatomy::pelvic_system::PelvicSex::Female,
    )
    .expect("pelvic system");
    let old_skin = p.anatomy.rest_positions().len();
    let old_skin_tris = p.anatomy.skin_triangles().len();
    let anal_lo = old_skin + 40;
    let lumen_first = positions.len() as u32;
    let [py_l, pz_l] = p.pelvic.pubic_landmark();
    let mouth_l = foreplay_anatomy::pelvic_system::anal_canal_mouth(p.rest_height(), py_l, pz_l);
    let anal_verts = &pelvic_asset.rest_positions()[anal_lo..];
    let max_depth = anal_verts
        .iter()
        .map(|q| (q[1] - mouth_l[1]).max(0.0))
        .fold(0.005f32, f32::max);
    for q in anal_verts {
        positions.push([q[0], q[1], q[2]]);
        let t = ((q[1] - mouth_l[1]).max(0.0) / max_depth).clamp(0.0, 1.0);
        let k = (1.0 - t).powf(2.2);
        colors.push([0.015 + 0.145 * k, 0.006 + 0.054 * k, 0.008 + 0.058 * k]);
    }
    // Snap the 8 lumen-mouth verts (nearest the mouth centre) onto the bed's
    // 8 aperture verts (0.166 mm stature-scale residual) so the seam is
    // visually closed.
    if let (Some(bed), Some(pp)) = (pbed, pbed_placed.as_ref()) {
        let rim: Vec<usize> = (0..bed.vertex_count()).filter(|&i| bed.is_open_rim(i)).collect();
        let [py, pz] = p.pelvic.pubic_landmark();
        let mouth = foreplay_anatomy::pelvic_system::anal_canal_mouth(p.rest_height(), py, pz);
        let mut lv: Vec<usize> = (0..32).collect();
        lv.sort_by(|&a, &b| {
            let pa = positions[lumen_first as usize + a];
            let pb = positions[lumen_first as usize + b];
            let da = (pa[0] - mouth[0]).powi(2) + (pa[1] - mouth[1]).powi(2) + (pa[2] - mouth[2]).powi(2);
            let db = (pb[0] - mouth[0]).powi(2) + (pb[1] - mouth[1]).powi(2) + (pb[2] - mouth[2]).powi(2);
            da.partial_cmp(&db).unwrap()
        });
        let mut used = vec![false; rim.len()];
        for &l in &lv[..8] {
            let q = positions[lumen_first as usize + l];
            let mut best = (f32::MAX, 0usize);
            for (k, &ri) in rim.iter().enumerate() {
                if used[k] {
                    continue;
                }
                let r = pp[ri];
                let d = (r[0] - q[0]).powi(2) + (r[1] - q[1]).powi(2) + (r[2] - q[2]).powi(2);
                if d < best.0 {
                    best = (d, k);
                }
            }
            if best.0 < 0.0005f32.powi(2) {
                used[best.1] = true;
                positions[lumen_first as usize + l] = pp[rim[best.1]];
            }
        }
    }
    for t in &pelvic_asset.skin_triangles()[old_skin_tris..] {
        if t.iter().all(|&v| v as usize >= anal_lo) {
            tris.push([
                t[0] - anal_lo as u32 + lumen_first,
                t[1] - anal_lo as u32 + lumen_first,
                t[2] - anal_lo as u32 + lumen_first,
            ]);
        }
    }
    // Render-only clipped remainders: new barycentric vertices appended after
    // the layer block (the layer indices above are unchanged).
    for c in &base_clips {
        let t = base_tris[c.triangle as usize];
        let (i0, i1, i2) = (t[0] as usize, t[1] as usize, t[2] as usize);
        for part in &c.parts {
            let mut idx = [0u32; 3];
            for (k, w) in part.iter().enumerate() {
                let mut q = [0.0f32; 3];
                let mut col = [0.0f32; 3];
                for d in 0..3 {
                    q[d] = w[0] * skin[i0][d] + w[1] * skin[i1][d] + w[2] * skin[i2][d];
                    col[d] = w[0] * base_colors[i0][d]
                        + w[1] * base_colors[i1][d]
                        + w[2] * base_colors[i2][d];
                }
                idx[k] = positions.len() as u32;
                positions.push(q);
                colors.push(col);
            }
            tris.push(idx);
        }
    }
    if let (Some(b), Some((bp, _))) = (bed, bed_placed.as_ref()) {
        for c in &bed_clips {
            let t = b.triangles[c.triangle as usize];
            for part in &c.parts {
                let mut idx = [0u32; 3];
                for (k, w) in part.iter().enumerate() {
                    let mut q = [0.0f32; 3];
                    let mut col = [0.0f32; 3];
                    for j in 0..3 {
                        let vi = t[j] as usize;
                        let a = b.anchor_vertex(vi) as usize;
                        for d in 0..3 {
                            q[d] += w[j] * bp[vi][d];
                            col[d] += w[j] * base_colors[a][d];
                        }
                    }
                    idx[k] = positions.len() as u32;
                    positions.push(q);
                    colors.push(col);
                }
                tris.push(idx);
            }
        }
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
    let all_normals = smooth_normals(&positions, &tris);
    let only_pbed = std::env::var_os("VR_ONLY_PBED").is_some();
    let only_layer = std::env::var_os("VR_LAYER_ONLY").is_some();
    let tris: Vec<[u32; 3]> = tris
        .iter()
        .filter(|t| clip_on(&positions, t))
        .filter(|t| !only_pbed || t.iter().all(|&i| i >= perineum_first && i < layer_first))
        .filter(|t| {
            !only_layer
                || t.iter()
                    .all(|&i| i >= layer_first && i < layer_first + n_layer as u32)
        })
        .copied()
        .collect();

    let li = bone_index(&p.anatomy, "pubis.L").unwrap();
    let ri = bone_index(&p.anatomy, "pubis.R").unwrap();
    let y_pubis = 0.5 * (p.anatomy.bones()[li].tail[1] + p.anatomy.bones()[ri].tail[1]);
    let z_pubis = 0.5 * (p.anatomy.bones()[li].tail[2] + p.anatomy.bones()[ri].tail[2]);
    let (mut y_min, mut y_max) = (f32::MAX, f32::MIN);
    let mut x_half = 0f32;
    for q in &p.pelvic.rest_positions[..121 * 161] {
        y_min = y_min.min(q[1]);
        y_max = y_max.max(q[1]);
        x_half = x_half.max(q[0].abs());
    }

    Scene {
        pos: positions,
        tris,
        colors,
        normals: all_normals,
        h: hgt,
        y_pubis,
        z_pubis,
        y_min,
        y_max,
        x_half,
    }
}

fn boundary_loops(pos: &[[f32; 3]], tris: &[[u32; 3]]) -> Vec<Vec<u32>> {
    let mut edges: std::collections::HashMap<(u32, u32), u32> = std::collections::HashMap::new();
    for t in tris {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            let e = if a < b { (a, b) } else { (b, a) };
            *edges.entry(e).or_insert(0) += 1;
        }
    }
    let mut adj: std::collections::HashMap<u32, Vec<u32>> = std::collections::HashMap::new();
    for (&(a, b), &n) in &edges {
        if n == 1 {
            adj.entry(a).or_default().push(b);
            adj.entry(b).or_default().push(a);
        }
    }
    let mut seen = std::collections::HashSet::new();
    let mut loops = Vec::new();
    let mut keys: Vec<u32> = adj.keys().copied().collect();
    keys.sort_unstable();
    for start in keys {
        if seen.contains(&start) {
            continue;
        }
        let mut stack = vec![start];
        let mut comp = Vec::new();
        seen.insert(start);
        while let Some(v) = stack.pop() {
            comp.push(v);
            for &n in &adj[&v] {
                if seen.insert(n) {
                    stack.push(n);
                }
            }
        }
        let _ = pos;
        comp.sort_unstable();
        loops.push(comp);
    }
    loops.sort_by_key(|c| c.len());
    loops
}

fn measure(tag: &str, p: &Person, s: &Scene) {
    let h = s.h;
    let nx = 121usize;
    let ny = 161usize;
    let v = &p.pelvic.rest_positions[..nx * ny];
    let n_extra = p.pelvic.rest_positions.len() - nx * ny;
    let z: Vec<f32> = v.iter().map(|q| q[2]).collect();
    let mut resid = vec![0f32; nx * ny];
    for j in 5..ny - 5 {
        for i in 5..nx - 5 {
            let mut sum = 0f32;
            for dj in 0..11 {
                for di in 0..11 {
                    sum += z[(j + dj - 5) * nx + i + di - 5];
                }
            }
            resid[j * nx + i] = z[j * nx + i] - sum / 121.0;
        }
    }
    println!("=== {tag} ===");
    println!(
        "h {:.4} m  y_pubis {:.4}  z_pubis {:.4}  y_pubis/h {:.4}",
        h,
        s.y_pubis,
        s.z_pubis,
        s.y_pubis / h
    );
    // Pass-14 addendum 3: our-mesh landmark xyz in rest coordinates (m).
    // The grid z is the front skin + lift; x is centred.
    for &(nm, tt) in &[
        ("glans", -0.0108f32), ("urethra", -0.0158), ("introitus", -0.0205),
        ("fourchette", -0.0275), ("grid-bottom", -0.0280),
    ] {
        let j = ((tt - (s.y_min - s.y_pubis) / h) / ((s.y_max - s.y_pubis) / h - (s.y_min - s.y_pubis) / h)
            * (ny - 1) as f32)
            .round() as usize;
        let q = v[j.min(ny - 1) * nx + 60];
        println!("OURXYZ {nm}: x 0.0000 y {:.4} z {:.4} (t {:.4})", q[1], q[2], tt);
    }
    println!(
        "OURXYZ y_pubis y {:.4} z {:.4}; tet anus anchor y {:.4} z {:.4} (t -0.0550)",
        s.y_pubis, s.z_pubis, s.y_pubis - 0.055 * h, s.z_pubis - 0.030 * h
    );
    let sk = p.rest_skin();
    let (mut zmin, mut zmax) = (f32::MAX, f32::MIN);
    for q in &sk { zmin = zmin.min(q[2]); zmax = zmax.max(q[2]); }
    println!(
        "OURXYZ body depth z bbox {:.4}..{:.4} center {:.4}",
        zmin, zmax, 0.5 * (zmin + zmax)
    );
    println!(
        "layer: grid {} + extras {} = {} verts, {} tris | grid x±{:.2} mm ({:.2}‰) y t [{:.4}, {:.4}]",
        nx * ny,
        n_extra,
        p.pelvic.rest_positions.len(),
        p.pelvic.triangles.len(),
        s.x_half * 1000.0,
        2000.0 * s.x_half / h,
        (s.y_min - s.y_pubis) / h,
        (s.y_max - s.y_pubis) / h
    );

    // brightest residual component in the clitoral window (gate replica)
    let yc = s.y_pubis - 0.0108 * h;
    let mut best = (0f32, 0usize, 0usize);
    for j in 5..ny - 5 {
        for i in 5..nx - 5 {
            let q = v[j * nx + i];
            if q[0].abs() < 0.007 * h && (q[1] - yc).abs() < 0.012 * h && resid[j * nx + i] > best.0
            {
                best = (resid[j * nx + i], j, i);
            }
        }
    }
    let th = 0.00024 * h;
    let mut seen = vec![false; nx * ny];
    let mut stack = vec![(best.1, best.2)];
    let (mut mnx, mut mxx, mut mnz, mut mxz) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
    let mut comp_n = 0usize;
    while let Some((j, i)) = stack.pop() {
        if j >= ny || i >= nx || seen[j * nx + i] || resid[j * nx + i] < th {
            continue;
        }
        seen[j * nx + i] = true;
        comp_n += 1;
        let q = v[j * nx + i];
        mnx = mnx.min(q[0]);
        mxx = mxx.max(q[0]);
        mnz = mnz.min(q[1]);
        mxz = mxz.max(q[1]);
        for (dj, di) in [(1isize, 0), (-1, 0), (0, 1), (0, -1)] {
            let nj = j as isize + dj;
            let ni = i as isize + di;
            if nj >= 0 && ni >= 0 {
                stack.push((nj as usize, ni as usize));
            }
        }
    }
    println!(
        "clitoral residual component: {:.2}‰ x {:.2}‰ = {:.2} x {:.2} mm, {} verts, seed resid {:.2} mm",
        (mxx - mnx) / h * 1000.0,
        (mxz - mnz) / h * 1000.0,
        (mxx - mnx) * 1000.0,
        (mxz - mnz) * 1000.0,
        comp_n,
        best.0 * 1000.0
    );

    // horizontal row scans: local maxima of the 11x11 residual
    let row_of = |t: f32| -> usize {
        let y = s.y_pubis + t * h;
        let f = ((y - s.y_min) / (s.y_max - s.y_min)).clamp(0.0, 1.0);
        (f * (ny - 1) as f32).round() as usize
    };
    println!("row scans (t ‰ : (x mm, resid mm) peaks > 0.24 mm):");
    for t in [
        -0.0220, -0.0190, -0.0160, -0.0130, -0.0108, -0.0090, -0.0070, -0.0050, -0.0030, -0.0010,
        0.0010,
    ] {
        let j = row_of(t);
        let row = &resid[j * nx..(j + 1) * nx];
        let mut peaks = Vec::new();
        for i in 3..nx - 3 {
            if row[i] > th && row[i] >= row[i - 1] && row[i] > row[i + 1] && row[i] >= row[i - 2] {
                let q = v[j * nx + i];
                peaks.push((q[0] * 1000.0, row[i] * 1000.0));
            }
        }
        peaks.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        peaks.truncate(5);
        println!(
            "  t {:+.3}‰ : centre {:.2} | {}",
            t * 1000.0,
            row[60] * 1000.0,
            peaks
                .iter()
                .map(|(x, z)| format!("({:+.1},{:.2})", x, z))
                .collect::<Vec<_>>()
                .join(" ")
        );
    }

    // boundary loops, aperture extents (the interior loop is the through-hole
    // throat opening; its planform is what the eye calls the introitus)
    let loops = boundary_loops(&p.pelvic.rest_positions, &p.pelvic.triangles);
    println!(
        "boundary loops: {:?}",
        loops.iter().map(|l| l.len()).collect::<Vec<_>>()
    );
    if let Some(inner) = loops.first() {
        let (mut ax, mut bx, mut ay, mut by) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
        for &i in inner {
            let q = p.pelvic.rest_positions[i as usize];
            ax = ax.min(q[0]);
            bx = bx.max(q[0]);
            ay = ay.min(q[1]);
            by = by.max(q[1]);
        }
        println!(
            "interior boundary loop: x±{:.2} mm {:.2}‰, y height {:.2} mm {:.2}‰, center y t {:.5}",
            (bx - ax) * 500.0,
            (bx - ax) / h * 1000.0,
            (by - ay) * 1000.0,
            (by - ay) / h * 1000.0,
            ((ay + by) * 0.5 - s.y_pubis) / h
        );
    }
    println!(
        "aperture_triangles: {} (body triangles hidden under the cut)",
        p.pelvic.aperture_triangles.len()
    );

    // tint census on the height-field grid: count strongly tinted verts
    let mut tinted = 0usize;
    for i in 0..nx * ny {
        let t = p.pelvic.tint(i);
        if t[1] < 0.8 || t[2] < 0.8 {
            tinted += 1;
        }
    }
    let mut collar_tint_hist = [0usize; 3];
    for i in nx * ny..p.pelvic.rest_positions.len() {
        let t = p.pelvic.tint(i);
        collar_tint_hist[(t[0] * 2.0).min(1.999) as usize] += 1;
    }
    println!(
        "tint: {tinted} grid verts tinted (<0.8 in G or B); extra-loop tint buckets {:?}",
        collar_tint_hist
    );

    // outward normal census inside the clitoral window (is any part of the
    // hood actually an underside / overhang? A height field cannot be).
    let (mut n_down, mut n_tot, mut min_ny, mut n_back, mut min_nz) =
        (0usize, 0usize, 1.0f32, 0usize, 1.0f32);
    let (mut n_grid, mut n_grid_back, mut n_extra_win) = (0usize, 0usize, 0usize);
    for t in &p.pelvic.triangles {
        let a = p.pelvic.rest_positions[t[0] as usize];
        let b = p.pelvic.rest_positions[t[1] as usize];
        let c = p.pelvic.rest_positions[t[2] as usize];
        let cx = (a[0] + b[0] + c[0]) / 3.0;
        let cy = (a[1] + b[1] + c[1]) / 3.0;
        if cx.abs() < 0.0034 * h && (cy - yc).abs() < 0.008 * h {
            let n = norm(cross(sub(b, a), sub(c, a)));
            n_tot += 1;
            if n[1] < -0.25 {
                n_down += 1;
            }
            if n[1] < min_ny {
                min_ny = n[1];
            }
            if n[2] < 0.0 {
                n_back += 1;
            }
            if n[2] < min_nz {
                min_nz = n[2];
            }
            if t.iter().all(|&i| (i as usize) < nx * ny) {
                n_grid += 1;
                if n[2] < 0.0 {
                    n_grid_back += 1;
                }
            } else {
                n_extra_win += 1;
            }
        }
    }
    println!(
        "clitoral window triangles {n_tot} (grid {n_grid}, extra-loop {n_extra_win}); down-slope (n_y<-0.25): {n_down}; BACK-FACING from the front view (n_z<0): {n_back} (min n_z {:.3}); of those grid-only: {n_grid_back}",
        min_nz
    );
    println!(
        "layer bottom row t {:.4} vs tet anal anchor y t -0.0550: gap {:.2} mm / {:.2}‰",
        (s.y_min - s.y_pubis) / h,
        (s.y_pubis - 0.055 * h - s.y_min) * 1000.0,
        (0.055 - (s.y_pubis - s.y_min) / h) * 1000.0
    );
}

fn main() {
    let out = std::path::PathBuf::from(
        std::env::args()
            .nth(1)
            .unwrap_or_else(|| "vulva-review-out".into()),
    );
    std::fs::create_dir_all(&out).expect("out dir");
    let recipe = PersonRecipe::woman(12, 1.66, 60.0);

    let mut p = Person::new(&recipe).unwrap();
    nude(&mut p);
    let neutral = build(&mut p);
    measure("neutral", &p, &neutral);

    let mut q = Person::new(&recipe).unwrap();
    nude(&mut q);
    q.set_pelvic_state(PelvicState {
        labial_spread: 1.0,
        vestibule_open: 1.0,
        ..Default::default()
    });
    let opened = build(&mut q);
    measure("open (spread 1, vestibule_open 1)", &q, &opened);

    let h = neutral.h;
    let cy = 0.5 * (neutral.y_min + neutral.y_max) - 0.011;
    let close = [0.0, cy, 0.09];
    let nat = [0.0, 0.515 * h, 0.09]; // the reference pelvis-plate camera height
    // clitoral centre: t = -0.0108 relative to pubis.
    let clit = [0.0, neutral.y_pubis - 0.0108 * h, 0.09];
    // External anus: corrected reference arc (addenda 2/3), NOT the old tet
    // anchor y_pubis - 0.055 h. anus = y_pubis + 0.0076 h, z -0.006.
    let anus = [0.0, neutral.y_pubis + 0.0076 * h, -0.006];
    let perineum = [0.0, neutral.y_pubis + 0.0021 * h, 0.030];

    let close_span = 0.06 * h;
    let clit_span = 0.032 * h;
    let per_span = 0.085 * h;

    // Exact camera-view competing-surface depth census (apples-to-apples with
    // vulva-visual-audit-pass-2.md §4: 44% before boundary clipping).
    {
        let (cw, ch) = (1400usize, 1400usize);
        let c = cam(0.0, 2.0);
        let scale = ch as f32 / close_span;
        let orig = [cw as f32 * 0.5, ch as f32 * 0.5];
        let mut z_layer = vec![f32::INFINITY; cw * ch];
        let mut z_other = vec![f32::INFINITY; cw * ch];
        let rest_s = p.rest_skin();
        let layer_only_tris: Vec<[u32; 3]> = neutral.tris.iter().copied().collect();
        let m = p.mesh(&rest_s);
        let lf = m.positions.len() - p.pelvic.vertex_count();
        let proj: Vec<[f32; 3]> = m
            .positions
            .iter()
            .map(|pt| {
                let d = sub(*pt, close);
                [orig[0] + dot(d, c.right) * scale, orig[1] - dot(d, c.up) * scale, dot(d, c.fwd)]
            })
            .collect();
        let _ = layer_only_tris;
        for tri in m.indices.chunks_exact(3) {
            let is_layer = tri.iter().all(|&i| i as usize >= lf);
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            let (p0, p1, p2) = (proj[i0], proj[i1], proj[i2]);
            let area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]);
            if area.abs() < 1e-9 {
                continue;
            }
            let minx = p0[0].min(p1[0]).min(p2[0]).floor().max(0.0) as isize;
            let maxx = (p0[0].max(p1[0]).max(p2[0]).ceil() as isize).min(cw as isize - 1);
            let miny = p0[1].min(p1[1]).min(p2[1]).floor().max(0.0) as isize;
            let maxy = (p0[1].max(p1[1]).max(p2[1]).ceil() as isize).min(ch as isize - 1);
            let buf = if is_layer { &mut z_layer } else { &mut z_other };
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
                    let idx = y as usize * cw + x as usize;
                    if z < buf[idx] {
                        buf[idx] = z;
                    }
                }
            }
        }
        let (mut layer_wins, mut other_wins, mut compete_layer_1mm, mut compete_other_1mm) =
            (0usize, 0usize, 0usize, 0usize);
        for idx in 0..cw * ch {
            let zl = z_layer[idx];
            let zo = z_other[idx];
            if zl <= zo && zl.is_finite() {
                layer_wins += 1;
                if zo.is_finite() && (zo - zl) <= 0.001 {
                    compete_layer_1mm += 1;
                }
            } else if zo.is_finite() {
                other_wins += 1;
                if zl.is_finite() && (zl - zo) <= 0.001 {
                    compete_other_1mm += 1;
                }
            }
        }
        println!(
            "COMPETING_SURFACE_CENSUS (1400x1400 close-up): layer_wins={layer_wins} other_wins={other_wins} layer_compete_1mm={compete_layer_1mm} ({:.4}%) other_compete_1mm={compete_other_1mm} ({:.4}%)",
            100.0 * compete_layer_1mm as f64 / layer_wins.max(1) as f64,
            100.0 * compete_other_1mm as f64 / other_wins.max(1) as f64,
        );
    }

    // --- matched (reference-framing) neutral set ------------------------
    shot(
        &out.join("vr14-natural-front.png"),
        &neutral.pos,
        &neutral.tris,
        &neutral.colors,
        &neutral.normals,
        0.0,
        2.0,
        nat,
        0.56,
        1000,
        1000,
        2,
        4,
    );
    shot(
        &out.join("vr14-closeup-front.png"),
        &neutral.pos,
        &neutral.tris,
        &neutral.colors,
        &neutral.normals,
        0.0,
        2.0,
        close,
        close_span,
        1400,
        1400,
        2,
        4,
    );
    shot(
        &out.join("vr14-closeup-three-quarter.png"),
        &neutral.pos,
        &neutral.tris,
        &neutral.colors,
        &neutral.normals,
        35.0,
        2.0,
        close,
        close_span,
        1400,
        1400,
        2,
        4,
    );
    shot(
        &out.join("vr14-closeup-lateral.png"),
        &neutral.pos,
        &neutral.tris,
        &neutral.colors,
        &neutral.normals,
        90.0,
        0.0,
        close,
        close_span,
        1400,
        1400,
        2,
        4,
    );
    shot(
        &out.join("vr14-under.png"),
        &neutral.pos,
        &neutral.tris,
        &neutral.colors,
        &neutral.normals,
        24.0,
        -32.0,
        close,
        close_span,
        1400,
        1400,
        2,
        4,
    );
    shot(
        &out.join("vr14-low-front.png"),
        &neutral.pos,
        &neutral.tris,
        &neutral.colors,
        &neutral.normals,
        12.0,
        -16.0,
        close,
        close_span,
        1400,
        1400,
        2,
        4,
    );

    // --- extreme clitoral zoom (1:1 on the hood/glans) ------------------
    shot(
        &out.join("vr14-clit-zoom-front.png"),
        &neutral.pos,
        &neutral.tris,
        &neutral.colors,
        &neutral.normals,
        0.0,
        2.0,
        clit,
        clit_span,
        1200,
        1200,
        2,
        4,
    );
    shot(
        &out.join("vr14-clit-zoom-three-quarter.png"),
        &neutral.pos,
        &neutral.tris,
        &neutral.colors,
        &neutral.normals,
        35.0,
        2.0,
        clit,
        clit_span,
        1200,
        1200,
        2,
        4,
    );
    shot(
        &out.join("vr14-clit-zoom-lateral.png"),
        &neutral.pos,
        &neutral.tris,
        &neutral.colors,
        &neutral.normals,
        90.0,
        0.0,
        clit,
        clit_span,
        1200,
        1200,
        2,
        4,
    );
    shot(
        &out.join("vr14-clit-zoom-under.png"),
        &neutral.pos,
        &neutral.tris,
        &neutral.colors,
        &neutral.normals,
        24.0,
        -32.0,
        clit,
        clit_span,
        1200,
        1200,
        2,
        4,
    );

    // --- open / spread state --------------------------------------------
    shot(
        &out.join("vr14-open-front.png"),
        &opened.pos,
        &opened.tris,
        &opened.colors,
        &opened.normals,
        0.0,
        2.0,
        close,
        close_span,
        1400,
        1400,
        2,
        4,
    );
    shot(
        &out.join("vr14-open-three-quarter.png"),
        &opened.pos,
        &opened.tris,
        &opened.colors,
        &opened.normals,
        32.0,
        2.0,
        close,
        close_span,
        1400,
        1400,
        2,
        4,
    );
    shot(
        &out.join("vr14-open-under.png"),
        &opened.pos,
        &opened.tris,
        &opened.colors,
        &opened.normals,
        24.0,
        -32.0,
        close,
        close_span,
        1400,
        1400,
        2,
        4,
    );

    // --- where the anus should be: posterior perineum -------------------
    shot(
        &out.join("vr14-perineum-rear.png"),
        &neutral.pos,
        &neutral.tris,
        &neutral.colors,
        &neutral.normals,
        180.0,
        -35.0,
        perineum,
        per_span,
        1200,
        1200,
        2,
        4,
    );
    shot(
        &out.join("vr14-perineum-under.png"),
        &neutral.pos,
        &neutral.tris,
        &neutral.colors,
        &neutral.normals,
        160.0,
        -52.0,
        perineum,
        per_span,
        1200,
        1200,
        2,
        4,
    );
    // --- posterior perineum bed: external anus at the corrected arc -------
    shot(
        &out.join("pb1-anus-rear.png"),
        &neutral.pos,
        &neutral.tris,
        &neutral.colors,
        &neutral.normals,
        180.0,
        -35.0,
        anus,
        0.05 * h,
        1200,
        1200,
        2,
        4,
    );
    shot(
        &out.join("pb1-anus-under.png"),
        &neutral.pos,
        &neutral.tris,
        &neutral.colors,
        &neutral.normals,
        0.0,
        -80.0,
        anus,
        0.05 * h,
        1200,
        1200,
        2,
        4,
    );
    shot(
        &out.join("pb1-anus-closeup.png"),
        &neutral.pos,
        &neutral.tris,
        &neutral.colors,
        &neutral.normals,
        0.0,
        -84.0,
        anus,
        0.03 * h,
        1200,
        1200,
        2,
        4,
    );
    shot(
        &out.join("pb1-perineum-under.png"),
        &neutral.pos,
        &neutral.tris,
        &neutral.colors,
        &neutral.normals,
        0.0,
        -70.0,
        perineum,
        0.085 * h,
        1200,
        1200,
        2,
        4,
    );
    shot(
        &out.join("pb1-natural-under.png"),
        &neutral.pos,
        &neutral.tris,
        &neutral.colors,
        &neutral.normals,
        165.0,
        -25.0,
        nat,
        0.56,
        1000,
        1000,
        2,
        4,
    );
    shot(
        &out.join("pb1-natural-rear.png"),
        &neutral.pos,
        &neutral.tris,
        &neutral.colors,
        &neutral.normals,
        180.0,
        -15.0,
        nat,
        0.56,
        1000,
        1000,
        2,
        4,
    );
}
