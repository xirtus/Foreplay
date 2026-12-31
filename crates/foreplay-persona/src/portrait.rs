// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Draws a Persona head on the CPU with the shared skin, eye, mouth and hair
//! shading: the portraits of the examples, and the picture in the face studio.

use bevy_math::{Mat3, Vec3};

use crate::face_control::FaceControls;
use crate::face_detail::{
    FaceLandmarks, RegionSample, SkinLook, Wrinkles, detail_normal, skin_albedo, skin_cavity,
    skin_roughness,
};
use crate::face_space::{FaceParams, FaceRegions, FaceRig};
use crate::mouth::{MouthMaterial, MouthMesh};
use crate::people_bridge::lash_length;
use crate::scalp_hair::{
    GrownStrand, HAIR_BIAS, HairOpacityMap, HairParams, HairStyle, ScalpHair, HairPaint, brow_colour, shade_hair,
};
use crate::skin_shading::{
    DepthMap, SkinLight, SkinPoint, aces, ambient_occlusion, encode_srgb, portrait_lights,
    shade_eye, shade_mouth_tinted, shade_skin, studio_sky,
};
use crate::{EyeGlobe, FaceHairStrand as HairStrand};

fn threads() -> usize {
    std::thread::available_parallelism().map_or(4, usize::from)
}

/// The camera of a portrait.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Camera {
    pub eye: Vec3,
    /// Right, up and back.
    pub basis: Mat3,
    /// Focal length in picture heights.
    pub focal: f32,
}

impl Camera {
    /// From `eye` at `target`.
    #[must_use]
    pub fn look(eye: Vec3, target: Vec3, focal: f32) -> Self {
        let back = (eye - target).normalize();
        let right = Vec3::Y.cross(back).normalize();
        let up = back.cross(right);
        Self {
            eye,
            basis: Mat3::from_cols(right, up, back),
            focal,
        }
    }
    /// Where a point falls in a `w` x `h` picture, and its distance.
    #[must_use]
    pub fn project(&self, p: Vec3, w: usize, h: usize) -> Option<(f32, f32, f32)> {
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

/// What a pixel sees.
#[derive(Debug, Clone, Copy, Default)]
pub struct Sample {
    pub depth: f32,
    /// 0 background, 1 skin, 2 left eye, 3 right eye, 4 mouth.
    pub kind: u8,
    pub tri: u32,
    /// Place in the triangle.
    pub b: [f32; 3],
}

/// A head ready to be drawn.
#[derive(Debug, Clone, Default)]
pub struct Scene {
    /// Skin, posed (metres).
    pub pos: Vec<Vec3>,
    pub nrm: Vec<Vec3>,
    /// Rest frame (cm) for the face vertices (the first `face_n`).
    pub rest_cm: Vec<Vec3>,
    pub face_n: usize,
    pub ao: Vec<f32>,
    pub regions: Option<FaceRegions>,
    pub eyes: Vec<EyeGlobe>,
    pub strands: Vec<(HairStrand, Vec3)>,
    pub params: FaceParams,
    pub before: bool,
    pub hair: Vec<GrownStrand>,
    /// Colour of a plain scoop-neck top, if worn.
    pub top: Option<Vec3>,
    /// Per head vertex: how much hair covers the skin.
    pub hair_cover: Vec<f32>,
    /// What the scalp below the hair is painted with.
    pub hair_paint: Option<HairPaint>,
    pub hair_key: Option<HairOpacityMap>,
    pub hair_sky: Option<HairOpacityMap>,
    /// The hair and its shade are from an earlier picture and stay as they are.
    pub hair_kept: bool,
    /// Teeth, gums, tongue and mouth cavity.
    pub mouth: MouthMesh,
    /// Where each eye looks away from the camera, `[left, right]`: sideways
    /// (toward the person's left) and up, as in [`foreplay_people::FaceMuscles`].
    pub look: [[f32; 2]; 2],
    /// Strength of the sky light.
    pub ambient: f32,
    /// Wrinkles that grew with the years ([`crate::aging::creases_of`]).
    pub creases: Option<crate::aging::Creases>,
    /// From the rest pose to the head as it stands ([`Scene::stage`] sets it).
    pub turn: Mat3,
    /// The point it turned about.
    pub turned_about: Vec3,
    /// Skin triangles to draw.
    pub tris: Vec<[u32; 3]>,
    /// Shade in the folds of the mouth, per mouth vertex.
    pub mouth_ao: Vec<f32>,
    /// Set from another thread to give the picture up half way.
    pub stop: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
}

impl Scene {
    /// The share of hairs that have lost their colour.
    pub(crate) fn grey(&self) -> f32 {
        let grown = match &self.params.aging {
            Some(a) => a.for_face(&self.params).grey.clamp(0.0, 1.0),
            None => ((self.params.age_years - 45.0) / 30.0).clamp(0.0, 0.8),
        };
        grown * (1.0 - self.params.hair_dye)
    }

    /// True once the picture is given up ([`Scene::stop`]): what is drawn from
    /// then on is not worth looking at.
    #[must_use]
    pub fn stopped(&self) -> bool {
        self.stop.as_ref().is_some_and(|s| s.load(std::sync::atomic::Ordering::Relaxed))
    }

    fn region_at(&self, t: [u32; 3], b: [f32; 3]) -> RegionSample {
        let Some(r) = &self.regions else {
            return RegionSample::default();
        };
        if t.iter().any(|&i| i as usize >= self.face_n) {
            return RegionSample::default();
        }
        let f = |v: &Vec<f32>| {
            v[t[0] as usize] * b[0] + v[t[1] as usize] * b[1] + v[t[2] as usize] * b[2]
        };
        RegionSample {
            lips: f(&r.lips),
            lids: f(&r.lids),
            nose: f(&r.nose),
            cheeks: f(&r.cheeks),
            forehead: f(&r.forehead),
            beard: f(&r.beard),
            ears: f(&r.ears),
            face: f(&r.face),
        }
    }
}

fn shade_before(n: Vec3, p: Vec3, cam: &Camera) -> Vec3 {
    // The lineup shader Persona used before: flat albedo, no detail.
    let albedo = Vec3::new(0.78, 0.55, 0.45);
    let key = Vec3::new(-0.45, 0.65, 0.62).normalize();
    let fill = Vec3::new(0.7, 0.25, 0.55).normalize();
    let rim = Vec3::new(0.3, 0.4, -0.85).normalize();
    let v = (cam.eye - p).normalize();
    let nk = n.dot(key);
    let wrap = ((nk + 0.35) / 1.35).max(0.0);
    let sss = (wrap - nk.max(0.0)).max(0.0) * Vec3::new(0.55, 0.18, 0.10);
    let diffuse = albedo * wrap * 1.15 + sss;
    let fl = albedo * ((n.dot(fill) + 0.2) / 1.2).max(0.0) * 0.35;
    let skyc = albedo * (0.5 + 0.5 * n.y) * Vec3::new(0.22, 0.24, 0.28);
    let r = (n.dot(rim)).max(0.0) * (1.0 - n.dot(v).max(0.0)).powi(2) * 0.9;
    let h = (key + v).normalize();
    let spec = n.dot(h).max(0.0).powf(40.0) * 0.12;
    diffuse + fl + skyc + Vec3::splat(r * 0.55 + spec)
}

fn shade_skin_px(
    s: &Scene,
    cam: &Camera,
    lights: &[SkinLight],
    t: [u32; 3],
    b: [f32; 3],
    look: &SkinLook,
    lm: &FaceLandmarks,
) -> Vec3 {
    let p = s.pos[t[0] as usize] * b[0] + s.pos[t[1] as usize] * b[1] + s.pos[t[2] as usize] * b[2];
    let mut n =
        (s.nrm[t[0] as usize] * b[0] + s.nrm[t[1] as usize] * b[1] + s.nrm[t[2] as usize] * b[2])
            .normalize_or(Vec3::Y);
    let v = (cam.eye - p).normalize();
    if n.dot(v) < -0.2 {
        n = -n;
    }
    if s.before {
        return shade_before(n, p, cam);
    }
    let r = s.region_at(t, b);
    let on_face = t.iter().all(|&i| (i as usize) < s.face_n);
    let rest = if on_face {
        s.rest_cm[t[0] as usize] * b[0]
            + s.rest_cm[t[1] as usize] * b[1]
            + s.rest_cm[t[2] as usize] * b[2]
    } else {
        p * 100.0
    };
    let ao = s.ao[t[0] as usize] * b[0] + s.ao[t[1] as usize] * b[1] + s.ao[t[2] as usize] * b[2];
    let w1 = n
        .cross(if n.y.abs() > 0.9 { Vec3::X } else { Vec3::Y })
        .normalize();
    let w2 = n.cross(w1);
    let nd = if on_face {
        let fine = detail_normal(n, rest, w1, w2, &r, look, lm);
        match &s.creases {
            // mm per cm.
            Some(c) => (fine - s.turn * c.relief(rest, s.turn.transpose() * n).1 * 0.1).normalize_or(n),
            None => fine,
        }
    } else {
        n
    };
    let dressed = s.top.is_some() && on_face && knit(rest) > 0.0;
    let on = look.makeup.finish(rest, &r, look, skin_roughness(&r, look));
    // Cream and powder fill the pores.
    let nd = nd.lerp(n, 0.45 * on.filled).normalize_or(n);
    let mut under = 0.0;
    let pt = SkinPoint {
        p,
        n,
        nd,
        albedo: {
            let a = skin_albedo(rest, &r, look);
            if let Some(top) = s.top.filter(|_| on_face && knit(rest) > 0.0) {
                // Knit top: matte cloth, darker in the collar's rib.
                top * (0.8 + 0.2 * knit(rest))
            } else if let (Some(paint), true) = (&s.hair_paint, on_face) {
                // Under the hairs that are drawn lie the many that are not.
                let (hair, hidden) = paint.at(rest, 0.03);
                under = hidden;
                a.lerp(hair, under)
            } else {
                a
            }
        },
        // Hair scatters what bare skin would mirror.
        roughness: if dressed { 0.95 } else { on.rough + (0.95 - on.rough) * under },
        ao,
        cavity: (skin_cavity(rest, &r, look) * (1.0 - on.filled)).max(0.15 * under),
        thin: r.ears * 0.6 + r.nose * 0.1,
        pearl: if dressed { Vec3::ZERO } else { on.pearl },
        tilt: on.tilt,
    };
    let c = shade_skin(&pt, v, lights, |n| studio_sky(n) * s.ambient);
    match (&s.hair_key, &s.hair_sky) {
        (Some(k), Some(sk)) => {
            let tk = k.soft_transmittance(p + n * 0.001, 0.35);
            let ts = sk.soft_transmittance(p + n * 0.001, 0.6);
            c * (0.25 + 0.5 * tk + 0.25 * ts)
        }
        _ => c,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn raster_gbuf(
    g: &mut [Sample],
    w: usize,
    h: usize,
    cam: &Camera,
    pos: &[Vec3],
    tris: &[[u32; 3]],
    kind: u8,
) {
    if w == 0 || h == 0 || g.len() < w.saturating_mul(h) {
        return;
    }
    let proj: Vec<Option<(f32, f32, f32)>> = pos.iter().map(|&p| cam.project(p, w, h)).collect();
    for (ti, t) in tris.iter().enumerate() {
        let (Some(a), Some(b), Some(c)) = (
            proj[t[0] as usize],
            proj[t[1] as usize],
            proj[t[2] as usize],
        ) else {
            continue;
        };
        let area = (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0);
        if area.abs() < 1e-9 {
            continue;
        }
        let minx = a.0.min(b.0).min(c.0).floor().max(0.0) as usize;
        let maxx = (a.0.max(b.0).max(c.0).ceil().max(0.0) as usize).min(w - 1);
        let miny = a.1.min(b.1).min(c.1).floor().max(0.0) as usize;
        let maxy = (a.1.max(b.1).max(c.1).ceil().max(0.0) as usize).min(h - 1);
        for y in miny..=maxy {
            for x in minx..=maxx {
                let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                let w0 = ((b.0 - px) * (c.1 - py) - (b.1 - py) * (c.0 - px)) / area;
                let w1 = ((c.0 - px) * (a.1 - py) - (c.1 - py) * (a.0 - px)) / area;
                let w2 = 1.0 - w0 - w1;
                if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                    continue;
                }
                // Perspective-correct barycentrics.
                let (iz0, iz1, iz2) = (w0 / a.2, w1 / b.2, w2 / c.2);
                let s = iz0 + iz1 + iz2;
                let z = 1.0 / s;
                let i = y * w + x;
                if z >= g[i].depth {
                    continue;
                }
                g[i] = Sample {
                    depth: z,
                    kind,
                    tri: ti as u32,
                    b: [iz0 / s, iz1 / s, iz2 / s],
                };
            }
        }
    }
}

pub fn draw_strands(
    img: &mut [Vec3],
    g: &[Sample],
    w: usize,
    h: usize,
    cam: &Camera,
    lights: &[SkinLight],
    s: &Scene,
) {
    if w == 0 || h == 0 || img.len() < w.saturating_mul(h) || g.len() < w.saturating_mul(h) {
        return;
    }
    let Some(key) = lights.first() else {
        return;
    };
    let pxs = cam.focal * h as f32;
    for (strand, col) in &s.strands {
        let n = strand.points.len();
        if n < 2 {
            continue;
        }
        for k in 0..n - 1 {
            let (pa, pb) = (strand.points[k], strand.points[k + 1]);
            let (Some(a), Some(b)) = (cam.project(pa, w, h), cam.project(pb, w, h)) else {
                continue;
            };
            let t0 = k as f32 / (n - 1) as f32;
            let t1 = (k + 1) as f32 / (n - 1) as f32;
            let wa = (strand.root_width + (strand.tip_width - strand.root_width) * t0) * pxs / a.2;
            let wb = (strand.root_width + (strand.tip_width - strand.root_width) * t1) * pxs / b.2;
            let tang = (pb - pa).normalize_or(Vec3::Y);
            // Kajiya-Kay: diffuse by sin(T, L), a soft highlight.
            let tl = tang.dot(key.dir);
            let diff = (1.0 - tl * tl).max(0.0).sqrt();
            let lit = key
                .shadow
                .as_ref()
                .map_or(1.0, |m| m.visibility(pa, 0.0015, 1));
            let v = (cam.eye - pa).normalize();
            let th = tang.dot((key.dir + v).normalize()).abs();
            let spec = (1.0 - th * th).max(0.0).sqrt().powf(60.0) * 0.25;
            let c = *col * (0.2 + diff * lit * 0.9) + Vec3::splat(spec * lit * 0.12);
            let minx = (a.0.min(b.0) - wa.max(wb) - 2.0).max(0.0) as usize;
            let maxx = ((a.0.max(b.0) + wa.max(wb) + 2.0).max(0.0) as usize).min(w - 1);
            let miny = (a.1.min(b.1) - wa.max(wb) - 2.0).max(0.0) as usize;
            let maxy = ((a.1.max(b.1) + wa.max(wb) + 2.0).max(0.0) as usize).min(h - 1);
            let (dx, dy) = (b.0 - a.0, b.1 - a.1);
            let len2 = (dx * dx + dy * dy).max(1e-6);
            for y in miny..=maxy {
                for x in minx..=maxx {
                    let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                    let t = (((px - a.0) * dx + (py - a.1) * dy) / len2).clamp(0.0, 1.0);
                    let (cx, cy) = (a.0 + dx * t, a.1 + dy * t);
                    let dist = ((px - cx).powi(2) + (py - cy).powi(2)).sqrt();
                    let half = (wa + (wb - wa) * t).max(0.05) * 0.5;
                    // Thin hairs: coverage = width when sub-pixel.
                    let cov = if half < 0.5 {
                        (2.0 * half) * (1.0 - dist.min(1.0))
                    } else {
                        (half + 0.5 - dist).clamp(0.0, 1.0)
                    };
                    if cov <= 0.0 {
                        continue;
                    }
                    let z = a.2 + (b.2 - a.2) * t;
                    let i = y * w + x;
                    if g[i].kind != 0 && z > g[i].depth + 0.0012 {
                        continue;
                    }
                    let alpha = (cov * 0.9).min(0.95);
                    img[i] = img[i] * (1.0 - alpha) + c * alpha;
                }
            }
        }
    }
}

/// Scalp hair: shaded per segment, sorted back to front, blended with
/// sub-pixel coverage, depth-tested against the skin.
pub fn draw_hair(
    img: &mut [Vec3],
    g: &[Sample],
    w: usize,
    h: usize,
    cam: &Camera,
    lights: &[SkinLight],
    s: &Scene,
) {
    if s.hair.is_empty()
        || w == 0
        || h == 0
        || img.len() < w.saturating_mul(h)
        || g.len() < w.saturating_mul(h)
    {
        return;
    }
    let pxs = cam.focal * h as f32;
    // (depth, ax, ay, bx, by, wa, wb, za, zb, colour)
    struct Seg {
        a: (f32, f32, f32),
        b: (f32, f32, f32),
        wa: f32,
        wb: f32,
        /// Colour at both ends.
        ca: Vec3,
        cb: Vec3,
    }
    // Colour at one point of a hair. Between points it blends: a colour for
    // each piece would show as bands where many hairs bend at the same place.
    let shade = |si: usize, k: usize| -> Vec3 {
        let st = &s.hair[si];
        let pts = &st.strand.points;
        let pm = pts[k];
        let colour = st.colour_at((pm - pts[0]).length());
        // Each fibre tilts a little differently (cuticle and twist), which
        // breaks the highlight into strands.
        let jit = {
            let hsh = |x: u32| {
                let mut x = x.wrapping_mul(0x9e37_79b9) ^ 0x85eb_ca6b;
                x ^= x >> 15;
                x = x.wrapping_mul(0x2c1b_3c6d);
                (x ^ (x >> 12)) as f32 / u32::MAX as f32 - 0.5
            };
            let si = si as u32;
            Vec3::new(hsh(si * 3), hsh(si * 3 + 1), hsh(si * 3 + 2)) * 0.22
        };
        let along = pts[(k + 1).min(pts.len() - 1)] - pts[k.saturating_sub(1)];
        let tang = (along.normalize_or(Vec3::Y) + jit).normalize_or(Vec3::Y);
        let v = (cam.eye - pm).normalize();
        let tk = s.hair_key.as_ref().map_or(1.0, |m| m.transmittance(pm));
        let tsky = s.hair_sky.as_ref().map_or(1.0, |m| m.transmittance(pm));
        let mut c = Vec3::ZERO;
        for (li, l) in lights.iter().enumerate() {
            let head = l
                .shadow
                .as_ref()
                .map_or(1.0, |m| m.visibility(pm, HAIR_BIAS, 1));
            let through = if li == 0 { tk } else { 0.35 + 0.65 * tsky };
            c += shade_hair(tang, v, l.dir, l.colour, head * through, colour);
        }
        // Sky and bounce inside the hair volume.
        c += colour.powf(0.8) * studio_sky(Vec3::Y) * (0.25 + 0.75 * tsky) * 0.6;
        c
    };
    let pieces = |si: usize| -> Vec<Seg> {
        let strand = &s.hair[si].strand;
        let n = strand.points.len();
        if s.stopped() || n < 2 {
            return Vec::new();
        }
        let wide = |k: usize| strand.root_width + (strand.tip_width - strand.root_width) * k as f32 / (n - 1) as f32;
        let at: Vec<_> = strand.points.iter().enumerate().map(|(k, p)| Some((cam.project(*p, w, h)?, shade(si, k)))).collect();
        (1..n)
            .filter_map(|k| {
                let ((a, ca), (b, cb)) = (at[k - 1]?, at[k]?);
                Some(Seg { a, b, wa: wide(k - 1) * pxs / a.2, wb: wide(k) * pxs / b.2, ca, cb })
            })
            .collect()
    };
    let nt = threads();
    let share = s.hair.len().div_ceil(nt).max(1);
    let mut segs: Vec<Seg> = std::thread::scope(|sc| {
        let pieces = &pieces;
        let hs: Vec<_> = (0..nt)
            .map(|t| sc.spawn(move || (t * share..((t + 1) * share).min(s.hair.len())).flat_map(pieces).collect::<Vec<Seg>>()))
            .collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    segs.sort_by(|x, y| (y.a.2 + y.b.2).total_cmp(&(x.a.2 + x.b.2)));
    let band = h.div_ceil(nt);
    std::thread::scope(|sc| {
        for (bi, part) in img.chunks_mut(band * w).enumerate() {
            let segs = &segs;
            sc.spawn(move || {
                let y0 = bi * band;
                let y1 = (y0 + part.len() / w).min(h);
                for (i, sg) in segs.iter().enumerate() {
                    if i % 1024 == 0 && s.stopped() {
                        return;
                    }
                    let (a, b) = (sg.a, sg.b);
                    let r = sg.wa.max(sg.wb) * 0.5 + 1.5;
                    let miny = (a.1.min(b.1) - r).max(y0 as f32) as usize;
                    let maxy = ((a.1.max(b.1) + r).max(0.0) as usize).min(y1.saturating_sub(1));
                    if miny > maxy || (a.1.max(b.1) + r) < y0 as f32 {
                        continue;
                    }
                    let minx = (a.0.min(b.0) - r).max(0.0) as usize;
                    let maxx = ((a.0.max(b.0) + r).max(0.0) as usize).min(w - 1);
                    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
                    let len2 = (dx * dx + dy * dy).max(1e-6);
                    for y in miny..=maxy {
                        for x in minx..=maxx {
                            let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                            let t = (((px - a.0) * dx + (py - a.1) * dy) / len2).clamp(0.0, 1.0);
                            let (cx, cy) = (a.0 + dx * t, a.1 + dy * t);
                            let dist = ((px - cx).powi(2) + (py - cy).powi(2)).sqrt();
                            let half = (sg.wa + (sg.wb - sg.wa) * t).max(0.02) * 0.5;
                            let cov = if half < 0.5 {
                                (2.0 * half) * (1.0 - dist.min(1.0))
                            } else {
                                (half + 0.5 - dist).clamp(0.0, 1.0)
                            };
                            if cov <= 0.0 {
                                continue;
                            }
                            let z = a.2 + (b.2 - a.2) * t;
                            let i = y * w + x;
                            if g[i].kind != 0 && z > g[i].depth + 0.0008 {
                                continue;
                            }
                            let alpha = (cov * 0.9).min(0.95);
                            let li = i - y0 * w;
                            part[li] = part[li] * (1.0 - alpha) + sg.ca.lerp(sg.cb, t) * alpha;
                        }
                    }
                }
            });
        }
    });
}

/// How far a mean-mesh point (cm) is inside the top: 0 bare skin, 1 cloth.
pub(crate) fn knit(p: Vec3) -> f32 {
    let neckline = 145.5 - 6.0 * (-(p.x / 8.0).powi(2)).exp() * if p.z > 0.0 { 1.0 } else { 0.3 };
    let d = neckline - p.y;
    if d < 0.0 { 0.0 } else { (d / 0.9).clamp(0.05, 1.0) }
}

/// What the picture shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum View {
    /// Head and shoulders, close by.
    #[default]
    Portrait,
    /// An 85 mm lens a metre away, as portraits are taken.
    Long,
    /// The face alone.
    Close,
    /// Left eye, cheek and nose wing.
    Macro,
    /// One eye.
    Eye,
    Body,
}

/// How closely shadows are drawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Shadows {
    /// One light with a shadow, for a face on the move.
    Draft,
    /// The same softness as `Fine` from coarser maps.
    Quick,
    #[default]
    Fine,
}

/// How a picture is taken, and how much work goes into it.
#[derive(Debug, Clone, PartialEq)]
pub struct Shot {
    pub view: View,
    pub width: usize,
    pub height: usize,
    /// The head's turn and nod (degrees).
    pub yaw: f32,
    pub pitch: f32,
    pub zoom: f32,
    /// Where the camera looks, right and up from the usual middle (metres).
    pub aim: [f32; 2],
    /// Height of the camera over what it looks at (metres).
    pub rise: Option<f32>,
    /// A camera of its own, such as the one a photograph was taken with, in
    /// place of the one `view`, `zoom`, `aim` and `rise` describe.
    pub camera: Option<Camera>,
    /// A close softbox and a dark room, in place of the studio.
    pub low_key: bool,
    /// Skin colour alone, unlit.
    pub flat: bool,
    /// Hairs on the scalp; 0 keeps the hair the scene has.
    pub strands: usize,
    /// How much thicker than real the hairs are, to cover with fewer.
    pub hair_width: f32,
    /// Samples per pixel, along each side.
    pub samples: usize,
    pub shadows: Shadows,
    /// Rays per vertex for the shade in folds; 0 keeps the scene's.
    pub ao_rays: usize,
}

impl Default for Shot {
    fn default() -> Self {
        Self {
            view: View::Portrait,
            width: 900,
            height: 1100,
            yaw: 0.0,
            pitch: 0.0,
            zoom: 1.0,
            aim: [0.0; 2],
            rise: None,
            camera: None,
            low_key: false,
            flat: false,
            strands: 100_000,
            hair_width: 1.0,
            samples: 2,
            shadows: Shadows::Fine,
            ao_rays: 48,
        }
    }
}

/// Where the head stands and the camera looks from.
#[derive(Debug, Clone, Copy)]
pub struct Stage {
    pub camera: Camera,
    /// The head's turn, about `centre`.
    pub turn: Mat3,
    pub centre: Vec3,
    /// Height of the crown (metres).
    pub top: f32,
    /// Nothing lower is drawn.
    pub cut: f32,
    whole: bool,
}

impl Stage {
    /// A point of the unturned head, as it stands before the camera.
    #[must_use]
    pub fn place(&self, p: Vec3) -> Vec3 {
        self.turn * (p - self.centre) + self.centre
    }
}

impl Scene {
    /// The skin's own colours and lines.
    pub(crate) fn look(&self) -> SkinLook {
        SkinLook {
            age_years: self.params.age_years,
            sex_spectrum: self.params.sex_spectrum,
            melanin: self.params.melanin,
            seed: self.params.seed,
            freckles: self.params.freckles,
            flush: self.params.flush,
            lip_colour: self.params.lip_colour,
            bare: self.params.bare,
            eye_shade: self.params.eye_shade,
            uneven: self.params.uneven,
            wrinkles: Wrinkles {
                smile: self.params.smile,
                brow_raise: self.params.brow_raise,
                frown: self.params.frown,
                squint: self.params.squint,
            },
            lash_line: if self.params.natural_lashes { 1.0 } else { 0.0 },
            makeup: self.params.makeup.for_face(&self.params),
            aged: self.params.aging.as_ref().map(|a| a.for_face(&self.params).skin()).unwrap_or_default(),
        }
    }

    /// Turns the head before the camera.
    pub fn stage(&mut self, shot: &Shot) -> Stage {
        // Head frame: top of the head and the face front.
        let top = self.pos.iter().map(|p| p.y).fold(f32::MIN, f32::max);
        let head_c = {
            let sel: Vec<Vec3> = self
                .pos
                .iter()
                .copied()
                .filter(|p| p.y > top - 0.24)
                .collect();
            if sel.is_empty() {
                Vec3::ZERO
            } else {
                let c = sel.iter().copied().sum::<Vec3>() / sel.len() as f32;
                Vec3::new(c.x, top - 0.115, c.z)
            }
        };
        // Yaw the body about the head centre (camera stays put).
        let rot = Mat3::from_rotation_y(shot.yaw.to_radians()) * Mat3::from_rotation_x(shot.pitch.to_radians());
        self.turn = rot * self.turn;
        self.turned_about = head_c;
        for p in &mut self.pos {
            *p = rot * (*p - head_c) + head_c;
        }
        for n in &mut self.nrm {
            *n = rot * *n;
        }
        for p in &mut self.mouth.positions {
            *p = rot * (*p - head_c) + head_c;
        }
        for n in &mut self.mouth.normals {
            *n = rot * *n;
        }
        let whole = shot.view == View::Body;
        let cut = if whole { -1.0 } else { top - 0.55 };
        let pos = &self.pos;
        self.tris.retain(|t| t.iter().any(|&v| pos[v as usize].y > cut));
        let front_z = self
            .pos
            .iter()
            .filter(|p| p.y > top - 0.25)
            .map(|p| p.z)
            .fold(f32::MIN, f32::max);
        let (target, focal, dist) = match shot.view {
            // Left eye, cheek and nose wing, about 7 cm across.
            View::Macro => (
                Vec3::new(head_c.x + 0.022, top - 0.135, front_z - 0.03),
                9.0,
                0.62,
            ),
            View::Close => (head_c + Vec3::new(0.0, -0.022, 0.0), 2.9, 0.62),
            View::Body => (Vec3::new(head_c.x, top * 0.52, head_c.z), 1.75, 3.6),
            // An 85 mm lens a metre away, as portraits are taken.
            View::Long => (Vec3::new(head_c.x, top - 0.112, head_c.z), 3.54, 0.99),
            View::Portrait | View::Eye => (head_c + Vec3::new(0.0, -0.035, 0.0), 1.75, 0.62),
        };
        // The long lens looks down a little: a relaxed head sits a few degrees lower
        // than the rest pose.
        let rise = shot.rise.unwrap_or(if shot.view == View::Long { 0.075 } else { 0.01 });
        let target = target + Vec3::new(shot.aim[0], shot.aim[1], 0.0);
        let camera = shot.camera.unwrap_or_else(|| {
            Camera::look(target + Vec3::new(0.0, rise, dist), target, focal * shot.zoom)
        });
        Stage { camera, turn: rot, centre: head_c, top, cut, whole }
    }

    /// Sets the eyes in, and plants lashes, brows and stubble.
    pub fn groom(&mut self, r: &FaceRig, controls: &FaceControls, stage: &mut Stage, shot: &Shot) {
        let mut eyes = r.eyes(&self.pos, stage.camera.eye);
        if shot.view == View::Eye {
            // One eye filling the frame, about 4 cm across.
            let e = eyes[0].centre + eyes[0].gaze * 0.004 + Vec3::new(0.0, 0.002, 0.0);
            stage.camera = Camera::look(e + Vec3::new(0.0, 0.004, 0.62), e, 15.0);
            eyes = r.eyes(&self.pos, stage.camera.eye);
        }
        controls.apply_eyes(&mut eyes);
        for eye in &mut eyes {
            self.params.dress_eye(eye);
        }
        for (eye, [side, up]) in eyes.iter_mut().zip(self.look) {
            let turn = Mat3::from_rotation_y((side * 33.0).to_radians())
                * Mat3::from_rotation_x((-up * 24.0).to_radians());
            eye.gaze = (turn * eye.gaze).normalize_or(eye.gaze);
        }
        let paint = self.params.makeup.for_face(&self.params);
        let mut strands: Vec<(HairStrand, Vec3)> = Vec::new();
        if self.params.natural_lashes {
            let grown = r.natural_lashes(&self.nrm, &eyes, self.params.sex_spectrum, self.params.seed);
            strands.extend(paint.lashes(grown, Vec3::new(0.032, 0.018, 0.012), self.params.seed));
            strands.extend(paint.false_lashes(r, &self.nrm, &eyes, self.params.seed));
        }
        for l in r.lashes(&self.pos, &self.nrm, &eyes, self.params.seed) {
            if self.params.natural_lashes {
                break;
            }
            let l = l.shortened(lash_length(self.params.sex_spectrum))
                .thickened(1.0 + 0.6 * self.params.lash_fullness);
            strands.push(paint.lash(l, Vec3::new(0.012, 0.009, 0.007)));
        }
        for b in r.stubble(&self.pos, &self.nrm, &self.params) {
            strands.push((b, brow_colour(self.params.hair_colour)));
        }
        strands.extend(self.params.beard.grow(
            &self.rest_cm[..self.face_n],
            &r.skin_faces,
            &self.pos,
            &self.nrm,
            self.params.hair_colour,
            self.params.seed,
        ));
        let pencilled = paint.brow_params(&self.params);
        let shade = self.params.brow_shade;
        let shade = if shade > 0.0 { 1.0 + 2.0 * shade } else { 1.0 + 0.7 * shade };
        let brow = paint.brow_paint(brow_colour(self.params.hair_colour) * shade);
        // Brows turn later than the hair does.
        let grey = if self.params.aging.is_some() { 0.75 * self.grey().powf(1.5) } else { 0.0 };
        for (i, b) in r.brows(&self.pos, &self.nrm, &pencilled, &eyes).into_iter().enumerate() {
            // Brows are darker than the hair, and dyed hair keeps natural brows.
            let turned = crate::aging::luck(self.params.seed ^ 0x6b10, i as u32) < grey;
            strands.push((b, if turned { paint.brow_paint(Vec3::new(0.40, 0.37, 0.33)) } else { brow }));
        }
        self.eyes = eyes.into_iter().collect();
        self.strands = strands;
    }

    /// Grows the scalp hair.
    pub fn grow_hair(&mut self, r: &FaceRig, height: f32, shot: &Shot) {
        self.hair_paint = None;
        if self.params.hair == HairStyle::None || shot.strands == 0 {
            return;
        }
        let rest = &self.rest_cm[..self.face_n];
        let hp = HairParams {
            style: self.params.hair,
            colour: self.params.hair_colour,
            grey: self.grey(),
            part: self.params.hair_part(),
            strands: shot.strands,
            dark_roots: self.params.dark_roots,
            loss: self.params.hair_loss(),
            seed: self.params.seed,
            edit: self.params.hair_edit.clone(),
        };
        self.hair_paint = Some(HairPaint::new(rest, &hp));
        if !self.hair_kept {
            let scalp = ScalpHair::new(rest, &r.skin_faces, shot.strands * 2, self.params.seed ^ 0xA11);
            self.hair_cover = scalp.cover();
            if let Some(plan) = hp.cut_plan() {
                for (c, q) in self.hair_cover.iter_mut().zip(rest) {
                    *c = c.min(plan.shadow(*q));
                }
            }
            for (c, q) in self.hair_cover.iter_mut().zip(rest) {
                *c *= 1.0 - hp.loss.bare(*q);
            }
            // Hair falls on a head that looks ahead, and then turns with it.
            let (turn, about) = (self.turn, self.turned_about);
            let ahead: Vec<Vec3> = self.pos.iter().map(|p| turn.transpose() * (*p - about) + about).collect();
            let facing: Vec<Vec3> = self.nrm.iter().map(|n| turn.transpose() * *n).collect();
            self.hair = scalp.grow(&ahead, &facing, &hp, height);
            for h in &mut self.hair {
                for p in &mut h.strand.points {
                    *p = turn * (*p - about) + about;
                }
                h.strand.root_width *= shot.hair_width;
                h.strand.tip_width *= shot.hair_width;
            }
        }
    }

    /// Sets the lights, their shadows and the shade in folds.
    pub fn light(&mut self, stage: &Stage, shot: &Shot) -> Vec<SkinLight> {
        // Shadows (skin + eyes) and AO from the shared skin shader.
        let mut all_pos = self.pos.clone();
        let mut all_tris = self.tris.clone();
        let mouth_base = all_pos.len();
        all_pos.extend_from_slice(&self.mouth.positions);
        all_tris.extend(
            self
                .mouth
                .indices
                .iter()
                .map(|t| t.map(|i| i + mouth_base as u32)),
        );
        for e in &self.eyes {
            let base = all_pos.len() as u32;
            all_pos.extend_from_slice(&e.positions);
            all_tris.extend(
                e.indices
                    .chunks_exact(3)
                    .map(|c| [c[0] + base, c[1] + base, c[2] + base]),
            );
        }
        let (sc, half) = if stage.whole {
            (Vec3::new(0.0, stage.top * 0.5, 0.0), stage.top * 0.6)
        } else {
            (stage.centre - Vec3::Y * 0.1, 0.36)
        };
        let mut lights = portrait_lights();
        if shot.low_key {
            // A close softbox at the front left, a weak fill and a rim, turning
            // with the camera. The softbox is several small lights, so shadows blur
            // with distance.
            let back = stage.camera.basis.col(2);
            let turn = back.x.atan2(back.z);
            let at = |deg: f32, up: f32| {
                let a = turn + deg.to_radians();
                Vec3::new(a.sin(), up, a.cos()).normalize()
            };
            let key = at(-45.0, 0.61);
            let (kx, ky) = (Vec3::Y.cross(key).normalize(), key.cross(Vec3::Y.cross(key)).normalize());
            let n = if shot.shadows == Shadows::Draft { 1 } else { 9 };
            let fill = SkinLight { dir: at(60.0, 0.11), colour: Vec3::splat(0.24), soft: 6, shadow: None };
            let rim = SkinLight { dir: at(165.0, 0.55), colour: Vec3::splat(0.3), soft: 3, shadow: None };
            self.ambient = 0.4;
            lights = (0..n)
                .map(|i| {
                    let r = if n == 1 { 0.0 } else { 0.23 * ((i as f32 + 0.5) / n as f32).sqrt() };
                    let a = i as f32 * 2.399_963;
                    SkinLight {
                        dir: (key + (kx * a.cos() + ky * a.sin()) * r).normalize(),
                        colour: Vec3::splat(1.25 / n as f32),
                        soft: 4,
                        shadow: None,
                    }
                })
                .chain([fill, rim])
                .collect();
        }
        if self.mouth_ao.len() != self.mouth.positions.len() {
            self.mouth_ao = vec![1.0; self.mouth.positions.len()];
        }
        let coarser = match shot.shadows {
            Shadows::Fine => 1,
            Shadows::Quick => 2,
            Shadows::Draft => 4,
        };
        let res = if shot.low_key { 1536 } else { 3072 } / coarser;
        for l in &mut lights {
            l.soft = (l.soft / coarser as i32).max(1);
        }
        let casting = if shot.shadows == Shadows::Draft { 1 } else { lights.len() };
        for some in lights[..casting].chunks_mut(threads()) {
            std::thread::scope(|scope| {
                for l in some {
                    let (pos, tris) = (&all_pos, &all_tris);
                    scope.spawn(move || {
                        l.shadow = Some(DepthMap::build(pos, tris, l.dir, sc, half, res));
                    });
                }
            });
        }
        if !self.hair.is_empty() && !self.hair_kept {
            // Opacity one hair adds to a texel (hair width / texel size).
            let dens = 0.00007 / (2.0 * half / 1024.0) * 1.5;
            if let Some(key) = lights.first() {
                self.hair_key = Some(HairOpacityMap::build(
                    &self.hair,
                    key.dir,
                    sc,
                    half,
                    1024,
                    dens,
                ));
            }
            self.hair_sky = Some(HairOpacityMap::build(
                &self.hair,
                Vec3::new(0.15, 1.0, 0.35).normalize(),
                sc,
                half,
                512,
                dens * 2.0,
            ));
        }
        if !self.before && shot.ao_rays > 0 && !self.stopped() {
            let mut nrm = self.nrm.clone();
            nrm.extend_from_slice(&self.mouth.normals);
            nrm.resize(all_pos.len(), Vec3::Z);
            let mut active: Vec<bool> = self.pos.iter().map(|p| p.y > stage.cut).collect();
            active.resize(mouth_base + self.mouth.positions.len(), true);
            active.resize(all_pos.len(), false);
            let ao = ambient_occlusion(&all_pos, &nrm, &all_tris, sc, half, &active, shot.ao_rays, 1024);
            self.mouth_ao = ao[mouth_base..mouth_base + self.mouth.positions.len()].to_vec();
            self.ao = ao[..self.pos.len()].to_vec();
        }

        lights
    }

    /// Colours every sample: skin, eyes and mouth, without hair.
    #[must_use]
    pub fn shade(&self, cam: &Camera, lights: &[SkinLight], shot: &Shot) -> (Vec<Vec3>, Vec<Sample>) {
        let teeth = self.params.teeth_now();
        let (enamel, gums) = (teeth.enamel(), teeth.gums());
        let (w, h, ss) = (shot.width, shot.height, shot.samples);
        let (gw, gh) = (w.saturating_mul(ss), h.saturating_mul(ss));
        if gw == 0 || gh == 0 {
            return (Vec::new(), Vec::new());
        }
        let mut g = vec![
            Sample {
                depth: f32::INFINITY,
                ..Default::default()
            };
            gw * gh
        ];
        raster_gbuf(&mut g, gw, gh, cam, &self.pos, &self.tris, 1);
        raster_gbuf(
            &mut g,
            gw,
            gh,
            cam,
            &self.mouth.positions,
            &self.mouth.indices,
            4,
        );
        let eye_tris: Vec<Vec<[u32; 3]>> = self
            .eyes
            .iter()
            .map(|e| {
                e.indices
                    .chunks_exact(3)
                    .map(|c| [c[0], c[1], c[2]])
                    .collect()
            })
            .collect();
        for (k, e) in self.eyes.iter().enumerate() {
            raster_gbuf(
                &mut g,
                gw,
                gh,
                cam,
                &e.positions,
                &eye_tris[k],
                2 + k as u8,
            );
        }
        let look = self.look();
        let lm = FaceLandmarks::default();
        let mut img = vec![Vec3::ZERO; gw * gh];
        let rows_per = gh.div_ceil(threads());
        std::thread::scope(|sc| {
            for (ci, chunk) in img.chunks_mut(rows_per * gw).enumerate() {
                let (scene, cam, lights, g, look, lm, tris, eye_tris, mouth_ao) = (
                    self, cam, lights, &g, &look, &lm, &self.tris, &eye_tris, &self.mouth_ao,
                );
                sc.spawn(move || {
                    for (j, px) in chunk.iter_mut().enumerate() {
                        let idx = ci * rows_per * gw + j;
                        let (x, y) = (idx % gw, idx / gw);
                        if x == 0 && scene.stopped() {
                            return;
                        }
                        let sm = g[idx];
                        *px = match sm.kind {
                            0 => {
                                let t = y as f32 / gh as f32;
                                let r =
                                    ((x as f32 / gw as f32 - 0.5).powi(2) + (t - 0.4).powi(2)).sqrt();
                                Vec3::new(0.11, 0.1, 0.1) * (1.0 - r * 0.9).max(0.25)
                                    + Vec3::new(0.02, 0.02, 0.025)
                            }
                            1 => {
                                shade_skin_px(scene, cam, lights, tris[sm.tri as usize], sm.b, look, lm)
                            }
                            4 => {
                                let m = &scene.mouth;
                                let t = m.indices[sm.tri as usize];
                                let f = |v: &[Vec3]| {
                                    v[t[0] as usize] * sm.b[0]
                                        + v[t[1] as usize] * sm.b[1]
                                        + v[t[2] as usize] * sm.b[2]
                                };
                                let fs = |v: &[f32]| {
                                    v[t[0] as usize] * sm.b[0]
                                        + v[t[1] as usize] * sm.b[1]
                                        + v[t[2] as usize] * sm.b[2]
                                };
                                let p = f(&m.positions);
                                let v = (cam.eye - p).normalize();
                                let mut n = f(&m.normals).normalize_or(Vec3::Z);
                                if n.dot(v) < 0.0 {
                                    n = -n;
                                }
                                let mat = m.material[sm.tri as usize];
                                let tint = match mat {
                                    MouthMaterial::Enamel => enamel,
                                    MouthMaterial::Gum => gums,
                                    _ => Vec3::ONE,
                                };
                                shade_mouth_tinted(
                                    mat,
                                    p,
                                    n,
                                    v,
                                    f(&m.rest_cm),
                                    fs(&m.edge),
                                    fs(mouth_ao),
                                    lights,
                                    |n| studio_sky(n) * scene.ambient,
                                    tint,
                                )
                            }
                            k => {
                                let e = &scene.eyes[(k - 2) as usize];
                                let t = eye_tris[(k - 2) as usize][sm.tri as usize];
                                let p = e.positions[t[0] as usize] * sm.b[0]
                                    + e.positions[t[1] as usize] * sm.b[1]
                                    + e.positions[t[2] as usize] * sm.b[2];
                                let v = (cam.eye - p).normalize();
                                shade_eye(
                                    e,
                                    p,
                                    v,
                                    lights,
                                    |n| studio_sky(n) * scene.ambient,
                                    scene.params.iris,
                                    scene.params.seed,
                                )
                            }
                        };
                    }
                });
            }
        });
        (img, g)
    }

    /// Draws the picture: `width` x `height` pixels of 8-bit RGB.
    #[must_use]
    pub fn draw(&mut self, rig: Option<&FaceRig>, controls: &FaceControls, height: f32, shot: &Shot) -> Vec<u8> {
        self.draw_staged(rig, controls, height, shot).0
    }

    /// [`Scene::draw`], and where the head stood.
    #[must_use]
    pub fn draw_staged(
        &mut self,
        rig: Option<&FaceRig>,
        controls: &FaceControls,
        height: f32,
        shot: &Shot,
    ) -> (Vec<u8>, Stage) {
        let mut stage = self.stage(shot);
        if let Some(r) = rig {
            self.groom(r, controls, &mut stage, shot);
            self.grow_hair(r, height, shot);
        }
        let lights = self.light(&stage, shot);
        let (mut img, g) = self.shade(&stage.camera, &lights, shot);
        let (cam, lights, look) = (&stage.camera, &lights[..], self.look());
        let (gw, gh) = (shot.width * shot.samples, shot.height * shot.samples);
        if shot.flat {
            // Skin colour alone, unlit.
            for (px, sm) in img.iter_mut().zip(&g) {
                *px = Vec3::ZERO;
                let t = self.tris.get(sm.tri as usize).copied().unwrap_or_default();
                if sm.kind == 1 && t.iter().all(|&i| (i as usize) < self.face_n) {
                    let rest: Vec3 = (0..3).map(|k| self.rest_cm[t[k] as usize] * sm.b[k]).sum();
                    *px = skin_albedo(rest, &self.region_at(t, sm.b), &look);
                }
            }
        } else if !self.before {
            draw_hair(&mut img, &g, gw, gh, cam, lights, self);
            draw_strands(&mut img, &g, gw, gh, cam, lights, self);
        }
        (develop(&img, shot), stage)
    }
}

/// Averages the samples and turns light into 8-bit colour.
#[must_use]
pub fn develop(img: &[Vec3], shot: &Shot) -> Vec<u8> {
    let (w, h, ss) = (shot.width, shot.height, shot.samples);
    if w == 0 || h == 0 || ss == 0 {
        return Vec::new();
    }
    let gw = w.saturating_mul(ss);
    let gh = h.saturating_mul(ss);
    if img.len() < gw.saturating_mul(gh) {
        return Vec::new();
    }
    let mut bytes = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            let mut acc = Vec3::ZERO;
            for sy in 0..ss {
                for sx in 0..ss {
                    acc += img[(y * ss + sy) * gw + x * ss + sx];
                }
            }
            let c = acc / (ss * ss) as f32;
            let c = if shot.flat {
                c
            } else if shot.low_key {
                let c = aces(c * 0.62);
                Vec3::splat(c.dot(Vec3::new(0.21, 0.72, 0.07))).lerp(c, 0.84)
            } else {
                aces(c * 0.8)
            };
            bytes.extend([encode_srgb(c.x), encode_srgb(c.y), encode_srgb(c.z)]);
        }
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn portrait_guards_empty_lights_empty_strands_and_zero_dims() {
        let cam = Camera::look(Vec3::new(0.0, 0.0, 1.0), Vec3::ZERO, 1.5);
        let mut scene = Scene::default();
        scene.strands.push((
            HairStrand {
                points: Vec::new(),
                root_width: 0.001,
                tip_width: 0.0005,
            },
            Vec3::splat(0.2),
        ));
        scene.strands.push((
            HairStrand {
                points: vec![Vec3::ZERO],
                root_width: 0.001,
                tip_width: 0.0005,
            },
            Vec3::splat(0.2),
        ));

        // 0 dims in raster_gbuf, draw_strands, draw_hair, shade, develop must not panic.
        let mut g_empty: Vec<Sample> = Vec::new();
        let mut img_empty: Vec<Vec3> = Vec::new();
        raster_gbuf(
            &mut g_empty,
            0,
            0,
            &cam,
            &[Vec3::ZERO, Vec3::X, Vec3::Y],
            &[[0, 1, 2]],
            1,
        );
        draw_strands(&mut img_empty, &g_empty, 0, 0, &cam, &[], &scene);
        draw_hair(&mut img_empty, &g_empty, 0, 0, &cam, &[], &scene);

        let shot_zero_w = Shot {
            width: 0,
            height: 8,
            samples: 1,
            ..Shot::default()
        };
        let (img, g) = scene.shade(&cam, &[], &shot_zero_w);
        assert!(img.is_empty() && g.is_empty());
        assert!(develop(&img, &shot_zero_w).is_empty());

        let shot_zero_h = Shot {
            width: 8,
            height: 0,
            samples: 2,
            ..Shot::default()
        };
        let (img, g) = scene.shade(&cam, &[], &shot_zero_h);
        assert!(img.is_empty() && g.is_empty());
        assert!(develop(&img, &shot_zero_h).is_empty());

        let shot_zero_ss = Shot {
            width: 8,
            height: 8,
            samples: 0,
            ..Shot::default()
        };
        let (img, g) = scene.shade(&cam, &[], &shot_zero_ss);
        assert!(img.is_empty() && g.is_empty());
        assert!(develop(&img, &shot_zero_ss).is_empty());

        // Non-zero dims with empty lights + empty/1-point strand.points must not panic.
        let mut img = vec![Vec3::ZERO; 16];
        let g = vec![Sample::default(); 16];
        draw_strands(&mut img, &g, 4, 4, &cam, &[], &scene);
        let lights = portrait_lights();
        draw_strands(&mut img, &g, 4, 4, &cam, &lights, &scene);
        draw_hair(&mut img, &g, 4, 4, &cam, &[], &scene);
    }
}
