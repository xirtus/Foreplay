// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Headless CPU portrait of a Persona face: learned head shape, real eyes,
//! lashes, brows and procedural skin detail, lit by Persona's shared skin
//! shader ([`foreplay_persona::skin_shading`]). Needs no GPU.
//!
//! `cargo run --release -p foreplay-persona --example persona_face_portrait -- \
//!     OUT.ppm --pssp mhr_lod0_face.pssp [--face N] [--yaw DEG] [--size W H] \
//!     [--close | --long | --macro | --body] [--age Y] [--smile S] [--head i=v,...] [--sculpt name=v,...] \
//!     [--detail makehuman_detail.psdm --lod1 mhr_lod1_body20.pssp]`
//!
//! `--detail` puts the face on the detail mesh's body (real toes and
//! fingers) via [`foreplay_persona::face_space::attach_head`].
//! `--scan SEED|FILE` shapes a lod0 face from Google GNM's head scans
//! ([`foreplay_people::ScanFaces`]) instead of `--cast`'s or `--face`'s own;
//! `--scan-cast NAME` draws one of [`foreplay_people::SCAN_CAST`],
//! `--scan-expr Happy=0.8` adds a scanned expression, `--tone 0..1` sets the
//! skin of a `--person`.
//! `--control TEXT` changes any part of the face, for example
//! `brow_up=0.5,eye_apart:l=0.3,@nose_tip=0/0.2/0` ([`FaceControls::parse`]).
//! `--before LOD1.pssp` renders the same framing the way Persona drew faces
//! before the faces work (lod1 mesh, flat albedo, no eyes or detail).

use std::io::Write as _;

use bevy_math::{Mat3, Vec3};
use foreplay_people::ScanExpression;
use foreplay_people::basis::{Basis, head_size_offset};
use foreplay_people::{Expression, FaceMuscles, Motion, Person, PersonRecipe};
use foreplay_persona::face_build::{FaceBuild, FaceShift};
use foreplay_persona::face_tissue::{FaceTissue, SCANNED};
use foreplay_persona::face_control::{FaceControls, FaceMesh};
use foreplay_persona::face_cast::{CastMember, cast_member};
use foreplay_persona::people_bridge::{FACE_LOOKS, HeadCarry, lash_length, look_sculpt, people_params, persona_person, scan_person_params, shape_space};
use foreplay_persona::detail_mesh::PersonaDetailMesh;
use foreplay_persona::face_detail::{
    FaceLandmarks, RegionSample, SkinLook, detail_normal, skin_albedo, skin_cavity, skin_roughness,
};
use foreplay_persona::face_space::{
    FaceParams, FaceRig, attach_head, face_preset, neck_cut_height, vertex_normals,
};
use foreplay_persona::mouth::{MouthMesh, MouthRig};
use foreplay_persona::scalp_hair::{
    GrownStrand, HairOpacityMap, HairParams, HairStyle, ScalpHair, brow_colour, shade_hair,
};
use foreplay_persona::skin_shading::{
    DepthMap, SkinLight, SkinPoint, aces, ambient_occlusion, encode_srgb, portrait_lights,
    shade_eye, shade_mouth, shade_skin, studio_sky,
};
use foreplay_persona::{
    EyeGlobe, FaceHairStrand as HairStrand, PersonaBodyPreset, PersonaShapeSpace,
    preset_coefficients,
};

#[derive(Clone, Copy)]
struct Camera {
    eye: Vec3,
    basis: Mat3,
    focal: f32,
}

impl Camera {
    fn look(eye: Vec3, target: Vec3, focal: f32) -> Self {
        let back = (eye - target).normalize();
        let right = Vec3::Y.cross(back).normalize();
        let up = back.cross(right);
        Self {
            eye,
            basis: Mat3::from_cols(right, up, back),
            focal,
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

#[derive(Clone, Copy, Default)]
struct Sample {
    depth: f32,
    kind: u8, // 0 bg, 1 skin, 2 eye L, 3 eye R
    tri: u32,
    b: [f32; 3],
}

struct Scene {
    pos: Vec<Vec3>,
    nrm: Vec<Vec3>,
    /// Rest frame (cm) for the face vertices (the first `face_n`).
    rest_cm: Vec<Vec3>,
    face_n: usize,
    ao: Vec<f32>,
    regions: Option<foreplay_persona::face_space::FaceRegions>,
    eyes: Vec<EyeGlobe>,
    strands: Vec<(HairStrand, Vec3)>,
    params: FaceParams,
    before: bool,
    hair: Vec<GrownStrand>,
    /// Colour of a plain scoop-neck top, if worn.
    top: Option<Vec3>,
    /// Per head vertex: how much hair covers the skin.
    hair_cover: Vec<f32>,
    hair_key: Option<HairOpacityMap>,
    hair_sky: Option<HairOpacityMap>,
    /// Teeth, gums, tongue and mouth cavity.
    mouth: MouthMesh,
    /// Strength of the sky light.
    ambient: f32,
}

impl Scene {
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
        detail_normal(n, rest, w1, w2, &r, look, lm)
    } else {
        n
    };
    let pt = SkinPoint {
        p,
        n,
        nd,
        albedo: {
            let a = skin_albedo(rest, &r, look);
            if let Some(top) = s.top.filter(|_| on_face && knit(rest) > 0.0) {
                // Knit top: matte cloth, darker in the collar's rib.
                top * (0.8 + 0.2 * knit(rest))
            } else if s.hair.is_empty() || !on_face {
                a
            } else {
                // Dense hair darkens the scalp it grows from.
                let w: f32 = (0..3).map(|k| s.hair_cover[t[k] as usize] * b[k]).sum();
                let scalp = (s.params.hair_colour * 0.7)
                    .lerp(Vec3::new(0.05, 0.036, 0.03), 0.8 * s.params.dark_roots);
                a.lerp(scalp, 0.8 * w)
            }
        },
        roughness: if s.top.is_some() && on_face && knit(rest) > 0.0 {
            0.95
        } else {
            skin_roughness(&r, look)
        },
        ao,
        cavity: skin_cavity(rest, &r, look),
        thin: r.ears * 0.6 + r.nose * 0.1,
    };
    let c = shade_skin(&pt, v, lights, |n| studio_sky(n) * s.ambient);
    match (&s.hair_key, &s.hair_sky) {
        (Some(k), Some(sk)) => {
            let tk = k.transmittance(p + n * 0.001);
            let ts = sk.transmittance(p + n * 0.001);
            c * (0.25 + 0.5 * tk + 0.25 * ts)
        }
        _ => c,
    }
}

fn raster_gbuf(
    g: &mut [Sample],
    w: usize,
    h: usize,
    cam: &Camera,
    pos: &[Vec3],
    tris: &[[u32; 3]],
    kind: u8,
) {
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

fn draw_strands(
    img: &mut [Vec3],
    g: &[Sample],
    w: usize,
    h: usize,
    cam: &Camera,
    lights: &[SkinLight],
    s: &Scene,
) {
    let key = &lights[0];
    let pxs = cam.focal * h as f32;
    for (strand, col) in &s.strands {
        let n = strand.points.len();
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
fn draw_hair(
    img: &mut [Vec3],
    g: &[Sample],
    w: usize,
    h: usize,
    cam: &Camera,
    lights: &[SkinLight],
    s: &Scene,
) {
    if s.hair.is_empty() {
        return;
    }
    let pxs = cam.focal * h as f32;
    // (depth, ax, ay, bx, by, wa, wb, za, zb, colour)
    struct Seg {
        a: (f32, f32, f32),
        b: (f32, f32, f32),
        wa: f32,
        wb: f32,
        c: Vec3,
    }
    let mut work: Vec<(usize, usize)> = Vec::new();
    for (si, st) in s.hair.iter().enumerate() {
        for k in 0..st.strand.points.len() - 1 {
            work.push((si, k));
        }
    }
    let shade = |&(si, k): &(usize, usize)| -> Option<Seg> {
        let st = &s.hair[si];
        let pts = &st.strand.points;
        let n = pts.len();
        let (pa, pb) = (pts[k], pts[k + 1]);
        let a = cam.project(pa, w, h)?;
        let b = cam.project(pb, w, h)?;
        let t0 = k as f32 / (n - 1) as f32;
        let t1 = (k + 1) as f32 / (n - 1) as f32;
        let wid = |t: f32| st.strand.root_width + (st.strand.tip_width - st.strand.root_width) * t;
        let pm = (pa + pb) * 0.5;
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
        let tang = ((pb - pa).normalize_or(Vec3::Y) + jit).normalize_or(Vec3::Y);
        let v = (cam.eye - pm).normalize();
        let tk = s.hair_key.as_ref().map_or(1.0, |m| m.transmittance(pm));
        let tsky = s.hair_sky.as_ref().map_or(1.0, |m| m.transmittance(pm));
        let mut c = Vec3::ZERO;
        for (li, l) in lights.iter().enumerate() {
            let head = l
                .shadow
                .as_ref()
                .map_or(1.0, |m| m.visibility(pm, 0.002, 1));
            let through = if li == 0 { tk } else { 0.35 + 0.65 * tsky };
            c += shade_hair(tang, v, l.dir, l.colour, head * through, colour);
        }
        // Sky and bounce inside the hair volume.
        c += colour.powf(0.8) * studio_sky(Vec3::Y) * (0.25 + 0.75 * tsky) * 0.6;
        Some(Seg {
            a,
            b,
            wa: wid(t0) * pxs / a.2,
            wb: wid(t1) * pxs / b.2,
            c,
        })
    };
    let nt = 4;
    let chunk = work.len().div_ceil(nt);
    let mut segs: Vec<Seg> = std::thread::scope(|sc| {
        let hs: Vec<_> = work
            .chunks(chunk.max(1))
            .map(|ch| sc.spawn(move || ch.iter().filter_map(shade).collect::<Vec<Seg>>()))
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
                for sg in segs {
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
                            part[li] = part[li] * (1.0 - alpha) + sg.c * alpha;
                        }
                    }
                }
            });
        }
    });
}

fn read_pssp(path: &str) -> PersonaShapeSpace {
    PersonaShapeSpace::from_bytes(&std::fs::read(path).expect("read pssp")).expect("pssp")
}

/// How far a mean-mesh point (cm) is inside the top: 0 bare skin, 1 cloth.
fn knit(p: Vec3) -> f32 {
    let neckline = 145.5 - 6.0 * (-(p.x / 8.0).powi(2)).exp() * if p.z > 0.0 { 1.0 } else { 0.3 };
    let d = neckline - p.y;
    if d < 0.0 { 0.0 } else { (d / 0.9).clamp(0.05, 1.0) }
}

/// A scanned face: a seed, or a file with its numbers.
fn scan_numbers(s: &str, sex: f32) -> Vec<f32> {
    // `cast:NAME`, someone from the house cast.
    if let Some(c) = s.strip_prefix("cast:").and_then(cast_member) {
        return c.face().scan.expect("a scanned cast member").to_vec();
    }
    if let Ok(seed) = s.parse() {
        return foreplay_people::ScanFaces::builtin().random(seed, sex, 0.85);
    }
    let text = std::fs::read_to_string(s).expect("scan face file");
    let numbers = text.split_whitespace().map(|x| x.parse().expect("a number"));
    numbers.collect()
}

/// The fine head with a person's own muscles at work: MHR's shapes at full
/// detail, plus what this person's tissue changes about them.
fn act_out(sp: &PersonaShapeSpace, own: &FaceTissue, m: &FaceMuscles, head: &[Vec3], height: f32) -> Vec<Vec3> {
    let k = height * 100.0 / foreplay_persona::face_sculpt::MEAN_HEIGHT_CM;
    let w = own.weights(m);
    let mut fine = w;
    for k in SCANNED {
        fine[k] = 0.0;
    }
    let basis = Basis::builtin();
    // This head on the game mesh: each vertex goes where its place on the
    // fine mesh went.
    let to_fine = |p: &[f32; 3]| {
        let p = Vec3::from(*p);
        let near = |a: &&usize, b: &&usize| {
            sp.mean[**a].distance_squared(p).total_cmp(&sp.mean[**b].distance_squared(p))
        };
        let all: Vec<usize> = (0..head.len()).filter(|&i| (sp.mean[i].y - p.y).abs() < 0.004).collect();
        all.iter().min_by(near).map_or(p * k, |&i| p * k + head[i] - sp.mean[i] * k)
    };
    let rest: Vec<[f32; 3]> = basis
        .base
        .iter()
        .map(|p| if p[1] > 1.4 { to_fine(p).to_array() } else { (Vec3::from(*p) * k).to_array() })
        .collect();
    let shapes = own.shapes(&rest, k);
    let mut change = vec![[0.0; 3]; basis.base.len()];
    shapes.add_into(&mut change, &w, 1.0);
    basis.expressions.add_into(&mut change, &fine, -1.0);
    let change = HeadCarry::new(&sp.mean, &sp.faces).apply(&change);
    let moved = sp.evaluate_with_face(&[], &[], &fine, height);
    let still = sp.evaluate_with_face(&[], &[], &[], height);
    let mut out = head.to_vec();
    for (i, o) in out.iter_mut().enumerate() {
        *o += moved[i] - still[i] + change[i] * k;
    }
    out
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let out = args[1].clone();
    let mut space: Option<PersonaShapeSpace> = None;
    let mut before: Option<PersonaShapeSpace> = None;
    let mut lod1: Option<PersonaShapeSpace> = None;
    let mut detail: Option<PersonaDetailMesh> = None;
    let mut face = 0usize;
    // Someone from the house cast, by name.
    let mut cast: Option<&CastMember> = None;
    let mut recipe: Option<PersonRecipe> = None;
    let mut scan: Option<String> = None;
    let mut tone: Option<f32> = None;
    // Someone from the named scanned people.
    let mut named: Option<&foreplay_people::ScanPerson> = None;
    let mut scan_expression: Option<(ScanExpression, f32)> = None;
    let mut expression = Expression::Neutral;
    let mut controls = FaceControls::default();
    let mut build: Vec<(String, f32)> = Vec::new();
    let mut act: Option<FaceMuscles> = None;
    let mut tissue: Option<String> = None;
    let mut yaw = 0.0_f32;
    let mut pitch = 0.0_f32;
    let mut camera_rise: Option<f32> = None;
    let mut zoom = 1.0_f32;
    let (mut w, mut h) = (900usize, 1100usize);
    let mut view = "portrait";
    let mut over: Vec<(String, String)> = Vec::new();
    let mut hair_override: Option<HairStyle> = None;
    let mut n_strands = 100_000usize;
    let mut i = 2;
    while i < args.len() {
        let a = args[i].as_str();
        let v = args.get(i + 1).cloned().unwrap_or_default();
        match a {
            "--pssp" => space = Some(read_pssp(&v)),
            "--before" => before = Some(read_pssp(&v)),
            "--lod1" => lod1 = Some(read_pssp(&v)),
            "--detail" => {
                detail = Some(
                    PersonaDetailMesh::from_bytes(&std::fs::read(&v).expect("read psdm"))
                        .expect("psdm"),
                )
            }
            "--person" => {
                let mut r = PersonRecipe::random(v.parse().unwrap_or(1));
                r.variety = 0.4;
                recipe = Some(r);
            }
            "--scan" => {
                scan = Some(v.clone());
            }
            "--scan-cast" => {
                named = Some(foreplay_people::scan_person(&v).expect("scan cast name"));
            }
            "--tone" => tone = v.parse().ok(),
            "--cast" => {
                cast = Some(cast_member(&v).expect("cast name"));
            }
            "--expr" => {
                expression = Expression::ALL
                    .into_iter()
                    .find(|e| format!("{e:?}").eq_ignore_ascii_case(&v))
                    .expect("expression name");
            }
            "--scan-expr" => {
                let (name, amount) = v.split_once('=').unwrap_or((v.as_str(), "1"));
                let e = ScanExpression::ALL
                    .into_iter()
                    .find(|e| format!("{e:?}").eq_ignore_ascii_case(name))
                    .expect("scanned expression name");
                scan_expression = Some((e, amount.parse().expect("amount")));
            }
            // An expression by the person's own muscles, `Smile=0.8`: see
            // `face_tissue`. `--tissue SEED` picks whose, `average` nobody's.
            "--act" => {
                let (name, amount) = v.split_once('=').unwrap_or((&v, "1"));
                let e = Expression::ALL.into_iter().find(|e| e.name().replace('_', "").eq_ignore_ascii_case(name));
                let full = e.expect("expression name").muscles();
                act = Some(FaceMuscles::default().lerp(&full, amount.parse().expect("amount")));
            }
            "--tissue" => tissue = Some(v.clone()),
            // Another build for the same face: see `face_build`.
            "--build" => {
                for part in v.split(',') {
                    let (name, value) = part.split_once('=').expect("name=value");
                    build.push((name.to_string(), value.parse().expect("number")));
                }
            }
            // Any face control, dragged point or pin: see `face_control`.
            "--control" => {
                let more = FaceControls::parse(&v).expect("face controls");
                controls.add_from(&more, 1.0);
            }
            "--face" => face = v.parse().unwrap_or(0),
            "--pitch" => pitch = v.parse().unwrap_or(0.0),
            "--zoom" => zoom = v.parse().unwrap_or(1.0),
            "--rise" => camera_rise = v.parse().ok(),
            "--yaw" => yaw = v.parse().unwrap_or(0.0),
            "--size" => {
                w = v.parse().unwrap_or(900);
                h = args.get(i + 2).and_then(|x| x.parse().ok()).unwrap_or(1100);
                i += 1;
            }
            "--hair" => {
                hair_override = HairStyle::parse(&v);
                if hair_override.is_none() {
                    eprintln!("unknown hair style {v}");
                }
            }
            "--strands" => n_strands = v.parse().unwrap_or(n_strands),
            "--close" | "--macro" | "--body" | "--eye" | "--long" => {
                view = match a {
                    "--close" => "close",
                    "--macro" => "macro",
                    "--eye" => "eye",
                    "--long" => "long",
                    _ => "body",
                };
                i += 1;
                continue;
            }
            _ => over.push((a.trim_start_matches("--").to_string(), v)),
        }
        i += 2;
    }
    let mut params = face_preset(face);
    let mut cast_scan = false;
    if let Some(c) = cast {
        params = c.params();
        if scan.is_none() && c.face().scan.is_some() {
            scan = Some(format!("cast:{}", c.name));
            cast_scan = true;
        }
    }
    // A generated game person (seed) instead of a hand-made face preset.
    let mut person: Option<Person> = recipe.map(|mut r| {
        let seed = scan.as_ref().and_then(|s| s.parse().ok());
        if let Some(seed) = seed {
            r = PersonRecipe::random_scanned(seed);
            r.variety = 0.4;
        }
        r.skin_tone = tone.unwrap_or(r.skin_tone);
        let made = match &scan {
            Some(_) if seed.is_some() => Person::new(&r),
            Some(s) => {
                r.scan_face = 1.0;
                Person::with_scan_face(&r, &scan_numbers(s, r.sex))
            }
            None => persona_person(&r),
        };
        made.expect("person")
    });
    if let Some(p) = named {
        person = Some(p.person().expect("person"));
    }
    if let Some(p) = &person {
        params = people_params(p);
        space = Some(shape_space().clone());
    }
    if let (Some(who), Some(p)) = (named, &person) {
        params = scan_person_params(who, p);
    }
    if let Some(hs) = hair_override {
        params.hair = hs;
    }
    let mut top = person
        .as_ref()
        .map(|p| Vec3::from(p.outfit.top))
        .or(cast.map(|c| Vec3::from(c.top)));
    let mut low_key = false;
    let mut flat = false;
    let mut obj: Option<String> = None;
    let mut cc0 = cast.map_or(0.0, |c| c.face().sculpted_head);
    for (k, v) in &over {
        match k.as_str() {
            "look" => {
                let l = FACE_LOOKS.iter().find(|l| l.name == v).expect("look name");
                params.sculpt = look_sculpt(l, 1.0);
                cc0 = l.sculpted_head;
            }
            "obj" => obj = Some(v.clone()),
            "light" => {
                low_key = v == "low";
                flat = v == "none";
            }
            "cc0" => cc0 = v.parse().unwrap_or(0.0),
            "top_rgb" => {
                let c: Vec<f32> = v.split(',').filter_map(|x| x.parse().ok()).collect();
                if let [r, g, b] = c[..] {
                    top = Some(Vec3::new(r, g, b));
                }
            }
            "hair_rgb" => {
                let c: Vec<f32> = v.split(',').filter_map(|x| x.parse().ok()).collect();
                if let [r, g, b] = c[..] {
                    params.hair_colour = Vec3::new(r, g, b);
                }
            }
            "iris" => {
                params.iris = match v.as_str() {
                    "blue" => foreplay_persona::IrisColour::Blue,
                    "green" => foreplay_persona::IrisColour::Green,
                    "hazel" => foreplay_persona::IrisColour::Hazel,
                    _ => foreplay_persona::IrisColour::Brown,
                }
            }
            "eyes" => {
                params.eye_shape = foreplay_persona::lid_shape::EyeShape::parse(v).expect("almond, level or round");
            }
            "age" => params.age_years = v.parse().unwrap_or(params.age_years),
            "smile" => params.smile = v.parse().unwrap_or(params.smile),
            "lids" => params.lid_rest = v.parse().unwrap_or(params.lid_rest),
            "melanin" => params.melanin = v.parse().unwrap_or(params.melanin),
            "sex" => params.sex_spectrum = v.parse().unwrap_or(params.sex_spectrum),
            "brow_raise" => params.brow_raise = v.parse().unwrap_or(0.0),
            "frown" => params.frown = v.parse().unwrap_or(0.0),
            "squint" => params.squint = v.parse().unwrap_or(0.0),
            "freckles" => params.freckles = v.parse().unwrap_or(0.0),
            "brows" => params.brow_fullness = v.parse().unwrap_or(0.0),
            "brow_shape" => {
                let c: Vec<f32> = v.split(',').filter_map(|x| x.parse().ok()).collect();
                if let [height, arch, drop, thickness, density] = c[..] {
                    params.brow_shape = Some(foreplay_persona::face_space::BrowShape {
                        height,
                        arch,
                        drop,
                        thickness,
                        density,
                    });
                }
            }
            "lashes" => params.lash_fullness = v.parse().unwrap_or(0.0),
            "flush" => params.flush = v.parse().unwrap_or(0.0),
            "lip_colour" => params.lip_colour = v.parse().unwrap_or(0.0),
            "eye_shade" => params.eye_shade = v.parse().unwrap_or(0.0),
            "bare" => params.bare = v.parse().unwrap_or(0.0),
            "dark_roots" => params.dark_roots = v.parse().unwrap_or(0.0),
            "stubble" => params.stubble = v.parse().unwrap_or(0.0),
            "jaw" => params.jaw_open = v.parse().unwrap_or(0.0),
            "lips_part" => params.lips_part = v.parse().unwrap_or(0.0),
            "sculpt" => {
                for kv in v.split(',') {
                    if let Some((a, b)) = kv.split_once('=')
                        && let Ok(b) = b.parse::<f32>()
                        && !params.sculpt.set(a, b)
                    {
                        eprintln!(
                            "unknown sculpt control {a}; known: {}",
                            foreplay_persona::SCULPT_CONTROLS.join(", ")
                        );
                    }
                }
            }
            "head" => {
                for kv in v.split(',') {
                    if let Some((a, b)) = kv.split_once('=')
                        && let (Ok(a), Ok(b)) = (a.parse::<usize>(), b.parse::<f32>())
                        && a < params.head.len()
                    {
                        params.head[a] = b;
                    }
                }
            }
            _ => {}
        }
    }
    if scan.is_some() || named.is_some() {
        // The scanned face stands alone: no other head shape on top.
        cc0 = 1.0;
        params.head = Default::default();
        if !cast_scan && !over.iter().any(|(k, _)| k == "sculpt") {
            params.sculpt = Default::default();
        }
    }
    let (built, shift) = {
        let mut from = FaceBuild::typical(params.sex_spectrum);
        from.age_years = params.age_years;
        let mut to = from;
        for (name, v) in &build {
            match name.as_str() {
                "estrogen" => to.estrogen = *v,
                "testosterone" => to.testosterone = *v,
                "age" => to.age_years = *v,
                "body_fat" => to.body_fat = *v,
                "muscle" => to.muscle = *v,
                _ => panic!("no such build value: {name}"),
            }
        }
        (to, from.shift_to(&to))
    };
    // The bones stay those of the face as it was made.
    let born = params.sex_spectrum;
    let mut settings = shift.controls.clone();
    settings.add_from(&controls, 1.0);
    let controls = settings;
    controls.apply_params(&mut params);
    FaceShift { controls: FaceControls::default(), ..shift.clone() }.apply_params(&mut params);
    let preset = if born < 0.5 {
        PersonaBodyPreset::FemaleAthleticToned
    } else {
        PersonaBodyPreset::MaleAthleticMuscular
    };
    let body = preset_coefficients(preset);
    let height = person
        .as_ref()
        .map_or(preset.measurements().height_cm * 0.01, |p| p.height_m);

    let sp = space.as_ref().expect("--pssp FILE (lod0, version 3)");
    let mut scene;
    let mut tris: Vec<[u32; 3]>;
    let rig;
    if let Some(bsp) = &before {
        let pos = bsp.evaluate(&body, height);
        tris = bsp.faces.clone();
        let nrm = vertex_normals(&pos, &tris);
        scene = Scene {
            ao: vec![1.0; pos.len()],
            rest_cm: Vec::new(),
            face_n: 0,
            pos,
            nrm,
            regions: None,
            eyes: Vec::new(),
            strands: Vec::new(),
            params: params.clone(),
            before: true,
            hair: Vec::new(),
            hair_cover: Vec::new(),
            top,
            hair_key: None,
            hair_sky: None,
            mouth: MouthMesh::default(),
            ambient: 1.0,
        };
        rig = None;
    } else {
        let r = FaceRig::new(sp, params.seed).expect("face rig");
        let mut head = r.evaluate(sp, &body, &params, height);
        if let Some(p) = &mut person {
            p.set_face(&expression.muscles());
            if let Some((e, amount)) = scan_expression {
                p.set_scan_expression(e, amount);
            }
            let skin = p.animate(Motion::Idle, 0.0).expect("pose");
            head = skin.into_iter().map(Vec3::from).collect();
        } else {
            let k = height * 100.0 / foreplay_persona::face_sculpt::MEAN_HEIGHT_CM;
            let off = match &scan {
                Some(s) => foreplay_persona::people_bridge::scan_face_offsets(
                    &sp.mean,
                    &sp.faces,
                    &scan_numbers(s, born),
                ),
                None => foreplay_persona::people_bridge::cc0_head_offsets(
                    &sp.mean,
                    &sp.faces,
                    born,
                ),
            };
            for ((p, o), m) in head.iter_mut().zip(off).zip(&sp.mean) {
                let size = head_size_offset(m.to_array(), born);
                *p += (o * cc0 + Vec3::from(size)) * k;
            }
            if let Some((e, amount)) = scan_expression {
                let moved = foreplay_persona::people_bridge::scan_expression_offsets(
                    &sp.mean, &sp.faces, e,
                );
                for (p, o) in head.iter_mut().zip(moved) {
                    *p += o * amount * k;
                }
            }
        }
        let face_n = head.len();
        let mean_cm: Vec<Vec3> = sp.mean.iter().map(|p| *p * 100.0).collect();
        if !shift.is_none() {
            let moved = HeadCarry::new(&sp.mean, &sp.faces).apply(&shift.head_offsets());
            for (p, d) in head.iter_mut().zip(moved) {
                *p += d * height * 100.0 / foreplay_persona::face_sculpt::MEAN_HEIGHT_CM;
            }
        }
        let moves = controls.offsets(&FaceMesh {
            mean_cm: &mean_cm,
            positions: &head,
            triangles: &sp.faces,
            eyes: &r.eyes,
            scale: height / foreplay_persona::face_sculpt::MEAN_HEIGHT_CM,
        });
        for (p, d) in head.iter_mut().zip(moves) {
            *p += d;
        }
        if let Some(m) = &act {
            let own = match tissue.as_deref() {
                Some("average") => FaceTissue { build: built, ..FaceTissue::AVERAGE },
                Some(seed) => FaceTissue::of(seed.parse().expect("seed"), built),
                None => FaceTissue::of(u64::from(params.seed), built),
            };
            head = act_out(sp, &own, m, &head, height);
            let m = own.act(m);
            let both = |v: [f32; 2]| 0.5 * (v[0] + v[1]).min(2.0);
            // The wrinkles follow the muscles.
            params.smile = both(m.zygomaticus_major);
            params.brow_raise = both(m.frontalis_inner);
            params.frown = both(m.corrugator);
            params.squint = both(m.orbicularis_oculi);
        }
        let mouth = MouthRig::new(&mean_cm).pose(&mean_cm, &head);
        let faces = r.visible_faces(&head);
        let (pos, t) = match (&detail, &lod1) {
            (Some(d), Some(l1)) => {
                let b = d.transfer(l1, &l1.evaluate(&body, height));
                let (p, f, _) =
                    attach_head(&head, &faces, &b, &d.faces, neck_cut_height(height), 0.012);
                (p, f)
            }
            _ => (head, faces),
        };
        tris = t;
        let nrm = vertex_normals(&pos, &tris);
        scene = Scene {
            ao: vec![1.0; pos.len()],
            rest_cm: sp.mean.iter().map(|p| *p * 100.0).collect(),
            face_n,
            pos,
            nrm,
            regions: Some(r.regions.clone()),
            eyes: Vec::new(),
            strands: Vec::new(),
            params: params.clone(),
            before: false,
            hair: Vec::new(),
            hair_cover: Vec::new(),
            top,
            hair_key: None,
            hair_sky: None,
            mouth,
            ambient: 1.0,
        };
        rig = Some(r);
    }
    if let Some(path) = &obj {
        let mut out = String::new();
        for p in &scene.pos {
            out += &format!("v {:.6} {:.6} {:.6}\n", p.x, p.y, p.z);
        }
        for t in &tris {
            out += &format!("f {} {} {}\n", t[0] + 1, t[1] + 1, t[2] + 1);
        }
        std::fs::write(path, out).expect("write the obj");
    }
    // Head frame: top of the head and the face front.
    let top = scene.pos.iter().map(|p| p.y).fold(f32::MIN, f32::max);
    let head_c = {
        let sel: Vec<Vec3> = scene
            .pos
            .iter()
            .copied()
            .filter(|p| p.y > top - 0.24)
            .collect();
        let c = sel.iter().copied().sum::<Vec3>() / sel.len() as f32;
        Vec3::new(c.x, top - 0.115, c.z)
    };
    // Yaw the body about the head centre (camera stays put).
    let rot = Mat3::from_rotation_y(yaw.to_radians()) * Mat3::from_rotation_x(pitch.to_radians());
    for p in &mut scene.pos {
        *p = rot * (*p - head_c) + head_c;
    }
    for n in &mut scene.nrm {
        *n = rot * *n;
    }
    for p in &mut scene.mouth.positions {
        *p = rot * (*p - head_c) + head_c;
    }
    for n in &mut scene.mouth.normals {
        *n = rot * *n;
    }
    let whole = view == "body";
    let cut = if whole { -1.0 } else { top - 0.55 };
    tris.retain(|t| t.iter().any(|&v| scene.pos[v as usize].y > cut));
    let front_z = scene
        .pos
        .iter()
        .filter(|p| p.y > top - 0.25)
        .map(|p| p.z)
        .fold(f32::MIN, f32::max);
    let (target, focal, dist) = match view {
        // Left eye, cheek and nose wing, about 7 cm across.
        "macro" => (
            Vec3::new(head_c.x + 0.022, top - 0.135, front_z - 0.03),
            9.0,
            0.62,
        ),
        "close" => (head_c + Vec3::new(0.0, -0.022, 0.0), 2.9, 0.62),
        "body" => (Vec3::new(head_c.x, top * 0.52, head_c.z), 1.75, 3.6),
        // An 85 mm lens a metre away, as portraits are taken.
        "long" => (Vec3::new(head_c.x, top - 0.112, head_c.z), 3.54, 0.99),
        _ => (head_c + Vec3::new(0.0, -0.035, 0.0), 1.75, 0.62),
    };
    // The long lens looks down a little: a relaxed head sits a few degrees lower
    // than the rest pose.
    let rise = camera_rise.unwrap_or(if view == "long" { 0.075 } else { 0.01 });
    let mut cam = Camera::look(target + Vec3::new(0.0, rise, dist), target, focal * zoom);

    if let Some(r) = &rig {
        let mut eyes = r.eyes(&scene.pos, cam.eye);
        if view == "eye" {
            // One eye filling the frame, about 4 cm across.
            let e = eyes[0].centre + eyes[0].gaze * 0.004 + Vec3::new(0.0, 0.002, 0.0);
            cam = Camera::look(e + Vec3::new(0.0, 0.004, dist), e, 15.0);
            eyes = r.eyes(&scene.pos, cam.eye);
        }
        controls.apply_eyes(&mut eyes);
        let mut strands: Vec<(HairStrand, Vec3)> = Vec::new();
        if params.natural_lashes {
            for l in r.natural_lashes(&scene.nrm, &eyes, params.sex_spectrum, params.seed) {
                strands.push((l, Vec3::new(0.032, 0.018, 0.012)));
            }
        }
        for l in r.lashes(&scene.pos, &scene.nrm, &eyes, params.seed) {
            if params.natural_lashes {
                break;
            }
            let l = l.shortened(lash_length(params.sex_spectrum))
                .thickened(1.0 + 0.6 * params.lash_fullness);
            strands.push((l, Vec3::new(0.012, 0.009, 0.007)));
        }
        for b in r.stubble(&scene.pos, &scene.nrm, &params) {
            strands.push((b, brow_colour(params.hair_colour)));
        }
        let brow = brow_colour(params.hair_colour);
        for b in r.brows(&scene.pos, &scene.nrm, &params, &eyes) {
            // Brows are darker than the hair, and dyed hair keeps natural brows.
            strands.push((b, brow));
        }
        scene.eyes = eyes.into_iter().collect();
        scene.strands = strands;
        if params.hair != HairStyle::None {
            let rest = &scene.rest_cm[..scene.face_n];
            let scalp = ScalpHair::new(rest, &r.skin_faces, n_strands * 2, params.seed ^ 0xA11);
            let hp = HairParams {
                style: params.hair,
                colour: params.hair_colour,
                grey: ((params.age_years - 45.0) / 30.0).clamp(0.0, 0.8),
                part: if params.sex_spectrum > 0.5 { 0.6 } else { 0.3 },
                strands: n_strands,
                dark_roots: params.dark_roots,
                seed: params.seed,
            };
            let t0 = std::time::Instant::now();
            scene.hair_cover = scalp.cover();
            scene.hair = scalp.grow(&scene.pos, &scene.nrm, &hp, height);
            eprintln!("hair: {} strands in {:.1?}", scene.hair.len(), t0.elapsed());
        }
    }

    // Shadows (skin + eyes) and AO from the shared skin shader.
    let mut all_pos = scene.pos.clone();
    let mut all_tris = tris.clone();
    let mouth_base = all_pos.len();
    all_pos.extend_from_slice(&scene.mouth.positions);
    all_tris.extend(
        scene
            .mouth
            .indices
            .iter()
            .map(|t| t.map(|i| i + mouth_base as u32)),
    );
    for e in &scene.eyes {
        let base = all_pos.len() as u32;
        all_pos.extend_from_slice(&e.positions);
        all_tris.extend(
            e.indices
                .chunks_exact(3)
                .map(|c| [c[0] + base, c[1] + base, c[2] + base]),
        );
    }
    let (sc, half) = if whole {
        (Vec3::new(0.0, top * 0.5, 0.0), top * 0.6)
    } else {
        (head_c - Vec3::Y * 0.1, 0.36)
    };
    let mut lights = portrait_lights();
    if low_key {
        // A close softbox at the front left, a weak fill and a rim, turning
        // with the camera. The softbox is several small lights, so shadows blur
        // with distance.
        let back = cam.basis.col(2);
        let turn = back.x.atan2(back.z);
        let at = |deg: f32, up: f32| {
            let a = turn + deg.to_radians();
            Vec3::new(a.sin(), up, a.cos()).normalize()
        };
        let key = at(-45.0, 0.61);
        let (kx, ky) = (Vec3::Y.cross(key).normalize(), key.cross(Vec3::Y.cross(key)).normalize());
        let n = 9;
        let fill = SkinLight { dir: at(60.0, 0.11), colour: Vec3::splat(0.24), soft: 6, shadow: None };
        let rim = SkinLight { dir: at(165.0, 0.55), colour: Vec3::splat(0.3), soft: 3, shadow: None };
        scene.ambient = 0.4;
        lights = (0..n)
            .map(|i| {
                let r = 0.23 * ((i as f32 + 0.5) / n as f32).sqrt();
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
    let mut mouth_ao = vec![1.0_f32; scene.mouth.positions.len()];
    for l in &mut lights {
        let res = if low_key { 1536 } else { 3072 };
        l.shadow = Some(DepthMap::build(&all_pos, &all_tris, l.dir, sc, half, res));
    }
    if !scene.hair.is_empty() {
        // Opacity one hair adds to a texel (hair width / texel size).
        let dens = 0.00007 / (2.0 * half / 1024.0) * 1.5;
        scene.hair_key = Some(HairOpacityMap::build(
            &scene.hair,
            lights[0].dir,
            sc,
            half,
            1024,
            dens,
        ));
        scene.hair_sky = Some(HairOpacityMap::build(
            &scene.hair,
            Vec3::new(0.15, 1.0, 0.35).normalize(),
            sc,
            half,
            512,
            dens * 2.0,
        ));
    }
    if !scene.before {
        let mut nrm = scene.nrm.clone();
        nrm.extend_from_slice(&scene.mouth.normals);
        nrm.resize(all_pos.len(), Vec3::Z);
        let mut active: Vec<bool> = scene.pos.iter().map(|p| p.y > cut).collect();
        active.resize(mouth_base + scene.mouth.positions.len(), true);
        active.resize(all_pos.len(), false);
        let ao = ambient_occlusion(&all_pos, &nrm, &all_tris, sc, half, &active, 48, 1024);
        mouth_ao = ao[mouth_base..mouth_base + scene.mouth.positions.len()].to_vec();
        scene.ao = ao[..scene.pos.len()].to_vec();
    }

    let ss = 2usize;
    let (gw, gh) = (w * ss, h * ss);
    let mut g = vec![
        Sample {
            depth: f32::INFINITY,
            ..Default::default()
        };
        gw * gh
    ];
    raster_gbuf(&mut g, gw, gh, &cam, &scene.pos, &tris, 1);
    raster_gbuf(
        &mut g,
        gw,
        gh,
        &cam,
        &scene.mouth.positions,
        &scene.mouth.indices,
        4,
    );
    let eye_tris: Vec<Vec<[u32; 3]>> = scene
        .eyes
        .iter()
        .map(|e| {
            e.indices
                .chunks_exact(3)
                .map(|c| [c[0], c[1], c[2]])
                .collect()
        })
        .collect();
    for (k, e) in scene.eyes.iter().enumerate() {
        raster_gbuf(
            &mut g,
            gw,
            gh,
            &cam,
            &e.positions,
            &eye_tris[k],
            2 + k as u8,
        );
    }
    let look = SkinLook {
        age_years: params.age_years,
        sex_spectrum: params.sex_spectrum,
        melanin: params.melanin,
        seed: params.seed,
        freckles: params.freckles,
        flush: params.flush,
        lip_colour: params.lip_colour,
        bare: params.bare,
        eye_shade: params.eye_shade,
        wrinkles: foreplay_persona::face_detail::Wrinkles {
            smile: params.smile,
            brow_raise: params.brow_raise,
            frown: params.frown,
            squint: params.squint,
        },
    };
    let lm = FaceLandmarks::default();
    let mut img = vec![Vec3::ZERO; gw * gh];
    let rows_per = gh.div_ceil(4);
    std::thread::scope(|sc| {
        for (ci, chunk) in img.chunks_mut(rows_per * gw).enumerate() {
            let (scene, cam, lights, g, look, lm, tris, eye_tris, mouth_ao) = (
                &scene, &cam, &lights, &g, &look, &lm, &tris, &eye_tris, &mouth_ao,
            );
            sc.spawn(move || {
                for (j, px) in chunk.iter_mut().enumerate() {
                    let idx = ci * rows_per * gw + j;
                    let (x, y) = (idx % gw, idx / gw);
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
                            shade_mouth(
                                m.material[sm.tri as usize],
                                p,
                                n,
                                v,
                                f(&m.rest_cm),
                                fs(&m.edge),
                                fs(mouth_ao),
                                lights,
                                |n| studio_sky(n) * scene.ambient,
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
    if flat {
        // Skin colour alone, unlit.
        for (px, sm) in img.iter_mut().zip(&g) {
            *px = Vec3::ZERO;
            let t = tris.get(sm.tri as usize).copied().unwrap_or_default();
            if sm.kind == 1 && t.iter().all(|&i| (i as usize) < scene.face_n) {
                let rest: Vec3 = (0..3).map(|k| scene.rest_cm[t[k] as usize] * sm.b[k]).sum();
                *px = skin_albedo(rest, &scene.region_at(t, sm.b), &look);
            }
        }
    } else if !scene.before {
        draw_hair(&mut img, &g, gw, gh, &cam, &lights, &scene);
        draw_strands(&mut img, &g, gw, gh, &cam, &lights, &scene);
    }
    let mut fo = std::io::BufWriter::new(std::fs::File::create(&out).expect("create output"));
    write!(fo, "P6\n{w} {h}\n255\n").expect("write");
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
            let c = if flat {
                c
            } else if low_key {
                let c = aces(c * 0.62);
                Vec3::splat(c.dot(Vec3::new(0.21, 0.72, 0.07))).lerp(c, 0.84)
            } else {
                aces(c * 0.8)
            };
            bytes.extend([encode_srgb(c.x), encode_srgb(c.y), encode_srgb(c.z)]);
        }
    }
    fo.write_all(&bytes).expect("write");
    println!("wrote {out}");
}
